---
title: "多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？"
date: "2026-12-29"
timezone: "Asia/Shanghai"
status: published
chapter: "14-multimodal-and-vlm-systems"
section: "05"
article_id: "14.05"
topics: [VLM Serving, Heterogeneous Batching, EPD Disaggregation, EncoderCacheManager, Prefix KV Cache, Dual-Cache Coordination, ECCPUConnector, SLO Goodput]
prerequisites: ["04.06", "14.01", "14.04"]
source_checked_at: "2026-12-29T11:02:00+08:00，固定 vLLM main (435d0b6e) 与 SGLang main (2c38b13c)，以及 arXiv:2501.05460v1 / arXiv:2505.12658v1 / arXiv:2507.10069v1"
---

# 多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？

<!-- textbook-nav -->
> 所属章节：[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) ｜ 本节编号：`14.05` ｜ 发布日期：`2026-12-29`
> 上一节：[14.04 多模态推理服务媒体 I/O 与 OOM 排障](../04-vlm-serving-media-io-and-oom/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：把多模态 VLM 放进混合流量（纯文本对话 + 多轮截图问答 + 突发多图请求）的线上集群时，仅仅做好单请求 ViT 打包（[14.01](../01-vlm-inference-pipeline-and-epd/README.md)）或前端媒体解码限流（[14.04](../04-vlm-serving-media-io-and-oom/README.md)）远远不够，系统会在**批处理粒度**和**双级缓存边界**同时失守：**① 阶段预算隔离消除 Generation Stall**——Encode（H800 下约 batch 6 饱和）、Prefill（batch 1 即饱和）与 Decode（约 batch 512 饱和）批特性完全不同，纯文本 Chunked Prefill 遇整图编码脉冲会打断 Decode 步长，必须采用阶段预算调度（Decode 优先、Prefill 受 token 预算约束、无 Prefill 时才按图数/patch 上限做 Encode，如 SGLang 的 DP patch 分块与 `DecodeAdmitCap`）、EPD 分离与模态突发容忍度配比 $bt(i)$；**② KV 与 Encoder 双级缓存原子协同**——Prefix KV（按块或 Radix 页匹配）与 Encoder Cache（按 `mm_hash` 跨 GPU / CPU `/dev/shm` / SSD 三层缓存）粒度并不一致，调度器必须同时守住“前缀命中落入图像内部而 EC 缺失时置 `num_new_tokens=0` 释放已钉住命中项并跳过”“推测 EC 驱逐遇 KV 分配失败或抢占时逆序回滚恢复”“CPU 预留允许回收被 KV 查找阻塞的等待者并保留原 FIFO 序号”三条不变量；**③ 双级事件联合路由破除冗余编码悖论**——仅订阅 `KVEvents` 或仅按 `E -> P` 串联派发都会导致“P 已命中 100% 前缀 KV，E 仍白算一遍 ViT”的浪费，必须用 `KVEvents` 与 `ECEvents` 联合路由并在 GPU 仅保留在途窗口、将热复用嵌入下沉至 CPU/SSD 二级池，才能同时守住 TTFT、TPOT 与 Goodput SLO。

前置阅读：[04.06 前缀缓存安全复用](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)、[14.01 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md)、[14.04 多模态推理服务媒体 I/O 与 OOM 排障](../04-vlm-serving-media-io-and-oom/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设你在维护一套服务线上混合流量的多模态集群：60% 的请求是短输入纯文本对话（要求 TTFT <= 250 ms、TPOT <= 45 ms），25% 是多轮截图追问（每轮重复带着前 1–2 张历史图片再加 1 张新图），15% 是突发多图批量理解（单请求 3–8 张高分图）。按照 [14.01](../01-vlm-inference-pipeline-and-epd/README.md) 打开了 Chunked Prefill 和 Prefix Caching，也按 [14.04](../04-vlm-serving-media-io-and-oom/README.md) 把前端解码管线和 OOM 护栏全配齐了，但一上混合压测还是连着出现四类棘手事故：

1. **纯文本用户的 TPOT 随多图突发剧烈抖动**：明明开了 Chunked Prefill 且 `token_budget` 设得很保守，可每当一个 3 图请求进批，正在生成 token 的纯文本请求就会被卡住近 100 ms，99 分位 TPOT 直接击穿 45 ms SLO。
2. **多轮对话的队列莫名卡死甚至双双退回重算**：请求 A 上一轮算完并缓存了 Prefix KV，这一轮前缀恰好命中到第一张图中间（或因为滑动窗口回放倒带落进图像 span 内），结果此时 Encoder Cache 刚好满容或远端加载未落地，调度器到底该推进文本还是原地空等？
3. **明明已经配了很大的 GPU Encoder Cache，KV Cache 却频繁 OOM 和缓存抖动**：为了塞下多图突发把 GPU `encoder_cache_size` 调大，结果挤占了 KV 块池；更糟的是，一个大请求在调度步前半段触发了 EC 驱逐，后半段 KV `allocate_slots` 却失败了——如果被驱逐的旧图片回不来，下一轮命中全毁；而在 EPD 的 CPU 二级池里，被远端 KV 查找卡住的等待请求还死死占着 CPU 缓存槽位，把后面已就绪的请求全堵死。
4. **打开 EPD 分离后，监控显示“双算浪费”**：在多轮对话里，P 节点本地已经命中了第 1 张图对应的全部 Prefix KV 块，但前端 EPD 代理按先 E 后 P 的固定流水线把所有图片先发给了 E 池，白白耗费 ViT 算力与跨节点 RDMA 传输。

这四起事故背后是同一个系统级核心问题：

> **在混合文本与多模态流量下，推理服务如何通过阶段级异构批处理与弹性配比消除 Generation Stall，又如何在单机与 EPD 分离架构中协同管理 KV Cache 与多级 Encoder Cache 的粒度失配、驱逐回滚、防死锁预留和联合路由，以最大化满足 TTFT/TPOT SLO 的 Goodput？**

---

## 2. 先补齐必要基础：三阶段批饱和曲线与双级缓存粒度失配

在拆代码之前，先用可复算的基础物理事实把两个常见直觉误区扳正：第一，为什么“一个 token 预算”管不住三个阶段；第二，为什么 KV Cache 和 Encoder Cache 不能用同一把尺子管理。

### 2.1 为什么文本的 Chunked Prefill 预算在多模态上会失灵？

先定义几个后文高频使用的基础术语：

- **生成停顿（Generation Stall）**：正在自回归 Decode 的请求本应每 15–30 ms 输出 1 个 token，如果调度器把一个耗时数十到上百毫秒的视觉编码（Encode）或整段 Prefill 硬塞进同一 GPU 步，Decode 请求就被迫停等，这段额外等待直接表现为 TPOT 尾延迟尖峰。
- **阶段饱和批大小（Stage Saturation Batch Size）**：随着 batch 增大，算子从访存带宽受限跨过 Roofline 拐点进入算力受限、吞吐不再随 batch 显著上升的临界并发度（参见 [02.01 Roofline 模型](../../02-gpu-and-kernels/01-roofline-basics/README.md)）。
- **SLO Goodput**：在同时满足 TTFT 上限和 TPOT 上限的前提下，系统每秒能够有效完成的用户请求数（常用 P90 或 P99 达标率口径，参见 [04.07 在线压测口径](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md)）。

HydraInfer（`arXiv:2505.12658v1` §3.2 Fig. 6）在单卡 H800 上以 LLaVA-1.5-7B（336×336 图像产生 576 视觉 token，文本 prompt 1024 token）实测了三个阶段的批吞吐曲线，数字反差极其鲜明：

| 推理阶段 | 核心瓶颈特征（$T=\max(T_{\text{comp}}, T_{\text{mem}})$） | H800 吞吐饱和点 | 把它与 Decode 混批的后果 |
| --- | --- | --- | --- |
| **Encode (ViT)** | 双向注意力 + 稠密 MLP，中小 batch 介于访存与算力之间 | 约 **batch = 6**（单批含数千 patch） | 纯文本调度器只按 LLM token 数估算步长，一旦遇到不允许切块的整图（`disable_chunked_mm_input`），一次脉冲就让同步 Decode 停顿数十毫秒 |
| **Prefill (LLM)** | 长序列因果注意力 + 大矩阵乘，高度算力受限 | **batch = 1** 即基本吃满张量核 | 可通过 Chunked Prefill 按 token 预算 $\tau_t$ 切片，把步长压到 TPOT 预算以内 |
| **Decode (LLM)** | 每步仅 1 个新 token 却要读完整历史 KV，极度访存带宽受限 | 约 **batch = 512** 才饱和 | 需要大并发、低抖动；每增加一个 co-runner 会略微抬高单步时延，但对突发长算力脉冲最敏感 |

同样重要的是流量波形的不对称。ElasticMM（`arXiv:2507.10069v1` §2.3 Fig. 2）对生产 VLM Trace 的观测显示，纯文本流量日间波动平缓，而多模态图片流量呈现强烈的突发尖峰。为了刻画弹性集群的抗突发能力，ElasticMM 定义模态组 $i$ 的**突发容忍度（Burst Tolerance）**为当前分配给组 $i$ 的峰值可用实例数 $N_i^{\text{peak}}$ 与该组平均需求实例数 $N_i^{\text{avg}}$ 之比：

$$bt(i) = \frac{N_i^{\text{peak}}}{N_i^{\text{avg}}}$$

如果集群静态对半切分实例，哪怕两组平均需求相同，当多模态组突发翻倍时，纯文本组手里闲置的实例也帮不上忙；只有最大化各组间的最小突发容忍度 $\min_i bt(i)$，并在爆发时按收益代价净值跨组抢占，才能把算力用在刀刃上。

### 2.2 双级缓存粒度失配：为什么 KV 命中和 Encoder 命中步调不一致？

多模态推理里实际并存着两套完全不同的缓存系统：

1. **Encoder Cache（EC）**：以单个媒体内容哈希 `mm_hash` 为键，存的是 ViT 编码后的特征矩阵 $[N_{\text{embed}}, d]$。在最新工程实现里，它跨越了 **GPU HBM（`EncoderCacheManager`）→ Host CPU 共享内存（vLLM `ECCPUConnector` / SGLang `_HostTier`）→ 本地文件系统或分布式对象/Store（vLLM `ECTieringManager` / `ECMooncakeConnector` `cross_encoder_cache`）** 三层介质。
2. **Prefix KV Cache（KV）**：以定长块（例如 `block_size = 16` tokens，vLLM 在 `kv_cache_utils.py` 把 `("mm", identifier, rel_offset)` 混入块哈希）或变长 Radix 树页（SGLang 在 `prefix_identity.py` 用单调累加的 `MediaPrefixIdentity` 边界快照）为键，存的是经过 LLM 所有 Transformer 层之后的 Key/Value 张量。

这两级缓存天然存在三重**粒度与生命周期失配**：

- **空间边界不重合**：一张图可能占 64 个视觉 token，起止位置落在 `[16, 80)`，但 KV 前缀缓存只按 16-token 块对齐或按文本复用截断在 token 32——结果 KV 命中了图像前 16 个视觉 token，后 48 个 token 仍需要视觉嵌入；或者在 SWA 混合模型里，Bounded Replay 会从命中尾部倒退回图像区间。
- **驱逐顺序与介质不同步**：P 节点可能早已把图 A 的 KV 块留在 GPU 里，而 E 节点的 GPU EC（甚至 CPU EC）因为只服务短期编码早已把图 A 淘汰；反过来，GPU EC 也可能在一条请求刚算完 Prefix KV 查找、准备正式 `allocate_slots` 的同一个调度步里，为了给后面请求的图像腾槽位而被 FIFO 淘汰。
- **多方引用与异步落盘延迟**：EPD 分离时，E 刚写完 `ec_transfer_params` 通知下游来读，后台异步 GPU→CPU 拷贝可能还没落地（返回 `NACK_NOT_READY`）；或者一个等待 KV 远端查询的请求提前钉住了 CPU 缓存槽位，把真正能立即运行的请求卡在队列外。

---

## 3. 用具体例子走一遍：异构步长停顿、双级回滚序列与路由悖论

下面我们用三组可口算的小数字，亲手走一遍图解与状态变迁（全部与第 6 节 CPU 实验脚本 [run_answers.py](code/run_answers.py) 实算输出一一对应）。

```mermaid
flowchart LR
  REQ["混合到达请求<br/>(纯文本 / 多图 / 多轮图文)"] --> RTR["双级缓存感知路由<br/>订阅 KVEvents(:5558) + ECEvents(:6558)"]

  RTR -- "100% 命中 Prefix KV<br/>跳过编码池 E" --> PPOOL
  RTR -- "存在未命中视觉 Span" --> EPOOL

  subgraph EPOOL["Encoder 池 (E, 独立弹性扩缩)"]
    direction TB
    E1["SGLang Patch 分块均衡<br/>_partition_image_miss_chunks / DP 贪心"] --> E2["vLLM EC 计算预算<br/>max_num_encoder_input_tokens"]
    E2 --> E3["多级 Encoder Cache<br/>GPU EC -> CPU mmap(ECCPUConnector) -> FS/Mooncake"]
  end

  EPOOL -- "NIXL/MoRI-IO READ 或 Mooncake PUSH<br/>(仅发 metadata + ec_transfer_params)" --> PPOOL

  subgraph PPOOL["Prefill / PD 调度池 (阶段预算 + 双级准入)"]
    direction TB
    P1["阶段预算排序<br/>Decode 优先 -> Prefill(tau_t) -> Encode(tau_e)"] --> P2["双级一致性门控<br/>_plan_encoder_inputs + plan_evictions<br/>-> kv_cache_manager.allocate_slots"]
    P2 --> P3["KV Prefix 协同对齐<br/>vLLM block_hashes('mm') / SGLang MediaPrefixIdentity"]
  end

  PPOOL -- "PD 迁移 KV Cache" --> DPOOL

  subgraph DPOOL["Decode 池 (D, 大 Batch 带宽受限)"]
    direction TB
    D1["DecodeAdmitCap (k, max_wait_ms)<br/>front_resumed 优先 + 跨 TP/CP MAX-reduce"] --> D2["稳态自回归生成<br/>保障 TPOT SLO"]
  end
```

（图 1：多模态推理异构批处理与双级弹性缓存协同全链路架构，图源归档于 [epd-heterogeneous-batching-and-dual-cache.mmd](figures/epd-heterogeneous-batching-and-dual-cache.mmd)。）

### 3.1 例子一：为什么纯文本请求在 `coupled_fcfs` 下被 3 张图拖垮 TPOT？

考虑一个共 16 条请求的混合负载（按 `0..15` 编号，每 18 ms 到达 1 条）：其中 12 条纯文本（prompt 160 tokens，生成 12 tokens，TTFT SLO 250 ms，TPOT SLO 45 ms），第 3、7、11、14 号（0-indexed：`mm_3`、`mm_7`、`mm_11`、`mm_14`）为多图请求（prompt 640 tokens，携带 3 张图，生成 8 tokens，TTFT SLO 450 ms，TPOT SLO 45 ms）。设 GPU 基础 Decode 步长 12.0 ms + 每条并发序列 0.25 ms，Prefill 0.04 ms/token，每张图 ViT 编码 25.0 ms，`token_budget = 256`，`image_budget = 1`：

1. **耦合 FCFS（`coupled_fcfs`）**：当 `mm_3` 到达时，此时场上正有几条纯文本在跑 Decode（单步约 12.5 ms）。调度器把 `mm_3` 的 3 张图和 256 个 Prefill token 一起塞进当前 GPU 步：`12.5 + 3 × 25.0 + 256 × 0.04 ≈ 97.7 ms`！所有正在 Decode 的纯文本请求瞬间遭遇一次接近 100 ms 的 Generation Stall（实测最大 TPOT 99.49 ms，出现 4 个 TPOT 违约步），16 条请求 **0 条完全达标（SLO 达成率 0.0%）**。
2. **单机阶段预算调度（`stage_level`，HydraInfer Algorithm 1）**：每步先装全部正在 Decode 的序列；再装能立刻跑的 Prefill 块（上限 256 tokens）；**只有当本步没有任何可跑的 Prefill 时**，才按 `image_budget = 1` 每次只编码 1 张图。这样单步耗时被严格封顶在 `Decode(<= 14.5 ms) + 1 × 25.0 ms = 39.50 ms <= 45 ms`，**TPOT 违约步降为 0**，SLO 达成率跳升到 **87.5%（14/16，Goodput 13.84 req/s）**。不过，在单卡共置下，后到的 2 条多图请求因为给 Prefill 让路、每次又只能编 1 张图，P99 TTFT 被拉高到 655.15 ms 而超时。
3. **EPD 分离调度（`epd_disagg`，E 池异步编码 + 3.0 ms 传输到 PD 池）**：E 池独立把 3 张图编完后通过高速通道发给 PD 池，PD 池专注做 Prefill 与 Decode，完全不跑 ViT。结果 PD 池最大单步 TPOT 仅为 **24.24 ms**，P99 TTFT 压低到 **217.25 ms**，16 条请求 **100% 满足 SLO（Goodput 26.01 req/s）**。

### 3.2 例子二：同一调度步里的双级缓存三连险

现在看单步调度器内部的 KV 与 EC 协同。设 GPU EC 总容量 `200` 个嵌入槽位、单步编码计算预算 `100`、KV 总容量 `20` 块（每块 `16` tokens）。初始时，EC 缓存的 `freeable` FIFO 队列里驻留着两条无人引用的历史条目：`img_old_0`（占 `120`）和 `img_old_1`（占 `60`），因此当前 `ec_free_slots = 20`，`ec_freeable_slots = 200`。

本步等待队列依次有三条请求：

1. **`req_partial_hit`（部分 KV 命中落入图像内部）**：总长 `128` tokens，Prefix KV 命中了前 `32` tokens，而它的图像 `img_miss_a` 位于 `[16, 80)`（需要 `110` 个 EC 嵌入）。注意到 `prefix_hit_tokens = 32 >= start_pos = 16`，说明 KV 命中已经跨过了图像起点，调度器**无法把本步倒退回图像之前只算纯文本**；同时 `110 > ec_compute_budget(100)`，EC 无法在本步分配。此时必须把 `num_new_tokens` 置 `0`、释放该请求已钉住的任何 EC 命中并**跳过（skip）**，让后续请求继续往前走，绝不能卡死队头。
2. **`req_kv_oom`（EC 推测驱逐后遭遇 KV 分配失败）**：无 KV 命中，携带 `img_new_b`（需要 `100` EC 嵌入），但总共要 `400` tokens（需 `25` 个 KV 块，超过 `kv_free_blocks = 20`）。在 vLLM 的顺序里，调度器先在 `plan_evictions()` 上下文中检查 EC：因 `ec_free_slots = 20 < 100`，它把 `freeable` 队首的 `img_old_0(120)` 暂时移出（暂隐，此时剩余空槽 `140`）；紧接着调用 `kv_cache_manager.allocate_slots` 时发现 `25 > 20` 返回 `None`！退出 `plan_evictions` 上下文后，调度器必须把 `img_old_0` **精确放回 `freeable` 队列头部**，保持 `(img_old_0, img_old_1)` 原 FIFO 序不丢。
3. **`req_ok`（双级均满足，提交驱逐）**：携带 `img_new_c`（`100` EC 嵌入）且总长 `192` tokens（需 `12 <= 20` KV 块）。这次 `plan_evictions` 再次选出 `img_old_0` 并最终由 `commit_evictions` 正式提交，结果 `req_ok` 顺利准入，剩余 `ec_free_slots = 40`、`kv_free_blocks = 8`，`freeable` 仅余 `img_old_1`。

```mermaid
sequenceDiagram
  autonumber
  participant WaitQ as 等待队列 / 路由器
  participant Sched as 调度器 (Scheduler)
  participant ECM as EncoderCacheManager
  participant ECC as ECCPU / Tiering 连接器
  participant KVC as KVCacheManager

  Note over WaitQ,KVC: 场景 A: 前缀 KV 命中落入图像内部而 EC 缺失 (死锁防护)
  WaitQ->>Sched: 请求 R1 (prefix hit=k >= start_pos)
  Sched->>ECM: check_and_update_cache(request, input_id) & _try_schedule_encoder_inputs
  ECM-->>Sched: 缺失待编码项 / EC pending
  Note right of Sched: num_computed_tokens >= start_pos<br/>无法回退到图像前 -> num_new_tokens=0
  Sched->>ECM: free(R1) 释放已钉住的 EC 命中
  Sched-->>WaitQ: skip_request(request_queue) 本步跳过并在步末放回 waiting 队首

  Note over WaitQ,KVC: 场景 B: 推测 EC 驱逐遇 KV 分配失败 (原子回滚)
  Sched->>ECM: plan_evictions() 暂隐 FIFO 受害者 E0
  Sched->>KVC: allocate_slots(R2, num_new_tokens)
  KVC-->>Sched: 返回 None (KV 块不足)
  Sched->>ECM: 退出 plan_evictions 上下文 -> 恢复 E0 至 freeable 队首
  Sched->>ECM: 若高优抢占已提交: try_rollback_allocations + restore_unused_evictions

  Note over WaitQ,KVC: 场景 C: 被阻塞等待者占用 CPU EC 预留 (容量回收)
  WaitQ->>ECC: W_wait 持有 CPU EC 预留，但 ext_tokens=None 阻塞于 KV 查找
  Sched->>ECC: set_waiting_kv_lookup_blocked(W_wait, True)
  WaitQ->>ECC: R_ready 请求 CPU EC 预留但容量不足
  ECC->>ECC: _reclaim_waiting_admissions() 回收 W_wait 预留并入队保留原序号
  ECC-->>WaitQ: W_wait 解锁后由最小堆 _restored_capacity_waiters 恢复原 FIFO 位置
```

（图 2：双级缓存三大一致性边界：部分命中回退跳过、推测驱逐遇 KV 失败回滚与被阻塞等待者 CPU 预留回收，图源归档于 [dual-cache-consistency-and-rollback.mmd](figures/dual-cache-consistency-and-rollback.mmd)。）

### 3.3 例子三：CPU 预留防死锁回收与 EPD 双级路由悖论

再看 EPD 跨实例的两处常见死局：

- **CPU 预留防死锁回收**：CPU 共享区一共 `10` 个块。等待请求 `w_blocked` 先预留了 `6` 个块准备拉取图片嵌入，但随后它的外部 KV 前缀查找返回 `None`（远端未就绪），`w_blocked` 被标记为阻塞；此时就绪请求 `r_ready` 只需 `8` 个块即可运行，却卡在 `free_blocks = 4 < 8`。如果死守 FIFO，两边一起停摆。`ECCPUScheduler` 允许 `r_ready` 回收（reclaim）被阻塞等待者 `w_blocked` 的 `6` 个预留块立刻执行，同时给 `w_blocked` 保留原始入队序号；一旦 `w_blocked` 的 KV 查找解除阻塞，它就通过最小堆恢复排在后到请求之前，既破了死锁又不引发饥饿。
- **双级路由悖论**：第 2 轮对话请求带着 `[img_turn1_cached (span 16..80), img_turn2_new (span 128..192)]`。集群里有 `pd_0`（已缓存前 `96` 个 token 的 Prefix KV，队列罚时 `4 ms`）与 `pd_1`（无 KV 命中，队列罚时 `1 ms`），以及 `e_0`（GPU/CPU EC 里正好驻留 `img_turn2_new`）与 `e_1`（空缓存）。若采用朴素 `naive_e_first` 路由，代理先把两张图都发给 `E` 池，`e_1` 必须花 `35.0 ms` 重算 `img_turn1_cached`；而采用 **`joint_kv_first`** 联合路由，先选定覆盖 `96` 个 token 的 `pd_0`，发现 `img_turn1_cached` 的结束位置 `80 <= 96` 已完整落在 Prefix KV 命中区间内，直接**跳过 E 池**，仅把 `img_turn2_new` 发往命中 `ECStored` 的 `e_0`，最终 **ViT 编码总耗时直接降为 `0.0 ms`**。

---

## 4. 从原理走到当前代码

下面对照截至 `2026-12-29` 的最新上游主分支代码（`vllm` `435d0b6e`、`sglang` `2c38b13c`）以及两篇调度论文（`HydraInfer` `arXiv:2505.12658v1`、`ElasticMM` `arXiv:2507.10069v1`），按“异构批处理 → 双级缓存一致与回滚 → 分级卸载与防死锁 → 双级路由”四层逐段读懂真实实现。每段代码前先明确它要回答哪一个工程问题。

### 4.1 异构批处理、ViT Patch 分块均衡与 Decode 准入帽

#### 问题 A：在同一个推理实例内，如何避免 ViT 编码、Prefill 和 Decode 互相踩踏？

HydraInfer（`arXiv:2505.12658v1` §4.2 Algorithm 1）给出的解法是**离线标定双预算 + 严格阶段优先级**：初始化时根据 `TPOT_max` 用二分查找标定 token 预算 $\tau_t$ 与图像数预算 $\tau_e$；每一步调度先装入所有正在运行的 Decode 请求；若仍有空余预算且存在在途或等待的 Prefill 块，装入 Chunked Prefill 并置 `has_prefill = True`；**仅当 `has_prefill == False` 时**才从队列装入不超过 $\tau_e$ 张图像执行 Encode（或在双 CUDA Stream 上把互不依赖的视觉 Batch 与语言 Batch 并发执行）。这样既不会打断任何正在进行的 Decode，也保证半截 Prefill 优先清零以压低 TTFT。

而 SGLang（`2c38b13c`）在实际生产引擎里把这条思路拆成了两端控制：

1. **在编码前段：按 Patch 上限切块并对 DP Vision Encoder 做负载均衡**（[mm_schedule.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_schedule.py#L600-L800)）。如果一个批量里有大量缓存未命中的大图，一次全塞进 ViT 激活就会 OOM 或产生巨大长尾。SGLang 先用 `_item_vision_patches` 只依据可复制元数据（`image_grid_thw` 等）算出每张图的 patch 数，再通过 `_partition_dp_image_miss_chunks` 把连续未命中图片切成多块，保证每张 DP 编码卡的峰值 patch 数都不超过 `SGLANG_MM_VIT_MAX_PATCHES_PER_CALL`（图 1 中 vLLM 对应的单步编码算力预算配置项为 `max_num_encoder_input_tokens`，调度步内记为 `encoder_compute_budget`）。为了不在每一步都跑一遍完整的贪心模拟，SGLang 在 `_dp_unpinned_fits_without_lb` 中推导了一条非常干净的数学充分条件：设某连续切片总 patch 数为 $T$、最大单图 patch 数为 $c_{\max}$、DP 编码分片数为 $D$，贪心“最轻负载优先”放任意一项 $c \le c_{\max}$ 前，最轻卡的负载至多为 $\lfloor (T - c) / D \rfloor$，放入后全卡峰值绝不会超过：
   $$\max_r L_r \le \left\lfloor \frac{T + (D - 1) c_{\max}}{D} \right\rfloor \le \text{max\_patches\_per\_rank}$$
   只要满足这条 O(1) 不等式就跳过昂贵的负载均衡模拟，直接整块下发；不满足时再退回 `_dp_chunk_peak_rank_load` 做精确模拟并截断前缀切片。
2. **在 PD 分离的 Decode 端：用准入帽（Admission Cap）与最大等待护栏守住 TPOT**（[admit_cap.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/disaggregation/admit_cap.py#L107-L202)）。哪怕把 E 和 P 都拆出去了，一旦大量完成 Prefill 的请求同时涌入 D 节点，过大的 Decode batch 会拉长每步访存时间、推高正在生成请求的 TPOT。SGLang 的 `DecodeAdmitCap` 允许配置 `--disaggregation-decode-admission-cap k` 与 `--disaggregation-decode-admission-max-wait-ms W`：
   - 正在运行的未完成请求达到 $k$ 时，暂停准入全新到达的请求，把它们留在等待队列（等待进入首步前的耗时计入 TTFT，**不污染已开始流式输出者的 ITL/TPOT**）；
   - 通过 `front_resumed` 把被抢占恢复（`retracted_stain`）和健康检查请求永远置于队首豁免；
   - 一旦队头新请求等待超过 $W$ 毫秒立即强制放行，并在多 TP/CP rank 之间对放行计数做一次 CPU `AllReduce(MAX)`，保证各个 rank 因为本地单调时钟微差不会做出不一致的组批决定（也因此显式禁止与 PP 混用，防止集体通信死锁）。

在集群弹性扩缩层面，ElasticMM（`arXiv:2507.10069v1` §3.1–3.2 Eqs. (1)–(3)）补充了模态间的扩缩规则：用贪心算法把空闲实例持续补给当前 $bt(i)=N_i^{\text{peak}}/N_i^{\text{avg}}$ 最小的模态组；当某组发生突发导致局部算力不足且无空闲机器时，优先按 **DP 粒度**（避免 TP 权重重切开销）从最闲的解码或对端组抢占空闲槽位最大的实例 $e_{\max}$，仅当按输出/输入长度归一化的预期延迟收益 $\text{Gain}$ 超过迁移开销加权受影响步长成本 $\text{Cost} = \sum [M(e_{\max}) + w\cdot L(\cdot)]$ 时才触发迁移。

### 4.2 双级缓存一致性与原子回滚（vLLM `435d0b6e` & SGLang `2c38b13c`）

#### 问题 B：KV 前缀命中和 EC 缺失同时发生时，调度器怎么保证既不丢图也不死锁？

先看 **vLLM V1（`435d0b6e`）的调度核心路径**（[scheduler.py](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/v1/core/sched/scheduler.py#L2516-L2650)）：

```python
# 1. 不允许对单张多模态输入做切块（disable_chunked_mm_input=True）时，若本步预算盖不住整张图：
if (
    self.scheduler_config.disable_chunked_mm_input
    and not self.is_encoder_decoder
    and (num_computed_tokens + num_new_tokens) < (start_pos + num_encoder_tokens)
):
    if num_computed_tokens < start_pos:
        # 还可以安全回退到图像起点之前（考虑 EAGLE 前瞻偏移）
        num_new_tokens = max(0, start_pos - (num_computed_tokens + shift_computed_tokens))
    else:
        # 前缀 KV 命中或已有计算已经踩进图像内部（num_computed_tokens >= start_pos）！
        # 无法退回到 start_pos 之前，只能本步挂起（0 token）等待预算攒够整张图
        num_new_tokens = 0
    break
```

同样的守门逻辑也出现在 EC 分配检查（`scheduler.py` L2624–2650）：当 `EncoderCacheManager.can_allocate` 返回 `False`，或者远端 `ECConnector.lookup_cache_item` 返回 `HIT_PENDING`（`defer=True`）时，如果 `num_computed_tokens < start_pos`，调度器把 `num_new_tokens` 裁到 `start_pos - num_computed_tokens`，先计算图像前面的纯文本；但如果 `num_computed_tokens >= start_pos`（注解明确指出：**因为 Prefix Caching 命中，已算 token 已经超过了图像起点，但对应的编码输出已不在 EC 缓存中**），则置 `num_new_tokens = 0`。回到外层主循环（`scheduler.py` L971–973、L1197–1209、L1618–1632 与 L1868–1875）：

```python
if num_new_tokens == 0:
    # 关键防泄漏与防死锁：先释放本步前面已经 check_and_update_cache 钉住的局部 EC 命中
    for input_id in new_cache_hits or ():
        self.encoder_cache_manager.free_encoder_input(request, input_id)
    req_index += 1
    continue  # waiting 队列分支则调 skip_request() 暂存至 step_skipped_waiting，不阻塞本步后续请求，步末再 prepend_requests 放回 waiting 队首
```

此外，如果当前节点是 EPD 分离里的 **metadata-only 消费者**（`allow_missing_mm_embeddings=True`，前端把原图重写成了仅含几何网格的元数据引用），一旦远端 EC 读取失败或 KV 传输丢块需要重算，本地根本没有原始像素。vLLM 在 `_reject_on_missing_encoder_input`（`scheduler.py` L2329–2360）里通过 `PlaceholderMetadataResolver.has_encoder_input` 提前拦截，直接标记请求失败，防止模型在无像素输入下把零向量喂进 Transformer 或拖垮 `EngineCore`。

#### 问题 C：如果在同一调度步中，EC 驱逐刚腾出空间，KV 槽位却满了或发生高优抢占，怎么保证双级状态一致？

这正是 vLLM `EncoderCacheManager`（[encoder_cache_manager.py](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/v1/core/encoder_cache_manager.py#L137-L176) 与 [L343-L383](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/v1/core/encoder_cache_manager.py#L343-L383)）最具工程含金量的“两阶段提交”设计：

1. **规划期推测驱逐（`plan_evictions`）**：在 `_plan_encoder_inputs` 中打开 `with self.encoder_cache_manager.plan_evictions() as evictions:`，`can_allocate` 需要空间时只从 `freeable` 弹出受害者并记入 `evictions`（且先不上报给 Worker）。一旦离开 `with` 块（无论中途被 `ECConnector.prepare_encoder_inputs` 拒绝，还是后面 `kv_cache_manager.allocate_slots` 返回 `None` 导致本请求未进入 `_allocate_encoder_inputs`），`finally` 块自动按 `reversed(evictions)` 调用 `_restore_evicted_entry(mm_hash, num_embeds)`（内部执行 `self.freeable.move_to_end(mm_hash, last=False)`）把受害者按原 FIFO 顺序塞回 `freeable` 队首！
2. **提交期真正淘汰（`commit_evictions`）**：只有当 EC 规划、远程 EC 准备和 KV `allocate_slots` 全部通过后，`_allocate_encoder_inputs`（`scheduler.py` L2362–2371）才调用 `commit_evictions(pending_evictions)` 真正发出 `ECRemoved` 事件并记录 `freed`。
3. **高优抢占回滚（`try_rollback_allocations` + `rollback_pending_loads` + `restore_unused_evictions`）**：在 `PRIORITY` 调度下，如果高优先级请求为了腾 KV 块把本步刚排进的 `preempted_req` 踢出（`scheduler.py` L1027–1077），调度器先检查 `try_rollback_allocations`（若本步没有其他请求同时依赖同一 `mm_hash` 的输出或远端 `_load_holds`），再调 `rollback_pending_loads` 取消在途连接器加载；等整步结束时（L1883），再把被抢占请求原本引发但最终未使用的 EC 驱逐条目通过 `restore_unused_evictions` 从 `self.freed` 里逆序抢救回来（并同步剔除对应的 `ECRemoved` 事件）。

#### 问题 D：SGLang 如何防止 Radix Prefix Cache 把不同图片或局部残缺图像误当成同一前缀？

不同于 vLLM 在定长 KV 块哈希里附带 `("mm", identifier, rel_offset)`，SGLang 的 RadixCache 按前缀序列树匹配，它在 [prefix_identity.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/multimodal/cache/prefix_identity.py#L13-L127)、[mm_prefix_key.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_prefix_key.py#L19-L91) 与 [mm_cache_proof.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_cache_proof.py#L18-L98) 做了三重互锁：

- **前缀边界快照与非因果整请求隔离（`MediaPrefixIdentity`）**：`prefix_identity.py` 记录仅在媒体 Span 起点跳变的单调累积 SHA-256 指纹 `boundaries = ((start, prior_digest), ...)`。只要前面的图像不变，后面新追加图片只改追加点之后的指纹，前面的前缀 KV 照样安全复用；而对非因果注意力架构（`supports_causal_media_architectures` 返回 `False`），调用方直接做整请求级隔离，不启用前缀切分。
- **异常 Span 透明尾部隔离（`media_prefix_for_prompt`）**：`mm_prefix_key.py` 在构建前缀键时，如果遇到 Span 重叠、间隔区意外出现 pad token、越界（`end >= len(ids)`）、非图像模态（`Modality.IMAGE` 之外）或 pad 值校验失败（均触发 `unsafe < len(ids)`），则从第一个不可信 token 起用 `sglang-mm-opaque-suffix-v1` 把整段尾部隔离，避免误命中后续序列。
- **整页证明字（`MediaCacheProof`）**：`mm_cache_proof.py` 要求每张图起始页剩余空间能放得下 `_WORD_COUNT = 5` 个高标签 `int64` 证明字（`start % page_size + 5 <= page_size`，每个字高位打上 `_PROOF_TAG = 3 << 61` 与词表 ID 及普通 pad 彻底不交），仅在 Radix 比较视图上覆盖图像起始位置，从而在不污染真实模型输入的前提下完成 $O(\text{页数})$ 零碰撞前缀校验。

### 4.3 多级卸载（GPU → CPU `/dev/shm` → FS/Mooncake）与防死锁预留

#### 问题 E：GPU Encoder Cache 挤占 KV 显存怎么办？下沉到 CPU/SSD 后如何防止异步读写与预留互相锁死？

把大量不常立即二次命中、但近期又可能复用的视觉嵌入留在 GPU HBM，是对宝贵 KV Cache 容量最大的隐性浪费。两大引擎均将 EC 扩展成多级池：

1. **SGLang `MultiModalStaticCache._HostTier`**（[multimodal_cache.py](https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/mem_cache/multimodal_cache.py#L76-L185)）：通过 `SGLANG_VLM_HOST_CACHE_SIZE_MB` 开启一段固定锁页主机内存（`pin_memory=True`）作为环形缓冲区。每当 GPU 端 `MultiModalStaticCache` LRU 驱逐一项时，在独立 CUDA side stream 上异步把它拷贝进环形缓冲区（按 512 B 对齐、`record_stream` 保护生命周期）；同时在 `set()` 时若遇到视图切片（`storage_size > data_size`）会强制 `clone()`，防止单张缓存图片钉死整批大 Tensor 的底层存储。
2. **vLLM `ECCPUConnector` 与 `ECTieringManager`**（[cpu/scheduler/__init__.py](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/cpu/scheduler/__init__.py#L575-L760)、[tiering/scheduler.py](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/tiering/scheduler.py#L55-L134)）：
   - **一级 CPU 共享池（`ECCPUConnector`）**：所有同机 TP/PCP Worker 共享一块 `/dev/shm/vllm_ec_{instance_id}_dp{dp_rank}.mmap`，由 TP0/PCP0 异步将 GPU EC 拷入，支持 NIXL（UCX）或 MoRI-IO（AMD RDMA）零拷贝跨机 `READ`。
   - **跨请求等待阻塞防死锁（`ECCPUScheduler._reserve_admission`）**：如果等待队列头部的请求 `W` 提前抢占了 CPU EC 块，但 `W` 正好被 `max_loras` 限制或被 `KVConnector` 的异步外部 KV 查找卡住（`set_waiting_kv_lookup_blocked(W, True)`，见 `scheduler.py` L1323 & `cpu/scheduler/__init__.py` L682），继续让 `W` 霸占块就会把后续已就绪的请求全堵死。vLLM 允许正在运行的请求或其它就绪请求调用 `_reclaim_waiting_admissions` 回收被阻塞等待者的 CPU 预留，同时在 `_capacity_waiters` 里记下 `W` 的单调递增序列号；当 `W` 的 KV 查找完成解锁时，通过最小堆 `_restored_capacity_waiters` 把 `W` 放回原本的 FIFO 前排位置。
   - **二级文件系统分级与双锁禁令（`ECTieringScheduler`）**：如果配置了本地 NVMe/文件系统二级池（`ECFileSystemTierConfig` 带 `EMABackpressureDetector` 高低水位背压，防止异步写入队列拖垮盘 I/O），请求到达时 `on_new_request` 会立刻提前发起不占阻塞位置的后台预取并钉住 CPU 条目。代码里专门有一行关键注释（`tiering/scheduler.py` L63–65）：启用二级文件系统预取时**必须把 `enable_admission_reservations=False`**，因为文件系统预取本身已经为等待请求钉住了 CPU 块，再叠加 P2P 准入预留会产生无法解开的双向循环持锁死锁！
   - **跨编码器共享复用（`ECMooncakeConnector` `cross_encoder_cache`）**：在 E 池水平扩展至多个独立实例时，各编码器把连续 2D 视觉嵌入异步写回共享 Mooncake Store（支持 RAM + SSD 卸载），并通过带 `protocol:v3` 命名空间和 `store_max_pending_bytes`（默认 2 GiB）背压保护的机制在跨编码器间跳过重复 ViT 前向。

### 4.4 双级事件流与联合路由

#### 问题 F：怎么消除“P 节点已命中全部 Prefix KV，代理却仍发图片给 E 编码”的双级路由悖论？

vLLM 在 [disagg_encoder.md](https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/docs/features/disagg_encoder.md#L713-L715) 的 `Cross-Encoder Output Reuse` 一节中明确说明了当前 EPD Proxy 与 P 节点缓存之间的交互现状：**“A prefix-cache hit at P alone does not prevent the proxy from dispatching media to E.”** 当多轮对话重复携带历史图片 A、仅新增图片 B 时，若代理总是先无脑把 `[A, B]` 拆给 E 池编码，就会造成白算与冗余传输。

解决这一悖论的基础设施已经在 vLLM 主干就绪——**双事件总线**：
- **KV 事件流**：P/PD 实例在默认 `tcp://*:5558` 广播 `BlockStored` / `BlockRemoved`（详见 [12.04 多机推理路由](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md)）。
- **EC 事件流**（`--ec-events-config`，默认 `tcp://*:6558`，端口比 KV 事件高 1000 以便同机共开最多 1000 个 DP rank）：广播 `ECStored(mm_hashes, medium)`、`ECRemoved(mm_hashes, medium)` 与 `AllECCleared()`，且同时覆盖 `medium="GPU"` 与 `ECCPUConnector` 的 `medium="CPU"`。

上游路由器只需切换为**先算 P/PD 前缀命中、再裁定 E 派发范围**的联合策略：先在局部或全局前缀树上检索各 PD 副本对该请求的前缀 KV 命中长度 $L_{\text{kv}}(p)$（减去当前排队惩罚），选出最优 PD 节点 $p^*$；对请求内每个图像 Span `[start_pos, end_pos)`，只要 `end_pos <= L_kv(p*)` 就认定该图像已完整冻结在 $p^*$ 的历史 KV 中，**彻底跳过 E 池**；仅将 `end_pos > L_kv(p*)` 的增量未命中图片发往持有 `ECStored` 命中且负载最轻的 E 实例，或直接发元数据引用。

---

## 5. 工程上怎样选择与验证

### 5.1 架构拓扑与批调度选型决策

| 部署形态 | 适用负载与模型特征 | 批处理与准入配置 | 显存／缓存红线与主要代价 |
| --- | --- | --- | --- |
| **单机共置 + 阶段预算** | 中小 QPS、纯文本为主、偶发小分辨率单图（如单机开发或 8 卡低成本节点） | 开 Chunked Prefill；禁用超长图文阻塞或按 HydraInfer Alg. 1 隔离单步 `image_budget`；SGLang 设 `SGLANG_MM_VIT_MAX_PATCHES_PER_CALL` | 一旦单图编码本身耗时就逼近甚至超过 `tpot_slo_ms`（如 40 ms 以上大图），单卡共享 GPU 无法同时保住 TPOT 与 TTFT |
| **`E + PD` 异构分离** | 图像/视频高并发、多图请求频繁、ViT 编码与 LLM 解码抢算力（如 Qwen2.5-VL / InternVL） | E 设 `--mm-encoder-only` 并用 `ECCPUConnector(NIXL/MoRI-IO)` 或 `ECMooncakeConnector`；多图开 IRP 请求内并行；P 配合前缀缓存路由 | 需要高带宽互联（NVLink / RDMA）及 E 与 PD 之间 1 次嵌入传输；`ECMooncakeConnector` 目前要求 Producer 为 `TP/PP/DP=1` |
| **`E + P + D` 全三池分离** | 极长上下文多图/长视频输入且 Decode TPOT SLO 极严（如 20–30 ms） | E → P 走 EC 连接器，P → D 走 `NixlConnector`/`MooncakeConnector`；D 池开启 `DecodeAdmitCap(k, max_wait_ms)` 控并发 | 运维拓扑最复杂，需用动态注册管理 `ec_zmq_addrs` 与 KV 租约，总传输跳数变成 2 跳（E→P 与 P→D） |
| **模态组弹性池（ElasticMM）** | 昼夜／业务突发导致纯文本与图文占比剧烈漂移 | 保持 DP 为弹性扩缩粒度；按 $\min_i bt(i)$ 主动分配实例，超阈值才按 `Gain > Cost` 跨组抢占 | 抢占迁移仍有 KV 迁移代价，TP>1 模型无法轻量单卡弹缩 |

### 5.2 GPU vs CPU/SSD 编码缓存容量怎么划分才不挤垮 KV？

在单机或 `E+PD` 的消费者节点上，GPU HBM 需要在**模型权重、运行时激活、GPU `encoder_cache_size` 与 KV Cache 块池**之间瓜分。常见的反模式是把 GPU `encoder_cache_size` 配得过大：
- **GPU `encoder_cache_size` 的合理下界**：只需够容纳**“单步最大编码批 + 在途异步保存至 CPU 尚未落盘的窗口 + 同一步被多条在途请求同时引用的热图”**即可（注意 `compute_mm_encoder_budget` 会自动把过小的值抬高到至少容纳单条最大媒体 `max_tokens_per_mm_item`）。
- **把重用留给 CPU / SSD 二级池**：一旦开启 `ECCPUConnector`（`ec_cpu_bytes` 分配在 `/dev/shm`）或 SGLang `_HostTier`（`SGLANG_VLM_HOST_CACHE_SIZE_MB`）以及 `ECTieringConfig`（本地 NVMe/FS），跨请求的多轮复用意图由主机内存或 SSD 承担，省下来的每一 GiB GPU HBM 都直接转化为更多的 Decode 并发 KV 块。

### 5.3 线上排障与可观测指标清单

| 异常现象 | 首查监控指标或日志 | 根因定位与直接修正动作 |
| --- | --- | --- |
| **E→PD 频繁回退本地重算或元数据请求失败** | `vllm:ec_cpu_remote_retries_total`、`vllm:ec_cpu_remote_failures_total`、`vllm:ec_cpu_unavailable_requests_total`、`vllm:ec_mooncake_expired_transfers_total`（注：`cpu/metrics.py` 与 `mooncake/metrics.py` 注册计数器基名，Prometheus 导出追加 `_total`） | 区分 `NACK_NOT_READY`（E 的 GPU→mmap 尚未落地，适当放大重试预算或调小 E 编码批以缩短单步，防 `consumer_ack_timeout_s` 超时）与 `NACK_MISSING`（E 的 `ec_cpu_bytes` 太小提前驱逐，需扩容 `/dev/shm` 并核对 `df -h /dev/shm`） |
| **EPD 代理下 Prefix KV 命中率升了，E 池 GPU 却依然满载** | 对比 P 节点前缀命中率与 E 节点 `ec_cpu_encoder_forward_seconds` 调用次数 | 发生“双级路由悖论”：前端代理未消费 P 的前缀命中边界，将已被 KV 覆盖的历史图像仍派给 E。切换为先查询/路由 PD 前缀、仅派发增量未命中图片 |
| **启用二级文件系统缓存或高并发外部 KV 时队列突然卡死** | 观察 `waiting` 队列停滞但 GPU 利用率归零 | 检查是否在自定义连接器里同时开启了二级文件预取钉锁与 P2P 准入预留（参见 `ECTieringScheduler` 的 `enable_admission_reservations=fs_config is None` 约束），或核对 `set_waiting_kv_lookup_blocked` 是否正常触发回收 |
| **PD 分离后 Decode TPOT 在高并发突发时突刺** | SGLang `PD decode admit cap: k=... held=... guard=... wait_ms p99=...` 日志 | 启用或收紧 `--disaggregation-decode-admission-cap k`，配合 `--disaggregation-decode-admission-max-wait-ms` 避免队头饥饿 |

### 5.4 实验与测量口径边界声明

本文中引用的论文数据与本文自测的 CPU 数据属于不同测量口径，绝不能混为一谈：
- **论文实测数据**：HydraInfer（`8×H800 NVLink`，`1.5×–4×` 吞吐）、ElasticMM（`8×A800 80GB`，最高 `4.2×` TTFT 下降与 `3.2×–4.5×` 吞吐）、EPDServe（`8×A100/A800 82GB`，KV 容量 `36% -> 80%`、`2.2×`）均在多卡 GPU 节点上测得，各自基线分别为 `vLLM 0.6.x` 与扩展 `DistServe`。
- **本文 CPU 实测数据**：第 6 节与 [results.json](evidence/runs/cpu/results.json) 全部在普通 CPU（无 GPU/RDMA 设备）上通过离散事件与精确状态机仿真运行，用于严格验证**阶段优先级控制流、DP patch 切块数学上界、双级缓存回滚不变量、阻塞预留回收序保与双级联合路由逻辑**；真实生产端到端毫秒级绝对时延与 NIXL/Mooncake RDMA 传输带宽仍需在目标 GPU+NIC 集群上做闭合压测标定。

---

## 6. 代码练习

本节两道练习均可在普通 CPU 环境零额外依赖运行，完整骨架与测试见 [code/README.md](code/README.md)。

### 练习一：异构阶段批处理、SGLang DP Patch 分块与 ElasticMM 突发配比

请在 [code/exercises.py](code/exercises.py) 的结构约束下，在 [code/answers.py](code/answers.py) 中实现以下三个核心函数：

1. **`simulate_heterogeneous_batching(requests, *, policy, token_budget, image_budget, ...)`**：
   - 输入：混合 `HeterogeneousRequest` 序列（纯文本与多图混杂，含到达时间、prompt token 数、图像张数、输出 token 数与 TTFT/TPOT SLO）。
   - 要求：分别实现 `"coupled_fcfs"`（新到达多图请求的全部图像编码与 Prefill 块一起挤入当前步，产生明显 Decode 停顿）、`"stage_level"`（严格按 HydraInfer Algorithm 1：Decode 优先 → Prefill 块受 `token_budget` 约束 → 仅当本步 `prefill_tokens_step == 0` 时按 `image_budget` 调度 Encode）与 `"epd_disagg"`（独立 E 池异步编码 + `ep_transfer_ms` 传递至 PD 池）。
   - 验收：在同一 16 请求混合负载下，`coupled_fcfs` 出现 TPOT 违约且 SLO 达成率低于 `stage_level`；`stage_level` 实现 0 TPOT 违约；`epd_disagg` 进一步提升 SLO 达成率与 Goodput。
2. **`partition_vit_miss_chunks(patches, max_patches_per_rank, *, dp_shards=1, pinned_ranks=None)`**：
   - 要求：复现 SGLang `_partition_image_miss_chunks` 与 `_partition_dp_image_miss_chunks`，包含快速上界检查 `(total + (dp_shards - 1) * max_cost) // dp_shards <= max_patches_per_rank`（满足时直接免模拟整批通过并置 `used_fast_bound=True`）及贪心最轻负载分片放置。
   - 验收：所有切分后切片的各 DP 分片峰值 patch 负载严格 `<= max_patches_per_rank`。
3. **`allocate_elastic_burst_instances(groups, total_instances)`**：
   - 要求：复现 ElasticMM Eq. (1)，先为每个模态组保底分配 1 台实例，再贪心把剩余实例不断分给当前突发容忍度 $bt(i) = N_i^{\text{assigned}} / N_i^{\text{avg}}$ 最小的组。
   - 验收：对 `text_only(3.0)` 与 `multimodal(5.0)` 共 `12` 台实例，最小 $bt(i)$ 严格优于朴素 6/6 对半切分。

<details>
<summary>详解与参考答案</summary>

1. **核心思路**：见 [answers.py](code/answers.py#L139-L498)（`simulate_heterogeneous_batching`、`partition_vit_miss_chunks`、`allocate_elastic_burst_instances`）。注意 `stage_level` 的核心约束是**不让同一 GPU 步同时叠跑 Prefill 与 Encode**，且把单步 `image_budget` 锁在 `(tpot_slo_ms - decode_ms) / encode_ms_per_image` 以内；而 DP 分块快速上界公式的成立前提是无 `pinned_ranks` 约束且单个元素不超过阈值，一旦存在固定 rank 钉锁必须退回完整贪心模拟。
2. **CLI 实测数值**（见 [results.json](evidence/runs/cpu/results.json)）：
   - 16 请求混合负载（`token_budget=256`、`image_budget=1`、`encode_ms_per_image=25.0`、`tpot_slo_ms=45.0`）：
     - `coupled_fcfs`：`tpot_violation_steps=4`，`max_tpot_ms=99.49 ms`，`slo_attainment=0.0`（`0/16`），`p99_ttft_ms=465.34 ms`。
     - `stage_level`：`tpot_violation_steps=0`，`max_tpot_ms=39.50 ms`，`slo_attainment=0.875`（`14/16`），`goodput_rps=13.84 req/s`，`p99_ttft_ms=655.15 ms`（2 条多图请求因单卡排队超时 TTFT）。
     - `epd_disagg`：`tpot_violation_steps=0`，`max_tpot_ms=24.24 ms`，`slo_attainment=1.0`（`16/16`），`goodput_rps=26.01 req/s`，`p99_ttft_ms=217.25 ms`。
   - ViT DP 切分（`[256, 512, 1024, 256, 768, 512]`、`cap=1280`、`dp_shards=2`）：切为 `[0, 4)`（两卡峰值 `[1280, 768]`）与 `[4, 6)`（`[768, 512]`）；而在 `[300, 300, 300, 300]`、`cap=800`、`dp_shards=2` 下触发 `used_fast_bound=true` 整批合并。
   - 弹性突发配比（12 台实例、`text_only=3.0` vs `multimodal=5.0`）：分配为 `5 : 7`，最小突发容忍度达 **`1.40`**（优于 6:6 对半切的 `1.20`）。
3. **常见错误**：① 在 `stage_level` 中忘记“仅当 `prefill_tokens_step == 0` 才编图”，导致同一步里既跑 Prefill 又跑 Encode 再次击穿 TPOT；② 对含 `pinned_ranks` 的 DP 切分错用快速上界。
4. **运行命令**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
   PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
   ```

</details>

### 练习二：双级 KV/Encoder 一致性调度、CPU 预留防死锁回收与联合路由

请在相同规范下在 [code/answers.py](code/answers.py) 中实现以下三个工程模块：

1. **`DualCacheCoordinatedScheduler`**：
   - 模拟单步中“EC 前置检查与 `plan_evictions` → `kv_cache.allocate_slots` → 提交或原子回滚”。
   - 边界要求：① 当 `prefix_hit_tokens` 完整覆盖某图（`span.end_pos <= prefix_hit_tokens`）时跳过 EC 检查；② 当某图需要编码但超出预算或容量、且属于 `has_raw_media=False` 的纯元数据请求时立即写入 `metadata_missing_req_ids` 拒绝；③ 当 EC 预算不足导致挂起时，跳过该请求并释放已钉住的本请求 EC 命中；④ 当 `plan_evictions` 暂隐了 `freeable` 受害者，随后 KV 分配因 `needed_blocks > kv_free_blocks` 失败时，必须把受害者按逆序精确恢复回 `freeable` **队首**（同时恢复 `ec_compute_budget`）。
2. **`ECCPUAdmissionPool`**：
   - 模拟 `ECCPUScheduler` 的容量等待队列：支持 `set_waiting_kv_lookup_blocked(req_id, blocked)`、`reserve_admission` 与 `release_admission`。当阻塞等待者占据块导致后续就绪请求无法准入时，必须从被 KV 查找阻塞的等待者手里回收预留；一旦该等待者后续解锁，必须通过最小堆恢复其原 FIFO 队列头部优先级。
3. **`route_multimodal_epd_request(request, replicas, *, encode_ms_per_image, strategy)`**：
   - 对比 `"naive_e_first"` 与 `"joint_kv_first"` 两条路由策略在多轮多图请求上的决策差异，输出选择的 PD 副本、被 KV 覆盖而免编码的图像、派往各 E 副本的增量图像以及预计 ViT 编码耗时。

<details>
<summary>详解与参考答案</summary>

1. **核心思路与代码锚点**：
   - 双级一致调度见 [answers.py](code/answers.py#L499-L724)：关键是把 `pending_evictions` 收集在局部列表中，只有等全部所需图像与 KV `needed_blocks <= kv_free_blocks` 双双通过后才真正扣减并把新条目写入 `ec_cached`；任一关失败均调用 `_rollback_step_attempt` 逆序恢复被驱逐条目与原 `freeable` FIFO 顺序，并回收本请求之前阶段已扣减的计算预算 `remaining_compute_budget += scheduled_embeds`。
   - CPU 预留防死锁见 [answers.py](code/answers.py#L726-L945)：`_waiters` 维持入队递增序列号 `seq`（running 请求取负值 `-seq` 置顶）；当 `w_blocked` 被标记阻塞后，`_first_eligible_waiter` 将其从 `_eligible` 懒剔除，`_reclaim_waiting_admissions(..., only_blocked=True)` 在确认可满足需求后回收其持有块（同时禁止回收自身及活跃 running 请求）；一旦 `set_waiting_kv_lookup_blocked(..., False)` 触发，把 `(item[0], req_id)` 推入最小堆 `_restored`，使其凭原 `seq` 自动排回后到请求之前。
   - 联合路由见 [answers.py](code/answers.py#L947-L1041)：`joint_kv_first` 先按 `-(kv_prefix_hit_tokens - queue_penalty_ms)` 锁定 PD 副本，剔除 `span.end_pos <= kv_prefix_hit_tokens` 的图像并对重复 `mm_hash` 去重后，再为剩余图像优先挑出已命中 `ec_resident_hashes` 且队列最轻的 E 副本。
2. **CLI 实测结果**（见 [results.json](evidence/runs/cpu/results.json)）：
   - 双级调度步（`ec_capacity=200`, `kv_capacity=20`, `ec_compute_budget=100`, 初始 `freeable=["img_old_0"(120), "img_old_1"(60)]`）：
     - `req_partial_hit` 落入 `skipped_partial_hit_req_ids`；
     - `req_kv_oom` 暂隐 `img_old_0` 后因需要 `25 > 20` KV 块触发 KV OOM，成功将其还原（`ec_restored_hashes=["img_old_0"]`）；
     - `req_ok` 最终准入，正式淘汰 `img_old_0`，余 `ec_free_slots=40`、`kv_free_blocks=8`、`ec_freeable_queue=["img_old_1"]`。
   - CPU 预留回收：`w_blocked` 占 `6/10` 块后被标记阻塞，`r_ready` 成功回收并准入 `8` 块（余 `2` 块）；解锁后 `restored_waiter_head="w_blocked"` 精确恢复原队首序。
   - 双级路由：同一两图多轮请求下，`naive_e_first` 未感知 `pd_0` 的 `96`-token KV 命中，把两张图全发给 E 造成 **`35.0 ms`** 冗余编码；`joint_kv_first` 跳过 `img_turn1_cached` 并把 `img_turn2_new` 命中路由至 `e_0`，编码耗时降至 **`0.0 ms`**。
3. **硬件验证边界**：本练习在 CPU 上严密验证了控制面状态机与调度不变量；真实的 NIXL/MoRI-IO READ 吞吐、CUDA stream 异步 D2H 拷贝与 `EMABackpressureDetector` 磁盘延迟水线需在带 GPU/NVMe/RDMA 的真机节点实测验证。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么纯文本引擎的 Chunked Prefill 已经限制了单步 `max_num_batched_tokens`，混合跑图文请求时正在 Decode 的纯文本请求还是会出现 TPOT 抖动？ | 因为三阶段的批饱和与算力特征截然不同：ViT 编码在小 batch（如 H800 上约 6 张图）即饱和，且在 `disable_chunked_mm_input=True` 时不允许把单张高分辨率图拆跨多步计算；纯文本调度器只拿 LLM token 数估算步长，一遇到触发 ViT 前向的图像就会插入几十毫秒的整图编码脉冲（Generation Stall），把同一 GPU 步内的 Decode 请求拉爆 TPOT SLO。解决手段是阶段级预算隔离（Decode → Prefill(tau_t) → 无 Prefill 时再按图/patch 预算做 Encode）或直接把 E 拆到独立 EPD 池。 |
| **实现分析** | vLLM `Scheduler` 在遇到 Prefix Caching 命中了图像前一半、但此时 Encoder Cache 缺失或正在加载时，为什么不能直接退回图像起点或继续往下算？调度器是如何同时防止“饥饿死锁”和“错误回滚”的？ | 当 `num_computed_tokens >= start_pos` 时，前一半视觉位置的 KV 已经存在缓存中，无法在同一个请求步里倒退到 `start_pos` 之前重算纯文本，也不能拿零向量硬喂 Transformer；vLLM 因此强制把 `num_new_tokens` 设为 `0`，先释放该请求在本步已钉住的其他局部 EC 命中（`free_encoder_input`/`free`），再调用 `skip_request` 暂存本步并在步末通过 `prepend_requests` 放回 `waiting` 队首，避免在本步阻塞后续请求。同时，EC 的规划驱逐放在 `plan_evictions` 上下文中暂隐，直到 `kv_cache_manager.allocate_slots` 也成功后才 `commit_evictions`，否则逆序恢复回 `freeable` 队首，避免“EC 白驱逐、KV 却没要到块”。 |
| **方案选择** | 在 EPD 分离下，如何协同设定 `E` 的 GPU `encoder_cache_size`、`ECCPUConnector` 共享内存和 `DecodeAdmitCap`？ | 遵循“GPU 只留热窗口、CPU/SSD 承接跨请求复用、D 端控稳并发上限”三原则：① GPU `encoder_cache_size` 仅需覆盖单步最大编码批、在途异步存 CPU 窗口及多并发共享项（最小不低于 `max_tokens_per_mm_item`），省下 HBM 给 KV Cache；② 开启 `ECCPUConnector`（`/dev/shm` mmap + NIXL/MoRI-IO READ）或 `ECTieringConfig` 时注意二级文件预取与 P2P 准入预留互斥，防双锁死锁；③ D 池在突发流量下配置 `--disaggregation-decode-admission-cap k` 与 `max_wait_ms`，防止过多序列同时挤入 Decode 步拉高所有共跑请求的 TPOT。 |
| **排障验证** | 上线 EPD 分离与多级缓存后，怎么定位“P 命中率很高但 E 池算力仍居高不下”以及“高并发偶发队列全部卡死”两个故障？ | 前者是**双级路由悖论**：核对代理是否订阅了 `KVEvents(:5558)` 与 `ECEvents(:6558)`，若代理无状态先把图像打给 E 再找 P，已被 Prefix KV 覆盖的历史图片就会被白算，必须改造成先选最佳 PD 前缀长度 $L_{\text{kv}}$、仅对 `end_pos > L_kv` 的图像派发给 E；后者首先排查 `NACK_NOT_READY`/`NACK_MISSING` 计数与 `waiting` 队列阻塞状态：检查是否因等待远端 KV 查询（`ext_tokens=None`）或 `max_loras` 阻塞导致等待者死占 CPU 预留块而未触发 `_reclaim_waiting_admissions`，或者 `consumer_ack_timeout_s` 低于过大的 E 单步耗时引起超时雪崩。 |

---

## 8. 适用范围与延伸

- **教学简化与未验证部分**：本文练习中的调度仿真器在 CPU 上对各阶段耗时采用线性叠加模型，未包含真实 GPU 上的 CUDA Kernel Launch 开销、Stream 并发重叠系数、NIXL/Mooncake RDMA 跨机抖动以及 `ECCPUConnector` 在 `SIGKILL` 异常退出后 `/dev/shm/vllm_ec_*.mmap` 残留清理问题；SGLang `DecodeAdmitCap` 的真实行为依赖 Attention TP/CP 进程组跨卡同步，在开启 PP 或 decode host receive 时被官方显式禁止。
- **常见误区**：① 误以为纯文本 Chunked Prefill 开启后多模态就不会打断 Decode（未限制单图脉冲或未拆出 ViT 仍会引发 Generation Stall）；② 误以为“Prefix KV 命中率高”就会自动省掉 EPD 里的 E 池计算（不改造路由器仍会白算历史图像）；③ 在高并发场景把 GPU `encoder_cache_size` 调得越大越好（反而挤占 KV 块池、降低并发并引发频繁抢占）。
- **章节总结与后续延伸**：至此，[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) 已形成 `14.01`（VLM 动态打包与 EPD 基础）→ `14.02`（长视频与流式 VLM）→ `14.03`（异构分布式训练）→ `14.04`（媒体解码与前端 OOM 排障）→ `14.05`（异构批处理与 KV/Encoder 双级弹性缓存协同）的完整全栈工程闭环。关于跨节点 RDMA 池与分级 KV 卸载的底层存储协议细节，可进一步延伸阅读 [第 9 章：`09.02` RDMA Verbs 与 GPUDirect](../../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md) 与 [第 13 章：`13.02` 分布式 KV Cache 池](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
