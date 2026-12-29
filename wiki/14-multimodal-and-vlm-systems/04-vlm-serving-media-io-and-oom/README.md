---
title: "多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？"
date: "2026-12-16"
timezone: "Asia/Shanghai"
status: published
chapter: "14-multimodal-and-vlm-systems"
section: "04"
article_id: "14.04"
topics: [VLM Serving, Media Decoding, Video Decoders, P0/P1 Cache Drift, ShmTensorArena, Encoder Budget, OOM Protection, TTFT Diagnosis]
prerequisites: ["07.01", "12.04", "14.01"]
source_checked_at: "2026-12-16T11:01:00+08:00，固定 vLLM main (56fd4fe2，最新标签 v0.36.0rc0)"
---

# 多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？

<!-- textbook-nav -->
> 所属章节：[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) ｜ 本节编号：`14.04` ｜ 发布日期：`2026-12-16`
> 上一节：[14.03 多模态 VLM 分布式训练与 Packing](../03-vlm-distributed-training-and-packing/README.md) ｜ 下一节：[14.05 多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同](../05-vlm-heterogeneous-batching-and-dual-cache-coordination/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：多模态 VLM 上线压测时，GPU 往往并没有跑满，TTFT 抖动与深夜 OOM 绝大多数来自“进模型之前”和“多进程交界处”的四类隐形耦合：**① 解码与单线程预处理队头阻塞**——默认 OpenCV 每请求通过 `spawn` 子进程池隔离 FFmpeg 崩溃、且 `BaseRenderer._mm_executor` 为保证缓存时序和 `numba` 线程安全强制 `max_workers=1`，把重度视频解码与归一化的 CPU 算力／PCIe 流量全堵在前端；**② P0/P1 跨进程缓存翻倍或幽灵漂移**——开多 API Server 或多 DP（非外部 LB）时系统自动退回独立 `processor_only` 缓存（主机内存按 `A + DP` 倍放大），而在镜像 LRU 模式下 P0 影子与 P1 接收端因驱逐顺序差异发生漂移时，必须靠 `EngineCore` 汇总全部 `mm_cache_miss_hashes` 触发前端批量失效才能避免反复重试甚至乒乓活锁；**③ 突发解码与 NVDEC 跨进程抢占 VRAM**——畸形视频帧会在分配前被 `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` 拦截，但切换到 `pynvvideocodec` 硬件解码时，每个 API Server 都会在引擎 KV 池之外另占约 `1.8 GiB` CUDA 上下文与解码表面，且单次解码需要 `3×` 原始帧容量的 `MultiModalGPUMemoryPool` 租约；**④ 编码预算与剖析失配 OOM**——跳过启动剖析（`--skip-mm-profiling`）或放任超长多图突发同时入批，会击穿 `EncoderCacheManager` 与预留显存边界。本文基于固定版本 `vllm` `main`（`56fd4fe2`）逐段拆解六段式 TTFT 归因与全链路排障护栏。

前置阅读：[07.01 DataLoader 输入流水线与分阶段计时](../../07-training-data-and-optimization/01-dataloader-input-pipeline/README.md)、[12.04 多机推理路由、扩缩容与成本建模](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md)、[14.01 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [14.01](../01-vlm-inference-pipeline-and-epd/README.md) 与 [14.02](../02-long-video-and-streaming-vlm/README.md) 中，我们把单个多模态请求的 ViT 动态打包、视频采样与 EPD 分离路径跑通了。然而当你把一套基于 `vllm serve` 的图文／短视频问答服务真正推上生产（比如 `4×80 GB` GPU、`TP=4` 或 `DP=2, TP=2`，前端挂着高并发视频标签与多轮截图会话）时，监控面板常会同时报出四类“看起来像模型慢，实际全是系统工程债”的故障：

1. **GPU 利用率只有 `35%`，P99 TTFT 却飙到 `1.2 s`**：`nvidia-smi` 看 GPU 经常空等。抓剖面才发现，请求把一半以上时间花在了下载视频、FFmpeg 解码、Pillow 缩放、`AutoProcessor` 转 `bf16` 以及向 `4` 个 TP Worker 重复广播 `380 MiB` 张量的 CPU 与主机内存总线上。
2. **一加 `--api-server-count 2` 主机内存瞬间翻倍，退回单进程又冒出 `MultiModalCacheMissError`**：运维同学按 [全书总目录](../../index.md) 给多核机器开了多 API Server 缓解单进程瓶颈，结果每份 `4 GiB` 的 `mm_processor_cache_gb` 悄悄复制成了 `(A + DP) × 4 GiB`；切回单进程 `lru` 镜像缓存后，日志里偶尔又警告 `P0/P1 cache drift; returning a retryable response`。
3. **切换到 GPU 硬解（NVDEC）后，压测跑到一半突然 `CUDA out of memory`**：明明算好每帧只占几兆字节，为什么 `pynvvideocodec` 一开就吞掉几 GiB KV Cache？为什么 `64` 帧 `1080p` 视频明明过了请求解码检查，却在 `--mm-ipc-gpu-memory-gb 1` 时直接拒绝？
4. **平时好好的服务，一遇到用户一次传 `16` 张大图就整机 OOM 或卡死**：要么是启动时为了快开了 `--skip-mm-profiling`，要么是 `--limit-mm-per-prompt` 形同虚设，多个大编码请求撞在同一步把激活峰值顶爆。

这四类线上事故收束为今天唯一的主问题：

> **多模态推理服务上线时，怎样拆解前端解码／预处理、P0/P1 缓存与传输、后端编码与 Prefill 的全链路开销，定位并消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移以及前端／编码突发 OOM？**

---

## 2. 先补齐必要基础：vLLM V1 的 P0/P1 进程边界与六段式 TTFT 账本

在翻具体代码之前，必须先把多模态服务里“谁在哪个进程干活、占哪块内存”看清楚。纯文本推理请求从 HTTP 进来几乎只做字符串分词（几百微秒），但多模态请求在到达 GPU 前要跨过三个进程层级（核验自 `vllm` `56fd4fe2` [arch_overview.md](../../index.md) 对应上游设计文档 L67–118）：

- **P0 前端进程（API Server，`A` 个进程）**：跑 FastAPI 与 `AsyncLLM` / `BaseRenderer`。它负责两件重活——先用异步连接池下载并解码图像／视频（`MediaConnector` + `global_thread_pool`），再调用 Hugging Face `AutoProcessor` 生成张量与占位符，并维护**发送端处理器缓存（Sender Cache）**。
- **P1 引擎核心进程（EngineCore，`DP` 个进程）**：跑调度器（`Scheduler`）、KV Cache 块池与**接收端处理器缓存（Receiver Cache）**。P0 与 P1 通过 ZMQ 通信；多 `TP` 时，P1 再经 `MessageQueue` 把张量广播给同组的所有 GPU Worker。
- **GPU Worker 进程（`DP × PP × TP` 个进程）**：真正持有权重、ViT 编码缓存（`EncoderCache`）和 KV Cache，并执行模型前向。

为什么把媒体解码和 `AutoProcessor` 放在 P0，而不是全塞进 GPU 进程？因为解码一张损坏的 MP4 或下载一个慢速图床链接可能阻塞数百毫秒甚至引发 FFmpeg 原生段错误（`SIGSEGV`），绝不能让它堵死 P1 的每步调度循环（busy loop）。但也正因 P0 和 P1 进程隔离，引发了缓存同步、IPC 拷贝和显存跨进程争抢三类系统问题。

先把本文高频术语就地定义清楚：

- **P0/P1 镜像缓存（Key-Replicated Mirrored Cache）**：在 `lru` 模式下，P1 在进程内存里存处理后的真实张量，P0 只在**影子缓存（Shadow Cache）**里存相同的 `mm_hash` 和字节大小元数据；P0 影子命中时只发 `data=None` 和更新后的提示词位置，省掉重复张量 IPC 拷贝。
- **P0/P1 缓存漂移（Cache Drift）**：当 P0 影子缓存认为某 `mm_hash` 仍在 P1 缓存中（于是发 `data=None`），但 P1 因为独立驱逐顺序或启动／重入时序已经把该条目淘汰时，P1 既没收到数据又查不到缓存，只能触发重试恢复。
- **解码内存门控与前端 GPU 租约（Decode Budget Gate & IPC GPU Lease）**：前者在分配解码帧数组前按像素尺寸预扣主机内存上限（`VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`），防止解压炸弹打爆 Host RAM；后者在使用 NVDEC 等前端 GPU 解码器时，从引擎 KV 预算里划出一块隔离 VRAM，并用信号量按峰值倍数（`3×`）预借租约。
- **六段式多模态 TTFT 分解**：排障时绝不能只盯着总 `time_to_first_token_seconds`，而要按请求生命周期拆成六段累加：

$$\text{TTFT} = T_{\text{fetch+decode}} + T_{\text{proc+cache}} + T_{\text{ipc+h2d}} + T_{\text{queue}} + T_{\text{enc}} + T_{\text{prefill}}$$

其中 $T_{\text{fetch+decode}}$ 是下载与图像／视频解码，$T_{\text{proc+cache}}$ 是 `AutoProcessor` 与处理器缓存查改，$T_{\text{ipc+h2d}}$ 是 `P0→P1→Worker` 跨进程传输与 Host-to-Device 拷贝，$T_{\text{queue}}$ 是调度队列与编码预算等待，$T_{\text{enc}}$ 是 ViT 前向，$T_{\text{prefill}}$ 是 LLM 首轮因果填充。

```mermaid
flowchart LR
  subgraph P0["P0 前端进程 (API Server x A)"]
    direction TB
    MC["MediaConnector<br/>global_thread_pool (8线程)<br/>+ VLLM_MEDIA_CACHE"] --> GATE["解码门控 & 后端<br/>opencv(spawn隔离) / torchcodec<br/>pynvvideocodec(3x租约+池)"]
    GATE --> MMEX["_mm_executor(max_workers=1)<br/>串行化保证 P0/P1 时序与 numba 安全"]
    MMEX --> P0C["P0 发送端缓存<br/>LRU 影子(仅存大小) / SHM RingBuffer"]
  end

  subgraph IPC["进程间传输 (ZMQ / SHM)"]
    direction TB
    U8["mm_device_do_normalize=True<br/>仅传 uint8 (流量减半)"] --> ARENA["可选 ShmTensorArena (TP>1)<br/>8x256MB, 1写 + N零拷贝视图"]
  end

  subgraph P1["P1 核心与执行 (EngineCore x DP + Worker x TP)"]
    direction TB
    P1C["P1 接收端缓存<br/>LruKeyReplicatedReceiverCache<br/>miss 汇总全部 hash 抛 CacheMissError"] --> SCHED["Scheduler + MultiModalBudget<br/>EncoderCacheManager 引用计数 + FIFO"]
    SCHED --> GPU["GPU Worker<br/>FusedMMInputNorm -> ViT -> LLM<br/>KV容量已扣除 mm_ipc_gpu_memory_gb"]
  end

  P0C -->|"LRU命中发 data=None<br/>SHM发句柄(addr,id,sig)"| IPC
  IPC --> P1C
  P1C -. "P0/P1 漂移: mm_cache_miss_hashes<br/>queue_mm_cache_invalidations 单次重发" .-> P0C
```

---

## 3. 用具体例子走一遍：四笔必须亲手算清的容量与流转账本

在读源码前，先用四组能口算的最小数值走一遍真实计算，所有数字均可在配套 [CLI 脚本](code/run_answers.py) 中直接复现（输出归档于 [results.json](evidence/runs/cpu/results.json)）。

### 3.1 账本一：一段 `32` 帧 `1080p` 视频的解码门控、归一化膨胀与 `TP=4` IPC 流量

设线上最常见的短视频样本为 **`32` 帧 `1080p`（`1920×1080`）RGB 图像序列**，单卡集群配置 `TP=4`、`available_kv_cache_bytes = 40 GiB`：

1. **原始 `uint8` 帧体积与请求级门控**：
   $$B_{\text{raw}} = 32 \times 1080 \times 1920 \times 3\text{ B} = 199{,}065{,}600\text{ B} \approx 189.84\text{ MiB}$$
   vLLM 默认请求解码预算 `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES = 715,827,880 B`（约 `682.67 MiB`，对应单张最大像素限制图按 `4 B/pixel` 计算）。`32` 帧（`189.84 MiB`）可以通过门控；但如果突发一个 **`128` 帧 `1080p` 视频**（`796,262,400 B ≈ 759.38 MiB`），在分配大数组之前就会被 `charge_sampled_frames` 直接拦截（`759.38 MiB > 682.67 MiB`）。
2. **CPU 归一化 vs. GPU `FusedMMInputNorm` + `ShmTensorArena`**：
   - **传统 CPU 归一化路径**（`mm_device_do_normalize=False`）：CPU 除 `255` 并减均值除方差后转成 `bf16`（`2 B/elem`），单份张量膨胀为 **`398,131,200 B`（`379.69 MiB`）**；在 `TP=4` 下经 ZMQ out-of-band 广播给 `4` 个本地 Worker 读者，总主机搬运流量达到 `4 × 379.69 =` **`1,592,524,800 B`（`1,518.75 MiB`）**！
   - **优化路径**（默认 `mm_device_do_normalize=True` + 可选 `--enable-shm-tensor-arena`）：P0 只传未归一化的 `uint8`（`199,065,600 B ≈ 189.84 MiB`），张量尺寸恰好落在 Arena 分流窗口 `[8 MiB, 256 MiB]` 内，EngineCore 只做 **`1` 次多线程 memcpy** 写入共享槽位，`4` 个本地 Worker 直接取**零拷贝 pinned 视图**并由 Triton 算子在 GPU 上边算 `fp32` 归一化边写 `bf16`。总主机搬运量从 `1,518.75 MiB` 降到 **`189.84 MiB`（整整省下 `8×` 搬运流量）**。

### 3.2 账本二：开启 NVDEC（`pynvvideocodec`）后的 VRAM 隐形扣减与 `3×` 租约陷阱

如果 CPU 解码扛不住，你想把 `32` 帧／`64` 帧 `1080p` 视频切到 `pynvvideocodec` 硬件解码，配置 `api_server_count=1`、`hw_decoders=2`、`max_width=3840, max_height=2160`、`mm_ipc_gpu_memory_gb=1.0`，从 `40 GiB` 可用 KV 显存里会先被划走多少？

1. **解码器表面 + CUDA 上下文常驻预留**（与请求并发无关，按 API 进程数线性放大）：
   - 按 `PYNVVIDEOCODEC_DECODER_CACHE_SIZE = 2` 计算最大 `4K` 表面需求：`3840 × 2160 × 3 × 2 = 49,766,400 B`（`47.46 MiB`），低于默认基线 `128 MiB`，因此取 `decoder_bytes = 128 MiB`。
   - 单个 API Server 常驻开销：`2 × 128 MiB + 1.8 GiB = 256 MiB + 1,843.2 MiB ≈ 2.05 GiB`（精确 `2,201,170,739 B`）。
   - 加上原始帧信号量池 `1.0 GiB`（`1,073,741,824 B`），总扣减 **`3,274,912,563 B`（约 `3.05 GiB`）**，KV Cache 实际只剩 **`36.95 GiB`**。如果盲目把 `--api-server-count` 升到 `4`，仅 NVDEC 上下文与表面就要吃掉 `4 × 2.05 = 8.20 GiB` VRAM！
2. **`3×` 租约倍增（为什么 `64` 帧过了 CPU 门控却被 `1 GiB` NVDEC 池卡死）**：
   `pynvvideocodec` 在解码并转成连续 `NHWC` 的瞬间，GPU 上会同时存活 `3` 份帧批张量（DLPack 原生帧、`torch.stack`、`.permute().contiguous()`），因此申请信号量要乘以 `_PYNVVC_LEASE_MULTIPLIER = 3`：
   - 对 `32` 帧 `1080p`：`3 × 189.84 MiB = 569.53 MiB <= 1,024 MiB`，单 API 进程放行；但若开了 `2` 个 API 进程（`1 GiB` 均分给每进程 `512 MiB`），立刻报错超限！
   - 对 `64` 帧 `1080p`（`398,131,200 B ≈ 379.69 MiB`）：虽然满足 `379.69 MiB <= 682.67 MiB`（CPU 解码门控放行），但 `3 × 379.69 MiB = 1,139.06 MiB`（`1,194,393,600 B`）超过了 `1,073,741,824 B`（`1.0 GiB`），必须把 `--mm-ipc-gpu-memory-gb` 调至 `2.0 GiB`（此时前端总预留升至 `4.05 GiB`，剩余 KV 降至 `35.95 GiB`）才能通过。

### 3.3 账本三：P0/P1 镜像 LRU 漂移为什么会“单错重试变活锁”？

假设处理器缓存总容量只有 `100 MiB`，当前 P0 影子缓存按顺序存有 `[imgA(40), imgB(40), imgC(20)]`（满额 `100 MiB`），而 P1 接收端此前因另一并发／重排序列插入过 `imgD(60)`，导致 P1 实际只剩 `[imgB(40), imgD(60)]`（`imgA` 与 `imgC` 已被 P1 悄悄驱逐）。现在来了个包含 3 张图的新请求 `[imgA(40), imgC(20), imgB(40)]`：

```mermaid
sequenceDiagram
  autonumber
  participant Client as 客户端 / AsyncLLM
  participant P0 as P0 前端 (BaseRenderer + SenderCache)
  participant P1 as P1 引擎 (EngineCore + ReceiverCache)

  Note over P0,P1: 初始状态：容量 C=100 MiB<br/>P0 影子=[imgA(40), imgB(40), imgC(20)]<br/>P1 实际=[imgB(40), imgD(60)]（imgA、imgC 已被淘汰）
  Client->>P0: 请求携带 [imgA(40), imgC(20), imgB(40)]
  P0->>P0: 影子缓存全部命中（仅存尺寸元数据）
  P0->>P1: 发送 (imgA, None), (imgC, None), (imgB, None)
  P1->>P1: get_and_update_features 遍历有序特征<br/>汇总全部缺失 hash: ["imgA", "imgC"]
  P1-->>P0: EngineCoreOutput(finish_reason=ERROR,<br/>mm_cache_miss_hashes=["imgA", "imgC"])
  P0->>P0: output_handler 调用 queue_mm_cache_invalidations<br/>下次预处理前批量 invalidate("imgA"), invalidate("imgC")
  Client->>P0: 单次重发相同请求
  P0->>P1: 仅重传 (imgA, 40MB), (imgC, 20MB)；imgB 仍发 None
  P1->>P1: 淘汰 imgD(60)，存入 imgA、imgC 并命中 imgB
  P1-->>Client: 1 次重试完成自愈，正常推理返回
```

注意一个极反直觉的细节（已在 [run_answers.py](code/run_answers.py) 实算验证）：如果 P1 在遇到第一个缺失项 `imgA` 时就直接报错中断（fail-fast，只上报 `["imgA"]`），会发生什么？
1. 第 1 次重试：P0 失效 `imgA` 后重发 `(imgA, 40), (imgC, None), (imgB, None)`。为了防止新插入的张量把本请求其他还没读取的命中项挤出缓存，P1 的 `get_and_update_features` 会把 `data=None` 的条目排在有载荷的条目之前检查——于是 P1 先检查 `(imgC, None)` 并再次报错，**根本没来得及把 `imgA` 写回 P1**！
2. 第 2 次重试：P0 失效 `imgC` 后重发 `(imgA, None), (imgC, 20), (imgB, None)`（因为上次 P0 已经重新把 `imgA` 记入影子缓存！），P1 又先撞上 `(imgA, None)` 缺失并中断——**两项之间陷入无限乒乓活锁**！
3. 而 vLLM 现行实现**先遍历完请求全部特征，把所有漂移项汇总成 `["imgA", "imgC"]` 再统一抛出 `MultiModalCacheMissError`**，于是 P0 一次性将两项同时失效，**`1` 次重试即彻底自愈**。

### 3.4 账本四：多请求并发下的 `EncoderCacheManager` 引用计数与预算抬升

再看编码器侧的突发 OOM 防线：假设配置 `max_num_batched_tokens = 2048`，但业务偶尔发来一段占 `4,096` token 的视频：
- 若未设置 `disable_chunked_mm_input=True`，`compute_mm_encoder_budget` 会把 `encoder_compute_budget` 和 `encoder_cache_size` 同步抬升到 **`4,096` tokens**；若同时开了 `disable_chunked_mm_input=True`，启动阶段就会直接抛出 `ValueError` 拒绝起服（免得运行期卡死）。
- 运行时若请求 `r1` 在多轮对话里两次引用同一视频 `vid1`（占 `2,048` 槽位，总缓存 `4,096`），`EncoderCacheManager` 的 `request_hash_refs["r1"]["vid1"] = 2`。当第 1 个占位区间调度完释放后，引用计数降为 `1`，`vid1` **不会**进入 `freeable`；此时新请求 `r2` 要 `2,500` 槽位会被拒绝准入等待下一轮，直到 `r1` 的第 2 处引用也释放、`vid1` 进入 `freeable` 并被 FIFO 驱逐后，`r2` 才以剩余 `1,596` 槽位安全准入——避免“前半段刚算完就被自己后半段或别人踢掉”的缓存抖动与重复编码。

---

## 4. 从原理走到当前代码（固定 `vllm` `56fd4fe2`）

本节源码路径、默认常量与行号全部核验自 `vllm` `main` 分支 [`56fd4fe2`](https://github.com/vllm-project/vllm/tree/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00)（当前最新 tag 为 `v0.36.0rc0`，`main` 超前该 tag `86` 个提交；未合入稳定发布的实验性开关会在文中显式标注）。

### 4.1 媒体加载、视频解码后端与单线程预处理瓶颈从哪来？

为什么提高 `VLLM_MEDIA_LOADING_THREAD_COUNT` 有时依然解不了多图／视频预处理排队？追踪 `MediaConnector` 到 `BaseRenderer` 的两段线程模型就一清二楚：

1. **第一段（并发下载与解码，多对多并发）**：
   - 在 [connector.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/media/connector.py) L49–52，`MediaConnector` 使用模块级 `global_thread_pool`（默认 `VLLM_MEDIA_LOADING_THREAD_COUNT = 8`）并行执行 HTTP 下载（可选 `VLLM_MEDIA_CACHE` 磁盘 LRU 缓存，L277–389）与媒体解码；
   - 默认视频后端 `opencv`（[opencv.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/video_decoders/opencv.py) L43–158）会懒创建 `spawn` 上下文的 `ProcessPoolExecutor`（进程数等于 `VLLM_MEDIA_LOADING_THREAD_COUNT`）。之所以**不惜用跨进程 Pipe 也要 `spawn` 隔离**，注释 L79–81 写得非常直白：OpenCV/FFmpeg 解析畸形容器时可能原生段错误（`SIGSEGV`），出进程运行能让进程池崩溃映射为请求级 `ValueError` 而保住 API Server 监听进程不挂；
   - `torchcodec` 后端（[torchcodec.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/video_decoders/torchcodec.py) L73–134）则在进程内按 `NHWC` 构建 `VideoDecoder` 并在调用 `get_frames_at` 时释放 Python GIL 批量解码，支持 `seek_mode="approximate"` 跳过全流扫描和 `num_ffmpeg_threads` 抑制线程超订；图像端也已支持 `image_backend="torchcodec"`（直接出 CHW `uint8` 张量，跳过 PIL 转换）。
2. **第二段（`BaseRenderer._mm_executor` 强制单线程串行化）**：
   - 媒体解码完成后，真正运行 `AutoProcessor` 和写入 P0 缓存的是 [base.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/renderers/base.py) L172–178：文本分词走多 worker 的 `_executor`，但**所有多模态预处理统一走 `ThreadPoolExecutor(max_workers=1)` 的 `_mm_executor`**！
   - 源码注释 L175–177 与 L389–407 解释了两个硬约束：**①** `mm_processor_cache`（尤其是 `lru` 镜像的 `get_and_update`）必须按与发送到 P1 完全一致的顺序更新，多线程并发会破坏 P0/P1 驱逐时序；**②** 部分视觉模型（如 Kimi K2.5）预处理进入非线程安全的 `numba` workqueue 并行区，并发访问会触发 `Fatal Python error: Aborted`。
   - **直接工程后果**：在单个 API Server 进程里，哪怕 CPU 有 `64` 核，**`AutoProcessor` 阶段在同一时刻也只能跑 `1` 个请求**！因此 vLLM 把耗时的像素 `/255` 与均值方差归一化剥离出去，默认开启 `mm_device_do_normalize=True`（[mm_processing.md](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/docs/design/mm_processing.md) L43–139）：P0→P1→GPU 全程只传 `1 B/elem` 的 `uint8` 原始像素，到 GPU 上再由 Triton 算子 `fused_mm_input_norm_triton` 在寄存器里用 `fp32` 算完一次写出 `bf16`。在 `TP>1` 下，还可加实验性开关 `--enable-shm-tensor-arena`（[shm_tensor_arena.md](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/docs/design/shm_tensor_arena.md) L101–237），把 `[8 MiB, 256 MiB]` 的大连续 CPU 张量分流到 `8 × 256 MiB` 的锁页共享内存槽位，把多读者拷贝降为 `1` 次写 + `N` 个零拷贝 DMA 视图。

### 4.2 前端解码预算、NVDEC 预留与 `3×` 租约信号量怎样协同防 OOM？

为了既不让畸形长视频撑爆 Host RAM，又不让前端 GPU 解码偷走引擎 KV Cache，vLLM 建了两套互补门控：

1. **请求级解码字节门控（Host RAM 防线）**：
   - 在 [base.py (media)](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/media/base.py) L21–88 与 [video_decoders/base.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/video_decoders/base.py) L31–100，每个请求创建 `MediaDecodedBudget`（上限 `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES = 715,827,880 B`）。
   - 所有视频解码器在读出流宽高与采样帧数后、**真正分配整段像素张量前**，先调 `check_frame_pixel_limit(width, height)` 与 `charge_sampled_frames(n, width, height)`；OpenCV 子进程池甚至专门通过双工 `Pipe` 在子进程分配帧前先向父进程同步扣款（[opencv.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/video_decoders/opencv.py) L67–98），避免子进程把整机内存吃光。
2. **前端 GPU 显存隔离与 `3×` 信号量租约（NVDEC VRAM 防线）**：
   - 当使用 `pynvvideocodec` 时，Worker 启动测算 KV 容量必须经过 `reserve_mm_ipc_gpu_memory`（[gpu_ipc_memory.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/gpu_ipc_memory.py) L155–267）：先从 `available_kv_cache_memory_bytes` 扣除 `raw_frame_reserved_bytes = int(mm_ipc_gpu_memory_gb * GiB)`，再乘以 `api_server_count` 扣除每进程独立的解码器表面与 `PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES`（`1.8 GiB`）。
   - 同时每个 API Server 进程用 `maybe_init_mm_gpu_ipc_pool`（L127–152）把 `mm_ipc_gpu_memory_gb` **均分**初始化为阻塞字节计数信号量 `MultiModalGPUMemoryPool`。在 [pynvvideocodec.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/video_decoders/pynvvideocodec.py) L79–87 与 L680–699，解码前按 `raw_frame_bytes * _PYNVVC_LEASE_MULTIPLIER`（`3` 倍）申请租约——单请求超池总大小直接报错（`ValueError`），并发突发超剩余额度则线程阻塞排队，从而把峰值稳死在预留隔离带内；另外 `_get_decoder_caps`（L141–151）用 `lru_cache` 缓存设备能力查询，消除了每次约 `180 ms` 且全程持 GIL 的驱动阻塞。

### 4.3 P0/P1 处理器缓存何时退化、如何引发漂移并单轮自愈？

打开 [factories.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/cache/factories.py) L23–47，决定多进程缓存行为的关键分支非常清晰：

```python
is_ipc_supported = parallel_config._api_process_count == 1 and (
    parallel_config.data_parallel_size == 1
    or parallel_config.data_parallel_external_lb
)
if not is_ipc_supported:
    return "processor_only"
```

- **退化放大**：只要开启多 API Server（`_api_process_count > 1`）或内部负载均衡的多 DP（`data_parallel_size > 1` 且未启用外部 LB），跨进程一对一镜像或单写多读环形缓冲无法对齐，vLLM 只能静默退化为各进程各自持有完整的 `MultiModalProcessorOnlyCache`！此时不仅主机内存变成 `mm_processor_cache_gb × (api_server_count + data_parallel_size)`，而且每次跨进程都要完整序列化并传输处理后的张量。
- **SHM 缓存边界（`mm_processor_cache_type="shm"`）**：[shm.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/cache/shm.py) L64–170 在 `/dev/shm` 上建单写多读 `SingleWriterShmObjectStorage`（FIFO 环形缓冲，P0 只发 `(address, monotonic_id, signature)` 句柄，Worker 端通过 `shared_worker_lock` 直接读共享内存）。但它有两个重要边界：**①** 单个对象超过 `mm_shm_cache_max_object_size_mb`（默认 `128 MiB`）会跳过共享内存并退回普通传输（附带警告）；**②** 缓冲满且所有旧条目都被未完成请求 `touch` 保护时触发 `MemoryError` 降级为不缓存。
- **LRU 漂移自愈闭环（`mm_processor_cache_type="lru"`）**：
  1. P0 发送端（[lru.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/cache/lru.py) L30–92）命中时返回 `(None, prompt_updates)`；
  2. P1 接收端（[base.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/multimodal/cache/base.py) L449–516）先把同一请求内重复出现的 `data=None` 副本用局部 `request_payloads` 兜底（防止 P0 按模态分组遍历、P1 按 prompt 位置重排时把刚入队的重复项误判成漂移），并对真正缺失的条目收集**全部** `missing_mm_hashes` 抛出 `MultiModalCacheMissError`；
  3. `EngineCoreProc`（[core.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/engine/core.py) L2380–2385、L2483–2516）捕获异常并回传 `EngineCoreOutput(finish_reason=FinishReason.ERROR, mm_cache_miss_hashes=err.mm_hashes)`；
  4. `AsyncLLM._run_output_handler`（[async_llm.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/engine/async_llm.py) L941–950）在发布错误前先调用 `renderer.queue_mm_cache_invalidations(missing_hashes)`，确保下次 `_process_multimodal` 进入时由 `_drain_mm_cache_invalidations`（[base.py (renderers)](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/renderers/base.py) L471–500）把陈旧影子条目全清掉（注：在 `OutputProcessor.process_outputs` L841–852 中，`detokenizer is None` 的 pooling 路径会附带生成 `RequestError(code="multimodal_cache_miss", retryable=True)`，而普通生成路径返回 `finish_reason="error"` 与 `mm_cache_miss_hashes`）。

### 4.4 后端编码预算剖析与运行期突发 OOM 防线

最后看 GPU 侧编码预算如何避免突发 OOM：
1. **启动期预算解析与驻留剖析**：[encoder_cache_manager.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/core/encoder_cache_manager.py) L485–542 的 `compute_mm_encoder_budget` 计算：
   $$\text{encoder\_compute\_budget} = \max(\text{max\_num\_encoder\_input\_tokens},\; N_{\text{item}}^{\max})$$
   $$\text{encoder\_cache\_size} = \max(\text{requested\_cache\_size},\; N_{\text{item}}^{\max})$$
   在 [model_runner.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/worker/gpu/model_runner.py) L1173–1183，除非显式传 `--skip-mm-profiling`，否则启动时会按 `MultiModalBudget` 构造满预算 dummy 编码批运行 `profile_encoder_cache`（[encoder_runner.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/worker/gpu/mm/encoder_runner.py) L113–183），并用 `reserve_encoder_cache_residency`（[utils.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/worker/utils.py) L768–790）在显存里临时补齐 `encoder_cache_size - compute_batch_tokens` 的驻留缺口。**如果跳过剖析，这一步预留与最大单批激活峰都会被错误分给 KV Cache，遇上多图并发必炸 OOM。**
2. **运行期准入与反压**：[scheduler.py](https://github.com/vllm-project/vllm/blob/56fd4fe27ba2c5f14df354b9c731fc9978b4fc00/vllm/v1/core/sched/scheduler.py) L2374–2550 与 `EncoderCacheManager.can_allocate` 确保每步实际编排的编码 token 数不超过 `encoder_compute_budget` 且驻留总数不超过 `encoder_cache_size`，装不下时先把 `num_new_tokens` 回退至图片之前（`disable_chunked_mm_input=True` 时）或延后调度，把突发脉冲拆平进多个调度步。

---

## 5. 工程上怎样选择与验证

### 5.1 媒体解码与处理器缓存选型矩阵

| 维度 | 默认方案 | 进阶优化方案 | 适用条件与收益来源 | 代价与失效边界 |
| --- | --- | --- | --- | --- |
| **视频解码后端** | `opencv`（`spawn` 进程池） | `torchcodec`（CPU GIL 外批量解码）或 `pynvvideocodec`（NVDEC 硬解） | 高分辨率/高帧率视频压低 CPU 占用与 `T_fetch+decode`；`pynvvideocodec` 配合 `keyframe_sampling="nearest"` 跳过 GOP 遍历 | `pynvvideocodec` 每 API 进程固定预留 `~1.8 GiB` CUDA 上下文 + 解码表面，并受 `3×` 租约与 `api_server_count` 分片约束；流式源宜改用 `deepstream` |
| **像素归一化路径** | CPU 归一化（`mm_device_do_normalize=False`） | **GPU 融合归一化（默认 `True`：`FusedMMInputNorm`）** +（Nemotron 可选 CV-CUDA `device_resize`） | 释放 P0 CPU，P0→P1→GPU 传输量直接减半（`uint8` vs `bf16`）；Triton 核内 `fp32` 精度无损 | 仅支持清单内架构；开 `device_resize` 需额外 `cvcuda` 依赖及 `512 MiB` 暂存预算 |
| **处理器缓存与多进程** | `mm_processor_cache_type="lru"`（`4 GiB`） | 单 API / 外部 LB 下用 `shm` + `TP>1` 可试 `--enable-shm-tensor-arena` | `shm` 免去 P1 重复存张量与多 Worker ZMQ 拷贝，且无 P0/P1 LRU 漂移；`ShmTensorArena` 进一步把溢出大张量降为 `1` 次拷贝 + pinned DMA | 多 API Server 或内部 LB 多 DP 下强制退回 `processor_only`（主机内存按 `A + DP` 放大）；`shm` 单对象超 `128 MiB` 绕过缓存，且受 `/dev/shm` 容量限制 |
| **OOM 防护防线** | 仅靠 `gpu_memory_utilization` | 保持开启 `mm_profiling` + 显式设 `--limit-mm-per-prompt` + 控 `--max-num-seqs` + `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | 启动期预留激活与驻留槽位，入口按帧数/像素拦截超限请求，调度器按 `encoder_compute_budget` 限步流 | 若必须设 `--skip-mm-profiling`，需手动降 `gpu_memory_utilization`（如 `0.85 -> 0.75`）并严格压低 `--max-num-batched-tokens` |

### 5.2 线上 TTFT 六段拆解与排障 SOP

面对 `vllm:time_to_first_token_seconds` 飙高，开启 `--observability-config '{"enable_mm_processor_stats": true}'` 后可激活 P0 的 `MultiModalTimingRegistry`（记录 `get_mm_hashes`、`get_cache_missing_items`、`apply_hf_processor`、`merge_mm_kwargs`、`apply_prompt_updates`）与 Worker 端 `EncoderTimingStats`（`encoder_forward_secs`、`num_encoder_calls`），按以下顺序五分钟定位根因：

1. **先看 `T_fetch+decode` 与 `T_proc+cache`（占 TTFT > 40% 且 GPU 闲置）**：检查是否仍在用默认 `opencv` 硬扛多路 `1080p` 视频、`mm_processor_cache` 命中率是否接近 `0`（例如未传稳定 `uuid` 或超 `128 MiB` 触发 `shm` bypass），以及是否因单进程 `_mm_executor(max_workers=1)` 排队导致请求积压——此时优先切 `torchcodec`/`pynvvideocodec`、检查 `mm_device_do_normalize=True`，或在外部 LB 前拆多 API 实例（注意同步调小单实例缓存配额防内存爆炸）。
2. **再看 `T_ipc+h2d` 与重试率（日志出现 `P0/P1 cache drift`）**：若出现大量 `MultiModalCacheMissError` 警告，说明 `mm_processor_cache_gb` 相对于高并发图体积过小造成频繁驱逐漂移，优先增大缓存容量或切 `shm`；若 `TP=4/8` 下大图 H2D 毛刺明显，检查 `mm_device_do_normalize` 并评估 `--enable-shm-tensor-arena`。
3. **最后看 `T_queue`、`T_enc` 与 VRAM OOM**：若运行期突发 OOM，先核查三件事——① 是否误开了 `--skip-mm-profiling`；② 是否在启用 `pynvvideocodec` 时漏配或低估 `--mm-ipc-gpu-memory-gb`（记住乘 `3×` 租约与 `api_server_count` 均分）；③ 同一批内并发的视频总 token 是否超过了 `encoder_cache_size`，必要时收紧 `--limit-mm-per-prompt`、降低 `--max-num-seqs`，或按 [14.01](../01-vlm-inference-pipeline-and-epd/README.md) 迁移至 EPD 分离架构。

---

## 6. 代码练习

本节两道练习均可在普通 CPU Python 环境中零 GPU 依赖运行，配套骨架见 [exercises.py](code/exercises.py)，完整参考答案见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)。

### 练习一：多模态解码门控、IPC 流量与 NVDEC VRAM 预留账本

给定视频工作负载 `VideoWorkloadSpec(num_frames, height, width, channels=3)` 与服务拓扑配置 `ServingTopologyConfig`（含 `api_server_count`、`data_parallel_size`、`tensor_parallel_size`、`data_parallel_external_lb`、`mm_processor_cache_gb`、`mm_processor_cache_type`、`mm_device_do_normalize`、`enable_shm_tensor_arena`、`video_backend`、`hw_decoders`、`max_decoder_width/height`、`mm_ipc_gpu_memory_gb`、`available_kv_cache_bytes`、`max_media_request_decode_bytes`），请实现 `evaluate_media_budget(workload, config) -> MediaBudgetReport`：

- **输入与输出**：输入上述两个不可变配置类；输出 `MediaBudgetReport`，包含请求级解码门控是否放行、`uint8` 原始字节与 IPC 载荷字节、Worker 搬运份数与总 IPC 流量、解析后的处理器缓存模式（`disabled` / `processor_only` / `lru` / `shm`）及主机内存总占用、单 API 进程可用的前端 GPU 池大小、NVDEC `3×` 租约字节及是否放得下、前端共扣减的 VRAM 字节与剩余 KV 显存。
- **约束条件**：
  1. 严格复现 `vllm/multimodal/cache/factories.py` 的 `_get_cache_type` 分支与 `gpu_ipc_memory.py` 的 `reserve_mm_ipc_gpu_memory` 扣减公式（若扣减后剩余 KV `<= 0` 必须抛出 `ValueError`）；
  2. `ShmTensorArena` 仅在 `enable_shm_tensor_arena=True`、`tensor_parallel_size > 1` 且载荷处于 `[8 MiB, 256 MiB]` 时把搬运份数降为 `1`；
  3. 当 `mm_device_do_normalize=False` 时按 `bf16`（`2 B/elem`）计载荷。
- **验收方式**：运行 `test_media_decode_gate_and_ipc_arena`、`test_nvdec_vram_reservation_and_3x_lease_boundary` 与 `test_processor_cache_mode_resolution` 全部通过。

<details>
<summary>详解与参考答案</summary>

1. **核心思路**：见 [answers.py](code/answers.py#L220-L324)（`_resolve_cache_mode`、`_compute_nvdec_reservation_bytes`、`_compute_host_cache_bytes` 与 `evaluate_media_budget`）。先算 `raw_bytes = num_frames * height * width * channels` 并检查是否超过 `max_media_request_decode_bytes`；再按 `mm_device_do_normalize` 决定每元素 `1 B` 或 `2 B`，并用 `[8 MiB, 256 MiB]` 窗口判断是否分流进 `ShmTensorArena`；最后分别核算 `(A + DP)` 倍主机缓存占用与 `raw_frame_reserved + A * (decoder_bytes * hw_decoders + 1.8 GiB)` 的前端 VRAM 扣减。
2. **CLI 实测数值**（已归档于 [results.json](evidence/runs/cpu/results.json)）：
   - `32` 帧 `1080p` 在 `TP=4` 下，从 CPU 归一化 `bf16`（总流量 `1,592,524,800 B`）切换到 `uint8 + ShmTensorArena`（`199,065,600 B`），总 IPC 搬运流量下降 **`8×`**；`128` 帧 `1080p`（`796,262,400 B`）被 `715,827,880 B` 门控拦截（`decode_gate_passed=false`）。
   - `pynvvideocodec` + `hw_decoders=2` + `4K` 表面上限 + `1.0 GiB` 信号量池在 `1` 个 API 进程下扣减 **`3,274,912,563 B`（`3.05 GiB`）**；`32` 帧（`3× = 597,196,800 B`）通过，而 `64` 帧（`398,131,200 B` 过了 CPU 门控，但 `3× = 1,194,393,600 B > 1,073,741,824 B`）在 `1.0 GiB` 池下失败，调高至 `2.0 GiB` 后通过。
   - 当 `api_server_count=2, data_parallel_size=2, data_parallel_external_lb=False` 且设 `shm` `4.0 GiB` 时，自动回退为 `processor_only`，主机缓存总占用放大为 **`17,179,869,184 B`（`16 GiB`）**。
3. **常见错误**：把 `mm_ipc_gpu_memory_gb` 乘以 `api_server_count`（源码中原始帧预算由多 API 进程**均分**，真正按进程数倍增的是解码器表面与 `1.8 GiB` CUDA 上下文）；或忘记 `nvdec_lease` 的 `3×` 倍数。
4. **运行命令**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
   PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
   ```

</details>

### 练习二：P0/P1 漂移单轮自愈、编码器引用计数准入与六段 TTFT 诊断

请在同一体系下实现以下三部分工程核心组件：

1. **`simulate_p0_p1_cache_drift_recovery(p0_initial_items, p1_initial_items, capacity_bytes, request_items)`**：构建按字节计容的 P0 影子 LRU 与 P1 接收端 LRU（即 `MirroredProcessorCacheCluster`），严格复现 `BaseMultiModalReceiverCache.get_and_update_features`（请求内相同 `mm_hash` 的 `data=None` 副本通过 `request_payloads` 局部恢复、对真漂移条目汇总全部缺失哈希后交由 P0 `invalidate` 重试），并与“遇到首个缺失即抛错中断（`collect_all_misses=False`）”的退化路径对比重试次数与收敛性。
2. **`resolve_encoder_budget(...)` 与 `EncoderAdmissionPlanner`**：复现 `compute_mm_encoder_budget` 的预算抬升与 `disable_chunked_mm_input` 校验，以及 `EncoderCacheManager` 的 `request_hash_refs` 多处引用计数保护与 `freeable` FIFO 驱逐机制。
3. **`diagnose_vlm_ttft_bottleneck(trace)`**：接收 `TTFTTraceSample`（`fetch_decode_ms`、`processor_cache_ms`、`ipc_h2d_ms`、`scheduler_queue_ms`、`encoder_forward_ms`、`llm_prefill_ms`），计算总延迟、主导阶段与占比、次要阶段，并返回针对性的 vLLM 调优杠杆列表；若总延迟 `<= 0` 抛出 `ValueError`。

<details>
<summary>详解与参考答案</summary>

1. **核心思路与代码锚点**：
   - P0/P1 缓存漂移与自愈见 [answers.py](code/answers.py#L367-L533)：`send_request` 中 P0 按组遍历命中发 `None`、P1 按 prompt 位置重排并优先调度不含局部载荷的条目；`collect_all_misses=True` 在单次前向中收集全部 `drifted_hashes`，而 `False` 会因在存入已带载荷项前提前中断而在多个漂移项间出现乒乓活锁。
   - 编码预算与引用计数准入见 [answers.py](code/answers.py#L536-L662)：`EncoderAdmissionPlanner` 用 `request_hash_refs[req_id][mm_hash]` 追踪同一请求对同一媒体的多次出现，仅在最后一次 `release_occurrence` 后才把条目放回 `freeable` 并恢复 `num_freeable_slots`。
   - 六段 TTFT 诊断见 [answers.py](code/answers.py#L665-L720)：按耗时降序（同值按阶段名字典序稳定决胜）给出主导与次要瓶颈并映射至具体参数。
2. **CLI 实测结果**（见 [results.json](evidence/runs/cpu/results.json)）：
   - 漂移场景 `p0=[imgA(40), imgB(40), imgC(20)]` vs `p1=[imgB(40), imgD(60)]`、请求 `[imgA, imgC, imgB]`：汇总上报 `initial_drifted_hashes=["imgA", "imgC"]` 后 **`batched_retries=1`（`batched_succeeded=true`）**，而单点中断路径陷入活锁（`single_miss_attempts=4, single_miss_succeeded=false`）。
   - 多处引用场景：`r1` 两次引用 `vid1(2048)`（总容量 `4096`），释放第 1 次后 `r2` 申请 `2500` 槽位被正确拒收（`admit_r2_while_pinned=false`），释放第 2 次后成功驱逐 `vid1` 并准入（`admit_r2_after_last_free=true`, `final_free_slots=1596`）。
   - TTFT 示例（总计 `740.0 ms`，其中 `fetch_decode=420.0 ms`）：准确诊断主瓶颈为 `fetch_decode`（占比 `0.5676`）、次瓶颈为 `processor_cache`。
3. **硬件验证边界**：本练习在 CPU 精确验证了控制面容量算术、LRU 驱逐时序与 TTFT 分段归因逻辑；真实的 CUDA 上下文占用（会随驱动、CUDA 版本与 `PyNvVideoCodec` 版本变化）、NVDEC 硬解帧率提升幅度以及 `ShmTensorArena` 的 `cudaHostRegister` 耗时均需在目标 NVIDIA GPU 节点实测标定。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么 vLLM V1 明明在 `MediaConnector` 里开了 `8` 个线程加载媒体，到了 `BaseRenderer._mm_executor` 却又强制 `max_workers=1`？这会不会成为性能瓶颈？ | 会成为高并发多图预处理瓶颈，但这是刻意的安全与一致性约束：一是镜像 `mm_processor_cache` 要求 P0 `get_and_update` 与 P1 严格保序，多线程并发会打乱 LRU 状态导致大量漂移；二是部分模型（如 Kimi K2.5）视觉预处理会进入非线程安全的 `numba` workqueue。缓解路径是：① 默认开启 `mm_device_do_normalize=True` 把归一化卸载到 GPU；② 用 `torchcodec` 在 GIL 外完成图像／视频解码；③ 水平扩多 API Server（注意这会让缓存退回 `processor_only`）。 |
| **实现分析** | P0/P1 开启 `lru` 镜像缓存后，发生漂移时如果 P1 遇到第一个缺失的 `mm_hash` 就直接返回报错重试，为什么不仅慢而且可能死循环？ | 结合 `BaseMultiModalReceiverCache.get_and_update_features` 的执行顺序看：P1 为了防新插入张量驱逐同请求还没读的命中项，会把 `data=None` 项排在带载荷项之前处理。如果 `imgA` 和 `imgC` 同时漂移，第一次重试 P0 只重传 `imgA` 而 `imgC` 仍发 `None`，P1 先检查到 `imgC` 缺失就抛错中断、跳过了存入 `imgA`，下次 P0 又重传 `imgC` 却把 `imgA` 发成 `None`，产生乒乓活锁。因此必须一次遍历汇总全部 `missing_mm_hashes`，让 P0 批量 `invalidate`。 |
| **方案选择** | 什么时候应该用 `--mm-processor-cache-type shm`？它和 `--enable-shm-tensor-arena` 是一回事吗？ | 不是一回事，两者解决不同边界：① `mm_processor_cache_type="shm"` 替代 P0/P1 镜像 LRU，把 HF Processor 输出存进 `/dev/shm` 环形缓冲，避免重复传输和 P0/P1 漂移（前提是单 API 进程且单对象 `<= 128 MiB`）；② `--enable-shm-tensor-arena` 是 `MessageQueue`（EngineCore→同机多 TP Worker）层的实验性零拷贝加速，当 `TP>1` 且单次步骤广播的大张量（`[8 MiB, 256 MiB]`）未命中缓存或携带原生像素时，把 `N` 份传输拷贝变成 `1` 次拷贝 + `cudaHostRegister` 锁页 DMA。 |
| **排障验证** | 线上切到 `pynvvideocodec` 硬解视频后，偶尔发生 OOM 或请求被直接拒掉怎么排查？ | 按三步核对：① 算显存账：检查 `--api-server-count` 是否过高，因为每个 API 进程会单独占 `~1.8 GiB` CUDA 上下文 + `hw_decoders × max(128 MiB, 2×3×W×H)` 表面；② 查 `3×` 租约：确认单视频 `num_frames × H × W × 3 × 3 <= mm_ipc_gpu_memory_gb / api_server_count`（`64` 帧 `1080p` 就需 `> 1.11 GiB`，`1 GiB` 预算会直接拒绝）；③ 核对是否误加了 `--skip-mm-profiling` 或未开 MPS 导致上下文切换与激活峰值超标。 |

---

## 8. 适用范围与延伸

- **教学简化与未验证部分**：本节 CPU 练习基于真实源码常数构建，未在本机无 GPU 环境下实测 `PyNvVideoCodec` 实际解码吞吐、`FusedMMInputNorm` Triton 核耗时或 `ShmTensorArena` 相对于当前 `_reduce_tensor` out-of-band 通道的端到端延迟增益（上游设计文档 `shm_tensor_arena.md` 也明确标注其表格数字测于旧版 in-band pickle 基线，与当前 `main` out-of-band 基线的精确 A/B 仍在补充中）。
- **常见误区**：① 误以为 `--mm-processor-cache-gb 4` 集群一共只占 `4 GiB` 主机内存（多 API / 非外部 LB 多 DP 时总量为 `4 × (A + DP)` GiB）；② 误以为开了 `pynvvideocodec` 就完全不占 KV Cache 空间；③ 为了加快服务启动盲目开启 `--skip-mm-profiling` 却不调低 `gpu_memory_utilization`。
- **章节回顾与后续延伸**：至此，[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) 规划的 `14.01`—`14.04` 四节全部闭环，覆盖了推理异构打包与 EPD 分离、长视频与无限流式 KV、异构分布式训练与混合梯度同步，以及服务化媒体 I/O 与 OOM 全链路排障；进一步跨节点传输与分布式存储细节可回溯 [第 9 章：RDMA 网络与集合通信](../../09-networking-and-rdma/README.md) 与 [第 13 章：AI 存储系统与分级 KV Offload](../../13-storage-and-kv-offload/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
