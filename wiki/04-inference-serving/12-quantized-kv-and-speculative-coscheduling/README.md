---
title: "推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？"
date: "2026-12-24"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "12"
article_id: "04.12"
topics: [quantized-kv, fp8, nvfp4, speculative-decoding, tree-speculation, adaptive-verification, dynamic-batch-schedule, magicdec, qspec, vllm, sglang]
prerequisites: ["04.10", "08.06", "08.07"]
source_checked_at: "2026-12-24T11:02:30+08:00"
---

# 推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.12` ｜ 发布日期：`2026-12-24`
> 上一节：[面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享](../11-agent-sandbox-tool-use-kv-isolation/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：量化与投机解码并非彼此正交的“免费乘法”。**低比特权重量化（W4A16／FP4）会压缩单步访存时间 $T_{\text{mem}}$ 并提前算术强度脊点，使胖草稿树（如 48 节点树）在极低并发甚至 B = 8 时就撞上计算墙（$T_V/T_T$ 飙升）而倒退减速；相反，FP8（8-8.25 bit/elem）与 NVFP4（4.5 bit/elem）KV Cache 量化能成倍扩大 32K 长上下文并发上限并压低读取流量，但在中短序列大 batch 下反而会让草稿验证的边际计算斜率更快超过 KV 收益，迫使引擎按双边界动态收缩预算。** 生产引擎（`vLLM@ff04f44c` 与 `SGLang@0c28cf69`）通过三条协同路径解开这对矛盾：① 用按批量查表（`num_speculative_tokens_per_batch_size`）、EMA 滞回切换（`AdaptiveController`）或双项成本模型（`forward_ms ~ dense_ms[M] + kv_ms * num_kv_tokens`）随并发和 KV 读量自适应裁剪草稿宽度；② 用局部精度解耦（`draft_lm_head_quantization`、独立 `kv_cache_dtype` 覆盖、QSpec 互补量化或 HierSpec 树转链中间层）压缩草稿头与草稿 KV 的带宽代价，同时保持目标模型高精度无损校验；③ 将多步草稿槽位预留（`_decode_step_tokens`）与分页 NVFP4 布局对齐，避免长序列下草稿 KV 反向挤占目标并发池。

---

## 1. 从一个真实场景开始

在 [04.10 多分支树状投机解码](../10-tree-speculative-and-agentic-scheduling/README.md)、[08.06 KV Cache 量化与推理落地](../../08-quantization/06-kv-cache-quantization-and-serving/README.md) 与 [08.07 Blackwell／FP4 与微缩放量化](../../08-quantization/07-fp4-nvfp4-mxfp4-microscaling/README.md) 中，我们已经各自验证了三项单点武器：多分支树校验能在低并发把单步产出推到 3.5-4.2 个 token，FP8／NVFP4 KV 能把 32K 长上下文显存占用压到 1/2 乃至 1/3.5，W4A16／FP4 权重量化能成倍加速带宽受限的 Decode 线性层。

很多工程团队顺理成章地认为：**把 70B 模型压到 W4A16，把 KV Cache 压到 FP8 或 NVFP4，再打开 EAGLE-2／EAGLE-3 多分支树投机解码，性能应该像“乘法”一样叠加起飞。** 然而线上 70B GQA 集群（L = 80 层，H_kv = 8，D = 128，TP = 8，每卡可用 KV 池 60 GiB）一经压测，监控面板却同时报出三个反直觉现象：

1. **短序列加了 W4A16 + 48 节点树，吞吐反而比关掉树更慢**：在上下文 S = 512、并发 B = 8 的在线流量下，原本 BF16 模型配 48 节点树能跑出 1.94× 加速；把目标权重换成 W4A16 之后，48 节点树反而退化到 0.60×（直接倒亏 40% 吞吐！），换成简单 4 步单链却能稳定跑出 2.58×（这与论文 `arXiv:2505.22179v1` 在 A100 与 RTX 3090 上的实测冲突完全同源）。
2. **长上下文（S = 32,768）换上 FP8／NVFP4 KV 后，大并发反而是“草稿模型”和“树宽”拖垮整步延迟**：开启 NVFP4 KV 把单卡最大并发从 47 路猛扩到 170 路，但一旦并发上到 B = 48-160，16 节点树立即暴跌到 0.67×-0.57×；而如果草稿模型自身仍保留全长 32K KV Cache，草稿阶段的 KV 读取又会吃掉很大一部分原本省出来的 HBM 带宽（MagicDec `arXiv:2408.11049v1`）。
3. **想省草稿显存或算力，直接量化草稿模型或目标 `lm_head` 却引出“接受率坍塌”或“分布偏移”**：若为了保精度不敢量化草稿侧 152K 词表 `lm_head`，每步草稿都要搬运超过 1 GB 的 BF16 词表权重；反过来如果一刀切量化到目标侧 `lm_head`，又会把输出分布打偏，直接破坏投机解码“无损”的数学保证。

这三条现象共同指向本节唯一的主问题：

> **当权重与 KV Cache 量化（FP8／NVFP4）同时改变 HBM 容量上限、访存带宽占用与算力密度时，它如何重塑树状／链状投机解码的“内存-计算双边界”？生产级推理 Engine（vLLM 与 SGLang）又如何在动态调度预算、草稿／校验异构精度与分页 KV 池之间实现协同调优？**

---

## 2. 先补齐必要基础：拆开“权重边界”与“KV 边界”的双项账本

在 [04.09 投机解码](../09-speculative-decoding-verification/README.md) 中，我们曾使用过一个仅含权重读取的简化 Roofline：忽略 KV Cache 后，算术强度约等于总校验 token 数 $M = B \cdot N_{\text{tree}}$。**只要引入了长上下文与量化，这个单权重假设就不再够用。** 我们需要把单步校验拆成“权重访存、KV 访存、线性+注意力计算”三笔明账。

### 2.1 从可数的小数字开始：为什么压缩权重反而会“害死”胖草稿树？

先取一个一眼能心算的小账本。以 70B GQA 模型跑在 TP = 8 节点上为例（每卡分担参数量 $N_{\text{rank}} = 8.75 \times 10^9$，80 层，每卡 1 个 KV head 与 8 个 Q head，head_dim = 128），合成参考单卡硬件持续能力为有效算力 512 TFLOP/s、有效 HBM 带宽 2,560 GB/s：

1. **BF16 权重（2 B/param，短序列 S = 512）**：
   - 每卡权重总量 $W_{\text{bytes}} = 8.75 \times 10^9 \times 2 = 17.5\text{ GB}$，读一遍权重耗时 $T_W = 17.5 / 2560 = 6.8359\text{ ms}$。
   - 算力脊点对应每次读权重的计算上限：$M^* = 512\text{ TFLOP/s} / 2560\text{ GB/s} \times 1 = 200$ tokens（在只算权重线性层时）。当并发 B = 8、跑 16 节点树时，总验证 token 数 $M = 8 \times 16 = 128 < 200$，仍停留在访存受限区，此时 16 节点树吃掉了原本闲置的算力，获得 **2.92×** 加速。
2. **W4A16 权重（0.5625 B/param，含 group-128 scale，仍在 BF16 Tensor Core 计算）**：
   - 每卡权重总量压缩 3.56 倍，降到 $W_{\text{bytes}} \approx 4.92\text{ GB}$，读权重耗时瞬间跌到 $T_W = 1.9226\text{ ms}$！
   - 注意一个关键陷阱：**W4A16 压缩了权重字节，却没有把硬件算力乘以 3.56（反量化后仍走 BF16 MMA）。** 于是权重线性层的有效脊点从 $M^* = 200$ 直接左移到：
     $$M^*_{\text{W4A16}} = 200 \times \frac{0.5625}{2.0} = 56.25\text{ tokens}$$
   - 回到 B = 8：此时 48 节点树要算 $M = 8 \times 48 = 384$ tokens，已经远超 $56.25$！验证计算耗时飙到 13.26 ms（是单 token 基线 1.93 ms 的 **6.88 倍**），哪怕单步预期产出有 4.2 个 token，也被验证计算税彻底吞没，净吞吐跌到基线的 **0.60×**！

**初学者常有的误区**：认为“W4A16 让模型更快了，所以叠上树投机一定会快上加快”。事实恰恰相反——**权重量化削减的是固定访存底座 $T_W$，使单 token 基准耗时 $T_T$ 大幅降低；而多分支树验证消耗的矩阵乘算力几乎不变，结果导致论文 `arXiv:2505.22179v1`（§3.3）观测到的验证-解码比 $T_V(n)/T_T$ 剧烈膨胀，反而收窄了树投机的安全批量窗口。**

### 2.2 把 KV Cache 量化放进同一张 Roofline：为什么长上下文又会反转？

现在把上下文从 S = 512 拉长到 S = 32,768，按 [08.06](../../08-quantization/06-kv-cache-quantization-and-serving/README.md) 与 `vLLM@ff04f44c` 中 `NVFP4AttentionSpec`（[flashinfer.py#L204-L220](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/attention/backends/flashinfer.py#L204-L220)）的真实字节分布，算出 70B TP = 8 单卡每 token 的 KV 占用（本节练习一函数 `compute_kv_bytes_per_token` 实算）：

| KV 存储格式 | 单 `(token, layer, kv_head)` 构成 | 70B TP = 8 每 token 字节 | 单条 32K 请求 KV 体积 | 60 GiB HBM 最大并发 $B_{\max}$ | B = 64 单步 KV 读取流量 |
| --- | --- | --- | --- | --- | --- |
| `bf16` | $2 \times 128 \times 2\text{ B}$ | 40,960 B | 1.250 GiB | 47 路（B = 48 OOM） | 80.00 GiB |
| `fp8`（静态） | $2 \times 128 \times 1\text{ B}$ | 20,480 B | 0.625 GiB | 95 路（2.0×） | 40.00 GiB |
| `fp8_per_token_head` | $2 \times 128 \times 1\text{ B} + 8\text{ B}$（K/V FP32 scale） | 21,120 B | 0.645 GiB | 93 路 | 41.25 GiB |
| `nvfp4`（block = 16） | $2 \times (128/2 + 128/16)\text{ B} = 9/8 \times D$ | 11,520 B | 0.352 GiB | 170 路（3.6×） | 22.50 GiB |

把这笔 KV 读量加回单步时间模型，得到协同调度的核心双项 Roofline 方程：

$$T_{\text{mem}}(B, S, N_{\text{tree}}) = \frac{W_{\text{bytes}} + B \cdot (S + N_{\text{tree}}) \cdot b_{\text{kv}}}{\text{BW}_{\text{eff}}}$$

$$T_{\text{comp}}(B, S, N_{\text{tree}}) = \frac{2 N_{\text{rank}} \cdot B \cdot N_{\text{tree}} + (1 + \delta_{\text{dequant}}) \cdot 4 L H_q D S \cdot B \cdot N_{\text{tree}}}{\text{FLOPs}_{\text{eff}}}$$

$$T_{\text{step}}(B, S, N_{\text{tree}}) = \gamma \cdot T_D(B, S_D) + \max\!\big(T_{\text{mem}}(B, S, N_{\text{tree}}),\; T_{\text{comp}}(B, S, N_{\text{tree}})\big)$$

其中 $\delta_{\text{dequant}}$ 表示量化 KV 在非原生融合注意力后端（如 SM80/SM90 回退 FA2 软反量化）引入的额外解码计算开销，$S_D$ 表示草稿模型注意力读取的上下文长度。对照 MagicDec（`arXiv:2408.11049v1` Eq. 3）的加速比公式：

$$\text{Speedup}(B, S) = \Omega(\gamma, \alpha) \cdot \frac{T_T(B, S)}{\gamma \cdot T_D(B, S_D) + T_V(B, S, N_{\text{tree}})}$$

立刻可以推导两个支配大 batch 长上下文调度的核心规律：

1. **为什么长序列大 batch 下投机解码能“死而复生”（MagicDec 临界长度 $S_{\text{inflection}}$）？**
   在短序列时，$T_{\text{mem}}$ 被固定的 $W_{\text{bytes}}$ 锁死，提高 $B$ 会迅速把 $T_{\text{comp}}$ 推过 $T_{\text{mem}}$。但在 S = 32,768、B = 64 的 FP8 KV 场景下，读 KV 要 16.78 ms，远高于读 W4A16 权重的 1.92 ms！随着 $B$ 继续增大，AR 基线耗时 $T_T$ 也跟着 $B \cdot S \cdot b_{\text{kv}}$ 线性上涨，只要 $N_{\text{tree}}$ 保持精简（例如 4 步链 $N_{\text{tree}}=5$），$T_{\text{comp}}$ 仍可藏在 $T_{\text{mem}}$ 之下，使 $T_V/T_T \approx 1$。
2. **为什么开启 NVFP4 KV 后，$S_{\text{inflection}}$ 反而会被推长、草稿宽度必须重新收紧？**
   KV 从 BF16 压缩到 NVFP4 后，每 token 读取流量骤降 3.56 倍（$b_{\text{kv}}$ 从 40,960 B 降到 11,520 B），这意味着在同等 $(B, S)$ 下 $T_{\text{mem}}$ 更小了，同时注意力软反量化（$\delta_{\text{dequant}}$）抬高了 $T_{\text{comp}}$。**结果是 NVFP4 KV 一方面把并发容量 $B_{\max}$ 从 47 扩到 170，另一方面也让大并发更快撞上 $T_{\text{comp}}$ 天花板！** 因此，量化 KV 越激进，越需要与动态收缩 $N_{\text{tree}}$ / $K$ 的调度器协同。

---

## 3. 用具体例子走一遍（含双图解与 CPU 数值实验）

下面用本节 [code/run_answers.py](code/run_answers.py) 在 CPU 上可复现的真实数值（全部输出归档于 [results.json](evidence/runs/cpu/results.json)），完整走一遍 `(B, S)` 二维平面上的边界迁移，以及草稿侧不对称量化如何保住无损性。

### 3.1 二维协同工作区图解

下图展示了 `(批量 B, 长度 S)` 平面在权重量化与 KV 量化介入后的三个工作区迁移（图源：[dual-boundary-roofline-regime.mmd](figures/dual-boundary-roofline-regime.mmd)）：

```mermaid
flowchart TB
  subgraph Plane["二维协同工作区：(并发批量 B, 上下文长度 S)"]
    direction TB
    Z1["区域 A：低并发 / 短上下文（如 B=1..4, S=512）<br/>权重读取占主导（weight_bound）<br/>BF16 可承受 N_tree=48（3.36×）；<br/>W4A16 仅在 B=1..2 收益高，B=8 时 tree_48 已跌至 0.60×"]
    Z2["区域 B：中并发 / 短上下文（如 B=8..32, S=512）<br/>计算冲突区（compute_bound）<br/>W4A16/FP4 缩小权重读量 T_mem，脊点 B* 提前<br/>必须退化树宽：tree_48 -> tree_16 -> chain_k4 -> K=0"]
    Z3["区域 C：长上下文 / 大并发（如 B=48..160, S=32K）<br/>KV 带宽与容量双受限（kv_bound，MagicDec 区间）<br/>FP8/NVFP4 KV 把 max_B 从 47 扩至 95/170；<br/>草稿需配稀疏 KV（如 512）防止 T_D 随 S 膨胀"]
  end

  Q["量化干预杠杆"] --> W["权重压缩（W4A16 / FP8 / FP4）<br/>降 W_bytes，缩短 T_mem -> 脊点 B* 左移"]
  Q --> K["KV 压缩（FP8 8-8.25 bit / NVFP4 4.5 bit）<br/>降 B*S*b_kv，扩 B_max，增 S_inflection"]
  Q --> D["草稿局部量化（draft_lm_head NVFP4/FP8）<br/>目标维持高精度校验 -> 分布零偏差"]

  W -. "短序列压窄树校验窗口" .-> Z2
  K -. "长序列重塑 KV 容量与读写比例" .-> Z3
  D -. "降低 T_D 且保无损" .-> Z1
```

### 3.2 理论 Roofline 扫描：短序列冲突 vs 长序列 KV 协同

在前述 70B TP = 8 合成硬件模型下，对比四组候选投机形态：`ar_baseline`（$K=0$）、`chain_k4`（4 步单链，5 节点，产出 3.1）、`tree_16`（16 节点树，产出 3.5）、`tree_48`（48 节点树，产出 4.2）（下表数据均来自练习一解析模型实算，非真实 GPU 实测）：

| 场景配置 | 并发 B | `ar_baseline` (tok/s) | `chain_k4` 加速比 | `tree_16` 加速比 | `tree_48` 加速比 | 最优策略与瓶颈状态 |
| --- | --- | --- | --- | --- | --- | --- |
| **短序列 S = 512，BF16 权重 + BF16 KV** | 1 | 146.11 | 2.58× | 2.92× | **3.36×** | `tree_48`（`weight_bound`） |
| 短序列 S = 512，BF16 权重 + BF16 KV | 8 | 1,159.15 | 2.58× | **2.92×** | 1.94× | `tree_16`（`tree_48` 已入 `compute_bound`） |
| 短序列 S = 512，BF16 权重 + BF16 KV | 16 | 2,296.45 | **2.58×** | 2.38× | 1.04× | `chain_k4`（`tree_48` 逼近盈亏线） |
| **短序列 S = 512，W4A16 权重 + FP8 KV** | 8 | 4,091.15 | **2.58×** | 1.42× | **0.60×（减速！）** | `chain_k4`（权重变小导致胖树提前碰撞算力墙） |
| 短序列 S = 512，W4A16 权重 + FP8 KV | 16 | 8,047.19 | **1.95×** | **0.75×（减速！）** | **0.31×（减速！）** | `chain_k4`（15,698.5 tok/s） |
| **长序列 S = 32,768，W4A16 + BF16 KV** | 48 | —（OOM，maxB = 47） | — | — | — | 超出 60 GiB 容量上限 |
| **长序列 S = 32,768，W4A16 + FP8 KV** | 64 | 3,422.40 | **2.58×**（8,840.4） | 1.07× | **0.44×** | `chain_k4`（`kv_bound`：`kv_read = 16.78 ms`） |
| **长序列 S = 32,768，W4A16 + NVFP4 KV** | 64 | 5,633.76 | **1.67×**（9,390.3） | **0.64×** | **0.26×** | `chain_k4`（转入 `compute_bound`） |
| 长序列 S = 32,768，W4A16 + NVFP4 KV | 160 | 6,270.50 | **1.51×**（9,493.9） | **0.57×** | **0.23×** | `chain_k4`（仍保持 1.51× 正收益） |

再看一个常被忽略的**草稿侧 KV 瓶颈**（MagicDec 仿真，S = 32,768、B = 64、FP8 KV、草稿参数比 10%）：
- 如果草稿模型和目标模型一样读取完整 32,768 token KV，`chain_k4` 的 4 步草稿自身就要耗掉 **7.48 ms**，整步吞吐仅 **7,577.6 tok/s**（2.21×）。
- 如果只给草稿模型保留固定 512 token 稀疏窗口（例如 StreamingLLM sink + 滑窗），草稿耗时直接暴降 8.5 倍到 **0.88 ms**，吞吐跃升到 **10,129.8 tok/s**（**2.96×**）！

### 3.3 引擎协同流水图解与草稿预算微调例子

把上述控制面决策与精度解耦串成完整引擎流水线（图源：[quant-spec-coscheduling-pipeline.mmd](figures/quant-spec-coscheduling-pipeline.mmd)）：

```mermaid
flowchart LR
  subgraph Sched["1. 调度与预算决策（CPU / Triton 控制面）"]
    B["当前运行批量 B 与上下文 KV 长度"] --> VLLM_SD["vLLM 静态查表：num_speculative_tokens_per_batch_size<br/>dense_schedule[B] 随 B 缩容 K（跳过 decode padding）"]
    B --> VLLM_AV["vLLM AdaptiveVerificationManager（DSpark）<br/>拟合 forward_ms ~ dense_ms[M] + kv_ms * sum(kv_tokens)<br/>argmax(accepted / cost) -> _assign_draft_token_budget_kernel"]
    B --> SGL_AC["SGLang AdaptiveController（目前限 topk=1）<br/>BS 分桶 + AdaptiveStepSlot EMA 滞回切换 SpecRuntimeState"]
  end

  subgraph Draft["2. 异构精度草稿生成"]
    VLLM_SD --> DLH["非对称头与 KV 隔离<br/>vLLM: draft_lm_head_quantization='fp8'|'nvfp4'<br/>SpeculativeConfig.kv_cache_dtype 独立覆盖"]
    VLLM_AV --> DEE["DraftEarlyExit CUDA Graph WHILE<br/>_draft_early_exit_kernel 按边际增益早停"]
    SGL_AC --> SGL_H["SGLang: draft_lm_head_nvfp4（SM120 Marlin）<br/>refresh_nvfp4_draft_lm_head 原地刷新保图指针"]
  end

  subgraph Pool["3. 分页量化 KV 与目标无损校验"]
    DLH --> VER["目标模型按高精度 lm_head / 目标 KV 并行校验<br/>读取 NVFP4 (9/8*D B) / FP8 (2*D B) 分页池"]
    DEE --> VER
    SGL_H --> VER
    VER --> SLOT["KV 槽位回收与 EMA 反馈<br/>按 _decode_step_tokens=1+K+lookahead 预留并释放被拒槽位"]
    SLOT -. "回报 accepted_len 更新 EMA / 置信度" .-> Sched
  end
```

在 `vLLM` 的 `AdaptiveVerificationManager` 实测预算求解中（练习二 `optimize_vllm_adaptive_draft_budget`，4 条长上下文请求各 16,384 KV tokens，初始各自准备了 4 步草稿但置信度逐条递减：`[0.95..0.80]`、`[0.85..0.30]`、`[0.60..0.10]`、`[0.40..0.05]`）：
- 当系统使用较重的 **BF16 KV**（`kv_cost_ms_per_token = 0.00040`）时，读 KV 占满 26.21 ms，分摊高步长的收益很大，最优 `draft_budget = 10`（按存活概率分给 4 条请求 `[4, 3, 2, 1]`）；
- 切换到 **FP8 KV**（0.00020）后，KV 读取减半，最优 `draft_budget` 收紧到 **9**（`[4, 3, 1, 1]`）；
- 切换到最轻的 **NVFP4 KV**（0.00012）后，单步基线成本降到 12.31 ms，总速率翻倍到 0.7437 tok/ms，但因为额外验证 token 的边际计算斜率相对 KV 比重变大，最优 `draft_budget` 反而主动缩窄到 **7**（`[4, 2, 1, 0]`），直接放弃第 4 条低置信度请求的全部草稿！

---

## 4. 从原理走到当前代码（vLLM 与 SGLang 主干对照）

本节源码均于 **`2026-12-24`** 检出并固定在官方仓库 `main` 分支完整 commit：`vllm-project/vllm@ff04f44c17e4ed075e3f199ff3e4a56d57076d5b` 与 `sgl-project/sglang@0c28cf699375a2fad2714b986c0e1fb9b3fa435b`（需要说明：这是检索当日主干状态，并非所有历史稳定发行版的默认参数）。

### 4.1 问题一：vLLM 如何按并发与 KV 成本动态调整投机预算？

vLLM 当前提供**静态查表**与**在线双项成本模型**两套机制：

1. **按 batch size 查表缩容（`num_speculative_tokens_per_batch_size`）**：
   - 在 [`vllm/config/speculative.py#L2259-L2395`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/config/speculative.py#L2259-L2395)（摘录：[speculative.py-L2256-L2395.txt](evidence/upstream/vllm/speculative.py-L2256-L2395.txt)），`build_dynamic_sd_schedule_lookup` 将用户提供的区间表 `[(1, 16, 3), (32, 128, 2)]` 展开为 1-indexed 稠密数组 `dense_schedule[batch_size]`（gap 自动沿用前段 $K$，且必须从 batch_size = 1 开始覆盖）。
   - 在调度器 [`scheduler.py#L374-L384`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/core/sched/scheduler.py#L374-L384) 与 [`#L1980-L1986`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/core/sched/scheduler.py#L1980-L1986) 中（摘录：[scheduler.py-L1980-L2016.txt](evidence/upstream/vllm/scheduler.py-L1980-L2016.txt)），每轮根据实时调度请求数 `len(num_scheduled_tokens)` 查表得到 `num_spec_tokens_to_schedule`。同时注意 [`scheduler.py#L1519`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/core/sched/scheduler.py#L1519)：当开启 `dynamic_sd_lookup` 时，新 Decode 请求**不再**强行 pad 到固定 `1 + num_spec_tokens`，避免低并发下多余的空槽浪费；而 `SpeculatorCudaGraphManager.capture`（[`cudagraph_utils.py#L61-L86`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py#L61-L86)）只捕获 `(desc, K)` 实际可达的组合，防止图数量笛卡尔积爆炸。
2. **双项成本拟合 + 存活率排序（`AdaptiveVerificationManager` 与 `DraftEarlyExit`）**：
   - 在 [`adaptive_verification.py#L169-L202`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L169-L202)（摘录：[adaptive_verification.py-L169-L255.txt](evidence/upstream/vllm/adaptive_verification.py-L169-L255.txt)），`fit_verify_cost_model` 在长、短两个上下文（`long_context // 8` 与 `long_context`）下做预热回放，把单步前向时间精确拆成：
     ```python
     forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens
     ```
     源码注释一针见血地指出原因：如果不把 `kv_ms * num_kv_tokens` 拆出来，per-token 校验斜率就会错误吸收并发请求带来的 KV 读开销——而增加草稿预算只增加 `num_target_tokens`，并不增加历史 `num_kv_tokens`！
   - 运行时 `get_num_tokens`（[`adaptive_verification.py#L586-L652`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L586-L652)）对每条请求的草稿置信度做 `cumprod` 得到存活概率，全局降序排列后枚举所有 `budget`，选取使 `estimated_accepted_tokens / costs` 最大的 `draft_budget`（并通过 `get_tp_group().broadcast_object` 同步 TP 秩）；随后 GPU Triton 核 `_assign_draft_token_budget_kernel` 将非负浮点比特直接转为 `int32` 做二分查找阈值，把跨请求的全局最佳槽位分配下去。若同时启用 `draft_early_exit=True`（[`draft_early_exit.py#L257-L326`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/draft_early_exit.py#L257-L326)），草稿解码循环跑在单个 CUDA Graph `WHILE` 节点内，每走一步就直接在 GPU 上判断边际收益是否低于 `draft_stop_threshold`，无需任何 CPU-GPU 同步即可提前停止。
   - **生效边界**：截至 `ff04f44c`，[`speculative.py#L649`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/config/speculative.py#L649) 标明 `enable_adaptive_verification` 目前仅支持 `method="dspark"`，且 `draft_early_exit` 明确禁止与 `num_speculative_tokens_per_batch_size`、DP（> 1）或 PCP（> 1）混用。

### 4.2 问题二：SGLang 如何在线调整步数？为什么目前还不支持多分支树自适应？

追踪 SGLang `0c28cf69` 的 [`adaptive_spec_params.py#L25-L265`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/adaptive_spec_params.py#L25-L265)（摘录：[adaptive_spec_params.py-L25-L94.txt](evidence/upstream/sglang/adaptive_spec_params.py-L25-L94.txt)、[L145-L265.txt](evidence/upstream/sglang/adaptive_spec_params.py-L145-L265.txt)）与 [`adaptive_runtime_state.py#L69-L155`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/adaptive_runtime_state.py#L69-L155)：

1. **按 CUDA Graph 桶路由 + EMA 滞回**：`DEFAULT_ADAPTIVE_CONFIG` 先按静态 BS 边界划出四档候选步长集——`BS=1` 允许 `[1, 3, 5, 7]`，`BS=8` 收窄到 `[0, 1, 3]`，`BS=32` 收窄到 `[0, 1]`，`BS=64` 强制 `[0]`（直接退化关闭投机）。每次收到真实 `batch_size` 后，先向上对齐到最近的 CUDA-Graph 捕获桶再路由到对应的 `AdaptiveStepSlot`，每 `update_interval` 步按指数移动平均 `ema_accept_len` 结合 `down_hysteresis`（默认 `-0.25`）与 `up_hysteresis` 决定升降档；若降到 `0` 步，下次触发更新时会主动探测最小正步长，防止一旦关闭投机就永久锁死。
2. **原子状态切换（`SpecRuntimeState`）**：由于不同步数对应不同的 `draft_attn_backend`、草稿图、校验图与 `draft_extend` 图，`AdaptiveController.init_states` 在启动时只为各 BS 桶实际可达的步数剪枝捕获图，运行时在 [`eagle_worker_v2.py#L1881`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/eagle_worker_v2.py#L1881) 一次 `apply_runtime_state` 原子替换全部后端指针。
3. **当前源码边界**：[`adaptive_spec_params.py#L72-L76`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/adaptive_spec_params.py#L72-L76) 与 [`spec_info.py#L350-L352`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/spec_info.py#L350-L352) 明确限制 **`only topk=1 is supported`**，且禁止与 Attention DP、Multi-Layer EAGLE 或 Two-Batch Overlap 同开。换言之，当前 SGLang 主干会在大 batch 时按桶自动把 EAGLE 退化为链式小步或 `0`，尚未直接支持 `topk > 1` 多分支树在运行期的动态宽度切换。

### 4.3 问题三：草稿侧与目标侧的 KV／`lm_head` 怎样安全地异构量化？

在草稿生成阶段，最重的一步往往是高维隐藏状态到十几万词表的 `lm_head` 投影（以及独立草稿模型的 KV 读取）。双引擎都在主干中落地了**草稿专属非对称量化**：

1. **vLLM `draft_lm_head_quantization` 与 `SpeculativeConfig.kv_cache_dtype`**：
   - 在 [`speculative.py#L441-L448`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/config/speculative.py#L441-L448) 与 [`#L543-L558`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/config/speculative.py#L543-L558)，vLLM 允许草稿单独覆写 `kv_cache_dtype` 与 `attention_backend`（例如 [`dspark/config.py#L133-L140`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L133-L140) 在目标用稀疏 `fp8_ds_mla` 时把稠密草稿退回 `"auto"`），并提供 `draft_lm_head_quantization="fp8"|"nvfp4"` 对共享的 `lm_head` 做在线量化副本（[`eagle/utils.py#L47-L83`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/eagle/utils.py#L47-L83)）。注释一语中的：**目标模型仍用自己的高精度头校验，所以只可能影响接受长度，不会扭曲目标分布。** 相比之下，`target_lm_head_quantization` 则限定极严（仅 ROCm gfx950 上特定 TP = 2 DeepSeek-V4.1），因为它会直接改变校验分布。
2. **SGLang `draft_lm_head_nvfp4.py`**：
   - 在 [`draft_lm_head_nvfp4.py#L57-L185`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/draft_lm_head_nvfp4.py#L57-L185)（摘录：[draft_lm_head_nvfp4.py-L57-L185.txt](evidence/upstream/sglang/draft_lm_head_nvfp4.py-L57-L185.txt)），SGLang 为 SM 12.0 上的 Qwen 草稿提供在线 `quantize_nvfp4`：全局 `FP32` 缩放对齐 `448 * 6`，每 16 列算 `FP8 E4M3` 块缩放，偶数元素放低 nibble、奇数元素放高 nibble 打包进 `uint8`，经 Marlin FP4 核运行，将词表头压至约 0.28× 体积；且当 RL 权重更新后通过 `refresh_nvfp4_draft_lm_head` 原地拷贝刷新参数张量，保证已捕获 CUDA Graph 的显存指针不断裂。
3. **KV 槽位预留与混合精度分页对齐**：
   - 在调度器侧，[`scheduler.py#L409-L413`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/core/sched/scheduler.py#L409-L413) 为每条 Decode 请求按 `1 + num_spec_tokens + num_lookahead_tokens` 预留物理槽位；而在底层 KV 池侧，vLLM `NVFP4AttentionSpec` 与 SGLang `MiniMaxM3Nvfp4MainKVPool`（[`minimax_m3_nvfp4_pool.py#L352-L426`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/mem_cache/minimax_m3_nvfp4_pool.py#L352-L426)）同步切分 `k_data / k_scale / v_data / v_scale`（`head_dim // 2 + head_dim // 16`）。若部分注意力后端不原生支持 NVFP4 读（如 vLLM 非 SM100 设备走 FA2），就需要在解码路径支付软反量化代价 $\delta_{\text{dequant}}$。

### 4.4 论文方案与生产引擎实现边界对照

| 维度 | MagicDec（`2408.11049v1`） | QSpec（`2410.11305v2`） | HierSpec（`2505.22179v1`） | 生产引擎（vLLM `ff04f44c` / SGLang `0c28cf69`） |
| --- | --- | --- | --- | --- |
| 核心切入点 | 长上下文大 batch（B = 32-256）目标 KV 成为瓶颈，给草稿用 StreamingLLM 固定稀疏 KV | W4A4 草稿 + W4A16 校验并覆写 KV，解决多步推理退化且不增权重/KV 内存 | 在 EAGLE-2 与 W4A16 目标间加小中间模型把树校验转为链校验 | 按 `B` 查表缩 $K$、双项成本模型 `dense_ms + kv_ms`、EMA 滞回切换、`draft_lm_head` 量化与独立 `kv_cache_dtype` |
| 精度保证 | 与标准 SD 相同无损校验 | 贪心等价于 W4A16（论文也指出可接标准拒绝采样） | 等价于 W4A16 目标分布 | 草稿头／草稿 KV 量化仅改接受率，目标保持高精度无损校验 |
| 工程前提与未覆盖点 | 固定均匀批量与 StreamingLLM 窗口，未覆盖树校验与混批 | 依赖同权重双精度算子切换，未集成独立小草稿与连续批处理 | 需额外驻留中间模型及 prefill 摊销，主要面向 B = 1 场景 | vLLM 自适应成本预算限 `dspark`；SGLang 自适应控制器限 `topk=1` |

---

## 5. 工程上怎样选择与验证

### 5.1 协同配置选型决策表

| 业务工作负载 | 推荐目标精度 + KV 精度 | 推荐投机策略与调度动作 | 核心依据与代价 |
| --- | --- | --- | --- |
| **低并发短序列（B <= 4，S <= 2K）** | W4A16 / FP8 权重 + FP8 KV | 保持中等树或深链；**优先仅对草稿 `lm_head` 做 FP8／NVFP4 量化** | 此时仍在权重受限区；盲目把大树叠在 W4A16 上需警惕 $T_V/T_T$ 上涨 |
| **中高并发短序列（B >= 16，S <= 2K）** | W8A8 / FP8 / NVFP4 权重 + FP8 KV | 配 `num_speculative_tokens_per_batch_size` 或 `AdaptiveController`，**果断收缩至链式 $K=1\sim 2$ 或 $K=0$** | 权重量化已大幅压低 $T_{\text{mem}}$，计算脊点左移；继续开树只会烧算力 |
| **长上下文中大并发（S >= 16K，B = 32-160）** | W4A16 / FP8 权重 + **FP8 / NVFP4 KV** | **启用链式投机（$K=3\sim 4$）+ 控制草稿 KV 体积**（共享或轻量单层草稿，避免高维独立全 KV 草稿） | NVFP4／FP8 KV 释放 2-3.6× 并发槽位，但 NVFP4 在非 SM100 上需评估 FA2 反量化斜率 |
| **极低延迟 VIP 单路（B = 1，W4A16 70B）** | W4A16 权重 + BF16/FP8 KV | 减小树宽/步数（如半树 24 节点 / 3 步）或参考 HierSpec 思路 | 实测 `arXiv:2505.22179` 证明 W4A16 下半树反而比满树更快 |

### 5.2 线上常见排障与误区清单

1. **开启 W4A16／FP4 后再开 EAGLE-2 树，P99 ITL 不降反升**：
   - 核查是否把 BF16 时代的 `topk`／树节点数（如 48-60）原封不动搬到了量化模型上。用双项公式核对 $M = B \cdot N_{\text{tree}}$ 是否已跨过量化后的脊点 $M^*_{\text{eff}}$，在 vLLM 中通过 `num_speculative_tokens_per_batch_size` 随批量阶梯降 $K$。
2. **开 `nvfp4` KV Cache 后长序列并发确实翻了 3 倍，但单步延迟变慢、投机加速比缩水**：
   - 检查硬件架构与注意力后端。如 `flashinfer.py#L165-L167` 所示，SM80/SM90/SM120 设备上 NVFP4 KV 会回退到 FA2 软反量化路径，增加 $\delta_{\text{dequant}}$ 计算斜率；需对照 FP8 KV 实测 `kv_ms` 与 `dense_ms`，决定是否改用 `fp8` KV 或进一步调低高并发 $K$。
3. **误用 `target_lm_head_quantization` 或开启 `use_local_argmax_reduction` 与自适应校验冲突**：
   - 前者会改变目标校验分布（破坏严格无损性），只应量化 `draft_lm_head_quantization`；后者不物化草稿概率分布，在 `speculative.py#L1630-L1639` 会直接被 `enable_adaptive_verification` 拒绝报错。
4. **SGLang 开启 `--speculative-adaptive` 配多分支树启动失败**：
   - `adaptive_spec_params.py#L72` 当前显式要求 `speculative_eagle_topk == 1`；若需多分支树动态退化，目前需在路由网关侧按并发分流，或等待上游对 `AdaptiveController` 扩展二维 `(steps, topk)` 状态表。

---

## 6. 代码练习

本节两道练习仅使用 Python 3.9+ 标准库即可在普通 CPU 上直接运行，接口骨架在 [code/exercises.py](code/exercises.py)，参考实现在 [code/answers.py](code/answers.py)，单元测试在 [code/test_answers.py](code/test_answers.py)。

### 练习一：建立量化 KV 字节账本、双边界 Roofline 与 EMA 自适应控制器

**目标**：实现从字节账本到调度决策的完整闭环，亲手复现“短序列 W4A16 压垮 48 节点树”与“长序列 FP8／NVFP4 KV 释放并发但必须匹配轻草稿”的双边界效应，以及 SGLang 的 EMA 滞回切换逻辑。

**输入、输出与契约**（定义见 [code/exercises.py](code/exercises.py)）：
1. `compute_kv_bytes_per_token(num_layers, num_kv_heads_per_rank, head_dim, kv_format) -> int`：按 `bf16`、`fp8`、`fp8_per_token_head`（+8 B/head-tok 动态 scale）与 `nvfp4`（`head_dim % 16 == 0`，每 head 每 token 占 `9 * head_dim // 8` B）计算单卡每 token KV 字节数。
2. `evaluate_dual_boundary_step(hw, model, candidate, batch_size, seq_len) -> DualBoundaryPoint` 与 `find_optimal_spec_config(...) -> DualBoundaryPoint`：同时核算 60 GiB HBM 并发上限 `max_feasible_batch`、`weight_read_ms`、`kv_read_ms`、含反量化开销的 `verify_comp_ms`、草稿步数耗时 `draft_ms` 与相对 AR 基线的加速比，选出合法且吞吐最高的候选配置。
3. `simulate_adaptive_ema_controller(initial_steps, slot_cfg, observed_accepts_per_batch) -> List[AdaptiveStepTraceItem]`：实现 `warmup_batches`、`update_interval`、`down_hysteresis` / `up_hysteresis` 与零步探测（`old_steps == 0` 主动试探最小正步长）。

**验收条件**：
- 70B TP = 8（`80, 1, 128`）下四种格式字节数须精确等于 `40960`、`20480`、`21120`、`11520`。
- 短序列 `S=512, B=8` 时，BF16 权重下 `tree_48` 加速比须 $> 1.5\times$，而 W4A16 权重下 `tree_48` 须落入 `compute_bound` 且 $< 1.0\times$，最优策略切换为 `chain_k4`。
- 长序列 `S=32768, B=64` 时，`bf16` KV 不可行（`feasible == False`），`nvfp4` KV 最大并发须 $> 150$；草稿配 `512` 稀疏 KV 时加速比须高于全长草稿 KV。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`compute_kv_bytes_per_token`](code/answers.py#L122-L152)、[`evaluate_dual_boundary_step`](code/answers.py#L266-L318)、[`find_optimal_spec_config`](code/answers.py#L321-L341) 与 [`simulate_adaptive_ema_controller`](code/answers.py#L405-L459)。

**运行命令**：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/code/run_answers.py --output-dir wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/evidence/runs/cpu
```

**实测 CPU 结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，Python 3.9.6）**：
- 70B TP = 8 每 token KV 字节：`bf16` = 40,960、`fp8` = 20,480、`fp8_per_token_head` = 21,120、`nvfp4` = 11,520；
- 短序列 S = 512, B = 8：BF16 下 `tree_48` 跑 1.9355×、`tree_16` 跑 2.9160×；W4A16 下 `tree_48` 暴跌到 **0.5975×**（`compute_bound`），`chain_k4` 稳居 **2.5831×**；
- 长序列 S = 32,768, B = 64（FP8 KV）：全长草稿 KV 时 `chain_k4` 耗时 26.18 ms（2.2141×），开启 512 稀疏草稿 KV 后草稿耗时从 7.48 ms 降至 0.88 ms，总加速比跃升至 **2.9599×**；
- EMA 轨迹：从 `steps=5` 起步，高接受段先升至 7，随后连续零接受下经 `7 -> 5 -> 3 -> 0` 平滑退火，在步 23 重新探测回 1。

**边界条件与常见错误**：
1. **忽略 `verify_nodes` 槽位占位**：容量校验时应按 `seq_len + verify_nodes` 计入本步预留的验证槽位，否则满载边界处大树可能超出一整块物理页。
2. **`AdaptiveStepSlot` 忘记 `old_steps == 0` 的探测分支**：一旦 EMA 跌破阈值把步数降到 `0`，如果不设正步长探测且 `current_steps == 0` 期间不再更新 EMA，投机解码将被永久禁用。

</details>

---

### 练习二：实现 NVFP4 草稿词表压缩、vLLM 双项预算求解与无损校验验证

**目标**：动手验证局部精度解耦为何能同时压低草稿带宽并守住目标分布无损性，并实现 vLLM `AdaptiveVerificationManager` 的核心成本最优分配器。

**输入、输出与契约**（定义见 [code/exercises.py](code/exercises.py)）：
1. `quantize_nvfp4_block16(weight) -> Tuple[packed, block_scales, NVFP4QuantResult]`：按 16 元素分块计算 `FP8 E4M3` 局部 scale 与 `FP32` 全局 scale（对齐 `448 * 6`），用 E2M1 RTNE 量化并按 ModelOpt 约定（偶索引放低 4 bit、奇索引放高 4 bit）打包成 `uint8`，核算压缩比与相对 L2 误差。
2. `optimize_vllm_adaptive_draft_budget(...) -> AdaptiveBudgetDecision`：按存活概率乘积降序排序全部 `(req, step)` 槽位，枚举 `0..max_draft_budget`，以 `estimated_accepted / (draft_cost_ms + kv_cost_ms_per_token * sum(kv_lens) + verify_cost_table[non_draft + budget])` 最大化求解最优总预算和每请求分配。
3. `simulate_quantized_draft_acceptance(target_probs, draft_probs, num_trials, seed, *, quantized_target_probs=None)`：用修正拒绝采样对比“仅量化草稿头（目标精确）”与“量化目标头（有偏）”相对真实目标分布的 TV 距离。

**验收条件**：
- `[64, 64]` 合成矩阵经 `quantize_nvfp4_block16` 打包后总字节压缩比须 $< 0.30$（相对 BF16 压缩 3.5 倍以上），且对 `K % 16 != 0` 抛出 `ValueError`。
- 高 KV 成本（`0.00060`）与低 KV 成本（`0.00005`）下，高置信度请求分配的草稿数须始终不低于低置信度请求，且低 KV 成本场景会更早因验证计算斜率收紧总草稿预算。
- 60,000-100,000 次 Monte-Carlo 中，仅量化草稿相对真实目标分布 TV 距离须 $< 0.01$，而量化目标校验头 TV 距离须 $> 0.10$。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`quantize_nvfp4_block16`](code/answers.py#L546-L583)、[`optimize_vllm_adaptive_draft_budget`](code/answers.py#L639-L708) 与 [`simulate_quantized_draft_acceptance`](code/answers.py#L731-L769)。

**实测 CPU 结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：
- `[64, 64]` NVFP4 打包：BF16 8,192 B 压缩到 2,308 B（2,048 B packed + 256 B scale + 4 B global scale），压缩比 **0.2817**（约 3.55×），相对 L2 误差 0.0866；
- vLLM 预算求解扫描：从 `bf16_kv_heavy`（kv_cost = 0.0004）切到 `fp8_kv_medium`（0.0002）再到 `nvfp4_kv_light`（0.00012），单步速率从 0.3124 tok/ms 升到 0.7437 tok/ms，最优 `draft_budget` 随之从 10（`[4, 3, 2, 1]`）收紧至 9（`[4, 3, 1, 1]`）再到 **7**（`[4, 2, 1, 0]`）；
- 100,000 次 Monte-Carlo 校验：仅量化草稿头 TV = 0.000600（`accept_rate` = 0.9396，无损）；若把偏移传导到目标校验头，TV 骤升至 **0.151580**（严重有偏）。

**需要额外硬件验证的结论**：本机无 NVIDIA GPU，上述 CPU 验证均采用纯标准库离散与数值仿真，未覆盖实际 GPU 上 Marlin FP4 反量化吞吐、FlashInfer `trtllm-gen` SM100 与 FA2 SM90 的真实内核耗时差以及 `torch.compile` / CUDA Graph 切换延迟。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么把模型权重从 BF16 量化到 W4A16 之后，单卡反而更容易在更小的 batch 上因为开多分支树（如 48 节点）而降速？ | W4A16 把权重访存时间 $T_W$ 压低约 3.56 倍，但反量化后计算仍走 BF16 Tensor Core，算力上限不变，导致算术强度拐点 $M^*$ 从 200 左移至 ~56。胖树把验证 token 放大 $N_{\text{tree}}$ 倍，使验证算力相对基准时间 $T_V(n)/T_T$ 剧增，吞掉单步多接受的收益。 |
| **基础解释** | 同样是 KV Cache 量化，为什么说它既“帮了”长序列大 batch 投机解码，又在某个区间“逼着”你缩减投机步数？ | 它把单请求 KV 体积压缩 2-3.5 倍，让原本在 BF16 下 OOM 或完全被 KV 带宽锁死的大并发成为可能（扩大 $B_{\max}$）；但在中等长度下，降低 $b_{\text{kv}}$ 也缩短了单步固定读耗时，提高 $S_{\text{inflection}}$，并让验证阶段的边际计算斜率更快超过 KV 摊销收益，从而迫使最优 `draft_budget` 收窄。 |
| **实现分析** | vLLM 的 `AdaptiveVerificationManager` 为什么在拟合验证耗时时要显式拆出 `kv_ms * num_kv_tokens`，而不是直接按总 token 数拟合一条曲线？ | Decode 注意力会读取批内全部请求的全部历史 KV，增加并发请求数会同时抬高 `num_kv_tokens`，而给已有请求多批几个草稿 token 只增加 `num_target_tokens` 却不增加历史 KV。如果把 KV 读取成本混进 per-token 校验斜率，调度器会严重高估草稿验证的边际代价，导致过早砍掉本应盈利的草稿槽位。 |
| **实现分析** | SGLang 的 `AdaptiveController` 和 `draft_lm_head_nvfp4` 分别解决了什么工程痛点？各自有什么当前限制？ | `AdaptiveController` 通过启动期剪枝捕获多个 CUDA Graph `SpecRuntimeState` 并用 EMA 滞回切换步数，避免了每次调 $K$ 都破坏 CUDA Graph；但目前限制 `topk == 1` 且不支持 DP 注意力。`draft_lm_head_nvfp4` 在 SM12.0 上只把草稿侧大词表头压成 Marlin FP4 并支持原地指针刷新，既降了草稿带宽又保住目标侧校验无损。 |
| **方案选择** | 线上部署 70B W4A16 服务于长上下文（32K+）与高并发（B = 64+），在“直接全量 EAGLE-2 树”、“MagicDec 稀疏草稿 KV + 链式”和“HierSpec 分层”之间怎么选？ | ① 高并发（B = 64+）直接放弃大树，选择 **FP8／NVFP4 目标 KV + 精简链式草稿（$K=3\sim 4$）+ 稀疏或共享轻量草稿 KV**（MagicDec 思路），避免树验证撞计算墙；② 若是极低并发（B = 1-2）且必须用 W4A16，可参考 HierSpec 中间桥接或把 EAGLE 树宽减半并降低深度。 |
| **排障验证** | 线上同时开启 `kv_cache_dtype="nvfp4"` 和 `enable_adaptive_verification=True`（或动态 $K$），出现尾延迟锯齿或启动报错如何排查？ | ① 启动报错：核对是否混用了不兼容组合（如 `draft_early_exit` 与 `num_speculative_tokens_per_batch_size` 互斥、`use_local_argmax_reduction` 与自适应冲突、SGLang `topk > 1` 与 `--speculative-adaptive` 冲突）；② 尾延迟锯齿：检查是否因非 SM100 设备回退到 FA2 软反量化抬高了 `kv_ms`、或者因动态 $K$ 跨出已捕获 `(desc, K)` CUDA Graph 桶而落回 eager 执行。 |

---

## 8. 适用范围与延伸

### 简化假设与未验证边界

- **教学模型简化**：练习一的双项 Roofline 假设权重/KV 访存与计算完全重叠（`max(T_mem, T_comp)`），未计入草稿扩展（draft-extend）阶段搬移与 CUDA Graph 切换微秒级气泡；练习二 NVFP4 量化以纯 Python 标量还原 E4M3 与 E2M1 RTNE 舍入，未包含 SM100 `tcgen05` 的 `128×4` Swizzle 排布耗时。
- **未执行的实测项**：本机无 NVIDIA GPU（纯 CPU Python 3.9.6 验证），所有微秒／毫秒级真实内核吞吐数据引自一手论文（`arXiv:2408.11049v1`、`arXiv:2410.11305v2`、`arXiv:2505.22179v1`）并已明确标注实验硬件平台（A100／L20／RTX 3090）。
- **引擎版本边界**：所有源码分析固定于 `vllm@ff04f44c` 与 `sglang@0c28cf69`（`2026-12-24` `main`），其中 `dspark` 自适应预算、NVFP4 KV 与 `draft_early_exit` 仍处于快速迭代期，部署前需按目标发行版重新核对参数支持矩阵。

### 前置回顾与延伸阅读

- **前置小节**：[04.10 多分支树状投机解码与异步 Agentic 调度](../10-tree-speculative-and-agentic-scheduling/README.md) · [08.06 KV Cache 量化与推理落地](../../08-quantization/06-kv-cache-quantization-and-serving/README.md) · [08.07 Blackwell／FP4 与微缩放量化](../../08-quantization/07-fp4-nvfp4-mxfp4-microscaling/README.md)
- **延伸阅读**：[03.04 Symbolic Shapes、Inductor 与 CUDAGraphTrees](../../03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) · [12.04 多机推理 KV 路由与成本建模](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md)

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
