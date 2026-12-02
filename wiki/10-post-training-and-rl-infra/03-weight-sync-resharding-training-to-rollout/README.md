---
title: "每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "10-post-training-and-rl-infra"
section: "03"
article_id: "10.03"
topics: [rlhf, weight-sync, resharding, nccl-broadcast, bucketed-transfer, fsdp, tp, verl]
prerequisites: ["05.03", "05.04", "05.05", "10.02"]
source_checked_at: "2026-12-02T15:27:22+08:00"
---

# 每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎？

<!-- textbook-nav -->
> 所属章节：[第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）](../README.md) ｜ 本节编号：`10.03` ｜ 发布日期：`2026-12-02`
> 上一节：[Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) ｜ 下一节：[长尾 Rollout 与异步 RL 流水线](../04-long-tail-rollout-async-rl-pipeline/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在 RLHF／GRPO 后训练中，训练引擎与 Rollout 推理引擎同时存在**并行拓扑失配**（如训练 `FSDP / TP=8, PP=4` vs 推理 `TP=4, PP=1` 多副本）、**精度与张量布局失配**（FP32 主权重、Megatron 交错 `linear_qkv` vs vLLM 融合 `qkv_proj`／`gate_up_proj`）和**瞬时显存墙**（70B BF16 整模型重聚需约 `130.39 GiB` 临时缓冲，直接打爆 80 GiB H100）。现代系统（以 `verl` 与 3D-HybridEngine 为代表）通过**三阶段流水线**——（1）流式命名／布局转换与低精度导出、（2）定长分桶双缓冲流水线（`bucket_size_mb` 常取 `512–2048 MiB`，将瞬时 HBM 锁死在 `2 × B`）、（3）共置最小重叠组局部 AllGather 或分离式 NCCL 树状广播／Sharded NIXL 直写——配合**请求中止／排空与版本闸门**，可在不写盘、不 OOM 且不污染策略分布的前提下，将 70B 级权重同步从数十秒压至 1–2 秒量级。读完本节后，你能从零推导任意 3D 并行组合的精确重分片映射与通信下界，看懂 `verl` `CheckpointEngine` 核心源码，并在共置 IPC、NCCL Broadcast 与 Sharded NIXL 之间做出量化选型与排障。

---

## 1. 从一个真实场景开始

假设你正在用 64 张 80 GiB H100 训练一个 **70B 参数**的 Qwen／Llama 架构模型（例如 GRPO 或 PPO 后训练）。每一个 RL 迭代步包含两段完全不同的计算：

1. **训练阶段（Actor Update）**：为了装下 FP32 主权重、梯度、Adam 优化器状态与反向激活，训练引擎采用重度切分的并行策略，例如 `Megatron (TP=8, PP=4, DP=2)` 或 `FSDP2` 全参数分片（详见前置 [05.03 FSDP／ZeRO 参数、梯度与优化器分片](../../05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md)、[05.04 Tensor Parallel 线性层切分与通信位置](../../05-distributed-parallelism/04-tensor-parallel-linear/README.md) 与 [05.05 Pipeline Parallel 的 GPipe／1F1B 调度与气泡](../../05-distributed-parallelism/05-pipeline-parallel-schedules/README.md)）。
2. **采样阶段（Rollout Generation）**：刚执行完 `optimizer.step()`，策略参数从 $\theta_t$ 更新为 $\theta_{t+1}$。此时 vLLM 或 SGLang 推理引擎需要立刻拿到最新权重 $\theta_{t+1}$，生成下一批轨迹。由于推理无需反向传播且对批量吞吐与解码延迟敏感，Rollout 通常不需要流水线并行（$PP_{\text{rollout}} = 1$），并且会用更小的张量并行度（如 `TP=4` 或 `TP=2`）换取大量独立的数据并行副本（如 $R = 16$ 或 $32$ 个副本）。

在 [10.02 Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) 中，我们已经讨论了训练与推理是共享同一批 GPU（共置，Colocated）还是分属不同集群（分离，Disaggregated）。无论哪一种部署形态，只要一进入“参数刚更新完、准备发给 Rollout”的瞬间，工程师都会迎面撞上三个硬问题：

- **为什么不能直接写盘 Checkpoint 再让 vLLM 重新加载？** 70B 模型的 BF16 权重总量为 $70 \times 10^9 \times 2\text{ B} = 140\text{ GB}$（按二进制为 $130.39\text{ GiB}$）。即使共享并行文件系统（PFS）持续读写都能跑满 `4 GB/s`，单次“写 `140 GB` + `fsync` + 读 `140 GB`”也需要约 `72 s`（见第 5 节与练习二分析）。而在每步训练本身只有十几到几十秒的 RL 循环里，每步多出 1 分钟磁盘 I/O 会直接腰斩整套集群的 GPU 利用率。
- **为什么不能把训练进程里的 raw tensor 直接 `memcpy` 给 Rollout？** 训练与推理不仅**切分方式不同**（跨 TP、PP、FSDP 三个维度重新组合），连**参数名字、精度和内存排布都不一样**：训练端可能是 FP32 主权重、拆分的 `q_proj/k_proj/v_proj` 或是 Megatron 按 GQA 组交错的 `linear_qkv`；推理端 vLLM 往往是 BF16／FP8 且连续融合的 `qkv_proj` 与 `gate_up_proj`，而且必须原地写入已分配地址才能不破坏 CUDA Graph 捕获的显存指针。
- **为什么不能一口气把 70B 权重 `AllGather` 成完整模型再广播？** 80 GiB H100 上此时已经驻留着训练分片（或推理权重与碎片），若在同步瞬间把整份 70B BF16 模型一次性汇聚到临时显存缓冲，单缓冲就要吃掉 **`130.39 GiB` 瞬时 HBM**（双缓冲更是 `260.77 GiB`），远超单卡物理容量，瞬间 OOM。

这就引出了本节唯一的主问题：

> **每次参数更新后，系统如何在不落盘、不触发临时显存 OOM、且不破坏策略分布一致性的前提下，把按训练并行度分片的权重，以 1–2 秒量级高效转换并同步给不同并行度的 Rollout 推理引擎？**

---

## 2. 先补齐必要基础

为了不让后面的并行公式和源码像黑盒一样跳出来，我们先用一个小尺寸模型把四个基础概念数清楚。

### 2.1 先数清楚一个小例子：训练分片与推理分片为什么“对不上号”

设想一个极简的 4 层 Transformer（后续练习一将直接用完全相同的尺寸做位精确验证）：
- 层数 $L = 4$，隐藏维度 $H = 64$，Attention 采用 GQA（Grouped-Query Attention）：Query 头数 $N_q = 8$，KV 头数 $N_{kv} = 4$，每头维度 $d_h = 8$（于是 $Q$ 输出维 $N_q d_h = 64$，$K/V$ 输出维 $N_{kv} d_h = 32$），SwiGLU 中间层 $I = 128$。
- 每层有 7 个标准 Hugging Face（HF）线性层矩阵：
  - **列并行（ColumnParallel，沿输出维 dim 0 切分）**：`q_proj` `[64, 64]`、`k_proj` `[32, 64]`、`v_proj` `[32, 64]`、`gate_proj` `[128, 64]`、`up_proj` `[128, 64]`；
  - **行并行（RowParallel，沿输入维 dim 1 切分）**：`o_proj` `[64, 64]`、`down_proj` `[64, 128]`。
- 单层参数量为 $64^2 + 2 \times 32 \times 64 + 64^2 + 3 \times 128 \times 64 = 36,864$，4 层共 `147,456` 个参数，转成 BF16（每参数 2 字节）后整模型大小 $M_{\text{BF16}} = 294,912\text{ B} = 288\text{ KiB}$。

现在把这 4 层放到 **8 张 GPU（编号 `0..7`）** 上：
- **训练阶段**：采用 `TP_train = 4, PP_train = 2, FSDP_train = 1`。
  - GPU `0..3` 负责第 `0, 1` 层（Pipeline Stage 0），4 张卡把 `q_proj` 的 64 行均分成每人 16 行（`tp_t = 0, 1, 2, 3`）；
  - GPU `4..7` 负责第 `2, 3` 层（Pipeline Stage 1），同样按 TP=4 均分。
  - 注意：每张训练卡只持有整模型的 $1 / (4 \times 2) = 1/8$（即 `36 KiB` BF16 等价数据）。
- **Rollout 阶段**：同样是这 8 张 GPU，但为了提高生成吞吐，改用 `TP_rollout = 2, PP_rollout = 1`，构成 $R = 8 / 2 = 4$ 个独立推理副本（副本 0 = GPU `{0, 1}`，副本 1 = `{2, 3}`，副本 2 = `{4, 5}`，副本 3 = `{6, 7}`）。
  - 看 **GPU 0**（推理坐标 `replica=0, tp_r=0`）：它现在需要 **全部 4 层** 的前半段（`q_proj` 第 `0..31` 行、`k_proj` 第 `0..15` 行、`v_proj` 第 `0..15` 行等），共计 $M_{\text{BF16}} / 2 = 144\text{ KiB}$。
  - 但 GPU 0 手上刚训练完的是“第 `0, 1` 层的第 `0..15` 行”（`36 KiB`）——这只是它所需 `144 KiB` 中的 `1/4`！其余 `3/4` 分别散落在 GPU 1（第 `0, 1` 层的第 `16..31` 行）、GPU 4（第 `2, 3` 层的第 `0..15` 行）和 GPU 5（第 `2, 3` 层的第 `16..31` 行）。

自然疑问立刻浮现了：**如果 GPU 0 只需要 GPU `{0, 1, 4, 5}` 手上的数据，为什么还要去惊动拿着后半段列的 GPU `{2, 3, 6, 7}` 呢？** 这正是重分片拓扑优化的出发点——后文第 3 节会精确算出其中的流量差距。

### 2.2 融合布局差异与初学者最容易踩的静默错位陷阱

即便把并行切分对齐了，训练与推理在**单个张量的内存排布**上仍可能存在三种互不兼容的方言：

1. **Hugging Face 拆分格式**：`q_proj`、`k_proj`、`v_proj` 各自独立存储；MLP 的 `gate_proj`、`up_proj` 各自独立存储。
2. **vLLM 连续融合格式**：为减少小 GEMM 的 kernel 启动开销，vLLM 在模型类（如 `vllm/model_executor/models/llama.py`）里通过 `packed_modules_mapping` 把三个独立矩阵合并成单个 `QKVParallelLinear`（`qkv_proj`），把 `gate_proj` 与 `up_proj` 合并成 `MergedColumnParallelLinear`（`gate_up_proj`）。在每个 Rollout TP Rank 本地，其行排布是**分块连续的（non-interleaved）**：
   $$\text{vLLM } W_{\text{qkv}}^{(r)} = \begin{bmatrix} Q^{(r)} \\ K^{(r)} \\ V^{(r)} \end{bmatrix}, \qquad \text{其中 } Q^{(r)} \in \mathbb{R}^{(N_q / TP_r) d_h \times H},\; K^{(r)}, V^{(r)} \in \mathbb{R}^{(N_{kv} / TP_r) d_h \times H}$$
3. **Megatron-Core GQA 交错融合格式**：Megatron-Core 同样把 QKV 融合成一个矩阵 `linear_qkv.weight`，但在 GQA（每组有 $g = N_q / N_{kv}$ 个 Q 头共享 1 个 K 头和 1 个 V 头）下，为了让 TP 沿着 `num_query_groups` 切分时每张卡自动拿到配对完整的 Q/K/V 头，它采用**按 KV 组交错（interleaved）**的排布：
   $$\text{Megatron } W_{\text{linear\_qkv}} \xrightarrow{\text{view}} \big[\, N_{kv},\; (g + 2),\; d_h,\; H \,\big]$$
   展开行顺序是 `[q0, q1, k0, v0 | q2, q3, k1, v1 | ...]`（以 $g = 2$ 为例）。

> **初学者常见误区核查**：*“Megatron 的 `linear_qkv` 和 vLLM 的 `qkv_proj` 形状一模一样，都是 `[(N_q + 2 N_kv) * d_h, H]`，直接把权重拷过去，或者用 `torch.split(w, [q_dim, kv_dim, kv_dim], dim=0)` 拆成 Q/K/V 不就行了吗？”*
>
> **用具体数字戳破**：在上面的 8 Q 头／4 KV 头／`head_dim=8` 小例子里（$g = 2$，`q_dim = 64, kv_dim = 32`），`linear_qkv` 共 `128` 行。它的第 `0..15` 行是第 0 组的 `q0, q1`，**第 `16..23` 行就已经是第 0 组的 `k0`**，第 `24..31` 行是 `v0`！如果直接按 `[64, 32, 32]` 连续切分，第 0 组的 `k0, v0` 会被硬生生塞进 `q_proj` 的第 `16..31` 行，形状检查**完全不报错**，但模型推理输出会直接崩成乱码！我们在练习一中专门加入了 `naive_contiguous_split_corrupts_gqa` 断言验证这一静默错位，并通过先 `reshape(N_kv, g + 2, d_h, H)` 再沿 `dim=1` 切片反交错，保证与原始 HF 权重位级一致（`torch.equal == True`）。

### 2.3 精度转换与单位换算约定

- 训练阶段（尤其混合精度 Adam）常维护 FP32 主权重（4 字节／参数），而 Rollout 推理只需要 BF16（2 字节／参数）甚至 FP8（1 字节／参数）。如果在传输前先把待发张量转成目标推理精度（BF16），**网络／总线流量立刻减半**；但工程上需留心特例——例如 `verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py:124-128` 的注释特别提醒，MoE 路由门控（`moe gate`）等少数参数需保持 FP32，不能在传输层一刀切强转。
- **单位约定（贯穿全文与代码）**：本文严格区分十进制容量／带宽单位与二进制显存容量单位：
  - $1\text{ GB} = 10^9\text{ B}$，$1\text{ GB/s} = 10^9\text{ B/s}$；
  - $1\text{ MiB} = 2^{20}\text{ B} = 1,048,576\text{ B}$，$1\text{ GiB} = 2^{30}\text{ B} = 1,073,741,824\text{ B}$。
  - 注意 `verl` 代码中的参数名 `bucket_size_mb`／`update_weights_bucket_megabytes` 实际通过位移 `int(bucket_size_mb) << 20` 换算（见 `bucketed_weight_transfer.py:94`），语义上就是 **MiB**。因此 70B 参数的 BF16 模型精确为 $70 \times 10^9 \times 2 = 140,000,000,000\text{ B} = 140.0\text{ GB} \approx 130.39\text{ GiB}$。

### 2.4 一致性边界：为什么不能边推理边覆盖权重

如果 Rollout 引擎正在解码某条长达 4,096 token 的回复，第 1–2,000 个 token 用旧策略 $\pi_{\theta_t}$ 生成，中途权重被原位覆盖为 $\pi_{\theta_{t+1}}$，第 2,001–4,096 个 token 变成了新策略生成——那么：
1. **KV Cache 语义污染**：前 2,000 个 token 的 Key／Value 是由 $\theta_t$ 的投影矩阵算出来的，后半段却拿 $\theta_{t+1}$ 的 Query 去和旧 KV 做点积，注意力分布直接错位；
2. **RL 算法重要性采样失真**：GRPO／PPO 计算策略比率 $r(\theta) = \pi_\theta(a_k \mid s_k) / \pi_{\text{old}}(a_k \mid s_k)$ 时，要求整条样本（或明确带版本标记的片段）对应已知的采样策略 $\pi_{\text{old}}$；静默混合策略会引入不可追踪的 off-policy 偏差，导致 KL 爆炸或奖励崩塌。

因此，同步式更新必须在写入前**暂停／中止在途请求并清空或释放 KV Cache**，或在异步框架下显式记录每个 token／请求的 `weight_version`（`global_steps`）并对外部共享 KV Cache 加版本盐（salt）隔离——这一点我们会在第 4.4 节对照 `verl` 源码逐行核实。

---

## 3. 用具体例子走一遍

先把整条“训练分片 → 转换 → 分桶流水线 → 拓扑分发 → Rollout 重载”的数据流压成一幅总图（图源已归档于 [figures/weight-sync-resharding.mmd](figures/weight-sync-resharding.mmd)）：

```mermaid
flowchart TD
    subgraph Train["训练引擎侧（FSDP2 / Megatron: TP_train, PP_train, DP_train）"]
        T1["分片权重与 FP32 主权重\nFSDP DTensor / Megatron linear_qkv (GQA 交错)"]
    end

    subgraph S1["阶段 1：命名转换、布局反交错与精度转换"]
        P1["流式生成器逐张量导出\nFP32 -> BF16 / FP8\nMegatron linear_qkv 反交错 -> HF q_proj, k_proj, v_proj"]
    end

    subgraph S2["阶段 2：分桶双缓冲流水线（bucket_size_mb，瞬时显存 = 2 * B）"]
        B1["填充 send_buf（对齐打包 / 超大张量切片 split_weight_chunks）"]
        B2["异步传输上一桶 recv_buf\nZMQ 传 TensorMeta，数据面走高带宽通道"]
        B1 <-->|"双缓冲 Ping-Pong 交换"| B2
    end

    subgraph S3["阶段 3：重分片与分发拓扑"]
        M1["共置模式（Colocated）\n最小重叠组（micro-DP）局部 AllGather\n同机 CUDA IPC 零拷贝写入 vLLM"]
        M2["分离模式（Disaggregated NCCL）\nActor Rank 0 + 同机 NVLink Relay\nNCCL Tree/Ring Broadcast -> R 个副本（O(log R) 跳）"]
        M3["无训练侧 AllGather（Sharded NIXL）\n训练各 Rank 直出本地分片\nNIXL RDMA WRITE -> Rollout rank_local 切片盒"]
    end

    subgraph Rollout["Rollout 推理引擎侧（vLLM: TP_rollout, PP=1, R 个 DP 副本）"]
        G0["一致性闸门：abort_all_requests() -> release_kv_cache()"]
        G1["start_reload -> model.load_weights（packed_modules_mapping）\n按本地 TP Rank 切入融合 qkv_proj / gate_up_proj（原地 copy_ 保 CUDA Graph）"]
        G2["finish_reload -> clear_kv_cache / set_global_steps(t+1)\n-> resume_kv_cache -> resume_generation"]
        G0 --> G1 --> G2
    end

    Train --> S1
    S1 --> S2
    S2 --> M1
    S2 --> M2
    Train -.->|"跳过全局汇聚"| M3
    M1 --> G0
    M2 --> G0
    M3 --> G0
```

下面用两个具体数字例子，把“跨卡流量”和“分桶显存／时间”亲手算一遍。

### 3.1 数值走查 A：8 卡共置重分片——为什么“最小重叠组”能省掉一半以上流量

回到第 2.1 节的 4 层模型（$M_{\text{BF16}} = 294,912\text{ B}$），8 张 GPU：`TP_train = 4, PP_train = 2, FSDP_train = 1` → 共置 `TP_rollout = 2, PP_rollout = 1`（4 个 Rollout 副本）。我们把每张卡的逻辑归属列成坐标表（按标准 `g = (fsdp_t * PP_t + pp_t) * TP_t + tp_t` 排列）：

| GPU 编号 | 训练坐标 `(pp_t, tp_t)` | 训练持有切片（`36 KiB`／卡） | 推理坐标 `(rep_r, tp_r)` | 推理所需切片（`144 KiB`／卡） | 最小重叠来源组 |
| --- | --- | --- | --- | --- | --- |
| GPU 0 | `(0, 0)` | 层 `0..1`，列段 `0/4` | `(0, 0)` | 层 `0..3`，列段 `0..1/4` | `{0, 1, 4, 5}`（本地命中 `36 KiB`） |
| GPU 1 | `(0, 1)` | 层 `0..1`，列段 `1/4` | `(0, 1)` | 层 `0..3`，列段 `2..3/4` | `{2, 3, 6, 7}`（本地命中 `0 B`） |
| GPU 2 | `(0, 2)` | 层 `0..1`，列段 `2/4` | `(1, 0)` | 层 `0..3`，列段 `0..1/4` | `{0, 1, 4, 5}`（本地命中 `0 B`） |
| GPU 3 | `(0, 3)` | 层 `0..1`，列段 `3/4` | `(1, 1)` | 层 `0..3`，列段 `2..3/4` | `{2, 3, 6, 7}`（本地命中 `36 KiB`） |
| GPU 4 | `(1, 0)` | 层 `2..3`，列段 `0/4` | `(2, 0)` | 层 `0..3`，列段 `0..1/4` | `{0, 1, 4, 5}`（本地命中 `36 KiB`） |
| GPU 5 | `(1, 1)` | 层 `2..3`，列段 `1/4` | `(2, 1)` | 层 `0..3`，列段 `2..3/4` | `{2, 3, 6, 7}`（本地命中 `0 B`） |
| GPU 6 | `(1, 2)` | 层 `2..3`，列段 `2/4` | `(3, 0)` | 层 `0..3`，列段 `0..1/4` | `{0, 1, 4, 5}`（本地命中 `0 B`） |
| GPU 7 | `(1, 3)` | 层 `2..3`，列段 `3/4` | `(3, 1)` | 层 `0..3`，列段 `2..3/4` | `{2, 3, 6, 7}`（本地命中 `36 KiB`） |

看清楚这笔账：
1. **朴素方案（全量汇聚到 Rank 0 + 全量广播给其余 7 张卡再本地丢弃一半）**：
   - 汇聚阶段跨卡接收：$(1 - 1/8) M_{\text{BF16}} = 258,048\text{ B}$；
   - 广播阶段跨卡接收：$7 \times M_{\text{BF16}} = 2,064,384\text{ B}$；
   - 全集群跨卡总流量：**`2,322,432 B`**（$7.875 M_{\text{BF16}}$），且每张推理卡收到完整 `288 KiB` 后还得扔掉一半用不上的 TP 列！
2. **最小重叠组方案（每张推理卡只从覆盖自己 TP 段的 `4` 张训练卡拉取）**：
   - 8 张推理卡共需 $8 \times 144\text{ KiB} = 1,152\text{ KiB}$；
   - 对照上表，GPU 0、3、4、7 这 4 张卡刚训练完的本地分片恰好落在各自推理所需的 TP 半段内（例如 GPU 3 持有第 `0..1` 层的列段 `3/4`，正好属于 `tp_r = 1` 所需的列段 `2..3/4`），因此这 4 张卡各实现 `36 KiB` 本地零拷贝命中，全集群平均每卡本地命中 `18 KiB`（`18,432 B`）；
   - 全集群跨卡总流量：$1,152\text{ KiB} - 4 \times 36\text{ KiB} = 1,008\text{ KiB} =$ **`1,032,192 B`**，仅为朴素方案的 $1 / 2.25$（节省 **`2.25×`** 跨卡流量）！
   - 若进一步把训练扩展到 16 卡（`TP_train = 4, PP_train = 2, FSDP_train = 2`）且推理使用 `TP_rollout = 4`（TP 维度零跨卡通信，仅在 4 卡 `PP × FSDP` 组内聚合），朴素方案总流量高达 `4,700,160 B`，而最小重叠组只需 **`884,736 B`**——节省高达 **`5.3125×`**！（以上全部精确字节数已在练习一 CPU 实测 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 中逐字节核验一致。）

> **再深追一步**：如果 `TP_rollout > TP_train`（例如训练 `TP_train = 2, PP_train = 2, FSDP_train = 2`，推理反过来要 `TP_rollout = 4`），会发生什么？整片子组 AllGather 会把一张训练卡的 `1/2` 整片拉过来再扔掉一半（总流量 `1,032,192 B`）；而支持 **rank-local 切片直写**（如 `verl` 的 `sharded_nixl` + `rank_local_bake`）只发送目标推理卡真正需要的 `1/4` 切片盒，把跨卡流量再腰斩到 **`516,096 B`**！

### 3.2 数值走查 B：70B 双缓冲分桶流水线——为什么不能太大也不能太小

现在把视角放大到真实 70B BF16 模型（$M = 140\text{ GB} \approx 130.39\text{ GiB}$），设分离式集群有 $R = 32$ 个 Rollout Rank（树状广播深度 $h = \lceil \log_2(32 + 1) \rceil = 6$ 跳），训练侧节点内汇聚有效带宽 $BW_{\text{gather}} = 250\text{ GB/s}$，跨节点多发送端（multi-sender）RDMA 广播有效带宽 $BW_{\text{xfer}} = 100\text{ GB/s}$，每桶控制面与同步开销 $\alpha_{\text{ctrl}} = 1.5\text{ ms}$，树状广播每跳延迟 $\alpha_{\text{hop}} = 0.25\text{ ms}$（因此每桶固定延迟 $\alpha_{\text{fixed}} = 1.5 + 6 \times 0.25 = 3.0\text{ ms}$）。

假设我们用双缓冲（`send_buf` 与 `recv_buf` 交替 Ping-Pong）把 $140\text{ GB}$ 切成 $N_b = \lceil M / B \rceil$ 个桶（桶大小 $B$ 字节）：
- **桶 0** 在 Stage 1 完成 AllGather + BF16 打包，耗时 $t_{\text{prod}}(b_0) = b_0 / BW_{\text{gather}}$；
- **稳态第 $i$ 步（$i = 1 \dots N_b - 1$）**：Stage 1 填充桶 $i$ 到 `send_buf`，同时 Stage 2 把上一桶 $i - 1$ 从 `recv_buf` 通过 NCCL 广播出去，两者完全重叠，步长为 $\max(t_{\text{prod}}(b_i),\, t_{\text{xfer}}(b_{i-1}))$；
- **排空尾桶**：最后发出桶 $N_b - 1$，耗时 $t_{\text{xfer}}(b_{N_b - 1})$。

因此两阶段双缓冲流水线的精确总耗时与瞬时 HBM 为：
$$T_{\text{pipe}} = t_{\text{prod}}(b_0) + \sum_{i=1}^{N_b - 1} \max\!\big(t_{\text{prod}}(b_i),\, t_{\text{xfer}}(b_{i-1})\big) + t_{\text{xfer}}(b_{N_b - 1}), \qquad \text{HBM}_{\text{peak}} = 2 \cdot \min(B, M)$$

代入三种典型桶尺寸，差距立刻触目惊心：
- **`B = 64 MiB`**（$N_b = 2,087$ 桶）：瞬时显存极省（仅 `0.125 GiB`），但每桶都要付 `3.0 ms` 控制＋树跳开销，固定开销累计 $2,087 \times 3.0\text{ ms} = \mathbf{6.261\text{ s}}$，比真正传数据的 `1.400 s` 慢了 4 倍多，总耗时膨胀到 **`7.661 s`**！
- **`B = 2048 MiB`（`2 GiB`，`verl` 默认配置）**（$N_b = 66$ 桶）：瞬时显存 `4.00 GiB`（在 80 GiB 卡上释放 KV Cache 后游刃有余），固定开销锐减至 $66 \times 3.0\text{ ms} = \mathbf{0.198\text{ s}}$，流水线首桶填充气泡仅 $2.147\text{ GB} / 250\text{ GB/s} = \mathbf{0.0086\text{ s}}$，总耗时仅 **`1.607 s`**（有效带宽 `87.14 GB/s`）！
- **`B = full`（不分桶，1 桶 `140 GB`）**：不但因为需要一次性物化整模型导致 **`130.39 GiB` 瞬间 OOM**，而且失去了所有流水线重叠（Stage 1 的 `0.560 s` 和 Stage 2 的 `1.400 s` 彻底串行），即便有无限显存也比 `2048 MiB` 慢（`1.963 s > 1.607 s`）！

---

## 4. 从原理走到当前代码

下面我们把上述原理逐一落到实际生产代码，核验对象为 ByteDance／Volcengine 开源的 **`verl`** 默认分支 `main` 固定 commit [`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`](https://github.com/volcengine/verl/tree/60340a1e25d2069f6ab47cbc46ea1bce79cbee66)（`verl/version/version` 为 `0.10.0.dev`，拉取时间 `2026-12-02T15:27:22+08:00`；本地只读归档见 [evidence/upstream/verl/](evidence/upstream/verl/SOURCE_METADATA.json)），并与 EuroSys 2025 原始论文 *HybridFlow*（Sheng et al., `arXiv:2409.19256`, Section 5 & Figure 8）对照演进差异。

### 4.1 阶段 1：流式导出、命名转换与 vLLM 原地重载（解决“不 OOM 地完成格式翻译”）

**对应前文问题**：训练侧 FSDP2／Megatron 如何在不把整模型汇聚到显存的前提下，把分片参数逐个翻译成 HF 命名并喂给 vLLM 的融合模块？

在 FSDP2 引擎 [`verl/workers/engine/fsdp/transformer_impl.py:997-1018`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/fsdp/transformer_impl.py#L997-L1018) 中，`_get_per_tensor_param` 没有返回物化好的大字典，而是返回了一个**惰性 Python 生成器**：

```python
# verl/workers/engine/fsdp/transformer_impl.py (L997-L1017, commit 60340a1e)
params = self.module.state_dict()
params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
...
device = get_device_id()
per_tensor_param = (
    (
        name,
        param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param,
    )
    for name, param in params.items()
)
per_tensor_param = unfuse_moe_params(per_tensor_param, self.model_config.hf_config.model_type)
```

关键点有三个：
1. FSDP2 的 `state_dict()` 只返回轻量的 `DTensor` 引用，不触发通信；每次 `next()` 只对**当前这一个张量**执行 `DTensor.full_tensor()`（在对应 `DeviceMesh` 上做单张量 AllGather），写进发送桶后旧张量随即释放。
2. 如果是 Megatron-Core 训练后端（[`verl/workers/engine/megatron/transformer_impl.py:1039-1085`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/megatron/transformer_impl.py#L1039-L1085)），则调用 `Megatron-Bridge` 的 `self.bridge.export_hf_weights(...)` 流式执行 TP／PP 汇聚与 `linear_qkv` 反交错，统一产出标准 HF 命名流（并缓存静态 `conversion_tasks`，除非出口 dtype 为 FP8）。
3. 到达 vLLM 接收端后（[`verl/workers/rollout/vllm_rollout/utils.py:371-376, 468-524`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/utils.py#L371-L376)），每收到一个桶并不直接盲调 `load_weights`，而是有两层生产级保护：
   - **生命周期包裹**：在所有桶开始前调用 vLLM 的 `start_reload(model)`，把在线推理布局视图暂时切回 loader 期望的 checkpoint 视图；最后一个桶收完后才调一次 `finish_reload(model)`，确保非幂等的量化／排布后处理（`process_weights_after_loading`）只跑一次，且通过原地 `copy_` 保留 CUDA Graph 捕获的参数地址。
   - **共享词表别名剔除**：在 [`verl/workers/rollout/vllm_rollout/weight_update_utils.py:148-177`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/weight_update_utils.py#L148-L177) 中，`drop_tied_alias_updates` 先过 `hf_to_vllm_mapper`，剔除如 `lm_head.weight` 这类与 `model.embed_tokens.weight` 共享存储的别名——因为分桶可能把主名和别名拆到两个桶里，导致 vLLM 认为某桶只送了别名而拒绝加载。之后 `model.load_weights(...)` 根据 `packed_modules_mapping` 把各独立 HF 张量按本卡 TP Rank 切片拷进 `qkv_proj` 与 `gate_up_proj`。

### 4.2 阶段 2：分桶切片与双缓冲传输（解决“显存上限 + 带宽饱和”）

**对应前文问题**：单个超大张量（如词表嵌入层）超过桶尺寸怎么办？如何做到“装下一桶的同时发出上一桶”？跨进程 CUDA IPC 又有什么隐蔽的内存泄漏坑？

1. **任意张量切片与重组**：[`verl/checkpoint_engine/base.py:796-867`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/base.py#L796-L867) 提供 `split_weight_chunks` 与 `merge_weight_chunks`。每个张量被视作一维 `torch.uint8` 字节流；若 `weight.nbytes > bucket_size`，则切成多段 `TensorMeta(name, shape, dtype, chunk_offset, chunk_size, offset)` 跨桶发送，接收端再按 `chunk_offset` 拼接回原 `dtype` 与 `shape`。`CheckpointEngineConfig.update_weights_bucket_megabytes` 在 [`verl/workers/config/rollout.py:139`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/rollout.py#L139) 中默认设为 **`2048`**（即 2 GiB）。
2. **分离式 NCCL 双缓冲与 CuPy 规避**：在 [`verl/checkpoint_engine/nccl_checkpoint_engine.py:133-195, 352-418`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/nccl_checkpoint_engine.py#L133-L195) 中，`NCCLCheckpointEngine` 分配 `send_buf` 与 `recv_buf` 两块 `bucket_size` 字节缓冲（显存开销明确标为 `2 * bucket_size`）：
   - **极易忽略的真实工程细节**：Master（Actor Rank 0）特意用 `cp.zeros(self.bucket_size, dtype=cp.uint8)`（CuPy）而非 `torch.zeros` 分配缓冲，原因写在 180 行注释里——开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 时，PyTorch 可扩展内存池分配的显存块可能导致 NCCL 内存注册报错！
   - **控制面与数据面分离**：`BroadcastOperation._run`（L109–120）在独立线程池中先通过 ZeroMQ `PUB/SUB` 广播本桶的 `bucket_meta`（包含张量名、形状、dtype、桶内偏移与 `is_last`），再发起 `collective.broadcast(self.bucket, src_rank=0, group_name=...)`。注意 357 与 414 行强调：`wait_for_complete()` 只保证 NCCL kernel 已经**入队（enqueued）**，不保证 GPU 已执行完毕，因此在复用或释放缓冲前必须显式 `torch.cuda.synchronize()`，否则异步拷贝会踩踏正在传输的显存！
3. **共置／同机 CUDA IPC 分桶与 `CudaIPCSentDataLimbo` 陷阱**：当训练 Worker 或 `CheckpointEngineWorker` 需要把权重送给同机独立进程里的 vLLM Worker 时，`ServerAdapter.update_weights`（[`verl/workers/rollout/vllm_rollout/vllm_rollout.py:236-265`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/vllm_rollout.py#L236-L265)）调用 [`BucketedWeightSender`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py#L73-L262)（独立构造默认 `bucket_size_mb=512`，由 `ServerAdapter` 传入配置的 `2048`）与 `BucketedWeightReceiver`：
   - 初始化时发送端只调用一次 `reduce_tensor(buffer)` 把整块桶显存的 CUDA IPC 句柄通过 ZMQ `REQ/REP` 交给接收端，接收端调用 `rebuild_ipc(handle, device_id)` 修正跨进程 `CUDA_VISIBLE_DEVICES` 映射后的设备号；之后每桶按 `weight.element_size()` 对齐打包，极大减少 IPC 句柄数量；超大单张量则走 `_direct_send_large_weight` 单独传句柄。
   - **关键防泄漏顺序**（`BucketedWeightReceiver._cleanup`, L364–387）：接收端必须先 `synchronize()` → `del self.buffer` → `ipc_collect()` → `empty_cache()`，**最后才发送末尾 ZMQ ack**！如果先 ack 再释放缓冲，发送端会立刻回收桶显存，而此时接收端引用计数尚未归零，CUDA IPC 块会被永久滞留在 PyTorch 的 `CudaIPCSentDataLimbo` 中，几轮 RL 后就会引发幽灵 OOM！

### 4.3 阶段 3：从 3D-HybridEngine 到 Multi-Sender NCCL 与 Sharded NIXL 的拓扑演进

**对应前文问题**：论文里的 3D-HybridEngine 与当前 `verl 0.10.0.dev` 的多种后端分别如何降低通信瓶颈？论文与最新代码有何差异？

| 演进代际／模式 | 代表实现与一手定位 | 训练侧是否需要 AllGather | 跨卡／跨机分发路径 | 典型适用场景 |
| --- | --- | --- | --- | --- |
| **共置 3D-HybridEngine** | *HybridFlow*（EuroSys 2025, Sec. 5 & Fig. 8） | 仅在 **micro-DP 局部子组**内做 AllGather | 同机 NVLink 局部重组 + 显存原地复用（零权重冗余） | 训练与 Rollout 共置，On-policy 同步 RL |
| **分离 NCCL Broadcast** | `verl` `NCCLCheckpointEngine`（`nccl_checkpoint_engine.py:133-450`） | 需要（所有 Actor Rank 必须共同走完生成器，即使 `rank == -1`！） | Actor Rank 0 + **同节点 NVLink Relay**（`multi_sender=True`）→ NCCL Tree／Ring 广播给 $R$ 个 Rollout Rank | 训练与 Rollout 分离、固定集群规模 |
| **无训练侧 AllGather（Sharded NIXL）** | `verl` `ShardedNixlCheckpointEngine` + `sharded_nixl_layout.py` + `rank_local_bake.py` | **不需要**（每张训练卡直出本地 `to_local()` 分片） | 每张训练卡按静态 `BucketLayout` 直接 **NIXL RDMA WRITE** 到 Rollout 预注册接收桶；配合 `rank_local_bake` 仅发本 TP Rank 切片盒 | 分离式大集群、MoE（EP）、弹性扩缩容 Rollout |

这里有两个藏在 `verl` 最新源码里的**高级工程陷阱**值得细读：
1. **为什么 `NCCLCheckpointEngine` 要加 `multi_sender=True` 且强制关闭流水线（`pipelined = self.num_senders == 1`）？**
   - 如果只有 Actor Rank 0 一张卡向集群中 32 张 Rollout 卡广播，整套跨机流量会被死死卡在 **Actor Rank 0 那 1 张网卡**（单口 400 Gbps ≈ 40 GB/s 有效带宽，70B 需 3.7 s）。
   - `NCCLCheckpointEngine._multi_sender_ranks`（L215–233）把与 Rank 0 在**同一个节点（相同 `node_id`、NVLink 直连）**的其他训练卡也拉进广播组作为中继（Relay，`_relay_weights`）：Rank 0 先通过高带宽 NVLink 扇出给同机队友，再借用同机所有 8 张 NIC 同时向外部 Rollout 节点推进！而不在同一节点的训练卡被标为 `rank = -1`，避免把完整权重白白拉过一次跨机网络——但注意 L343–346：**`rank = -1` 的训练卡仍然必须执行 `for _name, _weight in weights: pass`**，因为生成器内部的 FSDP／Megatron 参数汇聚本身是全体 Actor Rank 参与的集体通信，跳过迭代会立刻全局死锁！
   - 更微妙的是 L355–359：`pipelined = self.num_senders == 1`。一旦启用多发送端 Relay，同一个节点上的 Actor GPU 既要参与训练侧通信组的 `AllGather`，又要参与同步通信组的 `Broadcast`；如果两者的入队顺序在不同 Rank 上交错，NCCL 就会直接**双通信组死锁**！因此 `multi_sender > 1` 时必须退化为每桶串行入队以确保确定性顺序。
2. **Sharded NIXL 如何连“训练侧 AllGather”和“冗余 TP 接收”一起砍掉？**
   - 在 [`verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py:14-39`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py#L14-L39) 与 [`sharded_nixl_layout.py:14-288`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/sharded_nixl_layout.py#L14-L288) 中，每张训练卡不再调 `full_tensor()`，而是调 `get_per_tensor_param_shard()`（FSDP2 的 `to_local()`），直接算出自己本地分片在目标接收桶里的字节偏移区间 `WriteSlice`，用 RDMA `WRITE` 写进 Rollout 的预注册显存桶；静态布局按 `layout_digest`（SHA-256）缓存，稳态同步甚至零逐张量元数据交换。
   - 配合 [`verl/workers/rollout/vllm_rollout/rank_local_bake.py:14-125`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/rank_local_bake.py#L14-L125)，Rollout 启动时给 `model.load_weights` 喂无存储的假张量 `_BoxFake` 干跑一次，拦截所有 `narrow` 与最终 `copy_`，自动录下每张 TP 卡真正保留的切片盒 `RolloutLayout.slices`，从而让训练端只发该卡需要的 TP 切片——连模型专属硬编码切分规则都省了！

### 4.4 一致性闸门：`CheckpointEngineManager` 的状态机

**对应前文问题**：同步期间如何保证不混合新旧策略、不在失败后继续产出“半新半旧”权重，以及外部共享 KV Cache 怎么失效？

追踪 [`verl/checkpoint_engine/base.py:453-794`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/base.py#L453-L794) 中 `CheckpointEngineManager.submit_update` 与 `_commit_update` 的执行顺序：

1. **前置串行化**：若上一轮异步提交 `self._update_ticket` 尚未落盘／安装完成，先 `await self._update_ticket.wait_committed()`，保证最多只存在一个未提交版本，杜绝版本乱序覆盖。
2. **中止在途请求并腾出显存**（耦合模式如 NCCL／NIXL，L739–744）：先调用 `abort_replicas()` 关闭请求准入并中止在途解码，再调用 `release_kv_cache_replicas()`（在 `vllm_async_server.py:1104-1114` 中通过 `sleep` + `wake_up(tags=["weights"])` 释放 KV Cache 显存池但保留模型权重显存），给接收桶腾出 HBM 空间。
3. **脏标志防护（`self._weights_dirty`，L593–597, L780–784）**：开始写入前把 `self._weights_dirty = True`，只有训练发送与 Rollout 接收全部成功 `gather` 后才清零并更新 `self._applied_global_steps = global_steps`。如果传输中途报错，`resume_generation_replicas()` 会直接抛出 `RuntimeError("rollout weights are mixed after a failed weight sync ...")`，彻底阻止推理引擎带着“一半旧层、一半新层”的撕裂权重继续服务！
4. **KV Cache 失效与版本加盐**：权重安装完成后调用 `clear_kv_cache()` 与 `set_global_steps(global_steps)`（`vllm_rollout.py:268-270`）。若集群挂接了跨副本共享的外部 KV 存储（如 MooncakeStoreConnector），`verl` 支持 `external_kv_cache_invalidation="salt"` 模式——强制每次同步传入单调递增的 `global_steps` 作为哈希盐，使旧权重算出的 KV 条目自然不可达，而无需清空其他副本仍在使用的共享存储（`base.py:728-731`, `vllm_async_server.py:1070-1089`）。

---

## 5. 工程上怎样选择与验证

### 5.1 同步方案选型与成本对比

| 维度 | 磁盘 Checkpoint | 共置局部重分片 + CUDA IPC（`naive`） | 分离式 NCCL Broadcast（`nccl`） | 分离式 Sharded NIXL（`sharded_nixl`） |
| --- | --- | --- | --- | --- |
| **瞬时 HBM 占用** | 低（按层流式约 `1–2 GiB`） | `1 × B`（或双缓冲 `2 × B`） | `2 × B`（默认 `2 × 2 GiB = 4 GiB`） | `NB × B` 预注册桶（通常 2 个桶） |
| **70B 理论同步耗时** | ~`72 s`（4 GB/s 读写） | **~`0.57 s`**（8×H100 NVLink，`2048 MiB`） | **~`1.61 s`**（Multi-Sender 100 GB/s）／~`3.71 s`（单 NIC 40 GB/s） | 与跨机总 NIC 带宽线性扩展，且省去训练侧 AllGather 与冗余 TP 传输 |
| **Rollout 弹性扩缩容** | 高（无通信组） | 不适用（与训练绑死同机） | 低（增减副本需 `rebuild_group=True` 重建 NCCL 组） | **高**（按同步动态更新 Peer，缓冲只注册一次） |
| **主要失效条件／风险** | 每步耗时压垮 RL 吞吐 | 受限于单机／共置显存；IPC 释放顺序错会触发 `Limbo` 泄漏 | 单发送端 NIC 瓶颈；多发送端须关闭流水线防死锁；异构硬件不兼容 | 需要 NIXL／UCX 栈与布局干跑支持 |

### 5.2 理论模型估算 vs 上游实测基准（严格区分口径）

为了不混淆不同来源的证据，下面把**本节解析模型估算（70B BF16）**与**上游 `verl` 官方 README 报告的硬件实测（Qwen3-30B-A3B-Base）**分开列出：

1. **解析模型估算（70B BF16 = `140.0 GB` / `130.39 GiB`，由 [code/answers.py](code/answers.py) 复算，完整数据见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：

| 拓扑预设 | 方案／桶大小 | 桶数 | 瞬时 HBM（GiB） | 是否放得下 | 固定开销（s） | 数据传输（s） | 流水气泡（s） | 总耗时（s） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 共置 8×H100 NVLink（汇聚 250 / 传输 300 GB/s，余量 20 GiB） | 磁盘（4 GB/s） | 80 | 1.63 | 是 | 2.000 | 70.000 | 0.000 | 72.000 |
| 同上 | `64 MiB` | 2,087 | 0.125 | 是 | 2.411 | 0.560 | 0.000 | 2.971 |
| 同上 | `512 MiB` | 261 | 1.000 | 是 | 0.221 | 0.560 | 0.002 | 0.782 |
| 同上 | **`2048 MiB`** | **66** | **4.000** | **是** | **0.002** | **0.560** | **0.007** | **0.569** |
| 同上 | `full`（不分桶） | 1 | **130.385** | **OOM** | 0.001 | 0.560 | 0.467 | 1.028 |
| 分离 RDMA Multi-Sender（$R=32$，汇聚 250 / 广播 100 GB/s，余量 16 GiB） | `64 MiB` | 2,087 | 0.125 | 是 | 6.261 | 1.400 | 0.000 | 7.661 |
| 同上 | `512 MiB` | 261 | 1.000 | 是 | 0.783 | 1.400 | 0.002 | 2.185 |
| 同上 | **`2048 MiB`** | **66** | **4.000** | **是** | **0.198** | **1.400** | **0.009** | **1.607** |
| 同上 | `full`（不分桶） | 1 | **130.385** | **OOM** | 0.003 | 1.400 | 0.560 | 1.963 |
| 分离 RDMA 单 NIC（$R=32$，广播 40 GB/s） | `2048 MiB` | 66 | 4.000 | 是 | 0.198 | 3.500 | 0.009 | 3.707 |

   > **留意共置 NVLink `2048 MiB` 的一个反直觉亮点**：该行固定开销不是 $66 \times 1.2\text{ ms} = 79.2\text{ ms}$，而是仅 **`2.4 ms`**！因为当 $BW_{\text{gather}} = 250 < BW_{\text{xfer}} = 300\text{ GB/s}$ 且单桶足够大（`2.147 GB`）时，Stage 1 单桶耗时 `8.59 ms` 大于 Stage 2 单桶耗时 `1.2 + 7.16 = 8.36 ms`，于是所有中间满桶的控制开销都被**完全隐藏**在 Stage 1 背后；只有最后小尾桶（约 `413.56 MB`，Stage 1 仅 `1.65 ms`）与倒数第二桶重叠的一步以及尾桶排空一步各露出一次 `1.2 ms`，合计 `2.4 ms`！反之在 `64 MiB` 时，Stage 1 仅 `0.268 ms`，Stage 2 的 `1.2 ms` 固定开销瞬间穿透流水线成为主瓶颈（`2.411 s`）。

2. **上游 `verl` README 报告的真实硬件测量**（来源：[evidence/upstream/verl/checkpoint_engine_README.md.txt](evidence/upstream/verl/checkpoint_engine_README.md.txt)，模型为 `Qwen/Qwen3-30B-A3B-Base`，Actor FSDP `world_size=2`（Ascend 910C 为 4），`num_rollout=30`，仅测权重接收不含 CUDA IPC 写回 vLLM／SGLang）：
   - **4×8 H100, ConnectX-7 400 Gbps InfiniBand**：NCCL 约 `7 s`（`8.25 GB/s`），NIXL 约 `7 s`（`8.25 GB/s`）；
   - **2×8 H100, ConnectX-7 400 Gbps InfiniBand**：Mooncake 约 `5.93 s`（`9.44 GB/s`）；
   - **2×16 Ascend 910C（超节点）**：HCCL 约 `11 s`（`5.3 GB/s`）；`kimi_ckpt_engine` 卸载 `7 s` + 更新 `3.5 s`（`16.5 GB/s`）。
   - **为何上述实测只有 ~`8–9 GB/s`，远低于单口 400 Gbps（50 GB/s 线速）？** 这正好印证了工程瓶颈不在单段纯线速：未启用多发送端／rank-local 时的单根汇总扇出、FSDP `full_tensor()` 逐小张量同步（MoE 30B-A3B 含大量小专家张量，打包与同步开销更高）以及进程间控制开销共同拉低了有效端到端带宽——也是 `verl` 后续演进出 `multi_sender` 与 `sharded_nixl` 的直接原因。

### 5.3 线上排障与验证清单

1. **同步期间突然 OOM**：检查 `update_weights_bucket_megabytes` 是否设得过大（双缓冲占 `2 × B`）、同步前是否执行了 `release_kv_cache_replicas()`，以及共置 IPC 模式是否把接收端 `ipc_collect()` 放到了 ZMQ ack 之后（`CudaIPCSentDataLimbo` 泄漏）。
2. **NCCL 权重同步永久卡死（Hang）**：
   - 核查未加入广播组的 Actor Rank（`rank == -1`）是否依然完整遍历了权重生成器（否则 FSDP／Megatron 侧 `AllGather` 缺席直接死锁）；
   - 核查开启 `multi_sender` 后是否存在训练组 `AllGather` 与广播组 `Broadcast` 异步交错入队；
   - 核查是否同时开启了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与 PyTorch 分配的 NCCL 缓冲（需用 CuPy 或关闭可扩展段注册冲突）。
3. **同步后回复突然变成乱码或奖励断崖下跌**：
   - 立即做单层权重校验和对比（训练侧导出 vs vLLM `named_parameters()`），重点查 Megatron GQA `linear_qkv` 反交错、MoE 专家展开顺序以及 `drop_tied_alias_updates` 是否遗漏；
   - 检查是否漏调 `clear_kv_cache()` 或未递增外部 KV Cache 的 `global_steps` 盐值；
   - 检查 vLLM `load_weights` 是否原地 `copy_` 到原 `data_ptr()`（若替换了 Tensor 对象地址，已捕获的 CUDA Graph 会继续读旧权重！）。

---

## 6. 代码练习

两道练习的起始框架在 [code/exercises.py](code/exercises.py)，完整参考答案在 [code/answers.py](code/answers.py)，单元测试在 [code/test_answers.py](code/test_answers.py)，结果导出脚本在 [code/run_answers.py](code/run_answers.py)。所有代码均可在普通 CPU 环境运行，无需 GPU。

### 练习一：实现精确并行重分片器、张量名／布局转换器与跨 Rank 流量精算

**目标**：建立训练侧到 Rollout 侧的位精确重分片模型，验证跨任意并行度组合的正确性，并量化最小重叠组相较于朴素全汇聚广播的流量收益。

**输入与要求**：
1. 给定 `TransformerSpec`（4 层 GQA Transformer：`hidden_size=64, num_q_heads=8, num_kv_heads=4, head_dim=8, intermediate_size=128`）和全量 FP32 HF 权重字典（含 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`）。
2. 在 [code/exercises.py](code/exercises.py) 中实现以下核心函数（接口及 `QkvHeadSpec`、`TransformerSpec`、`ParallelConfig` 等数据结构已定义）：
   - `uninterleave_megatron_qkv(linear_qkv_weight, head_spec)` 与 `interleave_hf_to_megatron_qkv(q_proj, k_proj, v_proj, head_spec)`：完成 Megatron-Core 按 GQA 组交错的 `linear_qkv` 与独立 `(q_proj, k_proj, v_proj)` 的互转。
   - `shard_training_weights(full_weights_fp32, spec, cfg)`：按 `(TP_train, PP_train, FSDP_train)` 将 FP32 权重切分到 $W = TP_{\text{train}} \cdot PP_{\text{train}} \cdot FSDP_{\text{train}}$ 张 GPU（ColumnParallel 沿 dim 0、RowParallel 沿 dim 1，随后 FSDP2 `Shard(0)` 沿本地 dim 0 切分）。
   - `reshard_training_to_rollout(train_shards, spec, cfg)`：校验所有训练分片键与精确 2D 形状（防止 size-1 张量静默广播），将训练分片转为 $R = W / TP_{\text{rollout}}$ 个 Rollout 副本（`PP_rollout = 1`），输出 BF16 且融合了 `qkv_proj`（`[local_Q | local_K | local_V]`）与 `gate_up_proj`（`[local_gate | local_up]`）的每卡权重，同时返回精确的 `ReshardTrafficReport`（包含朴素全汇聚广播、最小重叠子组 AllGather 和逐元素直接拥有权 P2P 三种跨卡 BF16 字节数；当跨卡直传流量为 `0` 且朴素流量 `> 0` 时，`savings_vs_naive_ratio` 返回 `None` 以兼容严格 JSON）。
3. **验收条件**：
   - 在覆盖 `TP_train > TP_rollout`、`TP_train == TP_rollout`、`TP_train < TP_rollout`、不可整除比（如 `2 -> 3`）、单卡 `W = 1` 与纯 `FSDP` 的并行组合上，把每个 Rollout 副本反拼回 HF 格式后，所有参数与参考 BF16 权重按原始位模式严格一致（`tensors_bit_equal`，即 `.view(torch.int16)` 逐位相等，区分 `-0.0` 与 `+0.0`）；
   - 验证 Megatron GQA／MQA 及 TP 分片 `linear_qkv` 端到端位精确一致，且朴素连续 `torch.split` 会破坏 GQA 权重；
   - 验证当 `TP_train == TP_rollout` 且 `PP_train == FSDP_train == 1` 时，跨卡流量严格为 `0`；非法并行度或错误分片形状抛出 `ValueError`／`KeyError`（不依赖 `assert`，以便 `python3 -O` 下依然生效）。

<details>
<summary>详解与参考答案</summary>

#### 解题思路

1. **用 2D 逻辑坐标盒统一表达一切分片**：每个 2D 权重矩阵在全局逻辑空间中是一个 `[0, rows) × [0, cols)` 矩形。训练侧每张卡 `(fsdp_t, pp_t, tp_t)` 在其所负责的 Pipeline 阶段上持有精确的 2D 矩形子盒 `_train_box`；Rollout 侧每张卡 `(replica_r, tp_r)` 在全部 $L$ 层上需要精确的 2D 矩形子盒 `_rollout_box`。
2. **求矩形交集即完成重分片与精确流量统计**：对任意 `(dst_gpu, layer, param, src_gpu)` 计算 2D 盒交集 `_intersect_box(src_box, dst_box)`。若交集非空：
   - 当 `src_gpu == dst_gpu` 时计入本地零拷贝命中 `local_hit_bytes`；
   - 当 `src_gpu != dst_gpu` 时计入精确最小跨卡流量 `direct_min_overlap_bytes`；
   - 将训练子片切片转为 `torch.bfloat16`，写入目标融合张量对应偏移（例如 `k_proj` 写入 `qkv_proj` 的 `q_local` 偏移处）。
3. **区分整片子组 AllGather 与 rank-local 直写**：用 `lcm(TP_train, TP_rollout)` 算出与某 `tp_r` 重叠的训练 TP 集合 `overlap_tp_set`。当 `TP_rollout` 整除 `TP_train`（如 `4 -> 2`）时，子组 AllGather 无任何浪费字节，与 `direct_min_overlap_bytes` 完全相等；当 `TP_rollout > TP_train`（如 `2 -> 4`）时，子组 AllGather 会多传一半未用列，而 rank-local 直写能再省一半流量。

#### 完整代码与运行命令

参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。在节目录下运行：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
PYTHONDONTWRITEBYTECODE=1 $PY -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 $PY -O -m unittest discover -s code -p 'test_*.py' -v
```

#### 实测结果摘要（来源：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）

模型总 BF16 字节数 $M_{\text{BF16}} = 294,912\text{ B}$；Megatron GQA 往返 `bit_exact = True`，朴素连续切分 `corrupts_gqa = True`。5 组并行度全部达到所有副本位精确还原（`all_replicas_bit_exact_bf16 = True`）：

| 训练并行 `(TP, PP, FSDP)` → 推理 `TP_r` | 总卡数 $W$／副本数 $R$ | 朴素汇聚+广播（B） | 最小子组 AllGather（B） | 直接最小重叠（B） | 相对朴素节省倍数 |
| --- | --- | --- | --- | --- | --- |
| `(4, 2, 1) -> 2` | `8 / 4` | `2,322,432` | `1,032,192` | `1,032,192` | **`2.25×`** |
| `(4, 2, 2) -> 2` | `16 / 8` | `4,700,160` | `2,211,840` | `2,211,840` | **`2.13×`** |
| `(4, 2, 2) -> 4` | `16 / 4` | `4,700,160` | `884,736` | `884,736` | **`5.31×`** |
| `(2, 2, 2) -> 4` | `8 / 2` | `2,322,432` | `1,032,192` | `516,096` | **`4.50×`** |
| `(1, 1, 4) -> 2` | `4 / 2` | `1,105,920` | `884,736` | `442,368` | **`2.50×`** |

#### 边界条件与常见错误

- **遗漏 RowParallel 的切分轴**：`o_proj` 与 `down_proj` 在 TP 下沿 `dim 1`（输入列）切分，但 FSDP2 `Shard(0)` 仍然沿 `dim 0`（输出行）切分，形成 2D 网格切块；错把 RowParallel 按 dim 0 切分会导致还原错位。
- **在 BF16 舍入前／后混做比较与 `-0.0/+0.0` 陷阱**：FP32 主权重转 BF16 会发生截断／舍入，且普通 `torch.equal` 将 `-0.0` 视作等于 `+0.0`；严格位精确验收应将重分片得到的 BF16 权重与 `ref_fp32.to(torch.bfloat16)` 转为原始整数位视图（`.view(torch.int16)`）后比较。
- **不校验输入分片形状导致静默广播**：PyTorch `dst.copy_(src)` 在 `src` 某一维长度为 `1` 时会静默广播填充整块切片，因此重分片前必须严格检查每个分片的精确 2D 形状。

</details>

### 练习二：建立 70B 分桶权重同步的显存与延迟分析模型

**目标**：量化对比磁盘 Checkpoint、不分桶全量汇聚和双缓冲分桶流水线在 `bucket_size_mb ∈ {64, 256, 512, 2048, full}` 下的瞬时 HBM 峰值、固定控制／树跳开销、流水气泡与端到端同步耗时。

**输入与要求**：
1. 在 [code/exercises.py](code/exercises.py) 中实现 `model_bucketed_weight_sync(profile, bucket_size_mb, mode=...)`，严格校验 `mode`、`SyncHardwareProfile`（含 `num_layers` 及所有浮点字段有限性 `math.isfinite`）与 `bucket_size_mb` 组合，支持三种模式：
   - `"disk_checkpoint"`：写盘 + `fsync` + 读盘，按层流式暂存约 $M / \text{num\_layers}$ 显存（70B 80 层即 $M / 80$，要求 `bucket_size_mb is None`）；
   - `"unbucketed_full"`：单桶物化整模型（无流水重叠，瞬时 HBM 为 $M / \text{GiB}$，要求 `bucket_size_mb is None`）；
   - `"bucketed_pipelined"`：双缓冲流水线（`2 × bucket_size` 瞬时 HBM，要求正整数 `bucket_size_mb`），跨 $N_b = \lceil M / B \rceil$ 桶计算精确的两阶段流水总时间，并将其分解为 `fixed_overhead_s + data_transfer_s + pipeline_bubble_s == total_sync_s`。
2. 覆盖三组 70B BF16（`140.0 GB`）硬件画像：共置 8×H100 NVLink、分离 RDMA 多发送端（$R=32$，100 GB/s）与分离 RDMA 单 NIC（$R=32$，40 GB/s）。
3. **验收条件**：
   - 验证三种分解耗时之和在浮点容差 $10^{-9}$ 内严格等于 `total_sync_s`；
   - 验证 `full` 模式瞬时 HBM 等于 `140e9 / 2^30 ≈ 130.39 GiB` 并判定 `fits_hbm == False`（OOM）；
   - 验证 `64 MiB` 受固定开销拖累显著慢于 `2048 MiB`，且 `2048 MiB` 流水线在共置 NVLink 下 `< 1 s`、在多发送端 RDMA 下 `< 2 s`（甚至快于有无限显存的 `full` 模式）。

<details>
<summary>详解与参考答案</summary>

#### 解题思路

1. **树跳深度与每桶固定开销**：对共置 NVLink 取 `tree_hops = 1`，对分离式 $R$ 接收 Rank 取 NCCL 二叉树深度 $h = \lceil \log_2(R + 1) \rceil$（$R = 32 \Rightarrow h = 6$），单桶固定耗时 $\alpha_{\text{fixed}} = (\alpha_{\text{ctrl}} + h \cdot \alpha_{\text{hop}}) / 1000$。
2. **精确流水线与可加性分解**：
   - 令 `_pipeline_time(bucket_sizes, BW_gather, BW_xfer, fixed)` 计算两阶段双缓冲的精确壁钟时间 $T_{\text{total}}$；
   - 再令 `fixed = 0` 计算无固定开销时的流水时间 $T_0$；
   - 则固定开销的真实净贡献为 `fixed_overhead_s = T_total - T_0`（自动正确处理 Stage 2 固定开销被慢速 Stage 1 掩盖的情形！），理想瓶颈数据时间为 `data_transfer_s = M / min(BW_gather, BW_xfer)`，首尾流水气泡为 `pipeline_bubble_s = T_0 - data_transfer_s`。三者之和恒等于 `total_sync_s`。

#### 运行命令与硬件验证边界

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
PYTHONDONTWRITEBYTECODE=1 $PY code/run_answers.py --output-dir /tmp/sec10_03_verify
```

完整输出归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，核心数字已汇总于第 5.2 节表格。

- **需要真实多机 GPU 集群验证的部分**：解析模型假定了稳态有效带宽与常量单桶控制开销；在真实 H100／InfiniBand 或 Ascend HCCL 集群中，不同消息尺寸还会触发 NCCL 内部协议切换（LL／LL128／Simple）、PCIe／NIC 亲和性降速、以及 MoE 大量小张量的 Python 打包开销，因此上线调参时应结合第 5.2 节的解析模型锁定候选区间（如 `512 MiB`、`1024 MiB`、`2048 MiB`），再在目标集群上实测选优。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么不能在 RL 每一步结束时，直接 `torch.save` 到共享存储再让 vLLM 重新加载？如果强行不写盘、直接对 70B FSDP 模型调用一次全量 `state_dict()` 会发生什么？ | （1）70B BF16 权重单向即 `140 GB`，一写一读加上文件系统同步在 `4 GB/s` PFS 下约需 `72 s`，在步长十几秒的 RL 循环中沦为绝对瓶颈；（2）全量物化 `state_dict` 会在单卡瞬间申请约 `130.39 GiB` 临时 HBM，超过 80 GiB GPU 物理容量直接 OOM，必须改为生成器流式逐张量导出 + 定长分桶（如 `512–2048 MiB`）回收。 |
| **实现分析** | 用 Megatron-Core 训练 GQA 模型并同步给 vLLM 推理，权重转换和分桶接收端各自藏着哪些最容易出 Bug 的细节？ | （1）Megatron 的 `linear_qkv` 按 KV 组交错排布 `[N_kv, g+2, d_h, H]`，直接按 `[Q, K, V]` 连续切分会静默错位，必须先 reshape 反交错再交由 vLLM `packed_modules_mapping` 重排；（2）vLLM 分桶重载需用 `start_reload`／`finish_reload` 包裹使后处理只跑一次，并用 `drop_tied_alias_updates` 剔除被拆散的共享词表别名；（3）同机 CUDA IPC 接收端必须先 `synchronize` + 删缓冲 + `ipc_collect()` 再发末尾 ack，否则会造成 `CudaIPCSentDataLimbo` 显存泄漏。 |
| **方案选择** | 在 128 卡分离式 RL 集群中（训练 64 卡、Rollout 64 卡且需要弹性扩缩容），`NCCLCheckpointEngine` 和 `ShardedNixlCheckpointEngine` 你怎么选？为什么 `verl` 的 NCCL 后端在开启 `multi_sender=True` 时反而要关掉流水线？ | （1）弹性扩缩容优先选 **Sharded NIXL**（或 NIXL）：NCCL 增减副本需重建整套进程组，且训练侧仍需先 AllGather；Sharded NIXL 支持每轮按需更新 Peer、彻底省去训练侧 AllGather，结合 `rank_local_bake` 还能让每张 Rollout TP 卡只收自己的切片盒；（2）`NCCLCheckpointEngine` 开启 `multi_sender` 是为了借用 Actor Rank 0 同节点 NVLink 队友的多张 NIC 扩大外发扇出带宽，但同节点 GPU 同时在 Actor AllGather 组与 Sync Broadcast 组里跑集合通信，若两桶异步流水交错入队会导致双通信组 NCCL 死锁，故源码强制 `pipelined = (self.num_senders == 1)`。 |
| **排障验证** | 线上开启分桶权重同步后，突然出现“同步中途偶发挂死”或“同步后训练 Reward 崩塌但没有报错”，你会按什么顺序排查？ | （1）**排查挂死**：检查 `rank == -1` 的非发送训练卡是否跳过遍历权重生成器（引发 FSDP／Megatron AllGather 死锁）；查 `NCCL_DEBUG=INFO` 与 `expandable_segments:True` 下 NCCL 显存注册冲突；查多发送端通信组入队序；（2）**排查无报错崩塌**：抽取 1 层权重对比训练导出与 vLLM `named_parameters()` 的哈希／逐元素差，定位 GQA 反交错或 MoE 展开错位；核查同步前是否真正中止了在途请求并清空／加盐失效了 KV Cache（含外部共享 KV Store）；检查 `data_ptr()` 是否在 `load_weights` 后变动导致 CUDA Graph 仍读取旧权重。 |

---

## 8. 适用范围与延伸

- **教学简化与边界说明**：
  - 练习一的位精确重分片聚焦于稠密 GQA Transformer 线性层（`q/k/v/o` 与 SwiGLU `gate/up/down`）及 Megatron `linear_qkv` 反交错；未在代码中展开 MoE 专家并行（EP）权重路由映射、量化缩放因子（FP8 block scale）动态重校准与 LoRA 增量同步（仅在源码走查中说明了 `verl` 的处理路径）。
  - 练习二的性能数字为**解析模型估算**（基于显式假设的带宽与单桶延迟参数），用于揭示桶尺寸与拓扑演进的量级规律；真实集群调优必须以目标硬件实测为准（第 5.2 节已将理论估算与 `verl` README 上报的 H100／Ascend 910C 实测口径严格区隔）。
  - 本文核验的 `verl` 行为固定于 `main` 分支 commit `60340a1e`（`0.10.0.dev` 开发版），不代表所有早期稳定发行版均已内置 `sharded_nixl` 或 `multi_sender`。
- **下一步自然问题**：把权重同步本身压到 1–2 秒之后，同步 RL 循环里很快会暴露出下一个更大的气泡——同一批 Prompt 中绝大多数样本几秒就生成完了，但少数超长推理链（长尾 Rollout）拖住全集群空等。下一节 [10.04 长尾 Rollout 与异步 RL 流水线](../04-long-tail-rollout-async-rl-pipeline/README.md) 将沿着这里的 `WeightUpdateTicket` 与版本控制继续展开。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
