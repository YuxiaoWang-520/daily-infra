# 论文阅读笔记（06.06）

检索与核对时间：`2026-12-28T11:05:00+08:00`（`Asia/Shanghai`）。

## 1. DeepSpeed-Ulysses (`arXiv:2309.14509v2`)

- **题名与作者**：*DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*，Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He（Microsoft），2023-10-04（v2）。
- **arXiv 链接**：https://arxiv.org/abs/2309.14509 （本地缓存：`.cache/upstream/papers/2309.14509.html` / `.txt`）。
- **阅读章节**：`§3.1 System Design`、`§3.2 Communication Analysis`、`§3.3 Memory Efficiency`、`§4.4 Parallel Scaling Study`。
- **核心推导与公式**：
  - 将长度 $N$ 的序列按 $P$ 卡切分为 $N/P$；Attention 前用 3 次 `AllToAll` 将 `Q, K, V` 从序列分片转为头分片（每卡拿全长 $N$ 但只含 $1/P$ 的头），Attention 后用 1 次 `AllToAll` 换回序列分片。
  - 在 NVSwitch / Fat-Tree IB 拓扑下，总消息量为 $M$ 的 `AllToAll` 在 $P$ 卡上每条链路传输 $M/P$。单层前向 `QKV` 总量 $3Nh$ 加上输出 $Nh$，每链路通信量为 $4Nh/P$（若以 $N$ 与 $P$ 同比例扩展，单链路通信量保持 $O(N/P)$ 常数），而 Megatron-SP 的 `AllGather + ReduceScatter` 为 $4Nh$（$O(N)$）。
- **论文与当前实现差异**：
  - 原论文按 MHA 推导（`Q, K, V` 头数相同，直接均分头维度）。现代 GQA/MQA 模型中 `n_kv_heads < n_q_heads`；TorchTitan `UlyssesInnerAttention`（`cp_attention.py:518-524`）在 `num_kv_heads < cp_size` 时先执行 `repeat_interleave(cp_size // num_kv_heads, dim=_HEAD_DIM)`，会导致 `K, V` 通信与瞬态缓冲随复制系数放大，而论文原文未计入该 GQA 复制放大项。

## 2. USP: Unified Sequence Parallelism (`arXiv:2405.07719v5`)

- **题名与作者**：*USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*，Jiarui Fang, Shangchun Zhao（Tencent），2024-07-02（v5）。
- **arXiv 链接**：https://arxiv.org/abs/2405.07719 （本地缓存：`.cache/upstream/papers/2405.07719.html` / `.txt`）。
- **阅读章节**：`§2 Sequence Parallelism Approaches`、`§3 Unified Ulysses-Ring Sequence Parallelism`（Algorithm 1 & Algorithm 2, Figure 3 & Figure 4）、`§4 SP in 4D Parallelism`（Table 2）。
- **核心机制**：
  - 构建 2D 混合网格 $P_{\text{SP}} = P_{\text{Ulysses}} \times P_{\text{Ring}}$：先沿 `ulysses_pg` 做 `AllToAll4D`，再在 `ring_pg` 内执行负载均衡的 `LoadBalance-RingAttention`，最后反方向 `AllToAll4D` 还原序列分片（Algorithm 1）。
  - Algorithm 2 给出因果负载均衡的 `2 × ring_degree` 折叠重排：第 $r$ 个 Ring rank 持有第 $r$ 块与第 $2 P_r - 1 - r$ 块，再按 `ulysses_degree` 切分，使每个 Ring rank 承担完全相等的因果注意力配对数，把纯连续切分下的 4 卡 7×（8 卡约 15×）计算偏斜降至 1.0×。
  - Table 2 总结前向+反向通信：`SP-Ulysses` 为 $8 \cdot \text{AllToAll}$ 约 $(8/N) \cdot bs \cdot L \cdot d$；`SP-Ring` 为 P2P 约 $4 \cdot bs \cdot L \cdot d$；同时激活显存均按 $A/N$ 切分。
- **论文与当前实现差异**：
  - TorchTitan 当前将 `AllGatherKV`（支持 `HeadTailCPLoadBalancer` 与 `PTRR`）和 `Ulysses` 分成两套可组合/独立验证的 `CPInnerAttention` 后端，且 `Ulysses` 要求 `context_parallel_load_balancer=None`（`validation.py:422-426`），由模型/配方显式选择而非单一融合 `USP-Attn` 算子。

## 3. Ring Attention (`arXiv:2310.01889`)

- **题名与作者**：*Ring Attention with Blockwise Transformers for Near-Infinite Context*，Hao Liu, Matei Zaharia, Pieter Abbeel（UC Berkeley），2023-10（本地缓存：`.cache/upstream/papers/2310.01889.html` / `.txt`）。
- **核对要点**：与本仓库 [05.06](../../../05-distributed-parallelism/06-context-parallel-attention/README.md) 保持完全一致——通过分块 Online Softmax（`m, l, u` 或 `LSE`）与环形 P2P 异步轮转（`curr_buffer` / `next_buffer`）将 K/V 显存压到常数级双缓冲，代价是通信次数随 `P_r` 增长且需处理因果三角负载不均。

## 4. ByteCheckpoint (`arXiv:2407.20143`)

- **题名与作者**：*ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development*，Borui Wan 等（ByteDance / PKU），2024-07（本地缓存：`.cache/upstream/papers/2407.20143.txt`）。
- **阅读章节**：`§4.2–§4.3`（D2H 异步流水与 Pinned CPU 内存池 / `/dev/shm`）、`§4.4`（8960 卡下 NCCL 规划 OOM 与 Hang，改用 gRPC/树形协调）。
- **核对要点**：
  - 大规模异步保存的双重内存冲击在工业界同样突出：设备端需防规划阶段通信库懒建链导致 CUDA OOM（`§4.4`），主机端则需 Pinned Memory Pool + Ping-Pong 缓冲及 `/dev/shm` 配额管理（`§4.2`），这与 PyTorch `DefaultStager` + `pinned_max_round_threshold_mb` 的协同治理机制互相印证。
