# 原始论文阅读笔记与实现对照（14.03）

检索与核验时间：`2026-12-15T11:02:00+08:00`

## 1. DistTrain（ACM SIGCOMM '25 / `arXiv:2408.04275v4`）

- **题名**：*DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models*
- **作者**：Zili Zhang, Yinmin Zhong, Yimin Jiang, Hanpeng Hu, Jianjian Sun, Zheng Ge, Yibo Zhu, Daxin Jiang, Xin Jin（Peking University / StepFun / Independent）
- **版本与链接**：`arXiv:2408.04275v4 [cs.DC]`（2025-11-28；ACM SIGCOMM '25，DOI: `10.1145/3718958.3750472`，License: CC BY-SA 4.0），<https://arxiv.org/html/2408.04275v4>（本地缓存 `.cache/upstream/papers/2408.04275v4.html`）。
- **实际阅读章节**：Abstract、§2.2（Model Heterogeneity）、§2.3（Data Heterogeneity）、§4.1–4.3（Disaggregated Model Orchestration & Adaptive Formulation）、§5.1–5.3（Disaggregated Preprocessing, Intra- & Inter-microbatch Reordering）、§7.1（Overall Performance）。
- **核心公式与机制**：
  1. **解耦模型编排（§4.1–4.2）**：将 Modality Encoder（$x = TP_{me} \cdot DP_{me} \cdot PP_{me}$ GPU）、LLM Backbone（$y = TP_{lm} \cdot DP_{lm} \cdot PP_{lm}$ GPU）和 Modality Generator（$z$ GPU）拆为独立**Parallelism Unit**，中间通过 Communication Broker 跨越不同 TP/DP/PP 网格连接。
  2. **阶段耗时平衡（§4.2）**：在微批大小 $M$ 下，LLM 单 PP 阶段前向时间为 $T_{lm} = \frac{C_{lm}(TP_{lm}) \cdot M}{PP_{lm}}$；Encoder 必须匹配 LLM 侧每个微批喂入的总样本流，因此其单微批大小为 $\frac{DP_{lm} \cdot M}{DP_{me}}$，单 PP 阶段前向时间为：
     $$T_{me} = \frac{DP_{lm} \cdot M}{DP_{me}} \cdot \frac{C_{me}(TP_{me})}{PP_{me}} = \frac{DP_{lm} \cdot TP_{me} \cdot M}{x} \cdot C_{me}(TP_{me})$$
     由于总通信/同步下各个单元受瓶颈阶段与气泡限制，§4.3 将 $(TP, DP)$ 离散枚举后转化为关于 $(x, y, z)$ 的凸优化问题求解资源配比。
  3. **微批内重排 Intra-microbatch Reordering（§5.2）**：将全局批中所有样本按模态代价 $d_i.\text{size}$ 降序排列，用 LPT 贪心算法分派到 $m$ 个 DP 组，获得小于 $4/3$ 的近似比；因为梯度累加满足交换律，批内重排不改变等价梯度。
  4. **微批间重排 Inter-microbatch Reordering（§5.3，Algorithm 2）**：在 $p$ 阶段 1F1B 流水线中，尾部 $p-1$ 个间隔（cooldown）无法被其他微批填充；把耗时最小的 $p-1$ 个微批放在序列末尾缩小排空体积，其余区间按第 $(i + p - 1)$ 个前向匹配已有间隔体积隐藏快慢卡气泡。
- **实测口径与对应边界**：§7.1 在 1,056–1,296 GPU 规模上评估 MLLM-9B / 15B / 72B（全局批 `1920`，LLM 使用 `TP=8`、`PP=1/2/10`），MLLM-72B（`1176` GPUs）达 `54.7%` MFU，比同构 Megatron-LM 方案提升 `1.2×` MFU、整体相比 Megatron-LM 提升至多 `2.2×` 吞吐；注意 DistTrain 实验包含视觉生成器（SD），纯理解 VLM（无 Generator）可看作 $z=0$ 的特例。

## 2. Cornstarch（ICML '26 / `arXiv:2503.11367v4`）

- **题名**：*Efficient Distributed MLLM Training with Cornstarch*
- **作者**：Insu Jang, Runyu Lu, Nikhil Bansal, Ang Chen, Mosharaf Chowdhury（University of Michigan）
- **版本与链接**：`arXiv:2503.11367v4 [cs.DC]`（2026-05-24，ICML '26，初版 2025-03-14），<https://arxiv.org/html/2503.11367v4>（本地缓存 `.cache/upstream/papers/2503.11367v4.html`）。
- **实际阅读章节**：§2.2（Unique Characteristics of MLLMs）、§3.1（Frozen Status-Aware Pipeline Parallelism，Eqs. (1)–(3)）、§3.2（Token Workload-Balanced Context Parallelism，Eq. (4) & Algorithm 1）、§5.1–5.4（Setup, End-to-End, Frozen-Aware PP Table 2, Workload-Balanced CP Table 3）。
- **核心公式与机制**：
  1. **冻结感知流水线切分（§3.1，Eqs. (1)–(3)）**：单层反向时间 $B_l = B_{wl} + B_{dl}$ 分为参数梯度计算 $B_{wl}$ 与激活数据梯度反传 $B_{dl}$。设 $f(L_l) \in \{\text{True}, \text{False}\}$ 表示层 $L_l$ 是否冻结，$p(L_l)$ 表示层 $L_l$ 之前是否存在可训练参数：
     $$B_l = \begin{cases} B_{wl}, & \text{if } \neg f(L_l) \\ 0, & \text{otherwise} \end{cases} + \begin{cases} B_{dl}, & \text{if } p(L_l) \\ 0, & \text{otherwise} \end{cases}$$
     $$p(L_0) = \neg f(L_0), \qquad p(L_l) = p(L_{l-1}) \lor \neg f(L_l)$$
     关键洞见：即使 Encoder 和 LLM 都被冻结、仅训练中间 Projector，LLM 位于可训练 Projector 之后（$p(L_{\text{LLM}}) = \text{True}$），因此 LLM **仍须执行 $B_{dl}$ 把梯度反传回 Projector**，而处于其前面的冻结 Encoder 既无 $B_{wl}$ 也无 $B_{dl}$（图 1(b) 实测 SigLIP+Llama3.2-1B：全可训练时 Encoder `Fwd/Bwd = 44.43/120.57 ms`、LLM `140.39/375.93 ms`；仅训 Projector 时 Encoder Bwd 降为 `0.50 ms`，LLM Bwd 仍高达 `284.50 ms`）。切分目标为均衡各流水线阶段的 $T_l = F_l + B_l$（1F+1B 代价）。
  2. **双层负载均衡 Context Parallelism（§3.2，Eq. (4) & Algorithm 1）**：多模态序列混合双向图像块掩码与因果文本掩码，导致不同 token 行上的非零注意力块数 $W_b$ 差异巨大。Inter-GPU 阶段将每 $N_B$（如 `128`）个 token 划分为块，统计该块在注意力掩码中的有效计算块数 $W_b$，再用最小堆 LPT 分配到 $G$ 张 GPU；Intra-GPU 阶段再把单块拆为固定上限子块调度至并行 CU 消除 tail spike。
- **与 Megatron-LM 实现对照**：
  - Megatron-LM `LLaVAModel.freeze()`（`llava_model.py` L625–662）支持独立冻结 ViT / Projector / LLM，但标准静态 PP 切分不自动按 $T_l = F_l + B_l$ 重配层数，需要通过 `MimoModel` 或显式 `encoder_pipeline_model_parallel_size` 手工调整阶段；
  - Megatron-LM 的 `split_to_context_parallel_ranks_dynamic_res(..., balance_by_tokens=True)`（`context_parallel.py` L418–443）在视觉 Encoder 侧实现了**按压缩后视觉 token 数与 tubelet 边界连续二分负载均衡**，与 Cornstarch 的块级 LPT（离散重排、可打破连续性）形成对比。

## 3. Qwen2.5-VL Technical Report（`arXiv:2502.13923v1`）

- **题名**：*Qwen2.5-VL Technical Report*
- **作者**：Shuai Bai 等（Qwen Team, Alibaba Group，2025-02-19）
- **链接**：`arXiv:2502.13923v1 [cs.CV]`，<https://arxiv.org/abs/2502.13923>（本地缓存 `.cache/upstream/papers/2502.13923.txt`）。
- **实际阅读定位**：§2.1.1（ViT Window Attention，L364–378）、§3.2（Training Strategy / Dynamic Sequence Packing，L674）。
- **核心结论**：通过仅在 4 层保留全图注意力、其余层使用 `112×112`（`8×8` patch）窗口注意力，使 ViT 复杂度随 patch 数呈线性增长；训练侧将多模态计算负载均衡聚焦于 LLM 输入总序列长度，第一、二阶段动态打包至统一长度 `8,192`，第三阶段提升至 `32,768`。
