# 论文阅读笔记（04.10：多分支树状投机解码与异步 Agentic 调度扩展）

检索与核对时间：`2026-12-17T11:07:24+08:00`（`Asia/Shanghai`）。原论文 HTML／摘要已缓存于仓库外部 `.cache/upstream/papers/`（不纳入提交），本文件记录可核验的论文定位、核心公式与与引擎实现差异。

---

## 1. Medusa（arXiv:2401.10774v3）

- **题名**：Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads
- **作者**：Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao
- **提交与修订日期**：2024-01-19 提交 v1，2024-06-14 修订 v3
- **官方链接**：<https://arxiv.org/abs/2401.10774>
- **精读章节**：§3.1.1 Medusa Heads、§3.1.2 Tree Attention（含 Figure 2）、§3.2 Medusa-1 / Medusa-2、§3.3.1 Typical Acceptance
- **核心机制与公式**：
  1. **多解码头并行预测**：在主干隐状态上挂 $K$ 个解码头同时预测后续 $t+1 \dots t+K$ 位置，但各头之间缺乏自回归条件依赖（条件独立近似）。
  2. **Tree Attention（§3.1.2）**：第 $k$ 个头取 Top-$s_k$ 候选，做笛卡尔积构成**静态分支树**（例如 $s_1=2, s_2=3 \implies 2 \times 3 = 6$ 条分支）。将所有树节点压平为 1D 序列后，通过拓扑注意力掩码限制每个节点只能关注前缀及自身祖先节点，并根据树深度重置位置索引。
  3. **Typical Acceptance（§3.3.1，有损启发式）**：
     $$p_{\text{original}}(x_{n+k}\mid x_1,\dots,x_{n+k-1}) > \min\left(\epsilon,\, \delta \exp\big(-H(p_{\text{original}}(\cdot \mid x_1,\dots,x_{n+k-1}))\big)\right)$$
     其中 $H(\cdot)$ 为熵，$\epsilon, \delta$ 为超参数；首 token 贪心接受，后续按典型性阈值取最长可接受前缀。在温度 $>0$ 时放弃了严格的分布等价性以换取更高接受长度。
- **与后续引擎差异**：
  - 静态笛卡尔积树存在指数分支爆炸与上下文无关冗余，EAGLE-2 将其改为基于置信度的动态上下文树；
  - 截至 `vllm-project/vllm@69e14ee4`（2026-12-17），vLLM V1/V2 Runner 已不再内置 Medusa 多头树验证。

---

## 2. EAGLE-2（arXiv:2406.16858v2）

- **题名**：EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees
- **作者**：Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang
- **提交与修订日期**：2024-06-24 提交 v1，2024-06-30 修订 v2
- **官方链接**：<https://arxiv.org/abs/2406.16858>
- **精读章节**：§3 Observations（3.1–3.2 校准性观察）、§4 Context-Aware Dynamic Draft Tree（§4.1 Expansion Phase、§4.2 Reranking Phase、Figure 7）
- **核心机制与公式**：
  1. **前提观察（§3）**：真实接受率不仅依赖深度位置，还高度依赖上下文；且 EAGLE 草稿头输出的置信度 $c_j$ 与真实接受率之间具有良好的校准性（well-calibrated）。
  2. **Expansion Phase（§4.1）**：定义节点 $t_i$ 的全局路径价值为根到 $t_i$ 路径上置信度的连乘：
     $$V_i = \prod_{t_j \in \text{Path}(\text{root}, t_i)} p_j \approx \prod_{t_j \in \text{Path}(\text{root}, t_i)} c_j$$
     每一步只从当前层挑出 $V_i$ 最高的 Top-$k$ 节点并行输入草稿模型扩展下一层（借助 Tree Attention）。
  3. **Reranking Phase（§4.2）**：由于 $p_j \in [0, 1]$，子节点价值恒满足 $V_i \le V_{\text{parent}(i)}$。把历史所有候选草稿节点按 $V_i$ 全局重排取 Top-$m$（同分时优先取更浅节点），即可**天然保证选出的 $m$ 个节点构成一棵连通根树**，不会出现“子在父不在”的孤立节点。
- **与引擎实现对应**：
  - SGLang（`sgl-project/sglang@a4e165d2`）的 `organize_draft_results` + `build_tree_kernel_efficient`（`python/sglang/srt/speculative/eagle_utils.py#L258-L393`）完整实现了全局 `torch.topk(..., num_draft_token - 1)` 重排、按索引排序保持树序，以及 `FULL_MASK` / `QLEN_ONLY` / `QLEN_ONLY_BITPACKING` 三种 Tree Attention 掩码模式。

---

## 3. EAGLE-3（arXiv:2503.01840v3）

- **题名**：EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test
- **作者**：Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang
- **提交与修订日期**：2025-03-03 提交 v1，2025-04-23 修订 v3
- **官方链接**：<https://arxiv.org/abs/2503.01840>
- **精读章节**：§3 EAGLE-3、§3.1 Inference Pipeline（Figure 5）、§3.2 Draft Model Training（Figure 6 与 TTT 掩码）
- **核心机制与差异**：
  1. **放弃特征回归（Feature Prediction）**：EAGLE-1/2 强制草稿模型输出拟合目标模型顶层隐状态，存在特征误差累积且阻碍数据规模扩展（scaling law 饱和）。EAGLE-3 移除特征预测损失，直接预测 token。
  2. **多层特征融合（§3.1）**：提取目标模型低、中、高层特征 $l, m, h$（各 $k$ 维），拼接成 $3k$ 维向量后经 FC 降维为 $g \in \mathbb{R}^k$，再与已采样 token 的 embedding $e$ 拼接输入单层草稿解码器。自回归第 2 步及以后，因草稿尚未过目标验证，无法得到目标特征 $g$，改为直接喂入草稿上一步输出特征 $a$。
  3. **Training-Time Test（TTT，§3.2）**：训练阶段模拟推理的多步喂回过程（把草稿自生成输出 $a_{t+j}$ 重新送回草稿模型），通过构建对角／树状训练因果掩码让草稿适应自生成特征分布。
  4. **推理引擎边界对比**：
     - **SGLang（`a4e165d2`）**：同时支持 EAGLE-3 多层融合特征与 EAGLE-2 动态草稿树／Tree Attention（`topk > 1`），通过 `verify_tree_greedy_func`／`tree_speculative_sampling_target_only` 校验后，调用 `_finalize_accept_tree_path` 压缩搬移非连续 KV 槽位；
     - **vLLM（`69e14ee4`）**：实现了 EAGLE-3 多层特征融合（`eagle3_utils.py:set_eagle3_aux_hidden_state_layers` 与 `TargetDependentARSpeculator.propose` 的 `combine_hidden_states`），但当前主干 Runner 为**非树链式投机**（`vllm/config/speculative.py#L549` 明确标注 `non-tree speculation`），改以动态 $K$ 查表（`num_speculative_tokens_per_batch_size`）与异步调度应对并发变化。
