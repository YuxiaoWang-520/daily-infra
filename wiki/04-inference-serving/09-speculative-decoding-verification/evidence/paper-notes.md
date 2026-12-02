# 一手论文阅读笔记（Section 04.09：投机解码与无损校验）

检索与核验日期：`2026-12-02`（`Asia/Shanghai`）。由于论文全文受 arXiv 许可与版权限制，本目录不重新分发原始 PDF，仅归档自行整理的公式推导、符号对照、适用前提及与 vLLM V1 源码（commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`）的对应差异。

---

## 1. Leviathan, Kalman & Matias (2023) — *Fast Inference from Transformers via Speculative Decoding*

- **作者与机构**：Yaniv Leviathan, Matan Kalman, Yossi Matias（Google Research）
- **发表与版本**：ICML 2023 Oral（PMLR Vol. 202）；[`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)（v1 提交于 2022-11-30，v2 修订于 2023-05-18）
- **访问日期**：2026-12-02
- **核验位置**：Algorithm 1（Speculative Decoding Step）、Section 2.3（Speculative Sampling）、Section 3（Theorem 3.8 加速比与最优 $\gamma$ 分析）、Appendix A.1（无偏性与分布等价证明）

### 核心符号与公式

| 符号 | 含义 | 说明 |
| --- | --- | --- |
| $M_p$ / $p(x)$ | 目标大模型及其单步条件分布 $p(x \mid \text{prefix})$ | 真正想采样的参考分布，每步需读完整权重 |
| $M_q$ / $q(x)$ | 草稿小模型及其单步条件分布 $q(x \mid \text{prefix})$ | 权重远小于 $M_p$，自回归跑 $\gamma$ 步代价低 |
| $\gamma \in \mathbb{Z}_{\ge 1}$ | 每轮草稿前瞻步数（lookahead length） | 对应 vLLM 的 `num_speculative_tokens`（代码里常记作 $K$） |
| $\alpha \in [0, 1]$ | 单位置期望接受率 $\mathbb{E}[\min(1, p(x)/q(x))]$ | 等价于 $\sum_x \min(p(x), q(x)) = 1 - D_{\text{TV}}(p, q)$ |
| $c \ge 0$ | 单步草稿相对目标的延迟比 $T(M_q) / T(M_p)$ | 假设单步目标校验 $\gamma+1$ 个位置耗时 $\approx T(M_p)$ |

1. **修正拒绝采样（Modified Rejection Sampling，Algorithm 1 & Section 2.3）**：
   - 从草稿分布采样候选 $x \sim q(\cdot)$。
   - 以接受概率 $A(x) = \min\left(1, \frac{p(x)}{q(x)}\right)$ 接受 $x$（当 $q(x) = 0$ 时不抽取 $x$；工程实现里可等价写成对 $u \sim \text{Uniform}(0, 1)$ 判定 $p(x) > u \cdot q(x)$，或对数域 $\log p(x) > \log u + \log q(x)$）。
   - 若被拒绝，则从归一化残差分布重采样修正 token：
     $$p'(x) = \operatorname{norm}(\max(0, p(x) - q(x))) = \frac{\max(0, p(x) - q(x))}{\sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))}$$
2. **分布无损证明（Appendix A.1）**：
   - 先记总接受概率 $\beta = \sum_y q(y) \min\left(1, \frac{p(y)}{q(y)}\right) = \sum_y \min(p(y), q(y))$，则总拒绝概率为：
     $$1 - \beta = 1 - \sum_y \min(p(y), q(y)) = \sum_y \bigl(p(y) - \min(p(y), q(y))\bigr) = \sum_y \max(0, p(y) - q(y))$$
   - 对任意词表元素 $x \in \mathcal{V}$，输出 $x$ 的边际概率由“被草稿抽中并接受”与“草稿被拒后从残差分布重采到 $x$”两条互斥路径相加：
     $$P_{\text{out}}(x) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) + (1 - \beta)\cdot \frac{\max(0, p(x) - q(x))}{1 - \beta} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$
   - 对所有 $x$ 恒等，与温度 $T$、top-k、top-p 截断后的有效概率分布完全兼容（只要 $p$ 是经过同一组采样参数处理后的目标概率）。
3. **奖励 token（Bonus Token）与期望产出 token 数（Section 3）**：
   - 目标模型一次并行前向输入 $\gamma$ 个草稿 token（加上前一个已确认 token 共 $\gamma+1$ 个 query 位置），因此天然算出 $\gamma+1$ 组 logits。
   - 若前 $\gamma$ 个草稿全部接受，第 $\gamma+1$ 组目标 logits 直接额外采样 1 个奖励 token，单轮最多推进 $\gamma+1$ 个 token；若在第 0 个草稿就被拒，修正重采样仍推进 1 个 token，因此单轮推进数恒在 $[1, \gamma+1]$。
   - 在各位置接受事件独立同分布（i.i.d.，概率均为 $\alpha$）假设下，单轮期望产出 token 数为截断几何级数：
     $$\mathbb{E}[\#\text{tokens}] = \sum_{k=0}^{\gamma-1} (k+1)\alpha^k(1-\alpha) + (\gamma+1)\alpha^\gamma = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\alpha < 1；\alpha = 1\text{ 时为 }\gamma+1)$$
4. **墙钟加速比模型（Theorem 3.8）**：
   - 假设目标模型一次并行校验 $\gamma+1$ 个 token 的耗时与单 token Decode $T(M_p)$ 相同，草稿每步耗时 $c \cdot T(M_p)$，则每轮耗时约为 $(\gamma c + 1) T(M_p)$，相对标准自回归的期望墙钟加速比为：
     $$S(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

### 论文假设与真实推理引擎的差异

- **批量与算术强度假设**：Theorem 3.8 隐含假设并行校验 $\gamma+1$ 个位置不增加目标前向耗时（完全处于访存带宽受限区）。但在并发批量 $B$ 增大后，总校验 token 数 $B(\gamma+1)$ 跨越 GPU 的 Roofline 拐点（ridge point），目标前向转为计算受限，校验耗时随 $\gamma+1$ 近似线性增长，导致大 batch 下投机解码不仅失去加速、反而因拒绝浪费算力和草稿延迟变成**负收益**。这也是 vLLM V1 引入 `num_speculative_tokens_per_batch_size` 动态按批量缩减 $K$ 的根本原因。
- **独立同分布接受率假设**：实测中草稿越往后预测（位置 $i$ 越大），误差累积与分布漂移越明显，条件接受率常随位置衰减，因此 vLLM 在 `SpecDecodingStats` 中显式按位置分别统计 `num_accepted_tokens_per_pos`。
- **草稿分布获取方式**：原论文假设同时保留 $q(x)$ 整行词表概率（对应 vLLM `draft_sample_method="probabilistic"` 与 `DraftLogitsCache`）；而 vLLM 默认 `draft_sample_method="greedy"` 将草稿视作 one-hot 分布（在温度 $T > 0$ 下被拒时将残差退化为将 $x_{\text{draft}}$ 屏蔽为 $-\infty$ 后对目标 logits 重采样，见 `_resample_kernel` L992-L1004），从而省去缓存与读取 $[B, K, V]$ 草稿 logits 的显存带宽，且对 one-hot 分布仍保持精确无损。

---

## 2. Chen et al. (2023) — *Accelerating Large Language Model Decoding with Speculative Sampling*

- **作者与机构**：Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper（DeepMind）
- **发表与版本**：[`arXiv:2302.01318`](https://arxiv.org/abs/2302.01318)（v1 提交于 2023-02-02）
- **访问日期**：2026-12-02
- **核验位置**：Algorithm 1（Standard Autoregressive Sampling）、Algorithm 2（Speculative Sampling）、Appendix A（Theorem 1 分布等价证明）

### 核心要点与补充价值

- 与 Leviathan et al. 独立并行推导出同一修正拒绝采样机制（Algorithm 2 记前瞻步数为 $K$，接受概率 $\min(1, p(x_i)/q(x_i))$，残差分布 $\max(0, p(x) - q(x))_+$ 归一化，全部接受后采样奖励 token）。
- 在 70B 规模的 Chinchilla 目标模型配合 4B 草稿模型上系统验证了无损 2×–2.5× 解码加速，并明确讨论了在拒绝位置之后丢弃／回滚目标与草稿 KV Cache 的工程需求。
- 在 Appendix A 中完整给出单步及多步链式展开下联合输出分布与纯目标模型自回归完全一致的证明。

---

## 3. Li et al. (2024) — *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*

- **作者**：Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang
- **发表与版本**：ICML 2024；[`arXiv:2401.15077`](https://arxiv.org/abs/2401.15077)（v1 提交于 2024-01-26）
- **访问日期**：2026-12-02
- **核验位置**：Abstract & Method（特征级自回归与前移一位 token 嵌入消除采样不确定性）、Experiments（LLaMA2-Chat 70B 2.7×–3.5× 加速）

### 核心机制与工程意义

- **为何不直接用独立小模型**：独立草稿模型需要单独维护完整词表映射与全部层权重，小模型表征能力有限导致接受率偏低，且若与目标模型词表或 tokenizer 不一致则无法直接配对。
- **特征级自回归**：EAGLE 认为直接预测离散 token 空间的不确定性高，而在目标模型倒数第二层隐藏特征（second-to-top-layer hidden states，即 `lm_head` 之前的特征 $f_t$）空间做自回归更加平滑。
- **消除采样不确定性**：仅靠历史特征自回归仍不知道上一步随机采样到底选了哪个 token，EAGLE 将**前移一个时间步的已采样 token embedding**与目标隐藏特征拼接送入仅 1 层轻量解码器，再复用目标模型自身的 `lm_head` 输出草稿 logits，显著降低草稿参数量与成本比 $c$，同时保持高接受率与严格无损校验。
- **与 vLLM V1 源码对应**：`vllm/v1/worker/gpu/spec_decode/eagle/speculator.py` 中 `EagleSpeculator` 继承 `TargetDependentARSpeculator`，通过 `model_runner.py` 传入目标前向产出的 `last_hidden_states`（EAGLE-3 另传多层 `aux_hidden_states`），并通过 `share_target_lm_head` 复用目标 `lm_head`。

---

## 4. DeepSeek-AI (2024) — *DeepSeek-V3 Technical Report*（Multi-Token Prediction, MTP）

- **作者**：DeepSeek-AI
- **发表与版本**：[`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)（v1 提交于 2024-12-26）
- **访问日期**：2026-12-02
- **核验位置**：Section 2.2（Multi-Token Prediction 架构与训练目标）、Section 5（推理加速与 MTP 投机解码接受率评估）

### 核心机制与工程意义

- **训推一体的原生草稿头**：DeepSeek-V3 在预训练阶段引入顺序链式 MTP 模块（受 Gloeckle et al. 2024 启发），每个 MTP 模块将上一位置表示与前移 token 的 embedding 经 RMSNorm、线性投影和 1 层轻量 Transformer block 融合，并**与主模型共享 Embedding 层与输出头 `lm_head`**。
- **训练与推理双收益**：训练期提供更密集的多步监督信号并促使主干提前规划未来表示；推理期无需额外训练外挂草稿模型，直接将预训练好的 MTP 模块作为投机解码提议器，报告在不同生成主题下第 2 个预测 token 的接受率达 **85%–90%**，端到端解码吞吐提升约 **1.8× TPS**（报告数值仅针对 DeepSeek-V3 自身架构与评测配置，不能直接外推到任意模型或高并发批量）。
- **与 vLLM V1 源码对应**：`vllm/v1/worker/gpu/spec_decode/mtp/speculator.py` 中 `MTPSpeculator` 同样继承 `TargetDependentARSpeculator`，与 EAGLE 共享目标隐藏状态传递、拒绝回滚与 CUDA Graph 调度基础设施。
