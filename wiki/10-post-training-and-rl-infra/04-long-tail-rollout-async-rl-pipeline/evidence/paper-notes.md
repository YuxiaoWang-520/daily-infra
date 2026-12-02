# 论文与一手技术文档阅读笔记

检索与整理时间：`2026-12-02T16:53:00+08:00`。以下笔记围绕本节主问题——“同步在线 RL 的长尾生成气泡、异步流水线与 off-policy 陈旧度（staleness）及重要性采样（IS）修正之间的权衡”——归纳一手论文和官方数学文档的核心符号、前提假设与工程对应关系。出于版权与仓库精简约束，本文不打包原始论文 PDF，仅归档阅读笔记与可定位的一手引文。

---

## 1. AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning

- **作者**：Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu
- **发布信息**：arXiv preprint `arXiv:2505.24298`（2025 年 5 月发布；入选 NeurIPS 2025）
- **官方链接**：`https://arxiv.org/abs/2505.24298`
- **访问日期**：`2026-12-02`
- **核对章节**：系统动机与同步气泡分析（Section 3）、全异步解耦架构与可中断生成（Section 4）、陈旧度上限 $\eta$ 与 Decoupled PPO 目标（Section 5.2）

### 核心问题与系统机制

1. **同步交替架构的长尾瓶颈**：传统大语言模型 RL 系统（如标准同步 PPO／GRPO）按“整批 Rollout → 全局屏障 → 整批训练 → 权重同步”交替执行。在数学与代码等长思维链（Long-CoT）推理任务中，输出长度呈强重尾分布，少量极长轨迹拖慢整个 Rollout 阶段，导致大部分推理 GPU 在尾段空转、全部训练 GPU 在整段 Rollout 期间等待。
2. **全异步解耦（Fully Asynchronous Decoupling）**：Rollout worker 与 Trainer worker 分配到独立 GPU 池并完全异步运行。Rollout worker 持续流式生成轨迹写入缓冲区，Trainer worker 凑满训练批次即执行梯度更新；同时支持**可中断生成（interruptible generation）**，新权重到来时不必抛弃已生成的长轨迹前缀，而是更新权重后继续生成（单条轨迹可跨多个策略版本）。
3. **有界陈旧度控制（Staleness Bound $\eta$）**：如果放任 Rollout 无限超前或过慢，缓冲区会积累过旧策略版本生成的轨迹（高 off-policy 漂移）。AReaL 通过动态调节 Rollout 与训练的吞吐平衡，并设置最大允许策略版本滞后上限 $\eta$（staleness threshold），在吞吐加速与策略分布偏移之间划定可控边界。
4. **Decoupled PPO 目标（Section 5.2）**：
   - 标准 PPO 将单一旧策略 $\pi_{\text{old}}$ 同时充当两个角色：（a）数据采集分布（behavior policy），以及（b）策略更新信任域锚点（proximal policy）。当异步训练导致数据来自陈旧策略 $\pi_{\text{behav}}$ 时，二者耦合会放大方差或导致严重截断。
   - AReaL 采用解耦三策略形式（理论源自 Hilton et al., 2021，`arXiv:2110.00641`），区分采样轨迹的行为策略 $\pi_{\text{behav}}$、近期信任域锚点策略 $\pi_{\text{prox}}$ 与当前更新策略 $\pi_\theta$：
     $$
     \mathcal{L}_{\text{Decoupled-PPO}}(\theta) = \hat{\mathbb{E}}_t \left[ \frac{\pi_{\text{prox}}(a_t \mid s_t)}{\pi_{\text{behav}}(a_t \mid s_t)} \cdot \min\left( r_t(\theta) A_t,\, \operatorname{clip}\left(r_t(\theta), 1-\epsilon, 1+\epsilon\right) A_t \right) \right]
     $$
     其中 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{prox}}(a_t \mid s_t)}$，而前置权重 $\frac{\pi_{\text{prox}}}{\pi_{\text{behav}}}$ 不回传梯度，专门修正行为分布到近端锚点之间的 off-policy 偏移。
5. **论文报告的性能结果**：在数学与代码推理基准上，相比同卡数高度优化的同步 RL 系统，AReaL 报告了最高 $2.57\times$–$2.77\times$ 的训练加速，同时保持或提升最终推理准确率（注：此为论文在特定集群与模型规模上的报告值，不能直接套用到任意硬件配比或不同任务长度分布）。

### 与 `verl` v1 实现的对应与差异

- **对应**：`verl/trainer/ppo/v1/trainer_separate_async.py` 的 `_compute_old_log_prob()` 与 `verl/trainer/ppo/rollout_corr_helper.py` 完整落地了三策略解耦架构（$\pi_{\text{rollout}}$ 对应 $\pi_{\text{behav}}$，$\pi_{\text{old}}$ 对应 $\pi_{\text{prox}}$，$\pi_\theta$ 对应在线策略），并用 `ReplayBufferAsync.max_off_policy_threshold` 控制版本跨度上限。
- **差异**：`verl` v1 的 `ReplayBufferAsync` 提供 `drop`（超阈丢弃并补采）和 `wait`（无丢弃、阻塞等待最旧在途样本完成）两种显式策略；并且在 `rollout_corr_helper.py` 中对 $\pi_{\text{old}}/\pi_{\text{rollout}}$ 默认支持截断（TIS）与区间过滤（IcePop）及 KL 拒绝采样（RS），进一步抑制重尾重要性权重方差。

---

## 2. IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures

- **作者**：Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Vlad Mnih, Tom Ward, Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, Shane Legg, Koray Kavukcuoglu
- **发布信息**：ICML 2018 / `arXiv:1802.01561`（2018 年 2 月提交，2018 年 7 月 ICML 发表）
- **官方链接**：`https://arxiv.org/abs/1802.01561`
- **访问日期**：`2026-12-02`
- **核对章节**：Section 4（V-trace off-policy actor-critic algorithm）

### 核心公式与偏差—方差权衡

1. **策略滞后问题**：在分布式 Actor-Learner 架构中，Actor 用较旧的行为策略 $\mu$ 异步生成轨迹送入队列，Learner 用较新的目标策略 $\pi$ 做更新，二者之间存在策略滞后（policy lag）。
2. **截断重要性采样（Truncated Importance Sampling, TIS）权重**：对状态—动作对 $(x_t, a_t)$，原始重要性比率为 $\frac{\pi(a_t \mid x_t)}{\mu(a_t \mid x_t)}$。为避免 $\pi$ 与 $\mu$ 偏离时比率爆炸引发极高梯度方差，V-trace 引入两个截断上界 $\bar{\rho} \ge \bar{c}$：
   $$
   \rho_t = \min\left(\bar{\rho},\, \frac{\pi(a_t \mid x_t)}{\mu(a_t \mid x_t)}\right), \qquad c_t = \min\left(\bar{c},\, \frac{\pi(a_t \mid x_t)}{\mu(a_t \mid x_t)}\right)
   $$
3. **V-trace $n$-步价值目标与策略梯度**：
   $$
   v_s = V(x_s) + \sum_{t=s}^{s+n-1} \gamma^{t-s} \left(\prod_{i=s}^{t-1} c_i\right) \rho_t \left(r_t + \gamma V(x_{t+1}) - V(x_t)\right)
   $$
   策略梯度项使用截断权重 $\rho_s$ 加权优势估计：
   $$
   \nabla_\theta \mathcal{J}(\theta) \approx \mathbb{E}_{(x_s, a_s) \sim \mu} \left[\rho_s \nabla_\theta \log \pi_\theta(a_s \mid x_s) \left(r_s + \gamma v_{s+1} - V_\theta(x_s)\right)\right]
   $$
4. **$\bar{\rho}$ 的本质意义**：
   - 当 $\bar{\rho} = \infty$（不截断）时，重要性采样估计**无偏**地指向目标策略 $\pi$，但方差随分布偏移呈指数级恶化（尤其在长序列连乘时有效样本量 ESS 骤降）；
   - 当 $\bar{\rho}$ 有限时（如 $\bar{\rho} \in [1.0, 2.0]$），方差被严格封顶，代价是收敛不动点从纯目标策略 $\pi$ 向行为策略 $\mu$ 轻微偏移（可控偏差换取数值稳定）。

### 与现代 LLM 异步 RL 的对应与差异

- **对应**：LLM 场景下（如 `verl` 的 `compute_rollout_correction_weights`），单 token 截断权重 $\tilde{\rho}_t = \min(C_{\text{IS}}, \pi_{\text{old}}(a_t \mid s_t)/\pi_{\text{rollout}}(a_t \mid s_t))$ 直接继承了 IMPALA 截断重要性采样的核心思想——用上界 $C_{\text{IS}}$ 封顶极端权重方差。
- **差异**：在 GRPO 等无 Critic 的 LLM 推理 RL 中，不存在多步 TD 追踪（无需 $c_t$ 迹截断），奖励通常只在整条回答结束时给出；但单条序列长达数千至上万 token，因此多了“token 级（低方差、有偏）vs sequence 级连乘（无偏、方差爆炸）”的粒度权衡。

---

## 3. Kimi k1.5: Scaling Reinforcement Learning with LLMs

- **作者**：Kimi Team（Angang Du, Bofei Gao, Bowei Xing 等，Moonshot AI）
- **发布信息**：arXiv preprint `arXiv:2501.12599`（2025 年 1 月 22 日）
- **官方链接**：`https://arxiv.org/abs/2501.12599`
- **访问日期**：`2026-12-02`
- **核对章节**：Section 2.6（RL Infrastructure）与 Section 2.6.2（Partial Rollouts）

### 核心机制

1. **长上下文 RL 的长尾痛点**：在将 Long-CoT 上下文扩展到高达 128k token 的 RL 训练中，少量极长回答如果必须在单个迭代内跑完，会让绝大多数 Rollout worker 长时间空转。
2. **Partial Rollouts（部分生成／中断续写）**：
   - 为单次迭代中的 rollout 设定固定输出 token 预算上限；
   - 到达预算仍未输出结束符的长轨迹不会被直接丢弃，而是暂停并将当前上下文与已生成的前缀段存入 **Replay Buffer**；
   - 在后续迭代中从 Replay Buffer 取出这些未完成片段，基于更新后的策略继续生成剩余段（跨迭代 `iter n-m` 到 `iter n` 拼接），避免从头重算前面已生成的长前缀；
   - 配合重复检测（repeat detection）及时终止陷入死循环复读的无效长尾轨迹。
3. **算法副作用（混合策略轨迹）**：一条完整轨迹的前半段由 $\pi_{\theta_t}$ 生成、后半段由 $\pi_{\theta_{t+1}}$ 甚至 $\pi_{\theta_{t+k}}$ 生成，轨迹本身是**多版本混合策略（mixed-policy）**产物。只要在生成阶段逐 token 记录当时实际采样引擎给出的 $\log \pi_{\text{rollout}}(a_t \mid s_t)$，训练时即可在 token 级精确度量每一段对应的行为策略概率，并配合版本跨度限制与 IS 修正控制偏移。

### 与 `verl` v1 实现的对应

- `verl/workers/rollout/llm_server.py` 中的 `FullyAsyncLLMServerClient.generate()` 在请求收到 `stop_reason in ("aborted", "abort")` 时，将 `prompt_ids + final_output.token_ids` 拼接作为下一次请求的输入，累计扣减 `max_tokens`，逐 token 追加新段的 `token_ids`、`log_probs`（及 MoE 的 `routed_experts`），并记录 `min_global_steps` 与 `max_global_steps` 供 `ReplayBufferAsync` 审计陈旧度。

---

## 4. 补充一手资料：Rollout-Train 数值失配与三策略框架

- **来源**：`verl` 官方数学文档 `docs/algo/rollout_corr_math.md`（作者 Yingru Li，commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`）及引用的原研究 Liu, Li et al. (2025) *When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch* (`https://richardli.xyz/rl-collapse`)、Li et al. (2025) `arXiv:2512.23075`。
- **核心洞察**：即便在完全同步（`staleness = 0`）、权重张量来源相同的情况下，Rollout 推理引擎（如 vLLM／SGLang 的 BF16／FP8 算子、PagedAttention 归约顺序、MoE 路由边界差异）与训练引擎（如 FSDP／Megatron 的 BF16／FP32 算子）前向计算得到的 $\log \pi_{\text{rollout}}$ 与 $\log \pi_{\text{old}}$ 仍然不等。当长序列的微小误差在低概率尾部 token 上放大时，会产生巨大的 $\chi^2$ 散度（$\mathbb{E}_\mu[\rho^2] - 1$）并诱发 RL 训练崩塌。因此 `verl` 用同一套三策略 IS／RS 框架统一处理“引擎精度失配（$s=0$）”和“异步版本滞后（$s>0$）”两种 off-policy 来源。
