# 论文与原始算法阅读笔记（10.01）

检索与核验日期：`2026-12-02`（`Asia/Shanghai`）。受学术出版版权与仓库体积限制，本目录不直接镜像原始论文 PDF，而是系统记录各原始文献的核心公式、符号定义、假设前提以及与 `volcengine/verl`（`origin/main` SHA `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`）工程实现之间的对应与差异。

---

## 1. PPO 与 GAE：Schulman et al. (2015, 2017) 及 KL 近似（Schulman, 2020）

- **文献信息**：
  - John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347（2017 年 7 月）.
  - John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, Pieter Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. arXiv:1506.02438（ICLR 2016）.
  - John Schulman. *Approximating KL Divergence*. 个人技术笔记（2020 年 3 月），URL：<http://joschu.net/blog/kl-approx.html>.
- **核验核心公式与机制**：
  1. **PPO-Clip 替代目标（arXiv:1707.06347, Section 3, Eq. 7）**：
     定义重要性采样概率比 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\bigr)$，裁剪代理目标（最大化）为：
     $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\bigl(r_t(\theta)\hat{A}_t,\; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr) \right]$$
     等价的最小化损失为 $\max\bigl(-r_t(\theta)\hat{A}_t,\; -\operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)$。
     - 当 $\hat{A}_t > 0$ 且 $r_t(\theta) > 1 + \epsilon$ 时，取到裁剪项 $-(1+\epsilon)\hat{A}_t$，对 $\log\pi_\theta$ 的梯度为 $0$，防止单步对高优势动作过度拉升概率；
     - 当 $\hat{A}_t < 0$ 且 $r_t(\theta) < 1 - \epsilon$ 时，取到裁剪项 $-(1-\epsilon)\hat{A}_t$，对 $\log\pi_\theta$ 的梯度为 $0$，防止过度打压低优势动作。
  2. **GAE 广义优势估计（arXiv:1506.02438, Eq. 16；arXiv:1707.06347, Section 5, Eq. 11—12）**：
     令 Critic 价值网络预测状态价值 $V_\psi(s_t)$，单步时序差分残差（TD error）为：
     $$\delta_t^V = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)$$
     从序列末尾倒推的截断 GAE 为：
     $$\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-1-t} (\gamma\lambda)^l \delta_{t+l}^V = \delta_t^V + \gamma\lambda \hat{A}_{t+1}^{\text{GAE}(\gamma,\lambda)}$$
     同时 Critic 训练的目标回报（returns）通常取 $R_t = \hat{A}_t + V_\psi(s_t)$。$\lambda=0$ 退化为 1-step TD（低方差、高偏差），$\lambda=1$ 退化为蒙特卡洛回报减去基线（无偏、高方差）。
  3. **KL 散度的三种蒙特卡洛估计量（Schulman, 2020）**：
     记样本来自当前策略 $q = \pi_\theta$，参考分布为 $p = \pi_{\text{ref}}$，定义比值 $r = \frac{p(x)}{q(x)} = \exp(\log \pi_{\text{ref}} - \log \pi_\theta)$，目标估计反向 KL $D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \mathbb{E}_{x\sim \pi_\theta}[-\log r]$：
     - $k_1 = -\log r = \log \pi_\theta - \log \pi_{\text{ref}}$：无偏，但单点可负且方差大；
     - $k_2 = \frac{1}{2}(\log r)^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$：有偏（但接近时偏差小）、非负、低方差；
     - $k_3 = (r - 1) - \log r = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$：利用 $\mathbb{E}_{x\sim q}[r-1] = 0$ 作为控制变量，**既无偏又严格非负**（因 $e^u - u - 1 \ge 0$ 对任意实数 $u$ 恒成立），且方差显著低于 $k_1$。
- **与 `verl` 实现的对应与差异**：
  - `verl/trainer/ppo/core_algos.py:compute_gae_advantage_return`（L216—L263）在倒推 GAE 与构造 `returns = advantages + values` 之后，对有效 response token 额外执行了 `verl_F.masked_whiten(advantages, response_mask)`（批内零均值单位方差白化），这是工程稳定化增强，原论文公式本身不含此步。
  - `verl/trainer/ppo/core_algos.py:compute_policy_loss_vanilla`（L1286—L1382）支持非对称裁剪区间 `[1 - clip_ratio_low, 1 + clip_ratio_high]`，并内置了 Dual-Clip PPO（Ye et al., 2019, `clip_ratio_c = 3.0`）来截断 $\hat{A}_t < 0$ 且 $r_t \gg 1$ 时的极端惩罚；同时在 `exp()` 前将 `log_prob - old_log_prob` 钳位在 `[-20.0, 20.0]`。
  - `verl/trainer/ppo/core_algos.py:kl_penalty`（L2194—L2258）实现了 `k1`/`k2`/`k3`（`low_var_kl`），在 `k3` 中额外将 `ref_logprob - logprob` 钳位至 `[-20, 20]`、将输出钳位至 `[-10, 10]`；并且支持 `k3+` 直通估计器（前向数值用 `k3`，反向梯度借道 `k2`），以修正直接对 `k3` 求导不等于 KL 期望梯度的问题。

---

## 2. InstructGPT 四模型在线 RLHF：Ouyang et al. (2022)

- **文献信息**：
  - Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe. *Training language models to follow instructions with human feedback*. NeurIPS 2022（arXiv:2203.02155，2022 年 3 月）.
- **核验核心机制（Section 3.2—3.5, Figure 2）**：
  - 确立了经典三阶段后训练范式：**Step 1 SFT**（有监督微调）→ **Step 2 RM**（基于人类排序偏好训练 Reward Model，采用 Pairwise Bradley-Terry 损失）→ **Step 3 PPO RL**（在线采样与策略优化）。
  - 在 Step 3 中，系统同时围绕 **4 个模型角色**协同运转：
    1. **Actor（Policy $\pi_\phi$）**：可训练，既要自回归生成响应 $y \sim \pi_\phi(\cdot \mid x)$，又要做前向／反向梯度更新；
    2. **Critic（Value Model $V_\psi$）**：可训练，通常与 Actor 同量级（或由 RM 初始化），为每个生成位置输出标量价值估计以供 GAE 计算，自身同步维护权重、梯度与 AdamW 优化器状态；
    3. **Reference Policy（$\pi^{\text{SFT}}$）**：冻结推理，计算参考对数概率 $\log \pi^{\text{SFT}}(y_t \mid x, y_{<t})$ 以计算逐 token KL 惩罚；
    4. **Reward Model（$r_\theta$）**：冻结推理，对完整 `(x, y)` 给出标量偏好得分（通常打在最后一个有效响应 token 上）。
  - PPO-ptx 优化目标（Section 3.2）：
    $$\text{objective}(\phi) = \mathbb{E}_{(x,y)\sim D_{\pi_\phi}}\!\left[r_\theta(x,y) - \beta \log\frac{\pi_\phi(y\mid x)}{\pi^{\text{SFT}}(y\mid x)}\right] + \gamma \mathbb{E}_{x\sim D_{\text{pretrain}}}\!\left[\log \pi_\phi(x)\right]$$
    在实践实现中，逐 token KL 惩罚 $-\beta(\log \pi_\phi - \log \pi^{\text{SFT}})$ 被直接加到逐 token reward 中，再与末 token 的 RM 得分汇总送入 GAE（与 `verl` 中 `use_kl_in_reward=True` 路径的 `apply_kl_penalty` 一致）。

---

## 3. DPO 离线直接偏好优化：Rafailov et al. (2023)

- **文献信息**：
  - Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023（arXiv:2305.18290，2023 年 5 月）.
- **核验核心推导（Section 4, Eq. 4—7）**：
  - KL 约束 RLHF 目标 $\max_\pi \mathbb{E}[r(x,y)] - \beta D_{\text{KL}}(\pi \parallel \pi_{\text{ref}})$ 具有闭式最优策略：
    $$\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x,y)\right)$$
  - 反解出隐式奖励 $r(x,y) = \beta \log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$，代入 Bradley-Terry 偏好概率 $p(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ 后，配分函数 $\beta \log Z(x)$ 在差值中精确消去，得到纯离线极大似然损失（Eq. 7）：
    $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)\sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
- **对系统架构的决定性影响**：
  - **零在线 Rollout、零 Critic、零独立 RM**：只需要静态离线三元组 $(x, y_w, y_l)$、1 份可训练 Policy 与 1 份冻结 Reference（甚至可提前离线预计算 $\log \pi_{\text{ref}}(y_w \mid x)$ 与 $\log \pi_{\text{ref}}(y_l \mid x)$ 缓存到磁盘，训练期显存退化到与 SFT 同量级，仅微批吞吐变为每对 2 条序列）。
  - 工程代价在于它是 **off-policy（离线分布）** 算法：随着 $\pi_\theta$ 偏离离线数据的生成分布，容易出现分布偏移或同时压低 $y_w$ 与 $y_l$ 概率的退化，无法像在线 RL 那样在推理链探索中实时纠错。

---

## 4. DeepSeekMath 与 GRPO：Shao et al. (2024)

- **文献信息**：
  - Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300（2024 年 2 月）.
- **核验核心公式（Section 4.1, Eq. 3—4）**：
  - **去掉 Critic 网络**：对同一问题 $q$ 用旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组 $G$ 条完整输出 $\{o_1, \dots, o_G\}$，通过结果验证器／奖励模型得到标量得分 $\{r_1, \dots, r_G\}$，再在**组内标准化**作为每条轨迹所有输出 token 共享的相对优势：
    $$\hat{A}_{i,t} = \tilde{r}_i = \frac{r_i - \operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\})}$$
  - **目标函数（Eq. 3）与直接 KL Loss（Eq. 4）**：
    $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[ \frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left( \min\!\left(r_{i,t}(\theta)\hat{A}_{i,t},\; \operatorname{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}\right) - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right) \right]$$
    其中 $\mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$ 采用 Schulman $k_3$ 无偏非负估计量：
    $$\mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log\frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1$$
    注意这里 KL **不加进 reward 里**，而是直接作为可微正则项加在策略损失中（在 `verl` 中对应 `algorithm.use_kl_in_reward=False` 与 `actor_rollout_ref.actor.use_kl_loss=True`, `kl_loss_type=low_var_kl`）。
- **与 `verl` 实现的关键细微差异**：
  1. **样本标准差 vs 总体标准差**：论文 Eq. 3 未区分 $\operatorname{std}$ 的自由度，教科书常以总体标准差（除以 $G$）手算，而 `verl/trainer/ppo/core_algos.py` L321 直接调用 PyTorch `torch.std(scores_tensor)`（默认 `correction=1`，即 Bessel 修正样本标准差，除以 $G-1$），并加 $\epsilon = 10^{-6}$ 防除零；对 $G=4$、奖励 `[1, 0, 1, 0]`，总体标准差为 $0.5$（优势 $\pm 1.0$），样本标准差为 $\sqrt{1/3}\approx 0.5774$（优势约 $\pm 0.8660$）。
  2. **Dr.GRPO 开关**：`verl` 提供 `norm_adv_by_std_in_grpo=False`（对应 Dr.GRPO, arXiv:2503.20783）以消除不同难度题目因标准差差异带来的梯度加权偏差。
  3. **损失聚合分母**：DeepSeekMath Eq. 3 按序列平均后再组内平均（`seq-mean-token-mean`），而 `verl` 默认采用全局 `token-mean`（与 DAPO 消除长短响应权重失衡的做法一致），可通过 `loss_agg_mode` 切换。
  4. **零方差组退化**：当同组 $G$ 条轨迹全部做对或全部做错时，$\operatorname{std}=0$ 导致所有优势 $\hat{A}_i=0$，梯度贡献为零；`verl` V1 为此在 `ReplayBuffer` 中引入了可选的 `algorithm.filter_groups` 机制。

---

## 5. HybridFlow（`verl`）多角色系统架构：Sheng et al. (2024/2025)

- **文献信息**：
  - Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu. *HybridFlow: A Flexible and Efficient RLHF Framework*. EuroSys 2025（DOI: `10.1145/3689031.3696075`，arXiv:2409.19256，2024 年 9 月）.
- **核验核心架构贡献**：
  - **为什么纯 Single-Controller 与纯 Multi-Controller 都不够**：
    - 纯 **Single-Controller**（如早期全集中式调度）控制流清晰、容易表达任意跨角色 DAG（PPO / GRPO / ReMax / 多轮 Agent），但若把节点内部分布式算子逐层由单控制器下发，会产生严重的调度延迟与通信开销；
    - 纯 **Multi-Controller**（如传统 Megatron-LM SPMD 单循环）节点内分布式执行效率极高，但把多个角色（Rollout / Actor / Critic / Ref / RM）的异构并行拓扑与动态数据流硬编码在统一 SPMD 进程组中极难扩展与复用。
  - **Hybrid Programming Model（混合控制器）**：
    - **顶层 Single-Controller（Driver）** 维护全局数据流与角色编排（在 `verl` V1 中即 `PPOTrainer._step_once` 串起 `gen -> reward -> balance -> old_log_prob -> ref -> values -> adv -> update_critic -> update_actor -> update_weights`）；
    - **底层 Multi-Controller（RayWorkerGroup + 独立并行引擎）** 封装每个模型角色内部的高性能分布式执行（训练引擎如 FSDP / Megatron-LM，推理引擎如 vLLM / SGLang / TRT-LLM）。
  - **3D-HybridEngine 与跨阶段 Resharding**：
    - 同一份 Actor 权重在 Rollout 阶段适合推理友好的并行切分（如低 TP + 高 DP + Paged KV Cache），在训练阶段适合高吞吐训练切分（如 FSDP ZeRO-3 或 Megatron TP+PP+DP）；通过运行期无冗余重分片（resharding）与共置引擎的显存休眠／唤醒（`sleep_replicas` / `update_weights`），兼顾灵活编排与硬件利用率（论文在多种 RLHF 工作负载下报告相对既有基线 $1.53\times$—$20.57\times$ 的吞吐提升，该数据属于论文特定集群配置实测，不直接等同于任意新模型／硬件组合）。
