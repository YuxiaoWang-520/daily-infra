# 参考资料与证据

主题：从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？检索与核验时间：上游仓库拉取于 `2026-12-02T15:27:22+08:00`，源码与论文核验完成于 `2026-12-02T17:12:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 经典 RLHF（InstructGPT）围绕 Actor、Critic、Reference、Reward Model 四角色运转，最大化带逐 token KL 惩罚的奖励目标；PPO-Clip 取悲观下界 $\min(r_t\hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)$ 并结合 GAE 估计优势 | Ouyang et al. (2022) *InstructGPT*, NeurIPS 2022 (`arXiv:2203.02155`), Section 3.2—3.5 & Fig. 2；Schulman et al. (2017) *PPO* (`arXiv:1707.06347`), Section 3 Eq. 7 & Section 5 Eq. 11—12；Schulman et al. (2015) *GAE* (`arXiv:1506.02438`), Eq. 16 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文公式不含 `verl` 额外加入的 `masked_whiten` 与 Dual-Clip；正文已显式区分 |
| S2 | DPO 通过 KL 约束 RLHF 最优策略闭式解消去配分函数 $Z(x)$，将偏好优化转化为仅需离线成对数据 $(x, y_w, y_l)$、可训练策略与冻结 Reference 的极大似然损失，彻底消除在线 Rollout、Critic 与独立 RM | Rafailov et al. (2023) *Direct Preference Optimization*, NeurIPS 2023 (`arXiv:2305.18290`), Section 4, Eq. 4—7 | [evidence/paper-notes.md](evidence/paper-notes.md) | 属离线（off-policy）算法，对静态偏好数据分布覆盖度敏感 |
| S3 | GRPO 取消独立 Critic 网络，对每个问题采样 $G$ 条轨迹并以组内均值与标准差构造相对优势 $\hat{A}_i = (r_i - \bar{r}) / (\operatorname{std}(r) + \epsilon)$，同时把 Schulman $k_3 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$ 无偏非负 KL 估计量直接加入损失函数 | Shao et al. (2024) *DeepSeekMath* (`arXiv:2402.03300`), Section 4.1, Eq. 3—4；Schulman (2020) *Approximating KL Divergence* (`joschu.net/blog/kl-approx.html`) | [evidence/paper-notes.md](evidence/paper-notes.md) | 原论文 Eq. 3 按 `seq-mean-token-mean` 聚合，与 `verl` 默认 `token-mean` 及 `torch.std` 样本标准差存在实现差异，正文已对照 |
| S4 | HybridFlow（`verl`）通过“顶层单控制器 + 底层多控制器”混合编程模型与 3D-HybridEngine 权重重分片，解耦跨角色数据流编排与角色内部分布式执行 | Sheng et al. (2024/2025) *HybridFlow: A Flexible and Efficient RLHF Framework*, EuroSys 2025, DOI `10.1145/3689031.3696075` (`arXiv:2409.19256`) | [evidence/paper-notes.md](evidence/paper-notes.md) | 原论文 $1.53\times$—$20.57\times$ 吞吐提升基于特定实验平台与基线，不可直接外推至任意模型与硬件 |
| S5 | `verl` 通过 `Role` 枚举与 `need_critic`／`need_reference_policy`／`need_reward_model` 动态按算法装配角色：当 `adv_estimator != gae`（如 GRPO）时自动关闭 Critic，LoRA 时置 `ref_in_actor=True` 复用基座权重 | `volcengine/verl` [`verl/trainer/ppo/utils.py` L27-L108](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/utils.py#L27-L108)；[`verl/trainer/ppo/v1/trainer_base.py` L255-L258, L1854-L1858](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L1854-L1858) | [utils.py-roles-and-switches.txt](evidence/upstream/verl/utils.py-roles-and-switches.txt)、[trainer_base.py-step-and-logprobs.txt](evidence/upstream/verl/trainer_base.py-step-and-logprobs.txt) | 核验版本为 `origin/main` `0.10.0.dev`（SHA `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`） |
| S6 | `verl` V1 同步训练器 `PPOTrainerSync` 在 `_step_once` 中依次编排 `gen -> sleep_replicas -> reward -> _balance_batch -> old_log_prob -> ref -> values -> adv -> update_critic -> update_actor`，并在 `on_step_end` 调用 `checkpoint_manager.update_weights` 完成跨引擎权重同步 | `volcengine/verl` [`verl/trainer/ppo/v1/trainer_sync.py` L24-L44](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L24-L44)；[`verl/trainer/ppo/v1/trainer_base.py` L505-L532, L630-L680](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L630-L680) | [trainer_sync.py-full.txt](evidence/upstream/verl/trainer_sync.py-full.txt)、[trainer_base.py-step-and-logprobs.txt](evidence/upstream/verl/trainer_base.py-step-and-logprobs.txt) | 同步共置路径（`trainer_mode="sync"`）；异步与分离式架构由其他子类实现，将于后续小节展开 |
| S7 | `verl` `_compute_old_log_prob` 区分 Decoupled Mode（默认重算训练侧 `old_log_probs` 作为近端锚点 $\pi_{\text{old}}$，隔离训推精度失配）与 Bypass Mode（复用 `rollout_log_probs`），并在 `ppo_loss` 持续追踪 `old_logprobs_mismatch_count` | `volcengine/verl` [`verl/trainer/ppo/v1/trainer_base.py` L1785-L1844](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L1785-L1844)；[`verl/workers/utils/losses.py` L134-L139](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/utils/losses.py#L134-L139) | [trainer_base.py-step-and-logprobs.txt](evidence/upstream/verl/trainer_base.py-step-and-logprobs.txt)、[losses.py-sft-and-ppo-kl.txt](evidence/upstream/verl/losses.py-sft-and-ppo-kl.txt) | 训推数值失配的纠偏权重由 `rollout_corr_helper.py` 在 Decoupled Mode 下计算 |
| S8 | `verl` `core_algos.py` 与 `losses.py` 实现的 GAE（含 `masked_whiten`）、GRPO（`torch.std` Bessel 修正 + `norm_adv_by_std_in_grpo`）、PPO 裁剪（`[-20, 20]` 钳位 + 非对称裁剪 + `clip_ratio_c=3.0` Dual-Clip）与 `kl_penalty`（`k1`/`k2`/`k3`/`k3+` 直通估计器）及 `use_kl_loss` 路径 | `volcengine/verl` [`verl/trainer/ppo/core_algos.py` L216-L331, L1140-L1382, L2194-L2258](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L216-L331)；[`verl/workers/utils/losses.py` L178-L190](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/utils/losses.py#L178-L190) | [core_algos.py-gae-grpo.txt](evidence/upstream/verl/core_algos.py-gae-grpo.txt)、[core_algos.py-policy-loss-and-kl.txt](evidence/upstream/verl/core_algos.py-policy-loss-and-kl.txt)、[losses.py-sft-and-ppo-kl.txt](evidence/upstream/verl/losses.py-sft-and-ppo-kl.txt) | 核验固定 commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66` |
| S9 | 练习一全部手算数值、PPO 裁剪区外梯度归零、$k_3 \ge 0$ 与 50,000 次蒙特卡洛偏差／方差对照、GAE 掩码与 DPO 梯度，以及练习二 7B／70B 显存账本与步时分解，均在本机 CPU 环境下精确运行复现 | 本节参考实现、测试套件与 CPU 运行记录 | [code/answers.py](code/answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt) | 练习一为 PyTorch CPU 精确数值与自动求导验证；练习二为第一性原理显存与 Roofline 分析模型，非 GPU 实机 trace |

## 源码记录

- **官方仓库与远端 URL**：`volcengine/verl`（`https://github.com/volcengine/verl.git`）
- **获取时间及 UTC offset**：`2026-12-02T15:27:22+08:00`（`Asia/Shanghai`，本地只读缓存 `.cache/upstream/verl`）
- **本次核验命令与结果记录**：`git -C .cache/upstream/verl show -s --format="commit: %H%nauthor: %an <%ae>%ndate: %ai%nsubject: %s" 60340a1e25d2069f6ab47cbc46ea1bce79cbee66` 返回 commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`，作者 `Yuhan Yang <yuhanya@amd.com>`，提交日期 `2026-12-02 13:18:39 +0800`，主题 `[doc, hardware, perf] chore: add AMD ROCm (MI355X) linear_cross_entropy kernel benchmark (#8958)`；`verl/version/version` 为 `0.10.0.dev`。
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`
- **稳定版本／tag 与默认分支的关系**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66` 为 `origin/main` 开发主干（`0.10.0.dev`），无正式发布 tag 绑定其上；相比早期稳定版中的单文件 `ray_trainer.py`，主干已将同步／异步编排模块化至 `verl/trainer/ppo/v1/trainer_base.py` 与 `trainer_sync.py`，正文已标明该主干版本特征。
- **相关文件、函数、配置与实际执行路径**：
  - `verl/trainer/ppo/utils.py`：`Role`、`need_reference_policy`、`need_reward_model`、`need_critic`
  - `verl/trainer/ppo/v1/trainer_sync.py`：`PPOTrainerSync`（`on_init_end`、`on_step_end`、`on_sample_end`）
  - `verl/trainer/ppo/v1/trainer_base.py`：`PPOTrainer._setup`、`fit`、`step`、`_step_once`、`_compute_old_log_prob`、`_compute_ref_log_prob`、`_compute_values`、`_compute_advantage`、`_update_critic`、`_update_actor`
  - `verl/trainer/ppo/core_algos.py`：`AdvantageEstimator`、`compute_gae_advantage_return`、`compute_grpo_outcome_advantage`、`agg_loss`、`compute_policy_loss`、`compute_policy_loss_vanilla`、`compute_value_loss`、`kl_penalty`、`kl_penalty_forward`
  - `verl/workers/utils/losses.py`：`sft_loss`、`ppo_loss`、`value_loss`
- **固定 commit 的源码永久链接**：
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/utils.py#L27-L108>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L1-L44>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L630-L680>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L1785-L2024>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L215-L333>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L1140-L1384>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L2194-L2259>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/utils/losses.py#L28-L192>
- **本地归档片段、来源标注与许可证**：
  - 元数据清单：[evidence/upstream/verl/SOURCE_METADATA.json](evidence/upstream/verl/SOURCE_METADATA.json)
  - 许可证原文：[evidence/upstream/verl/LICENSE.txt](evidence/upstream/verl/LICENSE.txt)（Apache License 2.0）
  - 源码节选：[core_algos.py-gae-grpo.txt](evidence/upstream/verl/core_algos.py-gae-grpo.txt)、[core_algos.py-policy-loss-and-kl.txt](evidence/upstream/verl/core_algos.py-policy-loss-and-kl.txt)、[trainer_sync.py-full.txt](evidence/upstream/verl/trainer_sync.py-full.txt)、[trainer_base.py-step-and-logprobs.txt](evidence/upstream/verl/trainer_base.py-step-and-logprobs.txt)、[utils.py-roles-and-switches.txt](evidence/upstream/verl/utils.py-roles-and-switches.txt)、[losses.py-sft-and-ppo-kl.txt](evidence/upstream/verl/losses.py-sft-and-ppo-kl.txt)

## 论文记录与阅读笔记

1. **Schulman et al. (2015, 2017) & Schulman (2020)** — *GAE* / *Proximal Policy Optimization Algorithms* / *Approximating KL Divergence*
   - 作者与发布日期：John Schulman 等（2015 年 6 月 / 2017 年 7 月 / 2020 年 3 月）
   - 链接：`arXiv:1506.02438`（<https://arxiv.org/abs/1506.02438>）、`arXiv:1707.06347`（<https://arxiv.org/abs/1707.06347>）、<http://joschu.net/blog/kl-approx.html>
   - 访问日期：`2026-12-02`
   - 核验范围：PPO-Clip 目标 Eq. 7、截断 GAE Eq. 11—12（与 GAE 论文 Eq. 16）、$k_1/k_2/k_3$ KL 蒙特卡洛估计量的无偏性与方差分析
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)（不镜像原始 PDF）

2. **Ouyang et al. (2022)** — *Training language models to follow instructions with human feedback (InstructGPT)*
   - 作者与发布日期：Long Ouyang, Jeff Wu, Xu Jiang 等（NeurIPS 2022，2022 年 3 月）
   - 链接：`arXiv:2203.02155`（<https://arxiv.org/abs/2203.02155>）
   - 访问日期：`2026-12-02`
   - 核验范围：Section 3.2—3.5 与 Figure 2（SFT → RM → PPO-ptx 四模型在线 RLHF 闭环与逐 token KL 惩罚目标）
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)

3. **Rafailov et al. (2023)** — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
   - 作者与发布日期：Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn（NeurIPS 2023，2023 年 5 月）
   - 链接：`arXiv:2305.18290`（<https://arxiv.org/abs/2305.18290>）
   - 访问日期：`2026-12-02`
   - 核验范围：Section 4 Eq. 4—7（闭式隐式奖励重参数化、配分函数消去与 Bradley-Terry 离线 DPO 损失）
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)

4. **Shao et al. (2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*
   - 作者与发布日期：Zhihong Shao, Peiyi Wang, Qihao Zhu 等（2024 年 2 月）
   - 链接：`arXiv:2402.03300`（<https://arxiv.org/abs/2402.03300>）
   - 访问日期：`2026-12-02`
   - 核验范围：Section 4.1 Eq. 3—4（无 Critic 的 GRPO 组相对优势公式、$k_3$ KL 直接加入目标函数与按序列长度归一化口径）
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)

5. **Sheng et al. (2024/2025)** — *HybridFlow: A Flexible and Efficient RLHF Framework*
   - 作者与发布日期：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu（EuroSys 2025，arXiv 2024 年 9 月）
   - DOI 与链接：`10.1145/3689031.3696075`（<https://doi.org/10.1145/3689031.3696075>）、`arXiv:2409.19256`（<https://arxiv.org/abs/2409.19256>）
   - 访问日期：`2026-12-02`
   - 核验范围：Single-Controller vs Multi-Controller 权衡、Hybrid 编程模型、3D-HybridEngine 模型重分片与 `verl` 架构基础
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)

## 官方文档与其他资料

- **Dual-Clip PPO（Ye et al., 2019，`arXiv:1912.09729`）与 Dr.GRPO（Liu et al., 2025，`arXiv:2503.20783`）**：作为 `verl` `core_algos.py` 中 `clip_ratio_c=3.0` 与 `norm_adv_by_std_in_grpo=False` 配置项的直接注释引源，在 [evidence/paper-notes.md](evidence/paper-notes.md) 与正文第 4.5 节中作为实现差异背景引用。
- **本仓库前置章节**：[04.01 Prefill／Decode 与 KV Cache 复用](../../04-inference-serving/01-prefill-decode-kv-cache/README.md)、[05.03 FSDP／ZeRO 参数、梯度与优化器分片](../../05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md)、[06.01 训练显存账本：参数、梯度、状态与激活](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md)、[07.03 变长序列分桶、packing 与损失分母](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md)。

## 可复现证据

- **图表源码**：[figures/post-training-architectures.mmd](figures/post-training-architectures.mmd)
- **练习、答案与测试代码**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)、[code/README.md](code/README.md)
- **运行输出与检查日志**：
  - CPU 数值与分析模型原始输出：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - 单元测试日志（标准与 `-O` 模式）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 静态检查、安全检查、格式检查与严格类型检查日志：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
