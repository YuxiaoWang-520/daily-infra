# 参考资料与证据

主题：在线 RL 长尾 Rollout 气泡、异步流水线与 off-policy 陈旧度权衡（第 `10.04` 节）。检索与核验时间：`2026-12-02T16:53:20+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 同步 64 题（512 条轨迹、中位数 1k、p95=2.5k、4 条 16k 拖尾）在恒定单槽步速下理论槽位利用率为 `9.912%`、气泡占比 `90.088%` | 本节解析推导与可复现验证 `code/answers.py::analyze_canonical_sync_step` | `code/answers.py`、`evidence/runs/cpu/results.json` | 理论估算模型（恒定单槽解码速度）；实际 GPU 因小 batch 下 KV Cache 读写减少而略有缓和，但受权重读取地板约束 |
| S2 | 全异步解耦（Rollout 与 Trainer 独立并发）、可中断生成、陈旧度上限 $\eta$ 与 Decoupled PPO 三策略目标（$\pi_{\text{behav}}$ vs $\pi_{\text{prox}}$） | Fu et al. (2025) *AReaL*, `arXiv:2505.24298`, Sections 3, 4, 5.2；理论前置 Hilton et al. (2021) `arXiv:2110.00641` | `evidence/paper-notes.md` | 论文报告的 `2.57×–2.77×` 加速针对其特定数学／代码推理模型与集群配置，不能直接外推至任意硬件配比 |
| S3 | 截断重要性采样 $\rho_t = \min(\bar{\rho}, \pi/\mu)$ 用可控不动点偏差换取有界异策略方差 | Espeholt et al. (2018) *IMPALA*, ICML 2018 / `arXiv:1802.01561`, Section 4（V-trace） | `evidence/paper-notes.md` | 原始 V-trace 面向带多步 TD 迹系数 $c_t$ 的 Actor-Critic；GRPO 场景无多步 Critic 迹，直接借鉴截断 $\rho_t$ 思想 |
| S4 | Partial Rollouts 通过单次迭代 token 预算＋Replay Buffer 跨迭代续写长 CoT 轨迹以消除长尾气泡 | Kimi Team (2025) *Kimi k1.5*, `arXiv:2501.12599`, Section 2.6.2 | `evidence/paper-notes.md` | 论文未公开全部生产调度源码；续写引入跨版本混合策略轨迹，需配合逐 token 采样概率与重复检测 |
| S5 | `verl` v1 共置异步（`colocate_async`）在采满一批时调用 `abort_replicas()`＋`sleep_replicas()`，下步同步权重后 `resume_generation_replicas()`；`FullyAsyncLLMServerClient.generate()` 透明拼接前缀、累计扣减 `max_tokens`、拼接 `log_probs`/`routed_experts` 并追踪 `min_global_steps`/`max_global_steps` | `volcengine/verl` commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`：`verl/trainer/ppo/v1/trainer_colocate_async.py#L19-L50`、`verl/workers/rollout/llm_server.py#L172-L370` | `evidence/upstream/verl/trainer_colocate_async.py-partial-rollout.txt`、`evidence/upstream/verl/llm_server.py-partial-rollout-resume.txt` | 仅代表 `origin/main`（`0.10.0.dev`）核验时刻的实现，非历史稳定 release 默认路径 |
| S6 | `verl` v1 `AgentLoopWorkerTQ` 与 `ReplayBufferAsync` 在 `TransferQueue` 维护 GRPO 组状态机、DAPO 零方差过滤（`np.std(values) == 0.0`）、最旧优先出队，以及 `max_off_policy_threshold`（默认 `8`）下的 `drop` 与无丢弃 `wait` 双策略 | `volcengine/verl` commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`：`verl/trainer/ppo/v1/agent_loop_tq.py#L112-L233`、`verl/trainer/ppo/v1/replay_buffer.py#L86-L116,L264-L396,L517-L630`、`verl/trainer/config/ppo_trainer.yaml#L276-L350` | `evidence/upstream/verl/agent_loop_tq.py-version-tags.txt`、`evidence/upstream/verl/replay_buffer.py-matrix-doc.txt`、`evidence/upstream/verl/replay_buffer.py-dapo-and-selection.txt`、`evidence/upstream/verl/replay_buffer.py-async-staleness.txt`、`evidence/upstream/verl/ppo_trainer.yaml-v1-async-defaults.txt` | 默认 `trainer_mode: sync`、`max_off_policy_strategy: drop`；异步模式与 `wait` 策略需显式配置 |
| S7 | `verl` v1 `PPOTrainerSeparateAsync` 通过 `save_model_to_cpu(0)`／`restore_model_from_cpu(0)` 在 `parameter_sync_step`（默认 `4`）个 mini-batch 间冻结近端锚点 $\pi_{\text{old}}$，并可选在 `benefit > effective_switch_cost` 时借调闲置 Trainer GPU 参与 Rollout | `volcengine/verl` commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`：`verl/trainer/ppo/v1/trainer_separate_async.py#L45-L79,L202-L234,L348-L443` | `evidence/upstream/verl/trainer_separate_async.py-init.txt`、`evidence/upstream/verl/trainer_separate_async.py-decoupled-old-log-prob.txt`、`evidence/upstream/verl/trainer_separate_async.py-switch-and-sync.txt` | `hybrid_rollout.enable_switch` 默认 `false`；`bypass_mode=true` 时跳过 $\pi_{\text{old}}$ 重算退回两策略 |
| S8 | `verl` `rollout_corr_helper.py` 用 `SAFETY_BOUND=20.0` 实现 token／sequence 级 TIS 与 IcePop（`.detach()` 阻断梯度），并计算 ESS、`chi2_token`、`chi2_seq` 与 `log_ppl_diff`，最终在 `core_algos.py` 中乘入 `pg_losses = pg_losses * rollout_is_weights` | `volcengine/verl` commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`：`verl/trainer/ppo/rollout_corr_helper.py#L531-L665,L745-L813,L1025-L1105`、`verl/trainer/ppo/core_algos.py#L1340-L1383`、`docs/algo/rollout_corr_math.md` | `evidence/upstream/verl/rollout_corr_helper.py-tis-icepop.txt`、`evidence/upstream/verl/rollout_corr_helper.py-is-metrics.txt`、`evidence/upstream/verl/rollout_corr_helper.py-chi2-and-entry.txt`、`evidence/upstream/verl/core_algos.py-ppo-rollout-is.txt` | 同时覆盖 `staleness=0` 推理—训练引擎精度失配与 `staleness>0` 异步滞后；`docs/algo/rollout_corr_math.md` 引用了 Liu, Li et al. (2025) |
| S9 | 过采样早停造成高额废算力（`1.50×` 下 `42.4%`）与显著短长度选择偏差（`-22.2%`）；异步有界陈旧度下 `wait` 保持零丢弃与近零偏差、`drop` 加速更高但引入淘汰浪费与长度偏差 | 本节离散事件 CPU 仿真实验 `code/answers.py::run_exercise1_suite` | `code/answers.py`、`code/test_answers.py`、`evidence/runs/cpu/results.json` | 离散事件合成负载 CPU 仿真，用于机制对比，非真实多机 GPU 墙钟秒数 |
| S10 | 随陈旧度 $s$ 增大，未截断 IS 方差与 $\chi^2$ 剧增、耦合 PPO 在 $s \ge 1$ 发生死裁剪崩塌、解耦 TIS 显著压低方差且几乎零死裁剪但高 $s$ 下截断偏差上升；$s=0$ 微小对数概率噪声在 $L=4,000$ 时令 sequence 级 ESS 崩塌至 `0.119` 而 token 级保持 `0.999` | 本节蒙特卡洛 CPU 实验 `code/answers.py::run_exercise2_suite` | `code/answers.py`、`code/test_answers.py`、`evidence/runs/cpu/results.json` | 单步类别策略统计实验，不含多层 Transformer 长期训练动力学 |

---

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/volcengine/verl.git`
- **获取时间及 UTC offset**：`2026-12-02T15:27:22+08:00`（本节只读核验与摘录时间：`2026-12-02T16:53:20+08:00`）
- **本次只读核验命令与结果记录**：
  - `git -C .cache/upstream/verl log -1 --format=fuller 60340a1e25d2069f6ab47cbc46ea1bce79cbee66`（确认 `HEAD -> main, origin/main`，CommitDate `2026-12-02 13:18:39 +0800`）
  - `git -C .cache/upstream/verl show 60340a1e25d2069f6ab47cbc46ea1bce79cbee66:verl/version/version` → `0.10.0.dev`
  - 使用 `git -C .cache/upstream/verl show 60340a1e25d2069f6ab47cbc46ea1bce79cbee66:<path>` 按行摘录核心文件，未修改 `.cache/upstream/verl`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`
- **稳定版本／tag 与默认分支的关系**：本缓存为 shallow blobless clone，仓库 `verl/version/version` 标为 `0.10.0.dev`（开发主干）；v1 异步训练器（`separate_async`、`colocate_async`）与新版 `rollout_corr_helper` 均以该开发快照为准，正文已显式区分开发主干与稳定发布版
- **相关文件、函数、配置与实际执行路径**：
  - `verl/trainer/ppo/v1/trainer_sync.py`：`PPOTrainerSync`
  - `verl/trainer/ppo/v1/trainer_colocate_async.py`：`PPOTrainerColocateAsync.on_sample_end` / `on_step_end`
  - `verl/trainer/ppo/v1/trainer_separate_async.py`：`PPOTrainerSeparateAsync.__init__` / `_compute_old_log_prob` / `on_step_end` / `switch_to_rollout` / `switch_to_trainer`
  - `verl/trainer/ppo/v1/replay_buffer.py`：`ReplayBuffer._dapo_filtered_keys` / `_select_prompt_uids`、`ReplayBufferAsync._stale_terminal_keys` / `_has_enough_samples` / `wait_for_sampleable` / `sample`
  - `verl/workers/rollout/llm_server.py`：`FullyAsyncLLMServerClient.generate`
  - `verl/experimental/agent_loop/agent_loop.py`：`AgentLoopWorker.generate_sequences`
  - `verl/trainer/ppo/v1/agent_loop_tq.py`：`AgentLoopWorkerTQ._run_prompt` / `_agent_loop_postprocess`
  - `verl/trainer/ppo/rollout_corr_helper.py`：`compute_rollout_rejection_mask` / `compute_rollout_correction_weights` / `compute_is_metrics` / `compute_rollout_correction_and_add_to_batch`
  - `verl/trainer/ppo/core_algos.py`：`compute_policy_loss`（`pg_losses = pg_losses * rollout_is_weights`）
  - `verl/trainer/config/ppo_trainer.yaml`：v1 `trainer_mode`、`separate_async`、`sampler` 默认配置
- **固定 commit 的源码永久链接**：
  - [trainer_separate_async.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_separate_async.py)
  - [trainer_colocate_async.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_colocate_async.py)
  - [replay_buffer.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/replay_buffer.py)
  - [llm_server.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/llm_server.py)
  - [agent_loop.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/experimental/agent_loop/agent_loop.py)
  - [agent_loop_tq.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/agent_loop_tq.py)
  - [rollout_corr_helper.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/rollout_corr_helper.py)
  - [core_algos.py](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py)
  - [ppo_trainer.yaml](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/config/ppo_trainer.yaml)
  - [rollout_corr_math.md](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/docs/algo/rollout_corr_math.md)
- **本地归档片段、来源标注与许可证**：
  - 元数据：[evidence/upstream/verl/SOURCE_METADATA.json](evidence/upstream/verl/SOURCE_METADATA.json)
  - 许可证（Apache-2.0）：[evidence/upstream/verl/LICENSE.txt](evidence/upstream/verl/LICENSE.txt)
  - 15 个逐行代码片段均保存在 `evidence/upstream/verl/*.txt`，每份文件顶部保留固定 commit URL 与行号区间。

---

## 论文记录与阅读笔记

详细符号解释、前提假设、推导和与 `verl` 实现的对应差异统一归档在 [evidence/paper-notes.md](evidence/paper-notes.md)。因版权与仓库体积约束不保存原始 PDF 文件，均保留可定位官方链接。

1. **AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning**
   - 作者与发布日期：Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu（2025 年 5 月；NeurIPS 2025）
   - 标识与链接：`arXiv:2505.24298` · `https://arxiv.org/abs/2505.24298`
   - 访问日期：`2026-12-02`
   - 核对章节：Sections 3, 4（异步解耦架构与可中断生成）, 5.2（Decoupled PPO Objective 与 $\eta$ 陈旧度边界）
2. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures**
   - 作者与发布日期：Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Vlad Mnih 等（2018 年 2 月 arXiv / ICML 2018）
   - 标识与链接：`arXiv:1802.01561` · `https://arxiv.org/abs/1802.01561`
   - 访问日期：`2026-12-02`
   - 核对章节：Section 4（V-trace 截断重要性权重 $\rho_t = \min(\bar{\rho}, \pi/\mu)$ 与 $c_t$）
3. **Kimi k1.5: Scaling Reinforcement Learning with LLMs**
   - 作者与发布日期：Kimi Team（Angang Du, Bofei Gao 等，2025 年 1 月 22 日）
   - 标识与链接：`arXiv:2501.12599` · `https://arxiv.org/abs/2501.12599`
   - 访问日期：`2026-12-02`
   - 核对章节：Section 2.6（RL Infrastructure）与 Section 2.6.2（Partial Rollouts & Replay Buffer）

## 官方文档与其他资料

- **`verl` 官方数学文档 `docs/algo/rollout_corr_math.md`**（作者 Yingru Li，随 commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66` 核验，`2026-12-02`）：支撑三策略解耦框架（$\pi_{\text{rollout}} / \pi_{\text{old}} / \pi_\theta$）、TIS／IcePop 数学性质以及 `staleness = 0` 推理—训练失配分析；文中引用 Hilton et al. (2021) `arXiv:2110.00641`、Liu, Li et al. (2025) `https://richardli.xyz/rl-collapse` 与 Li et al. (2025) `arXiv:2512.23075`。

## 可复现证据

- **图源**：[figures/sync-vs-async-rl-timeline.mmd](figures/sync-vs-async-rl-timeline.mmd)
- **练习与参考代码**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/run_answers.py](code/run_answers.py)、[code/test_answers.py](code/test_answers.py)、[code/.ruff.toml](code/.ruff.toml)
- **CPU 实测与工具验证原始记录**：
  - 实验输出 JSON：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - CLI 运行记录：[evidence/runs/cli.txt](evidence/runs/cli.txt)
  - 单元测试（常规与 `-O` 优化模式）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 代码规范与严格类型检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)（覆盖本节全部归档文件，不含任何缓存目录）
