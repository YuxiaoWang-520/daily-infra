# 参考资料与证据

主题：大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？
检索时间：`2026-12-02T17:41:45+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 齐次泊松故障下，一阶最优 checkpoint 间隔为 $I_{\text{Young}}^* = \sqrt{2 C_{\text{block}} M}$；高阶精确最优间隔满足 $(1 - \lambda I^*)e^{\lambda(I^* + C_{\text{block}})} = 1$，条件回滚期望为 $1/\lambda - T/(e^{\lambda T} - 1)$ | Young (1974), *CACM* 17(9):530–531（DOI `10.1145/361147.361115`）；Daly (2006), *FGCS* 22(3):303–312（DOI `10.1016/j.future.2004.11.016`） | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 假设独立齐次泊松故障；异步 checkpoint 场景下 $C$ 替换为同步阻塞时间 $C_{\text{block}}$，不计关联批量故障 |
| S2 | Meta Llama 3 405B 在 `16,384` 张 H100 上 `54` 天内遭遇 `419` 次非计划中断（`466` 次总中断，非计划 MTBF $\approx 3.09\text{ h}$），经自动健康检测、坏机隔离、热备替换与快速重启维持 `> 90%` 有效训练时间 | Dubey et al. (2024), *The Llama 3 Herd of Models*（`arXiv:2407.21783`），Section 3.3.4 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | Meta 特定 16k H100 集群 54 天快照实测数据；不同硬件代际与网络拓扑的 MTBF 存在差异 |
| S3 | MegaScale 通过两阶段异步本地暂存 + 后台刷 HDFS、以及重启时分组单点读存储 + 集群广播加载，在超万卡训练下实现 `> 90%` 有效训练时间 | Jiang et al. (2024), *MegaScale*（NSDI '24，`arXiv:2402.15627`） | [`evidence/paper-notes.md`](evidence/paper-notes.md) | ByteDance 万卡集群 + Kubernetes + HDFS 环境实测边界 |
| S4 | Gemini 通过跨机 Host CPU 内存副本将恢复提速 `> 13×`；Oobleck 通过预规划异构流水线模板与 $f+1$ 副本实现无存储重加载恢复；TorchFT 通过副本组隔离与 Lighthouse Quorum 消除健康组全局重启 | Wang et al. (SOSP '23, DOI `10.1145/3600006.3613145`)；Jang et al. (SOSP '23, DOI `10.1145/3600006.3613152`)；`meta-pytorch/torchft` 官方文档 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 内存级方案不能替代低频远端灾备持久化；TorchFT 动态 Quorum 需对齐梯度缩放与学习率／token 时钟 |
| S5 | PyTorch `SimpleElasticAgent._invoke_run` 在 `UNHEALTHY`／`FAILED` 时扣减 `_remaining_restarts` 并调用 `_restart_workers`；在 `HEALTHY` 且 `num_nodes_waiting() > 0` 时主动触发重会合重启且**不扣减重试次数**；`TORCH_ELASTIC_WORKER_IDENTICAL=1` 可走 $O(1)$ Rank 分配快路径 | `pytorch/pytorch` 提交 `66485cb7817fe710036e9d4be40ec567e62c3acb`：`torch/distributed/elastic/agent/server/api.py#L590-L695`、`#L735-L741`、`#L911-L980` | [`evidence/upstream/pytorch/api.py-L523-L696.txt`](evidence/upstream/pytorch/api.py-L523-L696.txt)、[`api.py-L699-L767.txt`](evidence/upstream/pytorch/api.py-L699-L767.txt)、[`api.py-L911-L980.txt`](evidence/upstream/pytorch/api.py-L911-L980.txt) | `origin/main` 固定提交快照；默认分支行为，并非全部历史稳定版默认开启 |
| S6 | `LocalElasticAgent._check_uninterruptible_state_timeout` 在检测到 worker 长期陷入 Linux D-state 时强制将 `_remaining_restarts = 0` 并返回 `UNHEALTHY`，避免在同一台坏硬件宿主机上循环重启；`_start_workers` 默认注入 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` | `pytorch/pytorch` 提交 `66485cb7817fe710036e9d4be40ec567e62c3acb`：`torch/distributed/elastic/agent/server/local_elastic_agent.py#L414-L496`、`#L554-L670` | [`evidence/upstream/pytorch/local_elastic_agent.py-L407-L497.txt`](evidence/upstream/pytorch/local_elastic_agent.py-L407-L497.txt)、[`local_elastic_agent.py-L542-L670.txt`](evidence/upstream/pytorch/local_elastic_agent.py-L542-L670.txt) | D-state 检测仅支持 Linux 且默认关闭（需显式配置 `TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT > 0`） |
| S7 | `DynamicRendezvousHandler` 通过 `_RendezvousState` + `_Action` + `C10dRendezvousBackend.set_state`（`TCPStore.compare_set` CAS）维护成员与心跳（默认 `join=600s`、`last_call=30s`、`close=30s`、`keep_alive_interval=5s × 3`）；满员（`len(participants) == max_nodes`）后到达节点进入 `redundancy_list` 豁免 `join_timeout` 且不触发 `num_nodes_waiting()` | `pytorch/pytorch` 提交 `66485cb7817fe710036e9d4be40ec567e62c3acb`：`dynamic_rendezvous.py#L125-L245`、`#L295-L361`、`#L434-L565`、`#L660-L1017`、`#L1181-L1415`；`c10d_rendezvous_backend.py#L35-L132` | [`evidence/upstream/pytorch/dynamic_rendezvous.py-L125-L245.txt`](evidence/upstream/pytorch/dynamic_rendezvous.py-L125-L245.txt) 等及 [`c10d_rendezvous_backend.py-L35-L132.txt`](evidence/upstream/pytorch/c10d_rendezvous_backend.py-L35-L132.txt) | 源码用 `_RendezvousState` 布尔／集合字段与 `_Action` 驱动，而非单独的 `JOINING/JOINED` 枚举；`cas_backoff_max_seconds` 默认 `0.0` |
| S8 | `16,384` GPU（`MTBF=3.0 h`）下，同步冷重启 ETTR `63.51%`、异步热备 `90.19%`、内存 Peer `95.90%`（64 次 54 天 MC 误差 `< 0.05%`）；`T_repair=24 h` 最优热备 `S*=17`（`+17.18` 个百分点净增益），3D 并行 16 节点副本下热备优于弹性 DP 缩容（`89.43%` vs `85.89%`），纯 DP 1 节点副本下结论反转（`90.61%` vs `89.43%`） | 本节纯标准库 CPU 解析计算与离散事件 Monte Carlo 实验 | [`code/answers.py`](code/answers.py)、[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)、[`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) | 独立泊松与 Erlang-B／生灭稳态理论建模 + CPU 仿真结果；未在真实多机 GPU 集群执行故障注入实测 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **获取与核验时间**：`2026-12-02T17:41:45+08:00`（`Asia/Shanghai`）
- **读取方式（只读提取，不改动本地上游缓存）**：
  `git -C .cache/upstream/pytorch show 66485cb7817fe710036e9d4be40ec567e62c3acb:<path>`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`66485cb7817fe710036e9d4be40ec567e62c3acb`
- **提交日期与主题**：`2026-12-02T07:14:56+00:00`，`[cmake] Compile the NCCL EP sub-build through the compiler launcher (#207248)`
- **稳定版本／tag 与默认分支的关系**：`git describe` 标识为 `trunk/66485cb7817fe710036e9d4be40ec567e62c3acb`，属于主干开发提交快照。文中凡涉及较新特性（例如 `LocalElasticAgent` 的 `TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT`、`DynamicRendezvousHandler` 的 `cas_backoff_max_seconds` 与 `_natural_sort_key`）均已明确区分默认分支现状，不冒充历史稳定发布版默认开启行为。
- **相关文件、函数与固定 commit 永久链接**：
  - [`torch/distributed/elastic/agent/server/api.py#L49-L105`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L49-L105)（`WorkerSpec`）
  - [`torch/distributed/elastic/agent/server/api.py#L210-L295`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L210-L295)（`WorkerState`、`WorkerGroup`）
  - [`torch/distributed/elastic/agent/server/api.py#L523-L696`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L523-L696)（`_rendezvous`、`_assign_worker_ranks`）
  - [`torch/distributed/elastic/agent/server/api.py#L699-L767`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L699-L767)（`_initialize_workers`、`_restart_workers`、`run`）
  - [`torch/distributed/elastic/agent/server/api.py#L911-L980`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L911-L980)（`SimpleElasticAgent._invoke_run`）
  - [`torch/distributed/elastic/agent/server/local_elastic_agent.py#L407-L497`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/local_elastic_agent.py#L407-L497)（`_stop_workers`、`_start_workers`）
  - [`torch/distributed/elastic/agent/server/local_elastic_agent.py#L542-L670`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/local_elastic_agent.py#L542-L670)（`_shutdown`、`_check_uninterruptible_state_timeout`、`_monitor_workers`）
  - [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L125-L245`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L125-L245)（`RendezvousTimeout`、`RendezvousSettings`）
  - [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L295-L361`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L295-L361)（`_RendezvousState`、`_remove_participant_epilogue`）
  - [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L434-L565`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L434-L565)（`_BackendRendezvousStateHolder.sync`、`_sanitize`、`_Action`）
  - [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L660-L1017`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L660-L1017)（`_DistributedRendezvousOpExecutor`、`_RendezvousJoinOp`、`_RendezvousExitOp`、`_RendezvousCloseOp`）
  - [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L1181-L1415`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L1181-L1415)（`DynamicRendezvousHandler.next_rendezvous`、`num_nodes_waiting`、`_start_heartbeats`、`_wrap_store`）
  - [`torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py#L35-L132`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py#L35-L132)（`C10dRendezvousBackend`）
- **本地归档片段、元数据与许可证**：
  - 元数据清单：[`evidence/upstream/pytorch/SOURCE_METADATA.json`](evidence/upstream/pytorch/SOURCE_METADATA.json)
  - 上游许可证原文：[`evidence/upstream/pytorch/LICENSE.txt`](evidence/upstream/pytorch/LICENSE.txt)（BSD-3-Clause）
  - 逐行编号源码节选：[`evidence/upstream/pytorch/`](evidence/upstream/pytorch/SOURCE_METADATA.json) 下共 `14` 份 `.txt` 片段文件。

## 论文记录与阅读笔记

所有原始论文与系统技术报告的题名、作者、发布日期、DOI／arXiv ID、核心假设、公式推导对照及工程差异均已整理归档于 [`evidence/paper-notes.md`](evidence/paper-notes.md)，涵盖：

1. Young (1974), *A First Order Approximation to the Optimum Checkpoint Interval*, CACM 17(9):530–531（DOI `10.1145/361147.361115`）
2. Daly (2006), *A higher order estimate of the optimum checkpoint interval for restart dumps*, FGCS 22(3):303–312（DOI `10.1016/j.future.2004.11.016`）
3. Dubey et al. (2024, Meta), *The Llama 3 Herd of Models*（`arXiv:2407.21783`, Section 3.3.4）
4. Jiang et al. (2024, ByteDance), *MegaScale*（NSDI '24, `arXiv:2402.15627`）
5. Wang et al. (2023), *Gemini: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints*（SOSP '23, DOI `10.1145/3600006.3613145`）
6. Jang et al. (2023), *Oobleck: Resilient Distributed Training of Large Models Using Pipeline Templates*（SOSP '23, DOI `10.1145/3600006.3613152`）
7. Meta / PyTorch `torchft`（`https://github.com/meta-pytorch/torchft`）

## 可复现证据

- **图源**：[`figures/elastic-recovery-ettr-lifecycle.mmd`](figures/elastic-recovery-ettr-lifecycle.mmd)
- **代码与测试**：[`code/exercises.py`](code/exercises.py)、[`code/answers.py`](code/answers.py)、[`code/test_answers.py`](code/test_answers.py)、[`code/run_answers.py`](code/run_answers.py)、[`code/.ruff.toml`](code/.ruff.toml)
- **原始执行日志与 JSON 结果**：
  - [`evidence/runs/cli.txt`](evidence/runs/cli.txt)
  - [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)
  - [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt)
  - [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)
  - [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)
  - [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)
  - [`evidence/runs/ruff-security.txt`](evidence/runs/ruff-security.txt)
  - [`evidence/runs/ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)
  - [`evidence/runs/ruff-format.txt`](evidence/runs/ruff-format.txt)
- **完整性校验清单**：[`evidence/SHA256SUMS`](evidence/SHA256SUMS)
