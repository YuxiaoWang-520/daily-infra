# 参考资料与证据

主题：训练慢卡（Straggler）与集体通信 Hang 怎样用 NCCL Watchdog、Flight Recorder 与时间轴精准定位？检索时间：`2026-12-02T17:45:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | PyTorch `WorkNCCL` 在集体通信入队（宿主构造 `WorkNCCL::State`）时刻记录 `workStartTime = steady_clock::now()`；Watchdog 线程每秒轮询 `checkStatus()`，一旦 `now - workStartTime >= timeout`（默认 `10 * 60 * 1000 ms = 600 s`）即置 `WorkStatus::TIMEDOUT` 并抛出 `Watchdog caught collective operation timeout`——因此最早入队的健康 Rank 会最早触发超时（首报者假象）。 | `pytorch/pytorch@66485cb7817fe710036e9d4be40ec567e62c3acb`：`WorkNCCL.cpp:118-133, 208-212, 325-384`；`ProcessGroupNCCLUtils.cpp:335-380`；`NCCLCommon.hpp:141-142` | [WorkNCCL.cpp-L118-L219.txt](evidence/upstream/pytorch/WorkNCCL.cpp-L118-L219.txt)、[WorkNCCL.cpp-L325-L385.txt](evidence/upstream/pytorch/WorkNCCL.cpp-L325-L385.txt)、[ProcessGroupNCCLUtils.cpp-L306-L419.txt](evidence/upstream/pytorch/ProcessGroupNCCLUtils.cpp-L306-L419.txt)、[NCCLCommon.hpp-L38-L161.txt](evidence/upstream/pytorch/NCCLCommon.hpp-L38-L161.txt) | 核验自 2026-12-02 PyTorch 主干 `nccl2` 重构实现；传统 `c10d/ProcessGroupNCCL` 同样在入队时记录开始时间戳并由 Watchdog 轮询判定超时。 |
| S2 | PyTorch Flight Recorder 通过固定容量环形缓冲区（环境变量 `TORCH_FR_BUFFER_SIZE`／`TORCH_NCCL_TRACE_BUFFER_SIZE`，主干默认 `2000`）在宿主侧以轻量级 `std::mutex` 保护记录每条通信的 `record_id`、`pg_id`、`collective_seq_id`、`op_id`、`input_sizes`、`time_created_ns`、`time_discovered_started_ns`、`time_discovered_completed_ns` 与调用栈，并按双事件查询结果映射为 `scheduled`／`started`／`completed` 三态；`retire_id()` 计算耗时前主动释放锁以防 CUDA API 卡死阻塞 dump。 | `pytorch/pytorch@66485cb7817fe710036e9d4be40ec567e62c3acb`：`FlightRecorder.hpp:16-197`；`FlightRecorderDetail.hpp:73-246, 272-363, 415-481`；`FlightRecorder.cpp:7-100` | [FlightRecorder.hpp-L16-L197.txt](evidence/upstream/pytorch/FlightRecorder.hpp-L16-L197.txt)、[FlightRecorderDetail.hpp-L73-L246.txt](evidence/upstream/pytorch/FlightRecorderDetail.hpp-L73-L246.txt)、[FlightRecorderDetail.hpp-L272-L363.txt](evidence/upstream/pytorch/FlightRecorderDetail.hpp-L272-L363.txt)、[FlightRecorderDetail.hpp-L415-L481.txt](evidence/upstream/pytorch/FlightRecorderDetail.hpp-L415-L481.txt)、[FlightRecorder.cpp-L7-L100.txt](evidence/upstream/pytorch/FlightRecorder.cpp-L7-L100.txt) | 注意主干实现使用宿主 `std::mutex` 保护环形 `std::vector`，并非无锁原子队列；另注意在 `nccl2` + `FlightRecorderHook` 路径中 `start/end` 事件由 `WorkNCCL` 侧查询、`Hook` 传空指针并在 `Work` Future 完成时 `retire_completed`。 |
| S3 | 超时或异步错误发生时，`TORCH_FR_DUMP_ON_TIMEOUT`／`TORCH_NCCL_DUMP_ON_TIMEOUT`（默认开启）触发单次（one-shot）异步转储，受 `TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC`／`TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC`（默认 `15000 ms`）限时保护；若符号化调用栈因 GIL 死锁超时，自动降级为 `include_stack_traces = false` 重试以保住元数据。 | `pytorch/pytorch@66485cb7817fe710036e9d4be40ec567e62c3acb`：`FlightRecorder.hpp:338-360`；`FlightRecorderHook.cpp:567-668`；`ProcessGroupNCCL.cpp:713-757` | [FlightRecorder.hpp-L338-L430.txt](evidence/upstream/pytorch/FlightRecorder.hpp-L338-L430.txt)、[FlightRecorderHook.cpp-L464-L668.txt](evidence/upstream/pytorch/FlightRecorderHook.cpp-L464-L668.txt)、[ProcessGroupNCCL.cpp-L713-L775.txt](evidence/upstream/pytorch/ProcessGroupNCCL.cpp-L713-L775.txt) | 同样依赖 `TORCH_NCCL_ASYNC_ERROR_HANDLING`（枚举 `NoHandling=0`, `TearDown=1`, `CleanUpOnly=2`, `SkipCleanUp=3`）决定清理与进程退出策略。 |
| S4 | PyTorch 离线分析器 `fr_trace.py` 通过 `align_trace_from_beginning`、`build_groups_memberships`、`check_no_missing_dump_files`、`find_coalesced_group(_with_non_p2p)`、`Op.match`（`MatchState` 6 个枚举值）与 `error_analysis` 区分缺文件、未入队、类型／尺寸／dtype／状态错配及全员匹配但仍超时等情形；其已知局限是 `check_current_entry_match` 默认将 `first_rank` 视为参照基准。 | `pytorch/pytorch@66485cb7817fe710036e9d4be40ec567e62c3acb`：`fr_trace.py:1-69`；`types.py:57-96, 246-385, 588-738`；`builder.py:68-160, 320-467`；`utils.py:425-645, 699-791` | [fr_trace.py-L1-L69.txt](evidence/upstream/pytorch/fr_trace.py-L1-L69.txt)、[types.py-L57-L100.txt](evidence/upstream/pytorch/types.py-L57-L100.txt)、[types.py-L588-L738.txt](evidence/upstream/pytorch/types.py-L588-L738.txt)、[builder.py-L320-L467.txt](evidence/upstream/pytorch/builder.py-L320-L467.txt)、[utils.py-L425-L645.txt](evidence/upstream/pytorch/utils.py-L425-L645.txt)、[utils.py-L699-L791.txt](evidence/upstream/pytorch/utils.py-L699-L791.txt) | 离线分析依赖各 Rank dump 版本一致与环形缓冲区未在故障前被高频小通信完全覆盖；本节练习一采用多数表决改进 `first_rank` 假设。 |
| S5 | NCCL `v2.32.7-1` RAS 子系统（默认监听 `localhost:28028`，可用 `ncclras -v` 在不终止作业的前提下实时查询）通过独立 RAS 覆盖网络广播收集各通信域状态与主机侧 `collOpCounts`：进程失联报 `INCOMPLETE`（约 60–80 秒后判 `DEAD`），慢卡落后但仍存活时立即报 `RUNNING / MISMATCH` 并精确点名落后 Rank、计数、PID、节点与 GPU；`diagnostics.cc` 与 `progress_monitor.cc` 进一步支持 12 类在线硬件／环境自检及侧流 DMA 进度计数器停滞告警。 | `NVIDIA/nccl@351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（`v2.32.7-1`）：`docs/examples/08_ras/01_fault_detection/README.md:1-340`；`src/ras/client_support.cc:41-92, 1260-1380`；`src/ras/collectives.cc:100-180`；`src/ras/diagnostics.cc:60-180`；`src/ras/progress_monitor.cc:25-206` | [ras-01_fault_detection-README.md-L1-L340.txt](evidence/upstream/nccl/ras-01_fault_detection-README.md-L1-L340.txt)、[client_support.cc-L1260-L1380.txt](evidence/upstream/nccl/client_support.cc-L1260-L1380.txt)、[collectives.cc-L100-L180.txt](evidence/upstream/nccl/collectives.cc-L100-L180.txt)、[diagnostics.cc-L60-L180.txt](evidence/upstream/nccl/diagnostics.cc-L60-L180.txt)、[progress_monitor.cc-L25-L206.txt](evidence/upstream/nccl/progress_monitor.cc-L25-L206.txt) | 需要 `NCCL_RAS_ENABLE=1`（默认开启）；跨机访问需配置 `NCCL_RAS_ADDR` 并注意网络安全隔离；`collOpCounts` 为主机侧 launch 计数，单次瞬时 `MISMATCH` 需结合多次采样确认持续性。 |
| S6 | 万卡级生产训练中，单卡故障、慢卡与通信 Hang 是制约有效训练时间（ETTR／Goodput）的主要来源：Meta Llama 3 405B 54 天预训练（16,384 H100）发生 419 次非预期中断并广泛使用 PyTorch Flight Recorder 定位 Hang；ByteDance MegaScale（12,288 GPU）用 CUDA Event 监控与 3D 并行时间轴克服“健康节点报错、肇事节点失声”的不对称日志难题；Kokolis et al.（FAIR 11 个月、>1.5 亿 GPU 小时）系统建模了规模扩大下的失效率与 ETTR。 | Dubey et al. (`arXiv:2407.21783`, Sec. 3.3.4 & Table 5)；Jiang et al. (`arXiv:2402.15627`, NSDI '24, Sec. 4 & Sec. 5.1–5.2)；Kokolis et al. (`arXiv:2410.21680`, IEEE HPCA 2025) | [paper-notes.md](evidence/paper-notes.md) | 论文数字属于各自集群与时期观测结果，不能直接外推至不同硬件／网络栈；本节极值放大曲线与 8 卡数值算例为独立建模与 CPU 教学验证。 |

## 源码记录

### 1. PyTorch（`pytorch/pytorch`）

- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **获取时间及 UTC offset**：`2026-12-02T17:45:00+08:00`（本地只读缓存 `.cache/upstream/pytorch`，使用 `git show` 固定提交读取）
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`66485cb7817fe710036e9d4be40ec567e62c3acb`（`2026-12-02T07:14:56+00:00`，tag `trunk/66485cb7817fe710036e9d4be40ec567e62c3acb`）
- **稳定版本／tag 与默认分支的关系**：主干（`main`）在 2026 年演进中将 `ProcessGroupNCCL` 迁移至 `c10d/nccl2/` 并将 Flight Recorder 采集抽离为后端无关的 `c10d/hooks/FlightRecorderHook.cpp`，同时保留 `TORCH_NCCL_*` 环境变量别名与 `FlightRecorder<EventType>` 环形缓冲区实现（dump schema 版本 `2.10`）；文中明确区分了 `2.x` 传统原生事件路径与主干 `nccl2` 钩子架构的差异。
- **相关文件、函数、配置与实际执行路径**：
  - 环形缓冲与状态机：`torch/csrc/distributed/c10d/FlightRecorder.hpp`（`FlightRecorder::Entry`、`TORCH_FR_BUFFER_SIZE`／`TORCH_NCCL_TRACE_BUFFER_SIZE` 默认 `2000`）、`FlightRecorderDetail.hpp`（`recordWithResetEnabled`、`update_state`、`dump_entries`、`retire_id`、`getCollectiveTrace`）、`FlightRecorder.cpp`（`DebugInfoWriter::getWriter`）。
  - Watchdog 与超时转储：`torch/csrc/distributed/c10d/NCCLCommon.hpp`（`kProcessGroupNCCLDefaultTimeout = 600000 ms`、`ErrorHandlingMode`）、`nccl2/WorkNCCL.cpp`（`workStartTime`、`WorkNCCL::State::checkStatus`、`setTerminalStatus`）、`nccl2/ProcessGroupNCCLUtils.cpp`（`checkWorkQueue`、`timeoutWatchdog`）、`nccl2/ProcessGroupNCCL.cpp`（`handleWatchdogFailure`、`abortProcess`）、`hooks/FlightRecorderHook.cpp`（`onPre`、`onPost`、`onAbort` 限时异步 dump 与无栈重试）。
  - 离线多卡分析器：`torch/distributed/flight_recorder/fr_trace.py`（`main`）、`components/types.py`（`MatchState`、`EntryState`、`Op.match`）、`components/builder.py`（`build_groups_memberships`、`build_collectives`、`build_db`）、`components/utils.py`（`check_current_entry_match`、`error_analysis`、`find_coalesced_group_with_non_p2p`、`check_no_missing_dump_files`、`align_trace_from_beginning`）。
- **固定 commit 的源码永久链接**：
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/flight_recorder/fr_trace.py`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/flight_recorder/components/types.py`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/flight_recorder/components/builder.py`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/flight_recorder/components/utils.py`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/FlightRecorder.hpp`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/FlightRecorderDetail.hpp`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/NCCLCommon.hpp`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLUtils.cpp`
  - `https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp`
- **本地归档片段、来源标注与许可证**：详见 [evidence/upstream/pytorch/SOURCE_METADATA.json](evidence/upstream/pytorch/SOURCE_METADATA.json) 与 [evidence/upstream/pytorch/LICENSE.txt](evidence/upstream/pytorch/LICENSE.txt)（BSD-3-Clause）。

### 2. NVIDIA NCCL（`NVIDIA/nccl`）

- **官方仓库与远端 URL**：`https://github.com/NVIDIA/nccl.git`
- **获取时间及 UTC offset**：`2026-12-02T17:45:00+08:00`（本地只读缓存 `.cache/upstream/nccl`）
- **核验的默认分支**：`origin/master`
- **完整 commit SHA**：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（`2026-11-23T16:38:49-08:00`，稳定发布 tag `v2.32.7-1`）
- **稳定版本／tag 与默认分支的关系**：`origin/master` 当前即指向正式发布版本 `v2.32.7-1`；RAS 子系统自 NCCL `v2.24` 引入并在 `v2.30+`／`v2.32` 持续增强了 `ncclras` 客户端、12 项在线诊断检查（`diagnostics.cc`）和单 GPU 侧流进度计数器监控（`progress_monitor.cc`）。
- **相关文件、函数、配置与实际执行路径**：
  - 交互故障／慢卡示例：`docs/examples/08_ras/01_fault_detection/README.md`（`exit`/`suspend` 触发 `INCOMPLETE`→`DEAD`；`sleep` 触发 `RUNNING / MISMATCH` 展示落后 Rank 的 launch 计数）。
  - RAS 聚合与分类：`src/ras/collectives.cc`（`rasNetSendCollReq`）、`src/ras/client_support.cc`（`rasACStatus`、`rasACError`、`rasClientRunComms` 对 `nMissingRanks` 与 `collOpCounts` 的逐项核对）。
  - 结构化自检与进度停滞监控：`src/ras/diagnostics.cc`（`rasDiagnosticsChecks` 12 项分发表）、`src/ras/progress_monitor.cc`（`progressCounterMonitorLoop` 侧流异步拷贝与 `PROGRESS_COUNTER_MONITOR_STALE_MS` 停滞告警）。
- **固定 commit 的源码永久链接**：
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/examples/08_ras/01_fault_detection/README.md`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/client_support.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/collectives.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/progress_monitor.cc`
- **本地归档片段、来源标注与许可证**：详见 [evidence/upstream/nccl/SOURCE_METADATA.json](evidence/upstream/nccl/SOURCE_METADATA.json) 与 [evidence/upstream/nccl/LICENSE.txt](evidence/upstream/nccl/LICENSE.txt)（Apache-2.0，部分文件 BSD-3-Clause）。

## 论文记录与阅读笔记

完整元数据、章节定位、生产统计与代码对应关系见 [evidence/paper-notes.md](evidence/paper-notes.md)，覆盖：

1. **Kokolis et al. (2024/2025)**，*Revisiting Reliability in Large-Scale Machine Learning Research Clusters*，`arXiv:2410.21680`，IEEE HPCA 2025。
2. **Dubey et al. (2024)**，*The Llama 3 Herd of Models*，`arXiv:2407.21783`，Section 3.3.4 与 Table 5。
3. **Jiang et al. (2024)**，*MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs*，`arXiv:2402.15627`，USENIX NSDI '24，Section 4 与 Section 5.1–5.2。

## 可复现证据

- **图源**：[figures/flight-recorder-hang-triage.mmd](figures/flight-recorder-hang-triage.mmd)
- **练习与参考答案**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)
- **CPU 实测与静态检查原始输出**：
  - [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - [evidence/runs/cli.txt](evidence/runs/cli.txt)
  - [evidence/runs/unittest.txt](evidence/runs/unittest.txt)
  - [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - [evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - [evidence/runs/ruff.txt](evidence/runs/ruff.txt)
  - [evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)
  - [evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)
  - [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)
- **文件完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
