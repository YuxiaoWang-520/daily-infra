# 审查记录

主题：训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？

文章状态：`published`（已完成技术证据与教学逻辑两轮自审，并通过独立 `python-reviewer` 两轮代码审查正式 `PASS (APPROVED)`）。审查时间：`2026-12-30T11:25:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：主执行代理完成**第一轮技术证据自审**；独立 Python 审查 subagent `python-reviewer`（`96bbd80c-f740-4030-a32e-3b1e96d3e281`）对 `code/` 执行**独立代码审查**（首轮报告 `0 CRITICAL / 4 HIGH / 4 MEDIUM / 0 LOW`，全部 8 项修复后经同一独立 `python-reviewer` 复审正式签核 **`PASS (APPROVED)`**）。

教学审查执行者与方式：主执行代理完成**第二轮教学逻辑与表达自审**。

---

## 第一轮：技术事实与证据

- [x] 主问题对应万卡多周预训练中的真实非平稳运维事故（故障风暴、并发 I/O 背压与热改取模跳变），核心结论有直接的一手证据。
- [x] 涉及引擎均实际核验并固定最新默认分支 commit SHA：PyTorch（`6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea`）、TorchTitan（`ef71112a64745758bc585616a732aa930cfa26a1`）与 TorchFT（`85fbd2f17be44c399127139b369a726af5347f70`），记录检索时间 `2026-12-30T11:02:00+08:00`。
- [x] 源码入口、状态与执行条件已逐行核对，固定 commit 永久链接与逐行编号节选及 `LICENSE.txt` 均归档于 `evidence/upstream/`。
- [x] 算法主题核对 CheckFreq（USENIX FAST '21）、Bougeret et al.（SC '11）与 ByteCheckpoint（`arXiv:2407.20143v4`），明确区分单机开销定频、理论 Weibull 调度与分布式训练单调步协调差异。
- [x] Weibull 数值、Gamma-Poisson 右删失轨迹、Daly 精确方程、Erlang-B 耗尽率、取模跳变及 16 组 30 天仿真数据全部通过纯标准库复算并与 `evidence/runs/cpu/results.json` 一致。
- [x] 两道代码练习具备完整参考实现、边界校验、三环境单元测试（Python 3.12 标准模式／`-O` 模式及系统 Python 3.9，7/7 全通过）、`mypy --strict` 零错误零 `# type: ignore`、`ruff`（含 `S`、`C90`、`PLR`、`format`）零错误及独立 `python-reviewer` 签核 `PASS (APPROVED)`。
- [x] 严格区分纯标准库 CPU 离散事件仿真、`PyTorch 2.15.0` CPU `DefaultStager` 隔离探针实测与未在真实万卡 GPU 集群注入物理故障的边界。
- [x] 参考资料、论文笔记、源码证据、Mermaid 图源和原始运行日志均已归档并写入 `evidence/SHA256SUMS`。

### 实际发现与修正（含独立 `python-reviewer` 全部 8 项修复）

| 严重程度 | 来源与观察到的问题 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **HIGH** | `[python-reviewer]` `_execute_quorum_checkpoint` 在等待 `in_flight_persist_end` 与 `staging` 时未拦截 `ctx.events`，且循环开头跳过 `<= wall_hours` 的事件，导致 `torchft_quorum_adaptive` 静默漏掉 18 次故障（`304` vs `322`） | 抽取 `_advance_quorum_blocking` 在阻塞窗内实时处理故障事件并移除静默跳过逻辑，同时对齐 `_advance_global_blocking` 的 `<= target_end` 判定 | 30 天 Trace 四种策略 `failures_total` 严格一致等于 `322`，单测强校验全部通过 |
| **HIGH** | `[python-reviewer]` `_handle_global_failure` 处理恢复期嵌套故障时未重算 `_ready_spares_at` 与 `_select_recovery_duration`，漏记热备耗尽与 `45 min` 冷恢复延长 | 在嵌套故障循环内逐次重算可用热备与冷热恢复耗时，累加 `spare_exhaustions` 并取 `max(rec_end, ...)` | 重跑 16 组 30 天仿真，静态基线／仅自适应热备耗尽统一计入 `110` 次（均 `97.62` 次） |
| **HIGH** | `[python-reviewer]` `_run_torchft_quorum_policy` 按切片累计 `round(dt / step_hours)` 存在微步舍入漂移 | 在 `_QuorumSimState` 增加连续累加器 `compute_hours_since_ckpt`，与 `_GlobalSimState` 口径统一 | `next_ckpt_t` 与 `step_cursor` 零漂移，`test_answers.py` 全通过 |
| **HIGH** | `[python-reviewer]` `simulate_nonstationary_policies` 遍历字符串字面量元组时可能被严格类型检查推为 `str` 而非 `ControlPolicyName` | 显式声明 `global_policies: tuple[ControlPolicyName, ...]` | `mypy --strict` 零错误通过 |
| **HIGH** | `[自审]` 初版仿真中对称 `0.5` EMA + 普通 `15%` 迟滞把周期锁死在 `278 < 315` 的背压地板下方，导致 TorchFT 下出现 `3.808 h` 背压停顿 | 引入**快升慢降非对称 EMA**（`0.9 / 0.3`）与**非对称安全地板旁路**（`safety_floor_raise`），一旦低于地板立即抬升 | 16 组 30 天平均背压停顿从数小时压降至 `0.0079–0.0080 h`（`275×` 降幅），写入正文第 3.1 节陷阱澄清 |
| **MEDIUM** | `[python-reviewer]` `erlang_b_exhaustion(0, 0.0)` 返回 `1.0` 与 `select_dynamic_spares(0.0, ...) == 0` 契约不一致 | 明确零到达流量（`offered_load == 0.0`）阻塞率为 `0.0` 并更新函数文档字符串 | `test_erlang_b_and_dynamic_spares` 零负荷边界测试通过 |
| **MEDIUM** | `[python-reviewer]` `run_answers._aggregate_multi_seed` 用 `ClusterTraceConfig(seed=...)` 丢弃了传入 `sim_cfg` 的其他参数；`os.write` 未防部分写、`os.link` 未捕获 `FileExistsError`、异常分支可能跳过 `os.close(dir_fd)` | 改用 `dataclasses.replace(sim_cfg, seed=...)`；改用 `os.fdopen` 全量写入、捕获 `FileExistsError` 退出、嵌套 `try/finally` 确保关闭 `dir_fd` | 路径安全与防覆盖测试全通过 |
| **MEDIUM** | `[python-reviewer]` `ClusterTraceConfig` 含未使用的 `step_time_sec`/`staging_block_sec`；`persist_headroom`/`hysteresis_rel`/`min_dwell_steps` 及极端长零故障 `gamma**10000` 缺边界校验 | 移除冗余字段，补齐全部 `math.isfinite` 与范围校验，并为极长零故障施加 `_MIN_ALPHA_FLOOR = 1e-12` 防止下溢 | 新增极限与非法输入单测全通过，`ruff` 零警告 |

---

## 第二轮：教学逻辑与表达

- [x] 从 16,384 GPU 第 10 天遇到故障风暴、900 s 存储拥塞与热改取模事故出发，引出唯一主问题。
- [x] 从 Weibull 形态表、右删失 Gamma-Poisson 追踪、CheckFreq／背压双地板到源码实现与 30 天仿真对照，层层递进。
- [x] Mermaid 图（`figures/adaptive-fault-tolerance-cadence-loop.mmd`）无 HTML 标签、与正文嵌入式代码块逐字节一致。
- [x] 诚实解释了“仅自适应节拍不解决热备耗尽”以及“动态热备下回滚绝对小时数因有效训练时长增多而略升”的反直觉现象，不隐藏数字。
- [x] 两道代码练习不依赖提前阅读答案，详解包含推导、常见错误与真实验证边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 正文无非代码数字反引号误裹，CJK 与 Latin／数字间空格经脚本校验 `0` 处遗漏，所有链接有效且无占位符。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **MEDIUM** | 首版正文按初版仿真数据撰写，修复嵌套故障与 Quorum 漏事件后 `16` 组均值及耗尽次数小幅变动（如耗尽 `38 -> 110`、均耗尽 `43.12 -> 97.62`） | 全文第 0、5.1 节与 `references.md` 逐项同步对齐最新 `results.json` | 逐字核对 `results.json` 100% 一致 |
| **LOW** | 初稿正文部分数值与百分比被反引号包裹 | 按全局排版规范剥离纯数值反引号并保留实际代码标识符反引号，重跑 CJK-Latin 空格检查 | CJK-Latin 空格遗漏 `0` 处 |

---

## 运行与验证记录

运行环境：`Python 3.12.16`（`/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3`，含 `PyTorch 2.15.0 CPU`）、系统 `/usr/bin/python3`（`Python 3.9.6`，纯标准库）、`mypy 2.4.1`、`ruff 0.17.3`，平台 `macOS-27.0-arm64-arm-64bit`。

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| CPU 实验与 PyTorch 探针 | Python 3.12.16 + PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`；生成完整 `results.json` | [`evidence/runs/cli.txt`](evidence/runs/cli.txt)、[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json) |
| 单元测试（标准模式） | Python 3.12.16 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`7/7` 全 `OK` | [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) |
| 单元测试（`-O` 模式） | Python 3.12.16 (`-O`) | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`7/7` 全 `OK` | [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt) |
| 单元测试（纯标准库 py3.9） | Python 3.9.6 (`/usr/bin/python3`) | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`7/7` 全 `OK` | [`evidence/runs/unittest-py39.txt`](evidence/runs/unittest-py39.txt) |
| 严格静态类型检查 | `mypy` | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`；`4` 文件 `0` 问题 | [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt) |
| 规范／安全／复杂度／格式 | `ruff` | `ruff check`（含 `S`、`C90,PLR`）与 `ruff format --check` | 退出码 `0`；全部 `All checks passed!` | [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)、[`ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)、[`ruff-format.txt`](evidence/runs/ruff-format.txt) |

---

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（独立 `python-reviewer` `96bbd80c-f740-4030-a32e-3b1e96d3e281` 复审正式签核 **`PASS (APPROVED)`**）。
- **仍存在的限制与未执行验证**：
  1. 多策略 30 天对比基于纯标准库离散事件仿真，未在真实万卡 GPU 集群执行物理断网／坏卡故障注入与跨机 TorchFT Peer 恢复时延压测；
  2. `PyTorch 2.15.0` CPU 探针仅在单进程 CPU 下验证 `DefaultStager` + `dcp.async_save` 两阶段张量修改隔离性。
- **是否达到发布标准及依据**：达到发布标准。两轮审查、独立 `python-reviewer` `PASS (APPROVED)`、三环境单元测试、静态／安全／复杂度检查及全库 `verify_wiki.py`（含 `SHA256SUMS`）均已通过。
- **正文、资料、练习、答案与本节内部链接是否一致**：一致。

## 勘误与更新

- 暂无。
