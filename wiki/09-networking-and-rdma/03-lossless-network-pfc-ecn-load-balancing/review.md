# 审查记录

主题：RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？

文章状态：published。审查时间：`2026-12-02T17:08:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节构建代理自审（逐项核对 NCCL `v2.32.7-1` 本地源码、三篇 SIGCOMM 论文公式与本地 CPU 仿真输出），叠加独立 `python-reviewer` 子代理对 `code/` 实施的代码级审查（发现 0 CRITICAL、3 HIGH、6 MEDIUM、3 LOW，全部修复并复验）。

教学审查执行者与方式：本节构建代理自审（按 `docs/EDITORIAL.md` 逐节检查问题链、初学者误区澄清、图解与练习答案独立性；非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文与实现，标明简化和差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正（含自审与独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | **独立 `python-reviewer`**：`simulate_dcqcn_pfc` 在时间步末尾用步起点 `t_us` 而非步终点 `t_end_us = (step + 1) * dt_us` 调度 CNP 与 PFC `XOFF`/`XON`，存在 1 步 off-by-one 时序偏差，导致 `pfc_lag_us=0` 与 `pfc_lag_us=1`（及 `rtt_us=0` 与 `1`）产生相同生效时间。 | 改用 `t_end_us = (step + 1) * config.dt_us` 调度 CNP（`t_end_us + rtt_us`）与 PFC（`t_end_us + pfc_lag_us`）；将 `misconfigured_ecn_above_xoff` 与 `undersized_headroom_overflow` 的 `k_min_bytes`/`k_max_bytes` 调高至 `1_650_000`/`1_850_000` 使 $K_{\min}$ 严格高于 2 $\mu\text{s}$ 净空峰值 `1587.5 KB`；新增 `test_pfc_lag_and_rtt_off_by_one_sensitivity` 单测验证 `0 < 1 < 2` 严格递增峰值队列，并同步更新正文第 3.1/3.2/6 节全部实测数据。 | `test_pfc_lag_and_rtt_off_by_one_sensitivity` 通过；正文手算轨迹（$637.5+625.0=1262.5\,\text{KB}$、峰值 $1275.0\,\text{KB}$；路径 B 峰值 $1587.5\,\text{KB}$、单轮冻结 $48\,\mu\text{s}$）与新 `results.json` 逐字节一致。 |
| HIGH | **独立 `python-reviewer`**：`_validate_dcqcn_config` 未校验 `dt_us <= duration_us / 2.0`，当 `dt_us > duration_us` 时 `total_steps = 0` 会触发 `ZeroDivisionError`。 | 在 `_validate_dcqcn_topology` 中增加 `config.dt_us > config.duration_us / 2.0` 校验并抛出 `ValueError`，补充回归单测（`dt_us=20.0` 与 `dt_us=6.0` on `duration_us=10`）。 | `test_dcqcn_config_validation_including_oversized_dt` 通过，非法步长稳定抛出 `ValueError`。 |
| HIGH | **独立 `python-reviewer`**：`simulate_dcqcn_pfc`、`analyze_collective_load_balancing` 与 `_validate_dcqcn_config` 篇幅与嵌套深度偏高，且存在魔法常量 `1e-12`、`64`、`512`。 | 抽取私有 `_DcqcnState` 与 `_deliver_scheduled_events`、`_step_queue_and_victim`、`_step_ecn_marking`、`_step_pfc_thresholds`、`_step_dcqcn_timers`，将 `simulate_dcqcn_pfc` 压缩至 45 行以内、最大嵌套 $\le 2$；拆分 `_validate_dcqcn_*` 与 `_run_ecmp_trials` / `_run_packet_spraying_trials`；提升命名常量 `_TIME_EPS_US`、`_MIN_ETHERNET_FRAME_BYTES`、`_MAX_OOO_SAMPLE_PACKETS`。 | `ruff check --no-cache`、`mypy --strict --cache-dir=/dev/null` 与 14 项单元测试全部零错误通过。 |
| HIGH | **自审**：初版正文第 3.1 节手算路径 A 将首次 CNP 触发时间近似为 $t=3\,\mu\text{s}$ 发射、$t=13\,\mu\text{s}$ 抵达，与仿真器实际满 1 个期望标记包的时刻不一致，造成正文算术与 `peak_queue_bytes` 冲突。 | 用逐微秒追踪脚本精确对齐首个完整标记包触发、CNP 冷却及 PFC 生效时刻，重写第 3.1 节路径 A 与路径 B。 | 重写后手算数字与最新 `results.json`（含 `t_end_us` 修复后）逐字节一致。 |
| MEDIUM | **独立 `python-reviewer`**：① DCQCN Fast Recovery 条件 `max_stage < f_steps` 只执行了 $F-1$ 步而非严格 $F$ 步；② `compute_pfc_headroom` 对 `pfc_frame_bytes / link_bytes_per_ns * link_bytes_per_ns` 存在浮点向上取整超调风险；③ `analyze_collective_load_balancing` 在 `active_spine_flows == 0` 提前返回前未校验 `routing_mode`，且 `packet_spraying` 误沿用 ECMP 碰撞概率、`num_rails == 1` 分支不一致；④ `run_answers.py` 未拦截 `".."` 路径遍历，且 `open("x")` 写入中途崩溃会留下半截文件；⑤ `dict[str, Any]` 返回类型与 `int(round(...))` 冗余，且 `dropped_bytes` 四舍五入可能掩盖亚字节溢流；⑥ `test_answers.py` 缺少 `ecn_enabled=False`、`pfc_enabled=False`、`victim_demand_gbps=0` 等边界单测及 Python 3.9 兼容性。 | 逐项修复：① 改为 `max_stage <= f_steps`、`min_stage <= f_steps`、`hi_factor = min_stage - f_steps` 并新增 `test_dcqcn_rate_increase_exact_fr_ai_hi_stages`；② 改为 `math.ceil(non_pfc_ns * link_bytes_per_ns) + spec.pfc_frame_bytes` 并加 25G 无超调单测；③ 提前在 `_validate_fabric_args` 校验 `workload`/`routing_mode`，`packet_spraying` 置 `analytic_collision_prob = 0.0`，`num_rails == 1` 统一按 `local_flows = num_flows // num_rails` 归零跨轨流；④ `run_answers.py` 拒绝 `".."` 并改用同目录临时文件 + `fsync` + `os.link` 原子落盘与 `finally` 清理；⑤ 定义 `Exercise1SuiteReport`／`Exercise2SuiteReport` `TypedDict`，改用 `math.ceil(state.dropped_bytes)`、`state.dropped_bytes == 0.0` 及 `round(...)`；⑥ 改用索引循环兼容 Python 3.9+ 并扩展单测至 14 项覆盖全部功能开关与 CLI 防护。 | 全部 14 项单元测试（标准与 `-O` 模式）、`ruff`、`mypy --strict` 均一次通过。 |
| MEDIUM | **自审**：练习一初版 `well_tuned_ecn_below_xoff` 窗口偏短（2.5 ms）未达稳态，且 `over_aggressive_ecn_low_util` 未做控制变量对比。 | 调整仿真窗口为 6 ms 与 100G 恢复步长，使 `over_aggressive_ecn_low_util` 仅收紧 ECN 阈值与 CNP 间隔。 | 稳态利用率形成清晰分离：调优 **94.9%** vs 过激进 ECN **70.7%**（0 PFC），错配 ECN 引发 94 次 PFC 暂停且受害者流跌至 **25.5%**。 |
| LOW | **自审**：核对 NCCL `v2.32.7-1` 确认 `NCCL_IB_SPLIT_DATA_ON_QPS` 默认值为 `0`（`common.cc:23`），不同于早期版本默认 `1`。 | 在正文第 4.3 节、第 7 节面试问答与 `references.md` S7 显式标注版本差异。 | 与归档片段 `common.cc-split-qps-init.txt` 和 `common.h-qp-selection-and-hints.txt` 逐行一致。 |

## 第二轮：教学逻辑与表达

- [x] 从基础术语与直觉开始，前置知识完整或有有效链接。
- [x] 小例子、图解、公式和源码服务于同一个核心问题。
- [x] 图解至少一幅，标记、箭头与正文一致，保留必要图源。
- [x] 优化解释包含适用条件、收益来源、代价与失效条件。
- [x] 练习不依赖提前阅读答案，详解包含推导与常见错误。
- [x] 面试追问覆盖基础、实现、选择和排障，并有回答要点。
- [x] 本篇链接和归档路径可用，正文不存在占位符。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| LOW | 核对全文 Mermaid 语法、中文排版及数据口径隔离：图源 `figures/roce-pfc-ecn-loop.mmd` 与正文一致且全部含特殊字符的节点标签均加双引号、无 HTML 标签；练习二 CPU 仿真数值与 Meta SIGCOMM 2024 集群实测已显式区分口径。 | 修复 `t_end_us` 后同步核对正文第 3.1、3.2、6 节全部实测表格与数字，确保无旧值残留。 | 全文逻辑闭环，正文数字与 `evidence/runs/cpu/results.json` 100% 同步。 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查（无缓存） | macOS arm64，`/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff` | `ruff check --no-cache wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code` | 退出码 `0`；`All checks passed!` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查（无缓存） | 同上 | `ruff format --no-cache --check wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code` | 退出码 `0`；`5 files already formatted` | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查（无缓存） | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy` | `mypy --strict --cache-dir=/dev/null wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code` | 退出码 `0`；`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（标准模式） | Python 3.12.16（`ai-infra`，纯标准库） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .../code -p "test_*.py" -v` | 退出码 `0`；`Ran 14 tests in 0.388s — OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s .../code -p "test_*.py" -v` | 退出码 `0`；`Ran 14 tests in 0.368s — OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验结果导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 .../code/run_answers.py --output-dir .../evidence/runs/cpu` | 退出码 `0`；经同目录临时文件 + `fsync` + `os.link` 原子生成 `results.json` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：无（0 项；独立 `python-reviewer` 报告的 3 项 HIGH、6 项 MEDIUM、3 项 LOW 与自审发现均已闭环修复，且经独立 `python-reviewer` `f090fae8-2673-4081-a29e-1fde67bc3c05` 复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM）。
- **仍存在的限制与未执行验证**：本节未在真实 400G RoCEv2 交换机与多机 GPU 集群上采集 `nccl-tests`／硬件计数器实测（无远端实机测试权限），所有集群级数字明确区分了论文公开实测与本机 CPU 离散仿真；练习一采用单瓶颈对称流离散模型，练习二采用独立同分布 Balls-into-Bins 与均匀抖动模型。
- **是否达到发布标准及依据**：达到发布标准。NCCL `v2.32.7-1` 源码固定 commit 核验完成并归档，三篇核心 SIGCOMM 论文与 IEEE 802.1Qbb 规格完整核对，两道零依赖 Python 练习通过独立 `python-reviewer` 整改复验、`ruff`、`mypy --strict` 与 14 项单元测试（含 `-O`），`evidence/SHA256SUMS` 全量校验通过。
- **正文、资料、练习、答案与索引是否一致**：本节目录内部文件、公式、图表、参考资料与运行证据全部一致；顶层章节总览与全书索引同步由父流程统一集成核验。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer` 审查意见修复 `simulate_dcqcn_pfc` 事件调度 1 步 off-by-one（改用 `t_end_us`）、DCQCN Fast Recovery 精确 $F$ 步边界、`dt_us <= duration_us / 2.0` 校验、`compute_pfc_headroom` 浮点取整超调、`run_answers.py` 临时文件 + `os.link` 原子写入与 `".."` 校验、函数拆分与 `TypedDict` 类型标注；重跑全套检查（14/14 单测通过）并同步更新正文数据与 `evidence/SHA256SUMS`。
