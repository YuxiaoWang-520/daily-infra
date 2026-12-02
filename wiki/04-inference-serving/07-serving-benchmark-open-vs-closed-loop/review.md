# 审查记录

主题：在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？

文章状态：`published`。审查时间：`2026-12-02T16:38:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文、源码与论文证据由本节编写子代理自审（非独立第三方审查）；`code/` 目录下全部 Python 实现与测试另由独立的 `python-reviewer` 专职审查子代理逐文件审查，全部发现已修复并复验。

教学审查执行者与方式：本节编写子代理自审（非独立第三方审查），逐节核对术语首次定义、例题可复算性、图源一致性与中文排版规范。

## 第一轮：技术事实、证据与独立 Python 代码审查

- [x] 主问题对应常见在线推理上线容量规划场景，核心结论均有直接一手证据支撑。
- [x] 上游 vLLM 官方仓库已固定当日 `origin/main` commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（获取时间 `2026-12-02T15:23:12+08:00`），明确区分默认分支与历史稳定发行版。
- [x] 核验了 `vllm/benchmarks/serve.py`、`vllm/benchmarks/lib/endpoint_request_func.py`、`vllm/benchmarks/throughput.py` 与 `vllm/benchmarks/datasets/datasets.py` 的实际入口、参数默认值、信号量排队与指标统计路径，全部附固定 commit 永久链接与本地原文节选。
- [x] 核对 Schroeder et al. (NSDI '06)、DistServe (OSDI '24 / arXiv:2401.09670)、Little (1961) 与 Gil Tene 协调遗漏文献，明确指出 DistServe 论文 Goodput 定义与 vLLM `request_goodput` 实现的口径差异。
- [x] 手算例子（`10 req/s` 4 槽位服务 + `200 ms` 单次／周期停顿、每 4 条排空 `44.44 ms`、`500` token 内单次 `2000 ms` 卡顿得 `TPOT = 23.97 ms`）与代码运行结果逐位复算一致。
- [x] 两道代码练习均具备独立起始骨架、完整参考答案、29 项单元测试（常规与 `-O` 模式全通）、`ruff` 与 `mypy --strict` 零告警及可复现 CPU 证据输出。
- [x] 理论排队公式、CPU 离散事件仿真与真实 GPU 生产压测严格分层标注，未越界宣称 GPU 实测性能。
- [x] 上游许可证、源码节选、论文阅读笔记、运行日志与校验和均保存在本节 `evidence/` 目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查项）

| 严重程度 | 来源 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` | `evaluate_goodput` 未校验 `rec.itl_ms` 的长度（`output_tokens - 1`）与逐元素有限非负性，导致 `NaN`、负数或缺失 ITL 条目可能静默通过严格 ITL SLO 门禁 | 抽离 `_validate_trace_records`，强制校验 `len(rec.itl_ms) == rec.output_tokens - 1` 及每个元素满足有限且 `>= 0` | 新增 `test_evaluate_goodput_rejects_invalid_itl_entries`（覆盖 `NaN`、`inf`、负数、缺项、多项、空元组），29 tests 全通 |
| HIGH | 独立 `python-reviewer` | `summarize_simulation` 未在比较 `w_end <= w_start` 前检查 `window_start_s`／`window_end_s` 有限性，`inf`/`-inf`/`nan` 可能漏过区间校验 | 增加 `math.isfinite(w_start) and math.isfinite(w_end)` 显式校验并抛出 `ValueError` | 新增 `test_summarize_simulation_rejects_non_finite_window_bounds`，全通 |
| HIGH | 独立 `python-reviewer` | `simulate_continuous_batching_replica`、`evaluate_goodput`、`run_all_scenarios` 与 `format_summary` 过长且职责混合 | 拆分为 `_validate_cb_inputs`、`_run_cb_step`、`_extract_steady_window`、`_validate_trace_records` 以及按场景拆分的 `_run_*`／`_format_*` 辅助函数；公共练习签名与 `exercises.py` 保持一致 | `ruff check`、`ruff format --check`、`mypy --strict` 全通过 |
| MEDIUM | 独立 `python-reviewer` | 稳态窗时长 `win_end - win_start <= _EPS` 时被截断到 `1e-12`，会导致吞吐虚爆到 `1e12 req/s` | 在 `_extract_steady_window` 中显式抛出带上下文的 `ValueError` | 新增 `test_cb_zero_duration_steady_window_raises_value_error`，全通 |
| MEDIUM | 独立 `python-reviewer` | `advance_with_stalls` 在 `work_s == 0.0` 且落入相邻首尾相接停顿窗口时提前返回，未跨过紧邻的下一段停顿；且 `_execute_streaming_request` 每步重复校验 `stalls` | 抽离 `_advance_with_validated_stalls` 并移除 `remaining <= _EPS` 的过早返回，内部执行路径复用已校验停顿元组 | 新增 `test_advance_with_touching_stalls_zero_work` 通过，且全量单测耗时由 `0.85 s` 降至 `0.38 s` |
| MEDIUM | 独立 `python-reviewer` | 库代码 `_run_cb_step` 含 `assert` 窄化且 `_ActiveReqState.itl_ms` 为 `list[float] | None`，另存在冗余 `completed` 字典与 `id_to_index` | 改用 `field(default_factory=list)`、显式 `RuntimeError` 状态保护及扁平 `list[RequestTraceRecord]` | `-O` 模式 29 tests 与 `mypy --strict` 全通 |
| MEDIUM | 独立 `python-reviewer` | `run_answers.py` 使用无类型 `dict[str, Any]`、未设 `allow_nan=False`、未防护符号链接／已有文件作为 `--output-dir` 或 `results.json`、未先在内存中序列化 JSON、`max(r.itl_ms)` 缺空序列默认值 | 引入冻结 dataclass `ScenarioResults` 及其子类型直接格式化输出；`json.dumps(..., allow_nan=False)` 内存序列化后再写盘；增加 `_validate_output_dir` 与 `_write_non_symlink_text` 拒绝 symlink 与非目录路径；改为 `max(r.itl_ms, default=0.0)` | 新增 `test_run_answers_cli_smoke_and_symlink_rejection`，`mypy --strict` 全通 |
| LOW | 独立 `python-reviewer` | `build_periodic_stalls` 累加 `t += period_s` 存在浮点漂移风险；`plan_replica_capacity` 的 `math.ceil(ratio)` 在精确整除时存在 IEEE-754 `+1` 漂移风险；部分边界（自动 `duration_s`、Decode 预算饱和、CLI 冒烟）缺少单测 | 改用 `start_t + k * period_s`；引入 `_safe_ceil_replicas` 使用 `math.ceil(ratio - _EPS)`；补齐全部边界与 CLI 单元测试 | 新增 `test_evaluate_goodput_auto_duration`、`test_cb_decode_budget_saturation_defers_cleanly`、`test_safe_ceil_replicas_avoids_ieee754_plus_one_drift`，全部通过 |
| MEDIUM | 首轮自审 | 初版 `run_answers.py` 格式化 `None` 触发 `TypeError`；初版过载稳态窗起点漏计 warmup 排空；初稿对 Chunked Prefill 收到 `512` 的拐点估计高估至 `4 req/s` | 修复可选值格式化、改为按完成顺序切片并锚定 `finish(warmup[-1])`、修正正文对 `04.05` TTFT／ITL 权衡的表述 | `run_answers.py` 退出码 `0`，正文与实测一致 |
| LOW | 首轮自审 | 未归一化 Gamma 采样在有限样本下均值随机起伏影响对比测试 | 为 `OpenLoopWorkload` 增加可选 `normalize_duration`（对齐 `vllm/benchmarks/serve.py#L537-L550`）并补测经验 $C_a^2$ | 单元测试稳定通过 |

## 第二轮：教学逻辑与表达

- [x] 从在线上线翻车的真实场景切入，先用 4 咖啡师直观类比讲清闭环与开环，再逐步引入协调遗漏、四个延迟指标与排队论公式。
- [x] 前置小节（`02.03`、`04.04`、`04.05`、`06.05` 及 `04.06`）链接全部有效，且首次出现的术语（SLO、TTFT、ITL、TPOT、E2EL、Goodput、$C_a^2$、$C_s^2$）均就地定义。
- [x] 原创 Mermaid 图（`figures/open-vs-closed-loop.mmd`）与正文内嵌代码字节一致，无 HTML 标签占位符，箭头与数字和正文完全一致。
- [x] 第 4 节每段 vLLM 源码均先标明回答前文哪个问题，再解释参数陷阱与论文差异。
- [x] 两道练习题干自洽、不依赖折叠答案；详解给出推导、命令、预期结果、边界与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次（共 5 问）。
- [x] 全文链接可用，无模板占位符，正文中文标点扫描发现 `0` 处误用半角标点。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| LOW | 第 3.3 节练习二表格中，配置 `4.0 req/s` 对应实测局部原始吞吐 `4.41 req/s`，初学者可能疑惑为何吞吐高于配置到达率 | 在表格下方补充简明注释：稳态窗截取 `160` 条请求时泊松样本存在正常局部起伏，进入过载区后稳定收敛于饱和平台 | 消除读者直观困惑，表格与 `evidence/runs/cpu/summary.txt` 完全对应 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（常规） | Python 3.12.16，macOS 27.0 arm64 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`，29 tests OK | [unittest.txt](evidence/runs/cpu/unittest.txt) |
| 单元测试（`-O`） | Python 3.12.16，macOS 27.0 arm64 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`，29 tests OK | [unittest-O.txt](evidence/runs/cpu/unittest-O.txt) |
| 实验脚本全量运行 | Python 3.12.16，macOS 27.0 arm64 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` 与 `summary.txt` | [summary.txt](evidence/runs/cpu/summary.txt)、[results.json](evidence/runs/cpu/results.json) |
| Ruff 静态检查 | Ruff 0.17.3 | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache code` | 退出码 `0`，All checks passed! | [ruff-check.txt](evidence/runs/cpu/ruff-check.txt) |
| Ruff 格式检查 | Ruff 0.17.3 | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check code` | 退出码 `0`，5 files already formatted | [ruff-format.txt](evidence/runs/cpu/ruff-format.txt) |
| mypy 严格类型检查 | mypy 2.4.1 | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null code` | 退出码 `0`，Success: no issues found in 4 source files | [mypy-strict.txt](evidence/runs/cpu/mypy-strict.txt) |
| 校验和核验 | macOS `shasum -a 256` | `shasum -a 256 -c evidence/SHA256SUMS` | 退出码 `0`，全量文件 OK | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：无（`0`；独立 `python-reviewer` 报告的 3 项 HIGH、5 项 MEDIUM、2 项 LOW 均已修复并复验通过）。
- **仍存在的限制与未执行验证**：本节未在真实 GPU 集群上启动 vLLM 服务执行在线压测，未实测真实 KV 满载抢占／Swap、网络拥塞或客户端重试风暴；所有实验结果均明确标示为 CPU 标准库离散事件与连续批处理教学仿真。
- **是否达到发布标准及依据**：达到发布标准。上游 vLLM 固定 commit 源码、原始论文笔记、Mermaid 图源、两道原创练习、29 项常规与 `-O` 单元测试、`ruff` 检查／格式化、`mypy --strict` 严格类型检查、正文数值交叉复核与 `SHA256SUMS` 均已完整落盘并验证通过。
- **正文、资料、练习、答案与索引一致性**：本节目录内所有文件、链接与校验和一致；跨文件索引（`wiki/index.md`、`wiki/changelog.md`、`wiki/04-inference-serving/README.md`、`ROADMAP.md`）由主控集成阶段统一更新与核验。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer` 审查意见，修复 `evaluate_goodput` 的 `itl_ms` 校验与 `summarize_simulation` 的非有限时间窗校验，拆分核心仿真与汇总函数，完善零时长稳态窗／相邻停顿／`run_answers.py` 类型与符号链接防护，并将单元测试扩充至 29 项，补充 `mypy --strict` 验证。
