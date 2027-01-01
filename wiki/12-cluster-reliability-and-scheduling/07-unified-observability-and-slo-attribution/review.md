# 审查记录

主题：训练-推理统一可观测平台与全链路 SLO 归因（`12.07`）。

文章状态：published。审查时间：`2027-01-01T11:25:00+08:00`。

技术审查执行者与方式：主执行体逐项核对一手论文与固定 commit 源码（自审）；Python 代码独立审查由 `python-reviewer` 子智能体（conversation `05ce5840`）执行并复验。

教学审查执行者与方式：主执行体按 `docs/EDITORIAL.md` 逐段复核（自审）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文与实现，标明简化和差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | `python-reviewer` 指出 `answers.py` 中 `if inj.first_reporter_gpu` 将 GPU 0 视为 falsy 导致丢失 `first_watchdog_gpu` | 改为 `if inj.first_reporter_gpu is not None` 并新增 `seed=9` 回归测试 | 8 项单元测试（Python 3.12 / `-O` / 3.9）全部通过 |
| HIGH | `python-reviewer` 指出 `simulate_observability_policy` 仅在 `cand is None` 时清理 `consecutive` 且未清理 `map_scores`，导致间隔毛刺可跨间隙累计突破连续性门控 | 新增 `_update_continuity` 在目标切换或空窗时清理其余目标历史计数与累计分，并添加间隔毛刺回归测试 | `test_gpu0_watchdog_and_separated_jitters` 通过，间隔毛刺误报保持 `0` |
| MEDIUM | `python-reviewer` 指出 `_compute_tick_slo` 硬编码 `"ckpt-1"`、`_build_injections` 硬编码 `["ToR0", "ToR1"]` 且 `noise_false_alarms` 漏计毛刺窗下的旁观误杀 | 改为按作用域通用判定、`sorted({_node_tor(...)})` 动态采样 ToR，并在无真实故障活跃窗内计入误杀 | 更新 `results.json` 与正文表 5.2 中 `naive_first_reporter` 毛刺误报为 `1.0` |
| LOW | `python-reviewer` 指出 `exercises.py` 存在未用别名 `MitigationAction`，且部分接口缺少 `NaN`/空输入校验 | 移除冗余别名，补全 `math.isfinite`、`min_msg_bytes > 0` 与空 `ticks`/`rows` 校验 | `mypy --strict` 零错误、`ruff` 全部通过 |
| MEDIUM | 自审发现正文第 2.1 节引用 `NCCL_INSPECTOR_PROM_DUMP=1` 的 `30 s` 最小限制时指向 `SOURCE_METADATA.json` 而非原文片段 | 归档 `evidence/upstream/nccl/README.md-L81-L141.txt` 并在正文直接链接 | 已修正并准备全库链接核验 |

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
| MEDIUM | 复核第 3.2 节数值示例与表 5.2 时，需核对 `segment_shares` 四舍五入（`62.63% + 2.42% = 65.05%`）与 `results.json` 精度完全吻合，且无任何未实测数据冒充 GPU 实测 | 明确标明表 5.2 全部数据来源于纯 CPU 合成遥测仿真（`results.json`），论文指标来自对应原论文集群测量 | 已复核一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（Python 3.12） | macOS, Python 3.12 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .../code -p "test_*.py" -v` | `0`，8/8 `OK` | [`unittest.txt`](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | macOS, Python 3.12 `-O` | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s .../code -p "test_*.py" -v` | `0`，8/8 `OK` | [`unittest-optimized.txt`](evidence/runs/unittest-optimized.txt) |
| 单元测试（Python 3.9） | macOS, `/usr/bin/python3` | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s .../code -p "test_*.py" -v` | `0`，8/8 `OK` | [`unittest-py39.txt`](evidence/runs/unittest-py39.txt) |
| CPU 4 种子仿真导出 | macOS, Python 3.12 | `PYTHONDONTWRITEBYTECODE=1 python3 .../run_answers.py --output-dir .../evidence/runs/cpu` | `0`，生成 `results.json` | [`cli.txt`](evidence/runs/cli.txt)、[`results.json`](evidence/runs/cpu/results.json) |
| 静态类型检查 | `mypy --strict` | `mypy --strict --cache-dir=/dev/null .../code` | `0`，4 个文件无报错 | [`mypy.txt`](evidence/runs/mypy.txt) |
| Ruff 规范、安全与复杂度检查 | `ruff` | `ruff check`（含 `S`、`C90`、`PLR` 及 `format --check`） | `0`，全部通过 | [`ruff.txt`](evidence/runs/ruff.txt)、[`ruff-complexity.txt`](evidence/runs/ruff-complexity.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：无。
- 仍存在的限制与未执行验证：本节 CPU 仿真使用合成多故障遥测流验证逻辑；真实 NCCL Inspector/RAS 与 vLLM/SGLang 异步 OTel 需在 Linux + 多机 GPU + RDMA 环境下进一步标定阈值。
- 是否达到发布标准及依据：是。两轮审查、独立 `python-reviewer` 审查与 8 项多版本单元测试及 `mypy`/`ruff` 全部通过。
- 正文、资料、练习、答案与索引是否一致：一致，归档至 `wiki/12-cluster-reliability-and-scheduling/07-unified-observability-and-slo-attribution/` 后将运行 `python3 scripts/verify_wiki.py` 做全库结构、链接与 `SHA256SUMS` 校验。

## 勘误与更新

暂无。
