# 审查记录

主题：推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价

文章状态：`published`（已完成技术证据与教学逻辑两轮自审，并通过独立 `python-reviewer` 两轮代码审查正式 `PASS (APPROVED)`）。审查时间：`2026-12-31T11:25:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：主执行代理完成**第一轮技术证据自审**；独立 Python 审查 subagent `python-reviewer`（`84bac7e2-5a30-4d53-adb7-1dd9be94d227`）对 `code/` 执行**独立代码审查**（首轮报告 `0 CRITICAL / 3 HIGH / 1 MEDIUM / 1 LOW`，全部 5 项修复并补充回归单测后经同一独立 `python-reviewer` 复审正式签核 **`PASS (APPROVED)`**）。

教学审查执行者与方式：主执行代理完成**第二轮教学逻辑与表达自审**。

---

## 第一轮：技术事实与证据

- [x] 主问题对应在线交互、Deadline 批处理与离线吞吐多租户混部集群中的真实事故（长上下文 chunk 违约、KV 挤占与优先级极性倒挂、死线任务饿死），核心结论有直接的一手证据。
- [x] 涉及引擎均实际拉取／更新官方默认分支并固定完整 commit SHA：vLLM（`afd85c20444aa718cbe81e6161d54b2bce15e656`，参考最新 tag `v0.36.0rc0`）与 SGLang（`eea469271c3e677347dd8b82fba3346e8109f06b`），记录检索时间 `2026-12-31T11:05:00+08:00`。
- [x] 源码入口、状态与执行条件已逐行核对，固定 commit 永久链接与逐行编号节选及 `LICENSE.txt` 均归档于 `evidence/upstream/`。
- [x] 算法主题核对 Llumnix（OSDI '24, `arXiv:2406.03243`）、MuxServe（ICML '24, `arXiv:2404.02015`）、ConServe（`arXiv:2410.01228`）、HyGen（`arXiv:2501.14808`）与 JITServe（`arXiv:2504.20068`），明确区分 H100 论文实测与本节参数化 CPU 仿真。
- [x] 五项二次延迟算例（`50.979 ms` / `124.232 ms`）、闭式预算求解（`794` / `408`）、极性归一化、弹性硬地板配额与 4 种子集群混部仿真数据全部通过纯标准库复算并与 `evidence/runs/cpu/results.json` 一致。
- [x] 两道代码练习具备完整参考实现、边界校验、三环境单元测试（Python 3.12 标准模式／`-O` 模式及系统 Python 3.9，8/8 全通过）、`mypy --strict` 零错误零 `# type: ignore`、`ruff`（含 `S`、`C90`、`PLR`、`format`）零错误及独立 `python-reviewer` 签核 `PASS (APPROVED)`。
- [x] 严格区分纯标准库 CPU 离散事件仿真、ConServe H100 论文实测与未在真实多机 GPU 集群运行实时迁移压测的边界。
- [x] 参考资料、论文笔记、源码证据、Mermaid 图源和原始运行日志均已归档并写入 `evidence/SHA256SUMS`。

### 实际发现与修正（含独立 `python-reviewer` 全部 5 项修复）

| 严重程度 | 来源与观察到的问题 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **HIGH** | `[python-reviewer]` `_aggregate_metrics` 对视野终点 `horizon_sec` 尚未开始或停滞的 `online` 请求未要求 `first_token_sec is not None` 与 `finished_sec is not None`，令 `0.999 s` 抵达的未执行尾部请求仍误拿 TTFT／ITL／Goodput 满分 | 引入 `_effective_online_itl_ms` 计算尾停滞间隔，要求 `first_token_sec is not None` 才计入 TTFT/ITL 达标，且完成（`finished_sec is not None`）才计入 Goodput；新增 `test_unstarted_tail_and_infeasible_preemption_regression` | `0.999 s` 未执行尾部请求 `online_slo_rate = 0.0`、`total_goodput_score = 0.0`，8/8 单测通过 |
| **HIGH** | `[python-reviewer]` `_order_waiting` 将 `prompt + output - computed` 总令牌数传入 `CandidateRequest.remaining_tokens`，导致等待中的 `deadline` 请求估算完成时长超出 `6.0 s`、出价恒为 `0.0` 并排到离线任务后面 | 改为估算剩余解码步数加 prefill chunk 步数 `(rem_prefill + 511) // 512 + rem_decode` | 重跑 4 种子仿真，`elastic_slo_bidding` 下 `deadline_rate` 从 `97.09%` 升至 `98.74%` |
| **HIGH** | `[python-reviewer]` `_preempt_for_priority` 检查 `not plan.victim_ids` 而非 `not plan.feasible` 会在不可行时误杀受害者；`needed_blocks` 未扣除 `reserved_for_others` 盈余；同一步内 `_admit_waiting` 抢占已入步的受害者后未回滚 `acc.scheduled` 计算量 | 改用 `if not plan.feasible` 拦截不可行抢占；计算扣除 `reserved_for_others` 后的 `block_deficit` 并过滤掉低于自身地板的受害者；增加 `_rollback_scheduled_victims` 精确回滚已计入令牌 | 抢占计数与步长核算精确对齐，8/8 单测通过 |
| **HIGH** | `[自审]` 初版仿真中 `_maybe_migrate_elastic` 跨副本同步 `lo.free_at_ms` 冻结了目标副本在跑的在线解码且 `_step_replica` 原地插回 `rep.waiting` 导致列表迭代重复计入 1 条死线请求 | 仅在目标副本无在线运行时累加迁移停顿；改用 `preempted_waiting` 缓冲区避免迭代改表；在 `test_answers.py` 加入严格 `online_total`／`deadline_total` 守恒断言 | 所有 4 策略请求数 100% 守恒 |
| **MEDIUM** | `[python-reviewer]` `priority_static_quota` 下重算抢占复位 `generated_tokens = 0` 但保留 `first_token_sec`，第二次完成 prefill 时因 `first_token_sec is None` 为假而漏加第 1 个生成令牌 | `_advance_step_tokens` 在 `was_prefill` 完成时无条件推进 `generated_tokens += 1`，仅在 `first_token_sec is None` 时首记 TTFT | 逻辑对齐，全测通过 |
| **LOW** | `[python-reviewer]` `solve_slo_token_budget` 未上探 1-ULP 向下取整；`simulate_elastic_colocation` 缺配置与单调时间戳校验；`live_migration_downtime_ms` 未在迁移路径生效；`_summarize_policy` 未防空列表 | 补充向上 `+1` 探针、配置与到达时间单调校验、无在线副本迁移停顿记账及空列表守护，并补入回归测试 | `mypy --strict` 与 `ruff` 零警告通过 |

---

## 第二轮：教学逻辑与表达

- [x] 从 8 副本多租户混部集群遭遇的三起事故（静态 chunk 拖垮 ITL、KV 挤占与 SGLang 极性倒挂、死线饿死）出发，引出唯一主问题。
- [x] 从 ConServe 五项延迟多项式、三类抢占粒度对比、硬地板弹性 KV 配额与极性归一化、Goodput 边际出价逐层展开，每段源码先明确要回答的前文问题。
- [x] Mermaid 图（`figures/multi-tenant-elastic-slo-scheduling.mmd`）无 HTML 标签、与正文嵌入式代码块逐字节一致。
- [x] 诚实解释了“均值 KV 利用率从 55.33% 降至 36.94%”与“`elastic_slo_bidding` 在线 SLO 99.33% vs `priority_static_quota` 99.51%”的真实物理机制，不隐藏取舍。
- [x] 两道代码练习不依赖提前阅读答案，详解包含推导、常见陷阱与验证边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 正文无非代码纯数字反引号误裹，CJK 与 Latin／数字间空格经脚本校验 `0` 处遗漏，所有链接与命令可执行有效且无占位符。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **MEDIUM** | 初稿第 3.1 节手算未同步最新的 `results.json` 精度（如 `50.99 -> 50.979`、`409 -> 408`），且独立代码审查修复 Finding 1–2 后四策略指标更新 | 全文第 0、1、3.1、5.1、6.2、7 节逐项对齐最新 `evidence/runs/cpu/results.json` | 逐字核对 `results.json` 100% 一致 |
| **MEDIUM** | 练习一初稿验收命令使用了带连字符的包路径 `wiki.12-cluster-...`（Python `-m` 不可导入） | 改为 `unittest discover -s "$CODE_DIR" -p "test_*.py" -k "not simulation"` | 命令格式可执行验证无误 |
| **LOW** | 初稿正文部分数值与百分比被反引号包裹 | 剥离纯数字与单位反引号并保留实际代码标识符反引号，复检 CJK-Latin 空格 | CJK-Latin 空格遗漏 `0` 处 |

---

## 运行与验证记录

运行环境：`Python 3.12.16`（`/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3`）、系统 `/usr/bin/python3`（`Python 3.9.6`）、`mypy`、`ruff`，平台 `macOS arm64`。

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 多策略 CPU 仿真导出 | Python 3.12.16 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`；4 种子均值与明细写入 `results.json` | [`evidence/runs/cli.txt`](evidence/runs/cli.txt)、[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json) |
| 单元测试（标准模式） | Python 3.12.16 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`8/8` 全 `OK` | [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) |
| 单元测试（`-O` 模式） | Python 3.12.16 (`-O`) | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`8/8` 全 `OK` | [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt) |
| 单元测试（纯标准库 py3.9） | Python 3.9.6 (`/usr/bin/python3`) | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`；`8/8` 全 `OK` | [`evidence/runs/unittest-py39.txt`](evidence/runs/unittest-py39.txt) |
| 严格静态类型检查 | `mypy` | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`；`4` 文件 `0` 问题 | [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt) |
| 规范／安全／复杂度／格式 | `ruff` | `ruff check`（含 `S`、`C90,PLR`）与 `ruff format --check` | 退出码 `0`；全部 `All checks passed!` | [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)、[`ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)、[`ruff-format.txt`](evidence/runs/ruff-format.txt) |

---

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（独立 `python-reviewer` `84bac7e2-5a30-4d53-adb7-1dd9be94d227` 复审正式签核 **`PASS (APPROVED)`**）。
- **仍存在的限制与未执行验证**：
  1. 多策略对比基于纯标准库离散事件 CPU 仿真，未在多机 H100 集群执行实际 CUDA stream 异步拷贝竞争与跨机 RDMA KV 热迁移压测；
  2. vLLM（`afd85c20`）与 SGLang（`eea46927`）主干差异通过固定 commit 源码追踪与单元测试行为建模核实，未在本机拉起真实 GPU 实例运行端到端引擎对比。
- **是否达到发布标准及依据**：达到发布标准。两轮审查、独立 `python-reviewer` `PASS (APPROVED)`、三环境单元测试、静态／安全／复杂度检查及全库 `verify_wiki.py`（含 `SHA256SUMS`）均已通过。
- **正文、资料、练习、答案与本节内部链接是否一致**：一致。

## 勘误与更新

- 暂无。
