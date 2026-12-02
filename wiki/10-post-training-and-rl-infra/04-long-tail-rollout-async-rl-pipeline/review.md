# 审查记录

主题：为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？（第 `10.04` 节）。

文章状态：`published`。审查时间：`2026-12-02T17:38:00+08:00`。

技术审查执行者与方式：本节写作 Agent 自审 + 独立 `python-reviewer` 子代理（首轮代码审查完成，已全部修复其 3 HIGH／4 MEDIUM／4 LOW 发现，**待 `python-reviewer` 复审确认**）。

教学审查执行者与方式：本节写作 Agent 自审（逐节对照 `docs/EDITORIAL.md` 与 `templates/article.md` 检查叙事链条、术语铺垫、图解一致性与误区澄清；非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际核验官方源码，记录完整 commit（`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`）与检索时间，并区分 `origin/main`（`0.10.0.dev`）与稳定发行版。
- [x] 源码入口、状态和执行条件核对过，正文与 `references.md` 均使用固定 commit 永久链接。
- [x] 算法主题核对原始论文（AReaL `arXiv:2505.24298`、IMPALA `arXiv:1802.01561`、Kimi k1.5 `arXiv:2501.12599`）与 `verl` 实现，并在正文 4.2 节明确标出论文与实现的差异。
- [x] 公式、单位、示例与图中数据全部复算并通过单元测试验证，互相一致（64 题标准例子总 token `812,000`、均值 `1,585.9375`、气泡 `90.088%` 经 `test_canonical_64_prompt_exact_arithmetic` 精确断言）。
- [x] 两道代码练习具备完整答案、边界校验与验收条件，基础答案已在本地 CPU 完整运行并通过 15 项单元测试（含 `-O` 模式）。
- [x] 性能估算（3.1 节理论模型）、CPU 教学仿真（第 6 节及 `evidence/runs/cpu/results.json`）与公开论文集群结果（AReaL `2.57×–2.77×`）分别标注并说明外推边界。
- [x] 参考资料、15 份 `verl` 源码片段与 Apache-2.0 许可证、论文笔记、CPU 实验输出、工具日志及 `evidence/SHA256SUMS` 均已归档在本节目录。

### 实际发现与修正（含自审与独立 `python-reviewer` 首轮发现）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | （自审）初版 `simulate_async_bounded_staleness(..., strategy="wait")` 在 `max_staleness=1` 时于训练期间按旧 `v0` 持续补题导致 `stale_max=2 > 1`。 | 引入 `_allowed_pool_size()` 限制准入规模。 | 进一步经 `python-reviewer` 审出高预取多版本并存漏洞（见下条）。 |
| HIGH | （独立 `python-reviewer`）`strategy="wait"` 仅检查在途单组版本滞后，在 `s=4, pf=4.0` 或 6 组混合快慢场景下，较新版本短样本可抢占批次名额，导致剩余旧版本组数超过未来容量上限而突破 `max_staleness`；同时 `trainer_version - rollout_version` 恒为 `0`。 | 在 `_AsyncPipelineSimulator._satisfies_wait_pigeonhole()` 中对每个活跃／就绪版本 `u` 强制校验累计鸽巢不等式 `remaining_after <= max(0, u + max_staleness - trainer_version) * batch_prompts`，并移除死差项。 | 新增 `test_async_wait_minimal_6_group_pigeonhole_reproducer` 与 `test_async_wait_high_prefetch_s4_pf4_strict_bound` 全部通过，`staleness_max <= max_staleness` 且 `dropped_groups == 0`。 |
| HIGH | （独立 `python-reviewer`）排队入池时即提前打标 `start_version`，在槽位受限场景下产生伪陈旧度与伪混合策略，且 `_TrajectoryState.started` 未被实际消费。 | 将 `_GroupState.start_version` 与 `max_version` 改为 `int \| None = None`，仅在实际进入解码槽位并推进 token 时记录版本，移除未用 `started` 字段。 | 新增 `test_slot_constrained_no_false_mixed_policy_or_phantom_staleness` 覆盖无中断（`mixed=0.0`）与真中断（`mixed>0`）两种情况；同步更新正文表 1 `async_wait_s1` 混合策略占比为 `20.5%`。 |
| HIGH | （独立 `python-reviewer`）`simulate_async_bounded_staleness`（C901=36）、`simulate_partial_rollout`（C901=17）、`evaluate_staleness_estimators`（11 参数、C901=15）与 `_finalize_result`（12 参数）过于冗长。 | 拆分为 `_AsyncPipelineSimulator`、`_PartialRolloutSimulator`、`_SimAccumulator`、冻结配置 `StalenessEvalConfig`（`exercises.py` 与 `answers.py` 签名 100% 对齐）及独立辅助函数。 | `ruff check --no-cache --select S,C901 code` 零错误通过（全文件 McCabe 复杂度 $\le 10$）。 |
| MEDIUM | （独立 `python-reviewer`）浮点参数未校验 `math.isfinite()`，允许 `NaN`／`inf` 绕过区间比较；`simulate_sequence_vs_token_is` 的样本 $\chi^2 = \overline{w^2} - 1$ 在有限样本下可能为负；`run_answers.py` 需加固 `..` 遍历／父级符号链接检查与 `O_CREAT\|O_EXCL\|O_NOFOLLOW` + `fsync` + `os.link` 原子独占发布；`run_exercise*_suite` 使用了 `dict[str, Any]`，且缺少 IcePop 等测试断言。 | 添加 `_require_finite()` 全覆盖校验；改用中心化非负样本 $\chi^2 = \frac{1}{N}\sum(w_i - 1)^2$（同步更新正文表 2B 与 `4.67` 说明）；重构 `run_answers.py` 为 `_publish_exclusive_atomic`；引入 `TypedDict` 消除全部 `Any`；补齐全部边界、IcePop 与 CLI 安全单测（子进程显式传 `PYTHONDONTWRITEBYTECODE=1`）。 | 15 项单元测试在常规与 `-O` 模式均通过，`mypy --strict` 零错误，`ruff --select S,C901` 零错误。 |
| LOW | （独立 `python-reviewer`）同步与完成同 tick 时应先排空完成事件（`next_train < next_rollout`）；明确标注 `unclipped_is_ess` 与 `decoupled_tis_ess` 口径差异；KL 饱和时显式抛 `ValueError`；`staleness_histogram` 改为只读 `MappingProxyType`。 | 逐项落实上述 4 项改进，并在 `answers.py` 用显式 `TypedDict` 序列化器兼容 `MappingProxyType`。 | 全部通过 `mypy --strict`、单元测试与 `run_answers.py` JSON 导出验证。 |

## 第二轮：教学逻辑与表达

- [x] 从 4 槽位极小例子与真实 64 题 CoT 场景切入，逐步引入拖尾气泡、陈旧度、三策略视角与 ESS／$\chi^2$，前置链接指向 `04.04` 与 `10.01–10.03`。
- [x] 4 槽位直觉例子、64 题手算表、Mermaid 三模式时序图、三策略解耦公式与 `verl` 四段源码全部紧扣“长尾气泡 ↔ 异步陈旧度 ↔ IS 修正”同一条问题链。
- [x] 图解 [figures/sync-vs-async-rl-timeline.mmd](figures/sync-vs-async-rl-timeline.mmd) 已嵌入正文且所有节点标签使用双引号并避免 HTML 标签，术语与正文完全一致。
- [x] 在 2.2 节主动澄清“为什么 Continuous Batching 救不了同步 RL”和“为什么小 batch 解码延迟不会缩小 128 倍（HBM 权重读取地板）”两个高频误区；5.1 节总表明确列出五种方案的收益、代价、适用条件与失效信号。
- [x] 两道练习的题干不依赖参考答案即可独立实现，答案折叠在 `<details>` 中并附完整推导、运行命令、实测数据表与边界说明（包括练习二 LogNormal 中位数塌缩反直觉现象与中心化非负 $\chi^2$ 的解释）。
- [x] 面试官追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 全文遵循中文全角标点与中英文空格规范，无占位符，无缓存目录残留。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 审读初稿时发现，若不解释练习二表 2B 中 `L=4,000` 的超上界比例（`8.2%`）为何低于 `L=1,000`（`12.1%`），读者容易误以为统计有误。 | 在练习二详解补充对数正态分布中位数 $e^{-0.5 L\sigma^2}$ 随 $L$ 指数塌缩、少数极端右尾拉爆 $\chi^2$ 的原理解释，并随中心化 $\chi^2$ 修正同步更新为 `4.671`／`4.67`。 | 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 完全一致。 |
| LOW | 重构后 `evaluate_staleness_estimators` 改为接收 `StalenessEvalConfig`，且 `async_wait_s1` 的混合策略占比由 `20.6%` 修正为 `20.5%`。 | 同步更新 `README.md` 练习二接口说明、表 1、表 2B 与 `code/README.md` 验证命令清单。 | 正文、代码接口与 JSON 实测逐项对齐。 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 代码规范＋安全＋复杂度检查 | `ruff 0.17.3` | `ruff check --no-cache code` 及 `ruff check --no-cache --select S,C901 code` | `0`（均 `All checks passed!`） | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| 代码格式检查 | `ruff 0.17.3` | `ruff format --no-cache --check code` | `0`（`5 files already formatted`） | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格类型检查 | `mypy 2.4.1` | `mypy --strict --cache-dir=/dev/null code` | `0`（`Success: no issues found in 4 source files`） | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（常规） | `Python 3.12.16`（macOS arm64） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v` | `0`（`Ran 15 tests in 4.633s`, `OK`） | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | `Python 3.12.16`（macOS arm64） | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v` | `0`（`Ran 15 tests in 4.591s`, `OK`） | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验导出 | `Python 3.12.16`（纯标准库） | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | `0`（原子独占写入 `results.json`） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 文件校验和核验 | `shasum` / `verify_wiki.py` 规则 | `shasum -a 256 -c evidence/SHA256SUMS`（在节目录执行） | `0`（35／35 文件校验通过，零缓存目录） | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（独立 `python-reviewer` `ef74f07d-2a64-46d4-a633-1bfe21a9ff5f` 首轮提出的 3 项 HIGH、4 项 MEDIUM 与 4 项 LOW 均已修复，且经同一独立 `python-reviewer` 二次复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM、1 项可选 LOW，15/15 单测与 4,808 项对抗性 Fuzz 断言全部通过）。
- **仍存在的限制与未执行验证**：本节未在多机 GPU 集群上运行端到端 `verl` `separate_async`／`colocate_async` 真实模型训练，正文与练习详解已明确区分理论估算、CPU 仿真与论文实测口径。
- **正文、资料、练习、答案与索引是否一致**：本节内部文件（`README.md`、`references.md`、`review.md`、`figures/`、`code/`、`evidence/`）完全自洽；全书总索引由上层协调者在复审确认后统一接入并运行全库 `verify_wiki.py`。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer` 首轮审查意见，修复 `simulate_async_bounded_staleness(..., strategy="wait")` 累计鸽巢上界与延迟打标 `start_version`，重构核心模拟器与 `StalenessEvalConfig`（全文件 C901 $\le 10$），改用中心化非负样本 $\chi^2$，加固 `run_answers.py` 原子独占发布与路径校验，扩充至 15 项单元测试并刷新正文表格与 `SHA256SUMS`。
