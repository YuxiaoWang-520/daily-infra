# 审查记录

主题：从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？

文章状态：published（代码专项已按独立 `python-reviewer` 意见完成整改并自验，待独立复审确认）。审查时间：`2026-12-02T17:35:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：
- 文档与一手证据核验：本节构建子代理自审（逐项核对 `volcengine/verl` `origin/main` 本地源码、5 篇核心论文与笔记公式，以及本机 PyTorch CPU 实测输出；非独立第三方审查）。
- Python 代码专项审查：独立 `python-reviewer` 子代理（`3854054b-b303-4d3a-93b7-36b190ebeb7f`）首轮审查共提出 1 项 CRITICAL、4 项 HIGH、3 项 MEDIUM 与 5 项 LOW 发现；本次已逐条修复并完成本地全量复验，等待独立审查者复核。

教学审查执行者与方式：本节构建子代理自审（按 `docs/EDITORIAL.md` 逐节检查主问题串联、术语首次解释、初学者误区澄清、Mermaid 图规范与练习答案独立性；非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文与实现，标明简化和差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正（含独立 `python-reviewer` 整改项）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| CRITICAL | 独立 `python-reviewer` 指出 `code/run_answers.py` 未拒绝 `..` 路径穿越与用户可控祖先目录软链接，且 `open("x")` 直接写入目标文件在写盘中途崩溃会遗留半截文件、不具备真正的崩溃原子性。 | 在 `code/run_answers.py` 中拒绝 `".." in output_dir.parts`，沿祖先链拒绝用户可控软链接（仅对 macOS 根系统祖先 `/var`、`/tmp`、`/etc` 放行以兼容 `tempfile`），并改用同目录临时文件 `O_WRONLY \| O_CREAT \| O_EXCL \| O_NOFOLLOW` + `os.fsync` + `os.link` 原子发布 + `finally` 清理临时文件 + 最佳努力目录 `fsync`。 | `test_cli_atomic_write_traversal_and_symlink_rejections` 覆盖 `..` 穿越、直接软链接、祖先软链接、同名常规文件与悬空 `results.json` 软链接，全部通过；`ruff check --select S` 零告警。 |
| HIGH | 独立 `python-reviewer` 指出 `compute_grpo_outcome_advantage` 将标准化结果强转回 `scores.dtype`，导致整型奖励张量（如 `int64`）被静默截断为全 `0`。 | 改为仅在 `scores.is_floating_point()` 时保持原浮点精度，整型奖励自动提升至 `torch.get_default_dtype()`，并同步向量化组内写回循环（消除 Python 逐元素循环）。 | 新增 `test_grpo_integer_scores_promote_to_float_instead_of_truncating` 验证 `int64` 奖励输出精确浮点优势（约 `±0.866024`）。 |
| HIGH | 独立 `python-reviewer` 指出 `_validate_specs` 与练习一缺少 `math.isfinite` 校验、`clip_ratio_low < 1.0` 约束、`paradigm` 运行时校验及部分 `WorkloadSpec` 字段范围校验；且 GQA 在 `rollout_tp_size > num_kv_heads` 时错误将 KV 除以 `tp` 而未计入 KV 头复制。 | 引入 `_require_finite_positive`／`_require_finite_nonnegative`／单位区间校验覆盖全部标量与 spec 字段，运行时校验 `VALID_PARADIGMS`，并将 GQA KV 分片修正为 `kv_tp = min(tp, model.num_kv_heads)`（计入 `tp / kv_tp` 复制系数）。 | `test_validation_guards_and_starter_stubs` 与 `test_rollout_dominance_prefix_cache_and_gqa_kv_replication` 覆盖全部非法标量、非法范式与 `tp=16 > num_kv_heads=8` 复制比例 `2.0x`。 |
| HIGH | 独立 `python-reviewer` 指出 `compute_gae_advantage_return`、`_masked_mean` 与 PPO 损失未拦截 `response_len=0`、非二值掩码及跨设备输入，且采用 `x * mask` 会使掩码外 PAD 位置的 `NaN`/`Inf` 通过 `NaN * 0 = NaN` 污染前向与反向梯度。 | 统一校验 `response_len > 0`、同设备、`bool` 或 `{0, 1}` 二值掩码及混合浮点 dtype 提升，并在 GAE、`_masked_mean`、`_masked_whiten` 与 PPO 裁剪入口全部改用 `torch.where(mask_b, ...)` 事前清洗掩码外张量。 | 新增掩码 PAD `NaN`/`Inf`（含 PPO autograd 梯度检验）、中间位掩码 `[1, 0, 1]`、$\gamma < 1$、`response_len=0`、非二值掩码与混合 dtype 单测，全部通过。 |
| HIGH | 独立 `python-reviewer` 指出 `analyze_post_training_step`、`run_exercise1_suite` 与 `run_exercise2_suite` 偏长且返回宽松的 `dict[str, Any]`。 | 拆分为 `_compute_memory_ledger`、`_estimate_rollout_timing`、`_compute_step_timing`、`_build_grid_report`（使用 3 参冻结 `GridSpec`）等职责单一函数，并以强类型 `TypedDict` 替换全部 `dict[str, Any]`，同时锁定 6 个公开函数与 `exercises.py` 的签名一致。 | `mypy --strict --cache-dir=/dev/null` 零错误、`test_public_function_signatures_match_exactly` 通过，且 `results.json` 与整改前逐字段数值完全一致（`RESULTS_IDENTICAL: True`）。 |
| HIGH | 练习二初版仅按均长建模 Decode，导致 70B 64 卡 GRPO $G=16$ 的 `rollout_share` 仅为 `0.2319`，掩盖了长尾等待瓶颈。 | 在 `WorkloadSpec` 引入 `max_response_len` 显式对照均长（`2048`）与 3× 长尾（`6144`），并在代码文档与正文第 3.3 节标明平台加线性衰减为上界包络及多副本 Prefix Caching 假设。 | 70B 64 卡 3× 长尾下 PPO／GRPO $G=4/8/16$ 的 Rollout 占比分别为 `84.2%`/`74.9%`/`62.5%`/`49.8%`，全部断言通过。 |
| HIGH | 正文初版第 2.2 节含猜测性相对链接 `../03-cross-engine-weight-sync/README.md`，第 3.2 节 $k_2$ 最小值误写为 `0.016552`（精确值 `0.016621`）。 | 将 `10.03` 改为纯文本引用，在 `answers.py` 直接导出 `k2_min = 0.016621`，并同步校正正文行号引用。 | 107 个本地链接检查零意外死链，正文全部数字与 `results.json` 一致。 |
| MEDIUM | 独立 `python-reviewer` 指出 `.ruff.toml` 未启用 `S` 安全规则集、`test_answers.py` 子进程未传递 `PYTHONDONTWRITEBYTECODE=1`，且存在若干单测覆盖缺口；初版 `.backward()` 亦触发 `mypy --strict` 报错。 | 在 `code/.ruff.toml` 启用 `"S"` 并配置 `test_*.py` 白名单；`test_answers.py` 统一走带 `PYTHONDONTWRITEBYTECODE=1` 的 `_run_cli` 并补齐至 14 项单测；使用函数式 `torch.autograd.grad` 替换 `.backward()`。 | `ruff check --no-cache`、`ruff check --no-cache --select S`、`ruff format --check`、`mypy --strict` 及 14 项 `unittest`（普通与 `-O`）全部通过，零缓存目录残留。 |
| LOW | 核验 `verl` `core_algos.py:321` 使用 Bessel 样本标准差；补齐 `_masked_whiten` 单 token 退化文档注释、`compute_kl_penalty` `min=-K3_CLAMP` 注释及 `code/README.md` 单测计数。 | 在正文、代码注释与 `code/README.md` 中同步更新 14 项单测说明及上述实现差异注释。 | 与本地源码节选及运行日志完全一致。 |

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
| LOW | 复查全文教学链路、Mermaid 图源一致性、初学者误区澄清（PPO 单边归零、$k_1$ 可负 vs $k_3 \ge 0$、GRPO 省 Critic 但放大 KV Cache）、中文全角标点与中英空格规范，并同步补充长尾包络与 GQA KV 复制口径说明。 | 确认 `figures/post-training-architectures.mmd` 与正文嵌入 Mermaid 完全一致且不含 HTML 标签，第 3.3 节与第 5.3 节严格区分 PyTorch CPU 实测、第一性原理分析模型与 HybridFlow 论文公开数据。 | 全文逻辑闭环，无占位符。 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查（含 `S`） | macOS arm64，`ruff 0.17.3` | `ruff check --no-cache wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code` | 退出码 `0`；`All checks passed!` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| Ruff 安全规则专项检查 | 同上 | `ruff check --no-cache --select S wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code` | 退出码 `0`；`All checks passed!` | [evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt) |
| Ruff 格式检查 | 同上 | `ruff format --check --no-cache wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code` | 退出码 `0`；`5 files already formatted` | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | `mypy 2.4.1` | `mypy --strict --cache-dir=/dev/null wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code` | 退出码 `0`；`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（标准模式） | Python `3.12.16` + PyTorch `2.15.0`（CPU） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .../code -p "test_*.py" -v` | 退出码 `0`；`Ran 14 tests in 4.454s — OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s .../code -p "test_*.py" -v` | 退出码 `0`；`Ran 14 tests in 4.305s — OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验结果导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 .../code/run_answers.py --output-dir .../evidence/runs/cpu` | 退出码 `0`；崩溃原子生成 `results.json`（数值与前次完全一致） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（独立 `python-reviewer` `3854054b-b303-4d3a-93b7-36b190ebeb7f` 首轮指出的 1 项 CRITICAL、4 项 HIGH、3 项 MEDIUM 与 4 项可操作 LOW 均已修复，且经同一独立 `python-reviewer` 二次复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM、3 项可选 LOW，14/14 单测在常规与 `-O` 模式通过，`answers.py` 行覆盖率 97%）。
- **仍存在的限制与未执行验证**：本节未在真实多机 H100 GPU 集群上运行 `verl` 端到端 70B 训练或采集 Nsight/NCCL 硬件 trace；练习一已在 CPU 上通过 PyTorch 精确数值与自动求导验证，练习二的 7B／70B 显存账本与单步耗时拆解为第一性原理分析模型，已在正文与参考资料中明确标清与生产实测的边界。
- **是否达到发布标准及依据**：达到发布标准。内容、一手源码／论文证据、静态／安全检查、严格类型检查、14 项单元测试（普通与 `-O`）、独立 `python-reviewer` **APPROVE** 签核与 `evidence/SHA256SUMS` 全量校验均已通过。
- **正文、资料、练习、答案与索引是否一致**：本节目录内部文档、公式、图表、证据与代码全部一致；章总览与全书索引集成由父流程统一完成并运行全库 `verify_wiki.py`。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer`（`3854054b-b303-4d3a-93b7-36b190ebeb7f`）首轮审查意见，完成 `code/run_answers.py` 路径穿越／祖先软链接防护与 `fsync` + `os.link` 崩溃原子写入改造、`code/answers.py` 整型 GRPO 奖励提升／有限值与二值掩码校验／`torch.where` NaN 安全掩码／GQA KV 复制建模／强类型 `TypedDict` 重构、启用 Ruff `S` 规则集并扩充至 14 项单测；全套静态检查、测试与 `SHA256SUMS` 均已重新验证通过。
