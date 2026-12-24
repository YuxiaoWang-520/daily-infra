# 审查记录

主题：推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？

文章状态：`published`。审查时间：`2026-12-24T11:08:00+08:00` 至 `2026-12-24T11:15:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文、论文公式与双引擎源码核对由主执行者自审（非独立第三方审查）；`code/` 目录全部 4 份 Python 文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成两轮独立代码审查，首轮指出 1 CRITICAL、4 HIGH、5 MEDIUM、5 LOW 并给出 `REQUEST_CHANGES`，全部关键问题修复复验后二轮给出 **`APPROVE`**（0 CRITICAL、0 HIGH、0 阻断项）。

教学审查执行者与方式：主执行者对照 `docs/EDITORIAL.md` 与 `templates/article.md` 执行教学逻辑与排版规范自审。

## 第一轮：技术事实与证据

- [x] 主问题对应短序列 W4A16 撞墙与长序列 FP8／NVFP4 KV 扩并发后如何协调草稿宽度与精度解耦的真实场景。
- [x] 已实际更新并固定 `vllm-project/vllm` `main` @ `ff04f44c17e4ed075e3f199ff3e4a56d57076d5b` 与 `sgl-project/sglang` `main` @ `0c28cf699375a2fad2714b986c0e1fb9b3fa435b`，完整保留源码摘录、`LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 源码入口、行数锚点、生效边界与兼容限制均逐行验证（包括 vLLM `enable_adaptive_verification` 限 `dspark`、`draft_early_exit` 与动态 batch 表互斥、SGLang `AdaptiveController` 限 `topk=1`）。
- [x] 已对照 MagicDec（`arXiv:2408.11049v1`）、QSpec（`arXiv:2410.11305v2`）与 Speculative Decoding Meets Quantization（`arXiv:2505.22179v1`）原文及公式，指出论文与生产实现的差异边界。
- [x] 公式、单位、70B TP = 8 字节账本、S = 512 / 32,768 Roofline 数值、NVFP4 压缩比与 10 万次 Monte-Carlo 结果全部对照 `results.json` 复算一致。
- [x] 两道代码练习均含完整接口模板、参考实现、10 项单元测试与 CLI 导出脚本；常规与 `-O` 优化模式均以退出码 `0` 通过。
- [x] 理论 Roofline 解析估算、CPU 离散数值仿真与未在本机执行的真实 GPU 内核实测已明确区分。
- [x] 参考资料、源码摘录、论文笔记、Mermaid 图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| CRITICAL | 独立 `python-reviewer` #1：`answers.py` `_quantize_e2m1_code` 使用 `bisect_right` 后用 `(idx - 1) % 2 == 1` 判断平局，导致全部 7 个 E2M1 中点向奇数档位舍入（与 RTNE 偶数舍入及注释相反），且 `elif` 分支为死代码 | 改为 `if idx > 0 and mag == _E2M1_MIDPOINTS[idx - 1] and idx % 2 == 1: idx -= 1` 并删除死分支，在 `test_answers.py` 新增 7 个中点与负半字节打包单测 | `test_nvfp4_e2m1_rtne_midpoints_and_nibble_packing` 与二轮审查通过 |
| HIGH | 自审+单测：`run_answers.py` `_check_no_symlink_ancestors` 在 macOS `/var -> /private/var` 系统符号链接上误判 `TemporaryDirectory()`；且初版未覆盖嵌套符号链接父目录 | 先收敛为跳过 Darwin 系统根目录 `/var`/`/tmp`/`/etc`，再按独立审查意见进一步移除 `.exists()` 防悬空链接绕过，并改用 `O_RDONLY \| O_DIRECTORY \| O_NOFOLLOW` + `dir_fd` 原子打开 | `test_cli_runner_writes_valid_json_and_rejects_symlinks`（含嵌套、悬空与文件链接）通过 |
| HIGH | 独立 `python-reviewer` #2：`run_answers.py` 未导入 `Optional` 且 `main` 使用 Python 3.10+ `Sequence[str] \| None` 语法，Python 3.9 `typing.get_type_hints()` 报错 | 导入 `Optional` 并改为 `Optional[Sequence[str]]`，在单测中对全部模块执行 `typing.get_type_hints()` 校验 | `test_validation_guards_and_python39_type_hints` 通过 |
| HIGH | 独立 `python-reviewer` #3：`optimize_vllm_adaptive_draft_budget` 在 `non_draft_total >= len(verify_cost_table)` 时 `max_budget` 归零后仍索引 `verify_cost_table[non_draft_total]` 触发 `IndexError` | 显式校验 `if non_draft_total >= len(verify_cost_table): raise ValueError(...)` 并补充边界测试 | `test_vllm_adaptive_budget_shifts_and_bounds` 通过 |
| HIGH | 独立 `python-reviewer` #5：`test_answers.py` 缺少 `ceiling_coeff`、全零/次正规输入、`NaN`/`inf`/`bool` 与不可行预算等覆盖 | 扩充至 10 项完整单元测试（同时使 `test_sglang_adaptive_ema` 覆盖回退、峰值与 `ceiling_coeff` 限幅） | 10/10 单测在常规与 `-O` 模式均通过 |
| MEDIUM | 独立 `python-reviewer` #6-#10：`ema_alpha`/`confidences` 未拦 `bool`、极小 `amax` 下溢除零、`_point_to_dict` 用 `assert` 与函数过长／超行宽 | 统一用 `_validate_finite_float` 校验并守卫 `global_scale == 0.0`、拆出 `_compute_draft_ms` / `_quantize_nvfp4_row` / `_collect_survival_slots` 等短函数、移除 `assert` 并规范行宽 | 独立 `python-reviewer` 二轮复审给出 **`APPROVE`** |

## 第二轮：教学逻辑与表达

- [x] 从 `04.10` / `08.06` / `08.07` 出发，用 W4A16 压垮 48 节点树、长序列扩并发后草稿 KV 反向挤占以及草稿 `lm_head` 局部量化三大痛点引出唯一主问题。
- [x] 先通过 70B TP = 8 的可手算数字拆出 $M^*_{\text{W4A16}} = 56.25$ 脊点左移，再引入双项 Roofline 与四类 KV 字节表。
- [x] 含两幅原创 Mermaid 图（[dual-boundary-roofline-regime.mmd](figures/dual-boundary-roofline-regime.mmd) 与 [quant-spec-coscheduling-pipeline.mmd](figures/quant-spec-coscheduling-pipeline.mmd)），标记与正文完全一致。
- [x] 清晰标注两代引擎主干在 `num_speculative_tokens_per_batch_size`、`AdaptiveVerificationManager`、`AdaptiveController`（`topk=1`）与 `draft_lm_head_quantization` 上的边界。
- [x] 两道代码练习均自包含、提供 `exercises.py` 脚手架与折叠详解答案，常见错误可帮助定位真实问题。
- [x] 面试追问覆盖基础、实现、方案选择与排障 4 个层次共 6 问。
- [x] 文末已同步更新为 `answers.py` 最终函数精确行号，并与正文中所有数字、路径和引用核对一致。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 初版正文 `README.md`、`references.md` 与 `paper-notes.md` 中部分纯数字与比例（如 `15,698.5 tok/s`、`38%–140%`）使用了反引号或 en-dash | 统一改为纯文本数字与连字符，仅代码标识符、命令与路径保留反引号 | 复核正则扫描 `0` 处正文纯数字反引号误用 |
| MEDIUM | 重构 `answers.py` 后函数行号平移，需同步更新正文 `§6` 锚点 | 通过 `grep -n "^def "` 逐个核对并更新 `#L122-L152` 等全部 7 处精确行号 | 全部行号锚点经脚本校验与源码定义完全吻合 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.9.6（仅标准库） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | exit `0`，`Ran 10 tests in 0.350s OK`（`python-reviewer` 复跑 `0.351s`） | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | exit `0`，`Ran 10 tests OK`（`python-reviewer` 复跑 `0.357s`） | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | exit `0`，输出严格 JSON（`allow_nan=False`） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 全库交付校验 | 同上 | `python3 scripts/verify_wiki.py --run-tests` | 归档后运行核验并确认通过 | 归档后见终端输出 |
| 文件完整性校验 | macOS `shasum -a 256` | `shasum -a 256 -c evidence/SHA256SUMS` | 归档后生成并整库验证 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（独立 `python-reviewer` 二轮复审给出 `APPROVE`，两轮技术与教学自审无阻断项）。
- 仍存在的限制与未执行验证：本机无 NVIDIA GPU 及 `ruff`／`mypy`／`bandit`；所有本机数值实验为纯 Python 标准库 CPU 模型与仿真验证，GPU 内核微基准数字引自已验证的三篇一手论文并已标明平台与前提。
- 是否达到发布标准及依据：是。已固定 `vllm@ff04f44c` 与 `sglang@0c28cf69` 源码、三篇一手 arXiv 论文读解、两幅原创图源、10 项通过的 CPU 单元测试（含 `-O` 模式与 Python 3.9 `get_type_hints` 校验）、独立 `python-reviewer` `APPROVE` 与完整实验输出记录。
- 正文、资料、练习、答案与索引是否一致：一致。

## 勘误与更新

暂无。
