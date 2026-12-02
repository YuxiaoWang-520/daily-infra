# 审查记录

主题：为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？

文章状态：`published`。审查时间：`2026-12-02T16:04:00+08:00`（Asia/Shanghai）。

技术审查执行者与方式：本节编写 subagent 自审（未冒充独立审查人）；另有独立 `python-reviewer` 专用角色对本节 `code/` 全部 Python 代码执行独立审查。

教学审查执行者与方式：本节编写 subagent 自审（未冒充独立审查人）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见 W8A8／W4A4 大模型推理工程场景，核心结论均有直接的一手论文与源码证据。
- [x] 实际核验本地只读上游缓存 `.cache/upstream/vllm` 默认分支 `main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，记录完整 SHA 与获取时间，未修改上游缓存。
- [x] 追踪了 W8A8 INT8（`CompressedTensorsW8A8Int8` + `CutlassInt8ScaledMMLinearKernel`）、在线旋转包装器（`CompressedTensorsLinearTransformMethod` + `HadamardTransform`）与 CUDA Tensor Core FWHT 入口（`hadacore_transform`），提供固定 commit 永久链接与本地原文片段。
- [x] 核对 `LLM.int8()`、`SmoothQuant`、`QuaRot`、`SpinQuant` 四篇一手论文，明确标出 SmoothQuant 原论文 O1–O3 与当前 vLLM per-channel 权重的差异，以及 `HadamardTransform` 在 `TP > 1` 下的限制。
- [x] 所有手算示例（2×4 朴素 INT8、SmoothQuant $\alpha=0.5$、4 维 Hadamard 与随机符号反例）及 256 维合成实验数字均由 [run_answers.py](code/run_answers.py) 复算，与 [results.json](evidence/runs/cpu/results.json) 逐项一致。
- [x] 两道代码练习具备独立契约、starter stub、完整参考答案与 15 项边界测试，在普通模式与 `-O` 优化模式（均开启 `-W error`）下全部通过，Ruff 与 `mypy --strict` 均退出码 0。
- [x] 严格区分 CPU 合成模拟结果与论文报道的 GPU PPL／吞吐指标，未将 CPU 模拟结果外推为 GPU 延迟结论。
- [x] 论文笔记、8 个上游源码片段、Apache-2.0 LICENSE、Mermaid 图源、测试与静态检查日志、CPU 实验 JSON 与 `SHA256SUMS` 均已归档在本节目录。

### 实际发现与修正（内容自审）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | 初版 `compute_smoothquant_scales` 对行主序权重 `weight: (K, N)` 误用 `axis=0` 求最大值，导致得到 `(N,)` 而非 `(K,)`，在 `test_four_channel_smoothquant_alpha_half` 等 5 项测试中触发 `ValueError` 广播错误 | 将 `answers.py` 修正为沿输出维归约 `axis=1`（按输入通道取最大权重幅值），并保留对非方阵 `(4, 2)` 与 `(256, 128)` 的回归覆盖 | 普通与 `-O` 模式测试全部通过；4 通道 `scales == [8, 1, 1, 1]` 精确匹配手算 |
| MEDIUM（已修复） | 初版合成用例在 32 维设置 4 个 `50×` 离群通道，使离群通道独占 99.7% 的总 $L_2$ 能量，未旋转 INT4 清零正常通道几乎不改变输出，反例掩盖了真实高维模型中正常通道承载主要语义能量的机制 | 调整合成用例的能量配比（256 维中 2 个通道含 `15×` 前置离群 + `2×` $\gamma$ 放大，使正常通道与离群通道能量同量级），并在正文 2.2 节补充“$L_\infty$ 决定步长 vs $L_2$ 承载能量”的误区澄清 | 256 维用例上 SmoothQuant W8A8 降 MSE `9.36×`、Hadamard W8A8 降 `24.56×`、W4A4 降 `11.33×`，所有断言通过 |
| LOW（已修复） | 初次 `ruff check` 报告 44 处行宽超 88 字符与格式问题 | 运行 `ruff format` 并手工折行过长注释／异常文本，限定在 `code/` 内，未修改全局配置 | `ruff check --no-cache code` 与 `ruff format --check --no-cache code` 均退出 0 |
| LOW（核验确认） | 初读 `HadamardTransform.forward` 时需确认 `ops.hadacore_transform` 是否已在核内做 $1/\sqrt{d}$ 归一化 | 读取 `hadamard_transform_cuda.cu#L165-L168` 并用 Python 解码 `fp16_1p[4]` 与 `bf16_1p[4]` 比特位，证实分别等于 `0.707031 / 0.5 / 0.353516 / 0.25`（$1/\sqrt{2^1}$ 至 $1/\sqrt{2^4}$） | 正文与 `references.md` 准确解释了快路径内置缩放与稠密路径 `div_(math.sqrt(...))` 的区别 |

## 独立 Python 代码审查（`python-reviewer`）

审查范围：限定于本节 `code/` 目录下全部 Python 模块（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）。独立 `python-reviewer` 报告 **0 CRITICAL**、**4 HIGH** 及若干 **MEDIUM／LOW** 项，已全部在本节目录内修复并复验：

| 严重程度 | `python-reviewer` 发现 | 修改内容 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | `exercise_one_smoothquant`、`exercise_two_hadamard_rotation` 与 `evaluate_online_rotation_vs_smoothquant` 返回宽泛 `dict[str, object]`，且数组参数未参数化 `NDArray`，导致 `test_answers.py` 存在 `# type: ignore` | 引入 `FloatArray = NDArray[np.float64]`、`IntArray = NDArray[np.int32]`、`ExerciseOneResult`/`ExerciseTwoResult`（`TypedDict`）以及 `CrestStats`、`OnlineBitWidthComparison`、`OnlineRotationComparisonReport` 不可变 dataclass；移除全部 `# type: ignore` | `mypy --cache-dir=/dev/null --strict code` 退出 0（`Success: no issues found in 4 source files`） |
| HIGH（已修复） | `error_metrics` 未校验输入类型与形状，且当 `y_ref` 全零而 `y_hat` 非零时错误返回 `rel_l2 = 0.0` | 改为先用 `_validate_float_array` 校验两输入并强制 `ref_arr.shape == hat_arr.shape`；仅当 `diff_norm == 0.0` 时返回 `0.0`，`ref_norm == 0.0` 且 `diff_norm > 0.0` 返回 `float("inf")` | 新增 `test_error_metrics_and_input_validation` 覆盖正常、全零一致、全零非零、形状不匹配与复数拒绝 |
| HIGH（已修复） | `SmoothQuantSweepReport` / `SmoothQuantAlphaResult` 在 W4A4 场景仍沿用 `w8a8_mse` / `naive_w8a8_mse` 等位宽硬编码字段名 | 重命名为位宽无关的 `naive_mse`、`naive_rel_l2`、`quant_mse`、`quant_rel_l2` 并新增 `bits: int` 字段；保持 `exercise_one_smoothquant` 返回键不变 | `run_answers.py` 导出新 schema 并经 `test_cli_export_schema_no_overwrite_and_symlink_rejection` 解析验证；全部数值与前版逐位一致 |
| HIGH（已修复） | `evaluate_hadamard_rotation`、`evaluate_smoothquant_sweep`、`evaluate_online_rotation_vs_smoothquant`、`_hand_worked_demo`、`_synthetic_experiments` 与 `_make_channel_outlier_case` 过长或参数过多 | 引入 `SmoothQuantConfig`、`RotationConfig`、`OutlierCaseConfig` 不可变配置 dataclass，拆分 `_evaluate_smoothquant_alpha`、`_check_rmsnorm_commutation`、`_compare_rotated_bitwidths`、`_compare_online_bitwidth`、`_hand_worked_smoothquant`、`_hand_worked_hadamard`、`_run_scenario_a`、`_run_scenario_b` | AST 复核全部重构函数行数均 $\le 50$ 且参数数 $\le 5$ |
| MEDIUM／LOW（已修复） | 零行 `np.where` 除法在 `-W error` 下会触发 `RuntimeWarning`；`np.number` 放行复数；`0.0/0.0` MSE 比率返回 `inf`；次正规数下溢；`fwht` 未保证 C 连续；`run_answers.py` 未拒绝符号链接且先开文件后序列化；缺部分形状／空列表校验与文档说明 | 统一改用带掩码的 `np.divide(..., out=..., where=...)`；拒绝复数 dtype；`_mse_ratio` 在 `0.0/0.0` 时返回 `1.0`；`quantize_symmetric_int` 按 `raw_scale > 0.0` 防下溢；`fwht` 使用 `arr.copy(order="C")`；`run_answers.py` 拒绝符号链接、先内存 `json.dumps` 再 `open("x")` 并捕获 `FileExistsError`；补充完整边界测试及 `bits in [2, 8]`／`x_unit` 基准说明 | `python3 -W error` 与 `python3 -O -W error` 下 15 项测试全部通过；新增覆盖次正规数、零行波峰因子、非连续 `fwht`、符号链接拒绝与 `results.json` 解析 |

## 第二轮：教学逻辑与表达

- [x] 从 70B 模型 W8A8 精度崩塌与 `LLM.int8()` 速度退化的真实矛盾切入，自然承接 `08.01` 与 `02.04`。
- [x] 先建立“波峰因子”与“为什么激活不能逐通道量化”的直觉，再手算 2×4 小例子走完朴素 W8A8 → SmoothQuant → Hadamard 旋转，最后才进入源码与工程选型。
- [x] 主动澄清了三个初学者最易混淆的痛点：① 逐通道激活破坏内维 $k$ 归约；② 确定性 Hadamard 会把 `[1,1,1,1]` 聚成 `[2,0,0,0]` 故需前置随机符号；③ RMSNorm 交换律必须先吸收 $\gamma$。
- [x] Mermaid 图（[outlier-mitigation.mmd](figures/outlier-mitigation.mmd)）与正文三条路径、数值与限制一一对应。
- [x] 两道练习题目独立于折叠答案，详解包含轴方向、原地覆盖、符号顺序等真实排错点。
- [x] 面试官追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 中文全角标点与中英文空格规范一致，无占位符。

### 实际发现与修正（教学自审）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 实验一表格中 $\alpha=0.00$ 的 `act_max` 从 `29.01` 降到 `5.91` 而 MSE 反略升（`0.94×`），初学者可能误以为峰值变小就应降误差 | 在实验一表格下方新增注释，解释整体常量缩放不改变通道间波峰因子（仍为 `12.15`），明确波峰因子与相对动态范围才是决定因素 | 复读正文第 5.2 节，逻辑自洽无歧义 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查 | macOS arm64，ai-infra env `ruff` | `<ruff> check --no-cache code` | 退出码 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | 同上 | `<ruff> format --check --no-cache code` | 退出码 `0`（`5 files already formatted`） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格类型检查 | `mypy 2.4.1`（ai-infra env） | `<mypy> --cache-dir=/dev/null --strict code` | 退出码 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通，`-W error`） | Python `3.12.16`，NumPy `2.5.4` | `PYTHONDONTWRITEBYTECODE=1 <python> -W error -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 15 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O -W error`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 <python> -O -W error -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 15 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`（生成完整 JSON，拒绝覆盖与符号链接） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | macOS `shasum -a 256` / Python 核验 | 生成并校验 `evidence/SHA256SUMS` 全部归档条目 | 退出码 `0`（全部条目 SHA-256 一致） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：无（0 个；独立 `python-reviewer` 报告的 4 项 HIGH 与全部选定 MEDIUM／LOW 均已修复并通过复验）。
- **仍存在的限制与未执行验证**：本机为 Apple Silicon CPU 环境，未执行 CUDA GPU 上的 `cutlass_scaled_mm`／`hadacore_transform` 内核延迟微基准，也未在真实 7B–70B LLM 权重上运行 WikiText-2 困惑度与多卡 TP 集成测试；正文与参考资料已明确标清该边界。
- **是否达到发布标准及依据**：达到单节发布标准。核心论断、固定 commit 源码、四篇原始论文、手算推导、CPU 可复现实验、15 项双模式 `-W error` 单元测试、`mypy --strict`、两轮内容自审与独立 `python-reviewer` 代码审查闭环完整。
- **正文、资料、练习、答案与索引是否一致**：本节目录内部文件、链接与 `SHA256SUMS` 均已核验一致（全库索引 `wiki/index.md`、`wiki/changelog.md`、`wiki/08-quantization/README.md` 与 `ROADMAP.md` 由主控流程统一更新）。

## 勘误与更新

暂无。
