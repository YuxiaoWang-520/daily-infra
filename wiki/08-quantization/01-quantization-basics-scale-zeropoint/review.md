# 审查记录

主题：量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？

文章状态：published。审查时间：`2026-12-02T16:15:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节撰写执行者自审（self-review；未冒充独立审查者），外加独立 `python-reviewer` 子代理对本节 `code/` 目录执行专项 Python 代码审查。

教学审查执行者与方式：本节撰写执行者自审（self-review；未冒充独立审查者）。

## 第一轮：技术事实与证据

- [x] 主问题对应大模型 Decode 带宽受限与整型计算工程场景，核心结论均有论文、源码或本机 CPU 实测支撑。
- [x] 实际从 `.cache/upstream/pytorch` 只读核验 `origin/main` 固定 commit `66485cb7817fe710036e9d4be40ec567e62c3acb`（获取时间 `2026-12-02T15:23:12+08:00`），并与本机 PyTorch `2.15.0` 逐行比对差异。
- [x] 追踪 `observer.py`、`fake_quantize.py`、`FakeQuantPerTensorAffine.cpp`、`FakeQuantPerChannelAffine.cpp`、`QuantizedOpKernels.cpp` 与 `AffineQuantizerBase.cpp` 完整路径，全部使用固定 commit 永久链接。
- [x] 直接读取 Jacob et al. (2018) `arXiv:1712.05877v1` 与 Nagel et al. (2021) `arXiv:2106.08295v1` 原始 LaTeX 源码核验章节与公式编号，明确标出论文、PyTorch 实现与现代 LLM 工程差异。
- [x] 4 元素手算例、100 元素 U 型截断曲线、$2 \times 8$ 粒度对照、有效位宽表、$\Delta^2 / 12$ 边界与纯整型矩阵乘交叉项全部经 CPU 脚本复算并与正文数值逐项一致。
- [x] 两道代码练习有独立骨架、完整参考答案与 18 项回归测试，普通模式与 `-O` 模式均退出 `0`，与 PyTorch 原生 `fake_quantize` 算子达到逐比特相等（最大绝对误差 `0.0`）。
- [x] 理论位宽／显存估算与本机 CPU 数值验证严格区分，未外推未测量的 GPU 延迟、吞吐或端到端 LLM 困惑度结论。
- [x] 9 份原样源码片段、上游 `LICENSE`、论文笔记、源码笔记、图源、测试日志、类型检查日志、JSON 报告与 `SHA256SUMS` 已完整归档于本节目录。

### 实际发现与修正（自审）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | 初步网络搜索二手摘要把 Jacob (2018) 公式错误标注为 “Section 3 Recipe of INT8 Inference”，且暗示 $\Delta^2 / 12$ 是 Nagel (2021) 论文公式 | 直接读取 arXiv `1712.05877v1` 与 `2106.08295v1` 原始 LaTeX 源码逐条核验：Jacob 映射与矩阵乘展开在 §2.1–§2.3 Eq. (1)–(10)；Nagel 仅给出 $[-\frac{1}{2}s, \frac{1}{2}s]$ 界而未将 $\Delta^2 / 12$ 编为公式，改以基础概率积分推导并显式标明假设与失效条件 | 正文、`references.md` 与 `evidence/paper-notes.md` 全部章节及公式号与原始 LaTeX 100% 一致 |
| MEDIUM（已修复） | 初版练习二测试断言 `percentile (99.5%)` 在 4 个极端离群值（`7.2–9.5`，约 $35\sigma$）上必然优于 `minmax`，实跑发现 `percentile 99.5%` 过截断导致总 MSE `0.063090 > 0.060796` 失败 | 将这一真实数值现象保留为对照实验：同时测试中等离群（`3.5–4.2`，`mse_grid < percentile < minmax`，降 `3.10×`）与极端离群（`7.2–9.5`，证明盲选 `percentile 99.5%` 会过截断，而 `mse_grid` 仍最优），并在正文 §5.2 重点剖析 | 18/18 测试通过；`results.json` 完整记录两组实验 |
| MEDIUM（已修复） | 初版 `answers.py` 中 `mse_grid` 末尾使用 `assert best is not None`，在 `python -O` 下会被静默移除 | 改为显式 `if best is None: raise RuntimeError(...)` | `python3 -O -m unittest` 18 项全部通过 |
| LOW（已修复） | 初次 `ruff check` 报 28 处 `E501` 超 88 字符行宽及 1 处 `UP017`（`timezone.utc`） | 使用 `ruff format` 统一格式化，手动折行长注释／字符串并改用 `datetime.UTC` | `ruff format --check` 与 `ruff check` 均退出 `0`（0 错误），保存至 `evidence/runs/ruff.txt` |

## 独立 Python 代码审查（`python-reviewer`）

范围：独立 `python-reviewer` 子代理审查本节 `code/` 目录（`exercises.py`、`answers.py`、`test_answers.py`、`run_answers.py`、`.ruff.toml`），确认标准 PyTorch `include_zero=True` 逐比特一致性、误差分解与纯整型矩阵乘代数正确，同时报告 **0 CRITICAL、4 HIGH、6 MEDIUM、1 LOW**。全部发现及修复复验如下：

| 严重程度 | 独立审查发现 | 修复措施 | 复验结果 |
| --- | --- | --- | --- |
| HIGH #1（已修复） | `include_zero=False` 时仍把 `zero_point` 截断进 `[quant_min, quant_max]`，导致 `[1, 2, 3, 4]` 的 `zp` 被错压为 `0` 而非 `-5`，且先转 `int64` 再 clamp 存在极大数回绕风险 | 为 `QuantParams` 增加 `include_zero: bool = True`；`include_zero=True` 先在 `float64` clamp 再转 `int64`；`include_zero=False` 保留未截断 `zp`（受安全整数界 `±(2^53-1)` 保护），当 `include_zero=False` 或 `|zp| > 2^24` 时在量化与反量化中使用 `float64` 中间精度；同步修正正文 §2.3 与 `results.json` | `[1, 2, 3, 4]` 在 `include_zero=False` 下映射为 `[0, 5, 10, 15]`、`zp=-5`、MSE `0.0` 且实数 `0.0` 饱和至 `1.0`；`[10..11]` 与常数 `[2.5]*4` 均精确通过测试 |
| HIGH #2（已修复） | `mypy --strict code` 报 16 处类型错误（`run_answers.py` 使用 `dict[str, object]` 索引；`test_answers.py` 误把 `answers.QuantParams` 传入 `exercises.*`） | `run_answers.py` 全部改用强类型 frozen `@dataclass` 报表并通过 `asdict()` 序列化；`StubContractTests` 改为直接构造 `exercises.QuantParams` | `mypy --strict --cache-dir=/dev/null code` 退出 `0`（`Success: no issues found in 4 source files`），归档于 [mypy.txt](evidence/runs/mypy.txt) |
| HIGH #3（已修复） | 未显式拒绝复数／布尔张量及 float32 次正规（subnormal）`scale`（会导致 `1.0 / scale` 溢出为 `inf`） | 在 `_validate_non_empty_finite` 拒绝 `is_complex()` 与 `torch.bool`；新增 `_validate_int_tensor` 仅允许标准整型集合；在 `_validate_eps` 要求 `eps >= float32.tiny`；在 `_check_positive_normal_scale` 检查 `torch.isfinite(1.0 / scale).all()` | 新增复数、布尔、次正规 scale 与非法 `eps` 单元测试全部通过 |
| HIGH #4（已修复） | `run_all_experiments`（358 行）、`main` 与 `answers.py` 多处分支函数过长且 `_quantize_unclipped` 存在重复代码 | 抽取共享 `_quantize_unclipped`，按粒度与校准方法拆分 `_compute_per_*`、`_broadcast_per_*`、`_calibrate_*`、`_validate_matmul_inputs`；将 `run_all_experiments` 拆为 9 个独立实验辅助函数与 `_print_summary` | 所有核心函数保持短小单一职责；`ruff`、`mypy --strict` 与 18 项测试全部通过 |
| MEDIUM / LOW（已修复） | `integer_domain_matmul` 需补齐张量类型／非空／设备一致与负轴归一化（`axis=-2`）；`_qparams_from_minmax` 需防 float32 跨度溢出且 `evaluate_clipping_range` 需检查 cast 后有限性；`run_answers.py` per-tensor 对照应独立使用 `MinMaxObserver`、拒绝非目录路径、内存序列化后 `open("x")` 独占写出、CLI 改用 ASCII `x`；补齐非对称 percentile、非连续／3D／`axis=0` `per_group`、非对称 `per_channel` matmul 等测试与随机种子 | 全部逐项落盘修复；`_qparams_from_minmax` 对未溢出常规 float32 跨度保持与 PyTorch 逐位一致并在跨度溢出（如 `[-3e38, 3e38]`）时回退 `float64`；说明：`run_answers.py` 在本机 Python `3.12.16` 下沿用 `datetime.UTC`（`timezone.utc` 的 Python 3.11+ 标准别名），以满足 `code/.ruff.toml` 中 `UP017` 检查 | 独立 `MinMaxObserver` per-tensor 与 `PerChannelMinMaxObserver` per-channel 均保持 `0.0` 最大误差；CLI 独占写出与 `FileExistsError`／非目录路径拒绝均由单元测试验证通过 |

## 第二轮：教学逻辑与表达

- [x] 从 7B 权重 FP16／INT8／INT4 体积直观切入，先用 4 个具体数字手算非对称与对称网格，再抽象统一公式，未用术语表跳过推导。
- [x] 4 元素算例、100 元素 U 型曲线、$2 \times 8$ 粒度对照、Mermaid 流程图与 PyTorch 源码均围绕同一主问题推进。
- [x] 图解 `figures/quantization-pipeline.mmd` 与正文嵌入 Mermaid 一致，含括号／方括号标签均已加双引号转义。
- [x] 工程选型表覆盖收益来源、代价、失效条件与排障方法，特别是解释清楚了为何激活不能直接做 per-input-channel 量化（自然衔接 `08.02`）。
- [x] 两道练习题目与答案通过 `<details>` 分离，详解包含关键推导、常见错误、运行命令与未覆盖硬件边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 全文遵循中文全角标点与 CJK／Latin 空格规范，无占位符，全部本地路径与链接已核对。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 初版 8 元素离群手算例中 1 个离群值占 `1/8 = 12.5%`，导致任何适度截断的总 MSE 都高于 Min-Max，无法直观展示“牺牲极少数离群值拯救大多数密集值”的 U 型权衡 | 替换为 100 元素口算例（50 个 `+0.30`、49 个 `-0.30`、1 个 `+1.40`），使 Min-Max（`0.0099`）$\to$ 适度截断 `[-0.70, 0.70]`（`0.0049`）$\to$ 过度截断 `[-0.35, 0.35]`（`0.011025`）的 U 型曲线 10 秒内可手算复核 | `test_hand_worked_100_element_u_curve` 精确通过，并与正文数值逐位一致 |
| LOW（已检查） | 核对全文是否存在初学者易混淆点（全正张量包零、`127.5` vs `127.0` 分母、`std::nearbyint` 偶舍入、`group_size` 有效位宽） | 四个陷阱均已在 §2、§3、§4 以具体数值与真实源码逐一澄清，并写入练习验收条件 | 自检无遗漏 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（普通模式） | Python `3.12.16`，PyTorch `2.15.0` CPU（macOS arm64） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`；18 项全部 `OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`；18 项全部 `OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 代码格式与静态检查 | Ruff `0.17.3` | `ruff format --check --no-cache code`；`ruff check --no-cache code` | 均退出码 `0`；5 个文件已格式化、0 告警 | [ruff.txt](evidence/runs/ruff.txt) |
| 严格静态类型检查 | mypy `2.4.1` | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`；4 个源文件 0 错误 | [mypy.txt](evidence/runs/mypy.txt) |
| 正文算例与练习 CPU 复现 | Python `3.12.16`，PyTorch `2.15.0` CPU | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`；PyTorch 原生逐比特一致（diff `0.0`），纯整型矩阵乘 diff `1.91e-6` | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 目录校验和 | Python `hashlib.sha256` | 生成并核验本节目录除 `SHA256SUMS` 外全部文件的 SHA-256 | 退出码 `0`；0 失配 | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0（两轮自审及独立 `python-reviewer` 报告的 4 项 HIGH、6 项 MEDIUM、1 项 LOW 均已修复并复验）。
- **仍存在的限制与未执行验证**：正文技术与教学审查为作者自审（代码已由独立 `python-reviewer` 审查）；未在 GPU 上测量 INT8 Tensor Core 或 W4A16 融合内核延迟与吞吐；未在完整 LLM 权重上运行端到端困惑度评估（相关内容规划于 `08.02`–`08.06`）。
- **是否达到发布标准及依据**：达到。一手论文、固定 commit 源码、CPU 逐比特对齐测试、Ruff、`mypy --strict`、独立 Python 代码审查闭环、两轮内容自审及 SHA-256 校验全部通过。
- **正文、资料、练习、答案与索引一致性**：本节目录内部文件、链接、数值与校验和完全一致；全局索引（`wiki/08-quantization/README.md`、`wiki/index.md`、`wiki/changelog.md`、`ROADMAP.md`）由主集成步骤统一更新。

## 勘误与更新

暂无。
