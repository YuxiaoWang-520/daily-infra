# 审查记录

主题：FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？

文章状态：published。审查时间：`2026-12-02T16:08:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节构建代理自审（非独立第三方审查）。

教学审查执行者与方式：本节构建代理自审（非独立第三方审查）。

Python 代码审查执行者与方式：独立 `python-reviewer` 专用审查代理对本节 `code/` 全部 5 个文件进行独立代码审查（0 CRITICAL、3 HIGH、5 MEDIUM、4 LOW），随后由本节构建代理逐项修复并在普通模式、`-O` 模式、`ruff` 与 `mypy --strict` 下全量复验。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景（W8A8-FP8 训练与推理），核心结论均有论文、固定源码或本机实测直接支撑。
- [x] 实际核验 NVIDIA TransformerEngine（`3326e96e83035d66662b6e613cefa70e7087819f`）与 vLLM（`16463f0f386fe6260fb6c0c037f28f687c8a122b`）官方 `origin/main` 源码，记录完整 SHA、检索时间与 Apache-2.0 许可证，不将 `main` 混作历史稳定版。
- [x] 源码入口、状态、条件分支与固定 commit 永久链接逐项核对（特别核实 TE `pytorch/fp8.py` 已废弃而活跃逻辑在 `pytorch/quantization.py`，以及 TE 与 vLLM 互为倒数的 `scale` 语义）。
- [x] 核对 Micikevicius 等（2022，`arXiv:2209.05433`）与 DeepSeek-V3（2024／2025，`arXiv:2412.19437`）核心章节、表格与图表，并在 [paper-notes.md](evidence/paper-notes.md) 中标明论文与实现的差异。
- [x] 公式、具体数值（`0.05`、`1.5`、`400.0`、E4M3 正规动态比 `28,672×`、6 步缩放误差表与 `K=4096` 累加对照）全部由代码实算生成并与 [results.json](evidence/runs/cpu/results.json) 逐项一致。
- [x] 两道代码练习有独立接口、完整参考答案与 12 项覆盖充分的单元测试，普通模式、`-O` 模式、`ruff` 与 `mypy --strict` 均退出 0。
- [x] 理论访存分析、CPU 数值实测与论文 Hopper GPU 报告严格区分，未编造未测量的 GPU 吞吐数字。
- [x] 上游片段、许可证、论文笔记、源码笔记、Mermaid 图源、运行日志与 `SHA256SUMS` 均完整归档于本节目录。

### 实际发现与修正（含独立 `python-reviewer` 发现）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | **独立 `python-reviewer`**：`round_dequant_scale_pow2_ceil` 原使用 `torch.exp2(torch.ceil(torch.log2(clamped)))`，在 `nextafter(2^k, +inf)` 处因 float32 `log2` 舍入误差可能向下落回 `2^k < scale`，违背“向上取 2 的幂次防截断”契约，且未校验非有限 `scale` 与布尔 `eps` | 改用基于 `torch.frexp`／`torch.ldexp` 的精确二进制指数提取（`pow2_exp = torch.where(mant > 0.5, exp, exp - 1)`），补充非有限 `scale` 与 `eps` 校验 | 新增 `nextafter(2^k, +inf)` 与 `nextafter(2^k, 0)` 多档指数单测（`k ∈ {-10,-1,0,1,10}`）全部精确通过 |
| HIGH（已修复） | **独立 `python-reviewer`**：`simulate_accumulation_promotion` 未校验 `m_rows`／`n_cols`／`k_dim`／`promote_interval` 为正非布尔整数，也未要求 `promote_interval` 为 WGMMA 步长 `32` 的倍数，传入如 `promote_interval=16` 时内层切片 `k0 + 32` 会越过块边界 | 补充非布尔正整数校验与 `promote_interval % 32 == 0`、`k_dim % promote_interval == 0` 约束，并在内层切片显式防御性夹紧 `k_end = min(k0 + _WGMMA_K, k_block_end)` | 新增拒绝 `0`、负数、布尔、非 32 倍数（`16`／`48`／`100`）与不可整除 `k_dim` 的单测，全部通过 |
| HIGH（已修复） | **独立 `python-reviewer`**：`simulate_fp8_scaling_sequence` 单个函数过长、分支嵌套偏高，承担输入校验、资源初始化、三类策略步进与指标拼装等多重职责 | 拆分为 `_validate_scaling_inputs`、`_init_scaling_resources`、`_step_delayed`、`_step_dynamic_per_token`、`_step_blockwise` 与 `_build_step_metric` 私有辅助函数，保持公开 API 不变 | 主函数精简至 45 行（函数体 32 行），逻辑扁平清晰，全部测试通过 |
| HIGH（已修复） | **自审**：初版练习二直接以 `scaled.abs() > 448.0` 统计截断，在线动态与块级策略因 FP32 `amax / (amax / 448.0)` 向下舍入产生 `+1 ULP`（`448.00003`）导致误报 `clip_count = 2` | 在 `_quantize_e4m3_with_scale` 引入 `_CLIP_REL_TOL = 1e-5` 剔除 1-ULP 浮点除法噪声，并在正文中补充该工程细节与 vLLM 显式 `clamp` 的因果关联 | `dynamic_per_token` 与 `blockwise` 在全部 6 步均准确报告 `clip_count = 0`，12 项测试通过 |
| MEDIUM（已修复） | **独立 `python-reviewer`**：`mypy --strict` 报 4 处错误（`answers.py` `struct.unpack` 返回 `Any` 未收窄，`test_answers.py` 有 2 处冗余 `# type: ignore[arg-type]`）；`blockwise_fp8_gemm_cpu`、`quantize_weight_*`、`DelayedScalingState` 与 `build_synthetic_spike_workload` 缺少部分边界与 `eps`／`margin` 上界校验；`run_answers.py` 中 `_verify_all_256_summary` 含 `v != v` 自比较且未在计算前快速失败／拒绝符号链接 | 补全全部公开函数边界校验（含 `margin <= 60` 与 `amax_history` 元素有限非负校验）、修复 `mypy --strict` 4 处类型注解、改用 `math.isnan`／`math.copysign`／符号位核对、CLI 计算前快速拒绝已有文件（无 `--overwrite`）与 symlink，并将 `max_dequant_scale` 保留为未截断原始 float | `mypy --strict code` 报告 `Success: no issues found in 4 source files`；单测覆盖全量新校验与快速失败验证，均退出 0 |
| MEDIUM（已修复） | **自审**：首次提取上游源码片段时，文件头 `# Source:` 意外包含本机绝对目录路径；初版练习二合成负载离群值仅 `15×` 未触及 E4M3 次正规崩溃线 | 将全部 17 个上游源码片段头替换为公开 GitHub 远端 URL + 完整 SHA + 仓库相对路径；升级工作负载至跨块动态比 `> 6e4`（尖峰 `> 6e5`）且两块输出能量均衡，并在正文 §2.3 专辟“误区二”定量说明阈值 | 检索确认无本机用户目录路径残留；实测块级将 6 步总下溢从 `1,033` 降至 `6`（`172×` 降幅），平均相对 L2 误差最低（`0.02966`） |
| LOW（已修复） | **独立 `python-reviewer` + 自审**：`encode_fp8_byte` 存在 `ax < 448` 后不可达的 `is_e4m3_overflow` 死分支；`DelayedScalingState.update` 可用 `(obs_amax, *self.amax_history[:-1])` 解包；`exercises.py` 需补全 `max_dequant_scale` 与 step-0 校准契约说明；补充 `delayed` 在 `margin > 0`／`most_recent`／`power_of_2_scale=True` 下的端到端测试；清理超 88 字符长行 | 移除死分支、改用元组解包、补全 `exercises.py` 文档字符串、新增对应测试并用 `ruff format` 格式化 | `ruff check --no-cache code`、`ruff format --no-cache --check code`、`mypy --strict` 与两模式 `unittest` 全部退出 0 |

## 第二轮：教学逻辑与表达

- [x] 以 `0.05`、`1.5`、`400.0` 三个具体数值开场建立 INT8 均匀网格 vs FP8 对数网格直觉，再展开位级编码、公式与源码。
- [x] 小例子、Mermaid 数据流图、数学拆解、上游源码和两道代码练习全部围绕“格式差异 + 三类缩放对硬件执行的影响”展开。
- [x] 保留完整 Mermaid 图源 [figures/fp8-scaling-strategies.mmd](figures/fp8-scaling-strategies.mmd)，节点全部规范加引号且无 HTML 标签，术语与正文一致。
- [x] 优化与选型表完整覆盖 HBM 访存、元数据体积、尖峰／离群值抗性、GEMM 累加路径、硬件门槛与排障清单。
- [x] 两道练习题目自洽、不依赖提前看答案，`<details>` 详解包含核心推导、实测数字、边界条件与常见误区。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次。
- [x] 全文采用中文全角标点与中英／数字间空格，保留代码标识符与路径原样，无占位符或无效本节内链接。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 初稿计划中对 `blockwise_1x128_128x128_pow2` 相对误差略高于 `f32`（`0.03982` vs `0.02966`）未给解释，初学者容易误以为 2 的幂次缩放写错或不如逐 token 缩放 | 在正文 §5.3 与练习二详解中补入定量解释：精确 FP32 缩放把块内最大离群值精确锚定在 `448.0`（零自身舍入误差），而向上取 2 的幂次会让最大离群值落在 `(224, 448]` 并承担 E4M3 3 位尾数舍入误差，用以换取 1-byte E8M0 元数据与 Blackwell 原生硬件支持 | 数值结果与原理自洽，与 TransformerEngine `NVTE_FP8_BLOCK_SCALING_FP32_SCALES` 注释一致 |
| LOW（已核验） | 核查 `README.md` 与 `references.md` 中全部 93 处本地相对链接（含 `01.03`、`02.05`、`08.01`、`08.03`、`08.05`、`../README.md`、`../../index.md` 及本节所有 `code/`、`figures/`、`evidence/` 文件） | 无需改动 | 全部 93 处本地链接大小写精确存在，0 断链 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查 | Ruff `0.17.3` | `ruff check --no-cache code` | 退出码 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | Ruff `0.17.3` | `ruff format --no-cache --check code` | 退出码 `0`（`5 files already formatted`） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格静态类型检查 | mypy（`--strict`） | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通模式） | Python `3.12.16`、PyTorch `2.15.0` CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 12 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | Python `3.12.16`、PyTorch `2.15.0` CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 12 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验导出脚本 | Python `3.12.16`、PyTorch `2.15.0` CPU | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`（导出 `results.json`，重复运行无 `--overwrite` 快速拒绝） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 文件完整性校验 | macOS `shasum` / Python `hashlib` | `shasum -a 256 -c evidence/SHA256SUMS` | 退出码 `0`（全部 38 个文件校验通过） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 报告的 3 项 HIGH、5 项 MEDIUM、4 项 LOW 均已修复并复验清零）。
- **仍存在的限制与未执行验证**：本环境无 NVIDIA GPU，未实际编译运行 TransformerEngine／vLLM 的 CUDA kernel，也未在 Hopper／Blackwell 硬件上实测 WGMMA 14-bit 内部累加精度与吞吐；所有 GPU 性能与微架构事实均注明来自固定 commit 源码与原始论文。正文技术与教学两轮审查为本节构建代理自审，Python 代码已完成独立 `python-reviewer` 审查与修复复验。
- **是否达到发布标准及依据**：达到。主问题清晰，上游源码与论文均按固定版本直接核验归档，两道 CPU 练习及 12 项测试在普通与 `-O` 模式下均通过，`ruff`、`mypy --strict` 与 `SHA256SUMS` 校验均退出 0。
- **正文、资料、练习、答案与索引是否一致**：本节内正文、参考资料、审查记录、代码与实验输出已逐项核对一致（仓库级 `wiki/index.md`、`wiki/changelog.md`、章总览与 `ROADMAP.md` 由主任务统一更新）。

## 勘误与更新

- `2026-12-02`：响应独立 `python-reviewer` 审查，将 `round_dequant_scale_pow2_ceil` 替换为基于 `torch.frexp`／`torch.ldexp` 的精确二进制指数向上取整以修复 `nextafter(2^k, +inf)` 舍入缺陷；补充 `simulate_accumulation_promotion` 及多项公开函数边界校验；拆分 `simulate_fp8_scaling_sequence` 为私有辅助函数并实现 `mypy --strict` 零错误；重新生成 `evidence/runs/cpu/results.json`（正文数值全部复核一致）并更新 `evidence/SHA256SUMS`。
