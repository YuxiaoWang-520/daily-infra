# 审查记录

主题：为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？

文章状态：`published`。审查时间：`2026-12-02T16:10:00+08:00`（Asia/Shanghai）。

技术审查执行者与方式：本节撰写执行者自审（正文、论文与上游源码证据）；另由独立 `python-reviewer` 专用审查角色对 `code/` 全部 Python 代码执行独立代码审查（如实区分自审与独立代码审查范围）。

教学审查执行者与方式：本节撰写执行者自审（非独立第三方审查，如实标明）。

## 第一轮：技术事实与证据

- [x] 主问题对应典型推理工程场景（`4096 × 4096` Decode W4A16 朴素反量化反而变慢），核心结论有直接的一手证据。
- [x] 实际读取官方 vLLM 缓存仓库 `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，记录完整 SHA、提交时间与获取时间，未改动上游缓存。
- [x] 逐一核对 `awq/dequantize.cuh`、`marlin/dequant.h`、`awq_marlin_repack.cu`、`gptq_marlin_repack.cu`、`marlin_mma.h`、`marlin.cuh`、`marlin_template.h`、`machete/*` 与 `marlin_utils.py` 的实际执行条件（`sm_75+`、`sm_80+`、`sm_90+`、`group_size` 与形状对齐要求），全部源码链接固定至该 commit。
- [x] 核对 MARLIN（`arXiv:2408.11743`）、Kim et al.（`arXiv:2211.10017`）与 AWQ／TinyChat（`arXiv:2306.00978`）原论文，标明当前 vLLM `main` 的扩展与差异。
- [x] HBM 字节账本（`32.02 MiB` vs `72.27 MiB` vs `8.27 MiB`，以及 `G = 32` 的 `9.02 MiB` vs `73.02 MiB`）、`0x75316420` 9 指令逐拍中间值、BF16 `0x4300` 7-bit 尾数限制及 H100／A100 全区间数据均可复算，与 `evidence/runs/cpu/results.json` 一致。
- [x] 两道代码练习均提供独立 starter 契约（`exercises.py`）、完整参考答案（`answers.py`）与边界单测（`test_answers.py`），普通与 `-O` 模式均通过 18 项测试，Ruff 与 `mypy --strict` 全通过。
- [x] 理论估算（基于公开 GPU 规格的解析 Roofline + 指令开销模型）与本机 CPU 数值验证严格分开标注，未将解析估算宣称为真实 GPU 实测。
- [x] 16 个逐字节上游片段、Apache-2.0 许可证、论文与源码笔记、Mermaid 图源、测试与类型检查日志、CPU JSON 报告与 `SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | **独立 `python-reviewer` #1**：`fused_w4a16` 原公式 `max(fused_mma_us, deq_work_us) + unhidden * deq_work_us` 对反量化耗时存在重复计算，当 `unhidden_dequant_fraction = 1.0` 且小 batch 时 `fused_comp_us` 会达到 `2 * deq_work_us`，违背串行上界 `fused_mma_us + deq_work_us` | 将 `deq_work_us` 划分为互斥的可重叠部分 `hidden_deq_us = (1 - unhidden) * deq_work_us` 与串行部分 `dequant_extra_us = unhidden * deq_work_us`，令 `fused_comp_us = max(fused_mma_us, hidden_deq_us) + dequant_extra_us`；同步更新正文 §5.1 公式并新增 `unhidden ∈ {0, 0.25, 0.5, 1.0}` 串行上界单测 | `M = 1` 下 `fused_comp_us` 从 `1.75 us` 修正为 `1.40 us`（内存受限总延迟 `2.59 us` 与全部拐点 `65/127/257`、`34/134` 不变），串行上界单测通过 |
| HIGH（已修复） | **独立 `python-reviewer` #2**：`simulate_marlin_tile_matmul_16x64` 未将输入的 Python 浮点 `scales_64` 舍入到 FP16（与硬件 `half2` scale 语义偏差）；`_round_to_fp16` 在 `|value| >= 65520.0` 时触发 `struct.pack("<e")` 溢出异常且返回类型为 `Any`，无法通过 `mypy --strict` | 在 `simulate_marlin_tile_matmul_16x64` 中校验有限实数并先对 `scales_64` 与激活做 FP16 舍入；在 `_round_to_fp16` 中对 `abs(value) >= 65520.0` 返回 `math.copysign(math.inf, value)` 并显式 `float(...)` 转换 | `mypy --strict` 4 个文件零报错；新增非精确 Python 浮点 scale、`signed_k_u4b8=False` 及 `±65520.0 / 65519.0` 边界单测全部与 `torch.float16` 一致 |
| MEDIUM（已修复） | **独立 `python-reviewer`（6 项）**：(1) `run_answers.py` 先 `open("x")` 再计算报告，若计算异常会留下空文件，且未拦截 symlink 输出目录；(2) `DequantOverheadSpec` 未检查 `not isinstance(tile_m, int)`；(3) `GemmWorkload` 把 `fp8_block_size` 整除检查放在构造函数导致非 FP8 硬件无法运行小 INT4 形状（如 `64×64`）；(4) `simulate_marlin_tile_matmul_16x64` 未拒绝 `bool`／非有限输入；(5) `evaluate_gemm_schemes` 过长且 `naive_two_kernel_w4a16` 缺少 `1e-9` `"balanced"` 判据；(6) 缺少零点、`group_size=-1`、非 `0xEA` `lop3` LUT 及 CLI 非覆盖测试 | 逐项重构：`run_answers.py` 先校验目录非 symlink 且在内存中序列化后再原子写出；`DequantOverheadSpec` 与 `HardwareSpec` 加强类型／有限值检查；`fp8_block_size` 整除校验移入 `_eval_fp8_w8a8`；拆分四个 per-scheme helper 并共用 `_classify_bottleneck`；补充 5 个单测覆盖上述全部场景 | 18 项单测（普通与 `-O`）、Ruff、`mypy --strict` 与 `run_answers.py` 全部退出 `0` |
| MEDIUM（已修复） | **技术自审**：初版 `run_answers.py` 给 A100 SXM4 设定的可持续反量化吞吐偏低（`4,500 G-weights/s`），导致 `M = 1` 时即进入算力受限，与 A100 INT32 管线峰值（`~15.6 T-weights/s`）及 MARLIN 小 batch 内存受限事实不符 | 按与 H100 同等约 50% 持续管线效率调整 A100 参数为 `8,000 G-weights/s`，并新增 A100 `M = 16` 内存受限回归断言 | A100 在 `M = 1..33` 处于 `memory_bound`，`M = 16` 加速比 `3.79×`，`M_ridge = 34`、`M*_fp16 = 134` |
| LOW（已修复） | **独立 `python-reviewer`（4 项）+ 自审**：移除 `test_answers.py` 冗余 `# type: ignore[list-item]` 与冗余 `.to(torch.float16)`；`unpack_int4_uint32` 直接复用 `INTERLEAVE_UNDO_ORDER`；拍平嵌套 `if`（`SIM102`）；给 `run_answers.py::main` 补充 docstring；修复行宽超限与 `-O` 模式下易被剥离的 `assert` | 全部清理完毕并开启 `ruff check --select SIM` 复核 | `ruff check`（含 `SIM`）、`ruff format --check` 与 `mypy --strict` 均退出 `0` |

## 第二轮：教学逻辑与表达

- [x] 从 `4096 × 4096, M = 1` 真实 Decode 场景和小学算术级 HBM 字节账本切入，自然衔接到 `02.04`、`02.05`、`02.06`、`08.03`、`08.04`。
- [x] 小例子（`[0, 1, 2, 3, 4, 5, 6, 7]` 打包与 `q = 5`、`w2 = 2` 逐 bit 推导）、Mermaid 数据流对比图、Roofline 公式与 vLLM 源码全部围绕同一主问题逐层递进。
- [x] Mermaid 图源独立保存在 `figures/fused-dequant-gemm.mmd`，数字（`72.27 MiB`、`8.27 MiB`、`8.25 MiB`、`8 KiB`、`0x6400`、`16×64`）与正文完全一致。
- [x] 显式澄清两处初学者常见误解：“Python 写成一行不等于片上融合”与“BF16 因 7 位尾数无法照搬 `fma(1/16, -64)` 省去右移”。
- [x] 工程取舍覆盖低并发 Decode、大 batch 算力墙、`tile_m = 64` 台阶效应、FP8 W8A8 代际反超、以及 `marlin_padded_nk` 隐式 pad／slice 与 `group_size` 回退排障。
- [x] 两道代码练习的题面与契约不依赖提前看答案，折叠详解给出推导、命令、CPU 实测结果、常见错误与需真实 GPU 补测的边界。
- [x] 面试官追问覆盖基础解释、实现分析、方案选择、排障验证四个层次。
- [x] 正文无占位符，全部 84 个本节及跨章本地链接均已验证通过。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| LOW（已修复） | 第一轮独立代码审查修正 `fused_w4a16` 互斥分解公式后，同步检查正文 §5.1 公式与 §5.2 全表数值是否保持一致 | 更新 §5.1 公式为 $\max(\cdot,\; (1 - \beta_{\text{sync}}) T_{\text{deq}}(M)) + \beta_{\text{sync}} T_{\text{deq}}(M)$ 并说明其满足串行上界；逐项核对 §5.2 全部 9 组 `M` 值（`1..512`）与重跑后的 `results.json` 完全一致 | 正文公式、表格、图源与 `results.json` 逐项吻合 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 静态 Lint 检查 | macOS arm64，Ruff `0.17.3` | `ruff check --config code/.ruff.toml --no-cache code` | 退出 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| 代码格式检查 | macOS arm64，Ruff `0.17.3` | `ruff format --config code/.ruff.toml --no-cache --check code` | 退出 `0`（`5 files already formatted`） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格类型检查 | macOS arm64，Mypy | `mypy --strict --cache-dir=/dev/null code` | 退出 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通） | Python `3.12.16`，PyTorch `2.15.0` CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出 `0`（`Ran 18 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出 `0`（`Ran 18 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 数值复算报告 | 同上（`cuda_available = false`） | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出 `0`；输出完整 Exercise 1 逐 bit 验证与 Exercise 2 全区间拐点报告 | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | 本节目录内全部归档文件 | 写入并校验 `evidence/SHA256SUMS`（与 `scripts/verify_wiki.py::verify_sha256sums` 规则一致） | 退出 `0`（全部 37 个文件哈希一致） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（独立 `python-reviewer` 报告的 2 项 HIGH、6 项 MEDIUM、4 项 LOW 均已修复并复验）。
- 仍存在的限制与未执行验证：未在真实 NVIDIA Ampere／Hopper GPU 上编译运行 CUDA kernel 或采集 Nsight Compute 性能计数器；所有 GPU 延迟、加速比与拐点 $M^*$ 均明确标为基于公开规格书的解析模型估算。
- 是否达到发布标准及依据：达到单节归档与发布标准（一手源码固定 commit 归档完整、三篇原论文笔记核对完毕、两道 CPU 练习及 18 项单测在普通与 `-O` 模式全通过、Ruff 与 `mypy --strict` 零告警、两轮内容自审与独立 Python 代码审查均无未解决阻断项）。
- 正文、资料、练习、答案与本节校验和一致；跨文件索引（`wiki/index.md`、`wiki/changelog.md`、`wiki/08-quantization/README.md`、`ROADMAP.md`）按权限边界交由主协调器统一更新并运行仓库级 `scripts/verify_wiki.py`。

## 勘误与更新

暂无。
