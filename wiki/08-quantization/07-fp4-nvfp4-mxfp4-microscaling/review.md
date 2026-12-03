# 审查记录

主题：Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 `tcgen05` 张量核指令怎样改变训练与推理边界？

文章状态：`published`。审查时间：`2026-12-03T11:23:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节撰写代理（自审，非独立审查）。

教学审查执行者与方式：本节撰写代理（自审，非独立审查）。

Python 代码审查执行者与方式：独立 `python-reviewer` 子代理（会话 `09233b0f-eb0c-4662-8565-1caedfc2359c`）对 `code/` 全部 Python 文件与 Ruff 配置执行代码审查（范围局限于本节代码，不替代正文与证据审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应 Blackwell SM100 FP4 训练收敛与推理吞吐／Roofline 边界真实工程场景，核心结论均有固定源码、原始论文与 CPU 实测支撑。
- [x] 实际更新并只读检阅本地缓存的三大上游官方仓库 `origin/main` 固定 commit（获取时间 `2026-12-03T11:03:20+08:00`）：TransformerEngine `d40d1c6291503f68b7e62e18273a4af6c01cccb8`、vLLM `03344b1b7cb1a8b6071cceab2ff195a4bbb2698b`、Triton `9881bfbfb1b954b67629dffa015bbd9aa9aa4aea`。
- [x] 核对 `core_nvfp4.cuh`、`quantize_mxfp4.cuh`、`quantize_4over6_kernel.cuh`、`ptx.cuh`、`reference_nvfp4.py`、`nvfp4_utils.cuh`、`nvfp4_scaled_mm_kernels.cu`、`11-tcgen05-mma-scaled.py` 与 `_downcast_to_mxfp.py` 的入口、约束与固定 commit 永久链接。
- [x] 核对 *Pretraining Large Language Models with NVFP4*（`arXiv:2509.25149v2`，§4.2、§5、Appendix C、E.4.1）与 *Four Over Six*（`arXiv:2512.02010`）及 OCP MX v1.0 规格，标明论文与实现的对应与适用范围。
- [x] E2M1 16 码点 RTNE 边界、`E8M0` 跳档（`amax=6.3 -> scale=2.0`）、2D 权重 `0.0` 转置对称误差、RHT 作用边界、随机舍入均值、4/6 MSE 降幅、`128×4` Swizzle 位级偏移与 B200 量级 Roofline $M^*$ 全部可复算并与 `evidence/runs/cpu/results.json` 一致。
- [x] 两道代码练习具备完整契约、参考实现、边界条件与 14 项单测；普通模式与 `-O` 模式均全部通过，`mypy --strict`、`ruff check`、`ruff format --check` 与 CLI 导出均退出 `0`。
- [x] CPU 仿真验证、B200 量级理想 Roofline 账本与 Triton Gluon 文档记录的 Blackwell 实测吞吐（`67–2148 TFLOP/s`）边界清晰分开，未把 CPU 结果或上游教程数据伪称为本机 GPU 实测。
- [x] 源码片段、LICENSE、`SOURCE_METADATA.json`、论文笔记、图源、实测日志与 `evidence/SHA256SUMS` 均完整归档于本节目录。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | 初版练习一构造 `x[:, 2] = 48.0` 且 `dy[:, 2] = 10.0` 同列对齐尖峰，导致未旋转时 `48.0` 恰好命中 `6×8` 零误差格点而掩盖正常元素损失，`test_rht_orthogonality_and_wgrad_outlier_mitigation` 失败 | 重构实验为两类明确物理机理：全局 `60000` 尖峰诱发 E4M3 次正规下溢（RHT 降 `amax 4×` 并把正常行误差从 `0.1817` 降至 `0.1058`）与块内 `20.0` 离群把 `90.52%` 正常值归零（RHT 将归零率降至 `11.74%`），并在正文同步解释为何正常分布上 `fprop`/`dgrad` 施用 RHT 反而会引入噪声 | 复跑 `unittest` 与 `run_answers.py`，全部数字与 `arXiv:2509.25149` Appendix E.4.1 结论互相印证 |
| MEDIUM（已修复） | 初版正文第 4 节仅附本地 `evidence/` 相对路径，缺少内联固定 commit GitHub 永久链接 | 在正文第 4 节为 TransformerEngine `core_nvfp4.cuh`、`nvfp4.cu`、vLLM `nvfp4_scaled_mm_kernels.cu` 与 Triton `11-tcgen05-mma-scaled.py` 补全固定 commit SHA 永久链接 | 全库链接与 `references.md` 永久链接逐一对应 |

## 第二轮：教学逻辑与表达

- [x] 从迁往 Blackwell FP4 时遇到的三类反直觉工程困境出发，自然聚焦唯一主问题。
- [x] 先从 16 个 E2M1 离散数与 `amax = 6.3` 的口算示例建立直觉，再依次展开训练四支柱、源码布局与 Roofline 拐点推演。
- [x] Mermaid 图源 [figures/nvfp4-vs-mxfp4-and-tcgen05.mmd](figures/nvfp4-vs-mxfp4-and-tcgen05.mmd) 与正文嵌入图逐字一致，标记与正文符号严格对应。
- [x] 方案选型表覆盖预训练、PTQ／RL 推理、跨平台 MXFP4 与 `tcgen05` 吞吐／NaN 排障边界。
- [x] 两道练习题干独立于 `<details>` 答案，包含具体验收标准、常见错误与 GPU 验证边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四层。
- [x] 正文无占位符，中文全角标点与 CJK-Latin 空格规范通过脚本检查。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 初版 Mermaid 图节点使用 `<br/>` HTML 换行标签及下标字符，存在跨 Markdown 渲染器兼容性隐患 | 改为纯文本单行标签（以中文分号／冒号分隔），同步更新 `figures/nvfp4-vs-mxfp4-and-tcgen05.mmd` 与 `README.md` | 正文与独立 `.mmd` 文件逐字一致 |
| LOW（已修复） | 正文练习一／二验收描述同步更新为 `14/14` 单测、`TestSwizzleAndRoofline` `4 项测试` 与 `mypy --strict` 口径 | 修改正文第 6 节对应描述 | 与 `code/test_answers.py` 及 `evidence/runs/unittest.txt` 一致 |

## 独立 Python 代码审查（`python-reviewer`）

独立 `python-reviewer` 子代理（`09233b0f-eb0c-4662-8565-1caedfc2359c`）对 `code/` 下全部文件执行审查，给出 **APPROVE（0 CRITICAL、0 HIGH、3 MEDIUM、1 LOW）**，确认 E2M1 RTNE/SR、MXFP4/NVFP4/4over6/RHT、`128×4` Swizzle 位级等价及 Roofline 数学正确；针对其提出的 3 项 MEDIUM 与 1 项 LOW 建议均已修复并完成全量复验：

| 严重程度 | 独立审查发现 | 实际修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM #1（已修复） | `_float_to_e8m0_round_up`／`round_down` 未拦截 `inf` 导致 `torch.log2(inf).to(torch.int32)` 溢出并回落为 `scales_e8m0=0`（输出有限伪值 `3.5265e-38`），且两个函数存在重复 | 合并为统一辅助函数 `_float_to_e8m0`，显式将 `~torch.isfinite(dequant_scale)` 映射至 `E8M0_NAN`（`255`），并在 `quantize_mxfp4_block32` 避免对 `NaN` 缩放求倒数 | 新增 `test_mxfp4_round_down_and_inf_maps_to_e8m0_nan` 验证 `inf -> E8M0_NAN` 且输出全 `NaN` |
| MEDIUM #2（已修复） | `compute_fp4_roofline_ledger` 未检查 `peak_tflops`／`hbm_bw_gb_s` 的 `math.isfinite`，会放过 `NaN`/`inf` | 补齐 `not math.isfinite(...)` 前置校验 | `test_alignment_rejection_and_cli_runner` 验证 `nan` 抛出 `ValueError` |
| MEDIUM #3（已修复） | 缺少 `4over6_mae`、高区间 SR（`1.9/3.8/4.5`）、部分异常分支、全部 `exercises.py` 桩函数及 `run_answers.py` CLI 的单测覆盖 | 扩展 `test_answers.py` 至 14 项测试覆盖上述全部场景，并为 `run_answers.py` 补充 `main()` 文档字符串与 `allow_nan=False` | 普通与 `-O` 模式 14/14 单测均通过 |
| LOW #4（已修复） | `4over6` 择优后重复执行第 3 次量化、`quantize_nvfp4_block16` 偏长、`_rtne_e2m1_nibbles` 重复构造标量 tensor、`apply_tiled_rht` 未对齐 `h_16` dtype/device | 提取 `_validate_nvfp4_args` 与 `_eval_nvfp4_candidate` 并直接按 `choose_map4` 选出已计算的 `packed`；改用 `masked_fill_`；在 `apply_tiled_rht` 对齐 `h_16` dtype 与 device | `ruff check`、`ruff format --check` 与 `mypy --strict` 均退出 `0` |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查（含 `SIM`） | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code` | 退出 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check --no-cache wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code` | 退出 `0`（`5 files already formatted`） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy `2.4.1` | `MYPYPATH=wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports --cache-dir /dev/null wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code` | 退出 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通） | macOS arm64 CPU，Python `3.12.16`，PyTorch `2.15.0` | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code -p "test_*.py" -v` | 退出 `0`（`Ran 14 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code -p "test_*.py" -v` | 退出 `0`（`Ran 14 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验数据导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code/run_answers.py --output-dir wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/evidence/runs/cpu` | 退出 `0`（导出 `results.json`） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | 本节全部归档文件 | 生成并逐条校验 `evidence/SHA256SUMS` | 退出 `0`（全部条目哈希一致） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`。
- **仍存在的限制与未执行验证**：本节实验仅在 CPU 环境下通过 PyTorch 仿真验证数值精度、RHT、SR、4/6、`128×4` Swizzle 位级等价与 Roofline 理论拐点；受限于本机无 Blackwell SM100 GPU，`tcgen05` 吞吐数字引自 Triton 官方教程记录，未在本机实测 GPU kernel 或端到端大模型训练／推理精度；技术与教学两轮审查为自审，独立审查仅覆盖 `code/` Python 代码。
- **是否达到发布标准及依据**：达到本仓库完整 Wiki 小节的发布标准——三大上游仓库固定 commit 一手源码与许可证、两篇核心论文核对笔记、两道 CPU 可执行代码练习、14 项双模式单测、`mypy --strict` 与 Ruff 检查、独立 `python-reviewer` 审查闭环及 `SHA256SUMS` 均全部通过。
- **正文、资料、练习、答案与索引是否一致**：已完成本节与 `wiki/08-quantization/README.md`、`08.06` 导航、`wiki/index.md`、`wiki/changelog.md`、`ROADMAP.md` 同步更新并通过 `python3 scripts/verify_wiki.py --run-tests` 校验。

## 勘误与更新

暂无。
