# 审查记录

主题：在 `torch.compile(mode="max-autotune")` 中，TorchInductor 怎样通过 Triton／CUTLASS GEMM Epilogue 模板融合打破 `ExternKernel` 屏障、用 Mix-Order Reduction 融合横竖正交归约，并在 Hopper／Blackwell／ROCm 多架构下划出自动调优与启发式剪枝边界？

文章状态：`published`（正文、两道 CPU 代码练习、独立 `python-reviewer` 两轮代码审查修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-22T11:10:00+08:00` 至 `2026-12-22T11:17:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文技术事实、PyTorch／Triton 上游源码定位与实机 CPU 探针数据由主代理自审（非独立第三方审查）；`code/` 目录全部 4 份 Python 文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成两轮复核并最终给出 **`APPROVE`**。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应生产环境下 `max_autotune` Epilogue 融合胜负拐点、A100 无 EVT 与 Reduction 回退、LayerNorm/RMSNorm 反向正交双归约时融时不融，以及跨架构搜索空间膨胀与 `NoValidChoicesError` 问题。
- [x] 已实际更新并固定 `pytorch/pytorch` `origin/main` @ `1d160556f9829d4c2ea9d5163015ebaf26bc622b`（`2.17.0a0`）与 `triton-lang/triton` `origin/main` @ `9e605764874a32c2a8ebc52ed4cc69808d5c9947`（`3.10.0`），归档 `11` 份源码摘录、`LICENSE.txt` 与 `SOURCE_METADATA.json`。
- [x] 源码入口、函数签名、生效条件逐行核对并附固定 commit 永久链接。
- [x] 本篇属编译器调度与跨架构模板工程主题，以 PyTorch／Triton 官方固定 commit 源码、Triton 语言规范及本机 `PyTorch 2.15.0 CPU` 实测作一手依据（另注 ASPLOS '24 PyTorch 2 论文背景）。
- [x] `4096^3` 节省 `67,108,864 B`、`addmm` FP32 layout 转换 `280,704 B > 232,448 B` vs `mm` `215,168 B`、`8192×4096` Mix-Order `split_size=16` 节省 `100,663,296 B`、`1,875 -> 988` H100 `EXHAUSTIVE` 剪枝漏斗全部复算一致。
- [x] 两道代码练习均含起始模板、参考实现、8 项单元测试与 CLI 导出脚本，`ai-infra`（Python 3.12.16 + PyTorch 2.15.0）下 `unittest`、`-O`、`ruff`、`mypy --strict` 及系统 `/usr/bin/python3` 下 `unittest` 全部退出 `0`。
- [x] 实测（`PyTorch 2.15.0 CPU` `run_and_get_code` 探针与 `TORCH_LOGS="fusion"` 日志）、CPU Roofline 解析模型与未执行的真实 NVIDIA／AMD GPU 微基准已明确区分标注。
- [x] 参考资料、源码摘录、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 两轮审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`run_answers.py` `_write_text_nofollow` 先 `mkstemp` 再 `close`/`unlink`/`open` 存在 TOCTOU 窗口，且异常时可能重复 `close(fd)` 与在 `os.replace` 失败时泄漏 `.tmp` | 改为直接复用 `mkstemp` 返回的 `tmp_fd` + `os.fchmod(tmp_fd, 0o644)`，跟踪 `fd_owned` 并把 `os.replace` 纳入同一 `try/except` 清理 | 二轮复审确认解决，`test_cli_export_and_symlink_rejection` 通过 |
| HIGH | 独立 `python-reviewer` #2：`answers.py` 存在多段 Roofline 与 `BackendCandidateResult` 构造重复，且 6 个函数超过 50 行、2 个函数超过 5 参数 | 抽提 `_GemmGeometry`、`_evaluate_unfused_gemm`、`_evaluate_fused_gemm`、`_reject_cutlass`、`_validate_gemm_inputs`、`_check_mix_order_admission`、`_cdna_mfma_kdim`、`_check_single_config` 与 `PruneOptions` | 二轮复审确认主路径清晰并给出 **`APPROVE`** |
| HIGH | 独立 `python-reviewer` #3：缺少对 `BackendPolicies` 效率、`num_stages`/`epilogue_subtile`/`kpack`、`estimate_gemm_shared_mem_bytes` 参数与 `compute_mix_order_split_size` 整除性的校验，可能触发 `ZeroDivisionError` 或静默错误 | 补全全部边界 `ValueError` 校验并统一对齐 `row_groups` 整除断言 | `test_validation_guards_raise_value_error` 通过 |
| HIGH | 独立 `python-reviewer` #4：`test_answers.py` 缺少负面 `ValueError` 校验测试、部分分支覆盖与符号链接文件／祖先目录测试 | 扩充至 8 项测试覆盖全部异常校验、Blackwell/ROCm 分支、无胜出者场景与 3 类符号链接拒绝 | `unittest`、`unittest -O` 与 `/usr/bin/python3` 均 8/8 通过 |
| MEDIUM | 独立 `python-reviewer` #5—#6：`run_pytorch_cpu_probe` 仅核查输出形状未核查生成代码里的 `ExternKernel` 屏障，且相对路径未检查 `Path.cwd()` 祖先；`str(exc).splitlines()[0]` 存在空消息风险 | 改用 `torch._inductor.utils.run_and_get_code` 校验 `extern_kernels.` 与独立 `cpp_fused` 核、守卫空异常字符串、增加 `ModuleNotFoundError` 降级与 `Path.cwd()` 祖先检查 | 实测 `probe1_extern_barrier_detected=True` 并入 `results.json` |
| LOW | 独立 `python-reviewer` #7 & 二轮尾注：移除未使用字段、`rejected_by_reason` 改用 `MappingProxyType` 不可变映射、抽提共享 `make_*_target` 与命名常量；二轮另记私有辅助参数略多等 3 条非阻断可读性提示 | 首轮 LOW 已全部落地；二轮 3 条非阻断 LOW 留作可接受工程权衡并获 **`APPROVE`** | `ruff check` / `ruff format --check` / `mypy --strict` 全零告警 |

## 第二轮：教学逻辑与表达

- [x] 上承 `03.04`（`ExternKernel` 融合屏障与 `Scheduler`）及 `11.01`—`11.04`（Triton 块编程、融合内核、TMA／Warp 分工与单核 Autotune），将视野升维到编译器模板调度与跨架构自动调优。
- [x] 先通过三个可手算账本建立直觉，澄清两个典型误区，再走通图解、表格与 `pytorch@1d160556`／`triton@9e605764` 源码。
- [x] 含两幅原创 Mermaid 教学逻辑图（[inductor-max-autotune-gemm-dispatch.mmd](figures/inductor-max-autotune-gemm-dispatch.mmd) 与 [mix-order-reduction-and-arch-pruning.mmd](figures/mix-order-reduction-and-arch-pruning.mmd)），标记与正文完全一致。
- [x] 明确标注 `main@1d160556` 与本机 `PyTorch 2.15.0 CPU` 版本差异及无 GPU 实测边界。
- [x] 两道代码练习均自包含、不提前剧透答案，折叠详解提供运行命令、实测输出与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证 4 个层次。
- [x] 已将正文 `§6` 函数行号与 `PruneOptions` 签名对齐到重构后的 `code/answers.py` 与 `code/exercises.py`。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 自审发现正文 `§2.3` `addmm` SMEM 推算段落出现带有草稿演算疑问口吻的“？且慢——”句式 | 改写为规范教科书陈述句式（直接代入 `max_padding = 128 // (4 * 8) = 4` 得 `133,120 B` 与总计 `280,704 B`） | 表述清晰、数值一致 |
| MEDIUM | 代码重构及补充 `PruneOptions` 后，正文 `§6` 对 `answers.py` 的行号锚点、`prune_gemm_configs` 签名及单测计数（`6` -> `8`）需同步 | 核对 `grep -n "^def "` 输出，更新正文 `§6` 行号锚点、函数签名与单测数量为 `8` 项 | 与最终代码逐行一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 8 tests in 9.497s OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 8 tests in 8.893s OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 纯标准库兼容测试 | macOS arm64, `/usr/bin/python3`（无 `torch`） | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 8 tests in 0.173s OK` | 终端实测核验 |
| CLI 数值与实机探针导出 | Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 真实 Inductor 融合／后端报错探针 | 同上 | `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS="fusion"` 探针 | 退出码 `0`，捕获 `found 0 possible fusions` 与 `NoValidChoicesError` | [evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache --config code/.ruff.toml code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 文件完整性校验 | macOS `shasum -a 256` + `verify_wiki.py` | `shasum -a 256 ... > evidence/SHA256SUMS` & `python3 scripts/verify_wiki.py` | 归档后全库核验通过 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 二轮复审给出 **`APPROVE`**，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：本机无 NVIDIA（Ampere/Hopper/Blackwell）与 AMD ROCm GPU，未在真卡上跑 `torch.compile(mode="max-autotune")` 的 Triton／CUTLASS EVT／Mix-Order Reduction 端到端微秒基准与 NCU 剖析；文中的毫秒／微秒延迟对比为 CPU Roofline 模型估算。
- **是否达到发布标准及依据**：达到发布标准——具备 `pytorch@1d160556` 与 `triton@9e605764` 固定 commit 源码摘录、两幅原创图源、真实 `PyTorch 2.15.0 CPU` `run_and_get_code` 与 `TORCH_LOGS="fusion"` 探针日志、8 项通过的单元测试（含 `-O` 与无 `torch` 环境）、零 Ruff／Mypy 告警及完整实验输出记录。
- **正文、资料、练习、答案与索引是否一致**：一致（已归档至 `wiki/11-kernel-engineering-and-triton/05-inductor-templates-mix-order-and-autotuning/` 并同步更新第 11 章总览、`11.04` 导航与 `SHA256SUMS`、总目录、`changelog.md`、`ROADMAP.md` 与本节 `SHA256SUMS`）。

## 勘误与更新

暂无。
