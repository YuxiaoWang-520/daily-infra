# 第 11.04 节配套代码说明

本目录包含第 `11.04` 节《自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？》的两道纯 Python 标准库可运行 CPU 练习、完整参考答案、原子化结果导出脚本与单元测试套件。

## 文件清单

- `exercises.py`：面向读者的起始脚手架，保留与 `answers.py` 100% 一致的数据类与函数签名，核心求解逻辑以 `NotImplementedError` 留空。
- `answers.py`：完整参考实现，包含：
  - **练习一**：Higham 浮点归约误差界 `compute_reduction_error_bound`、IEEE-754／BF16／FP16／FP8 精度量化 `quantize_to_dtype`、对抗测试套件 `build_adversarial_test_suite`、黄金三元组数值等价验收引擎 `verify_kernel_numerics`，以及 1 个正确实现对照 4 个刻意植入典型 Bug（缺失尾部掩码、忽视非连续转置 stride、BF16 累加吞噬、吞掉 `NaN`）的 CPU 矩阵乘／归约核函数套件。
  - **练习二**：Nsight Compute（NCU）六类瓶颈决策树诊断引擎 `diagnose_ncu_profile`、Triton 风格 Autotune 早剪枝与性能排序器 `prune_and_rank_autotune_configs`，以及冷 L2 冲刷 vs 热 L2 驻留带宽虚高模型 `model_l2_flush_timing_inflation`。
- `run_answers.py`：运行两道练习并原子写入 `results.json`（创建目录前先拒绝 `..` 与符号链接，通过 `dir_fd` 固定父目录句柄、`O_CREAT|O_EXCL|O_NOFOLLOW` 独占临时文件、`os.link` 与目录 `os.fsync` 发布，拒绝覆盖已有输出且 `allow_nan=False`）。
- `test_answers.py`：覆盖数值公式、缩放范数（`1e200`/`1e-200`）、全部 4 类缺陷核、有符号零、NCU 六大瓶颈分支、Autotune 剪枝约束、波量化平滑连续性、L2 冲刷斜坡模型、严格输入校验（含 `-O` 优化模式）、`dir_fd` 原子写入安全边界以及 `exercises.py`／`answers.py` 签名一致性的 15 项单元测试套件。
- `.ruff.toml`：本节代码 lint、安全（`S`）、复杂度（`C90`）与 import 排序配置。

## 运行命令

在 `wiki/11-kernel-engineering-and-triton/04-kernel-verification-autotuning-and-ncu/` 目录下执行：

```bash
# 1. 运行单元测试（常规与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v

# 2. 导出 CPU 实验结果（目标目录中不得已有 results.json，且路径不含符号链接或 ..）
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu-local-check

# 3. 静态代码、安全、复杂度与严格类型检查
ruff check --no-cache code
ruff check --no-cache --select S code
ruff check --no-cache --select C90,PLR code
ruff format --no-cache --check code
mypy --strict --cache-dir=/dev/null code
```
