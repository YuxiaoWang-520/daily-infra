# 08.01 代码练习与验证说明

本目录包含 `08.01` 两道 CPU 代码练习的题目骨架、完整参考答案、单元测试与复现脚本，均可在普通 CPU 环境（Python 3.12 + PyTorch）直接运行，无需 GPU。

## 文件清单

- `exercises.py`：两道练习的函数签名、数据结构契约与 `NotImplementedError` 起始骨架。
- `answers.py`：完整参考实现，包含：
  - 练习一：`compute_qparams`、`quantize_tensor`、`dequantize_tensor`、`fake_quantize_tensor`、`effective_bits_per_weight`（覆盖 per-tensor / per-channel / per-group 与 PyTorch observer 语义对齐）。
  - 练习二：`evaluate_clipping_range`、`calibrate_clipping_range`（`minmax` / `percentile` / `mse_grid` 误差分解）、`integer_domain_matmul`（纯整型累加与非对称零点交叉项展开）。
- `test_answers.py`：`unittest` 回归测试，覆盖手工算例、与 PyTorch 原生 `MinMaxObserver` / `PerChannelMinMaxObserver` / `fake_quantize_per_tensor_affine` / `fake_quantize_per_channel_affine` 的逐比特一致性、边界异常校验、截断与舍入误差分解恒等式及纯整型矩阵乘对照。
- `run_answers.py`：命令行复现脚本，运行正文全部数值算例与两道练习并导出 JSON 结果。
- `.ruff.toml`：本节代码静态检查规则配置。

## 运行命令

在 `wiki/08-quantization/01-quantization-basics-scale-zeropoint/` 目录下执行：

```bash
# 1. 运行全部单元测试（普通模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v

# 2. 运行正文算例与练习复现脚本（使用独占创建，若目标文件已存在请先删除或换新目录）
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu

# 3. 静态代码、格式与严格类型检查
ruff format --check --no-cache code
ruff check --no-cache code
mypy --strict --cache-dir=/dev/null code
```
