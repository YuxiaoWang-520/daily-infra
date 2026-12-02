# 本节代码练习与运行说明（08.05）

本目录包含 `08.05` 两道可在普通 CPU 环境运行的练习契约、完整参考答案、单元测试与证据导出脚本。

## 文件说明

- `exercises.py`：两道练习的起始接口与数据类定义（默认抛出 `NotImplementedError`，供读者独立实现）。
- `answers.py`：完整参考实现：
  - 练习一：顺序 vs 交织序（`[0, 2, 4, 6, 1, 3, 5, 7]`）`uint32` 8×INT4 打包／解包、纯位级 IEEE-754 binary16 解码、单 nibble `(0x6400 | q) - 1024.0` 尾数注入技巧、对应 vLLM `awq/dequantize.cuh` 与 `marlin/dequant.h` 的 9 指令 `lop3 + sub/fma` 向量反量化，以及 `16 × 64` Marlin 瓦片离线重排与融合矩阵乘模拟。
  - 练习二：`4096 × 4096` 线性层在 `M ∈ [1, 512]` 区间内对 FP16 基线、朴素两步反量化、融合寄存器反量化 W4A16 与 FP8 W8A8 的 HBM 字节账本、解析 Roofline + 反量化指令开销延迟估算及拐点 $M^*$ 求解器。
- `test_answers.py`：覆盖 starter stub 契约、全部 16 个 nibble 与 `torch.float16` 逐 bit 等价性、Marlin `16 × 64` 瓦片重排矩阵乘等价性、精确 HBM 字节账本、A100／H100 拐点顺序及异常边界检查。
- `run_answers.py`：在本地 CPU 上复算所有数值并写出 JSON 证据报告（使用 `open(..., "x")` 防止误覆盖已有报告）。

## 运行命令（在 `wiki/08-quantization/05-quantized-gemm-kernels-and-layout/` 目录下执行）

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v
ruff check code
ruff format --check code
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```

> 说明：本目录脚本仅使用 Python 标准库与 CPU 版 `torch`（用于与 `torch.float16` 和 `torch.matmul` 做数值对照）；所有 GPU 延迟、加速比与拐点 $M^*$ 均为基于公开硬件规格书的解析 Roofline 估算，而非真实 GPU CUDA 基准实测。
