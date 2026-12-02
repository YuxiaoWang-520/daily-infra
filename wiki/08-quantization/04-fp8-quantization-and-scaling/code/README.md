# 代码练习：FP8（E4M3／E5M2）位级编解码与三类缩放策略对照

本目录提供可在普通 CPU 环境下运行的完整参考代码与单元测试，涵盖纯 Python 位级 FP8 编解码（并与原生 `torch.float8_e4m3fn`／`torch.float8_e5m2` 逐字节核对）以及延迟缩放、逐 token 动态缩放、块级缩放（`1×128` 激活 × `128×128` 权重）的端到端误差实验。

## 文件说明

- [exercises.py](exercises.py)：两道起始题的接口签名与 `NotImplementedError` 占位，供读者先独立实现。
- [answers.py](answers.py)：完整参考答案（纯标准库实现练习一；PyTorch CPU 原生 FP8 实现练习二及低精度累加提升教学模型）。
- [test_answers.py](test_answers.py)：单元测试套件（全 256 字节解码对照、千级边界／随机点编码对照、三类缩放策略在突发尖峰与通道离群值下的不变量与输入校验）。
- [run_answers.py](run_answers.py)：导出真实 CPU 运行结果到 `results.json`（默认不覆盖已有文件，加 `--overwrite` 允许覆写）。
- [.ruff.toml](.ruff.toml)：本节代码的 Ruff 静态检查配置。

## 运行命令

在本节目录（`wiki/08-quantization/04-fp8-quantization-and-scaling`）下执行：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p test_answers.py -v
PYTHONDONTWRITEBYTECODE=1 <python> -O -m unittest discover -s code -p test_answers.py -v
<ruff> check code
<ruff> format --check code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/my-fp8-run
```

## 练习一契约

- `decode_fp8_byte(byte_val: int, fmt: str) -> float`：输入 `0..255` 整数（拒绝 `bool` 与越界值）及格式名 `"e4m3fn"`／`"e5m2"`，输出精确 Python 浮点数（保留 `-0.0`、`±inf` 和带符号 `NaN`）。
- `encode_fp8_byte(value: float, fmt: str) -> int`：按 IEEE 754 最近偶数舍入（round-to-nearest-even）编码；`"e4m3fn"` 对 `|x| >= 448` 及 `±inf` 饱和到 `0x7E`／`0xFE`，`"e5m2"` 在中点 `61440.0` 及以上按 IEEE 规则溢出到 `0x7C`／`0xFC`。
- 验收：全 256 个字节的解码结果、全部有限码点往返编码以及边界／随机 `float32` 编码均与 PyTorch `torch.float8_e4m3fn`／`torch.float8_e5m2` 逐比特一致。

## 练习二契约

- `simulate_fp8_scaling_sequence(activations, weight, strategy, ...)`：在含通道离群值与第 3 步突发尖峰的 6 步合成激活序列上，分别运行 `"delayed"`（可配 `history_len`、`margin`、`amax_algo`）、`"dynamic_per_token"` 与 `"blockwise"`（`1×128` 激活块 × `128×128` 权重块，可选 `power_of_2_scale=True` 模拟 UE8M0 缩放因子），返回每步的截断数、截断率、下溢数、下溢率与相对 L2 误差。
- 边界说明：本实验在 CPU 上使用原生 `torch.float8_e4m3fn` 与显式按 `K=128` 切块的 FP32 累加验证数值行为，**不宣称代表 Hopper GPU 的实际时钟周期或 WGMMA 硬件吞吐**；`simulate_accumulation_promotion` 为教学用尾数截断模型，不等价于 Hopper Tensor Core 的逐比特微架构电路。

本节实际运行证据见 [results.json](../evidence/runs/cpu/results.json)、[unittest.txt](../evidence/runs/unittest.txt) 与 [unittest-optimized.txt](../evidence/runs/unittest-optimized.txt)。
