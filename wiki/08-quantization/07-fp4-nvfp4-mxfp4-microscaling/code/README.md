# 第 08.07 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需 Blackwell GPU 即可在 PyTorch CPU 环境中复现 FP4（E2M1）量化、MXFP4 vs NVFP4 微缩放误差差异、16×16 随机 Hadamard 变换、2D 权重缩放一致性、随机舍入（SR）、Four Over Six（4/6）自适应缩放，以及 `128×4` 5D Scale Swizzle 与 Roofline 拐点建模。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现函数接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现，包含练习一与练习二的端到端对照实验 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证边界条件、数值语义、Swizzle 位级等价与 Roofline 账本 |
| [run_answers.py](run_answers.py) | CLI 导出脚本，将完整 CPU 实测数值写入 `--output-dir` 下的 `results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 静态检查与导入排序规则 |

## 练习一：E2M1 编码、MXFP4 vs NVFP4 微缩放、2D 缩放／RHT／SR 与 4/6 实验

### 目标
1. 实现 `e2m1_quantize_dequantize`：严格按 PTX `cvt.rn.satfinite.e2m1x2.f32` 最近偶数舍入与饱和语义将输入量化并打包进 `uint8`（低 4 位放偶元素、高 4 位放奇元素），并支持与 TransformerEngine `ptx.cuh` 一致的 `stochastic_rounding` 步长抖动。
2. 实现 `quantize_mxfp4_block32`（`block_size=32`，`E8M0` 2 的幂次缩放因子，支持 `round_up` 与 `round_down`）与 `quantize_nvfp4_block16`（`block_size=16` 或 `16×16` 2D 权重缩放，FP32 全局缩放 + `float8_e4m3fn` 块缩放，支持 `standard` 与 `4over6_mse`／`4over6_mae`）。
3. 实现 `hadamard_16x16`，对比 RHT 对 `wgrad` 离群通道的平滑效果。

### 验收条件
- `e2m1_quantize_dequantize` 对半数点 `[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]` 正确执行 ties-to-even，对 `NaN` 饱和为 `+6.0`（对应 `ptx.cuh` 约定）。
- 当 32 元素块最大值为 `6.3` 时，MXFP4 `round_up` 将 E8M0 跳变至 `2.0` 造成动态范围浪费，而 NVFP4 凭借 `E4M3` 尾数显著降低重构误差。
- 2D `16×16` 权重缩放保证 `W` 与 `W.T` 量化等价误差为 `0.0`；`16×16` RHT 显著降低 `wgrad` 离群通道误差；随机舍入在 `0.12` 亚阈值梯度上消除 RTNE 的 `100%` 归零偏差；4/6 在近满量程块上优于标准 NVFP4。

## 练习二：Blackwell `128×4` Scale Swizzle 与 Roofline 拐点建模

### 目标
1. 实现 `swizzle_scales_128x4` 与 `unswizzle_scales_128x4`，将 `[M, K_scale]` 补齐到 `(128, 4)` 倍数并重排为 `[M//128, K_scale//4, 32, 4, 4]`。
2. 实现 `compute_fp4_roofline_ledger`，按有效位宽（MXFP4 `4.25 bit`、NVFP4 `4.50 bit`）、Swizzle 后 Scale 字节数与硬件峰值算力／带宽计算算术强度及算力—带宽拐点 $M^*$。

### 验收条件
- `swizzle_scales_128x4` 对未对齐形状（如 `135×7`）的每个字节偏移必须与 vLLM `cvt_quant_to_fp4_get_sf_out_offset` 位公式 100% 一致（`0` 失配），且 `unswizzle_scales_128x4` 无损还原。
- 拒绝非 32 对齐 `K`；在 B200 量级参数（9000 TFLOP/s FP4 vs 2250 TFLOP/s BF16，8000 GB/s）下准确算得 FP4 $M^*$ 显著高于 BF16（`M=1` 仍为严格带宽受限）。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports \
  wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code/run_answers.py \
  --output-dir /tmp/fp4-check
```
