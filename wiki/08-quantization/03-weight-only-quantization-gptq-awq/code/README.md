# 代码练习：W4A16 Roofline 拐点、GPTQ 与 AWQ

本目录提供可在纯 CPU 环境确定性复现的两道完整练习代码、起始框架、自动化单元测试与报告导出脚本。使用仓库既有 Python／NumPy 环境，不自动安装或升级全局依赖。

## 文件清单

- [exercises.py](exercises.py)：起始代码框架，包含练习一与练习二的精确类型签名（复用不可变配置与结果 dataclass）和 `NotImplementedError` 占位。
- [answers.py](answers.py)：完整参考实现，包含向量化分组均匀量化器（非对称零点包含 `0.0` 以防同号组截断）、Cholesky 延迟分块 GPTQ（`GPTQConfig`／`GPTQResult`）、AWQ 通道缩放网格搜索（`AWQConfig`／`AWQResult`）、W4A16 vs FP16 Roofline 分析器（`HardwareSpec`／`W4A16Layout`／`RooflineReport`），以及 4×4 教学算例构造器。
- [test_answers.py](test_answers.py)：21 项单元测试，涵盖同号非对称分组误差上界、显式 Schur 补 OBQ 等价校验（含 `actorder + static_groups`）、2/4/8-bit 与全零输入、`actorder`／`static_groups`／`g_idx`、AWQ 显著通道误差收缩、OOD 相关性翻转对照、Roofline 三区间／无压缩布局／反量化拐点，以及非法输入与符号链接拒绝；全套不使用 Python `assert`，保证 `-O` 模式下执行同一断言。
- [run_answers.py](run_answers.py)：在内存中完成计算与严格 JSON 序列化后再以排他模式 `'x'` 写入 `results.json`（避免中途异常留下空文件，并拒绝覆盖既有报告或写入符号链接目录）。
- [.ruff.toml](.ruff.toml)：本目录独立 Ruff 校验配置。

## 运行命令

在本节目录（`wiki/08-quantization/03-weight-only-quantization-gptq-awq`）下执行：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 <python> -O -m unittest discover -s code -p 'test_*.py' -v
<ruff> check --no-cache code
<ruff> format --no-cache --check code
<mypy> --strict --cache-dir=/dev/null code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/w4a16-gptq-awq-run
```

> 说明：`<python>`、`<ruff>`、`<mypy>` 替换为本地环境可执行路径（本篇核验使用 `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/` 下的对应二进制）。`run_answers.py` 若目标目录已存在 `results.json` 会抛出 `FileExistsError`，若 `--output-dir` 为符号链接会抛出 `ValueError`。

## 练习一契约：小规模精确 GPTQ

实现 `exercise_one_gptq(weight, calibration_x, config=None) -> GPTQResult`（参考实现为 `answers.gptq_quantize_layer`）：

- **输入**：浮点权重 `weight`（shape `(d_row, d_col)`）、校准输入激活 `calibration_x`（shape `(d_col, N)`）、配置对象 `GPTQConfig(bits=4, group_size=128, symmetric=True, damping_ratio=0.01, block_size=128, actorder=False, static_groups=False)`。
- **数学要求**：
  1. 构造经验 Hessian $H = \frac{2}{N} X X^\top$；保留原始对角线用于 `actorder` 排序（确保 `diag(H) <= 0` 的死通道排在最后）及活跃通道阻尼均值计算（全死通道退化为均值 `1.0`），随后再把死通道对角线置为 `1.0` 并置零对应权重列。
  2. 通过 Cholesky 分解得到 $U = \operatorname{Cholesky}(H_{\text{damped}}^{-1})^\top$，在延迟分块循环内执行误差补偿；当动态分组跨过延迟块右边界 `i2` 时，必须把块内待冲刷更新计入组参数拟合，确保对任意 `block_size >= 1` 均与逐步显式 Schur 补 OBQ 数值一致（最大误差 `< 1e-10`）。
  3. 正确返回 `GPTQResult`，包含反量化后权重 `q_weight`、每组 `scales`/`zero_points`、`g_idx`（`actorder=True` 且 `static_groups=False` 时非连续；`static_groups=True` 时连续）、GPTQ 输出 MSE 与 RTN 基线 MSE。

## 练习二契约：AWQ 通道缩放搜索与 W4A16 Roofline 拐点分析

实现 `exercise_two_awq(weight, calibration_x, config=None) -> AWQResult`（参考实现 `answers.awq_search_scales`）与 `exercise_two_roofline(hardware, in_features, out_features, batch_tokens_list, layout=None) -> RooflineReport`（参考实现 `answers.analyze_w4a16_roofline`）：

- **AWQ 部分**：接受 `AWQConfig(bits=4, group_size=128, symmetric=False, grid_size=20)`，统计 $s_X = \operatorname{mean}(|X|)$，在 $\alpha \in [0, 1]$ 上做 `grid_size + 1` 点网格搜索，用防溢出的 `sqrt(max(s)) * sqrt(min(s))` 归一化缩放向量，返回最优 $\alpha^*$、每通道缩放向量、有效反量化权重、网格历史，以及显著通道的相对缩放倍数、组步长膨胀比 $\Delta' / \Delta$ 与预测误差比 $\Delta' / (\Delta \cdot s)$。
- **Roofline 部分**：接受 `HardwareSpec` 与 `W4A16Layout`，以十进制速率（`1 TFLOP/s = 10^12 FLOP/s`，`1 GB/s = 10^9 byte/s`）精确计入每参数权重字节 $b_W = \frac{b}{8} + \frac{s_{\text{bytes}} + z_{\text{bytes}}}{g}$ 以及 FP16 激活读写 $2M(K+N)$，求解析拐点 $M^*_{\text{fp16}}$、$M^*_{\text{w4a16}}$、仅在 `dequant_compute_overhead > 0` 且 `b_W < 2.0` 时的性能反转点 $M_{\text{cross}}$，并输出各 batch 的算术强度、时间下界、受限区间与理论加速比。

## 证据边界

本目录所有量化误差对比来自 CPU 上的合成矩阵与 `float64` 假量化（fake quantization），用于精确验证算法数学机制；Roofline 输出为理想下界解析估算，不能直接等同于真实 GPU 上 Marlin／AWQ CUDA kernel 的端到端实测吞吐。完整验证输出保存在 [results.json](../evidence/runs/cpu/results.json)、[unittest.txt](../evidence/runs/unittest.txt)、[unittest-optimized.txt](../evidence/runs/unittest-optimized.txt) 与 [mypy.txt](../evidence/runs/mypy.txt)。
