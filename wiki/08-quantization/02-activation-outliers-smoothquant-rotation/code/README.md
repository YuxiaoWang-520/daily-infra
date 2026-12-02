# 代码练习：激活离群值、SmoothQuant 与 Hadamard 旋转变换

本目录提供不依赖 GPU、基于 NumPy 与 Python 标准库的参考实现与单元测试，覆盖 SmoothQuant 离线融合与随机化 Hadamard 旋转变换的数学等价性、RMSNorm 交换律与低比特量化误差对照。

## 文件说明

- [exercises.py](exercises.py)：两道起始题 stub（保留 `NotImplementedError` 供读者实现）。
- [answers.py](answers.py)：完整参考实现，采用行主序线性层约定 `Y = X @ W`（`X: (M, K)`、`W: (K, N)`）。
- [test_answers.py](test_answers.py)：单元测试套件（全部使用 `unittest.TestCase` 断言，普通模式与 `-O` 优化模式结果一致）。
- [run_answers.py](run_answers.py)：导出结构化 CPU 实验报告 `results.json`，拒绝覆盖已有输出文件。
- [.ruff.toml](.ruff.toml)：本目录 Ruff 静态检查与 import 排序规则。

## 运行命令

在本小节目录（`wiki/08-quantization/02-activation-outliers-smoothquant-rotation/`）下运行：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -W error -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -W error -m unittest discover -s code -p 'test_*.py' -v
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check --no-cache code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --cache-dir=/dev/null code
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir /tmp/sec0802-cpu-run
```

## 练习一契约：SmoothQuant 通道缩放与离线融合

实现 `exercise_one_smoothquant(h_raw, norm_gamma, weight, alpha=0.5, eps=1e-5, norm_eps=1e-6)`：
- 输入 `h_raw: (M, K)`、`norm_gamma: (K,)`、`weight: (K, N)`，均需为有限浮点数组；`alpha` 须在 `[0.0, 1.0]`，`eps > 0`、`norm_eps > 0`。
- 计算激活 $X = \operatorname{RMSNorm}(h_{\text{raw}}; \gamma)$ 与逐通道迁移因子 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$（分母与分子均以 `eps` 做下界保护）。
- 将 $s^{-1}$ 离线融合进 $\gamma' = \gamma / s$，将 $s$ 离线融合进 $W' = \operatorname{diag}(s) W$，验证量化前浮点等价误差 `max_abs_fp_diff < 1e-12`。
- 使用逐 token 激活对称 INT8、逐输出通道权重对称 INT8 的整数 GEMM 模拟，对比未平滑（`naive_w8a8_mse`）与平滑后（`smooth_w8a8_mse`）的输出均方误差。

## 练习二契约：快速 Walsh-Hadamard 变换、随机化旋转与 RMSNorm 交换律

实现 `exercise_two_hadamard_rotation(h_raw, norm_gamma, weight, signs, bits=4, norm_eps=1e-6)`：
- 要求最后一维 $K$ 为 2 的正整数幂；`signs` 为长度为 $K$、取值严格属于 $\{-1, +1\}$ 的随机符号向量；`bits` 为 `[2, 8]` 整数（默认 `4`）。
- 实现 $O(K \log K)$ 蝶形快速 Walsh-Hadamard 变换 `fwht(x, normalize=True)`，构造右乘正交旋转 $R = \operatorname{diag}(\text{signs}) H_K$，使得激活变换为 $X R = (X \odot \text{signs}) H_K$，权重变换为 $W_{\text{rot}} = R^\top W = H_K (\operatorname{diag}(\text{signs}) W)$。
- 先把 $\gamma$ 离线融合进 $W_{\gamma} = \operatorname{diag}(\gamma) W$，再验证无缩放 RMSNorm 满足交换律 $\operatorname{RMSNorm}_0(h R) = \operatorname{RMSNorm}_0(h) R$（`rmsnorm_commutation_max_diff < 1e-12`），以及旋转后线性层浮点等价（`linear_equiv_max_diff < 1e-11`）。
- 量化对比旋转前后的峰值均方根比（crest factor，其中 `crest_before`／`crest_after` 均以离线吸收 $\gamma$ 后的无缩放激活 $x_{\text{unit}} = \operatorname{RMSNorm}_0(h_{\text{raw}})$ 为基准，以单纯隔离旋转变换对波峰因子的压缩效果）与 INT4／INT8 整数 GEMM 输出 MSE。

## 边界说明

- 本目录为 CPU 双精度／整数模拟实验，用于验证数学等价性、波峰因子压缩与量化误差趋势；不替代真实 GPU Tensor Core（如 CUTLASS INT8 / `hadacore` FP16/BF16 kernel）的吞吐、延迟或真实大模型困惑度（PPL）评测。
- 实测报告与命令日志归档于 [results.json](../evidence/runs/cpu/results.json)、[unittest.txt](../evidence/runs/unittest.txt) 与 [unittest-optimized.txt](../evidence/runs/unittest-optimized.txt)。
