# 第 11.02 节代码练习与验证说明

本目录包含第 11.02 节“非 GEMM 访存密集算子融合（RMSNorm、RoPE、Fused Linear CrossEntropy）”的两道 CPU 可运行练习、完整参考答案、单元测试与原子结果导出脚本。

## 文件清单

- [exercises.py](exercises.py)：练习起步骨架与共享公共契约，统一定义全部常量与配置／输出数据类（`LinearCEOptions`、`RMSNormCostConfig`、`RoPECostConfig`、`LinearCEConfig` 等；练习函数体抛出 `NotImplementedError`）。
- [answers.py](answers.py)：完整参考实现，直接导入并重导出 `exercises.py` 中的共享常量与数据类（100% 单源契约一致）。
  - **练习一**：`fused_residual_rmsnorm_forward` / `fused_residual_rmsnorm_backward`、`build_rope_cos_sin_cache` / `fused_rope_forward` / `fused_rope_backward`、`chunked_fused_linear_cross_entropy`（全程 `torch.no_grad()` 零 autograd 图滞留，保留 FP64 精度，跨张量设备校验）。
  - **练习二**：`analyze_rmsnorm_fusion`、`analyze_rope_fusion`、`analyze_fused_linear_ce_memory_and_traffic`、`sweep_vocab_configs`（精确 dtype 自洽 HBM 字节账本、峰值中间显存与 Roofline 分析模型，标注为 `analytical_model_only`）。
- [test_answers.py](test_answers.py)：23 项单元测试，覆盖独立 4D RoPE 与 Autograd 对齐、`saved_tensors_hooks` 零图滞留、FP16／BF16／FP64 `1e40` 精度、非连续 QKV 与转置权重、全 `ignore_index`、跨设备与 dtype 校验、接口一致性和 `dir_fd` 原子落盘安全性。
- [run_answers.py](run_answers.py)：运行两套实验并通过 `dir_fd`（`O_RDONLY|O_DIRECTORY|O_NOFOLLOW`）+ 同目录临时文件（`O_CREAT|O_EXCL|O_NOFOLLOW`）+ `os.link` + `os.fsync(dir_fd)` 原子写入 `results.json`（拒绝空路径、`..` 穿越、符号链接及覆写）。
- [.ruff.toml](.ruff.toml)：本节独立 Ruff 规则配置（启用 `E`, `F`, `I`, `UP`, `B`, `SIM`, `S`, `C90`, `PLR`, `RUF015`）。

## 运行与验收命令

在仓库根目录执行（使用已安装 PyTorch 的 Python 环境 `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3`）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code -p "test_*.py" -v
```

静态检查、复杂度检查与格式化校验：

```bash
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select S wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select C90,PLR wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check --no-cache wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code
```
