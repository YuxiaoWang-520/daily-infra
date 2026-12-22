# 第 11.05 节代码练习与验证

本目录包含第 11.05 节（Triton / CUTLASS Kernel 模板与自动调优深化）的 CPU 可执行练习模板、参考实现、单元测试与实时 PyTorch CPU 探针脚本。

## 文件清单

- [exercises.py](exercises.py)：练习一（`plan_gemm_epilogue_and_backends`）与练习二（`plan_mix_order_reduction`、`prune_gemm_configs`）的强类型数据契约与起始函数框架。
- [answers.py](answers.py)：两道练习的完整参考实现与本机 `PyTorch 2.15.0 CPU` 探针 `run_pytorch_cpu_probe()`。
- [run_answers.py](run_answers.py)：CLI 导出脚本，输出核验摘要与 JSON 结果（带符号链接与原子写入防护）。
- [test_answers.py](test_answers.py)：覆盖 HBM 流量账本、SM90+ EVT 门限、`decompose_k` 拐点、`MixOrderReduction` 准入与 `RSPLIT_SIZE`、以及 NVIDIA/ROCm 多架构配置剪枝与安全边界的单元测试。
- [.ruff.toml](.ruff.toml)：代码规范检查配置。

## 运行命令

```bash
# 运行全部单元测试（普通模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v

# 运行 CLI 导出实验 JSON（含本机 PyTorch CPU 探针）
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu

# 运行代码质量、格式与严格类型检查
ruff check --no-cache --config code/.ruff.toml code
ruff format --no-cache --check code
mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code
```
