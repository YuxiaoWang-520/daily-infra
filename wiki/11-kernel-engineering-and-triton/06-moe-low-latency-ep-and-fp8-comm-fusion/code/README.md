# 第 11.06 节代码练习与验证

本目录包含第 11.06 节（MoE 专家并行低延迟 Dispatch/Combine 与 FP8 块级缩放融合）的 CPU 可执行练习模板、参考实现、单元测试与实时 PyTorch CPU 探针脚本。

## 文件清单

- [exercises.py](exercises.py)：练习一（`quantize_row_fp8_blockwise`、`compute_token_layout`、`plan_recv_sf_layout`）与练习二（`compare_combine_reduction_paths`、`estimate_ep_sms_and_qps`、`compare_wire_latencies`）的强类型数据契约与起始函数框架。
- [answers.py](answers.py)：两道练习的完整参考实现、IBGDA 负编码计数器编解码及本机 PyTorch CPU FP8 探针 `run_pytorch_cpu_probe()`。
- [run_answers.py](run_answers.py)：CLI 导出脚本，输出核验摘要与 JSON 结果（带符号链接与原子写入防护）。
- [test_answers.py](test_answers.py)：覆盖 `1×128` FP8 E4M3FN 块级量化与 `UE8M0x4` 打包、`TokenLayout` 对齐、TMA 列优先缩放步长、IBGDA 负计数、Combine 双路径精度、SM/QP 解析估算及安全边界的单元测试。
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
