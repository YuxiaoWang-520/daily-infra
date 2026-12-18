# 03.04 代码练习与验证说明

本目录包含 `03.04`（`torch.compile` Symbolic Shapes、Inductor 融合调度、Triton 符号索引与 CUDAGraphTrees）的 CPU 可运行练习、参考实现、实机 PyTorch 2.15.0 探针与单元测试。

## 文件清单

- `exercises.py`：数据结构定义与练习一、练习二起始模板。
- `answers.py`：完整参考实现（含 Symbolic Shapes 缓存与 `0/1` 特化模型、unbacked `SymInt` 求值边界模型、真实 PyTorch 2.15.0 `torch.compile` / `inductor` 探针、Inductor `Scheduler` 融合与 `ModularIndexing` 下降模型、CUDAGraphTrees 状态机与私有池生命周期模拟器）。
- `run_answers.py`：命令行运行与 JSON 结果导出脚本（安全写入至 `evidence/runs/cpu/results.json`）。
- `test_answers.py`：覆盖边界条件、异常输入、真实 PyTorch 2.15.0 对照与符号链接防护的单元测试集。

## 运行与验收命令

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```
