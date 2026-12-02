# 第 11.01 节代码练习说明

本目录包含第 11.01 节《Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？》的两道纯 CPU 教学与分析练习（仅依赖 Python 标准库，无需 GPU）：

- [`exercises.py`](exercises.py)：题目脚手架与完整类型签名／数据类定义。
- [`answers.py`](answers.py)：两道练习的完整参考实现（练习一：Block-SPMD 2D 指针／掩码／L2 Swizzling 与 TTGIR `#ttg.blocked` 合并访存模拟器；练习二：Triton JIT 特化缓存键与 SM 资源占用率分析器）。
- [`test_answers.py`](test_answers.py)：覆盖接口一致性、数值正确性、越界捕获、边界校验与 CLI 安全的单元测试。
- [`run_answers.py`](run_answers.py)：以原子无覆盖方式导出完整 CPU 实验结果至 JSON。

## 运行与校验命令

在仓库根目录执行（使用 `ai-infra` 环境并禁止生成字节码缓存）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover \
  -s wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code \
  -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover \
  -s wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code \
  -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null \
  wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache \
  wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select S \
  wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select C90,PLR \
  wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check --no-cache \
  wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code
```
