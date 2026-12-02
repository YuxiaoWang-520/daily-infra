# 第 10.04 节代码练习说明

本目录包含第 10.04 节的两道纯 Python 标准库 CPU 练习、完整参考答案、导出脚本与单元测试：

- `exercises.py`：题目数据结构、接口签名与起始桩代码（不依赖答案即可理解题意）。
- `answers.py`：两道练习的完整参考实现与基准实验套件（`run_exercise1_suite`、`run_exercise2_suite`）。
- `run_answers.py`：在本地 CPU 上运行实验并将 JSON 结果原子写入指定输出目录（拒绝符号链接与覆盖已有文件）。
- `test_answers.py`：覆盖数值守恒、气泡公式、偏差—方差权衡、边界输入与异常校验的单元测试。

## 运行命令

在仓库根目录或本节目录执行（示例以本节目录为工作目录）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v
ruff check --no-cache code
ruff check --no-cache --select S,C901 code
ruff format --no-cache --check code
mypy --strict --cache-dir=/dev/null code
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir /tmp/sec1004-run
```
