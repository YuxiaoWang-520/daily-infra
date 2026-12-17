# 代码练习说明（04.10：多分支树状投机解码与异步 Agentic 调度扩展）

本目录包含第 4 章第 10 节的两道可执行 CPU 练习、参考答案与单元测试，仅依赖 Python 3.12 标准库，无需 GPU 即可复现实验与全部边界检验。

## 文件清单

| 文件 | 作用 |
| --- | --- |
| [exercises.py](exercises.py) | 练习数据模型与 8 个待实现函数桩（起始模板） |
| [answers.py](answers.py) | 两道练习的完整参考实现 |
| [run_answers.py](run_answers.py) | CLI 验证与实验数据导出脚本（生成 `results.json`） |
| [test_answers.py](test_answers.py) | 单元测试（覆盖树构造、掩码、无损／有偏校验、KV 压缩、Roofline 拐点、抢占卸载边界） |
| [.ruff.toml](.ruff.toml) | Ruff lint 规则配置 |

## 运行与验证命令

在当前目录（或传入绝对路径）执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
ruff check --no-cache --config code/.ruff.toml code
ruff format --no-cache --check code
mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code
```
