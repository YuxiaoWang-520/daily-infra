# 第 10.02 节代码练习说明

本目录包含第 `10.02` 节《RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？》的两道纯 Python 标准库代码练习、完整参考实现、双模式单元测试与结果导出脚本。

## 文件清单

- `exercises.py`：两道练习的数据结构定义、参数校验与待实现函数签名。
- `answers.py`：完整参考实现与标准实验套件（`run_exercise1_suite`、`run_exercise2_suite`）。
- `test_answers.py`：覆盖 HBM／Host DRAM 账本、双路 PCIe 竞争、`sleep(level=1/2)`、两阶段唤醒、Cauchy-Schwarz 分离同步下界、回复长度漂移临界点、`verl` 动态借卡门禁与 CLI 原子写入的单元测试套件。
- `run_answers.py`：命令行导出脚本，先在内存完成全部计算与严格 JSON 序列化，再通过 `open("x")` 原子落盘并拒绝符号链接路径。
- `.ruff.toml`：本目录代码风格与导入顺序检查配置。

## 本地验证命令

在仓库根目录或本小节目录下执行（假设已进入含 `ruff` 与 `mypy` 的 Python 3.12 环境）：

```bash
cd wiki/10-post-training-and-rl-infra/02-colocated-vs-disaggregated-offloading

ruff check --config code/.ruff.toml code
ruff format --config code/.ruff.toml --check code
mypy --strict code
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir /tmp/section-10-02-check
```
