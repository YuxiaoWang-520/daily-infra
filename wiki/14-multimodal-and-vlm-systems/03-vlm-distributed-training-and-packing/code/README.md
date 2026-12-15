# 第 14 章 `14.03` 代码练习与参考实现

本目录提供与正文配套的可在普通 CPU 环境直接运行的 PyTorch／Python 练习骨架、完整参考答案、CLI 数值验证脚本与单元测试，对应主题为**多模态 VLM 分布式训练中的冻结感知流水线切分、DP/1F1B 负载均衡、双空间变长 Packing（`cu_seqlens`）以及异构资源编排与部分参与梯度同步**。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 供读者自测的练习骨架（包含不可变数据结构定义与待实现函数签名） |
| [answers.py](answers.py) | 完整参考实现（含 Cornstarch 冻结感知 PP DP 切分、LPT DP 平衡与 1F1B 排空排序、双空间 `cu_seqlens` 打包截断、DistTrain 异构配比求解及多 rank PyTorch 梯度同步仿真） |
| [run_answers.py](run_answers.py) | CLI 演示脚本，输出实算结果并写入 JSON 证据文件 |
| [test_answers.py](test_answers.py) | 覆盖正常路径、等式守恒、死锁／缩放漂移回归与边界异常的 `unittest` 用例 |
| [.ruff.toml](.ruff.toml) | Ruff 代码规范与 import 排序配置 |

## 运行命令

在仓库根目录或本节目录执行（推荐先进入本节目录，使用带 PyTorch 2.x 的 Python 环境）：

```bash
cd wiki/14-multimodal-and-vlm-systems/03-vlm-distributed-training-and-packing

# 1. 运行单元测试（含 -O 优化断言模式）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v

# 2. 运行 CLI 数值演示并导出 JSON
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu

# 3. 静态代码与类型检查
ruff check --no-cache code
ruff format --no-cache --check code
mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code
```
