# 第 14 章 `14.04` 代码练习与参考实现

本目录提供与正文配套的可在普通 CPU 环境直接运行的 Python 练习骨架、完整参考答案、CLI 数值验证脚本与单元测试，对应主题为**多模态推理服务的图像／视频解码内存门控与 GPU 预留、P0/P1 镜像处理器缓存漂移自愈、编码器预算准入调度与六段式 TTFT 瓶颈诊断**。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 供读者自测的练习骨架（包含不可变数据结构定义与待实现函数签名） |
| [answers.py](answers.py) | 完整参考实现（媒体解码门控与 NVDEC 预留、ShmTensorArena 流量建模、P0/P1 LRU 漂移批量恢复、EncoderCacheManager 准入规划、TTFT 六段诊断） |
| [run_answers.py](run_answers.py) | CLI 演示脚本，输出实算结果并写入 JSON 证据文件 |
| [test_answers.py](test_answers.py) | 覆盖正常路径、边界约束、漂移单轮自愈与异常输入的 `unittest` 用例 |
| [.ruff.toml](.ruff.toml) | Ruff 代码规范与 import 排序配置 |

## 运行命令

在仓库根目录或本节目录执行：

```bash
cd wiki/14-multimodal-and-vlm-systems/04-vlm-serving-media-io-and-oom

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
