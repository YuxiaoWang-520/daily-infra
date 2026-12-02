# 第 10.03 节代码练习说明

本目录归档第 `10.03` 节（训练到 Rollout 的分片权重同步与重分片）的两道 CPU 可运行练习、参考实现、单元测试及结果导出脚本。

## 文件清单

- [exercises.py](exercises.py)：题目数据结构（含 `QkvHeadSpec`、`TransformerSpec`、`ParallelConfig`、`SyncHardwareProfile`、封闭 `Literal` 域与 `TypedDict` 报告结构）及函数接口定义（含 `NotImplementedError` 起始框架）。
- [answers.py](answers.py)：完整参考实现（含练习一的任意 `(TP_train, PP_train, FSDP_train) -> (TP_rollout, PP_rollout=1)` 原始位精确重分片、输入分片形状校验、Megatron GQA／MQA `linear_qkv` 反交错转换与跨 Rank 流量精算，以及练习二的 70B 分桶流水线显存与延迟分析模型）。
- [test_answers.py](test_answers.py)：13 项单元测试（覆盖多组并行度矩阵与不可整除 `2 -> 3`／单卡 `W=1` 的 BF16 原始位精确还原、GQA／MQA 与 TP 分片 `linear_qkv` 端到端链路、静默广播拦截、非有限浮点与非法模式校验，以及 CLI 原子写入／防覆盖／防路径遍历与防符号链接保护）。
- [run_answers.py](run_answers.py)：在内存中完成全部计算与严格 JSON（`allow_nan=False`）序列化后，通过同目录 `O_CREAT | O_EXCL | O_NOFOLLOW` 临时文件写入 + `fsync` + `os.link` 原子独占发布 `results.json`（拒绝覆盖已有文件、`..` 遍历及符号链接目录／目标）。
- [.ruff.toml](.ruff.toml)：本目录 Ruff 代码规范配置。

## 运行环境与验证命令

所有验证均在 CPU 环境使用仓库既有 Python 环境完成，无需 GPU：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
RUFF=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff
MYPY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy

# 1. 代码风格与静态类型检查
$RUFF check code
$RUFF format --check code
$MYPY --strict code

# 2. 单元测试（常规模式与 -O 去断言优化模式）
PYTHONDONTWRITEBYTECODE=1 $PY -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 $PY -O -m unittest discover -s code -p 'test_*.py' -v

# 3. 导出新实验结果（目标目录中若已存在 results.json 会拒绝覆盖）
PYTHONDONTWRITEBYTECODE=1 $PY code/run_answers.py --output-dir /tmp/sec10_03_cpu_run
```

已归档的原始运行输出见 [../evidence/runs/cpu/results.json](../evidence/runs/cpu/results.json)。
