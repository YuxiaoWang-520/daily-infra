# 第 12.06 节代码练习与运行指南

本目录包含第 12.06 节《推理集群多租户弹性池与 SLO 混部调度》的两道 CPU 可运行代码练习、完整参考实现、单元测试与可复现仿真导出脚本。全部核心算法仅使用 Python 标准库（Python 3.9+），无需 GPU 即可完整验证。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| [`.ruff.toml`](.ruff.toml) | 本节 Ruff 代码规范配置（启用 `E`、`F`、`I`、`UP`、`B`、`SIM`、`S`、`C90`、`PLR`，圈复杂度上限 `10`） |
| [`exercises.py`](exercises.py) | 练习起始模板：包含不可变配置／状态类（`LatencyModelConfig`、`ActiveRequest`、`PreemptionPlan`、`QuotaPoolState`、`CandidateRequest`、`BiddingConfig`、`ClusterRequestEvent`、`ElasticClusterConfig`、`PolicySimResult`）与 8 个待实现函数签名 |
| [`answers.py`](answers.py) | 完整参考实现：包含上下文感知二次延迟模型、闭式 SLO 令牌预算求解器、前缀淘汰优先级极性归一化、优先级阈值抢占规划（含增量 KV 检查点 vs 全重算损耗）、防挤占硬地板弹性 KV 配额分配、Goodput 边际出价以及多模态四策略集群仿真器 |
| [`test_answers.py`](test_answers.py) | 单元测试套件：验证延迟回归锚点与二次预算边界、vLLM／SGLang 优先级极性归一化、阈值抢占与增量检查点、硬地板弹性配额保护、Goodput 出价单调性、四策略集群仿真排序与防覆盖原子导出 |
| [`run_answers.py`](run_answers.py) | TOCTOU 防护原子防覆盖导出脚本（`O_DIRECTORY \| O_NOFOLLOW` 固定 `dir_fd` + `O_EXCL` + `fsync` + `link`），运行多随机种子四策略仿真并导出 `results.json` |

## 运行与验收命令

在仓库根目录执行（使用隔离环境且不写入字节码与缓存）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
RUFF=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff
MYPY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/06-multi-tenant-elastic-pool-and-slo-scheduling/code

# 1. 单元测试（Python 3.12 标准模式、-O 优化模式及系统 Python 3.9）
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" -O -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v

# 2. 导出 CPU 仿真结果（不覆盖已有文件）
PYTHONDONTWRITEBYTECODE=1 "$PY" "$CODE_DIR/run_answers.py" \
  --output-dir "$(mktemp -d)/sec1206-cpu-check"

# 3. 严格静态类型检查、安全扫描、复杂度检查与格式检查
"$MYPY" --strict --cache-dir=/dev/null "$CODE_DIR"
"$RUFF" check --no-cache --config "$CODE_DIR/.ruff.toml" "$CODE_DIR"
"$RUFF" check --no-cache --select S "$CODE_DIR"
"$RUFF" check --no-cache --select C90,PLR "$CODE_DIR"
"$RUFF" format --check --no-cache "$CODE_DIR"
```

> 提示：本节归档的原始执行日志与 JSON 结果位于 [`../evidence/runs/`](../evidence/runs/)。
