# 第 12.05 节代码练习与运行指南

本目录包含第 12.05 节《训练动态容错与自适应 Checkpoint 节拍协同》的两道 CPU 可运行代码练习、完整参考实现、单元测试与结果导出脚本。全部核心算法仅使用 Python 标准库（Python 3.9+），无需 GPU 即可完整验证；`run_answers.py` 在检测到本地存在 `torch` 时还会额外运行一次 `DefaultStager` + `dcp.async_save` 隔离探针（无 `torch` 时自动降级跳过）。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| [`.ruff.toml`](.ruff.toml) | 本节 Ruff 代码规范配置（启用 `E`、`F`、`I`、`UP`、`B`、`SIM`、`S`、`C90`、`PLR`，圈复杂度上限 `10`） |
| [`exercises.py`](exercises.py) | 练习起始模板：包含不可变配置／状态类（`HazardEstimatorConfig`、`HazardPosteriorState`、`CadenceControllerConfig`、`CadenceState`、`CadenceDecision`、`RegimeSegment`、`ClusterTraceConfig`、`PolicySimResult`）与 8 个待实现函数签名 |
| [`answers.py`](answers.py) | 完整参考实现：包含 Weibull 瞬时风险率、带右删失的折扣 Gamma-Poisson 后验估计、Daly 精确方程求解、非对称安全地板 + 迟滞／驻留门控的自适应节拍控制器、Erlang-B 动态热备定容、30 天非平稳四策略事件仿真及取模相位跳变检测 |
| [`test_answers.py`](test_answers.py) | 单元测试套件：验证 Weibull 三态单调性、右删失衰减、Daly 闭式精度、非对称安全旁路与迟滞／驻留门控、取模相位跳变 vs 单调调度、Erlang-B 单峰定容、30 天壁钟守恒与防覆盖安全导出 |
| [`run_answers.py`](run_answers.py) | TOCTOU 防护原子防覆盖导出脚本（`O_DIRECTORY \| O_NOFOLLOW` 固定 `dir_fd` + `O_EXCL` + `fsync` + `link`），同时在可用时执行 `DefaultStager` CPU 探针 |

## 运行与验收命令

在仓库根目录执行（使用隔离环境且不写入字节码与缓存）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
RUFF=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff
MYPY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/code

# 1. 单元测试（Python 3.12 标准模式、-O 优化模式及系统 Python 3.9）
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" -O -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v

# 2. 导出 CPU 实验与 PyTorch CPU 探针结果（不覆盖已有文件）
PYTHONDONTWRITEBYTECODE=1 "$PY" "$CODE_DIR/run_answers.py" \
  --output-dir "$(mktemp -d)/sec1205-cpu-check"

# 3. 严格静态类型检查、安全扫描、复杂度检查与格式检查
"$MYPY" --strict --cache-dir=/dev/null "$CODE_DIR"
"$RUFF" check --no-cache --config "$CODE_DIR/.ruff.toml" "$CODE_DIR"
"$RUFF" check --no-cache --select S "$CODE_DIR"
"$RUFF" check --no-cache --select C90,PLR "$CODE_DIR"
"$RUFF" format --check --no-cache "$CODE_DIR"
```

> 提示：本节归档的原始执行日志与 JSON 结果位于 [`../evidence/runs/`](../evidence/runs/)。
