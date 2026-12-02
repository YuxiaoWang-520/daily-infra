# 第 12.03 节代码练习与运行指南

本目录包含第 12.03 节《大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？》的两道 CPU 可运行代码练习、完整参考实现、单元测试与结果导出脚本。全部代码仅使用 Python 标准库（`math`、`dataclasses`、`typing`、`json`、`os`、`unittest` 等），无需 GPU 或任何第三方依赖。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| [`.ruff.toml`](.ruff.toml) | 本节 Ruff 代码规范配置（启用 `E`、`F`、`I`、`UP`、`B`、`SIM`、`S`、`C90`、`PLR`，圈复杂度上限 `10`） |
| [`exercises.py`](exercises.py) | 练习起始模板：包含全部公共不可变配置类（`EttrSpec`、`LifecycleSimSpec`、`HotSparePoolSpec`、`ArchitectureCompareSpec`）、结果数据类、`TypedDict`、`ArchitectureName` 与 7 个待实现函数签名 |
| [`answers.py`](answers.py) | 完整参考实现：包含无量纲精确连续时间泊松更新 ETTR、Young-Daly 间隔求解、52 位开区间 SplitMix64 离散事件 Monte Carlo 仿真、Erlang-B 热备池优化与到达率加权生灭过程多规模架构对比 |
| [`test_answers.py`](test_answers.py) | 单元测试套件：验证导出与签名一致、闭式解与壁钟分解恒等式、极小／极大尺度数值稳定性、Monte Carlo 收敛、Erlang-B 单峰最优解、多规模排序、非整除余数拒绝及 `dir_fd` 原子发布安全边界 |
| [`run_answers.py`](run_answers.py) | TOCTOU 防护原子防覆盖导出脚本：逐段 `O_DIRECTORY|O_NOFOLLOW` 校验并固定 `dir_fd`，经 `O_EXCL|O_NOFOLLOW` 临时文件 + `os.fsync` + `os.link` + 父目录 `os.fsync` 发布 JSON 报告 |

## 运行与验收命令

在仓库根目录执行（使用隔离环境且不写入字节码与缓存）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
RUFF=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff
MYPY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/code

# 1. 单元测试（普通模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" -O -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v

# 2. 导出最新 CPU 实验结果（不覆盖已有文件，逐段防符号链接逃逸）
PYTHONDONTWRITEBYTECODE=1 "$PY" "$CODE_DIR/run_answers.py" \
  --output-dir "$(mktemp -d)/sec1203-cpu-check"

# 3. 严格静态类型检查、安全扫描、复杂度／重构检查与格式检查
"$MYPY" --strict --cache-dir=/dev/null "$CODE_DIR"
"$RUFF" check --no-cache --config "$CODE_DIR/.ruff.toml" "$CODE_DIR"
"$RUFF" check --no-cache --select S "$CODE_DIR"
"$RUFF" check --no-cache --select C90,PLR "$CODE_DIR"
"$RUFF" format --check --no-cache "$CODE_DIR"
```

> 提示：本节归档的原始执行日志与 JSON 结果位于 [`../evidence/runs/`](../evidence/runs/)。
