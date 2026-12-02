# 第 12.02 节代码练习说明

本目录包含第 12.02 节（训练慢卡 Straggler 检测、NCCL Watchdog 与 Flight Recorder 排障）的两道纯 CPU 练习题、完整参考实现、自动化测试与结果导出脚本，仅依赖 Python 3.12 标准库，无需 GPU。

## 文件清单

| 文件 | 作用 |
| --- | --- |
| [exercises.py](exercises.py) | 共享公有常量、枚举、不可变 dataclass、`TypedDict` 与学员起始脚手架（由 `answers.py` 导入并复导出，保证 100% `isinstance` 兼容与签名一致） |
| [answers.py](answers.py) | 练习一（Flight Recorder Dump 分析器与首报者假象识别）与练习二（慢卡／受害卡分离与同步放大建模）完整参考答案 |
| [test_answers.py](test_answers.py) | `unittest` 验证套件（19 项测试），覆盖 6 种 Hang 形态、严格多数表决平票、缺 Dump 确证优先级、持续／瞬时慢卡、极值放大精度与饱和、边界校验、共享类型互操作与防 TOCTOU 原子落盘保护 |
| [run_answers.py](run_answers.py) | 运行两道题的标准场景，逐级通过 `dir_fd` + `O_NOFOLLOW` + `os.fsync` + `os.link` 原子导出 `results.json`（拒绝覆盖与任意用户符号链接） |
| [.ruff.toml](.ruff.toml) | 代码规范、安全规则（`S`）、圈复杂度上限（`C90 <= 10`）与结构规则（`PLR`）配置 |

## 运行与验收命令

在仓库根目录或本目录下执行（关闭字节码与工具缓存以保持工作区洁净）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
RUFF=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff
MYPY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/02-straggler-detection-nccl-hang-flight-recorder/code

# 1. 单元测试（常规与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" -O -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v

# 2. 严格静态类型检查（零告警）
PYTHONDONTWRITEBYTECODE=1 "$MYPY" --strict --cache-dir=/dev/null "$CODE_DIR"

# 3. 代码风格、安全规则、复杂度与格式检查（零告警）
"$RUFF" check --no-cache --config "$CODE_DIR/.ruff.toml" "$CODE_DIR"
"$RUFF" check --no-cache --select S "$CODE_DIR"
"$RUFF" check --no-cache --select C90,PLR "$CODE_DIR"
"$RUFF" format --check --no-cache "$CODE_DIR"

# 4. 导出新目录的 CPU 实测 JSON（拒绝覆盖已有文件；macOS 下允许系统根级 /tmp -> private/tmp）
PYTHONDONTWRITEBYTECODE=1 "$PY" "$CODE_DIR/run_answers.py" --output-dir /tmp/sec1202_check
```
