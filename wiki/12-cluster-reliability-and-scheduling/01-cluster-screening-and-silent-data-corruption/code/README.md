# 第 12.01 节配套代码说明

本目录包含第 `12.01` 节《万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？》的两道可运行 CPU 练习（依赖 PyTorch CPU 与 Python 标准库）、完整参考答案、内核锚定 `dir_fd` 崩溃原子化结果导出脚本与单元测试套件。

## 文件清单

- `exercises.py`：面向读者的起始脚手架及全部公开数据类、常量、`Literal` 与 `TypedDict` 的唯一事实源（`answers.py` 直接导入并重导出，确保跨模块 `isinstance` 与类对象同一性），核心求解逻辑以 `NotImplementedError` 留空。
- `answers.py`：完整参考实现，全部公开与辅助函数均 `<= 50` 行且圈复杂度 `<= 10`，包含：
  - **练习一**：BF16／FP32 比特级故障注入 `inject_gemm_sdc_fault`、FP64 累加与 Higham 逐索引容差标定的 Huang–Abraham 行列校验和检测 `run_gemm_abft_check`、单点故障坐标定位与在线误差估计 `locate_single_sdc_fault`，以及跨多卡确定性 SHA-256 比特级多数表决 `run_cross_gpu_majority_screen`（全程包裹 `torch.no_grad()`，含跨轮次共识不变性校验）。
  - **练习二**：高精度集群污染概率 `compute_fleet_contamination_probability`（`expm1`/`log1p` 数值稳定计算）、四阶段集群筛选漏斗与 GPU-hour 经济学模拟器 `evaluate_screening_funnel`（严格跟踪实测节点／实测卡分母并告警局部覆盖外推陷阱），以及对齐 `NVIDIA/nccl` `v2.32.7-1` `diagnostics_xid.cc` 的四级节点遥测分诊引擎 `triage_node_health_report`。
- `run_answers.py`：运行两道练习并崩溃原子写入 `results.json`（拒绝空白／NUL 路径、`..` 穿越与用户可控软链接，按路径分段校验并通过内核锚定 `dir_fd` 执行 `O_CREAT|O_EXCL|O_NOFOLLOW` 独占临时文件、`os.fsync`、`os.link` 原子发布与目录 `os.fsync`，`allow_nan=False`）。
- `test_answers.py`：共 `15` 项单元测试，覆盖 API 签名与共享符号 `assertIs` 一致性、BF16 单比特翻转爆炸半径、手算 4×4 ABFT 精准定位与修复、64×64 多场景分类（含 `"NaN"` 如实序列化）与宽矩形高相消 FP32 零误报、`saved_tensors_hooks` 零保存张量、`locate_single_sdc_fault` 多边界、多数表决平票／全分歧／跨步漂移拒绝、万卡污染概率与 `0.2+0.8==1.0`／`duration==0` 边界、单触发隔离分诊与 `0.90` 边界、严格输入校验（含 `-O` 模式）以及 CLI 空白／文件／软链接安全拒绝。
- `.ruff.toml`：本节代码 lint（含 `E/F/I/UP/B/SIM/S/C90/PLR` 全量规则、`C90 <= 10`，且不再豁免 `S101`）与 import 排序配置。

## 运行命令

在 `wiki/12-cluster-reliability-and-scheduling/01-cluster-screening-and-silent-data-corruption/` 目录下执行：

```bash
# 1. 运行单元测试（标准模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v

# 2. 导出 CPU 实验结果（目标目录中不得已有 results.json，且路径不含空白、.. 或软链接）
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu-local-check

# 3. 静态检查、安全规则、复杂度与重构检查、格式检查与严格类型检查
ruff check --no-cache --config code/.ruff.toml code
ruff check --no-cache --config code/.ruff.toml --select S code
ruff check --no-cache --config code/.ruff.toml --select C90,PLR code
ruff format --no-cache --check code
mypy --strict --cache-dir=/dev/null code
```
