# 第 12.04 节配套代码说明

本目录包含第 `12.04` 节《多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？》的两道纯 Python 标准库可运行 CPU 练习、完整参考答案、原子化实验导出脚本与单元测试套件。

## 文件清单

- `exercises.py`：面向读者的起始脚手架，承载本节全部权威共享数据类（含 `SkewedWorkloadSpec`）、类型别名与 `TypedDict` 契约，核心求解逻辑以 `NotImplementedError` 留空。
- `answers.py`：完整参考实现（直接导入并复导出 `exercises.py` 的共享类型，确保 `isinstance`／类身份一致），包含：
  - **练习一（离散事件多副本 KV 感知路由与热点溢出仿真）**：`build_skewed_rag_workload`（确定性平滑 Zipf-1 冷租户分发）、`simulate_cluster_routing`（严格按 `arrival_ms` 推进离散时钟、只读投影等待队列、引用计数固定与叶先于根 LRU 淘汰）、`compare_routing_policies`，量化对照 `round_robin`、`least_kv_loaded`、`strict_prefix_hash` 与 `kv_aware_load_balanced` 四种策略。
  - **练习二（冷启动解剖、24 小时自动扩缩容控制环路与单百万 Token 成本模型）**：`compute_cold_start_latency`、`diurnal_qps_at`、`simulate_autoscaling_diurnal`（区间终点动作计时、兼容非整除步长、完整计费冷启动与排水 GPU-时）、`compute_cost_per_million_tokens`。
- `run_answers.py`：运行两道练习并原子写入 `results.json`（拒绝空路径／NUL／`..`，逐段 `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` 防 TOCTOU 创建目录，`os.lstat` 防已有文件与悬空符号链接覆盖，`0o644` 独占临时文件 + `os.fsync(fd)` + `os.link` + `os.fsync(dir_fd)` + `os.unlink` + `os.fsync(dir_fd)`，`allow_nan=False`）。
- `test_answers.py`：21 项单元测试，覆盖类身份／签名一致与全部 9 个存根、严格运行期输入校验、60 并发真排队深度 `59`、双副本交替长短并发 `(6, 6)` 均衡、叶先于根淘汰、无 `gcd` 饥饿 Zipf 分发、精确冷启动／排水 GPU-时守恒、非整除步长与 CLI 子进程安全边界。
- `.ruff.toml`：启用 `E`、`F`、`I`、`UP`、`B`、`SIM`、`S`、`C90`（`max-complexity = 10`）与 `PLR`。

## 运行命令

在仓库根目录执行：

```bash
# 1. 静态代码、安全与复杂度检查
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select S wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache --select C90,PLR wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --no-incremental --cache-dir=/dev/null --strict wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code

# 2. 运行单元测试（常规与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code -p 'test_*.py' -v

# 3. 原子导出 CPU 实验结果（目标目录不得已有 results.json）
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code/run_answers.py --output-dir wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/evidence/runs/cpu
```
