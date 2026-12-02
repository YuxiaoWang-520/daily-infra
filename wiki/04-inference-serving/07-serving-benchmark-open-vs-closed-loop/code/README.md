# 04.07 代码练习说明

本目录包含 `04.07` 节的两道 CPU 可运行代码练习、起始代码、完整参考实现、验收脚本与单元测试，仅依赖 Python 3.12 标准库，无需 GPU 或安装额外第三方包。

## 目录结构

- `exercises.py`：两道练习的数据结构定义与待实现函数骨架。
- `answers.py`：两道练习的完整参考实现（供完成后对照）。
- `run_answers.py`：运行本文全部教学对照实验与容量规划场景，并将 JSON 与文本报告写入指定目录。
- `test_answers.py`：覆盖手算反例、Little's Law 恒等式、突发性方差效应、TPOT 掩盖 ITL 尖峰与副本数求解的单元测试套件。

## 练习一：开环与闭环离散事件仿真器（复现协调遗漏与验证 Little's Law）

### 目标

用离散事件仿真对比**开环到达（Open-Loop）**与**闭环并发（Closed-Loop）**在同一推理服务遇到周期性或单次卡顿时的延迟与吞吐表现，并验证有限时间窗下的 Little's Law（$L = \lambda W$）以及 Gamma 到达突发性（`burstiness`）对尾延迟的放大效应。

### 输入与接口

在 `exercises.py` 中实现：

1. `advance_with_stalls(start_s, work_s, stalls)`：在给定全局停顿窗口列表 `stalls`（互不重叠的 `(stall_start_s, stall_end_s)` 升序元组）下，计算从 `start_s` 开始需要 `work_s` 秒有效服务时间时的完成时刻。
2. `simulate_open_loop(server, workload, stalls=())`：
   - 按 `workload.request_rate` 与 `workload.burstiness` 生成独立到达时间表（`burstiness == 1.0` 为泊松过程，$0 < \text{burstiness} < 1$ 为更突发的 Gamma 分布，`burstiness == inf` 为等间隔到达；也可直接传入固定到达时刻序列 `custom_arrivals_s`）。
   - 若 `workload.max_concurrency` 非空，模拟类似 `vllm/benchmarks/serve.py` 中 `asyncio.Semaphore(max_concurrency)` 的客户端并发闸门，分别记录用户侧真实端到端等待（含 `client_queue_ms`）与仅统计发包后的 `in_flight_e2el_ms`／`in_flight_ttft_ms`。
3. `simulate_closed_loop(server, num_requests, concurrency, think_time_s=0.0, stalls=())`：
   - 维护 `concurrency` 个闭环协程；每个协程必须等上一条请求完成并经过 `think_time_s` 后才发送下一条请求。
4. `summarize_simulation(records, window_start_s=None, window_end_s=None)`：
   - 计算吞吐率（`req/s`）、TTFT／TPOT／ITL／E2EL 与 `in_flight_e2el` 的均值、P50、P95、P99、最大值；
   - 通过扫描事件时间轴直接积分计算时间平均在途请求数 $L_{\text{time-avg}} = \frac{1}{T}\int N(t)\,dt$，并对比 $\lambda \bar{W}$ 给出相对误差。

### 验收条件

- 在 4 槽位、单请求 400 ms（标称容量 `10 req/s`）服务遇到每 2.5 s 一次的 200 ms 停顿时，闭环 `concurrency=4` 报告的 P99 E2EL 仅为 `600 ms`，而开环泊松 $\lambda = 9\text{ req/s}$ 的 P99 E2EL 飙升至数秒。
- 全清空窗口（系统起点与终点均为空）下，$L_{\text{time-avg}}$ 与 $\lambda \bar{W}$ 相对误差小于 $10^{-11}$。
- 相同平均到达率 $\lambda$ 下，`burstiness = 0.25` 的 P99 显著高于 `burstiness = 1.0`，而 `burstiness = 1.0` 高于 `burstiness = inf`。
- 对非法参数（非正速率、非正并发度、重叠或非法停顿区间、负思考时间等）显式抛出 `ValueError`（不依赖 `assert`，以便在 `python -O` 下保持一致）。

## 练习二：SLO Goodput 评估、隐藏 ITL 卡顿检测与最小副本数规划

### 目标

建立从压测 trace 到集群容量规划的完整度量链路：区分原始饱和吞吐、请求级 SLO Goodput 与严格 token 级 ITL Goodput，识别被 TPOT 均值掩盖的长尾卡顿，并在连续批处理（Continuous Batching + Chunked Prefill）仿真模型上求解目标峰值 QPS 所需的最小副本数。

### 输入与接口

在 `exercises.py` 中实现：

1. `evaluate_goodput(records, slo, duration_s=None)`：
   - 计算原始请求吞吐（`req/s`）与原始输出 token 吞吐（`tok/s`）；
   - 按与 vLLM 一致的口径计算逐请求 TPOT：当 `output_tokens > 1` 时为 `(e2el_ms - ttft_ms) / (output_tokens - 1)`，否则为 `0.0`；
   - 分别计算请求级达标集合（`ttft_ms <= max_ttft_ms`、`tpot_ms <= max_tpot_ms` 及可选 `e2el_ms <= max_e2el_ms`）与严格 token 级达标集合（叠加 `max(itl_ms) <= max_itl_ms`），输出两套达标率与 Goodput；
   - 显式收集 `masked_by_tpot_request_ids`：通过请求级 TPOT 门禁但存在单步 ITL 超过 `max_itl_ms` 的请求编号。
2. `simulate_continuous_batching_replica(model, arrival_rate_rps, num_requests, ...)`：
   - 模拟单副本逐轮连续批处理与分块 Prefill（每轮受 `max_batch_requests` 与 `max_tokens_per_step` 约束，支持配置 `prefix_cache_hit_ratio` 以对照前缀缓存污染），在裁去 `warmup_requests` 与 `cooldown_requests` 后返回稳态 `RequestTraceRecord` 序列与窗口时长。
3. `plan_replica_capacity(model, slo, candidate_rates_rps, target_peak_qps, headroom_ratio=0.20, ...)`：
   - 扫描不同开环到达率，分别找出“原始最大吞吐”“满足请求级 SLO 达标率的最大 Goodput”与“满足严格 ITL SLO 达标率的最大 Goodput”；
   - 按 $R = \lceil \lambda_{\text{peak}} / (\lambda_{\text{cap}} \cdot (1 - h)) \rceil$ 分别计算基于原始吞吐的激进副本数与基于 SLO Goodput 的安全副本数，报告低估缺口。

### 验收条件

- 对一条生成 500 个 token、常规步长 20 ms 但中间包含一次 2000 ms 卡顿的请求：计算得 `TPOT ≈ 23.97 ms`（通过 `50 ms` TPOT 门禁），但 `max_itl_ms = 2000 ms`（违反 `200 ms` ITL 门禁），必须被准确归入 `masked_by_tpot_request_ids`。
- 在连续批处理副本扫描中，基于原始饱和吞吐算出的副本数严格小于基于开环 SLO Goodput 算出的安全副本数；若目标 SLO 在全部候选速率下都无法满足，返回 `None` 或显式标明不可达而不静默除零。

## 运行与测试命令

在章节目录 `wiki/04-inference-serving/07-serving-benchmark-open-vs-closed-loop/` 下执行：

```bash
# 运行全部单元测试（常规模式与 -O 模式）
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s code -p "test_*.py" -v
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s code -p "test_*.py" -v

# 运行全部教学实验并生成证据文件
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir evidence/runs/cpu

# 代码风格、格式与严格静态类型检查
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null code
```
