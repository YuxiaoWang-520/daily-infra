# 参考资料与证据

主题：在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？检索与核验时间：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| P1 | 闭环（固定并发、完成触发新请求）与开环（独立到达率）的本质差异，以及闭环对尾延迟与调度评估的系统性误导；半开环（Partly-Open）模型 | Schroeder, Wierman & Harchol-Balter (NSDI '06), *Open Versus Closed: A Cautionary Tale*, pp. 239–252，§1 Figure 1(a)/(b)、§2–6 | [论文笔记](evidence/paper-notes.md) | 经典网络／Web 服务模型；不直接套用其绝对延迟倍率到现代 GPU LLM 引擎 |
| P2 | LLM 在线服务应以同时满足 TTFT 与 TPOT SLO（如 $\ge 90\%$ 达标率）的最大请求速率 **Goodput** 评估，而非原始饱和吞吐 | Zhong et al. (OSDI '24 / arXiv:2401.09670), *DistServe*, §1–3 | [论文笔记](evidence/paper-notes.md) | 论文以 $\ge 90\%$ 达标率界定最大速率；与 vLLM 单次运行的 `good_completed / dur_s` 口径有差异，正文已明确区分 |
| P3 | 压测端在服务变慢时被动降速会跳过最差时段采样，称为协调遗漏（Coordinated Omission） | Gil Tene, *How NOT to Measure Latency*（QCon 演讲）与 HdrHistogram 校正原理 | [论文笔记](evidence/paper-notes.md) | 通用延迟测量方法论；本节通过离散事件仿真定量复现该现象 |
| P4 | Little's Law（$L = \lambda W$）、Pollaczek–Khinchine（M/G/1）与 Kingman 近似（G/G/1）解释 $\rho \to 1$ 排队拐点及 $C_a^2$、$C_s^2$ 方差放大 | Little (1961), *Operations Research* 9(3):383–387, DOI `10.1287/opre.9.3.383`；标准排队论公式 | [论文笔记](evidence/paper-notes.md) | 单服务台理论模型仅提供机制直觉，不直接预测 Continuous Batching 绝对 GPU 延迟 |
| S1 | `vllm bench serve` 默认 `--request-rate inf`；有限速率下用 Gamma 分布 `theta = 1 / (rate * burstiness)` 合成到达流，并对总时长执行 `normalize_factor` 缩放 | [`vllm/benchmarks/serve.py#L455-L570`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L455-L570)、[`#L1820-L1840`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1820-L1840) | [到达与指标节选](evidence/upstream/vllm/serve_arrival_and_metrics.py.txt)、[并发与参数节选](evidence/upstream/vllm/serve_concurrency_and_warmup.py.txt) | 核验的是当日 `origin/main` 固定 commit，不代表所有历史稳定版本默认行为 |
| S2 | `--max-concurrency` 通过 `asyncio.Semaphore` 截留客户端排队（`client_queue_time`）；`output.ttft`／`latency` 从拿锁后发包算起，默认 `--percentile-metrics` 不打印客户端排队；另提供绕过并发上限的 `--probe-request-rate` | [`vllm/benchmarks/serve.py#L1063-L1109`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1063-L1109)、[`#L1426-L1436`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1426-L1436)、[`#L1925-L1944`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1925-L1944) | [并发与参数节选](evidence/upstream/vllm/serve_concurrency_and_warmup.py.txt) | 仅核验 OpenAI 兼容流式客户端路径；多进程或外部网关限流需按相同原理排查 |
| S3 | 客户端按 SSE chunk 到达时间差记录 `ttft` 与 `itl`；`tpot = (latency - ttft) / (output_len - 1)`；`--goodput` 仅支持 `ttft`/`tpot`/`e2el` 且不含 `itl`，`request_goodput = good_completed / dur_s` | [`endpoint_request_func.py#L252-L318`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/lib/endpoint_request_func.py#L252-L318)、[`serve.py#L658-L717`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L658-L717)、[`#L1589-L1624`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1589-L1624) | [端点计时节选](evidence/upstream/vllm/endpoint_request_func_ttft_itl.py.txt)、[到达与指标节选](evidence/upstream/vllm/serve_arrival_and_metrics.py.txt) | SSE chunk 若合并多 token，chunk 间隔不严格等于单 token 步长 |
| S4 | `--num-warmups` 默认 `0`，开启时自动注入唯一 `cache_salt` 防止污染 Prefix Cache；`RandomDataset` 默认 `range_ratio=0.0`（固定长度）；`throughput.py` 为离线 `LLM.generate` 批测 | [`serve.py#L76-L92`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L76-L92)、[`#L932-L1011`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L932-L1011)、[`datasets.py#L555-L645`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/datasets/datasets.py#L555-L645)、[`throughput.py#L39-L190`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/throughput.py#L39-L190) | [数据集节选](evidence/upstream/vllm/datasets_random_prefix.py.txt)、[离线脚本节选](evidence/upstream/vllm/throughput_offline_entry.py.txt) | 不支持 `cache_salt` 的第三方服务端会回退无盐预热并输出警告 |
| E1 | 协调遗漏、Little's Law 恒等式、Gamma 突发性、TPOT 掩盖 2000 ms ITL 尖峰、前缀缓存污染与副本数规划定量验证 | 本节原创 CPU 离散事件与连续批处理仿真及 29 项单元测试 | [参考实现](code/answers.py)、[单元测试](code/test_answers.py)、[运行结果](evidence/runs/cpu/results.json)、[摘要](evidence/runs/cpu/summary.txt) | 纯 CPU 标准库合成仿真，非真实 GPU 服务实测 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（本地只读缓存 `.cache/upstream/vllm/`）
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`，主题 `[XPU][CI] Add authorized Intel CI commands for pull requests (#70991)`）
- **默认分支与稳定版本说明**：本次核验的是当日上游默认分支 `main` 的最新压测脚本实现（shallow 缓存不含历史 tag 对象）；正文中所有行为均严格限定为该固定 commit，不将其混同为早期已发布稳定版本的默认行为。
- **相关文件与固定 commit 永久链接**：
  - `vllm/benchmarks/serve.py`：<https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py>
  - `vllm/benchmarks/lib/endpoint_request_func.py`：<https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/lib/endpoint_request_func.py>
  - `vllm/benchmarks/throughput.py`：<https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/throughput.py>
  - `vllm/benchmarks/datasets/datasets.py`：<https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/datasets/datasets.py>
- **本地归档片段与许可证**：
  - 许可证原文：[LICENSE](evidence/upstream/vllm/LICENSE)（Apache-2.0）
  - 提取清单与行号元数据：[source-manifest.json](evidence/upstream/vllm/source-manifest.json)
  - 逐行原始节选：[serve_arrival_and_metrics.py.txt](evidence/upstream/vllm/serve_arrival_and_metrics.py.txt)、[serve_concurrency_and_warmup.py.txt](evidence/upstream/vllm/serve_concurrency_and_warmup.py.txt)、[endpoint_request_func_ttft_itl.py.txt](evidence/upstream/vllm/endpoint_request_func_ttft_itl.py.txt)、[throughput_offline_entry.py.txt](evidence/upstream/vllm/throughput_offline_entry.py.txt)、[datasets_random_prefix.py.txt](evidence/upstream/vllm/datasets_random_prefix.py.txt)

## 论文记录与阅读笔记

全部论文与排队论基础的完整题名、作者、会议／期刊、DOI／arXiv ID／官方链接、核验章节、核心假设及与 vLLM 代码实现的具体差异，均归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。本仓库不再分发受版权保护的原始论文 PDF，仅保存核验笔记与官方入口链接：

1. Bianca Schroeder, Adam Wierman, Mor Harchol-Balter, *"Open Versus Closed: A Cautionary Tale"*, NSDI '06, pp. 239–252, May 2006. <https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale>（访问日期：`2026-12-02`）
2. Yinmin Zhong et al., *"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"*, OSDI '24 / arXiv:2401.09670, 2024. <https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin> 与 <https://arxiv.org/abs/2401.09670>（访问日期：`2026-12-02`）
3. John D. C. Little, *"A Proof for the Queuing Formula: $L = \lambda W$"*, *Operations Research* 9(3):383–387, 1961. DOI: `10.1287/opre.9.3.383`（访问日期：`2026-12-02`）
4. Gil Tene, *"How NOT to Measure Latency"*（QCon 演讲与 HdrHistogram 协调遗漏说明，访问日期：`2026-12-02`）

## 可复现证据

- **图源**：[figures/open-vs-closed-loop.mmd](figures/open-vs-closed-loop.mmd)（原创 Mermaid 机制示意图，非真实 trace）。
- **代码与实验**：[code/README.md](code/README.md)、[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/run_answers.py](code/run_answers.py)、[code/test_answers.py](code/test_answers.py)。
- **运行记录（Python 3.12.16，Ruff 0.17.3，mypy 2.4.1，macOS 27.0 arm64）**：
  - [unittest.txt](evidence/runs/cpu/unittest.txt)（常规模式 29 项全通）
  - [unittest-O.txt](evidence/runs/cpu/unittest-O.txt)（`-O` 优化模式 29 项全通）
  - [ruff-check.txt](evidence/runs/cpu/ruff-check.txt)、[ruff-format.txt](evidence/runs/cpu/ruff-format.txt) 与 [mypy-strict.txt](evidence/runs/cpu/mypy-strict.txt)
  - [summary.txt](evidence/runs/cpu/summary.txt) 与 [results.json](evidence/runs/cpu/results.json)
- **完整性校验和**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
