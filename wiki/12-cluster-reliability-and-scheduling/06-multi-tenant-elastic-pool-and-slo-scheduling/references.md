# 参考资料与证据

主题：推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价
检索时间：`2026-12-31T11:05:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | vLLM V1 优先级调度 `SchedulingPolicy.PRIORITY` 在队列中使用 `(priority, arrival_time, request_id)` 升序（小整数优先）；但运行循环中仅对 `self.running` 缺块触发低优抢占，进入 `WAITING` 队列分配失败时直接设置 `stopped_on_kv = True; break`，不会主动抢占已在跑的低优请求；`_preempt_request` 将 `num_computed_tokens` 重置为 `0` 全量重算 | `vllm-project/vllm` 提交 `afd85c20444aa718cbe81e6161d54b2bce15e656`：`request.py#L433-L443`、`request_queue.py#L14-L199`、`scheduler.py#L1014-L1106`、`#L1671-L1702`、`#L2103-L2150` | [`evidence/upstream/vllm/scheduler.py-L1013-L1107.txt`](evidence/upstream/vllm/scheduler.py-L1013-L1107.txt)、[`scheduler.py-L1668-L1705.txt`](evidence/upstream/vllm/scheduler.py-L1668-L1705.txt)、[`scheduler.py-L2103-L2150.txt`](evidence/upstream/vllm/scheduler.py-L2103-L2150.txt) | `origin/main` 固定提交快照；`KVCacheManager` 仅提供全局 `watermark_blocks`，尚无多租户硬地板 KV 配额 |
| S2 | SGLang 通过 `--enable-priority-scheduling` 与 `PrefillAdder.preempt_to_schedule` 支持等待队列高优请求主动抢占低优运行请求（`priority_diff > priority_scheduling_preemption_threshold`）；同时揭示 `RadixCache` `PriorityStrategy` 固定按小值先逐且未翻转 `schedule_low_priority_values_first` 极性；`scheduler.py#L1878` 明确标注统一按出价准入与抢占尚未打通 | `sgl-project/sglang` 提交 `eea469271c3e677347dd8b82fba3346e8109f06b`：`scheduler.py#L1876-L1885`、`#L5163-L5240`、`prefill_admission.py#L1482-L1564`、`evict_policy.py#L42-L48`、`radix_cache.py#L573-L599`、`#L655-L683`、`#L808-L845` | [`evidence/upstream/sglang/prefill_admission.py-L1482-L1564.txt`](evidence/upstream/sglang/prefill_admission.py-L1482-L1564.txt)、[`evict_policy.py-L42-L48.txt`](evidence/upstream/sglang/evict_policy.py-L42-L48.txt)、[`radix_cache.py-L570-L605.txt`](evidence/upstream/sglang/radix_cache.py-L570-L605.txt) | `origin/main` 固定提交快照；极性错配结论由静态代码追踪核实 |
| S3 | Llumnix 利用 KV append-only 特性实现多阶段热迁移与恒定停顿，并用 `CalcVirtualUsage` 把负载均衡、去碎片、高优执行隔离（`headroom / numRequests`）与节点排空（`∞`）统一为实例级调度指标 | Sun et al. (OSDI '24), *Llumnix: Dynamic Scheduling for Large Language Model Serving*（`arXiv:2406.03243`）, §4.2–4.4、Algorithm 1 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 论文原型基于 vLLM 多实例迁移；跨节点带宽受 RDMA/NVLink 拓扑限制 |
| S4 | MuxServe 形式化多模型／多负载时空复用放置与自适应 Prefill/Decode 批调度，突破静态空间切分在流行度偏斜与昼夜波谷下的利用率天花板（99% SLO 下吞吐提升最高 `1.8×`） | Duan et al. (ICML '24), *MuxServe: Flexible Spatial-Temporal Multiplexing for Multiple LLM Serving*（`arXiv:2404.02015`）, §2.4、§3.1–3.3 Eq. (2) | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 面向多 LLM 共置集群，本文提取其弹性共享思想并落地到单模型多租户 SLO 混部 |
| S5 | ConServe 实测表明基于 chunked-prefill 的朴素抢占使在线 P99 TTFT 恶化 `3.59×`、TBT 恶化 `3.01×` 且离线吞吐跌 `4.27×`；提出五项二次延迟预测 `Latency(P, C)`（`P=2048` 时 `C=0 -> 51 ms`、`C=40K -> 124 ms`）、`21 μs` 层间 safepoint 抢占与独立 CUDA stream 增量 KV 检查点 | Qiao et al. (2024), *ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving*（`arXiv:2410.01228`）, §3.2、§4.2–4.4 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 实测基于 Llama-3.1 8B / Qwen-2.5 14B / Llama-3.1 70B + H100；层间 safepoint 与增量检查点需修改模型执行循环 |
| S6 | HyGen 用批延迟线性回归 $f(S_p, S_d, S_p^2, S_d^2, N_p, N_d)$ 与二分搜索 SLO 预算实现两阶段混部；JITServe 提出按单位带宽边际 Goodput（$goodput_\Delta / bw_\Delta$）与紧迫度排序的 GMAX 算法 | Sun et al. (2025), *HyGen*（`arXiv:2501.14808`）, §4.1–4.2；Zhang et al. (2025), *JITServe*（`arXiv:2504.20068`）, §2.1、§4.2 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | JITServe 需结合响应长度上界估计；本文将其推广为叠加 KV 影子价格惩罚的混部出价模型 |
| S7 | 四策略多随机种子集群仿真与闭式二次延迟／配额／极性单元测试在纯标准库 CPU 环境全部通过（详细数据见 `evidence/runs/cpu/results.json`） | 本节纯标准库 CPU 仿真与单元测试 | [`code/answers.py`](code/answers.py)、[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)、[`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) | 离散事件 CPU 仿真模型（参数化锚定 ConServe H100 拟合趋势），未在真实多机 H100 集群执行 GPU 压测 |

## 源码记录

1. **vLLM (`vllm-project/vllm`)**
   - 官方远端：`https://github.com/vllm-project/vllm.git`
   - 检索时间：`2026-12-31T11:05:00+08:00`
   - 核验分支与完整 commit：`origin/main` @ `afd85c20444aa718cbe81e6161d54b2bce15e656`（`2026-12-31T10:09:34+08:00`，最新标签 `v0.36.0rc0`）
   - 固定永久链接：
     - [`vllm/v1/request.py#L430-L445`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/request.py#L430-L445)
     - [`vllm/v1/core/sched/request_queue.py#L14-L199`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/request_queue.py#L14-L199)
     - [`vllm/v1/core/sched/scheduler.py#L1013-L1107`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L1013-L1107)
     - [`vllm/v1/core/sched/scheduler.py#L1668-L1705`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L1668-L1705)
     - [`vllm/v1/core/sched/scheduler.py#L2103-L2150`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L2103-L2150)
     - [`vllm/v1/core/kv_cache_manager.py#L269-L274`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/kv_cache_manager.py#L269-L274)、[`#L741-L750`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/kv_cache_manager.py#L741-L750)
     - [`vllm/v1/core/block_pool.py#L737-L773`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/block_pool.py#L737-L773)
   - 本地归档与许可证：[`evidence/upstream/vllm/SOURCE_METADATA.json`](evidence/upstream/vllm/SOURCE_METADATA.json)、[`LICENSE.txt`](evidence/upstream/vllm/LICENSE.txt)

2. **SGLang (`sgl-project/sglang`)**
   - 官方远端：`https://github.com/sgl-project/sglang.git`
   - 检索时间：`2026-12-31T11:05:00+08:00`
   - 核验分支与完整 commit：`origin/main` @ `eea469271c3e677347dd8b82fba3346e8109f06b`（`2026-12-31T11:00:00+08:00`）
   - 固定永久链接：
     - [`python/sglang/srt/managers/scheduler.py#L1876-L1886`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler.py#L1876-L1886)
     - [`python/sglang/srt/managers/scheduler.py#L5163-L5240`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler.py#L5163-L5240)
     - [`python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1482-L1564`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1482-L1564)
     - [`python/sglang/srt/mem_cache/evict_policy.py#L42-L48`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/evict_policy.py#L42-L48)
     - [`python/sglang/srt/mem_cache/radix_cache.py#L570-L605`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L570-L605)、[`#L655-L684`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L655-L684)、[`#L808-L845`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L808-L845)
   - 本地归档与许可证：[`evidence/upstream/sglang/SOURCE_METADATA.json`](evidence/upstream/sglang/SOURCE_METADATA.json)、[`LICENSE.txt`](evidence/upstream/sglang/LICENSE.txt)

## 可复现证据

- 图源：[`figures/multi-tenant-elastic-slo-scheduling.mmd`](figures/multi-tenant-elastic-slo-scheduling.mmd)
- 练习、答案与单元测试：[`code/exercises.py`](code/exercises.py)、[`code/answers.py`](code/answers.py)、[`code/test_answers.py`](code/test_answers.py)、[`code/run_answers.py`](code/run_answers.py)
- 执行与静态检查原始输出：
  - [`evidence/runs/cli.txt`](evidence/runs/cli.txt)
  - [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)
  - [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt)
  - [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)
  - [`evidence/runs/unittest-py39.txt`](evidence/runs/unittest-py39.txt)
  - [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)
  - [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)
  - [`evidence/runs/ruff-security.txt`](evidence/runs/ruff-security.txt)
  - [`evidence/runs/ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)
  - [`evidence/runs/ruff-format.txt`](evidence/runs/ruff-format.txt)
- 完整性校验清单：[`evidence/SHA256SUMS`](evidence/SHA256SUMS)
