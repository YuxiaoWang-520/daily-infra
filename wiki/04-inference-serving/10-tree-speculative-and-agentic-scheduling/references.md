# 参考资料与证据

主题：多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）与异步 Agentic 调度、工具等待期 KV 抢占／卸载协同。检索时间：`2026-12-17T11:07:24+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Medusa 提出多解码头与 Tree Attention 拓扑掩码，Typical Acceptance 为基于熵阈值的有损启发式 | `arXiv:2401.10774v3` §3.1.2、§3.3.1 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文算法本身；截至 `vllm@69e14ee4` V1/V2 Runner 已不内置 Medusa 树 |
| S2 | EAGLE-2 利用草稿置信度校准性，通过 Expansion（Top-$k$ 扩展）+ Reranking（全局 Top-$m$ 保持连通树）构造动态草稿树 | `arXiv:2406.16858v2` §3.2、§4.1、§4.2 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文算法，已在 SGLang 生产化 |
| S3 | EAGLE-3 放弃特征 MSE 回归，改为直接预测 token + 低中高层特征融合 + Training-Time Test（TTT） | `arXiv:2503.01840v3` §3.1、§3.2 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文与两引擎各自实现存在链式 vs 树状差异 |
| S4 | SGLang 实现动态树重排（`organize_draft_results`）、三种 `TreeMaskMode` 掩码生成（`build_tree_kernel_efficient`）与非连续 KV 槽位前移压缩（`_finalize_accept_tree_path` / `move_accept_tokens_to_target_kvcache`） | `sglang@a4e165d2`：`eagle_utils.py#L258-L393`、`spec_tree.py#L46-L180`、`eagle_worker_common.py#L550-L580`、`spec_utils.py#L850-L902` | [evidence/upstream/sglang/eagle_utils.py-tree-build-and-verify.txt](evidence/upstream/sglang/eagle_utils.py-tree-build-and-verify.txt)、[eagle_worker_common.py-finalize-tree.txt](evidence/upstream/sglang/eagle_worker_common.py-finalize-tree.txt)、[spec_utils.py-move-accept-kv.txt](evidence/upstream/sglang/spec_utils.py-move-accept-kv.txt) | SGLang 默认树校验主路径 |
| S5 | SGLang `tree_speculative_sampling_target_only` 在 `threshold_single=1.0, threshold_acc=1.0` 且兄弟 token 互异时按累计目标概率区间切分 + 零化被拒兄弟残差采样，保持分布无损 | `sglang@a4e165d2`：`target_only_sampling.py#L24-L181`、`eagle_utils.py#L1075-L1150` | [evidence/upstream/sglang/target_only_sampling.py-triton.txt](evidence/upstream/sglang/target_only_sampling.py-triton.txt)、[eagle_utils.py-verify-dispatch.txt](evidence/upstream/sglang/eagle_utils.py-verify-dispatch.txt) | 要求同父节点下候选互异且阈值为 `1.0` |
| S6 | vLLM 实现 EAGLE-3 多层特征融合，但其主干 Runner 为非树链式投机（`non-tree speculation`），改用动态 $K$ 与并行草稿应对并发变化 | `vllm@69e14ee4`：`vllm/config/speculative.py#L545-L576`、`eagle3_utils.py#L18-L86`、`target_dependent_ar/speculator.py#L142-L175` | [evidence/upstream/vllm/speculative.py-non-tree-note.txt](evidence/upstream/vllm/speculative.py-non-tree-note.txt)、[eagle3_utils.py.txt](evidence/upstream/vllm/eagle3_utils.py.txt)、[target_dependent_ar-speculator.py-eagle3.txt](evidence/upstream/vllm/target_dependent_ar-speculator.py-eagle3.txt) | 核验于 `69e14ee4` `main` 分支 |
| S7 | vLLM `AsyncScheduler` 在异步调度时填充 `[-1] * num_spec_tokens_to_schedule` 占位符；开启受限输出（Grammar）且存在未落地占位符时触发 `EngineCore.deferred_step` 延迟采样 | `vllm@69e14ee4`：`async_scheduler.py#L18-L62`、`core.py#L809-L896` | [evidence/upstream/vllm/async_scheduler.py.txt](evidence/upstream/vllm/async_scheduler.py.txt)、[core.py-batch-queue-deferred.txt](evidence/upstream/vllm/core.py-batch-queue-deferred.txt) | 仅在开启 `async_scheduling` 且使用结构化输出时触发延迟 |
| S8 | vLLM 可恢复流式／多轮会话停顿切入 `WAITING_FOR_STREAMING_REQ` 时通过 `safe_frontier` 回退占位符；发生抢占且启用 `store_trigger="on_preemption"` 时，`OnPreemptionStoreHandler` 用 `committed_cap = max(req.num_prompt_tokens, req.num_tokens - 1)` 严格截断未确认投机槽位 | `vllm@69e14ee4`：`scheduler.py#L2066-L2113`、`scheduler.py#L3280-L3306`、`on_preemption.py#L83-L130` | [evidence/upstream/vllm/scheduler.py-preempt-and-streaming.txt](evidence/upstream/vllm/scheduler.py-preempt-and-streaming.txt)、[scheduler.py-stopped-streaming.txt](evidence/upstream/vllm/scheduler.py-stopped-streaming.txt)、[on_preemption.py.txt](evidence/upstream/vllm/on_preemption.py.txt) | 需注意 Mamba 前缀缓存层不支持 `on_preemption` |

## 源码记录

1. **vLLM（主调度、EAGLE-3 链式与抢占卸载路径）**
   - 官方仓库与远端 URL：<https://github.com/vllm-project/vllm.git>
   - 获取时间及 UTC offset：`2026-12-17T11:01:47+08:00`
   - 核验默认分支：`main`
   - 完整 commit SHA：`69e14ee402c54f3d26c2be665f873d40aedbc462`
   - 稳定版本与默认分支关系：本节固定 `main` 提交 `69e14ee4`，其中 `OffloadingConnector` `store_trigger="on_preemption"`、`WAITING_FOR_STREAMING_REQ`、`AsyncScheduler` 与 `TargetDependentARSpeculator` 均取自当日主干源码，不代表所有历史 release（如 `v0.7.x` 及更早 V0 引擎）行为一致。
   - 固定 commit 源码永久链接：
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/config/speculative.py#L537-L577>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py#L18-L86>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L142-L175>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/async_scheduler.py#L18-L62>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/engine/core.py#L809-L896>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/scheduler.py#L2066-L2212>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/scheduler.py#L3280-L3306>
     - <https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_preemption.py#L37-L130>
   - 许可证：Apache-2.0（本地副本：[evidence/upstream/vllm/LICENSE](evidence/upstream/vllm/LICENSE)）。

2. **SGLang（EAGLE-2/3 动态草稿树、Tree Attention 掩码与非连续 KV 压缩）**
   - 官方仓库与远端 URL：<https://github.com/sgl-project/sglang.git>
   - 获取时间及 UTC offset：`2026-12-17T11:04:00+08:00`
   - 核验默认分支：`main`
   - 完整 commit SHA：`a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2`
   - 固定 commit 源码永久链接：
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_utils.py#L258-L393>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_utils.py#L948-L1173>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_worker_common.py#L550-L580>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/spec_utils.py#L850-L902>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/kernels/ops/speculative/spec_tree.py#L46-L180>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/kernels/ops/speculative/target_only_sampling.py#L24-L181>
     - <https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/sampling/host_verify_tree.py#L1-L94>
   - 许可证：Apache-2.0（本地副本：[evidence/upstream/sglang/LICENSE](evidence/upstream/sglang/LICENSE)）。

## 论文记录与阅读笔记

详尽笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)，覆盖三篇原始论文的公式、前提与代码差异：
- Medusa（`arXiv:2401.10774v3`）
- EAGLE-2（`arXiv:2406.16858v2`）
- EAGLE-3（`arXiv:2503.01840v3`）

## 官方文档与其他资料

- vLLM 官方 KV Offloading 使用文档（核验于 `vllm@69e14ee4`）：`docs/features/kv_offloading_usage.md`（确认 `store_trigger="on_preemption"`、`blocks_per_chunk`、`canonical_layout` 及 Mamba 限制）。
- vLLM 官方 Dynamic Speculative Decoding 文档（核验于 `vllm@69e14ee4`）：`docs/features/speculative_decoding/dynamic_speculative_decoding.md`（确认 `num_speculative_tokens_per_batch_size` 与 MoE+DP 限制）。

## 可复现证据

- 元数据：[evidence/upstream/SOURCE_METADATA.json](evidence/upstream/SOURCE_METADATA.json)
- 单元测试（普通与 `-O`）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
- CLI 数值输出：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 静态检查与严格类型检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
