# 参考资料与证据

主题：每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎（第 `10.03` 节）。
检索时间：`2026-12-02T15:27:22+08:00`（上游源码拉取）至 `2026-12-02T17:02:50+08:00`（论文核验与本地 CPU 实验归档）。

---

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 共置 RLHF 切换训练与生成并行度时，3D-HybridEngine 通过在 micro-DP 子组内局部 AllGather 实现零权重内存冗余的重分片 | Sheng et al. (EuroSys 2025 / `arXiv:2409.19256`, DOI `10.1145/3689031.3696075`), Section 5 & Figure 8 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文聚焦共置模式；分离式集群需对照 S2–S6 的 `verl` 演进实现 |
| S2 | `verl` 用统一 `CheckpointEngine` 抽象支持共置 `naive`、分离 `nccl`、`nixl`、`sharded_nixl` 等后端，默认 `update_weights_bucket_megabytes = 2048` | `verl` `60340a1e`: `verl/checkpoint_engine/README.md`; `verl/workers/config/rollout.py#L127-L150` | [evidence/upstream/verl/checkpoint_engine_README.md.txt](evidence/upstream/verl/checkpoint_engine_README.md.txt), [rollout_config.py-L127-L150.txt](evidence/upstream/verl/rollout_config.py-L127-L150.txt) | 核验版本为默认分支 `0.10.0.dev`，非早期 release |
| S3 | FSDP2 通过惰性生成器对单个 `DTensor` 调用 `.full_tensor()` 流式反分片，避免整模型同时驻留临时 HBM；`sharded_nixl` 路径则直接 `to_local()` 导出本地分片 | PyTorch `DTensor.full_tensor()` 官方文档；`verl` `60340a1e`: `verl/workers/engine/fsdp/transformer_impl.py#L874-L1021` | [fsdp_transformer_impl.py-L874-L1021.txt](evidence/upstream/verl/fsdp_transformer_impl.py-L874-L1021.txt), [evidence/paper-notes.md](evidence/paper-notes.md) | FSDP1 与非 merge LoRA 分支仍存在 staging 差异，正文已按源码区分 |
| S4 | `NCCLCheckpointEngine` 采用双缓冲（`2 * bucket_size` HBM）、ZMQ 元数据通道、Master CuPy 缓冲（规避 `expandable_segments:True` 注册冲突）与同节点 NVLink Relay（`multi_sender=True` 时置 `pipelined=False` 防死锁） | `verl` `60340a1e`: `verl/checkpoint_engine/nccl_checkpoint_engine.py#L57-L529`; `base.py#L796-L870` | [nccl_checkpoint_engine.py-L57-L529.txt](evidence/upstream/verl/nccl_checkpoint_engine.py-L57-L529.txt), [checkpoint_engine_base.py-L415-L870.txt](evidence/upstream/verl/checkpoint_engine_base.py-L415-L870.txt) | 依赖 NVIDIA GPU + NCCL + CuPy；Ascend NPU 走 `hccl` 子类路径 |
| S5 | 同机跨进程权重更新通过 CUDA IPC 分桶传输（`BucketedWeightSender`／`Receiver`），接收端须在发送末尾 ZMQ ack 前释放缓冲并调用 `ipc_collect()` 以防 `CudaIPCSentDataLimbo` 泄漏 | `verl` `60340a1e`: `verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py#L73-L387`; `vllm_rollout.py#L210-L275` | [bucketed_weight_transfer.py-L73-L387.txt](evidence/upstream/verl/bucketed_weight_transfer.py-L73-L387.txt), [vllm_rollout.py-L210-L275.txt](evidence/upstream/verl/vllm_rollout.py-L210-L275.txt) | 仅适用于同机 CUDA IPC（NPU 自动回退 POSIX 共享内存 `use_shm=True`） |
| S6 | `ShardedNixlCheckpointEngine` 结合 `LayoutBuilder` 与 `rank_local_bake` 干跑拦截，消除训练侧 AllGather 并使每个 vLLM TP Rank 仅接收自身切片盒 | `verl` `60340a1e`: `sharded_nixl_checkpoint_engine.py#L1-L160`, `sharded_nixl_layout.py#L1-L320`, `rank_local_bake.py#L1-L128` | [sharded_nixl_checkpoint_engine.py-L1-L160.txt](evidence/upstream/verl/sharded_nixl_checkpoint_engine.py-L1-L160.txt), [sharded_nixl_layout.py-L1-L320.txt](evidence/upstream/verl/sharded_nixl_layout.py-L1-L320.txt), [rank_local_bake.py-L1-L128.txt](evidence/upstream/verl/rank_local_bake.py-L1-L128.txt) | 要求 NIXL／UCX 传输栈且所有生成器支持一致的 `rank_local_named_tensors` 形状 |
| S7 | Megatron-Core GQA `linear_qkv` 按 `num_query_groups` 交错排布 `[N_kv, g+2, d_h, H]`；vLLM 用 `packed_modules_mapping` 映射到融合 `qkv_proj`/`gate_up_proj`，重载需 `start_reload`/`finish_reload` 并用 `drop_tied_alias_updates` 剔除共享词表别名 | Megatron-Core & vLLM 文档；`verl` `60340a1e`: `vllm_rollout/utils.py#L345-L526`, `weight_update_utils.py#L129-L225`, `megatron/transformer_impl.py#L1039-L1168` | [vllm_rollout_utils.py-L345-L526.txt](evidence/upstream/verl/vllm_rollout_utils.py-L345-L526.txt), [weight_update_utils.py-L129-L225.txt](evidence/upstream/verl/weight_update_utils.py-L129-L225.txt), [megatron_transformer_impl.py-L1039-L1168.txt](evidence/upstream/verl/megatron_transformer_impl.py-L1039-L1168.txt) | 练习一在 CPU 上位精确复现了交错反交错与融合切片过程 |
| S8 | `CheckpointEngineManager` 在权重同步前后执行 `abort_replicas` → `release_kv_cache_replicas` → `_weights_dirty` 保护 → `clear_kv_cache`／`global_steps` 加盐 → `resume` | `verl` `60340a1e`: `verl/checkpoint_engine/base.py#L415-L794`; `vllm_async_server.py#L1069-L1125` | [checkpoint_engine_base.py-L415-L870.txt](evidence/upstream/verl/checkpoint_engine_base.py-L415-L870.txt), [vllm_async_server.py-L1069-L1125.txt](evidence/upstream/verl/vllm_async_server.py-L1069-L1125.txt) | `external_kv_cache_invalidation='salt'` 强制每次更新提供 `global_steps` |
| S9 | `ncclBroadcast` 在小中消息／大规模 Rank 下使用 Tree（$O(\log P)$ 跳）降延迟，大消息下使用 Ring 饱和带宽 | NVIDIA NCCL Collective Operations 官方文档 | [evidence/paper-notes.md](evidence/paper-notes.md) | 练习二采用解析延迟模型刻画树跳与带宽权衡，非实机 NCCL 微基准 |
| S10 | 练习一任意 3D 并行组合 BF16 位精确重分片与跨卡流量收益、练习二 70B 分桶显存与延迟扫描 | 本地 CPU 可复现实验脚本与单元测试 | [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json), [evidence/runs/unittest.txt](evidence/runs/unittest.txt) | 练习一位精确性在 CPU PyTorch 实测；练习二 70B 延迟为解析模型估算 |

---

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/volcengine/verl.git`
- **获取时间及 UTC offset**：`2026-12-02T15:27:22+08:00`（本地只读缓存位于仓库 `.cache/upstream/verl`）
- **本次检索命令与结果记录**：
  - `git -C .cache/upstream/verl log -1 --format='%H %ci %s' 60340a1e25d2069f6ab47cbc46ea1bce79cbee66`
  - 返回：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66 2026-12-02 13:18:39 +0800 [doc, hardware, perf] chore: add AMD ROCm (MI355X) linear_cross_entropy kernel benchmark (#8958)`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`
- **稳定版本／tag 与默认分支的关系**：`verl/version/version` 为 `0.10.0.dev`（开发版默认分支，包含最新 `CheckpointEngine`、`multi_sender` 与 `sharded_nixl` 实现；正文已明确标注不将其视作早期稳定 release 的默认行为）。
- **相关文件、函数、配置与实际执行路径**：
  - `verl/checkpoint_engine/base.py`：`TensorMeta`, `CheckpointEngine`, `CheckpointEngineManager`（`submit_update`, `_commit_update`, `abort_replicas`, `release_kv_cache_replicas`, `resume_generation_replicas`）, `split_weight_chunks`, `merge_weight_chunks`
  - `verl/checkpoint_engine/nccl_checkpoint_engine.py`：`BroadcastOperation`, `NCCLCheckpointEngine`（`prepare`, `_multi_sender_ranks`, `build_topology`, `send_weights`, `_relay_weights`, `receive_weights`）
  - `verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py` & `sharded_nixl_layout.py`：`ShardedNixlCheckpointEngine`, `ParamEntry`, `ChunkSlot`, `WriteSlice`, `LayoutBuilder`, `expand_fused_moe_entry`
  - `verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py`：`rebuild_ipc`, `BucketedWeightSender`, `BucketedWeightReceiver`（`_cleanup` 防 `CudaIPCSentDataLimbo` 泄漏）
  - `verl/workers/rollout/vllm_rollout/utils.py` & `weight_update_utils.py` & `rank_local_bake.py`：`update_weights_from_ipc`, `_update_weights`, `drop_tied_alias_updates`, `split_buffer_updates`, `_BoxFake`, `bake`
  - `verl/workers/engine/fsdp/transformer_impl.py` & `megatron/transformer_impl.py`：`get_per_tensor_param`, `get_per_tensor_param_shard`
  - `verl/workers/config/rollout.py`：`CheckpointEngineConfig`（`update_weights_bucket_megabytes: int = 2048`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/README.md>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/base.py#L415-L870>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/nccl_checkpoint_engine.py#L57-L529>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py#L1-L160>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/checkpoint_engine/sharded_nixl_layout.py#L1-L320>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py#L73-L387>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/weight_update_utils.py#L129-L225>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/utils.py#L345-L526>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/rank_local_bake.py#L1-L128>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/fsdp/transformer_impl.py#L874-L1021>
  - <https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/rollout.py#L127-L150>
- **本地归档片段、来源标注与许可证**：全部 14 份原样片段与索引元数据归档于 [evidence/upstream/verl/SOURCE_METADATA.json](evidence/upstream/verl/SOURCE_METADATA.json)，许可证 Apache-2.0 原文保存于 [evidence/upstream/verl/LICENSE.txt](evidence/upstream/verl/LICENSE.txt)。

---

## 论文记录与阅读笔记

- **题名、作者与原始发布日期**：*HybridFlow: A Flexible and Efficient RLHF Framework*；Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu；预印本 `2024-09`，正式发表于 EuroSys 2025（Proceedings of the Twentieth European Conference on Computer Systems）。
- **版本与 DOI／arXiv ID／官方链接**：`arXiv:2409.19256`，ACM DOI `10.1145/3689031.3696075`，arXiv DOI `10.48550/ARXIV.2409.19256`，URL <https://arxiv.org/abs/2409.19256>。
- **访问日期**：`2026-12-02`
- **实际阅读的章节、公式、图或算法编号**：Section 5（3D-HybridEngine）与 Figure 8（Actor 训练与生成阶段的模型权重重分片与 micro-DP 组局部 AllGather）。
- **核心假设与符号解释**：同批 GPU 在训练并行度 $(TP_{\text{train}}, PP_{\text{train}}, DP_{\text{train}})$ 与推理并行度 $(TP_{\text{rollout}}, PP_{\text{rollout}} = 1, DP_{\text{rollout}})$ 之间切换，通过层级对齐将参数汇聚局限在局部 micro-DP 组内，避免全集群通信与双份完整权重显存冗余。
- **与代码的对应关系及差异**：论文聚焦共置模式下的 3D-HybridEngine；当前 `verl 0.10.0.dev` 源码将权重同步进一步抽象为统一 `CheckpointEngine`，在保留共置路径的同时扩展出分离式 `nccl`（双缓冲 + 同机 NVLink Relay）、`nixl` 与 `sharded_nixl`（免训练侧 AllGather + `rank_local_bake` 切片盒直写）。
- **本地论文笔记与原文位置**：详细笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。因 ACM 出版版权限制，本目录不重新分发论文 PDF 原文。

---

## 官方文档与其他资料

1. **PyTorch DTensor & FSDP2 官方文档**：*`torch.distributed.tensor` API Reference*（<https://pytorch.org/docs/stable/distributed.tensor.html>）与 *FSDP2 Tutorial*（<https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html>），访问日期 `2026-12-02`，支撑 S3（`DTensor.full_tensor()` 按单张量触发 AllGather 及 `to_local()` 本地分片导出），笔记归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。
2. **NVIDIA NCCL 官方文档**：*NCCL Collective Operations — `ncclBroadcast` & Tree/Ring Algorithms*（<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>），访问日期 `2026-12-02`，支撑 S9（Tree $O(\log P)$ 跳延迟与 Ring 带宽最优特性），笔记归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。
3. **vLLM 与 Megatron-Core 权重布局文档**：vLLM `LlamaForCausalLM.packed_modules_mapping`／`load_weights`（<https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama.py>）与 Megatron-Core GQA `linear_qkv` 交错排布规范，访问日期 `2026-12-02`，支撑 S7，笔记归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。

---

## 可复现证据

- **图源**：[figures/weight-sync-resharding.mmd](figures/weight-sync-resharding.mmd)
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)
- **原始运行输出与验证日志**：
  - [evidence/runs/ruff.txt](evidence/runs/ruff.txt)（`ruff check`）
  - [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)（`ruff format --check`）
  - [evidence/runs/mypy.txt](evidence/runs/mypy.txt)（`mypy --strict`）
  - [evidence/runs/unittest.txt](evidence/runs/unittest.txt)（常规 `unittest`）
  - [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)（`python3 -O` 去断言 `unittest`）
  - [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
