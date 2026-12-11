# 参考资料与证据

主题：多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？

检索时间：`2026-12-11T11:02:02+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Qwen2-VL 无论 LLM 为 `2B`／`7B`／`72B` 均搭配约 `675M` ViT；采用 Naive Dynamic Resolution + `2D-RoPE`，将相邻 `2×2` patch 经 `PatchMerger` 压缩为 `1` 个视觉 token 并加起止特殊 token（如 `224×224`、`patch_size=14` -> `256` patches -> `64+2=66` tokens） | `arXiv:2409.12191v1` §2 Table 1、§2.1；`vllm` (`479741e5`) `qwen2_vl.py` L473–520、L609–647 与 `qwen2_5_vl.py` L691–771、L1201–1236 | [paper-notes.md](evidence/paper-notes.md)；[qwen_vl_vision_packing-excerpt.txt](evidence/upstream/vllm/qwen_vl_vision_packing-excerpt.txt) | 数值示例基于 `patch_size=14`、`spatial_merge_size=2` 的 Qwen2-VL / Qwen2.5-VL 默认配置 |
| S2 | vLLM 对多模态 `PatchMerger` 直接执行 `x.view(-1, context_dim * spatial_merge_size**2)`，要求空间 `2×2` 邻域在序列维连续；多图变长序列打包为单序列并通过 `cu_seqlens` 在 ViT Attention 中隔离图像边界（Qwen2.5-VL 另在局部层叠加 `cu_window_seqlens` 与 `reverse_indices`） | `vllm` (`479741e5`) `qwen2_vl.py` L619–638、`qwen2_5_vl.py` L880–930、L1031–1093 | [qwen_vl_vision_packing-excerpt.txt](evidence/upstream/vllm/qwen_vl_vision_packing-excerpt.txt) | 适用于变长打包后端（FlashAttention / Triton / FlashInfer 等）；窗口索引针对 Qwen2.5-VL |
| S3 | 多模态占位符（如 `<\|image_pad\|>`）在文本侧 token ID 完全相同，因此 vLLM 在 `kv_cache_utils._gen_mm_extra_hash_keys` 中必须将 `("mm", mm_feature.identifier, offset - start_token_idx)` 混入 KV Prefix Cache 块哈希，同时用带长度前缀的 `MultiModalHasher`（默认 `blake3`）生成 `mm_hash` | `vllm` (`479741e5`) `vllm/multimodal/hasher.py` L85–165、`vllm/multimodal/inputs.py` L121–206、`vllm/v1/core/kv_cache_utils.py` L562–628 | [multimodal_inputs_and_hash-excerpt.txt](evidence/upstream/vllm/multimodal_inputs_and_hash-excerpt.txt) | 前缀哈希按完整 KV `block_size` 块计算；未满整块的尾块不入共享前缀池 |
| S4 | vLLM V1 通过 `MultiModalBudget` 与 `EncoderCacheManager` 管理编码算力预算（`encoder_compute_budget`）和嵌入槽位（引用计数 + `freeable` FIFO 驱逐），并在 Chunked Prefill 跨图像切块且 `disable_chunked_mm_input=True` 时把 `num_new_tokens` 回退至图像起点之前；`gather_mm_embeddings` 通过 `PlaceholderRange.get_embeds_indices_in_range` 与 `is_embed` 掩码拼合部分切片 | `vllm` (`479741e5`) `vllm/multimodal/encoder_budget.py` L44–194、`vllm/v1/core/encoder_cache_manager.py` L204–542、`vllm/v1/core/sched/scheduler.py` L2243–2530、`vllm/v1/worker/gpu/mm/encoder_runner.py` L184–349 | [encoder_cache_and_budget-excerpt.txt](evidence/upstream/vllm/encoder_cache_and_budget-excerpt.txt)；[scheduler_and_runner_mm-excerpt.txt](evidence/upstream/vllm/scheduler_and_runner_mm-excerpt.txt) | `EncoderCacheManager` 以嵌入行数（token 数）为槽位单位，不包含纯文本间隔 token |
| S5 | EPD Disaggregation 将推理拆分为独立部署的 Encoder、Prefill、Decode 三阶段，结合异步迁移（$\psi_{EP}, \psi_{PD}$）与无通信的 Intra-Request Parallel（IRP）；在 `8×A100/A800 82GB` 实测中，E 节点显存下降 `78.3%–96.2%`（配合无 KV 达 `15×`）、编码 Batch 最高 `22×`、单请求图数最高 `10×`、Prefill 可用 KV 达 `2.2×`、TTFT 最高降 `71.9%`（MiniCPM-V 2.6） | `arXiv:2501.05460v1` §3.2 Eqs. (1)–(5)、§3.3.1–3.3.3、§5 Tables 1–4 & Figs. 4–6 | [paper-notes.md](evidence/paper-notes.md) | 论文实验基线为 `vLLM 0.6.1.post1`（eager，`gpu_memory_utilization=0.5`）与扩展至 LMM 的 `DistServe`；`InternVL2-8B` 上限受 LLM 上下文长度（OOCL）而非显存约束 |
| S6 | vLLM V1 已将 EPD 原语落盘为 `MMEncoderModelRunner`（`--mm-encoder-only`）与 `ECConnectorBase`（`ECExampleConnector` 共享存储、`ECMooncakeConnector` 基于 Mooncake TransferEngine 的 RDMA/TCP 推送、`ECCPUConnector`）及 ZMQ `ECEventBatch` 事件通知；当前 `ECMooncakeConnector` 要求 Producer 保持 `TP=1, PP=1, DP=1` | `vllm` (`479741e5`) `vllm/distributed/ec_transfer/ec_connector/{base,example_connector,mooncake_ec_connector}.py`、`vllm/v1/worker/mm_encoder_model_runner.py`、`docs/features/{disagg_encoder,mooncake_ec_connector_usage}.md` | [ec_connector_and_epd-excerpt.txt](evidence/upstream/vllm/ec_connector_and_epd-excerpt.txt) | `ECMooncakeConnector` 与 `ECExampleConnector` 为 vLLM V1 `main` 已合入接口；多编码实例横向扩展通过上游 Proxy 路由实现 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-11T11:02:02+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 --filter=blob:none --sparse https://github.com/vllm-project/vllm.git .cache/upstream/vllm-src` 并设置稀疏目录 `vllm/multimodal`、`vllm/v1/core`、`vllm/v1/worker`、`vllm/distributed/ec_transfer`、`vllm/model_executor/models`、`docs/features`、`docs/design`（退出码 `0`）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`479741e5b4066245cba005ed9ce7a9f23c7396fc`
- **稳定版本／tag 与默认分支的关系**：`origin` 最新发布标签为 `v0.35.0`（`4cc0dd4cb95e7cbe783e2532778520cfda95b914`）；本节代码路径与符号全部追踪并固定于当前 `main` 分支 `479741e5`，同时注明 EPD 论文（`arXiv:2501.05460v1`）历史基线采用的是 `vLLM 0.6.1.post1`。
- **相关文件、函数、配置与实际执行路径**：
  - `vllm/model_executor/models/qwen2_vl.py`：`Qwen2VisionPatchMerger`、`Qwen2VisionTransformer.rot_pos_emb`
  - `vllm/model_executor/models/qwen2_5_vl.py`：`Qwen2_5_VisionTransformer.rotary_pos_emb_thw`、`get_window_index_thw`、`prepare_encoder_metadata`、`forward`、`_get_prompt_updates`
  - `vllm/multimodal/inputs.py`：`PlaceholderRange`（`get_num_embeds`、`get_embeds_indices_in_range`）
  - `vllm/multimodal/hasher.py`：`MultiModalHasher`（带长度前缀帧序列化、`blake3`/`sha256`/`sha512`）
  - `vllm/v1/core/kv_cache_utils.py`：`_gen_mm_extra_hash_keys`、`hash_block_tokens`
  - `vllm/multimodal/encoder_budget.py`：`MultiModalBudget`
  - `vllm/v1/core/encoder_cache_manager.py`：`EncoderCacheManager`、`compute_mm_encoder_budget`
  - `vllm/v1/core/sched/scheduler.py`：`Scheduler._plan_encoder_inputs`、`_try_schedule_encoder_inputs`、`_allocate_encoder_inputs`
  - `vllm/v1/worker/gpu/mm/encoder_runner.py`：`EncoderRunner.execute_mm_encoder`、`gather_mm_embeddings`
  - `vllm/v1/worker/mm_encoder_model_runner.py`：`MMEncoderModelRunner`
  - `vllm/distributed/ec_transfer/ec_connector/{base,example_connector,mooncake_ec_connector}.py`：`ECConnectorBase`、`ECExampleConnector`、`ECMooncakeConnector`
- **固定 commit 的源码永久链接**：
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/model_executor/models/qwen2_vl.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/model_executor/models/qwen2_5_vl.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/inputs.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/hasher.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/kv_cache_utils.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/encoder_budget.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/encoder_cache_manager.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/sched/scheduler.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/worker/gpu/mm/encoder_runner.py>
  - <https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/distributed/ec_transfer/ec_connector/mooncake_ec_connector.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/vllm/LICENSE)。

## 论文记录与阅读笔记

1. **Qwen2-VL 论文**：*Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*（Peng Wang 等，2024-09-18，`arXiv:2409.12191v1 [cs.CV]`，<https://arxiv.org/abs/2409.12191>），重点核对 §2 Table 1、§2.1（Naive Dynamic Resolution、2D-RoPE、`2×2` Patch Merger、M-RoPE）与 §2.3 基础设施段落。
2. **EPD Disaggregation 论文**：*Efficiently Serving Large Multimodal Models Using EPD Disaggregation*（Gursimran Singh 等，2024-12-25，`arXiv:2501.05460v1 [cs.DC]`，ICML 2025，<https://arxiv.org/abs/2501.05460>），重点核对 §3.2 Eqs. (1)–(5)、§3.3.1–3.3.3 Eq. (6) 与 §5 Tables 1–4、Figs. 4–6。
- 详细阅读笔记与论文实现对照见 [paper-notes.md](evidence/paper-notes.md)。

## 官方文档与其他资料

- vLLM 官方特性文档 `docs/features/disagg_encoder.md` 与 `docs/features/mooncake_ec_connector_usage.md`（均固定于 `vllm` `479741e5`，随源码缓存检出于 `.cache/upstream/vllm-src/docs/features/`），支撑 `--mm-encoder-only`、`--enable-mm-embeds`、`--ec-events-config` 与 `ECMooncakeConnector` 配置约束（S6）。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
