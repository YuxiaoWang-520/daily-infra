# 参考资料与证据

主题：长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？

检索时间：`2026-12-14T11:02:00+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Qwen2-VL／Qwen2.5-VL 动态 FPS 采样把采样帧数按 `total / original_fps * min(fps, 30)` 夹紧到 `[min_frames, max_frames]`（默认 `[4, 768]`）并向下取整为 `temporal_patch_size=2` 的整数倍；ViT 前端用 `Conv3dLayer(kernel=stride=(2,14,14))` 把每两帧叠成 1 个时间管，Qwen2.5-VL ViT 另外在 28/32 层采用 `112×112`（`8×8` patch）窗口注意力 | `vllm` (`42dfe1d2`) `vllm/multimodal/video.py` L370–434、L616–696；`vllm/model_executor/models/qwen2_5_vl.py` L502–529、L605–618；`arXiv:2502.13923v1` §2.1 Table 1 & §2.1.1 | [video_sampling-excerpt.txt](evidence/upstream/vllm/video_sampling-excerpt.txt)；[qwen_vl_video_and_mrope-excerpt.txt](evidence/upstream/vllm/qwen_vl_video_and_mrope-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | 默认上限 `_MAX_FRAMES=768` 针对离线／单请求有界视频；`Conv3d` 奇数帧末尾补齐最后一帧 |
| S2 | M-RoPE 将 `head_dim // 2` 频率通道划分为 `(t, h, w)` 三段（`mrope_section`）；文本 `t=h=w` 退化为 1D-RoPE，Qwen2.5-VL 通过 `t_factor = second_per_grid_ts * tokens_per_second` 将时间坐标对齐真实物理秒数，而 Qwen3-VL 改用 `[THWTHW...TT]` 交错布局（`apply_interleaved_rope`）并在帧间插入文本时间戳；Decode 阶段由 `RopeState` 以 `orig_pos + delta` 推进 | `vllm` (`42dfe1d2`) `vllm/model_executor/layers/rotary_embedding/mrope.py` L64–90、L235–246、L304–437、L553–566；`qwen2_5_vl.py` L1277–1358；`qwen3_vl.py` L1746–1808；`rope.py` L14–213；`arXiv:2502.13923v1` §2.1.2–2.1.3 | [qwen_vl_video_and_mrope-excerpt.txt](evidence/upstream/vllm/qwen_vl_video_and_mrope-excerpt.txt)；[mm_pruner_and_rope_state-excerpt.txt](evidence/upstream/vllm/mm_pruner_and_rope_state-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | 仅当 `positions.ndim == 2` 时启用 3D M-RoPE；`qwen2_5_vl.py` EVS 路径 L1571 存在 `.long()` 截断行为，正文已单独标注 |
| S3 | EVS（`arXiv:2510.14624v1`）按后编码嵌入帧间余弦相异度 $1 - \cos(\mathbf{E}_t, \mathbf{E}_{t-1})$ 裁剪静态块并强制全保留第 0 帧；在 `H100 + TRT-LLM` 测算中（32 帧 `512×512`），`q=0.75`／`0.90` 使 `Qwen2.5-14B` `TTFT_llm` 降约 `4.0×`／`8.6×`、KV 线性缩小 $(1-q)$；Uptraining 时保留原 3D 位置（Position-Preserving）在 7/8 项指标上优于连续重排 | `arXiv:2510.14624v1` §3.1–3.5、§4.1–4.3 Tables 1–4、Appendix A.1–A.3；`vllm` (`42dfe1d2`) `vllm/multimodal/video_prune/evs.py` L16–93；对比 `vidcom2.py` L13–123（`arXiv:2505.14454v2`） | [video_pruning_evs_and_vidcom2-excerpt.txt](evidence/upstream/vllm/video_pruning_evs_and_vidcom2-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | 剪枝不减少 ViT 自身前向耗时，因此总 `TTFT_vlm` 加速比小于 `TTFT_llm`；Plug-in 未再训练时大 `q` 会引起显著掉点 |
| S4 | vLLM 通过 `MultiModalPruner` 在剪枝后的 Embedding 末尾附加 `4` 列（Qwen2.5-VL）或 `5` 列（Qwen3-VL）位置通道，并在 target forward 前剥离，由 `recompute_mrope_positions` 把保留 token 的原始 `(t, h, w)` 散回序列并平移后续文本坐标与 `mrope_position_delta`（支持 Chunked Prefill 跨图边界），同时禁用 Encoder CUDA Graph | `vllm` (`42dfe1d2`) `vllm/multimodal/video_prune/evs.py` L154–355、`vllm/v1/worker/gpu/model_states/mm_pruning.py` L18–151、`qwen2_5_vl.py` L1540–1730、`qwen3_vl.py` L2345–2582、L2604–2751、`docs/features/multimodal_inputs.md` L369–393 | [video_pruning_evs_and_vidcom2-excerpt.txt](evidence/upstream/vllm/video_pruning_evs_and_vidcom2-excerpt.txt)；[mm_pruner_and_rope_state-excerpt.txt](evidence/upstream/vllm/mm_pruner_and_rope_state-excerpt.txt) | `vidcom2` 当前在 vLLM 中仅支持 `Qwen3-VL`；启用 `--video-pruning-rate` 会触发 host-device sync 且关闭 Encoder CUDA Graph |
| S5 | 面对无限／小时级流式视频，StreamingVLM（`arXiv:2510.09608v2`）以“Attention Sink（`512`）+ 近期文本窗口（`512`）+ 近期视觉窗口（`16 s`）”配合 **Contiguous 3D RoPE**（左移索引防越界）实现单 H100 `8 FPS` 常量显存实时解说；ReKV（`arXiv:2503.00540v1`）则用滑窗编码 + RAM/Disk 卸载（`LLaVA-OV-7B` 约 `18.8 GB/h`）+ 层内均值 Key-Query 检索按需回载历史块应对任意历史提问 | `arXiv:2510.09608v2` §2.1–2.2、§3.3、§3.4.1 Table 4 & §3.4.2 Table 5；`arXiv:2503.00540v1` §3 Eqs. (1)–(3) & §4.5 Table 5 | [paper-notes.md](evidence/paper-notes.md) | 截至 vLLM `42dfe1d2`，StreamingVLM 与 ReKV 属于论文与专用流式引擎架构，尚未合入 vLLM 主干 KV 淘汰器；二者分别对应“无遗忘实时解说”与“事后随机回溯问答” |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-14T11:02:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/vllm-src fetch --depth 1 --no-tags origin main`、`git -C .cache/upstream/vllm-src checkout -B main origin/main`、`git -C .cache/upstream/vllm-src sparse-checkout add vllm/model_executor/layers/rotary_embedding`（退出码 `0`）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a`
- **稳定版本／tag 与默认分支的关系**：`origin` 最新发布标签为 `v0.35.0`（`4cc0dd4cb95e7cbe783e2532778520cfda95b914`）；本节代码路径与符号全部核验于当前 `main` 分支 `42dfe1d2`，同时明确区分已合入 vLLM 主干的动态 FPS / M-RoPE / EVS / VidCom2 能力与尚处于论文研究阶段的 StreamingVLM / ReKV 架构。
- **相关文件、函数、配置与实际执行路径**：
  - `vllm/multimodal/video.py`：`VideoBackend`、`Qwen3VLVideoBackend`、`Qwen2VLVideoBackend.compute_frames_index_to_sample`
  - `vllm/model_executor/models/qwen2_5_vl.py`：`Qwen2_5_VisionPatchEmbed`、`Qwen2_5_VLMultiModalProcessor._get_prompt_updates`、`iter_mm_grid_thw`、`get_mrope_input_positions`、`_postprocess_video_embeds_evs`、`recompute_mrope_positions`、`get_encoder_cudagraph_config`
  - `vllm/model_executor/models/qwen3_vl.py`：`Qwen3VLMultiModalProcessor.get_video_repl`、`mrope_positions_factor`、`_postprocess_video_embeds_evs`、`_get_expanded_positions`、`_get_mrope_input_positions`
  - `vllm/model_executor/layers/rotary_embedding/mrope.py`：`_triton_mrope_forward`、`apply_interleaved_rope`、`MRotaryEmbedding`、`get_next_input_positions`
  - `vllm/multimodal/video_prune/evs.py`：`compute_retained_tokens_count`、`compute_retention_mask`、`compute_mrope_for_media`、`recompute_mrope_positions`
  - `vllm/multimodal/video_prune/vidcom2.py`：`compute_retained_tokens_count`、`compute_retention_mask`
  - `vllm/v1/worker/gpu/model_states/mm_pruning.py`：`MultiModalPruner`
  - `vllm/v1/worker/gpu/mm/rope.py`：`RopeState`、`_prepare_rope_positions_kernel`
- **固定 commit 的源码永久链接**：
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/multimodal/video.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/model_executor/models/qwen2_5_vl.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/model_executor/models/qwen3_vl.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/model_executor/layers/rotary_embedding/mrope.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/multimodal/video_prune/evs.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/multimodal/video_prune/vidcom2.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/v1/worker/gpu/model_states/mm_pruning.py>
  - <https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/v1/worker/gpu/mm/rope.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/vllm/LICENSE)。

## 论文记录与阅读笔记

1. **Qwen2.5-VL 技术报告**：*Qwen2.5-VL Technical Report*（Shuai Bai 等，2025-02-19，`arXiv:2502.13923v1 [cs.CV]`，<https://arxiv.org/abs/2502.13923>）。
2. **EVS 论文**：*Efficient Video Sampling: Pruning Temporally Redundant Tokens for Faster VLM Inference*（Natan Bagrov 等，NVIDIA，2025-10-16，`arXiv:2510.14624v1 [cs.CV]`，<https://arxiv.org/abs/2510.14624>）。
3. **VidCom2 论文**：*Video Compression Commander: Plug-and-Play Inference Acceleration for Video Large Language Models*（Xuyang Liu 等，EMNLP 2025，`arXiv:2505.14454v2 [cs.CV]`，<https://arxiv.org/abs/2505.14454>）。
4. **StreamingVLM 论文**：*StreamingVLM: Real-Time Understanding for Infinite Video Streams*（Ruyi Xu 等，MIT HAN Lab，2025-10-10 / v2 2026-05-31，`arXiv:2510.09608v2 [cs.CV]`，<https://arxiv.org/abs/2510.09608>）。
5. **ReKV 论文**：*Streaming Video Question-Answering with In-context Video KV-Cache Retrieval*（Shangzhe Di 等，ICLR 2025，`arXiv:2503.00540v1 [cs.CV]`，<https://arxiv.org/abs/2503.00540>）。
- 详细阅读笔记与论文实现对照见 [paper-notes.md](evidence/paper-notes.md)。

## 官方文档与其他资料

- vLLM 官方多模态文档 `docs/features/multimodal_inputs.md`（L369–393 Video Token Pruning，固定于 `vllm` `42dfe1d2`，缓存于 `.cache/upstream/vllm-src/docs/features/multimodal_inputs.md`），记录 `--video-pruning-rate`、`--video-pruning-method evs|vidcom2` 及启用剪枝禁用 Encoder CUDA Graph 的约束。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
