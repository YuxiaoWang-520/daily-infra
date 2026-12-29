# 参考资料与证据

主题：多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？

检索时间：`2026-12-29T11:02:00+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 视觉编码、Prefill、Decode 三阶段在单卡 H800（LLaVA-1.5-7B）上的批大小饱和点截然不同（Encode `~6`、Prefill `1`、Decode `~512`）；纯文本 chunked prefill 遇整图编码脉冲会产生 generation stall；Stage-Level Batching 离线标定 $\tau_t$ 与 $\tau_e$ 并严格按 Decode → Prefill → Encode 顺序装批 | `arXiv:2505.12658v1`（HydraInfer）§3.1 Table 2 & Fig. 5、§3.2 Fig. 6–7、§4.2 Algorithm 1、§4.3–4.4 | [paper-notes.md](evidence/paper-notes.md) | 论文实验在单机 `8×H800 NVLink` 上评测，页式统一 `Image Cache` 为论文原型设计 |
| S2 | 生产多模态流量相对纯文本具有明显突发尖峰；ElasticMM 用贪心策略最大化模态组间最小突发容忍度 $bt(i)=N_i^{\text{peak}}/N_i^{\text{avg}}$，以 DP 为单位按收益代价公式执行弹性抢占，并把媒体嵌入 LRU 与混合前缀树拆成两级缓存 | `arXiv:2507.10069v1`（ElasticMM）§2.3 Fig. 2、§3.1 Eq. (1)、§3.2 Eqs. (2)–(3)、§3.3、§4.1–4.3 | [paper-notes.md](evidence/paper-notes.md) | 基于 `vLLM v0.6.6` 扩展，评测限于单机 `8×A800 80GB`，作者注明多机通信留待未来工作 |
| S3 | EPD 分离将多模态推理拆为 `E`、`P`、`D` 独立实例池（含 `E+PD` 与 `E+P+D`）并配合无通信 IRP 与异步迁移；在 `InternVL2-26B` 10 张 4K 图下可把 Prefill 可用 KV 占比从 36% 提到 80%（2.2×） | `arXiv:2501.05460v1`（EPDServe）§3.2 Eqs. (1)–(5)、§3.3.2–3.3.3 Eq. (6)、§5.3 Table 4 | [paper-notes.md](evidence/paper-notes.md)；[14.01 论文笔记](../01-vlm-inference-pipeline-and-epd/evidence/paper-notes.md) | 论文基线为 `vLLM 0.6.1.post1`（eager，`gpu_memory_utilization=0.5`） |
| S4 | SGLang 通过 `_partition_image_miss_chunks` / `_partition_dp_image_miss_chunks` 按 `SGLANG_MM_VIT_MAX_PATCHES_PER_CALL` 切分 ViT 缺失批并采用快速上界 `(total + (dp_shards - 1) * max_cost) // dp_shards <= max_patches_per_rank` 校验 DP 均衡；PD Decode 侧通过 `DecodeAdmitCap`（`k`、`max_wait_ms`、`front_resumed` 与 CPU group `MAX-reduce`）防过度并发冲垮 TPOT | `sglang` (`2c38b13c`) `python/sglang/srt/managers/mm_schedule.py` L600–860；`python/sglang/srt/disaggregation/admit_cap.py` L1–202 | [mm_schedule_cache_admit-excerpt.txt](evidence/upstream/sglang/mm_schedule_cache_admit-excerpt.txt) | `DecodeAdmitCap` 拒绝与 PP 及 decode host receive 同时启用（防 collective 死锁或槽位错位） |
| S5 | vLLM V1 调度器用 `EncoderCacheManager.plan_evictions` 配合 `KVCacheManager.allocate_slots` 实现原子化推测驱逐与回滚（`try_rollback_allocations`、`rollback_pending_loads`、`restore_unused_evictions`）；当 KV 前缀命中落入图像内部（`num_computed_tokens >= start_pos`）而 EC 缺失时置 `num_new_tokens=0` 并 `free()` 跳过当前步（`skip_request` 暂存并于步末放回 `waiting` 队首），防止队头死锁；SGLang 另用 `MediaPrefixIdentity`（`prefix_identity.py`）对已验证因果架构维护媒体前缀边界（非因果模型在调用方做整请求隔离），用 `media_prefix_for_prompt`（`mm_prefix_key.py` L19–91）在越界、重叠、非图像模态或 pad 失配（`unsafe < len(ids)`）时以 `sglang-mm-opaque-suffix-v1` 隔离尾部，并用 `MediaCacheProof`（`mm_cache_proof.py` L1–98，含 L18 `_PROOF_TAG = 3 << 61`）做整页 Radix 证明 | `vllm` (`435d0b6e`) `vllm/v1/core/encoder_cache_manager.py` L132–222、L262–383；`vllm/v1/core/sched/scheduler.py` L935–1089、L1197–1209、L1585–1705、L1868–1892、L2329–2417、L2513–2673；`sglang` (`2c38b13c`) `python/sglang/srt/multimodal/cache/prefix_identity.py` L13–127；`python/sglang/srt/managers/mm_prefix_key.py` L19–91；`python/sglang/srt/managers/mm_cache_proof.py` L1–98 | [scheduler_ec_kv_coordination-excerpt.txt](evidence/upstream/vllm/scheduler_ec_kv_coordination-excerpt.txt)；[mm_schedule_cache_admit-excerpt.txt](evidence/upstream/sglang/mm_schedule_cache_admit-excerpt.txt) | `MediaPrefixIdentity` 仅对已验证因果解码路径开放（如 `Qwen2_5_VLForConditionalGeneration` 等）；`mm_prefix_key.py` 的透明尾部隔离针对不可信偏移／非图像 Span |
| S6 | vLLM 分级编码缓存支持 GPU → CPU `/dev/shm`（`ECCPUConnector`，NIXL/MoRI-IO READ）→ 本地文件系统二级池（`ECTieringScheduler`/`ECTieringManager`）或跨编码器 `ECMooncakeConnector`（`cross_encoder_cache`）；`ECCPUScheduler` 允许从被 LoRA 或外部 KV 查找阻塞的等待者回收预留并用最小堆恢复原 FIFO 序号，而 `ECTieringScheduler` 在启用二级文件池时关闭 P2P 预留以防双锁死锁；`disagg_encoder.md`（`Cross-Encoder Output Reuse` 节）明确指出 P 命中前缀 KV 不会自动阻止代理向 E 派发媒体，需靠 `ECEvents` + `KVEvents` 联合感知 | `vllm` (`435d0b6e`) `vllm/distributed/ec_transfer/ec_connector/cpu/scheduler/__init__.py` L575–785；`cpu/metrics.py` L120–150；`tiering/config.py` L80–180；`tiering/scheduler.py` L55–134；`tiering/manager.py` L115–295；`mooncake/config.py` L75–105；`mooncake/metrics.py` L35–65；`docs/features/disagg_encoder.md` L379–436、L475–515、L680–746、L778–859；`sglang` (`2c38b13c`) `python/sglang/srt/mem_cache/multimodal_cache.py` L76–218 | [ec_connector_cpu_tiering-excerpt.txt](evidence/upstream/vllm/ec_connector_cpu_tiering-excerpt.txt)；[mm_schedule_cache_admit-excerpt.txt](evidence/upstream/sglang/mm_schedule_cache_admit-excerpt.txt) | `ECCPUConnector` 目前无 GPU 上下文外清理守护，进程被 `SIGKILL` 需手工清理 `/dev/shm/vllm_ec_*.mmap`；`ECMooncakeConnector` 要求 Producer 保持 `TP/PP/DP=1`；`cpu/metrics.py` 与 `mooncake/metrics.py` 注册计数器基名，Prometheus 导出自动追加 `_total` 后缀 |

## 源码记录

### 1. vLLM 官方仓库

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-29T11:02:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/vllm-src pull --ff-only`（退出码 `0`）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`435d0b6e032d4b4f36589b93774c0b8d806c1bef`（提交时间 `2026-12-29 10:32:33 +0800`）
- **稳定版本／tag 与默认分支的关系**：浅克隆缓存内最新可见标签为 `proto-v0.7.0`；本文所有 `EncoderCacheManager`、`ECTieringScheduler`、`ECCPUScheduler`、`ECAsyncLoadScheduler` 与 `Scheduler` 符号及行号均明确核验自 `main` 分支 `435d0b6e`。
- **固定 commit 的源码永久链接**：
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/v1/core/encoder_cache_manager.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/v1/core/sched/scheduler.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/base.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/async_loading.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/cpu/scheduler/__init__.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/tiering/scheduler.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/vllm/distributed/ec_transfer/ec_connector/tiering/manager.py>
  - <https://github.com/vllm-project/vllm/blob/435d0b6e032d4b4f36589b93774c0b8d806c1bef/docs/features/disagg_encoder.md>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/vllm/LICENSE)。

### 2. SGLang 官方仓库

- **官方仓库与远端 URL**：`https://github.com/sgl-project/sglang.git`
- **获取时间及 UTC offset**：`2026-12-29T11:03:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/sglang pull --ff-only` 与 `git -C .cache/upstream/sglang sparse-checkout add python/sglang/srt/multimodal python/sglang/srt/disaggregation python/sglang/srt/managers docs`（退出码 `0`）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`2c38b13c80931804c166c8008908f257ed25950a`（提交时间 `2026-12-28 18:47:47 -0800`）
- **稳定版本／tag 与默认分支的关系**：浅克隆未拉取 tag（`git describe` 无 tag）；所有代码定位均基于当前 `main` 分支 `2c38b13c`。
- **固定 commit 的源码永久链接**：
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_schedule.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/disaggregation/admit_cap.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/mem_cache/multimodal_cache.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/multimodal/cache/prefix_identity.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_prefix_key.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/managers/mm_cache_proof.py>
  - <https://github.com/sgl-project/sglang/blob/2c38b13c80931804c166c8008908f257ed25950a/python/sglang/srt/disaggregation/encoder/server.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/sglang/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/sglang/LICENSE)。

## 论文记录与阅读笔记

1. **HydraInfer**：*HydraInfer: Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving*（Xianzhe Dong 等，2025-05-19，`arXiv:2505.12658v1 [cs.DC]`，<https://arxiv.org/abs/2505.12658>），重点核对 §3.1 Table 2 & Fig. 5、§3.2 Fig. 6–7、§4.2 Algorithm 1、§4.3–4.4 与 §5。
2. **ElasticMM**：*ElasticMM: Efficient Multimodal LLMs Serving with Elastic Multimodal Parallelism*（Zedong Liu 等，2025-07-14，`arXiv:2507.10069v1 [cs.DC]`，<https://arxiv.org/abs/2507.10069>），重点核对 §2.3 Fig. 2、§3.1 Eq. (1)、§3.2 Eqs. (2)–(3)、§3.3 与 §4。
3. **EPDServe**：*Efficiently Serving Large Multimodal Models Using EPD Disaggregation*（Gursimran Singh 等，2024-12-25，`arXiv:2501.05460v1 [cs.DC]`，ICML 2025，<https://arxiv.org/abs/2501.05460>），重点核对 §3.2–3.3 与 §5.3 Table 4。
- 详细阅读笔记、公式假设及与生产引擎差异对照见 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
