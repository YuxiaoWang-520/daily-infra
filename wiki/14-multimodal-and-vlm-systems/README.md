---
chapter: "14-multimodal-and-vlm-systems"
title: "第 14 章：多模态与长视频 VLM 推理与训练系统"
status: completed
published_sections: 5
planned_sections: 0
---

# 第 14 章：多模态与长视频 VLM 推理与训练系统

> 上一章：[第 13 章：AI 存储系统与分级 KV Offload](../13-storage-and-kv-offload/README.md) ｜ [返回全书总目录](../index.md)

## 本章核心问题

把纯文本大语言模型（LLM）扩展为处理图像、高帧率视频与音频的视觉语言模型（VLM／LMM）后，系统瓶颈不再只有自回归阶段的内存带宽和长上下文 KV 容量，而是叠加了**异构多阶段算力冲突与动态视觉序列膨胀**：

- **视觉编码突发与阶段耦合**：ViT 视觉塔（Vision Encoder）以双向注意力、大分辨率稠密计算为主，和后续因果自回归 LLM Prefill、带宽受限 Decode 在算术强度、显存特征与并行策略上截然不同；把它们塞进同一批同步执行会拉高尾延迟（TTFT 与 ITL）并挤占 KV Cache 显存；
- **动态分辨率与词表外特征对齐**：Naive Dynamic Resolution 虽然避免了固定尺寸裁剪导致的细节丢失，却让每张图的视觉 token 数随长宽比剧烈变化，必须通过空间分块合并、`cu_seqlens` 变长打包、Chunked Prefill 边界回退以及内容哈希 Prefix Caching 防止占位符错位与缓存误命中；
- **长视频内存墙与异构训练失衡**：高帧率长视频使视觉 token 膨胀至数万级，引发推理侧 M-RoPE 位置外推、帧采样／视觉剪枝与跨层 KV 卸载问题，也在训练侧造成 DP rank 间视觉／文本样本负载不均与流水线气泡。

本章承接 [第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)、[第 7 章：训练数据流、混合精度与优化动力学](../07-training-data-and-optimization/README.md) 与 [第 13 章：AI 存储系统与分级 KV Offload](../13-storage-and-kv-offload/README.md)，沿着**“多模态推理异构流水与 EPD 分离 → 长视频压缩与多模态 KV 管理 → 多模态分布式训练负载均衡 → 媒体 I/O 与端到端排障”**搭建完整的 VLM 全栈系统视角。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["14.01 VLM 推理异构流水与 EPD<br/>动态分辨率打包、编码缓存与 ECConnector"] --> S2["14.02 长视频与流式 VLM<br/>帧采样、Token 压缩与多模态 KV 管理"]
  S2 --> S3["14.03 多模态分布式训练<br/>视觉/语言异构负载均衡与 Packing"]
  S3 --> S4["14.04 多模态服务化排障<br/>CPU 解码瓶颈、预处理缓存与 OOM 防护"]
  S4 --> S5["14.05 异构批处理与双级缓存协同<br/>阶段预算、原子回滚与联合路由"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `14.01` | 已发布 | [多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？](01-vlm-inference-pipeline-and-epd/README.md) | Naive Dynamic Resolution、`2×2` Patch Merger、`cu_seqlens`、占位符切片、`EncoderCacheManager`、`ECConnector`、EPD 分离与 IRP | `01.01`、`02.07`、`04.03`、`04.05`、`04.06`、`04.08` |
| `14.02` | 已发布 | [长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？](02-long-video-and-streaming-vlm/README.md) | 动态 FPS、3D Conv Tube、M-RoPE、`EVS`/`VidCom2`、`MultiModalPruner`、`StreamingVLM`、`ReKV` | `14.01`、`13.01` |
| `14.03` | 已发布 | [多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？](03-vlm-distributed-training-and-packing/README.md) | 异构 PP/TP 切分、DP 模态负载均衡、打包 `cu_seqlens`、冻结／解冻梯度同步 | `05.05`、`07.03`、`14.01` |
| `14.04` | 已发布 | [多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？](04-vlm-serving-media-io-and-oom/README.md) | 媒体解码异步流水、`mm_processor_cache` P0/P1 漂移、`encoder_cache_size`／`mm_ipc_gpu_memory_gb` 限流、TTFT 拆解排障 | `07.01`、`12.04`、`14.01` |
| `14.05` | 已发布 | [多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？](05-vlm-heterogeneous-batching-and-dual-cache-coordination/README.md) | 阶段级批处理、ViT DP 分块、ElasticMM $bt(i)$、`DecodeAdmitCap`、`plan_evictions` 回滚、`ECCPUConnector`/`ECTiering` 预留回收与双事件联合路由 | `04.06`、`14.01`、`14.04` |

## 本章核心机制与取舍对照

| 方案／机制 | 解决的核心瓶颈 | 成立前提 | 代价与失效边界 | 对应小节 |
| --- | --- | --- | --- | --- |
| **动态分辨率 `2×2` 宏块重排 + `cu_seqlens` 打包** | 消除固定尺寸缩放的细节丢失与多图零填充算力浪费 | 预处理与 2D-RoPE 同步按 `(h/2, 2, w/2, 2).permute(0,2,1,3)` 重排；使用变长注意力核 | 极大分辨率下全图注意力仍呈 $O(N^2)$，需配合 Qwen2.5-VL 窗口注意力与 `reverse_indices` | `14.01` |
| **内容哈希前缀缓存 + `EncoderCacheManager`** | 消除多轮或共享底图重复 ViT 前向，避免相同 `<\|image_pad\|>` token ID 碰撞误命中 | KV 块哈希混入 `("mm", mm_hash, rel_offset)`；多处引用正确累加 `request_hash_refs` | 高基数一次性图命中率低时仅占缓存槽位；`disable_chunked_mm_input=True` 需整图凑齐预算 | `14.01` |
| **EPD 三阶段解耦 + `ECConnector` + 多 Worker IRP** | 隔离 ViT 脉冲对 Decode ITL 的长尾干扰，释放 Prefill KV 显存并并行压低多图 TTFT | `MME` 权重／激活足够显著且存在高带宽互联（如 RDMA）；配合多编码实例 IRP 分发 | 轻量图像下传输序列化延迟可能抵消收益；无法突破 LLM 上下文长度上限（OOCL）；`ECMooncakeConnector` 要求 Producer 保持 `TP/PP/DP=1` | `14.01` |
| **动态 FPS + `Conv3d` Tube + 物理时间／交错 M-RoPE** | 控制 ViT 输入帧数并使时间位置编码对齐物理秒数及均衡频段 | 输入容器提供稳定 `fps`；视频帧对齐 `temporal_patch_size=2` 合并 | `_MAX_FRAMES=768` 截断超长视频；低采样率可能漏掉瞬时动作 | `14.02` |
| **EVS／VidCom2 后编码剪枝 + `MultiModalPruner`** | 裁剪静态背景 patch 压低 LLM Prefill TTFT 与 KV 容量 | 支持 `SupportsMultiModalPruning`；高剪枝率下建议配合随机比例 Uptraining | 不减少 ViT 自身计算，禁用 Encoder CUDA Graph；依然随流时长线性增长 | `14.02` |
| **StreamingVLM 紧凑窗 vs. ReKV 卸载检索** | 突破无限／小时级视频流的 KV 显存墙与 RoPE 分布外崩坏 | 连续实时解说选 `Sink+Window+Contiguous 3D RoPE`；随机历史 QA 选滑窗卸载+层内均值检索 | StreamingVLM 丢弃早期视觉细节；ReKV 需承担 `4–19 GB/h` 卸载带宽与秒级 QA 回载延迟 | `14.02` |
| **异构并行网格 + 冻结感知 PP + 批重排** | 解决 ViT／LLM 并行尺度失配、冻结反向气泡与样本长尾拖慢 DP/1F1B | 模块间满足 `(DP_lm*M) % DP_enc == 0`；批内 LPT 需损失可交换；按 $F_l+B_{wl}[\neg f]+B_{dl}p$ 切分 | 非共置跨网格存在 Bridge P2P 延迟；冻结策略切换后需重新切分阶段；`MimoModel` 在 `Megatron-LM` 仍属实验性 | `14.03` |
| **双空间 `THD` Packing + 零锚点／部分参与补偿** | 兼顾 ViT 双向与 LLM 因果边界，防止纯文本微批引发 DDP 死锁或梯度缩水 | 截断后必须同步 `clamp+去重` `cu_seqlens` 并同步视觉留存长度；纯 `SUM/N_global` 下不叠加 $D_{\text{vis}}/k$ | 开启 `--mimo-encoder-ddp-overlap` 时仍要求所有编码器 rank 每微批执行反向 | `14.03` |
| **GPU 融合归一化 + `ShmTensorArena` + `pynvvideocodec` 门控** | 缓解 `_mm_executor(1)` 序列化与解码 CPU/PCIe 瓶颈并隔离前端 VRAM 争抢 | `mm_device_do_normalize=True` 仅传 `uint8`；NVDEC 设 `--mm-ipc-gpu-memory-gb` 与 `3×` 租约 | `pynvvideocodec` 按 `A` 倍进程数占用 `~1.8 GiB` CUDA 上下文；`ShmTensorArena` 属实验性且仅限同机多 TP | `14.04` |
| **镜像 LRU 批量失效 + 编码预算剖析** | 避免 P0/P1 多哈希漂移乒乓活锁，拦截多图突发 OOM | 单 API 或外部 LB 下启用镜像 LRU/SHM；保持开启 `profile_encoder_cache` 与 `--limit-mm-per-prompt` | 多 API / 内部 LB 多 DP 静默退化为 `processor_only`（内存 `×(A+DP)`）；`--skip-mm-profiling` 需手动调低 KV 水位 | `14.04` |
| **阶段级批处理 + ViT DP 分块 + `DecodeAdmitCap`** | 消除 ViT 脉冲导致的 Decode Generation Stall 并稳住 TPOT | 按 Decode → Prefill($\tau_t$) → Encode($\tau_e$) 装批或拆出 E 池；D 端设 `k` 与 `max_wait_ms` | 单图耗时超 `tpot_slo_ms` 时共置无法单步隔离；`DecodeAdmitCap` 禁止与 PP 及 decode host receive 同开 | `14.05` |
| **双级原子回滚 + CPU 预留回收 + 联合事件路由** | 防止部分前缀命中死锁、KV OOM 误驱逐 EC 及 EPD 双算浪费 | `plan_evictions` 与 `allocate_slots` 联动；`ECCPUScheduler` 回收 KV 阻塞者；订阅 `KVEvents` + `ECEvents` | 启用二级文件系统预取时必须关闭 P2P 准入预留（`enable_admission_reservations=fs_config is None`）；`SIGKILL` 需手工清理 `/dev/shm` | `14.05` |

## 跨章衔接

- **前置准备**：建议先阅读 [第 1 章：`01.01` 张量 `shape`／`stride` 与连续性](../01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md)、[第 4 章：`04.05` Chunked Prefill](../04-inference-serving/05-chunked-prefill-interference/README.md)、[第 4 章：`04.06` Prefix Caching](../04-inference-serving/06-prefix-cache-safe-reuse/README.md) 与 [第 4 章：`04.08` PD 分离](../04-inference-serving/08-prefill-decode-disaggregation/README.md)。
- **后续延伸**：分布式编码缓存跨机传输可对照 [第 13 章：`13.02` 分布式 KV Cache 池](../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md) 与 [第 9 章：`09.02` RDMA Verbs 与 GPUDirect](../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md)。
