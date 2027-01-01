# 选题路线与连载规划

本仓库采用**“先立章纲、按章连载、总分收束”**的教科书推进方式，避免每天跨领域零散选题：

1. **开启新专题章前**，先在 `wiki/<CC>-<chapter-slug>/README.md` 建立章总览，规划 4—8 节循序渐进的目录树与前置依赖。
2. **工作日日更优先连续推进当前活跃章**，每天攻克一节并同步更新章总览、上下节导航、`wiki/index.md` 和 `wiki/changelog.md`。
3. **一章闭环后**，补齐章总览里的横向对比总结，再切换至下一活跃章或补齐已有章节的扩展小节。

---

## 全书主干与已发布总览（第 1—14 章，截至 `2027-01-01` 共 85 篇已发布）

截至 `2027-01-01`，AI Infra 教科书第 1—14 章核心主干已全部成形闭环，并已完成第 4 章扩展 `04.10`、`04.11`、`04.12`、第 3 章扩展 `03.04`、第 6 章扩展 `06.06`、第 11 章扩展 `11.05`、`11.06`、第 12 章扩展 `12.05`、`12.06`、`12.07`、第 13 章扩展 `13.05` 与第 14 章扩展 `14.05`（`85` 篇完整小节均通过两轮技术／教学审查、独立 Python 代码审查与全库自动化核验并同步上线）：

| 章节 | 章总览入口 | 已发布／规划 | 核心覆盖主线 |
| --- | --- | --- | --- |
| 第 1 章 | [张量布局与数值表示](wiki/01-tensor-and-numerics/README.md) | 3／3 | `shape`／`stride`／连续性 → 广播零 stride 与物化 → FP32／BF16／FP16 范围与误差 |
| 第 2 章 | [GPU 执行模型与核心算子](wiki/02-gpu-and-kernels/README.md) | 7／7 | Roofline → SIMT 映射 → 异步计时 → GEMM 分块 → Tensor Core → 算子融合 → FlashAttention |
| 第 3 章 | [编译、运行时与显存管理](wiki/03-compiler-runtime-and-memory/README.md) | 4／4 | CUDA Graph → `torch.compile` guards → CUDA caching allocator → Symbolic Shapes／Inductor 融合与 `ModularIndexing`／`CUDAGraphTrees`（衔接[训练代码到芯片全景](knowledge/2026/11/2026-11-16-training-code-to-silicon/README.md)） |
| 第 4 章 | [大模型推理引擎与服务调度](wiki/04-inference-serving/README.md) | 12／12 | Prefill／Decode → KV 容量与 GQA → Paged KV → Continuous Batching → Chunked Prefill → Prefix Caching → 在线压测 Goodput → PD 分离 → 投机解码 → 树状校验与异步 Agentic 调度 → Agent 沙箱隔离、TTL 保留与局部失效复用 → 量化 KV 与投机采样协同调度 |
| 第 5 章 | [分布式并行与集合通信](wiki/05-distributed-parallelism/README.md) | 8／8 | DDP → AllReduce 环／树与拓扑 → FSDP／ZeRO → TP → PP → CP → MoE／EP AllToAll → DeepEP／DualPipe 重叠 |
| 第 6 章 | [训练显存、容错恢复与性能观测](wiki/06-training-memory-and-reliability/README.md) | 6／6 | 训练显存账本 → 激活重算 → Checkpoint 恢复 → 异步 Checkpoint → Profiler 时间轴 → 长上下文 CP／VMM／异步落盘联合调优 |
| 第 7 章 | [训练数据流、混合精度与优化动力学](wiki/07-training-data-and-optimization/README.md) | 7／7 | DataLoader → 分片 Shuffle → Sequence Packing → AMP 跳步 → AdamW → 全局梯度裁剪 → LR 时钟 |
| 第 8 章 | [模型量化原理、算法与工程落地](wiki/08-quantization/README.md) | 7／7 | 量化基础与粒度 → 离群值与 SmoothQuant／旋转 → W4A16（GPTQ／AWQ）→ FP8 与缩放 → 量化 GEMM 布局 → KV Cache 量化 → Blackwell FP4 微缩放 |
| 第 9 章 | [集群互联、RDMA 网络与集合通信调优](wiki/09-networking-and-rdma/README.md) | 4／4 | 机内 PCIe／NVLink／NVSwitch → RDMA Verbs 与 GPUDirect → RoCEv2 无损拥塞控制 → NCCL 算法选型与掉速排障 |
| 第 10 章 | [后训练与强化学习系统（RLHF／GRPO Infra）](wiki/10-post-training-and-rl-infra/README.md) | 4／4 | SFT／DPO／PPO／GRPO 多角色架构 → Colocate／分离与 VMM 卸载 → 跨引擎权重同步 → 长尾 Rollout 与异步流水线 |
| 第 11 章 | [自定义 Kernel、Triton 与底层性能调优](wiki/11-kernel-engineering-and-triton/README.md) | 6／6 | Triton Block 编程与 IR → RMSNorm／RoPE／Fused CrossEntropy → 软件流水线／TMA／Warp 分工 → 数值验收、Autotune 与 NCU → Inductor 模板、Mix-Order Reduction 与多架构调优 → MoE 低延迟 EP 与 FP8 块级缩放融合 |
| 第 12 章 | [大规模集群调度、故障自愈与可靠性](wiki/12-cluster-reliability-and-scheduling/README.md) | 7／7 | 集群筛卡与静默计算错误 SDC → 慢卡与 NCCL Hang（Flight Recorder）→ 弹性容错与 ETTR／Goodput → KV 路由、自动扩缩容与成本建模 → 动态容错与自适应 Checkpoint 节拍协同 → 多租户弹性池与 SLO 混部调度 → 训练-推理统一可观测平台与全链路 SLO 归因 |
| 第 13 章 | [AI 存储系统与分级 KV Offload](wiki/13-storage-and-kv-offload/README.md) | 5／5 | 分级 KV Cache 卸载（DRAM／CXL／NVMe／GDS）→ 分布式 KV 池（Mooncake Store／LMCache P2P）→ 训练数据分布式缓存（MDS／JuiceFS／CoorDL／Quiver）→ 并行存储 Checkpoint I/O（Lustre／3FS／S3）→ 多租户盐值命名空间、热点配额与长上下文回源隔离 |
| 第 14 章 | [多模态与长视频 VLM 推理与训练系统](wiki/14-multimodal-and-vlm-systems/README.md) | 5／5 | 视觉 Encoder 异构流水、动态分辨率打包、编码缓存、EPD 分离、长视频流式压缩／KV 管理、异构分布式训练／Packing、媒体 I/O 排障与异构批处理／双级弹性缓存协同 |

---

## 当前活跃连载章与下一篇候选

- **当前章进度**：[第 12 章：大规模集群调度、故障自愈与可靠性](wiki/12-cluster-reliability-and-scheduling/README.md) 已完成 `12.07` 进阶扩展（全书已发布 `85` 篇）；第 1—14 章全书主干已全部闭环。
- **下一工作日候选**：`12.08` — 大规模异构推理集群 PD 角色弹性转换与带宽治理（在线波峰波谷下 Prefill 与 Decode 池动态扩缩切换的权重热加载、KV 租约排空与 RDMA 带宽隔离）。

| 候选方向 | 建议归属 | 核心扩展问题 | 所需基础 |
| --- | --- | --- | --- |
| 大规模异构推理集群 PD 角色弹性转换与带宽治理 | 第 12 章 `12.08`（优先候选） | 在线波峰波谷下 Prefill 与 Decode 池动态扩缩切换的权重热加载、KV 租约排空与 RDMA 带宽隔离 | `04.08`、`12.04`、`12.06` |
| 面向百万上下文的训练-推理共享分层存储池与预取协同 | 第 13 章 `13.06` | 训练 Checkpoint 与超长序列 KV Offload 共享并行存储池下的带宽优先级、缓存逐出防污染与 QoS 隔离 | `12.07`、`13.04`、`13.05` |

---

## 持续扩展的选题原则

1. **体系优先，不凑孤立小点**：任何新题必须先明确它属于哪一章、承接哪一节、指向哪一节；新领域先建章总览再开写第一节。
2. **前置充分，逐层推进**：不在前置基础缺失时跳跃讲前沿变体；若新题依赖某基础，优先补齐对应章节。
3. **工程价值导向**：每个问题必须直接影响容量、吞吐、延迟、数值正确性、成本或可靠性中的至少一项。
4. **勘误与版本演进**：已发布小节发现错误时直接补充勘误并同步更新 `review.md`；上游实现演进时标清版本差异，必要时在同章内新增进阶小节。
