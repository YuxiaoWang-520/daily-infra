# AI Infra 知识全书（总目录）

本 Wiki 采用教科书式**“全书总览 → 专题章总览 → 有序小节”**的三层总分结构。每章先通过 `README.md` 给出核心矛盾、知识地图与概念对照，再由各小节沿着“小例子 → 自然疑问 → 推导 → 固定版本源码与论文 → 工程取舍 → 可运行代码练习”逐层展开。

- 已发布小节：**85 篇**（覆盖全书第 1—14 章，均通过两轮审查、独立 Python 代码审查与本地代码验证）；尚未通过审查的草稿与规划中小节不计入已发布数。
- 全书进度：第 1—14 章核心主干已全部成形闭环，后续将按需求扩展高阶专题与勘误演进（详见 [选题路线](../ROADMAP.md)）。
- 按日期查看每日发布记录与历史序号对照：[日更发布日志（Changelog）](changelog.md)。
- 按需脱敏沉淀的工作实战专题：[按需技术知识索引](../knowledge/index.md)。

## 全书知识体系地图

```mermaid
flowchart TB
  C1["第 1 章：张量布局与数值表示<br/>01.01—01.03（3 节）"] --> C2["第 2 章：GPU 执行模型与核心算子<br/>02.01—02.07（7 节）"]
  C2 --> C3["第 3 章：编译、运行时与显存管理<br/>03.01—03.04（4 节）"]
  C2 --> C4["第 4 章：大模型推理引擎与服务调度<br/>04.01—04.12（12 节）"]
  C3 --> C4
  C2 --> C5["第 5 章：分布式并行与集合通信<br/>05.01—05.08（8 节）"]
  C3 --> C6["第 6 章：训练显存、容错恢复与性能观测<br/>06.01—06.06（6 节）"]
  C5 --> C6
  C5 --> C7["第 7 章：训练数据流、混合精度与优化动力学<br/>07.01—07.07（7 节）"]
  C6 --> C7
  C1 -. "数值与误差基础" .-> C8["第 8 章：模型量化原理、算法与工程落地<br/>08.01—08.07（7 节）"]
  C2 -. "Roofline 与 Tensor Core" .-> C8
  C4 -. "推理带宽与 KV 容量" .-> C8
  C5 -. "物理拓扑与 RDMA 调优" .-> C9["第 9 章：集群互联、RDMA 网络与集合通信调优<br/>09.01—09.04（4 节）"]
  C4 -. "PD 分离 KV 传输" .-> C9
  C4 -. "Rollout 推理引擎" .-> C10["第 10 章：后训练与强化学习系统<br/>10.01—10.04（4 节）"]
  C7 -. "训练状态与优化器" .-> C10
  C9 -. "跨引擎权重同步" .-> C10
  C2 -. "算子融合与硬件流水" .-> C11["第 11 章：自定义 Kernel、Triton 与底层性能调优<br/>11.01—11.06（6 节）"]
  C3 -. "编译后端与图捕获" .-> C11
  C6 -. "容错与时间轴观测" .-> C12["第 12 章：大规模集群调度、故障自愈与可靠性<br/>12.01—12.07（7 节）"]
  C9 -. "网络与 NCCL 排障" .-> C12
  C4 -. "多机推理路由与成本" .-> C12
  C4 -. "长上下文 KV 卸载" .-> C13["第 13 章：AI 存储系统与分级 KV Offload<br/>13.01—13.05（5 节）"]
  C7 -. "训练数据集缓存" .-> C13
  C6 -. "Checkpoint 并行落盘" .-> C13
  C12 -. "多机路由与存储经济性" .-> C13
  C4 -. "VLM 动态打包与 EPD" .-> C14["第 14 章：多模态与长视频 VLM 系统<br/>14.01—14.05（5 节）"]
  C7 -. "多模态训练与 Packing" .-> C14
  C13 -. "长视频 KV 与介质扩展" .-> C14
```

## 推荐学习路线

- **全栈通读（从零到一）**：按第 1 章 → 第 2 章 → 第 3 章 → 第 4 章 → 第 5 章 → 第 6 章 → 第 7 章 → 第 8 章 → 第 9 章 → 第 10 章 → 第 11 章 → 第 12 章 → 第 13 章 → 第 14 章顺序推进。
- **推理引擎、量化与服务经济路线**：第 1 章 → 第 2 章（重点 `02.01`、`02.04`、`02.05`、`02.07`）→ 第 3 章（`03.01`、`03.03`）→ 第 4 章 → 第 8 章 → 第 9 章（`09.02`—`09.04`）→ 第 12 章（`12.04`）→ 第 13 章（`13.01`—`13.02`）→ 第 14 章（`14.01`—`14.02`、`14.04`）。
- **大规模分布式训练、后训练 RL 与可靠性路线**：第 1 章 → 第 2 章 → 第 3 章 → 第 5 章 → 第 6 章 → 第 7 章 → 第 9 章 → 第 10 章 → 第 12 章（`12.01`—`12.03`）→ 第 13 章（`13.03`）。
- **单卡算子、Triton 与底层性能路线**：第 1 章 → 第 2 章 → 第 3 章（含[一段训练代码怎样落到芯片](../knowledge/2026/11/2026-11-16-training-code-to-silicon/README.md)）→ 第 8 章（`08.04`、`08.05`）→ 第 11 章 → 第 12 章（`12.01`）。

## 章节总览

| 章节 | 专题名称 | 状态 | 已发布／规划 | 核心关注的问题域 |
| --- | --- | --- | --- | --- |
| 第 1 章 | [张量布局与数值表示](01-tensor-and-numerics/README.md) | 已成形 | 3／3 | storage／stride、广播物化、FP32／BF16／FP16 范围与误差 |
| 第 2 章 | [GPU 执行模型与核心算子](02-gpu-and-kernels/README.md) | 已成形 | 7／7 | Roofline、SIMT 映射、异步计时、GEMM 分块、Tensor Core、算子融合、FlashAttention |
| 第 3 章 | [编译、运行时与显存管理](03-compiler-runtime-and-memory/README.md) | 已成形 | 4／4 | CUDA Graph、`torch.compile` guards、CUDA caching allocator、Symbolic Shapes／Inductor 融合／CUDAGraphTrees |
| 第 4 章 | [大模型推理引擎与服务调度](04-inference-serving/README.md) | 已成形 | 12／12 | Prefill／Decode、KV 容量与 GQA、PagedAttention、Continuous Batching、Chunked Prefill、Prefix Caching、压测 Goodput、PD 分离、投机解码、树状校验、Agent 沙箱隔离与量化投机协同调度 |
| 第 5 章 | [分布式并行与集合通信](05-distributed-parallelism/README.md) | 已成形 | 8／8 | DDP、AllReduce 拓扑、FSDP／ZeRO、TP、PP、CP、MoE／EP AllToAll、DeepEP／DualPipe 重叠 |
| 第 6 章 | [训练显存、容错恢复与性能观测](06-training-memory-and-reliability/README.md) | 已成形 | 6／6 | 训练显存账本、激活重算、Checkpoint 恢复、异步暂存落盘、Profiler 时间轴与长上下文 CP/VMM/异步落盘联合调优 |
| 第 7 章 | [训练数据流、混合精度与优化动力学](07-training-data-and-optimization/README.md) | 已成形 | 7／7 | DataLoader、分片 Shuffle、Sequence Packing、AMP 跳步、AdamW、全局梯度裁剪、LR 时钟 |
| 第 8 章 | [模型量化原理、算法与工程落地](08-quantization/README.md) | 已成形 | 7／7 | 量化基础与粒度、离群值与 SmoothQuant／旋转、W4A16（GPTQ／AWQ）、FP8、量化 GEMM、KV 量化、Blackwell FP4 微缩放 |
| 第 9 章 | [集群互联、RDMA 网络与集合通信调优](09-networking-and-rdma/README.md) | 已成形 | 4／4 | 机内 PCIe／NVLink／NVSwitch、RDMA Verbs 与 GPUDirect、RoCEv2 无损拥塞控制、NCCL 算法与掉速排障 |
| 第 10 章 | [后训练与强化学习系统（RLHF／GRPO Infra）](10-post-training-and-rl-infra/README.md) | 已成形 | 4／4 | SFT／DPO／PPO／GRPO 多角色架构、Colocate／分离与 VMM 卸载、跨引擎权重同步、长尾 Rollout 与异步流水线 |
| 第 11 章 | [自定义 Kernel、Triton 与底层性能调优](11-kernel-engineering-and-triton/README.md) | 已成形 | 6／6 | Triton Block 编程与 IR、RMSNorm／RoPE／Fused CrossEntropy、软件流水线／TMA／Warp 分工、数值验收与 NCU 剖析、Inductor 模板／Mix-Order／多架构调优、MoE 低延迟 EP 与 FP8 缩放融合 |
| 第 12 章 | [大规模集群调度、故障自愈与可靠性](12-cluster-reliability-and-scheduling/README.md) | 已成形 | 7／7 | 集群筛卡与静默计算错误 SDC、慢卡与 NCCL Hang（Flight Recorder）、弹性容错与 ETTR／Goodput、KV 路由／扩缩容与成本建模、动态容错与自适应 Checkpoint 节拍协同、多租户弹性池与 SLO 混部调度、训练-推理统一可观测平台与全链路 SLO 归因 |
| 第 13 章 | [AI 存储系统与分级 KV Offload](13-storage-and-kv-offload/README.md) | 已成形 | 5／5 | 分级 KV Cache 卸载（DRAM／CXL／NVMe／GDS）、分布式 KV 池、训练数据分布式缓存、并行文件系统 Checkpoint I/O 与多租户沙箱全局编排 |
| 第 14 章 | [多模态与长视频 VLM 推理与训练系统](14-multimodal-and-vlm-systems/README.md) | 已成形 | 5／5 | 视觉 Encoder 异构流水、动态分辨率打包、编码缓存、EPD 分离、长视频流式 KV、异构分布式训练／Packing、媒体 I/O 排障与异构批处理／双级弹性缓存协同 |

---

## 全书已发布小节清单（共 85 篇）

### [第 1 章：张量布局与数值表示](01-tensor-and-numerics/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `01.01` | 2026-10-22 | [Tensor 的 shape 一样，为什么 view、复制和访问方式仍然不同？](01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md) | Tensor、内存布局、PyTorch、Attention 布局 | 无，从零开始 |
| `01.02` | 2026-10-22 | [广播看似没有复制数据，为什么仍可能增加计算或访存？](01-tensor-and-numerics/02-broadcasting-cost/README.md) | 广播、零 stride、物化、梯度与分块 | `01.01` |
| `01.03` | 2026-10-22 | [同一个计算，为什么 FP32、BF16、FP16 的结果不同？](01-tensor-and-numerics/03-floating-point-formats/README.md) | 浮点格式、范围与精度、累加、混合精度与数值验收 | `01.01`—`01.02` |

### [第 2 章：GPU 执行模型与核心算子](02-gpu-and-kernels/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `02.01` | 2026-10-22 | [一个算子究竟受算力还是内存带宽限制？](02-gpu-and-kernels/01-roofline-basics/README.md) | FLOPs、带宽、算术强度与 Roofline | `01.01`—`01.03` |
| `02.02` | 2026-10-22 | [GPU 如何把一次算子调用分配给线程、warp 和 block？](02-gpu-and-kernels/02-gpu-parallel-mapping/README.md) | 线程映射、warp、mask、访存与资源 | `01.01`、`02.01` |
| `02.03` | 2026-10-23 | [GPU 计时为什么需要理解异步执行和同步？](02-gpu-and-kernels/03-gpu-asynchronous-timing/README.md) | stream、event、依赖、同步与计时 | `02.01`—`02.02` |
| `02.04` | 2026-10-23 | [为什么矩阵乘法需要分块与数据复用？](02-gpu-and-kernels/04-gemm-tiling/README.md) | 块乘代数、数据复用、流量模型与资源 | `01.01`、`02.01`—`02.03` |
| `02.05` | 2026-10-23 | [Tensor Core 怎样使用，什么条件决定它是否有效？](02-gpu-and-kernels/05-tensor-core-conditions/README.md) | 存储与计算类型、MMA、padding、编译与指令 | `01.03`、`02.02`、`02.04` |
| `02.06` | 2026-10-23 | [算子融合什么时候划算，什么时候会适得其反？](02-gpu-and-kernels/06-kernel-fusion/README.md) | 中间张量、启动、资源压力与编译决策 | `01.02`、`02.01`、`02.03`—`02.05` |
| `02.07` | 2026-10-23 | [Attention 的计算与中间张量从哪里来，为什么需要分块？](02-gpu-and-kernels/07-attention-online-softmax/README.md) | Attention、在线归一化、分块与当前 FlashAttention | `01.03`、`02.04`—`02.06` |

### [第 3 章：编译、运行时与显存管理](03-compiler-runtime-and-memory/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `03.01` | 2026-11-12 | [CUDA Graph 怎样减少重复提交开销，哪些动态行为会让捕获失效？](03-compiler-runtime-and-memory/01-cuda-graph-replay/README.md) | 图捕获、重复提交、固定地址、缓冲区生命周期与成本摊销 | `02.03`、`02.06` |
| `03.02` | 2026-11-13 | [torch.compile 怎样捕获计算，graph break 与重新编译各会增加什么开销？](03-compiler-runtime-and-memory/02-torch-compile-guards/README.md) | Dynamo／FX、guards、图分段、动态形状与编译成本 | `02.03`、`02.06`、`03.01` |
| `03.03` | 2026-11-16 | [CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md) | 分配器、块复用、碎片、stream 生命周期与容量排障 | `01.01`、`03.01`、`06.01` |
| `03.04` | 2026-12-18 | [torch.compile（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？](03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) | `ShapeEnv`、`0/1` 特化、unbacked `SymInt`、`Scheduler` 融合、`ModularIndexing` 与 `CUDAGraphTrees` | `03.01`—`03.03`、`11.01` |

### [第 4 章：大模型推理引擎与服务调度](04-inference-serving/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `04.01` | 2026-10-26 | [生成一个 token 时，哪些数据可以复用？](04-inference-serving/01-prefill-decode-kv-cache/README.md) | 自回归生成、Prefill／Decode、逐层 KV Cache | `01.01`、`01.03`、`02.07` |
| `04.02` | 2026-10-27 | [KV Cache 怎么算大小，MHA、GQA、MQA 各改变了什么？](04-inference-serving/02-kv-cache-capacity-gqa/README.md) | KV 容量、分组 Attention、缓存 dtype 与 TP 复制 | `01.03`、`02.07`、`04.01` |
| `04.03` | 2026-10-28 | [KV Cache 为什么需要分页，逻辑 token 怎样找到物理块？](04-inference-serving/03-paged-kv-block-table/README.md) | 分页 KV、块表、槽映射、页尾余量与回收复用 | `02.07`、`04.01`—`04.02` |
| `04.04` | 2026-10-29 | [请求为何需要逐步调度，batch 大小由什么决定？](04-inference-serving/04-continuous-batching-scheduling/README.md) | 连续批处理、请求准入、token 预算、KV 容量与延迟口径 | `04.01`—`04.03` |
| `04.05` | 2026-10-30 | [长 Prompt 为什么会干扰其他请求，如何拆分 Prefill？](04-inference-serving/05-chunked-prefill-interference/README.md) | 分块 Prefill、跨块因果关系、token 预算与 TTFT／ITL 取舍 | `02.07`、`04.01`、`04.03`—`04.04` |
| `04.06` | 2026-11-02 | [多个请求什么时候能安全复用同一段前缀？](04-inference-serving/06-prefix-cache-safe-reuse/README.md) | 前缀缓存、哈希身份、命中边界、共享块生命周期与隔离 | `04.01`、`04.03`—`04.05` |
| `04.07` | 2026-12-02 | [在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？](04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md) | 开环／闭环压测、协调遗漏、Little 定律、TPOT／ITL 与 SLO Goodput | `02.03`、`04.04`—`04.05`、`06.05` |
| `04.08` | 2026-12-02 | [Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？](04-inference-serving/08-prefill-decode-disaggregation/README.md) | PD 分离、层间流水线传输、P:D 配比、TP 映射与 NIXL KV 租约 | `04.01`—`04.02`、`04.05`、`05.02` |
| `04.09` | 2026-12-02 | [投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？](04-inference-serving/09-speculative-decoding-verification/README.md) | 修正拒绝采样、Bonus Token、KV 回滚、EAGLE／MTP 与大 batch 拐点 | `02.01`、`04.01`、`04.04` |
| `04.10` | 2026-12-17 | [多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？](04-inference-serving/10-tree-speculative-and-agentic-scheduling/README.md) | Tree Attention、动态草稿树、EAGLE-3 TTT、非连续 KV 压缩、异步占位符与 `on_preemption` 卸载 | `04.04`、`04.06`、`04.09`、`13.01` |
| `04.11` | 2026-12-21 | [面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享：如何同时解决跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用？](04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md) | `cache_salt` 防 *PROMPTPEEK*、Suffix／`KVEvents` 旁路、Continuum TTL、CacheBlend 非前缀与 IntentKV 哨兵槽位 | `04.06`、`04.10`、`12.04`、`13.02` |
| `04.12` | 2026-12-24 | [推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？](04-inference-serving/12-quantized-kv-and-speculative-coscheduling/README.md) | 双项 Roofline 脊点左移、MagicDec 稀疏草稿 KV、vLLM `AdaptiveVerificationManager`、SGLang `AdaptiveController`、`draft_lm_head` 量化与 `NVFP4AttentionSpec` | `04.10`、`08.06`、`08.07` |

### [第 5 章：分布式并行与集合通信](05-distributed-parallelism/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `05.01` | 2026-11-03 | [训练的梯度为什么需要通信，通信能否与计算重叠？](05-distributed-parallelism/01-ddp-gradient-overlap/README.md) | 数据并行、有效分母、梯度桶、AllReduce、通信重叠与累积 | `01.03`、`02.03`、`02.06` |
| `05.02` | 2026-11-11 | [AllReduce 的数据怎样沿链路流动，为什么增加 GPU 后通信反而更慢？](05-distributed-parallelism/02-allreduce-links-topology/README.md) | 环归约、启动成本、共享链路、拓扑与带宽口径 | `02.01`、`05.01` |
| `05.03` | 2026-11-09 | [FSDP／ZeRO 怎样分片参数、梯度与优化器状态？](05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md) | 模型状态分片、FSDP2、AllGather、ReduceScatter、容量与通信取舍 | `05.01`—`05.02`、`06.01`—`06.02` |
| `05.04` | 2026-11-17 | [Tensor Parallel 怎样切分线性层，AllReduce 与 AllGather 分别出现在何处？](05-distributed-parallelism/04-tensor-parallel-linear/README.md) | 列／行切分、梯度与布局、AllReduce／AllGather、Sequence Parallel 与通信预算 | `02.04`、`05.01`—`05.02` |
| `05.05` | 2026-11-18 | [Pipeline Parallel 怎样调度 microbatch，气泡和激活显存之间如何取舍？](05-distributed-parallelism/05-pipeline-parallel-schedules/README.md) | GPipe／1F1B、microbatch、气泡分母、激活生命周期与一致梯度 | `05.01`、`05.04`、`06.01`—`06.02` |
| `05.06` | 2026-11-19 | [Context Parallel 怎样切分长序列，Attention 如何在各 rank 间交换 K／V？](05-distributed-parallelism/06-context-parallel-attention/README.md) | Context Parallel、长序列、online softmax、因果布局、K／V 交换与梯度归约 | `02.07`、`05.02`、`05.04`、`06.01` |
| `05.07` | 2026-11-20 | [MoE 的 token 怎样路由到专家，为什么 Expert Parallel 需要 AllToAll？](05-distributed-parallelism/07-moe-expert-parallel-alltoall/README.md) | MoE、Top-k 门控、Expert Parallel、AllToAll、容量与负载均衡 | `02.04`、`05.01`—`05.02`、`05.04` |
| `05.08` | 2026-12-04 | [MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？](05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/README.md) | DeepEP 分层转发、节点去重、NCCL Gin、DualPipe 双向流水与 `WeightGradStore` | `05.05`、`05.07`、`09.02`、`09.04` |

### [第 6 章：训练显存、容错恢复与性能观测](06-training-memory-and-reliability/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `06.01` | 2026-11-04 | [参数之外，训练显存究竟花在哪里？](06-training-memory-and-reliability/01-training-memory-accounting/README.md) | 训练容量、Adam 状态、混合精度、激活、storage 生命周期与 allocator 口径 | `01.01`、`01.03`、`05.01` |
| `06.02` | 2026-11-05 | [用重算换显存的代价如何计算？](06-training-memory-and-reliability/02-activation-checkpointing/README.md) | activation checkpointing、分段预算、非重入重算、RNG 与梯度验收 | `01.01`、`01.03`、`06.01` |
| `06.03` | 2026-11-10 | [训练中断后，checkpoint 怎样恢复一致的进度？](06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md) | 训练恢复、状态快照、RNG、数据进度与存储完成边界 | `05.03`、`06.01`—`06.02`、`07.01` |
| `06.04` | 2026-11-24 | [异步 checkpoint 怎样与训练重叠，何时才算保存完成？](06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) | checkpoint、快照隔离、异步暂存、背压与保存完成边界 | `06.01`、`06.03`、`06.05`、`07.01` |
| `06.05` | 2026-11-23 | [训练 profiler 的时间轴怎样区分 CPU 提交、GPU 执行与通信等待？](06-training-memory-and-reliability/05-training-profiler-timeline/README.md) | profiler、异步时间轴、范围统计、通信重叠与瓶颈归因 | `02.03`、`05.01`—`05.02`、`05.05`、`05.07` |
| `06.06` | 2026-12-28 | [训练长上下文通信、显存碎片与异步 Checkpoint 联合调优：Ulysses／Ring CP 与 expandable_segments、异步落盘内存峰值协同优化](06-training-memory-and-reliability/06-long-context-cp-allocator-and-async-checkpoint/README.md) | USP（Ulysses×Ring）、`expandable_segments` 20 MiB VMM 页、多 Stream VA、`gc_freq` 与 Host Pinned 舍入 | `03.03`、`05.06`、`06.04` |

### [第 7 章：训练数据流、混合精度与优化动力学](07-training-data-and-optimization/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `07.01` | 2026-11-06 | [训练在等数据，怎样判断瓶颈在磁盘、CPU 还是传输？](07-training-data-and-optimization/01-dataloader-input-pipeline/README.md) | DataLoader、输入流水线、worker 容量、预取队列、pinned memory 与分阶段计时 | `02.01`、`02.03`、`06.01` |
| `07.02` | 2026-11-25 | [训练数据怎样分片并 shuffle，才能兼顾吞吐和可复现性？](07-training-data-and-optimization/02-data-sharding-shuffle/README.md) | 训练数据、DistributedSampler、物理分片、随机性与恢复游标 | `06.03`—`06.04`、`07.01` |
| `07.03` | 2026-11-26 | [变长序列怎样做长度分桶与 packing，padding、吞吐和损失分母有何关系？](07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md) | 变长合批、packing、Attention 边界、标签与损失归一化 | `01.01`、`02.07`、`05.01`、`07.02` |
| `07.04` | 2026-11-27 | [混合精度训练中的 loss scaling、溢出检测与跳步，怎样影响梯度和训练进度？](07-training-data-and-optimization/04-amp-loss-scaling-skipped-steps/README.md) | AMP、loss scaling、梯度裁剪、溢出检测、跳步与恢复进度 | `01.03`、`05.01`、`06.01`、`06.03`、`07.03` |
| `07.05` | 2026-11-30 | [AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？](07-training-data-and-optimization/05-adamw-state-weight-decay-precision/README.md) | AdamW、动量、解耦衰减、状态存储、更新精度与恢复 | `01.03`、`06.01`、`06.03`、`07.04` |
| `07.06` | 2026-12-01 | [训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？](07-training-data-and-optimization/06-global-gradient-norm-clipping/README.md) | 全局范数、梯度裁剪、累积窗口、分片与副本、更新量 | `05.01`、`05.03`、`07.04`—`07.05` |
| `07.07` | 2026-12-02 | [学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？](07-training-data-and-optimization/07-learning-rate-schedule-clocks/README.md) | 学习率、warmup、进度单位、AMP 跳步与状态恢复 | `05.01`、`06.03`、`07.03`—`07.06` |

### [第 8 章：模型量化原理、算法与工程落地](08-quantization/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `08.01` | 2026-12-02 | [量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？](08-quantization/01-quantization-basics-scale-zeropoint/README.md) | 仿射／对称量化、`scale`／`zero_point`、量化粒度、舍入 vs 截断误差与整数域矩阵乘 | `01.03`、`02.01` |
| `08.02` | 2026-12-02 | [为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？](08-quantization/02-activation-outliers-smoothquant-rotation/README.md) | 离群值、SmoothQuant、QuaRot／SpinQuant、RMSNorm 可交换性与在线 Hadamard | `02.04`、`08.01` |
| `08.03` | 2026-12-02 | [W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？](08-quantization/03-weight-only-quantization-gptq-awq/README.md) | W4A16、GPTQ Hessian 补偿、AWQ 激活感知缩放、`desc_act` 与 Decode Roofline | `02.01`、`04.01`、`08.01` |
| `08.04` | 2026-12-02 | [FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？](08-quantization/04-fp8-quantization-and-scaling/README.md) | FP8 位编码、Delayed／Dynamic／Blockwise 缩放、TransformerEngine、vLLM 与 WGMMA 累加 | `01.03`、`02.05`、`08.01` |
| `08.05` | 2026-12-02 | [为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？](08-quantization/05-quantized-gemm-kernels-and-layout/README.md) | 量化 GEMM、Marlin／Machete／AWQ 打包重排、`0x6400`／`lop3` 寄存器反量化与 batch 拐点 | `02.04`—`02.06`、`08.03`—`08.04` |
| `08.06` | 2026-12-02 | [KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？](08-quantization/06-kv-cache-quantization-and-serving/README.md) | FP8／INT4 分页 KV、K／V 离群不对称、Pre-RoPE、Attention Sink 与 Prefix Cache 隔离 | `04.02`—`04.03`、`08.01`、`08.04` |
| `08.07` | 2026-12-03 | [Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 tcgen05 张量核指令怎样改变训练与推理边界？](08-quantization/07-fp4-nvfp4-mxfp4-microscaling/README.md) | E2M1 离散网格、NVFP4 vs MXFP4、2D 权重缩放／RHT／SR、4/6 与 `128×4` Swizzle／`tcgen05` | `08.04`、`08.05`、`11.03` |

### [第 9 章：集群互联、RDMA 网络与集合通信调优](09-networking-and-rdma/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `09.01` | 2026-12-02 | [机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？](09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md) | `PIX`／`PXB`／`PHB`／`SYS`／`NV#`、PCIe ACS、SHM 回退、TP 亲和与 PXN | `02.01`、`05.02`、`05.04` |
| `09.02` | 2026-12-02 | [跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？](09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md) | Kernel Bypass、Verbs QP／MR／CQ、`RDMA_WRITE_WITH_IMM`、GDRDMA 与多 QP | `05.02`、`09.01` |
| `09.03` | 2026-12-02 | [RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？](09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/README.md) | PFC 头空间与死锁、ECN／DCQCN、ECMP 碰撞、多 QP 拆流与 Rail-Optimized | `05.02`、`09.02` |
| `09.04` | 2026-12-02 | [NCCL 怎样探测拓扑并选择 Ring／Tree／NVLS 与 LL／Simple 协议，跨机带宽掉速时怎么定位调优？](09-networking-and-rdma/04-nccl-topology-algorithms-tuning/README.md) | `algbw`／`busbw`、Ring／Tree／NVLS 拐点、`LL`／`LL128`／`Simple` 与 `NCCL_DEBUG` 分诊 | `05.02`、`09.01`—`09.03` |

### [第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）](10-post-training-and-rl-infra/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `10.01` | 2026-12-02 | [从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？](10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/README.md) | SFT／DPO／PPO／GRPO 角色账本、`16P`/`2P` 显存、GAE／GRPO 与 `k3` KL | `04.01`、`05.03`、`06.01`、`07.03` |
| `10.02` | 2026-12-02 | [RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？](10-post-training-and-rl-infra/02-colocated-vs-disaggregated-offloading/README.md) | Colocated vs Disaggregated、CUDA VMM `sleep(level=1/2)`、两阶段 `wake_up` 与动态借卡 | `03.03`、`04.03`、`06.01`、`10.01` |
| `10.03` | 2026-12-02 | [每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎？](10-post-training-and-rl-infra/03-weight-sync-resharding-training-to-rollout/README.md) | 3D 并行重分片映射、Megatron GQA QKV 布局重排、分桶双缓冲流水线与子组广播 | `05.03`—`05.05`、`10.02` |
| `10.04` | 2026-12-02 | [为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？](10-post-training-and-rl-infra/04-long-tail-rollout-async-rl-pipeline/README.md) | 同步栅栏长尾空等、Partial Rollout、有界陈旧度与解耦 PPO／TIS／IcePop | `04.04`、`10.01`—`10.03` |

### [第 11 章：自定义 Kernel、Triton 与底层性能调优](11-kernel-engineering-and-triton/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `11.01` | 2026-12-02 | [Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？](11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/README.md) | Block SPMD、2D 步长指针与掩码、L2 Swizzling、`#ttg.blocked` 合并访存与 JIT 特化键 | `02.02`、`02.04`、`02.06`、`03.02` |
| `11.02` | 2026-12-02 | [非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）怎样用 Triton 融合消除中间 HBM 读写与巨型 Logits 显存墙？](11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/README.md) | Residual+RMSNorm 单遍融合、NeoX／Interleaved RoPE、两级分块在线 LSE 与 152K 词表显存墙 | `01.03`、`02.06`、`11.01` |
| `11.03` | 2026-12-02 | [软件流水线、多级双缓冲（num_stages）、TMA 异步拷贝与 Warp 分工（Warp Specialization）怎样隐藏访存延迟？](11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/README.md) | Little 定律、`mbarrier` 1-bit 相位、SMEM 墙、TMA + `setmaxnreg` 与 Persistent Kernel | `02.04`—`02.05`、`02.07`、`11.01`—`11.02` |
| `11.04` | 2026-12-02 | [自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？](11-kernel-engineering-and-triton/04-kernel-verification-autotuning-and-ncu/README.md) | Higham 误差界、黄金三元组验收、冷 L2 基准、`prune_configs_by` 与 NCU SOL／Warp Stall | `01.03`、`02.01`、`02.03`、`11.03` |
| `11.05` | 2026-12-22 | [Triton / CUTLASS Kernel 模板与自动调优深化：Inductor max_autotune GEMM Epilogue 模板、Mix-Order Reduction 与多架构调优边界](11-kernel-engineering-and-triton/05-inductor-templates-mix-order-and-autotuning/README.md) | `autotune_select_algorithm`、Triton／CUTLASS EVT、`decompose_k`、`MixOrderReduction` 与 Hopper／Blackwell／ROCm 剪枝 | `03.04`、`11.01`、`11.03`、`11.04` |
| `11.06` | 2026-12-25 | [MoE 专家并行与量化通信融合进阶：低延迟 Dispatch／Combine 与 FP8 块级缩放协同调优](11-kernel-engineering-and-triton/06-moe-low-latency-ep-and-fp8-comm-fusion/README.md) | IBGDA／NCCL GIN、`1×128` `UE8M0`、`TokenLayout`、TMA 列优先 SF、`do_cpu_sync=False` 与 Combine 双路径精度 | `05.08`、`08.04`、`11.03`、`11.05` |

### [第 12 章：大规模集群调度、故障自愈与可靠性](12-cluster-reliability-and-scheduling/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `12.01` | 2026-12-02 | [万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？](12-cluster-reliability-and-scheduling/01-cluster-screening-and-silent-data-corruption/README.md) | Fail-Stop vs SDC、ECC 盲区、BF16 翻转、FP64 ABFT、跨卡投票、四级筛卡漏斗与 XID 分诊 | `01.03`、`05.02`、`06.03`、`09.04` |
| `12.02` | 2026-12-02 | [训练慢卡（Straggler）与集体通信 Hang 怎样用 NCCL Watchdog、Flight Recorder 与时间轴精准定位？](12-cluster-reliability-and-scheduling/02-straggler-detection-nccl-hang-flight-recorder/README.md) | 慢卡极值放大、首报者幻觉、Flight Recorder 四类 Hang、NCCL RAS 与 MAD 慢卡归因 | `05.02`、`06.05`、`09.04`、`12.01` |
| `12.03` | 2026-12-02 | [大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？](12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md) | 集群 MTBF、Poisson 更新过程 ETTR、Young-Daly 周期、Erlang-B 热备池与弹性 DP 缩容 | `05.05`、`06.03`—`06.04`、`07.07`、`12.02` |
| `12.04` | 2026-12-02 | [多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？](12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) | vLLM `kv_events` 路由、叶先于根 LRU、冷启动／优雅排空扩缩容与 `$/1M tokens` 成本建模 | `03.01`、`04.03`、`04.06`—`04.08`、`08.04`、`12.03` |
| `12.05` | 2026-12-30 | [训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？](12-cluster-reliability-and-scheduling/05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) | Weibull 风险率、右删失 Gamma-Poisson、非对称背压旁路、单调 `next_ckpt_step`、动态 Erlang-B 热备与 TorchFT `step_committed` | `06.04`、`07.07`、`12.02`、`12.03` |
| `12.06` | 2026-12-31 | [推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价](12-cluster-reliability-and-scheduling/06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) | 二次延迟 SLO 预算、vLLM／SGLang 优先级抢占与极性归一化、硬地板可借用弹性 KV 配额、增量检查点、Goodput 边际出价与虚拟用量重平衡 | `04.07`、`04.08`、`12.04` |
| `12.07` | 2027-01-01 | [训练-推理统一可观测平台与全链路 SLO 归因：跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的全栈根因聚合与自动止损](12-cluster-reliability-and-scheduling/07-unified-observability-and-slo-attribution/README.md) | NCCL Inspector 环形缓冲界与计时源、NCCL RAS XID 半开窗口、SGLang ZMQ 异步 OTel、Holmes COG+MAP、Mycroft 三指针、`SpanAttributes` 关键路径拆解与双门控止损 | `06.05`、`09.04`、`12.02`、`12.05`、`12.06` |

### [第 13 章：AI 存储系统与分级 KV Offload](13-storage-and-kv-offload/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `13.01` | 2026-12-07 | [分级 KV Cache 卸载：GPU HBM 装不下长上下文时，怎样跨 Host DRAM、NVMe 与 GDS 分层存储，带宽拐点和重算边界在哪里？](13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md) | 存储金字塔、`2LTD` 分块聚散、滚动前缀哈希、L1／L2 前缀保序 LRU、GDS／`O_DIRECT`、懒卸载与重算拐点 $N^*$ | `04.01`—`04.03`、`04.06`、`04.08` |
| `13.02` | 2026-12-08 | [分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？](13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md) | 控制/数据面分离、Mooncake `Lease`／`DynamicReplicationController`、HCA 亲和选源、LMCache P2P 查锁与 `quarantine`、`P2PStorePolicy` 溢出与 `Algorithm 1` 均衡 | `13.01`、`04.08`、`09.02`、`12.04` |
| `13.03` | 2026-12-09 | [大规模训练数据集分布式缓存：千万级小文件元数据、本地 NVMe 缓存与多机共享读怎样消除 I/O 抖动？](13-storage-and-kv-offload/03-training-dataset-distributed-cache/README.md) | `.mds` 打包与 `Spanner`、OS Page Cache 颠簸、`py1s` 规范节点亲和、`singleflight`、JuiceFS `BCAST` 元数据失效、CoorDL／Quiver | `07.01`、`07.02`、`13.01` |
| `13.04` | 2026-12-10 | [大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？](13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/README.md) | Lustre/CPFS 条带与 LDLM 锁对齐、`untyped_storage` 切片克隆、DeepSeek 3FS USRBIO + CRAQ、S3 Multipart 与哈希前缀、Worst-Fit 去重与极值尾延迟 | `06.03`、`06.04`、`12.03`、`13.01` |
| `13.05` | 2026-12-23 | [分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？](13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/README.md) | Mooncake `TenantId`／Conductor `cache_salt`、`TenantQuotaPolicy` 原子扣费与 Hamilton 缩容、LMCache `EventGate`／双轴账本／`IsolatedLRU`、`PrefetchController` 水位门控与 `skip_l1` | `04.11`、`12.04`、`13.02` |

### [第 14 章：多模态与长视频 VLM 推理与训练系统](14-multimodal-and-vlm-systems/README.md)

| 节号 | 发布日期 | 核心问题与正文 | 关键领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| `14.01` | 2026-12-11 | [多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？](14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/README.md) | Naive Dynamic Resolution、`2×2` Patch Merger、`cu_seqlens`、占位符切片、`EncoderCacheManager`、`ECConnector`、EPD 分离与 IRP | `01.01`、`02.07`、`04.03`、`04.05`、`04.06`、`04.08` |
| `14.02` | 2026-12-14 | [长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？](14-multimodal-and-vlm-systems/02-long-video-and-streaming-vlm/README.md) | 动态 FPS 采样、`Conv3d` Tube、物理时间／交错 M-RoPE、`EVS`/`VidCom2`、`MultiModalPruner`、`StreamingVLM`、`ReKV` | `14.01`、`13.01` |
| `14.03` | 2026-12-15 | [多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？](14-multimodal-and-vlm-systems/03-vlm-distributed-training-and-packing/README.md) | `DistTrain` 异构编排、`MimoModel`、`Cornstarch` 冻结感知 PP、LPT／1F1B 尾部重排、双空间 `cu_seqlens`、部分参与梯度同步 | `05.05`、`07.03`、`14.01` |
| `14.04` | 2026-12-16 | [多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？](14-multimodal-and-vlm-systems/04-vlm-serving-media-io-and-oom/README.md) | `MediaConnector`、`opencv`/`torchcodec`/`pynvvideocodec`、P0/P1 镜像缓存漂移、`ShmTensorArena`、`EncoderCacheManager`、六段 TTFT 诊断 | `07.01`、`12.04`、`14.01` |
| `14.05` | 2026-12-29 | [多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？](14-multimodal-and-vlm-systems/05-vlm-heterogeneous-batching-and-dual-cache-coordination/README.md) | 阶段级批处理、ViT DP 分块、ElasticMM $bt(i)$、`DecodeAdmitCap`、`plan_evictions` 回滚、`ECCPUConnector`/`ECTiering` 预留回收与双事件联合路由 | `04.06`、`14.01`、`14.04` |

---

完整章节规划与后续专题路线见 [选题路线](../ROADMAP.md)；2026-10-22 起步前 10 篇集中归档记录见 [起步说明](../docs/BOOTSTRAP10.md)。
