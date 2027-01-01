# 日更发布日志（Changelog）

本文件按 `Asia/Shanghai` 发布日期倒序记录全部已通过审查并归档的 Wiki 小节。

- **职责分离**：[全书总目录](index.md) 按教科书章节组织阅读顺序；本日志专门记录生产时间、历史序号对照与每日幂等去重依据（周一至周五每日最多发布一篇新小节）。
- **历史说明**：2026-10-22 与 2026-10-23 两日按用户授权集中完成起步前 10 篇（见 [起步说明](../docs/BOOTSTRAP10.md)）；2026-12-02 在完成日更 `07.07` 与全库教科书重构后，按用户明确要求批量补齐第 8 章及后续专题章；日常定时任务仍严格遵循每工作日最多一篇。

| 发布日期（Asia/Shanghai） | 节号 | 原序号 | 所属章节 | 小节标题与链接 |
| --- | --- | --- | --- | --- |
| 2027-01-01 | `12.07` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [训练-推理统一可观测平台与全链路 SLO 归因：跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的全栈根因聚合与自动止损](12-cluster-reliability-and-scheduling/07-unified-observability-and-slo-attribution/README.md) |
| 2026-12-31 | `12.06` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价](12-cluster-reliability-and-scheduling/06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) |
| 2026-12-30 | `12.05` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？](12-cluster-reliability-and-scheduling/05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) |
| 2026-12-29 | `14.05` | — | [第 14 章](14-multimodal-and-vlm-systems/README.md) | [多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？](14-multimodal-and-vlm-systems/05-vlm-heterogeneous-batching-and-dual-cache-coordination/README.md) |
| 2026-12-28 | `06.06` | — | [第 6 章](06-training-memory-and-reliability/README.md) | [训练长上下文通信、显存碎片与异步 Checkpoint 联合调优：Ulysses／Ring CP 与 expandable_segments、异步落盘内存峰值协同优化](06-training-memory-and-reliability/06-long-context-cp-allocator-and-async-checkpoint/README.md) |
| 2026-12-25 | `11.06` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [MoE 专家并行与量化通信融合进阶：低延迟 Dispatch／Combine 与 FP8 块级缩放协同调优](11-kernel-engineering-and-triton/06-moe-low-latency-ep-and-fp8-comm-fusion/README.md) |
| 2026-12-24 | `04.12` | — | [第 4 章](04-inference-serving/README.md) | [推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？](04-inference-serving/12-quantized-kv-and-speculative-coscheduling/README.md) |
| 2026-12-23 | `13.05` | — | [第 13 章](13-storage-and-kv-offload/README.md) | [分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？](13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/README.md) |
| 2026-12-22 | `11.05` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [Triton / CUTLASS Kernel 模板与自动调优深化：Inductor max_autotune GEMM Epilogue 模板、Mix-Order Reduction 与多架构调优边界](11-kernel-engineering-and-triton/05-inductor-templates-mix-order-and-autotuning/README.md) |
| 2026-12-21 | `04.11` | — | [第 4 章](04-inference-serving/README.md) | [面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享：如何同时解决跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用？](04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md) |
| 2026-12-18 | `03.04` | — | [第 3 章](03-compiler-runtime-and-memory/README.md) | [torch.compile（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？](03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) |
| 2026-12-17 | `04.10` | — | [第 4 章](04-inference-serving/README.md) | [多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？](04-inference-serving/10-tree-speculative-and-agentic-scheduling/README.md) |
| 2026-12-16 | `14.04` | — | [第 14 章](14-multimodal-and-vlm-systems/README.md) | [多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？](14-multimodal-and-vlm-systems/04-vlm-serving-media-io-and-oom/README.md) |
| 2026-12-15 | `14.03` | — | [第 14 章](14-multimodal-and-vlm-systems/README.md) | [多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？](14-multimodal-and-vlm-systems/03-vlm-distributed-training-and-packing/README.md) |
| 2026-12-14 | `14.02` | — | [第 14 章](14-multimodal-and-vlm-systems/README.md) | [长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？](14-multimodal-and-vlm-systems/02-long-video-and-streaming-vlm/README.md) |
| 2026-12-11 | `14.01` | — | [第 14 章](14-multimodal-and-vlm-systems/README.md) | [多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？](14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/README.md) |
| 2026-12-10 | `13.04` | — | [第 13 章](13-storage-and-kv-offload/README.md) | [大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？](13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/README.md) |
| 2026-12-09 | `13.03` | — | [第 13 章](13-storage-and-kv-offload/README.md) | [大规模训练数据集分布式缓存：千万级小文件元数据、本地 NVMe 缓存与多机共享读怎样消除 I/O 抖动？](13-storage-and-kv-offload/03-training-dataset-distributed-cache/README.md) |
| 2026-12-08 | `13.02` | — | [第 13 章](13-storage-and-kv-offload/README.md) | [分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？](13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md) |
| 2026-12-07 | `13.01` | — | [第 13 章](13-storage-and-kv-offload/README.md) | [分级 KV Cache 卸载：GPU HBM 装不下长上下文时，怎样跨 Host DRAM、NVMe 与 GDS 分层存储，带宽拐点和重算边界在哪里？](13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md) |
| 2026-12-04 | `05.08` | — | [第 5 章](05-distributed-parallelism/README.md) | [MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？](05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/README.md) |
| 2026-12-03 | `08.07` | — | [第 8 章](08-quantization/README.md) | [Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 tcgen05 张量核指令怎样改变训练与推理边界？](08-quantization/07-fp4-nvfp4-mxfp4-microscaling/README.md) |
| 2026-12-02 | `12.04` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？](12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) |
| 2026-12-02 | `12.03` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？](12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md) |
| 2026-12-02 | `12.02` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [训练慢卡（Straggler）与集体通信 Hang 怎样用 NCCL Watchdog、Flight Recorder 与时间轴精准定位？](12-cluster-reliability-and-scheduling/02-straggler-detection-nccl-hang-flight-recorder/README.md) |
| 2026-12-02 | `12.01` | — | [第 12 章](12-cluster-reliability-and-scheduling/README.md) | [万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？](12-cluster-reliability-and-scheduling/01-cluster-screening-and-silent-data-corruption/README.md) |
| 2026-12-02 | `11.04` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？](11-kernel-engineering-and-triton/04-kernel-verification-autotuning-and-ncu/README.md) |
| 2026-12-02 | `11.03` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [软件流水线、多级双缓冲（num_stages）、TMA 异步拷贝与 Warp 分工（Warp Specialization）怎样隐藏访存延迟？](11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/README.md) |
| 2026-12-02 | `11.02` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）怎样用 Triton 融合消除中间 HBM 读写与巨型 Logits 显存墙？](11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/README.md) |
| 2026-12-02 | `11.01` | — | [第 11 章](11-kernel-engineering-and-triton/README.md) | [Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？](11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/README.md) |
| 2026-12-02 | `10.04` | — | [第 10 章](10-post-training-and-rl-infra/README.md) | [为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？](10-post-training-and-rl-infra/04-long-tail-rollout-async-rl-pipeline/README.md) |
| 2026-12-02 | `10.03` | — | [第 10 章](10-post-training-and-rl-infra/README.md) | [每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎？](10-post-training-and-rl-infra/03-weight-sync-resharding-training-to-rollout/README.md) |
| 2026-12-02 | `10.02` | — | [第 10 章](10-post-training-and-rl-infra/README.md) | [RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？](10-post-training-and-rl-infra/02-colocated-vs-disaggregated-offloading/README.md) |
| 2026-12-02 | `10.01` | — | [第 10 章](10-post-training-and-rl-infra/README.md) | [从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？](10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/README.md) |
| 2026-12-02 | `09.04` | — | [第 9 章](09-networking-and-rdma/README.md) | [NCCL 怎样探测拓扑并选择 Ring／Tree／NVLS 与 LL／Simple 协议，跨机带宽掉速时怎么定位调优？](09-networking-and-rdma/04-nccl-topology-algorithms-tuning/README.md) |
| 2026-12-02 | `09.03` | — | [第 9 章](09-networking-and-rdma/README.md) | [RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？](09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/README.md) |
| 2026-12-02 | `09.02` | — | [第 9 章](09-networking-and-rdma/README.md) | [跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？](09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md) |
| 2026-12-02 | `09.01` | — | [第 9 章](09-networking-and-rdma/README.md) | [机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？](09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md) |
| 2026-12-02 | `04.09` | — | [第 4 章](04-inference-serving/README.md) | [投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？](04-inference-serving/09-speculative-decoding-verification/README.md) |
| 2026-12-02 | `04.08` | — | [第 4 章](04-inference-serving/README.md) | [Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？](04-inference-serving/08-prefill-decode-disaggregation/README.md) |
| 2026-12-02 | `04.07` | — | [第 4 章](04-inference-serving/README.md) | [在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？](04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md) |
| 2026-12-02 | `08.06` | — | [第 8 章](08-quantization/README.md) | [KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？](08-quantization/06-kv-cache-quantization-and-serving/README.md) |
| 2026-12-02 | `08.05` | — | [第 8 章](08-quantization/README.md) | [为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？](08-quantization/05-quantized-gemm-kernels-and-layout/README.md) |
| 2026-12-02 | `08.04` | — | [第 8 章](08-quantization/README.md) | [FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？](08-quantization/04-fp8-quantization-and-scaling/README.md) |
| 2026-12-02 | `08.03` | — | [第 8 章](08-quantization/README.md) | [W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？](08-quantization/03-weight-only-quantization-gptq-awq/README.md) |
| 2026-12-02 | `08.02` | — | [第 8 章](08-quantization/README.md) | [为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？](08-quantization/02-activation-outliers-smoothquant-rotation/README.md) |
| 2026-12-02 | `08.01` | — | [第 8 章](08-quantization/README.md) | [量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？](08-quantization/01-quantization-basics-scale-zeropoint/README.md) |
| 2026-12-02 | `07.07` | 38 | [第 7 章](07-training-data-and-optimization/README.md) | [学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？](07-training-data-and-optimization/07-learning-rate-schedule-clocks/README.md) |
| 2026-12-01 | `07.06` | 37 | [第 7 章](07-training-data-and-optimization/README.md) | [训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？](07-training-data-and-optimization/06-global-gradient-norm-clipping/README.md) |
| 2026-11-30 | `07.05` | 36 | [第 7 章](07-training-data-and-optimization/README.md) | [AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？](07-training-data-and-optimization/05-adamw-state-weight-decay-precision/README.md) |
| 2026-11-27 | `07.04` | 35 | [第 7 章](07-training-data-and-optimization/README.md) | [混合精度训练中的 loss scaling、溢出检测与跳步，怎样影响梯度和训练进度？](07-training-data-and-optimization/04-amp-loss-scaling-skipped-steps/README.md) |
| 2026-11-26 | `07.03` | 34 | [第 7 章](07-training-data-and-optimization/README.md) | [变长序列怎样做长度分桶与 packing，padding、吞吐和损失分母有何关系？](07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md) |
| 2026-11-25 | `07.02` | 33 | [第 7 章](07-training-data-and-optimization/README.md) | [训练数据怎样分片并 shuffle，才能兼顾吞吐和可复现性？](07-training-data-and-optimization/02-data-sharding-shuffle/README.md) |
| 2026-11-24 | `06.04` | 32 | [第 6 章](06-training-memory-and-reliability/README.md) | [异步 checkpoint 怎样与训练重叠，何时才算保存完成？](06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) |
| 2026-11-23 | `06.05` | 31 | [第 6 章](06-training-memory-and-reliability/README.md) | [训练 profiler 的时间轴怎样区分 CPU 提交、GPU 执行与通信等待？](06-training-memory-and-reliability/05-training-profiler-timeline/README.md) |
| 2026-11-20 | `05.07` | 30 | [第 5 章](05-distributed-parallelism/README.md) | [MoE 的 token 怎样路由到专家，为什么 Expert Parallel 需要 AllToAll？](05-distributed-parallelism/07-moe-expert-parallel-alltoall/README.md) |
| 2026-11-19 | `05.06` | 29 | [第 5 章](05-distributed-parallelism/README.md) | [Context Parallel 怎样切分长序列，Attention 如何在各 rank 间交换 K／V？](05-distributed-parallelism/06-context-parallel-attention/README.md) |
| 2026-11-18 | `05.05` | 28 | [第 5 章](05-distributed-parallelism/README.md) | [Pipeline Parallel 怎样调度 microbatch，气泡和激活显存之间如何取舍？](05-distributed-parallelism/05-pipeline-parallel-schedules/README.md) |
| 2026-11-17 | `05.04` | 27 | [第 5 章](05-distributed-parallelism/README.md) | [Tensor Parallel 怎样切分线性层，AllReduce 与 AllGather 分别出现在何处？](05-distributed-parallelism/04-tensor-parallel-linear/README.md) |
| 2026-11-16 | `03.03` | 26 | [第 3 章](03-compiler-runtime-and-memory/README.md) | [CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md) |
| 2026-11-13 | `03.02` | 25 | [第 3 章](03-compiler-runtime-and-memory/README.md) | [torch.compile 怎样捕获计算，graph break 与重新编译各会增加什么开销？](03-compiler-runtime-and-memory/02-torch-compile-guards/README.md) |
| 2026-11-12 | `03.01` | 24 | [第 3 章](03-compiler-runtime-and-memory/README.md) | [CUDA Graph 怎样减少重复提交开销，哪些动态行为会让捕获失效？](03-compiler-runtime-and-memory/01-cuda-graph-replay/README.md) |
| 2026-11-11 | `05.02` | 23 | [第 5 章](05-distributed-parallelism/README.md) | [AllReduce 的数据怎样沿链路流动，为什么增加 GPU 后通信反而更慢？](05-distributed-parallelism/02-allreduce-links-topology/README.md) |
| 2026-11-10 | `06.03` | 22 | [第 6 章](06-training-memory-and-reliability/README.md) | [训练中断后，checkpoint 怎样恢复一致的进度？](06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md) |
| 2026-11-09 | `05.03` | 21 | [第 5 章](05-distributed-parallelism/README.md) | [FSDP／ZeRO 怎样分片参数、梯度与优化器状态？](05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md) |
| 2026-11-06 | `07.01` | 20 | [第 7 章](07-training-data-and-optimization/README.md) | [训练在等数据，怎样判断瓶颈在磁盘、CPU 还是传输？](07-training-data-and-optimization/01-dataloader-input-pipeline/README.md) |
| 2026-11-05 | `06.02` | 19 | [第 6 章](06-training-memory-and-reliability/README.md) | [用重算换显存的代价如何计算？](06-training-memory-and-reliability/02-activation-checkpointing/README.md) |
| 2026-11-04 | `06.01` | 18 | [第 6 章](06-training-memory-and-reliability/README.md) | [参数之外，训练显存究竟花在哪里？](06-training-memory-and-reliability/01-training-memory-accounting/README.md) |
| 2026-11-03 | `05.01` | 17 | [第 5 章](05-distributed-parallelism/README.md) | [训练的梯度为什么需要通信，通信能否与计算重叠？](05-distributed-parallelism/01-ddp-gradient-overlap/README.md) |
| 2026-11-02 | `04.06` | 16 | [第 4 章](04-inference-serving/README.md) | [多个请求什么时候能安全复用同一段前缀？](04-inference-serving/06-prefix-cache-safe-reuse/README.md) |
| 2026-10-30 | `04.05` | 15 | [第 4 章](04-inference-serving/README.md) | [长 Prompt 为什么会干扰其他请求，如何拆分 Prefill？](04-inference-serving/05-chunked-prefill-interference/README.md) |
| 2026-10-29 | `04.04` | 14 | [第 4 章](04-inference-serving/README.md) | [请求为何需要逐步调度，batch 大小由什么决定？](04-inference-serving/04-continuous-batching-scheduling/README.md) |
| 2026-10-28 | `04.03` | 13 | [第 4 章](04-inference-serving/README.md) | [KV Cache 为什么需要分页，逻辑 token 怎样找到物理块？](04-inference-serving/03-paged-kv-block-table/README.md) |
| 2026-10-27 | `04.02` | 12 | [第 4 章](04-inference-serving/README.md) | [KV Cache 怎么算大小，MHA、GQA、MQA 各改变了什么？](04-inference-serving/02-kv-cache-capacity-gqa/README.md) |
| 2026-10-26 | `04.01` | 11 | [第 4 章](04-inference-serving/README.md) | [生成一个 token 时，哪些数据可以复用？](04-inference-serving/01-prefill-decode-kv-cache/README.md) |
| 2026-10-23 | `02.07` | 10 | [第 2 章](02-gpu-and-kernels/README.md) | [Attention 的计算与中间张量从哪里来，为什么需要分块？](02-gpu-and-kernels/07-attention-online-softmax/README.md) |
| 2026-10-23 | `02.06` | 09 | [第 2 章](02-gpu-and-kernels/README.md) | [算子融合什么时候划算，什么时候会适得其反？](02-gpu-and-kernels/06-kernel-fusion/README.md) |
| 2026-10-23 | `02.05` | 08 | [第 2 章](02-gpu-and-kernels/README.md) | [Tensor Core 怎样使用，什么条件决定它是否有效？](02-gpu-and-kernels/05-tensor-core-conditions/README.md) |
| 2026-10-23 | `02.04` | 07 | [第 2 章](02-gpu-and-kernels/README.md) | [为什么矩阵乘法需要分块与数据复用？](02-gpu-and-kernels/04-gemm-tiling/README.md) |
| 2026-10-23 | `02.03` | 06 | [第 2 章](02-gpu-and-kernels/README.md) | [GPU 计时为什么需要理解异步执行和同步？](02-gpu-and-kernels/03-gpu-asynchronous-timing/README.md) |
| 2026-10-22 | `02.02` | 05 | [第 2 章](02-gpu-and-kernels/README.md) | [GPU 如何把一次算子调用分配给线程、warp 和 block？](02-gpu-and-kernels/02-gpu-parallel-mapping/README.md) |
| 2026-10-22 | `02.01` | 04 | [第 2 章](02-gpu-and-kernels/README.md) | [一个算子究竟受算力还是内存带宽限制？](02-gpu-and-kernels/01-roofline-basics/README.md) |
| 2026-10-22 | `01.03` | 03 | [第 1 章](01-tensor-and-numerics/README.md) | [同一个计算，为什么 FP32、BF16、FP16 的结果不同？](01-tensor-and-numerics/03-floating-point-formats/README.md) |
| 2026-10-22 | `01.02` | 02 | [第 1 章](01-tensor-and-numerics/README.md) | [广播看似没有复制数据，为什么仍可能增加计算或访存？](01-tensor-and-numerics/02-broadcasting-cost/README.md) |
| 2026-10-22 | `01.01` | 01 | [第 1 章](01-tensor-and-numerics/README.md) | [Tensor 的 shape 一样，为什么 view、复制和访问方式仍然不同？](01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md) |
