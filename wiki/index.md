# Wiki 索引

按推荐学习顺序阅读；每篇目录包含正文、参考资料、代码练习、答案与审查记录。尚未通过审查的草稿不列入下表。

| 序号 | 发布日期（Asia/Shanghai） | 核心问题与文章 | 领域 | 前置阅读 |
| --- | --- | --- | --- | --- |
| 01 | 2026-10-22 | [Tensor 的 shape 一样，为什么 view、复制和访问方式仍然不同？](2026/10/2026-10-22-tensor-shape-stride-contiguity/README.md) | Tensor、内存布局、PyTorch、Attention 布局 | 无，从零开始 |
| 02 | 2026-10-22 | [广播看似没有复制数据，为什么仍可能增加计算或访存？](2026/10/2026-10-22-broadcasting-cost/README.md) | 广播、零 stride、物化、梯度与分块 | 第 01 篇 |
| 03 | 2026-10-22 | [同一个计算，为什么 FP32、BF16、FP16 的结果不同？](2026/10/2026-10-22-floating-point-formats/README.md) | 浮点格式、范围与精度、累加、混合精度与数值验收 | 第 01—02 篇 |
| 04 | 2026-10-22 | [一个算子究竟受算力还是内存带宽限制？](2026/10/2026-10-22-roofline-basics/README.md) | FLOPs、带宽、算术强度与 Roofline | 第 01—03 篇 |
| 05 | 2026-10-22 | [GPU 如何把一次算子调用分配给线程、warp 和 block？](2026/10/2026-10-22-gpu-parallel-mapping/README.md) | 线程映射、warp、mask、访存与资源 | 第 01、04 篇 |
| 06 | 2026-10-23 | [GPU 计时为什么需要理解异步执行和同步？](2026/10/2026-10-23-gpu-asynchronous-timing/README.md) | stream、event、依赖、同步与计时 | 第 04—05 篇 |
| 07 | 2026-10-23 | [为什么矩阵乘法需要分块与数据复用？](2026/10/2026-10-23-gemm-tiling/README.md) | 块乘代数、数据复用、流量模型与资源 | 第 01、04—06 篇 |
| 08 | 2026-10-23 | [Tensor Core 怎样使用，什么条件决定它是否有效？](2026/10/2026-10-23-tensor-core-conditions/README.md) | 存储与计算类型、MMA、padding、编译与指令 | 第 03、05、07 篇 |
| 09 | 2026-10-23 | [算子融合什么时候划算，什么时候会适得其反？](2026/10/2026-10-23-kernel-fusion/README.md) | 中间张量、启动、资源压力与编译决策 | 第 02、04、06—08 篇 |
| 10 | 2026-10-23 | [Attention 的计算与中间张量从哪里来，为什么需要分块？](2026/10/2026-10-23-attention-online-softmax/README.md) | Attention、在线归一化、分块与当前 FlashAttention | 第 03、07—09 篇 |
| 11 | 2026-10-26 | [生成一个 token 时，哪些数据可以复用？](2026/10/2026-10-26-prefill-decode-kv-cache/README.md) | 自回归生成、Prefill／Decode、逐层 KV Cache | 第 01、03、10 篇 |
| 12 | 2026-10-27 | [KV Cache 怎么算大小，MHA、GQA、MQA 各改变了什么？](2026/10/2026-10-27-kv-cache-capacity-gqa/README.md) | KV 容量、分组 Attention、缓存 dtype 与 TP 复制 | 第 03、10—11 篇 |
| 13 | 2026-10-28 | [KV Cache 为什么需要分页，逻辑 token 怎样找到物理块？](2026/10/2026-10-28-paged-kv-block-table/README.md) | 分页 KV、块表、槽映射、页尾余量与回收复用 | 第 10—12 篇 |
| 14 | 2026-10-29 | [请求为何需要逐步调度，batch 大小由什么决定？](2026/10/2026-10-29-continuous-batching-scheduling/README.md) | 连续批处理、请求准入、token 预算、KV 容量与延迟口径 | 第 11—13 篇 |
| 15 | 2026-10-30 | [长 Prompt 为什么会干扰其他请求，如何拆分 Prefill？](2026/10/2026-10-30-chunked-prefill-interference/README.md) | 分块 Prefill、跨块因果关系、token 预算与 TTFT／ITL 取舍 | 第 10—11、13—14 篇 |
| 16 | 2026-11-02 | [多个请求什么时候能安全复用同一段前缀？](2026/11/2026-11-02-prefix-cache-safe-reuse/README.md) | 前缀缓存、哈希身份、命中边界、共享块生命周期与隔离 | 第 11、13—15 篇 |
| 17 | 2026-11-03 | [训练的梯度为什么需要通信，通信能否与计算重叠？](2026/11/2026-11-03-ddp-gradient-overlap/README.md) | 数据并行、有效分母、梯度桶、AllReduce、通信重叠与累积 | 第 03、06、09 篇 |
| 18 | 2026-11-04 | [参数之外，训练显存究竟花在哪里？](2026/11/2026-11-04-training-memory-accounting/README.md) | 训练容量、Adam 状态、混合精度、激活、storage 生命周期与 allocator 口径 | 第 01、03、17 篇 |
| 19 | 2026-11-05 | [用重算换显存的代价如何计算？](2026/11/2026-11-05-activation-checkpointing/README.md) | activation checkpointing、分段预算、非重入重算、RNG 与梯度验收 | 第 01、03、18 篇 |
| 20 | 2026-11-06 | [训练在等数据，怎样判断瓶颈在磁盘、CPU 还是传输？](2026/11/2026-11-06-dataloader-input-pipeline/README.md) | DataLoader、输入流水线、worker 容量、预取队列、pinned memory 与分阶段计时 | 第 04、06、18 篇 |
| 21 | 2026-11-09 | [FSDP／ZeRO 怎样分片参数、梯度与优化器状态？](2026/11/2026-11-09-fsdp-zero-state-sharding/README.md) | 模型状态分片、FSDP2、AllGather、ReduceScatter、容量与通信取舍 | 第 17—19 篇 |
| 22 | 2026-11-10 | [训练中断后，checkpoint 怎样恢复一致的进度？](2026/11/2026-11-10-training-checkpoint-recovery/README.md) | 训练恢复、状态快照、RNG、数据进度与存储完成边界 | 第 18—21 篇 |
| 23 | 2026-11-11 | [AllReduce 的数据怎样沿链路流动，为什么增加 GPU 后通信反而更慢？](2026/11/2026-11-11-allreduce-links-topology/README.md) | 环归约、启动成本、共享链路、拓扑与带宽口径 | 第 04、17、21 篇 |
| 24 | 2026-11-12 | [CUDA Graph 怎样减少重复提交开销，哪些动态行为会让捕获失效？](2026/11/2026-11-12-cuda-graph-replay/README.md) | 图捕获、重复提交、固定地址、缓冲区生命周期与成本摊销 | 第 06、09 篇 |
| 25 | 2026-11-13 | [torch.compile 怎样捕获计算，graph break 与重新编译各会增加什么开销？](2026/11/2026-11-13-torch-compile-guards/README.md) | Dynamo／FX、guards、图分段、动态形状与编译成本 | 第 06、09、24 篇 |
| 26 | 2026-11-16 | [CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](2026/11/2026-11-16-cuda-caching-allocator/README.md) | 分配器、块复用、碎片、stream 生命周期与容量排障 | 第 01、18、24 篇 |
| 27 | 2026-11-17 | [Tensor Parallel 怎样切分线性层，AllReduce 与 AllGather 分别出现在何处？](2026/11/2026-11-17-tensor-parallel-linear/README.md) | 列／行切分、梯度与布局、AllReduce／AllGather、Sequence Parallel 与通信预算 | 第 07、17、23 篇 |
| 28 | 2026-11-18 | [Pipeline Parallel 怎样调度 microbatch，气泡和激活显存之间如何取舍？](2026/11/2026-11-18-pipeline-parallel-schedules/README.md) | GPipe／1F1B、microbatch、气泡分母、激活生命周期与一致梯度 | 第 17—19、27 篇 |
| 29 | 2026-11-19 | [Context Parallel 怎样切分长序列，Attention 如何在各 rank 间交换 K／V？](2026/11/2026-11-19-context-parallel-attention/README.md) | Context Parallel、长序列、online softmax、因果布局、K／V 交换与梯度归约 | 第 10、18、23、27 篇 |
| 30 | 2026-11-20 | [MoE 的 token 怎样路由到专家，为什么 Expert Parallel 需要 AllToAll？](2026/11/2026-11-20-moe-expert-parallel-alltoall/README.md) | MoE、Top-k 门控、Expert Parallel、AllToAll、容量与负载均衡 | 第 07、17、23、27 篇 |
| 31 | 2026-11-23 | [训练 profiler 的时间轴怎样区分 CPU 提交、GPU 执行与通信等待？](2026/11/2026-11-23-training-profiler-timeline/README.md) | profiler、异步时间轴、范围统计、通信重叠与瓶颈归因 | 第 06、17、23、28、30 篇 |
| 32 | 2026-11-24 | [异步 checkpoint 怎样与训练重叠，何时才算保存完成？](2026/11/2026-11-24-async-checkpoint-staging/README.md) | checkpoint、快照隔离、异步暂存、背压与保存完成边界 | 第 18、20、22、31 篇 |
| 33 | 2026-11-25 | [训练数据怎样分片并 shuffle，才能兼顾吞吐和可复现性？](2026/11/2026-11-25-data-sharding-shuffle/README.md) | 训练数据、DistributedSampler、物理分片、随机性与恢复游标 | 第 20、22、32 篇 |
| 34 | 2026-11-26 | [变长序列怎样做长度分桶与 packing，padding、吞吐和损失分母有何关系？](2026/11/2026-11-26-length-bucketing-sequence-packing/README.md) | 变长合批、packing、Attention 边界、标签与损失归一化 | 第 01、10、17、33 篇 |
| 35 | 2026-11-27 | [混合精度训练中的 loss scaling、溢出检测与跳步，怎样影响梯度和训练进度？](2026/11/2026-11-27-amp-loss-scaling-skipped-steps/README.md) | AMP、loss scaling、梯度裁剪、溢出检测、跳步与恢复进度 | 第 03、17、18、22、34 篇 |
| 36 | 2026-11-30 | [AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？](2026/11/2026-11-30-adamw-state-weight-decay-precision/README.md) | AdamW、动量、解耦衰减、状态存储、更新精度与恢复 | 第 03、18、22、35 篇 |
| 37 | 2026-12-01 | [训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？](2026/12/2026-12-01-global-gradient-norm-clipping/README.md) | 全局范数、梯度裁剪、累积窗口、分片与副本、更新量 | 第 17、21、35、36 篇 |
| 38 | 2026-12-02 | [学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？](2026/12/2026-12-02-learning-rate-schedule-clocks/README.md) | 学习率、warmup、进度单位、AMP 跳步与状态恢复 | 第 17、22、34—37 篇 |

下一篇候选为在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？

2026-10-22 起按用户要求集中完成起步前 10 篇，使用实际归档日期；日常定时任务仍按工作日每天一篇执行。范围见 [本次任务说明](../docs/BOOTSTRAP10.md)。

完整问题链见 [选题路线](../ROADMAP.md)。
