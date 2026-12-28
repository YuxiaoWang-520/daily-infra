---
chapter: "06-training-memory-and-reliability"
title: "第 6 章：训练显存、容错恢复与性能观测"
status: active
published_sections: 6
planned_sections: 0
---

# 第 6 章：训练显存、容错恢复与性能观测

> 上一章：[第 5 章：分布式并行与集合通信](../05-distributed-parallelism/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 7 章：训练数据流、混合精度与优化动力学](../07-training-data-and-optimization/README.md)

## 本章核心问题

分布式并行让模型在理论上跑了起来，但大规模训练真正落地还要跨过三道系统工程门槛：**算清楚显存到底花在哪、不够时怎样用重算换空间（放得下）；机器随时会挂，中断后怎样把参数、优化器、随机性和数据进度一致拉起且不拖慢训练（断了能续）；吞吐不达预期时，怎样看懂异步时间轴定位真正瓶颈（慢了能查）。**

本章把显存账本、激活重算、同步与异步 Checkpoint 以及 Profiler 瓶颈归因串成一套可验证的训练系统工程方法论。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["06.01 训练显存账本<br/>参数 / 梯度 / 状态 / 激活"] --> S2["06.02 激活重算<br/>显存换计算与 RNG 一致性"]
  S1 --> S3["06.03 Checkpoint 恢复<br/>全状态一致快照"]
  S2 --> S3
  S3 --> S4["06.04 异步 Checkpoint<br/>暂存隔离、背压与落盘边界"]
  S1 --> S5["06.05 Profiler 时间轴<br/>CPU / GPU / 通信瓶颈归因"]
  S5 -. "观测保存停顿与重叠" .-> S4
  S2 --> S6["06.06 长上下文联合调优<br/>CP / expandable_segments / 异步落盘"]
  S4 --> S6
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `06.01` | 已发布 | [参数之外，训练显存究竟花在哪里？](01-training-memory-accounting/README.md) | 静态状态（参数／梯度／Adam 状态）、混合精度主权重、前向激活与 allocator 口径 | `01.01`、`01.03`、`05.01` |
| `06.02` | 已发布 | [用重算换显存的代价如何计算？](02-activation-checkpointing/README.md) | autograd 中间张量留存、分段重算预算、非重入重算、Dropout RNG 保存与验证 | `01.01`、`01.03`、`06.01` |
| `06.03` | 已发布 | [训练中断后，checkpoint 怎样恢复一致的进度？](03-training-checkpoint-recovery/README.md) | 模型／优化器／调度器／RNG／数据游标完整状态、分布式分片保存与原子可见性 | `05.03`、`06.01`、`06.02`、`07.01` |
| `06.04` | 已发布 | [异步 checkpoint 怎样与训练重叠，何时才算保存完成？](04-async-checkpoint-staging/README.md) | 快照隔离边界（staging vs persist）、写入背压、存储失败回滚与 DCP 异步路径 | `06.01`、`06.03`、`06.05`、`07.01` |
| `06.05` | 已发布 | [训练 profiler 的时间轴怎样区分 CPU 提交、GPU 执行与通信等待？](05-training-profiler-timeline/README.md) | 异步时间轴、口径分母、compute／comm 重叠度、长尾同步与假设验证流程 | `02.03`、`05.01`、`05.02`、`05.05`、`05.07` |
| `06.06` | 已发布 | [训练长上下文通信、显存碎片与异步 Checkpoint 联合调优：Ulysses／Ring CP 与 expandable_segments、异步落盘内存峰值协同优化](06-long-context-cp-allocator-and-async-checkpoint/README.md) | USP 2D 切分、GQA KV 复制、`expandable_segments` 20 MiB 页与多 Stream VA、`gc_freq` 与 Host Pinned `pinned_max_round_threshold_mb` | `03.03`、`05.06`、`06.04` |

## 本章工程方法对照

| 工程能力 | 关键量化口径 | 常见盲区 | 验证手段 |
| --- | --- | --- | --- |
| 显存治理（`06.01`、`06.02`） | 静态状态字节数 + 峰值激活 + 临时缓冲；重算只省跨段激活，增加前向算力 | 只看参数大小低估显存；重算忘记保存 RNG 导致 Dropout 前后向不一致 | 核对 `allocated` vs `reserved`；对照开关重算后的精确梯度与随机性 |
| 容错保存（`06.03`、`06.04`） | 区分“已提交异步任务”“主机暂存完成”“持久化落盘并原子切换元数据”三个边界 | 只存模型权重导致恢复后 loss 尖刺；后台写盘慢于保存间隔导致内存积压 | 模拟中断恢复对比连续运行的参数、动量、学习率与数据游标 |
| 性能归因（`06.05`） | 区分 CPU 墙钟、GPU 有效执行、已重叠通信与暴露的通信等待 | 只看算子耗时榜单第一名盲目优化，忽略 GPU 空泡或慢节点同步等待 | 在固定步数对齐多 rank trace，核查关键路径而非孤立 kernel |
| 长上下文联合治理（`06.06`） | 设备 20 MiB VMM 页映射到峰值 + Stream 级 VA 预留 + Host Pinned／`/dev/shm` | 只开 `expandable_segments` 忽略循环引用钉死整页或 Host 2 的幂次舍入翻倍 | 联合审计 USP 切分、`torch.cuda.memory_snapshot()`、`host_memory_stats()` 与 `/dev/shm` 水位 |

## 跨章衔接

- **上承**：与 [第 3 章 `03.03` CUDA Caching Allocator](../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md) 及 [第 5 章：分布式并行](../05-distributed-parallelism/README.md) 互为表里。
- **下启**：数据游标、跳步进度、优化器状态与学习率时钟如何在每一步训练里精确运转与恢复，进入 [第 7 章：训练数据流、混合精度与优化动力学](../07-training-data-and-optimization/README.md)。
