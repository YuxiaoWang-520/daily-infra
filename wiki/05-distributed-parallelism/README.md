---
chapter: "05-distributed-parallelism"
title: "第 5 章：分布式并行与集合通信"
status: active
published_sections: 8
planned_sections: 0
---

# 第 5 章：分布式并行与集合通信

> 上一章：[第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 6 章：训练显存、容错恢复与性能观测](../06-training-memory-and-reliability/README.md)

## 本章核心问题

单张 GPU 的算力和显存远远装不下百亿乃至千亿参数模型。把一个训练步拆给几十、几百乃至上万张卡协同执行，本质上是在回答两件事：**沿着哪一个维度切分（样本、状态、层内隐藏维、层间深度、序列长度还是稀疏专家），以及切分后必须引入哪种集合通信原语、通信能否被计算掩盖？**

本章构成完整的大规模分布式并行（5D 并行 + 集合通信拓扑）教科书主线：从最基础的数据并行（DDP）和底层 AllReduce 环／树链路出发，依次展开 FSDP／ZeRO、Tensor Parallel（TP）、Pipeline Parallel（PP）、Context Parallel（CP）和 MoE Expert Parallel（EP）。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["05.01 DDP 数据并行<br/>梯度桶与通信重叠"] --> S2["05.02 AllReduce 与拓扑<br/>Ring / Tree 与链路瓶颈"]
  S2 --> S3["05.03 FSDP / ZeRO<br/>状态分片与 AG / RS"]
  S2 --> S4["05.04 Tensor Parallel<br/>列 / 行切分与 SP"]
  S4 --> S5["05.05 Pipeline Parallel<br/>GPipe / 1F1B 与气泡"]
  S4 --> S6["05.06 Context Parallel<br/>长序列与 Ring Attention"]
  S4 --> S7["05.07 MoE Expert Parallel<br/>Top-k 路由与 AllToAll"]
  S7 --> S8["05.08 EP 通信计算重叠<br/>DeepEP 分层转发与 DualPipe"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `05.01` | 已发布 | [训练的梯度为什么需要通信，通信能否与计算重叠？](01-ddp-gradient-overlap/README.md) | 数据并行、有效梯度分母、梯度桶（bucket）、AllReduce、反向重叠与梯度累积 | `01.03`、`02.03`、`02.06` |
| `05.02` | 已发布 | [AllReduce 的数据怎样沿链路流动，为什么增加 GPU 后通信反而更慢？](02-allreduce-links-topology/README.md) | Ring ReduceScatter + AllGather、字节流量公式、启动延迟、树算法与网络拓扑瓶颈 | `02.01`、`05.01` |
| `05.03` | 已发布 | [FSDP／ZeRO 怎样分片参数、梯度与优化器状态？](03-fsdp-zero-state-sharding/README.md) | ZeRO Stage 1/2/3、FSDP2、前向 AllGather、反向 ReduceScatter 与显存／通信权衡 | `05.01`、`05.02`、`06.01`、`06.02` |
| `05.04` | 已发布 | [Tensor Parallel 怎样切分线性层，AllReduce 与 AllGather 分别出现在何处？](04-tensor-parallel-linear/README.md) | 列并行／行并行线性层、前后向通信位置、Sequence Parallel 与机内高带宽约束 | `02.04`、`05.01`、`05.02` |
| `05.05` | 已发布 | [Pipeline Parallel 怎样调度 microbatch，气泡和激活显存之间如何取舍？](05-pipeline-parallel-schedules/README.md) | 层间切分、P2P 通信、GPipe vs 1F1B 调度、气泡比例分母与激活存活期 | `05.01`、`05.04`、`06.01`、`06.02` |
| `05.06` | 已发布 | [Context Parallel 怎样切分长序列，Attention 如何在各 rank 间交换 K／V？](06-context-parallel-attention/README.md) | 长序列切分、跨卡 online softmax 合并、Ring Attention 交换与因果负载均衡 | `02.07`、`05.02`、`05.04`、`06.01` |
| `05.07` | 已发布 | [MoE 的 token 怎样路由到专家，为什么 Expert Parallel 需要 AllToAll？](07-moe-expert-parallel-alltoall/README.md) | Top-k 门控路由、专家并行、前后向 AllToAll、容量因子与负载不均 | `02.04`、`05.01`、`05.02`、`05.04` |
| `05.08` | 已发布 | [MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？](08-moe-ep-overlap-deepep-dualpipe/README.md) | 节点级去重、IB→NVLink 同轨转发、Warp Specialization、NCCL Gin、`DualPipe` 双向流水与 `WeightGradStore` | `05.05`、`05.07`、`09.02`、`09.04` |

## 本章 5D 并行策略对比总览

| 并行维度 | 切分对象 | 核心通信原语 | 显存节省重点 | 主要瓶颈与适用边界 |
| --- | --- | --- | --- | --- |
| DDP（`05.01`） | 样本（Batch） | AllReduce（梯度） | 激活随每卡 batch 缩减；参数／状态仍全量复制 | 单卡必须放得下完整模型状态；受最慢节点拖尾影响 |
| FSDP／ZeRO（`05.03`） | 模型状态（优化器／梯度／参数） | AllGather + ReduceScatter | 显著分摊参数、梯度与优化器显存 | 相比 DDP 增加前向与反向参数汇聚通信，需配合预取与重叠 |
| TP（`05.04`） | 层内矩阵权重（隐藏维） | AllReduce（或配合 SP 使用 AG／RS） | 切分单层参数与部分激活 | 通信落在关键路径上、频率高，通常限制在机内高带宽互联（如 NVLink） |
| PP（`05.05`） | 模型层（深度维） | 点对点 P2P（相邻 stage 激活与梯度） | 按 stage 数切分参数与状态 | 存在流水线气泡；microbatch 越多气泡越小，但需用 1F1B 控制激活显存 |
| CP（`05.06`） | 序列长度（Token 维） | Ring P2P／AllGather（K、V 及梯度） | 切分长上下文激活显存 | 因果掩码易造成前后卡负载不均，常用首尾对称切分均衡计算 |
| EP（`05.07`） | MoE 专家参数 | AllToAll（按路由分发与收回 token） | 将稀疏专家参数分摊到多卡 | 路由倾斜会造成热点专家与长尾等待，需要负载均衡与容量控制 |
| DeepEP + DualPipe（`05.08`） | 跨机 EP 流量与双向流水调度 | 节点去重 IB→NVLink + `F&B` 重叠 + `WeightGradStore` | 将跨机 IB 压至 1 份/命中节点并将气泡减半 | 需要机内高 NVLink/IB 带宽比及节点限制路由；DualPipe 需 `2×` 参数副本与 `PP + 1` 激活 |

## 跨章衔接

- **上承**：依赖 [第 2 章 `02.04` GEMM 分块](../02-gpu-and-kernels/04-gemm-tiling/README.md) 与 [`02.07` Attention online softmax](../02-gpu-and-kernels/07-attention-online-softmax/README.md)。
- **下启**：并行策略如何改变显存账本、Checkpoint 分片恢复以及 Profiler 中的通信等待占比，继续阅读 [第 6 章：训练显存、容错恢复与性能观测](../06-training-memory-and-reliability/README.md)。
