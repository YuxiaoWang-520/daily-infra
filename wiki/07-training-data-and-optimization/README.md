---
chapter: "07-training-data-and-optimization"
title: "第 7 章：训练数据流、混合精度与优化动力学"
status: active
published_sections: 7
planned_sections: 0
---

# 第 7 章：训练数据流、混合精度与优化动力学

> 上一章：[第 6 章：训练显存、容错恢复与性能观测](../06-training-memory-and-reliability/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 8 章：模型量化原理、算法与工程落地](../08-quantization/README.md)

## 本章核心问题

把视线聚焦到**一次完整训练步（Data → Forward/Backward → Scale/Clip → Optimizer Update → LR Step）**的每一个环节：为什么 GPU 常在等数据？变长序列打包减少 padding 后，为什么损失曲线和梯度尺度反而对不上了？混合精度溢出跳步、AdamW 解耦衰减、分片场景下的全局梯度范数裁剪，以及学习率调度时钟，各自怎样改变真实的参数更新？

本章前半部分（`07.01`—`07.03`）打通“磁盘／对象存储 → CPU 预处理 → 分布式分片 → 序列打包”的数据供给链，后半部分（`07.04`—`07.07`）打通“混合精度缩放 → AdamW 状态更新 → 全局梯度裁剪 → 学习率时钟”的优化闭环。

## 知识地图与学习顺序

```mermaid
flowchart LR
  subgraph DATA["数据供给链"]
    S1["07.01 DataLoader 流水线<br/>磁盘 / CPU / H2D 瓶颈"] --> S2["07.02 分片与 Shuffle<br/>分布式采样与恢复游标"]
    S2 --> S3["07.03 分桶与 Packing<br/>样本边界与损失分母"]
  end
  subgraph OPT["梯度与参数更新链"]
    S4["07.04 AMP Loss Scaling<br/>溢出检测与跳步进度"] --> S5["07.05 AdamW 机制<br/>动量、解耦衰减与精度"]
    S5 --> S6["07.06 全局梯度裁剪<br/>累积窗口与分片去重"]
    S6 --> S7["07.07 学习率时钟<br/>step / token 与 warmup"]
  end
  S3 --> S4
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `07.01` | 已发布 | [训练在等数据，怎样判断瓶颈在磁盘、CPU 还是传输？](01-dataloader-input-pipeline/README.md) | DataLoader worker 池、预取队列、pinned memory、非阻塞 H2D 与分阶段计时 | `02.01`、`02.03`、`06.01` |
| `07.02` | 已发布 | [训练数据怎样分片并 shuffle，才能兼顾吞吐和可复现性？](02-data-sharding-shuffle/README.md) | DistributedSampler、两级 `drop_last`、物理分片、顺序 I/O 与断点恢复游标 | `06.03`、`06.04`、`07.01` |
| `07.03` | 已发布 | [变长序列怎样做长度分桶与 packing，padding、吞吐和损失分母有何关系？](03-length-bucketing-sequence-packing/README.md) | 长度分桶、sequence packing、块对角因果 mask、标签边界与有效 token 损失分母 | `01.01`、`02.07`、`05.01`、`07.02` |
| `07.04` | 已发布 | [混合精度训练中的 loss scaling、溢出检测与跳步，怎样影响梯度和训练进度？](04-amp-loss-scaling-skipped-steps/README.md) | 动态 GradScaler、先 unscale 再 clip、累积窗口不变 scale 与跳步进度计数 | `01.03`、`05.01`、`06.01`、`06.03`、`07.03` |
| `07.05` | 已发布 | [AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？](05-adamw-state-weight-decay-precision/README.md) | 一阶／二阶矩状态、解耦权重衰减 vs L2 正则、零梯度衰减与低精度更新漂移 | `01.03`、`06.01`、`06.03`、`07.04` |
| `07.06` | 已发布 | [训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？](06-global-gradient-norm-clipping/README.md) | 全局 L2 范数跨卡归约、累积窗口末尾裁剪、FSDP／DTensor 分片与副本去重 | `05.01`、`05.03`、`07.04`、`07.05` |
| `07.07` | 已发布 | [学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？](07-learning-rate-schedule-clocks/README.md) | 调度横轴单位、取样时点、warmup 曲线差异、AMP 跳步语义与恢复顺序一致性 | `05.01`、`06.03`、`07.03`—`07.06` |

## 一次训练步的关键不变量清单

| 环节 | 必须守住的不变量 | 典型隐蔽 bug |
| --- | --- | --- |
| 数据供给（`07.01`—`07.03`） | 跨样本 Attention 与 label 严格隔离；多卡间样本不重不漏；梯度／loss 分母口径一致 | packing 后忘记隔离 position id 或 mask；不同 rank 有效 token 数不同却简单等权平均 |
| 梯度处理（`07.04`、`07.06`） | 先完成整个累积窗口并 `unscale_()`，再在全局去重分片上求 L2 范数并裁剪 | 各卡独立裁范数导致全局方向和幅度偏移；TP／DP 副本被重复计入平方和 |
| 参数与调度（`07.05`、`07.07`） | 区分 microbatch、尝试窗口、实际优化器更新与有效 token；按正确顺序恢复优化器与调度器 | AMP 跳步后调度器提前推进；恢复 checkpoint 顺序反了导致 `get_last_lr()` 与实际 `lr` 分歧 |

## 跨章衔接

- **上承**：数据与优化器细节强依赖 [第 1 章 `01.03` 浮点格式](../01-tensor-and-numerics/03-floating-point-formats/README.md)、[第 5 章：分布式并行](../05-distributed-parallelism/README.md) 与 [第 6 章：训练显存与容错恢复](../06-training-memory-and-reliability/README.md)。
- **下启**：接下来可以进入专题章 [第 8 章：模型量化原理、算法与工程落地](../08-quantization/README.md)，深入低比特表示、校准算法与量化算子实现。
