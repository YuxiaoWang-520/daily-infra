---
chapter: "02-gpu-and-kernels"
title: "第 2 章：GPU 执行模型与核心算子"
status: active
published_sections: 7
planned_sections: 0
---

# 第 2 章：GPU 执行模型与核心算子

> 上一章：[第 1 章：张量布局与数值表示](../01-tensor-and-numerics/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 3 章：编译、运行时与显存管理](../03-compiler-runtime-and-memory/README.md)

## 本章核心问题

单张 GPU 上，为什么把计算量砍半不一定变快，而减少一次显存读写却可能直接提速数倍？本章沿着单卡算子性能工程的主线推进：**先学会用 Roofline 判断瓶颈在算力还是带宽，再理解 GPU 的线程层级与异步执行模型，最后拆解 AI 模型里最重要的两类核心算子优化——GEMM（分块与 Tensor Core）与 Attention（算子融合与 online softmax）。**

读完本章，你将能够用笔算出一个算子的算术强度和访存账本，正确测量 GPU 耗时，理解矩阵分块与片上复用的本质，并从零推导出 FlashAttention 为何能消去 $O(N^2)$ 中间显存。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["02.01 Roofline 基础<br/>算力 vs 带宽瓶颈"] --> S2["02.02 GPU 并行映射<br/>thread / warp / block"]
  S2 --> S3["02.03 异步执行与计时<br/>stream / event / 同步"]
  S2 --> S4["02.04 GEMM 分块<br/>tiling 与片上复用"]
  S4 --> S5["02.05 Tensor Core 条件<br/>dtype / 对齐 / MMA"]
  S3 --> S6["02.06 算子融合<br/>访存收益 vs 资源压力"]
  S4 --> S6
  S5 --> S7["02.07 Attention 分块<br/>online softmax 与 FlashAttention"]
  S6 --> S7
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `02.01` | 已发布 | [一个算子究竟受算力还是内存带宽限制？](01-roofline-basics/README.md) | FLOPs、字节流量、算术强度、硬件脊点与 Roofline 模型 | `01.01`—`01.03` |
| `02.02` | 已发布 | [GPU 如何把一次算子调用分配给线程、warp 和 block？](02-gpu-parallel-mapping/README.md) | SIMT、warp 调度、边界 mask、合并访存、共享内存与占用率 | `01.01`、`02.01` |
| `02.03` | 已发布 | [GPU 计时为什么需要理解异步执行和同步？](03-gpu-asynchronous-timing/README.md) | CPU 提交 vs GPU 执行、stream 队列、CUDA Event、warmup 与同步 | `02.01`、`02.02` |
| `02.04` | 已发布 | [为什么矩阵乘法需要分块与数据复用？](04-gemm-tiling/README.md) | 块乘代数、片上 SRAM 复用、HBM 流量账本、边界 tile 与资源约束 | `01.01`、`02.01`—`02.03` |
| `02.05` | 已发布 | [Tensor Core 怎样使用，什么条件决定它是否有效？](05-tensor-core-conditions/README.md) | 存储／计算／累加类型、MMA 形状对齐、padding、编译器判定与指令证据 | `01.03`、`02.02`、`02.04` |
| `02.06` | 已发布 | [算子融合什么时候划算，什么时候会适得其反？](06-kernel-fusion/README.md) | 中间张量消除、kernel 启动开销、寄存器溢出与共享内存压力 | `01.02`、`02.01`、`02.03`—`02.05` |
| `02.07` | 已发布 | [Attention 的计算与中间张量从哪里来，为什么需要分块？](07-attention-online-softmax/README.md) | 标准 Attention 中间矩阵、安全 softmax、online softmax 与 FlashAttention 分块 | `01.03`、`02.04`—`02.06` |

## 本章核心规律总览

| 阶段 | 核心瓶颈 | 关键优化杠杆 | 主要代价与边界 |
| --- | --- | --- | --- |
| 瓶颈诊断（`02.01`、`02.03`） | 算力受限 vs 带宽受限 vs CPU 提交受限 | 算术强度对比硬件脊点；warmup + 正确同步 + Event 计时 | 忽略异步同步只测到 Python 提交耗时；忽视 launch 延迟会误判小算子 |
| 访存与并行（`02.02`、`02.04`） | HBM 带宽远低于片上 SRAM 与计算峰值 | warp 合并访存；GEMM 按 tile 驻留共享内存与寄存器反复复用 | tile 过大会压低 SM 活跃 block 数（占用率）甚至寄存器溢出 |
| 硬件加速与融合（`02.05`、`02.06`、`02.07`） | 标量／低效指令与多次 HBM 中间落盘 | 满足 dtype 与对齐走 Tensor Core；融合逐元素与归约；Attention 用 online softmax 分块融合 | 融合过多导致寄存器压力反降吞吐；Attention 反向需重算以换显存 |

## 跨章衔接

- **上承**：依赖 [第 1 章：张量布局与数值表示](../01-tensor-and-numerics/README.md) 的连续性与浮点表示。
- **下启**：
  - 想看框架如何把算子打包捕获、编译融合与管理显存池，继续读 [第 3 章：编译、运行时与显存管理](../03-compiler-runtime-and-memory/README.md)；
  - 想看 Attention 如何在自回归生成中演进为 KV Cache 与推理引擎，直接进入 [第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)；
  - 想看低比特矩阵乘如何利用带宽与 Tensor Core，进入 [第 8 章：模型量化](../08-quantization/README.md)。
