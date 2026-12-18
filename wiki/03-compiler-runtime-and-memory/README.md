---
chapter: "03-compiler-runtime-and-memory"
title: "第 3 章：编译、运行时与显存管理"
status: active
published_sections: 4
planned_sections: 0
---

# 第 3 章：编译、运行时与显存管理

> 上一章：[第 2 章：GPU 执行模型与核心算子](../02-gpu-and-kernels/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)

## 本章核心问题

写好单个算子只是第一步。真实的 PyTorch 模型每次迭代包含成百上千次小算子调用与临时张量分配：**为什么 GPU 算力明明很空，整体却卡在 CPU 逐条发射？框架编译器 `torch.compile` 如何捕获动态 Python 代码并在编译与运行之间做取舍？显存明明还有空闲总量，为什么 `cudaMalloc` 或 caching allocator 仍然报 OOM？**

本章把视线从单算子抬升到框架运行时层，串联起“图捕获重放 → 编译与 guard 缓存 → 显存池复用与碎片治理”三块核心机制。

## 知识地图与学习顺序

```mermaid
flowchart LR
  K0["延伸全景阅读<br/>一段训练代码怎样落到芯片"] -. "全栈 9 层视角" .-> S1
  S1["03.01 CUDA Graph<br/>静态捕获与固定地址重放"] --> S2["03.02 torch.compile<br/>Dynamo / FX / guards 与重编译"]
  S1 --> S3["03.03 CUDA Caching Allocator<br/>显存池复用、stream 生命周期与碎片"]
  S2 --> S4["03.04 Inductor 与 CUDAGraphTrees<br/>Symbolic Shapes、融合索引与私有池"]
  S1 --> S4
  S2 -. "编译融合与缓存成本" .-> CH4["第 4 章：推理引擎与调度"]
  S3 -. "reserved vs allocated 排障" .-> CH6["第 6 章：训练显存与容错"]
  S4 -. "Triton 代码生成深化" .-> CH11["第 11 章：自定义 Kernel 与 Triton"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `03.01` | 已发布 | [CUDA Graph 怎样减少重复提交开销，哪些动态行为会让捕获失效？](01-cuda-graph-replay/README.md) | CPU launch 开销、stream capture、固定缓冲区地址、图实例化与成本摊销 | `02.03`、`02.06` |
| `03.02` | 已发布 | [torch.compile 怎样捕获计算，graph break 与重新编译各会增加什么开销？](02-torch-compile-guards/README.md) | TorchDynamo、FX 图、guards 校验、graph break、动态 shape 与编译缓存 | `02.03`、`02.06`、`03.01` |
| `03.03` | 已发布 | [CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](03-cuda-caching-allocator/README.md) | segment／block 池化、`allocated` vs `reserved`、跨 stream 回收与碎片排障 | `01.01`、`03.01`、`06.01` |
| `03.04` | 已发布 | [torch.compile（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？](04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) | `ShapeEnv` `0/1` 特化、unbacked `SymInt`、`torch._check`、`Scheduler` 融合门、`ModularIndexing` 与 `CUDAGraphTrees` | `03.01`—`03.03`、`11.01` |

### 全栈全景延伸阅读（按需知识库）

- [一段训练代码怎样落到芯片，自研训练加速器需要补齐哪些层？](../../knowledge/2026/11/2026-11-16-training-code-to-silicon/README.md)：用 9 层职责串联模型代码、框架、算子库、编译器、运行时、驱动与芯片硬件边界，适合在读本章前后建立全栈鸟瞰图。

## 本章核心机制对照

| 机制 | 解决的核心开销 | 成立的前提约束 | 典型失效／反噬场景 |
| --- | --- | --- | --- |
| CUDA Graph（`03.01`） | 高频小 kernel 的 CPU 逐条发射延迟 | 执行拓扑、张量地址与 shape 在重放期间保持稳定 | 动态控制流、主机同步（如 `.item()`）、捕获期间动态分配变化地址 |
| `torch.compile`（`03.02`） | Python 解释开销与未融合算子的多余 HBM 读写 | 计算能稳定落入同一套 guards 覆盖的编译图 | 频繁 graph break 切碎优化机会；输入 shape 持续抖动触发反复重编译 |
| CUDA Caching Allocator（`03.03`） | 避免每次张量创建／销毁都走昂贵的系统级 `cudaMalloc`／`cudaFree` | 块大小分布与 stream 释放节奏相对平稳 | 交错生命周期造成外部碎片；跨 stream 缓冲尚未安全回收导致 `reserved` 居高不下 |
| Symbolic Shapes + Inductor + CUDAGraphTrees（`03.04`） | 动态形状免重编译、跨算子寄存器／SRAM 融合与多分支图私有池复用 | 尺寸满足 `ValueRanges` 约束、`MemoryDep` 对齐且离散尺寸数有界 | `0/1` 特化重编译、unbacked `GuardOnDataDependentSymNode`、`ExternKernel` 阻断融合、连续变长撑爆图元数据 |

## 跨章衔接

- **上承**：建立在 [第 2 章 `02.03` GPU 异步执行与 stream](../02-gpu-and-kernels/03-gpu-asynchronous-timing/README.md) 和 [`02.06` 算子融合](../02-gpu-and-kernels/06-kernel-fusion/README.md) 之上。
- **下启**：
  - 推理系统重度依赖 CUDA Graph（消除 Decode 发射开销）与显存池规划，见 [第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)；
  - 训练侧显存账本与分配器指标联合排障，见 [第 6 章：训练显存、容错恢复与性能观测](../06-training-memory-and-reliability/README.md)；
  - 深入 Triton Block 编程、IR 与流水线调优，见 [第 11 章：自定义 Kernel、Triton 与底层性能调优](../11-kernel-engineering-and-triton/README.md)。
