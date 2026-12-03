---
chapter: "08-quantization"
title: "第 8 章：模型量化原理、算法与工程落地"
status: active
published_sections: 7
planned_sections: 0
---

# 第 8 章：模型量化原理、算法与工程落地

> 上一章：[第 7 章：训练数据流、混合精度与优化动力学](../07-training-data-and-optimization/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 9 章：集群互联、RDMA 网络与集合通信调优](../09-networking-and-rdma/README.md)

## 本章核心问题

大模型在推理 Decode 阶段受制于权重和 KV Cache 的显存带宽与容量，在 Prefill 和训练阶段又受制于矩阵乘算力与显存墙。**量化（Quantization）试图用更低位宽（INT8、INT4、FP8、FP4）存储甚至计算张量，但位宽一旦压低，舍入误差、截断误差和激活离群值（outliers）就会迅速拉垮模型精度；即使精度稳住了，如果反量化开销盖过带宽收益、或者格式不满足硬件 Tensor Core 约束，速度反而可能变慢。**

本章沿着“数学表示 → 精度难题与算法 → 硬件与算子 → 引擎落地”的完整链路展开，回答四个贯通全章的问题：
1. 浮点张量怎样映射到整数或低精度浮点网格？不同粒度（per-tensor／per-channel／per-group）改变了什么误差与元数据成本？
2. 为什么大模型激活中极少数离群通道会毁掉整层量化？SmoothQuant、旋转变换与 GPTQ／AWQ 各自用什么数学手段绕开它？
3. 什么时候靠减少显存搬运提速（W4A16 带宽受限），什么时候靠低精度矩阵指令提速（W8A8／FP8 算力受限）？
4. 在真实推理引擎（如 PyTorch、TransformerEngine、vLLM／Marlin／Machete）中，权重打包布局、反量化融合与 KV Cache 量化怎样闭环验收？

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["08.01 量化基础<br/>仿射 / 对称、粒度与误差"] --> S2["08.02 激活离群值<br/>SmoothQuant 与旋转变换"]
  S1 --> S3["08.03 仅权重量化<br/>W4A16、GPTQ 与 AWQ"]
  S1 --> S4["08.04 FP8 量化<br/>E4M3 / E5M2 与缩放策略"]
  S3 --> S5["08.05 量化 GEMM 算子<br/>权重重排与反量化融合"]
  S4 --> S5
  S2 --> S6["08.06 KV Cache 量化<br/>校准验收与引擎落地"]
  S5 --> S6
  S4 --> S7["08.07 Blackwell FP4 微缩放<br/>NVFP4 / MXFP4 与 tcgen05"]
  S5 --> S7
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `08.01` | 已发布 | [量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？](01-quantization-basics-scale-zeropoint/README.md) | 仿射／对称量化、`scale`／`zero_point`、per-tensor／channel／group、截断 vs 舍入误差与整数域矩阵乘 | `01.03`、`02.01` |
| `08.02` | 已发布 | [为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？](02-activation-outliers-smoothquant-rotation/README.md) | 通道离群值、SmoothQuant 离线折叠、正交旋转（QuaRot／SpinQuant）、RMSNorm 可交换性与在线 Hadamard | `02.04`、`08.01` |
| `08.03` | 已发布 | [W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？](03-weight-only-quantization-gptq-awq/README.md) | Decode 带宽受限、GPTQ 二阶 Hessian 补偿与 `desc_act`、AWQ 激活感知通道缩放与校准集泛化 | `02.01`、`04.01`、`08.01` |
| `08.04` | 已发布 | [FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？](04-fp8-quantization-and-scaling/README.md) | E4M3FN／E5M2 位编码、Delayed／Dynamic／Blockwise（`1×128`×`128×128`）缩放与 WGMMA 累加提升 | `01.03`、`02.05`、`08.01` |
| `08.05` | 已发布 | [为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？](05-quantized-gemm-kernels-and-layout/README.md) | 两阶段 HBM 流量陷阱、交错打包与 Marlin 重排、IEEE-754 `0x6400`／`lop3` 寄存器反量化与 batch 拐点 | `02.04`、`02.05`、`02.06`、`08.03`、`08.04` |
| `08.06` | 已发布 | [KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？](06-kv-cache-quantization-and-serving/README.md) | FP8 分页 KV 写入／解码、K／V 离群不对称与 pre-RoPE、Attention Sink、Prefix Cache 指纹隔离与上线四门禁 | `04.02`、`04.03`、`08.01`、`08.04` |
| `08.07` | 已发布 | [Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 tcgen05 张量核指令怎样改变训练与推理边界？](07-fp4-nvfp4-mxfp4-microscaling/README.md) | E2M1 离散网格、NVFP4（块 16 `E4M3` + 全局 `FP32`）vs MXFP4（块 32 `E8M0`）、2D 权重缩放／`wgrad` RHT／随机舍入、4/6 与 `128×4` Swizzle／`tcgen05` | `08.04`、`08.05`、`11.03` |

## 本章量化方案决策对照总表

| 方案类别 | 权重／缓存存储 | 计算路径 | 核心收益来源 | 关键前提与退化边界 | 对应小节 |
| --- | --- | --- | --- | --- | --- |
| W4A16（GPTQ／AWQ + Marlin） | INT4（`group_size=128` 约 `4.125–4.25 bit`） | 寄存器在线反量化至 FP16／BF16 Tensor Core | 小 batch Decode 的权重 HBM 读取量降低约 `3.5–3.8×` | 依赖离线重排与融合反量化；大 batch 进入算力区后被反量化指令拖累反输 FP16／FP8 | `08.03`、`08.05` |
| W8A8-INT（SmoothQuant／旋转） | INT8 权重 + INT8 激活 | INT8 矩阵指令 + INT32 累加 + 后处理反缩放 | Prefill 与大 batch 算力、带宽双降 | 激活不能按内积维 per-channel 缩放；系统离群值靠 SmoothQuant 离线折叠，动态离群值靠在线 Hadamard | `08.01`、`08.02` |
| W8A8-FP8（Delayed／Dynamic／Blockwise） | FP8 E4M3（反向梯度常用 E5M2） | FP8 Tensor Core + 高精度 FP32 累加／周期提升 | 兼顾动态范围与低比特吞吐（需 Ada／Hopper／Blackwell 硬件） | Delayed 缩放怕突发尖峰裁剪；Blockwise `1×128` 隔离离群但需每 $K$-tile 缩放提升 | `08.04` |
| KV Cache 量化（FP8／INT4） | FP8 静态／动态或 K per-channel + V per-token INT4 | `reshape_and_cache` 写入量化，PagedAttention 读取反量化 | 长上下文高并发下直接翻倍并发容量与减半 Decode KV 读流量 | 未校准 `scale=1.0` 会严重截断；Prefix Cache 块哈希必须绑定 KV 量化格式与缩放策略防串用 | `08.06` |
| W4A4 微缩放（NVFP4／MXFP4） | E2M1 + `1×16` E4M3（NVFP4 `4.5 bit`）或 `1×32` E8M0（MXFP4 `4.25 bit`） | `tcgen05.mma.kind::mxf4nvf4` 硬件 TMEM 融合反量化（仅 TN） | 权重与激活带宽再腰斩，且算力峰值相对 FP8 再翻倍（需 Blackwell SM100+） | `E8M0` 跳档损耗收敛；需 `128×4` 5D Swizzle 否则 L2 抖动跌至 ~70 TFLOP/s；拐点 $M^*$ 不降反升 | `08.07` |

## 跨章衔接

- **上承**：依托 [01.03 浮点格式](../01-tensor-and-numerics/03-floating-point-formats/README.md)、[02.01 Roofline](../02-gpu-and-kernels/01-roofline-basics/README.md)、[02.05 Tensor Core](../02-gpu-and-kernels/05-tensor-core-conditions/README.md) 与 [第 4 章：推理引擎](../04-inference-serving/README.md)。
- **下启**：量化与在线推理压测、PD 分离及投机解码的协同，见 [第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)。
