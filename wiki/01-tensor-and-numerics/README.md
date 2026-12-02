---
chapter: "01-tensor-and-numerics"
title: "第 1 章：张量布局与数值表示"
status: active
published_sections: 3
planned_sections: 0
---

# 第 1 章：张量布局与数值表示

> [返回全书总目录](../index.md) ｜ 下一章：[第 2 章：GPU 执行模型与核心算子](../02-gpu-and-kernels/README.md)

## 本章核心问题

大模型训练和推理的一切计算，最终都落在一维线性内存上的字节序列和有限位宽的浮点数上。本章回答三个最底层的问题：**同样一个 shape，数据在内存里怎样排布？看似“零拷贝”的视图与广播究竟在什么时候产生真实访存或显存开销？同样一条算式，换成 BF16 或 FP16 后为什么结果会漂移甚至溢出？**

读完本章，你将建立“逻辑形状 → 物理偏移 → 比特表示”的直觉，能够判断 `view`／`reshape`／`contiguous`／广播是否触发物化，并为后续的 GPU 合并访存、混合精度训练和模型量化打下地基。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["01.01 Tensor 布局<br/>shape / stride / 连续性"] --> S2["01.02 广播代价<br/>零 stride 视图与物化"]
  S2 --> S3["01.03 浮点格式<br/>FP32 / BF16 / FP16 与误差"]
  S1 -. "支撑合并访存与分页布局" .-> CH2["第 2 章：GPU 与核心算子"]
  S3 -. "支撑 Tensor Core / AMP / 量化" .-> CH8["第 8 章：模型量化"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `01.01` | 已发布 | [Tensor 的 shape 一样，为什么 view、复制和访问方式仍然不同？](01-tensor-shape-stride-contiguity/README.md) | storage、offset、stride、转置、连续性与 `view`／`reshape` | 无，从零开始 |
| `01.02` | 已发布 | [广播看似没有复制数据，为什么仍可能增加计算或访存？](02-broadcasting-cost/README.md) | 零 stride 扩展、输出物化、大中间张量 OOM 与反向梯度归约 | `01.01` |
| `01.03` | 已发布 | [同一个计算，为什么 FP32、BF16、FP16 的结果不同？](03-floating-point-formats/README.md) | 符号／指数／尾数位宽、动态范围、舍入与累加顺序、误差验收口径 | `01.01`、`01.02` |

## 本章核心概念总览

| 维度 | 核心机制 | 常见误区 | 工程关注点 |
| --- | --- | --- | --- |
| 内存布局（`01.01`） | 物理地址由 `storage_offset + sum(idx_i * stride_i)` 决定；转置与切片只改元信息，不搬数据 | 把 `shape` 相同当成内存排列相同，或以为 `transpose()` 一定会复制内存 | 非连续张量触发 `contiguous()` 隐式拷贝，或导致 GPU 无法合并访存 |
| 广播与物化（`01.02`） | 广播通过 `stride = 0` 逻辑复读同一元素，但二元算子输出仍按广播后形状分配与写回 | 以为广播零拷贝就等于零显存、零计算成本 | 形状不慎对齐出高维中间张量导致 OOM；反向传播需沿广播维度求和 |
| 浮点表示（`01.03`） | 指数决定可表示范围，尾数决定相对精度；BF16 保范围舍精度，FP16 保精度舍范围 | 把 BF16／FP16 与 FP32 逐元素完全相等当成正确性验收标准 | FP16 易上溢为 `inf` 或下溢归零；大数加小数受累加顺序与累加精度影响 |

## 跨章衔接

- **后续基础**：完成本章后，进入 [第 2 章：GPU 执行模型与核心算子](../02-gpu-and-kernels/README.md)，把内存布局与字节数放进 Roofline、线程映射与 GEMM 分块中计算。
- **进阶延伸**：`01.03` 的浮点表示直接衔接到 [第 7 章 `07.04` AMP loss scaling](../07-training-data-and-optimization/04-amp-loss-scaling-skipped-steps/README.md) 与 [第 8 章：模型量化](../08-quantization/README.md)。
