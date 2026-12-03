---
title: "Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 tcgen05 张量核指令怎样改变训练与推理边界？"
date: "2026-12-03"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "07"
article_id: "08.07"
topics: [quantization, fp4, nvfp4, mxfp4, microscaling, tcgen05, blackwell, rht, 4over6]
prerequisites: ["08.04", "08.05", "11.03"]
source_checked_at: "2026-12-03T11:03:20+08:00，固定 TransformerEngine (d40d1c62)、vLLM (03344b1b)、Triton (9881bfbfb) 与 arXiv:2509.25149v2 / 2512.02010"
---

# Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 tcgen05 张量核指令怎样改变训练与推理边界？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.07` ｜ 发布日期：`2026-12-03`
> 上一节：[KV Cache 量化与推理落地](../06-kv-cache-quantization-and-serving/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：把矩阵乘进一步压缩到 4-bit 浮点（FP4 E2M1，仅有 16 个离散值且 `[4, 6]` 区间步长高达 `2.0`）后，单纯做张量级甚至 `1×128` 缩放已无法保住模型精度，必须依赖**硬件原生支持的细粒度微缩放（Microscaling）**——每 16 个（**NVFP4**，配合 `FP8 E4M3` + 全局 `FP32`，有效位宽 `4.50 bit`）或 32 个（**MXFP4**，配合纯 2 的幂次 `E8M0`，有效位宽 `4.25 bit`）元素沿归约维 $K$ 共享一个局部缩放因子，并由 Blackwell **`tcgen05.mma`** 直接在 Tensor Memory（TMEM）里硬件融合反量化。与直觉相反的是：FP4 虽然再次腰斩带宽，却把硬件算力推高到 FP8 的 `2×`、BF16 的 `4×`，使单个 GEMM 进入算力受限区的 batch 拐点 $M^*$ 从 BF16 的 `326` **不降反升**到 NVFP4 的 `488`；同时，如果忽略 Scale 的 **`128×4` 5D Swizzle 重排**，L2 与 L1TEX 缓存行 thrashing 会把 `2000+ TFLOP/s` 的硬件算力打回 `70 TFLOP/s`。而在预训练侧，NVFP4 需要靠 **2D `16×16` 权重缩放**、**仅用于 `wgrad` 的 `16×16` 随机 Hadamard 变换（RHT）**、**梯度随机舍入（SR）** 与 **约 15% 高精度保留层**四柱协同才能逼近 FP8 收敛。

前置知识：[08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md)、[08.05 量化 GEMM 算子与打包布局](../05-quantized-gemm-kernels-and-layout/README.md)、[11.03 软件流水线、TMA 与 Warp 分工](../../11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设团队把一套 70B／12B 模型的线性层（以典型投影层 `[M, K] × [K, N]`、`N = K = 4096` 为例）从 Hopper 的 FP8（8 bit）迁往 Blackwell（SM100）的原生 **FP4**，期待两件事同时发生：权重和激活流量减半、Tensor Core 算力再翻倍。

上线前做原型验证，却立刻撞上三个反直觉现象：

1. **精度掉得莫名其妙**：同样是 4-bit 微缩放，换成 OCP 标准的 **MXFP4** 后，明明每个元素只比 **NVFP4** 少 `0.25 bit`，在 NVIDIA 8B 模型的 1T token 预训练对比里，MXFP4 的相对 loss 误差却比 NVFP4 高出 `1%`（`2.5%` vs `1.5%`），需要多训 **36% 的 token（`1.36T` vs `1.0T`）** 才能追平；而在推理微调里，有些全正/近满量程块甚至需要用 **`Four Over Six（4/6）`** 故意把局部最大值从 `6` 缩成 `4` 才更准。
2. **吞吐暴跌三十倍**：用 Triton Gluon 写出正确的 Blackwell `tcgen05_mma_scaled` 核函数，按普通行主序 `[M, K // VEC_SIZE]` 传入缩放因子，在 `8192×8192×8192` 矩阵乘上实测竟只跑出 **`67–71 TFLOP/s`**，还不如一张旧卡的 FP16！
3. **小 batch 并没有吃满 4× 算力**：即便把算子调优到 `2000+ TFLOP/s`，在线推理 `M = 16` 或 `M = 128` 时算力利用率依然极低，甚至比 FP8 时代更“吃不满 Tensor Core”。

这三条工程谜题共同指向本节唯一的主问题：

> **块大小 16（NVFP4）与 32（MXFP4）两种微缩放格式在数值表达与训练稳定性上究竟差在哪里，Blackwell 的 `tcgen05` 张量核指令与 `128×4` Scale Swizzle 又如何改写算子执行路径与训练／推理 Roofline 边界？**

---

## 2. 先补齐必要基础：4-bit 浮点 E2M1 与两代微缩放格式

### 2.1 先数清楚这 16 个数：E2M1 位编码与非均匀步长

在 [08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md) 中，我们看到 FP8 E4M3 有 254 个有限码点、每个正规区间有 8 档尾数。把位宽再砍一半到 **4-bit E2M1**（`1` 位符号 `S`、`2` 位指数 `E`、`1` 位尾数 `M`，指数偏置 $\text{bias} = 1$）后，整个数系总共只有 $2^4 = \mathbf{16}$ 个码点，且**没有 $\pm\infty$、也没有 `NaN`**（4 位全用来表示有限数）：

| 4-bit 编码（`S.EE.M`） | 数值类型 | 二进制计算公式 | 对应实数值 | 与上一正数步长 |
| --- | --- | --- | --- | --- |
| `0.00.0` (`0x0`) | 正零 | $+0$ | `0.0` | — |
| `0.00.1` (`0x1`) | 次正规数 | $0.5 \times 2^{1-1}$ | `0.5` | `+0.5` |
| `0.01.0` (`0x2`) | 正规数 | $(1 + 0/2) \times 2^{1-1}$ | `1.0` | `+0.5` |
| `0.01.1` (`0x3`) | 正规数 | $(1 + 1/2) \times 2^{1-1}$ | `1.5` | `+0.5` |
| `0.10.0` (`0x4`) | 正规数 | $(1 + 0/2) \times 2^{2-1}$ | `2.0` | `+0.5` |
| `0.10.1` (`0x5`) | 正规数 | $(1 + 1/2) \times 2^{2-1}$ | `3.0` | **`+1.0`** |
| `0.11.0` (`0x6`) | 正规数 | $(1 + 0/2) \times 2^{3-1}$ | `4.0` | **`+1.0`** |
| `0.11.1` (`0x7`) | 正规数 | $(1 + 1/2) \times 2^{3-1}$ | **`6.0`** | **`+2.0`** |
| `1.00.0..1.11.1` (`0x8..0xF`) | 负数镜像 | 取反符号位 | `-0.0 .. -6.0` | 对称镜像 |

把这张表里的**相邻步长**盯紧，一个在 FP8 时代很少露面的几何隐患瞬间暴露出来：
- 在 `[0, 2]` 之间，刻度步长只有 **`0.5`**（最大舍入误差 `0.25`）；
- 在 `[2, 4]` 之间，刻度步长翻倍为 **`1.0`**（最大舍入误差 `0.5`）；
- 在 `[4, 6]` 之间，**总共只有 `4.0` 和 `6.0` 两个码点，步长骤增到 `2.0`（最大舍入误差高达 `1.0`）**！

按 Blackwell PTX `cvt.rn.satfinite.e2m1x2.f32`（及 TransformerEngine [reference_nvfp4.py](evidence/upstream/TransformerEngine/reference_nvfp4.py-excerpt.txt) 中的 `cast_to_fp4x2`）的**最近偶数舍入（RTNE）**规则，我们在本节练习一中实测探测半数边界点 `[0.25, 0.5, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]`，得到输出精确为 **`[0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]`**：
- 注意 `5.0` 刚好落在 `4.0`（编码 `0b0110`，偶数尾数）与 `6.0`（编码 `0b0111`，奇数尾数）正中，因此舍入成 `4.0`，误差高达 `1.0`；
- 同样，`0.25` 落在 `0.0` 与 `0.5` 正中，舍入成 `0.0`——凡是缩放到 `(-0.25, +0.25]` 之间的小信号或微弱梯度，在确定性 RTNE 下**全部直接归零**！

### 2.2 第一个自然疑问：为什么 E8M0 的“纯 2 的幂次”缩放会让 MXFP4 浪费一半动态范围？

现在对比业界并行的两种 FP4 微缩放规范：**OCP MXFP4**（[quantize_mxfp4.cuh](evidence/upstream/TransformerEngine/quantize_mxfp4.cuh-excerpt.txt)、[_downcast_to_mxfp.py](evidence/upstream/triton/_downcast_to_mxfp.py-excerpt.txt)）与 **NVIDIA NVFP4**（[nvfp4.rst](evidence/upstream/TransformerEngine/nvfp4.rst)、[core_nvfp4.cuh](evidence/upstream/TransformerEngine/core_nvfp4.cuh)）。

拿一个 **32 元素的小向量**做口算：假设前面元素在 `[-2.0, +2.0]` 均匀分布，仅首两个元素为 `6.3` 与 `-6.1`（整块绝对最大值 $\text{amax} = 6.3$）。

1. **MXFP4（`block_size = 32`，缩放类型 `E8M0`）**：
   `E8M0` 拥有 8 位指数、0 位尾数、无符号位（偏置 `127`，编码 $0\dots 254$ 表示 $2^{-127}\dots 2^{127}$，$255$ 表示 `NaN`）。由于**没有尾数位**，它只能表示整档 $2$ 的幂次！
   为了不把 `6.3` 截断，OCP / Triton 默认 `ROUND_UP` 规则计算：
   $$s_{\text{MX}} = 2^{\lceil \log_2(\text{amax} / 6.0) \rceil} = 2^{\lceil \log_2(6.3 / 6.0) \rceil} = 2^{\lceil 0.0704 \rceil} = 2^1 = \mathbf{2.0}$$
   哪怕 `6.3 / 6.0 = 1.05` 只比 `1.0` 多出 5%，`E8M0` 也只能一脚跳到 **`2.0`**！于是全块数值除以 `2.0` 后最大只有 $6.3 / 2.0 = \mathbf{3.15}$，E2M1 宝贵的 `4.0` 和 `6.0` 两档编码完全闲置，实际只动用了不到一半的可表示区间。本机实测该块在 MXFP4 下的相对 L2 误差达到 **`0.1523`（15.23%）**。
2. **NVFP4（`block_size = 16`，两级缩放 `FP32 global + FP8 E4M3 block`）**：
   NVFP4 改用带 **3 位尾数**的 `FP8 E4M3` 作为块缩放因子，把步进从 $2\times$ 加密到约 $12.5\%$（不再发生 `1.05 -> 2.0` 的暴跳）。但 `E4M3` 的合法范围只有 $[2^{-9}, 448.0]$，于是前面再加一层张量级 **FP32 全局缩放**把全局最大值对齐到 `448 × 6 = 2688`：
   $$s_{\text{global}} = \frac{\text{amax}_{\text{global}}}{448.0 \times 6.0}, \qquad s_{\text{block}, j} = \text{fp8\_e4m3}\!\left(\frac{\text{amax}_{\text{block}, j}}{6.0 \cdot s_{\text{global}}}\right)$$
   对同一组 32 元素（拆成两段 16 元素块）：第一块局部最大为 `6.3`，`s_global * s_block[0]` 贴合到 **`1.0500`**；第二块局部最大只有 `2.0`，独立缩放到 **`0.3375`**！两重红利叠加，同一组数的相对 L2 误差从 `15.23%` 腰斩到 **`7.19%`（`0.0719`）**。

把两种微缩放格式的精确规格并排对照：

| 维度 | OCP MXFP4 | NVIDIA NVFP4 |
| --- | --- | --- |
| 元素编码与范围 | E2M1（1-2-1），`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` | E2M1（1-2-1），完全相同 |
| 微缩放块大小 | **32** 个连续元素（沿 $K$ 维） | **16** 个连续元素（1D `1×16`；权重默认 **2D `16×16`**） |
| 局部缩放数据类型 | `E8M0`（8 位纯指数，无尾数，bias=127） | `FP8 E4M3`（1-4-3，正数区间 `2^-9 .. 448`；TE 在 CUDA 13.4+ 另支持 `UE5M3`） |
| 张量级全局缩放 | 无（单级 `E8M0` 直接覆盖 $2^{\pm 127}$） | **有**（1 个 `FP32` 标量对齐 `448 × 6`；部分路径支持 rowwise） |
| 每元素有效位宽 | $4 + 8/32 = \mathbf{4.25\text{ bit}}$ | $4 + 8/16 = \mathbf{4.50\text{ bit}}$（+1 个 FP32/tensor） |
| 缩放对齐误差上限 | `E8M0` 最坏接近 **`2×`** 动态范围浪费 | `E4M3` 尾数最坏约 `6.25%` 步长偏差 |
| 8B 预训练（1T tokens）相对 BF16 loss 差（`arXiv:2509.25149` §5） | 约 **`2.5%`**（需多训 **36% tokens** 追平 NVFP4） | 约 **`1.5%`** |

> **为什么还存在 `ROUND_DOWN` 模式？** 在 Triton 的 [`_downcast_to_mxfp.py`](evidence/upstream/triton/_downcast_to_mxfp.py-excerpt.txt) 中，除了默认的 `ROUND_UP`（`2^ceil(log2(amax/6))`），还提供 `DEQUANT_SCALE_ROUNDING_MODE=1` 即 `ROUND_DOWN`（`2^floor(log2(amax/4))`）。如练习一单测验证：对全 `7.5` 的块，`ROUND_DOWN` 算出 `scale = 2^floor(log2(7.5/4)) = 1.0`，宁可把个别极值饱和到 `6.0`，也不让单个微小超界触发 `2×` 指数跳变而牺牲整块中段数值精度。

---

## 3. 用具体例子与图解走一遍：从算法稳态到 Blackwell `tcgen05` 执行流

下面的系统全景图把“格式差异 → 预训练四支柱 → `tcgen05` 硬件流水”串成一条连续链路（独立图源见 [figures/nvfp4-vs-mxfp4-and-tcgen05.mmd](figures/nvfp4-vs-mxfp4-and-tcgen05.mmd)）：

```mermaid
flowchart LR
    subgraph FMT["两种 4-bit 微缩放格式对比"]
        direction TB
        MX["MXFP4（OCP MX v1.0）：32 个 E2M1 元素 + 1 个 E8M0（2 的幂次）；有效位宽 4.25 bit/elem"]
        NV["NVFP4（NVIDIA Blackwell）：16 个 E2M1 元素 + 1 个 FP8 E4M3 + 全局 FP32 scale；有效位宽 4.50 bit/elem"]
    end

    subgraph TR["训练稳定性四支柱（NVFP4 12B/10T 配方）"]
        direction TB
        W2D["权重：16x16 2D 缩放，保证 fprop(W) 与 dgrad(W^T) 数值等价"]
        RHT["wgrad 输入与梯度：16x16 RHT，H = (1/4) S16 H16 打散离群值"]
        SR["梯度：硬件随机舍入 cvt.rs.satfinite.e2m1x4.f32 消除偏差"]
        MIX["敏感层保留 BF16（约 15%）：Embedding、Norm 与末端块"]
    end

    subgraph HW["Blackwell tcgen05 硬件执行流水（仅支持 TN 布局）"]
        direction TB
        SWZ["Scale 5D Swizzle 重排：[M//128, K_s//4, 32, 4, 4] 消除 L2 抖动"] --> TMA["TMA 异步加载至 SMEM：A / B^T (uint8 packed) + 5D Scale"]
        TMA --> TCOPY["tcgen05.copy 异步写入 TMEM（TensorMemoryScalesLayout）"]
        TCOPY --> MMA["tcgen05.mma.kind::mxf4nvf4：硬件融合反量化 + FP32 TMEM 累加"]
    end

    FMT --> SWZ
    TR --> SWZ
```

### 3.1 训练稳定性的四个关键机制（附 CPU 实测数字）

在 *Pretraining Large Language Models with NVFP4*（`arXiv:2509.25149v2`）中，作者用 12B 参数模型在 **10 万亿 token** 上把 NVFP4 训练到了与 FP8 基线几乎一致的精度（MMLU-Pro **`62.58%` vs `62.62%`**）。这靠的不是某种单一技巧，而是四个环环相扣的数值保障（全部数值由本节 [answers.py](code/answers.py) 在 CPU 实测，原始 JSON 见 [results.json](evidence/runs/cpu/results.json)）：

1. **权重 `16×16` 2D 缩放（消除前向与反向权重不一致）**：
   前向传播 `fprop` 计算 $Y = X W^T$，归约维是 $W$ 的行（`1×16` 块）；反向传播 `dgrad` 计算 $dX = dY W$，归约维变成了 $W$ 的列（`16×1` 块）。如果权重各自做 1D 块缩放，那么同一块权重矩阵在 `fprop` 和 `dgrad` 里看到的量化值并不相同！本节实测一个含局部离群块（`+4.5`）的 `64×64` 矩阵：
   - 1D 缩放下，$\|\text{deq}(W) - \text{deq}(W^T)^T\|_2 / \|W\|_2 = \mathbf{0.1330}$（前反向看到两份误差高达 13.3% 的不同权重）；
   - 改为 `16×16` 2D 块缩放（每个 `16×16` 小块共享一个缩放因子，再复制给该块内 16 行/列槽位以匹配硬件 `1×16` 归约接口），该不一致误差精确降至 **`0.0`**！
2. **仅对 `wgrad` 施加 `16×16` 随机 Hadamard 变换（RHT）**：
   `wgrad` 计算 $dW = dY^T X$，归约维变成了**样本／token 维**，极易在个别激活或梯度 token 上出现离群尖峰。RHT 用正交矩阵 $H = \frac{1}{4} S_{16} H_{16}$（$S_{16}$ 为全模型共享的固定随机 $\pm 1$ 对角符号矩阵）同时右乘两边输入，因为 $H H^T = I$ 在点积里自动抵消。本节在 CPU 上复现了 RHT 真正发力的两类物理场景：
   - **救回全局尖峰导致的 E4M3 下溢**：当单点尖峰达 `60,000` 时，`s_global` 被抬高到压迫正常行（`~N(0, 0.1)`）落入 E4M3 次正规区，正常行相对 L2 误差恶化到 **`0.1817`**；经过 `16×16` RHT 后，全局 `amax` 立刻下降 **`4×`** 至 `15,000.2`，正常行误差大幅降回 **`0.1058`**。
   - **打散块内离群值拯救被归零的正常通道**：当每 16 个元素有 1 个 `20.0` 离群点、其余为 `N(0, 0.5)` 时，块峰均比（crest factor `amax / rms`）高达 **`3.98`**，导致块内 **`90.52%`** 的正常元素被直接压成 `0.0`；RHT 把峰均比降至 **`1.33`**，正常元素归零率骤降到 **`11.74%`**！
   - **为什么论文 Appendix E.4.1 禁止把 RHT 用在 `fprop` 和 `dgrad`？** 因为对于没有极端离群的常规正态分布，RHT 会把原本集中或稀疏的值打散成 16 个中等幅值分量，反而引入额外 4-bit 舍入噪声——RHT 是对症下药的 `wgrad` 专项止血工具，不是无条件增益。
3. **梯度硬件随机舍入（Stochastic Rounding, SR）**：
   反向梯度里大量微弱信号在缩放后绝对值小于 `0.25`。确定性 RTNE 会把它们全部压成 `0.0`——本机 `2000` 次对小梯度 `0.12` 的实测中，RTNE 均值是 **`0.0`**（`100%` 偏差，权重彻底停止更新）。而 Blackwell 原生指令 `cvt.rs.satfinite.e2m1x4.f32`（TransformerEngine [ptx.cuh](evidence/upstream/TransformerEngine/ptx.cuh-fp4-sr-excerpt.txt) 给出了精确软件等价式）用 8-bit 均匀随机抖动按距离反比概率舍入到 `0.0` 或 `0.5`，实测均值精确收敛到 **`0.1205`**（真值 `0.12`）。
4. **选择性保留约 15% 高精度层**：
   Embedding、Norm、输出 Head 及模型末端数个 Transformer/Mamba 块（`arXiv:2509.25149` 中为最后 4–8 个块）对 4-bit 极其敏感，必须保留在 BF16/FP8。

### 3.2 面向推理与后训练的新武器：Four Over Six（4/6）自适应块缩放

前面我们发现 E2M1 在 `[4, 6]` 的步长高达 `2.0`。假如某个 `1×16` 块里元素恰好密集分布在近满量程区间（例如实测合成数据均匀分布在 `[3.6, 5.9]` 之间）：
- 标准 `map-to-6` 把 `amax` 映射到 `6.0`，导致大量落在 `4.5..5.5` 的数被迫以步长 `2.0` 量化，MSE 为 **`0.2577`**；
- **Four Over Six（4/6）**（Cook et al., `arXiv:2512.02010`；已合入 TransformerEngine [quantize_4over6_kernel.cuh](evidence/upstream/TransformerEngine/quantize_4over6_kernel.cuh-excerpt.txt)）对每块同时计算 `map6` 与缩放扩大 `1.5×` 的 `map4`（把最大值压到 `4.0` 处以享受 `[0, 4]` 更密的 `0.5/1.0` 网格），在寄存器里直接对比反量化误差择优，使近满量程块的 MSE 稳定下降至 **`0.2562`**（若数据更集中于 `[4.5, 5.5]` 降幅更显著）。工程上的前提是**全局 E4M3 缩放上限从 `448` 收紧到 `256`**（TE 中 `nvfp4_4over6_e4m3_use_256="all"`），为 `1.5×` 上扩预留编码空间不致饱和。

---

## 4. 从原理走到当前代码：TransformerEngine、vLLM 与 Triton `tcgen05`

### 4.1 TransformerEngine：两级缩放、2D 权重与随机舍入的精确契约

先看这组代码要回答什么问题：**两级缩放的 `s_global` 和 `s_block` 之间怎样用乘法代替除法、避免多次浮点误差，以及随机舍入在没有原生 `cvt.rs` 时如何与硬件比特级等价？**

在 TransformerEngine `origin/main`（固定 commit `d40d1c6291503f68b7e62e18273a4af6c01cccb8`）的 [core_nvfp4.cuh](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh)（本地归档：[core_nvfp4.cuh](evidence/upstream/TransformerEngine/core_nvfp4.cuh)）中，两级缩放严格遵循“先求全张量全局编码倒数，再融合进每个 `1×16` 块解码因子”的顺序：

```cpp
// 来自 TransformerEngine/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh
constexpr float fp4_max = TypeExtrema<fp4e2m1>::max;  // 6.0f
constexpr float fp4_max_inv = 1.0f / fp4_max;
// global_encode_scale = (448.0f * 6.0f) / global_amax
const float decode_scale = block_amax * (global_encode_scale * fp4_max_inv);
return static_cast<ScaleType>(fminf(decode_scale, TypeExtrema<float>::max));
```

注意这里的**编码视角 vs 解码视角**，新手极易写反：
- 张量级存的是 `global_encode_scale` $= \frac{448 \times 6}{\text{global\_amax}}$，它的乘法对象是**输入原值放大**；
- 块级 `E4M3` 里存的是**解码缩放因子（decode scale）** `s_block` $= \text{fp8\_e4m3}\!\left(\frac{\text{block\_amax}}{6} \cdot \text{global\_encode\_scale}\right)$，保证块内最大绝对值 $\text{block\_amax}$ 乘以 `global_encode_scale` 后正好对齐到 `448 × 6` 窗口内；
- GEMM 乘完之后（若张量核消费的是 `s_block`），最终输出只需乘以 `alpha = global_decode_scale_A * global_decode_scale_B`（见 [`nvfp4.cu`](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/recipe/nvfp4.cu) 中的 `compute_nvfp4_per_tensor_scale_kernel`）。

而在 [`ptx.cuh`](evidence/upstream/TransformerEngine/ptx.cuh-fp4-sr-excerpt.txt) 中，我们可以直接读出 Blackwell E2M1 随机舍入的逐位数学语义：根据输入绝对值所处区间 `[0, 2) / [2, 4) / [4, 6]` 选出对应步长 `step ∈ {0.5, 1.0, 2.0}`，加上均匀随机抖动 `u * step` 后按 `t` 所在区间的步长向下取整并饱和到 `6.0`。

### 4.2 vLLM 与 Blackwell `tcgen05`：为什么 Scale 必须做 `128×4` 5D Swizzle？

第二组代码要回答前面那个**“70 TFLOP/s 变 2000+ TFLOP/s”**的惊人问题。

在 vLLM `origin/main`（固定 commit `03344b1b7cb1a8b6071cceab2ff195a4bbb2698b`）的 [nvfp4_scaled_mm_kernels.cu](https://github.com/vllm-project/vllm/blob/03344b1b7cb1a8b6071cceab2ff195a4bbb2698b/csrc/quantization/fp4/nvfp4_scaled_mm_kernels.cu)（本地归档：[nvfp4_scaled_mm_kernels.cu-excerpt.txt](evidence/upstream/vllm/nvfp4_scaled_mm_kernels.cu-excerpt.txt)）中，SM100 CUTLASS BlockScaled TensorOp 核函数声明了硬性布局契约：

```cpp
// 来自 vllm/csrc/quantization/fp4/nvfp4_scaled_mm_kernels.cu
using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutATag = cutlass::layout::RowMajor;
static constexpr int AlignmentA = 32; // 32 个 FP4 元素 = 16 字节对齐
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutBTag = cutlass::layout::ColumnMajor; // B 必须转置：即仅支持 TN 布局！
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
```

为什么仅支持 `TN`（A 行主序 `[M, K]`、B 列主序即逻辑 `[N, K]`）且 `K` 必须 32 对齐？
1. 因为硬件 `tcgen05.mma` 把每 `16` 个（NVFP4）或 `32` 个（MXFP4）沿归约维 $K$ 连续的元素打包与同一个 Scale 绑定，且每个 `uint8` 塞入 2 个 4-bit 元素，16 字节 TMA 向量加载要求行跨度至少为 32 个 FP4 元素。
2. 在训练反向中，权重和激活都需要同时具备正向与转置视图；如 [nvfp4.rst](evidence/upstream/TransformerEngine/nvfp4.rst) 所注，不像 MXFP8 支持 TN/NT/NN，NVFP4 必须把列向量化结果显式存储为**物理转置** `[K, M]`（或 `[N, K]`），使得 `fprop`、`dgrad`、`wgrad` 全部规约成统一的 `TN` GEMM。

接着看 Scale 布局为什么不能按普通 `[M, K // VEC_SIZE]` 存放。对照 Triton `origin/main`（固定 commit `9881bfbfb1b954b67629dffa015bbd9aa9aa4aea`）官方教程 [11-tcgen05-mma-scaled.py](https://github.com/triton-lang/triton/blob/9881bfbfb1b954b67629dffa015bbd9aa9aa4aea/python/tutorials/gluon/11-tcgen05-mma-scaled.py)（本地归档：[11-tcgen05-mma-scaled.py-excerpt.txt](evidence/upstream/triton/11-tcgen05-mma-scaled.py-excerpt.txt)）中给出的 Blackwell `8192×8192×8192` 实测（作者声明为上游教程记录结果，非本机 CPU 跑出）：

| 内核演进阶段（Triton Gluon Blackwell 教程 `8192³`） | `mxfp8×mxfp8` | `mxfp4×mxfp4` | `nvfp4×nvfp4` | 瓶颈所在与关键优化 |
| --- | --- | --- | --- | --- |
| 1. `simple_mma_scaled`（行主序 Scale） | `33.41 TFLOP/s` | `67.02 TFLOP/s` | `70.84 TFLOP/s` | `BLOCK_K=256, VEC=32` 每行 Scale 仅 **8 B**，NCU 显示 L1TEX 每 32 B 扇区仅用 4 B，L2 严重 thrashing |
| 2. `mma_scaled_contig`（Tile 内连续排布） | `663.28 TFLOP/s` | `1435.05 TFLOP/s` | `1303.69 TFLOP/s` | 把 `[BLOCK_M, BLOCK_K//VEC]` 变成局部连续 1D 加载，消除跨步扇区浪费（**提速 ~20×**） |
| 3. `mma_scaled_packed_block`（`128×4` 5D Swizzle + TMA） | `900.97 TFLOP/s` | `2081.76 TFLOP/s` | `2002.05 TFLOP/s` | 用 5D TMA 描述符 `[1, REP_M, REP_K, 2, 256]` 直接加载 256 B 连续块到 SMEM |
| 4. `mma_scaled_tcgen05_copy`（SMEM $\rightarrow$ TMEM 异步拷贝） | `929.07 TFLOP/s` | `2147.76 TFLOP/s` | `2092.39 TFLOP/s` | 用 `tcgen05_copy` 直接把 SMEM Scale 异步搬进 TMEM，**绕过通用寄存器中转** |

那么这个神奇的 **`128×4` 5D Swizzle** 到底把坐标映射到了哪里？我们把 vLLM [`nvfp4_utils.cuh`](evidence/upstream/vllm/nvfp4_utils.cuh) 里的位运算与 Triton 教程里的 `reshape + permute` 放在一起对照，会发现两者是**逐字节完全等价**的：

- **Triton 5D 视图视角**：把补齐到 `(128, 4)` 倍数的 Scale 张量变形为 `[M // 128, 4 (innerM), 32 (outerM), K_s // 4, 4 (innerK)]`，再置换为 **`[M // 128, K_s // 4, 32, 4, 4]`**。
- **vLLM CUDA 量化核原地写入视角**（`cvt_quant_to_fp4_get_sf_out_offset`）：
  ```cpp
  // 每个 128×4 tile 占 32 * 4 * 4 = 512 字节 (<< 9)
  int32_t mTileIdx  = mIdx >> 7;        // mIdx / 128
  int32_t outerMIdx = mIdx & 31;        // mIdx % 32（对应 warp 内 32 条 lane）
  int32_t innerMIdx = (mIdx >> 5) & 3;  // (mIdx / 32) % 4（4 组 warp）
  int32_t kTileIdx  = kIdx >> 2;        // kIdx / 4
  int32_t innerKIdx = kIdx & 3;         // kIdx % 4（连续 4 个 K-scale）
  int64_t SFOffset = ((int64_t(mTileIdx) * numKTiles + kTileIdx) << 9)
                     | (outerMIdx << 4) | (innerMIdx << 2) | innerKIdx;
  ```
  为什么硬件偏偏喜欢 `[32, 4, 4]`？因为 Blackwell Tensor Memory（TMEM，每 SM 专用 `256 KB` 片上存储）按 128 行分成 4 个 32 行区（`innerMIdx = 0..3`），每个 lane（`outerMIdx = 0..31`）在同一周期正好取走 4 个连续 $K$-块（`innerKIdx = 0..3`）拼成的 16 字节向量，供 `tcgen05.mma` 硬件流水线无缝消费，彻底解放了通用寄存器文件（RF）。vLLM 更进一步把这套 Swizzle 写进了量化核 `cvt_fp16_to_fp4` 末尾，**在写回 HBM 的那一刻直接落成 5D Swizzled 布局**，省去一次额外重排 kernel！

---

## 5. 工程上怎样选择与验证：FP4 改变的 Roofline 边界与排障指南

### 5.1 为什么 FP4 反而推高了饱和 Tensor Core 所需的 Batch $M^*$？

在 `08.05` 我们学过，推理 Decode 时往往把希望寄托在压缩权重体积上。现在按 Blackwell B200 量级参考规格（`2250 TFLOP/s` BF16、`4500 TFLOP/s` FP8、`9000 TFLOP/s` FP4、`8000 GB/s` HBM3e；仅作理想 Roofline 理论估算口径），对 `N = K = 4096` 线性层（输出 $C$ 保持 BF16 2 byte，Scale 按 `128×4` 对齐计入字节）运行练习二账本（原始数据见 [results.json](evidence/runs/cpu/results.json)）：

| Batch $M$ | 格式 | 总 HBM 流量（含 Scale） | 算术强度 $I$（FLOP/B） | 硬件拐点 $I^*$ | 状态判定 | 算力饱和拐点 $M^*$ |
| --- | --- | --- | --- | --- | --- | --- |
| `M = 1` | BF16 | `33.57 MB`（`32.02 MiB`） | `1.00` | `281.25` | 严重带宽受限 | `326.0` |
| `M = 1` | NVFP4 | `9.48 MB`（`9.04 MiB`） | `3.54` | **`1125.00`** | 严重带宽受限 | **`488.2`** |
| `M = 128` | BF16 | `35.65 MB` | `120.47` | `281.25` | 带宽受限 | `326.0` |
| `M = 128` | FP8 | `18.35 MB` | `234.06` | `562.50` | 带宽受限 | `354.2` |
| `M = 128` | NVFP4 | `10.78 MB` | `398.40` | **`1125.00`** | **依然带宽受限！** | **`488.2`** |
| `M = 512` | BF16 | `41.94 MB` | `409.60` | `281.25` | 算力受限 | `326.0` |
| `M = 512` | NVFP4 | `14.81 MB` | **`1159.93`** | **`1125.00`** | 刚刚跨入算力受限 | **`488.2`** |

这里藏着一个全行业最容易讲错的容量规划结论：
1. **在 `M = 1..128` 的中小 batch Decode 区**：NVFP4 确实能带来最高约 `3.3×~3.5×`（相比 BF16）或 `1.7×`（相比 FP8）的理论延迟收益，但**收益 100% 来自 HBM 字节量下降，而不是 9000 TFLOP/s 算力**！并且当 $M$ 极小（如 `M=1`）时，`a_scale` 必须按 `128` 行对齐填充（`32 KiB` vs 数据本身的 `2 KiB`），Padding 开销在激活侧占主导，只有大矩阵乘才能摊薄。
2. **为什么 $M^*$ 从 `326` 涨到了 `488`？** 因为分子上的计算峰值从 `2250` 猛涨了 **`4×`** 到 `9000 TFLOP/s`（硬件脊点 $I^*$ 从 `281.25` 拉高到 `1125.00`），而分母上的总 HBM 搬运量受 **16-bit BF16 输出写回**（`M=2048` 时占掉超过一半流量：`16.78 MB / 30.93 MB`）与 **12.5% Scale 元数据**拖累，并不能等比例缩减 `4×`。因此只有大 batch Prefill、MoE 高聚合度专家层（配合 EP 分片前/后融合）或大全局微批次预训练，才能真正撞到 `tcgen05` 的 `4×` 峰值天花板。

### 5.2 常见工程选型与排障要点

| 场景 | 推荐路径 | 必须核对的前提与边界 |
| --- | --- | --- |
| 长程 LLM 预训练（SM100） | **NVFP4 + 2D 权重 + `wgrad` RHT + SR + ~15% 高精度层** | `M, K` 须满足 16/32 对齐要求；不能直接照搬到 MoE Router／Embedding／Norm；注意尾程高精度切换（Switching）策略 |
| PTQ 推理 / RL Rollout（高并发或高吞吐 Prefill） | **NVFP4（静态/动态激活 + 可选 4/6）** 或 **W4A16 Marlin**（极小 batch） | `M < 16` 极端低并发场景若权重已是 W4A16，切 NVFP4 若不能把激活压掉反而增加在线量化内核开销；若用 4/6 记得默认 `E4M3_MAX=256` 限制 |
| 开源标准互操作 / AMD CDNA4 与 Blackwell 跨平台 | **MXFP4（block=32, E8M0）** | 注意 E8M0 `ROUND_UP` 的动态范围损失；若直接用于预训练需做好收敛率低于 NVFP4 的预算预期 |
| `tcgen05` 吞吐异常（只有 5%~10% 峰值） | 检查 Scale 张量内存布局与对齐 | 1) Scale 是否未做 `128×4` 5D Swizzle；2) 未对齐填充区（`numRows % 128`）在 vLLM `cvt_fp16_to_fp4` 里是否显式清零（防读取未初始化 NaN Scale）；3) 是否漏掉 `tcgen05_copy` 经寄存器中转 |

---

## 6. 代码练习

完整起始代码、参考答案与单测位于 [code/README.md](code/README.md)。基础运行使用已有 `ai-infra` CPU PyTorch 环境，无需 GPU。

### 练习一：实现 E2M1、MXFP4 vs NVFP4、2D 权重缩放、RHT／SR 与 4/6 对照

在 [code/exercises.py](code/exercises.py) 中实现以下接口：
1. `e2m1_quantize_dequantize(x, *, stochastic_rounding=False, rand_u8=None)`：按严格 PTX `cvt.rn.satfinite.e2m1x2.f32` RTNE 规则将张量量化并两两打包进 `uint8`（低 4 位放偶元素），并在 `stochastic_rounding=True` 时实现 TransformerEngine `ptx.cuh` 等价步长抖动。
2. `quantize_mxfp4_block32(x, *, rounding_mode="round_up")`：沿最后一维按 `32` 元素分块并编码为 `E8M0`（支持 `round_up` 与 `round_down`）。
3. `quantize_nvfp4_block16(x, *, mode="standard", scale_max=None, use_2d=False, ...)`：支持全局 FP32 + 局部 E4M3 两级缩放、权重 `16×16` 2D 缩放与 `4over6_mse`／`4over6_mae` 候选择优。
4. `hadamard_16x16(seed=0)`：构造归一化 `16×16` 随机 Hadamard 矩阵。

**验收条件**：通过 [code/test_answers.py](code/test_answers.py) 中 `TestE2M1AndMicroscaling` 全部 10 项测试，复现 `amax=6.3` 时 MXFP4 `scale=2.0` 浪费、2D 权重 `0.0` 转置对称误差、RHT 对全局尖峰和块内零化率的改善、SR 对 `0.12` 梯度的无偏均值以及 4/6 的 MSE 优势。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，单测见 [code/test_answers.py](code/test_answers.py)，CPU 导出结果见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)。

**核心实现要点**：
1. **E2M1 边界与 NaN 处理**：不能只按简单四舍五入区间写 `[0, 0.25)`，必须把 ties-to-even 落到偶数尾数码点上（如 `0.25 -> 0.0`、`0.75 -> 1.0`、`1.25 -> 1.0`、`2.5 -> 2.0`、`5.0 -> 4.0`），并注意带符号 `-0.0` 与 `NaN -> +6.0`（PTX `satfinite` 行为）。
2. **随机舍入跨区边界细节**：在 `_sr_e2m1_values` 中，加完 `u * step` 后数值可能从 `[1.5, 2.0)` 跨入 `[2.0, 4.0)` 区间（例如 `1.8 + 0.8 * 0.5 = 2.2`）。必须使用**抖动后数值 `t` 所在区间的 `step_t`** 做 `floor(t / step_t) * step_t` 再饱和到 `6.0`，否则会产生非法码点 `2.5`！这正是 TransformerEngine `ptx.cuh` 第 575 行的精妙之处。
3. **4/6 全局上限约束**：`quantize_nvfp4_block16` 在 `mode != "standard"` 时默认 `scale_max = 256.0`，若沿用 `448.0`，`base_scale * 1.5` 会在高幅值块撞上 `448` 饱和截断而使 `map4` 退化。

**运行命令与实测结果**（退出码均为 `0`，见 [unittest.txt](evidence/runs/unittest.txt) 与 [cli.txt](evidence/runs/cli.txt)）：
```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/08-quantization/07-fp4-nvfp4-mxfp4-microscaling/code -p "test_*.py" -v
```

</details>

### 练习二：实现 `128×4` 5D Scale Swizzle 与 Blackwell FP4 Roofline 拐点建模

在 [code/exercises.py](code/exercises.py) 中实现以下接口：
1. `swizzle_scales_128x4(scales_2d)` 与 `unswizzle_scales_128x4(swizzled, orig_rows, orig_scale_cols)`：把 `[M, K_scale]` 补齐到 `(128, 4)` 倍数并重排为 `[M//128, K_scale//4, 32, 4, 4]`。
2. `compute_fp4_roofline_ledger(M, N, K, format_name, *, peak_tflops, hbm_bw_gb_s)`：校验 `K % 32 == 0` 对齐约束，计入打包权重/激活、Swizzle 补齐后的 Scale 字节与 BF16 输出字节，输出算术强度与饱和拐点 $M^*$。

**验收条件**：通过 [code/test_answers.py](code/test_answers.py) 中 `TestSwizzleAndRoofline` 全部 4 项测试：对任意未对齐形状（如 `135×7`）逐元素验证 5D 重排偏移与 vLLM `cvt_quant_to_fp4_get_sf_out_offset` 位公式 `0` 失配，并无损还原；正确拒绝 `K = 4080` 非 32 对齐输入，且准确算得 `M=1` 带宽受限、`M=2048` 算力受限及 NVFP4 $M^* > \text{BF16 } M^*$。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py) 中的 `swizzle_scales_128x4`、`unswizzle_scales_128x4` 与 `compute_fp4_roofline_ledger`。

**常见错误排查**：
- **维度置换顺序写错**：先拆 `M` 时必须拆成 `(rep_m, 4, 32)`（注意高位是 `4` 组 `32` 行，低位是组内 `32` 行），再把 `(1, 3)` 换到 `(3, 1)` 得到 `[rep_m, rep_k, 32, 4, 4]`；若误把 `32` 放在 `4` 前面（`reshape(rep_m, 32, 4, ...)`），每个 lane 就会拿到跨 4 行的 stride，和 vLLM 位公式完全对不上！
- **忽略 Scale Padding 与硬件峰值差异**：计算 Roofline 时不能只用理想 `4.5 bit / elem` 乘 `M*K`；小 `M` 时 `round_up(M, 128)` 填充的 `a_scale` 不可忽视，且计算 `M*` 必须使用对应精度的硬件峰值（FP4 是 BF16 的 `4×`），否则会得出“FP4 更容易算力饱和”的相反错误结论。

**硬件验证边界**：`128×4` Swizzle 字节等价性与 Roofline 模型已在 CPU 严格验证（14/14 单测及 `ruff`/`mypy --strict` 均退出码 `0`）；实际 SM100 核函数 TFLOP/s 实测数字引自 Triton 上游文档，本机为 macOS CPU 环境未直接运行 GPU kernel。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | NVFP4 和 MXFP4 都是 4-bit E2M1，为什么 NVFP4 多了 `0.25 bit/elem` 却在预训练里省下 36% 的 token？ | 关键差异在 Scale 编码与块大小：MXFP4 用 32 元素共享 `E8M0`（纯 2 的幂次，没有尾数），只要 `amax/6` 稍超 2 的幂次就必须跳档 `2×`，最高浪费近半个 E2M1 动态范围；NVFP4 用 `16` 元素块配 `FP8 E4M3`（3 位尾数把缩放步长压细到 ~12.5%），再用张量级 `FP32` 全局缩放把分布居中到 E4M3 黄金窗口，大幅降低了舍入方差。 |
| 实现分析 | 为什么 TransformerEngine 训练时权重用 `16×16` 2D 缩放、且只有 `wgrad` 才开 RHT？ | 线性层前向 `fprop` 沿行归约 $W$，反向 `dgrad` 沿列归约 $W^T$；若用 1D 缩放，$W$ 与 $W^T$ 量化结果不同会破坏前反向梯度一致性，2D `16×16` 让两个方向的缩放值完全等价。而 RHT（$H = \frac{1}{4}S_{16}H_{16}$）主要解决 `wgrad` 沿 batch/token 维归约时激活/梯度尖峰导致正常元素归零或 E4M3 下溢的问题；`fprop`/`dgrad` 上施加 RHT 反而因额外打散引入噪声而拖累收敛（`arXiv:2509.25149` Appendix E.4.1）。 |
| 方案选择 | 既然 Blackwell FP4 理论算力是 BF16 的 4 倍，小 batch Decode（如 `M=16`）把权重换成 NVFP4 就能跑出 4 倍加速吗？ | 不能。在 `M=16` 时 NVFP4 仍远远低于 `I* = 1125` 的硬件脊点（实测账本 AI 仅 `55.73`），性能完全卡在 HBM 带宽上；由于 Scale 元数据与 BF16 输出写回，总流量大约降 `3.5×`（相比 FP8 降 `1.76×`），所以极限加速不会达到 `4×`。只有当 batch 超过拐点 $M^* \approx 488$（如大并发 Prefill 或预训练），算子才真正进入 `tcgen05` 算力区。 |
| 排障验证 | 上线 Blackwell `tcgen05` FP4 GEMM 后发现数值偶发 NaN 或吞吐只有几十 TFLOP/s，怎么排查？ | 两路分诊：1) 若吞吐跌至 ~70 TFLOP/s 且 NCU 显示 L1TEX 扇区利用率极低（如 4/32 B），十有八九是 Scale 未做 `128×4` 5D Swizzle 导致跨步加载打崩 L2，或未用 `tcgen05_copy` 经寄存器中转；2) 若出现偶发 NaN，检查 `M/N/K` 填充对齐区（如 `numRows` 补齐到 128 的行），确认量化核在越界填充位把 `SFout` 显式清零（参见 vLLM `cvt_fp16_to_fp4` 注释），否则 `tcgen05` 会读入脏显存里的 `0x7F`/`0xFF` NaN Scale 污染整块输出。 |

---

## 8. 适用范围与延伸

- **简化与硬件验证边界**：本节练习在 CPU 上精确复现了 E2M1 比特表、PTX RTNE／SR 数学等价式、`E8M0`／`E4M3` 缩放、2D 权重缩放、RHT、4/6 择优、vLLM/Triton `128×4` Swizzle 字节等价性及 Roofline 账本；受限于本地无 Blackwell SM100 GPU，`tcgen05` 实测 TFLOP/s 数值严格引用 Triton 官方 Gluon 教程记录，未在本机 GPU 上重测。
- **常见误区**：1) 误以为 4-bit 一定比 FP8 更早进入算力受限区（实际上峰值算力翻倍会抬高拐点 $M^*$）；2) 误以为 RHT 在所有线性层都有益（在正常层会略增量化噪声）。
- **延伸阅读**：[08.05 量化 GEMM 算子与打包布局](../05-quantized-gemm-kernels-and-layout/README.md)、[11.03 软件流水线、TMA 与 Warp 分工](../../11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
