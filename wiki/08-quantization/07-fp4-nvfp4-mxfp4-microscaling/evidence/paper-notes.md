# 论文与规范阅读笔记（Section 08.07）

## 1. *Pretraining Large Language Models with NVFP4*（NVIDIA, arXiv:2509.25149v2）

- **来源**：https://arxiv.org/abs/2509.25149（v1 发布于 2025-09-29，v2 修订于 2026-03-04，CC BY 4.0，本地未镜像完整 PDF，保留关键章节核对笔记）。
- **核对章节**：Abstract、§4.2（Random Hadamard Transforms）、§5（NVFP4 and MXFP4）、Appendix C（Hadamard Transform Mechanics）、Appendix E.4（E.4.1/E.4.2/E.4.3）。
- **核心设计**：
  1. **两级微缩放格式（NVFP4）**：每个 `1×16` 连续块（沿 GEMM 归约维 $K$）共享 1 个 `FP8 E4M3` 局部解码缩放因子，整个张量再共享 1 个 `FP32` 全局缩放因子 $s_{\text{global}} = \text{amax}_{\text{global}} / (448 \times 6)$。
  2. **2D 权重缩放（`16×16`）**：为保证前向 `fprop`（按行归约）与反向 `dgrad`（按列归约，即 $W^T$）看到的量化权重数值完全一致，权重矩阵改用 `16×16` 二维块缩放；激活与梯度保持 `1×16` 1D 缩放。
  3. **随机 Hadamard 变换（RHT，$d=16$）**：$H = \frac{1}{\sqrt{16}} S_{16} H_{16}$，仅施加在进入 **wgrad GEMM**（$dW = dY^T X$）的列向输入与梯度上，全局线性层可共用同一固定随机符号向量 $S_{16}$。Appendix E.4.1 明确给出消融结论：将 RHT 用在 `fprop` 或 `dgrad` 反而会使验证 loss 恶化，因为额外旋转带来的量化噪声超过了离群平滑收益。Appendix E.4.2 验证 $d=16$ 优于 $d=4$，与 $d=128$ 接近。
  4. **随机舍入（Stochastic Rounding, SR）**：仅对梯度启用硬件加速随机舍入，消除确定性最近偶数舍入（RTNE）对小梯度的系统性归零偏差。
  5. **选择性高精度层**：约 15% 的敏感层（Embedding、Norm、末层或最后若干 Transformer/Mamba 块）保留 BF16。
- **核心实验数据（论文 §5 & Abstract）**：
  - **12B hybrid Mamba-Transformer（10T tokens）**：NVFP4 训练曲线与 FP8 基线贴合，MMLU-Pro 达 `62.58%`（FP8 基线 `62.62%`）。
  - **8B hybrid Mamba-Transformer（1T tokens 对比）**：相对 BF16 基线，NVFP4 训练 loss 相对误差约 `1.5%`，而 MXFP4（配合 $d=32$ RHT）约 `2.5%`；MXFP4 需要多训练 **36% 的 token**（`1.36T` vs `1.0T`）才能追平 NVFP4 的最终验证 loss。

## 2. *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling*（Cook et al., arXiv:2512.02010）

- **来源**：https://arxiv.org/abs/2512.02010（2025-12-01 提交，2026-05-09 在线修订），MIT Han Lab & NVIDIA。
- **核心洞察**：E2M1 属于非均匀浮点网格，`[0, 2]` 步长为 `0.5`，`[2, 4]` 步长为 `1.0`，而 `[4, 6]` 步长骤增至 **`2.0`**（区间 `[4, 6]` 内只有 `4.0` 和 `6.0` 两个码点，最大舍入误差高达 `1.0`）。当某 `1×16` 块内大量元素落在近满量程区域（对应缩放后的 `[3.5, 5.9]`）时，常规 `map-to-6`（$s_{\text{block}} = \text{amax}/6$）反而吃亏。
- **算法与工程实现**：在量化核内部对每个 `1×16` 块并行评估两个候选——正常缩放（`map6`）与放大 $1.5\times$ 缩放（`map4`，把 `amax` 映射到 `4.0` 从而把块内其余元素压入步长更密的 `[0, 4]` 区间），在寄存器中比较反量化 MSE 或 MAE 并择优（平局选 `map6`）。在 TransformerEngine `quantize_4over6_kernel.cuh` 中，为给 `1.5×` 放大留出空间，全局 E4M3 缩放上限默认从 `448` 收紧到 `256`（`nvfp4_4over6_e4m3_use_256`）。

## 3. OCP Microscaling Formats (MX) Specification v1.0 关键规格

- **MXFP4**：元素类型 `FP4 E2M1`（1 符号、2 指数、1 尾数，bias=1，有限值 `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`，无 Inf/NaN）；块大小固定为 `k = 32`；共享缩放因子为 `E8M0`（8 位无符号纯指数，bias=127，表示 $2^{e-127}$，$e \in [0, 254]$，`0xFF` 为 NaN）。每元素有效位宽为 $4 + 8/32 = 4.25\text{ bit}$。
- **E8M0 的工程局限**：无尾数位意味着缩放因子只能按 $2\times$ 跳变。当块最大值为 `6.3` 时，为避免截断而向上取整 $2^{\lceil\log_2(6.3/6.0)\rceil} = 2.0$，导致最大量化码点落到 `6.3 / 2.0 = 3.15`，白白浪费掉一半的可表示动态范围（`4.0` 和 `6.0` 两个刻度闲置）。
