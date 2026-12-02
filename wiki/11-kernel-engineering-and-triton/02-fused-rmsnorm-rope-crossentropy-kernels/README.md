---
title: "非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）怎样用 Triton 融合消除中间 HBM 读写与巨型 Logits 显存墙？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "11-kernel-engineering-and-triton"
section: "02"
article_id: "11.02"
topics:
  - triton
  - kernel-fusion
  - rmsnorm
  - rope
  - fused-linear-cross-entropy
  - online-softmax
  - hbm-bandwidth
prerequisites:
  - "11.01 Triton Block 编程模型、指针算术与编译流水线"
source_checked_at: "2026-12-02T17:24:00+08:00"
---

# 非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）怎样用 Triton 融合消除中间 HBM 读写与巨型 Logits 显存墙？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 11 章：自定义 Kernel、Triton 与底层性能调优](../README.md) / 第 11.02 节
> 上一节：[11.01 Triton Block 编程模型、指针算术与编译流水线](../01-triton-block-programming-and-memory-pointers/README.md)
> 下一节：[11.03 软件流水线、多级双缓冲、TMA 与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md)

> **核心结论**：在 Qwen2.5／Qwen3 级别的大模型训练与推理中，RMSNorm 与 RoPE 的算术强度均低于 `0.8 FLOPs/Byte`，完全受限于 HBM 带宽；而词表扩展到 `V = 152064` 后，非融合 Linear + Cross-Entropy 仅单微批（`B*S = 16384`）就会物化 `9.97 GB`（`9.28 GiB`）FP32 logits，叠加反向 `d_logits` 后峰值冲到 `19.93 GB`（`18.56 GiB`）直接撞上显存墙。通过 **Triton 单遍行驻留融合（Residual + RMSNorm）**、**原地 Q+K 联合旋转（RoPE）** 以及 **Token／词表分块在线 LogSumExp 融合（Fused Linear CrossEntropy）**，可以把前两者的 HBM 读写流量压低 `1.5×–4.5×`（相对带 FP32 中间落盘的 Eager PyTorch 可达 `3.75×` 以上），并把 LM-Head 峰值 logits 缓冲压低 `32×–1188×`（纯 SRAM 标量态可达 `> 100000×`），同时保持前反向数值与标准 Autograd 精确一致。

---

## 1. 从一个真实场景开始

设想你正在一张 80 GB 显存的 H100 SXM5 上训练或微调一个 Qwen 架构的 7B／8B／32B 模型（隐藏维度 `D = 4096`，注意力头 `H_q = 32`、GQA KV 头 `H_kv = 8`、`head_dim = 128`，词表大小 `V = 152064`，激活与权重为 BF16 即 2 Bytes，归约与 logits 计算为 FP32 即 4 Bytes），单卡单微批 token 数为 `N = B * S = 16384`。

你打开 Nsight Systems 或 PyTorch Profiler，会发现两类反直觉的现象：

1. **短小算子吃掉不成比例的端到端时间**：除了大型 GEMM 和 FlashAttention，Transformer 每一层都会高频执行 **Residual Add + RMSNorm**（每层 2 次）和 **Q／K RoPE**（每层 1 次）。如果直接写 PyTorch Eager 代码，一个看似只有几行公式的 RMSNorm 会拆成 3–5 个 GPU kernel，把 `134.22 MB`（`128 MiB`）的隐藏状态反复在 HBM 与芯片之间来回搬运，甚至在 `.float()` 升精度时额外写出一份 `268.44 MB`（`256 MiB`）的 FP32 张量；RoPE 更是会因为 `rotate_half`、`q * cos`、`rot_q * sin` 和相加而在 HBM 中物化 4 份中间张量（合计 `671.09 MB`，即 `640 MiB`）。这些算子的计算量微乎其微，GPU Tensor Core 几乎闲置，时间几乎 100% 耗在 **HBM 访存带宽** 和 kernel 启动开销上。
2. **最后一层 LM-Head + Cross-Entropy 直接把显存打爆**：最后一层隐藏状态 `H` 的大小只有 `16384 × 4096 × 2 B = 134.22 MB`（`128 MiB`），LM-Head 权重 `W` 的大小是 `152064 × 4096 × 2 B = 1.246 GB`（`1.160 GiB`）。可一旦你执行 `logits = (H @ W.T).float()`，立刻会在 HBM 中凭空长出一个 `[16384, 152064]` 的 FP32 巨型矩阵：
   $$16384 \times 152064 \times 4\text{ B} = 9{,}965{,}666{,}304\text{ B} \approx 9.9657\text{ GB} \approx 9.2812\text{ GiB}$$
   反向传播计算 `F.cross_entropy` 梯度时，前向保存的 `logits` 与反向新生成的 FP32 `d_logits` 同时存活，峰值瞬间翻倍到 **`19.9313 GB`（`18.5625 GiB`）**——仅仅为了最后一行 loss，就吃掉了整张 80 GB 卡四分之一的显存！如果微批放大到 `32768` token，仅 logits 与 `d_logits` 就要吃掉 `39.86 GB`（`37.13 GiB`），直接 OOM。

因此，本节围绕唯一主问题展开：**RMSNorm、RoPE 与 Fused Linear CrossEntropy 这三类最关键的非 GEMM／混合访存密集算子，分别因为什么产生冗余 HBM 读写与峰值显存？Triton 融合怎样从算法与片上存储（SRAM／寄存器）两个层面消除中间张量落盘？以及在真实生产框架（Triton 官方实现、vLLM、veRL）中，为什么存在不同的反向与分块取舍？**

---

## 2. 先补齐必要基础

承接 [11.01 节](../01-triton-block-programming-and-memory-pointers/README.md) 的 Triton Block 编程模型（`tl.program_id`、`tl.arange`、mask 边界保护与片上寄存器／SRAM 驻留），本节先用最通俗的“账本视角”定义三个反复出现的底层度量指标。

### 2.1 算术强度（Arithmetic Intensity）与 Roofline 拐点

把 GPU 想象成一家“厨房”：
- **HBM（高带宽显存）**是仓库，容量大（80 GB）但搬运速度有限（H100 SXM5 理论峰值 `3350 GB/s`，注：本文后续涉及的 H100 规格均作为**理论分析参考参数**，非本机实测）。
- **SRAM／寄存器（On-Chip Memory）**是厨师手边的案板，容量极小（每个 SM 仅数百 KB），但读写几乎零等待（数十 TB/s 级）。
- **算术强度（AI，单位 `FLOPs/Byte`）**衡量“每从 HBM 仓库搬运 1 字节数据，厨师在案板上做多少次浮点运算”：
  $$\mathrm{AI} = \frac{\text{总浮点运算数（FLOPs）}}{\text{总 HBM 读写字节数（Bytes）}}$$
- **硬件拐点（Ridge Point）**是硬件峰值算力与 HBM 峰值带宽的比值。以 H100 SXM5 为参考：
  - 面向非 GEMM 向量算子的 FP32 CUDA Core 峰值约 `67 TFLOPS`，对应拐点为 $67000 / 3350 = \mathbf{20.0\text{ FLOPs/Byte}}$；
  - 面向 GEMM 的 BF16 Tensor Core 峰值约 `989 TFLOPS`，对应拐点高达 $989000 / 3350 \approx \mathbf{295.2\text{ FLOPs/Byte}}$。

只要某个算子的 $\mathrm{AI}$ 远小于 `20 FLOPs/Byte`，它就处于 **Memory-Bandwidth-Bound（访存带宽受限）**区间：此时**减少 1 字节 HBM 读写，就能几乎按同比例缩短理想执行时间**；相反，减少一点点标量计算几乎毫无体感。

### 2.2 核函数融合（Kernel Fusion）到底省了什么？

在非融合执行中，PyTorch 每调用一个算子（如 `add`、`pow`、`mean`、`rsqrt`、`mul`），都会启动一个独立的 GPU kernel：它必须把输入从 HBM 读到芯片，算完立刻把中间结果写回 HBM，下一个 kernel 再把刚才写进去的中间结果原封不动从 HBM 读回来。

**融合的核心思想只有一个**：只要整行数据（如 `D = 4096` 个 BF16 元素 = `8 KiB`）或者一个分块瓦片（Tile，如 `128 × 256`）能放进单个 CTA 的寄存器／SRAM，就把连续多个算子塞进同一个 Triton kernel——**只从 HBM 读一次原始输入，在片上把所有中间步骤算完，只向 HBM 写一次最终输出**。

### 2.3 三个核心算子的数学定义

在进入数字推演前，先把三个算子的前反向公式写清（符号说明：$x, r \in \mathbb{R}^{D}$ 为单 token 隐藏状态与残差，$w \in \mathbb{R}^{D}$ 为缩放权重，$\epsilon > 0$ 为防除零稳定项，$H \in \mathbb{R}^{N \times D}$ 为最后一层隐状态，$W \in \mathbb{R}^{V \times D}$ 为词表投影权重，$y_i \in \{0, \dots, V-1\}$ 为目标 token ID）：

1. **Residual + RMSNorm**（Zhang & Sennrich, 2019, `arXiv:1910.07467` Eq. 4）：
   $$s = x + r, \qquad \mathrm{rstd} = \frac{1}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} s_j^2 + \epsilon}}, \qquad \hat{s} = s \cdot \mathrm{rstd}, \qquad y = \hat{s} \odot w$$
   给定上游梯度 $g_y = \frac{\partial \mathcal{L}}{\partial y}$ 与残差输出旁路梯度 $g_{s,\text{out}} = \frac{\partial \mathcal{L}}{\partial s_{\text{out}}}$（对应代码参数 `d_residual_out`），令 $m = g_y \odot w$，反向 VJP 为：
   $$c_1 = \frac{1}{D}\sum_{j=1}^{D} (\hat{s}_j \cdot m_j), \qquad g_s = \mathrm{rstd} \cdot (m - \hat{s} \cdot c_1) + g_{s,\text{out}}, \qquad g_x = g_r = g_s, \qquad g_w = \sum_{t=1}^{N} g_{y,t} \odot \hat{s}_t$$
   注意：相比 LayerNorm，RMSNorm 去掉了均值项 $\mu$ 与偏置 $b$，前向只需为每个 token 额外保存 **1 个 FP32 标量 `rstd`** 供反向复用（无需保存 `mean`）。

2. **RoPE（旋转位置编码）**（Su et al., 2021, `arXiv:2104.09864` Eq. 15 / 34）：
   对位置 $m$、旋转维度 $d_{\text{rot}}$（偶数），频率 $\theta_k = \text{base}^{-2k/d_{\text{rot}}}$（$k = 0, \dots, d_{\text{rot}}/2 - 1$），旋转角 $\phi_{m,k} = m\theta_k$，对每对分量 $(u_k, v_k)$ 施加 $2\times 2$ 正交旋转：
   $$\begin{bmatrix} u'_k \\ v'_k \end{bmatrix} = \begin{bmatrix} \cos\phi_{m,k} & -\sin\phi_{m,k} \\ \sin\phi_{m,k} & \cos\phi_{m,k} \end{bmatrix} \begin{bmatrix} u_k \\ v_k \end{bmatrix}$$
   由于旋转矩阵正交（$R(\phi)^\top = R(-\phi)$），反向传播只需把 $\sin\phi$ 取反即可原地把 $(g_{u'_k}, g_{v'_k})$ 转回 $(g_{u_k}, g_{v_k})$，**不需要为反向保存任何中间激活**！

3. **Fused Linear Cross-Entropy 与在线 LogSumExp**（Milakov & Gimelshein, 2018, `arXiv:1805.02867` Algorithm 3；Wijmans et al., 2024, `arXiv:2411.09009`）：
   设带温度缩放 $T > 0$ 的 logits 为 $z_{i,j} = \frac{1}{T} (h_i \cdot w_j)$，单 token 交叉熵损失为：
   $$\mathcal{L}_i = \mathrm{LSE}(z_i) - z_{i, y_i}, \qquad \mathrm{LSE}(z_i) = \ln\sum_{j=0}^{V-1} e^{z_{i,j}}$$
   若把词表切成若干互不相交的块 $B_1, B_2, \dots, B_K$，每块只维护当前滚动最大值 $m$ 与重缩放指数和 $l$：
   $$m_{\text{new}} = \max(m_{\text{old}}, m_b), \qquad l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in B_b} e^{z_{i,j} - m_{\text{new}}}$$
   扫完所有词表块后即得精确 $\mathrm{LSE}(z_i) = m_{\text{final}} + \ln(l_{\text{final}})$。反向传播时，对任意词表块 $B_b$ 按需重算 $z_{i,j}$，直接还原概率 $p_{i,j} = \exp(z_{i,j} - \mathrm{LSE}_i)$ 并得到块内梯度 $g_{z,i,j} = \frac{\alpha_i}{T}(p_{i,j} - \mathbb{I}[j = y_i])$（$\alpha_i$ 为规约缩放系数，对 `ignore_index` 位置置 `0`），立即累加到 $dH$ 与 $dW$，**全程不产生完整的 `[N, V]` 矩阵**。

---

## 3. 用具体例子走一遍

我们先用 **4 维极小向量**把三个算子的手算步骤走透，再放大到 **Qwen 规模配置（`N = 16384, D = 4096, V = 152064`）**做精确字节账本核算。以下所有数值均已由本节 Python 代码复算校验（见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）。

### 3.1 小例子一：4 维 Residual + RMSNorm 前反向手算

取单 token 向量 $x = [1, -1, 2, -2]$、残差 $r = [1, 1, 0, 2]$、权重 $w = [1, 2, 0.5, 1]$、$\epsilon = 10^{-6}$：

1. **融合前向（全部留在寄存器 FP32 中）**：
   - 残差相加：$s = x + r = [2, 0, 2, 0]$（写回 `residual_out`）。
   - 平方均值：$\frac{1}{4}(2^2 + 0^2 + 2^2 + 0^2) = 2.0$。
   - 倒数均方根：$\mathrm{rstd} = (2.0 + 10^{-6})^{-1/2} \approx 0.707107$（仅写回 1 个 FP32 标量）。
   - 归一化并缩放：$\hat{s} = s \cdot \mathrm{rstd} \approx [1.414213, 0, 1.414213, 0]$，输出 $y = \hat{s} \odot w \approx [1.414213, 0, 0.707107, 0]$。
2. **融合反向（复用 `residual_out` 与 `rstd`，取上游梯度 $g_y = [1, 1, 0, 0]$，$g_{s,\text{out}} = 0$）**：
   - $m = g_y \odot w = [1.0, 2.0, 0.0, 0.0]$。
   - 耦合标量：$c_1 = \frac{1}{4}(1.414213 \times 1.0 + 0 \times 2.0 + 1.414213 \times 0 + 0) \approx 0.353553$。
   - 输入梯度：$g_x = g_r = (m - \hat{s} \cdot c_1)\cdot \mathrm{rstd} = ([1.0 - 0.5, 2.0 - 0, 0 - 0.5, 0]) \times 0.707107 \approx [0.353553, 1.414213, -0.353553, 0.0]$。
     - **直觉检查**：注意第 3 维上游梯度 $g_{y,2} = 0$，但它的输入梯度却是 $-0.353553 \neq 0$！原因正是 $s_2 = 2.0$ 参与了整行共享的分母 $\mathrm{RMS}(s)$，通过 $- \hat{s}_2 c_1$ 产生反作用力。
   - 权重梯度：$g_w = g_y \odot \hat{s} \approx [1.414213, 0.0, 0.0, 0.0]$。

> **常见误区检查 #1：输入输出都是 BF16，能否直接在 BF16 里算平方和与 `rstd`？**
> 不能。BF16 只有 7 位尾数（精度约 $2^{-7} \approx 0.0078$）。当 $D = 4096$ 时，把 4096 个平方值顺序累加到 BF16 累加器里，一旦累计和超过 $256$，较小通道的平方值会因为尾数对齐直接被吞掉（swamping），导致 `rstd` 出现显著系统偏差。因此 vLLM（`vllm/ir/ops/layernorm.py`）和 Triton 官方实现都强制把输入先 `.to(tl.float32)` 升到寄存器 FP32 中累加，只在最后写回 HBM 时转回 BF16。

### 3.2 小例子二：4 维向量 RoPE（NeoX Split-Half vs GPT-J Interleaved）

取单头 4 维向量 $x = [1, 2, 3, 4]$，位置 $m = 1$，`base = 10000`：
- 两个旋转频率：$\theta_0 = 10000^{0} = 1.0\text{ rad}$，$\theta_1 = 10000^{-2/4} = 0.01\text{ rad}$。
- 三角函数值：$\cos\theta_0 \approx 0.540302, \sin\theta_0 \approx 0.841471$；$\cos\theta_1 \approx 0.999950, \sin\theta_1 \approx 0.010000$。

两种主流布局配对不同，但都严格保持向量欧氏范数不变（$\|x\|_2^2 = 1^2 + 2^2 + 3^2 + 4^2 = 30.0$）：

| 布局 | 配对方式 | 旋转公式 | 旋转后结果 | 旋转后 $\|x'\|_2^2$ |
| --- | --- | --- | --- | --- |
| **NeoX（Split-Half）**（Llama／Qwen 默认） | 前半配后半：$(x_0, x_2)=(1,3)$ 配 $\theta_0$；$(x_1, x_3)=(2,4)$ 配 $\theta_1$ | $o_0 = x_0 c_0 - x_2 s_0, o_2 = x_2 c_0 + x_0 s_0$<br>$o_1 = x_1 c_1 - x_3 s_1, o_3 = x_3 c_1 + x_1 s_1$ | `[-1.984111, 1.959901, 2.462378, 4.019800]` | `30.000000` |
| **GPT-J（Interleaved）**（RoFormer 原论文） | 相邻奇偶配对：$(x_0, x_1)=(1,2)$ 配 $\theta_0$；$(x_2, x_3)=(3,4)$ 配 $\theta_1$ | $o_0 = x_0 c_0 - x_1 s_0, o_1 = x_1 c_0 + x_0 s_0$<br>$o_2 = x_2 c_1 - x_3 s_1, o_3 = x_3 c_1 + x_2 s_1$ | `[-1.142640, 1.922076, 2.959851, 4.029800]` | `30.000000` |

验证反向：把 NeoX 输出 `[-1.984111, 1.959901, 2.462378, 4.019800]` 用 $-\sin$ 再旋一次：
$$o'_0 = (-1.984111)(0.540302) - (2.462378)(-0.841471) = -1.072019 + 2.072019 = \mathbf{1.000000}$$
精准还原回原向量 `[1, 2, 3, 4]`！

> **常见误区检查 #2：NeoX 和 Interleaved 谁表达能力更强？为什么 GPU 内核更偏爱 NeoX？**
> 两者在数学上完全同构——只要把 $W_Q, W_K$ 的输出通道按偶奇重排，表达能力分毫不差。但在 GPU 内存合并访存（Coalesced Memory Access）上差异明显：NeoX 把所有 $x_1$ 连续放在前 $d_{\text{rot}}/2$ 个元素、所有 $x_2$ 连续放在后 $d_{\text{rot}}/2$ 个元素，Triton 中只需两次连续向量 `tl.load`（`ptr + offsets` 与 `ptr + half + offsets`）；而 Interleaved 布局的 `x1 = x[..., ::2]`、`x2 = x[..., 1::2]` 跨步为 2，在硬件或软件层需要做解交织／重排（deinterleave），写 Triton 核时也多一步偶数／奇数拆包。

### 3.3 小例子三：2 块在线 LogSumExp 与重算反向

设单个 token 对 4 词表输出的 logits 为 $z = [1.0, 3.0 \mid 5.0, 2.0]$，真实标签 $y = 1$（对应目标 logit $z_1 = 3.0$），但片上缓冲一次只能容纳 **2 个词表元素**（块大小 `V_BLOCK = 2`）：

1. **前向扫描第 1 块 $B_1 = [1.0, 3.0]$**（词表索引 `[0, 2)`）：
   - $m_1 = \max(1.0, 3.0) = 3.0$；
   - $l_1 = e^{1.0 - 3.0} + e^{3.0 - 3.0} = e^{-2} + 1 \approx 1.135335$；
   - 发现目标标签 $y = 1 \in [0, 2)$，顺手记录 $z_{\text{target}} = 3.0$，随后**立刻丢弃 $B_1$**。
2. **前向扫描第 2 块 $B_2 = [5.0, 2.0]$**（词表索引 `[2, 4)`）：
   - 块内最大 $5.0$，更新全局最大 $m_2 = \max(3.0, 5.0) = 5.0$；
   - 重缩放系数 $\alpha = e^{m_1 - m_2} = e^{3.0 - 5.0} = e^{-2} \approx 0.135335$；
   - 更新分母：$l_2 = l_1 \cdot \alpha + (e^{5.0 - 5.0} + e^{2.0 - 5.0}) = 1.135335 \times 0.135335 + 1 + e^{-3} \approx 0.153651 + 1.049787 = 1.203438$；
   - 丢弃 $B_2$，最终只保存标量 $\mathrm{LSE} = m_2 + \ln(l_2) = 5.0 + \ln(1.203438) \approx \mathbf{5.185183}$，损失 $\mathcal{L} = 5.185183 - 3.0 = \mathbf{2.185183}$。
3. **反向分块重算**：再次分别重算 $B_1$ 与 $B_2$，代入唯一保存的标量 $\mathrm{LSE} = 5.185183$：
   - 块 $B_1$ 概率 $[e^{1 - 5.185183}, e^{3 - 5.185183}] \approx [0.015219, 0.112457]$，在目标位 $j=1$ 减 1 得块内梯度 $[0.015219, -0.887543]$，立刻乘 $W_{0:2}$ 累加到 $dH$、乘 $H$ 累加到 $dW_{0:2}$；
   - 块 $B_2$ 概率 $[0.830953, 0.041371]$，无目标命中，梯度即概率本身，立刻累加到 $dH$ 与 $dW_{2:4}$。

整个过程与把 4 个 logits 全部拼成大矩阵再调用 `F.cross_entropy` 的数学结果**比特级等价**（FP32 下实测误差 $0.0$～$10^{-8}$），但峰值只占用一块 `V_BLOCK` 的片上内存！

### 3.4 放大到 Qwen 规模的 HBM 字节账本与总览图

现在把上面的直觉代入 **Qwen 规模配置**（`N = 16384`, `D = 4096`, `H_q = 32`, `H_kv = 8`, `head_dim = 128`, `V = 152064`, BF16 = `2 B`, FP32 = `4 B`；注：下表为**理论分析模型结果**，由 [code/answers.py](code/answers.py) 计算并归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，并非真实 GPU 实测）：

| 算子 | 非融合基准（HBM 流量 ／ 峰值中间显存） | 融合后（HBM 流量 ／ 峰值中间显存） | 流量或峰值压缩比 | 融合后算术强度（AI） | 瓶颈属性 |
| --- | --- | --- | --- | --- | --- |
| **Residual + RMSNorm（前向）** | 保守 3 算子：`805.45 MB`（`134.28 MB` 中间）<br>Eager FP32 落盘：`2013.41 MB` | `536.94 MB`（读 `x, r, w` + 写 `res, y, rstd`）<br>`0 MB` 额外中间缓冲（`rstd` 仅 `65.5 KB`） | 流量 **`1.50×`**（相对 Eager FP32 **`3.75×`**） | `0.625 FLOPs/B` | 极度访存受限（$\ll 20$） |
| **Q+K RoPE（前向，GQA 32+8）** | BF16 Eager：`1518.34 MB`（9× 读写 + 2× 表读）<br>Eager FP32 提升：`2524.97 MB`<br>峰值中间缓冲 **`671.09 MB`**（4 份） | `339.74 MB`（1 读 1 写 + 1× 共享表）<br>原地融合 **`0 MB`** 中间缓冲 | 流量 **`4.47×`**（相对 Eager FP32 **`7.43×`**），中间显存归零 | `0.741 FLOPs/B` | 极度访存受限（$\ll 20$） |
| **Linear + CrossEntropy（前+反向）** | 峰值 FP32 `logits + d_logits` = **`19.931 GB`（`18.563 GiB`）**<br>总 HBM 流量 `63.934 GB` | Liger Token 分块（1024）：`622.85 MB`<br>veRL 默认切词表（9504 BF16）：`311.43 MB`<br>在线双分块（`1024×4096`）：`16.78 MB`（纯 SRAM 标量仅 `196.6 KB`） | 峰值显存压低 **`32×` / `64×` / `1188×`**（纯 SRAM **`101376×`**） | GEMM 侧计算密集，但 logits 落盘产生 `~60 GB` 带宽债 | 显存墙 + 带宽／算力权衡 |

下面这张数据流图直观对比了非融合路径与 Triton 融合路径在 HBM 与片上 SRAM／寄存器之间的本质区别（图源：[figures/fused-non-gemm-hbm-flow.mmd](figures/fused-non-gemm-hbm-flow.mmd)）：

```mermaid
flowchart TD
    subgraph U1["非融合 PyTorch Eager 路径（大量中间张量往返 HBM）"]
        direction TB
        U_RN["Residual + RMSNorm：读 x 与 r -> 写 s（128 MiB）-> 升 FP32 与平方 -> 写 rstd -> 再读 s 与 w -> 写 y（6x~15x 张量 HBM 流量）"]
        U_ROPE["非融合 Q+K RoPE：rotate_half 写 rot_x -> 乘 cos 写 t1 -> 乘 sin 写 t2 -> 相加写 out（9x 读写 + 671 MB 中间缓冲）"]
        U_CE["非融合 Linear + CrossEntropy：GEMM 写 FP32 logits（9.97 GB）-> CE 读 logits 并写 FP32 d_logits（+9.97 GB）-> 峰值 19.93 GB 触发 OOM 墙"]
    end

    subgraph F1["Triton 融合路径（SRAM／寄存器驻留与分块在线规约）"]
        direction TB
        F_RN["单遍 Residual + RMSNorm：读 x、r、w 一次 -> 寄存器 FP32 累加 s 与 rstd -> 写 residual_out、norm_out 与 64 KiB rstd（536.94 MB，零中间缓冲）"]
        F_ROPE["原地联合 Q+K RoPE：单 Kernel 读 Q、K 与共享 cos／sin 表一次 -> 寄存器 FP32 2x2 旋转 -> 原地写回 Q、K（339.74 MB，零中间缓冲）"]
        F_CE["分块在线 Fused Linear CE：按 Token 块与词表块在 SRAM 现算 Z_tile -> Milakov-Gimelshein 在线 LSE 只存 O(N) 标量 -> 反向按块重算 Z_tile 累加 dH 与 dW"]
    end

    subgraph B1["生产工程中的 Fused Linear CE 反向分叉（Qwen 152K，N=16384）"]
        direction LR
        M_LIGER["Liger Token 分块：峰值 622.85 MB，零重算 FLOPs，但小块反复重读 1.25 GB 权重 W"]
        M_VERL["veRL 默认 _Split_Dlogits_N：切词表 9504，BF16 切片峰值 311.43 MB，复用满速 cuBLAS GEMM"]
        M_CCE["全融合 _Total_Fuse_MN ／ CCE：零 logits 落盘（16.78 MB 瓦片／196.6 KB 标量），代价是 +33.3% GEMM 重算与 FP32 原子加"]
    end

    U_RN -. "消除 s／s_fp32／sq 落盘（1.5x~3.75x 流量压缩）" .-> F_RN
    U_ROPE -. "消除 4 份中间张量（4.47x 流量压缩）" .-> F_ROPE
    U_CE -. "消除 19.93 GB Logits 墙（32x~1188x 峰值压缩）" .-> F_CE
    F_CE --> M_LIGER
    F_CE --> M_VERL
    F_CE --> M_CCE
```

---

## 4. 从原理走到当前代码

下面我们逐一追踪三大官方开源仓库在固定 commit 上的一手实现，每次看代码前先明确**它要解决前文的哪一个具体工程问题**。

### 4.1 行驻留融合与两阶段 `dw` 并行规约：Triton 官方 `02-fused-softmax.py` 与 `05-layer-norm.py`

> **核验版本**：`triton-lang/triton` 默认分支 `origin/main`（`3.9.0`），固定 commit [`34bdf98639681467f02cc723f771cc6c7c3c37eb`](https://github.com/triton-lang/triton/commit/34bdf98639681467f02cc723f771cc6c7c3c37eb)（检索时间 `2026-12-02T17:24:00+08:00`）。本地完整片段见 [evidence/upstream/triton/](evidence/upstream/triton/SOURCE_METADATA.json)。

**要解决的问题 1：怎样用 Triton 把整行读入 SRAM 一次算完，并应对任意非 2 次幂列宽？**

在 [`python/tutorials/02-fused-softmax.py#L42-L130`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/02-fused-softmax.py#L42-L130) 中，官方先在 `naive_softmax` 里直接列出 HBM 账本：非融合 PyTorch 读 $5MN + 2M$ 元素、写 $3MN + 2M$ 元素（合计 $8MN + 4M$），而融合后的 `softmax_kernel` 只读 $MN$、写 $MN$，理论带宽加速比 $\approx 4\times$。关键实现手法有两个：
- `BLOCK_SIZE = triton.next_power_of_2(n_cols)`（第 128 行）：因为 Triton 要求块长度为 2 的幂次，所以向上取整并用 `mask = col_offsets < n_cols` 保护越界位置；
- `row = tl.load(input_ptrs, mask=mask, other=-float('inf'))`（第 99 行）：越界槽位填 $-\infty$（而在 RMSNorm 平方和中则填 `other=0.0`），确保 `tl.max` / `tl.sum` 不受填充槽位污染。

**要解决的问题 2：Norm 反向传播时，几万个 CTA 同时给同一个权重向量 `dw`（形状 `[D]`）累加梯度，怎样避免全局原子加拥堵？**

在 [`python/tutorials/05-layer-norm.py#L133-L295`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/05-layer-norm.py#L133-L295) 中，Triton 展示了工业界极其经典的两阶段设计（RMSNorm 反向完全复用该架构，只需去掉 `mean` 和 `c2`/`db`）：
1. **阶段一（`_layer_norm_bwd_dx_fused`，第 133–195 行）**：按行并行启动 `M` 个 CTA，每个 CTA 算完本行 `dx` 后，顺手算出本行对权重梯度的局部贡献 `partial_dw = dy * xhat`。但它**不直接对全局唯一的 `dw` 做 `atomic_add`**，而是把 `M` 行哈希映射到 `GROUP_SIZE_M`（例如 `D <= 4096` 时 `GROUP_SIZE_M = 128`，第 269 行）个独立局部缓冲行 `_dw[GROUP_SIZE_M, N]` 上，每组用一个轻量自旋锁 `while tl.atomic_cas(Lock, 0, 1) == 1: pass`（第 177–194 行）互斥累加，将竞争度降低 `128×`，同时这 `128 × 4096 × 2 B = 1 MiB` 的局部缓冲可以热驻留在 L2 Cache 中！
2. **阶段二（`_layer_norm_bwd_dwdb`，第 198–221 行）**：再启动一个按列切块的轻量归约 kernel，沿 `GROUP_SIZE_M` 维做一次无锁列求和，写出最终 `FINAL_DW`。
3. **单行容量上限**：注意 `LayerNorm.forward` 第 245–248 行设置了 `MAX_FUSED_SIZE = 65536 // x.element_size()`，提示当单行超过 `64 KiB`（例如 BF16 下 `D > 32768`）时单 CTA 寄存器会溢出，必须退化为循环分块扫描。

### 4.2 生产级 Residual + RMSNorm 与 RoPE 融合：vLLM 实现路径

> **核验版本**：`vllm-project/vllm` 默认分支 `origin/main`，固定 commit [`16463f0f386fe6260fb6c0c037f28f687c8a122b`](https://github.com/vllm-project/vllm/commit/16463f0f386fe6260fb6c0c037f28f687c8a122b)（检索时间 `2026-12-02T17:24:00+08:00`）。本地完整片段见 [evidence/upstream/vllm/](evidence/upstream/vllm/SOURCE_METADATA.json)。

**要解决的问题 3：推理引擎里怎样把 Residual + RMSNorm 乃至后续量化一起融进单一路径，并保证数值精度边界？**

1. **融合入口与 FP32 语义规范**：在 [`vllm/model_executor/layers/layernorm.py#L79-L100`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/layernorm.py#L79-L100) 中，`RMSNorm.forward_native` 在 `residual is not None` 时直接派发到 `ir.ops.fused_add_rms_norm.maybe_inplace`。其参考数值语义定义在 [`vllm/ir/ops/layernorm.py#L43-L63`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/ir/ops/layernorm.py#L43-L63)：明确先把 `x` 与 `x_residual` 都升到 `torch.float32` 相加，再把和转回 `orig_dtype` 作为新的残差输出，同时继续用 FP32 的和算方差与 `rsqrt`。
2. **Triton 与 Helion 进一步融合**：在 [`vllm/kernels/triton/fused_pre_fc_norms.py#L9-L45`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/triton/fused_pre_fc_norms.py#L9-L45) 中，`_gemma_rms_norm` 与 `_fused_pre_fc_norms_kernel` 演示了最纯粹的单行 Triton RMSNorm（`x = x.to(tl.float32)`、`mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE`、`rrms = tl.rsqrt(mean_sq + eps)`）并把双路输入合并到一次 kernel 启动里；而在 [`vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py#L174-L240`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py#L174-L240) 中，vLLM 甚至将 **Residual Add + RMSNorm + Per-Token 动态 FP8／INT8 量化** 融成一个 kernel，连归一化后的 BF16 中间激活都不再落盘！

**要解决的问题 4：vLLM 怎样统一处理 NeoX 与 GPT-J 两种 RoPE 布局、预计算缓存与原地 Q+K 融合？**

1. **预计算 `cos_sin_cache`**：在 [`vllm/model_executor/layers/rotary_embedding/base.py#L81-L105`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/base.py#L81-L105) 中，`RotaryEmbeddingBase._compute_cos_sin_cache` 在初始化时以 FP32 预计算 `[max_pos, rotary_dim]` 的拼接表 `torch.cat((cos, sin), dim=-1)`，避免每次前向重复调用三角函数；且在 `forward_cuda`（第 253–257 行）注释指出：融合 CUDA／Triton kernel 内部都在 FP32 算旋转，因此可以直接读取 FP32 的 `cos_sin_cache` 而不必降精度拷贝。
2. **双布局统一表达与原地执行**：在 [`vllm/model_executor/layers/rotary_embedding/common.py#L133-L174`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/common.py#L133-L174) 中，`ApplyRotaryEmb.forward_static` 清晰区分了 `is_neox_style=True`（`torch.chunk(x, 2, dim=-1)`）与 `False`（`x[..., ::2]` 与 `x[..., 1::2]`）；在 `RotaryEmbedding.forward_cuda`（`base.py#L277-L290`）中则调用 `ir.ops.rotary_embedding.maybe_inplace` 单次同时原地更新 `query` 与 `key`，消除了 `forward_static` 中的多次 `chunk`/`cat`/`stack` 临时张量。

### 4.3 生产级 Fused Linear Cross-Entropy：veRL 的 Triton 核与三种反向模式

> **核验版本**：`volcengine/verl` 默认分支 `origin/main`（`0.10.0.dev`），固定 commit [`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`](https://github.com/volcengine/verl/commit/60340a1e25d2069f6ab47cbc46ea1bce79cbee66)（检索时间 `2026-12-02T17:24:00+08:00`）。本地完整片段见 [evidence/upstream/verl/](evidence/upstream/verl/SOURCE_METADATA.json)。

**要解决的问题 5：在真实后训练（RLHF／GRPO／SFT）中，不仅要算目标 token 的 Cross-Entropy（logprobs），往往还要同时算整词表熵（entropy），怎样全程不物化 `[N, V]` logits？**

追踪入口 [`verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py#L50-L185`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py#L50-L185)，`LinearCrossEntropy(torch.autograd.Function)` 前向调用 `lce_cuda.efficient_entropy_forward`，且只在 `ctx.save_for_backward` 里保存 `(hidden, weight, labels, maximum, accumulate, entropy_b)`——**完全不保存 `[N, V]` logits**！

深入 [`verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py)，可以看到三个极具含金量的工程细节：

1. **前向分块在线归约（第 186–361 行、644–650 行）**：
   - 主循环 `efficient_entropy_kernel_general_mainloop` 将词表按 `vocab_per_split = 1024` 切分为 `num_splits` 段，每段内再按 `(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=32)` 用 `tl.dot(_hidden, _weight.trans(), logits)` 在片上寄存器现算局部 logits（支持 Hopper `tl.make_tensor_descriptor` TMA 路径与普通指针路径）。
   - 紧接着（第 319–335 行）立即把超出 `vocab_bound` 的列掩码为 `-inf`，用 Milakov-Gimelshein 公式在线更新 `_max`、`_accu`、`_entropy_b`，并在命中标签所在词表块时抓取 `_logprobs`。写回 HBM 的只有极小的 `[num_tokens, num_splits]` 标量统计，再由 `efficient_entropy_triton_kernel_epilogue`（第 379–463 行）合并为 `[num_tokens]` 的全局 `maximum` 与 `accumulate`（多卡词表并行时则由 `epilogue_tp` 跨 Rank 树形归约）。
   - 顺带一提，第 183–185 行藏着一条极有价值的 Triton 编译技巧注释：*内层 stride 故意不加 `: tl.int64` 类型注解，这样 Triton 会自动特化为常量 `1` 并证明访存连续性；外层 stride 则显式标 `tl.int64`，防止大微批下 32 位指针偏移溢出*（完美呼应 [11.01 节](../01-triton-block-programming-and-memory-pointers/README.md) 的指针算术原理）。

2. **反向传播的三路架构取舍（第 145–170 行、1668–1843 行）**：
   veRL 在 `BackwardEnum` 中清晰地对比了三条路线，并把 **`_Split_Dlogits_N`** 设为默认（第 168 行）：
   - **`BackwardEnum._Total_Fuse_MN`（零落盘全融合）**：`efficient_entropy_backward_kernel_general_mainloop_MN`（第 842–1051 行）按 `(128, 128)` 块重算 `logits` 与 `d_logits`，并在同一个 kernel 内用 `tl.dot` 算完局部 `_d_weight` 与 `_d_hidden` 后，通过 `tl.atomic_add` 累加回 FP32 的 `d_weight` 和 `d_hidden`。优点是 `d_logits` 显存严格为 `0`；缺点是必须分配 FP32 梯度缓冲，且跨 CTA 的 FP32 `atomic_add` 在大词表高并发下会产生严重的 L2 原子争用。
   - **`BackwardEnum._Split_Dlogits_N`（veRL 默认：词表切块 + cuBLAS 混合）**：第 1780–1839 行将词表按 `vocab_per_split = 9504` 切块，先分配一块仅有 `[num_tokens, 9504]` 的 BF16／FP16 复用缓冲 `_d_logits`（在 `N = 16384` 时仅 `311.43 MB`，比完整 FP32 `logits + d_logits` 小 **`64×`**！），由 Triton 核 `efficient_entropy_backward_kernel_general_d_logits_split_N` 按块重算填充，随后立刻交给高度优化的 **cuBLAS Tensor Core** 执行 `torch.addmm(d_hidden, _d_logits, weight[weight_slice], out_dtype=torch.float32, out=d_hidden)`（注意第 1669–1673 行与第 1830–1838 行：专门在跨词表块累加 `d_hidden` 时用 FP32 累加器避免多次 BF16 舍入漂移！）和 `torch.matmul(_d_logits.T, hidden, out=d_weight[weight_slice])`。
   - **`BackwardEnum._Split_Dlogits_M`**：第 1840–1841 行直接 `raise NotImplementedError`——为什么 veRL 选择沿词表维 $N$（即 $V$）切块，而不是沿 token 维 $M$（即 $N_{\text{tok}}$）切块？下一节的量化分析会给出决定性的答案！

---

## 5. 工程上怎样选择与验证

### 5.1 为什么切词表维（veRL）与切 Token 维（Liger）的 HBM 流量差距悬殊？

> **常见误区检查 #3：只要把 `chunk_tokens` 切得越小，Fused Linear CE 就越省显存也越快？**
> 错了！峰值显存确实变小，但**总 HBM 读写流量反而可能暴涨**！

原因就在权重矩阵 $W \in \mathbb{R}^{V \times D}$ 与隐状态矩阵 $H \in \mathbb{R}^{N \times D}$ 的尺寸严重不对称。在 Qwen 规模配置（`N = 16384, D = 4096, V = 152064`, BF16）下：
- $H$ 仅占 **`134.2 MB`**；
- $W$ 高达 **`1245.7 MB`（`1.25 GB`）**——是 $H$ 的 **9.3 倍**，且远超 H100 的 `50 MB` L2 Cache！

把四种方案放进同一个理论字节与 FLOPs 账本对比（以下全部为 [code/answers.py](code/answers.py) 输出的**理论分析模型数据**，参考 H100 SXM5 规格 `3350 GB/s` / `989 TFLOPS`，非真实 GPU 实测）：

| 方案 | 峰值 Logits／dLogits 显存 | 相对非融合峰值压缩比 | 前+反向总 HBM 流量 | GEMM FLOPs（相对基准） | 关键工程权衡 |
| --- | --- | --- | --- | --- | --- |
| **1. 非融合 PyTorch（FP32）** | `19.931 GB`（`18.563 GiB`） | `1.0×` | `63.934 GB` | `6NDV`（`1.00×`） | 必然触发大词表 OOM 墙；logits 流式传输理想耗时约 `17.85 ms` |
| **2. Liger Token 分块（`chunk=1024`）** | `622.85 MB` | **`32.0×`** | `113.762 GB`（含 `W`/`dW` 逐块重读累加） | `6NDV`（`1.00×`） | 零额外重算 FLOPs；但 16 个 token 块反复重读 `1.25 GB` 权重 `W` 共 `32` 次并对 `dW` 做 `31` 次读改写累加（合计 `63 × 1.25 GB`），再加 FP32 logits 写读 2 遍与降精度 BF16 `d_logits` 写+2 读，总流量反超非融合！需把 `chunk` 调大到 `4096` 或仅在 $N \gg V$ 时最优 |
| **3. veRL 默认 `_Split_Dlogits_N`（`split=9504` BF16）** | `311.43 MB` | **`64.0×`** | **`33.680 GB`**（对齐 `lce_cuda.py:1790-1838`） | `8NDV`（`1.33×`） | 切大维度 `V`，每块虽读 2 次极小的 `134 MB` `H`（Triton 反向核 + cuBLAS `dW` matmul）并做 FP32 `d_hidden` `addmm` 累加，但总流量仍比非融合低 `1.90×`、比小块 Token 分块低 `3.38×`，同时避开原子加争用 |
| **4. 全融合在线双分块（CCE／veRL `_Total_Fuse_MN`）** | `16.78 MB` 瓦片（纯 SRAM 标量 `196.6 KB`） | **`1188×`**（纯 SRAM **`101376×`**） | **`5.520 GB`**（理想零争用下界） | `8NDV`（`1.33×`） | 极致 HBM 流量压缩（`11.6×`，未计入瓦片级 FP32 `atomic_add` 读改写放大），但多出 `2NDV` 重算（H100 峰值算力下约 `20.64 ms`，刚好与省掉的 `17.85 ms` 带宽时间量级相当）且要小心原子加吞吐退化 |

**一眼看懂的选型法则**：
- 当 **$V \gg N$**（如 Qwen 152K、Llama-3 128K 且单微批 $N \le 16384$）：优先沿词表维分块（veRL `_Split_Dlogits_N`）或全融合在线分块（Cut Cross-Entropy），避免把 `> 1 GB` 的 $W$ 反复拖进 HBM。
- 当 **$N \gg V$**（如超长序列 packed batch $N = 65536$ 且旧模型小词表 $V = 32000$）：此时 $H$ 比 $W$ 更大，Liger 式的 Token 分块（搭配适中 `chunk_size` 如 `4096`）既能免去 `+33.3%` 的重算 FLOPs，又能把 $W$ 摊薄到少量重读。
- **开启词表并行（TP / VocabParallelCrossEntropy）时**：单卡本地词表缩小为 $V / \mathrm{TP}$，但 veRL 的 `epilogue_tp` 仍可通过在各卡本地先做在线 `(max, accu)` 归约、再跨卡做极小 `[N]` 标量 `all_reduce`，把 `TP` 与 Fused Linear CE 叠加使用。

### 5.2 不同模型词表与 Token 规模下的 Logits 显存墙扫描（理论模型）

以下数据来自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 中的 `vocab_sweep`（`D = 4096`, `chunk_tokens = 1024`, `vocab_block_size = 4096`，`verl_bwd_vocab_per_split = 9504`）：

| 模型词表家族 | 微批 Token 数 `N` | 非融合前向 FP32 Logits | 非融合前+反向峰值 | Liger Token 分块峰值 | veRL `_Split_Dlogits_N` 峰值 | 在线双分块瓦片峰值（压缩比） |
| --- | --- | --- | --- | --- | --- | --- |
| Llama-2（`32000`） | `4096` | `0.52 GB`（`0.49 GiB`） | `1.05 GB`（`0.98 GiB`） | `131.07 MB` | `77.86 MB` | `16.78 MB`（`62.5×`） |
| Llama-2（`32000`） | `16384` | `2.10 GB`（`1.95 GiB`） | `4.19 GB`（`3.91 GiB`） | `131.07 MB` | `311.43 MB` | `16.78 MB`（`250.0×`） |
| Llama-3（`128256`） | `16384` | `8.41 GB`（`7.83 GiB`） | `16.81 GB`（`15.66 GiB`） | `525.34 MB` | `311.43 MB` | `16.78 MB`（`1002.0×`） |
| **Qwen2.5／3（`152064`）** | **`16384`** | **`9.97 GB`（`9.28 GiB`）** | **`19.93 GB`（`18.56 GiB`）** | **`622.85 MB`** | **`311.43 MB`** | **`16.78 MB`（`1188.0×`）** |
| Qwen2.5／3（`152064`） | `32768` | `19.93 GB`（`18.56 GiB`） | `39.86 GB`（`37.13 GiB`） | `622.85 MB` | `622.85 MB` | `16.78 MB`（`2376.0×`） |

### 5.3 何时融合收益消失或容易踩坑？

1. **超大隐藏维度溢出片上寄存器（Register Spilling）**：如 Triton `05-layer-norm.py` 指出的 `64 KiB` 单行门槛，当特征维度宽到单 CTA 装不下整行时，编译器会把寄存器溢出到本地内存（Local Memory，实际落在 HBM），性能断崖式下跌，必须改用多遍循环分块或增大 `num_warps` 降低每线程寄存器压力。
2. **输入非连续（Non-Contiguous）或错误 stride 类型标注**：RoPE 在 QKV 打包张量切片上常出现非连续 stride；若在 Triton 中未正确传入步长或把内层 stride 错标为 `tl.int64` 阻止常量 `1` 特化，会丧失向量化合并访存。
3. **BF16 残差保存导致的微小梯度差异**：融合 Residual + RMSNorm 前向在寄存器中用精确 FP32 和 `s_fp32` 计算 `rstd` 和 `norm_out`，而为节省显存只把 BF16 的 `residual_out` 存给反向。这使得反向用 BF16 `residual_out` 还原 `x_hat` 时与纯 FP32 Autograd 存在约 $10^{-2}$ 级别的 BF16 舍入差（见练习一 CPU 实测误差）。
4. **全 `ignore_index` 微批（Padding／RL 掩码陷阱）**：在 SFT 仅对回答部分算 loss 或 RL 过滤样本时，某张卡的某个微批可能所有 token 都是 `ignore_index = -100`。PyTorch `F.cross_entropy(..., reduction="mean")` 会算出 `0 / 0 = NaN`，随后污染全局梯度归约；工程级融合核必须在有效 token 数为 `0` 时显式返回 `0.0` loss 与全零梯度。

### 5.4 怎样在真实 GPU 上验证（测量口径规范）

本仓库自动化环境运行在无 GPU 的 Apple Silicon CPU 上，因此上述字节账本与 Roofline 时间属于**理论估算**，练习一属于 **CPU PyTorch 数值与 Autograd 实测**。若在 NVIDIA GPU（如 H100／A100）上做微基准实测，必须按以下口径记录：
- 固定输入 `(N, D, V)`、`dtype`、内存布局（contiguous vs QKV-sliced）、PyTorch／Triton／CUDA 版本；
- 先做至少 25 次 warmup 消除 JIT 编译与时钟爬坡，使用 `torch.cuda.Event` 或 `triton.testing.do_bench` 配合 `torch.cuda.synchronize()` 取中位数与 P20／P80；
- 同步核算**有效带宽（Achieved GB/s = 理论最小读写字节 / 实测耗时）**与峰值显存（`torch.cuda.max_memory_allocated()`，测试前先 `reset_peak_memory_stats()`），严禁把有效带宽与端到端吞吐或理论估算混为一谈。

---

## 6. 代码练习

本节提供两道可在普通 CPU 环境完整运行的 PyTorch 练习。起步骨架位于 [code/exercises.py](code/exercises.py)，完整参考实现位于 [code/answers.py](code/answers.py)，单元测试位于 [code/test_answers.py](code/test_answers.py)，原子结果导出脚本位于 [code/run_answers.py](code/run_answers.py)。

### 练习一：实现三个融合算子的分块前反向，并通过 Autograd 数值验收

**目标**：在不物化完整 `[N, V]` logits 或 `[N, V]` `d_logits` 的前提下，在 [code/exercises.py](code/exercises.py) 中实现：
1. `fused_residual_rmsnorm_forward` 与 `fused_residual_rmsnorm_backward`：内部高精度累加（BF16／FP16／FP32 输入用 FP32 累加，FP64 输入保留 FP64 累加避免大数溢出），支持任意 `[..., D]` 维度，支持 `d_residual_out=None` 与非空残差旁路梯度，精确返回 `norm_out`、`residual_out`、`rstd` 与 detached 的 `(d_x, d_residual, d_weight)`。
2. `build_rope_cos_sin_cache`、`fused_rope_forward` 与 `fused_rope_backward`：同时支持 `"neox"` 与 `"interleaved"` 布局、GQA（`H_q != H_kv`）以及部分旋转（`rotary_dim <= head_dim`），反向在 `torch.no_grad()` 下通过取反 `sin` 的正交转置实现。
3. `chunked_fused_linear_cross_entropy(hidden, weight, targets, options: LinearCEOptions | None = None)`：按 `options.chunk_tokens` 与 `options.vocab_block_size` 双重分块，全程在 `torch.no_grad()` 下用 Milakov-Gimelshein 在线 LogSumExp 完成前向，再按块重算 logits 累加 `d_hidden` 与 `d_weight`（即使输入 `requires_grad=True` 也不保留任何 `O(N*V)` autograd 计算图）；支持 `reduction in ("mean", "sum", "none")`、`temperature > 0`、`ignore_index = -100`（含**全部 token 被忽略时返回 0 且无 NaN**），并记录 `peak_logits_tile_bytes`。

**约束与验收条件**：
- 所有函数必须显式校验跨张量 `device` 一致性、形状、dtype（含 `d_norm_out`/`d_residual_out` 与 `residual_out` dtype 一致）、`eps > 0`、`temperature > 0`、目标索引越界、非有限值（NaN／Inf）、严格布尔标志与非法枚举值；
- FP32 下三个算子的前向输出与全部反向梯度相对独立 PyTorch + `torch.autograd.grad` 参考的误差需小于 `1e-5`（`sum` 规约相对误差 `< 1e-6`），BF16／FP16 下满足混合精度误差界，FP64 大量级输入（如 `1e40`）不得溢出为 `NaN`/`Inf`；
- 极端 logits（如 `±85.0`）下不得溢出；`peak_logits_tile_bytes` 必须严格等于 `chunk_tokens * vocab_block_size * elem_bytes` 且远小于完整 logits 字节数；通过 `torch.autograd.graph.saved_tensors_hooks` 验证 `requires_grad=True` 输入下保存张量数为 `0`。

<details>
<summary>详解与参考答案（含 CPU 实测误差记录）</summary>

完整参考实现见 [code/answers.py](code/answers.py)（共享常量与配置数据类统一定义于 [code/exercises.py](code/exercises.py) 并显式重导出），单元测试见 [code/test_answers.py](code/test_answers.py)。

**关键实现要点与常见错误**：
1. **Residual + RMSNorm 反向别漏残差旁路**：由于 $s = x + r$ 同时流向 RMSNorm 与下一层残差支路，因此 $g_s = \mathrm{rstd}\cdot(w \odot g_y - \hat{s}\cdot c_1) + g_{s,\text{out}}$，且 $g_x = g_r = g_s$；千万不要忘记加上 `d_residual_out`。
2. **RoPE 反向常见符号错误**：前向是 $(x_1 c - x_2 s,\; x_2 c + x_1 s)$，反向是转置矩阵 $R(\phi)^\top = R(-\phi)$，即 $(g_1 c + g_2 s,\; g_2 c - g_1 s)$，等价于复用同一旋转函数并把 `sin` 取反；只对 `o1` 改符号而漏改 `o2` 是最常见 bug。
3. **手动分块核必须套 `torch.no_grad()`（包含合法性检查）**：如果仅做纯 PyTorch 分块循环而忘记 `with torch.no_grad():`，一旦传入 `requires_grad=True` 的模型权重或激活，PyTorch 会在循环里悄悄把每一块的 `logits_tile` 挂进 Autograd 计算图，瞬间把 `O(chunk * V_block)` 显存优势毁回 `O(N * V)`！甚至 `torch.isfinite(x).all()` 若落在 `no_grad` 外也会触发 `saved_tensors_hooks`。
4. **在线 LSE 与温度缩放的链式法则、全 `ignore_index` 零 NaN 处理**：当 $z = (H W^\top) / T$ 时，前向乘 `1 / T`，反向梯度对 $H W^\top$ 求导时必须再乘一次 `1 / T`；当 `valid_count == 0` 时直接返回 `0.0` loss 与全零梯度，对全被忽略的单个 token 块直接跳过 Pass 2 词表重算循环。

**验证命令（仓库根目录执行）**：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/code/run_answers.py --output-dir wiki/11-kernel-engineering-and-triton/02-fused-rmsnorm-rope-crossentropy-kernels/evidence/runs/cpu
```

**实测结果（CPU，Python 3.12.16 + PyTorch 2.15.0，原始日志见 [evidence/runs/unittest.txt](evidence/runs/unittest.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：
- 23 项单元测试（含 `-O` 优化模式、`saved_tensors_hooks` 零图滞留校验、FP16／BF16／FP64 `1e40` 精度校验、非连续 QKV／转置权重与 `meta`-vs-`cpu` 设备校验）全部通过，退出码 `0`。
- **Residual + RMSNorm（FP32）**：`norm_out` 最大绝对误差 `0.0`，`d_x` / `d_residual` 最大绝对误差 `4.77e-7`，`d_weight` 为 `0.0`；BF16 输入下 `norm_out` 误差 `1.54e-2`、`d_x` 误差 `8.01e-3`（反映 BF16 7 位尾数舍入）。
- **RoPE（FP32，NeoX 与 Interleaved）**：`d_query` 与 `d_key` 相对独立 `2×2` Autograd 参考误差均为 `0.0`，L2 范数保持误差 `9.54e-7`。
- **Chunked Online Fused Linear CE（`N=70, D=48, V=310, chunk=16, v_block=64, T=1.25`）**：FP32 `loss` 误差 `0.0`，`d_hidden` 误差 `1.40e-8`，`d_weight` 误差 `9.31e-9`；单瓦片峰值仅 `4096 B`（相对完整 logits `86800 B` 缩减 `21.19×`）；BF16 下 `loss` 误差 `0.0`，`d_hidden` / `d_weight` 误差 `6.08e-5`。

</details>

### 练习二：建立 HBM 字节账本、峰值显存与词表扫描分析模型

**目标**：在 [code/exercises.py](code/exercises.py) 中实现：
1. `analyze_rmsnorm_fusion(config: RMSNormCostConfig)`：精确核算保守 3 算子非融合、带 FP32 落盘的 Eager 5 算子非融合与单遍融合的 HBM 读写字节、跨核中间峰值显存、FLOPs、算术强度与 Roofline 预测加速比。
2. `analyze_rope_fusion(config: RoPECostConfig)`：精确核算 GQA 与可选部分旋转（`rotary_dim <= head_dim`）下，非融合 `x*cos + rotate_half(x)*sin`（含 BF16 与 FP32 提升两条路径）与原地 Q+K 联合融合的 HBM 字节账本与中间缓冲差。
3. `analyze_fused_linear_ce_memory_and_traffic(config: LinearCEConfig)` 与 `sweep_vocab_configs`：在同一 dtype 自洽口径下对比非融合 FP32、Liger Token 分块（含权重重读与 `dW` 逐块累加）、veRL 默认 `_Split_Dlogits_N`（严格对齐 `lce_cuda.py:1790-1838` 的双次 `H` 读取与 FP32 `d_hidden` `addmm` 累加）与在线双分块（CCE／`_Total_Fuse_MN`）的峰值显存、总 HBM 流量、重算 FLOPs 开销，并扫描 Llama-2（`32K`）、Llama-3（`128K`）与 Qwen2.5／3（`152K`）在 `N ∈ {4096, 16384, 32768}` 下的显存墙变化。

**验收条件**：
- 返回对象明确标注 `evidence_type = "analytical_model_only"`，区分理论模型与 GPU 实测；
- Qwen 规模（`N=16384, D=4096, V=152064`）下，精确复现 `unfused_fwd_logits_bytes == 9_965_666_304`、`unfused_peak_logits_and_grad_bytes == 19_931_332_608`、`liger_chunked_total_hbm_bytes ≈ 113.762 GB`、`verl_split_n_total_hbm_bytes ≈ 33.680 GB`、`liger_memory_reduction_vs_fwd_bwd_x == 32.0`、`verl_memory_reduction_vs_fwd_bwd_x == 64.0` 与 `recompute_flop_overhead_ratio == 1/3`。

<details>
<summary>详解与参考答案（含模型边界说明）</summary>

完整参考实现见 [code/answers.py](code/answers.py)，对应断言测试见 [code/test_answers.py](code/test_answers.py) 中的 `TestExercise2AnalyticalModels`。

**核心推导与边界提醒**：
1. **GB 与 GiB 必须并列标注**：`16384 × 152064 × 4 B = 9,965,666,304 B`，按十进制 $10^9$ 计为 `9.9657 GB`，按二进制 $2^{30}$ 计为 `9.2812 GiB`。混用单位会造成 `~7.4%` 的账面误差，在排查 OOM 边界时极易误判。
2. **揭示小块 Token 分块的隐藏流量代价**：模型把权重重读项 `2K * W_bytes` 与逐块 `dW` 读改写项 `(2K - 1) * W_bytes`（共 `(4K - 1) * W_bytes`）显式纳入 HBM 流量账本，暴露出当 $V = 152064 \gg N = 16384$ 且 `chunk = 1024`（`K = 16`）时，Liger 总流量（`113.76 GB`）反而大幅高于非融合（`63.93 GB`）；而 veRL 沿词表维切块（`_Split_Dlogits_N`，即便严格计入每块 2 次读取 `H` 与 FP32 `d_hidden` `addmm` 读改写）把总流量压到 `33.68 GB`——这解释了为什么真实框架根据 $V$ 与 $N$ 的相对大小选择切分维。
3. **硬件验证边界**：本分析模型假设无限 L2 命中之外的无重叠理想带宽，未计入 L2 Cache 部分复用、kernel launch 延迟（每个小算子 `3–8 μs`）、warp 占用率与 FP32 `atomic_add` 争用。真实加速比必须在目标 GPU 上用 Nsight Compute / `triton.testing.do_bench` 实测确认。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | RMSNorm 已经比 LayerNorm 少算了均值和偏置，为什么在 PyTorch 里直接写公式还是慢？ | 慢不在计算量，而在访存。`s = x + r`、`s.float()`、`pow(2)`、`mean`、`rsqrt`、`mul` 每个 Eager 算子都会把 `[N, D]` 写回 HBM 再读回来，导致 `6×–15×` 张量 HBM 流量；而融合后算术强度仅 `0.625 FLOPs/B`，仍远低于 `20 FLOPs/B` 拐点，把冗余读写砍掉就能直接带来近线性带宽加速。 |
| **实现分析** | Triton 的 Norm 反向为什么要分 `_bwd_dx_fused` 和 `_bwd_dwdb` 两个 kernel，还要引入 `GROUP_SIZE_M` 和自旋锁？ | 反向对 `dx` 是逐行独立，但对 `dw` 需要跨全部 `M` 个 token 求和。如果 `M = 16384` 个 CTA 同时对长度为 `D` 的全局 `dw` 做 `atomic_add`，L2 原子单元会严重序列化阻塞；引入 `GROUP_SIZE_M`（如 `128`）个分桶缓冲 + `tl.atomic_cas` 锁，先把冲突缩小 `128×` 且缓冲常驻 L2，再用第二个无锁列归约 kernel 做最终合并，端到端远快于单步全局原子加。 |
| **方案选择** | Fused Linear CrossEntropy 有 Liger（切 Token）、veRL 默认（切 Vocab + cuBLAS）和 CCE（零落盘全融合）三条路线，你在 Qwen 152K 训练里怎么选？ | 先看 $V$ 与 $N$ 的比值及硬件特性：在 Qwen 152K、`N <= 16384` 时权重 $W$（`1.25 GB`）远大于隐状态 $H$（`134 MB`），切小 Token 块会反复重读 $W$ 拖慢带宽；全融合 `_Total_Fuse_MN` 虽零显存但要承受 FP32 原子加争用与额外 FP32 梯度缓冲；因此 **veRL 默认的 `_Split_Dlogits_N`（词表切块 + BF16 切片 + cuBLAS `addmm` FP32 累加）** 往往是吞吐与显存（`311 MB`，压缩 `64×`）的最佳甜点。只有在极度吃紧显存或 $V$ 更大且带梯度过滤（如 CCE）时选全融合，或在 $N \gg V$ 时选大块 Token 切分。 |
| **排障验证** | 线上把标准 `F.cross_entropy` 换成自研 Triton Fused Linear CE 后，训练第 500 步突然出现 `NaN`，或与 baseline loss 偏差 `1e-2`，你按什么顺序排查？ | 按 4 步定界：① 检查是否出现全 `ignore_index = -100` 的微批导致 `0 / 0` 或有效 token 计数未屏蔽；② 检查 BF16 输入是否忘记在片上升到 FP32 做 `tl.dot` 累加、在线 LSE 和跨词表块 `d_hidden` 累加（对比 veRL `accumulate_chunks_fp32`）；③ 检查多块在线 LSE 的掩码填充是否为 `-inf`（若误填 `0.0`，当所有有效 logits 为负时 `max` 会被污染成 `0.0`！）以及是否漏乘反向温度因子 `1 / T`；④ 检查 `N * stride` 是否超过 `int32` 上限（`2^31 - 1`）导致大 batch 指针回绕，必须把外层 stride 标为 `tl.int64`。 |

---

## 8. 适用范围与延伸

- **教学简化与证据边界**：
  - 本节练习一在 CPU 上用 PyTorch 精确复现了 Triton 融合核的数值语义、分块在线 LSE 递推和梯度重算流程，验证了数学正确性与边界鲁棒性；
  - 练习二的 HBM 流量、峰值显存与 Roofline 耗时均为**理论分析模型**（`analytical_model_only`），未在真实 NVIDIA GPU 上执行硬件微基准测试（未计入 L2 Cache 复用、kernel launch 延迟、Tensor Core 实际利用率与原子加争用）；
  - 本节未展开 Hopper TMA 异步加载、`num_stages` 多级流水线隐藏延迟与 Warp 分工机制——这正是下一节 [11.03 软件流水线、多级双缓冲、TMA 与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md) 的核心主题。
- **延伸方向**：
  - 将 RMSNorm 进一步向前融合 Residual Add、向后融合 Per-Token FP8 动态量化（如 vLLM Helion 路径），以及在多卡 Tensor Parallel 下结合 `VocabParallel` 树形在线 LSE 归约（veRL `epilogue_tp`）。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
