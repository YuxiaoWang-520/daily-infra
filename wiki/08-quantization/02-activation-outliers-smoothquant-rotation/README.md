---
title: "为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "02"
article_id: "08.02"
topics: [quantization, outliers, smoothquant, rotation, quarot, hadamard, w8a8]
prerequisites: ["02.04", "08.01"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# 为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.02` ｜ 发布日期：`2026-12-02`
> 上一节：[量化基础、粒度与误差](../01-quantization-basics-scale-zeropoint/README.md) ｜ 下一节：[W4A16 仅权重量化：GPTQ 与 AWQ](../03-weight-only-quantization-gptq-awq/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：大语言模型激活张量中极少数通道的极端离群值会撑大整个 token 的量化步长，把其余 99% 以上正常通道压缩到寥寥几个整数档位甚至清零；而逐通道激活量化又因缩放因子依赖矩阵乘内维 $k$ 无法被 INT8 Tensor Core 硬件吸收。**平滑缩放（SmoothQuant）**通过可离线融合的对角变换把固定通道的量化难度从激活“搬移”到权重，实现 W8A8 零额外推理开销；**正交旋转（QuaRot／SpinQuant）**则通过随机化或可学习的 Hadamard／正交变换把单通道尖峰能量均匀“打散”到全部维度，进一步突破 4-bit 与非线性后尖峰的瓶颈，但非线性之后的位置仍需付出在线快速 Hadamard 变换（FWHT）的算子代价。读完本节后，你能手算两类等价变换、读懂 vLLM 的 W8A8 INT8 与在线 Hadamard 变换源码，并用可执行实验定位量化崩塌的根因。

## 1. 从一个真实场景开始

假设你在生产环境部署一个 70B 参数规模的 Transformer 模型。Prefill 阶段（长上下文输入）和高并发大 batch Decode 阶段已经从显存带宽受限转为**计算受限**，你想把线性层从 FP16 切到 **W8A8 INT8**（权重 8-bit 整型、激活 8-bit 整型），借助 GPU 的 INT8 Tensor Core 把矩阵乘峰值算力翻倍。

上线前你只做了最直接的对称均匀量化：权重用逐输出通道（per-output-channel）INT8，激活按每个 token 实时算最大值做逐 token（per-token）INT8。结果权重单独量化时困惑度（PPL）几乎无损，一旦把激活也量化成 INT8，模型输出瞬间退化成乱码。

为了救回精度，你可能听说过 Dettmers 等人在 NeurIPS 2022 提出的 **LLM.int8()**（`arXiv:2208.07339`）：在超过约 `6.7B` 参数的模型中，隐藏状态里只占约 `0.1%` 的元素（集中在全网少数固定通道、幅值 $\ge 6.0$）是罪魁祸首；把这 `0.1%` 切出来走 FP16 矩阵乘、其余 `99.9%` 走 INT8 矩阵乘就能恢复精度。但落到线上吞吐评测时你会发现，运行时动态查找离群列、拆分子矩阵再合并结果引入了显著的内存重排与额外 kernel 调度开销，推理延迟常常**反而慢于原生 FP16**。

于是本节要回答唯一的主问题：**为什么大模型激活里极少数离群值会破坏 W8A8 量化？平滑缩放（SmoothQuant）与正交旋转（QuaRot／SpinQuant）分别对张量分布做了什么数学改造，各自在什么位置能零成本离线融合，又在什么边界下失效？**

## 2. 先补齐必要基础

阅读本节前，建议先掌握 [08.01 量化基础、粒度与误差](../01-quantization-basics-scale-zeropoint/README.md) 中的对称量化公式与量化粒度概念，以及 [02.04 为什么矩阵乘法需要分块与数据复用？](../../02-gpu-and-kernels/04-gemm-tiling/README.md) 中矩阵乘内维归约的执行结构。下面把本节首次出现的核心概念就地讲清。

### 2.1 什么是“通道级系统性离群值”与“波峰因子”？

考虑一次线性层前向计算 $Y = X W$，其中：
- 激活矩阵 $X \in \mathbb{R}^{M \times K}$，$M$ 是当前批处理的 token 数，$K$ 是输入隐藏维度（通道数）；
- 权重矩阵 $W \in \mathbb{R}^{K \times N}$，$N$ 是输出通道数（注：数学推导采用行主序 $X W$，在 PyTorch `nn.Linear` 中权重以转置布局 `(N, K)` 存储，对应 `X @ W.T`，后文看源码时会明确标出布局）。

Dettmers 等人（2022，`arXiv:2208.07339`）与 Xiao 等人（2023，`arXiv:2211.10438`）观察到大模型激活与权重呈现截然相反的分布形态：
- **权重 $W$ 分布平缓**：不同输入通道之间的最大值相差不大，通常落在较小、紧凑的区间内；
- **激活 $X$ 存在系统性通道离群值（channel-wise systematic outliers）**：跨绝大多数 token，始终是**某几个固定通道** $j$ 的幅值比其余通道大出 `10` 到 `100` 倍。

为了量化一个 token 向量 $x \in \mathbb{R}^K$ 的“尖刺程度”，工程上常用**波峰因子（crest factor，又称峰值均方根比）**：

$$\operatorname{CF}(x) = \frac{\|x\|_\infty}{\operatorname{RMS}(x)} = \frac{\max_{0 \le j < K} |x_j|}{\sqrt{\frac{1}{K} \sum_{j=0}^{K-1} x_j^2}}$$

不难验证：对任意非零向量 $x \in \mathbb{R}^K$，都有 $1 \le \operatorname{CF}(x) \le \sqrt{K}$。当所有元素幅值相等（如 `[32, 32, 32, 32]`）时，$\operatorname{CF}(x) = 1$（最适合均匀量化）；当能量完全集中在单一通道（如 `[64, 0, 0, 0]`）时，$\operatorname{CF}(x) = \sqrt{K}$（最恶劣情况）。

### 2.2 初学者最常见的两个误区：用代数与能量直接澄清

**误区一：“既然离群值固定在少数通道，直接对激活做逐通道（per-channel）量化不就行了吗？”**

把线性层单个输出元素 $Y_{i, o}$ 的累加式写开就一目了然。如果激活使用**逐 token 缩放** $s_X(i)$、权重使用**逐输出通道缩放** $s_W(o)$：

$$Y_{i, o} = \sum_{k=0}^{K-1} X_{i, k} W_{k, o} \approx \sum_{k=0}^{K-1} \big(s_X(i)\, q_{X, ik}\big)\big(s_W(o)\, q_{W, ko}\big) = \underbrace{s_X(i)\, s_W(o)}_{\text{不依赖归约维 } k} \underbrace{\sum_{k=0}^{K-1} q_{X, ik}\, q_{W, ko}}_{\text{纯 INT8}\times\text{INT8}\to\text{INT32 累加}}$$

关键在于：$s_X(i)$ 只依赖输出行号 $i$，$s_W(o)$ 只依赖输出列号 $o$，**两者都不依赖求和下标 $k$**。因此整条 $K$ 维内积可以完全交给 GPU 的 INT8 Tensor Core（累加到 INT32 寄存器），最后在 GEMM 尾声（**epilogue**）仅做一次浮点乘 $s_X(i) \cdot s_W(o)$ 写回结果。

反之，如果你试图对激活做**逐输入通道量化**，缩放因子变成 $s_X(k)$：

$$Y_{i, o} \approx \sum_{k=0}^{K-1} s_X(k)\, s_W(o)\, \big(q_{X, ik}\, q_{W, ko}\big)$$

此时 $s_X(k)$ **耦合在归约维 $k$ 内部**，无法提到 $\sum_{k=0}^{K-1}$ 外面。硬件无法在 INT32 中连续累加完整内积，必须每做一步乘加就反量化回浮点，直接失去 INT8 Tensor Core 的算力优势。这正是工业界 W8A8 INT8 算子只能支持激活 **per-tensor** 或 **per-token**（以及后文第 08.04 节会讲到的块级 FP8），而不能支持激活 per-channel 的根本硬件约束。

**误区二：“如果第 0 通道比其他通道大 64 倍，那把小通道量化成 0 又有什么关系？输出不都是第 0 通道决定的吗？”**

这是 $L_\infty$ 范数与 $L_2$ 能量之间的错觉。在真实大模型（例如 $K = 4096$）中，即便有 4 个离群通道幅值达到 `50`、其余 `4092` 个正常通道幅值约为 `1`：
- 正常通道的总平方能量约为 $4092 \times 1^2 = 4092$，与离群通道的能量处于同一量级（而且真实模型中离群通道对应的权重列往往幅值偏小，使得 4092 个正常通道共同承载了输出 $Y$ 的主要语义信息）；
- 然而逐 token 均匀量化的步长 $s_X = \|x\|_\infty / 127$ **完全由单个最大值 $L_\infty$ 决定，而不是由 $L_2$ 能量决定**。一个 `50` 的尖峰就能把 4092 个正常通道全部压进 `[-2, 2]` 这几个整数格子里，大量细粒度特征被集体抹零，误差逐层放大导致整网崩塌。

## 3. 用具体例子走一遍

现在我们不跳步，用一个人眼就能算清的 **2 个 token × 4 个输入通道** 的小矩阵，亲手走完朴素 W8A8、SmoothQuant 与 Hadamard 旋转三套流程。下文所有数字均已由本节代码 [run_answers.py](code/run_answers.py) 复算，完整原始 JSON 见 [results.json](evidence/runs/cpu/results.json)。

设原始输入激活 $X \in \mathbb{R}^{2 \times 4}$ 与权重 $W \in \mathbb{R}^{4 \times 2}$ 为：

$$X = \begin{bmatrix} 64.0 & 1.0 & -0.5 & 0.25 \\ -56.0 & -0.5 & 1.0 & -1.0 \end{bmatrix}, \qquad W = \begin{bmatrix} 0.5 & -1.0 \\ 1.0 & 0.5 \\ -0.5 & 1.0 \\ 1.0 & -0.5 \end{bmatrix}$$

精准浮点参考输出为：

$$Y_{\text{ref}} = X W = \begin{bmatrix} 33.5 & -64.125 \\ -30.0 & 57.25 \end{bmatrix}$$

注意 $X$ 的结构特征：第 0 通道在两个 token 上幅值分别为 `64.0` 和 `56.0`，是典型的系统性离群通道；第 1–3 通道都在 `[-1.0, 1.0]` 内。同时 $W$ 每一输入行的最大值恰好都是 `1.0`（$\max(|W_j|) = [1.0, 1.0, 1.0, 1.0]$）。

### 3.1 路径 A：朴素 W8A8（逐 token 对称 INT8）发生了什么？

对第 0 个 token $x^{(0)} = [64.0, 1.0, -0.5, 0.25]$ 做对称 INT8 量化（$q_{\max} = 127$）：
- 量化步长：$s_{X,0} = 64.0 / 127 \approx 0.503937$；
- 四舍五入取整 $q_{X,0} = \operatorname{clip}(\operatorname{round}(x^{(0)} / s_{X,0}), -127, 127)$：
  - 通道 0：$\operatorname{round}(64.0 / 0.503937) = 127 \to \hat{x}_{0,0} = 64.0000$
  - 通道 1：$\operatorname{round}(1.0 / 0.503937) = \operatorname{round}(1.984) = 2 \to \hat{x}_{0,1} = 1.0079$
  - 通道 2：$\operatorname{round}(-0.5 / 0.503937) = \operatorname{round}(-0.992) = -1 \to \hat{x}_{0,2} = -0.5039$
  - 通道 3：$\operatorname{round}(0.25 / 0.503937) = \operatorname{round}(0.496) = \mathbf{0} \to \hat{x}_{0,3} = \mathbf{0.0000}$

请看通道 3：因为 `0.25 < 0.5 × 0.503937`，它被直接**清零**（相对误差 100%）。整个 `[-1, 1]` 区间在 INT8 里只分到了 `{-2, -1, 0, 1, 2}` 五个离散刻度，相当于把 8-bit 强行退化成了约 **2-bit**！最终朴素 W8A8 矩阵乘输出的均方误差（MSE）为 `9.565e-3`。

### 3.2 路径 B：SmoothQuant 把难度从激活“搬”一半给权重

按 SmoothQuant 恒等变形 $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$ 与迁移强度 $\alpha = 0.5$ 计算逐输入通道缩放因子 $s_j = \max(|X_j|)^{0.5} / \max(|W_j|)^{0.5}$：
- 激活逐通道最大值：$\max(|X_j|) = [64.0, 1.0, 1.0, 1.0]$
- 权重逐输入通道最大值：$\max(|W_j|) = [1.0, 1.0, 1.0, 1.0]$
- 缩放向量：$s = [\sqrt{64}/\sqrt{1},\; 1,\; 1,\; 1] = \mathbf{[8.0,\; 1.0,\; 1.0,\; 1.0]}$

变换后的激活与权重变为：

$$X' = X \operatorname{diag}(s)^{-1} = \begin{bmatrix} 8.0 & 1.0 & -0.5 & 0.25 \\ -7.0 & -0.5 & 1.0 & -1.0 \end{bmatrix}, \qquad W' = \operatorname{diag}(s) W = \begin{bmatrix} 4.0 & -8.0 \\ 1.0 & 0.5 \\ -0.5 & 1.0 \\ 1.0 & -0.5 \end{bmatrix}$$

验证三个直接效果：
1. **量化前完全等价**：$X' W' = X W = Y_{\text{ref}}$（实测 `fp_equiv_max_diff = 0.0`）。
2. **激活分辨率提高 8 倍（+3 bit）**：第 0 个 token 的峰值从 `64.0` 骤降到 `8.0`，步长缩小为 $s_{X',0} = 8.0 / 127 \approx 0.062992$。整数编码变为 **`[127, 16, -8, 4]`**，通道 3 从 `0` 恢复为 `4`（反量化值 `0.25197`，误差从 `0.25` 降到 `0.00197`）。
3. **权重仍有充足余量**：$W'$ 的第 0 行幅值只放大到 `4.0` 和 `-8.0`，在逐输出通道 INT8 下步长仅 `8/127 ≈ 0.063`，普通权重 `0.5` 仍有 `8` 个整数档位。整层输出 MSE 从 `9.565e-3` 暴跌到 **`1.416e-4`**（误差降低 **67.6 倍**）。

最妙的是推理成本：在 Transformer 中，$X$ 通常紧接在 `RMSNorm` 或 `LayerNorm` 之后，即 $X = \operatorname{RMSNorm}(h; \gamma) = \operatorname{RMSNorm}_0(h) \odot \gamma$。离线把 $\gamma' = \gamma / s$ 写进 Norm 参数、把 $W' = \operatorname{diag}(s) W$ 写进线性层权重后，**线上推理没有任何额外除法或乘法算子**。

### 3.3 路径 C：当 SmoothQuant 撞墙时，Hadamard 正交旋转把尖峰“摊平”

设想两个 SmoothQuant 难以应对的情境：
1. **更低位宽（如 W4A4，对称整数范围仅 `[-7, 7]`）**：上面 SmoothQuant 后的 $X'$ 峰值仍是 `8.0`（相对 `0.25` 依然差 32 倍），在 4-bit 下步长 $8/7 \approx 1.14$，连 `0.5` 都会被清零；如果强行提高 $\alpha \to 1$ 把激活压平，权重 $W'$ 又会在 4-bit 下崩塌——因为对角缩放本质上是“把同一根杠杆的重量在 $X$ 和 $W$ 之间来回倒腾”，无法消灭尖峰本身。
2. **非线性之后的非固定通道尖峰**：例如 SwiGLU 输出 $\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})$ 送入 `down_proj` 时，前面**没有** Norm 层可离线吸收 $s^{-1}$，且不同 token 的尖峰可能落在不同通道上，静态的逐通道 $s_j$ 顾此失彼。

这时换一个几何思路：**不再缩放坐标轴，而是旋转坐标系**。任取正交矩阵 $Q \in \mathbb{R}^{K \times K}$（满足 $Q Q^\top = Q^\top Q = I$），有恒等式：

$$X W = (X Q)(Q^\top W)$$

取 4 维归一化 Sylvester Hadamard 矩阵：

$$H_4 = \frac{1}{2}\begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & -1 & 1 & -1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & -1 & 1 \end{bmatrix}, \qquad H_4^\top = H_4,\quad H_4^2 = I_4$$

拿一个极端单通道尖峰向量 $v = [64, 0, 0, 0]$ 右乘 $H_4$：

$$v H_4 = \frac{1}{2}[64, 64, 64, 64] = \mathbf{[32,\; 32,\; 32,\; 32]}$$

看看发生了什么：
- **能量严格守恒**：$\|v\|_2 = 64$，$\|v H_4\|_2 = \sqrt{4 \times 32^2} = 64$；
- **峰值直接除以 $\sqrt{d}$**：在 $d = 4$ 维下峰值从 `64` 砍半到 `32`，波峰因子从 `2.0` 降到理论下界 **`1.0`**；推广到 $d = 4096$ 维时，单通道尖峰的峰值最多可被压低 $\sqrt{4096} = \mathbf{64}$ 倍！
- 再算前面例子里的真实混合向量 $x^{(0)} = [64, 1, -0.5, 0.25]$：

$$x^{(0)} H_4 = \mathbf{[32.375,\; 31.125,\; 32.625,\; 31.875]}$$

四个通道全部紧贴在 `32` 附近，极端动态范围彻底消失。

> **关键细节检查（为什么必须“随机化” Hadamard，而不能只用确定性 $H_d$？）**
> 算一下完全平坦的向量 $u = [1, 1, 1, 1]$ 右乘确定性 $H_4$ 的结果：
> $$u H_4 = \frac{1}{2}[4, 0, 0, 0] = \mathbf{[2,\; 0,\; 0,\; 0]}$$
> 因为 $H_4$ 的第一行就是全 `1` 向量，任何与 $H_d$ 某一行高度相关的平坦激活，经过确定性 Hadamard 后反而会被**聚集成一个新尖峰**！
> 解决办法是在做 FWHT **之前**先给每个通道乘上一个随机 $\pm 1$ 符号对角阵 $D = \operatorname{diag}(d_0, \dots, d_{K-1})$（Rademacher 符号），定义右乘正交矩阵 $R = D H_K$：
> $$u R = (u D) H_4$$
> 取符号 $d = [+1, -1, +1, +1]$，则 $u D = [1, -1, 1, 1]$，再乘 $H_4$ 得到 **`[1, 1, -1, 1]`**，完全保持平坦！注意符号翻转必须发生在 $H_K$ 之前（即 $(x D) H_K$），如果在 $H_K$ 之后再翻符号 $(x H_K) D$，并不会改变任何元素的绝对值。

下面用一张结构图把三条路径的数据流、离线融合点与在线算子边界串起来（图源保存在 [figures/outlier-mitigation.mmd](figures/outlier-mitigation.mmd)）：

```mermaid
flowchart TD
  H["输入激活 X (M x K)<br/>少数离群通道幅值 64，其余通道约 1"]

  subgraph P1["路径 A：朴素 W8A8（逐 Token 量化）"]
    A1["s_X(i) = max_k |X_ik| / 127<br/>被单通道峰值 64 撑大"]
    A2["正常通道 0.25 量化为 0<br/>有效分辨率跌至约 2 bit"]
    A3["INT8 GEMM + Epilogue<br/>精度崩塌（MSE 飙升）"]
    A1 --> A2 --> A3
  end

  subgraph P2["路径 B：SmoothQuant（离线对角迁移，零在线开销）"]
    B1["离线计算迁移因子<br/>s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)"]
    B2["离线融合<br/>gamma' = gamma / s，W' = diag(s) W"]
    B3["在线零额外算子<br/>激活峰值降 8x，标准 W8A8 INT8 执行"]
    B4["边界：无法吸收无 Norm 的非线性后尖峰<br/>4-bit 下权重与激活均缺乏余量"]
    B1 --> B2 --> B3 --> B4
  end

  subgraph P3["路径 C：正交旋转与 Hadamard 变换（QuaRot / SpinQuant）"]
    C1["Stage 1a：先吸收 RMSNorm gamma<br/>再沿残差流离线融合全局旋转 R_1"]
    C2["能量均匀扩散至全部通道<br/>单通道尖峰峰值降低 sqrt(d) 倍，L2 范数不变"]
    C3["Stage 1b/1d：非线性后位置（SwiGLU 后 / RoPE 后）<br/>在线 O(d log d) FWHT（如 vLLM hadacore）"]
    C4["支持 W8A8 与更低位宽（W4A4 / KV4）<br/>代价：在线变换延迟与 TP 切分约束"]
    C1 --> C2 --> C3 --> C4
  end

  H --> A1
  H --> B1
  H --> C1
```

## 4. 从原理走到当前代码

### 4.1 数学推导与离线／在线融合边界

#### SmoothQuant 的迁移强度 $\alpha$ 与 O1／O2／O3 档位

在 SmoothQuant 原论文（Xiao 等，ICML 2023，`arXiv:2211.10438`，Section 3、Equation 4）中，逐输入通道迁移因子定义为：

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}, \qquad j = 1, \dots, K,\quad \alpha \in [0, 1]$$

观察经过 $X' = X \operatorname{diag}(s)^{-1}$、$W' = \operatorname{diag}(s) W$ 后的最大幅值变化：

$$\max(|X'_j|) = \max(|X_j|)^{1-\alpha} \max(|W_j|)^{1-\alpha}, \qquad \max(|W'_j|) = \max(|X_j|)^\alpha \max(|W_j|)^\alpha$$

- 当 $\alpha = 0.5$ 时，对每个通道 $j$ 都有 $\max(|X'_j|) = \max(|W'_j|) = \sqrt{\max(|X_j|)\max(|W_j|)}$，激活与权重精确均分动态范围（原论文在 OPT、BLOOM 上默认取 `0.5`，在激活离群更极端的 GLM-130B 上取 `0.75`）。
- 当 $\alpha$ 趋近 `1.0` 时，激活各通道峰值被压平到 `1.0`，但权重对应输入行被剧烈拉高，权重量化误差反而反超激活误差，因此总误差随 $\alpha$ 呈现典型的 **U 型曲线**（见第 5 节 CPU 实测表）。
- 原论文 Table 2 还将部署粒度划分为 `O1`（权重 per-tensor + 激活 per-token 动态）、`O2`（权重 per-tensor + 激活 per-tensor 动态）与 `O3`（权重 per-tensor + 激活 per-tensor 静态）。而当前推理引擎（如下文 vLLM）通常配合**权重 per-output-channel** 使用，进一步增大了权重对通道缩放的容忍空间。

#### QuaRot／SpinQuant 的计算不变性：哪些旋转能离线融合，哪些必须在线运行？

为什么残差流上的正交旋转 $R_1$ 可以离线贯穿整个 Transformer 层，而 SwiGLU 之后不行？关键在于两条代数性质：

1. **RMSNorm 交换律的前提——必须先离线吸收 $\gamma$**：
   无缩放 RMSNorm 定义为 $\operatorname{RMSNorm}_0(h) = \frac{h}{\sqrt{\frac{1}{K}\|h\|_2^2 + \epsilon}}$。由于正交矩阵保持 $L_2$ 范数不变（$\|h R\|_2^2 = h R R^\top h^\top = \|h\|_2^2$），标量分母完全不变，因此严格满足交换律：
   $$\operatorname{RMSNorm}_0(h R) = \operatorname{RMSNorm}_0(h) R$$
   **但带学习增益 $\gamma$ 的 $\operatorname{RMSNorm}(h; \gamma) = \operatorname{RMSNorm}_0(h)\operatorname{diag}(\gamma)$ 并不与 $R$ 交换**，因为一般对角阵 $\operatorname{diag}(\gamma)$ 与稠密旋转矩阵 $R$ 不可交换（$\operatorname{diag}(\gamma) R \neq R \operatorname{diag}(\gamma)$）！
   因此 QuaRot Stage 1a（`arXiv:2404.00456`）必须分两步走：第一步先将 $\operatorname{diag}(\gamma)$ 离线吸收进紧随其后的线性层权重 $W \leftarrow \operatorname{diag}(\gamma) W$（对于 LayerNorm 还要先处理均值中心化投影），使归一化层退化为纯 $\operatorname{RMSNorm}_0$；第二步再把全局旋转 $R_1$ 离线融合进 Embedding 输出权重（右乘 $R_1$）、所有输入投影权重（$W_{q/k/v}, W_{\text{gate/up}}$ 左乘 $R_1^\top$）与残差汇入前的输出投影权重（$W_o, W_{\text{down}}$ 右乘 $R_1$）。残差加法 $(h + f(h)) R_1 = h R_1 + f(h) R_1$ 自动保持不变。

2. **四个旋转位点的离线／在线划分**（对应 QuaRot Stage 1a–1d 与 SpinQuant `arXiv:2405.16406` 的 $R_1\text{–}R_4$ 记号）：
   - **$R_1$（残差流全局旋转，离线零开销）**：吸收进 Embedding、各层输入／输出权重与最终 LM Head；SpinQuant 用 **Cayley SGD** 在正交群流形上学习最优稠密 $R_1$，消除随机旋转的“抽签方差”，因为离线合并，稠密矩阵同样零推理开销。
   - **$R_2$（Attention head 内 $V \to O$ 旋转，离线零开销）**：每个 head 的值向量 $V$ 与输出投影 $W_o$ 之间仅隔线性加权求和 $\sum_t p_t v_t$，与右乘旋转可交换，因此 head 内旋转可离线融合进 $W_v$（右乘）和 $W_o$（左乘）。
   - **$R_3$（RoPE 之后的 $Q / K$ 旋转，必须在线）**：旋转位置编码 RoPE 逐二维平面按位置旋转，与一般正交变换不可交换，因此必须在 RoPE 之后、写入 KV Cache 之前在线对 $Q$ 和 $K$ 施加相同的 head 级 Hadamard 变换，利用 $(q H)(k H)^\top = q k^\top$ 保持注意力分数不变。
   - **$R_4$（SwiGLU 之后、`down_proj` 之前，必须在线）**：$\operatorname{SiLU}(a) \odot b$ 是逐元素非线性运算，无法把旋转穿过去；因此只能在 `down_proj` 输入前执行**在线快速 Hadamard 变换**（复杂度 $O(K \log K)$，远低于稠密矩阵乘 $O(K^2)$），同时离线将逆变换 $H_K$ 左乘融合进 $W_{\text{down}}$。

### 4.2 当前 vLLM 源码追踪（固定 commit `16463f0f`）

以下源码核验基于官方仓库 `https://github.com/vllm-project/vllm.git` 默认分支 `main` 的固定提交 [`16463f0f386fe6260fb6c0c037f28f687c8a122b`](https://github.com/vllm-project/vllm/commit/16463f0f386fe6260fb6c0c037f28f687c8a122b)（获取时间 `2026-12-02T15:23:12+08:00`；主分支演进迅速，不等同于某一固定稳定发版），对应逐行原文片段与许可证已归档于 [evidence/upstream/vllm/](evidence/upstream/vllm/LICENSE)。

#### 源码问题一：为什么 vLLM 的 W8A8 INT8 运行时找不到 SmoothQuant 算子，且激活只允许 per-tensor 或 per-token？

打开 [`CompressedTensorsW8A8Int8`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py#L29-L137)（本地归档 [compressed_tensors_w8a8_int8.py.txt](evidence/upstream/vllm/compressed_tensors_w8a8_int8.py.txt)）与底层 [`CutlassInt8ScaledMMLinearKernel.apply_weights`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py#L119-L151)（本地归档 [scaled_mm_cutlass_int8.py.txt](evidence/upstream/vllm/scaled_mm_cutlass_int8.py.txt)）：

```python
# vllm/.../schemes/compressed_tensors_w8a8_int8.py (L87-L119, 摘录)
if self.strategy == QuantizationStrategy.CHANNEL:
    weight_scale = ChannelQuantScaleParameter(
        data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
        output_dim=0,
        weight_loader=weight_loader,
    )
# INPUT SCALE: 仅在静态方案下注册标量 input_scale (shape=(1,))，否则动态 per-token
if self.is_static_input_scheme:
    input_scale = BasevLLMParameter(
        data=torch.empty(1, dtype=torch.float32), weight_loader=weight_loader
    )
```

```python
# vllm/.../kernels/linear/scaled_mm/cutlass.py (L119-L151, 摘录)
w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)
symmetric = azp_adj is None
x_q, x_s, x_zp = ops.scaled_int8_quant(
    x.contiguous(), i_s, i_zp, symmetric=symmetric
)
if x_zp is not None:
    # Currently, static is always per-tensor and dynamic is per-token
    static = i_zp is not None
    azp = None if static else x_zp
    return ops.cutlass_scaled_mm_azp(
        x_q, w_q, scale_a=x_s, scale_b=w_s,
        out_dtype=x.dtype, azp_adj=azp_adj, azp=azp, bias=bias,
    )
return ops.cutlass_scaled_mm(
    x_q, w_q, scale_a=x_s, scale_b=w_s, out_dtype=x.dtype, bias=bias
)
```

这段代码直接印证了前文的两条核心结论：
1. **SmoothQuant 离线零开销**：因为 $s^{-1}$ 早已离线融进前置 Norm、$s$ 已融进权重，`CompressedTensorsW8A8Int8` 加载平滑后的 checkpoint 时与普通 W8A8 INT8 毫无区别，前向路径里没有额外的平滑缩放算子。
2. **硬件约束精准落在 `scale_a` 与 `scale_b` 上**：注释明确写着 `# Currently, static is always per-tensor and dynamic is per-token`，权重缩放 `w_s` 沿输出维（`output_dim=0`，shape `(N, 1)`），输入缩放 `x_s` 沿 token 维（`shape (M, 1)` 或标量 `(1,)`），均独立于内积归约维 $K$，交给 `ops.cutlass_scaled_mm` 在 INT8 GEMM epilogue 一次乘回；非对称输入还会离线预计算 `azp_adj = weight.sum(dim=0, keepdim=True, dtype=torch.int32)` 供 `cutlass_scaled_mm_azp` 抵消零点交叉项。

#### 源码问题二：无法离线融合的在线旋转（如 $R_4$）如何插入量化线性层，何时走快路径、何时回退？

打开入口挂接点 [`compressed_tensors.py#L303-L323`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py#L303-L323)、包装器 [`CompressedTensorsLinearTransformMethod`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/transform/linear.py#L30-L226)（归档 [compressed_tensors_transform_linear.py.txt](evidence/upstream/vllm/compressed_tensors_transform_linear.py.txt)）与执行模块 [`HadamardTransform`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/transform/module.py#L25-L125)（归档 [compressed_tensors_transform_module.py.txt](evidence/upstream/vllm/compressed_tensors_transform_module.py.txt)）：

```python
# vllm/.../compressed_tensors/transform/linear.py (L81-L82, L152-L172, 摘录)
# The transform must see the raw activation, before any quantization
layer.requires_unquantized_input = bool(self.input_tfms)
...
def apply(self, layer, x, bias=None):
    if self.input_transform is not None:
        x = self.input_transform(x)
    assert bias is None
    x = self.quant_method.apply(layer, x, bias)
    if self.output_transform is not None:
        for part_id, (start, length) in enumerate(self.partition_ranges):
            x[:, start : start + length] = self.output_transform(
                x[:, start : start + length].clone(), part_id=part_id
            )
    return x
```

```python
# vllm/.../compressed_tensors/transform/module.py (L47-L50, L80-L124, 摘录)
if get_tensor_model_parallel_world_size() > 1:
    raise NotImplementedError(
        "Online transforms with tensor parallelism is not supported"
    )
...
# process_weights_after_loading: 仅对稠密矩阵回退路径离线除以 sqrt(d)
if data_ptr not in HadamardTransform.scaled_data_ptrs:
    partition.data.div_(math.sqrt(partition.data.size(0)))
    HadamardTransform.scaled_data_ptrs.add(data_ptr)
...
# forward: 按 scheme.type 决定走 CUDA FWHT 还是稠密 GEMM
if self.transforms[part_id].scheme.type == "hadamard":
    if self.transforms[part_id].scheme.head_dim is not None:
        weight_size = self.transforms[part_id].scheme.head_dim
        value = value.unflatten(-1, (-1, weight_size))
        value = ops.hadacore_transform(value, inplace=False)
        return value.flatten(-2, -1)
    return ops.hadacore_transform(value, inplace=False)
else:
    weight = self.weight.partitions[part_id]
    weight = weight if self.transforms[part_id].args.inverse else weight.T
    return dispatch_unquantized_gemm()(self, value.to(weight.dtype), weight, None).to(value.dtype)
```

读懂这三处工程设计细节，能帮你避开真实上线的大坑：
1. **严格的执行顺序**：`get_linear_transform_schemes` 只筛选 `args.is_online()` 的变换；有输入变换时必须置 `layer.requires_unquantized_input = True`，防止前驱算子（如融合 RMSNorm+Quant）提前把带离群值的原始激活量化掉——旋转必须作用在未量化的 FP16／BF16 激活上，再进入 `self.quant_method.apply`。
2. **两条截然不同的开销路径**：当配置为结构化 `"hadamard"`（可按全维度或按 `head_dim` 分块 `unflatten`）时，调用 $O(d \log d)$ 的 `ops.hadacore_transform`；若使用一般非 Sylvester 随机或学习正交矩阵，则回退到稠密 `dispatch_unquantized_gemm()`，代价从 $O(d \log d)$ 暴涨至 $O(d^2)$（这也是为什么 SpinQuant 仅学习离线融合的 $R_1, R_2$，而在线位点 $R_3, R_4$ 坚持用 Hadamard）。
3. **张量并行（TP）限制**：在当前核验版本中，`HadamardTransform.__init__` 明确对 `tp_world_size > 1` 抛出 `NotImplementedError`，因为跨卡切分后的隐藏维若做全局 Hadamard 变换需要额外跨卡通信（除非按单卡内分块 `head_dim`／block Hadamard 局部变换）。

#### 源码问题三：GPU 上的 `hadacore_transform` 怎样做到高速计算，为什么调用端不需要再除以 $\sqrt{d}$？

打开 [`csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu#L783-L828)（归档 [hadamard_transform_cuda_dispatch.cu.txt](evidence/upstream/vllm/hadamard_transform_cuda_dispatch.cu.txt) 与 [hadamard_transform_cuda_constants_and_entry.cu.txt](evidence/upstream/vllm/hadamard_transform_cuda_constants_and_entry.cu.txt)）：

```cpp
// csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu (L783-L814, 摘录)
constexpr bool is_power_of_two(int x) { return x && !(x & (x - 1)); }

torch::stable::Tensor hadacore_transform(torch::stable::Tensor& x, bool inplace) {
    auto dtype = x.scalar_type();
    STD_TORCH_CHECK(dtype == torch::headeronly::ScalarType::Half ||
                    dtype == torch::headeronly::ScalarType::BFloat16,
                    "Only fp16 and bf16 supported currently");
    STD_TORCH_CHECK(x.is_cuda());
    const int had_size = x.size(-1);
    STD_TORCH_CHECK(is_power_of_two(had_size) && (had_size <= (1U << 15)),
        "Only power of two Hadamard sizes up to 2^15 are supported, got ", had_size);
    ... // 若 numel % 256 != 0 则临时 pad 到 256 的倍数，再派发 hadacore::run_fht
}
```

这个算子有两个非常精巧的硬件实现细节：
- **用 Tensor Core 算 FWHT**：常规蝴蝶算法是标量加减，受限于 CUDA Core 吞吐；`hadacore`（改编自 Meta `applied-ai`）利用小尺寸 Hadamard 矩阵的 Kronecker 分解，直接用 PTX 指令 `mma.sync.aligned.m16n8k16`（文件 L67–L94）在 Tensor Core 上以 16×16 矩阵乘块推进多级变换。
- **归一化系数 $1/\sqrt{d}$ 内置在常量比特里**：观察文件 L165–L168 定义的 `fp16_1p[4]` 与 `bf16_1p[4]`，解码这 4 个 16-bit 常量正好分别是 `0.707031`（$1/\sqrt{2}$）、`0.5`（$1/\sqrt{4}$）、`0.353516`（$1/\sqrt{8}$）、`0.25`（$1/\sqrt{16}$）——每一步 MMA 阶段已经把对应的归一化因子乘进去了！因此 `HadamardTransform.forward` 在调用 `ops.hadacore_transform` 后直接返回，无需再额外做一次全局除法；同时这也带来了明确的**形状限制**：`had_size` 必须是 $\le 32768$ 的 **2 的幂**，像 Llama-2 7B 的 `11008` 或 Llama-3 8B 的 `14336` 这样的非 2 幂 FFN 中间维，无法直接整维送入 `hadacore_transform`，工程上要么分解为 $2^k \times m$（如 QuaRot 使用非 2 幂的 Paley／因子化 Hadamard 核），要么采用块级 Hadamard（如 128／256 维分块，对应 `head_dim` 配置）。

## 5. 工程上怎样选择与验证

### 5.1 四种代表性离群值治理方案的工程对比

| 维度 | LLM.int8()（2022） | SmoothQuant（2023） | QuaRot（2024） | SpinQuant（2025） |
| --- | --- | --- | --- | --- |
| **核心数学手段** | 阈值切分：0.1% 离群列走 FP16，其余 INT8 | 对角迁移：$(X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$ | 正交旋转：$(X Q)(Q^\top W)$（随机化 Hadamard） | 正交旋转：Cayley SGD 学习离线 $R_1, R_2$ + 在线 Hadamard $R_3, R_4$ |
| **主要适用位宽** | W8A8 | W8A8（尤其擅长 INT8） | W4A4、W4A8、W8A8、KV4 | W4A4、W4A8、KV4（显著降低随机旋转方差） |
| **需要校准数据？** | 不需要（在线按阈值 `6.0` 检测） | 需要（少量校准集统计 $\max(|X_j|)$，并调 $\alpha$） | 旋转本身无需校准（W4A4 配合 GPTQ 权重校准效果更好） | 需要（用校准集通过 Cayley SGD 优化 $R_1, R_2$） |
| **运行时额外开销** | **高**（动态检出、拆分与回退 FP16 GEMM，常慢于 FP16） | **零**（有前置 Norm 的层完全离线融合） | **低～中**（$R_1$ 离线零开销；`down_proj` 与 RoPE 后需在线 FWHT） | **与 QuaRot 相同**（学习到的稠密 $R_1, R_2$ 全部离线融合，在线仍用 Hadamard） |
| **核心局限与风险** | 小／中 batch 吞吐倒退 | 难以覆盖 4-bit 及非线性后非固定通道尖峰；对校准集分布偏移敏感 | 随机种子可能带来精度波动；在线 Hadamard 受 2 的幂维度与 TP 切分约束 | 离线优化耗时增加（需反向传播与流形更新）；在线位点仍受引擎支持限制 |

### 5.2 CPU 合成对照实验（实测数据，与 GPU 论文结论严格区分）

> **测量口径声明**：下表数据全部来自本节脚本 [run_answers.py](code/run_answers.py) 在 CPU（Python `3.12.16`、NumPy `2.5.4`、macOS arm64）上的双精度浮点与对称整数 GEMM 模拟，完整原始记录归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)。它们用于**定量验证数学机制与误差趋势**，不替代真实 GPU Tensor Core 的延迟／吞吐测量，也不直接等价于真实大模型在 WikiText-2 上的困惑度数字。

#### 实验一：系统性通道离群值（Pre-Norm 线性层，$M=64, K=256, N=128$，2 个固定通道含 15× 前置离群与 2× $\gamma$ 放大）

| 方案与配置 | 激活峰值 $\max(|X|)$ | 权重峰值 $\max(|W|)$ | 激活平均波峰因子 | 量化输出 MSE | 相对 $L_2$ 误差 | 相对朴素基线 MSE 降幅 |
| --- | --- | --- | --- | --- | --- | --- |
| 朴素 W8A8（未变换） | `29.01` | `0.313` | `12.11` | `2.217e-3` | `2.91%` | `1.00×` |
| SmoothQuant W8A8（$\alpha=0.00$） | `5.91` | `1.000` | `12.15` | `2.347e-3` | `3.00%` | `0.94×`（略恶化） |
| SmoothQuant W8A8（$\alpha=0.25$） | `3.79` | `1.559` | `9.84` | `6.337e-4` | `1.56%` | `3.50×` |
| **SmoothQuant W8A8（$\alpha=0.50$）** | **`2.43`** | **`2.430`** | `6.93` | **`2.367e-4`** | **`0.95%`** | **`9.36×`（最优均衡点）** |
| SmoothQuant W8A8（$\alpha=0.75$） | `1.56` | `3.789` | `4.33` | `3.200e-4` | `1.11%` | `6.93×` |
| SmoothQuant W8A8（$\alpha=1.00$） | `1.00` | `5.906` | `2.89` | `1.038e-3` | `1.99%` | `2.14×`（权重过载反弹） |
| **随机化 Hadamard W8A8** | `3.52`（吸收 $\gamma$ 后） | — | **`2.67`** | **`9.029e-5`** | **`0.59%`** | **`24.56×`** |
| 朴素 W4A4（未变换） | `29.01` | `0.313` | `12.11` | `3.345e-1` | `35.79%` | `1.00×` |
| SmoothQuant W4A4（$\alpha=0.50$） | `2.43` | `2.430` | `6.93` | `8.235e-2` | `17.76%` | `4.06×`（仍残留 17.8% 误差） |
| **随机化 Hadamard W4A4** | `3.52` | — | **`2.67`** | **`2.951e-2`** | **`10.63%`** | **`11.33×`（优于 SmoothQuant 2.79×）** |

> 注：表中 $\alpha = 0.00$ 时激活绝对峰值从 `29.01` 变为 `5.91`，是因为 $s_j = 1/\max(|W_j|)$ 把所有通道都整体除以约 `3.2–7.3`（将权重各输入行统一拉齐到 `1.0`）；但各通道之间的**相对尖峰比**并未改善（波峰因子仍高达 `12.15`），因此量化步长与信号同比例缩放，W8A8 MSE 不仅未降反而略升（`0.94×`）。真正决定量化损失的是**波峰因子与通道间动态范围落差**，而非张量的整体常量倍数。

同时实测验证了 RMSNorm 交换律的决定性边界：
- 先离线吸收 $\gamma$ 后再旋转：$\|\operatorname{RMSNorm}_0(h R) - \operatorname{RMSNorm}_0(h) R\|_\infty = \mathbf{1.33 \times 10^{-15}}$，线性层输出浮点误差为 `1.33e-14`；
- 若忘记吸收非均匀 $\gamma$ 直接交换：最大偏差高达 **`2.67`**，等价性彻底破坏。

#### 实验二：非线性后跨 token 漂移尖峰（模拟 SwiGLU 后 `down_proj` 输入，$M=64, K=256, N=128$，每个 token 在不同通道叠加 $\pm 25$ 尖峰）

| 方案 | 激活平均波峰因子 | W8A8 MSE（相对 $L_2$） | W4A4 MSE（相对 $L_2$） |
| --- | --- | --- | --- |
| 朴素量化（未变换） | `13.49` | `3.430e-3`（`3.20%`） | `8.328e-1`（`49.90%`） |
| SmoothQuant（$\alpha=0.50$，静态逐通道） | `7.96` | `1.433e-3`（`2.07%`） | `3.992e-1`（`34.54%`） |
| **在线随机化 Hadamard 变换** | **`2.40`** | **`2.798e-4`（`0.91%`，优于 SQ 5.12×）** | **`8.981e-2`（`16.39%`，优于 SQ 4.44×）** |

结论清晰无比：**W8A8 且离群值主要集中在 Pre-Norm 固定通道时，首选零开销的 SmoothQuant；一旦迈向 W4A4／KV4，或层内出现跨 token 漂移的非线性后尖峰（如 `down_proj`），正交旋转与在线 Hadamard 变换具有本质上的压制优势。**

### 5.3 线上选型与排障清单

1. **先区分“激活离群崩塌”还是“权重损坏”**：分别只开 W8A16（仅权重量化）与 W16A8（仅激活量化）跑一小批校准样本的逐层输出余弦相似度／MSE。若 W8A16 正常而 W16A8 在某些层骤降，立刻统计该层输入的每通道最大值与平均波峰因子。
2. **SmoothQuant 调参看 U 型曲线，不要盲目把 $\alpha$ 拉到 `0.9`**：从 `0.5` 起步，在 `{0.5, 0.65, 0.75, 0.85}` 做小网格扫描；若发现某层（通常是 `down_proj` 或含强非线性尖峰的层）在所有 $\alpha$ 下误差都偏高，优先对该层回退 FP16／BF16 或启用在线 Hadamard 变换，而不是牺牲全局权重精度。
3. **部署旋转量化模型前核验引擎支持矩阵**：
   - 检查前驱层是否误开了“融合 RMSNorm + 提前量化”而绕过了 `requires_unquantized_input`；
   - 检查目标层的输入维度是否为 2 的幂（以及是否超过 `hadacore` 的 `32768` 上限），若非 2 的幂需确认是否启用了块级 `head_dim` Hadamard 还是悄然回退到了慢速的稠密 GEMM；
   - 检查多卡张量并行（`TP > 1`）下在线变换是否受当前推理引擎版本支持（如本节核验的 vLLM 提交中 `HadamardTransform` 暂不支持 `TP > 1`）。

## 6. 代码练习

本节两道练习的起始代码位于 [code/exercises.py](code/exercises.py)，契约与运行方式见 [code/README.md](code/README.md)，均仅需 CPU + NumPy 即可运行验证。

### 练习一：实现 SmoothQuant 通道缩放、离线融合与 $\alpha$ 权衡分析

- **目标**：实现 `exercise_one_smoothquant(h_raw, norm_gamma, weight, alpha=0.5, eps=1e-5, norm_eps=1e-6)`（位于 [code/exercises.py](code/exercises.py)），完成：
  1. 计算前向激活 $X = \operatorname{RMSNorm}(h_{\text{raw}}; \gamma)$ 与逐通道缩放因子 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$（注意行主序权重 `weight: (K, N)` 应沿哪个轴求最大值！）；
  2. 将 $s^{-1}$ 与 $s$ 离线分别融进 `norm_gamma` 和 `weight`，校验量化前浮点输出与原层的最大绝对偏差 `max_abs_fp_diff < 1e-12`；
  3. 实现逐 token 激活、逐输出通道权重的对称 INT8 整数 GEMM 模拟，返回 `scales`、`folded_gamma`、`folded_weight`、`max_abs_fp_diff`、`naive_w8a8_mse` 与 `smooth_w8a8_mse`。
- **约束**：校验输入维度匹配、非空、全有限值，`alpha` 在 `[0.0, 1.0]` 且拒绝布尔值，全零通道不得产生 `NaN`／`Inf`。
- **验收**：在 [code/answers.py](code/answers.py) 的同一契约下，手算 4 通道例子的 `scales == [8, 1, 1, 1]`、通道 3 整数编码从 `0` 恢复为 `4`；在 256 维合成离群用例上 $\alpha = 0.5$ 的 `smooth_w8a8_mse` 显著低于 `naive_w8a8_mse` 及 $\alpha \in \{0.0, 1.0\}$。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)（核心函数 `compute_smoothquant_scales`、`fold_smoothquant_offline`、`quantize_symmetric_int`、`simulate_integer_linear` 与 `evaluate_smoothquant_sweep`），测试位于 [code/test_answers.py](code/test_answers.py)。

**关键解题步骤与易错点**：
1. **轴方向是最常见的 Bug**：对于行主序 $Y = X W$（`X: (M, K)`、`W: (K, N)`），激活按输入通道求最大值要沿 token 维归约（`axis=0`，得 `(K,)`），而权重按输入通道求最大值要沿输出维归约（**`axis=1`**，得 `(K,)`）。若误写成 `axis=0`，会得到 `(N,)` 导致广播失败或当 $K = N$ 时静默算错！
2. **整数 GEMM 的真实模拟**：必须先做 `q_x.astype(np.int64) @ q_w.astype(np.int64)`（模拟 INT32／高宽整数累加，避免 `int8` 溢出），再在外部乘 `s_x * s_w`，与 vLLM `cutlass_scaled_mm` 的 epilogue 缩放一致。
3. **零通道保护**：对全零激活或全零权重通道，用 `np.maximum(..., eps)` 保底，并在对称量化中对 `max_abs == 0` 的切片设 `scale = 1.0`，确保反量化精确回到 `0.0` 且无除零异常。

**验证命令与实测结果**（归档于 [unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt) 与 [results.json](evidence/runs/cpu/results.json)）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -W error -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -W error -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir /tmp/sec0802-run
```

预期结果：普通模式与 `-O` 模式在 `-W error` 下均 `Ran 15 tests ... OK`；手算 4 通道例 `fp_equiv_max_diff = 0.0`、MSE 从 `9.565e-3` 降至 `1.416e-4`；256 维合成例在 $\alpha = 0.5$ 下 W8A8 MSE 降低 `9.36×`，$\alpha = 1.0$ 因权重最大幅值升至 `5.91` 而回升至 `2.14×`。

</details>

### 练习二：实现快速 Walsh-Hadamard 变换（FWHT）、随机化旋转与 RMSNorm 交换律验证

- **目标**：实现 `exercise_two_hadamard_rotation(h_raw, norm_gamma, weight, signs, bits=4, norm_eps=1e-6)`（位于 [code/exercises.py](code/exercises.py)），完成：
  1. 不显式构造 $K \times K$ 矩阵，用 $O(K \log K)$ 蝶形算法实现归一化 `fwht(x, normalize=True)`（校验 $K$ 为正的 2 的幂）；
  2. 构造随机化 Hadamard 右乘旋转 $R = \operatorname{diag}(\text{signs}) H_K$：前向激活 $X R = (X \odot \text{signs}) H_K$，权重输入侧旋转 $W_{\text{rot}} = R^\top W = H_K (\operatorname{diag}(\text{signs}) W)$；
  3. 先将 `norm_gamma` 离线融合进 `weight`，再分别验证无缩放 RMSNorm 交换律误差 `rmsnorm_commutation_max_diff < 1e-12` 与旋转线性层浮点等价误差 `linear_equiv_max_diff < 1e-11`；
  4. 统计旋转前后的平均波峰因子（`crest_before`、`crest_after`）与 `bits`-bit（默认 INT4）整数 GEMM 输出 MSE（`unrotated_mse`、`rotated_mse`）。
- **约束**：校验 `signs` 长度等于 $K$ 且元素严格为 $\pm 1$；拒绝非 2 幂维度、非法位宽与布尔参数。
- **验收**：对 $K \in \{1, 2, 4, 8, 16, 64\}$，`fwht(x)` 与显式构造的 Sylvester 矩阵乘误差 `< 1e-12` 且满足自逆 `fwht(fwht(x)) == x`；在 256 维系统性离群与跨 token 漂移尖峰两个场景下，旋转均显著压低波峰因子与 W4A4／W8A8 MSE。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)（核心函数 `fwht`、`apply_randomized_hadamard`、`rotate_weight_input`、`evaluate_hadamard_rotation` 与 `evaluate_online_rotation_vs_smoothquant`）。

**关键解题步骤与易错点**：
1. **向量化蝶形 FWHT**：每轮步长 `step = 1, 2, 4, ..., K//2`，将数组重塑为 `(..., K // (2*step), 2, step)`，做 `(a + b, a - b)` 原地蝴蝶更新，最后统一除以 $\sqrt{K}$。切记读取 `a` 和 `b` 时先 `.copy()`，否则写回 `a + b` 会覆盖后续计算 `a - b` 所需的旧值！
2. **随机符号乘法的先后顺序**：右乘 $R = D H_K$ 时，激活侧是先翻符号再做 FWHT（`fwht(x * signs)`），其逆变换 $R^\top = H_K D$ 是先做 FWHT 再翻符号（`fwht(x_rot) * signs`）；权重侧 $R^\top W = H_K (D W)$ 是先按输入行翻符号，再沿行维（axis 0）做 FWHT。一旦把前向写成 `fwht(x) * signs`，遇到与 Hadamard 行对齐的向量就无法消除尖峰。
3. **忘记先融 $\gamma$ 的常见错误**：在未融合非均匀 $\gamma$ 时直接验证 `rmsnorm(h @ R, gamma) == rmsnorm(h, gamma) @ R` 会得到高达 `2.67` 的误差（单元测试 `test_rmsnorm_commutation_requires_folding_gamma_first` 专门对此做了反向断言）；必须先把 $\gamma$ 融进权重，只对 $\operatorname{RMSNorm}_0$ 使用交换律。
4. **能量占比边界**：若在极小维度（如 $K=32$）把 4 个通道放大 50 倍，离群通道独占了 99.7% 的总 $L_2$ 能量，未旋转时抹掉其余 28 个通道几乎不影响输出，反而看不出旋转收益；真实高维模型中正常通道共同携带可观输出能量，旋转才释放出 10× 以上的 MSE 降幅。

**边界与需额外硬件验证的部分**：本实验为 CPU NumPy 模拟，验证了数学不变性、波峰因子压缩与量化 MSE；GPU 上 `hadacore_transform` 的 FP16／BF16 舍入误差、非 2 幂维度分块策略的端到端延迟，以及真实 7B–70B 模型在 WikiText-2／下游基准上的精度，需要对应 CUDA GPU 与真实权重另行验证。

</details>

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么激活里只占 0.1% 的离群值会把整个 W8A8 毁掉？为什么不能直接对激活做逐通道（per-channel）量化？ | 逐 token 均匀量化的步长由单个最大绝对值 $L_\infty$ 决定，一个幅值 64 的离群通道会把步长撑大 64 倍，把大量幅值 $\le 1$ 的正常通道压成 1–2 个整数档位甚至清零；虽然单个正常通道很小，但在 4096 维上它们整体承载了主要语义能量。逐输入通道激活量化会让 $s_X(k)$ 依赖内积归约下标 $k$，无法提到 $\sum_k q_{X,ik} q_{W,ko}$ 之外，从而无法在 INT8 Tensor Core 的 INT32 累加结束后靠 epilogue 一次性乘回，硬件退化成逐元素浮点乘加。 |
| **实现分析** | SmoothQuant 和 QuaRot 的离线融合分别依赖哪些算子性质？为什么 vLLM 的 `HadamardTransform` 仍保留了在线执行路径？ | SmoothQuant 依赖前置 LayerNorm／RMSNorm 的逐通道仿射参数 $\gamma$（和 $\beta$），把 $\operatorname{diag}(s)^{-1}$ 融进 $\gamma$、把 $\operatorname{diag}(s)$ 融进 $W$，实现零额外算子。QuaRot 的全局旋转 $R_1$ 依赖“先将 $\gamma$ 融进 $W$ 后，无缩放 $\operatorname{RMSNorm}_0$ 仅依赖 $L_2$ 范数、与正交旋转严格交换”以及残差加法的线性性。但 SwiGLU 逐元素非线性乘积和 RoPE 位置旋转都会破坏线性／旋转交换律，因此 `down_proj` 输入前（$R_4$）与 RoPE 后 $Q/K$（$R_3$）必须保留在线 Hadamard 变换；vLLM 通过 `CompressedTensorsLinearTransformMethod` 拦截 `args.is_online()`，置 `requires_unquantized_input=True` 确保旋转发生在量化之前，再派发到 Tensor Core 加速的 `hadacore_transform`。 |
| **方案选择** | 线上要给 Llama-3 8B／70B 做推理量化提速，什么时候选 SmoothQuant W8A8，什么时候上 QuaRot／SpinQuant，什么时候干脆用 W4A16 或 FP8？ | 若目标硬件仅支持 INT8（如 A100／T4 等无原生 FP8 Tensor Core）且业务是 Prefill 或大 batch Decode（算力受限），W8A8 SmoothQuant 是最稳妥、零额外算子且支持多卡 TP 的首选；若目标是极限显存压缩（W4A4 + 4-bit KV Cache），SmoothQuant 在 4-bit 下无能为力，应采用 QuaRot／SpinQuant（需评估在线 Hadamard 延迟、非 2 幂维度分块与引擎 TP 支持）。若业务是小 batch Decode（带宽受限），W4A16 仅权重量化往往更直接（见下一节 `08.03`）；若有 Hopper／Blackwell GPU，原生 FP8 凭借指数位自带更大动态范围，通常能大幅减轻离群值敏感度（见 `08.04`）。 |
| **排障验证** | 上线一个旋转量化模型后发现吞吐比预期慢了一倍，或者精度突然掉点，你按什么顺序排查？ | **先查吞吐**：① 看在线变换的 `scheme.type` 与维度，确认是否因非 `"hadamard"` 方案或维度非 2 的幂（如 `14336` 未分块）而从 `hadacore_transform` 悄然回退到了稠密 `dispatch_unquantized_gemm()`；② 核查是否开启了静态融合或 `torch.compile` 图断。**再查精度**：① 先把权重与激活的量化误差解耦（分别测 W8A16 vs W16A8 逐层余弦相似度）；② 在量化前关闭低比特截断，校验离线吸收 $\gamma$ 与旋转融合后的 FP16／BF16 等价误差是否接近机器精度（若出现 `> 1e-2` 偏差，常见根因是忘了先吸收 RMSNorm $\gamma$、随机符号乘在 FWHT 之后、或前驱融合算子提前把未旋转激活量化掉了）。 |

## 8. 适用范围与延伸

- **教学简化与未验证部分**：
  1. 本节 CPU 实验使用合成张量与双精度模拟整数 GEMM，验证了数学等价性、波峰因子压降与量化误差趋势；**未在本机执行** CUDA GPU 上的 `cutlass_scaled_mm`／`hadacore_transform` 吞吐微基准，也未运行真实 7B–70B 大模型的 WikiText-2 或下游任务精度评估。
  2. 层归一化讨论以现代 LLM 主流的 RMSNorm 为主；传统 LayerNorm 含均值中心化 $(I - \frac{1}{K}\mathbf{1}\mathbf{1}^\top)$，离线融合时需按 QuaRot 论文方法先将中心化线性算子并入前驱权重，原理一致但细节略繁。
  3. 本节仅覆盖 INT8／INT4 均匀网格下的离群值问题；FP8（E4M3／E5M2）因非均匀指数分布本身具备更宽动态范围，在块级缩放（blockwise scaling）下与离群值的交互将在 `08.04` 展开。
- **延伸阅读与后续章节**：
  - 当业务处于小 batch Decode 显存带宽受限区间、只想压缩权重而保留 FP16 激活时，如何借助激活幅值与二阶曲率保护关键权重通道？见下一节 [08.03 W4A16 仅权重量化：GPTQ 与 AWQ](../03-weight-only-quantization-gptq-awq/README.md)。
  - 后续 `08.04`（FP8 与块级缩放）、`08.05`（量化 GEMM 布局与反量化融合）与 `08.06`（KV Cache 量化与 RoPE 后旋转落地）将把本章从算法闭环到完整推理引擎。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
