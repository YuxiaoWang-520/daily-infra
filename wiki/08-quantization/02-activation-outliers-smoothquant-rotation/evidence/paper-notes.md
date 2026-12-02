# 原始论文阅读与核对笔记

检索与核对日期：`2026-12-02`（Asia/Shanghai）。本文档记录本节涉及的四篇核心论文的定位、公式符号、前提假设及与真实推理引擎（vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b`）实现的对应与差异。出于版权与仓库精简原则，未复制整篇论文 PDF／原文至仓库，仅归档结构化阅读笔记与可定位的公开链接。

---

## 1. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale

- **作者**：Tim Dettmers、Mike Lewis、Younes Belkada、Luke Zettlemoyer
- **发表与版本**：NeurIPS 2022；`arXiv:2208.07339`（v1 提交 `2022-08-15`，v2 修订 `2022-11-10`），[arXiv 摘要页](https://arxiv.org/abs/2208.07339)
- **核对重点**：
  - **涌现离群特征（Emergent Outliers）定义**：激活张量中绝对值 $\ge 6.0$、且在至少 25% 的层与至少 6%（部分摘要口径为 $\ge 5\%$）的序列位置反复出现的特定隐藏维度（feature dimensions）。
  - **6.7B 规模相变**：模型参数量超过约 `6.7B` 后，系统性大离群值会突然扩展到所有 Transformer 层和约 75% 的 token 位置，且高度集中在全网极少数固定通道（例如约 6 个维度、约占激活元素的 `0.1%`）。
  - **混合精度分解（Mixed-Precision Decomposition）**：将矩阵乘拆分为两路——`99.9%` 的常规维度走向量级（vector-wise）INT8 量化矩阵乘，仅把超过阈值 `6.0` 的 `~0.1%` 离群通道切出走 FP16 矩阵乘再相加。
- **工程取舍与与本节关系**：
  - 证实了激活离群值具有**跨 token 固定在少数通道（channel-wise systematic）**的结构规律，而不是孤立的随机噪声——这正是后续 SmoothQuant 能用**逐通道静态缩放向量 $s_j$** 离线缓解问题的物理前提。
  - 代价在于运行时必须动态检测并切分稀疏离群列、回退 FP16 GEMM，导致小 batch 与中等规模模型上推理速度常常**慢于 FP16**，因此工业界在追求 W8A8 吞吐加速时转向了无分支、纯低精度 GEMM 的 SmoothQuant 与旋转变换。

---

## 2. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models

- **作者**：Guangxuan Xiao、Ji Lin、Mickael Seznec、Hao Wu、Julien Demouth、Song Han
- **发表与版本**：ICML 2023；`arXiv:2211.10438`（v1 提交 `2022-11-18`，v7 修订 `2024-03-29`），[arXiv 摘要页](https://arxiv.org/abs/2211.10438)
- **核对重点（Section 3、Equation 4、Table 2）**：
  - **核心恒等变换**：对于行主序线性层 $Y = X W$（$X \in \mathbb{R}^{T \times C_i}, W \in \mathbb{R}^{C_i \times C_o}$），引入正对角矩阵 $\operatorname{diag}(s)$：
    $$Y = \big(X \operatorname{diag}(s)^{-1}\big)\big(\operatorname{diag}(s) W\big) = \hat{X} \hat{W}$$
  - **迁移因子公式（Eq. 4）**：
    $$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}, \quad j = 1, 2, \dots, C_i$$
    其中 $X_j$ 为校准集上第 $j$ 个输入通道的全部激活值，$W_j$ 为权重矩阵中对应第 $j$ 个输入通道的一行（在 PyTorch `nn.Linear` 的 `(C_o, C_i)` 布局下为第 $j$ 列），$\alpha \in [0, 1]$ 为**迁移强度（migration strength）**。
  - **$\alpha$ 的典型取值与权衡**：
    - $\alpha = 0$：不向权重迁移，激活离群值保留；
    - $\alpha = 1$：把所有通道的激活最大值压平到同一水平，但权重对应通道被放大、导致权重量化误差陡增；
    - 论文在 OPT、BLOOM 等模型上默认取 $\alpha = 0.5$ 均衡分摊，在激活离群更极端的 GLM-130B 上提高到 $\alpha = 0.75$。
  - **离线融合（Zero Runtime Overhead）**：对于位于 LayerNorm／RMSNorm 之后的线性层（如 `q/k/v_proj`、`gate/up_proj`），$\operatorname{diag}(s)^{-1}$ 离线吸收进前置归一化层的仿射参数（$\gamma' = \gamma / s$，LayerNorm 另有 $\beta' = \beta / s$），$\operatorname{diag}(s)$ 离线吸收进 $W' = \operatorname{diag}(s) W$，推理阶段**不新增任何算子**。
  - **论文 Table 2 效率档位（O1／O2／O3）**：
    - `SmoothQuant-O1`：权重 per-tensor，激活 per-token 动态量化（精度最高）；
    - `SmoothQuant-O2`：权重 per-tensor，激活 per-tensor 动态量化；
    - `SmoothQuant-O3`：权重 per-tensor，激活 per-tensor 静态量化（离线校准激活 scale，无在线归约开销，速度最快）。
- **与当前 vLLM 实现的对应与差异**：
  - 在 vLLM `CompressedTensorsW8A8Int8`（`compressed_tensors_w8a8_int8.py`）与 `CutlassInt8ScaledMMLinearKernel`（`cutlass.py`）中，SmoothQuant 表现为**离线权重预处理产物**：运行时不执行平滑除法，而是直接以标准 W8A8 INT8 checkpoint 运行；且当前主流工程配置通常采用**权重 per-output-channel（`QuantizationStrategy.CHANNEL`）+ 激活 per-token 动态量化或 per-tensor 静态量化**，比原论文 O1 的 per-tensor 权重粒度更细、对迁移后权重范围变宽的容忍度更高。

---

## 3. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

- **作者**：Saleh Ashkboos、Amirkeivan Mohtashami、Maximilian L. Croci、Bo Li、Pashmina Cameron、Martin Jaggi、Dan Alistarh、Torsten Hoefler、James Hensman
- **发表与版本**：NeurIPS 2024；`arXiv:2404.00456`（v1 提交 `2024-03-30`，v2 修订 `2024-10-29`），[arXiv 摘要页](https://arxiv.org/abs/2404.00456)
- **核对重点（Stage 1a–1d、计算不变性、随机化 Hadamard 变换）**：
  - **为什么 SmoothQuant 不够**：SmoothQuant 只是把离群通道的幅值在激活与权重之间做“此消彼长”的对角搬移；在 4-bit（仅 15 个对称整数级）下，被放大后的权重通道本身就会崩溃，而且 FFN `down_proj` 输入紧跟 SwiGLU 非线性逐元素乘积，既没有前置 Norm 可融合，也常出现难以靠静态通道缩放抹平的尖峰。
  - **计算不变性（Computational Invariance）与 RMSNorm 交换律**：
    - 若 $Q$ 为正交矩阵（$Q^\top Q = Q Q^\top = I$），则 $\|x Q\|_2 = \|x\|_2$。
    - 先将 RMSNorm 的仿射权重 $\operatorname{diag}(\gamma)$ 离线融合进后续线性层权重 $W \leftarrow \operatorname{diag}(\gamma) W$，剩下的无缩放 $\operatorname{RMSNorm}_0(x) = x / \sqrt{\frac{1}{d}\|x\|_2^2 + \epsilon}$ 与任意正交旋转严格满足交换律：$\operatorname{RMSNorm}_0(x Q) = \operatorname{RMSNorm}_0(x) Q$。
    - 残差连接同样是线性加法：$(x + f(x)) Q = x Q + f(x) Q$，因此整个残差流可以始终保持在旋转坐标系中，直到最终 LM Head 输出前才消去。
  - **Stage 1 四步离线／在线改造**：
    - **Stage 1a（残差流全局离线旋转）**：先吸收 RMSNorm $\gamma$，再将随机化 Hadamard 矩阵 $Q$ 离线融合进 Embedding 输出权重、所有注意力与 FFN 输入投影权重（左乘 $Q^\top$）以及输出投影权重（右乘 $Q$）——**推理零额外开销**。
    - **Stage 1b（FFN `down_proj` 在线 Hadamard）**：SwiGLU 破坏线性不变性，因此无法把全局旋转继续推过非线性；QuaRot 在 `down_proj` 输入前插入**在线快速 Hadamard 变换**（$O(d \log d)$），并将对应的逆变换离线融合进 $W_{\text{down}}$。
    - **Stage 1c（Attention Value／Out 旋转）**：对每个 head 的 $V$ 与 $W_o$ 之间引入按 head 或跨 head 结构的 Hadamard 旋转（其中 head 内旋转可离线融合进 $W_v$ 与 $W_o$，跨 head 混合可在 $W_o$ 输入前通过快速变换完成）。
    - **Stage 1d（Key／Query RoPE 后旋转与 KV Cache 量化）**：RoPE 与一般正交旋转不可交换，因此在 RoPE 之后对 $Q, K$ 施加相同的 head 级在线 Hadamard 变换，利用 $(q H)(k H)^\top = q k^\top$ 保持注意力分数不变，同时压平 Key 的离群值以支持 4-bit KV Cache。
  - **为何需要随机符号（Randomized Hadamard）**：确定的 Sylvester Hadamard 矩阵本身包含全 1 行，会把原本均匀的向量 `[1, 1, 1, 1]` 反而聚集成尖峰 `[2, 0, 0, 0]`；乘以随机 Rademacher 符号对角阵 $D = \operatorname{diag}(\pm 1)$ 后再做 FWHT（右乘 $R = D H_d$，即 $(x D) H_d$），可打破输入与特定 Hadamard 行的对齐。

---

## 4. SpinQuant: LLM Quantization with Learned Rotations

- **作者**：Zechun Liu、Changsheng Zhao、Igor Fedorov、Bilge Soran、Dhruv Choudhary、Raghuraman Krishnamoorthi、Vikas Chandra、Yuandong Tian、Tijmen Blankevoort
- **发表与版本**：ICLR 2025；`arXiv:2405.16406`（v1 提交 `2024-05-26`，v4 修订 `2025-02-20`），[arXiv 摘要页](https://arxiv.org/abs/2405.16406)
- **核对重点（$R_1, R_2, R_3, R_4$ 旋转位点与 Cayley SGD）**：
  - **动机**：随机正交／Hadamard 旋转如同“抽签”，在不同随机种子下零样本任务精度可出现显著波动（论文指出随机旋转方差可达约 13 个百分点）。
  - **四个结构旋转位点**：
    - **$R_1$（离线融合）**：残差流全局旋转，可完全吸收进 Embedding 与各层输入／输出权重，推理**零开销**；
    - **$R_2$（离线融合）**：注意力 head 内旋转（$W_v$ 与 $W_o$ 之间），可完全离线合并进权重，推理**零开销**；
    - **$R_3$（在线 Hadamard）**：RoPE 之后的 $Q / K$ 旋转，用于 KV Cache 量化；
    - **$R_4$（在线 Hadamard）**：FFN 非线性（SwiGLU）之后、`down_proj` 之前的在线变换。
  - **Cayley SGD 流形优化**：$R_1, R_2$ 为任意可学习正交矩阵，使用 Cayley 变换在 Stiefel／正交群流形上做梯度更新，保证每一步更新严格满足 $R^\top R = I$ 且无正交漂移；因为 $R_1, R_2$ 全部离线融合，即便变成稠密正交矩阵也不会增加推理延迟，而必须在线执行的 $R_3, R_4$ 仍保持结构化 Hadamard 形式以控制在线算子开销（论文报告整体额外延迟约 8% 量级）。
- **与当前 vLLM 实现的对应与差异**：
  - vLLM `CompressedTensorsLinearTransformMethod`（`transform/linear.py`）与 `HadamardTransform`（`transform/module.py`）把离线旋转视作已完成合并的权重，仅通过 `args.is_online()` 筛选出**在线输入／输出变换**（对应 $R_4$ 等无法离线融合的位点）；
  - 当 `scheme.type == "hadamard"` 时走 `ops.hadacore_transform` CUDA Tensor Core FWHT 算子（要求 `had_size` 为 $\le 2^{15}$ 的 2 的幂且输入为 FP16／BF16，内部已将 $1/\sqrt{2^k}$ 嵌入 MMA 常量）；当在线变换为一般稠密矩阵（如非 Sylvester 随机／学习矩阵）时回退到 `dispatch_unquantized_gemm()`，并在加载后由 `process_weights_after_loading` 一次性除以 $\sqrt{d}$。
  - 在本节核验的 vLLM commit `16463f0f386fe6260fb6c0c037f28f687c8a122b` 中，`HadamardTransform.__init__` 明确限制了 `get_tensor_model_parallel_world_size() > 1` 暂不支持在线变换（直接抛出 `NotImplementedError`），提醒工程师在多卡 TP 部署含在线旋转的量化模型前必须核对引擎支持矩阵。
