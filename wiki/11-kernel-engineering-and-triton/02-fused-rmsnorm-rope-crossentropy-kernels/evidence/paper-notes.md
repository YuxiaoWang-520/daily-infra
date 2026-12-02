# 论文阅读笔记（第 11.02 节）

本笔记记录支撑第 11.02 节“非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）融合设计”的五篇一手原始论文。所有原文版权归原作者所有，本仓库仅保存公式对应、假设拆解与工程实现差异对照，不附带完整 PDF 拷贝。检索与核验时间：`2026-12-02T17:24:00+08:00`。

---

## 1. Root Mean Square Layer Normalization（RMSNorm）

- **题名**：Root Mean Square Layer Normalization
- **作者**：Biao Zhang, Rico Sennrich
- **发布日期与版本**：2019-10-16（arXiv:1910.07467，NeurIPS 2019）
- **链接**：`https://arxiv.org/abs/1910.07467`
- **访问日期**：`2026-12-02`
- **核对章节与公式**：Section 3，Eq. (4)（前向公式）、Section 3.2（与 LayerNorm 重心平移不变性对比）

### 核心数学定义与符号

给定单 token 隐藏状态向量 $x \in \mathbb{R}^{D}$、可学习缩放权重 $w \in \mathbb{R}^{D}$ 与数值稳定项 $\epsilon > 0$（LLM 中常见 $10^{-6}$ 或 $10^{-5}$）：

$$\mathrm{RMS}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon}, \qquad \mathrm{rstd} = \frac{1}{\mathrm{RMS}(x)}, \qquad \hat{x} = x \cdot \mathrm{rstd}, \qquad y = \hat{x} \odot w$$

- 相比 LayerNorm，RMSNorm 去掉了均值中心化 $\mu = \frac{1}{D}\sum x_i$ 和偏置项 $b$，只保留缩放不变性（re-scaling invariance）。
- 反向传播中，若上游梯度为 $g_y = \frac{\partial \mathcal{L}}{\partial y}$，令 $m = g_y \odot w$，则：
  $$\frac{\partial \mathcal{L}}{\partial x} = \mathrm{rstd} \cdot \left(m - \hat{x} \cdot \frac{1}{D}\sum_{j=1}^{D} (m_j \hat{x}_j)\right), \qquad \frac{\partial \mathcal{L}}{\partial w} = \sum_{t=1}^{N} g_{y,t} \odot \hat{x}_t$$
  与 Triton 官方 `05-layer-norm.py` 中 LayerNorm 反向公式对比，RMSNorm 少了一个均值项 $c_2 = \frac{1}{D}\sum m_j$，仅需保存每行 1 个 FP32 标量 `rstd`（不再需要保存 `mean`）。

### 论文与当前工程实现的差异

1. **残差融合（Residual + RMSNorm）**：原始论文只讨论独立 RMSNorm；现代 Transformer（Llama、Qwen、vLLM `fused_add_rms_norm`）普遍把前一层残差相加 $s = x + r$ 与 $\mathrm{RMSNorm}(s)$ 融进同一个 kernel，避免把 $[N, D]$ 的残差和先写回 HBM 再读出。
2. **混合精度规约与权重乘法顺序**：论文公式以实数给出；工程实现（如 vLLM `vllm/ir/ops/layernorm.py` 与 `vllm/kernels/triton/fused_pre_fc_norms.py`）必须在寄存器中把 BF16／FP16 升到 FP32 计算平方和与 `rsqrt`，否则大维度（如 $D = 4096\text{–}8192$）平方和极易溢出或严重舍入。此外，Standard RMSNorm（Llama／Qwen）常见 `(x * rstd).to(dtype) * w` 或全 FP32 乘 `w` 后转回低精度，而 Gemma 变体使用 `(1 + w)`（见 vLLM `GemmaRMSNorm`）。

---

## 2. RoFormer: Enhanced Transformer with Rotary Position Embedding（RoPE）

- **题名**：RoFormer: Enhanced Transformer with Rotary Position Embedding
- **作者**：Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu
- **发布日期与版本**：2021-04-20（arXiv:2104.09864，Neurocomputing 2024）
- **链接**：`https://arxiv.org/abs/2104.09864`
- **访问日期**：`2026-12-02`
- **核对章节与公式**：Section 3.2.2，Eq. (15)（块对角旋转矩阵 $R_{\Theta, m}^d$）与 Eq. (34)（高效逐元素形式）

### 核心数学定义与符号

对位置索引 $m \in \{0, 1, \dots, S-1\}$ 与旋转维度 $d_{\text{rot}}$（偶数），频率角定义为：

$$\theta_k = \text{base}^{-2k / d_{\text{rot}}}, \qquad k \in \left\{0, 1, \dots, \frac{d_{\text{rot}}}{2} - 1\right\}$$

将每个二维配对 $(u_k, v_k)$ 绕原点旋转角度 $\phi_{m,k} = m \theta_k$：

$$\begin{bmatrix} u'_k \\ v'_k \end{bmatrix} = \begin{bmatrix} \cos\phi_{m,k} & -\sin\phi_{m,k} \\ \sin\phi_{m,k} & \cos\phi_{m,k} \end{bmatrix} \begin{bmatrix} u_k \\ v_k \end{bmatrix} = \begin{bmatrix} u_k \cos\phi_{m,k} - v_k \sin\phi_{m,k} \\ v_k \cos\phi_{m,k} + u_k \sin\phi_{m,k} \end{bmatrix}$$

因为 $R(\phi)$ 是正交矩阵（$R(\phi)^\top = R(-\phi)$），所以反向传播无需额外求逆或保存中间激活，只需对上游梯度应用 $-\sin\phi$ 的转置旋转：

$$\begin{bmatrix} g_{u_k} \\ g_{v_k} \end{bmatrix} = \begin{bmatrix} \cos\phi_{m,k} & \sin\phi_{m,k} \\ -\sin\phi_{m,k} & \cos\phi_{m,k} \end{bmatrix} \begin{bmatrix} g_{u'_k} \\ g_{v'_k} \end{bmatrix}$$

### 论文与当前工程实现的差异

1. **两种等价的配对布局（Interleaved vs NeoX Split-Half）**：论文 Eq. (15)/(34) 使用相邻奇偶配对 $(x_{2k}, x_{2k+1})$，即 **GPT-J／Interleaved** 布局；而 GPT-NeoX、Llama、Qwen 与 HuggingFace Transformers 默认采用前半与后半配对 $(x_k, x_{k + d_{\text{rot}}/2})$，即 **NeoX／Split-Half** 布局（vLLM `RotaryEmbeddingBase` 中通过 `is_neox_style=True/False` 区分）。两种布局在数学上仅差通道置换，但在 GPU 访存上 NeoX 布局的两半各自连续，更容易生成连续向量化 `tl.load`／`tl.store`，避免 stride-2 的跨步读写。
2. **预计算 `cos_sin_cache` 与 Q+K 联合原地融合**：生产框架（如 vLLM `RotaryEmbedding.forward_cuda`）不在前向实时调用 `cos`/`sin`，而是查预计算的 `cos_sin_cache`（形状 `[max_pos, rotary_dim]`），并在单个 kernel 中同时原地（in-place）旋转 Query 与 Key（含 GQA 下 `num_q_heads != num_kv_heads`），把非融合实现中的多次切分、拼接与中间张量落盘全部消除。

---

## 3. Online Normalizer Calculation for Softmax（Online Softmax / Online LogSumExp）

- **题名**：Online normalizer calculation for softmax
- **作者**：Maxim Milakov, Natalia Gimelshein
- **发布日期与版本**：2018-05-08（arXiv:1805.02867）
- **链接**：`https://arxiv.org/abs/1805.02867`
- **访问日期**：`2026-12-02`
- **核对章节与公式**：Section 3，Algorithm 3（Online Softmax 递推）与分块合并恒等式

### 核心数学定义与符号

传统数值稳定 Softmax 需要三遍扫描（求最大值 $m$、求指数和 $l = \sum e^{z_j - m}$、写归一化结果），哪怕在线化到两遍也需要对整行先读一次。Milakov & Gimelshein 证明只需维护滚动最大值 $m$ 和重缩放后的指数和 $l$，即可按任意词表分块 $B_1, B_2, \dots, B_K$ 单遍完成 LogSumExp 规约：

设上一块结束时状态为 $(m_{\text{old}}, l_{\text{old}})$，当前词表块 $B_b$ 的 logits 局部最大值为 $m_b = \max_{j \in B_b} z_j$，则更新规则为：

$$m_{\text{new}} = \max(m_{\text{old}}, m_b), \qquad l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in B_b} e^{z_j - m_{\text{new}}}$$

所有词表块遍历完毕后，整行精确的 LogSumExp 为 $\mathrm{LSE} = m_{\text{final}} + \ln(l_{\text{final}})$，且该二元组 $(m, l)$ 满足结合律，可跨多个 CTA 或跨 Tensor Parallel Rank 做树形归约（正是 veRL `efficient_entropy_triton_kernel_epilogue` 和 `efficient_entropy_triton_kernel_epilogue_tp` 所用的公式）。

### 论文与当前工程实现的差异

- 原论文针对单一 Softmax 向量；在 Fused Linear Cross-Entropy 中，logits 块 $Z_b = H_c W_b^\top$ 甚至不从 HBM 读取，而是直接由矩阵乘法在 SRAM／寄存器里“即时生产、即时在线归约、即时丢弃”，将 HBM 读写的对象从 $O(NV)$ 降为 $O(ND + VD)$。

---

## 4. Liger Kernel: Efficient Triton Kernels for LLM Training

- **题名**：Liger Kernel: Efficient Triton Kernels for LLM Training
- **作者**：Pin-Lun (Byron) Hsu, Yun Dai, Vignesh Kothapalli, Qingquan Song, Shao Tang, Siyu Zhu, Steven Shimizu, Shivam Sahni, Haowen Ning, Yanning Chen
- **发布日期与版本**：2024-10-14（arXiv:2410.10989）
- **链接**：`https://arxiv.org/abs/2410.10989`
- **访问日期**：`2026-12-02`
- **核对章节与机制**：Section 3（RMSNorm、RoPE、FusedLinearCrossEntropy 融合设计：token 维度分块 `chunk_size` 与原地梯度覆写策略）

### 核心机制与工程对照

1. **Token 分块（Chunking along $N = B \cdot S$）**：对于线性头 + Cross-Entropy，Liger Kernel 将 $N$ 个 token 按 `chunk_size`（例如 $1024$ 或 $\text{ceil}(N / \lceil V / D \rceil)$）切块，每次仅在 HBM 中生成 `[chunk_size, V]` 的局部 logits，紧接着用 Triton fused cross-entropy 原地（in-place）将局部 logits 覆写为 `d_logits` 并立即做反向矩阵乘累加 `d_hidden` 与 `d_weight`，然后释放该块。
2. **与双维分块／完全不落盘方案的区别**：Liger 的 token 分块大幅削减峰值显存（从 $[N, V]$ 降到 `[chunk_size, V]`，再消除前向+反向双份缓冲），且复用高吞吐 cuBLAS GEMM；但每块内部仍会短暂落盘 `[chunk_size, V]`。下文 Cut Cross-Entropy 与 veRL 的 Triton 融合实现则进一步沿词表维 $V$ 做分块与在线归约。

---

## 5. Cut Your Losses in Large-Vocabulary Language Models（Cut Cross-Entropy, CCE）

- **题名**：Cut Your Losses in Large-Vocabulary Language Models
- **作者**：Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl
- **发布日期与版本**：2024-11-13（arXiv:2411.09009）
- **链接**：`https://arxiv.org/abs/2411.09009`
- **访问日期**：`2026-12-02`
- **核对章节与机制**：Section 3（CCE 前向仅索引目标 logit + 分块在线 LSE，反向重算分块 logits + 梯度过滤与矩阵乘累加）

### 核心机制与与 veRL 实现的对照

1. **彻底消除 $[N, V]$ Logits 显存墙**：前向仅在 SRAM 中按 `(B_M, B_N)` 分块计算 $H W^\top$，只写回每个 token 对应的 1 个标量 $\mathrm{LSE}_i$ 与目标类别 logit $z_{i, y_i}$，显存占用从 $O(NV)$ 骤降至 $O(N)$。
2. **反向以重算换显存（Activation Recomputation in SRAM）**：反向再次按块计算 $z = H_m W_n^\top$，利用前向保存的 $\mathrm{LSE}_i$（或 $(m_i, l_i)$）即时还原概率 $p_{ij} = \exp(z_{ij} - \mathrm{LSE}_i)$ 并得到 $g_{ij} = \frac{\partial \mathcal{L}}{\partial z_{ij}}$，随后立即累加到 $dH$ 与 $dW$。
3. **与 veRL `lce_cuda.py` 的具体工程取舍**：veRL 同时实现了全融合零落盘反向（`BackwardEnum._Total_Fuse_MN`，使用 `tl.atomic_add` 累加 FP32 `d_hidden`/`d_weight`）与默认启用的词表切块混合反向（`BackwardEnum._Split_Dlogits_N`，`vocab_per_split = 9504`，用 Triton 生成 BF16 切片 `_d_logits` 后交给 cuBLAS `torch.addmm(..., out_dtype=torch.float32)` 与 `torch.matmul`）。这体现了真实 GPU 工程中“零中间显存 + 原子加争用”与“少量受控切块缓冲 + 满速 cuBLAS Tensor Core”之间的务实权衡。
