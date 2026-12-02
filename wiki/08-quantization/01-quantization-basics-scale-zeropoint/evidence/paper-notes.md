# 原始论文阅读笔记与公式核对

检索与核对时间：`2026-12-02`（`Asia/Shanghai`）。以下笔记全部基于从 arXiv 一手原始 LaTeX 源码（`e-print`）直接核对的章节、公式编号与原文符号，未将论文全文复制到仓库。

## 1. Jacob et al. (2018) — Integer-Arithmetic-Only Inference

- **题名**：*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*
- **作者**：Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko（Google Inc.）
- **版本与日期**：arXiv `1712.05877v1`（首次提交 `2017-12-15`；后发表于 CVPR 2018）
- **官方链接**：<https://arxiv.org/abs/1712.05877>
- **核对范围**：§2 *Quantized Inference*（§2.1 *Quantization scheme*、§2.2 *Integer-arithmetic-only matrix multiplication*、§2.3 *Efficient handling of zero-points*），Eq. (1)–Eq. (10)

### 核心公式与符号

1. **仿射量化映射**（§2.1, Eq. 1）：
   $$r = S(q - Z)$$
   - $r$：实数（浮点值）；
   - $q$：量化后的 $B$-bit 整数（论文主例使用 `uint8`）；
   - $S > 0$：正实数缩放步长（scale）；
   - $Z$：与 $q$ 同类型的整数零点（zero-point），表示实数 $0$ 对应的量化整数。
2. **零点必须精确表示实数 0 的工程动机**（§2.1 原文）：
   卷积与张量边界填充（zero-padding）在神经网络算子中极为普遍；若 $r = 0$ 不能由整数 $Z$ 无误差表示，则每一次 padding 都会凭空引入系统偏移误差。
3. **纯整型矩阵乘与跨项展开**（§2.2 Eq. 2–6；§2.3 Eq. 7–9）：
   设 $r_3 = r_1 r_2$，三者分别用 $(S_1, Z_1)$、$(S_2, Z_2)$、$(S_3, Z_3)$ 量化，内维长度为 $N$：
   $$q_3^{(i,k)} = Z_3 + M \sum_{j=1}^N \left(q_1^{(i,j)} - Z_1\right)\left(q_2^{(j,k)} - Z_2\right), \quad M := \frac{S_1 S_2}{S_3} = 2^{-n} M_0$$
   其中 $M_0 \in [0.5, 1)$ 可定点化为 `int32` 乘法加右移。若直接逐元素减 $Z_1, Z_2$，需要 $2N^3$ 次额外减法且要将 8-bit 操作数提前扩宽到 16-bit。Eq. (7)–(8) 将乘积展开为四项：
   $$q_3^{(i,k)} = Z_3 + M \left( N Z_1 Z_2 - Z_1 a_2^{(k)} - Z_2 \bar{a}_1^{(i)} + \sum_{j=1}^N q_1^{(i,j)} q_2^{(j,k)} \right)$$
   其中 $a_2^{(k)} = \sum_{j=1}^N q_2^{(j,k)}$（权重列和，可离线预计算）、$\bar{a}_1^{(i)} = \sum_{j=1}^N q_1^{(i,j)}$（激活行和，仅需 $O(N^2)$ 加法）。核心乘加仍保持纯 8-bit 乘加累加到 `int32`（Eq. 9–10：`int32 += uint8 * uint8`）。

### 与现代 LLM／PyTorch 实现的差异

- Jacob 等人面向移动端纯整数引擎（TFLite / gemmlowp），采用 per-tensor `uint8` 仿射量化与定点重缩放 $M = 2^{-n} M_0$；
- 现代 GPU 大模型推理中，W4A16 仅权重量化会在寄存器内反量化为 FP16/BF16 计算，W8A8 则常采用权重对称量化（$Z_2 = 0$）配合 FP32 重缩放因子，避免定点移位与激活行和项的额外计算。

---

## 2. Nagel et al. (2021) — A White Paper on Neural Network Quantization

- **题名**：*A White Paper on Neural Network Quantization*
- **作者**：Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort（Qualcomm AI Research）
- **版本与日期**：arXiv `2106.08295v1`（首次提交 `2021-06-15`）
- **官方链接**：<https://arxiv.org/abs/2106.08295>
- **核对范围**：§2 *Quantization fundamentals*（§2.1–§2.3，Eq. 1–8、Eq. 13）与 §3.1 *Quantization range setting*（Eq. 14–16）

### 核心公式与结论

1. **均匀仿射量化与反量化**（§2.2, Eq. 4–7）：
   $$\mathbf{x}_{\text{int}} = \operatorname{clamp}\left(\left\lfloor \frac{\mathbf{x}}{s} \right\rceil + z;\, 0,\, 2^b - 1\right), \quad \hat{\mathbf{x}} = s(\mathbf{x}_{\text{int}} - z)$$
   可表示实数边界为 $q_{\min} = -sz$、$q_{\max} = s(2^b - 1 - z)$。论文明确区分两类误差：
   - **截断误差（clipping error）**：落在 $[q_{\min}, q_{\max}]$ 之外的值被饱和截断；
   - **舍入误差（rounding error）**：落在范围之内的值向最近网格点取整，逐元素误差界在 $[-\frac{1}{2}s, \frac{1}{2}s]$。
   增大 $s$ 会扩大覆盖范围、减小截断误差，但同步放大舍入误差——二者构成截断范围选择的核心权衡。
2. **对称均匀量化**（§2.2 `Symmetric uniform quantization`, Eq. 8a–8c）：
   强制 $z = 0$；无符号网格 $[0, 2^b - 1]$ 适合单尾非负分布（如 ReLU 激活），有符号网格 $[-2^{b-1}, 2^{b-1}-1]$ 适合关于 0 近似对称的分布。
3. **非对称 vs 对称的矩阵乘代价分析**（§2.3 `Symmetric vs. asymmetric quantization`, Eq. 13）：
   $$\hat{W}\hat{x} = s_w s_x W_{\text{int}} x_{\text{int}} - s_w z_w s_x x_{\text{int}} - s_w s_x z_x W_{\text{int}} + s_w z_w s_x z_x$$
   - 第 3 项（$-s_w s_x z_x W_{\text{int}}$）与第 4 项（$+s_w z_w s_x z_x$）只依赖静态权重与量化参数，可在离线合并进偏置（bias folding），几乎零在线开销；
   - 第 2 项（$-s_w z_w s_x x_{\text{int}}$）依赖在线输入 $x_{\text{int}}$，每个推理 batch 都必须实时求激活和；因此工程上普遍采用**权重对称（$z_w = 0$）＋激活非对称（$z_x \neq 0$）**的组合以直接消去数据相关交叉项。
4. **量化粒度与硬件累加约束**（§2.2 `Quantization granularity` & §2.3 `Per-tensor and per-channel quantization`）：
   - 权重按输出通道（per-output-channel）独立设置 $s_w$ 时，缩放因子可提到累加求和号 $\sum_m$ 之外，无需改变内层乘加；
   - 激活按输入通道（per-input-channel）设置 $s_x$ 时，缩放因子落在 $\sum_m$ 内部，无法直接提公因式，需要硬件支持分组累加或先做离线通道重缩放（衔接 `08.02` SmoothQuant）。
5. **范围设置（Range Setting）**（§3.1, Eq. 14–16）：
   - Min-max（Eq. 14–15）：无截断误差，但对离群值极度敏感，低比特下舍入误差急剧放大；
   - MSE 目标（Eq. 16）：$\arg\min_{q_{\min}, q_{\max}} \| V - \hat{V}(q_{\min}, q_{\max}) \|_F^2$，可用网格搜索、黄金分割或解析近似求解；白皮书指出在高比特（8-bit）下 Min-max 与 MSE 接近，但在低比特（如 4-bit）下 MSE 显著优于 Min-max。

---

## 3. 均匀舍入噪声方差 $\Delta^2 / 12$ 的来源与假设界定

经直接检索 `arXiv:2106.08295v1` 全部 LaTeX 源文件确认：Nagel et al. (2021) 明确给出了逐元素舍入误差界 $[-\frac{1}{2}s, \frac{1}{2}s]$，但**并未将 $\Delta^2 / 12$ 写成编号公式**。为避免错误归因，本节正文按基础概率论直接推导该经典高比特均匀量化噪声近似（高率量化理论中自 Bennett 1948 / Gray & Neuhoff 1998 沿用至今）：

若步长为 $\Delta$（即 $s$），且假设：
1. **无截断**：全部输入落在可表示区间 $[q_{\min}, q_{\max}]$ 内；
2. **高率近似（步长远小于分布标准差）**：$\Delta \ll \sigma$，使得落入每个宽度为 $\Delta$ 的量化箱（bin）内的概率密度近乎常数；
3. **连续光滑分布**：不在离散点处出现尖峰或全零稀疏团块；

则单元素舍入误差 $e = \hat{x} - x$ 近似服从 $[-\Delta/2, \Delta/2]$ 上的均匀分布，均值为 $0$，方差为：
$$\operatorname{Var}(e) = \mathbb{E}[e^2] = \frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2} e^2\,de = \left.\frac{e^3}{3\Delta}\right|_{-\Delta/2}^{\Delta/2} = \frac{\Delta^2}{12}$$

**重要边界**：在 INT4 极低比特（网格数仅 15–16 档）、强稀疏张量或存在明显截断时，上述假设不再成立，实测舍入 MSE 会明显偏离 $\Delta^2 / 12$；本节练习二在 CPU 上直接对照了理论 $\Delta^2 / 12$ 与实测舍入 MSE 的偏差。
