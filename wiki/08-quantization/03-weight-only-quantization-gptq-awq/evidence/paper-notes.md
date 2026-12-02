# 原始论文阅读笔记与实现对照

本文档归档本节（`08.03`）核对的两篇核心量化论文以及 Roofline 参考框架的阅读笔记、符号约定、核心推导与工程实现差异。访问与核验日期：`2026-12-02`（`Asia/Shanghai`）。未将受版权限制的论文原文 PDF 全文复制到仓库，仅记录自写笔记与可定位的官方版本索引。

---

## 1. GPTQ（Frantar 等，ICLR 2023）

### 文献定位
- **题名**：*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*
- **作者**：Elias Frantar、Saleh Ashkboos、Torsten Hoefler、Dan Alistarh
- **版本与发布时间**：首次提交 arXiv `2022-10-31`（v1）；ICLR 2023 录用修订版为 v2（`2023-03-22`）
- **官方标识与链接**：`arXiv:2210.17323`（<https://arxiv.org/abs/2210.17323>）
- **实际核对范围**：Section 3（§3.1 Problem Formulation、§3.2 Optimal Brain Quantization、§3.3 Step-by-Step GPTQ、§3.4 Practical Algorithm / Cholesky Reformulation & Algorithm 1）以及 Section 4（实验配置：C4 校准集 128 条 × 2048 tokens、阻尼系数 1%、blocksize $B = 128$）

### 符号与问题定义
考虑一个线性层权重矩阵 $W \in \mathbb{R}^{d_{\text{row}} \times d_{\text{col}}}$ 与校准输入激活矩阵 $X \in \mathbb{R}^{d_{\text{col}} \times N}$（每列对应一个校准 token 的输入特征向量），层的浮点输出为 $Y = W X$。

1. **逐层二次重构目标（Eq. 1）**：
   $$\arg\min_{\hat{W}} \| W X - \hat{W} X \|_2^2$$
   由于 Frobenius 范数平方可按行拆分，每一行 $w_r \in \mathbb{R}^{1 \times d_{\text{col}}}$ 的优化相互解耦，且所有行共享同一个与输入激活相关的 Hessian 矩阵：
   $$H = \frac{\partial^2 \| w_r X - \hat{w}_r X \|_2^2}{\partial w_r^2} = 2 X X^\top \in \mathbb{R}^{d_{\text{col}} \times d_{\text{col}}}$$
   （若在目标中带 $1 / N$ 归一化，则 $H = \frac{2}{N} X X^\top$；因后续更新步长是 $[H^{-1}]_{:, q} / [H^{-1}]_{qq}$ 的比值，常数缩放因子在分子分母间约去。）

2. **OBQ 单列误差补偿公式（§3.2，Eq. 2—3）**：
   设 $F$ 为当前尚未量化的权重列集合，$H_F = 2 X_F X_F^\top$。若选择将列 $q \in F$ 的权重 $w_q$ 量化为 $\operatorname{quant}(w_q)$，为使二次重构损失增量最小，其余未量化列 $F$ 的最优补偿更新量为：
   $$\delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}} (H_F^{-1})_{:, q}$$
   对应的最小损失增量为 $\frac{(w_q - \operatorname{quant}(w_q))^2}{2 [H_F^{-1}]_{qq}}$。随后通过高斯消去（Schur 补）从 $H_F^{-1}$ 中移除行／列 $q$：
   $$H_{-q}^{-1} = \left( H_F^{-1} - \frac{1}{[H_F^{-1}]_{qq}} (H_F^{-1})_{:, q} (H_F^{-1})_{q, :} \right)_{-q}$$

3. **GPTQ 的三项关键工程化突破（§3.3—3.4，Algorithm 1）**：
   - **任意固定顺序（Arbitrary Order Insight）**：当矩阵维度较大（例如 $d_{\text{col}} \ge 4096$）时，逐行贪心挑选最小损失列（OBQ）与所有行共享同一固定列顺序相比精度差距极小，却让所有行可以共享同一份逆 Hessian，复杂度从 $O(d_{\text{row}} \cdot d_{\text{col}}^3)$ 降至 $O(\max\{d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3\})$。
   - **延迟分块更新（Lazy Batch Updates）**：按列块大小 $B$（默认 $B = 128$）把单列向量更新攒成块误差矩阵 $E \in \mathbb{R}^{d_{\text{row}} \times B}$，块内仅更新当前 $B$ 列，块末再用一次 GEMM 批量更新右侧所有剩余列 $W_{:, (i+B):} \leftarrow W_{:, (i+B):} - E \cdot [H^{-1}]_{i:(i+B), (i+B):}$，极大提升校准阶段 GPU 计算密度。
   - **Cholesky 预分解与对角阻尼（Cholesky Reformulation）**：有限校准样本下 $2 X X^\top$ 常出现病态或奇异。论文在求逆前向对角线添加阻尼项 $\lambda = 0.01 \cdot \frac{1}{d_{\text{col}}} \operatorname{tr}(H)$（即对角均值 1%，对应 $H_{\text{damped}} = H + \lambda I$）。将 $H_{\text{damped}}^{-1}$ 做 Cholesky 分解取上三角因子 $U = \operatorname{Cholesky}(H_{\text{damped}}^{-1})^\top$（满足 $U^\top U = H_{\text{damped}}^{-1}$），可严格证明每一步 Schur 补后的剩余逆 Hessian 恰好就是右下角子矩阵的 $U_{j:, j:}^\top U_{j:, j:}$，因此 $\frac{[P^{(j)}]_{j, k}}{[P^{(j)}]_{jj}} = \frac{U_{jk}}{U_{jj}}$，免去了反复原地减法带来的数值累积误差与负对角崩溃。

### 论文与当前工程实现的差异
1. **`act-order`（`desc_act`）与 `static_groups`**：原论文标准 Algorithm 1 按原始列顺序处理；后续官方实现及 AutoGPTQ／GPTQModel 引入 `desc_act=True`（按 $\operatorname{diag}(H)$ 降序先量化大激活列），这会打破原始连续 group 边界并产生 `g_idx` 映射表。
2. **vLLM 当前主分支（`16463f0f386fe6260fb6c0c037f28f687c8a122b`）的明确限制**：
   - 在 `vllm/model_executor/layers/quantization/utils/gptq_utils.py`（L23—L50）中，`normalize_and_validate_gptq_desc_act` 对 `desc_act=True` 且 `group_size != -1` 直接抛出 `ValueError`，要求使用 `desc_act=False` 或静态激活排序（`static_groups=True`，提前在原始连续分块上固定 scale／zero-point，推理时不需要 `g_idx`）。
   - `QuantizationConfig.get_checkpoint_weight_mapper()`（`base_config.py` L266—L271）在加载 checkpoint 时直接丢弃 `.g_idx` 权重。
   - `AutoGPTQConfig.TYPE_MAP`（`auto_gptq.py` L108—L111）仅接受对称量化 `(4, True): uint4b8` 与 `(8, True): uint8b128`，且 `AutoGPTQLinearMethod` 对 Marlin 传入 `zero_points=False`，这与论文中同时讨论的非对称 INT4 存在明显范围差异。

---

## 2. AWQ（Lin 等，MLSys 2024 Best Paper）

### 文献定位
- **题名**：*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*（不同版本副标题微调含 *On-Device*）
- **作者**：Ji Lin、Jiaming Tang、Haotian Tang、Shang Yang、Xingyu Dang、Song Han（MIT HAN Lab）
- **版本与发布时间**：首次提交 arXiv `2023-06-01`（v1）；MLSys 2024 获 Best Paper Award；最新 arXiv 修订为 v6（`2026-04-25`）
- **官方标识与链接**：`arXiv:2306.00978`（<https://arxiv.org/abs/2306.00978>）
- **实际核对范围**：Section 3（§3.1 Improving LLM Quantization by Preserving 1% Salient Weights、§3.2 Protecting Salient Weights by Activation-aware Scaling，Eq. 1—5，误差比值推导与 $\alpha$ 网格搜索）、Section 4（TinyChat W4A16 融合反量化与量化实验配置：`grid size = 20`、`group_size = 128`）

### 符号与核心推导
考虑一组包含权重 $w$ 的量化分块（例如沿输入通道每 128 个元素共享一组量化步长 $\Delta$），以对称均匀量化为例（非对称同理，仅增加零点平移）：
$$Q(w) = \Delta \cdot \operatorname{Round}\!\left(\frac{w}{\Delta}\right), \qquad \Delta = \frac{\max(|w_{\text{group}}|)}{2^{N-1}}$$

1. **未缩放时的单通道输出量化误差（Eq. 1）**：
   $$\operatorname{Err}(Q(w) x) = \Delta \cdot \operatorname{RoundErr}\!\left(\frac{w}{\Delta}\right) \cdot x$$
   其中 $\operatorname{RoundErr}(u) = \operatorname{Round}(u) - u \in [-0.5, 0.5]$，近似均匀分布，期望幅值约 $0.25$。这直接解释了为什么**显著权重（salient weights）必须由输入激活幅值 $|x|$ 而非权重自身幅值 $|w|$ 决定**：即使某通道的权重数值普通，只要对应的输入激活 $|x|$ 极大，同样的量化步长 $\Delta$ 也会被 $|x|$ 成倍放大成巨大的输出误差。论文实验观察到，仅保护按激活幅值排序前 $0.1\%$—$1\%$ 的通道，就能消除绝大部分困惑度劣化。

2. **避免混合精度硬件灾难的等价通道缩放（Eq. 2）**：
   若把这 $1\%$ 通道单独留在 FP16，会破坏矩阵访存规则性与 SIMD／Tensor Core 对齐。AWQ 引入逐输入通道缩放因子 $s > 1$，将线性计算等价改写为：
   $$y = w x = (w \cdot s) \cdot (s^{-1} \cdot x)$$
   缩放后对该组重新计算步长 $\Delta'$，输出误差变为：
   $$\operatorname{Err}\!\left(Q(w \cdot s) \cdot \frac{x}{s}\right) = \Delta' \cdot \operatorname{RoundErr}\!\left(\frac{w \cdot s}{\Delta'}\right) \cdot \frac{x}{s}$$
   对比未缩放误差，其误差幅值之比约为：
   $$\frac{\text{缩放后误差}}{\text{缩放前误差}} \approx \frac{\Delta'}{\Delta} \cdot \frac{1}{s}$$
   **核心成立条件与天花板**：
   - 当只有极少数（约 $1\%$）显著通道被放大 $s > 1$ 时，组内其余 $99\%$ 权重不变，只要放大后的显著权重未显著推高该组的最大绝对值，$\Delta' \approx \Delta$，则显著通道的相对量化误差直接缩小为原来的 $1/s$；
   - **但 $s$ 不能无限大**：一旦 $s$ 大到令显著权重反超成为组内最大元素，就会把整个 group 的步长 $\Delta'$ 拉大（$\Delta' \propto s$），此时虽然显著通道自身误差趋于平稳，但**同组其余非显著通道的误差却被 $\Delta' / \Delta$ 等比例放大**。

3. **单参数网格搜索与权重截断（Eq. 3—5）**：
   为平衡“保护显著通道”与“不撑爆同组步长 $\Delta'$”，AWQ 不做梯度反传或二阶权重重构，而是把缩放向量参数化为通道平均激活幅值 $s_X = \mathbb{E}[|X|]$ 的幂次：
   $$s = s_X^{\alpha}, \qquad \alpha^* = \arg\min_{\alpha \in [0, 1]} \left\| W X - Q\!\left(W \operatorname{diag}(s_X^\alpha)\right) \operatorname{diag}(s_X^\alpha)^{-1} X \right\|_2^2$$
   论文在区间 $[0, 1]$ 上采用 `grid_size = 20` 的一维网格搜索即可稳定求解 $\alpha^*$；随后还可叠加组级权重截断（weight clipping）微调 $\Delta'$ 以进一步权衡截断误差与舍入误差。

4. **离线缩放吸收（Scale Folding）**：
   推理前，$s^{-1}$ 可合并进前一层 RMSNorm／LayerNorm 的仿射权重或前一层线性投影的输出权重中，因此推理时线性层只需存储常规连续排布的 W4A16 权重、scale 与 zero-point，**既没有混合精度分支，也没有 GPTQ 动态 `desc_act` 带来的 `g_idx` 查表**。

### 论文与当前 vLLM 实现对照
- 在 vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b` 的 `auto_awq.py` 中，AWQ checkpoint 沿输出维 `packed_dim=1` 打包，且使用交错位序 `_REVERSE_AWQ_PACK_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]`（源自原始 AWQ／TinyChat 的 SIMD 解包优化）。
- 当走默认 CUDA Marlin 路径（`AutoAWQMarlinLinearMethod`）时，加载后会在 `process_weights_after_loading` 中调用 `_convert_awq_to_standard_format` 将其还原为标准位序并沿输入维 `packed_dim=0` 重新打包，从而与 GPTQ 共享同一套 `MarlinLinearKernel`。
- 当回退到非 Marlin 路径（`AutoAWQLinearMethod.apply` L901—L909）时，代码显式设置了 `FP16_MATMUL_HEURISTIC_CONDITION = x.shape[:-1].numel() >= 256`：当 token 数达到 256 以上时直接先 `ops.awq_dequantize` 反量化到 FP16 再调 `torch.matmul`，印证了 W4A16 在大 batch 算力受限区失去带宽优势的 Roofline 规律。

---

## 3. Roofline 理论分析口径说明

本节对 W4A16 加速边界的建模延用前置小节 [02.01](../../../02-gpu-and-kernels/01-roofline-basics/README.md) 引用的经典 Roofline 模型（Samuel Williams 等，*Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*，UC Berkeley Technical Report `UCB/EECS-2008-134`，2008，Section 3 & Figure 1）。本节所有带宽时间、算力时间、拐点 batch 与理论加速比均明确标为**理想 Roofline 模型估算**，不将其等同于未测量的真实 GPU kernel 实测成绩。
