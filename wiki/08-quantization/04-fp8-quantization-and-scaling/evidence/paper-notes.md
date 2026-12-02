# 论文阅读笔记：FP8 格式规范、延迟缩放与细粒度块级缩放

检索与整理日期：`2026-12-02`（`Asia/Shanghai`）。以下笔记记录本节实际核对的两篇核心原始文献，明确区分论文定义、实验结论与当前开源实现之间的对应与差异。原文不整篇复制到仓库，读者可按 arXiv 链接定位原始章节与图表。

## 1. Micikevicius 等（2022）：FP8 Formats for Deep Learning

- **题名**：*FP8 Formats for Deep Learning*
- **作者**：Paulius Micikevicius、Dušan Stošić、Neil Burgess、Marius Cornea、Pradeep Dubey、Richard Grisenthwaite、Sangwon Ha、Alexander Heinecke、Patrick Judd、John Kamalu、Naveen Mellempudi、Stuart Oberman、Mohammad Shoeybi、Michael Siu、Hao Wu（NVIDIA、Arm、Intel 联合提出）
- **发布与修订日期**：首次提交 `2022-09-12`（v1），修订于 `2022-09-29`（v2）
- **arXiv ID 与链接**：`arXiv:2209.05433`（[摘要页](https://arxiv.org/abs/2209.05433)）
- **实际核对范围**：Section 2（FP8 二进制编码与格式选择原则）、Table 1（E4M3／E5M2 详细位宽与极值规范）、Delayed Scaling 延迟缩放机制与 `amax` 历史队列设计、Section 4（涵盖 CNN、RNN 及最大 175B 参数 Transformer 的训练与推理 PTQ 实验总结）。

### 核心格式规范（对应论文 Table 1）

论文提出两种互补的 8-bit 浮点交换格式（$S.E.M$ 记法，$S=1$ 为符号位，$E$ 为指数位，$M$ 为尾数位）：

1. **E4M3（`1-4-3`，指数偏置 $\text{bias} = 7$）**
   - 最小正次正规数（$e=0, m=1$）：$2^{1-7} \times 2^{-3} = 2^{-9} = 0.001953125$。
   - 最小正正规数（$e=1, m=0$）：$2^{1-7} = 2^{-6} = 0.015625$。
   - **关键非 IEEE 扩展**：E4M3 **不表示 $\pm\infty$**，仅将全 1 编码 `S.1111.111`（`0x7F`、`0xFF`）保留为 NaN。由此把原本整段留给无穷／NaN 的 $e=15$ 区间释放出 7 个正规数（$256, 288, 320, 352, 384, 416, 448$），最大有限值达到 $(1 + 6/8) \times 2^{15-7} = 448$（若按标准 IEEE 规则保留 $e=15$，上限仅为 $1.875 \times 2^7 = 240$）。
   - 用途：3 位尾数提供更高的相对精度（每档指数内 8 个刻度），用于前向激活与权重。
2. **E5M2（`1-5-2`，指数偏置 $\text{bias} = 15$）**
   - 最小正次正规数（$e=0, m=1$）：$2^{1-15} \times 2^{-2} = 2^{-16} \approx 1.5259 \times 10^{-5}$。
   - 最小正正规数（$e=1, m=0$）：$2^{1-15} = 2^{-14} \approx 6.1035 \times 10^{-5}$。
   - 遵循 IEEE 754 约定：`S.11111.00`（`0x7C`、`0xFC`）表示 $\pm\infty$，`S.11111.{01,10,11}`（`0x7D..0x7F`、`0xFD..0xFF`）表示 NaN；最大有限值为 $(1 + 3/4) \times 2^{30-15} = 57344$（与 FP16 的指数范围一致，截断尾数即可无转换开销互转）。
   - 用途：动态范围宽达约 $3.76 \times 10^9$ 倍，适合跨数量级变化剧烈的反向梯度。

### 延迟缩放（Delayed Scaling）与混合格式训练

- **为何仍需缩放**：即便 E4M3 具有指数位，其有效范围 $[2^{-9}, 448]$ 仍远窄于 FP32／BF16，激活离群值容易上溢、细小梯度容易下溢到 0。
- **核心取舍**：若在每次量化前对整张大张量做在线 `amax` 规约，会引入额外的 HBM 整张量读写与同步停顿。论文采用 **Delayed Scaling**：每个待量化张量维护一个历史绝对值最大队列（`amax_history`），**本步量化沿用历史窗口算出的缩放因子**，同时在融合写出或量化算子中顺带统计本步真实 `amax`，留待下一步更新 `scale`。
- **论文 vs 实现细节差异**：
  - 论文定义了 E4M3 的“无无穷”有限值编码规范，但在将超出 `448` 的值转为 E4M3 时，不同实现分为**饱和截断**（`satfinite`，如 PyTorch `torch.float8_e4m3fn` 与 Hopper 硬件饱和转换，将 `> 448` 截断为 `±448`）与**非饱和转 NaN**；且 `torch.float8_e4m3fn` 对 `±inf` 也会饱和为 `±448`（本机 PyTorch `2.15.0` CPU 已实测）。
  - TransformerEngine 在延迟缩放中引入了可配置的 `margin`（`scaled_max = fp8_max * 2^(-margin)`）、`amax_compute_algo`（`max` 或 `most_recent`）及跨分布式通信组的 `reduce_amax` 同步。

---

## 2. DeepSeek-AI（2024／2025）：DeepSeek-V3 Technical Report

- **题名**：*DeepSeek-V3 Technical Report*
- **作者**：DeepSeek-AI 等
- **发布与修订日期**：首次提交 `2024-12-27`（v1），修订于 `2025-02-18`（v2）
- **arXiv ID 与链接**：`arXiv:2412.19437`（[摘要页](https://arxiv.org/abs/2412.19437)）
- **实际核对范围**：Section 3.3（FP8 Training）、Section 3.3.1（Mixed Precision Framework 与 Figure 6：Linear 三次 GEMM 的 Fprop／Dgrad／Wgrad 与高精度保留算子）、Section 3.3.2（Improved Precision from Quantization and Multiplication 与 Figure 7：细粒度 `1×128`／`128×128` 量化与高精度 CUDA Core 累加提升）。

### 论文核心工程发现与方法（对应 Section 3.3.1—3.3.2、Figure 6—7）

1. **全张量延迟缩放的失效点**：在超大规模 MoE 模型中，激活存在显著的局部离群值；按整个张量共享一个缩放因子（per-tensor scaling）会导致绝大多数正常元素被压进极小的尾数刻度甚至下溢归零，而延迟缩放又无法及时响应突发尖峰。
2. **细粒度在线分块量化（Fine-Grained Quantization，Figure 7a）**：
   - 激活采用 **tile-wise `1×128`**（每个 token 内按 128 个连续通道为一组独立计算当前最大绝对值与缩放因子）。
   - 权重采用 **block-wise `128×128`**（沿输出通道与输入通道各 128 维切块，每块一个缩放因子）。
   - 因为局部离群值被隔离在单个 128 通道块内，不再需要牺牲尾数精度去换 E5M2 的宽动态范围，DeepSeek-V3 在前向与反向 GEMM 中**统一采用 E4M3**，并改用**在线实时缩放**而非历史延迟缩放。
3. **Hopper Tensor Core 低位宽内部累加瓶颈与精度提升（Figure 7b）**：
   - 论文通过实验指出：Hopper 架构（如 H800）的 FP8 `WGMMA` 指令虽然对外写回 FP32 累加器，但硬件内部累加实际仅保留约 **14 位有效精度**（相当于截断了低位尾数）。当内积维度 $K$ 较大（例如 $K=4096$）时，低精度内部累加会引发最高接近 **2%** 的相对误差。
   - **解法**：将沿 $K$ 维的矩阵乘按间隔 $N_C = 128$ 个元素切分（每条 FP8 WGMMA 处理 $K=32$，故 $N_C = 128$ 恰好对应 **4 条 WGMMA 指令**）。每完成 128 维内积后，将 Tensor Core 的部分和提升（promote）到 **CUDA Core 的 FP32 寄存器**中，同时顺手乘上该块的激活与权重缩放因子 $s_A \cdot s_W$ 并做真正的全精度 FP32 累加。
   - **硬件流水掩盖**：单 warpgroup 的 WGMMA 发射率虽然因 CUDA Core 提升而受限，但 Hopper 上可用双 warpgroup 重叠执行（一个做 MMA，另一个做 CUDA Core FP32 缩放累加），从而维持高利用率；最终相比 BF16 基线的相对训练损失误差控制在 **0.25% 以内**。
4. **敏感模块保留高精度（Figure 6）**：Embedding、输出头（LM Head）、MoE 门控路由（Gating）、归一化层（RMSNorm）与 Attention 仍保留 BF16／FP32，只把占算力主体的 Linear GEMM（Fprop／Dgrad／Wgrad）下沉到 FP8。

### 论文与当前开源实现的对应及差异

- **TransformerEngine `Float8BlockScaling`**：默认采用 `x_block_scaling_dim=1`、`w_block_scaling_dim=2`、`grad_block_scaling_dim=1`、默认 `Format.E4M3`，且在 `__post_init__` 强制要求 `use_split_accumulator=True`；默认使用 2 的幂次缩放（`power_2_scale=True`），仅在 Hopper 上允许环境变量 `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` 放宽为任意 FP32 缩放因子。
- **vLLM `Fp8LinearMethod` 与 `per_token_group_quant.cu`**：推理加载 DeepSeek-V3 风格检查点时，`weight_block_size=[128, 128]` 对应静态 `weight_scale_inv` 参数（仅允许 `activation_scheme="dynamic"`），激活通过 `kFp8Dynamic128Sym` 走 `1×128` 在线分组量化，并在共享内存中缓存每组输入避免二次 HBM 读取；支持可选 `SCALE_UE8M0` 将缩放因子向上取整到 2 的幂次；Hopper 后端通过 CUTLASS 3.x `Sm90BlockwiseScaleConfig` 或 DeepGEMM 在每个 $K=128$ 分块执行块级缩放累加。
- **本篇实验边界**：本机无 Hopper GPU，未执行真实 `WGMMA` 硬件吞吐或 14-bit 内部微架构测量；CPU 练习二聚焦于验证块级缩放的数学恒等式、突发离群值下的截断／下溢行为，以及“每 128 维提升到 FP32 累加”与“低尾数位宽模拟累加”的数值误差趋势对照。
