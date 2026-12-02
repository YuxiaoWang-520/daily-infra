# 论文与官方文档阅读笔记

本文件归档第 `11.04` 节《自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？》涉及的核心论文、教材章节与 NVIDIA 官方分析指南的阅读笔记。因版权与仓库体积约束，不保存原始书籍／论文 PDF，保留可定位 DOI 与官方 URL。检索与核验日期：`2026-12-02`。

---

## 1. Williams, Waterman & Patterson (2009) — Roofline 模型

- **完整引用**：Samuel Williams, Andrew Waterman, David Patterson, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, *Communications of the ACM*, Vol. 52, No. 4, pp. 65–76, April 2009.
- **DOI**：`10.1145/1498765.1498785`
- **官方链接**：`https://doi.org/10.1145/1498765.1498785`
- **访问日期**：`2026-12-02`
- **核对章节**：Section "The Roofline Model"（算术强度、带宽斜坡、峰值算力顶棚与优化阶梯 ceilings）。

### 核心公式与符号

- **算术强度（Operational Intensity / Arithmetic Intensity）**：
  $$
  I = \frac{\text{FLOPs}}{\text{Bytes}_{\text{DRAM}}} \quad [\text{FLOP / Byte}]
  $$
- **可达性能上界（Attainable Performance）**：
  $$
  P_{\text{attainable}}(I) = \min\!\left(P_{\text{peak}},\; \text{BW}_{\text{peak}} \times I\right)
  $$
  其中 $P_{\text{peak}}$ 为对应计算单元（如 FP32 SIMT 或 BF16 Tensor Core）的峰值吞吐，$\text{BW}_{\text{peak}}$ 为对应存储层级（最常见为 HBM／DRAM，亦可为 L2／L1 分层屋顶线）的峰值带宽。
- **拐点（Ridge Point）**：
  $$
  I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}
  $$
  以 NVIDIA H100 SXM（BF16 Tensor Core 稠密峰值 `989 TFLOP/s`、HBM3 带宽 `3.35 TB/s`）为例，理论算术强度拐点约为 $I_{\text{ridge}} \approx 989 / 3.35 \approx 295.2\text{ FLOP/Byte}$。

### 与 Nsight Compute（NCU）的工程对应及差异

1. **论文假设**：经典单屋顶 Roofline 只画两道边界（峰值算力 + 峰值 DRAM 带宽），隐含假设“指令发射无停顿、访存完全合并、无共享内存冲突、无波量化尾部气泡”。
2. **NCU 实测中的第三区间（Latency／Structural Bound）**：当一个自定义 Kernel 落在 Roofline 曲线**下方很远**（例如 Compute SOL `< 50%` 且 DRAM SOL `< 50%`）时，仅看经典 Roofline 无法告诉你是寄存器过多导致低 Occupancy、Shared Memory Bank Conflict、非合并访存还是 Launch 开销主导——必须结合 NCU 的**分层屋顶线（Hierarchical Roofline：L1／L2／HBM）**、**Occupancy**、**Warp Stall 分布**与**Memory Workload（sectors/request、bank conflicts）**才能闭合定位链路。
3. **有效流量 vs 实际硬件流量**：若 Kernel 存在非合并访存（例如 `32 sectors/request` 而非 `4 sectors/request`），NCU 的 `gpu__dram_throughput` 可能高达 `80%+`（看似“吃满带宽”），但**有效算法带宽**（算法必须读写的字节数 ÷ 耗时）只有峰值的 `10%–15%`。这是仅看 SOL 百分比最容易掉进的陷阱。

---

## 2. Higham (2002) — 浮点归约与内积舍入误差界（含概率扩展说明）

- **完整引用**：Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*（Second Edition）, SIAM, Philadelphia, PA, 2002, ISBN `978-0-89871-521-7`.
- **官方链接**：`https://epubs.siam.org/doi/book/10.1137/1.9780898718027`（DOI：`10.1137/1.9780898718027`）
- **补充概率误差界参考**：Nicholas J. Higham & Theo Mary, *"A New Approach to Probabilistic Rounding Error Analysis"*, *SIAM Journal on Scientific Computing*, Vol. 41, No. 5, pp. A2815–A2835, 2019（DOI：`10.1137/18M1226312`）。
- **访问日期**：`2026-12-02`
- **核对章节**：Higham (2002) Chapter 3, Section 3.1（Inner Products，Lemma 3.1 与 Theorem 3.1）。

### 核心公式与符号

在标准浮点运算模型 $\operatorname{fl}(a \circ b) = (a \circ b)(1 + \delta)$（$|\delta| \le u$）下，设**单位舍入误差（unit roundoff）**为 $u = \frac{1}{2}\beta^{1-p} = 2^{-p}$（二进制最近偶数舍入，$p$ 为含隐含位的有效尾数位数）：

| 数据类型 | 尾数总位数 $p$（含隐含位） | 单位舍入 $u = 2^{-p}$ | 机器精度 $\epsilon = 2u$ |
| --- | ---: | ---: | ---: |
| FP64（`float64`） | `53` | $2^{-53} \approx 1.11 \times 10^{-16}$ | $2.22 \times 10^{-16}$ |
| FP32（`float32`） | `24` | $2^{-24} \approx 5.96 \times 10^{-8}$ | $1.19 \times 10^{-7}$ |
| FP16（`float16`） | `11` | $2^{-11} \approx 4.88 \times 10^{-4}$ | $9.77 \times 10^{-4}$ |
| BF16（`bfloat16`） | `8` | $2^{-8} = 3.90625 \times 10^{-3}$ | $7.8125 \times 10^{-3}$ |
| FP8 E4M3（`float8_e4m3fn`） | `4` | $2^{-4} = 6.25 \times 10^{-2}$ | $1.25 \times 10^{-1}$ |
| FP8 E5M2（`float8_e5m2`） | `3` | $2^{-3} = 1.25 \times 10^{-1}$ | $2.50 \times 10^{-1}$ |

对长度为 $K$ 的内积 $s = x^\top y = \sum_{k=1}^K x_k y_k$（当 $K u < 1$ 时），Higham (2002) Lemma 3.1 定义：
$$
\gamma_K = \frac{K u}{1 - K u}
$$
Theorem 3.1 给出确定性最坏情况绝对误差上界（与具体求和顺序无关，但要求每步以同一精度 $u$ 累加）：
$$
|\hat{s} - x^\top y| \le \gamma_K |x|^\top |y| = \gamma_K \sum_{k=1}^K |x_k|\,|y_k|
$$

### 对自定义 Kernel 数值验收的四个直接工程推论

1. **为什么固定 `atol=1e-5` 必然误报或漏报**：
   - 误差上界同时正比于**归约长度 $K$** 和**输入绝对值内积 $|x|^\top |y|$**，而不是只正比于输出结果 $|x^\top y|$！
   - 当存在**大数相消（catastrophic cancellation）**时——例如 $x^\top y \approx 0.01$ 而 $|x|^\top |y| = 10^4$（条件数 $\kappa = \frac{|x|^\top |y|}{|x^\top y|} = 10^6$）——相对输出本身的误差可达 $\gamma_K \cdot \kappa$，远大于固定 `rtol * |expected|`。
2. **为什么必须用 FP32 累加器，绝不能用 BF16 累加**：
   - 在 BF16 下 $u = 2^{-8} = 1/256$。只要归约长度 $K \ge 256$，$K u \ge 1$，确定性界 $\gamma_K$ 发散；实际计算中当累加和增长到 `256` 以上时，BF16 最小步长（ULP）已达 `2.0`，任何小于 `1.0` 的新乘积项会被直接“吞噬（swamping）”为零。
   - 若改用 FP32 累加器（$u_{\text{acc}} = 2^{-24}$），即使 $K = 4096$，$\gamma_{4096}^{\text{FP32}} \approx 2.442 \times 10^{-4}$，最终转回 BF16 时主要误差仅来自输出截断（$u_{\text{out}} = 2^{-8} \approx 3.91 \times 10^{-3}$）与输入量化误差。
3. **最坏情况 $O(K u)$ vs 随机独立输入 $O(\sqrt{K} u)$**：
   - Higham & Mary (2019) 证明在零均值独立随机舍入误差假设下，误差以高概率按 $\tilde{\gamma}_K \propto \sqrt{K} u$ 增长（而非最坏情况 $K u$）。但工程上对于全正数累加（如 Softmax 分母 $\sum e^{x_i - m}$、RMSNorm 平方和 $\sum x_i^2$）或带离群值（outlier）的激活分布，舍入误差存在系统性偏向，因此验收容差不能盲目按 $\sqrt{K}u$ 收得过死，同时必须使用**黄金三元组（FP64 参考 + PyTorch 基线 + 自定义 Kernel）**做相对误差预算对比。
4. **不同归约树（Split-K／Warp Shuffle／Block Tile）改变求和顺序**：
   - 浮点加法不满足结合律 $(a+b)+c \neq a+(b+c)$，所以两个完全正确的 Kernel 只要 `BLOCK_K` 或 `SPLIT_K` 不同，输出就可能相差若干个 ULP。这也是 PyTorch Inductor 在 `triton_heuristics.py`（`2605–2614` 行）于 `deterministic_mode` 下明确禁止坐标下降调优 `RBLOCK` / `num_warps` 的底层数学原因。

---

## 3. NVIDIA Nsight Compute（NCU）官方分析指南

- **官方来源**：NVIDIA Nsight Compute Documentation — *Kernel Profiling Guide* & *Nsight Compute CLI*
- **官方 URL**：`https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html`、`https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html`
- **访问日期**：`2026-12-02`
- **核对章节**：Metrics Guide（Metric Structure）、GPU Speed Of Light Throughput、Occupancy、Warp State Statistics（Warp Stall Reasons）、Memory Workload Analysis、Cache Control。

### 核心指标精确定位与含义

| 模块 | NCU 指标全称（经核验） | 物理含义与诊断判据 |
| --- | --- | --- |
| **Speed of Light（SOL）** | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 计算吞吐占持续峰值的百分比（UI 标签 `Compute (SM) [%]`）。`>= 60%–80%` 通常表示趋近计算受限。 |
| **Speed of Light（SOL）** | `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` | 存储层级综合吞吐占持续峰值的百分比（UI 标签 `Memory [%]`，涵盖 L1/TEX、L2 与 DRAM）。 |
| **Speed of Light（SOL）** | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | HBM／DRAM 带宽占峰值百分比。若 DRAM SOL 高但有效算法带宽低，重点查合并访存与冗余读写。 |
| **Occupancy** | `sm__warps_active.avg.pct_of_peak_sustained_active` | 实测活跃 Warp 占 SM 硬件上限百分比（Achieved Occupancy）。显著低于理论值时查波量化尾部或块间负载不均；理论值本身低时查每线程寄存器数（`launch__registers_per_thread`）与每 Block SMEM 占用。 |
| **Warp Stall** | `smsp__warp_issue_stalled_long_scoreboard_per_warp_active` | 等待高延迟访存（全局内存 `LDG`、本地内存溢出、L2/DRAM 返回）的数据就绪。 |
| **Warp Stall** | `smsp__warp_issue_stalled_short_scoreboard_per_warp_active` | 等待短延迟变长依赖（共享内存 `LDS`、特殊寄存器 `S2R`、短流水依赖）。 |
| **Warp Stall** | `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active` | 算术／Tensor Core 流水线已满。在计算受限 Kernel 中通常属“良性停顿”（除非由低吞吐 SFU／FP64 指令导致）。 |
| **Warp Stall** | `smsp__warp_issue_stalled_mio_throttle_per_warp_active` | MIO（Memory Input/Output）指令队列满——高发于密集 `LDS`/`STS`、Shared Memory Bank Conflict 或高密度 `MUFU` 超越函数。 |
| **Warp Stall** | `smsp__warp_issue_stalled_barrier_per_warp_active` | 停在 `__syncthreads()` / `bar.sync` 等待同 Block 内较慢的 Warp；提示块内分支发散或 Warp 负载不均。 |
| **Warp Stall** | `smsp__warp_issue_stalled_wait_per_warp_active` | 等待固定延迟指令依赖（Execution Dependency），常见于单线程指令级并行度（ILP）不足且活跃 Warp 少。 |
| **Warp Stall** | `smsp__warp_issue_stalled_not_selected_per_warp_active` | Warp 已完全就绪（eligible），仅因调度器本周期选择了另一个就绪 Warp；通常为**良性指标**。 |
| **Memory Workload** | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | 全局加载平均每请求拉取的 32 B Sector 数。32 线程连续读 FP32（`128 B`）理想值为 `4 sectors/request`；跨步非合并可恶化至 `32 sectors/request`（仅 `12.5%` 有效载荷）。 |
| **Memory Workload** | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`（及 `_op_st`） | 共享内存 LSU 管线 Bank Conflict 次数；配合实测 wavefront 与理想 wavefront 之比判断是否发生多路串行化。 |

### NCU 缓存控制与微基准 L2 Flush 陷阱对照

- NCU 默认通过 `--cache-control all` 在每次 replay 前清空 GPU 缓存，从而测得冷缓存（Cold L2）真实 HBM 访存行为；但在手工编写的 Python／CUDA Event 计时循环中，若不主动冲刷 L2（如 Triton 在 `third_party/nvidia/backend/driver.py` 中分配 `256 MB` 缓冲区并在每次调用前 `cache.zero_()`），任何工作集小于 GPU L2 容量（A100 `40 MB`、H100 `50 MB`）的算子都会在热身（warmup）后完全驻留在 L2 中，测出 `2×–4×` 虚高的“伪 HBM 带宽”。
- 反过来，若目标算子在生产链路中本就会命中前驱算子留在 L2 中的输出（例如紧邻的小张量残差读），或者算子本身受 Host Launch 开销主导，则应同时记录冷 L2（`do_bench`）与 CUDA Graph 复放（`do_bench_cudagraph` / `do_bench_cudagraph_proton`）两套口径，并在报告中显式标注缓存状态。
