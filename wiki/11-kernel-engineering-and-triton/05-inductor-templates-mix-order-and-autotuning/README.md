---
title: "Triton / CUTLASS Kernel 模板与自动调优深化：Inductor max_autotune GEMM Epilogue 模板、Mix-Order Reduction 与多架构调优边界"
date: "2026-12-22"
timezone: "Asia/Shanghai"
status: published
chapter: "11-kernel-engineering-and-triton"
section: "05"
article_id: "11.05"
topics: [torch-inductor, max-autotune, triton-template, cutlass-evt, gemm-epilogue, mix-order-reduction, decompose-k, multi-arch-autotuning, blackwell, rocm]
prerequisites: ["03.04", "11.01", "11.03", "11.04"]
source_checked_at: "2026-12-22T11:05:00+08:00"
---

# Triton / CUTLASS Kernel 模板与自动调优深化：Inductor max_autotune GEMM Epilogue 模板、Mix-Order Reduction 与多架构调优边界

<!-- textbook-nav -->
> 所属章节：[第 11 章：自定义 Kernel、Triton 与底层性能调优](../README.md) ｜ 本节编号：`11.05` ｜ 发布日期：`2026-12-22`
> 上一节：[11.04 Kernel 数值等价验收、Autotune 与 Nsight Compute 瓶颈定位](../04-kernel-verification-autotuning-and-ncu/README.md) ｜ 下一节：[11.06 MoE 专家并行与量化通信融合进阶](../06-moe-low-latency-ep-and-fp8-comm-fusion/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在 [03.04](../../03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) 与 [11.04](../04-kernel-verification-autotuning-and-ncu/README.md) 中，我们看到默认模式下的 `torch.mm`（`ExternKernel`）会彻底阻断后续激活与残差的垂直融合，而单一 `@triton.autotune` 只能调单个手写核。开启 `torch.compile(mode="max-autotune")` 后，TorchInductor 通过**三层模板与调度协同**打破这一瓶颈：（1）在 GEMM 侧，由 `autotune_select_algorithm` 让 `ATEN`（cuBLAS）、`DecomposeKSubgraphTemplate`（瘦长 `K >= 30 * max(M, N)` 切分）、`TRITON` 模板（`TritonTemplateBuffer` 内联 `store_output` 与 `GemmReductionPlan`）以及 `CUTLASS3xGemmTemplate`（SM90+ TMA `CutlassEVTCodegen`）同台测速，只有当省下的 `2 * M * N * sizeof(dtype)` HBM 往返收益大于主循环计算效率差时，融合模板才会胜出；（2）在正交双归约侧，`MixOrderReduction` 以 `nrow * ncol >= 5 * 2^20`、`nrow >= 4096` 与 `ncol <= 16384` 为硬门槛避开 L2 驻留退化，再按 `RSPLIT_SIZE`（`[16, 128]`）分配 FP32 workspace 将行归约与列部分归约并入同一个 Persistent 内核；（3）在跨架构扩展侧，`heuristics/template/triton.py` 对 `DEFAULT` 与 `EXHAUSTIVE`（`1,875` 候选）施加架构专用约束（Hopper TMA 剔除 `num_warps=2`、Blackwell 校验 `warp_specialize` 与 `EPILOGUE_SUBTILE`、ROCm 校验 `kpack * kdim` 与 warp 容量）并叠加寄存器溢出（`acc_regs > 255`）与 SMEM 上限剪枝。读完本节后，你能手算三类机制的 HBM 账本与剪枝漏斗、读懂 PyTorch 主干模板与 Mix-Order 源码，并精准诊断 `max-autotune` 的编译耗时与回退边界。

---

## 1. 从一个真实场景开始

在 [03.04 Symbolic Shapes 与 Scheduler 融合](../../03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md) 中，我们留下了一个悬而未决的问题：普通 `torch.compile(model)` 遇到 `torch.mm(x, w)` 时只能把矩阵乘发成黑盒 `ExternKernelSchedulerNode`，哪怕紧跟在后面的 `+ bias`、`SiLU` 与残差加法形状完全一致，Scheduler 也不得不先让 cuBLAS 把整块中间输出 `C[M, N]` 写回 HBM，再起一个 Triton Kernel 把它读回来。

于是工程团队很自然地打开了 `torch.compile(model, mode="max-autotune")`，期待编译器“自动把一切都融进最优模板”。可一旦切到真实训练和推理工作负载，立刻会撞上三个令人困惑的现场现象：

1. **GEMM Epilogue 融合有时赢、有时反而不选 Triton／CUTLASS**：在中小型线性层加残差激活上，融合后的 Triton 或 CUTLASS EVT（Epilogue Visitor Tree）显著降了时延；可换到 `4096 × 4096 × 4096` 这样的大矩阵时，开启 `max-autotune` 后 Profiler 里往往还是退回“未融合的 cuBLAS `aten_mm` + 独立 pointwise 核”；而在 A100（SM80）上即使打开 `CUTLASS_EPILOGUE_FUSION=1`，CUTLASS 依然不会融合 Epilogue；如果 Epilogue 里带了行归约（例如在线统计最大值／行和），CUTLASS 更是直接拒融。
2. **LayerNorm／RMSNorm 反向里的“横竖正交双归约”时而融合、时而拆开**：反向传播需要同时对 `[B*S, D]` 的共享输入 `x * dy` 沿着最后一维 `D` 做行归约（求 `dx` 统计量）和沿着第 0 维 `B*S` 做列归约（求 `dw`, `dbias`）。普通垂直／水平融合因为两个节点的迭代域 `(B*S, D)` 与 `(D, B*S)` 正交而直接失败；即使启用 `mix_order_reduction`，在小 batch `[1024, 4096]` 上它仍然故意拒绝融合！
3. **跨架构与搜索空间失控**：在 H100、B200 与 AMD MI300X 之间切换，或者把 `max_autotune_gemm_search_space` 从 `DEFAULT` 改成 `EXHAUSTIVE` 时，单算子候选瞬间膨胀到上千组；如果误把 `max_autotune_gemm_backends` 设为不含 `ATEN` 的子集，编译期甚至直接抛出 `NoValidChoicesError` 崩溃退出。

这些现象背后不是零散的开关，而是一套严格的编译期成本模型与硬件约束网络。本节围绕唯一主问题展开：

> **在 `torch.compile(mode="max-autotune")` 中，TorchInductor 怎样通过 Triton／CUTLASS GEMM Epilogue 模板融合打破 `ExternKernel` 屏障、用 Mix-Order Reduction 融合横竖正交归约，并在 Hopper／Blackwell／ROCm 多架构下划出自动调优与启发式剪枝边界？**

---

## 2. 先补齐必要基础

在前两节 [11.03 软件流水线、TMA 与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md) 与 [11.04 数值验收、Autotune 与 NCU](../04-kernel-verification-autotuning-and-ncu/README.md) 中，我们已经理解了单核内部的 TMA 流水、寄存器约束和单内核 `@triton.autotune`。现在把视角往上抬一层到**编译器调度器与模板后端竞争**，先用三个手算就能看清的小账本建立直觉。

### 2.1 账本一：GEMM Epilogue 融合省下了什么，又为什么不总能赢 cuBLAS？

考虑一个 LLM MLP／Linear 后接偏置、SiLU 与残差相加的场景：$Y = \text{SiLU}(A \times B + b) + r$，其中 BF16（`2 B/elem`）矩阵维度 $M = 4096, N = 4096, K = 4096$，单块输出矩阵大小是 $4096 \times 4096 \times 2\text{ B} = 33{,}554{,}432\text{ B}$（`33.55 MB`）。

- **未融合路线（`ExternKernel` `aten_mm` + 独立 Pointwise 核）**：
  - Kernel 1（cuBLAS）：从 HBM 读 $A$（`33.55 MB`）与 $B$（`33.55 MB`），把纯乘加结果 $C$ 写回 HBM（`33.55 MB`），总访存 `100.66 MB`；
  - Kernel 2（Inductor Pointwise）：从 HBM 重新读回 $C$（`33.55 MB`），读偏置 $b$（`8.19 KB`）与残差 $r$（`33.55 MB`），算完写出 $Y$（`33.55 MB`），总访存 `100.67 MB`；
  - 两步合计 HBM 流量为 **`201.33 MB`**，外加两次 Kernel Launch 与一份 `33.55 MB` 中间缓冲区。
- **模板融合路线（`TritonTemplate` 或 `CUTLASS EVT`）**：
  - 乘加累加器 `acc` 算完后还躺在寄存器／片上输出路径里，模板直接把 `+ b`、`SiLU`、`+ r` 内联进来，直接写出最终 $Y$；
  - 总 HBM 流量只有读 $A$、$B$、$b$、$r$ 与写 $Y$，精确等于 **`134.23 MB`**——整整省下了一次对 $C$ 的一写一读：

$$
\Delta \text{Bytes}_{\text{epilogue}} = 2 \times M \times N \times \text{sizeof(dtype)} = 2 \times 4096^2 \times 2\text{ B} = 67{,}108{,}864\text{ B}
$$

**自然疑问来了：既然融合稳稳省掉 `67.11 MB` HBM 读写，为什么大矩阵上 Triton 模板还是常常跑输未融合的 cuBLAS？**

算一下 H100 SXM（BF16 峰值算力 `989 TFLOPS`，HBM3 带宽 `3,350 GB/s`，`85%` 有效带宽口径约 `2,847.5 GB/s`）上的 Roofline 账本：
- GEMM 总计算量是 $2 M N K = 2 \times 4096^3 = 137.44\text{ GFLOPs}$；
- 如果 cuBLAS 在 `4096^3` 上能跑到硬件峰值的 **`85%`**，Kernel 1 计算耗时 $137.44 / (989 \times 0.85) = 163.49\text{ us}$，加上 Kernel 2 读写 `100.67 MB` 耗时约 `35.35 us` 与两次 `3 us` 启动开销，总耗时约 **`204.85 us`**；
- 如果某个未经过极致的 Triton 模板在主循环上只跑到峰值的 **`72%`**，即便它省掉了整整 `67.11 MB`（约 `23.57 us`）的 HBM 读写，纯主循环计算时间就已经涨到 $137.44 / (989 \times 0.72) = 193.01\text{ us}$，总计 **`196.01 us`**——优势已经极其微弱（如果 Triton 主循环效率再低到 `65%`，就会涨到 `216.8 us` 反被未融合 cuBLAS 反超！）；
- 只有像 **CUTLASS 3.x + EVT**（主循环保持 `~82%` 接近 cuBLAS 的 Tensor Core 吞吐，同时拿到 Epilogue 融合省下的 `23.57 us`）时，总耗时才能压低到 **`172.47 us`**；或者换到中等尺寸 `M = 512, N = 2048, K = 1024`（见第 3 节模型输出，Triton `12.56 us` vs 未融合 `17.73 us`）时，省下的带宽与一次 launch 才会成为决定性胜负手！
- 另一个极端是**瘦长 K 矩阵乘（Skinny-K GEMM）**：例如 $M = 32, N = 64, K = 16384$。此时输出只有 `32 × 64` 个元素，哪怕用 `32 × 64` 的 Tile 也只能启动 **`1` 个 CTA**，H100 上另外 **`131` 块 SM 全程围观**！Inductor 于是先判定 `K >= 30 * M` 且 `K >= 30 * N`，直接走 **`DecomposeKSubgraphTemplate`** 把 `K` 切成 `k_splits` 份独立的 BMM 后再求和，以多写一份中间部分和的代价换回全卡 SM 并发度。

### 2.2 账本二：Mix-Order Reduction 怎样把“横竖两刀”融进一次读，又为何拒掉小形状？

假设前向之后我们要同时对 BF16 张量 $X, dY \in \mathbb{R}^{8192 \times 4096}$（每张 `67.11 MB`）做两组正交归约：
- **行归约（Row-side）**：沿列维 `dim=1` 求每行点积和 `row_sum[8192]`；
- **列归约（Col-side）**：沿行维 `dim=0` 求每列梯度和 `col_sum[4096]`（以及偏置梯度 `dbias[4096]`）。

回忆 [03.04](../../03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md)：普通 `Scheduler` 融合要求两个 Reduction 的迭代域 `(numel, rnumel)` 一致。这里行归约是 `(8192, 4096)`，列归约是 `(4096, 8192)`——**互为转置，普通路径绝对无法融合**，必须分两个 Kernel 分别把 `X` 和 `dY` 从 HBM 读两遍（`4 × 67.11 MB = 268.44 MB`）。

**Mix-Order Reduction 的核心思路是“按块切行，用小型 FP32 部分和 Workspace 换消除一次大矩阵重读”**：
1. 选定每个 Program 负责的行块大小 **`RSPLIT_SIZE`**（下文按 `simd.py` 公式在 H100 `132 SM` 上算出为 **`16`** 行），将 `8192` 行切为 `num_splits = 8192 / 16 = 512` 个分片；
2. **阶段 1（融合 Persistent Triton 核）**：每个分片一次把 `16 × 4096` 的 `X` 和 `dY` 读进片上 SRAM，先在行内做 **Persistent Row-Reduction** 直接写出 `16` 个 `row_sum`，同时就在片上顺手把这 `16` 行的列方向局部累加完，把 `num_partial_outputs = 2` 个 FP32 部分和张量写进临时 Workspace（大小为 `2 × 512 × 4096 × 4 B = 16,777,216 B = 16.78 MB`）；
3. **阶段 2（极轻量的收口归约）**：再对这个仅 `16.78 MB` 的 Workspace 沿 `512` 维求一次和并写回最终 BF16 `col_sum`/`dbias`。

算一笔总 HBM 账：`X` 与 `dY` 只读了 **1 遍**（`134.22 MB`），加上 FP32 Workspace 的一写一读（`33.55 MB`）与最终输出写出（`32.77 KB`），总 HBM 流量从 `268.47 MB` 降到 **`167.80 MB`**，净省 **`100.66 MB`**（约 **`37.5%`**）！

**现在澄清初学者最常踩的误区一：“Mix-Order Reduction 既然能省 ~37.5% 流量，是不是所有正交归约都应该打开它？”**

> **数值澄清**：完全不是！把形状缩小成 `[1024, 4096]`（`4.19M` 元素，`X + dY` 共 `16.78 MB`）放进 H100（`50 MB` L2 Cache）里看：第 1 个普通行归约核读完后，`X` 和 `dY` 几乎**全部留在 L2 Cache 里**，第 2 个普通列归约核直接走片上 L2 命中，根本不需要再走 HBM；相反，强行开启 Mix-Order Reduction 反而要**多写多读一块 FP32 Workspace + 多跑一次收口 Kernel 启动**，实测反而更慢！这就是为什么上游 `MixOrderReduction._within_size_thresholds` 硬性卡死了 **`nrow * ncol >= 5 * 2^20`（`5,242,880` 元素）** 且 **`nrow >= 4096`** 的准入底线。

### 2.3 账本三：多架构搜索空间为什么需要“架构感知 + 资源硬上限”双层剪枝？

在 `heuristics/template/triton.py` 中，如果把 `max_autotune_gemm_search_space` 设为 `"EXHAUSTIVE"`，仅基础 `(BLOCK_M, BLOCK_N, BLOCK_K) ∈ {16, 32, 64, 128, 256}^3` 乘上 `num_stages ∈ {1..5}` 与 `num_warps ∈ {2, 4, 8}` 就会炸出：

$$
5^3 \times 5 \times 3 = 1{,}875 \text{ 组候选配置}
$$

如果真把 `1,875` 组全部送去 Triton 编译和 GPU 测速，单一个算子的编译时间就会拉爆。更糟的是，不同硬件架构对这些参数有不同的生死边界：
- **Hopper / Blackwell TMA 边界**：TMA 路径直接拒绝 `num_warps == 2`，且每条配置还要为 **MMA 布局 → Blocked 布局转换** 在 SMEM 里预留 epilogue 临时缓冲区。注意 `addmm` 与 `mm` 在这里的细微差别：
  - `mm` 在转换前已转成输出 dtype（如 BF16 `2 B`）；
  - `addmm` 因为还要加偏置，布局转换按累加器精度 **FP32（`4 B`）** 计算！
  代一组数进 `get_shared_memory_estimation`（`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_stages=3`，padding `128 // (byte_size * 8)`）：
  - **`mm`（BF16 `2 B`）**：加载缓冲 $2 \times (128\times 64 + 256\times 64) \times 3 = 147{,}456\text{ B}$，Epilogue 转换 $2 \times 128 \times (256 + 8) = 67{,}584\text{ B}$，加上 `128 B` 屏障开销，共 **`215,168 B`** $\le$ H100 `232,448 B`（`227 KiB`）——**通过**；
  - **`addmm`（`4 B` 转换）**：加载缓冲同样是 `147,456 B`，而 Epilogue 转换按 FP32（`4 B`）计费时，`max_padding = 128 // (4 * 8) = 4`，需要 $4 \times 128 \times (256 + 4) = 133{,}120\text{ B}$，总计 **`280,704 B` > `232,448 B`**——直接撞穿 H100 SMEM 硬墙！这也正是 Blackwell 模板引入 `EPILOGUE_SUBTILE = 2 / 4` 把片上写回缓冲拆半／拆四分之一的原因。
- **寄存器溢出下界**：在 `EXHAUSTIVE` 模式下，`_prune_reg_spill_configs` 计算累加器每线程最低寄存器占用：
  $$\text{acc\_regs} = \left\lceil \frac{\text{BLOCK\_M} \times \text{BLOCK\_N}}{\text{num\_warps} \times \text{warp\_size}} \right\rceil$$
  例如 `(256, 256, _, _, num_warps=4)` 在 NVIDIA（`warp_size=32`）上仅累加器就要 $\lceil 65536 / 128 \rceil = 512 > 255$ 个寄存器，必然溢出本地内存，无需编译直接淘汰！
- **AMD ROCm CDNA 边界**：`warp_size = 64`，每个 Wave 负责 `16 × 16 = 256` 元素，因此限制 `num_warps <= (BLOCK_M * BLOCK_N) // 256`；同时 `kpack > 1` 时若 `BLOCK_K < kpack * mfma_kdim`（FP16/BF16 下 `mfma_kdim = 16`），就会因填不满一条 MFMA 指令而被 `rocm_kpack_underfills_mfma` 淘汰。

> **常见误区二：“打开 `max_autotune_prune_choices_based_on_shared_mem` 就能零代价砍掉所有 SMEM 超限配置吧？”**
> **工程真相**：源码 `triton.py#L1582-L1585` 里该开关**默认是关闭（`False`）的**！注释明确写着它是“理论最坏上界估算，会过度剪枝（will over-prune configs）”——比如实际编译器可能通过寄存器／SMEM 生命周期复用或子分块省出空间，因此默认只在 `EXHAUSTIVE` 模式开寄存器下界剪枝，防止误杀原本跑得最快的配置。

---

## 3. 用具体例子走一遍

下面把上述三条链路的完整数值串联成两幅结构图，并对照本节纯 CPU 模型与 `PyTorch 2.15.0 CPU` 实机探针结果（全部原始输出归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt)）。

### 3.1 图解一：Inductor `max_autotune` GEMM 分发与 Epilogue 融合全链路

```mermaid
flowchart TB
  MM["aten.mm / aten.addmm<br/>输入 A[M, K], B[K, N] + 可选 Bias / Epilogue"] --> DK{"K >= threshold * M 且 K >= threshold * N ?<br/>(use_decompose_k_choice, threshold=30)"}
  DK -->|"是 (瘦长 K GEMM)"| BMM["DecomposeKSubgraphTemplate<br/>切分 K 为 k_splits 路 BMM + sum<br/>释放 SM 并发度"]
  DK -->|"否 (常规 GEMM)"| SEL["autotune_select_algorithm<br/>AlgorithmSelectorCache"]
  BMM --> SEL

  SEL --> ATEN["ATEN (cuBLAS / cuBLASLt)<br/>ExternKernelSchedulerNode<br/>基准：先测 (#171094)"]
  SEL --> TRI["TRITON 模板家族<br/>SM80: triton_mm<br/>SM90: persistent_tma_mm<br/>SM100: blackwell_ws_persistent_tma<br/>ROCm: persistent_tdm_mm"]
  SEL --> CUT["CUTLASS 3.x 模板<br/>SM80-103 运算筛选<br/>CUTLASS 最后测"]

  ATEN -->|"普通 ExternKernel<br/>阻断 Scheduler 垂直融合"| BAR["HBM 写回 C[M, N]<br/>再由独立 Pointwise Kernel 读回<br/>额外 2*M*N*sizeof(dtype) 流量"]
  TRI -->|"TritonTemplateBuffer<br/>SIMDScheduling.can_fuse"| FUS_T["store_output 内联 Epilogue<br/>或 GemmReductionPlan<br/>寄存器内完成 + b / SiLU / 残差"]
  CUT -->|"CUTLASSTemplateBuffer<br/>SM90+ 且无 Reduction"| FUS_C["CutlassEVTCodegen<br/>编译为 Sm90/Sm100 EVT Visitor Tree<br/>片上写回融合"]
```
*(图源归档：[figures/inductor-max-autotune-gemm-dispatch.mmd](figures/inductor-max-autotune-gemm-dispatch.mmd))*

在四组典型场景下（运行 `code/run_answers.py` 复算），后端胜负与 Epilogue 融合状态如下表所示（注：表中延迟为基于 Roofline 口径的 CPU 解析建模估算，非真实 GPU 实测）：

| 测试场景 | 硬件与形状（BF16） | `decompose_k` | ATEN（未融合） | TRITON 模板 | CUTLASS 模板 | 建模胜出者与原因 |
| --- | --- | --- | --- | --- | --- | --- |
| 大型计算受限 | H100 `4096×4096×4096` + 残差激活 | `False` | `201.33 MB` / `204.85 us` | `134.23 MB`（省 `67.11 MB`）/ `196.01 us` | `134.23 MB`（EVT 融合）/ **`172.47 us`** | **CUTLASS EVT**（兼具高主循环效率与省去 `67.11 MB` 往返） |
| 中等尺寸 / A100 | A100 `512×2048×1024` + 残差激活 | `False` | `13.64 MB` / `17.73 us` | `9.44 MB`（省 `4.19 MB`）/ **`12.56 us`** | `13.64 MB`（SM80 无 EVT，拆核）/ `18.03 us` | **TRITON**（A100 上 CUTLASS 无法 EVT 融合，被迫写回重读） |
| 瘦长 K GEMM | H100 `32×64×16384` + 残差激活 | **`True`** | `3.16 MB` / `7.11 us` | `3.15 MB` / **`4.11 us`** | `3.15 MB` / **`4.11 us`** | 触发 `decompose_k` 切分 K 释放 SM 并发度 |
| 带行归约 Epilogue | H100 `1024×2048×2048` + 行归约 | `False` | `20.97 MB` / `17.69 us` | `12.58 MB`（省 `8.39 MB`）/ **`15.06 us`** | `20.97 MB`（EVT 拒融 reduction）/ `18.07 us` | **TRITON**（唯一支持 `GemmReductionPlan` 内联行归约） |

### 3.2 图解二：Mix-Order Reduction 两阶段拆分与多架构配置剪枝漏斗

```mermaid
flowchart LR
  subgraph MOR["1. Mix-Order Reduction 正交归约融合 (scheduler.py / simd.py)"]
    direction TB
    IN["共享输入 X[nrow, ncol]<br/>例如 [8192, 4096] BF16 (67.11 MB)"] --> GATE{"准入门槛<br/>nrow*ncol >= 5*2^20<br/>nrow >= 4096 且 ncol <= 16384"}
    GATE -->|"未达标 (可驻留 L2)"| UN["保持 2 个独立 Reduction<br/>避免 workspace 额外读写"]
    GATE -->|"达标"| SPL["计算 RSPLIT_SIZE<br/>clamp(last_pow2(nrow // (SM*8)), 16, 128)"]
    SPL --> K1["阶段 1：Persistent 融合核<br/>行内完成 Row-Reduction<br/>同时按 split_size 写出列部分和<br/>FP32 Workspace [num_splits, ncol]"]
    K1 --> K2["阶段 2：轻量归约收口<br/>对 Workspace 沿 split 维求和"]
  end

  subgraph PRUNE["2. 多架构 GEMM 配置搜索与剪枝漏斗 (heuristics/template/triton.py)"]
    direction TB
    POOL["候选池<br/>DEFAULT (8–36) vs EXHAUSTIVE (1,875)"] --> ARCH{"架构过滤 _filter_configs"}
    ARCH -->|"NVIDIA TMA / Blackwell"| TMAF["剔除 num_warps == 2<br/>校验 TMA 16B 对齐与 MMA 布局"]
    ARCH -->|"AMD ROCm CDNA"| ROCF["强制 default_num_stages<br/>校验 kpack * kdim 与 warps <= M*N/256"]
    TMAF --> RES["资源硬边界剪枝"]
    ROCF --> RES
    RES -->|"acc_regs = ceil(BM*BN/(warps*warp_sz)) > 255"| DROP1["剔除：必然寄存器溢出"]
    RES -->|"SMEM(loads*stages + epilogue_conv + 128) > opt-in"| DROP2["剔除：超 Shared Memory 上限"]
    RES -->|"通过"| BENCH["交由 autotune_select_algorithm 实测选优"]
  end
```
*(图源归档：[figures/mix-order-reduction-and-arch-pruning.mmd](figures/mix-order-reduction-and-arch-pruning.mmd))*

按上述漏斗在 `code/run_answers.py` 中逐项复算的精确数字如下：
- **Mix-Order Reduction（`8192 × 4096` BF16，H100 `132 SM`）**：`8192 // (132 * 8) = 7`，`last_power_of_2(7) = 4` 被下限夹紧为 **`split_size = 16`**，切出 `num_splits = 512` 份；FP32 workspace 占 **`16,777,216 B`**，未融合流量 `268,468,224 B` 降至融合后 `167,804,928 B`，净省 **`100,663,296 B`**（`96.0 MiB`）。而 `1024 × 4096`（`4.19M < 5M`）被准确拒入；B200 `row_groups = 16`（`nrow = 65536, ncol = 256`）计算出 **`split_size = 32`**、`num_splits = 128`，净省 **`58,720,256 B`**。
- **H100 `EXHAUSTIVE` 剪枝漏斗（`1,875` 候选）**：TMA `num_warps == 2` 淘汰 **`625`** 组；理论 SMEM 超限淘汰 **`327`** 组；寄存器溢出下界 `acc_regs > 255` 淘汰 **`250`** 组（不同项有重叠），最终仅保留 **`988 / 1,875`** 组（砍掉 **`47.3%`**）。
- **本机 `PyTorch 2.15.0 CPU` 实机探针**（[evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt)）：`TORCH_LOGS="fusion"` 清晰打印出 `ExternKernelSchedulerNode(name='op0')` 与 `SchedulerNode(name='op1')` 之间 **`found 0 possible fusions`**；把 `max_autotune_gemm_backends` 设为不含 `ATEN` 的 `"CPP"`（在 macOS arm64 无对应 C++ 微内核模板时）立刻触发 **`NoValidChoicesError`**，印证了配置后端池必须保留兜底或匹配可用模板的铁律。

---

## 4. 从原理走到当前代码

下面所有源码分析均固定在 PyTorch `origin/main` @ [`1d160556f9829d4c2ea9d5163015ebaf26bc622b`](https://github.com/pytorch/pytorch/tree/1d160556f9829d4c2ea9d5163015ebaf26bc622b)（`2.17.0a0`）与 Triton `origin/main` @ [`9e605764874a32c2a8ebc52ed4cc69808d5c9947`](https://github.com/triton-lang/triton/tree/9e605764874a32c2a8ebc52ed4cc69808d5c9947)（`3.10.0`），并在需要处明确标注与本机 `PyTorch 2.15.0 CPU` 的版本差异。

### 4.1 入口与竞争：`tuned_mm`、`use_decompose_k_choice` 与 Triton Epilogue 内联

**这段代码回答前文哪一个问题？** 它解释 Inductor 收到一个 `aten.mm` 时，如何决定走普通点乘拆解、走 `decompose_k` 子图拆 K，还是把 `ATEN`、`TRITON`（普通／Hopper TMA／Blackwell WS／ROCm TDM）与 `CUTLASS` 全部送入 `autotune_select_algorithm` 竞赛。

追踪 [`torch/_inductor/kernel/mm.py#L689-L760`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/mm.py#L689-L760) 与 [`torch/_inductor/utils.py#L3573-L3595`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/utils.py#L3573-L3595)：

```python
# torch/_inductor/kernel/mm.py#L696-L738 (pytorch@1d160556)
if out_dtype is None and is_nonzero and use_triton_template(layout, check_max_autotune=True):
    if use_decompose_k_choice(m, n, k):
        templates_to_use.append(decompose_k_subgraph_template)
    keep_triton_mm = (
        torch.version.hip is not None
        or inductor_config.max_autotune_gemm_search_space == "EXHAUSTIVE"
        or not use_decompose_k_choice(m, n, k, threshold_multiple=2)
    )
    if keep_triton_mm:
        templates_to_use.append(mm_template)
        if use_triton_blackwell_tma_template(mat1, mat2, output_layout=layout, add_guards=True):
            templates_to_use.append(blackwell_ws_persistent_tma_mm_template)
        else:
            if use_triton_tdm_template(mat1, mat2):
                templates_to_use.append(persistent_tdm_mm_template)
            if use_triton_tma_template(mat1, mat2, output_layout=layout, add_guards=True):
                templates_to_use.append(
                    persistent_tma_mm_template if torch.version.hip is None else persistent_mm_template
                )
```

注意这里三个精细的工程边界：
1. **`decompose_k` 的双倍抑制阈值**：`use_decompose_k_choice` 默认 `threshold = 30`（`K >= 30*M` 且 `K >= 30*N`）；当 `K` 达到**两倍阈值**（`threshold_multiple=2`，即 `60×`）时，CUDA 在 `DEFAULT` 搜索空间下会主动把普通 `mm_template` 从候选中剔除，省掉注定跑不赢的编译测速，除非开启 `EXHAUSTIVE` 或处于 ROCm；同时注意 `use_decompose_k_choice` 明确排除了 AOTInductor（`not V.graph.aot_mode`）与 `cpp_wrapper`，并在 ROCm 默认 `num_decompose_k_splits=0`（关闭）。
2. **Epilogue 怎样“无缝插入”模板核**：在 [`SIMDScheduling.can_fuse`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/simd.py#L3425-L3430) 里，只要 `node1` 或 `node2` 是 `TritonTemplateBuffer` 且非 reduction 的前后置节点满足组对齐，立即返回 `True` 允许把后继 Pointwise 链注入模板的 Jinja `{{store_output(...)}}` 钩子中（见 [`triton_mm.py.jinja#L71-L72`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/templates/triton_mm.py.jinja#L71-L72)）；更进一步，若存在按邻接 M/N 分组的局部归约，[`GemmReductionGeometry`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/gemm_epilogue.py#L39-L160) 会生成 `GemmReductionPlan`，把分段归一化或局部统计也一起塞进同一次片上写回。
3. **Blackwell 模板的编译器级 Warp 分工与 Epilogue Subtiling**：对照 [`triton_blackwell_ws_persistent_tma_mm.py.jinja#L33-L101`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/templates/triton_blackwell_ws_persistent_tma_mm.py.jinja#L33-L101) 与 Triton 主干 [`core.py#L3705-L3716`](https://github.com/triton-lang/triton/blob/9e605764874a32c2a8ebc52ed4cc69808d5c9947/python/triton/language/core.py#L3705-L3716)：在 Blackwell（SM100）上不再需要开发者手写复杂的 `mbarrier` 奇偶相位，模板只需在持久循环上写 `tl.range(..., flatten=FLATTEN, warp_specialize=WARP_SPECIALIZE)` 让 Triton 编译器自动拆出 Producer/Consumer 分区（Triton 文档明确注明该参数目前**仅支持 Blackwell GPU 且仅限简单 matmul 循环**），并在末尾通过 `tl.static_range(EPILOGUE_SUBTILE)` 把累加器按 `BLOCK_N // EPILOGUE_SUBTILE` 切块写回。

### 4.2 `CUTLASS3xGemmTemplate`、SM90+ EVT 边界与测速顺序防污染

**这段代码回答前文哪一个问题？** 它解释为什么在 A100 上打开 `CUTLASS_EPILOGUE_FUSION=1` 仍不融合、为什么带归约的 Epilogue 会回退、以及 Inductor 如何防止失败的 CUTLASS 核污染后续基准。

核对 [`cutlass/utils.py#L184-L202`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/utils.py#L184-L202)、[`cutlass/scheduling.py#L266-L360`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/scheduling.py#L266-L360) 与 [`evt_extensions.py#L128-L139`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/lib_extensions/evt_extensions.py#L128-L139)：

1. **后端启用门槛**：`use_cutlass_template` 支持 `FP16`/`BF16`/`INT32` 输出（**明确不支持 `FP32` 输出**，见 `pytorch/pytorch#145952`），硬件仅允许 CUDA CC `{80, 86, 89, 90, 100, 101, 103}`（注释指出因 `cutlass_cppgen` 已冻结，该集合不再扩充）并禁止 ROCm；
2. **EVT Epilogue 融合四重卡口**：在 `CUTLASSScheduling._can_fuse_epilogue_impl` 与 `evt_extensions.trace` 中，只有同时满足以下四条才能生成 EVT Visitor Tree C++ 代码：
   - 必须开启 `config.epilogue_fusion` 与 `config.cutlass.cutlass_epilogue_fusion_enabled`（默认环境变量 `CUTLASS_EPILOGUE_FUSION="0"`）；
   - `cutlass_template_buffer.supports_epilogue_fusion` 为真（即仅限启用 **TMA** 的 Op），且 `evt_extensions.trace` 硬性断言 **`arch >= 90`（SM90+）**——这就是 A100（SM80）只能跑独立 CUTLASS GEMM 而无法做 EVT 融合的直接源码根因；
   - Epilogue 节点必须全是 `Pointwise`，若 `node_to_fuse.is_reduction()` 为真或存在 aliasing/mutation 则直接拒绝；
   - 必须通过 `CutlassEVTCodegen.ir_to_evt_python_code` 把算子（如 `gelu` 的 `erf` 分解、`silu` 的 `x / (1 + exp(-x))` 分解）模式匹配成 CUTLASS Python EVT AST。
3. **测速顺序防御（`#171094`）**：在 [`select_algorithm.py#L6193-L6206`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/select_algorithm.py#L6193-L6206) 中，只要候选列表里出现 `CUTLASSTemplateCaller`，`benchmark_choices` 会强制把候选按 `0: ExternKernelCaller (ATEN)` $\rightarrow$ `1: Triton/其他` $\rightarrow$ `2: CUTLASSTemplateCaller` 重新排序——**先拿到有效的 ATEN/Triton 基线计时，把 CUTLASS 放最后测**，避免万一某个激进 CUTLASS 核触发非法访存污染整个 CUDA Context 后连回退基准都测不出来！

### 4.3 `MixOrderReduction`：正交双归约融合与 `RSPLIT_SIZE` 源码路径

**这段代码回答前文哪一个问题？** 它精确刻画“横竖两刀”何时被合并、部分和 Workspace 如何创建与回收，以及 B200 新增的 `row_groups` 特性。

追踪 [`scheduler.py#L664-L855`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/scheduler.py#L664-L855) 与 [`codegen/simd.py#L3949-L4065`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/simd.py#L3949-L4065)：

- **准入四道门**：`MixOrderReduction.plan` 要求（1）GPU 后端且未启用 `cpp_wrapper`；（2）两个节点无祖先/子孙依赖（是兄弟归约而非生产者-消费者）；（3）至少一侧全部是连续加载（`is_contiguous_node`），行归约侧列数 `ncol <= 16384` 以保证能编译成 Persistent Reduction；（4）非严格模式下满足 `_within_size_thresholds`：`nrow * ncol >= 5 * 2**20` 且 `nrow >= 4096`。
- **行组扩充（`row_groups > 1`）**：在 `main@1d160556` 中新增了面向 B200 调优的 `mix_order_reduction_row_groups`（需显式开启环境变量且仅限 NVIDIA GPU），允许行归约跨 `(B * G, F)` 行、外侧列归约保留 `(G, F)`，但要求 `ncol >= 64`（`<= 2 B`）或 `32`（`32-bit`）且 `G * ncol >= 1024`。注意该特性在 `PyTorch 2.15.0` 稳定版中尚未引入（本机实测 `PyTorch 2.15.0` 无 `_within_size_thresholds` 与 `row_groups`）。
- **分片与自动调优**：`_mix_order_split_size` 按 `last_power_of_2(numel_hint // (num_sm * 8))` 夹紧在 `[16, 128]` 内给出初始 `RSPLIT_SIZE`，并在 `_generate_kernel_code_for_mix_order_reduction` 中按 `len(saved_partial_accumulate) * r0_numel * row_groups * splits` 分配 **`torch.float`（FP32）** Workspace；若开启 `mix_order_reduction_autotune_split_size`、`max_autotune` 或 `coordinate_descent_tuning`（且非确定性模式），还会对不同 `split_size` 候选重新生成模块并测速选优。

### 4.4 `heuristics/template/triton.py`：多架构模板配置池与两类剪枝

**这段代码回答前文哪一个问题？** 它把 `DEFAULT` 与 `EXHAUSTIVE` 候选池、以及 NVIDIA Ampere/Hopper/Blackwell 和 AMD ROCm 的配置差异对齐到具体函数。

在 [`heuristics/template/triton.py`](https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/heuristics/template/triton.py#L756-L910) 中：
- **`DEFAULT` vs `EXHAUSTIVE`**：标准 `mm_configs` 有 `21` 组（末尾特含 Hopper 大 N tile `128×256×64, num_stages=4, num_warps=8`）；`persistent_mm_configs` 有 `8` 组；`blackwell_persistent_mm_configs` 封装为 `BlackwellGPUGemmConfig`（显式携带 `epilogue_subtile=2`, `warp_specialize=True`, `flatten=True`, `two_ctas` 等旋钮）；而 `exhaustive_configs` 是完整的 `1,875` 组笛卡尔积。
- **架构专用过滤（`_filter_configs` 与 `_finalize_mm_configs`）**：
  - **NVIDIA TMA**：`TMAWorkspaceMixin._filter_configs` 剔除 `num_warps == 2`（TMA 不安全）；`BlackwellTMATemplateConfigMixin` 校验 MMA 布局支持（如 `BLOCK_M` 下界）；
  - **AMD ROCm（`ROCmConfigHeuristic`）**：强制 `num_stages = self.default_num_stages`，按 `conf.num_warps = min(conf.num_warps, conf.block_m * conf.block_n // 256)` 限制 wave 数，并校验显式 `kpack > 1` 是否满足 `block_k >= kpack * mfma_kdim`；开启 `config.rocm.origami` 时，还会调用 `rocm-origami` 分析模型从 `exhaustive_configs` 中挑出 Top-K 减少实测成本。
- **通用资源剪枝**：`_prune_reg_spill_configs`（`EXHAUSTIVE` 时默认执行）按 `ceil(BM * BN / (num_warps * warp_size)) > 255` 淘汰必然溢出的大块小 warp 组合；`get_shared_memory_estimation`（受 `max_autotune_prune_choices_based_on_shared_mem` 控制，默认关闭）计算 `loads * num_stages + epilogue_conv + 128` 并对比设备 `shared_memory_per_block_optin`。

---

## 5. 工程上怎样选择与验证

### 5.1 模板与后端选择决策表

| 场景特征 | 推荐策略 / 后端 | 收益来源 | 失效条件与代价 |
| --- | --- | --- | --- |
| 大型方阵 GEMM + 简单激活（SM90+） | `max_autotune`（保留 `ATEN,TRITON,CUTLASS` + `CUTLASS_EPILOGUE_FUSION=1`） | CUTLASS 主循环近 cuBLAS 算力 + EVT 省 `2MN*dtype` 访存 | CUTLASS 编译慢、SM80 无 EVT、偶发 `can_implement` 失败或不支持 FP32 |
| 中小 GEMM + 复杂 Epilogue / 带局部归约 | `TRITON`（`persistent_tma` / `blackwell_ws`） | `TritonTemplateBuffer` 灵活内联任意 pointwise 与 `GemmReductionPlan` | 极大方阵上主循环效率若落后 cuBLAS 超 10–15%，净耗时可能反输 |
| 瘦长 K GEMM（$K \ge 30 \max(M, N)$） | `decompose_k`（默认开启 `num_decompose_k_splits=10`） | 切分 `K` 成多路 BMM 喂满全卡 SM | 若 $K$ 切分过多，第二阶段 `sum` 与精度差异（FP32 中间和）增加；不支持 AOTI |
| 正交行 + 列双归约（Norm 反向） | `mix_order_reduction=True`（大张量 $\ge 5\text{M}$ 元素且 `nrow >= 4096`） | 省去共享大矩阵第二遍 HBM 读 | 小张量本就驻留 L2 时强行启用（`non_strict_mode=True`）反因 workspace 变慢 |
| 全栈 CI / 生产服务冷启动敏感 | `DEFAULT` 搜索空间 + 远程／持久化 Autotune Cache | 几十组候选数秒内收口；复用历史最优选择 | 切勿只配单一实验后端而去掉 `ATEN` 兜底，否则易触发 `NoValidChoicesError` |

### 5.2 排障三步清单（与真实边界声明）

1. **怀疑 Epilogue 没融进去**：开启 `TORCH_LOGS="fusion,autotuning"`，确认日志里究竟是 `ExternKernelSchedulerNode` 选了 `ATEN`（例如未开 `max-autotune` 或 `ATEN` 测速击败了融合模板），还是 `CUTLASS` 因 SM80／带归约／未设 `CUTLASS_EPILOGUE_FUSION=1` 拒绝融合。
2. **怀疑 `MixOrderReduction` 没触发**：依次核查四项——（a）`nrow * ncol >= 5 * 2**20` 且 `nrow >= 4096`；（b）`ncol <= 16384`；（c）未开启 `cpp_wrapper`；（d）两个归约确为**同一共享输入上的无依赖兄弟节点**（若中间插入额外变换导致 `no shared data` 也会错过）。
3. **验证口径边界声明**：本节提供的纯 Python 模型（[code/answers.py](code/answers.py)）通过 Roofline 与源码一致的准入／剪枝逻辑在 CPU 上复现字节账本与决策分支；本机 `PyTorch 2.15.0 CPU` 探针实证了 `ExternKernel` 阻断日志与 `NoValidChoicesError` 行为。**本机无 NVIDIA GPU 与 AMD ROCm 硬件**，真实 GPU 上的 `cuBLAS` vs `Triton` vs `CUTLASS EVT` 端到端微秒延迟与 NCU 实测需在对应 SM80／SM90／SM100／CDNA3 设备上运行 `torch.compile(mode="max-autotune")` 完成最终验收。

---

## 6. 代码练习

完整起始模板、参考实现、单元测试与 CLI 导出脚本位于 [code/](code/README.md)。基础运行依赖仅使用 Python 标准库（`run_pytorch_cpu_probe()` 额外调用本机已安装的 PyTorch CPU 版）。

### 练习一：建立 GEMM Epilogue 融合与多后端竞赛成本模型

**目标**：在 [code/exercises.py](code/exercises.py) 中实现 `plan_gemm_epilogue_and_backends(problem, target, policies)`，完成从几何参数到后端准入、Epilogue 融合判据与 Roofline 胜出者挑选的完整评估器。

- **输入**：`GemmProblem`（`m, n, k, dtype_bytes, epilogue, epilogue_extra_reads_bytes, epilogue_writes_bytes`）、`DeviceTarget`（架构族、CC、峰值 TFLOPS、HBM 带宽、SM 数与 TMA/WS 能力）和 `BackendPolicies`。
- **要求**：
  1. 严格校验正维度与非负字节数；依据 `k >= decompose_k_threshold * m and k >= decompose_k_threshold * n` 给出 `use_decompose_k` 判定。
  2. 为 `ATEN`、`TRITON`、`CUTLASS` 分别计算 `eligible`、`epilogue_fused`、`template_name`、`hbm_bytes`、`saved_hbm_bytes` 与 `estimated_time_us`：
     - `ATEN` 作为 `ExternKernel` 无法融合 Epilogue，存在 Epilogue 时多产生 `2 * m * n * dtype_bytes` 流量与第 2 次启动开销；
     - `TRITON` 按目标硬件选择对应模板并支持 `bias_silu_residual` 与 `row_reduction` 两类 Epilogue；
     - `CUTLASS` 在 ROCm 或 `dtype_bytes == 4`（FP32 输出）或不支持的 CC 下设为不可用，且 EVT Epilogue 融合仅在 `cuda_arch_cc >= 90`、启用 TMA、开启 `cutlass_epilogue_fusion_enabled` 且 Epilogue 非 `row_reduction` 时生效。
  3. 选出所有 `eligible=True` 候选中时延最低的 `winner_backend`。
- **验收**：运行 `unittest` 中的 `test_gemm_epilogue_traffic_and_cutlass_evt_gating`、`test_cutlass_rejects_fp32_and_reduction_epilogue` 与 `test_decompose_k_and_backend_competition_regime_shift` 全部通过。

<details>
<summary>详解与参考答案</summary>

1. **思路与公式推导**：
   - 未融合总流量是 $B_{\text{unfused}} = (MK + KN + 2MN)\cdot b + B_{\text{extra\_read}} + B_{\text{write}}$；一旦模板成功融合 Epilogue，省去中间 $C$ 的写出与重读，精确节省 $2MN \cdot b$。
   - 使用有界 Roofline 估算 $\max(\text{FLOPs}/(\text{Peak}\cdot \eta_c), \text{Bytes}/(\text{BW}\cdot \eta_m)) + t_{\text{launch}}$ 可以直观体现：**当计算规模极大时，主循环效率 $\eta_c$ 的微弱差距就会盖过省掉 Epilogue 读写的带宽收益**；而中等规模或存在不可融合 Epilogue 时，支持融合的模板以更低总时间胜出。
2. **完整参考实现**：见 [`code/answers.py` (`plan_gemm_epilogue_and_backends`)](code/answers.py#L312-L396) 及辅助函数 [`_evaluate_unfused_gemm`](code/answers.py#L114-L153)、[`_evaluate_triton_candidate`](code/answers.py#L199-L227)、[`_evaluate_cutlass_candidate`](code/answers.py#L230-L280)。
3. **运行与预期结果**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
   PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
   ```
   - 预期关键结果（实测输出见 [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
     - H100 `4096^3`：`ATEN=204.8456 us`、`TRITON=196.0106 us`（省 `67,108,864 B`）、`CUTLASS=172.4727 us`（胜出）；
     - A100 `512×2048×1024`：`CUTLASS` 因低于 SM90 无法 EVT 融合退化为 `18.0263 us`，`TRITON` 以 `12.5597 us` 胜出；
     - `32×64×16384`：`use_decompose_k=True`。
4. **常见错误**：忘记把 `CUTLASS` 的 FP32 输出设为不合法、漏掉 A100（CC 80）只能跑单独 CUTLASS GEMM 不能做 EVT 融合、或在对比 `8192^3` 大矩阵时误以为融合模板一定打赢 `ATEN`。

</details>

### 练习二：实现 Mix-Order Reduction 切分调度与多架构配置剪枝器

**目标**：在 [code/exercises.py](code/exercises.py) 中实现 `plan_mix_order_reduction(...)` 与 `prune_gemm_configs(...)`，把正交双归约准入与跨架构启发式剪枝落成可验证代码。

- **输入与要求**：
  1. `plan_mix_order_reduction(problem, sm_count, *, is_gpu=True, is_rocm=False, cpp_wrapper=False)`：
     - 实现准入检查：`is_gpu and not cpp_wrapper`、`ncol <= 16384`，非 `non_strict_mode` 时要求 `nrow * ncol >= 5 * 2**20` 且 `nrow >= 4096`；若 `row_groups > 1` 仅限 NVIDIA GPU（非 ROCm）且校验列数与总输出门槛；
     - 复现 `simd.py` 公式计算 `split_size`（夹紧到 `[16, 128]`）、`num_splits`、FP32 Workspace 字节数，以及融合前后 HBM 流量对比。
  2. `prune_gemm_configs(configs, target, options=PruneOptions(...))`：
     - 实现 TMA `num_warps == 2` 拒绝、Blackwell TMA `block_m < 64` 拒绝、ROCm `kpack` 填不满 MFMA 与 warp 容量限制、`acc_regs > 255` 溢出淘汰，以及区分 `mm` 与 `addmm` 的 SMEM 估算对比。
- **验收**：运行 `test_mix_order_reduction_gates_and_split_size`、`test_multiarch_config_pruning` 与 `test_cli_export_and_symlink_rejection` 全部通过，`ruff check`、`ruff format --check` 与 `mypy --strict` 零错误。

<details>
<summary>详解与参考答案</summary>

1. **思路与边界细节**：
   - `MixOrderReduction` 容易写错的地方在于两个数量级：**Workspace 是按 `FP32`（`4 B`）分配而非输入 `BF16`（`2 B`）**，且需要读和写各算一次；在 `row_groups > 1` 时，`effective_rows = nrow // row_groups` 决定每组 `num_splits`，Workspace 大小仍为 `num_partial_outputs * ncol * row_groups * num_splits * 4`。
   - SMEM 估算中，`addmm` 在 layout 转换阶段必须以 `4 B`（FP32）计费而非输出 dtype `2 B`，而 `epilogue_subtile` 直接把写回分块宽度 `block_n` 除以 `epilogue_subtile` 从而压低片上开销。
2. **完整参考实现**：见 [`code/answers.py` (`plan_mix_order_reduction` 与 `prune_gemm_configs`)](code/answers.py#L450-L652)。
3. **运行与实测结果**：
   - `unittest`（普通与 `-O` 模式）8 项全部通过（[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)）；
   - `8192 × 4096` Mix-Order 算出 `split_size=16, num_splits=512, workspace=16,777,216 B`，净省 `100,663,296 B`；H100 `EXHAUSTIVE` `1,875` 候选经漏斗剪枝至 `988` 组；`128×256×64, num_stages=3` 在 `mm` 下占 `215,168 B`（通过）而在 `addmm` 下涨到 `280,704 B`（超 H100 `232,448 B` 上限被拒）。
   - 说明：以上为 CPU 确定性规则复现与理论估算，真实 GPU 上由 `autotune_select_algorithm` 实际编译跑出的耗时和寄存器数需配合目标显卡验证。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么 `torch.compile(mode="max-autotune")` 不总比普通 `aten.mm` 快？Triton 模板融合的收益和代价各是什么？ | 模板融合省掉 `2 * M * N * sizeof(dtype)` 的中间结果 HBM 写回与重读及一次 launch；但若 Triton 模板主循环的 Tensor Core 利用率明显低于 cuBLAS（常见于超大计算受限方阵），主循环拉长的计算时间会盖过省掉的 Epilogue 带宽，因此 Inductor 用 `autotune_select_algorithm` 同台测速兜底。 |
| 实现分析 | CUTLASS 3.x EVT 融合在 Inductor 里有哪些硬边界？它和 Triton Epilogue 模板在表达能力上有什么区别？ | CUTLASS 模板仅支持 CUDA CC `{80,86,89,90,100,101,103}` 且拒绝 `FP32` 输出；而 EVT 融合进一步卡死 **`arch >= 90`（SM90+）+ TMA + 纯 Pointwise（`is_reduction()` 直接拒融）**。Triton 模板则在 SM80/ROCm 也支持 Epilogue 融合，且通过 `GemmReductionPlan` 支持分组局部归约，但大 GEMM 峰值算力通常略逊于调优好的 CUTLASS/cuBLAS。 |
| 方案选择 | LayerNorm/RMSNorm 反向里行归约与列归约为什么不能走普通垂直/水平融合？`MixOrderReduction` 为什么反而在小张量上主动退回不融合？ | 两者迭代空间互为正交转置 `(nrow, ncol)` vs `(ncol, nrow)`，不满足 `Scheduler` 同维度组对齐；`MixOrderReduction` 用 Persistent 行归约 + 按 `RSPLIT_SIZE` 切出的 FP32 部分和 Workspace 合并它们，省掉共享输入第二遍 HBM 读。但小张量（`< 5*2^20` 或 `nrow < 4096`）本就能装进 GPU L2 Cache，强行融反而多出一笔 Workspace 读写与第二阶段启动开销。 |
| 排障验证 | 线上启用 `max-autotune` 遇到 `NoValidChoicesError` 或编译耗时暴涨、SMEM 超限怎么排查？ | （1）检查 `max_autotune_gemm_backends` 是否误删 `ATEN` 导致特定形状／硬件下所有模板被过滤后无兜底可用；（2）检查是否误开了 `EXHAUSTIVE`（`1,875` 候选）而未配持久化／远程 Autotune Cache；（3）开启 `TORCH_LOGS="fusion,autotuning"` 检查是否触发 `decompose_k`（瘦长 K）、`addmm` FP32 布局转换导致的 SMEM 翻倍，以及是否存在 CUTLASS 测速排序与缓存回退问题。 |

---

## 8. 适用范围与延伸

- **简化与边界**：本篇代码练习在 CPU 上精确复现了 `pytorch@1d160556` 的准入条件、字节账本、剪枝数学公式与 `PyTorch 2.15.0 CPU` 实机 `Scheduler` 日志；文中的微秒级延迟对比基于 Roofline 解析模型，受本机无 NVIDIA/AMD GPU 限制，未在 H100/B200/MI300X 实机执行真核微基准。另外，文中对比了 `origin/main`（`2.17.0a0`）与稳定版 `2.15.0` 在 `MixOrderReduction` 阈值与 `row_groups` 上的演进差异。
- **常见误区**：以为 `max-autotune` 必然消灭所有单独 pointwise 核；以为 `CUTLASS_EPILOGUE_FUSION=1` 在 A100 上有效；以为 `EXHAUSTIVE` 默认开启 SMEM 理论上限剪枝。
- **前置与延伸**：
  - 前置阅读：[03.04 Symbolic Shapes、Inductor 融合与 CUDAGraphTrees](../../03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/README.md)、[11.01 Triton Block 编程模型](../01-triton-block-programming-and-memory-pointers/README.md)、[11.03 软件流水线与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md)、[11.04 验收、Autotune 与 NCU](../04-kernel-verification-autotuning-and-ncu/README.md)。
  - 下一步拓展：可继续结合 [第 13 章：AI 存储系统与分级 KV Offload](../../13-storage-and-kv-offload/README.md) 延伸探索分布式 KV 池与 Agentic 沙箱全局编排（`13.05` 候选），或深入 [第 8 章 `08.05` 量化 GEMM 算子](../../08-quantization/05-quantized-gemm-kernels-and-layout/README.md) 查看低比特模板主循环与反量化融合设计。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
