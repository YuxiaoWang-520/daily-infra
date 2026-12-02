# 论文与原始文献阅读笔记（第 11.01 节）

> 说明：本文件归档 Triton 开山论文与现代 MLIR/LinearLayout 实现演进的逐项对照笔记，重点区分“2019 论文原始设计”与“当前 Triton 3.9.0（`34bdf98639681467f02cc723f771cc6c7c3c37eb`）实际代码实现”的异同。原文受 ACM 版权保护未直接归档 PDF，保留 DOI 与哈佛作者公开页面定位。

---

## 1. Tillet, Kung, Cox (2019)：Triton 开山论文

- **题名**：*Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*
- **作者**：Philippe Tillet, H. T. Kung, David Cox（Harvard University）
- **发表会议与日期**：Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages（MAPL '19），2019 年 6 月 22 日，pp. 10–19
- **DOI 与官方链接**：[10.1145/3315508.3329973](https://doi.org/10.1145/3315508.3329973)；作者主页公开稿见 Harvard EECS（访问日期：`2026-12-02`）
- **阅读与核验章节**：
  - **Section 1 & Section 2（Introduction & Related Work）**：定位 vendor library（cuBLAS/cuDNN，高性能但不可定制融合）与高阶张量编译器（TVM、PlaidML、Tensor Comprehensions，对不规则稀疏／融合控制流支持有限）之间的空白。
  - **Section 3（Triton-C）**：提出基于**瓦片（Tile，静态形状多维子数组）**的 SPMD（Single Program, Multiple Data）编程模型；每个程序实例（Program）操作整块多维瓦片，而不暴露 `threadIdx.x` 与显式 `__syncthreads()`。
  - **Section 4（Triton-IR）**：基于 LLVM 扩展的 Tile 级 SSA 中间表示，将参数化瓦片尺寸实例化为静态形状张量类型，为数据流分析与机器无关优化（预取、瓦片级窥孔优化）提供统一载体。
  - **Section 5（Triton-JIT，含 Section 5.1 Machine-Independent Passes 与 Section 5.2 Machine-Dependent Passes）**：由机器相关 Pass 自动接管原本在 CUDA 中最容易写错的硬件细节：
    1. **层次化分块与线程级并行（Hierarchical Tiling / Thread-Level Parallelism）**：决定一个瓦片如何拆分为 Warp 级、Thread 级寄存器块；
    2. **内存合并（Memory Coalescing）**：根据访存地址连续性自动调整线程到瓦片元素的映射，让同一 Warp 内相邻 lane 访问连续全局显存地址；
    3. **共享内存分配与同步（Shared Memory Allocation & Barrier Insertion）**：通过活跃区间分析（liveness analysis）复用 SRAM 缓冲区、避免 Bank Conflict，并自动插入最小数量的屏障同步指令。

### 论文原始设计 vs 现代 Triton 3.9.0（`34bdf98639681467f02cc723f771cc6c7c3c37eb`）的关键演进差异

| 维度 | 2019 MAPL 论文原始实现 | 现代 Triton 3.9.0 源码实现（已核验） | 工程影响 |
| --- | --- | --- | --- |
| 前端语言 | Triton-C（类 C/CUDA 语法扩展） | Python DSL（`@triton.jit` 解析 Python AST，入口 `ASTSource.make_ir -> ast_to_ttir`） | 与 PyTorch 张量与 `torch.compile`（Inductor）无缝集成，支持 `tl.constexpr` 元编程与 `@triton.autotune` |
| 中间表示架构 | 扩展 LLVM IR 的单层 Triton-IR | **多层 MLIR Dialect 分级下降**：`TTIR`（机器无关块级语义）→ `TTGIR`（GPU 线程／Warp／CTA 布局与异步流水线）→ `LLIR`（LLVM/NVVM Dialect）→ `PTX` → `cubin` | 把“算法语义”与“GPU 硬件微架构（Ampere/Hopper/Blackwell）”解耦；支持 `BlockedEncoding`、`SwizzledSharedEncoding`、MMA/WGMMA/TMEM 专用编码 |
| 布局代数 | 针对单一架构设计的启发式布局规则 | 统一基于 **`LinearLayout`**（$\mathbb{F}_2$ 线性代数映射），`BlockedEncodingAttr::toLinearLayout` 将 `register × lane × warp × block(CGA)` 统一表示为基向量矩阵 | 跨布局转换、消除 Bank Conflict（`SwizzledSharedEncoding`）与多 CTA 协作（`CGAEncodingAttr`）均可统一推导与化简 |
| 块访存抽象 | 数组指针块运算 | 经历“多维指针算术 → `tl.make_block_ptr`（**Triton 3.9.0 已移除**）→ **`tl.make_tensor_descriptor`**”三代演进 | Hopper/Blackwell（SM90+）通过 `add_tma_lowering` 直通 TMA 硬件引擎；SM < 90 在 `make_ttir` 阶段自动经 `add_rewrite_tensor_descriptor_to_pointer` 回退为普通指针算术 |
| 并发与调度 | 传统单 CTA 同步循环 | 新增多阶段软件流水线（`add_pipeline`, `num_stages`）、Hopper/Blackwell Warp Specialization（`add_hopper_warpspec`, `add_warp_specialize`）与 Cluster/CLC（`num_ctas`, `CGAEncodingAttr`） | 同一份高层块级代码可在 A100/H100/B200 上分别触发 `cp.async`、TMA 与 TMEM 优化路径 |

---

## 2. 硬件参考基线（用于练习二 Occupancy 建模口径说明）

- **NVIDIA PTX ISA & CUDA Programming Guide（Ampere SM80 / Hopper SM90 物理上限参数）**：
  - 每个 Warp 固定为 **32 线程**（`warp_size = 32`，与 Triton `CUDAOptions.warp_size = 32` 一致）。
  - 每次全局显存合并事务的 L1/L2 Cache Line 粒度为 **128 字节**（32-byte sector × 4 sectors；128-bit 向量化加载指令 `LDG.128` 单线程一次读 16 字节，8 个连续线程即填满 128 字节）。
  - SM 资源上限（用于练习二分析模型，明确标注为公开架构参数，具体值随具体 SM 型号可配置）：
    - **A100（SM80）**：65,536 个 32-bit 寄存器／SM，单线程上限 255 寄存器，最多 64 warps/SM（2,048 线程），最多 32 CTAs/SM，可配置 Shared Memory 上限最高 164 KiB（167,936 B）/SM。
    - **H100（SM90）**：65,536 个 32-bit 寄存器／SM，单线程上限 255 寄存器，最多 64 warps/SM（2,048 线程），最多 32 CTAs/SM，可配置 Shared Memory 上限最高 228 KiB（233,472 B）/SM。
  - **边界声明**：本节所有模拟与 Occupancy 指标均在 CPU 上基于精确整数／硬件上限规则推导（不含真实 GPU 实测延迟或 `ptxas` 实际寄存器分配器的微调结果），与真实芯片 Nsight Compute（NCU）剖析结果的差异在正文第 5 节与第 8 节明确标出。
