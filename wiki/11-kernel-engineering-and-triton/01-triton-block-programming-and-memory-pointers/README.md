---
title: "Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "11-kernel-engineering-and-triton"
section: "01"
article_id: "11.01"
topics: [triton, block-spmd, pointer-arithmetic, l2-swizzling, ttir, ttgir, ptx, blocked-layout, jit-specialization]
prerequisites: ["02.02", "02.04", "02.06", "03.02"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 11 章：自定义 Kernel、Triton 与底层性能调优](../README.md) / 第 11.01 节
> 上一节：本章起点（前置建议：[第 2 章：GPU 执行模型与核心算子](../../02-gpu-and-kernels/README.md) · [第 3 章：编译、运行时与显存管理](../../03-compiler-runtime-and-memory/README.md)）
> 下一节：[11.02 非 GEMM 算子融合：RMSNorm、RoPE 与 Fused CrossEntropy](../02-fused-rmsnorm-rope-crossentropy-kernels/README.md)

> **核心结论**：CUDA 要求程序员以**单条线程（SIMT）**为粒度手写每个标量的索引、共享内存分块、Bank Conflict 规避与 `__syncthreads()` 同步；而 Triton 把编程抽象向上抬了一层，变成**块级 SPMD（Block-level SPMD）**——你写的每一份 `@triton.jit` 函数描述的是**一个线程块（CTA，即一个 Program）如何用多维指针算术与掩码搬运并计算一整块瓦片（Tile）**，而瓦片内部“哪条线程拿哪几个元素、如何拼出 128 字节合并访存（`LDG.128`）、共享内存怎么 Swizzle 防冲突、何时插入异步流水线与同步屏障”，全部交由 Triton 编译器在 **`Python AST → TTIR → TTGIR → LLIR → PTX → cubin`** 五级下降管线中自动完成。读完本节，你将能亲手算清 1D／2D 指针算术与 `mask`/`other` 语义、算出 `GROUP_SIZE_M` 如何把 8 SM 并发波次的 HBM 瓦片读取从 72 块压低到 48 块（降幅 33.3%）、看懂 TTGIR `#ttg.blocked` 的精确线程归属与 128 字节事务合并机制，并排查 JIT 特化重编译与 SM Occupancy 瓶颈。

---

## 1. 从一个真实场景开始

假设你在做大模型训练与推理优化，团队刚刚把一条包含“RMSNorm + 残差加 + 自定义门控激活”的算子链拆出来看 Profiler：PyTorch Eager 模式下它连续发射了 5 个小 Kernel，每次都要把几百 MiB 的中间激活写回 HBM 再立刻读出，SM 算力利用率不到 5%，90% 以上时间全卡在显存带宽（参见 [02.06 算子融合为什么能降访存提速](../../02-gpu-and-kernels/06-kernel-fusion/README.md)）。你决定自己写一个融合 Kernel，但立刻面临两难：

1. **直接写原生 CUDA C++ 太重、太容易写错**：哪怕只是一个带融合激活的 FP16 矩阵乘或分块归约，你要同时操心 32 线程 Warp 内的合并访存（Coalescing）、Shared Memory 双缓冲／多阶段 `cp.async` 流水线、消除 32-Bank 冲突的异或地址偏移、Tensor Core MMA 寄存器片段布局，以及每次读写共享内存之间的 `__syncthreads()`；换一块卡（A100 切到 H100/B200）往往还得重调一遍底层汇编指令。
2. **上手写 Triton 却频频踩坑**：明明只写了 30 行类似 NumPy 的 Python 代码，运行起来却遇到四个让人摸不着头脑的问题——
   - 为什么 Triton 里根本没有 `threadIdx.x`，只有一个 `tl.program_id(0)`，却能自动调动 `num_warps × 32` 条 GPU 线程？
   - 为什么漏写 `mask` 或漏写 `other=0.0`，小矩阵会直接非法访存报错或者算出一堆莫名其妙的偏差？
   - 为什么官方矩阵乘教程里要把一维 `pid` 拐弯抹角地重排成 `GROUP_SIZE_M` 分组顺序？它和 L2 Cache 到底是什么关系？
   - 为什么在变长序列推理服务里，把 `seq_len` 标成 `tl.constexpr` 或者输入指针没按 16 字节对齐，线上延迟会突然出现几百毫秒的“编译卡顿尖刺”？

这四个问题串联起来，正是整个第 11 章的底层基石。本节围绕唯一主问题层层拆解：

> **本节主问题**：Triton 的 Block 级 SPMD 编程模型、多维内存指针算术以及 `AST → TTIR → TTGIR → LLIR → PTX → cubin` 编译器管线，是如何协同把几十行 Python 代码翻译成高效、可合并访存的 GPU 机器码的？

---

## 2. 先补齐必要基础

如果读者此前只写过 PyTorch，没写过 CUDA 或 Triton，我们先不用抽象术语，直接从最朴素的“工地搬砖分工”看懂 CUDA 与 Triton 的本质差别。

### 2.1 CUDA 线程级 SIMT vs Triton 块级 SPMD：谁负责给每条线程派活？

回顾 [02.02 GPU 线程层级与并行映射](../../02-gpu-and-kernels/02-gpu-parallel-mapping/README.md)，NVIDIA GPU 的硬件执行层级自顶向下分为三层：

- **Grid（网格）**：一次 Kernel 启动派发的全部线程块集合，会被硬件调度器分配到 GPU 的所有 **SM（流多处理器，Streaming Multiprocessor）** 上并行执行。
- **CTA / Thread Block（线程块）**：调度到单个 SM 上的工作单元，内部共享一块高速片上 **Shared Memory（SRAM）**，包含若干个 Warp。
- **Warp（线程束）与 Thread（线程）**：硬件真正发射指令的最小单元，NVIDIA GPU 上固定由 **32 条线程（Lane `0..31`）** 组成，以 SIMT（单指令多线程）方式锁步执行。

现在假设我们要把两个长度为 $N = 1000$ 的向量 `x` 和 `y` 相加写入 `out`：

1. **在 CUDA C++（线程级 SIMT）里，你是“包工头直接管到每一个工人”**：
   - 你写的代码站在**单条线程**的视角，算出自己的标量编号 `int idx = blockIdx.x * blockDim.x + threadIdx.x;`；
   - 如果 `idx < N`，这条线程自己去读 1 个标量 `x[idx]` 和 `y[idx]`，算 1 次加法，写回 1 个标量 `out[idx]`；
   - 一旦进入矩阵乘（[02.04 GEMM 分块](../../02-gpu-and-kernels/04-gemm-tiling/README.md)），你必须亲自把 Shared Memory 分成小格，亲手指定 `threadIdx.x = 0..31` 各自搬运哪 4 个元素以保证连续地址合并访存，再显式插入 `__syncthreads()` 等待全部线程搬完。

2. **在 Triton（块级 SPMD）里，你变成了“项目经理只管到每一个施工队（CTA）”**：
   - **SPMD（Single Program, Multiple Data，单程序多数据）** 在 Triton 中特指：**每个 Program 实例对应 GPU 上的 1 个 CTA（线程块），由 `num_warps × 32` 条硬件线程共同执行，但程序员眼里根本看不到 `threadIdx.x`**！
   - 你唯一需要查的编号是 **`tl.program_id(axis)`**（等价于 CUDA 的 `blockIdx.x / y / z`），拿它定位当前 Program 负责的那一整块**瓦片（Tile，静态形状的 1D/2D/nD 块）**；
   - 瓦片内部的所有操作都写成**整块向量／矩阵表达式**（如 `x = tl.load(x_ptr + offs, mask=mask)`、`acc = tl.dot(a, b, acc)`）；
   - **分工边界被彻底切开**：
     - **程序员负责块间（Inter-CTA）并发与算法分块**：决定 Grid 有多少个 Program、每个 Program 处理多大瓦片（`BLOCK_M × BLOCK_N`）、Program 之间的 L2 调度顺序（`GROUP_SIZE_M`）以及访存边界掩码（`mask`/`other`）。
     - **Triton 编译器负责块内（Intra-CTA）硬件映射**：自动把一块瓦片拆给 `num_warps × 32` 条线程，自动推导能触发 `LDG.128` 的线程布局、分配 Shared Memory 与 Bank-Conflict-Free Swizzle、调度软件流水线（`num_stages`）并插入同步屏障。

下表总结两种编程模型在职责划分上的核心差异（源自 Tillet 等人 MAPL 2019 开山论文与 Triton 3.9.0 实际实现，参见 [paper-notes.md](evidence/paper-notes.md)）：

| 维度 | CUDA C++（线程级 SIMT） | Triton（块级 SPMD） |
| --- | --- | --- |
| 程序员编程视角 | **1 条线程**处理 1 个（或几个）标量 | **1 个 Program（= 1 个 CTA）** 处理一整块静态形状 Tile |
| 暴露的并发坐标 | `blockIdx` + `threadIdx` + `warp/lane` | 仅暴露 `tl.program_id(axis)`（对应 `blockIdx`） |
| 瓦片尺寸约束 | 任意，但需手工对齐线程数 | `BLOCK_M` / `BLOCK_N` / `BLOCK_K` 必须为编译期常量（`tl.constexpr`）且通常要求 2 的幂 |
| 全局显存合并访存 | 程序员手工安排相邻 `threadIdx.x` 访问相邻地址 | 编译器在 TTGIR `CoalescePass` 自动分配 `#ttg.blocked` 布局 |
| 共享内存与同步 | 手工声明 `__shared__`、手写 padding/swizzle 与 `__syncthreads()` | 编译器在 `make_ttgir` / `make_llir` 自动分配、`#ttg.swizzled_shared` 消冲突并插 `membar` |
| 细粒度控制上限 | 最高（可直写内联 PTX、手控任意 Warp 角色分工） | 受编译器 Pass 表达力约束（近年通过 Gluon 方言与 Warp Specialization 持续补齐） |

### 2.2 为什么 Triton 要求瓦片尺寸是 `tl.constexpr` 且为 2 的幂？

初学者第一次写 Triton 最常遇到的报错之一，是把 `BLOCK_SIZE` 当普通整数传进 `tl.arange(0, BLOCK_SIZE)`，编译器直接拒收。背后有两个硬性原因：

1. **静态寄存器分配需要编译期已知形状**：GPU 寄存器文件不支持像内存那样的动态指针下标（寄存器号直接编码在 SASS 指令位域里）。Triton 必须在把 Python AST 转成 TTIR 时就知道瓦片的精确大小（例如 256 个元素），才能在 TTGIR 阶段把这 256 个元素静态切分到 `num_warps × 32` 条线程各自的寄存器里。标注 `BLOCK_SIZE: tl.constexpr` 就是告诉 JIT：把它当编译期常量折叠进 IR。
2. **2 的幂让地址映射与布局代数化简为纯位运算**：在 Triton 的 TTGIR `LinearLayout` 体系下（`lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp`），`sizePerThread`、`threadsPerWarp`、`warpsPerCTA` 均为 2 的幂，整块瓦片的坐标拆解全部变成零开销的按位与（`&`）和移位（`>>`），而非昂贵的整数除法与取模。

---

## 3. 用具体例子走一遍

现在我们放下抽象概念，用 **5 组能亲手数清楚的完整数字例子**，从 1D 向量加一路走到 2D 矩阵指针、L2 Cache Swizzling、TTGIR 线程合并访存和 JIT 重编译，并结合端到端编译架构图把全链路串起来。下文每一个精确数值均已由本节 CPU 模拟器复算验证（见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）。

### 3.1 例子一：1D 向量加的指针算术与尾块掩码（`N = 1000, BLOCK_SIZE = 256`）

在 Triton 里，传入 Kernel 的张量 `x` 会被运行时自动解包成指向首元素的**标量基指针 `x_ptr`**（`!tt.ptr<f32>`）。假设向量长度 `N = 1000`，每个 Program 处理的瓦片大小 `BLOCK_SIZE = 256`：

1. **计算 Grid 大小**：需要启动的 Program 个数为 $\lceil 1000 / 256 \rceil = 4$ 个，即 `grid = (4,)`，`pid` 依次取 `0, 1, 2, 3`。
2. **在每个 Program 里构造“指针块”**：
   - `offs = pid * 256 + tl.arange(0, 256)` 生成一个长度为 256 的一维偏移向量；
   - `x_ptr + offs` 把标量基指针广播成**包含 256 个内存地址的指针向量**（单位为元素个数，编译器自动乘以 `sizeof(dtype)` 字节数）。
3. **检查 4 个 Program 的精确覆盖范围与掩码 `mask = offs < 1000`**：

| `pid` | `block_start = pid * 256` | `offs` 范围 | 有效 Lane（`mask == True`） | 越界被屏蔽 Lane（`mask == False`） |
| --- | --- | --- | --- | --- |
| `0` | `0` | `0 .. 255` | `0 .. 255`（256 个） | 0 个 |
| `1` | `256` | `256 .. 511` | `256 .. 511`（256 个） | 0 个 |
| `2` | `512` | `512 .. 767` | `512 .. 767`（256 个） | 0 个 |
| `3`（尾块） | `768` | `768 .. 1023` | `768 .. 999`（232 个） | **`1000 .. 1023`（24 个，触发保护）** |

> **初学者高频误区澄清：`tl.load(ptr, mask=mask)` 如果不传 `other` 参数，被掩码掉的 24 条 lane 会自动填 `0.0` 吗？**
> **不会！** 当 `mask=False` 时，硬件虽然被阻止去真实访问越界地址（避免触发 GPU `illegal memory access` 崩溃），但若未指定 `other`，那些被屏蔽位置在寄存器里保留的是**未定义值（undefined）**。
> - 在纯逐元素向量加里，只要后续 `tl.store(..., mask=mask)` 同样把这 24 条 lane 拦住不写回内存，不传 `other` 不会破坏输出（官方 `01-vector-add.py:50-54` 因此省略了 `other`）；
> - **但在规约（`tl.sum` / `tl.max`）或矩阵乘（`tl.dot`）里，不传 `other` 是致命 Bug！** 未定义垃圾值（甚至可能是 `NaN`）会直接混入累加器污染全部有效输出——求和与 `tl.dot` 必须写 `other=0.0`，求最大值（如 Softmax）必须写 `other=-float("inf")`。

### 3.2 例子二：2D 非连续步长矩阵指针算术与广播（`M=5, N=6, K=7`）

真实深度学习张量常常不是紧致连续的（例如切片视图、对齐 padding 后的行步长，或转置后的列主序矩阵）。因此 Triton 不假设矩阵按紧凑行主序排布，而是把每个维度的**步长（stride，单位：元素数）**显式传进 Kernel：对于任意 2D 矩阵 $A$，逻辑坐标 $(r, k)$ 对应的线性内存偏移永远是：
$$\text{offset}_A(r, k) = r \cdot \text{stride}_{am} + k \cdot \text{stride}_{ak}$$

现在用一组极小的非对齐数字亲手走一遍：
- 设 $A$ 逻辑形状为 `(M=5, K=7)`，但每行在内存中按 8 个元素对齐补齐，因此 `stride_am = 8, stride_ak = 1`；
- 设 $B$ 逻辑形状为 `(K=7, N=6)`，采用列主序存储且每列按 9 个元素对齐，因此 `stride_bk = 1, stride_bn = 9`；
- 取瓦片大小 `BLOCK_M = 4, BLOCK_N = 4, BLOCK_K = 4`，则网格为 `num_pid_m = cdiv(5, 4) = 2`、`num_pid_n = cdiv(6, 4) = 2`，共 **4 个 Program**，沿 $K$ 维循环 `cdiv(7, 4) = 2` 步（`k_idx = 0, 1`）。

看 `pid_m = 1, pid_n = 1`（右下角尾块 Program）在 `k_idx = 1`（第二个 K 步）时如何用 **NumPy 风格广播**构造 `[4, 4]` 指针矩阵：
1. 行坐标向量：`offs_m = 1 * 4 + [0, 1, 2, 3] = [4, 5, 6, 7]`，通过 `offs_m[:, None]` 扩成列向量（形状 `[4, 1]`）；
2. K 坐标向量：`offs_k = 1 * 4 + [0, 1, 2, 3] = [4, 5, 6, 7]`，通过 `offs_k[None, :]` 扩成行向量（形状 `[1, 4]`）；
3. 广播相加得到 `a_ptrs = a_ptr + offs_m[:, None] * 8 + offs_k[None, :] * 1`（形状 `[4, 4]`）：
   - 第 0 行（`r=4`）：地址偏移 `[36, 37, 38, 39]`，其中只有 `k=4, 5, 6`（偏移 `36, 37, 38`）合法，`k=7`（偏移 `39`）越过 `K=7`；
   - 第 1–3 行（`r=5, 6, 7`）：地址偏移 `44..63`，全部越过 `M=5`（且超出 `5 × 8 = 40` 的缓冲区长度！）；
4. 二维联合掩码：`a_mask = (offs_m[:, None] < 5) & (offs_k[None, :] < 7)`，16 个位置里仅左上 `1 × 3 = 3` 个为 `True`，其余 13 个被安全屏蔽并填 `other=0.0`。

在本节练习一的 CPU 模拟器中（`M=5, N=6, K=7, stride_am=8, stride_bk=8, BM=BN=BK=4`），带掩码执行时共精确拦截 **58 条 A 越界 lane、44 条 B 越界 lane 与 34 条 C 写回越界 lane**，输出与参考矩阵乘的最大绝对误差为 **`0.0`**；而一旦将 `use_mask=False` 关闭掩码，程序立刻在越界地址触发 `IndexError`（精确对应 GPU 上的非法访存 Fault）。

> **细读官方教程的工程细节**：打开 Triton 官方 `03-matrix-multiplication.py:291-307`，你会发现它并没有写 `(offs_am[:, None] < M)`，而是写成了：
> ```python
> offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
> offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
> ```
> **为什么要取 `% M` 和 `% N`？** 因为 `offs_am % M` 把越界的行号“回绕”到合法的 `0..M-1` 行，这样在最热的内层 `for k` 循环里，读 A 和 B 时就**只需要判断一维 `K` 边界**（`mask=offs_k[None, :] < K - k * BLOCK_SIZE_K`），省掉了二维掩码的计算开销与谓词寄存器压力；至于那些越界行多算出来的脏累加值，在循环结束后写回 C 时会被二维 `c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)` 精准丢弃！注意这个技巧只适合无副作用的**只读加载**，写回 C 绝对不能取模（否则会覆写第 0 行合法结果！）。

### 3.3 例子三：2D GEMM L2 Cache Swizzling（`M=1024, N=1024, K=1024, BM=BN=BK=128`）

光把矩阵分块算对还不够快。矩阵乘 $C = A \times B$ 的输出网格有 `num_pid_m × num_pid_n` 个独立 Program，硬件通常大致按 `pid = 0, 1, 2, ...` 的顺序把它们一波波派发给各 SM。**不同 `pid` 映射顺序，会剧烈改变同一波次并发 Program 对片上 L2 Cache 的命中率！**

来看一个刚好能全部画出来的例子：设 $M = N = K = 1024$，`BLOCK_M = BLOCK_N = BLOCK_K = 128`，于是网格是 **`8 × 8` 共 64 个 Program**，每个 Program 沿 $K$ 维要迭代 **`8` 个 K-tile**。假设机器当前一个并发波次同时在跑 **`wave_size = 8` 个 Program**（例如 8 个 SM 各驻留 1 个 CTA），每个 Program 逻辑上都要读 8 块 A + 8 块 B = 16 块瓦片，所以一个波次逻辑总需求是 **`8 × 16 = 128` 次瓦片读**。如果 L2 能装下当前波次共享的瓦片，我们比较三种 `GROUP_SIZE_M` 映射：

1. **朴素行主序（`GROUP_SIZE_M = 1`）**：
   - Wave 0 执行 `(0,0), (0,1), (0,2), (0,3), (0,4), (0,5), (0,6), (0,7)`（第 0 整行）；
   - 这 8 个 Program 共享了 **1 行 A（`pid_m=0`）**，但要读 **8 列完全不同的 B（`pid_n=0..7`）**；
   - 每个 K 步需要从 HBM 拉取 `1 + 8 = 9` 块唯一瓦片，全 8 个 K 步共需 **`9 × 8 = 72` 次 HBM 瓦片读**，L2 命中率为 $(128 - 72)/128 = \mathbf{43.75\%}$。
2. **超块分组 Swizzling（`GROUP_SIZE_M = 4`）**：
   - 按官方公式（`03-matrix-multiplication.py:264-269`），每 `GROUP_SIZE_M = 4` 行组成一个“超行组”，组内按**列主序**编号：
     - Wave 0 执行 `(0,0), (1,0), (2,0), (3,0), (0,1), (1,1), (2,1), (3,1)`——恰好拼成一个 **`4 × 2` 的紧凑矩形**！
   - 这 8 个 Program 只需读 **4 行 A（`pid_m=0..3`）** 与 **2 列 B（`pid_n=0..1`）**；
   - 每个 K 步从 HBM 拉取的唯一瓦片数骤降到 **`4 + 2 = 6` 块**，全 8 个 K 步仅需 **`6 × 8 = 48` 次 HBM 瓦片读**！相比行主序，**HBM 瓦片读取直降 33.33%（72 → 48）**，L2 命中率跃升至 $(128 - 48)/128 = \mathbf{62.50\%}$！
3. **反直觉陷阱：`GROUP_SIZE_M = 8` 反而变差！**
   - 当 `GROUP_SIZE_M = 8` 时，Wave 0 变成一整列 `(0,0), (1,0), ..., (7,0)`（`8 × 1` 细长条），要读 **8 行 A + 1 列 B = 9 块**，全 K 共 **72 次 HBM 读**，和 `GROUP_SIZE_M = 1` 一样差！

背后的几何规律极其优雅：对于同一波次并发的 $W$ 个 CTA，若它们在输出网格上覆盖 $m$ 行 $\times$ $n$ 列（$m \cdot n = W$），每 K 步从 HBM 读取的唯一瓦片数正好是矩形半周长 $m + n$。由均值不等式 $m + n \ge 2\sqrt{W}$，**只有当并发波次尽量接近正方形（$m \approx n \approx \sqrt{W}$）时，L2 复用率才达到最大**！这也完美复现了 Triton 官方教程（`03-matrix-multiplication.py:137-140`）的 `9 × 9` 网格示例：并发 9 个块时，`GROUP_SIZE_M = 1` 需读 `(1 + 9) × 9 = 90` 块，而 `GROUP_SIZE_M = 3`（`3 × 3` 正方形）仅需 `(3 + 3) × 9 = 54` 块（降幅 40%）。

### 3.4 例子四：TTGIR `#ttg.blocked` 线程布局与 128 字节合并访存（`LDG.128`）

现在进入最关键的“黑盒拆解”：既然程序员没写 `threadIdx.x`，Triton 编译器进入 TTGIR 后，到底怎么把一个 `32 × 16` 的 FP32 瓦片分配给 `num_warps = 4`（共 128 条线程）？

答案就写在 TTGIR 的类型注解里——一个典型的阻塞布局编码长这样：
```mlir
#blocked = #ttg.blocked<{
  sizePerThread = [1, 4],
  threadsPerWarp = [8, 4],
  warpsPerCTA = [4, 1],
  order = [1, 0]
}>
```

四个参数含义极其直白，从内到外正好对应硬件的“寄存器 → 线程（Lane）→ 线程束（Warp）”三层：
- `sizePerThread = [1, 4]`：每条硬件线程持有 `1 行 × 4 列 = 4` 个连续 FP32 元素（共 $4 \times 4\text{ B} = \mathbf{16\text{ B}}$，恰好装进一条 128-bit 向量加载指令 **`LDG.128`**）；
- `threadsPerWarp = [8, 4]`：单个 Warp 的 32 条线程排成 `8 行 × 4 列` 的二维网格，覆盖一块 `(1×8) × (4×4) = 8 × 16` 的子瓦片；
- `warpsPerCTA = [4, 1]`：单个 CTA 的 4 个 Warp 沿行方向排成 `4 × 1`，合起来刚好覆盖 `(8×4) × (16×1) = 32 × 16` 的完整瓦片（如果瓦片更大，例如 `64 × 32`，则按 `(2, 2)` 重复平铺）；
- `order = [1, 0]`：**最内层最快变化的维度排在最前面**——dim 1（列）变化最快，dim 0（行）变化较慢。

对照 Triton 源码 `BlockedEncodingAttr::toLinearLayout`（`LinearLayoutConversions.cpp:854-863`）与 `identityStandardND`（`LayoutUtils.cpp:238-254`），我们可以写出 100% 精确的坐标公式（以 `order = [1, 0]` 为例）：
$$\text{warp}_r = \lfloor \text{warp\_id} / \text{wpc}_1 \rfloor, \quad \text{warp}_c = \text{warp\_id} \bmod \text{wpc}_1$$
$$\text{lane}_r = \lfloor \text{lane\_id} / \text{tpw}_1 \rfloor, \quad \text{lane}_c = \text{lane\_id} \bmod \text{tpw}_1$$
$$\text{row} = (\text{warp}_r \cdot \text{tpw}_0 + \text{lane}_r) \cdot \text{spt}_0 + r_0, \quad \text{col} = (\text{warp}_c \cdot \text{tpw}_1 + \text{lane}_c) \cdot \text{spt}_1 + r_1$$

代入具体 `(warp_id, lane_id)` 验算（FP32，紧致行主序 `row_stride = 16, col_stride = 1, base_byte_offset = 0`）：
- **`(warp 0, lane 0)`**：`lane_r = 0, lane_c = 0` → 持有 **`(0, 0), (0, 1), (0, 2), (0, 3)`**（字节 `0..15`）；
- **`(warp 0, lane 1..3)`**：依次持有 `(0, 4..7)`, `(0, 8..11)`, **`(0, 12..15)`**（字节 `16..63`）；
- **`(warp 0, lane 4..7)`**：`lane_r = 1, lane_c = 0..3` → 持有 **`(1, 0..3)` 到 `(1, 12..15)`**（字节 `64..127`）；
  - **关键观察**：`lane 0..7` 8 条相邻线程的一次 `LDG.128` 恰好拼满一整条 **`128 字节` Cache Line（`[0, 128)`）**，零字节浪费！
- 整个 Warp 0（`lane 0..31`，覆盖第 `0..7` 行共 512 字节）在**仅 1 条 `LDG.128` 指令**内，精准命中 **4 条 128 字节 Cache Line（16 个 32 字节 Sector）**；
- **`(warp 1, lane 0)`**：`warp_r = 1, warp_c = 0` → 从 **`(8, 0)..(8, 3)`** 开始接管第 `8..15` 行；全 CTA 4 个 Warp 加载整块 2,048 B 瓦片只需 **4 条 Warp 加载指令、16 次 128 B 事务，128 B 行利用率与 32 B Sector 利用率均为 100.0%**！

现在看看**两种典型失配**会带来多惨重的带宽惩罚（数据全部来自本节 `evaluate_coalesced_transactions` 实测）：

| 访存配置场景（FP32, 4 B/elem） | 编译器生成指令 | 全 CTA Warp 指令数 | 按指令计 LSU 128 B 事务数 | 128 B 行有效利用率 | 根因分析 |
| --- | --- | --- | --- | --- | --- |
| `32×16`, `stride=16`, `base=0`（`spt=[1,4], tpw=[8,4], order=[1,0]`） | **`LDG.128`** | **4** | **16** | **100.0%** | 16 B 对齐 + 连续列向量化，8 条 lane 严丝合缝填满 128 B 行 |
| 同上，但 `base=+4 B`（丢失 `tt.divisibility=16`！） | **`LDG.32`** | **16（4×）** | **68（4.25×）** | **23.5%** | 无法发 `LDG.128` 退化为 4 条 `LDG.32`；且跨 128 B 边界，指令与 LSU 事务数双暴涨（注：后 3 次 `LDG.32` 虽可在 L1 命中缓存，但仍产生 4× LSU 发射与跨行额外事务） |
| `32×32`, `stride=1024`, `spt=[1,4], tpw=[4,8], order=[1,0]` | **`LDG.128`** | **8** | **32** | **100.0%** | 单行 8 条 lane × 16 B = 128 B，即使大矩阵行步长 1024 仍保持 100% 行合并 |
| `32×32`, `stride=1024`, 错配 `spt=[4,1], tpw=[8,4], order=[0,1]` | **`LDG.32`** | **32（4×）** | **256（8×）** | **12.5%** | 线程内 4 元素沿大步长行方向分布，无法向量化且每条指令打散到 8 条不同 Cache Line |

### 3.5 例子五：从 Python 到 `cubin` 的编译与执行全链路图解

下图完整串起了我们在第 2、3 节建立的直觉与下一节将逐行阅读的 Triton 3.9.0 源码路径（图源保存于 [figures/triton-compilation-and-block-spmd.mmd](figures/triton-compilation-and-block-spmd.mmd)）：

```mermaid
flowchart TD
    PY["Python @triton.jit Kernel (Block-SPMD: tl.program_id, pointer blocks, mask/other)"]
    JIT["JIT Runtime Binder (jit.py + specialize.cc: constexpr, val==1, %16 divisibility -> cache_key)"]
    HIT{"In-Memory / Disk Cache Hit?"}
    LAUNCH["Launch cubin on GPU Grid (1 Program = 1 CTA = num_warps x 32 Threads)"]

    AST["ASTSource.make_ir -> ast_to_ttir (Parse Python AST with constexprs & tt.divisibility)"]
    TTIR["TTIR (make_ttir: inline, rewrite_tensor_desc if SM<90, combine, CSE, loop_unroll)"]
    TTGIR["TTGIR (make_ttgir: convert_to_ttgpuir, #ttg.blocked coalesce, CGA layout, MMA, pipeline/TMA)"]
    LLIR["LLIR (make_llir: warp_groups, smem/tmem alloc, membar, NVVM -> LLVM IR + O3)"]
    PTX["PTX (make_ptx: llvm.translate_to_asm -> nvptx64-nvidia-cuda)"]
    CUBIN["cubin (make_cubin: ptxas --gpu-name=sm_XX -> GPU SASS binary)"]

    PY --> JIT
    JIT --> HIT
    HIT -- "Yes (Reuse CompiledKernel)" --> LAUNCH
    HIT -- "No (Cache Miss -> compile)" --> AST
    AST --> TTIR
    TTIR --> TTGIR
    TTGIR --> LLIR
    LLIR --> PTX
    PTX --> CUBIN
    CUBIN --> LAUNCH
```

---

## 4. 从原理走到当前代码

本节所有源码追踪均基于 **`triton-lang/triton`** `origin/main` 固定提交 [`34bdf98639681467f02cc723f771cc6c7c3c37eb`](https://github.com/triton-lang/triton/commit/34bdf98639681467f02cc723f771cc6c7c3c37eb)（`python/triton/__init__.py` 声明 `__version__ = '3.9.0'`，拉取时间 `2026-12-02T15:23:12+08:00`），本地逐行摘录归档于 [evidence/upstream/triton/](evidence/upstream/triton/SOURCE_METADATA.json)。读每段源码前，我们先明确它要回答前文的哪一个具体问题。

### 4.1 入口与缓存：`fn[grid](*args)` 怎样决定命中缓存还是触发编译？

> **本段源码回答**：在 Python 里敲下 `add_kernel[grid](x, y, out, n, BLOCK_SIZE=256)` 时，为什么第一次慢、第二次快？到底哪些参数变化会击穿 JIT 缓存触发重编译？

在 [`python/triton/runtime/jit.py`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/runtime/jit.py#L371-L378) 中，`KernelInterface.__getitem__` 把 `fn[grid]` 包装成一个捕获 `grid` 的代理函数，调用它就会进入 [`JITFunction.run`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/runtime/jit.py#L744-L799)：

1. **高速参数绑定器（`binder`）**：为避免每次发射 Kernel 都跑昂贵的 Python `inspect.signature.bind`，[`create_function_from_signature`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/runtime/jit.py#L406-L466) 在首次初始化设备缓存时用 `exec` 生成专属绑定函数，为每个参数调用 C++ 实现的 **`native_specialize_impl`**（定义于 [`python/src/specialize.cc`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/src/specialize.cc#L297-L405)）：
   - **`tl.constexpr` 参数**（`jit.py:418-419`）：直接记录 `("constexpr", value)`——**每传一个新的常量值就生成一个新的缓存键并重编译**。
   - **整数参数**（`specialize.cc:297-339`）：
     - 若开启默认特化且 `val == 1`：直接升格为 `("constexpr", 1)`（即 `equal_to_1` 特化——比如连续张量的最后一维 `stride == 1` 直接在编译期折叠消除乘法！）；
     - 否则根据范围判为 `i32`／`i64`／`u64`，当 `align=True` 且 `(val & 15) == 0`（被 16 整除）时记录特化标记 `"D"`，否则记录 `""`。
   - **张量指针参数**（`specialize.cc:341-398`）：提取元素 dtype 拼成 `*fp16`／`*fp32`，当 `align=True` 且 `(data_ptr & 15) == 0`（16 字节对齐）时记录 `"D"`，否则记录 `""`。
   - **非 `constexpr` 的 `float` 与 `bool`**（`jit.py:427-434`）：不做运行时特化，直接跳过。
2. **特化标记如何变成编译器属性**：在缓存未命中进入 `_pack_args`（`jit.py:738-740`）时，`"D"` 经由 [`BaseBackend.parse_attr`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/backends/compiler.py#L75-L81) 翻译为 MLIR 函数参数属性 **`[["tt.divisibility", 16]]`**！这就是前面例子四里 `LDG.128` 得以合法生成的源头——编译器靠 `tt.divisibility = 16` 与 `AxisInfo` 数据流分析（[`include/triton/Analysis/AxisInfo.h`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/include/triton/Analysis/AxisInfo.h#L49-L97) 里的 `contiguity`、`divisibility`、`constancy`）证明 16 字节对齐恒成立。
3. **两级缓存与防并发重复编译**：`JITFunction.run` 先查进程内 `kernel_cache[key]`（`jit.py:768-769`）；未命中再构造 `ASTSource` 调用 [`compile`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/compiler/compiler.py#L227-L293) 查磁盘 `FileCacheManager`（支持文件锁防多进程并发重复编译），只有两级全未命中才真正走五级下降管线。

### 4.2 五级下降管线：`AST → TTIR → TTGIR → LLIR → PTX → cubin` 逐层解耦了什么？

> **本段源码回答**：为什么 Triton 不直接从 Python AST 翻译成 PTX，而要切出 TTIR、TTGIR、LLIR 这三层 MLIR 中间表示？每一层分别加进了什么硬件知识？

打开 [`python/triton/compiler/compiler.py`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/compiler/compiler.py#L304-L366) 与 [`third_party/nvidia/backend/compiler.py`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L661-L674)，编译主循环极其清晰：`backend.add_stages(stages, options, src.language)` 依次注册了 5 个核心阶段：

```python
# third_party/nvidia/backend/compiler.py:661-671 (triton @ 34bdf986)
stages["ttir"]  = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
stages["llir"]  = lambda src, metadata: self.make_llir(src, metadata, options, capability)
stages["ptx"]   = lambda src, metadata: self.make_ptx(src, metadata, options, self.target.arch)
stages["cubin"] = lambda src, metadata: self.make_cubin(src, metadata, options, self.target.arch)
```

每向下走一层，编译器就多引入一类“硬件约束”，把复杂问题正交拆解：

| 阶段 | 源码入口（固定 commit） | 这一层“知道什么 / 不知道什么” | 核心优化 Pass 与关键产物 |
| --- | --- | --- | --- |
| **0. AST → 初始 TTIR** | [`ASTSource.make_ir`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/compiler/compiler.py#L79-L82) → `ast_to_ttir` | 知道 Python 控制流、`constexpr` 折叠值与 `tt.divisibility`；**完全不知道 Warp、线程或 Shared Memory** | 把块级运算翻译为 MLIR `triton` Dialect（`tt.splat`、`tt.addptr`、`tt.load`、`tt.dot`） |
| **1. TTIR 优化** | [`CUDABackend.make_ttir`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L292-L305) | 依然停留在**机器无关的块级语义**，只按算力代际决定是否提前重写 Tensor Descriptor | `add_inliner`；**若 `capability // 10 < 9`（非 Hopper/Blackwell）运行 `add_rewrite_tensor_descriptor_to_pointer`**；`add_combine`、`add_reorder_broadcast`、CSE、DCE、`add_loop_unroll` |
| **2. TTGIR（核心魔法层）** | [`CUDABackend.make_ttgir`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L308-L393) | **首次引入 GPU 并行层级**（`num_warps`、`warp_size=32`、`num_ctas`、`num_stages`、`maxnreg`）与每张量的分布式布局编码 | `add_convert_to_ttgpuir` → **`add_coalesce`**（推导 `#ttg.blocked` 合并布局）→ `add_assign_cga_layouts` → **`add_accelerate_matmul`**（Tensor Core MMA/WGMMA）→ `add_optimize_dot_operands`（插入 `#ttg.swizzled_shared` 消 Bank Conflict）→ **`add_hopper_warpspec` / `add_warp_specialize` + `add_pipeline`**（多阶段异步预取流水线）→ **`add_tma_lowering`**（SM90+ TMA 硬件指令） |
| **3. LLIR** | [`CUDABackend.make_llir`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L423-L545) | 消除块级张量抽象，**彻底展开为每条线程的标量／向量寄存器操作与显式地址字节偏移** | `add_allocate_shared_memory_nv`（按生命周期复用共享内存，写回 `metadata["shared"]`）、`add_allocate_tensor_memory`（Blackwell TMEM）、`add_membar`（自动插入最小化同步屏障）、`add_to_llvmir`、`add_nvvm_to_llvm`、链接 `libdevice` 并运行 `LLVM O3` 优化 |
| **4. PTX** | [`CUDABackend.make_ptx`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L547-L575) | 生成 NVIDIA 虚拟汇编指令集（`nvptx64-nvidia-cuda`），仍保有虚拟无限寄存器 | `llvm.translate_to_asm`（可选 `sched4reg`、`disable_lsr`、`enable_fp_fusion`），正则修正 `.version` 与 `.target sm_XX` |
| **5. cubin** | [`CUDABackend.make_cubin`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L577-L659) | 调用 NVIDIA 官方闭源汇编器 **`ptxas`** 完成物理寄存器分配、指令重排与 SASS 机器码生成 | 执行 `ptxas --gpu-name=sm_XX ... -o fbin`（支持 `TRITON_DUMP_IR=1` 同时用 `get_sass` 反汇编出 `.sass` 供人工剖析） |

> **关键配置约束（源码直接核验）**：在 [`CUDAOptions`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/compiler.py#L119-L175) 中，默认配置为 `num_warps=4, num_ctas=1, num_stages=3, warp_size=32`，且 `__post_init__` 强制断言 **`is_power_of_two(num_warps)`** 与 **`is_power_of_two(num_ctas)`**。

### 4.3 TTGIR 合并与防冲突机制：`CoalescePass`、`CGAEncodingAttr` 与 `SwizzledSharedEncoding`

> **本段源码回答**：编译器是怎么自动挑出 `#ttg.blocked` 并且避免 Shared Memory Bank Conflict 的？历史资料里常提到的 `CTALayout` 在现代 Triton 里变成了什么？

1. **自动合并访存（[`Coalesce.cpp`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp#L71-L121)）**：
   - `CoalescePass` 首先对整个模块运行 `ModuleAxisInfoAnalysis`，算出每个指针张量沿各维度的连续元素长度 `contiguity[d]` 与对齐整除度 `divisibility[d]`（例如知道 `a_ptr` 16 字节对齐且 `offs_k` 步长为 1，即可推出每 4 个 FP32 连续且 16 B 对齐）；
   - 随后遍历所有访存操作（`tt.load`/`tt.store` 及 Tensor Descriptor 操作），选出最高可达 128-bit（`128 / bitwidth` 个元素）的 `sizePerThread` 与最优 `order`，构造新的 `#ttg.blocked` 布局 `L2`，并在前后插入布局转换（随后由 `add_remove_layout_conversions` 尽量消除冗余转换）。
2. **从 `CTALayout` 到 `CGAEncodingAttr` + `LinearLayout`**：
   - 早期 Triton 2.x/3.0 的文本 IR 在 `#ttg.blocked` 末尾带 `CTALayout` 参数；而在当前 Triton 3.9.0 中（[`TritonGPUAttrDefs.td:853-863`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L853-L863) 与 [`CGAEncodingAttr.td:14-41`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/include/triton/Dialect/TritonGPU/IR/CGAEncodingAttr.td#L14-L41)），它已统一演进为基于 $\mathbb{F}_2$ 线性代数的 **`CGAEncodingAttr`（`CGALayout`）**（描述 Cooperative Grid Array / Hopper Cluster 内多 CTA 的切分；单 CTA 时在文本 IR 中省略）。
3. **自动消除 Shared Memory Bank Conflict（[`TritonGPUAttrDefs.td:28-108`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L28-L108)）**：
   - Shared Memory 按 4 字节步进分成 32 个 Bank；若同一 Warp 的 32 条线程同时按列读取转置后的矩阵瓦片，很容易全部撞进同一个 Bank（32-way Bank Conflict，吞吐暴跌 32 倍）。
   - Triton 在 `SwizzledSharedEncodingAttr`（`#ttg.swizzled_shared<{vec, perPhase, maxPhase, order}>`）里通过位异或重映射逻辑坐标到物理列：`out_col = ((c // vec) ^ ((r // perPhase) % maxPhase)) * vec + (c % vec)`，让原本落在同一列的各行元素均匀散开到不同 Bank，程序员无需手算一行异或公式。

### 4.4 现代 Triton 的块访存 API 演进与 `torch.compile` 生态衔接

很多 2023–2024 年的中文博客仍在教大家用 `tl.make_block_ptr` 与 `tl.advance`，**但在我们核验的 Triton 3.9.0 主干代码中，这两个 API 已经被正式移除！**

- 在 [`python/triton/language/core.py:2532-2551`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/language/core.py#L2532-L2551) 中，调用 `tl.make_block_ptr` 或 `tl.advance` 会直接抛出 `NotImplementedError("Block pointers have been removed in favor of the tensor descriptor API")`。
- 取而代之的是新一代 **`tl.make_tensor_descriptor(base, shape, strides, block_shape, padding_option="zero")`**（[`core.py:2555-2580`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/language/core.py#L2555-L2580) 与 [`09-persistent-matmul.py:622-639`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/09-persistent-matmul.py#L622-L639)）：
  - **在 Hopper/Blackwell（SM90+）上**：`make_ttgir` 通过 `add_tma_lowering` 把它直接编译为硬件 **TMA（Tensor Memory Accelerator）** 异步张量拷贝指令，越界自动硬件填零、无需线程算地址与掩码；
  - **在 Ampere 及更早架构（SM < 90）上**：`make_ttir` 会在第一阶段自动运行 `add_rewrite_tensor_descriptor_to_pointer`（`third_party/nvidia/backend/compiler.py:296-297`），把它无感降级回普通多维指针算术与掩码！
  - 注意前提约束：`base` 指针与外维步长必须满足 **16 字节对齐**，且最内维必须连续（`stride[-1] == 1`）；对于不满足 16 字节对齐或含不规则 gather/scatter 索引的场景（如 MoE routing、KV Cache PagedAttention），经典的多维指针算术 + `mask`/`other` 依然是不可替代的基本功。
- **与 `torch.compile` 的关系**：当你在第 3 章（[03.02 `torch.compile` 为什么会触发重编译与图断裂](../../03-compiler-runtime-and-memory/02-torch-compile-guards/README.md)）开启 `torch.compile` 时，PyTorch 后端 **TorchInductor**（交叉核验 [`pytorch/pytorch@66485cb7` `torch/_inductor/codegen/triton.py`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/_inductor/codegen/triton.py#L310-L689)）会自动将融合后的算子图生成为标准 `@triton.jit` 函数，再完整走完上述 `AST → TTIR → TTGIR → LLIR → PTX → cubin` 管线。因此理解本节，也就打通了手写自定义 Kernel 与自动编译器后端两套体系的底层语言。

---

## 5. 工程上怎样选择与验证

写完能跑通的 Triton Kernel 只是起点，真正决定线上吞吐与尾延迟的是下面四个高频工程权衡。以下数值均区分**理论模型／CPU 模拟推导**与**实机 GPU 测量口径**（本节不含实机 GPU 微基准，GPU 实测需使用 `triton.testing.do_bench` 与 Nsight Compute 按需补齐）。

### 5.1 防止 JIT 重编译风暴：何时该用 `tl.constexpr`，何时该加 `do_not_specialize`？

在变长序列推理（Decode/Prefill batch 长度频繁抖动）中，最隐蔽的 P99 延迟灾难来自误触发 Triton JIT 重编译。我们在练习二中用一组 6 次调用序列做对照（`x_ptr` 5 次 16 B 对齐 + 第 6 次偏移 `+4 B` 非对齐；`n_elements` 依次为 `128, 144, 129, 256, 1, 128`；`stride = 1`；`BLOCK_SIZE = 256`）：

| 签名策略 | 6 次调用触发编译次数 | 命中缓存次数 | 触发重编译的调用序号 | 适用场景与代价 |
| --- | --- | --- | --- | --- |
| **误用 `n_elements: tl.constexpr`** | **6 次**（命中率 0%） | 0 | `0, 1, 2, 3, 4, 5` | **严重反模式！** 每个新序列长度都重跑全套 MLIR + `ptxas`（耗时百毫秒级）；仅将真正决定瓦片形状或静态分支的 `BLOCK_SIZE`、`ACTIVATION` 标为 `constexpr` |
| **默认特化（推荐通用默认值）** | **4 次** | 2（`144`、`256` 复用 `128`） | `0`（对齐）, `2`（129 非 16 倍数）, `4`（`n==1`）, `5`（指针非对齐） | 兼顾性能与缓存：16 的倍数共享一份 `tt.divisibility=16` 高效 `LDG.128` 版本，仅在对齐特性或 `==1` 变化时分叉 |
| **`do_not_specialize=["n_elements"]`** | **2 次**（仅因第 6 次指针非对齐分叉） | 4 | `0`, `5` | 适合输入尺寸高度随机、对首次编译延迟极度敏感的线上 Serving；代价是放弃对 `n_elements` 的 `% 16` 与 `== 1` 优化提示 |

### 5.2 Tile 大小、`num_warps`、`num_stages` 与 SM Occupancy 的三角博弈

增大 `BLOCK_M × BLOCK_N` 能提高算术强度（Arithmetic Intensity，减少 HBM 重复读），增大 `num_stages` 能用更多 Shared Memory 缓冲区掩盖全局显存延迟，但两者都会剧烈消耗单 SM 有限的物理资源（以 H100 SM90 公开参数为例：每 SM **65,536 个 32-bit 寄存器**、**最高 228 KiB = 233,472 B Shared Memory**、**最多 64 Warps / 32 CTAs**，全卡 132 SM）。练习二对 4 组典型配置的计算结果清晰展示了不同瓶颈形态（精确数据见 [results.json](evidence/runs/cpu/results.json)）：

| H100 配置场景（理论模型估算） | Grid（CTAs） | 尾块掩码浪费 | 单 SM 驻留 CTA / Warp | 理论 Occupancy | 首要资源瓶颈 | 全卡波次与量化效率 | 调优动作 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 大矩阵轻量算子（`8192²`, `128×128`, `4 warps`, `32 reg/t`, `8 KiB smem`） | `64×64`（4096） | `0.0%` | `16 / 64` | **100.0%** | `warps` + `registers` 已饱和 | `1.94` 波（`97.0%`） | 配置均衡，带宽受限算子可充分隐藏延迟 |
| 大瓦片重寄存器（`4096²`, `128×256`, `8 warps`, `192 reg/t`, `96 KiB smem`） | `32×16`（512） | `0.0%` | `1 / 8` | **12.5%** | **`registers`**（1 CTA 占 49,152 寄存器） | `3.88` 波（`97.0%`） | 若算力未打满，尝试减小瓦片或测试 `maxnreg`（警惕 **Register Spill 到 Local Memory** 导致性能崩盘！） |
| 高流水线重共享内存（`4096²`, `128×128`, `4 warps`, `96 reg/t`, `160 KiB smem`） | `32×32`（1024） | `0.0%` | `1 / 4` | **6.25%** | **`shared_memory`**（160 KiB > 228/2） | `7.76` 波（`97.0%`） | 降低 `num_stages`（如 4 → 2/3）看双 CTA 驻留能否反超单 CTA 深流水线 |
| 小矩阵过大瓦片（`300×300`, `256×256`, `4 warps`, `64 reg/t`, `32 KiB smem`） | `2×2`（4） | **65.67%** | `7 / 28` | 43.75% | `shared_memory` + **尾块与波次双浪费** | `0.0043` 波（**`0.43%`**，128 个 SM 空转！） | 立刻缩小 `BLOCK_M`/`BLOCK_N`（如降到 `32×32` 或 `64×64`），必要时引入 Split-K 增加并行 CTA 数 |

> **关键工程提醒**：**高 Occupancy ≠ 一定更快！** 对 Tensor Core 算力受限的大型 GEMM，单 SM 只驻留 1–2 个大瓦片 CTA（Occupancy 仅 12.5%–25%）但用大 `BLOCK_M × BLOCK_N` 把共享内存复用与 Tensor Core 指令发射率拉满，往往远快于小瓦片 100% Occupancy；相反，对访存受限的逐元素／RMSNorm／Softmax 算子，充足的活跃 Warp 数量与全卡 CTA 覆盖度（避免 Wave Quantization 空转）则是决定吞吐的生命线。

### 5.3 生产环境排障四件套：直接看 Triton 生成的 IR 与 SASS

当你的 Triton Kernel 比预期慢 3 倍、或者怀疑发生了非合并访存／寄存器溢出时，不要盲猜，直接打开编译器透视镜：

1. **导出五级 IR 与 SASS**：设置环境变量 `TRITON_DUMP_IR=1`（或读取 `compiled_kernel.asm["ttir" | "ttgir" | "llir" | "ptx" | "sass"]`），直接肉眼检查：
   - `.ttir` 中参数是否带有 `tt.divisibility = 16 : i32`（缺失意味着指针或步长未 16 B 对齐）；
   - `.ttgir` 中 `tt.load` 的 `#ttg.blocked` 的 `sizePerThread` 是否在连续维拉满到 `4`（FP32）或 `8`（FP16），以及是否存在循环内反复做 `ttg.convert_layout` 经过 Shared Memory 的“暗坑”；
   - `.ptx` / `ptxas` 统计日志（设置 `TRITON_PRINT_AUTOTUNING=1` 与 `knobs.nvidia.dump_ptxas_log`）中的 `Used N registers` 与 **`spill stores / spill loads`**——一旦出现非零 spill，寄存器已溢出到片外 Local Memory！
2. **用 `triton.interpret` CPU 解释器查逻辑与越界 Bug**：设置 `TRITON_INTERPRET=1` 可在 CPU 上直接用 Python 调试器单步打印 `offs`、`mask` 与中间张量，比在 GPU 上排查神秘的 `CUDA illegal memory access` 高效十倍。

---

## 6. 代码练习

本节提供两道无需 GPU、仅依赖 Python 标准库即可在普通 CPU 上运行的教学与工程分析练习，所有脚手架、参考实现、单元测试与导出脚本均归档于 [`code/`](code/README.md)。

### 练习一：建立基础模型——CPU Triton Block-SPMD 2D 指针、掩码、L2 Swizzling 与 TTGIR `#ttg.blocked` 合并访存模拟器

- **目标**：不借助 GPU，用纯 Python 精准还原 Triton Block-SPMD 的四大核心底层机制，建立“一行 Triton 代码 → 精确内存偏移与硬件事务”的直觉。
- **起始代码**：[`code/exercises.py`](code/exercises.py)
- **需要实现的函数**：
  1. `compute_swizzled_pid(pid, num_pid_m, num_pid_n, group_size_m) -> tuple[int, int]`：实现与官方 `03-matrix-multiplication.py:264-269` 完全一致的分组重排公式，正确处理末尾不足 `group_size_m` 行的尾组。
  2. `analyze_l2_swizzle_waves(num_pid_m, num_pid_n, num_k_tiles, group_size_m, wave_size) -> L2SwizzleAnalysis`：按 `wave_size` 切分并发波次，统计首波与全局的唯一 HBM 瓦片读取数和 L2 命中率。
  3. `simulate_triton_2d_matmul_programs(a_buffer, b_buffer, spec: MatmulSimSpec) -> MatmulSimulationResult`：支持任意非负步长（如行补齐与列主序）、2 的幂瓦片尺寸与 `mask`/`other` 语义；当 `use_mask=False` 且指针越界时必须主动抛出 `IndexError` 模拟 GPU 越界 Fault；同时校验所有非法输入（`NaN`/`Inf`、非严格布尔标志、非 2 的幂块尺寸、缓冲区过短）。
  4. `map_blocked_layout_ownership(tensor_shape, layout: BlockedLayoutConfig) -> BlockedLayoutOwnership`：按 Triton `BlockedEncodingAttr::toLinearLayout` 规则（`order[0]` 为最内层最快变化轴，同时作用于寄存器块、线程、Warp 与多轮平铺 `repetitions`）计算每条 `(warp_id, lane_id)` 持有的精确 `(row, col)` 列表。
  5. `evaluate_coalesced_transactions(tensor_shape, layout: BlockedLayoutConfig, memory: CoalescingMemorySpec) -> CoalescingReport`：根据正步长、自然对齐基址 `base_byte_offset` 与实际向量发射起点推导最高可达 128-bit（`LDG.128`）的合法向量宽度（支持行主序与列主序），统计全 CTA 的 Warp 加载指令数、按每次 Warp 指令发射统计的 LSU 128 字节 Cache Line 事务数与 32 字节 Sector 事务数及有效利用率。
- **验收方式**：用你的实现替换或对照 [`code/answers.py`](code/answers.py)，确保 [`code/test_answers.py`](code/test_answers.py) 全部测试通过。

<details>
<summary>详解与参考答案</summary>

1. **核心推导要点**：
   - **分组重排**：每个超组覆盖 `num_pid_in_group = group_size_m * num_pid_n` 个 Program；最后一组有效行数必须截断为 `eff_group_m = min(num_pid_m - first_pid_m, group_size_m)`，否则尾组列索引会错位甚至生成超过 `num_pid_m` 的非法行号。
   - **TTGIR 线性解码**：根据 `LayoutUtils.cpp:248-252`，`order[0]` 是最内层变化最快的维。因此当 `order == (1, 0)` 时，`dim1 = id % shape[1], dim0 = id // shape[1]`；当 `order == (0, 1)` 时，`dim0 = id % shape[0], dim1 = id // shape[0]`。
   - **向量化与对齐门控**：只有沿连续轴（`stride == 1`）且每条线程向量首地址均满足 `(base_byte_offset + elem_offset * elem_bytes) % (vec_width * elem_bytes) == 0` 时，才允许合并成 `LDG.128`（16 B）或 `LDG.64`（8 B），否则逐级折半退化至 `LDG.32`。
2. **完整参考实现**：[`code/answers.py`](code/answers.py)（`compute_swizzled_pid`、`analyze_l2_swizzle_waves`、`simulate_triton_2d_matmul_programs`、`map_blocked_layout_ownership`、`evaluate_coalesced_transactions`）。
3. **运行与校验命令**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover \
     -s wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code \
     -p "test_*.py" -v
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     wiki/11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/code/run_answers.py \
     --output-dir /tmp/triton_11_01_demo
   ```
4. **实测预期结果**（完整归档见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/unittest.txt](evidence/runs/unittest.txt)）：
   - 非对齐补齐步长矩阵乘（`5×6×7`, `stride_am=8, stride_bk=8, BM=BN=BK=4`）：拦截 `58` 个 A、`44` 个 B、`34` 个 C 越界 lane，最大绝对误差 `0.0`；
   - `8×8` 网格 `wave_size=8`：`GROUP_SIZE_M=1` 首波 HBM 瓦片读 `72`（命中率 `43.75%`），`GROUP_SIZE_M=4` 降至 **`48`**（命中率 **`62.5%`**），`GROUP_SIZE_M=8` 回升回 `72`；官方 `9×9` 教程场景精确复现 **`90` vs `54`**；
   - `#ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[8,4], warpsPerCTA=[4,1], order=[1,0]}>`：`base=0` 生成 `LDG.128`（4 条 Warp 指令、16 次 128 B 事务、100% 效率），`base=+4B` 退化为 `LDG.32`（16 条 Warp 指令、68 次 LSU 128 B 事务、23.5% 效率）。
5. **常见错误**：
   - 在尾组忘记用 `min(num_pid_m - first_pid_m, group_size_m)`，导致 `num_pid_m` 不能被 `group_size_m` 整除时出现重复或越界 `pid_m`；
   - 误把 `order = [1, 0]` 当作行优先变化（实际上 `order[0] = 1` 代表 dim 1 列变化最快！）；
   - 忽略 `bool` 是 Python `int` 的子类，导致传入 `True` 被默默当作整数 `1`。

</details>

### 练习二：解决一个工程情境——Triton JIT 特化缓存键模拟与 SM 启动几何／Occupancy 瓶颈诊断器

- **目标**：针对线上变长推理重编译抖动与 `@triton.autotune` 配置筛选两个真实工程痛点，构建可量化的 CPU 诊断工具。
- **起始代码**：[`code/exercises.py`](code/exercises.py)
- **需要实现的函数**：
  1. `compute_jit_specialization_key(params, call_args, launch_options=None) -> SpecializationResult`：精确复现 Triton 3.9.0（`jit.py` + `specialize.cc` + `backends/compiler.py`）的参数特化规则——`constexpr` 原样保留类型标签入键（避免 `None` 与 `"None"` 或 `1.5` 与 `"1.5"` 哈希冲突，并递归拒绝嵌套 `NaN`/`Inf`）、整数 `val == 1` 自动升格为 `("constexpr", 1)`、整数与张量指针 `% 16 == 0` 注入 `tt.divisibility = 16`、非 `constexpr` 的 `float`/`bool` 不特化，支持 `do_not_specialize` 与 `do_not_specialize_on_alignment` 两种开关，并将 `LaunchOptions`（`num_warps`, `num_stages`, `num_ctas`, `maxnreg`）纳入最终 SHA-256 缓存键。
  2. `count_jit_recompilations(params, call_sequence, launch_options_sequence=None) -> RecompilationTrace`：统计一组连续调用的唯一编译次数、缓存命中次数与触发重编译的调用索引。
  3. `analyze_launch_geometry(config: LaunchGeometrySpec, sm_spec: SMHardwareSpec | None = None) -> LaunchGeometryReport`：计算 Grid 尺寸、尾块掩码浪费比例、按硬件粒度与 SM 4-Sub-Partition 寄存器文件分片及单 CTA 上限（`max_warps_per_cta = 32`、`max_smem_bytes_per_cta`）计算的四维 Occupancy 上限（`warps` / `registers` / `shared_memory` / `cta_slots`）、首要限制因素、全卡 Wave 量化效率与可执行诊断建议（并在 `regs_per_thread > maxnreg` 时告警寄存器溢出风险）。
- **验收方式**：确保 [`code/test_answers.py`](code/test_answers.py) 全部 17 组综合测试在常规模式与 `python3 -O` 模式下均 100% 通过，并通过 `mypy --strict` 与 `ruff`（含 `S`、`C90`、`PLR`）检查。

<details>
<summary>详解与参考答案</summary>

1. **核心推导要点**：
   - **`do_not_specialize` vs `do_not_specialize_on_alignment` 的细微区别**（严格对应 `specialize.cc:307-338`）：前者彻底关闭该参数的特化（连 `val == 1` 也不再升格为 `constexpr`）；后者只关闭 `% 16` 对齐特化（`"D"`），但 `val == 1` 仍然会升格为 `("constexpr", 1)`！
   - **硬件分配粒度与 4-Sub-Partition 约束**：NVIDIA SM80/SM90 单 CTA 硬上限为 32 Warp（1,024 线程）；寄存器文件分为 4 个独立 Sub-Partition（每分片 16,384 个寄存器），每 Warp 按 `256` 寄存器向上取整且不可跨分片分配，因此寄存器允许的最多驻留 CTA 数为 `(((max_regs_per_sm // 4) // regs_per_warp) * 4) // num_warps`；Shared Memory 按 `128` 字节对齐且单 CTA 不得超过 `max_smem_bytes_per_cta`（A100 为 166,912 B，H100 为 232,448 B）；最终单 SM 最大驻留 CTA 数是四维上限的最小值。
   - **饱和诊断消歧**：若 `warps` 或 `cta_slots` 已经达到上限（如 100% Occupancy），即便寄存器恰好同时触顶，也不应误报 `register_limited`（减少寄存器无法让 Occupancy 超过 100%）。
2. **完整参考实现**：[`code/answers.py`](code/answers.py)（`compute_jit_specialization_key`、`count_jit_recompilations`、`analyze_launch_geometry`）。
3. **验证与实测结果**（完整日志见 [evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
   - 6 次变长调用重编译对比：`constexpr` 误用 **6 次编译（0 命中）**，默认特化 **4 次编译（2 命中）**，`do_not_specialize=["n_elements"]` 降至 **2 次编译（4 命中）**；
   - H100 四组几何诊断准确识别出 `balanced_config`（100% Occupancy, 97.0% 波次效率）、`register_limited`（12.5%）、`smem_limited`（6.25%）以及 `tail_waste_high + wave_quantization_loss`（`300×300` 在 `256×256` 瓦片下 65.67% 掩码浪费 + 0.43% 波次效率）；
   - A100（164 KiB）vs H100（228 KiB）在 `180,000 B` Shared Memory 需求下分别准确判出 A100 `infeasible`（0 CTA/SM）与 H100 可运行（1 CTA/SM）。
4. **硬件验证边界**：`regs_per_thread` 与 `smem_bytes_per_cta` 在本练习中作为外部输入参数；真实 Kernel 的准确值取决于 `make_llir` 的共享内存复用结果（`metadata["shared"]`）与 `ptxas` 物理寄存器分配器输出，必须通过真实编译产物或 Nsight Compute 获取。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | Triton 里没有 `threadIdx.x`，是不是意味着它只启动了 1 条线程去串行遍历瓦片？`num_warps` 到底控制什么？ | 不是。Triton 的每个 Program 对应 GPU 上的 1 个完整 CTA，实际启动 `num_warps × 32` 条硬件线程并行干活。只是你不需要手写线程坐标：编译器在 TTGIR 阶段用 `#ttg.blocked` 等布局把整块瓦片静态切分到这 `num_warps × 32` 条线程的寄存器中。`num_warps` 越大，单 CTA 线程数越多、单线程持有的寄存器块越小，但也会占用更多 SM Warp 槽位并增加跨 Warp 同步／规约的开销。 |
| **实现分析** | 同样是 `tl.load(ptr + offs, mask=mask)`，为什么有时生成高效的 `LDG.128`，有时却退化成 4 倍指令数的 `LDG.32`？从 Python 运行时到 TTGIR 经历了哪些环节？ | 关键链条有三步：(1) 运行时 `specialize.cc` 检查 `tensor.data_ptr() % 16 == 0` 以及步长／边界整数 `% 16 == 0`，打上 `"D"` 标记并由 `BaseBackend.parse_attr` 转成 MLIR 参数属性 `tt.divisibility = 16`；(2) 若最后一维步长为 `1`，整数 `1` 会被升格为 `constexpr 1`；(3) TTGIR `CoalescePass` 通过 `AxisInfo` 分析指针张量的 `contiguity` 与 `divisibility`，只有同时证明“连续”且“16 字节对齐”时，才会把 `sizePerThread` 设为 `128 / bitwidth` 并最终在 LLVM/PTX 发射 `LDG.128`。任何一环断掉（例如切片导致首地址 `+4 B` 偏移、未对齐行步长、或误加 `do_not_specialize_on_alignment`）都会导致向量宽度降级。 |
| **方案选择** | 什么时候该写 Triton，什么时候必须下沉手写 CUDA / CUTLASS / CuTe，什么时候直接交给 `torch.compile` 就够了？ | 遵循成本递增阶梯：(1) **标准逐元素、Broadcast、常规归约融合**优先试 `torch.compile`（TorchInductor 自动生成 Triton Kernel），维护成本最低；(2) **自定义算法结构**（如带特殊掩码的 FlashAttention 变体、Fused CrossEntropy、自定义分组量化反量化融合、MoE 特定算子）用 **手写 Triton**，几十行代码即可获得接近 cuBLAS/手写 CUDA 的 85%–100% 性能，且跨代 GPU 可由编译器自动切到 `cp.async`／TMA；(3) **极致压榨硬件极限**（如 FP4/FP8 细粒度持久化 GEMM 的自定义 Warp Specialization 流水线、特定非对称 Cluster 通信、或 Triton 编译器尚未支持的最新架构 PTX 指令）再下沉到 **CUTLASS/CuTe 或 CUDA C++**（或探索 Triton 的底层 Gluon 方言）。 |
| **排障验证** | 线上服务里一个手写 Triton Kernel 平时 0.2 ms，偶尔突然卡顿 300 ms；另外在另一个大矩阵上它比 PyTorch 慢了一半。你会怎么系统定位？ | 拆成两条独立线索排查：(1) **偶发 300 ms 尖刺优先查 JIT 重编译**——检查是否误把动态维度标成 `tl.constexpr`，或输入张量长度／对齐度在 `% 16` 与 `== 1` 间频繁切换；利用 `knobs.runtime.jit_post_compile_hook` 或日志记录 cache miss，并对高频抖动非对齐标量考虑 `do_not_specialize` 或启动期 `warmup` 预热；(2) **稳态性能慢一半优先看 IR + NCU 剖析**——先设 `TRITON_DUMP_IR=1` 查 `.ttir` 是否有 `tt.divisibility = 16`、查 `.ttgir` 有无循环内冗余 `convert_layout`、查 `ptxas` 日志有无非零 register spill；再用 Nsight Compute 核对 `l1tex` 合并效率、L2 命中率（是否缺失 `GROUP_SIZE_M` 导致 L2 抖动）以及 Occupancy / Wave Quantization 是否严重不足。 |

---

## 8. 适用范围与延伸

- **本节的教学简化与验证边界**：
  1. 本节练习与分析全部在 CPU（Python 3.12 标准库）上完成，精确验证了指针算术、掩码语义、`GROUP_SIZE_M` L2 波次复用、TTGIR `#ttg.blocked` 坐标映射、128 字节合并事务计数、JIT 特化缓存键与 SM 静态 Occupancy 上限模型；**未包含真实 GPU（A100/H100）上的实测吞吐微基准或真实 `ptxas` 寄存器分配结果**。
  2. 练习一的 L2 复用模型假设同一波次 `wave_size` 个 CTA 并发驻留且 L2 容量足以装下该波次的活跃瓦片，未模拟硬件动态 CTA 抢占、L2 Set-Associative 冲突与多级缓存替换策略。
  3. 练习一的 `evaluate_coalesced_transactions` 统计的是**每条 Warp 加载指令发射时的 LSU 合并事务数**（类比 NCU 的 LSU 侧请求数），未叠加同 CTA 内连续指令间的 L1 缓存命中折减。
  4. 源码剖析固定在 `triton-lang/triton` `origin/main` 的 `34bdf98639681467f02cc723f771cc6c7c3c37eb`（`3.9.0`）NVIDIA CUDA 后端；ROCm（HIP/HSACO）、XPU 与早期 2.x/3.0–3.2 稳定发行版在 `make_block_ptr` 存废、Pass 顺序及 `CTALayout` 命名上存在版本差异。
- **下一步延伸**：掌握了 Block-SPMD、指针算术、掩码与编译器 IR 后，下一节 [11.02 非 GEMM 算子融合：RMSNorm、RoPE 与 Fused CrossEntropy](../02-fused-rmsnorm-rope-crossentropy-kernels/README.md) 将把这套武器真正落到 LLM 最核心的访存受限非 GEMM 算子上，拆解行级归约、在线 Softmax 融合与分块反向传播。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
