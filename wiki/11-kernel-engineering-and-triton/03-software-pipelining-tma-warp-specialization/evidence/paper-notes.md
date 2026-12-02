# 论文与官方硬件规范阅读笔记

检索与核验时间：`2026-12-02T17:25:13+08:00`。本笔记覆盖第 `11.03` 节涉及的核心论文与 NVIDIA 官方硬件／PTX 规范。出于版权与仓库精简原则，未直接归档论文与白皮书 PDF 原文，所有结论均保留可定位的 arXiv ID／官方 URL、章节与符号映射，并与固定 commit 的 `triton-lang/triton` 源码对照。

---

## 1. FlashAttention-3 论文笔记

- **题名**：*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*
- **作者**：Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao
- **发布时间与会议**：2024 年 7 月提交 arXiv，发表于 NeurIPS 2024
- **标识与官方链接**：`arXiv:2407.08608`（<https://arxiv.org/abs/2407.08608>）
- **访问日期**：`2026-12-02`
- **重点核对章节**：
  - **Section 2（Background: Hopper Architecture）**：总结 H100 的三大异步硬件能力——Tensor Memory Accelerator（TMA）、Warpgroup MMA（`WGMMA`，每个 warpgroup 4 个 warp = 128 线程协同执行异步矩阵乘累加）以及用于动态寄存器重分配的 `setmaxnreg` 指令。
  - **Section 3.1（Producer-Consumer Asynchrony Through Warp-Specialization and Pingpong Scheduling）**：
    - 将一个 Thread Block（CTA）内的 warp 划分为**生产者（Producer）**与**消费者（Consumer）**两个异构角色。
    - Producer 仅负责调用 TMA 异步搬运 $K$、$V$ 块到共享内存环形缓冲区（circular SMEM buffer），地址和边界检查卸载给 TMA 硬件，因此通过 `setmaxnreg.dec` 主动归还寄存器（降至 24–40 个／线程）。
    - Consumer（典型配置为 2 个 warpgroup = 8 个 warp）通过 `setmaxnreg.inc` 接管释放出来的寄存器（提升至 232–240 个／线程），专职执行 `WGMMA` 与 online softmax，避免寄存器溢出（spilling）到本地内存。
    - 生产者与消费者之间通过成对的异步屏障 `mbarrier`（`full_barrier`／`empty_barrier`）与单比特奇偶相位（parity `0/1`）同步环形缓冲槽位，消除整块 `__syncthreads()` 同步停顿。
    - **Pingpong Scheduling**：两个 Consumer warpgroup 交替进入 Tensor Core（WGMMA）与向量／特殊函数单元（SFU softmax），一个 warpgroup 做 `exp2`／归一化时，另一个 warpgroup 正在跑 `WGMMA`，隐藏非 GEMM 阶段造成的 Tensor Core 空泡。
  - **Section 3.2（Interleaving Block-Wise MatMul and Softmax）**：
    - 在单个 warpgroup 内部进一步交错 2 级流水（Two-Stage WGMMA–Softmax Pipeline）：用异步 `WGMMA` 算当前块的 $Q K^T$，同时在非 Tensor Core 管线做上一块的 softmax 缩放与归约。
  - **Section 3.3 与 Section 4（FP8 与 H100 实测口径）**：
    - 论文在 NVIDIA H100 SXM5（80 GB）上报告：FlashAttention-2 仅达 H100 FP16 理论峰值约 35%；FlashAttention-3 借助 TMA + WGMMA + Warp Specialization + Pingpong 将 FP16／BF16 推进至约 740 TFLOPs/s（约 75% 峰值利用率，相比 FA-2 提速 1.5×–2.0×），并在块量化与非相干处理（incoherent processing）下将 FP8 吞吐推近 1.2 PFLOPs/s、将基线 FP8 误差降低 2.6×。
- **论文与 Triton／Gluon 源码实现差异**：
  1. **编程抽象层级不同**：FlashAttention-3 使用 CUTLASS / CuTe C++ 模板手工编写 Hopper 专用 Producer/Consumer 状态机与 Pingpong `bar.sync` 交错；Triton 默认的 `SoftwarePipeliner`（`AssignLatencies.cpp`、`ScheduleLoops.cpp`、`LowerLoops.cpp`、`PipelineExpander.cpp`）以**全 warp 同构的模调度（modulo scheduling）**为主，由编译器自动插入 prologue／steady／epilogue 与环形索引；而 Triton 的自动 `warp_specialize=True` 与底层 Gluon 方言（`gl.warp_specialize`）才将 Warp 分工与 `setmaxnreg` 暴露出来。
  2. **架构代际差异**：`python/tutorials/09-persistent-matmul.py` L419–L422 明确标注，Triton 高层 `tl.range(..., warp_specialize=True)` 的持久 GEMM 路径在当前 `34bdf98` 快照中主要针对 Blackwell（`tcgen05`／TMEM）完善，旧架构会退回软件流水线；而 `python/tutorials/gluon/08-warp-specialization.py` L20 说明 Gluon 显式 Warp 分工支持 Hopper 及更新架构，且其持久 GEMM 示例用 Blackwell `tcgen05` 展示（加载、MMA、epilogue 三分区）。本节在讲解 Hopper 时严格区分 **Hopper WGMMA（SM 9.0，累加器在寄存器，受 255 reg/thread 约束）** 与 **Blackwell tcgen05（SM 10.0，累加器在独立 TMEM）**。

---

## 2. NVIDIA Hopper / Ampere 硬件规范与 PTX ISA 笔记

- **主要官方来源**：
  1. NVIDIA H100 Tensor Core GPU Architecture Whitepaper（<https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c>）
  2. NVIDIA CUDA C++ Programming Guide — Compute Capabilities Table（<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>）
  3. NVIDIA Parallel Thread Execution（PTX）ISA Documentation（<https://docs.nvidia.com/cuda/parallel-thread-execution/>）
- **访问日期**：`2026-12-02`
- **核验的关键硬件参数（Ampere A100 SM 8.0 vs Hopper H100 SM 9.0）**：

| 硬件维度 | Ampere A100（Compute Capability 8.0） | Hopper H100（Compute Capability 9.0） | 对流水线与 Warp 分工的影响 |
| --- | --- | --- | --- |
| 每 SM 最大共享内存（SMEM） | `164 KB`（`167,936 B`） | `228 KB`（`233,472 B`） | 直接决定多级缓冲 `num_stages` 的容量天花板（共享内存墙） |
| 单 Thread Block（CTA）可用 SMEM 上限 | `163 KB`（保留 `1 KB` 系统开销） | `227 KB`（保留 `1 KB` 系统开销） | 与 Gluon `05-wgmma.py:439` `228*1024//occ - 1024` 一致 |
| 每 SM 32-bit 寄存器文件 | `65,536`（`64K`） | `65,536`（`64K`） | 限制 `total_warps * 32 * regs_per_thread * active_ctas <= 65536` |
| 单线程通用寄存器上限 | `255` | `255`（PTX `setmaxnreg` 立即数支持 `24..256`、8 的倍数） | 8 字节对齐分配量子下，不超过 255 通用寄存器上限的最大 8 倍数为 `248`（工程常用 `232`/`240`） |
| 异步拷贝指令 | `cp.async`（`cp.async.commit_group` / `cp.async.wait_group N`） | `cp.async` + TMA `cp.async.bulk.tensor` | `cp.async` 需每线程算地址和 mask；TMA 单线程发描述符，地址/越界/swizzle 全卸载给硬件 |
| 异步完成同步 | 组计数（`wait_group N` 等待剩余未完成组数 $\le N$） | `mbarrier` 事务字节计数（`mbarrier.arrive.expect_tx` + `mbarrier.try_wait.parity`） | `mbarrier` 天然解耦生产者与消费者，支持无阻塞奇偶相位翻转 |
| Tensor Core 矩阵指令 | 第 3 代 Tensor Core：`mma.sync`（warp 级同步，32 线程） | 第 4 代 Tensor Core：`wgmma.mma_async`（warpgroup 级异步，128 线程，B 操作数直读 SMEM） | `wgmma` 异步发射并由 `wgmma.wait_group` 追踪，可直接与 TMA／softmax 重叠 |
| 动态寄存器重分配 | 不支持（所有 warp 静态平分同一寄存器上限） | 支持 `setmaxnreg.inc` / `setmaxnreg.dec`（以 4-warp warpgroup 为单位，粒度 8，范围 24..256） | 消除同构 kernel 中“所有 warp 都被迫拿一样多寄存器”的浪费，使 Producer 仅占 `24–40` regs、Consumer 获 `232–240` regs |
| 典型 HBM 访问延迟（教学量级） | 约 `400–600` cycles（未命中 L2） | 约 `400–600` cycles（未命中 L2，依频率与流量波动） | 按利特尔法则估算隐藏 HBM 延迟所需在途 stage 数；非单一精确硬件常量，标注为典型量级区间 |

- **关键 PTX 指令语义与本仓源码核对**：
  1. **`cp.async.bulk.tensor.<rank>d.shared::cta.global.mbarrier::complete_tx::bytes`**（见 `LoadStoreOpToLLVM.cpp:1559-1570`）：以 TensorMap 描述符 + 逻辑坐标发起 N 维块异步拷贝；硬件自动处理越界补零（OOB masking）和防 bank conflict 的 swizzle 布局；每落盘一批数据就扣减对应 `mbarrier` 的剩余事务字节计数。
  2. **`mbarrier.arrive.expect_tx.shared::cta.b64`**（见 `BarrierOpToLLVM.cpp:294-299`）：在发起 TMA 拷贝前由单个代表线程向指定 `mbarrier` 声明本次期望到达的字节数（`tx-count`，例如 A tile + B tile 字节总和）并完成线程 arrive。
  3. **`mbarrier.try_wait.parity.shared::cta.b64`**（见 `BarrierOpToLLVM.cpp:367-374`）：测试目标 `mbarrier` 在指定奇偶相位 `phase ∈ {0, 1}` 是否已完成（到达计数与期望字节计数均归零），未完成则循环重试；由于 `mbarrier` 初始化时处于“phase 0 进行中、上一相位（phase 1）已完成”的状态，Producer 等待 `empty_barrier` 初始用 `phase = 1`（等价 `phase ^ 1`）可直接放行前 `num_stages` 个空槽，而 Consumer 等待 `full_barrier` 初始用 `phase = 0`（必须等 Producer 完成填充）。
  4. **`fence.proxy.async.shared::cta`**（Gluon `fence_async_shared()`，见 `04-tma.py:220-264`、`08-warp-specialization.py:96-120`）：TMA 与 WGMMA 走 **async proxy**，普通寄存器读写共享内存（`LD.S`／`ST.S`）走 **generic proxy**；跨 proxy 访问同一共享内存块之间必须插入 proxy fence（例外：等待 TMA 读 `mbarrier` 完成本身已保证后续 generic 读可见）。
  5. **`setmaxnreg.inc.sync.aligned.u32` / `setmaxnreg.dec.sync.aligned.u32`**（见 `ConvertWarpSpecializeToLLVM.cpp:120-175`）：`dec` 归还多余寄存器到 SM 寄存器池，`inc` 从池中申请增量寄存器；若归还不足或顺序不当，`inc` 会永久阻塞导致硬件死锁。Triton 在降低 `WarpSpecializeOp` 时将 worker 基准设为 `lowRegs = 24`，按 `(startRegs + extraRegs) / 8 * 8` 向下 8 对齐分配给 default partition。
