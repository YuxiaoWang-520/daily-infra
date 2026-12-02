# 参考资料与证据

主题：软件流水线、多级双缓冲（`num_stages`）、TMA 异步拷贝与 Warp 分工（Warp Specialization）怎样隐藏访存延迟？
检索与核验时间：`2026-12-02T17:25:13+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Triton 编译器根据 `num_stages` 为内层 `load` 分配流水延迟 `loadLatency = (numStages - 1) / (maxIndirectionLevel + 1)`，并以最长依赖距离反推各操作的 `stage = maxDistance - dist` | `triton-lang/triton` commit `34bdf98`：`AssignLatencies.cpp` L106–L133、L312–L334；`ScheduleLoops.cpp` L154–L226 | [AssignLatencies.cpp-load-latency.txt](evidence/upstream/triton/AssignLatencies.cpp-load-latency.txt)、[ScheduleLoops.cpp-schedule-key-ops.txt](evidence/upstream/triton/ScheduleLoops.cpp-schedule-key-ops.txt) | 适用于无距离 $>1$ 循环依赖、非外层循环且不含 `BarrierOp`/`PrintOp` 等阻断操作的 `scf.for` |
| S2 | Triton `SoftwarePipeliner` 将循环降级为 `cp.async` 或 TMA 环形缓冲区：为 TMA 分配 `numBuffers` 份共享内存与 `mbarrier`，通过 `insertIdx`／`extractIdx` 模计数与回绕异或（`arith::XOrIOp`）翻转 1-bit `phase`，再由 `PipelineExpander` 展开 prologue（`0..maxStage-1`）、稳态主循环与 epilogue（`1..maxStage`） | `triton-lang/triton` commit `34bdf98`：`SoftwarePipeliner.cpp` L171–L230；`LowerLoops.cpp` L156–L248、L385–L431、L561–L638；`PipelineExpander.cpp` L296–L380、L657–L715 | [SoftwarePipeliner.cpp-pipeline-pass.txt](evidence/upstream/triton/SoftwarePipeliner.cpp-pipeline-pass.txt)、[LowerLoops.cpp-ring-buffer-phase.txt](evidence/upstream/triton/LowerLoops.cpp-ring-buffer-phase.txt)、[PipelineExpander.cpp-prologue.txt](evidence/upstream/triton/PipelineExpander.cpp-prologue.txt)、[PipelineExpander.cpp-epilogue.txt](evidence/upstream/triton/PipelineExpander.cpp-epilogue.txt) | `34bdf98` 为 `origin/main` 开发快照（`__version__ = '3.9.0'`）；`MMAv5` 支持条件式 epilogue peeling |
| S3 | TMA 使用张量描述符发起 `cp.async.bulk.tensor.<rank>d.shared::cta.global.mbarrier::complete_tx::bytes`，配合 `mbarrier.arrive.expect_tx` 声明期望字节数与 `mbarrier.try_wait.parity` 轮询奇偶相位；TMA／WGMMA 走 async proxy，与普通共享内存读写（generic proxy）之间须按规则插入 `fence_async_shared()` | `triton-lang/triton` commit `34bdf98`：`LoadStoreOpToLLVM.cpp` L1555–L1585；`BarrierOpToLLVM.cpp` L293–L305、L366–L387；Gluon `04-tma.py` L220–L337、`05-wgmma.py` L82–L105 | [LoadStoreOpToLLVM.cpp-tma-ptx.txt](evidence/upstream/triton/LoadStoreOpToLLVM.cpp-tma-ptx.txt)、[BarrierOpToLLVM.cpp-expect-tx.txt](evidence/upstream/triton/BarrierOpToLLVM.cpp-expect-tx.txt)、[BarrierOpToLLVM.cpp-try-wait-parity.txt](evidence/upstream/triton/BarrierOpToLLVM.cpp-try-wait-parity.txt)、[04-tma.py-tma-mbarrier-pipeline.txt](evidence/upstream/triton/04-tma.py-tma-mbarrier-pipeline.txt) | TMA 仅支持 NVIDIA Hopper（SM 9.0）及更新架构，要求描述符 stride 16-byte 对齐且每阶段共享内存 128-byte 对齐 |
| S4 | Warp Specialization 通过 `setmaxnreg.dec`／`setmaxnreg.inc`（`NVVM::SetMaxRegisterOp`）在 4-warp warpgroup 粒度上动态重分配寄存器，worker 分区可低至 `24` 寄存器，默认计算分区按 `(startRegs + extraRegs) / 8 * 8` 获取剩余寄存器 | `triton-lang/triton` commit `34bdf98`：`ConvertWarpSpecializeToLLVM.cpp` L120–L185；Gluon `08-warp-specialization.py` L123–L154、L265–L308；NVIDIA PTX ISA `setmaxnreg` 规范 | [ConvertWarpSpecializeToLLVM.cpp-setmaxnreg.txt](evidence/upstream/triton/ConvertWarpSpecializeToLLVM.cpp-setmaxnreg.txt)、[08-warp-specialization.py-reg-budget.txt](evidence/upstream/triton/08-warp-specialization.py-reg-budget.txt)、[paper-notes.md](evidence/paper-notes.md) | 仅支持 Hopper（SM 9.0）及以上；PTX `setmaxnreg` 立即数为 `[24, 256]` 内 8 的倍数，硬件单线程通用寄存器上限 `255` |
| S5 | FlashAttention-3 在 Hopper H100 上采用 Producer/Consumer Warp Specialization、`setmaxnreg` 寄存器倾斜、双 Consumer Warpgroup Pingpong 调度以及 WGMMA 与 Softmax 两级交错流水线，将 FP16/BF16 利用率从 FA-2 的 ~35% 提升至 ~75%（~740 TFLOPs/s） | Shah et al. (2024), *FlashAttention-3*, `arXiv:2407.08608`（NeurIPS 2024），Section 2、Section 3.1、Section 3.2、Section 4 | [paper-notes.md](evidence/paper-notes.md) | 论文数据基于 H100 SXM5（80 GB）CUTLASS/CuTe 实现；不可直接外推到 A100 或未做 Pingpong 的常规 Triton kernel |
| S6 | Persistent Kernel 将输出 tile 网格折叠为持久循环并配合 Epilogue Subtiling 压缩写回共享内存占用，跨输出 tile 复用环形缓冲区以摊薄冷启动 prologue 与描述符开销 | `triton-lang/triton` commit `34bdf98`：`09-persistent-matmul.py` L393–L455；Gluon `08-warp-specialization.py` L404–L482 | [09-persistent-matmul.py-persistent-tma-subtile.txt](evidence/upstream/triton/09-persistent-matmul.py-persistent-tma-subtile.txt)、[08-warp-specialization.py-counter-and-matmul-ws.txt](evidence/upstream/triton/08-warp-specialization.py-counter-and-matmul-ws.txt) | `09-persistent-matmul.py` L419–L422 注记高层 `tl.range(..., warp_specialize=True)` 目前仅在 Blackwell 完整生效，旧架构退回常规软件流水线 |
| S7 | H100（SM 9.0）每 SM 共享内存上限 `228 KB`（单 CTA 可用 `227 KB`），A100（SM 8.0）每 SM 共享内存上限 `164 KB`（单 CTA 可用 `163 KB`），两者寄存器文件均为 `65,536` 个 32-bit 寄存器／SM | NVIDIA CUDA C++ Programming Guide（Compute Capability 8.0 / 9.0 表）；NVIDIA H100 Architecture Whitepaper；Gluon `05-wgmma.py` L435–L464 | [paper-notes.md](evidence/paper-notes.md)、[05-wgmma.py-smem-reg-budget.txt](evidence/upstream/triton/05-wgmma.py-smem-reg-budget.txt) | 实际可用 SMEM 须扣除约 `1 KB` 系统／barrier 保留区 |

## 源码记录

- **官方仓库与远端 URL**：`triton-lang/triton`（`https://github.com/triton-lang/triton.git`）
- **核验时间及 UTC offset**：`2026-12-02T17:25:13+08:00`
- **读取方式与结果**：只读检查仓库本地缓存 `.cache/upstream/triton`（shallow blobless clone），通过 `git -C .cache/upstream/triton show 34bdf98639681467f02cc723f771cc6c7c3c37eb:<path>` 提取逐字片段，未修改缓存目录。
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`34bdf98639681467f02cc723f771cc6c7c3c37eb`（提交日期 `2026-12-01T21:56:09-05:00`，标题 `[NVIDIA] Synchronize Triton-generated cross-CTA shared stores (#12845)`）
- **版本与默认分支关系**：`python/triton/__init__.py` 中 `__version__ = '3.9.0'`，属于 `origin/main` 开发快照，非历史稳定发行 tag；涉及 Gluon 与自动 `warp_specialize` 的细节均按该开发快照标注，不误称线上所有旧版 Triton 稳定发行版默认具备同等行为。
- **核心源码永久链接（固定 commit）**：
  - [SoftwarePipeliner.cpp#L171-L230](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp#L171-L230)
  - [AssignLatencies.cpp#L106-L133](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp#L106-L133)
  - [ScheduleLoops.cpp#L154-L226](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/ScheduleLoops.cpp#L154-L226)
  - [LowerLoops.cpp#L156-L248](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/LowerLoops.cpp#L156-L248)
  - [LowerLoops.cpp#L385-L431](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/LowerLoops.cpp#L385-L431)
  - [LowerLoops.cpp#L561-L638](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/LowerLoops.cpp#L561-L638)
  - [PipelineExpander.cpp#L296-L380](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/PipelineExpander.cpp#L296-L380)
  - [PipelineExpander.cpp#L657-L715](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/lib/Dialect/TritonGPU/Transforms/Pipeliner/PipelineExpander.cpp#L657-L715)
  - [ConvertWarpSpecializeToLLVM.cpp#L120-L185](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/ConvertWarpSpecializeToLLVM.cpp#L120-L185)
  - [BarrierOpToLLVM.cpp#L293-L387](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/BarrierOpToLLVM.cpp#L293-L387)
  - [LoadStoreOpToLLVM.cpp#L1555-L1585](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L1555-L1585)
  - [03-async-copy.py#L257-L334](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/gluon/03-async-copy.py#L257-L334)
  - [04-tma.py#L267-L337](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/gluon/04-tma.py#L267-L337)
  - [05-wgmma.py#L435-L581](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/gluon/05-wgmma.py#L435-L581)
  - [08-warp-specialization.py#L123-L482](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/gluon/08-warp-specialization.py#L123-L482)
  - [09-persistent-matmul.py#L393-L455](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/09-persistent-matmul.py#L393-L455)
- **本地归档与许可证**：全部 24 份源码片段、许可证原文 [LICENSE.txt](evidence/upstream/triton/LICENSE.txt)（MIT License）及元数据 [SOURCE_METADATA.json](evidence/upstream/triton/SOURCE_METADATA.json) 均保存在 `evidence/upstream/triton/`（其中额外归档了 `AssignLatencies.cpp-indirection-filter.txt`、`LowerLoops.cpp-tma-alignment-remark.txt` 与 `ConvertWarpSpecializeToLLVM.cpp-realloc-phases.txt` 以覆盖正文全部引用行号）。

## 论文记录与阅读笔记

- **题名、作者与发表**：Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*（2024 年 7 月，NeurIPS 2024）。
- **arXiv ID 与访问日期**：`arXiv:2407.08608`（<https://arxiv.org/abs/2407.08608>），访问日期 `2026-12-02`。
- **阅读笔记位置**：[evidence/paper-notes.md](evidence/paper-notes.md)（含 Section 2、3.1、3.2、4 关键机制梳理、符号说明及与 Triton／Gluon 源码差异对比；原文 PDF 出于版权与体积控制未直接入仓）。

## 官方文档与其他资料

1. **NVIDIA H100 Tensor Core GPU Architecture Whitepaper**：<https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c>（访问日期 `2026-12-02`），支撑 Hopper TMA、第 4 代 Tensor Core `WGMMA` 与 SM 资源规格，见 [evidence/paper-notes.md](evidence/paper-notes.md)。
2. **NVIDIA CUDA C++ Programming Guide — Compute Capabilities**：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>（访问日期 `2026-12-02`），核验 SM 8.0（A100 `164 KB`／`163 KB`）与 SM 9.0（H100 `228 KB`／`227 KB`）共享内存与寄存器文件上限。
3. **NVIDIA PTX ISA Documentation**：<https://docs.nvidia.com/cuda/parallel-thread-execution/>（访问日期 `2026-12-02`），核验 `cp.async.bulk.tensor`、`mbarrier.arrive.expect_tx`、`mbarrier.try_wait.parity`、`wgmma.mma_async` 与 `setmaxnreg`（范围 `24..256`、粒度 `8`）指令语义。

## 可复现证据

- **CPU 练习与测试代码**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/run_answers.py](code/run_answers.py)、[code/test_answers.py](code/test_answers.py)
- **原始运行输出与静态检查记录**：
  - [evidence/runs/unittest.txt](evidence/runs/unittest.txt)（22 项测试全部通过）
  - [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)（`python -O` 下 22 项测试全部通过）
  - [evidence/runs/mypy.txt](evidence/runs/mypy.txt)（`mypy --strict` 0 问题、零 `Any`、零 `type: ignore`）
  - [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)、[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)（风格、安全、复杂度 `C90/PLR` 与格式均 0 问题）
  - [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)（完整 CPU 仿真与 Pareto 求解输出）
- **校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
