# 原始论文与硬件规范阅读笔记

访问日期：2026-12-02，Asia/Shanghai。所有论文与官方文档均核验自原始 arXiv 记录或官方规范页；本文件保存自写符号整理、关键机制对照与验证边界，不重新复制完整论文 PDF。

## 1. MARLIN：混合精度自回归并行推理算子

- **题名与作者**：*MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*，Elias Frantar、Roberto L. Castro、Jiale Chen、Torsten Hoefler、Dan Alistarh（IST Austria / ETH Zurich）。
- **版本与链接**：`arXiv:2408.11743`（首次提交 `2024-08-21`；录用于 PPoPP 2025），[arXiv 摘要页](https://arxiv.org/abs/2408.11743)。
- **核心阅读范围**：§3 *The MARLIN Kernel*（含 §3.1 Motivation、§3.2 Ampere Matrix Multiplication、§3.3 Mixed-Precision Challenges、§3.4 Kernel Design）与 §4 *The Sparse-MARLIN Kernel* 的布局与反量化设计思路。
- **核心问题与机制**：
  1. **批量推理下的 4-bit 加速衰减**：单请求（`batch = 1`）Decode 时权重读取完全受限于 HBM 带宽，几乎任何融合 4-bit kernel 都能取得可观加速；但随着并发 batch 增大（如 16–128），计算强度抬升，朴素 4-bit kernel 因非合并访问、共享内存 bank 冲突、反量化指令开销及负载不均，加速比会远早于硬件 Roofline 理论拐点就开始塌缩。
  2. **理论带宽上限与 group scale 摊销**：对 INT4 权重量化并搭配 FP16 `group_size = 128` 缩放因子时，每个权重的有效存储宽度为 $4 + 16 / 128 = 4.125\text{ bit}$，相对 FP16（`16 bit`）的理论权重读取压缩比为 $16 / 4.125 \approx 3.8788\times$（论文口径约 $3.87\times$）。论文报告在 batch 16–32 时 MARLIN 可逼近接近理论最优的 $3.87\times\text{–}4\times$ 加速，在 batch 64–128 仍保持明显加速，进入更大 batch 后才受 FP16 Tensor Core 算力墙限制。
  3. **离线权重重排（Offline Reshuffling）**：将量化权重按 `16 × 64` 瓦片离线重排，使每个线程发出的一条 128-bit 向量加载（`cp.async.cg.shared.global`、`int4`）恰好取回其对应 `mma.sync.aligned.m16n8k16` 指令所需的全部片段权重，彻底消除运行期跨线程 shuffle 与非对齐加载；同时对 group scale（及有零点时的 zero-point）同步做匹配重排。
  4. **异步多级流水与指令交织**：通过多阶段 `cp.async` 流水线把 HBM → SMEM、SMEM → Register 双缓冲与寄存器内反量化、Tensor Core MMA 重叠执行；§3.4 强调把反量化指令与 MMA 指令穿插调度（内层循环沿 `M` 维展开），避免 ALU 管道成为瓶颈。
- **与当前 vLLM `main` 实现的对照与差异**：
  - 本节核验的 vLLM `main`（commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`）在 `csrc/quantization/marlin/` 保留了原始 4 级流水（`pipe_stages = 4`）、256 线程（8 warps）、`16 × 64` 重排瓦片、`lop3` 快速反量化与 `M` 维内层循环；同时大幅扩展了原论文范围，新增对 AWQ 有零点（`kU4` + `has_zp`）、BF16 输出（`0x43004300` 魔数）、FP8／FP4 权重（`kFE4M3fn`、`kFE2M1f`）、FP8 缩放因子（`dequant_fp8_scales`）、Turing `sm_75` 回退路径（两条 `m16n8k8`）以及 MoE 与 tile zero-padding（`marlin_padded_nk`）的支持。
  - 原论文中的实测加速比（A10／A100／RTX 3090 等）仅作为历史背景与设计动机引用，不替代本篇本地验证。

## 2. Kim et al. (2022)：`lop3` 与 IEEE-754 尾数注入快速反量化

- **题名与作者**：*Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production*，Young Jin Kim、Rawn Henry、Raffy Fahim、Hany Hassan Awadalla（Microsoft & NVIDIA）。
- **版本与链接**：`arXiv:2211.10017`（首次提交 `2022-11-18`，发表于 EMNLP / SustaiNLP 2022），[arXiv 摘要页](https://arxiv.org/abs/2211.10017)。
- **与工程实现的承接**：论文与同期 NVIDIA FasterTransformer（`cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h`，已在 vLLM `awq/dequantize.cuh` 与 `marlin/dequant.h` 的源码注释中显式致谢）推广了利用 IEEE-754 浮点位结构与 PTX `lop3.b32` 三输入查找表逻辑指令进行寄存器内 INT4／INT8 → FP16 转换的方法。
- **核心数学原理**：
  - 在 IEEE-754 binary16（FP16，1 符号位 + 5 指数位 + 10 尾数位，偏置 15）中，十六进制位模式 `0x6400` 对应指数域 $E = 25$（真实指数 $2^{25 - 15} = 2^{10} = 1024$）、尾数域 $M = 0$，即精确值 `1024.0`。
  - 此时尾数最低位（bit 0）的步长（ULP）恰好为 $2^{10} \times 2^{-10} = 1.0$。因此，把任意 4-bit 无符号整数 $q \in \{0, 1, \dots, 15\}$ 直接按位或入低 4 位（`0x6400 | q`），所得到的 FP16 位串精确等于 $1024.0 + q$；再做一次 `sub.f16x2` 减去 `1024.0`（`0x6400`），或在对称零点场景直接减去 `1032.0`（`0x6408`），即可零舍入误差、零 `cvt` 整型转浮点指令地得到 $q$ 或 $q - 8$。
  - 若 4-bit 整数停留在高 4 位（bit 7:4，即 `q << 4`），直接按位或入 `0x6400` 后的 FP16 值为 $1024.0 + 16 q$；无需右移 4 位，直接执行单条 `fma.rn.f16x2(x, 1/16, -64.0)`（常量 `0x2c002c00` 与 `0xd400d400`，对称减 8 时用 `-72.0` 即 `0xd480d480`）即可一次恢复 $q$（或 $q - 8$）。
- **验证方式**：本节在 `code/answers.py` 与 `code/test_answers.py` 中对全部 16 个 nibble（无符号 `0..15` 与对称 `kU4B8` `-8..7`）以及 `half2` 向量化 9 指令路径做了纯位级复算，并与 `torch.float16` 逐 bit 比对通过。

## 3. AWQ / TinyChat：交织打包序 `[0, 2, 4, 6, 1, 3, 5, 7]`

- **题名与作者**：*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*，Ji Lin、Jiaming Tang、Haotian Tang、Shang Yang 等（MIT HAN Lab）。
- **版本与链接**：`arXiv:2306.00978`（MLSys 2024 Best Paper），[arXiv 摘要页](https://arxiv.org/abs/2306.00978)。
- **核心阅读范围**：§4.2 *Deploy AWQ with TinyChat* 中的 GPU 4-bit 权重重排打包策略（区别于 ARM NEON 128-bit SIMD 打包顺序）。
- **核心设计**：把 8 个连续 4-bit 权重按 `{0, 2, 4, 6, 1, 3, 5, 7}` 存入单个 `uint32_t`，使低 16 位保存偶数位 `{w0, w2, w4, w6}`、高 16 位保存奇数位 `{w1, w3, w5, w7}`。这样相邻的两个逻辑权重 `(w0, w1)` 恰好相距 16 bit，一次 `lop3` 掩码 `0x000f000f` 与 `0x64006400` 即可直接产出 `half2(1024 + w0, 1024 + w1)`，整个 8 权重解包只需 1 次右移（`>> 8`）。该布局与 vLLM `csrc/quantization/awq/dequantize.cuh` 和 `csrc/quantization/marlin/awq_marlin_repack.cu:L134` 完全对应。

## 4. 硬件规范与 Roofline 参数来源

- **PTX ISA（Warp-Level MMA）**：[NVIDIA PTX ISA — `mma.sync.aligned.m16n8k16`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)。对 `m16n8k16` 的 B 矩阵（`16 × 8`，列主序），每个 lane（`%laneid` ∈ `0..31`）按 `groupID = laneid // 4`（对应列 `0..7`）、`threadID_in_group = laneid % 4` 持有 2 个 32-bit 寄存器（4 个 FP16 元素），覆盖行 `{2*tid, 2*tid+1, 2*tid+8, 2*tid+9}`。这与 vLLM `awq_marlin_repack.cu:L89-92` 的 `tc_col = th_id / 4`、`tc_row = (th_id % 4) * 2`、`tc_offsets = {0, 1, 8, 9}` 逐项吻合。
- **NVIDIA 官方规格参数（仅用于解析 Roofline 模型，非本机实测）**：
  - **NVIDIA A100 SXM4 80GB**（Ampere，无原生 FP8 Tensor Core）：FP16 稠密 Tensor Core 峰值 `312 TFLOPS`（稀疏 `624 TFLOPS`），HBM2e 带宽约 `2.039 TB/s`（官方规格书常简记 `2.0 TB/s`，本篇解析模型采用精确值 `2.039 TB/s` 并显式标明）。
  - **NVIDIA H100 SXM5 80GB**（Hopper）：FP16 稠密 Tensor Core 峰值 `989 TFLOPS`（稀疏 `1,979 TFLOPS`），FP8 稠密 Tensor Core 峰值 `1,979 TFLOPS`（稀疏 `3,958 TFLOPS`），HBM3 带宽 `3.35 TB/s`。
  - **证据边界**：本机为 Apple Silicon macOS CPU 环境，未在真实 A100／H100 GPU 上运行 CUDA kernel 基准；所有延迟、加速比与拐点 $M^*$ 均明确标注为“解析 Roofline + 指令开销模型估算”。
