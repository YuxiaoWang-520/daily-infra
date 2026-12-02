# 上游源码核验笔记（vLLM）

- **上游仓库**：`https://github.com/vllm-project/vllm.git`
- **核验分支与固定 Commit**：`origin/main`，完整 SHA `16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02T14:22:14+08:00`，本地缓存拉取时间 `2026-12-02T15:23:12+08:00`）。
- **读取方式**：仅通过只读命令 `git -C .cache/upstream/vllm show 16463f0f386fe6260fb6c0c037f28f687c8a122b:<path>` 读取并逐字节截取 16 个关键代码片段与 Apache-2.0 `LICENSE`，保存于 `evidence/upstream/vllm/`，完整哈希与永久链接见 [source-manifest.json](source-manifest.json)。

## 关键文件与回答的问题

1. **AWQ 寄存器内 9 指令快速反量化**：[`csrc/quantization/awq/dequantize.cuh`](upstream/vllm/main-awq-dequantize.cuh-L1-L102.txt)（L1–L102）
   - 符号：`vllm::awq::dequantize_s4_to_fp16x2(uint32_t const& source)`。
   - 核验结论：使用 `immLut = (0xf0 & 0xcc) | 0xaa`（即 `(a & b) | c`）、`BOTTOM_MASK = 0x000f000f`、`TOP_MASK = 0x00f000f0`、`I4s_TO_F16s_MAGIC_NUM = 0x64006400`。仅执行 1 次右移 `top_i4s = i4s >> 8`、4 条 `lop3.b32`、2 条 `sub.f16x2`（减 `0x64006400` 即 `1024.0`）与 2 条 `fma.rn.f16x2`（乘 `0x2c002c00 = 1/16` 加 `0xd400d400 = -64.0`），把 1 个 `uint32_t` 解成 4 个 `half2`（8 个 FP16）。代码注释明确致谢 MIT HAN Lab `llm-awq` 与 NVIDIA `FasterTransformer`。

2. **Marlin 通用寄存器反量化模板**：[`csrc/quantization/marlin/dequant.h`](upstream/vllm/main-marlin-dequant.h-L1-L226.txt)（L1–L226）
   - 符号：`lop3<lut>`、`dequant<half2, kU4B8, false>`（L131–L151）、`dequant<half2, kU4, false>`（L160–L180）、`dequant<nv_bfloat162, kU4B8/kU4, ...>`（L183–L225）。
   - 核验结论：
     - 每次 `dequant` 输入 1 个 32-bit 整数中对齐好的低 2 对 nibble，输出 `half2 frag_b[2]`（4 个 FP16，恰好喂给 1 条 `m16n8k16` MMA 的 B 片段）。
     - 对对称量化 `kU4B8`（无运行时零点，把 `-8` 融合进魔数减法）：`SUB = 0x64086408`（`1032.0`）、`MUL = 0x2c002c00`（`1/16`）、`ADD = 0xd480d480`（`-72.0`）。
     - 对无符号量化 `kU4`（搭配运行时零点，如 AWQ）：`SUB = 0x64006400`（`1024.0`）、`ADD = 0xd400d400`（`-64.0`）；当 `skip_flop = true` 时甚至跳过减 `1024.0`，因为 `(1024 + q) - (1024 + zp) = q - zp`，常量偏置直接在零点相减中抵消（见文件头注释 L31–L37）。
     - 对 BF16 目标：`EX = 0x43004300`（BF16 `128.0`，因 BF16 尾数仅 7 bit，ULP=1 对应 $2^7 = 128$），所以高位 nibble 需先 `q >>= 4` 再用 `lop3`（因 7 bit 尾数装不下 `16 * q` 而不溢出到指数位！）。

3. **Marlin 离线重排（Tile Reshuffling + 寄存器内交织）**：
   - [`csrc/quantization/marlin/awq_marlin_repack.cu`](upstream/vllm/main-marlin-awq_marlin_repack.cu-L77-L160.txt)（L77–L160）与 [`csrc/quantization/marlin/gptq_marlin_repack.cu`](upstream/vllm/main-marlin-gptq_marlin_repack.cu-L79-L157.txt)（L79–L157）。
   - 核验结论：以 `tile_k_size = 16`、`tile_n_size = 64` 为基本重排瓦片（见 `marlin.cuh` L30–L39）。4 个 warp 协作重排：每个 lane 计算 `tc_col = th_id / 4`、`tc_row = (th_id % 4) * 2`、`tc_offsets[4] = {0, 1, 8, 9}`，精确对应 `mma.sync.aligned.m16n8k16` 的 Matrix B 片段坐标；收集两个相邻 8 列块的 8 个 4-bit 权重 `vals[0..7]` 后，按 `pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7}` 打包为 1 个 `uint32_t`，并写入 `out_ptr[out_offset + th_id * 4 + warp_id]`，把 4 个 warp 的 4 个 `uint32_t` 聚成 1 个连续 128-bit `int4` 向量。对 AWQ 输入，重排前先用 `undo_pack[8] = {0, 4, 1, 5, 2, 6, 3, 7}` 解开 AWQ 原有的沿列交织。

4. **Marlin 异步多级流水、反量化与 MMA 交织**：
   - [`csrc/quantization/marlin/marlin.cuh`](upstream/vllm/main-marlin-marlin.cuh-L16-L40.txt)（L16–L40）、[`marlin.cuh`](upstream/vllm/main-marlin-marlin.cuh-L116-L148.txt)（L116–L148）、[`marlin_mma.h`](upstream/vllm/main-marlin-marlin_mma.h-L1-L76.txt)（L1–L76）、[`marlin_template.h`](upstream/vllm/main-marlin-marlin_template.h-L700-L791.txt)（L700–L791、L911–L1025、L1374–L1404）。
   - 核验结论：
     - `marlin.cuh` 定义 `default_threads = 256`（8 warps）、`pipe_stages = 4`，并通过 `cp_async4`（`cp.async.cg.shared.global` 16 字节拷贝，绕过 L1 直接进 SMEM）、`cp_async_fence`、`cp_async_wait<stages - 2>()` 构造 4 级软件流水线（`sm_80+` 生效；`__CUDA_ARCH__ < 800` 回退为普通寄存器拷贝）。
     - `marlin_template.h` 主循环（L1382–L1396）把全局到共享内存预取（`fetch_to_shared`）、共享内存到寄存器双缓冲（`fetch_to_registers`，其中激活 A 使用 `ldsm` 即 `ldmatrix`，量化权重 B 直接 128-bit 读入 `frag_b_quant[k % 2]`）和 `matmul` 交错排布。
     - `matmul`（L963–L1024）对每个 `j = 0..3` 从 `frag_b_quant[k2][0][j]` 拆出 `b_quant_0` 与 `b_quant_1 = b_quant_0 >> 8`，反量化为 `frag_b0`、`frag_b1` 并做 scale／zp 缩放，随后在内层循环遍历 `i = 0..thread_m_blocks - 1` 复用同一份反量化后的权重调用 `mma.sync.aligned.m16n8k16`（或 `m_block_size_8` 时的 `mma_trans`）。

5. **Machete（Hopper SM90+ / CUTLASS 3.x 演进）**：
   - [`csrc/quantization/machete/Readme.md`](upstream/vllm/main-machete-Readme.md-L1-L45.txt)、[`machete_interleaving_utils.cuh`](upstream/vllm/main-machete-machete_interleaving_utils.cuh-L1-L35.txt)、[`machete_prepacked_layout.cuh`](upstream/vllm/main-machete-machete_prepacked_layout.cuh-L25-L105.txt)。
   - 核验结论：Machete 定位为 Marlin 在 Hopper 架构上基于 CUTLASS 3.x / CuTe 的继任者。它通过 `PrepackedLayoutBTemplate` 按 `PPBlockShape_NK = Shape<_128, _64>` 预打包权重以配合 `wgmma`（`cute::GMMA::rs_op_selector`，寄存器-共享内存混合操作数，因量化权重必须走寄存器反量化所以转置为 `Ct = Bt * At` 使权重位于 LHS），并按 `should_interleave` 自动决定是否使用 `get_interleaved_blk_layout`（4-bit 升维至 FP16/BF16 时交织为 `(2, 4):(4, 1)`，而升维至 FP8/INT8 时用 `prmt` 查表无需交织）。

6. **Python 调度约束与对齐填充**：[`vllm/model_executor/layers/quantization/utils/marlin_utils.py`](upstream/vllm/main-marlin_utils.py-L21-L102.txt)（L21–L102、L221–L253、L509–L601）
   - 核验结论：Marlin 仅支持 `MARLIN_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]` 与 `device_capability >= 75`（CUDA）；对 `N`、`K` 要求满足 `(N % 64 == 0 and K % 128 == 0)` 或 `(N % 128 == 0 and K % 64 == 0)`，不满足时由 `marlin_padded_nk` 零填充（会引入运行期激活 pad / 输出 slice 开销）；缩放因子与零点也在模型加载阶段经 `marlin_permute_scales`、`marlin_zero_points` 离线重排。
