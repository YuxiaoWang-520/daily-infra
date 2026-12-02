# 参考资料与证据

主题：为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？检索时间：`2026-12-02T15:23:12+08:00`（Asia/Shanghai）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 朴素两步反量化在 `4096 × 4096, M = 1, G = 128` 场景下产生 `72.27 MiB` HBM 流量（FP16 基线 `32.02 MiB` 的 `2.26×`），融合路径压缩至 `8.27 MiB`（`3.87×`） | 字节账本推导 + 本地 CPU 复算（`answers.py::evaluate_gemm_schemes`） | [results.json](evidence/runs/cpu/results.json)、[answers.py](code/answers.py) | 精确字节计数；延迟基于公开硬件带宽的解析 Roofline，非 GPU 实测 |
| S2 | MARLIN 通过离线 `16 × 64` 瓦片重排、4 级 `cp.async` 流水、反量化与 MMA 交织，在中小 batch 下逼近 `~3.87×`（`16 / 4.125`）理论权重压缩加速 | Frantar 等，*MARLIN*，`arXiv:2408.11743`（2024-08-21；PPoPP 2025），§3.1–3.4；vLLM `16463f0f` `marlin_template.h`、`marlin.cuh` | [paper-notes.md](evidence/paper-notes.md)、[source-notes.md](evidence/source-notes.md)、[marlin_template.h 片段](evidence/upstream/vllm/main-marlin-marlin_template.h-L700-L791.txt) | 论文实测数据仅作背景参考；vLLM `main` 已扩展零点、BF16、FP8/FP4 与 MoE |
| S3 | 交织打包序 `[0, 2, 4, 6, 1, 3, 5, 7]` 配合 `lop3.b32`（`immLut = 0xEA`）、`0x6400`（FP16 `1024.0`）、`sub.f16x2` 与 `fma.rn.f16x2(1/16, -64/-72)` 仅用 9 条指令零 `cvt` 解出 8 个 FP16；BF16 因 7 位尾数须用 `0x4300` 且显式 `q >>= 4` | Kim 等，`arXiv:2211.10017`；Lin 等 *AWQ*，`arXiv:2306.00978` §4.2；vLLM `16463f0f` `awq/dequantize.cuh:L17-L95`、`marlin/dequant.h:L116-L208` | [dequantize.cuh](evidence/upstream/vllm/main-awq-dequantize.cuh-L1-L102.txt)、[dequant.h](evidence/upstream/vllm/main-marlin-dequant.h-L1-L226.txt)、[results.json](evidence/runs/cpu/results.json) | 全部 16 个 nibble 与 `torch.float16` 逐 bit 验证一致；PTX 指令发射需 `sm_75+` |
| S4 | `mma.sync.aligned.m16n8k16` 的 Matrix B 片段由 `col = lane // 4`、`row ∈ {2*(lane%4) + {0, 1, 8, 9}}` 决定；Marlin 离线重排写至 `th_id * 4 + warp_id` 以凑成 128-bit `int4` 连续加载 | NVIDIA PTX ISA（warp-level `mma`）；vLLM `16463f0f` `awq_marlin_repack.cu:L77-L160`、`gptq_marlin_repack.cu:L79-L157`、`marlin_mma.h:L1-L76`、`marlin_utils.py:L221-L253, L509-L601` | [awq_marlin_repack.cu](evidence/upstream/vllm/main-marlin-awq_marlin_repack.cu-L77-L160.txt)、[marlin_mma.h](evidence/upstream/vllm/main-marlin-marlin_mma.h-L1-L76.txt)、[marlin_utils.py](evidence/upstream/vllm/main-marlin_utils.py-L509-L601.txt) | 对应 Ampere `sm_80+` 路径（`sm_75` 拆两条 `m16n8k8`）；已在 CPU 端完成 `16 × 64` 瓦片重排矩阵乘验证 |
| S5 | Hopper 架构上基于 CUTLASS 3.x / CuTe 的 Machete 使用 `PPBlockShape_NK = <128, 64>` 与 `Ct = Bt * At` 转置配合 `wgmma` RS 形态，并仅在 4-bit 升维至 16-bit 时启用交织布局 `(2, 4):(4, 1)` | vLLM `16463f0f` `csrc/quantization/machete/Readme.md`、`machete_interleaving_utils.cuh`、`machete_prepacked_layout.cuh:L25-L105` | [machete Readme](evidence/upstream/vllm/main-machete-Readme.md-L1-L45.txt)、[machete_interleaving_utils.cuh](evidence/upstream/vllm/main-machete-machete_interleaving_utils.cuh-L1-L35.txt)、[machete_prepacked_layout.cuh](evidence/upstream/vllm/main-machete-machete_prepacked_layout.cuh-L25-L105.txt) | 适用于 Hopper `sm_90+`；未展开完整 CUTLASS collective mainloop |
| S6 | 随 batch size $M$ 增大，融合 W4A16 先撞上 FP16 Tensor Core 算力墙，随后被 FP8 W8A8（2× 峰值算力）与含反量化开销下的原生 FP16 反超 | NVIDIA A100／H100 官方公开规格书 + 本地解析 Roofline 与指令开销模型（`answers.py::find_crossover_batch_sizes`） | [paper-notes.md](evidence/paper-notes.md)、[results.json](evidence/runs/cpu/results.json) | 理论模型估算（未含 L2 复用、Split-K 锁与真实 boost 频率波动），具体线上拐点需在目标 GPU 实测校准 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（使用本地已拉取的 `.cache/upstream/vllm` 浅克隆缓存，本任务仅以只读 `git show` 访问，未修改缓存）
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02T14:22:14+08:00`）
- **稳定版本／tag 与默认分支的关系**：本次缓存为 `origin/main` 单提交浅历史，不把默认分支行为等同于历史稳定发行版默认值；所有代码引用均以该完整 commit SHA 固定。
- **相关文件、函数与固定 commit 永久链接**（完整 SHA-256 清单见 [evidence/source-manifest.json](evidence/source-manifest.json)）：
  - `csrc/quantization/awq/dequantize.cuh`（`dequantize_s4_to_fp16x2`）：[Permalink L1–L102](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/awq/dequantize.cuh#L1-L102)
  - `csrc/quantization/marlin/dequant.h`（`lop3`、`dequant<half2/nv_bfloat162, kU4B8/kU4>`）：[Permalink L1–L226](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/dequant.h#L1-L226)
  - `csrc/quantization/marlin/awq_marlin_repack.cu`（`awq_marlin_repack_kernel::repack_tile`）：[Permalink L77–L160](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/awq_marlin_repack.cu#L77-L160)
  - `csrc/quantization/marlin/gptq_marlin_repack.cu`（`gptq_marlin_repack_kernel::repack_tile`）：[Permalink L79–L157](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/gptq_marlin_repack.cu#L79-L157)
  - `csrc/quantization/marlin/marlin_mma.h`（`mma`、`mma_trans`）：[Permalink L1–L76](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_mma.h#L1-L76)
  - `csrc/quantization/marlin/marlin.cuh`（`pipe_stages`、`tile_k_size`、`cp_async4`）：[Permalink L16–L40](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin.cuh#L16-L40) · [Permalink L116–L148](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin.cuh#L116-L148)
  - `csrc/quantization/marlin/marlin_template.h`（`fetch_to_shared`、`fetch_to_registers`、`matmul`、主循环）：[Permalink L700–L791](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_template.h#L700-L791) · [Permalink L911–L1025](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_template.h#L911-L1025) · [Permalink L1374–L1404](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_template.h#L1374-L1404)
  - `csrc/quantization/machete/`（`Readme.md`、`machete_interleaving_utils.cuh`、`machete_prepacked_layout.cuh`）：[Permalink Readme](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/Readme.md#L1-L45) · [Permalink interleaving](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/machete_interleaving_utils.cuh#L1-L35) · [Permalink prepacked_layout](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/machete_prepacked_layout.cuh#L25-L105)
  - `vllm/model_executor/layers/quantization/utils/marlin_utils.py`（`MARLIN_SUPPORTED_GROUP_SIZES`、`marlin_padded_nk`、`get_scale_perms`、`marlin_zero_points`、`awq_to_marlin_zero_points`）：[Permalink L21–L102](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L21-L102) · [Permalink L221–L253](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L221-L253) · [Permalink L509–L601](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L509-L601)
- **本地归档片段与许可证**：16 个逐字节截取片段 + 上游 Apache-2.0 许可证（[LICENSE](evidence/upstream/vllm/LICENSE)），阅读整理见 [evidence/source-notes.md](evidence/source-notes.md)。

## 论文记录与阅读笔记

1. **MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models**，Elias Frantar、Roberto L. Castro、Jiale Chen、Torsten Hoefler、Dan Alistarh。首次提交 `2024-08-21`，录用于 PPoPP 2025，`arXiv:2408.11743`，[arXiv 摘要页](https://arxiv.org/abs/2408.11743)。访问日期：`2026-12-02`。核对范围：§3.1–3.4（动机、Ampere 分层执行、混合精度挑战、离线重排与反量化流水线）。
2. **Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production**，Young Jin Kim、Rawn Henry、Raffy Fahim、Hany Hassan Awadalla。首次提交 `2022-11-18`，EMNLP / SustaiNLP 2022，`arXiv:2211.10017`，[arXiv 摘要页](https://arxiv.org/abs/2211.10017)。访问日期：`2026-12-02`。核对范围：`lop3.b32` 与 IEEE-754 `0x6400` 尾数注入快速反量化原理及其在 FasterTransformer / CUTLASS 中的落地。
3. **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration**，Ji Lin、Jiaming Tang、Haotian Tang、Shang Yang 等。`arXiv:2306.00978`，MLSys 2024 Best Paper，[arXiv 摘要页](https://arxiv.org/abs/2306.00978)。访问日期：`2026-12-02`。核对范围：§4.2 TinyChat 的 GPU 4-bit 交织打包序 `[0, 2, 4, 6, 1, 3, 5, 7]` 与融合算子动机。

自写论文阅读笔记、符号对照与论文／实现差异见 [evidence/paper-notes.md](evidence/paper-notes.md)（未重新复制完整论文 PDF）。

## 官方文档与其他资料

- **NVIDIA PTX ISA — Warp-Level Matrix Instructions (`mma.sync.aligned.m16n8k16`)**：[NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)，访问日期 `2026-12-02`，支撑 Matrix B 片段的 `groupID = lane // 4`、`row ∈ {2*(lane%4) + {0, 1, 8, 9}}` 映射。
- **NVIDIA H100 & A100 Tensor Core GPU 官方规格参数**：访问日期 `2026-12-02`，仅用于解析 Roofline 模型的峰值输入（H100 SXM5：`3350 GB/s`、`989 TFLOPS` FP16 稠密、`1979 TFLOPS` FP8 稠密；A100 SXM4 80GB：`2039 GB/s`、`312 TFLOPS` FP16 稠密）。

## 可复现证据

- 本地验证环境：macOS arm64 CPU，Python `3.12.16`，PyTorch `2.15.0`（CPU，`cuda_available = false`），Ruff `0.17.3`。
- 运行输出与校验日志：
  - Ruff 检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)
  - Ruff 格式检查：[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)
  - Mypy 严格类型检查：[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - 单元测试（普通模式）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)
  - 单元测试（`-O` 优化模式）：[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - CPU 复算 CLI 日志与 JSON 报告：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 全部归档文件的 SHA-256 校验清单：[evidence/SHA256SUMS](evidence/SHA256SUMS)。
