# 参考资料与证据

主题：Blackwell／FP4（NVFP4／MXFP4）与微缩放量化：块大小 16／32 微缩放格式与 `tcgen05` 张量核指令怎样改变训练与推理边界？
检索时间：`2026-12-03T11:03:20+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | NVFP4 采用 E2M1（1-2-1，最大有限值 `6.0`）与两级微缩放：每 16 个元素共享 FP8 E4M3 局部缩放因子 + 张量级 FP32 全局缩放因子 `global_amax / (448 * 6)` | TransformerEngine `d40d1c62...`：`nvfp4.rst` Data Format、`core_nvfp4.cuh` `compute_decoding_scaling_factor` | [nvfp4.rst](evidence/upstream/TransformerEngine/nvfp4.rst)、[core_nvfp4.cuh](evidence/upstream/TransformerEngine/core_nvfp4.cuh) | NVIDIA Blackwell SM100+ 硬件定义与 TE 配方默认配置 |
| S2 | E2M1 与 PTX `cvt.rn.satfinite.e2m1x2.f32` 具有 16 个离散值 `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` 及精确 RTNE 半数舍入边界；NaN 饱和为 `+6.0` | TransformerEngine `d40d1c62...`：`reference_nvfp4.py` `cast_to_fp4x2`、`ptx.cuh` `stochastic_round_fp4_e2m1` | [reference_nvfp4.py-excerpt.txt](evidence/upstream/TransformerEngine/reference_nvfp4.py-excerpt.txt)、[ptx.cuh-fp4-sr-excerpt.txt](evidence/upstream/TransformerEngine/ptx.cuh-fp4-sr-excerpt.txt) | CPU 模拟实现已在本节单测验证与 `reference_nvfp4.py` 一致 |
| S3 | MXFP4 按 OCP MX 规范使用 `k=32` 与纯 2 的幂次 `E8M0`（bias=127，`0xFF=NaN`）；`ROUND_UP` 按 `2^ceil(log2(amax/6))` 计算 | TransformerEngine `quantize_mxfp4.cuh`、Triton `9881bfbfb...` `_downcast_to_mxfp.py` `_compute_quant_and_scale` | [quantize_mxfp4.cuh-excerpt.txt](evidence/upstream/TransformerEngine/quantize_mxfp4.cuh-excerpt.txt)、[_downcast_to_mxfp.py-excerpt.txt](evidence/upstream/triton/_downcast_to_mxfp.py-excerpt.txt) | OCP MX v1.0 标准格式与 Triton/TE 实现一致 |
| S4 | NVFP4 预训练（12B 模型 10T tokens，MMLU-Pro `62.58%` vs FP8 `62.62%`）依赖 2D `16×16` 权重缩放、仅用于 `wgrad` 的 `16×16` RHT、梯度随机舍入及 ~15% 高精度保留层；8B 1T 对比中 MXFP4 需多训 `36%` token 追平 NVFP4 | NVIDIA *Pretraining Large Language Models with NVFP4*（arXiv:`2509.25149v2`，§4.2、§5、Appendix C、E.4.1）；TE `nvfp4.rst` | [paper-notes.md](evidence/paper-notes.md)、[nvfp4.rst](evidence/upstream/TransformerEngine/nvfp4.rst) | 原论文实验基于 hybrid Mamba-Transformer 架构，迁移到纯 Dense/MoE 需结合具体层敏感度验证 |
| S5 | Four Over Six（4/6）针对 E2M1 `[4, 6]` 步长骤增至 `2.0` 的问题，对每 `1×16` 块评估 `map6` 与 `1.5×` `map4` 候选并择优，TE 中默认将全球 E4M3 上限收紧为 `256` | Cook et al. *Four Over Six*（arXiv:`2512.02010`）；TE `quantize_4over6_kernel.cuh` `compute_scale_pair` | [paper-notes.md](evidence/paper-notes.md)、[quantize_4over6_kernel.cuh-excerpt.txt](evidence/upstream/TransformerEngine/quantize_4over6_kernel.cuh-excerpt.txt) | TE 目前将 4/6 面向推理与 RL 后训练，暂未与 RHT 预训练路径叠加 |
| S6 | Blackwell `tcgen05` FP4 GEMM 仅支持 `TN` 布局（A 行主序、B 列主序即转置，沿 `K` 连续且 `K % 32 == 0`），并将 Scale 存储于 TMEM（`TensorMemoryScalesLayout`） | TE `nvfp4.rst` Handling transposes；vLLM `03344b1b...` `nvfp4_scaled_mm_kernels.cu`；Triton `11-tcgen05-mma-scaled.py` | [nvfp4_scaled_mm_kernels.cu-excerpt.txt](evidence/upstream/vllm/nvfp4_scaled_mm_kernels.cu-excerpt.txt)、[11-tcgen05-mma-scaled.py-excerpt.txt](evidence/upstream/triton/11-tcgen05-mma-scaled.py-excerpt.txt) | SM100/SM120（Blackwell）专属硬件限制，Hopper/Ada 无原生 `tcgen05` |
| S7 | Scale 必须采用 `128×4` 5D Swizzle 布局 `[M//128, K_s//4, 32, 4, 4]`；Triton Gluon 教程记录未重排行主序加载会因 L2/L1TEX 扇区利用率低跌至 `67–70 TFLOP/s`，5D Swizzle + TMA + `tcgen05_copy` 达 `2092–2148 TFLOP/s` | vLLM `nvfp4_utils.cuh` `cvt_quant_to_fp4_get_sf_out_offset`；Triton `11-tcgen05-mma-scaled.py` `swizzle_scales_packed_block` 与基准输出表 | [nvfp4_utils.cuh](evidence/upstream/vllm/nvfp4_utils.cuh)、[11-tcgen05-mma-scaled.py-excerpt.txt](evidence/upstream/triton/11-tcgen05-mma-scaled.py-excerpt.txt) | `67–2148 TFLOP/s` 为 Triton 上游教程记录的 Blackwell 基准（`8192³`），本机为 CPU 环境未复测 GPU 吞吐 |

## 源码记录

### 1. NVIDIA TransformerEngine
- **官方仓库与远端 URL**：`https://github.com/NVIDIA/TransformerEngine.git`（Apache-2.0，见 [LICENSE](evidence/upstream/TransformerEngine/LICENSE)）
- **获取时间**：`2026-12-03T11:03:20+08:00`
- **核验分支与完整 commit SHA**：`origin/main` @ `d40d1c6291503f68b7e62e18273a4af6c01cccb8`（提交时间 `2026-12-02 13:36:15 -0800`）
- **相关文件与固定永久链接**：
  - [nvfp4.rst](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/docs/features/low_precision_training/nvfp4/nvfp4.rst)
  - [core_nvfp4.cuh](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh)
  - [quantize_mxfp4.cuh](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/cast/mxfp4/quantize_mxfp4.cuh)
  - [quantize_4over6_kernel.cuh](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/cast/nvfp4/quantize_4over6_kernel.cuh)
  - [ptx.cuh](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/common/util/ptx.cuh)
  - [reference_nvfp4.py](https://github.com/NVIDIA/TransformerEngine/blob/d40d1c6291503f68b7e62e18273a4af6c01cccb8/transformer_engine/pytorch/custom_recipes/reference_nvfp4.py)
- **元数据索引**：[SOURCE_METADATA.json](evidence/upstream/TransformerEngine/SOURCE_METADATA.json)

### 2. vLLM
- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`（Apache-2.0，见 [LICENSE](evidence/upstream/vllm/LICENSE)）
- **获取时间**：`2026-12-03T11:03:20+08:00`
- **核验分支与完整 commit SHA**：`origin/main` @ `03344b1b7cb1a8b6071cceab2ff195a4bbb2698b`（提交时间 `2026-12-03 10:54:30 +0800`）
- **相关文件与固定永久链接**：
  - [nvfp4_utils.cuh](https://github.com/vllm-project/vllm/blob/03344b1b7cb1a8b6071cceab2ff195a4bbb2698b/csrc/quantization/fp4/nvfp4_utils.cuh)
  - [nvfp4_scaled_mm_kernels.cu](https://github.com/vllm-project/vllm/blob/03344b1b7cb1a8b6071cceab2ff195a4bbb2698b/csrc/quantization/fp4/nvfp4_scaled_mm_kernels.cu)
- **元数据索引**：[SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)

### 3. Triton
- **官方仓库与远端 URL**：`https://github.com/triton-lang/triton.git`（MIT，见 [LICENSE](evidence/upstream/triton/LICENSE)）
- **获取时间**：`2026-12-03T11:03:20+08:00`
- **核验分支与完整 commit SHA**：`origin/main` @ `9881bfbfb1b954b67629dffa015bbd9aa9aa4aea`（提交时间 `2026-12-02 16:46:31 -0800`）
- **相关文件与固定永久链接**：
  - [11-tcgen05-mma-scaled.py](https://github.com/triton-lang/triton/blob/9881bfbfb1b954b67629dffa015bbd9aa9aa4aea/python/tutorials/gluon/11-tcgen05-mma-scaled.py)
  - [_downcast_to_mxfp.py](https://github.com/triton-lang/triton/blob/9881bfbfb1b954b67629dffa015bbd9aa9aa4aea/python/triton_kernels/triton_kernels/numerics_details/mxfp_details/_downcast_to_mxfp.py)
- **元数据索引**：[SOURCE_METADATA.json](evidence/upstream/triton/SOURCE_METADATA.json)

## 论文记录与阅读笔记

详见 [paper-notes.md](evidence/paper-notes.md)，覆盖：
- NVIDIA, *Pretraining Large Language Models with NVFP4*, arXiv:`2509.25149v2`（2025-09-29 / v2 2026-03-04），https://arxiv.org/abs/2509.25149
- Cook et al., *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling*, arXiv:`2512.02010`（2025-12-01 / 2026-05-09），https://arxiv.org/abs/2512.02010
- Open Compute Project (OCP), *OCP Microscaling Formats (MX) Specification v1.0*

## 可复现证据

- 本节练习与实验代码：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)
- CPU 实验输出 JSON：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 自动化校验日志：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
