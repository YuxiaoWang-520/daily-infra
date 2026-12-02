# 参考资料与证据

主题：FP8（E4M3／E5M2）与 INT8 的数值差异，以及延迟缩放、动态缩放与块级缩放对硬件执行的影响。检索与核验时间：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | E4M3（`1-4-3`，bias `7`，无 Inf，仅 `0x7F`/`0xFF` NaN，上限 `448`）与 E5M2（`1-5-2`，bias `15`，IEEE Inf／NaN，上限 `57344`）位级定义及前向 E4M3／反向 E5M2 延迟缩放设计 | Micikevicius 等（2022），`arXiv:2209.05433`（v2 `2022-09-29`），Section 2、Table 1、Section 4 | [论文笔记](evidence/paper-notes.md)、[纯 Python 编解码与对照](code/answers.py) | 论文定义交换格式与延迟缩放原则；溢出是否饱和取决于具体硬件／框架转换指令 |
| S2 | PyTorch `torch.float8_e4m3fn` 对 `>= 448` 及 `±inf` 饱和到 `±448`，而 `torch.float8_e5m2` 在中点 `61440.0` 按 IEEE 规则溢出到 `±inf` | 本地安装构建 PyTorch `2.15.0` CPU 实测（全 256 字节 + `1,068` 边界／随机 `float32` 编码点） | [单元测试](code/test_answers.py)、[CPU 实测报告](evidence/runs/cpu/results.json) | 仅断言 PyTorch `2.15.0` CPU 原生转换语义；不自动外推至开启非饱和模式或特定硬件指令变体 |
| S3 | DeepSeek-V3 采用 `1×128` 激活与 `128×128` 权重在线块级 E4M3 量化，并因 Hopper WGMMA ~14 位有效内部累加精度，每 `N_C=128`（4 条 WGMMA）提升至 CUDA Core FP32 累加，相对 BF16 训练损失误差 `< 0.25%` | DeepSeek-AI（2024／2025），`arXiv:2412.19437`（v2 `2025-02-18`），Section 3.3、3.3.1、3.3.2、Figure 6、Figure 7 | [论文笔记](evidence/paper-notes.md)、[块级 GEMM 与累加提升教学实验](code/answers.py) | 本机无 Hopper GPU，未复测 H800 实际时钟周期与硬件微架构电路；CPU 实验仅验证数学恒等式与尾数截断趋势 |
| S4 | TransformerEngine 延迟缩放使用 `scaled_max = fp8_max * 2^(-margin)`、`scale = scaled_max / amax` 滚动历史更新，零／非有限 `amax` 保留旧 scale，多卡通过 `reduce_and_update_fp8_tensors` 统一规约 | NVIDIA TransformerEngine `origin/main` `3326e96e83035d66662b6e613cefa70e7087819f`：`delayed_scaling.cu:L31-L155, L259-L311`、`recipe/__init__.py:L200-L310`、`quantization.py:L763-L819` | [源码笔记](evidence/source-notes.md)、[TE 片段](evidence/upstream/TransformerEngine/main-delayed_scaling.cu-L31-L155.txt) | 反映该 `origin/main` commit 的实现；`pytorch/fp8.py` 已标为废弃，活跃入口在 `pytorch/quantization.py` |
| S5 | TransformerEngine Current Scaling 通过 `amax_kernel` 全局规约 + `recipe_common.cuh`（`scale_bits &= 0xFF800000` 强制 2 的幂次）；`Float8BlockScaling` 默认 `E4M3`、`1D` 激活／`2D` 权重（`kTileDim=128`）并强制 `use_split_accumulator=True` | 同上 commit：`current_scaling.cu:L36-L81`、`recipe_common.cuh:L17-L57`、`fp8_block_scaling.cu:L15-L75`、`recipe/__init__.py:L313-L370, L427-L530` | [源码笔记](evidence/source-notes.md)、[recipe_common.cuh](evidence/upstream/TransformerEngine/main-recipe_common.cuh-L17-L57.txt)、[Float8BlockScaling](evidence/upstream/TransformerEngine/main-recipe-__init__.py-L427-L530.txt) | 仅核验默认分支源码，不宣称与早期稳定发行版默认值完全相同 |
| S6 | vLLM 推理线性层仅用 `float8_e4m3fn`；`weight_block_size` 强制动态激活并绑定 `weight_scale_inv` + `kFp8Dynamic128Sym`，非块级动态优先选 `kFp8DynamicTokenSym`；全张量动态需两次读 HBM，而逐 token 用单 CTA 规约、`1×128` 组量化在共享内存缓存输入避免双读 DRAM 并支持 `SCALE_UE8M0` | vLLM `origin/main` `16463f0f386fe6260fb6c0c037f28f687c8a122b`：`fp8.py:L92-L165, L245-L365`、`quant_utils.py:L201-L249`、`common.cu:L176-L260`、`per_token_group_quant.cu:L43-L175`、`scaled_mm_blockwise_sm90_fp8_dispatch.cuh:L25-L75` | [源码笔记](evidence/source-notes.md)、[vLLM 片段](evidence/upstream/vllm/main-per_token_group_quant.cu-L43-L175.txt) | 反映该 `origin/main` commit 的算子分派与 CUDA 内核实现；实际后端选择还取决于运行期硬件算力与编译选项 |
| S7 | TransformerEngine 的 `scale`（`scaled_max / amax`）与 vLLM 的 `scale`／`weight_scale_inv`（`amax / max_fp8`）互为倒数 | TE `delayed_scaling.cu:L141`、`recipe_common.cuh:L35` 对比 vLLM `common.cu:L249`、`per_token_group_quant.cu:L69`、`fp8.py:L357-L358` | [源码笔记 §4](evidence/source-notes.md) | 仅针对已核验源码中同名字段的数值方向对比 |

## 源码记录

### 1. NVIDIA TransformerEngine

- **官方仓库与远端 URL**：`https://github.com/NVIDIA/TransformerEngine.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`3326e96e83035d66662b6e613cefa70e7087819f`（上游提交时间 `2026-12-01 23:16:22 -0800`）
- **稳定版本／tag 与默认分支的关系**：本地只读上游缓存为单提交浅克隆（grafted），未拉取 release tag；正文所有源码结论均明确限定为该 `origin/main` commit，不冒充历史稳定发布版的默认行为。
- **相关文件、函数与固定 commit 永久链接**：
  - [`transformer_engine/common/recipe/__init__.py`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/__init__.py)（`Format`、`DelayedScaling`、`Float8CurrentScaling`、`Float8BlockScaling`）
  - [`transformer_engine/common/recipe/delayed_scaling.cu`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/delayed_scaling.cu)（`fp8_dtype_max`、`amax_and_scale_update_impl::kernel`、`amax_and_scale_update`）
  - [`transformer_engine/common/recipe/current_scaling.cu`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/current_scaling.cu)（`amax_kernel`）
  - [`transformer_engine/common/recipe/recipe_common.cuh`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/recipe_common.cuh)（`compute_scale_from_amax`）
  - [`transformer_engine/common/recipe/fp8_block_scaling.cu`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/fp8_block_scaling.cu)（`kTileDim = 128`、`fp8_block_scaling_compute_partial_amax_kernel`）
  - [`transformer_engine/pytorch/quantization.py`](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/pytorch/quantization.py)（`get_default_fp8_recipe`、`reduce_and_update_fp8_tensors`）
- **本地归档与许可证**：11 个按行号提取的源码片段及完整 Apache-2.0 [LICENSE](evidence/upstream/TransformerEngine/LICENSE) 均归档于 `evidence/upstream/TransformerEngine/`。

### 2. vLLM

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（上游提交时间 `2026-12-02 14:22:14 +0800`）
- **稳定版本／tag 与默认分支的关系**：本地只读上游缓存为单提交浅克隆（grafted），未拉取 release tag；正文已标明结论对应上述 `origin/main` commit。
- **相关文件、函数与固定 commit 永久链接**：
  - [`vllm/model_executor/layers/quantization/fp8.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/fp8.py)（`Fp8Config`、`Fp8LinearMethod`、`Fp8MoEMethod`）
  - [`vllm/model_executor/layers/quantization/utils/quant_utils.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/quant_utils.py)（`kFp8StaticTensorSym`、`kFp8DynamicTensorSym`、`kFp8DynamicTokenSym`、`kFp8Dynamic128Sym`）
  - [`csrc/quantization/w8a8/fp8/common.cu`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/common.cu)（`segmented_max_reduction_strided`、`dynamic_per_token_scaled_fp8_quant_kernel_strided`）
  - [`csrc/quantization/w8a8/fp8/per_token_group_quant.cu`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/per_token_group_quant.cu)（`ComputeGroupScale`、`QuantizeGroup`、`per_token_group_quant_8bit_kernel`）
  - [`csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh)（`cutlass_3x_gemm_fp8_blockwise`、`Sm90BlockwiseScaleConfig`）
- **本地归档与许可证**：6 个按行号提取的源码片段及完整 Apache-2.0 [LICENSE](evidence/upstream/vllm/LICENSE) 均归档于 `evidence/upstream/vllm/`。

## 论文记录与阅读笔记

1. **FP8 Formats for Deep Learning**，Paulius Micikevicius、Dušan Stošić、Neil Burgess 等 15 位作者（NVIDIA／Arm／Intel）。首次提交 `2022-09-12`，v2 修订 `2022-09-29`，`arXiv:2209.05433`（[arXiv 摘要页](https://arxiv.org/abs/2209.05433)）。访问日期：`2026-12-02`。实际核对 Section 2、Table 1、Delayed Scaling 机制与 Section 4 总结；阅读笔记与实现差异见 [evidence/paper-notes.md](evidence/paper-notes.md) §1。
2. **DeepSeek-V3 Technical Report**，DeepSeek-AI 等。首次提交 `2024-12-27`（v1），v2 修订 `2025-02-18`，`arXiv:2412.19437`（[arXiv 摘要页](https://arxiv.org/abs/2412.19437)）。访问日期：`2026-12-02`。实际核对 Section 3.3、3.3.1、3.3.2 及 Figure 6、Figure 7；阅读笔记与实现差异见 [evidence/paper-notes.md](evidence/paper-notes.md) §2。

原文未整篇复制到本仓库，仅归档原创阅读笔记与符号／实现映射，读者可通过 arXiv 链接直接查阅原文。

## 可复现证据

- **本地实验环境**：macOS arm64、Python `3.12.16`、PyTorch `2.15.0`（CPU，`cuda_available=false`）、Ruff `0.17.3`。
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)。
- **原始运行记录**：
  - 单元测试普通模式：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)
  - 单元测试 `-O` 模式：[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - Ruff 检查、格式检查与 `mypy --strict`：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - CPU 数值报告与 CLI 输出：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **图源与完整性清单**：[figures/fp8-scaling-strategies.mmd](figures/fp8-scaling-strategies.mmd)、[evidence/SHA256SUMS](evidence/SHA256SUMS)。
