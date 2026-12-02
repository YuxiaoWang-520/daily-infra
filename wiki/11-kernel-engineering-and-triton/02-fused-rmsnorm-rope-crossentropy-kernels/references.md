# 参考资料与证据

主题：非 GEMM 访存密集算子（RMSNorm、RoPE、Fused Linear CrossEntropy）怎样用 Triton 融合消除中间 HBM 读写与巨型 Logits 显存墙？

检索与核验时间：`2026-12-02T17:24:00+08:00`（`Asia/Shanghai`）。

---

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 非融合行级归约算子（如 Softmax）在 PyTorch 中需多次往返 HBM（`8MN + 4M` 元素），单遍 SRAM 行驻留配合 `next_power_of_2` 与越界掩码可压到 `2MN` | `triton-lang/triton` @ `34bdf98639681467f02cc723f771cc6c7c3c37eb`，[`python/tutorials/02-fused-softmax.py#L42-L130`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/02-fused-softmax.py#L42-L130) | [02-fused-softmax.py-naive-and-kernel.txt](evidence/upstream/triton/02-fused-softmax.py-naive-and-kernel.txt) | 适用于单行可驻留片上 SRAM／寄存器的宽度 |
| S2 | Norm 反向传播需保存每行 FP32 `rstd`，并通过 `GROUP_SIZE_M` 局部缓冲 + `tl.atomic_cas` 锁与第二阶段无锁列归约 `_layer_norm_bwd_dwdb` 避免 `dw` 原子争用；单行融合上限约 `64 KiB` | `triton-lang/triton` @ `34bdf98639681467f02cc723f771cc6c7c3c37eb`，[`python/tutorials/05-layer-norm.py#L133-L295`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/05-layer-norm.py#L133-L295) | [05-layer-norm.py-fwd-and-bwd.txt](evidence/upstream/triton/05-layer-norm.py-fwd-and-bwd.txt) | 源码为 LayerNorm（含 `mean`／`db`），RMSNorm 对应去掉均值项 `c2` 与 `db` |
| S3 | RMSNorm 定义为去均值中心化的均方根缩放归一 | Zhang & Sennrich (2019), *Root Mean Square Layer Normalization*, `arXiv:1910.07467`, Section 3, Eq. (4) | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文为实数定义，混合精度 FP32 累加与残差融合见 vLLM 实现 |
| S4 | 生产引擎将 Residual Add + RMSNorm 融合并强制 FP32 累加，进一步支持 Triton 双路融合与 Helion 动态逐 Token 量化融合 | `vllm-project/vllm` @ `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[`vllm/model_executor/layers/layernorm.py#L79-L100`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/layernorm.py#L79-L100)、[`vllm/ir/ops/layernorm.py#L43-L63`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/ir/ops/layernorm.py#L43-L63)、[`vllm/kernels/triton/fused_pre_fc_norms.py#L9-L45`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/triton/fused_pre_fc_norms.py#L9-L45)、[`vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py#L174-L240`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py#L174-L240) | [layernorm.py-rmsnorm-and-fused-add.txt](evidence/upstream/vllm/layernorm.py-rmsnorm-and-fused-add.txt)、[fused_pre_fc_norms.py-triton-rmsnorm.txt](evidence/upstream/vllm/fused_pre_fc_norms.py-triton-rmsnorm.txt)、[rms_norm_dynamic_per_token_quant.py-helion-fused.txt](evidence/upstream/vllm/rms_norm_dynamic_per_token_quant.py-helion-fused.txt) | `origin/main` 开发快照，不同架构（Standard vs Gemma `+1` 偏移）存在细节差异 |
| S5 | RoPE 数学上是分块 $2\times 2$ 正交旋转，生产中预计算 `cos_sin_cache` 并支持 NeoX（半切分）与 GPT-J（奇偶交错）两种布局及原地 Q+K 融合 | Su et al. (2021), `arXiv:2104.09864`, Eq. (15)/(34)；`vllm-project/vllm` @ `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[`rotary_embedding/base.py#L81-L105`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/base.py#L81-L105) & `#L236-L291`、[`rotary_embedding/common.py#L18-L30`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/common.py#L18-L30) & `#L133-L174` | [rotary_embedding-base.py-cache-and-forward.txt](evidence/upstream/vllm/rotary_embedding-base.py-cache-and-forward.txt)、[rotary_embedding-common.py-neox-vs-gptj.txt](evidence/upstream/vllm/rotary_embedding-common.py-neox-vs-gptj.txt) | CUDA 原地语义在 `torch.compile` 下由 `maybe_inplace` 承接 |
| S6 | 在线 Softmax／LogSumExp 可按任意分块以 $(m, l)$ 重缩放递推精确计算，并支持跨块／跨 Rank 归约 | Milakov & Gimelshein (2018), `arXiv:1805.02867`, Algorithm 3；Wijmans et al. (2024), *Cut Cross-Entropy*, `arXiv:2411.09009`；Hsu et al. (2024), *Liger Kernel*, `arXiv:2410.10989` | [evidence/paper-notes.md](evidence/paper-notes.md) | 需在 FP32 维护滚动最大值与指数和 |
| S7 | veRL Triton Fused Linear Cross-Entropy 前向沿词表切分 `vocab_per_split=1024` 在片上算在线 LSE 与熵、从不物化 `[N, V]` logits；反向默认 `_Split_Dlogits_N`（`vocab_per_split=9504` + cuBLAS `addmm` FP32 累加），另提供零落盘 `_Total_Fuse_MN` | `volcengine/verl` @ `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`，[`verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py#L50-L185`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py#L50-L185)、[`verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py#L145-L361`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py#L145-L361) & `#L1668-L1843` | [lce_kernel.py-autograd.txt](evidence/upstream/verl/lce_kernel.py-autograd.txt)、[lce_cuda.py-fwd-online-lse.txt](evidence/upstream/verl/lce_cuda.py-fwd-online-lse.txt)、[lce_cuda.py-bwd-modes.txt](evidence/upstream/verl/lce_cuda.py-bwd-modes.txt) | `origin/main` 开发快照（`0.10.0.dev`）；`lce_cuda.py` 要求 `hidden_size % 128 == 0` 且在 CUDA GPU 执行 |
| S8 | 三个融合算子的分块前反向与 PyTorch Autograd 精确一致，且 Qwen 规模（`N=16384, D=4096, V=152064`）logits 墙与字节账本可精确复算 | 本节 CPU PyTorch 单元测试与理论字节模型 | [code/answers.py](code/answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt) | 数值精度在 CPU 实测通过；HBM 流量与 Roofline 耗时属于 `analytical_model_only`，未做 GPU 硬件实测 |

---

## 源码记录

### 1. `triton-lang/triton`

- **官方仓库与远端 URL**：`https://github.com/triton-lang/triton.git`
- **核验时间及 UTC offset**：`2026-12-02T17:24:00+08:00`
- **读取方式**：从本地只读浅层缓存 `.cache/upstream/triton` 执行 `git -C .cache/upstream/triton show 34bdf98639681467f02cc723f771cc6c7c3c37eb:<path>`（未修改缓存）。
- **核验的默认分支**：`origin/main`（`python/triton/__init__.py` 声明 `__version__ = '3.9.0'`，开发快照，非已发布稳定 tag）。
- **完整 commit SHA**：`34bdf98639681467f02cc723f771cc6c7c3c37eb`（提交时间 `2026-12-01 21:56:09 -0500`）。
- **相关文件与符号**：
  - `python/tutorials/02-fused-softmax.py`：`naive_softmax`、`softmax_kernel`、`softmax`
  - `python/tutorials/05-layer-norm.py`：`_layer_norm_fwd_fused`、`_layer_norm_bwd_dx_fused`、`_layer_norm_bwd_dwdb`、`LayerNorm`
- **固定 commit 永久链接**：
  - `https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/02-fused-softmax.py`
  - `https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/tutorials/05-layer-norm.py`
- **本地归档与许可证**：[evidence/upstream/triton/SOURCE_METADATA.json](evidence/upstream/triton/SOURCE_METADATA.json)、[evidence/upstream/triton/LICENSE.txt](evidence/upstream/triton/LICENSE.txt)（MIT）。

### 2. `volcengine/verl`

- **官方仓库与远端 URL**：`https://github.com/volcengine/verl.git`
- **核验时间及 UTC offset**：`2026-12-02T17:24:00+08:00`
- **读取方式**：从本地只读浅层缓存 `.cache/upstream/verl` 执行 `git -C .cache/upstream/verl show 60340a1e25d2069f6ab47cbc46ea1bce79cbee66:<path>`。
- **核验的默认分支**：`origin/main`（`verl/version/version` 为 `0.10.0.dev`，开发快照）。
- **完整 commit SHA**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`（提交时间 `2026-12-02 13:18:39 +0800`）。
- **相关文件与符号**：
  - `verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py`：`LinearCrossEntropy.forward`、`LinearCrossEntropy.backward`
  - `verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py`：`BackwardEnum`、`Config`、`efficient_entropy_kernel_general_mainloop`、`efficient_entropy_triton_kernel_epilogue`、`efficient_entropy_forward`、`efficient_entropy_backward_kernel_general_mainloop_MN`、`efficient_entropy_backward_kernel_general_d_logits_split_N`、`efficient_entropy_backward`
- **固定 commit 永久链接**：
  - `https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_kernel.py`
  - `https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py`
- **本地归档与许可证**：[evidence/upstream/verl/SOURCE_METADATA.json](evidence/upstream/verl/SOURCE_METADATA.json)、[evidence/upstream/verl/LICENSE.txt](evidence/upstream/verl/LICENSE.txt)（Apache-2.0）。

### 3. `vllm-project/vllm`

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **核验时间及 UTC offset**：`2026-12-02T17:24:00+08:00`
- **读取方式**：从本地只读浅层缓存 `.cache/upstream/vllm` 执行 `git -C .cache/upstream/vllm show 16463f0f386fe6260fb6c0c037f28f687c8a122b:<path>`。
- **核验的默认分支**：`origin/main`（开发快照）。
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`）。
- **相关文件与符号**：
  - `vllm/model_executor/layers/rotary_embedding/base.py`：`RotaryEmbeddingBase`、`RotaryEmbedding.forward_static`、`RotaryEmbedding.forward_cuda`
  - `vllm/model_executor/layers/rotary_embedding/common.py`：`rotate_neox`、`rotate_gptj`、`ApplyRotaryEmb.forward_static`
  - `vllm/model_executor/layers/layernorm.py`：`RMSNorm`、`GemmaRMSNorm`
  - `vllm/ir/ops/layernorm.py`：`rms_norm`、`fused_add_rms_norm`
  - `vllm/kernels/triton/fused_pre_fc_norms.py`：`_gemma_rms_norm`、`_fused_pre_fc_norms_kernel`
  - `vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py`：`rms_norm_dynamic_per_token_quant`
- **固定 commit 永久链接**：
  - `https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/base.py`
  - `https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/rotary_embedding/common.py`
  - `https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/layernorm.py`
  - `https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/triton/fused_pre_fc_norms.py`
  - `https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py`
- **本地归档与许可证**：[evidence/upstream/vllm/SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)、[evidence/upstream/vllm/LICENSE.txt](evidence/upstream/vllm/LICENSE.txt)（Apache-2.0）。

---

## 论文记录与阅读笔记

所有五篇原始论文的公式符号、假设前提与工程实现差异均已整理在 [evidence/paper-notes.md](evidence/paper-notes.md)（未附带完整 PDF 原文，遵循版权再分发边界）：

1. Biao Zhang, Rico Sennrich (2019-10-16), *Root Mean Square Layer Normalization*, `arXiv:1910.07467`, `https://arxiv.org/abs/1910.07467`（访问日期 `2026-12-02`）。
2. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu (2021-04-20; Neurocomputing 2024), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, `arXiv:2104.09864`, `https://arxiv.org/abs/2104.09864`（访问日期 `2026-12-02`）。
3. Maxim Milakov, Natalia Gimelshein (2018-05-08), *Online normalizer calculation for softmax*, `arXiv:1805.02867`, `https://arxiv.org/abs/1805.02867`（访问日期 `2026-12-02`）。
4. Pin-Lun (Byron) Hsu, Yun Dai, Vignesh Kothapalli, Qingquan Song, Shao Tang, Siyu Zhu, Steven Shimizu, Shivam Sahni, Haowen Ning, Yanning Chen (2024-10-14), *Liger Kernel: Efficient Triton Kernels for LLM Training*, `arXiv:2410.10989`, `https://arxiv.org/abs/2410.10989`（访问日期 `2026-12-02`）。
5. Erik Wijmans, Brody Huval, Alexander Hertzberg, Vladlen Koltun, Philipp Krähenbühl (2024-11-13), *Cut Your Losses in Large-Vocabulary Language Models*, `arXiv:2411.09009`, `https://arxiv.org/abs/2411.09009`（访问日期 `2026-12-02`）。

---

## 可复现证据

- 运行环境：`Python 3.12.16`、`PyTorch 2.15.0`、`Ruff 0.17.3`、`Mypy 2.4.1`，运行于 `macOS-27.0-arm64`（CPU）。
- 实验与静态检查原始输出：
  - 单元测试：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)
  - `-O` 优化模式单元测试：[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - Ruff 代码检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)
  - Ruff 安全规则检查（`--select S`）：[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)
  - Ruff 复杂度与重构规则检查（`--select C90,PLR`）：[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)
  - Ruff 格式检查：[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)
  - Mypy 严格类型检查（`--strict`）：[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - CPU 数值验证与理论字节账本汇总：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 图源：[figures/fused-non-gemm-hbm-flow.mmd](figures/fused-non-gemm-hbm-flow.mmd)
- 文件完整性校验清单：[evidence/SHA256SUMS](evidence/SHA256SUMS)
