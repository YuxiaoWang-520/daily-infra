# 参考资料与证据

主题：量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？检索与核验时间：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 均匀仿射映射 $r = S(q - Z)$ 及实数 $0$ 必须由同类型整数零点 $Z$ 精确表示（zero-padding 动机） | Jacob 等，arXiv `1712.05877v1`（CVPR 2018），§2.1 `Quantization scheme`，Eq. (1) | [paper-notes.md](evidence/paper-notes.md) | 面向均匀整数网格；不含浮点零点嵌入表变体 |
| S2 | 纯整型矩阵乘的四项展开（权重和与常数项可离线折叠，权重 $Z_w \neq 0$ 引入在线激活行和项） | Jacob 等，`1712.05877v1` §2.2–§2.3 Eq. (2)–(10)；Nagel 等，`2106.08295v1` §2.3 `Symmetric vs. asymmetric quantization` Eq. (13) | [paper-notes.md](evidence/paper-notes.md)、[answers.py](code/answers.py) | 适用于 per-tensor 或权重 per-output-channel；不含 per-group 融合内核 |
| S3 | 均匀仿射／对称量化公式、舍入误差界 $[-\frac{1}{2}s, \frac{1}{2}s]$、截断与舍入权衡及 MSE 范围搜索 | Nagel 等，arXiv `2106.08295v1`，§2.2 Eq. (4)–(8)、§2.2 `Quantization granularity`、§2.3 `Per-tensor and per-channel quantization`、§3.1 Eq. (14)–(16) | [paper-notes.md](evidence/paper-notes.md) | 仅覆盖局部张量级校准；不直接等价于端到端 LLM 困惑度最优 |
| S4 | 均匀舍入噪声方差 $\Delta^2 / 12$ 属于高率均匀误差近似，且在离群值撑大步长时大幅失效 | 基础概率论直接积分推导（核验确认 Nagel `2106.08295v1` 未将其列为编号公式），并经本机 CPU 实测验证边界 | [paper-notes.md](evidence/paper-notes.md)、[results.json](evidence/runs/cpu/results.json) | 仅在无截断且 $\Delta \ll \sigma$ 的光滑高率分布下近似成立 |
| S5 | PyTorch `observer.py` 强制包含 0（`min(min_val, 0)` / `max(max_val, 0)`）、`eps` 下界、对称 `qint8` 默认分母 `127.5` vs 受限 `127.0` 及 per-channel 极值统计路径 | PyTorch `origin/main` `66485cb7817fe710036e9d4be40ec567e62c3acb`，`torch/ao/quantization/observer.py` L348–L428、L558–L585、L763–L797 | [source-notes.md](evidence/source-notes.md)、[main-observer.py-L348-L428.txt](evidence/upstream/pytorch/main-observer.py-L348-L428.txt) | 已与本机 PyTorch `2.15.0` 逐行比对，整型路径完全一致 |
| S6 | PyTorch 伪量化与真实量化 CPU 内核采用 `inv_scale = 1.0f / sc` 与 `std::nearbyint`（round-half-to-even）并生成 STE 截断掩码 | PyTorch `66485cb7817fe710036e9d4be40ec567e62c3acb`，`fake_quantize.py` L228–L261、`FakeQuantPerTensorAffine.cpp` L31–L110、`FakeQuantPerChannelAffine.cpp` L32–L107、`QuantizedOpKernels.cpp` L2656–L2739 & L2795–L2873、`AffineQuantizerBase.cpp` L35–L172 | [source-notes.md](evidence/source-notes.md)、[results.json](evidence/runs/cpu/results.json) | 核验 CPU 内核实现；CUDA 内核与 FBGEMM AVX-512 路径未在本机运行 |
| S7 | per-group 有效位宽公式 $\text{bits}_{\text{eff}} = b + (b_{\text{scale}} + b_{\text{zp}}) / g$ 及各配置精确数值 | 直接代数推导并由 `effective_bits_per_weight` 核算与单元测试验证 | [answers.py](code/answers.py)、[results.json](evidence/runs/cpu/results.json) | 仅计权重与量化元数据纯位宽，不含张量对齐 padding 或框架头部开销 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（使用本地 `.cache/upstream/pytorch` 只读读取）
- **核验方式**：只读执行 `git -C .cache/upstream/pytorch show 66485cb7817fe710036e9d4be40ec567e62c3acb:<path>`，未改动缓存仓库任何工作树或引用
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`66485cb7817fe710036e9d4be40ec567e62c3acb`（提交时间 `2026-12-02 07:14:56 +0000`）
- **稳定版本／本地安装版关系**：本机运行环境为 PyTorch `2.15.0`（构建 commit `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`）。经 `difflib` 逐行比对，`UniformQuantizationObserverBase._calculate_qparams`、`MinMaxObserver.forward`、`PerChannelMinMaxObserver._forward` 与 `FakeQuantize.forward` 在全部整型仿射与对称路径上与 `origin/main` 完全一致（唯一 1 行差异位于浮点零点分支 `per_channel_affine_float_qparams`，不影响本节内容）。
- **相关文件与固定 commit 永久链接**：
  - [`torch/ao/quantization/observer.py` L348–L428](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L348-L428)（`_calculate_qparams`）
  - [`torch/ao/quantization/observer.py` L558–L585](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L558-L585)（`MinMaxObserver.forward`）
  - [`torch/ao/quantization/observer.py` L763–L797](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L763-L797)（`PerChannelMinMaxObserver._forward`）
  - [`torch/ao/quantization/fake_quantize.py` L228–L261](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/fake_quantize.py#L228-L261)（`FakeQuantize.forward`）
  - [`aten/src/ATen/native/quantized/FakeQuantPerTensorAffine.cpp` L31–L110](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/FakeQuantPerTensorAffine.cpp#L31-L110)
  - [`aten/src/ATen/native/quantized/FakeQuantPerChannelAffine.cpp` L32–L107](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/FakeQuantPerChannelAffine.cpp#L32-L107)
  - [`aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp` L2656–L2739](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L2656-L2739)（`_fake_quantize_tensor_helper`）
  - [`aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp` L2795–L2873](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L2795-L2873)（`_fake_quant_per_channel_cachemask_cpu_helper`）
  - [`aten/src/ATen/native/quantized/AffineQuantizerBase.cpp` L35–L172](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/AffineQuantizerBase.cpp#L35-L172)（`quantize_val` / `quantize_vec`）
- **本地归档片段与许可证**：全部 9 份原样片段及 BSD-3-Clause 上游 [LICENSE](evidence/upstream/pytorch/LICENSE) 均归档于 `evidence/upstream/pytorch/`，详见 [source-notes.md](evidence/source-notes.md)。

## 论文记录与阅读笔记

1. **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference**
   - **作者**：Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko
   - **发布与版本**：arXiv `1712.05877v1`（首次提交 `2017-12-15`；CVPR 2018）；官方链接：<https://arxiv.org/abs/1712.05877>
   - **访问与核验日期**：`2026-12-02`（直接读取 arXiv `e-print` 原始 LaTeX 源码）
   - **实际阅读章节与公式**：§2.1 Eq. (1)、§2.2 Eq. (2)–(6)、§2.3 Eq. (7)–(10)
   - **与代码对应关系**：`answers.py` 的 `integer_domain_matmul` 完整实现了 Eq. (7)–(9) 四项分解；PyTorch 伪量化沿用其零点包零要求，但未采用 Eq. (6) 的定点移位乘子 $M_0 2^{-n}$。
2. **A White Paper on Neural Network Quantization**
   - **作者**：Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort
   - **发布与版本**：arXiv `2106.08295v1`（首次提交 `2021-06-15`）；官方链接：<https://arxiv.org/abs/2106.08295>
   - **访问与核验日期**：`2026-12-02`（直接读取 arXiv `e-print` 原始 LaTeX 源码）
   - **实际阅读章节与公式**：§2.1 Eq. (1)–(3)、§2.2 Eq. (4)–(8) 与 `Quantization granularity`、§2.3 `Symmetric vs. asymmetric quantization` Eq. (13) 与 `Per-tensor and per-channel quantization`、§3.1 `Quantization range setting` Eq. (14)–(16)
   - **与代码对应关系**：`answers.py` 的 `evaluate_clipping_range` 与 `calibrate_clipping_range` 实现了 §3.1 的 Min-Max 与 MSE 范围设置，并核验了 Eq. (13) 权重对称消去数据相关交叉项的结论；文中同时明确区分了白皮书原文范围界 $[-\frac{1}{2}s, \frac{1}{2}s]$ 与基础概率论高率方差近似 $\Delta^2 / 12$。
- **本地阅读笔记**：[evidence/paper-notes.md](evidence/paper-notes.md)（不复制完整论文 PDF/TeX 到仓库）。

## 可复现证据

- **运行环境**：Python `3.12.16`、PyTorch `2.15.0`（`d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`）、Ruff `0.17.3`、mypy `2.4.1`、macOS arm64 CPU。
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)。
- **原始运行输出**：
  - 单元测试普通模式：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)（18 项通过，退出码 `0`）
  - 单元测试 `-O` 模式：[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)（18 项通过，退出码 `0`）
  - Ruff 格式与 lint 检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)（0 错误，退出码 `0`）
  - mypy 严格类型检查：[evidence/runs/mypy.txt](evidence/runs/mypy.txt)（0 错误，退出码 `0`）
  - CPU 算例复现输出与 JSON：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- **图源与完整性清单**：[figures/quantization-pipeline.mmd](figures/quantization-pipeline.mmd)、[evidence/SHA256SUMS](evidence/SHA256SUMS)。
