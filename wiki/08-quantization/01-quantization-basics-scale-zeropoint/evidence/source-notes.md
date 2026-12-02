# PyTorch 源码核验笔记

- **官方仓库**：`https://github.com/pytorch/pytorch.git`
- **核验分支与固定 SHA**：`origin/main` = `66485cb7817fe710036e9d4be40ec567e62c3acb`（提交时间 `2026-12-02 07:14:56 +0000`；本地缓存拉取时间 `2026-12-02T15:23:12+08:00`）
- **本机运行环境**：PyTorch `2.15.0`（构建 commit `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`），Python `3.12.16`，macOS arm64 CPU
- **读取方式**：只读执行 `git -C .cache/upstream/pytorch show 66485cb7817fe710036e9d4be40ec567e62c3acb:<path>`，未改动 `.cache/upstream/pytorch` 工作树或引用

## 1. 核心入口与执行链路

1. **统计范围收集**：
   - Per-tensor：`MinMaxObserver.forward`（`torch/ao/quantization/observer.py:558-575`）调用 `torch.aminmax(x)` 维护全局 `min_val` / `max_val` buffer。
   - Per-channel：`PerChannelMinMaxObserver._forward`（`torch/ao/quantization/observer.py:766-796`）先将 `ch_axis` 置换到第 0 维，调用 `torch.flatten(y, start_dim=1)`，再按 `dim=1` 调用 `torch.aminmax(y, dim=1)` 得到每个通道独立的 `min_val` 与 `max_val`。
2. **量化参数计算（`_calculate_qparams`）**：
   - `UniformQuantizationObserverBase._calculate_qparams`（`torch/ao/quantization/observer.py:349-427`）同时服务于 per-tensor 与 per-channel。
   - **强制包含实数 0**（L374–L375）：
     ```python
     min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
     max_val_pos = torch.max(max_val, torch.zeros_like(max_val))
     ```
     保证即使张量全为正数（如 `[1.0, 2.0, 3.0, 4.0]`）或全为负数，区间仍扩展至包含 `0.0`，使实数零落入 `[quant_min, quant_max]` 网格内。
   - **对称量化分母陷阱**（L381–L397）：
     ```python
     max_val_pos = torch.max(-min_val_neg, max_val_pos)
     scale = max_val_pos / (float(quant_max - quant_min) / 2)
     scale = torch.max(scale, self.eps)
     ```
     - 当 `dtype=torch.qint8` 使用默认全二补码范围 `quant_min=-128, quant_max=127` 时，分母为 `(127 - (-128)) / 2 = 127.5`，且 `zero_point = 0`。因此对最大正值 $+M$，量化坐标为 $+127.5$，经 `nearbyint` 舍入到 `128` 后再被 clamp 回 `127`，正端反量化值变为 $\frac{127}{127.5} M \approx 0.9961 M$。
     - 当显式设置受限对称范围 `quant_min=-127, quant_max=127` 时，分母为 `127.0`，正负两端 $\pm M$ 对称映射到 $\pm 127$。
     - 当 `dtype` 为 `quint8` / `uint8` 对称模式时，`zero_point` 被置为中点 `128`（或自定义范围下的 `(quant_min + quant_max) // 2`）。
   - **非对称仿射量化**（L406–L410）：
     ```python
     scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
     scale = torch.max(scale, self.eps)
     zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int)
     zero_point = torch.clamp(zero_point, quant_min, quant_max)
     ```
     - `scale = torch.max(scale, self.eps)` 防止全零或常数张量（扩展包含 0 后仍为 `[0, 0]`）除零，其中默认 `eps = torch.finfo(torch.float32).eps`（`1.1920928955078125e-07`）。
3. **伪量化与真实整型量化内核**：
   - `FakeQuantize.forward`（`torch/ao/quantization/fake_quantize.py:228-260`）在观测更新 `scale`、`zero_point` 后，按 `is_per_channel` 分发到 `torch.fake_quantize_per_channel_affine` 或 `torch.fake_quantize_per_tensor_affine`。
   - ATen 分发层：`FakeQuantPerTensorAffine.cpp:31-110` 与 `FakeQuantPerChannelAffine.cpp:32-107` 检查 `quant_min <= quant_max`、整数 `zero_point` 处于 `[quant_min, quant_max]`，然后分发至 CPU/CUDA kernel。
   - CPU 核心计算（`aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp:2656-2716, 2795-2852`）：
     - 先计算单精度倒数 `float inv_scale = 1.0f / sc;`
     - `auto qval_f = z_point + std::nearbyint(*input_val * inv_scale);`
     - `const auto qval = static_cast<int64_t>(std::fmin(std::fmax(qval_f, quant_min), quant_max));`
     - `*output_val = (qval - z_point) * sc;`
     - 同时保存反向 STE 截断掩码 `*mask_val = ((quant_min <= qval_f) && (qval_f <= quant_max));`
   - 真实整型量化（`aten/src/ATen/native/quantized/AffineQuantizerBase.cpp:37-134`）：
     注释明确说明 `std::nearbyint` 遵循处理器默认 IEEE 754 舍入模式（**四舍六入五成双 / round-half-to-even**），以便与 x86 SIMD（如 `_mm512_cvtps_epi32`）和 ARM 硬件指令一致，且快于 `std::round`（half-away-from-zero）。

## 2. `origin/main` 与本机已安装 PyTorch `2.15.0` 差异核对

通过 Python `difflib.unified_diff` 对比四个核心方法（`_calculate_qparams`、`MinMaxObserver.forward`、`PerChannelMinMaxObserver._forward`、`FakeQuantize.forward`）：

- 全部 per-tensor / per-channel 整型仿射与对称路径的代码**逐行一致**；
- 唯一 1 行差异位于 `per_channel_affine_float_qparams` 分支（用于浮点 zero-point 嵌入表量化）：`2.15.0` 为 `torch.where(scale > self.eps, scale, torch.ones_like(scale))`，`main` 为 `torch.where(scale > self.eps, scale, 1)`。该分支不影响本文讨论的整型零点仿射与对称量化路径。

## 3. 归档片段清单

所有源码片段均原样保存于 `evidence/upstream/pytorch/`，并附上游 BSD-3-Clause `LICENSE`：

- `evidence/upstream/pytorch/LICENSE`
- `evidence/upstream/pytorch/main-observer.py-L348-L428.txt`
- `evidence/upstream/pytorch/main-observer.py-L558-L585.txt`
- `evidence/upstream/pytorch/main-observer.py-L763-L797.txt`
- `evidence/upstream/pytorch/main-fake_quantize.py-L228-L261.txt`
- `evidence/upstream/pytorch/main-FakeQuantPerTensorAffine.cpp-L31-L110.txt`
- `evidence/upstream/pytorch/main-FakeQuantPerChannelAffine.cpp-L32-L107.txt`
- `evidence/upstream/pytorch/main-QuantizedOpKernels.cpp-L2656-L2739.txt`
- `evidence/upstream/pytorch/main-QuantizedOpKernels.cpp-L2795-L2873.txt`
- `evidence/upstream/pytorch/main-AffineQuantizerBase.cpp-L35-L172.txt`
