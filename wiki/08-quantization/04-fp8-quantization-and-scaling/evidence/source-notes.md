# 源码核验笔记：TransformerEngine 与 vLLM 的 FP8 缩放实现

检索与核验时间：`2026-12-02T15:23:12+08:00`（本地上游只读缓存由主任务于该时间点拉取并固定 `origin/main` SHA，本节以 `git show <SHA>:<path>` 直接核验并归档关键片段）。

## 1. 上游仓库与固定版本

| 仓库 | 官方远端 URL | 核验分支 | 完整 Commit SHA | Commit 日期（上游） | 许可证 |
| --- | --- | --- | --- | --- | --- |
| NVIDIA TransformerEngine | `https://github.com/NVIDIA/TransformerEngine.git` | `origin/main` | `3326e96e83035d66662b6e613cefa70e7087819f` | `2026-12-01 23:16:22 -0800` | Apache-2.0（已归档 [LICENSE](upstream/TransformerEngine/LICENSE)） |
| vLLM | `https://github.com/vllm-project/vllm.git` | `origin/main` | `16463f0f386fe6260fb6c0c037f28f687c8a122b` | `2026-12-02 14:22:14 +0800` | Apache-2.0（已归档 [LICENSE](upstream/vllm/LICENSE)） |

说明：两个缓存仓库均为浅克隆（grafted），未挂载 release tag；正文与本笔记严格标明以下源码路径与默认值取自上述固定 `origin/main` commit，不冒充历史稳定发布版的行为。

## 2. TransformerEngine（训练侧：Delayed / Current / Blockwise）

1. **格式定义与数值上限**（`transformer_engine/common/recipe/__init__.py:L25-L60`）：
   - `Format.E4M3` 固定 `max_fwd=448, max_bwd=448`；`Format.E5M2` 固定 `max_fwd=57344, max_bwd=57344`；`Format.HYBRID` 对应前向 E4M3（`448`）、反向 E5M2（`57344`）。
2. **默认配方按架构分派**（`transformer_engine/pytorch/quantization.py:L307-L325`）：
   - 注意原 `transformer_engine/pytorch/fp8.py` 在该 commit 上已标为 `DEPRECATED`，实际逻辑位于 `transformer_engine/pytorch/quantization.py`。
   - `get_default_fp8_recipe()` 优先在支持 MXFP8 的设备返回 `MXFP8BlockScaling()`；否则在算力 `>= (12, 0)` 返回 `Float8CurrentScaling()`；其余支持 FP8 的架构（如 Ada／Hopper）返回 `DelayedScaling()`。
3. **Delayed Scaling 延迟缩放**（`recipe/__init__.py:L200-L310`、`delayed_scaling.cu:L31-L155, L259-L311`、`quantization.py:L763-L819`）：
   - `DelayedScaling` 默认 `margin=0`、`fp8_format=Format.HYBRID`、`amax_history_len=1024`、`amax_compute_algo="max"`、`reduce_amax=True`。
   - CUDA 内核 `amax_and_scale_update_impl::kernel` 滚动更新 `amax_history`（把最新一步结果放入历史队列，把当前槽位 `updated_amax_history[0]` 清零供下一步收集），按 `MAX` 或 `MOST_RECENT` 计算代表 `amax`。
   - 缩放因子公式（`delayed_scaling.cu:L141, L300`）：
     - `scaled_max = fp8_dtype_max(fp8_dtype) * std::pow(2.f, -margin)`
     - `scale = scaled_max / amax`（若 `amax == 0` 或非有限则保持旧 `scale`；若 `scale` 上溢到 FP32 `inf` 则钳制为 `FLT_MAX`）。
   - 多卡训练时，`FP8GlobalStateManager.reduce_and_update_fp8_tensors`（`quantization.py:L763-L819`）将各层 `amax` 拼接成连续张量执行一次 `reduce_tensor_across_group_op_max`，再调用 `tex.fused_amax_and_scale_update_after_reduction` 批量更新历史与缩放因子。
4. **Current Scaling 在线全张量缩放**（`recipe/__init__.py:L313-L370`、`current_scaling.cu:L36-L81`、`recipe_common.cuh:L17-L57`）：
   - `amax_kernel` 对整张输入做向量化扫描，经 block 内规约后以 `atomicMaxFloat` 汇总到全局 `amax`，再由 `compute_scale_from_amax` 计算 `__fdiv_rn(max_fp8, amax)`。
   - 若开启 `force_pow_2_scales`（2 的幂次缩放），直接通过位掩码 `scale_bits &= 0xFF800000` 抹去 FP32 尾数位（向下取整到不超过原 `scale` 的最大 $2^k$，等价于把 `scale_inv = 1/scale` 向上取整到 2 的幂次，保证不引入额外截断溢出）。
   - 硬件代价：需先完整遍历输入一次求出全局 `amax`，再在第二次读取中执行量化 cast。
5. **Blockwise Scaling 块级缩放**（`recipe/__init__.py:L427-L530`、`fp8_block_scaling.cu:L15-L75`）：
   - `Float8BlockScaling` 默认 `fp8_format=Format.E4M3`、`x_block_scaling_dim=1`、`w_block_scaling_dim=2`、`grad_block_scaling_dim=1`（对应 DeepSeek-V3 风格的激活 1D 128 通道块、权重 2D `128×128` 块）。
   - `__post_init__` 明确禁止两端同时 2D 块量化，并**强制 `use_split_accumulator=True`**（fprop／dgrad／wgrad 全开 split accumulation 以规避 Hopper 低精度内部累加误差），且默认开启 `power_2_scale=True`（可通过 `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` 在 Hopper 上放开）。
   - `fp8_block_scaling.cu` 固定 `kTileDim = 128`，以 2D grid 并发计算每个 `128×128` 块的局部 `amax` 与量化 cast。

## 3. vLLM（推理侧：Per-Tensor / Per-Token / Blockwise）

1. **配置与线性层分发**（`vllm/model_executor/layers/quantization/fp8.py:L92-L165, L245-L365`、`quant_utils.py:L201-L249`）：
   - `Fp8Config` 解析检查点的 `activation_scheme`（`"static"` 或 `"dynamic"`）与 `weight_block_size`（如 `[128, 128]`）；当启用 `weight_block_size` 时，明确要求 `activation_scheme == "dynamic"`（`fp8.py:L128-L133`）。
   - `Fp8LinearMethod.__init__` 构造激活与权重的 `QuantKey`：
     - 块级量化（`block_quant=True`）：权重为静态 `GroupShape(*weight_block_size)`，参数名刻意沿用 DeepSeek-V3 检查点约定 `weight_scale_inv`（`fp8.py:L357-L358`，支持 `torch.float8_e8m0fnu` 或 `float32`）；激活为 `GroupShape(1, weight_block_size[0])` 的动态对称量化（`kFp8Dynamic128Sym`）。
     - 非块级量化：权重固定 `kFp8StaticTensorSym`（`weight_scale`）；激活在静态模式下用 `kFp8StaticTensorSym`，在动态模式下若支持 CUTLASS FP8（或 XPU）则优先选用逐 token 动态量化 `kFp8DynamicTokenSym`，否则退回全张量动态量化 `kFp8DynamicTensorSym`。
   - `Fp8LinearMethod` 文档字符串（`fp8.py:L251`）明确注明推理路径仅使用 `torch.float8_e4m3fn`（因 `torch._scaled_mm` 限制及推理无需反向梯度 E5M2）。
2. **三类在线量化 CUDA Kernel 的访存差异**：
   - **全张量动态量化**（`csrc/quantization/w8a8/fp8/common.cu:L176-L218`）：需先运行 `segmented_max_reduction_strided` 通过 `atomicMaxFloat` 统计全张量 `scale = block_max / max_fp8`，再启动第二个 kernel `scaled_fp8_quant_kernel_strided_dynamic` 读取输入并量化——必须经过两次 kernel 启动和两次 HBM 读取。
   - **逐 token 动态量化**（`common.cu:L220-L259`）：`dynamic_per_token_scaled_fp8_quant_kernel_strided` 每个 CTA 负责一个 token 行，块内通过 `cub::BlockReduce` 求出该行 `block_max` 并算出 `token_scale = max(block_max / max_fp8, min_scaling_factor)`，随后在同一 CTA 内直接完成量化写回（行短时数据停留在 L1／L2 缓存中，省去跨 CTA 全局同步）。
   - **逐 token 分组 `1×128` 量化**（`csrc/quantization/w8a8/fp8/per_token_group_quant.cu:L43-L175`）：`per_token_group_quant_8bit_kernel` 每 16 个线程处理一个 128 元素组，在第一次向量化读取时**顺手把输入缓存到共享内存 `smem_group`**（`L127` 注释：`// shared memory to cache each group's data to avoid double DRAM reads.`），经 warp 内 16 线程 `GroupReduceMax` 求出 `y_s = local_absmax / max_8bit`（若开启 `SCALE_UE8M0`，执行 `exp2f(ceilf(log2f(max(|y_s|, 1e-10))))` 向上取 2 的幂次），再直接从共享内存读出乘以 `inv_y = 1.0f / y_s`、显式 clamp 到 `[min_8bit, max_8bit]` 后写回 FP8。
3. **Hopper 块级 FP8 GEMM 调度**（`csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh:L25-L75`）：
   - 通过 `cutlass::detail::Sm90BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN, ScaleGranularityK, ...>` 描述 `1×128` 与 `128×128` 的块级缩放布局，输入元素为 `cutlass::float_e4m3_t`，累加与计算类型均为 `float`（FP32），并在 `CollectiveMainloop` 内按 `ScaleGranularityK` 边界完成缩放与高位宽累加。

## 4. 工程上最易混淆的约定差异：Scale 方向

| 框架／模块 | 源码中名为 `scale` 的定义 | 量化动作 | 反量化／GEMM 还原动作 |
| --- | --- | --- | --- |
| TransformerEngine (`delayed_scaling.cu:L141`、`recipe_common.cuh:L35`) | `scale = scaled_max / amax`（**乘向 FP8 的放大因子**） | $x_q = \text{cast}(x \cdot \text{scale})$ | $\hat{x} = x_q \cdot \text{scale\_inv}$，其中 $\text{scale\_inv} = 1 / \text{scale}$ |
| vLLM (`common.cu:L249`、`per_token_group_quant.cu:L69`) | `scale = amax / max_fp8`（**反量化步长／scale_inv 语义**） | $x_q = \text{cast}(x / \text{scale})$（即乘 `1 / y_s`） | $\hat{x} = x_q \cdot \text{scale}$（DeepSeek 权重检查点命名为 `weight_scale_inv`） |

在跨训练框架（TransformerEngine）与推理引擎（vLLM）转换 FP8 检查点或排查精度崩塌时，必须先确认张量保存的是 `scale` 还是 `scale_inv`；方向写反一次就会把所有值同时缩放 `scale^2` 倍导致大面积截断或归零。
