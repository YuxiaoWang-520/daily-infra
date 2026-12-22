# 参考资料与证据

主题：TorchInductor `max_autotune` GEMM Epilogue 模板、Mix-Order Reduction 与多架构自动调优边界（第 `11.05` 节）。检索与核验时间：`2026-12-22T11:05:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | `tuned_mm` 在 `max_autotune` 下于 `autotune_select_algorithm` 中竞争 `ATEN`（`ExternKernel`）、`DecomposeKSubgraphTemplate`（当 `K >= decompose_k_threshold * M` 且 `K >= decompose_k_threshold * N`，默认 `threshold=30`）、`TRITON`（`mm_template`、`persistent_tma_mm_template`、`blackwell_ws_persistent_tma_mm_template`、`persistent_tdm_mm_template`）、`CUTLASS3xGemmTemplate` 与 `CKGemmTemplate` | `pytorch@1d160556`：`torch/_inductor/kernel/mm.py#L632-L765`、`torch/_inductor/utils.py#L3573-L3595` | [evidence/upstream/pytorch/kernel_mm.py-tuned-mm.txt](evidence/upstream/pytorch/kernel_mm.py-tuned-mm.txt)、[evidence/upstream/pytorch/kernel_mm_common.py-and-utils-gating.txt](evidence/upstream/pytorch/kernel_mm_common.py-and-utils-gating.txt) | 核验自 `origin/main`（`2.17.0a0`）；`decompose_k` 在 ROCm 默认关闭（`num_decompose_k_splits=0`）且不支持 AOTI/`cpp_wrapper` |
| S2 | Triton 模板生成 `TritonTemplateBuffer`，通过 `SIMDScheduling.can_fuse` 绕开 `ExternKernel` 屏障，把后续 Pointwise 与符合 `GemmReductionGeometry`（按分组 M/N 局部归约）的 Epilogue 直接内联到 Jinja 模板的 `store_output` 钩子中；Blackwell 模板额外支持 `EPILOGUE_SUBTILE`、`warp_specialize`、`flatten` 与 `two_ctas` | `pytorch@1d160556`：`torch/_inductor/codegen/simd.py#L3425-L3430`、`torch/_inductor/kernel/templates/triton_mm.py.jinja#L71-L72`、`triton_blackwell_ws_persistent_tma_mm.py.jinja#L33-L101`、`torch/_inductor/kernel/gemm_epilogue.py#L39-L160`；`triton@9e605764`：`python/triton/language/core.py#L3673-L3730` | [evidence/upstream/pytorch/kernel_templates-epilogue-and-ws.txt](evidence/upstream/pytorch/kernel_templates-epilogue-and-ws.txt)、[evidence/upstream/pytorch/kernel_gemm_epilogue.py-reduction.txt](evidence/upstream/pytorch/kernel_gemm_epilogue.py-reduction.txt)、[evidence/upstream/triton/core.py-tl-range.txt](evidence/upstream/triton/core.py-tl-range.txt) | Triton `tl.range(..., warp_specialize=True)` 仅支持 Blackwell GPU 且仅限简单 matmul 循环 |
| S3 | CUTLASS 3.x 模板支持 CUDA SM `80, 86, 89, 90, 100, 101, 103`（`FP16`/`BF16`/`INT32` 输出，不支持 `FP32` 输出且禁用于 ROCm），但 `CutlassEVTCodegen` 仅支持 **SM90+ 且启用 TMA 的 GEMM**，且明确拒绝带有 `Reduction`（`node_to_fuse.is_reduction()`）或 aliasing/mutation 的 Epilogue | `pytorch@1d160556`：`torch/_inductor/utils.py#L3465-L3500`、`torch/_inductor/codegen/cutlass/utils.py#L184-L202`、`torch/_inductor/codegen/cutlass/scheduling.py#L266-L365`、`torch/_inductor/codegen/cutlass/lib_extensions/evt_extensions.py#L115-L145` | [evidence/upstream/pytorch/cutlass_evt-and-scheduling.txt](evidence/upstream/pytorch/cutlass_evt-and-scheduling.txt) | 需本地或内部环境提供 CUTLASS Python 包（`config.cutlass.cutlass_dir`）且默认 `CUTLASS_EPILOGUE_FUSION=0` |
| S4 | `AlgorithmSelectorCache.benchmark_choices` 在存在 `CUTLASSTemplateCaller` 时强制按 `ATEN → Triton/其他 → CUTLASS` 排序测速（防止 CUTLASS 潜在污染 CUDA 上下文导致无合法回退基准）；候选池全空时抛出 `NoValidChoicesError` | `pytorch@1d160556`：`torch/_inductor/select_algorithm.py#L6182-L6225`；本机实测 `PyTorch 2.15.0 CPU` 探针 | [evidence/upstream/pytorch/select_algorithm.py-autotune.txt](evidence/upstream/pytorch/select_algorithm.py-autotune.txt)、[evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt) | CUDA 上下文隔离逻辑在 GPU 运行期生效；CPU 上通过限制 `max_autotune_gemm_backends="CPP"` 实测复现 `NoValidChoicesError` |
| S5 | `MixOrderReduction` 融合共享输入上的正交行归约与列归约，默认准入门槛为 `nrow * ncol >= 5 * 2**20`、`nrow >= 4096`、`ncol <= 16384`（且排除 `cpp_wrapper`）；拆分块大小 `RSPLIT_SIZE` 按 `clamp(last_power_of_2(nrow // (num_sm * 8)), 16, 128)` 计算，并分配 FP32 workspace 写出部分和再由第二阶段求和；`row_groups > 1` 模式仅在 NVIDIA GPU（B200 调优）启用 | `pytorch@1d160556`：`torch/_inductor/scheduler.py#L526-L855`、`torch/_inductor/codegen/simd.py#L3949-L4065` | [evidence/upstream/pytorch/scheduler.py-mix-order.txt](evidence/upstream/pytorch/scheduler.py-mix-order.txt)、[evidence/upstream/pytorch/simd.py-mix-order-and-template.txt](evidence/upstream/pytorch/simd.py-mix-order-and-template.txt) | 与本机 `PyTorch 2.15.0` 相比，`origin/main` 新增了 `_within_size_thresholds` 精细阈值与 `row_groups`（`G > 1`）支持 |
| S6 | 多架构模板启发式在 `DEFAULT`（`21` 个标准 / `8` 个 persistent / Blackwell 配置）与 `EXHAUSTIVE`（`1,875` 组合）间切换；TMA 剔除 `num_warps == 2`，ROCm 校验 `kpack * kdim` 与 `num_warps <= block_m * block_n // 256`，寄存器下界剪枝淘汰 `ceil(BM*BN/(num_warps*warp_size)) > 255`，SMEM 估算计入 TMA layout 转换垫冲（`addmm` 按 FP32 `4 B`、`mm` 按输出 dtype） | `pytorch@1d160556`：`torch/_inductor/heuristics/template/triton.py#L756-L910,L1430-L1596,L2047-L2125,L2400-L2460,L3640-L3770` | [evidence/upstream/pytorch/heuristics_triton.py-multiarch.txt](evidence/upstream/pytorch/heuristics_triton.py-multiarch.txt) | `max_autotune_prune_choices_based_on_shared_mem` 默认关闭（防理论上限过剪枝），`EXHAUSTIVE` 默认开启寄存器溢出剪枝 |
| S7 | CPU 建模实验复现 `4096^3` 节省 `67,108,864 B`、`8192×4096` Mix-Order 节省 `100,663,296 B`（`split_size=16`）、`1024×4096` 拒入，以及 H100 `1,875 -> 988` 剪枝与 `addmm` vs `mm` SMEM 差异；`PyTorch 2.15.0 CPU` 实机探针验证 `ExternKernelSchedulerNode` 阻断与 `NoValidChoicesError` | 本节练习代码与实测记录 | [code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt) | Roofline 模型延迟为 CPU 理论估算；真实 GPU 端到端收益须以目标卡型 `max-autotune` 实测为准 |

---

## 源码记录

### 1. PyTorch（`pytorch/pytorch`）

- **官方仓库与远端 URL**：<https://github.com/pytorch/pytorch.git>
- **获取时间及 UTC offset**：`2026-12-22T11:05:00+08:00`
- **本次更新命令与结果记录**：在 `.cache/upstream/pytorch` 执行 `git fetch --depth 1 origin main`，以 `git show` 只读摘录核心文件，未改动缓存工作区。
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`1d160556f9829d4c2ea9d5163015ebaf26bc622b`（CommitDate `2026-12-22T02:00:41Z`，`version.txt` = `2.17.0a0`）
- **稳定版本／tag 与默认分支的关系**：远端含历史稳定 tag `v2.15.0`（本机 CPU 运行环境亦为 `PyTorch 2.15.0`）。正文已区分 `main@1d160556`（含 `MixOrderReduction._within_size_thresholds`、`row_groups`、Blackwell WS 模板）与本机 `PyTorch 2.15.0 CPU` 实机探针差异。
- **固定 commit 的源码永久链接**：
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/mm.py#L632-L765>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/utils.py#L2513-L2545>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/utils.py#L3243-L3282>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/utils.py#L3465-L3500>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/utils.py#L3573-L3595>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/templates/triton_mm.py.jinja#L1-L72>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/templates/triton_blackwell_ws_persistent_tma_mm.py.jinja#L1-L101>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/gemm_epilogue.py#L17-L165>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/scheduling.py#L231-L365>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/lib_extensions/evt_extensions.py#L115-L145>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/cutlass/utils.py#L184-L202>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/scheduler.py#L526-L855>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/simd.py#L3251-L3430>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/codegen/simd.py#L3949-L4065>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/heuristics/template/triton.py#L756-L910>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/heuristics/template/triton.py#L1430-L1596>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/heuristics/template/triton.py#L2400-L2460>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/heuristics/template/triton.py#L3640-L3770>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/select_algorithm.py#L6182-L6225>
  - <https://github.com/pytorch/pytorch/blob/1d160556f9829d4c2ea9d5163015ebaf26bc622b/torch/_inductor/kernel/decompose_k.py#L25-L120>
- **许可证**：BSD-3-Clause（本地副本：[evidence/upstream/pytorch/LICENSE.txt](evidence/upstream/pytorch/LICENSE.txt)）。

### 2. Triton（`triton-lang/triton`）

- **官方仓库与远端 URL**：<https://github.com/triton-lang/triton.git>
- **获取时间及 UTC offset**：`2026-12-22T11:05:00+08:00`
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`9e605764874a32c2a8ebc52ed4cc69808d5c9947`（CommitDate `2026-12-21T08:13:48-08:00`，`__version__ = '3.10.0'`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/triton-lang/triton/blob/9e605764874a32c2a8ebc52ed4cc69808d5c9947/python/triton/language/core.py#L3673-L3730>
- **许可证**：MIT（本地副本：[evidence/upstream/triton/LICENSE.txt](evidence/upstream/triton/LICENSE.txt)）。

---

## 论文记录说明

本篇聚焦 TorchInductor 编译器模板调度、CUTLASS 3.x EVT Epilogue 融合、Mix-Order Reduction 与多架构启发式调优工程实现，属于编译器系统与算子调度工程主题，而非单一新提出的数学算法；核心结论均由 `pytorch@1d160556` 与 `triton@9e605764` 官方固定 commit 源码、NVIDIA Blackwell/Hopper Triton 语言规范文档及本机 `PyTorch 2.15.0` 实测支撑（编译器整体背景参考 Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS '24）。

---

## 可复现证据

- **元数据**：[evidence/upstream/pytorch/SOURCE_METADATA.json](evidence/upstream/pytorch/SOURCE_METADATA.json)、[evidence/upstream/triton/SOURCE_METADATA.json](evidence/upstream/triton/SOURCE_METADATA.json)
- **图源**：[figures/inductor-max-autotune-gemm-dispatch.mmd](figures/inductor-max-autotune-gemm-dispatch.mmd)、[figures/mix-order-reduction-and-arch-pruning.mmd](figures/mix-order-reduction-and-arch-pruning.mmd)
- **实机 CPU 探针与实验输出**：[evidence/runs/cpu_fusion_probe.txt](evidence/runs/cpu_fusion_probe.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **测试与静态检查**：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
