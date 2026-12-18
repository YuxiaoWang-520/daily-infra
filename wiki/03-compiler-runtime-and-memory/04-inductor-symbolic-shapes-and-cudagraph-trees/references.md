# 参考资料与证据

主题：`torch.compile`（Inductor 后端）的 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 符号索引下降，以及 CUDAGraphTrees 动态形状与显存生命周期边界。检索时间：`2026-12-18T11:05:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | `ShapeEnv` 默认启用 `specialize_zero_one=True`：对 `val in (0, 1)` 立即静态特化为 `0` 或 `1`，对 `val >= 2` 的正整数符号施加 `sympy_expr > 1`（即 `[2, inf)`）约束，这是 `dynamic=True` 在 `batch=2 -> 1` 仍触发重编译的原因 | `pytorch@afffe6ec`：`torch/fx/experimental/symbolic_shapes.py#L4105-L4107`、`#L5944-L6039` | [evidence/upstream/pytorch/symbolic_shapes.py-zero-one-spec.txt](evidence/upstream/pytorch/symbolic_shapes.py-zero-one-spec.txt) | 可通过 `mark_unbacked` 或 `backed_size_oblivious` 关闭 0/1 特化 |
| S2 | 数据相关操作（如 `nonzero()`、`.item()`）或 `mark_unbacked` 生成 `hint=None` 的 unbacked `SymInt`（`u0`）；当分支控制流触发 `evaluate_expr` 且 `ValueRanges` 无法静态判定真假时抛出 `GuardOnDataDependentSymNode` | `pytorch@afffe6ec`：`torch/fx/experimental/symbolic_shapes.py#L195-L215`、`#L5689-L5714`、`#L8743-L8775`、`#L9381-L9393` | [evidence/upstream/pytorch/symbolic_shapes.py-unbacked-symint.txt](evidence/upstream/pytorch/symbolic_shapes.py-unbacked-symint.txt)、[symbolic_shapes.py-evaluate-expr.txt](evidence/upstream/pytorch/symbolic_shapes.py-evaluate-expr.txt)、[symbolic_shapes.py-constrain-range.txt](evidence/upstream/pytorch/symbolic_shapes.py-constrain-range.txt) | 通过 `torch._check` 收缩 `ValueRanges` 或用 `torch.where` 消除控制流分支可避开异常 |
| S3 | Inductor `Scheduler.can_fuse` 逐层检查 stream／mempool 放置、`ExternKernelSchedulerNode` 屏障、reduction 契约、`MemoryDep` 索引匹配（`can_fuse_vertical`）与环路／峰值显存门限，并用 `score_fusion_memory` 按节省读写字节优先级合并节点 | `pytorch@afffe6ec`：`torch/_inductor/scheduler.py#L11631-L11785`、`#L12186-L12270`、`#L12618-L12720`；`torch/_inductor/codegen/simd.py#L3251-L3405` | [evidence/upstream/pytorch/scheduler.py-can-fuse.txt](evidence/upstream/pytorch/scheduler.py-can-fuse.txt)、[scheduler.py-can-fuse-vertical.txt](evidence/upstream/pytorch/scheduler.py-can-fuse-vertical.txt)、[scheduler.py-score-fusion-memory.txt](evidence/upstream/pytorch/scheduler.py-score-fusion-memory.txt)、[simd.py-simd-can-fuse.txt](evidence/upstream/pytorch/simd.py-simd-can-fuse.txt) | `ExternKernel`（如 cuBLAS `mm`）除非走 `max_autotune` epilogue template，否则不能与前后循环融合 |
| S4 | `TritonKernel.indexing` 对符号与高维平铺循环先做 `FloorDiv`／`ModularIndexing` 块模式匹配或标量线性索引计算，并依据 `range_tree` 生成越界掩码（`xmask`／`rmask`）与块指针／TMA 准入判定 | `pytorch@afffe6ec`：`torch/_inductor/codegen/triton.py#L4554-L4688` | [evidence/upstream/pytorch/triton.py-indexing.txt](evidence/upstream/pytorch/triton.py-indexing.txt) | TMA 与 `block_ptr` 额外要求 `tl.int32` 索引、仿射步长与非间接访存 |
| S5 | `CUDAGraphTrees` 外层通过 `cudagraphify_impl` 的 `fn_cache[int_key]` 按动态整数维度分别录制图树并受 `cudagraph_dynamic_shape_rerecord_limit` 与 `cudagraph_skip_dynamic_graphs` 控制；内部由 `CUDAGraphTreeManager._run` 共享私有显存池、在分叉时 checkpoint 内存池状态，并用 `check_invariants` 校验受管指针、静态地址与 `expected_dead_indices_before_graph` 存活契约 | `pytorch@afffe6ec`：`torch/_inductor/cudagraph_trees.py#L430-L524`、`#L2112-L2184`、`#L2717-L2862`；`torch/_inductor/compile_fx.py#L2060-L2135` | [evidence/upstream/pytorch/cudagraph_trees.py-cudagraphify-impl.txt](evidence/upstream/pytorch/cudagraph_trees.py-cudagraphify-impl.txt)、[cudagraph_trees.py-check-invariants.txt](evidence/upstream/pytorch/cudagraph_trees.py-check-invariants.txt)、[cudagraph_trees.py-tree-manager-run.txt](evidence/upstream/pytorch/cudagraph_trees.py-tree-manager-run.txt)、[compile_fx.py-cudagraph-skip.txt](evidence/upstream/pytorch/compile_fx.py-cudagraph-skip.txt) | CPU op、自由 unbacked 符号、修改 eager 输入及 `incompatible_ops` 会回退普通 Inductor 执行；CUDA 12.4 / 驱动 550 前每 kernel 约占 64 KiB 元数据显存 |

## 源码记录

- **官方仓库与远端 URL**：<https://github.com/pytorch/pytorch.git>
- **获取时间及 UTC offset**：`2026-12-18T11:02:10+08:00`
- **本次更新命令与结果记录**：在已有 `.cache/upstream/pytorch` 上执行 `git fetch --depth 1 origin main && git reset --hard FETCH_HEAD` 并补充 `sparse-checkout add`（保留原有路径）。
- **核验的默认分支**：`main`
- **完整 commit SHA**：`afffe6ec18d6da5b23a0b90e208c0f4977b3acd7`（提交时间 `2026-12-18T03:01:13+00:00`）
- **稳定版本／tag 与默认分支的关系**：远端最新稳定发布 tag 为 `v2.16.0`（`27e20e8715c941909a0fabc8d9efb408936a04b1`）；本机 CPU 运行环境为 `PyTorch 2.15.0`。正文引用的函数行号与源码摘录均固定于 `main@afffe6ec`，实机验证均标注为 `PyTorch 2.15.0 CPU`。
- **固定 commit 的源码永久链接**：
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L190-L215>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L5689-L5715>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L5975-L6045>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L8743-L8776>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L9381-L9394>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L11631-L11785>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L12186-L12270>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L12618-L12720>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/codegen/simd.py#L3251-L3405>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/codegen/triton.py#L4554-L4688>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/compile_fx.py#L2060-L2135>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L430-L524>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L2112-L2184>
  - <https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L2717-L2862>
- **许可证**：BSD-3-Clause（本地副本：[evidence/upstream/pytorch/LICENSE](evidence/upstream/pytorch/LICENSE)）。

## 论文记录说明

本篇主题聚焦 PyTorch 2 编译器栈（`ShapeEnv`、TorchInductor 调度与代码生成、CUDAGraphTrees 运行时管理）的工程语义与机制边界，以 PyTorch 官方仓库固定 commit 源码和官方编译器设计文档作为一手依据（背景架构与设计原则亦可对照 PyTorch 2 论文：Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS '24）。因此不额外单列独立算法论文对照表。

## 官方文档与其他资料

- `pytorch@afffe6ec`：`docs/source/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.md`（检索于 `2026-12-18`）：`SymInt`／`SymNode`／`ShapeEnv` 类层级、ValueRanges 与 guards 架构。
- `pytorch@afffe6ec`：`docs/source/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.md`、`dynamic_shapes_zero_one_specialization.md`、`dynamic_shapes_troubleshooting_guardon_errors.md`（检索于 `2026-12-18`）：0/1 特化、`mark_unbacked` 与 `GuardOnDataDependentSymNode` 排障。
- `pytorch@afffe6ec`：`docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md`（检索于 `2026-12-18`）：CUDAGraphTrees 私有池、输入原地修改三分类、动态 shape 重录、每 kernel 64 KiB 元数据代价与不兼容算子清单。

## 可复现证据

- 元数据：[evidence/upstream/SOURCE_METADATA.json](evidence/upstream/SOURCE_METADATA.json)
- 单元测试（普通与 `-O`）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
- CLI 数值与实机探针输出：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 真实 Inductor 融合日志：[evidence/runs/inductor_fusion_log.txt](evidence/runs/inductor_fusion_log.txt)
- 静态检查与严格类型检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
