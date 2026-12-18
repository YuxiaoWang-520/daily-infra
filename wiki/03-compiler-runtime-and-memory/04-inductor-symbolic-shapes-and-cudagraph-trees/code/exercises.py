"""Starter templates and typed data models for section 03.04 exercises."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DimMode = Literal["static", "dynamic", "unbacked"]
OpKind = Literal["pointwise", "reduction", "extern", "template"]


@dataclass(frozen=True)
class DimensionSpec:
    """One tensor dimension with its concrete runtime value and symbolic policy."""

    value: int
    mode: DimMode
    name: str | None = None


@dataclass(frozen=True)
class SymbolicStepResult:
    """Result of executing one shape configuration against ShapeEnv guards."""

    compile_count: int
    recompiled: bool
    guard_summary: str
    rendered_shape: tuple[str, ...]
    error_type: str | None = None


@dataclass(frozen=True)
class UnbackedEvalResult:
    """Outcome of evaluating a control-flow predicate over an unbacked SymInt."""

    succeeded: bool
    resolved_value: bool | None
    used_where_lowering: bool
    error_type: str | None
    reason: str


@dataclass(frozen=True)
class SchedulerNodeSpec:
    """Minimal Inductor IR scheduler node descriptor for fusion and byte accounting."""

    name: str
    op_kind: OpKind
    iter_ranges: tuple[int | str, ...]
    reduce_ranges: tuple[int | str, ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    bytes_per_elem: int = 2
    stream_id: int = 0
    mempool_id: int = 0
    read_indices: tuple[str, ...] = ()
    write_indices: tuple[str, ...] = ()


@dataclass(frozen=True)
class FusionPlanResult:
    """Result of Inductor-style fusion scheduling and HBM byte accounting."""

    fused_groups: tuple[tuple[str, ...], ...]
    unfused_hbm_bytes: int
    fused_hbm_bytes: int
    saved_hbm_bytes: int
    rejection_reasons: dict[str, str]
    triton_index_expr: str


@dataclass(frozen=True)
class CUDAGraphStepEvent:
    """One invocation event fed into the CUDAGraphTrees simulator."""

    function_id: str
    shape_key: tuple[int, ...]
    eager_input_ptrs: tuple[int, ...]
    mutated_eager_indices: tuple[int, ...] = ()
    mutated_managed_indices: tuple[int, ...] = ()
    keep_previous_output_alive: bool = False
    has_cpu_op: bool = False
    has_unbacked_free_symbol: bool = False


@dataclass(frozen=True)
class CUDAGraphTreeSimResult:
    """Aggregated trace of CUDAGraphTrees state transitions and memory overhead."""

    step_actions: tuple[str, ...]
    total_nodes_recorded: int
    tree_edges: tuple[tuple[str, str], ...]
    pool_checkpoints: int
    pool_peak_bytes: int
    graph_metadata_bytes: int
    skipped_reasons: tuple[str, ...]


def simulate_symbolic_shape_sequence(
    steps: tuple[tuple[DimensionSpec, ...], ...],
    *,
    specialize_zero_one: bool = True,
) -> tuple[SymbolicStepResult, ...]:
    """Exercise 1A: Model ShapeEnv symbol minting, 0/1 spec, and guard reuse."""
    raise NotImplementedError(
        "Implement simulate_symbolic_shape_sequence in answers.py"
    )


def evaluate_unbacked_branch(
    predicate_op: Literal[">", ">=", "<", "<=", "=="],
    rhs: int,
    *,
    check_lower_bound: int | None = None,
    check_upper_bound: int | None = None,
    use_torch_where: bool = False,
) -> UnbackedEvalResult:
    """Exercise 1B: Model ShapeEnv ValueRanges evaluation on an unbacked SymInt u0."""
    raise NotImplementedError("Implement evaluate_unbacked_branch in answers.py")


def plan_inductor_fusion_and_indexing(
    nodes: tuple[SchedulerNodeSpec, ...],
    *,
    sym_bindings: dict[str, int],
    tensor_shape: tuple[int, int, int] = (4, 8, 16),
    tensor_strides: tuple[int, int, int] = (128, 16, 1),
    sample_xindex: int = 19,
) -> tuple[FusionPlanResult, int]:
    """Exercise 2A: Plan Inductor fusion, HBM traffic, and ModularIndexing offset."""
    raise NotImplementedError(
        "Implement plan_inductor_fusion_and_indexing in answers.py"
    )


def simulate_cudagraph_trees(
    events: tuple[CUDAGraphStepEvent, ...],
    *,
    rerecord_limit: int | None = None,
    skip_dynamic_graphs: bool = False,
    per_kernel_metadata_bytes: int = 65536,
    kernels_per_graph: int = 8,
    buffer_bytes_per_node: int = 4_194_304,
) -> CUDAGraphTreeSimResult:
    """Exercise 2B: Simulate CUDAGraphTreeManager warmup/record/replay and pools."""
    raise NotImplementedError("Implement simulate_cudagraph_trees in answers.py")
