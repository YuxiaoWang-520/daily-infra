"""Reference solutions and real PyTorch 2.15.0 CPU probes for section 03.04."""

from __future__ import annotations

import dataclasses
from typing import Literal, TypedDict

import torch

from exercises import (
    CUDAGraphStepEvent,
    CUDAGraphTreeSimResult,
    DimensionSpec,
    FusionPlanResult,
    SchedulerNodeSpec,
    SymbolicStepResult,
    UnbackedEvalResult,
)

_ALLOWED_DIM_MODES = frozenset({"static", "dynamic", "unbacked"})
_ALLOWED_OP_KINDS = frozenset({"pointwise", "reduction", "extern", "template"})
_ALLOWED_PREDICATES = frozenset({">", ">=", "<", "<=", "=="})


class PyTorchProbePayload(TypedDict):
    """Structured results from live PyTorch 2.15.0 CPU compiler probes."""

    torch_version: str
    dynamic_true_calls: list[tuple[int, list[str]]]
    mark_unbacked_calls: list[tuple[int, list[str]]]
    nonzero_branch_error: str
    nonzero_checked_output: float
    inductor_fused_shape: list[int]


@dataclasses.dataclass(frozen=True)
class _CompiledGuardEntry:
    """One cached compiled graph entry with per-dimension symbolic guards."""

    dim_kinds: tuple[Literal["static", "backed_gt1", "backed_ge0", "unbacked"], ...]
    static_values: tuple[int | None, ...]
    rendered_shape: tuple[str, ...]
    guard_summary: str


@dataclasses.dataclass
class _TreePoolState:
    """Mutable simulator state across dynamic shape keys for CUDAGraphTrees."""

    warmed_up: set[str]
    shape_caches: dict[tuple[int, ...], dict[tuple[str | None, str], list[str]]]
    recorded_nodes: dict[str, tuple[int, ...]]
    seen_shapes: list[tuple[int, ...]]
    tree_edges: list[tuple[str, str]]
    current_node_by_shape: dict[tuple[int, ...], str | None]
    live_bytes_by_shape: dict[tuple[int, ...], int]
    pool_checkpoints: int = 0
    peak_pool_bytes: int = 0
    node_seq: int = 0


def _validate_non_negative_int(value: object, name: str) -> int:
    """Validate an integer >= 0 while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    """Validate an integer >= 1 while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_step_dims(dims: tuple[DimensionSpec, ...], step_idx: int) -> None:
    """Validate one shape tuple in simulate_symbolic_shape_sequence."""
    if not dims:
        raise ValueError(f"step {step_idx} must contain at least one dimension")
    for dim_idx, spec in enumerate(dims):
        _validate_non_negative_int(spec.value, f"step[{step_idx}][{dim_idx}].value")
        if spec.mode not in _ALLOWED_DIM_MODES:
            raise ValueError(f"unsupported dim mode {spec.mode!r}")


def _matches_guard_entry(
    entry: _CompiledGuardEntry,
    dims: tuple[DimensionSpec, ...],
) -> bool:
    """Check whether concrete runtime dimensions satisfy a cached ShapeEnv guard."""
    if len(entry.dim_kinds) != len(dims):
        return False
    for kind, static_val, spec in zip(
        entry.dim_kinds, entry.static_values, dims, strict=True
    ):
        if kind == "unbacked":
            if spec.mode != "unbacked":
                return False
            continue
        if spec.mode == "unbacked":
            return False
        if kind == "static" and spec.value != static_val:
            return False
        if kind == "backed_gt1" and spec.value <= 1:
            return False
        if kind == "backed_ge0" and spec.value < 0:
            return False
    return True


def _mint_guard_entry(
    dims: tuple[DimensionSpec, ...],
    *,
    specialize_zero_one: bool,
    backed_counter: int,
    unbacked_counter: int,
) -> tuple[_CompiledGuardEntry, int, int]:
    """Mint a new ShapeEnv guard entry from concrete hint values and dim policies."""
    kinds: list[Literal["static", "backed_gt1", "backed_ge0", "unbacked"]] = []
    static_vals: list[int | None] = []
    rendered: list[str] = []
    guards: list[str] = []

    for idx, spec in enumerate(dims):
        if spec.mode == "static":
            kinds.append("static")
            static_vals.append(spec.value)
            rendered.append(str(spec.value))
            guards.append(f"d{idx} == {spec.value}")
        elif spec.mode == "dynamic" and specialize_zero_one and spec.value in (0, 1):
            kinds.append("static")
            static_vals.append(spec.value)
            rendered.append(str(spec.value))
            guards.append(f"d{idx} == {spec.value} (0/1 specialized)")
        elif spec.mode == "dynamic":
            sym_name = spec.name or f"s{backed_counter}"
            backed_counter += 1
            if specialize_zero_one:
                kinds.append("backed_gt1")
                guards.append(f"{sym_name} >= 2")
            else:
                kinds.append("backed_ge0")
                guards.append(f"{sym_name} >= 0")
            static_vals.append(None)
            rendered.append(sym_name)
        else:
            sym_name = spec.name or f"u{unbacked_counter}"
            unbacked_counter += 1
            kinds.append("unbacked")
            static_vals.append(None)
            rendered.append(sym_name)
            guards.append(f"{sym_name} in [0, inf) (oblivious)")

    entry = _CompiledGuardEntry(
        dim_kinds=tuple(kinds),
        static_values=tuple(static_vals),
        rendered_shape=tuple(rendered),
        guard_summary="; ".join(guards),
    )
    return entry, backed_counter, unbacked_counter


def simulate_symbolic_shape_sequence(
    steps: tuple[tuple[DimensionSpec, ...], ...],
    *,
    specialize_zero_one: bool = True,
) -> tuple[SymbolicStepResult, ...]:
    """Model ShapeEnv symbol minting, 0/1 specialization, and guard cache reuse."""
    if not steps:
        raise ValueError("steps must not be empty")
    if not isinstance(specialize_zero_one, bool):
        raise ValueError("specialize_zero_one must be a bool")

    cache: list[_CompiledGuardEntry] = []
    results: list[SymbolicStepResult] = []
    backed_counter = 0
    unbacked_counter = 0

    for step_idx, dims in enumerate(steps):
        _validate_step_dims(dims, step_idx)
        matched = next((e for e in cache if _matches_guard_entry(e, dims)), None)
        if matched is not None:
            results.append(
                SymbolicStepResult(
                    compile_count=len(cache),
                    recompiled=False,
                    guard_summary=matched.guard_summary,
                    rendered_shape=matched.rendered_shape,
                )
            )
            continue

        entry, backed_counter, unbacked_counter = _mint_guard_entry(
            dims,
            specialize_zero_one=specialize_zero_one,
            backed_counter=backed_counter,
            unbacked_counter=unbacked_counter,
        )
        cache.append(entry)
        results.append(
            SymbolicStepResult(
                compile_count=len(cache),
                recompiled=True,
                guard_summary=entry.guard_summary,
                rendered_shape=entry.rendered_shape,
            )
        )

    return tuple(results)


def evaluate_unbacked_branch(
    predicate_op: Literal[">", ">=", "<", "<=", "=="],
    rhs: int,
    *,
    check_lower_bound: int | None = None,
    check_upper_bound: int | None = None,
    use_torch_where: bool = False,
) -> UnbackedEvalResult:
    """Model ShapeEnv ValueRanges evaluation on a size-like unbacked SymInt u0."""
    if predicate_op not in _ALLOWED_PREDICATES:
        raise ValueError(f"unsupported predicate_op {predicate_op!r}")
    if isinstance(rhs, bool) or not isinstance(rhs, int):
        raise ValueError(f"rhs must be an int, got {rhs!r}")
    if not isinstance(use_torch_where, bool):
        raise ValueError("use_torch_where must be a bool")

    lo, hi = _resolve_check_bounds(check_lower_bound, check_upper_bound)
    if use_torch_where:
        return UnbackedEvalResult(
            succeeded=True,
            resolved_value=None,
            used_where_lowering=True,
            error_type=None,
            reason="lowered branch via torch.where without evaluate_expr guard",
        )

    hi_label = hi if hi is not None else "inf"
    resolved = _eval_interval_predicate(predicate_op, rhs, lo, hi)
    if resolved is not None:
        return UnbackedEvalResult(
            succeeded=True,
            resolved_value=resolved,
            used_where_lowering=False,
            error_type=None,
            reason=f"statically decided {resolved} on ValueRanges[{lo}, {hi_label}]",
        )

    return UnbackedEvalResult(
        succeeded=False,
        resolved_value=None,
        used_where_lowering=False,
        error_type="GuardOnDataDependentSymNode",
        reason=(
            f"u0 {predicate_op} {rhs} is undecidable on ValueRanges[{lo}, {hi_label}]"
        ),
    )


def _resolve_check_bounds(
    check_lower_bound: int | None,
    check_upper_bound: int | None,
) -> tuple[int, int | None]:
    """Validate and intersect optional torch._check bounds against [0, inf)."""
    lo = 0
    hi: int | None = None
    if check_lower_bound is not None:
        lo = max(lo, _validate_non_negative_int(check_lower_bound, "check_lower_bound"))
    if check_upper_bound is not None:
        up = _validate_non_negative_int(check_upper_bound, "check_upper_bound")
        if up < lo:
            raise ValueError(
                f"contradictory torch._check bounds: [{lo}, {up}] is empty"
            )
        hi = up
    return lo, hi


def _eval_interval_predicate(
    predicate_op: Literal[">", ">=", "<", "<=", "=="],
    rhs: int,
    lo: int,
    hi: int | None,
) -> bool | None:
    """Decide whether a predicate is uniformly True or False across [lo, hi]."""
    if predicate_op == ">":
        if lo > rhs:
            return True
        if hi is not None and hi <= rhs:
            return False
        return None
    if predicate_op == ">=":
        if lo >= rhs:
            return True
        if hi is not None and hi < rhs:
            return False
        return None
    if predicate_op == "<":
        if hi is not None and hi < rhs:
            return True
        if lo >= rhs:
            return False
        return None
    if predicate_op == "<=":
        if hi is not None and hi <= rhs:
            return True
        if lo > rhs:
            return False
        return None
    if hi is not None and lo == hi == rhs:
        return True
    if lo > rhs or (hi is not None and hi < rhs):
        return False
    return None


def _resolve_range_numel(
    ranges: tuple[int | str, ...],
    sym_bindings: dict[str, int],
) -> int:
    """Evaluate symbolic or concrete iteration/reduction ranges to element counts."""
    prod = 1
    for dim in ranges:
        if isinstance(dim, str):
            if dim not in sym_bindings:
                raise ValueError(f"missing symbolic binding for {dim!r}")
            val = _validate_positive_int(sym_bindings[dim], f"sym_bindings[{dim!r}]")
        else:
            val = _validate_positive_int(dim, "range dim")
        prod *= val
    return prod


def _validate_scheduler_nodes(nodes: tuple[SchedulerNodeSpec, ...]) -> None:
    """Validate scheduler DAG node uniqueness, kinds, and dependency acyclicity."""
    if not nodes:
        raise ValueError("nodes must not be empty")
    seen_names: set[str] = set()
    written_buffers: set[str] = set()
    for node in nodes:
        if not node.name or node.name in seen_names:
            raise ValueError(f"duplicate or empty node name: {node.name!r}")
        seen_names.add(node.name)
        if node.op_kind not in _ALLOWED_OP_KINDS:
            raise ValueError(f"unsupported op_kind: {node.op_kind!r}")
        _validate_positive_int(node.bytes_per_elem, f"{node.name}.bytes_per_elem")
        if node.read_indices and len(node.read_indices) != len(node.reads):
            raise ValueError(f"{node.name}: read_indices length must match reads")
        if node.write_indices and len(node.write_indices) != len(node.writes):
            raise ValueError(f"{node.name}: write_indices length must match writes")
        for read_buf in node.reads:
            if read_buf in node.writes:
                raise ValueError(f"self-cyclic read/write on buffer {read_buf!r}")
        for write_buf in node.writes:
            if write_buf in written_buffers:
                raise ValueError(f"buffer {write_buf!r} written more than once")
            written_buffers.add(write_buf)


def _node_numel_pair(
    node: SchedulerNodeSpec,
    sym_bindings: dict[str, int],
) -> tuple[int, int]:
    """Compute (iter_numel, reduce_numel) for a scheduler node."""
    iter_numel = _resolve_range_numel(node.iter_ranges, sym_bindings)
    reduce_numel = (
        _resolve_range_numel(node.reduce_ranges, sym_bindings)
        if node.reduce_ranges
        else 1
    )
    return iter_numel, reduce_numel


def _can_fuse_pair(
    node1: SchedulerNodeSpec,
    node2: SchedulerNodeSpec,
    sym_bindings: dict[str, int],
    *,
    group_writes_to_index: dict[str, str],
) -> tuple[bool, str]:
    """Check Inductor placement, extern, template, reduction, and MemoryDep gates."""
    if node1.stream_id != node2.stream_id:
        return False, "different CUDA stream"
    if node1.mempool_id != node2.mempool_id:
        return False, "different mempool"
    if node1.op_kind == "extern" or node2.op_kind == "extern":
        return False, "extern kernel barrier (e.g. cuBLAS mm/addmm)"
    if node2.op_kind == "template":
        return False, "template consumer fusion requires prologue config"
    if node1.op_kind == "template" and node2.op_kind != "pointwise":
        return False, "template only fuses pointwise epilogue"

    n1_iter, n1_red = _node_numel_pair(node1, sym_bindings)
    n2_iter, n2_red = _node_numel_pair(node2, sym_bindings)

    if node1.op_kind == "reduction" and node2.op_kind == "reduction":
        if n1_iter != n2_iter or n1_red != n2_red:
            return False, "numel/rnumel mismatch between reductions"
    elif node1.op_kind == "reduction" and node2.op_kind == "pointwise":
        if n1_iter != n2_iter or n2_red != 1:
            return False, "pointwise epilogue numel differs from reduction output"
    elif node1.op_kind == "pointwise" and node2.op_kind == "reduction":
        if n1_iter * n1_red != n2_iter * n2_red:
            return False, "producer pointwise size differs from reduction input"
    elif n1_iter != n2_iter or n1_red != n2_red:
        return False, "numel/rnumel mismatch (non-reduce)"

    n2_read_indices = (
        node2.read_indices if node2.read_indices else tuple("x0" for _ in node2.reads)
    )
    for read_buf, read_idx in zip(node2.reads, n2_read_indices, strict=True):
        if (
            read_buf in group_writes_to_index
            and group_writes_to_index[read_buf] != read_idx
        ):
            return False, f"memory deps did not match on {read_buf}"

    return True, "fused"


def _compute_modular_indexing(
    tensor_shape: tuple[int, int, int],
    tensor_strides: tuple[int, int, int],
    sample_xindex: int,
) -> tuple[str, int]:
    """Compute Inductor's lowered ModularIndexing/FloorDiv expr and sample offset."""
    if len(tensor_shape) != 3 or len(tensor_strides) != 3:
        raise ValueError("tensor_shape and tensor_strides must each have length 3")
    d0, d1, d2 = (_validate_positive_int(d, "tensor_shape") for d in tensor_shape)
    s0, s1, s2 = (
        _validate_non_negative_int(s, "tensor_strides") for s in tensor_strides
    )
    xindex = _validate_non_negative_int(sample_xindex, "sample_xindex")
    total_elems = d0 * d1 * d2
    if xindex >= total_elems:
        raise ValueError(
            f"sample_xindex={xindex} out of bounds for numel={total_elems}"
        )

    expr = (
        f"{s0} * (xindex // {d1 * d2}) + "
        f"{s1} * ModularIndexing(xindex, {d2}, {d1}) + "
        f"{s2} * ModularIndexing(xindex, 1, {d2})"
    )
    i0 = xindex // (d1 * d2)
    i1 = (xindex // d2) % d1
    i2 = xindex % d2
    offset = s0 * i0 + s1 * i1 + s2 * i2
    return expr, offset


def _group_scheduler_nodes(
    nodes: tuple[SchedulerNodeSpec, ...],
    sym_bindings: dict[str, int],
    node_writes_idx: dict[str, dict[str, str]],
) -> tuple[list[list[SchedulerNodeSpec]], dict[str, str]]:
    """Greedily group scheduler nodes along topological order."""
    groups: list[list[SchedulerNodeSpec]] = []
    rejection_reasons: dict[str, str] = {}

    for node in nodes:
        placed = False
        for group in groups:
            tail = group[-1]
            group_writes: dict[str, str] = {}
            for member in group:
                group_writes.update(node_writes_idx[member.name])
            shares_data = bool(set(node.reads) & set(group_writes)) or any(
                bool(set(node.reads) & set(m.reads)) for m in group
            )
            if not shares_data:
                continue
            ok, reason = _can_fuse_pair(
                tail,
                node,
                sym_bindings,
                group_writes_to_index=group_writes,
            )
            if ok:
                group.append(node)
                placed = True
                break
            rejection_reasons[f"{tail.name}->{node.name}"] = reason
        if not placed:
            groups.append([node])

    return groups, rejection_reasons


def _compute_saved_hbm_bytes(
    groups: list[list[SchedulerNodeSpec]],
    nodes: tuple[SchedulerNodeSpec, ...],
    sym_bindings: dict[str, int],
) -> tuple[int, tuple[tuple[str, ...], ...]]:
    """Compute intermediate HBM traffic eliminated inside each fused group."""
    node_map = {node.name: node for node in nodes}
    buffer_read_counts: dict[str, dict[str, int]] = {}
    for node in nodes:
        for buf in node.reads:
            counts = buffer_read_counts.setdefault(buf, {})
            counts[node.name] = counts.get(node.name, 0) + 1

    saved_bytes = 0
    fused_groups_names: list[tuple[str, ...]] = []
    for group in groups:
        member_names = {m.name for m in group}
        fused_groups_names.append(tuple(m.name for m in group))
        for member in group:
            iter_numel, _ = _node_numel_pair(member, sym_bindings)
            for buf in member.writes:
                reader_counts = buffer_read_counts.get(buf, {})
                if not reader_counts or not set(reader_counts).issubset(member_names):
                    continue
                write_bytes = iter_numel * member.bytes_per_elem
                total_reads = sum(reader_counts.values())
                read_bytes = total_reads * iter_numel * member.bytes_per_elem
                consumer_cap = sum(
                    _node_numel_pair(node_map[r], sym_bindings)[0]
                    * _node_numel_pair(node_map[r], sym_bindings)[1]
                    * node_map[r].bytes_per_elem
                    * count
                    for r, count in reader_counts.items()
                )
                saved_bytes += write_bytes + min(read_bytes, consumer_cap)

    return saved_bytes, tuple(fused_groups_names)


def plan_inductor_fusion_and_indexing(
    nodes: tuple[SchedulerNodeSpec, ...],
    *,
    sym_bindings: dict[str, int],
    tensor_shape: tuple[int, int, int] = (4, 8, 16),
    tensor_strides: tuple[int, int, int] = (128, 16, 1),
    sample_xindex: int = 19,
) -> tuple[FusionPlanResult, int]:
    """Plan Inductor fusion groups, HBM traffic savings, and ModularIndexing offset."""
    _validate_scheduler_nodes(nodes)
    node_writes_idx: dict[str, dict[str, str]] = {}
    unfused_hbm = 0

    for node in nodes:
        iter_numel, red_numel = _node_numel_pair(node, sym_bindings)
        total_elems = iter_numel * red_numel
        unfused_hbm += (
            len(node.reads) * total_elems + len(node.writes) * iter_numel
        ) * node.bytes_per_elem
        w_indices = (
            node.write_indices
            if node.write_indices
            else tuple("x0" for _ in node.writes)
        )
        node_writes_idx[node.name] = dict(zip(node.writes, w_indices, strict=True))

    groups, rejection_reasons = _group_scheduler_nodes(
        nodes, sym_bindings, node_writes_idx
    )
    saved_bytes, fused_groups_names = _compute_saved_hbm_bytes(
        groups, nodes, sym_bindings
    )
    index_expr, sample_offset = _compute_modular_indexing(
        tensor_shape, tensor_strides, sample_xindex
    )

    plan = FusionPlanResult(
        fused_groups=fused_groups_names,
        unfused_hbm_bytes=unfused_hbm,
        fused_hbm_bytes=unfused_hbm - saved_bytes,
        saved_hbm_bytes=saved_bytes,
        rejection_reasons=rejection_reasons,
        triton_index_expr=index_expr,
    )
    return plan, sample_offset


def simulate_cudagraph_trees(
    events: tuple[CUDAGraphStepEvent, ...],
    *,
    rerecord_limit: int | None = None,
    skip_dynamic_graphs: bool = False,
    per_kernel_metadata_bytes: int = 65536,
    kernels_per_graph: int = 8,
    buffer_bytes_per_node: int = 4_194_304,
) -> CUDAGraphTreeSimResult:
    """Simulate CUDAGraphTreeManager warmup/record/replay, pools, and limits."""
    if not events:
        raise ValueError("events must not be empty")
    if rerecord_limit is not None:
        _validate_non_negative_int(rerecord_limit, "rerecord_limit")
    if not isinstance(skip_dynamic_graphs, bool):
        raise ValueError("skip_dynamic_graphs must be a bool")
    _validate_non_negative_int(per_kernel_metadata_bytes, "per_kernel_metadata_bytes")
    _validate_positive_int(kernels_per_graph, "kernels_per_graph")
    _validate_positive_int(buffer_bytes_per_node, "buffer_bytes_per_node")

    state = _TreePoolState(
        warmed_up=set(),
        shape_caches={},
        recorded_nodes={},
        seen_shapes=[],
        tree_edges=[],
        current_node_by_shape={},
        live_bytes_by_shape={},
    )
    step_actions: list[str] = []
    skipped_reasons: list[str] = []

    for event in events:
        _validate_step_event(event)
        action = _step_cudagraph_event(
            event,
            state,
            rerecord_limit=rerecord_limit,
            skip_dynamic_graphs=skip_dynamic_graphs,
            buffer_bytes_per_node=buffer_bytes_per_node,
            skipped_reasons=skipped_reasons,
        )
        step_actions.append(action)

    metadata_bytes = (
        len(state.recorded_nodes) * kernels_per_graph * per_kernel_metadata_bytes
    )
    return CUDAGraphTreeSimResult(
        step_actions=tuple(step_actions),
        total_nodes_recorded=len(state.recorded_nodes),
        tree_edges=tuple(state.tree_edges),
        pool_checkpoints=state.pool_checkpoints,
        pool_peak_bytes=state.peak_pool_bytes,
        graph_metadata_bytes=metadata_bytes,
        skipped_reasons=tuple(skipped_reasons),
    )


def _step_cudagraph_event(
    event: CUDAGraphStepEvent,
    state: _TreePoolState,
    *,
    rerecord_limit: int | None,
    skip_dynamic_graphs: bool,
    buffer_bytes_per_node: int,
    skipped_reasons: list[str],
) -> str:
    """Process one step in the CUDAGraphTreeManager simulator."""
    skip_reason = _check_cudagraph_skip_reason(
        event, skip_dynamic_graphs=skip_dynamic_graphs, seen_shapes=state.seen_shapes
    )
    if skip_reason is not None:
        skipped_reasons.append(skip_reason)
        state.current_node_by_shape[event.shape_key] = None
        return f"skip:{event.function_id}"

    if event.shape_key not in state.shape_caches:
        if rerecord_limit is not None and len(state.shape_caches) >= rerecord_limit:
            skipped_reasons.append(
                f"hit cudagraph_dynamic_shape_rerecord_limit={rerecord_limit} "
                f"for {event.shape_key}"
            )
            return f"eager_limit:{event.function_id}"
        state.shape_caches[event.shape_key] = {}
        state.seen_shapes.append(event.shape_key)
        state.current_node_by_shape[event.shape_key] = None
        state.live_bytes_by_shape[event.shape_key] = 0

    if event.function_id not in state.warmed_up:
        state.warmed_up.add(event.function_id)
        state.current_node_by_shape[event.shape_key] = None
        return f"warmup:{event.function_id}"

    tree_map = state.shape_caches[event.shape_key]
    parent_id = state.current_node_by_shape.get(event.shape_key)
    if (
        parent_id is not None
        and (None, event.function_id) in tree_map
        and (parent_id, event.function_id) not in tree_map
    ):
        parent_id = None
        if not event.keep_previous_output_alive:
            state.live_bytes_by_shape[event.shape_key] = 0

    candidates = tree_map.get((parent_id, event.function_id), [])
    matched_id = _find_matching_node(candidates, state.recorded_nodes, event)
    if matched_id is not None:
        state.current_node_by_shape[event.shape_key] = matched_id
        return f"replay:{matched_id}"

    if parent_id is not None and any(
        edge_parent == parent_id for edge_parent, _ in state.tree_edges
    ):
        state.pool_checkpoints += 1

    state.node_seq += 1
    new_node_id = f"{event.function_id}#n{state.node_seq}"
    tree_map.setdefault((parent_id, event.function_id), []).append(new_node_id)
    state.recorded_nodes[new_node_id] = event.shape_key
    if parent_id is not None:
        state.tree_edges.append((parent_id, new_node_id))

    cur_live = state.live_bytes_by_shape.get(event.shape_key, 0)
    if event.keep_previous_output_alive:
        cur_live += buffer_bytes_per_node
    else:
        cur_live = max(cur_live, buffer_bytes_per_node)
    state.live_bytes_by_shape[event.shape_key] = cur_live
    state.peak_pool_bytes = max(state.peak_pool_bytes, cur_live)
    state.current_node_by_shape[event.shape_key] = new_node_id
    return f"record:{new_node_id}"


def _validate_step_event(event: CUDAGraphStepEvent) -> None:
    """Validate shapes, pointers, and mutation index fields in a step event."""
    if not event.function_id:
        raise ValueError("function_id must not be empty")
    if not event.shape_key:
        raise ValueError("shape_key must not be empty")
    for dim in event.shape_key:
        _validate_non_negative_int(dim, "shape_key dim")
    for ptr in event.eager_input_ptrs:
        _validate_non_negative_int(ptr, "eager_input_ptrs")
    for idx in event.mutated_eager_indices:
        _validate_non_negative_int(idx, "mutated_eager_indices")
    for idx in event.mutated_managed_indices:
        _validate_non_negative_int(idx, "mutated_managed_indices")


def _check_cudagraph_skip_reason(
    event: CUDAGraphStepEvent,
    *,
    skip_dynamic_graphs: bool,
    seen_shapes: list[tuple[int, ...]],
) -> str | None:
    """Check CUDAGraph disqualifiers matching compile_fx and cudagraph_trees."""
    if event.has_cpu_op:
        return f"skip {event.function_id}: contains CPU operator"
    if event.has_unbacked_free_symbol:
        return f"skip {event.function_id}: free unbacked symbol"
    if event.mutated_eager_indices:
        return (
            f"skip {event.function_id}: mutates eager input "
            f"{event.mutated_eager_indices}"
        )
    if skip_dynamic_graphs and seen_shapes and event.shape_key != seen_shapes[0]:
        return f"skip {event.function_id}: cudagraph_skip_dynamic_graphs=True"
    return None


def _find_matching_node(
    candidates: list[str],
    recorded_nodes: dict[str, tuple[int, ...]],
    event: CUDAGraphStepEvent,
) -> str | None:
    """Check CUDAGraphNode invariants (shape key and liveness; eager inputs copy)."""
    if event.keep_previous_output_alive:
        return None
    for cid in candidates:
        if recorded_nodes[cid] == event.shape_key:
            return cid
    return None


def _probe_dyn_and_unbacked() -> tuple[
    list[tuple[int, list[str]]], list[tuple[int, list[str]]]
]:
    """Probe live PyTorch 2.15.0 dynamic=True vs mark_unbacked recompilations."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return (x * 2.0 + 1.0).sum(dim=-1)

    torch._dynamo.reset()
    calls_dyn: list[tuple[int, list[str]]] = []

    def count_backend(
        gm: torch.fx.GraphModule, example_inputs: list[object]
    ) -> torch.fx.GraphModule:
        idx = len(calls_dyn) + 1
        shapes = [
            str(tuple(str(d) for d in t.shape))
            if isinstance(t, torch.Tensor)
            else str(t)
            for t in example_inputs
        ]
        calls_dyn.append((idx, shapes))
        return gm

    compiled_dyn = torch.compile(fn, backend=count_backend, dynamic=True)
    for b in (2, 4, 1, 5):
        compiled_dyn(torch.ones(b, 4))

    torch._dynamo.reset()
    calls_unbacked: list[tuple[int, list[str]]] = []

    def count_backend_unbacked(
        gm: torch.fx.GraphModule, example_inputs: list[object]
    ) -> torch.fx.GraphModule:
        idx = len(calls_unbacked) + 1
        shapes = [
            str(tuple(str(d) for d in t.shape))
            if isinstance(t, torch.Tensor)
            else str(t)
            for t in example_inputs
        ]
        calls_unbacked.append((idx, shapes))
        return gm

    compiled_unbacked = torch.compile(fn, backend=count_backend_unbacked)
    for b in (2, 4, 1, 5):
        t = torch.ones(b, 4)
        torch._dynamo.decorators.mark_unbacked(t, 0)
        compiled_unbacked(t)

    return calls_dyn, calls_unbacked


def _probe_nonzero_and_inductor() -> tuple[str, float, list[int]]:
    """Probe live GuardOnDataDependentSymNode, torch._check, and Inductor fusion."""
    torch._dynamo.reset()

    def nonzero_branch(x: torch.Tensor) -> torch.Tensor:
        idx = x.nonzero()
        if idx.shape[0] > 0:
            return x.sum()
        return x.sum() * 0.0

    err_msg = ""
    try:
        compiled_err = torch.compile(nonzero_branch, fullgraph=True)
        compiled_err(torch.tensor([1.0, -1.0, 2.0]))
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

    torch._dynamo.reset()

    def nonzero_checked(x: torch.Tensor) -> torch.Tensor:
        idx = x.nonzero()
        torch._check(idx.shape[0] > 0)
        if idx.shape[0] > 0:
            return x.sum()
        return x.sum() * 0.0

    compiled_ok = torch.compile(nonzero_checked, backend="inductor", fullgraph=True)
    checked_val = float(compiled_ok(torch.tensor([1.0, -1.0, 2.0])).item())

    torch._dynamo.reset()

    def f_multi(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = torch.mm(x, w)
        h1 = (h + 1.0).relu()
        return h1.sum(dim=-1) + (h1 * 2.0).max(dim=-1).values

    compiled_ind = torch.compile(f_multi, backend="inductor", dynamic=True)
    out_shape = list(compiled_ind(torch.randn(4, 8), torch.randn(8, 16)).shape)
    return err_msg, checked_val, out_shape


def run_pytorch_symbolic_probe() -> PyTorchProbePayload:
    """Execute live PyTorch 2.15.0 Dynamo/Inductor CPU probes for empirical evidence."""
    calls_dyn, calls_unbacked = _probe_dyn_and_unbacked()
    err_msg, checked_val, out_shape = _probe_nonzero_and_inductor()
    return {
        "torch_version": str(torch.__version__),
        "dynamic_true_calls": calls_dyn,
        "mark_unbacked_calls": calls_unbacked,
        "nonzero_branch_error": err_msg,
        "nonzero_checked_output": checked_val,
        "inductor_fused_shape": out_shape,
    }
