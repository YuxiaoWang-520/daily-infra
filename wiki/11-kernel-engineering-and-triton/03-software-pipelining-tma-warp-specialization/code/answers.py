"""Reference answers for Section 11.03: Pipelining, TMA, and Warp Specialization.

Pure Python standard-library implementation of:
1. Cycle-accurate multi-stage software pipeline & mbarrier ring-buffer simulator.
2. SMEM capacity, setmaxnreg register reallocation, occupancy, and Pareto-optimal
   pipeline solver comparing NVIDIA Hopper (H100) and Ampere (A100).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

from exercises import (
    AMPERE_A100_SPEC,
    CPASYNC_BARRIER_OVERHEAD_CYCLES,
    CPASYNC_ISSUE_OVERHEAD_CYCLES,
    CPASYNC_SETUP_OVERHEAD_CYCLES,
    DEFAULT_SEARCH_SPACE,
    FULL_WARPGROUP_CONSUMER_WARPS,
    HOPPER_H100_SPEC,
    SMALL_CONSUMER_COMPUTE_DENOMINATOR,
    SMALL_CONSUMER_COMPUTE_NUMERATOR,
    TMA_BARRIER_OVERHEAD_CYCLES,
    TMA_ISSUE_OVERHEAD_CYCLES,
    TMA_SETUP_OVERHEAD_CYCLES,
    CandidateEvaluation,
    CandidateEvaluationDict,
    Exercise1SuiteReport,
    Exercise2SuiteReport,
    GpuArchitectureSpec,
    PipelineConfig,
    PipelineRecommendationDict,
    PipelineRecommendationResult,
    PipelineSearchSpace,
    PipelineSimulationResult,
    PipelineStrategy,
    PipelineWorkloadSpec,
    ResourceCheckDict,
    ResourceCheckResult,
    RingStepTrace,
    RingStepTraceDict,
    StrategyComparisonDict,
    StrategyComparisonRow,
    WarpSpecResourceConfig,
)

__all__ = [
    "AMPERE_A100_SPEC",
    "CPASYNC_BARRIER_OVERHEAD_CYCLES",
    "CPASYNC_ISSUE_OVERHEAD_CYCLES",
    "CPASYNC_SETUP_OVERHEAD_CYCLES",
    "DEFAULT_SEARCH_SPACE",
    "FULL_WARPGROUP_CONSUMER_WARPS",
    "HOPPER_H100_SPEC",
    "SMALL_CONSUMER_COMPUTE_DENOMINATOR",
    "SMALL_CONSUMER_COMPUTE_NUMERATOR",
    "TMA_BARRIER_OVERHEAD_CYCLES",
    "TMA_ISSUE_OVERHEAD_CYCLES",
    "TMA_SETUP_OVERHEAD_CYCLES",
    "CandidateEvaluation",
    "CandidateEvaluationDict",
    "Exercise1SuiteReport",
    "Exercise2SuiteReport",
    "GpuArchitectureSpec",
    "PipelineConfig",
    "PipelineRecommendationDict",
    "PipelineRecommendationResult",
    "PipelineSearchSpace",
    "PipelineSimulationResult",
    "PipelineStrategy",
    "PipelineWorkloadSpec",
    "ResourceCheckDict",
    "ResourceCheckResult",
    "RingStepTrace",
    "RingStepTraceDict",
    "StrategyComparisonDict",
    "StrategyComparisonRow",
    "WarpSpecResourceConfig",
    "check_warp_spec_resources",
    "compare_pipeline_strategies",
    "recommend_pipeline_config",
    "run_exercise1_suite",
    "run_exercise2_suite",
    "simulate_software_pipeline",
]

_VALID_STRATEGIES = frozenset({"serial", "sync_barrier", "tma_mbarrier"})


@dataclass(frozen=True)
class _ValidatedResourceInputs:
    """Validated numeric inputs extracted from WarpSpecResourceConfig."""

    num_stages: int
    stage_bytes: int
    epilogue_bytes: int
    producer_warps: int
    consumer_warps: int
    prod_regs: int
    cons_regs: int
    barrier_smem_bytes: int
    min_cons_no_spill: int
    use_wg_align: bool
    smem_cta_limit: int
    smem_sm_limit: int
    reserved_smem_per_cta: int


@dataclass(frozen=True)
class _ValidatedSearchInputs:
    """Validated workload and candidate space for recommendation search."""

    stage_bytes: int
    load_cycles: int
    min_stages: int
    stages: tuple[int, ...]
    producer_warps: tuple[int, ...]
    consumer_warps: tuple[int, ...]
    prod_regs: tuple[int, ...]
    cons_regs: tuple[int, ...]


@dataclass(frozen=True)
class _CtaAllocationSummary:
    """Allocated SMEM, register, warp counts, and violations for one CTA."""

    cta_smem_bytes: int
    allocated_cta_regs: int
    allocated_cta_warps: int
    violations: tuple[str, ...]
    register_spilling: bool


@dataclass(frozen=True)
class _OccupancySummary:
    """Computed SM occupancy metrics and bottleneck classification."""

    ctas_by_smem: int
    ctas_by_regs: int
    ctas_by_warps: int
    active_ctas: int
    limiting_resource: str
    feasible: bool
    smem_util: float
    reg_util: float
    warp_occ: float


def _require_int(value: object, name: str, *, min_value: int = 0) -> int:
    """Validate that value is an exact int (excluding bool) >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_bool(value: object, name: str) -> bool:
    """Validate that value is an explicit bool."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _ceil_div(numerator: int, denominator: int) -> int:
    """Integer ceiling division for positive operands."""
    return (numerator + denominator - 1) // denominator


def _round_up_multiple(value: int, quantum: int) -> int:
    """Round a non-negative integer up to the nearest multiple of quantum."""
    if value == 0:
        return 0
    return _ceil_div(value, quantum) * quantum


def _validate_reg_count(
    value: object,
    name: str,
    arch: GpuArchitectureSpec,
    *,
    allow_zero: bool = False,
) -> int:
    """Validate a thread register count against hardware max and granularity."""
    reg_val = _require_int(value, name, min_value=0 if allow_zero else 1)
    if reg_val == 0 and allow_zero:
        return 0
    if reg_val > arch.max_regs_per_thread:
        raise ValueError(
            f"{name} ({reg_val}) exceeds max_regs_per_thread "
            f"({arch.max_regs_per_thread})"
        )
    if reg_val % arch.reg_granularity != 0:
        raise ValueError(
            f"{name} ({reg_val}) must be a multiple of {arch.reg_granularity}"
        )
    return reg_val


def _validate_candidate_sequence(
    seq: object,
    name: str,
    *,
    min_value: int,
    arch: GpuArchitectureSpec | None = None,
) -> tuple[int, ...]:
    """Validate a non-empty, duplicate-free sequence of integer candidates."""
    if isinstance(seq, (str, bytes, bytearray)) or not isinstance(seq, Sequence):
        raise ValueError(f"{name} must be a non-string Sequence of integers")
    if len(seq) == 0:
        raise ValueError(f"{name} must be non-empty")
    seen: set[int] = set()
    validated: list[int] = []
    for idx, item in enumerate(seq):
        item_name = f"{name}[{idx}]"
        if arch is not None:
            val = _validate_reg_count(item, item_name, arch, allow_zero=False)
        else:
            val = _require_int(item, item_name, min_value=min_value)
        if val in seen:
            raise ValueError(f"{name} contains duplicate value: {val}")
        seen.add(val)
        validated.append(val)
    return tuple(validated)


def _validate_pipeline_config(config: PipelineConfig) -> None:
    """Validate all PipelineConfig fields strictly at runtime."""
    if not isinstance(config, PipelineConfig):
        raise ValueError("config must be a PipelineConfig instance")
    num_stages = _require_int(config.num_stages, "num_stages", min_value=1)
    _require_int(config.num_k_tiles, "num_k_tiles", min_value=1)
    _require_int(config.load_cycles, "load_cycles", min_value=1)
    _require_int(config.compute_cycles, "compute_cycles", min_value=1)
    _require_int(config.issue_overhead_cycles, "issue_overhead_cycles", min_value=0)
    _require_int(config.barrier_overhead_cycles, "barrier_overhead_cycles", min_value=0)
    _require_int(config.epilogue_store_cycles, "epilogue_store_cycles", min_value=0)
    _require_int(config.num_output_tiles, "num_output_tiles", min_value=1)
    _require_int(config.descriptor_setup_cycles, "descriptor_setup_cycles", min_value=0)
    _require_bool(config.persistent, "persistent")
    if config.strategy not in _VALID_STRATEGIES:
        allowed = sorted(_VALID_STRATEGIES)
        raise ValueError(f"strategy must be one of {allowed}, got {config.strategy!r}")
    if config.strategy == "serial" and num_stages != 1:
        raise ValueError(
            f"strategy='serial' requires num_stages == 1, got {num_stages}"
        )


def _validate_arch_spec(arch: GpuArchitectureSpec) -> None:
    """Validate all GpuArchitectureSpec fields strictly at runtime."""
    if not isinstance(arch, GpuArchitectureSpec):
        raise ValueError("arch must be a GpuArchitectureSpec instance")
    if not isinstance(arch.name, str) or not arch.name.strip():
        raise ValueError("arch.name must be a non-empty string")
    smem_sm = _require_int(
        arch.smem_per_sm_bytes, "arch.smem_per_sm_bytes", min_value=1
    )
    smem_cta = _require_int(
        arch.max_smem_per_cta_bytes, "arch.max_smem_per_cta_bytes", min_value=1
    )
    if smem_cta > smem_sm:
        raise ValueError(
            "arch.max_smem_per_cta_bytes cannot exceed arch.smem_per_sm_bytes"
        )
    _require_int(arch.regs_per_sm, "arch.regs_per_sm", min_value=1)
    max_r = _require_int(
        arch.max_regs_per_thread, "arch.max_regs_per_thread", min_value=1
    )
    gran = _require_int(arch.reg_granularity, "arch.reg_granularity", min_value=1)
    min_r = _require_int(arch.min_setmaxnreg, "arch.min_setmaxnreg", min_value=1)
    if min_r > max_r:
        raise ValueError("arch.min_setmaxnreg cannot exceed arch.max_regs_per_thread")
    if min_r % gran != 0:
        raise ValueError(
            "arch.min_setmaxnreg must be a multiple of arch.reg_granularity"
        )
    max_w_sm = _require_int(arch.max_warps_per_sm, "arch.max_warps_per_sm", min_value=1)
    max_w_cta = _require_int(
        arch.max_warps_per_cta, "arch.max_warps_per_cta", min_value=1
    )
    if max_w_cta > max_w_sm:
        raise ValueError("arch.max_warps_per_cta cannot exceed arch.max_warps_per_sm")
    _require_int(arch.max_ctas_per_sm, "arch.max_ctas_per_sm", min_value=1)
    _require_int(arch.threads_per_warp, "arch.threads_per_warp", min_value=1)
    _require_int(arch.warps_per_warpgroup, "arch.warps_per_warpgroup", min_value=1)
    _require_bool(arch.supports_tma, "arch.supports_tma")
    _require_bool(arch.supports_setmaxnreg, "arch.supports_setmaxnreg")
    _require_int(arch.hbm_latency_cycles, "arch.hbm_latency_cycles", min_value=1)


def _simulate_serial_block(
    config: PipelineConfig,
    start_cycle: int,
    output_tile_idx: int,
    base_global_step: int,
) -> tuple[int, list[RingStepTrace], int, int]:
    """Simulate one non-overlapped serial output tile."""
    clock = start_cycle
    traces: list[RingStepTrace] = []
    overhead = 0
    for k_idx in range(config.num_k_tiles):
        load_start = clock
        clock += config.issue_overhead_cycles
        overhead += config.issue_overhead_cycles
        load_ready = clock + config.load_cycles
        wait_full = config.load_cycles
        clock = load_ready + config.barrier_overhead_cycles
        overhead += config.barrier_overhead_cycles
        compute_start = clock
        compute_end = compute_start + config.compute_cycles
        clock = compute_end
        step_idx = base_global_step + k_idx if config.persistent else k_idx
        phase = step_idx & 1
        traces.append(
            RingStepTrace(
                global_step=base_global_step + k_idx,
                output_tile=output_tile_idx,
                k_tile=k_idx,
                slot=0,
                phase=phase,
                empty_wait_phase=phase ^ 1,
                full_wait_phase=phase,
                load_issue_start=load_start,
                load_ready_cycle=load_ready,
                compute_start=compute_start,
                compute_end=compute_end,
                wait_full_cycles=wait_full,
                wait_empty_cycles=0,
            )
        )
    clock += config.epilogue_store_cycles
    return clock, traces, overhead, config.epilogue_store_cycles


def _simulate_sync_barrier_stream(
    config: PipelineConfig,
    start_cycle: int,
    num_tiles_in_stream: int,
    first_output_tile: int,
    base_global_step: int,
) -> tuple[int, list[RingStepTrace], int, int]:
    """Simulate a single-stream homogeneous pipeline (cp.async + wait_group)."""
    total_steps = num_tiles_in_stream * config.num_k_tiles
    num_stages = config.num_stages
    clock = start_cycle
    overhead = 0
    epilogue_total = 0

    load_issue_starts = [0] * total_steps
    load_ready_cycles = [0] * total_steps

    # Prologue: prefetch min(num_stages - 1, total_steps) tiles before the steady loop.
    prefetched = min(num_stages - 1, total_steps)
    for step in range(prefetched):
        load_issue_starts[step] = clock
        clock += config.issue_overhead_cycles
        overhead += config.issue_overhead_cycles
        load_ready_cycles[step] = clock + config.load_cycles

    traces: list[RingStepTrace] = []
    for step in range(total_steps):
        next_fetch = step + num_stages - 1
        if next_fetch < total_steps:
            # Slot (next_fetch % num_stages) is free after step - 1 (or prologue).
            load_issue_starts[next_fetch] = clock
            clock += config.issue_overhead_cycles
            overhead += config.issue_overhead_cycles
            load_ready_cycles[next_fetch] = clock + config.load_cycles

        ready_t = load_ready_cycles[step]
        wait_full = max(0, ready_t - clock)
        clock += wait_full + config.barrier_overhead_cycles
        overhead += config.barrier_overhead_cycles

        compute_start = clock
        compute_end = compute_start + config.compute_cycles
        clock = compute_end

        local_tile = step // config.num_k_tiles
        k_tile = step % config.num_k_tiles
        slot = step % num_stages
        phase = (step // num_stages) & 1

        traces.append(
            RingStepTrace(
                global_step=base_global_step + step,
                output_tile=first_output_tile + local_tile,
                k_tile=k_tile,
                slot=slot,
                phase=phase,
                empty_wait_phase=phase ^ 1,
                full_wait_phase=phase,
                load_issue_start=load_issue_starts[step],
                load_ready_cycle=ready_t,
                compute_start=compute_start,
                compute_end=compute_end,
                wait_full_cycles=wait_full,
                wait_empty_cycles=0,
            )
        )

        if k_tile == config.num_k_tiles - 1:
            clock += config.epilogue_store_cycles
            epilogue_total += config.epilogue_store_cycles

    return clock, traces, overhead, epilogue_total


def _simulate_tma_mbarrier_stream(
    config: PipelineConfig,
    start_cycle: int,
    num_tiles_in_stream: int,
    first_output_tile: int,
    base_global_step: int,
) -> tuple[int, list[RingStepTrace], int, int]:
    """Simulate a decoupled Producer/Consumer TMA + two-phase mbarrier ring buffer."""
    total_steps = num_tiles_in_stream * config.num_k_tiles
    num_stages = config.num_stages

    t_prod = start_cycle
    t_cons = start_cycle
    # Initial mbarrier state: empty_barriers start with phase 1 already completed.
    empty_ready = [start_cycle] * num_stages
    full_ready = [0] * num_stages

    load_issue_starts = [0] * total_steps
    load_ready_cycles = [0] * total_steps
    wait_empty_cycles = [0] * total_steps

    overhead = 0
    epilogue_total = 0

    def run_producer_step(step: int) -> None:
        nonlocal t_prod
        slot = step % num_stages
        wait_empty = max(0, empty_ready[slot] - t_prod)
        t_prod += wait_empty
        wait_empty_cycles[step] = wait_empty
        load_issue_starts[step] = t_prod
        t_prod += config.issue_overhead_cycles
        full_ready[slot] = t_prod + config.load_cycles
        load_ready_cycles[step] = full_ready[slot]

    # Prologue: Producer fills up to num_stages slots while empty phase 1 is ready.
    initial_fill = min(num_stages, total_steps)
    for prod_step in range(initial_fill):
        run_producer_step(prod_step)

    traces: list[RingStepTrace] = []
    for cons_step in range(total_steps):
        slot = cons_step % num_stages
        phase = (cons_step // num_stages) & 1
        ready_t = full_ready[slot]

        wait_full = max(0, ready_t - t_cons)
        t_cons += wait_full + config.barrier_overhead_cycles
        overhead += config.barrier_overhead_cycles

        compute_start = t_cons
        compute_end = compute_start + config.compute_cycles
        t_cons = compute_end
        # Consumer arrives on empty_barrier[slot] once MMA finishes reading the slot.
        empty_ready[slot] = t_cons

        local_tile = cons_step // config.num_k_tiles
        k_tile = cons_step % config.num_k_tiles
        traces.append(
            RingStepTrace(
                global_step=base_global_step + cons_step,
                output_tile=first_output_tile + local_tile,
                k_tile=k_tile,
                slot=slot,
                phase=phase,
                empty_wait_phase=phase ^ 1,
                full_wait_phase=phase,
                load_issue_start=load_issue_starts[cons_step],
                load_ready_cycle=load_ready_cycles[cons_step],
                compute_start=compute_start,
                compute_end=compute_end,
                wait_full_cycles=wait_full,
                wait_empty_cycles=wait_empty_cycles[cons_step],
            )
        )

        # Release Producer to prefetch cons_step + num_stages into the freed slot.
        next_prod_step = cons_step + num_stages
        if next_prod_step < total_steps:
            run_producer_step(next_prod_step)

        if k_tile == config.num_k_tiles - 1:
            t_cons += config.epilogue_store_cycles
            epilogue_total += config.epilogue_store_cycles

    end_cycle = max(t_cons, t_prod)
    return end_cycle, traces, overhead, epilogue_total


def _dispatch_pipeline_stream(
    config: PipelineConfig,
    start_cycle: int,
    num_tiles_in_stream: int,
    first_output_tile: int,
    base_global_step: int,
) -> tuple[int, list[RingStepTrace], int, int]:
    """Dispatch simulation for one contiguous stream of output tiles."""
    if config.strategy == "serial":
        clock = start_cycle
        traces: list[RingStepTrace] = []
        overhead = 0
        epilogue = 0
        for offset in range(num_tiles_in_stream):
            tile_idx = first_output_tile + offset
            step_base = base_global_step + offset * config.num_k_tiles
            clock, tile_traces, ov, epi = _simulate_serial_block(
                config, clock, tile_idx, step_base
            )
            traces.extend(tile_traces)
            overhead += ov
            epilogue += epi
        return clock, traces, overhead, epilogue
    if config.strategy == "sync_barrier":
        return _simulate_sync_barrier_stream(
            config,
            start_cycle,
            num_tiles_in_stream,
            first_output_tile,
            base_global_step,
        )
    return _simulate_tma_mbarrier_stream(
        config, start_cycle, num_tiles_in_stream, first_output_tile, base_global_step
    )


def simulate_software_pipeline(config: PipelineConfig) -> PipelineSimulationResult:
    """Simulate a multi-stage software pipeline and return exact cycle metrics."""
    _validate_pipeline_config(config)

    min_stages = _ceil_div(config.load_cycles, config.compute_cycles) + 1
    total_k_steps = config.num_output_tiles * config.num_k_tiles

    all_traces: list[RingStepTrace] = []
    clock = 0
    overhead_total = 0
    epilogue_total = 0

    if config.persistent:
        # Persistent CTA pays setup once and streams continuously across output tiles.
        clock += config.descriptor_setup_cycles
        overhead_total += config.descriptor_setup_cycles
        clock, traces, ov, epi = _dispatch_pipeline_stream(
            config, clock, config.num_output_tiles, 0, 0
        )
        all_traces.extend(traces)
        overhead_total += ov
        epilogue_total += epi
    else:
        # Non-persistent launches a fresh CTA per output tile (cold prologue each).
        for tile_idx in range(config.num_output_tiles):
            clock += config.descriptor_setup_cycles
            overhead_total += config.descriptor_setup_cycles
            base_step = tile_idx * config.num_k_tiles
            clock, traces, ov, epi = _dispatch_pipeline_stream(
                config, clock, 1, tile_idx, base_step
            )
            all_traces.extend(traces)
            overhead_total += ov
            epilogue_total += epi

    total_cycles = clock
    compute_total = total_k_steps * config.compute_cycles
    wait_full_total = sum(step.wait_full_cycles for step in all_traces)
    wait_empty_total = sum(step.wait_empty_cycles for step in all_traces)

    if config.persistent:
        cold_wait = all_traces[0].wait_full_cycles
    else:
        cold_wait = sum(
            all_traces[tile_idx * config.num_k_tiles].wait_full_cycles
            for tile_idx in range(config.num_output_tiles)
        )
    steady_wait_full = wait_full_total - cold_wait

    return PipelineSimulationResult(
        strategy=config.strategy,
        num_stages=config.num_stages,
        persistent=config.persistent,
        total_k_steps=total_k_steps,
        min_stages_littles_law=min_stages,
        total_cycles=total_cycles,
        compute_cycles_total=compute_total,
        wait_full_cycles_total=wait_full_total,
        wait_empty_cycles_total=wait_empty_total,
        overhead_cycles_total=overhead_total,
        epilogue_cycles_total=epilogue_total,
        prologue_cold_wait_cycles=cold_wait,
        steady_state_wait_full_cycles=steady_wait_full,
        compute_utilization=compute_total / total_cycles,
        effective_cycles_per_k_tile=total_cycles / total_k_steps,
        trace=tuple(all_traces),
    )


def compare_pipeline_strategies(
    configs: Sequence[tuple[str, PipelineConfig]],
) -> tuple[StrategyComparisonRow, ...]:
    """Simulate and compare multiple pipeline strategies against a serial baseline."""
    if isinstance(configs, (str, bytes, bytearray)) or not isinstance(
        configs, Sequence
    ):
        raise ValueError("configs must be a non-empty Sequence of (label, config)")
    if not configs:
        raise ValueError(
            "configs must be a non-empty sequence of (label, PipelineConfig)"
        )

    seen_labels: set[str] = set()
    sim_results: list[tuple[str, PipelineSimulationResult]] = []
    serial_baseline_cycles: int | None = None

    for label, cfg in configs:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each strategy label must be a non-empty string")
        if label in seen_labels:
            raise ValueError(f"duplicate strategy label: {label!r}")
        seen_labels.add(label)
        res = simulate_software_pipeline(cfg)
        sim_results.append((label, res))
        if serial_baseline_cycles is None and cfg.strategy == "serial":
            serial_baseline_cycles = res.total_cycles

    if serial_baseline_cycles is None:
        first_cfg = configs[0][1]
        derived_serial = PipelineConfig(
            num_stages=1,
            num_k_tiles=first_cfg.num_k_tiles,
            load_cycles=first_cfg.load_cycles,
            compute_cycles=first_cfg.compute_cycles,
            issue_overhead_cycles=first_cfg.issue_overhead_cycles,
            barrier_overhead_cycles=first_cfg.barrier_overhead_cycles,
            epilogue_store_cycles=first_cfg.epilogue_store_cycles,
            num_output_tiles=first_cfg.num_output_tiles,
            descriptor_setup_cycles=first_cfg.descriptor_setup_cycles,
            strategy="serial",
            persistent=False,
        )
        serial_baseline_cycles = simulate_software_pipeline(derived_serial).total_cycles

    return tuple(
        StrategyComparisonRow(
            label=label,
            strategy=res.strategy,
            num_stages=res.num_stages,
            persistent=res.persistent,
            total_cycles=res.total_cycles,
            compute_utilization=res.compute_utilization,
            wait_full_cycles_total=res.wait_full_cycles_total,
            steady_state_wait_full_cycles=res.steady_state_wait_full_cycles,
            speedup_vs_serial=serial_baseline_cycles / res.total_cycles,
        )
        for label, res in sim_results
    )


def _validate_warp_spec_config(
    config: WarpSpecResourceConfig,
    arch: GpuArchitectureSpec,
    smem_limit_override: int | None,
) -> _ValidatedResourceInputs:
    """Validate WarpSpecResourceConfig, architecture, and SMEM limit override."""
    if not isinstance(config, WarpSpecResourceConfig):
        raise ValueError("config must be a WarpSpecResourceConfig instance")
    _validate_arch_spec(arch)

    num_stages = _require_int(config.num_stages, "num_stages", min_value=1)
    stage_bytes = _require_int(config.stage_bytes, "stage_bytes", min_value=1)
    epilogue_bytes = _require_int(config.epilogue_bytes, "epilogue_bytes", min_value=0)
    producer_warps = _require_int(config.producer_warps, "producer_warps", min_value=0)
    consumer_warps = _require_int(config.consumer_warps, "consumer_warps", min_value=1)
    barrier_smem_bytes = _require_int(
        config.barrier_smem_bytes, "barrier_smem_bytes", min_value=0
    )
    min_cons_no_spill = _require_int(
        config.min_consumer_regs_for_no_spill,
        "min_consumer_regs_for_no_spill",
        min_value=0,
    )
    use_wg_align = _require_bool(
        config.use_warpgroup_alignment, "use_warpgroup_alignment"
    )
    cons_regs = _validate_reg_count(config.cons_regs, "cons_regs", arch)

    if producer_warps == 0:
        prod_regs = _require_int(config.prod_regs, "prod_regs", min_value=0)
        if prod_regs != 0:
            raise ValueError(
                f"prod_regs must be 0 when producer_warps == 0, got {prod_regs}"
            )
    else:
        prod_regs = _validate_reg_count(config.prod_regs, "prod_regs", arch)

    if smem_limit_override is not None:
        smem_cta_limit = _require_int(
            smem_limit_override, "smem_limit_override", min_value=1
        )
        smem_sm_limit = smem_cta_limit
        reserved_per_cta = 0
    else:
        smem_cta_limit = arch.max_smem_per_cta_bytes
        smem_sm_limit = arch.smem_per_sm_bytes
        reserved_per_cta = arch.smem_per_sm_bytes - arch.max_smem_per_cta_bytes

    return _ValidatedResourceInputs(
        num_stages=num_stages,
        stage_bytes=stage_bytes,
        epilogue_bytes=epilogue_bytes,
        producer_warps=producer_warps,
        consumer_warps=consumer_warps,
        prod_regs=prod_regs,
        cons_regs=cons_regs,
        barrier_smem_bytes=barrier_smem_bytes,
        min_cons_no_spill=min_cons_no_spill,
        use_wg_align=use_wg_align,
        smem_cta_limit=smem_cta_limit,
        smem_sm_limit=smem_sm_limit,
        reserved_smem_per_cta=reserved_per_cta,
    )


def _collect_resource_violations(
    inp: _ValidatedResourceInputs,
    arch: GpuArchitectureSpec,
    cta_smem_bytes: int,
    allocated_cta_regs: int,
    allocated_cta_warps: int,
) -> tuple[tuple[str, ...], bool]:
    """Collect hardware feature, capacity, and register-spilling violations."""
    violations: list[str] = []
    is_asymmetric_ws = inp.producer_warps > 0 and inp.prod_regs != inp.cons_regs

    if inp.producer_warps > 0 and not arch.supports_tma:
        violations.append("unsupported_tma_warp_spec")
    if is_asymmetric_ws:
        if not arch.supports_setmaxnreg:
            violations.append("unsupported_setmaxnreg")
        if inp.prod_regs < arch.min_setmaxnreg:
            violations.append("prod_regs_below_setmaxnreg_min")
        if inp.cons_regs < arch.min_setmaxnreg:
            violations.append("cons_regs_below_setmaxnreg_min")

    if cta_smem_bytes > inp.smem_cta_limit:
        violations.append("smem_overflow")
    if allocated_cta_regs > arch.regs_per_sm:
        violations.append("reg_overflow")
    if allocated_cta_warps > arch.max_warps_per_cta:
        violations.append("warp_overflow")

    register_spilling = inp.cons_regs < inp.min_cons_no_spill
    if register_spilling:
        violations.append("register_spill")
    return tuple(violations), register_spilling


def _compute_sm_occupancy(
    inp: _ValidatedResourceInputs,
    arch: GpuArchitectureSpec,
    alloc: _CtaAllocationSummary,
) -> _OccupancySummary:
    """Compute per-resource CTA ceilings, active CTAs/SM, and bottleneck label."""
    effective_cta_smem = alloc.cta_smem_bytes + inp.reserved_smem_per_cta
    ctas_by_smem = (
        0
        if alloc.cta_smem_bytes > inp.smem_cta_limit
        else inp.smem_sm_limit // effective_cta_smem
    )
    ctas_by_regs = (
        0
        if alloc.allocated_cta_regs > arch.regs_per_sm
        else arch.regs_per_sm // alloc.allocated_cta_regs
    )
    ctas_by_warps = (
        0
        if alloc.allocated_cta_warps > arch.max_warps_per_cta
        else arch.max_warps_per_sm // alloc.allocated_cta_warps
    )
    raw_ctas = min(ctas_by_smem, ctas_by_regs, ctas_by_warps, arch.max_ctas_per_sm)

    has_hard_violation = any(v != "register_spill" for v in alloc.violations)
    feasible = not has_hard_violation and raw_ctas >= 1 and not alloc.register_spilling
    active_ctas = 0 if has_hard_violation else raw_ctas

    if active_ctas == 0:
        limiting = "infeasible"
    elif ctas_by_smem == active_ctas:
        limiting = "smem"
    elif ctas_by_regs == active_ctas:
        limiting = "registers"
    elif ctas_by_warps == active_ctas:
        limiting = "warps"
    else:
        limiting = "cta_limit"

    return _OccupancySummary(
        ctas_by_smem=ctas_by_smem,
        ctas_by_regs=ctas_by_regs,
        ctas_by_warps=ctas_by_warps,
        active_ctas=active_ctas,
        limiting_resource=limiting,
        feasible=feasible,
        smem_util=(active_ctas * alloc.cta_smem_bytes) / inp.smem_sm_limit,
        reg_util=(active_ctas * alloc.allocated_cta_regs) / arch.regs_per_sm,
        warp_occ=(active_ctas * alloc.allocated_cta_warps) / arch.max_warps_per_sm,
    )


def check_warp_spec_resources(
    config: WarpSpecResourceConfig,
    arch: GpuArchitectureSpec = HOPPER_H100_SPEC,
    smem_limit_override: int | None = None,
) -> ResourceCheckResult:
    """Check SMEM capacity, setmaxnreg register budget, and multi-CTA occupancy."""
    inp = _validate_warp_spec_config(config, arch, smem_limit_override)
    cta_smem_bytes = (
        inp.num_stages * inp.stage_bytes + inp.epilogue_bytes + inp.barrier_smem_bytes
    )

    logical_cta_regs = (
        inp.producer_warps * arch.threads_per_warp * inp.prod_regs
        + inp.consumer_warps * arch.threads_per_warp * inp.cons_regs
    )
    if inp.use_wg_align and inp.producer_warps > 0 and arch.supports_setmaxnreg:
        alloc_prod_warps = _round_up_multiple(
            inp.producer_warps, arch.warps_per_warpgroup
        )
        alloc_cons_warps = _round_up_multiple(
            inp.consumer_warps, arch.warps_per_warpgroup
        )
    else:
        alloc_prod_warps = inp.producer_warps
        alloc_cons_warps = inp.consumer_warps

    allocated_cta_warps = alloc_prod_warps + alloc_cons_warps
    allocated_cta_regs = (
        alloc_prod_warps * arch.threads_per_warp * inp.prod_regs
        + alloc_cons_warps * arch.threads_per_warp * inp.cons_regs
    )

    violations, register_spilling = _collect_resource_violations(
        inp, arch, cta_smem_bytes, allocated_cta_regs, allocated_cta_warps
    )
    alloc = _CtaAllocationSummary(
        cta_smem_bytes=cta_smem_bytes,
        allocated_cta_regs=allocated_cta_regs,
        allocated_cta_warps=allocated_cta_warps,
        violations=violations,
        register_spilling=register_spilling,
    )
    occ = _compute_sm_occupancy(inp, arch, alloc)

    return ResourceCheckResult(
        feasible=occ.feasible,
        arch_name=arch.name,
        cta_smem_bytes=cta_smem_bytes,
        smem_limit_bytes=inp.smem_cta_limit,
        smem_utilization_per_sm=occ.smem_util,
        logical_cta_regs=logical_cta_regs,
        allocated_cta_regs=allocated_cta_regs,
        allocated_cta_warps=allocated_cta_warps,
        reg_utilization_per_sm=occ.reg_util,
        ctas_by_smem=occ.ctas_by_smem,
        ctas_by_regs=occ.ctas_by_regs,
        ctas_by_warps=occ.ctas_by_warps,
        active_ctas_per_sm=occ.active_ctas,
        warp_occupancy_ratio=occ.warp_occ,
        limiting_resource=occ.limiting_resource,
        register_spilling=register_spilling,
        consumer_reg_headroom=inp.cons_regs - inp.min_cons_no_spill,
        violations=violations,
    )


def _dominates(a: CandidateEvaluation, b: CandidateEvaluation) -> bool:
    """Return True if candidate a Pareto-dominates candidate b."""
    no_worse = (
        a.total_cycles <= b.total_cycles
        and a.active_ctas_per_sm >= b.active_ctas_per_sm
        and a.cta_smem_bytes <= b.cta_smem_bytes
        and a.consumer_reg_headroom >= b.consumer_reg_headroom
    )
    strictly_better = (
        a.total_cycles < b.total_cycles
        or a.active_ctas_per_sm > b.active_ctas_per_sm
        or a.cta_smem_bytes < b.cta_smem_bytes
        or a.consumer_reg_headroom > b.consumer_reg_headroom
    )
    return no_worse and strictly_better


def _validate_recommendation_inputs(
    workload: PipelineWorkloadSpec,
    arch: GpuArchitectureSpec,
    search_space: PipelineSearchSpace,
) -> _ValidatedSearchInputs:
    """Validate workload, architecture spec, and all 5 candidate sequences upfront."""
    if not isinstance(workload, PipelineWorkloadSpec):
        raise ValueError("workload must be a PipelineWorkloadSpec instance")
    if not isinstance(search_space, PipelineSearchSpace):
        raise ValueError("search_space must be a PipelineSearchSpace instance")
    _validate_arch_spec(arch)

    tile_m = _require_int(workload.tile_m, "workload.tile_m", min_value=1)
    tile_n = _require_int(workload.tile_n, "workload.tile_n", min_value=1)
    tile_k = _require_int(workload.tile_k, "workload.tile_k", min_value=1)
    element_bytes = _require_int(
        workload.element_bytes, "workload.element_bytes", min_value=1
    )
    _require_int(workload.epilogue_bytes, "workload.epilogue_bytes", min_value=0)
    _require_int(workload.num_k_tiles, "workload.num_k_tiles", min_value=1)
    compute_cycles = _require_int(
        workload.compute_cycles, "workload.compute_cycles", min_value=1
    )
    _require_int(
        workload.min_consumer_regs_for_no_spill,
        "workload.min_consumer_regs_for_no_spill",
        min_value=0,
    )
    _require_int(workload.num_output_tiles, "workload.num_output_tiles", min_value=1)
    _require_int(
        workload.epilogue_store_cycles, "workload.epilogue_store_cycles", min_value=0
    )
    _require_bool(workload.persistent, "workload.persistent")
    _require_int(
        workload.barrier_smem_bytes, "workload.barrier_smem_bytes", min_value=0
    )

    if workload.load_cycles_override is not None:
        load_cycles = _require_int(
            workload.load_cycles_override, "workload.load_cycles_override", min_value=1
        )
    else:
        load_cycles = arch.hbm_latency_cycles

    stages = _validate_candidate_sequence(
        search_space.stages, "search_space.stages", min_value=1
    )
    prod_warps = _validate_candidate_sequence(
        search_space.producer_warps, "search_space.producer_warps", min_value=0
    )
    cons_warps = _validate_candidate_sequence(
        search_space.consumer_warps, "search_space.consumer_warps", min_value=1
    )
    prod_regs = _validate_candidate_sequence(
        search_space.prod_regs, "search_space.prod_regs", min_value=1, arch=arch
    )
    cons_regs = _validate_candidate_sequence(
        search_space.cons_regs, "search_space.cons_regs", min_value=1, arch=arch
    )

    stage_bytes = (tile_m * tile_k + tile_k * tile_n) * element_bytes
    min_stages = _ceil_div(load_cycles, compute_cycles) + 1
    return _ValidatedSearchInputs(
        stage_bytes=stage_bytes,
        load_cycles=load_cycles,
        min_stages=min_stages,
        stages=stages,
        producer_warps=prod_warps,
        consumer_warps=cons_warps,
        prod_regs=prod_regs,
        cons_regs=cons_regs,
    )


def _evaluate_candidate(
    workload: PipelineWorkloadSpec,
    arch: GpuArchitectureSpec,
    validated: _ValidatedSearchInputs,
    params: tuple[int, int, int, int, int],
) -> tuple[CandidateEvaluation | None, tuple[str, ...]]:
    """Evaluate one (stages, prod_warps, cons_warps, prod_regs, cons_regs) point."""
    stages, p_warps, c_warps, p_regs, c_regs = params
    res = check_warp_spec_resources(
        WarpSpecResourceConfig(
            num_stages=stages,
            stage_bytes=validated.stage_bytes,
            epilogue_bytes=workload.epilogue_bytes,
            producer_warps=p_warps,
            consumer_warps=c_warps,
            prod_regs=p_regs,
            cons_regs=c_regs,
            barrier_smem_bytes=workload.barrier_smem_bytes,
            min_consumer_regs_for_no_spill=workload.min_consumer_regs_for_no_spill,
            use_warpgroup_alignment=True,
        ),
        arch=arch,
    )
    if not res.feasible:
        return None, res.violations

    use_tma_ws = arch.supports_tma and p_warps > 0
    strategy: PipelineStrategy = "tma_mbarrier" if use_tma_ws else "sync_barrier"
    issue_ov = (
        TMA_ISSUE_OVERHEAD_CYCLES if use_tma_ws else CPASYNC_ISSUE_OVERHEAD_CYCLES
    )
    barrier_ov = (
        TMA_BARRIER_OVERHEAD_CYCLES if use_tma_ws else CPASYNC_BARRIER_OVERHEAD_CYCLES
    )
    setup_ov = (
        TMA_SETUP_OVERHEAD_CYCLES if use_tma_ws else CPASYNC_SETUP_OVERHEAD_CYCLES
    )
    effective_compute = (
        workload.compute_cycles
        if c_warps >= FULL_WARPGROUP_CONSUMER_WARPS
        else _ceil_div(
            workload.compute_cycles * SMALL_CONSUMER_COMPUTE_NUMERATOR,
            SMALL_CONSUMER_COMPUTE_DENOMINATOR,
        )
    )
    sim = simulate_software_pipeline(
        PipelineConfig(
            num_stages=stages,
            num_k_tiles=workload.num_k_tiles,
            load_cycles=validated.load_cycles,
            compute_cycles=effective_compute,
            issue_overhead_cycles=issue_ov,
            barrier_overhead_cycles=barrier_ov,
            epilogue_store_cycles=workload.epilogue_store_cycles,
            num_output_tiles=workload.num_output_tiles,
            descriptor_setup_cycles=setup_ov,
            strategy=strategy,
            persistent=workload.persistent,
        )
    )
    return (
        CandidateEvaluation(
            num_stages=stages,
            producer_warps=p_warps,
            consumer_warps=c_warps,
            prod_regs=p_regs,
            cons_regs=c_regs,
            strategy=strategy,
            persistent=workload.persistent,
            cta_smem_bytes=res.cta_smem_bytes,
            allocated_cta_regs=res.allocated_cta_regs,
            active_ctas_per_sm=res.active_ctas_per_sm,
            warp_occupancy_ratio=res.warp_occupancy_ratio,
            total_cycles=sim.total_cycles,
            compute_utilization=sim.compute_utilization,
            steady_state_wait_full_cycles=sim.steady_state_wait_full_cycles,
            consumer_reg_headroom=res.consumer_reg_headroom,
        ),
        (),
    )


def _extract_pareto_frontier(
    feasible_evals: Sequence[CandidateEvaluation],
) -> tuple[CandidateEvaluation, ...]:
    """Filter non-dominated candidates and sort deterministically by preference."""
    pareto = [
        cand
        for cand in feasible_evals
        if not any(_dominates(other, cand) for other in feasible_evals if other != cand)
    ]
    pareto.sort(
        key=lambda c: (
            c.total_cycles,
            -c.active_ctas_per_sm,
            c.cta_smem_bytes,
            -c.consumer_reg_headroom,
            c.producer_warps,
            c.prod_regs,
        )
    )
    return tuple(pareto)


def recommend_pipeline_config(
    workload: PipelineWorkloadSpec,
    arch: GpuArchitectureSpec = HOPPER_H100_SPEC,
    search_space: PipelineSearchSpace = DEFAULT_SEARCH_SPACE,
) -> PipelineRecommendationResult:
    """Search candidate configs and extract the resource/latency Pareto frontier."""
    validated = _validate_recommendation_inputs(workload, arch, search_space)

    prod_pairs = [
        (p_warps, p_regs)
        for p_warps in validated.producer_warps
        for p_regs in ((0,) if p_warps == 0 else validated.prod_regs)
    ]
    grid = itertools.product(
        validated.stages,
        prod_pairs,
        validated.consumer_warps,
        validated.cons_regs,
    )

    evaluated_count = 0
    feasible_evals: list[CandidateEvaluation] = []
    rejection_counts: dict[str, int] = {}

    for stages, (p_warps, p_regs), c_warps, c_regs in grid:
        evaluated_count += 1
        cand, violations = _evaluate_candidate(
            workload, arch, validated, (stages, p_warps, c_warps, p_regs, c_regs)
        )
        if cand is None:
            for reason in violations:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        else:
            feasible_evals.append(cand)

    pareto = _extract_pareto_frontier(feasible_evals)
    best = pareto[0] if pareto else None
    frozen_rejections = MappingProxyType(dict(sorted(rejection_counts.items())))

    return PipelineRecommendationResult(
        arch_name=arch.name,
        stage_bytes=validated.stage_bytes,
        min_stages_littles_law=validated.min_stages,
        total_candidates_evaluated=evaluated_count,
        feasible_candidates=len(feasible_evals),
        best_config=best,
        pareto_frontier=pareto,
        rejection_counts=frozen_rejections,
    )


def _serialize_comparison_row(row: StrategyComparisonRow) -> StrategyComparisonDict:
    """Convert StrategyComparisonRow to a strictly typed JSON dict."""
    return {
        "label": row.label,
        "strategy": row.strategy,
        "num_stages": row.num_stages,
        "persistent": row.persistent,
        "total_cycles": row.total_cycles,
        "compute_utilization": row.compute_utilization,
        "wait_full_cycles_total": row.wait_full_cycles_total,
        "steady_state_wait_full_cycles": row.steady_state_wait_full_cycles,
        "speedup_vs_serial": row.speedup_vs_serial,
    }


def _serialize_trace_step(step: RingStepTrace) -> RingStepTraceDict:
    """Convert RingStepTrace to a strictly typed JSON dict."""
    return {
        "global_step": step.global_step,
        "output_tile": step.output_tile,
        "k_tile": step.k_tile,
        "slot": step.slot,
        "phase": step.phase,
        "empty_wait_phase": step.empty_wait_phase,
        "full_wait_phase": step.full_wait_phase,
        "load_issue_start": step.load_issue_start,
        "load_ready_cycle": step.load_ready_cycle,
        "compute_start": step.compute_start,
        "compute_end": step.compute_end,
        "wait_full_cycles": step.wait_full_cycles,
        "wait_empty_cycles": step.wait_empty_cycles,
    }


def _serialize_resource_check(res: ResourceCheckResult) -> ResourceCheckDict:
    """Convert ResourceCheckResult to a strictly typed JSON dict."""
    return {
        "feasible": res.feasible,
        "arch_name": res.arch_name,
        "cta_smem_bytes": res.cta_smem_bytes,
        "smem_limit_bytes": res.smem_limit_bytes,
        "smem_utilization_per_sm": res.smem_utilization_per_sm,
        "logical_cta_regs": res.logical_cta_regs,
        "allocated_cta_regs": res.allocated_cta_regs,
        "allocated_cta_warps": res.allocated_cta_warps,
        "reg_utilization_per_sm": res.reg_utilization_per_sm,
        "ctas_by_smem": res.ctas_by_smem,
        "ctas_by_regs": res.ctas_by_regs,
        "ctas_by_warps": res.ctas_by_warps,
        "active_ctas_per_sm": res.active_ctas_per_sm,
        "warp_occupancy_ratio": res.warp_occupancy_ratio,
        "limiting_resource": res.limiting_resource,
        "register_spilling": res.register_spilling,
        "consumer_reg_headroom": res.consumer_reg_headroom,
        "violations": list(res.violations),
    }


def _serialize_candidate(cand: CandidateEvaluation) -> CandidateEvaluationDict:
    """Convert CandidateEvaluation to a strictly typed JSON dict."""
    return {
        "num_stages": cand.num_stages,
        "producer_warps": cand.producer_warps,
        "consumer_warps": cand.consumer_warps,
        "prod_regs": cand.prod_regs,
        "cons_regs": cand.cons_regs,
        "strategy": cand.strategy,
        "persistent": cand.persistent,
        "cta_smem_bytes": cand.cta_smem_bytes,
        "allocated_cta_regs": cand.allocated_cta_regs,
        "active_ctas_per_sm": cand.active_ctas_per_sm,
        "warp_occupancy_ratio": cand.warp_occupancy_ratio,
        "total_cycles": cand.total_cycles,
        "compute_utilization": cand.compute_utilization,
        "steady_state_wait_full_cycles": cand.steady_state_wait_full_cycles,
        "consumer_reg_headroom": cand.consumer_reg_headroom,
    }


def _serialize_recommendation(
    rec: PipelineRecommendationResult,
) -> PipelineRecommendationDict:
    """Convert PipelineRecommendationResult to a strictly typed JSON dict."""
    return {
        "arch_name": rec.arch_name,
        "stage_bytes": rec.stage_bytes,
        "min_stages_littles_law": rec.min_stages_littles_law,
        "total_candidates_evaluated": rec.total_candidates_evaluated,
        "feasible_candidates": rec.feasible_candidates,
        "best_config": (
            None if rec.best_config is None else _serialize_candidate(rec.best_config)
        ),
        "pareto_frontier": [_serialize_candidate(c) for c in rec.pareto_frontier],
        "rejection_counts": dict(rec.rejection_counts),
    }


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run canonical Exercise 1 benchmarks matching Section 11.03 textbook numbers."""
    ideal_configs: list[tuple[str, PipelineConfig]] = [
        (
            "serial_S1",
            PipelineConfig(
                num_stages=1,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="serial",
            ),
        ),
        (
            "tma_ring_S2",
            PipelineConfig(
                num_stages=2,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            ),
        ),
        (
            "tma_ring_S3",
            PipelineConfig(
                num_stages=3,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            ),
        ),
        (
            "tma_ring_S4_littles_law",
            PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            ),
        ),
        (
            "tma_ring_S5_saturated",
            PipelineConfig(
                num_stages=5,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            ),
        ),
    ]
    ideal_table = compare_pipeline_strategies(ideal_configs)
    s4_detail = simulate_software_pipeline(ideal_configs[3][1])

    realistic_configs: list[tuple[str, PipelineConfig]] = [
        (
            "serial_4tiles",
            PipelineConfig(
                num_stages=1,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=CPASYNC_ISSUE_OVERHEAD_CYCLES,
                barrier_overhead_cycles=CPASYNC_BARRIER_OVERHEAD_CYCLES,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=CPASYNC_SETUP_OVERHEAD_CYCLES,
                strategy="serial",
                persistent=False,
            ),
        ),
        (
            "cpasync_sync_S4_nonpersistent",
            PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=CPASYNC_ISSUE_OVERHEAD_CYCLES,
                barrier_overhead_cycles=CPASYNC_BARRIER_OVERHEAD_CYCLES,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=CPASYNC_SETUP_OVERHEAD_CYCLES,
                strategy="sync_barrier",
                persistent=False,
            ),
        ),
        (
            "tma_ws_S4_nonpersistent",
            PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=TMA_ISSUE_OVERHEAD_CYCLES,
                barrier_overhead_cycles=TMA_BARRIER_OVERHEAD_CYCLES,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=TMA_SETUP_OVERHEAD_CYCLES,
                strategy="tma_mbarrier",
                persistent=False,
            ),
        ),
        (
            "tma_ws_S4_persistent",
            PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=TMA_ISSUE_OVERHEAD_CYCLES,
                barrier_overhead_cycles=TMA_BARRIER_OVERHEAD_CYCLES,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=TMA_SETUP_OVERHEAD_CYCLES,
                strategy="tma_mbarrier",
                persistent=True,
            ),
        ),
    ]
    realistic_table = compare_pipeline_strategies(realistic_configs)

    return {
        "ideal_littles_law_sweep": [
            _serialize_comparison_row(row) for row in ideal_table
        ],
        "s4_ring_buffer_trace": [_serialize_trace_step(s) for s in s4_detail.trace],
        "multi_tile_persistent_comparison": [
            _serialize_comparison_row(row) for row in realistic_table
        ],
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run canonical Exercise 2 benchmarks: SMEM wall, setmaxnreg, and H100 vs A100."""
    # BF16 BM=128, BN=256, BK=64 -> stage_bytes = (128*64 + 64*256)*2 = 49152 B (48 KB).
    stage_bytes = (128 * 64 + 64 * 256) * 2
    subtiled_epilogue_bytes = 128 * 64 * 2  # SUBTILE_FACTOR=4 -> 16 KB
    full_epilogue_bytes = 128 * 256 * 2  # Full C tile -> 64 KB
    min_cons_regs = 192

    spot_specs: dict[str, tuple[WarpSpecResourceConfig, GpuArchitectureSpec]] = {
        "h100_ws_S4_subtile_prod24_cons240": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=subtiled_epilogue_bytes,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "h100_ws_S4_subtile_prod40_cons232": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=subtiled_epilogue_bytes,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=40,
                cons_regs=232,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "h100_ws_S5_smem_overflow": (
            WarpSpecResourceConfig(
                num_stages=5,
                stage_bytes=stage_bytes,
                epilogue_bytes=0,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "h100_ws_S4_full_epilogue_smem_overflow": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=full_epilogue_bytes,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "h100_ws_reg_overflow_prod40_cons240": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=subtiled_epilogue_bytes,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=40,
                cons_regs=240,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "h100_no_setmaxnreg_12warps_spill": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=subtiled_epilogue_bytes,
                producer_warps=0,
                consumer_warps=12,
                prod_regs=0,
                cons_regs=168,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            HOPPER_H100_SPEC,
        ),
        "a100_S3_subtile_8warps_feasible": (
            WarpSpecResourceConfig(
                num_stages=3,
                stage_bytes=stage_bytes,
                epilogue_bytes=subtiled_epilogue_bytes,
                producer_warps=0,
                consumer_warps=8,
                prod_regs=0,
                cons_regs=232,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            AMPERE_A100_SPEC,
        ),
        "a100_S4_smem_overflow": (
            WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=8,
                prod_regs=0,
                cons_regs=232,
                min_consumer_regs_for_no_spill=min_cons_regs,
            ),
            AMPERE_A100_SPEC,
        ),
    }

    spot_checks = {
        key: _serialize_resource_check(check_warp_spec_resources(cfg, arch=arch))
        for key, (cfg, arch) in spot_specs.items()
    }

    workload = PipelineWorkloadSpec(
        tile_m=128,
        tile_n=256,
        tile_k=64,
        element_bytes=2,
        epilogue_bytes=subtiled_epilogue_bytes,
        num_k_tiles=8,
        compute_cycles=220,
        min_consumer_regs_for_no_spill=min_cons_regs,
    )
    h100_rec = recommend_pipeline_config(workload, arch=HOPPER_H100_SPEC)
    a100_rec = recommend_pipeline_config(workload, arch=AMPERE_A100_SPEC)

    return {
        "spot_checks": spot_checks,
        "hopper_h100_recommendation": _serialize_recommendation(h100_rec),
        "ampere_a100_recommendation": _serialize_recommendation(a100_rec),
    }
