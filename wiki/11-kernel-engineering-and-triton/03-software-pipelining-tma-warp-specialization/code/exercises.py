"""Starter code and shared types for Section 11.03: Pipelining, TMA, and Warp Spec.

All public dataclasses, TypedDict report schemas, architecture presets, and modeling
constants defined here are imported and re-exported by ``answers.py`` so both modules
share identical runtime types and 100% signature parity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

PipelineStrategy = Literal["serial", "sync_barrier", "tma_mbarrier"]

# Shared modeling constants for Exercise 2 (H100 TMA+WS vs A100 cp.async).
TMA_ISSUE_OVERHEAD_CYCLES = 2
TMA_BARRIER_OVERHEAD_CYCLES = 2
TMA_SETUP_OVERHEAD_CYCLES = 40
CPASYNC_ISSUE_OVERHEAD_CYCLES = 16
CPASYNC_BARRIER_OVERHEAD_CYCLES = 12
CPASYNC_SETUP_OVERHEAD_CYCLES = 20
FULL_WARPGROUP_CONSUMER_WARPS = 8
SMALL_CONSUMER_COMPUTE_NUMERATOR = 115
SMALL_CONSUMER_COMPUTE_DENOMINATOR = 100


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for a K-loop software pipeline simulation."""

    num_stages: int
    num_k_tiles: int
    load_cycles: int
    compute_cycles: int
    issue_overhead_cycles: int = 0
    barrier_overhead_cycles: int = 0
    epilogue_store_cycles: int = 0
    num_output_tiles: int = 1
    descriptor_setup_cycles: int = 0
    strategy: PipelineStrategy = "tma_mbarrier"
    persistent: bool = False


@dataclass(frozen=True)
class RingStepTrace:
    """Cycle-accurate execution trace for one K-tile step in the ring buffer."""

    global_step: int
    output_tile: int
    k_tile: int
    slot: int
    phase: int
    empty_wait_phase: int
    full_wait_phase: int
    load_issue_start: int
    load_ready_cycle: int
    compute_start: int
    compute_end: int
    wait_full_cycles: int
    wait_empty_cycles: int


@dataclass(frozen=True)
class PipelineSimulationResult:
    """Summary metrics and step-level trace produced by pipeline simulation."""

    strategy: PipelineStrategy
    num_stages: int
    persistent: bool
    total_k_steps: int
    min_stages_littles_law: int
    total_cycles: int
    compute_cycles_total: int
    wait_full_cycles_total: int
    wait_empty_cycles_total: int
    overhead_cycles_total: int
    epilogue_cycles_total: int
    prologue_cold_wait_cycles: int
    steady_state_wait_full_cycles: int
    compute_utilization: float
    effective_cycles_per_k_tile: float
    trace: tuple[RingStepTrace, ...]


@dataclass(frozen=True)
class StrategyComparisonRow:
    """Single strategy row in a comparative software-pipelining table."""

    label: str
    strategy: PipelineStrategy
    num_stages: int
    persistent: bool
    total_cycles: int
    compute_utilization: float
    wait_full_cycles_total: int
    steady_state_wait_full_cycles: int
    speedup_vs_serial: float


@dataclass(frozen=True)
class GpuArchitectureSpec:
    """Static SM and CTA hardware resource limits for a target GPU architecture."""

    name: str
    smem_per_sm_bytes: int
    max_smem_per_cta_bytes: int
    regs_per_sm: int
    max_regs_per_thread: int
    reg_granularity: int
    min_setmaxnreg: int
    max_warps_per_sm: int
    max_warps_per_cta: int
    max_ctas_per_sm: int
    threads_per_warp: int
    warps_per_warpgroup: int
    supports_tma: bool
    supports_setmaxnreg: bool
    hbm_latency_cycles: int


HOPPER_H100_SPEC = GpuArchitectureSpec(
    name="NVIDIA H100 (Hopper SM 9.0)",
    smem_per_sm_bytes=228 * 1024,
    max_smem_per_cta_bytes=227 * 1024,
    regs_per_sm=65_536,
    max_regs_per_thread=255,
    reg_granularity=8,
    min_setmaxnreg=24,
    max_warps_per_sm=64,
    max_warps_per_cta=32,
    max_ctas_per_sm=32,
    threads_per_warp=32,
    warps_per_warpgroup=4,
    supports_tma=True,
    supports_setmaxnreg=True,
    hbm_latency_cycles=550,
)

AMPERE_A100_SPEC = GpuArchitectureSpec(
    name="NVIDIA A100 (Ampere SM 8.0)",
    smem_per_sm_bytes=164 * 1024,
    max_smem_per_cta_bytes=163 * 1024,
    regs_per_sm=65_536,
    max_regs_per_thread=255,
    reg_granularity=8,
    min_setmaxnreg=24,
    max_warps_per_sm=64,
    max_warps_per_cta=32,
    max_ctas_per_sm=32,
    threads_per_warp=32,
    warps_per_warpgroup=4,
    supports_tma=False,
    supports_setmaxnreg=False,
    hbm_latency_cycles=550,
)


@dataclass(frozen=True)
class WarpSpecResourceConfig:
    """Resource parameters for one CTA with optional warp specialization."""

    num_stages: int
    stage_bytes: int
    epilogue_bytes: int
    producer_warps: int
    consumer_warps: int
    prod_regs: int
    cons_regs: int
    barrier_smem_bytes: int = 0
    min_consumer_regs_for_no_spill: int = 0
    use_warpgroup_alignment: bool = True


@dataclass(frozen=True)
class ResourceCheckResult:
    """Feasibility, SMEM/register accounting, and multi-CTA occupancy report."""

    feasible: bool
    arch_name: str
    cta_smem_bytes: int
    smem_limit_bytes: int
    smem_utilization_per_sm: float
    logical_cta_regs: int
    allocated_cta_regs: int
    allocated_cta_warps: int
    reg_utilization_per_sm: float
    ctas_by_smem: int
    ctas_by_regs: int
    ctas_by_warps: int
    active_ctas_per_sm: int
    warp_occupancy_ratio: float
    limiting_resource: str
    register_spilling: bool
    consumer_reg_headroom: int
    violations: tuple[str, ...]


@dataclass(frozen=True)
class PipelineWorkloadSpec:
    """GEMM/Attention tile workload parameters for pipeline config search."""

    tile_m: int
    tile_n: int
    tile_k: int
    element_bytes: int
    epilogue_bytes: int
    num_k_tiles: int
    compute_cycles: int
    min_consumer_regs_for_no_spill: int
    num_output_tiles: int = 4
    epilogue_store_cycles: int = 160
    persistent: bool = True
    barrier_smem_bytes: int = 0
    load_cycles_override: int | None = None


@dataclass(frozen=True)
class PipelineSearchSpace:
    """Candidate grid for Pareto-optimal pipeline/warp-spec recommendation."""

    stages: Sequence[int] = (1, 2, 3, 4, 5)
    producer_warps: Sequence[int] = (0, 4)
    consumer_warps: Sequence[int] = (4, 8)
    prod_regs: Sequence[int] = (24, 32, 40)
    cons_regs: Sequence[int] = (128, 168, 200, 232, 240)


DEFAULT_SEARCH_SPACE = PipelineSearchSpace()


@dataclass(frozen=True)
class CandidateEvaluation:
    """Combined resource feasibility and cycle performance for one candidate."""

    num_stages: int
    producer_warps: int
    consumer_warps: int
    prod_regs: int
    cons_regs: int
    strategy: PipelineStrategy
    persistent: bool
    cta_smem_bytes: int
    allocated_cta_regs: int
    active_ctas_per_sm: int
    warp_occupancy_ratio: float
    total_cycles: int
    compute_utilization: float
    steady_state_wait_full_cycles: int
    consumer_reg_headroom: int


@dataclass(frozen=True)
class PipelineRecommendationResult:
    """Pareto-optimal pipeline and warp-specialization recommendation."""

    arch_name: str
    stage_bytes: int
    min_stages_littles_law: int
    total_candidates_evaluated: int
    feasible_candidates: int
    best_config: CandidateEvaluation | None
    pareto_frontier: tuple[CandidateEvaluation, ...]
    rejection_counts: Mapping[str, int]


class StrategyComparisonDict(TypedDict):
    """JSON-serializable dict representation of StrategyComparisonRow."""

    label: str
    strategy: PipelineStrategy
    num_stages: int
    persistent: bool
    total_cycles: int
    compute_utilization: float
    wait_full_cycles_total: int
    steady_state_wait_full_cycles: int
    speedup_vs_serial: float


class RingStepTraceDict(TypedDict):
    """JSON-serializable dict representation of RingStepTrace."""

    global_step: int
    output_tile: int
    k_tile: int
    slot: int
    phase: int
    empty_wait_phase: int
    full_wait_phase: int
    load_issue_start: int
    load_ready_cycle: int
    compute_start: int
    compute_end: int
    wait_full_cycles: int
    wait_empty_cycles: int


class ResourceCheckDict(TypedDict):
    """JSON-serializable dict representation of ResourceCheckResult."""

    feasible: bool
    arch_name: str
    cta_smem_bytes: int
    smem_limit_bytes: int
    smem_utilization_per_sm: float
    logical_cta_regs: int
    allocated_cta_regs: int
    allocated_cta_warps: int
    reg_utilization_per_sm: float
    ctas_by_smem: int
    ctas_by_regs: int
    ctas_by_warps: int
    active_ctas_per_sm: int
    warp_occupancy_ratio: float
    limiting_resource: str
    register_spilling: bool
    consumer_reg_headroom: int
    violations: list[str]


class CandidateEvaluationDict(TypedDict):
    """JSON-serializable dict representation of CandidateEvaluation."""

    num_stages: int
    producer_warps: int
    consumer_warps: int
    prod_regs: int
    cons_regs: int
    strategy: PipelineStrategy
    persistent: bool
    cta_smem_bytes: int
    allocated_cta_regs: int
    active_ctas_per_sm: int
    warp_occupancy_ratio: float
    total_cycles: int
    compute_utilization: float
    steady_state_wait_full_cycles: int
    consumer_reg_headroom: int


class PipelineRecommendationDict(TypedDict):
    """JSON-serializable dict representation of PipelineRecommendationResult."""

    arch_name: str
    stage_bytes: int
    min_stages_littles_law: int
    total_candidates_evaluated: int
    feasible_candidates: int
    best_config: CandidateEvaluationDict | None
    pareto_frontier: list[CandidateEvaluationDict]
    rejection_counts: dict[str, int]


class Exercise1SuiteReport(TypedDict):
    """Typed schema returned by run_exercise1_suite()."""

    ideal_littles_law_sweep: list[StrategyComparisonDict]
    s4_ring_buffer_trace: list[RingStepTraceDict]
    multi_tile_persistent_comparison: list[StrategyComparisonDict]


class Exercise2SuiteReport(TypedDict):
    """Typed schema returned by run_exercise2_suite()."""

    spot_checks: dict[str, ResourceCheckDict]
    hopper_h100_recommendation: PipelineRecommendationDict
    ampere_a100_recommendation: PipelineRecommendationDict


def simulate_software_pipeline(config: PipelineConfig) -> PipelineSimulationResult:
    """Simulate a multi-stage software pipeline and return exact cycle metrics.

    TODO:
    1. Validate all numeric/enum/boolean fields (reject bool for int, <= 0 where
       invalid, and require num_stages == 1 for strategy == "serial").
    2. Compute Little's Law minimum stages: ceil(load_cycles / compute_cycles) + 1.
    3. Simulate:
       - "serial": load + compute sequentially per tile (maintaining continuous
         phase parity across output tiles when persistent=True).
       - "sync_barrier": single-stream software pipeline with prologue (S - 1 loads),
         steady state issuing tile k + S - 1 before waiting and computing tile k, and
         epilogue drain; issue and barrier overheads lie on the critical path.
       - "tma_mbarrier": decoupled Producer/Consumer ring buffer of S slots guarded by
         full_barrier and empty_barrier with 1-bit parity phase = (step // S) & 1.
         When persistent=True, stream across output tiles without cold prologue resets.
    4. Return PipelineSimulationResult with complete step trace and stall breakdown.
    """
    raise NotImplementedError("Implement simulate_software_pipeline in exercises.py")


def compare_pipeline_strategies(
    configs: Sequence[tuple[str, PipelineConfig]],
) -> tuple[StrategyComparisonRow, ...]:
    """Simulate and compare multiple pipeline strategies against a serial baseline.

    TODO:
    1. Validate configs is a non-empty Sequence (not str/bytes) with non-empty unique
       labels.
    2. Simulate each config and compute speedup relative to the first serial config
       (or an equivalent serial baseline derived from the first config if none exists).
    """
    raise NotImplementedError("Implement compare_pipeline_strategies in exercises.py")


def check_warp_spec_resources(
    config: WarpSpecResourceConfig,
    arch: GpuArchitectureSpec = HOPPER_H100_SPEC,
    smem_limit_override: int | None = None,
) -> ResourceCheckResult:
    """Check SMEM capacity, setmaxnreg register budget, and multi-CTA occupancy.

    TODO:
    1. Validate counts, byte sizes, register granularity (multiple of reg_granularity),
       register bounds (<= max_regs_per_thread and >= min_setmaxnreg for asymmetric
       setmaxnreg), per-CTA warp limit (allocated_cta_warps <= arch.max_warps_per_cta),
       and optional smem_limit_override (> 0).
    2. Enforce architecture capability constraints: asymmetric prod_regs != cons_regs
       or warp-specialized producer_warps > 0 requires arch.supports_setmaxnreg / TMA.
    3. Compute CTA SMEM usage, logical vs warpgroup-aligned register allocation,
       register spill flag, active CTAs per SM (accounting for per-CTA CUDA SMEM
       reservation ``smem_per_sm_bytes - max_smem_per_cta_bytes`` when no override is
       given), warp occupancy, and limiting resource.
    """
    raise NotImplementedError("Implement check_warp_spec_resources in exercises.py")


def recommend_pipeline_config(
    workload: PipelineWorkloadSpec,
    arch: GpuArchitectureSpec = HOPPER_H100_SPEC,
    search_space: PipelineSearchSpace = DEFAULT_SEARCH_SPACE,
) -> PipelineRecommendationResult:
    """Search candidate configs and extract the resource/latency Pareto frontier.

    TODO:
    1. Validate workload dimensions, cycles, architecture spec, and ALL five
       search-space candidate sequences upfront (reject non-Sequence, str/bytes, empty,
       duplicates, and out-of-range/unaligned register candidates even when
       producer_warps only contains 0).
    2. Compute per-stage SMEM bytes: (tile_m * tile_k + tile_k * tile_n) * elem_bytes.
    3. Evaluate each candidate via check_warp_spec_resources and
       simulate_software_pipeline:
       - Hopper with producer_warps > 0 uses strategy="tma_mbarrier" with
         TMA_{ISSUE,BARRIER,SETUP}_OVERHEAD_CYCLES (2, 2, 40).
       - Otherwise uses strategy="sync_barrier" with
         CPASYNC_{ISSUE,BARRIER,SETUP}_OVERHEAD_CYCLES (16, 12, 20).
       - When consumer_warps < FULL_WARPGROUP_CONSUMER_WARPS (8), scale per-tile
         compute cycles by ceil(compute_cycles * 115 / 100) using integer math.
    4. Filter feasible spill-free configs and compute the Pareto frontier over all 4
       objectives: minimize total_cycles, maximize active_ctas_per_sm, minimize
       cta_smem_bytes, and maximize consumer_reg_headroom.
    5. Sort the Pareto frontier by (total_cycles, -active_ctas_per_sm, cta_smem_bytes,
       -consumer_reg_headroom, producer_warps, prod_regs) and wrap rejection_counts in
       an immutable Mapping.
    """
    raise NotImplementedError("Implement recommend_pipeline_config in exercises.py")


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run canonical Exercise 1 benchmarks for CPU verification."""
    raise NotImplementedError("Implement run_exercise1_suite in exercises.py")


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run canonical Exercise 2 benchmarks for CPU verification."""
    raise NotImplementedError("Implement run_exercise2_suite in exercises.py")
