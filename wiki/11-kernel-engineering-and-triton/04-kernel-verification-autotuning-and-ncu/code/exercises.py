"""Starter scaffolding for Section 11.04 CPU exercises.

Maintains 100% dataclass, enum, constant, and function-signature parity with
``answers.py``. Implement the functions raising ``NotImplementedError`` and
validate your work against ``test_answers.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

MAX_WARPS_PER_BLOCK = 32
H100_OPT_IN_SMEM_BYTES = 227 * 1024
H100_L2_CACHE_BYTES = 50 * 1024 * 1024
FIXED_KERNEL_OVERHEAD_US = 2.0


class NumericDType(StrEnum):
    """Floating-point precision formats modeled in Exercise 1."""

    FP64 = "fp64"
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


# Unit roundoff u = 2^(-p), where p is significand precision (with implicit bit).
DTYPE_UNIT_ROUNDOFF: dict[NumericDType, float] = {
    NumericDType.FP64: 2.0**-53,
    NumericDType.FP32: 2.0**-24,
    NumericDType.FP16: 2.0**-11,
    NumericDType.BF16: 2.0**-8,
    NumericDType.FP8_E4M3: 2.0**-4,
    NumericDType.FP8_E5M2: 2.0**-3,
}

# Default (rtol, atol) table from PyTorch torch/testing/_comparison.py.
PYTORCH_DEFAULT_TOLERANCES: dict[NumericDType, tuple[float, float]] = {
    NumericDType.FP64: (1e-7, 1e-7),
    NumericDType.FP32: (1.3e-6, 1e-5),
    NumericDType.FP16: (1e-3, 1e-5),
    NumericDType.BF16: (1.6e-2, 1e-5),
    NumericDType.FP8_E4M3: (0.0, 0.0),
    NumericDType.FP8_E5M2: (0.0, 0.0),
}


class BottleneckRegime(StrEnum):
    """Primary GPU kernel performance bottleneck classifications for NCU profiles."""

    MEMORY_BANDWIDTH_BOUND = "MEMORY_BANDWIDTH_BOUND"
    UNCOALESCED_MEMORY_ACCESS = "UNCOALESCED_MEMORY_ACCESS"
    COMPUTE_SOL_BOUND = "COMPUTE_SOL_BOUND"
    LATENCY_OCCUPANCY_BOUND = "LATENCY_OCCUPANCY_BOUND"
    SMEM_BANK_CONFLICT_BOUND = "SMEM_BANK_CONFLICT_BOUND"
    LAUNCH_OVERHEAD_BOUND = "LAUNCH_OVERHEAD_BOUND"


@dataclass(frozen=True)
class ReductionErrorBound:
    """Higham (2002) deterministic and probabilistic inner-product rounding bounds."""

    dtype: NumericDType
    reduction_len: int
    unit_roundoff: float
    ku_product: float
    gamma_k: float | None
    bound_diverged: bool
    probabilistic_rms_factor: float
    abs_inner_product: float
    abs_error_upper_bound: float | None


@dataclass(frozen=True)
class AdversarialCase:
    """One adversarial matrix-multiplication test case with explicit layout strides."""

    name: str
    category: str
    m: int
    n: int
    k: int
    a_flat: tuple[float, ...]
    b_flat: tuple[float, ...]
    a_strides: tuple[int, int]
    b_strides: tuple[int, int]
    is_contiguous: bool
    equal_nan: bool
    check_signed_zero: bool
    description: str


@dataclass(frozen=True)
class VerificationOptions:
    """Configurable tolerances, special-float checks, and Triplet gate thresholds."""

    rtol: float | None = None
    atol: float | None = None
    equal_nan: bool = False
    check_signed_zero: bool = False
    margin_factor: float = 2.0
    min_cosine_similarity: float = 0.999
    case_name: str = "unnamed"
    kernel_name: str = "candidate"


@dataclass(frozen=True)
class NumericMetrics:
    """Pairwise numerical discrepancy metrics between actual and expected vectors."""

    num_elements: int
    mismatched_elements: int
    mismatch_ratio: float
    max_abs_error: float
    max_rel_error: float
    rel_l2_error: float
    cosine_similarity: float
    max_ulp_distance: int
    nan_mismatch_count: int
    inf_mismatch_count: int
    signed_zero_mismatch_count: int
    allclose_passed: bool
    rtol_used: float
    atol_used: float


@dataclass(frozen=True)
class TripletVerificationReport:
    """Gold-Standard Triplet verification report (candidate vs FP64 ref vs baseline)."""

    case_name: str
    kernel_name: str
    dtype: NumericDType
    candidate_vs_ref: NumericMetrics
    baseline_vs_ref: NumericMetrics
    candidate_vs_baseline: NumericMetrics
    margin_factor: float
    triplet_gate_passed: bool
    naive_baseline_check_passed: bool
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True)
class NCUProfileSnapshot:
    """Structured subset of NVIDIA Nsight Compute (NCU) kernel metrics."""

    kernel_name: str
    duration_us: float
    launch_overhead_us: float
    compute_sol_pct: float
    memory_sol_pct: float
    dram_sol_pct: float
    achieved_occupancy_pct: float
    theoretical_occupancy_pct: float
    regs_per_thread: int
    smem_bytes_per_block: int
    grid_blocks: int
    num_sms: int
    active_blocks_per_sm: int
    global_sectors_per_request: float
    ideal_sectors_per_request: float
    shared_wavefront_ratio: float
    shared_bank_conflicts_per_request: float
    effective_algo_bytes: int
    peak_hbm_bw_gbps: float
    stall_long_scoreboard_pct: float
    stall_short_scoreboard_pct: float
    stall_math_pipe_throttle_pct: float
    stall_mio_throttle_pct: float
    stall_barrier_pct: float
    stall_wait_pct: float
    stall_not_selected_pct: float


@dataclass(frozen=True)
class NCUDiagnosis:
    """Quantitative bottleneck diagnosis and prioritized optimization plan."""

    kernel_name: str
    regime: BottleneckRegime
    dominant_stall: str
    dominant_stall_pct: float
    effective_algo_bw_gbps: float
    effective_bw_pct_of_peak: float
    coalescing_efficiency: float
    waves_per_sm: float
    wave_quantization_efficiency: float
    launch_overhead_fraction: float
    evidence: tuple[str, ...]
    ranked_optimizations: tuple[str, ...]


@dataclass(frozen=True)
class AutotuneConfig:
    """Candidate Triton-style tiled GEMM autotune configuration."""

    name: str
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    regs_per_thread_est: int
    elem_bytes: int = 2


@dataclass(frozen=True)
class GemmShape:
    """Logical GEMM dimensions M x K @ K x N -> M x N."""

    m: int
    n: int
    k: int


@dataclass(frozen=True)
class HardwareSpec:
    """GPU hardware ceilings for autotune pruning and L2 cache flush modeling."""

    name: str
    num_sms: int
    max_smem_per_block_bytes: int
    max_regs_per_sm: int
    max_regs_per_thread: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    l2_cache_bytes: int
    hbm_bw_gbps: float
    l2_bw_gbps: float
    peak_tflops: float


@dataclass(frozen=True)
class PrunedConfigEvaluation:
    """Resource evaluation, pruning verdict, and latency estimate for one config."""

    config: AutotuneConfig
    kept: bool
    prune_reason: str | None
    smem_bytes: int
    active_blocks_per_sm: int
    theoretical_occupancy_pct: float
    achieved_occupancy_pct: float
    wave_efficiency: float
    padding_waste_ratio: float
    predicted_latency_us: float | None


@dataclass(frozen=True)
class L2FlushTimingModel:
    """Analytical comparison of cold-L2 (flushed) vs warm-L2 microbenchmarking."""

    working_set_bytes: int
    l2_cache_bytes: int
    l2_hit_fraction_warm: float
    cold_l2_time_us: float
    warm_l2_time_us: float
    cold_bw_gbps: float
    warm_apparent_bw_gbps: float
    bandwidth_inflation_factor: float


def quantize_to_dtype(value: float, dtype: NumericDType) -> float:
    """Quantize a Python float to the target dtype using round-to-nearest-even."""
    raise NotImplementedError("Exercise 1: implement IEEE/BF16/FP8 RNE quantization")


def compute_reduction_error_bound(
    dtype: NumericDType,
    reduction_len: int,
    abs_inner_product: float,
) -> ReductionErrorBound:
    """Compute Higham (2002) deterministic gamma_K and probabilistic RMS bounds."""
    raise NotImplementedError(
        "Exercise 1: implement Higham gamma_K = (K * u) / (1 - K * u) bound"
    )


def verify_kernel_numerics(
    candidate: Sequence[float],
    reference_fp64: Sequence[float],
    baseline: Sequence[float],
    dtype: NumericDType,
    options: VerificationOptions | None = None,
) -> TripletVerificationReport:
    """Verify a custom kernel via the Gold-Standard Triplet gate."""
    raise NotImplementedError(
        "Exercise 1: implement PyTorch assert_close semantics and Triplet gate"
    )


def build_adversarial_test_suite(seed: int = 42) -> tuple[AdversarialCase, ...]:
    """Build deterministic adversarial matmul cases exposing real kernel bugs."""
    raise NotImplementedError(
        "Exercise 1: build tail, stride, outlier, subnormal, and NaN/Inf test cases"
    )


def diagnose_ncu_profile(profile: NCUProfileSnapshot) -> NCUDiagnosis:
    """Classify a GPU kernel's primary bottleneck from Nsight Compute metrics."""
    raise NotImplementedError(
        "Exercise 2: implement NCU SOL/Occupancy/Warp-Stall/Memory decision tree"
    )


def prune_and_rank_autotune_configs(
    configs: Sequence[AutotuneConfig],
    shape: GemmShape,
    hw: HardwareSpec,
    *,
    top_k: int = 4,
) -> tuple[PrunedConfigEvaluation, ...]:
    """Prune invalid/wasteful Triton-style configs and rank survivors by perf model."""
    raise NotImplementedError(
        "Exercise 2: implement SMEM/register/padding/dedup pruning and latency ranking"
    )


def model_l2_flush_timing_inflation(
    working_set_bytes: int,
    hw: HardwareSpec,
    *,
    kernel_fixed_overhead_us: float = FIXED_KERNEL_OVERHEAD_US,
) -> L2FlushTimingModel:
    """Model how omitting L2 cache flush inflates bandwidth on small tensors."""
    raise NotImplementedError(
        "Exercise 2: implement cold-L2 vs warm-L2 timing and bandwidth inflation"
    )


def default_h100_sxm_spec() -> HardwareSpec:
    """Return canonical H100 SXM 80GB ceilings (227 KB opt-in SMEM/CTA of 228 KB SM)."""
    return HardwareSpec(
        name="H100-SXM-80GB",
        num_sms=132,
        max_smem_per_block_bytes=H100_OPT_IN_SMEM_BYTES,
        max_regs_per_sm=65536,
        max_regs_per_thread=255,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        l2_cache_bytes=H100_L2_CACHE_BYTES,
        hbm_bw_gbps=3350.0,
        l2_bw_gbps=10000.0,
        peak_tflops=989.0,
    )


def build_canonical_ncu_cases() -> tuple[NCUProfileSnapshot, ...]:
    """Return six canonical NCU profiles matching the textbook decision tree."""
    raise NotImplementedError("Exercise 2: construct the 6 canonical NCU profiles")
