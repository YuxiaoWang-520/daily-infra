"""Reference implementations for Section 11.04 CPU exercises.

Covers:
1. Exercise 1 — Numerical Equivalence Verification Harness:
   - IEEE-754 / BF16 (FP32-staged RNE) / FP16 / FP8 quantization and ULP distance
   - Higham (2002) deterministic reduction error bound gamma_K = (K * u) / (1 - K * u)
   - PyTorch assert_close tolerance semantics and Gold-Standard Triplet gate
   - Overflow/underflow-safe scaled L2 and cosine similarity computation
   - Adversarial test suite, signed-zero check, and 4 intentionally buggy CPU kernels
2. Exercise 2 — Nsight Compute (NCU) Diagnostic Engine & Autotune Config Pruner:
   - Six-regime NCU SOL / Occupancy / Warp Stall / Memory coalescing / Bank conflict
     diagnostic decision tree
   - Unified wave-quantization and achieved-occupancy model shared across NCU and
     Triton-style early_config_prune + perf_model top-k ranker
   - Cold-L2 flush vs warm-L2 timing and apparent-bandwidth inflation model
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict

# Shared architectural and numerical constants (eliminating magic numbers).
THREADS_PER_WARP = 32
MAX_WARPS_PER_BLOCK = 32  # CUDA hard limit: 1024 threads / 32 threads per warp.
H100_OPT_IN_SMEM_BYTES = 227 * 1024  # 227 KB opt-in per CTA out of 228 KB SM SRAM.
H100_L2_CACHE_BYTES = 50 * 1024 * 1024
MIN_HW_MEM_BYTES = 1024
MIN_HW_REGS_PER_SM = 1024

HALF_TIE = 0.5
ZERO_REL_DENOM_FLOOR = 1e-12
BF16_HALF_BIAS = 0x7FFF
BF16_ROUND_MASK = 0xFFFF0000
F64_SIGN_BIT = 0x8000000000000000
F64_MAG_MASK = 0x7FFFFFFFFFFFFFFF
F32_SIGN_BIT = 0x80000000
F32_MAG_MASK = 0x7FFFFFFF
F16_SIGN_BIT = 0x8000
F16_MAG_MASK = 0x7FFF
U32_MAX = 0xFFFFFFFF
U32_HASH_A = 0x9E3779B1
U32_HASH_B = 0x85EBCA77
U32_HASH_MUL = 0x2C1B3C6D
BUGGY_TILE_SIZE = 8
OUTLIER_MAGNITUDE = 1024.0

# NCU decision-tree thresholds (aligned with NVIDIA Kernel Profiling Guide).
STALL_SUM_MAX_PCT = 100.5
PCT_MIN = 0.0
PCT_MAX = 100.0
LAUNCH_FRAC_THRESHOLD = 0.50
LAUNCH_DURATION_US_THRESHOLD = 20.0
COMPUTE_SOL_THRESHOLD_PCT = 65.0
COALESCING_EFF_THRESHOLD = 0.50
DRAM_SOL_UNCOAL_THRESHOLD_PCT = 50.0
MEMORY_SOL_UNCOAL_THRESHOLD_PCT = 50.0
LONG_STALL_UNCOAL_THRESHOLD_PCT = 35.0
DRAM_SOL_BOUND_THRESHOLD_PCT = 60.0
MEMORY_SOL_BOUND_THRESHOLD_PCT = 65.0
SMEM_WAVEFRONT_RATIO_THRESHOLD = 2.0
SMEM_BANK_CONFLICT_THRESHOLD = 1.0
STALL_HIGH_THRESHOLD_PCT = 25.0
HIGH_REGS_PER_THREAD_THRESHOLD = 96
LOW_OCCUPANCY_THRESHOLD_PCT = 50.0
LOW_WAVE_EFF_THRESHOLD = 0.80

# Autotune analytical model and L2 flush parameters.
OVERSIZED_TILE_FACTOR = 2
STAGE_BONUS_BASE = 0.72
STAGE_BONUS_STEP = 0.07
OCC_FACTOR_BASE = 0.55
OCC_FACTOR_SPAN = 0.45
OCC_SATURATION_PCT = 50.0
MIN_MODEL_EFFICIENCY = 0.05
FIXED_KERNEL_OVERHEAD_US = 2.0
L2_STREAMING_THRASH_MULTIPLIER = 1.25
L2_RAMP_SPAN_MULTIPLIER = 0.25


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

# Exact default (rtol, atol) table from PyTorch torch/testing/_comparison.py
# (commit 66485cb7817fe710036e9d4be40ec567e62c3acb, lines 96-140).
# 1-byte floats (FP8) default to (0.0, 0.0) bitwise comparison in PyTorch unless upcast.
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


class _MatmulMode(StrEnum):
    """Internal CPU kernel execution variants for Exercise 1 verification demos."""

    REFERENCE_FP64 = "reference_fp64"
    PYTORCH_BASELINE = "pytorch_baseline"
    CLEAN_SPLITK_FP32_ACC = "clean_splitk_fp32_acc"
    BUGGY_MISSING_TAIL_MASK = "buggy_missing_tail_mask"
    BUGGY_IGNORE_STRIDE = "buggy_ignore_stride"
    BUGGY_BF16_ACCUM = "buggy_bf16_accum"
    BUGGY_NAN_SWALLOWING = "buggy_nan_swallowing"


@dataclass(frozen=True)
class _FP8Format:
    """Parameters defining OCP FP8 E4M3FN or IEEE-like FP8 E5M2 quantization."""

    mant_bits: int
    exp_bias: int
    max_finite: float
    saturate_overflow: bool


_FP8_FORMATS: dict[NumericDType, _FP8Format] = {
    NumericDType.FP8_E4M3: _FP8Format(
        mant_bits=3, exp_bias=7, max_finite=448.0, saturate_overflow=True
    ),
    NumericDType.FP8_E5M2: _FP8Format(
        mant_bits=2, exp_bias=15, max_finite=57344.0, saturate_overflow=False
    ),
}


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


class HighamBoundRow(TypedDict):
    """Serializable row summarizing one Higham reduction bound entry."""

    dtype: str
    reduction_len: int
    unit_roundoff: float
    ku_product: float
    gamma_k: float | None
    bound_diverged: bool
    probabilistic_rms_factor: float
    abs_error_upper_bound: float | None


class AdversarialKernelRow(TypedDict):
    """Serializable row summarizing one kernel against one adversarial case."""

    case_name: str
    kernel_name: str
    triplet_gate_passed: bool
    naive_baseline_check_passed: bool
    cand_vs_ref_max_abs: float
    base_vs_ref_max_abs: float
    cand_vs_ref_rel_l2: float
    cand_vs_ref_cos_sim: float
    cand_vs_ref_max_ulp: int
    nan_mismatches: int
    signed_zero_mismatches: int
    failure_reasons: list[str]


class SpecialDemoRow(TypedDict):
    """Serializable row summarizing a targeted verification gate demonstration."""

    case_name: str
    naive_baseline_check_passed: bool
    triplet_gate_passed: bool
    cand_vs_ref_max_abs: float
    cand_vs_ref_max_ulp: int
    cand_vs_ref_rel_l2: float
    signed_zero_mismatches: int
    failure_reasons: list[str]


class Exercise1SuiteReport(TypedDict):
    """Typed JSON output schema for Exercise 1 CPU experiments."""

    higham_bounds: list[HighamBoundRow]
    adversarial_kernel_matrix: list[AdversarialKernelRow]
    naive_vs_triplet_demo: SpecialDemoRow
    signed_zero_gate_demo: SpecialDemoRow


class NCUDiagnosisRow(TypedDict):
    """Serializable row summarizing one NCU bottleneck diagnosis."""

    kernel_name: str
    regime: str
    dominant_stall: str
    dominant_stall_pct: float
    effective_algo_bw_gbps: float
    effective_bw_pct_of_peak: float
    coalescing_efficiency: float
    waves_per_sm: float
    wave_quantization_efficiency: float
    launch_overhead_fraction: float
    ranked_optimizations: list[str]


class AutotunePruningRow(TypedDict):
    """Serializable row summarizing one evaluated autotune configuration."""

    name: str
    kept: bool
    prune_reason: str | None
    smem_bytes: int
    active_blocks_per_sm: int
    theoretical_occupancy_pct: float
    achieved_occupancy_pct: float
    wave_efficiency: float
    padding_waste_ratio: float
    predicted_latency_us: float | None


class L2FlushRow(TypedDict):
    """Serializable row summarizing one working-set size in the L2 flush sweep."""

    working_set_mb: int
    l2_hit_fraction_warm: float
    cold_l2_time_us: float
    warm_l2_time_us: float
    cold_bw_gbps: float
    warm_apparent_bw_gbps: float
    bandwidth_inflation_factor: float


class Exercise2SuiteReport(TypedDict):
    """Typed JSON output schema for Exercise 2 CPU experiments."""

    ncu_diagnoses: list[NCUDiagnosisRow]
    autotune_pruning_m128_n8192_k4096: list[AutotunePruningRow]
    l2_flush_inflation_h100: list[L2FlushRow]


@dataclass(frozen=True)
class _DerivedNCUMetrics:
    """Intermediate derived quantities shared by NCU classification and reporting."""

    dominant_stall: str
    dominant_stall_pct: float
    effective_algo_bw_gbps: float
    effective_bw_pct: float
    coalescing_eff: float
    waves: float
    wave_eff: float
    launch_frac: float


@dataclass(frozen=True)
class _PairAccumulator:
    """Mutable-free result of scanning all element pairs for mismatch & norm stats."""

    mismatches: int
    nan_mismatches: int
    inf_mismatches: int
    signed_zero_mismatches: int
    max_abs: float
    max_rel: float
    max_ulp: int
    finite_pairs: tuple[tuple[float, float], ...]


def _require_non_empty_str(value: str, name: str) -> str:
    """Validate that a parameter is a genuine non-empty str."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


def _require_int(
    value: int,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that a parameter is a genuine int (not bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate that a parameter is a finite real number within specified bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return out


def _require_dtype(dtype: NumericDType) -> NumericDType:
    """Validate that dtype is a NumericDType enum member."""
    if not isinstance(dtype, NumericDType):
        raise TypeError(
            f"dtype must be a NumericDType enum member, got {type(dtype).__name__}"
        )
    return dtype


def _round_to_nearest_even_scaled(abs_val: float, step: float) -> float:
    """Round a positive value to the nearest multiple of step with ties to even."""
    scaled = abs_val / step
    floor_n = math.floor(scaled)
    frac = scaled - floor_n
    if frac > HALF_TIE:
        rounded_n = floor_n + 1
    elif frac < HALF_TIE:
        rounded_n = floor_n
    else:
        rounded_n = floor_n + 1 if (floor_n % 2 == 1) else floor_n
    return rounded_n * step


def _quantize_struct_float(val: float, fmt: str) -> float:
    """Quantize via Python IEEE-754 struct pack/unpack ('<f' or '<e')."""
    try:
        return float(struct.unpack(fmt, struct.pack(fmt, val))[0])
    except OverflowError:
        return math.copysign(float("inf"), val)


def _quantize_bf16(val: float) -> float:
    """Quantize to BF16 via FP32-staged RNE (matching PyTorch c10::BFloat16)."""
    if math.isnan(val):
        return float("nan")
    if math.isinf(val) or val == 0.0:
        return val
    try:
        f32_bytes = struct.pack("<f", val)
    except OverflowError:
        return math.copysign(float("inf"), val)
    bits = int(struct.unpack("<I", f32_bytes)[0])
    lsb = (bits >> 16) & 1
    rounded = (bits + BF16_HALF_BIAS + lsb) & BF16_ROUND_MASK
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


def _quantize_fp8(value: float, fmt: _FP8Format) -> float:
    """Quantize a float into OCP FP8 E4M3FN or IEEE-like FP8 E5M2 with RNE rounding."""
    if math.isnan(value):
        return float("nan")
    sign = -1.0 if math.copysign(1.0, value) < 0.0 else 1.0
    if value == 0.0:
        return math.copysign(0.0, value)
    if math.isinf(value):
        return math.copysign(fmt.max_finite, sign) if fmt.saturate_overflow else value

    abs_val = abs(value)
    min_normal_exp = 1 - fmt.exp_bias
    min_normal = math.ldexp(1.0, min_normal_exp)
    if abs_val < min_normal:
        subnormal_step = math.ldexp(1.0, min_normal_exp - fmt.mant_bits)
        return math.copysign(
            _round_to_nearest_even_scaled(abs_val, subnormal_step), sign
        )

    _, exp_p1 = math.frexp(abs_val)
    ulp_step = math.ldexp(1.0, (exp_p1 - 1) - fmt.mant_bits)
    quantized = _round_to_nearest_even_scaled(abs_val, ulp_step)
    if quantized > fmt.max_finite:
        bound = fmt.max_finite if fmt.saturate_overflow else float("inf")
        return math.copysign(bound, sign)
    return math.copysign(quantized, sign)


def quantize_to_dtype(value: float, dtype: NumericDType) -> float:
    """Quantize a Python float to the target dtype using round-to-nearest-even."""
    _require_dtype(dtype)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a real number, got {type(value).__name__}")
    val = float(value)
    if dtype is NumericDType.FP64:
        return val
    if dtype is NumericDType.FP32:
        return _quantize_struct_float(val, "<f")
    if dtype is NumericDType.FP16:
        return _quantize_struct_float(val, "<e")
    if dtype is NumericDType.BF16:
        return _quantize_bf16(val)
    return _quantize_fp8(val, _FP8_FORMATS[dtype])


def _fp8_ordered_code(val: float, fmt: _FP8Format) -> int:
    """Map a finite quantized FP8 value to a monotonically ordered integer ULP code."""
    if val == 0.0:
        return 0
    sign = -1 if val < 0.0 else 1
    abs_val = abs(val)
    min_normal_exp = 1 - fmt.exp_bias
    min_normal = math.ldexp(1.0, min_normal_exp)
    if abs_val < min_normal:
        sub_step = math.ldexp(1.0, min_normal_exp - fmt.mant_bits)
        code = round(abs_val / sub_step)
    else:
        mant, exp_p1 = math.frexp(abs_val)
        exp_field = (exp_p1 - 1) + fmt.exp_bias
        mant_field = round((mant * 2.0 - 1.0) * (1 << fmt.mant_bits))
        code = (exp_field << fmt.mant_bits) | mant_field
    return sign * code


def _ordered_ulp_from_quantized(q: float, dtype: NumericDType) -> int:
    """Map an already-quantized finite dtype value into a monotonic ULP integer."""
    if not math.isfinite(q):
        raise ValueError(f"ULP encoding requires finite quantized value, got {q}")
    if q == 0.0:
        return 0
    if dtype in _FP8_FORMATS:
        return _fp8_ordered_code(q, _FP8_FORMATS[dtype])
    if dtype is NumericDType.FP64:
        bits = int(struct.unpack("<Q", struct.pack("<d", q))[0])
        mag = bits & F64_MAG_MASK
        return -mag if (bits & F64_SIGN_BIT) else mag
    if dtype is NumericDType.FP32:
        bits32 = int(struct.unpack("<I", struct.pack("<f", q))[0])
        mag32 = bits32 & F32_MAG_MASK
        return -mag32 if (bits32 & F32_SIGN_BIT) else mag32
    if dtype is NumericDType.FP16:
        bits16 = int(struct.unpack("<H", struct.pack("<e", q))[0])
        mag16 = bits16 & F16_MAG_MASK
        return -mag16 if (bits16 & F16_SIGN_BIT) else mag16
    bits_bf = int(struct.unpack("<I", struct.pack("<f", q))[0]) >> 16
    mag_bf = bits_bf & F16_MAG_MASK
    return -mag_bf if (bits_bf & F16_SIGN_BIT) else mag_bf


def _dtype_overflow_ulp_sentinel(dtype: NumericDType) -> int:
    """Return max finite ULP code + 1 for saturation when one side overflows dtype."""
    if dtype is NumericDType.FP16:
        return 0x7BFF + 1
    if dtype is NumericDType.BF16:
        return 0x7F7F + 1
    if dtype is NumericDType.FP32:
        return 0x7F7FFFFF + 1
    if dtype is NumericDType.FP64:
        return 0x7FEFFFFFFFFFFFFF + 1
    fmt = _FP8_FORMATS[dtype]
    return _fp8_ordered_code(fmt.max_finite, fmt) + 1


def compute_reduction_error_bound(
    dtype: NumericDType,
    reduction_len: int,
    abs_inner_product: float,
) -> ReductionErrorBound:
    """Compute Higham (2002) deterministic gamma_K and probabilistic RMS bounds."""
    _require_dtype(dtype)
    k = _require_int(reduction_len, "reduction_len", min_value=1)
    abs_ip = _require_finite_float(
        abs_inner_product, "abs_inner_product", min_value=0.0
    )
    u = DTYPE_UNIT_ROUNDOFF[dtype]
    ku = k * u
    rms_factor = math.sqrt(k) * u
    if ku >= 1.0:
        return ReductionErrorBound(
            dtype=dtype,
            reduction_len=k,
            unit_roundoff=u,
            ku_product=ku,
            gamma_k=None,
            bound_diverged=True,
            probabilistic_rms_factor=rms_factor,
            abs_inner_product=abs_ip,
            abs_error_upper_bound=None,
        )
    gamma_k = ku / (1.0 - ku)
    return ReductionErrorBound(
        dtype=dtype,
        reduction_len=k,
        unit_roundoff=u,
        ku_product=ku,
        gamma_k=gamma_k,
        bound_diverged=False,
        probabilistic_rms_factor=rms_factor,
        abs_inner_product=abs_ip,
        abs_error_upper_bound=gamma_k * abs_ip,
    )


def _validate_vector(vec: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a non-empty sequence of real numbers (rejecting str/bytes/dict)."""
    if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence):
        raise TypeError(f"{name} must be a numeric Sequence, not {type(vec).__name__}")
    if len(vec) == 0:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, item in enumerate(vec):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(
                f"{name}[{idx}] must be a real number, got {type(item).__name__}"
            )
        out.append(float(item))
    return tuple(out)


def _is_negative_zero(x: float) -> bool:
    """Return True strictly for IEEE-754 negative zero (-0.0)."""
    return x == 0.0 and math.copysign(1.0, x) < 0.0


def _resolve_tolerances(
    dtype: NumericDType,
    rtol: float | None,
    atol: float | None,
) -> tuple[float, float]:
    """Mirror PyTorch get_tolerances(): specify both rtol and atol, or omit both."""
    if (rtol is None) ^ (atol is None):
        missing = "rtol" if rtol is None else "atol"
        raise ValueError(
            f"Both 'rtol' and 'atol' must be either specified or omitted, "
            f"but got no {missing}."
        )
    if rtol is not None and atol is not None:
        return (
            _require_finite_float(rtol, "rtol", min_value=0.0),
            _require_finite_float(atol, "atol", min_value=0.0),
        )
    return PYTORCH_DEFAULT_TOLERANCES[dtype]


def _pair_ulp_distance(a: float, b: float, dtype: NumericDType) -> int:
    """Compute ULP distance on dtype grid, handling dtype overflow explicitly."""
    qa = quantize_to_dtype(a, dtype)
    qb = quantize_to_dtype(b, dtype)
    if math.isfinite(qa) and math.isfinite(qb):
        return abs(
            _ordered_ulp_from_quantized(qa, dtype)
            - _ordered_ulp_from_quantized(qb, dtype)
        )
    if qa == qb:
        return 0
    return _dtype_overflow_ulp_sentinel(dtype)


def _accumulate_pair_stats(
    actual: Sequence[float],
    expected: Sequence[float],
    dtype: NumericDType,
    opts: VerificationOptions,
    tolerances: tuple[float, float],
) -> _PairAccumulator:
    """Scan all element pairs for NaN/Inf/signed-zero, allclose, abs/rel/ULP stats."""
    rtol, atol = tolerances
    mismatches = 0
    nan_mismatches = 0
    inf_mismatches = 0
    signed_zero_mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    finite_pairs: list[tuple[float, float]] = []

    for a, b in zip(actual, expected, strict=True):
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b) and opts.equal_nan):
                mismatches += 1
                nan_mismatches += 1
            continue
        if math.isinf(a) or math.isinf(b):
            if a != b:
                mismatches += 1
                inf_mismatches += 1
            continue

        if (
            opts.check_signed_zero
            and a == 0.0
            and b == 0.0
            and (_is_negative_zero(a) != _is_negative_zero(b))
        ):
            signed_zero_mismatches += 1
            mismatches += 1

        diff = abs(a - b)
        if diff > atol + rtol * abs(b):
            mismatches += 1
        max_abs = max(max_abs, diff)
        if b == 0.0:
            rel = 0.0 if diff == 0.0 else diff / max(atol, ZERO_REL_DENOM_FLOOR)
        else:
            rel = diff / abs(b)
        max_rel = max(max_rel, rel)
        max_ulp = max(max_ulp, _pair_ulp_distance(a, b, dtype))
        finite_pairs.append((a, b))

    return _PairAccumulator(
        mismatches=mismatches,
        nan_mismatches=nan_mismatches,
        inf_mismatches=inf_mismatches,
        signed_zero_mismatches=signed_zero_mismatches,
        max_abs=max_abs,
        max_rel=max_rel,
        max_ulp=max_ulp,
        finite_pairs=tuple(finite_pairs),
    )


def _compute_vector_norms(
    finite_pairs: Sequence[tuple[float, float]],
    nan_mismatches: int,
    inf_mismatches: int,
) -> tuple[float, float]:
    """Compute overflow/underflow-safe relative L2 error and cosine similarity."""
    if not finite_pairs:
        if nan_mismatches == 0 and inf_mismatches == 0:
            return 0.0, 1.0
        return 1.0, 0.0

    scale = max(max(abs(a), abs(b)) for a, b in finite_pairs)
    if scale == 0.0:
        return 0.0, 1.0

    sq_err = 0.0
    sq_exp = 0.0
    sq_act = 0.0
    dot = 0.0
    for a, b in finite_pairs:
        sa = a / scale
        sb = b / scale
        sd = sa - sb
        sq_err += sd * sd
        sq_exp += sb * sb
        sq_act += sa * sa
        dot += sa * sb

    err_norm = math.sqrt(sq_err)
    exp_norm = math.sqrt(sq_exp)
    act_norm = math.sqrt(sq_act)

    if exp_norm == 0.0:
        rel_l2 = 0.0 if err_norm == 0.0 else err_norm * scale
    else:
        rel_l2 = err_norm / exp_norm

    if act_norm == 0.0 and exp_norm == 0.0:
        cos_sim = 1.0
    elif act_norm == 0.0 or exp_norm == 0.0:
        cos_sim = 0.0
    else:
        raw_cos = dot / (act_norm * exp_norm)
        cos_sim = 0.0 if math.isnan(raw_cos) else max(-1.0, min(1.0, raw_cos))
    return rel_l2, cos_sim


def _compute_pairwise_metrics(
    actual: Sequence[float],
    expected: Sequence[float],
    dtype: NumericDType,
    opts: VerificationOptions,
    tolerances: tuple[float, float],
) -> NumericMetrics:
    """Evaluate PyTorch-exact |a - b| <= atol + rtol * |b| plus vector error metrics."""
    rtol, atol = tolerances
    acc = _accumulate_pair_stats(actual, expected, dtype, opts, tolerances)
    rel_l2, cos_sim = _compute_vector_norms(
        acc.finite_pairs, acc.nan_mismatches, acc.inf_mismatches
    )
    n = len(actual)
    return NumericMetrics(
        num_elements=n,
        mismatched_elements=acc.mismatches,
        mismatch_ratio=acc.mismatches / n,
        max_abs_error=acc.max_abs,
        max_rel_error=acc.max_rel,
        rel_l2_error=rel_l2,
        cosine_similarity=cos_sim,
        max_ulp_distance=acc.max_ulp,
        nan_mismatch_count=acc.nan_mismatches,
        inf_mismatch_count=acc.inf_mismatches,
        signed_zero_mismatch_count=acc.signed_zero_mismatches,
        allclose_passed=(acc.mismatches == 0),
        rtol_used=rtol,
        atol_used=atol,
    )


def _validate_verification_options(
    options: VerificationOptions | None,
) -> VerificationOptions:
    """Validate VerificationOptions fields and types."""
    opts = VerificationOptions() if options is None else options
    if not isinstance(opts, VerificationOptions):
        raise TypeError(
            f"options must be VerificationOptions or None, got {type(opts).__name__}"
        )
    if not isinstance(opts.equal_nan, bool):
        raise TypeError("equal_nan must be a bool")
    if not isinstance(opts.check_signed_zero, bool):
        raise TypeError("check_signed_zero must be a bool")
    _require_finite_float(opts.margin_factor, "margin_factor", min_value=1.0)
    _require_finite_float(
        opts.min_cosine_similarity,
        "min_cosine_similarity",
        min_value=-1.0,
        max_value=1.0,
    )
    _require_non_empty_str(opts.case_name, "case_name")
    _require_non_empty_str(opts.kernel_name, "kernel_name")
    return opts


def _evaluate_triplet_gate(
    cand_vs_ref: NumericMetrics,
    base_vs_ref: NumericMetrics,
    opts: VerificationOptions,
    tolerances: tuple[float, float],
) -> tuple[str, ...]:
    """Check Gold-Standard Triplet pass criteria and collect failure reasons."""
    eff_rtol, eff_atol = tolerances
    reasons: list[str] = []
    if cand_vs_ref.nan_mismatch_count > 0:
        reasons.append(f"nan_mismatch_count={cand_vs_ref.nan_mismatch_count}")
    if cand_vs_ref.inf_mismatch_count > 0:
        reasons.append(f"inf_mismatch_count={cand_vs_ref.inf_mismatch_count}")
    if opts.check_signed_zero and cand_vs_ref.signed_zero_mismatch_count > 0:
        reasons.append(
            f"signed_zero_mismatch_count={cand_vs_ref.signed_zero_mismatch_count}"
        )

    abs_budget = opts.margin_factor * base_vs_ref.max_abs_error + eff_atol
    if cand_vs_ref.max_abs_error > abs_budget:
        reasons.append(
            f"max_abs_error={cand_vs_ref.max_abs_error:.6g} > "
            f"triplet_abs_budget={abs_budget:.6g}"
        )

    rel_l2_budget = opts.margin_factor * base_vs_ref.rel_l2_error + eff_rtol
    if cand_vs_ref.rel_l2_error > rel_l2_budget:
        reasons.append(
            f"rel_l2_error={cand_vs_ref.rel_l2_error:.6g} > "
            f"triplet_rel_l2_budget={rel_l2_budget:.6g}"
        )

    if cand_vs_ref.cosine_similarity < opts.min_cosine_similarity:
        reasons.append(
            f"cosine_similarity={cand_vs_ref.cosine_similarity:.6f} < "
            f"min_cosine_similarity={opts.min_cosine_similarity:.6f}"
        )
    return tuple(reasons)


def verify_kernel_numerics(
    candidate: Sequence[float],
    reference_fp64: Sequence[float],
    baseline: Sequence[float],
    dtype: NumericDType,
    options: VerificationOptions | None = None,
) -> TripletVerificationReport:
    """Verify a custom kernel via the Gold-Standard Triplet gate."""
    _require_dtype(dtype)
    opts = _validate_verification_options(options)
    cand = _validate_vector(candidate, "candidate")
    ref = _validate_vector(reference_fp64, "reference_fp64")
    base = _validate_vector(baseline, "baseline")
    if not (len(cand) == len(ref) == len(base)):
        raise ValueError(
            f"Vector lengths must match: candidate={len(cand)}, "
            f"reference_fp64={len(ref)}, baseline={len(base)}"
        )

    tolerances = _resolve_tolerances(dtype, opts.rtol, opts.atol)
    cand_vs_ref = _compute_pairwise_metrics(cand, ref, dtype, opts, tolerances)
    base_vs_ref = _compute_pairwise_metrics(base, ref, dtype, opts, tolerances)
    cand_vs_base = _compute_pairwise_metrics(cand, base, dtype, opts, tolerances)
    reasons = _evaluate_triplet_gate(cand_vs_ref, base_vs_ref, opts, tolerances)

    return TripletVerificationReport(
        case_name=opts.case_name,
        kernel_name=opts.kernel_name,
        dtype=dtype,
        candidate_vs_ref=cand_vs_ref,
        baseline_vs_ref=base_vs_ref,
        candidate_vs_baseline=cand_vs_base,
        margin_factor=opts.margin_factor,
        triplet_gate_passed=(len(reasons) == 0),
        naive_baseline_check_passed=cand_vs_base.allclose_passed,
        failure_reasons=reasons,
    )


def _det_signed(idx: int, seed: int) -> float:
    """Deterministic pseudo-uniform value strictly in [-1.0, 1.0]."""
    x = ((idx + 1) * U32_HASH_A + seed * U32_HASH_B) & U32_MAX
    x ^= x >> 15
    x = (x * U32_HASH_MUL) & U32_MAX
    x ^= x >> 12
    return (x / U32_MAX) * 2.0 - 1.0


def _build_outlier_case() -> AdversarialCase:
    """Build K=512 dynamic-range outlier case causing BF16 accumulator swamping."""
    m3, n3, k3 = 4, 4, 512
    a3: list[float] = []
    b3: list[float] = []
    for i in range(m3):
        for k_idx in range(k3):
            if k_idx == 0:
                a3.append(OUTLIER_MAGNITUDE)
            elif k_idx == k3 - 1:
                a3.append(-OUTLIER_MAGNITUDE)
            else:
                a3.append(0.25 + 0.01 * ((i + k_idx) % 5))
    for k_idx in range(k3):
        for j in range(n3):
            b3.append(1.0 if k_idx in (0, k3 - 1) else 0.5 + 0.02 * ((k_idx + j) % 3))
    return AdversarialCase(
        name="dynamic_range_outliers_k512",
        category="accumulation_swamping",
        m=m3,
        n=n3,
        k=k3,
        a_flat=tuple(a3),
        b_flat=tuple(b3),
        a_strides=(k3, 1),
        b_strides=(n3, 1),
        is_contiguous=True,
        equal_nan=False,
        check_signed_zero=False,
        description=(
            "K=512 dot product starting with +1024 outlier, accumulating 510 small "
            "positive products (~0.14 each), and cancelling -1024 at the end."
        ),
    )


def build_adversarial_test_suite(seed: int = 42) -> tuple[AdversarialCase, ...]:
    """Build deterministic adversarial matmul cases exposing real kernel bugs."""
    s = _require_int(seed, "seed", min_value=0)

    m1, n1, k1 = 13, 19, 37
    case_tail = AdversarialCase(
        name="non_power_of_2_tail",
        category="boundary_mask",
        m=m1,
        n=n1,
        k=k1,
        a_flat=tuple(round(_det_signed(i, s + 1) * 1.5, 4) for i in range(m1 * k1)),
        b_flat=tuple(round(_det_signed(i, s + 2) * 1.5, 4) for i in range(k1 * n1)),
        a_strides=(k1, 1),
        b_strides=(n1, 1),
        is_contiguous=True,
        equal_nan=False,
        check_signed_zero=False,
        description=(
            "Prime/odd shape (13x37 @ 37x19, CPU analogue of M=137, N=4099, K=513) "
            "catching missing tile boundary masks."
        ),
    )

    m2, n2, k2 = 8, 8, 16
    case_stride = AdversarialCase(
        name="transposed_non_contiguous",
        category="non_contiguous_layout",
        m=m2,
        n=n2,
        k=k2,
        a_flat=tuple(round(_det_signed(i, s + 3) * 2.0, 4) for i in range(m2 * k2)),
        b_flat=tuple(round(_det_signed(i, s + 4) * 2.0, 4) for i in range(k2 * n2)),
        a_strides=(1, m2),
        b_strides=(n2, 1),
        is_contiguous=False,
        equal_nan=False,
        check_signed_zero=False,
        description=(
            "Non-contiguous transposed matrix A (strides=(1, 8) instead of (16, 1)) "
            "catching kernels that hardcode row-major indexing."
        ),
    )

    case_subnormal = AdversarialCase(
        name="subnormal_and_signed_zero",
        category="special_floats",
        m=2,
        n=2,
        k=4,
        a_flat=(-0.0, 1e-40, 0.0, -0.0, 1e-40, -1e-40, 0.0, 0.0),
        b_flat=(0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        a_strides=(4, 1),
        b_strides=(2, 1),
        is_contiguous=True,
        equal_nan=False,
        check_signed_zero=True,
        description=(
            "Subnormals (1e-40) and signed zeros (+/-0.0) checking flush behavior."
        ),
    )

    m5, n5, k5 = 4, 4, 8
    a5_list = [1.0] * (m5 * k5)
    a5_list[3] = float("nan")
    a5_list[2 * k5 + 1] = float("inf")
    case_nan_inf = AdversarialCase(
        name="nan_inf_propagation",
        category="special_floats",
        m=m5,
        n=n5,
        k=k5,
        a_flat=tuple(a5_list),
        b_flat=tuple([0.5] * (k5 * n5)),
        a_strides=(k5, 1),
        b_strides=(n5, 1),
        is_contiguous=True,
        equal_nan=True,
        check_signed_zero=False,
        description=(
            "Injected NaN and +Inf entries verifying that custom kernels propagate "
            "NaN/Inf instead of silently clamping them to 0.0."
        ),
    )

    return (case_tail, case_stride, _build_outlier_case(), case_subnormal, case_nan_inf)


def _load_ab_element(
    case: AdversarialCase,
    coords: tuple[int, int, int],
    dtype: NumericDType,
    ignore_stride: bool,
) -> tuple[float, float]:
    """Load and quantize A[i, kk] and B[kk, j] with optional striding bug."""
    i, j, kk = coords
    if ignore_stride:
        raw_a = case.a_flat[i * case.k + kk]
        raw_b = case.b_flat[kk * case.n + j]
    else:
        raw_a = case.a_flat[i * case.a_strides[0] + kk * case.a_strides[1]]
        raw_b = case.b_flat[kk * case.b_strides[0] + j * case.b_strides[1]]
    return quantize_to_dtype(raw_a, dtype), quantize_to_dtype(raw_b, dtype)


def _dot_accumulate_range(
    case: AdversarialCase,
    ij: tuple[int, int],
    k_range: range,
    dtype: NumericDType,
    mode: _MatmulMode,
) -> float:
    """Accumulate dot product over k_range according to the selected kernel mode."""
    i, j = ij
    ignore_stride = mode is _MatmulMode.BUGGY_IGNORE_STRIDE
    acc = 0.0
    for kk in k_range:
        a_val, b_val = _load_ab_element(case, (i, j, kk), dtype, ignore_stride)
        if mode is _MatmulMode.REFERENCE_FP64:
            acc += a_val * b_val
        elif mode is _MatmulMode.BUGGY_BF16_ACCUM:
            prod = quantize_to_dtype(a_val * b_val, dtype)
            acc = quantize_to_dtype(acc + prod, dtype)
        else:
            prod = a_val * b_val
            if mode is _MatmulMode.BUGGY_NAN_SWALLOWING and math.isnan(prod):
                prod = 0.0
            acc = quantize_to_dtype(acc + prod, NumericDType.FP32)
    return acc


def _matmul_cell(
    case: AdversarialCase,
    i: int,
    j: int,
    dtype: NumericDType,
    mode: _MatmulMode,
) -> float:
    """Compute one output cell C[i, j] for the selected CPU kernel variant."""
    if mode is _MatmulMode.BUGGY_MISSING_TAIL_MASK and (
        i >= (case.m // BUGGY_TILE_SIZE) * BUGGY_TILE_SIZE
        or j >= (case.n // BUGGY_TILE_SIZE) * BUGGY_TILE_SIZE
    ):
        return 0.0
    if mode is _MatmulMode.CLEAN_SPLITK_FP32_ACC:
        mid = case.k // 2
        lo = _dot_accumulate_range(case, (i, j), range(mid), dtype, mode)
        hi = _dot_accumulate_range(case, (i, j), range(mid, case.k), dtype, mode)
        total = quantize_to_dtype(lo + hi, NumericDType.FP32)
        return quantize_to_dtype(total, dtype)
    acc = _dot_accumulate_range(case, (i, j), range(case.k), dtype, mode)
    if mode in (_MatmulMode.REFERENCE_FP64, _MatmulMode.BUGGY_BF16_ACCUM):
        return acc
    return quantize_to_dtype(acc, dtype)


def _matmul_cpu_impl(
    case: AdversarialCase,
    dtype: NumericDType,
    mode: _MatmulMode,
) -> tuple[float, ...]:
    """Run one CPU reference, baseline, clean Split-K, or intentionally buggy matmul."""
    return tuple(
        _matmul_cell(case, i, j, dtype, mode)
        for i in range(case.m)
        for j in range(case.n)
    )


def _compute_wave_metrics(
    grid_blocks: int, num_sms: int, active_blocks_per_sm: int
) -> tuple[float, float]:
    """Unified NCU wave-quantization metrics shared by diagnosis and autotuning.

    Returns (waves_per_sm, wave_quantization_efficiency):
      cap_per_wave = num_sms * active_blocks_per_sm
      waves_per_sm = grid_blocks / cap_per_wave
      wave_eff = grid_blocks / (ceil(waves_per_sm) * cap_per_wave)
    """
    cap_per_wave = num_sms * active_blocks_per_sm
    waves = grid_blocks / cap_per_wave
    wave_eff = grid_blocks / (math.ceil(waves) * cap_per_wave)
    return waves, wave_eff


def _validate_ncu_profile(profile: NCUProfileSnapshot) -> None:
    """Validate all numeric ranges and invariants of an NCUProfileSnapshot."""
    if not isinstance(profile, NCUProfileSnapshot):
        raise TypeError(
            f"profile must be NCUProfileSnapshot, got {type(profile).__name__}"
        )
    _require_non_empty_str(profile.kernel_name, "kernel_name")
    _require_finite_float(profile.duration_us, "duration_us", strictly_positive=True)
    _require_finite_float(
        profile.launch_overhead_us, "launch_overhead_us", min_value=0.0
    )
    pct_fields = (
        "compute_sol_pct",
        "memory_sol_pct",
        "dram_sol_pct",
        "achieved_occupancy_pct",
        "theoretical_occupancy_pct",
        "stall_long_scoreboard_pct",
        "stall_short_scoreboard_pct",
        "stall_math_pipe_throttle_pct",
        "stall_mio_throttle_pct",
        "stall_barrier_pct",
        "stall_wait_pct",
        "stall_not_selected_pct",
    )
    for field_name in pct_fields:
        _require_finite_float(
            getattr(profile, field_name),
            field_name,
            min_value=PCT_MIN,
            max_value=PCT_MAX,
        )
    stall_sum = (
        profile.stall_long_scoreboard_pct
        + profile.stall_short_scoreboard_pct
        + profile.stall_math_pipe_throttle_pct
        + profile.stall_mio_throttle_pct
        + profile.stall_barrier_pct
        + profile.stall_wait_pct
        + profile.stall_not_selected_pct
    )
    if stall_sum > STALL_SUM_MAX_PCT:
        raise ValueError(
            f"Sum of warp stall percentages exceeds 100%: {stall_sum:.2f}%"
        )
    _require_int(profile.regs_per_thread, "regs_per_thread", min_value=1)
    _require_int(profile.smem_bytes_per_block, "smem_bytes_per_block", min_value=0)
    _require_int(profile.grid_blocks, "grid_blocks", min_value=1)
    _require_int(profile.num_sms, "num_sms", min_value=1)
    _require_int(profile.active_blocks_per_sm, "active_blocks_per_sm", min_value=1)
    _require_finite_float(
        profile.global_sectors_per_request,
        "global_sectors_per_request",
        strictly_positive=True,
    )
    _require_finite_float(
        profile.ideal_sectors_per_request,
        "ideal_sectors_per_request",
        strictly_positive=True,
    )
    _require_finite_float(
        profile.shared_wavefront_ratio, "shared_wavefront_ratio", min_value=1.0
    )
    _require_finite_float(
        profile.shared_bank_conflicts_per_request,
        "shared_bank_conflicts_per_request",
        min_value=0.0,
    )
    _require_int(profile.effective_algo_bytes, "effective_algo_bytes", min_value=0)
    _require_finite_float(
        profile.peak_hbm_bw_gbps, "peak_hbm_bw_gbps", strictly_positive=True
    )


def _derive_ncu_metrics(profile: NCUProfileSnapshot) -> _DerivedNCUMetrics:
    """Compute derived bandwidth, coalescing, wave, and stall metrics for a profile."""
    stalls: dict[str, float] = {
        "stall_long_scoreboard": profile.stall_long_scoreboard_pct,
        "stall_short_scoreboard": profile.stall_short_scoreboard_pct,
        "stall_math_pipe_throttle": profile.stall_math_pipe_throttle_pct,
        "stall_mio_throttle": profile.stall_mio_throttle_pct,
        "stall_barrier": profile.stall_barrier_pct,
        "stall_wait": profile.stall_wait_pct,
        "stall_not_selected": profile.stall_not_selected_pct,
    }
    dominant_stall, dominant_stall_pct = max(stalls.items(), key=lambda kv: kv[1])
    effective_algo_bw_gbps = profile.effective_algo_bytes / (
        profile.duration_us * 1000.0
    )
    effective_bw_pct = PCT_MAX * effective_algo_bw_gbps / profile.peak_hbm_bw_gbps
    coalescing_eff = min(
        1.0, profile.ideal_sectors_per_request / profile.global_sectors_per_request
    )
    waves, wave_eff = _compute_wave_metrics(
        profile.grid_blocks, profile.num_sms, profile.active_blocks_per_sm
    )
    launch_frac = profile.launch_overhead_us / (
        profile.duration_us + profile.launch_overhead_us
    )
    return _DerivedNCUMetrics(
        dominant_stall=dominant_stall,
        dominant_stall_pct=dominant_stall_pct,
        effective_algo_bw_gbps=effective_algo_bw_gbps,
        effective_bw_pct=effective_bw_pct,
        coalescing_eff=coalescing_eff,
        waves=waves,
        wave_eff=wave_eff,
        launch_frac=launch_frac,
    )


def _build_ncu_evidence(
    profile: NCUProfileSnapshot, derived: _DerivedNCUMetrics
) -> tuple[str, ...]:
    """Format quantitative NCU evidence lines for diagnostic reporting."""
    return (
        f"SOL: Compute={profile.compute_sol_pct:.1f}%, "
        f"Memory={profile.memory_sol_pct:.1f}%, DRAM={profile.dram_sol_pct:.1f}%",
        f"Occupancy: achieved={profile.achieved_occupancy_pct:.1f}% "
        f"(theoretical={profile.theoretical_occupancy_pct:.1f}%), "
        f"regs/thread={profile.regs_per_thread}, "
        f"waves={derived.waves:.2f} (tail_eff={derived.wave_eff * PCT_MAX:.1f}%)",
        f"Dominant stall: {derived.dominant_stall}={derived.dominant_stall_pct:.1f}%",
        f"Coalescing: {profile.global_sectors_per_request:.1f} sectors/req "
        f"(ideal {profile.ideal_sectors_per_request:.1f}, "
        f"eff={derived.coalescing_eff * PCT_MAX:.1f}%), "
        f"effective_algo_bw={derived.effective_algo_bw_gbps:.1f} GB/s "
        f"({derived.effective_bw_pct:.1f}% of {profile.peak_hbm_bw_gbps:.0f} GB/s)",
        f"SMEM: wavefront_ratio={profile.shared_wavefront_ratio:.2f}x, "
        f"bank_conflicts/req={profile.shared_bank_conflicts_per_request:.2f}",
        f"Launch: kernel={profile.duration_us:.2f} us vs "
        f"host_launch={profile.launch_overhead_us:.2f} us "
        f"(overhead_share={derived.launch_frac * PCT_MAX:.1f}%)",
    )


def _latency_bound_optimizations(
    profile: NCUProfileSnapshot, derived: _DerivedNCUMetrics
) -> tuple[str, ...]:
    """Select ranked remediation steps for LATENCY_OCCUPANCY_BOUND profiles."""
    opts: list[str] = []
    if (
        profile.regs_per_thread >= HIGH_REGS_PER_THREAD_THRESHOLD
        or profile.theoretical_occupancy_pct < LOW_OCCUPANCY_THRESHOLD_PCT
    ):
        opts.append(
            "Lower register pressure (smaller tile or maxnreg) to lift occupancy."
        )
    if profile.stall_barrier_pct >= STALL_HIGH_THRESHOLD_PCT:
        opts.append(
            "Balance per-warp work and remove redundant __syncthreads() barriers."
        )
    if derived.wave_eff < LOW_WAVE_EFF_THRESHOLD:
        opts.append(
            "Fix wave quantization tail (shrink tile or enable Split-K/Stream-K)."
        )
    if profile.stall_long_scoreboard_pct >= STALL_HIGH_THRESHOLD_PCT:
        opts.append("Add multi-stage pipelining (cp.async / TMA) to hide DRAM latency.")
    if not opts:
        opts.append("Increase instruction-level parallelism (unroll) and active warps.")
    return tuple(opts)


def _classify_ncu_regime(
    profile: NCUProfileSnapshot, derived: _DerivedNCUMetrics
) -> tuple[BottleneckRegime, tuple[str, ...]]:
    """Run the Nsight Compute bottleneck decision tree."""
    if (
        derived.launch_frac >= LAUNCH_FRAC_THRESHOLD
        and profile.duration_us < LAUNCH_DURATION_US_THRESHOLD
    ):
        return BottleneckRegime.LAUNCH_OVERHEAD_BOUND, (
            "Capture small repeated kernels in a CUDA Graph to amortize host launch.",
            "Fuse adjacent elementwise/norm/activation ops into one Triton kernel.",
            "Raise batch or persistent-CTA work so kernel duration exceeds 20 us.",
        )
    if (
        profile.compute_sol_pct >= COMPUTE_SOL_THRESHOLD_PCT
        and profile.compute_sol_pct >= profile.dram_sol_pct
    ):
        return BottleneckRegime.COMPUTE_SOL_BOUND, (
            "Migrate math to Tensor Cores (BF16/FP16/FP8 MMA) if still on SIMT ALU.",
            "Cut algorithmic FLOPs (FP8 quantization, sparsity, fused approximations).",
            "Check SASS for accidental FP64/SFU (MUFU) ops throttling math pipes.",
        )
    if derived.coalescing_eff < COALESCING_EFF_THRESHOLD and (
        profile.dram_sol_pct >= DRAM_SOL_UNCOAL_THRESHOLD_PCT
        or profile.memory_sol_pct >= MEMORY_SOL_UNCOAL_THRESHOLD_PCT
        or profile.stall_long_scoreboard_pct >= LONG_STALL_UNCOAL_THRESHOLD_PCT
    ):
        return BottleneckRegime.UNCOALESCED_MEMORY_ACCESS, (
            "Reorder thread mapping so adjacent lanes read contiguous 128 B lines.",
            "Use vectorized loads/stores (LDG.128 / float4 / contiguous tl.load).",
            "Stage strided transposes in SMEM before coalesced HBM writeback.",
        )
    if profile.dram_sol_pct >= DRAM_SOL_BOUND_THRESHOLD_PCT or (
        profile.memory_sol_pct >= MEMORY_SOL_BOUND_THRESHOLD_PCT
        and derived.dominant_stall == "stall_long_scoreboard"
        and derived.coalescing_eff >= COALESCING_EFF_THRESHOLD
    ):
        return BottleneckRegime.MEMORY_BANDWIDTH_BOUND, (
            "Fuse producer/consumer ops to eliminate intermediate HBM round-trips.",
            "Improve on-chip reuse (tiling, L2 swizzle / persistent CTA scheduling).",
            "Lower tensor storage precision (FP16/BF16 -> FP8/INT4) to cut HBM bytes.",
        )
    if profile.shared_wavefront_ratio >= SMEM_WAVEFRONT_RATIO_THRESHOLD or (
        profile.shared_bank_conflicts_per_request >= SMEM_BANK_CONFLICT_THRESHOLD
        and (
            profile.stall_mio_throttle_pct >= STALL_HIGH_THRESHOLD_PCT
            or profile.stall_short_scoreboard_pct >= STALL_HIGH_THRESHOLD_PCT
        )
    ):
        return BottleneckRegime.SMEM_BANK_CONFLICT_BOUND, (
            "Apply XOR swizzle or +1/+8 row padding to avoid 32-bank collisions.",
            "Switch scalar LDS.32 to LDS.128/ldmatrix to cut MIO queue pressure.",
            "Interleave independent arithmetic instructions between SMEM loads.",
        )
    return BottleneckRegime.LATENCY_OCCUPANCY_BOUND, _latency_bound_optimizations(
        profile, derived
    )


def diagnose_ncu_profile(profile: NCUProfileSnapshot) -> NCUDiagnosis:
    """Classify a GPU kernel's primary bottleneck from Nsight Compute metrics."""
    _validate_ncu_profile(profile)
    derived = _derive_ncu_metrics(profile)
    regime, optimizations = _classify_ncu_regime(profile, derived)
    evidence = _build_ncu_evidence(profile, derived)
    return NCUDiagnosis(
        kernel_name=profile.kernel_name,
        regime=regime,
        dominant_stall=derived.dominant_stall,
        dominant_stall_pct=derived.dominant_stall_pct,
        effective_algo_bw_gbps=derived.effective_algo_bw_gbps,
        effective_bw_pct_of_peak=derived.effective_bw_pct,
        coalescing_efficiency=derived.coalescing_eff,
        waves_per_sm=derived.waves,
        wave_quantization_efficiency=derived.wave_eff,
        launch_overhead_fraction=derived.launch_frac,
        evidence=evidence,
        ranked_optimizations=optimizations,
    )


def _validate_hardware_spec(hw: HardwareSpec) -> None:
    """Validate GPU hardware specification bounds."""
    if not isinstance(hw, HardwareSpec):
        raise TypeError(f"hw must be HardwareSpec, got {type(hw).__name__}")
    _require_non_empty_str(hw.name, "HardwareSpec.name")
    _require_int(hw.num_sms, "num_sms", min_value=1)
    _require_int(
        hw.max_smem_per_block_bytes,
        "max_smem_per_block_bytes",
        min_value=MIN_HW_MEM_BYTES,
    )
    _require_int(hw.max_regs_per_sm, "max_regs_per_sm", min_value=MIN_HW_REGS_PER_SM)
    _require_int(hw.max_regs_per_thread, "max_regs_per_thread", min_value=1)
    _require_int(hw.max_warps_per_sm, "max_warps_per_sm", min_value=1)
    _require_int(hw.max_blocks_per_sm, "max_blocks_per_sm", min_value=1)
    _require_int(hw.l2_cache_bytes, "l2_cache_bytes", min_value=MIN_HW_MEM_BYTES)
    _require_finite_float(hw.hbm_bw_gbps, "hbm_bw_gbps", strictly_positive=True)
    _require_finite_float(hw.l2_bw_gbps, "l2_bw_gbps", strictly_positive=True)
    _require_finite_float(hw.peak_tflops, "peak_tflops", strictly_positive=True)


def _validate_autotune_config(cfg: AutotuneConfig) -> None:
    """Validate one AutotuneConfig instance, enforcing CUDA per-CTA warp limits."""
    if not isinstance(cfg, AutotuneConfig):
        raise TypeError(f"config must be AutotuneConfig, got {type(cfg).__name__}")
    _require_non_empty_str(cfg.name, "AutotuneConfig.name")
    _require_int(cfg.block_m, "block_m", min_value=1)
    _require_int(cfg.block_n, "block_n", min_value=1)
    _require_int(cfg.block_k, "block_k", min_value=1)
    _require_int(cfg.num_warps, "num_warps", min_value=1, max_value=MAX_WARPS_PER_BLOCK)
    _require_int(cfg.num_stages, "num_stages", min_value=1)
    _require_int(cfg.regs_per_thread_est, "regs_per_thread_est", min_value=1)
    _require_int(cfg.elem_bytes, "elem_bytes", min_value=1)


def _validate_gemm_shape(shape: GemmShape) -> None:
    """Validate positive integer GEMM dimensions."""
    if not isinstance(shape, GemmShape):
        raise TypeError(f"shape must be GemmShape, got {type(shape).__name__}")
    _require_int(shape.m, "m", min_value=1)
    _require_int(shape.n, "n", min_value=1)
    _require_int(shape.k, "k", min_value=1)


def _compute_resource_feasibility(
    cfg: AutotuneConfig, hw: HardwareSpec
) -> tuple[int, int, float, str | None]:
    """Compute SMEM usage, active CTAs/SM, theoretical occupancy, and hard failure."""
    smem_bytes = (
        (cfg.block_m * cfg.block_k + cfg.block_k * cfg.block_n)
        * cfg.elem_bytes
        * cfg.num_stages
    )
    regs_per_block = cfg.num_warps * THREADS_PER_WARP * cfg.regs_per_thread_est
    blocks_by_smem = hw.max_smem_per_block_bytes // smem_bytes
    blocks_by_regs = hw.max_regs_per_sm // regs_per_block
    blocks_by_warps = hw.max_warps_per_sm // cfg.num_warps
    active_blocks = min(
        hw.max_blocks_per_sm, blocks_by_smem, blocks_by_regs, blocks_by_warps
    )
    theo_occ_pct = (
        PCT_MAX * (active_blocks * cfg.num_warps) / hw.max_warps_per_sm
        if active_blocks > 0
        else 0.0
    )

    if smem_bytes > hw.max_smem_per_block_bytes:
        reason = f"exceeds_smem_limit({smem_bytes}B > {hw.max_smem_per_block_bytes}B)"
        return smem_bytes, 0, 0.0, reason
    if cfg.regs_per_thread_est > hw.max_regs_per_thread:
        reason = (
            f"register_spill_risk({cfg.regs_per_thread_est} > {hw.max_regs_per_thread})"
        )
        return smem_bytes, 0, 0.0, reason
    if regs_per_block > hw.max_regs_per_sm or active_blocks == 0:
        reason = (
            f"exceeds_sm_resources(regs_per_block={regs_per_block}, "
            f"warps={cfg.num_warps})"
        )
        return smem_bytes, 0, 0.0, reason
    return smem_bytes, active_blocks, theo_occ_pct, None


def _predict_config_latency_us(
    cfg: AutotuneConfig,
    shape: GemmShape,
    hw: HardwareSpec,
    active_blocks: int,
) -> tuple[float, float, float]:
    """Compute achieved occupancy, unified wave_eff, and smooth predicted latency.

    Uses the exact same wave_eff = G / (ceil(G / (S * A)) * S * A) as NCU diagnosis.
    Achieved occupancy is bounded by min(A, G / S), so small grids never receive
    unearned multi-block occupancy. SM utilization transitions smoothly across
    G = S -> S + 1 (no unphysical cliff) while capturing wave-2 quantization when
    G > S * A.
    """
    grid_m = math.ceil(shape.m / cfg.block_m)
    grid_n = math.ceil(shape.n / cfg.block_n)
    grid_blocks = grid_m * grid_n

    _, wave_eff = _compute_wave_metrics(grid_blocks, hw.num_sms, active_blocks)
    achieved_blocks_per_sm = min(float(active_blocks), grid_blocks / hw.num_sms)
    achieved_occ_pct = (
        PCT_MAX * (achieved_blocks_per_sm * cfg.num_warps) / hw.max_warps_per_sm
    )

    cap_per_wave = hw.num_sms * active_blocks
    if grid_blocks <= hw.num_sms:
        sm_eff = grid_blocks / hw.num_sms
    elif grid_blocks <= cap_per_wave:
        sm_eff = 1.0
    else:
        sm_eff = wave_eff

    total_flops = 2.0 * (grid_m * cfg.block_m) * (grid_n * cfg.block_n) * shape.k
    hbm_bytes = (
        grid_blocks * (cfg.block_m * shape.k + cfg.block_n * shape.k) * cfg.elem_bytes
        + shape.m * shape.n * cfg.elem_bytes
    )
    stage_bonus = min(1.0, STAGE_BONUS_BASE + STAGE_BONUS_STEP * cfg.num_stages)
    occ_factor = min(
        1.0, OCC_FACTOR_BASE + OCC_FACTOR_SPAN * (achieved_occ_pct / OCC_SATURATION_PCT)
    )
    compute_eff = max(MIN_MODEL_EFFICIENCY, sm_eff * stage_bonus * occ_factor)
    mem_eff = max(MIN_MODEL_EFFICIENCY, sm_eff * stage_bonus)

    compute_us = (total_flops / (hw.peak_tflops * 1e6)) / compute_eff
    memory_us = (hbm_bytes / (hw.hbm_bw_gbps * 1e3)) / mem_eff
    pred_us = max(compute_us, memory_us) + FIXED_KERNEL_OVERHEAD_US
    return achieved_occ_pct, wave_eff, pred_us


def _evaluate_single_config(
    cfg: AutotuneConfig,
    shape: GemmShape,
    hw: HardwareSpec,
    seen_keys: set[tuple[int, int, int, int, int, int]],
    feasible_min_tiles: tuple[int, int, int],
) -> PrunedConfigEvaluation:
    """Evaluate resource limits, deduplication, oversized tile waste, and latency."""
    grid_m = math.ceil(shape.m / cfg.block_m)
    grid_n = math.ceil(shape.n / cfg.block_n)
    padded_elems = (grid_m * cfg.block_m) * (grid_n * cfg.block_n)
    padding_waste = 1.0 - (shape.m * shape.n) / padded_elems

    sig = (
        cfg.block_m,
        cfg.block_n,
        cfg.block_k,
        cfg.num_warps,
        cfg.num_stages,
        cfg.elem_bytes,
    )
    smem_bytes, active_blocks, theo_occ_pct, hard_reason = (
        _compute_resource_feasibility(cfg, hw)
    )
    min_bm, min_bn, feasible_count = feasible_min_tiles

    prune_reason: str | None
    if sig in seen_keys:
        prune_reason = "duplicate_config"
    elif hard_reason is not None:
        prune_reason = hard_reason
    elif feasible_count > 1 and (
        (cfg.block_m >= OVERSIZED_TILE_FACTOR * shape.m and cfg.block_m > min_bm)
        or (cfg.block_n >= OVERSIZED_TILE_FACTOR * shape.n and cfg.block_n > min_bn)
    ):
        prune_reason = (
            f"oversized_tile_padding_waste(waste={padding_waste * PCT_MAX:.1f}%)"
        )
    else:
        seen_keys.add(sig)
        prune_reason = None

    if prune_reason is not None:
        return PrunedConfigEvaluation(
            config=cfg,
            kept=False,
            prune_reason=prune_reason,
            smem_bytes=smem_bytes,
            active_blocks_per_sm=active_blocks,
            theoretical_occupancy_pct=theo_occ_pct,
            achieved_occupancy_pct=0.0,
            wave_efficiency=0.0,
            padding_waste_ratio=padding_waste,
            predicted_latency_us=None,
        )

    achieved_occ_pct, wave_eff, pred_us = _predict_config_latency_us(
        cfg, shape, hw, active_blocks
    )
    return PrunedConfigEvaluation(
        config=cfg,
        kept=True,
        prune_reason=None,
        smem_bytes=smem_bytes,
        active_blocks_per_sm=active_blocks,
        theoretical_occupancy_pct=theo_occ_pct,
        achieved_occupancy_pct=achieved_occ_pct,
        wave_efficiency=wave_eff,
        padding_waste_ratio=padding_waste,
        predicted_latency_us=pred_us,
    )


def _latency_or_inf(ev: PrunedConfigEvaluation) -> float:
    """Return predicted latency or +inf without relying on float truthiness."""
    return (
        ev.predicted_latency_us if ev.predicted_latency_us is not None else float("inf")
    )


def prune_and_rank_autotune_configs(
    configs: Sequence[AutotuneConfig],
    shape: GemmShape,
    hw: HardwareSpec,
    *,
    top_k: int = 4,
) -> tuple[PrunedConfigEvaluation, ...]:
    """Prune invalid/wasteful Triton-style configs and rank survivors by perf model."""
    if isinstance(configs, (str, bytes, bytearray)) or not isinstance(
        configs, Sequence
    ):
        raise TypeError(
            "configs must be a Sequence of AutotuneConfig, "
            f"not {type(configs).__name__}"
        )
    if len(configs) == 0:
        raise ValueError("configs must be non-empty")
    _validate_gemm_shape(shape)
    _validate_hardware_spec(hw)
    k_keep = _require_int(top_k, "top_k", min_value=1)
    for cfg in configs:
        _validate_autotune_config(cfg)

    # Compute min tile bounds strictly over resource-feasible configs so we never
    # prune the sole remaining feasible config for a small shape.
    feasible_cfgs = [
        c for c in configs if _compute_resource_feasibility(c, hw)[3] is None
    ]
    if feasible_cfgs:
        feasible_min_tiles = (
            min(c.block_m for c in feasible_cfgs),
            min(c.block_n for c in feasible_cfgs),
            len(feasible_cfgs),
        )
    else:
        feasible_min_tiles = (0, 0, 0)

    seen_keys: set[tuple[int, int, int, int, int, int]] = set()
    preliminary = [
        _evaluate_single_config(cfg, shape, hw, seen_keys, feasible_min_tiles)
        for cfg in configs
    ]

    # Select top-k winners by index so duplicate config names never violate top_k.
    indexed_feasible = [
        (idx, ev)
        for idx, ev in enumerate(preliminary)
        if ev.kept and ev.predicted_latency_us is not None
    ]
    indexed_feasible.sort(key=lambda pair: (_latency_or_inf(pair[1]), pair[0]))
    winner_indices = {idx for idx, _ in indexed_feasible[:k_keep]}

    final_evals: list[PrunedConfigEvaluation] = []
    for idx, ev in enumerate(preliminary):
        if ev.kept and idx not in winner_indices:
            final_evals.append(
                PrunedConfigEvaluation(
                    config=ev.config,
                    kept=False,
                    prune_reason=f"pruned_by_perf_model_top_k(top_k={k_keep})",
                    smem_bytes=ev.smem_bytes,
                    active_blocks_per_sm=ev.active_blocks_per_sm,
                    theoretical_occupancy_pct=ev.theoretical_occupancy_pct,
                    achieved_occupancy_pct=ev.achieved_occupancy_pct,
                    wave_efficiency=ev.wave_efficiency,
                    padding_waste_ratio=ev.padding_waste_ratio,
                    predicted_latency_us=ev.predicted_latency_us,
                )
            )
        else:
            final_evals.append(ev)

    final_evals.sort(
        key=lambda ev: (0 if ev.kept else 1, _latency_or_inf(ev), ev.config.name)
    )
    return tuple(final_evals)


def model_l2_flush_timing_inflation(
    working_set_bytes: int,
    hw: HardwareSpec,
    *,
    kernel_fixed_overhead_us: float = FIXED_KERNEL_OVERHEAD_US,
) -> L2FlushTimingModel:
    """Model how omitting L2 cache flush inflates bandwidth on small tensors."""
    ws = _require_int(working_set_bytes, "working_set_bytes", min_value=1)
    _validate_hardware_spec(hw)
    overhead_us = _require_finite_float(
        kernel_fixed_overhead_us, "kernel_fixed_overhead_us", min_value=0.0
    )

    thrash_bytes = L2_STREAMING_THRASH_MULTIPLIER * hw.l2_cache_bytes
    if ws <= hw.l2_cache_bytes:
        hit_frac = 1.0
    elif float(ws) >= thrash_bytes:
        hit_frac = 0.0
    else:
        hit_frac = (thrash_bytes - ws) / (L2_RAMP_SPAN_MULTIPLIER * hw.l2_cache_bytes)

    cold_time_us = overhead_us + ws / (hw.hbm_bw_gbps * 1000.0)
    warm_time_us = (
        overhead_us
        + (ws * hit_frac) / (hw.l2_bw_gbps * 1000.0)
        + (ws * (1.0 - hit_frac)) / (hw.hbm_bw_gbps * 1000.0)
    )
    cold_bw = ws / (cold_time_us * 1000.0)
    warm_bw = ws / (warm_time_us * 1000.0)
    return L2FlushTimingModel(
        working_set_bytes=ws,
        l2_cache_bytes=hw.l2_cache_bytes,
        l2_hit_fraction_warm=hit_frac,
        cold_l2_time_us=cold_time_us,
        warm_l2_time_us=warm_time_us,
        cold_bw_gbps=cold_bw,
        warm_apparent_bw_gbps=warm_bw,
        bandwidth_inflation_factor=warm_bw / cold_bw,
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
    return (
        NCUProfileSnapshot(
            kernel_name="case1a_rmsnorm_healthy_mem_bound",
            duration_us=42.0,
            launch_overhead_us=5.0,
            compute_sol_pct=18.0,
            memory_sol_pct=86.0,
            dram_sol_pct=84.0,
            achieved_occupancy_pct=78.0,
            theoretical_occupancy_pct=87.5,
            regs_per_thread=40,
            smem_bytes_per_block=8192,
            grid_blocks=4096,
            num_sms=132,
            active_blocks_per_sm=8,
            global_sectors_per_request=4.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=1.0,
            shared_bank_conflicts_per_request=0.0,
            effective_algo_bytes=118_000_000,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=58.0,
            stall_short_scoreboard_pct=5.0,
            stall_math_pipe_throttle_pct=4.0,
            stall_mio_throttle_pct=3.0,
            stall_barrier_pct=4.0,
            stall_wait_pct=8.0,
            stall_not_selected_pct=14.0,
        ),
        NCUProfileSnapshot(
            kernel_name="case1b_transpose_uncoalesced_load",
            duration_us=195.0,
            launch_overhead_us=5.0,
            compute_sol_pct=14.0,
            memory_sol_pct=82.0,
            dram_sol_pct=80.0,
            achieved_occupancy_pct=72.0,
            theoretical_occupancy_pct=75.0,
            regs_per_thread=36,
            smem_bytes_per_block=0,
            grid_blocks=4096,
            num_sms=132,
            active_blocks_per_sm=8,
            global_sectors_per_request=32.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=1.0,
            shared_bank_conflicts_per_request=0.0,
            effective_algo_bytes=67_108_864,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=64.0,
            stall_short_scoreboard_pct=2.0,
            stall_math_pipe_throttle_pct=3.0,
            stall_mio_throttle_pct=4.0,
            stall_barrier_pct=2.0,
            stall_wait_pct=7.0,
            stall_not_selected_pct=12.0,
        ),
        NCUProfileSnapshot(
            kernel_name="case2_high_reg_low_occ_barrier",
            duration_us=118.0,
            launch_overhead_us=5.0,
            compute_sol_pct=32.0,
            memory_sol_pct=30.0,
            dram_sol_pct=28.0,
            achieved_occupancy_pct=25.0,
            theoretical_occupancy_pct=25.0,
            regs_per_thread=128,
            smem_bytes_per_block=98304,
            grid_blocks=150,
            num_sms=132,
            active_blocks_per_sm=1,
            global_sectors_per_request=4.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=1.1,
            shared_bank_conflicts_per_request=0.1,
            effective_algo_bytes=100_000_000,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=18.0,
            stall_short_scoreboard_pct=8.0,
            stall_math_pipe_throttle_pct=6.0,
            stall_mio_throttle_pct=7.0,
            stall_barrier_pct=42.0,
            stall_wait_pct=12.0,
            stall_not_selected_pct=5.0,
        ),
        NCUProfileSnapshot(
            kernel_name="case3_smem_transpose_bank_conflict",
            duration_us=96.0,
            launch_overhead_us=5.0,
            compute_sol_pct=26.0,
            memory_sol_pct=48.0,
            dram_sol_pct=22.0,
            achieved_occupancy_pct=62.5,
            theoretical_occupancy_pct=75.0,
            regs_per_thread=48,
            smem_bytes_per_block=32768,
            grid_blocks=2048,
            num_sms=132,
            active_blocks_per_sm=4,
            global_sectors_per_request=4.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=4.0,
            shared_bank_conflicts_per_request=3.0,
            effective_algo_bytes=67_108_864,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=12.0,
            stall_short_scoreboard_pct=16.0,
            stall_math_pipe_throttle_pct=5.0,
            stall_mio_throttle_pct=45.0,
            stall_barrier_pct=8.0,
            stall_wait_pct=6.0,
            stall_not_selected_pct=6.0,
        ),
        NCUProfileSnapshot(
            kernel_name="case4_gemm_tensorcore_compute_sol",
            duration_us=145.0,
            launch_overhead_us=5.0,
            compute_sol_pct=81.0,
            memory_sol_pct=42.0,
            dram_sol_pct=35.0,
            achieved_occupancy_pct=50.0,
            theoretical_occupancy_pct=50.0,
            regs_per_thread=96,
            smem_bytes_per_block=114688,
            grid_blocks=1056,
            num_sms=132,
            active_blocks_per_sm=2,
            global_sectors_per_request=4.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=1.05,
            shared_bank_conflicts_per_request=0.05,
            effective_algo_bytes=168_000_000,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=12.0,
            stall_short_scoreboard_pct=6.0,
            stall_math_pipe_throttle_pct=55.0,
            stall_mio_throttle_pct=5.0,
            stall_barrier_pct=4.0,
            stall_wait_pct=5.0,
            stall_not_selected_pct=10.0,
        ),
        NCUProfileSnapshot(
            kernel_name="case5_tiny_bias_add_launch_bound",
            duration_us=3.5,
            launch_overhead_us=6.0,
            compute_sol_pct=12.0,
            memory_sol_pct=18.0,
            dram_sol_pct=15.0,
            achieved_occupancy_pct=18.0,
            theoretical_occupancy_pct=100.0,
            regs_per_thread=24,
            smem_bytes_per_block=0,
            grid_blocks=16,
            num_sms=132,
            active_blocks_per_sm=8,
            global_sectors_per_request=4.0,
            ideal_sectors_per_request=4.0,
            shared_wavefront_ratio=1.0,
            shared_bank_conflicts_per_request=0.0,
            effective_algo_bytes=262_144,
            peak_hbm_bw_gbps=3350.0,
            stall_long_scoreboard_pct=35.0,
            stall_short_scoreboard_pct=5.0,
            stall_math_pipe_throttle_pct=5.0,
            stall_mio_throttle_pct=5.0,
            stall_barrier_pct=0.0,
            stall_wait_pct=20.0,
            stall_not_selected_pct=10.0,
        ),
    )


def _format_special_demo(report: TripletVerificationReport) -> SpecialDemoRow:
    """Serialize a TripletVerificationReport into a SpecialDemoRow."""
    return {
        "case_name": report.case_name,
        "naive_baseline_check_passed": report.naive_baseline_check_passed,
        "triplet_gate_passed": report.triplet_gate_passed,
        "cand_vs_ref_max_abs": report.candidate_vs_ref.max_abs_error,
        "cand_vs_ref_max_ulp": report.candidate_vs_ref.max_ulp_distance,
        "cand_vs_ref_rel_l2": round(report.candidate_vs_ref.rel_l2_error, 8),
        "signed_zero_mismatches": report.candidate_vs_ref.signed_zero_mismatch_count,
        "failure_reasons": list(report.failure_reasons),
    }


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run Exercise 1 CPU experiments and return a typed JSON-serializable summary."""
    higham_table = [
        compute_reduction_error_bound(dt, k_len, abs_inner_product=float(k_len))
        for dt in (NumericDType.FP32, NumericDType.FP16, NumericDType.BF16)
        for k_len in (128, 256, 512, 4096)
    ]

    cases = build_adversarial_test_suite(seed=42)
    kernel_modes = (
        _MatmulMode.CLEAN_SPLITK_FP32_ACC,
        _MatmulMode.BUGGY_MISSING_TAIL_MASK,
        _MatmulMode.BUGGY_IGNORE_STRIDE,
        _MatmulMode.BUGGY_BF16_ACCUM,
        _MatmulMode.BUGGY_NAN_SWALLOWING,
    )

    matrix_results: list[AdversarialKernelRow] = []
    for case in cases:
        ref = _matmul_cpu_impl(case, NumericDType.BF16, _MatmulMode.REFERENCE_FP64)
        base = _matmul_cpu_impl(case, NumericDType.BF16, _MatmulMode.PYTORCH_BASELINE)
        for mode in kernel_modes:
            cand = _matmul_cpu_impl(case, NumericDType.BF16, mode)
            opts = VerificationOptions(
                equal_nan=case.equal_nan,
                check_signed_zero=case.check_signed_zero,
                margin_factor=2.0,
                min_cosine_similarity=0.999,
                case_name=case.name,
                kernel_name=mode.value,
            )
            rep = verify_kernel_numerics(cand, ref, base, NumericDType.BF16, opts)
            matrix_results.append(
                {
                    "case_name": rep.case_name,
                    "kernel_name": rep.kernel_name,
                    "triplet_gate_passed": rep.triplet_gate_passed,
                    "naive_baseline_check_passed": rep.naive_baseline_check_passed,
                    "cand_vs_ref_max_abs": round(rep.candidate_vs_ref.max_abs_error, 8),
                    "base_vs_ref_max_abs": round(rep.baseline_vs_ref.max_abs_error, 8),
                    "cand_vs_ref_rel_l2": round(rep.candidate_vs_ref.rel_l2_error, 8),
                    "cand_vs_ref_cos_sim": round(
                        rep.candidate_vs_ref.cosine_similarity, 8
                    ),
                    "cand_vs_ref_max_ulp": rep.candidate_vs_ref.max_ulp_distance,
                    "nan_mismatches": rep.candidate_vs_ref.nan_mismatch_count,
                    "signed_zero_mismatches": (
                        rep.candidate_vs_ref.signed_zero_mismatch_count
                    ),
                    "failure_reasons": list(rep.failure_reasons),
                }
            )

    naive_false_fail = verify_kernel_numerics(
        (1.0078125, 2.0, -4.0, 8.0),
        (1.00390625, 2.0, -4.0, 8.0),
        (1.0, 2.0, -4.0, 8.0),
        NumericDType.BF16,
        VerificationOptions(
            rtol=1e-3,
            atol=1e-5,
            margin_factor=2.0,
            case_name="naive_tight_tol_false_fail_demo",
            kernel_name="clean_splitk_midpoint_round_up",
        ),
    )

    signed_zero_fail = verify_kernel_numerics(
        (0.0, 1.0, -2.0, 0.0),
        (-0.0, 1.0, -2.0, 0.0),
        (-0.0, 1.0, -2.0, 0.0),
        NumericDType.FP32,
        VerificationOptions(
            check_signed_zero=True,
            case_name="signed_zero_sign_loss_demo",
            kernel_name="buggy_neg_zero_flushed_to_pos_zero",
        ),
    )

    higham_rows: list[HighamBoundRow] = [
        {
            "dtype": b.dtype.value,
            "reduction_len": b.reduction_len,
            "unit_roundoff": b.unit_roundoff,
            "ku_product": b.ku_product,
            "gamma_k": round(b.gamma_k, 10) if b.gamma_k is not None else None,
            "bound_diverged": b.bound_diverged,
            "probabilistic_rms_factor": round(b.probabilistic_rms_factor, 10),
            "abs_error_upper_bound": (
                round(b.abs_error_upper_bound, 8)
                if b.abs_error_upper_bound is not None
                else None
            ),
        }
        for b in higham_table
    ]

    return {
        "higham_bounds": higham_rows,
        "adversarial_kernel_matrix": matrix_results,
        "naive_vs_triplet_demo": _format_special_demo(naive_false_fail),
        "signed_zero_gate_demo": _format_special_demo(signed_zero_fail),
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run Exercise 2 NCU diagnosis, Autotune pruning, and L2 flush experiments."""
    hw = default_h100_sxm_spec()
    diagnoses = [diagnose_ncu_profile(p) for p in build_canonical_ncu_cases()]

    candidate_configs = (
        AutotuneConfig("cfg_smem_overflow", 128, 256, 64, 8, 6, 128, 2),
        AutotuneConfig("cfg_reg_spill", 128, 128, 64, 8, 3, 280, 2),
        AutotuneConfig("cfg_sm_reg_limit", 128, 128, 64, 16, 2, 160, 2),
        AutotuneConfig("cfg_oversized_m", 256, 128, 64, 8, 3, 128, 2),
        AutotuneConfig("cfg_balanced_64x128", 64, 128, 64, 4, 4, 96, 2),
        AutotuneConfig("cfg_balanced_64x128_dup", 64, 128, 64, 4, 4, 96, 2),
        AutotuneConfig("cfg_balanced_64x64", 64, 64, 64, 4, 4, 80, 2),
        AutotuneConfig("cfg_small_32x64", 32, 64, 64, 4, 3, 64, 2),
        AutotuneConfig("cfg_wide_64x256", 64, 256, 64, 8, 3, 112, 2),
        AutotuneConfig("cfg_low_stage_64x128", 64, 128, 32, 4, 2, 72, 2),
    )
    pruned = prune_and_rank_autotune_configs(
        candidate_configs, GemmShape(128, 8192, 4096), hw, top_k=3
    )

    l2_sweep_mb = (4, 16, 40, 56, 128, 256)
    l2_models = [
        model_l2_flush_timing_inflation(
            mb * 1024 * 1024, hw, kernel_fixed_overhead_us=FIXED_KERNEL_OVERHEAD_US
        )
        for mb in l2_sweep_mb
    ]

    return {
        "ncu_diagnoses": [
            {
                "kernel_name": d.kernel_name,
                "regime": d.regime.value,
                "dominant_stall": d.dominant_stall,
                "dominant_stall_pct": round(d.dominant_stall_pct, 2),
                "effective_algo_bw_gbps": round(d.effective_algo_bw_gbps, 2),
                "effective_bw_pct_of_peak": round(d.effective_bw_pct_of_peak, 2),
                "coalescing_efficiency": round(d.coalescing_efficiency, 4),
                "waves_per_sm": round(d.waves_per_sm, 4),
                "wave_quantization_efficiency": round(
                    d.wave_quantization_efficiency, 4
                ),
                "launch_overhead_fraction": round(d.launch_overhead_fraction, 4),
                "ranked_optimizations": list(d.ranked_optimizations),
            }
            for d in diagnoses
        ],
        "autotune_pruning_m128_n8192_k4096": [
            {
                "name": ev.config.name,
                "kept": ev.kept,
                "prune_reason": ev.prune_reason,
                "smem_bytes": ev.smem_bytes,
                "active_blocks_per_sm": ev.active_blocks_per_sm,
                "theoretical_occupancy_pct": round(ev.theoretical_occupancy_pct, 2),
                "achieved_occupancy_pct": round(ev.achieved_occupancy_pct, 2),
                "wave_efficiency": round(ev.wave_efficiency, 4),
                "padding_waste_ratio": round(ev.padding_waste_ratio, 4),
                "predicted_latency_us": (
                    round(ev.predicted_latency_us, 3)
                    if ev.predicted_latency_us is not None
                    else None
                ),
            }
            for ev in pruned
        ],
        "l2_flush_inflation_h100": [
            {
                "working_set_mb": m_item.working_set_bytes // (1024 * 1024),
                "l2_hit_fraction_warm": round(m_item.l2_hit_fraction_warm, 4),
                "cold_l2_time_us": round(m_item.cold_l2_time_us, 3),
                "warm_l2_time_us": round(m_item.warm_l2_time_us, 3),
                "cold_bw_gbps": round(m_item.cold_bw_gbps, 2),
                "warm_apparent_bw_gbps": round(m_item.warm_apparent_bw_gbps, 2),
                "bandwidth_inflation_factor": round(
                    m_item.bandwidth_inflation_factor, 4
                ),
            }
            for m_item in l2_models
        ],
    }
