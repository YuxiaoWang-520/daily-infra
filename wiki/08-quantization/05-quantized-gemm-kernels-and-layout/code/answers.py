"""Reference implementations for Section 08.05 (quantized GEMM layout & Roofline)."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

INTERLEAVE_PACK_ORDER: tuple[int, ...] = (0, 2, 4, 6, 1, 3, 5, 7)
INTERLEAVE_UNDO_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

FP16_MAGIC_1024_BITS: int = 0x6400
FP16_MAGIC_1032_BITS: int = 0x6408
FP16_ONE_SIXTEENTH_BITS: int = 0x2C00
FP16_NEG_64_BITS: int = 0xD400
FP16_NEG_72_BITS: int = 0xD480
FP16_OVERFLOW_THRESHOLD: float = 65520.0

# PTX lop3.b32 immediate truth table: (0xF0 & 0xCC) | 0xAA == 0xEA -> (a & b) | c
LOP3_LUT_A_AND_B_OR_C: int = (0xF0 & 0xCC) | 0xAA

BOTTOM_MASK_32: int = 0x000F000F
TOP_MASK_32: int = 0x00F000F0
MAGIC_1024_PAIR_32: int = 0x64006400

BYTES_PER_MIB: float = float(1024 * 1024)
MARLIN_TILE_K: int = 16
MARLIN_TILE_N: int = 64
MARLIN_TC_OFFSETS: tuple[int, ...] = (0, 1, 8, 9)


def _check_strict_int(value: int, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def _check_finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value}")
    return fval


def _check_positive_finite(value: float, name: str) -> float:
    fval = _check_finite_real(value, name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return fval


@dataclass(frozen=True)
class HardwareSpec:
    """Published peak hardware parameters for analytical Roofline modeling."""

    name: str
    hbm_bandwidth_gb_s: float
    fp16_peak_tflops: float
    fp8_peak_tflops: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("HardwareSpec.name must be non-empty")
        _check_positive_finite(self.hbm_bandwidth_gb_s, "hbm_bandwidth_gb_s")
        _check_positive_finite(self.fp16_peak_tflops, "fp16_peak_tflops")
        if self.fp8_peak_tflops is not None:
            _check_positive_finite(self.fp8_peak_tflops, "fp8_peak_tflops")


@dataclass(frozen=True)
class DequantOverheadSpec:
    """Analytical register-level dequantization overhead model for fused W4A16."""

    tile_m: int = 64
    dequant_throughput_gweights_s: float = 12000.0
    unhidden_dequant_fraction: float = 0.25
    tc_efficiency_ratio: float = 0.90

    def __post_init__(self) -> None:
        if (
            isinstance(self.tile_m, bool)
            or not isinstance(self.tile_m, int)
            or self.tile_m <= 0
        ):
            raise ValueError("tile_m must be a positive integer")
        _check_positive_finite(
            self.dequant_throughput_gweights_s, "dequant_throughput_gweights_s"
        )
        unhidden = _check_finite_real(
            self.unhidden_dequant_fraction, "unhidden_dequant_fraction"
        )
        if not (0.0 <= unhidden <= 1.0):
            raise ValueError("unhidden_dequant_fraction must be within [0.0, 1.0]")
        tc_eff = _check_finite_real(self.tc_efficiency_ratio, "tc_efficiency_ratio")
        if not (0.0 < tc_eff <= 1.0):
            raise ValueError("tc_efficiency_ratio must be within (0.0, 1.0]")


@dataclass(frozen=True)
class GemmWorkload:
    """Dimensions and quantization metadata for Y[M, N] = X[M, K] @ W[K, N]."""

    m: int
    n: int
    k: int
    group_size: int = 128
    has_zero_point: bool = False
    zp_bits: int = 4
    fp8_block_size: int = 128

    def __post_init__(self) -> None:
        for field_name, val in (
            ("m", self.m),
            ("n", self.n),
            ("k", self.k),
            ("fp8_block_size", self.fp8_block_size),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if isinstance(self.group_size, bool) or not isinstance(self.group_size, int):
            raise ValueError("group_size must be an integer")
        if self.group_size != -1 and (
            self.group_size <= 0 or self.k % self.group_size != 0
        ):
            raise ValueError(
                "group_size must be -1 (per-channel) or a positive divisor of k"
            )
        if self.zp_bits not in (4, 16):
            raise ValueError("zp_bits must be 4 (packed INT4 zp) or 16 (FP16 zp)")


@dataclass(frozen=True)
class SchemeMetrics:
    """Analytical HBM traffic, arithmetic intensity, and Roofline latency summary."""

    scheme: str
    m: int
    flops: int
    hbm_bytes: int
    hbm_mib: float
    arithmetic_intensity: float
    mem_time_us: float
    compute_time_us: float
    dequant_extra_us: float
    total_time_us: float
    bottleneck: str


H100_SXM5_SPEC = HardwareSpec(
    name="NVIDIA H100 SXM5 80GB (published dense spec)",
    hbm_bandwidth_gb_s=3350.0,
    fp16_peak_tflops=989.0,
    fp8_peak_tflops=1979.0,
)

A100_SXM4_SPEC = HardwareSpec(
    name="NVIDIA A100 SXM4 80GB (published dense spec)",
    hbm_bandwidth_gb_s=2039.0,
    fp16_peak_tflops=312.0,
    fp8_peak_tflops=None,
)


def pack_int4_uint32(values: Sequence[int], *, interleaved: bool = False) -> int:
    """Pack 8 unsigned 4-bit integers into one uint32 word."""
    if len(values) != 8:
        raise ValueError(f"Expected exactly 8 4-bit integers, got {len(values)}")
    validated = [
        _check_strict_int(v, f"values[{i}]", 0, 15) for i, v in enumerate(values)
    ]
    order = INTERLEAVE_PACK_ORDER if interleaved else tuple(range(8))
    word = 0
    for nibble_idx, logical_idx in enumerate(order):
        word |= validated[logical_idx] << (nibble_idx * 4)
    return word


def unpack_int4_uint32(word: int, *, interleaved: bool = False) -> tuple[int, ...]:
    """Unpack one uint32 word into 8 logical unsigned 4-bit integers (w0..w7)."""
    checked = _check_strict_int(word, "word", 0, 0xFFFFFFFF)
    nibbles = [(checked >> (i * 4)) & 0xF for i in range(8)]
    if not interleaved:
        return tuple(nibbles)
    return tuple(nibbles[idx] for idx in INTERLEAVE_UNDO_ORDER)


def decode_ieee754_fp16_bits(bits: int) -> float:
    """Decode a 16-bit unsigned integer as an IEEE-754 binary16 floating-point value."""
    checked = _check_strict_int(bits, "bits", 0, 0xFFFF)
    sign = -1.0 if ((checked >> 15) & 1) else 1.0
    exp_bits = (checked >> 10) & 0x1F
    mant_bits = checked & 0x03FF
    if exp_bits == 0:
        if mant_bits == 0:
            return math.copysign(0.0, sign)
        return sign * (2.0**-14) * (mant_bits / 1024.0)
    if exp_bits == 0x1F:
        if mant_bits == 0:
            return math.copysign(math.inf, sign)
        return math.nan
    return sign * (2.0 ** (exp_bits - 15)) * (1.0 + mant_bits / 1024.0)


def _round_to_fp16(value: float) -> float:
    """Round a Python float to IEEE-754 binary16 round-to-nearest-even."""
    if math.isfinite(value) and abs(value) >= FP16_OVERFLOW_THRESHOLD:
        return math.copysign(math.inf, value)
    return float(struct.unpack("<e", struct.pack("<e", value))[0])


def lop3_b32(a: int, b: int, c: int, imm_lut: int = LOP3_LUT_A_AND_B_OR_C) -> int:
    """Simulate PTX lop3.b32 (3-input truth table) on 32-bit unsigned integers."""
    ua = _check_strict_int(a, "a", 0, 0xFFFFFFFF)
    ub = _check_strict_int(b, "b", 0, 0xFFFFFFFF)
    uc = _check_strict_int(c, "c", 0, 0xFFFFFFFF)
    lut = _check_strict_int(imm_lut, "imm_lut", 0, 0xFF)
    result = 0
    for bit_pos in range(32):
        idx = (
            (((ua >> bit_pos) & 1) << 2)
            | (((ub >> bit_pos) & 1) << 1)
            | ((uc >> bit_pos) & 1)
        )
        if (lut >> idx) & 1:
            result |= 1 << bit_pos
    return result


def dequant_nibble_fp16_trick(
    q: int, *, signed_k_u4b8: bool = False
) -> tuple[int, float]:
    """Convert 4-bit q in [0, 15] via (0x6400 | q) - 1024.0 (or - 1032.0)."""
    checked_q = _check_strict_int(q, "q", 0, 15)
    injected_bits = FP16_MAGIC_1024_BITS | checked_q
    injected_val = decode_ieee754_fp16_bits(injected_bits)
    sub_bits = FP16_MAGIC_1032_BITS if signed_k_u4b8 else FP16_MAGIC_1024_BITS
    sub_val = decode_ieee754_fp16_bits(sub_bits)
    return injected_bits, _round_to_fp16(injected_val - sub_val)


def _half2_sub(pair_bits: int, sub_scalar_bits: int) -> tuple[float, float]:
    lo = decode_ieee754_fp16_bits(pair_bits & 0xFFFF)
    hi = decode_ieee754_fp16_bits((pair_bits >> 16) & 0xFFFF)
    sub_val = decode_ieee754_fp16_bits(sub_scalar_bits)
    return _round_to_fp16(lo - sub_val), _round_to_fp16(hi - sub_val)


def _half2_fma(
    pair_bits: int,
    mul_scalar_bits: int,
    add_scalar_bits: int,
) -> tuple[float, float]:
    lo = decode_ieee754_fp16_bits(pair_bits & 0xFFFF)
    hi = decode_ieee754_fp16_bits((pair_bits >> 16) & 0xFFFF)
    mul_val = decode_ieee754_fp16_bits(mul_scalar_bits)
    add_val = decode_ieee754_fp16_bits(add_scalar_bits)
    return (
        _round_to_fp16(lo * mul_val + add_val),
        _round_to_fp16(hi * mul_val + add_val),
    )


def dequant_interleaved_uint32_fp16(
    word: int,
    *,
    signed_k_u4b8: bool = False,
) -> tuple[float, ...]:
    """Simulate the 9-instruction AWQ/Marlin lop3 + sub/fma uint32->8xFP16 sequence.

    Mirrors vLLM `csrc/quantization/awq/dequantize.cuh::dequantize_s4_to_fp16x2`
    and `csrc/quantization/marlin/dequant.h::dequant<half2, kU4B8/kU4, false>`.
    """
    i4s = _check_strict_int(word, "word", 0, 0xFFFFFFFF)
    top_i4s = (i4s >> 8) & 0xFFFFFFFF

    h0 = lop3_b32(i4s, BOTTOM_MASK_32, MAGIC_1024_PAIR_32, LOP3_LUT_A_AND_B_OR_C)
    h1 = lop3_b32(i4s, TOP_MASK_32, MAGIC_1024_PAIR_32, LOP3_LUT_A_AND_B_OR_C)
    h2 = lop3_b32(top_i4s, BOTTOM_MASK_32, MAGIC_1024_PAIR_32, LOP3_LUT_A_AND_B_OR_C)
    h3 = lop3_b32(top_i4s, TOP_MASK_32, MAGIC_1024_PAIR_32, LOP3_LUT_A_AND_B_OR_C)

    sub_bits = FP16_MAGIC_1032_BITS if signed_k_u4b8 else FP16_MAGIC_1024_BITS
    add_bits = FP16_NEG_72_BITS if signed_k_u4b8 else FP16_NEG_64_BITS

    w0, w1 = _half2_sub(h0, sub_bits)
    w2, w3 = _half2_fma(h1, FP16_ONE_SIXTEENTH_BITS, add_bits)
    w4, w5 = _half2_sub(h2, sub_bits)
    w6, w7 = _half2_fma(h3, FP16_ONE_SIXTEENTH_BITS, add_bits)
    return (w0, w1, w2, w3, w4, w5, w6, w7)


def repack_marlin_tile_16x64(weights_16x64: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Repack a logical 16x64 INT4 tile into 128 uint32 words matching Marlin's layout.

    Mirrors vLLM `csrc/quantization/marlin/awq_marlin_repack.cu:L89-L142`:
    4 warps x 32 lanes each pack 8 weights (2 columns x 4 K-rows of m16n8k16)
    in `{0, 2, 4, 6, 1, 3, 5, 7}` order into `out[th_id * 4 + warp_id]`.
    """
    if len(weights_16x64) != MARLIN_TILE_K:
        raise ValueError(f"Expected {MARLIN_TILE_K} rows, got {len(weights_16x64)}")
    grid: list[list[int]] = []
    for r, row in enumerate(weights_16x64):
        if len(row) != MARLIN_TILE_N:
            raise ValueError(f"Row {r} expected {MARLIN_TILE_N} cols, got {len(row)}")
        grid.append(
            [
                _check_strict_int(v, f"weights[{r}][{c}]", 0, 15)
                for c, v in enumerate(row)
            ]
        )

    out = [0] * (32 * 4)
    for warp_id in range(4):
        for th_id in range(32):
            tc_col = th_id // 4
            tc_row = (th_id % 4) * 2
            cur_n = warp_id * 16 + tc_col
            vals = [0] * 8
            for i, offset in enumerate(MARLIN_TC_OFFSETS):
                k_row = tc_row + offset
                vals[i] = grid[k_row][cur_n]
                vals[4 + i] = grid[k_row][cur_n + 8]
            out[th_id * 4 + warp_id] = pack_int4_uint32(vals, interleaved=True)
    return tuple(out)


def simulate_marlin_tile_matmul_16x64(
    a_rows_m_x_16: Sequence[Sequence[float]],
    repacked_tile_128: Sequence[int],
    scales_64: Sequence[float],
    *,
    signed_k_u4b8: bool = True,
) -> list[list[float]]:
    """Simulate Marlin register dequant + m16n8k16 accumulation on a 16x64 tile."""
    if len(repacked_tile_128) != 128:
        raise ValueError(f"Expected 128 uint32 words, got {len(repacked_tile_128)}")
    if len(scales_64) != MARLIN_TILE_N:
        raise ValueError(f"Expected {MARLIN_TILE_N} scales, got {len(scales_64)}")
    m = len(a_rows_m_x_16)
    if m == 0:
        raise ValueError("a_rows_m_x_16 must have at least 1 row")

    scales_fp16 = [
        _round_to_fp16(_check_finite_real(s, f"scales_64[{c}]"))
        for c, s in enumerate(scales_64)
    ]
    a_fp16: list[list[float]] = []
    for r, row in enumerate(a_rows_m_x_16):
        if len(row) != MARLIN_TILE_K:
            raise ValueError(
                f"Activation row {r} expected length {MARLIN_TILE_K}, got {len(row)}"
            )
        a_fp16.append(
            [
                _round_to_fp16(_check_finite_real(val, f"a_rows[{r}][{c}]"))
                for c, val in enumerate(row)
            ]
        )

    acc = [[0.0] * MARLIN_TILE_N for _ in range(m)]
    for th_id in range(32):
        tc_col = th_id // 4
        tc_row = (th_id % 4) * 2
        # One thread loads 4 consecutive uint32 words (= 128-bit int4) for j = 0..3.
        for j in range(4):
            word = repacked_tile_128[th_id * 4 + j]
            deq = dequant_interleaved_uint32_fp16(word, signed_k_u4b8=signed_k_u4b8)
            col0 = j * 16 + tc_col
            col1 = col0 + 8
            s0 = scales_fp16[col0]
            s1 = scales_fp16[col1]
            for m_idx in range(m):
                a_row = a_fp16[m_idx]
                for i, offset in enumerate(MARLIN_TC_OFFSETS):
                    a_val = a_row[tc_row + offset]
                    w0 = _round_to_fp16(deq[i] * s0)
                    w1 = _round_to_fp16(deq[4 + i] * s1)
                    acc[m_idx][col0] += a_val * w0
                    acc[m_idx][col1] += a_val * w1
    return acc


def _quantized_weight_and_meta_bytes(workload: GemmWorkload) -> int:
    """Compute exact bytes of INT4 weights, FP16 scales, and optional zero-points."""
    num_weights = workload.k * workload.n
    if num_weights % 2 != 0:
        raise ValueError("k * n must be even for 4-bit weight packing")
    weight_bytes = num_weights // 2
    num_groups = 1 if workload.group_size == -1 else workload.k // workload.group_size
    scale_bytes = num_groups * workload.n * 2
    zp_bytes = 0
    if workload.has_zero_point:
        if workload.zp_bits == 4:
            if (num_groups * workload.n) % 2 != 0:
                raise ValueError(
                    "num_groups * n must be even for 4-bit zero-point packing"
                )
            zp_bytes = (num_groups * workload.n) // 2
        else:
            zp_bytes = num_groups * workload.n * 2
    return weight_bytes + scale_bytes + zp_bytes


def _classify_bottleneck(mem_time_us: float, compute_time_us: float) -> str:
    if math.isclose(mem_time_us, compute_time_us, rel_tol=1e-9):
        return "balanced"
    if mem_time_us > compute_time_us:
        return "memory_bound"
    return "compute_bound"


def _build_metrics(
    scheme: str,
    m: int,
    flops: int,
    hbm_bytes: int,
    hbm_bw_bytes_s: float,
    compute_time_us: float,
    dequant_extra_us: float,
    *,
    total_time_us_override: float | None = None,
) -> SchemeMetrics:
    mem_time_us = (hbm_bytes / hbm_bw_bytes_s) * 1e6
    total_time_us = (
        max(mem_time_us, compute_time_us)
        if total_time_us_override is None
        else total_time_us_override
    )
    return SchemeMetrics(
        scheme=scheme,
        m=m,
        flops=flops,
        hbm_bytes=hbm_bytes,
        hbm_mib=hbm_bytes / BYTES_PER_MIB,
        arithmetic_intensity=flops / hbm_bytes,
        mem_time_us=mem_time_us,
        compute_time_us=compute_time_us,
        dequant_extra_us=dequant_extra_us,
        total_time_us=total_time_us,
        bottleneck=_classify_bottleneck(mem_time_us, compute_time_us),
    )


def _eval_fp16_baseline(
    workload: GemmWorkload,
    flops: int,
    hbm_bw_bytes_s: float,
    fp16_mma_us: float,
) -> SchemeMetrics:
    m, n, k = workload.m, workload.n, workload.k
    fp16_bytes = (m * k + k * n + m * n) * 2
    return _build_metrics(
        "fp16_baseline", m, flops, fp16_bytes, hbm_bw_bytes_s, fp16_mma_us, 0.0
    )


def _eval_naive_two_kernel_w4a16(
    workload: GemmWorkload,
    dq: DequantOverheadSpec,
    flops: int,
    hbm_bw_bytes_s: float,
    fp16_mma_us: float,
    w_int4_meta_bytes: int,
) -> SchemeMetrics:
    # Kernel 1: read INT4 + scales/zp, write full FP16 W_deq to HBM
    # Kernel 2: read X + W_deq (FP16) from HBM, run FP16 GEMM, write Y
    m, n, k = workload.m, workload.n, workload.k
    w_fp16_bytes = k * n * 2
    naive_k1_bytes = w_int4_meta_bytes + w_fp16_bytes
    naive_k2_bytes = (m * k + k * n + m * n) * 2
    naive_k1_deq_us = ((k * n) / (dq.dequant_throughput_gweights_s * 1e9)) * 1e6
    naive_k1_time_us = max((naive_k1_bytes / hbm_bw_bytes_s) * 1e6, naive_k1_deq_us)
    naive_k2_time_us = max((naive_k2_bytes / hbm_bw_bytes_s) * 1e6, fp16_mma_us)
    return _build_metrics(
        "naive_two_kernel_w4a16",
        m,
        flops,
        naive_k1_bytes + naive_k2_bytes,
        hbm_bw_bytes_s,
        naive_k1_deq_us + fp16_mma_us,
        naive_k1_deq_us,
        total_time_us_override=naive_k1_time_us + naive_k2_time_us,
    )


def _eval_fused_w4a16(
    workload: GemmWorkload,
    dq: DequantOverheadSpec,
    flops: int,
    hbm_bw_bytes_s: float,
    fp16_mma_us: float,
    w_int4_meta_bytes: int,
) -> SchemeMetrics:
    # Zero intermediate FP16 weight write/read; weights dequantized once per M-tile.
    # Partition dequant work into disjoint overlap-eligible and serial-unhidden parts
    # so fused_comp_us <= fused_mma_us + deq_work_us always holds.
    m, n, k = workload.m, workload.n, workload.k
    fused_bytes = (m * k + m * n) * 2 + w_int4_meta_bytes
    num_m_tiles = math.ceil(m / dq.tile_m)
    deq_work_us = (
        (num_m_tiles * k * n) / (dq.dequant_throughput_gweights_s * 1e9)
    ) * 1e6
    fused_mma_us = fp16_mma_us / dq.tc_efficiency_ratio
    hidden_deq_us = (1.0 - dq.unhidden_dequant_fraction) * deq_work_us
    dequant_extra_us = dq.unhidden_dequant_fraction * deq_work_us
    fused_comp_us = max(fused_mma_us, hidden_deq_us) + dequant_extra_us
    return _build_metrics(
        "fused_w4a16",
        m,
        flops,
        fused_bytes,
        hbm_bw_bytes_s,
        fused_comp_us,
        dequant_extra_us,
    )


def _eval_fp8_w8a8(
    workload: GemmWorkload,
    flops: int,
    hbm_bw_bytes_s: float,
    fp8_peak_tflops: float,
) -> SchemeMetrics:
    m, n, k = workload.m, workload.n, workload.k
    blk = workload.fp8_block_size
    if k % blk != 0 or n % blk != 0:
        raise ValueError("fp8_block_size must evenly divide both k and n")
    fp8_flops_s = fp8_peak_tflops * 1e12
    x_fp8_bytes = m * k
    x_scale_bytes = m * (k // blk) * 4
    w_fp8_bytes = k * n
    w_scale_bytes = (k // blk) * (n // blk) * 4
    y_fp16_bytes = m * n * 2
    fp8_bytes = x_fp8_bytes + x_scale_bytes + w_fp8_bytes + w_scale_bytes + y_fp16_bytes
    fp8_comp_us = (flops / fp8_flops_s) * 1e6
    return _build_metrics(
        "fp8_w8a8", m, flops, fp8_bytes, hbm_bw_bytes_s, fp8_comp_us, 0.0
    )


def evaluate_gemm_schemes(
    workload: GemmWorkload,
    hw: HardwareSpec,
    dequant: DequantOverheadSpec | None = None,
) -> dict[str, SchemeMetrics]:
    """Compare HBM bytes and Roofline latency for FP16, W4A16, and FP8 GEMM."""
    dq = DequantOverheadSpec() if dequant is None else dequant
    flops = 2 * workload.m * workload.n * workload.k
    hbm_bw_bytes_s = hw.hbm_bandwidth_gb_s * 1e9
    fp16_mma_us = (flops / (hw.fp16_peak_tflops * 1e12)) * 1e6
    w_int4_meta_bytes = _quantized_weight_and_meta_bytes(workload)

    results: dict[str, SchemeMetrics] = {
        "fp16_baseline": _eval_fp16_baseline(
            workload, flops, hbm_bw_bytes_s, fp16_mma_us
        ),
        "naive_two_kernel_w4a16": _eval_naive_two_kernel_w4a16(
            workload, dq, flops, hbm_bw_bytes_s, fp16_mma_us, w_int4_meta_bytes
        ),
        "fused_w4a16": _eval_fused_w4a16(
            workload, dq, flops, hbm_bw_bytes_s, fp16_mma_us, w_int4_meta_bytes
        ),
    }
    if hw.fp8_peak_tflops is not None:
        results["fp8_w8a8"] = _eval_fp8_w8a8(
            workload, flops, hbm_bw_bytes_s, hw.fp8_peak_tflops
        )
    return results


def find_crossover_batch_sizes(
    n: int,
    k: int,
    hw: HardwareSpec,
    dequant: DequantOverheadSpec | None = None,
    *,
    group_size: int = 128,
    has_zero_point: bool = False,
    max_m: int = 512,
) -> dict[str, int | None]:
    """Find smallest integer M in [1, max_m] where FP16 or FP8 overtakes fused W4A16."""
    _check_strict_int(max_m, "max_m", 1, 1_000_000)
    fp16_overtakes: int | None = None
    fp8_overtakes: int | None = None
    fused_compute_bound_from: int | None = None

    for m in range(1, max_m + 1):
        metrics = evaluate_gemm_schemes(
            GemmWorkload(
                m=m, n=n, k=k, group_size=group_size, has_zero_point=has_zero_point
            ),
            hw,
            dequant,
        )
        fused = metrics["fused_w4a16"]
        fp16 = metrics["fp16_baseline"]
        if fused_compute_bound_from is None and fused.bottleneck == "compute_bound":
            fused_compute_bound_from = m
        if fp16_overtakes is None and fp16.total_time_us < fused.total_time_us:
            fp16_overtakes = m
        if (
            "fp8_w8a8" in metrics
            and fp8_overtakes is None
            and metrics["fp8_w8a8"].total_time_us < fused.total_time_us
        ):
            fp8_overtakes = m

    return {
        "fused_compute_bound_from_m": fused_compute_bound_from,
        "fp16_overtakes_fused_w4a16_at_m": fp16_overtakes,
        "fp8_overtakes_fused_w4a16_at_m": fp8_overtakes,
    }
