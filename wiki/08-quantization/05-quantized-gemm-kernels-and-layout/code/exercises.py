"""Starter contracts for Section 08.05 exercises (quantized GEMM layout & Roofline)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

INTERLEAVE_PACK_ORDER: tuple[int, ...] = (0, 2, 4, 6, 1, 3, 5, 7)
INTERLEAVE_UNDO_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

FP16_MAGIC_1024_BITS: int = 0x6400
FP16_MAGIC_1032_BITS: int = 0x6408
FP16_ONE_SIXTEENTH_BITS: int = 0x2C00
FP16_NEG_64_BITS: int = 0xD400
FP16_NEG_72_BITS: int = 0xD480
LOP3_LUT_A_AND_B_OR_C: int = (0xF0 & 0xCC) | 0xAA


@dataclass(frozen=True)
class HardwareSpec:
    """Published peak hardware parameters for analytical Roofline modeling."""

    name: str
    hbm_bandwidth_gb_s: float
    fp16_peak_tflops: float
    fp8_peak_tflops: float | None = None


@dataclass(frozen=True)
class DequantOverheadSpec:
    """Analytical register-level dequantization overhead model for fused W4A16."""

    tile_m: int = 64
    dequant_throughput_gweights_s: float = 12000.0
    unhidden_dequant_fraction: float = 0.25
    tc_efficiency_ratio: float = 0.90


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


def pack_int4_uint32(values: Sequence[int], *, interleaved: bool = False) -> int:
    """Pack 8 unsigned 4-bit integers into one uint32 word."""
    raise NotImplementedError(
        "Implement 8xINT4 uint32 packing for sequential & interleaved order."
    )


def unpack_int4_uint32(word: int, *, interleaved: bool = False) -> tuple[int, ...]:
    """Unpack one uint32 word into 8 logical unsigned 4-bit integers (w0..w7)."""
    raise NotImplementedError("Implement 8xINT4 uint32 unpacking.")


def decode_ieee754_fp16_bits(bits: int) -> float:
    """Decode a 16-bit unsigned integer as an IEEE-754 binary16 floating-point value."""
    raise NotImplementedError("Implement pure-bit IEEE-754 binary16 decoding.")


def dequant_nibble_fp16_trick(
    q: int, *, signed_k_u4b8: bool = False
) -> tuple[int, float]:
    """Convert 4-bit q in [0, 15] via (0x6400 | q) - 1024.0 (or - 1032.0)."""
    raise NotImplementedError(
        "Implement IEEE-754 FP16 mantissa-injection dequantization."
    )


def dequant_interleaved_uint32_fp16(
    word: int,
    *,
    signed_k_u4b8: bool = False,
) -> tuple[float, ...]:
    """Simulate the 9-instruction AWQ/Marlin lop3 + sub/fma uint32->8xFP16 sequence."""
    raise NotImplementedError("Implement interleaved uint32 fast FP16 dequantization.")


def evaluate_gemm_schemes(
    workload: GemmWorkload,
    hw: HardwareSpec,
    dequant: DequantOverheadSpec | None = None,
) -> dict[str, SchemeMetrics]:
    """Compare HBM bytes and Roofline latency for FP16, W4A16, and FP8 GEMM."""
    raise NotImplementedError(
        "Implement analytical HBM traffic and Roofline latency comparator."
    )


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
    raise NotImplementedError(
        "Implement batch-size crossover search across M in [1, max_m]."
    )
