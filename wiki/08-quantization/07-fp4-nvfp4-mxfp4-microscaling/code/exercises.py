"""Starter interfaces for Section 08.07 FP4 (NVFP4 / MXFP4) exercises."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

E2M1_POSITIVE_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX: float = 6.0
E4M3_MAX: float = 448.0


@dataclass(frozen=True)
class MXFP4Result:
    """Packed MXFP4 tensor, E8M0 block scales, and dequantized FP32 values."""

    packed: torch.Tensor
    scales_e8m0: torch.Tensor
    dequantized: torch.Tensor


@dataclass(frozen=True)
class NVFP4Result:
    """Packed NVFP4 tensor, E4M3 scales, FP32 global scale, and dequantized tensor."""

    packed: torch.Tensor
    scales_e4m3: torch.Tensor
    global_decode_scale: float
    dequantized: torch.Tensor


@dataclass(frozen=True)
class FP4RooflineLedger:
    """Memory footprint, effective bitwidth, Roofline AI, and M* crossover."""

    format_name: str
    effective_bits_per_elem: float
    a_bytes: int
    a_scale_bytes: int
    b_bytes: int
    b_scale_bytes: int
    c_bytes: int
    total_hbm_bytes: int
    flops: int
    arithmetic_intensity: float
    ridge_point: float
    m_crossover: float
    is_compute_bound: bool


def e2m1_quantize_dequantize(
    x: torch.Tensor,
    *,
    stochastic_rounding: bool = False,
    rand_u8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to packed E2M1 nibbles (2/byte) and return (packed, deq)."""
    raise NotImplementedError(
        "Implement E2M1 RTNE / stochastic rounding and nibble packing."
    )


def quantize_mxfp4_block32(
    x: torch.Tensor,
    *,
    rounding_mode: Literal["round_up", "round_down"] = "round_up",
) -> MXFP4Result:
    """Quantize a 2D tensor with OCP MXFP4 (block size 32, E8M0 scale)."""
    raise NotImplementedError("Implement MXFP4 block-32 E8M0 quantization.")


def quantize_nvfp4_block16(
    x: torch.Tensor,
    *,
    mode: Literal["standard", "4over6_mse", "4over6_mae"] = "standard",
    scale_max: float | None = None,
    use_2d: bool = False,
    stochastic_rounding: bool = False,
    rand_u8: torch.Tensor | None = None,
) -> NVFP4Result:
    """Quantize a 2D tensor with NVFP4 hierarchical scaling (FP32 + E4M3)."""
    raise NotImplementedError("Implement NVFP4 1D/2D/4over6/SR quantization.")


def hadamard_16x16(seed: int = 0) -> torch.Tensor:
    """Construct normalized 16x16 RHT matrix H = (1/4) * S_16 @ H_16."""
    raise NotImplementedError("Implement normalized 16x16 RHT matrix.")


def swizzle_scales_128x4(scales_2d: torch.Tensor) -> torch.Tensor:
    """Pad and swizzle 2D scales [M, K_s] into [M//128, K_s//4, 32, 4, 4]."""
    raise NotImplementedError("Implement 5D 128x4 Blackwell scale swizzling.")


def unswizzle_scales_128x4(
    swizzled: torch.Tensor,
    orig_rows: int,
    orig_scale_cols: int,
) -> torch.Tensor:
    """Inverse-permute 5D swizzled scales back to [orig_rows, orig_scale_cols]."""
    raise NotImplementedError("Implement 5D 128x4 scale unswizzling.")


def compute_fp4_roofline_ledger(
    M: int,
    N: int,
    K: int,
    format_name: Literal["bf16", "fp8", "mxfp8", "mxfp4", "nvfp4"],
    *,
    peak_tflops: float,
    hbm_bw_gb_s: float,
) -> FP4RooflineLedger:
    """Compute HBM traffic, effective bitwidth, Roofline AI, and M* crossover."""
    raise NotImplementedError("Implement Blackwell FP4/FP8/BF16 GEMM Roofline ledger.")
