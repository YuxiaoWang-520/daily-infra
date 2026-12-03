"""Reference implementations and CPU experiments for Section 08.07."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

E2M1_TABLE: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E2M1_MAX: float = 6.0
E4M3_MAX: float = 448.0
E8M0_BIAS: int = 127
E8M0_NAN: int = 255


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


def _round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _validate_last_dim_even(x: torch.Tensor, *, multiple: int = 2) -> None:
    if x.ndim < 1 or x.shape[-1] == 0 or x.shape[-1] % multiple != 0:
        raise ValueError(
            f"Last dim must be positive and divisible by {multiple}, got {x.shape}"
        )


def _rtne_e2m1_nibbles(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit E2M1 code indices [0..15] via RTNE + satfinite."""
    xf = x.to(torch.float32)
    abs_x = xf.abs()
    neg = torch.signbit(xf)

    # Exact RTNE boundaries matching TE reference_nvfp4.cast_to_fp4x2
    # and PTX cvt.rn.satfinite.e2m1x2.f32.
    mag = torch.zeros_like(abs_x, dtype=torch.uint8)
    mag.masked_fill_((abs_x > 0.25) & (abs_x < 0.75), 1)
    mag.masked_fill_((abs_x >= 0.75) & (abs_x <= 1.25), 2)
    mag.masked_fill_((abs_x > 1.25) & (abs_x < 1.75), 3)
    mag.masked_fill_((abs_x >= 1.75) & (abs_x <= 2.5), 4)
    mag.masked_fill_((abs_x > 2.5) & (abs_x < 3.5), 5)
    mag.masked_fill_((abs_x >= 3.5) & (abs_x <= 5.0), 6)
    mag.masked_fill_(abs_x > 5.0, 7)
    is_nan = torch.isnan(xf)
    mag.masked_fill_(is_nan, 7)
    sign_bit = (neg & ~is_nan).to(torch.uint8) << 3
    return mag | sign_bit


def _sr_e2m1_values(x: torch.Tensor, rand_u8: torch.Tensor) -> torch.Tensor:
    """Apply TE ptx.cuh stochastic_round_fp4_e2m1 exact grid-step jitter."""
    if rand_u8.shape != x.shape:
        raise ValueError(f"rand_u8 shape {rand_u8.shape} must match x shape {x.shape}")
    xf = x.to(torch.float32)
    u = (rand_u8.to(torch.int32) & 0xFF).to(torch.float32) * (1.0 / 256.0)
    abs_x = xf.abs()
    step = torch.where(abs_x >= 4.0, 2.0, torch.where(abs_x >= 2.0, 1.0, 0.5))
    t = abs_x + u * step
    step_t = torch.where(t >= 4.0, 2.0, torch.where(t >= 2.0, 1.0, 0.5))
    q = torch.clamp(torch.floor(t / step_t) * step_t, max=E2M1_MAX)
    sign = torch.where(torch.isnan(xf), 1.0, torch.where(torch.signbit(xf), -1.0, 1.0))
    return torch.where(torch.isnan(xf), E2M1_MAX, q * sign)


def pack_e2m1_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack pairs of 4-bit E2M1 nibbles along the last dim into uint8 bytes."""
    _validate_last_dim_even(nibbles, multiple=2)
    lo = nibbles[..., ::2] & 0x0F
    hi = (nibbles[..., 1::2] & 0x0F) << 4
    return (lo | hi).to(torch.uint8)


def unpack_e2m1_to_fp32(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 E2M1 pairs back to FP32 values using the 16-entry LUT."""
    lut = torch.tensor(E2M1_TABLE, dtype=torch.float32, device=packed.device)
    lo_idx = (packed & 0x0F).to(torch.long)
    hi_idx = ((packed >> 4) & 0x0F).to(torch.long)
    out = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        dtype=torch.float32,
        device=packed.device,
    )
    out[..., ::2] = lut[lo_idx]
    out[..., 1::2] = lut[hi_idx]
    return out


def e2m1_quantize_dequantize(
    x: torch.Tensor,
    *,
    stochastic_rounding: bool = False,
    rand_u8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to packed E2M1 nibbles (2/byte) and return (packed, deq)."""
    _validate_last_dim_even(x, multiple=2)
    if stochastic_rounding:
        if rand_u8 is None:
            raise ValueError("rand_u8 must be provided when stochastic_rounding=True")
        snapped = _sr_e2m1_values(x, rand_u8)
        nibbles = _rtne_e2m1_nibbles(snapped)
    else:
        nibbles = _rtne_e2m1_nibbles(x)
    packed = pack_e2m1_nibbles(nibbles)
    dequantized = unpack_e2m1_to_fp32(packed)
    return packed, dequantized


def e8m0_to_fp32(scales_e8m0: torch.Tensor) -> torch.Tensor:
    """Decode uint8 E8M0 biased exponents (bias=127, 255=NaN) into FP32."""
    exp_i32 = scales_e8m0.to(torch.int32)
    vals = torch.ldexp(
        torch.ones_like(exp_i32, dtype=torch.float32), exp_i32 - E8M0_BIAS
    )
    return torch.where(exp_i32 == E8M0_NAN, float("nan"), vals)


def _float_to_e8m0(
    block_amax: torch.Tensor,
    *,
    rounding_mode: Literal["round_up", "round_down"],
) -> torch.Tensor:
    """Convert block amax to E8M0 uint8; non-finite amax maps to E8M0_NAN (255)."""
    dequant_scale = (
        block_amax / E2M1_MAX if rounding_mode == "round_up" else block_amax / 4.0
    )
    is_zero = dequant_scale <= 0.0
    is_nonfinite = ~torch.isfinite(dequant_scale)
    safe = torch.where(is_zero | is_nonfinite, 1.0, dequant_scale)
    raw_log2 = torch.log2(safe)
    exp = (
        torch.ceil(raw_log2) if rounding_mode == "round_up" else torch.floor(raw_log2)
    ).to(torch.int32)
    biased = torch.clamp(exp + E8M0_BIAS, min=0, max=254)
    biased = torch.where(is_zero, 0, biased)
    biased = torch.where(is_nonfinite, E8M0_NAN, biased)
    return biased.to(torch.uint8)


def quantize_mxfp4_block32(
    x: torch.Tensor,
    *,
    rounding_mode: Literal["round_up", "round_down"] = "round_up",
) -> MXFP4Result:
    """Quantize a 2D tensor with OCP MXFP4 (block size 32, E8M0 scale)."""
    if x.ndim != 2:
        raise ValueError(
            f"Expected 2D tensor for quantize_mxfp4_block32, got {x.shape}"
        )
    _validate_last_dim_even(x, multiple=32)
    if rounding_mode not in ("round_up", "round_down"):
        raise ValueError(f"Unsupported rounding_mode={rounding_mode!r}")

    rows, cols = x.shape
    num_blocks = cols // 32
    blocks = x.to(torch.float32).reshape(rows, num_blocks, 32)
    block_amax = blocks.abs().amax(dim=-1)
    scales_e8m0 = _float_to_e8m0(block_amax, rounding_mode=rounding_mode)

    scales_fp32 = e8m0_to_fp32(scales_e8m0)
    inv_scales = torch.where(
        (block_amax > 0.0) & torch.isfinite(scales_fp32), 1.0 / scales_fp32, 0.0
    )
    scaled_blocks = (blocks * inv_scales.unsqueeze(-1)).reshape(rows, cols)
    packed, q_e2m1 = e2m1_quantize_dequantize(scaled_blocks)
    dequantized = (
        q_e2m1.reshape(rows, num_blocks, 32) * scales_fp32.unsqueeze(-1)
    ).reshape(rows, cols)
    return MXFP4Result(packed=packed, scales_e8m0=scales_e8m0, dequantized=dequantized)


def _validate_nvfp4_args(
    x: torch.Tensor,
    mode: Literal["standard", "4over6_mse", "4over6_mae"],
    scale_max: float | None,
    use_2d: bool,
    stochastic_rounding: bool,
) -> float:
    if x.ndim != 2:
        raise ValueError(
            f"Expected 2D tensor for quantize_nvfp4_block16, got {x.shape}"
        )
    _validate_last_dim_even(x, multiple=16)
    if use_2d and x.shape[0] % 16 != 0:
        raise ValueError(
            f"2D 16x16 scaling requires rows divisible by 16, got {x.shape[0]}"
        )
    if mode not in ("standard", "4over6_mse", "4over6_mae"):
        raise ValueError(f"Unsupported NVFP4 mode={mode!r}")
    if use_2d and mode != "standard":
        raise ValueError("4over6 mode requires 1x16 row blocks here")
    if mode != "standard" and stochastic_rounding:
        raise ValueError("stochastic_rounding cannot combine with 4over6 here")

    default_max = 256.0 if mode != "standard" else E4M3_MAX
    effective_scale_max = default_max if scale_max is None else float(scale_max)
    if (
        not math.isfinite(effective_scale_max)
        or effective_scale_max <= 0.0
        or effective_scale_max > E4M3_MAX
    ):
        raise ValueError(f"scale_max must be in (0, 448], got {effective_scale_max}")
    return effective_scale_max


def _eval_nvfp4_candidate(
    blocks: torch.Tensor,
    cand_e4m3: torch.Tensor,
    global_decode_scale: float,
    mode: Literal["4over6_mse", "4over6_mae"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, num_blocks, _ = blocks.shape
    cols = num_blocks * 16
    cand_fp32 = cand_e4m3.to(torch.float32) * global_decode_scale
    cand_inv = torch.where(cand_fp32 > 0.0, 1.0 / cand_fp32, 0.0)
    cand_scaled = (blocks * cand_inv.unsqueeze(-1)).reshape(rows, cols)
    cand_packed, cand_q = e2m1_quantize_dequantize(cand_scaled)
    cand_deq = cand_q.reshape(rows, num_blocks, 16) * cand_fp32.unsqueeze(-1)
    diff = cand_deq - blocks
    err = (diff * diff).sum(dim=-1) if mode == "4over6_mse" else diff.abs().sum(dim=-1)
    return cand_packed.reshape(rows, num_blocks, 8), cand_deq, err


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
    effective_scale_max = _validate_nvfp4_args(
        x, mode, scale_max, use_2d, stochastic_rounding
    )
    rows, cols = x.shape
    num_blocks = cols // 16
    xf = x.to(torch.float32)

    global_amax = float(xf.abs().max().item()) if xf.numel() > 0 else 0.0
    if global_amax == 0.0:
        global_encode_scale = 1.0
        global_decode_scale = 1.0
    else:
        global_decode_scale = global_amax / (effective_scale_max * E2M1_MAX)
        global_encode_scale = 1.0 / global_decode_scale

    if use_2d:
        tiles = xf.reshape(rows // 16, 16, num_blocks, 16).permute(0, 2, 1, 3)
        block_amax = tiles.abs().amax(dim=(-2, -1)).repeat_interleave(16, dim=0)
    else:
        block_amax = xf.reshape(rows, num_blocks, 16).abs().amax(dim=-1)

    blocks = xf.reshape(rows, num_blocks, 16)
    base_scale = (block_amax / E2M1_MAX) * global_encode_scale
    map6_e4m3 = torch.clamp(base_scale, min=0.0, max=effective_scale_max).to(
        torch.float8_e4m3fn
    )

    if mode == "standard":
        scales_fp32 = map6_e4m3.to(torch.float32) * global_decode_scale
        inv_scales = torch.where(scales_fp32 > 0.0, 1.0 / scales_fp32, 0.0)
        scaled_blocks = (blocks * inv_scales.unsqueeze(-1)).reshape(rows, cols)
        packed, q_e2m1 = e2m1_quantize_dequantize(
            scaled_blocks,
            stochastic_rounding=stochastic_rounding,
            rand_u8=rand_u8,
        )
        dequantized = (
            q_e2m1.reshape(rows, num_blocks, 16) * scales_fp32.unsqueeze(-1)
        ).reshape(rows, cols)
        return NVFP4Result(
            packed=packed,
            scales_e4m3=map6_e4m3,
            global_decode_scale=global_decode_scale,
            dequantized=dequantized,
        )

    map4_e4m3 = torch.clamp(base_scale * 1.5, min=0.0, max=effective_scale_max).to(
        torch.float8_e4m3fn
    )
    p6, deq6, err6 = _eval_nvfp4_candidate(blocks, map6_e4m3, global_decode_scale, mode)
    p4, deq4, err4 = _eval_nvfp4_candidate(blocks, map4_e4m3, global_decode_scale, mode)
    choose_map4 = err4 < err6
    scales_e4m3 = torch.where(choose_map4, map4_e4m3, map6_e4m3)
    packed = torch.where(choose_map4.unsqueeze(-1), p4, p6).reshape(rows, cols // 2)
    dequantized = torch.where(choose_map4.unsqueeze(-1), deq4, deq6).reshape(rows, cols)
    return NVFP4Result(
        packed=packed,
        scales_e4m3=scales_e4m3,
        global_decode_scale=global_decode_scale,
        dequantized=dequantized,
    )


def hadamard_16x16(seed: int = 0) -> torch.Tensor:
    """Construct normalized 16x16 RHT matrix H = (1/4) * S_16 @ H_16."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.where(torch.randint(0, 2, (16,), generator=gen) == 0, -1.0, 1.0)
    return (signs.unsqueeze(1) * h) / 4.0


def apply_tiled_rht(x: torch.Tensor, h_16: torch.Tensor) -> torch.Tensor:
    """Apply tiled 16x16 orthogonal Hadamard transform along the last dimension."""
    _validate_last_dim_even(x, multiple=16)
    if h_16.shape != (16, 16):
        raise ValueError(f"Expected 16x16 Hadamard matrix, got {h_16.shape}")
    orig_shape = x.shape
    h_aligned = h_16.to(dtype=torch.float32, device=x.device)
    return (x.to(torch.float32).reshape(-1, 16) @ h_aligned).reshape(orig_shape)


def swizzle_scales_128x4(scales_2d: torch.Tensor) -> torch.Tensor:
    """Pad and swizzle 2D scales [M, K_s] into [M//128, K_s//4, 32, 4, 4]."""
    if scales_2d.ndim != 2 or scales_2d.shape[0] == 0 or scales_2d.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D scale tensor, got {scales_2d.shape}")
    rows, cols = scales_2d.shape
    pad_m = _round_up(rows, 128) - rows
    pad_k = _round_up(cols, 4) - cols
    padded = torch.nn.functional.pad(scales_2d, (0, pad_k, 0, pad_m))
    rep_m = padded.shape[0] // 128
    rep_k = padded.shape[1] // 4
    return padded.reshape(rep_m, 4, 32, rep_k, 4).permute(0, 3, 2, 1, 4).contiguous()


def unswizzle_scales_128x4(
    swizzled: torch.Tensor,
    orig_rows: int,
    orig_scale_cols: int,
) -> torch.Tensor:
    """Inverse-permute 5D swizzled scales back to [orig_rows, orig_scale_cols]."""
    if swizzled.ndim != 5 or swizzled.shape[2:] != (32, 4, 4):
        raise ValueError(
            f"Expected 5D shape [REP_M, REP_K, 32, 4, 4], got {swizzled.shape}"
        )
    if orig_rows <= 0 or orig_scale_cols <= 0:
        raise ValueError("orig_rows and orig_scale_cols must be positive")
    rep_m, rep_k = swizzled.shape[0], swizzled.shape[1]
    padded = swizzled.permute(0, 3, 2, 1, 4).reshape(rep_m * 128, rep_k * 4)
    if orig_rows > padded.shape[0] or orig_scale_cols > padded.shape[1]:
        raise ValueError("orig shape exceeds swizzled padded capacity")
    return padded[:orig_rows, :orig_scale_cols].contiguous()


def vllm_swizzled_sf_byte_offset(
    row_idx: int, k_scale_idx: int, num_k_tiles: int
) -> int:
    """Bitwise offset from vLLM nvfp4_utils.cuh::cvt_quant_to_fp4_get_sf_out_offset."""
    m_tile_idx = row_idx >> 7
    outer_m_idx = row_idx & 31
    inner_m_idx = (row_idx >> 5) & 3
    k_tile_idx = k_scale_idx >> 2
    inner_k_idx = k_scale_idx & 3
    return (
        ((m_tile_idx * num_k_tiles + k_tile_idx) << 9)
        | (outer_m_idx << 4)
        | (inner_m_idx << 2)
        | inner_k_idx
    )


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
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError("M, N, K must be positive")
    if (
        not math.isfinite(peak_tflops)
        or peak_tflops <= 0.0
        or not math.isfinite(hbm_bw_gb_s)
        or hbm_bw_gb_s <= 0.0
    ):
        raise ValueError("peak_tflops and hbm_bw_gb_s must be finite and positive")

    specs: dict[str, tuple[int, int | None]] = {
        "bf16": (16, None),
        "fp8": (8, None),
        "mxfp8": (8, 32),
        "mxfp4": (4, 32),
        "nvfp4": (4, 16),
    }
    if format_name not in specs:
        raise ValueError(f"Unsupported format_name={format_name!r}")
    data_bits, vec_size = specs[format_name]

    if format_name in ("mxfp4", "nvfp4", "mxfp8") and K % 32 != 0:
        raise ValueError(f"{format_name} requires K divisible by 32, got K={K}")

    eff_bits = float(data_bits) if vec_size is None else data_bits + 8.0 / vec_size
    a_bytes = (M * K * data_bits) // 8
    b_bytes = (N * K * data_bits) // 8

    if vec_size is None:
        a_scale_bytes = 0
        b_scale_bytes = 0
    else:
        scale_cols = K // vec_size
        padded_scale_cols = _round_up(scale_cols, 4)
        a_scale_bytes = _round_up(M, 128) * padded_scale_cols
        b_scale_bytes = _round_up(N, 128) * padded_scale_cols

    c_bytes = M * N * 2  # BF16 output
    total_hbm_bytes = a_bytes + a_scale_bytes + b_bytes + b_scale_bytes + c_bytes
    flops = 2 * M * N * K
    ai = flops / total_hbm_bytes
    ridge_point = (peak_tflops * 1e12) / (hbm_bw_gb_s * 1e9)

    bytes_per_elem = eff_bits / 8.0
    denom_coeff = 2.0 * N * K - ridge_point * (K * bytes_per_elem + 2.0 * N)
    m_crossover = (
        (ridge_point * N * K * bytes_per_elem) / denom_coeff
        if denom_coeff > 0
        else float("inf")
    )

    return FP4RooflineLedger(
        format_name=format_name,
        effective_bits_per_elem=eff_bits,
        a_bytes=a_bytes,
        a_scale_bytes=a_scale_bytes,
        b_bytes=b_bytes,
        b_scale_bytes=b_scale_bytes,
        c_bytes=c_bytes,
        total_hbm_bytes=total_hbm_bytes,
        flops=flops,
        arithmetic_intensity=ai,
        ridge_point=ridge_point,
        m_crossover=m_crossover,
        is_compute_bound=ai >= ridge_point,
    )


def _rel_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(target.to(torch.float32)).item())
    if denom == 0.0:
        return 0.0
    diff = pred.to(torch.float32) - target.to(torch.float32)
    return float((torch.linalg.vector_norm(diff) / denom).item())


def run_all_experiments() -> dict[str, Any]:
    """Run all Section 08.07 CPU experiments and return deterministic metrics."""
    torch.manual_seed(20261203)

    # Exp 1A: E2M1 RTNE ties & E8M0 vs E4M3 scale waste on concrete block amax=6.3
    rtne_probe = torch.tensor(
        [0.25, 0.5, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32
    )
    _, rtne_deq = e2m1_quantize_dequantize(rtne_probe)

    block_32 = torch.linspace(-2.0, 2.0, 32, dtype=torch.float32)
    block_32[0] = 6.3
    block_32[1] = -6.1
    block_32 = block_32.unsqueeze(0)
    mx_up = quantize_mxfp4_block32(block_32, rounding_mode="round_up")
    nv_std = quantize_nvfp4_block16(block_32, mode="standard")

    # Exp 1B: 1D vs 2D weight symmetry, RHT outlier mitigation, and SR bias
    w_mat = torch.randn(64, 64, dtype=torch.float32) * 0.8
    w_mat[0, :16] += 4.5
    nv_w_1d = quantize_nvfp4_block16(w_mat, use_2d=False)
    nv_wt_1d = quantize_nvfp4_block16(w_mat.T.contiguous(), use_2d=False)
    nv_w_2d = quantize_nvfp4_block16(w_mat, use_2d=True)
    nv_wt_2d = quantize_nvfp4_block16(w_mat.T.contiguous(), use_2d=True)

    # RHT Scenario A: Global spike 60000.0 causing E4M3 scale underflow on normal rows
    x_global = torch.randn(64, 64, dtype=torch.float32) * 0.1
    x_global[0, 0] = 60000.0
    qx_global_no = quantize_nvfp4_block16(x_global).dequantized
    h16 = hadamard_16x16(seed=42)
    x_global_rht = apply_tiled_rht(x_global, h16)
    qx_global_rht = apply_tiled_rht(
        quantize_nvfp4_block16(x_global_rht).dequantized, h16.T
    )

    # RHT Scenario B: Block-level outlier (20.0 per block) vs normal entries ~N(0, 0.5)
    x_blk = torch.randn(64, 64, dtype=torch.float32) * 0.5
    x_blk[:, ::16] = 20.0
    x_blk_rht = apply_tiled_rht(x_blk, h16)
    qx_blk_no = quantize_nvfp4_block16(x_blk).dequantized
    qx_blk_rht = apply_tiled_rht(quantize_nvfp4_block16(x_blk_rht).dequantized, h16.T)
    normal_mask = torch.ones_like(x_blk, dtype=torch.bool)
    normal_mask[:, ::16] = False
    zeroed_no_rht = float((qx_blk_no[normal_mask] == 0.0).float().mean().item())
    zeroed_with_rht = float((qx_blk_rht[normal_mask] == 0.0).float().mean().item())
    crest_before = float((x_blk.abs().max() / x_blk.pow(2).mean().sqrt()).item())
    crest_after = float((x_blk_rht.abs().max() / x_blk_rht.pow(2).mean().sqrt()).item())

    # Stochastic rounding bias: 2000 trials of small gradient 0.12 (< 0.25 RTNE cutoff)
    grad_small = torch.full((1, 2000), 0.12, dtype=torch.float32)
    _, grad_rtne = e2m1_quantize_dequantize(grad_small, stochastic_rounding=False)
    gen_sr = torch.Generator(device="cpu").manual_seed(77)
    rand_u8 = torch.randint(
        0, 256, grad_small.shape, dtype=torch.int32, generator=gen_sr
    ).to(torch.uint8)
    _, grad_sr = e2m1_quantize_dequantize(
        grad_small, stochastic_rounding=True, rand_u8=rand_u8
    )

    # Exp 1C: Four Over Six (4/6) on near-maximal block values [3.6, 5.9]
    gen_46 = torch.Generator(device="cpu").manual_seed(123)
    near_max = torch.empty((64, 64), dtype=torch.float32).uniform_(
        3.6, 5.9, generator=gen_46
    )
    signs_46 = torch.where(
        torch.randint(0, 2, (64, 64), generator=gen_46) == 0, -1.0, 1.0
    )
    near_max = near_max * signs_46
    nv_std_46 = quantize_nvfp4_block16(near_max, mode="standard", scale_max=256.0)
    nv_4over6 = quantize_nvfp4_block16(near_max, mode="4over6_mse", scale_max=256.0)

    # Exp 2A: Swizzle equivalence between Triton 5D permute and vLLM bitwise offset
    rows_sw, cols_sw = 130, 6
    orig_scales = torch.arange(rows_sw * cols_sw, dtype=torch.int32).reshape(
        rows_sw, cols_sw
    )
    swizzled = swizzle_scales_128x4(orig_scales)
    swizzled_flat = swizzled.reshape(-1)
    num_k_tiles = _round_up(cols_sw, 4) // 4
    mismatches = 0
    for r in range(rows_sw):
        for c in range(cols_sw):
            off = vllm_swizzled_sf_byte_offset(r, c, num_k_tiles)
            if int(swizzled_flat[off].item()) != int(orig_scales[r, c].item()):
                mismatches += 1
    roundtrip = unswizzle_scales_128x4(swizzled, rows_sw, cols_sw)
    roundtrip_ok = bool(torch.equal(orig_scales, roundtrip))

    # Exp 2B: Roofline ledger on illustrative Blackwell B200-class spec
    roofline_cases: dict[str, Any] = {}
    for m_val in (1, 16, 128, 512, 2048):
        roofline_cases[f"M={m_val}"] = {
            "bf16": asdict(
                compute_fp4_roofline_ledger(
                    m_val, 4096, 4096, "bf16", peak_tflops=2250.0, hbm_bw_gb_s=8000.0
                )
            ),
            "fp8": asdict(
                compute_fp4_roofline_ledger(
                    m_val, 4096, 4096, "fp8", peak_tflops=4500.0, hbm_bw_gb_s=8000.0
                )
            ),
            "mxfp4": asdict(
                compute_fp4_roofline_ledger(
                    m_val, 4096, 4096, "mxfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
                )
            ),
            "nvfp4": asdict(
                compute_fp4_roofline_ledger(
                    m_val, 4096, 4096, "nvfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
                )
            ),
        }

    return {
        "exp1a_e2m1_e8m0_vs_e4m3": {
            "rtne_probe_inputs": rtne_probe.tolist(),
            "rtne_probe_outputs": rtne_deq.tolist(),
            "block32_amax": float(block_32.abs().max().item()),
            "mxfp4_e8m0_scale": float(e8m0_to_fp32(mx_up.scales_e8m0)[0, 0].item()),
            "mxfp4_rel_l2": _rel_l2(mx_up.dequantized, block_32),
            "nvfp4_e4m3_eff_scales": (
                nv_std.scales_e4m3.to(torch.float32) * nv_std.global_decode_scale
            )[0].tolist(),
            "nvfp4_rel_l2": _rel_l2(nv_std.dequantized, block_32),
        },
        "exp1b_training_stability": {
            "weight_1d_w_vs_wt_rel_l2": _rel_l2(
                nv_w_1d.dequantized, nv_wt_1d.dequantized.T
            ),
            "weight_2d_w_vs_wt_rel_l2": _rel_l2(
                nv_w_2d.dequantized, nv_wt_2d.dequantized.T
            ),
            "global_spike_amax_before": float(x_global.abs().max().item()),
            "global_spike_amax_after": float(x_global_rht.abs().max().item()),
            "normal_rows_rel_l2_no_rht": _rel_l2(qx_global_no[1:], x_global[1:]),
            "normal_rows_rel_l2_with_rht": _rel_l2(qx_global_rht[1:], x_global[1:]),
            "crest_factor_before_rht": crest_before,
            "crest_factor_after_rht": crest_after,
            "normal_entries_zeroed_no_rht": zeroed_no_rht,
            "normal_entries_zeroed_with_rht": zeroed_with_rht,
            "sr_true_mean": 0.12,
            "sr_rtne_mean": float(grad_rtne.mean().item()),
            "sr_stochastic_mean": float(grad_sr.mean().item()),
        },
        "exp1c_4over6": {
            "std_mse": float(((nv_std_46.dequantized - near_max) ** 2).mean().item()),
            "four_over_six_mse": float(
                ((nv_4over6.dequantized - near_max) ** 2).mean().item()
            ),
            "std_rel_l2": _rel_l2(nv_std_46.dequantized, near_max),
            "four_over_six_rel_l2": _rel_l2(nv_4over6.dequantized, near_max),
        },
        "exp2a_swizzle": {
            "orig_shape": [rows_sw, cols_sw],
            "swizzled_shape": list(swizzled.shape),
            "vllm_triton_mismatches": mismatches,
            "roundtrip_exact": roundtrip_ok,
        },
        "exp2b_roofline": roofline_cases,
    }
