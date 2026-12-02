"""Reference solutions for Section 08.01 quantization exercises.

Implements uniform affine and symmetric quantization across per-tensor,
per-channel, and per-group granularities, exact effective bit-width accounting,
clipping-vs-rounding error decomposition and range calibration, and
integer-domain affine matrix multiplication with zero-point cross-terms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

Granularity = Literal["per_tensor", "per_channel", "per_group"]
CalibrationMethod = Literal["minmax", "percentile", "mse_grid"]
DEFAULT_EPS = float(torch.finfo(torch.float32).eps)
MIN_NORMAL_F32 = float(torch.finfo(torch.float32).tiny)
MIN_BITS = 2
MAX_BITS = 16
MAX_EXACT_F32_INT = 1 << 24
MAX_SAFE_ZP_INT = (1 << 53) - 1
VALID_INT_DTYPES = frozenset(
    {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
)


@dataclass(frozen=True)
class QuantParams:
    """Uniform quantization parameters for per-tensor, per-channel, or per-group."""

    scale: torch.Tensor
    zero_point: torch.Tensor
    quant_min: int
    quant_max: int
    granularity: Granularity
    symmetric: bool
    axis: int | None
    group_size: int | None
    include_zero: bool = True


@dataclass(frozen=True)
class EffectiveBitwidthReport:
    """Exact effective bits-per-weight including scale and zero-point metadata."""

    weight_bits: int
    scale_bits: int
    zero_point_bits: int
    group_size: int
    metadata_bits_per_weight: float
    effective_bits_per_weight: float
    compression_ratio_vs_fp16: float


@dataclass(frozen=True)
class QuantizationErrorReport:
    """Exact decomposition of total quantization MSE into rounding and clipping.

    ``alpha`` and ``beta`` record the requested candidate clipping bounds, while
    ``step_size`` reflects the effective grid step after any ``include_zero``
    expansion or symmetric folding.
    """

    total_mse: float
    rounding_mse: float
    clipping_mse: float
    in_range_rounding_mse: float
    clipped_fraction: float
    max_abs_error: float
    theoretical_rounding_var: float
    step_size: float
    alpha: float
    beta: float


@dataclass(frozen=True)
class IntegerMatmulReport:
    """Result and term-by-term decomposition of integer-domain affine matmul."""

    output_float: torch.Tensor
    raw_int_dot: torch.Tensor
    weight_sum_term: torch.Tensor
    activation_sum_term: torch.Tensor
    constant_term: torch.Tensor
    has_data_dependent_cross_term: bool


def _validate_bits(bits: int) -> None:
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError(f"bits must be an int, got {type(bits).__name__}")
    if not (MIN_BITS <= bits <= MAX_BITS):
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {bits}")


def _validate_eps(eps: float) -> None:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be a float, got {type(eps).__name__}")
    if not math.isfinite(eps) or eps < MIN_NORMAL_F32:
        raise ValueError(
            f"eps must be finite and >= float32 tiny ({MIN_NORMAL_F32}), got {eps}"
        )


def _validate_non_empty_finite(x: torch.Tensor, name: str = "x") -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.is_complex() or x.dtype == torch.bool:
        raise TypeError(f"{name} must be a real numeric tensor, not dtype={x.dtype}")
    if x.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    xf = x.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(xf).all().item()):
        raise ValueError(
            f"{name} must contain only finite float32-representable values"
        )
    return xf


def _validate_int_tensor(q: torch.Tensor, name: str = "q") -> None:
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(q).__name__}")
    if q.dtype not in VALID_INT_DTYPES:
        allowed = sorted(str(d) for d in VALID_INT_DTYPES)
        raise TypeError(
            f"{name} must have an integer dtype in {allowed}, got dtype={q.dtype}"
        )
    if q.numel() == 0:
        raise ValueError(f"{name} must be non-empty")


def _normalize_axis(axis: int, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"axis must be an int, got {type(axis).__name__}")
    if ndim == 0:
        raise ValueError("axis-based quantization requires tensor with ndim >= 1")
    norm = axis + ndim if axis < 0 else axis
    if not (0 <= norm < ndim):
        raise ValueError(f"axis {axis} out of range for tensor with ndim={ndim}")
    return norm


def _quant_bounds(
    bits: int, symmetric: bool, restricted_symmetric: bool
) -> tuple[int, int]:
    _validate_bits(bits)
    if symmetric:
        half = 1 << (bits - 1)
        quant_min = -(half - 1) if restricted_symmetric else -half
        quant_max = half - 1
    else:
        quant_min = 0
        quant_max = (1 << bits) - 1
    return quant_min, quant_max


def _check_positive_normal_scale(scale: torch.Tensor) -> None:
    if bool((scale <= 0).any().item()) or not bool(torch.isfinite(scale).all().item()):
        raise ValueError("scale must be finite and strictly positive in float32")
    inv_scale = torch.tensor(1.0, dtype=torch.float32, device=scale.device) / scale
    if not bool(torch.isfinite(inv_scale).all().item()):
        raise ValueError("scale is subnormal and overflows 1.0 / scale in float32")


def _qparams_from_minmax(
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    *,
    quant_min: int,
    quant_max: int,
    symmetric: bool,
    include_zero: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (scale, zero_point) in float64 before safely casting to float32/int64."""
    _validate_eps(eps)
    min_f64 = min_val.to(dtype=torch.float64)
    max_f64 = max_val.to(dtype=torch.float64)
    if bool((min_f64 > max_f64).any().item()):
        raise ValueError("min_val cannot exceed max_val")

    if include_zero:
        zeros = torch.zeros_like(min_f64)
        min_f64 = torch.minimum(min_f64, zeros)
        max_f64 = torch.maximum(max_f64, zeros)

    min_f32 = min_f64.to(dtype=torch.float32)
    max_f32 = max_f64.to(dtype=torch.float32)
    eps_f32 = torch.tensor(eps, dtype=torch.float32, device=min_f64.device)
    qrange = float(quant_max - quant_min)

    if symmetric:
        max_abs_f32 = torch.maximum(min_f32.abs(), max_f32.abs())
        scale = torch.maximum(max_abs_f32 / (qrange / 2.0), eps_f32)
        _check_positive_normal_scale(scale)
        zero_point = torch.zeros(
            min_f64.shape, dtype=torch.int64, device=min_f64.device
        )
        return scale, zero_point

    span_f32 = max_f32 - min_f32
    scale_f64_fallback = ((max_f64 - min_f64) / qrange).to(dtype=torch.float32)
    scale_raw = torch.where(
        torch.isfinite(span_f32), span_f32 / qrange, scale_f64_fallback
    )
    scale = torch.maximum(scale_raw, eps_f32)
    _check_positive_normal_scale(scale)

    if include_zero:
        ratio = (min_f32 / scale).to(dtype=torch.float64)
        zp_f64 = float(quant_min) - torch.round(ratio)
        zp_f64 = torch.clamp(zp_f64, float(quant_min), float(quant_max))
        return scale, zp_f64.to(dtype=torch.int64)

    zp_f64 = float(quant_min) - torch.round(min_f64 / scale.to(dtype=torch.float64))
    if not bool(torch.isfinite(zp_f64).all().item()) or bool(
        (zp_f64.abs() > float(MAX_SAFE_ZP_INT)).any().item()
    ):
        raise ValueError(
            "unclamped zero_point exceeds exact float64 integer range (+/-2^53 - 1)"
        )
    return scale, zp_f64.to(dtype=torch.int64)


def _compute_per_tensor_qparams(
    xf: torch.Tensor,
    quant_min: int,
    quant_max: int,
    *,
    symmetric: bool,
    group_size: int | None,
    include_zero: bool,
    eps: float,
) -> QuantParams:
    if group_size is not None:
        raise ValueError("group_size must be None when granularity='per_tensor'")
    min_val, max_val = torch.aminmax(xf)
    scale, zp = _qparams_from_minmax(
        min_val.reshape(1),
        max_val.reshape(1),
        quant_min=quant_min,
        quant_max=quant_max,
        symmetric=symmetric,
        include_zero=include_zero,
        eps=eps,
    )
    return QuantParams(
        scale=scale,
        zero_point=zp,
        quant_min=quant_min,
        quant_max=quant_max,
        granularity="per_tensor",
        symmetric=symmetric,
        axis=None,
        group_size=None,
        include_zero=include_zero,
    )


def _compute_per_channel_qparams(
    xf: torch.Tensor,
    quant_min: int,
    quant_max: int,
    *,
    symmetric: bool,
    axis: int,
    group_size: int | None,
    include_zero: bool,
    eps: float,
) -> QuantParams:
    if group_size is not None:
        raise ValueError("group_size must be None when granularity='per_channel'")
    norm_axis = _normalize_axis(axis, xf.ndim)
    moved = xf.movedim(norm_axis, 0).reshape(xf.shape[norm_axis], -1)
    min_val, max_val = torch.aminmax(moved, dim=1)
    scale, zp = _qparams_from_minmax(
        min_val,
        max_val,
        quant_min=quant_min,
        quant_max=quant_max,
        symmetric=symmetric,
        include_zero=include_zero,
        eps=eps,
    )
    return QuantParams(
        scale=scale,
        zero_point=zp,
        quant_min=quant_min,
        quant_max=quant_max,
        granularity="per_channel",
        symmetric=symmetric,
        axis=norm_axis,
        group_size=None,
        include_zero=include_zero,
    )


def _compute_per_group_qparams(
    xf: torch.Tensor,
    quant_min: int,
    quant_max: int,
    *,
    symmetric: bool,
    axis: int,
    group_size: int | None,
    include_zero: bool,
    eps: float,
) -> QuantParams:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size <= 0
    ):
        raise ValueError(
            f"group_size must be a positive int for per_group, got {group_size!r}"
        )
    norm_axis = _normalize_axis(axis, xf.ndim)
    dim_len = xf.shape[norm_axis]
    if dim_len % group_size != 0:
        raise ValueError(
            f"Dimension {norm_axis} of length {dim_len} is not divisible by "
            f"group_size={group_size}"
        )
    num_groups = dim_len // group_size
    grouped_shape = (
        *xf.shape[:norm_axis],
        num_groups,
        group_size,
        *xf.shape[norm_axis + 1 :],
    )
    min_val, max_val = torch.aminmax(xf.reshape(grouped_shape), dim=norm_axis + 1)
    scale, zp = _qparams_from_minmax(
        min_val,
        max_val,
        quant_min=quant_min,
        quant_max=quant_max,
        symmetric=symmetric,
        include_zero=include_zero,
        eps=eps,
    )
    return QuantParams(
        scale=scale,
        zero_point=zp,
        quant_min=quant_min,
        quant_max=quant_max,
        granularity="per_group",
        symmetric=symmetric,
        axis=norm_axis,
        group_size=group_size,
        include_zero=include_zero,
    )


def compute_qparams(
    x: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
    granularity: Granularity = "per_tensor",
    axis: int = 0,
    group_size: int | None = None,
    restricted_symmetric: bool = True,
    include_zero: bool = True,
    eps: float = DEFAULT_EPS,
) -> QuantParams:
    """Compute uniform quantization parameters matching PyTorch observer semantics."""
    xf = _validate_non_empty_finite(x, "x")
    quant_min, quant_max = _quant_bounds(bits, symmetric, restricted_symmetric)

    if granularity == "per_tensor":
        return _compute_per_tensor_qparams(
            xf,
            quant_min,
            quant_max,
            symmetric=symmetric,
            group_size=group_size,
            include_zero=include_zero,
            eps=eps,
        )
    if granularity == "per_channel":
        return _compute_per_channel_qparams(
            xf,
            quant_min,
            quant_max,
            symmetric=symmetric,
            axis=axis,
            group_size=group_size,
            include_zero=include_zero,
            eps=eps,
        )
    if granularity == "per_group":
        return _compute_per_group_qparams(
            xf,
            quant_min,
            quant_max,
            symmetric=symmetric,
            axis=axis,
            group_size=group_size,
            include_zero=include_zero,
            eps=eps,
        )
    raise ValueError(f"Unsupported granularity: {granularity!r}")


def _validate_qparams_values(
    params: QuantParams, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(params.scale, torch.Tensor) or not isinstance(
        params.zero_point, torch.Tensor
    ):
        raise TypeError("params.scale and params.zero_point must be torch.Tensors")
    if params.scale.is_complex() or params.scale.dtype == torch.bool:
        raise TypeError(f"params.scale must be real numeric, got {params.scale.dtype}")
    _validate_int_tensor(params.zero_point, "params.zero_point")
    if params.quant_min > params.quant_max:
        raise ValueError(
            f"quant_min ({params.quant_min}) must be <= quant_max ({params.quant_max})"
        )

    scale = params.scale.to(device=device, dtype=torch.float32)
    zp = params.zero_point.to(device=device, dtype=torch.int64)
    _check_positive_normal_scale(scale)

    if params.include_zero and bool(
        ((zp < params.quant_min) | (zp > params.quant_max)).any().item()
    ):
        raise ValueError(
            "params.zero_point must lie within [quant_min, quant_max] "
            "when include_zero=True"
        )
    return scale, zp


def _broadcast_per_channel(
    x_shape: tuple[int, ...],
    scale: torch.Tensor,
    zp: torch.Tensor,
    axis: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if axis is None:
        raise ValueError("per_channel QuantParams requires axis")
    norm_axis = _normalize_axis(axis, len(x_shape))
    expected_len = x_shape[norm_axis]
    if scale.ndim != 1 or scale.numel() != expected_len or zp.shape != scale.shape:
        raise ValueError(
            f"per_channel qparams shape {tuple(scale.shape)} does not match "
            f"axis {norm_axis} size {expected_len}"
        )
    view_shape = [1] * len(x_shape)
    view_shape[norm_axis] = expected_len
    return scale.reshape(view_shape), zp.reshape(view_shape)


def _broadcast_per_group(
    x_shape: tuple[int, ...],
    scale: torch.Tensor,
    zp: torch.Tensor,
    axis: int | None,
    group_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if axis is None or group_size is None or group_size <= 0:
        raise ValueError(
            "per_group QuantParams requires valid axis and positive group_size"
        )
    norm_axis = _normalize_axis(axis, len(x_shape))
    dim_len = x_shape[norm_axis]
    if dim_len % group_size != 0:
        raise ValueError(
            f"Dimension {norm_axis} length {dim_len} not divisible by "
            f"group_size={group_size}"
        )
    expected_shape = (
        *x_shape[:norm_axis],
        dim_len // group_size,
        *x_shape[norm_axis + 1 :],
    )
    if tuple(scale.shape) != expected_shape or tuple(zp.shape) != expected_shape:
        raise ValueError(
            f"per_group qparams shape {tuple(scale.shape)} does not match "
            f"expected {expected_shape}"
        )
    return (
        scale.repeat_interleave(group_size, dim=norm_axis),
        zp.repeat_interleave(group_size, dim=norm_axis),
    )


def _broadcast_qparams(
    x_shape: tuple[int, ...],
    params: QuantParams,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and expand scale and zero_point to match ``x_shape``."""
    scale, zp = _validate_qparams_values(params, device)
    if params.granularity == "per_tensor":
        if scale.numel() != 1 or zp.numel() != 1:
            raise ValueError(
                "per_tensor scale and zero_point must contain exactly 1 element"
            )
        return scale.reshape((1,) * len(x_shape)), zp.reshape((1,) * len(x_shape))
    if params.granularity == "per_channel":
        return _broadcast_per_channel(x_shape, scale, zp, params.axis)
    if params.granularity == "per_group":
        return _broadcast_per_group(x_shape, scale, zp, params.axis, params.group_size)
    raise ValueError(f"Unsupported granularity: {params.granularity!r}")


def _use_float64_intermediates(params: QuantParams, zp: torch.Tensor) -> bool:
    return (not params.include_zero) or bool(
        (zp.abs() > MAX_EXACT_F32_INT).any().item()
    )


def _quantize_unclipped(xf: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Compute unclipped rounded integer grid coordinates as float32 or float64."""
    scale, zp = _broadcast_qparams(tuple(xf.shape), params, xf.device)
    if _use_float64_intermediates(params, zp):
        scaled = xf.to(dtype=torch.float64) / scale.to(dtype=torch.float64)
        return zp.to(dtype=torch.float64) + torch.round(scaled)
    # Match PyTorch CPU kernel: inv_scale = 1.0f / sc;
    # z_point + std::nearbyint(x * inv_scale)
    inv_scale = torch.tensor(1.0, dtype=torch.float32, device=xf.device) / scale
    return zp.to(dtype=torch.float32) + torch.round(xf * inv_scale)


def quantize_tensor(x: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Map float tensor ``x`` onto integer grid ``[quant_min, quant_max]``."""
    xf = _validate_non_empty_finite(x, "x")
    q_unclipped = _quantize_unclipped(xf, params)
    q_clamped = torch.clamp(
        q_unclipped, float(params.quant_min), float(params.quant_max)
    )
    return q_clamped.to(dtype=torch.int64)


def dequantize_tensor(q: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Reconstruct float32 ``(q - zero_point) * scale`` from integer grid."""
    _validate_int_tensor(q, "q")
    scale, zp = _broadcast_qparams(tuple(q.shape), params, q.device)
    diff = q.to(dtype=torch.int64) - zp
    if _use_float64_intermediates(params, zp):
        return (diff.to(dtype=torch.float64) * scale.to(dtype=torch.float64)).to(
            dtype=torch.float32
        )
    return diff.to(dtype=torch.float32) * scale


def fake_quantize_tensor(x: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Run quantize-then-dequantize simulation returning float32 tensor."""
    return dequantize_tensor(quantize_tensor(x, params), params)


def effective_bits_per_weight(
    *,
    weight_bits: int,
    group_size: int,
    scale_bits: int = 16,
    zero_point_bits: int = 0,
) -> EffectiveBitwidthReport:
    """Compute effective storage bit-width per weight including group metadata."""
    for name, val in (
        ("weight_bits", weight_bits),
        ("group_size", group_size),
        ("scale_bits", scale_bits),
        ("zero_point_bits", zero_point_bits),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if weight_bits <= 0:
        raise ValueError(f"weight_bits must be positive, got {weight_bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if scale_bits < 0 or zero_point_bits < 0:
        raise ValueError("scale_bits and zero_point_bits must be non-negative")

    metadata_bits = (scale_bits + zero_point_bits) / group_size
    effective_bits = weight_bits + metadata_bits
    return EffectiveBitwidthReport(
        weight_bits=weight_bits,
        scale_bits=scale_bits,
        zero_point_bits=zero_point_bits,
        group_size=group_size,
        metadata_bits_per_weight=metadata_bits,
        effective_bits_per_weight=effective_bits,
        compression_ratio_vs_fp16=16.0 / effective_bits,
    )


def evaluate_clipping_range(
    x: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    bits: int,
    symmetric: bool,
    restricted_symmetric: bool = True,
    include_zero: bool = True,
    eps: float = DEFAULT_EPS,
) -> QuantizationErrorReport:
    """Evaluate a candidate clipping interval ``[alpha, beta]`` on ``x``."""
    xf = _validate_non_empty_finite(x, "x")
    if isinstance(alpha, bool) or isinstance(beta, bool):
        raise TypeError("alpha and beta must be real numbers, not bool")
    if not (math.isfinite(alpha) and math.isfinite(beta)):
        raise ValueError(f"alpha and beta must be finite, got ({alpha}, {beta})")
    if alpha > beta:
        raise ValueError(f"alpha ({alpha}) must be <= beta ({beta})")

    min_t = torch.tensor([alpha], dtype=torch.float32, device=xf.device)
    max_t = torch.tensor([beta], dtype=torch.float32, device=xf.device)
    if not (bool(torch.isfinite(min_t).item()) and bool(torch.isfinite(max_t).item())):
        raise ValueError(f"alpha ({alpha}) and beta ({beta}) must be finite in float32")

    quant_min, quant_max = _quant_bounds(bits, symmetric, restricted_symmetric)
    scale, zp = _qparams_from_minmax(
        min_t,
        max_t,
        quant_min=quant_min,
        quant_max=quant_max,
        symmetric=symmetric,
        include_zero=include_zero,
        eps=eps,
    )
    params = QuantParams(
        scale=scale,
        zero_point=zp,
        quant_min=quant_min,
        quant_max=quant_max,
        granularity="per_tensor",
        symmetric=symmetric,
        axis=None,
        group_size=None,
        include_zero=include_zero,
    )
    return _build_error_report(xf, params, alpha=float(alpha), beta=float(beta))


def _build_error_report(
    xf: torch.Tensor,
    params: QuantParams,
    *,
    alpha: float,
    beta: float,
) -> QuantizationErrorReport:
    q_unclipped = _quantize_unclipped(xf, params)
    in_range_mask = (q_unclipped >= float(params.quant_min)) & (
        q_unclipped <= float(params.quant_max)
    )
    clipped_mask = ~in_range_mask

    q_clamped = torch.clamp(
        q_unclipped, float(params.quant_min), float(params.quant_max)
    ).to(dtype=torch.int64)
    x_hat = dequantize_tensor(q_clamped, params)

    sq_err = (x_hat - xf).to(dtype=torch.float64).pow(2)
    n_total = xf.numel()
    n_in_range = int(in_range_mask.sum().item())
    in_range_sum = float(sq_err[in_range_mask].sum().item())
    step_size = float(params.scale.item())

    return QuantizationErrorReport(
        total_mse=float(sq_err.sum().item() / n_total),
        rounding_mse=in_range_sum / n_total,
        clipping_mse=float(sq_err[clipped_mask].sum().item() / n_total),
        in_range_rounding_mse=(in_range_sum / n_in_range) if n_in_range > 0 else 0.0,
        clipped_fraction=float(clipped_mask.sum().item() / n_total),
        max_abs_error=float((x_hat - xf).abs().max().item()),
        theoretical_rounding_var=(step_size**2) / 12.0,
        step_size=step_size,
        alpha=alpha,
        beta=beta,
    )


def _calibrate_minmax(
    xf: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
    restricted_symmetric: bool,
    include_zero: bool,
    eps: float,
) -> QuantizationErrorReport:
    raw_min = float(xf.min().item())
    raw_max = float(xf.max().item())
    if symmetric:
        max_abs = max(abs(raw_min), abs(raw_max))
        alpha, beta = -max_abs, max_abs
    else:
        alpha, beta = raw_min, raw_max
    return evaluate_clipping_range(
        xf,
        alpha=alpha,
        beta=beta,
        bits=bits,
        symmetric=symmetric,
        restricted_symmetric=restricted_symmetric,
        include_zero=include_zero,
        eps=eps,
    )


def _calibrate_percentile(
    xf: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
    percentile: float,
    restricted_symmetric: bool,
    include_zero: bool,
    eps: float,
) -> QuantizationErrorReport:
    if isinstance(percentile, bool) or not math.isfinite(percentile):
        raise ValueError(f"percentile must be finite in (0, 100], got {percentile}")
    if not (0.0 < percentile <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    flat = xf.reshape(-1)
    if symmetric:
        bound = float(torch.quantile(flat.abs(), percentile / 100.0).item())
        alpha, beta = -bound, bound
    else:
        tail = (100.0 - percentile) / 200.0
        alpha = float(torch.quantile(flat, tail).item())
        beta = float(torch.quantile(flat, 1.0 - tail).item())
    return evaluate_clipping_range(
        xf,
        alpha=alpha,
        beta=beta,
        bits=bits,
        symmetric=symmetric,
        restricted_symmetric=restricted_symmetric,
        include_zero=include_zero,
        eps=eps,
    )


def _calibrate_mse_grid(
    xf: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
    num_grid_steps: int,
    min_ratio: float,
    restricted_symmetric: bool,
    include_zero: bool,
    eps: float,
) -> QuantizationErrorReport:
    if isinstance(num_grid_steps, bool) or not isinstance(num_grid_steps, int):
        raise TypeError("num_grid_steps must be an int")
    if num_grid_steps < 2:
        raise ValueError(f"num_grid_steps must be >= 2, got {num_grid_steps}")
    if isinstance(min_ratio, bool) or not math.isfinite(min_ratio):
        raise ValueError(f"min_ratio must be finite in (0, 1), got {min_ratio}")
    if not (0.0 < min_ratio < 1.0):
        raise ValueError(f"min_ratio must be in (0, 1), got {min_ratio}")

    raw_min = float(xf.min().item())
    raw_max = float(xf.max().item())
    ratios = torch.linspace(min_ratio, 1.0, steps=num_grid_steps, dtype=torch.float64)
    best: QuantizationErrorReport | None = None

    for ratio in ratios.tolist():
        if symmetric:
            bound = max(abs(raw_min), abs(raw_max)) * ratio
            alpha, beta = -bound, bound
        else:
            lo_base = min(raw_min, 0.0) if include_zero else raw_min
            hi_base = max(raw_max, 0.0) if include_zero else raw_max
            anchor = 0.0 if include_zero else 0.5 * (lo_base + hi_base)
            alpha = anchor + (lo_base - anchor) * ratio
            beta = anchor + (hi_base - anchor) * ratio
        report = evaluate_clipping_range(
            xf,
            alpha=alpha,
            beta=beta,
            bits=bits,
            symmetric=symmetric,
            restricted_symmetric=restricted_symmetric,
            include_zero=include_zero,
            eps=eps,
        )
        if best is None or report.total_mse < best.total_mse:
            best = report

    if best is None:
        raise RuntimeError("mse_grid search evaluated zero candidates")
    return best


def calibrate_clipping_range(
    x: torch.Tensor,
    *,
    bits: int,
    symmetric: bool,
    method: CalibrationMethod = "mse_grid",
    percentile: float = 99.5,
    num_grid_steps: int = 100,
    min_ratio: float = 0.05,
    restricted_symmetric: bool = True,
    include_zero: bool = True,
    eps: float = DEFAULT_EPS,
) -> QuantizationErrorReport:
    """Select clipping range via ``minmax``, ``percentile``, or ``mse_grid`` search."""
    xf = _validate_non_empty_finite(x, "x")
    if method == "minmax":
        return _calibrate_minmax(
            xf,
            bits=bits,
            symmetric=symmetric,
            restricted_symmetric=restricted_symmetric,
            include_zero=include_zero,
            eps=eps,
        )
    if method == "percentile":
        return _calibrate_percentile(
            xf,
            bits=bits,
            symmetric=symmetric,
            percentile=percentile,
            restricted_symmetric=restricted_symmetric,
            include_zero=include_zero,
            eps=eps,
        )
    if method == "mse_grid":
        return _calibrate_mse_grid(
            xf,
            bits=bits,
            symmetric=symmetric,
            num_grid_steps=num_grid_steps,
            min_ratio=min_ratio,
            restricted_symmetric=restricted_symmetric,
            include_zero=include_zero,
            eps=eps,
        )
    raise ValueError(f"Unsupported calibration method: {method!r}")


def _validate_matmul_inputs(
    q_x: torch.Tensor,
    params_x: QuantParams,
    q_w: torch.Tensor,
    params_w: QuantParams,
) -> None:
    _validate_int_tensor(q_x, "q_x")
    _validate_int_tensor(q_w, "q_w")
    if q_x.ndim != 2 or q_w.ndim != 2:
        raise ValueError(
            "q_x and q_w must be 2D matrices, got shapes "
            f"{tuple(q_x.shape)} and {tuple(q_w.shape)}"
        )
    if q_x.device != q_w.device:
        raise ValueError(f"Device mismatch: q_x on {q_x.device}, q_w on {q_w.device}")
    if q_x.shape[1] != q_w.shape[1]:
        raise ValueError(
            f"Inner dimension mismatch: q_x K={q_x.shape[1]}, q_w K={q_w.shape[1]}"
        )
    if params_x.granularity != "per_tensor":
        raise ValueError(
            "integer_domain_matmul expects per_tensor params_x, "
            f"got {params_x.granularity!r}"
        )
    if params_w.granularity == "per_group":
        raise ValueError(
            "integer_domain_matmul supports per_tensor or per_channel (axis=0) "
            "params_w, not per_group"
        )
    if params_w.granularity == "per_channel":
        if params_w.axis is None or _normalize_axis(params_w.axis, 2) != 0:
            raise ValueError(
                "per_channel weight quantization must use output axis=0, "
                f"got axis={params_w.axis}"
            )
    _broadcast_qparams(tuple(q_x.shape), params_x, q_x.device)
    _broadcast_qparams(tuple(q_w.shape), params_w, q_w.device)


def integer_domain_matmul(
    q_x: torch.Tensor,
    params_x: QuantParams,
    q_w: torch.Tensor,
    params_w: QuantParams,
) -> IntegerMatmulReport:
    """Compute ``X_hat @ W_hat.T`` via int64 accumulation and cross-terms."""
    _validate_matmul_inputs(q_x, params_x, q_w, params_w)

    qx_i64 = q_x.to(dtype=torch.int64)
    qw_i64 = q_w.to(dtype=torch.int64)
    k_dim = qx_i64.shape[1]

    zx = params_x.zero_point.to(device=qx_i64.device, dtype=torch.int64).reshape(1, 1)
    zw = params_w.zero_point.to(device=qx_i64.device, dtype=torch.int64).reshape(1, -1)
    sx = params_x.scale.to(device=qx_i64.device, dtype=torch.float32).reshape(1, 1)
    sw = params_w.scale.to(device=qx_i64.device, dtype=torch.float32).reshape(1, -1)

    # Jacob et al. (2018) Eq. (7)-(9) / Nagel et al. (2021) Eq. (13)
    raw_int_dot = qx_i64 @ qw_i64.T
    w_row_sum = qw_i64.sum(dim=1).reshape(1, -1)
    x_row_sum = qx_i64.sum(dim=1).reshape(-1, 1)

    weight_sum_term = -zx * w_row_sum
    activation_sum_term = -x_row_sum * zw
    constant_term = k_dim * zx * zw

    total_int_accum = (
        raw_int_dot + weight_sum_term + activation_sum_term + constant_term
    )
    output_float = total_int_accum.to(dtype=torch.float32) * (sx * sw)

    return IntegerMatmulReport(
        output_float=output_float,
        raw_int_dot=raw_int_dot,
        weight_sum_term=weight_sum_term.expand_as(raw_int_dot).clone(),
        activation_sum_term=activation_sum_term.expand_as(raw_int_dot).clone(),
        constant_term=constant_term.expand_as(raw_int_dot).clone(),
        has_data_dependent_cross_term=bool((zw != 0).any().item()),
    )
