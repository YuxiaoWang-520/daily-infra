"""Starter stubs for Section 08.01 quantization exercises.

Implement the dataclasses and functions below without looking at ``answers.py``,
then verify your implementation against ``test_answers.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Granularity = Literal["per_tensor", "per_channel", "per_group"]
CalibrationMethod = Literal["minmax", "percentile", "mse_grid"]
DEFAULT_EPS = float(torch.finfo(torch.float32).eps)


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
    """Compute uniform quantization parameters matching PyTorch observer semantics.

    Requirements:
    - ``x`` must be a non-empty, finite, non-complex, non-bool tensor.
    - ``bits`` must be an integer in ``[2, 16]``.
    - ``symmetric=True`` uses signed integer grid with ``zero_point == 0``:
      - ``restricted_symmetric=True``: ``[-(2^(bits-1)-1), 2^(bits-1)-1]``
      - ``restricted_symmetric=False``: ``[-2^(bits-1), 2^(bits-1)-1]``
      Scale follows PyTorch ``_calculate_qparams``:
      ``max_abs / ((quant_max - quant_min) / 2)``.
    - ``symmetric=False`` uses unsigned grid ``[0, 2^bits - 1]`` and computes
      ``scale = (max_val - min_val) / (quant_max - quant_min)`` and
      ``zero_point = quant_min - round(min_val / scale)``.
    - When ``include_zero=True``, clamp ``min_val <= 0`` and ``max_val >= 0`` before
      computing scale and clamp ``zero_point`` into ``[quant_min, quant_max]`` so
      real ``0.0`` is always representable. When ``include_zero=False``, keep
      ``zero_point`` unclamped (within safe exact int64 range).
    - ``scale`` is floored at ``eps`` (must be finite and >= float32 tiny).
    - Supports ``per_tensor``, ``per_channel`` (along ``axis``), and ``per_group``
      (partitioning ``axis`` into contiguous groups of size ``group_size``).
    """
    raise NotImplementedError("Implement compute_qparams for Exercise 1.")


def quantize_tensor(x: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Map float tensor ``x`` onto integer grid ``[quant_min, quant_max]``.

    Must match PyTorch CPU fake-quantize semantics for ``include_zero=True``:
    ``q = clamp(round_to_even(x * (1.0 / scale)) + zero_point, qmin, qmax)``
    returned as ``torch.int64``. Uses float64 intermediates when ``zero_point``
    exceeds exact float32 integer precision (``|zero_point| > 2**24``) or when
    ``params.include_zero`` is ``False``.
    """
    raise NotImplementedError("Implement quantize_tensor for Exercise 1.")


def dequantize_tensor(q: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Reconstruct float32 ``(q - zero_point) * scale`` from integer grid."""
    raise NotImplementedError("Implement dequantize_tensor for Exercise 1.")


def fake_quantize_tensor(x: torch.Tensor, params: QuantParams) -> torch.Tensor:
    """Run quantize-then-dequantize simulation returning float32 tensor."""
    raise NotImplementedError("Implement fake_quantize_tensor for Exercise 1.")


def effective_bits_per_weight(
    *,
    weight_bits: int,
    group_size: int,
    scale_bits: int = 16,
    zero_point_bits: int = 0,
) -> EffectiveBitwidthReport:
    """Compute effective storage bit-width per weight including group metadata."""
    raise NotImplementedError("Implement effective_bits_per_weight for Exercise 1.")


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
    """Evaluate a candidate clipping interval ``[alpha, beta]`` on ``x``.

    Must return exact additive decomposition
    ``total_mse == rounding_mse + clipping_mse`` partitioned by whether the
    unclipped rounded integer falls in ``[qmin, qmax]``, alongside
    ``in_range_rounding_mse`` and theoretical ``step_size**2 / 12``.
    """
    raise NotImplementedError("Implement evaluate_clipping_range for Exercise 2.")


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
    raise NotImplementedError("Implement calibrate_clipping_range for Exercise 2.")


def integer_domain_matmul(
    q_x: torch.Tensor,
    params_x: QuantParams,
    q_w: torch.Tensor,
    params_w: QuantParams,
) -> IntegerMatmulReport:
    """Compute ``X_hat @ W_hat.T`` via int64 accumulation and Jacob/Nagel cross-terms.

    Supports ``q_x`` of shape ``(M, K)`` (per-tensor) and ``q_w`` of shape ``(N, K)``
    (per-tensor or per-channel along output axis ``0`` / ``-2``).
    """
    raise NotImplementedError("Implement integer_domain_matmul for Exercise 2.")
