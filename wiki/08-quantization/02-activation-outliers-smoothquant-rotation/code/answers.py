"""Reference implementations for Section 08.02: SmoothQuant and Hadamard Rotation.

All computations run deterministically on CPU with NumPy and the Python standard
library, using row-major linear convention ``Y = X @ W`` with ``X: (M, K)`` and
``W: (K, N)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from exercises import ExerciseOneResult, ExerciseTwoResult

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]

MIN_QUANT_BITS = 2
MAX_QUANT_BITS = 8


def _validate_float_array(
    arr: ArrayLike,
    name: str,
    ndim: int | None = None,
) -> FloatArray:
    """Convert to finite real float64 ndarray; reject bool, complex, empty, bad rank."""
    if isinstance(arr, bool):
        raise TypeError(f"{name} must be an array-like real number, not bool")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_:
        raise TypeError(f"{name} must not have boolean dtype")
    if not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise TypeError(f"{name} must have a real numeric dtype, got {raw.dtype}")
    out: FloatArray = raw.astype(np.float64, copy=False)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _validate_real_scalar(value: object, name: str) -> float:
    """Validate that a scalar parameter is a finite real number (not bool/complex)."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_positive_finite(value: object, name: str) -> float:
    """Validate that a scalar parameter is finite and strictly > 0."""
    val = _validate_real_scalar(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


def _validate_bits(bits: object) -> int:
    """Validate symmetric signed integer quantization bit-width in ``[2, 8]``."""
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError(f"bits must be an int, not {type(bits).__name__}")
    if not (MIN_QUANT_BITS <= bits <= MAX_QUANT_BITS):
        raise ValueError(
            f"bits must be in [{MIN_QUANT_BITS}, {MAX_QUANT_BITS}], got {bits}"
        )
    return bits


def _is_power_of_two(n: int) -> bool:
    """Return True iff ``n`` is a positive integer power of two."""
    return n > 0 and (n & (n - 1)) == 0


def _mse_ratio(baseline_mse: float, candidate_mse: float) -> float:
    """Compute ``baseline_mse / candidate_mse``, returning ``1.0`` for ``0.0 / 0.0``."""
    if candidate_mse > 0.0:
        return baseline_mse / candidate_mse
    return 1.0 if baseline_mse == 0.0 else float("inf")


def _validate_prenorm_inputs(
    h_raw: ArrayLike,
    norm_gamma: ArrayLike,
    weight: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate ``h_raw: (M, K)``, ``norm_gamma: (K,)``, and ``weight: (K, N)``."""
    h_arr = _validate_float_array(h_raw, "h_raw", ndim=2)
    gamma_arr = _validate_float_array(norm_gamma, "norm_gamma", ndim=1)
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    if not (h_arr.shape[1] == gamma_arr.shape[0] == w_arr.shape[0]):
        raise ValueError(
            f"Inner dim K mismatch: h_raw={h_arr.shape[1]}, "
            f"norm_gamma={gamma_arr.shape[0]}, weight={w_arr.shape[0]}"
        )
    return h_arr, gamma_arr, w_arr


def rmsnorm(
    x: ArrayLike,
    gamma: ArrayLike | None = None,
    eps: float = 1e-6,
) -> FloatArray:
    """Apply RMSNorm along the last axis, optionally multiplied by affine ``gamma``."""
    x_arr = _validate_float_array(x, "x")
    if x_arr.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    eps_val = _validate_positive_finite(eps, "eps")
    rms: FloatArray = np.sqrt(np.mean(x_arr * x_arr, axis=-1, keepdims=True) + eps_val)
    normed: FloatArray = x_arr / rms
    if gamma is None:
        return normed
    gamma_arr = _validate_float_array(gamma, "gamma", ndim=1)
    if gamma_arr.shape[0] != x_arr.shape[-1]:
        raise ValueError(
            f"gamma length ({gamma_arr.shape[0]}) != x last dim ({x_arr.shape[-1]})"
        )
    return normed * gamma_arr


def quantize_symmetric_int(
    tensor: ArrayLike,
    bits: int = 8,
    axis: int | None = None,
) -> tuple[IntArray, FloatArray]:
    """Symmetric uniform quantization to signed integers ``[-(2^(b-1)-1), 2^(b-1)-1]``.

    Handles zero slices and subnormal underflow safely without division warnings.
    """
    arr = _validate_float_array(tensor, "tensor")
    b = _validate_bits(bits)
    qmax = (1 << (b - 1)) - 1

    if axis is None:
        max_abs: FloatArray = np.array(np.max(np.abs(arr)), dtype=np.float64)
    else:
        max_abs = np.max(np.abs(arr), axis=axis, keepdims=True)

    raw_scale: FloatArray = max_abs / float(qmax)
    nonzero_mask = raw_scale > 0.0
    scale: FloatArray = np.where(nonzero_mask, raw_scale, 1.0)
    scaled = np.zeros_like(arr)
    np.divide(arr, scale, out=scaled, where=nonzero_mask)
    q_int: IntArray = np.clip(np.rint(scaled), -qmax, qmax).astype(np.int32)
    return q_int, scale


def simulate_integer_linear(
    x: ArrayLike,
    weight: ArrayLike,
    bits: int = 8,
    per_token_act: bool = True,
    per_channel_weight: bool = True,
) -> FloatArray:
    """Simulate integer GEMM ``(X_q @ W_q) * (s_x * s_w)`` with epilogue rescaling."""
    x_arr = _validate_float_array(x, "x", ndim=2)
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    if x_arr.shape[1] != w_arr.shape[0]:
        raise ValueError(
            f"Inner dim mismatch: x K={x_arr.shape[1]}, weight K={w_arr.shape[0]}"
        )

    act_axis = 1 if per_token_act else None
    w_axis = 0 if per_channel_weight else None
    q_x, s_x = quantize_symmetric_int(x_arr, bits=bits, axis=act_axis)
    q_w, s_w = quantize_symmetric_int(w_arr, bits=bits, axis=w_axis)

    acc_int64 = q_x.astype(np.int64) @ q_w.astype(np.int64)
    out: FloatArray = acc_int64.astype(np.float64) * (s_x * s_w)
    return out


def compute_smoothquant_scales(
    x_calib: ArrayLike,
    weight: ArrayLike,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> FloatArray:
    """Compute SmoothQuant per-input-channel migration scales ``s_j`` (Eq. 4)."""
    x_arr = _validate_float_array(x_calib, "x_calib", ndim=2)
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    if x_arr.shape[1] != w_arr.shape[0]:
        raise ValueError(
            f"Channel mismatch: x_calib K={x_arr.shape[1]}, weight K={w_arr.shape[0]}"
        )
    alpha_val = _validate_real_scalar(alpha, "alpha")
    if not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    eps_val = _validate_positive_finite(eps, "eps")

    act_max = np.maximum(np.max(np.abs(x_arr), axis=0), eps_val)
    weight_max = np.maximum(np.max(np.abs(w_arr), axis=1), eps_val)
    scales = np.power(act_max, alpha_val) / np.power(weight_max, 1.0 - alpha_val)
    out: FloatArray = np.maximum(scales, eps_val)
    return out


def fold_smoothquant_offline(
    norm_gamma: ArrayLike,
    weight: ArrayLike,
    scales: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Fold ``diag(s)^(-1)`` into RMSNorm ``gamma`` and ``diag(s)`` into ``W``."""
    gamma_arr = _validate_float_array(norm_gamma, "norm_gamma", ndim=1)
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    s_arr = _validate_float_array(scales, "scales", ndim=1)
    if not (gamma_arr.shape[0] == w_arr.shape[0] == s_arr.shape[0]):
        raise ValueError(
            f"Channel length mismatch: gamma={gamma_arr.shape[0]}, "
            f"weight_K={w_arr.shape[0]}, scales={s_arr.shape[0]}"
        )
    if np.any(s_arr <= 0.0):
        raise ValueError("scales must be strictly positive")

    folded_gamma: FloatArray = gamma_arr / s_arr
    folded_weight: FloatArray = s_arr[:, None] * w_arr
    return folded_gamma, folded_weight


def error_metrics(y_ref: ArrayLike, y_hat: ArrayLike) -> tuple[float, float]:
    """Return ``(mse, relative_l2_error)`` with shape validation & zero-ref handling."""
    ref_arr = _validate_float_array(y_ref, "y_ref")
    hat_arr = _validate_float_array(y_hat, "y_hat")
    if ref_arr.shape != hat_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_ref={ref_arr.shape}, y_hat={hat_arr.shape}"
        )
    diff = hat_arr - ref_arr
    mse = float(np.mean(diff * diff))
    diff_norm = float(np.linalg.norm(diff))
    ref_norm = float(np.linalg.norm(ref_arr))
    if ref_norm > 0.0:
        rel_l2 = diff_norm / ref_norm
    elif diff_norm == 0.0:
        rel_l2 = 0.0
    else:
        rel_l2 = float("inf")
    return mse, rel_l2


@dataclass(frozen=True)
class CrestStats:
    """Mean and maximum row-wise crest factor ``max(|v|) / rms(v)``."""

    mean: float
    max: float


def crest_factor_stats(x: ArrayLike) -> CrestStats:
    """Return ``CrestStats(mean, max)`` across rows of a 2D activation matrix."""
    arr = _validate_float_array(x, "x", ndim=2)
    rms: FloatArray = np.sqrt(np.mean(arr * arr, axis=1))
    peak: FloatArray = np.max(np.abs(arr), axis=1)
    ratios = np.zeros_like(peak)
    np.divide(peak, rms, out=ratios, where=rms > 0.0)
    return CrestStats(mean=float(np.mean(ratios)), max=float(np.max(ratios)))


@dataclass(frozen=True)
class SmoothQuantConfig:
    """Parameters controlling a SmoothQuant migration-strength sweep."""

    alphas: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0)
    eps: float = 1e-5
    norm_eps: float = 1e-6
    bits: int = 8


@dataclass(frozen=True)
class SmoothQuantAlphaResult:
    """Evaluation summary for one SmoothQuant migration strength ``alpha``."""

    alpha: float
    scale_min: float
    scale_max: float
    max_abs_fp_diff: float
    act_max_after: float
    weight_max_after: float
    act_crest_mean_after: float
    quant_mse: float
    quant_rel_l2: float
    mse_reduction_vs_naive: float


@dataclass(frozen=True)
class SmoothQuantSweepReport:
    """Comparison across naive integer quantization and SmoothQuant ``alpha`` values."""

    bits: int
    act_max_before: float
    weight_max_before: float
    act_crest_mean_before: float
    naive_mse: float
    naive_rel_l2: float
    per_alpha: tuple[SmoothQuantAlphaResult, ...]


def _evaluate_smoothquant_alpha(
    h_arr: FloatArray,
    gamma_arr: FloatArray,
    w_arr: FloatArray,
    alpha: float,
    config: SmoothQuantConfig,
) -> SmoothQuantAlphaResult:
    """Evaluate SmoothQuant offline folding & integer GEMM at a single ``alpha``."""
    x_orig = rmsnorm(h_arr, gamma_arr, eps=config.norm_eps)
    y_ref = x_orig @ w_arr
    naive_mse, _ = error_metrics(
        y_ref, simulate_integer_linear(x_orig, w_arr, bits=config.bits)
    )

    scales = compute_smoothquant_scales(x_orig, w_arr, alpha=alpha, eps=config.eps)
    folded_gamma, folded_weight = fold_smoothquant_offline(gamma_arr, w_arr, scales)
    x_smooth = rmsnorm(h_arr, folded_gamma, eps=config.norm_eps)
    max_abs_fp_diff = float(np.max(np.abs((x_smooth @ folded_weight) - y_ref)))

    y_q = simulate_integer_linear(x_smooth, folded_weight, bits=config.bits)
    q_mse, q_rel = error_metrics(y_ref, y_q)
    crest_after = crest_factor_stats(x_smooth)

    return SmoothQuantAlphaResult(
        alpha=float(alpha),
        scale_min=float(np.min(scales)),
        scale_max=float(np.max(scales)),
        max_abs_fp_diff=max_abs_fp_diff,
        act_max_after=float(np.max(np.abs(x_smooth))),
        weight_max_after=float(np.max(np.abs(folded_weight))),
        act_crest_mean_after=crest_after.mean,
        quant_mse=q_mse,
        quant_rel_l2=q_rel,
        mse_reduction_vs_naive=_mse_ratio(naive_mse, q_mse),
    )


def evaluate_smoothquant_sweep(
    h_raw: ArrayLike,
    norm_gamma: ArrayLike,
    weight: ArrayLike,
    config: SmoothQuantConfig | None = None,
) -> SmoothQuantSweepReport:
    """Sweep SmoothQuant ``alpha`` values with exact offline RMSNorm + weight fold."""
    cfg = config if config is not None else SmoothQuantConfig()
    if len(cfg.alphas) == 0:
        raise ValueError("config.alphas must be non-empty")
    bits = _validate_bits(cfg.bits)
    h_arr, gamma_arr, w_arr = _validate_prenorm_inputs(h_raw, norm_gamma, weight)

    x_orig = rmsnorm(h_arr, gamma_arr, eps=cfg.norm_eps)
    y_ref = x_orig @ w_arr
    naive_mse, naive_rel = error_metrics(
        y_ref, simulate_integer_linear(x_orig, w_arr, bits=bits)
    )
    crest_before = crest_factor_stats(x_orig)
    per_alpha = tuple(
        _evaluate_smoothquant_alpha(h_arr, gamma_arr, w_arr, alpha, cfg)
        for alpha in cfg.alphas
    )
    return SmoothQuantSweepReport(
        bits=bits,
        act_max_before=float(np.max(np.abs(x_orig))),
        weight_max_before=float(np.max(np.abs(w_arr))),
        act_crest_mean_before=crest_before.mean,
        naive_mse=naive_mse,
        naive_rel_l2=naive_rel,
        per_alpha=per_alpha,
    )


def fwht(x: ArrayLike, normalize: bool = True) -> FloatArray:
    """Compute the Fast Walsh-Hadamard Transform along the last axis in O(d log d).

    The normalized transform uses the orthonormal Sylvester matrix ``H_d``, which
    satisfies ``H_d^T = H_d`` and ``H_d @ H_d = I``.
    """
    arr = _validate_float_array(x, "x")
    if arr.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    d = arr.shape[-1]
    if not _is_power_of_two(d):
        raise ValueError(f"Last dimension must be a power of two, got {d}")

    out: FloatArray = arr.copy(order="C")
    step = 1
    while step < d:
        reshaped = out.reshape(*out.shape[:-1], d // (2 * step), 2, step)
        a = reshaped[..., 0, :].copy()
        b = reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = a + b
        reshaped[..., 1, :] = a - b
        step *= 2

    if normalize:
        out /= math.sqrt(d)
    return out


def _validate_signs(signs: ArrayLike, expected_dim: int) -> FloatArray:
    """Validate a 1D random sign vector with entries strictly in ``{-1, +1}``."""
    s_arr = _validate_float_array(signs, "signs", ndim=1)
    if s_arr.shape[0] != expected_dim:
        raise ValueError(
            f"signs length ({s_arr.shape[0]}) must match K ({expected_dim})"
        )
    if not np.all(np.isclose(np.abs(s_arr), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("signs entries must be strictly +1 or -1")
    out: FloatArray = np.where(s_arr >= 0.0, 1.0, -1.0)
    return out


def apply_randomized_hadamard(
    x: ArrayLike,
    signs: ArrayLike,
    inverse: bool = False,
) -> FloatArray:
    """Apply randomized Hadamard rotation ``R = diag(signs) @ H_d`` on the right."""
    arr = _validate_float_array(x, "x")
    if arr.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    s_arr = _validate_signs(signs, arr.shape[-1])
    if not inverse:
        return fwht(arr * s_arr, normalize=True)
    out: FloatArray = fwht(arr, normalize=True) * s_arr
    return out


def rotate_weight_input(weight: ArrayLike, signs: ArrayLike) -> FloatArray:
    """Transform ``W: (K, N)`` into ``W_rot = R^T @ W = H_K @ (diag(signs) @ W)``."""
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    s_arr = _validate_signs(signs, w_arr.shape[0])
    out: FloatArray = fwht((s_arr[:, None] * w_arr).T, normalize=True).T
    return out


def make_rademacher_signs(dim: int, seed: int = 0) -> FloatArray:
    """Generate a reproducible Rademacher sign vector in ``{-1.0, +1.0}^dim``."""
    if isinstance(dim, bool) or not isinstance(dim, int) or not _is_power_of_two(dim):
        raise ValueError(f"dim must be a positive power-of-two int, got {dim!r}")
    rng = np.random.default_rng(seed)
    out: FloatArray = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float64), size=dim
    ).astype(np.float64, copy=False)
    return out


@dataclass(frozen=True)
class RotationConfig:
    """Parameters controlling Hadamard rotation invariance & quantization checks."""

    bits_list: tuple[int, ...] = (8, 4)
    norm_eps: float = 1e-6


@dataclass(frozen=True)
class BitWidthQuantComparison:
    """Quantization error before vs. after Hadamard rotation at one bit-width."""

    bits: int
    unrotated_mse: float
    unrotated_rel_l2: float
    rotated_mse: float
    rotated_rel_l2: float
    mse_reduction_factor: float


@dataclass(frozen=True)
class RotationEvaluationReport:
    """Full invariance, RMSNorm commutation, crest-factor, and quantization report.

    ``act_max_before`` and ``crest_*_before`` measure ``x_unit = RMSNorm_0(h_raw)``
    (after offline ``gamma`` folding into ``W``), isolating pure rotation effects.
    """

    gamma_fold_max_diff: float
    rmsnorm_commutation_max_diff: float
    unfolded_gamma_commutation_diff: float
    linear_equiv_max_diff: float
    l2_norm_max_rel_diff: float
    act_max_before: float
    act_max_after: float
    crest_mean_before: float
    crest_max_before: float
    crest_mean_after: float
    crest_max_after: float
    per_bitwidth: tuple[BitWidthQuantComparison, ...]


def _measure_l2_preservation(x_before: FloatArray, x_after: FloatArray) -> float:
    """Return max relative L2-norm discrepancy across rows without zero-div warnings."""
    norms_before: FloatArray = np.linalg.norm(x_before, axis=1)
    norms_after: FloatArray = np.linalg.norm(x_after, axis=1)
    abs_diff: FloatArray = np.abs(norms_after - norms_before)
    rel_diff = abs_diff.copy()
    np.divide(abs_diff, norms_before, out=rel_diff, where=norms_before > 0.0)
    return float(np.max(rel_diff))


def _compare_rotated_bitwidths(
    x_orig: FloatArray,
    w_arr: FloatArray,
    x_rot: FloatArray,
    w_rot: FloatArray,
    bits_list: Sequence[int],
) -> tuple[BitWidthQuantComparison, ...]:
    """Compare unrotated vs. rotated integer GEMM error across bit-widths."""
    y_ref = x_orig @ w_arr
    results: list[BitWidthQuantComparison] = []
    for bits in bits_list:
        b = _validate_bits(bits)
        u_mse, u_rel = error_metrics(
            y_ref, simulate_integer_linear(x_orig, w_arr, bits=b)
        )
        r_mse, r_rel = error_metrics(
            y_ref, simulate_integer_linear(x_rot, w_rot, bits=b)
        )
        results.append(
            BitWidthQuantComparison(
                bits=b,
                unrotated_mse=u_mse,
                unrotated_rel_l2=u_rel,
                rotated_mse=r_mse,
                rotated_rel_l2=r_rel,
                mse_reduction_factor=_mse_ratio(u_mse, r_mse),
            )
        )
    return tuple(results)


def _check_rmsnorm_commutation(
    h_arr: FloatArray,
    gamma_arr: FloatArray,
    s_arr: FloatArray,
    norm_eps: float,
) -> tuple[FloatArray, FloatArray, float, float]:
    """Return ``(x_unit, x_unit_after_rot, comm_diff, unfolded_gamma_diff)``."""
    x_orig = rmsnorm(h_arr, gamma_arr, eps=norm_eps)
    x_unit = rmsnorm(h_arr, gamma=None, eps=norm_eps)
    h_rot = apply_randomized_hadamard(h_arr, s_arr, inverse=False)
    x_unit_after = rmsnorm(h_rot, gamma=None, eps=norm_eps)
    x_unit_then_rot = apply_randomized_hadamard(x_unit, s_arr, inverse=False)
    comm_diff = float(np.max(np.abs(x_unit_after - x_unit_then_rot)))
    unfolded_lhs = rmsnorm(h_rot, gamma_arr, eps=norm_eps)
    unfolded_rhs = apply_randomized_hadamard(x_orig, s_arr, inverse=False)
    unfolded_diff = float(np.max(np.abs(unfolded_lhs - unfolded_rhs)))
    return x_unit, x_unit_after, comm_diff, unfolded_diff


def evaluate_hadamard_rotation(
    h_raw: ArrayLike,
    norm_gamma: ArrayLike,
    weight: ArrayLike,
    signs: ArrayLike,
    config: RotationConfig | None = None,
) -> RotationEvaluationReport:
    """Verify QuaRot-style offline norm fusion + rotation invariance & quant gains."""
    cfg = config if config is not None else RotationConfig()
    if len(cfg.bits_list) == 0:
        raise ValueError("config.bits_list must be non-empty")
    h_arr, gamma_arr, w_arr = _validate_prenorm_inputs(h_raw, norm_gamma, weight)
    s_arr = _validate_signs(signs, h_arr.shape[1])

    x_orig = rmsnorm(h_arr, gamma_arr, eps=cfg.norm_eps)
    y_ref = x_orig @ w_arr
    x_unit, x_unit_after, comm_diff, unfolded_diff = _check_rmsnorm_commutation(
        h_arr, gamma_arr, s_arr, cfg.norm_eps
    )
    w_gamma_folded = gamma_arr[:, None] * w_arr
    gamma_fold_diff = float(np.max(np.abs((x_unit @ w_gamma_folded) - y_ref)))

    w_rot = rotate_weight_input(w_gamma_folded, s_arr)
    lin_diff = float(np.max(np.abs((x_unit_after @ w_rot) - y_ref)))
    crest_before = crest_factor_stats(x_unit)
    crest_after = crest_factor_stats(x_unit_after)
    per_bw = _compare_rotated_bitwidths(
        x_orig, w_arr, x_unit_after, w_rot, cfg.bits_list
    )

    return RotationEvaluationReport(
        gamma_fold_max_diff=gamma_fold_diff,
        rmsnorm_commutation_max_diff=comm_diff,
        unfolded_gamma_commutation_diff=unfolded_diff,
        linear_equiv_max_diff=lin_diff,
        l2_norm_max_rel_diff=_measure_l2_preservation(x_unit, x_unit_after),
        act_max_before=float(np.max(np.abs(x_unit))),
        act_max_after=float(np.max(np.abs(x_unit_after))),
        crest_mean_before=crest_before.mean,
        crest_max_before=crest_before.max,
        crest_mean_after=crest_after.mean,
        crest_max_after=crest_after.max,
        per_bitwidth=per_bw,
    )


@dataclass(frozen=True)
class OnlineBitWidthComparison:
    """Naive vs. SmoothQuant vs. online Hadamard quantization metrics at one width."""

    bits: int
    naive_mse: float
    naive_rel_l2: float
    smoothquant_mse: float
    smoothquant_rel_l2: float
    online_hadamard_mse: float
    online_hadamard_rel_l2: float
    rot_vs_naive_mse_ratio: float
    rot_vs_smoothquant_mse_ratio: float


@dataclass(frozen=True)
class OnlineRotationComparisonReport:
    """Comparison of static SmoothQuant vs. online Hadamard on post-SwiGLU spikes."""

    fp_equiv_smoothquant_max_diff: float
    fp_equiv_rotation_max_diff: float
    crest_orig: CrestStats
    crest_smoothquant: CrestStats
    crest_online_hadamard: CrestStats
    by_bits: dict[str, OnlineBitWidthComparison]


def _compare_online_bitwidth(
    y_ref: FloatArray,
    pairs: tuple[
        tuple[FloatArray, FloatArray],
        tuple[FloatArray, FloatArray],
        tuple[FloatArray, FloatArray],
    ],
    bits: int,
) -> OnlineBitWidthComparison:
    """Evaluate naive, SmoothQuant, and online Hadamard pairs at one bit-width."""
    b = _validate_bits(bits)
    (x_orig, w_orig), (x_sq, w_sq), (x_rot, w_rot) = pairs
    n_mse, n_rel = error_metrics(y_ref, simulate_integer_linear(x_orig, w_orig, bits=b))
    sq_mse, sq_rel = error_metrics(y_ref, simulate_integer_linear(x_sq, w_sq, bits=b))
    r_mse, r_rel = error_metrics(y_ref, simulate_integer_linear(x_rot, w_rot, bits=b))
    return OnlineBitWidthComparison(
        bits=b,
        naive_mse=n_mse,
        naive_rel_l2=n_rel,
        smoothquant_mse=sq_mse,
        smoothquant_rel_l2=sq_rel,
        online_hadamard_mse=r_mse,
        online_hadamard_rel_l2=r_rel,
        rot_vs_naive_mse_ratio=_mse_ratio(n_mse, r_mse),
        rot_vs_smoothquant_mse_ratio=_mse_ratio(sq_mse, r_mse),
    )


def evaluate_online_rotation_vs_smoothquant(
    x_post_nonlin: ArrayLike,
    weight: ArrayLike,
    signs: ArrayLike,
    alpha: float = 0.5,
    bits_list: Sequence[int] = (8, 4),
) -> OnlineRotationComparisonReport:
    """Compare SmoothQuant vs. online Hadamard on token-varying post-SwiGLU spikes."""
    if len(bits_list) == 0:
        raise ValueError("bits_list must be non-empty")
    x_arr = _validate_float_array(x_post_nonlin, "x_post_nonlin", ndim=2)
    w_arr = _validate_float_array(weight, "weight", ndim=2)
    if x_arr.shape[1] != w_arr.shape[0]:
        raise ValueError(
            f"Inner dim mismatch: x K={x_arr.shape[1]}, weight K={w_arr.shape[0]}"
        )
    s_arr = _validate_signs(signs, x_arr.shape[1])
    y_ref = x_arr @ w_arr

    sq_scales = compute_smoothquant_scales(x_arr, w_arr, alpha=alpha)
    x_sq, w_sq = x_arr / sq_scales, sq_scales[:, None] * w_arr
    x_rot = apply_randomized_hadamard(x_arr, s_arr, inverse=False)
    w_rot = rotate_weight_input(w_arr, s_arr)

    pairs = ((x_arr, w_arr), (x_sq, w_sq), (x_rot, w_rot))
    by_bits = {
        f"W{b}A{b}": _compare_online_bitwidth(y_ref, pairs, b) for b in bits_list
    }
    return OnlineRotationComparisonReport(
        fp_equiv_smoothquant_max_diff=float(np.max(np.abs((x_sq @ w_sq) - y_ref))),
        fp_equiv_rotation_max_diff=float(np.max(np.abs((x_rot @ w_rot) - y_ref))),
        crest_orig=crest_factor_stats(x_arr),
        crest_smoothquant=crest_factor_stats(x_sq),
        crest_online_hadamard=crest_factor_stats(x_rot),
        by_bits=by_bits,
    )


def exercise_one_smoothquant(
    h_raw: FloatArray,
    norm_gamma: FloatArray,
    weight: FloatArray,
    alpha: float = 0.5,
    eps: float = 1e-5,
    norm_eps: float = 1e-6,
) -> ExerciseOneResult:
    """Reference solution matching ``exercises.exercise_one_smoothquant``."""
    h_arr, gamma_arr, w_arr = _validate_prenorm_inputs(h_raw, norm_gamma, weight)
    x_orig = rmsnorm(h_arr, gamma_arr, eps=norm_eps)
    y_ref = x_orig @ w_arr
    scales = compute_smoothquant_scales(x_orig, w_arr, alpha=alpha, eps=eps)
    folded_gamma, folded_weight = fold_smoothquant_offline(gamma_arr, w_arr, scales)
    x_smooth = rmsnorm(h_arr, folded_gamma, eps=norm_eps)

    naive_mse, _ = error_metrics(y_ref, simulate_integer_linear(x_orig, w_arr, bits=8))
    smooth_mse, _ = error_metrics(
        y_ref, simulate_integer_linear(x_smooth, folded_weight, bits=8)
    )
    return {
        "scales": scales,
        "folded_gamma": folded_gamma,
        "folded_weight": folded_weight,
        "max_abs_fp_diff": float(np.max(np.abs((x_smooth @ folded_weight) - y_ref))),
        "naive_w8a8_mse": naive_mse,
        "smooth_w8a8_mse": smooth_mse,
    }


def exercise_two_hadamard_rotation(
    h_raw: FloatArray,
    norm_gamma: FloatArray,
    weight: FloatArray,
    signs: FloatArray,
    bits: int = 4,
    norm_eps: float = 1e-6,
) -> ExerciseTwoResult:
    """Reference solution matching ``exercises.exercise_two_hadamard_rotation``."""
    cfg = RotationConfig(bits_list=(_validate_bits(bits),), norm_eps=norm_eps)
    report = evaluate_hadamard_rotation(h_raw, norm_gamma, weight, signs, config=cfg)
    cmp = report.per_bitwidth[0]
    return {
        "rmsnorm_commutation_max_diff": report.rmsnorm_commutation_max_diff,
        "linear_equiv_max_diff": report.linear_equiv_max_diff,
        "crest_before": report.crest_mean_before,
        "crest_after": report.crest_mean_after,
        "unrotated_mse": cmp.unrotated_mse,
        "rotated_mse": cmp.rotated_mse,
    }
