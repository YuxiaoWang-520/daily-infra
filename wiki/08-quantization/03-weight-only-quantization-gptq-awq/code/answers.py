"""Reference implementations for Section 08.03: W4A16 Roofline, GPTQ, and AWQ.

All numeric experiments run deterministically on CPU using NumPy (`float64`) for
exact mathematical verification. Performance numbers from the Roofline analyzer
are analytical lower-bound estimates, not measured GPU kernel benchmarks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MIN_BITS = 2
MAX_BITS = 8
SCALE_FLOOR = 1e-12


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer (not bool), got {type(value).__name__}"
        )
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _validate_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a real number (not bool), got {type(value).__name__}"
        )
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _validate_matrix(arr: object, name: str) -> FloatArray:
    mat: FloatArray = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must contain only finite values")
    return mat


def _validate_vector_1d(arr: object, name: str) -> FloatArray:
    vec: FloatArray = np.asarray(arr, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must contain only finite values")
    return vec


def _resolve_group_size(group_size: int, d_col: int) -> int:
    gs = _validate_int(group_size, "group_size")
    if gs == -1:
        return d_col
    if gs <= 0:
        raise ValueError(f"group_size must be -1 or a positive integer, got {gs}")
    if d_col % gs != 0:
        raise ValueError(
            f"in_features ({d_col}) must be divisible by group_size ({gs})"
        )
    return gs


def _validate_bits(bits: int) -> int:
    b = _validate_int(bits, "bits")
    if not (MIN_BITS <= b <= MAX_BITS):
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {b}")
    return b


def _quantize_dequantize_array(
    values: FloatArray,
    scales: FloatArray,
    zeros: FloatArray,
    *,
    bits: int,
    symmetric: bool,
) -> FloatArray:
    """Shared fake-quantization kernel for 1D columns and 2D group slices."""
    if symmetric:
        q_min = -float(1 << (bits - 1))
        q_max = float((1 << (bits - 1)) - 1)
        q_int = np.clip(np.round(values / scales), q_min, q_max)
        return np.asarray(q_int * scales, dtype=np.float64)
    q_max = float((1 << bits) - 1)
    q_int = np.clip(np.round(values / scales) + zeros, 0.0, q_max)
    return np.asarray((q_int - zeros) * scales, dtype=np.float64)


def fit_group_quant_params(
    group_weights: FloatArray,
    *,
    bits: int = 4,
    symmetric: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Fit per-row scale and zero-point for a contiguous weight group `(d_row, g)`.

    For asymmetric quantization, `[w_min, w_max]` is extended to include `0.0` so
    that integer zero-points in `[0, 2^bits - 1]` represent same-sign groups
    without clamping (`max |w - q_w| <= 0.5 * scale`).
    """
    b = _validate_bits(bits)
    sym = _validate_bool(symmetric, "symmetric")
    gw = _validate_matrix(group_weights, "group_weights")

    if sym:
        q_max = float((1 << (b - 1)) - 1)
        max_abs = np.max(np.abs(gw), axis=1)
        scales = np.where(max_abs > 0.0, max_abs / q_max, 1.0)
        zeros = np.zeros_like(scales)
        return np.asarray(scales, dtype=np.float64), np.asarray(zeros, dtype=np.float64)

    q_max = float((1 << b) - 1)
    w_min = np.minimum(np.min(gw, axis=1), 0.0)
    w_max = np.maximum(np.max(gw, axis=1), 0.0)
    span = w_max - w_min
    scales = np.where(span > 0.0, span / q_max, 1.0)
    zeros = np.where(span > 0.0, np.clip(np.round(-w_min / scales), 0.0, q_max), 0.0)
    return np.asarray(scales, dtype=np.float64), np.asarray(zeros, dtype=np.float64)


def quantize_column_with_params(
    col: FloatArray,
    scales: FloatArray,
    zeros: FloatArray,
    *,
    bits: int = 4,
    symmetric: bool = True,
) -> FloatArray:
    """Quantize and dequantize one weight column `(d_row,)` with fitted group params."""
    b = _validate_bits(bits)
    sym = _validate_bool(symmetric, "symmetric")
    col_vec = _validate_vector_1d(col, "col")
    scale_vec = _validate_vector_1d(scales, "scales")
    zero_vec = _validate_vector_1d(zeros, "zeros")
    if col_vec.shape != scale_vec.shape or col_vec.shape != zero_vec.shape:
        raise ValueError(
            f"col {col_vec.shape}, scales {scale_vec.shape}, and zeros "
            f"{zero_vec.shape} must have identical 1D shapes"
        )
    if np.any(scale_vec <= 0.0):
        raise ValueError("scales must be strictly positive")
    return _quantize_dequantize_array(
        col_vec, scale_vec, zero_vec, bits=b, symmetric=sym
    )


def quantize_dequantize_groupwise(
    weight: FloatArray,
    *,
    bits: int = 4,
    group_size: int = 128,
    symmetric: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Round-To-Nearest (RTN) group-wise fake quantization along input dimension."""
    b = _validate_bits(bits)
    sym = _validate_bool(symmetric, "symmetric")
    w = _validate_matrix(weight, "weight")
    d_row, d_col = w.shape
    gs = _resolve_group_size(group_size, d_col)
    num_groups = d_col // gs

    q_weight: FloatArray = np.empty_like(w)
    scales: FloatArray = np.empty((d_row, num_groups), dtype=np.float64)
    zeros: FloatArray = np.empty((d_row, num_groups), dtype=np.float64)

    for g in range(num_groups):
        c0 = g * gs
        c1 = c0 + gs
        s_g, z_g = fit_group_quant_params(w[:, c0:c1], bits=b, symmetric=sym)
        scales[:, g] = s_g
        zeros[:, g] = z_g
        q_weight[:, c0:c1] = _quantize_dequantize_array(
            w[:, c0:c1], s_g[:, None], z_g[:, None], bits=b, symmetric=sym
        )

    return q_weight, scales, zeros


def layer_output_mse(
    weight: FloatArray,
    q_weight: FloatArray,
    calibration_x: FloatArray,
) -> float:
    """Compute mean squared layer output reconstruction error `mean((WX - Q(W)X)^2)`."""
    w = _validate_matrix(weight, "weight")
    qw = _validate_matrix(q_weight, "q_weight")
    x = _validate_matrix(calibration_x, "calibration_x")
    if w.shape != qw.shape:
        raise ValueError(f"weight shape {w.shape} must match q_weight shape {qw.shape}")
    if x.shape[0] != w.shape[1]:
        raise ValueError(
            f"calibration_x first dim ({x.shape[0]}) must match "
            f"weight in_features ({w.shape[1]})"
        )
    diff = (w - qw) @ x
    return float(np.mean(diff * diff))


@dataclass(frozen=True)
class GPTQConfig:
    """Configuration for small-scale Cholesky lazy-batch GPTQ."""

    bits: int = 4
    group_size: int = 128
    symmetric: bool = True
    damping_ratio: float = 0.01
    block_size: int = 128
    actorder: bool = False
    static_groups: bool = False


@dataclass(frozen=True)
class GPTQResult:
    """Immutable output of small-scale Cholesky lazy-batch GPTQ."""

    q_weight: FloatArray
    scales: FloatArray
    zero_points: FloatArray
    g_idx: IntArray
    output_mse: float
    rtn_output_mse: float
    relative_mse_reduction: float
    damping_lambda: float
    actorder: bool
    static_groups: bool


def _cholesky_inverse_upper(h_damped: FloatArray) -> FloatArray:
    """Compute upper-triangular Cholesky factor `U` satisfying `U.T @ U == inv(H)`."""
    chol_h = np.linalg.cholesky(h_damped)
    eye = np.eye(h_damped.shape[0], dtype=np.float64)
    inv_chol_h = np.linalg.solve(chol_h, eye)
    h_inv = inv_chol_h.T @ inv_chol_h
    h_inv = 0.5 * (h_inv + h_inv.T)
    return np.asarray(np.linalg.cholesky(h_inv).T, dtype=np.float64)


def _validate_gptq_config(cfg: GPTQConfig, d_col: int) -> tuple[int, int, float, int]:
    if not isinstance(cfg, GPTQConfig):
        raise TypeError(f"config must be a GPTQConfig, got {type(cfg).__name__}")
    b = _validate_bits(cfg.bits)
    _validate_bool(cfg.symmetric, "symmetric")
    _validate_bool(cfg.actorder, "actorder")
    _validate_bool(cfg.static_groups, "static_groups")
    gs = _resolve_group_size(cfg.group_size, d_col)
    damp = _validate_float(cfg.damping_ratio, "damping_ratio", strictly_positive=True)
    blk = _validate_int(cfg.block_size, "block_size", min_value=1)
    return b, gs, damp, blk


def _prepare_damped_hessian(
    weight: FloatArray,
    calibration_x: FloatArray,
    *,
    damping_ratio: float,
    actorder: bool,
) -> tuple[FloatArray, FloatArray, IntArray, float]:
    """Build damped Hessian, handle dead channels, permute, and Cholesky-invert."""
    d_col = weight.shape[1]
    hessian = (2.0 / float(calibration_x.shape[1])) * (calibration_x @ calibration_x.T)
    hessian = 0.5 * (hessian + hessian.T)

    orig_diag = np.diag(hessian).copy()
    dead_mask = orig_diag <= 0.0
    active_diag = orig_diag[~dead_mask]
    mean_active = float(np.mean(active_diag)) if active_diag.size > 0 else 1.0
    damping_lambda = damping_ratio * mean_active

    perm: IntArray = (
        np.argsort(-orig_diag, kind="stable").astype(np.int64)
        if actorder
        else np.arange(d_col, dtype=np.int64)
    )

    w_work = weight.copy()
    if np.any(dead_mask):
        hessian[dead_mask, dead_mask] = 1.0
        w_work[:, dead_mask] = 0.0

    w_perm = w_work[:, perm]
    h_perm = hessian[np.ix_(perm, perm)]
    h_damped = h_perm + damping_lambda * np.eye(d_col, dtype=np.float64)
    return w_perm, _cholesky_inverse_upper(h_damped), perm, damping_lambda


def _prefit_static_groups(
    weight: FloatArray,
    gs: int,
    *,
    bits: int,
    symmetric: bool,
) -> tuple[FloatArray, FloatArray]:
    d_row, d_col = weight.shape
    num_groups = d_col // gs
    scales: FloatArray = np.empty((d_row, num_groups), dtype=np.float64)
    zeros: FloatArray = np.empty((d_row, num_groups), dtype=np.float64)
    for g in range(num_groups):
        c0 = g * gs
        s_g, z_g = fit_group_quant_params(
            weight[:, c0 : c0 + gs], bits=bits, symmetric=symmetric
        )
        scales[:, g] = s_g
        zeros[:, g] = z_g
    return scales, zeros


def _fit_dynamic_group_view(
    w_work: FloatArray,
    err_block: FloatArray,
    u_inv: FloatArray,
    i1: int,
    i2: int,
    j: int,
    gs: int,
) -> FloatArray:
    """Return group slice `[j:j+gs]` including pending lazy updates past `i2`."""
    group_end = j + gs
    if group_end > i2 and j > i1:
        view = w_work[:, j:group_end].copy()
        view[:, i2 - j :] -= err_block[:, : j - i1] @ u_inv[i1:j, i2:group_end]
        return view
    return w_work[:, j:group_end]


def _init_gptq_group_params(
    weight: FloatArray,
    calibration_x: FloatArray,
    gs: int,
    cfg: GPTQConfig,
) -> tuple[FloatArray, FloatArray]:
    d_row, d_col = weight.shape
    num_groups = d_col // gs
    if cfg.static_groups:
        w_active = weight.copy()
        w_active[:, np.diag(calibration_x @ calibration_x.T) <= 0.0] = 0.0
        return _prefit_static_groups(
            w_active, gs, bits=cfg.bits, symmetric=cfg.symmetric
        )
    return (
        np.empty((d_row, num_groups), dtype=np.float64),
        np.empty((d_row, num_groups), dtype=np.float64),
    )


@dataclass(frozen=True)
class _GPTQState:
    w_perm: FloatArray
    u_inv: FloatArray
    perm: IntArray
    scales: FloatArray
    zeros: FloatArray
    cfg: GPTQConfig
    gs: int


def _select_column_quant_params(
    state: _GPTQState,
    err_block: FloatArray,
    cur_params: tuple[FloatArray, FloatArray],
    block_bounds: tuple[int, int, int],
) -> tuple[FloatArray, FloatArray]:
    i1, i2, j = block_bounds
    if state.cfg.static_groups:
        orig_g = int(state.perm[j]) // state.gs
        return state.scales[:, orig_g], state.zeros[:, orig_g]
    if j % state.gs == 0:
        view = _fit_dynamic_group_view(
            state.w_perm, err_block, state.u_inv, i1, i2, j, state.gs
        )
        s_col, z_col = fit_group_quant_params(
            view, bits=state.cfg.bits, symmetric=state.cfg.symmetric
        )
        g_local = j // state.gs
        state.scales[:, g_local], state.zeros[:, g_local] = s_col, z_col
        return s_col, z_col
    return cur_params


def _run_gptq_blocks(state: _GPTQState) -> FloatArray:
    """Execute Algorithm 1 lazy-block quantization across all columns."""
    w_perm, u_inv, cfg = state.w_perm, state.u_inv, state.cfg
    d_row, d_col = w_perm.shape
    q_perm: FloatArray = np.zeros_like(w_perm)
    cur_params: tuple[FloatArray, FloatArray] = (
        np.ones(d_row, dtype=np.float64),
        np.zeros(d_row, dtype=np.float64),
    )

    for i1 in range(0, d_col, cfg.block_size):
        i2 = min(i1 + cfg.block_size, d_col)
        err_block: FloatArray = np.zeros((d_row, i2 - i1), dtype=np.float64)
        for j in range(i1, i2):
            cur_params = _select_column_quant_params(
                state, err_block, cur_params, (i1, i2, j)
            )
            col_w = w_perm[:, j]
            q_col = _quantize_dequantize_array(
                col_w,
                cur_params[0],
                cur_params[1],
                bits=cfg.bits,
                symmetric=cfg.symmetric,
            )
            q_perm[:, j] = q_col
            err = (col_w - q_col) / u_inv[j, j]
            err_block[:, j - i1] = err
            if j + 1 < i2:
                w_perm[:, j + 1 : i2] -= np.outer(err, u_inv[j, j + 1 : i2])

        if i2 < d_col:
            w_perm[:, i2:] -= err_block @ u_inv[i1:i2, i2:]

    return q_perm


def gptq_quantize_layer(
    weight: FloatArray,
    calibration_x: FloatArray,
    config: GPTQConfig | None = None,
) -> GPTQResult:
    """Quantize a linear layer using GPTQ Algorithm 1 (Cholesky + lazy batch update)."""
    w = _validate_matrix(weight, "weight")
    x = _validate_matrix(calibration_x, "calibration_x")
    d_col = w.shape[1]
    if x.shape[0] != d_col:
        raise ValueError(
            f"calibration_x first dim ({x.shape[0]}) must match "
            f"weight in_features ({d_col})"
        )
    cfg = config if config is not None else GPTQConfig()
    b, gs, damp, _ = _validate_gptq_config(cfg, d_col)

    rtn_q, _, _ = quantize_dequantize_groupwise(
        w, bits=b, group_size=cfg.group_size, symmetric=cfg.symmetric
    )
    rtn_mse = layer_output_mse(w, rtn_q, x)

    w_perm, u_inv, perm, damping_lambda = _prepare_damped_hessian(
        w, x, damping_ratio=damp, actorder=cfg.actorder
    )
    scales, zeros = _init_gptq_group_params(w, x, gs, cfg)
    q_perm = _run_gptq_blocks(_GPTQState(w_perm, u_inv, perm, scales, zeros, cfg, gs))

    invperm = np.argsort(perm).astype(np.int64)
    q_weight = q_perm[:, invperm] if cfg.actorder else q_perm
    g_idx: IntArray = (
        invperm // gs
        if (cfg.actorder and not cfg.static_groups)
        else np.arange(d_col, dtype=np.int64) // gs
    )
    gptq_mse = layer_output_mse(w, q_weight, x)
    rel_red = (rtn_mse - gptq_mse) / rtn_mse if rtn_mse > 0.0 else 0.0
    return GPTQResult(
        q_weight,
        scales,
        zeros,
        g_idx,
        gptq_mse,
        rtn_mse,
        rel_red,
        damping_lambda,
        cfg.actorder,
        cfg.static_groups,
    )


@dataclass(frozen=True)
class AWQConfig:
    """Configuration for AWQ activation-aware channel scaling search."""

    bits: int = 4
    group_size: int = 128
    symmetric: bool = False
    grid_size: int = 20


@dataclass(frozen=True)
class AWQResult:
    """Immutable output of AWQ activation-aware channel scaling search."""

    best_alpha: float
    scales_per_channel: FloatArray
    activation_magnitude: FloatArray
    q_weight_scaled: FloatArray
    q_weight_effective: FloatArray
    output_mse: float
    rtn_output_mse: float
    relative_mse_reduction: float
    grid_history: tuple[tuple[float, float], ...]
    salient_channel_index: int
    salient_channel_scale: float
    salient_group_delta_ratio: float
    salient_predicted_error_factor: float


def _normalize_awq_scales(s_x_safe: FloatArray, alpha: float) -> FloatArray:
    """Compute geometric-mean normalized per-channel scales without overflow."""
    if alpha == 0.0:
        return np.ones_like(s_x_safe, dtype=np.float64)
    raw_s = np.power(s_x_safe, alpha)
    norm = math.sqrt(float(np.max(raw_s))) * math.sqrt(float(np.min(raw_s)))
    return np.asarray(raw_s / norm if norm > 0.0 else np.ones_like(raw_s), np.float64)


def _compute_salient_stats(
    s_x: FloatArray,
    best_scales: FloatArray,
    rtn_scales: FloatArray,
    best_group_scales: FloatArray,
    gs: int,
) -> tuple[int, float, float, float]:
    """Compute salient channel scale, delta ratio, and predicted error factor."""
    salient_ch = int(np.argmax(s_x))
    salient_grp = salient_ch // gs
    grp_slice = slice(salient_grp * gs, (salient_grp + 1) * gs)
    median_grp_s = float(np.median(best_scales[grp_slice]))
    norm_ref = median_grp_s if median_grp_s > 0.0 else 1.0

    salient_s = float(best_scales[salient_ch]) / norm_ref
    base_delta = float(np.mean(rtn_scales[:, salient_grp]))
    new_delta_rel = float(np.mean(best_group_scales[:, salient_grp])) / norm_ref
    delta_ratio = new_delta_rel / base_delta if base_delta > 0.0 else 1.0
    err_factor = delta_ratio / salient_s if salient_s > 0.0 else 1.0
    return salient_ch, salient_s, delta_ratio, err_factor


def _validate_awq_inputs(
    weight: FloatArray,
    calibration_x: FloatArray,
    config: AWQConfig | None,
) -> tuple[FloatArray, FloatArray, AWQConfig, int]:
    w = _validate_matrix(weight, "weight")
    x = _validate_matrix(calibration_x, "calibration_x")
    d_col = w.shape[1]
    if x.shape[0] != d_col:
        raise ValueError(
            f"calibration_x first dim ({x.shape[0]}) must match "
            f"weight in_features ({d_col})"
        )
    cfg = config if config is not None else AWQConfig()
    if not isinstance(cfg, AWQConfig):
        raise TypeError(f"config must be an AWQConfig, got {type(cfg).__name__}")
    _validate_bits(cfg.bits)
    _validate_bool(cfg.symmetric, "symmetric")
    gs = _resolve_group_size(cfg.group_size, d_col)
    _validate_int(cfg.grid_size, "grid_size", min_value=1)
    return w, x, cfg, gs


def _grid_search_awq_alpha(
    w: FloatArray,
    x: FloatArray,
    y_ref: FloatArray,
    s_x_safe: FloatArray,
    cfg: AWQConfig,
) -> tuple[
    float, float, FloatArray, FloatArray, FloatArray, tuple[tuple[float, float], ...]
]:
    best_alpha, best_mse = 0.0, math.inf
    best_scales: FloatArray = np.ones(w.shape[1], dtype=np.float64)
    best_q: FloatArray = w
    best_gscales: FloatArray = np.ones((w.shape[0], 1), dtype=np.float64)
    history: list[tuple[float, float]] = []

    for step in range(cfg.grid_size + 1):
        alpha = float(step) / float(cfg.grid_size)
        s_vec = _normalize_awq_scales(s_x_safe, alpha)
        q_scaled, grp_scales, _ = quantize_dequantize_groupwise(
            w * s_vec[None, :],
            bits=cfg.bits,
            group_size=cfg.group_size,
            symmetric=cfg.symmetric,
        )
        mse = float(np.mean((y_ref - q_scaled @ (x / s_vec[:, None])) ** 2))
        history.append((alpha, mse))
        if mse < best_mse:
            best_alpha, best_mse = alpha, mse
            best_scales, best_q, best_gscales = s_vec, q_scaled, grp_scales

    return best_alpha, best_mse, best_scales, best_q, best_gscales, tuple(history)


def awq_search_scales(
    weight: FloatArray,
    calibration_x: FloatArray,
    config: AWQConfig | None = None,
) -> AWQResult:
    """Search optimal per-channel AWQ scales `s = s_X^alpha` over `alpha in [0, 1]`."""
    w, x, cfg, gs = _validate_awq_inputs(weight, calibration_x, config)
    s_x: FloatArray = np.mean(np.abs(x), axis=1)
    s_x_safe: FloatArray = np.maximum(s_x, SCALE_FLOOR)
    y_ref = w @ x

    rtn_q, rtn_scales, _ = quantize_dequantize_groupwise(
        w, bits=cfg.bits, group_size=cfg.group_size, symmetric=cfg.symmetric
    )
    rtn_mse = float(np.mean((y_ref - rtn_q @ x) ** 2))

    best_alpha, best_mse, best_scales, best_q, best_gscales, history = (
        _grid_search_awq_alpha(w, x, y_ref, s_x_safe, cfg)
    )
    q_effective = np.asarray(best_q / best_scales[None, :], dtype=np.float64)
    rel_red = (rtn_mse - best_mse) / rtn_mse if rtn_mse > 0.0 else 0.0
    sal_ch, sal_s, delta_ratio, err_factor = _compute_salient_stats(
        s_x, best_scales, rtn_scales, best_gscales, gs
    )
    return AWQResult(
        best_alpha,
        best_scales,
        s_x,
        best_q,
        q_effective,
        best_mse,
        rtn_mse,
        rel_red,
        history,
        sal_ch,
        sal_s,
        delta_ratio,
        err_factor,
    )


@dataclass(frozen=True)
class HardwareSpec:
    """Analytical Roofline hardware specification (decimal units)."""

    name: str
    peak_fp16_tflops: float
    hbm_bandwidth_gbs: float
    dequant_compute_overhead: float = 0.0


@dataclass(frozen=True)
class W4A16Layout:
    """Storage layout parameters for W4A16 weight + group metadata."""

    bits: int = 4
    group_size: int = 128
    scale_bytes: int = 2
    has_zero_point: bool = True
    zero_point_bits: int = 4

    def effective_bytes_per_param(self, in_features: int) -> float:
        """Compute effective HBM bytes per weight parameter including group metadata."""
        b = _validate_bits(self.bits)
        k = _validate_int(in_features, "in_features", min_value=1)
        gs = _resolve_group_size(self.group_size, k)
        s_bytes = _validate_int(self.scale_bytes, "scale_bytes", min_value=0)
        has_zp = _validate_bool(self.has_zero_point, "has_zero_point")
        zp_bits = _validate_int(self.zero_point_bits, "zero_point_bits", min_value=0)
        meta_bytes = float(s_bytes) + (float(zp_bits) / 8.0 if has_zp else 0.0)
        return float(b) / 8.0 + meta_bytes / float(gs)


@dataclass(frozen=True)
class RooflinePoint:
    """Ideal Roofline estimate for one batched token count `M`."""

    batch_tokens: int
    flops: int
    fp16_bytes: float
    w4a16_bytes: float
    fp16_ai: float
    w4a16_ai: float
    fp16_time_us: float
    w4a16_time_us: float
    fp16_regime: str
    w4a16_regime: str
    theoretical_speedup: float


@dataclass(frozen=True)
class RooflineReport:
    """Complete Roofline comparison between FP16 and W4A16 for a linear layer."""

    hardware: HardwareSpec
    in_features: int
    out_features: int
    effective_w4a16_bytes_per_param: float
    weight_compression_ratio: float
    hardware_ridge_fp16_flop_per_byte: float
    fp16_ridge_tokens: float | None
    w4a16_ridge_tokens: float | None
    crossover_tokens: float | None
    points: tuple[RooflinePoint, ...]


def _solve_ridge_tokens(
    ridge_ai: float,
    weight_bytes_per_param: float,
    in_features: int,
    out_features: int,
    act_bytes: float = 2.0,
) -> float | None:
    """Solve `2 M K N / (b_W K N + act_bytes * M * (K + N)) = ridge_ai` for `M`."""
    denom = 2.0 - ridge_ai * act_bytes * (
        1.0 / float(in_features) + 1.0 / float(out_features)
    )
    if denom <= 0.0:
        return None
    return (ridge_ai * weight_bytes_per_param) / denom


def _classify_regime(compute_time: float, memory_time: float) -> str:
    if math.isclose(compute_time, memory_time, rel_tol=1e-12, abs_tol=0.0):
        return "balanced"
    return "compute_bound" if compute_time > memory_time else "memory_bound"


def _evaluate_roofline_point(
    m: int,
    k: int,
    n: int,
    b_w_w4: float,
    p_fp16: float,
    p_w4: float,
    bw: float,
) -> RooflinePoint:
    flops = 2 * m * k * n
    act_traffic = 2.0 * float(m * (k + n))
    q_fp16 = 2.0 * float(k * n) + act_traffic
    q_w4 = b_w_w4 * float(k * n) + act_traffic

    t_comp_fp16, t_mem_fp16 = float(flops) / p_fp16, q_fp16 / bw
    t_fp16 = max(t_comp_fp16, t_mem_fp16)

    t_comp_w4, t_mem_w4 = float(flops) / p_w4, q_w4 / bw
    t_w4 = max(t_comp_w4, t_mem_w4)

    return RooflinePoint(
        batch_tokens=m,
        flops=flops,
        fp16_bytes=q_fp16,
        w4a16_bytes=q_w4,
        fp16_ai=float(flops) / q_fp16,
        w4a16_ai=float(flops) / q_w4,
        fp16_time_us=t_fp16 * 1e6,
        w4a16_time_us=t_w4 * 1e6,
        fp16_regime=_classify_regime(t_comp_fp16, t_mem_fp16),
        w4a16_regime=_classify_regime(t_comp_w4, t_mem_w4),
        theoretical_speedup=t_fp16 / t_w4,
    )


def _validate_roofline_inputs(
    hardware: HardwareSpec,
    in_features: int,
    out_features: int,
    batch_tokens_list: Sequence[int],
    layout: W4A16Layout | None,
) -> tuple[float, float, float, int, int, list[int], W4A16Layout]:
    if not isinstance(hardware, HardwareSpec):
        raise TypeError("hardware must be a HardwareSpec instance")
    if layout is not None and not isinstance(layout, W4A16Layout):
        raise TypeError("layout must be a W4A16Layout instance or None")
    peak_tflops = _validate_float(
        hardware.peak_fp16_tflops, "peak_fp16_tflops", strictly_positive=True
    )
    bw_gbs = _validate_float(
        hardware.hbm_bandwidth_gbs, "hbm_bandwidth_gbs", strictly_positive=True
    )
    deq_oh = _validate_float(
        hardware.dequant_compute_overhead, "dequant_compute_overhead", min_value=0.0
    )
    k = _validate_int(in_features, "in_features", min_value=1)
    n = _validate_int(out_features, "out_features", min_value=1)
    if len(batch_tokens_list) == 0:
        raise ValueError("batch_tokens_list must be non-empty")
    tokens = [_validate_int(m, "batch_tokens", min_value=1) for m in batch_tokens_list]
    cfg = layout if layout is not None else W4A16Layout()
    return peak_tflops, bw_gbs, deq_oh, k, n, tokens, cfg


def analyze_w4a16_roofline(
    hardware: HardwareSpec,
    in_features: int,
    out_features: int,
    batch_tokens_list: Sequence[int],
    layout: W4A16Layout | None = None,
) -> RooflineReport:
    """Compute ideal Roofline estimates for FP16 vs W4A16 linear projection."""
    peak_tflops, bw_gbs, deq_oh, k, n, tokens, cfg = _validate_roofline_inputs(
        hardware, in_features, out_features, batch_tokens_list, layout
    )
    b_w_fp16 = 2.0
    b_w_w4 = cfg.effective_bytes_per_param(k)

    p_fp16 = peak_tflops * 1e12
    p_w4 = p_fp16 / (1.0 + deq_oh)
    bw = bw_gbs * 1e9
    ridge_fp16_ai, ridge_w4_ai = p_fp16 / bw, p_w4 / bw

    crossover_m = (
        _solve_ridge_tokens(ridge_w4_ai, b_w_fp16, k, n)
        if (deq_oh > 0.0 and b_w_w4 < b_w_fp16)
        else None
    )
    points = tuple(
        _evaluate_roofline_point(m, k, n, b_w_w4, p_fp16, p_w4, bw) for m in tokens
    )
    return RooflineReport(
        hardware,
        k,
        n,
        b_w_w4,
        b_w_fp16 / b_w_w4,
        ridge_fp16_ai,
        _solve_ridge_tokens(ridge_fp16_ai, b_w_fp16, k, n),
        _solve_ridge_tokens(ridge_w4_ai, b_w_w4, k, n),
        crossover_m,
        points,
    )


def build_toy_4x4_problem() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Construct the deterministic 4x4 walkthrough layer plus in-dist & OOD inputs.

    Channel 3 (the last column) carries a 10x activation outlier strongly correlated
    with Channel 2 on the calibration set, while its weights have ordinary magnitude.
    On `x_ood`, the correlation between Channel 2 and Channel 3 flips sign.
    """
    weight = np.array(
        [
            [0.62, -0.58, 0.44, 0.27],
            [-0.49, 0.71, -0.35, -0.31],
            [0.53, 0.38, -0.64, 0.24],
            [-0.66, -0.42, 0.51, -0.29],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(20261202)
    n_samples = 64
    z = rng.standard_normal((4, n_samples))
    x_cal: FloatArray = np.empty((4, n_samples), dtype=np.float64)
    x_cal[0] = 0.8 * z[0]
    x_cal[1] = 0.75 * z[0] + 0.35 * z[1]
    x_cal[3] = 10.0 * z[3]
    x_cal[2] = 0.92 * z[3] + 0.20 * z[2]

    # OOD evaluation: Channel 3 remains salient (10x), while Ch2-Ch3 correlation flips.
    z_ood = rng.standard_normal((4, n_samples))
    x_ood: FloatArray = np.empty((4, n_samples), dtype=np.float64)
    x_ood[0] = 0.8 * z_ood[0]
    x_ood[1] = -0.75 * z_ood[0] + 0.35 * z_ood[1]
    x_ood[3] = 10.0 * z_ood[3]
    x_ood[2] = -0.92 * z_ood[3] + 0.20 * z_ood[2]

    return weight, x_cal, x_ood
