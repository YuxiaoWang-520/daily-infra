"""Reference solutions for Section 08.04: FP8 (E4M3/E5M2) and Scaling Strategies.

Exercise 1 uses only the Python standard library (``math``, ``struct``) to
implement bit-exact FP8 E4M3FN and E5M2 decoding and encoding, cross-checked
against PyTorch's native CPU ``torch.float8_e4m3fn`` and ``torch.float8_e5m2``.

Exercise 2 simulates Delayed Scaling (TransformerEngine style), Dynamic
Per-Token Scaling (vLLM style), and Fine-Grained Blockwise Scaling
(DeepSeek-V3 / vLLM / TE ``1x128`` activation + ``128x128`` weight style) using
native PyTorch CPU FP8 casting and explicit K-tile FP32 accumulation.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import torch

FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0
DEFAULT_SCALE_EPS = 1e-12
MAX_DELAYED_MARGIN = 60
_WGMMA_K = 32
# Tolerance above FP8_E4M3_MAX to exclude 1-ULP FP32 division noise when computing
# x / (amax / 448.0) on the exact maximum element itself.
_CLIP_REL_TOL = 1e-5


@dataclass(frozen=True)
class FP8FormatSpec:
    """Immutable specification of an 8-bit floating-point format."""

    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    max_finite: float
    min_normal: float
    min_subnormal: float


E4M3FN_SPEC = FP8FormatSpec(
    name="e4m3fn",
    exp_bits=4,
    mant_bits=3,
    bias=7,
    has_inf=False,
    max_finite=448.0,
    min_normal=2.0**-6,
    min_subnormal=2.0**-9,
)

E5M2_SPEC = FP8FormatSpec(
    name="e5m2",
    exp_bits=5,
    mant_bits=2,
    bias=15,
    has_inf=True,
    max_finite=57344.0,
    min_normal=2.0**-14,
    min_subnormal=2.0**-16,
)

FORMAT_SPECS: dict[str, FP8FormatSpec] = {
    "e4m3fn": E4M3FN_SPEC,
    "e5m2": E5M2_SPEC,
}


def _get_spec(fmt: str) -> FP8FormatSpec:
    if not isinstance(fmt, str) or fmt not in FORMAT_SPECS:
        raise ValueError(
            f"Unsupported FP8 format {fmt!r}; expected 'e4m3fn' or 'e5m2'."
        )
    return FORMAT_SPECS[fmt]


def _validate_positive_int(value: int, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an int (not bool), got {type(value).__name__}."
        )
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _validate_non_negative_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be an int or float (not bool), got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {out}.")
    return out


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be an int or float (not bool), got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}.")
    return out


def _validate_margin(margin: int) -> int:
    if isinstance(margin, bool) or not isinstance(margin, int):
        raise TypeError(
            f"margin must be an int (not bool), got {type(margin).__name__}."
        )
    if margin < 0 or margin > MAX_DELAYED_MARGIN:
        raise ValueError(
            f"margin must be in [0, {MAX_DELAYED_MARGIN}], got {margin!r}."
        )
    return margin


def _validate_byte(byte_val: int) -> int:
    if isinstance(byte_val, bool) or not isinstance(byte_val, int):
        raise TypeError(
            f"byte_val must be an int (not bool), got {type(byte_val).__name__}."
        )
    if byte_val < 0 or byte_val > 255:
        raise ValueError(f"byte_val must be in [0, 255], got {byte_val}.")
    return byte_val


def _validate_real_float(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"value must be an int or float (not bool), got {type(value).__name__}."
        )
    return float(value)


def _float64_sign_bit(x: float) -> int:
    """Extract the exact IEEE 754 sign bit (0 or 1), including for -0.0 and -nan."""
    bits = int(struct.unpack(">Q", struct.pack(">d", x))[0])
    return (bits >> 63) & 1


def _make_signed_nan(sign: int) -> float:
    bits = 0xFFF8000000000000 if sign else 0x7FF8000000000000
    return float(struct.unpack(">d", struct.pack(">Q", bits))[0])


def decode_fp8_byte(byte_val: int, fmt: str) -> float:
    """Decode one unsigned byte (0..255) into a Python float for E4M3FN or E5M2."""
    b = _validate_byte(byte_val)
    spec = _get_spec(fmt)

    sign = (b >> 7) & 1
    exp_mask = (1 << spec.exp_bits) - 1
    mant_mask = (1 << spec.mant_bits) - 1
    exp_field = (b >> spec.mant_bits) & exp_mask
    mant_field = b & mant_mask

    if exp_field == exp_mask:
        if not spec.has_inf:
            if mant_field == mant_mask:
                return _make_signed_nan(sign)
            # E4M3FN uses e=15, m=0..6 as normal finite values (256..448).
        else:
            if mant_field == 0:
                return -math.inf if sign else math.inf
            return _make_signed_nan(sign)

    if exp_field == 0:
        if mant_field == 0:
            return -0.0 if sign else 0.0
        # Subnormal: (-1)^s * 2^(1 - bias) * (m / 2^mant_bits)
        mag = math.ldexp(float(mant_field), 1 - spec.bias - spec.mant_bits)
    else:
        # Normal: (-1)^s * 2^(e - bias) * (1 + m / 2^mant_bits)
        significand = float((1 << spec.mant_bits) + mant_field)
        mag = math.ldexp(significand, exp_field - spec.bias - spec.mant_bits)

    return -mag if sign else mag


def encode_fp8_byte(value: float, fmt: str) -> int:
    """Encode a float into one FP8 byte using IEEE round-to-nearest-even.

    Matches PyTorch CPU semantics:
    - ``e4m3fn`` saturates magnitudes >= 448.0 (including ``±inf``) to
      ``0x7E`` / ``0xFE``.
    - ``e5m2`` overflows magnitudes >= 61440.0 (exact midpoint) to
      ``±inf`` (``0x7C`` / ``0xFC``).
    - ``NaN`` maps to canonical ``0x7F`` / ``0xFF`` preserving the sign bit.
    """
    x = _validate_real_float(value)
    spec = _get_spec(fmt)
    sign = _float64_sign_bit(x)
    sign_shifted = sign << 7

    if math.isnan(x):
        return sign_shifted | 0x7F

    ax = abs(x)
    if ax == 0.0:
        return sign_shifted

    exp_mask = (1 << spec.exp_bits) - 1
    mant_scale = 1 << spec.mant_bits

    if not spec.has_inf:
        if math.isinf(ax) or ax >= spec.max_finite:
            return sign_shifted | 0x7E
    elif math.isinf(ax):
        return sign_shifted | (exp_mask << spec.mant_bits)

    frac, exp2 = math.frexp(ax)
    unbiased_exp = exp2 - 1
    sig = frac * 2.0  # Exact in [1.0, 2.0)
    min_normal_exp = 1 - spec.bias

    if unbiased_exp < min_normal_exp:
        # Exact scaling into units of min_subnormal = 2^(min_normal_exp - mant_bits).
        scaled = math.ldexp(ax, spec.mant_bits - min_normal_exp)
        q = round(scaled)
        if q == 0:
            return sign_shifted
        if q >= mant_scale:
            # Rounded up across the subnormal/normal boundary to e=1, m=0.
            return sign_shifted | (1 << spec.mant_bits)
        return sign_shifted | q

    exp_field = unbiased_exp + spec.bias
    mant_scaled = (sig - 1.0) * mant_scale
    mant_field = round(mant_scaled)
    if mant_field == mant_scale:
        exp_field += 1
        mant_field = 0

    # For e4m3fn, ax < 448.0 guarantees exp_field <= 15 and mant_field <= 6 when
    # exp_field == 15; only formats with Inf can carry into exp_mask here.
    if spec.has_inf and exp_field >= exp_mask:
        return sign_shifted | (exp_mask << spec.mant_bits)

    return sign_shifted | (exp_field << spec.mant_bits) | mant_field


def compare_fp8_int8_point_errors(
    values: Sequence[float] = (0.05, 1.5, 400.0),
    int8_amax: float = 400.0,
) -> list[dict[str, float | str]]:
    """Compare symmetric INT8 vs direct FP8 E4M3FN / E5M2 on concrete values."""
    if not values:
        raise ValueError("values must be non-empty.")
    amax = _validate_positive_finite(int8_amax, "int8_amax")

    int8_scale = amax / 127.0
    rows: list[dict[str, float | str]] = []
    for raw in values:
        x = _validate_real_float(raw)
        if not math.isfinite(x):
            raise ValueError(f"values must be finite, got {x}.")

        q_int8 = max(-127, min(127, round(x / int8_scale)))
        x_int8 = q_int8 * int8_scale

        b_e4m3 = encode_fp8_byte(x, "e4m3fn")
        x_e4m3 = decode_fp8_byte(b_e4m3, "e4m3fn")

        b_e5m2 = encode_fp8_byte(x, "e5m2")
        x_e5m2 = decode_fp8_byte(b_e5m2, "e5m2")

        denom = abs(x) if x != 0.0 else 1.0
        rows.append(
            {
                "input": x,
                "int8_q": int(q_int8),
                "int8_dequant": x_int8,
                "int8_rel_err": abs(x_int8 - x) / denom,
                "e4m3_byte": f"0x{b_e4m3:02x}",
                "e4m3_val": x_e4m3,
                "e4m3_rel_err": abs(x_e4m3 - x) / denom,
                "e5m2_byte": f"0x{b_e5m2:02x}",
                "e5m2_val": x_e5m2,
                "e5m2_rel_err": abs(x_e5m2 - x) / denom,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Exercise 2: Delayed Scaling vs Dynamic Per-Token vs Blockwise FP8 GEMM
# ---------------------------------------------------------------------------


def round_dequant_scale_pow2_ceil(
    scale: torch.Tensor, eps: float = DEFAULT_SCALE_EPS
) -> torch.Tensor:
    """Round a positive dequantization scale (amax / max_fp8) UP to a power of 2.

    Uses exact binary exponent extraction via ``torch.frexp`` / ``torch.ldexp``
    rather than ``exp2(ceil(log2(x)))`` so values at ``nextafter(2^k, +inf)``
    never round down due to float32 ``log2`` rounding noise. Guarantees
    ``pow2_scale >= max(scale, eps)`` so power-of-2 rounding never clips.
    """
    if not isinstance(scale, torch.Tensor):
        raise TypeError("scale must be a torch.Tensor.")
    eps_val = _validate_positive_finite(eps, "eps")
    scale_f32 = scale.to(dtype=torch.float32)
    if not bool(torch.isfinite(scale_f32).all().item()):
        raise ValueError("scale must contain only finite values.")

    clamped = torch.clamp(scale_f32, min=eps_val)
    mant, exp = torch.frexp(clamped)
    pow2_exp = torch.where(mant > 0.5, exp, exp - 1)
    return torch.ldexp(torch.ones_like(clamped), pow2_exp)


@dataclass(frozen=True)
class DelayedScalingState:
    """Immutable state mimicking TransformerEngine's per-tensor DelayedScaling."""

    amax_history: tuple[float, ...]
    dequant_scale: float
    margin: int = 0
    amax_algo: str = "max"
    fp8_max: float = FP8_E4M3_MAX

    def __post_init__(self) -> None:
        if len(self.amax_history) == 0:
            raise ValueError("amax_history must have length >= 1.")
        for idx, item in enumerate(self.amax_history):
            _validate_non_negative_finite(item, f"amax_history[{idx}]")
        _validate_margin(self.margin)
        if self.amax_algo not in ("max", "most_recent"):
            raise ValueError(
                f"amax_algo must be 'max' or 'most_recent', got {self.amax_algo!r}."
            )
        _validate_positive_finite(self.dequant_scale, "dequant_scale")
        _validate_positive_finite(self.fp8_max, "fp8_max")

    @classmethod
    def initialize(
        cls,
        initial_amax: float,
        *,
        history_len: int = 4,
        margin: int = 0,
        amax_algo: str = "max",
        fp8_max: float = FP8_E4M3_MAX,
        eps: float = DEFAULT_SCALE_EPS,
    ) -> DelayedScalingState:
        """Create an initial delayed-scaling state calibrated from a baseline amax."""
        hist_len = _validate_positive_int(history_len, "history_len")
        init_amax = _validate_non_negative_finite(initial_amax, "initial_amax")
        valid_margin = _validate_margin(margin)
        valid_fp8_max = _validate_positive_finite(fp8_max, "fp8_max")
        valid_eps = _validate_positive_finite(eps, "eps")

        scaled_max = valid_fp8_max * (2.0**-valid_margin)
        effective_amax = max(init_amax, valid_eps)
        dequant_scale = effective_amax / scaled_max
        history = (init_amax,) + (0.0,) * (hist_len - 1)
        return cls(
            amax_history=history,
            dequant_scale=dequant_scale,
            margin=valid_margin,
            amax_algo=amax_algo,
            fp8_max=valid_fp8_max,
        )

    def update(
        self, observed_amax: float, *, eps: float = DEFAULT_SCALE_EPS
    ) -> DelayedScalingState:
        """Roll amax_history with ``observed_amax`` and compute next step's scale.

        Matches TransformerEngine ``delayed_scaling.cu``:
        ``quant_scale = (fp8_max * 2^-margin) / amax``, i.e.
        ``dequant_scale = amax / (fp8_max * 2^-margin)``.
        If ``amax == 0``, the previous scale is preserved.
        """
        obs_amax = _validate_non_negative_finite(observed_amax, "observed_amax")
        valid_eps = _validate_positive_finite(eps, "eps")

        rolled = (obs_amax, *self.amax_history[:-1])
        rep_amax = obs_amax if self.amax_algo == "most_recent" else max(rolled)

        scaled_max = self.fp8_max * (2.0**-self.margin)
        if rep_amax > 0.0:
            next_dequant_scale = max(rep_amax, valid_eps) / scaled_max
        else:
            next_dequant_scale = self.dequant_scale

        return DelayedScalingState(
            amax_history=rolled,
            dequant_scale=next_dequant_scale,
            margin=self.margin,
            amax_algo=self.amax_algo,
            fp8_max=self.fp8_max,
        )


def _validate_2d_finite(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}.")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty.")
    t = tensor.to(dtype=torch.float32)
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} must contain only finite values.")
    return t


def _quantize_e4m3_with_scale(
    x: torch.Tensor,
    dequant_scale: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    """Quantize ``x`` to native ``torch.float8_e4m3fn`` and count clip/underflow."""
    scaled = x / dequant_scale
    clip_limit = FP8_E4M3_MAX * (1.0 + _CLIP_REL_TOL)
    clip_count = int((scaled.abs() > clip_limit).sum().item())
    clamped = torch.clamp(scaled, min=-FP8_E4M3_MAX, max=FP8_E4M3_MAX)
    q_fp8 = clamped.to(torch.float8_e4m3fn)
    dequant_nonzero = q_fp8.to(torch.float32) != 0.0
    underflow_count = int(((x != 0.0) & (~dequant_nonzero)).sum().item())
    return q_fp8, clip_count, underflow_count


def quantize_weight_per_tensor(
    weight: torch.Tensor,
    *,
    power_of_2_scale: bool = False,
    eps: float = DEFAULT_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Statically quantize a 2D weight matrix to E4M3FN with one per-tensor scale."""
    w = _validate_2d_finite(weight, "weight")
    eps_val = _validate_positive_finite(eps, "eps")
    amax = w.abs().amax()
    scale = torch.clamp(amax / FP8_E4M3_MAX, min=eps_val)
    if power_of_2_scale:
        scale = round_dequant_scale_pow2_ceil(scale, eps=eps_val)
    w_q, _, _ = _quantize_e4m3_with_scale(w, scale)
    return w_q, scale


def quantize_weight_blockwise(
    weight: torch.Tensor,
    block_size: int = 128,
    *,
    power_of_2_scale: bool = False,
    eps: float = DEFAULT_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Statically quantize weight ``(N, K)`` in ``B x B`` blocks to E4M3FN."""
    w = _validate_2d_finite(weight, "weight")
    bsize = _validate_positive_int(block_size, "block_size")
    eps_val = _validate_positive_finite(eps, "eps")
    n_dim, k_dim = w.shape
    if n_dim % bsize != 0 or k_dim % bsize != 0:
        raise ValueError(
            f"weight shape {(n_dim, k_dim)} must be divisible by block_size={bsize}."
        )

    nb = n_dim // bsize
    kb = k_dim // bsize
    w_blocks = w.view(nb, bsize, kb, bsize)
    block_amax = w_blocks.abs().amax(dim=(1, 3))
    scales = torch.clamp(block_amax / FP8_E4M3_MAX, min=eps_val)
    if power_of_2_scale:
        scales = round_dequant_scale_pow2_ceil(scales, eps=eps_val)

    expanded = scales.view(nb, 1, kb, 1)
    w_q_blocks, _, _ = _quantize_e4m3_with_scale(w_blocks, expanded)
    return w_q_blocks.reshape(n_dim, k_dim), scales


def blockwise_fp8_gemm_cpu(
    x_fp8: torch.Tensor,
    x_scales: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    block_size: int = 128,
) -> torch.Tensor:
    """Reference CPU execution of ``1xB`` x ``BxB`` blockwise FP8 GEMM.

    Explicitly iterates over each K-tile of width ``block_size`` (mirroring
    DeepSeek-V3's ``N_C = 128`` / 4-WGMMA promotion boundary), computes the
    FP8-tile partial product, and promotes it to an FP32 accumulator scaled by
    ``s_A[m, bk] * s_W[bn, bk]``.
    """
    bsize = _validate_positive_int(block_size, "block_size")
    x_f32 = _validate_2d_finite(x_fp8, "x_fp8")
    w_f32 = _validate_2d_finite(w_fp8, "w_fp8")
    xs_f32 = _validate_2d_finite(x_scales, "x_scales")
    ws_f32 = _validate_2d_finite(w_scales, "w_scales")

    m_dim, k_dim = x_f32.shape
    n_dim, k_w = w_f32.shape
    if k_dim != k_w:
        raise ValueError(f"K mismatch: x has {k_dim}, weight has {k_w}.")
    if k_dim % bsize != 0 or n_dim % bsize != 0:
        raise ValueError(
            f"Dimensions N={n_dim}, K={k_dim} must be divisible by {bsize}."
        )

    kb = k_dim // bsize
    nb = n_dim // bsize
    if tuple(xs_f32.shape) != (m_dim, kb):
        raise ValueError(
            f"Expected x_scales shape {(m_dim, kb)}, got {tuple(xs_f32.shape)}."
        )
    if tuple(ws_f32.shape) != (nb, kb):
        raise ValueError(
            f"Expected w_scales shape {(nb, kb)}, got {tuple(ws_f32.shape)}."
        )

    acc = torch.zeros((m_dim, n_dim), dtype=torch.float32)
    for bk in range(kb):
        k0 = bk * bsize
        k1 = k0 + bsize
        x_tile = x_f32[:, k0:k1]
        s_x = xs_f32[:, bk : bk + 1]  # (M, 1)
        for bn in range(nb):
            n0 = bn * bsize
            n1 = n0 + bsize
            w_tile = w_f32[n0:n1, k0:k1]
            # Inner tile product (one K=128 block), then FP32 promotion + rescale.
            partial = x_tile @ w_tile.t()
            acc[:, n0:n1] += partial * (s_x * ws_f32[bn, bk])

    return acc


def _rel_l2_error(approx: torch.Tensor, reference: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(reference).item())
    diff = float(torch.linalg.vector_norm(approx - reference).item())
    if denom == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / denom


def _step_delayed(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    state: DelayedScalingState,
    *,
    power_of_2_scale: bool,
) -> tuple[torch.Tensor, float, int, int, DelayedScalingState]:
    scale_t = torch.tensor(state.dequant_scale, dtype=torch.float32)
    if power_of_2_scale:
        scale_t = round_dequant_scale_pow2_ceil(scale_t)
    x_q, clip_count, underflow_count = _quantize_e4m3_with_scale(x, scale_t)
    approx_y = (x_q.to(torch.float32) @ w_q.to(torch.float32).t()) * (scale_t * w_scale)
    next_state = state.update(float(x.abs().amax().item()))
    return approx_y, float(scale_t.item()), clip_count, underflow_count, next_state


def _step_dynamic_per_token(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    power_of_2_scale: bool,
) -> tuple[torch.Tensor, float, int, int]:
    row_amax = x.abs().amax(dim=1, keepdim=True)
    row_scale = torch.clamp(row_amax / FP8_E4M3_MAX, min=DEFAULT_SCALE_EPS)
    if power_of_2_scale:
        row_scale = round_dequant_scale_pow2_ceil(row_scale)
    x_q, clip_count, underflow_count = _quantize_e4m3_with_scale(x, row_scale)
    approx_y = (x_q.to(torch.float32) @ w_q.to(torch.float32).t()) * (
        row_scale * w_scale
    )
    return approx_y, float(row_scale.amax().item()), clip_count, underflow_count


def _step_blockwise(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    *,
    block_size: int,
    power_of_2_scale: bool,
) -> tuple[torch.Tensor, float, int, int]:
    m_dim, k_dim = x.shape
    kb = k_dim // block_size
    x_blocks = x.view(m_dim, kb, block_size)
    tile_amax = x_blocks.abs().amax(dim=2)
    x_scales = torch.clamp(tile_amax / FP8_E4M3_MAX, min=DEFAULT_SCALE_EPS)
    if power_of_2_scale:
        x_scales = round_dequant_scale_pow2_ceil(x_scales)
    x_q_blocks, clip_count, underflow_count = _quantize_e4m3_with_scale(
        x_blocks, x_scales.unsqueeze(2)
    )
    approx_y = blockwise_fp8_gemm_cpu(
        x_q_blocks.reshape(m_dim, k_dim),
        x_scales,
        w_q,
        w_scales,
        block_size=block_size,
    )
    return approx_y, float(x_scales.amax().item()), clip_count, underflow_count


def _validate_scaling_inputs(
    activations: Sequence[torch.Tensor],
    weight: torch.Tensor,
    strategy: str,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    if not activations:
        raise ValueError("activations sequence must be non-empty.")
    if strategy not in ("delayed", "dynamic_per_token", "blockwise"):
        raise ValueError(
            f"Unsupported strategy {strategy!r}; expected 'delayed', "
            "'dynamic_per_token', or 'blockwise'."
        )
    w = _validate_2d_finite(weight, "weight")
    k_dim = w.shape[1]
    acts = [
        _validate_2d_finite(a, f"activations[{i}]") for i, a in enumerate(activations)
    ]
    for i, x in enumerate(acts):
        if x.shape[1] != k_dim:
            raise ValueError(f"activations[{i}] K={x.shape[1]} != weight K={k_dim}.")
    return acts, w


def _build_step_metric(
    step: int,
    used_scale: float,
    clips: int,
    underflows: int,
    approx_y: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> dict[str, float | int]:
    total_elems = x.numel()
    return {
        "step": step,
        "max_dequant_scale": used_scale,
        "clip_count": clips,
        "clip_rate": clips / total_elems,
        "underflow_count": underflows,
        "underflow_rate": underflows / total_elems,
        "output_rel_l2_error": _rel_l2_error(approx_y, x @ weight.t()),
    }


def _init_scaling_resources(
    acts: Sequence[torch.Tensor],
    w: torch.Tensor,
    strategy: str,
    *,
    block_size: int,
    history_len: int,
    margin: int,
    amax_algo: str,
    power_of_2_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, DelayedScalingState | None]:
    if strategy == "blockwise":
        w_q, w_scale = quantize_weight_blockwise(
            w, block_size=block_size, power_of_2_scale=power_of_2_scale
        )
    else:
        w_q, w_scale = quantize_weight_per_tensor(w, power_of_2_scale=power_of_2_scale)
    if strategy != "delayed":
        return w_q, w_scale, None
    state = DelayedScalingState.initialize(
        float(acts[0].abs().amax().item()),
        history_len=history_len,
        margin=margin,
        amax_algo=amax_algo,
    )
    return w_q, w_scale, state


def simulate_fp8_scaling_sequence(
    activations: Sequence[torch.Tensor],
    weight: torch.Tensor,
    strategy: str,
    *,
    block_size: int = 128,
    history_len: int = 4,
    margin: int = 0,
    amax_algo: str = "max",
    power_of_2_scale: bool = False,
) -> list[dict[str, float | int]]:
    """Simulate multi-step FP8 GEMM under delayed, dynamic per-token, or blockwise."""
    acts, w = _validate_scaling_inputs(activations, weight, strategy)
    w_q, w_scale, state = _init_scaling_resources(
        acts,
        w,
        strategy,
        block_size=block_size,
        history_len=history_len,
        margin=margin,
        amax_algo=amax_algo,
        power_of_2_scale=power_of_2_scale,
    )
    results: list[dict[str, float | int]] = []
    for step, x in enumerate(acts):
        if strategy == "delayed":
            if state is None:
                raise RuntimeError("delayed state was not initialized.")
            approx_y, used_scale, clips, ufs, state = _step_delayed(
                x, w_q, w_scale, state, power_of_2_scale=power_of_2_scale
            )
        elif strategy == "dynamic_per_token":
            approx_y, used_scale, clips, ufs = _step_dynamic_per_token(
                x, w_q, w_scale, power_of_2_scale=power_of_2_scale
            )
        else:
            approx_y, used_scale, clips, ufs = _step_blockwise(
                x,
                w_q,
                w_scale,
                block_size=block_size,
                power_of_2_scale=power_of_2_scale,
            )
        results.append(_build_step_metric(step, used_scale, clips, ufs, approx_y, x, w))
    return results


def build_synthetic_spike_workload(
    *,
    num_steps: int = 6,
    m_tokens: int = 16,
    k_dim: int = 256,
    n_dim: int = 256,
    seed: int = 20260804,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build a deterministic workload with massive cross-block outliers and a spike.

    Why such a large cross-block ratio? Because FP8 E4M3 has a logarithmic grid
    with normal range ``448 / 2^-6 = 28,672x``: small 10x-100x outliers still
    stay inside E4M3's normal regime. Per-token FP8 breaks down when a massive
    outlier channel in block 0 (channels 0..127, ~150 steady / ~2400 on spike)
    coexists with fine-grained quiet channels in block 1 (channels 128..255,
    magnitude ~2.5e-3) whose paired weights are proportionally larger, pushing
    block 1 into E4M3 subnormal/zero underflow unless ``1x128`` block scaling
    isolates the two blocks.
    """
    steps = _validate_positive_int(num_steps, "num_steps", min_value=4)
    tokens = _validate_positive_int(m_tokens, "m_tokens", min_value=4)
    k_size = _validate_positive_int(k_dim, "k_dim", min_value=129)
    n_size = _validate_positive_int(n_dim, "n_dim", min_value=1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int (not bool), got {type(seed).__name__}.")

    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn((n_size, k_size), generator=gen, dtype=torch.float32) * 0.01
    # Compensating larger weight block on channels 128..end so quiet activations
    # carry balanced output energy in Y = X @ W.T (matching real transformer
    # layers where small-scale channels pair with larger weights).
    weight[:, 128:] *= 250.0

    activations: list[torch.Tensor] = []
    for step in range(steps):
        x = torch.randn((tokens, k_size), generator=gen, dtype=torch.float32) * 0.5
        # Massive outlier channels in block 0 (channels 3 and 7): steady ~150.
        x[:, 3] *= 160.0
        x[:, 7] *= 120.0
        # Quiet block 1 (channels 128..end): magnitude ~0.0025 (cross-block ratio
        # > 6e4 in steady state, > 6e5 during step-3 spike).
        x[:, 128:] *= 0.005
        if step == 3:
            # Sudden spike on 4 tokens across outlier channels (~12x jump).
            x[0:4, 3] *= 12.0
            x[0:4, 7] *= 10.0
        activations.append(x)

    return activations, weight


def _truncate_fp32_mantissa(x: torch.Tensor, keep_mantissa_bits: int) -> torch.Tensor:
    """Educational helper: truncate FP32 mantissa bits to emulate narrow accumulator."""
    bits_keep = _validate_positive_int(keep_mantissa_bits, "keep_mantissa_bits")
    if bits_keep > 23:
        raise ValueError(f"keep_mantissa_bits must be in [1, 23], got {bits_keep}.")
    drop = 23 - bits_keep
    if drop == 0:
        return x.clone()
    mask = (~((1 << drop) - 1)) & 0xFFFFFFFF
    bits = x.contiguous().view(torch.int32)
    mask_t = torch.tensor(mask, dtype=torch.int64).to(torch.int32)
    truncated = torch.bitwise_and(bits, mask_t)
    return truncated.view(torch.float32)


def simulate_accumulation_promotion(
    *,
    m_rows: int = 8,
    n_cols: int = 8,
    k_dim: int = 4096,
    promote_interval: int = 128,
    narrow_mantissa_bits: int = 13,
    seed: int = 20261202,
) -> dict[str, float | int]:
    """Pedagogical CPU model: narrow inner accumulation vs K=128 FP32 promotion.

    Note: Simplified software mantissa-truncation model illustrating why
    accumulating thousands of terms in ~14-bit precision (1 implicit + 13
    mantissa bits) drifts compared to promoting partial sums every ``N_C = 128``
    elements into FP32. NOT a bit-exact Hopper WGMMA hardware simulator.
    """
    rows = _validate_positive_int(m_rows, "m_rows")
    cols = _validate_positive_int(n_cols, "n_cols")
    k_size = _validate_positive_int(k_dim, "k_dim")
    interval = _validate_positive_int(promote_interval, "promote_interval")
    mant_bits = _validate_positive_int(narrow_mantissa_bits, "narrow_mantissa_bits")
    if mant_bits > 23:
        raise ValueError(f"narrow_mantissa_bits must be in [1, 23], got {mant_bits}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int (not bool), got {type(seed).__name__}.")
    if interval % _WGMMA_K != 0:
        raise ValueError(
            f"promote_interval={interval} must be a multiple of WGMMA K={_WGMMA_K}."
        )
    if k_size % interval != 0:
        raise ValueError(
            f"k_dim={k_size} must be divisible by promote_interval={interval}."
        )

    gen = torch.Generator().manual_seed(seed)
    a = (torch.randn((rows, k_size), generator=gen, dtype=torch.float32) * 0.5).to(
        torch.float8_e4m3fn
    )
    b = (torch.randn((k_size, cols), generator=gen, dtype=torch.float32) * 0.5).to(
        torch.float8_e4m3fn
    )
    a_f32 = a.to(torch.float32)
    b_f32 = b.to(torch.float32)

    ref_fp64 = (a_f32.to(torch.float64) @ b_f32.to(torch.float64)).to(torch.float32)

    # Model 1: Accumulate every 32-element WGMMA chunk continuously in narrow width.
    acc_narrow = torch.zeros((rows, cols), dtype=torch.float32)
    for k0 in range(0, k_size, _WGMMA_K):
        k_end = min(k0 + _WGMMA_K, k_size)
        chunk = a_f32[:, k0:k_end] @ b_f32[k0:k_end, :]
        acc_narrow = _truncate_fp32_mantissa(acc_narrow + chunk, mant_bits)

    # Model 2: Accumulate WGMMA chunks up to promote_interval narrowly, then promote.
    acc_promoted = torch.zeros((rows, cols), dtype=torch.float32)
    for k_outer in range(0, k_size, interval):
        k_block_end = k_outer + interval
        local_narrow = torch.zeros((rows, cols), dtype=torch.float32)
        for k0 in range(k_outer, k_block_end, _WGMMA_K):
            k_end = min(k0 + _WGMMA_K, k_block_end)
            chunk = a_f32[:, k0:k_end] @ b_f32[k0:k_end, :]
            local_narrow = _truncate_fp32_mantissa(local_narrow + chunk, mant_bits)
        acc_promoted = acc_promoted + local_narrow

    return {
        "k_dim": k_size,
        "promote_interval": interval,
        "narrow_mantissa_bits": mant_bits,
        "continuous_narrow_rel_l2": _rel_l2_error(acc_narrow, ref_fp64),
        "promoted_every_128_rel_l2": _rel_l2_error(acc_promoted, ref_fp64),
    }
