"""Reference answers for Section 11.02: Fused RMSNorm, RoPE, and Linear Cross-Entropy.

All kernels and analytical models run natively on CPU with PyTorch and Python stdlib.
Exercise 1 implements exact tiled/fused forward and backward passes (never materializing
full ``[N, V]`` logits or ``d_logits`` tensors, and preserving ``float64`` precision).
Exercise 2 implements an analytical HBM traffic, peak intermediate memory, and Roofline
model clearly separated from live GPU measurements.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exercises import (
    BYTES_PER_GB as BYTES_PER_GB,
)
from exercises import (
    BYTES_PER_GIB as BYTES_PER_GIB,
)
from exercises import (
    BYTES_PER_KB as BYTES_PER_KB,
)
from exercises import (
    BYTES_PER_MB as BYTES_PER_MB,
)
from exercises import (
    BYTES_PER_MIB as BYTES_PER_MIB,
)
from exercises import (
    FP32_BYTES as FP32_BYTES,
)
from exercises import (
    SUPPORTED_FLOAT_DTYPES as SUPPORTED_FLOAT_DTYPES,
)
from exercises import (
    SUPPORTED_TARGET_DTYPES as SUPPORTED_TARGET_DTYPES,
)
from exercises import (
    FusedLinearCrossEntropyOutput as FusedLinearCrossEntropyOutput,
)
from exercises import (
    FusionCostSummary as FusionCostSummary,
)
from exercises import (
    LinearCEConfig as LinearCEConfig,
)
from exercises import (
    LinearCEMemoryTrafficReport as LinearCEMemoryTrafficReport,
)
from exercises import (
    LinearCEOptions as LinearCEOptions,
)
from exercises import (
    ReductionMode as ReductionMode,
)
from exercises import (
    ResidualRMSNormBackwardOutput as ResidualRMSNormBackwardOutput,
)
from exercises import (
    ResidualRMSNormForwardOutput as ResidualRMSNormForwardOutput,
)
from exercises import (
    RMSNormCostConfig as RMSNormCostConfig,
)
from exercises import (
    RoPEBackwardOutput as RoPEBackwardOutput,
)
from exercises import (
    RoPECostConfig as RoPECostConfig,
)
from exercises import (
    RoPELayout as RoPELayout,
)
from exercises import (
    RoPEOutput as RoPEOutput,
)
from exercises import (
    VocabularySweepRow as VocabularySweepRow,
)

MIN_RMSNORM_NDIM: int = 2
ROPE_VALID_NDIMS: frozenset[int] = frozenset({3, 4})
ROPE_PAIR_WIDTH: int = 2
MATRIX_NDIM: int = 2
VECTOR_NDIM: int = 1
RMSNORM_RESIDUAL_FLOPS_PER_ELEM: int = 5
RMSNORM_ONLY_FLOPS_PER_ELEM: int = 4
RMSNORM_SCALAR_FLOPS_PER_TOK: int = 3
ROPE_FLOPS_PER_ROT_ELEM: int = 3
UNFUSED_ROPE_READ_MULT: int = 5
UNFUSED_ROPE_WRITE_MULT: int = 4
UNFUSED_ROPE_CACHE_READ_MULT: int = 2
UNFUSED_ROPE_INTERMEDIATE_BUFFERS: int = 4
ROPE_WIDENED_IO_MULT: int = 6
UNFUSED_RMSNORM_RES_READ_MULT: int = 4
UNFUSED_RMSNORM_RES_WRITE_MULT: int = 2
UNFUSED_RMSNORM_EAGER_TENSOR_MULT: int = 5
UNFUSED_RMSNORM_EAGER_FP32_MULT: int = 5
FUSED_RMSNORM_RES_IO_MULT: int = 2
UNFUSED_CE_LOGITS_PASSES: int = 6
LIGER_CE_FP32_PASSES: int = 2
LIGER_CE_ACT_PASSES: int = 3
VERL_BWD_DLOGITS_PASSES: int = 3
VERL_FWD_STATS_TENSORS: int = 3
ONLINE_SRAM_SCALAR_TENSORS: int = 3
BASE_HW_MULTIPLIER: int = 3
FULLY_FUSED_HW_MULTIPLIER: int = 4
GEMM_FLOPS_FACTOR: int = 2
UNFUSED_GEMM_COUNT: int = 3
RECOMPUTED_GEMM_COUNT: int = 4
VERL_WEIGHT_PASSES: int = 4
SUITE_SEED: int = 20261202
MS_PER_SECOND: float = 1e3
BYTES_PER_GBPS: float = 1e9
FLOPS_PER_TFLOP: float = 1e12


@dataclass(frozen=True)
class _RawFusionBytes:
    """Internal byte and FLOP inputs shared by RMSNorm and RoPE Roofline builders."""

    operator: str
    unfused_read: int
    unfused_write: int
    unfused_eager_fp32: int
    fused_read: int
    fused_write: int
    unfused_peak_intermediate: int
    fused_peak_intermediate: int
    flops: int
    peak_hbm_bandwidth_gbps: float
    peak_vector_tflops: float


@dataclass(frozen=True)
class _ValidatedLinearCE:
    """Validated inputs and derived dimensions for chunked Linear Cross-Entropy."""

    options: LinearCEOptions
    targets_i64: torch.Tensor
    valid_count: int
    accum_dtype: torch.dtype


def _accum_dtype(*dtypes: torch.dtype) -> torch.dtype:
    """Return float64 when any input is float64, otherwise float32."""
    return torch.float64 if torch.float64 in dtypes else torch.float32


def _validate_bool(value: object, name: str) -> None:
    """Validate that a flag parameter is strictly a Python bool."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _validate_positive_int(value: int, name: str) -> None:
    """Reject non-integer, boolean, or non-positive integer parameters."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_positive_float(value: float, name: str) -> None:
    """Reject boolean, non-finite, or non-positive floating-point parameters."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")


def _validate_same_device(named_tensors: Sequence[tuple[str, torch.Tensor]]) -> None:
    """Ensure all supplied tensors reside on the exact same torch.device."""
    if not named_tensors:
        return
    ref_name, ref_tensor = named_tensors[0]
    if not isinstance(ref_tensor, torch.Tensor):
        raise TypeError(
            f"{ref_name} must be a torch.Tensor, got {type(ref_tensor).__name__}"
        )
    ref_device = ref_tensor.device
    for name, tensor in named_tensors[1:]:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.device != ref_device:
            raise ValueError(
                f"Device mismatch: {name} is on {tensor.device}, "
                f"expected {ref_name} device {ref_device}"
            )


def _validate_float_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate supported floating-point dtype, non-emptiness, and finite values."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in SUPPORTED_FLOAT_DTYPES:
        supported = sorted(str(d) for d in SUPPORTED_FLOAT_DTYPES)
        raise ValueError(
            f"{name} must have a supported float dtype {supported}, got {tensor.dtype}"
        )
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")
    with torch.no_grad():
        all_finite = bool(torch.isfinite(tensor).all().item())
    if not all_finite:
        raise ValueError(f"{name} contains NaN or Inf values")


def _validate_rope_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout,
) -> int:
    """Validate devices, shapes, dtypes, finiteness, and layout for RoPE ops."""
    if layout not in ("neox", "interleaved"):
        raise ValueError(f"layout must be 'neox' or 'interleaved', got {layout!r}")
    _validate_same_device((("query", query), ("key", key), ("cos", cos), ("sin", sin)))
    _validate_float_tensor(query, "query")
    _validate_float_tensor(key, "key")
    _validate_float_tensor(cos, "cos")
    _validate_float_tensor(sin, "sin")

    if query.ndim not in ROPE_VALID_NDIMS:
        raise ValueError(
            "query must have 3 dims [N, H_q, D] or 4 dims [B, S, H_q, D], "
            f"got {tuple(query.shape)}"
        )
    if key.ndim != query.ndim:
        raise ValueError(f"key ndim ({key.ndim}) must match query ndim ({query.ndim})")
    if query.shape[:-2] != key.shape[:-2]:
        raise ValueError(
            f"query leading dims {tuple(query.shape[:-2])} "
            f"must match key {tuple(key.shape[:-2])}"
        )
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(
            f"query head_dim ({query.shape[-1]}) "
            f"must match key head_dim ({key.shape[-1]})"
        )
    if cos.shape != sin.shape:
        raise ValueError(
            f"cos shape {tuple(cos.shape)} must match sin shape {tuple(sin.shape)}"
        )
    if cos.shape[:-1] != query.shape[:-2]:
        raise ValueError(
            f"cos/sin leading dims {tuple(cos.shape[:-1])} "
            f"must match query/key {tuple(query.shape[:-2])}"
        )
    rotary_dim = ROPE_PAIR_WIDTH * cos.shape[-1]
    head_dim = query.shape[-1]
    if rotary_dim <= 0 or rotary_dim > head_dim:
        raise ValueError(
            f"rotary_dim ({rotary_dim}) must satisfy 0 < rotary_dim <= {head_dim}"
        )
    return rotary_dim


def _apply_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout,
    *,
    inverse: bool,
) -> torch.Tensor:
    """Apply forward or inverse (transpose) RoPE rotation in high-precision accum."""
    rotary_dim = ROPE_PAIR_WIDTH * cos.shape[-1]
    head_dim = x.shape[-1]
    acc_dtype = _accum_dtype(x.dtype, cos.dtype, sin.dtype)
    x_rot = x[..., :rotary_dim].to(acc_dtype)
    c = cos.unsqueeze(-2).to(acc_dtype)
    s = sin.unsqueeze(-2).to(acc_dtype)
    if inverse:
        s = -s

    if layout == "neox":
        x1, x2 = torch.chunk(x_rot, ROPE_PAIR_WIDTH, dim=-1)
        o1 = x1 * c - x2 * s
        o2 = x2 * c + x1 * s
        rotated = torch.cat((o1, o2), dim=-1)
    else:
        x1 = x_rot[..., ::ROPE_PAIR_WIDTH]
        x2 = x_rot[..., 1::ROPE_PAIR_WIDTH]
        o1 = x1 * c - x2 * s
        o2 = x2 * c + x1 * s
        rotated = torch.stack((o1, o2), dim=-1).flatten(-2)

    rotated_cast = rotated.to(x.dtype)
    if rotary_dim == head_dim:
        return rotated_cast
    return torch.cat((rotated_cast, x[..., rotary_dim:]), dim=-1)


def fused_residual_rmsnorm_forward(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> ResidualRMSNormForwardOutput:
    """Fused Residual Add + RMSNorm forward pass with FP32/FP64 accumulation."""
    _validate_same_device((("x", x), ("residual", residual), ("weight", weight)))
    _validate_float_tensor(x, "x")
    _validate_float_tensor(residual, "residual")
    _validate_float_tensor(weight, "weight")
    _validate_positive_float(eps, "eps")

    if x.ndim < MIN_RMSNORM_NDIM:
        raise ValueError(
            f"x must have at least {MIN_RMSNORM_NDIM} dims [..., D], "
            f"got {tuple(x.shape)}"
        )
    if residual.shape != x.shape:
        raise ValueError(
            f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}"
        )
    if residual.dtype != x.dtype:
        raise ValueError(
            f"residual dtype ({residual.dtype}) must match x dtype ({x.dtype})"
        )
    if weight.ndim != VECTOR_NDIM or weight.shape[0] != x.shape[-1]:
        raise ValueError(
            f"weight must have shape ({x.shape[-1]},), got {tuple(weight.shape)}"
        )

    orig_dtype = x.dtype
    acc_dtype = _accum_dtype(orig_dtype, weight.dtype)
    s_acc = x.to(acc_dtype) + residual.to(acc_dtype)
    residual_out = s_acc.to(orig_dtype)
    mean_sq = (s_acc * s_acc).mean(dim=-1, keepdim=True)
    rstd_keepdim = torch.rsqrt(mean_sq + float(eps))
    x_hat = s_acc * rstd_keepdim
    norm_out = (x_hat * weight.to(acc_dtype)).to(orig_dtype)
    return ResidualRMSNormForwardOutput(
        norm_out=norm_out,
        residual_out=residual_out,
        rstd=rstd_keepdim.squeeze(-1),
    )


def _validate_matching_grad_tensor(
    grad: torch.Tensor, ref: torch.Tensor, name: str
) -> None:
    """Validate that an upstream gradient tensor matches shape and dtype of ``ref``."""
    if grad.shape != ref.shape:
        raise ValueError(f"{name} shape {tuple(grad.shape)} != {tuple(ref.shape)}")
    if grad.dtype != ref.dtype:
        raise ValueError(f"{name} dtype ({grad.dtype}) must match {ref.dtype}")


def _validate_rmsnorm_backward_inputs(
    d_norm_out: torch.Tensor,
    d_residual_out: torch.Tensor | None,
    residual_out: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
) -> torch.dtype:
    """Validate shapes, dtypes, devices, and positivity for RMSNorm backward."""
    tensors: list[tuple[str, torch.Tensor]] = [
        ("d_norm_out", d_norm_out),
        ("residual_out", residual_out),
        ("rstd", rstd),
        ("weight", weight),
    ]
    if d_residual_out is not None:
        tensors.append(("d_residual_out", d_residual_out))
    _validate_same_device(tensors)
    for name, tensor in tensors:
        _validate_float_tensor(tensor, name)

    if residual_out.ndim < MIN_RMSNORM_NDIM:
        raise ValueError(
            f"residual_out must be >= 2D [..., D], got {tuple(residual_out.shape)}"
        )
    _validate_matching_grad_tensor(d_norm_out, residual_out, "d_norm_out")
    if d_residual_out is not None:
        _validate_matching_grad_tensor(d_residual_out, residual_out, "d_residual_out")

    acc_dtype = _accum_dtype(residual_out.dtype, weight.dtype)
    if rstd.shape != residual_out.shape[:-1]:
        raise ValueError(
            f"rstd shape {tuple(rstd.shape)} "
            f"!= residual_out leading dims {tuple(residual_out.shape[:-1])}"
        )
    if rstd.dtype != acc_dtype:
        raise ValueError(f"rstd must have dtype {acc_dtype}, got {rstd.dtype}")
    with torch.no_grad():
        all_positive = bool((rstd > 0.0).all().item())
    if not all_positive:
        raise ValueError("rstd must contain strictly positive values")
    if weight.ndim != VECTOR_NDIM or weight.shape[0] != residual_out.shape[-1]:
        raise ValueError(
            f"weight shape must be ({residual_out.shape[-1]},), "
            f"got {tuple(weight.shape)}"
        )
    return acc_dtype


def fused_residual_rmsnorm_backward(
    d_norm_out: torch.Tensor,
    d_residual_out: torch.Tensor | None,
    residual_out: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
) -> ResidualRMSNormBackwardOutput:
    """Exact detached backward pass for fused Residual + RMSNorm reusing ``rstd``."""
    acc_dtype = _validate_rmsnorm_backward_inputs(
        d_norm_out, d_residual_out, residual_out, rstd, weight
    )
    with torch.no_grad():
        hidden_size = residual_out.shape[-1]
        s_2d = residual_out.reshape(-1, hidden_size).to(acc_dtype)
        dy_2d = d_norm_out.reshape(-1, hidden_size).to(acc_dtype)
        r_2d = rstd.reshape(-1, 1).to(acc_dtype)
        w_1d = weight.to(acc_dtype)

        x_hat = s_2d * r_2d
        wdy = dy_2d * w_1d
        c1 = (x_hat * wdy).mean(dim=-1, keepdim=True)
        d_sum = (wdy - x_hat * c1) * r_2d
        if d_residual_out is not None:
            d_sum = d_sum + d_residual_out.reshape(-1, hidden_size).to(acc_dtype)

        d_weight = (dy_2d * x_hat).sum(dim=0).to(weight.dtype)
        d_x = d_sum.reshape(residual_out.shape).to(d_norm_out.dtype)
        d_residual = d_x.clone()
    return ResidualRMSNormBackwardOutput(
        d_x=d_x, d_residual=d_residual, d_weight=d_weight
    )


def build_rope_cos_sin_cache(
    max_seq_len: int,
    rotary_dim: int,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin tables of shape [max_seq_len, rotary_dim // 2]."""
    _validate_positive_int(max_seq_len, "max_seq_len")
    _validate_positive_int(rotary_dim, "rotary_dim")
    if rotary_dim % ROPE_PAIR_WIDTH != 0:
        raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
    _validate_positive_float(base, "base")
    if dtype not in SUPPORTED_FLOAT_DTYPES:
        raise ValueError(f"Unsupported floating-point dtype: {dtype}")

    acc_dtype = _accum_dtype(dtype)
    inv_freq = 1.0 / (
        float(base)
        ** (
            torch.arange(0, rotary_dim, ROPE_PAIR_WIDTH, dtype=acc_dtype)
            / float(rotary_dim)
        )
    )
    positions = torch.arange(max_seq_len, dtype=acc_dtype)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def fused_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout = "neox",
) -> RoPEOutput:
    """Fused Q+K Rotary Positional Embedding supporting NeoX and Interleaved layouts."""
    _validate_rope_inputs(query, key, cos, sin, layout)
    q_out = _apply_rope_single(query, cos, sin, layout, inverse=False)
    k_out = _apply_rope_single(key, cos, sin, layout, inverse=False)
    return RoPEOutput(query=q_out, key=k_out)


def fused_rope_backward(
    d_query: torch.Tensor,
    d_key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout = "neox",
) -> RoPEBackwardOutput:
    """Exact detached backward pass for fused Q+K RoPE via inverse rotation (-sin)."""
    _validate_rope_inputs(d_query, d_key, cos, sin, layout)
    with torch.no_grad():
        dq_in = _apply_rope_single(d_query, cos, sin, layout, inverse=True)
        dk_in = _apply_rope_single(d_key, cos, sin, layout, inverse=True)
    return RoPEBackwardOutput(d_query=dq_in, d_key=dk_in)


def _validate_linear_ce_inputs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    options: LinearCEOptions,
) -> _ValidatedLinearCE:
    """Validate all tensors and options for chunked online Linear Cross-Entropy."""
    if not isinstance(options, LinearCEOptions):
        raise TypeError(
            f"options must be LinearCEOptions or None, got {type(options).__name__}"
        )
    _validate_same_device(
        (("hidden", hidden), ("weight", weight), ("targets", targets))
    )
    _validate_float_tensor(hidden, "hidden")
    _validate_float_tensor(weight, "weight")
    if targets.dtype not in SUPPORTED_TARGET_DTYPES:
        raise ValueError(
            f"targets must have dtype torch.int32 or torch.int64, got {targets.dtype}"
        )
    if (
        hidden.ndim != MATRIX_NDIM
        or weight.ndim != MATRIX_NDIM
        or targets.ndim != VECTOR_NDIM
    ):
        raise ValueError(
            "Expected hidden [N, D], weight [V, D], targets [N], got "
            f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    num_tokens, hidden_size = hidden.shape
    vocab_size, weight_hidden_size = weight.shape
    if hidden_size != weight_hidden_size:
        raise ValueError(
            f"hidden dim ({hidden_size}) must match weight dim ({weight_hidden_size})"
        )
    if targets.shape[0] != num_tokens:
        raise ValueError(
            f"targets length ({targets.shape[0]}) must match num_tokens ({num_tokens})"
        )
    _validate_positive_int(options.chunk_tokens, "chunk_tokens")
    _validate_positive_int(options.vocab_block_size, "vocab_block_size")
    if isinstance(options.ignore_index, bool) or not isinstance(
        options.ignore_index, int
    ):
        raise ValueError(
            f"ignore_index must be an integer, got {options.ignore_index!r}"
        )
    if options.reduction not in ("mean", "sum", "none"):
        raise ValueError(
            f"reduction must be 'mean', 'sum', or 'none', got {options.reduction!r}"
        )
    _validate_positive_float(options.temperature, "temperature")
    _validate_bool(options.compute_grads, "compute_grads")

    targets_i64 = targets.to(torch.int64)
    valid_mask_all = targets_i64 != options.ignore_index
    valid_targets = targets_i64[valid_mask_all]
    if valid_targets.numel() > 0:
        min_tgt = int(valid_targets.min().item())
        max_tgt = int(valid_targets.max().item())
        if min_tgt < 0 or max_tgt >= vocab_size:
            raise ValueError(
                f"Non-ignored targets must lie in [0, {vocab_size}), "
                f"got range [{min_tgt}, {max_tgt}]"
            )
    return _ValidatedLinearCE(
        options=options,
        targets_i64=targets_i64,
        valid_count=int(valid_mask_all.sum().item()),
        accum_dtype=_accum_dtype(hidden.dtype, weight.dtype),
    )


def _extract_in_tile_targets(
    tgt_chunk: torch.Tensor,
    valid_chunk: torch.Tensor,
    v_start: int,
    v_end: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (row_idx, local_col_idx) for valid targets falling in [v_start, v_end)."""
    in_tile = valid_chunk & (tgt_chunk >= v_start) & (tgt_chunk < v_end)
    if not bool(in_tile.any().item()):
        return None
    row_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
    return row_idx, tgt_chunk[row_idx] - v_start


def _linear_ce_online_lse_chunk(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    tgt_chunk: torch.Tensor,
    valid_chunk: torch.Tensor,
    options: LinearCEOptions,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute online LogSumExp and per-token loss for one token chunk across vocab."""
    c_len = h_chunk.shape[0]
    vocab_size = weight.shape[0]
    acc_dtype = h_chunk.dtype
    inv_temp = 1.0 / float(options.temperature)

    running_max = torch.full(
        (c_len,), float("-inf"), dtype=acc_dtype, device=h_chunk.device
    )
    running_sum = torch.zeros((c_len,), dtype=acc_dtype, device=h_chunk.device)
    target_logit = torch.zeros((c_len,), dtype=acc_dtype, device=h_chunk.device)
    peak_tile_bytes = 0

    for v_start in range(0, vocab_size, options.vocab_block_size):
        v_end = min(v_start + options.vocab_block_size, vocab_size)
        w_block = weight[v_start:v_end].to(acc_dtype)
        logits_tile = (h_chunk @ w_block.T) * inv_temp
        peak_tile_bytes = max(
            peak_tile_bytes, logits_tile.numel() * logits_tile.element_size()
        )

        tile_max = logits_tile.max(dim=-1).values
        next_max = torch.maximum(running_max, tile_max)
        running_sum = running_sum * torch.exp(running_max - next_max) + torch.exp(
            logits_tile - next_max.unsqueeze(-1)
        ).sum(dim=-1)
        running_max = next_max

        matched = _extract_in_tile_targets(tgt_chunk, valid_chunk, v_start, v_end)
        if matched is not None:
            row_idx, col_idx = matched
            target_logit[row_idx] = logits_tile[row_idx, col_idx]

    lse_chunk = running_max + torch.log(running_sum)
    zero_chunk = torch.zeros_like(lse_chunk)
    loss_chunk = torch.where(valid_chunk, lse_chunk - target_logit, zero_chunk)
    return lse_chunk, loss_chunk, peak_tile_bytes


def _linear_ce_backward_chunk(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    d_weight_acc: torch.Tensor,
    chunk_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    params: tuple[LinearCEOptions, float],
) -> torch.Tensor:
    """Recompute vocab tiles for one token chunk and accumulate d_hidden & d_weight."""
    tgt_chunk, valid_chunk, lse_chunk = chunk_meta
    options, grad_scale = params
    acc_dtype = h_chunk.dtype
    inv_temp = 1.0 / float(options.temperature)
    vocab_size = weight.shape[0]

    token_scale = torch.where(
        valid_chunk,
        torch.full(
            (h_chunk.shape[0],),
            grad_scale * inv_temp,
            dtype=acc_dtype,
            device=h_chunk.device,
        ),
        torch.zeros_like(lse_chunk),
    )
    d_h_chunk = torch.zeros_like(h_chunk)

    for v_start in range(0, vocab_size, options.vocab_block_size):
        v_end = min(v_start + options.vocab_block_size, vocab_size)
        w_block = weight[v_start:v_end].to(acc_dtype)
        logits_tile = (h_chunk @ w_block.T) * inv_temp
        probs_tile = torch.exp(logits_tile - lse_chunk.unsqueeze(-1))

        matched = _extract_in_tile_targets(tgt_chunk, valid_chunk, v_start, v_end)
        if matched is not None:
            row_idx, col_idx = matched
            probs_tile[row_idx, col_idx] -= 1.0

        d_logits_tile = probs_tile * token_scale.unsqueeze(-1)
        d_h_chunk = d_h_chunk + (d_logits_tile @ w_block)
        d_weight_acc[v_start:v_end] = d_weight_acc[v_start:v_end] + (
            d_logits_tile.T @ h_chunk
        )
    return d_h_chunk


def _reduce_per_token_loss(
    per_token_loss: torch.Tensor,
    reduction: ReductionMode,
    valid_count: int,
) -> torch.Tensor:
    """Reduce per-token loss safely without NaN on all-ignored batches."""
    if reduction == "none":
        return per_token_loss
    if reduction == "sum":
        return per_token_loss.sum()
    if valid_count > 0:
        return per_token_loss.sum() / float(valid_count)
    return torch.zeros((), dtype=per_token_loss.dtype, device=per_token_loss.device)


def chunked_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    options: LinearCEOptions | None = None,
) -> FusedLinearCrossEntropyOutput:
    """Chunked + Online Vocab-Tiled Fused Linear Cross-Entropy (detached fwd + bwd).

    Runs strictly under ``torch.no_grad()`` so passing ``requires_grad=True`` inputs
    never retains an ``O(N * V)`` autograd graph. When ``reduction == "none"`` and
    ``compute_grads`` is True, gradients correspond to ``per_token_loss.sum()``.
    """
    eff_options = LinearCEOptions() if options is None else options
    checked = _validate_linear_ce_inputs(hidden, weight, targets, eff_options)
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    acc_dtype = checked.accum_dtype
    grad_scale = (
        (1.0 / float(checked.valid_count))
        if (eff_options.reduction == "mean" and checked.valid_count > 0)
        else (1.0 if checked.valid_count > 0 else 0.0)
    )

    with torch.no_grad():
        per_token_loss = torch.zeros(
            (num_tokens,), dtype=acc_dtype, device=hidden.device
        )
        per_token_lse = torch.zeros(
            (num_tokens,), dtype=acc_dtype, device=hidden.device
        )
        d_hidden_acc: torch.Tensor | None = (
            torch.zeros(
                (num_tokens, hidden_size), dtype=acc_dtype, device=hidden.device
            )
            if eff_options.compute_grads
            else None
        )
        d_weight_acc: torch.Tensor | None = (
            torch.zeros(
                (vocab_size, hidden_size), dtype=acc_dtype, device=weight.device
            )
            if eff_options.compute_grads
            else None
        )
        peak_tile_bytes = 0

        for t_start in range(0, num_tokens, eff_options.chunk_tokens):
            t_end = min(t_start + eff_options.chunk_tokens, num_tokens)
            h_chunk = hidden[t_start:t_end].to(acc_dtype)
            tgt_chunk = checked.targets_i64[t_start:t_end]
            valid_chunk = tgt_chunk != eff_options.ignore_index

            lse_chunk, loss_chunk, chunk_peak = _linear_ce_online_lse_chunk(
                h_chunk, weight, tgt_chunk, valid_chunk, eff_options
            )
            peak_tile_bytes = max(peak_tile_bytes, chunk_peak)
            per_token_lse[t_start:t_end] = lse_chunk
            per_token_loss[t_start:t_end] = loss_chunk

            if (
                not eff_options.compute_grads
                or checked.valid_count == 0
                or d_hidden_acc is None
                or d_weight_acc is None
                or not bool(valid_chunk.any().item())
            ):
                continue

            d_hidden_acc[t_start:t_end] = _linear_ce_backward_chunk(
                h_chunk,
                weight,
                d_weight_acc,
                (tgt_chunk, valid_chunk, lse_chunk),
                (eff_options, grad_scale),
            )

        loss_out = _reduce_per_token_loss(
            per_token_loss, eff_options.reduction, checked.valid_count
        )
        d_hidden_out = (
            d_hidden_acc.to(hidden.dtype) if d_hidden_acc is not None else None
        )
        d_weight_out = (
            d_weight_acc.to(weight.dtype) if d_weight_acc is not None else None
        )

    return FusedLinearCrossEntropyOutput(
        loss=loss_out,
        per_token_lse=per_token_lse,
        d_hidden=d_hidden_out,
        d_weight=d_weight_out,
        valid_tokens=checked.valid_count,
        peak_logits_tile_bytes=peak_tile_bytes,
    )


def _build_fusion_cost_summary(raw: _RawFusionBytes) -> FusionCostSummary:
    """Build a Roofline-annotated ``FusionCostSummary`` from exact byte/FLOP counts."""
    unfused_total = raw.unfused_read + raw.unfused_write
    fused_total = raw.fused_read + raw.fused_write
    bw_bytes_per_sec = raw.peak_hbm_bandwidth_gbps * BYTES_PER_GBPS
    compute_flops_per_sec = raw.peak_vector_tflops * FLOPS_PER_TFLOP

    ridge_point = compute_flops_per_sec / bw_bytes_per_sec
    unfused_ai = float(raw.flops) / float(unfused_total)
    fused_ai = float(raw.flops) / float(fused_total)
    unfused_time_ms = (
        max(unfused_total / bw_bytes_per_sec, raw.flops / compute_flops_per_sec)
        * MS_PER_SECOND
    )
    fused_time_ms = (
        max(fused_total / bw_bytes_per_sec, raw.flops / compute_flops_per_sec)
        * MS_PER_SECOND
    )
    return FusionCostSummary(
        operator=raw.operator,
        evidence_type="analytical_model_only",
        unfused_read_bytes=raw.unfused_read,
        unfused_write_bytes=raw.unfused_write,
        unfused_total_bytes=unfused_total,
        unfused_eager_fp32_cast_bytes=raw.unfused_eager_fp32,
        fused_read_bytes=raw.fused_read,
        fused_write_bytes=raw.fused_write,
        fused_total_bytes=fused_total,
        unfused_peak_intermediate_bytes=raw.unfused_peak_intermediate,
        fused_peak_intermediate_bytes=raw.fused_peak_intermediate,
        flops=raw.flops,
        unfused_arithmetic_intensity=unfused_ai,
        fused_arithmetic_intensity=fused_ai,
        ridge_point_flops_per_byte=ridge_point,
        is_memory_bound_fused=fused_ai < ridge_point,
        bandwidth_traffic_reduction_x=float(unfused_total) / float(fused_total),
        eager_fp32_cast_traffic_reduction_x=float(raw.unfused_eager_fp32)
        / float(fused_total),
        roofline_predicted_speedup_x=unfused_time_ms / fused_time_ms,
        unfused_ideal_time_ms=unfused_time_ms,
        fused_ideal_time_ms=fused_time_ms,
    )


def analyze_rmsnorm_fusion(config: RMSNormCostConfig) -> FusionCostSummary:
    """Analytical HBM traffic, memory, and Roofline model for RMSNorm fusion."""
    _validate_positive_int(config.num_tokens, "num_tokens")
    _validate_positive_int(config.hidden_size, "hidden_size")
    _validate_positive_int(config.element_bytes, "element_bytes")
    _validate_positive_int(config.rstd_bytes, "rstd_bytes")
    _validate_positive_float(config.peak_hbm_bandwidth_gbps, "peak_hbm_bandwidth_gbps")
    _validate_positive_float(config.peak_vector_tflops, "peak_vector_tflops")
    _validate_bool(config.include_residual, "include_residual")

    n = config.num_tokens
    d = config.hidden_size
    tensor_bytes = n * d * config.element_bytes
    weight_bytes = d * config.element_bytes
    rstd_total_bytes = n * config.rstd_bytes
    fp32_or_wider_bytes = max(FP32_BYTES, config.element_bytes)
    fp32_tensor_bytes = n * d * fp32_or_wider_bytes

    if config.include_residual:
        unfused_read = (
            UNFUSED_RMSNORM_RES_READ_MULT * tensor_bytes
            + rstd_total_bytes
            + weight_bytes
        )
        unfused_write = UNFUSED_RMSNORM_RES_WRITE_MULT * tensor_bytes + rstd_total_bytes
        unfused_eager_fp32 = (
            UNFUSED_RMSNORM_EAGER_TENSOR_MULT * tensor_bytes
            + UNFUSED_RMSNORM_EAGER_FP32_MULT * fp32_tensor_bytes
            + UNFUSED_RMSNORM_RES_WRITE_MULT * rstd_total_bytes
            + weight_bytes
        )
        fused_read = FUSED_RMSNORM_RES_IO_MULT * tensor_bytes + weight_bytes
        fused_write = FUSED_RMSNORM_RES_IO_MULT * tensor_bytes + rstd_total_bytes
        unfused_peak_intermediate = tensor_bytes + rstd_total_bytes
        flops = (
            RMSNORM_RESIDUAL_FLOPS_PER_ELEM * n * d + RMSNORM_SCALAR_FLOPS_PER_TOK * n
        )
        op_name = "Residual + RMSNorm (Forward)"
    else:
        unfused_read = (
            FUSED_RMSNORM_RES_IO_MULT * tensor_bytes + rstd_total_bytes + weight_bytes
        )
        unfused_write = tensor_bytes + rstd_total_bytes
        unfused_eager_fp32 = (
            FUSED_RMSNORM_RES_IO_MULT * tensor_bytes
            + UNFUSED_RMSNORM_EAGER_FP32_MULT * fp32_tensor_bytes
            + UNFUSED_RMSNORM_RES_WRITE_MULT * rstd_total_bytes
            + weight_bytes
        )
        fused_read = tensor_bytes + weight_bytes
        fused_write = tensor_bytes + rstd_total_bytes
        unfused_peak_intermediate = rstd_total_bytes
        flops = RMSNORM_ONLY_FLOPS_PER_ELEM * n * d + RMSNORM_SCALAR_FLOPS_PER_TOK * n
        op_name = "RMSNorm Only (Forward)"

    return _build_fusion_cost_summary(
        _RawFusionBytes(
            operator=op_name,
            unfused_read=unfused_read,
            unfused_write=unfused_write,
            unfused_eager_fp32=unfused_eager_fp32,
            fused_read=fused_read,
            fused_write=fused_write,
            unfused_peak_intermediate=unfused_peak_intermediate,
            fused_peak_intermediate=0,
            flops=flops,
            peak_hbm_bandwidth_gbps=config.peak_hbm_bandwidth_gbps,
            peak_vector_tflops=config.peak_vector_tflops,
        )
    )


def analyze_rope_fusion(config: RoPECostConfig) -> FusionCostSummary:
    """Analytical HBM traffic, memory, and Roofline model for fused Q+K RoPE."""
    _validate_positive_int(config.num_tokens, "num_tokens")
    _validate_positive_int(config.num_q_heads, "num_q_heads")
    _validate_positive_int(config.num_kv_heads, "num_kv_heads")
    _validate_positive_int(config.head_dim, "head_dim")
    _validate_positive_int(config.element_bytes, "element_bytes")
    _validate_positive_int(config.cache_bytes, "cache_bytes")
    _validate_positive_float(config.peak_hbm_bandwidth_gbps, "peak_hbm_bandwidth_gbps")
    _validate_positive_float(config.peak_vector_tflops, "peak_vector_tflops")

    eff_rotary_dim = config.head_dim if config.rotary_dim is None else config.rotary_dim
    _validate_positive_int(eff_rotary_dim, "rotary_dim")
    if eff_rotary_dim % ROPE_PAIR_WIDTH != 0 or eff_rotary_dim > config.head_dim:
        raise ValueError(
            f"rotary_dim ({eff_rotary_dim}) must be even "
            f"and <= head_dim ({config.head_dim})"
        )

    total_heads = config.num_q_heads + config.num_kv_heads
    rot_elements = config.num_tokens * total_heads * eff_rotary_dim
    rot_bytes = rot_elements * config.element_bytes
    pass_bytes = (
        config.num_tokens
        * total_heads
        * (config.head_dim - eff_rotary_dim)
        * config.element_bytes
    )
    cos_sin_bytes = config.num_tokens * eff_rotary_dim * config.cache_bytes
    partial_cat_bytes = rot_bytes + pass_bytes if pass_bytes > 0 else 0

    unfused_read = (
        UNFUSED_ROPE_READ_MULT * rot_bytes
        + UNFUSED_ROPE_CACHE_READ_MULT * cos_sin_bytes
        + partial_cat_bytes
    )
    unfused_write = UNFUSED_ROPE_WRITE_MULT * rot_bytes + partial_cat_bytes
    # Three intermediates (rot_x, t1, t2) are each written and read once => 6 transfers.
    fp32_or_wider_bytes = max(FP32_BYTES, config.element_bytes)
    unfused_eager_fp32 = (
        unfused_read
        + unfused_write
        + ROPE_WIDENED_IO_MULT * (rot_elements * fp32_or_wider_bytes - rot_bytes)
    )

    return _build_fusion_cost_summary(
        _RawFusionBytes(
            operator="In-Place Fused Q+K RoPE (Forward)",
            unfused_read=unfused_read,
            unfused_write=unfused_write,
            unfused_eager_fp32=unfused_eager_fp32,
            fused_read=rot_bytes + cos_sin_bytes,
            fused_write=rot_bytes,
            unfused_peak_intermediate=UNFUSED_ROPE_INTERMEDIATE_BUFFERS * rot_bytes,
            fused_peak_intermediate=0,
            flops=ROPE_FLOPS_PER_ROT_ELEM * rot_elements,
            peak_hbm_bandwidth_gbps=config.peak_hbm_bandwidth_gbps,
            peak_vector_tflops=config.peak_vector_tflops,
        )
    )


def analyze_fused_linear_ce_memory_and_traffic(
    config: LinearCEConfig,
) -> LinearCEMemoryTrafficReport:
    """Compare peak logits memory, HBM traffic, and FLOPs across four Linear CE ops.

    Traffic formulas are dtype-consistent closed forms aligned with upstream code:
    - Unfused PyTorch: 6 * FP32 logits/d_logits passes + 3 * (H + W).
    - Liger token-chunked: FP32 chunk logits write+read (2x) + downcast act_dtype
      d_logits write + 2 GEMM reads (3x), plus K chunks reloading W (2K reads) and
      accumulating dW via read-modify-write (2K - 1 passes).
    - veRL default ``_Split_Dlogits_N`` (``lce_cuda.py:1790-1838``): per vocab split
      reads H twice (Triton backward + cuBLAS dW matmul), streams act_dtype _d_logits
      3x, reads/writes W 4x, and includes FP32 ``d_hidden`` ``addmm`` accumulation RMW.
    - Fully fused online tiled (CCE / ``_Total_Fuse_MN``): ideal zero-contention lower
      bound (omits per-tile FP32 ``atomic_add`` RMW amplification).
    """
    _validate_positive_int(config.num_tokens, "num_tokens")
    _validate_positive_int(config.hidden_size, "hidden_size")
    _validate_positive_int(config.vocab_size, "vocab_size")
    _validate_positive_int(config.chunk_tokens, "chunk_tokens")
    _validate_positive_int(config.vocab_block_size, "vocab_block_size")
    _validate_positive_int(config.verl_fwd_vocab_per_split, "verl_fwd_vocab_per_split")
    _validate_positive_int(config.verl_bwd_vocab_per_split, "verl_bwd_vocab_per_split")
    _validate_positive_int(config.act_element_bytes, "act_element_bytes")
    _validate_positive_int(config.logits_fp32_bytes, "logits_fp32_bytes")
    _validate_positive_float(config.peak_hbm_bandwidth_gbps, "peak_hbm_bandwidth_gbps")
    _validate_positive_float(config.peak_tensor_tflops, "peak_tensor_tflops")

    n, d, v = config.num_tokens, config.hidden_size, config.vocab_size
    eff_chunk = min(config.chunk_tokens, n)
    eff_v_block = min(config.vocab_block_size, v)
    eff_verl_bwd_split = min(config.verl_bwd_vocab_per_split, v)
    b_act, b_fp32 = config.act_element_bytes, config.logits_fp32_bytes

    h_bytes = n * d * b_act
    h_fp32_bytes = n * d * b_fp32
    w_bytes = v * d * b_act
    full_logits_fp32 = n * v * b_fp32
    full_logits_act = n * v * b_act

    unfused_peak = ROPE_PAIR_WIDTH * full_logits_fp32
    liger_peak = eff_chunk * v * b_fp32
    fwd_num_splits = math.ceil(v / config.verl_fwd_vocab_per_split)
    verl_fwd_stats_bytes = VERL_FWD_STATS_TENSORS * n * fwd_num_splits * b_fp32
    verl_bwd_dlogits_bytes = n * eff_verl_bwd_split * b_act
    verl_peak = max(verl_fwd_stats_bytes, verl_bwd_dlogits_bytes)
    online_tile_scratch = eff_chunk * eff_v_block * b_fp32
    online_sram_scalars = ONLINE_SRAM_SCALAR_TENSORS * n * b_fp32

    unfused_logits_traffic = UNFUSED_CE_LOGITS_PASSES * full_logits_fp32
    unfused_total_hbm = (
        BASE_HW_MULTIPLIER * (h_bytes + w_bytes) + unfused_logits_traffic
    )

    num_token_chunks = math.ceil(n / eff_chunk)
    liger_w_and_dw_bytes = (FULLY_FUSED_HW_MULTIPLIER * num_token_chunks - 1) * w_bytes
    liger_total_hbm = (
        BASE_HW_MULTIPLIER * h_bytes
        + liger_w_and_dw_bytes
        + LIGER_CE_FP32_PASSES * full_logits_fp32
        + LIGER_CE_ACT_PASSES * full_logits_act
    )

    bwd_num_splits = math.ceil(v / eff_verl_bwd_split)
    if b_act < b_fp32:
        # Matches lce_cuda.py:1669-1678 & 1830-1838 (FP32 d_hidden addmm + final cast)
        verl_h_and_dh_bytes = (
            ROPE_PAIR_WIDTH + ROPE_PAIR_WIDTH * bwd_num_splits
        ) * h_bytes + (
            ROPE_PAIR_WIDTH * bwd_num_splits + ROPE_PAIR_WIDTH
        ) * h_fp32_bytes
    else:
        verl_h_and_dh_bytes = (1 + ROPE_PAIR_WIDTH * bwd_num_splits) * h_bytes + (
            ROPE_PAIR_WIDTH * bwd_num_splits - 1
        ) * h_bytes
    verl_split_total_hbm = (
        verl_h_and_dh_bytes
        + VERL_WEIGHT_PASSES * w_bytes
        + ROPE_PAIR_WIDTH * verl_fwd_stats_bytes
        + VERL_BWD_DLOGITS_PASSES * full_logits_act
    )

    fully_fused_total_hbm = (
        FULLY_FUSED_HW_MULTIPLIER * (h_bytes + w_bytes)
        + ROPE_PAIR_WIDTH * online_sram_scalars
    )

    single_gemm_flops = GEMM_FLOPS_FACTOR * n * d * v
    unfused_gemm_flops = UNFUSED_GEMM_COUNT * single_gemm_flops
    recomputed_gemm_flops = RECOMPUTED_GEMM_COUNT * single_gemm_flops
    unfused_logits_stream_ms = (
        unfused_logits_traffic / (config.peak_hbm_bandwidth_gbps * BYTES_PER_GBPS)
    ) * MS_PER_SECOND
    recompute_extra_gemm_ms = (
        single_gemm_flops / (config.peak_tensor_tflops * FLOPS_PER_TFLOP)
    ) * MS_PER_SECOND

    return LinearCEMemoryTrafficReport(
        evidence_type="analytical_model_only",
        config=config,
        unfused_fwd_logits_bytes=full_logits_fp32,
        unfused_peak_logits_and_grad_bytes=unfused_peak,
        liger_token_chunk_peak_bytes=liger_peak,
        verl_split_dlogits_n_peak_bytes=verl_peak,
        online_tiled_scratch_bytes=online_tile_scratch,
        online_sram_scalar_state_bytes=online_sram_scalars,
        unfused_total_hbm_bytes=unfused_total_hbm,
        liger_chunked_total_hbm_bytes=liger_total_hbm,
        verl_split_n_total_hbm_bytes=verl_split_total_hbm,
        fully_fused_total_hbm_bytes=fully_fused_total_hbm,
        unfused_gemm_flops=unfused_gemm_flops,
        recomputed_gemm_flops=recomputed_gemm_flops,
        recompute_flop_overhead_ratio=float(recomputed_gemm_flops - unfused_gemm_flops)
        / float(unfused_gemm_flops),
        liger_memory_reduction_vs_fwd_bwd_x=float(unfused_peak) / float(liger_peak),
        verl_memory_reduction_vs_fwd_bwd_x=float(unfused_peak) / float(verl_peak),
        online_tile_memory_reduction_vs_fwd_bwd_x=float(unfused_peak)
        / float(online_tile_scratch),
        online_sram_memory_reduction_vs_fwd_bwd_x=float(unfused_peak)
        / float(online_sram_scalars),
        unfused_logits_stream_time_ms=unfused_logits_stream_ms,
        recompute_extra_gemm_time_ms=recompute_extra_gemm_ms,
    )


def sweep_vocab_configs(
    model_specs: Sequence[tuple[str, int, int]] = (
        ("Llama-2 (32K)", 4096, 32000),
        ("Llama-3 (128K)", 4096, 128256),
        ("Qwen2.5/3 (152K)", 4096, 152064),
    ),
    token_counts: Sequence[int] = (4096, 16384, 32768),
    *,
    chunk_tokens: int = 1024,
    vocab_block_size: int = 4096,
) -> list[VocabularySweepRow]:
    """Sweep vocab sizes and microbatch token counts to quantify the logits wall."""
    if not model_specs:
        raise ValueError("model_specs must be non-empty")
    if not token_counts:
        raise ValueError("token_counts must be non-empty")

    rows: list[VocabularySweepRow] = []
    for model_family, hidden_size, vocab_size in model_specs:
        for num_tokens in token_counts:
            report = analyze_fused_linear_ce_memory_and_traffic(
                LinearCEConfig(
                    num_tokens=num_tokens,
                    hidden_size=hidden_size,
                    vocab_size=vocab_size,
                    chunk_tokens=chunk_tokens,
                    vocab_block_size=vocab_block_size,
                )
            )
            rows.append(
                VocabularySweepRow(
                    model_family=model_family,
                    num_tokens=num_tokens,
                    hidden_size=hidden_size,
                    vocab_size=vocab_size,
                    unfused_fwd_logits_gb=round(
                        report.unfused_fwd_logits_bytes / BYTES_PER_GB, 4
                    ),
                    unfused_fwd_logits_gib=round(
                        report.unfused_fwd_logits_bytes / BYTES_PER_GIB, 4
                    ),
                    unfused_fwd_bwd_peak_gb=round(
                        report.unfused_peak_logits_and_grad_bytes / BYTES_PER_GB, 4
                    ),
                    unfused_fwd_bwd_peak_gib=round(
                        report.unfused_peak_logits_and_grad_bytes / BYTES_PER_GIB, 4
                    ),
                    liger_chunk_peak_mb=round(
                        report.liger_token_chunk_peak_bytes / BYTES_PER_MB, 2
                    ),
                    verl_split_n_peak_mb=round(
                        report.verl_split_dlogits_n_peak_bytes / BYTES_PER_MB, 2
                    ),
                    online_tile_peak_mb=round(
                        report.online_tiled_scratch_bytes / BYTES_PER_MB, 2
                    ),
                    online_tile_reduction_vs_fwd_bwd_x=round(
                        report.online_tile_memory_reduction_vs_fwd_bwd_x, 2
                    ),
                )
            )
    return rows


def _verify_rmsnorm_suite(
    gen: torch.Generator,
) -> tuple[dict[str, float], dict[str, float]]:
    """Verify Residual + RMSNorm forward and backward on FP32 and BF16 inputs."""
    n_norm, d_norm, eps = 32, 128, 1e-6
    x_f32 = torch.randn((n_norm, d_norm), generator=gen, dtype=torch.float32)
    r_f32 = torch.randn((n_norm, d_norm), generator=gen, dtype=torch.float32)
    w_f32 = torch.randn((d_norm,), generator=gen, dtype=torch.float32)
    dy_f32 = torch.randn((n_norm, d_norm), generator=gen, dtype=torch.float32)
    dr_f32 = torch.randn((n_norm, d_norm), generator=gen, dtype=torch.float32)

    fwd_f32 = fused_residual_rmsnorm_forward(x_f32, r_f32, w_f32, eps=eps)
    bwd_f32 = fused_residual_rmsnorm_backward(
        dy_f32, dr_f32, fwd_f32.residual_out, fwd_f32.rstd, w_f32
    )
    x_ref = x_f32.clone().requires_grad_(True)
    r_ref = r_f32.clone().requires_grad_(True)
    w_ref = w_f32.clone().requires_grad_(True)
    s_ref = x_ref + r_ref
    y_ref = s_ref * torch.rsqrt(s_ref.pow(2).mean(dim=-1, keepdim=True) + eps) * w_ref
    gx_ref, gr_ref, gw_ref = torch.autograd.grad(
        (y_ref * dy_f32 + s_ref * dr_f32).sum(), (x_ref, r_ref, w_ref)
    )
    fp32_err = {
        "norm_out_max_abs_err": float(
            (fwd_f32.norm_out - y_ref.detach()).abs().max().item()
        ),
        "d_x_max_abs_err": float((bwd_f32.d_x - gx_ref).abs().max().item()),
        "d_residual_max_abs_err": float(
            (bwd_f32.d_residual - gr_ref).abs().max().item()
        ),
        "d_weight_max_abs_err": float((bwd_f32.d_weight - gw_ref).abs().max().item()),
    }

    x_b, r_b, w_b, dy_b = (t.to(torch.bfloat16) for t in (x_f32, r_f32, w_f32, dy_f32))
    fwd_b = fused_residual_rmsnorm_forward(x_b, r_b, w_b, eps=eps)
    bwd_b = fused_residual_rmsnorm_backward(
        dy_b, None, fwd_b.residual_out, fwd_b.rstd, w_b
    )
    xb_ref = x_b.to(torch.float32).requires_grad_(True)
    rb_ref = r_b.to(torch.float32).requires_grad_(True)
    wb_ref = w_b.to(torch.float32).requires_grad_(True)
    sb_ref = xb_ref + rb_ref
    yb_ref = (
        sb_ref * torch.rsqrt(sb_ref.pow(2).mean(dim=-1, keepdim=True) + eps) * wb_ref
    )
    gxb_ref, gwb_ref = torch.autograd.grad(
        (yb_ref * dy_b.to(torch.float32)).sum(), (xb_ref, wb_ref)
    )
    bf16_err = {
        "norm_out_max_abs_err": float(
            (fwd_b.norm_out.to(torch.float32) - yb_ref.detach()).abs().max().item()
        ),
        "d_x_max_abs_err": float(
            (bwd_b.d_x.to(torch.float32) - gxb_ref).abs().max().item()
        ),
        "d_weight_max_abs_err": float(
            (bwd_b.d_weight.to(torch.float32) - gwb_ref).abs().max().item()
        ),
    }
    return fp32_err, bf16_err


def _verify_rope_suite(gen: torch.Generator) -> dict[str, dict[str, float]]:
    """Verify NeoX and Interleaved RoPE against explicit independent autograd ref."""
    seq_len, h_q, h_kv, head_dim, rotary_dim = 16, 8, 2, 64, 32
    cos_cache, sin_cache = build_rope_cos_sin_cache(seq_len, rotary_dim, base=10000.0)
    q_in = torch.randn((seq_len, h_q, head_dim), generator=gen, dtype=torch.float32)
    k_in = torch.randn((seq_len, h_kv, head_dim), generator=gen, dtype=torch.float32)
    dq_out = torch.randn_like(q_in)
    dk_out = torch.randn_like(k_in)

    rope_errors: dict[str, dict[str, float]] = {}
    for layout_lit in ("neox", "interleaved"):
        layout: RoPELayout = "neox" if layout_lit == "neox" else "interleaved"
        rope_fwd = fused_rope_forward(q_in, k_in, cos_cache, sin_cache, layout=layout)
        rope_bwd = fused_rope_backward(
            dq_out, dk_out, cos_cache, sin_cache, layout=layout
        )

        # Independent reference using explicit cosine/sine arithmetic
        q_ref = q_in.clone().requires_grad_(True)
        k_ref = k_in.clone().requires_grad_(True)
        c_b, s_b = cos_cache.unsqueeze(-2), sin_cache.unsqueeze(-2)
        if layout == "neox":
            qr1, qr2 = q_ref[..., :16], q_ref[..., 16:32]
            kr1, kr2 = k_ref[..., :16], k_ref[..., 16:32]
            q_rot_ref = torch.cat((qr1 * c_b - qr2 * s_b, qr2 * c_b + qr1 * s_b), -1)
            k_rot_ref = torch.cat((kr1 * c_b - kr2 * s_b, kr2 * c_b + kr1 * s_b), -1)
        else:
            qr1, qr2 = q_ref[..., :32:2], q_ref[..., 1:32:2]
            kr1, kr2 = k_ref[..., :32:2], k_ref[..., 1:32:2]
            q_rot_ref = torch.stack(
                (qr1 * c_b - qr2 * s_b, qr2 * c_b + qr1 * s_b), -1
            ).flatten(-2)
            k_rot_ref = torch.stack(
                (kr1 * c_b - kr2 * s_b, kr2 * c_b + kr1 * s_b), -1
            ).flatten(-2)
        q_full = torch.cat((q_rot_ref, q_ref[..., 32:]), -1)
        k_full = torch.cat((k_rot_ref, k_ref[..., 32:]), -1)
        gq_ref, gk_ref = torch.autograd.grad(
            (q_full * dq_out).sum() + (k_full * dk_out).sum(), (q_ref, k_ref)
        )
        norm_drift = float(
            (rope_fwd.query.norm(dim=-1) - q_in.norm(dim=-1)).abs().max().item()
        )
        rope_errors[layout_lit] = {
            "d_query_max_abs_err": float(
                (rope_bwd.d_query - gq_ref).abs().max().item()
            ),
            "d_key_max_abs_err": float((rope_bwd.d_key - gk_ref).abs().max().item()),
            "l2_norm_preservation_max_err": norm_drift,
        }
    return rope_errors


def _verify_linear_ce_suite(
    gen: torch.Generator,
) -> tuple[dict[str, object], dict[str, float]]:
    """Verify chunked online Fused Linear CE on FP32 and BF16 inputs."""
    n_tok, d_hid, v_size = 70, 48, 310
    hidden_f32 = torch.randn((n_tok, d_hid), generator=gen, dtype=torch.float32) * 0.5
    weight_f32 = torch.randn((v_size, d_hid), generator=gen, dtype=torch.float32) * 0.5
    targets = torch.randint(0, v_size, (n_tok,), generator=gen, dtype=torch.int64)
    targets[::9] = -100

    opts_f32 = LinearCEOptions(
        chunk_tokens=16,
        vocab_block_size=64,
        ignore_index=-100,
        reduction="mean",
        temperature=1.25,
        compute_grads=True,
    )
    lce_out = chunked_fused_linear_cross_entropy(
        hidden_f32, weight_f32, targets, opts_f32
    )
    h_ref = hidden_f32.clone().requires_grad_(True)
    w_ref = weight_f32.clone().requires_grad_(True)
    ref_loss = F.cross_entropy(
        (h_ref @ w_ref.T) / 1.25, targets, ignore_index=-100, reduction="mean"
    )
    gh_ref, gw_ref = torch.autograd.grad(ref_loss, (h_ref, w_ref))
    if lce_out.d_hidden is None or lce_out.d_weight is None:
        raise RuntimeError("Missing Linear CE gradients")

    full_logits_bytes = n_tok * v_size * FP32_BYTES
    fp32_metrics: dict[str, object] = {
        "loss_value": float(lce_out.loss.item()),
        "loss_max_abs_err": float((lce_out.loss - ref_loss.detach()).abs().item()),
        "d_hidden_max_abs_err": float((lce_out.d_hidden - gh_ref).abs().max().item()),
        "d_weight_max_abs_err": float((lce_out.d_weight - gw_ref).abs().max().item()),
        "valid_tokens": lce_out.valid_tokens,
        "peak_logits_tile_bytes": lce_out.peak_logits_tile_bytes,
        "full_logits_bytes": full_logits_bytes,
        "tile_memory_reduction_x": round(
            float(full_logits_bytes) / float(lce_out.peak_logits_tile_bytes), 2
        ),
    }

    hidden_b = hidden_f32.to(torch.bfloat16)
    weight_b = weight_f32.to(torch.bfloat16)
    opts_b = LinearCEOptions(chunk_tokens=16, vocab_block_size=64, ignore_index=-100)
    lce_b = chunked_fused_linear_cross_entropy(hidden_b, weight_b, targets, opts_b)
    hb_ref = hidden_b.to(torch.float32).requires_grad_(True)
    wb_ref = weight_b.to(torch.float32).requires_grad_(True)
    ref_loss_b = F.cross_entropy(
        hb_ref @ wb_ref.T, targets, ignore_index=-100, reduction="mean"
    )
    ghb_ref, gwb_ref = torch.autograd.grad(ref_loss_b, (hb_ref, wb_ref))
    if lce_b.d_hidden is None or lce_b.d_weight is None:
        raise RuntimeError("Missing BF16 Linear CE gradients")

    bf16_metrics = {
        "loss_max_abs_err": float((lce_b.loss - ref_loss_b.detach()).abs().item()),
        "d_hidden_max_abs_err": float(
            (lce_b.d_hidden.to(torch.float32) - ghb_ref).abs().max().item()
        ),
        "d_weight_max_abs_err": float(
            (lce_b.d_weight.to(torch.float32) - gwb_ref).abs().max().item()
        ),
    }
    return fp32_metrics, bf16_metrics


def run_exercise1_suite() -> dict[str, object]:
    """Run deterministic CPU numerical and autograd verification for Exercise 1."""
    gen = torch.Generator().manual_seed(SUITE_SEED)
    rmsnorm_fp32, rmsnorm_bf16 = _verify_rmsnorm_suite(gen)
    rope_fp32 = _verify_rope_suite(gen)
    lce_fp32, lce_bf16 = _verify_linear_ce_suite(gen)
    return {
        "evidence_type": "cpu_pytorch_numerical_and_autograd_verification",
        "rmsnorm_fp32": rmsnorm_fp32,
        "rmsnorm_bf16": rmsnorm_bf16,
        "rope_fp32": rope_fp32,
        "linear_cross_entropy_fp32": lce_fp32,
        "linear_cross_entropy_bf16": lce_bf16,
    }


def _format_fusion_summary(summary: FusionCostSummary) -> dict[str, object]:
    """Serialize a FusionCostSummary into rounded report metrics."""
    return {
        "operator": summary.operator,
        "unfused_total_mb": round(summary.unfused_total_bytes / BYTES_PER_MB, 2),
        "unfused_eager_fp32_cast_mb": round(
            summary.unfused_eager_fp32_cast_bytes / BYTES_PER_MB, 2
        ),
        "fused_total_mb": round(summary.fused_total_bytes / BYTES_PER_MB, 2),
        "unfused_peak_intermediate_mb": round(
            summary.unfused_peak_intermediate_bytes / BYTES_PER_MB, 2
        ),
        "fused_peak_intermediate_mb": round(
            summary.fused_peak_intermediate_bytes / BYTES_PER_MB, 2
        ),
        "bandwidth_traffic_reduction_x": round(
            summary.bandwidth_traffic_reduction_x, 3
        ),
        "eager_fp32_cast_traffic_reduction_x": round(
            summary.eager_fp32_cast_traffic_reduction_x, 3
        ),
        "fused_arithmetic_intensity": round(summary.fused_arithmetic_intensity, 4),
        "is_memory_bound_fused": summary.is_memory_bound_fused,
        "unfused_ideal_time_ms": round(summary.unfused_ideal_time_ms, 4),
        "fused_ideal_time_ms": round(summary.fused_ideal_time_ms, 4),
    }


def _format_linear_ce_report(report: LinearCEMemoryTrafficReport) -> dict[str, object]:
    """Serialize a LinearCEMemoryTrafficReport into rounded report metrics."""
    return {
        "unfused_fwd_logits_gb": round(
            report.unfused_fwd_logits_bytes / BYTES_PER_GB, 4
        ),
        "unfused_fwd_logits_gib": round(
            report.unfused_fwd_logits_bytes / BYTES_PER_GIB, 4
        ),
        "unfused_fwd_bwd_peak_gb": round(
            report.unfused_peak_logits_and_grad_bytes / BYTES_PER_GB, 4
        ),
        "unfused_fwd_bwd_peak_gib": round(
            report.unfused_peak_logits_and_grad_bytes / BYTES_PER_GIB, 4
        ),
        "liger_token_chunk_peak_mb": round(
            report.liger_token_chunk_peak_bytes / BYTES_PER_MB, 2
        ),
        "verl_split_dlogits_n_peak_mb": round(
            report.verl_split_dlogits_n_peak_bytes / BYTES_PER_MB, 2
        ),
        "online_tiled_scratch_mb": round(
            report.online_tiled_scratch_bytes / BYTES_PER_MB, 2
        ),
        "online_sram_scalar_state_kb": round(
            report.online_sram_scalar_state_bytes / BYTES_PER_KB, 2
        ),
        "unfused_total_hbm_gb": round(report.unfused_total_hbm_bytes / BYTES_PER_GB, 3),
        "liger_chunked_total_hbm_gb": round(
            report.liger_chunked_total_hbm_bytes / BYTES_PER_GB, 3
        ),
        "verl_split_n_total_hbm_gb": round(
            report.verl_split_n_total_hbm_bytes / BYTES_PER_GB, 3
        ),
        "fully_fused_total_hbm_gb": round(
            report.fully_fused_total_hbm_bytes / BYTES_PER_GB, 3
        ),
        "liger_memory_reduction_vs_fwd_bwd_x": round(
            report.liger_memory_reduction_vs_fwd_bwd_x, 2
        ),
        "verl_memory_reduction_vs_fwd_bwd_x": round(
            report.verl_memory_reduction_vs_fwd_bwd_x, 2
        ),
        "online_tile_memory_reduction_vs_fwd_bwd_x": round(
            report.online_tile_memory_reduction_vs_fwd_bwd_x, 2
        ),
        "online_sram_memory_reduction_vs_fwd_bwd_x": round(
            report.online_sram_memory_reduction_vs_fwd_bwd_x, 1
        ),
        "recompute_flop_overhead_ratio": round(report.recompute_flop_overhead_ratio, 4),
        "unfused_logits_stream_time_ms": round(report.unfused_logits_stream_time_ms, 3),
        "recompute_extra_gemm_time_ms": round(report.recompute_extra_gemm_time_ms, 3),
    }


def run_exercise2_suite() -> dict[str, object]:
    """Run analytical Qwen-scale byte ledger, Roofline analysis, and vocab sweep."""
    rmsnorm_qwen = analyze_rmsnorm_fusion(
        RMSNormCostConfig(num_tokens=16384, hidden_size=4096)
    )
    rope_qwen = analyze_rope_fusion(
        RoPECostConfig(
            num_tokens=16384,
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            rotary_dim=128,
        )
    )
    lce_qwen = analyze_fused_linear_ce_memory_and_traffic(
        LinearCEConfig(num_tokens=16384, hidden_size=4096, vocab_size=152064)
    )
    sweep_rows = sweep_vocab_configs()

    return {
        "evidence_type": "analytical_model_only",
        "hardware_reference_parameters": {
            "reference_gpu": (
                "NVIDIA H100 SXM5 (analytical datasheet spec, not live GPU benchmark)"
            ),
            "peak_hbm3_bandwidth_gbps": 3350.0,
            "peak_bf16_tensor_tflops": 989.0,
            "peak_fp32_vector_tflops": 67.0,
        },
        "qwen_scale_rmsnorm": _format_fusion_summary(rmsnorm_qwen),
        "qwen_scale_rope": _format_fusion_summary(rope_qwen),
        "qwen_scale_linear_ce": _format_linear_ce_report(lce_qwen),
        "vocab_sweep": [
            {
                "model_family": row.model_family,
                "num_tokens": row.num_tokens,
                "hidden_size": row.hidden_size,
                "vocab_size": row.vocab_size,
                "unfused_fwd_logits_gb": row.unfused_fwd_logits_gb,
                "unfused_fwd_logits_gib": row.unfused_fwd_logits_gib,
                "unfused_fwd_bwd_peak_gb": row.unfused_fwd_bwd_peak_gb,
                "unfused_fwd_bwd_peak_gib": row.unfused_fwd_bwd_peak_gib,
                "liger_chunk_peak_mb": row.liger_chunk_peak_mb,
                "verl_split_n_peak_mb": row.verl_split_n_peak_mb,
                "online_tile_peak_mb": row.online_tile_peak_mb,
                "online_tile_reduction_vs_fwd_bwd_x": (
                    row.online_tile_reduction_vs_fwd_bwd_x
                ),
            }
            for row in sweep_rows
        ],
    }
