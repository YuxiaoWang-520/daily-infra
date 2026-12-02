"""Reference implementation for Section 08.06: KV Cache Quantization & Serving.

Covers:
1. Exercise 1: Paged FP8 (`float8_e4m3fn` / `float8_e5m2`) `reshape_and_cache`
   and paged GQA decode attention with `k_scale`/`v_scale`, uncalibrated
   `scale=1.0` clipping vs calibrated static per-tensor/per-head scales, and
   KIVI/KVQuant-style asymmetric INT4 (per-channel K + streaming residual
   buffer + pre-RoPE vs post-RoPE + attention-sink preservation vs per-token V).
2. Exercise 2: Per-GPU KV Cache capacity & Decode HBM read-volume ledger
   (accounting for scale metadata, skip layers, alignment, and tail-block
   fragmentation) plus Prefix Cache hash-chain isolation across KV dtypes,
   scale policies, calibration versions, and multi-tenant salts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from exercises import (
    INT4Axis,
    KVCapacityLedger,
    KVFormatFingerprint,
    KVQuantStorageSpec,
    ModelKVGeometry,
)

FP8_E4M3_MAX: float = float(torch.finfo(torch.float8_e4m3fn).max)
FP8_E5M2_MAX: float = float(torch.finfo(torch.float8_e5m2).max)
DEFAULT_NONE_HASH_SEED: str = "vllm-none-hash"
_SUPPORTED_FP8_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
_INTEGER_INDEX_DTYPES = frozenset(
    {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64}
)


@dataclass(frozen=True)
class AttentionErrorMetrics:
    """Accuracy, per-head diagnostics, token coverage, and clipping metrics."""

    mode: str
    k_rel_l2: float
    k_head_rel_l2: tuple[float, ...]
    v_rel_l2: float
    k_clip_ratio: float
    v_clip_ratio: float
    k_quantized_tokens: int
    v_quantized_tokens: int
    output_rel_l2: float
    output_cos_sim: float
    max_attn_weight_diff: float
    sink_weight_abs_error: float


@dataclass(frozen=True)
class PrefixLookupResult:
    """Outcome of looking up and inserting a request's full blocks in a cache pool."""

    total_full_blocks: int
    matched_blocks: int
    inserted_blocks: int
    silent_format_aliases: int
    tenant_leaks: int


@dataclass(frozen=True)
class _ReferenceAttention:
    """Full-precision reference tensors for Exercise 1 comparisons."""

    k_ref: torch.Tensor
    v_ref: torch.Tensor
    out_ref: torch.Tensor
    probs_ref: torch.Tensor


@dataclass(frozen=True)
class _CandidateAttention:
    """Quantized candidate tensors and diagnostic counters for one mode."""

    mode: str
    k_hat: torch.Tensor
    v_hat: torch.Tensor
    out_hat: torch.Tensor
    probs_hat: torch.Tensor
    k_quantized_tokens: int
    v_quantized_tokens: int
    k_clip_ratio: float = 0.0
    v_clip_ratio: float = 0.0


@dataclass(frozen=True)
class _PagedLayout:
    """Non-contiguous physical page assignment and padded inputs for FP8 tests."""

    num_blocks: int
    block_size: int
    phys_order: tuple[int, ...]
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    k_padded: torch.Tensor
    v_padded: torch.Tensor


def _fp8_max(dtype: torch.dtype) -> float:
    if dtype not in _SUPPORTED_FP8_DTYPES:
        raise ValueError(f"Unsupported FP8 dtype: {dtype}")
    return float(torch.finfo(dtype).max)


def _require_integer_tensor(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in _INTEGER_INDEX_DTYPES:
        raise ValueError(f"{name} must have an integer dtype, got {tensor.dtype}")


def _validate_positive_scale(
    scale: torch.Tensor,
    name: str,
    num_kv_heads: int,
) -> torch.Tensor:
    """Validate scalar [1]/() or per-head [num_kv_heads] scale matching vLLM."""
    if not isinstance(scale, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    scale_f = scale.to(dtype=torch.float32)
    if scale_f.ndim == 0:
        scale_f = scale_f.reshape(1)
    if scale_f.ndim != 1 or scale_f.numel() not in (1, num_kv_heads):
        raise ValueError(
            f"{name} must have shape (), (1,), or ({num_kv_heads},); "
            f"got {tuple(scale.shape)}"
        )
    if not bool(torch.isfinite(scale_f).all()):
        raise ValueError(f"{name} must contain only finite values")
    if not bool((scale_f > 0.0).all()):
        raise ValueError(f"{name} must be strictly positive")
    return scale_f


def calibrate_static_kv_scales(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    per_head: bool = False,
    percentile: float = 1.0,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    min_scale: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate static FP8 scales (`absmax / fp8_max`) from calibration K/V."""
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must be 3D [T, num_kv_heads, head_dim]")
    if key.shape != value.shape:
        raise ValueError(
            f"key shape {tuple(key.shape)} != value shape {tuple(value.shape)}"
        )
    if key.numel() == 0:
        raise ValueError("key and value must be non-empty")
    if not (bool(torch.isfinite(key).all()) and bool(torch.isfinite(value).all())):
        raise ValueError("key and value must contain only finite values")
    if not (math.isfinite(percentile) and 0.0 < percentile <= 1.0):
        raise ValueError(f"percentile must be finite and in (0, 1], got {percentile}")
    if not (math.isfinite(min_scale) and min_scale > 0.0):
        raise ValueError(f"min_scale must be finite and positive, got {min_scale}")

    fp8_max = _fp8_max(fp8_dtype)
    k_abs = key.to(torch.float32).abs()
    v_abs = value.to(torch.float32).abs()

    def _reduce(abs_t: torch.Tensor) -> torch.Tensor:
        if per_head:
            flat = abs_t.permute(1, 0, 2).reshape(abs_t.shape[1], -1)
            stat = (
                flat.max(dim=-1).values
                if percentile == 1.0
                else torch.quantile(flat, percentile, dim=-1)
            )
            return torch.clamp(stat / fp8_max, min=min_scale)
        flat = abs_t.reshape(-1)
        stat = flat.max() if percentile == 1.0 else torch.quantile(flat, percentile)
        return torch.clamp(stat / fp8_max, min=min_scale).reshape(1)

    return _reduce(k_abs), _reduce(v_abs)


def reshape_and_cache_fp8(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[float, float]:
    """Quantize K/V using `clamp(x / scale)` and scatter into paged FP8 NHD blocks.

    Mirrors vLLM `reshape_and_cache_flash_kernel` + `fp8::scaled_convert`:
    - `slot_mapping[t] < 0` marks padded tokens (CUDA Graph padding) and is skipped.
    - `block_idx = slot // block_size`, `block_offset = slot % block_size`.
    - Supports per-tensor `[1]` and per-head `[num_kv_heads]` scales.
    """
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must be 3D [T, num_kv_heads, head_dim]")
    if key.shape != value.shape:
        raise ValueError("key and value must have matching shapes")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "key_cache and value_cache must be 4D "
            "[num_blocks, block_size, num_kv_heads, head_dim]"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError("key_cache and value_cache must have matching shapes")
    if key_cache.dtype != fp8_dtype or value_cache.dtype != fp8_dtype:
        raise ValueError(f"cache tensors must have dtype {fp8_dtype}")
    if slot_mapping.ndim != 1:
        raise ValueError("slot_mapping must be 1D [num_actual_tokens]")
    _require_integer_tensor(slot_mapping, "slot_mapping")

    num_actual_tokens = slot_mapping.shape[0]
    if num_actual_tokens > key.shape[0]:
        raise ValueError(
            f"slot_mapping len ({num_actual_tokens}) > key tokens ({key.shape[0]})"
        )

    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape
    if num_blocks <= 0 or block_size <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("cache dimensions must all be positive")
    if key.shape[1] != num_kv_heads or key.shape[2] != head_dim:
        raise ValueError("key/value head geometry does not match cache tensors")

    k_scale_f = _validate_positive_scale(k_scale, "k_scale", num_kv_heads).reshape(
        1, -1, 1
    )
    v_scale_f = _validate_positive_scale(v_scale, "v_scale", num_kv_heads).reshape(
        1, -1, 1
    )
    fp8_max = _fp8_max(fp8_dtype)

    slots = slot_mapping.to(dtype=torch.int64)
    valid_mask = slots >= 0
    if not bool(valid_mask.any()):
        return 0.0, 0.0

    valid_slots = slots[valid_mask]
    total_slots = num_blocks * block_size
    if bool((valid_slots >= total_slots).any()):
        raise ValueError(f"slot_mapping contains slot >= total_slots ({total_slots})")

    valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    k_src = key[valid_indices].to(torch.float32)
    v_src = value[valid_indices].to(torch.float32)
    if not (bool(torch.isfinite(k_src).all()) and bool(torch.isfinite(v_src).all())):
        raise ValueError("non-padded key and value tokens must contain finite values")

    k_valid = k_src / k_scale_f
    v_valid = v_src / v_scale_f

    k_clip_ratio = float((k_valid.abs() > fp8_max).to(torch.float32).mean().item())
    v_clip_ratio = float((v_valid.abs() > fp8_max).to(torch.float32).mean().item())

    k_q = k_valid.clamp(-fp8_max, fp8_max).to(fp8_dtype)
    v_q = v_valid.clamp(-fp8_max, fp8_max).to(fp8_dtype)

    block_ids = torch.div(valid_slots, block_size, rounding_mode="floor")
    block_offsets = valid_slots % block_size
    key_cache[block_ids, block_offsets] = k_q
    value_cache[block_ids, block_offsets] = v_q

    return k_clip_ratio, v_clip_ratio


def paged_attention_fp8_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather paged FP8 K/V blocks via block_tables, descale, and run GQA attention.

    Dequantization follows vLLM convention: `x_hat = float(q_fp8) * scale`.
    """
    if query.ndim != 3:
        raise ValueError("query must have shape [batch, num_q_heads, head_dim]")
    if (
        key_cache.ndim != 4
        or value_cache.ndim != 4
        or key_cache.shape != value_cache.shape
    ):
        raise ValueError(
            "key_cache and value_cache must match [num_blocks, block_size, Hkv, D]"
        )
    if (
        key_cache.dtype not in _SUPPORTED_FP8_DTYPES
        or value_cache.dtype != key_cache.dtype
    ):
        raise ValueError(
            "key_cache and value_cache must share a supported FP8 dtype; "
            f"got {key_cache.dtype} and {value_cache.dtype}"
        )
    if block_tables.ndim != 2 or seq_lens.ndim != 1:
        raise ValueError("block_tables must be 2D and seq_lens must be 1D")
    _require_integer_tensor(block_tables, "block_tables")
    _require_integer_tensor(seq_lens, "seq_lens")

    batch, num_q_heads, head_dim = query.shape
    num_blocks, block_size, num_kv_heads, cache_head_dim = key_cache.shape
    if (
        batch <= 0
        or num_q_heads <= 0
        or head_dim <= 0
        or num_blocks <= 0
        or block_size <= 0
        or num_kv_heads <= 0
    ):
        raise ValueError("query and cache dimensions must all be positive")
    if head_dim != cache_head_dim:
        raise ValueError("query head_dim does not match cache head_dim")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads for GQA")
    if block_tables.shape[0] != batch or seq_lens.shape[0] != batch:
        raise ValueError("batch mismatch across query, block_tables, and seq_lens")

    k_scale_f = _validate_positive_scale(k_scale, "k_scale", num_kv_heads).reshape(
        1, -1, 1
    )
    v_scale_f = _validate_positive_scale(v_scale, "v_scale", num_kv_heads).reshape(
        1, -1, 1
    )

    max_seq_len = int(seq_lens.max().item())
    if max_seq_len <= 0:
        raise ValueError("seq_lens must contain positive lengths")

    group_repeat = num_q_heads // num_kv_heads
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    outputs = torch.zeros((batch, num_q_heads, head_dim), dtype=torch.float32)
    attn_weights = torch.zeros((batch, num_q_heads, max_seq_len), dtype=torch.float32)

    for b in range(batch):
        seq_len = int(seq_lens[b].item())
        if seq_len <= 0:
            raise ValueError(f"seq_lens[{b}] must be positive, got {seq_len}")
        needed_blocks = math.ceil(seq_len / block_size)
        if needed_blocks > block_tables.shape[1]:
            raise ValueError(f"block_tables width too small for seq_len={seq_len}")

        positions = torch.arange(seq_len, dtype=torch.int64)
        logical_blocks = torch.div(positions, block_size, rounding_mode="floor")
        offsets = positions % block_size
        phys_blocks = block_tables[b, logical_blocks].to(dtype=torch.int64)
        if bool((phys_blocks < 0).any()) or bool((phys_blocks >= num_blocks).any()):
            raise ValueError(f"Invalid physical block id in block_tables[{b}]")

        k_hat = key_cache[phys_blocks, offsets].to(torch.float32) * k_scale_f
        v_hat = value_cache[phys_blocks, offsets].to(torch.float32) * v_scale_f

        k_gqa = k_hat.permute(1, 0, 2).repeat_interleave(group_repeat, dim=0)
        v_gqa = v_hat.permute(1, 0, 2).repeat_interleave(group_repeat, dim=0)
        q_b = query[b].to(torch.float32)

        logits = torch.einsum("hd,hsd->hs", q_b, k_gqa) * inv_sqrt_d
        probs = torch.softmax(logits, dim=-1)
        out_b = torch.einsum("hs,hsd->hd", probs, v_gqa)

        outputs[b] = out_b
        attn_weights[b, :, :seq_len] = probs

    return outputs, attn_weights


def apply_rope(x: torch.Tensor, *, base: float = 10000.0) -> torch.Tensor:
    """Apply standard pairwise RoPE to `[seq_len, num_heads, head_dim]`."""
    if x.ndim != 3:
        raise ValueError("apply_rope expects 3D [seq_len, num_heads, even_head_dim]")
    seq_len, num_heads, head_dim = x.shape
    if seq_len <= 0 or num_heads <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("apply_rope requires positive dims and even head_dim")
    if not (math.isfinite(base) and base > 0.0):
        raise ValueError(f"base must be finite and positive, got {base}")

    half = head_dim // 2
    positions = torch.arange(seq_len, dtype=torch.float32).unsqueeze(-1)
    freqs = 1.0 / (
        base ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim)
    )
    angles = positions * freqs
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)

    xf = x.to(torch.float32)
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def _quant_dequant_int4_grouped(
    chunk: torch.Tensor, *, reduce_dim: int
) -> torch.Tensor:
    """Asymmetric 4-bit min-max quantize-dequantize along `reduce_dim`."""
    qmax = 15.0
    t_min = chunk.min(dim=reduce_dim, keepdim=True).values
    t_max = chunk.max(dim=reduce_dim, keepdim=True).values
    step = torch.clamp((t_max - t_min) / qmax, min=1e-8)
    q = torch.round((chunk - t_min) / step).clamp(0.0, qmax)
    return q * step + t_min


def count_int4_quantized_tokens(
    seq_len: int,
    *,
    axis: INT4Axis,
    group_size: int,
    residual_len: int = 0,
    sink_tokens: int = 0,
) -> int:
    """Return how many tokens are quantized (excluding sink & streaming residual)."""
    quant_end = max(sink_tokens, seq_len - residual_len)
    available = max(0, quant_end - sink_tokens)
    if axis == "per_channel":
        return (available // group_size) * group_size
    return available


def asymmetric_int4_quant_dequant(
    tensor: torch.Tensor,
    *,
    axis: INT4Axis,
    group_size: int,
    residual_len: int = 0,
    sink_tokens: int = 0,
) -> torch.Tensor:
    """Simulate KIVI/KVQuant-style asymmetric 4-bit quantization on `[T, Hkv, D]`.

    - `sink_tokens`: leading tokens kept in full precision (KVQuant §3.5).
    - `residual_len`: trailing streaming buffer kept in full precision (KIVI §3.3).
    - `axis="per_channel"`: quantize along the token axis in full groups of
      `group_size`; any trailing remainder tokens stay in the residual buffer.
    - `axis="per_token"`: quantize along the channel (`head_dim`) axis in groups
      of `group_size` (must divide `head_dim`).
    """
    if tensor.ndim != 3:
        raise ValueError("tensor must have shape [seq_len, num_kv_heads, head_dim]")
    seq_len, num_kv_heads, head_dim = tensor.shape
    if seq_len <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("tensor dimensions must all be positive")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("tensor must contain only finite values")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if residual_len < 0 or sink_tokens < 0:
        raise ValueError("residual_len and sink_tokens must be non-negative")
    if axis not in ("per_channel", "per_token"):
        raise ValueError(f"Unsupported axis: {axis!r}")
    if axis == "per_token" and head_dim % group_size != 0:
        raise ValueError(
            f"head_dim ({head_dim}) must be divisible by group_size ({group_size})"
        )

    out = tensor.to(torch.float32).clone()
    quant_end = max(sink_tokens, seq_len - residual_len)
    if quant_end <= sink_tokens:
        return out

    if axis == "per_channel":
        num_groups = (quant_end - sink_tokens) // group_size
        if num_groups == 0:
            return out
        flush_end = sink_tokens + num_groups * group_size
        chunk = out[sink_tokens:flush_end].reshape(
            num_groups, group_size, num_kv_heads, head_dim
        )
        out[sink_tokens:flush_end] = _quant_dequant_int4_grouped(
            chunk, reduce_dim=1
        ).reshape(num_groups * group_size, num_kv_heads, head_dim)
        return out

    num_c_groups = head_dim // group_size
    chunk = out[sink_tokens:quant_end].reshape(
        quant_end - sink_tokens, num_kv_heads, num_c_groups, group_size
    )
    out[sink_tokens:quant_end] = _quant_dequant_int4_grouped(
        chunk, reduce_dim=-1
    ).reshape(quant_end - sink_tokens, num_kv_heads, head_dim)
    return out


def reference_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 GQA decode attention for a single sequence."""
    if query.ndim != 2 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("expected query [Hq, D] and key/value [T, Hkv, D]")
    if key.shape != value.shape:
        raise ValueError("key and value must have matching shapes")
    num_q_heads, head_dim = query.shape
    seq_len, num_kv_heads, kv_head_dim = key.shape
    if seq_len <= 0 or num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("attention dimensions must all be positive")
    if head_dim != kv_head_dim:
        raise ValueError("query head_dim does not match key/value head_dim")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads for GQA")

    repeat = num_q_heads // num_kv_heads
    k_gqa = key.to(torch.float32).permute(1, 0, 2).repeat_interleave(repeat, dim=0)
    v_gqa = value.to(torch.float32).permute(1, 0, 2).repeat_interleave(repeat, dim=0)
    logits = torch.einsum("hd,hsd->hs", query.to(torch.float32), k_gqa) / math.sqrt(
        head_dim
    )
    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("hs,hsd->hd", probs, v_gqa)
    return out, probs


def build_synthetic_kv_workload(
    *,
    seed: int = 42,
    seq_len: int = 96,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
) -> dict[str, torch.Tensor]:
    """Build a deterministic synthetic GQA workload with realistic KV pathologies:

    1. Head 0 carries persistent pre-RoPE channel outliers (> 448.0, clipping under
       uncalibrated FP8 `scale=1.0`), while Head 1 operates at a small dynamic range
       (`~0.015`) that suffers FP8 subnormal underflow under per-tensor scaling.
    2. Value exhibits token-wise dynamic spikes without fixed outlier channels.
    3. Token 0 acts as an Attention Sink absorbing substantial softmax weight.
    """
    if seq_len < 78:
        raise ValueError(
            f"seq_len must be >= 78 for synthetic spike positions; got {seq_len}"
        )
    if num_kv_heads != 2:
        raise ValueError(
            "build_synthetic_kv_workload requires num_kv_heads == 2 "
            f"(high-outlier head 0 + low-magnitude head 1); got {num_kv_heads}"
        )
    if head_dim < 32 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and >= 32; got {head_dim}")
    if num_q_heads < 2 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be >= 2 and divisible by "
            f"num_kv_heads ({num_kv_heads})"
        )

    gen = torch.Generator().manual_seed(seed)

    k_pre = torch.zeros((seq_len, num_kv_heads, head_dim), dtype=torch.float32)
    k_pre[:, 0, :] = torch.randn((seq_len, head_dim), generator=gen) * 0.6
    k_pre[:, 0, 0] += 620.0 + torch.randn(seq_len, generator=gen) * 18.0
    k_pre[:, 0, 1] += -540.0 + torch.randn(seq_len, generator=gen) * 15.0
    k_pre[:, 0, 16] += 510.0 + torch.randn(seq_len, generator=gen) * 12.0

    k_pre[:, 1, :] = torch.randn((seq_len, head_dim), generator=gen) * 0.012
    k_pre[:, 1, 2] += 0.08 + torch.randn(seq_len, generator=gen) * 0.004
    k_pre[:, 1, 18] += -0.06 + torch.randn(seq_len, generator=gen) * 0.003

    v = torch.randn((seq_len, num_kv_heads, head_dim), generator=gen) * 0.8
    spike_tokens = (0, 11, 53, 77)
    for tok in spike_tokens:
        v[tok, 0] *= 18.0
        v[tok, 1] *= 6.0
    v[29, 0, :] = torch.randn(head_dim, generator=gen) * 260.0
    v[29, 0, :] += torch.sign(v[29, 0, :]) * 340.0
    v[29, 1, :] *= 10.0

    k_pre[0, 0, 8:16] = 12.0
    k_pre[0, 1, 8:16] = 0.05
    k_pre[29, 0, 24:32] = 11.5

    k_post = apply_rope(k_pre)

    q_rope = torch.randn((num_q_heads, head_dim), generator=gen) * 0.4
    q_rope[:, 0:2] *= 0.01
    q_rope[:, 16] *= 0.01
    half_q = num_q_heads // 2
    q_rope[:half_q, 8:16] = 1.6 * torch.sign(k_post[0, 0, 8:16])
    q_rope[:half_q, 24:32] = 1.6 * torch.sign(k_post[29, 0, 24:32])
    q_rope[half_q:, :] *= 8.0
    q_rope[half_q:, 8:16] = 180.0 * torch.sign(k_post[0, 1, 8:16])

    return {
        "query": q_rope,
        "k_pre_rope": k_pre,
        "k_post_rope": k_post,
        "value": v,
    }


def _rel_l2(ref: torch.Tensor, est: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(ref).item())
    return float(torch.linalg.vector_norm(est - ref).item()) / max(denom, 1e-12)


def _mean_per_token_rel_l2(ref: torch.Tensor, est: torch.Tensor) -> float:
    tok_num = torch.linalg.vector_norm(est - ref, dim=-1)
    tok_den = torch.linalg.vector_norm(ref, dim=-1).clamp(min=1e-12)
    return float((tok_num / tok_den).mean().item())


def _compute_metrics(
    ref: _ReferenceAttention,
    cand: _CandidateAttention,
) -> AttentionErrorMetrics:
    k_head_errs = tuple(
        round(_rel_l2(ref.k_ref[:, h, :], cand.k_hat[:, h, :]), 6)
        for h in range(ref.k_ref.shape[1])
    )
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            ref.out_ref.reshape(1, -1), cand.out_hat.reshape(1, -1)
        ).item()
    )
    max_attn_diff = float((cand.probs_hat - ref.probs_ref).abs().max().item())
    sink_err = float((cand.probs_hat[:, 0] - ref.probs_ref[:, 0]).abs().mean().item())
    return AttentionErrorMetrics(
        mode=cand.mode,
        k_rel_l2=round(_rel_l2(ref.k_ref, cand.k_hat), 6),
        k_head_rel_l2=k_head_errs,
        v_rel_l2=round(_rel_l2(ref.v_ref, cand.v_hat), 6),
        k_clip_ratio=round(cand.k_clip_ratio, 6),
        v_clip_ratio=round(cand.v_clip_ratio, 6),
        k_quantized_tokens=cand.k_quantized_tokens,
        v_quantized_tokens=cand.v_quantized_tokens,
        output_rel_l2=round(_rel_l2(ref.out_ref, cand.out_hat), 6),
        output_cos_sim=round(cos_sim, 6),
        max_attn_weight_diff=round(max_attn_diff, 6),
        sink_weight_abs_error=round(sink_err, 6),
    )


def _build_paged_layout(
    k_post: torch.Tensor,
    value: torch.Tensor,
    *,
    block_size: int,
    seed: int,
) -> _PagedLayout:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    seq_len, num_kv_heads, head_dim = k_post.shape
    num_logical_blocks = math.ceil(seq_len / block_size)
    num_blocks = num_logical_blocks + 2
    if num_logical_blocks == 6:
        phys_order: tuple[int, ...] = (5, 1, 7, 2, 0, 6)
    else:
        perm_gen = torch.Generator().manual_seed(seed + 1000)
        perm = torch.randperm(num_blocks, generator=perm_gen)[:num_logical_blocks]
        phys_order = tuple(int(x) for x in perm.tolist())

    valid_slots = [
        phys_order[pos // block_size] * block_size + (pos % block_size)
        for pos in range(seq_len)
    ]
    slot_mapping = torch.tensor([*valid_slots, -1, -1], dtype=torch.int64)
    k_padded = torch.cat(
        [k_post, torch.full((2, num_kv_heads, head_dim), 9999.0)], dim=0
    )
    v_padded = torch.cat(
        [value, torch.full((2, num_kv_heads, head_dim), 9999.0)], dim=0
    )
    return _PagedLayout(
        num_blocks=num_blocks,
        block_size=block_size,
        phys_order=phys_order,
        slot_mapping=slot_mapping,
        block_table=torch.tensor([list(phys_order)], dtype=torch.int64),
        seq_lens=torch.tensor([seq_len], dtype=torch.int64),
        k_padded=k_padded,
        v_padded=v_padded,
    )


def _run_paged_fp8_mode(
    mode: str,
    query: torch.Tensor,
    ref: _ReferenceAttention,
    layout: _PagedLayout,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
) -> AttentionErrorMetrics:
    seq_len, num_kv_heads, head_dim = ref.k_ref.shape
    k_cache = torch.zeros(
        (layout.num_blocks, layout.block_size, num_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
    )
    v_cache = torch.zeros_like(k_cache)
    k_clip, v_clip = reshape_and_cache_fp8(
        layout.k_padded,
        layout.v_padded,
        k_cache,
        v_cache,
        layout.slot_mapping,
        k_sc,
        v_sc,
    )
    out_q, probs_q = paged_attention_fp8_decode(
        query.unsqueeze(0),
        k_cache,
        v_cache,
        layout.block_table,
        layout.seq_lens,
        k_sc,
        v_sc,
    )
    positions = torch.arange(seq_len, dtype=torch.int64)
    p_blks = layout.block_table[
        0, torch.div(positions, layout.block_size, rounding_mode="floor")
    ]
    p_offs = positions % layout.block_size
    k_hat = k_cache[p_blks, p_offs].to(torch.float32) * k_sc.reshape(1, -1, 1)
    v_hat = v_cache[p_blks, p_offs].to(torch.float32) * v_sc.reshape(1, -1, 1)
    return _compute_metrics(
        ref,
        _CandidateAttention(
            mode=mode,
            k_hat=k_hat,
            v_hat=v_hat,
            out_hat=out_q[0],
            probs_hat=probs_q[0],
            k_quantized_tokens=seq_len,
            v_quantized_tokens=seq_len,
            k_clip_ratio=k_clip,
            v_clip_ratio=v_clip,
        ),
    )


def _evaluate_int4_modes(
    query: torch.Tensor,
    k_pre: torch.Tensor,
    ref: _ReferenceAttention,
) -> tuple[list[AttentionErrorMetrics], dict[str, float]]:
    seq_len = ref.k_ref.shape[0]
    group_size = 16
    residual_len = 16

    v_pt = asymmetric_int4_quant_dequant(
        ref.v_ref,
        axis="per_token",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=0,
    )
    k_naive = asymmetric_int4_quant_dequant(
        ref.k_ref,
        axis="per_token",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=0,
    )
    out_4, probs_4 = reference_gqa_attention(query, k_naive, v_pt)
    mode_4 = _compute_metrics(
        ref,
        _CandidateAttention(
            mode="int4_naive_per_token_k_per_token_v",
            k_hat=k_naive,
            v_hat=v_pt,
            out_hat=out_4,
            probs_hat=probs_4,
            k_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_token",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=0,
            ),
            v_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_token",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=0,
            ),
        ),
    )

    k_kivi_post = asymmetric_int4_quant_dequant(
        ref.k_ref,
        axis="per_channel",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=0,
    )
    out_5, probs_5 = reference_gqa_attention(query, k_kivi_post, v_pt)
    mode_5 = _compute_metrics(
        ref,
        _CandidateAttention(
            mode="int4_kivi_post_rope_per_channel_k_per_token_v",
            k_hat=k_kivi_post,
            v_hat=v_pt,
            out_hat=out_5,
            probs_hat=probs_5,
            k_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_channel",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=0,
            ),
            v_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_token",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=0,
            ),
        ),
    )

    k_pre_q = asymmetric_int4_quant_dequant(
        k_pre,
        axis="per_channel",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=1,
    )
    k_kvquant = apply_rope(k_pre_q)
    v_sink = asymmetric_int4_quant_dequant(
        ref.v_ref,
        axis="per_token",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=1,
    )
    out_6, probs_6 = reference_gqa_attention(query, k_kvquant, v_sink)
    mode_6 = _compute_metrics(
        ref,
        _CandidateAttention(
            mode="int4_kvquant_pre_rope_per_channel_k_with_sink",
            k_hat=k_kvquant,
            v_hat=v_sink,
            out_hat=out_6,
            probs_hat=probs_6,
            k_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_channel",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=1,
            ),
            v_quantized_tokens=count_int4_quantized_tokens(
                seq_len,
                axis="per_token",
                group_size=group_size,
                residual_len=residual_len,
                sink_tokens=1,
            ),
        ),
    )

    v_pc = asymmetric_int4_quant_dequant(
        ref.v_ref,
        axis="per_channel",
        group_size=group_size,
        residual_len=residual_len,
        sink_tokens=0,
    )
    v_asymmetry_check = {
        "v_per_token_global_rel_l2": round(_rel_l2(ref.v_ref, v_pt), 6),
        "v_per_channel_global_rel_l2": round(_rel_l2(ref.v_ref, v_pc), 6),
        "v_per_token_mean_tok_rel_l2": round(
            _mean_per_token_rel_l2(ref.v_ref, v_pt), 6
        ),
        "v_per_channel_mean_tok_rel_l2": round(
            _mean_per_token_rel_l2(ref.v_ref, v_pc), 6
        ),
    }
    return [mode_4, mode_5, mode_6], v_asymmetry_check


def evaluate_kv_quant_modes(
    *,
    seed: int = 42,
    seq_len: int = 96,
    block_size: int = 16,
) -> dict[str, Any]:
    """Run Exercise 1 comparison across FP8 static/uncalibrated and INT4 schemes."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    wl = build_synthetic_kv_workload(seed=seed, seq_len=seq_len)
    query = wl["query"]
    k_pre = wl["k_pre_rope"]
    k_post = wl["k_post_rope"]
    value = wl["value"]

    out_ref, probs_ref = reference_gqa_attention(query, k_post, value)
    ref = _ReferenceAttention(k_post, value, out_ref, probs_ref)
    layout = _build_paged_layout(k_post, value, block_size=block_size, seed=seed)

    k_sc_pt, v_sc_pt = calibrate_static_kv_scales(k_post, value, per_head=False)
    k_sc_ph, v_sc_ph = calibrate_static_kv_scales(k_post, value, per_head=True)

    fp8_results = [
        _run_paged_fp8_mode(
            "fp8_e4m3_uncalibrated_scale_1",
            query,
            ref,
            layout,
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        ),
        _run_paged_fp8_mode(
            "fp8_e4m3_calibrated_per_tensor", query, ref, layout, k_sc_pt, v_sc_pt
        ),
        _run_paged_fp8_mode(
            "fp8_e4m3_calibrated_per_head", query, ref, layout, k_sc_ph, v_sc_ph
        ),
    ]
    int4_results, v_asymmetry_check = _evaluate_int4_modes(query, k_pre, ref)
    results = [*fp8_results, *int4_results]

    num_kv_heads, head_dim = k_post.shape[1], k_post.shape[2]
    k_ph_list = [round(float(x), 6) for x in k_sc_ph.tolist()]
    v_ph_list = [round(float(x), 6) for x in v_sc_ph.tolist()]
    return {
        "workload": {
            "seed": seed,
            "seq_len": seq_len,
            "block_size": block_size,
            "num_q_heads": int(query.shape[0]),
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "ref_sink_mean_weight": round(float(probs_ref[:, 0].mean().item()), 6),
            "k_post_absmax": round(float(k_post.abs().max().item()), 4),
            "k_head1_absmax": round(float(k_post[:, 1, :].abs().max().item()), 4),
            "v_absmax": round(float(value.abs().max().item()), 4),
            "calibrated_per_tensor_scales": {
                "k_scale": round(float(k_sc_pt.item()), 6),
                "v_scale": round(float(v_sc_pt.item()), 6),
            },
            "calibrated_per_head_scales": {
                "k_scale": k_ph_list,
                "v_scale": v_ph_list,
            },
        },
        "v_asymmetry_check": v_asymmetry_check,
        "modes": [asdict(m) for m in results],
    }


# ---------------------------------------------------------------------------
# Exercise 2: Serving Capacity Ledger & Prefix Cache Isolation Validator
# ---------------------------------------------------------------------------


def _round_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def compute_kv_capacity_ledger(
    model: ModelKVGeometry,
    spec: KVQuantStorageSpec,
    *,
    block_size: int,
    kv_pool_bytes_per_gpu: int,
    seq_len: int,
    batch_size: int,
    weight_bytes_per_gpu: int = 0,
) -> KVCapacityLedger:
    """Compute exact per-GPU KV storage, paged capacity, and Decode HBM read volume."""
    if model.num_layers <= 0 or model.num_kv_heads <= 0 or model.head_dim <= 0:
        raise ValueError("Model geometry dimensions must be positive")
    if model.tp_size <= 0 or model.num_kv_heads % model.tp_size != 0:
        raise ValueError(
            f"num_kv_heads ({model.num_kv_heads}) must divide by "
            f"tp_size ({model.tp_size})"
        )
    if spec.bits_per_element <= 0 or (model.head_dim * spec.bits_per_element) % 8 != 0:
        raise ValueError("head_dim * bits_per_element must be a positive multiple of 8")
    if spec.skip_layers < 0 or spec.skip_layers > model.num_layers:
        raise ValueError(
            f"skip_layers ({spec.skip_layers}) out of [0, {model.num_layers}]"
        )
    if spec.unquantized_bytes_per_element <= 0:
        raise ValueError("unquantized_bytes_per_element must be positive")
    if spec.scale_bytes_per_group < 0 or spec.page_alignment_bytes <= 0:
        raise ValueError(
            "scale_bytes_per_group >= 0 and page_alignment_bytes > 0 required"
        )
    if weight_bytes_per_gpu < 0:
        raise ValueError("weight_bytes_per_gpu must be non-negative")
    if block_size <= 0 or kv_pool_bytes_per_gpu <= 0 or seq_len <= 0 or batch_size <= 0:
        raise ValueError("block_size, kv_pool, seq_len, batch_size must be > 0")

    local_kv_heads = model.num_kv_heads // model.tp_size
    quant_layers = model.num_layers - spec.skip_layers
    skip_layers = spec.skip_layers

    payload_bytes_per_head = (model.head_dim * spec.bits_per_element) // 8
    if spec.scale_bytes_per_group > 0:
        if spec.group_size is None or spec.group_size <= 0:
            raise ValueError(
                "group_size must be positive when scale_bytes_per_group > 0"
            )
        if model.head_dim % spec.group_size != 0:
            raise ValueError(
                f"head_dim ({model.head_dim}) must divide by "
                f"group_size ({spec.group_size})"
            )
        meta_bytes_per_head = (
            model.head_dim // spec.group_size
        ) * spec.scale_bytes_per_group
    else:
        meta_bytes_per_head = 0

    quant_bytes_per_tok_layer = (
        2 * local_kv_heads * (payload_bytes_per_head + meta_bytes_per_head)
    )
    unquant_bytes_per_tok_layer = (
        2 * local_kv_heads * model.head_dim * spec.unquantized_bytes_per_element
    )

    quant_page_bytes = _round_up(
        quant_bytes_per_tok_layer * block_size, spec.page_alignment_bytes
    )
    unquant_page_bytes = _round_up(
        unquant_bytes_per_tok_layer * block_size, spec.page_alignment_bytes
    )

    block_bytes_all_layers = (
        quant_layers * quant_page_bytes + skip_layers * unquant_page_bytes
    )
    bytes_per_token_all_layers = (
        quant_layers * quant_bytes_per_tok_layer
        + skip_layers * unquant_bytes_per_tok_layer
    )

    total_physical_blocks = kv_pool_bytes_per_gpu // block_bytes_all_layers
    blocks_per_request = math.ceil(seq_len / block_size)
    max_concurrent_requests = total_physical_blocks // blocks_per_request

    effective_bits_quant_layer = (
        8.0 * (payload_bytes_per_head + meta_bytes_per_head) / model.head_dim
    )
    effective_bits_all_layers = (
        8.0
        * bytes_per_token_all_layers
        / (2 * model.num_layers * local_kv_heads * model.head_dim)
    )
    kv_read_bytes_decode = batch_size * seq_len * bytes_per_token_all_layers
    kv_to_weight_ratio = (
        round(kv_read_bytes_decode / weight_bytes_per_gpu, 4)
        if weight_bytes_per_gpu > 0
        else None
    )

    return KVCapacityLedger(
        model=model.name,
        format=spec.name,
        kv_cache_dtype=spec.kv_cache_dtype,
        tp_size=model.tp_size,
        local_kv_heads=local_kv_heads,
        quantized_layers=quant_layers,
        skip_layers=skip_layers,
        effective_bits_per_element_quant_layer=round(effective_bits_quant_layer, 4),
        effective_bits_per_element_all_layers=round(effective_bits_all_layers, 4),
        bytes_per_token_per_gpu=bytes_per_token_all_layers,
        block_bytes_all_layers_per_gpu=block_bytes_all_layers,
        total_physical_blocks=total_physical_blocks,
        blocks_per_request=blocks_per_request,
        max_concurrent_requests=max_concurrent_requests,
        kv_read_gib_per_decode_step_per_gpu=round(kv_read_bytes_decode / (1024**3), 4),
        kv_to_weight_read_ratio=kv_to_weight_ratio,
    )


def _sha256_canonical(obj: Any) -> str:
    encoded = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_prefix_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    *,
    kv_fingerprint: KVFormatFingerprint | None = None,
    cache_salt: str = "",
) -> list[str]:
    """Compute chained SHA-256 hashes over full prefix blocks.

    Mirrors vLLM `hash_block_tokens(parent_block_hash, block_tokens, extra_keys)`:
    - Only complete `block_size`-token blocks are hashed; partial tails are omitted.
    - When `kv_fingerprint` is supplied, block 0 binds `asdict(kv_fingerprint)` into
      `extra_keys`, cryptographically isolating all descendant blocks.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if kv_fingerprint is not None and kv_fingerprint.block_size != block_size:
        raise ValueError(
            f"kv_fingerprint.block_size ({kv_fingerprint.block_size}) != "
            f"block_size ({block_size})"
        )

    num_full_blocks = len(token_ids) // block_size
    if num_full_blocks == 0:
        return []

    parent_hash = _sha256_canonical(DEFAULT_NONE_HASH_SEED)
    hashes: list[str] = []
    for blk_idx in range(num_full_blocks):
        start = blk_idx * block_size
        block_tokens = list(token_ids[start : start + block_size])
        extra_keys: list[list[Any]] = []
        if blk_idx == 0:
            if cache_salt:
                extra_keys.append(["cache_salt", cache_salt])
            if kv_fingerprint is not None:
                extra_keys.append(["kv_format", asdict(kv_fingerprint)])
        payload = {
            "parent": parent_hash,
            "tokens": block_tokens,
            "extra_keys": extra_keys or None,
        }
        block_hash = _sha256_canonical(payload)
        hashes.append(block_hash)
        parent_hash = block_hash
    return hashes


@dataclass(frozen=True)
class _CachedBlockEntry:
    block_id: int
    writer_fingerprint: KVFormatFingerprint
    writer_salt: str


class QuantizedPrefixCachePool:
    """Prefix cache table detecting silent cross-format aliasing and tenant leaks."""

    def __init__(
        self,
        *,
        block_size: int,
        include_format_in_key: bool = True,
        include_salt_in_key: bool = True,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.include_format_in_key = include_format_in_key
        self.include_salt_in_key = include_salt_in_key
        self._entries: dict[str, _CachedBlockEntry] = {}
        self._next_block_id = 0

    @property
    def num_cached_blocks(self) -> int:
        return len(self._entries)

    def access(
        self,
        token_ids: Sequence[int],
        kv_fingerprint: KVFormatFingerprint,
        *,
        cache_salt: str = "",
    ) -> PrefixLookupResult:
        if kv_fingerprint.block_size != self.block_size:
            raise ValueError(
                f"kv_fingerprint.block_size ({kv_fingerprint.block_size}) != "
                f"pool block_size ({self.block_size})"
            )
        hashes = compute_prefix_block_hashes(
            token_ids,
            self.block_size,
            kv_fingerprint=kv_fingerprint if self.include_format_in_key else None,
            cache_salt=cache_salt if self.include_salt_in_key else "",
        )
        matched = 0
        inserted = 0
        silent_aliases = 0
        tenant_leaks = 0

        for h in hashes:
            existing = self._entries.get(h)
            if existing is not None:
                matched += 1
                if existing.writer_fingerprint != kv_fingerprint:
                    silent_aliases += 1
                if existing.writer_salt != cache_salt:
                    tenant_leaks += 1
            else:
                self._entries[h] = _CachedBlockEntry(
                    block_id=self._next_block_id,
                    writer_fingerprint=kv_fingerprint,
                    writer_salt=cache_salt,
                )
                self._next_block_id += 1
                inserted += 1

        return PrefixLookupResult(
            total_full_blocks=len(hashes),
            matched_blocks=matched,
            inserted_blocks=inserted,
            silent_format_aliases=silent_aliases,
            tenant_leaks=tenant_leaks,
        )


def run_exercise2_suite() -> dict[str, Any]:
    """Run Exercise 2 capacity ledger (70B GQA TP=8) and prefix isolation scenarios."""
    llama70b_tp8 = ModelKVGeometry(
        name="70B-GQA (L=80, Hkv=8, D=128, TP=8)",
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        tp_size=8,
    )
    kv_pool_60gib = 60 * (1024**3)
    w4a16_shard_bytes = int(70_000_000_000 * 0.56 // 8)
    block_size = 16
    seq_len = 32768
    batch_size = 64

    specs = [
        KVQuantStorageSpec(
            name="BF16 (baseline)",
            kv_cache_dtype="bfloat16",
            bits_per_element=16,
        ),
        KVQuantStorageSpec(
            name="FP8 E4M3 static (per-tensor / per-head)",
            kv_cache_dtype="fp8_e4m3",
            bits_per_element=8,
        ),
        KVQuantStorageSpec(
            name="FP8 E4M3 static + 4 skip layers (BF16)",
            kv_cache_dtype="fp8_e4m3",
            bits_per_element=8,
            skip_layers=4,
        ),
        KVQuantStorageSpec(
            name="FP8 per-token-head dynamic (fp32 scale)",
            kv_cache_dtype="fp8_per_token_head",
            bits_per_element=8,
            scale_bytes_per_group=4,
            group_size=128,
        ),
        KVQuantStorageSpec(
            name="INT4 asymmetric group-64 (fp16 scale + zp)",
            kv_cache_dtype="int4_group64_asym",
            bits_per_element=4,
            scale_bytes_per_group=4,
            group_size=64,
        ),
        KVQuantStorageSpec(
            name="INT4 asymmetric group-32 (fp16 scale + zp)",
            kv_cache_dtype="int4_group32_asym",
            bits_per_element=4,
            scale_bytes_per_group=4,
            group_size=32,
        ),
    ]
    ledgers = [
        compute_kv_capacity_ledger(
            llama70b_tp8,
            spec,
            block_size=block_size,
            kv_pool_bytes_per_gpu=kv_pool_60gib,
            seq_len=seq_len,
            batch_size=batch_size,
            weight_bytes_per_gpu=w4a16_shard_bytes,
        )
        for spec in specs
    ]

    prompt_a = list(range(100, 153))
    prompt_a_shared_2blk = [*prompt_a[:32], *range(900, 920)]

    fp_bf16 = KVFormatFingerprint("bfloat16", "none", "unquantized", block_size=16)
    fp_fp8_v1 = KVFormatFingerprint(
        "fp8_e4m3", "static_per_tensor", "calib-v1", block_size=16
    )
    fp_fp8_v2 = KVFormatFingerprint(
        "fp8_e4m3", "static_per_tensor", "calib-v2", block_size=16
    )
    fp_e5m2 = KVFormatFingerprint(
        "fp8_e5m2", "static_per_tensor", "calib-v1", block_size=16
    )

    def _run_pool_scenario(include_format_in_key: bool) -> dict[str, Any]:
        pool = QuantizedPrefixCachePool(
            block_size=16, include_format_in_key=include_format_in_key
        )
        r1 = pool.access(prompt_a, fp_fp8_v1, cache_salt="tenant-A")
        r2_same = pool.access(prompt_a_shared_2blk, fp_fp8_v1, cache_salt="tenant-A")
        r3_diff_scale = pool.access(prompt_a, fp_fp8_v2, cache_salt="tenant-A")
        r4_diff_dtype = pool.access(prompt_a, fp_e5m2, cache_salt="tenant-A")
        r5_bf16 = pool.access(prompt_a, fp_bf16, cache_salt="tenant-A")
        r6_tenant_b = pool.access(prompt_a, fp_fp8_v1, cache_salt="tenant-B")
        return {
            "include_format_in_key": include_format_in_key,
            "seed_fp8_v1": asdict(r1),
            "same_format_2blk_prefix": asdict(r2_same),
            "cross_scale_v2_on_v1": asdict(r3_diff_scale),
            "cross_dtype_e5m2_on_e4m3": asdict(r4_diff_dtype),
            "cross_dtype_bf16_on_e4m3": asdict(r5_bf16),
            "cross_tenant_b": asdict(r6_tenant_b),
            "total_cached_blocks": pool.num_cached_blocks,
        }

    return {
        "capacity_assumptions": {
            "kv_pool_gib_per_gpu": 60,
            "w4a16_weight_shard_gib_per_gpu": round(w4a16_shard_bytes / (1024**3), 4),
            "block_size": block_size,
            "seq_len": seq_len,
            "batch_size": batch_size,
        },
        "capacity_ledgers": ledgers,
        "prefix_cache_validation": {
            "naive_token_only": _run_pool_scenario(include_format_in_key=False),
            "format_isolated": _run_pool_scenario(include_format_in_key=True),
        },
    }
