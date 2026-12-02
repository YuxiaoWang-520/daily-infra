"""Starter stubs for Section 08.06 KV Cache Quantization & Serving exercises.

Readers can implement these functions directly and verify against test_answers.py,
or compare with the full reference implementation in answers.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch

INT4Axis = Literal["per_channel", "per_token"]


@dataclass(frozen=True)
class ModelKVGeometry:
    """Attention geometry used for per-GPU KV cache capacity accounting."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    tp_size: int = 1


@dataclass(frozen=True)
class KVQuantStorageSpec:
    """KV cache storage format, scale metadata, and skip-layer specification."""

    name: str
    kv_cache_dtype: str
    bits_per_element: int
    scale_bytes_per_group: int = 0
    group_size: int | None = None
    skip_layers: int = 0
    unquantized_bytes_per_element: int = 2
    page_alignment_bytes: int = 1


@dataclass(frozen=True)
class KVFormatFingerprint:
    """Format and calibration identity required to isolate quantized prefix blocks."""

    kv_cache_dtype: str
    scale_policy: str
    scale_version: str
    block_size: int
    layout: str = "NHD"


class KVCapacityLedger(TypedDict):
    """Exact per-GPU KV storage, paged capacity, and Decode HBM read ledger."""

    model: str
    format: str
    kv_cache_dtype: str
    tp_size: int
    local_kv_heads: int
    quantized_layers: int
    skip_layers: int
    effective_bits_per_element_quant_layer: float
    effective_bits_per_element_all_layers: float
    bytes_per_token_per_gpu: int
    block_bytes_all_layers_per_gpu: int
    total_physical_blocks: int
    blocks_per_request: int
    max_concurrent_requests: int
    kv_read_gib_per_decode_step_per_gpu: float
    kv_to_weight_read_ratio: float | None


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
    """Quantize K/V with static scales and scatter into paged FP8 blocks."""
    raise NotImplementedError("Exercise 1: implement reshape_and_cache_fp8")


def paged_attention_fp8_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather paged FP8 K/V via block_tables, descale, and compute GQA attention."""
    raise NotImplementedError("Exercise 1: implement paged_attention_fp8_decode")


def asymmetric_int4_quant_dequant(
    tensor: torch.Tensor,
    *,
    axis: INT4Axis,
    group_size: int,
    residual_len: int = 0,
    sink_tokens: int = 0,
) -> torch.Tensor:
    """Simulate KIVI/KVQuant-style asymmetric INT4 quantization with residual & sink."""
    raise NotImplementedError("Exercise 1: implement asymmetric_int4_quant_dequant")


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
    """Compute exact per-GPU KV page bytes, block capacity, and Decode read volume."""
    raise NotImplementedError("Exercise 2: implement compute_kv_capacity_ledger")


def compute_prefix_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    *,
    kv_fingerprint: KVFormatFingerprint | None = None,
    cache_salt: str = "",
) -> list[str]:
    """Compute chained SHA-256 prefix block hashes with optional KV format binding."""
    raise NotImplementedError("Exercise 2: implement compute_prefix_block_hashes")
