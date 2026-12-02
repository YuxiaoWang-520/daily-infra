"""Starter exercises and shared public contracts for Section 11.02.

Implement every function raising ``NotImplementedError`` while preserving all public
signatures, type annotations, and frozen dataclass definitions. Shared constants and
dataclasses live here and are re-exported by ``answers.py`` for single-source parity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

RoPELayout = Literal["neox", "interleaved"]
ReductionMode = Literal["mean", "sum", "none"]

SUPPORTED_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)
SUPPORTED_TARGET_DTYPES: frozenset[torch.dtype] = frozenset({torch.int32, torch.int64})
BYTES_PER_KB: float = 1_000.0
BYTES_PER_MB: float = 1_000_000.0
BYTES_PER_GB: float = 1_000_000_000.0
BYTES_PER_MIB: float = float(1024**2)
BYTES_PER_GIB: float = float(1024**3)
FP32_BYTES: int = 4


@dataclass(frozen=True)
class ResidualRMSNormForwardOutput:
    """Outputs from fused Residual + RMSNorm forward pass."""

    norm_out: torch.Tensor
    residual_out: torch.Tensor
    rstd: torch.Tensor


@dataclass(frozen=True)
class ResidualRMSNormBackwardOutput:
    """Gradients from fused Residual + RMSNorm backward pass."""

    d_x: torch.Tensor
    d_residual: torch.Tensor
    d_weight: torch.Tensor


@dataclass(frozen=True)
class RoPEOutput:
    """Rotated query and key tensors from fused RoPE forward pass."""

    query: torch.Tensor
    key: torch.Tensor


@dataclass(frozen=True)
class RoPEBackwardOutput:
    """Input gradients for query and key from fused RoPE backward pass."""

    d_query: torch.Tensor
    d_key: torch.Tensor


@dataclass(frozen=True)
class LinearCEOptions:
    """Tiling, reduction, and gradient options for chunked Linear Cross-Entropy."""

    chunk_tokens: int = 64
    vocab_block_size: int = 128
    ignore_index: int = -100
    reduction: ReductionMode = "mean"
    temperature: float = 1.0
    compute_grads: bool = True


@dataclass(frozen=True)
class FusedLinearCrossEntropyOutput:
    """Outputs and memory telemetry from chunked online Fused Linear Cross-Entropy."""

    loss: torch.Tensor
    per_token_lse: torch.Tensor
    d_hidden: torch.Tensor | None
    d_weight: torch.Tensor | None
    valid_tokens: int
    peak_logits_tile_bytes: int


@dataclass(frozen=True)
class RMSNormCostConfig:
    """Configuration for analytical RMSNorm HBM traffic and Roofline modeling."""

    num_tokens: int
    hidden_size: int
    element_bytes: int = 2
    rstd_bytes: int = 4
    peak_hbm_bandwidth_gbps: float = 3350.0
    peak_vector_tflops: float = 67.0
    include_residual: bool = True


@dataclass(frozen=True)
class RoPECostConfig:
    """Configuration for analytical Q+K RoPE HBM traffic and Roofline modeling."""

    num_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int | None = None
    element_bytes: int = 2
    cache_bytes: int = 2
    peak_hbm_bandwidth_gbps: float = 3350.0
    peak_vector_tflops: float = 67.0


@dataclass(frozen=True)
class FusionCostSummary:
    """Analytical HBM traffic, inter-kernel handoff memory, and Roofline summary.

    ``unfused_peak_intermediate_bytes`` and ``fused_peak_intermediate_bytes`` count
    inter-kernel HBM handoff tensors materialized between unfused eager kernels beyond
    required output tensors.
    """

    operator: str
    evidence_type: str
    unfused_read_bytes: int
    unfused_write_bytes: int
    unfused_total_bytes: int
    unfused_eager_fp32_cast_bytes: int
    fused_read_bytes: int
    fused_write_bytes: int
    fused_total_bytes: int
    unfused_peak_intermediate_bytes: int
    fused_peak_intermediate_bytes: int
    flops: int
    unfused_arithmetic_intensity: float
    fused_arithmetic_intensity: float
    ridge_point_flops_per_byte: float
    is_memory_bound_fused: bool
    bandwidth_traffic_reduction_x: float
    eager_fp32_cast_traffic_reduction_x: float
    roofline_predicted_speedup_x: float
    unfused_ideal_time_ms: float
    fused_ideal_time_ms: float


@dataclass(frozen=True)
class LinearCEConfig:
    """Configuration for analytical Linear Cross-Entropy memory and traffic modeling."""

    num_tokens: int
    hidden_size: int
    vocab_size: int
    chunk_tokens: int = 1024
    vocab_block_size: int = 4096
    verl_fwd_vocab_per_split: int = 1024
    verl_bwd_vocab_per_split: int = 9504
    act_element_bytes: int = 2
    logits_fp32_bytes: int = 4
    peak_hbm_bandwidth_gbps: float = 3350.0
    peak_tensor_tflops: float = 989.0


@dataclass(frozen=True)
class LinearCEMemoryTrafficReport:
    """Analytical comparison across four Linear Cross-Entropy kernel designs."""

    evidence_type: str
    config: LinearCEConfig
    unfused_fwd_logits_bytes: int
    unfused_peak_logits_and_grad_bytes: int
    liger_token_chunk_peak_bytes: int
    verl_split_dlogits_n_peak_bytes: int
    online_tiled_scratch_bytes: int
    online_sram_scalar_state_bytes: int
    unfused_total_hbm_bytes: int
    liger_chunked_total_hbm_bytes: int
    verl_split_n_total_hbm_bytes: int
    fully_fused_total_hbm_bytes: int
    unfused_gemm_flops: int
    recomputed_gemm_flops: int
    recompute_flop_overhead_ratio: float
    liger_memory_reduction_vs_fwd_bwd_x: float
    verl_memory_reduction_vs_fwd_bwd_x: float
    online_tile_memory_reduction_vs_fwd_bwd_x: float
    online_sram_memory_reduction_vs_fwd_bwd_x: float
    unfused_logits_stream_time_ms: float
    recompute_extra_gemm_time_ms: float


@dataclass(frozen=True)
class VocabularySweepRow:
    """One row in a vocabulary-size and token-count sweep table."""

    model_family: str
    num_tokens: int
    hidden_size: int
    vocab_size: int
    unfused_fwd_logits_gb: float
    unfused_fwd_logits_gib: float
    unfused_fwd_bwd_peak_gb: float
    unfused_fwd_bwd_peak_gib: float
    liger_chunk_peak_mb: float
    verl_split_n_peak_mb: float
    online_tile_peak_mb: float
    online_tile_reduction_vs_fwd_bwd_x: float


def fused_residual_rmsnorm_forward(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> ResidualRMSNormForwardOutput:
    """Exercise 1a: Fused Residual Add + RMSNorm forward with high-precision accum."""
    raise NotImplementedError("Implement fused_residual_rmsnorm_forward for Exercise 1")


def fused_residual_rmsnorm_backward(
    d_norm_out: torch.Tensor,
    d_residual_out: torch.Tensor | None,
    residual_out: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
) -> ResidualRMSNormBackwardOutput:
    """Exercise 1b: Exact fused Residual + RMSNorm backward using saved rstd."""
    raise NotImplementedError(
        "Implement fused_residual_rmsnorm_backward for Exercise 1"
    )


def build_rope_cos_sin_cache(
    max_seq_len: int,
    rotary_dim: int,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 1c: Precompute RoPE cos/sin tables [max_seq_len, rotary_dim // 2]."""
    raise NotImplementedError("Implement build_rope_cos_sin_cache for Exercise 1")


def fused_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout = "neox",
) -> RoPEOutput:
    """Exercise 1d: Implement fused Q+K RoPE supporting NeoX and Interleaved layouts."""
    raise NotImplementedError("Implement fused_rope_forward for Exercise 1")


def fused_rope_backward(
    d_query: torch.Tensor,
    d_key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: RoPELayout = "neox",
) -> RoPEBackwardOutput:
    """Exercise 1e: Implement fused Q+K RoPE backward via inverse rotation (-sin)."""
    raise NotImplementedError("Implement fused_rope_backward for Exercise 1")


def chunked_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    options: LinearCEOptions | None = None,
) -> FusedLinearCrossEntropyOutput:
    """Exercise 1f: Chunked online-LSE Fused Linear Cross-Entropy fwd & bwd."""
    raise NotImplementedError(
        "Implement chunked_fused_linear_cross_entropy for Exercise 1"
    )


def analyze_rmsnorm_fusion(config: RMSNormCostConfig) -> FusionCostSummary:
    """Exercise 2a: Model unfused vs fused HBM traffic and Roofline for RMSNorm."""
    raise NotImplementedError("Implement analyze_rmsnorm_fusion for Exercise 2")


def analyze_rope_fusion(config: RoPECostConfig) -> FusionCostSummary:
    """Exercise 2b: Model unfused vs fused HBM traffic and Roofline for Q+K RoPE."""
    raise NotImplementedError("Implement analyze_rope_fusion for Exercise 2")


def analyze_fused_linear_ce_memory_and_traffic(
    config: LinearCEConfig,
) -> LinearCEMemoryTrafficReport:
    """Exercise 2c: Compare peak logits memory, HBM traffic, and FLOPs for Linear CE."""
    raise NotImplementedError(
        "Implement analyze_fused_linear_ce_memory_and_traffic for Exercise 2"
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
    """Exercise 2d: Sweep vocab sizes and token counts for the logits memory wall."""
    raise NotImplementedError("Implement sweep_vocab_configs for Exercise 2")


def run_exercise1_suite() -> dict[str, object]:
    """Run deterministic CPU numerical and autograd verification for Exercise 1."""
    raise NotImplementedError("Implement run_exercise1_suite")


def run_exercise2_suite() -> dict[str, object]:
    """Run analytical Qwen-scale byte ledger and vocabulary sweep for Exercise 2."""
    raise NotImplementedError("Implement run_exercise2_suite")
