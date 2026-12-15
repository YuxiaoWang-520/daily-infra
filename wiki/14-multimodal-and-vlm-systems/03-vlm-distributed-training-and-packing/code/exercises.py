"""Starter skeletons for Chapter 14.03: VLM distributed training & packing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LayerProfile:
    """Per-layer forward and decomposed backward timing profile."""

    name: str
    fwd_ms: float
    bwd_w_ms: float
    bwd_d_ms: float
    frozen: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        for val in (self.fwd_ms, self.bwd_w_ms, self.bwd_d_ms):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("layer timings must be finite and non-negative")


@dataclass(frozen=True)
class FrozenPPPlan:
    """Result of frozen-aware pipeline stage partitioning."""

    per_layer_bwd_ms: tuple[float, ...]
    per_layer_total_ms: tuple[float, ...]
    stage_ranges: tuple[tuple[int, int], ...]
    stage_costs_ms: tuple[float, ...]
    bottleneck_ms: float


@dataclass(frozen=True)
class PackedSampleSpec:
    """One multimodal training sample before visual placeholder expansion."""

    text_tokens: tuple[int, ...]
    loss_mask: tuple[int, ...]
    image_patch_counts: tuple[int, ...]
    image_token_id: int = -200

    def __post_init__(self) -> None:
        if not self.text_tokens:
            raise ValueError("text_tokens must be non-empty")
        if len(self.text_tokens) != len(self.loss_mask):
            raise ValueError("text_tokens and loss_mask must have identical lengths")
        if any(m not in (0, 1) or isinstance(m, bool) for m in self.loss_mask):
            raise ValueError("loss_mask entries must be 0 or 1")
        if any(p <= 0 or isinstance(p, bool) for p in self.image_patch_counts):
            raise ValueError("image_patch_counts must contain positive integers")
        placeholders = sum(1 for tok in self.text_tokens if tok == self.image_token_id)
        if placeholders != len(self.image_patch_counts):
            raise ValueError(
                f"placeholder count ({placeholders}) != len(image_patch_counts) "
                f"({len(self.image_patch_counts)})"
            )


@dataclass(frozen=True)
class DualPackedResult:
    """Dual-space THD packing metadata for Vision Encoder and LLM Backbone."""

    vision_cu_seqlens: torch.Tensor
    vision_max_seqlen: int
    llm_cu_seqlens: torch.Tensor
    llm_max_seqlen: int
    expanded_tokens: torch.Tensor
    expanded_loss_mask: torch.Tensor
    num_valid_loss_tokens: int


@dataclass(frozen=True)
class HeteroClusterSpec:
    """Cluster budget and per-module TP timing curves for DistTrain allocation."""

    total_gpus: int
    global_batch_size: int
    microbatch_size: int
    encoder_fwd_by_tp: dict[int, float]
    llm_fwd_by_tp: dict[int, float]
    max_pp_enc: int = 4
    max_pp_lm: int = 16

    def __post_init__(self) -> None:
        if self.total_gpus < 2:
            raise ValueError("total_gpus must be >= 2")
        if self.global_batch_size <= 0 or self.microbatch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if self.global_batch_size % self.microbatch_size != 0:
            raise ValueError("global_batch_size must be divisible by microbatch_size")
        if not self.encoder_fwd_by_tp or not self.llm_fwd_by_tp:
            raise ValueError("encoder_fwd_by_tp and llm_fwd_by_tp must be non-empty")
        if self.max_pp_enc <= 0 or self.max_pp_lm <= 0:
            raise ValueError("max_pp_enc and max_pp_lm must be positive")
        for tp, val in (*self.encoder_fwd_by_tp.items(), *self.llm_fwd_by_tp.items()):
            if tp <= 0 or not math.isfinite(val) or val <= 0.0:
                raise ValueError("TP degrees and timings must be finite and positive")


@dataclass(frozen=True)
class AllocationPlan:
    """Disaggregated GPU allocation and parallelism configuration."""

    x_enc_gpus: int
    tp_enc: int
    dp_enc: int
    pp_enc: int
    y_llm_gpus: int
    tp_lm: int
    dp_lm: int
    pp_lm: int
    t_enc_stage_ms: float
    t_llm_stage_ms: float
    bottleneck_stage_ms: float
    iter_compute_ms: float


@dataclass(frozen=True)
class GradSyncReport:
    """Comparison of naive vs partial-participation compensated gradient sync."""

    active_ranks: int
    total_dp_ranks: int
    global_tokens: int
    has_missing_rank_grad_without_anchor: bool
    naive_avg_max_abs_err: float
    corrected_avg_max_abs_err: float
    per_token_sum_max_abs_err: float


def compute_frozen_aware_stage_costs(
    layers: Sequence[LayerProfile], num_stages: int
) -> FrozenPPPlan:
    """Compute Cornstarch Eqs. (1)-(3) backward costs and optimal PP split."""
    raise NotImplementedError("Implement Exercise 1a: frozen-aware PP partitioning.")


def lpt_balance_dp_samples(
    sample_costs: Sequence[float], dp_size: int
) -> tuple[list[list[int]], list[float]]:
    """Assign samples to DP groups via LPT to minimize max per-rank load."""
    raise NotImplementedError("Implement Exercise 1b: LPT intra-batch DP balancing.")


def order_1f1b_microbatches(
    encoder_costs: Sequence[float],
    pp_size: int,
    llm_stage_cost: float = 4.0,
) -> tuple[list[int], float, float]:
    """Order microbatches via DistTrain Alg. 2 (min first, next p-1 min at tail)."""
    raise NotImplementedError("Implement Exercise 1c: 1F1B microbatch ordering.")


def build_dual_packed_cu_seqlens(
    samples: Sequence[PackedSampleSpec], max_llm_seq_len: int
) -> DualPackedResult:
    """Build vision & LLM THD cu_seqlens with expansion and truncation clamping."""
    raise NotImplementedError("Implement Exercise 1d: dual-space THD packing.")


def solve_disaggregated_vlm_allocation(spec: HeteroClusterSpec) -> AllocationPlan:
    """Find disaggregated (TP, DP, PP) and GPU split (x, y) for min bottleneck."""
    raise NotImplementedError("Implement Exercise 2a: DistTrain allocation solver.")


def simulate_partial_participation_grad_sync(
    rank_image_batches: Sequence[torch.Tensor | None],
    rank_text_tokens: Sequence[int],
) -> GradSyncReport:
    """Simulate DDP AVG vs per-token SUM sync when ranks have zero images."""
    raise NotImplementedError("Implement Exercise 2b: partial-participation sync.")
