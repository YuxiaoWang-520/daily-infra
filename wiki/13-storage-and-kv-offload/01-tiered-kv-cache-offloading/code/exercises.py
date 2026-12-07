"""Starter interfaces and dataclasses for Section 13.01 CPU exercises."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of a prefix-preserving tiered KV lookup."""

    hit_chunks: int
    l1_hit_chunks: int
    l2_hit_chunks: int
    promoted_chunks: int


@dataclass(frozen=True)
class CacheAdmitResult:
    """Summary of admitting a sequence of prefix-ordered chunk keys."""

    admitted_chunks: int
    demoted_to_l2: int
    evicted_from_l2: int
    skipped_due_to_pins: int


@dataclass(frozen=True)
class PrefillAndTransferSpec:
    """Model, hardware, and I/O parameters for offload-vs-recompute analysis."""

    num_layers: int = 32
    hidden_size: int = 4096
    num_q_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 14336
    mlp_matrices: int = 3
    bytes_per_elem: int = 2
    chunk_tokens: int = 256
    gpu_peak_flops: float = 9.89e14
    prefill_mfu: float = 0.50
    link_bandwidth_bps: float = 5.0e10
    io_launch_latency_s: float = 5.0e-6
    kernel_overhead_s: float = 0.002

    def __post_init__(self) -> None:
        positive_ints = (
            ("num_layers", self.num_layers),
            ("hidden_size", self.hidden_size),
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.intermediate_size),
            ("mlp_matrices", self.mlp_matrices),
            ("bytes_per_elem", self.bytes_per_elem),
            ("chunk_tokens", self.chunk_tokens),
        )
        for name, int_val in positive_ints:
            if int_val <= 0:
                raise ValueError(f"{name} must be positive, got {int_val}")
        positive_floats = (
            ("gpu_peak_flops", self.gpu_peak_flops),
            ("prefill_mfu", self.prefill_mfu),
            ("link_bandwidth_bps", self.link_bandwidth_bps),
        )
        for name, float_val in positive_floats:
            if not math.isfinite(float_val) or float_val <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {float_val}")
        if self.prefill_mfu > 1.0:
            raise ValueError(f"prefill_mfu must be <= 1.0, got {self.prefill_mfu}")
        for name, non_neg in (
            ("io_launch_latency_s", self.io_launch_latency_s),
            ("kernel_overhead_s", self.kernel_overhead_s),
        ):
            if not math.isfinite(non_neg) or non_neg < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class OffloadVsRecomputeReport:
    """Latency and effective bandwidth comparison across execution modes."""

    prefix_tokens: int
    suffix_tokens: int
    kv_bytes: int
    num_transfers: int
    transfer_unit_bytes: int
    effective_bandwidth_bps: float
    recompute_time_s: float
    blocking_load_time_s: float
    layerwise_load_time_s: float
    should_load_blocking: bool
    should_load_layerwise: bool


@dataclass(frozen=True)
class LazyOffloadStepEvent:
    """One scheduler step event for GPU free-queue lazy offload simulation."""

    new_allocations: int
    reused_block_ids: tuple[int, ...] = ()
    new_computed_block_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class EvictionAwareConfig:
    """Parameters matching LMCache EvictionAwarePolicy."""

    horizon_steps: float = 2.5
    max_drain_per_step: int = 64
    max_deferral_steps: int = 0
    ema_alpha: float = 0.3

    def __post_init__(self) -> None:
        if not math.isfinite(self.horizon_steps) or self.horizon_steps <= 0.0:
            raise ValueError("horizon_steps must be finite and positive")
        if self.max_drain_per_step < 1:
            raise ValueError("max_drain_per_step must be >= 1")
        if self.max_deferral_steps < 0:
            raise ValueError("max_deferral_steps must be >= 0")
        if not math.isfinite(self.ema_alpha) or not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be finite and in (0, 1]")


@dataclass(frozen=True)
class OffloadPolicyComparison:
    """Comparison of eager vs eviction-aware lazy offload traffic and drops."""

    block_bytes: int
    eager_offloaded_blocks: int
    eager_offloaded_bytes: int
    lazy_offloaded_blocks: int
    lazy_offloaded_bytes: int
    lazy_dropped_evicted: int
    lazy_reused_before_offload: int
    d2h_traffic_reduction_ratio: float


def pack_paged_kv_to_2ltd_chunk(
    paged_kv: torch.Tensor,
    block_ids: Sequence[int],
    block_size: int,
    chunk_size: int,
) -> torch.Tensor:
    """Pack scattered engine paged KV blocks into a contiguous 2LTD chunk."""
    raise NotImplementedError("Implement pack_paged_kv_to_2ltd_chunk in Exercise 1.")


def unpack_2ltd_chunk_to_paged_kv(
    chunk_2ltd: torch.Tensor,
    dst_paged_kv: torch.Tensor,
    block_ids: Sequence[int],
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Unpack a contiguous 2LTD chunk back into scattered engine paged KV blocks."""
    raise NotImplementedError("Implement unpack_2ltd_chunk_to_paged_kv in Exercise 1.")


def compute_rolling_chunk_hashes(
    token_ids: Sequence[int],
    chunk_size: int,
    prefix_seed: bytes = b"lmcache-v1-seed",
) -> list[bytes]:
    """Compute rolling prefix hashes for complete chunks, ignoring remainder."""
    raise NotImplementedError("Implement compute_rolling_chunk_hashes in Exercise 1.")


class PrefixPreservingTieredCache:
    """Two-tier (L1 DRAM + L2 NVMe) prefix-preserving LRU cache with read pinning."""

    def __init__(self, l1_capacity: int, l2_capacity: int) -> None:
        raise NotImplementedError(
            "Implement PrefixPreservingTieredCache in Exercise 1."
        )

    def admit(self, keys: Sequence[bytes]) -> CacheAdmitResult:
        """Admit prefix-ordered keys into L1, demoting LRU victims to L2."""
        raise NotImplementedError("Implement admit in Exercise 1.")

    def lookup_prefix(
        self,
        keys: Sequence[bytes],
        *,
        pin_in_l1: bool = False,
        promote_l2: bool = True,
    ) -> CacheLookupResult:
        """Look up longest contiguous prefix hit across L1 and L2."""
        raise NotImplementedError("Implement lookup_prefix in Exercise 1.")

    def unpin(self, keys: Sequence[bytes]) -> None:
        """Release one read pin per key in L1."""
        raise NotImplementedError("Implement unpin in Exercise 1.")


def analyze_offload_vs_recompute(
    prefix_tokens: int,
    suffix_tokens: int,
    spec: PrefillAndTransferSpec,
    *,
    transfer_granularity_bytes: int | None = None,
) -> OffloadVsRecomputeReport:
    """Analyze recompute vs blocking load vs layer-wise pipelined KV load latency."""
    raise NotImplementedError("Implement analyze_offload_vs_recompute in Exercise 2.")


def find_crossover_seq_len(
    spec: PrefillAndTransferSpec,
    *,
    min_tokens: int = 256,
    max_tokens: int = 1_048_576,
    step_tokens: int = 256,
    layerwise: bool = False,
    transfer_granularity_bytes: int | None = None,
) -> int | None:
    """Find minimum prefix length where loading cached KV beats full Prefill."""
    raise NotImplementedError("Implement find_crossover_seq_len in Exercise 2.")


def simulate_lazy_offload_vs_eager(
    initial_free_queue: Sequence[int],
    events: Sequence[LazyOffloadStepEvent],
    block_bytes: int,
    config: EvictionAwareConfig,
) -> OffloadPolicyComparison:
    """Simulate GPU BlockPool free queue under eager vs eviction-aware lazy offload."""
    raise NotImplementedError("Implement simulate_lazy_offload_vs_eager in Exercise 2.")
