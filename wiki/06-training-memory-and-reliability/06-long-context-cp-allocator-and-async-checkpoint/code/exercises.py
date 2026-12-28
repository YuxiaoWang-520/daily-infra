"""Starter templates for Section 06.06 exercises.

All public signatures and dataclasses match ``answers.py``. Implement the
functions raising ``NotImplementedError`` without altering input contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class UspModelConfig:
    """Configuration for 2D Ulysses x Ring Context Parallel analysis."""

    seq_len: int
    batch_size: int
    hidden_dim: int
    num_q_heads: int
    num_kv_heads: int
    tp_degree: int
    cp_ulysses: int
    cp_ring: int
    dtype_bytes: int = 2
    num_layers: int = 1


@dataclass(frozen=True)
class UspAnalysisResult:
    """Communication, buffer memory, and causal load balance metrics for USP."""

    cp_degree: int
    local_seq_len: int
    head_dim: int
    kv_repeat_factor: int
    ulysses_alltoall_bytes_per_layer_fwd: int
    ulysses_alltoall_bytes_total_fwd: int
    ulysses_qkv_comm_buffer_bytes: int
    ring_p2p_bytes_per_layer_fwd: int
    ring_p2p_bytes_total_fwd: int
    ring_double_buffer_bytes: int
    allgather_kv_buffer_bytes: int
    contiguous_causal_imbalance: float
    headtail_causal_imbalance: float


@dataclass(frozen=True)
class AllocatorEvent:
    """One synthetic allocation or deallocation operation on ExpandableSegmentPool."""

    op: Literal["alloc", "free", "unmap"]
    tag: str
    size_bytes: int = 0
    stream_id: int = 0
    deferred: bool = False


@dataclass(frozen=True)
class PoolSnapshot:
    """Observable device memory, VMM physical pages, and VA reserve statistics."""

    allocated_bytes: int
    active_bytes: int
    mapped_bytes: int
    free_bytes: int
    unmappable_bytes: int
    pinned_by_sliver_bytes: int
    va_reserved_bytes: int
    oom_reason: Optional[str]


@dataclass(frozen=True)
class HostPinnedConfig:
    """Host pinned allocator and shared-memory sizing settings."""

    shard_sizes_bytes: tuple[int, ...]
    pin_memory_min_bytes: int = 5
    pinned_max_round_threshold_mb: Optional[int] = None
    share_memory: bool = True
    cpu_offloaded_moments_bytes: int = 0
    concurrent_inflight_saves: int = 1
    host_ram_budget_bytes: int = 256 * 1024**3
    shm_budget_bytes: int = 64 * 1024**3


@dataclass(frozen=True)
class HostMemoryAudit:
    """Breakdown of logical, rounded pinned, and /dev/shm host footprint."""

    logical_ckpt_bytes: int
    pinned_ckpt_bytes: int
    rounding_waste_bytes: int
    shm_bytes: int
    total_host_peak_bytes: int
    exceeds_host_ram: bool
    exceeds_shm: bool


@dataclass(frozen=True)
class JointScheduleConfig:
    """Coupled training, GC, allocator, and async checkpoint schedule config."""

    total_steps: int
    save_interval: int
    step_compute_s: float
    staging_s: float
    persist_s: float
    async_mode: Literal["disabled", "async", "async_with_pinned_mem"]
    gc_freq: int
    base_device_bytes: int
    cp_peak_transient_bytes: int
    leaked_cycle_bytes_per_step: int
    page_size_bytes: int
    device_hbm_budget_bytes: int
    ckpt_host_footprint_bytes: int
    host_ram_budget_bytes: int


@dataclass(frozen=True)
class JointScheduleReport:
    """End-to-end wall time, backpressure stalls, and device/host peak metrics."""

    total_wall_s: float
    backpressure_stall_s: float
    drain_s: float
    overlap_ratio: float
    peak_device_mapped_bytes: int
    peak_host_bytes: int
    device_oom: bool
    host_oom: bool


def plan_usp_parallelism(cfg: UspModelConfig) -> UspAnalysisResult:
    """Validate Ulysses x Ring constraints and compute communication and memory metrics."""
    raise NotImplementedError("Implement Exercise 1a: plan_usp_parallelism")


def simulate_expandable_pool(
    events: tuple[AllocatorEvent, ...],
    *,
    page_size_bytes: int = 20 * 1024 * 1024,
    stream_reserve_bytes: int = 80 * 1024 * 1024,
    total_va_budget_bytes: int = 256 * 1024 * 1024,
    physical_hbm_budget_bytes: int = 128 * 1024 * 1024,
) -> PoolSnapshot:
    """Simulate VMM page mapping, sliver pinning, multi-stream VA reserve, and unmap."""
    raise NotImplementedError("Implement Exercise 1b: simulate_expandable_pool")


def analyze_host_pinned_memory(cfg: HostPinnedConfig) -> HostMemoryAudit:
    """Compute pinned power-of-two rounding waste, /dev/shm footprint, and host limits."""
    raise NotImplementedError("Implement Exercise 2a: analyze_host_pinned_memory")


def simulate_joint_cp_ckpt_schedule(cfg: JointScheduleConfig) -> JointScheduleReport:
    """Simulate coupled GC, expandable page retention, async staging, and backpressure."""
    raise NotImplementedError("Implement Exercise 2b: simulate_joint_cp_ckpt_schedule")
