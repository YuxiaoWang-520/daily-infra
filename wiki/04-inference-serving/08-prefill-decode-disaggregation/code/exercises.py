"""Starter skeletons for Section 04.08: Prefill-Decode Disaggregation & KV Transfer.

Complete the functions marked with ``NotImplementedError`` using only the Python
standard library. See ``code/README.md`` and the article's Exercise section for
exact formulas, units, and acceptance criteria.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

BYTES_PER_KIB = 1024
BYTES_PER_GIB = 1024**3
BYTES_PER_GB_SI = 10**9

LeasePolicy = Literal["fixed_short", "fixed_long", "heartbeat_lease"]
LeaseOutcome = Literal[
    "completed",
    "corrupted_stale_read",
    "declined_expired_read",
    "crashed_reclaimed",
    "pool_exhausted",
]


@dataclass(frozen=True)
class ModelKVSpec:
    """KV Cache geometry of a Transformer model (before TP sharding)."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int


@dataclass(frozen=True)
class LinkTransferSpec:
    """Interconnect and per-request / per-layer transfer overhead model."""

    name: str
    effective_bw_gbps_si: float
    num_parallel_links: int = 1
    request_overhead_ms: float = 0.0
    layer_overhead_ms: float = 0.0


@dataclass(frozen=True)
class TransferOverlapReport:
    """Comparison of sequential vs layer-wise pipelined KV transfer latency."""

    model_name: str
    link_name: str
    prompt_tokens: int
    bytes_per_token: int
    total_kv_bytes: int
    total_kv_gib: float
    aggregate_bw_gb_s: float
    prefill_compute_ms: float
    pure_transfer_ms: float
    sequential_ttft_ms: float
    sequential_exposed_ms: float
    pipelined_ttft_ms: float
    pipelined_exposed_ms: float
    crossover_bw_gb_s: float | None
    is_transfer_exposed: bool
    layerwise_is_faster: bool


@dataclass(frozen=True)
class WorkloadSpec:
    """Steady-state inference workload specification."""

    name: str
    prompt_tokens: int
    output_tokens: int
    target_qps: float


@dataclass(frozen=True)
class ClusterNodeBudget:
    """Per-instance hardware capacities under target TTFT and ITL SLOs."""

    total_gpus: int
    gpus_per_p: int
    gpus_per_d: int
    gpus_per_coloc: int
    p_prefill_tok_per_s: float
    d_decode_tok_per_s: float
    d_kv_token_capacity: int
    itl_slo_ms: float
    coloc_prefill_efficiency: float = 0.70
    coloc_decode_efficiency: float = 0.65
    coloc_prefill_tok_per_s: float | None = None
    coloc_decode_tok_per_s: float | None = None
    coloc_kv_token_capacity: int | None = None


@dataclass(frozen=True)
class DisaggPlanResult:
    """Optimal integer (N_P, N_D) split versus colocated baseline."""

    workload_name: str
    n_p: int
    n_d: int
    used_gpus: int
    idle_gpus: int
    p_qps_capacity: float
    d_qps_capacity: float
    disagg_goodput_qps: float
    coloc_instances: int
    coloc_goodput_qps: float
    goodput_speedup: float
    bottleneck: Literal["prefill", "decode", "balanced"]
    meets_target_qps: bool


@dataclass(frozen=True)
class LeaseRequest:
    """One completed prefill request waiting for D-side KV pull."""

    req_id: str
    prefill_done_s: float
    blocks_needed: int
    router_hold_s: float
    d_queue_wait_s: float
    rdma_read_s: float
    d_crashed: bool = False
    d_crash_after_enter_s: float | None = None


@dataclass(frozen=True)
class LeasePolicyConfig:
    """P-side lease expiration and D-side heartbeat renewal settings."""

    policy: LeasePolicy
    p_pool_blocks: int
    initial_lease_s: float
    heartbeat_interval_s: float = 0.0
    lease_extension_s: float = 0.0
    enable_stale_read_guard: bool = True
    safety_margin_s: float | None = None


@dataclass(frozen=True)
class RequestLeaseTrace:
    """Observed lifecycle outcome for a single request in the lease simulator."""

    req_id: str
    outcome: LeaseOutcome
    admitted: bool
    heartbeats_sent: int
    final_lease_expiry_s: float | None
    reclaim_time_s: float | None
    read_end_s: float | None


@dataclass(frozen=True)
class LeaseSimulationReport:
    """Aggregated safety and capacity metrics from the KV lease simulator."""

    policy: LeasePolicy
    enable_stale_read_guard: bool
    total_requests: int
    completed: int
    corrupted_stale_reads: int
    declined_expired_reads: int
    crashed_reclaimed: int
    pool_exhausted: int
    peak_used_blocks: int
    total_dead_block_seconds: float
    traces: tuple[RequestLeaseTrace, ...]


def kv_bytes_per_token(model: ModelKVSpec) -> int:
    """Return exact KV cache bytes per token across all layers (before TP)."""
    raise NotImplementedError("Implement Exercise 1: kv_bytes_per_token")


def analyze_kv_transfer_overlap(
    model: ModelKVSpec,
    link: LinkTransferSpec,
    prompt_tokens: int,
    prefill_compute_ms: float,
) -> TransferOverlapReport:
    """Compare full-request sequential vs layer-wise pipelined KV transfer."""
    raise NotImplementedError("Implement Exercise 1: analyze_kv_transfer_overlap")


def plan_pd_pool(
    workload: WorkloadSpec,
    budget: ClusterNodeBudget,
) -> DisaggPlanResult:
    """Compute optimal integer (N_P, N_D) split vs colocated baseline."""
    raise NotImplementedError("Implement Exercise 2A: plan_pd_pool")


def simulate_kv_leases(
    requests: Sequence[LeaseRequest],
    config: LeasePolicyConfig,
) -> LeaseSimulationReport:
    """Simulate P-side KV block leasing, D-side heartbeats, crashes, and guards."""
    raise NotImplementedError("Implement Exercise 2B: simulate_kv_leases")
