"""Starter template and data structures for Section 12.07 exercises."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PolicyName = Literal[
    "naive_first_reporter",
    "single_layer_zscore",
    "cross_layer_no_guard",
    "unified_cog_map_guarded",
]

AttributionScope = Literal[
    "healthy",
    "gpu",
    "node_io",
    "replica",
    "tor",
    "shared_storage",
]


@dataclass(frozen=True)
class RingBufferConfig:
    """Configuration for sizing an NCCL Inspector or Flight Recorder ring buffer."""

    coll_rate_hz: float
    burst_factor: float
    dump_interval_sec: float
    ring_capacity: int = 1024
    bytes_per_record: int = 192
    min_msg_bytes: int = 8192


@dataclass(frozen=True)
class RingBufferReport:
    """Drop-risk analysis and safe sizing recommendation for a telemetry ring buffer."""

    expected_records_per_window: float
    peak_records_per_window: float
    will_overflow: bool
    dropped_records: float
    drop_fraction: float
    min_safe_ring_size: int
    recommended_ring_pow2: int
    max_safe_dump_interval_sec: float
    safe_ring_memory_kib: float


@dataclass(frozen=True)
class ChunkProgress:
    """Three-stage counters inspired by Mycroft (GPU_ready, RDMA_tx, RDMA_done)."""

    rank_id: int
    gpu_ready_chunks: int
    rdma_transmitted_chunks: int
    rdma_done_chunks: int
    stalled: bool = False


@dataclass(frozen=True)
class ChunkDiagnosis:
    """Attributed collective progress diagnosis from local and peer counters."""

    state: str
    root_cause: str
    suspect_layer: str


@dataclass(frozen=True)
class ServingTraceSample:
    """End-to-end request trace segments for a single LLM serving request."""

    request_id: str
    replica_id: str
    node_id: str
    tor_id: str
    router_ms: float
    queue_wait_ms: float
    kv_fetch_ms: float
    prefill_exec_ms: float
    pd_xfer_ms: float
    scheduler_overhead_ms: float
    observed_p99_itl_ms: float
    ttft_slo_ms: float
    itl_slo_ms: float
    preempt_count: int = 0
    kv_usage_ratio: float = 0.0


@dataclass(frozen=True)
class InfraTelemetryWindow:
    """Co-located infrastructure telemetry aligned to the request's time window."""

    node_gpu_temp_c: float
    node_sm_clock_ratio: float
    node_nic_pfc_rate: float
    tor_pfc_rate: float
    tor_ecn_rate: float
    shared_storage_write_mbps: float
    colocated_ckpt_active: bool
    node_xid_codes: tuple[int, ...] = ()


@dataclass(frozen=True)
class ServingAttribution:
    """Critical-path breakdown and cross-layer root cause for a serving SLO check."""

    observed_ttft_ms: float
    ttft_breached: bool
    itl_breached: bool
    dominant_segment: str
    segment_shares: dict[str, float]
    root_cause: str
    scope: AttributionScope


@dataclass(frozen=True)
class ClusterTopology:
    """64-GPU shared training-inference cluster topology."""

    num_nodes: int = 8
    gpus_per_node: int = 8
    nodes_per_tor: int = 4
    training_nodes: tuple[int, ...] = (0, 1, 4, 5)
    serving_nodes: tuple[int, ...] = (2, 3, 6, 7)
    dp_size: int = 2
    pp_size: int = 2
    tp_size: int = 8
    spare_gpu_budget: int = 8
    base_train_compute_ms: float = 100.0
    base_train_comm_ms: float = 20.0
    base_ttft_ms: float = 180.0
    base_itl_ms: float = 24.0
    ttft_slo_ms: float = 400.0
    itl_slo_ms: float = 40.0


@dataclass(frozen=True)
class FaultInjection:
    """Injected fault or transient jitter event in the 64-GPU cluster."""

    event_id: str
    fault_type: str
    scope: AttributionScope
    target_id: str
    start_tick: int
    duration_ticks: int
    affected_gpus: tuple[int, ...] = ()
    affected_nodes: tuple[int, ...] = ()
    affected_tor: str | None = None
    first_reporter_gpu: int | None = None


@dataclass(frozen=True)
class GpuTickMetric:
    """Per-GPU telemetry observed at a single 10-second tick."""

    gpu_id: int
    node_id: int
    tor_id: str
    role: Literal["train", "serve"]
    compute_ms: float
    comm_wait_ms: float
    comm_exec_ms: float
    busbw_gbs: float
    sm_clock_ratio: float
    pcie_bw_ratio: float
    host_pfc_rate: float
    tor_pfc_rate: float
    ckpt_write_mbps: float
    xid_code: int | None
    chunk_state: ChunkProgress | None


@dataclass(frozen=True)
class ServingReplicaTick:
    """Per-replica inference telemetry observed at a single 10-second tick."""

    replica_id: str
    node_id: int
    tor_id: str
    gpu_ids: tuple[int, ...]
    p99_ttft_ms: float
    p99_itl_ms: float
    kv_fetch_ms: float
    queue_wait_ms: float
    prefill_exec_ms: float
    slo_ok_rate: float


@dataclass(frozen=True)
class ClusterTick:
    """Aligned snapshot of all 64 GPUs and inference replicas at one tick."""

    tick: int
    gpu_metrics: tuple[GpuTickMetric, ...]
    serving_replicas: tuple[ServingReplicaTick, ...]
    first_watchdog_gpu: int | None = None


@dataclass(frozen=True)
class PolicyEvaluation:
    """Aggregated evaluation metrics for one attribution & mitigation policy."""

    policy: PolicyName
    seed: int
    root_cause_precision: float
    root_cause_recall: float
    false_evictions: int
    true_evictions: int
    noise_false_alarms: int
    mean_detection_ticks: float
    effective_cluster_availability: float
    serving_slo_attainment: float


def compute_ring_buffer_drop_bound(cfg: RingBufferConfig) -> RingBufferReport:
    """Compute overflow risk and safe capacity for a telemetry ring buffer."""
    raise NotImplementedError("Implement Exercise 1a in answers.py")


def classify_mycroft_chunk_state(
    local_state: ChunkProgress,
    remote_state: ChunkProgress | None = None,
) -> ChunkDiagnosis:
    """Classify collective stall/slowdown layer from 3-stage chunk counters."""
    raise NotImplementedError("Implement Exercise 1b in answers.py")


def attribute_serving_slo_breach(
    req: ServingTraceSample,
    infra: InfraTelemetryWindow,
    healthy_peer_prefill_ms: float,
    healthy_peer_decode_itl_ms: float,
) -> ServingAttribution:
    """Decompose serving request latency and attribute cross-layer SLO breach."""
    raise NotImplementedError("Implement Exercise 1c in answers.py")


def generate_cluster_scenario(
    seed: int,
    topo: ClusterTopology | None = None,
    num_ticks: int = 120,
) -> tuple[ClusterTopology, tuple[FaultInjection, ...], tuple[ClusterTick, ...]]:
    """Generate deterministic multi-fault 64-GPU training-inference telemetry trace."""
    raise NotImplementedError("Implement Exercise 2a in answers.py")


def simulate_observability_policy(
    policy: PolicyName,
    topo: ClusterTopology,
    injections: tuple[FaultInjection, ...],
    ticks: tuple[ClusterTick, ...],
    seed: int = 0,
) -> PolicyEvaluation:
    """Simulate root-cause attribution and automated mitigation over a cluster trace."""
    raise NotImplementedError("Implement Exercise 2b in answers.py")
