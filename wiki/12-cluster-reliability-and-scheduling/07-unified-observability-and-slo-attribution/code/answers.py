"""Reference implementation for Section 12.07 exercises."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from exercises import (
    AttributionScope,
    ChunkDiagnosis,
    ChunkProgress,
    ClusterTick,
    ClusterTopology,
    FaultInjection,
    GpuTickMetric,
    InfraTelemetryWindow,
    PolicyEvaluation,
    PolicyName,
    RingBufferConfig,
    RingBufferReport,
    ServingAttribution,
    ServingReplicaTick,
    ServingTraceSample,
)

FATAL_XID_CODES = frozenset({48, 63, 64, 74, 79, 94, 95})
BYTES_PER_KIB = 1024.0
CKPT_WRITE_CONTENTION_MBPS = 2400.0
HOST_PFC_HIGH_THRESHOLD = 100.0
TOR_PFC_HIGH_THRESHOLD = 180.0
TOR_ECN_HIGH_THRESHOLD = 300.0
THERMAL_TEMP_THRESHOLD_C = 85.0
CLOCK_THROTTLE_RATIO = 0.85
SLOW_PEER_RATIO = 1.40
KV_SATURATION_RATIO = 0.90
TRANSFER_SHARE_THRESHOLD = 0.25
QUEUE_SHARE_THRESHOLD = 0.30
ZERO_TOL = 1e-9

NOMINAL_BUSBW_GBS = 185.0
STRAGGLER_COMPUTE_FACTOR = 1.75
STRAGGLER_CLOCK_RATIO = 0.68
PCIE_DOWNGRADE_RATIO = 0.52
NODE_PCIE_WAIT_FACTOR = 2.40
NODE_PCIE_HOST_PFC = 260.0
NODE_PCIE_PEER_WAIT_MS = 28.0
TOR_STORM_PFC = 420.0
TOR_STORM_HOST_PFC = 310.0
TOR_STORM_BUSBW_SCALE = 0.45
TOR_STORM_WAIT_FACTOR = 2.10
TOR_STORM_PEER_WAIT_MS = 24.0
CKPT_BURST_MBPS = 4200.0
CKPT_BASELINE_MBPS = 450.0
CKPT_KV_FETCH_MS = 310.0
TOR_KV_FETCH_MS = 265.0
GPU_STRAGGLER_WAIT_MS = 75.0
TRANSIENT_JITTER_WAIT_MS = 55.0
XID_HANG_PEER_WAIT_MS = 180.0
XID_FATAL_HANG_CODE = 79
CHUNK_TOTAL_COUNT = 64
CHUNK_STRAGGLER_COUNT = 48
CHUNK_PCIE_STALLED_TX = 24
CHUNK_TOR_STALLED_DONE = 20

MAD_SCALE_TO_SIGMA = 1.4826
MAD_FLOOR_MS = 1.0
ZSCORE_COMPUTE_TRIGGER = 3.5
ZSCORE_WAIT_TRIGGER = 3.5
COMM_WAIT_LOW_THRESHOLD_MS = 20.0
KV_FETCH_SLOW_THRESHOLD_MS = 200.0
SERVING_TTFT_BREACH_MS = 400.0
CONTINUITY_WINDOW_TICKS = 2
MIN_ALERT_CONFIDENCE = 2.0
IMMEDIATE_CONFIDENCE = 4.0
NODE_IO_CONFIDENCE = 2.2
SHARED_STORAGE_CONFIDENCE = 2.2
TOR_CONFIDENCE = 2.5
STRAGGLER_CONFIDENCE = 2.0
FALLBACK_CONFIDENCE = 1.0
NAIVE_CONFIDENCE = 3.0
TOR_AFFECTED_NODE_THRESHOLD = 2
SERVING_REPLICA_GPUS = 4
SERVING_SLO_RECOVERED_RATE = 0.995
SERVING_SLO_TOR_STORM_RATE = 0.72
SERVING_SLO_CKPT_CONTEND_RATE = 0.78
SERVING_SLO_REROUTED_RATE = 0.96
TRAIN_DEGRADED_AVAIL = 0.52
DEFAULT_BASE_KV_FETCH_MS = 12.0
DEFAULT_BASE_QUEUE_MS = 18.0
DEFAULT_BASE_PREFILL_MS = 150.0
BASELINE_COMM_WAIT_MS = 4.0
NOISE_COMPUTE_JITTER_MS = 1.5
NOISE_WAIT_JITTER_MS = 1.5
NOISE_COMM_JITTER_MS = 0.8
NOISE_BUSBW_JITTER_GBS = 3.0
NOISE_HOST_PFC_MAX = 4.0
NOISE_TOR_PFC_MAX = 6.0
NOISE_KV_JITTER_MS = 3.0
NOISE_QUEUE_JITTER_MS = 4.0
NOISE_PREFILL_JITTER_MS = 5.0
NOISE_CKPT_KV_JITTER_MS = 10.0
NOISE_TOR_KV_JITTER_MS = 8.0
RNG_SEED_OFFSET = 1009

JITTER_START_TICK = 8
JITTER_DURATION_TICKS = 1
STRAGGLER_START_TICK = 16
STRAGGLER_DURATION_TICKS = 16
PCIE_START_TICK = 38
PCIE_DURATION_TICKS = 14
CKPT_START_TICK = 58
CKPT_DURATION_TICKS = 14
TOR_START_TICK = 78
TOR_DURATION_TICKS = 14
XID_START_TICK = 98
XID_DURATION_TICKS = 16


@dataclass(frozen=True)
class _DetectionCandidate:
    scope: AttributionScope
    target_id: str
    gpu_ids: tuple[int, ...]
    confidence: float


@dataclass
class _SimAccumulator:
    false_evictions: int = 0
    true_evictions: int = 0
    noise_false_alarms: int = 0
    tp_preds: int = 0
    total_preds: int = 0
    avail_sum: float = 0.0
    slo_sum: float = 0.0


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _validate_ring_cfg(cfg: RingBufferConfig) -> None:
    finite_ok = (
        math.isfinite(cfg.coll_rate_hz)
        and math.isfinite(cfg.burst_factor)
        and math.isfinite(cfg.dump_interval_sec)
    )
    if not finite_ok or cfg.coll_rate_hz <= 0.0 or cfg.burst_factor < 1.0:
        raise ValueError(
            "coll_rate_hz must be finite > 0 and burst_factor finite >= 1.0"
        )
    if cfg.dump_interval_sec <= 0.0 or cfg.ring_capacity <= 0:
        raise ValueError("dump_interval_sec and ring_capacity must be > 0")
    if cfg.bytes_per_record <= 0 or cfg.min_msg_bytes <= 0:
        raise ValueError("bytes_per_record and min_msg_bytes must be > 0")


def compute_ring_buffer_drop_bound(cfg: RingBufferConfig) -> RingBufferReport:
    """Compute overflow risk and safe capacity for a telemetry ring buffer."""
    _validate_ring_cfg(cfg)

    expected = cfg.coll_rate_hz * cfg.dump_interval_sec
    peak = expected * cfg.burst_factor
    dropped = max(0.0, peak - float(cfg.ring_capacity))
    drop_frac = dropped / peak if peak > ZERO_TOL else 0.0
    min_safe = max(1, math.ceil(peak))
    rec_pow2 = _next_power_of_two(min_safe)
    max_safe_interval = float(cfg.ring_capacity) / (cfg.coll_rate_hz * cfg.burst_factor)
    mem_kib = (float(min_safe) * float(cfg.bytes_per_record)) / BYTES_PER_KIB
    return RingBufferReport(
        expected_records_per_window=round(expected, 4),
        peak_records_per_window=round(peak, 4),
        will_overflow=peak > float(cfg.ring_capacity),
        dropped_records=round(dropped, 4),
        drop_fraction=round(drop_frac, 6),
        min_safe_ring_size=min_safe,
        recommended_ring_pow2=rec_pow2,
        max_safe_dump_interval_sec=round(max_safe_interval, 6),
        safe_ring_memory_kib=round(mem_kib, 4),
    )


def classify_mycroft_chunk_state(
    local_state: ChunkProgress,
    remote_state: ChunkProgress | None = None,
) -> ChunkDiagnosis:
    """Classify collective stall/slowdown layer from 3-stage chunk counters."""
    g_ready = local_state.gpu_ready_chunks
    tx = local_state.rdma_transmitted_chunks
    done = local_state.rdma_done_chunks
    if min(g_ready, tx, done) < 0:
        raise ValueError("chunk counters must be non-negative")
    if tx > g_ready or done > tx:
        return ChunkDiagnosis(
            state="counter_skew",
            root_cause="counter_skew_or_corrupt",
            suspect_layer="telemetry",
        )
    if g_ready == 0 and tx == 0 and done == 0:
        return ChunkDiagnosis(
            state="not_started",
            root_cause="uninitialized_or_upstream_blocked",
            suspect_layer="control_or_upstream",
        )
    if g_ready > tx:
        return _diagnose_not_transmitted(remote_state)
    if tx > done:
        return _diagnose_not_delivered(remote_state)
    return ChunkDiagnosis(
        state="gpu_not_ready",
        root_cause="gpu_compute_or_sm_copy_slow",
        suspect_layer="gpu",
    )


def _diagnose_not_transmitted(remote_state: ChunkProgress | None) -> ChunkDiagnosis:
    remote_unready = remote_state is not None and remote_state.gpu_ready_chunks == 0
    cause = (
        "remote_receiver_not_ready"
        if remote_unready
        else "local_pcie_or_rnic_send_stall"
    )
    layer = "remote_rank" if remote_unready else "node_io"
    return ChunkDiagnosis(
        state="not_transmitted", root_cause=cause, suspect_layer=layer
    )


def _diagnose_not_delivered(remote_state: ChunkProgress | None) -> ChunkDiagnosis:
    remote_dead = (
        remote_state is not None
        and remote_state.stalled
        and remote_state.gpu_ready_chunks
        == remote_state.rdma_transmitted_chunks
        == remote_state.rdma_done_chunks
    )
    cause = "remote_receiver_failed" if remote_dead else "network_drop_or_cqe_delay"
    layer = "remote_rank" if remote_dead else "network"
    return ChunkDiagnosis(state="not_delivered", root_cause=cause, suspect_layer=layer)


def _compute_segment_shares(req: ServingTraceSample) -> tuple[float, dict[str, float]]:
    segments = {
        "router_ms": req.router_ms,
        "queue_wait_ms": req.queue_wait_ms,
        "kv_fetch_ms": req.kv_fetch_ms,
        "prefill_exec_ms": req.prefill_exec_ms,
        "pd_xfer_ms": req.pd_xfer_ms,
        "scheduler_overhead_ms": req.scheduler_overhead_ms,
    }
    for name, val in segments.items():
        if val < 0.0:
            raise ValueError(f"segment {name} must be non-negative")
    total_ttft = sum(segments.values())
    denom = total_ttft if total_ttft > ZERO_TOL else 1.0
    shares = {name: round(val / denom, 6) for name, val in segments.items()}
    return total_ttft, shares


def attribute_serving_slo_breach(
    req: ServingTraceSample,
    infra: InfraTelemetryWindow,
    healthy_peer_prefill_ms: float,
    healthy_peer_decode_itl_ms: float,
) -> ServingAttribution:
    """Decompose serving request latency and attribute cross-layer SLO breach."""
    if healthy_peer_prefill_ms <= 0.0 or healthy_peer_decode_itl_ms <= 0.0:
        raise ValueError("healthy peer baselines must be positive")
    total_ttft, shares = _compute_segment_shares(req)
    dominant = max(shares, key=lambda key: shares[key])
    ttft_breach = total_ttft > req.ttft_slo_ms
    itl_breach = req.observed_p99_itl_ms > req.itl_slo_ms
    if not ttft_breach and not itl_breach:
        return ServingAttribution(
            observed_ttft_ms=round(total_ttft, 3),
            ttft_breached=False,
            itl_breached=False,
            dominant_segment=dominant,
            segment_shares=shares,
            root_cause="within_slo",
            scope="healthy",
        )
    cause, scope = _classify_serving_breach(
        req,
        infra,
        shares,
        healthy_peer_prefill_ms,
        healthy_peer_decode_itl_ms,
    )
    return ServingAttribution(
        observed_ttft_ms=round(total_ttft, 3),
        ttft_breached=ttft_breach,
        itl_breached=itl_breach,
        dominant_segment=dominant,
        segment_shares=shares,
        root_cause=cause,
        scope=scope,
    )


def _classify_serving_breach(
    req: ServingTraceSample,
    infra: InfraTelemetryWindow,
    shares: dict[str, float],
    healthy_peer_prefill_ms: float,
    healthy_peer_decode_itl_ms: float,
) -> tuple[str, AttributionScope]:
    if any(code in FATAL_XID_CODES for code in infra.node_xid_codes):
        return "hardware_xid_fault", "gpu"
    xfer_share = shares["kv_fetch_ms"] + shares["pd_xfer_ms"]
    ckpt_contention = (
        infra.colocated_ckpt_active
        and infra.shared_storage_write_mbps >= CKPT_WRITE_CONTENTION_MBPS
    )
    host_nic_only = (
        infra.node_nic_pfc_rate >= HOST_PFC_HIGH_THRESHOLD
        and infra.tor_pfc_rate < TOR_PFC_HIGH_THRESHOLD
    )
    if xfer_share >= TRANSFER_SHARE_THRESHOLD and (ckpt_contention or host_nic_only):
        scope: AttributionScope = "shared_storage" if ckpt_contention else "node_io"
        return "colocated_ckpt_or_host_nic_contention", scope
    if xfer_share >= TRANSFER_SHARE_THRESHOLD and (
        infra.tor_pfc_rate >= TOR_PFC_HIGH_THRESHOLD
        or infra.tor_ecn_rate >= TOR_ECN_HIGH_THRESHOLD
    ):
        return "tor_fabric_congestion", "tor"
    slow_compute = (
        req.prefill_exec_ms > SLOW_PEER_RATIO * healthy_peer_prefill_ms
        or req.observed_p99_itl_ms > SLOW_PEER_RATIO * healthy_peer_decode_itl_ms
    )
    if slow_compute and (
        infra.node_sm_clock_ratio < CLOCK_THROTTLE_RATIO
        or infra.node_gpu_temp_c >= THERMAL_TEMP_THRESHOLD_C
    ):
        return "gpu_thermal_or_clock_throttling", "gpu"
    if shares["queue_wait_ms"] >= QUEUE_SHARE_THRESHOLD and (
        req.preempt_count > 0 or req.kv_usage_ratio >= KV_SATURATION_RATIO
    ):
        return "scheduler_queue_or_kv_saturation", "replica"
    return "workload_burst_or_mixed", "replica"


def _node_tor(node_id: int, topo: ClusterTopology) -> str:
    return f"ToR{node_id // topo.nodes_per_tor}"


def _build_injections(seed: int, topo: ClusterTopology) -> tuple[FaultInjection, ...]:
    rng = random.Random(seed)  # noqa: S311
    train_gpus = [
        node * topo.gpus_per_node + offset
        for node in topo.training_nodes
        for offset in range(topo.gpus_per_node)
    ]
    jitter_gpu_a = rng.choice(train_gpus)
    straggler_gpu = rng.choice([g for g in train_gpus if g != jitter_gpu_a])
    straggler_node = straggler_gpu // topo.gpus_per_node
    pcie_node = rng.choice([n for n in topo.training_nodes if n != straggler_node])
    pcie_gpus = tuple(
        pcie_node * topo.gpus_per_node + i for i in range(topo.gpus_per_node)
    )
    tor_choices = sorted({_node_tor(n, topo) for n in range(topo.num_nodes)})
    tor_choice = rng.choice(tor_choices)
    tor_nodes = tuple(
        n for n in range(topo.num_nodes) if _node_tor(n, topo) == tor_choice
    )
    tor_gpus = tuple(
        n * topo.gpus_per_node + i for n in tor_nodes for i in range(topo.gpus_per_node)
    )
    xid_gpu = rng.choice(
        [g for g in train_gpus if g != straggler_gpu and g not in pcie_gpus]
    )
    healthy_train_peers = [
        g
        for g in train_gpus
        if g not in (straggler_gpu, xid_gpu) and g not in pcie_gpus
    ]
    return (
        FaultInjection(
            event_id="jitter-1",
            fault_type="transient_jitter",
            scope="healthy",
            target_id=f"G{jitter_gpu_a}",
            start_tick=JITTER_START_TICK,
            duration_ticks=JITTER_DURATION_TICKS,
            affected_gpus=(jitter_gpu_a,),
            first_reporter_gpu=rng.choice(healthy_train_peers),
        ),
        FaultInjection(
            event_id="straggler-1",
            fault_type="gpu_thermal_straggler",
            scope="gpu",
            target_id=f"G{straggler_gpu}",
            start_tick=STRAGGLER_START_TICK,
            duration_ticks=STRAGGLER_DURATION_TICKS,
            affected_gpus=(straggler_gpu,),
            affected_nodes=(straggler_node,),
            first_reporter_gpu=rng.choice(healthy_train_peers),
        ),
        FaultInjection(
            event_id="pcie-1",
            fault_type="node_pcie_downgrade",
            scope="node_io",
            target_id=f"N{pcie_node}",
            start_tick=PCIE_START_TICK,
            duration_ticks=PCIE_DURATION_TICKS,
            affected_gpus=pcie_gpus,
            affected_nodes=(pcie_node,),
            first_reporter_gpu=rng.choice(healthy_train_peers),
        ),
        FaultInjection(
            event_id="ckpt-1",
            fault_type="ckpt_storage_contention",
            scope="shared_storage",
            target_id="Storage0",
            start_tick=CKPT_START_TICK,
            duration_ticks=CKPT_DURATION_TICKS,
            affected_nodes=topo.serving_nodes,
        ),
        FaultInjection(
            event_id="tor-1",
            fault_type="tor_pfc_storm",
            scope="tor",
            target_id=tor_choice,
            start_tick=TOR_START_TICK,
            duration_ticks=TOR_DURATION_TICKS,
            affected_gpus=tor_gpus,
            affected_nodes=tor_nodes,
            affected_tor=tor_choice,
            first_reporter_gpu=rng.choice(healthy_train_peers),
        ),
        FaultInjection(
            event_id="xid-1",
            fault_type="silent_xid_hang",
            scope="gpu",
            target_id=f"G{xid_gpu}",
            start_tick=XID_START_TICK,
            duration_ticks=XID_DURATION_TICKS,
            affected_gpus=(xid_gpu,),
            affected_nodes=(xid_gpu // topo.gpus_per_node,),
            first_reporter_gpu=rng.choice(healthy_train_peers),
        ),
    )


def _active_faults(
    tick: int, injections: tuple[FaultInjection, ...]
) -> list[FaultInjection]:
    return [
        inj
        for inj in injections
        if inj.start_tick <= tick < inj.start_tick + inj.duration_ticks
    ]


@dataclass(frozen=True)
class _GpuContext:
    gpu_id: int
    node_id: int
    tor_id: str
    is_train: bool
    topo: ClusterTopology


@dataclass
class _SimState:
    policy: PolicyName
    injections: tuple[FaultInjection, ...]
    mitigated_events: set[str]
    detected_events: dict[str, int]
    evicted_pool: set[int]
    acc: _SimAccumulator


@dataclass
class _GpuSignalState:
    compute: float
    comm_wait: float
    comm_exec: float
    busbw: float
    sm_clock: float
    pcie_bw: float
    host_pfc: float
    tor_pfc: float
    ckpt_mbps: float
    xid_code: int | None
    chunk: ChunkProgress


def _apply_straggler_fault(
    inj: FaultInjection, ctx: _GpuContext, state: _GpuSignalState
) -> None:
    if ctx.gpu_id in inj.affected_gpus:
        state.compute = ctx.topo.base_train_compute_ms * STRAGGLER_COMPUTE_FACTOR
        state.sm_clock = STRAGGLER_CLOCK_RATIO
        state.chunk = ChunkProgress(
            ctx.gpu_id,
            CHUNK_STRAGGLER_COUNT,
            CHUNK_STRAGGLER_COUNT,
            CHUNK_STRAGGLER_COUNT,
        )
    elif ctx.is_train:
        state.comm_wait += GPU_STRAGGLER_WAIT_MS


def _apply_pcie_fault(
    inj: FaultInjection, ctx: _GpuContext, state: _GpuSignalState
) -> None:
    if ctx.node_id in inj.affected_nodes:
        state.pcie_bw = PCIE_DOWNGRADE_RATIO
        state.host_pfc = NODE_PCIE_HOST_PFC
        state.busbw *= PCIE_DOWNGRADE_RATIO
        state.comm_exec *= NODE_PCIE_WAIT_FACTOR
        state.chunk = ChunkProgress(
            ctx.gpu_id,
            CHUNK_TOTAL_COUNT,
            CHUNK_PCIE_STALLED_TX,
            CHUNK_PCIE_STALLED_TX,
            stalled=True,
        )
    elif ctx.is_train:
        state.comm_wait += NODE_PCIE_PEER_WAIT_MS


def _apply_tor_fault(
    inj: FaultInjection, ctx: _GpuContext, state: _GpuSignalState
) -> None:
    if ctx.tor_id == inj.affected_tor:
        state.tor_pfc = TOR_STORM_PFC
        state.host_pfc = TOR_STORM_HOST_PFC
        state.busbw *= TOR_STORM_BUSBW_SCALE
        state.comm_exec *= TOR_STORM_WAIT_FACTOR
        state.chunk = ChunkProgress(
            ctx.gpu_id,
            CHUNK_TOTAL_COUNT,
            CHUNK_TOTAL_COUNT,
            CHUNK_TOR_STALLED_DONE,
            stalled=True,
        )
    elif ctx.is_train:
        state.comm_wait += TOR_STORM_PEER_WAIT_MS


def _apply_xid_fault(
    inj: FaultInjection, ctx: _GpuContext, state: _GpuSignalState
) -> None:
    if ctx.gpu_id in inj.affected_gpus:
        state.xid_code = XID_FATAL_HANG_CODE
        state.comm_exec = 0.0
        state.busbw = 0.0
        state.chunk = ChunkProgress(ctx.gpu_id, 0, 0, 0, stalled=True)
    elif ctx.is_train:
        state.comm_wait += XID_HANG_PEER_WAIT_MS


def _apply_fault_to_gpu(
    inj: FaultInjection,
    ctx: _GpuContext,
    state: _GpuSignalState,
) -> None:
    if inj.fault_type == "transient_jitter" and ctx.gpu_id in inj.affected_gpus:
        state.compute += TRANSIENT_JITTER_WAIT_MS
    elif inj.fault_type == "gpu_thermal_straggler":
        _apply_straggler_fault(inj, ctx, state)
    elif inj.fault_type == "node_pcie_downgrade":
        _apply_pcie_fault(inj, ctx, state)
    elif inj.fault_type == "ckpt_storage_contention" and ctx.is_train:
        state.ckpt_mbps = CKPT_BURST_MBPS
    elif inj.fault_type == "tor_pfc_storm":
        _apply_tor_fault(inj, ctx, state)
    elif inj.fault_type == "silent_xid_hang":
        _apply_xid_fault(inj, ctx, state)


def _build_gpu_tick(
    gpu_id: int,
    topo: ClusterTopology,
    active: list[FaultInjection],
    rng: random.Random,
) -> GpuTickMetric:
    node_id = gpu_id // topo.gpus_per_node
    tor_id = _node_tor(node_id, topo)
    is_train = node_id in topo.training_nodes
    ctx = _GpuContext(gpu_id, node_id, tor_id, is_train, topo)
    state = _GpuSignalState(
        compute=topo.base_train_compute_ms
        + rng.uniform(-NOISE_COMPUTE_JITTER_MS, NOISE_COMPUTE_JITTER_MS),
        comm_wait=BASELINE_COMM_WAIT_MS + rng.uniform(0.0, NOISE_WAIT_JITTER_MS),
        comm_exec=topo.base_train_comm_ms
        + rng.uniform(-NOISE_COMM_JITTER_MS, NOISE_COMM_JITTER_MS),
        busbw=NOMINAL_BUSBW_GBS
        + rng.uniform(-NOISE_BUSBW_JITTER_GBS, NOISE_BUSBW_JITTER_GBS),
        sm_clock=1.0,
        pcie_bw=1.0,
        host_pfc=rng.uniform(0.0, NOISE_HOST_PFC_MAX),
        tor_pfc=rng.uniform(0.0, NOISE_TOR_PFC_MAX),
        ckpt_mbps=CKPT_BASELINE_MBPS if is_train else 0.0,
        xid_code=None,
        chunk=ChunkProgress(
            gpu_id, CHUNK_TOTAL_COUNT, CHUNK_TOTAL_COUNT, CHUNK_TOTAL_COUNT
        ),
    )
    for inj in active:
        _apply_fault_to_gpu(inj, ctx, state)
    return GpuTickMetric(
        gpu_id=gpu_id,
        node_id=node_id,
        tor_id=tor_id,
        role="train" if is_train else "serve",
        compute_ms=round(state.compute, 3),
        comm_wait_ms=round(state.comm_wait, 3),
        comm_exec_ms=round(state.comm_exec, 3),
        busbw_gbs=round(state.busbw, 3),
        sm_clock_ratio=round(state.sm_clock, 3),
        pcie_bw_ratio=round(state.pcie_bw, 3),
        host_pfc_rate=round(state.host_pfc, 2),
        tor_pfc_rate=round(state.tor_pfc, 2),
        ckpt_write_mbps=round(state.ckpt_mbps, 2),
        xid_code=state.xid_code,
        chunk_state=state.chunk if is_train else None,
    )


def _build_serving_replicas(
    topo: ClusterTopology,
    active: list[FaultInjection],
    rng: random.Random,
) -> tuple[ServingReplicaTick, ...]:
    replicas: list[ServingReplicaTick] = []
    for node_id in topo.serving_nodes:
        tor_id = _node_tor(node_id, topo)
        for sub_idx in range(topo.gpus_per_node // SERVING_REPLICA_GPUS):
            base_gpu = node_id * topo.gpus_per_node + sub_idx * SERVING_REPLICA_GPUS
            gpu_ids = tuple(range(base_gpu, base_gpu + SERVING_REPLICA_GPUS))
            kv_fetch = DEFAULT_BASE_KV_FETCH_MS + rng.uniform(0.0, NOISE_KV_JITTER_MS)
            queue_wait = DEFAULT_BASE_QUEUE_MS + rng.uniform(0.0, NOISE_QUEUE_JITTER_MS)
            prefill = DEFAULT_BASE_PREFILL_MS + rng.uniform(
                -NOISE_PREFILL_JITTER_MS, NOISE_PREFILL_JITTER_MS
            )
            itl = topo.base_itl_ms + rng.uniform(-1.0, 1.0)
            slo_ok = SERVING_SLO_RECOVERED_RATE
            for inj in active:
                if inj.fault_type == "ckpt_storage_contention":
                    kv_fetch = CKPT_KV_FETCH_MS + rng.uniform(
                        -NOISE_CKPT_KV_JITTER_MS, NOISE_CKPT_KV_JITTER_MS
                    )
                    slo_ok = min(slo_ok, SERVING_SLO_CKPT_CONTEND_RATE)
                elif inj.fault_type == "tor_pfc_storm" and tor_id == inj.affected_tor:
                    kv_fetch = TOR_KV_FETCH_MS + rng.uniform(
                        -NOISE_TOR_KV_JITTER_MS, NOISE_TOR_KV_JITTER_MS
                    )
                    slo_ok = min(slo_ok, SERVING_SLO_TOR_STORM_RATE)
            replicas.append(
                ServingReplicaTick(
                    replica_id=f"R-{node_id}-{sub_idx}",
                    node_id=node_id,
                    tor_id=tor_id,
                    gpu_ids=gpu_ids,
                    p99_ttft_ms=round(kv_fetch + queue_wait + prefill, 2),
                    p99_itl_ms=round(itl, 2),
                    kv_fetch_ms=round(kv_fetch, 2),
                    queue_wait_ms=round(queue_wait, 2),
                    prefill_exec_ms=round(prefill, 2),
                    slo_ok_rate=round(slo_ok, 4),
                )
            )
    return tuple(replicas)


def generate_cluster_scenario(
    seed: int,
    topo: ClusterTopology | None = None,
    num_ticks: int = 120,
) -> tuple[ClusterTopology, tuple[FaultInjection, ...], tuple[ClusterTick, ...]]:
    """Generate deterministic multi-fault 64-GPU training-inference telemetry trace."""
    if num_ticks <= 0:
        raise ValueError("num_ticks must be positive")
    cfg = topo if topo is not None else ClusterTopology()
    rng = random.Random(seed + RNG_SEED_OFFSET)  # noqa: S311
    injections = _build_injections(seed, cfg)
    total_gpus = cfg.num_nodes * cfg.gpus_per_node
    ticks: list[ClusterTick] = []
    for tick_idx in range(num_ticks):
        active = _active_faults(tick_idx, injections)
        gpu_rows = tuple(
            _build_gpu_tick(gid, cfg, active, rng) for gid in range(total_gpus)
        )
        serving_rows = _build_serving_replicas(cfg, active, rng)
        first_wd = next(
            (
                inj.first_reporter_gpu
                for inj in active
                if inj.first_reporter_gpu is not None
            ),
            None,
        )
        ticks.append(
            ClusterTick(
                tick=tick_idx,
                gpu_metrics=gpu_rows,
                serving_replicas=serving_rows,
                first_watchdog_gpu=first_wd,
            )
        )
    return cfg, injections, tuple(ticks)


def _robust_z_scores(values: list[float]) -> list[float]:
    med = float(median(values))
    abs_devs = [abs(v - med) for v in values]
    mad = max(float(median(abs_devs)) * MAD_SCALE_TO_SIGMA, MAD_FLOOR_MS)
    return [(v - med) / mad for v in values]


def _detect_xid_or_tor(
    tick: ClusterTick, train_gpus: list[GpuTickMetric]
) -> _DetectionCandidate | None:
    for g in train_gpus:
        if g.xid_code is not None and g.xid_code in FATAL_XID_CODES:
            return _DetectionCandidate(
                "gpu", f"G{g.gpu_id}", (g.gpu_id,), IMMEDIATE_CONFIDENCE
            )
    tor_nodes: dict[str, set[int]] = defaultdict(set)
    for g in tick.gpu_metrics:
        if g.tor_pfc_rate >= TOR_PFC_HIGH_THRESHOLD:
            tor_nodes[g.tor_id].add(g.node_id)
    for tor_id, nodes in tor_nodes.items():
        if len(nodes) >= TOR_AFFECTED_NODE_THRESHOLD:
            gpus = tuple(g.gpu_id for g in tick.gpu_metrics if g.tor_id == tor_id)
            return _DetectionCandidate("tor", tor_id, gpus, TOR_CONFIDENCE)
    return None


def _detect_pcie_or_ckpt(
    tick: ClusterTick, train_gpus: list[GpuTickMetric]
) -> _DetectionCandidate | None:
    for g in train_gpus:
        chunk = g.chunk_state
        if (
            chunk is not None
            and chunk.gpu_ready_chunks > chunk.rdma_transmitted_chunks
            and g.host_pfc_rate >= HOST_PFC_HIGH_THRESHOLD
        ):
            node_gpus = tuple(
                row.gpu_id for row in train_gpus if row.node_id == g.node_id
            )
            return _DetectionCandidate(
                "node_io", f"N{g.node_id}", node_gpus, NODE_IO_CONFIDENCE
            )
    ckpt_burst = any(
        g.ckpt_write_mbps >= CKPT_WRITE_CONTENTION_MBPS for g in train_gpus
    )
    kv_slow = any(
        r.kv_fetch_ms > KV_FETCH_SLOW_THRESHOLD_MS for r in tick.serving_replicas
    )
    if ckpt_burst and kv_slow:
        return _DetectionCandidate(
            "shared_storage", "Storage0", (), SHARED_STORAGE_CONFIDENCE
        )
    return None


def _detect_cog_candidate(tick: ClusterTick) -> _DetectionCandidate | None:
    train_gpus = [g for g in tick.gpu_metrics if g.role == "train"]
    hit = _detect_xid_or_tor(tick, train_gpus) or _detect_pcie_or_ckpt(tick, train_gpus)
    if hit is not None:
        return hit
    comp_z = _robust_z_scores([g.compute_ms for g in train_gpus])
    for g, z_val in zip(train_gpus, comp_z):
        if (
            z_val >= ZSCORE_COMPUTE_TRIGGER
            and g.comm_wait_ms < COMM_WAIT_LOW_THRESHOLD_MS
        ):
            weight = (
                STRAGGLER_CONFIDENCE
                if g.sm_clock_ratio < CLOCK_THROTTLE_RATIO
                else FALLBACK_CONFIDENCE
            )
            return _DetectionCandidate("gpu", f"G{g.gpu_id}", (g.gpu_id,), weight)
    return None


def _select_naive_candidate(tick: ClusterTick) -> _DetectionCandidate | None:
    if tick.first_watchdog_gpu is not None:
        gid = tick.first_watchdog_gpu
        return _DetectionCandidate("gpu", f"G{gid}", (gid,), NAIVE_CONFIDENCE)
    bad_rep = next(
        (r for r in tick.serving_replicas if r.p99_ttft_ms > SERVING_TTFT_BREACH_MS),
        None,
    )
    if bad_rep is not None:
        return _DetectionCandidate(
            "replica", bad_rep.replica_id, bad_rep.gpu_ids, NAIVE_CONFIDENCE
        )
    return None


def _select_single_layer_candidate(tick: ClusterTick) -> _DetectionCandidate | None:
    train_gpus = [g for g in tick.gpu_metrics if g.role == "train"]
    totals = [g.compute_ms + g.comm_wait_ms + g.comm_exec_ms for g in train_gpus]
    z_vals = _robust_z_scores(totals)
    bad = [g for g, zv in zip(train_gpus, z_vals) if zv >= ZSCORE_WAIT_TRIGGER]
    if bad:
        worst = max(bad, key=lambda row: row.compute_ms + row.comm_wait_ms)
        return _DetectionCandidate(
            "gpu", f"G{worst.gpu_id}", (worst.gpu_id,), NAIVE_CONFIDENCE
        )
    bad_reps = [
        r for r in tick.serving_replicas if r.p99_ttft_ms > SERVING_TTFT_BREACH_MS
    ]
    if bad_reps:
        gpus = tuple(gid for rep in bad_reps for gid in rep.gpu_ids)
        return _DetectionCandidate(
            "replica", bad_reps[0].replica_id, gpus, NAIVE_CONFIDENCE
        )
    return None


def _match_active_injection(
    tick_idx: int,
    target_id: str,
    injections: tuple[FaultInjection, ...],
) -> FaultInjection | None:
    for inj in injections:
        if (
            inj.start_tick <= tick_idx < inj.start_tick + inj.duration_ticks
            and inj.target_id == target_id
        ):
            return inj
    return None


def _compute_tick_slo(
    tick: ClusterTick,
    mitigated_events: set[str],
    active: list[FaultInjection],
    evicted_pool: set[int],
) -> tuple[float, float]:
    unmitigated = [inj for inj in active if inj.event_id not in mitigated_events]
    train_ok = 1.0
    for inj in unmitigated:
        if inj.scope in ("gpu", "node_io", "tor"):
            rate = 0.0 if inj.fault_type == "silent_xid_hang" else TRAIN_DEGRADED_AVAIL
            train_ok = min(train_ok, rate)

    if not tick.serving_replicas:
        return train_ok, 1.0

    unmitigated_serving = [
        inj for inj in unmitigated if inj.scope in ("shared_storage", "tor")
    ]
    tor_mitigated = any(
        inj.event_id in mitigated_events for inj in active if inj.scope == "tor"
    )
    if not unmitigated_serving:
        slo_vals = [SERVING_SLO_RECOVERED_RATE for _ in tick.serving_replicas]
    elif tor_mitigated and all(
        inj.scope == "tor" or inj.event_id in mitigated_events for inj in active
    ):
        slo_vals = [SERVING_SLO_REROUTED_RATE for _ in tick.serving_replicas]
    else:
        slo_vals = [r.slo_ok_rate for r in tick.serving_replicas]

    healthy_rep_frac = sum(
        1.0
        for rep in tick.serving_replicas
        if not any(gid in evicted_pool for gid in rep.gpu_ids)
    ) / float(len(tick.serving_replicas))
    mean_slo = (sum(slo_vals) / float(len(slo_vals))) * healthy_rep_frac
    return train_ok, mean_slo


def _pick_candidate(
    policy: PolicyName, tick: ClusterTick
) -> _DetectionCandidate | None:
    if policy == "naive_first_reporter":
        return _select_naive_candidate(tick)
    if policy == "single_layer_zscore":
        return _select_single_layer_candidate(tick)
    return _detect_cog_candidate(tick)


def _apply_candidate_decision(
    cand: _DetectionCandidate,
    tick_idx: int,
    active: list[FaultInjection],
    state: _SimState,
) -> None:
    matched = _match_active_injection(tick_idx, cand.target_id, state.injections)
    if matched is not None and matched.event_id in state.mitigated_events:
        return
    if (
        matched is None
        and set(cand.gpu_ids).issubset(state.evicted_pool)
        and cand.gpu_ids
    ):
        return

    state.acc.total_preds += 1
    if matched is not None and matched.scope != "healthy":
        state.acc.tp_preds += 1
        state.detected_events.setdefault(
            matched.event_id, tick_idx - matched.start_tick + 1
        )
        state.mitigated_events.add(matched.event_id)
        if cand.scope in ("gpu", "node_io"):
            state.acc.true_evictions += len(cand.gpu_ids)
        elif state.policy != "unified_cog_map_guarded":
            new_bad = [g for g in cand.gpu_ids if g not in state.evicted_pool]
            state.acc.false_evictions += len(new_bad)
            state.evicted_pool.update(new_bad)
        return

    has_active_real = any(inj.scope != "healthy" for inj in active)
    if (matched is not None and matched.scope == "healthy") or (
        matched is None and not has_active_real
    ):
        state.acc.noise_false_alarms += 1
    new_false = [g for g in cand.gpu_ids if g not in state.evicted_pool]
    state.acc.false_evictions += len(new_false)
    state.evicted_pool.update(new_false)


def _update_continuity(
    cand: _DetectionCandidate | None,
    consecutive: dict[str, int],
    map_scores: dict[str, float],
) -> None:
    if cand is None:
        consecutive.clear()
        map_scores.clear()
        return
    for key in list(consecutive.keys()):
        if key != cand.target_id:
            del consecutive[key]
    for key in list(map_scores.keys()):
        if key != cand.target_id:
            del map_scores[key]
    consecutive[cand.target_id] += 1
    map_scores[cand.target_id] += cand.confidence


def simulate_observability_policy(
    policy: PolicyName,
    topo: ClusterTopology,
    injections: tuple[FaultInjection, ...],
    ticks: tuple[ClusterTick, ...],
    seed: int = 0,
) -> PolicyEvaluation:
    """Simulate root-cause attribution and automated mitigation over a cluster trace."""
    if not ticks:
        raise ValueError("ticks must be non-empty")
    total_gpus = topo.num_nodes * topo.gpus_per_node
    map_scores: dict[str, float] = defaultdict(float)
    consecutive: dict[str, int] = defaultdict(int)
    state = _SimState(
        policy=policy,
        injections=injections,
        mitigated_events=set(),
        detected_events={},
        evicted_pool=set(),
        acc=_SimAccumulator(),
    )

    for tick in ticks:
        active = _active_faults(tick.tick, injections)
        cand = _pick_candidate(policy, tick)
        _update_continuity(cand, consecutive, map_scores)
        if cand is not None:
            should_fire = (
                policy != "unified_cog_map_guarded"
                or cand.confidence >= IMMEDIATE_CONFIDENCE
                or (
                    consecutive[cand.target_id] >= CONTINUITY_WINDOW_TICKS
                    and map_scores[cand.target_id] >= MIN_ALERT_CONFIDENCE
                )
            )
            if should_fire:
                _apply_candidate_decision(cand, tick.tick, active, state)

        train_ok, serve_slo = _compute_tick_slo(
            tick, state.mitigated_events, active, state.evicted_pool
        )
        healthy_frac = max(
            0.0, float(total_gpus - len(state.evicted_pool)) / float(total_gpus)
        )
        state.acc.avail_sum += train_ok * healthy_frac
        state.acc.slo_sum += serve_slo

    real_faults = [inj for inj in injections if inj.scope != "healthy"]
    precision = (
        float(state.acc.tp_preds) / float(state.acc.total_preds)
        if state.acc.total_preds > 0
        else 1.0
    )
    recall = (
        float(len(state.detected_events)) / float(len(real_faults))
        if real_faults
        else 1.0
    )
    mean_ttd = (
        sum(state.detected_events.values()) / float(len(state.detected_events))
        if state.detected_events
        else float(len(ticks))
    )
    n_ticks = float(len(ticks))
    return PolicyEvaluation(
        policy=policy,
        seed=seed,
        root_cause_precision=round(precision, 4),
        root_cause_recall=round(recall, 4),
        false_evictions=state.acc.false_evictions,
        true_evictions=state.acc.true_evictions,
        noise_false_alarms=state.acc.noise_false_alarms,
        mean_detection_ticks=round(mean_ttd, 2),
        effective_cluster_availability=round(state.acc.avail_sum / n_ticks, 4),
        serving_slo_attainment=round(state.acc.slo_sum / n_ticks, 4),
    )
