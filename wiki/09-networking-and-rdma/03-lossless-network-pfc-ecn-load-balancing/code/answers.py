"""Reference implementations for Section 09.03 coding exercises (stdlib only)."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import TypedDict

from exercises import (
    DcqcnPfcConfig,
    DcqcnPfcResult,
    FabricSpec,
    HeadroomReport,
    HeadroomSpec,
    LoadBalanceReport,
    RoutingMode,
    WorkloadPattern,
)

BYTES_PER_US_PER_GBPS = 125.0
BITS_PER_PAUSE_QUANTUM = 512.0
MAX_PAUSE_QUANTA = 65535.0
_TIME_EPS_US = 1e-12
_MIN_ETHERNET_FRAME_BYTES = 64
_MAX_OOO_SAMPLE_PACKETS = 512
_VALID_WORKLOADS: frozenset[str] = frozenset(
    {"allreduce_non_rail", "allreduce_rail_aligned", "alltoall_cross_rail"}
)
_VALID_ROUTING_MODES: frozenset[str] = frozenset({"ecmp_multi_qp", "packet_spraying"})


class Exercise1SuiteReport(TypedDict):
    """Structured JSON-serializable report for Exercise 1."""

    headroom_calculations: dict[str, dict[str, float | int]]
    scenarios: list[dict[str, str | int | float | bool]]


class Exercise2SuiteReport(TypedDict):
    """Structured JSON-serializable report for Exercise 2."""

    fabric: dict[str, int | float]
    analytic_collision_probabilities: dict[str, float]
    comparisons: list[dict[str, str | int | float]]


@dataclass
class _DcqcnState:
    """Mutable per-run state for the discrete-time Switch/DCQCN/PFC simulator."""

    r_c: float
    r_t: float
    alpha: float
    last_cnp_sent_us: float
    queue_bytes: float = 0.0
    peak_queue_bytes: float = 0.0
    queue_sum: float = 0.0
    dropped_bytes: float = 0.0
    t_count: int = 0
    bc_count: int = 0
    bytes_since_bc: float = 0.0
    time_since_rate_us: float = 0.0
    time_since_alpha_us: float = 0.0
    pfc_asserted: bool = False
    paused_at_sender: bool = False
    pfc_events: deque[tuple[float, bool]] = field(default_factory=deque)
    pfc_pause_events: int = 0
    pfc_paused_us: float = 0.0
    pending_cnps: deque[float] = field(default_factory=deque)
    marked_accum: float = 0.0
    ecn_marked_packets: int = 0
    cnp_delivered_count: int = 0
    total_drained_bytes: float = 0.0
    steady_drained_bytes: float = 0.0
    victim_delivered_bytes: float = 0.0
    victim_demanded_bytes: float = 0.0


def _require_finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _require_finite_non_negative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def compute_pfc_headroom(spec: HeadroomSpec) -> HeadroomReport:
    """Compute minimum lossless PFC headroom bytes and IEEE 802.1Qbb pause quanta."""
    _require_finite_positive(spec.link_gbps, "link_gbps")
    _require_finite_non_negative(spec.cable_length_m, "cable_length_m")
    _require_finite_positive(spec.propagation_ns_per_m, "propagation_ns_per_m")
    _require_finite_non_negative(spec.rx_proc_ns, "rx_proc_ns")
    _require_finite_non_negative(spec.tx_react_ns, "tx_react_ns")
    if spec.mtu_bytes <= 0:
        raise ValueError(f"mtu_bytes must be > 0, got {spec.mtu_bytes!r}")
    if spec.pfc_frame_bytes < _MIN_ETHERNET_FRAME_BYTES:
        raise ValueError(
            f"pfc_frame_bytes must be >= {_MIN_ETHERNET_FRAME_BYTES}, "
            f"got {spec.pfc_frame_bytes!r}"
        )
    if not math.isfinite(spec.safety_factor) or spec.safety_factor < 1.0:
        raise ValueError(
            f"safety_factor must be finite and >= 1.0, got {spec.safety_factor!r}"
        )

    link_bytes_per_ns = spec.link_gbps / 8.0
    one_way_prop_ns = spec.cable_length_m * spec.propagation_ns_per_m
    round_trip_prop_ns = 2.0 * one_way_prop_ns
    pfc_serialization_ns = spec.pfc_frame_bytes / link_bytes_per_ns
    non_pfc_ns = round_trip_prop_ns + spec.rx_proc_ns + spec.tx_react_ns
    total_reaction_ns = non_pfc_ns + pfc_serialization_ns
    inflight_bytes = math.ceil(non_pfc_ns * link_bytes_per_ns) + spec.pfc_frame_bytes
    min_headroom_bytes = math.ceil(
        (inflight_bytes + spec.mtu_bytes) * spec.safety_factor
    )
    pause_quantum_ns = BITS_PER_PAUSE_QUANTUM / spec.link_gbps
    max_pause_us = (MAX_PAUSE_QUANTA * pause_quantum_ns) / 1000.0

    return HeadroomReport(
        link_bytes_per_ns=link_bytes_per_ns,
        one_way_prop_ns=one_way_prop_ns,
        round_trip_prop_ns=round_trip_prop_ns,
        pfc_serialization_ns=pfc_serialization_ns,
        total_reaction_ns=total_reaction_ns,
        inflight_bytes=inflight_bytes,
        min_headroom_bytes=min_headroom_bytes,
        pause_quantum_ns=pause_quantum_ns,
        max_pause_us=max_pause_us,
    )


def ecn_marking_probability(
    queue_bytes: float,
    k_min_bytes: float,
    k_max_bytes: float,
    p_max: float,
) -> float:
    """Return the Zhu et al. (2015) DCQCN piecewise-linear ECN marking probability."""
    _require_finite_non_negative(queue_bytes, "queue_bytes")
    _require_finite_non_negative(k_min_bytes, "k_min_bytes")
    _require_finite_positive(k_max_bytes, "k_max_bytes")
    if k_min_bytes >= k_max_bytes:
        raise ValueError(
            f"k_min_bytes ({k_min_bytes}) must be < k_max_bytes ({k_max_bytes})"
        )
    if not math.isfinite(p_max) or p_max <= 0.0 or p_max > 1.0:
        raise ValueError(f"p_max must be finite and in (0, 1], got {p_max!r}")

    if queue_bytes <= k_min_bytes:
        return 0.0
    if queue_bytes <= k_max_bytes:
        return p_max * (queue_bytes - k_min_bytes) / (k_max_bytes - k_min_bytes)
    return 1.0


def _validate_dcqcn_topology(config: DcqcnPfcConfig) -> None:
    _require_finite_positive(config.link_gbps, "link_gbps")
    if config.num_congested_flows < 1:
        raise ValueError("num_congested_flows must be >= 1")
    _require_finite_non_negative(config.victim_demand_gbps, "victim_demand_gbps")
    if config.duration_us < 10:
        raise ValueError("duration_us must be >= 10")
    _require_finite_positive(config.dt_us, "dt_us")
    if config.dt_us > config.duration_us / 2.0:
        raise ValueError(
            f"dt_us ({config.dt_us}) must be <= duration_us / 2.0 "
            f"({config.duration_us / 2.0})"
        )
    if config.rtt_us < 0 or config.pfc_lag_us < 0:
        raise ValueError("rtt_us and pfc_lag_us must be >= 0")
    if config.packet_bytes < _MIN_ETHERNET_FRAME_BYTES:
        raise ValueError(f"packet_bytes must be >= {_MIN_ETHERNET_FRAME_BYTES}")


def _validate_dcqcn_thresholds(config: DcqcnPfcConfig) -> None:
    if config.k_min_bytes < 0 or config.k_min_bytes >= config.k_max_bytes:
        raise ValueError("require 0 <= k_min_bytes < k_max_bytes")
    if not math.isfinite(config.p_max) or config.p_max <= 0.0 or config.p_max > 1.0:
        raise ValueError("p_max must be in (0, 1]")
    if config.xon_bytes < 0 or config.xon_bytes >= config.xoff_bytes:
        raise ValueError("require 0 <= xon_bytes < xoff_bytes")
    if config.headroom_bytes < 0:
        raise ValueError("headroom_bytes must be >= 0")


def _validate_dcqcn_rate_params(config: DcqcnPfcConfig) -> None:
    if (
        config.cnp_interval_us < 1
        or config.alpha_timer_us < 1
        or config.rate_timer_us < 1
    ):
        raise ValueError("cnp_interval_us, alpha_timer_us, and rate_timer_us must >= 1")
    if not math.isfinite(config.alpha_init) or not (0.0 < config.alpha_init <= 1.0):
        raise ValueError("alpha_init must be in (0, 1]")
    if not math.isfinite(config.alpha_g) or not (0.0 < config.alpha_g <= 1.0):
        raise ValueError("alpha_g must be in (0, 1]")
    if config.byte_counter_bytes < 1 or config.fast_recovery_steps < 1:
        raise ValueError("byte_counter_bytes and fast_recovery_steps must be >= 1")
    _require_finite_positive(config.r_ai_gbps, "r_ai_gbps")
    _require_finite_positive(config.r_hai_gbps, "r_hai_gbps")
    if config.r_hai_gbps < config.r_ai_gbps:
        raise ValueError("r_hai_gbps must be >= r_ai_gbps")
    _require_finite_positive(config.min_rate_gbps, "min_rate_gbps")
    if config.min_rate_gbps > config.link_gbps:
        raise ValueError("min_rate_gbps must be <= link_gbps")


def _validate_dcqcn_config(config: DcqcnPfcConfig) -> None:
    _validate_dcqcn_topology(config)
    _validate_dcqcn_thresholds(config)
    _validate_dcqcn_rate_params(config)


def _apply_dcqcn_rate_increase(
    r_c: float,
    r_t: float,
    t_count: int,
    bc_count: int,
    config: DcqcnPfcConfig,
) -> tuple[float, float]:
    """Execute one DCQCN Fast Recovery / Active Increase / Hyper Increase step."""
    f_steps = config.fast_recovery_steps
    max_stage = max(t_count, bc_count)
    min_stage = min(t_count, bc_count)
    if max_stage <= f_steps:
        r_c = min(config.link_gbps, 0.5 * (r_t + r_c))
    elif min_stage <= f_steps:
        r_t = min(config.link_gbps, r_t + config.r_ai_gbps)
        r_c = min(config.link_gbps, 0.5 * (r_t + r_c))
    else:
        hi_factor = min_stage - f_steps
        r_t = min(config.link_gbps, r_t + hi_factor * config.r_hai_gbps)
        r_c = min(config.link_gbps, 0.5 * (r_t + r_c))
    return r_c, r_t


def _deliver_scheduled_events(
    state: _DcqcnState,
    t_us: float,
    config: DcqcnPfcConfig,
) -> bool:
    """Deliver due PFC pause/resume transitions and CNPs at the start of a step."""
    while state.pfc_events and state.pfc_events[0][0] <= t_us + _TIME_EPS_US:
        _, state.paused_at_sender = state.pfc_events.popleft()

    received_cnp = False
    while state.pending_cnps and state.pending_cnps[0] <= t_us + _TIME_EPS_US:
        state.pending_cnps.popleft()
        received_cnp = True
        state.cnp_delivered_count += 1
        state.r_t = state.r_c
        state.r_c = max(config.min_rate_gbps, state.r_c * (1.0 - state.alpha / 2.0))
        state.alpha = (1.0 - config.alpha_g) * state.alpha + config.alpha_g
        state.t_count = 0
        state.bc_count = 0
        state.bytes_since_bc = 0.0
        state.time_since_rate_us = 0.0
        state.time_since_alpha_us = 0.0
    return received_cnp


def _step_queue_and_victim(
    state: _DcqcnState,
    step: int,
    steady_start: int,
    link_drain_per_step: float,
    total_buffer_bytes: float,
    config: DcqcnPfcConfig,
) -> tuple[float, float]:
    """Advance ingress traffic, victim flow accounting, overflow checks, and drain."""
    victim_step = config.victim_demand_gbps * BYTES_PER_US_PER_GBPS * config.dt_us
    state.victim_demanded_bytes += victim_step

    if state.paused_at_sender:
        incoming_bytes = 0.0
        state.pfc_paused_us += config.dt_us
    else:
        per_flow_bytes = state.r_c * BYTES_PER_US_PER_GBPS * config.dt_us
        incoming_bytes = config.num_congested_flows * per_flow_bytes
        state.bytes_since_bc += per_flow_bytes
        state.victim_delivered_bytes += victim_step

    state.queue_bytes += incoming_bytes
    if state.queue_bytes > total_buffer_bytes:
        state.dropped_bytes += state.queue_bytes - total_buffer_bytes
        state.queue_bytes = total_buffer_bytes

    q_observed = state.queue_bytes
    if q_observed > state.peak_queue_bytes:
        state.peak_queue_bytes = q_observed

    drained = min(state.queue_bytes, link_drain_per_step)
    state.queue_bytes -= drained
    state.total_drained_bytes += drained
    if step >= steady_start:
        state.steady_drained_bytes += drained
    state.queue_sum += state.queue_bytes
    return q_observed, drained


def _step_ecn_marking(
    state: _DcqcnState,
    t_end_us: float,
    q_observed: float,
    drained: float,
    config: DcqcnPfcConfig,
) -> None:
    """Apply switch RED/ECN marking and schedule receiver CNP with RTT lag."""
    if not config.ecn_enabled or drained <= 0.0:
        return
    p_ecn = ecn_marking_probability(
        q_observed,
        float(config.k_min_bytes),
        float(config.k_max_bytes),
        config.p_max,
    )
    if p_ecn <= 0.0:
        return
    state.marked_accum += (drained / float(config.packet_bytes)) * p_ecn
    newly_marked = int(state.marked_accum)
    if newly_marked <= 0:
        return
    state.marked_accum -= newly_marked
    state.ecn_marked_packets += newly_marked
    if (t_end_us - state.last_cnp_sent_us) >= config.cnp_interval_us - _TIME_EPS_US:
        state.last_cnp_sent_us = t_end_us
        state.pending_cnps.append(t_end_us + float(config.rtt_us))


def _step_pfc_thresholds(
    state: _DcqcnState,
    t_end_us: float,
    config: DcqcnPfcConfig,
) -> None:
    """Assert or deassert PFC XOFF/XON with hysteresis and propagation lag."""
    if not config.pfc_enabled:
        return
    if not state.pfc_asserted and state.queue_bytes >= float(config.xoff_bytes):
        state.pfc_asserted = True
        state.pfc_pause_events += 1
        state.pfc_events.append((t_end_us + float(config.pfc_lag_us), True))
    elif state.pfc_asserted and state.queue_bytes <= float(config.xon_bytes):
        state.pfc_asserted = False
        state.pfc_events.append((t_end_us + float(config.pfc_lag_us), False))


def _step_dcqcn_timers(state: _DcqcnState, config: DcqcnPfcConfig) -> None:
    """Advance DCQCN alpha decay, rate timer, and byte-counter recovery stages."""
    state.time_since_alpha_us += config.dt_us
    while state.time_since_alpha_us >= config.alpha_timer_us - _TIME_EPS_US:
        state.time_since_alpha_us -= config.alpha_timer_us
        state.alpha = (1.0 - config.alpha_g) * state.alpha

    state.time_since_rate_us += config.dt_us
    while state.time_since_rate_us >= config.rate_timer_us - _TIME_EPS_US:
        state.time_since_rate_us -= config.rate_timer_us
        state.t_count += 1
        state.r_c, state.r_t = _apply_dcqcn_rate_increase(
            state.r_c, state.r_t, state.t_count, state.bc_count, config
        )

    while state.bytes_since_bc >= config.byte_counter_bytes:
        state.bytes_since_bc -= config.byte_counter_bytes
        state.bc_count += 1
        state.r_c, state.r_t = _apply_dcqcn_rate_increase(
            state.r_c, state.r_t, state.t_count, state.bc_count, config
        )


def simulate_dcqcn_pfc(config: DcqcnPfcConfig) -> DcqcnPfcResult:
    """Simulate a shared lossless switch priority queue with ECN/DCQCN and PFC."""
    _validate_dcqcn_config(config)

    total_steps = round(config.duration_us / config.dt_us)
    steady_start = total_steps // 2
    total_buffer_bytes = float(config.xoff_bytes + config.headroom_bytes)
    link_drain_per_step = config.link_gbps * BYTES_PER_US_PER_GBPS * config.dt_us
    state = _DcqcnState(
        r_c=config.link_gbps,
        r_t=config.link_gbps,
        alpha=config.alpha_init,
        last_cnp_sent_us=-float(config.cnp_interval_us),
    )

    for step in range(total_steps):
        t_us = step * config.dt_us
        t_end_us = (step + 1) * config.dt_us
        received_cnp = _deliver_scheduled_events(state, t_us, config)
        q_observed, drained = _step_queue_and_victim(
            state, step, steady_start, link_drain_per_step, total_buffer_bytes, config
        )
        _step_ecn_marking(state, t_end_us, q_observed, drained, config)
        _step_pfc_thresholds(state, t_end_us, config)
        if not received_cnp:
            _step_dcqcn_timers(state, config)

    total_capacity_bytes = total_steps * link_drain_per_step
    steady_capacity_bytes = (total_steps - steady_start) * link_drain_per_step
    victim_ratio = (
        state.victim_delivered_bytes / state.victim_demanded_bytes
        if state.victim_demanded_bytes > 0.0
        else 1.0
    )

    return DcqcnPfcResult(
        name=config.name,
        total_steps=total_steps,
        ecn_marked_packets=state.ecn_marked_packets,
        cnp_delivered_count=state.cnp_delivered_count,
        pfc_pause_events=state.pfc_pause_events,
        pfc_paused_us=round(state.pfc_paused_us, 3),
        pfc_paused_ratio=round(state.pfc_paused_us / (total_steps * config.dt_us), 6),
        dropped_bytes=math.ceil(state.dropped_bytes),
        peak_queue_bytes=round(state.peak_queue_bytes),
        mean_queue_bytes=round(state.queue_sum / total_steps, 2),
        final_queue_bytes=round(state.queue_bytes),
        bottleneck_utilization=round(
            state.total_drained_bytes / total_capacity_bytes, 6
        ),
        steady_state_utilization=round(
            state.steady_drained_bytes / steady_capacity_bytes, 6
        ),
        victim_throughput_ratio=round(victim_ratio, 6),
        final_flow_rate_gbps=round(state.r_c, 4),
        final_alpha=round(state.alpha, 6),
        lossless_preserved=(state.dropped_bytes == 0.0),
    )


def ecmp_collision_probability(num_flows: int, num_spines: int) -> float:
    """Return birthday-paradox probability that >= 2 flows hash to the same spine."""
    if num_flows < 0:
        raise ValueError(f"num_flows must be >= 0, got {num_flows!r}")
    if num_spines < 1:
        raise ValueError(f"num_spines must be >= 1, got {num_spines!r}")
    if num_flows <= 1:
        return 0.0
    if num_flows > num_spines:
        return 1.0
    p_unique = 1.0
    for idx in range(num_flows):
        p_unique *= (num_spines - idx) / num_spines
    return 1.0 - p_unique


def _simulate_spraying_ooo_ratio(
    num_spines: int,
    pkt_tx_ns: float,
    sample_packets: int,
    spine_delay_spread_ns: float,
    rng: random.Random,
) -> float:
    """Return fraction of packets arriving out of order under per-packet spraying."""
    if spine_delay_spread_ns <= 0.0 or num_spines <= 1 or sample_packets <= 1:
        return 0.0
    spine_delays = [rng.uniform(0.0, spine_delay_spread_ns) for _ in range(num_spines)]
    arrivals = [
        (seq * pkt_tx_ns + spine_delays[seq % num_spines], seq)
        for seq in range(sample_packets)
    ]
    arrivals.sort()
    max_seq = -1
    ooo_count = 0
    for _, seq in arrivals:
        if seq < max_seq:
            ooo_count += 1
        else:
            max_seq = seq
    return ooo_count / sample_packets


def _validate_fabric_args(
    fabric: FabricSpec,
    workload: WorkloadPattern,
    routing_mode: RoutingMode,
    qps_per_flow: int,
    num_trials: int,
    spine_delay_spread_ns: float,
) -> None:
    if workload not in _VALID_WORKLOADS:
        raise ValueError(f"Unsupported workload pattern: {workload!r}")
    if routing_mode not in _VALID_ROUTING_MODES:
        raise ValueError(f"Unsupported routing_mode: {routing_mode!r}")
    if fabric.num_spines < 1:
        raise ValueError("num_spines must be >= 1")
    _require_finite_positive(fabric.link_gbps, "link_gbps")
    if fabric.num_flows < 1:
        raise ValueError("num_flows must be >= 1")
    if fabric.mtu_bytes < _MIN_ETHERNET_FRAME_BYTES:
        raise ValueError(f"mtu_bytes must be >= {_MIN_ETHERNET_FRAME_BYTES}")
    if fabric.flow_bytes < fabric.mtu_bytes:
        raise ValueError("flow_bytes must be >= mtu_bytes")
    if fabric.num_rails < 1:
        raise ValueError("num_rails must be >= 1")
    if qps_per_flow < 1:
        raise ValueError("qps_per_flow must be >= 1")
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1")
    _require_finite_non_negative(spine_delay_spread_ns, "spine_delay_spread_ns")


def _resolve_active_spine_flows(fabric: FabricSpec, workload: WorkloadPattern) -> int:
    if workload == "allreduce_non_rail":
        return fabric.num_flows
    if workload == "allreduce_rail_aligned":
        return 0
    local_flows = fabric.num_flows // fabric.num_rails
    return max(0, fabric.num_flows - local_flows)


def _run_ecmp_trials(
    total_qps: int,
    num_spines: int,
    num_trials: int,
    rng: random.Random,
) -> tuple[list[float], list[float], list[float], list[float]]:
    avg_load = total_qps / num_spines
    utilizations: list[float] = []
    skews: list[float] = []
    idle_ratios: list[float] = []
    ooo_ratios: list[float] = []
    for _ in range(num_trials):
        loads = [0] * num_spines
        for _ in range(total_qps):
            loads[rng.randrange(num_spines)] += 1
        max_load = max(loads)
        utilizations.append(avg_load / max_load)
        skews.append(max_load / avg_load)
        idle_ratios.append(sum(1 for count in loads if count == 0) / num_spines)
        ooo_ratios.append(0.0)
    return utilizations, skews, idle_ratios, ooo_ratios


def _run_packet_spraying_trials(
    fabric: FabricSpec,
    active_spine_flows: int,
    num_trials: int,
    spine_delay_spread_ns: float,
    rng: random.Random,
) -> tuple[list[float], list[float], list[float], list[float]]:
    packets_per_flow = math.ceil(fabric.flow_bytes / fabric.mtu_bytes)
    total_packets = active_spine_flows * packets_per_flow
    avg_pkts = total_packets / fabric.num_spines
    max_pkts = math.ceil(total_packets / fabric.num_spines)
    util_val = avg_pkts / max_pkts
    skew_val = max_pkts / avg_pkts
    idle_val = (
        max(0, fabric.num_spines - total_packets) / fabric.num_spines
        if total_packets < fabric.num_spines
        else 0.0
    )
    pkt_tx_ns = (fabric.mtu_bytes * 8.0) / fabric.link_gbps
    sample_packets = min(packets_per_flow, _MAX_OOO_SAMPLE_PACKETS)
    utilizations = [util_val] * num_trials
    skews = [skew_val] * num_trials
    idle_ratios = [idle_val] * num_trials
    ooo_ratios = [
        _simulate_spraying_ooo_ratio(
            fabric.num_spines, pkt_tx_ns, sample_packets, spine_delay_spread_ns, rng
        )
        for _ in range(num_trials)
    ]
    return utilizations, skews, idle_ratios, ooo_ratios


def analyze_collective_load_balancing(
    fabric: FabricSpec,
    workload: WorkloadPattern,
    routing_mode: RoutingMode,
    qps_per_flow: int = 1,
    num_trials: int = 400,
    seed: int = 20261202,
    spine_delay_spread_ns: float = 800.0,
) -> LoadBalanceReport:
    """Evaluate collective throughput under ECMP, Multi-QP, Rail, or Spraying."""
    _validate_fabric_args(
        fabric, workload, routing_mode, qps_per_flow, num_trials, spine_delay_spread_ns
    )
    active_spine_flows = _resolve_active_spine_flows(fabric, workload)
    label = f"{workload}:{routing_mode}:qps={qps_per_flow}"

    if active_spine_flows == 0:
        return LoadBalanceReport(
            label=label,
            workload=workload,
            routing_mode=routing_mode,
            qps_per_flow=qps_per_flow,
            active_spine_flows=0,
            total_qps_across_flows=fabric.num_flows * qps_per_flow,
            analytic_collision_prob=0.0,
            mean_utilization=1.0,
            p10_utilization=1.0,
            min_utilization=1.0,
            mean_max_to_avg_skew=1.0,
            mean_idle_spine_ratio=0.0,
            expected_ooo_packet_ratio=0.0,
        )

    total_qps = active_spine_flows * qps_per_flow
    rng = random.Random(seed)
    if routing_mode == "ecmp_multi_qp":
        collision_prob = ecmp_collision_probability(total_qps, fabric.num_spines)
        utilizations, skews, idle_ratios, ooo_ratios = _run_ecmp_trials(
            total_qps, fabric.num_spines, num_trials, rng
        )
    else:
        collision_prob = 0.0
        utilizations, skews, idle_ratios, ooo_ratios = _run_packet_spraying_trials(
            fabric, active_spine_flows, num_trials, spine_delay_spread_ns, rng
        )

    sorted_utils = sorted(utilizations)
    p10_idx = max(
        0, min(len(sorted_utils) - 1, math.floor(0.10 * (len(sorted_utils) - 1)))
    )

    return LoadBalanceReport(
        label=label,
        workload=workload,
        routing_mode=routing_mode,
        qps_per_flow=qps_per_flow,
        active_spine_flows=active_spine_flows,
        total_qps_across_flows=total_qps,
        analytic_collision_prob=round(collision_prob, 6),
        mean_utilization=round(sum(utilizations) / len(utilizations), 6),
        p10_utilization=round(sorted_utils[p10_idx], 6),
        min_utilization=round(sorted_utils[0], 6),
        mean_max_to_avg_skew=round(sum(skews) / len(skews), 6),
        mean_idle_spine_ratio=round(sum(idle_ratios) / len(idle_ratios), 6),
        expected_ooo_packet_ratio=round(sum(ooo_ratios) / len(ooo_ratios), 6),
    )


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run canonical PFC headroom calculations and 4 ECN/DCQCN/PFC threshold regimes."""
    headroom_100g_50m = compute_pfc_headroom(
        HeadroomSpec(link_gbps=100.0, cable_length_m=50.0, mtu_bytes=4200)
    )
    headroom_400g_100m = compute_pfc_headroom(
        HeadroomSpec(link_gbps=400.0, cable_length_m=100.0, mtu_bytes=4200)
    )
    headroom_400g_100m_jumbo = compute_pfc_headroom(
        HeadroomSpec(
            link_gbps=400.0, cable_length_m=100.0, mtu_bytes=9216, safety_factor=1.2
        )
    )

    scenarios = [
        DcqcnPfcConfig(
            name="well_tuned_ecn_below_xoff",
            k_min_bytes=100_000,
            k_max_bytes=600_000,
            p_max=0.5,
            xoff_bytes=1_500_000,
            xon_bytes=1_000_000,
            headroom_bytes=200_000,
        ),
        DcqcnPfcConfig(
            name="misconfigured_ecn_above_xoff",
            k_min_bytes=1_650_000,
            k_max_bytes=1_850_000,
            p_max=0.5,
            xoff_bytes=1_500_000,
            xon_bytes=1_000_000,
            headroom_bytes=200_000,
        ),
        DcqcnPfcConfig(
            name="undersized_headroom_overflow",
            k_min_bytes=1_650_000,
            k_max_bytes=1_850_000,
            p_max=0.5,
            xoff_bytes=1_500_000,
            xon_bytes=1_000_000,
            headroom_bytes=20_000,
        ),
        DcqcnPfcConfig(
            name="over_aggressive_ecn_low_util",
            k_min_bytes=10_000,
            k_max_bytes=20_000,
            p_max=1.0,
            xoff_bytes=1_500_000,
            xon_bytes=1_000_000,
            headroom_bytes=200_000,
            cnp_interval_us=10,
        ),
    ]
    return {
        "headroom_calculations": {
            "100g_50m_roce4k": asdict(headroom_100g_50m),
            "400g_100m_roce4k": asdict(headroom_400g_100m),
            "400g_100m_jumbo9k_1p2x": asdict(headroom_400g_100m_jumbo),
        },
        "scenarios": [asdict(simulate_dcqcn_pfc(cfg)) for cfg in scenarios],
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run ECMP vs Multi-QP vs Rail-Optimized vs Packet Spraying benchmark suite."""
    fabric = FabricSpec(
        num_spines=8,
        link_gbps=400.0,
        num_flows=8,
        flow_bytes=16 * 1024 * 1024,
        num_rails=8,
        mtu_bytes=4096,
    )
    collision_table = {
        f"flows={flows}_spines=8": round(ecmp_collision_probability(flows, 8), 6)
        for flows in (2, 4, 6, 8)
    }
    comparisons = [
        analyze_collective_load_balancing(
            fabric, "allreduce_non_rail", "ecmp_multi_qp", 1
        ),
        analyze_collective_load_balancing(
            fabric, "allreduce_non_rail", "ecmp_multi_qp", 2
        ),
        analyze_collective_load_balancing(
            fabric, "allreduce_non_rail", "ecmp_multi_qp", 4
        ),
        analyze_collective_load_balancing(
            fabric, "allreduce_non_rail", "ecmp_multi_qp", 8
        ),
        analyze_collective_load_balancing(
            fabric, "allreduce_non_rail", "ecmp_multi_qp", 16
        ),
        analyze_collective_load_balancing(
            fabric, "allreduce_rail_aligned", "ecmp_multi_qp", 1
        ),
        analyze_collective_load_balancing(
            fabric, "alltoall_cross_rail", "ecmp_multi_qp", 1
        ),
        analyze_collective_load_balancing(
            fabric, "alltoall_cross_rail", "ecmp_multi_qp", 8
        ),
        analyze_collective_load_balancing(
            fabric, "alltoall_cross_rail", "packet_spraying", 1
        ),
    ]
    return {
        "fabric": asdict(fabric),
        "analytic_collision_probabilities": collision_table,
        "comparisons": [asdict(item) for item in comparisons],
    }
