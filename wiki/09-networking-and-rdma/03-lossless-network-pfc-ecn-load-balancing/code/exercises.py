"""Starter interfaces for Section 09.03 coding exercises (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

WorkloadPattern = Literal[
    "allreduce_non_rail", "allreduce_rail_aligned", "alltoall_cross_rail"
]
RoutingMode = Literal["ecmp_multi_qp", "packet_spraying"]


@dataclass(frozen=True)
class HeadroomSpec:
    """Physical link and ASIC latency parameters for IEEE 802.1Qbb PFC headroom."""

    link_gbps: float
    cable_length_m: float
    propagation_ns_per_m: float = 5.0
    rx_proc_ns: float = 200.0
    tx_react_ns: float = 200.0
    mtu_bytes: int = 4200
    pfc_frame_bytes: int = 64
    safety_factor: float = 1.0


@dataclass(frozen=True)
class HeadroomReport:
    """Exact lossless headroom and IEEE 802.1Qbb pause quantum breakdown."""

    link_bytes_per_ns: float
    one_way_prop_ns: float
    round_trip_prop_ns: float
    pfc_serialization_ns: float
    total_reaction_ns: float
    inflight_bytes: int
    min_headroom_bytes: int
    pause_quantum_ns: float
    max_pause_us: float


@dataclass(frozen=True)
class DcqcnPfcConfig:
    """Configuration for the discrete-time Switch Queue + ECN/DCQCN + PFC simulator."""

    name: str
    link_gbps: float = 100.0
    num_congested_flows: int = 4
    victim_demand_gbps: float = 50.0
    duration_us: int = 6000
    dt_us: float = 1.0
    rtt_us: int = 10
    pfc_lag_us: int = 2
    k_min_bytes: int = 100_000
    k_max_bytes: int = 600_000
    p_max: float = 0.5
    xoff_bytes: int = 1_500_000
    xon_bytes: int = 1_000_000
    headroom_bytes: int = 200_000
    ecn_enabled: bool = True
    pfc_enabled: bool = True
    cnp_interval_us: int = 50
    alpha_init: float = 1.0
    alpha_g: float = 1.0 / 256.0
    alpha_timer_us: int = 55
    rate_timer_us: int = 55
    byte_counter_bytes: int = 500_000
    fast_recovery_steps: int = 5
    r_ai_gbps: float = 0.5
    r_hai_gbps: float = 2.0
    min_rate_gbps: float = 1.0
    packet_bytes: int = 4096


@dataclass(frozen=True)
class DcqcnPfcResult:
    """Summary metrics from one Switch Queue + ECN/DCQCN + PFC simulation run."""

    name: str
    total_steps: int
    ecn_marked_packets: int
    cnp_delivered_count: int
    pfc_pause_events: int
    pfc_paused_us: float
    pfc_paused_ratio: float
    dropped_bytes: int
    peak_queue_bytes: int
    mean_queue_bytes: float
    final_queue_bytes: int
    bottleneck_utilization: float
    steady_state_utilization: float
    victim_throughput_ratio: float
    final_flow_rate_gbps: float
    final_alpha: float
    lossless_preserved: bool


@dataclass(frozen=True)
class FabricSpec:
    """Two-tier Clos fabric and collective workload specification."""

    num_spines: int
    link_gbps: float
    num_flows: int
    flow_bytes: int
    num_rails: int = 8
    mtu_bytes: int = 4096


@dataclass(frozen=True)
class LoadBalanceReport:
    """Aggregated multi-trial collective load-balancing metrics."""

    label: str
    workload: WorkloadPattern
    routing_mode: RoutingMode
    qps_per_flow: int
    active_spine_flows: int
    total_qps_across_flows: int
    analytic_collision_prob: float
    mean_utilization: float
    p10_utilization: float
    min_utilization: float
    mean_max_to_avg_skew: float
    mean_idle_spine_ratio: float
    expected_ooo_packet_ratio: float


def compute_pfc_headroom(spec: HeadroomSpec) -> HeadroomReport:
    """Compute minimum lossless PFC headroom bytes and IEEE 802.1Qbb pause quanta."""
    raise NotImplementedError(
        "Implement compute_pfc_headroom in exercises.py or see answers.py"
    )


def ecn_marking_probability(
    queue_bytes: float,
    k_min_bytes: float,
    k_max_bytes: float,
    p_max: float,
) -> float:
    """Return the Zhu et al. (2015) DCQCN piecewise-linear ECN marking probability."""
    raise NotImplementedError(
        "Implement ecn_marking_probability in exercises.py or see answers.py"
    )


def simulate_dcqcn_pfc(config: DcqcnPfcConfig) -> DcqcnPfcResult:
    """Simulate a shared lossless switch priority queue with ECN/DCQCN and PFC."""
    raise NotImplementedError(
        "Implement simulate_dcqcn_pfc in exercises.py or see answers.py"
    )


def ecmp_collision_probability(num_flows: int, num_spines: int) -> float:
    """Return birthday-paradox probability that >= 2 flows hash to the same spine."""
    raise NotImplementedError(
        "Implement ecmp_collision_probability in exercises.py or see answers.py"
    )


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
    raise NotImplementedError(
        "Implement analyze_collective_load_balancing in exercises.py or see answers.py"
    )
