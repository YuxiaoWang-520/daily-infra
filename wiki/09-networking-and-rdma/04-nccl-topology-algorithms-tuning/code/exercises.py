"""Starter stubs for Section 09.04 NCCL Topology, Algorithms & Tuning exercises.

Readers can implement these functions directly and verify against test_answers.py,
or compare with the full reference implementation in answers.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CollectiveOp = Literal[
    "AllReduce",
    "AllGather",
    "ReduceScatter",
    "Broadcast",
    "AllToAll",
]
Algorithm = Literal["Ring", "Tree", "NVLS_Tree"]
Protocol = Literal["LL", "LL128", "Simple"]
PathType = Literal[
    "LOC",
    "NVL",
    "NVB",
    "C2C",
    "PIX",
    "PXB",
    "P2C",
    "PXN",
    "PHB",
    "SYS",
    "NET",
    "DIS",
]
RootCause = Literal[
    "SOCKET_FALLBACK",
    "GDR_DISABLED",
    "PXB_SYS_MISMATCH",
    "UNDER_CHANNELLED",
    "PROTO_OVERRIDE_MISMATCH",
    "INTRA_NODE_NVLINK_DEGRADATION",
    "EXTERNAL_FABRIC_CONGESTION",
    "HEALTHY_NEAR_LINE_RATE",
]
CeilingSource = Literal[
    "INTRA_NVLINK",
    "INTER_NIC_NODE_AGGREGATE",
    "INTER_NIC_PER_GPU",
]


@dataclass(frozen=True)
class NcclBandwidthMetrics:
    """Exact nccl-tests algbw / busbw conversion result (decimal GB/s = 10^9 B/s)."""

    collective: CollectiveOp
    n_ranks: int
    size_bytes: int
    time_us: float
    correction_factor: float
    algbw_gbps: float
    busbw_gbps: float


@dataclass(frozen=True)
class ClusterCostSpec:
    """Cluster interconnect and NCCL v2.32.7-1 cost-model parameters.

    Defaults model an H100 SXM node (8 GPUs, 450 GB/s NVLink 4.0 unidirectional
    per GPU, 8x400 Gbps = 400 GB/s node-aggregate NDR IB/RoCE NICs = 50 GB/s per GPU).
    """

    n_ranks: int
    gpus_per_node: int = 8
    intra_nvlink_busbw_gbps: float = 450.0
    inter_node_agg_nic_busbw_gbps: float = 400.0
    per_gpu_nic_busbw_gbps: float = 50.0
    nvls_supported: bool = True
    ll128_supported: bool = True
    ll_max_bw_intra_gbps: float = 141.0
    ll_max_bw_inter_gbps: float = 35.0
    net_overhead_us: float = 1.0
    tree_bw_efficiency: float = 0.92
    nvls_efficiency: float = 0.85
    ring_simple_plateau_factor: float = 1.4


@dataclass(frozen=True)
class CandidateCost:
    """Simulated latency, effective bandwidth, and total time for (algo, proto)."""

    algorithm: Algorithm
    protocol: Protocol
    latency_us: float
    effective_busbw_gbps: float
    effective_algbw_gbps: float
    time_us: float


@dataclass(frozen=True)
class CrossoverRegime:
    """Exact message-size interval [start_bytes, end_bytes) where one pair wins."""

    algorithm: Algorithm
    protocol: Protocol
    start_bytes: float
    end_bytes: float | None


@dataclass(frozen=True)
class HardwareCeilingSpec:
    """Expected hardware ceilings and healthy topology baselines for log triage."""

    n_nodes: int
    gpus_per_node: int = 8
    intra_nvlink_busbw_gbps: float = 450.0
    node_aggregate_nic_busbw_gbps: float = 400.0
    per_gpu_nic_busbw_gbps: float = 50.0
    expected_min_channels: int = 8
    expected_inter_path: PathType = "PIX"
    healthy_utilization_threshold: float = 0.80


@dataclass(frozen=True)
class ParsedNcclLog:
    """Structured diagnostic signals parsed from NCCL_DEBUG=INFO output."""

    network_plugin: str
    gdr_channel_count: int
    non_gdr_channel_count: int
    socket_channel_count: int
    graph_n_channels: int | None
    graph_type_intra: PathType | None
    graph_type_inter: PathType | None
    graph_bw_intra: float | None
    graph_bw_inter: float | None
    forced_algo: str | None
    forced_proto: str | None
    selected_algo: str | None
    selected_proto: str | None
    env_overrides: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class RemediationAction:
    """Prioritized remediation step with concrete command or env fix."""

    priority: int
    action: str
    command_or_env: str
    rationale: str


@dataclass(frozen=True)
class TriageDiagnosis:
    """Deterministic bottleneck classification and ranked remediation plan."""

    collective: CollectiveOp
    root_cause: RootCause
    secondary_findings: tuple[RootCause, ...]
    relevant_ceiling_gbps: float
    ceiling_source: CeilingSource
    measured_busbw_gbps: float
    utilization: float
    parsed_log: ParsedNcclLog
    remediations: tuple[RemediationAction, ...]


def busbw_correction_factor(collective: CollectiveOp, n_ranks: int) -> float:
    """Return the nccl-tests busbw/algbw correction factor for collective."""
    raise NotImplementedError("Exercise 1: implement busbw_correction_factor")


def compute_nccl_bandwidth_metrics(
    collective: CollectiveOp,
    size_bytes: int,
    time_us: float,
    n_ranks: int,
) -> NcclBandwidthMetrics:
    """Compute algbw and busbw (decimal GB/s) from message bytes and latency."""
    raise NotImplementedError("Exercise 1: implement compute_nccl_bandwidth_metrics")


def estimate_candidate_cost(
    collective: CollectiveOp,
    algorithm: Algorithm,
    protocol: Protocol,
    size_bytes: int,
    cluster: ClusterCostSpec,
) -> CandidateCost | None:
    """Estimate latency, effective bandwidth, and total time (us) for a pair."""
    raise NotImplementedError("Exercise 1: implement estimate_candidate_cost")


def select_best_algo_proto(
    collective: CollectiveOp,
    size_bytes: int,
    cluster: ClusterCostSpec,
) -> tuple[CandidateCost, tuple[CandidateCost, ...]]:
    """Evaluate legal (algo, proto) pairs and return (winner, sorted_candidates)."""
    raise NotImplementedError("Exercise 1: implement select_best_algo_proto")


def find_allreduce_crossovers(cluster: ClusterCostSpec) -> tuple[CrossoverRegime, ...]:
    """Compute exact analytical message-size crossover regimes for AllReduce."""
    raise NotImplementedError("Exercise 1: implement find_allreduce_crossovers")


def parse_nccl_debug_log(log_text: str) -> ParsedNcclLog:
    """Parse NCCL_DEBUG=INFO init/graph/net/tuning lines into structured fields."""
    raise NotImplementedError("Exercise 2: implement parse_nccl_debug_log")


def classify_nccl_bottleneck(
    log_text: str,
    *,
    measured_busbw_gbps: float,
    message_bytes: int,
    hardware: HardwareCeilingSpec,
    collective: CollectiveOp = "AllReduce",
) -> TriageDiagnosis:
    """Classify cross-node or intra-node NCCL bottleneck and rank fixes."""
    raise NotImplementedError("Exercise 2: implement classify_nccl_bottleneck")
