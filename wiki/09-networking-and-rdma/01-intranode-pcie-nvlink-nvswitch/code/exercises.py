"""Starter stubs for Section 09.01 exercises (Intra-Node Topology & Placement).

Implement the functions below without looking at ``answers.py`` first, then verify
against ``test_answers.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum


class NodeType(Enum):
    """Hardware node category in an intra-node topology graph."""

    GPU = "GPU"
    PCI = "PCI"
    NVS = "NVS"
    CPU = "CPU"
    NIC = "NIC"


class LinkType(Enum):
    """Physical interconnect edge category."""

    LOC = "LOC"
    NVL = "NVL"
    PCI = "PCI"
    SYS = "SYS"


class PathType(IntEnum):
    """Ordered NCCL path distance classes (smaller value means closer/better)."""

    LOC = 0
    NVL = 1
    NVB = 2
    C2C = 3
    PIX = 4
    PXB = 5
    P2C = 6
    PXN = 7
    PHB = 8
    SYS = 9
    NET = 10
    DIS = 11


class TransportType(StrEnum):
    """Selected intra-node transport mechanism."""

    LOC = "LOC"
    P2P = "P2P"
    SHM = "SHM"
    NET = "NET"


@dataclass(frozen=True)
class TopoNode:
    """One device or interconnect switch/socket vertex."""

    node_id: str
    node_type: NodeType
    numa_id: int | None = None
    device_index: int | None = None

    def __post_init__(self) -> None:
        if not self.node_id or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        if self.numa_id is not None and self.numa_id < 0:
            raise ValueError(f"numa_id must be non-negative, got {self.numa_id}")
        if self.device_index is not None and self.device_index < 0:
            raise ValueError(
                f"device_index must be non-negative, got {self.device_index}"
            )


@dataclass(frozen=True)
class TopoLink:
    """One directed physical link with effective unidirectional bandwidth (GB/s)."""

    src: str
    dst: str
    link_type: LinkType
    bw_gbps: float
    nvlink_count: int = 0

    def __post_init__(self) -> None:
        if self.src == self.dst:
            raise ValueError(f"Self-loop links are not allowed: {self.src}")
        if not math.isfinite(self.bw_gbps) or self.bw_gbps <= 0.0:
            raise ValueError(f"bw_gbps must be finite and > 0, got {self.bw_gbps}")
        if self.nvlink_count < 0:
            raise ValueError(f"nvlink_count must be >= 0, got {self.nvlink_count}")
        if self.link_type == LinkType.NVL and self.nvlink_count == 0:
            raise ValueError("NVL links must specify a positive nvlink_count")
        if self.link_type != LinkType.NVL and self.nvlink_count > 0:
            raise ValueError(
                f"Non-NVL link ({self.link_type.value}) must have nvlink_count == 0, "
                f"got {self.nvlink_count}"
            )


@dataclass(frozen=True)
class PathResult:
    """Optimal NCCL-style path summary between two nodes."""

    src: str
    dst: str
    path_type: PathType
    bottleneck_bw_gbps: float
    hops: int
    nodes: tuple[str, ...]
    nvlink_count: int = 0


@dataclass(frozen=True)
class P2PDecision:
    """Intra-node transport selection result (LOC / P2P / SHM / NET)."""

    src: str
    dst: str
    raw_path_type: PathType
    effective_path_type: PathType
    transport: TransportType
    effective_bw_gbps: float
    reason: str


@dataclass(frozen=True)
class GDRDecision:
    """GPUDirect RDMA eligibility and optional PXN relay decision for a GPU-NIC pair."""

    gpu_id: str
    nic_id: str
    direct_path_type: PathType
    effective_path_type: PathType
    gdr_enabled: bool
    via_pxn_gpu: str | None
    effective_bw_gbps: float
    reason: str


@dataclass(frozen=True)
class EdgeTrafficStat:
    """Aggregated directional traffic on one physical link."""

    src: str
    dst: str
    link_type: LinkType
    link_bw_gbps: float
    concurrent_flows: int
    raw_bytes: float
    effective_bytes: float
    drain_time_ms: float


@dataclass(frozen=True)
class RingPlacementReport:
    """Bottleneck analysis for one or more concurrent TP Ring AllReduce groups."""

    tp_groups: tuple[tuple[str, ...], ...]
    message_bytes: int
    per_hop_bytes: float
    hop_transports: dict[str, int]
    hop_path_types: dict[str, int]
    bottleneck_edge: tuple[str, str]
    bottleneck_flows: int
    bottleneck_link_bw_gbps: float
    effective_busbw_gbps: float
    effective_algbw_gbps: float
    allreduce_time_ms: float
    cross_upi_bytes: float
    edge_stats: tuple[EdgeTrafficStat, ...]


@dataclass(frozen=True)
class NicAffinityReport:
    """Node-level GPU-to-NIC egress report under rail-aligned vs misaligned binding."""

    gdr_enabled_count: int
    pxn_relayed_count: int
    total_pairs: int
    bottleneck_edge: tuple[str, str]
    bottleneck_flows: int
    per_gpu_min_bw_gbps: float
    aggregate_egress_bw_gbps: float
    cross_upi_bytes: float
    decisions: tuple[GDRDecision, ...]
    edge_stats: tuple[EdgeTrafficStat, ...]


def compute_best_paths(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    src_id: str,
    *,
    allow_nvb: bool = True,
    exclude_link_types: frozenset[LinkType] = frozenset(),
) -> dict[str, PathResult]:
    """Compute NCCL-style optimal paths from ``src_id`` to every node.

    Lexicographic optimality criterion (matching NCCL ``src/graph/paths.cc``):
    1. Smaller ``PathType`` value (``LOC < NVL < NVB < PIX < PXB < PHB < SYS < DIS``)
    2. Larger bottleneck unidirectional bandwidth ``bw_gbps``
    3. Fewer hops
    """
    raise NotImplementedError("Implement Exercise 1: NCCL-style path graph relaxation.")


def evaluate_p2p_decision(
    path: PathResult,
    *,
    p2p_level: PathType = PathType.PXB,
    p2p_disable: bool = False,
    nvml_p2p_ok: bool = True,
    acs_enabled: bool = False,
    shm_disable: bool = False,
    intel_cpu_rc: bool = True,
    shm_efficiency: float = 0.75,
    cpu_host_bridge_bw_gbps: float | None = None,
) -> P2PDecision:
    """Classify whether a GPU pair uses P2P, falls back to SHM, or falls back to NET."""
    raise NotImplementedError("Implement Exercise 1: NCCL P2P vs SHM transport policy.")


def evaluate_gdr_decision(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    gpu_id: str,
    nic_id: str,
    *,
    gdr_level: PathType = PathType.PXB,
    pxn_enabled: bool = True,
    host_stage_efficiency: float = 0.75,
) -> GDRDecision:
    """Evaluate GPUDirect RDMA & NCCL PXN relay eligibility for a GPU-NIC pair."""
    raise NotImplementedError("Implement Exercise 1: NCCL GDR & PXN policy.")


def render_nvidia_smi_topo_matrix(
    paths_by_src: Mapping[str, Mapping[str, PathResult]],
    device_ids: Sequence[str],
) -> str:
    """Render an ``nvidia-smi topo -m``-style ASCII interconnect matrix."""
    raise NotImplementedError("Implement Exercise 1: topology matrix formatter.")


def analyze_ring_allreduce_placement(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    tp_groups: Sequence[Sequence[str]],
    *,
    message_bytes: int,
    p2p_level: PathType = PathType.PXB,
    p2p_disable: bool = False,
    acs_enabled: bool = False,
    intel_cpu_rc: bool = True,
    shm_efficiency: float = 0.75,
    bidirectional_ring: bool = False,
) -> RingPlacementReport:
    """Analyze physical link contention, UPI traffic, and busbw for TP rings."""
    raise NotImplementedError(
        "Implement Exercise 2: TP ring placement bottleneck analyzer."
    )


def analyze_gpu_nic_affinity(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    gpu_to_nic: Mapping[str, str],
    *,
    egress_bytes_per_gpu: int,
    gdr_level: PathType = PathType.PXB,
    pxn_enabled: bool = True,
    host_stage_efficiency: float = 0.75,
) -> NicAffinityReport:
    """Evaluate concurrent GPU-to-NIC egress bandwidth and UPI contention."""
    raise NotImplementedError("Implement Exercise 2: GPU-NIC rail affinity analyzer.")
