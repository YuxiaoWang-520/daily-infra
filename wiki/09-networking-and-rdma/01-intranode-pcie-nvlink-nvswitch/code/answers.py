"""Reference implementations for Section 09.01 exercises.

Models intra-node GPU/PCIe/NVLink/NVSwitch/NIC topology paths, NCCL P2P vs SHM
and GPUDirect RDMA / PXN selection rules, ``nvidia-smi topo -m`` rendering, and
physical link contention for TP=4 Ring AllReduce and GPU-NIC egress placement.

All bandwidth constants follow NCCL ``src/graph/topo.h`` and ``src/graph/topo.cc``
effective unidirectional GB/s (decimal 10^9 B/s) at commit
``351f33fd087e0c4d0cfb99f1c61dc13da7996c28`` (``v2.32.7-1``), while SHM / host-staging
bounce-buffer efficiency factors are explicit pedagogical model parameters.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from types import MappingProxyType

# Effective unidirectional link bandwidths (GB/s = 10^9 B/s) aligned with NCCL v2.32.7-1
LOC_BW_GBPS: float = 5000.0
PCIE_GEN3_X16_EFF_GBPS: float = 12.0  # 16 * 60 / 80.0
PCIE_GEN4_X16_EFF_GBPS: float = 24.0  # 16 * 120 / 80.0
PCIE_GEN5_X16_EFF_GBPS: float = 48.0  # 16 * 240 / 80.0
PCIE_GEN6_X16_EFF_GBPS: float = 96.0  # 16 * 480 / 80.0

NVLINK_GEN3_A100_PER_LINK_GBPS: float = 20.0  # SM80_NVLINK_BW
NVLINK_GEN4_H100_PER_LINK_GBPS: float = 20.6  # SM90_NVLINK_BW
NVLINK_GEN5_B200_PER_LINK_GBPS: float = 40.1  # SM100_NVLINK_BW

A100_SXM4_NVLINK_COUNT: int = 12
H100_SXM5_NVLINK_COUNT: int = 18
B200_SXM_NVLINK_COUNT: int = 18

H100_SXM5_NVLINK_EFF_GBPS: float = (
    H100_SXM5_NVLINK_COUNT * NVLINK_GEN4_H100_PER_LINK_GBPS
)
INTEL_SKL_UPI_EFF_GBPS: float = 10.0  # SKL_QPI_BW
INTEL_SRP_UPI_EFF_GBPS: float = 22.0  # SRP_QPI_BW
INTEL_ERP_UPI_EFF_GBPS: float = 40.0  # ERP_QPI_BW
AMD_ZEN34_XGMI_EFF_GBPS: float = 24.0  # AMD_ZEN34_BW

# NCCL src/graph/topo.h:44 INTEL_P2P_OVERHEAD(bw) = bw * 6 / 5
INTEL_P2P_OVERHEAD_RATIO: float = 6.0 / 5.0
DEFAULT_SHM_EFFICIENCY: float = 0.75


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
    """Ordered NCCL path distance classes (src/include/graph.h:120-157)."""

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


class TopologyGraph:
    """Builder and read-only view for an intra-node hardware topology graph."""

    def __init__(self, name: str) -> None:
        if not name or not name.strip():
            raise ValueError("Topology name must be non-empty")
        self.name: str = name
        self._nodes: dict[str, TopoNode] = {}
        self._adj: dict[str, list[TopoLink]] = {}

    @property
    def nodes(self) -> Mapping[str, TopoNode]:
        """Immutable read-only mapping from node_id to TopoNode."""
        return MappingProxyType(self._nodes)

    @property
    def adjacency(self) -> Mapping[str, Sequence[TopoLink]]:
        """Immutable read-only adjacency view mapping node_id to outgoing TopoLinks."""
        return MappingProxyType({k: tuple(v) for k, v in self._adj.items()})

    def add_node(self, node: TopoNode) -> None:
        """Register a unique hardware node."""
        if node.node_id in self._nodes:
            raise ValueError(f"Duplicate node_id: {node.node_id}")
        self._nodes[node.node_id] = node
        self._adj[node.node_id] = []

    def add_bidirectional_link(
        self,
        node_a: str,
        node_b: str,
        link_type: LinkType,
        bw_gbps: float,
        *,
        nvlink_count: int = 0,
    ) -> None:
        """Connect two existing nodes with symmetric directional physical links."""
        if node_a not in self._nodes or node_b not in self._nodes:
            raise ValueError(f"Unknown endpoint in link ({node_a}, {node_b})")
        self._adj[node_a].append(
            TopoLink(
                src=node_a,
                dst=node_b,
                link_type=link_type,
                bw_gbps=bw_gbps,
                nvlink_count=nvlink_count,
            )
        )
        self._adj[node_b].append(
            TopoLink(
                src=node_b,
                dst=node_a,
                link_type=link_type,
                bw_gbps=bw_gbps,
                nvlink_count=nvlink_count,
            )
        )

    def device_ids(self, node_type: NodeType) -> list[str]:
        """Return node IDs of a given type ordered by device_index then node_id."""
        matched = [n for n in self._nodes.values() if n.node_type == node_type]
        matched.sort(
            key=lambda n: (
                n.device_index if n.device_index is not None else 10**9,
                n.node_id,
            )
        )
        return [n.node_id for n in matched]

    def get_link(
        self, src: str, dst: str, preferred_type: LinkType | None = None
    ) -> TopoLink:
        """Return highest-bandwidth link from ``src`` to ``dst``."""
        if src not in self._adj:
            raise ValueError(f"Unknown source node: {src}")
        candidates = [
            link
            for link in self._adj[src]
            if link.dst == dst
            and (preferred_type is None or link.link_type == preferred_type)
        ]
        if not candidates:
            raise ValueError(
                f"No link found from {src} to {dst} (preferred_type={preferred_type})"
            )
        return max(candidates, key=lambda lnk: lnk.bw_gbps)


def _validate_efficiency(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1], got {value}")


def _can_transit_node(
    cur_id: str,
    src_id: str,
    cur_node: TopoNode,
    nxt_node: TopoNode,
    cur_type: PathType,
    cur_hops: int,
    link: TopoLink,
    allow_nvb: bool,
) -> bool:
    """Enforce NCCL paths.cc:87-96 intermediate transit restrictions."""
    if cur_id == src_id:
        return True
    if cur_node.node_type == NodeType.NIC:
        return False
    if cur_node.node_type == NodeType.GPU:
        return (
            allow_nvb
            and cur_type == PathType.NVL
            and link.link_type == LinkType.NVL
            and nxt_node.node_type == NodeType.GPU
            and cur_hops == 1
        )
    return True


def _link_transition_type(
    cur_node: TopoNode,
    nxt_node: TopoNode,
    link: TopoLink,
    cur_path_type: PathType,
    cur_hops: int,
    src_id: str,
) -> PathType:
    """Compute NCCL-aligned candidate PathType after traversing ``link``."""
    if link.link_type == LinkType.LOC:
        edge_type = PathType.LOC
    elif link.link_type == LinkType.NVL:
        if (
            cur_node.node_id != src_id
            and cur_node.node_type == NodeType.GPU
            and cur_path_type == PathType.NVL
            and cur_hops == 1
        ):
            edge_type = PathType.NVB
        else:
            edge_type = PathType.NVL
    elif link.link_type == LinkType.PCI:
        if cur_node.node_type == NodeType.CPU or nxt_node.node_type == NodeType.CPU:
            edge_type = PathType.PHB
        elif cur_node.node_type == NodeType.PCI and nxt_node.node_type == NodeType.PCI:
            edge_type = PathType.PXB
        else:
            edge_type = PathType.PIX
    elif link.link_type == LinkType.SYS:
        edge_type = PathType.SYS
    else:  # pragma: no cover - defensive exhaustiveness
        raise ValueError(f"Unsupported link_type: {link.link_type}")

    return PathType(max(int(cur_path_type), int(edge_type)))


def compute_best_paths(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    src_id: str,
    *,
    allow_nvb: bool = True,
    exclude_link_types: frozenset[LinkType] = frozenset(),
) -> dict[str, PathResult]:
    """Compute NCCL-style optimal paths from ``src_id`` to every node in the graph.

    Uses Dijkstra over the monotone lexicographic cost tuple
    ``(int(path_type), -bottleneck_bw_gbps, hops)``, reproducing the exact
    relaxation priority in NCCL ``src/graph/paths.cc:110-113``.
    """
    if src_id not in nodes:
        raise ValueError(f"Unknown src_id: {src_id}")

    start_state = (int(PathType.LOC), -LOC_BW_GBPS, 0, (src_id,), 0)
    heap: list[tuple[int, float, int, tuple[str, ...], int]] = [start_state]
    best_cost: dict[str, tuple[int, float, int]] = {
        src_id: (int(PathType.LOC), -LOC_BW_GBPS, 0)
    }
    best_result: dict[str, PathResult] = {
        src_id: PathResult(
            src=src_id,
            dst=src_id,
            path_type=PathType.LOC,
            bottleneck_bw_gbps=LOC_BW_GBPS,
            hops=0,
            nodes=(src_id,),
            nvlink_count=0,
        )
    }

    while heap:
        cur_type_int, neg_bw, cur_hops, cur_nodes, cur_nvl = heapq.heappop(heap)
        cur_id = cur_nodes[-1]
        if (cur_type_int, neg_bw, cur_hops) > best_cost[cur_id]:
            continue

        cur_node = nodes[cur_id]
        cur_type = PathType(cur_type_int)
        cur_bw = -neg_bw

        for link in adjacency.get(cur_id, ()):
            if link.link_type in exclude_link_types:
                continue
            nxt_id = link.dst
            if nxt_id not in nodes or nxt_id in cur_nodes:
                continue
            nxt_node = nodes[nxt_id]
            if not _can_transit_node(
                cur_id, src_id, cur_node, nxt_node, cur_type, cur_hops, link, allow_nvb
            ):
                continue

            new_type = _link_transition_type(
                cur_node, nxt_node, link, cur_type, cur_hops, src_id
            )
            new_bw = min(cur_bw, link.bw_gbps)
            new_hops = cur_hops + 1
            new_nvl = (
                (link.nvlink_count if cur_nvl == 0 else min(cur_nvl, link.nvlink_count))
                if new_type in (PathType.NVL, PathType.NVB)
                else 0
            )
            cand_cost = (int(new_type), -new_bw, new_hops)
            prev_cost = best_cost.get(nxt_id)
            if prev_cost is None or cand_cost < prev_cost:
                new_nodes = (*cur_nodes, nxt_id)
                best_cost[nxt_id] = cand_cost
                best_result[nxt_id] = PathResult(
                    src=src_id,
                    dst=nxt_id,
                    path_type=new_type,
                    bottleneck_bw_gbps=new_bw,
                    hops=new_hops,
                    nodes=new_nodes,
                    nvlink_count=new_nvl,
                )
                heapq.heappush(
                    heap, (int(new_type), -new_bw, new_hops, new_nodes, new_nvl)
                )

    for node_id in nodes:
        if node_id not in best_result:
            best_result[node_id] = PathResult(
                src=src_id,
                dst=node_id,
                path_type=PathType.DIS,
                bottleneck_bw_gbps=0.0,
                hops=0,
                nodes=(),
                nvlink_count=0,
            )
    return best_result


def compute_all_pairs_paths(
    graph: TopologyGraph,
    *,
    allow_nvb: bool = True,
    exclude_link_types: frozenset[LinkType] = frozenset(),
) -> dict[str, dict[str, PathResult]]:
    """Compute optimal NCCL paths from every node to every node."""
    return {
        node_id: compute_best_paths(
            graph.nodes,
            graph.adjacency,
            node_id,
            allow_nvb=allow_nvb,
            exclude_link_types=exclude_link_types,
        )
        for node_id in graph.nodes
    }


def _resolve_p2p_block_reason(
    p2p_disable: bool,
    within_level: bool,
    effective_path_type: PathType,
    effective_level: PathType,
) -> str:
    if p2p_disable:
        return "NCCL_P2P_DISABLE=1"
    if not within_level:
        return f"{effective_path_type.name} > NCCL_P2P_LEVEL({effective_level.name})"
    return "NVML/CUDA P2P status unavailable (e.g., ACS/IOMMU/hardware block)"


def _compute_shm_fallback_bw(
    path: PathResult,
    cpu_host_bridge_bw_gbps: float | None,
    shm_efficiency: float,
) -> float:
    """Compute SHM bounce-buffer effective bandwidth without using NVLink speed."""
    if path.path_type in (PathType.NVL, PathType.NVB):
        if cpu_host_bridge_bw_gbps is None:
            raise ValueError(
                "NVL/NVB fallback to SHM requires explicit cpu_host_bridge_bw_gbps "
                "(SHM traverses PCIe/Host Bridge, never NVLink)"
            )
        return cpu_host_bridge_bw_gbps * shm_efficiency
    base_bw = (
        path.bottleneck_bw_gbps
        if cpu_host_bridge_bw_gbps is None
        else min(path.bottleneck_bw_gbps, cpu_host_bridge_bw_gbps)
    )
    return base_bw * shm_efficiency


def evaluate_p2p_decision(
    path: PathResult,
    *,
    p2p_level: PathType = PathType.PXB,
    p2p_disable: bool = False,
    nvml_p2p_ok: bool = True,
    acs_enabled: bool = False,
    shm_disable: bool = False,
    intel_cpu_rc: bool = True,
    shm_efficiency: float = DEFAULT_SHM_EFFICIENCY,
    cpu_host_bridge_bw_gbps: float | None = None,
) -> P2PDecision:
    """Evaluate NCCL P2P vs SHM vs NET transport selection for an intra-node GPU pair.

    Faithfully reflects:
    - ``NCCL_P2P_DISABLE=1`` clamping max distance to ``PATH_LOC`` (paths.cc:272).
    - Default ``p2pLevel = PATH_PXB`` blocking ``PHB``/``SYS`` P2P (paths.cc:383).
    - NVML P2P read/write check failure disabling P2P (paths.cc:415-436).
    - PCIe ACS redirecting ``PIX``/``PXB`` traffic up through Host Bridge (``PHB``).
    - ``INTEL_P2P_OVERHEAD`` (6/5 consumption -> 5/6 effective BW) on Intel ``PHB``.
    - Fallback to ``SHM`` host-memory bounce unless ``NCCL_SHM_DISABLE=1``.
    """
    _validate_efficiency(shm_efficiency, "shm_efficiency")
    if cpu_host_bridge_bw_gbps is not None and (
        not math.isfinite(cpu_host_bridge_bw_gbps) or cpu_host_bridge_bw_gbps <= 0.0
    ):
        raise ValueError(
            "cpu_host_bridge_bw_gbps must be finite and > 0, "
            f"got {cpu_host_bridge_bw_gbps}"
        )

    if path.path_type == PathType.LOC:
        return P2PDecision(
            src=path.src,
            dst=path.dst,
            raw_path_type=PathType.LOC,
            effective_path_type=PathType.LOC,
            transport=TransportType.LOC,
            effective_bw_gbps=path.bottleneck_bw_gbps,
            reason="same device (PATH_LOC)",
        )
    if path.path_type == PathType.DIS:
        return P2PDecision(
            src=path.src,
            dst=path.dst,
            raw_path_type=PathType.DIS,
            effective_path_type=PathType.DIS,
            transport=TransportType.NET,
            effective_bw_gbps=0.0,
            reason="disconnected intra-node topology (PATH_DIS)",
        )

    effective_path_type = path.path_type
    base_bw = path.bottleneck_bw_gbps
    acs_note = ""
    if acs_enabled and path.path_type in (PathType.PIX, PathType.PXB):
        effective_path_type = PathType.PHB
        if cpu_host_bridge_bw_gbps is not None:
            base_bw = min(base_bw, cpu_host_bridge_bw_gbps)
        acs_note = "PCIe ACS redirected PIX/PXB traffic through Host Bridge (PHB); "

    effective_level = PathType.LOC if p2p_disable else p2p_level
    within_level = int(effective_path_type) <= int(effective_level)

    if within_level and nvml_p2p_ok:
        eff_bw = base_bw
        detail = f"{effective_path_type.name} <= {effective_level.name}"
        if intel_cpu_rc and effective_path_type == PathType.PHB:
            eff_bw = base_bw / INTEL_P2P_OVERHEAD_RATIO
            detail += "; Intel RC 64B TLP overhead (x5/6)"
        return P2PDecision(
            src=path.src,
            dst=path.dst,
            raw_path_type=path.path_type,
            effective_path_type=effective_path_type,
            transport=TransportType.P2P,
            effective_bw_gbps=eff_bw,
            reason=f"{acs_note}P2P enabled ({detail})",
        )

    block_reason = _resolve_p2p_block_reason(
        p2p_disable, within_level, effective_path_type, effective_level
    )
    if not shm_disable:
        shm_bw = _compute_shm_fallback_bw(path, cpu_host_bridge_bw_gbps, shm_efficiency)
        return P2PDecision(
            src=path.src,
            dst=path.dst,
            raw_path_type=path.path_type,
            effective_path_type=effective_path_type,
            transport=TransportType.SHM,
            effective_bw_gbps=shm_bw,
            reason=(
                f"{acs_note}P2P blocked ({block_reason}); "
                "fallback to SHM host-memory bounce"
            ),
        )

    return P2PDecision(
        src=path.src,
        dst=path.dst,
        raw_path_type=path.path_type,
        effective_path_type=effective_path_type,
        transport=TransportType.NET,
        effective_bw_gbps=0.0,
        reason=(
            f"{acs_note}P2P blocked ({block_reason}) and SHM disabled; fallback to NET"
        ),
    )


def _find_best_pxn_relay(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    gpu_id: str,
    nic_id: str,
    gpu_paths: Mapping[str, PathResult],
    direct: PathResult,
    gdr_level: PathType,
) -> tuple[float, str] | None:
    """Find the best NVLink peer GPU for NCCL PXN relay (paths.cc:829-856).

    Restricts relay peers to ``peer_to_nic.path_type <= min(gdr_level, PATH_PXB)``
    (matching NCCL ``pxnType = PATH_PXB`` on non-C2C systems) and requires either
    higher relay bandwidth or avoiding a direct path worse than ``PATH_PXN``.
    """
    pxn_peer_cap = min(int(gdr_level), int(PathType.PXB))
    nic_dev_idx = nodes[nic_id].device_index
    best_relay: tuple[float, int, int, str] | None = None

    for peer_id in sorted(nodes):
        peer_node = nodes[peer_id]
        if peer_id == gpu_id or peer_node.node_type != NodeType.GPU:
            continue
        gpu_to_peer = gpu_paths[peer_id]
        if gpu_to_peer.path_type != PathType.NVL:
            continue
        peer_to_nic = compute_best_paths(nodes, adjacency, peer_id, allow_nvb=False)[
            nic_id
        ]
        if int(peer_to_nic.path_type) > pxn_peer_cap:
            continue
        relay_bw = min(gpu_to_peer.bottleneck_bw_gbps, peer_to_nic.bottleneck_bw_gbps)
        if relay_bw <= direct.bottleneck_bw_gbps and int(direct.path_type) <= int(
            PathType.PXN
        ):
            continue
        rail_match = (
            1
            if (nic_dev_idx is not None and peer_node.device_index == nic_dev_idx)
            else 0
        )
        cand = (relay_bw, -int(peer_to_nic.path_type), rail_match, peer_id)
        if best_relay is None or cand[:3] > best_relay[:3]:
            best_relay = cand

    if best_relay is None:
        return None
    return best_relay[0], best_relay[3]


def evaluate_gdr_decision(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    gpu_id: str,
    nic_id: str,
    *,
    gdr_level: PathType = PathType.PXB,
    pxn_enabled: bool = True,
    host_stage_efficiency: float = DEFAULT_SHM_EFFICIENCY,
) -> GDRDecision:
    """Evaluate GPUDirect RDMA & NCCL PXN relay eligibility for a GPU-NIC pair.

    Mirrors ``ncclTopoCheckGdr`` (paths.cc:494-579) and PXN setup (paths.cc:829-856):
    checks PXN before accepting direct paths worse than ``PATH_PXN`` (e.g. ``PHB``),
    so an NVSwitch GPU avoids crossing the CPU Host Bridge when a local-GDR peer exists.
    """
    _validate_efficiency(host_stage_efficiency, "host_stage_efficiency")
    if gpu_id not in nodes or nodes[gpu_id].node_type != NodeType.GPU:
        raise ValueError(f"Expected GPU node_id, got {gpu_id}")
    if nic_id not in nodes or nodes[nic_id].node_type != NodeType.NIC:
        raise ValueError(f"Expected NIC node_id, got {nic_id}")

    gpu_paths = compute_best_paths(nodes, adjacency, gpu_id, allow_nvb=False)
    direct = gpu_paths[nic_id]

    if direct.path_type == PathType.DIS:
        return GDRDecision(
            gpu_id=gpu_id,
            nic_id=nic_id,
            direct_path_type=PathType.DIS,
            effective_path_type=PathType.DIS,
            gdr_enabled=False,
            via_pxn_gpu=None,
            effective_bw_gbps=0.0,
            reason="NIC unreachable from GPU",
        )

    if pxn_enabled:
        relay = _find_best_pxn_relay(
            nodes, adjacency, gpu_id, nic_id, gpu_paths, direct, gdr_level
        )
        if relay is not None:
            relay_bw, relay_gpu = relay
            return GDRDecision(
                gpu_id=gpu_id,
                nic_id=nic_id,
                direct_path_type=direct.path_type,
                effective_path_type=PathType.PXN,
                gdr_enabled=True,
                via_pxn_gpu=relay_gpu,
                effective_bw_gbps=relay_bw,
                reason=(
                    f"Direct {direct.path_type.name} avoided via PXN; "
                    f"relays through NVLink peer {relay_gpu} using local GDR"
                ),
            )

    if int(direct.path_type) <= int(gdr_level):
        return GDRDecision(
            gpu_id=gpu_id,
            nic_id=nic_id,
            direct_path_type=direct.path_type,
            effective_path_type=direct.path_type,
            gdr_enabled=True,
            via_pxn_gpu=None,
            effective_bw_gbps=direct.bottleneck_bw_gbps,
            reason=(
                f"Direct GPUDirect RDMA enabled "
                f"({direct.path_type.name} <= {gdr_level.name})"
            ),
        )

    return GDRDecision(
        gpu_id=gpu_id,
        nic_id=nic_id,
        direct_path_type=direct.path_type,
        effective_path_type=direct.path_type,
        gdr_enabled=False,
        via_pxn_gpu=None,
        effective_bw_gbps=direct.bottleneck_bw_gbps * host_stage_efficiency,
        reason=(
            f"GPUDirect RDMA disabled ({direct.path_type.name} > {gdr_level.name}); "
            "fallback to CPU host-memory staging"
        ),
    )


def format_topo_label(path: PathResult) -> str:
    """Convert a ``PathResult`` into an ``nvidia-smi topo -m``-style cell label."""
    if path.path_type == PathType.LOC:
        return "X"
    if path.path_type == PathType.NVL:
        return f"NV{path.nvlink_count}" if path.nvlink_count > 0 else "NVL"
    return path.path_type.name


def render_nvidia_smi_topo_matrix(
    paths_by_src: Mapping[str, Mapping[str, PathResult]],
    device_ids: Sequence[str],
) -> str:
    """Render an ``nvidia-smi topo -m``-style ASCII interconnect matrix."""
    if not device_ids:
        raise ValueError("device_ids must not be empty")

    rows_cells: list[tuple[str, list[str]]] = []
    max_label_len = max(len(dev) for dev in device_ids)
    for src in device_ids:
        if src not in paths_by_src:
            raise ValueError(f"Missing paths entry for device {src}")
        src_map = paths_by_src[src]
        cells: list[str] = []
        for dst in device_ids:
            if dst not in src_map:
                raise ValueError(f"Missing path entry from {src} to {dst}")
            label = format_topo_label(src_map[dst])
            max_label_len = max(max_label_len, len(label))
            cells.append(label)
        rows_cells.append((src, cells))

    col_width = max(5, max_label_len + 1)
    header = " " * col_width + "".join(f"{dev:>{col_width}}" for dev in device_ids)
    lines = [header]
    for src, cells in rows_cells:
        lines.append(
            f"{src:<{col_width}}" + "".join(f"{cell:>{col_width}}" for cell in cells)
        )
    return "\n".join(lines)


def _find_local_cpu(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    device_id: str,
) -> PathResult:
    """Find the closest CPU NUMA node to ``device_id`` over non-NVLink links."""
    paths = compute_best_paths(
        nodes,
        adjacency,
        device_id,
        allow_nvb=False,
        exclude_link_types=frozenset({LinkType.NVL}),
    )
    cpu_paths = [
        res
        for nid, res in paths.items()
        if nodes[nid].node_type == NodeType.CPU and res.path_type != PathType.DIS
    ]
    if not cpu_paths:
        raise ValueError(f"No reachable CPU node found for device {device_id}")
    return min(
        cpu_paths,
        key=lambda r: (int(r.path_type), -r.bottleneck_bw_gbps, r.hops, r.dst),
    )


def _route_via_cpu(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    src_id: str,
    dst_id: str,
    *,
    via_src_cpu: bool = False,
) -> tuple[str, ...]:
    """Construct the physical node sequence when traffic is diverted via CPU.

    - ``via_src_cpu=False`` (GPU-GPU SHM, NCCL ``paths.cc:781-786`` & ``shm.cc:56``):
      routes through receiver's local CPU ``local_cpu(dst)``.
    - ``via_src_cpu=True`` (non-GDR GPU-NIC host staging, NCCL ``paths.cc:861-867``):
      routes through source GPU's local CPU ``local_cpu(src)``.
    """
    anchor = src_id if via_src_cpu else dst_id
    cpu_id = _find_local_cpu(nodes, adjacency, anchor).dst
    no_nvl = frozenset({LinkType.NVL})

    src_to_cpu = compute_best_paths(
        nodes, adjacency, src_id, allow_nvb=False, exclude_link_types=no_nvl
    )[cpu_id]
    if src_to_cpu.path_type == PathType.DIS:
        raise ValueError(f"No PCIe/SYS path from {src_id} to {cpu_id}")

    cpu_to_dst = compute_best_paths(
        nodes, adjacency, cpu_id, allow_nvb=False, exclude_link_types=no_nvl
    )[dst_id]
    if cpu_to_dst.path_type == PathType.DIS:
        raise ValueError(f"No PCIe/SYS path from {cpu_id} to {dst_id}")

    return (*src_to_cpu.nodes, *cpu_to_dst.nodes[1:])


def _best_link_between(
    adjacency: Mapping[str, Sequence[TopoLink]],
    src: str,
    dst: str,
    *,
    allow_nvl: bool,
) -> TopoLink:
    """Select the physical link between ``src`` and ``dst``.

    When ``allow_nvl=False``, excludes ``LinkType.NVL`` edges so SHM, ACS-redirected,
    or PCIe/host-staged traffic never accounts against a parallel NVLink edge.
    """
    all_links = [lnk for lnk in adjacency.get(src, ()) if lnk.dst == dst]
    if allow_nvl:
        nvl = [lnk for lnk in all_links if lnk.link_type == LinkType.NVL]
        candidates = nvl if nvl else all_links
    else:
        candidates = [lnk for lnk in all_links if lnk.link_type != LinkType.NVL]
    if not candidates:
        raise ValueError(
            f"Missing physical link between {src} and {dst} (allow_nvl={allow_nvl})"
        )
    return max(candidates, key=lambda lnk: lnk.bw_gbps)


class _EdgeTrafficAccumulator:
    """Shared directional physical-edge contention and UPI byte accumulator."""

    def __init__(self) -> None:
        self._flows: dict[tuple[str, str], int] = {}
        self._raw_bytes: dict[tuple[str, str], float] = {}
        self._eff_bytes: dict[tuple[str, str], float] = {}
        self._meta: dict[tuple[str, str], TopoLink] = {}
        self.cross_upi_bytes: float = 0.0

    def record_path(
        self,
        adjacency: Mapping[str, Sequence[TopoLink]],
        node_seq: Sequence[str],
        raw_bytes: float,
        *,
        allow_nvl: bool,
        effective_multiplier: float = 1.0,
        pci_only_multiplier: bool = False,
    ) -> None:
        """Record one directional flow along ``node_seq``."""
        for u, v in zip(node_seq[:-1], node_seq[1:], strict=True):
            lnk = _best_link_between(adjacency, u, v, allow_nvl=allow_nvl)
            key = (u, v)
            self._meta[key] = lnk
            self._flows[key] = self._flows.get(key, 0) + 1
            self._raw_bytes[key] = self._raw_bytes.get(key, 0.0) + raw_bytes

            apply_mult = (not pci_only_multiplier) or (lnk.link_type == LinkType.PCI)
            eff_demand = raw_bytes * effective_multiplier if apply_mult else raw_bytes
            self._eff_bytes[key] = self._eff_bytes.get(key, 0.0) + eff_demand
            if lnk.link_type == LinkType.SYS:
                self.cross_upi_bytes += raw_bytes

    def finalize(self) -> tuple[tuple[EdgeTrafficStat, ...], EdgeTrafficStat]:
        """Return sorted per-edge stats and the single slowest bottleneck edge."""
        stats: list[EdgeTrafficStat] = []
        for (u, v), lnk in sorted(self._meta.items()):
            drain_ms = (self._eff_bytes[(u, v)] / (lnk.bw_gbps * 1e9)) * 1e3
            stats.append(
                EdgeTrafficStat(
                    src=u,
                    dst=v,
                    link_type=lnk.link_type,
                    link_bw_gbps=lnk.bw_gbps,
                    concurrent_flows=self._flows[(u, v)],
                    raw_bytes=self._raw_bytes[(u, v)],
                    effective_bytes=self._eff_bytes[(u, v)],
                    drain_time_ms=drain_ms,
                )
            )
        bottleneck = max(
            stats, key=lambda s: (s.drain_time_ms, s.concurrent_flows, s.src, s.dst)
        )
        return tuple(stats), bottleneck


def _validate_tp_groups(
    nodes: Mapping[str, TopoNode], tp_groups: Sequence[Sequence[str]]
) -> tuple[tuple[tuple[str, ...], ...], int, set[str]]:
    if not tp_groups:
        raise ValueError("tp_groups must contain at least one TP group")
    group_sizes: set[int] = set()
    used_gpus: set[str] = set()
    normalized: list[tuple[str, ...]] = []
    for grp in tp_groups:
        if len(grp) < 2:
            raise ValueError(f"Each TP group must have at least 2 GPUs, got {grp}")
        group_sizes.add(len(grp))
        for gid in grp:
            if gid not in nodes or nodes[gid].node_type != NodeType.GPU:
                raise ValueError(f"Invalid GPU id in TP group: {gid}")
            if gid in used_gpus:
                raise ValueError(f"GPU {gid} appears more than once across tp_groups")
            used_gpus.add(gid)
        normalized.append(tuple(grp))
    if len(group_sizes) != 1:
        raise ValueError(
            f"All concurrent TP groups must have the same size, got {group_sizes}"
        )
    return tuple(normalized), next(iter(group_sizes)), used_gpus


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
    shm_efficiency: float = DEFAULT_SHM_EFFICIENCY,
    bidirectional_ring: bool = False,
) -> RingPlacementReport:
    """Model physical link contention and bottleneck busbw for concurrent TP rings.

    For a TP group of size ``P`` executing Ring AllReduce on per-rank tensor size ``S``:
    - Each logical ring hop carries ``V_hop = 2 * (P - 1) / P * S`` bytes in a
      unidirectional ring (or ``V_hop / 2`` per direction in a bidirectional 2-ring).
    - Every logical hop is mapped to its actual physical edges (direct NVL/PCIe P2P, or
      CPU-diverted SHM/ACS route).
    - Concurrent flows sharing a directed physical edge ``(u, v)`` add their effective
      byte demand on ``(u, v)``; the slowest edge determines ``allreduce_time_ms``,
      ``effective_busbw_gbps``, and ``effective_algbw_gbps``.
    """
    _validate_efficiency(shm_efficiency, "shm_efficiency")
    if message_bytes <= 0:
        raise ValueError(f"message_bytes must be positive, got {message_bytes}")

    normalized_groups, tp_size, used_gpus = _validate_tp_groups(nodes, tp_groups)
    per_hop_bytes = 2.0 * (tp_size - 1) / tp_size * float(message_bytes)
    flow_bytes = per_hop_bytes / 2.0 if bidirectional_ring else per_hop_bytes

    all_paths: dict[str, dict[str, PathResult]] = {
        gid: compute_best_paths(nodes, adjacency, gid, allow_nvb=True)
        for gid in used_gpus
    }
    local_cpu_cache: dict[str, PathResult] = {}

    def _get_local_cpu(dev_id: str) -> PathResult:
        if dev_id not in local_cpu_cache:
            local_cpu_cache[dev_id] = _find_local_cpu(nodes, adjacency, dev_id)
        return local_cpu_cache[dev_id]

    hop_transports: dict[str, int] = {}
    hop_path_types: dict[str, int] = {}
    acc = _EdgeTrafficAccumulator()
    effective_level = PathType.LOC if p2p_disable else p2p_level

    for grp in normalized_groups:
        logical_hops: list[tuple[str, str]] = [
            (grp[i], grp[(i + 1) % tp_size]) for i in range(tp_size)
        ]
        if bidirectional_ring:
            logical_hops.extend(
                [(grp[(i + 1) % tp_size], grp[i]) for i in range(tp_size)]
            )

        for src, dst in logical_hops:
            path = all_paths[src][dst]
            acs_redirect = acs_enabled and path.path_type in (
                PathType.PIX,
                PathType.PXB,
            )
            eff_type = PathType.PHB if acs_redirect else path.path_type
            needs_cpu = path.path_type != PathType.DIS and (
                acs_redirect or int(eff_type) > int(effective_level)
            )
            dst_cpu_bw = _get_local_cpu(dst).bottleneck_bw_gbps if needs_cpu else None

            decision = evaluate_p2p_decision(
                path,
                p2p_level=p2p_level,
                p2p_disable=p2p_disable,
                acs_enabled=acs_enabled,
                intel_cpu_rc=intel_cpu_rc,
                shm_efficiency=shm_efficiency,
                cpu_host_bridge_bw_gbps=dst_cpu_bw,
            )
            if decision.transport == TransportType.NET:
                raise ValueError(
                    f"Intra-node hop {src} -> {dst} has no P2P or SHM path"
                )

            t_key = decision.transport.value
            hop_transports[t_key] = hop_transports.get(t_key, 0) + 1
            p_key = decision.effective_path_type.name
            hop_path_types[p_key] = hop_path_types.get(p_key, 0) + 1

            divert_cpu = decision.transport == TransportType.SHM or acs_redirect
            physical_nodes = (
                _route_via_cpu(nodes, adjacency, src, dst, via_src_cpu=False)
                if divert_cpu
                else path.nodes
            )
            allow_nvl = not divert_cpu and path.path_type in (
                PathType.NVL,
                PathType.NVB,
            )
            if decision.transport == TransportType.SHM:
                eff_mult, pci_only = 1.0 / shm_efficiency, False
            elif (
                intel_cpu_rc
                and decision.transport == TransportType.P2P
                and decision.effective_path_type == PathType.PHB
            ):
                eff_mult, pci_only = INTEL_P2P_OVERHEAD_RATIO, True
            else:
                eff_mult, pci_only = 1.0, False

            acc.record_path(
                adjacency,
                physical_nodes,
                flow_bytes,
                allow_nvl=allow_nvl,
                effective_multiplier=eff_mult,
                pci_only_multiplier=pci_only,
            )

    edge_stats, bottleneck = acc.finalize()
    allreduce_time_s = bottleneck.drain_time_ms / 1e3
    effective_busbw_gbps = (per_hop_bytes / allreduce_time_s) / 1e9
    effective_algbw_gbps = (float(message_bytes) / allreduce_time_s) / 1e9

    return RingPlacementReport(
        tp_groups=normalized_groups,
        message_bytes=message_bytes,
        per_hop_bytes=per_hop_bytes,
        hop_transports=hop_transports,
        hop_path_types=hop_path_types,
        bottleneck_edge=(bottleneck.src, bottleneck.dst),
        bottleneck_flows=bottleneck.concurrent_flows,
        bottleneck_link_bw_gbps=bottleneck.link_bw_gbps,
        effective_busbw_gbps=effective_busbw_gbps,
        effective_algbw_gbps=effective_algbw_gbps,
        allreduce_time_ms=bottleneck.drain_time_ms,
        cross_upi_bytes=acc.cross_upi_bytes,
        edge_stats=edge_stats,
    )


def analyze_gpu_nic_affinity(
    nodes: Mapping[str, TopoNode],
    adjacency: Mapping[str, Sequence[TopoLink]],
    gpu_to_nic: Mapping[str, str],
    *,
    egress_bytes_per_gpu: int,
    gdr_level: PathType = PathType.PXB,
    pxn_enabled: bool = True,
    host_stage_efficiency: float = DEFAULT_SHM_EFFICIENCY,
) -> NicAffinityReport:
    """Evaluate concurrent cross-node GPU-to-NIC egress bandwidth and UPI contention."""
    _validate_efficiency(host_stage_efficiency, "host_stage_efficiency")
    if egress_bytes_per_gpu <= 0:
        raise ValueError(
            f"egress_bytes_per_gpu must be positive, got {egress_bytes_per_gpu}"
        )
    if not gpu_to_nic:
        raise ValueError("gpu_to_nic mapping must not be empty")

    decisions: list[GDRDecision] = []
    acc = _EdgeTrafficAccumulator()
    gdr_count = 0
    pxn_count = 0
    payload = float(egress_bytes_per_gpu)

    for gpu_id in sorted(gpu_to_nic):
        nic_id = gpu_to_nic[gpu_id]
        decision = evaluate_gdr_decision(
            nodes,
            adjacency,
            gpu_id,
            nic_id,
            gdr_level=gdr_level,
            pxn_enabled=pxn_enabled,
            host_stage_efficiency=host_stage_efficiency,
        )
        if decision.direct_path_type == PathType.DIS:
            raise ValueError(f"NIC {nic_id} is unreachable from GPU {gpu_id}")

        decisions.append(decision)
        if decision.gdr_enabled:
            gdr_count += 1
        if decision.via_pxn_gpu is not None:
            pxn_count += 1
            leg1 = compute_best_paths(nodes, adjacency, gpu_id, allow_nvb=False)[
                decision.via_pxn_gpu
            ]
            leg2 = compute_best_paths(
                nodes, adjacency, decision.via_pxn_gpu, allow_nvb=False
            )[nic_id]
            acc.record_path(adjacency, leg1.nodes, payload, allow_nvl=True)
            acc.record_path(adjacency, leg2.nodes, payload, allow_nvl=False)
        elif decision.gdr_enabled:
            direct = compute_best_paths(nodes, adjacency, gpu_id, allow_nvb=False)[
                nic_id
            ]
            acc.record_path(adjacency, direct.nodes, payload, allow_nvl=False)
        else:
            # No GDR: GPU -> GPU's local CPU host memory -> NIC (NCCL paths.cc:861-867)
            staged = _route_via_cpu(nodes, adjacency, gpu_id, nic_id, via_src_cpu=True)
            acc.record_path(
                adjacency,
                staged,
                payload,
                allow_nvl=False,
                effective_multiplier=1.0 / host_stage_efficiency,
            )

    edge_stats, bottleneck = acc.finalize()
    total_time_s = bottleneck.drain_time_ms / 1e3
    per_gpu_min_bw_gbps = (payload / total_time_s) / 1e9
    aggregate_egress_bw_gbps = per_gpu_min_bw_gbps * len(gpu_to_nic)

    return NicAffinityReport(
        gdr_enabled_count=gdr_count,
        pxn_relayed_count=pxn_count,
        total_pairs=len(gpu_to_nic),
        bottleneck_edge=(bottleneck.src, bottleneck.dst),
        bottleneck_flows=bottleneck.concurrent_flows,
        per_gpu_min_bw_gbps=per_gpu_min_bw_gbps,
        aggregate_egress_bw_gbps=aggregate_egress_bw_gbps,
        cross_upi_bytes=acc.cross_upi_bytes,
        decisions=tuple(decisions),
        edge_stats=edge_stats,
    )


def build_dual_socket_pcie_8gpu(
    *,
    name: str = "pcie_gen5_phb_8gpu",
    pcie_bw_gbps: float = PCIE_GEN5_X16_EFF_GBPS,
    upi_bw_gbps: float = INTEL_SRP_UPI_EFF_GBPS,
    cascaded_pxb: bool = False,
) -> TopologyGraph:
    """Build a canonical 8-GPU dual-socket PCIe Gen5 server with 8 rail-aligned NICs.

    Layout:
    - CPU0 (NUMA 0): SW0 (GPU0, GPU1, NIC0, NIC1) and SW1 (GPU2, GPU3, NIC2, NIC3)
    - CPU1 (NUMA 1): SW2 (GPU4, GPU5, NIC4, NIC5) and SW3 (GPU6, GPU7, NIC6, NIC7)
    - ``cascaded_pxb=False``: SW0/SW1 connect directly to CPU0 (GPU0<->GPU2 is PHB).
    - When ``cascaded_pxb=True``: SW0/SW1 connect via root PCIe switch SW_S0 under CPU0
      (GPU0<->GPU2 is PXB), and SW2/SW3 via SW_S1 under CPU1.
    """
    graph = TopologyGraph(name)
    graph.add_node(TopoNode("CPU0", NodeType.CPU, numa_id=0, device_index=0))
    graph.add_node(TopoNode("CPU1", NodeType.CPU, numa_id=1, device_index=1))
    graph.add_bidirectional_link("CPU0", "CPU1", LinkType.SYS, upi_bw_gbps)

    if cascaded_pxb:
        graph.add_node(TopoNode("SW_S0", NodeType.PCI, numa_id=0))
        graph.add_node(TopoNode("SW_S1", NodeType.PCI, numa_id=1))
        graph.add_bidirectional_link("CPU0", "SW_S0", LinkType.PCI, pcie_bw_gbps)
        graph.add_bidirectional_link("CPU1", "SW_S1", LinkType.PCI, pcie_bw_gbps)

    for sw_idx in range(4):
        numa = 0 if sw_idx < 2 else 1
        sw_id = f"SW{sw_idx}"
        graph.add_node(TopoNode(sw_id, NodeType.PCI, numa_id=numa))
        parent_id = (
            ("SW_S0" if numa == 0 else "SW_S1") if cascaded_pxb else f"CPU{numa}"
        )
        graph.add_bidirectional_link(parent_id, sw_id, LinkType.PCI, pcie_bw_gbps)

        for local_slot in range(2):
            dev_idx = sw_idx * 2 + local_slot
            gpu_id = f"GPU{dev_idx}"
            nic_id = f"NIC{dev_idx}"
            graph.add_node(
                TopoNode(gpu_id, NodeType.GPU, numa_id=numa, device_index=dev_idx)
            )
            graph.add_node(
                TopoNode(nic_id, NodeType.NIC, numa_id=numa, device_index=dev_idx)
            )
            graph.add_bidirectional_link(sw_id, gpu_id, LinkType.PCI, pcie_bw_gbps)
            graph.add_bidirectional_link(sw_id, nic_id, LinkType.PCI, pcie_bw_gbps)

    return graph


def build_hgx_h100_nvswitch_8gpu(
    *,
    name: str = "hgx_h100_nvswitch_8gpu",
    pcie_bw_gbps: float = PCIE_GEN5_X16_EFF_GBPS,
    upi_bw_gbps: float = INTEL_SRP_UPI_EFF_GBPS,
    nvlink_bw_gbps: float = H100_SXM5_NVLINK_EFF_GBPS,
    nvlink_count: int = H100_SXM5_NVLINK_COUNT,
) -> TopologyGraph:
    """Build an 8-GPU HGX/DGX H100 server (PCIe Gen5 + 8 rail NICs + NVSwitch)."""
    graph = build_dual_socket_pcie_8gpu(
        name=name,
        pcie_bw_gbps=pcie_bw_gbps,
        upi_bw_gbps=upi_bw_gbps,
        cascaded_pxb=False,
    )
    graph.add_node(TopoNode("NVS0", NodeType.NVS))
    for dev_idx in range(8):
        graph.add_bidirectional_link(
            f"GPU{dev_idx}",
            "NVS0",
            LinkType.NVL,
            nvlink_bw_gbps,
            nvlink_count=nvlink_count,
        )
    return graph
