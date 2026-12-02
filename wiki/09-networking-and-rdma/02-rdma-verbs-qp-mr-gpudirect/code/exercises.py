"""Starter skeletons for Section 09.02: RDMA Verbs, QP/MR, and GPUDirect RDMA.

Complete the functions and methods below using Python's standard library only.
Refer to ``README.md`` in this directory for task specifications and acceptance tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntFlag

_VALID_IB_MTUS: frozenset[int] = frozenset({256, 512, 1024, 2048, 4096})


class MemoryKind(Enum):
    """Backing memory location of a registered Memory Region."""

    HOST_DRAM = "host_dram"
    GPU_HBM_DMABUF = "gpu_hbm_dmabuf"
    GPU_HBM_PEERMEM = "gpu_hbm_peermem"


class AccessFlag(IntFlag):
    """Subset of ibv_access_flags relevant to Verbs data-path checks."""

    LOCAL_WRITE = 1 << 0
    REMOTE_WRITE = 1 << 1
    REMOTE_READ = 1 << 2
    RELAXED_ORDERING = 1 << 20


class QpState(Enum):
    """Reliable Connection (RC) Queue Pair state machine."""

    RESET = "RESET"
    INIT = "INIT"
    RTR = "RTR"
    RTS = "RTS"
    ERR = "ERR"


class WrOpcode(Enum):
    """Supported RC Send Queue work request opcodes."""

    SEND = "IBV_WR_SEND"
    RDMA_WRITE = "IBV_WR_RDMA_WRITE"
    RDMA_WRITE_WITH_IMM = "IBV_WR_RDMA_WRITE_WITH_IMM"
    RDMA_READ = "IBV_WR_RDMA_READ"


class WcStatus(Enum):
    """Subset of ibv_wc_status completion codes."""

    SUCCESS = "IBV_WC_SUCCESS"
    LOC_LEN_ERR = "IBV_WC_LOC_LEN_ERR"
    LOC_PROT_ERR = "IBV_WC_LOC_PROT_ERR"
    REM_ACCESS_ERR = "IBV_WC_REM_ACCESS_ERR"
    RNR_RETRY_EXC_ERR = "IBV_WC_RNR_RETRY_EXC_ERR"


class WcOpcode(Enum):
    """Subset of ibv_wc_opcode completion opcodes."""

    SEND = "IBV_WC_SEND"
    RDMA_WRITE = "IBV_WC_RDMA_WRITE"
    RDMA_READ = "IBV_WC_RDMA_READ"
    RECV = "IBV_WC_RECV"
    RECV_RDMA_WITH_IMM = "IBV_WC_RECV_RDMA_WITH_IMM"


@dataclass(frozen=True)
class ScatterGatherEntry:
    """One scatter/gather segment referencing a local MR via lkey."""

    addr: int
    length: int
    lkey: int

    def __post_init__(self) -> None:
        if self.addr < 0:
            raise ValueError("ScatterGatherEntry.addr must be non-negative")
        if self.length < 0:
            raise ValueError("ScatterGatherEntry.length must be non-negative")


@dataclass(frozen=True)
class SendWorkRequest:
    """Work request posted to a QP's Send Queue (SQ)."""

    wr_id: int
    opcode: WrOpcode
    sge: ScatterGatherEntry | None
    signaled: bool = True
    remote_addr: int = 0
    rkey: int = 0
    imm_data: int = 0


@dataclass(frozen=True)
class RecvWorkRequest:
    """Work request posted to a QP's Receive Queue (RQ).

    For NCCL-style ``RDMA_WRITE_WITH_IMM``, ``sge`` may be ``None`` (zero-byte recv)
    because payload lands directly in the remote RDMA address and the RQ entry is
    only consumed to deliver the 32-bit immediate value into the receiver's CQ.
    """

    wr_id: int
    sge: ScatterGatherEntry | None = None


@dataclass(frozen=True)
class WorkCompletion:
    """One Completion Queue Entry (CQE)."""

    wr_id: int
    status: WcStatus
    opcode: WcOpcode
    byte_len: int
    qp_num: int
    imm_data: int | None = None


@dataclass(frozen=True)
class MemoryRegionHandle:
    """Public immutable handle returned to callers upon MR registration."""

    node_id: str
    pd_id: int
    mr_id: int
    base_addr: int
    length: int
    lkey: int
    rkey: int
    access: AccessFlag
    memory_kind: MemoryKind
    cache_hit: bool


@dataclass(frozen=True)
class MrCacheStats:
    """Accounting snapshot for a NIC's page-aligned MR cache."""

    hits: int
    misses: int
    active_entries: int
    deregistrations: int
    total_reg_cost_us: float


class VerbsError(ValueError):
    """Raised on invalid Verbs API usage (bad state, unknown object, full queue)."""


class VerbsFabricSimulator:
    """Exercise 1 starter: RDMA Verbs state-machine and data-path simulator.

    Requirements:
    1. Manage Nodes, Protection Domains (PD), backing byte buffers (Host/GPU),
       page-aligned cached Memory Regions (MR with refcount, lkey, rkey, access
       flags; REMOTE_WRITE requires LOCAL_WRITE), Completion Queues (CQ), and RC
       Queue Pairs (QP with RESET->INIT->RTR->RTS->ERR and 24-bit PSN checks).
    2. Enforce PD isolation, peer symmetry, lkey/rkey validation, access
       permissions, byte bounds, RC QP state checks, unsignaled SQ drain limits,
       and receiver RQ matching.
    3. Transfer actual payload bytes on valid SEND, RDMA_WRITE,
       RDMA_WRITE_WITH_IMM (supporting 0-byte Recv WR), and RDMA_READ; leave
       destination memory unmodified and transition affected QP(s) to ERR on
       permission or bounds failures.
    """

    def __init__(
        self,
        *,
        page_size: int = 4096,
        mr_miss_cost_us: float = 45.0,
        mr_hit_cost_us: float = 0.2,
    ) -> None:
        raise NotImplementedError("Initialize nodes, PDs, MR caches, CQs, and QPs.")

    def add_node(self, node_id: str) -> None:
        """Register a simulated compute node with one RNIC."""
        raise NotImplementedError

    def alloc_buffer(
        self,
        node_id: str,
        *,
        base_addr: int,
        size: int,
        memory_kind: MemoryKind,
        initial_data: bytes | None = None,
    ) -> int:
        """Allocate a page-aligned host or GPU memory buffer on ``node_id``."""
        raise NotImplementedError

    def write_memory(self, node_id: str, addr: int, payload: bytes) -> None:
        """Write raw bytes into a simulated node buffer."""
        raise NotImplementedError

    def read_memory(self, node_id: str, addr: int, length: int) -> bytes:
        """Read raw bytes from a simulated node buffer."""
        raise NotImplementedError

    def alloc_pd(self, node_id: str) -> int:
        """Allocate a Protection Domain (ibv_alloc_pd)."""
        raise NotImplementedError

    def create_cq(self, node_id: str) -> int:
        """Create a Completion Queue (ibv_create_cq)."""
        raise NotImplementedError

    def reg_mr(
        self,
        node_id: str,
        pd_id: int,
        *,
        addr: int,
        length: int,
        access: AccessFlag,
    ) -> MemoryRegionHandle:
        """Register a Memory Region with page-aligned NCCL-style MR cache lookup."""
        raise NotImplementedError

    def dereg_mr(self, handle: MemoryRegionHandle) -> bool:
        """Decrement MR reference count; deregister from NIC only when refs == 0."""
        raise NotImplementedError

    def mr_cache_stats(self, node_id: str) -> MrCacheStats:
        """Return MR cache accounting for ``node_id``."""
        raise NotImplementedError

    def dma_counters(self, node_id: str) -> tuple[int, int]:
        """Return (host_dma_bytes, gpu_p2p_dma_bytes) observed by the NIC."""
        raise NotImplementedError

    def create_qp(
        self,
        node_id: str,
        *,
        pd_id: int,
        send_cq_id: int,
        recv_cq_id: int,
        max_send_wr: int = 16,
        max_recv_wr: int = 16,
    ) -> int:
        """Create an RC Queue Pair in RESET state (ibv_create_qp)."""
        raise NotImplementedError

    def qp_state(self, node_id: str, qp_num: int) -> QpState:
        """Inspect current RC QP state."""
        raise NotImplementedError

    def modify_qp_to_init(
        self,
        node_id: str,
        qp_num: int,
        *,
        port_num: int = 1,
        qp_access_flags: AccessFlag = AccessFlag.REMOTE_WRITE | AccessFlag.REMOTE_READ,
    ) -> None:
        """Transition QP from RESET to INIT (ibv_modify_qp)."""
        raise NotImplementedError

    def modify_qp_to_rtr(
        self,
        node_id: str,
        qp_num: int,
        *,
        peer_node_id: str,
        peer_qp_num: int,
        path_mtu: int = 4096,
        rq_psn: int = 0,
    ) -> None:
        """Transition QP from INIT to RTR (Ready-to-Receive)."""
        raise NotImplementedError

    def modify_qp_to_rts(
        self,
        node_id: str,
        qp_num: int,
        *,
        sq_psn: int = 0,
        rnr_retry: int = 7,
    ) -> None:
        """Transition QP from RTR to RTS (Ready-to-Send)."""
        raise NotImplementedError

    def post_recv(self, node_id: str, qp_num: int, wr: RecvWorkRequest) -> None:
        """Post a Receive Work Request onto the QP's RQ (INIT, RTR, or RTS)."""
        raise NotImplementedError

    def post_send(self, node_id: str, qp_num: int, wr: SendWorkRequest) -> None:
        """Post a Send Work Request onto the QP's SQ (requires RTS)."""
        raise NotImplementedError

    def poll_cq(
        self, node_id: str, cq_id: int, max_entries: int = 16
    ) -> list[WorkCompletion]:
        """Poll up to ``max_entries`` CQEs from a Completion Queue."""
        raise NotImplementedError

    def step_qp(self, node_id: str, qp_num: int) -> bool:
        """Execute one pending Send WR on ``qp_num`` through the RNIC pipeline."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Exercise 2: Data-Path Copy/Bandwidth/Latency Ledger, Framing & Multi-QP Model
# ---------------------------------------------------------------------------


class TransportPath(Enum):
    """Cross-node GPU communication data paths to compare."""

    TCP_IP_SOCKET = "tcp_ip_socket"
    HOST_BOUNCE_RDMA = "host_bounce_rdma"
    GPUDIRECT_RDMA = "gpudirect_rdma"


class WireProtocol(Enum):
    """Link/network framing protocols."""

    ROCEV2_IPV4 = "rocev2_ipv4"
    ROCEV2_IPV6 = "rocev2_ipv6"
    INFINIBAND_LOCAL = "infiniband_local"


@dataclass(frozen=True)
class HardwareProfile:
    """Explicit analytical model parameters (NOT real hardware measurements).

    Unit convention:
    - ``*_gbps`` fields are strictly in decimal Gigabits per second (Gb/s).
    - ``*_gbytes_per_s`` fields are strictly in decimal Gigabytes per second (GB/s).
    - ``*_us`` fields are strictly in microseconds.
    """

    link_gbps: float = 400.0
    pcie_effective_gbytes_per_s: float = 52.0
    host_dram_copy_gbytes_per_s_per_core: float = 18.0
    tcp_stack_gbps_per_core: float = 12.0
    cpu_cores_available: int = 16
    tcp_base_latency_us: float = 28.0
    rdma_base_latency_us: float = 2.2
    pcie_p2p_hop_latency_us: float = 0.5
    host_bounce_sync_latency_us: float = 3.2
    host_memcpy_setup_us: float = 3.5
    wire_protocol: WireProtocol = WireProtocol.ROCEV2_IPV4
    pmtu_bytes: int = 4096
    include_vlan: bool = False
    include_l1_wire_overhead: bool = True

    def __post_init__(self) -> None:
        positive_floats = (
            ("link_gbps", self.link_gbps),
            ("pcie_effective_gbytes_per_s", self.pcie_effective_gbytes_per_s),
            (
                "host_dram_copy_gbytes_per_s_per_core",
                self.host_dram_copy_gbytes_per_s_per_core,
            ),
            ("tcp_stack_gbps_per_core", self.tcp_stack_gbps_per_core),
        )
        for name, val in positive_floats:
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.cpu_cores_available <= 0:
            raise ValueError("cpu_cores_available must be positive")
        non_neg_floats = (
            ("tcp_base_latency_us", self.tcp_base_latency_us),
            ("rdma_base_latency_us", self.rdma_base_latency_us),
            ("pcie_p2p_hop_latency_us", self.pcie_p2p_hop_latency_us),
            ("host_bounce_sync_latency_us", self.host_bounce_sync_latency_us),
            ("host_memcpy_setup_us", self.host_memcpy_setup_us),
        )
        for name, val in non_neg_floats:
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.pmtu_bytes not in _VALID_IB_MTUS:
            raise ValueError(f"pmtu_bytes must be one of {sorted(_VALID_IB_MTUS)}")


@dataclass(frozen=True)
class WireFramingReport:
    """Exact byte-level wire framing breakdown for an RDMA_WRITE_WITH_IMM message."""

    protocol: WireProtocol
    pmtu_bytes: int
    payload_bytes: int
    packet_count: int
    padding_bytes: int
    l2_overhead_bytes: int
    l1_overhead_bytes: int
    total_l2_bytes: int
    total_l1_wire_bytes: int
    l2_efficiency: float
    l1_wire_efficiency: float
    max_goodput_gbps: float
    max_goodput_gbytes_per_s: float


@dataclass(frozen=True)
class DataPathLedgerEntry:
    """Copy, DRAM, CPU, latency, and throughput ledger for one path & message size."""

    path: TransportPath
    link_gbps: float
    msg_bytes: int
    gpu_pcie_copies_end_to_end: int
    cpu_mem_copies_end_to_end: int
    nic_dma_hops_end_to_end: int
    syscalls_and_irqs_per_msg: int
    host_dram_payload_bytes_end_to_end: int
    estimated_cpu_cores_for_line_rate: float
    estimated_latency_us: float
    estimated_goodput_gbps: float
    estimated_goodput_gbytes_per_s: float
    bottleneck: str


@dataclass(frozen=True)
class MultiQpTradeoffEntry:
    """Analytical trade-off of scaling NCCL_IB_QPS_PER_CONNECTION on one RNIC."""

    qps_per_connection: int
    split_data_on_qps: bool
    total_active_qps: int
    qpc_cache_entries: int
    ecmp_path_utilization: float
    qpc_cache_miss_rate: float
    extra_wqe_overhead_us: float
    qpc_miss_penalty_us: float
    effective_latency_us: float
    effective_goodput_gbps: float


def compute_wire_framing(
    payload_bytes: int,
    *,
    protocol: WireProtocol = WireProtocol.ROCEV2_IPV4,
    pmtu_bytes: int = 4096,
    link_gbps: float = 400.0,
    include_vlan: bool = False,
    include_l1_wire_overhead: bool = True,
) -> WireFramingReport:
    """Exercise 2A: Compute exact RDMA_WRITE_WITH_IMM framing efficiency."""
    raise NotImplementedError(
        "Compute exact First/Middle/Last packet framing overhead."
    )


def evaluate_data_path(
    path: TransportPath,
    msg_bytes: int,
    profile: HardwareProfile,
) -> DataPathLedgerEntry:
    """Exercise 2B: Compute copy/CPU/latency/goodput ledger for one transport path."""
    raise NotImplementedError("Evaluate TCP/IP, Host-Bounce RDMA, or GPUDirect RDMA.")


def analyze_multi_qp_tradeoff(
    msg_bytes: int,
    qps_per_connection: int,
    *,
    split_data_on_qps: bool = False,
    peers_per_nic: int = 32,
    channels_per_peer: int = 4,
    ecmp_paths: int = 8,
    qpc_cache_entries: int = 512,
    link_gbps: float = 400.0,
    pmtu_bytes: int = 4096,
    base_rdma_latency_us: float = 2.6,
    wqe_post_overhead_us: float = 0.25,
    icm_miss_penalty_us: float = 1.4,
) -> MultiQpTradeoffEntry:
    """Exercise 2C: Model ECMP diversity vs RNIC QPC cache thrashing."""
    raise NotImplementedError(
        "Model ECMP utilization, QPC cache miss rate, and goodput."
    )
