"""Reference implementations for Section 09.02: RDMA Verbs, QP/MR, and GPUDirect RDMA.

Standard-library only. Models:
1. Exercise 1: RDMA Verbs state-machine and data-path simulator (PD, page-aligned
   cached MR, lkey/rkey permission checks, RC QP RESET->INIT->RTR->RTS->ERR lifecycle,
   SQ/RQ/CQ, SEND/RECV, RDMA_WRITE, RDMA_WRITE_WITH_IMM with zero-byte Recv WR,
   RDMA_READ, and unsignaled SQ exhaustion).
2. Exercise 2: Analytical cross-node GPU data-path ledger (TCP/IP vs Host-Bounce RDMA
   vs GPUDirect RDMA), exact InfiniBand/RoCEv2 RDMA_WRITE_WITH_IMM framing calculator,
   and multi-QP ECMP entropy vs RNIC QPC-cache thrashing model.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntFlag

_VALID_IB_MTUS: frozenset[int] = frozenset({256, 512, 1024, 2048, 4096})
_PSN_MASK: int = 0xFFFFFF


def _require_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _require_finite_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


# ---------------------------------------------------------------------------
# Shared Enums & Value Types (Exercise 1)
# ---------------------------------------------------------------------------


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
    """Work request posted to a QP's Receive Queue (RQ)."""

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


@dataclass
class _BackingBuffer:
    """Simulated contiguous virtual address space region on a host or GPU."""

    base_addr: int
    data: bytearray
    memory_kind: MemoryKind

    @property
    def end_addr(self) -> int:
        return self.base_addr + len(self.data)


@dataclass
class _CachedMrEntry:
    """Internal per-NIC MR cache slot mirroring NCCL's struct ncclIbMr."""

    mr_id: int
    pd_id: int
    aligned_addr: int
    aligned_length: int
    lkey: int
    rkey: int
    access: AccessFlag
    memory_kind: MemoryKind
    buffer_id: int
    refs: int = 1


@dataclass
class _QueuePair:
    """Internal RC Queue Pair state."""

    node_id: str
    qp_num: int
    pd_id: int
    send_cq_id: int
    recv_cq_id: int
    max_send_wr: int
    max_recv_wr: int
    state: QpState = QpState.RESET
    port_num: int = 0
    qp_access_flags: AccessFlag = AccessFlag(0)
    peer_node_id: str | None = None
    peer_qp_num: int | None = None
    path_mtu: int = 0
    rnr_retry: int = 0
    sq_psn: int = 0
    rq_psn: int = 0
    sq_outstanding: int = 0
    sq_pending_unsignaled: int = 0
    send_queue: deque[SendWorkRequest] = field(default_factory=deque)
    recv_queue: deque[RecvWorkRequest] = field(default_factory=deque)


@dataclass
class _NodeState:
    """Simulated node holding buffers, PDs, cached MRs, CQs, and QPs."""

    node_id: str
    buffers: dict[int, _BackingBuffer]
    pds: set[int]
    mr_cache: list[_CachedMrEntry]
    mr_by_id: dict[int, _CachedMrEntry]
    mr_by_lkey: dict[int, _CachedMrEntry]
    mr_by_rkey: dict[int, _CachedMrEntry]
    cqs: dict[int, deque[WorkCompletion]]
    qps: dict[int, _QueuePair]
    mr_hits: int = 0
    mr_misses: int = 0
    mr_deregistrations: int = 0
    total_reg_cost_us: float = 0.0
    host_dma_bytes: int = 0
    gpu_p2p_dma_bytes: int = 0


@dataclass(frozen=True)
class _StepContext:
    """Bundled execution state for one RNIC Send WR step."""

    src_node: _NodeState
    qp: _QueuePair
    dst_node: _NodeState
    dst_qp: _QueuePair
    wr: SendWorkRequest
    local_entry: _CachedMrEntry | None
    local_buf: _BackingBuffer | None
    local_len: int


class VerbsError(ValueError):
    """Raised on invalid Verbs API usage (bad state, unknown object, full queue)."""


class VerbsFabricSimulator:
    """Exercise 1: RDMA Verbs state-machine and data-path simulator."""

    def __init__(
        self,
        *,
        page_size: int = 4096,
        mr_miss_cost_us: float = 45.0,
        mr_hit_cost_us: float = 0.2,
    ) -> None:
        if page_size <= 0 or (page_size & (page_size - 1)) != 0:
            raise ValueError("page_size must be a positive power of two")
        _require_finite_non_negative("mr_miss_cost_us", mr_miss_cost_us)
        _require_finite_non_negative("mr_hit_cost_us", mr_hit_cost_us)
        self._page_size = page_size
        self._mr_miss_cost_us = mr_miss_cost_us
        self._mr_hit_cost_us = mr_hit_cost_us
        self._nodes: dict[str, _NodeState] = {}
        self._next_id = 1
        self._next_key = 0x1000
        self._next_qpn = 100

    def _alloc_id(self) -> int:
        val = self._next_id
        self._next_id += 1
        return val

    def _alloc_key(self) -> int:
        val = self._next_key
        self._next_key += 0x101
        return val

    def _get_node(self, node_id: str) -> _NodeState:
        node = self._nodes.get(node_id)
        if node is None:
            raise VerbsError(f"Unknown node: {node_id}")
        return node

    def add_node(self, node_id: str) -> None:
        """Register a simulated compute node with one RNIC."""
        if not node_id or node_id in self._nodes:
            raise VerbsError(f"Invalid or duplicate node_id: {node_id!r}")
        self._nodes[node_id] = _NodeState(
            node_id=node_id,
            buffers={},
            pds=set(),
            mr_cache=[],
            mr_by_id={},
            mr_by_lkey={},
            mr_by_rkey={},
            cqs={},
            qps={},
        )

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
        node = self._get_node(node_id)
        if base_addr <= 0 or base_addr % self._page_size != 0:
            raise ValueError("base_addr must be positive and page-aligned")
        if size <= 0:
            raise ValueError("size must be positive")
        aligned_size = (
            (size + self._page_size - 1) // self._page_size
        ) * self._page_size
        new_end = base_addr + aligned_size
        for existing in node.buffers.values():
            if not (new_end <= existing.base_addr or base_addr >= existing.end_addr):
                raise ValueError("buffer address range overlaps an existing buffer")

        buf = bytearray(aligned_size)
        if initial_data is not None:
            if len(initial_data) > size:
                raise ValueError("initial_data exceeds requested buffer size")
            buf[: len(initial_data)] = initial_data
        buf_id = self._alloc_id()
        node.buffers[buf_id] = _BackingBuffer(
            base_addr=base_addr,
            data=buf,
            memory_kind=memory_kind,
        )
        return buf_id

    def write_memory(self, node_id: str, addr: int, payload: bytes) -> None:
        """Write raw bytes into a simulated node buffer (CPU/GPU kernel write)."""
        found = self._find_buffer_for_range(self._get_node(node_id), addr, len(payload))
        if found is None:
            raise VerbsError(
                f"Address range [0x{addr:x}, +0x{len(payload):x}) unmapped on {node_id}"
            )
        _buf_id, buf = found
        off = addr - buf.base_addr
        buf.data[off : off + len(payload)] = payload

    def read_memory(self, node_id: str, addr: int, length: int) -> bytes:
        """Read raw bytes from a simulated node buffer."""
        if length < 0:
            raise ValueError("length must be non-negative")
        found = self._find_buffer_for_range(self._get_node(node_id), addr, length)
        if found is None:
            raise VerbsError(
                f"Address range [0x{addr:x}, +0x{length:x}) unmapped on {node_id}"
            )
        _buf_id, buf = found
        off = addr - buf.base_addr
        return bytes(buf.data[off : off + length])

    def alloc_pd(self, node_id: str) -> int:
        """Allocate a Protection Domain (ibv_alloc_pd)."""
        node = self._get_node(node_id)
        pd_id = self._alloc_id()
        node.pds.add(pd_id)
        return pd_id

    def create_cq(self, node_id: str) -> int:
        """Create a Completion Queue (ibv_create_cq)."""
        node = self._get_node(node_id)
        cq_id = self._alloc_id()
        node.cqs[cq_id] = deque()
        return cq_id

    def _find_buffer_for_range(
        self,
        node: _NodeState,
        addr: int,
        length: int,
    ) -> tuple[int, _BackingBuffer] | None:
        for buf_id, buf in node.buffers.items():
            if addr >= buf.base_addr and addr + length <= buf.end_addr:
                return buf_id, buf
        return None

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
        node = self._get_node(node_id)
        if pd_id not in node.pds:
            raise VerbsError(f"Unknown PD {pd_id} on node {node_id}")
        if addr < 0 or length <= 0:
            raise VerbsError("MR addr must be >= 0 and length must be > 0")
        if (access & AccessFlag.REMOTE_WRITE) and not (access & AccessFlag.LOCAL_WRITE):
            raise VerbsError(
                "IBV_ACCESS_REMOTE_WRITE requires IBV_ACCESS_LOCAL_WRITE "
                "(per ibv_reg_mr(3))"
            )

        aligned_addr = addr & ~(self._page_size - 1)
        pages = (addr + length - aligned_addr + self._page_size - 1) // self._page_size
        aligned_length = pages * self._page_size

        # Match NCCL reg.cc: check sorted cache for an entry in the same PD covering
        # [aligned_addr, aligned_addr + aligned_length] with the requested access.
        for slot in node.mr_cache:
            if slot.pd_id != pd_id:
                continue
            slot_end = slot.aligned_addr + slot.aligned_length
            if (
                aligned_addr >= slot.aligned_addr
                and aligned_addr + aligned_length <= slot_end
                and (slot.access & access) == access
            ):
                slot.refs += 1
                node.mr_hits += 1
                node.total_reg_cost_us += self._mr_hit_cost_us
                return MemoryRegionHandle(
                    node_id=node_id,
                    pd_id=pd_id,
                    mr_id=slot.mr_id,
                    base_addr=slot.aligned_addr,
                    length=slot.aligned_length,
                    lkey=slot.lkey,
                    rkey=slot.rkey,
                    access=slot.access,
                    memory_kind=slot.memory_kind,
                    cache_hit=True,
                )

        # Cache miss: verify backing memory exists and register in NIC MTT/MPT.
        found = self._find_buffer_for_range(node, aligned_addr, aligned_length)
        if found is None:
            raise VerbsError(
                f"Cannot register unmapped memory "
                f"[0x{aligned_addr:x}, +0x{aligned_length:x})"
            )
        buf_id, buf = found

        mr_id = self._alloc_id()
        lkey = self._alloc_key()
        rkey = self._alloc_key()
        entry = _CachedMrEntry(
            mr_id=mr_id,
            pd_id=pd_id,
            aligned_addr=aligned_addr,
            aligned_length=aligned_length,
            lkey=lkey,
            rkey=rkey,
            access=access,
            memory_kind=buf.memory_kind,
            buffer_id=buf_id,
            refs=1,
        )
        node.mr_cache.append(entry)
        node.mr_cache.sort(key=lambda e: (e.pd_id, e.aligned_addr))
        node.mr_by_id[mr_id] = entry
        node.mr_by_lkey[lkey] = entry
        node.mr_by_rkey[rkey] = entry
        node.mr_misses += 1
        node.total_reg_cost_us += self._mr_miss_cost_us

        return MemoryRegionHandle(
            node_id=node_id,
            pd_id=pd_id,
            mr_id=mr_id,
            base_addr=aligned_addr,
            length=aligned_length,
            lkey=lkey,
            rkey=rkey,
            access=access,
            memory_kind=buf.memory_kind,
            cache_hit=False,
        )

    def dereg_mr(self, handle: MemoryRegionHandle) -> bool:
        """Decrement MR reference count; deregister from NIC only when refs == 0."""
        node = self._get_node(handle.node_id)
        entry = node.mr_by_id.get(handle.mr_id)
        if entry is None:
            raise VerbsError(f"MR {handle.mr_id} is not registered on {handle.node_id}")
        entry.refs -= 1
        if entry.refs > 0:
            return False
        node.mr_cache.remove(entry)
        del node.mr_by_id[entry.mr_id]
        del node.mr_by_lkey[entry.lkey]
        del node.mr_by_rkey[entry.rkey]
        node.mr_deregistrations += 1
        return True

    def mr_cache_stats(self, node_id: str) -> MrCacheStats:
        """Return MR cache accounting for ``node_id``."""
        node = self._get_node(node_id)
        return MrCacheStats(
            hits=node.mr_hits,
            misses=node.mr_misses,
            active_entries=len(node.mr_cache),
            deregistrations=node.mr_deregistrations,
            total_reg_cost_us=round(node.total_reg_cost_us, 4),
        )

    def dma_counters(self, node_id: str) -> tuple[int, int]:
        """Return (host_dma_bytes, gpu_p2p_dma_bytes) observed by NIC on ``node_id``."""
        node = self._get_node(node_id)
        return node.host_dma_bytes, node.gpu_p2p_dma_bytes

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
        node = self._get_node(node_id)
        if pd_id not in node.pds:
            raise VerbsError(f"Unknown PD {pd_id} on {node_id}")
        if send_cq_id not in node.cqs or recv_cq_id not in node.cqs:
            raise VerbsError("Invalid send_cq_id or recv_cq_id")
        if max_send_wr <= 0 or max_recv_wr < 0:
            raise ValueError("max_send_wr must be > 0 and max_recv_wr >= 0")

        qpn = self._next_qpn
        self._next_qpn += 1
        node.qps[qpn] = _QueuePair(
            node_id=node_id,
            qp_num=qpn,
            pd_id=pd_id,
            send_cq_id=send_cq_id,
            recv_cq_id=recv_cq_id,
            max_send_wr=max_send_wr,
            max_recv_wr=max_recv_wr,
        )
        return qpn

    def _get_qp(self, node_id: str, qp_num: int) -> _QueuePair:
        node = self._get_node(node_id)
        qp = node.qps.get(qp_num)
        if qp is None:
            raise VerbsError(f"Unknown QP {qp_num} on {node_id}")
        return qp

    def qp_state(self, node_id: str, qp_num: int) -> QpState:
        """Inspect current RC QP state."""
        return self._get_qp(node_id, qp_num).state

    def modify_qp_to_init(
        self,
        node_id: str,
        qp_num: int,
        *,
        port_num: int = 1,
        qp_access_flags: AccessFlag = AccessFlag.REMOTE_WRITE | AccessFlag.REMOTE_READ,
    ) -> None:
        """Transition QP from RESET to INIT (ibv_modify_qp)."""
        qp = self._get_qp(node_id, qp_num)
        if qp.state != QpState.RESET:
            raise VerbsError(
                f"QP {qp_num} must be in RESET to enter INIT (current: {qp.state})"
            )
        if port_num <= 0:
            raise ValueError("port_num must be positive")
        qp.port_num = port_num
        qp.qp_access_flags = qp_access_flags
        qp.state = QpState.INIT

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
        qp = self._get_qp(node_id, qp_num)
        if qp.state != QpState.INIT:
            raise VerbsError(
                f"QP {qp_num} must be in INIT to enter RTR (current: {qp.state})"
            )
        if path_mtu not in _VALID_IB_MTUS:
            raise ValueError(f"path_mtu must be one of {sorted(_VALID_IB_MTUS)}")
        if not 0 <= rq_psn <= _PSN_MASK:
            raise ValueError("rq_psn must fit in 24 bits (0..0xFFFFFF)")
        self._get_qp(peer_node_id, peer_qp_num)
        qp.peer_node_id = peer_node_id
        qp.peer_qp_num = peer_qp_num
        qp.path_mtu = path_mtu
        qp.rq_psn = rq_psn
        qp.state = QpState.RTR

    def modify_qp_to_rts(
        self,
        node_id: str,
        qp_num: int,
        *,
        sq_psn: int = 0,
        rnr_retry: int = 7,
    ) -> None:
        """Transition QP from RTR to RTS (Ready-to-Send)."""
        qp = self._get_qp(node_id, qp_num)
        if qp.state != QpState.RTR:
            raise VerbsError(
                f"QP {qp_num} must be in RTR to enter RTS (current: {qp.state})"
            )
        if not 0 <= sq_psn <= _PSN_MASK:
            raise ValueError("sq_psn must fit in 24 bits (0..0xFFFFFF)")
        if not 0 <= rnr_retry <= 7:
            raise ValueError("rnr_retry must be within 0..7")
        qp.sq_psn = sq_psn
        qp.rnr_retry = rnr_retry
        qp.state = QpState.RTS

    def _validate_sge(self, sge: ScatterGatherEntry | None) -> None:
        if sge is not None and (sge.addr < 0 or sge.length < 0):
            raise ValueError("ScatterGatherEntry addr and length must be non-negative")

    def post_recv(self, node_id: str, qp_num: int, wr: RecvWorkRequest) -> None:
        """Post a Receive Work Request onto the QP's RQ (INIT, RTR, or RTS)."""
        self._validate_sge(wr.sge)
        qp = self._get_qp(node_id, qp_num)
        if qp.state not in (QpState.INIT, QpState.RTR, QpState.RTS):
            raise VerbsError(f"Cannot post_recv on QP {qp_num} in state {qp.state}")
        if len(qp.recv_queue) >= qp.max_recv_wr:
            raise VerbsError(f"RQ full on QP {qp_num} (max_recv_wr={qp.max_recv_wr})")
        qp.recv_queue.append(wr)

    def post_send(self, node_id: str, qp_num: int, wr: SendWorkRequest) -> None:
        """Post a Send Work Request onto the QP's SQ (requires RTS and free SQ slot)."""
        self._validate_sge(wr.sge)
        if wr.remote_addr < 0:
            raise ValueError("SendWorkRequest.remote_addr must be non-negative")
        qp = self._get_qp(node_id, qp_num)
        if qp.state != QpState.RTS:
            raise VerbsError(f"Cannot post_send on QP {qp_num} in state {qp.state}")
        if qp.sq_outstanding >= qp.max_send_wr:
            raise VerbsError(
                f"SQ full on QP {qp_num}: {qp.sq_outstanding}/{qp.max_send_wr} "
                "outstanding WRs (post a signaled WR and poll CQ to drain)"
            )
        qp.sq_outstanding += 1
        qp.send_queue.append(wr)

    def poll_cq(
        self, node_id: str, cq_id: int, max_entries: int = 16
    ) -> list[WorkCompletion]:
        """Poll up to ``max_entries`` CQEs from a Completion Queue (ibv_poll_cq)."""
        node = self._get_node(node_id)
        cq = node.cqs.get(cq_id)
        if cq is None:
            raise VerbsError(f"Unknown CQ {cq_id} on {node_id}")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        out: list[WorkCompletion] = []
        while cq and len(out) < max_entries:
            out.append(cq.popleft())
        return out

    def _validate_mr_access(
        self,
        node: _NodeState,
        *,
        key: int,
        is_remote: bool,
        expected_pd: int,
        addr: int,
        length: int,
        required_flag: AccessFlag,
    ) -> tuple[_CachedMrEntry, _BackingBuffer] | None:
        table = node.mr_by_rkey if is_remote else node.mr_by_lkey
        entry = table.get(key)
        if entry is None:
            return None
        if entry.pd_id != expected_pd:
            return None
        if (
            required_flag != AccessFlag(0)
            and (entry.access & required_flag) != required_flag
        ):
            return None
        if length < 0 or addr < entry.aligned_addr:
            return None
        if addr + length > entry.aligned_addr + entry.aligned_length:
            return None
        buf = node.buffers.get(entry.buffer_id)
        if buf is None or addr < buf.base_addr or addr + length > buf.end_addr:
            return None
        return entry, buf

    def _record_dma(self, node: _NodeState, kind: MemoryKind, nbytes: int) -> None:
        if kind == MemoryKind.HOST_DRAM:
            node.host_dma_bytes += nbytes
        else:
            node.gpu_p2p_dma_bytes += nbytes

    def _finish_send_success(
        self,
        src_node: _NodeState,
        qp: _QueuePair,
        wr: SendWorkRequest,
        wc_opcode: WcOpcode,
        byte_len: int,
    ) -> None:
        qp.sq_psn = (qp.sq_psn + 1) & _PSN_MASK
        if wr.signaled:
            # A signaled completion drains this WR and all earlier unsignaled WRs.
            drained = qp.sq_pending_unsignaled + 1
            qp.sq_pending_unsignaled = 0
            qp.sq_outstanding = max(0, qp.sq_outstanding - drained)
            src_node.cqs[qp.send_cq_id].append(
                WorkCompletion(
                    wr_id=wr.wr_id,
                    status=WcStatus.SUCCESS,
                    opcode=wc_opcode,
                    byte_len=byte_len,
                    qp_num=qp.qp_num,
                )
            )
        else:
            # Unsignaled WRs remain outstanding until a later signaled WR completes.
            qp.sq_pending_unsignaled += 1

    def _fail_qp(
        self,
        src_node: _NodeState,
        qp: _QueuePair,
        wr: SendWorkRequest,
        status: WcStatus,
        wc_opcode: WcOpcode,
    ) -> None:
        qp.state = QpState.ERR
        qp.send_queue.clear()
        qp.sq_outstanding = 0
        qp.sq_pending_unsignaled = 0
        src_node.cqs[qp.send_cq_id].append(
            WorkCompletion(
                wr_id=wr.wr_id,
                status=status,
                opcode=wc_opcode,
                byte_len=0,
                qp_num=qp.qp_num,
            )
        )

    def _wc_opcode_for_send(self, opcode: WrOpcode) -> WcOpcode:
        if opcode == WrOpcode.SEND:
            return WcOpcode.SEND
        if opcode in (WrOpcode.RDMA_WRITE, WrOpcode.RDMA_WRITE_WITH_IMM):
            return WcOpcode.RDMA_WRITE
        if opcode == WrOpcode.RDMA_READ:
            return WcOpcode.RDMA_READ
        raise VerbsError(f"Unsupported WrOpcode: {opcode!r}")

    def step_qp(self, node_id: str, qp_num: int) -> bool:
        """Execute one pending Send WR on ``qp_num`` through the RNIC pipeline.

        Returns True if a WR was processed, False if the Send Queue was empty.
        """
        src_node = self._get_node(node_id)
        qp = self._get_qp(node_id, qp_num)
        if not qp.send_queue:
            return False
        if qp.state != QpState.RTS or qp.peer_node_id is None or qp.peer_qp_num is None:
            raise VerbsError(f"QP {qp_num} is not connected in RTS state")

        wr = qp.send_queue.popleft()
        self._validate_sge(wr.sge)
        dst_node = self._get_node(qp.peer_node_id)
        dst_qp = self._get_qp(qp.peer_node_id, qp.peer_qp_num)
        wc_op = self._wc_opcode_for_send(wr.opcode)

        if (
            dst_qp.state not in (QpState.RTR, QpState.RTS)
            or dst_qp.peer_node_id != node_id
            or dst_qp.peer_qp_num != qp_num
        ):
            self._fail_qp(src_node, qp, wr, WcStatus.RNR_RETRY_EXC_ERR, wc_op)
            return True

        # 1. Local SGE validation (RDMA_READ writes local buffer -> needs LOCAL_WRITE).
        local_len = 0 if wr.sge is None else wr.sge.length
        local_entry: _CachedMrEntry | None = None
        local_buf: _BackingBuffer | None = None
        if local_len > 0:
            if wr.sge is None:
                self._fail_qp(src_node, qp, wr, WcStatus.LOC_PROT_ERR, wc_op)
                return True
            req_local = (
                AccessFlag.LOCAL_WRITE
                if wr.opcode == WrOpcode.RDMA_READ
                else AccessFlag(0)
            )
            res = self._validate_mr_access(
                src_node,
                key=wr.sge.lkey,
                is_remote=False,
                expected_pd=qp.pd_id,
                addr=wr.sge.addr,
                length=wr.sge.length,
                required_flag=req_local,
            )
            if res is None:
                self._fail_qp(src_node, qp, wr, WcStatus.LOC_PROT_ERR, wc_op)
                return True
            local_entry, local_buf = res

        ctx = _StepContext(
            src_node=src_node,
            qp=qp,
            dst_node=dst_node,
            dst_qp=dst_qp,
            wr=wr,
            local_entry=local_entry,
            local_buf=local_buf,
            local_len=local_len,
        )

        # 2. Dispatch by Verbs opcode (explicit branches, no silent catch-all).
        if wr.opcode == WrOpcode.SEND:
            self._exec_send(ctx)
        elif wr.opcode == WrOpcode.RDMA_WRITE:
            self._exec_rdma_write(ctx, with_imm=False)
        elif wr.opcode == WrOpcode.RDMA_WRITE_WITH_IMM:
            self._exec_rdma_write(ctx, with_imm=True)
        elif wr.opcode == WrOpcode.RDMA_READ:
            self._exec_rdma_read(ctx)
        else:
            raise VerbsError(f"Unsupported WrOpcode: {wr.opcode!r}")
        return True

    def _exec_send(self, ctx: _StepContext) -> None:
        if not ctx.dst_qp.recv_queue:
            self._fail_qp(
                ctx.src_node, ctx.qp, ctx.wr, WcStatus.RNR_RETRY_EXC_ERR, WcOpcode.SEND
            )
            return

        rwr = ctx.dst_qp.recv_queue.popleft()
        recv_len = 0 if rwr.sge is None else rwr.sge.length
        if ctx.local_len > recv_len:
            ctx.dst_qp.state = QpState.ERR
            ctx.dst_node.cqs[ctx.dst_qp.recv_cq_id].append(
                WorkCompletion(
                    wr_id=rwr.wr_id,
                    status=WcStatus.LOC_LEN_ERR,
                    opcode=WcOpcode.RECV,
                    byte_len=0,
                    qp_num=ctx.dst_qp.qp_num,
                )
            )
            self._fail_qp(
                ctx.src_node, ctx.qp, ctx.wr, WcStatus.REM_ACCESS_ERR, WcOpcode.SEND
            )
            return

        if ctx.local_len > 0:
            if (
                rwr.sge is None
                or ctx.wr.sge is None
                or ctx.local_buf is None
                or ctx.local_entry is None
            ):
                ctx.dst_qp.state = QpState.ERR
                self._fail_qp(
                    ctx.src_node, ctx.qp, ctx.wr, WcStatus.REM_ACCESS_ERR, WcOpcode.SEND
                )
                return
            dst_res = self._validate_mr_access(
                ctx.dst_node,
                key=rwr.sge.lkey,
                is_remote=False,
                expected_pd=ctx.dst_qp.pd_id,
                addr=rwr.sge.addr,
                length=ctx.local_len,
                required_flag=AccessFlag.LOCAL_WRITE,
            )
            if dst_res is None:
                ctx.dst_qp.state = QpState.ERR
                ctx.dst_node.cqs[ctx.dst_qp.recv_cq_id].append(
                    WorkCompletion(
                        wr_id=rwr.wr_id,
                        status=WcStatus.LOC_PROT_ERR,
                        opcode=WcOpcode.RECV,
                        byte_len=0,
                        qp_num=ctx.dst_qp.qp_num,
                    )
                )
                self._fail_qp(
                    ctx.src_node, ctx.qp, ctx.wr, WcStatus.REM_ACCESS_ERR, WcOpcode.SEND
                )
                return
            dst_entry, dst_buf = dst_res
            src_off = ctx.wr.sge.addr - ctx.local_buf.base_addr
            dst_off = rwr.sge.addr - dst_buf.base_addr
            dst_buf.data[dst_off : dst_off + ctx.local_len] = ctx.local_buf.data[
                src_off : src_off + ctx.local_len
            ]
            self._record_dma(ctx.src_node, ctx.local_entry.memory_kind, ctx.local_len)
            self._record_dma(ctx.dst_node, dst_entry.memory_kind, ctx.local_len)

        ctx.dst_qp.rq_psn = (ctx.dst_qp.rq_psn + 1) & _PSN_MASK
        ctx.dst_node.cqs[ctx.dst_qp.recv_cq_id].append(
            WorkCompletion(
                wr_id=rwr.wr_id,
                status=WcStatus.SUCCESS,
                opcode=WcOpcode.RECV,
                byte_len=ctx.local_len,
                qp_num=ctx.dst_qp.qp_num,
            )
        )
        self._finish_send_success(
            ctx.src_node, ctx.qp, ctx.wr, WcOpcode.SEND, ctx.local_len
        )

    def _exec_rdma_write(self, ctx: _StepContext, *, with_imm: bool) -> None:
        # Validate remote QP permission & remote MR rkey/PD/bounds BEFORE writing.
        if (ctx.dst_qp.qp_access_flags & AccessFlag.REMOTE_WRITE) == 0:
            ctx.dst_qp.state = QpState.ERR
            self._fail_qp(
                ctx.src_node,
                ctx.qp,
                ctx.wr,
                WcStatus.REM_ACCESS_ERR,
                WcOpcode.RDMA_WRITE,
            )
            return

        dst_entry: _CachedMrEntry | None = None
        dst_buf: _BackingBuffer | None = None
        if ctx.local_len > 0:
            dst_res = self._validate_mr_access(
                ctx.dst_node,
                key=ctx.wr.rkey,
                is_remote=True,
                expected_pd=ctx.dst_qp.pd_id,
                addr=ctx.wr.remote_addr,
                length=ctx.local_len,
                required_flag=AccessFlag.REMOTE_WRITE,
            )
            if dst_res is None:
                ctx.dst_qp.state = QpState.ERR
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.REM_ACCESS_ERR,
                    WcOpcode.RDMA_WRITE,
                )
                return
            dst_entry, dst_buf = dst_res

        rwr: RecvWorkRequest | None = None
        if with_imm:
            if not ctx.dst_qp.recv_queue:
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.RNR_RETRY_EXC_ERR,
                    WcOpcode.RDMA_WRITE,
                )
                return
            rwr = ctx.dst_qp.recv_queue.popleft()

        if ctx.local_len > 0:
            if ctx.wr.sge is None or ctx.local_buf is None or ctx.local_entry is None:
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.LOC_PROT_ERR,
                    WcOpcode.RDMA_WRITE,
                )
                return
            if dst_buf is None or dst_entry is None:
                ctx.dst_qp.state = QpState.ERR
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.REM_ACCESS_ERR,
                    WcOpcode.RDMA_WRITE,
                )
                return
            src_off = ctx.wr.sge.addr - ctx.local_buf.base_addr
            dst_off = ctx.wr.remote_addr - dst_buf.base_addr
            dst_buf.data[dst_off : dst_off + ctx.local_len] = ctx.local_buf.data[
                src_off : src_off + ctx.local_len
            ]
            self._record_dma(ctx.src_node, ctx.local_entry.memory_kind, ctx.local_len)
            self._record_dma(ctx.dst_node, dst_entry.memory_kind, ctx.local_len)

        ctx.dst_qp.rq_psn = (ctx.dst_qp.rq_psn + 1) & _PSN_MASK
        if with_imm and rwr is not None:
            ctx.dst_node.cqs[ctx.dst_qp.recv_cq_id].append(
                WorkCompletion(
                    wr_id=rwr.wr_id,
                    status=WcStatus.SUCCESS,
                    opcode=WcOpcode.RECV_RDMA_WITH_IMM,
                    byte_len=ctx.local_len,
                    qp_num=ctx.dst_qp.qp_num,
                    imm_data=ctx.wr.imm_data & 0xFFFFFFFF,
                )
            )
        self._finish_send_success(
            ctx.src_node, ctx.qp, ctx.wr, WcOpcode.RDMA_WRITE, ctx.local_len
        )

    def _exec_rdma_read(self, ctx: _StepContext) -> None:
        if (ctx.dst_qp.qp_access_flags & AccessFlag.REMOTE_READ) == 0:
            ctx.dst_qp.state = QpState.ERR
            self._fail_qp(
                ctx.src_node,
                ctx.qp,
                ctx.wr,
                WcStatus.REM_ACCESS_ERR,
                WcOpcode.RDMA_READ,
            )
            return

        if ctx.local_len > 0:
            if ctx.wr.sge is None or ctx.local_buf is None or ctx.local_entry is None:
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.LOC_PROT_ERR,
                    WcOpcode.RDMA_READ,
                )
                return
            dst_res = self._validate_mr_access(
                ctx.dst_node,
                key=ctx.wr.rkey,
                is_remote=True,
                expected_pd=ctx.dst_qp.pd_id,
                addr=ctx.wr.remote_addr,
                length=ctx.local_len,
                required_flag=AccessFlag.REMOTE_READ,
            )
            if dst_res is None:
                ctx.dst_qp.state = QpState.ERR
                self._fail_qp(
                    ctx.src_node,
                    ctx.qp,
                    ctx.wr,
                    WcStatus.REM_ACCESS_ERR,
                    WcOpcode.RDMA_READ,
                )
                return
            dst_entry, dst_buf = dst_res
            src_off = ctx.wr.sge.addr - ctx.local_buf.base_addr
            dst_off = ctx.wr.remote_addr - dst_buf.base_addr
            ctx.local_buf.data[src_off : src_off + ctx.local_len] = dst_buf.data[
                dst_off : dst_off + ctx.local_len
            ]
            self._record_dma(ctx.dst_node, dst_entry.memory_kind, ctx.local_len)
            self._record_dma(ctx.src_node, ctx.local_entry.memory_kind, ctx.local_len)

        ctx.dst_qp.rq_psn = (ctx.dst_qp.rq_psn + 1) & _PSN_MASK
        self._finish_send_success(
            ctx.src_node, ctx.qp, ctx.wr, WcOpcode.RDMA_READ, ctx.local_len
        )


# ---------------------------------------------------------------------------
# Exercise 2: Data-Path Ledger, RoCEv2/IB Wire Framing, and Multi-QP Model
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
    """Explicit analytical model parameters (NOT real cluster measurements).

    Unit convention:
    - ``*_gbps`` fields are strictly in decimal Gigabits per second (Gb/s).
    - ``*_gbytes_per_s`` fields are strictly in decimal Gigabytes per second (GB/s).
    - ``*_us`` fields are strictly in microseconds.
    """

    link_gbps: float = 400.0
    pcie_effective_gbytes_per_s: float = 52.0  # ~52 GB/s PCIe Gen5 x16 unidirectional
    host_dram_copy_gbytes_per_s_per_core: float = 18.0  # ~18 GB/s single-core memcpy
    tcp_stack_gbps_per_core: float = 12.0  # ~12 Gbps (~1.5 GB/s) kernel TCP per core
    cpu_cores_available: int = 16
    tcp_base_latency_us: float = 28.0
    rdma_base_latency_us: float = 2.2
    pcie_p2p_hop_latency_us: float = 0.5  # Direct PCIe switch P2P hop (GPU <-> RNIC)
    host_bounce_sync_latency_us: float = 3.2  # Per-side D2H/H2D copy + CPU/GPU handoff
    host_memcpy_setup_us: float = 3.5
    wire_protocol: WireProtocol = WireProtocol.ROCEV2_IPV4
    pmtu_bytes: int = 4096
    include_vlan: bool = False
    include_l1_wire_overhead: bool = True

    def __post_init__(self) -> None:
        _require_finite_positive("link_gbps", self.link_gbps)
        _require_finite_positive(
            "pcie_effective_gbytes_per_s", self.pcie_effective_gbytes_per_s
        )
        _require_finite_positive(
            "host_dram_copy_gbytes_per_s_per_core",
            self.host_dram_copy_gbytes_per_s_per_core,
        )
        _require_finite_positive(
            "tcp_stack_gbps_per_core", self.tcp_stack_gbps_per_core
        )
        if self.cpu_cores_available <= 0:
            raise ValueError("cpu_cores_available must be positive")
        _require_finite_non_negative("tcp_base_latency_us", self.tcp_base_latency_us)
        _require_finite_non_negative("rdma_base_latency_us", self.rdma_base_latency_us)
        _require_finite_non_negative(
            "pcie_p2p_hop_latency_us", self.pcie_p2p_hop_latency_us
        )
        _require_finite_non_negative(
            "host_bounce_sync_latency_us", self.host_bounce_sync_latency_us
        )
        _require_finite_non_negative("host_memcpy_setup_us", self.host_memcpy_setup_us)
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


# IBA Vol. 1 & Annex A17 constants (bytes)
_BTH_BYTES = 12
_RETH_BYTES = 16
_IMMDT_BYTES = 4
_ICRC_BYTES = 4
_IB_LRH_BYTES = 8
_IB_VCRC_BYTES = 2
_ETH_HEADER_BYTES = 14
_ETH_VLAN_BYTES = 4
_ETH_FCS_BYTES = 4
_ETH_L1_PREAMBLE_IFG_BYTES = 20  # 8 B Preamble/SFD + 12 B Inter-Frame Gap
_IPV4_HEADER_BYTES = 20
_IPV6_HEADER_BYTES = 40
_UDP_HEADER_BYTES = 8


def compute_wire_framing(
    payload_bytes: int,
    *,
    protocol: WireProtocol = WireProtocol.ROCEV2_IPV4,
    pmtu_bytes: int = 4096,
    link_gbps: float = 400.0,
    include_vlan: bool = False,
    include_l1_wire_overhead: bool = True,
) -> WireFramingReport:
    """Compute exact byte-level wire framing for RC RDMA_WRITE_WITH_IMM.

    Follows InfiniBand Architecture Specification Vol. 1 Ch. 9 & Annex A17:
    - Single-packet message (<= PMTU): ``RDMA WRITE ONLY WITH IMMEDIATE`` carries
      BTH (12 B) + RETH (16 B) + ImmDt (4 B) + padded payload + ICRC (4 B).
    - Multi-packet message (> PMTU, K >= 2):
      * Packet 1 (FIRST): BTH + RETH (16 B) + PMTU payload + ICRC.
      * Packets 2..K-1 (MIDDLE): BTH + PMTU payload + ICRC.
      * Packet K (LAST WITH IMM): BTH + ImmDt (4 B) + padded tail payload + ICRC.
    """
    if payload_bytes <= 0:
        raise ValueError("payload_bytes must be positive")
    if pmtu_bytes not in _VALID_IB_MTUS:
        raise ValueError(f"pmtu_bytes must be one of {sorted(_VALID_IB_MTUS)}")
    _require_finite_positive("link_gbps", link_gbps)

    packet_count = math.ceil(payload_bytes / pmtu_bytes)
    last_payload = payload_bytes - (packet_count - 1) * pmtu_bytes
    padding_bytes = (4 - (last_payload % 4)) % 4

    if protocol == WireProtocol.INFINIBAND_LOCAL:
        per_pkt_l2 = _IB_LRH_BYTES + _BTH_BYTES + _ICRC_BYTES + _IB_VCRC_BYTES
        per_pkt_l1_extra = 0
    elif protocol in (WireProtocol.ROCEV2_IPV4, WireProtocol.ROCEV2_IPV6):
        ip_bytes = (
            _IPV4_HEADER_BYTES
            if protocol == WireProtocol.ROCEV2_IPV4
            else _IPV6_HEADER_BYTES
        )
        vlan_bytes = _ETH_VLAN_BYTES if include_vlan else 0
        per_pkt_l2 = (
            _ETH_HEADER_BYTES
            + vlan_bytes
            + ip_bytes
            + _UDP_HEADER_BYTES
            + _BTH_BYTES
            + _ICRC_BYTES
            + _ETH_FCS_BYTES
        )
        per_pkt_l1_extra = _ETH_L1_PREAMBLE_IFG_BYTES if include_l1_wire_overhead else 0
    else:
        raise ValueError(f"Unsupported WireProtocol: {protocol!r}")

    # Across the entire message (1 or K >= 2 packets), RETH appears once (ONLY/FIRST)
    # and ImmDt appears once (ONLY/LAST_WITH_IMM).
    message_ext_headers = _RETH_BYTES + _IMMDT_BYTES
    l2_overhead_bytes = packet_count * per_pkt_l2 + message_ext_headers + padding_bytes
    l1_overhead_bytes = packet_count * per_pkt_l1_extra

    total_l2_bytes = payload_bytes + l2_overhead_bytes
    total_l1_wire_bytes = total_l2_bytes + l1_overhead_bytes

    l2_efficiency = payload_bytes / total_l2_bytes
    l1_wire_efficiency = payload_bytes / total_l1_wire_bytes
    max_goodput_gbps = link_gbps * l1_wire_efficiency
    max_goodput_gbytes_per_s = max_goodput_gbps / 8.0

    return WireFramingReport(
        protocol=protocol,
        pmtu_bytes=pmtu_bytes,
        payload_bytes=payload_bytes,
        packet_count=packet_count,
        padding_bytes=padding_bytes,
        l2_overhead_bytes=l2_overhead_bytes,
        l1_overhead_bytes=l1_overhead_bytes,
        total_l2_bytes=total_l2_bytes,
        total_l1_wire_bytes=total_l1_wire_bytes,
        l2_efficiency=l2_efficiency,
        l1_wire_efficiency=l1_wire_efficiency,
        max_goodput_gbps=max_goodput_gbps,
        max_goodput_gbytes_per_s=max_goodput_gbytes_per_s,
    )


def _eval_gpudirect_rdma(
    msg_bytes: int,
    profile: HardwareProfile,
    wire_gbytes_per_s: float,
) -> DataPathLedgerEntry:
    # GPU HBM -> PCIe Switch -> RNIC -> Wire -> RNIC -> PCIe Switch -> GPU HBM.
    pcie_gbytes_per_s = profile.pcie_effective_gbytes_per_s
    eff_gbytes_per_s = min(wire_gbytes_per_s, pcie_gbytes_per_s)
    bottleneck = "wire_rate" if wire_gbytes_per_s <= pcie_gbytes_per_s else "pcie_p2p"
    fixed_lat_us = profile.rdma_base_latency_us + 2.0 * profile.pcie_p2p_hop_latency_us
    total_lat_us = fixed_lat_us + msg_bytes / (eff_gbytes_per_s * 1e3)
    goodput_gbytes_per_s = (msg_bytes / total_lat_us) / 1e3
    return DataPathLedgerEntry(
        path=TransportPath.GPUDIRECT_RDMA,
        link_gbps=profile.link_gbps,
        msg_bytes=msg_bytes,
        gpu_pcie_copies_end_to_end=0,
        cpu_mem_copies_end_to_end=0,
        nic_dma_hops_end_to_end=2,
        syscalls_and_irqs_per_msg=0,
        host_dram_payload_bytes_end_to_end=0,
        estimated_cpu_cores_for_line_rate=0.1,
        estimated_latency_us=round(total_lat_us, 3),
        estimated_goodput_gbps=round(goodput_gbytes_per_s * 8.0, 3),
        estimated_goodput_gbytes_per_s=round(goodput_gbytes_per_s, 3),
        bottleneck=bottleneck,
    )


def _eval_host_bounce_rdma(
    msg_bytes: int,
    profile: HardwareProfile,
    wire_gbytes_per_s: float,
) -> DataPathLedgerEntry:
    # Single-transfer serialized model: D2H copy + RDMA wire + H2D copy.
    # Per side: GPU writes Host MR (1x) + NIC reads Host MR (1x) = 2x -> 4x total.
    pcie_gbytes_per_s = profile.pcie_effective_gbytes_per_s
    stage_d2h_us = profile.host_bounce_sync_latency_us + msg_bytes / (
        pcie_gbytes_per_s * 1e3
    )
    stage_wire_us = profile.rdma_base_latency_us + msg_bytes / (wire_gbytes_per_s * 1e3)
    stage_h2d_us = profile.host_bounce_sync_latency_us + msg_bytes / (
        pcie_gbytes_per_s * 1e3
    )
    total_lat_us = stage_d2h_us + stage_wire_us + stage_h2d_us
    goodput_gbytes_per_s = (msg_bytes / total_lat_us) / 1e3
    return DataPathLedgerEntry(
        path=TransportPath.HOST_BOUNCE_RDMA,
        link_gbps=profile.link_gbps,
        msg_bytes=msg_bytes,
        gpu_pcie_copies_end_to_end=2,
        cpu_mem_copies_end_to_end=0,
        nic_dma_hops_end_to_end=2,
        syscalls_and_irqs_per_msg=0,
        host_dram_payload_bytes_end_to_end=4 * msg_bytes,
        estimated_cpu_cores_for_line_rate=0.25,
        estimated_latency_us=round(total_lat_us, 3),
        estimated_goodput_gbps=round(goodput_gbytes_per_s * 8.0, 3),
        estimated_goodput_gbytes_per_s=round(goodput_gbytes_per_s, 3),
        bottleneck="pcie_host_bounce_serialization",
    )


def _eval_tcp_ip_socket(
    msg_bytes: int,
    profile: HardwareProfile,
    wire_gbps: float,
) -> DataPathLedgerEntry:
    # Approximate TCP/IP wire ceiling as 0.94 * RoCEv2 wire goodput (accounting for
    # TCP headers/ACKs without modeling full MSS/window dynamics); single flow is
    # capped at min(cpu_cores_available, 2) cores of kernel TCP processing.
    pcie_gbytes_per_s = profile.pcie_effective_gbytes_per_s
    host_copy_gbytes_per_s = profile.host_dram_copy_gbytes_per_s_per_core
    irq_bursts = max(1, math.ceil(msg_bytes / 65536))
    syscalls_irqs = 2 + 2 * irq_bursts

    tcp_effective_gbps = min(
        wire_gbps * 0.94,
        profile.tcp_stack_gbps_per_core * min(profile.cpu_cores_available, 2),
    )
    tcp_gbytes_per_s = tcp_effective_gbps / 8.0
    stage_d2h_us = profile.host_bounce_sync_latency_us + msg_bytes / (
        pcie_gbytes_per_s * 1e3
    )
    stage_cpu_tx_us = profile.host_memcpy_setup_us + msg_bytes / (
        host_copy_gbytes_per_s * 1e3
    )
    stage_tcp_us = profile.tcp_base_latency_us + msg_bytes / (tcp_gbytes_per_s * 1e3)
    stage_cpu_rx_us = profile.host_memcpy_setup_us + msg_bytes / (
        host_copy_gbytes_per_s * 1e3
    )
    stage_h2d_us = profile.host_bounce_sync_latency_us + msg_bytes / (
        pcie_gbytes_per_s * 1e3
    )
    total_lat_us = (
        stage_d2h_us + stage_cpu_tx_us + stage_tcp_us + stage_cpu_rx_us + stage_h2d_us
    )
    goodput_gbytes_per_s = (msg_bytes / total_lat_us) / 1e3
    cpu_cores_for_line_rate = wire_gbps / profile.tcp_stack_gbps_per_core
    bottleneck = (
        "cpu_kernel_tcp_stack"
        if tcp_effective_gbps < wire_gbps * 0.9
        else "host_copy_pipeline"
    )
    return DataPathLedgerEntry(
        path=TransportPath.TCP_IP_SOCKET,
        link_gbps=profile.link_gbps,
        msg_bytes=msg_bytes,
        gpu_pcie_copies_end_to_end=2,
        cpu_mem_copies_end_to_end=2,
        nic_dma_hops_end_to_end=2,
        syscalls_and_irqs_per_msg=syscalls_irqs,
        host_dram_payload_bytes_end_to_end=8 * msg_bytes,
        estimated_cpu_cores_for_line_rate=round(cpu_cores_for_line_rate, 2),
        estimated_latency_us=round(total_lat_us, 3),
        estimated_goodput_gbps=round(goodput_gbytes_per_s * 8.0, 3),
        estimated_goodput_gbytes_per_s=round(goodput_gbytes_per_s, 3),
        bottleneck=bottleneck,
    )


def evaluate_data_path(
    path: TransportPath,
    msg_bytes: int,
    profile: HardwareProfile,
) -> DataPathLedgerEntry:
    """Evaluate copy ledger, latency, and goodput for one cross-node GPU path.

    All timing and bandwidth outputs are transparent analytical model estimates
    derived from ``HardwareProfile``, not empirical cluster measurements.
    Unit conversion: ``1 GB/s = 1000 B/us`` (SI decimal GB/s matching Gbps / 8).
    """
    if msg_bytes <= 0:
        raise ValueError("msg_bytes must be positive")

    framing = compute_wire_framing(
        msg_bytes,
        protocol=profile.wire_protocol,
        pmtu_bytes=profile.pmtu_bytes,
        link_gbps=profile.link_gbps,
        include_vlan=profile.include_vlan,
        include_l1_wire_overhead=profile.include_l1_wire_overhead,
    )
    wire_gbps = framing.max_goodput_gbps
    wire_gbytes_per_s = wire_gbps / 8.0

    if path == TransportPath.GPUDIRECT_RDMA:
        return _eval_gpudirect_rdma(msg_bytes, profile, wire_gbytes_per_s)
    if path == TransportPath.HOST_BOUNCE_RDMA:
        return _eval_host_bounce_rdma(msg_bytes, profile, wire_gbytes_per_s)
    if path == TransportPath.TCP_IP_SOCKET:
        return _eval_tcp_ip_socket(msg_bytes, profile, wire_gbps)
    raise ValueError(f"Unsupported TransportPath: {path!r}")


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
    """Model multi-QP trade-off: ECMP routing entropy vs RNIC QPC cache thrashing.

    Analytical model grounded in:
    - NCCL ``NCCL_IB_QPS_PER_CONNECTION`` & ``NCCL_IB_SPLIT_DATA_ON_QPS``
    - Kalia et al., USENIX ATC 2016 (RNIC QPC SRAM cache vs PCIe ICM fetch penalty)
    """
    if msg_bytes <= 0:
        raise ValueError("msg_bytes must be positive")
    if not 1 <= qps_per_connection <= 128:
        raise ValueError("qps_per_connection must be in [1, 128]")
    if (
        peers_per_nic <= 0
        or channels_per_peer <= 0
        or ecmp_paths <= 0
        or qpc_cache_entries <= 0
    ):
        raise ValueError("topology and cache counts must be positive")
    if pmtu_bytes not in _VALID_IB_MTUS:
        raise ValueError(f"pmtu_bytes must be one of {sorted(_VALID_IB_MTUS)}")
    _require_finite_positive("link_gbps", link_gbps)
    _require_finite_non_negative("base_rdma_latency_us", base_rdma_latency_us)
    _require_finite_non_negative("wqe_post_overhead_us", wqe_post_overhead_us)
    _require_finite_non_negative("icm_miss_penalty_us", icm_miss_penalty_us)

    total_active_qps = peers_per_nic * channels_per_peer * qps_per_connection

    # ECMP collision reduction: a single flow (Q=1) hashes to one spine path and
    # suffers ~35% expected collision loss under multi-rail AllReduce; adding distinct
    # UDP source ports smooths ECMP imbalance with diminishing returns as Q grows.
    effective_spread = min(float(qps_per_connection), float(ecmp_paths))
    collision_penalty = 0.35 / (effective_spread**0.75)
    ecmp_utilization = min(0.98, 1.0 - collision_penalty)

    # RNIC on-chip QPC cache miss rate under round-robin QP cycling:
    # 0% while active working set fits in SRAM; grows with overflow ratio above cache.
    if total_active_qps <= qpc_cache_entries:
        qpc_miss_rate = 0.0
    else:
        qpc_miss_rate = 1.0 - (qpc_cache_entries / total_active_qps)

    # When split_data_on_qps=True, one message is sliced across Q QPs (min 128 B
    # chunks per NCCL IB_WRITE_CHUNK_ALIGNMENT), adding WQE and framing overhead.
    active_qps_for_msg = (
        min(qps_per_connection, max(1, math.ceil(msg_bytes / 128)))
        if split_data_on_qps
        else 1
    )
    extra_wqe_overhead_us = (active_qps_for_msg - 1) * wqe_post_overhead_us

    # Exact slice partitioning via divmod avoids overcounting wire bytes on
    # non-divisible message sizes.
    base_slice, rem_slices = divmod(msg_bytes, active_qps_for_msg)
    total_wire_bytes = 0
    if rem_slices > 0:
        hi_framing = compute_wire_framing(
            base_slice + 1,
            protocol=WireProtocol.ROCEV2_IPV4,
            pmtu_bytes=pmtu_bytes,
            link_gbps=link_gbps,
        )
        total_wire_bytes += hi_framing.total_l1_wire_bytes * rem_slices
    low_count = active_qps_for_msg - rem_slices
    if low_count > 0:
        lo_framing = compute_wire_framing(
            base_slice,
            protocol=WireProtocol.ROCEV2_IPV4,
            pmtu_bytes=pmtu_bytes,
            link_gbps=link_gbps,
        )
        total_wire_bytes += lo_framing.total_l1_wire_bytes * low_count
    wire_eff = msg_bytes / total_wire_bytes

    # Active QP misses incur PCIe ICM fetches that add latency and compete for PCIe BW.
    qpc_miss_penalty_us = active_qps_for_msg * qpc_miss_rate * icm_miss_penalty_us
    pcie_thrash_factor = 1.0 - 0.35 * qpc_miss_rate

    effective_link_gbps = link_gbps * wire_eff * ecmp_utilization * pcie_thrash_factor
    transfer_us = (msg_bytes * 8.0) / (effective_link_gbps * 1e3)
    effective_latency_us = (
        base_rdma_latency_us + extra_wqe_overhead_us + qpc_miss_penalty_us + transfer_us
    )
    effective_goodput_gbps = (msg_bytes * 8.0) / (effective_latency_us * 1e3)

    return MultiQpTradeoffEntry(
        qps_per_connection=qps_per_connection,
        split_data_on_qps=split_data_on_qps,
        total_active_qps=total_active_qps,
        qpc_cache_entries=qpc_cache_entries,
        ecmp_path_utilization=round(ecmp_utilization, 4),
        qpc_cache_miss_rate=round(qpc_miss_rate, 4),
        extra_wqe_overhead_us=round(extra_wqe_overhead_us, 3),
        qpc_miss_penalty_us=round(qpc_miss_penalty_us, 3),
        effective_latency_us=round(effective_latency_us, 3),
        effective_goodput_gbps=round(effective_goodput_gbps, 3),
    )
