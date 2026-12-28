"""Reference implementations for Section 06.06 exercises.

Pure Python standard-library models for:
1. 2D Ulysses x Ring Context Parallel planning (TorchTitan / USP rules).
2. CUDA VMM expandable_segments physical page mapping, sliver pinning, and
   multi-stream virtual-address reservation tracking.
3. Host pinned allocator power-of-two rounding vs pinned_max_round_threshold_mb
   and /dev/shm capacity auditing.
4. Joint long-context training, GC, expandable page retention, and async
   checkpoint scheduling with backpressure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class UspModelConfig:
    """Configuration for 2D Ulysses x Ring Context Parallel analysis."""

    seq_len: int
    batch_size: int
    hidden_dim: int
    num_q_heads: int
    num_kv_heads: int
    tp_degree: int
    cp_ulysses: int
    cp_ring: int
    dtype_bytes: int = 2
    num_layers: int = 1


@dataclass(frozen=True)
class UspAnalysisResult:
    """Communication, buffer memory, and causal load balance metrics for USP."""

    cp_degree: int
    local_seq_len: int
    head_dim: int
    kv_repeat_factor: int
    ulysses_alltoall_bytes_per_layer_fwd: int
    ulysses_alltoall_bytes_total_fwd: int
    ulysses_qkv_comm_buffer_bytes: int
    ring_p2p_bytes_per_layer_fwd: int
    ring_p2p_bytes_total_fwd: int
    ring_double_buffer_bytes: int
    allgather_kv_buffer_bytes: int
    contiguous_causal_imbalance: float
    headtail_causal_imbalance: float


@dataclass(frozen=True)
class AllocatorEvent:
    """One synthetic allocation or deallocation operation on ExpandableSegmentPool."""

    op: Literal["alloc", "free", "unmap"]
    tag: str
    size_bytes: int = 0
    stream_id: int = 0
    deferred: bool = False


@dataclass(frozen=True)
class PoolSnapshot:
    """Observable device memory, VMM physical pages, and VA reserve statistics."""

    allocated_bytes: int
    active_bytes: int
    mapped_bytes: int
    free_bytes: int
    unmappable_bytes: int
    pinned_by_sliver_bytes: int
    va_reserved_bytes: int
    oom_reason: Optional[str]


@dataclass(frozen=True)
class HostPinnedConfig:
    """Host pinned allocator and shared-memory sizing settings."""

    shard_sizes_bytes: tuple[int, ...]
    pin_memory_min_bytes: int = 5
    pinned_max_round_threshold_mb: Optional[int] = None
    share_memory: bool = True
    cpu_offloaded_moments_bytes: int = 0
    concurrent_inflight_saves: int = 1
    host_ram_budget_bytes: int = 256 * 1024**3
    shm_budget_bytes: int = 64 * 1024**3


@dataclass(frozen=True)
class HostMemoryAudit:
    """Breakdown of logical, rounded pinned, and /dev/shm host footprint."""

    logical_ckpt_bytes: int
    pinned_ckpt_bytes: int
    rounding_waste_bytes: int
    shm_bytes: int
    total_host_peak_bytes: int
    exceeds_host_ram: bool
    exceeds_shm: bool


@dataclass(frozen=True)
class JointScheduleConfig:
    """Coupled training, GC, allocator, and async checkpoint schedule config."""

    total_steps: int
    save_interval: int
    step_compute_s: float
    staging_s: float
    persist_s: float
    async_mode: Literal["disabled", "async", "async_with_pinned_mem"]
    gc_freq: int
    base_device_bytes: int
    cp_peak_transient_bytes: int
    leaked_cycle_bytes_per_step: int
    page_size_bytes: int
    device_hbm_budget_bytes: int
    ckpt_host_footprint_bytes: int
    host_ram_budget_bytes: int


@dataclass(frozen=True)
class JointScheduleReport:
    """End-to-end wall time, backpressure stalls, and device/host peak metrics."""

    total_wall_s: float
    backpressure_stall_s: float
    drain_s: float
    overlap_ratio: float
    peak_device_mapped_bytes: int
    peak_host_bytes: int
    device_oom: bool
    host_oom: bool


def _require_pos_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_non_neg_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_finite_float(name: str, value: float, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if not positive and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return fval


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round_up(value: int, align: int) -> int:
    return _ceil_div(value, align) * align


def _causal_imbalance_contiguous(seq_len: int, cp_ring: int) -> float:
    if cp_ring == 1:
        return 1.0
    chunk = seq_len // cp_ring
    loads: list[int] = []
    for r in range(cp_ring):
        start = r * chunk
        # Sum of (pos + 1) for pos in [start, start + chunk)
        first_keys = start + 1
        last_keys = start + chunk
        loads.append(chunk * (first_keys + last_keys) // 2)
    return max(loads) / min(loads)


def _causal_imbalance_headtail(seq_len: int, cp_ring: int) -> float:
    if cp_ring == 1:
        return 1.0
    half_chunk = seq_len // (2 * cp_ring)
    num_chunks = 2 * cp_ring
    chunk_loads: list[int] = []
    for idx in range(num_chunks):
        start = idx * half_chunk
        first_keys = start + 1
        last_keys = start + half_chunk
        chunk_loads.append(half_chunk * (first_keys + last_keys) // 2)
    rank_loads = [chunk_loads[r] + chunk_loads[num_chunks - 1 - r] for r in range(cp_ring)]
    return max(rank_loads) / min(rank_loads)


def plan_usp_parallelism(cfg: UspModelConfig) -> UspAnalysisResult:
    """Validate Ulysses x Ring constraints and compute communication and memory metrics."""
    seq_len = _require_pos_int("seq_len", cfg.seq_len)
    batch_size = _require_pos_int("batch_size", cfg.batch_size)
    hidden_dim = _require_pos_int("hidden_dim", cfg.hidden_dim)
    num_q_heads = _require_pos_int("num_q_heads", cfg.num_q_heads)
    num_kv_heads = _require_pos_int("num_kv_heads", cfg.num_kv_heads)
    tp_degree = _require_pos_int("tp_degree", cfg.tp_degree)
    cp_ulysses = _require_pos_int("cp_ulysses", cfg.cp_ulysses)
    cp_ring = _require_pos_int("cp_ring", cfg.cp_ring)
    dtype_bytes = _require_pos_int("dtype_bytes", cfg.dtype_bytes)
    num_layers = _require_pos_int("num_layers", cfg.num_layers)

    if hidden_dim % num_q_heads != 0:
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must be divisible by num_q_heads ({num_q_heads})"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

    cp_degree = cp_ulysses * cp_ring
    if seq_len % cp_degree != 0:
        raise ValueError(f"seq_len ({seq_len}) must be divisible by cp_degree ({cp_degree})")
    if cp_ring > 1 and seq_len % (2 * cp_ring * cp_ulysses) != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be divisible by 2 * cp_ring * cp_ulysses "
            f"({2 * cp_ring * cp_ulysses}) for head-tail load balancing"
        )

    head_shard_degree = tp_degree * cp_ulysses
    if num_q_heads % head_shard_degree != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by tp_degree * cp_ulysses "
            f"({head_shard_degree})"
        )

    # Mirrors torchtitan/config/validation.py:367-379:
    # either n_kv_heads is divisible by TP * CP_u, or it divides TP * CP_u and
    # is divisible by TP so UlyssesInnerAttention replicates each TP-local KV head.
    if num_kv_heads % head_shard_degree == 0:
        kv_repeat_factor = 1
    elif num_kv_heads % tp_degree == 0 and head_shard_degree % num_kv_heads == 0:
        kv_repeat_factor = head_shard_degree // num_kv_heads
    else:
        raise ValueError(
            f"num_kv_heads ({num_kv_heads}) incompatible with tp_degree={tp_degree} "
            f"and cp_ulysses={cp_ulysses}"
        )

    local_seq_len = seq_len // cp_degree
    head_dim = hidden_dim // num_q_heads
    local_q_heads = num_q_heads // tp_degree
    local_kv_heads_eff = (num_kv_heads * kv_repeat_factor) // tp_degree

    q_bytes = batch_size * local_seq_len * local_q_heads * head_dim * dtype_bytes
    kv_bytes_eff = batch_size * local_seq_len * local_kv_heads_eff * head_dim * dtype_bytes
    o_bytes = q_bytes

    if cp_ulysses > 1:
        ulysses_qkv_comm_buffer_bytes = q_bytes + 2 * kv_bytes_eff + o_bytes
        ulysses_alltoall_per_layer = (
            ulysses_qkv_comm_buffer_bytes * (cp_ulysses - 1)
        ) // cp_ulysses
    else:
        ulysses_qkv_comm_buffer_bytes = 0
        ulysses_alltoall_per_layer = 0

    if cp_ring > 1:
        ring_p2p_per_layer = 2 * kv_bytes_eff * (cp_ring - 1)
        ring_double_buffer_bytes = 4 * kv_bytes_eff
        allgather_kv_buffer_bytes = 2 * kv_bytes_eff * cp_ring
    else:
        ring_p2p_per_layer = 0
        ring_double_buffer_bytes = 0
        allgather_kv_buffer_bytes = 0

    return UspAnalysisResult(
        cp_degree=cp_degree,
        local_seq_len=local_seq_len,
        head_dim=head_dim,
        kv_repeat_factor=kv_repeat_factor,
        ulysses_alltoall_bytes_per_layer_fwd=ulysses_alltoall_per_layer,
        ulysses_alltoall_bytes_total_fwd=ulysses_alltoall_per_layer * num_layers,
        ulysses_qkv_comm_buffer_bytes=ulysses_qkv_comm_buffer_bytes,
        ring_p2p_bytes_per_layer_fwd=ring_p2p_per_layer,
        ring_p2p_bytes_total_fwd=ring_p2p_per_layer * num_layers,
        ring_double_buffer_bytes=ring_double_buffer_bytes,
        allgather_kv_buffer_bytes=allgather_kv_buffer_bytes,
        contiguous_causal_imbalance=_causal_imbalance_contiguous(seq_len, cp_ring),
        headtail_causal_imbalance=_causal_imbalance_headtail(seq_len, cp_ring),
    )


@dataclass
class _SimBlock:
    offset: int
    size: int
    state: Literal["free", "allocated", "deferred"]
    tag: Optional[str] = None


class _StreamExpandableSegment:
    """Single-stream VMM expandable segment with page-level map/unmap tracking."""

    def __init__(self, stream_id: int, reserve_bytes: int, page_size_bytes: int) -> None:
        self.stream_id = stream_id
        self.reserve_bytes = reserve_bytes
        self.page_size_bytes = page_size_bytes
        self.num_pages = reserve_bytes // page_size_bytes
        self.mapped_pages: list[bool] = [False] * self.num_pages
        self.blocks: list[_SimBlock] = [_SimBlock(offset=0, size=reserve_bytes, state="free")]

    def _coalesce_free(self) -> None:
        merged: list[_SimBlock] = []
        for blk in self.blocks:
            if merged and merged[-1].state == "free" and blk.state == "free":
                merged[-1].size += blk.size
            else:
                merged.append(blk)
        self.blocks = merged

    def find_lowest_free_index(self, size: int) -> Optional[int]:
        for idx, blk in enumerate(self.blocks):
            if blk.state == "free" and blk.size >= size:
                return idx
        return None

    def pages_needed_for_interval(self, offset: int, size: int) -> list[int]:
        first_page = offset // self.page_size_bytes
        last_page = (offset + size - 1) // self.page_size_bytes
        return [p for p in range(first_page, last_page + 1) if not self.mapped_pages[p]]

    def commit_alloc(self, idx: int, size: int, tag: str) -> None:
        blk = self.blocks[idx]
        first_page = blk.offset // self.page_size_bytes
        last_page = (blk.offset + size - 1) // self.page_size_bytes
        for p in range(first_page, last_page + 1):
            self.mapped_pages[p] = True
        rem = blk.size - size
        alloc_blk = _SimBlock(offset=blk.offset, size=size, state="allocated", tag=tag)
        if rem > 0:
            rem_blk = _SimBlock(offset=blk.offset + size, size=rem, state="free")
            self.blocks[idx : idx + 1] = [alloc_blk, rem_blk]
        else:
            self.blocks[idx] = alloc_blk

    def free_tag(self, tag: str, *, deferred: bool) -> bool:
        for blk in self.blocks:
            if blk.tag == tag and blk.state in ("allocated", "deferred"):
                if deferred:
                    blk.state = "deferred"
                else:
                    blk.state = "free"
                    blk.tag = None
                    self._coalesce_free()
                return True
        return False

    def unmappable_pages(self) -> list[int]:
        """Return indices of mapped pages that have zero overlap with active/deferred blocks."""
        page_busy = [False] * self.num_pages
        for blk in self.blocks:
            if blk.state != "free":
                p0 = blk.offset // self.page_size_bytes
                p1 = (blk.offset + blk.size - 1) // self.page_size_bytes
                for p in range(p0, p1 + 1):
                    page_busy[p] = True
        return [p for p in range(self.num_pages) if self.mapped_pages[p] and not page_busy[p]]

    def unmap_free_pages(self) -> int:
        pages = self.unmappable_pages()
        for p in pages:
            self.mapped_pages[p] = False
        return len(pages) * self.page_size_bytes

    def mapped_bytes(self) -> int:
        return sum(1 for m in self.mapped_pages if m) * self.page_size_bytes

    def allocated_bytes(self) -> int:
        return sum(b.size for b in self.blocks if b.state == "allocated")

    def active_bytes(self) -> int:
        return sum(b.size for b in self.blocks if b.state in ("allocated", "deferred"))


def simulate_expandable_pool(
    events: tuple[AllocatorEvent, ...],
    *,
    page_size_bytes: int = 20 * 1024 * 1024,
    stream_reserve_bytes: int = 80 * 1024 * 1024,
    total_va_budget_bytes: int = 256 * 1024 * 1024,
    physical_hbm_budget_bytes: int = 128 * 1024 * 1024,
) -> PoolSnapshot:
    """Simulate VMM page mapping, sliver pinning, multi-stream VA reserve, and unmap."""
    _require_pos_int("page_size_bytes", page_size_bytes)
    _require_pos_int("stream_reserve_bytes", stream_reserve_bytes)
    _require_pos_int("total_va_budget_bytes", total_va_budget_bytes)
    _require_pos_int("physical_hbm_budget_bytes", physical_hbm_budget_bytes)
    if stream_reserve_bytes % page_size_bytes != 0:
        raise ValueError(
            f"stream_reserve_bytes ({stream_reserve_bytes}) must be a multiple of "
            f"page_size_bytes ({page_size_bytes})"
        )

    segments: dict[int, _StreamExpandableSegment] = {}
    live_tags: dict[str, int] = {}
    oom_reason: Optional[str] = None

    def total_mapped() -> int:
        return sum(seg.mapped_bytes() for seg in segments.values())

    def snapshot() -> PoolSnapshot:
        allocated = sum(seg.allocated_bytes() for seg in segments.values())
        active = sum(seg.active_bytes() for seg in segments.values())
        mapped = total_mapped()
        unmappable = sum(len(seg.unmappable_pages()) * page_size_bytes for seg in segments.values())
        free = mapped - active
        pinned_by_sliver = mapped - active - unmappable
        va_reserved = len(segments) * stream_reserve_bytes
        return PoolSnapshot(
            allocated_bytes=allocated,
            active_bytes=active,
            mapped_bytes=mapped,
            free_bytes=free,
            unmappable_bytes=unmappable,
            pinned_by_sliver_bytes=pinned_by_sliver,
            va_reserved_bytes=va_reserved,
            oom_reason=oom_reason,
        )

    for ev in events:
        if ev.op == "alloc":
            _require_pos_int("size_bytes", ev.size_bytes)
            _require_non_neg_int("stream_id", ev.stream_id)
            if not ev.tag:
                raise ValueError("AllocatorEvent tag must be non-empty for alloc")
            if ev.tag in live_tags:
                raise ValueError(f"Duplicate live allocation tag {ev.tag!r}")

            if ev.size_bytes > stream_reserve_bytes:
                oom_reason = "exceeds_stream_reserve"
                return snapshot()

            created_new_segment = False
            if ev.stream_id not in segments:
                next_va = (len(segments) + 1) * stream_reserve_bytes
                if next_va > total_va_budget_bytes:
                    oom_reason = "va_exhausted"
                    return snapshot()
                segments[ev.stream_id] = _StreamExpandableSegment(
                    ev.stream_id, stream_reserve_bytes, page_size_bytes
                )
                created_new_segment = True

            seg = segments[ev.stream_id]
            idx = seg.find_lowest_free_index(ev.size_bytes)
            if idx is None:
                oom_reason = "stream_va_fragmented_or_full"
                return snapshot()

            blk = seg.blocks[idx]
            need_pages = seg.pages_needed_for_interval(blk.offset, ev.size_bytes)
            need_bytes = len(need_pages) * page_size_bytes
            if total_mapped() + need_bytes > physical_hbm_budget_bytes:
                # Reclaim all unmappable pages across streams (matches PyTorch OOM retry).
                for other_seg in segments.values():
                    other_seg.unmap_free_pages()
                need_pages = seg.pages_needed_for_interval(blk.offset, ev.size_bytes)
                need_bytes = len(need_pages) * page_size_bytes
                if total_mapped() + need_bytes > physical_hbm_budget_bytes:
                    if created_new_segment:
                        del segments[ev.stream_id]
                    oom_reason = "physical_hbm_oom"
                    return snapshot()

            seg.commit_alloc(idx, ev.size_bytes, ev.tag)
            live_tags[ev.tag] = ev.stream_id

        elif ev.op == "free":
            if ev.tag not in live_tags:
                raise ValueError(f"Cannot free unknown or already freed tag {ev.tag!r}")
            stream_id = live_tags[ev.tag]
            segments[stream_id].free_tag(ev.tag, deferred=ev.deferred)
            if not ev.deferred:
                del live_tags[ev.tag]

        elif ev.op == "unmap":
            for seg in segments.values():
                seg.unmap_free_pages()

        else:
            raise ValueError(f"Unsupported AllocatorEvent op: {ev.op!r}")

    return snapshot()


def _next_power_of_two(n: int) -> int:
    if n <= 0:
        return 0
    if n == 1:
        return 1
    return 1 << (n - 1).bit_length()


def analyze_host_pinned_memory(cfg: HostPinnedConfig) -> HostMemoryAudit:
    """Compute pinned power-of-two rounding waste, /dev/shm footprint, and host limits."""
    pin_min = _require_non_neg_int("pin_memory_min_bytes", cfg.pin_memory_min_bytes)
    moments = _require_non_neg_int("cpu_offloaded_moments_bytes", cfg.cpu_offloaded_moments_bytes)
    inflight = _require_pos_int("concurrent_inflight_saves", cfg.concurrent_inflight_saves)
    host_budget = _require_pos_int("host_ram_budget_bytes", cfg.host_ram_budget_bytes)
    shm_budget = _require_pos_int("shm_budget_bytes", cfg.shm_budget_bytes)

    threshold_bytes: Optional[int] = None
    if cfg.pinned_max_round_threshold_mb is not None:
        thresh_mb = _require_non_neg_int(
            "pinned_max_round_threshold_mb", cfg.pinned_max_round_threshold_mb
        )
        threshold_bytes = thresh_mb * 1024 * 1024

    logical_total = 0
    pinned_total = 0
    logical_pinned_eligible = 0
    for idx, sz in enumerate(cfg.shard_sizes_bytes):
        _require_non_neg_int(f"shard_sizes_bytes[{idx}]", sz)
        logical_total += sz
        if sz == 0 or sz < pin_min:
            # 0-byte or below pin_memory_min_bytes: not pinned.
            continue
        logical_pinned_eligible += sz
        if threshold_bytes is None or sz <= threshold_bytes:
            pinned_total += _next_power_of_two(sz)
        else:
            pinned_total += sz

    rounding_waste = pinned_total - logical_pinned_eligible
    pageable_small = logical_total - logical_pinned_eligible
    per_save_host_bytes = pinned_total + pageable_small

    shm_bytes = (pinned_total if cfg.share_memory else 0) * inflight
    total_host_peak = moments + per_save_host_bytes * inflight

    return HostMemoryAudit(
        logical_ckpt_bytes=logical_total,
        pinned_ckpt_bytes=pinned_total,
        rounding_waste_bytes=rounding_waste,
        shm_bytes=shm_bytes,
        total_host_peak_bytes=total_host_peak,
        exceeds_host_ram=total_host_peak > host_budget,
        exceeds_shm=shm_bytes > shm_budget,
    )


def simulate_joint_cp_ckpt_schedule(cfg: JointScheduleConfig) -> JointScheduleReport:
    """Simulate coupled GC, expandable page retention, async staging, and backpressure."""
    total_steps = _require_pos_int("total_steps", cfg.total_steps)
    save_interval = _require_pos_int("save_interval", cfg.save_interval)
    gc_freq = _require_pos_int("gc_freq", cfg.gc_freq)
    step_compute_s = _require_finite_float("step_compute_s", cfg.step_compute_s, positive=True)
    staging_s = _require_finite_float("staging_s", cfg.staging_s, positive=False)
    persist_s = _require_finite_float("persist_s", cfg.persist_s, positive=False)
    base_dev = _require_non_neg_int("base_device_bytes", cfg.base_device_bytes)
    cp_peak = _require_non_neg_int("cp_peak_transient_bytes", cfg.cp_peak_transient_bytes)
    leak_per_step = _require_non_neg_int(
        "leaked_cycle_bytes_per_step", cfg.leaked_cycle_bytes_per_step
    )
    page_size = _require_pos_int("page_size_bytes", cfg.page_size_bytes)
    dev_budget = _require_pos_int("device_hbm_budget_bytes", cfg.device_hbm_budget_bytes)
    ckpt_host = _require_non_neg_int("ckpt_host_footprint_bytes", cfg.ckpt_host_footprint_bytes)
    host_budget = _require_pos_int("host_ram_budget_bytes", cfg.host_ram_budget_bytes)

    if cfg.async_mode not in ("disabled", "async", "async_with_pinned_mem"):
        raise ValueError(f"Unsupported async_mode: {cfg.async_mode!r}")

    t_now = 0.0
    backpressure_stall = 0.0
    inflight_staging_end = 0.0
    inflight_persist_end = 0.0
    leaked_bytes = 0
    peak_device_mapped = 0
    peak_host = 0
    save_count = 0

    for step in range(1, total_steps + 1):
        # Before optimizer/compute mutates states in async_with_pinned_mem,
        # if previous staging still reads live buffers past step compute window,
        # wait only for any remaining staging barrier before next overwrite.
        if cfg.async_mode == "async_with_pinned_mem" and inflight_staging_end > t_now:
            # Staging overlaps with non-mutating forward/backward compute; wait before
            # optimizer update if staging exceeds compute time.
            compute_end = t_now + step_compute_s
            if inflight_staging_end > compute_end:
                wait_s = inflight_staging_end - compute_end
                backpressure_stall += wait_s
                t_now = inflight_staging_end - step_compute_s

        leaked_bytes += leak_per_step
        step_mapped = _round_up(base_dev + cp_peak + leaked_bytes, page_size)
        peak_device_mapped = max(peak_device_mapped, step_mapped)

        t_now += step_compute_s

        # Periodic GarbageCollector.run(step)
        if step > 1 and step % gc_freq == 0:
            leaked_bytes = 0

        is_last = step == total_steps
        should_save = (step % save_interval == 0) or is_last
        if not should_save:
            continue

        save_count += 1
        # Wait for prior in-flight checkpoint before starting new save (maybe_wait_for_saving).
        if inflight_persist_end > t_now:
            stall = inflight_persist_end - t_now
            backpressure_stall += stall
            t_now = inflight_persist_end

        if is_last:
            # Final step saves synchronously (matches TorchTitan _save_last_step).
            leaked_bytes = 0
            peak_host = max(peak_host, ckpt_host)
            t_now += staging_s + persist_s
            inflight_staging_end = t_now
            inflight_persist_end = t_now
        elif cfg.async_mode == "disabled":
            leaked_bytes = 0
            peak_host = max(peak_host, ckpt_host)
            t_now += staging_s + persist_s
            inflight_staging_end = t_now
            inflight_persist_end = t_now
        elif cfg.async_mode == "async":
            # Matches TorchTitan dcp.py:477-484: GC before and after async_save,
            # staging executes synchronously on caller before background persist.
            leaked_bytes = 0
            peak_host = max(peak_host, ckpt_host)
            t_now += staging_s
            inflight_staging_end = t_now
            inflight_persist_end = t_now + persist_s
        else:
            # async_with_pinned_mem: TorchTitan dcp.py:447 collects GC before staging,
            # staging overlaps on staging_stream, persist starts after staging finishes.
            leaked_bytes = 0
            peak_host = max(peak_host, ckpt_host)
            inflight_staging_end = t_now + staging_s
            inflight_persist_end = inflight_staging_end + persist_s

    drain_s = max(0.0, inflight_persist_end - t_now)
    total_wall = max(t_now, inflight_persist_end)
    sync_baseline = total_steps * step_compute_s + save_count * (staging_s + persist_s)
    total_ckpt_work = save_count * (staging_s + persist_s)
    saved_time = max(0.0, sync_baseline - total_wall)
    overlap_ratio = (saved_time / total_ckpt_work) if total_ckpt_work > 0.0 else 0.0

    return JointScheduleReport(
        total_wall_s=total_wall,
        backpressure_stall_s=backpressure_stall,
        drain_s=drain_s,
        overlap_ratio=overlap_ratio,
        peak_device_mapped_bytes=peak_device_mapped,
        peak_host_bytes=peak_host,
        device_oom=peak_device_mapped > dev_budget,
        host_oom=peak_host > host_budget,
    )
