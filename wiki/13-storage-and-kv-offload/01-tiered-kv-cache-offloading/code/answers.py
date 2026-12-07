"""Reference implementations for Section 13.01 CPU exercises."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from collections.abc import Sequence

import torch

from exercises import (
    CacheAdmitResult,
    CacheLookupResult,
    EvictionAwareConfig,
    LazyOffloadStepEvent,
    OffloadPolicyComparison,
    OffloadVsRecomputeReport,
    PrefillAndTransferSpec,
)


def _validate_block_ids(block_ids: Sequence[int], num_blocks: int) -> list[int]:
    """Validate non-empty unique physical block IDs within [0, num_blocks)."""
    ids = list(block_ids)
    if not ids:
        raise ValueError("block_ids must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError("block_ids must be unique within a single chunk")
    for bid in ids:
        if bid < 0 or bid >= num_blocks:
            raise ValueError(f"block_id {bid} out of bounds [0, {num_blocks})")
    return ids


def pack_paged_kv_to_2ltd_chunk(
    paged_kv: torch.Tensor,
    block_ids: Sequence[int],
    block_size: int,
    chunk_size: int,
) -> torch.Tensor:
    """Pack scattered engine paged KV blocks into a contiguous 2LTD chunk.

    Args:
        paged_kv: Tensor of shape ``[NB, 2, NL, BS, NH_kv, HS]``.
        block_ids: Physical block IDs covering one ``chunk_size``-token chunk.
        block_size: Tokens per engine page (``BS``).
        chunk_size: Tokens per LMCache chunk (positive multiple of ``block_size``).

    Returns:
        Contiguous tensor of shape ``[2, NL, chunk_size, NH_kv * HS]``.
    """
    if paged_kv.ndim != 6:
        raise ValueError(
            f"paged_kv must be 6D [NB, 2, NL, BS, NH_kv, HS], got ndim={paged_kv.ndim}"
        )
    num_blocks, kv_dim, num_layers, bs, num_kv_heads, head_dim = paged_kv.shape
    if kv_dim != 2:
        raise ValueError(f"paged_kv dim 1 (K/V) must be 2, got {kv_dim}")
    if block_size <= 0 or bs != block_size:
        raise ValueError(f"block_size mismatch: expected {bs}, got {block_size}")
    if chunk_size <= 0 or chunk_size % block_size != 0:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be a multiple of block_size ({block_size})"
        )
    expected_blocks = chunk_size // block_size
    ids = _validate_block_ids(block_ids, num_blocks)
    if len(ids) != expected_blocks:
        raise ValueError(
            f"Expected {expected_blocks} block_ids for chunk={chunk_size}, "
            f"got {len(ids)}"
        )

    idx_tensor = torch.tensor(ids, dtype=torch.long, device=paged_kv.device)
    selected = paged_kv.index_select(0, idx_tensor)
    reordered = selected.permute(1, 2, 0, 3, 4, 5).contiguous()
    return reordered.view(2, num_layers, chunk_size, num_kv_heads * head_dim)


def unpack_2ltd_chunk_to_paged_kv(
    chunk_2ltd: torch.Tensor,
    dst_paged_kv: torch.Tensor,
    block_ids: Sequence[int],
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Unpack a contiguous 2LTD chunk back into scattered engine paged KV blocks."""
    if chunk_2ltd.ndim != 4:
        raise ValueError(
            f"chunk_2ltd must be 4D [2, NL, T, D], got ndim={chunk_2ltd.ndim}"
        )
    if dst_paged_kv.ndim != 6:
        raise ValueError(
            f"dst_paged_kv must be 6D [NB, 2, NL, BS, NH_kv, HS], "
            f"got ndim={dst_paged_kv.ndim}"
        )
    if block_size <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("block_size, num_kv_heads, and head_dim must be positive")
    if chunk_2ltd.dtype != dst_paged_kv.dtype:
        raise ValueError("dtype mismatch between chunk_2ltd and dst_paged_kv")
    if chunk_2ltd.device != dst_paged_kv.device:
        raise ValueError("device mismatch between chunk_2ltd and dst_paged_kv")

    kv_dim, num_layers, chunk_size, hidden_kv = chunk_2ltd.shape
    num_blocks, dst_kv, dst_layers, dst_bs, dst_heads, dst_hs = dst_paged_kv.shape
    if (kv_dim, num_layers, hidden_kv) != (2, dst_layers, num_kv_heads * head_dim):
        raise ValueError("chunk_2ltd dimensions do not match dst_paged_kv layout")
    if (dst_kv, dst_bs, dst_heads, dst_hs) != (2, block_size, num_kv_heads, head_dim):
        raise ValueError("dst_paged_kv shape mismatch for block/head configuration")
    if chunk_size <= 0 or chunk_size % block_size != 0:
        raise ValueError("chunk_size must be a positive multiple of block_size")

    expected_blocks = chunk_size // block_size
    ids = _validate_block_ids(block_ids, num_blocks)
    if len(ids) != expected_blocks:
        raise ValueError(f"Expected {expected_blocks} block_ids, got {len(ids)}")

    unpacked = (
        chunk_2ltd.contiguous()
        .view(2, num_layers, expected_blocks, block_size, num_kv_heads, head_dim)
        .permute(2, 0, 1, 3, 4, 5)
    )
    idx_tensor = torch.tensor(ids, dtype=torch.long, device=dst_paged_kv.device)
    dst_paged_kv.index_copy_(0, idx_tensor, unpacked)
    return dst_paged_kv


def compute_rolling_chunk_hashes(
    token_ids: Sequence[int],
    chunk_size: int,
    prefix_seed: bytes = b"lmcache-v1-seed",
) -> list[bytes]:
    """Compute deterministic rolling prefix hashes over complete token chunks.

    Matches LMCache ``TokenHasher.compute_chunk_hashes`` semantics:
    1. Only complete ``chunk_size`` blocks are hashed; trailing partial tokens
       are ignored.
    2. Each chunk's hash chains the previous chunk's digest, so modifying or
       truncating any earlier token invalidates all subsequent chunk keys.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not prefix_seed:
        raise ValueError("prefix_seed must not be empty")

    num_complete = len(token_ids) - (len(token_ids) % chunk_size)
    prev_digest = hashlib.blake2b(prefix_seed, digest_size=16).digest()
    packer = struct.Struct(f">{chunk_size}q")
    hashes: list[bytes] = []
    for start in range(0, num_complete, chunk_size):
        chunk = token_ids[start : start + chunk_size]
        hasher = hashlib.blake2b(prev_digest, digest_size=16)
        hasher.update(packer.pack(*chunk))
        prev_digest = hasher.digest()
        hashes.append(prev_digest)
    return hashes


class PrefixPreservingTieredCache:
    """Two-tier (L1 DRAM + L2 NVMe) prefix-preserving LRU cache with read pinning."""

    def __init__(self, l1_capacity: int, l2_capacity: int) -> None:
        if l1_capacity <= 0:
            raise ValueError(f"l1_capacity must be positive, got {l1_capacity}")
        if l2_capacity < 0:
            raise ValueError(f"l2_capacity must be non-negative, got {l2_capacity}")
        self.l1_capacity = l1_capacity
        self.l2_capacity = l2_capacity
        self._l1: OrderedDict[bytes, int] = OrderedDict()
        self._l2: OrderedDict[bytes, None] = OrderedDict()

    def _evict_one_from_l1(
        self, protected: frozenset[bytes] = frozenset()
    ) -> tuple[bytes | None, int]:
        """Evict oldest unpinned and unprotected key from L1."""
        for key, pins in self._l1.items():
            if pins == 0 and key not in protected:
                del self._l1[key]
                l2_evicted = self._insert_l2(key)
                return key, l2_evicted
        return None, 0

    def _insert_l2(self, key: bytes) -> int:
        """Insert one demoted key into L2 (tail = MRU), evicting L2 LRU if needed."""
        if self.l2_capacity == 0:
            return 0
        if key in self._l2:
            self._l2.move_to_end(key)
            return 0
        evicted = 0
        while len(self._l2) >= self.l2_capacity:
            self._l2.popitem(last=False)
            evicted += 1
        self._l2[key] = None
        return evicted

    def _insert_l1(
        self,
        key: bytes,
        *,
        pin: bool = False,
        protected: frozenset[bytes] = frozenset(),
    ) -> tuple[bool, int, int]:
        """Insert or refresh a key at L1 MRU tail, clearing any stale L2 residency."""
        if key in self._l1:
            if pin:
                self._l1[key] += 1
            self._l1.move_to_end(key)
            self._l2.pop(key, None)
            return True, 0, 0
        demoted = 0
        evicted_l2 = 0
        while len(self._l1) >= self.l1_capacity:
            victim, l2_ev = self._evict_one_from_l1(protected)
            if victim is None:
                return False, demoted, evicted_l2
            demoted += 1
            evicted_l2 += l2_ev
        self._l2.pop(key, None)
        self._l1[key] = 1 if pin else 0
        return True, demoted, evicted_l2

    def admit(self, keys: Sequence[bytes]) -> CacheAdmitResult:
        """Admit prefix-ordered keys into L1 in reverse order to preserve prefixes."""
        if len(set(keys)) != len(keys):
            raise ValueError("keys must be unique within a single admit call")
        admitted = 0
        demoted = 0
        evicted_l2 = 0
        skipped_pins = 0
        for key in reversed(keys):
            ok, d_count, e_count = self._insert_l1(key, pin=False)
            demoted += d_count
            evicted_l2 += e_count
            if ok:
                admitted += 1
            else:
                skipped_pins += 1
        return CacheAdmitResult(
            admitted_chunks=admitted,
            demoted_to_l2=demoted,
            evicted_from_l2=evicted_l2,
            skipped_due_to_pins=skipped_pins,
        )

    def lookup_prefix(
        self,
        keys: Sequence[bytes],
        *,
        pin_in_l1: bool = False,
        promote_l2: bool = True,
    ) -> CacheLookupResult:
        """Look up longest contiguous prefix hit across L1 and L2."""
        if len(set(keys)) != len(keys):
            raise ValueError("keys must be unique within a prefix lookup")
        hit_keys: list[bytes] = []
        l1_hits = 0
        l2_hits = 0
        for key in keys:
            if key in self._l1:
                l1_hits += 1
                hit_keys.append(key)
            elif key in self._l2:
                l2_hits += 1
                hit_keys.append(key)
            else:
                break

        protected = frozenset(hit_keys)
        for key in hit_keys:
            if key in self._l1 and pin_in_l1:
                self._l1[key] += 1

        promoted = 0
        for key in hit_keys:
            if key in self._l1:
                continue
            if promote_l2:
                ok, _, _ = self._insert_l1(key, pin=pin_in_l1, protected=protected)
                if ok:
                    promoted += 1
                else:
                    self._l2.move_to_end(key)
            else:
                self._l2.move_to_end(key)

        for key in reversed(hit_keys):
            if key in self._l1:
                self._l1.move_to_end(key)

        return CacheLookupResult(
            hit_chunks=len(hit_keys),
            l1_hit_chunks=l1_hits,
            l2_hit_chunks=l2_hits,
            promoted_chunks=promoted,
        )

    def unpin(self, keys: Sequence[bytes]) -> None:
        """Release one read pin per key in L1."""
        for key in keys:
            if key not in self._l1:
                raise KeyError("Cannot unpin key that is not resident in L1")
            if self._l1[key] <= 0:
                raise ValueError("Cannot unpin key with pin_count == 0")
            self._l1[key] -= 1

    def pinned_keys(self) -> list[bytes]:
        """Return keys currently holding at least one L1 read pin."""
        return [key for key, pins in self._l1.items() if pins > 0]

    def l1_keys(self) -> list[bytes]:
        """Return L1 keys ordered from oldest (LRU head) to newest (MRU tail)."""
        return list(self._l1.keys())

    def l2_keys(self) -> list[bytes]:
        """Return L2 keys ordered from oldest (LRU head) to newest (MRU tail)."""
        return list(self._l2.keys())


def _per_layer_prefill_flops(
    prefix_tokens: int,
    suffix_tokens: int,
    spec: PrefillAndTransferSpec,
) -> float:
    """Compute one Transformer layer's causal Prefill FLOPs for suffix tokens."""
    if suffix_tokens <= 0:
        return 0.0
    q_dim = spec.num_q_heads * spec.head_dim
    kv_dim = spec.num_kv_heads * spec.head_dim

    proj_flops = 4.0 * suffix_tokens * spec.hidden_size * (q_dim + kv_dim)
    mlp_flops = (
        2.0
        * spec.mlp_matrices
        * suffix_tokens
        * spec.hidden_size
        * spec.intermediate_size
    )
    attended_pairs = float(suffix_tokens) * float(prefix_tokens) + 0.5 * float(
        suffix_tokens
    ) * float(suffix_tokens + 1)
    attn_flops = 4.0 * attended_pairs * q_dim
    return proj_flops + mlp_flops + attn_flops


def _kv_bytes_for_tokens(tokens: int, spec: PrefillAndTransferSpec) -> int:
    """Return total KV Cache byte size across all layers for ``tokens`` tokens."""
    return (
        2
        * spec.num_layers
        * tokens
        * spec.num_kv_heads
        * spec.head_dim
        * spec.bytes_per_elem
    )


def _compute_transfer_timing(
    kv_bytes: int,
    spec: PrefillAndTransferSpec,
    transfer_granularity_bytes: int | None,
) -> tuple[int, int, float, float]:
    """Return (num_transfers, unit_bytes, effective_bw_bps, total_load_s)."""
    if transfer_granularity_bytes is None:
        unit_bytes = _kv_bytes_for_tokens(spec.chunk_tokens, spec)
    else:
        if transfer_granularity_bytes <= 0:
            raise ValueError("transfer_granularity_bytes must be positive")
        unit_bytes = transfer_granularity_bytes

    if kv_bytes == 0:
        return 0, unit_bytes, spec.link_bandwidth_bps, 0.0

    num_transfers = math.ceil(kv_bytes / unit_bytes)
    per_unit_s = spec.io_launch_latency_s + unit_bytes / spec.link_bandwidth_bps
    effective_bw = unit_bytes / per_unit_s
    total_load_s = (
        num_transfers * spec.io_launch_latency_s + kv_bytes / spec.link_bandwidth_bps
    )
    return num_transfers, unit_bytes, effective_bw, total_load_s


def analyze_offload_vs_recompute(
    prefix_tokens: int,
    suffix_tokens: int,
    spec: PrefillAndTransferSpec,
    *,
    transfer_granularity_bytes: int | None = None,
) -> OffloadVsRecomputeReport:
    """Compare full recompute vs blocking KV load vs layer-wise pipelined KV load."""
    if prefix_tokens < 0 or suffix_tokens < 0 or (prefix_tokens + suffix_tokens) == 0:
        raise ValueError(
            "prefix_tokens and suffix_tokens must be non-negative with positive sum"
        )

    effective_compute_flops = spec.gpu_peak_flops * spec.prefill_mfu
    total_tokens = prefix_tokens + suffix_tokens
    full_layer_flops = _per_layer_prefill_flops(0, total_tokens, spec)
    recompute_time_s = (
        spec.num_layers * full_layer_flops / effective_compute_flops
        + spec.kernel_overhead_s
    )

    kv_bytes = _kv_bytes_for_tokens(prefix_tokens, spec)
    num_transfers, unit_bytes, effective_bw, total_load_s = _compute_transfer_timing(
        kv_bytes, spec, transfer_granularity_bytes
    )

    suffix_layer_flops = _per_layer_prefill_flops(prefix_tokens, suffix_tokens, spec)
    suffix_layer_s = suffix_layer_flops / effective_compute_flops
    overhead_s = spec.kernel_overhead_s if suffix_tokens > 0 else 0.0
    blocking_load_time_s = total_load_s + spec.num_layers * suffix_layer_s + overhead_s

    per_layer_load_s = total_load_s / spec.num_layers
    layerwise_time_s = (
        per_layer_load_s
        + (spec.num_layers - 1) * max(suffix_layer_s, per_layer_load_s)
        + suffix_layer_s
        + overhead_s
    )

    return OffloadVsRecomputeReport(
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        kv_bytes=kv_bytes,
        num_transfers=num_transfers,
        transfer_unit_bytes=unit_bytes,
        effective_bandwidth_bps=effective_bw,
        recompute_time_s=recompute_time_s,
        blocking_load_time_s=blocking_load_time_s,
        layerwise_load_time_s=layerwise_time_s,
        should_load_blocking=blocking_load_time_s < recompute_time_s,
        should_load_layerwise=layerwise_time_s < recompute_time_s,
    )


def find_crossover_seq_len(
    spec: PrefillAndTransferSpec,
    *,
    min_tokens: int = 256,
    max_tokens: int = 1_048_576,
    step_tokens: int = 256,
    layerwise: bool = False,
    transfer_granularity_bytes: int | None = None,
) -> int | None:
    """Find min cached prefix length where KV load beats recomputing (0 suffix)."""
    if min_tokens <= 0 or max_tokens < min_tokens or step_tokens <= 0:
        raise ValueError("Invalid token range or step_tokens")
    for n_tokens in range(min_tokens, max_tokens + 1, step_tokens):
        report = analyze_offload_vs_recompute(
            n_tokens,
            0,
            spec,
            transfer_granularity_bytes=transfer_granularity_bytes,
        )
        beats = (
            report.should_load_layerwise if layerwise else report.should_load_blocking
        )
        if beats:
            return n_tokens
    return None


def _drain_lazy_candidates(
    free_queue: OrderedDict[int, None],
    pending_lazy: dict[int, int],
    lazy_resident: set[int],
    step_idx: int,
    danger_depth: int,
    config: EvictionAwareConfig,
) -> int:
    """Drain due blocks from pending_lazy in danger/overdue priority order."""
    pos_map = {bid: rank for rank, bid in enumerate(free_queue)}
    candidates: list[tuple[tuple[int, int, int], int]] = []
    for bid, admitted_step in pending_lazy.items():
        rank = pos_map.get(bid)
        if rank is None:
            continue
        if rank < danger_depth:
            candidates.append(((0, rank, bid), bid))
        elif (
            config.max_deferral_steps > 0
            and (step_idx - admitted_step) >= config.max_deferral_steps
        ):
            candidates.append(((1, admitted_step, bid), bid))

    candidates.sort(key=lambda item: item[0])
    drained = 0
    for _, bid in candidates[: config.max_drain_per_step]:
        del pending_lazy[bid]
        lazy_resident.add(bid)
        drained += 1
    return drained


def simulate_lazy_offload_vs_eager(
    initial_free_queue: Sequence[int],
    events: Sequence[LazyOffloadStepEvent],
    block_bytes: int,
    config: EvictionAwareConfig,
) -> OffloadPolicyComparison:
    """Compare eager offload vs eviction-aware lazy offload over a GPU BlockPool.

    Physical block IDs may be recycled after eviction: eviction removes a block
    from both the GPU free queue and ``lazy_resident``, and each re-computation or
    drained offload increments the corresponding offload counter.
    """
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")

    free_queue: OrderedDict[int, None] = OrderedDict.fromkeys(initial_free_queue)
    if len(free_queue) != len(initial_free_queue):
        raise ValueError("initial_free_queue contains duplicate block IDs")

    pending_lazy: dict[int, int] = {}
    lazy_resident: set[int] = set()
    eager_count = 0
    lazy_count = 0
    dropped_evicted = 0
    reused_before_offload = 0
    ema_consumption = 0.0

    for step_idx, event in enumerate(events):
        if event.new_allocations < 0:
            raise ValueError("new_allocations must be non-negative")

        for _ in range(event.new_allocations):
            if not free_queue:
                raise ValueError("GPU free_queue exhausted during simulation")
            evicted_bid, _ = free_queue.popitem(last=False)
            lazy_resident.discard(evicted_bid)
            if evicted_bid in pending_lazy:
                del pending_lazy[evicted_bid]
                dropped_evicted += 1

        for bid in event.reused_block_ids:
            if bid in free_queue:
                free_queue.move_to_end(bid)
                if bid in pending_lazy:
                    reused_before_offload += 1

        for bid in event.new_computed_block_ids:
            free_queue[bid] = None
            free_queue.move_to_end(bid)
            eager_count += 1
            if bid not in lazy_resident:
                pending_lazy[bid] = step_idx

        ema_consumption = (
            float(event.new_allocations)
            if step_idx == 0
            else config.ema_alpha * event.new_allocations
            + (1.0 - config.ema_alpha) * ema_consumption
        )
        danger_depth = int(math.ceil(config.horizon_steps * ema_consumption))
        lazy_count += _drain_lazy_candidates(
            free_queue, pending_lazy, lazy_resident, step_idx, danger_depth, config
        )

    eager_bytes = eager_count * block_bytes
    lazy_bytes = lazy_count * block_bytes
    reduction = (eager_bytes - lazy_bytes) / eager_bytes if eager_bytes > 0 else 0.0

    return OffloadPolicyComparison(
        block_bytes=block_bytes,
        eager_offloaded_blocks=eager_count,
        eager_offloaded_bytes=eager_bytes,
        lazy_offloaded_blocks=lazy_count,
        lazy_offloaded_bytes=lazy_bytes,
        lazy_dropped_evicted=dropped_evicted,
        lazy_reused_before_offload=reused_before_offload,
        d2h_traffic_reduction_ratio=reduction,
    )
