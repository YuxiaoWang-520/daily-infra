"""Reference implementations for Section 13.02 distributed KV pool exercises."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from exercises import (
    ClusterRequest,
    ClusterRoutingConfig,
    ClusterRoutingMetrics,
    FetchPolicy,
    NodeSnapshot,
    PrefetchPlanResult,
    ProtocolType,
    ReadCompletionResult,
    ReplicaCandidate,
    ReplicationDecision,
    RoutingStrategy,
    SpilloverSummary,
)

_FNV1A_64_OFFSET = 1469598103934665603
_FNV1A_64_PRIME = 1099511628211
_UINT64_MASK = (1 << 64) - 1
_CTRL_RTT_MS = 0.3
_MS_PER_S = 1000.0
_PROTOCOL_SCORES: dict[str, int] = {"rdma": 0, "tcp": 1}


def _validate_positive_int(value: int, name: str) -> None:
    """Ensure ``value`` is a strict positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative_int(value: int, name: str) -> None:
    """Ensure ``value`` is a strict non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_finite_positive(value: float, name: str) -> None:
    """Ensure ``value`` is a finite positive number."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")


def _validate_finite_non_negative(value: float, name: str) -> None:
    """Ensure ``value`` is a finite non-negative number."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")


def plan_distributed_prefetch(
    chunk_keys: Sequence[str],
    local_l1_keys: set[str],
    peer_hits: Mapping[int, set[str]],
    policy: FetchPolicy = "prefix",
) -> PrefetchPlanResult:
    """Plan L1-first, single-source retrieval across local L1 and peers."""
    if policy not in ("prefix", "full"):
        raise ValueError(f"Unsupported fetching policy: {policy!r}")
    if not chunk_keys:
        return PrefetchPlanResult(
            l1_keys=(),
            peer_assignments={},
            hit_chunks=0,
            missed_chunks=(),
        )

    all_available = set(local_l1_keys)
    for hit_set in peer_hits.values():
        all_available.update(hit_set)

    needed_keys: list[str] = []
    if policy == "prefix":
        for key in chunk_keys:
            if key not in all_available:
                break
            needed_keys.append(key)
    else:
        needed_keys = [key for key in chunk_keys if key in all_available]

    needed_set = set(needed_keys)
    l1_planned = tuple(key for key in needed_keys if key in local_l1_keys)
    remaining = needed_set - set(l1_planned)

    peer_assignments: dict[int, tuple[str, ...]] = {}
    for peer_id in sorted(peer_hits):
        peer_set = peer_hits[peer_id]
        picked = tuple(
            key for key in needed_keys if key in remaining and key in peer_set
        )
        if picked:
            peer_assignments[peer_id] = picked
            remaining -= set(picked)

    missed = tuple(key for key in chunk_keys if key not in needed_set)
    return PrefetchPlanResult(
        l1_keys=l1_planned,
        peer_assignments=peer_assignments,
        hit_chunks=len(needed_keys),
        missed_chunks=missed,
    )


@dataclass
class _ResidentEntry:
    size_bytes: int
    lease_expires_at: float = 0.0
    quarantined: bool = False


class LeaseProtectedPeerPool:
    """Simulate a peer DRAM cache with monotonic leases and DMA quarantine."""

    def __init__(self, capacity_bytes: int) -> None:
        """Initialize a bounded peer DRAM pool."""
        _validate_positive_int(capacity_bytes, "capacity_bytes")
        self._capacity_bytes = capacity_bytes
        self._entries: OrderedDict[str, _ResidentEntry] = OrderedDict()
        self._used_bytes = 0
        self._quarantined_bytes = 0

    @property
    def used_bytes(self) -> int:
        """Return total resident bytes including quarantined buffers."""
        return self._used_bytes

    @property
    def quarantined_bytes(self) -> int:
        """Return bytes permanently pinned due to timeout or undrained DMA."""
        return self._quarantined_bytes

    def put_local(self, key: str, size_bytes: int, now_s: float) -> bool:
        """Insert or refresh an object, evicting unleased LRU entries if needed."""
        _validate_positive_int(size_bytes, "size_bytes")
        _validate_finite_non_negative(now_s, "now_s")
        if size_bytes > self._capacity_bytes - self._quarantined_bytes:
            return False

        existing = self._entries.get(key)
        if existing is not None:
            if existing.quarantined:
                return False
            if existing.size_bytes == size_bytes:
                self._entries.move_to_end(key)
                return True
            if not self.try_evict(key, now_s):
                return False

        while self._used_bytes + size_bytes > self._capacity_bytes:
            victim = self._find_evictable_victim(now_s)
            if victim is None:
                return False
            self._remove_entry(victim)

        self._entries[key] = _ResidentEntry(size_bytes=size_bytes)
        self._used_bytes += size_bytes
        return True

    def _find_evictable_victim(self, now_s: float) -> str | None:
        for candidate_key, entry in self._entries.items():
            if not entry.quarantined and entry.lease_expires_at <= now_s:
                return candidate_key
        return None

    def _remove_entry(self, key: str) -> None:
        entry = self._entries.pop(key)
        self._used_bytes -= entry.size_bytes

    def lookup_and_lock(
        self,
        keys: Sequence[str],
        now_s: float,
        ttl_s: float,
        margin_s: float | None = None,
    ) -> list[tuple[str, float]]:
        """Extend monotonic read leases and return client safe deadlines."""
        _validate_finite_non_negative(now_s, "now_s")
        _validate_finite_positive(ttl_s, "ttl_s")
        effective_margin = min(1.0, ttl_s / 10.0) if margin_s is None else margin_s
        _validate_finite_non_negative(effective_margin, "margin_s")

        hits: list[tuple[str, float]] = []
        new_owner_deadline = now_s + ttl_s
        safe_deadline = new_owner_deadline - effective_margin
        if safe_deadline <= now_s:
            return hits

        for key in dict.fromkeys(keys):
            entry = self._entries.get(key)
            if entry is None or entry.quarantined:
                continue
            if new_owner_deadline > entry.lease_expires_at:
                entry.lease_expires_at = new_owner_deadline
            self._entries.move_to_end(key)
            hits.append((key, safe_deadline))
        return hits

    def try_evict(self, key: str, now_s: float) -> bool:
        """Evict a resident entry if it is unquarantined and lease-expired."""
        _validate_finite_non_negative(now_s, "now_s")
        entry = self._entries.get(key)
        if entry is None:
            return False
        if entry.quarantined or entry.lease_expires_at > now_s:
            return False
        self._remove_entry(key)
        return True

    def complete_rdma_read(
        self,
        key: str,
        now_s: float,
        safe_deadline_s: float,
        *,
        timed_out: bool = False,
        undrained_dma: bool = False,
    ) -> ReadCompletionResult:
        """Finalize an RDMA read and quarantine buffers on DMA failure."""
        _validate_finite_non_negative(now_s, "now_s")
        _validate_finite_non_negative(safe_deadline_s, "safe_deadline_s")
        entry = self._entries.get(key)
        if entry is None:
            return ReadCompletionResult(
                key=key,
                safe=False,
                quarantined=False,
                reason="entry_missing",
            )
        if timed_out or undrained_dma:
            if not entry.quarantined:
                entry.quarantined = True
                self._quarantined_bytes += entry.size_bytes
            reason = "undrained_dma" if undrained_dma else "timeout"
            return ReadCompletionResult(
                key=key,
                safe=False,
                quarantined=True,
                reason=reason,
            )
        if now_s > safe_deadline_s:
            return ReadCompletionResult(
                key=key,
                safe=False,
                quarantined=False,
                reason="lease_margin_exceeded",
            )
        return ReadCompletionResult(
            key=key,
            safe=True,
            quarantined=False,
            reason="ok",
        )


def _try_spill_to_peer(
    size_bytes: int,
    peer_used: list[int],
    peer_capacities: Sequence[int],
    start_peer: int,
) -> int | None:
    """Try writing ``size_bytes`` to a peer round-robin, returning next index."""
    for offset in range(len(peer_capacities)):
        peer_idx = (start_peer + offset) % len(peer_capacities)
        if peer_used[peer_idx] + size_bytes <= peer_capacities[peer_idx]:
            peer_used[peer_idx] += size_bytes
            return (peer_idx + 1) % len(peer_capacities)
    return None


def simulate_p2p_spillover(
    writes: Sequence[tuple[str, int]],
    local_capacity: int,
    peer_capacities: Sequence[int],
    usage_threshold: float = 0.7,
) -> SpilloverSummary:
    """Simulate LMCache P2PStorePolicy spilling writes above threshold."""
    _validate_positive_int(local_capacity, "local_capacity")
    _validate_finite_positive(usage_threshold, "usage_threshold")
    if usage_threshold > 1.0:
        raise ValueError(f"usage_threshold must be in (0, 1], got {usage_threshold}")
    for idx, cap in enumerate(peer_capacities):
        _validate_positive_int(cap, f"peer_capacities[{idx}]")

    local_used = 0
    peer_used = [0] * len(peer_capacities)
    next_peer = 0
    rejected = 0

    for key, size_bytes in writes:
        _validate_positive_int(size_bytes, f"write[{key!r}].size_bytes")
        above_threshold = local_used >= usage_threshold * local_capacity
        if above_threshold and peer_capacities:
            next_idx = _try_spill_to_peer(
                size_bytes, peer_used, peer_capacities, next_peer
            )
            if next_idx is not None:
                next_peer = next_idx
                continue

        if local_used + size_bytes <= local_capacity:
            local_used += size_bytes
        else:
            rejected += size_bytes

    per_peer = {idx: used for idx, used in enumerate(peer_used)}
    return SpilloverSummary(
        local_retained_bytes=local_used,
        spilled_to_peer_bytes=sum(peer_used),
        rejected_bytes=rejected,
        per_peer_bytes=per_peer,
    )


def fnv1a_stable_score(key: str, segment: str) -> int:
    """Compute Mooncake StableScore FNV-1a 64-bit hash over (key, segment)."""
    h = _FNV1A_64_OFFSET
    for part in (key, segment):
        for byte in part.encode("utf-8"):
            h ^= byte
            h = (h * _FNV1A_64_PRIME) & _UINT64_MASK
        h ^= 0xFF
        h = (h * _FNV1A_64_PRIME) & _UINT64_MASK
    return h


@dataclass
class _HeatWindow:
    window_start_s: float = 0.0
    hits: int = 0
    cooldown_until_s: float = -1.0


class HotspotReplicationTracker:
    """Track access heat windows and emit cross-host replication plans."""

    def __init__(
        self,
        heat_window_s: float = 10.0,
        admission_qps_threshold: float = 0.8,
        max_memory_replicas: int = 3,
        cooldown_s: float = 5.0,
        target_high_watermark: float = 0.85,
    ) -> None:
        """Initialize hotspot admission thresholds and placement limits."""
        _validate_finite_positive(heat_window_s, "heat_window_s")
        _validate_finite_positive(admission_qps_threshold, "admission_qps_threshold")
        _validate_positive_int(max_memory_replicas, "max_memory_replicas")
        _validate_finite_non_negative(cooldown_s, "cooldown_s")
        _validate_finite_positive(target_high_watermark, "target_high_watermark")
        if target_high_watermark > 1.0:
            raise ValueError("target_high_watermark must be <= 1.0")

        self._heat_window_s = heat_window_s
        self._admission_qps_threshold = admission_qps_threshold
        self._max_memory_replicas = max_memory_replicas
        self._cooldown_s = cooldown_s
        self._target_high_watermark = target_high_watermark
        self._windows: dict[str, _HeatWindow] = {}

    @property
    def admission_min_hits(self) -> int:
        """Return minimum hits per window required to trigger replication."""
        return max(1, math.ceil(self._admission_qps_threshold * self._heat_window_s))

    def record_access(
        self,
        key: str,
        obj_size_bytes: int,
        now_s: float,
        current_replicas: Sequence[NodeSnapshot],
        all_nodes: Sequence[NodeSnapshot],
    ) -> ReplicationDecision | None:
        """Update window heat count and emit a cross-host replication plan."""
        _validate_positive_int(obj_size_bytes, "obj_size_bytes")
        _validate_finite_non_negative(now_s, "now_s")
        unique_replicas = list(
            {snap.node_id: snap for snap in current_replicas}.values()
        )
        if not unique_replicas or len(unique_replicas) >= self._max_memory_replicas:
            return None

        state = self._windows.get(key)
        if state is None:
            state = _HeatWindow(window_start_s=now_s, hits=0)
            self._windows[key] = state
        elif now_s - state.window_start_s >= self._heat_window_s:
            state.window_start_s = now_s
            state.hits = 0

        state.hits += 1
        if state.hits < self.admission_min_hits or now_s < state.cooldown_until_s:
            return None

        source = min(
            unique_replicas,
            key=lambda snap: fnv1a_stable_score(key, snap.node_id),
        )
        existing_nodes = {snap.node_id for snap in unique_replicas}
        existing_hosts = {snap.host_id for snap in unique_replicas if snap.host_id}
        target = self._select_target_node(
            key, obj_size_bytes, existing_nodes, existing_hosts, all_nodes
        )
        if target is None:
            return None

        state.cooldown_until_s = now_s + self._cooldown_s
        return ReplicationDecision(
            key=key,
            source_node=source.node_id,
            target_node=target.node_id,
            target_host=target.host_id,
            replica_count_after=len(unique_replicas) + 1,
        )

    def _select_target_node(
        self,
        key: str,
        obj_size_bytes: int,
        existing_nodes: set[str],
        existing_hosts: set[str],
        all_nodes: Sequence[NodeSnapshot],
    ) -> NodeSnapshot | None:
        """Pick target node preferring different host, low util, < watermark."""
        best_target: NodeSnapshot | None = None
        best_rank: tuple[int, float, int] | None = None
        for node in all_nodes:
            if node.node_id in existing_nodes or node.capacity_bytes <= 0:
                continue
            if node.capacity_bytes - node.used_bytes < obj_size_bytes:
                continue
            util_after = (node.used_bytes + obj_size_bytes) / node.capacity_bytes
            if util_after >= self._target_high_watermark:
                continue
            diff_host_rank = 0 if node.host_id not in existing_hosts else 1
            util_now = node.used_bytes / node.capacity_bytes
            rank = (diff_host_rank, util_now, fnv1a_stable_score(key, node.node_id))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_target = node
        return best_target


def _protocol_score(protocol: ProtocolType) -> int:
    """Return remote protocol preference score (lower is better)."""
    return _PROTOCOL_SCORES.get(protocol, 2)


def _hca_affinity_tier(hca_name: str, preferred_hcas: Sequence[str]) -> int:
    """Return 0 when HCA matches preference or preferences are unset, else 1."""
    if not preferred_hcas:
        return 0
    return 0 if hca_name in preferred_hcas else 1


def select_best_replica(
    candidates: Sequence[ReplicaCandidate],
    local_node_id: str,
    preferred_hcas: Sequence[str] = (),
    active_egress_flows: Mapping[str, int] | None = None,
    remote_scoring: bool = True,
) -> ReplicaCandidate | None:
    """Select the highest-priority replica by locality, HCA, and fanout."""
    complete = [c for c in candidates if c.is_complete]
    if not complete:
        return None

    local_mem = [
        c for c in complete if c.node_id == local_node_id and c.tier == "memory"
    ]
    if local_mem:
        return min(
            local_mem,
            key=lambda c: _hca_affinity_tier(c.hca_name, preferred_hcas),
        )

    remote_mem = [
        c for c in complete if c.node_id != local_node_id and c.tier == "memory"
    ]
    if remote_mem:
        if not remote_scoring and not preferred_hcas:
            return remote_mem[0]
        flows = active_egress_flows or {}
        return min(
            remote_mem,
            key=lambda c: (
                _hca_affinity_tier(c.hca_name, preferred_hcas),
                _protocol_score(c.protocol) if remote_scoring else 0,
                flows.get(c.node_id, 0) if remote_scoring else 0,
            ),
        )

    local_disk = [
        c for c in complete if c.node_id == local_node_id and c.tier == "disk"
    ]
    if local_disk:
        return local_disk[0]
    remote_disk = [c for c in complete if c.tier == "disk"]
    return remote_disk[0] if remote_disk else None


@dataclass
class _SimNodeState:
    spec: NodeSnapshot
    used_bytes: int
    queue_free_ms: float = 0.0
    cached_prefixes: dict[str, int] = field(default_factory=dict)
    pending_visible_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class _SimState:
    nodes: list[_SimNodeState]
    by_id: dict[str, _SimNodeState]
    egress_end_times_ms: dict[str, list[float]]
    tracker: HotspotReplicationTracker | None
    config: ClusterRoutingConfig
    nic_bytes_per_s: float
    replicas_created: int = 0
    total_rdma_bytes: int = 0
    max_fanout: int = 0


@dataclass(frozen=True)
class _HybridChoice:
    ttft_ms: float
    target: _SimNodeState
    source_node_id: str | None
    transfer_ms: float
    reused_tokens: int


def _rdma_transfer_ms(
    transfer_bytes: int, nic_bytes_per_s: float, fanout: int
) -> float:
    """Compute RDMA transfer time in ms sharing source NIC bandwidth across fanout."""
    eff_bw = nic_bytes_per_s / max(1, fanout)
    return _CTRL_RTT_MS + (transfer_bytes / eff_bw) * _MS_PER_S


def _visible_prefix_tokens(
    node: _SimNodeState, prefix_key: str, req_prefix_tokens: int, now_ms: float
) -> int:
    """Return locally visible prefix tokens capped by the current request prefix."""
    ready = node.pending_visible_ms.get(prefix_key, 0.0)
    if ready > now_ms:
        return 0
    return min(req_prefix_tokens, node.cached_prefixes.get(prefix_key, 0))


def _prefill_ms(req: ClusterRequest, reused_tokens: int, prefill_tps: float) -> float:
    """Compute incremental prefill duration in ms after prefix reuse."""
    compute_tokens = max(0, req.prefix_tokens + req.new_tokens - reused_tokens)
    return (compute_tokens / prefill_tps) * _MS_PER_S


def _prune_active_fanout(
    egress_end_times_ms: dict[str, list[float]],
    node_id: str,
    now_ms: float,
) -> int:
    """Drop completed transfers on ``node_id`` and return active flow count."""
    active = [t for t in egress_end_times_ms[node_id] if t > now_ms]
    egress_end_times_ms[node_id] = active
    return len(active)


def _readable_holders(
    state: _SimState,
    prefix_key: str,
    now_ms: float,
) -> list[_SimNodeState]:
    """Return all nodes whose replica for ``prefix_key`` is visible by ``now_ms``."""
    return [
        node
        for node in state.nodes
        if prefix_key in node.cached_prefixes
        and node.pending_visible_ms.get(prefix_key, 0.0) <= now_ms
    ]


def _maybe_trigger_dynamic_replication(
    state: _SimState,
    req: ClusterRequest,
    prefix_bytes: int,
) -> None:
    """Run hotspot tracking and initiate cross-host async replica copy if admitted."""
    if state.tracker is None or prefix_bytes <= 0:
        return
    holders = _readable_holders(state, req.prefix_key, req.arrival_ms)
    if not holders:
        return
    holder_snaps = [
        NodeSnapshot(
            h.spec.node_id, h.spec.host_id, h.used_bytes, h.spec.capacity_bytes
        )
        for h in holders
    ]
    all_snaps = [
        NodeSnapshot(
            n.spec.node_id, n.spec.host_id, n.used_bytes, n.spec.capacity_bytes
        )
        for n in state.nodes
    ]
    decision = state.tracker.record_access(
        req.prefix_key,
        prefix_bytes,
        req.arrival_ms / _MS_PER_S,
        holder_snaps,
        all_snaps,
    )
    if decision is None:
        return
    target = state.by_id[decision.target_node]
    if req.prefix_key in target.cached_prefixes:
        return
    active_src = _prune_active_fanout(
        state.egress_end_times_ms, decision.source_node, req.arrival_ms
    )
    copy_ms = _rdma_transfer_ms(prefix_bytes, state.nic_bytes_per_s, active_src + 1)
    target.cached_prefixes[req.prefix_key] = req.prefix_tokens
    target.pending_visible_ms[req.prefix_key] = req.arrival_ms + copy_ms
    target.used_bytes += prefix_bytes
    state.egress_end_times_ms[decision.source_node].append(req.arrival_ms + copy_ms)
    state.total_rdma_bytes += prefix_bytes
    state.replicas_created += 1
    state.max_fanout = max(state.max_fanout, active_src + 1)


def _admit_prefix_locally(
    node: _SimNodeState,
    prefix_key: str,
    prefix_tokens: int,
    prefix_bytes: int,
    ready_ms: float,
) -> None:
    """Record a cached prefix replica on ``node`` if DRAM capacity allows."""
    if prefix_tokens <= 0 or prefix_key in node.cached_prefixes:
        return
    if node.used_bytes + prefix_bytes <= node.spec.capacity_bytes:
        node.cached_prefixes[prefix_key] = prefix_tokens
        node.pending_visible_ms[prefix_key] = ready_ms
        node.used_bytes += prefix_bytes


def _percentile_p99(values: Sequence[float]) -> float:
    """Compute nearest-rank 99th percentile."""
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.99 * len(ordered)) - 1)
    return ordered[idx]


def _evaluate_hybrid_candidate(
    state: _SimState,
    node: _SimNodeState,
    req: ClusterRequest,
    holders: Sequence[_SimNodeState],
    best_prefix: int,
    prefix_bytes: int,
) -> _HybridChoice:
    """Evaluate expected TTFT for placing ``req`` on ``node`` under Algorithm 1."""
    local_prefix = _visible_prefix_tokens(
        node, req.prefix_key, req.prefix_tokens, req.arrival_ms
    )
    t_queue = max(0.0, node.queue_free_ms - req.arrival_ms)
    src_id: str | None = None
    t_transfer = 0.0
    reused = local_prefix

    should_pull = (
        best_prefix > local_prefix
        and holders
        and (
            local_prefix == 0
            or (best_prefix / local_prefix) >= state.config.balancing_threshold
        )
    )
    if should_pull:
        peer_holders = [
            h
            for h in holders
            if h.spec.node_id != node.spec.node_id
            and h.cached_prefixes[req.prefix_key] >= best_prefix
        ]
        active_flows = {
            h.spec.node_id: _prune_active_fanout(
                state.egress_end_times_ms, h.spec.node_id, req.arrival_ms
            )
            for h in peer_holders
        }
        candidates = [
            ReplicaCandidate(
                node_id=h.spec.node_id,
                host_id=h.spec.host_id,
                tier="memory",
                protocol="rdma",
                hca_name="mlx5_0",
            )
            for h in peer_holders
        ]
        chosen_rep = select_best_replica(
            candidates, node.spec.node_id, ("mlx5_0",), active_flows
        )
        if chosen_rep is not None:
            src_id = chosen_rep.node_id
            fanout = active_flows.get(src_id, 0) + 1
            t_transfer = _rdma_transfer_ms(prefix_bytes, state.nic_bytes_per_s, fanout)
            reused = min(req.prefix_tokens, best_prefix)

    t_prefill = _prefill_ms(req, reused, state.config.prefill_tps)
    ttft = max(t_queue, t_transfer) + t_prefill
    return _HybridChoice(ttft, node, src_id, t_transfer, reused)


def _step_mooncake_hybrid(state: _SimState, req: ClusterRequest) -> tuple[float, int]:
    """Select the lowest-TTFT node via Algorithm 1 and update cluster state."""
    prefix_bytes = req.prefix_tokens * state.config.kv_bytes_per_token
    _maybe_trigger_dynamic_replication(state, req, prefix_bytes)
    holders = _readable_holders(state, req.prefix_key, req.arrival_ms)
    best_prefix = min(
        req.prefix_tokens,
        max((h.cached_prefixes[req.prefix_key] for h in holders), default=0),
    )

    best_choice: _HybridChoice | None = None
    for node in state.nodes:
        choice = _evaluate_hybrid_candidate(
            state, node, req, holders, best_prefix, prefix_bytes
        )
        if best_choice is None or choice.ttft_ms < best_choice.ttft_ms:
            best_choice = choice

    if best_choice is None:
        raise RuntimeError("No target node available for hybrid routing")

    target = best_choice.target
    if best_choice.source_node_id is not None:
        src_id = best_choice.source_node_id
        fanout_now = (
            _prune_active_fanout(state.egress_end_times_ms, src_id, req.arrival_ms) + 1
        )
        state.max_fanout = max(state.max_fanout, fanout_now)
        state.egress_end_times_ms[src_id].append(
            req.arrival_ms + best_choice.transfer_ms
        )
        state.total_rdma_bytes += prefix_bytes
        _admit_prefix_locally(
            target,
            req.prefix_key,
            req.prefix_tokens,
            prefix_bytes,
            req.arrival_ms + best_choice.transfer_ms,
        )

    t_prefill = _prefill_ms(req, best_choice.reused_tokens, state.config.prefill_tps)
    start_compute = max(req.arrival_ms + best_choice.transfer_ms, target.queue_free_ms)
    target.queue_free_ms = start_compute + t_prefill
    _admit_prefix_locally(
        target, req.prefix_key, req.prefix_tokens, prefix_bytes, target.queue_free_ms
    )
    return start_compute + t_prefill - req.arrival_ms, best_choice.reused_tokens


def _step_local_only(
    state: _SimState,
    req: ClusterRequest,
    req_idx: int,
    strategy: RoutingStrategy,
) -> tuple[float, int]:
    """Route request without remote RDMA pulling (round_robin or strict_prefix)."""
    prefix_bytes = req.prefix_tokens * state.config.kv_bytes_per_token
    if strategy == "round_robin":
        target = state.nodes[req_idx % len(state.nodes)]
    else:
        holders = _readable_holders(state, req.prefix_key, req.arrival_ms)
        target = holders[0] if holders else state.nodes[req_idx % len(state.nodes)]

    reused = _visible_prefix_tokens(
        target, req.prefix_key, req.prefix_tokens, req.arrival_ms
    )
    t_prefill = _prefill_ms(req, reused, state.config.prefill_tps)
    start_compute = max(req.arrival_ms, target.queue_free_ms)
    target.queue_free_ms = start_compute + t_prefill
    _admit_prefix_locally(
        target, req.prefix_key, req.prefix_tokens, prefix_bytes, target.queue_free_ms
    )
    return start_compute + t_prefill - req.arrival_ms, reused


def _validate_routing_inputs(
    requests: Sequence[ClusterRequest],
    nodes: Sequence[NodeSnapshot],
    strategy: RoutingStrategy,
    cfg: ClusterRoutingConfig,
) -> None:
    """Validate cluster routing inputs and node/request invariants."""
    if not requests:
        raise ValueError("requests must not be empty")
    if not nodes:
        raise ValueError("nodes must not be empty")
    if strategy not in ("round_robin", "strict_prefix", "mooncake_hybrid"):
        raise ValueError(f"Unsupported strategy: {strategy!r}")
    _validate_finite_positive(cfg.nic_bandwidth_bps, "nic_bandwidth_bps")
    _validate_finite_positive(cfg.prefill_tps, "prefill_tps")
    _validate_positive_int(cfg.kv_bytes_per_token, "kv_bytes_per_token")
    _validate_finite_positive(cfg.balancing_threshold, "balancing_threshold")
    _validate_positive_int(cfg.max_memory_replicas, "max_memory_replicas")
    _validate_finite_positive(cfg.heat_window_s, "heat_window_s")
    _validate_finite_positive(cfg.admission_qps_threshold, "admission_qps_threshold")

    seen_ids: set[str] = set()
    for node in nodes:
        if node.node_id in seen_ids:
            raise ValueError(f"Duplicate node_id: {node.node_id!r}")
        seen_ids.add(node.node_id)
        _validate_positive_int(node.capacity_bytes, f"{node.node_id}.capacity_bytes")
        _validate_non_negative_int(node.used_bytes, f"{node.node_id}.used_bytes")
        if node.used_bytes > node.capacity_bytes:
            raise ValueError(f"{node.node_id} used_bytes exceeds capacity_bytes")

    for req in requests:
        _validate_finite_non_negative(
            req.arrival_ms, f"req[{req.request_id}].arrival_ms"
        )
        _validate_non_negative_int(
            req.prefix_tokens, f"req[{req.request_id}].prefix_tokens"
        )
        _validate_positive_int(req.new_tokens, f"req[{req.request_id}].new_tokens")


def simulate_cluster_hotspot_routing(
    requests: Sequence[ClusterRequest],
    nodes: Sequence[NodeSnapshot],
    strategy: RoutingStrategy,
    config: ClusterRoutingConfig | None = None,
) -> ClusterRoutingMetrics:
    """Simulate cluster TTFT and NIC fanout across routing strategies."""
    cfg = config or ClusterRoutingConfig()
    _validate_routing_inputs(requests, nodes, strategy, cfg)

    sim_nodes = [_SimNodeState(spec=n, used_bytes=n.used_bytes) for n in nodes]
    tracker = (
        HotspotReplicationTracker(
            heat_window_s=cfg.heat_window_s,
            admission_qps_threshold=cfg.admission_qps_threshold,
            max_memory_replicas=cfg.max_memory_replicas,
            cooldown_s=0.05,
        )
        if strategy == "mooncake_hybrid" and cfg.enable_dynamic_replication
        else None
    )
    state = _SimState(
        nodes=sim_nodes,
        by_id={n.spec.node_id: n for n in sim_nodes},
        egress_end_times_ms={n.spec.node_id: [] for n in sim_nodes},
        tracker=tracker,
        config=cfg,
        nic_bytes_per_s=cfg.nic_bandwidth_bps / 8.0,
    )

    ttfts: list[float] = []
    total_prefix_tokens = 0
    total_reused_tokens = 0

    for idx, req in enumerate(
        sorted(requests, key=lambda r: (r.arrival_ms, r.request_id))
    ):
        if strategy == "mooncake_hybrid":
            ttft, reused = _step_mooncake_hybrid(state, req)
        else:
            ttft, reused = _step_local_only(state, req, idx, strategy)
        ttfts.append(ttft)
        total_prefix_tokens += req.prefix_tokens
        total_reused_tokens += reused

    hit_rate = (
        total_reused_tokens / total_prefix_tokens if total_prefix_tokens > 0 else 0.0
    )
    return ClusterRoutingMetrics(
        strategy=strategy,
        total_requests=len(requests),
        avg_ttft_ms=round(sum(ttfts) / len(ttfts), 3),
        p99_ttft_ms=round(_percentile_p99(ttfts), 3),
        max_source_fanout=state.max_fanout,
        effective_prefix_hit_rate=round(hit_rate, 4),
        total_rdma_bytes=state.total_rdma_bytes,
        dynamic_replicas_created=state.replicas_created,
    )
