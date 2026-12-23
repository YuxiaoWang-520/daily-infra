"""Reference implementations and CPU simulations for Section 13.05.

Implements:
1. Multi-tenant namespace isolation, cross-engine salted prefix hashing,
   Mooncake Hamilton largest-remainder quota scaling, and a comparative
   pool simulator (Global LRU vs. LMCache IsolatedLRU+QuotaManager vs.
   Mooncake TenantQuotaPolicy).
2. Long-context L2 -> L1 backfill/refill interference isolation simulator
   comparing Unbounded FIFO vs. LMCache PrefetchController (HIGH/NORMAL
   priority + inflight_watermark + skip_l1) vs. Mooncake 3-gate promotion.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Deque, Dict, List, Optional, Sequence, Tuple

if sys.version_info >= (3, 8):
    from typing import TypedDict
else:  # pragma: no cover
    TypedDict = dict  # type: ignore[misc,assignment]

MIB = 1024 * 1024


class PoolIsolationResult(TypedDict):
    """Summary metrics for Global LRU and LMCache IsolatedLRU simulations."""

    resident_keys: Dict[str, int]
    resident_bytes: Dict[str, int]
    evictions: Dict[str, int]


class MooncakePoolResult(TypedDict):
    """Summary metrics for Mooncake TenantQuotaPolicy simulation."""

    effective_quotas: Dict[str, int]
    resident_keys: Dict[str, int]
    charged_bytes: Dict[str, int]
    rejected: Dict[str, int]
    evicted: Dict[str, int]


class BackfillSimResult(TypedDict):
    """Summary metrics for L2 -> L1 backfill isolation simulation."""

    mode: str
    hot_l1_retained_bytes: int
    hot_l1_evicted_bytes: int
    write_rejections: int
    high_priority_latencies: List[int]
    high_priority_max_latency: int
    normal_priority_latencies: List[int]


class PromotionGateResult(TypedDict):
    """Summary outputs for Mooncake three-gate promotion evaluation."""

    admitted: List[str]
    rejected_frequency: List[str]
    rejected_watermark: List[str]
    rejected_cap: List[str]
    heartbeat_batches: List[List[str]]


class SaltIsolationSummary(TypedDict):
    """Cross-engine prefix hash orthogonality summary."""

    vllm_shared_blocks: int
    sglang_shared_blocks: int
    vllm_block0_a: str
    vllm_block0_b: str


class HamiltonScalingSummary(TypedDict):
    """Hamilton largest-remainder scaling summary."""

    capacity_bytes: int
    requested: Dict[str, int]
    effective: Dict[str, int]
    sum_effective: int


class Exercise1Summary(TypedDict):
    """All Exercise 1 multi-tenant pool isolation runs."""

    global_lru: PoolIsolationResult
    lmcache_boot_exempt: PoolIsolationResult
    lmcache_armed: PoolIsolationResult
    mooncake_quota_policy: MooncakePoolResult


class Exercise2Summary(TypedDict):
    """All Exercise 2 backfill and promotion isolation runs."""

    unbounded_fifo: BackfillSimResult
    lmcache_gated: BackfillSimResult
    mooncake_promotion_normal_dram: PromotionGateResult
    mooncake_promotion_high_dram: PromotionGateResult


class AllExperimentsResult(TypedDict):
    """Top-level JSON schema exported by CLI runner."""

    salt_isolation: SaltIsolationSummary
    hamilton_scaling: HamiltonScalingSummary
    exercise_1_pool_isolation: Exercise1Summary
    exercise_2_backfill_isolation: Exercise2Summary


# ---------------------------------------------------------------------------
# Exercise 1: Namespace, Salted Prefix Hashing & Multi-Tenant Quota Isolation
# ---------------------------------------------------------------------------


def validate_tenant_id(tenant_id: str) -> bool:
    """Validate Mooncake TenantId rules (see ``include/tenant_id.h``)."""
    if not isinstance(tenant_id, str) or not tenant_id or tenant_id.startswith("_"):
        return False
    return all(0x20 <= ord(ch) < 0x7F for ch in tenant_id)


def make_scoped_key(tenant_id: str, user_key: str) -> str:
    """Build Mooncake ``\\x00``-delimited scoped key."""
    if not validate_tenant_id(tenant_id):
        raise ValueError(f"Invalid tenant_id: {tenant_id!r}")
    return f"{tenant_id}\x00{user_key}"


def _hash_vllm_v1(
    tokens: Sequence[int],
    block_size: int,
    effective_salt: Optional[str],
) -> List[str]:
    """Compute complete-block chained digests with block-0 salt injection."""
    parent = hashlib.sha256(b"vllm-v1-root-seed").digest()
    num_blocks = len(tokens) // block_size
    digests: List[str] = []
    for block_idx in range(num_blocks):
        block_tokens = tokens[block_idx * block_size : (block_idx + 1) * block_size]
        salt_part = effective_salt if (block_idx == 0 and effective_salt) else ""
        payload = (
            parent
            + b"|salt:"
            + salt_part.encode("utf-8")
            + b"|tok:"
            + ",".join(str(t) for t in block_tokens).encode("ascii")
        )
        parent = hashlib.sha256(payload).digest()
        digests.append(parent.hex())
    return digests


def _hash_sglang(
    tokens: Sequence[int],
    block_size: int,
    effective_salt: Optional[str],
) -> List[str]:
    """Compute SGLang chained digests including non-empty trailing blocks."""
    has_parent = False
    parent = b""
    if effective_salt is not None:
        parent = hashlib.sha256(
            b"sglang-cache-salt-v1\x00" + effective_salt.encode("utf-8")
        ).digest()
        has_parent = True
    digests: List[str] = []
    for start in range(0, len(tokens), block_size):
        block_tokens = tokens[start : start + block_size]
        buf = bytearray(parent if has_parent else b"")
        for tok in block_tokens:
            buf.extend(int(tok).to_bytes(4, "little", signed=True))
        parent = hashlib.sha256(bytes(buf)).digest()
        has_parent = True
        digests.append(parent.hex())
    return digests


def compute_salted_prefix_hashes(
    tokens: Sequence[int],
    block_size: int,
    cache_salt: Optional[str],
    engine: str = "vllm_v1",
) -> List[str]:
    """Mirror Conductor's vLLM V1 vs. SGLang salted prefix hash chains.

    Empty string ``cache_salt == ""`` is normalized to ``None`` (unsalted) for
    consistent behavior across both engines. Only complete blocks are hashed for
    ``vllm_v1``; ``sglang`` includes any non-empty trailing partial block.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if cache_salt is not None and not isinstance(cache_salt, str):
        raise TypeError("cache_salt must be str or None")
    effective_salt = cache_salt if cache_salt else None
    if engine == "vllm_v1":
        return _hash_vllm_v1(tokens, block_size, effective_salt)
    if engine == "sglang":
        return _hash_sglang(tokens, block_size, effective_salt)
    raise ValueError(f"Unsupported engine: {engine!r}")


def allocate_effective_quotas(
    requested_quotas: Dict[str, int],
    allocatable_capacity_bytes: int,
) -> Dict[str, int]:
    """Proportional scaling with Hamilton largest-remainder assignment.

    Matches Mooncake ``BuildEffectiveQuotaAssignmentsImpl`` in
    ``mooncake-store/src/tenant/quota.cpp``.
    """
    if allocatable_capacity_bytes < 0:
        raise ValueError("allocatable_capacity_bytes must be non-negative")
    for tenant_id, req in requested_quotas.items():
        if req < 0:
            raise ValueError(f"Negative quota for {tenant_id!r}: {req}")
    if not requested_quotas:
        return {}

    total_requested = sum(requested_quotas.values())
    if total_requested <= allocatable_capacity_bytes:
        return dict(requested_quotas)
    if total_requested == 0 or allocatable_capacity_bytes == 0:
        return {tenant_id: 0 for tenant_id in requested_quotas}

    shares: List[Tuple[int, str, int]] = []
    base_sum = 0
    for tenant_id, req in requested_quotas.items():
        product = allocatable_capacity_bytes * req
        base = product // total_requested
        rem = product % total_requested
        shares.append((rem, tenant_id, base))
        base_sum += base

    # Largest remainder first; tie-break by ascending tenant_id.
    shares.sort(key=lambda item: (-item[0], item[1]))
    remaining = allocatable_capacity_bytes - base_sum
    assigned: Dict[str, int] = {}
    for idx, (_, tenant_id, base) in enumerate(shares):
        assigned[tenant_id] = base + (1 if idx < remaining else 0)
    return assigned


class QuotaRegistry:
    """LMCache-style QuotaManager with boot-exempt vs. armed-allowlist modes."""

    def __init__(self) -> None:
        self._limits: Dict[str, int] = {}
        self._default_limit_bytes: Optional[int] = None

    def set_quota(self, cache_salt: str, limit_bytes: int) -> None:
        """Register an explicit byte quota for ``cache_salt``."""
        if limit_bytes < 0:
            raise ValueError("limit_bytes must be non-negative")
        self._limits[cache_salt] = limit_bytes

    def set_default_limit_bytes(self, limit_bytes: Optional[int]) -> None:
        """Configure fallback limit for unregistered salts (None means exempt)."""
        if limit_bytes is not None and limit_bytes < 0:
            raise ValueError("limit_bytes must be non-negative")
        self._default_limit_bytes = limit_bytes

    def effective_limit_bytes(self, cache_salt: str) -> Optional[int]:
        """Return active quota for ``cache_salt`` or default limit if unset."""
        if cache_salt in self._limits:
            return self._limits[cache_salt]
        return self._default_limit_bytes


@dataclass(frozen=True)
class PoolWorkloadStep:
    """Single step in the multi-tenant KV pool workload."""

    tenant_id: str
    key: str
    size_bytes: int
    op: str = "put"  # "put" or "get"


@dataclass(frozen=True)
class LmcacheEvictionConfig:
    """Coordinator background eviction parameters for LMCache pool simulation."""

    trigger_watermark: float = 0.9
    eviction_ratio: float = 0.5


@dataclass
class _LmcachePoolState:
    per_salt_lru: Dict[str, OrderedDict[str, int]]
    per_salt_bytes: Dict[str, int]
    evictions_by_tenant: Dict[str, int]


def _validate_workload_step(step: PoolWorkloadStep) -> None:
    """Validate step operation and non-negative byte size."""
    if step.size_bytes < 0:
        raise ValueError(f"step.size_bytes must be non-negative, got {step.size_bytes}")
    if step.op not in ("put", "get"):
        raise ValueError(f"Unsupported step op: {step.op!r}")


def simulate_global_lru_pool(
    capacity_bytes: int,
    steps: Sequence[PoolWorkloadStep],
) -> PoolIsolationResult:
    """Simulate a naive global-LRU shared KV pool without tenant isolation."""
    if capacity_bytes < 0:
        raise ValueError("capacity_bytes must be non-negative")
    lru: OrderedDict[Tuple[str, str], int] = OrderedDict()
    used_bytes = 0
    evictions_by_tenant: Dict[str, int] = {}

    for step in steps:
        _validate_workload_step(step)
        scoped = (step.tenant_id, step.key)
        if step.op == "get":
            if scoped in lru:
                lru.move_to_end(scoped)
            continue
        if step.size_bytes > capacity_bytes:
            continue
        if scoped in lru:
            used_bytes -= lru.pop(scoped)
        while used_bytes + step.size_bytes > capacity_bytes and lru:
            (ev_tenant, _), evicted_size = lru.popitem(last=False)
            used_bytes -= evicted_size
            evictions_by_tenant[ev_tenant] = evictions_by_tenant.get(ev_tenant, 0) + 1
        lru[scoped] = step.size_bytes
        used_bytes += step.size_bytes

    resident_by_tenant: Dict[str, int] = {}
    bytes_by_tenant: Dict[str, int] = {}
    for (tenant_id, _), sz in lru.items():
        resident_by_tenant[tenant_id] = resident_by_tenant.get(tenant_id, 0) + 1
        bytes_by_tenant[tenant_id] = bytes_by_tenant.get(tenant_id, 0) + sz
    return {
        "resident_keys": resident_by_tenant,
        "resident_bytes": bytes_by_tenant,
        "evictions": evictions_by_tenant,
    }


def _apply_lmcache_step(
    step: PoolWorkloadStep,
    capacity_bytes: int,
    registry: QuotaRegistry,
    state: _LmcachePoolState,
) -> None:
    """Apply a single workload step under LMCache soft-limit admission."""
    _validate_workload_step(step)
    bucket = state.per_salt_lru.setdefault(step.tenant_id, OrderedDict())
    if step.op == "get":
        if step.key in bucket:
            bucket.move_to_end(step.key)
        return
    if step.size_bytes > capacity_bytes:
        return
    if step.key in bucket:
        state.per_salt_bytes[step.tenant_id] -= bucket.pop(step.key)

    total_used = sum(state.per_salt_bytes.values())
    while total_used + step.size_bytes > capacity_bytes:
        non_empty = [s for s, b in state.per_salt_lru.items() if b]
        if not non_empty:
            return
        victim_salt = max(
            non_empty,
            key=lambda s: state.per_salt_bytes[s] - (registry.effective_limit_bytes(s) or 0),
        )
        _, evicted_sz = state.per_salt_lru[victim_salt].popitem(last=False)
        state.per_salt_bytes[victim_salt] -= evicted_sz
        total_used -= evicted_sz
        state.evictions_by_tenant[victim_salt] = (
            state.evictions_by_tenant.get(victim_salt, 0) + 1
        )

    bucket[step.key] = step.size_bytes
    state.per_salt_bytes[step.tenant_id] = (
        state.per_salt_bytes.get(step.tenant_id, 0) + step.size_bytes
    )


def _sweep_lmcache_fleet(
    registry: QuotaRegistry,
    state: _LmcachePoolState,
    eviction_config: LmcacheEvictionConfig,
) -> None:
    """Run post-workload FleetEvictionController background per-salt sweep."""
    for salt, cur_bytes in list(state.per_salt_bytes.items()):
        if cur_bytes <= 0:
            continue
        limit = registry.effective_limit_bytes(salt)
        if limit is None or cur_bytes < eviction_config.trigger_watermark * limit:
            continue
        eff_ratio = 1.0 if limit == 0 else eviction_config.eviction_ratio
        bucket = state.per_salt_lru[salt]
        target_cnt = int(len(bucket) * eff_ratio)
        if eff_ratio > 0 and target_cnt == 0 and bucket:
            target_cnt = 1
        for _ in range(min(target_cnt, len(bucket))):
            _, evicted_sz = bucket.popitem(last=False)
            state.per_salt_bytes[salt] -= evicted_sz
            state.evictions_by_tenant[salt] = state.evictions_by_tenant.get(salt, 0) + 1


def simulate_lmcache_isolated_pool(
    capacity_bytes: int,
    quotas: Dict[str, int],
    default_limit_bytes: Optional[int],
    steps: Sequence[PoolWorkloadStep],
    eviction_config: Optional[LmcacheEvictionConfig] = None,
) -> PoolIsolationResult:
    """Simulate LMCache IsolatedLRU + QuotaManager + FleetEvictionController.

    Models post-workload Coordinator sweep after workload admission bursts.
    """
    if capacity_bytes < 0:
        raise ValueError("capacity_bytes must be non-negative")
    cfg = eviction_config or LmcacheEvictionConfig()
    if not (0.0 <= cfg.eviction_ratio <= 1.0):
        raise ValueError("eviction_ratio must be within [0.0, 1.0]")
    if cfg.trigger_watermark < 0.0:
        raise ValueError("trigger_watermark must be non-negative")

    registry = QuotaRegistry()
    for salt, lim in quotas.items():
        registry.set_quota(salt, lim)
    registry.set_default_limit_bytes(default_limit_bytes)

    state = _LmcachePoolState(per_salt_lru={}, per_salt_bytes={}, evictions_by_tenant={})
    for step in steps:
        _apply_lmcache_step(step, capacity_bytes, registry, state)
    _sweep_lmcache_fleet(registry, state, cfg)
    return {
        "resident_keys": {s: len(b) for s, b in state.per_salt_lru.items() if b},
        "resident_bytes": {s: b for s, b in state.per_salt_bytes.items() if b > 0},
        "evictions": state.evictions_by_tenant,
    }


@dataclass
class MooncakeTenantAccount:
    """Simulated Mooncake TenantQuotaAccount with atomic-equivalent state."""

    tenant_id: str
    effective_quota_bytes: int
    charged_bytes: int = 0
    admission_closed: bool = False

    def try_charge(self, size_bytes: int) -> Tuple[bool, str]:
        """Atomically verify registration and charge ``size_bytes`` against quota."""
        if size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        if self.admission_closed:
            return False, "TENANT_NOT_REGISTERED"
        if self.charged_bytes + size_bytes > self.effective_quota_bytes:
            return False, "TENANT_QUOTA_EXCEEDED"
        self.charged_bytes += size_bytes
        return True, "OK"

    def release(self, size_bytes: int) -> None:
        """Release ``size_bytes`` from this account's charged balance."""
        if size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        if size_bytes > self.charged_bytes:
            raise ValueError("Accounting mismatch: release exceeds charged_bytes")
        self.charged_bytes -= size_bytes


def _apply_mooncake_step(
    step: PoolWorkloadStep,
    accounts: Dict[str, MooncakeTenantAccount],
    namespaces: Dict[str, OrderedDict[str, int]],
    rejected: Dict[str, int],
) -> None:
    """Apply one workload step against Mooncake OnGrow admission gate."""
    _validate_workload_step(step)
    if step.tenant_id not in accounts:
        rejected[step.tenant_id] = rejected.get(step.tenant_id, 0) + 1
        return
    ns = namespaces[step.tenant_id]
    acct = accounts[step.tenant_id]
    if step.op == "get":
        if step.key in ns:
            ns.move_to_end(step.key)
        return
    if step.key in ns:
        prev_sz = ns[step.key]
        delta = step.size_bytes - prev_sz
        if delta > 0:
            ok, _ = acct.try_charge(delta)
            if not ok:
                rejected[step.tenant_id] = rejected.get(step.tenant_id, 0) + 1
                return
        elif delta < 0:
            acct.release(-delta)
        ns.move_to_end(step.key)
        ns[step.key] = step.size_bytes
        return
    ok, _ = acct.try_charge(step.size_bytes)
    if not ok:
        rejected[step.tenant_id] = rejected.get(step.tenant_id, 0) + 1
        return
    ns[step.key] = step.size_bytes


def _maintain_mooncake_quotas(
    accounts: Dict[str, MooncakeTenantAccount],
    namespaces: Dict[str, OrderedDict[str, int]],
    evicted: Dict[str, int],
    eviction_high_watermark_ratio: float,
    eviction_ratio: float,
) -> None:
    """Execute TenantQuotaPolicy::OnMaintenance per-namespace high-watermark trim."""
    target_ratio = max(0.0, eviction_high_watermark_ratio - eviction_ratio)
    for tid, acct in accounts.items():
        if acct.effective_quota_bytes == 0:
            continue
        used_ratio = acct.charged_bytes / acct.effective_quota_bytes
        if used_ratio <= eviction_high_watermark_ratio:
            continue
        target_bytes = int((used_ratio - target_ratio) * acct.effective_quota_bytes)
        freed = 0
        ns = namespaces[tid]
        while freed < target_bytes and ns:
            _, sz = ns.popitem(last=False)
            acct.release(sz)
            freed += sz
            evicted[tid] = evicted.get(tid, 0) + 1


def simulate_mooncake_tenant_policy(
    allocatable_capacity_bytes: int,
    requested_quotas: Dict[str, int],
    steps: Sequence[PoolWorkloadStep],
    eviction_high_watermark_ratio: float = 0.85,
    eviction_ratio: float = 0.25,
) -> MooncakePoolResult:
    """Simulate Mooncake TenantQuotaPolicy (OnGrow admission + post-burst OnMaintenance)."""
    if not (0.0 < eviction_high_watermark_ratio <= 1.0):
        raise ValueError("eviction_high_watermark_ratio must be in (0.0, 1.0]")
    if not (0.0 <= eviction_ratio <= 1.0):
        raise ValueError("eviction_ratio must be in [0.0, 1.0]")
    effective_quotas = allocate_effective_quotas(
        requested_quotas, allocatable_capacity_bytes
    )
    accounts = {tid: MooncakeTenantAccount(tid, eff) for tid, eff in effective_quotas.items()}
    namespaces: Dict[str, OrderedDict[str, int]] = {tid: OrderedDict() for tid in effective_quotas}
    rejected: Dict[str, int] = {}
    evicted: Dict[str, int] = {}

    for step in steps:
        _apply_mooncake_step(step, accounts, namespaces, rejected)
    _maintain_mooncake_quotas(
        accounts, namespaces, evicted, eviction_high_watermark_ratio, eviction_ratio
    )
    return {
        "effective_quotas": effective_quotas,
        "resident_keys": {t: len(ns) for t, ns in namespaces.items() if ns},
        "charged_bytes": {t: a.charged_bytes for t, a in accounts.items()},
        "rejected": rejected,
        "evicted": evicted,
    }


# ---------------------------------------------------------------------------
# Exercise 2: Long-Context Backfill / Prefetch Isolation Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackfillRequest:
    """One L2 -> L1 prefetch or Disk -> DRAM promotion request."""

    req_id: str
    tenant_id: str
    priority: str  # "HIGH" or "NORMAL"
    chunks: int
    chunk_bytes: int
    freq: int = 1
    skip_l1: bool = False

    @property
    def total_bytes(self) -> int:
        """Total byte size requested across all chunks."""
        return self.chunks * self.chunk_bytes


@dataclass(frozen=True)
class PrefetchAdmissionState:
    """Snapshot of L1 occupancy and in-flight prefetch bytes."""

    l1_capacity_bytes: int
    l1_used_bytes: int
    staging_bytes: int
    lookup_bytes: int
    prefetch_locked_bytes: int
    inflight_watermark: float = 0.5
    idle: bool = False


@dataclass(frozen=True)
class BackfillSimConfig:
    """Simulation configuration for L2 -> L1 backfill contention."""

    online_write_bytes_per_tick: int
    bandwidth_bytes_per_tick: int
    mode: str
    inflight_watermark: float = 0.5
    max_ticks: int = 200


@dataclass(frozen=True)
class PromotionGateConfig:
    """Mooncake master promotion gate parameters."""

    eviction_high_watermark_ratio: float = 0.85
    admission_threshold: int = 2
    promotion_queue_limit: int = 4
    max_per_heartbeat: int = 1


def can_admit_prefetch(
    state: PrefetchAdmissionState,
    request_bytes: int,
) -> Tuple[bool, str]:
    """Mirror LMCache ``PrefetchController._can_admit_new_prefetch``."""
    if state.l1_capacity_bytes < 0 or request_bytes < 0:
        raise ValueError("Capacities and request_bytes must be non-negative")
    if not (0.0 < state.inflight_watermark <= 1.0):
        raise ValueError("inflight_watermark must be in (0.0, 1.0]")
    if state.l1_capacity_bytes - state.l1_used_bytes - state.lookup_bytes < request_bytes:
        return False, "insufficient_free_l1"
    if state.idle and state.prefetch_locked_bytes == 0:
        return True, "idle_bypass"
    held_bytes = state.staging_bytes + state.lookup_bytes + state.prefetch_locked_bytes
    if held_bytes + request_bytes > state.inflight_watermark * state.l1_capacity_bytes:
        return False, "inflight_watermark_exceeded"
    return True, "admitted"


@dataclass
class _ActiveLoad:
    req: BackfillRequest
    remaining_ticks: int
    submitted_tick: int


@dataclass
class _BackfillSimState:
    hot_retained: int
    retained_cold_bytes: int
    staging_bytes: int
    high_q: Deque[Tuple[int, BackfillRequest]]
    normal_q: Deque[Tuple[int, BackfillRequest]]
    active: List[_ActiveLoad]
    write_rejections: int
    high_latencies: List[int]
    normal_latencies: List[int]


def _complete_active_loads(sim: _BackfillSimState, tick: int, mode: str) -> None:
    """Advance active backfill transfers by 1 tick and handle completion retention."""
    still_active: List[_ActiveLoad] = []
    for job in sim.active:
        job.remaining_ticks -= 1
        if job.remaining_ticks > 0:
            still_active.append(job)
            continue
        sim.staging_bytes -= job.req.total_bytes
        lat = tick - job.submitted_tick
        if job.req.priority == "HIGH":
            sim.high_latencies.append(lat)
        else:
            sim.normal_latencies.append(lat)
        # Buffer-only (skip_l1) releases L1 buffer immediately after H2D copy.
        if not (mode == "lmcache_gated" and job.req.skip_l1):
            sim.retained_cold_bytes += job.req.total_bytes
    sim.active = still_active


def _evict_unlocked_l1(sim: _BackfillSimState, needed_bytes: int) -> int:
    """Evict unlocked cold bytes first, then hot bytes; return unfulfilled deficit."""
    evict_cold = min(needed_bytes, sim.retained_cold_bytes)
    sim.retained_cold_bytes -= evict_cold
    needed_bytes -= evict_cold
    if needed_bytes > 0:
        evict_hot = min(needed_bytes, sim.hot_retained)
        sim.hot_retained -= evict_hot
        needed_bytes -= evict_hot
    return needed_bytes


def _try_admit_backfill(
    sim: _BackfillSimState,
    l1_capacity_bytes: int,
    cfg: BackfillSimConfig,
) -> None:
    """Attempt to admit queued backfill tasks according to scheduling mode.

    Assumes each admitted request completes in ``ceil(total_bytes / bw)`` ticks
    (independent per-request L2 stream rate up to ``bandwidth_bytes_per_tick``).
    """
    while sim.high_q or sim.normal_q:
        queue = sim.high_q if (cfg.mode == "lmcache_gated" and sim.high_q) else sim.normal_q
        sub_tick, req = queue[0]
        req_bytes = req.total_bytes
        used_now = sim.hot_retained + sim.retained_cold_bytes + sim.staging_bytes

        if cfg.mode == "unbounded_fifo":
            if used_now + req_bytes > l1_capacity_bytes:
                _evict_unlocked_l1(sim, used_now + req_bytes - l1_capacity_bytes)
            used_after = sim.hot_retained + sim.retained_cold_bytes + sim.staging_bytes
            if used_after + req_bytes > l1_capacity_bytes:
                break
        else:
            deficit = max(0, used_now + req_bytes - l1_capacity_bytes)
            evict_cold = min(sim.retained_cold_bytes, deficit)
            admit_state = PrefetchAdmissionState(
                l1_capacity_bytes=l1_capacity_bytes,
                l1_used_bytes=used_now - evict_cold,
                staging_bytes=sim.staging_bytes,
                lookup_bytes=0,
                prefetch_locked_bytes=0,
                inflight_watermark=cfg.inflight_watermark,
                idle=(len(sim.active) == 0),
            )
            admitted, _ = can_admit_prefetch(admit_state, req_bytes)
            if not admitted:
                break
            sim.retained_cold_bytes -= evict_cold

        queue.popleft()
        sim.staging_bytes += req_bytes
        bw = cfg.bandwidth_bytes_per_tick
        dur = max(1, (req_bytes + bw - 1) // bw)
        sim.active.append(_ActiveLoad(req=req, remaining_ticks=dur, submitted_tick=sub_tick))


def _step_backfill_tick(
    tick: int,
    l1_capacity_bytes: int,
    requests_by_tick: Dict[int, List[BackfillRequest]],
    sim_config: BackfillSimConfig,
    sim: _BackfillSimState,
) -> None:
    """Advance one simulation tick: complete loads, handle online write, admit."""
    _complete_active_loads(sim, tick, sim_config.mode)
    for req in requests_by_tick.get(tick, []):
        if sim_config.mode == "lmcache_gated" and req.priority == "HIGH":
            sim.high_q.append((tick, req))
        else:
            sim.normal_q.append((tick, req))

    if tick in requests_by_tick or sim.active or sim.high_q or sim.normal_q:
        used_now = sim.hot_retained + sim.retained_cold_bytes + sim.staging_bytes
        online = sim_config.online_write_bytes_per_tick
        if used_now + online > l1_capacity_bytes:
            if _evict_unlocked_l1(sim, used_now + online - l1_capacity_bytes) > 0:
                sim.write_rejections += 1
    _try_admit_backfill(sim, l1_capacity_bytes, sim_config)


def simulate_l1_backfill_isolation(
    l1_capacity_bytes: int,
    hot_l1_bytes: int,
    requests_by_tick: Dict[int, List[BackfillRequest]],
    sim_config: BackfillSimConfig,
) -> BackfillSimResult:
    """Simulate L2 -> L1 backfill contention across isolation modes."""
    if sim_config.mode not in ("unbounded_fifo", "lmcache_gated"):
        raise ValueError(f"Unsupported mode: {sim_config.mode!r}")
    if l1_capacity_bytes < 0 or not (0 <= hot_l1_bytes <= l1_capacity_bytes):
        raise ValueError("Invalid l1_capacity_bytes or hot_l1_bytes")
    if sim_config.bandwidth_bytes_per_tick <= 0:
        raise ValueError("bandwidth_bytes_per_tick must be positive")
    if sim_config.online_write_bytes_per_tick < 0 or sim_config.max_ticks <= 0:
        raise ValueError("online_write_bytes_per_tick and max_ticks must be valid")

    sim = _BackfillSimState(
        hot_retained=hot_l1_bytes,
        retained_cold_bytes=0,
        staging_bytes=0,
        high_q=deque(),
        normal_q=deque(),
        active=[],
        write_rejections=0,
        high_latencies=[],
        normal_latencies=[],
    )
    last_arrival = max(requests_by_tick.keys(), default=0)
    for tick in range(sim_config.max_ticks):
        _step_backfill_tick(tick, l1_capacity_bytes, requests_by_tick, sim_config, sim)
        if tick > last_arrival and not sim.active and not sim.high_q and not sim.normal_q:
            break

    return {
        "mode": sim_config.mode,
        "hot_l1_retained_bytes": sim.hot_retained,
        "hot_l1_evicted_bytes": hot_l1_bytes - sim.hot_retained,
        "write_rejections": sim.write_rejections,
        "high_priority_latencies": sim.high_latencies,
        "high_priority_max_latency": max(sim.high_latencies, default=0),
        "normal_priority_latencies": sim.normal_latencies,
    }


def evaluate_mooncake_promotion_gates(
    requests: Sequence[BackfillRequest],
    dram_used_ratio: float,
    config: Optional[PromotionGateConfig] = None,
) -> PromotionGateResult:
    """Simulate Mooncake ``TryPushPromotionQueue`` + ``PromotionObjectHeartbeat``."""
    cfg = config or PromotionGateConfig()
    if cfg.max_per_heartbeat <= 0:
        raise ValueError("max_per_heartbeat must be positive")
    if not (0.0 <= dram_used_ratio <= 1.0):
        raise ValueError("dram_used_ratio must be in [0.0, 1.0]")
    if not (0.0 < cfg.eviction_high_watermark_ratio <= 1.0):
        raise ValueError("eviction_high_watermark_ratio must be in (0.0, 1.0]")
    if cfg.admission_threshold < 0 or cfg.promotion_queue_limit < 0:
        raise ValueError("Thresholds and queue limit must be non-negative")

    in_flight = 0
    admitted: List[str] = []
    rejected_freq: List[str] = []
    rejected_watermark: List[str] = []
    rejected_cap: List[str] = []

    for req in requests:
        if req.freq < cfg.admission_threshold:
            rejected_freq.append(req.req_id)
        elif dram_used_ratio >= cfg.eviction_high_watermark_ratio:
            rejected_watermark.append(req.req_id)
        elif in_flight >= cfg.promotion_queue_limit:
            rejected_cap.append(req.req_id)
        else:
            in_flight += 1
            admitted.append(req.req_id)

    heartbeat_batches = [
        admitted[idx : idx + cfg.max_per_heartbeat]
        for idx in range(0, len(admitted), cfg.max_per_heartbeat)
    ]
    return {
        "admitted": admitted,
        "rejected_frequency": rejected_freq,
        "rejected_watermark": rejected_watermark,
        "rejected_cap": rejected_cap,
        "heartbeat_batches": heartbeat_batches,
    }


def _run_salt_isolation_demo() -> SaltIsolationSummary:
    """Verify salted prefix hashing separation for vLLM V1 and SGLang."""
    prompt = [101, 202, 303, 404, 505, 606, 707, 808]
    vllm_a = compute_salted_prefix_hashes(prompt, 4, "sbx_A", engine="vllm_v1")
    vllm_b = compute_salted_prefix_hashes(prompt, 4, "sbx_B", engine="vllm_v1")
    sglang_a = compute_salted_prefix_hashes(prompt, 4, "sbx_A", engine="sglang")
    sglang_b = compute_salted_prefix_hashes(prompt, 4, "sbx_B", engine="sglang")
    return {
        "vllm_shared_blocks": sum(a == b for a, b in zip(vllm_a, vllm_b)),
        "sglang_shared_blocks": sum(a == b for a, b in zip(sglang_a, sglang_b)),
        "vllm_block0_a": vllm_a[0][:16],
        "vllm_block0_b": vllm_b[0][:16],
    }


def _run_exercise_1_experiments() -> Exercise1Summary:
    """Run four-mode noisy-neighbor isolation comparison in a 128 MiB pool."""
    chunk_sz = 4 * MIB
    workload: List[PoolWorkloadStep] = (
        [PoolWorkloadStep("tenant_agent", f"sys_{i}", chunk_sz, "put") for i in range(12)]
        + [PoolWorkloadStep("tenant_burst", f"doc_{i}", chunk_sz, "put") for i in range(24)]
        + [PoolWorkloadStep("tenant_unknown", f"tmp_{i}", chunk_sz, "put") for i in range(4)]
    )
    quotas = {"tenant_agent": 64 * MIB, "tenant_burst": 32 * MIB}
    return {
        "global_lru": simulate_global_lru_pool(128 * MIB, workload),
        "lmcache_boot_exempt": simulate_lmcache_isolated_pool(
            128 * MIB, quotas=quotas, default_limit_bytes=None, steps=workload
        ),
        "lmcache_armed": simulate_lmcache_isolated_pool(
            128 * MIB, quotas=quotas, default_limit_bytes=0, steps=workload
        ),
        "mooncake_quota_policy": simulate_mooncake_tenant_policy(
            allocatable_capacity_bytes=128 * MIB, requested_quotas=quotas, steps=workload
        ),
    }


def _run_exercise_2_experiments() -> Exercise2Summary:
    """Run backfill isolation and Mooncake promotion gate comparisons."""
    backfill_schedule: Dict[int, List[BackfillRequest]] = {
        0: [
            BackfillRequest("cold_0", "tenant_burst", "NORMAL", 14, 16 * MIB, freq=1, skip_l1=True),
            BackfillRequest("cold_1", "tenant_burst", "NORMAL", 14, 16 * MIB, freq=1, skip_l1=True),
            BackfillRequest("cold_2", "tenant_burst", "NORMAL", 14, 16 * MIB, freq=1, skip_l1=True),
        ],
        1: [
            BackfillRequest("hot_0", "tenant_agent", "HIGH", 1, 16 * MIB, freq=5, skip_l1=False),
            BackfillRequest("hot_1", "tenant_agent", "HIGH", 1, 16 * MIB, freq=5, skip_l1=False),
        ],
    }
    unbounded_cfg = BackfillSimConfig(
        online_write_bytes_per_tick=96 * MIB,
        bandwidth_bytes_per_tick=32 * MIB,
        mode="unbounded_fifo",
    )
    gated_cfg = BackfillSimConfig(
        online_write_bytes_per_tick=96 * MIB,
        bandwidth_bytes_per_tick=32 * MIB,
        mode="lmcache_gated",
        inflight_watermark=0.5,
    )
    promo_reqs = [
        BackfillRequest("cold_scan_0", "tenant_burst", "NORMAL", 16, 16 * MIB, freq=1),
        BackfillRequest("hot_sys_0", "tenant_agent", "HIGH", 2, 16 * MIB, freq=4),
        BackfillRequest("hot_sys_1", "tenant_agent", "HIGH", 2, 16 * MIB, freq=2),
    ]
    return {
        "unbounded_fifo": simulate_l1_backfill_isolation(
            512 * MIB, 160 * MIB, backfill_schedule, unbounded_cfg
        ),
        "lmcache_gated": simulate_l1_backfill_isolation(
            512 * MIB, 160 * MIB, backfill_schedule, gated_cfg
        ),
        "mooncake_promotion_normal_dram": evaluate_mooncake_promotion_gates(
            promo_reqs, dram_used_ratio=0.72
        ),
        "mooncake_promotion_high_dram": evaluate_mooncake_promotion_gates(
            [
                BackfillRequest(
                    "hot_sys_0", "tenant_agent", "HIGH", 2, 16 * MIB, freq=4
                )
            ],
            dram_used_ratio=0.90,
        ),
    }


def run_all_experiments() -> AllExperimentsResult:
    """Run reproducible CPU experiments for Section 13.05."""
    requested = {"tenant_a": 70 * MIB, "tenant_b": 40 * MIB, "tenant_c": 30 * MIB}
    scaled_quotas = allocate_effective_quotas(requested, allocatable_capacity_bytes=100 * MIB)
    return {
        "salt_isolation": _run_salt_isolation_demo(),
        "hamilton_scaling": {
            "capacity_bytes": 100 * MIB,
            "requested": requested,
            "effective": scaled_quotas,
            "sum_effective": sum(scaled_quotas.values()),
        },
        "exercise_1_pool_isolation": _run_exercise_1_experiments(),
        "exercise_2_backfill_isolation": _run_exercise_2_experiments(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for printing and exporting experiment JSON results."""
    parser = argparse.ArgumentParser(description="Section 13.05 CPU verification experiments.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON experiment summary.",
    )
    args = parser.parse_args(argv)
    results = run_all_experiments()
    rendered = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
