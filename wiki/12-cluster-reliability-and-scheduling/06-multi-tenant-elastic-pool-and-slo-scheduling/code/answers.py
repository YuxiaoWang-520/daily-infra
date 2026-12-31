"""Reference implementations for Section 12.06 exercises."""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from exercises import (
    ActiveRequest,
    BidContext,
    BiddingConfig,
    CandidateRequest,
    ClusterRequestEvent,
    ElasticClusterConfig,
    LatencyModelConfig,
    PolicyName,
    PolicySimResult,
    PreemptionPlan,
    PreemptionQuery,
    QuotaPoolState,
    TenantTier,
)

_TIER_RANK: dict[TenantTier, int] = {"online": 0, "deadline": 1, "offline": 2}
_ALL_TIERS: tuple[TenantTier, ...] = ("online", "deadline", "offline")

_REGIME_TROUGH_FRAC = 0.25
_REGIME_RAMP_FRAC = 0.50
_REGIME_BURST_FRAC = 0.72
_PREFIX_HIT_PROB = 0.35
_WAITING_SORT_FAST_LIMIT = 48
_WAITING_HEAD_OFF_SORT = 16
_MIN_REPLICAS_FOR_MIGRATION = 2
_MIGRATION_MIN_VU_DIFF = 96.0
_DEADLINE_PRUNE_MIN_SEC = 0.05
_DEFAULT_DEADLINE_SEC = 6.0
_STEP_LATENCY_RESERVE_MS = 5.0
_MIN_ITL_BUDGET_MS = 15.0
_MIN_DECODE_STEP_EST_SEC = 0.020


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_positive_float(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")


def _validate_latency_cfg(cfg: LatencyModelConfig) -> None:
    for name, val in (
        ("k1_linear_ms_per_tok", cfg.k1_linear_ms_per_tok),
        ("k2_attn_ms_per_tok2", cfg.k2_attn_ms_per_tok2),
        ("k3_comm_ms_per_tok", cfg.k3_comm_ms_per_tok),
        ("k4_kv_mem_ms_per_tok", cfg.k4_kv_mem_ms_per_tok),
        ("k5_const_ms", cfg.k5_const_ms),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


def predict_batch_latency_ms(
    compute_tokens: int,
    context_tokens: int,
    cfg: LatencyModelConfig,
) -> float:
    """Predict iteration latency (ms) given active compute tokens P and KV context C."""
    _validate_non_negative_int(compute_tokens, "compute_tokens")
    _validate_non_negative_int(context_tokens, "context_tokens")
    _validate_latency_cfg(cfg)
    p = float(compute_tokens)
    c = float(context_tokens)
    return (
        cfg.k1_linear_ms_per_tok * p
        + cfg.k2_attn_ms_per_tok2 * p * (p + c)
        + cfg.k3_comm_ms_per_tok * p
        + cfg.k4_kv_mem_ms_per_tok * (p + c)
        + cfg.k5_const_ms
    )


def solve_slo_token_budget(
    online_compute_tokens: int,
    total_context_tokens: int,
    latency_budget_ms: float,
    max_batch_tokens: int,
    cfg: LatencyModelConfig,
) -> int:
    """Solve max lower-priority tokens P_off with Latency(P_on + P_off, C) <= budget."""
    _validate_non_negative_int(online_compute_tokens, "online_compute_tokens")
    _validate_non_negative_int(total_context_tokens, "total_context_tokens")
    _validate_non_negative_int(max_batch_tokens, "max_batch_tokens")
    _validate_positive_float(latency_budget_ms, "latency_budget_ms")
    _validate_latency_cfg(cfg)

    on_lat = predict_batch_latency_ms(online_compute_tokens, total_context_tokens, cfg)
    if on_lat > latency_budget_ms or online_compute_tokens >= max_batch_tokens:
        return 0

    c = float(total_context_tokens)
    a = cfg.k2_attn_ms_per_tok2
    b = (
        cfg.k1_linear_ms_per_tok
        + cfg.k2_attn_ms_per_tok2 * c
        + cfg.k3_comm_ms_per_tok
        + cfg.k4_kv_mem_ms_per_tok
    )
    const_term = cfg.k4_kv_mem_ms_per_tok * c + cfg.k5_const_ms - latency_budget_ms

    if a == 0.0:
        if b <= 0.0:
            return max_batch_tokens - online_compute_tokens
        total_p = int(math.floor(-const_term / b))
    else:
        disc = b * b - 4.0 * a * const_term
        if disc < 0.0:
            return 0
        total_p = int(math.floor((-b + math.sqrt(disc)) / (2.0 * a)))

    candidate = max(0, min(total_p, max_batch_tokens) - online_compute_tokens)
    max_extra = max_batch_tokens - online_compute_tokens
    while candidate < max_extra and (
        predict_batch_latency_ms(
            online_compute_tokens + candidate + 1, total_context_tokens, cfg
        )
        <= latency_budget_ms
    ):
        candidate += 1
    while candidate > 0 and (
        predict_batch_latency_ms(
            online_compute_tokens + candidate, total_context_tokens, cfg
        )
        > latency_budget_ms
    ):
        candidate -= 1
    return candidate


def normalize_eviction_key(
    priority: int,
    last_access_sec: float,
    low_value_first: bool,
) -> tuple[int, float]:
    """Return a min-heap eviction key (evict_order_prio, last_access_sec)."""
    if isinstance(priority, bool):
        raise ValueError("priority must be an integer, not bool")
    if not math.isfinite(last_access_sec):
        raise ValueError("last_access_sec must be finite")
    # Min-heap pops smallest tuple first; negate when smaller ints mean higher prio.
    normalized_prio = -priority if low_value_first else priority
    return (normalized_prio, last_access_sec)


def select_preemption_victims(
    running_reqs: Sequence[ActiveRequest],
    query: PreemptionQuery,
) -> PreemptionPlan:
    """Select lowest-priority victims meeting priority gap until deficits clear."""
    _validate_non_negative_int(query.needed_blocks, "needed_blocks")
    _validate_non_negative_int(query.needed_compute_tokens, "needed_compute_tokens")
    _validate_non_negative_int(query.min_priority_gap, "min_priority_gap")
    if not math.isfinite(query.ic_overhead_ms) or query.ic_overhead_ms < 0.0:
        raise ValueError("ic_overhead_ms must be finite and >= 0")

    if query.needed_blocks == 0 and query.needed_compute_tokens == 0:
        return PreemptionPlan(True, (), 0, 0, 0, 0.0)

    sign = 1 if query.low_value_first else -1
    sorted_victims = sorted(
        running_reqs,
        key=lambda r: (-sign * r.priority, -r.arrival_sec, r.req_id),
    )

    victims: list[str] = []
    reclaimed_blk = 0
    reclaimed_tok = 0
    lost_tokens = 0
    overhead_ms = 0.0

    for req in sorted_victims:
        prio_diff = (req.priority - query.candidate_priority) * sign
        if prio_diff <= query.min_priority_gap:
            break
        victims.append(req.req_id)
        reclaimed_blk += req.kv_blocks_used
        reclaimed_tok += (
            1
            if req.computed_tokens >= req.prompt_tokens
            else req.prompt_tokens - req.computed_tokens
        )
        if req.incremental_kv_checkpointed:
            overhead_ms += query.ic_overhead_ms
        else:
            lost_tokens += req.computed_tokens
        if (
            reclaimed_blk >= query.needed_blocks
            and reclaimed_tok >= query.needed_compute_tokens
        ):
            return PreemptionPlan(
                True,
                tuple(victims),
                reclaimed_blk,
                reclaimed_tok,
                lost_tokens,
                overhead_ms,
            )

    return PreemptionPlan(
        False,
        tuple(victims),
        reclaimed_blk,
        reclaimed_tok,
        lost_tokens,
        overhead_ms,
    )


def allocate_with_elastic_quota(
    pool: QuotaPoolState,
    tier: TenantTier,
    blocks_needed: int,
) -> tuple[QuotaPoolState, bool]:
    """Allocate KV blocks protecting other tiers' hard floors and enforcing caps."""
    _validate_non_negative_int(blocks_needed, "blocks_needed")
    if blocks_needed == 0:
        return pool, True

    total_used = sum(pool.used_blocks.get(t, 0) for t in _ALL_TIERS)
    if total_used > pool.total_blocks:
        raise ValueError("used_blocks sum exceeds total_blocks")

    tier_used = pool.used_blocks.get(tier, 0)
    tier_cap = pool.hard_caps.get(tier, pool.total_blocks)
    if tier_used + blocks_needed > tier_cap:
        return pool, False

    reserved_for_others = sum(
        max(0, pool.hard_floors.get(t, 0) - pool.used_blocks.get(t, 0))
        for t in _ALL_TIERS
        if t != tier
    )
    free_blocks = pool.total_blocks - total_used
    allocatable = max(0, free_blocks - reserved_for_others)
    if blocks_needed > allocatable:
        return pool, False

    new_used = dict(pool.used_blocks)
    new_used[tier] = tier_used + blocks_needed
    return (
        QuotaPoolState(
            total_blocks=pool.total_blocks,
            hard_floors=dict(pool.hard_floors),
            hard_caps=dict(pool.hard_caps),
            used_blocks=new_used,
        ),
        True,
    )


def compute_marginal_goodput_bid(
    req: CandidateRequest,
    ctx: BidContext,
    cfg: BiddingConfig,
) -> float:
    """Compute Goodput-per-unit-cost bid for online, deadline, and offline requests."""
    _validate_positive_float(ctx.est_step_ms, "est_step_ms")
    _validate_non_negative_int(ctx.kv_blocks_needed, "kv_blocks_needed")
    if not math.isfinite(ctx.kv_pressure) or not (0.0 <= ctx.kv_pressure <= 1.0):
        raise ValueError("kv_pressure must be in [0.0, 1.0]")
    if not math.isfinite(ctx.now_sec) or ctx.now_sec < req.arrival_sec:
        raise ValueError("now_sec must be finite and >= arrival_sec")

    kv_factor = 1.0 + cfg.kv_shadow_weight * ctx.kv_pressure * max(
        1, ctx.kv_blocks_needed
    )
    cost = ctx.est_step_ms * kv_factor
    if req.tier == "offline":
        return (cfg.offline_base_bid * req.goodput_reward) / cost

    if req.tier == "online":
        elapsed_ms = (ctx.now_sec - req.arrival_sec) * 1000.0
        ttft_ms = req.ttft_slo_sec * 1000.0
        urgency = 1.0 + max(0.0, min(3.0, elapsed_ms / max(1.0, ttft_ms)))
        return (req.goodput_reward * urgency * 4.0) / cost

    if req.deadline_sec is None or req.deadline_sec <= 0.0:
        return req.goodput_reward / cost

    rem_sec = req.arrival_sec + req.deadline_sec - ctx.now_sec
    min_finish_sec = max(1, req.remaining_tokens) * _MIN_DECODE_STEP_EST_SEC
    if rem_sec < min_finish_sec * 0.5:
        return 0.0
    slack_ratio = min(1.0, max(0.05, rem_sec / req.deadline_sec))
    urgency = 1.0 + cfg.deadline_urgency_gain * (1.0 - slack_ratio)
    return (req.goodput_reward * urgency) / cost


def _regime_online_rate(t_sec: float, horizon_sec: float) -> float:
    frac = t_sec / horizon_sec
    if frac < _REGIME_TROUGH_FRAC:
        return 1.5
    if frac < _REGIME_RAMP_FRAC:
        return 4.5
    if frac < _REGIME_BURST_FRAC:
        return 11.0
    return 2.5


def generate_colocation_trace(cfg: ElasticClusterConfig) -> list[ClusterRequestEvent]:
    """Generate a deterministic multi-regime trace (trough, ramp, burst, recovery)."""
    _validate_positive_float(cfg.horizon_sec, "horizon_sec")
    rng = random.Random(cfg.seed)  # noqa: S311
    events: list[ClusterRequestEvent] = []
    idx = 0

    t = 0.0
    while t < cfg.horizon_sec:
        t += rng.expovariate(_regime_online_rate(t, cfg.horizon_sec))
        if t >= cfg.horizon_sec:
            break
        prompt = rng.choice((512, 1024, 1536, 2048))
        hit = int(prompt * 0.5) if rng.random() < _PREFIX_HIT_PROB else 0
        events.append(
            ClusterRequestEvent(
                req_id=f"on-{idx}",
                tier="online",
                arrival_sec=round(t, 6),
                prompt_tokens=prompt,
                output_tokens=rng.randint(48, 112),
                ttft_slo_ms=500.0,
                itl_slo_ms=40.0,
                deadline_sec=None,
                goodput_reward=3.0,
                shared_prefix_hit_tokens=hit,
            )
        )
        idx += 1

    t = 0.2
    d_idx = 0
    while t < cfg.horizon_sec:
        t += rng.expovariate(1.6)
        if t >= cfg.horizon_sec:
            break
        events.append(
            ClusterRequestEvent(
                req_id=f"dl-{d_idx}",
                tier="deadline",
                arrival_sec=round(t, 6),
                prompt_tokens=rng.choice((1024, 1536, 2048)),
                output_tokens=rng.randint(48, 112),
                ttft_slo_ms=2500.0,
                itl_slo_ms=100.0,
                deadline_sec=_DEFAULT_DEADLINE_SEC,
                goodput_reward=1.5,
            )
        )
        d_idx += 1

    t = 0.0
    off_idx = 0
    while t < cfg.horizon_sec:
        t += 0.14
        if t >= cfg.horizon_sec:
            break
        events.append(
            ClusterRequestEvent(
                req_id=f"off-{off_idx}",
                tier="offline",
                arrival_sec=round(t, 6),
                prompt_tokens=2048,
                output_tokens=160,
                ttft_slo_ms=60000.0,
                itl_slo_ms=1000.0,
                deadline_sec=None,
                goodput_reward=0.4,
            )
        )
        off_idx += 1

    events.sort(key=lambda e: (e.arrival_sec, _TIER_RANK[e.tier], e.req_id))
    return events


@dataclass
class _SimReq:
    event: ClusterRequestEvent
    computed_tokens: int = 0
    generated_tokens: int = 0
    kv_blocks: int = 0
    first_token_sec: float | None = None
    last_step_sec: float | None = None
    max_itl_ms: float = 0.0
    finished_sec: float | None = None
    checkpointed_tokens: int = 0
    preempted_count: int = 0

    @property
    def priority(self) -> int:
        return _TIER_RANK[self.event.tier]

    @property
    def effective_prompt_tokens(self) -> int:
        return max(16, self.event.prompt_tokens - self.event.shared_prefix_hit_tokens)


@dataclass
class _ReplicaState:
    replica_id: int
    total_blocks: int
    tokens_per_block: int
    free_at_ms: float = 0.0
    running: list[_SimReq] = field(default_factory=list)
    waiting: list[_SimReq] = field(default_factory=list)
    kv_used_by_tier: dict[TenantTier, int] = field(
        default_factory=lambda: {"online": 0, "deadline": 0, "offline": 0}
    )
    kv_util_samples: list[float] = field(default_factory=list)

    @property
    def total_kv_used(self) -> int:
        return sum(self.kv_used_by_tier.values())

    @property
    def virtual_usage(self) -> float:
        base = float(self.total_kv_used)
        on_headroom = sum(128 for r in self.running if r.event.tier == "online")
        wait_demand = sum(
            (r.effective_prompt_tokens // self.tokens_per_block) + 8
            for r in self.waiting[:2]
        )
        return base + float(on_headroom + wait_demand)


@dataclass
class _StepAccum:
    policy: PolicyName
    cfg: ElasticClusterConfig
    rem_total: int
    rem_off: int
    has_active_online: bool
    preemptions: int = 0
    recompute_lost: int = 0
    extra_ms: float = 0.0
    step_compute_tokens: int = 0
    step_context_tokens: int = 0
    scheduled: list[tuple[_SimReq, int]] = field(default_factory=list)
    preempted: list[_SimReq] = field(default_factory=list)
    preempted_ids: set[int] = field(default_factory=set)
    expired_deadlines: list[_SimReq] = field(default_factory=list)


def _blocks_needed_for(tokens: int, tokens_per_block: int) -> int:
    return (tokens + tokens_per_block - 1) // tokens_per_block


def _tier_caps_for(
    policy: PolicyName, cfg: ElasticClusterConfig
) -> tuple[dict[TenantTier, int], dict[TenantTier, int]]:
    total = cfg.kv_blocks_per_replica
    on_f = cfg.online_floor_blocks_per_replica
    dl_f = cfg.deadline_floor_blocks_per_replica
    if policy == "priority_static_quota":
        return (
            {"online": on_f, "deadline": dl_f, "offline": 0},
            {"online": on_f, "deadline": dl_f, "offline": max(0, total - on_f - dl_f)},
        )
    if policy == "elastic_slo_bidding":
        return (
            {"online": on_f, "deadline": dl_f, "offline": 0},
            {"online": total, "deadline": total, "offline": total},
        )
    return (
        {"online": 0, "deadline": 0, "offline": 0},
        {"online": total, "deadline": total, "offline": total},
    )


def _try_alloc_replica(
    rep: _ReplicaState,
    tier: TenantTier,
    delta_blocks: int,
    policy: PolicyName,
    cfg: ElasticClusterConfig,
) -> bool:
    if delta_blocks <= 0:
        return True
    floors, caps = _tier_caps_for(policy, cfg)
    pool = QuotaPoolState(
        total_blocks=rep.total_blocks,
        hard_floors=floors,
        hard_caps=caps,
        used_blocks=rep.kv_used_by_tier,
    )
    new_pool, ok = allocate_with_elastic_quota(pool, tier, delta_blocks)
    if ok:
        rep.kv_used_by_tier = new_pool.used_blocks
    return ok


def _release_req_kv(rep: _ReplicaState, req: _SimReq) -> None:
    if req.kv_blocks > 0:
        tier = req.event.tier
        rep.kv_used_by_tier[tier] = max(0, rep.kv_used_by_tier[tier] - req.kv_blocks)
        req.kv_blocks = 0


def _route_event_to_replica(
    event: ClusterRequestEvent,
    replicas: Sequence[_ReplicaState],
    policy: PolicyName,
    cfg: ElasticClusterConfig,
) -> _ReplicaState:
    if policy == "static_segregated":
        pool = (
            replicas[: cfg.static_online_replicas]
            if event.tier == "online"
            else replicas[cfg.static_online_replicas :]
        )
        return min(pool, key=lambda r: (len(r.waiting) + len(r.running), r.replica_id))
    if policy == "elastic_slo_bidding":
        return min(replicas, key=lambda r: (r.virtual_usage, r.replica_id))
    if policy == "priority_static_quota":
        return min(
            replicas,
            key=lambda r: (
                sum(1 for x in r.running if x.event.tier == "online")
                + sum(1 for x in r.waiting if x.event.tier == "online"),
                r.total_kv_used,
                r.replica_id,
            ),
        )
    return min(replicas, key=lambda r: (len(r.waiting) + len(r.running), r.replica_id))


def _preempt_for_priority(
    rep: _ReplicaState,
    incoming: _SimReq,
    needed_blocks: int,
    acc: _StepAccum,
) -> tuple[int, int, float, list[_SimReq]]:
    policy, cfg = acc.policy, acc.cfg
    if policy not in ("priority_static_quota", "elastic_slo_bidding"):
        return 0, 0, 0.0, []
    floors, caps = _tier_caps_for(policy, cfg)
    tier = incoming.event.tier
    if rep.kv_used_by_tier[tier] + needed_blocks > caps[tier]:
        return 0, 0, 0.0, []

    reserved_for_others = sum(
        max(0, floors[t] - rep.kv_used_by_tier[t]) for t in _ALL_TIERS if t != tier
    )
    free_blocks = rep.total_blocks - rep.total_kv_used
    allocatable = max(0, free_blocks - reserved_for_others)
    block_deficit = max(0, needed_blocks - allocatable)

    # Reclaiming blocks from a tier below its floor increases reserved_for_others
    # and yields zero net headroom for the requesting tier.
    active = [
        ActiveRequest(
            req_id=r.event.req_id,
            tier=r.event.tier,
            priority=r.priority,
            arrival_sec=r.event.arrival_sec,
            prompt_tokens=r.effective_prompt_tokens,
            computed_tokens=r.computed_tokens,
            output_tokens_target=r.event.output_tokens,
            generated_tokens=r.generated_tokens,
            kv_blocks_used=r.kv_blocks,
            incremental_kv_checkpointed=(policy == "elastic_slo_bidding"),
        )
        for r in rep.running
        if r.priority > incoming.priority
        and rep.kv_used_by_tier[r.event.tier] > floors[r.event.tier]
    ]
    query = PreemptionQuery(
        candidate_priority=incoming.priority,
        needed_blocks=block_deficit,
        needed_compute_tokens=0,
        min_priority_gap=0,
        low_value_first=True,
        ic_overhead_ms=cfg.ic_safepoint_preempt_ms,
    )
    plan = select_preemption_victims(active, query)
    if not plan.feasible or not plan.victim_ids:
        return 0, 0, 0.0, []

    victim_set = set(plan.victim_ids)
    kept: list[_SimReq] = []
    preempted: list[_SimReq] = []
    now_sec = rep.free_at_ms / 1000.0
    for r in rep.running:
        if r.event.req_id in victim_set:
            _release_req_kv(rep, r)
            if policy == "elastic_slo_bidding":
                r.checkpointed_tokens = r.computed_tokens
            else:
                r.computed_tokens = 0
                r.generated_tokens = 0
            r.preempted_count += 1
            r.last_step_sec = now_sec
            preempted.append(r)
        else:
            kept.append(r)
    rep.running = kept
    return (
        len(plan.victim_ids),
        plan.recompute_tokens_lost,
        plan.checkpoint_overhead_ms,
        preempted,
    )


def _order_waiting(
    rep: _ReplicaState,
    policy: PolicyName,
    now_sec: float,
    bidding_cfg: BiddingConfig,
) -> None:
    if policy == "naive_colocate_fcfs":
        return
    if policy in ("static_segregated", "priority_static_quota"):
        rep.waiting.sort(key=lambda r: (r.priority, r.event.arrival_sec))
        return

    pressure = rep.total_kv_used / float(rep.total_blocks)

    def _sort_key(req: _SimReq) -> tuple[int, float, float]:
        if req.event.tier == "online":
            return (0, req.event.arrival_sec, 0.0)
        rem_prefill = max(0, req.effective_prompt_tokens - req.computed_tokens)
        rem_decode = max(1, req.event.output_tokens - req.generated_tokens)
        prefill_steps = (rem_prefill + 511) // 512
        rem_steps = prefill_steps + rem_decode
        cand = CandidateRequest(
            req_id=req.event.req_id,
            tier=req.event.tier,
            arrival_sec=req.event.arrival_sec,
            remaining_tokens=rem_steps,
            goodput_reward=req.event.goodput_reward,
            ttft_slo_sec=req.event.ttft_slo_ms / 1000.0,
            deadline_sec=req.event.deadline_sec,
        )
        ctx = BidContext(
            now_sec=now_sec,
            est_step_ms=25.0,
            kv_blocks_needed=max(1, (rem_prefill + rem_decode) // 16),
            kv_pressure=pressure,
        )
        bid = compute_marginal_goodput_bid(cand, ctx, bidding_cfg)
        return (1, -bid, req.event.arrival_sec)

    if len(rep.waiting) <= _WAITING_SORT_FAST_LIMIT:
        rep.waiting.sort(key=_sort_key)
        return
    non_off = [r for r in rep.waiting if r.event.tier != "offline"]
    off = [r for r in rep.waiting if r.event.tier == "offline"]
    non_off.sort(key=_sort_key)
    head_off = off[:_WAITING_HEAD_OFF_SORT]
    head_off.sort(key=_sort_key)
    rep.waiting = [*non_off, *head_off, *off[_WAITING_HEAD_OFF_SORT:]]


def _maybe_migrate_elastic(
    replicas: list[_ReplicaState], cfg: ElasticClusterConfig
) -> None:
    if len(replicas) < _MIN_REPLICAS_FOR_MIGRATION:
        return
    hi = max(replicas, key=lambda r: r.virtual_usage)
    lo = min(replicas, key=lambda r: r.virtual_usage)
    if (
        hi.replica_id == lo.replica_id
        or hi.virtual_usage - lo.virtual_usage < _MIGRATION_MIN_VU_DIFF
    ):
        return
    candidates = [r for r in hi.waiting if r.event.tier in ("offline", "deadline")]
    if not candidates:
        return
    req = candidates[-1]
    hi.waiting.remove(req)
    lo.waiting.append(req)
    if not any(r.event.tier == "online" for r in lo.running):
        lo.free_at_ms += cfg.live_migration_downtime_ms * 0.25


def _compute_step_budget(
    rep: _ReplicaState,
    policy: PolicyName,
    cfg: ElasticClusterConfig,
    lat_cfg: LatencyModelConfig,
) -> tuple[int, int]:
    online_decode_cnt = sum(
        1
        for r in rep.running
        if r.event.tier == "online" and r.computed_tokens >= r.effective_prompt_tokens
    )
    all_ctx = sum(r.computed_tokens for r in rep.running)
    has_online = any(r.event.tier == "online" for r in (*rep.running, *rep.waiting))

    if policy == "naive_colocate_fcfs":
        return 2048, 2048
    if policy == "static_segregated":
        return 1024, 1024
    if policy == "priority_static_quota":
        return (512, 384) if has_online else (1024, 1024)

    if online_decode_cnt > 0:
        budget_ms = max(
            _MIN_ITL_BUDGET_MS, cfg.online_itl_budget_ms - _STEP_LATENCY_RESERVE_MS
        )
        slack_tok = solve_slo_token_budget(
            online_compute_tokens=online_decode_cnt,
            total_context_tokens=all_ctx,
            latency_budget_ms=budget_ms,
            max_batch_tokens=cfg.max_batch_tokens,
            cfg=lat_cfg,
        )
        return max(online_decode_cnt, online_decode_cnt + slack_tok), slack_tok

    if has_online:
        return 1024, 0
    return 2048, 2048


def _rollback_scheduled_victims(acc: _StepAccum, preempted: Sequence[_SimReq]) -> None:
    if not preempted or not acc.scheduled:
        return
    victim_ids = {id(r) for r in preempted}
    kept_sched: list[tuple[_SimReq, int]] = []
    for req, tok in acc.scheduled:
        if id(req) in victim_ids:
            acc.step_compute_tokens -= tok
            acc.step_context_tokens -= req.computed_tokens
            acc.rem_total += tok
            if req.event.tier != "online":
                acc.rem_off += tok
        else:
            kept_sched.append((req, tok))
    acc.scheduled = kept_sched


def _try_alloc_with_preempt(
    rep: _ReplicaState,
    req: _SimReq,
    delta_blocks: int,
    acc: _StepAccum,
) -> bool:
    if _try_alloc_replica(rep, req.event.tier, delta_blocks, acc.policy, acc.cfg):
        return True
    p_cnt, lost, ovh, p_reqs = _preempt_for_priority(rep, req, delta_blocks, acc)
    _rollback_scheduled_victims(acc, p_reqs)
    acc.preemptions += p_cnt
    acc.recompute_lost += lost
    acc.extra_ms += ovh
    acc.preempted.extend(p_reqs)
    acc.preempted_ids.update(id(x) for x in p_reqs)
    return _try_alloc_replica(rep, req.event.tier, delta_blocks, acc.policy, acc.cfg)


def _schedule_running(
    rep: _ReplicaState,
    acc: _StepAccum,
) -> None:
    if acc.policy != "naive_colocate_fcfs":
        rep.running.sort(
            key=lambda r: (
                r.priority,
                0 if r.computed_tokens >= r.effective_prompt_tokens else 1,
                r.event.arrival_sec,
            )
        )

    for req in list(rep.running):
        if acc.rem_total <= 0:
            break
        if id(req) in acc.preempted_ids:
            continue
        is_off = req.event.tier != "online"
        strict_off = (
            is_off and acc.policy == "elastic_slo_bidding" and acc.has_active_online
        )
        if strict_off and acc.rem_off <= 0:
            continue
        need_tok = (
            1
            if req.computed_tokens >= req.effective_prompt_tokens
            else min(req.effective_prompt_tokens - req.computed_tokens, acc.rem_total)
        )
        if strict_off:
            need_tok = min(need_tok, acc.rem_off)
        if need_tok <= 0:
            continue

        blocks_after = _blocks_needed_for(
            req.computed_tokens + need_tok, rep.tokens_per_block
        )
        delta_blocks = max(0, blocks_after - req.kv_blocks)
        if not _try_alloc_with_preempt(rep, req, delta_blocks, acc):
            continue

        req.kv_blocks += delta_blocks
        acc.step_context_tokens += req.computed_tokens
        acc.step_compute_tokens += need_tok
        acc.scheduled.append((req, need_tok))
        acc.rem_total -= need_tok
        if is_off:
            acc.rem_off = max(0, acc.rem_off - need_tok)


def _is_deadline_expired(req: _SimReq, policy: PolicyName, now_sec: float) -> bool:
    if policy != "elastic_slo_bidding" or req.event.tier != "deadline":
        return False
    rem_dl = (
        req.event.arrival_sec
        + (req.event.deadline_sec or _DEFAULT_DEADLINE_SEC)
        - now_sec
    )
    return rem_dl < _DEADLINE_PRUNE_MIN_SEC


def _admit_waiting(
    rep: _ReplicaState,
    acc: _StepAccum,
) -> None:
    now_sec = rep.free_at_ms / 1000.0
    still_waiting: list[_SimReq] = []
    blocked_tiers: set[TenantTier] = set()

    for idx, req in enumerate(rep.waiting):
        if acc.rem_total <= 0:
            still_waiting.extend(rep.waiting[idx:])
            break
        if _is_deadline_expired(req, acc.policy, now_sec):
            req.finished_sec = now_sec
            acc.expired_deadlines.append(req)
            continue

        is_off = req.event.tier != "online"
        strict_off = (
            is_off and acc.policy == "elastic_slo_bidding" and acc.has_active_online
        )
        cap = min(acc.rem_total, acc.rem_off) if strict_off else acc.rem_total
        if cap <= 0 or req.event.tier in blocked_tiers:
            still_waiting.append(req)
            if (strict_off and acc.rem_off <= 0) or (
                req.event.tier == "offline"
                and req.event.tier in blocked_tiers
                and acc.policy != "naive_colocate_fcfs"
            ):
                still_waiting.extend(rep.waiting[idx + 1 :])
                break
            continue

        rem_prompt = max(0, req.effective_prompt_tokens - req.computed_tokens)
        chunk = min(max(1, rem_prompt), cap)
        blocks_after = _blocks_needed_for(
            req.computed_tokens + chunk, rep.tokens_per_block
        )
        delta_blocks = max(0, blocks_after - req.kv_blocks)
        if not _try_alloc_with_preempt(rep, req, delta_blocks, acc):
            blocked_tiers.add(req.event.tier)
            still_waiting.append(req)
            continue

        req.kv_blocks += delta_blocks
        rep.running.append(req)
        acc.step_context_tokens += req.computed_tokens
        acc.step_compute_tokens += chunk
        acc.scheduled.append((req, chunk))
        acc.rem_total -= chunk
        if is_off:
            acc.rem_off = max(0, acc.rem_off - chunk)

    rep.waiting = [*acc.preempted, *still_waiting]


def _advance_step_tokens(
    rep: _ReplicaState,
    acc: _StepAccum,
    finish_sec: float,
) -> list[_SimReq]:
    completed = list(acc.expired_deadlines)
    still_running: list[_SimReq] = []
    sched_map = {id(r): n for r, n in acc.scheduled}

    for req in rep.running:
        added = sched_map.get(id(req), 0)
        if added > 0:
            was_prefill = req.computed_tokens < req.effective_prompt_tokens
            req.computed_tokens += added
            if req.computed_tokens >= req.effective_prompt_tokens:
                if was_prefill:
                    if req.first_token_sec is None:
                        req.first_token_sec = finish_sec
                    req.generated_tokens += 1
                    req.last_step_sec = finish_sec
                else:
                    if req.last_step_sec is not None:
                        itl = (finish_sec - req.last_step_sec) * 1000.0
                        req.max_itl_ms = max(req.max_itl_ms, itl)
                    req.generated_tokens += 1
                    req.last_step_sec = finish_sec
        if req.generated_tokens >= req.event.output_tokens:
            req.finished_sec = finish_sec
            _release_req_kv(rep, req)
            completed.append(req)
        else:
            still_running.append(req)
    rep.running = still_running
    return completed


def _step_replica(
    rep: _ReplicaState,
    policy: PolicyName,
    cfg: ElasticClusterConfig,
    lat_cfg: LatencyModelConfig,
    bidding_cfg: BiddingConfig,
) -> tuple[int, int, list[_SimReq]]:
    now_ms = rep.free_at_ms
    _order_waiting(rep, policy, now_ms / 1000.0, bidding_cfg)

    on_budget, off_budget = _compute_step_budget(rep, policy, cfg, lat_cfg)
    if policy == "elastic_slo_bidding":
        rem_total = on_budget
    elif policy == "naive_colocate_fcfs":
        rem_total = 2048
    else:
        rem_total = on_budget + off_budget

    has_active_online = any(
        r.event.tier == "online" for r in (*rep.running, *rep.waiting)
    )
    acc = _StepAccum(
        policy=policy,
        cfg=cfg,
        rem_total=rem_total,
        rem_off=off_budget,
        has_active_online=has_active_online,
    )
    _schedule_running(rep, acc)
    _admit_waiting(rep, acc)

    rep.kv_util_samples.append(rep.total_kv_used / float(rep.total_blocks))
    if acc.step_compute_tokens == 0:
        rep.free_at_ms += cfg.tick_ms
        return acc.preemptions, acc.recompute_lost, acc.expired_deadlines

    step_ms = (
        predict_batch_latency_ms(
            acc.step_compute_tokens, acc.step_context_tokens, lat_cfg
        )
        + acc.extra_ms
    )
    finish_ms = now_ms + step_ms
    rep.free_at_ms = finish_ms
    completed = _advance_step_tokens(rep, acc, finish_ms / 1000.0)
    return acc.preemptions, acc.recompute_lost, completed


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def _effective_online_itl_ms(req: _SimReq, horizon_sec: float) -> float:
    if req.finished_sec is not None or req.last_step_sec is None:
        return req.max_itl_ms
    tail_stall_ms = max(0.0, (horizon_sec - req.last_step_sec) * 1000.0)
    return max(req.max_itl_ms, tail_stall_ms)


def _aggregate_metrics(
    policy: PolicyName,
    completed: Sequence[_SimReq],
    replicas: Sequence[_ReplicaState],
    cfg: ElasticClusterConfig,
    preempt_totals: tuple[int, int],
) -> PolicySimResult:
    preemptions, recompute_lost = preempt_totals
    on_reqs = [r for r in completed if r.event.tier == "online"]
    dl_reqs = [r for r in completed if r.event.tier == "deadline"]
    off_reqs = [r for r in completed if r.event.tier == "offline"]

    ttfts: list[float] = []
    itls: list[float] = []
    ttft_met = 0
    itl_met = 0
    both_reqs: list[_SimReq] = []
    for r in on_reqs:
        eff_itl = _effective_online_itl_ms(r, cfg.horizon_sec)
        if r.first_token_sec is not None:
            ttft = (r.first_token_sec - r.event.arrival_sec) * 1000.0
            ok_ttft = ttft <= r.event.ttft_slo_ms
            ok_itl = eff_itl <= r.event.itl_slo_ms
        else:
            ttft = (cfg.horizon_sec - r.event.arrival_sec) * 1000.0
            ok_ttft = False
            ok_itl = False
        ttfts.append(ttft)
        itls.append(eff_itl)
        if ok_ttft:
            ttft_met += 1
        if ok_itl:
            itl_met += 1
        if ok_ttft and ok_itl and r.finished_sec is not None:
            both_reqs.append(r)

    dl_met_reqs = [
        r
        for r in dl_reqs
        if r.generated_tokens >= r.event.output_tokens
        and (r.finished_sec or cfg.horizon_sec) - r.event.arrival_sec
        <= (r.event.deadline_sec or _DEFAULT_DEADLINE_SEC)
    ]
    off_tokens = sum(r.event.output_tokens for r in off_reqs)

    goodput = (
        sum(r.event.goodput_reward for r in both_reqs)
        + sum(r.event.goodput_reward for r in dl_met_reqs)
        + sum(r.event.goodput_reward for r in off_reqs)
    )
    all_samples = [u for rep in replicas for u in rep.kv_util_samples]
    mean_kv = sum(all_samples) / len(all_samples) if all_samples else 0.0

    return PolicySimResult(
        policy=policy,
        online_total=len(on_reqs),
        online_ttft_met=ttft_met,
        online_itl_met=itl_met,
        online_slo_rate=(len(both_reqs) / len(on_reqs)) if on_reqs else 0.0,
        online_p99_ttft_ms=_percentile(ttfts, 0.99),
        online_p99_itl_ms=_percentile(itls, 0.99),
        deadline_total=len(dl_reqs),
        deadline_met=len(dl_met_reqs),
        deadline_rate=(len(dl_met_reqs) / len(dl_reqs)) if dl_reqs else 0.0,
        offline_completed=len(off_reqs),
        offline_tokens_per_sec=off_tokens / cfg.horizon_sec,
        preemptions=preemptions,
        recompute_tokens_wasted=recompute_lost,
        total_goodput_score=goodput,
        mean_kv_utilization=mean_kv,
    )


def _validate_cluster_cfg(
    events: Sequence[ClusterRequestEvent], cfg: ElasticClusterConfig
) -> None:
    _validate_positive_float(cfg.horizon_sec, "horizon_sec")
    _validate_positive_float(cfg.tick_ms, "tick_ms")
    _validate_positive_float(cfg.online_itl_budget_ms, "online_itl_budget_ms")
    if cfg.num_replicas <= 0:
        raise ValueError("num_replicas must be > 0")
    if not (0 < cfg.static_online_replicas < cfg.num_replicas):
        raise ValueError("static_online_replicas must satisfy 0 < k < num_replicas")
    if cfg.kv_blocks_per_replica <= 0 or cfg.tokens_per_block <= 0:
        raise ValueError("kv_blocks_per_replica and tokens_per_block must be > 0")
    prev_t = -math.inf
    for ev in events:
        if ev.arrival_sec < prev_t:
            raise ValueError("events must be sorted by non-decreasing arrival_sec")
        prev_t = ev.arrival_sec


def simulate_elastic_colocation(
    events: Sequence[ClusterRequestEvent],
    policy: PolicyName,
    cfg: ElasticClusterConfig,
) -> PolicySimResult:
    """Simulate cluster request scheduling and KV quota behavior under a policy."""
    _validate_cluster_cfg(events, cfg)
    lat_cfg = LatencyModelConfig()
    bidding_cfg = BiddingConfig()
    replicas = [
        _ReplicaState(i, cfg.kv_blocks_per_replica, cfg.tokens_per_block)
        for i in range(cfg.num_replicas)
    ]

    rep_heap: list[tuple[float, int]] = [(0.0, i) for i in range(cfg.num_replicas)]
    heapq.heapify(rep_heap)

    ev_idx = 0
    total_events = len(events)
    horizon_ms = cfg.horizon_sec * 1000.0
    completed: list[_SimReq] = []
    preemptions = 0
    recompute_lost = 0

    while rep_heap:
        cur_ms, rid = heapq.heappop(rep_heap)
        if cur_ms >= horizon_ms:
            break
        while ev_idx < total_events and events[ev_idx].arrival_sec * 1000.0 <= cur_ms:
            target = _route_event_to_replica(events[ev_idx], replicas, policy, cfg)
            target.waiting.append(_SimReq(event=events[ev_idx]))
            ev_idx += 1

        if policy == "elastic_slo_bidding":
            _maybe_migrate_elastic(replicas, cfg)

        p_cnt, lost, done_list = _step_replica(
            replicas[rid], policy, cfg, lat_cfg, bidding_cfg
        )
        preemptions += p_cnt
        recompute_lost += lost
        completed.extend(done_list)
        heapq.heappush(rep_heap, (replicas[rid].free_at_ms, rid))

    in_flight = [
        r
        for rep in replicas
        for r in (*rep.running, *rep.waiting)
        if r.event.tier in ("online", "deadline")
    ]
    unrouted = [
        _SimReq(event=ev) for ev in events[ev_idx:] if ev.tier in ("online", "deadline")
    ]
    return _aggregate_metrics(
        policy,
        [*completed, *in_flight, *unrouted],
        replicas,
        cfg,
        (preemptions, recompute_lost),
    )
