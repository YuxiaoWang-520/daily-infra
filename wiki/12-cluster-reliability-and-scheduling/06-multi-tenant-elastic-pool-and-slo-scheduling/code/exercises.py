"""Exercise templates for Section 12.06: Multi-Tenant Elastic Pool & SLO Colocation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

TenantTier = Literal["online", "deadline", "offline"]
PolicyName = Literal[
    "static_segregated",
    "naive_colocate_fcfs",
    "priority_static_quota",
    "elastic_slo_bidding",
]


@dataclass(frozen=True)
class LatencyModelConfig:
    """Context-aware polynomial batch latency model (ms) from ConServe / HyGen."""

    k1_linear_ms_per_tok: float = 0.015
    k2_attn_ms_per_tok2: float = 8.0e-7
    k3_comm_ms_per_tok: float = 0.002
    k4_kv_mem_ms_per_tok: float = 1.5e-4
    k5_const_ms: float = 12.5


@dataclass(frozen=True)
class ActiveRequest:
    """In-flight request state held by a single serving replica."""

    req_id: str
    tier: TenantTier
    priority: int
    arrival_sec: float
    prompt_tokens: int
    computed_tokens: int
    output_tokens_target: int
    generated_tokens: int
    kv_blocks_used: int
    incremental_kv_checkpointed: bool = False


@dataclass(frozen=True)
class PreemptionQuery:
    """Target resource deficit and priority rules for victim selection."""

    candidate_priority: int
    needed_blocks: int
    needed_compute_tokens: int
    min_priority_gap: int
    low_value_first: bool
    ic_overhead_ms: float = 2.5


@dataclass(frozen=True)
class PreemptionPlan:
    """Result of selecting preemption victims to reclaim KV and compute budget."""

    feasible: bool
    victim_ids: tuple[str, ...]
    reclaimed_blocks: int
    reclaimed_compute_tokens: int
    recompute_tokens_lost: int
    checkpoint_overhead_ms: float


@dataclass(frozen=True)
class QuotaPoolState:
    """Immutable snapshot of per-tier KV block usage and hard floors/caps."""

    total_blocks: int
    hard_floors: dict[TenantTier, int]
    hard_caps: dict[TenantTier, int]
    used_blocks: dict[TenantTier, int]


@dataclass(frozen=True)
class CandidateRequest:
    """Waiting or runnable request evaluated for Goodput-per-cost bidding."""

    req_id: str
    tier: TenantTier
    arrival_sec: float
    remaining_tokens: int
    goodput_reward: float
    ttft_slo_sec: float
    deadline_sec: float | None = None


@dataclass(frozen=True)
class BidContext:
    """Runtime resource and timing context for marginal Goodput bidding."""

    now_sec: float
    est_step_ms: float
    kv_blocks_needed: int
    kv_pressure: float


@dataclass(frozen=True)
class BiddingConfig:
    """Parameters for Goodput-per-cost marginal bidding."""

    kv_shadow_weight: float = 0.25
    deadline_urgency_gain: float = 2.0
    offline_base_bid: float = 0.4


@dataclass(frozen=True)
class ClusterRequestEvent:
    """Synthetic workload arrival event for multi-tenant elastic pool simulation."""

    req_id: str
    tier: TenantTier
    arrival_sec: float
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    itl_slo_ms: float
    deadline_sec: float | None
    goodput_reward: float
    shared_prefix_hit_tokens: int = 0


@dataclass(frozen=True)
class ElasticClusterConfig:
    """Simulation configuration for multi-tenant elastic serving policies."""

    num_replicas: int = 8
    static_online_replicas: int = 3
    kv_blocks_per_replica: int = 640
    tokens_per_block: int = 16
    max_batch_tokens: int = 4096
    online_itl_budget_ms: float = 40.0
    online_floor_blocks_per_replica: int = 320
    deadline_floor_blocks_per_replica: int = 128
    tick_ms: float = 25.0
    horizon_sec: float = 180.0
    preempt_recompute_penalty_ms_per_tok: float = 0.025
    ic_safepoint_preempt_ms: float = 2.5
    live_migration_downtime_ms: float = 4.0
    seed: int = 20261231


@dataclass(frozen=True)
class PolicySimResult:
    """Aggregated SLO attainment, throughput, preemption, and Goodput metrics."""

    policy: PolicyName
    online_total: int
    online_ttft_met: int
    online_itl_met: int
    online_slo_rate: float
    online_p99_ttft_ms: float
    online_p99_itl_ms: float
    deadline_total: int
    deadline_met: int
    deadline_rate: float
    offline_completed: int
    offline_tokens_per_sec: float
    preemptions: int
    recompute_tokens_wasted: int
    total_goodput_score: float
    mean_kv_utilization: float


def predict_batch_latency_ms(
    compute_tokens: int,
    context_tokens: int,
    cfg: LatencyModelConfig,
) -> float:
    """Predict iteration latency (ms) given active compute tokens P and KV context C."""
    raise NotImplementedError(
        "Exercise 1a: implement context-aware latency prediction."
    )


def solve_slo_token_budget(
    online_compute_tokens: int,
    total_context_tokens: int,
    latency_budget_ms: float,
    max_batch_tokens: int,
    cfg: LatencyModelConfig,
) -> int:
    """Solve max lower-priority tokens P_off with Latency(P_on + P_off, C) <= budget."""
    raise NotImplementedError(
        "Exercise 1b: implement quadratic SLO token budget solver."
    )


def normalize_eviction_key(
    priority: int,
    last_access_sec: float,
    low_value_first: bool,
) -> tuple[int, float]:
    """Return a min-heap eviction key (evict_order_prio, last_access_sec).

    Smaller keys are evicted first; high-priority prefixes must be evicted last
    regardless of whether the scheduler uses low_value_first=True or False.
    """
    raise NotImplementedError(
        "Exercise 1c: normalize priority polarity for cache eviction."
    )


def select_preemption_victims(
    running_reqs: Sequence[ActiveRequest],
    query: PreemptionQuery,
) -> PreemptionPlan:
    """Select lowest-priority victims meeting priority gap until deficits clear."""
    raise NotImplementedError(
        "Exercise 1d: implement priority-threshold preemption planner."
    )


def allocate_with_elastic_quota(
    pool: QuotaPoolState,
    tier: TenantTier,
    blocks_needed: int,
) -> tuple[QuotaPoolState, bool]:
    """Allocate KV blocks protecting other tiers' hard floors and enforcing caps."""
    raise NotImplementedError(
        "Exercise 1e: implement elastic hard-floor KV quota allocator."
    )


def compute_marginal_goodput_bid(
    req: CandidateRequest,
    ctx: BidContext,
    cfg: BiddingConfig,
) -> float:
    """Compute Goodput-per-unit-cost bid for online, deadline, and offline requests."""
    raise NotImplementedError("Exercise 1f: implement marginal Goodput bidding.")


def generate_colocation_trace(cfg: ElasticClusterConfig) -> list[ClusterRequestEvent]:
    """Generate a deterministic multi-regime trace (trough, ramp, burst, recovery)."""
    raise NotImplementedError("Exercise 2a: implement deterministic trace generator.")


def simulate_elastic_colocation(
    events: Sequence[ClusterRequestEvent],
    policy: PolicyName,
    cfg: ElasticClusterConfig,
) -> PolicySimResult:
    """Simulate cluster request scheduling and KV quota behavior under a policy."""
    raise NotImplementedError("Exercise 2b: implement multi-policy cluster simulator.")
