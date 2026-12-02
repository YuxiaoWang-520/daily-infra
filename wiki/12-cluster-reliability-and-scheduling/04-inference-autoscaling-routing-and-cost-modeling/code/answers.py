"""Reference solutions for Section 12.04: routing, autoscaling, and cost modeling.

Pure Python standard library implementation with strict runtime validation,
true discrete-event multi-replica routing, exact interval-end autoscaling,
and deterministic unit economics.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from exercises import (
    AutoscalerConfig,
    AutoscalerMode,
    AutoscalingResultDict,
    AutoscalingSimulationResult,
    ColdStartBreakdownResult,
    ColdStartBreakdownSpec,
    ColdStartDict,
    DiurnalTrafficProfile,
    Exercise1SuiteReport,
    Exercise2SuiteReport,
    InferenceRequest,
    ReplicaClusterConfig,
    ReplicaServiceSpec,
    RoutingPolicy,
    RoutingResultDict,
    RoutingSimulationResult,
    SkewedWorkloadSpec,
    TokenCostDict,
    TokenCostModelInput,
    TokenCostModelResult,
)

__all__ = [
    "AutoscalerConfig",
    "AutoscalerMode",
    "AutoscalingResultDict",
    "AutoscalingSimulationResult",
    "ColdStartBreakdownResult",
    "ColdStartBreakdownSpec",
    "ColdStartDict",
    "DiurnalTrafficProfile",
    "Exercise1SuiteReport",
    "Exercise2SuiteReport",
    "InferenceRequest",
    "ReplicaClusterConfig",
    "ReplicaServiceSpec",
    "RoutingPolicy",
    "RoutingResultDict",
    "RoutingSimulationResult",
    "SkewedWorkloadSpec",
    "TokenCostDict",
    "TokenCostModelInput",
    "TokenCostModelResult",
    "build_skewed_rag_workload",
    "compare_routing_policies",
    "compute_cold_start_latency",
    "compute_cost_per_million_tokens",
    "diurnal_qps_at",
    "run_exercise1_suite",
    "run_exercise2_suite",
    "simulate_autoscaling_diurnal",
    "simulate_cluster_routing",
]

_VALID_ROUTING_POLICIES: frozenset[str] = frozenset(
    {
        "round_robin",
        "least_kv_loaded",
        "strict_prefix_hash",
        "kv_aware_load_balanced",
    }
)
_VALID_AUTOSCALER_MODES: frozenset[str] = frozenset(
    {"static", "reactive_hpa", "proactive_hpa"}
)

_MS_PER_SECOND = 1000.0
_SECONDS_PER_HOUR = 3600.0
_MINUTES_PER_HOUR = 60.0
_HOURS_PER_DAY = 24.0
_DIURNAL_TROUGH_HOUR = 3.0
_HALF = 0.5
_PERCENT_SCALE = 100.0
_ONE_MILLION = 1_000_000.0
_SPILLOVER_SLOPE_MULTIPLIER = 4.0
_HASH_PREFIX_BYTES = 8
_TIME_EPS_MS = 1e-9
_TIME_EPS_S = 1e-9
_ACCUM_EPS = 1e-12
_QUEUE_EMPTY_EPS = 1e-9
_P50 = 50.0
_P95 = 95.0
_P99 = 99.0
_ROUND_RATE = 6
_ROUND_MS = 3
_ROUND_RATIO = 4
_ROUND_REQS = 2
_ROUND_USD = 4

_EX2_COLD_START_SPECS: tuple[ColdStartBreakdownSpec, ...] = (
    ColdStartBreakdownSpec(
        scenario_name="cold_object_store_70b_bf16",
        weight_size_gb=140.0,
        storage_bandwidth_gb_s=2.0,
        container_and_init_s=15.0,
        cuda_graph_capture_s=25.0,
    ),
    ColdStartBreakdownSpec(
        scenario_name="warm_nvme_dram_cache_70b_bf16",
        weight_size_gb=140.0,
        storage_bandwidth_gb_s=20.0,
        container_and_init_s=5.0,
        cuda_graph_capture_s=6.0,
    ),
)

_EX2_DIURNAL_PROFILE = DiurnalTrafficProfile(
    duration_hours=24.0,
    step_seconds=10.0,
    base_qps=12.0,
    peak_qps=48.0,
    spike_multiplier=3.0,
    spike_start_hour=9.0,
    spike_duration_minutes=15.0,
)

_EX2_SERVICE_SPEC = ReplicaServiceSpec(
    gpus_per_replica=4,
    max_qps_per_replica=4.5,
    slo_queue_wait_s=1.0,
    avg_request_service_s=5.0,
)

_EX2_AUTOSCALER_CONFIGS: tuple[AutoscalerConfig, ...] = (
    AutoscalerConfig(
        name="static_peak_21_replicas",
        mode="static",
        min_replicas=21,
        max_replicas=21,
        cold_start_s=110.0,
        target_kv_util=0.70,
        scale_up_waiting_per_replica=2.0,
        scale_up_cooldown_s=30.0,
        scale_in_cooldown_s=300.0,
        graceful_drain_s=30.0,
    ),
    AutoscalerConfig(
        name="reactive_slow_cold_start_110s",
        mode="reactive_hpa",
        min_replicas=4,
        max_replicas=24,
        cold_start_s=110.0,
        target_kv_util=0.85,
        scale_up_waiting_per_replica=4.0,
        scale_up_cooldown_s=30.0,
        scale_in_cooldown_s=300.0,
        graceful_drain_s=0.0,
        max_scale_up_step=6,
        max_scale_in_step=2,
    ),
    AutoscalerConfig(
        name="proactive_warm_cache_20s",
        mode="proactive_hpa",
        min_replicas=4,
        max_replicas=24,
        cold_start_s=20.0,
        target_kv_util=0.70,
        scale_up_waiting_per_replica=1.0,
        scale_up_cooldown_s=10.0,
        scale_in_cooldown_s=300.0,
        graceful_drain_s=30.0,
        max_scale_up_step=12,
        max_scale_in_step=2,
        lookahead_slope_gain=0.8,
    ),
)

# Parameterized illustrative cloud rate ($3.50/GPU-hr H100) for comparison.
_EX2_TOKEN_COST_INPUTS: tuple[TokenCostModelInput, ...] = (
    TokenCostModelInput(
        scenario_name="bf16_static_no_prefix_cache",
        gpu_hourly_rate_usd=3.50,
        gpus_per_replica=4,
        prefill_tok_per_s_per_replica=12_000.0,
        decode_tok_per_s_per_replica=2_400.0,
        avg_input_tokens=4096,
        avg_output_tokens=256,
        prefix_cache_hit_rate=0.0,
        avg_cluster_utilization=0.45,
        pd_disaggregation_gain=1.0,
    ),
    TokenCostModelInput(
        scenario_name="bf16_autoscaling_prefix_cache_80pct",
        gpu_hourly_rate_usd=3.50,
        gpus_per_replica=4,
        prefill_tok_per_s_per_replica=12_000.0,
        decode_tok_per_s_per_replica=2_400.0,
        avg_input_tokens=4096,
        avg_output_tokens=256,
        prefix_cache_hit_rate=0.80,
        avg_cluster_utilization=0.72,
        pd_disaggregation_gain=1.0,
    ),
    TokenCostModelInput(
        scenario_name="fp8_tp2_autoscaling_prefix_cache_80pct",
        gpu_hourly_rate_usd=3.50,
        gpus_per_replica=2,
        prefill_tok_per_s_per_replica=14_000.0,
        decode_tok_per_s_per_replica=2_800.0,
        avg_input_tokens=4096,
        avg_output_tokens=256,
        prefix_cache_hit_rate=0.80,
        avg_cluster_utilization=0.72,
        pd_disaggregation_gain=1.0,
    ),
    TokenCostModelInput(
        scenario_name="fp8_tp2_pd_disagg_autoscaling_prefix_cache",
        gpu_hourly_rate_usd=3.50,
        gpus_per_replica=2,
        prefill_tok_per_s_per_replica=14_000.0,
        decode_tok_per_s_per_replica=2_800.0,
        avg_input_tokens=4096,
        avg_output_tokens=256,
        prefix_cache_hit_rate=0.80,
        avg_cluster_utilization=0.72,
        pd_disaggregation_gain=1.20,
    ),
)


# ---------------------------------------------------------------------------
# Strict runtime validation helpers
# ---------------------------------------------------------------------------


def _require_int(value: int, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (got {type(value).__name__})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    return value


def _require_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {type(value).__name__})")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {fval})")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval})")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval})")
    return fval


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_routing_policy(policy: RoutingPolicy) -> RoutingPolicy:
    if not isinstance(policy, str) or policy not in _VALID_ROUTING_POLICIES:
        raise ValueError(f"Unsupported routing policy: {policy!r}")
    return policy


def _validate_cluster_config(config: ReplicaClusterConfig) -> None:
    _require_int(config.num_replicas, "num_replicas", min_value=1)
    _require_int(config.block_size_tokens, "block_size_tokens", min_value=1)
    _require_int(config.kv_capacity_blocks, "kv_capacity_blocks", min_value=1)
    _require_float(
        config.prefill_tokens_per_s, "prefill_tokens_per_s", strictly_positive=True
    )
    _require_float(config.decode_step_ms, "decode_step_ms", strictly_positive=True)
    _require_int(config.max_active_requests, "max_active_requests", min_value=1)
    _require_float(config.slo_ttft_ms, "slo_ttft_ms", strictly_positive=True)
    _require_float(config.alpha_prefill_ms, "alpha_prefill_ms", min_value=0.0)
    _require_float(config.beta_queue_ms, "beta_queue_ms", min_value=0.0)
    _require_float(config.gamma_kv_ms, "gamma_kv_ms", min_value=0.0)
    _require_float(
        config.kv_spillover_threshold,
        "kv_spillover_threshold",
        strictly_positive=True,
        max_value=1.0,
    )


def _validate_workload_spec(spec: SkewedWorkloadSpec) -> None:
    _require_int(spec.num_requests, "num_requests", min_value=0)
    _require_float(spec.arrival_rate_qps, "arrival_rate_qps", strictly_positive=True)
    _require_int(spec.prefix_tokens, "prefix_tokens", min_value=0)
    _require_int(spec.suffix_tokens, "suffix_tokens", min_value=0)
    _require_int(spec.decode_tokens, "decode_tokens", min_value=1)
    _require_int(spec.block_size_tokens, "block_size_tokens", min_value=1)
    _require_int(spec.num_tenants, "num_tenants", min_value=1)
    _require_float(
        spec.hot_tenant_share, "hot_tenant_share", min_value=0.0, max_value=1.0
    )
    if spec.prefix_tokens % spec.block_size_tokens != 0:
        raise ValueError("prefix_tokens must be divisible by block_size_tokens")


def _validate_request(req: InferenceRequest, config: ReplicaClusterConfig) -> int:
    _require_non_empty_str(req.request_id, "request_id")
    _require_float(req.arrival_ms, "arrival_ms", min_value=0.0)
    _require_int(req.uncached_suffix_tokens, "uncached_suffix_tokens", min_value=0)
    _require_int(req.decode_tokens, "decode_tokens", min_value=1)
    if not isinstance(req.prefix_blocks, tuple):
        raise ValueError("prefix_blocks must be a tuple of non-empty strings")
    for blk in req.prefix_blocks:
        _require_non_empty_str(blk, "prefix_blocks item")
    if len(set(req.prefix_blocks)) != len(req.prefix_blocks):
        raise ValueError(
            f"Request {req.request_id!r} has duplicate block hashes in prefix_blocks"
        )
    private_tokens = req.uncached_suffix_tokens + req.decode_tokens
    private_blocks = math.ceil(private_tokens / config.block_size_tokens)
    needed_blocks = len(req.prefix_blocks) + private_blocks
    if needed_blocks > config.kv_capacity_blocks:
        raise ValueError(
            f"Request {req.request_id!r} needs {needed_blocks} "
            f"KV blocks > replica kv_capacity_blocks={config.kv_capacity_blocks}"
        )
    return private_blocks


# ---------------------------------------------------------------------------
# Exercise 1: Discrete-Event Multi-Replica KV-Aware Router & Spillover
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PendingRequest:
    req: InferenceRequest
    private_blocks: int


@dataclass(frozen=True)
class _ActiveRequest:
    start_ms: float
    finish_ms: float
    prefix_blocks: tuple[str, ...]
    private_blocks: int


@dataclass
class _RoutingTally:
    ttft_ms: list[float] = field(default_factory=list)
    total_prompt_tokens: int = 0
    cached_prompt_tokens: int = 0


@dataclass
class _ProjectionState:
    """Read-only cloned state for projecting queue wait without mutating a replica."""

    active: list[_ActiveRequest]
    pinned: dict[str, int]
    private_blocks: int
    prefill_free_ms: float
    cached_keys: set[str]

    def retire_until(self, target_ms: float) -> None:
        remaining: list[_ActiveRequest] = []
        for item in self.active:
            if item.finish_ms <= target_ms + _TIME_EPS_MS:
                self.private_blocks -= item.private_blocks
                for blk in item.prefix_blocks:
                    rem = self.pinned.get(blk, 0) - 1
                    if rem <= 0:
                        self.pinned.pop(blk, None)
                    else:
                        self.pinned[blk] = rem
            else:
                remaining.append(item)
        self.active = remaining

    def earliest_start_ms(
        self, pending: _PendingRequest, config: ReplicaClusterConfig
    ) -> float:
        ready_ms = max(pending.req.arrival_ms, self.prefill_free_ms)
        while True:
            self.retire_until(ready_ms)
            new_prefix = sum(
                1 for blk in pending.req.prefix_blocks if blk not in self.pinned
            )
            projected_kv = (
                len(self.pinned)
                + new_prefix
                + self.private_blocks
                + pending.private_blocks
            )
            if (
                len(self.active) < config.max_active_requests
                and projected_kv <= config.kv_capacity_blocks
            ):
                return ready_ms
            next_finish = min(item.finish_ms for item in self.active)
            ready_ms = max(ready_ms, next_finish)

    def admit_virtual(
        self, pending: _PendingRequest, start_ms: float, config: ReplicaClusterConfig
    ) -> None:
        hit_blocks = 0
        for blk in pending.req.prefix_blocks:
            if blk not in self.cached_keys:
                break
            hit_blocks += 1
        unmatched_tokens = (
            len(pending.req.prefix_blocks) - hit_blocks
        ) * config.block_size_tokens + pending.req.uncached_suffix_tokens
        prefill_ms = (unmatched_tokens / config.prefill_tokens_per_s) * _MS_PER_SECOND
        first_token_ms = start_ms + prefill_ms
        # Teaching 1-step approximation (vLLM stats.py:641 excludes first token).
        finish_ms = first_token_ms + pending.req.decode_tokens * config.decode_step_ms
        for blk in pending.req.prefix_blocks:
            self.pinned[blk] = self.pinned.get(blk, 0) + 1
            self.cached_keys.add(blk)
        self.private_blocks += pending.private_blocks
        self.active.append(
            _ActiveRequest(
                start_ms=start_ms,
                finish_ms=finish_ms,
                prefix_blocks=pending.req.prefix_blocks,
                private_blocks=pending.private_blocks,
            )
        )
        self.prefill_free_ms = first_token_ms


@dataclass
class _ReplicaState:
    replica_id: int
    clock_ms: float = 0.0
    active: list[_ActiveRequest] = field(default_factory=list)
    waiting: deque[_PendingRequest] = field(default_factory=deque)
    prefix_cache: OrderedDict[str, None] = field(default_factory=OrderedDict)
    pinned_ref_cnt: dict[str, int] = field(default_factory=dict)
    active_private_blocks: int = 0
    prefill_free_ms: float = 0.0
    total_requests: int = 0
    peak_queue_depth: int = 0
    evictions: int = 0

    def retire_completed(self, now_ms: float) -> None:
        """Retire finished requests at now_ms and release prefix reference counts."""
        remaining: list[_ActiveRequest] = []
        for item in self.active:
            if item.finish_ms <= now_ms + _TIME_EPS_MS:
                self.active_private_blocks -= item.private_blocks
                for blk in item.prefix_blocks:
                    cnt = self.pinned_ref_cnt.get(blk, 0) - 1
                    if cnt <= 0:
                        self.pinned_ref_cnt.pop(blk, None)
                    else:
                        self.pinned_ref_cnt[blk] = cnt
            else:
                remaining.append(item)
        self.active = remaining

    def matched_prefix_blocks(self, prefix_blocks: tuple[str, ...]) -> int:
        """Count contiguous matched prefix blocks starting from block 0."""
        matched = 0
        for blk in prefix_blocks:
            if blk not in self.prefix_cache:
                break
            matched += 1
        return matched

    def active_kv_blocks(self) -> int:
        """Count currently pinned KV blocks (shared prefixes deduplicated)."""
        return len(self.pinned_ref_cnt) + self.active_private_blocks

    def can_admit_head(self, config: ReplicaClusterConfig) -> bool:
        """Return True if concurrency and KV capacity allow admitting waiting[0]."""
        if not self.waiting or len(self.active) >= config.max_active_requests:
            return False
        head = self.waiting[0]
        new_prefix = sum(
            1 for blk in head.req.prefix_blocks if blk not in self.pinned_ref_cnt
        )
        projected_kv = (
            len(self.pinned_ref_cnt)
            + new_prefix
            + self.active_private_blocks
            + head.private_blocks
        )
        return projected_kv <= config.kv_capacity_blocks

    def evict_lru_unpinned_to_fit(self, target_cache_blocks: int) -> None:
        """Evict unpinned leaf-first LRU blocks until cache fits target_cache_blocks."""
        if len(self.prefix_cache) <= target_cache_blocks:
            return
        candidates = [
            blk for blk in self.prefix_cache if blk not in self.pinned_ref_cnt
        ]
        for blk in candidates:
            if len(self.prefix_cache) <= target_cache_blocks:
                break
            self.prefix_cache.pop(blk, None)
            self.evictions += 1

    def admit_head(
        self, start_ms: float, config: ReplicaClusterConfig, tally: _RoutingTally
    ) -> None:
        """Pop waiting[0], update root-MRU/leaf-LRU cache, and start execution."""
        pending = self.waiting.popleft()
        req = pending.req
        hit_blocks = self.matched_prefix_blocks(req.prefix_blocks)
        cached_tokens = hit_blocks * config.block_size_tokens
        total_prompt = (
            len(req.prefix_blocks) * config.block_size_tokens
            + req.uncached_suffix_tokens
        )
        prefill_ms = (
            (total_prompt - cached_tokens) / config.prefill_tokens_per_s
        ) * _MS_PER_SECOND
        first_token_ms = start_ms + prefill_ms
        # Teaching 1-step approximation (vLLM stats.py:641 excludes first token).
        finish_ms = first_token_ms + req.decode_tokens * config.decode_step_ms

        # Touch in reverse order so leaf blocks sit at LRU front (evicted first)
        # while root prefix blocks remain at MRU tail (evicted last).
        for blk in reversed(req.prefix_blocks):
            self.pinned_ref_cnt[blk] = self.pinned_ref_cnt.get(blk, 0) + 1
            if blk in self.prefix_cache:
                self.prefix_cache.move_to_end(blk)
            else:
                self.prefix_cache[blk] = None
        self.active_private_blocks += pending.private_blocks

        allowed_prefix = max(0, config.kv_capacity_blocks - self.active_private_blocks)
        self.evict_lru_unpinned_to_fit(allowed_prefix)

        self.active.append(
            _ActiveRequest(
                start_ms=start_ms,
                finish_ms=finish_ms,
                prefix_blocks=req.prefix_blocks,
                private_blocks=pending.private_blocks,
            )
        )
        self.prefill_free_ms = first_token_ms
        tally.total_prompt_tokens += total_prompt
        tally.cached_prompt_tokens += cached_tokens
        tally.ttft_ms.append(first_token_ms - req.arrival_ms)

    def advance_to(
        self, target_ms: float, config: ReplicaClusterConfig, tally: _RoutingTally
    ) -> None:
        """Process all completions and FIFO admissions occurring up to target_ms."""
        while True:
            next_finish = min(
                (item.finish_ms for item in self.active), default=math.inf
            )
            next_admit = (
                max(self.clock_ms, self.waiting[0].req.arrival_ms, self.prefill_free_ms)
                if self.can_admit_head(config)
                else math.inf
            )
            next_ev = min(next_finish, next_admit)
            if not math.isfinite(next_ev) or next_ev > target_ms + _TIME_EPS_MS:
                if math.isfinite(target_ms):
                    self.clock_ms = max(self.clock_ms, target_ms)
                return
            self.clock_ms = next_ev
            if next_finish <= next_ev + _TIME_EPS_MS:
                self.retire_completed(next_ev)
            if (
                self.can_admit_head(config)
                and max(self.waiting[0].req.arrival_ms, self.prefill_free_ms)
                <= next_ev + _TIME_EPS_MS
            ):
                self.admit_head(next_ev, config, tally)

    def project_wait_ms(
        self, pending: _PendingRequest, config: ReplicaClusterConfig
    ) -> float:
        """Project queue wait for pending behind current active and waiting load."""
        proj = _ProjectionState(
            active=list(self.active),
            pinned=dict(self.pinned_ref_cnt),
            private_blocks=self.active_private_blocks,
            prefill_free_ms=self.prefill_free_ms,
            cached_keys=set(self.prefix_cache.keys()),
        )
        for queued in self.waiting:
            queued_start = proj.earliest_start_ms(queued, config)
            proj.admit_virtual(queued, queued_start, config)
        candidate_start = proj.earliest_start_ms(pending, config)
        return max(0.0, candidate_start - pending.req.arrival_ms)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / _PERCENT_SCALE) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _stable_prefix_hash_replica(
    prefix_blocks: tuple[str, ...], num_replicas: int
) -> int:
    key = "|".join(prefix_blocks).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:_HASH_PREFIX_BYTES], "big") % num_replicas


def _score_kv_aware_replica(
    replica: _ReplicaState,
    pending: _PendingRequest,
    config: ReplicaClusterConfig,
) -> float:
    hit_blocks = replica.matched_prefix_blocks(pending.req.prefix_blocks)
    unmatched_tokens = (
        len(pending.req.prefix_blocks) - hit_blocks
    ) * config.block_size_tokens + pending.req.uncached_suffix_tokens
    unmatched_prefill_ms = (
        unmatched_tokens / config.prefill_tokens_per_s
    ) * _MS_PER_SECOND
    wait_ms = replica.project_wait_ms(pending, config)
    kv_usage = replica.active_kv_blocks() / config.kv_capacity_blocks
    kv_penalty = config.gamma_kv_ms * kv_usage
    if kv_usage > config.kv_spillover_threshold:
        overflow = kv_usage - config.kv_spillover_threshold
        kv_penalty += config.gamma_kv_ms * _SPILLOVER_SLOPE_MULTIPLIER * overflow
    return (
        config.alpha_prefill_ms * unmatched_prefill_ms
        + config.beta_queue_ms * wait_ms
        + kv_penalty
    )


def _select_replica(
    replicas: Sequence[_ReplicaState],
    pending: _PendingRequest,
    req_index: int,
    config: ReplicaClusterConfig,
    policy: RoutingPolicy,
) -> _ReplicaState:
    if policy == "round_robin":
        return replicas[req_index % len(replicas)]
    if policy == "strict_prefix_hash":
        idx = _stable_prefix_hash_replica(pending.req.prefix_blocks, len(replicas))
        return replicas[idx]
    if policy == "least_kv_loaded":
        return min(
            replicas,
            key=lambda r: (
                len(r.waiting),
                r.active_kv_blocks(),
                len(r.active),
                r.replica_id,
            ),
        )
    return min(
        replicas,
        key=lambda r: (
            _score_kv_aware_replica(r, pending, config),
            r.total_requests,
            r.replica_id,
        ),
    )


def build_skewed_rag_workload(
    spec: SkewedWorkloadSpec | None = None,
) -> tuple[InferenceRequest, ...]:
    """Generate a deterministic skewed multi-tenant RAG request trace.

    Tenant 0 receives ``spec.hot_tenant_share`` of all traffic, while cold
    tenants ``1 .. spec.num_tenants - 1`` receive exact Zipf-1 weighted shares
    via deterministic smooth deficit-weighted round-robin (zero starvation).
    """
    resolved = SkewedWorkloadSpec() if spec is None else spec
    _validate_workload_spec(resolved)
    spec = resolved
    num_prefix_blocks = spec.prefix_tokens // spec.block_size_tokens
    tenant_prefixes = [
        tuple(f"tenant{t}:blk{b}" for b in range(num_prefix_blocks))
        for t in range(spec.num_tenants)
    ]

    cold_count = spec.num_tenants - 1
    raw_weights = [1.0 / (k + 1) for k in range(cold_count)]
    weight_sum = sum(raw_weights)
    zipf_probs = [w / weight_sum for w in raw_weights] if weight_sum > 0.0 else []
    cold_credits = [0.0] * cold_count

    inter_arrival_ms = _MS_PER_SECOND / spec.arrival_rate_qps
    hot_accum = 0.0
    requests: list[InferenceRequest] = []

    for i in range(spec.num_requests):
        hot_accum += spec.hot_tenant_share
        if cold_count == 0 or hot_accum >= 1.0 - _ACCUM_EPS:
            tenant_id = 0
            hot_accum -= 1.0
        else:
            for k in range(cold_count):
                cold_credits[k] += zipf_probs[k]
            best_k = max(range(cold_count), key=lambda k: (cold_credits[k], -k))
            cold_credits[best_k] -= 1.0
            tenant_id = 1 + best_k
        requests.append(
            InferenceRequest(
                request_id=f"req-{i:04d}-t{tenant_id}",
                arrival_ms=i * inter_arrival_ms,
                prefix_blocks=tenant_prefixes[tenant_id],
                uncached_suffix_tokens=spec.suffix_tokens,
                decode_tokens=spec.decode_tokens,
            )
        )
    return tuple(requests)


def simulate_cluster_routing(
    requests: Sequence[InferenceRequest],
    config: ReplicaClusterConfig,
    policy: RoutingPolicy,
) -> RoutingSimulationResult:
    """Simulate paged KV prefix caches, queues, and TTFT across R replicas."""
    if isinstance(requests, (str, bytes)):
        raise ValueError("requests must be a sequence of InferenceRequest")
    _validate_cluster_config(config)
    validated_policy = _validate_routing_policy(policy)

    validated_items = [
        (idx, _PendingRequest(req=req, private_blocks=_validate_request(req, config)))
        for idx, req in enumerate(requests)
    ]
    validated_items.sort(key=lambda pair: (pair[1].req.arrival_ms, pair[0]))

    replicas = [_ReplicaState(replica_id=r) for r in range(config.num_replicas)]
    tally = _RoutingTally()

    for seq_idx, (_, pending) in enumerate(validated_items):
        now_ms = pending.req.arrival_ms
        for replica in replicas:
            replica.advance_to(now_ms, config, tally)
        chosen = _select_replica(replicas, pending, seq_idx, config, validated_policy)
        chosen.waiting.append(pending)
        chosen.total_requests += 1
        chosen.advance_to(now_ms, config, tally)
        chosen.peak_queue_depth = max(chosen.peak_queue_depth, len(chosen.waiting))

    for replica in replicas:
        replica.advance_to(math.inf, config, tally)

    return _build_routing_result(validated_policy, replicas, tally, config.slo_ttft_ms)


def _build_routing_result(
    policy: RoutingPolicy,
    replicas: Sequence[_ReplicaState],
    tally: _RoutingTally,
    slo_ttft_ms: float,
) -> RoutingSimulationResult:
    total_reqs = len(tally.ttft_ms)
    sorted_ttft = sorted(tally.ttft_ms)
    counts = tuple(r.total_requests for r in replicas)
    peak_queues = [r.peak_queue_depth for r in replicas]
    mean_count = total_reqs / len(replicas) if total_reqs > 0 else 0.0
    imbalance = (max(counts) / mean_count) if mean_count > 0.0 else 1.0
    slo_ok = sum(1 for val in sorted_ttft if val <= slo_ttft_ms)
    hit_rate = (
        tally.cached_prompt_tokens / tally.total_prompt_tokens
        if tally.total_prompt_tokens > 0
        else 0.0
    )

    return RoutingSimulationResult(
        policy=policy,
        total_requests=total_reqs,
        total_prompt_tokens=tally.total_prompt_tokens,
        cached_prompt_tokens=tally.cached_prompt_tokens,
        prefill_tokens_saved=tally.cached_prompt_tokens,
        prefix_cache_hit_rate=hit_rate,
        mean_ttft_ms=(sum(sorted_ttft) / total_reqs) if total_reqs > 0 else 0.0,
        p50_ttft_ms=_percentile(sorted_ttft, _P50),
        p95_ttft_ms=_percentile(sorted_ttft, _P95),
        p99_ttft_ms=_percentile(sorted_ttft, _P99),
        slo_attainment_rate=(slo_ok / total_reqs) if total_reqs > 0 else 1.0,
        replica_request_counts=counts,
        max_replica_queue_depth=max(peak_queues) if peak_queues else 0,
        mean_replica_peak_queue=(
            sum(peak_queues) / len(peak_queues) if peak_queues else 0.0
        ),
        load_imbalance_ratio=imbalance,
        kv_evictions_total=sum(r.evictions for r in replicas),
    )


def compare_routing_policies(
    requests: Sequence[InferenceRequest],
    config: ReplicaClusterConfig,
    policies: Sequence[RoutingPolicy] = (
        "round_robin",
        "least_kv_loaded",
        "strict_prefix_hash",
        "kv_aware_load_balanced",
    ),
) -> tuple[RoutingSimulationResult, ...]:
    """Compare routing policies on identical multi-tenant traffic."""
    if isinstance(requests, (str, bytes)):
        raise ValueError("requests must be a sequence of InferenceRequest")
    if not policies:
        raise ValueError("policies must contain at least one routing policy")
    req_tuple = tuple(requests)
    return tuple(
        simulate_cluster_routing(req_tuple, config, policy) for policy in policies
    )


# ---------------------------------------------------------------------------
# Exercise 2: Cold Start, Diurnal Autoscaling, and $/1M Token Unit Economics
# ---------------------------------------------------------------------------


def compute_cold_start_latency(
    spec: ColdStartBreakdownSpec,
) -> ColdStartBreakdownResult:
    """Decompose replica cold-start latency into weight load, init, and CUDA Graph."""
    name = _require_non_empty_str(spec.scenario_name, "scenario_name")
    weight_gb = _require_float(spec.weight_size_gb, "weight_size_gb", min_value=0.0)
    bw = _require_float(
        spec.storage_bandwidth_gb_s, "storage_bandwidth_gb_s", strictly_positive=True
    )
    init_s = _require_float(
        spec.container_and_init_s, "container_and_init_s", min_value=0.0
    )
    graph_s = _require_float(
        spec.cuda_graph_capture_s, "cuda_graph_capture_s", min_value=0.0
    )
    weight_load_s = weight_gb / bw
    return ColdStartBreakdownResult(
        scenario_name=name,
        weight_load_s=weight_load_s,
        container_and_init_s=init_s,
        cuda_graph_capture_s=graph_s,
        total_cold_start_s=weight_load_s + init_s + graph_s,
    )


def _validate_diurnal_profile(profile: DiurnalTrafficProfile) -> None:
    _require_float(profile.duration_hours, "duration_hours", strictly_positive=True)
    _require_float(profile.step_seconds, "step_seconds", strictly_positive=True)
    _require_float(profile.base_qps, "base_qps", min_value=0.0)
    _require_float(profile.peak_qps, "peak_qps", min_value=profile.base_qps)
    _require_float(profile.spike_multiplier, "spike_multiplier", min_value=1.0)
    _require_float(profile.spike_start_hour, "spike_start_hour", min_value=0.0)
    _require_float(
        profile.spike_duration_minutes, "spike_duration_minutes", min_value=0.0
    )


def _validate_service_spec(service: ReplicaServiceSpec) -> None:
    _require_int(service.gpus_per_replica, "gpus_per_replica", min_value=1)
    _require_float(
        service.max_qps_per_replica, "max_qps_per_replica", strictly_positive=True
    )
    _require_float(service.slo_queue_wait_s, "slo_queue_wait_s", strictly_positive=True)
    _require_float(
        service.avg_request_service_s, "avg_request_service_s", strictly_positive=True
    )


def _validate_autoscaler_config(cfg: AutoscalerConfig) -> None:
    _require_non_empty_str(cfg.name, "name")
    if not isinstance(cfg.mode, str) or cfg.mode not in _VALID_AUTOSCALER_MODES:
        raise ValueError(f"Unsupported autoscaler mode: {cfg.mode!r}")
    _require_int(cfg.min_replicas, "min_replicas", min_value=1)
    _require_int(cfg.max_replicas, "max_replicas", min_value=cfg.min_replicas)
    _require_float(cfg.cold_start_s, "cold_start_s", min_value=0.0)
    _require_float(
        cfg.target_kv_util, "target_kv_util", strictly_positive=True, max_value=1.0
    )
    _require_float(
        cfg.scale_up_waiting_per_replica, "scale_up_waiting_per_replica", min_value=0.0
    )
    _require_float(cfg.scale_up_cooldown_s, "scale_up_cooldown_s", min_value=0.0)
    _require_float(cfg.scale_in_cooldown_s, "scale_in_cooldown_s", min_value=0.0)
    _require_float(cfg.graceful_drain_s, "graceful_drain_s", min_value=0.0)
    _require_int(cfg.max_scale_up_step, "max_scale_up_step", min_value=1)
    _require_int(cfg.max_scale_in_step, "max_scale_in_step", min_value=1)
    _require_float(cfg.lookahead_slope_gain, "lookahead_slope_gain", min_value=0.0)


def _validate_token_cost_input(inputs: TokenCostModelInput) -> None:
    _require_non_empty_str(inputs.scenario_name, "scenario_name")
    _require_float(
        inputs.gpu_hourly_rate_usd, "gpu_hourly_rate_usd", strictly_positive=True
    )
    _require_int(inputs.gpus_per_replica, "gpus_per_replica", min_value=1)
    _require_float(
        inputs.prefill_tok_per_s_per_replica,
        "prefill_tok_per_s_per_replica",
        strictly_positive=True,
    )
    _require_float(
        inputs.decode_tok_per_s_per_replica,
        "decode_tok_per_s_per_replica",
        strictly_positive=True,
    )
    _require_int(inputs.avg_input_tokens, "avg_input_tokens", min_value=1)
    _require_int(inputs.avg_output_tokens, "avg_output_tokens", min_value=1)
    _require_float(
        inputs.prefix_cache_hit_rate,
        "prefix_cache_hit_rate",
        min_value=0.0,
        max_value=1.0,
    )
    _require_float(
        inputs.avg_cluster_utilization,
        "avg_cluster_utilization",
        strictly_positive=True,
        max_value=1.0,
    )
    _require_float(
        inputs.pd_disaggregation_gain, "pd_disaggregation_gain", strictly_positive=True
    )


def diurnal_qps_at(time_s: float, profile: DiurnalTrafficProfile) -> float:
    """Evaluate arrival QPS at elapsed time_s along the 24-hour diurnal wave."""
    _require_float(time_s, "time_s", min_value=0.0)
    _validate_diurnal_profile(profile)
    hour = time_s / _SECONDS_PER_HOUR
    # Trough at 03:00, diurnal peak at 15:00.
    phase = _HALF * (
        1.0 - math.cos(2.0 * math.pi * (hour - _DIURNAL_TROUGH_HOUR) / _HOURS_PER_DAY)
    )
    qps = profile.base_qps + (profile.peak_qps - profile.base_qps) * phase
    spike_end = profile.spike_start_hour + (
        profile.spike_duration_minutes / _MINUTES_PER_HOUR
    )
    if profile.spike_start_hour <= hour < spike_end:
        qps *= profile.spike_multiplier
    return qps


@dataclass(frozen=True)
class _ScalingContext:
    service: ReplicaServiceSpec
    cfg: AutoscalerConfig


@dataclass
class _ScalingRuntime:
    ready: int
    starting: list[float] = field(default_factory=list)
    draining: list[float] = field(default_factory=list)
    queue: float = 0.0
    last_scale_up_s: float = float("-inf")
    last_scale_in_s: float = float("-inf")
    prev_qps: float = 0.0
    total_requests: float = 0.0
    served_requests: float = 0.0
    slo_violating: float = 0.0
    peak_queue: float = 0.0
    max_queue_wait_s: float = 0.0
    ready_gpu_s: float = 0.0
    starting_gpu_s: float = 0.0
    draining_gpu_s: float = 0.0
    ready_time_s: float = 0.0
    peak_ready: int = 0
    scale_up_events: int = 0
    scale_in_events: int = 0
    severed_streams: float = 0.0

    def transition_lifecycle(self, time_s: float) -> None:
        """Promote ready starting pods and retire drained pods at tick start."""
        newly_ready = sum(1 for ts in self.starting if ts <= time_s + _TIME_EPS_S)
        if newly_ready:
            self.ready += newly_ready
            self.starting = [ts for ts in self.starting if ts > time_s + _TIME_EPS_S]
        if self.draining:
            self.draining = [ts for ts in self.draining if ts > time_s + _TIME_EPS_S]

    def desired_replicas(self, qps: float, step_dt: float, ctx: _ScalingContext) -> int:
        if ctx.cfg.mode == "static":
            return ctx.cfg.min_replicas

        effective_qps = qps
        if ctx.cfg.mode == "proactive_hpa" and ctx.cfg.lookahead_slope_gain > 0.0:
            slope = max(0.0, (qps - self.prev_qps) / step_dt)
            horizon_s = max(ctx.cfg.cold_start_s, step_dt)
            effective_qps += ctx.cfg.lookahead_slope_gain * slope * horizon_s

        backlog_qps = self.queue / max(ctx.cfg.cold_start_s, step_dt)
        demand_qps = effective_qps + backlog_qps
        target_cap = ctx.service.max_qps_per_replica * ctx.cfg.target_kv_util
        desired = math.ceil(demand_qps / target_cap) if demand_qps > 0.0 else 0

        if (self.queue / self.ready) > ctx.cfg.scale_up_waiting_per_replica:
            desired = max(desired, self.ready + len(self.starting) + 1)

        return max(ctx.cfg.min_replicas, min(ctx.cfg.max_replicas, desired))

    def apply_action(
        self, action_time_s: float, qps: float, desired: int, ctx: _ScalingContext
    ) -> None:
        cfg = ctx.cfg
        service = ctx.service
        effective_total = self.ready + len(self.starting)
        if (
            desired > effective_total
            and (action_time_s - self.last_scale_up_s)
            >= cfg.scale_up_cooldown_s - _TIME_EPS_S
        ):
            delta = min(desired - effective_total, cfg.max_scale_up_step)
            self.starting.extend([action_time_s + cfg.cold_start_s] * delta)
            self.last_scale_up_s = action_time_s
            self.scale_up_events += 1
            return

        can_scale_in = (
            desired < self.ready
            and not self.starting
            and self.queue <= _QUEUE_EMPTY_EPS
            and (action_time_s - self.last_scale_in_s)
            >= cfg.scale_in_cooldown_s - _TIME_EPS_S
            and (action_time_s - self.last_scale_up_s)
            >= cfg.scale_in_cooldown_s - _TIME_EPS_S
        )
        if can_scale_in:
            delta = min(self.ready - desired, cfg.max_scale_in_step)
            self.ready -= delta
            if cfg.graceful_drain_s > 0.0:
                self.draining.extend([action_time_s + cfg.graceful_drain_s] * delta)
            if cfg.graceful_drain_s < service.avg_request_service_s:
                active_per_rep = (
                    min(service.max_qps_per_replica, qps / max(1, self.ready + delta))
                    * service.avg_request_service_s
                )
                severed_frac = 1.0 - (
                    cfg.graceful_drain_s / service.avg_request_service_s
                )
                self.severed_streams += delta * active_per_rep * severed_frac
            self.last_scale_in_s = action_time_s
            self.scale_in_events += 1


def simulate_autoscaling_diurnal(
    profile: DiurnalTrafficProfile,
    service: ReplicaServiceSpec,
    autoscaler: AutoscalerConfig,
) -> AutoscalingSimulationResult:
    """Simulate a 24-hour autoscaling control loop with cold start and draining."""
    _validate_diurnal_profile(profile)
    _validate_service_spec(service)
    _validate_autoscaler_config(autoscaler)

    total_s = profile.duration_hours * _SECONDS_PER_HOUR
    dt_s = profile.step_seconds
    ctx = _ScalingContext(service=service, cfg=autoscaler)
    state = _ScalingRuntime(
        ready=autoscaler.min_replicas,
        prev_qps=diurnal_qps_at(0.0, profile),
        peak_ready=autoscaler.min_replicas,
    )

    time_s = 0.0
    while time_s < total_s - _TIME_EPS_S:
        step_dt = min(dt_s, total_s - time_s)
        state.transition_lifecycle(time_s)

        qps = diurnal_qps_at(time_s, profile)
        arrivals = qps * step_dt
        ready_cap_qps = state.ready * service.max_qps_per_replica
        served = min(state.queue + arrivals, ready_cap_qps * step_dt)
        state.queue = max(0.0, state.queue + arrivals - served)

        wait_s = state.queue / ready_cap_qps
        if wait_s > service.slo_queue_wait_s:
            state.slo_violating += arrivals
        state.total_requests += arrivals
        state.served_requests += served
        state.peak_queue = max(state.peak_queue, state.queue)
        state.max_queue_wait_s = max(state.max_queue_wait_s, wait_s)

        state.ready_gpu_s += state.ready * service.gpus_per_replica * step_dt
        state.starting_gpu_s += len(state.starting) * service.gpus_per_replica * step_dt
        state.draining_gpu_s += len(state.draining) * service.gpus_per_replica * step_dt
        state.ready_time_s += state.ready * step_dt
        state.peak_ready = max(state.peak_ready, state.ready)

        action_time_s = time_s + step_dt
        desired = state.desired_replicas(qps, step_dt, ctx)
        state.apply_action(action_time_s, qps, desired, ctx)
        state.prev_qps = qps
        time_s = action_time_s

    return _finalize_autoscaling_result(autoscaler.name, state, service, total_s)


def _finalize_autoscaling_result(
    config_name: str,
    state: _ScalingRuntime,
    service: ReplicaServiceSpec,
    total_s: float,
) -> AutoscalingSimulationResult:
    total_gpu_s = state.ready_gpu_s + state.starting_gpu_s + state.draining_gpu_s
    total_billed_cap_reqs = (
        total_gpu_s / service.gpus_per_replica
    ) * service.max_qps_per_replica
    avg_util = (
        state.served_requests / total_billed_cap_reqs
        if total_billed_cap_reqs > 0.0
        else 0.0
    )
    slo_viol_rate = (
        state.slo_violating / state.total_requests
        if state.total_requests > 0.0
        else 0.0
    )
    return AutoscalingSimulationResult(
        config_name=config_name,
        total_requests=state.total_requests,
        served_requests=state.served_requests,
        slo_violating_requests=state.slo_violating,
        slo_violation_rate=slo_viol_rate,
        peak_queue_requests=state.peak_queue,
        max_queue_wait_s=state.max_queue_wait_s,
        total_gpu_hours=total_gpu_s / _SECONDS_PER_HOUR,
        wasted_cold_start_gpu_hours=state.starting_gpu_s / _SECONDS_PER_HOUR,
        wasted_draining_gpu_hours=state.draining_gpu_s / _SECONDS_PER_HOUR,
        avg_ready_replicas=state.ready_time_s / total_s,
        peak_ready_replicas=state.peak_ready,
        avg_utilization=avg_util,
        scale_up_events=state.scale_up_events,
        scale_in_events=state.scale_in_events,
        severed_streams_estimate=state.severed_streams,
    )


def compute_cost_per_million_tokens(
    inputs: TokenCostModelInput,
) -> TokenCostModelResult:
    """Compute input, output, and blended $/1M token unit economics."""
    _validate_token_cost_input(inputs)
    replica_hr_cost = inputs.gpus_per_replica * inputs.gpu_hourly_rate_usd
    replica_s_cost = replica_hr_cost / _SECONDS_PER_HOUR

    denom_scale = inputs.pd_disaggregation_gain * inputs.avg_cluster_utilization
    sec_per_in_tok = (1.0 - inputs.prefix_cache_hit_rate) / (
        inputs.prefill_tok_per_s_per_replica * denom_scale
    )
    sec_per_out_tok = 1.0 / (inputs.decode_tok_per_s_per_replica * denom_scale)

    input_cost_1m = _ONE_MILLION * sec_per_in_tok * replica_s_cost
    output_cost_1m = _ONE_MILLION * sec_per_out_tok * replica_s_cost

    req_prefill_s = inputs.avg_input_tokens * sec_per_in_tok
    req_decode_s = inputs.avg_output_tokens * sec_per_out_tok
    req_total_s = req_prefill_s + req_decode_s

    total_tokens_per_req = inputs.avg_input_tokens + inputs.avg_output_tokens
    blended_cost_1m = (
        (req_total_s * replica_s_cost) / total_tokens_per_req
    ) * _ONE_MILLION
    out_to_in_ratio: float | None = (
        output_cost_1m / input_cost_1m if input_cost_1m > 0.0 else None
    )
    eff_tok_per_s_per_gpu = (
        total_tokens_per_req / req_total_s
    ) / inputs.gpus_per_replica

    return TokenCostModelResult(
        scenario_name=inputs.scenario_name,
        replica_hourly_cost_usd=replica_hr_cost,
        input_cost_per_1m_usd=input_cost_1m,
        output_cost_per_1m_usd=output_cost_1m,
        blended_cost_per_1m_usd=blended_cost_1m,
        output_to_input_cost_ratio=out_to_in_ratio,
        prefill_cost_share=req_prefill_s / req_total_s,
        decode_cost_share=req_decode_s / req_total_s,
        effective_total_tok_per_s_per_gpu=eff_tok_per_s_per_gpu,
    )


# ---------------------------------------------------------------------------
# Serialization helpers and standard CPU benchmark suites
# ---------------------------------------------------------------------------


def _routing_to_dict(res: RoutingSimulationResult) -> RoutingResultDict:
    return {
        "policy": res.policy,
        "total_requests": res.total_requests,
        "total_prompt_tokens": res.total_prompt_tokens,
        "cached_prompt_tokens": res.cached_prompt_tokens,
        "prefill_tokens_saved": res.prefill_tokens_saved,
        "prefix_cache_hit_rate": round(res.prefix_cache_hit_rate, _ROUND_RATE),
        "mean_ttft_ms": round(res.mean_ttft_ms, _ROUND_MS),
        "p50_ttft_ms": round(res.p50_ttft_ms, _ROUND_MS),
        "p95_ttft_ms": round(res.p95_ttft_ms, _ROUND_MS),
        "p99_ttft_ms": round(res.p99_ttft_ms, _ROUND_MS),
        "slo_attainment_rate": round(res.slo_attainment_rate, _ROUND_RATE),
        "replica_request_counts": list(res.replica_request_counts),
        "max_replica_queue_depth": res.max_replica_queue_depth,
        "mean_replica_peak_queue": round(res.mean_replica_peak_queue, _ROUND_MS),
        "load_imbalance_ratio": round(res.load_imbalance_ratio, _ROUND_RATIO),
        "kv_evictions_total": res.kv_evictions_total,
    }


def _cold_start_to_dict(res: ColdStartBreakdownResult) -> ColdStartDict:
    return {
        "scenario_name": res.scenario_name,
        "weight_load_s": round(res.weight_load_s, _ROUND_MS),
        "container_and_init_s": round(res.container_and_init_s, _ROUND_MS),
        "cuda_graph_capture_s": round(res.cuda_graph_capture_s, _ROUND_MS),
        "total_cold_start_s": round(res.total_cold_start_s, _ROUND_MS),
    }


def _autoscaling_to_dict(res: AutoscalingSimulationResult) -> AutoscalingResultDict:
    return {
        "config_name": res.config_name,
        "total_requests": round(res.total_requests, _ROUND_REQS),
        "served_requests": round(res.served_requests, _ROUND_REQS),
        "slo_violating_requests": round(res.slo_violating_requests, _ROUND_REQS),
        "slo_violation_rate": round(res.slo_violation_rate, _ROUND_RATE),
        "peak_queue_requests": round(res.peak_queue_requests, _ROUND_REQS),
        "max_queue_wait_s": round(res.max_queue_wait_s, _ROUND_MS),
        "total_gpu_hours": round(res.total_gpu_hours, _ROUND_MS),
        "wasted_cold_start_gpu_hours": round(
            res.wasted_cold_start_gpu_hours, _ROUND_MS
        ),
        "wasted_draining_gpu_hours": round(res.wasted_draining_gpu_hours, _ROUND_MS),
        "avg_ready_replicas": round(res.avg_ready_replicas, _ROUND_MS),
        "peak_ready_replicas": res.peak_ready_replicas,
        "avg_utilization": round(res.avg_utilization, _ROUND_RATE),
        "scale_up_events": res.scale_up_events,
        "scale_in_events": res.scale_in_events,
        "severed_streams_estimate": round(res.severed_streams_estimate, _ROUND_MS),
    }


def _token_cost_to_dict(res: TokenCostModelResult) -> TokenCostDict:
    return {
        "scenario_name": res.scenario_name,
        "replica_hourly_cost_usd": round(res.replica_hourly_cost_usd, _ROUND_USD),
        "input_cost_per_1m_usd": round(res.input_cost_per_1m_usd, _ROUND_USD),
        "output_cost_per_1m_usd": round(res.output_cost_per_1m_usd, _ROUND_USD),
        "blended_cost_per_1m_usd": round(res.blended_cost_per_1m_usd, _ROUND_USD),
        "output_to_input_cost_ratio": (
            round(res.output_to_input_cost_ratio, _ROUND_RATIO)
            if res.output_to_input_cost_ratio is not None
            else None
        ),
        "prefill_cost_share": round(res.prefill_cost_share, _ROUND_RATE),
        "decode_cost_share": round(res.decode_cost_share, _ROUND_RATE),
        "effective_total_tok_per_s_per_gpu": round(
            res.effective_total_tok_per_s_per_gpu, _ROUND_MS
        ),
    }


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run the standard Exercise 1 multi-replica routing comparison suite."""
    config = ReplicaClusterConfig()
    spec = SkewedWorkloadSpec(block_size_tokens=config.block_size_tokens)
    workload = build_skewed_rag_workload(spec)
    results = compare_routing_policies(workload, config)
    return {
        "workload_summary": {
            "num_replicas": config.num_replicas,
            "num_requests": len(workload),
            "arrival_rate_qps": spec.arrival_rate_qps,
            "prefix_tokens": spec.prefix_tokens,
            "suffix_tokens": spec.suffix_tokens,
            "decode_tokens": spec.decode_tokens,
            "num_tenants": spec.num_tenants,
            "hot_tenant_share": spec.hot_tenant_share,
            "slo_ttft_ms": config.slo_ttft_ms,
        },
        "policies": [_routing_to_dict(item) for item in results],
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run the standard Exercise 2 cold-start, autoscaling, and cost suite."""
    cold_results = [compute_cold_start_latency(spec) for spec in _EX2_COLD_START_SPECS]
    scaling_results = [
        simulate_autoscaling_diurnal(_EX2_DIURNAL_PROFILE, _EX2_SERVICE_SPEC, cfg)
        for cfg in _EX2_AUTOSCALER_CONFIGS
    ]
    cost_results = [
        compute_cost_per_million_tokens(item) for item in _EX2_TOKEN_COST_INPUTS
    ]
    return {
        "cold_start_comparisons": [_cold_start_to_dict(r) for r in cold_results],
        "autoscaling_comparisons": [_autoscaling_to_dict(r) for r in scaling_results],
        "token_cost_comparisons": [_token_cost_to_dict(r) for r in cost_results],
    }
