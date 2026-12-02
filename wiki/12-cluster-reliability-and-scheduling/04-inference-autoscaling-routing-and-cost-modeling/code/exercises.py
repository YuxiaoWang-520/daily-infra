"""Section 12.04 starter exercises: routing, autoscaling, and cost modeling.

Complete the functions marked with ``NotImplementedError`` using only the Python
standard library. All shared type aliases, dataclasses, and ``TypedDict`` schemas
defined here are imported and re-exported directly by ``answers.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

RoutingPolicy = Literal[
    "round_robin",
    "least_kv_loaded",
    "strict_prefix_hash",
    "kv_aware_load_balanced",
]

AutoscalerMode = Literal["static", "reactive_hpa", "proactive_hpa"]


@dataclass(frozen=True)
class InferenceRequest:
    """Single multi-turn or RAG inference request with block-level prefix hashes."""

    request_id: str
    arrival_ms: float
    prefix_blocks: tuple[str, ...]
    uncached_suffix_tokens: int
    decode_tokens: int


@dataclass(frozen=True)
class SkewedWorkloadSpec:
    """Parameters for building a deterministic skewed multi-tenant RAG trace."""

    num_requests: int = 240
    arrival_rate_qps: float = 24.0
    prefix_tokens: int = 4096
    suffix_tokens: int = 512
    decode_tokens: int = 256
    block_size_tokens: int = 16
    num_tenants: int = 12
    hot_tenant_share: float = 0.40


@dataclass(frozen=True)
class ReplicaClusterConfig:
    """Multi-replica inference cluster hardware, KV pool, and routing settings."""

    num_replicas: int = 8
    block_size_tokens: int = 16
    kv_capacity_blocks: int = 2048
    prefill_tokens_per_s: float = 14_000.0
    decode_step_ms: float = 20.0
    max_active_requests: int = 24
    slo_ttft_ms: float = 800.0
    alpha_prefill_ms: float = 1.0
    beta_queue_ms: float = 1.3
    gamma_kv_ms: float = 500.0
    kv_spillover_threshold: float = 0.78


@dataclass(frozen=True)
class RoutingSimulationResult:
    """Aggregated routing, prefix-cache reuse, queue balance, and TTFT SLO metrics."""

    policy: RoutingPolicy
    total_requests: int
    total_prompt_tokens: int
    cached_prompt_tokens: int
    prefill_tokens_saved: int
    prefix_cache_hit_rate: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    slo_attainment_rate: float
    replica_request_counts: tuple[int, ...]
    max_replica_queue_depth: int
    mean_replica_peak_queue: float
    load_imbalance_ratio: float
    kv_evictions_total: int


@dataclass(frozen=True)
class ColdStartBreakdownSpec:
    """Model weight transfer and engine warmup stage inputs for one replica."""

    scenario_name: str
    weight_size_gb: float
    storage_bandwidth_gb_s: float
    container_and_init_s: float
    cuda_graph_capture_s: float


@dataclass(frozen=True)
class ColdStartBreakdownResult:
    """Decomposed replica cold-start latency stages."""

    scenario_name: str
    weight_load_s: float
    container_and_init_s: float
    cuda_graph_capture_s: float
    total_cold_start_s: float


@dataclass(frozen=True)
class DiurnalTrafficProfile:
    """24-hour diurnal arrival rate profile with an optional sudden traffic spike."""

    duration_hours: float = 24.0
    step_seconds: float = 10.0
    base_qps: float = 12.0
    peak_qps: float = 48.0
    spike_multiplier: float = 3.0
    spike_start_hour: float = 9.0
    spike_duration_minutes: float = 15.0


@dataclass(frozen=True)
class ReplicaServiceSpec:
    """Per-replica serving capacity, GPU count, and SLO queue wait budget."""

    gpus_per_replica: int = 4
    max_qps_per_replica: float = 4.5
    slo_queue_wait_s: float = 1.0
    avg_request_service_s: float = 5.0


@dataclass(frozen=True)
class AutoscalerConfig:
    """Autoscaling control-loop parameters including cold start and draining."""

    name: str
    mode: AutoscalerMode
    min_replicas: int
    max_replicas: int
    cold_start_s: float
    target_kv_util: float
    scale_up_waiting_per_replica: float
    scale_up_cooldown_s: float
    scale_in_cooldown_s: float
    graceful_drain_s: float
    max_scale_up_step: int = 6
    max_scale_in_step: int = 2
    lookahead_slope_gain: float = 0.0


@dataclass(frozen=True)
class AutoscalingSimulationResult:
    """24-hour autoscaling outcome: GPU-hours, utilization, SLO, and churn."""

    config_name: str
    total_requests: float
    served_requests: float
    slo_violating_requests: float
    slo_violation_rate: float
    peak_queue_requests: float
    max_queue_wait_s: float
    total_gpu_hours: float
    wasted_cold_start_gpu_hours: float
    wasted_draining_gpu_hours: float
    avg_ready_replicas: float
    peak_ready_replicas: int
    avg_utilization: float
    scale_up_events: int
    scale_in_events: int
    severed_streams_estimate: float


@dataclass(frozen=True)
class TokenCostModelInput:
    """Parameterized unit-economics inputs for $/1M token cost modeling."""

    scenario_name: str
    gpu_hourly_rate_usd: float
    gpus_per_replica: int
    prefill_tok_per_s_per_replica: float
    decode_tok_per_s_per_replica: float
    avg_input_tokens: int
    avg_output_tokens: int
    prefix_cache_hit_rate: float
    avg_cluster_utilization: float
    pd_disaggregation_gain: float = 1.0


@dataclass(frozen=True)
class TokenCostModelResult:
    """Decomposed $/1M token economics across input, output, and blended workloads."""

    scenario_name: str
    replica_hourly_cost_usd: float
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    blended_cost_per_1m_usd: float
    output_to_input_cost_ratio: float | None
    prefill_cost_share: float
    decode_cost_share: float
    effective_total_tok_per_s_per_gpu: float


class RoutingResultDict(TypedDict):
    """JSON-serializable projection of RoutingSimulationResult."""

    policy: RoutingPolicy
    total_requests: int
    total_prompt_tokens: int
    cached_prompt_tokens: int
    prefill_tokens_saved: int
    prefix_cache_hit_rate: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    slo_attainment_rate: float
    replica_request_counts: list[int]
    max_replica_queue_depth: int
    mean_replica_peak_queue: float
    load_imbalance_ratio: float
    kv_evictions_total: int


class ColdStartDict(TypedDict):
    """JSON-serializable projection of ColdStartBreakdownResult."""

    scenario_name: str
    weight_load_s: float
    container_and_init_s: float
    cuda_graph_capture_s: float
    total_cold_start_s: float


class AutoscalingResultDict(TypedDict):
    """JSON-serializable projection of AutoscalingSimulationResult."""

    config_name: str
    total_requests: float
    served_requests: float
    slo_violating_requests: float
    slo_violation_rate: float
    peak_queue_requests: float
    max_queue_wait_s: float
    total_gpu_hours: float
    wasted_cold_start_gpu_hours: float
    wasted_draining_gpu_hours: float
    avg_ready_replicas: float
    peak_ready_replicas: int
    avg_utilization: float
    scale_up_events: int
    scale_in_events: int
    severed_streams_estimate: float


class TokenCostDict(TypedDict):
    """JSON-serializable projection of TokenCostModelResult."""

    scenario_name: str
    replica_hourly_cost_usd: float
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    blended_cost_per_1m_usd: float
    output_to_input_cost_ratio: float | None
    prefill_cost_share: float
    decode_cost_share: float
    effective_total_tok_per_s_per_gpu: float


class Exercise1SuiteReport(TypedDict):
    """Structured output of Exercise 1 routing benchmark suite."""

    workload_summary: dict[str, float | int]
    policies: list[RoutingResultDict]


class Exercise2SuiteReport(TypedDict):
    """Structured output of Exercise 2 cold-start, autoscaling, and cost suite."""

    cold_start_comparisons: list[ColdStartDict]
    autoscaling_comparisons: list[AutoscalingResultDict]
    token_cost_comparisons: list[TokenCostDict]


def build_skewed_rag_workload(
    spec: SkewedWorkloadSpec | None = None,
) -> tuple[InferenceRequest, ...]:
    """Generate a deterministic skewed multi-tenant RAG request trace."""
    raise NotImplementedError("Implement Exercise 1 skewed RAG trace builder.")


def simulate_cluster_routing(
    requests: Sequence[InferenceRequest],
    config: ReplicaClusterConfig,
    policy: RoutingPolicy,
) -> RoutingSimulationResult:
    """Simulate paged KV prefix caches, queues, and TTFT across R replicas."""
    raise NotImplementedError("Implement Exercise 1 cluster routing simulator.")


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
    raise NotImplementedError("Implement Exercise 1 policy comparison.")


def compute_cold_start_latency(
    spec: ColdStartBreakdownSpec,
) -> ColdStartBreakdownResult:
    """Decompose replica cold-start latency into weight load, init, and CUDA Graph."""
    raise NotImplementedError("Implement Exercise 2 cold-start breakdown.")


def diurnal_qps_at(time_s: float, profile: DiurnalTrafficProfile) -> float:
    """Evaluate arrival QPS at elapsed time_s along the 24-hour diurnal wave."""
    raise NotImplementedError("Implement Exercise 2 diurnal traffic function.")


def simulate_autoscaling_diurnal(
    profile: DiurnalTrafficProfile,
    service: ReplicaServiceSpec,
    autoscaler: AutoscalerConfig,
) -> AutoscalingSimulationResult:
    """Simulate a 24-hour autoscaling control loop with cold start and draining."""
    raise NotImplementedError("Implement Exercise 2 diurnal autoscaling simulator.")


def compute_cost_per_million_tokens(
    inputs: TokenCostModelInput,
) -> TokenCostModelResult:
    """Compute input, output, and blended $/1M token unit economics."""
    raise NotImplementedError("Implement Exercise 2 $/1M token cost model.")


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run the standard Exercise 1 multi-replica routing comparison suite."""
    raise NotImplementedError("Implement Exercise 1 suite runner.")


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run the standard Exercise 2 cold-start, autoscaling, and cost suite."""
    raise NotImplementedError("Implement Exercise 2 suite runner.")
