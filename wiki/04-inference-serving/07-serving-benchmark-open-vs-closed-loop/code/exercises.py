"""Starter templates for Section 04.07 exercises (Open vs Closed-Loop Serving Benchmarks)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ServerSpec:
    """Simplified multi-slot streaming inference server specification."""

    num_slots: int
    prefill_ms: float
    decode_step_ms: float
    output_tokens: int


@dataclass(frozen=True)
class OpenLoopWorkload:
    """Open-loop arrival workload specification."""

    num_requests: int
    request_rate_rps: float
    burstiness: float = 1.0
    max_concurrency: int | None = None
    seed: int = 42
    normalize_duration: bool = False
    custom_arrivals_s: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SimulatedRequest:
    """Per-request timing trace emitted by the Exercise 1 discrete-event simulator."""

    request_id: str
    scheduled_arrival_s: float
    sent_s: float
    service_start_s: float
    first_token_s: float
    finish_s: float
    output_tokens: int
    itl_ms: tuple[float, ...]

    @property
    def client_queue_ms(self) -> float:
        """Delay waiting at the client-side concurrency semaphore (ms)."""
        return (self.sent_s - self.scheduled_arrival_s) * 1000.0

    @property
    def ttft_ms(self) -> float:
        """User-perceived TTFT from scheduled arrival to first token (ms)."""
        return (self.first_token_s - self.scheduled_arrival_s) * 1000.0

    @property
    def in_flight_ttft_ms(self) -> float:
        """Client-reported TTFT measured only after sending the request (ms)."""
        return (self.first_token_s - self.sent_s) * 1000.0

    @property
    def e2el_ms(self) -> float:
        """User-perceived end-to-end latency from scheduled arrival to completion (ms)."""
        return (self.finish_s - self.scheduled_arrival_s) * 1000.0

    @property
    def in_flight_e2el_ms(self) -> float:
        """Client-reported E2EL measured only after sending the request (ms)."""
        return (self.finish_s - self.sent_s) * 1000.0

    @property
    def tpot_ms(self) -> float:
        """Per-request mean time per output token excluding first token (ms)."""
        if self.output_tokens <= 1:
            return 0.0
        return ((self.finish_s - self.first_token_s) * 1000.0) / (
            self.output_tokens - 1
        )


@dataclass(frozen=True)
class LatencyPercentiles:
    """Summary latency statistics in milliseconds."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregated metrics and Little's Law check for a simulated run."""

    completed: int
    duration_s: float
    throughput_rps: float
    ttft: LatencyPercentiles
    in_flight_ttft: LatencyPercentiles
    tpot: LatencyPercentiles
    itl: LatencyPercentiles
    e2el: LatencyPercentiles
    in_flight_e2el: LatencyPercentiles
    client_queue: LatencyPercentiles
    littles_law_time_avg_l: float
    littles_law_lambda_w: float
    littles_law_rel_error: float


@dataclass(frozen=True)
class SLOConfig:
    """Service-level objective thresholds and attainment gate."""

    max_ttft_ms: float
    max_tpot_ms: float
    max_itl_ms: float
    max_e2el_ms: float | None = None
    min_attainment_ratio: float = 0.90


@dataclass(frozen=True)
class RequestTraceRecord:
    """Request trace record used by Exercise 2 Goodput and capacity analysis."""

    request_id: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    itl_ms: tuple[float, ...]
    e2el_ms: float

    @property
    def tpot_ms(self) -> float:
        """Mean per-output-token latency excluding the first token (ms)."""
        if self.output_tokens <= 1:
            return 0.0
        return (self.e2el_ms - self.ttft_ms) / (self.output_tokens - 1)

    @property
    def max_itl_ms(self) -> float:
        """Maximum single inter-token latency within this request (ms)."""
        return max(self.itl_ms) if self.itl_ms else 0.0


@dataclass(frozen=True)
class GoodputReport:
    """Comparison of raw throughput, request-level Goodput, and strict ITL Goodput."""

    total_requests: int
    duration_s: float
    raw_request_throughput_rps: float
    raw_output_token_throughput_tps: float
    request_level_good_count: int
    request_level_attainment: float
    request_level_goodput_rps: float
    token_level_good_count: int
    token_level_attainment: float
    token_level_goodput_rps: float
    masked_by_tpot_request_ids: tuple[str, ...]
    p99_ttft_ms: float
    p99_tpot_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    p99_e2el_ms: float
    meets_request_slo_gate: bool
    meets_strict_itl_slo_gate: bool


@dataclass(frozen=True)
class ContinuousBatchingModel:
    """Iteration-level Continuous Batching + Chunked Prefill latency model for one replica."""

    max_batch_requests: int
    max_tokens_per_step: int
    base_step_ms: float
    per_decode_token_ms: float
    per_prefill_token_ms: float
    prefix_cache_hit_ratio: float = 0.0


@dataclass(frozen=True)
class SweepPoint:
    """Single arrival-rate operating point evaluated during capacity planning."""

    arrival_rate_rps: float
    report: GoodputReport


@dataclass(frozen=True)
class CapacityPlan:
    """Replica sizing output comparing naive raw-throughput vs SLO-constrained Goodput."""

    target_peak_qps: float
    headroom_ratio: float
    max_raw_throughput_rps: float
    max_request_goodput_rps: float | None
    max_strict_itl_goodput_rps: float | None
    naive_replicas_from_raw: int
    safe_replicas_from_request_goodput: int | None
    safe_replicas_from_strict_itl_goodput: int | None
    sweep: tuple[SweepPoint, ...]


def advance_with_stalls(
    start_s: float,
    work_s: float,
    stalls: Sequence[tuple[float, float]] = (),
) -> float:
    """Return completion timestamp after executing `work_s` of active time around `stalls`."""
    raise NotImplementedError("Implement advance_with_stalls in Exercise 1.")


def simulate_open_loop(
    server: ServerSpec,
    workload: OpenLoopWorkload,
    stalls: Sequence[tuple[float, float]] = (),
) -> list[SimulatedRequest]:
    """Simulate an open-loop arrival stream (with optional client concurrency semaphore)."""
    raise NotImplementedError("Implement simulate_open_loop in Exercise 1.")


def simulate_closed_loop(
    server: ServerSpec,
    num_requests: int,
    concurrency: int,
    think_time_s: float = 0.0,
    stalls: Sequence[tuple[float, float]] = (),
) -> list[SimulatedRequest]:
    """Simulate a closed-loop benchmark with fixed `concurrency` workers."""
    raise NotImplementedError("Implement simulate_closed_loop in Exercise 1.")


def summarize_simulation(
    records: Sequence[SimulatedRequest],
    window_start_s: float | None = None,
    window_end_s: float | None = None,
) -> SimulationSummary:
    """Compute latency percentiles, throughput, and Little's Law verification."""
    raise NotImplementedError("Implement summarize_simulation in Exercise 1.")


def evaluate_goodput(
    records: Sequence[RequestTraceRecord],
    slo: SLOConfig,
    duration_s: float | None = None,
) -> GoodputReport:
    """Evaluate raw throughput, request-level Goodput, strict ITL Goodput, and masked stalls."""
    raise NotImplementedError("Implement evaluate_goodput in Exercise 2.")


def simulate_continuous_batching_replica(
    model: ContinuousBatchingModel,
    arrival_rate_rps: float,
    num_requests: int,
    prompt_lengths: Sequence[int],
    output_lengths: Sequence[int],
    burstiness: float = 1.0,
    warmup_requests: int = 0,
    cooldown_requests: int = 0,
    seed: int = 42,
) -> tuple[list[RequestTraceRecord], float]:
    """Simulate one Continuous Batching replica under open-loop arrivals and return steady-state trace."""
    raise NotImplementedError(
        "Implement simulate_continuous_batching_replica in Exercise 2."
    )


def plan_replica_capacity(
    model: ContinuousBatchingModel,
    slo: SLOConfig,
    candidate_rates_rps: Sequence[float],
    target_peak_qps: float,
    prompt_lengths: Sequence[int],
    output_lengths: Sequence[int],
    headroom_ratio: float = 0.20,
    burstiness: float = 1.0,
    num_requests: int = 240,
    warmup_requests: int = 40,
    cooldown_requests: int = 40,
    seed: int = 42,
) -> CapacityPlan:
    """Sweep arrival rates to compare naive raw-throughput sizing against SLO Goodput sizing."""
    raise NotImplementedError("Implement plan_replica_capacity in Exercise 2.")
