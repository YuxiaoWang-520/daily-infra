"""Reference implementations for Section 04.07 exercises.

Exercise 1: Discrete-event Open-Loop vs Closed-Loop simulator reproducing
Coordinated Omission, Gamma burstiness, client semaphore queueing, and exact
Little's Law verification.

Exercise 2: SLO Goodput evaluator (raw throughput vs request-level Goodput vs
strict token-level ITL Goodput with TPOT-masked stall detection) and
Continuous Batching capacity planner.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from exercises import (
    CapacityPlan,
    ContinuousBatchingModel,
    GoodputReport,
    LatencyPercentiles,
    OpenLoopWorkload,
    RequestTraceRecord,
    ServerSpec,
    SimulatedRequest,
    SimulationSummary,
    SLOConfig,
    SweepPoint,
)

_EPS = 1e-12


def _validate_finite_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _validate_server(server: ServerSpec) -> None:
    if server.num_slots <= 0:
        raise ValueError(f"num_slots must be > 0, got {server.num_slots}")
    _validate_finite_positive("prefill_ms", server.prefill_ms)
    _validate_finite_non_negative("decode_step_ms", server.decode_step_ms)
    if server.output_tokens <= 0:
        raise ValueError(f"output_tokens must be >= 1, got {server.output_tokens}")
    if server.output_tokens > 1 and server.decode_step_ms <= 0.0:
        raise ValueError("decode_step_ms must be > 0 when output_tokens > 1")


def _validate_stalls(
    stalls: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    validated: list[tuple[float, float]] = []
    prev_end = -math.inf
    for idx, (start_s, end_s) in enumerate(stalls):
        _validate_finite_non_negative(f"stalls[{idx}].start", start_s)
        _validate_finite_non_negative(f"stalls[{idx}].end", end_s)
        if end_s <= start_s:
            raise ValueError(
                f"stalls[{idx}] must have end > start, got ({start_s}, {end_s})"
            )
        if start_s < prev_end - _EPS:
            raise ValueError(
                f"stalls must be sorted and non-overlapping, got {start_s} < {prev_end}"
            )
        validated.append((start_s, end_s))
        prev_end = end_s
    return tuple(validated)


def build_periodic_stalls(
    period_s: float,
    duration_s: float,
    horizon_s: float,
    first_stall_s: float | None = None,
) -> tuple[tuple[float, float], ...]:
    """Generate non-overlapping periodic stall windows up to `horizon_s`."""
    _validate_finite_positive("period_s", period_s)
    _validate_finite_positive("duration_s", duration_s)
    _validate_finite_positive("horizon_s", horizon_s)
    if duration_s >= period_s:
        raise ValueError(f"duration_s ({duration_s}) must be < period_s ({period_s})")
    start_t = period_s if first_stall_s is None else first_stall_s
    _validate_finite_non_negative("first_stall_s", start_t)
    windows: list[tuple[float, float]] = []
    k = 0
    while True:
        t = start_t + k * period_s
        if t >= horizon_s:
            break
        windows.append((t, t + duration_s))
        k += 1
    return tuple(windows)


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile defaults."""
    if not math.isfinite(pct) or not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _summarize_latency(values: Sequence[float]) -> LatencyPercentiles:
    if not values:
        return LatencyPercentiles(0.0, 0.0, 0.0, 0.0, 0.0)
    return LatencyPercentiles(
        mean_ms=sum(values) / len(values),
        p50_ms=percentile(values, 50.0),
        p95_ms=percentile(values, 95.0),
        p99_ms=percentile(values, 99.0),
        max_ms=max(values),
    )


def _advance_with_validated_stalls(
    start_s: float,
    work_s: float,
    stalls: tuple[tuple[float, float], ...],
) -> float:
    """Advance `work_s` of active time around pre-validated non-overlapping stalls."""
    t = start_s
    remaining = work_s
    for stall_start, stall_end in stalls:
        if stall_end <= t + _EPS:
            continue
        if t < stall_start:
            active_gap = stall_start - t
            if remaining <= active_gap + _EPS:
                return t + remaining
            remaining -= active_gap
            t = stall_end
        else:
            # Currently inside (or at the start of) a stall window; wait until it ends.
            # Continue scanning so back-to-back touching stalls are cleared even if work_s == 0.
            t = stall_end
    return t + remaining


def advance_with_stalls(
    start_s: float,
    work_s: float,
    stalls: Sequence[tuple[float, float]] = (),
) -> float:
    """Return completion timestamp after executing `work_s` of active time around `stalls`."""
    _validate_finite_non_negative("start_s", start_s)
    _validate_finite_non_negative("work_s", work_s)
    validated_stalls = _validate_stalls(stalls)
    return _advance_with_validated_stalls(start_s, work_s, validated_stalls)


def _generate_open_loop_arrivals(
    num_requests: int,
    request_rate_rps: float,
    burstiness: float,
    seed: int,
    normalize_duration: bool = False,
) -> list[float]:
    if num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {num_requests}")
    _validate_finite_positive("request_rate_rps", request_rate_rps)
    if math.isnan(burstiness) or burstiness <= 0.0:
        raise ValueError(f"burstiness must be > 0 or +inf, got {burstiness!r}")

    rng = random.Random(seed)
    arrivals: list[float] = [0.0]
    t = 0.0
    for _ in range(1, num_requests):
        if math.isinf(burstiness):
            dt = 1.0 / request_rate_rps
        else:
            # Gamma(shape=burstiness, scale=1/(rate*burstiness)) has mean 1/rate
            # and squared coefficient of variation C_a^2 = 1 / burstiness.
            theta = 1.0 / (request_rate_rps * burstiness)
            dt = rng.gammavariate(burstiness, theta)
        t += dt
        arrivals.append(t)

    # Optionally rescale cumulative arrival span to match target_total_delay_s,
    # mirroring vllm/benchmarks/serve.py get_request (lines 537-550).
    if normalize_duration and num_requests > 1 and arrivals[-1] > 0.0:
        target_span_s = (num_requests - 1) / request_rate_rps
        scale = target_span_s / arrivals[-1]
        arrivals = [ts * scale for ts in arrivals]
    return arrivals


def _execute_streaming_request(
    request_id: str,
    scheduled_arrival_s: float,
    sent_s: float,
    service_start_s: float,
    server: ServerSpec,
    stalls: tuple[tuple[float, float], ...],
) -> SimulatedRequest:
    prefill_s = server.prefill_ms / 1000.0
    decode_step_s = server.decode_step_ms / 1000.0

    first_token_s = _advance_with_validated_stalls(service_start_s, prefill_s, stalls)
    cur_t = first_token_s
    itl_ms: list[float] = []
    for _ in range(server.output_tokens - 1):
        next_t = _advance_with_validated_stalls(cur_t, decode_step_s, stalls)
        itl_ms.append((next_t - cur_t) * 1000.0)
        cur_t = next_t

    return SimulatedRequest(
        request_id=request_id,
        scheduled_arrival_s=scheduled_arrival_s,
        sent_s=sent_s,
        service_start_s=service_start_s,
        first_token_s=first_token_s,
        finish_s=cur_t,
        output_tokens=server.output_tokens,
        itl_ms=tuple(itl_ms),
    )


def simulate_open_loop(
    server: ServerSpec,
    workload: OpenLoopWorkload,
    stalls: Sequence[tuple[float, float]] = (),
) -> list[SimulatedRequest]:
    """Simulate an open-loop arrival stream (with optional client concurrency semaphore)."""
    _validate_server(server)
    validated_stalls = _validate_stalls(stalls)

    if workload.max_concurrency is not None and workload.max_concurrency <= 0:
        raise ValueError(
            f"max_concurrency must be > 0 when set, got {workload.max_concurrency}"
        )

    if workload.custom_arrivals_s is not None:
        if not workload.custom_arrivals_s:
            raise ValueError("custom_arrivals_s must not be empty")
        arrivals = list(workload.custom_arrivals_s)
        for idx, arr in enumerate(arrivals):
            _validate_finite_non_negative(f"custom_arrivals_s[{idx}]", arr)
            if idx > 0 and arr < arrivals[idx - 1] - _EPS:
                raise ValueError("custom_arrivals_s must be non-decreasing")
    else:
        arrivals = _generate_open_loop_arrivals(
            num_requests=workload.num_requests,
            request_rate_rps=workload.request_rate_rps,
            burstiness=workload.burstiness,
            seed=workload.seed,
            normalize_duration=workload.normalize_duration,
        )

    # Server lanes free-time min-heap.
    slot_free: list[float] = [0.0] * server.num_slots
    heapq.heapify(slot_free)

    # Optional client-side semaphore free-time min-heap (mirrors vLLM max_concurrency).
    sem_free: list[float] | None = None
    if workload.max_concurrency is not None:
        sem_free = [0.0] * workload.max_concurrency
        heapq.heapify(sem_free)

    results: list[SimulatedRequest] = []
    for idx, scheduled_arrival_s in enumerate(arrivals):
        if sem_free is not None:
            permit_ready_s = heapq.heappop(sem_free)
            sent_s = max(scheduled_arrival_s, permit_ready_s)
        else:
            sent_s = scheduled_arrival_s

        lane_ready_s = heapq.heappop(slot_free)
        service_start_s = max(sent_s, lane_ready_s)

        req = _execute_streaming_request(
            request_id=f"open-{idx:04d}",
            scheduled_arrival_s=scheduled_arrival_s,
            sent_s=sent_s,
            service_start_s=service_start_s,
            server=server,
            stalls=validated_stalls,
        )
        heapq.heappush(slot_free, req.finish_s)
        if sem_free is not None:
            heapq.heappush(sem_free, req.finish_s)
        results.append(req)
    return results


def simulate_closed_loop(
    server: ServerSpec,
    num_requests: int,
    concurrency: int,
    think_time_s: float = 0.0,
    stalls: Sequence[tuple[float, float]] = (),
) -> list[SimulatedRequest]:
    """Simulate a closed-loop benchmark with fixed `concurrency` workers."""
    _validate_server(server)
    if num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {num_requests}")
    if concurrency <= 0:
        raise ValueError(f"concurrency must be > 0, got {concurrency}")
    _validate_finite_non_negative("think_time_s", think_time_s)
    validated_stalls = _validate_stalls(stalls)

    slot_free: list[float] = [0.0] * server.num_slots
    heapq.heapify(slot_free)

    # Each closed-loop worker fires its next request only after completing its previous one.
    worker_ready: list[tuple[float, int]] = [(0.0, wid) for wid in range(concurrency)]
    heapq.heapify(worker_ready)

    results: list[SimulatedRequest] = []
    for idx in range(num_requests):
        arr_s, wid = heapq.heappop(worker_ready)
        lane_ready_s = heapq.heappop(slot_free)
        service_start_s = max(arr_s, lane_ready_s)

        req = _execute_streaming_request(
            request_id=f"closed-{idx:04d}",
            scheduled_arrival_s=arr_s,
            sent_s=arr_s,
            service_start_s=service_start_s,
            server=server,
            stalls=validated_stalls,
        )
        heapq.heappush(slot_free, req.finish_s)
        heapq.heappush(worker_ready, (req.finish_s + think_time_s, wid))
        results.append(req)
    return results


def _time_averaged_occupancy(
    intervals: Sequence[tuple[float, float]],
    window_start_s: float,
    window_end_s: float,
) -> float:
    """Compute exact (1 / T) * integral_{window_start}^{window_end} N(t) dt."""
    horizon = window_end_s - window_start_s
    if horizon <= 0.0:
        return 0.0
    events: list[tuple[float, int]] = []
    for start_s, end_s in intervals:
        clipped_start = max(start_s, window_start_s)
        clipped_end = min(end_s, window_end_s)
        if clipped_end > clipped_start:
            events.append((clipped_start, 1))
            events.append((clipped_end, -1))
    events.sort(key=lambda item: (item[0], item[1]))

    area = 0.0
    active = 0
    prev_t = window_start_s
    for t, delta in events:
        if t > prev_t:
            area += active * (t - prev_t)
            prev_t = t
        active += delta
    return area / horizon


def summarize_simulation(
    records: Sequence[SimulatedRequest],
    window_start_s: float | None = None,
    window_end_s: float | None = None,
) -> SimulationSummary:
    """Compute latency percentiles, throughput, and Little's Law verification."""
    if not records:
        raise ValueError("records must not be empty")

    min_t = min(r.scheduled_arrival_s for r in records)
    max_t = max(r.finish_s for r in records)
    w_start = min_t if window_start_s is None else window_start_s
    w_end = max_t if window_end_s is None else window_end_s
    if not math.isfinite(w_start) or not math.isfinite(w_end):
        raise ValueError(
            f"window_start_s ({w_start!r}) and window_end_s ({w_end!r}) must be finite"
        )
    if w_end <= w_start:
        raise ValueError(f"window_end_s ({w_end}) must be > window_start_s ({w_start})")

    selected = [
        r for r in records if w_start - _EPS <= r.scheduled_arrival_s <= w_end + _EPS
    ]
    if not selected:
        raise ValueError("no requests fell inside the requested summary window")

    duration_s = w_end - w_start
    throughput_rps = len(selected) / duration_s

    ttfts = [r.ttft_ms for r in selected]
    in_flight_ttfts = [r.in_flight_ttft_ms for r in selected]
    tpots = [r.tpot_ms for r in selected if r.output_tokens > 1]
    itls = [v for r in selected for v in r.itl_ms]
    e2els = [r.e2el_ms for r in selected]
    in_flight_e2els = [r.in_flight_e2el_ms for r in selected]
    client_queues = [r.client_queue_ms for r in selected]

    # Direct sweep-line integral of N(t) across all records overlapping [w_start, w_end].
    all_intervals = [(r.scheduled_arrival_s, r.finish_s) for r in records]
    time_avg_l = _time_averaged_occupancy(all_intervals, w_start, w_end)

    mean_w_s = (sum(e2els) / len(e2els)) / 1000.0
    lambda_w = throughput_rps * mean_w_s
    denom = max(time_avg_l, _EPS)
    rel_error = abs(time_avg_l - lambda_w) / denom

    return SimulationSummary(
        completed=len(selected),
        duration_s=duration_s,
        throughput_rps=throughput_rps,
        ttft=_summarize_latency(ttfts),
        in_flight_ttft=_summarize_latency(in_flight_ttfts),
        tpot=_summarize_latency(tpots),
        itl=_summarize_latency(itls),
        e2el=_summarize_latency(e2els),
        in_flight_e2el=_summarize_latency(in_flight_e2els),
        client_queue=_summarize_latency(client_queues),
        littles_law_time_avg_l=time_avg_l,
        littles_law_lambda_w=lambda_w,
        littles_law_rel_error=rel_error,
    )


# ---------------------------------------------------------------------------
# Exercise 2: SLO Goodput Evaluator & Continuous Batching Capacity Planner
# ---------------------------------------------------------------------------


def _validate_slo(slo: SLOConfig) -> None:
    _validate_finite_positive("max_ttft_ms", slo.max_ttft_ms)
    _validate_finite_positive("max_tpot_ms", slo.max_tpot_ms)
    _validate_finite_positive("max_itl_ms", slo.max_itl_ms)
    if slo.max_e2el_ms is not None:
        _validate_finite_positive("max_e2el_ms", slo.max_e2el_ms)
    if not (0.0 < slo.min_attainment_ratio <= 1.0):
        raise ValueError(
            f"min_attainment_ratio must be in (0, 1], got {slo.min_attainment_ratio}"
        )


def _validate_trace_records(records: Sequence[RequestTraceRecord]) -> None:
    if not records:
        raise ValueError("records must not be empty")
    for idx, rec in enumerate(records):
        if rec.prompt_tokens <= 0:
            raise ValueError(f"records[{idx}].prompt_tokens must be > 0")
        if rec.output_tokens <= 0:
            raise ValueError(f"records[{idx}].output_tokens must be > 0")
        _validate_finite_non_negative(f"records[{idx}].arrival_s", rec.arrival_s)
        _validate_finite_non_negative(f"records[{idx}].ttft_ms", rec.ttft_ms)
        _validate_finite_non_negative(f"records[{idx}].e2el_ms", rec.e2el_ms)
        if rec.e2el_ms + _EPS < rec.ttft_ms:
            raise ValueError(f"records[{idx}].e2el_ms < ttft_ms")
        expected_itl_len = rec.output_tokens - 1
        if len(rec.itl_ms) != expected_itl_len:
            raise ValueError(
                f"records[{idx}].itl_ms length ({len(rec.itl_ms)}) must equal "
                f"output_tokens - 1 ({expected_itl_len})"
            )
        for j, itl in enumerate(rec.itl_ms):
            _validate_finite_non_negative(f"records[{idx}].itl_ms[{j}]", itl)


def evaluate_goodput(
    records: Sequence[RequestTraceRecord],
    slo: SLOConfig,
    duration_s: float | None = None,
) -> GoodputReport:
    """Evaluate raw throughput, request-level Goodput, strict ITL Goodput, and masked stalls."""
    _validate_trace_records(records)
    _validate_slo(slo)

    if duration_s is None:
        min_start = min(r.arrival_s for r in records)
        max_end = max(r.arrival_s + r.e2el_ms / 1000.0 for r in records)
        effective_duration_s = max_end - min_start
    else:
        effective_duration_s = duration_s
    _validate_finite_positive("duration_s", effective_duration_s)

    total = len(records)
    total_output_tokens = sum(r.output_tokens for r in records)
    raw_rps = total / effective_duration_s
    raw_tps = total_output_tokens / effective_duration_s

    req_good = 0
    strict_good = 0
    masked_ids: list[str] = []

    ttfts: list[float] = []
    tpots: list[float] = []
    itls: list[float] = []
    e2els: list[float] = []

    for rec in records:
        tpot = rec.tpot_ms
        ttfts.append(rec.ttft_ms)
        if rec.output_tokens > 1:
            tpots.append(tpot)
        itls.extend(rec.itl_ms)
        e2els.append(rec.e2el_ms)

        passes_request_slo = (
            rec.ttft_ms <= slo.max_ttft_ms + _EPS
            and tpot <= slo.max_tpot_ms + _EPS
            and (slo.max_e2el_ms is None or rec.e2el_ms <= slo.max_e2el_ms + _EPS)
        )
        passes_itl_slo = rec.max_itl_ms <= slo.max_itl_ms + _EPS

        if passes_request_slo:
            req_good += 1
            if passes_itl_slo:
                strict_good += 1
            else:
                masked_ids.append(rec.request_id)

    req_attainment = req_good / total
    strict_attainment = strict_good / total

    return GoodputReport(
        total_requests=total,
        duration_s=effective_duration_s,
        raw_request_throughput_rps=raw_rps,
        raw_output_token_throughput_tps=raw_tps,
        request_level_good_count=req_good,
        request_level_attainment=req_attainment,
        request_level_goodput_rps=req_good / effective_duration_s,
        token_level_good_count=strict_good,
        token_level_attainment=strict_attainment,
        token_level_goodput_rps=strict_good / effective_duration_s,
        masked_by_tpot_request_ids=tuple(masked_ids),
        p99_ttft_ms=percentile(ttfts, 99.0),
        p99_tpot_ms=percentile(tpots, 99.0),
        p99_itl_ms=percentile(itls, 99.0),
        max_itl_ms=max(itls) if itls else 0.0,
        p99_e2el_ms=percentile(e2els, 99.0),
        meets_request_slo_gate=req_attainment >= slo.min_attainment_ratio - _EPS,
        meets_strict_itl_slo_gate=strict_attainment >= slo.min_attainment_ratio - _EPS,
    )


@dataclass
class _ActiveReqState:
    request_id: str
    arrival_s: float
    prompt_tokens: int
    effective_prefill_remaining: int
    output_tokens: int
    generated_tokens: int = 0
    first_token_s: float | None = None
    last_token_s: float | None = None
    itl_ms: list[float] = field(default_factory=list)


def _validate_cb_model(model: ContinuousBatchingModel) -> None:
    if model.max_batch_requests <= 0:
        raise ValueError("max_batch_requests must be > 0")
    if model.max_tokens_per_step <= 0:
        raise ValueError("max_tokens_per_step must be > 0")
    _validate_finite_positive("base_step_ms", model.base_step_ms)
    _validate_finite_non_negative("per_decode_token_ms", model.per_decode_token_ms)
    _validate_finite_non_negative("per_prefill_token_ms", model.per_prefill_token_ms)
    if not (0.0 <= model.prefix_cache_hit_ratio <= 1.0):
        raise ValueError(
            f"prefix_cache_hit_ratio must be in [0, 1], got {model.prefix_cache_hit_ratio}"
        )


def _validate_cb_inputs(
    model: ContinuousBatchingModel,
    num_requests: int,
    prompt_lengths: Sequence[int],
    output_lengths: Sequence[int],
    warmup_requests: int,
    cooldown_requests: int,
) -> None:
    _validate_cb_model(model)
    if not prompt_lengths or not output_lengths:
        raise ValueError("prompt_lengths and output_lengths must be non-empty")
    if any(p <= 0 for p in prompt_lengths) or any(o <= 0 for o in output_lengths):
        raise ValueError("all prompt_lengths and output_lengths must be > 0")
    if warmup_requests < 0 or cooldown_requests < 0:
        raise ValueError("warmup_requests and cooldown_requests must be >= 0")
    if warmup_requests + cooldown_requests >= num_requests:
        raise ValueError("warmup_requests + cooldown_requests must be < num_requests")


def _run_cb_step(
    model: ContinuousBatchingModel,
    now_s: float,
    running_decode: list[_ActiveReqState],
    running_prefill: list[_ActiveReqState],
    completed: list[RequestTraceRecord],
) -> tuple[float, list[_ActiveReqState], list[_ActiveReqState]]:
    """Execute one iteration-level Continuous Batching + Chunked Prefill step."""
    budget = model.max_tokens_per_step
    scheduled_decode: list[_ActiveReqState] = []
    for req in running_decode:
        if budget <= 0:
            break
        scheduled_decode.append(req)
        budget -= 1

    scheduled_prefill: list[tuple[_ActiveReqState, int]] = []
    prefill_tokens_this_step = 0
    for req in running_prefill:
        if budget <= 0:
            break
        chunk = min(req.effective_prefill_remaining, budget)
        scheduled_prefill.append((req, chunk))
        prefill_tokens_this_step += chunk
        budget -= chunk

    step_ms = (
        model.base_step_ms
        + model.per_decode_token_ms * len(scheduled_decode)
        + model.per_prefill_token_ms * prefill_tokens_this_step
    )
    step_end_s = now_s + step_ms / 1000.0

    next_decode: list[_ActiveReqState] = []
    scheduled_decode_ids = {req.request_id for req in scheduled_decode}
    for req in running_decode:
        if req.request_id not in scheduled_decode_ids:
            next_decode.append(req)
            continue
        if req.last_token_s is None:
            raise RuntimeError(
                f"decode request {req.request_id} missing last_token_s timestamp"
            )
        req.itl_ms.append((step_end_s - req.last_token_s) * 1000.0)
        req.last_token_s = step_end_s
        req.generated_tokens += 1
        if req.generated_tokens >= req.output_tokens:
            if req.first_token_s is None:
                raise RuntimeError(
                    f"decode request {req.request_id} missing first_token_s timestamp"
                )
            completed.append(
                RequestTraceRecord(
                    request_id=req.request_id,
                    arrival_s=req.arrival_s,
                    prompt_tokens=req.prompt_tokens,
                    output_tokens=req.output_tokens,
                    ttft_ms=(req.first_token_s - req.arrival_s) * 1000.0,
                    itl_ms=tuple(req.itl_ms),
                    e2el_ms=(step_end_s - req.arrival_s) * 1000.0,
                )
            )
        else:
            next_decode.append(req)

    chunk_map = {req.request_id: chunk for req, chunk in scheduled_prefill}
    next_prefill: list[_ActiveReqState] = []
    for req in running_prefill:
        chunk = chunk_map.get(req.request_id, 0)
        req.effective_prefill_remaining -= chunk
        if req.effective_prefill_remaining == 0:
            req.first_token_s = step_end_s
            req.last_token_s = step_end_s
            req.generated_tokens = 1
            if req.output_tokens == 1:
                completed.append(
                    RequestTraceRecord(
                        request_id=req.request_id,
                        arrival_s=req.arrival_s,
                        prompt_tokens=req.prompt_tokens,
                        output_tokens=req.output_tokens,
                        ttft_ms=(step_end_s - req.arrival_s) * 1000.0,
                        itl_ms=(),
                        e2el_ms=(step_end_s - req.arrival_s) * 1000.0,
                    )
                )
            else:
                next_decode.append(req)
        else:
            next_prefill.append(req)

    return step_end_s, next_decode, next_prefill


def _extract_steady_window(
    completed: Sequence[RequestTraceRecord],
    num_requests: int,
    warmup_requests: int,
    cooldown_requests: int,
) -> tuple[list[RequestTraceRecord], float]:
    """Slice completion-ordered steady requests and compute unbiased steady window span."""
    ordered_by_finish = sorted(
        completed,
        key=lambda rec: (rec.arrival_s + rec.e2el_ms / 1000.0, rec.arrival_s),
    )
    end_slice = (
        num_requests - cooldown_requests if cooldown_requests > 0 else num_requests
    )
    steady = ordered_by_finish[warmup_requests:end_slice]

    if warmup_requests > 0:
        prev_rec = ordered_by_finish[warmup_requests - 1]
        win_start = prev_rec.arrival_s + prev_rec.e2el_ms / 1000.0
    else:
        win_start = min(r.arrival_s for r in steady)
    win_end = max(r.arrival_s + r.e2el_ms / 1000.0 for r in steady)

    duration_s = win_end - win_start
    if duration_s <= _EPS:
        raise ValueError(
            "steady-state measurement window has zero duration "
            f"(win_start={win_start:.6f}s, win_end={win_end:.6f}s); "
            "increase num_requests or adjust warmup/cooldown slicing"
        )
    return steady, duration_s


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
    """Simulate one Continuous Batching replica under open-loop arrivals."""
    _validate_cb_inputs(
        model=model,
        num_requests=num_requests,
        prompt_lengths=prompt_lengths,
        output_lengths=output_lengths,
        warmup_requests=warmup_requests,
        cooldown_requests=cooldown_requests,
    )
    arrivals = _generate_open_loop_arrivals(
        num_requests=num_requests,
        request_rate_rps=arrival_rate_rps,
        burstiness=burstiness,
        seed=seed,
        normalize_duration=True,
    )

    pending: deque[_ActiveReqState] = deque()
    for idx, arr_s in enumerate(arrivals):
        p_len = prompt_lengths[idx % len(prompt_lengths)]
        o_len = output_lengths[idx % len(output_lengths)]
        # Even at 100% prefix hit, at least 1 trailing token must be computed (04.06).
        eff_prefill = max(1, round(p_len * (1.0 - model.prefix_cache_hit_ratio)))
        pending.append(
            _ActiveReqState(
                request_id=f"req-{idx:04d}",
                arrival_s=arr_s,
                prompt_tokens=p_len,
                effective_prefill_remaining=eff_prefill,
                output_tokens=o_len,
            )
        )

    waiting: deque[_ActiveReqState] = deque()
    running_decode: list[_ActiveReqState] = []
    running_prefill: list[_ActiveReqState] = []
    completed: list[RequestTraceRecord] = []

    now_s = 0.0
    while pending or waiting or running_decode or running_prefill:
        while pending and pending[0].arrival_s <= now_s + _EPS:
            waiting.append(pending.popleft())

        if not running_decode and not running_prefill and not waiting:
            now_s = pending[0].arrival_s
            while pending and pending[0].arrival_s <= now_s + _EPS:
                waiting.append(pending.popleft())

        active_count = len(running_decode) + len(running_prefill)
        while waiting and active_count < model.max_batch_requests:
            running_prefill.append(waiting.popleft())
            active_count += 1

        now_s, running_decode, running_prefill = _run_cb_step(
            model=model,
            now_s=now_s,
            running_decode=running_decode,
            running_prefill=running_prefill,
            completed=completed,
        )

    return _extract_steady_window(
        completed=completed,
        num_requests=num_requests,
        warmup_requests=warmup_requests,
        cooldown_requests=cooldown_requests,
    )


def _safe_ceil_replicas(
    target_peak_qps: float,
    per_replica_rps: float,
    usable_scale: float,
) -> int:
    """Compute ceiling replica count while avoiding IEEE-754 +1 drift on exact ratios."""
    ratio = target_peak_qps / (per_replica_rps * usable_scale)
    return max(1, math.ceil(ratio - _EPS))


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
    _validate_cb_model(model)
    _validate_slo(slo)
    if not candidate_rates_rps:
        raise ValueError("candidate_rates_rps must not be empty")
    _validate_finite_positive("target_peak_qps", target_peak_qps)
    if not (0.0 <= headroom_ratio < 1.0):
        raise ValueError(f"headroom_ratio must be in [0, 1), got {headroom_ratio}")

    sweep_points: list[SweepPoint] = []
    for rate in sorted(candidate_rates_rps):
        _validate_finite_positive("candidate_rate_rps", rate)
        trace, win_dur_s = simulate_continuous_batching_replica(
            model=model,
            arrival_rate_rps=rate,
            num_requests=num_requests,
            prompt_lengths=prompt_lengths,
            output_lengths=output_lengths,
            burstiness=burstiness,
            warmup_requests=warmup_requests,
            cooldown_requests=cooldown_requests,
            seed=seed,
        )
        report = evaluate_goodput(trace, slo=slo, duration_s=win_dur_s)
        sweep_points.append(SweepPoint(arrival_rate_rps=rate, report=report))

    max_raw_rps = max(pt.report.raw_request_throughput_rps for pt in sweep_points)
    req_feasible = [pt for pt in sweep_points if pt.report.meets_request_slo_gate]
    strict_feasible = [pt for pt in sweep_points if pt.report.meets_strict_itl_slo_gate]

    max_req_goodput = (
        max(pt.report.request_level_goodput_rps for pt in req_feasible)
        if req_feasible
        else None
    )
    max_strict_goodput = (
        max(pt.report.token_level_goodput_rps for pt in strict_feasible)
        if strict_feasible
        else None
    )

    usable_scale = 1.0 - headroom_ratio
    naive_replicas = _safe_ceil_replicas(target_peak_qps, max_raw_rps, usable_scale)
    safe_req_replicas = (
        _safe_ceil_replicas(target_peak_qps, max_req_goodput, usable_scale)
        if max_req_goodput is not None and max_req_goodput > 0.0
        else None
    )
    safe_strict_replicas = (
        _safe_ceil_replicas(target_peak_qps, max_strict_goodput, usable_scale)
        if max_strict_goodput is not None and max_strict_goodput > 0.0
        else None
    )

    return CapacityPlan(
        target_peak_qps=target_peak_qps,
        headroom_ratio=headroom_ratio,
        max_raw_throughput_rps=max_raw_rps,
        max_request_goodput_rps=max_req_goodput,
        max_strict_itl_goodput_rps=max_strict_goodput,
        naive_replicas_from_raw=naive_replicas,
        safe_replicas_from_request_goodput=safe_req_replicas,
        safe_replicas_from_strict_itl_goodput=safe_strict_replicas,
        sweep=tuple(sweep_points),
    )
