"""Run all Section 04.07 experiments and save reproducible CPU evidence."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from answers import (
    build_periodic_stalls,
    evaluate_goodput,
    plan_replica_capacity,
    simulate_closed_loop,
    simulate_continuous_batching_replica,
    simulate_open_loop,
    summarize_simulation,
)
from exercises import (
    CapacityPlan,
    ContinuousBatchingModel,
    GoodputReport,
    OpenLoopWorkload,
    RequestTraceRecord,
    ServerSpec,
    SimulationSummary,
    SLOConfig,
)


@dataclass(frozen=True)
class WalkthroughClosedEntry:
    """Compact single-stall walkthrough entry for a closed-loop request."""

    id: str
    arrival_ms: float
    finish_ms: float
    ttft_ms: float
    e2el_ms: float
    max_itl_ms: float


@dataclass(frozen=True)
class WalkthroughOpenEntry:
    """Compact single-stall walkthrough entry for an open-loop request."""

    id: str
    arrival_ms: float
    service_start_ms: float
    finish_ms: float
    ttft_ms: float
    e2el_ms: float
    max_itl_ms: float


@dataclass(frozen=True)
class SingleStallWalkthrough:
    """Short 12/24-request traces backing the Section 3 hand-calculable walkthrough."""

    closed_c4_requests: tuple[WalkthroughClosedEntry, ...]
    open_uniform_lam9_requests: tuple[WalkthroughOpenEntry, ...]


@dataclass(frozen=True)
class TpotMaskingScenario:
    """Results for Scenario 2A: TPOT averaging masking a 2000 ms ITL hiccup."""

    hiccup_request_tpot_ms: float
    hiccup_request_max_itl_ms: float
    report: GoodputReport


@dataclass(frozen=True)
class PrefixCacheDistortionScenario:
    """Results for Scenario 2C: 0% vs 90% accidental Prefix Cache hit at 5 req/s."""

    realistic_0pct_hit: GoodputReport
    accidental_90pct_hit: GoodputReport


@dataclass(frozen=True)
class ScenarioResults:
    """Typed container for all Section 04.07 simulation outputs."""

    exercise_1_single_stall_walkthrough: SingleStallWalkthrough
    exercise_1_full_comparison: dict[str, SimulationSummary]
    exercise_2_tpot_masking: TpotMaskingScenario
    exercise_2_capacity_plan: CapacityPlan
    exercise_2_prefix_cache_distortion_at_5rps: PrefixCacheDistortionScenario


def _run_exercise1_scenarios() -> tuple[
    SingleStallWalkthrough, dict[str, SimulationSummary]
]:
    server = ServerSpec(
        num_slots=4,
        prefill_ms=80.0,
        decode_step_ms=40.0,
        output_tokens=9,  # 1st token (80ms) + 8 decode steps (320ms) = 400ms total.
    )
    periodic_stalls = build_periodic_stalls(
        period_s=2.5,
        duration_s=0.2,
        horizon_s=400.0,
    )
    single_stall = ((0.5, 0.7),)

    closed_single = simulate_closed_loop(
        server=server,
        num_requests=12,
        concurrency=4,
        stalls=single_stall,
    )
    open_det_single = simulate_open_loop(
        server=server,
        workload=OpenLoopWorkload(
            num_requests=24,
            request_rate_rps=9.0,
            burstiness=float("inf"),
        ),
        stalls=single_stall,
    )
    walkthrough = SingleStallWalkthrough(
        closed_c4_requests=tuple(
            WalkthroughClosedEntry(
                id=r.request_id,
                arrival_ms=round(r.scheduled_arrival_s * 1000.0, 2),
                finish_ms=round(r.finish_s * 1000.0, 2),
                ttft_ms=round(r.ttft_ms, 2),
                e2el_ms=round(r.e2el_ms, 2),
                max_itl_ms=round(max(r.itl_ms, default=0.0), 2),
            )
            for r in closed_single
        ),
        open_uniform_lam9_requests=tuple(
            WalkthroughOpenEntry(
                id=r.request_id,
                arrival_ms=round(r.scheduled_arrival_s * 1000.0, 2),
                service_start_ms=round(r.service_start_s * 1000.0, 2),
                finish_ms=round(r.finish_s * 1000.0, 2),
                ttft_ms=round(r.ttft_ms, 2),
                e2el_ms=round(r.e2el_ms, 2),
                max_itl_ms=round(max(r.itl_ms, default=0.0), 2),
            )
            for r in open_det_single
        ),
    )

    ex1_runs: dict[str, SimulationSummary] = {
        "closed_c4_no_stall": summarize_simulation(
            simulate_closed_loop(server, num_requests=2000, concurrency=4)
        ),
        "closed_c4_periodic_200ms_stall": summarize_simulation(
            simulate_closed_loop(
                server, num_requests=2000, concurrency=4, stalls=periodic_stalls
            )
        ),
        "open_lam9_uniform_periodic_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000, request_rate_rps=9.0, burstiness=float("inf")
                ),
                stalls=periodic_stalls,
            )
        ),
        "open_lam9_poisson_no_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=1.0,
                    seed=42,
                    normalize_duration=True,
                ),
            )
        ),
        "open_lam9_poisson_periodic_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=1.0,
                    seed=42,
                    normalize_duration=True,
                ),
                stalls=periodic_stalls,
            )
        ),
        "open_lam9_poisson_capped_c4_periodic_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=1.0,
                    max_concurrency=4,
                    seed=42,
                    normalize_duration=True,
                ),
                stalls=periodic_stalls,
            )
        ),
        "open_lam9_bursty_0p25_no_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=0.25,
                    seed=42,
                    normalize_duration=True,
                ),
            )
        ),
        "open_lam9_bursty_0p25_periodic_stall": summarize_simulation(
            simulate_open_loop(
                server,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=0.25,
                    seed=42,
                    normalize_duration=True,
                ),
                stalls=periodic_stalls,
            )
        ),
    }
    return walkthrough, ex1_runs


def _run_tpot_masking_scenario() -> TpotMaskingScenario:
    normal_itl = (20.0,) * 499
    hiccup_itl = (20.0,) * 249 + (2000.0,) + (20.0,) * 249
    # 500 output tokens => 499 ITL intervals.
    # normal: TTFT=200ms, decode=499*20=9980ms, E2EL=10180ms, TPOT=20.00ms
    # hiccup: TTFT=200ms, decode=498*20+2000=11960ms, E2EL=12160ms, TPOT=11960/499=23.9679ms
    trace = [
        RequestTraceRecord(
            request_id=f"clean-{i:02d}",
            arrival_s=i * 0.5,
            prompt_tokens=1024,
            output_tokens=500,
            ttft_ms=200.0,
            itl_ms=normal_itl,
            e2el_ms=200.0 + sum(normal_itl),
        )
        for i in range(8)
    ] + [
        RequestTraceRecord(
            request_id=f"hiccup-{i:02d}",
            arrival_s=(8 + i) * 0.5,
            prompt_tokens=1024,
            output_tokens=500,
            ttft_ms=200.0,
            itl_ms=hiccup_itl,
            e2el_ms=200.0 + sum(hiccup_itl),
        )
        for i in range(2)
    ]
    slo = SLOConfig(
        max_ttft_ms=500.0,
        max_tpot_ms=50.0,
        max_itl_ms=200.0,
        min_attainment_ratio=0.90,
    )
    report = evaluate_goodput(trace, slo=slo, duration_s=10.0)
    return TpotMaskingScenario(
        hiccup_request_tpot_ms=round(trace[-1].tpot_ms, 4),
        hiccup_request_max_itl_ms=round(trace[-1].max_itl_ms, 2),
        report=report,
    )


def _run_capacity_and_cache_scenarios() -> tuple[
    CapacityPlan, PrefixCacheDistortionScenario
]:
    cb_model = ContinuousBatchingModel(
        max_batch_requests=32,
        max_tokens_per_step=1280,
        base_step_ms=12.0,
        per_decode_token_ms=0.60,
        per_prefill_token_ms=0.08,
        prefix_cache_hit_ratio=0.0,
    )
    mixed_prompts = (512, 768, 1024, 640, 1536, 512, 896, 1024, 768, 4096)
    mixed_outputs = (64, 96, 128, 64, 160, 80, 96, 128, 64, 192)
    serving_slo = SLOConfig(
        max_ttft_ms=600.0,
        max_tpot_ms=50.0,
        max_itl_ms=120.0,
        min_attainment_ratio=0.90,
    )
    capacity_plan = plan_replica_capacity(
        model=cb_model,
        slo=serving_slo,
        candidate_rates_rps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
        target_peak_qps=40.0,
        prompt_lengths=mixed_prompts,
        output_lengths=mixed_outputs,
        headroom_ratio=0.20,
        burstiness=1.0,
        num_requests=240,
        warmup_requests=40,
        cooldown_requests=40,
        seed=42,
    )

    contaminated_model = dataclasses.replace(cb_model, prefix_cache_hit_ratio=0.90)
    clean_trace, clean_dur = simulate_continuous_batching_replica(
        model=cb_model,
        arrival_rate_rps=5.0,
        num_requests=240,
        prompt_lengths=mixed_prompts,
        output_lengths=mixed_outputs,
        burstiness=1.0,
        warmup_requests=40,
        cooldown_requests=40,
        seed=42,
    )
    cached_trace, cached_dur = simulate_continuous_batching_replica(
        model=contaminated_model,
        arrival_rate_rps=5.0,
        num_requests=240,
        prompt_lengths=mixed_prompts,
        output_lengths=mixed_outputs,
        burstiness=1.0,
        warmup_requests=40,
        cooldown_requests=40,
        seed=42,
    )
    distortion = PrefixCacheDistortionScenario(
        realistic_0pct_hit=evaluate_goodput(
            clean_trace, slo=serving_slo, duration_s=clean_dur
        ),
        accidental_90pct_hit=evaluate_goodput(
            cached_trace, slo=serving_slo, duration_s=cached_dur
        ),
    )
    return capacity_plan, distortion


def run_all_scenarios() -> ScenarioResults:
    """Execute all teaching scenarios from Exercises 1 and 2."""
    walkthrough, ex1_runs = _run_exercise1_scenarios()
    tpot_masking = _run_tpot_masking_scenario()
    capacity_plan, prefix_distortion = _run_capacity_and_cache_scenarios()
    return ScenarioResults(
        exercise_1_single_stall_walkthrough=walkthrough,
        exercise_1_full_comparison=ex1_runs,
        exercise_2_tpot_masking=tpot_masking,
        exercise_2_capacity_plan=capacity_plan,
        exercise_2_prefix_cache_distortion_at_5rps=prefix_distortion,
    )


def _format_opt_rate(val: float | None) -> str:
    return f"{val:.2f} rps" if val is not None else "N/A (unreachable)"


def _format_opt_int(val: int | None) -> str:
    return str(val) if val is not None else "N/A"


def _format_exercise1_section(runs: dict[str, SimulationSummary]) -> list[str]:
    lines = ["[Exercise 1] Open-Loop vs Closed-Loop (10 req/s server, 2000 reqs):"]
    for name, s in runs.items():
        lines.append(
            f"  - {name:42s} | tput={s.throughput_rps:5.2f} rps | "
            f"E2EL P50={s.e2el.p50_ms:7.1f}ms P99={s.e2el.p99_ms:7.1f}ms | "
            f"in-flight P99={s.in_flight_e2el.p99_ms:6.1f}ms | "
            f"Little err={s.littles_law_rel_error:.2e}"
        )
    return lines


def _format_tpot_masking_section(mask: TpotMaskingScenario) -> list[str]:
    rep = mask.report
    return [
        "[Exercise 2A] TPOT masks a 2000 ms ITL stall inside a 500-token response:",
        (
            f"  - Hiccup request TPOT={mask.hiccup_request_tpot_ms:.2f} ms (<= 50 ms SLO), "
            f"max ITL={mask.hiccup_request_max_itl_ms:.1f} ms (> 200 ms SLO)"
        ),
        (
            f"  - Request-level attainment={rep.request_level_attainment * 100:.1f}% "
            f"(Goodput={rep.request_level_goodput_rps:.2f} rps) vs "
            f"Strict-ITL attainment={rep.token_level_attainment * 100:.1f}% "
            f"(Goodput={rep.token_level_goodput_rps:.2f} rps), "
            f"masked={list(rep.masked_by_tpot_request_ids)}"
        ),
    ]


def _format_capacity_plan_section(plan: CapacityPlan) -> list[str]:
    lines = [
        (
            f"[Exercise 2B] Continuous Batching Capacity Plan (peak={plan.target_peak_qps} QPS, "
            f"headroom={plan.headroom_ratio * 100:.0f}%):"
        )
    ]
    for pt in plan.sweep:
        r = pt.report
        lines.append(
            f"  - lam={pt.arrival_rate_rps:4.1f} rps | raw={r.raw_request_throughput_rps:5.2f} rps "
            f"({r.raw_output_token_throughput_tps:6.1f} tok/s) | "
            f"P99 TTFT={r.p99_ttft_ms:7.1f}ms P99 TPOT={r.p99_tpot_ms:5.1f}ms "
            f"P99 ITL={r.p99_itl_ms:5.1f}ms max ITL={r.max_itl_ms:5.1f}ms | "
            f"req_att={r.request_level_attainment * 100:5.1f}% "
            f"strict_att={r.token_level_attainment * 100:5.1f}%"
        )
    lines.append(
        f"  => Naive raw-throughput replicas: {plan.naive_replicas_from_raw} "
        f"(max raw={plan.max_raw_throughput_rps:.2f} rps)"
    )
    lines.append(
        f"  => Safe request-level Goodput replicas: "
        f"{_format_opt_int(plan.safe_replicas_from_request_goodput)} "
        f"(max req goodput={_format_opt_rate(plan.max_request_goodput_rps)})"
    )
    lines.append(
        f"  => Safe strict-ITL Goodput replicas: "
        f"{_format_opt_int(plan.safe_replicas_from_strict_itl_goodput)} "
        f"(max strict goodput={_format_opt_rate(plan.max_strict_itl_goodput_rps)})"
    )
    return lines


def _format_prefix_cache_section(dist: PrefixCacheDistortionScenario) -> list[str]:
    c0 = dist.realistic_0pct_hit
    c90 = dist.accidental_90pct_hit
    return [
        "[Exercise 2C] Accidental 90% Prefix Cache hit distortion at 5.0 req/s:",
        (
            f"  - 0% hit:  P99 TTFT={c0.p99_ttft_ms:6.1f}ms | "
            f"req_att={c0.request_level_attainment * 100:5.1f}% | "
            f"strict_att={c0.token_level_attainment * 100:5.1f}%"
        ),
        (
            f"  - 90% hit: P99 TTFT={c90.p99_ttft_ms:6.1f}ms | "
            f"req_att={c90.request_level_attainment * 100:5.1f}% | "
            f"strict_att={c90.token_level_attainment * 100:5.1f}%"
        ),
    ]


def format_summary(results: ScenarioResults) -> str:
    """Render a human-readable summary table of all benchmark scenarios."""
    sections = [
        ["=== Section 04.07 CPU Benchmark Simulation Summary ==="],
        _format_exercise1_section(results.exercise_1_full_comparison),
        _format_tpot_masking_section(results.exercise_2_tpot_masking),
        _format_capacity_plan_section(results.exercise_2_capacity_plan),
        _format_prefix_cache_section(
            results.exercise_2_prefix_cache_distortion_at_5rps
        ),
    ]
    return "\n\n".join("\n".join(sec) for sec in sections) + "\n"


def _validate_output_dir(output_dir: Path) -> None:
    if output_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output-dir exists and is not a directory: {output_dir}")


def _write_non_symlink_text(target: Path, content: str) -> None:
    if target.is_symlink():
        raise ValueError(f"refusing to write through symlink: {target}")
    target.write_text(content, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir

    _validate_output_dir(output_dir)
    results = run_all_scenarios()
    summary_text = format_summary(results)
    results_json = (
        json.dumps(
            dataclasses.asdict(results),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_non_symlink_text(output_dir / "results.json", results_json)
    _write_non_symlink_text(output_dir / "summary.txt", summary_text)
    print(summary_text, end="")


if __name__ == "__main__":
    main()
