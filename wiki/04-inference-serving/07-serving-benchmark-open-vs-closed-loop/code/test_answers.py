"""Unit tests verifying Exercises 1 and 2 for Section 04.07."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import run_answers
from answers import (
    _safe_ceil_replicas,
    advance_with_stalls,
    build_periodic_stalls,
    evaluate_goodput,
    percentile,
    plan_replica_capacity,
    simulate_closed_loop,
    simulate_continuous_batching_replica,
    simulate_open_loop,
    summarize_simulation,
)
from exercises import (
    ContinuousBatchingModel,
    OpenLoopWorkload,
    RequestTraceRecord,
    ServerSpec,
    SLOConfig,
)


class TestExercise1OpenVsClosedLoop(unittest.TestCase):
    """Tests for stall advancement, open/closed simulation, Little's Law, and burstiness."""

    def setUp(self) -> None:
        self.server_10rps = ServerSpec(
            num_slots=4,
            prefill_ms=80.0,
            decode_step_ms=40.0,
            output_tokens=9,  # 80 + 8*40 = 400 ms per slot => 10 req/s capacity.
        )

    def test_advance_with_stalls_exact_arithmetic(self) -> None:
        stalls = ((0.5, 0.7), (1.0, 1.15))
        # Completely before first stall.
        self.assertAlmostEqual(advance_with_stalls(0.1, 0.2, stalls), 0.3, places=12)
        # Spans first stall [0.5, 0.7): 0.1s active before, 0.2s stall, 0.3s active after => 1.0s.
        self.assertAlmostEqual(advance_with_stalls(0.4, 0.4, stalls), 1.0, places=12)
        # Starts inside first stall [0.5, 0.7): waits to 0.7, runs 0.3s => 1.0s.
        self.assertAlmostEqual(advance_with_stalls(0.55, 0.3, stalls), 1.0, places=12)
        # Spans both stalls: 0.1s before 0.5, 0.3s in [0.7, 1.0], 0.1s after 1.15 => 1.25s.
        self.assertAlmostEqual(advance_with_stalls(0.4, 0.5, stalls), 1.25, places=12)

    def test_advance_with_touching_stalls_zero_work(self) -> None:
        touching = ((0.5, 0.7), (0.7, 0.9))
        # Starting inside or at start of touching stalls with work_s=0 must clear BOTH stalls.
        self.assertAlmostEqual(advance_with_stalls(0.55, 0.0, touching), 0.9, places=12)
        self.assertAlmostEqual(advance_with_stalls(0.5, 0.0, touching), 0.9, places=12)
        # Active work spanning across both touching stalls: 0.1s before 0.5 + 0.1s after 0.9 => 1.0s.
        self.assertAlmostEqual(advance_with_stalls(0.4, 0.2, touching), 1.0, places=12)

    def test_summarize_simulation_rejects_non_finite_window_bounds(self) -> None:
        records = simulate_closed_loop(self.server_10rps, num_requests=8, concurrency=4)
        for bad_start, bad_end in (
            (float("nan"), 1.0),
            (0.0, float("nan")),
            (float("-inf"), 1.0),
            (0.0, float("inf")),
            (float("inf"), float("inf")),
        ):
            with self.assertRaises(ValueError):
                summarize_simulation(
                    records, window_start_s=bad_start, window_end_s=bad_end
                )

    def test_closed_loop_single_stall_only_affects_in_flight_wave(self) -> None:
        records = simulate_closed_loop(
            server=self.server_10rps,
            num_requests=12,
            concurrency=4,
            stalls=((0.5, 0.7),),
        )
        # Wave 1 (0..3): [0, 400ms], unaffected.
        for rec in records[:4]:
            self.assertAlmostEqual(rec.e2el_ms, 400.0, places=9)
            self.assertAlmostEqual(rec.ttft_ms, 80.0, places=9)
            self.assertAlmostEqual(max(rec.itl_ms), 40.0, places=9)

        # Wave 2 (4..7): starts at 400ms, prefill finishes 480ms, stall [500, 700) hits 1st decode step!
        for rec in records[4:8]:
            self.assertAlmostEqual(rec.e2el_ms, 600.0, places=9)
            self.assertAlmostEqual(rec.ttft_ms, 80.0, places=9)
            self.assertAlmostEqual(max(rec.itl_ms), 240.0, places=9)

        # Wave 3 (8..11): closed-loop waits until 1000ms, so ZERO carryover queueing!
        for rec in records[8:12]:
            self.assertAlmostEqual(rec.scheduled_arrival_s, 1.0, places=9)
            self.assertAlmostEqual(rec.e2el_ms, 400.0, places=9)

    def test_coordinated_omission_under_periodic_stalls(self) -> None:
        stalls = build_periodic_stalls(period_s=2.5, duration_s=0.2, horizon_s=400.0)
        closed = summarize_simulation(
            simulate_closed_loop(
                self.server_10rps, num_requests=1000, concurrency=4, stalls=stalls
            )
        )
        open_poisson = summarize_simulation(
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=1000, request_rate_rps=9.0, burstiness=1.0, seed=42
                ),
                stalls=stalls,
            )
        )
        # Closed-loop caps P99 at 600 ms (400 ms base + 200 ms stall).
        self.assertAlmostEqual(closed.e2el.p99_ms, 600.0, places=6)
        self.assertAlmostEqual(closed.e2el.max_ms, 600.0, places=6)
        # Open-loop at 9 req/s piles up queueing backlog into multiple seconds.
        self.assertGreater(open_poisson.e2el.p99_ms, 2000.0)
        self.assertGreater(open_poisson.e2el.p99_ms / closed.e2el.p99_ms, 3.5)

    def test_littles_law_exact_on_full_drain_horizon(self) -> None:
        stalls = build_periodic_stalls(period_s=2.5, duration_s=0.2, horizon_s=300.0)
        for records in (
            simulate_closed_loop(
                self.server_10rps, num_requests=400, concurrency=4, stalls=stalls
            ),
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=400, request_rate_rps=8.5, burstiness=1.0, seed=7
                ),
                stalls=stalls,
            ),
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=400,
                    request_rate_rps=8.5,
                    burstiness=0.4,
                    max_concurrency=4,
                    seed=7,
                ),
                stalls=stalls,
            ),
        ):
            summary = summarize_simulation(records)
            self.assertLess(summary.littles_law_rel_error, 1e-11)

    def test_littles_law_closed_loop_with_think_time(self) -> None:
        # C=4 workers, service=0.4s, think_time=0.6s => cycle=1.0s, throughput=4 req/s,
        # mean occupancy in server L = 4 * 0.4 = 1.6 req = lambda(4) * W(0.4).
        records = simulate_closed_loop(
            server=self.server_10rps,
            num_requests=400,
            concurrency=4,
            think_time_s=0.6,
        )
        summary = summarize_simulation(records)
        self.assertAlmostEqual(summary.e2el.mean_ms, 400.0, places=9)
        self.assertLess(summary.littles_law_rel_error, 1e-11)
        # Interior steady-state window [10s, 80s] should also hold closely.
        win_summary = summarize_simulation(
            records, window_start_s=10.0, window_end_s=80.0
        )
        self.assertAlmostEqual(win_summary.littles_law_time_avg_l, 1.6, delta=0.05)
        self.assertLess(win_summary.littles_law_rel_error, 0.05)

    def test_burstiness_amplifies_tail_latency_at_equal_mean_rate(self) -> None:
        uniform = summarize_simulation(
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=float("inf"),
                    seed=42,
                    normalize_duration=True,
                ),
            )
        )
        poisson = summarize_simulation(
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=1.0,
                    seed=42,
                    normalize_duration=True,
                ),
            )
        )
        bursty = summarize_simulation(
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=2000,
                    request_rate_rps=9.0,
                    burstiness=0.25,
                    seed=42,
                    normalize_duration=True,
                ),
            )
        )
        self.assertLess(uniform.e2el.p99_ms, poisson.e2el.p99_ms)
        self.assertLess(poisson.e2el.p99_ms, bursty.e2el.p99_ms)
        self.assertGreater(bursty.e2el.p99_ms / poisson.e2el.p99_ms, 1.5)

    def test_normalize_duration_matches_configured_arrival_span(self) -> None:
        records = simulate_open_loop(
            self.server_10rps,
            OpenLoopWorkload(
                num_requests=501,
                request_rate_rps=5.0,
                burstiness=0.25,
                seed=99,
                normalize_duration=True,
            ),
        )
        self.assertAlmostEqual(records[0].scheduled_arrival_s, 0.0, places=12)
        self.assertAlmostEqual(records[-1].scheduled_arrival_s, 100.0, places=9)

    def test_gamma_burstiness_empirical_squared_cv(self) -> None:
        # C_a^2 = Var(A) / E[A]^2 should approximate 1 / burstiness = 4.0 for burstiness=0.25.
        records = simulate_open_loop(
            self.server_10rps,
            OpenLoopWorkload(
                num_requests=4000,
                request_rate_rps=8.0,
                burstiness=0.25,
                seed=123,
                normalize_duration=False,
            ),
        )
        gaps = [
            records[i].scheduled_arrival_s - records[i - 1].scheduled_arrival_s
            for i in range(1, len(records))
        ]
        mean_gap = sum(gaps) / len(gaps)
        var_gap = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        cv2 = var_gap / (mean_gap**2)
        self.assertAlmostEqual(cv2, 4.0, delta=0.5)

    def test_build_periodic_stalls_boundaries_and_errors(self) -> None:
        stalls = build_periodic_stalls(
            period_s=2.5, duration_s=0.2, horizon_s=6.0, first_stall_s=0.5
        )
        self.assertEqual(stalls, ((0.5, 0.7), (3.0, 3.2), (5.5, 5.7)))
        with self.assertRaises(ValueError):
            build_periodic_stalls(period_s=1.0, duration_s=1.0, horizon_s=5.0)

    def test_client_semaphore_hides_queue_from_in_flight_metrics(self) -> None:
        # Mirrors vllm/benchmarks/serve.py limited_request_func when max_concurrency caps in-flight.
        stalls = build_periodic_stalls(period_s=2.5, duration_s=0.2, horizon_s=300.0)
        summary = summarize_simulation(
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(
                    num_requests=1000,
                    request_rate_rps=9.0,
                    burstiness=1.0,
                    max_concurrency=4,
                    seed=42,
                ),
                stalls=stalls,
            )
        )
        # Post-semaphore in-flight E2EL looks artificially bounded at 600 ms.
        self.assertAlmostEqual(summary.in_flight_e2el.max_ms, 600.0, places=6)
        # True user-perceived E2EL (including client_queue_time) exposes the multi-second backlog.
        self.assertGreater(summary.client_queue.p99_ms, 1500.0)
        self.assertGreater(summary.e2el.p99_ms, summary.in_flight_e2el.p99_ms * 3.0)

    def test_single_token_output_has_zero_tpot_and_empty_itl(self) -> None:
        one_tok_server = ServerSpec(
            num_slots=1, prefill_ms=50.0, decode_step_ms=0.0, output_tokens=1
        )
        records = simulate_open_loop(
            one_tok_server,
            OpenLoopWorkload(
                num_requests=3,
                request_rate_rps=10.0,
                custom_arrivals_s=(0.0, 0.1, 0.2),
            ),
        )
        for rec in records:
            self.assertEqual(rec.itl_ms, ())
            self.assertEqual(rec.tpot_ms, 0.0)
            self.assertAlmostEqual(rec.ttft_ms, 50.0, places=9)
            self.assertAlmostEqual(rec.e2el_ms, 50.0, places=9)

    def test_exercise1_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            simulate_closed_loop(self.server_10rps, num_requests=0, concurrency=4)
        with self.assertRaises(ValueError):
            simulate_closed_loop(self.server_10rps, num_requests=10, concurrency=0)
        with self.assertRaises(ValueError):
            simulate_closed_loop(
                self.server_10rps, num_requests=10, concurrency=4, think_time_s=-1.0
            )
        with self.assertRaises(ValueError):
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(num_requests=10, request_rate_rps=0.0),
            )
        with self.assertRaises(ValueError):
            simulate_open_loop(
                self.server_10rps,
                OpenLoopWorkload(num_requests=10, request_rate_rps=5.0, burstiness=0.0),
            )
        with self.assertRaises(ValueError):
            advance_with_stalls(0.0, 0.5, stalls=((0.5, 0.8), (0.7, 0.9)))
        with self.assertRaises(ValueError):
            advance_with_stalls(0.0, 0.5, stalls=((0.5, 0.5),))
        with self.assertRaises(ValueError):
            percentile([1.0, 2.0], 101.0)


class TestExercise2GoodputAndCapacityPlanner(unittest.TestCase):
    """Tests for Goodput, TPOT-masked ITL detection, CB simulation, and capacity sizing."""

    def test_tpot_masks_2000ms_itl_spike_in_500_token_response(self) -> None:
        normal_itl = (20.0,) * 499
        hiccup_itl = (20.0,) * 249 + (2000.0,) + (20.0,) * 249
        records = [
            RequestTraceRecord(
                request_id="ok-1",
                arrival_s=0.0,
                prompt_tokens=1024,
                output_tokens=500,
                ttft_ms=200.0,
                itl_ms=normal_itl,
                e2el_ms=200.0 + sum(normal_itl),
            ),
            RequestTraceRecord(
                request_id="masked-hiccup",
                arrival_s=1.0,
                prompt_tokens=1024,
                output_tokens=500,
                ttft_ms=200.0,
                itl_ms=hiccup_itl,
                e2el_ms=200.0 + sum(hiccup_itl),
            ),
        ]
        # Exact TPOT for masked-hiccup: (498*20 + 2000) / 499 = 11960 / 499 ≈ 23.9679 ms.
        self.assertAlmostEqual(records[1].tpot_ms, 11960.0 / 499.0, places=9)

        slo = SLOConfig(
            max_ttft_ms=500.0,
            max_tpot_ms=50.0,
            max_itl_ms=200.0,
            min_attainment_ratio=0.90,
        )
        report = evaluate_goodput(records, slo=slo, duration_s=2.0)

        self.assertEqual(report.request_level_good_count, 2)
        self.assertAlmostEqual(report.request_level_attainment, 1.0, places=9)
        self.assertTrue(report.meets_request_slo_gate)

        self.assertEqual(report.token_level_good_count, 1)
        self.assertAlmostEqual(report.token_level_attainment, 0.5, places=9)
        self.assertFalse(report.meets_strict_itl_slo_gate)
        self.assertEqual(report.masked_by_tpot_request_ids, ("masked-hiccup",))
        self.assertAlmostEqual(report.max_itl_ms, 2000.0, places=9)

    def test_single_token_record_goodput_matches_vllm_tpot_zero_rule(self) -> None:
        rec = RequestTraceRecord(
            request_id="one-tok",
            arrival_s=0.0,
            prompt_tokens=128,
            output_tokens=1,
            ttft_ms=100.0,
            itl_ms=(),
            e2el_ms=100.0,
        )
        slo = SLOConfig(
            max_ttft_ms=200.0, max_tpot_ms=30.0, max_itl_ms=50.0, max_e2el_ms=150.0
        )
        report = evaluate_goodput([rec], slo=slo, duration_s=1.0)
        self.assertEqual(rec.tpot_ms, 0.0)
        self.assertEqual(report.request_level_good_count, 1)
        self.assertEqual(report.token_level_good_count, 1)
        self.assertEqual(report.masked_by_tpot_request_ids, ())

    def test_e2el_gate_rejects_slow_request_even_when_ttft_and_tpot_pass(self) -> None:
        rec = RequestTraceRecord(
            request_id="long-slow",
            arrival_s=0.0,
            prompt_tokens=512,
            output_tokens=101,
            ttft_ms=200.0,
            itl_ms=(30.0,) * 100,
            e2el_ms=3200.0,
        )
        slo = SLOConfig(
            max_ttft_ms=500.0, max_tpot_ms=50.0, max_itl_ms=60.0, max_e2el_ms=2500.0
        )
        report = evaluate_goodput([rec], slo=slo, duration_s=4.0)
        self.assertEqual(report.request_level_good_count, 0)
        self.assertEqual(report.token_level_good_count, 0)

    def test_continuous_batching_prefix_cache_contamination_reduces_ttft(self) -> None:
        base_model = ContinuousBatchingModel(
            max_batch_requests=32,
            max_tokens_per_step=512,
            base_step_ms=12.0,
            per_decode_token_ms=0.60,
            per_prefill_token_ms=0.08,
            prefix_cache_hit_ratio=0.0,
        )
        cached_model = ContinuousBatchingModel(
            max_batch_requests=32,
            max_tokens_per_step=512,
            base_step_ms=12.0,
            per_decode_token_ms=0.60,
            per_prefill_token_ms=0.08,
            prefix_cache_hit_ratio=0.90,
        )
        prompts = (1024, 1536, 2048, 4096)
        outputs = (64, 96, 128, 96)
        slo = SLOConfig(max_ttft_ms=600.0, max_tpot_ms=50.0, max_itl_ms=120.0)

        t0, d0 = simulate_continuous_batching_replica(
            base_model,
            5.0,
            160,
            prompts,
            outputs,
            warmup_requests=30,
            cooldown_requests=30,
            seed=42,
        )
        t90, d90 = simulate_continuous_batching_replica(
            cached_model,
            5.0,
            160,
            prompts,
            outputs,
            warmup_requests=30,
            cooldown_requests=30,
            seed=42,
        )
        r0 = evaluate_goodput(t0, slo=slo, duration_s=d0)
        r90 = evaluate_goodput(t90, slo=slo, duration_s=d90)
        self.assertEqual(len(t0), 100)
        self.assertLess(r90.p99_ttft_ms, r0.p99_ttft_ms)

    def test_capacity_planner_shows_raw_throughput_underprovisions(self) -> None:
        model = ContinuousBatchingModel(
            max_batch_requests=32,
            max_tokens_per_step=512,
            base_step_ms=12.0,
            per_decode_token_ms=0.60,
            per_prefill_token_ms=0.08,
        )
        prompts = (512, 768, 1024, 640, 1536, 512, 896, 1024, 768, 4096)
        outputs = (64, 96, 128, 64, 160, 80, 96, 128, 64, 192)
        slo = SLOConfig(
            max_ttft_ms=600.0,
            max_tpot_ms=50.0,
            max_itl_ms=120.0,
            min_attainment_ratio=0.90,
        )
        plan = plan_replica_capacity(
            model=model,
            slo=slo,
            candidate_rates_rps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
            target_peak_qps=40.0,
            prompt_lengths=prompts,
            output_lengths=outputs,
            headroom_ratio=0.20,
            burstiness=1.0,
            num_requests=240,
            warmup_requests=40,
            cooldown_requests=40,
            seed=42,
        )
        self.assertIsNotNone(plan.max_request_goodput_rps)
        self.assertIsNotNone(plan.max_strict_itl_goodput_rps)
        self.assertIsNotNone(plan.safe_replicas_from_request_goodput)
        self.assertIsNotNone(plan.safe_replicas_from_strict_itl_goodput)
        assert plan.max_request_goodput_rps is not None
        assert plan.safe_replicas_from_request_goodput is not None
        assert plan.safe_replicas_from_strict_itl_goodput is not None

        # Raw saturated throughput exceeds SLO-compliant Goodput, causing naive sizing to under-provision.
        self.assertGreater(plan.max_raw_throughput_rps, plan.max_request_goodput_rps)
        self.assertLess(
            plan.naive_replicas_from_raw, plan.safe_replicas_from_request_goodput
        )
        self.assertLessEqual(
            plan.safe_replicas_from_request_goodput,
            plan.safe_replicas_from_strict_itl_goodput,
        )
        # Verify exact ceiling formula.
        expected_naive = math.ceil(40.0 / (plan.max_raw_throughput_rps * 0.8))
        expected_safe = math.ceil(40.0 / (plan.max_request_goodput_rps * 0.8))
        self.assertEqual(plan.naive_replicas_from_raw, expected_naive)
        self.assertEqual(plan.safe_replicas_from_request_goodput, expected_safe)

    def test_capacity_planner_handles_unreachable_slo(self) -> None:
        model = ContinuousBatchingModel(
            max_batch_requests=16,
            max_tokens_per_step=512,
            base_step_ms=50.0,
            per_decode_token_ms=1.0,
            per_prefill_token_ms=0.2,
        )
        impossible_slo = SLOConfig(max_ttft_ms=10.0, max_tpot_ms=5.0, max_itl_ms=5.0)
        plan = plan_replica_capacity(
            model=model,
            slo=impossible_slo,
            candidate_rates_rps=(1.0, 2.0),
            target_peak_qps=10.0,
            prompt_lengths=(512,),
            output_lengths=(16,),
            num_requests=60,
            warmup_requests=10,
            cooldown_requests=10,
        )
        self.assertIsNone(plan.max_request_goodput_rps)
        self.assertIsNone(plan.safe_replicas_from_request_goodput)
        self.assertIsNone(plan.safe_replicas_from_strict_itl_goodput)

    def test_cb_single_token_output_and_zero_warmup(self) -> None:
        model = ContinuousBatchingModel(
            max_batch_requests=4,
            max_tokens_per_step=256,
            base_step_ms=10.0,
            per_decode_token_ms=0.5,
            per_prefill_token_ms=0.05,
        )
        trace, dur = simulate_continuous_batching_replica(
            model=model,
            arrival_rate_rps=2.0,
            num_requests=10,
            prompt_lengths=(128,),
            output_lengths=(1,),
            burstiness=float("inf"),
            warmup_requests=0,
            cooldown_requests=0,
        )
        self.assertEqual(len(trace), 10)
        self.assertGreater(dur, 4.0)
        for rec in trace:
            self.assertEqual(rec.itl_ms, ())
            self.assertEqual(rec.tpot_ms, 0.0)
            self.assertAlmostEqual(rec.ttft_ms, rec.e2el_ms, places=9)

    def test_coarse_chunk_budget_triggers_tpot_masked_itl_in_cb(self) -> None:
        coarse_model = ContinuousBatchingModel(
            max_batch_requests=32,
            max_tokens_per_step=1536,
            base_step_ms=12.0,
            per_decode_token_ms=0.60,
            per_prefill_token_ms=0.08,
        )
        prompts = (512, 768, 1024, 640, 1536, 512, 896, 1024, 768, 4096)
        outputs = (64, 96, 128, 64, 160, 80, 96, 128, 64, 192)
        slo = SLOConfig(
            max_ttft_ms=600.0,
            max_tpot_ms=50.0,
            max_itl_ms=120.0,
            min_attainment_ratio=0.90,
        )
        trace, dur = simulate_continuous_batching_replica(
            model=coarse_model,
            arrival_rate_rps=3.0,
            num_requests=240,
            prompt_lengths=prompts,
            output_lengths=outputs,
            warmup_requests=40,
            cooldown_requests=40,
            seed=42,
        )
        report = evaluate_goodput(trace, slo=slo, duration_s=dur)
        # At coarse chunk budget=1536, long prompt steps exceed 120 ms ITL while TPOT stays <50 ms.
        self.assertGreater(len(report.masked_by_tpot_request_ids), 0)
        self.assertGreater(
            report.request_level_attainment, report.token_level_attainment
        )

    def test_evaluate_goodput_rejects_invalid_itl_entries(self) -> None:
        slo = SLOConfig(max_ttft_ms=500.0, max_tpot_ms=50.0, max_itl_ms=100.0)
        bad_cases = (
            # NaN in itl_ms must NOT silently pass strict ITL SLO!
            (3, (20.0, float("nan"))),
            # +inf / -inf in itl_ms
            (3, (20.0, float("inf"))),
            # Negative itl_ms
            (3, (20.0, -5.0)),
            # Missing itl_ms entry (output_tokens=3 requires len == 2)
            (3, (20.0,)),
            # Extra itl_ms entry (output_tokens=2 requires len == 1)
            (2, (20.0, 20.0)),
            # Empty itl_ms when output_tokens > 1
            (4, ()),
        )
        for output_tokens, bad_itl in bad_cases:
            rec = RequestTraceRecord(
                request_id="bad-itl",
                arrival_s=0.0,
                prompt_tokens=64,
                output_tokens=output_tokens,
                ttft_ms=100.0,
                itl_ms=bad_itl,
                e2el_ms=150.0,
            )
            with self.assertRaises(ValueError):
                evaluate_goodput([rec], slo=slo, duration_s=1.0)

    def test_evaluate_goodput_auto_duration(self) -> None:
        slo = SLOConfig(max_ttft_ms=500.0, max_tpot_ms=50.0, max_itl_ms=100.0)
        records = [
            RequestTraceRecord(
                request_id="r0",
                arrival_s=1.0,
                prompt_tokens=64,
                output_tokens=3,
                ttft_ms=100.0,
                itl_ms=(20.0, 20.0),
                e2el_ms=140.0,
            ),
            RequestTraceRecord(
                request_id="r1",
                arrival_s=2.0,
                prompt_tokens=64,
                output_tokens=3,
                ttft_ms=100.0,
                itl_ms=(20.0, 20.0),
                e2el_ms=1000.0,  # ends at 3.0s => auto duration = 3.0 - 1.0 = 2.0s
            ),
        ]
        report = evaluate_goodput(records, slo=slo, duration_s=None)
        self.assertAlmostEqual(report.duration_s, 2.0, places=9)
        self.assertAlmostEqual(report.raw_request_throughput_rps, 1.0, places=9)

    def test_cb_zero_duration_steady_window_raises_value_error(self) -> None:
        # High arrival rate + single-token output with batch >= num_requests causes
        # warmup and steady requests to finish in the exact same step => zero span.
        model = ContinuousBatchingModel(
            max_batch_requests=16,
            max_tokens_per_step=512,
            base_step_ms=10.0,
            per_decode_token_ms=0.5,
            per_prefill_token_ms=0.01,
        )
        with self.assertRaises(ValueError):
            simulate_continuous_batching_replica(
                model=model,
                arrival_rate_rps=10000.0,
                num_requests=6,
                prompt_lengths=(16,),
                output_lengths=(1,),
                burstiness=float("inf"),
                warmup_requests=2,
                cooldown_requests=1,
            )

    def test_cb_decode_budget_saturation_defers_cleanly(self) -> None:
        # max_batch_requests=6 > max_tokens_per_step=2 forces decode budget saturation
        # once more than 2 requests are active in decode simultaneously.
        model = ContinuousBatchingModel(
            max_batch_requests=6,
            max_tokens_per_step=2,
            base_step_ms=10.0,
            per_decode_token_ms=1.0,
            per_prefill_token_ms=0.5,
        )
        trace, dur = simulate_continuous_batching_replica(
            model=model,
            arrival_rate_rps=50.0,
            num_requests=8,
            prompt_lengths=(2,),
            output_lengths=(4,),
            burstiness=float("inf"),
            warmup_requests=0,
            cooldown_requests=0,
        )
        self.assertEqual(len(trace), 8)
        self.assertGreater(dur, 0.0)
        for rec in trace:
            self.assertEqual(len(rec.itl_ms), rec.output_tokens - 1)
            self.assertGreater(rec.e2el_ms, rec.ttft_ms)

    def test_safe_ceil_replicas_avoids_ieee754_plus_one_drift(self) -> None:
        # 8.0 / (2.0 * 0.8) == 5.0 exactly, 0.3 / (0.1 * 1.0) == 3.0 (float 2.999... or 3.000...).
        self.assertEqual(_safe_ceil_replicas(8.0, 2.0, 0.8), 5)
        self.assertEqual(_safe_ceil_replicas(0.3, 0.1, 1.0), 3)
        self.assertEqual(_safe_ceil_replicas(40.0, 5.0, 0.8), 10)
        self.assertEqual(_safe_ceil_replicas(40.1, 5.0, 0.8), 11)

    def test_run_answers_cli_smoke_and_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                run_answers.main(["--output-dir", str(out_dir)])
            results_file = out_dir / "results.json"
            summary_file = out_dir / "summary.txt"
            self.assertTrue(results_file.is_file())
            self.assertTrue(summary_file.is_file())
            parsed = json.loads(results_file.read_text(encoding="utf-8"))
            self.assertIn("exercise_1_full_comparison", parsed)
            self.assertIn("exercise_2_capacity_plan", parsed)
            self.assertIn("Section 04.07", buf.getvalue())

            # Reject existing regular file as --output-dir.
            plain_file = tmp_path / "not_a_dir"
            plain_file.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(plain_file)])

            # Reject symlink as --output-dir.
            sym_dir = tmp_path / "sym_dir"
            sym_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(sym_dir)])

            # Reject symlink results.json inside an otherwise valid directory.
            sym_out = tmp_path / "sym_file_dir"
            sym_out.mkdir()
            (sym_out / "results.json").symlink_to(plain_file)
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(sym_out)])

    def test_exercise2_input_validation(self) -> None:
        slo = SLOConfig(max_ttft_ms=500.0, max_tpot_ms=50.0, max_itl_ms=100.0)
        with self.assertRaises(ValueError):
            evaluate_goodput([], slo=slo)
        with self.assertRaises(ValueError):
            evaluate_goodput(
                [
                    RequestTraceRecord(
                        request_id="bad",
                        arrival_s=0.0,
                        prompt_tokens=10,
                        output_tokens=2,
                        ttft_ms=100.0,
                        itl_ms=(10.0,),
                        e2el_ms=50.0,  # e2el < ttft
                    )
                ],
                slo=slo,
            )
        model = ContinuousBatchingModel(
            max_batch_requests=8,
            max_tokens_per_step=256,
            base_step_ms=10.0,
            per_decode_token_ms=0.5,
            per_prefill_token_ms=0.05,
        )
        with self.assertRaises(ValueError):
            plan_replica_capacity(
                model=model,
                slo=slo,
                candidate_rates_rps=(1.0,),
                target_peak_qps=10.0,
                prompt_lengths=(128,),
                output_lengths=(16,),
                headroom_ratio=1.0,
            )


if __name__ == "__main__":
    unittest.main()
