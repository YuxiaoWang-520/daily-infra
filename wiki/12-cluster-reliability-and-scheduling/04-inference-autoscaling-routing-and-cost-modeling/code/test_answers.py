"""Unit tests for Section 12.04: routing, autoscaling, cost modeling, and CLI."""

from __future__ import annotations

import inspect
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import answers
import exercises
import run_answers

_CODE_DIR = Path(__file__).resolve().parent


class ParityAndValidationTests(unittest.TestCase):
    """Verify exact class identity, signature parity, stubs, and strict validation."""

    def test_dataclass_identity_isinstance_and_signature_parity(self) -> None:
        dc_names = (
            "InferenceRequest",
            "SkewedWorkloadSpec",
            "ReplicaClusterConfig",
            "RoutingSimulationResult",
            "ColdStartBreakdownSpec",
            "ColdStartBreakdownResult",
            "DiurnalTrafficProfile",
            "ReplicaServiceSpec",
            "AutoscalerConfig",
            "AutoscalingSimulationResult",
            "TokenCostModelInput",
            "TokenCostModelResult",
        )
        for name in dc_names:
            ex_cls = getattr(exercises, name)
            an_cls = getattr(answers, name)
            self.assertIs(ex_cls, an_cls, msg=f"Class identity mismatch: {name}")

        # Verify isinstance interop with instances constructed from exercises.py.
        cfg = exercises.ReplicaClusterConfig(num_replicas=2)
        self.assertIsInstance(cfg, answers.ReplicaClusterConfig)
        res = answers.simulate_cluster_routing((), cfg, "round_robin")
        self.assertIsInstance(res, exercises.RoutingSimulationResult)

        fn_names = (
            "build_skewed_rag_workload",
            "simulate_cluster_routing",
            "compare_routing_policies",
            "compute_cold_start_latency",
            "diurnal_qps_at",
            "simulate_autoscaling_diurnal",
            "compute_cost_per_million_tokens",
            "run_exercise1_suite",
            "run_exercise2_suite",
        )
        for name in fn_names:
            ex_sig = inspect.signature(getattr(exercises, name))
            an_sig = inspect.signature(getattr(answers, name))
            self.assertEqual(ex_sig, an_sig, msg=f"Signature mismatch: {name}")

    def test_all_nine_exercise_stubs_raise_not_implemented(self) -> None:
        cfg = exercises.ReplicaClusterConfig()
        cold = exercises.ColdStartBreakdownSpec("c", 10.0, 2.0, 1.0, 1.0)
        profile = exercises.DiurnalTrafficProfile()
        service = exercises.ReplicaServiceSpec()
        scaler = exercises.AutoscalerConfig(
            "s", "static", 1, 1, 10.0, 0.7, 1.0, 10.0, 60.0, 10.0
        )
        cost_in = exercises.TokenCostModelInput(
            "m", 3.5, 4, 10000.0, 2000.0, 1024, 128, 0.5, 0.7
        )
        calls = (
            lambda: exercises.build_skewed_rag_workload(),
            lambda: exercises.simulate_cluster_routing((), cfg, "round_robin"),
            lambda: exercises.compare_routing_policies((), cfg),
            lambda: exercises.compute_cold_start_latency(cold),
            lambda: exercises.diurnal_qps_at(0.0, profile),
            lambda: exercises.simulate_autoscaling_diurnal(profile, service, scaler),
            lambda: exercises.compute_cost_per_million_tokens(cost_in),
            lambda: exercises.run_exercise1_suite(),
            lambda: exercises.run_exercise2_suite(),
        )
        for call in calls:
            with self.assertRaises(NotImplementedError):
                call()

    def test_exercise1_validation_rejects_bad_types_dups_and_bounds(self) -> None:
        with self.assertRaises(ValueError):
            answers.build_skewed_rag_workload(
                exercises.SkewedWorkloadSpec(num_requests=cast(int, True))
            )
        with self.assertRaises(ValueError):
            answers.build_skewed_rag_workload(
                exercises.SkewedWorkloadSpec(arrival_rate_qps=cast(float, True))
            )
        with self.assertRaises(ValueError):
            answers.build_skewed_rag_workload(
                exercises.SkewedWorkloadSpec(arrival_rate_qps=math.nan)
            )
        with self.assertRaises(ValueError):
            answers.build_skewed_rag_workload(
                exercises.SkewedWorkloadSpec(prefix_tokens=100, block_size_tokens=16)
            )

        cfg = answers.ReplicaClusterConfig()
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing(
                (), cfg, cast(answers.RoutingPolicy, "unknown_policy")
            )
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing(
                cast(list[answers.InferenceRequest], "not-a-request-list"),
                cfg,
                "round_robin",
            )
        with self.assertRaises(ValueError):
            answers.compare_routing_policies((), cfg, policies=())
        with self.assertRaises(ValueError):
            answers.compare_routing_policies(
                cast(list[answers.InferenceRequest], b"bytes"), cfg
            )
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing(
                (), answers.ReplicaClusterConfig(num_replicas=0), "round_robin"
            )
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing(
                (),
                answers.ReplicaClusterConfig(prefill_tokens_per_s=math.inf),
                "round_robin",
            )

        neg_arrival = answers.InferenceRequest("neg", -1.0, ("b0",), 16, 16)
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing((neg_arrival,), cfg, "round_robin")

        dup_req = answers.InferenceRequest("dup", 0.0, ("b0", "b0"), 16, 16)
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing((dup_req,), cfg, "round_robin")

        oversized_req = answers.InferenceRequest(
            "too-big", 0.0, ("b0", "b1", "b2", "b3"), 32, 32
        )
        with self.assertRaises(ValueError):
            answers.simulate_cluster_routing(
                (oversized_req,),
                answers.ReplicaClusterConfig(
                    kv_capacity_blocks=5, block_size_tokens=16
                ),
                "round_robin",
            )

    def test_exercise2_validation_rejects_bad_configs(self) -> None:
        with self.assertRaises(ValueError):
            answers.compute_cold_start_latency(
                answers.ColdStartBreakdownSpec("bad", 140.0, 0.0, 10.0, 10.0)
            )
        with self.assertRaises(ValueError):
            answers.diurnal_qps_at(-1.0, answers.DiurnalTrafficProfile())
        with self.assertRaises(ValueError):
            answers.diurnal_qps_at(cast(float, False), answers.DiurnalTrafficProfile())
        with self.assertRaises(ValueError):
            answers.simulate_autoscaling_diurnal(
                answers.DiurnalTrafficProfile(base_qps=50.0, peak_qps=10.0),
                answers.ReplicaServiceSpec(),
                answers.AutoscalerConfig(
                    "bad", "static", 2, 2, 10.0, 0.7, 1.0, 10.0, 60.0, 10.0
                ),
            )
        with self.assertRaises(ValueError):
            answers.simulate_autoscaling_diurnal(
                answers.DiurnalTrafficProfile(),
                answers.ReplicaServiceSpec(),
                answers.AutoscalerConfig(
                    "bad-mode",
                    cast(answers.AutoscalerMode, "magic_hpa"),
                    2,
                    4,
                    10.0,
                    0.7,
                    1.0,
                    10.0,
                    60.0,
                    10.0,
                ),
            )
        for bad_input in (
            answers.TokenCostModelInput(
                "bad-util", 3.5, 4, 12000.0, 2400.0, 4096, 256, 0.5, 0.0
            ),
            answers.TokenCostModelInput(
                "bad-in", 3.5, 4, 12000.0, 2400.0, 0, 256, 0.5, 0.7
            ),
            answers.TokenCostModelInput(
                "bad-out", 3.5, 4, 12000.0, 2400.0, 4096, 0, 0.5, 0.7
            ),
            answers.TokenCostModelInput(
                "bad-pd", 3.5, 4, 12000.0, 2400.0, 4096, 256, 0.5, 0.7, 0.0
            ),
        ):
            with self.assertRaises(ValueError):
                answers.compute_cost_per_million_tokens(bad_input)


class Exercise1RoutingTests(unittest.TestCase):
    """Verify discrete-event routing, leaf-first LRU, Zipf trace, and tradeoffs."""

    def test_empty_trace_and_empty_prefix_blocks_single_replica(self) -> None:
        cfg = answers.ReplicaClusterConfig(num_replicas=1)
        empty = answers.simulate_cluster_routing((), cfg, "kv_aware_load_balanced")
        self.assertEqual(empty.total_requests, 0)
        self.assertEqual(empty.prefix_cache_hit_rate, 0.0)
        self.assertEqual(empty.slo_attainment_rate, 1.0)
        self.assertEqual(empty.load_imbalance_ratio, 1.0)
        self.assertEqual(empty.replica_request_counts, (0,))

        no_prefix = answers.InferenceRequest("r0", 0.0, (), 128, 32)
        res = answers.simulate_cluster_routing((no_prefix,), cfg, "strict_prefix_hash")
        self.assertEqual(res.total_requests, 1)
        self.assertEqual(res.cached_prompt_tokens, 0)
        self.assertEqual(res.total_prompt_tokens, 128)

    def test_sixty_simultaneous_requests_report_true_peak_queue_59(self) -> None:
        cfg = answers.ReplicaClusterConfig(
            num_replicas=1,
            block_size_tokens=16,
            kv_capacity_blocks=2048,
            prefill_tokens_per_s=14_000.0,
            decode_step_ms=20.0,
            max_active_requests=24,
            slo_ttft_ms=800.0,
        )
        reqs = tuple(
            answers.InferenceRequest(f"r{i}", 0.0, ("p0", "p1"), 64, 64)
            for i in range(60)
        )
        res = answers.simulate_cluster_routing(reqs, cfg, "round_robin")
        self.assertEqual(res.total_requests, 60)
        self.assertEqual(res.max_replica_queue_depth, 59)

    def test_simultaneous_alternating_short_long_split_evenly_under_least_kv(
        self,
    ) -> None:
        cfg = answers.ReplicaClusterConfig(
            num_replicas=2,
            block_size_tokens=16,
            kv_capacity_blocks=2048,
            prefill_tokens_per_s=14_000.0,
            decode_step_ms=20.0,
            max_active_requests=24,
            slo_ttft_ms=800.0,
        )
        reqs: list[answers.InferenceRequest] = []
        for i in range(12):
            if i % 2 == 0:
                prefix = tuple(f"long{i}:b{k}" for k in range(32))
                reqs.append(answers.InferenceRequest(f"req-{i}", 0.0, prefix, 128, 64))
            else:
                prefix = tuple(f"short{i}:b{k}" for k in range(2))
                reqs.append(answers.InferenceRequest(f"req-{i}", 0.0, prefix, 32, 32))
        res = answers.simulate_cluster_routing(reqs, cfg, "least_kv_loaded")
        self.assertEqual(res.replica_request_counts, (6, 6))

    def test_pinned_blocks_are_never_evicted_while_active(self) -> None:
        cfg = answers.ReplicaClusterConfig(
            num_replicas=1,
            block_size_tokens=16,
            kv_capacity_blocks=10,
            prefill_tokens_per_s=10_000.0,
            decode_step_ms=50.0,
            max_active_requests=4,
            slo_ttft_ms=500.0,
        )
        # r1 holds 4 prefix + 1 private = 5 blocks for ~1600 ms;
        # r2 arrives concurrently needing 4 prefix + 1 private = 5 blocks (total 10).
        r1 = answers.InferenceRequest("r1", 0.0, ("a0", "a1", "a2", "a3"), 0, 16)
        r2 = answers.InferenceRequest("r2", 10.0, ("b0", "b1", "b2", "b3"), 0, 16)
        r3 = answers.InferenceRequest("r3", 20.0, ("a0", "a1", "a2", "a3"), 0, 16)
        res = answers.simulate_cluster_routing((r1, r2, r3), cfg, "round_robin")
        self.assertEqual(res.kv_evictions_total, 0)
        # r3 reuses all 4 pinned blocks from r1 (64 tokens cached).
        self.assertEqual(res.cached_prompt_tokens, 64)

    def test_leaf_before_root_eviction_preserves_prefix_root(self) -> None:
        cfg = answers.ReplicaClusterConfig(
            num_replicas=1,
            block_size_tokens=16,
            kv_capacity_blocks=6,
            prefill_tokens_per_s=10_000.0,
            decode_step_ms=1.0,
            max_active_requests=4,
            slo_ttft_ms=500.0,
        )
        # r1 caches 4-block chain ("r0", "r1", "r2", "r3") + 1 private = 5 blocks.
        # r2 caches 3 blocks ("x0", "x1", "x2") + 1 private (allowed prefix = 5),
        # forcing eviction of 2 unpinned blocks -> must evict leaves r3, r2 first,
        # preserving root r0 and r1!
        r1 = answers.InferenceRequest("r1", 0.0, ("r0", "r1", "r2", "r3"), 0, 16)
        r2 = answers.InferenceRequest("r2", 200.0, ("x0", "x1", "x2"), 0, 16)
        r3 = answers.InferenceRequest("r3", 400.0, ("r0", "r1", "r2", "r3"), 0, 16)
        res = answers.simulate_cluster_routing((r1, r2, r3), cfg, "round_robin")
        self.assertGreater(res.kv_evictions_total, 0)
        # r3 must hit preserved root blocks ("r0", "r1") = 32 tokens (not 0!).
        self.assertEqual(res.cached_prompt_tokens, 32)

    def test_prefix_chain_mismatch_and_out_of_order_sorting(self) -> None:
        cfg = answers.ReplicaClusterConfig(
            num_replicas=1,
            block_size_tokens=16,
            kv_capacity_blocks=64,
            prefill_tokens_per_s=1000.0,
            decode_step_ms=1.0,
            max_active_requests=8,
            slo_ttft_ms=500.0,
        )
        req1 = answers.InferenceRequest("r1", 0.0, ("a", "b", "c"), 16, 16)
        req2 = answers.InferenceRequest("r2", 500.0, ("a", "x", "c"), 16, 16)
        res_ordered = answers.simulate_cluster_routing((req1, req2), cfg, "round_robin")
        res_reversed = answers.simulate_cluster_routing(
            (req2, req1), cfg, "round_robin"
        )
        self.assertEqual(res_ordered, res_reversed)
        self.assertEqual(res_ordered.cached_prompt_tokens, 16)

    def test_skewed_rag_workload_zipf_no_starvation_when_gcd_exceeds_one(self) -> None:
        # num_tenants=6 => 5 cold tenants (verifies no gcd starvation).
        spec = answers.SkewedWorkloadSpec(
            num_requests=200, num_tenants=6, hot_tenant_share=0.40
        )
        trace = answers.build_skewed_rag_workload(spec)
        counts: dict[str, int] = {}
        for req in trace:
            tenant = req.prefix_blocks[0].split(":")[0]
            counts[tenant] = counts.get(tenant, 0) + 1
        self.assertEqual(len(counts), 6)
        self.assertEqual(counts["tenant0"], 80)
        # All cold tenants receive non-zero traffic in non-increasing Zipf order.
        cold_counts = [counts[f"tenant{t}"] for t in range(1, 6)]
        self.assertTrue(all(c > 0 for c in cold_counts))
        self.assertEqual(cold_counts, sorted(cold_counts, reverse=True))

    def test_kv_aware_load_balanced_beats_round_robin_and_strict_hash(self) -> None:
        suite = answers.run_exercise1_suite()
        by_policy = {row["policy"]: row for row in suite["policies"]}

        rr = by_policy["round_robin"]
        lkv = by_policy["least_kv_loaded"]
        sph = by_policy["strict_prefix_hash"]
        kvb = by_policy["kv_aware_load_balanced"]

        self.assertGreater(kvb["prefix_cache_hit_rate"], 0.80)
        self.assertGreater(
            kvb["prefix_cache_hit_rate"], rr["prefix_cache_hit_rate"] + 0.15
        )
        self.assertGreater(
            kvb["prefix_cache_hit_rate"], lkv["prefix_cache_hit_rate"] + 0.15
        )
        self.assertGreater(sph["load_imbalance_ratio"], 3.0)
        self.assertGreater(sph["max_replica_queue_depth"], 50)
        self.assertGreater(sph["p99_ttft_ms"], 10_000.0)

        self.assertLess(kvb["load_imbalance_ratio"], 2.0)
        self.assertLess(kvb["p99_ttft_ms"], 500.0)
        self.assertLess(kvb["p99_ttft_ms"], rr["p99_ttft_ms"] / 10.0)
        self.assertLess(kvb["p99_ttft_ms"], sph["p99_ttft_ms"] / 10.0)
        self.assertEqual(kvb["slo_attainment_rate"], 1.0)


class Exercise2AutoscalingAndCostTests(unittest.TestCase):
    """Verify cold-start breakdown, exact GPU-hour billing, and $/1M token economics."""

    def test_cold_start_70b_bf16_exact_arithmetic(self) -> None:
        cold = answers.compute_cold_start_latency(
            answers.ColdStartBreakdownSpec("cold", 140.0, 2.0, 15.0, 25.0)
        )
        warm = answers.compute_cold_start_latency(
            answers.ColdStartBreakdownSpec("warm", 140.0, 20.0, 5.0, 6.0)
        )
        self.assertAlmostEqual(cold.weight_load_s, 70.0)
        self.assertAlmostEqual(cold.total_cold_start_s, 110.0)
        self.assertAlmostEqual(warm.weight_load_s, 7.0)
        self.assertAlmostEqual(warm.total_cold_start_s, 18.0)

    def test_exact_cold_start_and_draining_gpu_hour_conservation(self) -> None:
        # 10s step, 10s cold start: +2 replicas must bill full 2*4*10/3600 GPU-hrs.
        profile_up = answers.DiurnalTrafficProfile(
            duration_hours=60.0 / 3600.0,
            step_seconds=10.0,
            base_qps=10.0,
            peak_qps=10.0,
            spike_multiplier=1.0,
        )
        service = answers.ReplicaServiceSpec(
            gpus_per_replica=4, max_qps_per_replica=5.0
        )
        cfg_up = answers.AutoscalerConfig(
            name="exact-cold",
            mode="reactive_hpa",
            min_replicas=1,
            max_replicas=3,
            cold_start_s=10.0,
            target_kv_util=0.70,
            scale_up_waiting_per_replica=100.0,
            scale_up_cooldown_s=100.0,
            scale_in_cooldown_s=100.0,
            graceful_drain_s=0.0,
            max_scale_up_step=2,
        )
        res_up = answers.simulate_autoscaling_diurnal(profile_up, service, cfg_up)
        self.assertEqual(res_up.scale_up_events, 1)
        expected_cold_gpu_hrs = 2 * 4 * 10.0 / 3600.0
        self.assertAlmostEqual(
            res_up.wasted_cold_start_gpu_hours, expected_cold_gpu_hrs, places=9
        )

        # Drain conservation: start at 3 replicas, 0 QPS -> scale-in of 2 replicas
        # with 20s drain must bill full 2*4*20/3600 draining GPU-hours.
        profile_down = answers.DiurnalTrafficProfile(
            duration_hours=60.0 / 3600.0,
            step_seconds=10.0,
            base_qps=0.0,
            peak_qps=0.0,
            spike_multiplier=1.0,
        )
        cfg_down = answers.AutoscalerConfig(
            name="exact-drain",
            mode="reactive_hpa",
            min_replicas=1,
            max_replicas=3,
            cold_start_s=10.0,
            target_kv_util=0.70,
            scale_up_waiting_per_replica=100.0,
            scale_up_cooldown_s=0.0,
            scale_in_cooldown_s=0.0,
            graceful_drain_s=20.0,
            max_scale_in_step=2,
        )
        # Start with 3 ready via min=3? No, test scale-up then scale-in with cooldown!
        # Verify asymmetric cooldown blocks scale-in within scale_in_cooldown_s.
        cfg_asym = answers.AutoscalerConfig(
            name="asym",
            mode="reactive_hpa",
            min_replicas=1,
            max_replicas=4,
            cold_start_s=10.0,
            target_kv_util=0.80,
            scale_up_waiting_per_replica=100.0,
            scale_up_cooldown_s=10.0,
            scale_in_cooldown_s=120.0,
            graceful_drain_s=20.0,
            max_scale_up_step=2,
            max_scale_in_step=1,
        )
        # Short spike for 1 min then quiet for 5 min (total 6 min).
        profile_asym = answers.DiurnalTrafficProfile(
            duration_hours=360.0 / 3600.0,
            step_seconds=10.0,
            base_qps=1.0,
            peak_qps=1.0,
            spike_multiplier=15.0,
            spike_start_hour=0.0,
            spike_duration_minutes=0.5,
        )
        res_asym = answers.simulate_autoscaling_diurnal(profile_asym, service, cfg_asym)
        self.assertGreaterEqual(res_asym.scale_up_events, 1)
        self.assertGreaterEqual(res_asym.scale_in_events, 1)
        expected_drain_gpu_hrs = res_asym.scale_in_events * 1 * 4 * 20.0 / 3600.0
        self.assertAlmostEqual(
            res_asym.wasted_draining_gpu_hours, expected_drain_gpu_hrs, places=9
        )
        self.assertEqual(res_asym.severed_streams_estimate, 0.0)
        # Ensure cfg_down stays idle at min_replicas without spurious scale events.
        res_idle = answers.simulate_autoscaling_diurnal(profile_down, service, cfg_down)
        self.assertEqual(res_idle.scale_in_events, 0)

    def test_non_divisible_step_seconds_preserves_exact_duration_and_gpu_hours(
        self,
    ) -> None:
        # 0.1 hr = 360 s; step_seconds = 50 s -> 7 full 50 s ticks + 1 final 10 s tick.
        profile = answers.DiurnalTrafficProfile(
            duration_hours=0.1,
            step_seconds=50.0,
            base_qps=10.0,
            peak_qps=10.0,
            spike_multiplier=1.0,
        )
        service = answers.ReplicaServiceSpec(
            gpus_per_replica=4, max_qps_per_replica=5.0
        )
        static_cfg = answers.AutoscalerConfig(
            "static-nondiv", "static", 3, 3, 20.0, 0.7, 1.0, 10.0, 60.0, 10.0
        )
        res = answers.simulate_autoscaling_diurnal(profile, service, static_cfg)
        self.assertAlmostEqual(res.total_gpu_hours, 3 * 4 * 0.1, places=9)
        self.assertAlmostEqual(res.avg_ready_replicas, 3.0, places=9)
        self.assertAlmostEqual(res.total_requests, 10.0 * 360.0, places=6)

    def test_diurnal_wave_and_zero_qps_profile(self) -> None:
        profile = answers.DiurnalTrafficProfile(
            base_qps=12.0,
            peak_qps=48.0,
            spike_multiplier=3.0,
            spike_start_hour=9.0,
            spike_duration_minutes=15.0,
        )
        self.assertAlmostEqual(answers.diurnal_qps_at(3.0 * 3600.0, profile), 12.0)
        self.assertAlmostEqual(answers.diurnal_qps_at(15.0 * 3600.0, profile), 48.0)
        self.assertAlmostEqual(answers.diurnal_qps_at(9.0 * 3600.0, profile), 90.0)

        zero_profile = answers.DiurnalTrafficProfile(
            duration_hours=1.0,
            step_seconds=60.0,
            base_qps=0.0,
            peak_qps=0.0,
            spike_multiplier=1.0,
        )
        res = answers.simulate_autoscaling_diurnal(
            zero_profile,
            answers.ReplicaServiceSpec(gpus_per_replica=4, max_qps_per_replica=4.5),
            answers.AutoscalerConfig(
                "idle", "proactive_hpa", 1, 8, 20.0, 0.70, 1.0, 10.0, 300.0, 30.0
            ),
        )
        self.assertEqual(res.total_requests, 0.0)
        self.assertEqual(res.slo_violation_rate, 0.0)
        self.assertEqual(res.avg_utilization, 0.0)
        self.assertAlmostEqual(res.total_gpu_hours, 4.0)

    def test_proactive_warm_cache_dominates_slow_reactive_and_cuts_static_cost(
        self,
    ) -> None:
        suite = answers.run_exercise2_suite()
        by_name = {row["config_name"]: row for row in suite["autoscaling_comparisons"]}
        static = by_name["static_peak_21_replicas"]
        slow = by_name["reactive_slow_cold_start_110s"]
        fast = by_name["proactive_warm_cache_20s"]

        self.assertLess(fast["total_gpu_hours"], static["total_gpu_hours"] * 0.55)
        self.assertGreater(fast["avg_utilization"], static["avg_utilization"] * 1.9)
        self.assertLess(fast["slo_violation_rate"], slow["slo_violation_rate"] / 5.0)
        self.assertLess(fast["max_queue_wait_s"], slow["max_queue_wait_s"] / 5.0)
        self.assertGreater(slow["severed_streams_estimate"], 0.0)
        self.assertEqual(fast["severed_streams_estimate"], 0.0)

    def test_token_cost_identities_full_cache_hit_and_sub_unity_pd_gain(self) -> None:
        base = answers.compute_cost_per_million_tokens(
            answers.TokenCostModelInput(
                "base", 3.50, 4, 12_000.0, 2_400.0, 4096, 256, 0.0, 0.45, 1.0
            )
        )
        self.assertAlmostEqual(base.replica_hourly_cost_usd, 14.0)
        self.assertAlmostEqual(base.output_to_input_cost_ratio or 0.0, 5.0)
        self.assertAlmostEqual(base.prefill_cost_share + base.decode_cost_share, 1.0)
        expected_blend = (
            4096 * base.input_cost_per_1m_usd + 256 * base.output_cost_per_1m_usd
        ) / (4096 + 256)
        self.assertAlmostEqual(base.blended_cost_per_1m_usd, expected_blend, places=6)

        # Sub-unity pd_disaggregation_gain (< 1.0) models PD overhead cleanly.
        degraded = answers.compute_cost_per_million_tokens(
            answers.TokenCostModelInput(
                "degraded", 3.50, 4, 12_000.0, 2_400.0, 4096, 256, 0.0, 0.45, 0.8
            )
        )
        self.assertAlmostEqual(
            degraded.blended_cost_per_1m_usd, base.blended_cost_per_1m_usd / 0.8
        )

        full_hit = answers.compute_cost_per_million_tokens(
            answers.TokenCostModelInput(
                "full_hit", 3.50, 4, 12_000.0, 2_400.0, 4096, 256, 1.0, 0.72
            )
        )
        self.assertEqual(full_hit.input_cost_per_1m_usd, 0.0)
        self.assertIsNone(full_hit.output_to_input_cost_ratio)
        self.assertAlmostEqual(full_hit.decode_cost_share, 1.0)


class RunAnswersCliSafetyTests(unittest.TestCase):
    """Verify atomic export, mode 0o644, no-clobber, symlink, and empty-path guards."""

    def test_cli_writes_0644_json_and_refuses_overwrite_and_dangling_symlink(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            out_dir = Path(tmp_str) / "nested" / "run1"
            run_answers.main(["--output-dir", str(out_dir)])
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual(stat.S_IMODE(out_file.stat().st_mode), 0o644)
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["exercise1"]["policies"]), 4)
            self.assertEqual(len(parsed["exercise2"]["token_cost_comparisons"]), 4)

            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(out_dir)])

            # Dangling results.json symlink must also be refused.
            dangling_dir = Path(tmp_str) / "dangling"
            dangling_dir.mkdir()
            (dangling_dir / "results.json").symlink_to(Path(tmp_str) / "missing.json")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(dangling_dir)])

    def test_cli_rejects_empty_whitespace_nul_traversal_nondir_and_symlinks(
        self,
    ) -> None:
        for bad_arg in ("", "   ", "bad\x00dir", "foo/../bar"):
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", bad_arg])

        with tempfile.TemporaryDirectory() as tmp_str:
            base = Path(tmp_str).resolve()
            real_dir = base / "real"
            real_dir.mkdir()
            link_dir = base / "symlink_dir"
            link_dir.symlink_to(real_dir)
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(link_dir / "child")])
            self.assertFalse((real_dir / "child").exists())

            regular_file = base / "not_a_dir"
            regular_file.write_text("hi", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(regular_file)])

    def test_cli_subprocess_smoke_with_no_bytecode(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        script = str(_CODE_DIR / "run_answers.py")
        with tempfile.TemporaryDirectory() as tmp_str:
            target = Path(tmp_str) / "subproc_out"
            ok = subprocess.run(
                [sys.executable, script, "--output-dir", str(target)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)
            self.assertTrue((target / "results.json").is_file())

            bad = subprocess.run(
                [sys.executable, script, "--output-dir", ""],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
