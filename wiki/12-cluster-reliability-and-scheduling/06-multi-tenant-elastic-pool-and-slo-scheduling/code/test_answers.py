"""Unit tests for Section 12.06 exercises and reference solutions."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    allocate_with_elastic_quota,
    compute_marginal_goodput_bid,
    generate_colocation_trace,
    normalize_eviction_key,
    predict_batch_latency_ms,
    select_preemption_victims,
    simulate_elastic_colocation,
    solve_slo_token_budget,
)
from exercises import (  # noqa: E402
    ActiveRequest,
    BidContext,
    BiddingConfig,
    CandidateRequest,
    ClusterRequestEvent,
    ElasticClusterConfig,
    LatencyModelConfig,
    PolicyName,
    PolicySimResult,
    PreemptionQuery,
    QuotaPoolState,
)


class TestElasticPoolScheduling(unittest.TestCase):
    """Verify mathematical invariants, priority polarity, KV quotas, and simulation."""

    def test_latency_and_quadratic_budget_solver(self) -> None:
        cfg = LatencyModelConfig()
        lat_c0 = predict_batch_latency_ms(2048, 0, cfg)
        lat_c40k = predict_batch_latency_ms(2048, 40960, cfg)
        self.assertAlmostEqual(lat_c0, 50.99, delta=0.5)
        self.assertAlmostEqual(lat_c40k, 124.23, delta=0.5)

        p_off = solve_slo_token_budget(
            online_compute_tokens=16,
            total_context_tokens=16384,
            latency_budget_ms=40.0,
            max_batch_tokens=4096,
            cfg=cfg,
        )
        self.assertGreater(p_off, 0)
        self.assertLessEqual(
            predict_batch_latency_ms(16 + p_off, 16384, cfg),
            40.0,
        )
        self.assertGreater(
            predict_batch_latency_ms(16 + p_off + 1, 16384, cfg),
            40.0,
        )
        self.assertEqual(
            solve_slo_token_budget(2048, 40960, 40.0, 4096, cfg),
            0,
        )

    def test_eviction_priority_polarity(self) -> None:
        # Under low_value_first=True (0=urgent online, 10=offline),
        # normalized heap keys must pop offline (10) before online (0).
        k_on = normalize_eviction_key(0, 100.0, low_value_first=True)
        k_off = normalize_eviction_key(10, 105.0, low_value_first=True)
        self.assertLess(k_off, k_on)

        # Under low_value_first=False (10=urgent online, 0=offline),
        # normalized heap keys must pop offline (0) before online (10).
        k_on_hi = normalize_eviction_key(10, 100.0, low_value_first=False)
        k_off_lo = normalize_eviction_key(0, 105.0, low_value_first=False)
        self.assertLess(k_off_lo, k_on_hi)

    def test_preemption_victim_selection_and_ic_cost(self) -> None:
        running = [
            ActiveRequest("on-1", "online", 0, 1.0, 512, 520, 64, 8, 34, True),
            ActiveRequest("off-1", "offline", 10, 0.5, 2048, 1024, 128, 0, 64, True),
            ActiveRequest("off-2", "offline", 10, 2.0, 2048, 512, 128, 0, 32, False),
        ]
        # Incoming online (prio=0), gap=0 -> pick newer off-2 then off-1, never on-1.
        plan = select_preemption_victims(
            running,
            PreemptionQuery(
                candidate_priority=0,
                needed_blocks=40,
                needed_compute_tokens=0,
                min_priority_gap=0,
                low_value_first=True,
                ic_overhead_ms=2.5,
            ),
        )
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.victim_ids, ("off-2", "off-1"))
        self.assertEqual(plan.reclaimed_blocks, 96)
        self.assertEqual(plan.recompute_tokens_lost, 512)
        self.assertAlmostEqual(plan.checkpoint_overhead_ms, 2.5)

        # When threshold requires gap > 10, diff 10 is insufficient.
        blocked = select_preemption_victims(
            running,
            PreemptionQuery(
                candidate_priority=0,
                needed_blocks=10,
                needed_compute_tokens=0,
                min_priority_gap=10,
                low_value_first=True,
            ),
        )
        self.assertFalse(blocked.feasible)
        self.assertEqual(blocked.victim_ids, ())

    def test_elastic_hard_floor_kv_quota(self) -> None:
        pool = QuotaPoolState(
            total_blocks=100,
            hard_floors={"online": 40, "deadline": 20, "offline": 0},
            hard_caps={"online": 100, "deadline": 80, "offline": 80},
            used_blocks={"online": 10, "deadline": 10, "offline": 0},
        )
        pool2, ok1 = allocate_with_elastic_quota(pool, "offline", 40)
        self.assertTrue(ok1)
        self.assertEqual(pool2.used_blocks["offline"], 40)

        _, ok2 = allocate_with_elastic_quota(pool2, "offline", 1)
        self.assertFalse(ok2)

        pool3, ok3 = allocate_with_elastic_quota(pool2, "online", 30)
        self.assertTrue(ok3)
        self.assertEqual(pool3.used_blocks["online"], 40)

    def test_marginal_goodput_bidding(self) -> None:
        cfg = BiddingConfig()
        urgent_dl = CandidateRequest("dl-urgent", "deadline", 0.0, 40, 2.0, 2.0, 5.0)
        relaxed_dl = CandidateRequest("dl-relax", "deadline", 0.0, 40, 2.0, 2.0, 5.0)
        hopeless_dl = CandidateRequest("dl-late", "deadline", 0.0, 200, 2.0, 2.0, 2.0)
        offline = CandidateRequest("off", "offline", 0.0, 200, 1.0, 60.0, None)

        b_urgent = compute_marginal_goodput_bid(
            urgent_dl, BidContext(4.0, 20.0, 4, 0.5), cfg
        )
        b_relax = compute_marginal_goodput_bid(
            relaxed_dl, BidContext(0.5, 20.0, 4, 0.5), cfg
        )
        b_late = compute_marginal_goodput_bid(
            hopeless_dl, BidContext(1.95, 20.0, 4, 0.5), cfg
        )
        b_off = compute_marginal_goodput_bid(
            offline, BidContext(4.0, 20.0, 4, 0.5), cfg
        )

        self.assertGreater(b_urgent, b_relax)
        self.assertGreater(b_urgent, b_off)
        self.assertEqual(b_late, 0.0)

    def test_four_policy_simulation_ordering(self) -> None:
        cfg = ElasticClusterConfig(horizon_sec=120.0, seed=20261231)
        events = generate_colocation_trace(cfg)
        self.assertGreater(len(events), 200)

        policies: tuple[PolicyName, ...] = (
            "static_segregated",
            "naive_colocate_fcfs",
            "priority_static_quota",
            "elastic_slo_bidding",
        )
        res_map: dict[PolicyName, PolicySimResult] = {}
        for pol in policies:
            r = simulate_elastic_colocation(events, pol, cfg)
            res_map[pol] = r
            self.assertTrue(math.isfinite(r.total_goodput_score))

        elastic = res_map["elastic_slo_bidding"]
        naive = res_map["naive_colocate_fcfs"]
        static_seg = res_map["static_segregated"]
        static_quota = res_map["priority_static_quota"]

        expected_online = sum(1 for e in events if e.tier == "online")
        expected_dl = sum(1 for e in events if e.tier == "deadline")
        for r in res_map.values():
            self.assertEqual(r.online_total, expected_online)
            self.assertEqual(r.deadline_total, expected_dl)

        self.assertGreater(elastic.online_slo_rate, naive.online_slo_rate)
        self.assertGreater(elastic.online_slo_rate, static_seg.online_slo_rate)
        self.assertLess(elastic.online_p99_itl_ms, naive.online_p99_itl_ms)
        self.assertLessEqual(elastic.online_p99_itl_ms, cfg.online_itl_budget_ms)
        self.assertGreater(
            elastic.offline_tokens_per_sec, static_quota.offline_tokens_per_sec
        )
        self.assertGreater(elastic.deadline_rate, static_quota.deadline_rate)
        self.assertGreater(elastic.total_goodput_score, static_seg.total_goodput_score)
        self.assertGreater(elastic.total_goodput_score, naive.total_goodput_score)

    def test_unstarted_tail_and_infeasible_preemption_regression(self) -> None:
        # Finding 1: unstarted tail online request must not get Goodput credit.
        cfg = ElasticClusterConfig(
            num_replicas=2,
            static_online_replicas=1,
            kv_blocks_per_replica=40,
            online_floor_blocks_per_replica=20,
            deadline_floor_blocks_per_replica=10,
            horizon_sec=1.0,
        )
        events = [
            ClusterRequestEvent(
                "on-tail", "online", 0.999, 2048, 80, 500.0, 40.0, None, 3.0
            )
        ]
        res = simulate_elastic_colocation(events, "elastic_slo_bidding", cfg)
        self.assertEqual(res.online_ttft_met, 0)
        self.assertEqual(res.online_itl_met, 0)
        self.assertEqual(res.online_slo_rate, 0.0)
        self.assertEqual(res.total_goodput_score, 0.0)

        # Finding 5 regression: invalid replica split raises ValueError.
        bad_cfg = ElasticClusterConfig(num_replicas=2, static_online_replicas=2)
        with self.assertRaises(ValueError):
            simulate_elastic_colocation(events, "static_segregated", bad_cfg)

    def test_run_answers_atomic_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sec1206-test"
            proc1 = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    str(CODE_DIR / "run_answers.py"),
                    "--output-dir",
                    str(out_dir),
                    "--horizon-sec",
                    "60.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, proc1.stderr)
            self.assertTrue((out_dir / "results.json").is_file())
            proc2 = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    str(CODE_DIR / "run_answers.py"),
                    "--output-dir",
                    str(out_dir),
                    "--horizon-sec",
                    "60.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc2.returncode, 0)


if __name__ == "__main__":
    unittest.main()
