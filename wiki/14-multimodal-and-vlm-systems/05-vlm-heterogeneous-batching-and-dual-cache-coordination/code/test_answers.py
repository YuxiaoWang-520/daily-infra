"""Unit tests for Chapter 14 Section 05 reference implementation."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    DualCacheCoordinatedScheduler,
    ECCPUAdmissionPool,
    allocate_elastic_burst_instances,
    partition_vit_miss_chunks,
    route_multimodal_epd_request,
    simulate_heterogeneous_batching,
)
from exercises import (  # noqa: E402
    DualCacheRequest,
    ElasticGroupDemand,
    HeterogeneousRequest,
    MMImageSpan,
    ReplicaCacheView,
)
from run_answers import build_mixed_workload, run_all  # noqa: E402


class TestHeterogeneousBatchingAndElasticity(unittest.TestCase):
    def test_stage_level_and_epd_eliminate_decode_stall(self) -> None:
        workload = build_mixed_workload()
        coupled = simulate_heterogeneous_batching(
            workload, policy="coupled_fcfs", token_budget=256, image_budget=1
        )
        stage = simulate_heterogeneous_batching(
            workload, policy="stage_level", token_budget=256, image_budget=1
        )
        epd = simulate_heterogeneous_batching(
            workload, policy="epd_disagg", token_budget=256, image_budget=1
        )
        self.assertGreater(coupled.tpot_violation_steps, 0)
        self.assertGreater(coupled.max_tpot_ms, 45.0)
        self.assertEqual(stage.tpot_violation_steps, 0)
        self.assertLessEqual(stage.max_tpot_ms, 45.0)
        self.assertGreater(stage.slo_attainment, coupled.slo_attainment)
        self.assertEqual(epd.tpot_violation_steps, 0)
        self.assertLessEqual(epd.max_tpot_ms, 45.0)
        self.assertGreater(epd.slo_attainment, coupled.slo_attainment)
        self.assertGreater(epd.goodput_rps, coupled.goodput_rps)

    def test_text_only_single_output_and_duplicate_req_id_rejected(self) -> None:
        txt_only = [
            HeterogeneousRequest("t1", 0.0, 64, 0, 1, 100.0, 30.0),
            HeterogeneousRequest("t2", 5.0, 64, 0, 1, 100.0, 30.0),
        ]
        res = simulate_heterogeneous_batching(
            txt_only, policy="epd_disagg", token_budget=256, image_budget=1
        )
        self.assertEqual(res.slo_met_requests, 2)
        self.assertEqual(res.max_tpot_ms, 0.0)

        dup = [
            HeterogeneousRequest("dup", 0.0, 64, 2, 2, 200.0, 30.0),
            HeterogeneousRequest("dup", 10.0, 64, 0, 2, 200.0, 30.0),
        ]
        with self.assertRaises(ValueError):
            simulate_heterogeneous_batching(
                dup, policy="epd_disagg", token_budget=256, image_budget=1
            )

    def test_vit_dp_chunk_partition_boundaries(self) -> None:
        self.assertEqual(
            partition_vit_miss_chunks([], 1280, dp_shards=2).chunks,
            (),
        )

        single = partition_vit_miss_chunks([500, 500, 500], 1000, dp_shards=1)
        self.assertEqual(single.chunks, ((0, 2), (2, 3)))
        self.assertEqual(single.chunk_peak_loads, ((1000,), (500,)))

        res = partition_vit_miss_chunks(
            [256, 512, 1024, 256, 768, 512],
            max_patches_per_rank=1280,
            dp_shards=2,
        )
        # Verify full contiguous coverage of [0, 6) with no gaps or overlaps.
        self.assertEqual(res.chunks[0][0], 0)
        self.assertEqual(res.chunks[-1][1], 6)
        for prev, nxt in zip(res.chunks, res.chunks[1:]):
            self.assertEqual(prev[1], nxt[0])
        for loads in res.chunk_peak_loads:
            self.assertLessEqual(max(loads), 1280)

        fast_res = partition_vit_miss_chunks(
            [300, 300, 300, 300],
            max_patches_per_rank=800,
            dp_shards=2,
        )
        self.assertEqual(fast_res.chunks, ((0, 4),))
        self.assertTrue(fast_res.used_fast_bound)

        pinned = partition_vit_miss_chunks(
            [600, 600, 600],
            max_patches_per_rank=1000,
            dp_shards=2,
            pinned_ranks=[0, 0, 1],
        )
        self.assertEqual(pinned.chunks, ((0, 1), (1, 3)))
        self.assertFalse(pinned.used_fast_bound)

        with self.assertRaises(ValueError):
            partition_vit_miss_chunks(
                [100, 200],
                500,
                dp_shards=2,
                pinned_ranks=[True, 0],  # type: ignore[list-item]
            )
        with self.assertRaises(ValueError):
            partition_vit_miss_chunks([100, 200], 500, dp_shards=2, pinned_ranks=[0])

    def test_elastic_burst_allocation_beats_naive_split(self) -> None:
        res = allocate_elastic_burst_instances(
            [
                ElasticGroupDemand("text_only", 3.0),
                ElasticGroupDemand("multimodal", 5.0),
            ],
            total_instances=12,
        )
        self.assertEqual(sum(res.assigned_instances.values()), 12)
        self.assertAlmostEqual(res.min_burst_tolerance, 1.4)
        self.assertGreater(res.min_burst_tolerance, 6.0 / 5.0)


class TestDualCacheCoordinationAndRouting(unittest.TestCase):
    def test_partial_hit_skip_and_kv_oom_ec_restore(self) -> None:
        sched = DualCacheCoordinatedScheduler(
            ec_capacity_embeds=200,
            kv_capacity_blocks=20,
            block_size=16,
            ec_compute_budget=100,
        )
        sched.seed_ec("img_old_0", 120)
        sched.seed_ec("img_old_1", 60)

        r_partial = DualCacheRequest(
            req_id="r_partial",
            total_tokens=128,
            prefix_hit_tokens=32,
            images=(MMImageSpan("img_miss_a", 16, 64, 110),),
        )
        r_kv_oom = DualCacheRequest(
            req_id="r_kv_oom",
            total_tokens=400,
            prefix_hit_tokens=0,
            images=(MMImageSpan("img_new_b", 10, 100, 100),),
        )
        report = sched.schedule_step([r_partial, r_kv_oom])
        self.assertEqual(report.admitted_req_ids, ())
        self.assertEqual(report.skipped_partial_hit_req_ids, ("r_partial",))
        self.assertEqual(report.failed_kv_oom_req_ids, ("r_kv_oom",))
        self.assertEqual(report.ec_restored_hashes, ("img_old_0",))
        self.assertEqual(report.ec_freeable_queue, ("img_old_0", "img_old_1"))
        self.assertEqual(report.ec_free_slots, 20)

    def test_ec_hit_rollback_preserves_fifo_and_multi_victim_restore(self) -> None:
        sched = DualCacheCoordinatedScheduler(
            ec_capacity_embeds=200, kv_capacity_blocks=10, block_size=16
        )
        sched.seed_ec("img_a", 50)
        sched.seed_ec("img_b", 50)
        sched.seed_ec("img_c", 50)
        # Hitting img_a + evicting img_b & img_c for img_d, then failing KV OOM
        # must keep exact FIFO order ("img_a", "img_b", "img_c").
        r_oom = DualCacheRequest(
            req_id="r_oom",
            total_tokens=320,
            prefix_hit_tokens=0,
            images=(
                MMImageSpan("img_a", 0, 16, 50),
                MMImageSpan("img_d", 16, 16, 120),
            ),
        )
        rep = sched.schedule_step([r_oom])
        self.assertEqual(rep.failed_kv_oom_req_ids, ("r_oom",))
        self.assertEqual(rep.ec_freeable_queue, ("img_a", "img_b", "img_c"))

        # Duplicate req_id across steps must raise ValueError.
        r_ok = DualCacheRequest(
            req_id="r_live",
            total_tokens=64,
            prefix_hit_tokens=0,
            images=(MMImageSpan("img_a", 0, 16, 50),),
        )
        self.assertEqual(sched.schedule_step([r_ok]).admitted_req_ids, ("r_live",))
        with self.assertRaises(ValueError):
            sched.schedule_step([r_ok])

    def test_metadata_only_covered_vs_uncovered(self) -> None:
        sched = DualCacheCoordinatedScheduler(
            ec_capacity_embeds=128, kv_capacity_blocks=16, block_size=16
        )
        sched.seed_ec("img_ec_hit", 32)
        r_meta_covered = DualCacheRequest(
            req_id="r_covered",
            total_tokens=128,
            prefix_hit_tokens=48,
            images=(
                MMImageSpan("img_kv_hit", 0, 32, 32, has_raw_media=False),
                MMImageSpan("img_ec_hit", 48, 32, 32, has_raw_media=False),
            ),
        )
        r_meta_miss = DualCacheRequest(
            req_id="r_meta_miss",
            total_tokens=128,
            prefix_hit_tokens=0,
            images=(MMImageSpan("img_missing", 16, 64, 64, has_raw_media=False),),
        )
        report = sched.schedule_step([r_meta_covered, r_meta_miss])
        self.assertEqual(report.admitted_req_ids, ("r_covered",))
        self.assertEqual(report.metadata_missing_req_ids, ("r_meta_miss",))

    def test_ec_cpu_running_protection_reclaim_atomicity_and_heap(self) -> None:
        pool = ECCPUAdmissionPool(total_blocks=10)
        self.assertTrue(pool.reserve_admission("r1", {"k_run": 4}, running=True))
        # Expanding r1 beyond free_blocks must NOT self-reclaim or leak k_run.
        self.assertFalse(
            pool.reserve_admission("r1", {"k_run": 4, "k_extra": 8}, running=True)
        )
        self.assertNotIn("k_extra", pool.reserved_by_key)
        pool.release_admission("r1")
        self.assertEqual(pool.free_blocks, 10)

        # Re-establish r1(4) + w_blk(4); failed reclamation by r2(8) with w_blk blocked
        # must NOT evict w_blk since free(2) + w_blk(4) = 6 < 8.
        self.assertTrue(pool.reserve_admission("r1", {"k_run": 4}, running=True))
        self.assertTrue(pool.reserve_admission("w_blk", {"k_wait": 4}, running=False))
        pool.set_waiting_kv_lookup_blocked("w_blk", True)
        self.assertFalse(pool.reserve_admission("r2", {"k_big": 8}, running=False))
        self.assertIn("w_blk", pool.claims)
        self.assertEqual(pool.free_blocks, 2)

        # Running r3 requesting 4 blocks CAN reclaim w_blk(4) without touching r1(4).
        self.assertTrue(pool.reserve_admission("r3", {"k_r3": 4}, running=True))
        self.assertIn("r1", pool.claims)
        self.assertNotIn("w_blk", pool.claims)

        # Mismatched block count for already-reserved key raises ValueError.
        with self.assertRaises(ValueError):
            pool.reserve_admission("r4", {"k_run": 5})

        # Unblocked waiter regains FIFO order via min-heap ahead of w_later.
        pool.release_admission("r2")
        self.assertFalse(pool.reserve_admission("w_later", {"k_later": 4}))
        self.assertEqual(pool.first_eligible_waiter(), "w_later")
        pool.set_waiting_kv_lookup_blocked("w_blk", False)
        self.assertEqual(pool.first_eligible_waiter(), "w_blk")

        # Caller's own dropped keys must not be double-counted in reclaim check.
        pool2 = ECCPUAdmissionPool(total_blocks=10)
        self.assertTrue(pool2.reserve_admission("r2", {"k_r2": 3}, running=True))
        self.assertTrue(pool2.reserve_admission("r1", {"k_old": 4}, running=True))
        self.assertTrue(pool2.reserve_admission("w1", {"k_w": 2}, running=False))
        self.assertFalse(pool2.reserve_admission("r1", {"k_new": 9}, running=True))
        self.assertIn("w1", pool2.claims)
        self.assertEqual(pool2.reserved_by_key["k_w"], 2)

    def test_joint_kv_first_routing_and_span_dedup(self) -> None:
        req = DualCacheRequest(
            req_id="multi_turn",
            total_tokens=320,
            prefix_hit_tokens=0,
            images=(
                MMImageSpan("img_1", 16, 64, 64),
                MMImageSpan("img_2", 128, 64, 64),
                MMImageSpan("img_2", 200, 64, 64),
            ),
        )
        replicas = [
            ReplicaCacheView(
                "pd_0", "PD", kv_prefix_hit_tokens=96, queue_penalty_ms=4.0
            ),
            ReplicaCacheView(
                "pd_1", "PD", kv_prefix_hit_tokens=0, queue_penalty_ms=1.0
            ),
            ReplicaCacheView(
                "e_0",
                "E",
                ec_resident_hashes=frozenset({"img_2"}),
                queue_penalty_ms=2.0,
            ),
        ]
        naive = route_multimodal_epd_request(req, replicas, strategy="naive_e_first")
        joint = route_multimodal_epd_request(req, replicas, strategy="joint_kv_first")
        # Duplicate img_2 must only be counted once (35 ms, not 70 ms).
        self.assertEqual(naive.estimated_encode_ms, 35.0)
        self.assertEqual(len(naive.ec_cache_hit_hashes), 1)
        self.assertEqual(joint.selected_pd_replica, "pd_0")
        self.assertEqual(joint.covered_by_kv_hashes, ("img_1",))
        self.assertEqual(joint.dispatched_to_e, {"img_2": "e_0"})
        self.assertEqual(joint.estimated_encode_ms, 0.0)

        # Deterministic tie-breaking across equal PD scores picks smallest replica_id.
        tie_pd = [
            ReplicaCacheView(
                "pd_b", "PD", kv_prefix_hit_tokens=64, queue_penalty_ms=1.0
            ),
            ReplicaCacheView(
                "pd_a", "PD", kv_prefix_hit_tokens=64, queue_penalty_ms=1.0
            ),
            ReplicaCacheView("e_0", "E"),
        ]
        self.assertEqual(
            route_multimodal_epd_request(
                req, tie_pd, strategy="joint_kv_first"
            ).selected_pd_replica,
            "pd_a",
        )

    def test_validation_and_cli_smoke(self) -> None:
        with self.assertRaises(ValueError):
            HeterogeneousRequest("bad", -1.0, 10, 0, 5, 100.0, 20.0)
        with self.assertRaises(ValueError):
            HeterogeneousRequest("nan", math.nan, 10, 0, 5, 100.0, 20.0)
        with self.assertRaises(ValueError):
            HeterogeneousRequest("inf", math.inf, 10, 0, 5, 100.0, 20.0)
        with self.assertRaises(ValueError):
            MMImageSpan("bool_flag", 0, 10, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ReplicaCacheView("r", "PD", ec_resident_hashes={"a"})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DualCacheRequest("r", 64, 0, [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            allocate_elastic_burst_instances(
                [ElasticGroupDemand("a", 1.0), ElasticGroupDemand("b", 1.0)],
                total_instances=1,
            )
        summary = run_all()
        self.assertIn("exercise_1", summary)
        self.assertIn("exercise_2", summary)


if __name__ == "__main__":
    unittest.main()
