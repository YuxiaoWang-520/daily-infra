"""Unit tests for Section 04.08 exercises and reference solutions."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

from answers import (
    analyze_kv_transfer_overlap,
    evaluate_fixed_pd_split,
    kv_bytes_per_token,
    plan_pd_pool,
    run_exercise1_suite,
    run_exercise2_suite,
    simulate_kv_leases,
)
from exercises import (
    BYTES_PER_GIB,
    BYTES_PER_KIB,
    ClusterNodeBudget,
    LeasePolicy,
    LeasePolicyConfig,
    LeaseRequest,
    LinkTransferSpec,
    ModelKVSpec,
    WorkloadSpec,
)
from run_answers import main as run_answers_main


class TestExercise1KVTransferOverlap(unittest.TestCase):
    """Verify exact KV byte ledger, pipeline recurrence, and crossover bandwidth."""

    def setUp(self) -> None:
        self.gqa70b_bf16 = ModelKVSpec(
            name="70B-GQA8-BF16",
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype_bytes=2,
        )
        self.gqa70b_fp8 = ModelKVSpec(
            name="70B-GQA8-FP8",
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype_bytes=1,
        )
        self.mha70b_bf16 = ModelKVSpec(
            name="70B-MHA64-BF16",
            num_layers=80,
            num_kv_heads=64,
            head_dim=128,
            kv_dtype_bytes=2,
        )

    def test_70b_gqa_exact_byte_ledger(self) -> None:
        bpt = kv_bytes_per_token(self.gqa70b_bf16)
        self.assertEqual(bpt, 320 * BYTES_PER_KIB)
        self.assertEqual(bpt * 4096, int(1.25 * BYTES_PER_GIB))
        self.assertEqual(bpt * 32768, 10 * BYTES_PER_GIB)
        self.assertEqual(kv_bytes_per_token(self.gqa70b_fp8), 160 * BYTES_PER_KIB)
        self.assertEqual(kv_bytes_per_token(self.mha70b_bf16), 8 * bpt)

    def test_closed_form_matches_discrete_pipeline(self) -> None:
        """Verify two-stage flow-shop identity across compute- and network-bound."""
        for bw_gbps in (40.0, 100.0, 320.0, 2400.0):
            link = LinkTransferSpec(
                name=f"link-{bw_gbps}",
                effective_bw_gbps_si=bw_gbps,
                num_parallel_links=1,
                request_overhead_ms=0.5,
                layer_overhead_ms=0.05,
            )
            rep = analyze_kv_transfer_overlap(self.gqa70b_bf16, link, 4096, 40.0)
            layers = self.gqa70b_bf16.num_layers
            t_p = 40.0
            t_tx = rep.total_kv_bytes / ((bw_gbps / 8.0) * 1e9) * 1000.0
            branch_compute = t_p + t_tx / layers + link.layer_overhead_ms
            branch_network = (
                t_p / layers
                + link.request_overhead_ms
                + t_tx
                + layers * link.layer_overhead_ms
            )
            expected = max(branch_compute, branch_network)
            self.assertAlmostEqual(rep.pipelined_ttft_ms, expected, places=3)

    def test_crossover_bandwidth_exact_boundary(self) -> None:
        """Above B* transfer is hidden behind compute; below B* it is exposed."""
        base_link = LinkTransferSpec(
            name="probe",
            effective_bw_gbps_si=400.0,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        )
        rep = analyze_kv_transfer_overlap(self.gqa70b_bf16, base_link, 4096, 40.0)
        if rep.crossover_bw_gb_s is None:
            self.fail("Expected finite crossover_bw_gb_s for 80-layer 4K model")

        b_star_gbps = rep.crossover_bw_gb_s * 8.0
        faster = LinkTransferSpec(
            name="above-crossover",
            effective_bw_gbps_si=b_star_gbps * 1.05,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        )
        slower = LinkTransferSpec(
            name="below-crossover",
            effective_bw_gbps_si=b_star_gbps * 0.95,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        )
        rep_fast = analyze_kv_transfer_overlap(self.gqa70b_bf16, faster, 4096, 40.0)
        rep_slow = analyze_kv_transfer_overlap(self.gqa70b_bf16, slower, 4096, 40.0)
        self.assertFalse(rep_fast.is_transfer_exposed)
        self.assertTrue(rep_slow.is_transfer_exposed)
        self.assertLess(rep_fast.pipelined_exposed_ms, rep_slow.pipelined_exposed_ms)

    def test_fp8_halves_transfer_time_and_crossover(self) -> None:
        link = LinkTransferSpec("IB-400G", effective_bw_gbps_si=320.0)
        rep_bf16 = analyze_kv_transfer_overlap(self.gqa70b_bf16, link, 4096, 40.0)
        rep_fp8 = analyze_kv_transfer_overlap(self.gqa70b_fp8, link, 4096, 40.0)
        self.assertAlmostEqual(
            rep_fp8.pure_transfer_ms * 2.0, rep_bf16.pure_transfer_ms, places=3
        )
        if rep_bf16.crossover_bw_gb_s is None or rep_fp8.crossover_bw_gb_s is None:
            self.fail("Expected finite crossover_bw_gb_s for BF16 and FP8")
        self.assertAlmostEqual(
            rep_fp8.crossover_bw_gb_s * 2.0, rep_bf16.crossover_bw_gb_s, places=3
        )

    def test_parallel_rail_links_scale_bandwidth_linearly(self) -> None:
        """Multi-rail NICs (num_parallel_links > 1) scale aggregate BW linearly."""
        single = LinkTransferSpec(
            "1x400G", effective_bw_gbps_si=320.0, num_parallel_links=1
        )
        octa = LinkTransferSpec(
            "8x400G", effective_bw_gbps_si=320.0, num_parallel_links=8
        )
        rep1 = analyze_kv_transfer_overlap(self.gqa70b_bf16, single, 32768, 2000.0)
        rep8 = analyze_kv_transfer_overlap(self.gqa70b_bf16, octa, 32768, 2000.0)
        self.assertAlmostEqual(rep8.aggregate_bw_gb_s, rep1.aggregate_bw_gb_s * 8.0)
        self.assertAlmostEqual(
            rep8.pure_transfer_ms * 8.0, rep1.pure_transfer_ms, places=2
        )

    def test_small_prompt_layerwise_overhead_fallback(self) -> None:
        """Mirror Splitwise: tiny prompts can be slower layer-wise than sequential."""
        link = LinkTransferSpec(
            name="IB-400G-eff",
            effective_bw_gbps_si=320.0,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        )
        rep = analyze_kv_transfer_overlap(self.gqa70b_bf16, link, 128, 3.0)
        self.assertFalse(rep.layerwise_is_faster)
        self.assertGreater(rep.pipelined_ttft_ms, rep.sequential_ttft_ms)

    def test_single_layer_always_exposed(self) -> None:
        """For L=1, transfer cannot overlap behind compute even with zero overhead."""
        one_layer = ModelKVSpec("1L", 1, 8, 128, 2)
        rep = analyze_kv_transfer_overlap(
            one_layer, LinkTransferSpec("IB-zero-oh", 400.0, 1, 0.0, 0.0), 1024, 10.0
        )
        self.assertIsNone(rep.crossover_bw_gb_s)
        self.assertTrue(rep.is_transfer_exposed)

    def test_exercise1_invalid_inputs(self) -> None:
        bad_model = ModelKVSpec("bad", 0, 8, 128, 2)
        good_link = LinkTransferSpec("ok", 400.0)
        with self.assertRaises(ValueError):
            kv_bytes_per_token(bad_model)
        with self.assertRaises(ValueError):
            analyze_kv_transfer_overlap(self.gqa70b_bf16, good_link, 0, 100.0)
        with self.assertRaises(ValueError):
            analyze_kv_transfer_overlap(
                self.gqa70b_bf16, LinkTransferSpec("bad", -10.0), 4096, 100.0
            )
        with self.assertRaises(ValueError):
            analyze_kv_transfer_overlap(self.gqa70b_bf16, good_link, 4096, 0.0)


class TestExercise2PlannerAndLeaseSim(unittest.TestCase):
    """Verify P:D integer ratio optimization and NIXL-style lease lifecycle."""

    def setUp(self) -> None:
        self.budget = ClusterNodeBudget(
            total_gpus=64,
            gpus_per_p=4,
            gpus_per_d=4,
            gpus_per_coloc=4,
            p_prefill_tok_per_s=16_000.0,
            d_decode_tok_per_s=2_400.0,
            d_kv_token_capacity=196_608,
            itl_slo_ms=35.0,
            coloc_prefill_efficiency=0.70,
            coloc_decode_efficiency=0.65,
        )

    def test_pd_ratio_shifts_sharply_between_rag_and_cot(self) -> None:
        rag = WorkloadSpec("RAG", 8192, 128, 12.0)
        chat = WorkloadSpec("Chat", 1024, 512, 32.0)
        cot = WorkloadSpec("CoT", 512, 4096, 8.0)
        plan_rag = plan_pd_pool(rag, self.budget)
        plan_chat = plan_pd_pool(chat, self.budget)
        plan_cot = plan_pd_pool(cot, self.budget)

        self.assertGreater(plan_rag.n_p, plan_rag.n_d)
        self.assertGreater(plan_cot.n_d, plan_cot.n_p)
        self.assertGreater(plan_rag.goodput_speedup, 1.05)
        self.assertGreater(plan_chat.goodput_speedup, 1.4)
        self.assertGreater(plan_cot.goodput_speedup, 1.3)

        budget_fp8 = ClusterNodeBudget(
            total_gpus=64,
            gpus_per_p=4,
            gpus_per_d=4,
            gpus_per_coloc=4,
            p_prefill_tok_per_s=16_000.0,
            d_decode_tok_per_s=2_400.0,
            d_kv_token_capacity=393_216,
            itl_slo_ms=35.0,
            coloc_prefill_efficiency=0.70,
            coloc_decode_efficiency=0.65,
        )
        plan_rag_fp8 = plan_pd_pool(rag, budget_fp8)
        self.assertGreater(plan_rag_fp8.goodput_speedup, 1.25)
        self.assertGreater(plan_rag_fp8.n_p, plan_rag.n_p)

        mismatched = evaluate_fixed_pd_split(
            cot, self.budget, plan_rag.n_p, plan_rag.n_d
        )
        self.assertEqual(mismatched.bottleneck, "decode")
        self.assertLess(
            mismatched.disagg_goodput_qps, plan_cot.disagg_goodput_qps * 0.4
        )
        self.assertLess(mismatched.goodput_speedup, 0.5)

    def test_kv_capacity_constraint_and_balanced_bottleneck(self) -> None:
        """Tight KV memory caps decode QPS via Little's Law; exact match -> balanced."""
        tight_kv = ClusterNodeBudget(
            total_gpus=16,
            gpus_per_p=4,
            gpus_per_d=4,
            gpus_per_coloc=4,
            p_prefill_tok_per_s=16_000.0,
            d_decode_tok_per_s=10_000.0,
            d_kv_token_capacity=16_384,
            itl_slo_ms=50.0,
        )
        w = WorkloadSpec("LongCtx", 4096, 1024, 1.0)
        res = evaluate_fixed_pd_split(w, tight_kv, 1, 3)
        expected_d_cap = 3 * (16_384 / 4608.0) / 51.2
        self.assertAlmostEqual(res.d_qps_capacity, expected_d_cap, places=3)

        # Exact balanced split: mu_p == mu_d == 10.0 req/s on 2P:2D
        balanced_budget = ClusterNodeBudget(
            total_gpus=16,
            gpus_per_p=4,
            gpus_per_d=4,
            gpus_per_coloc=4,
            p_prefill_tok_per_s=10_000.0,
            d_decode_tok_per_s=10_000.0,
            d_kv_token_capacity=1_000_000,
            itl_slo_ms=20.0,
        )
        bal = evaluate_fixed_pd_split(
            WorkloadSpec("Bal", 1000, 1000, 10.0), balanced_budget, 2, 2
        )
        self.assertEqual(bal.bottleneck, "balanced")

    def test_small_auto_scaled_coloc_kv_cap_no_zero_division(self) -> None:
        """Auto-scaled coloc_kv_cap < 0.5 must stay positive float, not round to 0."""
        tiny_kv = ClusterNodeBudget(
            total_gpus=8,
            gpus_per_p=2,
            gpus_per_d=4,
            gpus_per_coloc=1,
            p_prefill_tok_per_s=1_000.0,
            d_decode_tok_per_s=1_000.0,
            d_kv_token_capacity=1,  # 1 * (1 / 4) = 0.25 -> must NOT round to 0
            itl_slo_ms=50.0,
        )
        plan = plan_pd_pool(WorkloadSpec("Tiny", 10, 10, 0.01), tiny_kv)
        self.assertGreater(plan.goodput_speedup, 0.0)

    def test_lease_policies_catch_stranding_corruption_and_guard(self) -> None:
        trace = (
            LeaseRequest("r1_crash", 0.0, 20, 0.2, 2.0, 0.5, True, 1.0),
            LeaseRequest("r2_crash", 1.0, 20, 0.2, 2.0, 0.5, True, 1.0),
            LeaseRequest("r3_wait", 2.0, 10, 0.2, 45.0, 0.5, False),
            LeaseRequest("r4_wait", 3.0, 10, 0.2, 45.0, 0.5, False),
            LeaseRequest("r5_router", 50.0, 15, 35.0, 2.0, 0.5, False),
            LeaseRequest("r6_ok", 52.0, 15, 0.2, 5.0, 0.5, False),
            LeaseRequest("r7_ok", 54.0, 15, 0.2, 5.0, 0.5, False),
            LeaseRequest("r8_ok", 56.0, 15, 0.2, 5.0, 0.5, False),
        )

        rep_long = simulate_kv_leases(
            trace,
            LeasePolicyConfig("fixed_long", 60, 480.0, enable_stale_read_guard=False),
        )
        self.assertGreater(rep_long.pool_exhausted, 0)
        self.assertGreater(rep_long.total_dead_block_seconds, 15_000.0)

        rep_short = simulate_kv_leases(
            trace,
            LeasePolicyConfig("fixed_short", 60, 15.0, enable_stale_read_guard=False),
        )
        self.assertEqual(rep_short.pool_exhausted, 0)
        self.assertGreaterEqual(rep_short.corrupted_stale_reads, 3)

        rep_hb_noguard = simulate_kv_leases(
            trace,
            LeasePolicyConfig(
                "heartbeat_lease",
                60,
                30.0,
                heartbeat_interval_s=5.0,
                lease_extension_s=20.0,
                enable_stale_read_guard=False,
            ),
        )
        self.assertEqual(rep_hb_noguard.pool_exhausted, 0)
        self.assertEqual(rep_hb_noguard.corrupted_stale_reads, 1)
        self.assertEqual(rep_hb_noguard.completed, 5)

        rep_hb_guard = simulate_kv_leases(
            trace,
            LeasePolicyConfig(
                "heartbeat_lease",
                60,
                30.0,
                heartbeat_interval_s=5.0,
                lease_extension_s=20.0,
                enable_stale_read_guard=True,
            ),
        )
        self.assertEqual(rep_hb_guard.pool_exhausted, 0)
        self.assertEqual(rep_hb_guard.corrupted_stale_reads, 0)
        self.assertEqual(rep_hb_guard.declined_expired_reads, 1)
        self.assertEqual(rep_hb_guard.completed, 5)
        # r5_router declined before read started -> read_end_s must be None.
        r5 = next(t for t in rep_hb_guard.traces if t.req_id == "r5_router")
        self.assertEqual(r5.outcome, "declined_expired_read")
        self.assertIsNone(r5.read_end_s)
        self.assertLess(
            rep_hb_guard.total_dead_block_seconds,
            rep_long.total_dead_block_seconds * 0.1,
        )

    def test_pre_read_decline_stops_zombie_heartbeats_and_clears_read_end(self) -> None:
        """D stops heartbeating past modelled_expiry and sets read_end_s=None."""
        # initial_lease=30s, safety_margin=5s, router_hold=26s, d_queue=10s:
        # At t=26s (<30s), D sends 1 HB (P renews to 46s; D sees 26+5>=30 so
        # modelled_expiry stays 30s). At t=31s (>=30s), D must NOT send a 2nd
        # zombie HB, and pre-read decline at t=36s must leave read_end_s=None.
        req = [LeaseRequest("near_edge", 0.0, 10, 26.0, 10.0, 5.0, False)]
        rep = simulate_kv_leases(
            req,
            LeasePolicyConfig(
                "heartbeat_lease",
                50,
                30.0,
                heartbeat_interval_s=5.0,
                lease_extension_s=20.0,
                enable_stale_read_guard=True,
            ),
        )
        self.assertEqual(rep.declined_expired_reads, 1)
        self.assertEqual(rep.corrupted_stale_reads, 0)
        trace = rep.traces[0]
        self.assertEqual(trace.heartbeats_sent, 1)
        self.assertIsNone(trace.read_end_s)

    def test_post_read_expired_guard_records_read_end(self) -> None:
        """Read starting safely then lapsing mid-read triggers post-read guard."""
        # fixed_short 15s (margin=2.5s): starts at t=10s (10+2.5 < 15 -> starts),
        # finishes at t=13s (13+2.5 >= 15 -> post-read decline, read_end_s=13.0).
        req = [LeaseRequest("mid_read_lapse", 0.0, 10, 0.0, 10.0, 3.0, False)]
        rep = simulate_kv_leases(
            req,
            LeasePolicyConfig("fixed_short", 50, 15.0, enable_stale_read_guard=True),
        )
        self.assertEqual(rep.declined_expired_reads, 1)
        self.assertEqual(rep.traces[0].read_end_s, 13.0)
        self.assertEqual(rep.traces[0].reclaim_time_s, 15.0)

    def test_heterogeneous_tp_budget(self) -> None:
        """Verify hetero TP_P != TP_D planning respects total GPU budget."""
        hetero = ClusterNodeBudget(
            total_gpus=64,
            gpus_per_p=2,
            gpus_per_d=8,
            gpus_per_coloc=8,
            p_prefill_tok_per_s=9_000.0,
            d_decode_tok_per_s=5_600.0,
            d_kv_token_capacity=458_752,
            itl_slo_ms=30.0,
            coloc_prefill_efficiency=0.65,
            coloc_decode_efficiency=0.65,
            coloc_prefill_tok_per_s=30_000.0,
            coloc_decode_tok_per_s=5_600.0,
        )
        rag = WorkloadSpec("RAG", 8192, 128, 12.0)
        plan = plan_pd_pool(rag, hetero)
        self.assertEqual(plan.used_gpus, plan.n_p * 2 + plan.n_d * 8)
        self.assertLessEqual(plan.used_gpus, 64)
        self.assertGreater(plan.goodput_speedup, 1.0)

    def test_validation_and_cli_safety(self) -> None:
        """Verify NaN crash times, bad policy, negative HB, and CLI x-mode guard."""
        with self.assertRaises(ValueError):
            plan_pd_pool(WorkloadSpec("bad", 0, 128, 1.0), self.budget)
        with self.assertRaises(ValueError):
            simulate_kv_leases(
                [],
                LeasePolicyConfig("heartbeat_lease", 10, 30.0, 0.0, 20.0),
            )
        with self.assertRaises(ValueError):
            simulate_kv_leases(
                [],
                LeasePolicyConfig(cast(LeasePolicy, "bogus"), 10, 30.0),
            )
        with self.assertRaises(ValueError):
            simulate_kv_leases(
                [],
                LeasePolicyConfig("fixed_short", 10, 30.0, heartbeat_interval_s=-1.0),
            )
        for bad_crash in (float("nan"), float("inf"), -0.1):
            with self.assertRaises(ValueError):
                simulate_kv_leases(
                    [LeaseRequest("bad", 0.0, 5, 0.0, 1.0, 0.5, True, bad_crash)],
                    LeasePolicyConfig("fixed_short", 10, 15.0),
                )

        # CLI run_answers: writes once, refuses overwrite, and refuses symlinks.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            with contextlib.redirect_stdout(io.StringIO()):
                run_answers_main(["--output-dir", str(out_dir)])
            data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)
            with self.assertRaises(FileExistsError):
                run_answers_main(["--output-dir", str(out_dir)])
            sym_dir = Path(tmp) / "sym_out"
            sym_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(sym_dir)])

        suite1 = run_exercise1_suite()
        suite2 = run_exercise2_suite()
        self.assertIn("gqa_70b_bf16_ledger", suite1)
        self.assertIn("lease_lifecycle_comparison", suite2)


if __name__ == "__main__":
    unittest.main()
