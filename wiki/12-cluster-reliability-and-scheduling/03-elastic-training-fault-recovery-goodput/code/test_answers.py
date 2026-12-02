"""Unit tests for Section 12.03: Elastic Training, Fault Recovery & ETTR/Goodput."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import cast

import answers
import exercises
import run_answers
from answers import (
    DEFAULT_HORIZON_DAYS,
    HOURS_PER_DAY,
    MINUTES_PER_HOUR,
    ArchitectureCompareSpec,
    EttrSpec,
    HotSparePoolSpec,
    LifecycleSimSpec,
    RecoveryBreakdown,
    compare_recovery_architectures,
    compute_analytical_ettr,
    compute_young_daly_interval,
    optimize_hot_spare_pool,
    run_exercise1_suite,
    run_exercise2_suite,
    simulate_cluster_training_lifecycle,
)


class TestApiParityAndStubs(unittest.TestCase):
    """Verify exact signature, type, constant, and __all__ parity."""

    def test_all_exports_and_function_signature_parity(self) -> None:
        self.assertEqual(set(exercises.__all__), set(answers.__all__))
        public_funcs = (
            "compute_young_daly_interval",
            "compute_analytical_ettr",
            "simulate_cluster_training_lifecycle",
            "optimize_hot_spare_pool",
            "compare_recovery_architectures",
            "run_exercise1_suite",
            "run_exercise2_suite",
        )
        for name in public_funcs:
            ex_sig = inspect.signature(getattr(exercises, name))
            ans_sig = inspect.signature(getattr(answers, name))
            self.assertEqual(ex_sig, ans_sig, f"Signature mismatch for {name}")

    def test_types_typeddicts_and_constants_identity(self) -> None:
        shared_symbols = (
            "DEFAULT_HORIZON_DAYS",
            "HOURS_PER_DAY",
            "MINUTES_PER_HOUR",
            "ArchitectureName",
            "RecoveryBreakdown",
            "EttrSpec",
            "LifecycleSimSpec",
            "HotSparePoolSpec",
            "ArchitectureCompareSpec",
            "CheckpointIntervalRecommendation",
            "AnalyticalEttrResult",
            "LifecycleSimulationResult",
            "HotSparePoint",
            "HotSpareOptimizationResult",
            "ArchitectureComparisonRow",
            "ArchitectureComparisonResult",
            "Exercise1ScenarioDict",
            "RecoverySensitivityDict",
            "Exercise1SuiteDict",
            "HotSparePointDict",
            "ArchitectureRowDict",
            "Exercise2SuiteDict",
        )
        for sym in shared_symbols:
            self.assertIs(getattr(exercises, sym), getattr(answers, sym))

    def test_exercise_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            exercises.compute_young_daly_interval(180.0, 0.5)
        with self.assertRaises(NotImplementedError):
            exercises.compute_analytical_ettr(EttrSpec(180.0, 13.4, 0.5, 5.0))
        with self.assertRaises(NotImplementedError):
            exercises.simulate_cluster_training_lifecycle(
                LifecycleSimSpec(180.0, 13.4, 0.5, 5.0)
            )
        with self.assertRaises(NotImplementedError):
            exercises.optimize_hot_spare_pool(
                HotSparePoolSpec(2048, 6144.0, 24.0, 0.5, 5.0, 45.0)
            )
        with self.assertRaises(NotImplementedError):
            exercises.compare_recovery_architectures()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise1_suite()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise2_suite()


class TestYoungDalyAndAnalyticalEttr(unittest.TestCase):
    """Validate Exercise 1 analytical formulas, optimality, and edge cases."""

    def test_young_daly_and_exact_optimality(self) -> None:
        mtbf = 180.0
        for c_block in (8.0, 0.5, 0.1):
            rec = compute_young_daly_interval(mtbf, c_block)
            self.assertAlmostEqual(
                rec.young_first_order_minutes, math.sqrt(2.0 * c_block * mtbf), places=9
            )
            self.assertAlmostEqual(
                rec.daly_first_order_minutes,
                rec.young_first_order_minutes - c_block,
                places=9,
            )
            lam = 1.0 / mtbf
            lhs = (1.0 - lam * rec.exact_optimal_minutes) * math.exp(
                lam * (rec.exact_optimal_minutes + c_block)
            )
            self.assertAlmostEqual(lhs, 1.0, places=10)

            ettr_opt = compute_analytical_ettr(
                EttrSpec(mtbf, rec.exact_optimal_minutes, c_block, 5.0)
            ).ettr_exact
            ettr_low = compute_analytical_ettr(
                EttrSpec(mtbf, rec.exact_optimal_minutes * 0.9, c_block, 5.0)
            ).ettr_exact
            ettr_high = compute_analytical_ettr(
                EttrSpec(mtbf, rec.exact_optimal_minutes * 1.1, c_block, 5.0)
            ).ettr_exact
            ettr_young = compute_analytical_ettr(
                EttrSpec(mtbf, rec.young_first_order_minutes, c_block, 5.0)
            ).ettr_exact
            self.assertGreater(ettr_opt, ettr_low)
            self.assertGreater(ettr_opt, ettr_high)
            self.assertGreaterEqual(ettr_opt, ettr_young)

    def test_extreme_eps_and_scale_stability(self) -> None:
        # Ultra-small eps (1e-35 and 1e-200) must avoid catastrophic cancellation.
        for mtbf, c_block in ((1e35, 1.0), (1e200, 1.0), (1e300, 1e100)):
            rec = compute_young_daly_interval(mtbf, c_block)
            expected_young = math.sqrt(2.0) * math.sqrt(c_block) * math.sqrt(mtbf)
            self.assertTrue(math.isfinite(rec.exact_optimal_minutes))
            self.assertGreater(rec.exact_optimal_minutes, 0.0)
            self.assertAlmostEqual(
                rec.exact_optimal_minutes / expected_young, 1.0, places=5
            )

        # Large c_block / M >= 2 and huge M = 1e300 must stay finite without overflow.
        rec_large = compute_young_daly_interval(100.0, 250.0)
        self.assertEqual(rec_large.daly_first_order_minutes, 100.0)
        self.assertGreater(rec_large.exact_optimal_minutes, 0.0)
        self.assertLess(rec_large.exact_optimal_minutes, 100.0)

        rec_huge_m = compute_young_daly_interval(1e300, 1e300)
        self.assertTrue(math.isfinite(rec_huge_m.young_first_order_minutes))
        self.assertTrue(math.isfinite(rec_huge_m.exact_optimal_minutes))

        # Subnormal (1e-310) and near-max float (1.7e308) dimensionless ETTR.
        subnormal = compute_analytical_ettr(EttrSpec(1e-309, 1e-310, 1e-311, 1e-311))
        self.assertTrue(math.isfinite(subnormal.ettr_exact))
        self.assertGreater(subnormal.ettr_exact, 0.0)
        self.assertAlmostEqual(
            subnormal.useful_fraction
            + subnormal.checkpoint_fraction
            + subnormal.rollback_fraction
            + subnormal.recovery_fraction,
            1.0,
            places=12,
        )

        near_max = compute_analytical_ettr(EttrSpec(1.7e308, 1e307, 1e306, 1e306))
        self.assertTrue(math.isfinite(near_max.ettr_exact))
        self.assertAlmostEqual(
            near_max.useful_fraction
            + near_max.checkpoint_fraction
            + near_max.rollback_fraction
            + near_max.recovery_fraction,
            1.0,
            places=12,
        )

    def test_exact_ettr_closed_form_first_order_and_wall_partition(self) -> None:
        rec_bd = RecoveryBreakdown(0.5, 0.5, 1.0, 1.5, 1.5)
        self.assertAlmostEqual(rec_bd.total_minutes, 5.0, places=12)

        interval = math.sqrt(2.0 * 0.5 * 180.0)
        res = compute_analytical_ettr(
            EttrSpec(
                mtbf_minutes=180.0,
                checkpoint_interval_minutes=interval,
                checkpoint_block_minutes=0.5,
                recovery=rec_bd,
                active_nodes=2048,
                spare_nodes=16,
                base_mfu=0.45,
            )
        )
        lam = 1.0 / 180.0
        expected_exact = (lam * interval) / (
            math.exp(lam * 5.0) * math.expm1(lam * (interval + 0.5))
        )
        expected_no_rec = (lam * interval) / (
            (1.0 + lam * 5.0) * math.expm1(lam * (interval + 0.5))
        )
        expected_1st = (180.0 * (interval / (interval + 0.5)) - 0.5 * interval) / 185.0
        self.assertAlmostEqual(res.ettr_exact, expected_exact, places=12)
        self.assertAlmostEqual(res.ettr_no_recovery_failure, expected_no_rec, places=12)
        self.assertAlmostEqual(res.ettr_first_order_cycle, expected_1st, places=12)
        self.assertGreater(res.ettr_exact, 0.90)
        self.assertLessEqual(res.ettr_exact, res.ettr_no_recovery_failure)

        total_frac = (
            res.useful_fraction
            + res.checkpoint_fraction
            + res.rollback_fraction
            + res.recovery_fraction
        )
        self.assertAlmostEqual(total_frac, 1.0, places=12)
        self.assertAlmostEqual(
            res.cluster_goodput, res.ettr_exact * (2048.0 / 2064.0) * 0.45, places=12
        )

    def test_tiny_zero_and_overflow_ettr_regimes(self) -> None:
        tiny = compute_analytical_ettr(EttrSpec(1e10, 10.0, 0.5, 5.0))
        self.assertAlmostEqual(tiny.ettr_exact, 10.0 / 10.5, places=6)
        self.assertAlmostEqual(
            tiny.expected_rollback_on_failure_minutes, 5.25, places=4
        )

        # Underflow ratio x == 0.0 -> fallback_useful_share path.
        astro_m = compute_analytical_ettr(EttrSpec(1e300, 1e-100, 1e-100, 1.0))
        self.assertAlmostEqual(astro_m.ettr_exact, 0.5, places=12)

        zero_cost = compute_analytical_ettr(EttrSpec(180.0, 1.0, 0.0, 0.0))
        self.assertEqual(zero_cost.checkpoint_fraction, 0.0)
        self.assertEqual(zero_cost.recovery_fraction, 0.0)
        self.assertGreater(zero_cost.ettr_exact, 0.99)

        huge_seg = compute_analytical_ettr(EttrSpec(1.0, 1000.0, 10.0, 5.0))
        self.assertEqual(huge_seg.ettr_exact, 0.0)
        self.assertAlmostEqual(
            huge_seg.rollback_fraction + huge_seg.recovery_fraction, 1.0, places=12
        )
        huge_rec = compute_analytical_ettr(EttrSpec(1.0, 10.0, 0.5, 1000.0))
        self.assertEqual(huge_rec.ettr_exact, 0.0)
        self.assertEqual(huge_rec.recovery_fraction, 1.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_young_daly_interval(True, 0.5)
        with self.assertRaises(ValueError):
            compute_young_daly_interval(float("nan"), 0.5)
        with self.assertRaises(ValueError):
            compute_young_daly_interval(180.0, 0.0)
        with self.assertRaises(ValueError):
            compute_analytical_ettr(EttrSpec(180.0, 10.0, -0.1, 5.0))
        with self.assertRaises(ValueError):
            compute_analytical_ettr(EttrSpec(180.0, 10.0, 0.5, 5.0, base_mfu=1.2))
        with self.assertRaises(TypeError):
            compute_analytical_ettr(EttrSpec(180.0, 10.0, 0.5, 5.0, active_nodes=True))
        with self.assertRaises(ValueError):
            RecoveryBreakdown(-0.1, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(TypeError):
            RecoveryBreakdown(False, 0.0, 0.0, 0.0, 0.0)


class TestMonteCarloLifecycle(unittest.TestCase):
    """Validate discrete-event Monte Carlo convergence, RNG bounds, and edge cases."""

    def test_monte_carlo_matches_analytical_both_modes(self) -> None:
        horizon = DEFAULT_HORIZON_DAYS * HOURS_PER_DAY * MINUTES_PER_HOUR
        rec_bd = RecoveryBreakdown(3.0, 2.0, 10.0, 4.0, 6.0)
        for allow_rec in (True, False):
            sim = simulate_cluster_training_lifecycle(
                LifecycleSimSpec(
                    mtbf_minutes=180.0,
                    checkpoint_interval_minutes=53.6656,
                    checkpoint_block_minutes=8.0,
                    recovery=rec_bd,
                    horizon_minutes=horizon,
                    num_trials=48,
                    seed=12345,
                    allow_recovery_failure=allow_rec,
                )
            )
            self.assertLess(sim.abs_error_vs_analytical, 0.01)
            total = (
                sim.mean_useful_fraction
                + sim.mean_checkpoint_fraction
                + sim.mean_rollback_fraction
                + sim.mean_recovery_fraction
            )
            self.assertAlmostEqual(total, 1.0, places=11)
            if allow_rec:
                self.assertGreater(sim.mean_recovery_failures_per_trial, 10.0)
            else:
                self.assertEqual(sim.mean_recovery_failures_per_trial, 0.0)

    def test_single_trial_determinism_and_validation(self) -> None:
        single = simulate_cluster_training_lifecycle(
            LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, num_trials=1, seed=7)
        )
        self.assertEqual(single.std_ettr, 0.0)

        s1 = simulate_cluster_training_lifecycle(
            LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, num_trials=8, seed=99)
        )
        s2 = simulate_cluster_training_lifecycle(
            LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, num_trials=8, seed=99)
        )
        s3 = simulate_cluster_training_lifecycle(
            LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, num_trials=8, seed=100)
        )
        self.assertEqual(s1.mean_ettr, s2.mean_ettr)
        self.assertNotEqual(s1.mean_ettr, s3.mean_ettr)

        with self.assertRaises(TypeError):
            simulate_cluster_training_lifecycle(
                LifecycleSimSpec(
                    180.0, 13.4, 0.5, 5.0, allow_recovery_failure=cast(bool, 1)
                )
            )
        with self.assertRaises(ValueError):
            simulate_cluster_training_lifecycle(
                LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, num_trials=0)
            )
        with self.assertRaises(ValueError):
            simulate_cluster_training_lifecycle(
                LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, horizon_minutes=0.0)
            )
        with self.assertRaises(ValueError):
            simulate_cluster_training_lifecycle(
                LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, seed=-1)
            )
        with self.assertRaises(TypeError):
            simulate_cluster_training_lifecycle(
                LifecycleSimSpec(180.0, 13.4, 0.5, 5.0, seed=True)
            )


class TestHotSpareAndArchitectureComparison(unittest.TestCase):
    """Validate Exercise 2 Erlang-B optimizer and multi-scale comparisons."""

    def test_hot_spare_optimizer_inverted_u_curve(self) -> None:
        opt = optimize_hot_spare_pool(
            HotSparePoolSpec(
                active_nodes=2048,
                mtbf_per_node_hours=6144.0,
                repair_time_hours=24.0,
                checkpoint_block_minutes=0.5,
                hot_recovery_minutes=5.0,
                cold_recovery_minutes=45.0,
                max_spare_nodes=64,
                base_mfu=0.45,
            )
        )
        self.assertAlmostEqual(opt.offered_repair_load, 8.0, places=9)
        self.assertEqual(opt.zero_spare_point.exhaust_probability, 1.0)
        self.assertEqual(opt.optimal_spare_nodes, 17)
        self.assertGreater(opt.net_efficiency_gain_vs_zero, 0.15)
        self.assertGreater(
            opt.optimal_point.net_cluster_efficiency,
            opt.sweep[-1].net_cluster_efficiency,
        )
        for prev_pt, cur_pt in zip(opt.sweep, opt.sweep[1:], strict=False):
            self.assertLess(cur_pt.exhaust_probability, prev_pt.exhaust_probability)

    def test_hot_spare_edge_cases(self) -> None:
        # Small cluster prefers zero dedicated spares.
        opt_small = optimize_hot_spare_pool(
            HotSparePoolSpec(16, 6144.0, 24.0, 0.5, 5.0, 30.0)
        )
        self.assertEqual(opt_small.optimal_spare_nodes, 0)

        # Single active node, max_spare_nodes=0, c_block=0.0, custom interval.
        opt_single = optimize_hot_spare_pool(
            HotSparePoolSpec(
                active_nodes=1,
                mtbf_per_node_hours=1000.0,
                repair_time_hours=10.0,
                checkpoint_block_minutes=0.0,
                hot_recovery_minutes=2.0,
                cold_recovery_minutes=20.0,
                max_spare_nodes=0,
            )
        )
        self.assertEqual(len(opt_single.sweep), 1)
        self.assertEqual(opt_single.optimal_spare_nodes, 0)

        opt_custom = optimize_hot_spare_pool(
            HotSparePoolSpec(
                active_nodes=64,
                mtbf_per_node_hours=6144.0,
                repair_time_hours=24.0,
                checkpoint_block_minutes=0.5,
                hot_recovery_minutes=5.0,
                cold_recovery_minutes=45.0,
                checkpoint_interval_minutes=20.0,
            )
        )
        self.assertGreater(opt_custom.optimal_point.ettr, 0.9)

        with self.assertRaises(ValueError):
            optimize_hot_spare_pool(HotSparePoolSpec(1, 1e-305, 1e305, 0.5, 5.0, 45.0))

    def test_architecture_comparison_ordering_and_single_node(self) -> None:
        res_3d = compare_recovery_architectures(
            ArchitectureCompareSpec(
                cluster_gpu_counts=(128, 1024, 4096, 16384),
                nodes_per_dp_replica=16,
                include_scale_up_restart=False,
            )
        )
        self.assertEqual(len(res_3d.rows), 16)
        rows_16k = {r.architecture: r for r in res_3d.rows if r.cluster_gpus == 16384}
        self.assertGreater(
            rows_16k["In-Memory Peer Recovery"].net_cluster_efficiency,
            rows_16k["Hot Spare Swap (Async 0.5m)"].net_cluster_efficiency,
        )
        self.assertGreater(
            rows_16k["Hot Spare Swap (Async 0.5m)"].net_cluster_efficiency,
            rows_16k["Elastic DP-Shrink"].net_cluster_efficiency,
        )
        self.assertGreater(
            rows_16k["Elastic DP-Shrink"].net_cluster_efficiency,
            rows_16k["Cold Restart (Sync 8m)"].net_cluster_efficiency,
        )

        # Single-node cluster (8 GPUs) and min_dp_replica_fraction=1.0.
        res_1node = compare_recovery_architectures(
            ArchitectureCompareSpec(
                cluster_gpu_counts=(8,),
                nodes_per_dp_replica=16,
                min_dp_replica_fraction=1.0,
            )
        )
        self.assertEqual(len(res_1node.rows), 4)

    def test_architecture_blast_radius_and_scale_up_penalty(self) -> None:
        res_3d = compare_recovery_architectures(
            ArchitectureCompareSpec(
                cluster_gpu_counts=(16384,), nodes_per_dp_replica=16
            )
        )
        el_3d = next(r for r in res_3d.rows if r.architecture == "Elastic DP-Shrink")

        res_dp = compare_recovery_architectures(
            ArchitectureCompareSpec(cluster_gpu_counts=(16384,), nodes_per_dp_replica=1)
        )
        el_dp = next(r for r in res_dp.rows if r.architecture == "Elastic DP-Shrink")
        self.assertGreater(
            el_dp.active_capacity_fraction, el_3d.active_capacity_fraction + 0.04
        )

        res_double = compare_recovery_architectures(
            ArchitectureCompareSpec(
                cluster_gpu_counts=(16384,),
                nodes_per_dp_replica=16,
                include_scale_up_restart=True,
            )
        )
        el_double = next(
            r for r in res_double.rows if r.architecture == "Elastic DP-Shrink"
        )
        self.assertLess(el_double.ettr, el_3d.ettr)

    def test_exercise2_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            optimize_hot_spare_pool(
                HotSparePoolSpec(2048, 6144.0, 24.0, 0.5, 20.0, 10.0)
            )
        with self.assertRaises(ValueError):
            compare_recovery_architectures(
                ArchitectureCompareSpec(cluster_gpu_counts=())
            )
        with self.assertRaises(ValueError):
            compare_recovery_architectures(
                ArchitectureCompareSpec(cluster_gpu_counts=(100,), gpus_per_node=8)
            )
        with self.assertRaises(ValueError):
            # 200 GPUs = 25 nodes; 25 > 16 and 25 % 16 != 0 must fail explicitly.
            compare_recovery_architectures(
                ArchitectureCompareSpec(
                    cluster_gpu_counts=(200,), gpus_per_node=8, nodes_per_dp_replica=16
                )
            )
        with self.assertRaises(ValueError):
            compare_recovery_architectures(
                ArchitectureCompareSpec(min_dp_replica_fraction=1.5)
            )
        with self.assertRaises(ValueError):
            compare_recovery_architectures(
                ArchitectureCompareSpec(elastic_shrink_recovery_minutes=-1.0)
            )
        with self.assertRaises(TypeError):
            compare_recovery_architectures(
                ArchitectureCompareSpec(include_scale_up_restart=cast(bool, 1))
            )


class TestSuitesAndAtomicPublisher(unittest.TestCase):
    """Verify full exercise suites and TOCTOU-hardened atomic publishing."""

    def test_suites_are_json_serializable_without_nan(self) -> None:
        s1 = run_exercise1_suite()
        s2 = run_exercise2_suite()
        encoded = json.dumps({"ex1": s1, "ex2": s2}, allow_nan=False)
        self.assertIn("Sync Checkpoint + Cold Restart", encoded)
        self.assertEqual(s2["optimal_spare_nodes"], 17)

    def test_atomic_write_and_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "nested" / "run_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_answers.main(["--output-dir", str(out_dir)])
            out_file = out_dir / "results.json"
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(parsed["exercise2"]["optimal_spare_nodes"], 17)

            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(str(out_dir))
            with self.assertRaises(SystemExit):
                run_answers._atomic_write_new_file(str(out_dir), '{"clobber": true}\n')

    def test_atomic_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            real_dir = base / "real"
            real_dir.mkdir()
            for bad in ("", "   ", "bad\x00path", ".", "/", str(base / ".." / "esc")):
                with self.assertRaises(SystemExit):
                    run_answers._validate_output_target(bad)

            regular_file = base / "not_a_dir"
            regular_file.write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(str(regular_file))

            sym_dir = base / "sym_link"
            os.symlink(real_dir, sym_dir)
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(str(sym_dir))
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(str(sym_dir / "child"))

            orig_cwd = os.getcwd()
            try:
                os.chdir(base)
                with self.assertRaises(SystemExit):
                    run_answers._validate_output_target("sym_link/rel_child")
            finally:
                os.chdir(orig_cwd)

            dangling_dir = base / "dangling_dir"
            dangling_dir.mkdir()
            os.symlink(base / "nonexistent_target", dangling_dir / "results.json")
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(str(dangling_dir))
            with self.assertRaises(SystemExit):
                run_answers._atomic_write_new_file(str(dangling_dir), '{"ok": true}\n')


if __name__ == "__main__":
    unittest.main()
