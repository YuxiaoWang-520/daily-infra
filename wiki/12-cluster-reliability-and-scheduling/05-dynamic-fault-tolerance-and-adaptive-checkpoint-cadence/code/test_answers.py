"""Unit tests for Section 12.05 exercises and reference solutions."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import answers  # noqa: E402
import exercises  # noqa: E402
import run_answers  # noqa: E402


class TestSection1205Answers(unittest.TestCase):
    """Verify mathematical identities, constraints, simulations, and CLI safety."""

    def test_weibull_hazard_shapes_and_validation(self) -> None:
        h_dhr_early = answers.weibull_hazard_rate(0.5, 10.0, 0.7)
        h_dhr_late = answers.weibull_hazard_rate(5.0, 10.0, 0.7)
        self.assertGreater(h_dhr_early, h_dhr_late)

        h_const_1 = answers.weibull_hazard_rate(0.0, 10.0, 1.0)
        h_const_2 = answers.weibull_hazard_rate(20.0, 10.0, 1.0)
        self.assertAlmostEqual(h_const_1, 0.1, places=12)
        self.assertAlmostEqual(h_const_2, 0.1, places=12)

        self.assertEqual(answers.weibull_hazard_rate(0.0, 10.0, 1.8), 0.0)
        h_ihr_early = answers.weibull_hazard_rate(1.0, 10.0, 1.8)
        h_ihr_late = answers.weibull_hazard_rate(15.0, 10.0, 1.8)
        self.assertLess(h_ihr_early, h_ihr_late)

        with self.assertRaises(ValueError):
            answers.weibull_hazard_rate(0.0, 10.0, 0.7)
        with self.assertRaises(ValueError):
            answers.weibull_hazard_rate(-1.0, 10.0, 1.2)

    def test_gamma_poisson_right_censoring_and_telemetry(self) -> None:
        cfg = exercises.HazardEstimatorConfig(
            prior_alpha=2.0,
            prior_beta_hours=6.0,
            discount_gamma_per_hour=0.85,
            telemetry_gain=1.0,
        )
        s0 = answers.initial_hazard_state(cfg)
        self.assertAlmostEqual(s0.lambda_hat_per_hour, 1.0 / 3.0, places=12)

        s_storm = answers.update_hazard_posterior(s0, 2.0, 3, 0.5, cfg)
        self.assertGreater(s_storm.lambda_hat_per_hour, 1.0)

        s_calm1 = answers.update_hazard_posterior(s_storm, 2.0, 0, 0.0, cfg)
        s_calm2 = answers.update_hazard_posterior(s_calm1, 4.0, 0, 0.0, cfg)
        self.assertLess(s_calm1.lambda_hat_per_hour, s_storm.lambda_hat_per_hour)
        self.assertLess(s_calm2.lambda_hat_per_hour, s_calm1.lambda_hat_per_hour)

        with self.assertRaises(ValueError):
            answers.update_hazard_posterior(s0, -0.1, 0, 0.0, cfg)
        with self.assertRaises(ValueError):
            answers.update_hazard_posterior(s0, 1.0, 0, 1.5, cfg)

        # Extreme long zero-failure run stays finite via alpha floor
        s_long = answers.update_hazard_posterior(s0, 10000.0, 0, 0.0, cfg)
        self.assertTrue(math.isfinite(s_long.lambda_hat_per_hour))
        self.assertGreater(s_long.lambda_hat_per_hour, 0.0)

    def test_daly_exact_equation_and_controller_gates(self) -> None:
        lam = 1.0 / 3.0
        c_h = 0.5 / 60.0
        opt_h = answers.solve_daly_optimal_interval_hours(lam, c_h)
        lhs = (1.0 - lam * opt_h) * math.exp(lam * (opt_h + c_h))
        self.assertAlmostEqual(lhs, 1.0, places=10)

        cfg = exercises.CadenceControllerConfig(
            step_time_sec=3.0,
            staging_block_sec=30.0,
            max_overhead_frac=0.05,
            persist_headroom=1.05,
            min_steps=20,
            max_steps=2400,
            hysteresis_rel=0.15,
            min_dwell_steps=120,
        )
        # Asymmetric safety floor raises cadence immediately even if delta < 15%
        dec_bp = answers.step_adaptive_cadence(
            exercises.CadenceState(600, 600, 580, 290),
            1.0 / 0.85,
            900.0,
            cfg,
            enforce_bp_floor=True,
        )
        self.assertEqual(dec_bp.bp_floor_steps, 315)
        self.assertEqual(dec_bp.target_steps, 315)
        self.assertTrue(dec_bp.changed)
        self.assertEqual(dec_bp.reason, "safety_floor_raise")

        # Dwell gate blocks rapid downward relaxation
        dec_dwell = answers.step_adaptive_cadence(
            exercises.CadenceState(650, 600, 600, 315),
            1.0 / 0.5,
            45.0,
            cfg,
            enforce_bp_floor=True,
        )
        self.assertFalse(dec_dwell.changed)
        self.assertEqual(dec_dwell.reason, "held_by_dwell")
        self.assertEqual(dec_dwell.applied_steps, 315)

        # Hysteresis gate blocks tiny relative deltas (< 15%)
        dec_hyst = answers.step_adaptive_cadence(
            exercises.CadenceState(900, 900, 600, 250),
            1.0 / 3.0,
            45.0,
            cfg,
            enforce_bp_floor=True,
        )
        self.assertFalse(dec_hyst.changed)
        self.assertEqual(dec_hyst.reason, "held_by_hysteresis")
        self.assertEqual(dec_hyst.applied_steps, 250)

        # Zero persist latency and invalid headroom validation
        dec_zero_p = answers.step_adaptive_cadence(
            exercises.CadenceState(300, 300, 0, 262),
            1.0 / 3.0,
            0.0,
            cfg,
        )
        self.assertEqual(dec_zero_p.bp_floor_steps, 0)
        bad_cfg = exercises.CadenceControllerConfig(persist_headroom=math.inf)
        with self.assertRaises(ValueError):
            answers.step_adaptive_cadence(
                exercises.CadenceState(0, 0, 0, 100), 1.0 / 3.0, 10.0, bad_cfg
            )

    def test_modulo_phase_jump_vs_monotonic(self) -> None:
        steps = tuple(range(1, 301))
        intervals = {s: (100 if s < 115 else 60) for s in steps}
        res = answers.detect_modulo_phase_jump(steps, intervals)
        self.assertEqual(res["modulo_min_gap"], 20)
        self.assertEqual(res["monotonic_min_gap"], 60)
        self.assertEqual(res["monotonic_max_gap"], 100)

    def test_erlang_b_and_dynamic_spares(self) -> None:
        self.assertAlmostEqual(answers.erlang_b_exhaustion(0, 0.0), 0.0, places=12)
        self.assertEqual(answers.select_dynamic_spares(0.0, 64, 0.01), 0)
        self.assertEqual(answers.select_dynamic_spares(24.0, 0, 0.01), 0)
        self.assertAlmostEqual(answers.erlang_b_exhaustion(0, 8.0), 1.0, places=12)
        b_17_8 = answers.erlang_b_exhaustion(17, 8.0)
        b_17_28 = answers.erlang_b_exhaustion(17, 24.0 / 0.85)
        self.assertLess(b_17_8, 0.005)
        self.assertGreater(b_17_28, 0.35)

        s_storm = answers.select_dynamic_spares(24.0 / 0.85, 64, 0.01)
        self.assertGreater(s_storm, 30)
        self.assertLessEqual(answers.erlang_b_exhaustion(s_storm, 24.0 / 0.85), 0.01)
        self.assertGreater(answers.erlang_b_exhaustion(s_storm - 1, 24.0 / 0.85), 0.01)

    def test_nonstationary_simulation_conservation_and_ordering(self) -> None:
        regimes = (
            exercises.RegimeSegment("steady", 240.0, 3.0, 45.0, hw_risk_score=0.0),
            exercises.RegimeSegment("storm_io", 48.0, 0.85, 900.0, hw_risk_score=0.6),
            exercises.RegimeSegment("storm_clean", 48.0, 0.85, 45.0, hw_risk_score=0.5),
            exercises.RegimeSegment("recover", 384.0, 3.2, 45.0, hw_risk_score=0.05),
        )
        sim_cfg = exercises.ClusterTraceConfig(seed=20261230)
        est_cfg = exercises.HazardEstimatorConfig()
        cad_cfg = exercises.CadenceControllerConfig()
        res = answers.simulate_nonstationary_policies(
            regimes, sim_cfg, est_cfg, cad_cfg
        )

        baseline_failures = res["static_baseline"]["failures_total"]
        for pol, row in res.items():
            self.assertEqual(
                row["failures_total"],
                baseline_failures,
                msg=f"Failure count mismatch for {pol}",
            )
            wall_sum = (
                row["useful_hours"]
                + row["ckpt_block_hours"]
                + row["bp_stall_hours"]
                + row["rollback_hours"]
                + row["recovery_hours"]
            )
            self.assertAlmostEqual(
                wall_sum,
                row["total_hours"],
                places=7,
                msg=f"Wall-clock conservation broken for {pol}",
            )

        # Adaptive cadence with asymmetric floor cuts backpressure stall dramatically
        self.assertLess(
            res["adaptive_cadence_only"]["bp_stall_hours"],
            0.25 * res["static_baseline"]["bp_stall_hours"],
        )
        # Dynamic spare + adaptive cadence beats static baseline on net efficiency
        self.assertGreater(
            res["adaptive_cadence_dynamic_spare"]["net_cluster_efficiency"],
            res["static_baseline"]["net_cluster_efficiency"],
        )
        self.assertLess(
            res["adaptive_cadence_dynamic_spare"]["spare_exhaustions"],
            res["static_baseline"]["spare_exhaustions"],
        )
        # TorchFT quorum avoids global stop-the-world, boosting ETTR over global static
        self.assertGreater(
            res["torchft_quorum_adaptive"]["ettr"],
            res["static_baseline"]["ettr"],
        )

    def test_run_answers_atomic_non_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "out"
            rc1 = run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(rc1, 0)
            self.assertTrue((out_dir / "results.json").is_file())

            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(out_dir)])

            link_dir = Path(tmpdir) / "symlink_out"
            os.symlink(out_dir, link_dir)
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(link_dir)])

            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", "   "])
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(Path(tmpdir) / ".." / "escape")])
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", "bad\x00path"])
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", "/"])


if __name__ == "__main__":
    unittest.main()
