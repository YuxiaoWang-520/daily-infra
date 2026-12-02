"""Unit tests for Section 12.01 exercises, reference answers, and atomic CLI."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch

import answers
import exercises

CODE_DIR = Path(__file__).resolve().parent
RUN_ANSWERS_SCRIPT = CODE_DIR / "run_answers.py"

PUBLIC_FUNCTIONS = (
    "inject_gemm_sdc_fault",
    "run_gemm_abft_check",
    "locate_single_sdc_fault",
    "run_cross_gpu_majority_screen",
    "compute_fleet_contamination_probability",
    "evaluate_screening_funnel",
    "triage_node_health_report",
    "run_exercise1_suite",
    "run_exercise2_suite",
)
SHARED_SYMBOLS = (
    "FaultSpec",
    "ABFTCheckResult",
    "LocalizedFaultResult",
    "MajorityScreenResult",
    "ScreeningStageSpec",
    "FleetScreeningConfig",
    "NodeTelemetrySnapshot",
    "NodeTriageDecision",
    "BitFlipCaseReport",
    "ABFTCaseReport",
    "MajorityScreenReport",
    "Exercise1Report",
    "StageScreeningOutcome",
    "FleetFunnelReport",
    "FleetScenarioComparison",
    "NodeTriageReport",
    "Exercise2Report",
    "VALID_FAULT_KINDS",
    "NCCL_RESET_GPU_XIDS",
    "HARDWARE_QUARANTINE_XIDS",
    "CONTAINED_ECC_XIDS",
    "FATAL_OR_RESET_XIDS",
    "WARNING_XIDS",
)


def _run_cli(output_dir: str | Path) -> subprocess.CompletedProcess[str]:
    """Execute run_answers.py with PYTHONDONTWRITEBYTECODE=1."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(RUN_ANSWERS_SCRIPT), "--output-dir", str(output_dir)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _healthy_snapshot(node_id: str = "n0") -> answers.NodeTelemetrySnapshot:
    """Build a baseline healthy NodeTelemetrySnapshot for single-trigger tests."""
    return answers.NodeTelemetrySnapshot(
        node_id, 8, 8, 16, 16, 0, 0.0, False, False, (), 0, 450.0, 450.0, 1.0, 0, 0
    )


class TestSection1201ParityAndStubs(unittest.TestCase):
    """Verify exact class/constant identity and API parity across modules."""

    def test_public_signatures_and_shared_symbol_identity_match(self) -> None:
        for fn_name in PUBLIC_FUNCTIONS:
            sig_ex = inspect.signature(getattr(exercises, fn_name))
            sig_ans = inspect.signature(getattr(answers, fn_name))
            self.assertEqual(sig_ex, sig_ans, f"Signature mismatch for {fn_name}")
        for sym in SHARED_SYMBOLS:
            self.assertIs(
                getattr(answers, sym),
                getattr(exercises, sym),
                f"Symbol {sym} must be shared via re-export",
            )

    def test_starter_stubs_raise_not_implemented(self) -> None:
        a = torch.ones((2, 2), dtype=torch.bfloat16)
        fault = exercises.FaultSpec("none")
        check = exercises.ABFTCheckResult(False, 0.0, 0.0, 1.0, 1.0, (), (), 0.0, False)
        stage = exercises.ScreeningStageSpec("s", 0.5, 0.5, 0.0, 0.1)
        cfg = exercises.FleetScreeningConfig(
            1, 8, 0.001, 0.001, 10.0, 0.5, 1.0, 1.0, 1.0, 1.0, (stage,)
        )
        snap = _healthy_snapshot()
        calls = (
            lambda: exercises.inject_gemm_sdc_fault(a, fault),
            lambda: exercises.run_gemm_abft_check(a, a),
            lambda: exercises.locate_single_sdc_fault(a, a, a, check),
            lambda: exercises.run_cross_gpu_majority_screen(a, a, [fault] * 3),
            lambda: exercises.compute_fleet_contamination_probability(10, 1e-3),
            lambda: exercises.evaluate_screening_funnel(cfg),
            lambda: exercises.triage_node_health_report(snap),
            exercises.run_exercise1_suite,
            exercises.run_exercise2_suite,
        )
        for fn in calls:
            with self.assertRaises(NotImplementedError):
                fn()


class TestExercise1SdcAndAbft(unittest.TestCase):
    """Verify BF16/FP32 SDC bit-flips, ABFT checks, localization, and voting."""

    def test_bf16_bit_flip_physics_blast_radius(self) -> None:
        report = answers.run_exercise1_suite()["bf16_bit_flip_blast_radius"]
        by_label = {item["label"]: item for item in report}

        c_025 = by_label["0.25 exponent bit 14 (+128 exp, finite blast)"]
        self.assertTrue(c_025["is_finite"])
        self.assertAlmostEqual(
            float(c_025["corrupted_value"]), 0.25 * (2.0**128), delta=1e34
        )
        c_2 = by_label["2.0 exponent bit 13 (+64 exp, finite blast)"]
        self.assertAlmostEqual(
            float(c_2["corrupted_value"]), 2.0 * (2.0**64), delta=1e15
        )
        c_nan = by_label["1.5 exponent bit 14 (e=255 non-zero mantissa -> NaN)"]
        self.assertFalse(c_nan["is_finite"])
        self.assertEqual(c_nan["corrupted_value"], "NaN")
        c_ulp = by_label["2.0 mantissa bit 0 (+1 ULP subtle drift)"]
        self.assertAlmostEqual(float(c_ulp["corrupted_value"]), 2.015625, places=6)

    def test_hand_worked_4x4_abft_exact_localization_and_repair(self) -> None:
        hand = answers.run_exercise1_suite()["hand_worked_4x4_abft"]
        self.assertTrue(hand["detected_by_abft"])
        self.assertEqual(hand["localization_status"], "single_element_localized")
        self.assertEqual(hand["localized_coord"], [1, 2])
        est_delta = hand["estimated_delta"]
        corr_err = hand["corrected_max_error"]
        if est_delta is None or corr_err is None:
            self.fail("Expected non-None estimated_delta and corrected_max_error")
        self.assertAlmostEqual(est_delta, 6.0, places=5)
        self.assertAlmostEqual(corr_err, 0.0, places=5)

    def test_healthy_zero_false_alarms_including_cancelling_rectangular_fp32(
        self,
    ) -> None:
        for seed in (1, 7, 42, 1201):
            gen = torch.Generator().manual_seed(seed)
            a = torch.randn((32, 32), generator=gen).to(torch.bfloat16)
            b = torch.randn((32, 32), generator=gen).to(torch.bfloat16)
            self.assertFalse(answers.run_gemm_abft_check(a, b).detected)
        # Adversarial all-positive BF16 matrix.
        a_pos = torch.full((64, 64), 1.33, dtype=torch.bfloat16)
        b_pos = torch.full((64, 64), 1.77, dtype=torch.bfloat16)
        self.assertFalse(answers.run_gemm_abft_check(a_pos, b_pos).detected)
        # High-cancellation wide rectangular FP32 GEMM (4, 2) @ (2, 16384).
        signs = torch.where(
            torch.arange(16384) % 2 == 0,
            torch.tensor(1e6, dtype=torch.float32),
            torch.tensor(-1e6, dtype=torch.float32),
        )
        a_rect = torch.tensor(
            [[1.0, 0.5], [-0.5, 1.0], [0.25, -0.75], [1.5, -0.25]],
            dtype=torch.float32,
        )
        b_rect = torch.stack([signs, -signs + 1.0], dim=0)
        self.assertFalse(answers.run_gemm_abft_check(a_rect, b_rect).detected)

    def test_bf16_64x64_and_fp32_suite_fault_classifications(self) -> None:
        ex1 = answers.run_exercise1_suite()
        cases = {c["case_name"]: c for c in ex1["bf16_64x64_abft_cases"]}
        self.assertFalse(cases["healthy_bf16_64x64"]["detected_by_abft"])

        fin_exp = cases["finite_exponent_bit10_flip"]
        self.assertTrue(fin_exp["detected_by_abft"])
        self.assertEqual(fin_exp["localization_status"], "single_element_localized")
        self.assertEqual(fin_exp["localized_coord"], [0, 0])
        fin_err = fin_exp["corrected_max_error"]
        if fin_err is None:
            self.fail("Expected corrected_max_error for finite_exponent_bit10_flip")
        self.assertLess(fin_err, 0.1)

        nan_case = cases["nonfinite_exponent_bit14_overflow"]
        self.assertTrue(nan_case["has_nonfinite"])
        self.assertEqual(nan_case["max_row_residual"], "NaN")
        self.assertEqual(nan_case["max_abs_error_vs_ref"], "NaN")
        self.assertEqual(nan_case["localization_status"], "nonfinite_overflow")

        self.assertEqual(
            cases["stuck_at_zero_8elem_lane"]["localization_status"],
            "multi_element_or_lane_fault",
        )
        self.assertFalse(
            cases["subtle_1ulp_mantissa_bit0_below_abft_floor"]["detected_by_abft"]
        )
        fp32_case = ex1["fp32_64x64_abft_case"]
        fp32_err = fp32_case["corrected_max_error"]
        if fp32_err is None:
            self.fail("Expected corrected_max_error for fp32 case")
        self.assertLess(fp32_err, 1e-4)

    def test_autograd_no_grad_hygiene_saves_zero_tensors(self) -> None:
        a = torch.randn((8, 8), dtype=torch.float32, requires_grad=True)
        b = torch.randn((8, 8), dtype=torch.float32, requires_grad=True)
        saved: list[torch.Tensor] = []

        def pack(t: torch.Tensor) -> torch.Tensor:
            saved.append(t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            fault = answers.FaultSpec("exponent_bit_flip", 0, 0, 26)
            injected = answers.inject_gemm_sdc_fault(a, fault)
            self.assertFalse(injected.requires_grad)
            chk = answers.run_gemm_abft_check(a, b, fault=fault)
            obs = answers.inject_gemm_sdc_fault(a.detach() @ b.detach(), fault)
            answers.locate_single_sdc_fault(a, b, obs, chk)
            answers.run_cross_gpu_majority_screen(
                a,
                b,
                [answers.FaultSpec("none"), answers.FaultSpec("none"), fault],
                repeats=2,
            )
        self.assertEqual(len(saved), 0)

    def test_intermittent_cadence_and_localization_edge_cases(self) -> None:
        a = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
        b = torch.full((4, 4), 1.0, dtype=torch.bfloat16)
        fault = answers.FaultSpec("intermittent_exponent_flip", 0, 0, 8, 3)
        for step in range(6):
            res = answers.run_gemm_abft_check(a, b, fault=fault, step_index=step)
            self.assertEqual(res.detected, (step + 1) % 3 == 0)

        clean_chk = answers.run_gemm_abft_check(a, b)
        self.assertEqual(
            answers.locate_single_sdc_fault(a, b, a @ b, clean_chk).status, "clean"
        )
        # Residual mismatch -> multi-element fault using per-index tolerances.
        obs_c = (a @ b).clone()
        obs_c[0, 0] = torch.tensor(32.0, dtype=torch.bfloat16)
        obs_c[0, 1] = torch.tensor(11.0, dtype=torch.bfloat16)
        syn_chk = answers.ABFTCheckResult(
            True, 27.0, 24.0, 0.5, 0.5, (0,), (0,), 24.0, False, (0.5,), (0.5,)
        )
        self.assertEqual(
            answers.locate_single_sdc_fault(a, b, obs_c, syn_chk).status,
            "multi_element_or_lane_fault",
        )
        # Inf in observed_c (even with has_nonfinite=False) -> nonfinite_overflow.
        obs_inf = (a @ b).clone()
        obs_inf[0, 0] = torch.tensor(float("inf"), dtype=torch.bfloat16)
        self.assertEqual(
            answers.locate_single_sdc_fault(a, b, obs_inf, syn_chk).status,
            "nonfinite_overflow",
        )

    def test_majority_screen_success_and_consensus_failure_modes(self) -> None:
        maj = answers.run_exercise1_suite()["cross_gpu_majority_screen"]
        self.assertEqual(maj["flagged_gpu_ids"], [2, 5])
        self.assertEqual(maj["per_gpu_mismatch_steps"]["5"], [6, 13])
        self.assertTrue(maj["detected_intermittent"])

        a = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
        b = torch.full((4, 4), 1.0, dtype=torch.bfloat16)
        f_exp = answers.FaultSpec("exponent_bit_flip", 0, 0, 8)
        f_man = answers.FaultSpec("mantissa_bit_flip", 0, 0, 0)
        # 2 vs 2 even tie -> no strict majority.
        with self.assertRaises(ValueError):
            answers.run_cross_gpu_majority_screen(
                a,
                b,
                [answers.FaultSpec("none"), answers.FaultSpec("none"), f_exp, f_exp],
            )
        # 1 vs 1 vs 1 all disagree -> no strict majority.
        with self.assertRaises(ValueError):
            answers.run_cross_gpu_majority_screen(
                a, b, [answers.FaultSpec("none"), f_exp, f_man]
            )
        # Correlated intermittent majority flips on step 1 -> cross-step drift rejected.
        f_int = answers.FaultSpec("intermittent_exponent_flip", 0, 0, 8, 2)
        with self.assertRaises(ValueError):
            answers.run_cross_gpu_majority_screen(
                a, b, [answers.FaultSpec("none"), f_int, f_int], repeats=2
            )


class TestExercise2ScreeningFunnelAndTriage(unittest.TestCase):
    """Verify fleet contamination math, screening funnel economics, and node triage."""

    def test_fleet_contamination_probability_precision_and_boundaries(self) -> None:
        self.assertEqual(answers.compute_fleet_contamination_probability(0, 0.1), 0.0)
        self.assertEqual(
            answers.compute_fleet_contamination_probability(16384, 0.0), 0.0
        )
        self.assertEqual(answers.compute_fleet_contamination_probability(1, 1.0), 1.0)
        p_16k = answers.compute_fleet_contamination_probability(16384, 1e-3)
        self.assertAlmostEqual(p_16k, 1.0 - (1.0 - 1e-3) ** 16384, places=12)
        self.assertAlmostEqual(
            answers.compute_fleet_contamination_probability(1000, 1e-12),
            1e-9,
            places=15,
        )

    def test_screening_funnel_denominators_coverage_pitfall_and_edge_rates(
        self,
    ) -> None:
        by_name = {
            s["scenario_name"]: s["report"]
            for s in answers.run_exercise2_suite()["screening_scenarios"]
        }
        std_16k = by_name["16384_gpu_standard_95pct_stage1"]
        hi_16k = by_name["16384_gpu_high_recall_995pct_stage1"]
        part_16k = by_name["16384_gpu_partial_50pct_stage3_pitfall"]

        self.assertIsNone(std_16k["coverage_warning"])
        self.assertIsNotNone(part_16k["coverage_warning"])
        self.assertLess(
            hi_16k["final_expected_sdc_gpus"], std_16k["final_expected_sdc_gpus"]
        )
        self.assertGreater(
            part_16k["final_expected_hard_gpus"], std_16k["final_expected_hard_gpus"]
        )
        # Edge case: hard_defect_rate + sdc_defect_rate == 1.0 and duration == 0.0.
        stage_zero = answers.ScreeningStageSpec("instant", 0.0, 0.0, 0.0, 0.0, 1.0)
        cfg_full = answers.FleetScreeningConfig(
            2, 8, 0.2, 0.8, 24.0, 0.5, 1.0, 1.0, 1.0, 1.0, (stage_zero,)
        )
        rep = answers.evaluate_screening_funnel(cfg_full)
        self.assertEqual(rep["unscreened_any_bad_prob"], 1.0)
        self.assertEqual(rep["screened_any_bad_prob"], 1.0)
        self.assertEqual(rep["roi_ratio"], 0.0)

    def test_node_triage_suite_and_single_trigger_isolation(self) -> None:
        cases = {
            c["node_id"]: c for c in answers.run_exercise2_suite()["node_triage_cases"]
        }
        self.assertEqual(cases["node-0001-healthy"]["verdict"], "HEALTHY")
        self.assertEqual(
            cases["node-0042-xid95-uncontained"]["verdict"], "QUARANTINE_HARD_FAIL"
        )
        self.assertEqual(
            cases["node-0256-silent-sdc-mercurial"]["verdict"], "QUARANTINE_SDC_SUSPECT"
        )
        self.assertEqual(
            cases["node-0512-pcie-x8-and-remap-pending"]["verdict"],
            "DEGRADED_LINK_OR_CLOCK",
        )
        # Single-trigger isolation & exact 0.90 boundary checks.
        base = _healthy_snapshot()
        self.assertEqual(
            answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(**{**base.__dict__, "visible_gpus": 7})
            ).verdict,
            "QUARANTINE_HARD_FAIL",
        )
        self.assertEqual(
            answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(
                    **{**base.__dict__, "row_remap_failed": True}
                )
            ).verdict,
            "QUARANTINE_HARD_FAIL",
        )
        for xid in (48, 64, 79, 94):
            dec = answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(**{**base.__dict__, "xid_codes": (xid,)})
            )
            self.assertEqual(dec.verdict, "QUARANTINE_HARD_FAIL")
        self.assertEqual(
            answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(
                    **{**base.__dict__, "abft_violation_count": 1}
                )
            ).verdict,
            "QUARANTINE_SDC_SUSPECT",
        )
        # Exactly at 0.90 threshold is healthy; strictly below is degraded.
        at_bound = answers.NodeTelemetrySnapshot(
            **{**base.__dict__, "nvlink_bw_gbps": 405.0, "sustained_clock_ratio": 0.90}
        )
        self.assertEqual(answers.triage_node_health_report(at_bound).verdict, "HEALTHY")


class TestInputValidationAndCliSecurity(unittest.TestCase):
    """Verify strict runtime input guards and atomic/symlink-safe CLI execution."""

    def test_exercise1_validation_guards(self) -> None:
        a = torch.ones((4, 4), dtype=torch.bfloat16)
        a_fp32 = torch.ones((4, 4), dtype=torch.float32)
        chk = answers.ABFTCheckResult(True, 1.0, 1.0, 0.5, 0.5, (0,), (0,), 1.0, False)
        chk_nan = answers.ABFTCheckResult(
            True, 1.0, 1.0, float("nan"), 0.5, (0,), (0,), 1.0, False
        )
        chk_neg = answers.ABFTCheckResult(
            True, 1.0, 1.0, 0.5, 0.5, (-1,), (0,), 1.0, False
        )
        chk_oob = answers.ABFTCheckResult(
            True, 1.0, 1.0, 0.5, 0.5, (9,), (0,), 1.0, False
        )
        bad_calls = (
            lambda: answers.run_gemm_abft_check(
                a, torch.ones((3, 4), dtype=torch.bfloat16)
            ),
            lambda: answers.run_gemm_abft_check(a, a, safety_factor=float("nan")),
            lambda: answers.run_gemm_abft_check(a, a, safety_factor=0.0),
            lambda: answers.inject_gemm_sdc_fault(
                a, answers.FaultSpec(cast(answers.FaultKind, "bogus"))
            ),
            lambda: answers.inject_gemm_sdc_fault(
                a, answers.FaultSpec("exponent_bit_flip", 0, 0, 2)
            ),
            lambda: answers.run_cross_gpu_majority_screen(
                a, a, [answers.FaultSpec("none")] * 3, repeats=0
            ),
            lambda: answers.run_cross_gpu_majority_screen(
                a, a, [answers.FaultSpec("none")] * 3, repeats=True
            ),
            lambda: answers.locate_single_sdc_fault(a, a, a_fp32, chk),
            lambda: answers.locate_single_sdc_fault(a, a, a, chk_nan),
            lambda: answers.locate_single_sdc_fault(a, a, a, chk_neg),
            lambda: answers.locate_single_sdc_fault(a, a, a, chk_oob),
        )
        for fn in bad_calls:
            with self.assertRaises(ValueError):
                fn()

    def test_exercise2_validation_guards(self) -> None:
        base = _healthy_snapshot()
        stage = answers.ScreeningStageSpec("s", 0.5, 0.5, 0.0, 0.1)
        bad_calls = (
            lambda: answers.compute_fleet_contamination_probability(True, 0.1),
            lambda: answers.compute_fleet_contamination_probability(10, float("inf")),
            lambda: answers.evaluate_screening_funnel(
                answers.FleetScreeningConfig(
                    1, 8, 0.5, 0.6, 10.0, 0.5, 1.0, 1.0, 1.0, 1.0, (stage,)
                )
            ),
            lambda: answers.evaluate_screening_funnel(
                answers.FleetScreeningConfig(
                    1, 8, 0.01, 0.01, 10.0, 0.5, 1.0, 1.0, 1.0, 1.0, ()
                )
            ),
            lambda: answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(
                    **{**base.__dict__, "row_remap_pending": cast(bool, 1)}
                )
            ),
            lambda: answers.triage_node_health_report(
                answers.NodeTelemetrySnapshot(
                    **{**base.__dict__, "corrected_ecc_rate_per_hour": float("nan")}
                )
            ),
        )
        for fn in bad_calls:
            with self.assertRaises(ValueError):
                fn()

    def test_cli_atomic_write_empty_traversal_and_symlink_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_dir = root / "fresh_run"
            ok = _run_cli(valid_dir)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            parsed = json.loads(
                (valid_dir / "results.json").read_text(encoding="utf-8")
            )
            self.assertIn("exercise1", parsed)
            self.assertIn("exercise2", parsed)

            reg_file = root / "regular_file"
            reg_file.write_text("x", encoding="utf-8")
            real_target = root / "real_target"
            real_target.mkdir()
            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(real_target)
            dangling_dir = root / "dangling_holder"
            dangling_dir.mkdir()
            (dangling_dir / "results.json").symlink_to(root / "nonexistent.json")

            rejected: tuple[str | Path, ...] = (
                "",
                "   ",
                valid_dir,
                reg_file,
                root / "sub" / ".." / "escape",
                sym_dir,
                sym_dir / "nested",
                dangling_dir,
            )
            for bad_target in rejected:
                res = _run_cli(bad_target)
                self.assertNotEqual(res.returncode, 0, f"Should reject {bad_target!r}")


if __name__ == "__main__":
    unittest.main()
