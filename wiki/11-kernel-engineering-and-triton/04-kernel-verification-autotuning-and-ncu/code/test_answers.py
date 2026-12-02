"""Unit tests verifying Section 11.04 exercises, math, validation, and parity."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import answers
import exercises
import run_answers


class TestExerciseParity(unittest.TestCase):
    """Ensure 100% signature, enum, constant, and dataclass parity with exercises.py."""

    def test_dataclass_field_parity(self) -> None:
        dc_names = (
            "ReductionErrorBound",
            "AdversarialCase",
            "VerificationOptions",
            "NumericMetrics",
            "TripletVerificationReport",
            "NCUProfileSnapshot",
            "NCUDiagnosis",
            "AutotuneConfig",
            "GemmShape",
            "HardwareSpec",
            "PrunedConfigEvaluation",
            "L2FlushTimingModel",
        )
        for name in dc_names:
            ans_cls = getattr(answers, name)
            ex_cls = getattr(exercises, name)
            ans_fields = [(f.name, f.default) for f in dataclasses.fields(ans_cls)]
            ex_fields = [(f.name, f.default) for f in dataclasses.fields(ex_cls)]
            self.assertEqual(ans_fields, ex_fields, f"Field mismatch on {name}")

    def test_enum_and_constant_parity(self) -> None:
        self.assertEqual(
            [m.value for m in answers.NumericDType],
            [m.value for m in exercises.NumericDType],
        )
        self.assertEqual(
            [m.value for m in answers.BottleneckRegime],
            [m.value for m in exercises.BottleneckRegime],
        )
        self.assertEqual(
            {k.value: v for k, v in answers.DTYPE_UNIT_ROUNDOFF.items()},
            {k.value: v for k, v in exercises.DTYPE_UNIT_ROUNDOFF.items()},
        )
        self.assertEqual(
            {k.value: v for k, v in answers.PYTORCH_DEFAULT_TOLERANCES.items()},
            {k.value: v for k, v in exercises.PYTORCH_DEFAULT_TOLERANCES.items()},
        )
        self.assertEqual(answers.MAX_WARPS_PER_BLOCK, exercises.MAX_WARPS_PER_BLOCK)

    def test_function_signature_parity(self) -> None:
        fn_names = (
            "quantize_to_dtype",
            "compute_reduction_error_bound",
            "verify_kernel_numerics",
            "build_adversarial_test_suite",
            "diagnose_ncu_profile",
            "prune_and_rank_autotune_configs",
            "model_l2_flush_timing_inflation",
            "default_h100_sxm_spec",
            "build_canonical_ncu_cases",
        )
        for name in fn_names:
            sig_ans = str(inspect.signature(getattr(answers, name)))
            sig_ex = str(inspect.signature(getattr(exercises, name)))
            self.assertEqual(sig_ans, sig_ex, f"Signature mismatch on {name}")


class TestExercise1NumericalVerification(unittest.TestCase):
    """Verify Higham bounds, quantization, assert_close semantics, and buggy kernels."""

    def test_higham_gamma_k_exact_and_divergence(self) -> None:
        fp32_bound = answers.compute_reduction_error_bound(
            answers.NumericDType.FP32, 4096, 100.0
        )
        self.assertFalse(fp32_bound.bound_diverged)
        self.assertIsNotNone(fp32_bound.gamma_k)
        self.assertAlmostEqual(
            fp32_bound.gamma_k if fp32_bound.gamma_k is not None else -1.0,
            1.0 / 4095.0,
            places=12,
        )
        self.assertAlmostEqual(
            fp32_bound.abs_error_upper_bound
            if fp32_bound.abs_error_upper_bound is not None
            else -1.0,
            100.0 / 4095.0,
            places=10,
        )

        bf16_128 = answers.compute_reduction_error_bound(
            answers.NumericDType.BF16, 128, 10.0
        )
        self.assertFalse(bf16_128.bound_diverged)
        self.assertAlmostEqual(
            bf16_128.gamma_k if bf16_128.gamma_k is not None else -1.0,
            1.0,
            places=12,
        )

        bf16_256 = answers.compute_reduction_error_bound(
            answers.NumericDType.BF16, 256, 10.0
        )
        self.assertTrue(bf16_256.bound_diverged)
        self.assertIsNone(bf16_256.gamma_k)
        self.assertIsNone(bf16_256.abs_error_upper_bound)
        self.assertAlmostEqual(
            bf16_256.probabilistic_rms_factor, 16.0 * (2.0**-8), places=12
        )

    def test_quantize_ties_to_even_subnormal_and_overflow(self) -> None:
        self.assertEqual(
            answers.quantize_to_dtype(1.001, answers.NumericDType.BF16), 1.0
        )
        self.assertEqual(
            answers.quantize_to_dtype(1.004, answers.NumericDType.BF16), 1.0078125
        )
        # Exact tie-to-even in BF16: 1.0 + 0.5*ULP -> 1.0 (even LSB),
        # 1.0078125 + 0.5*ULP -> 1.015625 (even LSB).
        self.assertEqual(
            answers.quantize_to_dtype(1.0 + 2.0**-8, answers.NumericDType.BF16), 1.0
        )
        self.assertEqual(
            answers.quantize_to_dtype(1.0078125 + 2.0**-8, answers.NumericDType.BF16),
            1.015625,
        )
        # FP8 E4M3FN subnormal step (2^-9) and saturation at 448.0.
        self.assertEqual(
            answers.quantize_to_dtype(2.0**-9, answers.NumericDType.FP8_E4M3),
            2.0**-9,
        )
        self.assertEqual(
            answers.quantize_to_dtype(1000.0, answers.NumericDType.FP8_E4M3), 448.0
        )
        # FP8 E5M2 overflows to +Inf beyond 57344.0.
        self.assertTrue(
            math.isinf(
                answers.quantize_to_dtype(100000.0, answers.NumericDType.FP8_E5M2)
            )
        )
        neg_zero = answers.quantize_to_dtype(-0.0, answers.NumericDType.BF16)
        self.assertEqual(neg_zero, 0.0)
        self.assertLess(math.copysign(1.0, neg_zero), 0.0)

        # Overflowing one finite value relative to target FP16 reports sentinel ULP > 0.
        rep_ovf = answers.verify_kernel_numerics(
            [1e5, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            answers.NumericDType.FP16,
        )
        self.assertGreater(rep_ovf.candidate_vs_ref.max_ulp_distance, 0)

    def test_scaled_norms_extreme_magnitudes_and_zero_cases(self) -> None:
        # 1e200 antiparallel vectors must NOT overflow to nan; cos_sim == -1.0.
        rep_huge = answers.verify_kernel_numerics(
            [-1e200, 1e200],
            [1e200, -1e200],
            [1e200, -1e200],
            answers.NumericDType.FP64,
        )
        self.assertAlmostEqual(
            rep_huge.candidate_vs_ref.cosine_similarity, -1.0, places=12
        )
        self.assertAlmostEqual(rep_huge.candidate_vs_ref.rel_l2_error, 2.0, places=12)
        self.assertFalse(rep_huge.triplet_gate_passed)

        # 1e-200 aligned vectors must NOT underflow to 0.0; cos_sim == 1.0.
        rep_tiny = answers.verify_kernel_numerics(
            [1e-200, -2e-200],
            [1e-200, -2e-200],
            [1e-200, -2e-200],
            answers.NumericDType.FP64,
        )
        self.assertAlmostEqual(
            rep_tiny.candidate_vs_ref.cosine_similarity, 1.0, places=12
        )
        self.assertAlmostEqual(rep_tiny.candidate_vs_ref.rel_l2_error, 0.0, places=12)
        self.assertTrue(rep_tiny.triplet_gate_passed)

        # Zero-expected vs non-zero actual gives cos_sim=0.0 and finite rel_l2 > 0.
        rep_zero_ref = answers.verify_kernel_numerics(
            [0.5, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            answers.NumericDType.FP32,
        )
        self.assertEqual(rep_zero_ref.candidate_vs_ref.cosine_similarity, 0.0)
        self.assertAlmostEqual(
            rep_zero_ref.candidate_vs_ref.rel_l2_error, 0.5, places=12
        )
        self.assertFalse(rep_zero_ref.triplet_gate_passed)

        # All-NaN mismatch (no finite pairs) must report cos_sim=0.0, NOT 1.0.
        rep_all_nan = answers.verify_kernel_numerics(
            [float("nan")],
            [float("nan")],
            [float("nan")],
            answers.NumericDType.FP32,
            answers.VerificationOptions(equal_nan=False),
        )
        self.assertEqual(rep_all_nan.candidate_vs_ref.cosine_similarity, 0.0)
        self.assertFalse(rep_all_nan.triplet_gate_passed)

    def test_pytorch_tolerance_nan_inf_and_signed_zero(self) -> None:
        with self.assertRaises(ValueError):
            answers.verify_kernel_numerics(
                [1.0],
                [1.0],
                [1.0],
                answers.NumericDType.BF16,
                answers.VerificationOptions(rtol=1e-2),
            )
        with self.assertRaises(ValueError):
            answers.verify_kernel_numerics(
                [1.0],
                [1.0],
                [1.0],
                answers.NumericDType.BF16,
                answers.VerificationOptions(atol=1e-2),
            )

        # Inf sign mismatch must fail.
        rep_inf = answers.verify_kernel_numerics(
            [float("-inf"), 1.0],
            [float("inf"), 1.0],
            [float("inf"), 1.0],
            answers.NumericDType.FP32,
        )
        self.assertFalse(rep_inf.triplet_gate_passed)
        self.assertEqual(rep_inf.candidate_vs_ref.inf_mismatch_count, 1)

        # equal_nan=True accepts matching NaN, yet rejects swallowed NaN (0.0 vs NaN).
        opts_eq_nan = answers.VerificationOptions(equal_nan=True)
        rep_match = answers.verify_kernel_numerics(
            [float("nan"), float("inf"), 1.0],
            [float("nan"), float("inf"), 1.0],
            [float("nan"), float("inf"), 1.0],
            answers.NumericDType.FP32,
            opts_eq_nan,
        )
        self.assertTrue(rep_match.triplet_gate_passed)

        rep_swallowed = answers.verify_kernel_numerics(
            [0.0, float("inf"), 1.0],
            [float("nan"), float("inf"), 1.0],
            [float("nan"), float("inf"), 1.0],
            answers.NumericDType.FP32,
            opts_eq_nan,
        )
        self.assertFalse(rep_swallowed.triplet_gate_passed)
        self.assertEqual(rep_swallowed.candidate_vs_ref.nan_mismatch_count, 1)

        # check_signed_zero=True catches +0.0 vs -0.0; False ignores it.
        rep_sz_strict = answers.verify_kernel_numerics(
            [0.0, 1.0],
            [-0.0, 1.0],
            [-0.0, 1.0],
            answers.NumericDType.FP32,
            answers.VerificationOptions(check_signed_zero=True),
        )
        self.assertFalse(rep_sz_strict.triplet_gate_passed)
        self.assertEqual(rep_sz_strict.candidate_vs_ref.signed_zero_mismatch_count, 1)

        rep_sz_lax = answers.verify_kernel_numerics(
            [0.0, 1.0],
            [-0.0, 1.0],
            [-0.0, 1.0],
            answers.NumericDType.FP32,
            answers.VerificationOptions(check_signed_zero=False),
        )
        self.assertTrue(rep_sz_lax.triplet_gate_passed)

    def test_clean_kernel_passes_all_and_four_bugs_are_caught(self) -> None:
        suite = answers.run_exercise1_suite()
        rows = suite["adversarial_kernel_matrix"]
        by_key = {(r["case_name"], r["kernel_name"]): r for r in rows}

        for case in answers.build_adversarial_test_suite():
            res = by_key[(case.name, "clean_splitk_fp32_acc")]
            self.assertTrue(
                res["triplet_gate_passed"],
                f"Clean kernel failed on {case.name}: {res['failure_reasons']}",
            )

        self.assertFalse(
            by_key[("non_power_of_2_tail", "buggy_missing_tail_mask")][
                "triplet_gate_passed"
            ]
        )
        self.assertFalse(
            by_key[("transposed_non_contiguous", "buggy_ignore_stride")][
                "triplet_gate_passed"
            ]
        )
        self.assertFalse(
            by_key[("dynamic_range_outliers_k512", "buggy_bf16_accum")][
                "triplet_gate_passed"
            ]
        )
        self.assertFalse(
            by_key[("nan_inf_propagation", "buggy_nan_swallowing")][
                "triplet_gate_passed"
            ]
        )

        demo = suite["naive_vs_triplet_demo"]
        self.assertFalse(demo["naive_baseline_check_passed"])
        self.assertTrue(demo["triplet_gate_passed"])

        sz_demo = suite["signed_zero_gate_demo"]
        self.assertFalse(sz_demo["triplet_gate_passed"])
        self.assertEqual(sz_demo["signed_zero_mismatches"], 1)

    def test_fp8_default_bitwise_tolerances_and_determinism(self) -> None:
        rep_fp8 = answers.verify_kernel_numerics(
            [1.0, 2.0], [1.0, 2.125], [1.0, 2.0], answers.NumericDType.FP8_E4M3
        )
        self.assertEqual(rep_fp8.candidate_vs_ref.rtol_used, 0.0)
        self.assertEqual(rep_fp8.candidate_vs_ref.atol_used, 0.0)
        self.assertFalse(rep_fp8.candidate_vs_ref.allclose_passed)

        suite_a = answers.run_exercise1_suite()
        suite_b = answers.run_exercise1_suite()
        self.assertEqual(suite_a, suite_b)

    def test_exercises_scaffolding_raises_not_implemented(self) -> None:
        self.assertEqual(
            dataclasses.asdict(exercises.default_h100_sxm_spec()),
            dataclasses.asdict(answers.default_h100_sxm_spec()),
        )
        with self.assertRaises(NotImplementedError):
            exercises.compute_reduction_error_bound(
                exercises.NumericDType.BF16, 256, 1.0
            )
        with self.assertRaises(NotImplementedError):
            exercises.build_canonical_ncu_cases()
        sample = dataclasses.asdict(answers.build_canonical_ncu_cases()[0])
        with self.assertRaises(NotImplementedError):
            exercises.diagnose_ncu_profile(exercises.NCUProfileSnapshot(**sample))


class TestExercise2NCUAndAutotune(unittest.TestCase):
    """Verify NCU six-regime classification, autotune pruning, and L2 flush model."""

    def test_six_canonical_ncu_regimes(self) -> None:
        reg = answers.BottleneckRegime
        expected = {
            "case1a_rmsnorm_healthy_mem_bound": reg.MEMORY_BANDWIDTH_BOUND,
            "case1b_transpose_uncoalesced_load": reg.UNCOALESCED_MEMORY_ACCESS,
            "case2_high_reg_low_occ_barrier": reg.LATENCY_OCCUPANCY_BOUND,
            "case3_smem_transpose_bank_conflict": reg.SMEM_BANK_CONFLICT_BOUND,
            "case4_gemm_tensorcore_compute_sol": reg.COMPUTE_SOL_BOUND,
            "case5_tiny_bias_add_launch_bound": reg.LAUNCH_OVERHEAD_BOUND,
        }
        for profile in answers.build_canonical_ncu_cases():
            diag = answers.diagnose_ncu_profile(profile)
            self.assertEqual(diag.regime, expected[profile.kernel_name])
            self.assertGreater(len(diag.evidence), 0)
            self.assertGreater(len(diag.ranked_optimizations), 0)

        uncoal = answers.diagnose_ncu_profile(answers.build_canonical_ncu_cases()[1])
        self.assertAlmostEqual(uncoal.coalescing_efficiency, 0.125, places=6)
        self.assertLess(uncoal.effective_bw_pct_of_peak, 15.0)

        case2 = answers.diagnose_ncu_profile(answers.build_canonical_ncu_cases()[2])
        self.assertAlmostEqual(
            case2.wave_quantization_efficiency, 150.0 / 264.0, places=6
        )

    def test_autotune_pruning_constraints_duplicate_names_and_continuity(self) -> None:
        suite = answers.run_exercise2_suite()
        rows = suite["autotune_pruning_m128_n8192_k4096"]
        by_name = {r["name"]: r for r in rows}

        self.assertFalse(by_name["cfg_smem_overflow"]["kept"])
        self.assertIn(
            "exceeds_smem_limit", str(by_name["cfg_smem_overflow"]["prune_reason"])
        )
        self.assertFalse(by_name["cfg_reg_spill"]["kept"])
        self.assertIn(
            "register_spill_risk", str(by_name["cfg_reg_spill"]["prune_reason"])
        )
        self.assertFalse(by_name["cfg_sm_reg_limit"]["kept"])
        self.assertIn(
            "exceeds_sm_resources", str(by_name["cfg_sm_reg_limit"]["prune_reason"])
        )
        self.assertFalse(by_name["cfg_oversized_m"]["kept"])
        self.assertIn(
            "oversized_tile_padding_waste",
            str(by_name["cfg_oversized_m"]["prune_reason"]),
        )
        self.assertFalse(by_name["cfg_balanced_64x128_dup"]["kept"])
        self.assertEqual(
            by_name["cfg_balanced_64x128_dup"]["prune_reason"], "duplicate_config"
        )

        kept_rows = [r for r in rows if r["kept"]]
        self.assertEqual(len(kept_rows), 3)
        latencies = [
            r["predicted_latency_us"]
            for r in kept_rows
            if r["predicted_latency_us"] is not None
        ]
        self.assertEqual(latencies, sorted(latencies))

        # Index-based top_k respects top_k=1 even when distinct configs share a name.
        hw = answers.default_h100_sxm_spec()
        same_name_cfgs = (
            answers.AutotuneConfig("dup_name", 64, 128, 64, 4, 4, 96, 2),
            answers.AutotuneConfig("dup_name", 64, 128, 32, 4, 2, 72, 2),
        )
        evals = answers.prune_and_rank_autotune_configs(
            same_name_cfgs, answers.GemmShape(128, 8192, 4096), hw, top_k=1
        )
        self.assertEqual(sum(1 for ev in evals if ev.kept), 1)

        # Smooth continuity across grid=132 -> grid=133 on 132-SM GPU (no cliff!).
        cfg_multi = (answers.AutotuneConfig("c", 64, 64, 32, 4, 2, 64, 2),)
        ev_132 = answers.prune_and_rank_autotune_configs(
            cfg_multi, answers.GemmShape(64, 132 * 64, 1024), hw, top_k=1
        )[0]
        ev_133 = answers.prune_and_rank_autotune_configs(
            cfg_multi, answers.GemmShape(64, 133 * 64, 1024), hw, top_k=1
        )[0]
        self.assertLess(abs(ev_133.wave_efficiency - ev_132.wave_efficiency), 0.01)
        self.assertIsNotNone(ev_132.predicted_latency_us)
        self.assertIsNotNone(ev_133.predicted_latency_us)
        lat_132 = ev_132.predicted_latency_us or 0.0
        lat_133 = ev_133.predicted_latency_us or 0.0
        self.assertLess(abs(lat_133 - lat_132) / lat_132, 0.05)

        # Never prune sole remaining feasible config even if oversized for tiny M.
        sole_cfgs = (
            answers.AutotuneConfig("bad_smem", 16, 16, 64, 4, 999, 64, 2),
            answers.AutotuneConfig("only_ok", 128, 128, 64, 4, 2, 64, 2),
        )
        sole_evals = answers.prune_and_rank_autotune_configs(
            sole_cfgs, answers.GemmShape(16, 16, 64), hw, top_k=1
        )
        self.assertEqual(sum(1 for ev in sole_evals if ev.kept), 1)

    def test_l2_flush_inflation_small_ramp_and_large_tensors(self) -> None:
        hw = answers.default_h100_sxm_spec()
        small = answers.model_l2_flush_timing_inflation(16 * 1024 * 1024, hw)
        ramp = answers.model_l2_flush_timing_inflation(56 * 1024 * 1024, hw)
        large = answers.model_l2_flush_timing_inflation(128 * 1024 * 1024, hw)

        self.assertEqual(small.l2_hit_fraction_warm, 1.0)
        self.assertGreater(small.bandwidth_inflation_factor, 1.8)
        self.assertAlmostEqual(ramp.l2_hit_fraction_warm, 0.52, places=6)
        self.assertGreater(ramp.bandwidth_inflation_factor, 1.0)
        self.assertLess(
            ramp.bandwidth_inflation_factor, small.bandwidth_inflation_factor
        )
        self.assertEqual(large.l2_hit_fraction_warm, 0.0)
        self.assertAlmostEqual(large.bandwidth_inflation_factor, 1.0, places=6)


class TestStrictRuntimeValidationAndAtomicWriter(unittest.TestCase):
    """Ensure bad inputs fail even under python -O, and verify dir_fd atomic export."""

    def test_input_validation_rejects_bad_inputs(self) -> None:
        hw = answers.default_h100_sxm_spec()
        with self.assertRaises(ValueError):
            answers.compute_reduction_error_bound(answers.NumericDType.FP32, 0, 1.0)
        with self.assertRaises(ValueError):
            answers.compute_reduction_error_bound(
                answers.NumericDType.FP32, 16, float("nan")
            )
        bad_bool: Any = True
        with self.assertRaises(TypeError):
            answers.compute_reduction_error_bound(
                answers.NumericDType.FP32, bad_bool, 1.0
            )
        bad_dtype: Any = "bf16"
        with self.assertRaises(TypeError):
            answers.compute_reduction_error_bound(bad_dtype, 16, 1.0)
        bad_dict: Any = {"a": 1.0}
        with self.assertRaises(TypeError):
            answers.verify_kernel_numerics(
                bad_dict, [1.0], [1.0], answers.NumericDType.BF16
            )
        with self.assertRaises(ValueError):
            answers.verify_kernel_numerics([], [], [], answers.NumericDType.BF16)
        with self.assertRaises(ValueError):
            answers.verify_kernel_numerics(
                [1.0], [1.0, 2.0], [1.0], answers.NumericDType.BF16
            )
        with self.assertRaises(ValueError):
            answers.model_l2_flush_timing_inflation(0, hw)
        with self.assertRaises(ValueError):
            answers.model_l2_flush_timing_inflation(
                1024, hw, kernel_fixed_overhead_us=float("inf")
            )

        # Reject CUDA-illegal num_warps=64 (>32 warps/CTA) and non-str config name.
        bad_warps = (
            answers.AutotuneConfig("too_many_warps", 64, 64, 32, 64, 2, 64, 2),
        )
        with self.assertRaises(ValueError):
            answers.prune_and_rank_autotune_configs(
                bad_warps, answers.GemmShape(64, 64, 64), hw
            )
        non_str: Any = 123
        bad_name_cfg = (answers.AutotuneConfig(non_str, 64, 64, 32, 4, 2, 64, 2),)
        with self.assertRaises(TypeError):
            answers.prune_and_rank_autotune_configs(
                bad_name_cfg, answers.GemmShape(64, 64, 64), hw
            )

        # Reject invalid NCU profiles (duration, pct bounds, stall sum, non-str).
        base_case = answers.build_canonical_ncu_cases()[0]
        with self.assertRaises(ValueError):
            answers.diagnose_ncu_profile(
                dataclasses.replace(base_case, duration_us=-1.0)
            )
        with self.assertRaises(ValueError):
            answers.diagnose_ncu_profile(
                dataclasses.replace(base_case, compute_sol_pct=120.0)
            )
        with self.assertRaises(ValueError):
            answers.diagnose_ncu_profile(
                dataclasses.replace(base_case, dram_sol_pct=-5.0)
            )
        with self.assertRaises(TypeError):
            answers.diagnose_ncu_profile(
                dataclasses.replace(base_case, kernel_name=non_str)
            )
        with self.assertRaises(ValueError):
            answers.diagnose_ncu_profile(
                dataclasses.replace(
                    base_case,
                    stall_long_scoreboard_pct=70.0,
                    stall_math_pipe_throttle_pct=50.0,
                )
            )

    def test_atomic_writer_security_and_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str).resolve()

            # Reject parent traversal even when calling _atomic_write_new_file directly.
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(tmp_dir / ".." / "escape")
            with self.assertRaises(SystemExit):
                run_answers._atomic_write_new_file(
                    tmp_dir / ".." / "escape" / "results.json", "{}\n"
                )

            # Reject symlinked directory, symlinked ancestor, dangling symlink, non-dir.
            real_dir = tmp_dir / "real"
            real_dir.mkdir()
            link_dir = tmp_dir / "sym"
            link_dir.symlink_to(real_dir)
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(link_dir)
            with self.assertRaises(SystemExit):
                run_answers._atomic_write_new_file(
                    link_dir / "nested" / "results.json", "{}\n"
                )

            dangling = tmp_dir / "dangling"
            dangling.symlink_to(tmp_dir / "nonexistent_target")
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(dangling)

            file_not_dir = tmp_dir / "regular_file"
            file_not_dir.write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(file_not_dir)

            # Direct atomic write succeeds once, refuses overwrite on second call.
            out_file = run_answers._validate_output_target(real_dir)
            run_answers._atomic_write_new_file(out_file, '{"ok": true}\n')
            self.assertTrue(out_file.is_file())
            with self.assertRaises(SystemExit):
                run_answers._validate_output_target(real_dir)
            with self.assertRaises(SystemExit):
                run_answers._atomic_write_new_file(out_file, '{"ok": false}\n')

            # End-to-end CLI execution via subprocess with PYTHONDONTWRITEBYTECODE=1.
            cli_out = tmp_dir / "cli_run"
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            script = Path(__file__).resolve().parent / "run_answers.py"
            proc = subprocess.run(  # noqa: S603
                [sys.executable, str(script), "--output-dir", str(cli_out)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads((cli_out / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1", payload)
            self.assertIn("exercise2", payload)


if __name__ == "__main__":
    unittest.main()
