"""Unit tests for 04.12: Quantized KV Cache and Speculative Decoding Co-Scheduling."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import typing
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import answers
import exercises
import run_answers
from answers import (
    _quantize_e2m1_code,
    compute_kv_bytes_per_token,
    evaluate_dual_boundary_step,
    find_optimal_spec_config,
    optimize_vllm_adaptive_draft_budget,
    quantize_nvfp4_block16,
    simulate_adaptive_ema_controller,
    simulate_quantized_draft_acceptance,
)
from exercises import (
    AdaptiveSlotConfig,
    HardwareSpec,
    ModelServingSpec,
    SpecScheduleCandidate,
)
from run_answers import main as run_cli_main


class TestDualBoundaryRoofline(unittest.TestCase):
    """Verify KV byte accounting and short- vs long-context Roofline crossovers."""

    def setUp(self) -> None:
        self.hw = HardwareSpec(
            name="Synthetic_TP8_Rank",
            peak_bf16_tflops=512.0,
            hbm_bandwidth_gbps=2560.0,
            kv_hbm_budget_gib=60.0,
        )
        self.candidates = (
            SpecScheduleCandidate("ar_baseline", 0, 1, 1.0),
            SpecScheduleCandidate("chain_k4", 4, 5, 3.1),
            SpecScheduleCandidate("tree_16", 4, 16, 3.5),
            SpecScheduleCandidate("tree_48", 5, 48, 4.2),
        )

    def test_kv_bytes_per_token_matches_vllm_specs(self) -> None:
        self.assertEqual(compute_kv_bytes_per_token(80, 1, 128, "bf16"), 40960)
        self.assertEqual(compute_kv_bytes_per_token(80, 1, 128, "fp8"), 20480)
        self.assertEqual(
            compute_kv_bytes_per_token(80, 1, 128, "fp8_per_token_head"), 21120
        )
        self.assertEqual(compute_kv_bytes_per_token(80, 1, 128, "nvfp4"), 11520)

        with self.assertRaises(ValueError):
            compute_kv_bytes_per_token(80, 1, 120, "nvfp4")
        with self.assertRaises(ValueError):
            compute_kv_bytes_per_token(80, 1, 128, "int2_bogus")

    def test_short_context_weight_quant_hurts_fat_tree_earlier(self) -> None:
        bf16_m = ModelServingSpec("bf16", 8.75, 2.0, 1.0, 80, 1, 8, 128, "bf16")
        w4_m = ModelServingSpec("w4a16", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8")

        pt_bf16_b8 = evaluate_dual_boundary_step(
            self.hw, bf16_m, self.candidates[3], batch_size=8, seq_len=512
        )
        pt_w4_b8 = evaluate_dual_boundary_step(
            self.hw, w4_m, self.candidates[3], batch_size=8, seq_len=512
        )
        self.assertGreater(pt_bf16_b8.speedup_vs_ar, 1.5)
        self.assertLess(pt_w4_b8.speedup_vs_ar, 1.0)
        self.assertEqual(pt_w4_b8.bottleneck, "compute_bound")

        best_w4_b8 = find_optimal_spec_config(
            self.hw, w4_m, self.candidates, batch_size=8, seq_len=512
        )
        self.assertEqual(best_w4_b8.candidate_name, "chain_k4")

    def test_long_context_kv_quant_expands_capacity_and_sparse_draft_helps(self) -> None:
        bf16_kv = ModelServingSpec("bf16_kv", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "bf16")
        nvfp4_kv = ModelServingSpec(
            "nvfp4_kv", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "nvfp4"
        )

        pt_bf16_b64 = evaluate_dual_boundary_step(
            self.hw, bf16_kv, self.candidates[1], batch_size=64, seq_len=32768
        )
        pt_fp4_b64 = evaluate_dual_boundary_step(
            self.hw, nvfp4_kv, self.candidates[1], batch_size=64, seq_len=32768
        )
        self.assertFalse(pt_bf16_b64.feasible)
        self.assertTrue(pt_fp4_b64.feasible)
        self.assertGreater(pt_fp4_b64.max_feasible_batch, 150)

        with self.assertRaises(ValueError):
            find_optimal_spec_config(
                self.hw, bf16_kv, self.candidates, batch_size=64, seq_len=32768
            )
        with self.assertRaises(ValueError):
            find_optimal_spec_config(self.hw, bf16_kv, [], batch_size=1, seq_len=512)

        full_draft = ModelServingSpec(
            "full_draft", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8", 0.10, None
        )
        sparse_draft = ModelServingSpec(
            "sparse_draft", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8", 0.10, 512
        )
        pt_full = evaluate_dual_boundary_step(
            self.hw, full_draft, self.candidates[1], batch_size=64, seq_len=32768
        )
        pt_sparse = evaluate_dual_boundary_step(
            self.hw, sparse_draft, self.candidates[1], batch_size=64, seq_len=32768
        )
        self.assertLess(pt_sparse.draft_ms, pt_full.draft_ms)
        self.assertGreater(pt_sparse.speedup_vs_ar, pt_full.speedup_vs_ar)


class TestAdaptiveControllersAndQuantFidelity(unittest.TestCase):
    """Verify SGLang EMA, NVFP4 RTNE packing, vLLM budget optimizer, and safety."""

    def test_sglang_adaptive_ema_downshift_ceiling_and_probe(self) -> None:
        cfg = AdaptiveSlotConfig(
            candidate_steps=(0, 1, 3, 5, 7),
            ema_alpha=0.2,
            update_interval=3,
            warmup_batches=3,
            down_hysteresis=-0.25,
            up_hysteresis=0.0,
            ceiling_coeff=1.0,
        )
        accepts = [[5, 5, 5]] * 6 + [[0, 0, 0]] * 16 + [[1, 1, 1]] * 3
        trace_fallback = simulate_adaptive_ema_controller(4, cfg, accepts)
        steps_fallback = [t.selected_steps for t in trace_fallback]
        self.assertEqual(steps_fallback[0], 3)
        self.assertIn(5, steps_fallback)
        self.assertIn(0, steps_fallback)
        self.assertEqual(steps_fallback[-1], 1)

        cfg_no_ceil = AdaptiveSlotConfig(
            candidate_steps=(0, 1, 3, 5, 7),
            ema_alpha=0.2,
            update_interval=3,
            warmup_batches=3,
            down_hysteresis=-0.25,
            up_hysteresis=0.0,
            ceiling_coeff=0.0,
        )
        trace_peak = simulate_adaptive_ema_controller(5, cfg_no_ceil, accepts)
        self.assertIn(7, [t.selected_steps for t in trace_peak])

    def test_nvfp4_e2m1_rtne_midpoints_and_nibble_packing(self) -> None:
        midpoints = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
        expected = (
            (0, 0.0),
            (2, 1.0),
            (2, 1.0),
            (4, 2.0),
            (4, 2.0),
            (6, 4.0),
            (6, 4.0),
        )
        for val, exp in zip(midpoints, expected):
            self.assertEqual(_quantize_e2m1_code(val), exp)
            neg_code, neg_val = _quantize_e2m1_code(-val)
            self.assertEqual(neg_val, -exp[1])
            if exp[0] == 0:
                self.assertEqual(neg_code, 0)
            else:
                self.assertEqual(neg_code, 0b1000 | exp[0])

        # Verify negative nibble packing, zero matrix, and subnormal amax safety.
        neg_row = [[-1.0 if j % 2 else 1.0 for j in range(16)]]
        packed_neg, _, _ = quantize_nvfp4_block16(neg_row)
        self.assertGreater(packed_neg[0][0], 0x80)

        zero_packed, zero_scales, zero_res = quantize_nvfp4_block16([[0.0] * 16])
        self.assertEqual(zero_packed, [[0] * 8])
        self.assertEqual(zero_scales, [[0.0]])
        self.assertEqual(zero_res.rel_l2_error, 0.0)

        sub_packed, sub_scales, _ = quantize_nvfp4_block16([[1e-322] * 16])
        self.assertEqual(sub_packed, [[0] * 8])
        self.assertEqual(sub_scales, [[0.0]])

    def test_nvfp4_block16_quantize_and_packing(self) -> None:
        weight = [
            [((r * 7 + c * 13) % 31 - 15) / 5.0 for c in range(32)]
            for r in range(8)
        ]
        packed, scales, res = quantize_nvfp4_block16(weight)
        self.assertEqual(len(packed), 8)
        self.assertEqual(len(packed[0]), 16)
        self.assertEqual(len(scales[0]), 2)
        self.assertLess(res.compression_ratio, 0.30)
        self.assertLess(res.rel_l2_error, 0.20)

        with self.assertRaises(ValueError):
            quantize_nvfp4_block16([[1.0] * 12])

    def test_vllm_adaptive_budget_shifts_and_bounds(self) -> None:
        verify_table = [1.0 + 0.05 * m for m in range(64)]
        dec_low_kv = optimize_vllm_adaptive_draft_budget(
            num_non_draft_tokens=[1, 1],
            scheduled_drafts=[4, 4],
            confidences=[[0.9, 0.8, 0.7, 0.6], [0.5, 0.3, 0.1, 0.05]],
            kv_lens=[8192, 8192],
            draft_cost_ms=0.8,
            verify_cost_table=verify_table,
            kv_cost_ms_per_token=0.00005,
            max_total_logits=32,
        )
        dec_high_kv = optimize_vllm_adaptive_draft_budget(
            num_non_draft_tokens=[1, 1],
            scheduled_drafts=[4, 4],
            confidences=[[0.9, 0.8, 0.7, 0.6], [0.5, 0.3, 0.1, 0.05]],
            kv_lens=[8192, 8192],
            draft_cost_ms=0.8,
            verify_cost_table=verify_table,
            kv_cost_ms_per_token=0.00060,
            max_total_logits=32,
        )
        self.assertGreaterEqual(dec_high_kv.draft_budget, dec_low_kv.draft_budget)
        self.assertGreaterEqual(
            dec_high_kv.admitted_drafts_per_req[0],
            dec_high_kv.admitted_drafts_per_req[1],
        )

        # Zero scheduled drafts and tight max_total_logits saturation.
        dec_sat = optimize_vllm_adaptive_draft_budget(
            num_non_draft_tokens=[1, 1],
            scheduled_drafts=[0, 2],
            confidences=[[], [0.8, 0.7]],
            kv_lens=[100, 100],
            draft_cost_ms=0.5,
            verify_cost_table=[1.0, 1.2, 1.4, 1.6],
            kv_cost_ms_per_token=0.0,
            max_total_logits=1,
            num_bonus_tokens=1,
        )
        self.assertEqual(dec_sat.draft_budget, 0)
        self.assertEqual(dec_sat.admitted_drafts_per_req, (0, 0))

        with self.assertRaises(ValueError):
            optimize_vllm_adaptive_draft_budget(
                num_non_draft_tokens=[2, 2],
                scheduled_drafts=[1, 1],
                confidences=[[0.9], [0.9]],
                kv_lens=[10, 10],
                draft_cost_ms=0.5,
                verify_cost_table=[1.0, 1.1, 1.2, 1.3],
                kv_cost_ms_per_token=0.0,
                max_total_logits=16,
            )

    def test_draft_quant_lossless_vs_target_quant_lossy(self) -> None:
        p_true = [0.4, 0.35, 0.15, 0.1]
        q_draft = [0.34, 0.36, 0.18, 0.12]
        lossless = simulate_quantized_draft_acceptance(p_true, q_draft, 60_000, seed=7)
        lossy = simulate_quantized_draft_acceptance(
            p_true,
            q_draft,
            60_000,
            seed=7,
            quantized_target_probs=[0.55, 0.25, 0.12, 0.08],
        )
        self.assertLess(float(lossless["tv_distance_vs_true_target"]), 0.01)
        self.assertGreater(float(lossy["tv_distance_vs_true_target"]), 0.10)

    def test_validation_guards_and_python39_type_hints(self) -> None:
        hw = HardwareSpec("hw", 512.0, 2560.0, 60.0)
        model = ModelServingSpec("m", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8")
        cand = SpecScheduleCandidate("c", 1, 2, 1.5)

        with self.assertRaises(ValueError):
            compute_kv_bytes_per_token(True, 1, 128, "fp8")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_dual_boundary_step(
                HardwareSpec("bad", float("nan"), 2560.0, 60.0), model, cand, 1, 512
            )
        with self.assertRaises(ValueError):
            simulate_adaptive_ema_controller(
                1, AdaptiveSlotConfig((1,), ema_alpha=True), [[1]]  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            simulate_adaptive_ema_controller(1, AdaptiveSlotConfig((1,)), [[]])
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16([[float("inf")] * 16])
        with self.assertRaises(ValueError):
            optimize_vllm_adaptive_draft_budget(
                [1], [1], [[True]], [10], 0.5, [1.0, 1.1], 0.0, 8  # type: ignore[list-item]
            )
        with self.assertRaises(ValueError):
            simulate_quantized_draft_acceptance([0.5, 0.5], [0.5, 0.5], 10, seed=True)  # type: ignore[arg-type]

        for mod in (exercises, answers, run_answers):
            for obj in vars(mod).values():
                if callable(obj) and getattr(obj, "__module__", "") == mod.__name__:
                    typing.get_type_hints(obj)

    def test_cli_runner_writes_valid_json_and_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir).resolve()
            out_dir = tmp / "runs"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = run_cli_main(["--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("nvfp4_lm_head_compression", data)

            link_dir = tmp / "sym_dir"
            link_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_cli_main(["--output-dir", str(link_dir)])
            with self.assertRaises(ValueError):
                run_cli_main(["--output-dir", str(link_dir / "nested")])

            dangling_dir = tmp / "dangling_sym"
            dangling_dir.symlink_to(tmp / "nonexistent_target")
            with self.assertRaises(ValueError):
                run_cli_main(["--output-dir", str(dangling_dir)])

            file_sym_dir = tmp / "file_sym_dir"
            file_sym_dir.mkdir()
            (file_sym_dir / "results.json").symlink_to(out_dir / "results.json")
            with self.assertRaises(ValueError):
                run_cli_main(["--output-dir", str(file_sym_dir)])


if __name__ == "__main__":
    unittest.main()
