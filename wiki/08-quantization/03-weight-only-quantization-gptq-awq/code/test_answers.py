"""Unit tests for Section 08.03 (W4A16 Roofline, GPTQ, and AWQ).

Avoids Python `assert` statements so all validations execute identically under `-O`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np

from answers import (
    AWQConfig,
    FloatArray,
    GPTQConfig,
    HardwareSpec,
    W4A16Layout,
    analyze_w4a16_roofline,
    awq_search_scales,
    build_toy_4x4_problem,
    fit_group_quant_params,
    gptq_quantize_layer,
    layer_output_mse,
    quantize_column_with_params,
    quantize_dequantize_groupwise,
)
from exercises import exercise_one_gptq, exercise_two_awq, exercise_two_roofline


def _explicit_schur_obq_reference(
    weight: FloatArray,
    calibration_x: FloatArray,
    *,
    bits: int = 4,
    group_size: int = 4,
    symmetric: bool = True,
    damping_ratio: float = 0.01,
    actorder: bool = False,
    static_groups: bool = False,
) -> FloatArray:
    """Naive step-by-step explicit Schur-complement inverse Hessian oracle.

    Used strictly to verify that Cholesky lazy-batch GPTQ (Algorithm 1) produces
    the exact same quantized matrix as explicit iterative `inv(H[j:, j:])` updates.
    """
    w_work = weight.astype(np.float64).copy()
    _, d_col = w_work.shape
    n_samples = calibration_x.shape[1]
    gs = d_col if group_size == -1 else group_size

    h = (2.0 / float(n_samples)) * (calibration_x @ calibration_x.T)
    h = 0.5 * (h + h.T)
    orig_diag = np.diag(h).copy()
    lam = damping_ratio * float(np.mean(orig_diag))

    static_params: list[tuple[FloatArray, FloatArray]] = []
    if static_groups:
        for g in range(d_col // gs):
            static_params.append(
                fit_group_quant_params(
                    w_work[:, g * gs : (g + 1) * gs], bits=bits, symmetric=symmetric
                )
            )

    perm = np.argsort(-orig_diag, kind="stable") if actorder else np.arange(d_col)
    w_work = w_work[:, perm]
    h_damped = h[np.ix_(perm, perm)] + lam * np.eye(d_col, dtype=np.float64)

    q_out: FloatArray = np.zeros_like(w_work)
    cur_scale: FloatArray | None = None
    cur_zero: FloatArray | None = None

    for j in range(d_col):
        if static_groups:
            cur_scale, cur_zero = static_params[int(perm[j]) // gs]
        elif j % gs == 0:
            cur_scale, cur_zero = fit_group_quant_params(
                w_work[:, j : j + gs], bits=bits, symmetric=symmetric
            )
        if cur_scale is None or cur_zero is None:
            raise RuntimeError("Unreachable: group parameters not initialized")

        q_col = quantize_column_with_params(
            w_work[:, j], cur_scale, cur_zero, bits=bits, symmetric=symmetric
        )
        q_out[:, j] = q_col

        if j + 1 < d_col:
            p_sub = np.linalg.inv(h_damped[j:, j:])
            delta_w = -np.outer((w_work[:, j] - q_col) / p_sub[0, 0], p_sub[0, 1:])
            w_work[:, j + 1 :] += delta_w

    return q_out[:, np.argsort(perm)] if actorder else q_out


class StarterStubTests(unittest.TestCase):
    def test_starter_stubs_raise_not_implemented(self) -> None:
        w = np.ones((2, 4), dtype=np.float64)
        x = np.ones((4, 3), dtype=np.float64)
        with self.assertRaises(NotImplementedError):
            exercise_one_gptq(w, x, GPTQConfig(group_size=4))
        with self.assertRaises(NotImplementedError):
            exercise_two_awq(w, x, AWQConfig(group_size=4))
        with self.assertRaises(NotImplementedError):
            exercise_two_roofline(
                HardwareSpec("Ref", 300.0, 2000.0), 4096, 4096, [1, 16]
            )


class QuantizerTests(unittest.TestCase):
    def test_constant_and_zero_groups_handle_safely(self) -> None:
        w = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.5],
                [-0.75, -0.75, -0.75, -0.75],
            ],
            dtype=np.float64,
        )
        for sym in (True, False):
            q, scales, _ = quantize_dequantize_groupwise(
                w, bits=4, group_size=4, symmetric=sym
            )
            self.assertTrue(np.all(np.isfinite(q)))
            self.assertTrue(np.all(scales > 0.0))
            self.assertTrue(np.allclose(q, w, atol=1e-12))

    def test_same_sign_asymmetric_groups_have_half_step_error_bound(self) -> None:
        w = np.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [-4.0, -3.0, -2.0, -1.0],
                [-0.25, 0.15, 0.80, 1.35],
            ],
            dtype=np.float64,
        )
        for bits in (2, 4, 8):
            q, scales, zeros = quantize_dequantize_groupwise(
                w, bits=bits, group_size=4, symmetric=False
            )
            q_max = float((1 << bits) - 1)
            self.assertTrue(np.all((zeros >= 0.0) & (zeros <= q_max)))
            row_max_err = np.max(np.abs(w - q), axis=1)
            for row in range(w.shape[0]):
                self.assertLessEqual(row_max_err[row], 0.5 * scales[row, 0] + 1e-12)

    def test_per_channel_group_size_minus_one(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.standard_normal((4, 16))
        q_neg, s_neg, z_neg = quantize_dequantize_groupwise(w, bits=4, group_size=-1)
        q_full, s_full, z_full = quantize_dequantize_groupwise(w, bits=4, group_size=16)
        self.assertTrue(np.allclose(q_neg, q_full))
        self.assertTrue(np.allclose(s_neg, s_full))
        self.assertTrue(np.allclose(z_neg, z_full))

    def test_reject_invalid_quantizer_and_helper_inputs(self) -> None:
        w = np.ones((2, 6), dtype=np.float64)
        with self.assertRaises(ValueError):
            quantize_dequantize_groupwise(w, bits=4, group_size=4)
        with self.assertRaises(ValueError):
            quantize_dequantize_groupwise(w, bits=1, group_size=6)
        with self.assertRaises(TypeError):
            quantize_dequantize_groupwise(w, bits=cast(Any, True), group_size=6)
        bad_w = np.array([[1.0, math.nan], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            quantize_dequantize_groupwise(bad_w, bits=4, group_size=2)

        # Validation on quantize_column_with_params
        v = np.array([0.2, -0.3], dtype=np.float64)
        s = np.array([0.1, 0.1], dtype=np.float64)
        z = np.array([0.0, 0.0], dtype=np.float64)
        with self.assertRaises(TypeError):
            quantize_column_with_params(v, s, z, symmetric=cast(Any, 1))
        with self.assertRaises(ValueError):
            quantize_column_with_params(v, np.array([0.0, 0.1]), z)
        with self.assertRaises(ValueError):
            quantize_column_with_params(v, np.array([0.1]), z)
        with self.assertRaises(ValueError):
            quantize_column_with_params(np.ones((2, 2)), s, z)

        # Validation on layer_output_mse
        with self.assertRaises(ValueError):
            layer_output_mse(w, np.ones((2, 5)), np.ones((6, 4)))
        with self.assertRaises(ValueError):
            layer_output_mse(w, w, np.ones((5, 4)))
        with self.assertRaises(ValueError):
            layer_output_mse(w, w, np.full((6, 4), math.inf))


class GPTQTests(unittest.TestCase):
    def test_cholesky_lazy_block_matches_explicit_schur_oracle(self) -> None:
        rng = np.random.default_rng(42)
        w = rng.standard_normal((6, 12)) * 0.4
        factors = rng.standard_normal((12, 12)) * 0.5 + np.eye(12)
        x = factors @ rng.standard_normal((12, 48))

        for sym in (True, False):
            for actorder, static_groups in ((False, False), (True, True)):
                oracle = _explicit_schur_obq_reference(
                    w,
                    x,
                    bits=4,
                    group_size=4,
                    symmetric=sym,
                    damping_ratio=0.01,
                    actorder=actorder,
                    static_groups=static_groups,
                )
                for blk in (1, 3, 4, 12):
                    res = gptq_quantize_layer(
                        w,
                        x,
                        GPTQConfig(
                            bits=4,
                            group_size=4,
                            symmetric=sym,
                            damping_ratio=0.01,
                            block_size=blk,
                            actorder=actorder,
                            static_groups=static_groups,
                        ),
                    )
                    self.assertTrue(
                        np.allclose(res.q_weight, oracle, atol=1e-10),
                        f"Mismatch for sym={sym}, act={actorder}, blk={blk}",
                    )

    def test_gptq_beats_rtn_on_correlated_activations_across_bitwidths(self) -> None:
        rng = np.random.default_rng(123)
        d_row, d_col, n_samples = 32, 64, 256
        w = rng.standard_normal((d_row, d_col)) * 0.25
        # Build correlated block activations so Hessian off-diagonals matter.
        z = rng.standard_normal((d_col, n_samples))
        corr = np.eye(d_col)
        for i in range(0, d_col, 4):
            corr[i : i + 4, i : i + 4] = 0.85
            np.fill_diagonal(corr[i : i + 4, i : i + 4], 1.0)
        x = np.linalg.cholesky(corr) @ z

        for bits in (2, 4, 8):
            res = gptq_quantize_layer(
                w,
                x,
                GPTQConfig(bits=bits, group_size=16, symmetric=True, block_size=8),
            )
            self.assertLess(res.output_mse, 0.5 * res.rtn_output_mse)
            self.assertGreater(res.relative_mse_reduction, 0.5)
            self.assertEqual(res.g_idx.tolist(), [c // 16 for c in range(d_col)])

    def test_actorder_and_static_groups_g_idx_behavior(self) -> None:
        w, x_cal, _ = build_toy_4x4_problem()

        res_no_act = gptq_quantize_layer(
            w, x_cal, GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=False)
        )
        res_act = gptq_quantize_layer(
            w, x_cal, GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=True)
        )
        self.assertLess(res_act.output_mse, res_no_act.output_mse)

        # With group_size=2, dynamic actorder breaks g_idx while static_groups keeps it.
        res_dyn_g2 = gptq_quantize_layer(
            w,
            x_cal,
            GPTQConfig(
                bits=4,
                group_size=2,
                symmetric=True,
                actorder=True,
                static_groups=False,
            ),
        )
        res_static_g2 = gptq_quantize_layer(
            w,
            x_cal,
            GPTQConfig(
                bits=4,
                group_size=2,
                symmetric=True,
                actorder=True,
                static_groups=True,
            ),
        )
        self.assertNotEqual(res_dyn_g2.g_idx.tolist(), [0, 0, 1, 1])
        self.assertEqual(res_static_g2.g_idx.tolist(), [0, 0, 1, 1])
        self.assertLess(res_static_g2.output_mse, res_static_g2.rtn_output_mse)

    def test_dead_channel_sorts_last_and_all_zero_x_is_safe(self) -> None:
        rng = np.random.default_rng(99)
        w = rng.standard_normal((4, 8)) * 0.3
        x = rng.standard_normal((8, 32)) * 0.2
        x[3, :] = 0.0

        # Active diagonal mean is ~0.08; dead channel must NOT inflate damping or
        # sort ahead of active channels (which have diag < 1.0).
        res = gptq_quantize_layer(
            w, x, GPTQConfig(bits=4, group_size=4, actorder=True, static_groups=False)
        )
        self.assertTrue(np.all(np.isfinite(res.q_weight)))
        self.assertTrue(np.allclose(res.q_weight[:, 3], 0.0))
        self.assertEqual(int(res.g_idx[3]), 1)
        expected_lam = 0.01 * float(
            np.mean(np.delete(np.diag((2.0 / 32.0) * (x @ x.T)), 3))
        )
        self.assertAlmostEqual(res.damping_lambda, expected_lam, places=12)

        # All-zero calibration input: every channel dead, no crash, zero weights.
        x_zero = np.zeros((8, 16), dtype=np.float64)
        res_zero = gptq_quantize_layer(
            w, x_zero, GPTQConfig(bits=4, group_size=4, actorder=True)
        )
        self.assertTrue(np.allclose(res_zero.q_weight, 0.0))
        self.assertAlmostEqual(res_zero.damping_lambda, 0.01, places=12)
        self.assertEqual(res_zero.output_mse, 0.0)

    def test_gptq_rejects_invalid_arguments(self) -> None:
        w = np.ones((2, 4), dtype=np.float64)
        x = np.ones((4, 8), dtype=np.float64)
        with self.assertRaises(ValueError):
            gptq_quantize_layer(w, np.ones((5, 8)), GPTQConfig(group_size=4))
        with self.assertRaises(ValueError):
            gptq_quantize_layer(w, x, GPTQConfig(group_size=4, damping_ratio=0.0))
        with self.assertRaises(ValueError):
            gptq_quantize_layer(w, x, GPTQConfig(group_size=4, block_size=0))
        with self.assertRaises(TypeError):
            gptq_quantize_layer(w, x, GPTQConfig(group_size=4, actorder=cast(Any, 1)))
        with self.assertRaises(TypeError):
            gptq_quantize_layer(w, x, cast(Any, {"group_size": 4}))


class AWQTests(unittest.TestCase):
    def test_zero_alpha_matches_rtn_baseline(self) -> None:
        w, x_cal, _ = build_toy_4x4_problem()
        res = awq_search_scales(
            w, x_cal, AWQConfig(bits=4, group_size=4, symmetric=True, grid_size=20)
        )
        alpha0, mse0 = res.grid_history[0]
        self.assertEqual(alpha0, 0.0)
        self.assertAlmostEqual(mse0, res.rtn_output_mse, places=12)
        self.assertEqual(len(res.grid_history), 21)

    def test_awq_reduces_mse_on_salient_outlier_channels(self) -> None:
        rng = np.random.default_rng(2026)
        d_row, d_col, n_samples = 32, 128, 128
        w = rng.standard_normal((d_row, d_col)) * 0.2
        x = rng.standard_normal((d_col, n_samples))
        x[17, :] *= 15.0
        x[93, :] *= 15.0

        res = awq_search_scales(
            w, x, AWQConfig(bits=4, group_size=32, symmetric=False, grid_size=20)
        )
        self.assertGreater(res.best_alpha, 0.0)
        self.assertLess(res.output_mse, 0.5 * res.rtn_output_mse)
        self.assertIn(res.salient_channel_index, (17, 93))
        self.assertGreater(res.salient_channel_scale, 1.0)
        self.assertLess(res.salient_predicted_error_factor, 1.0)

        # Verify MSE specifically on the two salient channels drops by > 60%.
        rtn_q, _, _ = quantize_dequantize_groupwise(
            w, bits=4, group_size=32, symmetric=False
        )
        sal = [17, 93]
        sal_rtn_mse = layer_output_mse(w[:, sal], rtn_q[:, sal], x[sal, :])
        sal_awq_mse = layer_output_mse(
            w[:, sal], res.q_weight_effective[:, sal], x[sal, :]
        )
        self.assertLess(sal_awq_mse, 0.4 * sal_rtn_mse)

    def test_awq_is_invariant_to_channel_order_within_group(self) -> None:
        w, x_cal, _ = build_toy_4x4_problem()
        perm = np.array([3, 1, 0, 2])
        cfg = AWQConfig(bits=4, group_size=4, symmetric=True, grid_size=20)
        res_orig = awq_search_scales(w, x_cal, cfg)
        res_perm = awq_search_scales(w[:, perm], x_cal[perm, :], cfg)
        self.assertAlmostEqual(res_orig.best_alpha, res_perm.best_alpha, places=12)
        self.assertAlmostEqual(res_orig.output_mse, res_perm.output_mse, places=12)

    def test_ood_correlation_flip_contrasts_gptq_and_awq(self) -> None:
        w, x_cal, x_ood = build_toy_4x4_problem()
        gptq = gptq_quantize_layer(
            w, x_cal, GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=True)
        )
        awq = awq_search_scales(
            w, x_cal, AWQConfig(bits=4, group_size=4, symmetric=True, grid_size=20)
        )

        gptq_ood_mse = layer_output_mse(w, gptq.q_weight, x_ood)
        awq_ood_mse = layer_output_mse(w, awq.q_weight_effective, x_ood)
        rtn_q, _, _ = quantize_dequantize_groupwise(
            w, bits=4, group_size=4, symmetric=True
        )
        rtn_ood_mse = layer_output_mse(w, rtn_q, x_ood)

        self.assertLess(gptq.output_mse, gptq.rtn_output_mse)
        self.assertLess(awq.output_mse, awq.rtn_output_mse)
        self.assertGreater(gptq_ood_mse, gptq.output_mse * 3.0)
        self.assertLess(awq_ood_mse, rtn_ood_mse * 0.5)
        self.assertLess(awq_ood_mse, gptq_ood_mse)

    def test_awq_handles_zero_channels_all_zero_x_and_invalid_inputs(self) -> None:
        rng = np.random.default_rng(5)
        w = rng.standard_normal((4, 8))
        x = rng.standard_normal((8, 16))
        x[2, :] = 0.0
        res = awq_search_scales(w, x, AWQConfig(bits=4, group_size=4, grid_size=10))
        self.assertTrue(np.all(np.isfinite(res.scales_per_channel)))
        self.assertTrue(np.all(res.scales_per_channel > 0.0))

        # All-zero X must also remain finite without division-by-zero.
        res_zero = awq_search_scales(
            w, np.zeros((8, 16)), AWQConfig(bits=2, group_size=4, grid_size=4)
        )
        self.assertTrue(np.all(np.isfinite(res_zero.scales_per_channel)))
        self.assertEqual(res_zero.output_mse, 0.0)

        with self.assertRaises(ValueError):
            awq_search_scales(w, x, AWQConfig(bits=4, group_size=4, grid_size=0))
        with self.assertRaises(ValueError):
            awq_search_scales(w, np.ones((7, 16)), AWQConfig(bits=4, group_size=4))
        with self.assertRaises(TypeError):
            awq_search_scales(w, x, cast(Any, {"grid_size": 10}))


class RooflineTests(unittest.TestCase):
    def test_effective_bytes_per_param_exact_formulas(self) -> None:
        sym_g128 = W4A16Layout(
            bits=4, group_size=128, scale_bytes=2, has_zero_point=False
        )
        self.assertAlmostEqual(
            sym_g128.effective_bytes_per_param(4096), 0.515625, places=12
        )

        asym_g128 = W4A16Layout(
            bits=4,
            group_size=128,
            scale_bytes=2,
            has_zero_point=True,
            zero_point_bits=4,
        )
        self.assertAlmostEqual(
            asym_g128.effective_bytes_per_param(4096), 0.51953125, places=12
        )

        asym_g32 = W4A16Layout(
            bits=4,
            group_size=32,
            scale_bytes=2,
            has_zero_point=True,
            zero_point_bits=4,
        )
        self.assertAlmostEqual(
            asym_g32.effective_bytes_per_param(4096), 0.578125, places=12
        )

        per_ch = W4A16Layout(bits=4, group_size=-1, scale_bytes=2, has_zero_point=False)
        self.assertAlmostEqual(
            per_ch.effective_bytes_per_param(4096), 0.5 + 2.0 / 4096, places=12
        )

    def test_three_roofline_regimes_and_dequant_crossover(self) -> None:
        ideal_hw = HardwareSpec(
            "Ref-300T-2TB", 300.0, 2000.0, dequant_compute_overhead=0.0
        )
        layout = W4A16Layout(bits=4, group_size=128, scale_bytes=2, has_zero_point=True)
        report_ideal = analyze_w4a16_roofline(
            ideal_hw, 4096, 4096, [1, 16, 64, 128, 256, 512], layout
        )
        self.assertIsNone(report_ideal.crossover_tokens)
        if (
            report_ideal.w4a16_ridge_tokens is None
            or report_ideal.fp16_ridge_tokens is None
        ):
            self.fail("Expected finite ridge tokens")
        self.assertLess(report_ideal.w4a16_ridge_tokens, 50.0)
        self.assertGreater(report_ideal.fp16_ridge_tokens, 150.0)

        by_m = {pt.batch_tokens: pt for pt in report_ideal.points}
        self.assertEqual(by_m[1].fp16_regime, "memory_bound")
        self.assertEqual(by_m[1].w4a16_regime, "memory_bound")
        self.assertGreater(by_m[1].theoretical_speedup, 3.8)
        self.assertEqual(by_m[64].fp16_regime, "memory_bound")
        self.assertEqual(by_m[64].w4a16_regime, "compute_bound")
        self.assertGreater(by_m[64].theoretical_speedup, 2.0)
        self.assertLess(by_m[64].theoretical_speedup, 3.0)
        self.assertEqual(by_m[256].fp16_regime, "compute_bound")
        self.assertEqual(by_m[256].w4a16_regime, "compute_bound")
        self.assertAlmostEqual(by_m[256].theoretical_speedup, 1.0, places=12)

        # With 20% dequant compute overhead, W4A16 slows below 1.0x past crossover.
        deq_hw = HardwareSpec(
            "Ref-300T-2TB-Deq20", 300.0, 2000.0, dequant_compute_overhead=0.20
        )
        report_deq = analyze_w4a16_roofline(
            deq_hw, 4096, 4096, [1, 64, 128, 160, 256], layout
        )
        if report_deq.crossover_tokens is None or report_deq.fp16_ridge_tokens is None:
            self.fail("Expected finite crossover token count")
        self.assertLess(report_deq.crossover_tokens, report_deq.fp16_ridge_tokens)
        by_m_deq = {pt.batch_tokens: pt for pt in report_deq.points}
        self.assertGreater(by_m_deq[128].theoretical_speedup, 1.0)
        self.assertLess(by_m_deq[160].theoretical_speedup, 1.0)
        self.assertAlmostEqual(by_m_deq[256].theoretical_speedup, 1.0 / 1.20, places=12)

    def test_non_compressing_layout_has_no_crossover(self) -> None:
        hw = HardwareSpec("Deq20", 300.0, 2000.0, dequant_compute_overhead=0.20)
        bloated = W4A16Layout(bits=8, group_size=2, scale_bytes=4, has_zero_point=False)
        report = analyze_w4a16_roofline(hw, 64, 64, [1, 16], bloated)
        self.assertGreaterEqual(report.effective_w4a16_bytes_per_param, 2.0)
        self.assertIsNone(report.crossover_tokens)
        self.assertLess(report.points[0].theoretical_speedup, 1.0)

    def test_roofline_rejects_invalid_inputs(self) -> None:
        hw = HardwareSpec("Ref", 300.0, 2000.0)
        with self.assertRaises(ValueError):
            analyze_w4a16_roofline(HardwareSpec("Bad", -1.0, 2000.0), 4096, 4096, [1])
        with self.assertRaises(ValueError):
            analyze_w4a16_roofline(hw, 4096, 4096, [])
        with self.assertRaises(ValueError):
            analyze_w4a16_roofline(hw, 4096, 4096, [0])
        with self.assertRaises(TypeError):
            analyze_w4a16_roofline(hw, 4096, 4096, cast(Any, [True]))
        with self.assertRaises(TypeError):
            analyze_w4a16_roofline(hw, 4096, 4096, [1], cast(Any, {"bits": 4}))
        with self.assertRaises(ValueError):
            analyze_w4a16_roofline(
                HardwareSpec("Bad", 300.0, 2000.0, dequant_compute_overhead=-0.1),
                4096,
                4096,
                [1],
            )


class WalkthroughAndCLITests(unittest.TestCase):
    def test_toy_4x4_exact_column2_compensation_shifts(self) -> None:
        w, x_cal, _ = build_toy_4x4_problem()
        rtn_q, rtn_scales, _ = quantize_dequantize_groupwise(
            w, bits=4, group_size=4, symmetric=True
        )
        gptq_act = gptq_quantize_layer(
            w, x_cal, GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=True)
        )
        diff = gptq_act.q_weight - rtn_q
        non_zero = np.argwhere(np.abs(diff) > 1e-12)
        self.assertEqual(non_zero.tolist(), [[1, 2], [2, 2]])
        self.assertAlmostEqual(diff[1, 2], -rtn_scales[1, 0], places=12)
        self.assertAlmostEqual(diff[2, 2], -rtn_scales[2, 0], places=12)

    def test_run_answers_cli_refuses_overwrite_and_symlinks(self) -> None:
        script = Path(__file__).resolve().parent / "run_answers.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            first = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("toy_4x4", payload)
            self.assertIn("scaled_32x128", payload)
            self.assertIn("roofline_estimates", payload)

            second = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("FileExistsError", second.stderr)

            link_dir = Path(tmp) / "link_out"
            link_dir.symlink_to(out_dir)
            sym_run = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(link_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(sym_run.returncode, 0)
            self.assertIn("symlink", sym_run.stderr)


if __name__ == "__main__":
    unittest.main()
