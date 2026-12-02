"""Unit tests for Section 08.01 quantization exercises and reference solutions."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver

import answers
import exercises
import run_answers


class StubContractTests(unittest.TestCase):
    """Ensure starter stubs in exercises.py raise NotImplementedError."""

    def test_all_stubs_raise_not_implemented(self) -> None:
        x = torch.tensor([-0.2, 0.0, 0.6, 1.3], dtype=torch.float32)
        stub_params = exercises.QuantParams(
            scale=torch.tensor([0.1], dtype=torch.float32),
            zero_point=torch.tensor([0], dtype=torch.int64),
            quant_min=-7,
            quant_max=7,
            granularity="per_tensor",
            symmetric=True,
            axis=None,
            group_size=None,
        )
        q = torch.tensor([-2, 0, 6, 7], dtype=torch.int64)
        mat = torch.ones((2, 4), dtype=torch.int64)

        with self.assertRaises(NotImplementedError):
            exercises.compute_qparams(x, bits=4, symmetric=True)
        with self.assertRaises(NotImplementedError):
            exercises.quantize_tensor(x, stub_params)
        with self.assertRaises(NotImplementedError):
            exercises.dequantize_tensor(q, stub_params)
        with self.assertRaises(NotImplementedError):
            exercises.fake_quantize_tensor(x, stub_params)
        with self.assertRaises(NotImplementedError):
            exercises.effective_bits_per_weight(weight_bits=4, group_size=128)
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_clipping_range(
                x, alpha=-1.0, beta=1.0, bits=4, symmetric=True
            )
        with self.assertRaises(NotImplementedError):
            exercises.calibrate_clipping_range(x, bits=4, symmetric=True)
        with self.assertRaises(NotImplementedError):
            exercises.integer_domain_matmul(mat, stub_params, mat, stub_params)


class ExerciseOneQuantizerTests(unittest.TestCase):
    """Verify qparams, granularities, PyTorch parity, and effective bit-width."""

    def test_hand_worked_four_number_example_int4(self) -> None:
        x = torch.tensor([-0.20, 0.00, 0.60, 1.30], dtype=torch.float32)

        p_asym = answers.compute_qparams(x, bits=4, symmetric=False)
        self.assertAlmostEqual(float(p_asym.scale.item()), 0.10, places=6)
        self.assertEqual(int(p_asym.zero_point.item()), 2)
        q_asym = answers.quantize_tensor(x, p_asym)
        self.assertEqual(q_asym.tolist(), [0, 2, 8, 15])
        x_hat_asym = answers.dequantize_tensor(q_asym, p_asym)
        self.assertTrue(torch.allclose(x_hat_asym, x, atol=1e-6))

        p_sym7 = answers.compute_qparams(
            x, bits=4, symmetric=True, restricted_symmetric=True
        )
        self.assertAlmostEqual(float(p_sym7.scale.item()), 1.30 / 7.0, places=6)
        self.assertEqual(int(p_sym7.zero_point.item()), 0)
        q_sym7 = answers.quantize_tensor(x, p_sym7)
        self.assertEqual(q_sym7.tolist(), [-1, 0, 3, 7])
        self.assertEqual(
            float(answers.dequantize_tensor(q_sym7, p_sym7)[1].item()), 0.0
        )

        # Symmetric full two's complement INT4 [-8, 7]: scale = 1.30 / 7.5
        p_sym8 = answers.compute_qparams(
            x, bits=4, symmetric=True, restricted_symmetric=False
        )
        self.assertAlmostEqual(float(p_sym8.scale.item()), 1.30 / 7.5, places=6)
        q_sym8 = answers.quantize_tensor(x, p_sym8)
        self.assertEqual(q_sym8.tolist(), [-1, 0, 3, 7])
        x_hat_sym8 = answers.dequantize_tensor(q_sym8, p_sym8)
        self.assertAlmostEqual(
            float(x_hat_sym8[3].item()), 7.0 * (1.30 / 7.5), places=6
        )

    def test_strictly_positive_include_zero_true_vs_false(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

        # include_zero=True expands interval to [0.0, 4.0] matching PyTorch
        p_inc = answers.compute_qparams(x, bits=4, symmetric=False, include_zero=True)
        self.assertAlmostEqual(float(p_inc.scale.item()), 4.0 / 15.0, places=6)
        self.assertEqual(int(p_inc.zero_point.item()), 0)
        obs = MinMaxObserver(
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            quant_min=0,
            quant_max=15,
        )
        obs(x)
        pt_scale, pt_zp = obs.calculate_qparams()
        self.assertTrue(torch.allclose(p_inc.scale, pt_scale, atol=1e-7))
        self.assertEqual(int(p_inc.zero_point.item()), int(pt_zp.item()))
        zero_t = torch.tensor([0.0], dtype=torch.float32)
        self.assertEqual(float(answers.fake_quantize_tensor(zero_t, p_inc).item()), 0.0)

        # include_zero=False keeps tight [1.0, 4.0] grid with unclamped zp=-5
        p_no = answers.compute_qparams(x, bits=4, symmetric=False, include_zero=False)
        self.assertFalse(p_no.include_zero)
        self.assertAlmostEqual(float(p_no.scale.item()), 0.20, places=6)
        self.assertEqual(int(p_no.zero_point.item()), -5)
        q_no = answers.quantize_tensor(x, p_no)
        self.assertEqual(q_no.tolist(), [0, 5, 10, 15])
        x_hat_no = answers.dequantize_tensor(q_no, p_no)
        self.assertTrue(torch.allclose(x_hat_no, x, atol=1e-6))
        # Real 0.0 falls outside [1.0, 4.0] and saturates to 1.0
        self.assertAlmostEqual(
            float(answers.fake_quantize_tensor(zero_t, p_no).item()), 1.0, places=6
        )

    def test_include_zero_false_large_offset_and_constant_tensor(self) -> None:
        # Shifted range [10.0, 11.0] -> zp = -150 (outside uint4 [0, 15])
        x_shift = torch.tensor([10.0, 10.2, 10.6, 11.0], dtype=torch.float32)
        p_shift = answers.compute_qparams(
            x_shift, bits=4, symmetric=False, include_zero=False
        )
        self.assertEqual(int(p_shift.zero_point.item()), -150)
        q_shift = answers.quantize_tensor(x_shift, p_shift)
        self.assertEqual(q_shift.tolist(), [0, 3, 9, 15])
        self.assertTrue(
            torch.allclose(
                answers.dequantize_tensor(q_shift, p_shift), x_shift, atol=1e-5
            )
        )

        # Constant non-zero tensor triggers |zp| > 2^24; float64 stays exact
        const_t = torch.full((4,), 2.5, dtype=torch.float32)
        p_const = answers.compute_qparams(
            const_t, bits=8, symmetric=False, include_zero=False
        )
        self.assertGreater(
            abs(int(p_const.zero_point.item())), answers.MAX_EXACT_F32_INT
        )
        x_hat_const = answers.fake_quantize_tensor(const_t, p_const)
        self.assertTrue(torch.allclose(x_hat_const, const_t, atol=1e-6))

    def test_parity_with_pytorch_per_tensor_affine_and_symmetric(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        x = torch.randn(128, generator=gen, dtype=torch.float32) * 1.7 + 0.45

        cases = [
            (False, True, torch.quint8, torch.per_tensor_affine, 0, 255),
            (True, False, torch.qint8, torch.per_tensor_symmetric, -128, 127),
            (True, True, torch.qint8, torch.per_tensor_symmetric, -127, 127),
        ]
        for sym, restricted, dtype, qscheme, qmin, qmax in cases:
            with self.subTest(sym=sym, restricted=restricted, qmin=qmin, qmax=qmax):
                params = answers.compute_qparams(
                    x, bits=8, symmetric=sym, restricted_symmetric=restricted
                )
                obs = MinMaxObserver(
                    dtype=dtype, qscheme=qscheme, quant_min=qmin, quant_max=qmax
                )
                obs(x)
                pt_scale, pt_zp = obs.calculate_qparams()
                self.assertTrue(torch.allclose(params.scale, pt_scale, atol=1e-7))
                self.assertEqual(int(params.zero_point.item()), int(pt_zp.item()))

                ours = answers.fake_quantize_tensor(x, params)
                pt_out = torch.fake_quantize_per_tensor_affine(
                    x, float(pt_scale.item()), int(pt_zp.item()), qmin, qmax
                )
                self.assertTrue(torch.equal(ours, pt_out))

    def test_parity_with_pytorch_per_channel_along_both_axes(self) -> None:
        gen = torch.Generator().manual_seed(801)
        x = torch.randn((6, 12), generator=gen, dtype=torch.float32)
        x[0] *= 0.1
        x[1] *= 8.0
        x[2] += 3.5

        for axis in (0, 1):
            for sym, restricted, dtype, qscheme, qmin, qmax in (
                (False, True, torch.quint8, torch.per_channel_affine, 0, 255),
                (True, True, torch.qint8, torch.per_channel_symmetric, -127, 127),
                (True, False, torch.qint8, torch.per_channel_symmetric, -128, 127),
            ):
                with self.subTest(axis=axis, sym=sym, restricted=restricted):
                    params = answers.compute_qparams(
                        x,
                        bits=8,
                        symmetric=sym,
                        granularity="per_channel",
                        axis=axis,
                        restricted_symmetric=restricted,
                    )
                    obs = PerChannelMinMaxObserver(
                        ch_axis=axis,
                        dtype=dtype,
                        qscheme=qscheme,
                        quant_min=qmin,
                        quant_max=qmax,
                    )
                    obs(x)
                    pt_scale, pt_zp = obs.calculate_qparams()
                    self.assertTrue(torch.allclose(params.scale, pt_scale, atol=1e-7))
                    self.assertTrue(
                        torch.equal(params.zero_point, pt_zp.to(dtype=torch.int64))
                    )

                    ours = answers.fake_quantize_tensor(x, params)
                    pt_out = torch.fake_quantize_per_channel_affine(
                        x, pt_scale, pt_zp.to(dtype=torch.int32), axis, qmin, qmax
                    )
                    self.assertTrue(torch.equal(ours, pt_out))

    def test_round_half_to_even_matches_pytorch(self) -> None:
        x = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=torch.float32)
        params = answers.QuantParams(
            scale=torch.tensor([1.0], dtype=torch.float32),
            zero_point=torch.tensor([0], dtype=torch.int64),
            quant_min=-7,
            quant_max=7,
            granularity="per_tensor",
            symmetric=True,
            axis=None,
            group_size=None,
        )
        q = answers.quantize_tensor(x, params)
        self.assertEqual(q.tolist(), [-2, -2, 0, 0, 2, 2])
        pt_out = torch.fake_quantize_per_tensor_affine(x, 1.0, 0, -7, 7)
        self.assertTrue(torch.equal(answers.fake_quantize_tensor(x, params), pt_out))

    def test_per_group_equivalence_axis0_3d_asymmetric_and_non_contiguous(self) -> None:
        w = torch.tensor(
            [
                [-0.4, -0.1, 0.2, 0.4, -4.0, -1.0, 2.0, 4.0],
                [-0.2, 0.0, 0.1, 0.2, -0.5, -0.25, 0.25, 0.5],
            ],
            dtype=torch.float32,
        )
        p_tensor = answers.compute_qparams(
            w, bits=4, symmetric=True, granularity="per_tensor"
        )
        p_channel = answers.compute_qparams(
            w, bits=4, symmetric=True, granularity="per_channel", axis=0
        )
        p_group = answers.compute_qparams(
            w, bits=4, symmetric=True, granularity="per_group", axis=-1, group_size=4
        )
        self.assertEqual(tuple(p_group.scale.shape), (2, 2))
        self.assertEqual(p_group.axis, 1)

        w_blocks = w.reshape(4, 4)
        p_blocks = answers.compute_qparams(
            w_blocks, bits=4, symmetric=True, granularity="per_channel", axis=0
        )
        self.assertTrue(
            torch.equal(
                answers.fake_quantize_tensor(w, p_group),
                answers.fake_quantize_tensor(w_blocks, p_blocks).reshape_as(w),
            )
        )

        mse_t = float(
            ((answers.fake_quantize_tensor(w, p_tensor) - w) ** 2).mean().item()
        )
        mse_c = float(
            ((answers.fake_quantize_tensor(w, p_channel) - w) ** 2).mean().item()
        )
        mse_g = float(
            ((answers.fake_quantize_tensor(w, p_group) - w) ** 2).mean().item()
        )
        self.assertGreater(mse_t, mse_c)
        self.assertGreater(mse_c, mse_g)

        # Asymmetric per_group along axis=0 on non-contiguous transposed tensor
        w_t = w.transpose(0, 1)
        self.assertFalse(w_t.is_contiguous())
        p_t = answers.compute_qparams(
            w_t, bits=4, symmetric=False, granularity="per_group", axis=0, group_size=4
        )
        self.assertEqual(tuple(p_t.scale.shape), (2, 2))
        out_t = answers.fake_quantize_tensor(w_t, p_t)
        out_c = answers.fake_quantize_tensor(
            w_t.contiguous(),
            answers.compute_qparams(
                w_t.contiguous(),
                bits=4,
                symmetric=False,
                granularity="per_group",
                axis=0,
                group_size=4,
            ),
        )
        self.assertTrue(torch.equal(out_t, out_c))

        # 3D asymmetric per_group along middle axis=1
        gen = torch.Generator().manual_seed(303)
        x3d = torch.randn((2, 6, 4), generator=gen, dtype=torch.float32) + 0.5
        p3d = answers.compute_qparams(
            x3d, bits=4, symmetric=False, granularity="per_group", axis=1, group_size=3
        )
        self.assertEqual(tuple(p3d.scale.shape), (2, 2, 4))
        q3d = answers.quantize_tensor(x3d, p3d)
        self.assertEqual(tuple(q3d.shape), (2, 6, 4))
        self.assertTrue(bool(((q3d >= 0) & (q3d <= 15)).all().item()))

    def test_effective_bits_per_weight_formulas(self) -> None:
        sym_128 = answers.effective_bits_per_weight(
            weight_bits=4, group_size=128, scale_bits=16, zero_point_bits=0
        )
        self.assertAlmostEqual(sym_128.metadata_bits_per_weight, 0.125, places=12)
        self.assertAlmostEqual(sym_128.effective_bits_per_weight, 4.125, places=12)
        self.assertAlmostEqual(
            sym_128.compression_ratio_vs_fp16, 16.0 / 4.125, places=12
        )

        asym_128_i4zp = answers.effective_bits_per_weight(
            weight_bits=4, group_size=128, scale_bits=16, zero_point_bits=4
        )
        self.assertAlmostEqual(
            asym_128_i4zp.effective_bits_per_weight, 4.15625, places=12
        )

        asym_32_fp16zp = answers.effective_bits_per_weight(
            weight_bits=4, group_size=32, scale_bits=16, zero_point_bits=16
        )
        self.assertAlmostEqual(asym_32_fp16zp.effective_bits_per_weight, 5.0, places=12)
        self.assertAlmostEqual(asym_32_fp16zp.compression_ratio_vs_fp16, 3.2, places=12)

    def test_edge_cases_and_validation(self) -> None:
        zeros = torch.zeros((2, 4), dtype=torch.float32)
        pz = answers.compute_qparams(zeros, bits=8, symmetric=True)
        self.assertEqual(float(pz.scale.item()), answers.DEFAULT_EPS)
        self.assertTrue(torch.equal(answers.fake_quantize_tensor(zeros, pz), zeros))

        # Large float32 span [-3e38, 3e38] does not overflow scale via float64 span
        wide = torch.tensor([-3.0e38, 3.0e38], dtype=torch.float32)
        pw = answers.compute_qparams(wide, bits=8, symmetric=False)
        self.assertTrue(bool(torch.isfinite(pw.scale).all().item()))

        with self.assertRaises(ValueError):
            answers.compute_qparams(torch.empty(0), bits=8, symmetric=True)
        with self.assertRaises(ValueError):
            answers.compute_qparams(
                torch.tensor([1.0, float("nan")]), bits=8, symmetric=True
            )
        with self.assertRaises(TypeError):
            answers.compute_qparams(
                torch.tensor([1.0 + 2.0j], dtype=torch.complex64),
                bits=8,
                symmetric=True,
            )
        with self.assertRaises(TypeError):
            answers.compute_qparams(
                torch.tensor([True, False], dtype=torch.bool), bits=8, symmetric=True
            )
        with self.assertRaises(ValueError):
            answers.compute_qparams(
                torch.ones(6),
                bits=4,
                symmetric=True,
                granularity="per_group",
                group_size=4,
            )
        with self.assertRaises(ValueError):
            answers.compute_qparams(torch.ones(4), bits=1, symmetric=True)
        with self.assertRaises(ValueError):
            answers.compute_qparams(torch.ones(4), bits=8, symmetric=True, eps=1e-42)
        with self.assertRaises(TypeError):
            answers.dequantize_tensor(torch.ones(4, dtype=torch.float32), pz)
        with self.assertRaises(TypeError):
            answers.dequantize_tensor(torch.ones(4, dtype=torch.bool), pz)
        with self.assertRaises(TypeError):
            answers.dequantize_tensor(torch.ones(4, dtype=torch.complex64), pz)
        with self.assertRaises(ValueError):
            answers.effective_bits_per_weight(weight_bits=4, group_size=0)

        # Subnormal scale rejected in quantize_tensor / dequantize_tensor
        subnormal_params = answers.QuantParams(
            scale=torch.tensor([1e-40], dtype=torch.float32),
            zero_point=torch.tensor([0], dtype=torch.int64),
            quant_min=-7,
            quant_max=7,
            granularity="per_tensor",
            symmetric=True,
            axis=None,
            group_size=None,
        )
        with self.assertRaises(ValueError):
            answers.quantize_tensor(torch.ones(4), subnormal_params)
        with self.assertRaises(ValueError):
            answers.dequantize_tensor(
                torch.ones(4, dtype=torch.int64), subnormal_params
            )


class ExerciseTwoCalibrationAndMatmulTests(unittest.TestCase):
    """Verify clipping-vs-rounding decomposition, calibration, and integer matmul."""

    def test_error_decomposition_exact_additive_identity(self) -> None:
        x = torch.tensor(
            [-0.40, -0.25, -0.10, 0.05, 0.15, 0.25, 0.40, 4.00], dtype=torch.float32
        )
        minmax = answers.calibrate_clipping_range(
            x, bits=4, symmetric=True, method="minmax"
        )
        self.assertEqual(minmax.clipping_mse, 0.0)
        self.assertEqual(minmax.clipped_fraction, 0.0)
        self.assertAlmostEqual(
            minmax.total_mse, minmax.rounding_mse + minmax.clipping_mse, places=12
        )

        clipped = answers.evaluate_clipping_range(
            x, alpha=-0.70, beta=0.70, bits=4, symmetric=True
        )
        self.assertAlmostEqual(clipped.clipped_fraction, 1.0 / 8.0, places=12)
        self.assertGreater(clipped.clipping_mse, 0.0)
        self.assertLess(clipped.rounding_mse, minmax.rounding_mse)
        self.assertAlmostEqual(
            clipped.total_mse, clipped.rounding_mse + clipped.clipping_mse, places=12
        )

    def test_hand_worked_100_element_u_curve(self) -> None:
        x100 = torch.tensor([0.30] * 50 + [-0.30] * 49 + [1.40], dtype=torch.float32)
        mm = answers.calibrate_clipping_range(
            x100, bits=4, symmetric=True, method="minmax"
        )
        mid = answers.evaluate_clipping_range(
            x100, alpha=-0.70, beta=0.70, bits=4, symmetric=True
        )
        over = answers.evaluate_clipping_range(
            x100, alpha=-0.35, beta=0.35, bits=4, symmetric=True
        )
        self.assertAlmostEqual(mm.total_mse, 0.0099, places=6)
        self.assertAlmostEqual(mid.total_mse, 0.0049, places=6)
        self.assertAlmostEqual(over.total_mse, 0.011025, places=6)
        self.assertLess(mid.total_mse, mm.total_mse)
        self.assertGreater(over.total_mse, mm.total_mse)

    def test_mse_grid_beats_minmax_on_outlier_distribution(self) -> None:
        gen = torch.Generator().manual_seed(42)
        dense = torch.randn(4096, generator=gen, dtype=torch.float32) * 0.25

        x_mod = dense.clone()
        x_mod[0], x_mod[1], x_mod[2], x_mod[3] = 4.2, -3.8, 3.5, -4.0
        rep_mm = answers.calibrate_clipping_range(
            x_mod, bits=4, symmetric=True, method="minmax"
        )
        rep_pct = answers.calibrate_clipping_range(
            x_mod, bits=4, symmetric=True, method="percentile", percentile=99.5
        )
        rep_mse = answers.calibrate_clipping_range(
            x_mod, bits=4, symmetric=True, method="mse_grid", num_grid_steps=120
        )
        self.assertLess(rep_mse.total_mse, rep_pct.total_mse)
        self.assertLess(rep_pct.total_mse, rep_mm.total_mse)
        for rep in (rep_mm, rep_pct, rep_mse):
            self.assertAlmostEqual(
                rep.total_mse, rep.rounding_mse + rep.clipping_mse, places=12
            )

        x_ext = dense.clone()
        x_ext[0], x_ext[1], x_ext[2], x_ext[3] = 9.5, -8.8, 7.2, -9.1
        ext_mm = answers.calibrate_clipping_range(
            x_ext, bits=4, symmetric=True, method="minmax"
        )
        ext_pct = answers.calibrate_clipping_range(
            x_ext, bits=4, symmetric=True, method="percentile", percentile=99.5
        )
        ext_mse = answers.calibrate_clipping_range(
            x_ext, bits=4, symmetric=True, method="mse_grid", num_grid_steps=120
        )
        self.assertGreater(ext_pct.total_mse, ext_mm.total_mse)
        self.assertLess(ext_mse.total_mse, ext_mm.total_mse)

    def test_uniform_noise_heuristic_accuracy_at_int8_vs_int4(self) -> None:
        gen = torch.Generator().manual_seed(1234)
        x = torch.randn(8192, generator=gen, dtype=torch.float32)
        rep8 = answers.calibrate_clipping_range(
            x, bits=8, symmetric=True, method="minmax"
        )
        ratio8 = rep8.in_range_rounding_mse / rep8.theoretical_rounding_var
        self.assertTrue(0.85 <= ratio8 <= 1.15, f"INT8 ratio={ratio8}")

        sparse = torch.zeros(4096, dtype=torch.float32)
        sparse[:16] = torch.linspace(-4.0, 4.0, 16)
        rep_sparse = answers.calibrate_clipping_range(
            sparse, bits=4, symmetric=True, method="minmax"
        )
        self.assertLess(
            rep_sparse.in_range_rounding_mse,
            0.1 * rep_sparse.theoretical_rounding_var,
        )

    def test_asymmetric_percentile_and_mse_calibration(self) -> None:
        gen = torch.Generator().manual_seed(99)
        x = torch.randn(4096, generator=gen, dtype=torch.float32) * 0.25 + 0.8
        x[0] = 5.5
        mm = answers.calibrate_clipping_range(
            x, bits=4, symmetric=False, method="minmax"
        )
        pct = answers.calibrate_clipping_range(
            x, bits=4, symmetric=False, method="percentile", percentile=99.5
        )
        mse = answers.calibrate_clipping_range(
            x, bits=4, symmetric=False, method="mse_grid", num_grid_steps=100
        )
        self.assertTrue(math.isfinite(pct.total_mse))
        self.assertAlmostEqual(
            pct.total_mse, pct.rounding_mse + pct.clipping_mse, places=12
        )
        self.assertLess(pct.total_mse, mm.total_mse)
        self.assertLess(mse.total_mse, mm.total_mse)

    def test_integer_domain_matmul_exact_parity_all_modes(self) -> None:
        gen = torch.Generator().manual_seed(77)
        x = torch.randn((5, 16), generator=gen, dtype=torch.float32) + 1.2
        w = torch.randn((7, 16), generator=gen, dtype=torch.float32) - 0.6

        # Case 1: asym X + asym W (per_tensor) -> data-dependent cross-term active
        px_asym = answers.compute_qparams(x, bits=8, symmetric=False)
        pw_asym = answers.compute_qparams(w, bits=8, symmetric=False)
        qx = answers.quantize_tensor(x, px_asym)
        qw = answers.quantize_tensor(w, pw_asym)
        rep1 = answers.integer_domain_matmul(qx, px_asym, qw, pw_asym)
        ref1 = (
            answers.dequantize_tensor(qx, px_asym)
            @ answers.dequantize_tensor(qw, pw_asym).T
        )
        self.assertTrue(rep1.has_data_dependent_cross_term)
        self.assertTrue(bool((rep1.activation_sum_term != 0).any().item()))
        self.assertTrue(torch.allclose(rep1.output_float, ref1, atol=1e-4, rtol=1e-5))

        # Case 2: asym X + asym per-channel W (axis=-2 -> normalized 0)
        pw_asym_ch = answers.compute_qparams(
            w, bits=8, symmetric=False, granularity="per_channel", axis=-2
        )
        qw_asym_ch = answers.quantize_tensor(w, pw_asym_ch)
        rep_ach = answers.integer_domain_matmul(qx, px_asym, qw_asym_ch, pw_asym_ch)
        ref_ach = (
            answers.dequantize_tensor(qx, px_asym)
            @ answers.dequantize_tensor(qw_asym_ch, pw_asym_ch).T
        )
        self.assertTrue(rep_ach.has_data_dependent_cross_term)
        self.assertTrue(
            torch.allclose(rep_ach.output_float, ref_ach, atol=1e-4, rtol=1e-5)
        )

        # Case 3: asym X + sym per-channel W (axis=0) -> no data-dependent term
        pw_sym_ch = answers.compute_qparams(
            w, bits=8, symmetric=True, granularity="per_channel", axis=0
        )
        qw_sym_ch = answers.quantize_tensor(w, pw_sym_ch)
        rep2 = answers.integer_domain_matmul(qx, px_asym, qw_sym_ch, pw_sym_ch)
        ref2 = (
            answers.dequantize_tensor(qx, px_asym)
            @ answers.dequantize_tensor(qw_sym_ch, pw_sym_ch).T
        )
        self.assertFalse(rep2.has_data_dependent_cross_term)
        self.assertTrue(bool((rep2.activation_sum_term == 0).all().item()))
        self.assertTrue(bool((rep2.constant_term == 0).all().item()))
        self.assertTrue(bool((rep2.weight_sum_term != 0).any().item()))
        self.assertTrue(torch.allclose(rep2.output_float, ref2, atol=1e-4, rtol=1e-5))

        # Case 4: sym X + sym W -> all zero-point correction terms vanish
        px_sym = answers.compute_qparams(x, bits=8, symmetric=True)
        qx_sym = answers.quantize_tensor(x, px_sym)
        rep3 = answers.integer_domain_matmul(qx_sym, px_sym, qw_sym_ch, pw_sym_ch)
        ref3 = (
            answers.dequantize_tensor(qx_sym, px_sym)
            @ answers.dequantize_tensor(qw_sym_ch, pw_sym_ch).T
        )
        self.assertFalse(rep3.has_data_dependent_cross_term)
        self.assertTrue(bool((rep3.weight_sum_term == 0).all().item()))
        self.assertTrue(bool((rep3.activation_sum_term == 0).all().item()))
        self.assertTrue(bool((rep3.constant_term == 0).all().item()))
        self.assertTrue(torch.allclose(rep3.output_float, ref3, atol=1e-4, rtol=1e-5))

    def test_integer_matmul_and_range_reject_invalid_inputs(self) -> None:
        gen = torch.Generator().manual_seed(555)
        x = torch.randn((3, 8), generator=gen, dtype=torch.float32)
        w = torch.randn((4, 8), generator=gen, dtype=torch.float32)
        px = answers.compute_qparams(x, bits=8, symmetric=True)
        pw_ok = answers.compute_qparams(w, bits=8, symmetric=True)
        pw_bad_axis = answers.compute_qparams(
            w, bits=8, symmetric=True, granularity="per_channel", axis=1
        )
        pw_group = answers.compute_qparams(
            w, bits=4, symmetric=True, granularity="per_group", axis=1, group_size=4
        )
        qx = answers.quantize_tensor(x, px)
        qw_bad = answers.quantize_tensor(w, pw_bad_axis)
        qw_grp = answers.quantize_tensor(w, pw_group)

        with self.assertRaises(ValueError):
            answers.integer_domain_matmul(qx, px, qw_bad, pw_bad_axis)
        with self.assertRaises(ValueError):
            answers.integer_domain_matmul(qx, px, qw_grp, pw_group)
        with self.assertRaises(ValueError):
            answers.integer_domain_matmul(qx[:, :4], px, qw_bad, pw_ok)
        with self.assertRaises(TypeError):
            answers.integer_domain_matmul(
                torch.ones((3, 8), dtype=torch.complex64), px, qw_bad, pw_ok
            )
        with self.assertRaises(ValueError):
            answers.evaluate_clipping_range(
                x, alpha=2.0, beta=1.0, bits=4, symmetric=True
            )
        with self.assertRaises(ValueError):
            answers.evaluate_clipping_range(
                x, alpha=-1e300, beta=1e300, bits=4, symmetric=True
            )
        with self.assertRaises(ValueError):
            answers.calibrate_clipping_range(
                x, bits=4, symmetric=True, method="percentile", percentile=0.0
            )
        with self.assertRaises(ValueError):
            answers.calibrate_clipping_range(
                x, bits=4, symmetric=True, method="mse_grid", num_grid_steps=1
            )

    def test_cli_creates_results_and_refuses_overwrite_or_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertIn("per_tensor_exact=True", buf.getvalue())
            res_path = out_dir / "results.json"
            data = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertTrue(
                data["pytorch_native_parity"]["per_tensor_affine_exact_equal"]
            )
            self.assertEqual(
                data["pytorch_observer_subtleties"]["strictly_positive_1_to_4_uint4"][
                    "no_zero_inclusion_zp"
                ],
                -5,
            )
            with self.assertRaises(FileExistsError):
                run_answers.main(["--output-dir", str(out_dir)])
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(res_path)])


if __name__ == "__main__":
    unittest.main()
