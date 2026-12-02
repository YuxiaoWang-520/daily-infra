"""Unit tests for Section 08.02 reference implementations and starter stubs.

All assertions use ``unittest.TestCase`` methods (no bare ``assert``), so tests
execute identically under both normal Python and ``python -O`` (including ``-W error``).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from answers import (
    FloatArray,
    RotationConfig,
    SmoothQuantConfig,
    apply_randomized_hadamard,
    compute_smoothquant_scales,
    crest_factor_stats,
    error_metrics,
    evaluate_hadamard_rotation,
    evaluate_online_rotation_vs_smoothquant,
    evaluate_smoothquant_sweep,
    exercise_one_smoothquant,
    exercise_two_hadamard_rotation,
    fold_smoothquant_offline,
    fwht,
    make_rademacher_signs,
    quantize_symmetric_int,
    rmsnorm,
    rotate_weight_input,
    simulate_integer_linear,
)
from exercises import (
    exercise_one_smoothquant as stub_exercise_one,
)
from exercises import (
    exercise_two_hadamard_rotation as stub_exercise_two,
)


@dataclass(frozen=True)
class OutlierCaseConfig:
    """Configuration for synthetic pre-norm systematic channel-outlier test cases."""

    seed: int = 42
    tokens: int = 64
    in_dim: int = 256
    out_dim: int = 128
    num_outlier_channels: int = 2
    outlier_scale: float = 15.0
    gamma_boost: float = 2.0


def _explicit_hadamard_matrix(n: int) -> FloatArray:
    """Build normalized Sylvester Hadamard matrix explicitly for oracle checks."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def _make_channel_outlier_case(
    cfg: OutlierCaseConfig | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Build synthetic pre-norm hidden states with systematic channel-wise outliers."""
    c = cfg if cfg is not None else OutlierCaseConfig()
    rng = np.random.default_rng(c.seed)
    h_raw = rng.normal(0.0, 1.0, size=(c.tokens, c.in_dim))
    norm_gamma = rng.uniform(0.8, 1.2, size=(c.in_dim,))
    outlier_cols = np.arange(c.num_outlier_channels)
    h_raw[:, outlier_cols] *= c.outlier_scale
    norm_gamma[outlier_cols] *= c.gamma_boost
    weight = rng.normal(0.0, 1.0 / math.sqrt(c.in_dim), size=(c.in_dim, c.out_dim))
    return h_raw, norm_gamma, weight


class StarterStubTests(unittest.TestCase):
    """Ensure starter exercises raise NotImplementedError until solved by the reader."""

    def test_starter_stubs_raise_not_implemented(self) -> None:
        h = np.ones((2, 4), dtype=np.float64)
        g = np.ones((4,), dtype=np.float64)
        w = np.ones((4, 2), dtype=np.float64)
        s = np.ones((4,), dtype=np.float64)
        with self.assertRaises(NotImplementedError):
            stub_exercise_one(h, g, w)
        with self.assertRaises(NotImplementedError):
            stub_exercise_two(h, g, w, s)


class HandWorkedExampleTests(unittest.TestCase):
    """Verify the exact 4-channel hand-worked numbers shown in README.md."""

    def test_four_channel_naive_int8_destroys_small_channel(self) -> None:
        x = np.array(
            [[64.0, 1.0, -0.5, 0.25], [-56.0, -0.5, 1.0, -1.0]],
            dtype=np.float64,
        )
        q_x, s_x = quantize_symmetric_int(x, bits=8, axis=1)
        self.assertAlmostEqual(float(s_x[0, 0]), 64.0 / 127.0, places=12)
        self.assertEqual(q_x[0].tolist(), [127, 2, -1, 0])
        self.assertEqual(int(q_x[0, 3]), 0)

    def test_four_channel_smoothquant_alpha_half(self) -> None:
        x = np.array(
            [[64.0, 1.0, -0.5, 0.25], [-56.0, -0.5, 1.0, -1.0]],
            dtype=np.float64,
        )
        w = np.array(
            [[0.5, -1.0], [1.0, 0.5], [-0.5, 1.0], [1.0, -0.5]],
            dtype=np.float64,
        )
        scales = compute_smoothquant_scales(x, w, alpha=0.5)
        np.testing.assert_allclose(
            scales, np.array([8.0, 1.0, 1.0, 1.0]), rtol=0.0, atol=1e-12
        )
        x_smooth, w_smooth = x / scales, scales[:, None] * w
        np.testing.assert_allclose(x_smooth @ w_smooth, x @ w, rtol=0.0, atol=1e-12)

        q_smooth, s_smooth = quantize_symmetric_int(x_smooth, bits=8, axis=1)
        self.assertAlmostEqual(float(s_smooth[0, 0]), 8.0 / 127.0, places=12)
        self.assertEqual(q_smooth[0].tolist(), [127, 16, -8, 4])

    def test_four_element_hadamard_spike_flattening(self) -> None:
        spike = np.array([[64.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        transformed = fwht(spike, normalize=True)
        np.testing.assert_allclose(
            transformed, np.array([[32.0, 32.0, 32.0, 32.0]]), rtol=0.0, atol=1e-12
        )
        self.assertAlmostEqual(crest_factor_stats(spike).mean, 2.0, places=12)
        self.assertAlmostEqual(crest_factor_stats(transformed).mean, 1.0, places=12)

        uniform = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
        np.testing.assert_allclose(
            fwht(uniform, normalize=True),
            np.array([[2.0, 0.0, 0.0, 0.0]]),
            rtol=0.0,
            atol=1e-12,
        )
        signs = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        rot_uniform = apply_randomized_hadamard(uniform, signs, inverse=False)
        np.testing.assert_allclose(
            rot_uniform, np.array([[1.0, 1.0, -1.0, 1.0]]), rtol=0.0, atol=1e-12
        )


class SmoothQuantTests(unittest.TestCase):
    """Test Exercise 1: SmoothQuant scaling, offline folding, and W8A8 MSE sweep."""

    def test_offline_folding_exact_fp_equivalence_and_w8a8_mse_drop(self) -> None:
        h_raw, norm_gamma, weight = _make_channel_outlier_case()
        cfg = SmoothQuantConfig(alphas=(0.0, 0.5, 0.75, 1.0), bits=8)
        report = evaluate_smoothquant_sweep(h_raw, norm_gamma, weight, config=cfg)
        self.assertEqual(report.bits, 8)
        by_alpha = {item.alpha: item for item in report.per_alpha}

        for item in report.per_alpha:
            self.assertLess(item.max_abs_fp_diff, 1e-12)

        self.assertLess(by_alpha[0.5].quant_mse, report.naive_mse * 0.25)
        self.assertLess(by_alpha[0.75].quant_mse, report.naive_mse * 0.25)
        self.assertLess(by_alpha[0.5].quant_mse, by_alpha[0.0].quant_mse)
        self.assertLess(by_alpha[0.5].quant_mse, by_alpha[1.0].quant_mse)

    def test_exercise_one_wrapper_matches_sweep(self) -> None:
        cfg = OutlierCaseConfig(seed=7, tokens=16, in_dim=32, out_dim=16)
        h_raw, norm_gamma, weight = _make_channel_outlier_case(cfg)
        res = exercise_one_smoothquant(h_raw, norm_gamma, weight, alpha=0.5)
        sweep = evaluate_smoothquant_sweep(
            h_raw, norm_gamma, weight, config=SmoothQuantConfig(alphas=(0.5,), bits=8)
        )
        self.assertAlmostEqual(res["naive_w8a8_mse"], sweep.naive_mse, places=15)
        self.assertAlmostEqual(
            res["smooth_w8a8_mse"], sweep.per_alpha[0].quant_mse, places=15
        )
        self.assertLess(res["max_abs_fp_diff"], 1e-12)
        self.assertLess(res["smooth_w8a8_mse"], res["naive_w8a8_mse"])

    def test_zero_and_subnormal_boundaries_without_warnings(self) -> None:
        zeros = np.zeros((4, 8), dtype=np.float64)
        w_zero = np.zeros((8, 4), dtype=np.float64)
        g_one = np.ones((8,), dtype=np.float64)

        scales = compute_smoothquant_scales(zeros, w_zero, alpha=0.5, eps=1e-5)
        self.assertTrue(np.all(np.isfinite(scales)))
        self.assertTrue(np.all(scales > 0.0))

        # Zero rows in crest_factor_stats & 0.0/0.0 ratio must stay finite and clean
        crest = crest_factor_stats(zeros)
        self.assertEqual(crest.mean, 0.0)
        self.assertEqual(crest.max, 0.0)
        sweep = evaluate_smoothquant_sweep(
            zeros, g_one, w_zero, config=SmoothQuantConfig(alphas=(0.5,), bits=8)
        )
        self.assertEqual(sweep.per_alpha[0].mse_reduction_vs_naive, 1.0)

        # Subnormal float64 whose raw_scale = max_abs / 127 underflows to 0.0
        subnormal = np.full((2, 4), np.nextafter(0.0, 1.0), dtype=np.float64)
        q_sub, s_sub = quantize_symmetric_int(subnormal, bits=8, axis=1)
        np.testing.assert_array_equal(q_sub, np.zeros((2, 4), dtype=np.int32))
        np.testing.assert_allclose(s_sub, np.ones((2, 1), dtype=np.float64))

        out = simulate_integer_linear(zeros, w_zero, bits=8)
        np.testing.assert_allclose(out, np.zeros((4, 4), dtype=np.float64))

    def test_error_metrics_and_input_validation(self) -> None:
        a = np.array([[1.0, 2.0]], dtype=np.float64)
        b = np.array([[1.0, 3.0]], dtype=np.float64)
        mse, rel = error_metrics(a, b)
        self.assertAlmostEqual(mse, 0.5, places=12)
        self.assertAlmostEqual(rel, 1.0 / math.sqrt(5.0), places=12)

        z = np.zeros((2, 2), dtype=np.float64)
        self.assertEqual(error_metrics(z, z), (0.0, 0.0))
        mse_z, rel_z = error_metrics(z, np.ones((2, 2), dtype=np.float64))
        self.assertEqual(mse_z, 1.0)
        self.assertTrue(math.isinf(rel_z))

        with self.assertRaises(ValueError):
            error_metrics(a, np.ones((2, 2), dtype=np.float64))
        with self.assertRaises(TypeError):
            error_metrics(np.array([[1.0 + 1.0j]]), np.array([[1.0 + 1.0j]]))

    def test_smoothquant_input_validation(self) -> None:
        x = np.ones((2, 4), dtype=np.float64)
        w = np.ones((4, 3), dtype=np.float64)
        g = np.ones((4,), dtype=np.float64)

        with self.assertRaises(ValueError):
            compute_smoothquant_scales(x, w, alpha=-0.1)
        with self.assertRaises(ValueError):
            compute_smoothquant_scales(x, w, alpha=1.1)
        with self.assertRaises(TypeError):
            compute_smoothquant_scales(x, w, alpha=True)
        with self.assertRaises(TypeError):
            compute_smoothquant_scales(np.array([[1 + 2j, 1, 1, 1]]), w, alpha=0.5)
        with self.assertRaises(ValueError):
            compute_smoothquant_scales(x, np.ones((5, 3)), alpha=0.5)
        with self.assertRaises(ValueError):
            compute_smoothquant_scales(
                np.array([[np.nan, 1.0, 1.0, 1.0]]), w, alpha=0.5
            )
        with self.assertRaises(ValueError):
            fold_smoothquant_offline(g, w, np.array([1.0, 0.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            fold_smoothquant_offline(g, w, np.array([1.0, -1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            evaluate_smoothquant_sweep(
                x, g, w, config=SmoothQuantConfig(alphas=(), bits=8)
            )


class HadamardRotationTests(unittest.TestCase):
    """Test Exercise 2: FWHT, Hadamard invariance, RMSNorm commutation & quant gains."""

    def test_fwht_matches_explicit_matrix_involution_and_noncontiguous(self) -> None:
        rng = np.random.default_rng(123)
        for dim in (1, 2, 4, 8, 16, 64):
            x = rng.normal(size=(5, dim))
            h_mat = _explicit_hadamard_matrix(dim)
            np.testing.assert_allclose(
                fwht(x, normalize=True), x @ h_mat, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                fwht(fwht(x, normalize=True), normalize=True), x, rtol=1e-12, atol=1e-12
            )
        # Non-contiguous transposed input must produce identical results
        non_contig = rng.normal(size=(8, 6)).T
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(
            fwht(non_contig, normalize=True),
            non_contig @ _explicit_hadamard_matrix(8),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_randomized_hadamard_roundtrip_and_linear_invariance(self) -> None:
        rng = np.random.default_rng(99)
        dim = 64
        x = rng.normal(size=(12, dim))
        w = rng.normal(size=(dim, 32))
        signs = make_rademacher_signs(dim, seed=11)

        x_rot = apply_randomized_hadamard(x, signs, inverse=False)
        x_back = apply_randomized_hadamard(x_rot, signs, inverse=True)
        np.testing.assert_allclose(x_back, x, rtol=1e-12, atol=1e-12)

        w_rot = rotate_weight_input(w, signs)
        np.testing.assert_allclose(x_rot @ w_rot, x @ w, rtol=1e-11, atol=1e-11)

    def test_rmsnorm_commutation_requires_folding_gamma_first(self) -> None:
        h_raw, norm_gamma, weight = _make_channel_outlier_case()
        signs = make_rademacher_signs(h_raw.shape[1], seed=2026)
        report = evaluate_hadamard_rotation(
            h_raw, norm_gamma, weight, signs, config=RotationConfig(bits_list=(8, 4))
        )

        self.assertLess(report.gamma_fold_max_diff, 1e-12)
        self.assertLess(report.rmsnorm_commutation_max_diff, 1e-12)
        self.assertLess(report.linear_equiv_max_diff, 1e-11)
        self.assertLess(report.l2_norm_max_rel_diff, 1e-12)
        self.assertGreater(report.unfolded_gamma_commutation_diff, 0.1)

        self.assertLess(report.crest_mean_after, report.crest_mean_before * 0.5)
        by_bits = {item.bits: item for item in report.per_bitwidth}
        self.assertLess(by_bits[8].rotated_mse, by_bits[8].unrotated_mse * 0.25)
        self.assertLess(by_bits[4].rotated_mse, by_bits[4].unrotated_mse * 0.25)

    def test_online_rotation_beats_smoothquant_on_token_varying_spikes(self) -> None:
        rng = np.random.default_rng(77)
        tokens, in_dim, out_dim = 64, 256, 128
        x = rng.normal(0.0, 1.0, size=(tokens, in_dim))
        # Each token spikes in a different channel (non-channel-aligned SwiGLU spikes)
        for t in range(tokens):
            x[t, (t * 3) % in_dim] += 25.0 * (1.0 if t % 2 == 0 else -1.0)
        w = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(in_dim, out_dim))
        signs = make_rademacher_signs(in_dim, seed=314)

        res = evaluate_online_rotation_vs_smoothquant(
            x, w, signs, alpha=0.5, bits_list=(8, 4)
        )
        self.assertLess(res.fp_equiv_smoothquant_max_diff, 1e-11)
        self.assertLess(res.fp_equiv_rotation_max_diff, 1e-11)
        w4 = res.by_bits["W4A4"]
        self.assertLess(w4.online_hadamard_mse, w4.smoothquant_mse * 0.5)
        self.assertLess(w4.online_hadamard_mse, w4.naive_mse * 0.25)

    def test_exercise_two_wrapper_and_validation(self) -> None:
        cfg = OutlierCaseConfig(
            seed=5,
            tokens=16,
            in_dim=32,
            out_dim=16,
            num_outlier_channels=1,
            outlier_scale=6.0,
        )
        h_raw, norm_gamma, weight = _make_channel_outlier_case(cfg)
        signs = make_rademacher_signs(32, seed=5)
        out = exercise_two_hadamard_rotation(h_raw, norm_gamma, weight, signs, bits=4)
        self.assertLess(out["rmsnorm_commutation_max_diff"], 1e-12)
        self.assertLess(out["linear_equiv_max_diff"], 1e-11)
        self.assertLess(out["crest_after"], out["crest_before"])
        self.assertLess(out["rotated_mse"], out["unrotated_mse"])

        with self.assertRaises(ValueError):
            fwht(np.ones((2, 6), dtype=np.float64))
        with self.assertRaises(ValueError):
            apply_randomized_hadamard(np.ones((2, 4)), np.array([1.0, 2.0, -1.0, 1.0]))
        with self.assertRaises(ValueError):
            rmsnorm(np.ones((2, 4)), np.ones((3,)))
        with self.assertRaises(ValueError):
            quantize_symmetric_int(np.ones((2, 4)), bits=1)
        with self.assertRaises(TypeError):
            quantize_symmetric_int(np.ones((2, 4)), bits=True)
        with self.assertRaises(ValueError):
            evaluate_online_rotation_vs_smoothquant(
                np.ones((2, 4)), np.ones((4, 2)), np.ones((4,)), bits_list=()
            )
        with self.assertRaises(ValueError):
            evaluate_hadamard_rotation(
                h_raw, norm_gamma, weight, signs, config=RotationConfig(bits_list=())
            )


class CliExportTests(unittest.TestCase):
    """Verify run_answers.py exports valid JSON, blocks symlinks, no overwrite."""

    def test_cli_export_schema_no_overwrite_and_symlink_rejection(self) -> None:
        script = Path(__file__).resolve().parent / "run_answers.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "run_out"
            proc1 = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())

            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("hand_worked_4ch", data)
            self.assertIn("synthetic_experiments", data)
            sq8 = data["synthetic_experiments"][
                "scenario_a_systematic_channel_outliers"
            ]["smoothquant_w8a8_sweep"]
            self.assertEqual(sq8["bits"], 8)
            self.assertIn("naive_mse", sq8)
            self.assertIn("quant_mse", sq8["per_alpha"][0])

            # Second run targeting same directory must fail cleanly without traceback
            proc2 = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 1)
            self.assertNotIn("Traceback", proc2.stderr)
            self.assertIn("Refusing to overwrite", proc2.stderr)

            # Symlinked --output-dir must be rejected cleanly
            sym_dir = Path(tmpdir) / "sym_out"
            sym_dir.symlink_to(out_dir)
            proc3 = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(sym_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc3.returncode, 1)
            self.assertIn("Refusing symlinked", proc3.stderr)


if __name__ == "__main__":
    unittest.main()
