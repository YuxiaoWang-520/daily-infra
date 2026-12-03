"""Unit tests for Section 08.07 FP4 (NVFP4 / MXFP4) microscaling exercises."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from answers import (
    E8M0_NAN,
    apply_tiled_rht,
    compute_fp4_roofline_ledger,
    e2m1_quantize_dequantize,
    e8m0_to_fp32,
    hadamard_16x16,
    quantize_mxfp4_block32,
    quantize_nvfp4_block16,
    run_all_experiments,
    swizzle_scales_128x4,
    unswizzle_scales_128x4,
    vllm_swizzled_sf_byte_offset,
)
from exercises import (
    compute_fp4_roofline_ledger as starter_roofline,
)
from exercises import (
    e2m1_quantize_dequantize as starter_e2m1,
)
from exercises import (
    hadamard_16x16 as starter_rht,
)
from exercises import (
    quantize_mxfp4_block32 as starter_mxfp4,
)
from exercises import (
    quantize_nvfp4_block16 as starter_nvfp4,
)
from exercises import (
    swizzle_scales_128x4 as starter_swizzle,
)
from exercises import (
    unswizzle_scales_128x4 as starter_unswizzle,
)


class TestE2M1AndMicroscaling(unittest.TestCase):
    """Verify E2M1 encoding, MXFP4, NVFP4, RHT, SR, and 4over6 behavior."""

    def test_all_starter_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            starter_e2m1(torch.zeros(2, 4))
        with self.assertRaises(NotImplementedError):
            starter_mxfp4(torch.zeros(2, 32))
        with self.assertRaises(NotImplementedError):
            starter_nvfp4(torch.zeros(2, 16))
        with self.assertRaises(NotImplementedError):
            starter_rht()
        with self.assertRaises(NotImplementedError):
            starter_swizzle(torch.zeros(4, 4))
        with self.assertRaises(NotImplementedError):
            starter_unswizzle(torch.zeros(1, 1, 32, 4, 4), 4, 4)
        with self.assertRaises(NotImplementedError):
            starter_roofline(
                16, 4096, 4096, "nvfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
            )

    def test_e2m1_rtne_ties_and_saturation(self) -> None:
        x = torch.tensor(
            [
                [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 99.0],
                [-0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -99.0],
            ],
            dtype=torch.float32,
        )
        packed, deq = e2m1_quantize_dequantize(x)
        expected_pos = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0]
        self.assertEqual(packed.shape, (2, 4))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(deq[0].tolist(), expected_pos)
        self.assertEqual(deq[1].tolist(), [-v for v in expected_pos])

    def test_e2m1_nan_saturates_to_positive_max(self) -> None:
        x = torch.tensor(
            [[float("nan"), float("-inf"), float("inf"), 1.5]], dtype=torch.float32
        )
        _, deq = e2m1_quantize_dequantize(x)
        self.assertEqual(deq[0].tolist(), [6.0, -6.0, 6.0, 1.5])

    def test_mxfp4_e8m0_power_of_two_jump_vs_nvfp4(self) -> None:
        row = torch.linspace(-1.5, 1.5, 32, dtype=torch.float32)
        row[0] = 6.3
        row_2d = row.unsqueeze(0)
        mx = quantize_mxfp4_block32(row_2d, rounding_mode="round_up")
        nv = quantize_nvfp4_block16(row_2d, mode="standard")

        self.assertEqual(mx.packed.shape, (1, 16))
        self.assertEqual(mx.scales_e8m0.shape, (1, 1))
        # 6.3 / 6.0 = 1.05 -> ceil(log2(1.05)) = 1 -> scale = 2.0
        self.assertAlmostEqual(
            float(e8m0_to_fp32(mx.scales_e8m0).item()), 2.0, places=6
        )

        mx_err = float(torch.linalg.vector_norm(mx.dequantized - row_2d).item())
        nv_err = float(torch.linalg.vector_norm(nv.dequantized - row_2d).item())
        self.assertLess(nv_err, mx_err)

    def test_mxfp4_round_down_and_inf_maps_to_e8m0_nan(self) -> None:
        row = torch.full((1, 32), 7.5, dtype=torch.float32)
        mx_down = quantize_mxfp4_block32(row, rounding_mode="round_down")
        self.assertAlmostEqual(
            float(e8m0_to_fp32(mx_down.scales_e8m0).item()), 1.0, places=6
        )
        self.assertTrue(torch.allclose(mx_down.dequantized, torch.full_like(row, 6.0)))

        row_inf = torch.ones((1, 32), dtype=torch.float32)
        row_inf[0, 0] = float("inf")
        mx_inf = quantize_mxfp4_block32(row_inf, rounding_mode="round_up")
        self.assertEqual(int(mx_inf.scales_e8m0.item()), E8M0_NAN)
        self.assertTrue(torch.isnan(mx_inf.dequantized).all())

    def test_nvfp4_2d_weight_transpose_symmetry(self) -> None:
        torch.manual_seed(11)
        w = torch.randn(32, 32, dtype=torch.float32)
        w[0, :16] += 4.0
        q_1d = quantize_nvfp4_block16(w, use_2d=False)
        qt_1d = quantize_nvfp4_block16(w.T.contiguous(), use_2d=False)
        diff_1d = float(
            torch.linalg.vector_norm(q_1d.dequantized - qt_1d.dequantized.T).item()
        )
        self.assertGreater(diff_1d, 0.1)

        q_2d = quantize_nvfp4_block16(w, use_2d=True)
        qt_2d = quantize_nvfp4_block16(w.T.contiguous(), use_2d=True)
        diff_2d = float(
            torch.linalg.vector_norm(q_2d.dequantized - qt_2d.dequantized.T).item()
        )
        self.assertAlmostEqual(diff_2d, 0.0, places=6)

    def test_rht_orthogonality_and_wgrad_outlier_mitigation(self) -> None:
        h = hadamard_16x16(seed=7)
        self.assertTrue(torch.allclose(h @ h.T, torch.eye(16), atol=1e-6))

        torch.manual_seed(19)
        x_global = torch.randn(64, 64) * 0.1
        x_global[0, 0] = 60000.0
        qx_no = quantize_nvfp4_block16(x_global).dequantized
        x_global_rht = apply_tiled_rht(x_global, h)
        qx_rht = apply_tiled_rht(quantize_nvfp4_block16(x_global_rht).dequantized, h.T)
        self.assertLess(
            float(x_global_rht.abs().max().item()),
            float(x_global.abs().max().item()) * 0.3,
        )
        err_no = float(torch.linalg.vector_norm(qx_no[1:] - x_global[1:]).item())
        err_rht = float(torch.linalg.vector_norm(qx_rht[1:] - x_global[1:]).item())
        self.assertLess(err_rht, err_no * 0.7)

        x_blk = torch.randn(64, 64) * 0.5
        x_blk[:, ::16] = 20.0
        qx_blk_no = quantize_nvfp4_block16(x_blk).dequantized
        qx_blk_rht = apply_tiled_rht(
            quantize_nvfp4_block16(apply_tiled_rht(x_blk, h)).dequantized, h.T
        )
        mask = torch.ones_like(x_blk, dtype=torch.bool)
        mask[:, ::16] = False
        zeroed_no = float((qx_blk_no[mask] == 0.0).float().mean().item())
        zeroed_rht = float((qx_blk_rht[mask] == 0.0).float().mean().item())
        self.assertGreater(zeroed_no, 0.7)
        self.assertLess(zeroed_rht, 0.25)

    def test_stochastic_rounding_unbiased_across_all_step_intervals(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(101)
        for val in (0.12, 1.9, 3.8, 4.5):
            x = torch.full((1, 4000), val, dtype=torch.float32)
            rand_u8 = torch.randint(
                0, 256, x.shape, dtype=torch.int32, generator=gen
            ).to(torch.uint8)
            _, sr = e2m1_quantize_dequantize(
                x, stochastic_rounding=True, rand_u8=rand_u8
            )
            self.assertLess(abs(float(sr.mean().item()) - val), 0.05)

        _, rtne_sub = e2m1_quantize_dequantize(
            torch.full((1, 64), 0.12, dtype=torch.float32), stochastic_rounding=False
        )
        self.assertEqual(float(rtne_sub.mean().item()), 0.0)

    def test_4over6_mse_and_mae_reduce_error_on_near_maximal_blocks(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(55)
        x = torch.empty((32, 32), dtype=torch.float32).uniform_(3.8, 5.8, generator=gen)
        std = quantize_nvfp4_block16(x, mode="standard", scale_max=256.0)
        four_six_mse = quantize_nvfp4_block16(x, mode="4over6_mse", scale_max=256.0)
        four_six_mae = quantize_nvfp4_block16(x, mode="4over6_mae", scale_max=256.0)

        mse_std = float(((std.dequantized - x) ** 2).mean().item())
        mse_46 = float(((four_six_mse.dequantized - x) ** 2).mean().item())
        mae_std = float((std.dequantized - x).abs().mean().item())
        mae_46 = float((four_six_mae.dequantized - x).abs().mean().item())
        self.assertLess(mse_46, mse_std)
        self.assertLess(mae_46, mae_std)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            quantize_mxfp4_block32(torch.zeros(4, 16))
        with self.assertRaises(ValueError):
            quantize_mxfp4_block32(torch.zeros(4, 32), rounding_mode="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16(torch.zeros(8, 16), use_2d=True)
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16(torch.zeros(16, 16), mode="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16(torch.zeros(16, 16), mode="4over6_mse", use_2d=True)
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16(
                torch.zeros(16, 16), mode="4over6_mse", stochastic_rounding=True
            )
        with self.assertRaises(ValueError):
            quantize_nvfp4_block16(torch.zeros(16, 16), scale_max=500.0)
        with self.assertRaises(ValueError):
            e2m1_quantize_dequantize(
                torch.zeros(2, 4), stochastic_rounding=True, rand_u8=None
            )
        with self.assertRaises(ValueError):
            e2m1_quantize_dequantize(
                torch.zeros(2, 4),
                stochastic_rounding=True,
                rand_u8=torch.zeros((2, 2), dtype=torch.uint8),
            )


class TestSwizzleAndRoofline(unittest.TestCase):
    """Verify 128x4 scale swizzling, Blackwell Roofline ledger, and CLI runner."""

    def test_swizzle_matches_vllm_bitwise_and_roundtrips(self) -> None:
        rows, cols = 135, 7
        orig = torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols)
        sw = swizzle_scales_128x4(orig)
        self.assertEqual(sw.shape, (2, 2, 32, 4, 4))

        flat = sw.reshape(-1)
        num_k_tiles = (cols + 3) // 4
        for r in range(rows):
            for c in range(cols):
                off = vllm_swizzled_sf_byte_offset(r, c, num_k_tiles)
                self.assertEqual(int(flat[off].item()), int(orig[r, c].item()))

        restored = unswizzle_scales_128x4(sw, rows, cols)
        self.assertTrue(torch.equal(orig, restored))

    def test_swizzle_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            swizzle_scales_128x4(torch.zeros(4))
        with self.assertRaises(ValueError):
            unswizzle_scales_128x4(torch.zeros(1, 1, 16, 4, 4), 4, 4)
        with self.assertRaises(ValueError):
            unswizzle_scales_128x4(torch.zeros(1, 1, 32, 4, 4), 200, 4)

    def test_roofline_bitwidth_and_crossover(self) -> None:
        nv = compute_fp4_roofline_ledger(
            1, 4096, 4096, "nvfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
        )
        mx = compute_fp4_roofline_ledger(
            1, 4096, 4096, "mxfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
        )
        bf = compute_fp4_roofline_ledger(
            1, 4096, 4096, "bf16", peak_tflops=2250.0, hbm_bw_gb_s=8000.0
        )
        self.assertAlmostEqual(nv.effective_bits_per_elem, 4.5, places=6)
        self.assertAlmostEqual(mx.effective_bits_per_elem, 4.25, places=6)
        self.assertFalse(nv.is_compute_bound)
        self.assertGreater(nv.arithmetic_intensity, bf.arithmetic_intensity)
        self.assertGreater(nv.m_crossover, bf.m_crossover)

        large_nv = compute_fp4_roofline_ledger(
            2048, 4096, 4096, "nvfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
        )
        self.assertTrue(large_nv.is_compute_bound)

    def test_alignment_rejection_and_cli_runner(self) -> None:
        with self.assertRaises(ValueError):
            compute_fp4_roofline_ledger(
                16, 4096, 4080, "nvfp4", peak_tflops=9000.0, hbm_bw_gb_s=8000.0
            )
        with self.assertRaises(ValueError):
            compute_fp4_roofline_ledger(
                16, 4096, 4096, "nvfp4", peak_tflops=float("nan"), hbm_bw_gb_s=8000.0
            )
        results = run_all_experiments()
        self.assertEqual(results["exp2a_swizzle"]["vllm_triton_mismatches"], 0)
        self.assertTrue(results["exp2a_swizzle"]["roundtrip_exact"])
        self.assertAlmostEqual(
            results["exp1b_training_stability"]["weight_2d_w_vs_wt_rel_l2"],
            0.0,
            places=6,
        )
        self.assertTrue(math.isfinite(results["exp1c_4over6"]["four_over_six_mse"]))

        cli_path = Path(__file__).resolve().with_name("run_answers.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [sys.executable, str(cli_path), "--output-dir", tmpdir],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out_json = Path(tmpdir) / "results.json"
            self.assertTrue(out_json.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("exp2b_roofline", parsed)


if __name__ == "__main__":
    unittest.main()
