"""Unit tests verifying Section 08.04 FP8 bit-level codecs and scaling simulations.

All checks use unittest assertions (not ``assert`` statements), so they remain
fully active under ``python -O``.
"""

from __future__ import annotations

import math
import struct
import unittest

import torch

from answers import (
    E4M3FN_SPEC,
    E5M2_SPEC,
    FP8_E4M3_MAX,
    DelayedScalingState,
    blockwise_fp8_gemm_cpu,
    build_synthetic_spike_workload,
    compare_fp8_int8_point_errors,
    decode_fp8_byte,
    encode_fp8_byte,
    quantize_weight_blockwise,
    quantize_weight_per_tensor,
    round_dequant_scale_pow2_ceil,
    simulate_accumulation_promotion,
    simulate_fp8_scaling_sequence,
)
from exercises import (
    decode_fp8_byte as stub_decode,
)
from exercises import (
    encode_fp8_byte as stub_encode,
)
from exercises import (
    simulate_fp8_scaling_sequence as stub_simulate,
)


class Exercise1CodecTests(unittest.TestCase):
    """Exhaustive cross-checks of pure-Python E4M3FN and E5M2 against PyTorch CPU."""

    def test_decode_all_256_bytes_matches_pytorch(self) -> None:
        raw = torch.arange(256, dtype=torch.uint8)
        for fmt, torch_dt in (
            ("e4m3fn", torch.float8_e4m3fn),
            ("e5m2", torch.float8_e5m2),
        ):
            torch_vals = raw.view(torch_dt).to(torch.float32)
            for byte_val in range(256):
                got = decode_fp8_byte(byte_val, fmt)
                expected = float(torch_vals[byte_val].item())
                if math.isnan(expected):
                    self.assertTrue(
                        math.isnan(got),
                        f"{fmt} byte 0x{byte_val:02x}: expected NaN, got {got}",
                    )
                    got_sign = (
                        struct.unpack(">Q", struct.pack(">d", got))[0] >> 63
                    ) & 1
                    self.assertEqual(got_sign, (byte_val >> 7) & 1)
                elif math.isinf(expected):
                    self.assertEqual(got, expected, f"{fmt} byte 0x{byte_val:02x}")
                else:
                    self.assertEqual(got, expected, f"{fmt} byte 0x{byte_val:02x}")
                    self.assertEqual(
                        math.copysign(1.0, got),
                        math.copysign(1.0, expected),
                        f"{fmt} byte 0x{byte_val:02x} zero sign mismatch",
                    )

    def test_format_extremes_and_special_counts(self) -> None:
        e4_vals = [decode_fp8_byte(b, "e4m3fn") for b in range(256)]
        e5_vals = [decode_fp8_byte(b, "e5m2") for b in range(256)]

        self.assertEqual(sum(math.isnan(v) for v in e4_vals), 2)
        self.assertEqual(sum(math.isinf(v) for v in e4_vals), 0)
        self.assertEqual(
            max(v for v in e4_vals if math.isfinite(v)), E4M3FN_SPEC.max_finite
        )
        self.assertEqual(
            min(v for v in e4_vals if math.isfinite(v) and v > 0.0),
            E4M3FN_SPEC.min_subnormal,
        )

        self.assertEqual(sum(math.isnan(v) for v in e5_vals), 6)
        self.assertEqual(sum(math.isinf(v) for v in e5_vals), 2)
        self.assertEqual(
            max(v for v in e5_vals if math.isfinite(v)), E5M2_SPEC.max_finite
        )
        self.assertEqual(
            min(v for v in e5_vals if math.isfinite(v) and v > 0.0),
            E5M2_SPEC.min_subnormal,
        )

    def test_encode_matches_pytorch_boundaries_midpoints_and_random_f32(self) -> None:
        boundary_points = [
            0.0,
            -0.0,
            2.0**-18,
            2.0**-17,
            3.0 * 2.0**-17,
            5.0 * 2.0**-17,
            2.0**-16,
            2.0**-14,
            2.0**-10,
            3.0 * 2.0**-10,
            5.0 * 2.0**-10,
            7.0 * 2.0**-10,
            15.0 * 2.0**-10,
            2.0**-9,
            2.0**-6,
            0.05,
            1.0 + 2.0**-4,
            1.0 + 3.0 * 2.0**-4,
            1.5,
            240.0,
            256.0,
            400.0,
            432.0,
            448.0,
            464.0,
            480.0,
            57344.0,
            60000.0,
            61439.5,
            61440.0,
            65536.0,
            1e30,
            math.inf,
            -math.inf,
        ]
        signed_nans = [
            struct.unpack(">f", struct.pack(">I", 0x7FC00000))[0],
            struct.unpack(">f", struct.pack(">I", 0xFFC00000))[0],
        ]
        neg_finite = [-v for v in boundary_points if math.isfinite(v)]
        all_points = boundary_points + neg_finite + signed_nans

        gen = torch.Generator().manual_seed(42)
        exps = torch.empty(1000).uniform_(-20.0, 18.0, generator=gen)
        signs = torch.where(torch.rand(1000, generator=gen) < 0.5, -1.0, 1.0)
        rand_f32 = (signs * torch.exp2(exps)).to(torch.float32)

        probe_tensor = torch.cat(
            [torch.tensor(all_points, dtype=torch.float32), rand_f32],
            dim=0,
        )

        for fmt, torch_dt in (
            ("e4m3fn", torch.float8_e4m3fn),
            ("e5m2", torch.float8_e5m2),
        ):
            expected_bytes = probe_tensor.to(torch_dt).view(torch.uint8).tolist()
            for idx, val_t in enumerate(probe_tensor):
                got_byte = encode_fp8_byte(float(val_t.item()), fmt)
                self.assertEqual(
                    got_byte,
                    expected_bytes[idx],
                    f"{fmt} encode mismatch at idx={idx}, val={val_t.item()!r}: "
                    f"got 0x{got_byte:02x}, expected 0x{expected_bytes[idx]:02x}",
                )

    def test_point_comparison_int8_vs_fp8(self) -> None:
        rows = compare_fp8_int8_point_errors((0.05, 1.5, 400.0), int8_amax=400.0)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["int8_q"], 0)
        self.assertAlmostEqual(float(rows[0]["int8_rel_err"]), 1.0, places=6)
        self.assertAlmostEqual(float(rows[0]["e4m3_val"]), 0.05078125, places=8)
        self.assertLess(float(rows[0]["e4m3_rel_err"]), 0.02)
        self.assertEqual(rows[2]["e4m3_val"], 384.0)
        self.assertEqual(rows[2]["int8_q"], 127)

    def test_input_validation_errors(self) -> None:
        for bad_byte in (-1, 256, 999):
            with self.assertRaises(ValueError):
                decode_fp8_byte(bad_byte, "e4m3fn")
        with self.assertRaises(TypeError):
            decode_fp8_byte(True, "e4m3fn")
        with self.assertRaises(TypeError):
            encode_fp8_byte(False, "e4m3fn")
        with self.assertRaises(ValueError):
            decode_fp8_byte(0, "e3m4")
        with self.assertRaises(ValueError):
            encode_fp8_byte(1.0, "fp16")


class Exercise2ScalingTests(unittest.TestCase):
    """Verify Delayed, Dynamic Per-Token, and Blockwise FP8 GEMM properties."""

    def test_delayed_state_margin_and_history_modes(self) -> None:
        s0 = DelayedScalingState.initialize(
            10.0, history_len=3, margin=2, amax_algo="max"
        )
        # scaled_max = 448 * 2^-2 = 112 => dequant_scale = 10 / 112
        self.assertAlmostEqual(s0.dequant_scale, 10.0 / 112.0, places=10)
        s1 = s0.update(100.0)
        self.assertAlmostEqual(s1.dequant_scale, 100.0 / 112.0, places=10)
        s2 = s1.update(10.0)
        self.assertAlmostEqual(s2.dequant_scale, 100.0 / 112.0, places=10)
        s3 = s2.update(10.0)
        self.assertAlmostEqual(s3.dequant_scale, 100.0 / 112.0, places=10)
        s4 = s3.update(10.0)
        self.assertAlmostEqual(s4.dequant_scale, 10.0 / 112.0, places=10)

        r0 = DelayedScalingState.initialize(
            10.0, history_len=3, margin=0, amax_algo="most_recent"
        )
        r1 = r0.update(100.0)
        self.assertAlmostEqual(r1.dequant_scale, 100.0 / FP8_E4M3_MAX, places=10)
        r2 = r1.update(10.0)
        self.assertAlmostEqual(r2.dequant_scale, 10.0 / FP8_E4M3_MAX, places=10)

        z0 = DelayedScalingState.initialize(
            10.0, history_len=2, margin=0, amax_algo="most_recent"
        )
        z1 = z0.update(0.0)
        self.assertEqual(z1.dequant_scale, z0.dequant_scale)

    def test_blockwise_tile_gemm_matches_direct_dequant_identity(self) -> None:
        gen = torch.Generator().manual_seed(123)
        x = torch.randn((8, 256), generator=gen, dtype=torch.float32) * 3.0
        w = torch.randn((256, 256), generator=gen, dtype=torch.float32) * 0.2
        block_size = 128

        w_q, w_scales = quantize_weight_blockwise(w, block_size=block_size)
        x_blocks = x.view(8, 2, block_size)
        x_scales = torch.clamp(x_blocks.abs().amax(dim=2) / FP8_E4M3_MAX, min=1e-12)
        x_q = torch.clamp(
            x_blocks / x_scales.unsqueeze(2), -FP8_E4M3_MAX, FP8_E4M3_MAX
        ).to(torch.float8_e4m3fn)

        y_tiled = blockwise_fp8_gemm_cpu(
            x_q.reshape(8, 256), x_scales, w_q, w_scales, block_size=block_size
        )

        x_dequant = (x_q.to(torch.float32) * x_scales.unsqueeze(2)).reshape(8, 256)
        w_dequant = (
            w_q.view(2, block_size, 2, block_size).to(torch.float32)
            * w_scales.view(2, 1, 2, 1)
        ).reshape(256, 256)
        y_direct = x_dequant @ w_dequant.t()

        self.assertTrue(
            torch.allclose(y_tiled, y_direct, rtol=1e-5, atol=1e-5),
            f"Max abs diff: {(y_tiled - y_direct).abs().max().item()}",
        )

    def test_spike_and_outlier_strategy_ordering(self) -> None:
        acts, w = build_synthetic_spike_workload()
        delayed = simulate_fp8_scaling_sequence(
            acts, w, "delayed", history_len=4, margin=0, amax_algo="max"
        )
        delayed_m2 = simulate_fp8_scaling_sequence(
            acts, w, "delayed", history_len=4, margin=2, amax_algo="max"
        )
        delayed_recent = simulate_fp8_scaling_sequence(
            acts, w, "delayed", history_len=4, margin=0, amax_algo="most_recent"
        )
        delayed_pow2 = simulate_fp8_scaling_sequence(
            acts,
            w,
            "delayed",
            history_len=4,
            margin=0,
            amax_algo="max",
            power_of_2_scale=True,
        )
        dynamic = simulate_fp8_scaling_sequence(acts, w, "dynamic_per_token")
        blockwise = simulate_fp8_scaling_sequence(acts, w, "blockwise", block_size=128)
        blockwise_pow2 = simulate_fp8_scaling_sequence(
            acts, w, "blockwise", block_size=128, power_of_2_scale=True
        )

        # On spike step 3, delayed scaling clips while online paths do not.
        self.assertGreater(int(delayed[3]["clip_count"]), 0)
        self.assertLess(
            float(delayed_m2[3]["output_rel_l2_error"]),
            float(delayed[3]["output_rel_l2_error"]),
        )
        # Step 5: most_recent recovers scale faster than max history window.
        self.assertLess(
            float(delayed_recent[5]["max_dequant_scale"]),
            float(delayed[5]["max_dequant_scale"]),
        )
        # Delayed pow2 produces exact power-of-2 scales.
        for row in delayed_pow2:
            scale = float(row["max_dequant_scale"])
            self.assertAlmostEqual(math.log2(scale), round(math.log2(scale)), places=6)

        self.assertEqual(int(dynamic[3]["clip_count"]), 0)
        self.assertEqual(int(blockwise[3]["clip_count"]), 0)
        self.assertEqual(int(blockwise_pow2[3]["clip_count"]), 0)

        self.assertGreater(
            float(delayed[3]["output_rel_l2_error"]),
            float(dynamic[3]["output_rel_l2_error"]) * 5.0,
        )

        # Blockwise dramatically cuts cross-block underflow and lowers mean L2 error.
        total_uf_dyn = sum(int(r["underflow_count"]) for r in dynamic)
        total_uf_blk = sum(int(r["underflow_count"]) for r in blockwise)
        self.assertGreater(total_uf_dyn, 0)
        self.assertLess(total_uf_blk * 10, total_uf_dyn)

        mean_err_dyn = sum(float(r["output_rel_l2_error"]) for r in dynamic) / len(
            dynamic
        )
        mean_err_blk = sum(float(r["output_rel_l2_error"]) for r in blockwise) / len(
            blockwise
        )
        self.assertLess(mean_err_blk, mean_err_dyn)

    def test_pow2_scale_ceiling_and_nextafter_precision(self) -> None:
        base_exps = (-10, -1, 0, 1, 10)
        exact_pows = torch.tensor([2.0**k for k in base_exps], dtype=torch.float32)
        just_above = torch.nextafter(
            exact_pows, torch.full_like(exact_pows, float("inf"))
        )
        just_below = torch.nextafter(exact_pows, torch.zeros_like(exact_pows))

        # Exact 2^k stays unchanged; nextafter(2^k, +inf) climbs to 2^(k+1).
        self.assertTrue(
            torch.equal(round_dequant_scale_pow2_ceil(exact_pows), exact_pows)
        )
        self.assertTrue(
            torch.equal(round_dequant_scale_pow2_ceil(just_above), exact_pows * 2.0)
        )
        self.assertTrue(
            torch.equal(round_dequant_scale_pow2_ceil(just_below), exact_pows)
        )

        scales = torch.tensor(
            [1e-5, 0.03, 0.25, 0.2501, 1.7, 15.9], dtype=torch.float32
        )
        pow2 = round_dequant_scale_pow2_ceil(scales)
        self.assertTrue(bool((pow2 >= scales).all().item()))
        log2_vals = torch.log2(pow2)
        self.assertTrue(torch.allclose(log2_vals, torch.round(log2_vals), atol=1e-6))

        # Validate non-finite scale & bad eps rejection.
        with self.assertRaises(ValueError):
            round_dequant_scale_pow2_ceil(torch.tensor([float("nan")]))
        with self.assertRaises(ValueError):
            round_dequant_scale_pow2_ceil(torch.tensor([float("inf")]))
        with self.assertRaises(TypeError):
            round_dequant_scale_pow2_ceil(torch.tensor([1.0]), eps=True)
        with self.assertRaises(ValueError):
            round_dequant_scale_pow2_ceil(torch.tensor([1.0]), eps=0.0)

    def test_accumulation_promotion_and_validation(self) -> None:
        res = simulate_accumulation_promotion(k_dim=4096, promote_interval=128)
        self.assertGreater(
            float(res["continuous_narrow_rel_l2"]),
            float(res["promoted_every_128_rel_l2"]),
        )

        # Reject zero, negative, bool, non-multiple-of-32 promote_interval, bad k_dim.
        for bad_interval in (0, -32, 16, 48, 100):
            with self.assertRaises(ValueError):
                simulate_accumulation_promotion(
                    k_dim=4096, promote_interval=bad_interval
                )
        with self.assertRaises(TypeError):
            simulate_accumulation_promotion(k_dim=4096, promote_interval=True)
        with self.assertRaises(ValueError):
            simulate_accumulation_promotion(k_dim=300, promote_interval=128)
        with self.assertRaises(ValueError):
            simulate_accumulation_promotion(m_rows=0)
        with self.assertRaises(ValueError):
            simulate_accumulation_promotion(n_cols=-4)

    def test_scaling_validation_and_zero_tensor(self) -> None:
        w = torch.zeros((128, 128), dtype=torch.float32)
        x = torch.zeros((4, 128), dtype=torch.float32)
        for strat in ("delayed", "dynamic_per_token", "blockwise"):
            out = simulate_fp8_scaling_sequence([x], w, strat, block_size=128)
            self.assertEqual(out[0]["clip_count"], 0)
            self.assertEqual(out[0]["underflow_count"], 0)
            self.assertEqual(out[0]["output_rel_l2_error"], 0.0)
            # Raw unrounded float preserves tiny scales rather than rounding to 0.0.
            self.assertGreater(float(out[0]["max_dequant_scale"]), 0.0)

        with self.assertRaises(ValueError):
            simulate_fp8_scaling_sequence([], w, "delayed")
        with self.assertRaises(ValueError):
            simulate_fp8_scaling_sequence([x], w, "unknown")
        with self.assertRaises(ValueError):
            DelayedScalingState.initialize(1.0, history_len=0)
        with self.assertRaises(ValueError):
            DelayedScalingState.initialize(1.0, margin=-1)
        with self.assertRaises(ValueError):
            DelayedScalingState.initialize(1.0, margin=61)
        with self.assertRaises(ValueError):
            DelayedScalingState(amax_history=(1.0, -0.5), dequant_scale=1.0)
        with self.assertRaises(ValueError):
            DelayedScalingState.initialize(1.0, eps=0.0)
        with self.assertRaises(ValueError):
            quantize_weight_per_tensor(w, eps=-1.0)
        with self.assertRaises(ValueError):
            quantize_weight_blockwise(torch.ones((100, 128)), block_size=128)
        with self.assertRaises(ValueError):
            quantize_weight_blockwise(w, block_size=128, eps=0.0)
        with self.assertRaises(TypeError):
            blockwise_fp8_gemm_cpu(
                x, torch.ones((4, 1)), w, torch.ones((1, 1)), block_size=True
            )
        with self.assertRaises(ValueError):
            blockwise_fp8_gemm_cpu(
                x.unsqueeze(0),
                torch.ones((4, 1)),
                w,
                torch.ones((1, 1)),
                block_size=128,
            )
        with self.assertRaises(ValueError):
            build_synthetic_spike_workload(k_dim=128)
        with self.assertRaises(ValueError):
            build_synthetic_spike_workload(m_tokens=3)
        with self.assertRaises(ValueError):
            build_synthetic_spike_workload(num_steps=3)

    def test_starter_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            stub_decode(0, "e4m3fn")
        with self.assertRaises(NotImplementedError):
            stub_encode(1.0, "e4m3fn")
        with self.assertRaises(NotImplementedError):
            stub_simulate([torch.ones((4, 128))], torch.ones((128, 128)), "delayed")


if __name__ == "__main__":
    unittest.main()
