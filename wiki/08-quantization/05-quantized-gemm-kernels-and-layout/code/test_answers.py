"""Unit tests for Section 08.05 (quantized GEMM bit layout, FP16 trick & Roofline)."""

from __future__ import annotations

import contextlib
import io
import math
import struct
import tempfile
import unittest
from pathlib import Path

import torch

import answers
import exercises
import run_answers


class StarterStubTests(unittest.TestCase):
    """Verify starter contracts exist and raise NotImplementedError."""

    def test_starter_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            exercises.pack_int4_uint32([0] * 8)
        with self.assertRaises(NotImplementedError):
            exercises.unpack_int4_uint32(0)
        with self.assertRaises(NotImplementedError):
            exercises.decode_ieee754_fp16_bits(0x6400)
        with self.assertRaises(NotImplementedError):
            exercises.dequant_nibble_fp16_trick(5)
        with self.assertRaises(NotImplementedError):
            exercises.dequant_interleaved_uint32_fp16(0)
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_gemm_schemes(
                exercises.GemmWorkload(m=1, n=4096, k=4096),
                exercises.HardwareSpec("test", 3350.0, 989.0, 1979.0),
            )
        with self.assertRaises(NotImplementedError):
            exercises.find_crossover_batch_sizes(
                4096,
                4096,
                exercises.HardwareSpec("test", 3350.0, 989.0, 1979.0),
            )


class Exercise1BitPackingAndDequantTests(unittest.TestCase):
    """Verify sequential/interleaved 8xINT4 packing and IEEE-754 FP16 trick."""

    def test_pack_unpack_roundtrip_sequential_and_interleaved(self) -> None:
        sample = [0, 1, 2, 3, 4, 5, 6, 7]
        seq_word = answers.pack_int4_uint32(sample, interleaved=False)
        self.assertEqual(seq_word, 0x76543210)
        self.assertEqual(
            answers.unpack_int4_uint32(seq_word, interleaved=False), tuple(sample)
        )

        ilv_word = answers.pack_int4_uint32(sample, interleaved=True)
        # Nibble order [0, 2, 4, 6, 1, 3, 5, 7] -> low16=0x6420, high16=0x7531
        self.assertEqual(ilv_word, 0x75316420)
        self.assertEqual(
            answers.unpack_int4_uint32(ilv_word, interleaved=True), tuple(sample)
        )

    def test_interleaved_undo_order_matches_vllm_awq_marlin_repack(self) -> None:
        for idx, packed_src in enumerate(answers.INTERLEAVE_PACK_ORDER):
            self.assertEqual(answers.INTERLEAVE_UNDO_ORDER[packed_src], idx)

    def test_decode_ieee754_fp16_bits_matches_torch_and_struct(self) -> None:
        special_bits = [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # smallest positive subnormal (2^-24)
            0x03FF,  # largest subnormal
            0x0400,  # smallest positive normal (2^-14)
            0x2C00,  # 1/16 = 0.0625
            0x3C00,  # 1.0
            0x6400,  # 1024.0
            0x6408,  # 1032.0
            0x640F,  # 1039.0
            0xD400,  # -64.0
            0xD480,  # -72.0
            0x7BFF,  # max finite FP16 = 65504.0
            0x7C00,  # +inf
            0xFC00,  # -inf
            0x7E00,  # canonical NaN
        ]
        for bits in special_bits:
            decoded = answers.decode_ieee754_fp16_bits(bits)
            ref = struct.unpack("<e", struct.pack("<H", bits))[0]
            if math.isnan(ref):
                self.assertTrue(math.isnan(decoded))
            elif math.isinf(ref):
                self.assertEqual(decoded, ref)
            else:
                self.assertEqual(decoded, ref)
                self.assertEqual(math.copysign(1.0, decoded), math.copysign(1.0, ref))
                t_val = (
                    torch.tensor([bits], dtype=torch.uint16).view(torch.float16).item()
                )
                self.assertEqual(decoded, t_val)

    def test_round_to_fp16_overflow_and_boundary(self) -> None:
        self.assertEqual(answers._round_to_fp16(65520.0), math.inf)
        self.assertEqual(answers._round_to_fp16(-65520.0), -math.inf)
        self.assertEqual(answers._round_to_fp16(65519.0), 65504.0)
        self.assertEqual(
            answers._round_to_fp16(65520.0),
            torch.tensor([65520.0], dtype=torch.float16).item(),
        )
        self.assertEqual(
            answers._round_to_fp16(65519.0),
            torch.tensor([65519.0], dtype=torch.float16).item(),
        )

    def test_single_nibble_fp16_trick_exact_for_all_16_values(self) -> None:
        for q in range(16):
            raw_u4, val_u4 = answers.dequant_nibble_fp16_trick(q, signed_k_u4b8=False)
            self.assertEqual(raw_u4, 0x6400 | q)
            torch_injected = torch.tensor([raw_u4], dtype=torch.uint16).view(
                torch.float16
            )
            torch_expected_u4 = (
                torch_injected - torch.tensor(1024.0, dtype=torch.float16)
            ).item()
            self.assertEqual(val_u4, float(q))
            self.assertEqual(val_u4, torch_expected_u4)

            raw_s4, val_s4 = answers.dequant_nibble_fp16_trick(q, signed_k_u4b8=True)
            self.assertEqual(raw_s4, 0x6400 | q)
            torch_expected_s4 = (
                torch_injected - torch.tensor(1032.0, dtype=torch.float16)
            ).item()
            self.assertEqual(val_s4, float(q - 8))
            self.assertEqual(val_s4, torch_expected_s4)

    def test_dequant_interleaved_uint32_exact_against_torch_fp16(self) -> None:
        test_vectors = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14, 15],
            [15, 0, 14, 1, 13, 2, 12, 3],
            [7, 8, 7, 8, 0, 15, 1, 14],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [15, 15, 15, 15, 15, 15, 15, 15],
        ]
        for q in range(16):
            test_vectors.append([(q + i) % 16 for i in range(8)])

        for vec in test_vectors:
            packed = answers.pack_int4_uint32(vec, interleaved=True)
            out_u4 = answers.dequant_interleaved_uint32_fp16(
                packed, signed_k_u4b8=False
            )
            ref_u4 = tuple(torch.tensor(vec, dtype=torch.float16).tolist())
            self.assertEqual(out_u4, ref_u4)

            out_s4 = answers.dequant_interleaved_uint32_fp16(packed, signed_k_u4b8=True)
            ref_s4 = tuple((torch.tensor(vec, dtype=torch.float16) - 8.0).tolist())
            self.assertEqual(out_s4, ref_s4)

    def test_lop3_b32_matches_bitwise_formulas(self) -> None:
        a, b, c = 0x75316420, 0x000F000F, 0x64006400
        self.assertEqual(
            answers.lop3_b32(a, b, c, answers.LOP3_LUT_A_AND_B_OR_C),
            (a & b) | c,
        )
        self.assertEqual(
            answers.lop3_b32(a, 0x00F000F0, c, answers.LOP3_LUT_A_AND_B_OR_C),
            (a & 0x00F000F0) | c,
        )
        # Non-0xEA PTX truth tables: AND3, OR3, XOR3, and ternary mux (a?b:c)
        self.assertEqual(answers.lop3_b32(a, b, c, 0x80), a & b & c)
        self.assertEqual(answers.lop3_b32(a, b, c, 0xFE), a | b | c)
        self.assertEqual(answers.lop3_b32(a, b, c, 0x96), a ^ b ^ c)
        self.assertEqual(
            answers.lop3_b32(a, b, c, 0xCA),
            (a & b) | ((~a & 0xFFFFFFFF) & c),
        )

    def test_marlin_16x64_tile_repack_and_fused_matmul_matches_torch(self) -> None:
        gen = torch.Generator().manual_seed(20261202)
        q_grid = torch.randint(0, 16, (16, 64), generator=gen, dtype=torch.int64)
        scales = torch.rand(64, generator=gen, dtype=torch.float16) * 0.25 + 0.05
        act = torch.randn(4, 16, generator=gen, dtype=torch.float16) * 0.5

        repacked = answers.repack_marlin_tile_16x64(q_grid.tolist())
        self.assertEqual(len(repacked), 128)

        for signed_k_u4b8, bias in ((True, 8.0), (False, 0.0)):
            sim_out = answers.simulate_marlin_tile_matmul_16x64(
                act.tolist(),
                repacked,
                scales.tolist(),
                signed_k_u4b8=signed_k_u4b8,
            )
            w_deq = (q_grid.to(torch.float16) - bias) * scales.unsqueeze(0)
            ref_out = torch.matmul(act.to(torch.float32), w_deq.to(torch.float32))
            sim_tensor = torch.tensor(sim_out, dtype=torch.float32)
            self.assertTrue(torch.allclose(sim_tensor, ref_out, atol=1e-5, rtol=1e-5))

    def test_marlin_matmul_rounds_non_fp16_python_scales_and_rejects_bad_inputs(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(77)
        q_grid = torch.randint(0, 16, (16, 64), generator=gen, dtype=torch.int64)
        repacked = answers.repack_marlin_tile_16x64(q_grid.tolist())
        # Non-exact FP16 Python floats (e.g., 1/3, 0.1 + 0.00123456 * c)
        raw_scales = [0.1 + (c + 1) / 300.0 for c in range(64)]
        raw_act = [
            [(r + 1) / 7.0 - (c + 1) / 13.0 for c in range(16)] for r in range(2)
        ]

        sim_out = answers.simulate_marlin_tile_matmul_16x64(
            raw_act, repacked, raw_scales, signed_k_u4b8=False
        )
        t_scales = torch.tensor(raw_scales, dtype=torch.float16)
        t_act = torch.tensor(raw_act, dtype=torch.float16)
        w_deq = q_grid.to(torch.float16) * t_scales.unsqueeze(0)
        ref_out = torch.matmul(t_act.to(torch.float32), w_deq.to(torch.float32))
        self.assertTrue(
            torch.allclose(
                torch.tensor(sim_out, dtype=torch.float32),
                ref_out,
                atol=1e-5,
                rtol=1e-5,
            )
        )

        # Reject bool and non-finite inputs
        bad_scales_bool = [True] + [0.1] * 63
        with self.assertRaises(TypeError):
            answers.simulate_marlin_tile_matmul_16x64(
                raw_act, repacked, bad_scales_bool
            )
        bad_scales_nan = [math.nan] + [0.1] * 63
        with self.assertRaises(ValueError):
            answers.simulate_marlin_tile_matmul_16x64(raw_act, repacked, bad_scales_nan)
        bad_act_inf = [[math.inf] + [0.0] * 15]
        with self.assertRaises(ValueError):
            answers.simulate_marlin_tile_matmul_16x64(bad_act_inf, repacked, raw_scales)

    def test_exercise1_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            answers.pack_int4_uint32([0] * 7)
        with self.assertRaises(ValueError):
            answers.pack_int4_uint32([0, 1, 2, 3, 4, 5, 6, 16])
        with self.assertRaises(ValueError):
            answers.pack_int4_uint32([-1, 0, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(TypeError):
            answers.pack_int4_uint32([True, 0, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            answers.unpack_int4_uint32(-1)
        with self.assertRaises(ValueError):
            answers.unpack_int4_uint32(1 << 32)
        with self.assertRaises(ValueError):
            answers.dequant_nibble_fp16_trick(16)
        with self.assertRaises(ValueError):
            answers.decode_ieee754_fp16_bits(0x10000)


class Exercise2HbmAndRooflineComparatorTests(unittest.TestCase):
    """Verify HBM byte ledger, naive trap, and batch-size crossover behavior."""

    def test_4096x4096_m1_exact_hbm_ledger(self) -> None:
        wl = answers.GemmWorkload(
            m=1, n=4096, k=4096, group_size=128, has_zero_point=False
        )
        res = answers.evaluate_gemm_schemes(wl, answers.H100_SXM5_SPEC)

        self.assertEqual(res["fp16_baseline"].hbm_bytes, 33_554_432 + 16_384)
        self.assertAlmostEqual(res["fp16_baseline"].hbm_mib, 32.015625, places=6)

        self.assertEqual(res["fused_w4a16"].hbm_bytes, 8_388_608 + 262_144 + 16_384)
        self.assertAlmostEqual(res["fused_w4a16"].hbm_mib, 8.265625, places=6)

        self.assertEqual(
            res["naive_two_kernel_w4a16"].hbm_bytes,
            8_388_608 + 262_144 + 33_554_432 + 33_554_432 + 16_384,
        )
        self.assertAlmostEqual(
            res["naive_two_kernel_w4a16"].hbm_mib, 72.265625, places=6
        )

        naive_slowdown = (
            res["naive_two_kernel_w4a16"].total_time_us
            / res["fp16_baseline"].total_time_us
        )
        self.assertGreater(naive_slowdown, 2.2)

        fused_speedup = (
            res["fp16_baseline"].total_time_us / res["fused_w4a16"].total_time_us
        )
        self.assertAlmostEqual(fused_speedup, 32.015625 / 8.265625, places=4)
        self.assertLess(res["fused_w4a16"].total_time_us, res["fp8_w8a8"].total_time_us)

    def test_group_size_32_per_channel_and_zero_point_bytes(self) -> None:
        wl_g32 = answers.GemmWorkload(
            m=1, n=4096, k=4096, group_size=32, has_zero_point=False
        )
        res_g32 = answers.evaluate_gemm_schemes(wl_g32, answers.H100_SXM5_SPEC)
        self.assertAlmostEqual(res_g32["fused_w4a16"].hbm_mib, 9.015625, places=6)
        self.assertAlmostEqual(
            res_g32["naive_two_kernel_w4a16"].hbm_mib, 73.015625, places=6
        )

        # Per-channel (group_size=-1): 1 * 4096 * 2 B = 8,192 B scales
        wl_pc = answers.GemmWorkload(
            m=1, n=4096, k=4096, group_size=-1, has_zero_point=False
        )
        res_pc = answers.evaluate_gemm_schemes(wl_pc, answers.H100_SXM5_SPEC)
        self.assertEqual(res_pc["fused_w4a16"].hbm_bytes, 8_388_608 + 8_192 + 16_384)

        # Asymmetric with 4-bit packed zero-points (G=128): + 32*4096/2 = 65,536 B
        wl_zp4 = answers.GemmWorkload(
            m=1, n=4096, k=4096, group_size=128, has_zero_point=True, zp_bits=4
        )
        res_zp4 = answers.evaluate_gemm_schemes(wl_zp4, answers.H100_SXM5_SPEC)
        self.assertEqual(
            res_zp4["fused_w4a16"].hbm_bytes, 8_388_608 + 262_144 + 65_536 + 16_384
        )

        # Asymmetric with FP16 zero-points (G=128): + 32*4096*2 = 262,144 B
        wl_zp16 = answers.GemmWorkload(
            m=1, n=4096, k=4096, group_size=128, has_zero_point=True, zp_bits=16
        )
        res_zp16 = answers.evaluate_gemm_schemes(wl_zp16, answers.H100_SXM5_SPEC)
        self.assertEqual(
            res_zp16["fused_w4a16"].hbm_bytes, 8_388_608 + 262_144 + 262_144 + 16_384
        )

    def test_unhidden_dequant_never_double_counts_serial_bound(self) -> None:
        wl = answers.GemmWorkload(m=1, n=4096, k=4096, group_size=128)
        for unhidden in (0.0, 0.25, 0.5, 1.0):
            dq = answers.DequantOverheadSpec(
                tile_m=64,
                dequant_throughput_gweights_s=12000.0,
                unhidden_dequant_fraction=unhidden,
                tc_efficiency_ratio=0.90,
            )
            res = answers.evaluate_gemm_schemes(wl, answers.H100_SXM5_SPEC, dq)
            fused_mma_us = res["fp16_baseline"].compute_time_us / dq.tc_efficiency_ratio
            deq_work_us = (4096 * 4096 / (dq.dequant_throughput_gweights_s * 1e9)) * 1e6
            self.assertLessEqual(
                res["fused_w4a16"].compute_time_us,
                fused_mma_us + deq_work_us + 1e-12,
            )
            if unhidden == 1.0:
                self.assertAlmostEqual(
                    res["fused_w4a16"].compute_time_us,
                    fused_mma_us + deq_work_us,
                    places=9,
                )

    def test_non_fp8_spec_allows_small_int4_shape_not_divisible_by_fp8_block(
        self,
    ) -> None:
        wl_small = answers.GemmWorkload(m=4, n=64, k=64, group_size=32)
        res_a100 = answers.evaluate_gemm_schemes(wl_small, answers.A100_SXM4_SPEC)
        self.assertNotIn("fp8_w8a8", res_a100)
        self.assertIn("fused_w4a16", res_a100)
        with self.assertRaises(ValueError):
            answers.evaluate_gemm_schemes(wl_small, answers.H100_SXM5_SPEC)

    def test_batch_size_crossovers_on_h100_and_a100(self) -> None:
        h100_x = answers.find_crossover_batch_sizes(
            4096,
            4096,
            answers.H100_SXM5_SPEC,
            answers.DequantOverheadSpec(),
            max_m=512,
        )
        m_compute = h100_x["fused_compute_bound_from_m"]
        m_fp8 = h100_x["fp8_overtakes_fused_w4a16_at_m"]
        m_fp16 = h100_x["fp16_overtakes_fused_w4a16_at_m"]
        if m_compute is None or m_fp8 is None or m_fp16 is None:
            self.fail(f"Expected all three H100 crossovers, got {h100_x}")
        self.assertEqual((m_compute, m_fp8, m_fp16), (65, 127, 257))

        ideal = answers.DequantOverheadSpec(
            tile_m=64,
            dequant_throughput_gweights_s=1e9,
            unhidden_dequant_fraction=0.0,
            tc_efficiency_ratio=1.0,
        )
        h100_ideal = answers.find_crossover_batch_sizes(
            4096, 4096, answers.H100_SXM5_SPEC, ideal, max_m=512
        )
        self.assertIsNone(h100_ideal["fp16_overtakes_fused_w4a16_at_m"])
        self.assertEqual(h100_ideal["fp8_overtakes_fused_w4a16_at_m"], 166)

        a100_deq = answers.DequantOverheadSpec(dequant_throughput_gweights_s=8000.0)
        a100_m16 = answers.evaluate_gemm_schemes(
            answers.GemmWorkload(m=16, n=4096, k=4096, group_size=128),
            answers.A100_SXM4_SPEC,
            a100_deq,
        )
        self.assertEqual(a100_m16["fused_w4a16"].bottleneck, "memory_bound")
        self.assertGreater(
            a100_m16["fp16_baseline"].total_time_us
            / a100_m16["fused_w4a16"].total_time_us,
            3.7,
        )
        a100_x = answers.find_crossover_batch_sizes(
            4096, 4096, answers.A100_SXM4_SPEC, a100_deq, max_m=512
        )
        self.assertIsNone(a100_x["fp8_overtakes_fused_w4a16_at_m"])
        self.assertEqual(
            (
                a100_x["fused_compute_bound_from_m"],
                a100_x["fp16_overtakes_fused_w4a16_at_m"],
            ),
            (34, 134),
        )

    def test_workload_and_spec_validation(self) -> None:
        with self.assertRaises(ValueError):
            answers.GemmWorkload(m=0, n=4096, k=4096)
        with self.assertRaises(ValueError):
            answers.GemmWorkload(m=1, n=4096, k=100, group_size=128)
        with self.assertRaises(ValueError):
            answers.GemmWorkload(m=1, n=4096, k=4096, zp_bits=8)
        with self.assertRaises(ValueError):
            answers.DequantOverheadSpec(tile_m=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            answers.DequantOverheadSpec(tc_efficiency_ratio=0.0)
        with self.assertRaises(ValueError):
            answers.DequantOverheadSpec(unhidden_dequant_fraction=1.5)
        with self.assertRaises(ValueError):
            answers.HardwareSpec(
                name="", hbm_bandwidth_gb_s=1000.0, fp16_peak_tflops=100.0
            )


class RunAnswersCliTests(unittest.TestCase):
    """Verify run_answers.py writes fresh JSON once and refuses overwrite or symlink."""

    def test_run_answers_refuses_overwrite_and_symlink_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                run_answers.main(["--output-dir", str(out_dir)])
            results_file = out_dir / "results.json"
            self.assertTrue(results_file.is_file())
            original = results_file.read_text(encoding="utf-8")

            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(FileExistsError),
            ):
                run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(results_file.read_text(encoding="utf-8"), original)

            link_dir = Path(tmp) / "link_out"
            link_dir.symlink_to(out_dir)
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(ValueError),
            ):
                run_answers.main(["--output-dir", str(link_dir)])


if __name__ == "__main__":
    unittest.main()
