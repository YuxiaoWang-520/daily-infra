"""Unit tests for Section 11.01 CPU Triton simulation, JIT specialization, and CLI runner."""

from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import answers
import exercises
import run_answers

GRID_8X8_TOTAL = 64
SWIZZLE_8X8_G1_LOADS = 72
SWIZZLE_8X8_G4_LOADS = 48
SWIZZLE_9X9_G1_LOADS = 90
SWIZZLE_9X9_G3_LOADS = 54
EXPECTED_CTA_THREADS = 128
EXPECTED_COALESCED_CL = 16
EXPECTED_COMPILATIONS_DEFAULT = 4
EXPECTED_COMPILATIONS_TWO = 2
EXPECTED_REG_PART_WARP2_CTAS = 4
EXPECTED_REG_PART_WARP1_CTAS = 8


class TestPublicInterfaceParity(unittest.TestCase):
    """Ensure exercises.py and answers.py share dataclasses and expose identical signatures."""

    PUBLIC_FUNCS = (
        "compute_swizzled_pid",
        "analyze_l2_swizzle_waves",
        "simulate_triton_2d_matmul_programs",
        "map_blocked_layout_ownership",
        "evaluate_coalesced_transactions",
        "compute_jit_specialization_key",
        "count_jit_recompilations",
        "analyze_launch_geometry",
    )
    PUBLIC_CLASSES = (
        "BlockedLayoutConfig",
        "ThreadElementOwnership",
        "BlockedLayoutOwnership",
        "CoalescingMemorySpec",
        "CoalescingReport",
        "L2SwizzleAnalysis",
        "MatmulSimSpec",
        "MatmulSimulationResult",
        "KernelParamSpec",
        "TensorArg",
        "LaunchOptions",
        "SpecializationResult",
        "RecompilationTrace",
        "SMHardwareSpec",
        "LaunchGeometrySpec",
        "LaunchGeometryReport",
    )

    def test_function_signatures_and_docstrings_match(self) -> None:
        for name in self.PUBLIC_FUNCS:
            ex_fn = getattr(exercises, name)
            an_fn = getattr(answers, name)
            self.assertEqual(inspect.signature(ex_fn), inspect.signature(an_fn), name)
            self.assertEqual(inspect.getdoc(ex_fn), inspect.getdoc(an_fn), name)

    def test_shared_dataclasses_and_constants_identity(self) -> None:
        for name in self.PUBLIC_CLASSES:
            self.assertIs(getattr(exercises, name), getattr(answers, name), name)
        self.assertIs(exercises.A100_SM80, answers.A100_SM80)
        self.assertIs(exercises.H100_SM90, answers.H100_SM90)

        spec = exercises.MatmulSimSpec(2, 2, 2, 2, 1, 2, 1, 2, 2, 2)
        res = answers.simulate_triton_2d_matmul_programs([1.0] * 4, [1.0] * 4, spec)
        self.assertIsInstance(res, exercises.MatmulSimulationResult)

    def test_all_eight_starter_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            exercises.compute_swizzled_pid(0, 2, 2, 1)
        with self.assertRaises(NotImplementedError):
            exercises.analyze_l2_swizzle_waves(2, 2, 2, 1, 2)
        with self.assertRaises(NotImplementedError):
            exercises.simulate_triton_2d_matmul_programs(
                [1.0] * 4, [1.0] * 4, exercises.MatmulSimSpec(2, 2, 2, 2, 1, 2, 1, 2, 2, 2)
            )
        layout = exercises.BlockedLayoutConfig((1, 4), (8, 4), (4, 1))
        with self.assertRaises(NotImplementedError):
            exercises.map_blocked_layout_ownership((32, 16), layout)
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_coalesced_transactions(
                (32, 16), layout, exercises.CoalescingMemorySpec(16, 1, 4)
            )
        p = (exercises.KernelParamSpec("n", "int"),)
        with self.assertRaises(NotImplementedError):
            exercises.compute_jit_specialization_key(p, (16,))
        with self.assertRaises(NotImplementedError):
            exercises.count_jit_recompilations(p, ((16,),))
        with self.assertRaises(NotImplementedError):
            exercises.analyze_launch_geometry(
                exercises.LaunchGeometrySpec(128, 128, 64, 64, 4, 64, 0)
            )


class TestExercise1SwizzleAndMatmul(unittest.TestCase):
    """Verify Triton pid swizzling, 2D pointer/mask semantics, other values, and OOB detection."""

    def test_swizzled_pid_bijection_groups_and_tail(self) -> None:
        seen = [answers.compute_swizzled_pid(p, 8, 8, 4) for p in range(GRID_8X8_TOTAL)]
        self.assertEqual(len(set(seen)), GRID_8X8_TOTAL)
        self.assertEqual(seen[:8], [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1)])
        tail = [answers.compute_swizzled_pid(p, 5, 3, 4) for p in range(12, 15)]
        self.assertEqual(tail, [(4, 0), (4, 1), (4, 2)])

    def test_l2_swizzle_8x8_and_9x9_tutorial_exact_counts(self) -> None:
        w8_g1 = answers.analyze_l2_swizzle_waves(8, 8, 8, 1, 8)
        w8_g4 = answers.analyze_l2_swizzle_waves(8, 8, 8, 4, 8)
        w8_g8 = answers.analyze_l2_swizzle_waves(8, 8, 8, 8, 8)
        self.assertEqual(w8_g1.first_wave_unique_hbm_tile_loads, SWIZZLE_8X8_G1_LOADS)
        self.assertEqual(w8_g4.first_wave_unique_hbm_tile_loads, SWIZZLE_8X8_G4_LOADS)
        self.assertEqual(w8_g8.first_wave_unique_hbm_tile_loads, SWIZZLE_8X8_G1_LOADS)
        self.assertAlmostEqual(w8_g4.first_wave_l2_hit_rate, 0.625)

        w9_g1 = answers.analyze_l2_swizzle_waves(9, 9, 9, 1, 9)
        w9_g3 = answers.analyze_l2_swizzle_waves(9, 9, 9, 3, 9)
        self.assertEqual(w9_g1.first_wave_unique_hbm_tile_loads, SWIZZLE_9X9_G1_LOADS)
        self.assertEqual(w9_g3.first_wave_unique_hbm_tile_loads, SWIZZLE_9X9_G3_LOADS)

    def test_strided_masked_matmul_and_nonzero_other(self) -> None:
        spec = exercises.MatmulSimSpec(5, 6, 7, 10, 1, 1, 9, 4, 4, 4, group_size_m=2, wave_size=2)
        a_buf = [float((i * 3 + 1) % 7) for i in range(spec.m * spec.stride_am)]
        b_buf = [float((j * 5 + 2) % 6) for j in range(spec.n * spec.stride_bn)]
        res = answers.simulate_triton_2d_matmul_programs(a_buf, b_buf, spec)
        for r in range(spec.m):
            for c in range(spec.n):
                ref = sum(
                    a_buf[r * spec.stride_am + kk] * b_buf[kk + c * spec.stride_bn]
                    for kk in range(spec.k)
                )
                self.assertAlmostEqual(res.output[r][c], ref, places=9)

        # Non-zero other=2.0 intentionally injects masked K=1 lane into dot product: 1*1 + 2*2 = 5
        other_spec = exercises.MatmulSimSpec(1, 1, 1, 1, 1, 1, 1, 2, 2, 2, use_mask=True, other=2.0)
        res_other = answers.simulate_triton_2d_matmul_programs([1.0], [1.0], other_spec)
        self.assertAlmostEqual(res_other.output[0][0], 5.0)

    def test_unmasked_oob_read_and_unmasked_oob_store(self) -> None:
        # Tight buffer triggers OOB on read
        read_spec = exercises.MatmulSimSpec(5, 5, 5, 5, 1, 5, 1, 4, 4, 4, use_mask=False)
        with self.assertRaisesRegex(IndexError, "Unmasked OOB read"):
            answers.simulate_triton_2d_matmul_programs([1.0] * 25, [1.0] * 25, read_spec)

        # Oversized input buffers allow reads to succeed so unmasked store catches OOB
        store_spec = exercises.MatmulSimSpec(3, 3, 2, 4, 1, 4, 1, 4, 4, 2, use_mask=False)
        with self.assertRaisesRegex(IndexError, "Unmasked OOB store"):
            answers.simulate_triton_2d_matmul_programs([1.0] * 32, [1.0] * 32, store_spec)

    def test_matmul_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            answers.compute_swizzled_pid(GRID_8X8_TOTAL, 8, 8, 4)
        with self.assertRaises(TypeError):
            answers.compute_swizzled_pid(True, 8, 8, 4)
        bad_pow2 = exercises.MatmulSimSpec(2, 2, 2, 2, 1, 2, 1, 3, 2, 2)
        with self.assertRaises(ValueError):
            answers.simulate_triton_2d_matmul_programs([1.0] * 4, [1.0] * 4, bad_pow2)
        bad_other = exercises.MatmulSimSpec(2, 2, 2, 2, 1, 2, 1, 2, 2, 2, other=math.inf)
        with self.assertRaises(ValueError):
            answers.simulate_triton_2d_matmul_programs([1.0] * 4, [1.0] * 4, bad_other)
        bad_bool = exercises.MatmulSimSpec(2, 2, 2, 2, 1, 2, 1, 2, 2, 2, use_mask=cast(bool, 1))
        with self.assertRaises(TypeError):
            answers.simulate_triton_2d_matmul_programs([1.0] * 4, [1.0] * 4, bad_bool)


class TestExercise1BlockedLayoutAndCoalescing(unittest.TestCase):
    """Verify TTGIR #ttg.blocked ownership, order=(0,1), and coalescing across dtypes/strides."""

    def test_blocked_layout_ownership_row_major_and_col_major_order(self) -> None:
        cfg = exercises.BlockedLayoutConfig((1, 4), (8, 4), (4, 1), (1, 0))
        own = answers.map_blocked_layout_ownership((32, 16), cfg)
        self.assertEqual(own.threads_per_cta, EXPECTED_CTA_THREADS)
        self.assertEqual(own.thread_elements[0].elements, ((0, 0), (0, 1), (0, 2), (0, 3)))
        self.assertEqual(own.thread_elements[32].elements, ((8, 0), (8, 1), (8, 2), (8, 3)))

        # order=(0, 1): dim0 varies fastest within both repetitions and thread registers
        col_cfg = exercises.BlockedLayoutConfig((2, 2), (8, 4), (1, 1), (0, 1))
        col_own = answers.map_blocked_layout_ownership((32, 16), col_cfg)
        # Lane 0 traverses (r0, r1) and (rep0, rep1) with dim0 varying fastest
        expected_first_eight = (
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
            (16, 0),
            (17, 0),
            (16, 1),
            (17, 1),
        )
        self.assertEqual(col_own.thread_elements[0].elements[:8], expected_first_eight)

    def test_column_major_ldg128_and_multi_dtype_vectorization(self) -> None:
        # Regression test for Finding #1: column-major strides=(1, 16) with spt=(4, 2) -> LDG.128
        col_cfg = exercises.BlockedLayoutConfig((4, 2), (8, 4), (1, 1), (0, 1))
        col_rep = answers.evaluate_coalesced_transactions(
            (32, 8), col_cfg, exercises.CoalescingMemorySpec(1, 32, 4, 0)
        )
        self.assertEqual(col_rep.vector_width, 4)
        self.assertEqual(col_rep.load_instruction_name, "LDG.128")
        self.assertAlmostEqual(col_rep.cache_line_efficiency, 1.0)

        # base_byte_offset=8 on FP32 degrades LDG.128 to LDG.64 (vector_width=2)
        cfg_1_4 = exercises.BlockedLayoutConfig((1, 4), (8, 4), (4, 1), (1, 0))
        rep_64 = answers.evaluate_coalesced_transactions(
            (32, 16), cfg_1_4, exercises.CoalescingMemorySpec(16, 1, 4, 8)
        )
        self.assertEqual(rep_64.load_instruction_name, "LDG.64")

        # elem_bytes in {1, 2, 8, 16} all achieve LDG.128 with matching spt
        cases = (
            (1, (1, 16), (32, 64), 64),
            (2, (1, 8), (32, 32), 32),
            (8, (1, 2), (32, 8), 8),
            (16, (1, 1), (32, 4), 4),
        )
        for eb, spt, shape, r_stride in cases:
            cfg = exercises.BlockedLayoutConfig(spt, (8, 4), (4, 1), (1, 0))
            rep = answers.evaluate_coalesced_transactions(
                shape, cfg, exercises.CoalescingMemorySpec(r_stride, 1, eb, 0)
            )
            self.assertEqual(rep.load_instruction_name, "LDG.128", f"elem_bytes={eb}")
            self.assertAlmostEqual(rep.cache_line_efficiency, 1.0)

    def test_coalescing_aligned_vs_unaligned_and_validation(self) -> None:
        cfg_1_4 = exercises.BlockedLayoutConfig((1, 4), (8, 4), (4, 1), (1, 0))
        aligned = answers.evaluate_coalesced_transactions(
            (32, 16), cfg_1_4, exercises.CoalescingMemorySpec(16, 1, 4, 0)
        )
        unaligned = answers.evaluate_coalesced_transactions(
            (32, 16), cfg_1_4, exercises.CoalescingMemorySpec(16, 1, 4, 4)
        )
        self.assertEqual(aligned.total_cache_line_transactions, EXPECTED_COALESCED_CL)
        self.assertEqual(unaligned.load_instruction_name, "LDG.32")

        # Strict bool rejection on order=(True, False)
        bool_order = exercises.BlockedLayoutConfig((1, 4), (8, 4), (4, 1), (True, False))
        with self.assertRaises(TypeError):
            answers.map_blocked_layout_ownership((32, 16), bool_order)

        # Reject zero stride and naturally misaligned base_byte_offset
        with self.assertRaises(ValueError):
            answers.evaluate_coalesced_transactions(
                (32, 16), cfg_1_4, exercises.CoalescingMemorySpec(0, 1, 4, 0)
            )
        with self.assertRaises(ValueError):
            answers.evaluate_coalesced_transactions(
                (32, 16), cfg_1_4, exercises.CoalescingMemorySpec(16, 1, 4, 2)
            )


class TestExercise2JitAndLaunchGeometry(unittest.TestCase):
    """Verify Triton JIT specialization keys, constexpr collision safety, and SM occupancy."""

    def test_constexpr_typed_non_collision_and_nested_nonfinite_rejection(self) -> None:
        p = (exercises.KernelParamSpec("c", "constexpr"),)
        k_none = answers.compute_jit_specialization_key(p, (None,))
        k_str_none = answers.compute_jit_specialization_key(p, ("None",))
        k_float = answers.compute_jit_specialization_key(p, (1.5,))
        k_str_float = answers.compute_jit_specialization_key(p, ("1.5",))
        self.assertNotEqual(k_none.cache_key_sha256, k_str_none.cache_key_sha256)
        self.assertNotEqual(k_float.cache_key_sha256, k_str_float.cache_key_sha256)
        self.assertIsNone(k_none.specialization_entries[0][1])

        with self.assertRaises(ValueError):
            answers.compute_jit_specialization_key(p, ((1.0, math.nan),))
        with self.assertRaises(ValueError):
            answers.compute_jit_specialization_key(p, ([math.inf],))

    def test_const_tensor_negative_divisibility_and_launch_options_sequence(self) -> None:
        params = (
            exercises.KernelParamSpec("x_ptr", "tensor"),
            exercises.KernelParamSpec("neg_step", "int"),
            exercises.KernelParamSpec("stride", "int"),
        )
        res = answers.compute_jit_specialization_key(
            params, (exercises.TensorArg("fp16", 0x1000, is_const=True), -16, 1)
        )
        self.assertEqual(
            res.signature, (("x_ptr", "*kfp16"), ("neg_step", "i32"), ("stride", "constexpr"))
        )
        self.assertEqual(res.divisibility_attrs, ((0, 16), (1, 16)))

        calls = ((exercises.TensorArg("fp16", 0x1000), -16, 1),) * 2
        opts = (exercises.LaunchOptions(num_warps=4), exercises.LaunchOptions(num_warps=8))
        trace = answers.count_jit_recompilations(params, calls, launch_options_sequence=opts)
        self.assertEqual(trace.unique_compilations, EXPECTED_COMPILATIONS_TWO)

    def test_recompilation_trace_and_validation_edges(self) -> None:
        ptr_ok, ptr_bad = exercises.TensorArg("fp16", 0x2000), exercises.TensorArg("fp16", 0x2004)
        calls = ((ptr_ok, 128), (ptr_ok, 144), (ptr_ok, 129), (ptr_ok, 1), (ptr_bad, 128))
        p_def = (exercises.KernelParamSpec("x", "tensor"), exercises.KernelParamSpec("n", "int"))
        self.assertEqual(
            answers.count_jit_recompilations(p_def, calls).unique_compilations,
            EXPECTED_COMPILATIONS_DEFAULT,
        )

        # Pointer > UINT64_MAX and whitespace-only param name
        with self.assertRaises(OverflowError):
            answers.compute_jit_specialization_key(
                (exercises.KernelParamSpec("x", "tensor"),),
                (exercises.TensorArg("fp16", exercises.UINT64_MAX + 1),),
            )
        with self.assertRaises(ValueError):
            answers.compute_jit_specialization_key(
                (exercises.KernelParamSpec("   ", "int"),), (16,)
            )
        with self.assertRaises(TypeError):
            answers.compute_jit_specialization_key(
                (exercises.KernelParamSpec("x", "tensor"),),
                (exercises.TensorArg("fp16", 0, is_const=cast(bool, 1)),),
            )
        with self.assertRaises(TypeError):
            answers.compute_jit_specialization_key(
                (exercises.KernelParamSpec("n", "int", do_not_specialize=cast(bool, 1)),), (16,)
            )
        p_no_align = (
            exercises.KernelParamSpec("x", "tensor", do_not_specialize_on_alignment=True),
            exercises.KernelParamSpec("n", "int", do_not_specialize_on_alignment=True),
        )
        self.assertEqual(
            answers.count_jit_recompilations(p_no_align, calls).unique_compilations,
            EXPECTED_COMPILATIONS_TWO,
        )

    def test_cta_warp_cap_sm_subpartitions_and_cta_smem_cap(self) -> None:
        # num_warps=64 exceeds 32-warp (1024-thread) physical CTA cap
        over_warps = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(1024, 1024, 128, 128, 64, 32, 0)
        )
        self.assertEqual(over_warps.active_ctas_per_sm, 0)
        self.assertIn("infeasible_config", over_warps.diagnostics[0])

        # SM80/SM90 4-sub-partition register allocation: 192 regs -> 2 warps/part = 8 warps/SM
        w2 = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(1024, 1024, 64, 64, 2, 192, 0)
        )
        w1 = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(1024, 1024, 64, 64, 1, 192, 0)
        )
        self.assertEqual(w2.active_ctas_per_sm, EXPECTED_REG_PART_WARP2_CTAS)
        self.assertEqual(w1.active_ctas_per_sm, EXPECTED_REG_PART_WARP1_CTAS)

        # Single-CTA opt-in SMEM limit on H100 (232,448 B < 232,576 B <= 233,472 B SM total)
        over_cta_smem = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(1024, 1024, 128, 128, 4, 64, 232576)
        )
        self.assertEqual(over_cta_smem.active_ctas_per_sm, 0)

        # A100 vs H100 SMEM capacity and maxnreg spill risk
        a100 = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(2048, 2048, 128, 128, 4, 64, 180000),
            sm_spec=exercises.A100_SM80,
        )
        capped = answers.analyze_launch_geometry(
            exercises.LaunchGeometrySpec(4096, 4096, 128, 256, 8, 192, 65536, maxnreg=128)
        )
        self.assertEqual(a100.active_ctas_per_sm, 0)
        self.assertTrue(capped.register_spill_risk)
        self.assertEqual(capped.active_ctas_per_sm, EXPECTED_COMPILATIONS_TWO)

        # Whitespace SM name rejected
        bad_sm = exercises.SMHardwareSpec("  ", 108, 65536, 255, 64, 32, 167936, 166912)
        with self.assertRaises(ValueError):
            answers.analyze_launch_geometry(
                exercises.LaunchGeometrySpec(128, 128, 64, 64, 4, 64, 0), sm_spec=bad_sm
            )


class TestRunAnswersCliSecurity(unittest.TestCase):
    """Verify run_answers.py atomic write, no-overwrite, symlink, traversal, and subprocess CLI."""

    def test_cli_subprocess_writes_json_and_refuses_overwrite(self) -> None:
        script = Path(__file__).resolve().parent / "run_answers.py"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve() / "run1"
            proc = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_file = out_dir / "results.json"
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(out_dir)])

    def test_cli_rejects_empty_traversal_symlinks_broken_symlink_and_file_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_dir = base / "real"
            real_dir.mkdir()
            sym_dir = base / "sym"
            sym_dir.symlink_to(real_dir)
            broken_sym = base / "broken_sym"
            broken_sym.symlink_to(base / "nonexistent_target")
            plain_file = base / "not_a_dir"
            plain_file.write_text("x", encoding="utf-8")
            dir_with_sym_out = base / "sym_out"
            dir_with_sym_out.mkdir()
            (dir_with_sym_out / "results.json").symlink_to(plain_file)

            bad_paths = (
                "",
                "   ",
                str(base / ".." / "escape"),
                str(sym_dir),
                str(sym_dir / "nested"),
                str(broken_sym),
                str(plain_file),
                str(plain_file / "nested"),
                str(dir_with_sym_out),
            )
            for bad in bad_paths:
                with self.assertRaises(SystemExit, msg=f"Should reject {bad!r}"):
                    run_answers.main(["--output-dir", bad])


if __name__ == "__main__":
    unittest.main()
