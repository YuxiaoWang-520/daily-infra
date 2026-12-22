"""Unit tests for section 11.05 GEMM epilogue, Mix-Order, and pruning."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from answers import (
    build_exhaustive_gemm_configs,
    compute_mix_order_split_size,
    estimate_gemm_shared_mem_bytes,
    plan_gemm_epilogue_and_backends,
    plan_mix_order_reduction,
    prune_gemm_configs,
)
from exercises import (
    BackendPolicies,
    GemmProblem,
    GemmTileConfig,
    MixOrderProblem,
    PruneOptions,
    make_a100_target,
    make_b200_target,
    make_h100_target,
    make_mi300x_target,
)


class TestInductorTemplatesAndAutotune(unittest.TestCase):
    """Verify Exercise 1, Exercise 2, validation guards, and CLI safety."""

    def test_gemm_epilogue_traffic_and_cutlass_evt_gating(self) -> None:
        """Verify exact 2*M*N*dtype_bytes HBM savings and SM90+ EVT gating."""
        h100 = make_h100_target()
        a100 = make_a100_target()
        policies = BackendPolicies()
        problem = GemmProblem(
            m=1024,
            n=2048,
            k=1024,
            dtype_bytes=2,
            epilogue="bias_silu_residual",
            epilogue_extra_reads_bytes=2048 * 2 + 1024 * 2048 * 2,
            epilogue_writes_bytes=1024 * 2048 * 2,
        )
        rep_h100 = plan_gemm_epilogue_and_backends(problem, h100, policies)
        by_b_h100 = {c.backend: c for c in rep_h100.candidates}
        expected_saved = 2 * 1024 * 2048 * 2
        self.assertTrue(by_b_h100["TRITON"].epilogue_fused)
        self.assertEqual(by_b_h100["TRITON"].saved_hbm_bytes, expected_saved)
        self.assertTrue(by_b_h100["CUTLASS"].epilogue_fused)
        self.assertEqual(by_b_h100["CUTLASS"].saved_hbm_bytes, expected_saved)
        self.assertFalse(by_b_h100["ATEN"].epilogue_fused)
        self.assertEqual(by_b_h100["ATEN"].saved_hbm_bytes, 0)

        rep_a100 = plan_gemm_epilogue_and_backends(problem, a100, policies)
        by_b_a100 = {c.backend: c for c in rep_a100.candidates}
        self.assertFalse(by_b_a100["CUTLASS"].epilogue_fused)
        self.assertTrue(by_b_a100["TRITON"].epilogue_fused)

    def test_backend_branches_epilogue_flags_and_unknown_backends(self) -> None:
        """Verify template selection, disabled epilogue fusion, and no-winner case."""
        b200 = make_b200_target()
        mi300x = make_mi300x_target()
        h100 = make_h100_target()
        prob = GemmProblem(m=512, n=512, k=512, dtype_bytes=2)

        rep_bw = plan_gemm_epilogue_and_backends(
            prob, b200, BackendPolicies(backends=("TRITON", "TRITON", "UNKNOWN"))
        )
        self.assertEqual(len(rep_bw.candidates), 2)
        self.assertEqual(
            rep_bw.candidates[0].template_name,
            "blackwell_ws_persistent_tma_mm_template",
        )
        self.assertFalse(rep_bw.candidates[1].eligible)

        rep_rocm = plan_gemm_epilogue_and_backends(
            prob, mi300x, BackendPolicies(backends=("CUTLASS", "TRITON"))
        )
        self.assertFalse(rep_rocm.candidates[0].eligible)
        self.assertEqual(rep_rocm.candidates[1].template_name, "triton_mm_template")

        rep_nofuse = plan_gemm_epilogue_and_backends(
            prob,
            h100,
            BackendPolicies(
                backends=("TRITON", "CUTLASS"),
                epilogue_fusion=False,
                cutlass_epilogue_fusion_enabled=False,
            ),
        )
        self.assertFalse(rep_nofuse.candidates[0].epilogue_fused)
        self.assertFalse(rep_nofuse.candidates[1].epilogue_fused)

        rep_none = plan_gemm_epilogue_and_backends(
            prob, h100, BackendPolicies(backends=("NOPE",))
        )
        self.assertIsNone(rep_none.winner_backend)
        self.assertIsNone(rep_none.winner_time_us)

    def test_cutlass_rejects_fp32_and_reduction_epilogue(self) -> None:
        """CUTLASS rejects FP32 output and cannot EVT-fuse row reductions."""
        h100 = make_h100_target()
        policies = BackendPolicies()
        fp32_prob = GemmProblem(m=512, n=512, k=512, dtype_bytes=4, epilogue="none")
        rep_fp32 = plan_gemm_epilogue_and_backends(fp32_prob, h100, policies)
        by_b_fp32 = {c.backend: c for c in rep_fp32.candidates}
        self.assertFalse(by_b_fp32["CUTLASS"].eligible)

        red_prob = GemmProblem(
            m=1024,
            n=2048,
            k=2048,
            dtype_bytes=2,
            epilogue="row_reduction",
            epilogue_writes_bytes=1024 * 2,
        )
        rep_red = plan_gemm_epilogue_and_backends(red_prob, h100, policies)
        by_b_red = {c.backend: c for c in rep_red.candidates}
        self.assertTrue(by_b_red["CUTLASS"].eligible)
        self.assertFalse(by_b_red["CUTLASS"].epilogue_fused)
        self.assertTrue(by_b_red["TRITON"].epilogue_fused)

    def test_decompose_k_and_backend_competition_regime_shift(self) -> None:
        """Skinny K triggers decompose_k; huge compute GEMM favors ATEN."""
        h100 = make_h100_target()
        policies = BackendPolicies(backends=("ATEN", "TRITON"))
        skinny = GemmProblem(m=32, n=64, k=16384, dtype_bytes=2, epilogue="none")
        rep_skinny = plan_gemm_epilogue_and_backends(skinny, h100, policies)
        self.assertTrue(rep_skinny.use_decompose_k)

        huge = GemmProblem(
            m=8192,
            n=8192,
            k=8192,
            dtype_bytes=2,
            epilogue="bias_silu_residual",
            epilogue_extra_reads_bytes=8192 * 2 + 8192 * 8192 * 2,
            epilogue_writes_bytes=8192 * 8192 * 2,
        )
        rep_huge = plan_gemm_epilogue_and_backends(huge, h100, policies)
        self.assertFalse(rep_huge.use_decompose_k)
        self.assertEqual(rep_huge.winner_backend, "ATEN")

    def test_mix_order_reduction_gates_and_split_size(self) -> None:
        """Verify MixOrderReduction gates, clamping to [16, 128], and row_groups."""
        res_ok = plan_mix_order_reduction(
            MixOrderProblem(nrow=8192, ncol=4096, dtype_bytes=2), sm_count=132
        )
        self.assertTrue(res_ok.admitted)
        self.assertEqual(res_ok.split_size, 16)
        self.assertEqual(res_ok.num_splits, 512)
        self.assertEqual(res_ok.workspace_bytes, 2 * 4096 * 512 * 4)
        self.assertGreater(res_ok.saved_hbm_bytes, 0)

        res_small = plan_mix_order_reduction(
            MixOrderProblem(nrow=1024, ncol=4096, dtype_bytes=2), sm_count=132
        )
        self.assertFalse(res_small.admitted)
        self.assertEqual(res_small.saved_hbm_bytes, 0)

        res_nonstrict = plan_mix_order_reduction(
            MixOrderProblem(nrow=1024, ncol=4096, dtype_bytes=2, non_strict_mode=True),
            sm_count=132,
        )
        self.assertTrue(res_nonstrict.admitted)

        self.assertFalse(
            plan_mix_order_reduction(
                MixOrderProblem(nrow=8192, ncol=4096), sm_count=132, is_gpu=False
            ).admitted
        )
        self.assertFalse(
            plan_mix_order_reduction(
                MixOrderProblem(nrow=8192, ncol=4096), sm_count=132, cpp_wrapper=True
            ).admitted
        )
        self.assertFalse(
            plan_mix_order_reduction(
                MixOrderProblem(nrow=8192, ncol=32768), sm_count=132
            ).admitted
        )
        self.assertFalse(
            plan_mix_order_reduction(
                MixOrderProblem(nrow=65536, ncol=32, dtype_bytes=2, row_groups=16),
                sm_count=148,
            ).admitted
        )

        self.assertEqual(compute_mix_order_split_size(65536, 148, row_groups=16), 32)
        self.assertEqual(compute_mix_order_split_size(1_000_000, 64, row_groups=1), 128)

    def test_multiarch_config_pruning(self) -> None:
        """Verify exhaustive pool size, TMA/Blackwell/ROCm, reg, and SMEM."""
        h100 = make_h100_target()
        b200 = make_b200_target()
        mi300x = make_mi300x_target()

        exhaustive = build_exhaustive_gemm_configs()
        self.assertEqual(len(exhaustive), 1875)
        summary = prune_gemm_configs(
            exhaustive, h100, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=True)
        )
        self.assertEqual(summary.total_candidates, 1875)
        self.assertGreater(summary.rejected_by_reason["tma_num_warps_2"], 0)
        self.assertGreater(summary.rejected_by_reason["acc_register_spill_gt_255"], 0)
        self.assertGreater(summary.rejected_by_reason["exceeds_optin_smem"], 0)

        tiles = (
            GemmTileConfig(
                block_m=128, block_n=256, block_k=64, num_stages=3, num_warps=8
            ),
            GemmTileConfig(
                block_m=128, block_n=256, block_k=64, num_stages=4, num_warps=8
            ),
        )
        mm_res = prune_gemm_configs(
            tiles, h100, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=True)
        )
        addmm_res = prune_gemm_configs(
            tiles, h100, PruneOptions(dtype_bytes=2, op_name="addmm", use_tma=True)
        )
        self.assertEqual(mm_res.kept_count, 1)
        self.assertEqual(addmm_res.kept_count, 0)

        # Disabling check_smem and check_reg_spill keeps oversized config
        unconstrained = prune_gemm_configs(
            (tiles[1],),
            h100,
            PruneOptions(
                dtype_bytes=2,
                op_name="addmm",
                use_tma=True,
                check_smem=False,
                check_reg_spill=False,
            ),
        )
        self.assertEqual(unconstrained.kept_count, 1)

        bw_tiles = (
            GemmTileConfig(
                block_m=32,
                block_n=128,
                block_k=64,
                num_stages=2,
                num_warps=4,
                epilogue_subtile=2,
            ),
            GemmTileConfig(
                block_m=128,
                block_n=256,
                block_k=64,
                num_stages=4,
                num_warps=8,
                epilogue_subtile=2,
            ),
        )
        bw_res = prune_gemm_configs(
            bw_tiles, b200, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=True)
        )
        self.assertFalse(bw_res.outcomes[0].kept)
        self.assertIn(
            "blackwell_mma_block_m_lt_64", bw_res.outcomes[0].rejection_reasons
        )
        self.assertTrue(bw_res.outcomes[1].kept)

        rocm_tiles = (
            GemmTileConfig(
                block_m=64, block_n=64, block_k=16, num_stages=2, num_warps=4, kpack=2
            ),
            GemmTileConfig(
                block_m=16, block_n=16, block_k=32, num_stages=2, num_warps=4, kpack=1
            ),
        )
        rocm_res = prune_gemm_configs(
            rocm_tiles, mi300x, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=False)
        )
        self.assertEqual(rocm_res.kept_count, 0)
        self.assertEqual(rocm_res.rejected_by_reason["rocm_kpack_underfills_mfma"], 1)
        self.assertEqual(
            rocm_res.rejected_by_reason["rocm_warps_exceed_tile_capacity"], 1
        )

    def test_validation_guards_raise_value_error(self) -> None:
        """Verify negative/zero/non-divisible invalid inputs raise ValueError."""
        h100 = make_h100_target()
        valid_prob = GemmProblem(m=64, n=64, k=64)
        with self.assertRaises(ValueError):
            plan_gemm_epilogue_and_backends(
                valid_prob, h100, BackendPolicies(aten_compute_efficiency=0.0)
            )
        with self.assertRaises(ValueError):
            plan_gemm_epilogue_and_backends(
                valid_prob, h100, BackendPolicies(launch_overhead_us=-1.0)
            )
        with self.assertRaises(ValueError):
            compute_mix_order_split_size(100, 10, row_groups=3)
        with self.assertRaises(ValueError):
            estimate_gemm_shared_mem_bytes(
                GemmTileConfig(64, 64, 32, num_stages=0, num_warps=4),
                2,
                has_sm_layout_conversion=True,
                layout_conversion_byte_size=2,
            )
        with self.assertRaises(ValueError):
            estimate_gemm_shared_mem_bytes(
                GemmTileConfig(64, 64, 32, num_stages=2, num_warps=4),
                2,
                has_sm_layout_conversion=True,
                layout_conversion_byte_size=0,
            )
        with self.assertRaises(ValueError):
            prune_gemm_configs(
                (
                    GemmTileConfig(
                        64, 64, 32, num_stages=2, num_warps=4, epilogue_subtile=0
                    ),
                ),
                h100,
            )

    def test_cli_export_and_symlink_rejection(self) -> None:
        """Verify CLI writes results.json and rejects symlink dir/file/ancestor."""
        code_dir = Path(__file__).resolve().parent
        runner = str(code_dir / "run_answers.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp).resolve()
            out_dir = tmp_root / "out"
            proc = subprocess.run(
                [sys.executable, runner, "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out_dir / "results.json").is_file())

            # 1. Symlinked --output-dir
            link_dir = tmp_root / "symlink_out"
            link_dir.symlink_to(out_dir)
            proc_bad_dir = subprocess.run(
                [sys.executable, runner, "--output-dir", str(link_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_dir.returncode, 0)

            # 2. Symlinked ancestor directory
            proc_bad_anc = subprocess.run(
                [sys.executable, runner, "--output-dir", str(link_dir / "nested")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_anc.returncode, 0)

            # 3. Symlinked existing results.json target file
            file_dir = tmp_root / "file_link_dir"
            file_dir.mkdir()
            (file_dir / "results.json").symlink_to(out_dir / "results.json")
            proc_bad_file = subprocess.run(
                [sys.executable, runner, "--output-dir", str(file_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_file.returncode, 0)


if __name__ == "__main__":
    unittest.main()
