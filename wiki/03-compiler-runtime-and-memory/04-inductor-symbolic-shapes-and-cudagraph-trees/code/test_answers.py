"""Comprehensive unit tests for section 03.04 exercises and live PyTorch probes."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import cast

from answers import (
    evaluate_unbacked_branch,
    plan_inductor_fusion_and_indexing,
    run_pytorch_symbolic_probe,
    simulate_cudagraph_trees,
    simulate_symbolic_shape_sequence,
)
from exercises import CUDAGraphStepEvent, DimensionSpec, SchedulerNodeSpec
from run_answers import main as run_answers_main


class TestSymbolicShapesAndInductor(unittest.TestCase):
    """Verify Exercise 1, Exercise 2, edge cases, and live PyTorch 2.15.0 behavior."""

    def test_zero_one_specialization_vs_disable_and_unbacked(self) -> None:
        seq_dyn = (
            (DimensionSpec(2, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(4, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(1, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(5, "dynamic"), DimensionSpec(4, "static")),
        )
        res_dyn = simulate_symbolic_shape_sequence(seq_dyn, specialize_zero_one=True)
        self.assertEqual([r.compile_count for r in res_dyn], [1, 1, 2, 2])
        self.assertFalse(res_dyn[1].recompiled)
        self.assertTrue(res_dyn[2].recompiled)
        self.assertEqual(res_dyn[2].rendered_shape, ("1", "4"))

        # With specialize_zero_one=False, dynamic dims generalize across 0, 1, 2, 5.
        seq_no01 = (
            (DimensionSpec(0, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(1, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(2, "dynamic"), DimensionSpec(4, "static")),
            (DimensionSpec(5, "dynamic"), DimensionSpec(4, "static")),
        )
        res_no01 = simulate_symbolic_shape_sequence(seq_no01, specialize_zero_one=False)
        self.assertEqual([r.compile_count for r in res_no01], [1, 1, 1, 1])

        seq_unbacked = (
            (DimensionSpec(2, "unbacked"), DimensionSpec(4, "static")),
            (DimensionSpec(4, "unbacked"), DimensionSpec(4, "static")),
            (DimensionSpec(1, "unbacked"), DimensionSpec(4, "static")),
            (DimensionSpec(5, "unbacked"), DimensionSpec(4, "static")),
        )
        res_unbacked = simulate_symbolic_shape_sequence(seq_unbacked)
        self.assertEqual([r.compile_count for r in res_unbacked], [1, 1, 1, 1])

        # Asymmetric mode mismatch: unbacked step must not reuse backed entry.
        mixed = (
            (DimensionSpec(2, "dynamic"),),
            (DimensionSpec(2, "unbacked"),),
        )
        res_mixed = simulate_symbolic_shape_sequence(mixed)
        self.assertEqual([r.compile_count for r in res_mixed], [1, 2])

    def test_unbacked_branch_dde_and_torch_check_fixes(self) -> None:
        res_ge0 = evaluate_unbacked_branch(">=", 0)
        self.assertTrue(res_ge0.succeeded)
        self.assertIs(res_ge0.resolved_value, True)

        res_gt0 = evaluate_unbacked_branch(">", 0)
        self.assertFalse(res_gt0.succeeded)
        self.assertEqual(res_gt0.error_type, "GuardOnDataDependentSymNode")

        res_checked = evaluate_unbacked_branch(">", 0, check_lower_bound=1)
        self.assertTrue(res_checked.succeeded)
        self.assertIs(res_checked.resolved_value, True)

        res_where = evaluate_unbacked_branch(">", 0, use_torch_where=True)
        self.assertTrue(res_where.succeeded)
        self.assertTrue(res_where.used_where_lowering)

        with self.assertRaises(ValueError):
            evaluate_unbacked_branch(">", 0, check_lower_bound=5, check_upper_bound=2)

    def test_inductor_fusion_extern_barrier_and_modular_indexing(self) -> None:
        nodes = (
            SchedulerNodeSpec(
                name="op0_mm",
                op_kind="extern",
                iter_ranges=("s0", 16),
                reduce_ranges=(),
                reads=("x", "w"),
                writes=("buf0",),
                bytes_per_elem=2,
            ),
            SchedulerNodeSpec(
                name="op1_max",
                op_kind="reduction",
                iter_ranges=("s0",),
                reduce_ranges=(16,),
                reads=("buf0",),
                writes=("buf1",),
                bytes_per_elem=2,
            ),
            SchedulerNodeSpec(
                name="op2_sum",
                op_kind="reduction",
                iter_ranges=("s0",),
                reduce_ranges=(16,),
                reads=("buf0",),
                writes=("buf2",),
                bytes_per_elem=2,
            ),
            SchedulerNodeSpec(
                name="op3_epilogue",
                op_kind="pointwise",
                iter_ranges=("s0",),
                reduce_ranges=(),
                reads=("buf1", "buf2"),
                writes=("out",),
                bytes_per_elem=2,
            ),
        )
        plan, offset = plan_inductor_fusion_and_indexing(
            nodes,
            sym_bindings={"s0": 64},
            tensor_shape=(4, 8, 16),
            tensor_strides=(128, 16, 1),
            sample_xindex=19,
        )
        self.assertEqual(
            plan.fused_groups, (("op0_mm",), ("op1_max", "op2_sum", "op3_epilogue"))
        )
        self.assertIn(
            "extern kernel barrier", plan.rejection_reasons["op0_mm->op1_max"]
        )
        self.assertEqual(plan.saved_hbm_bytes, 512)
        self.assertEqual(plan.fused_hbm_bytes, plan.unfused_hbm_bytes - 512)
        self.assertEqual(offset, 19)

        _, transposed_offset = plan_inductor_fusion_and_indexing(
            nodes,
            sym_bindings={"s0": 64},
            tensor_shape=(4, 8, 16),
            tensor_strides=(128, 1, 8),
            sample_xindex=19,
        )
        self.assertEqual(transposed_offset, 25)

    def test_inductor_rejects_mismatched_deps_and_self_cycle(self) -> None:
        nodes = (
            SchedulerNodeSpec(
                name="op0_pw",
                op_kind="pointwise",
                iter_ranges=(32,),
                reduce_ranges=(),
                reads=("x",),
                writes=("buf0",),
                write_indices=("x0",),
            ),
            SchedulerNodeSpec(
                name="op1_shift",
                op_kind="pointwise",
                iter_ranges=(32,),
                reduce_ranges=(),
                reads=("buf0",),
                writes=("out",),
                read_indices=("x0 + 1",),
            ),
        )
        plan, _ = plan_inductor_fusion_and_indexing(nodes, sym_bindings={})
        self.assertEqual(plan.fused_groups, (("op0_pw",), ("op1_shift",)))
        self.assertIn(
            "memory deps did not match", plan.rejection_reasons["op0_pw->op1_shift"]
        )

        # Reduction pair with mismatched read_indices must also be rejected.
        red_mismatch = (
            SchedulerNodeSpec(
                name="r0",
                op_kind="reduction",
                iter_ranges=(32,),
                reduce_ranges=(8,),
                reads=("x",),
                writes=("b0",),
                write_indices=("x0",),
            ),
            SchedulerNodeSpec(
                name="r1",
                op_kind="reduction",
                iter_ranges=(32,),
                reduce_ranges=(8,),
                reads=("b0",),
                writes=("b1",),
                read_indices=("x0 + 1",),
            ),
        )
        red_plan, _ = plan_inductor_fusion_and_indexing(red_mismatch, sym_bindings={})
        self.assertEqual(red_plan.fused_groups, (("r0",), ("r1",)))

        # Self-cyclic read/write in a single node must raise ValueError.
        with self.assertRaises(ValueError):
            plan_inductor_fusion_and_indexing(
                (
                    SchedulerNodeSpec(
                        name="self_cycle",
                        op_kind="pointwise",
                        iter_ranges=(8,),
                        reduce_ranges=(),
                        reads=("x",),
                        writes=("x",),
                    ),
                ),
                sym_bindings={},
            )

    def test_cudagraph_trees_branching_liveness_and_limits(self) -> None:
        events = (
            CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("G2", (4, 8), (0x2000,)),
            CUDAGraphStepEvent("G4", (4, 8), (0x3000,)),
            CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("G2", (4, 8), (0x2000,)),
            CUDAGraphStepEvent("G4", (4, 8), (0x3000,)),
            CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("G3", (4, 8), (0x4000,)),
            CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("G3", (4, 8), (0x4000,)),
            CUDAGraphStepEvent("G4", (4, 8), (0x5000,)),
        )
        res = simulate_cudagraph_trees(events)
        self.assertEqual(res.total_nodes_recorded, 5)
        self.assertEqual(res.pool_checkpoints, 1)
        self.assertEqual(res.graph_metadata_bytes, 5 * 8 * 65536)

        # Liveness conflict keeps previous output alive, doubling live pool peak.
        skip_and_live = (
            CUDAGraphStepEvent("F", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (4, 8), (0x1000,), keep_previous_output_alive=True),
            CUDAGraphStepEvent("M", (4, 8), (0x1000,), mutated_eager_indices=(0,)),
        )
        res2 = simulate_cudagraph_trees(skip_and_live)
        self.assertEqual(
            res2.step_actions,
            ("warmup:F", "record:F#n1", "record:F#n2", "skip:M"),
        )
        self.assertEqual(res2.pool_peak_bytes, 2 * 4_194_304)
        self.assertIn("mutates eager input", res2.skipped_reasons[0])

        # rerecord_limit=2 keeps cached shapes replaying while falling back on 3rd.
        limit_events = (
            CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (4, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (8, 8), (0x1000,)),
            CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
        )
        res3 = simulate_cudagraph_trees(limit_events, rerecord_limit=2)
        self.assertEqual(res3.step_actions[3], "eager_limit:F")
        self.assertEqual(res3.step_actions[4], "replay:F#n1")

    def test_cudagraph_disqualifiers_and_zero_rerecord_limit(self) -> None:
        disq = (
            CUDAGraphStepEvent("A", (2, 8), (0x1000,), has_cpu_op=True),
            CUDAGraphStepEvent("B", (2, 8), (0x1000,), has_unbacked_free_symbol=True),
            CUDAGraphStepEvent("C", (2, 8), (0x1000,)),
            CUDAGraphStepEvent("C", (4, 8), (0x1000,)),
        )
        res = simulate_cudagraph_trees(disq, skip_dynamic_graphs=True)
        self.assertEqual(res.step_actions, ("skip:A", "skip:B", "warmup:C", "skip:C"))
        self.assertEqual(len(res.skipped_reasons), 3)

        zero_lim = simulate_cudagraph_trees(
            (CUDAGraphStepEvent("F", (2, 8), (0x1000,)),), rerecord_limit=0
        )
        self.assertEqual(zero_lim.step_actions, ("eager_limit:F",))

    def test_input_validation_rejects_bool_and_invalid(self) -> None:
        with self.assertRaises(ValueError):
            simulate_symbolic_shape_sequence(
                ((DimensionSpec(cast(int, True), "dynamic"),),)
            )
        with self.assertRaises(ValueError):
            evaluate_unbacked_branch(">", cast(int, True))

    def test_live_pytorch_probe_matches_model(self) -> None:
        live = run_pytorch_symbolic_probe()
        self.assertEqual(len(live["dynamic_true_calls"]), 2)
        self.assertEqual(len(live["mark_unbacked_calls"]), 1)
        self.assertIn("UserError", live["nonzero_branch_error"])
        self.assertAlmostEqual(live["nonzero_checked_output"], 2.0)
        self.assertEqual(live["inductor_fused_shape"], [4])

    def test_cli_runner_writes_json_and_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            out_dir = tmp_path / "out"
            rc = run_answers_main(["--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(
                data["exercise2_inductor_and_cudagraph_trees"]["sample_modular_offset"],
                19,
            )

            dangling = tmp_path / "dangling_out"
            os.symlink(tmp_path / "nonexistent", dangling)
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(dangling)])

            # Symlinked target results.json must be rejected.
            sym_dir = tmp_path / "sym_target_dir"
            sym_dir.mkdir()
            os.symlink(tmp_path / "elsewhere.json", sym_dir / "results.json")
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(sym_dir)])

            # Symlinked ancestor directory must be rejected.
            real_sub = tmp_path / "real_sub"
            real_sub.mkdir()
            sym_anc = tmp_path / "sym_anc"
            os.symlink(real_sub, sym_anc)
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(sym_anc / "nested")])


if __name__ == "__main__":
    unittest.main()
