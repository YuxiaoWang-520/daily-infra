"""Unit tests for Section 04.10 exercises and reference answers."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import answers
import exercises
import run_answers


def _sample_proposer(path: tuple[int, ...], depth: int) -> list[tuple[int, float]]:
    if depth == 1:
        return [(1, 0.45), (2, 0.35), (0, 0.12)]
    if depth == 2 and path[-1] == 1:
        return [(0, 0.50), (2, 0.30)]
    if depth == 2 and path[-1] == 2:
        return [(1, 0.60), (0, 0.25)]
    return [(0, 0.40), (1, 0.35)]


class TestExerciseStubs(unittest.TestCase):
    """Ensure every starter stub in exercises.py raises NotImplementedError."""

    def test_all_stubs_raise_not_implemented(self) -> None:
        tree = answers.build_dynamic_draft_tree(0, _sample_proposer, 2, 2, 6)
        hw = exercises.HardwareSpec(14e9, 2, 512.0, 2560.0, 0.05)
        cfg = exercises.AgenticScheduleConfig(64, 16, True, False, "none", True, True)
        workload = exercises.AgenticTurnWorkload("r0", 64, 4, 2, 4, 2, 3)

        with self.assertRaises(NotImplementedError):
            exercises.build_dynamic_draft_tree(0, _sample_proposer, 2, 2, 6)
        with self.assertRaises(NotImplementedError):
            exercises.build_tree_attention_mask(tree.nodes, 7)
        with self.assertRaises(NotImplementedError):
            exercises.verify_tree_lossless(tree, [[1.0, 0.0]] * 6, random.Random(1))
        with self.assertRaises(NotImplementedError):
            exercises.compact_accepted_kv_slots([10, 11], [0], {10: "a", 11: "b"})
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_tree_verify_roofline(hw, 1, 16, 4, 2, 3.0)
        with self.assertRaises(NotImplementedError):
            exercises.find_tree_crossover_batch_size(hw, 16, 4, 2, 3.0)
        with self.assertRaises(NotImplementedError):
            exercises.simulate_async_agentic_schedule([workload], cfg)
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_tool_wait_breakeven(32768, 131072, 50.0, 22000.0, 5.0)


class TestTreeSpeculativeDecode(unittest.TestCase):
    """Tests for Exercise 1: dynamic tree, mask, verification, KV compaction."""

    def test_dynamic_tree_connectivity_and_mask(self) -> None:
        tree = answers.build_dynamic_draft_tree(
            root_token=0,
            proposer=_sample_proposer,
            topk=2,
            num_steps=2,
            max_verify_nodes=6,
        )
        self.assertEqual(len(tree.nodes), 6)
        for node in tree.nodes[1:]:
            self.assertGreaterEqual(node.parent_idx, 0)
            self.assertLess(node.parent_idx, node.node_idx)
            self.assertLessEqual(
                node.path_value, tree.nodes[node.parent_idx].path_value
            )

        layout = answers.build_tree_attention_mask(tree.nodes, prefix_len=7)
        self.assertEqual(layout.positions, (7, 8, 8, 9, 9, 9))
        self.assertEqual(layout.full_mask_bytes, 6 * (7 + 6))
        self.assertEqual(layout.qlen_mask_bytes, 36)
        self.assertEqual(layout.bitpacked_mask_bytes, 6)

        self.assertFalse(layout.qlen_mask[1][2])
        self.assertFalse(layout.qlen_mask[2][1])
        self.assertEqual(tree.nodes[5].parent_idx, 2)
        self.assertTrue(layout.qlen_mask[5][0])
        self.assertTrue(layout.qlen_mask[5][2])
        self.assertTrue(layout.qlen_mask[5][5])
        self.assertFalse(layout.qlen_mask[5][1])
        self.assertFalse(layout.qlen_mask[5][3])

    def test_tree_verification_lossless_vs_lossy_and_buggy(self) -> None:
        tree = answers.build_dynamic_draft_tree(0, _sample_proposer, 2, 2, 6)
        probs = [
            [0.10, 0.45, 0.35, 0.10],
            [0.50, 0.10, 0.30, 0.10],
            [0.20, 0.55, 0.15, 0.10],
            [0.40, 0.25, 0.25, 0.10],
            [0.30, 0.30, 0.20, 0.20],
            [0.35, 0.45, 0.10, 0.10],
        ]
        trials = 80_000
        rng_ok = random.Random(101)
        counts_ok = [0, 0, 0, 0]
        for _ in range(trials):
            res = answers.verify_tree_lossless(
                tree, probs, rng_ok, mode="target_only_tree"
            )
            counts_ok[res.emitted_tokens[0]] += 1
        emp_ok = [c / trials for c in counts_ok]
        tv_ok = 0.5 * math.fsum(
            abs(a - b) for a, b in zip(emp_ok, probs[0], strict=True)
        )
        self.assertLess(tv_ok, 0.008)

        rng_bug = random.Random(102)
        counts_bug = [0, 0, 0, 0]
        for _ in range(trials):
            res = answers.verify_tree_lossless(
                tree, probs, rng_bug, mode="buggy_naive_independent_tree"
            )
            counts_bug[res.emitted_tokens[0]] += 1
        emp_bug = [c / trials for c in counts_bug]
        tv_bug = 0.5 * math.fsum(
            abs(a - b) for a, b in zip(emp_bug, probs[0], strict=True)
        )
        self.assertGreater(tv_bug, 0.05)

        rng_lossy = random.Random(103)
        counts_lossy = [0, 0, 0, 0]
        for _ in range(trials):
            res = answers.verify_tree_lossless(
                tree,
                probs,
                rng_lossy,
                mode="target_only_tree",
                threshold_single=0.30,
                threshold_acc=0.80,
            )
            counts_lossy[res.emitted_tokens[0]] += 1
        emp_lossy = [c / trials for c in counts_lossy]
        tv_lossy = 0.5 * math.fsum(
            abs(a - b) for a, b in zip(emp_lossy, probs[0], strict=True)
        )
        self.assertGreater(tv_lossy, 0.05)

    def test_kv_compaction_non_contiguous_and_non_mutation(self) -> None:
        kv_store = {
            100: "kv_root",
            101: "kv_b1",
            102: "kv_b2",
            103: "kv_b1_0",
            104: "kv_b1_2",
            105: "kv_b2_1",
        }
        snapshot = dict(kv_store)
        res = answers.compact_accepted_kv_slots(
            [100, 101, 102, 103, 104, 105], [0, 2, 5], kv_store
        )
        self.assertEqual(kv_store, snapshot)
        self.assertEqual(res.compacted_slots, (100, 101, 102))
        self.assertEqual(res.freed_slots, (103, 104, 105))
        self.assertEqual(res.move_count, 2)
        self.assertEqual(res.compacted_kv[100], "kv_root")
        self.assertEqual(res.compacted_kv[101], "kv_b2")
        self.assertEqual(res.compacted_kv[102], "kv_b2_1")
        self.assertNotIn(103, res.compacted_kv)

    def test_tree_and_compaction_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            answers.build_dynamic_draft_tree(-1, _sample_proposer, 2, 2, 6)
        with self.assertRaises(ValueError):
            answers.build_dynamic_draft_tree(0, lambda _p, _d: [(-1, 0.5)], 2, 1, 2)

        cyclic_nodes = (
            exercises.TreeNode(0, -1, 0, 0, 1.0, 1.0),
            exercises.TreeNode(1, 2, 1, 1, 0.5, 0.5),
            exercises.TreeNode(2, 1, 2, 2, 0.5, 0.25),
        )
        with self.assertRaises(ValueError):
            answers.build_tree_attention_mask(cyclic_nodes, prefix_len=3)

        single_node_tree = exercises.DynamicDraftTree(
            nodes=(exercises.TreeNode(0, -1, 0, 0, 1.0, 1.0),),
            children=((),),
        )
        with self.assertRaises(ValueError):
            answers.verify_tree_lossless(
                single_node_tree,
                [[1.0, 0.0]],
                random.Random(1),
                mode="invalid",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            answers.verify_tree_lossless(
                single_node_tree,
                [[1.0, 0.0]],
                random.Random(1),
                threshold_single=float("nan"),
            )

        bad_tok_tree = exercises.DynamicDraftTree(
            nodes=(
                exercises.TreeNode(0, -1, 0, 0, 1.0, 1.0),
                exercises.TreeNode(1, 0, 1, -1, 0.5, 0.5),
            ),
            children=((1,), ()),
        )
        with self.assertRaises(ValueError):
            answers.verify_tree_lossless(
                bad_tok_tree, [[0.5, 0.5], [0.5, 0.5]], random.Random(1)
            )
        with self.assertRaises(ValueError):
            answers.compact_accepted_kv_slots([100, 101], [False], {100: "a", 101: "b"})
        with self.assertRaises(ValueError):
            answers.compact_accepted_kv_slots([100, 101], [0, 1], {100: "a"})


class TestRooflineAndAgenticScheduling(unittest.TestCase):
    """Tests for Exercise 2: tree Roofline crossover and agentic offload safety."""

    def test_tree_roofline_hits_compute_ridge_early(self) -> None:
        hw = exercises.HardwareSpec(14e9, 2, 512.0, 2560.0, 0.05)
        pt_b1 = answers.evaluate_tree_verify_roofline(hw, 1, 48, 5, 4, 4.2)
        self.assertEqual(pt_b1.verify_regime, "memory_bound")
        self.assertGreater(pt_b1.speedup, 2.5)

        pt_b5 = answers.evaluate_tree_verify_roofline(hw, 5, 48, 5, 4, 4.2)
        self.assertEqual(pt_b5.verify_tokens, 240)
        self.assertEqual(pt_b5.verify_regime, "compute_bound")

        cross_48 = answers.find_tree_crossover_batch_size(hw, 48, 5, 4, 4.2)
        cross_16 = answers.find_tree_crossover_batch_size(hw, 16, 4, 2, 3.4)
        if cross_48 is None or cross_16 is None:
            self.fail(
                "Expected finite crossover batch sizes for 48-node and 16-node trees"
            )
        self.assertLess(cross_48, cross_16)
        self.assertLess(cross_48, 25)

        no_cross = answers.find_tree_crossover_batch_size(
            hw, 2, 1, 1, 1.9, max_batch_size=4
        )
        self.assertIsNone(no_cross)

        with self.assertRaises(ValueError):
            answers.evaluate_tree_verify_roofline(
                exercises.HardwareSpec(0.0, 2, 512.0, 2560.0, 0.05), 1, 16, 4, 2, 3.0
            )

    def test_agentic_offload_committed_cap_sync_bubbles_and_recovery(self) -> None:
        workloads = [
            exercises.AgenticTurnWorkload(
                req_id=f"r{i}",
                prompt_tokens=2048,
                turn1_decode_tokens=30,
                tool_wait_steps=15,
                turn2_decode_tokens=15,
                step_accept_tokens=3,
                spec_draft_k=4,
                start_step=0 if i < 2 else 12,
            )
            for i in range(4)
        ]
        res_guarded = answers.simulate_async_agentic_schedule(
            workloads,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=320,
                block_size=16,
                async_scheduling=True,
                grammar_constrained=False,
                store_trigger="on_preemption",
                guard_committed_cap=True,
                pin_during_tool_wait=False,
            ),
        )
        res_pin_tight = answers.simulate_async_agentic_schedule(
            workloads,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=320,
                block_size=16,
                async_scheduling=True,
                grammar_constrained=False,
                store_trigger="none",
                guard_committed_cap=True,
                pin_during_tool_wait=True,
            ),
        )
        res_unguarded = answers.simulate_async_agentic_schedule(
            workloads,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=260,
                block_size=16,
                async_scheduling=True,
                grammar_constrained=False,
                store_trigger="on_preemption",
                guard_committed_cap=False,
                pin_during_tool_wait=False,
            ),
        )
        res_sync = answers.simulate_async_agentic_schedule(
            workloads,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=320,
                block_size=16,
                async_scheduling=False,
                grammar_constrained=False,
                store_trigger="on_preemption",
                guard_committed_cap=True,
                pin_during_tool_wait=False,
            ),
        )
        res_grammar = answers.simulate_async_agentic_schedule(
            workloads,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=320,
                block_size=16,
                async_scheduling=True,
                grammar_constrained=True,
                store_trigger="on_preemption",
                guard_committed_cap=True,
                pin_during_tool_wait=False,
            ),
        )

        self.assertEqual(res_guarded.completed_turns, 4)
        self.assertEqual(res_guarded.leaked_draft_tokens, 0)
        self.assertGreater(res_guarded.offloaded_blocks, 0)
        self.assertLess(res_guarded.recomputed_tokens, 10)
        self.assertLess(
            res_guarded.turn_resume_ttft_ms, res_pin_tight.turn_resume_ttft_ms
        )
        self.assertGreater(res_pin_tight.recomputed_tokens, 4000)
        self.assertGreater(res_unguarded.leaked_draft_tokens, 0)
        self.assertGreater(res_unguarded.recomputed_tokens, 4000)
        self.assertGreater(res_sync.async_spec_bubbles, 0)
        self.assertGreater(res_grammar.grammar_deferred_stalls, 0)

        with self.assertRaises(ValueError):
            answers.simulate_async_agentic_schedule(
                [exercises.AgenticTurnWorkload("bad", 2048, 10, 5, 10, 10, 2)],
                exercises.AgenticScheduleConfig(
                    320, 16, True, False, "none", True, True
                ),
            )
        with self.assertRaises(ValueError):
            answers.simulate_async_agentic_schedule(
                [exercises.AgenticTurnWorkload("too_big", 4096, 10, 5, 10, 2, 2)],
                exercises.AgenticScheduleConfig(
                    128, 16, True, False, "none", True, True
                ),
            )

        # Regression test: two active requests at 2 * prompt_blocks + 1
        # budget must not self-preempt the growing tail request.
        tight_pair = [
            exercises.AgenticTurnWorkload(f"p{i}", 2048, 20, 2, 10, 3, 4)
            for i in range(2)
        ]
        res_pair = answers.simulate_async_agentic_schedule(
            tight_pair,
            exercises.AgenticScheduleConfig(
                kv_budget_blocks=257,
                block_size=16,
                async_scheduling=True,
                grammar_constrained=False,
                store_trigger="on_preemption",
                guard_committed_cap=True,
                pin_during_tool_wait=False,
            ),
        )
        self.assertEqual(res_pair.completed_turns, 2)
        self.assertGreater(res_pair.preemptions, 0)
        self.assertEqual(res_pair.leaked_draft_tokens, 0)

    def test_tool_wait_breakeven_policy_and_validation(self) -> None:
        short_wait = answers.evaluate_tool_wait_breakeven(
            context_tokens=32_768,
            kv_bytes_per_token=131_072,
            offload_bw_gbps=50.0,
            prefill_tps=22_000.0,
            tool_wait_s=2.0,
            arrival_rate_rps=2.0,
        )
        long_wait = answers.evaluate_tool_wait_breakeven(
            context_tokens=32_768,
            kv_bytes_per_token=131_072,
            offload_bw_gbps=50.0,
            prefill_tps=22_000.0,
            tool_wait_s=10.0,
            arrival_rate_rps=2.0,
        )
        slow_net = answers.evaluate_tool_wait_breakeven(
            context_tokens=32_768,
            kv_bytes_per_token=131_072,
            offload_bw_gbps=2.0,
            prefill_tps=22_000.0,
            tool_wait_s=10.0,
            arrival_rate_rps=2.0,
        )
        self.assertEqual(short_wait.recommended_policy, "pin_hbm")
        self.assertEqual(long_wait.recommended_policy, "offload_on_preemption")
        self.assertTrue(long_wait.offload_beats_recompute)
        self.assertEqual(slow_net.recommended_policy, "recompute_on_preempt")

        with self.assertRaises(ValueError):
            answers.evaluate_tool_wait_breakeven(
                32_768, 131_072, float("nan"), 22_000.0, 2.0
            )
        with self.assertRaises(ValueError):
            answers.evaluate_tool_wait_breakeven(
                32_768,
                131_072,
                50.0,
                22_000.0,
                2.0,
                hbm_capacity_bytes=True,
            )

    def test_cli_runner_writes_valid_json_and_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "cpu"
            exit_code = run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(exit_code, 0)
            data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)

            link_path = out_dir / "symlink.json"
            link_path.symlink_to(out_dir / "results.json")
            with self.assertRaises(ValueError):
                run_answers._prepare_output_file(link_path)

            dangling_link = out_dir / "dangling.json"
            dangling_link.symlink_to(out_dir / "missing_target.json")
            with self.assertRaises(ValueError):
                run_answers._prepare_output_file(dangling_link)

            sym_dir = tmp_path / "sym_dir"
            sym_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_answers._prepare_output_file(sym_dir / "nested" / "results.json")


if __name__ == "__main__":
    unittest.main()
