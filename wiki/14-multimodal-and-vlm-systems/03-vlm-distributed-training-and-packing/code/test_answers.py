"""Unit tests for Chapter 14.03 reference solutions and starter skeletons."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import answers
import exercises


class TestVLMTrainingAndPacking(unittest.TestCase):
    """Verify frozen-aware PP, DP/1F1B balancing, dual THD packing, and grad sync."""

    def test_frozen_aware_pp_distinguishes_before_vs_after_trainable(self) -> None:
        """Frozen ViT before trainable Proj has B_d=0; frozen LLM after keeps B_d."""
        layers = [
            answers.LayerProfile("vit_0", 4.0, 4.0, 4.0, frozen=True),
            answers.LayerProfile("vit_1", 4.0, 4.0, 4.0, frozen=True),
            answers.LayerProfile("proj", 1.0, 1.0, 1.0, frozen=False),
            answers.LayerProfile("llm_0", 3.0, 3.0, 3.0, frozen=True),
            answers.LayerProfile("llm_1", 3.0, 3.0, 3.0, frozen=True),
        ]
        plan = answers.compute_frozen_aware_stage_costs(layers, num_stages=2)
        self.assertEqual(plan.per_layer_bwd_ms, (0.0, 0.0, 2.0, 3.0, 3.0))
        self.assertEqual(plan.per_layer_total_ms, (4.0, 4.0, 3.0, 6.0, 6.0))
        self.assertEqual(plan.stage_ranges, ((0, 3), (3, 5)))
        self.assertEqual(plan.stage_costs_ms, (11.0, 12.0))
        self.assertEqual(plan.bottleneck_ms, 12.0)

        all_frozen = [
            answers.LayerProfile("v0", 5.0, 5.0, 5.0, frozen=True),
            answers.LayerProfile("v1", 5.0, 5.0, 5.0, frozen=True),
        ]
        frozen_plan = answers.compute_frozen_aware_stage_costs(all_frozen, num_stages=2)
        self.assertEqual(frozen_plan.per_layer_bwd_ms, (0.0, 0.0))
        self.assertEqual(frozen_plan.stage_costs_ms, (5.0, 5.0))

    def test_lpt_dp_and_1f1b_cooldown_reordering(self) -> None:
        """LPT reduces DP imbalance and DistTrain Alg. 2 cuts 1F1B makespan."""
        sample_costs = [10.0, 8.0, 3.0, 2.0]
        groups, loads = answers.lpt_balance_dp_samples(sample_costs, dp_size=2)
        self.assertEqual(sorted(loads), [11.0, 12.0])
        self.assertEqual(sorted(idx for g in groups for idx in g), [0, 1, 2, 3])

        mb_costs = [12.0, 3.0, 2.0, 2.0, 8.0, 10.0]
        ordered, orig_ms, opt_ms = answers.order_1f1b_microbatches(
            mb_costs, pp_size=4, llm_stage_cost=4.0
        )
        self.assertLess(opt_ms, orig_ms)
        self.assertEqual(ordered[0], 2)
        self.assertEqual(set(ordered[-3:]), {1, 3, 4})

        # Single-stage pipeline (pp_size=1) degenerates cleanly with no cooldown tail.
        ord_p1, orig_p1, opt_p1 = answers.order_1f1b_microbatches(
            [5.0, 2.0], pp_size=1, llm_stage_cost=4.0
        )
        self.assertEqual(len(ord_p1), 2)
        self.assertAlmostEqual(orig_p1, opt_p1)

    def test_dual_packed_cu_seqlens_and_truncation_sync(self) -> None:
        """Dual cu_seqlens isolates ViT patches and syncs vision/LLM on truncation."""
        samples = [
            answers.PackedSampleSpec((10, -200, 11, 12), (1, 0, 1, 1), (6,)),
            answers.PackedSampleSpec((20, -200, 21), (1, 0, 1), (4,)),
        ]
        full = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=32)
        self.assertEqual(full.vision_cu_seqlens.tolist(), [0, 6, 10])
        self.assertEqual(full.vision_max_seqlen, 6)
        self.assertEqual(full.llm_cu_seqlens.tolist(), [0, 9, 15])
        self.assertEqual(
            full.expanded_loss_mask[:9].tolist(), [0, 0, 0, 0, 0, 0, 0, 1, 1]
        )
        self.assertEqual(full.num_valid_loss_tokens, 3)

        # Truncating before the second image drops its vision entry completely.
        trunc9 = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=9)
        self.assertEqual(trunc9.llm_cu_seqlens.tolist(), [0, 9])
        self.assertEqual(trunc9.vision_cu_seqlens.tolist(), [0, 6])

        # Tiny max_llm_seq_len=2 keeps only text[0] + 1 image patch token.
        trunc2 = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=2)
        self.assertEqual(trunc2.llm_cu_seqlens.tolist(), [0, 2])
        self.assertEqual(trunc2.vision_cu_seqlens.tolist(), [0, 1])
        self.assertEqual(trunc2.vision_max_seqlen, 1)
        surviving_img_tokens = int((trunc2.expanded_tokens == -200).sum().item())
        self.assertEqual(int(trunc2.vision_cu_seqlens[-1].item()), surviving_img_tokens)

        # Tiny max_llm_seq_len=1 drops all image tokens -> empty vision_cu_seqlens=[0].
        trunc1 = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=1)
        self.assertEqual(trunc1.vision_cu_seqlens.tolist(), [0])
        self.assertEqual(trunc1.vision_max_seqlen, 0)

    def test_disaggregated_vlm_allocation_balances_hetero_modules(self) -> None:
        """Disaggregated solver allocates small TP for ViT and balanced DP/TP LLM."""
        spec = answers.HeteroClusterSpec(
            total_gpus=36,
            global_batch_size=128,
            microbatch_size=2,
            encoder_fwd_by_tp={1: 12.0, 2: 7.5, 4: 5.0, 8: 4.0},
            llm_fwd_by_tp={4: 64.0, 8: 36.0},
            max_pp_enc=2,
            max_pp_lm=4,
        )
        plan = answers.solve_disaggregated_vlm_allocation(spec)
        self.assertLessEqual(plan.x_enc_gpus + plan.y_llm_gpus, 36)
        self.assertEqual((plan.dp_lm * spec.microbatch_size) % plan.dp_enc, 0)
        rem = spec.global_batch_size % (plan.dp_lm * spec.microbatch_size)
        self.assertEqual(rem, 0)
        self.assertLessEqual(plan.tp_enc, 4)

    def test_partial_participation_grad_sync_regression(self) -> None:
        """Zero-anchor prevents missing grads; D_vis/k and SUM/N_global are exact."""
        rank_batches: list[torch.Tensor | None] = [
            torch.tensor([[1.0, -0.5, 0.25], [0.5, 1.5, -1.0]]),
            None,
            torch.tensor([[-0.25, 0.75, 1.25]]),
            torch.empty((0, 3), dtype=torch.float32),
        ]
        report = answers.simulate_partial_participation_grad_sync(
            rank_batches, rank_text_tokens=[30, 20, 35, 15]
        )
        self.assertEqual(report.active_ranks, 2)
        self.assertEqual(report.total_dp_ranks, 4)
        self.assertEqual(report.global_tokens, 100)
        self.assertTrue(report.has_missing_rank_grad_without_anchor)
        self.assertGreater(report.naive_avg_max_abs_err, 0.1)
        self.assertLess(report.corrected_avg_max_abs_err, 1e-6)
        self.assertLess(report.per_token_sum_max_abs_err, 1e-6)

    def test_invalid_inputs_and_dataclass_parity(self) -> None:
        """Non-finite, invalid, and out-of-domain inputs fail identically."""
        for mod in (exercises, answers):
            with self.assertRaises(ValueError):
                mod.LayerProfile("  ", 1.0, 1.0, 1.0)
            with self.assertRaises(ValueError):
                mod.LayerProfile("v0", float("nan"), 1.0, 1.0)
            with self.assertRaises(ValueError):
                mod.LayerProfile("v0", float("inf"), 1.0, 1.0)
            with self.assertRaises(ValueError):
                mod.PackedSampleSpec((1, -200), (1, 0), ())
            with self.assertRaises(ValueError):
                mod.PackedSampleSpec((1, 2), (2, 1), ())
            with self.assertRaises(ValueError):
                mod.HeteroClusterSpec(8, 8, 2, {1: float("nan")}, {4: 10.0})
            with self.assertRaises(ValueError):
                mod.HeteroClusterSpec(8, 8, 2, {1: 5.0}, {4: 10.0}, max_pp_enc=0)

        with self.assertRaises(ValueError):
            answers.simulate_1f1b_makespan([-1.0, 2.0], pp_size=2)
        with self.assertRaises(ValueError):
            answers.order_1f1b_microbatches(
                [1.0, 2.0], pp_size=2, llm_stage_cost=float("nan")
            )
        with self.assertRaises(ValueError):
            answers.simulate_partial_participation_grad_sync(
                [torch.tensor([[1.0, float("inf")]])], [10]
            )
        with self.assertRaises(ValueError):
            answers.simulate_partial_participation_grad_sync(
                [torch.tensor([[1, 2]])], [10]
            )
        with self.assertRaises(NotImplementedError):
            exercises.lpt_balance_dp_samples([1.0, 2.0], dp_size=2)


if __name__ == "__main__":
    unittest.main()
