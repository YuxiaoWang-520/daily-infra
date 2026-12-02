"""Behavioral acceptance tests, including native PyTorch CPU checks."""

import math
import unittest

import torch

from answers import accumulate, clip_l2, l2_norm, ownership_norm
from runtime_demo import (
    accumulation_demo,
    amp_order_demo,
    native_clip,
    nonfinite_demo,
    optimizer_bound_demo,
)


class AnalyticTests(unittest.TestCase):
    def test_full_gradient_and_disjoint_shards(self) -> None:
        full = clip_l2([[3.0, 4.0]], 1.0)
        split = clip_l2([[3.0], [4.0]], 1.0)
        self.assertEqual(full.total_norm, 5.0)
        self.assertAlmostEqual(full.coefficient, 0.2)
        self.assertAlmostEqual(full.gradients[0][0], 0.6)
        self.assertAlmostEqual(full.gradients[0][1], 0.8)
        self.assertEqual(split.total_norm, full.total_norm)
        self.assertEqual(len(split.gradients), 2)
        self.assertAlmostEqual(split.gradients[0][0], 0.6)
        self.assertAlmostEqual(split.gradients[1][0], 0.8)

    def test_accumulation_and_ownership(self) -> None:
        self.assertEqual(accumulate([[3.0, 0.0], [0.0, 4.0]], [1, 1]), (3, 4))
        self.assertEqual(ownership_norm([[3], [4]], [12]), 13)

    def test_below_threshold_does_not_amplify(self) -> None:
        result = clip_l2([[0.3, 0.4]], 2)
        self.assertEqual(result.coefficient, 1)
        self.assertEqual(result.gradients, ((0.3, 0.4),))

    def test_zero_and_empty(self) -> None:
        self.assertEqual(clip_l2([[0, 0]], 0).coefficient, 1)
        self.assertEqual(clip_l2([], 1).total_norm, 0)
        self.assertEqual(clip_l2([[]], 1).gradients, ((),))
        self.assertEqual(clip_l2([[3, 4]], 0).gradients, ((0, 0),))

    def test_iterators_are_consumed_once(self) -> None:
        result = clip_l2((iter(row) for row in ([3], [4])), 1)
        self.assertEqual(result.total_norm, 5)
        self.assertAlmostEqual(result.gradients[1][0], 0.8)

    def test_input_is_not_mutated(self) -> None:
        values = [[3, 4]]
        clip_l2(values, 1)
        self.assertEqual(values, [[3, 4]])

    def test_invalid_thresholds(self) -> None:
        for value in (-1, True, math.inf, math.nan, 10**1000):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(ValueError):
                    clip_l2([[1]], value)

    def test_invalid_gradient_values(self) -> None:
        for value in (False, math.inf, -math.inf, math.nan, 10**1000):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(ValueError):
                    clip_l2([[value]], 1)

    def test_large_finite_norm_avoids_square_overflow(self) -> None:
        result = clip_l2([[1e308, 1e308]], 1)
        self.assertTrue(math.isfinite(result.total_norm))
        self.assertAlmostEqual(l2_norm(result.gradients), 1)

    def test_unrepresentable_norm_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clip_l2([[1.7e308, 1.7e308]], 1)

    def test_per_shard_clipping_exceeds_global_limit(self) -> None:
        separate = [clip_l2([[value]], 1).gradients[0] for value in (3, 4)]
        self.assertAlmostEqual(l2_norm(separate), math.sqrt(2))
        self.assertGreater(l2_norm(separate), 1)

    def test_complete_replica_duplication_is_wrong(self) -> None:
        self.assertEqual(ownership_norm([], [3, 4]), 5)
        self.assertAlmostEqual(l2_norm([[3, 4], [3, 4]]), 5 * math.sqrt(2))

    def test_mixed_replicated_coordinate_counted_once(self) -> None:
        self.assertEqual(ownership_norm([[3], [4]], [12]), 13)
        self.assertNotEqual(l2_norm([[3, 12], [4, 12]]), 13)

    def test_accumulation_and_clipping_do_not_commute(self) -> None:
        raw = [[3, 0], [0, 4]]
        correct = clip_l2([accumulate(raw, [1, 1])], 1).gradients[0]
        wrong = accumulate([clip_l2([row], 1).gradients[0] for row in raw], [1, 1])
        self.assertAlmostEqual(correct[0], 0.6)
        self.assertAlmostEqual(correct[1], 0.8)
        self.assertEqual(wrong, (1, 1))

    def test_effective_loss_denominator_weights(self) -> None:
        self.assertEqual(accumulate([[8], [2]], [0.25, 0.75]), (3.5,))
        self.assertEqual(accumulate([[8], [2]], [0, 0]), (0,))

    def test_invalid_accumulation_contract(self) -> None:
        for rows, weights in (
            ([], []),
            ([[1]], []),
            ([[1], [2, 3]], [1, 1]),
            ([[1]], [-1]),
            ([[1]], [True]),
            ([[1]], [math.inf]),
        ):
            with self.subTest(rows=rows, weights=weights):
                with self.assertRaises(ValueError):
                    accumulate(rows, weights)

    def test_accumulation_overflow_rejected(self) -> None:
        for rows, weights in (([[1e308], [1e308]], [1, 1]), ([[1e308]], [10])):
            with self.assertRaises(ValueError):
                accumulate(rows, weights)


class NativeTests(unittest.TestCase):
    def test_native_returns_pre_norm_and_mutates_gradients(self) -> None:
        result = native_clip([[3, 4]], 1)
        self.assertEqual(result["returned_pre_norm"], 5)
        self.assertAlmostEqual(result["gradients"][0][0], 3 / (5 + 1e-6))
        self.assertLess(result["post_norm"], 1)

    def test_native_split_parameters_and_foreach(self) -> None:
        slow = native_clip([[3], [4]], 1)
        fast = native_clip([[3], [4]], 1, foreach=True)
        self.assertEqual(slow, fast)
        self.assertEqual(slow["returned_pre_norm"], 5)

    def test_none_gradients_are_omitted(self) -> None:
        absent = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        present = torch.nn.Parameter(torch.zeros(2, device="cpu"))
        present.grad = torch.tensor([3.0, 4.0], device="cpu")
        self.assertEqual(torch.nn.utils.clip_grad_norm_([absent, present], 1).item(), 5)
        self.assertIsNone(absent.grad)

    def test_no_gradients_returns_zero(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        self.assertEqual(torch.nn.utils.clip_grad_norm_([parameter], 1).item(), 0)

    def test_partial_accumulation_clipping_changes_direction(self) -> None:
        result = accumulation_demo()
        correct = result["clip_once"]
        wrong = result["clip_partial_each_backward"]
        self.assertAlmostEqual(correct[0] / correct[1], 0.75)
        self.assertAlmostEqual(wrong[0] / wrong[1], 0.25, places=6)

    def test_cpu_scaler_unscale_precedes_clipping(self) -> None:
        result = amp_order_demo()["gradients"]
        correct = math.hypot(*result["unscale_then_clip"])
        wrong = math.hypot(*result["clip_then_unscale"])
        self.assertAlmostEqual(correct, 1, places=6)
        self.assertAlmostEqual(wrong, 0.125, places=6)

    def test_sgd_update_bound_and_adamw_counterexample(self) -> None:
        result = optimizer_bound_demo()
        limit = result["lr"] * result["max_norm"]
        self.assertLessEqual(result["sgd"]["update_norm"], limit)
        self.assertGreater(result["adamw"]["update_norm"], 10 * limit)
        self.assertAlmostEqual(
            result["adamw"]["update_norm"], math.sqrt(2) * 0.1, places=6
        )

    def test_nonfinite_raises_before_mutation(self) -> None:
        result = nonfinite_demo()["true"]
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertEqual(result["gradients"], ["inf", 1.0])

    def test_nonfinite_default_is_not_a_repair(self) -> None:
        result = nonfinite_demo()["false"]
        self.assertIsNone(result["error_type"])
        self.assertEqual(result["returned_pre_norm"], "inf")
        self.assertEqual(result["gradients"], ["nan", 0.0])

    def test_cpu_device_is_explicit(self) -> None:
        with torch.device("meta"):
            self.assertEqual(native_clip([[3, 4]], 1)["returned_pre_norm"], 5)

    def test_fixed_experiment_preserves_rng(self) -> None:
        before = torch.get_rng_state().clone()
        native_clip([[3, 4]], 1)
        optimizer_bound_demo()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
