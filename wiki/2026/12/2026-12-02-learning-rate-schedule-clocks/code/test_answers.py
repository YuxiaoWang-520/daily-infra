"""Acceptance tests for progress units and actual native CPU behavior."""

import math
import unittest
from dataclasses import FrozenInstanceError, asdict

import torch

from answers import Counters, Schedule, noam_rate
from runtime_demo import (
    amp_demo,
    clock_demo,
    native_curve,
    order_demo,
    resume_demo,
    zero_lr_demo,
)


class ContractTests(unittest.TestCase):
    def test_schedule_boundaries(self) -> None:
        schedule = Schedule()
        for progress, expected in ((0, 0.05), (1, 0.125), (2, 0.2), (4, 0.1), (6, 0)):
            with self.subTest(progress=progress):
                self.assertAlmostEqual(schedule.lr_at(progress), expected)

    def test_skipped_window_counts_tokens_but_not_updates(self) -> None:
        state = Counters().after_window([2, 2], True).after_window([4, 4], False)
        self.assertEqual(state.updates, 1)
        self.assertEqual(state.windows, 2)
        self.assertEqual(state.microbatches, 4)
        self.assertEqual(state.position("seen_tokens"), 12)
        self.assertEqual(state.position("updated_tokens"), 4)

    def test_no_warmup_and_endpoint_clamp(self) -> None:
        plan = Schedule(warmup=0, total=4, min_lr=0.01)
        self.assertEqual(plan.lr_at(0), 0.2)
        self.assertAlmostEqual(plan.lr_at(2), 0.105)
        self.assertEqual(plan.lr_at(4), 0.01)
        self.assertEqual(plan.lr_at(10**1000), 0.01)

    def test_warmup_and_decay_are_monotone(self) -> None:
        plan = Schedule(warmup=4, total=12)
        values = [plan.lr_at(i) for i in range(13)]
        self.assertEqual(values[:5], sorted(values[:5]))
        self.assertEqual(values[4:], sorted(values[4:], reverse=True))
        self.assertTrue(all(0 <= value <= 0.2 for value in values))

    def test_configuration_rejects_invalid_values(self) -> None:
        invalid = (
            {"peak_lr": 0},
            {"peak_lr": math.inf},
            {"peak_lr": True},
            {"peak_lr": 10**1000},
            {"min_lr": math.nan},
            {"min_lr": -1},
            {"min_lr": 1},
            {"warmup": -1},
            {"warmup": 2.0},
            {"warmup": True},
            {"total": 2},
            {"total": 0},
            {"start_factor": -0.1},
            {"start_factor": 1.1},
            {"start_factor": False},
        )
        for config in invalid:
            with self.subTest(keys=tuple(config)):
                with self.assertRaises(ValueError):
                    Schedule(**config)

    def test_invalid_progress_rejected(self) -> None:
        for value in (-1, 0.5, True, math.inf, math.nan):
            with self.assertRaises(ValueError):
                Schedule().lr_at(value)

    def test_fixed_tokens_per_update_can_rescale_the_clock(self) -> None:
        updates = Schedule()
        tokens = Schedule(warmup=8, total=24)
        for completed in range(8):
            self.assertAlmostEqual(
                updates.lr_at(completed), tokens.lr_at(4 * completed)
            )

    def test_variable_batch_tokens_diverge_from_update_clock(self) -> None:
        one = Counters().after_window([4], True)
        two = Counters().after_window([12], True)
        self.assertEqual(one.updates, two.updates)
        self.assertNotEqual(
            Schedule(warmup=8, total=24).lr_at(one.seen_tokens),
            Schedule(warmup=8, total=24).lr_at(two.seen_tokens),
        )

    def test_state_is_immutable_and_round_trips(self) -> None:
        state = Counters().after_window([1, 3], True)
        self.assertEqual(Counters(**asdict(state)), state)
        with self.assertRaises(FrozenInstanceError):
            state.updates = 2

    def test_original_transformer_formula_peak(self) -> None:
        peak = 512**-0.5 * 4000**-0.5
        self.assertAlmostEqual(noam_rate(4000), peak)
        self.assertAlmostEqual(noam_rate(2000), peak / 2)
        self.assertAlmostEqual(noam_rate(8000), peak / math.sqrt(2))

    def test_original_transformer_formula_has_positive_index(self) -> None:
        for step in (0, -1, True, 1.5, 10**1000):
            with self.assertRaises(ValueError):
                noam_rate(step)

    def test_microbatch_count_is_not_update_count(self) -> None:
        state = Counters().after_window([1, 1, 1, 1], True)
        self.assertEqual(state.microbatches, 4)
        self.assertEqual(state.updates, 1)
        self.assertNotEqual(
            Schedule().lr_at(state.microbatches), Schedule().lr_at(state.updates)
        )

    def test_zero_token_micro_allowed_but_window_must_be_nonempty(self) -> None:
        self.assertEqual(Counters().after_window([0, 3], True).seen_tokens, 3)
        for tokens in ([], [0], [0, 0], [-1, 2], [True], [1.5]):
            with self.assertRaises(ValueError):
                Counters().after_window(tokens, True)

    def test_update_event_must_be_explicit_boolean(self) -> None:
        for flag in (None, 0, 1, "yes"):
            with self.assertRaises(ValueError):
                Counters().after_window([1], flag)

    def test_unknown_clock_rejected(self) -> None:
        for clock in ("microbatches", "epochs", None, []):
            with self.assertRaises(ValueError):
                Counters().position(clock)

    def test_reject_impossible_restored_counters(self) -> None:
        impossible = (
            {"microbatches": 1, "windows": 0, "seen_tokens": 1},
            {"microbatches": 1, "windows": 1, "seen_tokens": 4, "updated_tokens": 1},
            {
                "microbatches": 1,
                "windows": 1,
                "updates": 1,
                "seen_tokens": 4,
                "updated_tokens": 1,
            },
            {
                "microbatches": 3,
                "windows": 3,
                "updates": 1,
                "seen_tokens": 4,
                "updated_tokens": 3,
            },
        )
        for state in impossible:
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    Counters(**state)

    def test_large_counter_uses_exact_integer_accounting(self) -> None:
        tokens = 10**1000
        state = Counters().after_window([tokens, 1], True)
        self.assertEqual(state.seen_tokens, tokens + 1)
        self.assertEqual(state.updated_tokens, tokens + 1)


class NativeTests(unittest.TestCase):
    def test_constructor_sets_the_initial_lr(self) -> None:
        result = order_demo()["optimizer_then_scheduler"]
        self.assertEqual(result["constructor_last_epoch"], 0)
        self.assertEqual(result["constructor_lr"], 0.05)
        self.assertEqual(result["lr_used"], 0.05)

    def test_wrong_order_skips_first_value(self) -> None:
        results = order_demo()
        right = results["optimizer_then_scheduler"]
        wrong = results["scheduler_then_optimizer"]
        self.assertEqual(wrong["lr_used"], 0.125)
        self.assertEqual(right["parameter_after"], 0.95)
        self.assertEqual(wrong["parameter_after"], 0.875)
        self.assertTrue(any("before" in message for message in wrong["warnings"]))

    def test_native_lambda_matches_analytic_curve(self) -> None:
        for row in native_curve():
            self.assertAlmostEqual(
                row["lr_available"], Schedule().lr_at(row["completed"])
            )

    def test_amp_skip_holds_update_clock(self) -> None:
        result = amp_demo()
        self.assertEqual(
            [row["optimizer_ran"] for row in result["rows"]], [True, False, True, True]
        )
        self.assertEqual(result["optimizer_calls"], 3)
        self.assertEqual(result["scheduler_last_epoch"], 3)
        self.assertAlmostEqual(result["rows"][-1]["parameter_after"], 0.625)

    def test_amp_return_none_does_not_identify_a_skip(self) -> None:
        rows = amp_demo()["rows"]
        self.assertTrue(all(row["step_return_is_none"] for row in rows))
        self.assertIsNone(rows[1]["lr_used_by_optimizer"])
        self.assertEqual(rows[1]["parameter_before"], rows[1]["parameter_after"])

    def test_attempt_clock_is_a_different_policy(self) -> None:
        wrong = amp_demo(True)
        self.assertEqual(wrong["optimizer_calls"], 3)
        self.assertEqual(wrong["scheduler_last_epoch"], 4)
        self.assertEqual(wrong["rows"][2]["lr_used_by_optimizer"], 0.2)

    def test_seen_and_updated_tokens_are_distinct(self) -> None:
        final = clock_demo()[-1]["counters_after"]
        self.assertEqual(
            final,
            {
                "microbatches": 8,
                "windows": 4,
                "updates": 3,
                "seen_tokens": 24,
                "updated_tokens": 16,
            },
        )

    def test_zero_lr_still_executes_optimizer_step(self) -> None:
        result = zero_lr_demo()
        self.assertEqual(result["lr_used"], 0)
        self.assertTrue(result["parameter_unchanged"])
        self.assertEqual(result["optimizer_calls"], 1)
        self.assertEqual(result["scheduler_last_epoch"], 1)

    def test_trusted_serialization_restores_the_exact_trajectory(self) -> None:
        result = resume_demo()
        self.assertTrue(result["correct_tail_exactly_equal"])
        self.assertEqual(result["correct_restore"]["counters"]["updates"], 5)
        self.assertEqual(result["lambda_function_state"], [None])

    def test_wrong_restore_order_overwrites_optimizer_lr(self) -> None:
        result = resume_demo()
        right = result["correct_restore"]["before_next_update"]
        wrong = result["wrong_restore"]["before_next_update"]
        self.assertEqual(right["optimizer_lr"], 0.2)
        self.assertEqual(wrong["optimizer_lr"], 0.05)
        self.assertEqual(wrong["scheduler_reported_lr"], 0.2)
        self.assertNotEqual(
            result["correct_restore"]["tail"], result["wrong_restore"]["tail"]
        )

    def test_fixed_cpu_examples_preserve_rng(self) -> None:
        before = torch.get_rng_state().clone()
        order_demo()
        resume_demo()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
