"""Analytic contracts, independent expected values and actual CPU optimizers."""

import math
import unittest

import torch

from answers import AdamState, adam_step, state_budget
from runtime_demo import (
    decay_schedule_probe,
    precision_probe,
    state_inventory,
    torch_trace,
    zero_grad_probe,
)


class MathTests(unittest.TestCase):
    def test_first_step_and_bias_correction(self):
        r = adam_step(1, 2, AdamState())
        self.assertEqual(r.state.step, 1)
        self.assertAlmostEqual(r.state.m, 0.2)
        self.assertAlmostEqual(r.state.v, 0.004)
        self.assertAlmostEqual(r.m_hat, 2)
        self.assertAlmostEqual(r.v_hat, 4)
        self.assertAlmostEqual(r.decay_delta, 0.01)
        self.assertAlmostEqual(r.parameter, 0.8900000005, places=10)

    def test_zero_gradient_distinguishes_l2_and_adamw(self):
        decoupled = adam_step(1, 0, AdamState())
        coupled = adam_step(1, 0, AdamState(), decoupled=False)
        self.assertAlmostEqual(decoupled.parameter, 0.99)
        self.assertAlmostEqual(coupled.parameter, 0.90000001, places=8)
        self.assertEqual(decoupled.state.m, 0)
        self.assertGreater(coupled.state.m, 0)

    def test_weight_decay_excluded_from_adamw_moments(self):
        first = adam_step(2, 0.5, AdamState(), weight_decay=0)
        second = adam_step(2, 0.5, AdamState(), weight_decay=0.2)
        self.assertEqual(first.state, second.state)
        self.assertNotEqual(first.parameter, second.parameter)

    def test_none_preserves_state_and_parameter(self):
        state = AdamState(step=7, m=0.2, v=0.3)
        result = adam_step(2, None, state)
        self.assertFalse(result.applied)
        self.assertIs(result.state, state)
        self.assertEqual(result.parameter, 2)

    def test_zero_gradient_can_move_via_old_momentum(self):
        first = adam_step(1, 1, AdamState(), weight_decay=0)
        second = adam_step(first.parameter, 0, first.state, weight_decay=0)
        self.assertLess(second.parameter, first.parameter)
        self.assertGreater(second.state.m, 0)

    def test_constant_gradient_bias_correction(self):
        parameter, state = 1.0, AdamState()
        for _ in range(8):
            r = adam_step(parameter, 0.25, state, weight_decay=0)
            self.assertAlmostEqual(r.m_hat, 0.25)
            self.assertAlmostEqual(r.v_hat, 0.25**2)
            parameter, state = r.parameter, r.state

    def test_invalid_scalar_inputs(self):
        for parameter, gradient in ((math.inf, 1), (1, math.nan)):
            with self.assertRaises(ValueError):
                adam_step(parameter, gradient, AdamState())
        with self.assertRaises(TypeError):
            adam_step(True, 1, AdamState())
        with self.assertRaises(TypeError):
            adam_step(1, False, AdamState())
        for kwargs in (
            {"lr": -1},
            {"eps": 0},
            {"betas": (1, 0.9)},
            {"weight_decay": -1},
        ):
            with self.assertRaises(ValueError):
                adam_step(1, 1, AdamState(), **kwargs)
        with self.assertRaises(TypeError):
            adam_step(1, 1, AdamState(), decoupled=1)

    def test_invalid_state_and_finite_intermediate_overflow(self):
        for state in (AdamState(step=-1), AdamState(v=-1), AdamState(m=math.inf)):
            with self.assertRaises(ValueError):
                adam_step(1, 1, state)
        with self.assertRaises(TypeError):
            adam_step(1, 1, AdamState(step=True))
        for gradient in (1e308, 10**1000):
            with self.assertRaises(ValueError):
                adam_step(1, gradient, AdamState())

    def test_budget_decimal_and_binary_units(self):
        r = state_budget(1_000_000_000)
        self.assertEqual(r["total_bytes"], 16_000_000_000)
        self.assertAlmostEqual(r["total_bytes"] / 2**30, 14.9011611938)
        self.assertEqual(state_budget(8, amsgrad=True)["total_bytes"], 160)
        self.assertEqual(state_budget(0)["total_bytes"], 0)

    def test_budget_separate_master_copy(self):
        r = state_budget(
            8,
            parameter_element_bytes=2,
            gradient_element_bytes=2,
            master_element_bytes=4,
        )
        self.assertEqual(r["total_bytes"], 128)
        self.assertEqual(r["master_bytes"], 32)
        self.assertEqual(r["first_moment_bytes"], 32)

    def test_budget_rejects_invalid_inputs(self):
        for value in (-1, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                state_budget(value)
        with self.assertRaises(TypeError):
            state_budget(True)
        with self.assertRaises(ValueError):
            state_budget(8, parameter_element_bytes=0)
        with self.assertRaises(TypeError):
            state_budget(8, amsgrad=1)


class RuntimeTests(unittest.TestCase):
    def assert_trace_matches_math(self, kind):
        gradients = [0.1, 0, None, -2, 0.3]
        result = torch_trace(gradients, optimizer_kind=kind)
        parameter, state = 1.0, AdamState()
        for gradient, actual in zip(gradients, result["records"], strict=True):
            expected = adam_step(
                parameter, gradient, state, decoupled=(kind == "adamw")
            )
            self.assertAlmostEqual(actual["parameter"], expected.parameter, places=12)
            self.assertEqual(actual["step"], expected.state.step)
            if actual["m"] is not None:
                self.assertAlmostEqual(actual["m"], expected.state.m, places=12)
                self.assertAlmostEqual(actual["v"], expected.state.v, places=12)
            parameter, state = expected.parameter, expected.state

    def test_real_adamw_matches_scalar_reference(self):
        self.assert_trace_matches_math("adamw")

    def test_real_coupled_adam_matches_scalar_reference(self):
        self.assert_trace_matches_math("adam")

    def test_none_before_first_step_does_not_allocate_state(self):
        r = torch_trace([None])["records"][0]
        self.assertEqual((r["parameter"], r["step"], r["state_tensors"]), (1, 0, 0))

    def test_zero_first_step_allocates_and_decays(self):
        r = torch_trace([0])["records"][0]
        self.assertAlmostEqual(r["parameter"], 0.99)
        self.assertEqual((r["step"], r["state_tensors"]), (1, 3))
        self.assertEqual((r["m"], r["v"]), (0, 0))

    def test_none_after_history_preserves_all_state(self):
        r = torch_trace([1, None])["records"]
        for key in ("parameter", "step", "m", "v"):
            self.assertEqual(r[0][key], r[1][key])

    def test_zero_after_history_moves_parameter(self):
        r = torch_trace([1, 0])["records"]
        self.assertLess(r[1]["parameter"], r[0]["parameter"])
        self.assertEqual([x["step"] for x in r], [1, 2])

    def test_public_optimizer_state_roundtrip(self):
        gradients = [1, 0, None, -0.5, 0.2]
        baseline = torch_trace(gradients)
        for boundary in (0, 1, 2, 3, 5):
            resumed = torch_trace(gradients, restore_after=boundary)
            self.assertEqual(resumed["records"], baseline["records"])

    def test_weights_only_restore_changes_future_update(self):
        gradients = [1, -0.5, 0.25, 0.1]
        baseline = torch_trace(gradients)
        wrong = torch_trace(gradients, restore_after=2, restore_optimizer=False)
        self.assertNotAlmostEqual(
            wrong["records"][-1]["parameter"],
            baseline["records"][-1]["parameter"],
            places=8,
        )
        self.assertEqual(wrong["records"][-1]["step"], 2)

    def test_fp32_state_dtype_and_logical_bytes(self):
        r = state_inventory("float32")
        self.assertEqual(r["state_before_first_step"], 0)
        self.assertEqual(r["logical_bytes_including_step"], 132)
        self.assertEqual(r["state"]["exp_avg"]["dtype"], "torch.float32")
        self.assertEqual(r["state"]["step"]["device"], "cpu")

    def test_bf16_parameters_get_bf16_moments_in_this_path(self):
        r = state_inventory("bfloat16")
        self.assertEqual(r["logical_bytes_including_step"], 68)
        self.assertEqual(r["state"]["exp_avg"]["dtype"], "torch.bfloat16")
        self.assertEqual(r["state"]["exp_avg_sq"]["dtype"], "torch.bfloat16")

    def test_amsgrad_has_one_extra_parameter_shaped_state(self):
        r = state_inventory("float32", amsgrad=True)
        self.assertEqual(r["logical_bytes_including_step"], 164)
        self.assertEqual(r["state"]["max_exp_avg_sq"]["numel"], 8)

    def test_small_bf16_updates_are_lost(self):
        r = precision_probe()
        self.assertEqual(r["direct_bf16"], 1)
        self.assertLess(r["fp32_parameter"], 0.991)
        self.assertGreater(r["fp32_parameter"], 0.989)

    def test_master_update_accumulates_before_copy_rounding(self):
        r = precision_probe()
        self.assertEqual(r["master_fp32"], r["fp32_parameter"])
        self.assertEqual(r["master_bf16_copy"], 0.98828125)
        self.assertEqual(r["master_moment_dtype"], "torch.float32")

    def test_decay_schedule_still_depends_on_learning_rate(self):
        r = decay_schedule_probe()
        self.assertAlmostEqual(r["actual"], 0.99 * 0.995)
        self.assertAlmostEqual(r["actual"], r["product_formula"])
        self.assertEqual(r["parameter_steps"], 3)

    def test_zero_grad_false_does_not_materialize_missing_gradient(self):
        r = zero_grad_probe()
        self.assertTrue(r["none_stays_none_after_zero_grad_false"])
        self.assertTrue(r["zero_gradient_step_changes_parameter"])
        self.assertTrue(r["none_gradient_step_preserves_parameter"])
        self.assertEqual(r["parameter_steps"], [1, 2, 2])

    def test_explicit_cpu_under_meta_default(self):
        with torch.device("meta"):
            self.assertEqual(torch_trace([1])["device"], "cpu")
            self.assertEqual(state_inventory("bfloat16")["parameter"]["device"], "cpu")
            self.assertEqual(precision_probe()["direct_bf16"], 1)

    def test_fixed_examples_do_not_consume_default_rng(self):
        before = torch.get_rng_state().clone()
        torch_trace([1, None])
        state_inventory("float32")
        precision_probe()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_runtime_input_boundaries(self):
        with self.assertRaises(TypeError):
            torch_trace([True])
        with self.assertRaises(ValueError):
            torch_trace([math.inf])
        with self.assertRaises(ValueError):
            torch_trace([1], optimizer_kind="unknown")
        with self.assertRaises(TypeError):
            torch_trace([1], restore_after=True)
        with self.assertRaises(ValueError):
            torch_trace([1], restore_after=2)
        with self.assertRaises(ValueError):
            state_inventory("int32")
        self.assertEqual(torch_trace([])["records"], [])


if __name__ == "__main__":
    unittest.main()
