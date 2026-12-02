"""Unit tests for Section 04.09 speculative decoding reference answers."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import answers
import exercises
import run_answers


class TestExercise1RejectionSampling(unittest.TestCase):
    """Verify exact lossless rejection sampling, naive bug, and KV rollback."""

    def test_textbook_three_token_example_exact_residual(self) -> None:
        p = (0.4, 0.4, 0.2)
        q = (0.6, 0.3, 0.1)
        report = answers.exact_marginal_distribution(p, q, resample_mode="residual")

        self.assertAlmostEqual(report.acceptance_prob, 0.8, places=12)
        self.assertAlmostEqual(report.rejection_prob, 0.2, places=12)
        for got, exp in zip(report.residual_p, (0.0, 0.5, 0.5), strict=True):
            self.assertAlmostEqual(got, exp, places=12)
        for got, exp in zip(report.output_p, p, strict=True):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertLess(report.max_abs_error, 1e-12)
        self.assertLess(report.total_variation_distance, 1e-12)

    def test_naive_resample_from_target_is_biased(self) -> None:
        p = (0.4, 0.4, 0.2)
        q = (0.6, 0.3, 0.1)
        report = answers.exact_marginal_distribution(p, q, resample_mode="naive_target")

        expected_biased = (0.48, 0.38, 0.14)
        for got, exp in zip(report.output_p, expected_biased, strict=True):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertAlmostEqual(report.max_abs_error, 0.08, places=12)
        self.assertGreater(report.total_variation_distance, 0.07)

    def test_onehot_greedy_draft_stays_lossless(self) -> None:
        p = (0.4, 0.4, 0.2)
        q_onehot = (1.0, 0.0, 0.0)
        report = answers.exact_marginal_distribution(
            p, q_onehot, resample_mode="residual"
        )

        self.assertAlmostEqual(report.acceptance_prob, 0.4, places=12)
        self.assertAlmostEqual(report.residual_p[0], 0.0, places=12)
        self.assertAlmostEqual(report.residual_p[1], 0.4 / 0.6, places=12)
        self.assertAlmostEqual(report.residual_p[2], 0.2 / 0.6, places=12)
        self.assertLess(report.max_abs_error, 1e-12)

    def test_identical_and_disjoint_distributions(self) -> None:
        p = (0.25, 0.5, 0.25)
        identical = answers.exact_marginal_distribution(p, p, resample_mode="residual")
        self.assertAlmostEqual(identical.acceptance_prob, 1.0, places=12)
        self.assertEqual(identical.residual_p, (0.0, 0.0, 0.0))
        self.assertLess(identical.max_abs_error, 1e-12)

        disjoint_p = (0.0, 0.3, 0.7)
        disjoint_q = (1.0, 0.0, 0.0)
        disjoint = answers.exact_marginal_distribution(
            disjoint_p, disjoint_q, resample_mode="residual"
        )
        self.assertAlmostEqual(disjoint.acceptance_prob, 0.0, places=12)
        self.assertLess(disjoint.max_abs_error, 1e-12)

    def test_randomized_vocab_losslessness(self) -> None:
        rng = random.Random(42)
        for vocab_size in (2, 5, 17, 64):
            raw_p = [rng.random() + 1e-6 for _ in range(vocab_size)]
            raw_q = [rng.random() + 1e-6 for _ in range(vocab_size)]
            p = [x / sum(raw_p) for x in raw_p]
            q = [x / sum(raw_q) for x in raw_q]
            report = answers.exact_marginal_distribution(p, q, resample_mode="residual")
            self.assertLess(report.max_abs_error, 1e-12)

    def test_verify_step_all_accepted_gives_bonus_and_zero_rollback(self) -> None:
        target_ps = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
        ]
        draft_ps = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]
        res = answers.verify_speculative_step(
            draft_tokens=(0, 1, 2),
            target_probs=target_ps,
            draft_probs=draft_ps,
            prefix_kv_len=10,
            rng=random.Random(0),
        )
        self.assertEqual(res.emitted_tokens, (0, 1, 2, 1))
        self.assertTrue(res.used_bonus_token)
        self.assertIsNone(res.first_rejected_pos)
        self.assertEqual(res.num_accepted_drafts, 3)
        self.assertEqual(res.num_rejected_drafts, 0)
        self.assertEqual(res.tentative_kv_len, 14)
        self.assertEqual(res.kv_len_after, 14)
        self.assertEqual(res.rolled_back_kv_slots, 0)

    def test_verify_step_pos0_and_mid_rejection_and_naive_mode(self) -> None:
        # Position-0 immediate rejection: last_confirmed KV slot stays valid,
        # all gamma draft slots are rolled back.
        pos0_target = [
            (0.0, 1.0, 0.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.5, 0.0),
        ]
        pos0_draft = [(1.0, 0.0, 0.0)] * 3
        res0 = answers.verify_speculative_step(
            draft_tokens=(0, 0, 0),
            target_probs=pos0_target,
            draft_probs=pos0_draft,
            prefix_kv_len=10,
            rng=random.Random(1),
        )
        self.assertEqual(res0.emitted_tokens, (1,))
        self.assertFalse(res0.used_bonus_token)
        self.assertEqual(res0.first_rejected_pos, 0)
        self.assertEqual(res0.num_accepted_drafts, 0)
        self.assertEqual(res0.num_rejected_drafts, 3)
        self.assertEqual(res0.kv_len_after, 11)
        self.assertEqual(res0.rolled_back_kv_slots, 3)

        # Position-1 rejection (accept d_0, reject d_1).
        mid_target = [
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.5, 0.0),
        ]
        res1 = answers.verify_speculative_step(
            draft_tokens=(0, 0, 0),
            target_probs=mid_target,
            draft_probs=pos0_draft,
            prefix_kv_len=10,
            rng=random.Random(1),
        )
        self.assertEqual(res1.emitted_tokens, (0, 2))
        self.assertEqual(res1.first_rejected_pos, 1)
        self.assertEqual(res1.num_accepted_drafts, 1)
        self.assertEqual(res1.num_rejected_drafts, 2)
        self.assertEqual(res1.kv_len_after, 12)
        self.assertEqual(res1.rolled_back_kv_slots, 2)

        # Under one-hot draft q=(1, 0) and p=(0.4, 0.6):
        # - residual mode NEVER re-emits rejected token 0 on rejection;
        # - naive_target mode DOES re-emit rejected token 0 (~40% of rejections).
        rng_res = random.Random(123)
        rng_naive = random.Random(123)
        naive_reemitted_zero = 0
        naive_rejections = 0
        for _ in range(200):
            r_res = answers.verify_speculative_step(
                draft_tokens=(0,),
                target_probs=((0.4, 0.6), (0.5, 0.5)),
                draft_probs=((1.0, 0.0),),
                prefix_kv_len=5,
                rng=rng_res,
                resample_mode="residual",
            )
            if r_res.first_rejected_pos == 0:
                self.assertEqual(r_res.emitted_tokens, (1,))
                self.assertEqual(r_res.kv_len_after, 6)
                self.assertEqual(r_res.rolled_back_kv_slots, 1)

            r_naive = answers.verify_speculative_step(
                draft_tokens=(0,),
                target_probs=((0.4, 0.6), (0.5, 0.5)),
                draft_probs=((1.0, 0.0),),
                prefix_kv_len=5,
                rng=rng_naive,
                resample_mode="naive_target",
            )
            if r_naive.first_rejected_pos == 0:
                naive_rejections += 1
                self.assertEqual(r_naive.kv_len_after, 6)
                if r_naive.emitted_tokens == (0,):
                    naive_reemitted_zero += 1
        self.assertGreater(naive_rejections, 50)
        self.assertGreater(naive_reemitted_zero, 10)

    def test_monte_carlo_single_and_markov_multi_step_lossless(self) -> None:
        mc_res = answers.simulate_single_position_mc(
            (0.4, 0.4, 0.2),
            (0.6, 0.3, 0.1),
            num_trials=80_000,
            seed=7,
            resample_mode="residual",
        )
        self.assertLess(mc_res.tv_distance_vs_target, 0.006)

        # Identical distributions in MC have zero residual mass and must still succeed.
        mc_same = answers.simulate_single_position_mc(
            (0.4, 0.6),
            (0.4, 0.6),
            num_trials=500,
            seed=7,
            resample_mode="residual",
        )
        self.assertAlmostEqual(mc_same.empirical_acceptance_rate, 1.0, places=12)

        mc_bug = answers.simulate_single_position_mc(
            (0.4, 0.4, 0.2),
            (0.6, 0.3, 0.1),
            num_trials=80_000,
            seed=7,
            resample_mode="naive_target",
        )
        self.assertGreater(mc_bug.tv_distance_vs_target, 0.06)
        self.assertLess(mc_bug.max_abs_error_vs_analytical, 0.008)

        seq = answers.simulate_markov_sequence_verification(
            ((0.4, 0.4, 0.2), (0.2, 0.5, 0.3), (0.3, 0.2, 0.5)),
            ((0.6, 0.3, 0.1), (0.35, 0.45, 0.2), (0.15, 0.35, 0.5)),
            gamma=3,
            target_new_tokens=8,
            num_episodes=8_000,
            seed=99,
            resample_mode="residual",
        )
        self.assertLess(seq.step1_tv_distance, 0.015)
        self.assertLess(seq.step2_tv_distance, 0.015)

    def test_exercise1_and_markov_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            answers.validate_distribution([], "empty")
        with self.assertRaises(ValueError):
            answers.validate_distribution([0.5, 0.6], "bad_sum")
        with self.assertRaises(ValueError):
            answers.validate_distribution([-0.1, 1.1], "negative")
        with self.assertRaises(ValueError):
            answers.exact_marginal_distribution([0.5, 0.5], [1.0])
        with self.assertRaises(ValueError):
            answers.verify_speculative_step(
                draft_tokens=(0,),
                target_probs=((1.0,),),
                draft_probs=((1.0,),),
                prefix_kv_len=0,
                rng=random.Random(0),
            )
        with self.assertRaises(ValueError):
            answers.verify_speculative_step(
                draft_tokens=(),
                target_probs=((1.0,),),
                draft_probs=(),
                prefix_kv_len=0,
                rng=random.Random(0),
            )
        with self.assertRaises(ValueError):
            answers.verify_speculative_step(
                draft_tokens=(0,),
                target_probs=((0.5, 0.5), (0.5, 0.5)),
                draft_probs=((0.5, 0.5),),
                prefix_kv_len=-1,
                rng=random.Random(0),
            )
        with self.assertRaises(ValueError):
            answers.verify_speculative_step(
                draft_tokens=(2,),
                target_probs=((0.5, 0.5), (0.5, 0.5)),
                draft_probs=((0.5, 0.5),),
                prefix_kv_len=0,
                rng=random.Random(0),
            )
        with self.assertRaises(ValueError):
            answers.verify_speculative_step(
                draft_tokens=(0,),
                target_probs=((0.5, 0.5), (0.5, 0.5)),
                draft_probs=((0.5, 0.5), (0.5, 0.5)),
                prefix_kv_len=0,
                rng=random.Random(0),
            )
        # Markov transition & boundary validation.
        with self.assertRaises(ValueError):
            answers.simulate_markov_sequence_verification((), ())
        with self.assertRaises(ValueError):
            answers.simulate_markov_sequence_verification(
                ((0.5, 0.5), (0.5, 0.5)),
                ((0.5, 0.5), (0.5, 0.5)),
                target_new_tokens=1,
            )
        with self.assertRaises(ValueError):
            answers.simulate_markov_sequence_verification(
                ((0.5, 0.5, 0.0), (0.5, 0.5, 0.0)),
                ((0.5, 0.5, 0.0), (0.5, 0.5, 0.0)),
            )
        with self.assertRaises(ValueError):
            answers.simulate_markov_sequence_verification(
                ((0.5, 0.5), (0.5, 0.5)),
                ((0.5, 0.5), (0.5, 0.5)),
                start_token=2,
            )


class TestExercise2SpeedupAndCrossover(unittest.TestCase):
    """Verify Theorem 3.8 speedup, Roofline crossover, and dynamic schedule."""

    def setUp(self) -> None:
        self.spec = exercises.HardwareModelSpec(
            target_params=14e9,
            bytes_per_param=2.0,
            effective_peak_tflops=512.0,
            effective_hbm_bw_gb_s=2560.0,
            draft_param_ratio=0.05,
            kv_bytes_per_req=0.0,
        )

    def test_expected_tokens_and_theorem38_boundaries(self) -> None:
        self.assertAlmostEqual(answers.expected_tokens_per_step(0.0, 4), 1.0, places=12)
        self.assertAlmostEqual(answers.expected_tokens_per_step(1.0, 4), 5.0, places=12)
        self.assertAlmostEqual(
            answers.expected_tokens_per_step(0.75, 0), 1.0, places=12
        )
        # Near alpha -> 1.0 avoids 0/0 cancellation.
        near_one = 1.0 - 1e-10
        expected_near_one = math.fsum(near_one**k for k in range(5))
        self.assertAlmostEqual(
            answers.expected_tokens_per_step(near_one, 4),
            expected_near_one,
            places=12,
        )
        expected = (1.0 - 0.75**5) / 0.25
        self.assertAlmostEqual(
            answers.expected_tokens_per_step(0.75, 4), expected, places=12
        )
        self.assertAlmostEqual(
            answers.ideal_speedup(0.75, 4, 0.05),
            expected / (4 * 0.05 + 1.0),
            places=12,
        )

    def test_optimal_gamma_disables_when_cost_exceeds_acceptance(self) -> None:
        g_off, s_off = answers.optimal_gamma_ideal(alpha=0.10, cost_ratio=0.15)
        self.assertEqual(g_off, 0)
        self.assertAlmostEqual(s_off, 1.0, places=12)

        g_zero, s_zero = answers.optimal_gamma_ideal(
            alpha=0.80, cost_ratio=0.05, max_gamma=0
        )
        self.assertEqual(g_zero, 0)
        self.assertAlmostEqual(s_zero, 1.0, places=12)

        g_on, s_on = answers.optimal_gamma_ideal(alpha=0.80, cost_ratio=0.05)
        self.assertGreater(g_on, 1)
        self.assertGreater(s_on, 2.5)

    def test_roofline_small_batch_matches_theorem38_and_large_batch_slows_down(
        self,
    ) -> None:
        self.assertAlmostEqual(answers.ridge_point_tokens(self.spec), 200.0, places=9)

        pt_base = answers.evaluate_batch_speedup(
            self.spec, batch_size=8, gamma=0, alpha=0.75
        )
        self.assertEqual(pt_base.gamma, 0)
        self.assertAlmostEqual(pt_base.effective_speedup, 1.0, places=12)
        self.assertEqual(pt_base.draft_total_ms, 0.0)

        pt_small = answers.evaluate_batch_speedup(
            self.spec, batch_size=1, gamma=4, alpha=0.75
        )
        self.assertEqual(pt_small.baseline_regime, "memory_bound")
        self.assertEqual(pt_small.verify_regime, "memory_bound")
        self.assertAlmostEqual(
            pt_small.effective_speedup,
            answers.ideal_speedup(0.75, 4, 0.05),
            places=9,
        )

        pt_ridge = answers.evaluate_batch_speedup(
            self.spec, batch_size=40, gamma=4, alpha=0.75
        )
        self.assertAlmostEqual(
            pt_ridge.effective_speedup, pt_small.effective_speedup, places=9
        )

        pt_slow = answers.evaluate_batch_speedup(
            self.spec, batch_size=128, gamma=4, alpha=0.75
        )
        self.assertEqual(pt_slow.baseline_regime, "memory_bound")
        self.assertEqual(pt_slow.verify_regime, "compute_bound")
        self.assertLess(pt_slow.effective_speedup, 1.0)

        pt_huge = answers.evaluate_batch_speedup(
            self.spec, batch_size=256, gamma=4, alpha=0.75
        )
        self.assertEqual(pt_huge.baseline_regime, "compute_bound")
        self.assertEqual(pt_huge.verify_regime, "compute_bound")
        compute_bound_ceiling = answers.expected_tokens_per_step(0.75, 4) / 5.0
        self.assertLess(pt_huge.effective_speedup, compute_bound_ceiling)
        self.assertLess(compute_bound_ceiling, 1.0)

    def test_crossover_and_dynamic_schedule_structure(self) -> None:
        cross = answers.find_crossover_batch_size(self.spec, gamma=4, alpha=0.75)
        self.assertEqual(cross, 115)

        schedule = answers.build_dynamic_sd_schedule(
            self.spec, alpha=0.75, max_batch_size=256, max_gamma=8
        )
        self.assertEqual(schedule[0][0], 1)
        self.assertEqual(schedule[-1][1], 256)
        for prev, nxt in itertools.pairwise(schedule):
            self.assertEqual(prev[1] + 1, nxt[0])
            self.assertGreaterEqual(prev[2], nxt[2])
        self.assertGreater(schedule[0][2], 0)
        self.assertEqual(schedule[-1][2], 0)

    def test_exercise2_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            answers.expected_tokens_per_step(1.1, 3)
        with self.assertRaises(ValueError):
            answers.ideal_speedup(0.8, 3, -0.01)
        with self.assertRaises(ValueError):
            answers.optimal_gamma_ideal(1.5, 0.05, max_gamma=0)
        with self.assertRaises(ValueError):
            answers.optimal_gamma_ideal(0.8, -0.1, max_gamma=0)
        with self.assertRaises(ValueError):
            answers.evaluate_batch_speedup(self.spec, batch_size=0, gamma=4, alpha=0.8)
        with self.assertRaises(ValueError):
            answers.find_crossover_batch_size(self.spec, gamma=0, alpha=0.8)
        with self.assertRaises(ValueError):
            answers.find_crossover_batch_size(
                self.spec, gamma=4, alpha=0.8, max_batch_size=0
            )
        with self.assertRaises(ValueError):
            answers.find_crossover_batch_size(self.spec, gamma=4, alpha=-0.1)
        with self.assertRaises(ValueError):
            answers.build_dynamic_sd_schedule(
                self.spec, alpha=1.2, max_batch_size=16, max_gamma=0
            )
        with self.assertRaises(ValueError):
            answers.build_dynamic_sd_schedule(
                self.spec, alpha=0.75, max_batch_size=0, max_gamma=4
            )
        bad_spec = exercises.HardwareModelSpec(
            target_params=14e9,
            bytes_per_param=2.0,
            effective_peak_tflops=math.nan,
            effective_hbm_bw_gb_s=2560.0,
            draft_param_ratio=0.05,
        )
        with self.assertRaises(ValueError):
            answers.ridge_point_tokens(bad_spec)

    def test_acceptance_probability_and_kv_traffic_shift(self) -> None:
        self.assertAlmostEqual(
            answers.acceptance_probability((0.4, 0.4, 0.2), (0.6, 0.3, 0.1), 0),
            2.0 / 3.0,
            places=12,
        )
        self.assertAlmostEqual(
            answers.acceptance_probability((0.4, 0.4, 0.2), (0.6, 0.3, 0.1), 1),
            1.0,
            places=12,
        )
        self.assertEqual(
            answers.acceptance_probability((0.4, 0.6), (1.0, 0.0), 1),
            0.0,
        )
        with self.assertRaises(ValueError):
            answers.acceptance_probability((0.5, 0.5), (0.5, 0.5), 2)

        spec_mod_kv = exercises.HardwareModelSpec(
            target_params=14e9,
            bytes_per_param=2.0,
            effective_peak_tflops=512.0,
            effective_hbm_bw_gb_s=2560.0,
            draft_param_ratio=0.05,
            kv_bytes_per_req=64e6,
        )
        cross_no_kv = answers.find_crossover_batch_size(self.spec, gamma=4, alpha=0.75)
        cross_mod_kv = answers.find_crossover_batch_size(
            spec_mod_kv, gamma=4, alpha=0.75
        )
        if cross_no_kv is None or cross_mod_kv is None:
            self.fail(
                f"Expected finite crossovers, got {cross_no_kv} and {cross_mod_kv}"
            )
        self.assertGreater(cross_mod_kv, cross_no_kv)

        spec_long_kv = exercises.HardwareModelSpec(
            target_params=14e9,
            bytes_per_param=2.0,
            effective_peak_tflops=512.0,
            effective_hbm_bw_gb_s=2560.0,
            draft_param_ratio=0.05,
            kv_bytes_per_req=256e6,
        )
        pt_long_kv = answers.evaluate_batch_speedup(
            spec_long_kv, batch_size=256, gamma=4, alpha=0.75
        )
        self.assertEqual(pt_long_kv.baseline_regime, "memory_bound")
        self.assertGreater(pt_long_kv.effective_speedup, 1.0)

    def test_all_eight_starter_stubs_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            exercises.residual_distribution((0.5, 0.5), (0.5, 0.5))
        with self.assertRaises(NotImplementedError):
            exercises.exact_marginal_distribution((0.5, 0.5), (0.5, 0.5))
        with self.assertRaises(NotImplementedError):
            exercises.verify_speculative_step(
                (0,), ((1.0,), (1.0,)), ((1.0,),), prefix_kv_len=0, rng=random.Random(0)
            )
        with self.assertRaises(NotImplementedError):
            exercises.expected_tokens_per_step(0.8, 4)
        with self.assertRaises(NotImplementedError):
            exercises.ideal_speedup(0.8, 4, 0.05)
        with self.assertRaises(NotImplementedError):
            exercises.optimal_gamma_ideal(0.8, 0.05)
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_batch_speedup(self.spec, 1, 4, 0.8)
        with self.assertRaises(NotImplementedError):
            exercises.build_dynamic_sd_schedule(self.spec, 0.8, 16)


class TestCLIRunner(unittest.TestCase):
    """Smoke-test run_answers CLI output generation and symlink guards."""

    def test_cli_writes_valid_json_and_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertIn("[Exercise 1]", buf.getvalue())
            self.assertIn("[Exercise 2]", buf.getvalue())
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)
            self.assertEqual(
                data["exercise2"]["crossover_batch_size_alpha075_gamma4"], 115
            )

            # Symlinked --output-dir must be rejected.
            link_dir = tmp_path / "link_dir"
            link_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(link_dir)])

            # Symlinked results.json must be rejected.
            bad_dir = tmp_path / "bad_dir"
            bad_dir.mkdir()
            (bad_dir / "results.json").symlink_to(out_file)
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(bad_dir)])


if __name__ == "__main__":
    unittest.main()
