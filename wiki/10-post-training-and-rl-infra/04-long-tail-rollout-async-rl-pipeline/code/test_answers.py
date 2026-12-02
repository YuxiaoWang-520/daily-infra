"""Unit tests for Section 10.04 exercises, reference answers, and CLI runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType

from answers import (
    analyze_canonical_sync_step,
    build_canonical_64_prompt_groups,
    build_heavy_tail_prompt_groups,
    evaluate_staleness_estimators,
    run_exercise1_suite,
    run_exercise2_suite,
    simulate_async_bounded_staleness,
    simulate_oversample_cancel,
    simulate_partial_rollout,
    simulate_sequence_vs_token_is,
    simulate_sync_barrier,
)
from exercises import PipelineSimConfig, StalenessEvalConfig

CODE_DIR = Path(__file__).resolve().parent


class TestExercise1RolloutSimulators(unittest.TestCase):
    """Tests for canonical long-tail math and the four RL pipeline simulators."""

    def setUp(self) -> None:
        self.heavy_groups = build_heavy_tail_prompt_groups(
            num_prompts=512,
            group_size=8,
            seed=42,
            straggler_prob=0.015,
            max_length=16000,
        )
        self.config = PipelineSimConfig(
            batch_prompts=32,
            group_size=8,
            rollout_slots=256,
            train_ticks=1000,
            sync_ticks=150,
            num_steps=10,
        )

    def test_canonical_64_prompt_exact_arithmetic(self) -> None:
        groups = build_canonical_64_prompt_groups()
        stats = analyze_canonical_sync_step(groups)
        self.assertEqual(stats.num_prompts, 64)
        self.assertEqual(stats.group_size, 8)
        self.assertEqual(stats.num_trajectories, 512)
        self.assertEqual(stats.median_length, 1000.0)
        self.assertEqual(stats.p95_length, 2500.0)
        self.assertEqual(stats.max_length, 16000)
        self.assertEqual(stats.total_tokens, 812000)
        self.assertAlmostEqual(stats.mean_length, 1585.9375, places=6)
        self.assertAlmostEqual(stats.slot_utilization, 812000 / (512 * 16000), places=9)
        self.assertAlmostEqual(
            stats.gpu_waste_fraction, 1.0 - 1585.9375 / 16000, places=9
        )
        self.assertEqual(stats.tail_after_p95_ticks, 13500)
        self.assertAlmostEqual(
            stats.tail_after_p95_time_fraction, 13500 / 16000, places=9
        )

    def test_sync_barrier_matches_canonical_utilization(self) -> None:
        groups = build_canonical_64_prompt_groups()
        cfg = PipelineSimConfig(
            batch_prompts=64,
            group_size=8,
            rollout_slots=512,
            train_ticks=2400,
            sync_ticks=200,
            num_steps=1,
        )
        res = simulate_sync_barrier(groups, cfg)
        self.assertEqual(res.total_ticks, 16000 + 2400 + 200)
        self.assertAlmostEqual(
            res.rollout_slot_utilization, 1585.9375 / 16000, places=9
        )
        self.assertAlmostEqual(
            res.rollout_bubble_fraction, 1.0 - 1585.9375 / 16000, places=9
        )
        self.assertEqual(res.wasted_token_fraction, 0.0)
        self.assertEqual(res.staleness_max, 0)
        self.assertEqual(res.mixed_policy_fraction, 0.0)
        self.assertIsInstance(res.staleness_histogram, MappingProxyType)

    def test_oversample_cancel_trades_speed_for_waste_and_length_bias(self) -> None:
        sync_res = simulate_sync_barrier(self.heavy_groups, self.config)
        over_res = simulate_oversample_cancel(
            self.heavy_groups, self.config, oversample_factor=1.5
        )
        self.assertLess(over_res.total_ticks, sync_res.total_ticks)
        self.assertGreater(over_res.wasted_token_fraction, 0.15)
        self.assertLess(over_res.length_bias_ratio, 0.92)
        self.assertEqual(over_res.staleness_max, 0)
        self.assertGreater(over_res.dropped_groups, 0)

    def test_partial_rollout_eliminates_waste_and_reduces_length_bias(self) -> None:
        sync_res = simulate_sync_barrier(self.heavy_groups, self.config)
        over_res = simulate_oversample_cancel(
            self.heavy_groups, self.config, oversample_factor=1.5
        )
        partial_res = simulate_partial_rollout(
            self.heavy_groups,
            self.config,
            prefetch_factor=1.5,
            resume_prefill_ratio=0.05,
        )
        self.assertLess(partial_res.total_ticks, sync_res.total_ticks)
        self.assertEqual(partial_res.wasted_token_fraction, 0.0)
        self.assertEqual(partial_res.dropped_groups, 0)
        self.assertGreater(partial_res.length_bias_ratio, over_res.length_bias_ratio)
        self.assertGreater(partial_res.mixed_policy_fraction, 0.0)

    def test_slot_constrained_no_false_mixed_policy_or_phantom_staleness(self) -> None:
        # 4 uniform groups of 4 trajectories = 16 trajectories, but only 8 slots
        # (slot-constrained: groups 2 & 3 wait in FIFO queue while groups 0 & 1 finish).
        groups = [(100, 100, 100, 100)] * 8
        cfg = PipelineSimConfig(
            batch_prompts=2,
            group_size=4,
            rollout_slots=8,
            train_ticks=50,
            sync_ticks=10,
            num_steps=3,
        )
        partial_res = simulate_partial_rollout(
            groups, cfg, prefetch_factor=2.0, resume_prefill_ratio=0.05
        )
        self.assertEqual(partial_res.mixed_policy_fraction, 0.0)
        self.assertEqual(partial_res.staleness_max, 0)

        # With train_ticks=150 > decode_len=100, groups 2&3 finish under v0 before
        # step 0 syncs at t=250, so no trajectory is interrupted across versions.
        async_uninterrupted_cfg = PipelineSimConfig(
            batch_prompts=2,
            group_size=4,
            rollout_slots=8,
            train_ticks=150,
            sync_ticks=10,
            num_steps=3,
        )
        async_uninterrupted = simulate_async_bounded_staleness(
            groups,
            async_uninterrupted_cfg,
            max_staleness=1,
            strategy="wait",
            prefetch_factor=2.0,
        )
        self.assertEqual(async_uninterrupted.mixed_policy_fraction, 0.0)
        self.assertLessEqual(async_uninterrupted.staleness_max, 1)

        # With train_ticks=50 < decode_len=100, step 0 syncs mid-decode of groups 2&3,
        # legitimately creating mixed-policy trajectories.
        async_interrupted = simulate_async_bounded_staleness(
            groups, cfg, max_staleness=1, strategy="wait", prefetch_factor=2.0
        )
        self.assertGreater(async_interrupted.mixed_policy_fraction, 0.0)
        self.assertLessEqual(async_interrupted.staleness_max, 1)

    def test_async_wait_minimal_6_group_pigeonhole_reproducer(self) -> None:
        # Minimal 6-group reproducer where fast v1 groups could steal batch slots
        # from slow v0 stragglers if cumulative pigeonhole capacity were unchecked.
        groups = [
            (50,),
            (50,),
            (400,),
            (400,),
            (10,),
            (10,),
        ]
        cfg = PipelineSimConfig(
            batch_prompts=2,
            group_size=1,
            rollout_slots=6,
            train_ticks=20,
            sync_ticks=5,
            num_steps=3,
        )
        res = simulate_async_bounded_staleness(
            groups, cfg, max_staleness=1, strategy="wait", prefetch_factor=2.0
        )
        self.assertEqual(res.steps_completed, 3)
        self.assertLessEqual(res.staleness_max, 1)
        self.assertEqual(res.dropped_groups, 0)
        self.assertTrue(all(k <= 1 for k in res.staleness_histogram))

    def test_async_wait_high_prefetch_s4_pf4_strict_bound(self) -> None:
        res = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=4,
            strategy="wait",
            prefetch_factor=4.0,
        )
        self.assertEqual(res.steps_completed, self.config.num_steps)
        self.assertLessEqual(res.staleness_max, 4)
        self.assertEqual(res.dropped_groups, 0)
        self.assertTrue(all(k <= 4 for k in res.staleness_histogram))

    def test_async_bounded_staleness_strict_bounds_and_scaling(self) -> None:
        sync_res = simulate_sync_barrier(self.heavy_groups, self.config)
        async_s0 = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=0,
            strategy="wait",
            prefetch_factor=1.0,
        )
        async_s1 = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=1,
            strategy="wait",
            prefetch_factor=2.0,
        )
        async_s2 = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=2,
            strategy="wait",
            prefetch_factor=2.0,
        )
        async_s4 = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=4,
            strategy="wait",
            prefetch_factor=2.5,
        )
        async_drop_s2 = simulate_async_bounded_staleness(
            self.heavy_groups,
            self.config,
            max_staleness=2,
            strategy="drop",
            prefetch_factor=2.0,
        )

        self.assertEqual(async_s0.total_ticks, sync_res.total_ticks)
        self.assertEqual(async_s0.staleness_max, 0)

        for bound, res in (
            (0, async_s0),
            (1, async_s1),
            (2, async_s2),
            (4, async_s4),
            (2, async_drop_s2),
        ):
            self.assertLessEqual(res.staleness_max, bound)
            self.assertTrue(all(k <= bound for k in res.staleness_histogram))
            self.assertEqual(res.steps_completed, self.config.num_steps)

        for res in (async_s0, async_s1, async_s2, async_s4):
            self.assertEqual(res.dropped_groups, 0)
            self.assertEqual(res.wasted_token_fraction, 0.0)

        self.assertGreater(
            async_s1.throughput_steps_per_10k_ticks,
            async_s0.throughput_steps_per_10k_ticks,
        )
        self.assertGreater(
            async_s4.throughput_steps_per_10k_ticks,
            async_s1.throughput_steps_per_10k_ticks,
        )
        self.assertLess(async_drop_s2.total_ticks, async_s2.total_ticks)
        self.assertGreater(async_drop_s2.dropped_groups, 0)

    def test_exercise1_input_validation_and_non_finite_floats(self) -> None:
        nan = float("nan")
        inf = float("inf")
        with self.assertRaises(ValueError):
            build_heavy_tail_prompt_groups(0)
        with self.assertRaises(ValueError):
            build_heavy_tail_prompt_groups(10, straggler_prob=1.0)
        with self.assertRaises(ValueError):
            build_heavy_tail_prompt_groups(10, straggler_prob=nan)
        with self.assertRaises(ValueError):
            analyze_canonical_sync_step([])
        with self.assertRaises(ValueError):
            simulate_oversample_cancel(
                self.heavy_groups, self.config, oversample_factor=0.9
            )
        with self.assertRaises(ValueError):
            simulate_oversample_cancel(
                self.heavy_groups, self.config, oversample_factor=nan
            )
        with self.assertRaises(ValueError):
            simulate_oversample_cancel(
                self.heavy_groups, self.config, oversample_factor=inf
            )
        with self.assertRaises(ValueError):
            simulate_partial_rollout(
                self.heavy_groups, self.config, prefetch_factor=0.5
            )
        with self.assertRaises(ValueError):
            simulate_partial_rollout(
                self.heavy_groups, self.config, resume_prefill_ratio=-0.01
            )
        with self.assertRaises(ValueError):
            simulate_partial_rollout(
                self.heavy_groups, self.config, prefetch_factor=nan
            )
        with self.assertRaises(ValueError):
            simulate_partial_rollout(
                self.heavy_groups, self.config, resume_prefill_ratio=inf
            )
        with self.assertRaises(ValueError):
            simulate_async_bounded_staleness(
                self.heavy_groups, self.config, max_staleness=-1
            )
        with self.assertRaises(ValueError):
            simulate_async_bounded_staleness(
                self.heavy_groups, self.config, max_staleness=2, strategy="invalid"
            )
        with self.assertRaises(ValueError):
            simulate_async_bounded_staleness(
                self.heavy_groups, self.config, max_staleness=2, prefetch_factor=nan
            )
        bad_cfg = PipelineSimConfig(
            batch_prompts=0,
            group_size=8,
            rollout_slots=64,
            train_ticks=100,
            sync_ticks=10,
            num_steps=1,
        )
        with self.assertRaises(ValueError):
            simulate_sync_barrier(self.heavy_groups, bad_cfg)


class TestExercise2StalenessAndIS(unittest.TestCase):
    """Tests for off-policy staleness drift, TIS/PPO/IcePop, and token vs seq IS."""

    def test_exact_kl_calibration_when_single_axis(self) -> None:
        cfg = StalenessEvalConfig(
            kl_per_step=0.05,
            precision_kl=0.0,
            minibatch_kl=0.002,
            num_trials=100,
        )
        res = evaluate_staleness_estimators(staleness=2, config=cfg)
        self.assertAlmostEqual(res.realized_kl_behav_to_prox, 0.10, places=5)
        self.assertAlmostEqual(res.realized_kl_prox_to_curr, 0.002, places=5)

    def test_staleness_trends_across_all_four_estimators(self) -> None:
        cfg = StalenessEvalConfig(num_trials=300, seed=1004)
        results = [
            evaluate_staleness_estimators(staleness=s, config=cfg)
            for s in (0, 1, 2, 4, 8)
        ]
        for prev, curr in zip(results, results[1:], strict=False):
            self.assertGreater(curr.chi2_divergence, prev.chi2_divergence)
            self.assertGreater(curr.unclipped_is_std, prev.unclipped_is_std)
            self.assertLess(curr.unclipped_is_ess, prev.unclipped_is_ess)
            self.assertGreater(
                curr.decoupled_icepop_oob_ratio, prev.decoupled_icepop_oob_ratio
            )

        r0, r8 = results[0], results[-1]
        self.assertLess(abs(r8.unclipped_is_bias), 0.12)
        self.assertEqual(r0.decoupled_icepop_oob_ratio, 0.0)
        self.assertGreater(r8.decoupled_icepop_oob_ratio, 0.20)
        self.assertLess(r8.decoupled_icepop_std, r8.decoupled_tis_std)
        self.assertGreater(abs(r8.decoupled_icepop_bias), abs(r8.decoupled_tis_bias))
        self.assertGreater(r8.decoupled_icepop_mse, r8.decoupled_tis_mse)

        for res in results[1:]:
            self.assertGreater(res.coupled_ppo_clipfrac, 0.25)
            self.assertLess(res.decoupled_tis_clipfrac, 0.05)
            self.assertLess(res.decoupled_tis_std, res.unclipped_is_std)
            self.assertGreater(res.decoupled_tis_ess, res.unclipped_is_ess)
            self.assertLess(res.decoupled_tis_mse, res.coupled_ppo_mse)

    def test_sequence_vs_token_is_precision_mismatch_and_non_negative_chi2(
        self,
    ) -> None:
        r_zero = simulate_sequence_vs_token_is(
            seq_length=32, per_token_logprob_std=0.0, num_sequences=8
        )
        self.assertEqual(r_zero.token_chi2, 0.0)
        self.assertEqual(r_zero.seq_chi2, 0.0)

        r_short = simulate_sequence_vs_token_is(
            seq_length=128, per_token_logprob_std=0.03
        )
        r_mid = simulate_sequence_vs_token_is(
            seq_length=1000, per_token_logprob_std=0.03
        )
        r_long = simulate_sequence_vs_token_is(
            seq_length=4000, per_token_logprob_std=0.03
        )

        for res in (r_short, r_mid, r_long):
            self.assertGreaterEqual(res.token_chi2, 0.0)
            self.assertGreaterEqual(res.seq_chi2, 0.0)

        self.assertGreater(r_short.token_is_ess, 0.99)
        self.assertGreater(r_long.token_is_ess, 0.99)
        self.assertGreater(r_short.seq_is_ess, r_mid.seq_is_ess)
        self.assertGreater(r_mid.seq_is_ess, r_long.seq_is_ess)
        self.assertLess(r_long.seq_is_ess, 0.25)
        self.assertGreater(r_long.seq_tis_ess, r_long.seq_is_ess)

    def test_exercise2_input_validation_and_saturation(self) -> None:
        nan = float("nan")
        inf = float("inf")
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(staleness=-1)
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(clip_eps=1.5)
            )
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(tis_cap=0.0)
            )
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(icepop_bounds=(3.0, 2.0))
            )
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(kl_per_step=nan)
            )
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(tis_cap=inf)
            )
        with self.assertRaises(ValueError):
            evaluate_staleness_estimators(
                staleness=1, config=StalenessEvalConfig(kl_per_step=1e4)
            )
        with self.assertRaises(ValueError):
            simulate_sequence_vs_token_is(seq_length=0)
        with self.assertRaises(ValueError):
            simulate_sequence_vs_token_is(seq_length=100, per_token_logprob_std=-0.1)
        with self.assertRaises(ValueError):
            simulate_sequence_vs_token_is(seq_length=100, per_token_logprob_std=nan)
        with self.assertRaises(ValueError):
            simulate_sequence_vs_token_is(seq_length=100, tis_cap=inf)


class TestRunnerAndSuites(unittest.TestCase):
    """Smoke tests for suite aggregation and run_answers.py safety guards."""

    def _run_cli(self, out_arg: str) -> subprocess.CompletedProcess[str]:
        runner = CODE_DIR / "run_answers.py"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(  # noqa: S603
            [sys.executable, str(runner), "--output-dir", out_arg],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_suites_return_expected_sections(self) -> None:
        e1 = run_exercise1_suite()
        e2 = run_exercise2_suite()
        self.assertIn("canonical_64_prompts", e1)
        self.assertGreaterEqual(len(e1["strategies"]), 8)
        self.assertEqual(len(e2["staleness_sweep"]), 5)
        self.assertEqual(len(e2["sequence_vs_token_precision_mismatch"]), 4)

    def test_run_answers_atomic_and_path_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "fresh_out"
            proc1 = self._run_cli(str(out_dir))
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
            payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1", payload)
            self.assertIn("exercise2", payload)
            # No stray temp files left behind after atomic publish.
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])

            # Refuses to overwrite existing results.json.
            self.assertNotEqual(self._run_cli(str(out_dir)).returncode, 0)

            # Rejects '..' path traversal.
            self.assertNotEqual(
                self._run_cli(str(tmp_path / "sub" / ".." / "escaped")).returncode, 0
            )

            # Rejects non-directory output path.
            file_path = tmp_path / "not_a_dir"
            file_path.write_text("x", encoding="utf-8")
            self.assertNotEqual(self._run_cli(str(file_path)).returncode, 0)

            # Rejects symlinked output directory and symlinked parent directory.
            real_dir = tmp_path / "real_target"
            real_dir.mkdir()
            link_dir = tmp_path / "symlink_out"
            link_dir.symlink_to(real_dir)
            self.assertNotEqual(self._run_cli(str(link_dir)).returncode, 0)
            self.assertNotEqual(self._run_cli(str(link_dir / "child")).returncode, 0)

            # Rejects symlinked results.json inside an existing directory.
            sym_res_dir = tmp_path / "sym_res_dir"
            sym_res_dir.mkdir()
            (sym_res_dir / "results.json").symlink_to(tmp_path / "dangling.json")
            self.assertNotEqual(self._run_cli(str(sym_res_dir)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
