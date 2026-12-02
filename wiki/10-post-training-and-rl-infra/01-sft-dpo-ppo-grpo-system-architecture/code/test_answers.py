"""Unit tests for Section 10.01 post-training & RL system exercises and answers."""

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
from typing import Any, cast

import torch

import answers as ans_mod
import exercises as ex_stubs
from answers import (
    analyze_post_training_step,
    compute_dpo_loss,
    compute_gae_advantage_return,
    compute_grpo_outcome_advantage,
    compute_kl_penalty,
    compute_ppo_clipped_policy_loss,
    run_exercise1_suite,
    run_exercise2_suite,
)
from exercises import ClusterSpec, ModelSpec, WorkloadSpec

CODE_DIR = Path(__file__).resolve().parent
PUBLIC_EXERCISE_FUNCTIONS = (
    "compute_gae_advantage_return",
    "compute_ppo_clipped_policy_loss",
    "compute_grpo_outcome_advantage",
    "compute_kl_penalty",
    "compute_dpo_loss",
    "analyze_post_training_step",
)


def _run_cli(output_arg: str) -> subprocess.CompletedProcess[str]:
    """Run run_answers.py with bytecode disabled so __pycache__ is never created."""
    runner = CODE_DIR / "run_answers.py"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, str(runner), "--output-dir", output_arg],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestApiParity(unittest.TestCase):
    """Lock 100% public signature parity between exercises.py and answers.py."""

    def test_public_function_signatures_match_exactly(self) -> None:
        for fn_name in PUBLIC_EXERCISE_FUNCTIONS:
            stub_sig = inspect.signature(getattr(ex_stubs, fn_name))
            ans_sig = inspect.signature(getattr(ans_mod, fn_name))
            self.assertEqual(
                stub_sig,
                ans_sig,
                msg=f"Signature mismatch for {fn_name}: {stub_sig} != {ans_sig}",
            )


class TestExercise1Algorithms(unittest.TestCase):
    """Verify exact PPO GAE/Clip, GRPO Advantage/k3-KL, and DPO pairwise loss."""

    def test_grpo_hand_worked_verl_sample_std_and_drgrpo(self) -> None:
        rewards = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
        mask = torch.tensor(
            [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]],
            dtype=torch.float64,
        )
        # Population std (0.5): exact [+1, -1, +1, -1]
        adv_pop = compute_grpo_outcome_advantage(
            rewards, [0, 0, 0, 0], mask, eps=1e-12, unbiased_std=False
        )
        for row_idx, exp_val in enumerate((1.0, -1.0, 1.0, -1.0)):
            for col_idx in range(3):
                expected = exp_val if mask[row_idx, col_idx] > 0 else 0.0
                self.assertAlmostEqual(
                    float(adv_pop[row_idx, col_idx].item()), expected, places=9
                )

        # verl Bessel-corrected sample std (sqrt(1/3) ~ 0.577350): +-0.866024
        adv_verl = compute_grpo_outcome_advantage(
            rewards, [0, 0, 0, 0], mask, eps=1e-6, unbiased_std=True
        )
        expected_sample = 0.5 / (math.sqrt(1.0 / 3.0) + 1e-6)
        self.assertAlmostEqual(float(adv_verl[0, 0].item()), expected_sample, places=6)
        self.assertAlmostEqual(float(adv_verl[1, 0].item()), -expected_sample, places=6)
        self.assertAlmostEqual(float(adv_verl[0, 2].item()), 0.0, places=9)

        # Dr.GRPO (norm_by_std=False): centered only -> [+0.5, -0.5, +0.5, -0.5]
        adv_dr = compute_grpo_outcome_advantage(
            rewards, [0, 0, 0, 0], mask, norm_by_std=False
        )
        self.assertAlmostEqual(float(adv_dr[0, 0].item()), 0.5, places=9)
        self.assertAlmostEqual(float(adv_dr[1, 0].item()), -0.5, places=9)
        self.assertAlmostEqual(float(adv_dr[0, 2].item()), 0.0, places=9)

    def test_grpo_integer_scores_promote_to_float_instead_of_truncating(self) -> None:
        int_scores = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
        mask = torch.ones((4, 2), dtype=torch.bool)
        adv = compute_grpo_outcome_advantage(
            int_scores, [0, 0, 0, 0], mask, eps=1e-6, unbiased_std=True
        )
        self.assertTrue(adv.is_floating_point())
        expected_sample = 0.5 / (math.sqrt(1.0 / 3.0) + 1e-6)
        self.assertAlmostEqual(float(adv[0, 0].item()), expected_sample, places=5)
        self.assertAlmostEqual(float(adv[1, 0].item()), -expected_sample, places=5)

    def test_grpo_zero_std_constant_group_and_guards(self) -> None:
        rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        group_ids = [0, 0, 0, 0, 1, 1, 2]
        mask = torch.ones((7, 2), dtype=torch.float64)
        adv = compute_grpo_outcome_advantage(
            rewards, group_ids, mask, eps=1e-6, unbiased_std=False
        )
        self.assertTrue(bool(torch.isfinite(adv).all().item()))
        for idx in range(6):
            self.assertAlmostEqual(float(adv[idx, 0].item()), 0.0, places=12)
        self.assertAlmostEqual(float(adv[6, 0].item()), 1.0 / (1.0 + 1e-6), places=6)

        with self.assertRaises(ValueError):
            compute_grpo_outcome_advantage(
                torch.tensor([1.0, 0.0]), [0, 0], torch.ones((2, 0))
            )
        with self.assertRaises(ValueError):
            compute_grpo_outcome_advantage(
                torch.tensor([1.0, 0.0]), [0, 0], torch.tensor([[2.0], [1.0]])
            )
        for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compute_grpo_outcome_advantage(
                    torch.tensor([1.0, 0.0]), [0, 0], torch.ones((2, 1)), eps=bad_eps
                )

    def test_ppo_clipped_surrogate_gradient_zeroing_outside_clip_interval(self) -> None:
        ratios = [0.70, 0.90, 1.00, 1.10, 1.35]
        old_lp = torch.full((1, len(ratios)), -1.5, dtype=torch.float64)
        mask = torch.ones_like(old_lp)
        deltas = torch.tensor([math.log(r) for r in ratios], dtype=torch.float64)

        cur_lp_pos = (old_lp + deltas.unsqueeze(0)).detach().requires_grad_(True)
        res_pos = compute_ppo_clipped_policy_loss(
            old_lp,
            cur_lp_pos,
            torch.ones_like(old_lp),
            mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=None,
        )
        grads_pos = (
            torch.autograd.grad(res_pos.loss * len(ratios), (cur_lp_pos,))[0]
            .squeeze(0)
            .tolist()
        )
        for r_val, g_val in zip(ratios[:-1], grads_pos[:-1], strict=True):
            self.assertAlmostEqual(g_val, -r_val, places=6)
        self.assertAlmostEqual(grads_pos[-1], 0.0, places=12)
        self.assertAlmostEqual(res_pos.clipfrac, 0.2, places=6)

        cur_lp_neg = (old_lp + deltas.unsqueeze(0)).detach().requires_grad_(True)
        res_neg = compute_ppo_clipped_policy_loss(
            old_lp,
            cur_lp_neg,
            -torch.ones_like(old_lp),
            mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=None,
        )
        grads_neg = (
            torch.autograd.grad(res_neg.loss * len(ratios), (cur_lp_neg,))[0]
            .squeeze(0)
            .tolist()
        )
        self.assertAlmostEqual(grads_neg[0], 0.0, places=12)
        for r_val, g_val in zip(ratios[1:], grads_neg[1:], strict=True):
            self.assertAlmostEqual(g_val, r_val, places=6)
        self.assertAlmostEqual(res_neg.clipfrac, 0.2, places=6)

    def test_ppo_asymmetric_clip_dual_clip_and_masked_nan_safety(self) -> None:
        # Asymmetric clip [0.9, 1.3]: A=+1, r=1.25 unclipped, r=1.35 clipped
        old_lp = torch.tensor([[-2.0, -2.0, float("nan")]], dtype=torch.float64)
        cur_lp = torch.tensor(
            [[-2.0 + math.log(1.25), -2.0 + math.log(1.35), float("nan")]],
            dtype=torch.float64,
            requires_grad=True,
        )
        adv = torch.tensor([[1.0, 1.0, float("inf")]], dtype=torch.float64)
        mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64)

        res = compute_ppo_clipped_policy_loss(
            old_lp,
            cur_lp,
            adv,
            mask,
            clip_ratio_low=0.1,
            clip_ratio_high=0.3,
            clip_ratio_c=None,
        )
        self.assertTrue(math.isfinite(float(res.loss.item())))
        self.assertAlmostEqual(float(res.loss.item()), -(1.25 + 1.30) / 2.0, places=6)
        self.assertAlmostEqual(res.clipfrac, 0.5, places=6)

        grads = torch.autograd.grad(res.loss * 2.0, (cur_lp,))[0].squeeze(0)
        self.assertTrue(bool(torch.isfinite(grads).all().item()))
        self.assertAlmostEqual(float(grads[0].item()), -1.25, places=6)
        self.assertAlmostEqual(float(grads[1].item()), 0.0, places=12)
        self.assertAlmostEqual(float(grads[2].item()), 0.0, places=12)

        # Dual-clip caps negative advantage with large ratio (r=5.0 -> capped at c=3.0)
        old_d = torch.tensor([[-2.0]], dtype=torch.float64)
        cur_d = torch.tensor(
            [[-2.0 + math.log(5.0)]], dtype=torch.float64, requires_grad=True
        )
        res_d = compute_ppo_clipped_policy_loss(
            old_d,
            cur_d,
            torch.tensor([[-1.0]], dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=3.0,
        )
        self.assertAlmostEqual(float(res_d.loss.item()), 3.0, places=6)
        grad_d = torch.autograd.grad(res_d.loss, (cur_d,))[0]
        self.assertAlmostEqual(float(grad_d.item()), 0.0, places=12)

        # Validation guards: all-zero mask, clip_ratio_low >= 1, NaN/Inf scalars
        with self.assertRaises(ValueError):
            compute_ppo_clipped_policy_loss(
                old_d, cur_d.detach(), torch.ones_like(old_d), torch.zeros_like(old_d)
            )
        for kwargs in (
            {"clip_ratio_low": 1.0},
            {"clip_ratio_low": float("nan")},
            {"clip_ratio_high": float("inf")},
            {"clip_ratio_c": float("nan")},
            {"clip_ratio_c": 1.0},
        ):
            with self.assertRaises(ValueError):
                compute_ppo_clipped_policy_loss(
                    old_d,
                    cur_d.detach(),
                    torch.ones_like(old_d),
                    torch.ones_like(old_d),
                    **kwargs,
                )

    def test_kl_k1_k2_k3_k3_plus_and_invalid_estimator(self) -> None:
        deltas = torch.linspace(-5.0, 5.0, 201, dtype=torch.float64)
        ref_lp = torch.full_like(deltas, -3.0)
        pol_lp = ref_lp + deltas

        k1 = compute_kl_penalty(pol_lp, ref_lp, "k1")
        k2 = compute_kl_penalty(pol_lp, ref_lp, "k2")
        k3 = compute_kl_penalty(pol_lp, ref_lp, "k3")
        self.assertLess(float(k1.min().item()), -4.0)
        self.assertGreaterEqual(float(k3.min().item()), 0.0)
        self.assertAlmostEqual(float(k3[100].item()), 0.0, places=12)
        self.assertAlmostEqual(float(k2[0].item()), 12.5, places=9)
        self.assertAlmostEqual(float(k2[100].item()), 0.0, places=12)

        lp_var = torch.tensor([-1.5], dtype=torch.float64, requires_grad=True)
        ref_const = torch.tensor([-2.0], dtype=torch.float64)
        k3_plus = compute_kl_penalty(lp_var, ref_const, "k3+")
        k3_plain = compute_kl_penalty(lp_var.detach(), ref_const, "k3")
        self.assertAlmostEqual(float(k3_plus.item()), float(k3_plain.item()), places=12)
        grad_lp = torch.autograd.grad(k3_plus, (lp_var,))[0]
        self.assertAlmostEqual(float(grad_lp.item()), 0.5, places=9)

        with self.assertRaises(ValueError):
            compute_kl_penalty(lp_var.detach(), ref_const, cast(Any, "invalid_kl"))

    def test_gae_masked_recursion_gamma_interior_mask_nan_and_guards(self) -> None:
        # 1. Trailing masked PAD with NaN/Inf must not poison valid tokens
        rewards = torch.tensor([[0.0, 0.0, 1.0, float("nan")]], dtype=torch.float64)
        values = torch.tensor([[0.2, 0.4, 0.6, float("inf")]], dtype=torch.float64)
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
        adv, ret = compute_gae_advantage_return(
            rewards, values, mask, gamma=1.0, lam=0.95, whiten=False
        )
        self.assertTrue(bool(torch.isfinite(adv).all().item()))
        self.assertTrue(bool(torch.isfinite(ret).all().item()))
        for idx, (ea, er) in enumerate(
            zip((0.751, 0.58, 0.4, 0.0), (0.951, 0.98, 1.0, 0.0), strict=True)
        ):
            self.assertAlmostEqual(float(adv[0, idx].item()), ea, places=9)
            self.assertAlmostEqual(float(ret[0, idx].item()), er, places=9)

        adv_w, ret_w = compute_gae_advantage_return(
            rewards, values, mask, gamma=1.0, lam=0.95, whiten=True
        )
        self.assertAlmostEqual(float(adv_w[0, :3].mean().item()), 0.0, places=7)
        self.assertAlmostEqual(float(adv_w[0, 3].item()), 0.0, places=9)
        self.assertTrue(bool(torch.allclose(ret_w, ret)))

        # 2. Interior masked token [1, 0, 1] with gamma=0.9, lam=0.8 & mixed dtypes
        r_mid = torch.tensor([[0.5, float("nan"), 1.0]], dtype=torch.float32)
        v_mid = torch.tensor([[0.2, float("inf"), 0.4]], dtype=torch.float64)
        m_mid = torch.tensor([[True, False, True]], dtype=torch.bool)
        adv_m, ret_m = compute_gae_advantage_return(
            r_mid, v_mid, m_mid, gamma=0.9, lam=0.8, whiten=False
        )
        # t=2: delta2 = 1.0 + 0 - 0.4 = 0.6 -> A2 = 0.6, next_v=0.4, last_gae=0.6
        # t=1: masked -> 0, next_v stays 0.4, last_gae stays 0.6
        # t=0: delta0 = 0.5 + 0.9*0.4 - 0.2 = 0.66 -> A0 = 0.66 + 0.72*0.6 = 1.092
        self.assertAlmostEqual(float(adv_m[0, 2].item()), 0.6, places=6)
        self.assertAlmostEqual(float(adv_m[0, 1].item()), 0.0, places=9)
        self.assertAlmostEqual(float(adv_m[0, 0].item()), 1.092, places=6)
        self.assertAlmostEqual(float(ret_m[0, 0].item()), 1.292, places=6)

        # 3. Single valid token whitening stays finite
        adv_one, _ = compute_gae_advantage_return(
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.3, 0.0]]),
            torch.tensor([[1, 0]]),
            whiten=True,
        )
        self.assertTrue(bool(torch.isfinite(adv_one).all().item()))
        self.assertAlmostEqual(float(adv_one[0, 0].item()), 0.7, places=6)

        # 4. Guards: response_len=0, non-binary mask, NaN gamma
        with self.assertRaises(ValueError):
            compute_gae_advantage_return(
                torch.zeros((1, 0)), torch.zeros((1, 0)), torch.zeros((1, 0))
            )
        with self.assertRaises(ValueError):
            compute_gae_advantage_return(
                torch.ones((1, 2)), torch.ones((1, 2)), torch.tensor([[1.0, 0.5]])
            )
        with self.assertRaises(ValueError):
            compute_gae_advantage_return(
                torch.ones((1, 2)),
                torch.ones((1, 2)),
                torch.ones((1, 2)),
                gamma=float("nan"),
            )

    def test_dpo_pairwise_loss_multi_item_and_guards(self) -> None:
        pol_w = torch.tensor([-10.0], dtype=torch.float64, requires_grad=True)
        pol_l = torch.tensor([-12.0], dtype=torch.float64, requires_grad=True)
        ref_w = torch.tensor([-11.0], dtype=torch.float64)
        ref_l = torch.tensor([-11.0], dtype=torch.float64)
        res = compute_dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1)

        expected_loss = -math.log(1.0 / (1.0 + math.exp(-0.2)))
        self.assertAlmostEqual(res.reward_margin, 0.2, places=9)
        self.assertAlmostEqual(float(res.loss.item()), expected_loss, places=9)
        self.assertEqual(res.accuracy, 1.0)

        grad_w, grad_l = torch.autograd.grad(res.loss, (pol_w, pol_l))
        self.assertLess(float(grad_w.item()), 0.0)
        self.assertGreater(float(grad_l.item()), 0.0)
        self.assertAlmostEqual(float(grad_w.item()), -float(grad_l.item()), places=9)

        # Multi-item batch: item 0 has positive margin (+0.2), item 1 negative (-0.2)
        res_multi = compute_dpo_loss(
            torch.tensor([-10.0, -12.0], dtype=torch.float64),
            torch.tensor([-12.0, -10.0], dtype=torch.float64),
            torch.tensor([-11.0, -11.0], dtype=torch.float64),
            torch.tensor([-11.0, -11.0], dtype=torch.float64),
            beta=0.1,
        )
        self.assertAlmostEqual(res_multi.accuracy, 0.5, places=9)
        self.assertAlmostEqual(res_multi.reward_margin, 0.0, places=9)

        for bad_beta in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compute_dpo_loss(ref_w, ref_l, ref_w, ref_l, beta=bad_beta)


class TestExercise2MemoryAndTimingAnalyzer(unittest.TestCase):
    """Verify static memory ledgers, KV Cache sharding, and step-time dominance."""

    def setUp(self) -> None:
        self.model_70b = ModelSpec(
            name="70B-GQA",
            params_billion=70.0,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
        )
        self.cluster_64 = ClusterSpec(
            name="64x-H100",
            num_gpus=64,
            hbm_gib_per_gpu=80.0,
            peak_bf16_tflops=989.0,
            hbm_bw_gb_s=3350.0,
            sync_bw_gb_s=120.0,
        )

    def test_70b_static_memory_ledger_ratios_and_variants(self) -> None:
        sft = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec("sft", 128, 1, 512, 2048, rollout_tp_size=4),
        )
        dpo_online = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec("dpo", 128, 2, 512, 2048, rollout_tp_size=4),
        )
        dpo_precomp = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "dpo", 128, 2, 512, 2048, rollout_tp_size=4, ref_precomputed=True
            ),
        )
        ppo = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec("ppo", 128, 1, 512, 2048, rollout_tp_size=4),
        )
        ppo_small_rm = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "ppo", 128, 1, 512, 2048, rollout_tp_size=4, rm_params_billion=7.0
            ),
        )
        grpo = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec("grpo", 128, 8, 512, 2048, rollout_tp_size=4),
        )
        grpo_bypass = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "grpo", 128, 8, 512, 2048, rollout_tp_size=4, bypass_old_logprob=True
            ),
        )

        # Exact role ratios: SFT=16P, DPO=18P, PPO=36P, GRPO=18P
        self.assertAlmostEqual(
            ppo.memory.total_static_gib / sft.memory.total_static_gib, 2.25, places=2
        )
        self.assertAlmostEqual(
            grpo.memory.total_static_gib / ppo.memory.total_static_gib, 0.50, places=2
        )
        self.assertEqual(dpo_precomp.memory.ref_gib, 0.0)
        self.assertEqual(dpo_precomp.timing.logprob_and_value_fwd_s, 0.0)
        self.assertLess(dpo_precomp.timing.total_step_s, dpo_online.timing.total_step_s)
        # 7B RM is 1/10 of 70B RM in both memory and reward forward latency
        self.assertAlmostEqual(
            ppo.memory.rm_gib / ppo_small_rm.memory.rm_gib, 10.0, places=1
        )
        self.assertAlmostEqual(
            ppo.timing.reward_s / ppo_small_rm.timing.reward_s, 10.0, places=1
        )
        # bypass_old_logprob halves GRPO forward-only passes (old+ref -> ref only)
        self.assertAlmostEqual(
            grpo.timing.logprob_and_value_fwd_s
            / grpo_bypass.timing.logprob_and_value_fwd_s,
            2.0,
            places=3,
        )

    def test_rollout_dominance_prefix_cache_and_gqa_kv_replication(self) -> None:
        ppo_uniform = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec("ppo", 128, 1, 512, 2048, rollout_tp_size=4),
        )
        self.assertGreater(ppo_uniform.timing.rollout_share, 0.60)

        grpo_longtail = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "grpo",
                128,
                8,
                512,
                2048,
                max_response_len=6144,
                rollout_tp_size=4,
                use_prefix_caching=True,
            ),
        )
        grpo_no_prefix = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "grpo",
                128,
                8,
                512,
                2048,
                max_response_len=6144,
                rollout_tp_size=4,
                use_prefix_caching=False,
            ),
        )
        self.assertGreater(grpo_longtail.timing.rollout_share, 0.55)
        self.assertLess(
            grpo_longtail.memory.kv_cache_active_gib,
            grpo_no_prefix.memory.kv_cache_active_gib,
        )
        share_sum = (
            grpo_longtail.timing.rollout_share
            + grpo_longtail.timing.reward_share
            + grpo_longtail.timing.logprob_share
            + grpo_longtail.timing.train_share
            + grpo_longtail.timing.sync_share
        )
        self.assertAlmostEqual(share_sum, 1.0, places=2)

        # GQA KV replication when rollout_tp_size (16) > num_kv_heads (8):
        # 2x total cluster KV cache compared to tp=8 (which has zero KV replication).
        tp8 = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "grpo", 128, 4, 512, 2048, rollout_tp_size=8, use_prefix_caching=False
            ),
        )
        tp16 = analyze_post_training_step(
            self.model_70b,
            self.cluster_64,
            WorkloadSpec(
                "grpo", 128, 4, 512, 2048, rollout_tp_size=16, use_prefix_caching=False
            ),
        )
        self.assertAlmostEqual(
            tp16.memory.kv_cache_active_gib / tp8.memory.kv_cache_active_gib,
            2.0,
            places=2,
        )

    def test_validation_guards_and_starter_stubs(self) -> None:
        invalid_workloads = (
            WorkloadSpec("grpo", 128, 1, 512, 2048, rollout_tp_size=4),
            WorkloadSpec("ppo", 128, 1, 512, 2048, rollout_tp_size=3),
            WorkloadSpec(
                "grpo", 128, 4, 512, 2048, max_response_len=1024, rollout_tp_size=4
            ),
            WorkloadSpec(cast(Any, "kto"), 128, 2, 512, 2048, rollout_tp_size=4),
            WorkloadSpec("sft", 128, 1, 512, 2048, bytes_per_trainable_param=0),
            WorkloadSpec("sft", 128, 1, 512, 2048, train_flops_per_param_token=-6.0),
            WorkloadSpec("grpo", 128, 4, 512, 2048, rule_verifier_s=-0.1),
            WorkloadSpec("ppo", 128, 1, 512, 2048, rm_params_billion=0.0),
            WorkloadSpec(
                "sft", 128, 1, 512, 2048, train_flops_per_param_token=float("nan")
            ),
        )
        for bad_wl in invalid_workloads:
            with self.assertRaises(ValueError):
                analyze_post_training_step(self.model_70b, self.cluster_64, bad_wl)

        with self.assertRaises(ValueError):
            analyze_post_training_step(
                ModelSpec("bad", float("inf"), 80, 8, 128),
                self.cluster_64,
                WorkloadSpec("sft", 128, 1, 512, 2048),
            )
        with self.assertRaises(NotImplementedError):
            ex_stubs.compute_grpo_outcome_advantage(
                torch.tensor([1.0, 0.0]), [0, 0], torch.ones((2, 2))
            )
        with self.assertRaises(NotImplementedError):
            ex_stubs.analyze_post_training_step(
                self.model_70b,
                self.cluster_64,
                WorkloadSpec("sft", 128, 1, 512, 2048),
            )


class TestSuitesAndCliRunner(unittest.TestCase):
    """Verify full CPU experiment suites and atomic CLI export security guards."""

    def test_suites_produce_finite_json(self) -> None:
        ex1 = run_exercise1_suite()
        ex2 = run_exercise2_suite()
        encoded = json.dumps({"exercise1": ex1, "exercise2": ex2}, allow_nan=False)
        self.assertIn("grpo_walkthrough", encoded)
        self.assertIn("cluster_70b_64gpu_longtail", encoded)

    def test_cli_atomic_write_traversal_and_symlink_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run_out"
            first = _run_cli(str(out_dir))
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            res_file = out_dir / "results.json"
            self.assertTrue(res_file.is_file())
            # Ensure no temporary staging files were left behind
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])
            parsed = json.loads(res_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", parsed)
            self.assertIn("exercise2", parsed)

            # 1. Refuse overwrite of existing results.json
            second = _run_cli(str(out_dir))
            self.assertNotEqual(second.returncode, 0)

            # 2. Reject '..' path traversal
            traversal = _run_cli(str(tmp_path / "sub" / ".." / "escape"))
            self.assertNotEqual(traversal.returncode, 0)

            # 3. Reject direct symlink output_dir
            link_dir = tmp_path / "link_out"
            link_dir.symlink_to(tmp_path / "target_dir")
            symlink_res = _run_cli(str(link_dir))
            self.assertNotEqual(symlink_res.returncode, 0)

            # 4. Reject ancestor symlink escape (sym_parent/nested_out)
            real_parent = tmp_path / "real_parent"
            real_parent.mkdir()
            sym_parent = tmp_path / "sym_parent"
            sym_parent.symlink_to(real_parent)
            ancestor_res = _run_cli(str(sym_parent / "nested_out"))
            self.assertNotEqual(ancestor_res.returncode, 0)

            # 5. Reject existing regular file at --output-dir
            regular_file = tmp_path / "not_a_dir"
            regular_file.write_text("occupied", encoding="utf-8")
            file_res = _run_cli(str(regular_file))
            self.assertNotEqual(file_res.returncode, 0)

            # 6. Reject dangling symlink at output_dir/results.json
            dangling_dir = tmp_path / "dangling_dir"
            dangling_dir.mkdir()
            (dangling_dir / "results.json").symlink_to(tmp_path / "nonexistent.json")
            dangling_res = _run_cli(str(dangling_dir))
            self.assertNotEqual(dangling_res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
