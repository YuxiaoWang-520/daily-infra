"""Unit tests for Section 05.08 DeepEP and DualPipe exercises."""

from __future__ import annotations

import unittest

import torch

from answers import (
    build_dualpipe_schedule,
    compute_aligned_expert_layout,
    estimate_deep_ep_comm_sms,
    model_ep_overlap_step,
    plan_hybrid_dispatch,
    simulate_dualpipe_timeline,
    simulate_hybrid_dispatch_and_combine,
)
from exercises import PipelineTimingConfig, TopologyConfig


class TestDeepEPHybrid(unittest.TestCase):
    """Verify DeepEP dedup, alignment prefix sums, gradients, and SM estimation."""

    def test_hand_example_dedup_and_local_bypass(self) -> None:
        """Token hitting 4 experts on 2 GPUs of node 1 sends 1 IB and 1 NVLink."""
        cfg = TopologyConfig(
            num_scaleout_ranks=2,
            num_scaleup_ranks=2,
            num_experts=8,
            expert_alignment=4,
            hidden_bytes=2048,
            fp8_bytes=1056,
        )
        topk_idx = torch.tensor([[4, 5, 6, 7], [0, 1, 2, -1]], dtype=torch.int64)
        plan = plan_hybrid_dispatch(topk_idx, src_rank=0, cfg=cfg)

        self.assertEqual(plan.naive_ib_tokens, 4)
        self.assertEqual(plan.direct_ib_tokens, 2)
        self.assertEqual(plan.hybrid_ib_tokens, 1)
        self.assertEqual(plan.hybrid_nvlink_tokens, 2)
        self.assertEqual(plan.hybrid_ib_bytes_bf16, 2048)
        self.assertEqual(plan.hybrid_ib_bytes_fp8, 1056)
        self.assertEqual(plan.max_target_nodes_per_token, 1)

    def test_single_node_zero_ib(self) -> None:
        """Single-node EP (num_scaleout_ranks == 1) must incur zero IB traffic."""
        cfg = TopologyConfig(
            num_scaleout_ranks=1,
            num_scaleup_ranks=4,
            num_experts=8,
            expert_alignment=4,
        )
        topk_idx = torch.tensor([[0, 2, 4, 6]], dtype=torch.int64)
        plan = plan_hybrid_dispatch(topk_idx, src_rank=0, cfg=cfg)
        self.assertEqual(plan.hybrid_ib_tokens, 0)
        self.assertEqual(plan.hybrid_nvlink_tokens, 3)

    def test_notify_alignment_and_psum_invariant(self) -> None:
        """Verify EPHandle psum: psum[i] - align(psum[i-1]) == unaligned[i]."""
        cfg = TopologyConfig(
            num_scaleout_ranks=2,
            num_scaleup_ranks=2,
            num_experts=8,
            expert_alignment=4,
        )
        all_topk = [
            torch.tensor([[4, 5], [4, 6]], dtype=torch.int64),
            torch.tensor([[4, 7], [0, 4]], dtype=torch.int64),
            torch.tensor([[1, 4], [2, -1]], dtype=torch.int64),
            torch.tensor([[4, 5], [3, 6]], dtype=torch.int64),
        ]
        layouts = compute_aligned_expert_layout(all_topk, cfg)
        r2 = layouts[2]
        self.assertEqual(r2.unaligned_counts, (6, 2))
        self.assertEqual(r2.aligned_counts, (8, 4))
        self.assertEqual(r2.expert_starts, (0, 8))
        self.assertEqual(r2.psum_per_expert, (6, 10))
        self.assertEqual(r2.total_expanded_slots, 12)
        self.assertEqual(r2.dedup_recv_from_ranks, (2, 2, 1, 1))
        aligned_prev = ((r2.psum_per_expert[0] + 3) // 4) * 4
        self.assertEqual(r2.psum_per_expert[1] - aligned_prev, r2.unaligned_counts[1])

    def test_hybrid_dispatch_combine_matches_dense_autograd(self) -> None:
        """Compare 2-hop dispatch/combine outputs and grads vs dense reference."""
        torch.manual_seed(42)
        cfg = TopologyConfig(
            num_scaleout_ranks=2,
            num_scaleup_ranks=4,
            num_experts=16,
            expert_alignment=4,
        )
        num_tokens, hidden, topk = 5, 6, 3
        experts = [
            torch.randn(hidden, hidden, dtype=torch.float64) * 0.25
            for _ in range(cfg.num_experts)
        ]

        def expert_fn(eid: int, inp: torch.Tensor) -> torch.Tensor:
            return torch.tanh(inp @ experts[eid])

        x_list = [
            torch.randn(num_tokens, hidden, dtype=torch.float64, requires_grad=True)
            for _ in range(cfg.num_ranks)
        ]
        w_list = [
            torch.softmax(torch.randn(num_tokens, topk, dtype=torch.float64), dim=-1)
            .detach()
            .requires_grad_(True)
            for _ in range(cfg.num_ranks)
        ]
        idx_list = [
            torch.randint(0, cfg.num_experts, (num_tokens, topk), dtype=torch.int64)
            for _ in range(cfg.num_ranks)
        ]
        idx_list[0][0] = torch.tensor([8, 9, 10], dtype=torch.int64)
        idx_list[1][1, 2] = -1

        res = simulate_hybrid_dispatch_and_combine(
            x_list, idx_list, w_list, expert_fn, cfg, allow_multiple_reduction=True
        )
        res_no_red = simulate_hybrid_dispatch_and_combine(
            x_list, idx_list, w_list, expert_fn, cfg, allow_multiple_reduction=False
        )

        x_ref = [x.detach().clone().requires_grad_(True) for x in x_list]
        w_ref = [w.detach().clone().requires_grad_(True) for w in w_list]
        ref_outs: list[torch.Tensor] = []
        for xr, idxr, wr in zip(x_ref, idx_list, w_ref, strict=True):
            rows = []
            for t in range(num_tokens):
                acc = torch.zeros(hidden, dtype=torch.float64)
                for k in range(topk):
                    eid = int(idxr[t, k].item())
                    if eid >= 0:
                        acc = acc + wr[t, k] * expert_fn(eid, xr[t : t + 1]).squeeze(0)
                rows.append(acc)
            ref_outs.append(torch.stack(rows, dim=0))
        ref_loss = torch.stack([o.square().sum() for o in ref_outs]).sum()
        ref_grads = torch.autograd.grad(ref_loss, [*x_ref, *w_ref], allow_unused=True)

        for r in range(cfg.num_ranks):
            self.assertTrue(
                torch.allclose(res.outputs[r], ref_outs[r], atol=1e-12, rtol=1e-12)
            )
            self.assertTrue(
                torch.allclose(
                    res_no_red.outputs[r], ref_outs[r], atol=1e-12, rtol=1e-12
                )
            )
            self.assertTrue(
                torch.allclose(res.dx_list[r], ref_grads[r], atol=1e-12, rtol=1e-12)
            )
            self.assertTrue(
                torch.allclose(
                    res_no_red.dx_list[r], ref_grads[r], atol=1e-12, rtol=1e-12
                )
            )
            self.assertTrue(
                torch.allclose(
                    res.dweight_list[r],
                    ref_grads[cfg.num_ranks + r],
                    atol=1e-12,
                    rtol=1e-12,
                )
            )
            self.assertTrue(
                torch.allclose(
                    res_no_red.dweight_list[r],
                    ref_grads[cfg.num_ranks + r],
                    atol=1e-12,
                    rtol=1e-12,
                )
            )

        self.assertEqual(res.dispatch_ib_tokens, res.combine_ib_tokens)
        self.assertLessEqual(
            res.combine_nvlink_tokens, res_no_red.combine_nvlink_tokens
        )
        self.assertLess(res.combine_ib_tokens, res_no_red.combine_ib_tokens)

    def test_empty_rank_and_all_dropped_experts(self) -> None:
        """Handle 0-token ranks and all -1 routing without runtime crashes."""
        cfg = TopologyConfig(
            num_scaleout_ranks=2,
            num_scaleup_ranks=2,
            num_experts=8,
            expert_alignment=4,
        )
        x_list = [
            torch.zeros(0, 4, dtype=torch.float64, requires_grad=True),
            torch.randn(2, 4, dtype=torch.float64, requires_grad=True),
            torch.zeros(0, 4, dtype=torch.float64, requires_grad=True),
            torch.randn(1, 4, dtype=torch.float64, requires_grad=True),
        ]
        idx_list = [
            torch.zeros(0, 2, dtype=torch.int64),
            torch.full((2, 2), -1, dtype=torch.int64),
            torch.zeros(0, 2, dtype=torch.int64),
            torch.tensor([[0, -1]], dtype=torch.int64),
        ]
        w_list = [
            torch.ones(0, 2, dtype=torch.float64, requires_grad=True),
            torch.ones(2, 2, dtype=torch.float64, requires_grad=True),
            torch.ones(0, 2, dtype=torch.float64, requires_grad=True),
            torch.ones(1, 2, dtype=torch.float64, requires_grad=True),
        ]
        res = simulate_hybrid_dispatch_and_combine(
            x_list, idx_list, w_list, lambda _eid, inp: inp * 2.0, cfg
        )
        self.assertEqual(res.outputs[0].shape, (0, 4))
        self.assertEqual(res.outputs[1].shape, (2, 4))
        self.assertTrue(
            torch.allclose(res.outputs[1], torch.zeros(2, 4, dtype=torch.float64))
        )
        self.assertTrue(torch.allclose(res.outputs[3], x_list[3] * 2.0))

    def test_theoretical_sm_estimation_and_validation(self) -> None:
        """Verify analytical SM budget and invalid-input guards."""
        sms_overlap = estimate_deep_ep_comm_sms(
            num_ranks=64,
            num_scaleout_ranks=8,
            num_experts=256,
            num_topk=8,
            rdma_gbs=50.0,
            nvlink_gbs=160.0,
            prefer_overlap_with_compute=True,
        )
        sms_throughput = estimate_deep_ep_comm_sms(
            num_ranks=64,
            num_scaleout_ranks=8,
            num_experts=256,
            num_topk=8,
            rdma_gbs=50.0,
            nvlink_gbs=160.0,
            prefer_overlap_with_compute=False,
        )
        self.assertEqual(sms_overlap % 4, 0)
        self.assertLessEqual(sms_overlap, 32)
        self.assertGreaterEqual(sms_throughput, 64)
        with self.assertRaises(ValueError):
            estimate_deep_ep_comm_sms(64, 8, 256, 0, 50.0, 160.0)
        with self.assertRaises(ValueError):
            estimate_deep_ep_comm_sms(64, 8, 256, 8, 0.0, 160.0)


class TestDualPipeSchedule(unittest.TestCase):
    """Verify DualPipe 8-step state machine, bubble formula, and overlap tradeoff."""

    def test_dualpipe_matches_table2_bubble_and_activation_bound(self) -> None:
        """Check bubble == (PP/2-1)*(FB+B-3W) and peak activation == PP + 1."""
        for pp_size, num_chunks in [(2, 4), (4, 8), (8, 20), (8, 24)]:
            cfg = PipelineTimingConfig(
                pp_size=pp_size,
                num_chunks=num_chunks,
                f_time=1.0,
                b_time=2.0,
                w_time=1.0,
                fb_time=3.0,
            )
            sim = simulate_dualpipe_timeline(cfg)
            self.assertAlmostEqual(
                sim.rank_idle_times[0],
                sim.theoretical_dualpipe_bubble,
                places=9,
            )
            if pp_size > 2:
                self.assertLess(
                    sim.theoretical_dualpipe_bubble, sim.theoretical_zb1p_bubble
                )
                self.assertLess(
                    sim.theoretical_zb1p_bubble, sim.theoretical_1f1b_bubble
                )
            self.assertLessEqual(max(sim.rank_peak_activations), pp_size + 1)
            self.assertEqual(max(sim.rank_peak_activations), pp_size + 1)

    def test_dualpipe_overlap_and_p2p_comm_delay(self) -> None:
        """Check FB overlap speedup and non-zero P2P latency without deadlock."""
        cfg = PipelineTimingConfig(
            pp_size=8,
            num_chunks=20,
            f_time=1.0,
            b_time=2.0,
            w_time=1.0,
            fb_time=2.4,
        )
        sim = simulate_dualpipe_timeline(cfg)
        ideal_unoverlapped_1f1b = 20 * (1.0 + 2.0) + 7 * (1.0 + 2.0)
        self.assertLess(sim.makespan, ideal_unoverlapped_1f1b)

        sim_p2p = simulate_dualpipe_timeline(
            PipelineTimingConfig(
                pp_size=4,
                num_chunks=8,
                f_time=1.0,
                b_time=2.0,
                w_time=1.0,
                fb_time=3.0,
                p2p_comm_time=0.25,
            )
        )
        self.assertGreater(sim_p2p.makespan, 24.0)

    def test_invalid_dualpipe_and_overlap_configs_raise(self) -> None:
        """Odd PP, small num_chunks, b_time < w_time, and zero-time overlap raise."""
        with self.assertRaises(ValueError):
            build_dualpipe_schedule(PipelineTimingConfig(pp_size=3, num_chunks=8))
        with self.assertRaises(ValueError):
            build_dualpipe_schedule(PipelineTimingConfig(pp_size=8, num_chunks=14))
        with self.assertRaises(ValueError):
            PipelineTimingConfig(pp_size=4, num_chunks=8, b_time=1.0, w_time=1.5)
        with self.assertRaises(ValueError):
            model_ep_overlap_step(0.0, 0.0, 0.0, 0.0, 0.0)

    def test_overlap_model_crossover_and_sm_contention(self) -> None:
        """Verify 1:1 comm-to-compute speedup and heavy-SM contention loss."""
        res_good = model_ep_overlap_step(
            attn_time=0.4,
            dispatch_time=0.5,
            moe_time=0.6,
            combine_time=0.5,
            p2p_time=0.1,
            total_sms=132,
            comm_sms=20,
            contention_alpha=0.05,
        )
        self.assertGreater(res_good.speedup_over_serial, 1.35)
        self.assertEqual(res_good.dualpipe_param_multiplier, 2)

        res_bad = model_ep_overlap_step(
            attn_time=0.4,
            dispatch_time=0.1,
            moe_time=0.6,
            combine_time=0.1,
            p2p_time=0.02,
            total_sms=132,
            comm_sms=64,
            contention_alpha=0.25,
        )
        self.assertLess(res_bad.speedup_over_serial, 1.0)


if __name__ == "__main__":
    unittest.main()
