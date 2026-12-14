"""Unit tests for Section 14.02 reference implementations."""

from __future__ import annotations

import math
import unittest

import torch

from answers import (
    EVSPruneSpec,
    MRoPESpec,
    StreamingPolicyConfig,
    StreamWorkloadConfig,
    VideoModelSpec,
    VideoSamplingConfig,
    apply_mrope_rotary,
    compute_video_grid_and_kv_bytes,
    evs_prune_and_recompute_mrope,
    sample_qwen2vl_frame_indices,
    simulate_long_video_strategies,
)


class LongVideoAndStreamingTests(unittest.TestCase):
    """Covers sampling, 3D tubes, M-RoPE, EVS, and streaming KV."""

    def test_qwen2vl_sampling_alignment_and_bounds(self) -> None:
        idx_120 = sample_qwen2vl_frame_indices(1440, 24.0, 2.0)
        self.assertEqual(len(idx_120), 120)
        self.assertEqual(idx_120[0], 0)
        self.assertLessEqual(idx_120[-1], 1439)

        # Regression: non-divisible frame counts (e.g. 367, 1431) must never
        # exceed max_frames or violate temporal_patch_size=2 alignment.
        idx_367 = sample_qwen2vl_frame_indices(
            367, 24.0, 2.0, VideoSamplingConfig(max_frames=30)
        )
        self.assertEqual(len(idx_367), 30)
        self.assertEqual(len(idx_367) % 2, 0)

        idx_1431 = sample_qwen2vl_frame_indices(1431, 24.0, 2.0)
        self.assertEqual(len(idx_1431), 118)
        self.assertEqual(len(idx_1431) % 2, 0)

        idx_capped = sample_qwen2vl_frame_indices(108000, 30.0, 2.0)
        self.assertEqual(len(idx_capped), 768)

        idx_short = sample_qwen2vl_frame_indices(
            10, 30.0, 1.0, VideoSamplingConfig(min_frames=4)
        )
        self.assertEqual(len(idx_short), 4)

        idx_odd = sample_qwen2vl_frame_indices(
            5, 1.0, 10.0, VideoSamplingConfig(min_frames=4)
        )
        self.assertEqual(len(idx_odd), 4)
        self.assertEqual(max(idx_odd), 3)

    def test_3d_conv_tube_grid_and_kv_bytes(self) -> None:
        spec = VideoModelSpec()
        grid, num_tokens, kv_bytes = compute_video_grid_and_kv_bytes(5, 112, 112, spec)
        self.assertEqual(grid, (3, 8, 8))
        self.assertEqual(num_tokens, 48)
        self.assertEqual(kv_bytes, 48 * 57344)

    def test_mrope_1d_equivalence_and_interleaved_layout(self) -> None:
        torch.manual_seed(7)
        q = torch.randn(6, 4, 128)
        k = torch.randn(6, 2, 128)
        pos_1d = torch.arange(6)
        pos_3d = pos_1d.unsqueeze(0).expand(3, -1)

        q1, k1 = apply_mrope_rotary(
            q, k, pos_1d, MRoPESpec((16, 24, 24), interleaved=False)
        )
        q_chunk, k_chunk = apply_mrope_rotary(
            q, k, pos_3d, MRoPESpec((16, 24, 24), interleaved=False)
        )
        q_inter, k_inter = apply_mrope_rotary(
            q, k, pos_3d, MRoPESpec((24, 20, 20), interleaved=True)
        )
        self.assertTrue(torch.allclose(q1, q_chunk, atol=1e-6))
        self.assertTrue(torch.allclose(k1, k_chunk, atol=1e-6))
        self.assertTrue(torch.allclose(q1, q_inter, atol=1e-6))
        self.assertTrue(torch.allclose(k1, k_inter, atol=1e-6))

        pos_mm = torch.tensor(
            [
                [0, 2, 4, 6, 8, 10],
                [0, 0, 1, 1, 2, 2],
                [0, 1, 0, 1, 0, 1],
            ]
        )
        q_c, _ = apply_mrope_rotary(
            q, k, pos_mm, MRoPESpec((16, 24, 24), interleaved=False)
        )
        q_i, _ = apply_mrope_rotary(
            q, k, pos_mm, MRoPESpec((24, 20, 20), interleaved=True)
        )
        self.assertFalse(torch.allclose(q_c, q_i, atol=1e-4))
        self.assertTrue(torch.allclose(q.norm(dim=-1), q_c.norm(dim=-1), atol=1e-5))
        self.assertTrue(torch.allclose(q.norm(dim=-1), q_i.norm(dim=-1), atol=1e-5))

    def test_evs_first_frame_anchor_and_position_preserving_mrope(self) -> None:
        embeds = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(16, 1)
        embeds[10] = torch.tensor([0.0, 1.0, 0.0, 0.0])

        mask, pruned, pos, delta = evs_prune_and_recompute_mrope(
            embeds,
            (4, 4, 4),
            EVSPruneSpec(
                spatial_merge_size=2,
                pruning_rate=0.625,
                prefix_len=4,
                suffix_len=2,
                tokens_per_second=2.0,
                second_per_grid_t=1.0,
            ),
        )
        self.assertEqual(int(mask.sum().item()), 6)
        self.assertTrue(bool(mask[:4].all().item()))
        self.assertTrue(bool(mask[10].item()))
        self.assertTrue(bool(mask[14].item()))
        self.assertEqual(pruned.shape, (6, 4))
        self.assertEqual(pos.shape, (3, 12))
        self.assertEqual(pos[:, :4].tolist(), [[0, 1, 2, 3]] * 3)
        self.assertEqual(pos[:, -2:].tolist(), [[11, 12]] * 3)
        self.assertEqual(pos[:, 8].tolist(), [8, 5, 4])
        self.assertEqual(pos[:, 9].tolist(), [10, 5, 4])
        self.assertEqual(delta, 1)

        # Regression: suffix_len=0 with all tail tubes pruned still anchors delta
        # to unpruned max_video_pos (max_t=6 + prefix_len=2 -> max_video_pos=8).
        mask_min, _, pos_min, delta_min = evs_prune_and_recompute_mrope(
            embeds,
            (4, 4, 4),
            EVSPruneSpec(
                spatial_merge_size=2, pruning_rate=0.99, prefix_len=2, suffix_len=0
            ),
        )
        self.assertEqual(int(mask_min.sum().item()), 4)
        self.assertTrue(bool(mask_min[:4].all().item()))
        self.assertEqual(pos_min.shape, (3, 6))
        self.assertEqual(delta_min, 8 + 1 - 6)

        # Regression: IEEE-754 1.0 - 0.8 must yield exact 20 tokens out of 100.
        embeds_100 = torch.randn(25, 2, 2, 8).reshape(100, 8)
        mask_20, _, _, _ = evs_prune_and_recompute_mrope(
            embeds_100,
            (25, 4, 4),
            EVSPruneSpec(spatial_merge_size=2, pruning_rate=0.8, prefix_len=1),
        )
        self.assertEqual(int(mask_20.sum().item()), 20)

    def test_streaming_1h_simulation_tradeoffs(self) -> None:
        spec = VideoModelSpec()
        workload = StreamWorkloadConfig()
        policy = StreamingPolicyConfig()
        res = simulate_long_video_strategies(spec, workload, policy)

        self.assertEqual(
            set(res.keys()),
            {"dense_full", "evs_pruned", "streaming_vlm", "rekv_retrieval"},
        )
        dense = res["dense_full"]
        evs = res["evs_pruned"]
        stream = res["streaming_vlm"]
        rekv = res["rekv_retrieval"]

        self.assertEqual(dense.retained_gpu_tokens, 612192)
        self.assertTrue(dense.exceeds_kv_budget)
        self.assertTrue(dense.exceeds_context_len)

        self.assertEqual(evs.retained_gpu_tokens, 158592)
        self.assertTrue(evs.exceeds_kv_budget)
        self.assertTrue(evs.exceeds_context_len)
        self.assertLess(evs.peak_gpu_kv_gib, dense.peak_gpu_kv_gib)

        self.assertFalse(stream.exceeds_kv_budget)
        self.assertFalse(stream.exceeds_context_len)
        self.assertEqual(stream.offloaded_host_gib, 0.0)
        self.assertFalse(stream.supports_arbitrary_past_qa)

        self.assertFalse(rekv.exceeds_kv_budget)
        self.assertFalse(rekv.exceeds_context_len)
        self.assertGreater(rekv.offloaded_host_gib, 30.0)
        self.assertGreater(rekv.qa_reload_ms, 0.0)
        self.assertTrue(rekv.supports_arbitrary_past_qa)
        self.assertTrue(math.isfinite(rekv.qa_reload_ms))

        # Regression: rekv_retrieve_frames == 0 yields 0 reload latency.
        res_zero = simulate_long_video_strategies(
            spec, workload, StreamingPolicyConfig(rekv_retrieve_frames=0)
        )
        self.assertEqual(res_zero["rekv_retrieval"].qa_reload_ms, 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        spec = VideoModelSpec()
        with self.assertRaises(ValueError):
            sample_qwen2vl_frame_indices(1, 24.0, 2.0)
        with self.assertRaises(ValueError):
            sample_qwen2vl_frame_indices(100, 0.0, 2.0)
        with self.assertRaises(ValueError):
            compute_video_grid_and_kv_bytes(4, 100, 112, spec)
        with self.assertRaises(ValueError):
            apply_mrope_rotary(
                torch.randn(2, 1, 128),
                torch.randn(2, 1, 128),
                torch.tensor([0, 1]),
                MRoPESpec((16, 24, 20)),
            )
        with self.assertRaises(ValueError):
            apply_mrope_rotary(
                torch.randn(2, 1, 128),
                torch.randn(2, 1, 128),
                torch.tensor([0, 1]),
                MRoPESpec((16, 24, 24), interleaved=True),
            )
        with self.assertRaises(ValueError):
            apply_mrope_rotary(
                torch.randn(2, 1, 128),
                torch.randn(2, 1, 128),
                torch.tensor([0.0, float("nan")]),
                MRoPESpec((16, 24, 24)),
            )
        with self.assertRaises(ValueError):
            evs_prune_and_recompute_mrope(
                torch.zeros(4, 8, dtype=torch.int64),
                (1, 4, 4),
                EVSPruneSpec(spatial_merge_size=2, pruning_rate=0.5),
            )
        with self.assertRaises(ValueError):
            EVSPruneSpec(pruning_rate=1.0)
        with self.assertRaises(ValueError):
            StreamWorkloadConfig(duration_s=0)
        with self.assertRaises(ValueError):
            StreamingPolicyConfig(evs_pruning_rate=-0.1)


if __name__ == "__main__":
    unittest.main()
