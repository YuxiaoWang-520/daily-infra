"""Unit tests for Section 14.01 VLM inference pipeline & EPD reference answers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    EncoderCacheSimulator,
    MixedRequestSpec,
    PlaceholderSpec,
    ScheduledRequestInput,
    ServingNodeConfig,
    compute_dynamic_grid_and_tokens,
    compute_mm_prefix_block_hashes,
    gather_chunked_mm_embeddings,
    pack_patches_and_build_cu_seqlens,
    schedule_step_with_encoder_budget,
    simulate_colocated_vs_epd,
)


class DynamicResolutionAndPackingTests(unittest.TestCase):
    """Verify dynamic grid rounding, 2x2 macro-patch packing, and chunk splicing."""

    def test_dynamic_grid_matches_qwen2vl_and_bounds(self) -> None:
        self.assertEqual(compute_dynamic_grid_and_tokens(224, 224), (16, 16, 64))
        self.assertEqual(compute_dynamic_grid_and_tokens(448, 448), (32, 32, 256))
        # High-resolution and extreme aspect ratio must still obey max_pixels.
        for hw in ((2000, 2000), (40000, 10)):
            grid_h, grid_w, merged = compute_dynamic_grid_and_tokens(*hw)
            self.assertEqual((grid_h % 2, grid_w % 2), (0, 0))
            self.assertLessEqual(grid_h * grid_w * 14 * 14, 14 * 14 * 4 * 1280)
            self.assertEqual(merged, (grid_h // 2) * (grid_w // 2))
        # Small image upscales to satisfy min_pixels.
        grid_h_s, grid_w_s, _ = compute_dynamic_grid_and_tokens(
            14, 14, min_pixels=56 * 56
        )
        self.assertGreaterEqual(grid_h_s * grid_w_s * 14 * 14, 56 * 56)

    def test_pack_patches_preserves_2x2_spatial_neighborhood(self) -> None:
        img0 = torch.tensor(
            [[[y * 10 + x] for x in range(4)] for y in range(4)], dtype=torch.float32
        )
        img1 = torch.tensor(
            [[[100 + y * 10 + x] for x in range(4)] for y in range(2)],
            dtype=torch.float32,
        )
        packed, pos_ids, cu_seqlens = pack_patches_and_build_cu_seqlens([img0, img1])
        self.assertEqual(cu_seqlens.tolist(), [0, 16, 24])
        self.assertEqual(packed.shape, (24, 1))
        self.assertEqual(pos_ids.shape, (24, 2))

        merged_groups = packed.view(-1, 4)
        self.assertEqual(merged_groups[0].tolist(), [0.0, 1.0, 10.0, 11.0])
        self.assertEqual(merged_groups[1].tolist(), [2.0, 3.0, 12.0, 13.0])
        self.assertEqual(merged_groups[4].tolist(), [100.0, 101.0, 110.0, 111.0])

    def test_chunked_gather_with_and_without_is_embed_and_prefix_salt(self) -> None:
        prompt_ids = torch.tensor([10, 99, 99, 99, 99, 99, 11], dtype=torch.long)
        is_embed = torch.tensor([False, True, True, True, False], dtype=torch.bool)
        ph = PlaceholderSpec(mm_hash="img_a", offset=1, length=5, is_embed=is_embed)
        self.assertEqual(ph.get_num_embeds(), 3)

        vocab = torch.arange(120 * 4, dtype=torch.float32).reshape(120, 4)
        img_emb = torch.tensor(
            [[-1.0] * 4, [-2.0] * 4, [-3.0] * 4], dtype=torch.float32
        )
        cache = {"img_a": img_emb}

        emb1, mask1 = gather_chunked_mm_embeddings(
            prompt_ids, [ph], cache, vocab, (0, 4)
        )
        self.assertEqual(mask1.tolist(), [False, False, True, True])
        self.assertTrue(torch.equal(emb1[0], vocab[10]))
        self.assertTrue(torch.equal(emb1[1], vocab[99]))
        self.assertTrue(torch.equal(emb1[2:4], img_emb[0:2]))

        emb2, mask2 = gather_chunked_mm_embeddings(
            prompt_ids, [ph], cache, vocab, (4, 7)
        )
        self.assertEqual(mask2.tolist(), [True, False, False])
        self.assertTrue(torch.equal(emb2[0], img_emb[2]))
        self.assertTrue(torch.equal(emb2[1], vocab[99]))
        self.assertTrue(torch.equal(emb2[2], vocab[11]))

        # Also cover is_embed=None across chunk boundary.
        ph_full = PlaceholderSpec(mm_hash="img_a", offset=2, length=3, is_embed=None)
        emb_full, mask_full = gather_chunked_mm_embeddings(
            prompt_ids, [ph_full], cache, vocab, (1, 4)
        )
        self.assertEqual(mask_full.tolist(), [False, True, True])
        self.assertTrue(torch.equal(emb_full[1:3], img_emb[0:2]))

        tokens = [10, 99, 99, 99, 99, 11, 12, 13]
        h_a = compute_mm_prefix_block_hashes(
            tokens, [PlaceholderSpec("img_a", 1, 4)], block_size=4
        )
        h_b = compute_mm_prefix_block_hashes(
            tokens, [PlaceholderSpec("img_b", 1, 4)], block_size=4
        )
        h_shift = compute_mm_prefix_block_hashes(
            tokens, [PlaceholderSpec("img_a", 2, 4)], block_size=4
        )
        self.assertNotEqual(h_a[0], h_b[0])
        self.assertNotEqual(h_a[0], h_shift[0])

    def test_validation_errors_for_invalid_grids_and_chunks(self) -> None:
        with self.assertRaises(ValueError):
            compute_dynamic_grid_and_tokens(0, 224)
        with self.assertRaises(ValueError):
            compute_dynamic_grid_and_tokens(224, 224, max_pixels=100)
        with self.assertRaises(ValueError):
            pack_patches_and_build_cu_seqlens(
                [torch.zeros(4, 4, 2), torch.zeros(2, 2, 3)]
            )
        with self.assertRaises(ValueError):
            pack_patches_and_build_cu_seqlens([torch.tensor([[[float("nan")]]] * 4)])
        vocab = torch.zeros((10, 2), dtype=torch.float32)
        with self.assertRaises(ValueError):
            gather_chunked_mm_embeddings(
                torch.tensor([0, 99], dtype=torch.long), [], {}, vocab, (0, 2)
            )
        with self.assertRaises(ValueError):
            gather_chunked_mm_embeddings(
                torch.tensor([0, 1, 2, 3], dtype=torch.long),
                [PlaceholderSpec("h", 1, 2)],
                {"h": torch.ones((2, 3))},
                vocab,
                (0, 4),
            )


class EncoderCacheAndEPDSimulationTests(unittest.TestCase):
    """Verify EncoderCache refcounting, rollback, and EPD vs Colocated gains."""

    def test_encoder_cache_pinning_repin_free_and_fifo_eviction(self) -> None:
        mgr = EncoderCacheSimulator(cache_size=100)
        req1 = ScheduledRequestInput(
            request_id="r1",
            num_tokens=150,
            num_computed_tokens=0,
            placeholders=(
                PlaceholderSpec("h_shared", offset=0, length=60),
                PlaceholderSpec("h_shared", offset=70, length=60),
            ),
        )
        dec1 = schedule_step_with_encoder_budget(
            mgr, req1, requested_new_tokens=150, encoder_compute_budget=100
        )
        self.assertEqual(dec1.scheduled_input_ids, (0,))
        self.assertEqual(dec1.cache_hit_input_ids, (1,))
        self.assertEqual(mgr.num_free_slots, 40)
        self.assertEqual(mgr.num_freeable_slots, 40)

        mgr.free_encoder_input(req1, 0)
        self.assertEqual(mgr.num_freeable_slots, 40)
        mgr.free_encoder_input(req1, 1)
        self.assertEqual(mgr.num_freeable_slots, 100)

        # Re-pinning an entry from freeable by another request keeps it from eviction.
        req_repin = ScheduledRequestInput(
            request_id="r_repin",
            num_tokens=70,
            num_computed_tokens=0,
            placeholders=(PlaceholderSpec("h_shared", offset=0, length=60),),
        )
        dec_repin = schedule_step_with_encoder_budget(
            mgr, req_repin, requested_new_tokens=70, encoder_compute_budget=100
        )
        self.assertEqual(dec_repin.cache_hit_input_ids, (0,))
        self.assertEqual(mgr.num_freeable_slots, 40)
        mgr.free(req_repin)
        self.assertEqual(mgr.num_freeable_slots, 100)

        # New 80-token image triggers FIFO eviction of unreferenced h_shared.
        req2 = ScheduledRequestInput(
            request_id="r2",
            num_tokens=90,
            num_computed_tokens=0,
            placeholders=(PlaceholderSpec("h_large", offset=0, length=80),),
        )
        dec2 = schedule_step_with_encoder_budget(
            mgr, req2, requested_new_tokens=90, encoder_compute_budget=100
        )
        self.assertEqual(dec2.scheduled_input_ids, (0,))
        self.assertEqual(mgr.freed, ["h_shared"])
        self.assertEqual(mgr.num_free_slots, 20)

    def test_scheduler_rollback_and_chunked_mm_enabled(self) -> None:
        mgr = EncoderCacheSimulator(cache_size=200)
        req = ScheduledRequestInput(
            request_id="r_chunk",
            num_tokens=120,
            num_computed_tokens=0,
            placeholders=(PlaceholderSpec("h_big", offset=20, length=80),),
        )
        dec = schedule_step_with_encoder_budget(
            mgr,
            req,
            requested_new_tokens=50,
            encoder_compute_budget=200,
            disable_chunked_mm_input=True,
        )
        self.assertEqual(dec.scheduled_input_ids, ())
        self.assertEqual(dec.scheduled_new_tokens, 20)

        # With disable_chunked_mm_input=False, partial window still schedules encoder.
        dec_chunked = schedule_step_with_encoder_budget(
            mgr,
            req,
            requested_new_tokens=50,
            encoder_compute_budget=200,
            disable_chunked_mm_input=False,
        )
        self.assertEqual(dec_chunked.scheduled_input_ids, (0,))
        self.assertEqual(dec_chunked.scheduled_new_tokens, 50)
        mgr.free(req)

        req_at_img = ScheduledRequestInput(
            request_id="r_chunk_uncached",
            num_tokens=120,
            num_computed_tokens=20,
            placeholders=(PlaceholderSpec("h_uncached", offset=20, length=80),),
        )
        dec_blocked = schedule_step_with_encoder_budget(
            mgr,
            req_at_img,
            requested_new_tokens=100,
            encoder_compute_budget=50,
            disable_chunked_mm_input=True,
        )
        self.assertEqual(dec_blocked.scheduled_new_tokens, 0)

    def test_epd_with_irp_and_validation_guards(self) -> None:
        cfg = ServingNodeConfig(
            total_hbm_gib=80.0,
            mme_weights_gib=3.0,
            llm_weights_gib=16.0,
            vit_peak_act_gib=12.0,
            kv_bytes_per_token=131072,
            vit_tflops=300.0,
            prefill_tflops=300.0,
            decode_step_ms=25.0,
            ec_transfer_gbps=200.0,
            embed_dim=3584,
        )
        workload = [
            MixedRequestSpec("text_only", 0.0, 128, (), 0.0, 1500.0),
            MixedRequestSpec("heavy_8img", 2.0, 64, (1024,) * 8, 4500.0, 12000.0),
            MixedRequestSpec("light_follow", 15.0, 128, (), 0.0, 1500.0),
        ]
        res_1w = simulate_colocated_vs_epd(cfg, workload, num_encoder_workers=1)
        res_4w = simulate_colocated_vs_epd(cfg, workload, num_encoder_workers=4)

        self.assertGreater(
            res_1w["epd"].prefill_kv_capacity_gib,
            res_1w["colocated"].prefill_kv_capacity_gib,
        )
        self.assertLess(
            res_1w["epd"].max_decode_itl_ms, res_1w["colocated"].max_decode_itl_ms
        )
        self.assertLess(res_4w["epd"].mean_ttft_ms, res_1w["epd"].mean_ttft_ms)
        self.assertLess(res_4w["epd"].mean_ttft_ms, res_1w["colocated"].mean_ttft_ms)

        with self.assertRaises(ValueError):
            ServingNodeConfig(
                total_hbm_gib=float("nan"),
                mme_weights_gib=3.0,
                llm_weights_gib=16.0,
                vit_peak_act_gib=12.0,
                kv_bytes_per_token=131072,
                vit_tflops=300.0,
                prefill_tflops=300.0,
                decode_step_ms=25.0,
                ec_transfer_gbps=200.0,
                embed_dim=3584,
            )
        with self.assertRaises(ValueError):
            MixedRequestSpec("bad", 0.0, 10, (), -1.0, 10.0)
        with self.assertRaises(IndexError):
            EncoderCacheSimulator(100).free_encoder_input(
                ScheduledRequestInput("r", 10, 0, (PlaceholderSpec("h", 0, 5),)), -1
            )


if __name__ == "__main__":
    unittest.main()
