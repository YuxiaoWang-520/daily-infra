"""Unit tests for Section 08.06 KV Cache quantization, paging, and prefix isolation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import answers
import exercises


class Exercise1PagedFP8AndINT4Tests(unittest.TestCase):
    """Tests for paged FP8 write/read, scale calibration, and asymmetric INT4."""

    def test_reshape_and_cache_skips_negative_padding_slots(self) -> None:
        num_blocks, block_size, h_kv, dim = 3, 4, 2, 8
        k_cache = torch.zeros(
            (num_blocks, block_size, h_kv, dim), dtype=torch.float8_e4m3fn
        )
        v_cache = torch.zeros_like(k_cache)
        k = torch.tensor(
            [
                [[1.0] * dim, [2.0] * dim],
                [[999.0] * dim, [999.0] * dim],  # padded token -> ignored
                [[-3.0] * dim, [4.0] * dim],
            ],
            dtype=torch.float32,
        )
        v = k * 0.5
        slot_mapping = torch.tensor([6, -1, 1], dtype=torch.int64)
        k_clip, v_clip = answers.reshape_and_cache_fp8(
            k,
            v,
            k_cache,
            v_cache,
            slot_mapping,
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )
        self.assertEqual(k_clip, 0.0)
        self.assertEqual(v_clip, 0.0)
        self.assertTrue(torch.allclose(k_cache[1, 2].to(torch.float32), k[0]))
        self.assertTrue(torch.allclose(k_cache[0, 1].to(torch.float32), k[2]))
        self.assertEqual(float(k_cache[2].to(torch.float32).abs().sum().item()), 0.0)

    def test_reshape_and_cache_all_negative_slots_is_noop(self) -> None:
        k_cache = torch.zeros((2, 4, 2, 8), dtype=torch.float8_e4m3fn)
        v_cache = torch.zeros_like(k_cache)
        k = torch.full((3, 2, 8), 999.0, dtype=torch.float32)
        v = torch.full_like(k, -999.0)
        slots = torch.tensor([-1, -1, -1], dtype=torch.int64)
        k_clip, v_clip = answers.reshape_and_cache_fp8(
            k, v, k_cache, v_cache, slots, torch.tensor([1.0]), torch.tensor([1.0])
        )
        self.assertEqual((k_clip, v_clip), (0.0, 0.0))
        self.assertEqual(float(k_cache.to(torch.float32).abs().sum().item()), 0.0)
        self.assertEqual(float(v_cache.to(torch.float32).abs().sum().item()), 0.0)

    def test_reshape_and_paged_attention_support_float8_e5m2(self) -> None:
        gen = torch.Generator().manual_seed(19)
        k_cache = torch.zeros((2, 4, 2, 16), dtype=torch.float8_e5m2)
        v_cache = torch.zeros_like(k_cache)
        k = torch.randn((5, 2, 16), generator=gen) * 1200.0  # > 448, fits E5M2
        v = torch.randn((5, 2, 16), generator=gen) * 900.0
        k_sc, v_sc = answers.calibrate_static_kv_scales(
            k, v, per_head=True, fp8_dtype=torch.float8_e5m2
        )
        slots = torch.tensor([4, 5, 6, 7, 0], dtype=torch.int64)
        k_clip, v_clip = answers.reshape_and_cache_fp8(
            k,
            v,
            k_cache,
            v_cache,
            slots,
            k_sc,
            v_sc,
            fp8_dtype=torch.float8_e5m2,
        )
        self.assertEqual((k_clip, v_clip), (0.0, 0.0))
        q = torch.randn((1, 4, 16), generator=gen) * 0.01
        bt = torch.tensor([[1, 0]], dtype=torch.int64)
        out_p, probs_p = answers.paged_attention_fp8_decode(
            q, k_cache, v_cache, bt, torch.tensor([5], dtype=torch.int64), k_sc, v_sc
        )
        self.assertTrue(bool(torch.isfinite(out_p).all()))
        self.assertAlmostEqual(float(probs_p[0, 0].sum().item()), 1.0, places=5)

    def test_reject_invalid_scales_slots_and_index_dtypes(self) -> None:
        k_cache = torch.zeros((2, 4, 2, 8), dtype=torch.float8_e4m3fn)
        v_cache = torch.zeros_like(k_cache)
        k = torch.ones((2, 2, 8), dtype=torch.float32)
        v = torch.ones_like(k)
        slots = torch.tensor([0, 1], dtype=torch.int64)

        for bad_scale in (
            torch.tensor([0.0]),
            torch.tensor([-1.0]),
            torch.tensor([float("nan")]),
            torch.tensor([float("inf")]),
            torch.tensor([1.0, 2.0, 3.0]),
        ):
            with (
                self.subTest(bad_scale=bad_scale),
                self.assertRaises(ValueError),
            ):
                answers.reshape_and_cache_fp8(
                    k, v, k_cache, v_cache, slots, bad_scale, torch.tensor([1.0])
                )

        with self.assertRaises(ValueError):
            answers.reshape_and_cache_fp8(
                k,
                v,
                k_cache,
                v_cache,
                torch.tensor([0, 8], dtype=torch.int64),
                torch.tensor([1.0]),
                torch.tensor([1.0]),
            )

        with self.assertRaises(ValueError):
            answers.reshape_and_cache_fp8(
                k,
                v,
                k_cache,
                v_cache,
                torch.tensor([0.0, 1.0], dtype=torch.float32),
                torch.tensor([1.0]),
                torch.tensor([1.0]),
            )

        # Invalid head_dim divisibility must fail even when residual_len >= seq_len
        with self.assertRaises(ValueError):
            answers.asymmetric_int4_quant_dequant(
                torch.ones((4, 2, 10)),
                axis="per_token",
                group_size=4,
                residual_len=4,
            )

    def test_dynamic_phys_order_scales_beyond_6_blocks_and_validates_workload(
        self,
    ) -> None:
        report = answers.evaluate_kv_quant_modes(seed=42, seq_len=128, block_size=16)
        self.assertEqual(report["workload"]["seq_len"], 128)
        self.assertEqual(len(report["modes"]), 6)

        for bad_kwargs in (
            {"seq_len": 50},
            {"num_kv_heads": 4},
            {"head_dim": 16},
            {"head_dim": 33},
            {"num_q_heads": 3},
        ):
            with (
                self.subTest(bad_kwargs=bad_kwargs),
                self.assertRaises(ValueError),
            ):
                answers.build_synthetic_kv_workload(**bad_kwargs)

    def test_uncalibrated_scale_1_clips_and_calibration_fixes_clipping_and_underflow(
        self,
    ) -> None:
        report = answers.evaluate_kv_quant_modes(seed=42, seq_len=96, block_size=16)
        by_mode = {row["mode"]: row for row in report["modes"]}

        uncal = by_mode["fp8_e4m3_uncalibrated_scale_1"]
        cal_pt = by_mode["fp8_e4m3_calibrated_per_tensor"]
        cal_ph = by_mode["fp8_e4m3_calibrated_per_head"]

        self.assertGreater(uncal["k_clip_ratio"], 0.0)
        self.assertGreater(uncal["v_clip_ratio"], 0.0)
        self.assertEqual(cal_pt["k_clip_ratio"], 0.0)
        self.assertEqual(cal_pt["v_clip_ratio"], 0.0)
        self.assertEqual(cal_ph["k_clip_ratio"], 0.0)
        self.assertLess(cal_pt["k_rel_l2"], uncal["k_rel_l2"] * 0.25)
        self.assertLess(cal_pt["v_rel_l2"], uncal["v_rel_l2"] * 0.25)
        self.assertLess(cal_pt["output_rel_l2"], uncal["output_rel_l2"] * 0.2)
        self.assertLess(cal_ph["k_head_rel_l2"][1], cal_pt["k_head_rel_l2"][1] * 0.5)
        self.assertGreater(cal_ph["output_cos_sim"], 0.98)
        self.assertGreater(cal_ph["output_cos_sim"], uncal["output_cos_sim"] + 0.3)

    def test_key_value_asymmetry_and_pre_rope_sink_advantage(self) -> None:
        report = answers.evaluate_kv_quant_modes(seed=42, seq_len=96, block_size=16)
        by_mode = {row["mode"]: row for row in report["modes"]}

        naive = by_mode["int4_naive_per_token_k_per_token_v"]
        kivi_post = by_mode["int4_kivi_post_rope_per_channel_k_per_token_v"]
        kvquant_pre = by_mode["int4_kvquant_pre_rope_per_channel_k_with_sink"]

        self.assertEqual(naive["k_quantized_tokens"], 80)
        self.assertEqual(kivi_post["k_quantized_tokens"], 80)
        self.assertEqual(kvquant_pre["k_quantized_tokens"], 64)
        self.assertEqual(kvquant_pre["v_quantized_tokens"], 79)

        self.assertLess(kivi_post["k_rel_l2"], naive["k_rel_l2"])
        self.assertLess(kvquant_pre["k_rel_l2"], kivi_post["k_rel_l2"] * 0.25)
        self.assertLess(kvquant_pre["output_rel_l2"], naive["output_rel_l2"])
        self.assertLess(
            kvquant_pre["sink_weight_abs_error"], naive["sink_weight_abs_error"]
        )

        v_check = report["v_asymmetry_check"]
        self.assertLess(
            v_check["v_per_token_mean_tok_rel_l2"],
            v_check["v_per_channel_mean_tok_rel_l2"] * 0.2,
        )

    def test_per_channel_streaming_residual_preserves_unflushed_tail(self) -> None:
        gen = torch.Generator().manual_seed(7)
        x = torch.randn((25, 2, 16), generator=gen) * 5.0
        q = answers.asymmetric_int4_quant_dequant(
            x, axis="per_channel", group_size=8, residual_len=4, sink_tokens=1
        )
        self.assertTrue(torch.equal(q[0], x[0]))
        self.assertTrue(torch.equal(q[17:], x[17:]))
        self.assertGreater(float((q[1:17] - x[1:17]).abs().max().item()), 0.0)

    def test_paged_attention_matches_exact_dequant_ref_and_zero_pads_weights(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(11)
        block_size, h_q, h_kv, dim = 4, 4, 2, 16
        seq_lens = [6, 9]
        total_blocks = 6
        k_cache = torch.zeros(
            (total_blocks, block_size, h_kv, dim), dtype=torch.float8_e4m3fn
        )
        v_cache = torch.zeros_like(k_cache)

        bt_list = [[3, 0, 0], [5, 2, 1]]
        k_seqs = [torch.randn((s, h_kv, dim), generator=gen) * 0.5 for s in seq_lens]
        v_seqs = [torch.randn((s, h_kv, dim), generator=gen) * 0.5 for s in seq_lens]
        k_all = torch.cat(k_seqs, dim=0)
        v_all = torch.cat(v_seqs, dim=0)
        k_sc, v_sc = answers.calibrate_static_kv_scales(k_all, v_all, per_head=True)

        slots: list[int] = []
        for b_idx, s in enumerate(seq_lens):
            for pos in range(s):
                slots.append(
                    bt_list[b_idx][pos // block_size] * block_size + (pos % block_size)
                )
        answers.reshape_and_cache_fp8(
            k_all,
            v_all,
            k_cache,
            v_cache,
            torch.tensor(slots, dtype=torch.int64),
            k_sc,
            v_sc,
        )

        queries = torch.randn((2, h_q, dim), generator=gen)
        out_paged, attn_w = answers.paged_attention_fp8_decode(
            queries,
            k_cache,
            v_cache,
            torch.tensor(bt_list, dtype=torch.int64),
            torch.tensor(seq_lens, dtype=torch.int64),
            k_sc,
            v_sc,
        )
        # Shorter sequence's padded tail in attn_weights must remain strictly 0.0
        self.assertEqual(float(attn_w[0, :, 6:].abs().sum().item()), 0.0)

        for b_idx, s in enumerate(seq_lens):
            pos_t = torch.arange(s, dtype=torch.int64)
            p_blks = torch.tensor(bt_list[b_idx], dtype=torch.int64)[
                torch.div(pos_t, block_size, rounding_mode="floor")
            ]
            p_offs = pos_t % block_size
            k_deq = k_cache[p_blks, p_offs].to(torch.float32) * k_sc.reshape(1, -1, 1)
            v_deq = v_cache[p_blks, p_offs].to(torch.float32) * v_sc.reshape(1, -1, 1)
            out_deq_ref, probs_deq_ref = answers.reference_gqa_attention(
                queries[b_idx], k_deq, v_deq
            )
            self.assertTrue(torch.allclose(out_paged[b_idx], out_deq_ref, atol=1e-6))
            self.assertTrue(
                torch.allclose(attn_w[b_idx, :, :s], probs_deq_ref, atol=1e-6)
            )


class Exercise2CapacityAndPrefixIsolationTests(unittest.TestCase):
    """Tests for KV capacity accounting, metadata overhead, and prefix isolation."""

    def test_exact_70b_gqa_capacity_and_metadata_accounting(self) -> None:
        suite = answers.run_exercise2_suite()
        by_fmt = {row["format"]: row for row in suite["capacity_ledgers"]}

        bf16 = by_fmt["BF16 (baseline)"]
        fp8 = by_fmt["FP8 E4M3 static (per-tensor / per-head)"]
        fp8_dyn = by_fmt["FP8 per-token-head dynamic (fp32 scale)"]
        int4_g64 = by_fmt["INT4 asymmetric group-64 (fp16 scale + zp)"]
        int4_g32 = by_fmt["INT4 asymmetric group-32 (fp16 scale + zp)"]

        self.assertEqual(bf16["bytes_per_token_per_gpu"], 40960)
        self.assertEqual(fp8["bytes_per_token_per_gpu"], 20480)
        self.assertEqual(fp8_dyn["bytes_per_token_per_gpu"], 80 * (256 + 8))
        self.assertAlmostEqual(
            fp8_dyn["effective_bits_per_element_quant_layer"], 8.25, places=4
        )
        self.assertAlmostEqual(
            int4_g64["effective_bits_per_element_quant_layer"], 4.5, places=4
        )
        self.assertAlmostEqual(
            int4_g32["effective_bits_per_element_quant_layer"], 5.0, places=4
        )
        self.assertEqual(bf16["max_concurrent_requests"], 48)
        self.assertEqual(fp8["max_concurrent_requests"], 96)
        self.assertEqual(bf16["kv_read_gib_per_decode_step_per_gpu"], 80.0)
        self.assertEqual(fp8["kv_read_gib_per_decode_step_per_gpu"], 40.0)
        self.assertGreater(bf16["kv_to_weight_read_ratio"], 16.0)

    def test_skip_layers_page_alignment_and_upfront_validation(self) -> None:
        model = exercises.ModelKVGeometry(
            "small", num_layers=10, num_kv_heads=2, head_dim=64
        )
        spec_all_fp8 = exercises.KVQuantStorageSpec("fp8", "fp8_e4m3", 8)
        spec_aligned = exercises.KVQuantStorageSpec(
            "fp8_aligned", "fp8_e4m3", 8, page_alignment_bytes=4096
        )
        spec_skip2 = exercises.KVQuantStorageSpec(
            "fp8_skip2", "fp8_e4m3", 8, skip_layers=2
        )
        pool_bytes = 10 * 1024 * 1024
        r_all = answers.compute_kv_capacity_ledger(
            model,
            spec_all_fp8,
            block_size=16,
            kv_pool_bytes_per_gpu=pool_bytes,
            seq_len=17,
            batch_size=4,
        )
        r_aligned = answers.compute_kv_capacity_ledger(
            model,
            spec_aligned,
            block_size=16,
            kv_pool_bytes_per_gpu=pool_bytes,
            seq_len=17,
            batch_size=4,
        )
        r_skip = answers.compute_kv_capacity_ledger(
            model,
            spec_skip2,
            block_size=16,
            kv_pool_bytes_per_gpu=pool_bytes,
            seq_len=17,
            batch_size=4,
        )
        self.assertEqual(r_all["blocks_per_request"], 2)
        # Unaligned per-layer page = 2 * 2 * 64 * 1 * 16 = 4096 B; try 12-token block
        r_unaligned_12 = answers.compute_kv_capacity_ledger(
            model,
            spec_all_fp8,
            block_size=12,
            kv_pool_bytes_per_gpu=pool_bytes,
            seq_len=17,
            batch_size=4,
        )
        r_aligned_12 = answers.compute_kv_capacity_ledger(
            model,
            spec_aligned,
            block_size=12,
            kv_pool_bytes_per_gpu=pool_bytes,
            seq_len=17,
            batch_size=4,
        )
        self.assertEqual(r_unaligned_12["block_bytes_all_layers_per_gpu"], 10 * 3072)
        self.assertEqual(r_aligned_12["block_bytes_all_layers_per_gpu"], 10 * 4096)
        self.assertLess(
            r_aligned_12["total_physical_blocks"],
            r_unaligned_12["total_physical_blocks"],
        )
        self.assertEqual(
            r_aligned["block_bytes_all_layers_per_gpu"],
            r_all["block_bytes_all_layers_per_gpu"],
        )
        self.assertGreater(
            r_skip["block_bytes_all_layers_per_gpu"],
            r_all["block_bytes_all_layers_per_gpu"],
        )

        with self.assertRaises(ValueError):
            answers.compute_kv_capacity_ledger(
                model,
                exercises.KVQuantStorageSpec(
                    "bad", "fp8_e4m3", 8, unquantized_bytes_per_element=0
                ),
                block_size=16,
                kv_pool_bytes_per_gpu=pool_bytes,
                seq_len=16,
                batch_size=1,
            )
        with self.assertRaises(ValueError):
            answers.compute_kv_capacity_ledger(
                model,
                spec_all_fp8,
                block_size=16,
                kv_pool_bytes_per_gpu=pool_bytes,
                seq_len=16,
                batch_size=1,
                weight_bytes_per_gpu=-1,
            )

    def test_prefix_cache_naive_aliases_isolated_and_tenant_leak_detection(
        self,
    ) -> None:
        suite = answers.run_exercise2_suite()
        naive = suite["prefix_cache_validation"]["naive_token_only"]
        isolated = suite["prefix_cache_validation"]["format_isolated"]

        self.assertEqual(naive["cross_scale_v2_on_v1"]["silent_format_aliases"], 3)
        self.assertEqual(naive["cross_dtype_e5m2_on_e4m3"]["silent_format_aliases"], 3)
        self.assertEqual(naive["cross_dtype_bf16_on_e4m3"]["silent_format_aliases"], 3)

        self.assertEqual(isolated["same_format_2blk_prefix"]["matched_blocks"], 2)
        self.assertEqual(
            isolated["same_format_2blk_prefix"]["silent_format_aliases"], 0
        )
        self.assertEqual(isolated["cross_scale_v2_on_v1"]["matched_blocks"], 0)
        self.assertEqual(isolated["cross_scale_v2_on_v1"]["silent_format_aliases"], 0)
        self.assertEqual(isolated["cross_dtype_e5m2_on_e4m3"]["matched_blocks"], 0)
        self.assertEqual(isolated["cross_dtype_bf16_on_e4m3"]["matched_blocks"], 0)
        self.assertEqual(isolated["cross_tenant_b"]["matched_blocks"], 0)
        self.assertEqual(isolated["cross_tenant_b"]["tenant_leaks"], 0)

        # Verify tenant_leaks counter when salt is omitted from keys
        unsafe_tenant_pool = answers.QuantizedPrefixCachePool(
            block_size=16, include_format_in_key=True, include_salt_in_key=False
        )
        fp = exercises.KVFormatFingerprint("fp8_e4m3", "static", "v1", block_size=16)
        tokens = list(range(32))
        unsafe_tenant_pool.access(tokens, fp, cache_salt="tenant-A")
        leak_res = unsafe_tenant_pool.access(tokens, fp, cache_salt="tenant-B")
        self.assertEqual(leak_res.matched_blocks, 2)
        self.assertEqual(leak_res.tenant_leaks, 2)

        # Block size mismatch must be rejected even when include_format_in_key=False
        naive_pool = answers.QuantizedPrefixCachePool(
            block_size=16, include_format_in_key=False
        )
        bad_fp = exercises.KVFormatFingerprint("fp8_e4m3", "static", "v1", block_size=8)
        with self.assertRaises(ValueError):
            naive_pool.access(tokens, bad_fp)

    def test_partial_block_is_not_hashed_and_chain_propagates_prefix_change(
        self,
    ) -> None:
        fp = exercises.KVFormatFingerprint(
            "fp8_e4m3", "static_per_tensor", "v1", block_size=16
        )
        self.assertEqual(
            answers.compute_prefix_block_hashes([1, 2, 3], 16, kv_fingerprint=fp), []
        )
        seq_a = list(range(32))
        seq_b = [999, *seq_a[1:]]
        ha = answers.compute_prefix_block_hashes(seq_a, 16, kv_fingerprint=fp)
        hb = answers.compute_prefix_block_hashes(seq_b, 16, kv_fingerprint=fp)
        self.assertEqual(len(ha), 2)
        self.assertNotEqual(ha[0], hb[0])
        self.assertNotEqual(ha[1], hb[1])

    def test_all_five_starter_stubs_raise_not_implemented(self) -> None:
        dummy3 = torch.zeros((1, 1, 4))
        dummy4 = torch.zeros((1, 4, 1, 4), dtype=torch.float8_e4m3fn)
        scale = torch.tensor([1.0])
        model = exercises.ModelKVGeometry("m", 2, 2, 16)
        spec = exercises.KVQuantStorageSpec("s", "fp8_e4m3", 8)

        with self.assertRaises(NotImplementedError):
            exercises.reshape_and_cache_fp8(
                dummy3, dummy3, dummy4, dummy4, torch.tensor([0]), scale, scale
            )
        with self.assertRaises(NotImplementedError):
            exercises.paged_attention_fp8_decode(
                dummy3,
                dummy4,
                dummy4,
                torch.tensor([[0]]),
                torch.tensor([1]),
                scale,
                scale,
            )
        with self.assertRaises(NotImplementedError):
            exercises.asymmetric_int4_quant_dequant(
                dummy3, axis="per_token", group_size=4
            )
        with self.assertRaises(NotImplementedError):
            exercises.compute_kv_capacity_ledger(
                model,
                spec,
                block_size=16,
                kv_pool_bytes_per_gpu=1024 * 1024,
                seq_len=16,
                batch_size=1,
            )
        with self.assertRaises(NotImplementedError):
            exercises.compute_prefix_block_hashes([1, 2, 3, 4], 4)

    def test_cli_runner_exports_valid_json_and_refuses_unsafe_targets(self) -> None:
        script = Path(__file__).resolve().parent / "run_answers.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cpu"
            proc = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1", payload)
            self.assertIn("exercise2", payload)

            # Second invocation to same directory fails fast cleanly
            proc2 = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc2.returncode, 0)
            self.assertIn("refusing to overwrite", proc2.stderr)

            # Non-directory file path is rejected
            not_a_dir = Path(tmp) / "file.txt"
            not_a_dir.write_text("x", encoding="utf-8")
            proc3 = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(not_a_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc3.returncode, 0)
            self.assertIn("not a directory", proc3.stderr)


if __name__ == "__main__":
    unittest.main()
