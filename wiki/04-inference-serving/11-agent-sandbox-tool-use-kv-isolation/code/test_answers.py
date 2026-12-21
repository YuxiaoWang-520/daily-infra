"""Unit tests for 04.11: sandbox isolation, partial invalidation, and TTL."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import get_type_hints
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exercises  # noqa: E402
from answers import (  # noqa: E402
    PauseSimConfig,
    SandboxedPrefixCache,
    alias_aware_deallocatable_slots,
    cacheblend_pipeline_decision,
    compute_optimal_ttl,
    rolling_chunk_match,
    sentinel_attention_output,
    simulate_promptpeek_lpm_probe,
    simulate_tool_pause_pool,
)
from run_answers import collect_results  # noqa: E402


class TestSandboxIsolation(unittest.TestCase):
    def test_type_hints_resolve_on_python39(self) -> None:
        self.assertIn("cache_salt", get_type_hints(SandboxedPrefixCache.compute_block_hashes))
        self.assertIn(
            "cache_salt", get_type_hints(exercises.SandboxedPrefixCache.insert_and_match)
        )

    def test_salt_isolates_identical_tokens_and_releases_blocks(self) -> None:
        cache = SandboxedPrefixCache(block_size=4)
        prefix = [10, 11, 12, 13, 14, 15, 16, 17]
        # Trailing 2 tokens form a partial block and must not be hashed.
        r0 = cache.insert_and_match("a0", prefix + [1, 2], cache_salt="sbx_A")
        self.assertEqual(r0.matched_tokens, 0)
        self.assertEqual(len(r0.block_hashes), 2)

        r1 = cache.insert_and_match("a1", prefix + [3, 4], cache_salt="sbx_A")
        self.assertEqual(r1.matched_tokens, 8)
        self.assertEqual(cache.ref_count(r1.matched_block_ids[0]), 2)

        r_other = cache.insert_and_match("b0", prefix + [1, 2], cache_salt="sbx_B")
        self.assertEqual(r_other.matched_tokens, 0)
        self.assertNotEqual(r0.block_hashes[0], r_other.block_hashes[0])
        self.assertNotEqual(r0.block_hashes[1], r_other.block_hashes[1])

        self.assertEqual(cache.release("a1"), [])
        freed = cache.release("a0")
        self.assertEqual(len(freed), 2)
        self.assertEqual(cache.release("unknown"), [])

    def test_sandbox_cache_error_paths(self) -> None:
        with self.assertRaises(ValueError):
            SandboxedPrefixCache(block_size=0)
        cache = SandboxedPrefixCache(block_size=4)
        cache.insert_and_match("dup", [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            cache.insert_and_match("dup", [1, 2, 3, 4])

    def test_promptpeek_lpm_side_channel_blocked_by_salt(self) -> None:
        victim = [1, 2, 3, 4]
        cands = {
            "cand_a": [1, 2, 3, 9],
            "cand_an": [1, 2, 3, 4],
            "cand_the": [1, 2, 3, 8],
        }
        dummy = [1, 2, 3, 99]

        leaked = simulate_promptpeek_lpm_probe(
            victim, cands, dummy, victim_salt=None, attacker_salt=None, block_size=1
        )
        self.assertTrue(leaked.side_channel_leaked)
        self.assertEqual(leaked.matched_candidate, "cand_an")

        blocked = simulate_promptpeek_lpm_probe(
            victim,
            cands,
            dummy,
            victim_salt="tenant_v",
            attacker_salt="tenant_a",
            block_size=1,
        )
        self.assertFalse(blocked.side_channel_leaked)
        self.assertIsNone(blocked.matched_candidate)


class TestPartialInvalidationAndReuse(unittest.TestCase):
    def test_sentinel_slot_matches_exact_masked_attention(self) -> None:
        q = [0.6, -0.3, 0.8, 0.1]
        keys = [
            [0.5, 0.2, 0.1, 0.0],
            [0.1, 0.9, -0.4, 0.2],
            [0.7, -0.1, 0.5, 0.3],
            [-0.2, 0.4, 0.6, -0.1],
        ]
        vals = [[1.0, 0.0], [0.0, 10.0], [2.0, 1.0], [0.5, 0.5]]
        _, max_err = sentinel_attention_output(q, keys, vals, kept_indices=[0, 2, 3])
        self.assertLess(max_err, 1e-12)

        with self.assertRaises(ValueError):
            sentinel_attention_output([-1.0, -1.0], [[1.0, 1.0]], [[1.0]], [0])
        with self.assertRaises(ValueError):
            sentinel_attention_output(q, keys, vals, kept_indices=[])

    def test_alias_aware_deallocation_protects_prefix_and_prevents_double_free(self) -> None:
        # Positions 5 and 6 alias the same unprotected slot 105 -> must only free once.
        updated, freed = alias_aware_deallocatable_slots(
            slot_map=(100, 101, 102, 103, 104, 105, 105, 999),
            pruned_positions=[2, 4, 5, 6, 7],
            kept_positions=[0, 1, 3],
            radix_protected_len=4,
            sentinel_slot=999,
            sibling_shared_slots={104},
        )
        self.assertEqual(updated[2], 999)
        self.assertEqual(updated[5], 999)
        self.assertEqual(updated[6], 999)
        self.assertEqual(freed, [105])

        with self.assertRaises(ValueError):
            alias_aware_deallocatable_slots(
                slot_map=[100, 101],
                pruned_positions=[5],
                kept_positions=[0],
                radix_protected_len=1,
                sentinel_slot=999,
                sibling_shared_slots=set(),
            )

    def test_rolling_chunk_match_respects_salt_and_bounds(self) -> None:
        cached = [10, 11, 12, 13, 50, 51, 52, 53, 60, 61, 62, 63]
        query = [90, 91, 92, 93, 94, 50, 51, 52, 53, 60, 61, 62, 63, 99]

        hits = rolling_chunk_match(
            cached, query, chunk_size=4, cached_salt="s1", query_salt="s1"
        )
        self.assertEqual(len(hits), 2)
        self.assertEqual((hits[0].old_start, hits[0].cur_start, hits[0].rope_shift), (4, 5, 1))
        self.assertEqual((hits[1].old_start, hits[1].cur_start, hits[1].rope_shift), (8, 9, 1))

        self.assertEqual(
            rolling_chunk_match(
                cached, query, chunk_size=4, cached_salt="s1", query_salt="s2"
            ),
            [],
        )
        with self.assertRaises(ValueError):
            rolling_chunk_match(cached, query, chunk_size=0)


class TestContinuumAndCacheBlendController(unittest.TestCase):
    def test_optimal_ttl_drops_to_zero_and_validates_inputs(self) -> None:
        tau_fast, reward_fast = compute_optimal_ttl(
            [0.2, 0.4, 0.4, 0.5, 0.6, 2.5],
            reconstruct_sec=0.8,
            avg_queue_sec=0.6,
            memoryfulness_eta=0.9,
        )
        self.assertAlmostEqual(tau_fast, 0.6)
        self.assertGreater(reward_fast, 0.0)

        tau_zero, reward_zero = compute_optimal_ttl(
            [1.5, 2.0, 3.0],
            reconstruct_sec=0.3,
            avg_queue_sec=0.6,
            memoryfulness_eta=0.0,
        )
        self.assertEqual(tau_zero, 0.0)
        self.assertEqual(reward_zero, 0.0)

        with self.assertRaises(ValueError):
            compute_optimal_ttl([], 0.5, 0.5, 1.0)
        with self.assertRaises(ValueError):
            compute_optimal_ttl([-0.1, 0.5], 0.5, 0.5, 1.0)

    def test_continuum_ttl_avoids_deadlock_and_beats_eager_evict(self) -> None:
        cfg = PauseSimConfig()
        eager = simulate_tool_pause_pool("eager_evict", cfg)
        infinite = simulate_tool_pause_pool("infinite_pin", cfg)
        ttl_res = simulate_tool_pause_pool("continuum_ttl", cfg)

        self.assertFalse(eager.deadlocked)
        self.assertEqual(eager.recomputed_blocks, 16)

        self.assertTrue(infinite.deadlocked)
        self.assertEqual(infinite.completed_programs, 0)
        self.assertIsNone(infinite.avg_jct_sec)

        self.assertFalse(ttl_res.deadlocked)
        self.assertEqual(ttl_res.completed_programs, 4)
        self.assertLess(ttl_res.recomputed_blocks, eager.recomputed_blocks)
        self.assertIsNotNone(ttl_res.avg_jct_sec)
        self.assertIsNotNone(eager.avg_jct_sec)
        if ttl_res.avg_jct_sec is None or eager.avg_jct_sec is None:
            self.fail("Expected finite average JCT for completed runs")
        self.assertLess(ttl_res.avg_jct_sec, eager.avg_jct_sec)
        self.assertGreater(ttl_res.unpinned_victims, 0)

        with self.assertRaises(ValueError):
            simulate_tool_pause_pool("unknown_policy")

    def test_cacheblend_pipeline_crossover_and_validation(self) -> None:
        tiers_bw = {"DRAM": 32.0, "NVMe_SSD": 4.8}
        tiers_cost = {"DRAM": 0.012, "NVMe_SSD": 0.0015}

        dec_7b_nvme = cacheblend_pipeline_decision(
            context_len=4096,
            kv_bytes_per_token_per_layer=16384,
            full_prefill_ms_per_layer=20.0,
            tier_bandwidth_gbps={"NVMe_SSD": 4.8},
            tier_cost_per_gb_hr={"NVMe_SSD": 0.0015},
        )
        self.assertTrue(dec_7b_nvme.compute_hidden_by_io)
        self.assertAlmostEqual(
            dec_7b_nvme.recompute_ms_per_layer,
            dec_7b_nvme.recompute_ratio * 20.0,
        )

        dec_7b = cacheblend_pipeline_decision(
            context_len=4096,
            kv_bytes_per_token_per_layer=16384,
            full_prefill_ms_per_layer=20.0,
            tier_bandwidth_gbps=tiers_bw,
            tier_cost_per_gb_hr=tiers_cost,
        )
        self.assertEqual(dec_7b.chosen_tier, "DRAM")
        self.assertFalse(dec_7b.compute_hidden_by_io)

        dec_70b = cacheblend_pipeline_decision(
            context_len=4096,
            kv_bytes_per_token_per_layer=4096,
            full_prefill_ms_per_layer=46.67,
            tier_bandwidth_gbps=tiers_bw,
            tier_cost_per_gb_hr=tiers_cost,
        )
        self.assertEqual(dec_70b.chosen_tier, "NVMe_SSD")
        self.assertFalse(dec_70b.compute_hidden_by_io)
        self.assertGreater(dec_70b.recompute_ms_per_layer, dec_70b.load_ms_per_layer)
        self.assertTrue(math.isfinite(dec_70b.load_ms_per_layer))

        with self.assertRaises(ValueError):
            cacheblend_pipeline_decision(4096, 4096, 20.0, {"NVMe": 0.0}, {"NVMe": 0.1})

    def test_collect_results_emits_strict_json(self) -> None:
        payload = collect_results()
        dumped = json.dumps(payload, allow_nan=False)
        self.assertIn("continuum_ttl", dumped)


if __name__ == "__main__":
    unittest.main()
