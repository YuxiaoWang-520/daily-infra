"""Unit tests for Section 13.01 tiered KV cache offloading exercises."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    PrefixPreservingTieredCache,
    analyze_offload_vs_recompute,
    compute_rolling_chunk_hashes,
    find_crossover_seq_len,
    pack_paged_kv_to_2ltd_chunk,
    simulate_lazy_offload_vs_eager,
    unpack_2ltd_chunk_to_paged_kv,
)
from exercises import (  # noqa: E402
    EvictionAwareConfig,
    LazyOffloadStepEvent,
    PrefillAndTransferSpec,
)


class TestTieredKVOffload(unittest.TestCase):
    """Verify Exercise 1 and Exercise 2 behaviors and boundary guards."""

    def test_pack_and_unpack_2ltd_bit_exact(self) -> None:
        """Scattered physical blocks round-trip bit-exactly via 2LTD chunk layout."""
        torch.manual_seed(42)
        num_blocks, num_layers, block_size, num_kv_heads, head_dim = 20, 4, 16, 2, 8
        chunk_size = 64
        block_ids = [17, 2, 11, 5]

        src_paged = torch.randn(
            (num_blocks, 2, num_layers, block_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
        )
        chunk = pack_paged_kv_to_2ltd_chunk(
            src_paged, block_ids, block_size, chunk_size
        )
        self.assertEqual(
            chunk.shape, (2, num_layers, chunk_size, num_kv_heads * head_dim)
        )
        self.assertTrue(chunk.is_contiguous())

        dst_paged = torch.zeros_like(src_paged)
        target_ids = [9, 0, 18, 4]
        unpack_2ltd_chunk_to_paged_kv(
            chunk, dst_paged, target_ids, block_size, num_kv_heads, head_dim
        )
        for src_id, dst_id in zip(block_ids, target_ids, strict=True):
            self.assertTrue(torch.equal(src_paged[src_id], dst_paged[dst_id]))
        untouched = [i for i in range(num_blocks) if i not in target_ids]
        self.assertTrue(
            torch.equal(dst_paged[untouched], torch.zeros_like(dst_paged[untouched]))
        )

    def test_rolling_prefix_hash_and_sliding_window_trap(self) -> None:
        """Modifying or truncating left prefix invalidates all downstream hashes."""
        chunk_size = 256
        tokens = list(range(600))
        hashes_full = compute_rolling_chunk_hashes(tokens, chunk_size)
        self.assertEqual(len(hashes_full), 2)

        hashes_extended = compute_rolling_chunk_hashes(tokens + [999], chunk_size)
        self.assertEqual(hashes_full, hashes_extended)

        hashes_truncated = compute_rolling_chunk_hashes(tokens[16:], chunk_size)
        self.assertNotEqual(hashes_full[0], hashes_truncated[0])
        self.assertNotEqual(hashes_full[1], hashes_truncated[1])

    def test_prefix_preserving_lru_and_pinning(self) -> None:
        """Eviction drops suffix chunks before prefix chunks and skips pinned keys."""
        cache = PrefixPreservingTieredCache(l1_capacity=3, l2_capacity=4)
        k1, k2, k3 = b"c0", b"c1", b"c2"
        admit1 = cache.admit([k1, k2, k3])
        self.assertEqual(admit1.admitted_chunks, 3)
        self.assertEqual(cache.l1_keys(), [k3, k2, k1])

        k4 = b"d0"
        admit2 = cache.admit([k4])
        self.assertEqual(admit2.demoted_to_l2, 1)
        self.assertEqual(cache.l1_keys(), [k2, k1, k4])
        self.assertEqual(cache.l2_keys(), [k3])

        res = cache.lookup_prefix([k1, k2, k3], pin_in_l1=True, promote_l2=True)
        self.assertEqual(res.hit_chunks, 3)
        self.assertEqual(res.l1_hit_chunks, 2)
        self.assertEqual(res.l2_hit_chunks, 1)
        self.assertEqual(res.promoted_chunks, 1)

        admit_blocked = cache.admit([b"e0"])
        self.assertEqual(admit_blocked.skipped_due_to_pins, 1)
        self.assertEqual(admit_blocked.admitted_chunks, 0)

        cache.unpin([k1, k2, k3])
        admit_after_unpin = cache.admit([b"e0"])
        self.assertEqual(admit_after_unpin.admitted_chunks, 1)

    def test_readmit_from_l2_and_promote_false_recency(self) -> None:
        """Re-admitting L2 keys clears L2 copy; skipped promotion updates L2."""
        cache = PrefixPreservingTieredCache(l1_capacity=2, l2_capacity=3)
        cache.admit([b"a0", b"a1", b"a2"])
        self.assertEqual(cache.l2_keys(), [b"a2"])

        # Re-admitting b"a2" into L1 must remove it from L2 (no double residency)
        cache.admit([b"a2"])
        self.assertNotIn(b"a2", cache.l2_keys())
        self.assertIn(b"a2", cache.l1_keys())

        cache.admit([b"x0", b"x1"])
        l2_before = cache.l2_keys()
        res_no_promote = cache.lookup_prefix([l2_before[0]], promote_l2=False)
        self.assertEqual(res_no_promote.l2_hit_chunks, 1)
        self.assertEqual(res_no_promote.promoted_chunks, 0)
        self.assertEqual(cache.l2_keys()[-1], l2_before[0])

        # Pin all L1 slots so promote_l2=True cannot promote, yet L2 recency updates
        cache.lookup_prefix([b"x0", b"x1"], pin_in_l1=True)
        oldest_l2 = cache.l2_keys()[0]
        res_pinned_l1 = cache.lookup_prefix([oldest_l2], promote_l2=True)
        self.assertEqual(res_pinned_l1.promoted_chunks, 0)
        self.assertEqual(cache.l2_keys()[-1], oldest_l2)

    def test_prefix_lookup_stops_at_first_hole(self) -> None:
        """Causal attention prefix lookup must stop at the first missing chunk."""
        cache = PrefixPreservingTieredCache(l1_capacity=4, l2_capacity=0)
        cache.admit([b"p0", b"p1", b"p2"])
        res = cache.lookup_prefix([b"p0", b"missing", b"p2"])
        self.assertEqual(res.hit_chunks, 1)

    def test_offload_granularity_and_bandwidth_crossover(self) -> None:
        """Small 64 KiB pages collapse bandwidth; slow link yields crossover N*."""
        spec_pcie5 = PrefillAndTransferSpec(
            link_bandwidth_bps=5.0e10, io_launch_latency_s=5.0e-6
        )
        rep_page = analyze_offload_vs_recompute(
            32_768, 0, spec_pcie5, transfer_granularity_bytes=65_536
        )
        rep_chunk = analyze_offload_vs_recompute(32_768, 0, spec_pcie5)
        self.assertLess(
            rep_page.effective_bandwidth_bps, 0.25 * spec_pcie5.link_bandwidth_bps
        )
        self.assertGreater(
            rep_chunk.effective_bandwidth_bps, 0.98 * spec_pcie5.link_bandwidth_bps
        )
        self.assertLess(rep_chunk.blocking_load_time_s, rep_page.blocking_load_time_s)

        spec_slow = PrefillAndTransferSpec(
            link_bandwidth_bps=4.0e9, io_launch_latency_s=2.0e-5
        )
        rep_short = analyze_offload_vs_recompute(2048, 0, spec_slow)
        self.assertFalse(rep_short.should_load_blocking)

        crossover = find_crossover_seq_len(
            spec_slow, min_tokens=1024, max_tokens=512_000
        )
        self.assertIsNotNone(crossover)
        assert crossover is not None
        self.assertGreater(crossover, 2048)

        rep_mixed = analyze_offload_vs_recompute(16_384, 4096, spec_pcie5)
        self.assertLess(rep_mixed.layerwise_load_time_s, rep_mixed.blocking_load_time_s)

        single_layer = PrefillAndTransferSpec(num_layers=1)
        rep_single = analyze_offload_vs_recompute(1024, 256, single_layer)
        self.assertAlmostEqual(
            rep_single.blocking_load_time_s, rep_single.layerwise_load_time_s
        )

    def test_lazy_offload_vs_eager_traffic_drops_and_overdue(self) -> None:
        """Lazy offload cuts D2H traffic, drains overdue blocks, handles reuse."""
        initial_free = list(range(100))
        events = [
            LazyOffloadStepEvent(
                new_allocations=4,
                reused_block_ids=(100,),
                new_computed_block_ids=tuple(range(100, 112)),
            ),
            LazyOffloadStepEvent(
                new_allocations=4,
                reused_block_ids=tuple(range(100, 108)),
                new_computed_block_ids=tuple(range(112, 120)),
            ),
            LazyOffloadStepEvent(
                new_allocations=4,
                reused_block_ids=tuple(range(100, 112)),
                new_computed_block_ids=(),
            ),
        ]
        safe_cfg = EvictionAwareConfig(horizon_steps=2.5, max_drain_per_step=32)
        res = simulate_lazy_offload_vs_eager(initial_free, events, 65_536, safe_cfg)
        self.assertEqual(res.eager_offloaded_blocks, 20)
        self.assertEqual(res.lazy_dropped_evicted, 0)
        self.assertLess(res.lazy_offloaded_blocks, res.eager_offloaded_blocks)
        self.assertGreater(res.d2h_traffic_reduction_ratio, 0.5)

        overdue_cfg = EvictionAwareConfig(
            horizon_steps=0.5, max_drain_per_step=16, max_deferral_steps=1
        )
        overdue_res = simulate_lazy_offload_vs_eager(
            initial_free,
            [
                LazyOffloadStepEvent(new_allocations=1, new_computed_block_ids=(200,)),
                LazyOffloadStepEvent(new_allocations=1),
            ],
            65_536,
            overdue_cfg,
        )
        self.assertEqual(overdue_res.lazy_offloaded_blocks, 1)

        tight_free = list(range(6))
        heavy_events = [
            LazyOffloadStepEvent(
                new_allocations=1, new_computed_block_ids=(10, 11, 12, 13)
            ),
            LazyOffloadStepEvent(new_allocations=9, new_computed_block_ids=()),
        ]
        tight_cfg = EvictionAwareConfig(horizon_steps=0.5, max_drain_per_step=1)
        res_drop = simulate_lazy_offload_vs_eager(
            tight_free, heavy_events, 65_536, tight_cfg
        )
        self.assertGreater(res_drop.lazy_dropped_evicted, 0)

    def test_invalid_inputs_raise(self) -> None:
        """Validation guards reject malformed shapes, NaN/Inf configs, bad unpins."""
        with self.assertRaises(ValueError):
            PrefillAndTransferSpec(prefill_mfu=1.5)
        with self.assertRaises(ValueError):
            PrefillAndTransferSpec(link_bandwidth_bps=float("nan"))
        with self.assertRaises(ValueError):
            PrefillAndTransferSpec(io_launch_latency_s=float("inf"))
        with self.assertRaises(ValueError):
            EvictionAwareConfig(horizon_steps=float("nan"))
        with self.assertRaises(ValueError):
            compute_rolling_chunk_hashes([1, 2, 3], chunk_size=0)

        bad_paged = torch.zeros((4, 2, 2, 8, 2, 4))
        with self.assertRaises(ValueError):
            pack_paged_kv_to_2ltd_chunk(bad_paged, [0, 0], block_size=8, chunk_size=16)

        bad_chunk_shape = torch.zeros((2, 2, 16, 4), dtype=torch.float32)
        with self.assertRaises(ValueError):
            unpack_2ltd_chunk_to_paged_kv(bad_chunk_shape, bad_paged, [0, 1], 8, 2, 4)
        bad_chunk_dtype = torch.zeros((2, 2, 16, 8), dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            unpack_2ltd_chunk_to_paged_kv(bad_chunk_dtype, bad_paged, [0, 1], 8, 2, 4)

        cache = PrefixPreservingTieredCache(l1_capacity=2, l2_capacity=1)
        cache.admit([b"a"])
        with self.assertRaises(ValueError):
            cache.unpin([b"a"])
        with self.assertRaises(KeyError):
            cache.unpin([b"non-existent"])


if __name__ == "__main__":
    unittest.main()
