"""Unit tests for Section 13.03 exercises and reference answers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from answers import (
    pack_mds_shards,
    read_mds_sample,
    resolve_spanner,
    simulate_distributed_dataset_cache,
    simulate_local_shard_cache,
    simulate_metadata_cache_consistency,
)
from exercises import (
    DistributedCacheConfig,
    LocalShardCacheConfig,
    MetaConsistencyConfig,
)


class TestExercise1MdsPackingAndLocalCache(unittest.TestCase):
    """Validate MDS binary shard packing, Spanner lookup, and local cache locality."""

    def test_pack_spanner_and_random_read_roundtrip(self) -> None:
        samples = [
            f"sample-{idx:04d}-{'x' * ((idx % 7) * 5 + 3)}".encode()
            for idx in range(53)
        ]
        shards, spanner = pack_mds_shards(samples, size_limit_bytes=256, span_size=8)

        self.assertGreater(len(shards), 3)
        self.assertEqual(spanner.num_samples, len(samples))

        for gid, expected in enumerate(samples):
            sid, rel_idx = resolve_spanner(spanner, gid)
            actual = read_mds_sample(shards[sid], rel_idx)
            self.assertEqual(actual, expected)

        with self.assertRaises(IndexError):
            resolve_spanner(spanner, -1)
        with self.assertRaises(IndexError):
            resolve_spanner(spanner, len(samples))
        with self.assertRaises(IndexError):
            read_mds_sample(shards[0], shards[0].num_samples)

    def test_oversized_single_sample_forms_own_shard(self) -> None:
        samples = [b"small", b"Z" * 512, b"tail"]
        shards, spanner = pack_mds_shards(samples, size_limit_bytes=64, span_size=2)
        self.assertEqual(len(shards), 3)
        for gid, expected in enumerate(samples):
            sid, rel_idx = resolve_spanner(spanner, gid)
            self.assertEqual(read_mds_sample(shards[sid], rel_idx), expected)

    def test_local_shard_cache_thrashing_vs_canonical_locality(self) -> None:
        cfg = LocalShardCacheConfig(
            num_shards=16,
            samples_per_shard=32,
            cache_limit_shards=6,
            num_nodes=4,
            epochs=3,
        )
        global_lru = simulate_local_shard_cache(cfg, "global_randperm", "lru")
        global_minio = simulate_local_shard_cache(
            cfg, "global_randperm", "minio_no_evict"
        )
        global_two_random = simulate_local_shard_cache(
            cfg, "global_randperm", "two_random"
        )
        canonical_lru = simulate_local_shard_cache(cfg, "canonical_py1s", "lru")

        self.assertGreater(global_lru.evictions, 0)
        self.assertGreater(global_two_random.evictions, 0)
        self.assertEqual(global_minio.evictions, 0)
        self.assertGreater(
            global_lru.steady_downloads_after_epoch1,
            global_minio.steady_downloads_after_epoch1,
        )

        self.assertEqual(canonical_lru.steady_downloads_after_epoch1, 0)
        self.assertEqual(canonical_lru.steady_hit_rate, 1.0)
        self.assertEqual(canonical_lru.evictions, 0)

    def test_single_epoch_local_cache_and_input_validation(self) -> None:
        one_ep = simulate_local_shard_cache(
            LocalShardCacheConfig(
                num_shards=8,
                samples_per_shard=8,
                cache_limit_shards=4,
                num_nodes=2,
                epochs=1,
            ),
            "canonical_py1s",
            "lru",
        )
        self.assertEqual(one_ep.steady_hit_rate, 0.0)
        self.assertEqual(one_ep.steady_downloads_after_epoch1, 0)

        with self.assertRaises(ValueError):
            pack_mds_shards([], size_limit_bytes=128)
        with self.assertRaises(ValueError):
            pack_mds_shards([b"a"], size_limit_bytes=0)
        with self.assertRaises(ValueError):
            pack_mds_shards([b"a"], size_limit_bytes=True)
        with self.assertRaises(ValueError):
            simulate_local_shard_cache(
                LocalShardCacheConfig(
                    num_shards=4,
                    samples_per_shard=8,
                    cache_limit_shards=2,
                    num_nodes=8,
                    epochs=2,
                ),
                "canonical_py1s",
                "lru",
            )
        with self.assertRaises(ValueError):
            simulate_local_shard_cache(
                LocalShardCacheConfig(seed=True),
                "canonical_py1s",
                "lru",
            )


class TestExercise2DistributedCacheAndMetaConsistency(unittest.TestCase):
    """Validate CoorDL partitioned, Quiver substitutable, and BCAST meta cache."""

    def test_coordl_partitioned_eliminates_fetch_stalls(self) -> None:
        cfg = DistributedCacheConfig(
            num_nodes=4,
            num_items=100,
            chunk_size=10,
            local_cache_items_per_node=30,
            num_concurrent_jobs=1,
            epochs=3,
        )
        lru = simulate_distributed_dataset_cache(cfg, "isolated_lru")
        minio = simulate_distributed_dataset_cache(cfg, "isolated_minio")
        coordl = simulate_distributed_dataset_cache(cfg, "coordl_partitioned")

        self.assertFalse(lru.fetch_stall_eliminated)
        self.assertFalse(minio.fetch_stall_eliminated)
        self.assertTrue(coordl.fetch_stall_eliminated)
        self.assertEqual(coordl.steady_remote_misses_after_epoch1, 0)
        self.assertGreater(coordl.peer_hits, 0)
        self.assertGreater(
            coordl.steady_effective_fetch_mb_s, minio.steady_effective_fetch_mb_s
        )
        self.assertGreater(
            minio.steady_effective_fetch_mb_s, lru.steady_effective_fetch_mb_s
        )

    def test_quiver_substitutable_reduces_remote_misses_in_tight_cache(self) -> None:
        cfg = DistributedCacheConfig(
            num_nodes=4,
            num_items=100,
            chunk_size=10,
            local_cache_items_per_node=5,
            num_concurrent_jobs=2,
            epochs=3,
        )
        lru = simulate_distributed_dataset_cache(cfg, "isolated_lru")
        quiver = simulate_distributed_dataset_cache(cfg, "quiver_substitutable")

        self.assertEqual(lru.total_accesses, quiver.total_accesses)
        self.assertLess(quiver.remote_misses, lru.remote_misses * 0.5)
        self.assertGreater(
            quiver.steady_effective_fetch_mb_s, lru.steady_effective_fetch_mb_s
        )

    def test_metadata_cache_consistency_and_ieee_step_precision(self) -> None:
        cfg = MetaConsistencyConfig(
            num_files=20,
            ttl_s=10.0,
            update_time_s=5.0,
            total_duration_s=15.0,
            read_interval_s=1.0,
        )
        no_cache = simulate_metadata_cache_consistency(cfg, "no_cache")
        ttl_only = simulate_metadata_cache_consistency(cfg, "ttl_only")
        bcast = simulate_metadata_cache_consistency(cfg, "bcast_invalidation")

        self.assertEqual(no_cache.stale_reads, 0)
        self.assertEqual(no_cache.server_rpcs, no_cache.total_reads)
        self.assertGreater(ttl_only.stale_reads, 0)
        self.assertGreater(ttl_only.rpc_reduction_ratio, 0.8)
        self.assertEqual(bcast.stale_reads, 0)
        self.assertGreater(bcast.rpc_reduction_ratio, 0.8)

        # Verify 0.3 / 0.1 does not truncate final step and ttl_s=0.0 disables hits.
        exact_cfg = MetaConsistencyConfig(
            num_files=2,
            ttl_s=0.0,
            update_time_s=0.15,
            total_duration_s=0.3,
            read_interval_s=0.1,
        )
        zero_ttl = simulate_metadata_cache_consistency(exact_cfg, "ttl_only")
        self.assertEqual(zero_ttl.total_reads, 8)
        self.assertEqual(zero_ttl.cache_hits, 0)
        self.assertEqual(zero_ttl.stale_reads, 0)

    def test_exercise2_validation(self) -> None:
        with self.assertRaises(ValueError):
            simulate_distributed_dataset_cache(
                DistributedCacheConfig(num_items=101, chunk_size=10),
                "coordl_partitioned",
            )
        with self.assertRaises(ValueError):
            simulate_distributed_dataset_cache(
                DistributedCacheConfig(epochs=1),
                "coordl_partitioned",
            )
        with self.assertRaises(ValueError):
            simulate_distributed_dataset_cache(
                DistributedCacheConfig(
                    num_nodes=2, local_cache_items_per_node=4, chunk_size=10
                ),
                "quiver_substitutable",
            )
        with self.assertRaises(ValueError):
            simulate_distributed_dataset_cache(
                DistributedCacheConfig(local_nvme_mb_s=math.nan),
                "isolated_lru",
            )
        with self.assertRaises(ValueError):
            simulate_distributed_dataset_cache(DistributedCacheConfig(), "unknown")
        with self.assertRaises(ValueError):
            simulate_metadata_cache_consistency(
                MetaConsistencyConfig(ttl_s=math.inf),
                "ttl_only",
            )
        with self.assertRaises(ValueError):
            simulate_metadata_cache_consistency(MetaConsistencyConfig(), "bad")


if __name__ == "__main__":
    unittest.main()
