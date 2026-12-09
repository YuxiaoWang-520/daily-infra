"""CLI demonstration script exporting Section 13.03 simulation metrics."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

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


def _run_mds_demo() -> dict[str, object]:
    """Run MDS shard packing and O(1) random read demonstration."""
    samples = [f"img-{i:04d}-{'A' * (96 + (i % 5) * 16)}".encode() for i in range(512)]
    shards, spanner = pack_mds_shards(samples, size_limit_bytes=8192, span_size=32)
    sample_id_probe = 317
    sid, rel_idx = resolve_spanner(spanner, sample_id_probe)
    probe_payload = read_mds_sample(shards[sid], rel_idx)
    if probe_payload != samples[sample_id_probe]:
        raise RuntimeError("MDS probe payload mismatch")

    return {
        "raw_small_files": len(samples),
        "packed_mds_shards": len(shards),
        "raw_metadata_rpcs_per_epoch": len(samples),
        "packed_metadata_rpcs_per_epoch": len(shards) + 1,
        "rpc_reduction_factor": round(len(samples) / (len(shards) + 1), 2),
        "probe_sample_id": sample_id_probe,
        "probe_shard_id": sid,
        "probe_relative_idx": rel_idx,
        "probe_bytes": len(probe_payload),
    }


def _run_local_shard_cache_demo() -> list[dict[str, object]]:
    """Run Exercise 1 local shard cache comparisons."""
    cfg = LocalShardCacheConfig(
        num_shards=16,
        samples_per_shard=64,
        cache_limit_shards=7,
        num_nodes=4,
        epochs=3,
        seed=7,
    )
    configs = (
        ("global_randperm", "lru"),
        ("global_randperm", "two_random"),
        ("global_randperm", "minio_no_evict"),
        ("canonical_py1s", "lru"),
    )
    return [
        asdict(simulate_local_shard_cache(cfg, shuf, evict)) for shuf, evict in configs
    ]


def _run_distributed_pool_demos() -> tuple[
    list[dict[str, object]], list[dict[str, object]]
]:
    """Run Exercise 2 distributed pool (120%) and tight Quiver (20%, 2-job) demos."""
    pool_cfg = DistributedCacheConfig(
        num_nodes=4,
        num_items=100,
        chunk_size=10,
        local_cache_items_per_node=30,
        num_concurrent_jobs=1,
        epochs=3,
    )
    pool_results = [
        asdict(simulate_distributed_dataset_cache(pool_cfg, policy))
        for policy in ("isolated_lru", "isolated_minio", "coordl_partitioned")
    ]

    tight_cfg = DistributedCacheConfig(
        num_nodes=4,
        num_items=100,
        chunk_size=10,
        local_cache_items_per_node=5,
        num_concurrent_jobs=2,
        epochs=3,
    )
    tight_results = [
        asdict(simulate_distributed_dataset_cache(tight_cfg, policy))
        for policy in ("isolated_lru", "quiver_substitutable")
    ]
    return pool_results, tight_results


def _run_metadata_consistency_demo() -> list[dict[str, object]]:
    """Run Exercise 2 metadata cache consistency comparisons."""
    cfg = MetaConsistencyConfig(
        num_files=20,
        ttl_s=10.0,
        update_time_s=5.0,
        total_duration_s=15.0,
        read_interval_s=1.0,
    )
    return [
        asdict(simulate_metadata_cache_consistency(cfg, mode))
        for mode in ("no_cache", "ttl_only", "bcast_invalidation")
    ]


def run_all_demos() -> dict[str, object]:
    """Run all Section 13.03 demonstrations and return structured metrics."""
    pool_results, tight_results = _run_distributed_pool_demos()
    return {
        "exercise1_mds_packing": _run_mds_demo(),
        "exercise1_local_shard_cache": _run_local_shard_cache_demo(),
        "exercise2_distributed_pool_120pct": pool_results,
        "exercise2_quiver_tight_20pct_2jobs": tight_results,
        "exercise2_metadata_consistency": _run_metadata_consistency_demo(),
    }


def main() -> None:
    """Parse arguments, execute demonstrations, and write JSON results."""
    parser = argparse.ArgumentParser(
        description="Run Section 13.03 CPU demonstrations."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where results.json will be written.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(run_all_demos(), indent=2, ensure_ascii=False)
    out_file = args.output_dir / "results.json"
    out_file.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
