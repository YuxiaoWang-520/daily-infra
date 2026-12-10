"""CLI runner demonstrating Section 13.04 scenarios and exporting JSON evidence."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from answers import (
    analyze_lustre_striping,
    balance_dp_save_workload,
    measure_tensor_slice_write_amplification,
    plan_s3_multipart_upload,
    simulate_tail_latency_and_ettr,
    verify_atomic_checkpoint_dir,
)
from exercises import GIB, MIB, SaveItemSpec, TailSimConfig, WriteOp


def _run_exercise_one_demos() -> dict[str, object]:
    unaligned = tuple(
        WriteOp(rank=r, offset=r * 3 * MIB, size_bytes=3 * MIB) for r in range(4)
    )
    aligned = tuple(
        WriteOp(rank=r, offset=r * 4 * MIB, size_bytes=4 * MIB) for r in range(4)
    )
    private_writes = tuple(
        WriteOp(rank=r, offset=0, size_bytes=3 * MIB) for r in range(4)
    )
    lustre_shared_bad = analyze_lustre_striping(unaligned, 4 * MIB, 4, "shared_file")
    lustre_shared_good = analyze_lustre_striping(aligned, 4 * MIB, 4, "shared_file")
    lustre_private = analyze_lustre_striping(
        private_writes, 4 * MIB, 1, "file_per_rank"
    )

    base = torch.arange(1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
    slice_amp = measure_tensor_slice_write_amplification(base[:64, :128])
    s3_plan = plan_s3_multipart_upload(
        object_size_bytes=128 * GIB,
        target_part_size_bytes=64 * MIB,
        base_prefix="ckpt/step_1000",
        object_name="rank_0007.distcp",
    )
    return {
        "lustre_shared_bad": asdict(lustre_shared_bad),
        "lustre_shared_good": asdict(lustre_shared_good),
        "lustre_private": asdict(lustre_private),
        "slice_write_amplification": asdict(slice_amp),
        "s3_multipart_plan": asdict(s3_plan),
    }


def _run_exercise_two_demos() -> dict[str, object]:
    all_ranks = (0, 1, 2, 3)
    items = (
        SaveItemSpec("w0", 4 * GIB, all_ranks),
        SaveItemSpec("w1", 4 * GIB, all_ranks),
        SaveItemSpec("w2", 4 * GIB, all_ranks),
        SaveItemSpec("w3", 4 * GIB, all_ranks),
        SaveItemSpec("opt_0", 4 * GIB, (0,)),
        SaveItemSpec("opt_1", 4 * GIB, (1,)),
        SaveItemSpec("opt_2", 4 * GIB, (2,)),
        SaveItemSpec("opt_3", 4 * GIB, (3,)),
    )
    dp_lowest = balance_dp_save_workload(items, num_ranks=4, mode="lowest_rank")
    dp_worst_fit = balance_dp_save_workload(items, num_ranks=4, mode="worst_fit")

    tail_8 = simulate_tail_latency_and_ettr(
        TailSimConfig(
            num_ranks=8,
            rank_bytes=(8 * GIB,) * 8,
            per_rank_nominal_bw_gbps=0.25,
            cluster_agg_cap_gbps=200.0,
            ckpt_interval_s=300.0,
            load_time_s=20.0,
            sync_block_s=0.5,
            trials=300,
            seed=42,
        )
    )
    tail_1024_balanced = simulate_tail_latency_and_ettr(
        TailSimConfig(
            num_ranks=1024,
            rank_bytes=(8 * GIB,) * 1024,
            per_rank_nominal_bw_gbps=0.25,
            cluster_agg_cap_gbps=200.0,
            ckpt_interval_s=300.0,
            load_time_s=20.0,
            sync_block_s=0.5,
            trials=300,
            seed=42,
        )
    )
    skewed_1024 = (20 * GIB,) + (8 * GIB,) * 1023
    tail_1024_skewed_locked = simulate_tail_latency_and_ettr(
        TailSimConfig(
            num_ranks=1024,
            rank_bytes=skewed_1024,
            per_rank_nominal_bw_gbps=0.25,
            cluster_agg_cap_gbps=200.0,
            ckpt_interval_s=300.0,
            load_time_s=20.0,
            sync_block_s=0.5,
            lock_penalty_factor=2.0,
            trials=300,
            seed=42,
        )
    )

    payloads = tuple(
        (f"tensor_{i}", bytes([i % 256]) * (4096 * (i + 1))) for i in range(8)
    )
    with tempfile.TemporaryDirectory() as tmp:
        atomic_single = verify_atomic_checkpoint_dir(
            Path(tmp) / "single", payloads, thread_count=2, single_file_per_rank=True
        )
        atomic_multi = verify_atomic_checkpoint_dir(
            Path(tmp) / "multi", payloads, thread_count=2, single_file_per_rank=False
        )

    return {
        "dp_lowest_rank": asdict(dp_lowest),
        "dp_worst_fit": asdict(dp_worst_fit),
        "tail_8_ranks": asdict(tail_8),
        "tail_1024_balanced": asdict(tail_1024_balanced),
        "tail_1024_skewed_locked": asdict(tail_1024_skewed_locked),
        "atomic_commit_single_file_per_thread": asdict(atomic_single),
        "atomic_commit_per_tensor_file": asdict(atomic_multi),
    }


def main(argv: list[str] | None = None) -> int:
    """Run Section 13.04 demos and write results JSON."""
    parser = argparse.ArgumentParser(
        description="Run Section 13.04 checkpoint I/O demos."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json.",
    )
    args = parser.parse_args(argv)

    results = {
        "exercise_1": _run_exercise_one_demos(),
        "exercise_2": _run_exercise_two_demos(),
    }
    serialized = json.dumps(results, indent=2, ensure_ascii=False)
    print(serialized)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(
            serialized + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
