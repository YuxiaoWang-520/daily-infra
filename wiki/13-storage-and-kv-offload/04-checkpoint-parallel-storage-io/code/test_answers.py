"""Unit tests for Section 13.04: Checkpoint parallel storage I/O."""

from __future__ import annotations

import json
import tempfile
import unittest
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


class TestStripingAndStorageLimits(unittest.TestCase):
    """Verify Lustre striping alignment, Tensor slice clone, and S3 multipart bounds."""

    def test_lustre_unaligned_shared_vs_aligned_and_private(self) -> None:
        unaligned_writes = tuple(
            WriteOp(rank=r, offset=r * 3 * MIB, size_bytes=3 * MIB) for r in range(4)
        )
        shared_bad = analyze_lustre_striping(
            unaligned_writes, stripe_size=4 * MIB, stripe_count=4, mode="shared_file"
        )
        self.assertEqual(shared_bad.cross_boundary_splits, 2)
        self.assertEqual(shared_bad.ldlm_conflict_pairs, 3)
        self.assertEqual(shared_bad.ost_bytes, (4 * MIB, 4 * MIB, 4 * MIB, 0))

        aligned_writes = tuple(
            WriteOp(rank=r, offset=r * 4 * MIB, size_bytes=4 * MIB) for r in range(4)
        )
        shared_good = analyze_lustre_striping(
            aligned_writes, stripe_size=4 * MIB, stripe_count=4, mode="shared_file"
        )
        self.assertEqual(shared_good.cross_boundary_splits, 0)
        self.assertEqual(shared_good.ldlm_conflict_pairs, 0)
        self.assertEqual(shared_good.ost_bytes, (4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB))

        private_writes = tuple(
            WriteOp(rank=r, offset=0, size_bytes=3 * MIB) for r in range(4)
        )
        private_good = analyze_lustre_striping(
            private_writes, stripe_size=4 * MIB, stripe_count=1, mode="file_per_rank"
        )
        self.assertEqual(private_good.cross_boundary_splits, 0)
        self.assertEqual(private_good.ldlm_conflict_pairs, 0)
        self.assertEqual(private_good.ost_bytes, (3 * MIB * 4,))

    def test_striping_validation_rejects_bool_and_invalid(self) -> None:
        writes = (WriteOp(rank=0, offset=0, size_bytes=1024),)
        with self.assertRaises(TypeError):
            analyze_lustre_striping(
                writes, stripe_size=True, stripe_count=4, mode="shared_file"
            )
        with self.assertRaises(ValueError):
            analyze_lustre_striping(
                writes, stripe_size=0, stripe_count=4, mode="shared_file"
            )

    def test_tensor_slice_write_amplification_eliminated(self) -> None:
        base = torch.arange(1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
        sliced_view = base[:64, :128]
        report = measure_tensor_slice_write_amplification(sliced_view)

        self.assertEqual(report.logical_bytes, 64 * 128 * 4)
        self.assertEqual(report.raw_storage_bytes, 1024 * 1024 * 4)
        self.assertEqual(report.cloned_storage_bytes, report.logical_bytes)
        self.assertAlmostEqual(report.raw_amplification_ratio, 128.0)
        self.assertTrue(report.cloned_matches_values)
        self.assertTrue(report.isolated_from_mutation)

    def test_tensor_slice_edge_dtypes_empty_and_inference_mode(self) -> None:
        cases = (
            torch.full((4, 4), 127, dtype=torch.int8)[:2, :2],
            torch.full((4, 4), True, dtype=torch.bool)[:2, :2],
            torch.full((4, 4), 1e9, dtype=torch.float32)[:2, :2],
            torch.empty((0, 4), dtype=torch.float32),
        )
        for view in cases:
            rep = measure_tensor_slice_write_amplification(view)
            self.assertTrue(rep.cloned_matches_values)
            self.assertTrue(rep.isolated_from_mutation)

        with torch.inference_mode():
            inf_view = torch.ones((8, 8), dtype=torch.float32)[:2, :2]
            rep_inf = measure_tensor_slice_write_amplification(inf_view)
            self.assertTrue(rep_inf.cloned_matches_values)
            self.assertTrue(rep_inf.isolated_from_mutation)

    def test_s3_multipart_constraints_and_prefix_distribution(self) -> None:
        # 128 GiB checkpoint file with 64 MiB part -> 2048 parts, compliant
        plan = plan_s3_multipart_upload(
            object_size_bytes=128 * GIB,
            target_part_size_bytes=64 * MIB,
            base_prefix="ckpt/step_1000",
            object_name="rank_0007.distcp",
        )
        self.assertEqual(plan.num_parts, 2048)
        self.assertEqual(plan.last_part_bytes, 64 * MIB)
        self.assertEqual(len(plan.prefix_bucket), 2)
        self.assertTrue(
            plan.object_key.startswith(f"ckpt/step_1000/{plan.prefix_bucket}/")
        )

        # Leading slash produces identical prefix bucket and clean object key
        plan_slash = plan_s3_multipart_upload(
            object_size_bytes=128 * GIB,
            target_part_size_bytes=64 * MIB,
            base_prefix="ckpt/step_1000",
            object_name="/rank_0007.distcp",
        )
        self.assertEqual(plan_slash.object_key, plan.object_key)
        self.assertEqual(plan_slash.prefix_bucket, plan.prefix_bucket)

        # 64 GiB with 5 MiB part exceeds 10,000 parts (13,108 parts)
        with self.assertRaises(ValueError):
            plan_s3_multipart_upload(
                object_size_bytes=64 * GIB,
                target_part_size_bytes=5 * MIB,
                base_prefix="ckpt",
                object_name="big.distcp",
            )

        # Sub-5 MiB part on multi-part object is rejected (including <= 5 MiB total)
        for obj_size in (64 * MIB, 4 * MIB):
            with self.assertRaises(ValueError):
                plan_s3_multipart_upload(
                    object_size_bytes=obj_size,
                    target_part_size_bytes=1 * MIB,
                    base_prefix="ckpt",
                    object_name="mid.distcp",
                )

        # Slash-only object_name is rejected
        with self.assertRaises(ValueError):
            plan_s3_multipart_upload(
                object_size_bytes=4 * MIB,
                target_part_size_bytes=4 * MIB,
                base_prefix="ckpt",
                object_name="/",
            )


class TestBalancingTailLatencyAndAtomicCommit(unittest.TestCase):
    """Verify Worst-Fit DP balancing, tail-latency skew, and atomic commit."""

    def test_dp_dedup_lowest_rank_vs_worst_fit(self) -> None:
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
        naive = balance_dp_save_workload(items, num_ranks=4, mode="lowest_rank")
        balanced = balance_dp_save_workload(items, num_ranks=4, mode="worst_fit")

        self.assertEqual(naive.max_bytes, 20 * GIB)
        self.assertAlmostEqual(naive.imbalance_ratio, 2.5)
        self.assertEqual(balanced.max_bytes, 8 * GIB)
        self.assertEqual(balanced.rank_bytes, (8 * GIB, 8 * GIB, 8 * GIB, 8 * GIB))
        self.assertAlmostEqual(balanced.imbalance_ratio, 1.0)

    def test_tail_latency_amplification_and_backpressure(self) -> None:
        cfg_8 = TailSimConfig(
            num_ranks=8,
            rank_bytes=(8 * GIB,) * 8,
            per_rank_nominal_bw_gbps=0.25,
            cluster_agg_cap_gbps=200.0,
            ckpt_interval_s=120.0,
            load_time_s=20.0,
            sync_block_s=0.5,
            trials=300,
            seed=7,
        )
        cfg_1024 = TailSimConfig(
            num_ranks=1024,
            rank_bytes=(8 * GIB,) * 1024,
            per_rank_nominal_bw_gbps=0.25,
            cluster_agg_cap_gbps=200.0,
            ckpt_interval_s=120.0,
            load_time_s=20.0,
            sync_block_s=0.5,
            trials=300,
            seed=7,
        )
        r8 = simulate_tail_latency_and_ettr(cfg_8)
        r1024 = simulate_tail_latency_and_ettr(cfg_1024)

        self.assertGreater(r1024.p50_save_s, r8.p50_save_s)
        self.assertGreater(r1024.p99_save_s, r8.p99_save_s)
        self.assertGreater(r1024.backpressure_rate, 0.5)
        self.assertLess(r1024.ettr_bytecheckpoint, r8.ettr_bytecheckpoint)

    def test_atomic_checkpoint_dir_bucketing_and_metadata(self) -> None:
        payloads = tuple(
            (f"tensor_{i}", bytes([i % 256]) * (1024 * (i + 1))) for i in range(6)
        )
        with tempfile.TemporaryDirectory() as tmp:
            dir_single = Path(tmp) / "single"
            rep_single = verify_atomic_checkpoint_dir(
                dir_single, payloads, thread_count=2, single_file_per_rank=True
            )
            self.assertEqual(rep_single.bucket_count, 2)
            self.assertTrue(rep_single.metadata_exists)
            self.assertEqual(rep_single.leftover_tmp_files, 0)
            self.assertEqual(
                rep_single.total_written_bytes, sum(len(p[1]) for p in payloads)
            )
            meta = json.loads((dir_single / ".metadata").read_text(encoding="utf-8"))
            self.assertEqual(set(meta), {name for name, _ in payloads})
            for name, raw in payloads:
                entry = meta[name]
                blob = (dir_single / entry["file"]).read_bytes()
                start = entry["offset"]
                self.assertEqual(blob[start : start + entry["length"]], raw)

            with self.assertRaises(ValueError):
                verify_atomic_checkpoint_dir(
                    dir_single,
                    (("dup", b"a"), ("dup", b"b")),
                    thread_count=1,
                    single_file_per_rank=True,
                )

            dir_multi = Path(tmp) / "multi"
            rep_multi = verify_atomic_checkpoint_dir(
                dir_multi, payloads, thread_count=2, single_file_per_rank=False
            )
            self.assertEqual(rep_multi.bucket_count, 6)
            self.assertTrue(rep_multi.metadata_exists)
            self.assertEqual(rep_multi.leftover_tmp_files, 0)


if __name__ == "__main__":
    unittest.main()
