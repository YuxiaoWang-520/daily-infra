"""Unit tests for Section 10.03: weight sync, resharding, and bucketed latency model."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch

from answers import (
    build_synthetic_hf_weights,
    default_70b_profiles,
    interleave_hf_to_megatron_qkv,
    model_bucketed_weight_sync,
    reconstruct_hf_from_rollout_replica,
    reshard_training_to_rollout,
    run_exercise1_suite,
    run_exercise2_suite,
    shard_training_weights,
    tensors_bit_equal,
    uninterleave_megatron_qkv,
)
from exercises import (
    GIB,
    MIB,
    ParallelConfig,
    QkvHeadSpec,
    SyncHardwareProfile,
    SyncMode,
    Topology,
    TransformerSpec,
)

CODE_DIR = Path(__file__).resolve().parent


class TestExercise1Resharding(unittest.TestCase):
    """Verify bit-exact resharding, Megatron GQA un-interleaving, and traffic bounds."""

    def setUp(self) -> None:
        self.spec = TransformerSpec(
            num_layers=4,
            hidden_size=64,
            num_q_heads=8,
            num_kv_heads=4,
            head_dim=8,
            intermediate_size=128,
        )
        self.full_fp32 = build_synthetic_hf_weights(self.spec, seed=42)
        self.ref_bf16 = {
            k: v.to(dtype=torch.bfloat16) for k, v in self.full_fp32.items()
        }

    def test_raw_bit_equality_distinguishes_signed_zeros(self) -> None:
        pos_zero = torch.tensor([0.0], dtype=torch.bfloat16)
        neg_zero = torch.tensor([-0.0], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(pos_zero, neg_zero))
        self.assertFalse(tensors_bit_equal(pos_zero, neg_zero))
        self.assertTrue(tensors_bit_equal(neg_zero, neg_zero.clone()))

    def test_megatron_gqa_qkv_interleave_roundtrip_and_naive_split_trap(self) -> None:
        q = self.full_fp32["model.layers.0.self_attn.q_proj.weight"]
        k = self.full_fp32["model.layers.0.self_attn.k_proj.weight"]
        v = self.full_fp32["model.layers.0.self_attn.v_proj.weight"]
        head_spec = self.spec.qkv_head_spec

        packed_mcore = interleave_hf_to_megatron_qkv(q, k, v, head_spec)
        q_out, k_out, v_out = uninterleave_megatron_qkv(packed_mcore, head_spec)
        self.assertTrue(tensors_bit_equal(q, q_out))
        self.assertTrue(tensors_bit_equal(k, k_out))
        self.assertTrue(tensors_bit_equal(v, v_out))

        # Naive contiguous split corrupts GQA heads when num_kv_heads > 1.
        naive_q, naive_k, naive_v = torch.split(
            packed_mcore, [self.spec.q_dim, self.spec.kv_dim, self.spec.kv_dim], dim=0
        )
        self.assertFalse(tensors_bit_equal(q, naive_q))
        self.assertFalse(tensors_bit_equal(k, naive_k))
        self.assertFalse(tensors_bit_equal(v, naive_v))

    def test_megatron_mqa_and_tp_sharded_qkv_end_to_end_to_vllm_bf16(self) -> None:
        # 1. MQA (num_kv_heads == 1) round-trip bit-exactness.
        mqa_spec = QkvHeadSpec(num_q_heads=8, num_kv_heads=1, head_dim=8)
        gen = torch.Generator(device="cpu").manual_seed(99)
        q_mqa = torch.randn((64, 64), generator=gen, dtype=torch.bfloat16)
        k_mqa = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
        v_mqa = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
        mqa_packed = interleave_hf_to_megatron_qkv(q_mqa, k_mqa, v_mqa, mqa_spec)
        q_m, k_m, v_m = uninterleave_megatron_qkv(mqa_packed, mqa_spec)
        self.assertTrue(tensors_bit_equal(q_mqa, q_m))
        self.assertTrue(tensors_bit_equal(k_mqa, k_m))
        self.assertTrue(tensors_bit_equal(v_mqa, v_m))

        # 2. TP-sharded Megatron linear_qkv -> local un-interleave -> reshard -> vLLM.
        cfg = ParallelConfig(tp_train=4, pp_train=2, fsdp_train=1, tp_rollout=2)
        local_head_spec = QkvHeadSpec(
            num_q_heads=self.spec.num_q_heads // cfg.tp_train,
            num_kv_heads=self.spec.num_kv_heads // cfg.tp_train,
            head_dim=self.spec.head_dim,
        )
        mcore_train_shards = shard_training_weights(self.full_fp32, self.spec, cfg)
        for gpu_id in range(cfg.world_size):
            shard = mcore_train_shards[gpu_id]
            for layer_idx in range(self.spec.num_layers):
                q_key = f"model.layers.{layer_idx}.self_attn.q_proj.weight"
                if q_key not in shard:
                    continue
                k_key = f"model.layers.{layer_idx}.self_attn.k_proj.weight"
                v_key = f"model.layers.{layer_idx}.self_attn.v_proj.weight"
                local_mcore = interleave_hf_to_megatron_qkv(
                    shard[q_key], shard[k_key], shard[v_key], local_head_spec
                )
                # Simulate Megatron-Bridge un-interleaving each TP rank's local QKV.
                q_l, k_l, v_l = uninterleave_megatron_qkv(local_mcore, local_head_spec)
                shard[q_key], shard[k_key], shard[v_key] = q_l, k_l, v_l

        rollout_shards, _report = reshard_training_to_rollout(
            mcore_train_shards, self.spec, cfg
        )
        for rep_id in range(cfg.num_rollout_replicas):
            rebuilt = reconstruct_hf_from_rollout_replica(
                rollout_shards, self.spec, cfg, rep_id
            )
            for name, ref_t in self.ref_bf16.items():
                self.assertTrue(tensors_bit_equal(rebuilt[name], ref_t))

    def test_bit_exact_resharding_across_parallelism_matrix(self) -> None:
        matrix = (
            ParallelConfig(tp_train=4, pp_train=2, fsdp_train=1, tp_rollout=2),
            ParallelConfig(tp_train=4, pp_train=2, fsdp_train=2, tp_rollout=2),
            ParallelConfig(tp_train=4, pp_train=2, fsdp_train=2, tp_rollout=4),
            ParallelConfig(tp_train=2, pp_train=2, fsdp_train=2, tp_rollout=4),
            ParallelConfig(tp_train=1, pp_train=1, fsdp_train=4, tp_rollout=2),
            ParallelConfig(tp_train=2, pp_train=4, fsdp_train=1, tp_rollout=1),
            ParallelConfig(tp_train=4, pp_train=1, fsdp_train=1, tp_rollout=4),
            ParallelConfig(tp_train=1, pp_train=1, fsdp_train=1, tp_rollout=1),
        )
        for cfg in matrix:
            with self.subTest(cfg=cfg):
                train_shards = shard_training_weights(self.full_fp32, self.spec, cfg)
                rollout_shards, report = reshard_training_to_rollout(
                    train_shards, self.spec, cfg
                )
                self.assertEqual(len(rollout_shards), cfg.world_size)
                for rep_id in range(cfg.num_rollout_replicas):
                    rebuilt = reconstruct_hf_from_rollout_replica(
                        rollout_shards, self.spec, cfg, rep_id
                    )
                    self.assertEqual(set(rebuilt.keys()), set(self.ref_bf16.keys()))
                    for name, ref_t in self.ref_bf16.items():
                        self.assertEqual(rebuilt[name].dtype, torch.bfloat16)
                        self.assertTrue(
                            tensors_bit_equal(rebuilt[name], ref_t),
                            msg=f"Mismatch in {name} for cfg={cfg}, rep={rep_id}",
                        )
                # Traffic monotonicity: direct <= subgroup <= naive.
                self.assertLessEqual(
                    report.direct_min_overlap_bytes, report.subgroup_allgather_bytes
                )
                self.assertLessEqual(
                    report.subgroup_allgather_bytes, report.naive_gather_broadcast_bytes
                )
                # Savings ratio must always serialize cleanly under allow_nan=False.
                json.dumps(report.savings_vs_naive_ratio, allow_nan=False)

    def test_non_divisible_tp_ratio_2_to_3_and_max_subgroup_size(self) -> None:
        # Dimensions divisible by both 2 and 3 (heads=12, kv=6, inter=144).
        spec_23 = TransformerSpec(
            num_layers=3,
            hidden_size=96,
            num_q_heads=12,
            num_kv_heads=6,
            head_dim=8,
            intermediate_size=144,
        )
        full = build_synthetic_hf_weights(spec_23, seed=7)
        ref_bf16 = {k: v.to(dtype=torch.bfloat16) for k, v in full.items()}
        cfg = ParallelConfig(tp_train=2, pp_train=3, fsdp_train=1, tp_rollout=3)

        train_shards = shard_training_weights(full, spec_23, cfg)
        rollout_shards, report = reshard_training_to_rollout(train_shards, spec_23, cfg)

        # Rollout tp_r=1 overlaps BOTH tp_train=0 and tp_train=1 -> max overlap is 2.
        self.assertEqual(report.subgroup_size, 2 * 3 * 1)
        self.assertLess(
            report.direct_min_overlap_bytes, report.subgroup_allgather_bytes
        )
        for rep_id in range(cfg.num_rollout_replicas):
            rebuilt = reconstruct_hf_from_rollout_replica(
                rollout_shards, spec_23, cfg, rep_id
            )
            for name, ref_t in ref_bf16.items():
                self.assertTrue(tensors_bit_equal(rebuilt[name], ref_t))

    def test_zero_cross_rank_traffic_and_world_size_one_ratios(self) -> None:
        # Case A: world_size == 4 with exact match -> direct=0, naive>0 -> None.
        cfg4 = ParallelConfig(tp_train=4, pp_train=1, fsdp_train=1, tp_rollout=4)
        _r4, report4 = reshard_training_to_rollout(
            shard_training_weights(self.full_fp32, self.spec, cfg4), self.spec, cfg4
        )
        self.assertEqual(report4.direct_min_overlap_bytes, 0)
        self.assertEqual(report4.subgroup_allgather_bytes, 0)
        self.assertIsNone(report4.savings_vs_naive_ratio)

        # Case B: world_size == 1 -> direct=0, naive=0 -> ratio 1.0.
        cfg1 = ParallelConfig(tp_train=1, pp_train=1, fsdp_train=1, tp_rollout=1)
        _r1, report1 = reshard_training_to_rollout(
            shard_training_weights(self.full_fp32, self.spec, cfg1), self.spec, cfg1
        )
        self.assertEqual(report1.direct_min_overlap_bytes, 0)
        self.assertEqual(report1.naive_gather_broadcast_bytes, 0)
        self.assertEqual(report1.savings_vs_naive_ratio, 1.0)

    def test_exact_divisible_tp_subgroup_equals_direct_bytes(self) -> None:
        cfg = ParallelConfig(tp_train=4, pp_train=2, fsdp_train=2, tp_rollout=2)
        train_shards = shard_training_weights(self.full_fp32, self.spec, cfg)
        _rollout_shards, report = reshard_training_to_rollout(
            train_shards, self.spec, cfg
        )
        self.assertEqual(report.subgroup_size, (4 // 2) * 2 * 2)
        self.assertEqual(
            report.subgroup_allgather_bytes, report.direct_min_overlap_bytes
        )
        if report.savings_vs_naive_ratio is None:
            self.fail("Expected finite savings_vs_naive_ratio for 4->2 resharding")
        self.assertGreater(report.savings_vs_naive_ratio, 2.0)

    def test_malformed_shards_rejected_without_silent_broadcast(self) -> None:
        cfg = ParallelConfig(tp_train=4, pp_train=2, fsdp_train=1, tp_rollout=2)
        train_shards = shard_training_weights(self.full_fp32, self.spec, cfg)

        # Replace shard with size-1 tensor that would silently broadcast under copy_.
        bad_shape = [dict(s) for s in train_shards]
        bad_shape[0]["model.layers.0.self_attn.q_proj.weight"] = torch.zeros(
            (1, 64), dtype=torch.float32
        )
        with self.assertRaises(ValueError):
            reshard_training_to_rollout(bad_shape, self.spec, cfg)

        # Missing required shard key raises KeyError.
        missing_key = [dict(s) for s in train_shards]
        del missing_key[0]["model.layers.0.self_attn.q_proj.weight"]
        with self.assertRaises(KeyError):
            reshard_training_to_rollout(missing_key, self.spec, cfg)

        # Malformed rollout_shards rejected in reconstruct_hf_from_rollout_replica.
        rollout_shards, _ = reshard_training_to_rollout(train_shards, self.spec, cfg)
        with self.assertRaises(ValueError):
            reconstruct_hf_from_rollout_replica(rollout_shards[:-1], self.spec, cfg, 0)

        bad_dtype = [dict(s) for s in rollout_shards]
        bad_dtype[0]["model.layers.0.self_attn.qkv_proj.weight"] = bad_dtype[0][
            "model.layers.0.self_attn.qkv_proj.weight"
        ].to(dtype=torch.float32)
        with self.assertRaises(ValueError):
            reconstruct_hf_from_rollout_replica(bad_dtype, self.spec, cfg, 0)

        bad_rollout_shape = [dict(s) for s in rollout_shards]
        bad_rollout_shape[0]["model.layers.0.self_attn.o_proj.weight"] = torch.zeros(
            (1, 32), dtype=torch.bfloat16
        )
        with self.assertRaises(ValueError):
            reconstruct_hf_from_rollout_replica(bad_rollout_shape, self.spec, cfg, 0)

        missing_rollout_key = [dict(s) for s in rollout_shards]
        del missing_rollout_key[0]["model.layers.0.mlp.down_proj.weight"]
        with self.assertRaises(KeyError):
            reconstruct_hf_from_rollout_replica(missing_rollout_key, self.spec, cfg, 0)

    def test_invalid_configs_and_qkv_inputs_raise_value_error(self) -> None:
        bad_pp = ParallelConfig(
            tp_train=2, pp_train=2, fsdp_train=1, tp_rollout=2, pp_rollout=2
        )
        with self.assertRaises(ValueError):
            shard_training_weights(self.full_fp32, self.spec, bad_pp)

        bad_div = ParallelConfig(tp_train=3, pp_train=2, fsdp_train=1, tp_rollout=2)
        with self.assertRaises(ValueError):
            shard_training_weights(self.full_fp32, self.spec, bad_div)

        hs = self.spec.qkv_head_spec
        with self.assertRaises(ValueError):
            uninterleave_megatron_qkv(torch.zeros(10, 64), hs)
        with self.assertRaises(ValueError):
            uninterleave_megatron_qkv(torch.zeros(128, 0), hs)

        # Dtype mismatch and zero hidden_size rejected in interleave_hf_to_megatron_qkv.
        q = torch.zeros((64, 64), dtype=torch.float32)
        k_bf16 = torch.zeros((32, 64), dtype=torch.bfloat16)
        v = torch.zeros((32, 64), dtype=torch.float32)
        with self.assertRaises(ValueError):
            interleave_hf_to_megatron_qkv(q, k_bf16, v, hs)
        with self.assertRaises(ValueError):
            interleave_hf_to_megatron_qkv(
                torch.zeros((64, 0)), torch.zeros((32, 0)), torch.zeros((32, 0)), hs
            )


class TestExercise2BucketedSyncModel(unittest.TestCase):
    """Verify HBM footprint, pipeline math, OOM boundary, and input validation."""

    def test_70b_disk_vs_full_vs_bucketed_regimes(self) -> None:
        profiles = {p.name: p for p in default_70b_profiles()}
        nvlink = profiles["70B_colocated_8xH100_nvlink"]
        rdma = profiles["70B_disaggregated_rdma_multi_sender_R32"]

        disk = model_bucketed_weight_sync(rdma, None, mode="disk_checkpoint")
        full = model_bucketed_weight_sync(rdma, None, mode="unbucketed_full")
        b64 = model_bucketed_weight_sync(rdma, 64, mode="bucketed_pipelined")
        b512 = model_bucketed_weight_sync(rdma, 512, mode="bucketed_pipelined")
        b2048 = model_bucketed_weight_sync(rdma, 2048, mode="bucketed_pipelined")

        self.assertAlmostEqual(disk.total_sync_s, 72.0, places=6)
        self.assertTrue(disk.fits_hbm)

        self.assertAlmostEqual(
            full.peak_transient_hbm_gib, 140_000_000_000 / GIB, places=5
        )
        self.assertFalse(full.fits_hbm)

        self.assertAlmostEqual(
            b64.peak_transient_hbm_gib, (2 * 64 * MIB) / GIB, places=6
        )
        self.assertAlmostEqual(
            b512.peak_transient_hbm_gib, (2 * 512 * MIB) / GIB, places=6
        )
        self.assertAlmostEqual(
            b2048.peak_transient_hbm_gib, (2 * 2048 * MIB) / GIB, places=6
        )
        self.assertTrue(b64.fits_hbm and b512.fits_hbm and b2048.fits_hbm)

        self.assertGreater(b64.fixed_overhead_s, 4.0)
        self.assertLess(b2048.total_sync_s, 2.0)
        self.assertLess(b2048.total_sync_s, b64.total_sync_s)
        self.assertLess(b2048.total_sync_s, full.total_sync_s)

        nv2048 = model_bucketed_weight_sync(nvlink, 2048, mode="bucketed_pipelined")
        self.assertTrue(nv2048.fits_hbm)
        self.assertLess(nv2048.total_sync_s, 1.0)

        # Single-bucket bucketed_pipelined edge case (bucket >= total model bytes).
        single = model_bucketed_weight_sync(rdma, 200_000, mode="bucketed_pipelined")
        self.assertEqual(single.num_buckets, 1)
        self.assertEqual(single.bucket_size_bytes, 140_000_000_000)

        for metric in (disk, full, b64, b512, b2048, nv2048, single):
            self.assertAlmostEqual(
                metric.fixed_overhead_s
                + metric.data_transfer_s
                + metric.pipeline_bubble_s,
                metric.total_sync_s,
                places=9,
            )

    def test_invalid_modes_buckets_and_non_finite_profiles_rejected(self) -> None:
        profile = default_70b_profiles()[0]
        bad_mode = cast(SyncMode, "invalid_mode")

        # Invalid mode must be rejected EVEN when bucket_size_mb is None!
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, None, mode=bad_mode)
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, 512, mode=bad_mode)

        # Non-bucketed modes reject non-None bucket_size_mb; bucketed rejects None/<=0.
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, 512, mode="disk_checkpoint")
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, 512, mode="unbucketed_full")
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, None, mode="bucketed_pipelined")
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, 0, mode="bucketed_pipelined")
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(profile, -64, mode="bucketed_pipelined")

        # Non-finite float fields and invalid num_layers / topology rejected.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            nan_profile = SyncHardwareProfile(
                name="bad_float",
                topology="colocated_nvlink",
                total_params=100,
                dtype_bytes=2,
                num_rollout_ranks=2,
                gather_bw_gb_s=bad_val,
                transfer_bw_gb_s=100.0,
                bucket_ctrl_overhead_ms=1.0,
                tree_hop_latency_ms=0.1,
                available_hbm_gib=10.0,
                disk_write_bw_gb_s=4.0,
                disk_read_bw_gb_s=4.0,
                disk_fsync_overhead_s=1.0,
            )
            with self.assertRaises(ValueError):
                model_bucketed_weight_sync(nan_profile, 64)

        bad_layers = SyncHardwareProfile(
            name="bad_layers",
            topology="colocated_nvlink",
            total_params=100,
            dtype_bytes=2,
            num_rollout_ranks=2,
            gather_bw_gb_s=100.0,
            transfer_bw_gb_s=100.0,
            bucket_ctrl_overhead_ms=1.0,
            tree_hop_latency_ms=0.1,
            available_hbm_gib=10.0,
            disk_write_bw_gb_s=4.0,
            disk_read_bw_gb_s=4.0,
            disk_fsync_overhead_s=1.0,
            num_layers=0,
        )
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(bad_layers, None, mode="disk_checkpoint")

        bad_topo = SyncHardwareProfile(
            name="bad_topo",
            topology=cast(Topology, "invalid_net"),
            total_params=100,
            dtype_bytes=2,
            num_rollout_ranks=2,
            gather_bw_gb_s=100.0,
            transfer_bw_gb_s=100.0,
            bucket_ctrl_overhead_ms=1.0,
            tree_hop_latency_ms=0.1,
            available_hbm_gib=10.0,
            disk_write_bw_gb_s=4.0,
            disk_read_bw_gb_s=4.0,
            disk_fsync_overhead_s=1.0,
        )
        with self.assertRaises(ValueError):
            model_bucketed_weight_sync(bad_topo, 64)


class TestRunAnswersCLI(unittest.TestCase):
    """Verify suite outputs, atomic exclusive publish, and path/symlink guards."""

    def test_suites_return_expected_structure(self) -> None:
        ex1 = run_exercise1_suite()
        self.assertTrue(ex1["megatron_qkv_roundtrip_bit_exact"])
        self.assertTrue(ex1["naive_contiguous_split_corrupts_gqa"])
        for case in ex1["cases"]:
            self.assertTrue(case["all_replicas_bit_exact_bf16"])

        ex2 = run_exercise2_suite()
        self.assertEqual(len(ex2["profiles"]), 3)

    def test_cli_atomic_write_and_path_safety_guards(self) -> None:
        script = CODE_DIR / "run_answers.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            first = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            results_path = out_dir / "results.json"
            self.assertTrue(results_path.is_file())
            # Ensure no stray temporary files remain after atomic publish.
            self.assertEqual(list(out_dir.glob(".results.*.tmp")), [])
            parsed = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertIn("exercise1", parsed)
            self.assertIn("exercise2", parsed)

            # 1. Second run into same dir must fail without overwriting.
            second = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(second.returncode, 0)

            # 2. Pre-existing regular file at --output-dir must be rejected.
            reg_file = tmp_path / "regular_file"
            reg_file.write_text("x", encoding="utf-8")
            reg_run = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(reg_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(reg_run.returncode, 0)

            # 3. Symlinked --output-dir and symlinked parent must be rejected.
            real_dir = tmp_path / "real"
            real_dir.mkdir()
            link_dir = tmp_path / "link"
            link_dir.symlink_to(real_dir)
            for bad_target in (link_dir, link_dir / "nested"):
                sym_run = subprocess.run(
                    [sys.executable, str(script), "--output-dir", str(bad_target)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(sym_run.returncode, 0)

            # 4. Pre-existing symlink at results.json must be rejected.
            sym_out_dir = tmp_path / "sym_file_dir"
            sym_out_dir.mkdir()
            (sym_out_dir / "results.json").symlink_to(reg_file)
            sym_file_run = subprocess.run(
                [sys.executable, str(script), "--output-dir", str(sym_out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(sym_file_run.returncode, 0)

            # 5. Path traversal ('..') must be rejected.
            trav_run = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--output-dir",
                    str(tmp_path / "a" / ".." / "b"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(trav_run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
