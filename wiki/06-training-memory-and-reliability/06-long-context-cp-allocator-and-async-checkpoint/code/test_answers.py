"""Comprehensive unit tests for Section 06.06 exercises and runner."""

from __future__ import annotations

import json
import sys
import tempfile
import typing
import unittest
from pathlib import Path
from unittest import mock

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import answers  # noqa: E402
import exercises  # noqa: E402
import run_answers  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


class TestSection0606(unittest.TestCase):
    """Tests covering Exercise 1, Exercise 2, CPU probes, and error guards."""

    def test_usp_parallelism_and_kv_replication(self) -> None:
        cfg_hybrid = answers.UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=4,
            cp_ring=2,
        )
        res_hybrid = answers.plan_usp_parallelism(cfg_hybrid)
        self.assertEqual(res_hybrid.cp_degree, 8)
        self.assertEqual(res_hybrid.local_seq_len, 16384)
        self.assertEqual(res_hybrid.head_dim, 128)
        self.assertEqual(res_hybrid.kv_repeat_factor, 1)
        self.assertEqual(res_hybrid.headtail_causal_imbalance, 1.0)
        self.assertGreater(res_hybrid.contiguous_causal_imbalance, 1.5)
        self.assertEqual(
            res_hybrid.allgather_kv_buffer_bytes,
            res_hybrid.ring_double_buffer_bytes,  # 2 * 2 = 4 * kv_bytes_eff for cp_ring=2
        )

        # Multi-layer test: _per_layer_fwd stays single-layer while _total_fwd scales by num_layers.
        cfg_multi = answers.UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=4,
            cp_ring=2,
            num_layers=32,
        )
        res_multi = answers.plan_usp_parallelism(cfg_multi)
        self.assertEqual(
            res_multi.ulysses_alltoall_bytes_per_layer_fwd,
            res_hybrid.ulysses_alltoall_bytes_per_layer_fwd,
        )
        self.assertEqual(
            res_multi.ulysses_alltoall_bytes_total_fwd,
            res_hybrid.ulysses_alltoall_bytes_per_layer_fwd * 32,
        )
        self.assertEqual(
            res_multi.ring_p2p_bytes_per_layer_fwd,
            res_hybrid.ring_p2p_bytes_per_layer_fwd,
        )
        self.assertEqual(
            res_multi.ring_p2p_bytes_total_fwd,
            res_hybrid.ring_p2p_bytes_per_layer_fwd * 32,
        )

        # GQA replication when tp * cp_ulysses = 16 > num_kv_heads = 8 -> repeat 2x.
        cfg_rep = answers.UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=8,
            cp_ring=1,
        )
        res_rep = answers.plan_usp_parallelism(cfg_rep)
        self.assertEqual(res_rep.kv_repeat_factor, 2)
        self.assertEqual(res_rep.ring_double_buffer_bytes, 0)

        # Invalid head divisibility must fail.
        with self.assertRaises(ValueError):
            answers.plan_usp_parallelism(
                answers.UspModelConfig(
                    seq_len=1024,
                    batch_size=1,
                    hidden_dim=4096,
                    num_q_heads=32,
                    num_kv_heads=6,
                    tp_degree=2,
                    cp_ulysses=4,
                    cp_ring=1,
                )
            )

    def test_expandable_pool_sliver_pinning_and_va_limits(self) -> None:
        # 38 MiB uses pages 0, 1 ([0,40) MiB); 1 MiB lands at [38,39) inside page 1.
        # Freeing 38 MiB frees page 0 (unmappable -> 20 MiB), but page 1 stays pinned by 1 MiB!
        snap = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "tmp", 38 * MIB, stream_id=0),
                answers.AllocatorEvent("alloc", "sliver", 1 * MIB, stream_id=0),
                answers.AllocatorEvent("free", "tmp", stream_id=0),
                answers.AllocatorEvent("unmap", "gc"),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=256 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertIsNone(snap.oom_reason)
        self.assertEqual(snap.allocated_bytes, 1 * MIB)
        self.assertEqual(snap.mapped_bytes, 20 * MIB)
        self.assertEqual(snap.pinned_by_sliver_bytes, 19 * MIB)
        self.assertEqual(snap.unmappable_bytes, 0)

        # Multi-stream VA exhaustion: 2 streams * 80 MiB = 160 MiB <= 180 MiB, 3rd stream -> 240 > 180.
        snap_va = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "s0", 10 * MIB, stream_id=0),
                answers.AllocatorEvent("alloc", "s1", 10 * MIB, stream_id=1),
                answers.AllocatorEvent("alloc", "s2", 10 * MIB, stream_id=2),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=180 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertEqual(snap_va.oom_reason, "va_exhausted")
        self.assertEqual(snap_va.va_reserved_bytes, 160 * MIB)

        # Deferred free pins page until non-deferred free completes, after which unmap reclaims it.
        snap_def = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "comm", 10 * MIB, stream_id=0),
                answers.AllocatorEvent("free", "comm", stream_id=0, deferred=True),
                answers.AllocatorEvent("unmap", "gc"),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=160 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertEqual(snap_def.allocated_bytes, 0)
        self.assertEqual(snap_def.active_bytes, 10 * MIB)
        self.assertEqual(snap_def.mapped_bytes, 20 * MIB)
        self.assertEqual(snap_def.pinned_by_sliver_bytes, 10 * MIB)

        snap_def_done = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "comm", 10 * MIB, stream_id=0),
                answers.AllocatorEvent("free", "comm", stream_id=0, deferred=True),
                answers.AllocatorEvent("free", "comm", stream_id=0, deferred=False),
                answers.AllocatorEvent("unmap", "gc"),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=160 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertEqual(snap_def_done.active_bytes, 0)
        self.assertEqual(snap_def_done.mapped_bytes, 0)

        # Single allocation exceeding stream_reserve_bytes must fail before reserving VA.
        snap_big = answers.simulate_expandable_pool(
            (answers.AllocatorEvent("alloc", "huge", 100 * MIB, stream_id=0),),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=256 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertEqual(snap_big.oom_reason, "exceeds_stream_reserve")
        self.assertEqual(snap_big.va_reserved_bytes, 0)

        # OOM retry path auto-unmaps free pages from stream 0 to satisfy stream 1,
        # and discards empty new segment if still physical_hbm_oom.
        snap_retry = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "a0", 40 * MIB, stream_id=0),
                answers.AllocatorEvent("free", "a0", stream_id=0),
                answers.AllocatorEvent("alloc", "a1", 40 * MIB, stream_id=1),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=256 * MIB,
            physical_hbm_budget_bytes=40 * MIB,
        )
        self.assertIsNone(snap_retry.oom_reason)
        self.assertEqual(snap_retry.mapped_bytes, 40 * MIB)

        snap_phys_oom = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "a0", 40 * MIB, stream_id=0),
                answers.AllocatorEvent("alloc", "a1", 20 * MIB, stream_id=1),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=256 * MIB,
            physical_hbm_budget_bytes=40 * MIB,
        )
        self.assertEqual(snap_phys_oom.oom_reason, "physical_hbm_oom")
        self.assertEqual(snap_phys_oom.va_reserved_bytes, 80 * MIB)

        # Stream VA full/fragmented when contiguous space is exhausted.
        snap_frag = answers.simulate_expandable_pool(
            (
                answers.AllocatorEvent("alloc", "a0", 50 * MIB, stream_id=0),
                answers.AllocatorEvent("alloc", "a1", 40 * MIB, stream_id=0),
            ),
            page_size_bytes=20 * MIB,
            stream_reserve_bytes=80 * MIB,
            total_va_budget_bytes=256 * MIB,
            physical_hbm_budget_bytes=120 * MIB,
        )
        self.assertEqual(snap_frag.oom_reason, "stream_va_fragmented_or_full")

    def test_host_pinned_rounding_and_joint_schedule(self) -> None:
        shards = (260 * MIB, 12 * MIB, 4)  # 4 B is below pin_memory_min_bytes=5
        audit_default = answers.analyze_host_pinned_memory(
            answers.HostPinnedConfig(
                shard_sizes_bytes=shards,
                pinned_max_round_threshold_mb=None,
                share_memory=True,
                cpu_offloaded_moments_bytes=512 * MIB,
                concurrent_inflight_saves=1,
                host_ram_budget_bytes=2 * GIB,
                shm_budget_bytes=1 * GIB,
            )
        )
        # 260 MiB -> 512 MiB, 12 MiB -> 16 MiB => 528 MiB pinned.
        self.assertEqual(audit_default.pinned_ckpt_bytes, (512 + 16) * MIB)
        self.assertEqual(audit_default.rounding_waste_bytes, (252 + 4) * MIB)
        self.assertEqual(audit_default.logical_ckpt_bytes, 272 * MIB + 4)

        audit_tuned = answers.analyze_host_pinned_memory(
            answers.HostPinnedConfig(
                shard_sizes_bytes=shards,
                pinned_max_round_threshold_mb=1,
                share_memory=True,
                cpu_offloaded_moments_bytes=512 * MIB,
                concurrent_inflight_saves=1,
                host_ram_budget_bytes=2 * GIB,
                shm_budget_bytes=1 * GIB,
            )
        )
        # Both 260 MiB and 12 MiB exceed 1 MiB threshold -> exact byte sizes, 0 waste!
        self.assertEqual(audit_tuned.pinned_ckpt_bytes, 272 * MIB)
        self.assertEqual(audit_tuned.rounding_waste_bytes, 0)

        # 0-byte shard with pin_memory_min_bytes=0 must not round up to 1 byte.
        audit_zero = answers.analyze_host_pinned_memory(
            answers.HostPinnedConfig(
                shard_sizes_bytes=(0, 8),
                pin_memory_min_bytes=0,
                pinned_max_round_threshold_mb=None,
            )
        )
        self.assertEqual(audit_zero.pinned_ckpt_bytes, 8)
        self.assertEqual(audit_zero.rounding_waste_bytes, 0)

        # Joint schedule: GC=50 leaks 400 MiB/step -> exceeds 80 GiB before step 20;
        # GC=5 + async_with_pinned_mem stays below 80 GiB and reduces wall time.
        bad = answers.simulate_joint_cp_ckpt_schedule(
            answers.JointScheduleConfig(
                total_steps=20,
                save_interval=10,
                step_compute_s=2.0,
                staging_s=1.0,
                persist_s=5.0,
                async_mode="disabled",
                gc_freq=50,
                base_device_bytes=60 * GIB,
                cp_peak_transient_bytes=16 * GIB,
                leaked_cycle_bytes_per_step=512 * MIB,
                page_size_bytes=20 * MIB,
                device_hbm_budget_bytes=80 * GIB,
                ckpt_host_footprint_bytes=10 * GIB,
                host_ram_budget_bytes=16 * GIB,
            )
        )
        good = answers.simulate_joint_cp_ckpt_schedule(
            answers.JointScheduleConfig(
                total_steps=20,
                save_interval=10,
                step_compute_s=2.0,
                staging_s=1.0,
                persist_s=5.0,
                async_mode="async_with_pinned_mem",
                gc_freq=5,
                base_device_bytes=60 * GIB,
                cp_peak_transient_bytes=16 * GIB,
                leaked_cycle_bytes_per_step=512 * MIB,
                page_size_bytes=20 * MIB,
                device_hbm_budget_bytes=80 * GIB,
                ckpt_host_footprint_bytes=10 * GIB,
                host_ram_budget_bytes=16 * GIB,
            )
        )
        self.assertTrue(bad.device_oom)
        self.assertFalse(good.device_oom)
        self.assertLess(good.total_wall_s, bad.total_wall_s)
        self.assertGreater(good.overlap_ratio, 0.4)

    def test_validation_guards_and_py39_type_hints(self) -> None:
        for mod in (answers, exercises, run_answers):
            for name in dir(mod):
                obj = getattr(mod, name)
                if callable(obj) and getattr(obj, "__module__", "") == mod.__name__:
                    typing.get_type_hints(obj)

        with self.assertRaises(ValueError):
            answers.simulate_joint_cp_ckpt_schedule(
                answers.JointScheduleConfig(
                    total_steps=10,
                    save_interval=5,
                    step_compute_s=float("nan"),
                    staging_s=1.0,
                    persist_s=2.0,
                    async_mode="async",
                    gc_freq=5,
                    base_device_bytes=100,
                    cp_peak_transient_bytes=10,
                    leaked_cycle_bytes_per_step=0,
                    page_size_bytes=20,
                    device_hbm_budget_bytes=1000,
                    ckpt_host_footprint_bytes=100,
                    host_ram_budget_bytes=1000,
                )
            )
        with self.assertRaises(NotImplementedError):
            exercises.plan_usp_parallelism(exercises.UspModelConfig(16, 1, 16, 4, 2, 1, 2, 1))

    def test_cli_probe_fallback_and_symlink_safety(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            res = run_answers.run_cpu_probes()
            self.assertFalse(res["available"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            real_dir = tmp_path / "real"
            real_dir.mkdir()
            link_dir = tmp_path / "sym"
            link_dir.symlink_to(real_dir)
            with self.assertRaises(ValueError):
                run_answers.main(["--output-dir", str(link_dir)])
            with self.assertRaises(ValueError):
                run_answers._atomic_write_json(real_dir, "../escape.json", {"a": 1})

            safe_out = tmp_path / "nested" / "out"
            rc = run_answers.main(["--output-dir", str(safe_out)])
            self.assertEqual(rc, 0)
            data = json.loads((safe_out / "results.json").read_text(encoding="utf-8"))
            self.assertIn("usp_comparison", data)
            self.assertIn("cpu_probes", data)


if __name__ == "__main__":
    unittest.main()
