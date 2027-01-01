"""Unit and scenario verification tests for Section 12.07."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    _build_gpu_tick,
    _build_serving_replicas,
    attribute_serving_slo_breach,
    classify_mycroft_chunk_state,
    compute_ring_buffer_drop_bound,
    generate_cluster_scenario,
    simulate_observability_policy,
)
from exercises import (  # noqa: E402
    ChunkProgress,
    ClusterTick,
    FaultInjection,
    InfraTelemetryWindow,
    PolicyName,
    RingBufferConfig,
    ServingTraceSample,
)
from run_answers import _write_json_no_overwrite, run_benchmark  # noqa: E402


class TestRingBufferAndMycroft(unittest.TestCase):
    """Verify Exercise 1a and 1b telemetry sizing and chunk-state invariants."""

    def test_ring_buffer_overflow_under_prom_30s_interval(self) -> None:
        cfg = RingBufferConfig(
            coll_rate_hz=200.0,
            burst_factor=1.5,
            dump_interval_sec=30.0,
            ring_capacity=1024,
            bytes_per_record=192,
        )
        rep = compute_ring_buffer_drop_bound(cfg)
        self.assertTrue(rep.will_overflow)
        self.assertEqual(rep.expected_records_per_window, 6000.0)
        self.assertEqual(rep.peak_records_per_window, 9000.0)
        self.assertEqual(rep.dropped_records, 7976.0)
        self.assertAlmostEqual(rep.drop_fraction, 7976.0 / 9000.0, places=5)
        self.assertEqual(rep.min_safe_ring_size, 9000)
        self.assertEqual(rep.recommended_ring_pow2, 16384)
        self.assertAlmostEqual(rep.max_safe_dump_interval_sec, 1024.0 / 300.0, places=5)

    def test_ring_buffer_safe_when_interval_shortened(self) -> None:
        cfg = RingBufferConfig(
            coll_rate_hz=200.0,
            burst_factor=1.5,
            dump_interval_sec=2.0,
            ring_capacity=1024,
        )
        rep = compute_ring_buffer_drop_bound(cfg)
        self.assertFalse(rep.will_overflow)
        self.assertEqual(rep.dropped_records, 0.0)
        self.assertEqual(rep.recommended_ring_pow2, 1024)

    def test_ring_buffer_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_ring_buffer_drop_bound(
                RingBufferConfig(
                    coll_rate_hz=0.0, burst_factor=1.5, dump_interval_sec=1.0
                )
            )
        with self.assertRaises(ValueError):
            compute_ring_buffer_drop_bound(
                RingBufferConfig(
                    coll_rate_hz=100.0, burst_factor=0.5, dump_interval_sec=1.0
                )
            )
        with self.assertRaises(ValueError):
            compute_ring_buffer_drop_bound(
                RingBufferConfig(
                    coll_rate_hz=float("nan"), burst_factor=1.5, dump_interval_sec=1.0
                )
            )

    def test_mycroft_chunk_classification_table4(self) -> None:
        unstarted = classify_mycroft_chunk_state(ChunkProgress(0, 0, 0, 0))
        self.assertEqual(unstarted.state, "not_started")

        local_pcie = classify_mycroft_chunk_state(
            ChunkProgress(0, 64, 24, 24),
            ChunkProgress(1, 64, 64, 64),
        )
        self.assertEqual(local_pcie.root_cause, "local_pcie_or_rnic_send_stall")
        self.assertEqual(local_pcie.suspect_layer, "node_io")

        remote_unready = classify_mycroft_chunk_state(
            ChunkProgress(0, 64, 24, 24),
            ChunkProgress(1, 0, 0, 0),
        )
        self.assertEqual(remote_unready.root_cause, "remote_receiver_not_ready")

        net_drop = classify_mycroft_chunk_state(
            ChunkProgress(0, 64, 64, 20),
            ChunkProgress(1, 64, 40, 40, stalled=False),
        )
        self.assertEqual(net_drop.root_cause, "network_drop_or_cqe_delay")
        self.assertEqual(net_drop.suspect_layer, "network")

        remote_dead = classify_mycroft_chunk_state(
            ChunkProgress(0, 64, 64, 20),
            ChunkProgress(1, 32, 32, 32, stalled=True),
        )
        self.assertEqual(remote_dead.root_cause, "remote_receiver_failed")

        gpu_slow = classify_mycroft_chunk_state(ChunkProgress(0, 48, 48, 48))
        self.assertEqual(gpu_slow.root_cause, "gpu_compute_or_sm_copy_slow")
        self.assertEqual(gpu_slow.suspect_layer, "gpu")

        skew = classify_mycroft_chunk_state(ChunkProgress(0, 10, 12, 10))
        self.assertEqual(skew.state, "counter_skew")


class TestServingAttribution(unittest.TestCase):
    """Verify Exercise 1c critical-path decomposition and cross-layer attribution."""

    def test_ckpt_contention_vs_tor_congestion_vs_thermal(self) -> None:
        base_req = ServingTraceSample(
            request_id="req-1",
            replica_id="R-2-0",
            node_id="N2",
            tor_id="ToR0",
            router_ms=4.0,
            queue_wait_ms=16.0,
            kv_fetch_ms=310.0,
            prefill_exec_ms=150.0,
            pd_xfer_ms=12.0,
            scheduler_overhead_ms=3.0,
            observed_p99_itl_ms=25.0,
            ttft_slo_ms=400.0,
            itl_slo_ms=40.0,
        )
        ckpt_infra = InfraTelemetryWindow(
            node_gpu_temp_c=68.0,
            node_sm_clock_ratio=1.0,
            node_nic_pfc_rate=12.0,
            tor_pfc_rate=15.0,
            tor_ecn_rate=20.0,
            shared_storage_write_mbps=4200.0,
            colocated_ckpt_active=True,
        )
        res_ckpt = attribute_serving_slo_breach(base_req, ckpt_infra, 150.0, 24.0)
        self.assertTrue(res_ckpt.ttft_breached)
        self.assertFalse(res_ckpt.itl_breached)
        self.assertEqual(res_ckpt.dominant_segment, "kv_fetch_ms")
        self.assertEqual(res_ckpt.root_cause, "colocated_ckpt_or_host_nic_contention")
        self.assertEqual(res_ckpt.scope, "shared_storage")
        self.assertAlmostEqual(sum(res_ckpt.segment_shares.values()), 1.0, places=4)

        tor_infra = InfraTelemetryWindow(
            node_gpu_temp_c=68.0,
            node_sm_clock_ratio=1.0,
            node_nic_pfc_rate=280.0,
            tor_pfc_rate=420.0,
            tor_ecn_rate=600.0,
            shared_storage_write_mbps=400.0,
            colocated_ckpt_active=False,
        )
        res_tor = attribute_serving_slo_breach(base_req, tor_infra, 150.0, 24.0)
        self.assertEqual(res_tor.root_cause, "tor_fabric_congestion")
        self.assertEqual(res_tor.scope, "tor")

        thermal_req = ServingTraceSample(
            request_id="req-2",
            replica_id="R-2-0",
            node_id="N2",
            tor_id="ToR0",
            router_ms=4.0,
            queue_wait_ms=16.0,
            kv_fetch_ms=12.0,
            prefill_exec_ms=290.0,
            pd_xfer_ms=10.0,
            scheduler_overhead_ms=3.0,
            observed_p99_itl_ms=48.0,
            ttft_slo_ms=400.0,
            itl_slo_ms=40.0,
        )
        thermal_infra = InfraTelemetryWindow(
            node_gpu_temp_c=89.0,
            node_sm_clock_ratio=0.68,
            node_nic_pfc_rate=5.0,
            tor_pfc_rate=8.0,
            tor_ecn_rate=10.0,
            shared_storage_write_mbps=200.0,
            colocated_ckpt_active=False,
        )
        res_therm = attribute_serving_slo_breach(
            thermal_req, thermal_infra, 150.0, 24.0
        )
        self.assertTrue(res_therm.itl_breached)
        self.assertEqual(res_therm.root_cause, "gpu_thermal_or_clock_throttling")
        self.assertEqual(res_therm.scope, "gpu")

        xid_infra = InfraTelemetryWindow(
            node_gpu_temp_c=72.0,
            node_sm_clock_ratio=1.0,
            node_nic_pfc_rate=0.0,
            tor_pfc_rate=0.0,
            tor_ecn_rate=0.0,
            shared_storage_write_mbps=0.0,
            colocated_ckpt_active=False,
            node_xid_codes=(79,),
        )
        res_xid = attribute_serving_slo_breach(thermal_req, xid_infra, 150.0, 24.0)
        self.assertEqual(res_xid.root_cause, "hardware_xid_fault")


class TestClusterSimulationAndExport(unittest.TestCase):
    """Verify Exercise 2 four-policy attribution simulation and atomic export."""

    def test_guarded_unified_outperforms_baselines(self) -> None:
        topo, injections, ticks = generate_cluster_scenario(seed=42, num_ticks=120)
        self.assertEqual(len(ticks), 120)
        self.assertEqual(len(ticks[0].gpu_metrics), 64)
        self.assertEqual(len(ticks[0].serving_replicas), 8)
        self.assertEqual(len(injections), 6)

        policies: tuple[PolicyName, ...] = (
            "naive_first_reporter",
            "single_layer_zscore",
            "cross_layer_no_guard",
            "unified_cog_map_guarded",
        )
        results = {
            p: simulate_observability_policy(p, topo, injections, ticks, seed=42)
            for p in policies
        }

        naive = results["naive_first_reporter"]
        single = results["single_layer_zscore"]
        un_guarded = results["cross_layer_no_guard"]
        guarded = results["unified_cog_map_guarded"]

        self.assertEqual(guarded.root_cause_precision, 1.0)
        self.assertEqual(guarded.root_cause_recall, 1.0)
        self.assertEqual(guarded.false_evictions, 0)
        self.assertEqual(guarded.noise_false_alarms, 0)

        self.assertGreater(un_guarded.false_evictions, 20)
        self.assertGreater(un_guarded.noise_false_alarms, 0)
        self.assertLess(naive.root_cause_recall, 0.5)
        self.assertLess(single.root_cause_recall, 0.5)
        self.assertGreater(
            guarded.effective_cluster_availability,
            un_guarded.effective_cluster_availability,
        )
        self.assertGreater(
            guarded.effective_cluster_availability,
            naive.effective_cluster_availability,
        )
        self.assertGreater(
            guarded.serving_slo_attainment,
            naive.serving_slo_attainment,
        )

    def test_atomic_export_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cpu"
            payload = run_benchmark(seeds=(42, 101))
            out_file = _write_json_no_overwrite(out_dir, "results.json", payload)
            self.assertTrue(out_file.exists())
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("summary_by_policy", parsed["exercise_2"])
            with self.assertRaises(FileExistsError):
                _write_json_no_overwrite(out_dir, "results.json", payload)

    def test_gpu0_watchdog_and_separated_jitters(self) -> None:
        topo_gpu0, inj_gpu0, ticks_gpu0 = generate_cluster_scenario(
            seed=9, num_ticks=120
        )
        self.assertTrue(any(t.first_watchdog_gpu == 0 for t in ticks_gpu0))
        guarded_9 = simulate_observability_policy(
            "unified_cog_map_guarded", topo_gpu0, inj_gpu0, ticks_gpu0, seed=9
        )
        self.assertEqual(guarded_9.false_evictions, 0)
        self.assertEqual(guarded_9.noise_false_alarms, 0)

        base_topo, _, _ = generate_cluster_scenario(seed=42, num_ticks=12)
        jitter_only = (
            FaultInjection(
                event_id="j-a",
                fault_type="transient_jitter",
                scope="healthy",
                target_id="G0",
                start_tick=2,
                duration_ticks=1,
                affected_gpus=(0,),
            ),
            FaultInjection(
                event_id="j-b",
                fault_type="transient_jitter",
                scope="healthy",
                target_id="G0",
                start_tick=5,
                duration_ticks=1,
                affected_gpus=(0,),
            ),
        )
        rng = random.Random(123)  # noqa: S311
        sep_ticks = []
        for idx in range(8):
            act = [j for j in jitter_only if j.start_tick == idx]
            g_rows = tuple(
                _build_gpu_tick(gid, base_topo, act, rng) for gid in range(64)
            )
            s_rows = _build_serving_replicas(base_topo, act, rng)
            sep_ticks.append(
                ClusterTick(tick=idx, gpu_metrics=g_rows, serving_replicas=s_rows)
            )
        sep_res = simulate_observability_policy(
            "unified_cog_map_guarded",
            base_topo,
            jitter_only,
            tuple(sep_ticks),
            seed=123,
        )
        self.assertEqual(sep_res.noise_false_alarms, 0)
        self.assertEqual(sep_res.false_evictions, 0)


if __name__ == "__main__":
    unittest.main()
