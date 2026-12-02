"""Unit tests for Section 09.03 PFC/ECN/DCQCN and load-balancing answers."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import exercises
from answers import (
    _apply_dcqcn_rate_increase,
    analyze_collective_load_balancing,
    compute_pfc_headroom,
    ecmp_collision_probability,
    ecn_marking_probability,
    run_exercise1_suite,
    run_exercise2_suite,
    simulate_dcqcn_pfc,
)
from exercises import (
    DcqcnPfcConfig,
    FabricSpec,
    HeadroomSpec,
    RoutingMode,
    WorkloadPattern,
)


class TestExercise1HeadroomAndDcqcn(unittest.TestCase):
    """Tests for PFC headroom math, ECN curve, and DCQCN/PFC simulator."""

    def test_pfc_headroom_exact_100g_and_400g_values(self) -> None:
        rep_100g = compute_pfc_headroom(
            HeadroomSpec(link_gbps=100.0, cable_length_m=50.0, mtu_bytes=4200)
        )
        self.assertAlmostEqual(rep_100g.link_bytes_per_ns, 12.5, places=9)
        self.assertAlmostEqual(rep_100g.round_trip_prop_ns, 500.0, places=9)
        self.assertAlmostEqual(rep_100g.pfc_serialization_ns, 5.12, places=9)
        self.assertAlmostEqual(rep_100g.pause_quantum_ns, 5.12, places=9)
        self.assertEqual(rep_100g.inflight_bytes, 11_314)
        self.assertEqual(rep_100g.min_headroom_bytes, 15_514)

        rep_400g = compute_pfc_headroom(
            HeadroomSpec(link_gbps=400.0, cable_length_m=100.0, mtu_bytes=4200)
        )
        self.assertAlmostEqual(rep_400g.pause_quantum_ns, 1.28, places=9)
        self.assertEqual(rep_400g.inflight_bytes, 70_064)
        self.assertEqual(rep_400g.min_headroom_bytes, 74_264)
        self.assertGreater(rep_400g.min_headroom_bytes, 4 * rep_100g.min_headroom_bytes)

        # Verify no float division-multiply overshoot on non-power-of-two rates.
        rep_25g = compute_pfc_headroom(
            HeadroomSpec(
                link_gbps=25.0,
                cable_length_m=0.0,
                rx_proc_ns=0.0,
                tx_react_ns=0.0,
                mtu_bytes=4200,
                pfc_frame_bytes=64,
            )
        )
        self.assertEqual(rep_25g.inflight_bytes, 64)
        self.assertEqual(rep_25g.min_headroom_bytes, 4264)

    def test_pfc_headroom_rejects_invalid_inputs(self) -> None:
        invalid_specs = [
            HeadroomSpec(link_gbps=0.0, cable_length_m=50.0),
            HeadroomSpec(link_gbps=math.nan, cable_length_m=50.0),
            HeadroomSpec(link_gbps=100.0, cable_length_m=-1.0),
            HeadroomSpec(link_gbps=100.0, cable_length_m=50.0, mtu_bytes=0),
            HeadroomSpec(link_gbps=100.0, cable_length_m=50.0, pfc_frame_bytes=32),
            HeadroomSpec(link_gbps=100.0, cable_length_m=50.0, safety_factor=0.9),
        ]
        for spec in invalid_specs:
            with self.assertRaises(ValueError):
                compute_pfc_headroom(spec)

    def test_ecn_marking_probability_piecewise_and_bounds(self) -> None:
        self.assertEqual(ecn_marking_probability(0.0, 100.0, 600.0, 0.5), 0.0)
        self.assertEqual(ecn_marking_probability(100.0, 100.0, 600.0, 0.5), 0.0)
        self.assertAlmostEqual(
            ecn_marking_probability(350.0, 100.0, 600.0, 0.5), 0.25, places=9
        )
        self.assertAlmostEqual(
            ecn_marking_probability(600.0, 100.0, 600.0, 0.5), 0.5, places=9
        )
        self.assertEqual(ecn_marking_probability(600.001, 100.0, 600.0, 0.5), 1.0)
        with self.assertRaises(ValueError):
            ecn_marking_probability(-1.0, 100.0, 600.0, 0.5)
        with self.assertRaises(ValueError):
            ecn_marking_probability(200.0, 600.0, 600.0, 0.5)
        with self.assertRaises(ValueError):
            ecn_marking_probability(200.0, 100.0, 600.0, 1.5)

    def test_dcqcn_rate_increase_exact_fr_ai_hi_stages(self) -> None:
        cfg = DcqcnPfcConfig(
            name="stages",
            link_gbps=100.0,
            fast_recovery_steps=5,
            r_ai_gbps=1.0,
            r_hai_gbps=4.0,
        )
        r_c, r_t = 20.0, 60.0
        # Exact F = 5 Fast Recovery iterations: r_t must remain 60.0 throughout.
        for t_cnt in range(1, 6):
            r_c, r_t = _apply_dcqcn_rate_increase(r_c, r_t, t_cnt, 0, cfg)
            self.assertEqual(r_t, 60.0)
        self.assertAlmostEqual(r_c, 60.0 - (40.0 / 32.0), places=9)

        # 6th timer step enters Active Increase: r_t += r_ai (1.0).
        r_c_ai, r_t_ai = _apply_dcqcn_rate_increase(r_c, r_t, 6, 0, cfg)
        self.assertAlmostEqual(r_t_ai, 61.0, places=9)
        self.assertAlmostEqual(r_c_ai, 0.5 * (61.0 + r_c), places=9)

        # Both counters > F enters Hyper Increase: hi_factor = min(t, bc) - F.
        r_c_hi1, r_t_hi1 = _apply_dcqcn_rate_increase(r_c_ai, r_t_ai, 6, 6, cfg)
        self.assertAlmostEqual(r_t_hi1, 61.0 + 1 * 4.0, places=9)
        self.assertAlmostEqual(r_c_hi1, 0.5 * (65.0 + r_c_ai), places=9)

        r_c_hi2, r_t_hi2 = _apply_dcqcn_rate_increase(r_c_hi1, r_t_hi1, 7, 7, cfg)
        self.assertAlmostEqual(r_t_hi2, 65.0 + 2 * 4.0, places=9)
        self.assertAlmostEqual(r_c_hi2, 0.5 * (73.0 + r_c_hi1), places=9)

    def test_pfc_lag_and_rtt_off_by_one_sensitivity(self) -> None:
        # Distinct pfc_lag_us = 0 < 1 < 2 must produce strictly increasing peak queue.
        pfc_peaks = [
            simulate_dcqcn_pfc(
                DcqcnPfcConfig(
                    name=f"lag_{lag}",
                    duration_us=120,
                    ecn_enabled=False,
                    pfc_lag_us=lag,
                    xoff_bytes=1_500_000,
                    xon_bytes=1_000_000,
                    headroom_bytes=300_000,
                )
            ).peak_queue_bytes
            for lag in (0, 1, 2)
        ]
        self.assertLess(pfc_peaks[0], pfc_peaks[1])
        self.assertLess(pfc_peaks[1], pfc_peaks[2])

        # Distinct rtt_us = 0 < 1 < 2 must produce strictly increasing peak queue.
        rtt_peaks = [
            simulate_dcqcn_pfc(
                DcqcnPfcConfig(
                    name=f"rtt_{rtt}",
                    duration_us=200,
                    pfc_enabled=False,
                    rtt_us=rtt,
                    k_min_bytes=100_000,
                    k_max_bytes=600_000,
                    xoff_bytes=1_500_000,
                    headroom_bytes=500_000,
                )
            ).peak_queue_bytes
            for rtt in (0, 1, 2)
        ]
        self.assertLess(rtt_peaks[0], rtt_peaks[1])
        self.assertLess(rtt_peaks[1], rtt_peaks[2])

    def test_dcqcn_pfc_four_regimes_separation(self) -> None:
        suite = run_exercise1_suite()
        by_name = {str(item["name"]): item for item in suite["scenarios"]}

        well_tuned = by_name["well_tuned_ecn_below_xoff"]
        misconfigured = by_name["misconfigured_ecn_above_xoff"]
        undersized = by_name["undersized_headroom_overflow"]
        over_aggressive = by_name["over_aggressive_ecn_low_util"]

        self.assertEqual(well_tuned["pfc_pause_events"], 0)
        self.assertEqual(well_tuned["dropped_bytes"], 0)
        self.assertTrue(well_tuned["lossless_preserved"])
        self.assertEqual(well_tuned["victim_throughput_ratio"], 1.0)
        self.assertGreater(int(well_tuned["cnp_delivered_count"]), 0)
        self.assertGreater(float(well_tuned["steady_state_utilization"]), 0.90)

        self.assertEqual(misconfigured["ecn_marked_packets"], 0)
        self.assertEqual(misconfigured["cnp_delivered_count"], 0)
        self.assertGreater(int(misconfigured["pfc_pause_events"]), 50)
        self.assertGreater(float(misconfigured["pfc_paused_ratio"]), 0.50)
        self.assertLess(float(misconfigured["victim_throughput_ratio"]), 0.50)
        self.assertTrue(misconfigured["lossless_preserved"])
        self.assertGreater(
            float(misconfigured["mean_queue_bytes"]),
            10.0 * float(well_tuned["mean_queue_bytes"]),
        )

        self.assertGreater(int(undersized["dropped_bytes"]), 0)
        self.assertFalse(undersized["lossless_preserved"])

        self.assertEqual(over_aggressive["pfc_pause_events"], 0)
        self.assertEqual(over_aggressive["dropped_bytes"], 0)
        self.assertLess(
            float(over_aggressive["steady_state_utilization"]),
            float(well_tuned["steady_state_utilization"]) - 0.15,
        )

    def test_dcqcn_feature_flags_and_edge_modes(self) -> None:
        no_ecn = simulate_dcqcn_pfc(
            DcqcnPfcConfig(name="no_ecn", duration_us=500, ecn_enabled=False)
        )
        self.assertEqual(no_ecn.ecn_marked_packets, 0)
        self.assertEqual(no_ecn.cnp_delivered_count, 0)
        self.assertGreater(no_ecn.pfc_pause_events, 0)

        no_pfc = simulate_dcqcn_pfc(
            DcqcnPfcConfig(
                name="no_pfc",
                duration_us=500,
                ecn_enabled=False,
                pfc_enabled=False,
                xoff_bytes=100_000,
                xon_bytes=50_000,
                headroom_bytes=20_000,
            )
        )
        self.assertEqual(no_pfc.pfc_pause_events, 0)
        self.assertGreater(no_pfc.dropped_bytes, 0)
        self.assertFalse(no_pfc.lossless_preserved)

        no_victim = simulate_dcqcn_pfc(
            DcqcnPfcConfig(
                name="no_victim",
                duration_us=200,
                victim_demand_gbps=0.0,
                ecn_enabled=False,
            )
        )
        self.assertEqual(no_victim.victim_throughput_ratio, 1.0)

    def test_dcqcn_config_validation_including_oversized_dt(self) -> None:
        invalid_configs = [
            DcqcnPfcConfig(name="bad_k", k_min_bytes=600_000, k_max_bytes=500_000),
            DcqcnPfcConfig(name="bad_xoff", xon_bytes=1_500_000, xoff_bytes=1_500_000),
            DcqcnPfcConfig(name="bad_alpha", alpha_init=0.0),
            DcqcnPfcConfig(name="dt_gt_duration", duration_us=10, dt_us=20.0),
            DcqcnPfcConfig(name="dt_gt_half_duration", duration_us=10, dt_us=6.0),
        ]
        for cfg in invalid_configs:
            with self.assertRaises(ValueError):
                simulate_dcqcn_pfc(cfg)


class TestExercise2EcmpMultiQpSpraying(unittest.TestCase):
    """Tests for birthday-paradox collision math and Clos load-balancing analyzer."""

    def test_ecmp_collision_probability_exact_values(self) -> None:
        self.assertEqual(ecmp_collision_probability(0, 8), 0.0)
        self.assertEqual(ecmp_collision_probability(1, 8), 0.0)
        self.assertAlmostEqual(ecmp_collision_probability(2, 8), 1.0 / 8.0, places=12)
        self.assertAlmostEqual(
            ecmp_collision_probability(8, 8),
            1.0 - math.factorial(8) / (8**8),
            places=12,
        )
        self.assertEqual(ecmp_collision_probability(9, 8), 1.0)
        with self.assertRaises(ValueError):
            ecmp_collision_probability(-1, 8)
        with self.assertRaises(ValueError):
            ecmp_collision_probability(4, 0)

    def test_multi_qp_monotonicity_rail_and_packet_spraying(self) -> None:
        suite = run_exercise2_suite()
        by_label = {str(item["label"]): item for item in suite["comparisons"]}

        q1 = by_label["allreduce_non_rail:ecmp_multi_qp:qps=1"]
        q2 = by_label["allreduce_non_rail:ecmp_multi_qp:qps=2"]
        q4 = by_label["allreduce_non_rail:ecmp_multi_qp:qps=4"]
        q8 = by_label["allreduce_non_rail:ecmp_multi_qp:qps=8"]
        q16 = by_label["allreduce_non_rail:ecmp_multi_qp:qps=16"]
        rail = by_label["allreduce_rail_aligned:ecmp_multi_qp:qps=1"]
        a2a_q1 = by_label["alltoall_cross_rail:ecmp_multi_qp:qps=1"]
        a2a_q8 = by_label["alltoall_cross_rail:ecmp_multi_qp:qps=8"]
        spray = by_label["alltoall_cross_rail:packet_spraying:qps=1"]

        self.assertLess(float(q1["mean_utilization"]), 0.50)
        self.assertGreater(float(q1["mean_idle_spine_ratio"]), 0.25)
        self.assertEqual(q1["expected_ooo_packet_ratio"], 0.0)

        means = [
            float(q1["mean_utilization"]),
            float(q2["mean_utilization"]),
            float(q4["mean_utilization"]),
            float(q8["mean_utilization"]),
            float(q16["mean_utilization"]),
        ]
        for idx in range(len(means) - 1):
            self.assertLess(means[idx], means[idx + 1])

        self.assertEqual(rail["active_spine_flows"], 0)
        self.assertEqual(rail["mean_utilization"], 1.0)

        self.assertEqual(a2a_q1["active_spine_flows"], 7)
        self.assertLess(float(a2a_q1["mean_utilization"]), 0.50)
        self.assertGreater(
            float(a2a_q8["mean_utilization"]),
            float(a2a_q1["mean_utilization"]) + 0.15,
        )

        self.assertEqual(spray["analytic_collision_prob"], 0.0)
        self.assertGreaterEqual(float(spray["mean_utilization"]), 0.99)
        self.assertGreater(float(spray["expected_ooo_packet_ratio"]), 0.20)

    def test_single_rail_alltoall_and_zero_jitter_spraying(self) -> None:
        fabric_1rail = FabricSpec(
            num_spines=8,
            link_gbps=400.0,
            num_flows=8,
            flow_bytes=1024 * 1024,
            num_rails=1,
        )
        rep_1rail = analyze_collective_load_balancing(
            fabric_1rail, "alltoall_cross_rail", "ecmp_multi_qp"
        )
        self.assertEqual(rep_1rail.active_spine_flows, 0)
        self.assertEqual(rep_1rail.mean_utilization, 1.0)

        fabric = FabricSpec(
            num_spines=8, link_gbps=400.0, num_flows=8, flow_bytes=1024 * 1024
        )
        rep = analyze_collective_load_balancing(
            fabric,
            workload="alltoall_cross_rail",
            routing_mode="packet_spraying",
            qps_per_flow=1,
            num_trials=20,
            spine_delay_spread_ns=0.0,
        )
        self.assertEqual(rep.analytic_collision_prob, 0.0)
        self.assertEqual(rep.expected_ooo_packet_ratio, 0.0)
        self.assertEqual(rep.mean_utilization, 1.0)

    def test_invalid_workload_and_routing_mode_rejected_early(self) -> None:
        fabric = FabricSpec(
            num_spines=8, link_gbps=400.0, num_flows=8, flow_bytes=65536
        )
        with self.assertRaises(ValueError):
            analyze_collective_load_balancing(
                fabric,
                cast(WorkloadPattern, "invalid_workload"),
                "ecmp_multi_qp",
            )
        # Must reject invalid routing_mode even when active_spine_flows == 0.
        with self.assertRaises(ValueError):
            analyze_collective_load_balancing(
                fabric,
                "allreduce_rail_aligned",
                cast(RoutingMode, "invalid_routing"),
            )

    def test_cli_export_and_safety_guards(self) -> None:
        script_path = Path(__file__).resolve().parent / "run_answers.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            out_dir = base / "run_out"
            first = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            results_path = out_dir / "results.json"
            self.assertTrue(results_path.is_file())
            payload = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertIn("exercise1", payload)
            self.assertIn("exercise2", payload)

            # Reject overwrite of existing results.json.
            second = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(second.returncode, 0)

            # Reject symlink output directory.
            symlink_dir = base / "sym_out"
            symlink_dir.symlink_to(out_dir)
            third = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(symlink_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(third.returncode, 0)

            # Reject parent traversal '..'.
            traversal_dir = out_dir / ".." / "escape_out"
            fourth = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(traversal_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(fourth.returncode, 0)

            # Reject file path passed as --output-dir.
            not_a_dir = base / "regular_file"
            not_a_dir.write_text("x", encoding="utf-8")
            fifth = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(not_a_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(fifth.returncode, 0)

    def test_starter_stubs_raise_not_implemented_and_fabric_validation(self) -> None:
        spec = HeadroomSpec(link_gbps=100.0, cable_length_m=10.0)
        with self.assertRaises(NotImplementedError):
            exercises.compute_pfc_headroom(spec)
        with self.assertRaises(NotImplementedError):
            exercises.ecn_marking_probability(0.0, 10.0, 20.0, 0.5)
        with self.assertRaises(NotImplementedError):
            exercises.simulate_dcqcn_pfc(DcqcnPfcConfig(name="stub"))
        with self.assertRaises(NotImplementedError):
            exercises.ecmp_collision_probability(2, 8)
        fabric = FabricSpec(
            num_spines=8, link_gbps=400.0, num_flows=8, flow_bytes=65536
        )
        with self.assertRaises(NotImplementedError):
            exercises.analyze_collective_load_balancing(
                fabric, "allreduce_non_rail", "ecmp_multi_qp"
            )
        with self.assertRaises(ValueError):
            analyze_collective_load_balancing(
                FabricSpec(
                    num_spines=0, link_gbps=400.0, num_flows=8, flow_bytes=65536
                ),
                "allreduce_non_rail",
                "ecmp_multi_qp",
            )
        with self.assertRaises(ValueError):
            analyze_collective_load_balancing(
                fabric,
                "allreduce_non_rail",
                "ecmp_multi_qp",
                qps_per_flow=0,
            )


if __name__ == "__main__":
    unittest.main()
