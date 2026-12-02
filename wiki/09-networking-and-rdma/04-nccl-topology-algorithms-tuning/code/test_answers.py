"""Unit tests for Section 09.04 NCCL Topology, Algorithms & Tuning exercises."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import exercises as stubs
from answers import (
    ALL_COLLECTIVES,
    BASE_LATENCIES_US,
    HW_NET_LATENCIES_US,
    PROTOCOL_PAYLOAD_EFFICIENCY,
    busbw_correction_factor,
    classify_nccl_bottleneck,
    compute_nccl_bandwidth_metrics,
    estimate_candidate_cost,
    find_allreduce_crossovers,
    parse_nccl_debug_log,
    run_exercise1_suite,
    run_exercise2_suite,
    select_best_algo_proto,
)
from exercises import ClusterCostSpec, HardwareCeilingSpec

CODE_DIR = Path(__file__).resolve().parent


class TestExercise1BandwidthAndCostModel(unittest.TestCase):
    """Verify nccl-tests algbw/busbw formulas and NCCL (algo, proto) cost model."""

    def test_correction_factors_match_nccl_tests_spec(self) -> None:
        self.assertAlmostEqual(busbw_correction_factor("AllReduce", 8), 14.0 / 8.0)
        self.assertAlmostEqual(busbw_correction_factor("AllReduce", 64), 126.0 / 64.0)
        self.assertAlmostEqual(busbw_correction_factor("AllGather", 8), 7.0 / 8.0)
        self.assertAlmostEqual(busbw_correction_factor("ReduceScatter", 8), 7.0 / 8.0)
        self.assertAlmostEqual(busbw_correction_factor("AllToAll", 8), 7.0 / 8.0)
        self.assertAlmostEqual(busbw_correction_factor("Broadcast", 8), 1.0)
        self.assertAlmostEqual(busbw_correction_factor("Broadcast", 512), 1.0)

    def test_algbw_busbw_dimensional_accuracy(self) -> None:
        size = 512 * 1024 * 1024
        metrics = compute_nccl_bandwidth_metrics("AllReduce", size, 2900.0, 64)
        expected_algbw = size / (1000.0 * 2900.0)
        self.assertAlmostEqual(metrics.algbw_gbps, expected_algbw, places=9)
        self.assertAlmostEqual(
            metrics.busbw_gbps, expected_algbw * (126.0 / 64.0), places=9
        )
        ag = compute_nccl_bandwidth_metrics("AllGather", size, 2900.0, 64)
        rs = compute_nccl_bandwidth_metrics("ReduceScatter", size, 2900.0, 64)
        a2a = compute_nccl_bandwidth_metrics("AllToAll", size, 2900.0, 64)
        bcast = compute_nccl_bandwidth_metrics("Broadcast", size, 2900.0, 64)
        self.assertAlmostEqual(ag.busbw_gbps, metrics.busbw_gbps / 2.0, places=9)
        self.assertAlmostEqual(rs.busbw_gbps, ag.busbw_gbps, places=9)
        self.assertAlmostEqual(a2a.busbw_gbps, ag.busbw_gbps, places=9)
        self.assertAlmostEqual(bcast.busbw_gbps, expected_algbw, places=9)

    def test_runtime_validation_rejects_invalid_enums_and_ranges(self) -> None:
        spec = ClusterCostSpec(n_ranks=8)
        with self.assertRaises(ValueError):
            busbw_correction_factor("AllReduce", 0)
        with self.assertRaises(ValueError):
            busbw_correction_factor(cast(Any, "BadColl"), 8)
        with self.assertRaises(ValueError):
            compute_nccl_bandwidth_metrics("AllReduce", 0, 100.0, 8)
        with self.assertRaises(ValueError):
            compute_nccl_bandwidth_metrics("AllReduce", 1024, -1.0, 8)
        with self.assertRaises(ValueError):
            compute_nccl_bandwidth_metrics("AllReduce", 1024, math.nan, 8)
        with self.assertRaises(ValueError):
            compute_nccl_bandwidth_metrics("AllReduce", 1024, 10.0, 1)
        with self.assertRaises(ValueError):
            estimate_candidate_cost("AllReduce", cast(Any, "PAT"), "Simple", 1024, spec)
        with self.assertRaises(ValueError):
            estimate_candidate_cost(
                "AllReduce", "Ring", cast(Any, "BadProto"), 1024, spec
            )
        with self.assertRaises(ValueError):
            estimate_candidate_cost(cast(Any, "Reduce"), "Ring", "Simple", 1024, spec)
        with self.assertRaises(ValueError):
            estimate_candidate_cost(
                "AllReduce",
                "Ring",
                "Simple",
                1024,
                ClusterCostSpec(n_ranks=10, gpus_per_node=8),
            )
        for bad_spec in (
            ClusterCostSpec(n_ranks=1, gpus_per_node=1),
            ClusterCostSpec(n_ranks=8, gpus_per_node=0),
            ClusterCostSpec(n_ranks=8, net_overhead_us=-0.5),
            ClusterCostSpec(n_ranks=8, tree_bw_efficiency=1.5),
            ClusterCostSpec(n_ranks=8, nvls_efficiency=0.0),
            ClusterCostSpec(n_ranks=8, ring_simple_plateau_factor=0.9),
            ClusterCostSpec(n_ranks=8, intra_nvlink_busbw_gbps=math.inf),
        ):
            with self.assertRaises(ValueError):
                estimate_candidate_cost("AllReduce", "Ring", "Simple", 1024, bad_spec)

    def test_protocol_payload_efficiency_and_legality_guards(self) -> None:
        self.assertAlmostEqual(PROTOCOL_PAYLOAD_EFFICIENCY["LL"], 0.5)
        self.assertAlmostEqual(PROTOCOL_PAYLOAD_EFFICIENCY["LL128"], 120.0 / 128.0)
        self.assertAlmostEqual(PROTOCOL_PAYLOAD_EFFICIENCY["Simple"], 1.0)

        spec_1node = ClusterCostSpec(n_ranks=8, gpus_per_node=8, nvls_supported=True)
        self.assertIsNone(
            estimate_candidate_cost(
                "AllReduce", "NVLS_Tree", "Simple", 4096, spec_1node
            )
        )
        spec_8node = ClusterCostSpec(n_ranks=64, gpus_per_node=8, nvls_supported=True)
        for coll in ALL_COLLECTIVES:
            if coll == "AllReduce":
                continue
            self.assertIsNone(
                estimate_candidate_cost(coll, "Tree", "Simple", 65536, spec_8node)
            )
            self.assertIsNone(
                estimate_candidate_cost(coll, "NVLS_Tree", "Simple", 65536, spec_8node)
            )
            winner, _ = select_best_algo_proto(coll, 64 * 1024 * 1024, spec_8node)
            self.assertEqual(winner.algorithm, "Ring")

        ar_simple = estimate_candidate_cost(
            "AllReduce", "Ring", "Simple", 256 * 1024 * 1024, spec_8node
        )
        a2a_simple = estimate_candidate_cost(
            "AllToAll", "Ring", "Simple", 256 * 1024 * 1024, spec_8node
        )
        if ar_simple is None or a2a_simple is None:
            self.fail("Ring/Simple must be legal for AllReduce and AllToAll")
        self.assertAlmostEqual(ar_simple.effective_busbw_gbps, 400.0)
        self.assertAlmostEqual(a2a_simple.effective_busbw_gbps, 50.0)

        self.assertIsNone(
            estimate_candidate_cost("AllReduce", "NVLS_Tree", "LL", 65536, spec_8node)
        )
        self.assertIsNone(
            estimate_candidate_cost(
                "AllReduce", "NVLS_Tree", "LL128", 65536, spec_8node
            )
        )
        spec_no_ll128 = ClusterCostSpec(n_ranks=64, ll128_supported=False)
        self.assertIsNone(
            estimate_candidate_cost("AllReduce", "Tree", "LL128", 65536, spec_no_ll128)
        )

    def test_broadcast_ring_has_no_phantom_intra_hop_when_one_gpu_per_node(
        self,
    ) -> None:
        spec = ClusterCostSpec(n_ranks=4, gpus_per_node=1, nvls_supported=False)
        est = estimate_candidate_cost("Broadcast", "Ring", "Simple", 1024, spec)
        if est is None:
            self.fail("Broadcast Ring/Simple must be legal")
        expected_lat = (
            BASE_LATENCIES_US["Ring"]["Simple"]
            + 3 * HW_NET_LATENCIES_US["Ring"]["Simple"]
        )
        self.assertAlmostEqual(est.latency_us, expected_lat, places=9)
        self.assertAlmostEqual(est.effective_algbw_gbps, est.effective_busbw_gbps)

    def test_ring_vs_tree_hop_latency_scaling_across_8_64_512(self) -> None:
        lats_ring: list[float] = []
        lats_tree: list[float] = []
        for n_ranks in (8, 64, 512):
            spec = ClusterCostSpec(n_ranks=n_ranks, gpus_per_node=8)
            r_ll = estimate_candidate_cost("AllReduce", "Ring", "LL", 1024, spec)
            t_ll = estimate_candidate_cost("AllReduce", "Tree", "LL", 1024, spec)
            if r_ll is None or t_ll is None:
                self.fail("Ring/LL and Tree/LL must be legal for AllReduce")
            lats_ring.append(r_ll.latency_us)
            lats_tree.append(t_ll.latency_us)

        self.assertGreater(lats_ring[2] / lats_ring[1], 7.0)
        self.assertLess(lats_tree[2] / lats_tree[1], 2.0)
        self.assertGreater(lats_ring[2] / lats_tree[2], 15.0)

    def test_near_equal_slope_dedup_keeps_strictly_dominating_candidate(self) -> None:
        # NVLS_Tree has bw = 400*(1 - 1e-13) (sorts before Tree with bw = 400.0),
        # while Tree/Simple has lower latency (148.4 vs 150.4 us) AND higher BW.
        spec = ClusterCostSpec(
            n_ranks=64,
            gpus_per_node=8,
            intra_nvlink_busbw_gbps=450.0,
            inter_node_agg_nic_busbw_gbps=400.0,
            nvls_supported=True,
            tree_bw_efficiency=1.0,
            nvls_efficiency=(400.0 / 900.0) * (1.0 - 1e-13),
        )
        regimes = find_allreduce_crossovers(spec)
        self.assertEqual(
            (regimes[-1].algorithm, regimes[-1].protocol), ("Tree", "Simple")
        )
        winner, _ = select_best_algo_proto("AllReduce", 1024 * 1024 * 1024, spec)
        self.assertEqual((winner.algorithm, winner.protocol), ("Tree", "Simple"))

    def test_exact_crossovers_verify_against_pointwise_selection(self) -> None:
        for n_ranks in (8, 64, 512):
            for nvls_on in (True, False):
                spec = ClusterCostSpec(n_ranks=n_ranks, nvls_supported=nvls_on)
                regimes = find_allreduce_crossovers(spec)
                self.assertGreaterEqual(len(regimes), 3)
                self.assertEqual(regimes[0].start_bytes, 0.0)
                self.assertIsNone(regimes[-1].end_bytes)
                self.assertEqual(regimes[0].protocol, "LL")
                self.assertEqual(regimes[-1].protocol, "Simple")

                for regime in regimes:
                    if regime.end_bytes is None:
                        probe = max(1, int(regime.start_bytes * 2.0) + 1024)
                    else:
                        probe = max(
                            1, int(0.5 * (regime.start_bytes + regime.end_bytes))
                        )
                    winner, _ = select_best_algo_proto("AllReduce", probe, spec)
                    self.assertEqual(
                        (winner.algorithm, winner.protocol),
                        (regime.algorithm, regime.protocol),
                    )

        reg_64_nonvls = find_allreduce_crossovers(
            ClusterCostSpec(n_ranks=64, nvls_supported=False)
        )
        reg_512_nonvls = find_allreduce_crossovers(
            ClusterCostSpec(n_ranks=512, nvls_supported=False)
        )
        self.assertEqual(
            (reg_64_nonvls[-1].algorithm, reg_64_nonvls[-1].protocol),
            ("Ring", "Simple"),
        )
        self.assertEqual(
            (reg_512_nonvls[-1].algorithm, reg_512_nonvls[-1].protocol),
            ("Ring", "Simple"),
        )
        self.assertGreater(
            reg_512_nonvls[-1].start_bytes, reg_64_nonvls[-1].start_bytes * 8.0
        )

        reg_512_nvls = find_allreduce_crossovers(
            ClusterCostSpec(n_ranks=512, nvls_supported=True)
        )
        self.assertEqual(
            (reg_512_nvls[-1].algorithm, reg_512_nvls[-1].protocol),
            ("NVLS_Tree", "Simple"),
        )


class TestExercise2LogTriageClassifier(unittest.TestCase):
    """Verify deterministic NCCL_DEBUG=INFO parser and bottleneck classifier."""

    def setUp(self) -> None:
        self.hw_multi = HardwareCeilingSpec(
            n_nodes=8,
            gpus_per_node=8,
            intra_nvlink_busbw_gbps=450.0,
            node_aggregate_nic_busbw_gbps=400.0,
            per_gpu_nic_busbw_gbps=50.0,
            expected_min_channels=8,
            expected_inter_path="PIX",
            healthy_utilization_threshold=0.80,
        )
        self.msg_512m = 512 * 1024 * 1024

    def test_parse_pxn_pci_spaces_and_trailing_period(self) -> None:
        log = "\n".join(
            [
                "node0:10 [0] NCCL INFO Using network AWS Libfabric",
                "node0:10 [0] NCCL INFO NCCL_MAX_NCHANNELS set by environment to 16.",
                "node0:10 [0] NCCL INFO Pattern 4, crossNic 1, nChannels 16, "
                "bw 40.000000/25.000000, type NVL/PIX, sameChannels 1",
                "node0:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 8[0] [send] "
                "via NET/AWS Libfabric/0(4)/GDRDMA(PCI)/Shared",
                "node0:10 [0] NCCL INFO Channel 00/0 : 8[0] -> 0[0] [receive] "
                "via NET/AWS Libfabric/0/GDRDMA/flush=None",
                "node0:10 [0] NCCL INFO Best tuning, algorithm, NVLSTree, "
                "protocol, Simple",
            ]
        )
        parsed = parse_nccl_debug_log(log)
        self.assertEqual(parsed.network_plugin, "AWS Libfabric")
        self.assertEqual(parsed.gdr_channel_count, 2)
        self.assertEqual(parsed.non_gdr_channel_count, 0)
        self.assertEqual(parsed.graph_n_channels, 16)
        self.assertEqual(parsed.graph_type_intra, "NVL")
        self.assertEqual(parsed.graph_type_inter, "PIX")
        self.assertEqual(dict(parsed.env_overrides)["NCCL_MAX_NCHANNELS"], "16")

    def test_multi_graph_pattern_aggregation_skips_zero_and_recovers_none(self) -> None:
        log = "\n".join(
            [
                "node0:10 [0] NCCL INFO Pattern 2, crossNic 0, nChannels 0, "
                "bw 0.0/0.0, type DIS/DIS, sameChannels 0",
                "node0:10 [0] NCCL INFO Pattern 4, crossNic 0, nChannels 16, "
                "bw 40.0/25.0, type NVL/UNK, sameChannels 1",
                "node0:10 [0] NCCL INFO Pattern 1, crossNic 0, nChannels 12, "
                "bw 35.0/20.0, type NVB/PXB, sameChannels 1",
            ]
        )
        parsed = parse_nccl_debug_log(log)
        self.assertEqual(parsed.graph_n_channels, 12)
        self.assertEqual(parsed.graph_bw_intra, 35.0)
        self.assertEqual(parsed.graph_bw_inter, 20.0)
        self.assertEqual(parsed.graph_type_intra, "NVB")
        self.assertEqual(parsed.graph_type_inter, "PXB")

    def test_proto_override_parselist_semantics(self) -> None:
        base_lines = [
            "node0:10 [0] NCCL INFO Using network IB",
            "node0:10 [0] NCCL INFO Pattern 4, crossNic 0, nChannels 16, "
            "bw 40.0/25.0, type NVL/PIX, sameChannels 1",
            "node0:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 8[0] [send] "
            "via NET/IB/0/GDRDMA",
            "node0:10 [0] NCCL INFO Best tuning, algorithm, NVLSTree, protocol, Simple",
        ]
        cases: tuple[tuple[str, str, bool], ...] = (
            ("LL,Simple", "AllReduce", False),
            ("^LL128", "AllReduce", False),
            ("^LL128,Simple", "AllReduce", True),
            ("LL128,LL", "AllReduce", True),
            ("AllReduce:LL", "AllReduce", True),
            ("AllReduce:LL", "AllGather", False),
            ("LL;AllReduce:Simple", "AllReduce", False),
            ("LL;AllReduce:Simple", "AllGather", True),
            ("LL,Simple;AllReduce:^Simple", "AllReduce", True),
        )
        for proto_env, coll_str, should_flag in cases:
            env_line = (
                f"node0:10 [0] NCCL INFO NCCL_PROTO set by environment to {proto_env}"
            )
            log = "\n".join([env_line, *base_lines])
            diag = classify_nccl_bottleneck(
                log,
                measured_busbw_gbps=360.0,
                message_bytes=self.msg_512m,
                hardware=self.hw_multi,
                collective=cast(Any, coll_str),
            )
            if should_flag:
                self.assertEqual(
                    diag.root_cause,
                    "PROTO_OVERRIDE_MISMATCH",
                    f"Expected flag for NCCL_PROTO={proto_env} ({coll_str})",
                )
            else:
                self.assertEqual(
                    diag.root_cause,
                    "HEALTHY_NEAR_LINE_RATE",
                    f"Unexpected flag for NCCL_PROTO={proto_env} ({coll_str})",
                )

    def test_all_eight_scenarios_and_allreduce_vs_alltoall_ceilings(self) -> None:
        suite = run_exercise2_suite()
        by_name = {item["scenario"]: item["diagnosis"] for item in suite["scenarios"]}
        expected_map = {
            "socket_fallback": ("SOCKET_FALLBACK", "INTER_NIC_NODE_AGGREGATE", 400.0),
            "gdr_disabled": ("GDR_DISABLED", "INTER_NIC_NODE_AGGREGATE", 400.0),
            "pxb_sys_mismatch": ("PXB_SYS_MISMATCH", "INTER_NIC_NODE_AGGREGATE", 400.0),
            "proto_override_mismatch": (
                "PROTO_OVERRIDE_MISMATCH",
                "INTER_NIC_NODE_AGGREGATE",
                400.0,
            ),
            "under_channelled": ("UNDER_CHANNELLED", "INTER_NIC_NODE_AGGREGATE", 400.0),
            "external_fabric_congestion": (
                "EXTERNAL_FABRIC_CONGESTION",
                "INTER_NIC_NODE_AGGREGATE",
                400.0,
            ),
            "healthy_allreduce_near_line_rate": (
                "HEALTHY_NEAR_LINE_RATE",
                "INTER_NIC_NODE_AGGREGATE",
                400.0,
            ),
            "healthy_alltoall_per_gpu_nic_ceiling": (
                "HEALTHY_NEAR_LINE_RATE",
                "INTER_NIC_PER_GPU",
                50.0,
            ),
        }
        for name, (cause, source, ceiling) in expected_map.items():
            diag = by_name[name]
            self.assertEqual(diag["root_cause"], cause)
            self.assertEqual(diag["ceiling_source"], source)
            self.assertAlmostEqual(diag["relevant_ceiling_gbps"], ceiling)
            self.assertGreaterEqual(len(diag["remediations"]), 1)

        self.assertIn("GDR_DISABLED", by_name["pxb_sys_mismatch"]["secondary_findings"])

    def test_partial_gdr_failure_is_flagged(self) -> None:
        log_partial = "\n".join(
            [
                "node0:10 [0] NCCL INFO Using network IB",
                "node0:10 [0] NCCL INFO Pattern 4, crossNic 0, nChannels 16, "
                "bw 40.0/25.0, type NVL/PIX, sameChannels 1",
                "node0:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 8[0] [send] "
                "via NET/IB/0/GDRDMA",
                "node0:10 [0] NCCL INFO Channel 01/0 : 1[1] -> 9[1] [send] "
                "via NET/IB/1",
            ]
        )
        diag = classify_nccl_bottleneck(
            log_partial,
            measured_busbw_gbps=140.0,
            message_bytes=self.msg_512m,
            hardware=self.hw_multi,
        )
        self.assertEqual(diag.root_cause, "GDR_DISABLED")

    def test_single_node_socket_log_is_healthy_and_degraded_is_nvlink_issue(
        self,
    ) -> None:
        hw_single = HardwareCeilingSpec(
            n_nodes=1,
            gpus_per_node=8,
            intra_nvlink_busbw_gbps=450.0,
            node_aggregate_nic_busbw_gbps=400.0,
            per_gpu_nic_busbw_gbps=50.0,
            expected_min_channels=8,
        )
        # Single-node NCCL still prints "Using network Socket" in init.cc:559.
        log_single = "\n".join(
            [
                "node0:10 [0] NCCL INFO Using network Socket",
                "node0:10 [0] NCCL INFO Pattern 4, crossNic 0, nChannels 16, "
                "bw 40.0/40.0, type NVL/NVL, sameChannels 1",
                "node0:10 [0] NCCL INFO Best tuning, algorithm, Ring, protocol, LL",
            ]
        )
        diag_ok = classify_nccl_bottleneck(
            log_single,
            measured_busbw_gbps=380.0,
            message_bytes=8192,
            hardware=hw_single,
        )
        self.assertEqual(diag_ok.ceiling_source, "INTRA_NVLINK")
        self.assertAlmostEqual(diag_ok.relevant_ceiling_gbps, 450.0)
        self.assertEqual(diag_ok.root_cause, "HEALTHY_NEAR_LINE_RATE")

        diag_slow = classify_nccl_bottleneck(
            log_single,
            measured_busbw_gbps=180.0,
            message_bytes=8192,
            hardware=hw_single,
        )
        self.assertEqual(diag_slow.root_cause, "INTRA_NODE_NVLINK_DEGRADATION")
        self.assertIn("nvlink", diag_slow.remediations[0].command_or_env)

    def test_invalid_triage_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            classify_nccl_bottleneck(
                "",
                measured_busbw_gbps=-1.0,
                message_bytes=1024,
                hardware=self.hw_multi,
            )
        with self.assertRaises(ValueError):
            classify_nccl_bottleneck(
                "",
                measured_busbw_gbps=10.0,
                message_bytes=0,
                hardware=self.hw_multi,
            )
        with self.assertRaises(ValueError):
            classify_nccl_bottleneck(
                "",
                measured_busbw_gbps=10.0,
                message_bytes=1024,
                hardware=self.hw_multi,
                collective=cast(Any, "UnknownOp"),
            )
        for bad_hw in (
            HardwareCeilingSpec(n_nodes=0),
            HardwareCeilingSpec(n_nodes=2, gpus_per_node=0),
            HardwareCeilingSpec(n_nodes=2, expected_min_channels=0),
            HardwareCeilingSpec(n_nodes=2, healthy_utilization_threshold=1.5),
            HardwareCeilingSpec(n_nodes=2, expected_inter_path=cast(Any, "BOGUS")),
        ):
            with self.assertRaises(ValueError):
                classify_nccl_bottleneck(
                    "",
                    measured_busbw_gbps=10.0,
                    message_bytes=1024,
                    hardware=bad_hw,
                )


class TestStubsAndRunAnswersCliSafety(unittest.TestCase):
    """Verify starter stubs and run_answers.py atomic creation & safety guards."""

    def test_starter_stubs_raise_not_implemented(self) -> None:
        spec = ClusterCostSpec(n_ranks=8)
        hw = HardwareCeilingSpec(n_nodes=2)
        with self.assertRaises(NotImplementedError):
            stubs.busbw_correction_factor("AllReduce", 8)
        with self.assertRaises(NotImplementedError):
            stubs.compute_nccl_bandwidth_metrics("AllReduce", 1024, 10.0, 8)
        with self.assertRaises(NotImplementedError):
            stubs.estimate_candidate_cost("AllReduce", "Ring", "Simple", 1024, spec)
        with self.assertRaises(NotImplementedError):
            stubs.select_best_algo_proto("AllReduce", 1024, spec)
        with self.assertRaises(NotImplementedError):
            stubs.find_allreduce_crossovers(spec)
        with self.assertRaises(NotImplementedError):
            stubs.parse_nccl_debug_log("")
        with self.assertRaises(NotImplementedError):
            stubs.classify_nccl_bottleneck(
                "", measured_busbw_gbps=10.0, message_bytes=1024, hardware=hw
            )

    def test_cli_exports_json_and_enforces_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run_out"
            base = [sys.executable, str(CODE_DIR / "run_answers.py"), "--output-dir"]

            proc = subprocess.run(
                [*base, str(out_dir)], capture_output=True, text=True, check=False
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result_file = out_dir / "results.json"
            self.assertTrue(result_file.is_file())
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            self.assertEqual(
                len(payload["exercise1"]["collective_busbw_comparison"]), 5
            )
            self.assertEqual(len(payload["exercise2"]["scenarios"]), 8)

            # Existing results.json must not be overwritten.
            proc_dup = subprocess.run(
                [*base, str(out_dir)], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(proc_dup.returncode, 0)

            # Symlink directory rejected.
            sym_dir = tmp_path / "sym_out"
            sym_dir.symlink_to(out_dir)
            proc_sym = subprocess.run(
                [*base, str(sym_dir)], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(proc_sym.returncode, 0)

            # Dangling symlink directory rejected.
            dangling = tmp_path / "dangling_out"
            dangling.symlink_to(tmp_path / "missing_target")
            proc_dangling = subprocess.run(
                [*base, str(dangling)], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(proc_dangling.returncode, 0)

            # Existing regular file passed as --output-dir rejected.
            reg_file = tmp_path / "not_a_dir"
            reg_file.write_text("x", encoding="utf-8")
            proc_file = subprocess.run(
                [*base, str(reg_file)], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(proc_file.returncode, 0)

            # Parent traversal '..' rejected.
            traversal = out_dir / ".." / "escape_out"
            proc_dotdot = subprocess.run(
                [*base, str(traversal)], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(proc_dotdot.returncode, 0)

    def test_exercise1_suite_structure(self) -> None:
        ex1 = run_exercise1_suite()
        self.assertEqual(len(ex1["collective_busbw_comparison"]), 5)
        self.assertEqual(len(ex1["allreduce_scale_studies"]), 5)


if __name__ == "__main__":
    unittest.main()
