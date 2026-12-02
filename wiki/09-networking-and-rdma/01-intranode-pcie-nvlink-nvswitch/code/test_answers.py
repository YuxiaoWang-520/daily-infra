"""Comprehensive unit tests for Section 09.01 exercises and CLI runner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

import exercises
from answers import (
    DEFAULT_SHM_EFFICIENCY,
    H100_SXM5_NVLINK_EFF_GBPS,
    INTEL_P2P_OVERHEAD_RATIO,
    INTEL_SRP_UPI_EFF_GBPS,
    LOC_BW_GBPS,
    PCIE_GEN5_X16_EFF_GBPS,
    LinkType,
    NodeType,
    PathType,
    TopoLink,
    TopologyGraph,
    TopoNode,
    TransportType,
    analyze_gpu_nic_affinity,
    analyze_ring_allreduce_placement,
    build_dual_socket_pcie_8gpu,
    build_hgx_h100_nvswitch_8gpu,
    compute_all_pairs_paths,
    compute_best_paths,
    evaluate_gdr_decision,
    evaluate_p2p_decision,
    format_topo_label,
    render_nvidia_smi_topo_matrix,
)
from run_answers import main as run_answers_main


class TestExercise1TopologyAndP2P(unittest.TestCase):
    """Tests for NCCL path classification, P2P/SHM/ACS, GDR/PXN, and matrix output."""

    def test_dual_socket_phb_classification(self) -> None:
        topo = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        paths = compute_all_pairs_paths(topo)

        self.assertEqual(paths["GPU0"]["GPU0"].path_type, PathType.LOC)
        self.assertEqual(paths["GPU0"]["GPU0"].bottleneck_bw_gbps, LOC_BW_GBPS)
        self.assertEqual(paths["GPU0"]["GPU1"].path_type, PathType.PIX)
        self.assertEqual(paths["GPU0"]["GPU1"].nodes, ("GPU0", "SW0", "GPU1"))
        self.assertEqual(paths["GPU0"]["GPU2"].path_type, PathType.PHB)
        self.assertEqual(
            paths["GPU0"]["GPU2"].nodes, ("GPU0", "SW0", "CPU0", "SW1", "GPU2")
        )
        self.assertEqual(paths["GPU0"]["GPU4"].path_type, PathType.SYS)
        self.assertEqual(
            paths["GPU0"]["GPU4"].bottleneck_bw_gbps, INTEL_SRP_UPI_EFF_GBPS
        )
        self.assertEqual(paths["GPU0"]["NIC0"].path_type, PathType.PIX)
        self.assertEqual(paths["GPU0"]["NIC2"].path_type, PathType.PHB)
        self.assertEqual(paths["GPU0"]["NIC4"].path_type, PathType.SYS)

    def test_dual_socket_pxb_classification(self) -> None:
        topo = build_dual_socket_pcie_8gpu(cascaded_pxb=True)
        paths = compute_all_pairs_paths(topo)

        self.assertEqual(paths["GPU0"]["GPU1"].path_type, PathType.PIX)
        self.assertEqual(paths["GPU0"]["GPU2"].path_type, PathType.PXB)
        self.assertEqual(
            paths["GPU0"]["GPU2"].nodes, ("GPU0", "SW0", "SW_S0", "SW1", "GPU2")
        )
        self.assertEqual(paths["GPU0"]["GPU4"].path_type, PathType.SYS)
        self.assertEqual(paths["GPU0"]["NIC2"].path_type, PathType.PXB)

    def test_nvswitch_and_nvb_and_disconnected(self) -> None:
        hgx = build_hgx_h100_nvswitch_8gpu()
        paths = compute_all_pairs_paths(hgx)
        for i in range(8):
            for j in range(8):
                res = paths[f"GPU{i}"][f"GPU{j}"]
                if i == j:
                    self.assertEqual(res.path_type, PathType.LOC)
                else:
                    self.assertEqual(res.path_type, PathType.NVL)
                    self.assertAlmostEqual(
                        res.bottleneck_bw_gbps, H100_SXM5_NVLINK_EFF_GBPS
                    )
                    self.assertEqual(res.nvlink_count, 18)
                    self.assertEqual(format_topo_label(res), "NV18")

        mini = TopologyGraph("nvb_and_dis")
        for idx in range(4):
            mini.add_node(TopoNode(f"GPU{idx}", NodeType.GPU, device_index=idx))
        mini.add_bidirectional_link("GPU0", "GPU1", LinkType.NVL, 40.0, nvlink_count=2)
        mini.add_bidirectional_link("GPU1", "GPU2", LinkType.NVL, 40.0, nvlink_count=2)

        res_allow = compute_best_paths(
            mini.nodes, mini.adjacency, "GPU0", allow_nvb=True
        )
        self.assertEqual(res_allow["GPU1"].path_type, PathType.NVL)
        self.assertEqual(res_allow["GPU2"].path_type, PathType.NVB)
        self.assertEqual(res_allow["GPU2"].nodes, ("GPU0", "GPU1", "GPU2"))
        self.assertEqual(res_allow["GPU3"].path_type, PathType.DIS)

        res_no_nvb = compute_best_paths(
            mini.nodes, mini.adjacency, "GPU0", allow_nvb=False
        )
        self.assertEqual(res_no_nvb["GPU2"].path_type, PathType.DIS)

    def test_tie_breaking_bw_then_hops_and_nic_non_transit(self) -> None:
        # 1. Higher BW wins at equal PathType
        g = TopologyGraph("tie_break_bw")
        for name, ntype in (
            ("GPU0", NodeType.GPU),
            ("GPU1", NodeType.GPU),
            ("SW_SLOW", NodeType.PCI),
            ("SW_FAST", NodeType.PCI),
        ):
            g.add_node(TopoNode(name, ntype))
        g.add_bidirectional_link("GPU0", "SW_SLOW", LinkType.PCI, 12.0)
        g.add_bidirectional_link("SW_SLOW", "GPU1", LinkType.PCI, 12.0)
        g.add_bidirectional_link("GPU0", "SW_FAST", LinkType.PCI, 48.0)
        g.add_bidirectional_link("SW_FAST", "GPU1", LinkType.PCI, 48.0)

        res_bw = compute_best_paths(g.nodes, g.adjacency, "GPU0")["GPU1"]
        self.assertEqual(res_bw.path_type, PathType.PIX)
        self.assertEqual(res_bw.bottleneck_bw_gbps, 48.0)
        self.assertEqual(res_bw.nodes, ("GPU0", "SW_FAST", "GPU1"))

        # 2. Fewer hops wins at equal PathType and equal BW (PXB 3 hops vs 4 hops)
        g_hops = TopologyGraph("tie_break_hops")
        for name, ntype in (
            ("GPU0", NodeType.GPU),
            ("GPU1", NodeType.GPU),
            ("SW0", NodeType.PCI),
            ("SW1", NodeType.PCI),
            ("SW_MID", NodeType.PCI),
        ):
            g_hops.add_node(TopoNode(name, ntype))
        g_hops.add_bidirectional_link("GPU0", "SW0", LinkType.PCI, 48.0)
        g_hops.add_bidirectional_link("SW0", "SW1", LinkType.PCI, 48.0)
        g_hops.add_bidirectional_link("SW0", "SW_MID", LinkType.PCI, 48.0)
        g_hops.add_bidirectional_link("SW_MID", "SW1", LinkType.PCI, 48.0)
        g_hops.add_bidirectional_link("SW1", "GPU1", LinkType.PCI, 48.0)

        res_hops = compute_best_paths(g_hops.nodes, g_hops.adjacency, "GPU0")["GPU1"]
        self.assertEqual(res_hops.path_type, PathType.PXB)
        self.assertEqual(res_hops.hops, 3)
        self.assertEqual(res_hops.nodes, ("GPU0", "SW0", "SW1", "GPU1"))

        # 3. NIC must never be used as an intermediate transit bridge
        g_nic = TopologyGraph("nic_non_transit")
        for name, ntype in (
            ("GPU0", NodeType.GPU),
            ("GPU1", NodeType.GPU),
            ("NIC0", NodeType.NIC),
        ):
            g_nic.add_node(TopoNode(name, ntype))
        g_nic.add_bidirectional_link("GPU0", "NIC0", LinkType.PCI, 48.0)
        g_nic.add_bidirectional_link("NIC0", "GPU1", LinkType.PCI, 48.0)

        res_nic = compute_best_paths(g_nic.nodes, g_nic.adjacency, "GPU0")
        self.assertEqual(res_nic["NIC0"].path_type, PathType.PIX)
        self.assertEqual(res_nic["GPU1"].path_type, PathType.DIS)

    def test_p2p_level_disable_acs_nvl_shm_and_fallback(self) -> None:
        topo = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        paths = compute_all_pairs_paths(topo)

        dec_pix = evaluate_p2p_decision(paths["GPU0"]["GPU1"], p2p_level=PathType.PXB)
        self.assertEqual(dec_pix.transport, TransportType.P2P)
        self.assertAlmostEqual(dec_pix.effective_bw_gbps, PCIE_GEN5_X16_EFF_GBPS)

        dec_phb_def = evaluate_p2p_decision(
            paths["GPU0"]["GPU2"], p2p_level=PathType.PXB
        )
        self.assertEqual(dec_phb_def.transport, TransportType.SHM)
        self.assertAlmostEqual(
            dec_phb_def.effective_bw_gbps,
            PCIE_GEN5_X16_EFF_GBPS * DEFAULT_SHM_EFFICIENCY,
        )

        # NCCL_P2P_LEVEL=PHB unlocks P2P across Intel RC with 5/6 TLP efficiency
        dec_phb_en = evaluate_p2p_decision(
            paths["GPU0"]["GPU2"], p2p_level=PathType.PHB, intel_cpu_rc=True
        )
        self.assertEqual(dec_phb_en.transport, TransportType.P2P)
        self.assertAlmostEqual(
            dec_phb_en.effective_bw_gbps,
            PCIE_GEN5_X16_EFF_GBPS / INTEL_P2P_OVERHEAD_RATIO,
        )

        # PCIe ACS redirects PIX -> PHB: blocked under PXB, allowed (x5/6) under PHB
        dec_acs_pxb = evaluate_p2p_decision(
            paths["GPU0"]["GPU1"], p2p_level=PathType.PXB, acs_enabled=True
        )
        self.assertEqual(dec_acs_pxb.effective_path_type, PathType.PHB)
        self.assertEqual(dec_acs_pxb.transport, TransportType.SHM)

        dec_acs_phb = evaluate_p2p_decision(
            paths["GPU0"]["GPU1"],
            p2p_level=PathType.PHB,
            acs_enabled=True,
            intel_cpu_rc=True,
        )
        self.assertEqual(dec_acs_phb.effective_path_type, PathType.PHB)
        self.assertEqual(dec_acs_phb.transport, TransportType.P2P)
        self.assertAlmostEqual(
            dec_acs_phb.effective_bw_gbps,
            PCIE_GEN5_X16_EFF_GBPS / INTEL_P2P_OVERHEAD_RATIO,
        )

        # NVLink bypasses PCIe completely so PCIe ACS does not degrade NVLink P2P
        hgx = build_hgx_h100_nvswitch_8gpu()
        nvl_path = compute_best_paths(hgx.nodes, hgx.adjacency, "GPU0")["GPU4"]
        dec_nvl_acs = evaluate_p2p_decision(
            nvl_path, p2p_level=PathType.PXB, acs_enabled=True
        )
        self.assertEqual(dec_nvl_acs.transport, TransportType.P2P)
        self.assertEqual(dec_nvl_acs.effective_path_type, PathType.NVL)
        self.assertAlmostEqual(dec_nvl_acs.effective_bw_gbps, H100_SXM5_NVLINK_EFF_GBPS)

        # NVL -> SHM fallback must reject missing cpu_host_bridge_bw_gbps!
        with self.assertRaises(ValueError):
            evaluate_p2p_decision(nvl_path, p2p_disable=True)

        dec_nvl_shm = evaluate_p2p_decision(
            nvl_path,
            p2p_disable=True,
            cpu_host_bridge_bw_gbps=PCIE_GEN5_X16_EFF_GBPS,
        )
        self.assertEqual(dec_nvl_shm.transport, TransportType.SHM)
        self.assertAlmostEqual(
            dec_nvl_shm.effective_bw_gbps,
            PCIE_GEN5_X16_EFF_GBPS * DEFAULT_SHM_EFFICIENCY,
        )

        # NCCL_P2P_DISABLE=1 + NCCL_SHM_DISABLE=1 -> NET fallback
        dec_net = evaluate_p2p_decision(
            paths["GPU0"]["GPU1"], p2p_disable=True, shm_disable=True
        )
        self.assertEqual(dec_net.transport, TransportType.NET)
        self.assertEqual(dec_net.effective_bw_gbps, 0.0)

        dec_nvml_fail = evaluate_p2p_decision(paths["GPU0"]["GPU1"], nvml_p2p_ok=False)
        self.assertEqual(dec_nvml_fail.transport, TransportType.SHM)

    def test_gdr_pxn_priority_cap_and_matrix_render(self) -> None:
        pcie = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        hgx = build_hgx_h100_nvswitch_8gpu()

        gdr_local = evaluate_gdr_decision(pcie.nodes, pcie.adjacency, "GPU0", "NIC0")
        self.assertTrue(gdr_local.gdr_enabled)
        self.assertEqual(gdr_local.effective_path_type, PathType.PIX)
        self.assertIsNone(gdr_local.via_pxn_gpu)

        gdr_remote_pcie = evaluate_gdr_decision(
            pcie.nodes, pcie.adjacency, "GPU0", "NIC4"
        )
        self.assertFalse(gdr_remote_pcie.gdr_enabled)
        self.assertEqual(gdr_remote_pcie.direct_path_type, PathType.SYS)

        # On HGX H100, GPU0 -> NIC2 is direct PHB (8); even with gdr_level=PHB,
        # PXN (7) via local-PIX GPU2 must be preferred over crossing Host Bridge!
        gdr_hgx_phb = evaluate_gdr_decision(
            hgx.nodes,
            hgx.adjacency,
            "GPU0",
            "NIC2",
            gdr_level=PathType.PHB,
            pxn_enabled=True,
        )
        self.assertTrue(gdr_hgx_phb.gdr_enabled)
        self.assertEqual(gdr_hgx_phb.direct_path_type, PathType.PHB)
        self.assertEqual(gdr_hgx_phb.effective_path_type, PathType.PXN)
        self.assertEqual(gdr_hgx_phb.via_pxn_gpu, "GPU2")

        # PHB-only NIC attached directly to CPU: peer GPU1 also only has PHB (> PXB),
        # so PXN must NOT trigger; under gdr_level=PHB it uses direct PHB!
        phb_only = TopologyGraph("phb_only_nic")
        for name, ntype in (
            ("CPU0", NodeType.CPU),
            ("GPU0", NodeType.GPU),
            ("GPU1", NodeType.GPU),
            ("NIC_CPU", NodeType.NIC),
        ):
            phb_only.add_node(TopoNode(name, ntype))
        phb_only.add_bidirectional_link("CPU0", "GPU0", LinkType.PCI, 48.0)
        phb_only.add_bidirectional_link("CPU0", "GPU1", LinkType.PCI, 48.0)
        phb_only.add_bidirectional_link("CPU0", "NIC_CPU", LinkType.PCI, 48.0)
        phb_only.add_bidirectional_link(
            "GPU0", "GPU1", LinkType.NVL, 370.8, nvlink_count=18
        )
        gdr_phb_only = evaluate_gdr_decision(
            phb_only.nodes,
            phb_only.adjacency,
            "GPU0",
            "NIC_CPU",
            gdr_level=PathType.PHB,
            pxn_enabled=True,
        )
        self.assertTrue(gdr_phb_only.gdr_enabled)
        self.assertEqual(gdr_phb_only.effective_path_type, PathType.PHB)
        self.assertIsNone(gdr_phb_only.via_pxn_gpu)

        # Cross-socket NIC4 on HGX H100 -> PXN relays via rail-local GPU4
        gdr_remote_hgx = evaluate_gdr_decision(
            hgx.nodes, hgx.adjacency, "GPU0", "NIC4", pxn_enabled=True
        )
        self.assertTrue(gdr_remote_hgx.gdr_enabled)
        self.assertEqual(gdr_remote_hgx.effective_path_type, PathType.PXN)
        self.assertEqual(gdr_remote_hgx.via_pxn_gpu, "GPU4")
        self.assertAlmostEqual(gdr_remote_hgx.effective_bw_gbps, PCIE_GEN5_X16_EFF_GBPS)

        # Matrix formatting & missing dst validation
        hgx_paths = compute_all_pairs_paths(hgx)
        matrix = render_nvidia_smi_topo_matrix(
            hgx_paths, ["GPU0", "GPU1", "GPU4", "NIC0", "NIC4"]
        )
        lines = matrix.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertIn("NV18", lines[1])
        self.assertIn("PIX", lines[1])
        self.assertIn("SYS", lines[1])

        broken_paths = {"GPU0": {"GPU0": hgx_paths["GPU0"]["GPU0"]}}
        with self.assertRaises(ValueError):
            render_nvidia_smi_topo_matrix(broken_paths, ["GPU0", "GPU1"])

    def test_nccl_path_type_enum_matches_graph_h_and_gdr_level_phb(self) -> None:
        expected = {
            PathType.LOC: 0,
            PathType.NVL: 1,
            PathType.NVB: 2,
            PathType.C2C: 3,
            PathType.PIX: 4,
            PathType.PXB: 5,
            PathType.P2C: 6,
            PathType.PXN: 7,
            PathType.PHB: 8,
            PathType.SYS: 9,
            PathType.NET: 10,
            PathType.DIS: 11,
        }
        for member, val in expected.items():
            self.assertEqual(int(member), val)

        pcie = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        gdr_def = evaluate_gdr_decision(
            pcie.nodes, pcie.adjacency, "GPU0", "NIC2", gdr_level=PathType.PXB
        )
        gdr_phb = evaluate_gdr_decision(
            pcie.nodes, pcie.adjacency, "GPU0", "NIC2", gdr_level=PathType.PHB
        )
        self.assertFalse(gdr_def.gdr_enabled)
        self.assertTrue(gdr_phb.gdr_enabled)
        self.assertEqual(gdr_phb.effective_path_type, PathType.PHB)

    def test_bidirectional_ring_and_starter_stubs(self) -> None:
        topo = build_dual_socket_pcie_8gpu(cascaded_pxb=True)
        msg = 128 * 1024 * 1024
        uni = analyze_ring_allreduce_placement(
            topo.nodes,
            topo.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            bidirectional_ring=False,
        )
        bi = analyze_ring_allreduce_placement(
            topo.nodes,
            topo.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            bidirectional_ring=True,
        )
        self.assertAlmostEqual(
            bi.effective_busbw_gbps, uni.effective_busbw_gbps, places=6
        )
        self.assertEqual(bi.bottleneck_flows, 2)

        with self.assertRaises(NotImplementedError):
            exercises.compute_best_paths({}, {}, "GPU0")
        with self.assertRaises(NotImplementedError):
            exercises.evaluate_gdr_decision({}, {}, "GPU0", "NIC0")
        with self.assertRaises(NotImplementedError):
            exercises.render_nvidia_smi_topo_matrix({}, ["GPU0"])


class TestExercise2PlacementAndContention(unittest.TestCase):
    """Tests for TP=4 Ring AllReduce bottleneck analysis and GPU-NIC rail affinity."""

    def test_contiguous_vs_strided_tp4_on_pcie_pxb(self) -> None:
        topo = build_dual_socket_pcie_8gpu(cascaded_pxb=True)
        msg = 128 * 1024 * 1024

        contig = analyze_ring_allreduce_placement(
            topo.nodes,
            topo.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3"), ("GPU4", "GPU5", "GPU6", "GPU7")],
            message_bytes=msg,
        )
        strided = analyze_ring_allreduce_placement(
            topo.nodes,
            topo.adjacency,
            [("GPU0", "GPU4", "GPU1", "GPU5"), ("GPU2", "GPU6", "GPU3", "GPU7")],
            message_bytes=msg,
        )

        self.assertEqual(contig.cross_upi_bytes, 0.0)
        self.assertEqual(contig.hop_transports, {"P2P": 8})
        self.assertAlmostEqual(
            contig.effective_busbw_gbps, PCIE_GEN5_X16_EFF_GBPS, places=6
        )
        self.assertAlmostEqual(contig.effective_algbw_gbps, 32.0, places=6)

        # Strided: 4 SHM flows per UPI direction -> 22 / 4 * 0.75 = 4.125 GB/s
        self.assertEqual(strided.hop_transports, {"SHM": 8})
        self.assertEqual(strided.bottleneck_flows, 4)
        self.assertIn(strided.bottleneck_edge, {("CPU0", "CPU1"), ("CPU1", "CPU0")})
        expected_strided_busbw = (INTEL_SRP_UPI_EFF_GBPS / 4.0) * DEFAULT_SHM_EFFICIENCY
        self.assertAlmostEqual(
            strided.effective_busbw_gbps, expected_strided_busbw, places=6
        )
        self.assertGreater(
            contig.effective_busbw_gbps / strided.effective_busbw_gbps, 11.0
        )
        self.assertAlmostEqual(strided.cross_upi_bytes, 8 * 1.5 * msg)

    def test_acs_and_p2p_disable_degrade_pcie_contiguous(self) -> None:
        topo_pxb = build_dual_socket_pcie_8gpu(cascaded_pxb=True)
        msg = 128 * 1024 * 1024

        clean = analyze_ring_allreduce_placement(
            topo_pxb.nodes,
            topo_pxb.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            acs_enabled=False,
        )
        acs = analyze_ring_allreduce_placement(
            topo_pxb.nodes,
            topo_pxb.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            acs_enabled=True,
        )
        # ACS pushes all 4 ring hops through SW_S0 <-> CPU0 (48 / 4 * 0.75 = 9 GB/s)
        self.assertEqual(acs.bottleneck_flows, 4)
        self.assertAlmostEqual(
            acs.effective_busbw_gbps,
            (PCIE_GEN5_X16_EFF_GBPS / 4.0) * DEFAULT_SHM_EFFICIENCY,
            places=6,
        )
        self.assertGreater(clean.effective_busbw_gbps / acs.effective_busbw_gbps, 5.0)

        topo_phb = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        phb_def = analyze_ring_allreduce_placement(
            topo_phb.nodes,
            topo_phb.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            p2p_disable=False,
        )
        phb_off = analyze_ring_allreduce_placement(
            topo_phb.nodes,
            topo_phb.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3")],
            message_bytes=msg,
            p2p_disable=True,
        )
        self.assertAlmostEqual(phb_def.effective_busbw_gbps, 36.0, places=6)
        self.assertAlmostEqual(phb_off.effective_busbw_gbps, 18.0, places=6)

    def test_p2p_only_no_cpu_and_parallel_nvl_pci_shm(self) -> None:
        # 1. Valid P2P-only NVLink mesh with NO CPU nodes at all
        p2p_only = TopologyGraph("nvlink_only")
        for idx in range(3):
            p2p_only.add_node(TopoNode(f"GPU{idx}", NodeType.GPU, device_index=idx))
        p2p_only.add_bidirectional_link(
            "GPU0", "GPU1", LinkType.NVL, 200.0, nvlink_count=10
        )
        p2p_only.add_bidirectional_link(
            "GPU1", "GPU2", LinkType.NVL, 200.0, nvlink_count=10
        )
        p2p_only.add_bidirectional_link(
            "GPU2", "GPU0", LinkType.NVL, 200.0, nvlink_count=10
        )
        rep_p2p = analyze_ring_allreduce_placement(
            p2p_only.nodes,
            p2p_only.adjacency,
            [("GPU0", "GPU1", "GPU2")],
            message_bytes=64 * 1024 * 1024,
        )
        self.assertAlmostEqual(rep_p2p.effective_busbw_gbps, 200.0, places=6)

        # Disconnected GPU without CPU must raise intra-node hop error, not CPU error
        p2p_only.add_node(TopoNode("GPU3", NodeType.GPU, device_index=3))
        with self.assertRaisesRegex(ValueError, "has no P2P or SHM path"):
            analyze_ring_allreduce_placement(
                p2p_only.nodes,
                p2p_only.adjacency,
                [("GPU0", "GPU3")],
                message_bytes=1024,
            )

        # 2. Parallel NVL + PCI links between GPU and CPU: SHM must use PCI, NOT NVL!
        hybrid = TopologyGraph("parallel_nvl_pci")
        hybrid.add_node(TopoNode("CPU0", NodeType.CPU, numa_id=0))
        hybrid.add_node(TopoNode("GPU0", NodeType.GPU, numa_id=0, device_index=0))
        hybrid.add_node(TopoNode("GPU1", NodeType.GPU, numa_id=0, device_index=1))
        hybrid.add_bidirectional_link("GPU0", "CPU0", LinkType.PCI, 48.0)
        hybrid.add_bidirectional_link("GPU1", "CPU0", LinkType.PCI, 48.0)
        # Add faster parallel NVLink between GPU0/GPU1 and CPU0 (e.g. POWER9-style)
        hybrid.add_bidirectional_link(
            "GPU0", "CPU0", LinkType.NVL, 300.0, nvlink_count=12
        )
        hybrid.add_bidirectional_link(
            "GPU1", "CPU0", LinkType.NVL, 300.0, nvlink_count=12
        )
        rep_shm = analyze_ring_allreduce_placement(
            hybrid.nodes,
            hybrid.adjacency,
            [("GPU0", "GPU1")],
            message_bytes=64 * 1024 * 1024,
            p2p_disable=True,
        )
        self.assertEqual(rep_shm.hop_transports, {"SHM": 2})
        self.assertTrue(
            all(stat.link_type == LinkType.PCI for stat in rep_shm.edge_stats)
        )
        self.assertAlmostEqual(
            rep_shm.effective_busbw_gbps, 48.0 * DEFAULT_SHM_EFFICIENCY, places=6
        )

    def test_nvswitch_is_placement_invariant_for_tp4(self) -> None:
        hgx = build_hgx_h100_nvswitch_8gpu()
        msg = 128 * 1024 * 1024

        contig = analyze_ring_allreduce_placement(
            hgx.nodes,
            hgx.adjacency,
            [("GPU0", "GPU1", "GPU2", "GPU3"), ("GPU4", "GPU5", "GPU6", "GPU7")],
            message_bytes=msg,
        )
        strided = analyze_ring_allreduce_placement(
            hgx.nodes,
            hgx.adjacency,
            [("GPU0", "GPU4", "GPU1", "GPU5"), ("GPU2", "GPU6", "GPU3", "GPU7")],
            message_bytes=msg,
        )
        self.assertEqual(contig.cross_upi_bytes, 0.0)
        self.assertEqual(strided.cross_upi_bytes, 0.0)
        self.assertAlmostEqual(
            contig.effective_busbw_gbps, H100_SXM5_NVLINK_EFF_GBPS, places=6
        )
        self.assertAlmostEqual(
            strided.effective_busbw_gbps, H100_SXM5_NVLINK_EFF_GBPS, places=6
        )

    def test_rail_aligned_vs_misaligned_gpu_nic_affinity(self) -> None:
        pcie = build_dual_socket_pcie_8gpu(cascaded_pxb=False)
        hgx = build_hgx_h100_nvswitch_8gpu()
        msg = 128 * 1024 * 1024

        aligned_map = {f"GPU{i}": f"NIC{i}" for i in range(8)}
        misaligned_map = {f"GPU{i}": f"NIC{(i + 4) % 8}" for i in range(8)}

        pcie_ok = analyze_gpu_nic_affinity(
            pcie.nodes, pcie.adjacency, aligned_map, egress_bytes_per_gpu=msg
        )
        pcie_bad = analyze_gpu_nic_affinity(
            pcie.nodes, pcie.adjacency, misaligned_map, egress_bytes_per_gpu=msg
        )
        self.assertEqual(pcie_ok.gdr_enabled_count, 8)
        self.assertEqual(pcie_ok.cross_upi_bytes, 0.0)
        self.assertAlmostEqual(
            pcie_ok.aggregate_egress_bw_gbps, 8 * PCIE_GEN5_X16_EFF_GBPS
        )

        self.assertEqual(pcie_bad.gdr_enabled_count, 0)
        self.assertEqual(pcie_bad.bottleneck_flows, 4)
        self.assertAlmostEqual(
            pcie_bad.per_gpu_min_bw_gbps,
            (INTEL_SRP_UPI_EFF_GBPS / 4.0) * DEFAULT_SHM_EFFICIENCY,
            places=6,
        )
        self.assertGreater(
            pcie_ok.aggregate_egress_bw_gbps / pcie_bad.aggregate_egress_bw_gbps, 11.0
        )

        hgx_pxn = analyze_gpu_nic_affinity(
            hgx.nodes,
            hgx.adjacency,
            misaligned_map,
            egress_bytes_per_gpu=msg,
            pxn_enabled=True,
        )
        hgx_no_pxn = analyze_gpu_nic_affinity(
            hgx.nodes,
            hgx.adjacency,
            misaligned_map,
            egress_bytes_per_gpu=msg,
            pxn_enabled=False,
        )
        self.assertEqual(hgx_pxn.gdr_enabled_count, 8)
        self.assertEqual(hgx_pxn.pxn_relayed_count, 8)
        self.assertEqual(hgx_pxn.cross_upi_bytes, 0.0)
        self.assertAlmostEqual(
            hgx_pxn.aggregate_egress_bw_gbps, 8 * PCIE_GEN5_X16_EFF_GBPS
        )
        self.assertEqual(hgx_no_pxn.gdr_enabled_count, 0)
        self.assertGreater(hgx_no_pxn.cross_upi_bytes, 0.0)

        # Disconnected GPU-NIC must raise ValueError explicitly before staging
        dis_topo = TopologyGraph("dis_nic")
        dis_topo.add_node(TopoNode("GPU0", NodeType.GPU, device_index=0))
        dis_topo.add_node(TopoNode("NIC0", NodeType.NIC, device_index=0))
        with self.assertRaisesRegex(ValueError, "unreachable"):
            analyze_gpu_nic_affinity(
                dis_topo.nodes,
                dis_topo.adjacency,
                {"GPU0": "NIC0"},
                egress_bytes_per_gpu=1024,
            )

    def test_input_validation_and_immutability_without_assert(self) -> None:
        topo = build_dual_socket_pcie_8gpu()
        with self.assertRaises(ValueError):
            compute_best_paths(topo.nodes, topo.adjacency, "GPU99")
        with self.assertRaises(ValueError):
            analyze_ring_allreduce_placement(
                topo.nodes,
                topo.adjacency,
                [("GPU0", "GPU1"), ("GPU1", "GPU2")],
                message_bytes=1024,
            )
        with self.assertRaises(ValueError):
            analyze_ring_allreduce_placement(
                topo.nodes, topo.adjacency, [("GPU0", "GPU1")], message_bytes=0
            )
        with self.assertRaises(ValueError):
            evaluate_p2p_decision(
                compute_best_paths(topo.nodes, topo.adjacency, "GPU0")["GPU1"],
                shm_efficiency=1.5,
            )
        with self.assertRaises(ValueError):
            TopoLink("GPU0", "SW0", LinkType.PCI, 48.0, nvlink_count=4)
        with self.assertRaises(TypeError):
            cast(dict[str, TopoNode], topo.nodes)["HACK"] = TopoNode(
                "HACK", NodeType.GPU
            )


class TestRunAnswersCLI(unittest.TestCase):
    """Tests for crash-atomic JSON export and symlink / file / overwrite refusal."""

    def test_cli_writes_json_and_refuses_overwrite_file_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run1"
            run_answers_main(["--output-dir", str(out_dir)])
            res_file = out_dir / "results.json"
            self.assertTrue(res_file.is_file())
            data = json.loads(res_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)
            # Confirm no leftover sibling temp files remain
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])

            with self.assertRaises(FileExistsError):
                run_answers_main(["--output-dir", str(out_dir)])

            reg_file = tmp_path / "not_a_dir.txt"
            reg_file.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(reg_file)])

            sym_dir = tmp_path / "sym_out"
            sym_dir.symlink_to(tmp_path / "target_dir")
            with self.assertRaises(ValueError):
                run_answers_main(["--output-dir", str(sym_dir)])


if __name__ == "__main__":
    unittest.main()
