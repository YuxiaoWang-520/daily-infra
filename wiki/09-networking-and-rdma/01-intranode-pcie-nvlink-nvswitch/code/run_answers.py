"""Export fresh CPU verification results for Section 09.01 without overwriting."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import (
    DEFAULT_SHM_EFFICIENCY,
    H100_SXM5_NVLINK_EFF_GBPS,
    INTEL_SRP_UPI_EFF_GBPS,
    PCIE_GEN5_X16_EFF_GBPS,
    PathResult,
    PathType,
    TopologyGraph,
    analyze_gpu_nic_affinity,
    analyze_ring_allreduce_placement,
    build_dual_socket_pcie_8gpu,
    build_hgx_h100_nvswitch_8gpu,
    compute_all_pairs_paths,
    evaluate_gdr_decision,
    evaluate_p2p_decision,
    render_nvidia_smi_topo_matrix,
)

MIB: int = 1024 * 1024
MESSAGE_128_MIB: int = 128 * MIB
SAMPLE_GPU_PAIRS: tuple[tuple[str, str], ...] = (
    ("GPU0", "GPU0"),
    ("GPU0", "GPU1"),
    ("GPU0", "GPU2"),
    ("GPU0", "GPU4"),
)
MATRIX_DEVICES: tuple[str, ...] = (
    "GPU0",
    "GPU1",
    "GPU2",
    "GPU3",
    "GPU4",
    "GPU5",
    "GPU6",
    "GPU7",
    "NIC0",
    "NIC4",
)


def _collect_pair_decisions(
    phb_paths: Mapping[str, Mapping[str, PathResult]],
    pxb_paths: Mapping[str, Mapping[str, PathResult]],
    hgx_paths: Mapping[str, Mapping[str, PathResult]],
) -> dict[str, list[dict[str, object]]]:
    scenarios: list[
        tuple[str, Mapping[str, Mapping[str, PathResult]], PathType, bool, bool]
    ] = [
        ("pcie_phb_default_PXB", phb_paths, PathType.PXB, False, False),
        ("pcie_phb_level_PHB", phb_paths, PathType.PHB, False, False),
        ("pcie_phb_level_SYS", phb_paths, PathType.SYS, False, False),
        ("pcie_pxb_default_PXB", pxb_paths, PathType.PXB, False, False),
        ("pcie_pxb_acs_enabled", pxb_paths, PathType.PXB, False, True),
        ("pcie_pxb_p2p_disabled", pxb_paths, PathType.PXB, True, False),
        ("hgx_h100_default_PXB", hgx_paths, PathType.PXB, False, False),
        ("hgx_h100_acs_enabled", hgx_paths, PathType.PXB, False, True),
    ]
    pair_decisions: dict[str, list[dict[str, object]]] = {}
    for name, paths, level, p2p_dis, acs in scenarios:
        rows: list[dict[str, object]] = []
        for src, dst in SAMPLE_GPU_PAIRS:
            path = paths[src][dst]
            dec = evaluate_p2p_decision(
                path, p2p_level=level, p2p_disable=p2p_dis, acs_enabled=acs
            )
            rows.append(
                {
                    "src": src,
                    "dst": dst,
                    "raw_path_type": path.path_type.name,
                    "effective_path_type": dec.effective_path_type.name,
                    "hops": path.hops,
                    "path_nodes": list(path.nodes),
                    "transport": dec.transport.value,
                    "effective_bw_gbps": round(dec.effective_bw_gbps, 3),
                    "reason": dec.reason,
                }
            )
        pair_decisions[name] = rows
    return pair_decisions


def _collect_gdr_checks(
    topos: Sequence[tuple[str, TopologyGraph]],
) -> list[dict[str, object]]:
    gdr_checks: list[dict[str, object]] = []
    for topo_name, topo in topos:
        for nic_id in ("NIC0", "NIC2", "NIC4"):
            gdr_dec = evaluate_gdr_decision(topo.nodes, topo.adjacency, "GPU0", nic_id)
            gdr_checks.append(
                {
                    "topology": topo_name,
                    "gpu_id": gdr_dec.gpu_id,
                    "nic_id": gdr_dec.nic_id,
                    "direct_path_type": gdr_dec.direct_path_type.name,
                    "effective_path_type": gdr_dec.effective_path_type.name,
                    "gdr_enabled": gdr_dec.gdr_enabled,
                    "via_pxn_gpu": gdr_dec.via_pxn_gpu,
                    "effective_bw_gbps": round(gdr_dec.effective_bw_gbps, 3),
                    "reason": gdr_dec.reason,
                }
            )
    return gdr_checks


def build_exercise1_report() -> dict[str, object]:
    """Run Exercise 1 path, P2P/SHM/ACS policy, GDR, and matrix checks."""
    pcie_phb = build_dual_socket_pcie_8gpu(
        name="pcie_gen5_phb_8gpu", cascaded_pxb=False
    )
    pcie_pxb = build_dual_socket_pcie_8gpu(name="pcie_gen5_pxb_8gpu", cascaded_pxb=True)
    hgx_h100 = build_hgx_h100_nvswitch_8gpu()

    phb_paths = compute_all_pairs_paths(pcie_phb)
    pxb_paths = compute_all_pairs_paths(pcie_pxb)
    hgx_paths = compute_all_pairs_paths(hgx_h100)

    return {
        "nccl_bw_constants_gbps": {
            "pcie_gen5_x16_effective_uni": PCIE_GEN5_X16_EFF_GBPS,
            "intel_srp_upi_effective_uni": INTEL_SRP_UPI_EFF_GBPS,
            "h100_sxm5_nvlink_18x_effective_uni": H100_SXM5_NVLINK_EFF_GBPS,
            "shm_bounce_efficiency_model": DEFAULT_SHM_EFFICIENCY,
        },
        "pair_decisions": _collect_pair_decisions(phb_paths, pxb_paths, hgx_paths),
        "gpu0_gdr_checks": _collect_gdr_checks(
            [
                ("pcie_gen5_phb_8gpu", pcie_phb),
                ("pcie_gen5_pxb_8gpu", pcie_pxb),
                ("hgx_h100_nvswitch_8gpu", hgx_h100),
            ]
        ),
        "matrices": {
            "pcie_gen5_phb_8gpu": render_nvidia_smi_topo_matrix(
                phb_paths, MATRIX_DEVICES
            ),
            "pcie_gen5_pxb_8gpu": render_nvidia_smi_topo_matrix(
                pxb_paths, MATRIX_DEVICES
            ),
            "hgx_h100_nvswitch_8gpu": render_nvidia_smi_topo_matrix(
                hgx_paths, MATRIX_DEVICES
            ),
        },
    }


def _collect_tp_placement_cases(
    pcie_phb: TopologyGraph,
    pcie_pxb: TopologyGraph,
    hgx_h100: TopologyGraph,
) -> list[dict[str, object]]:
    contiguous_single = [("GPU0", "GPU1", "GPU2", "GPU3")]
    strided_single = [("GPU0", "GPU4", "GPU1", "GPU5")]
    contiguous_dual = [
        ("GPU0", "GPU1", "GPU2", "GPU3"),
        ("GPU4", "GPU5", "GPU6", "GPU7"),
    ]
    strided_dual = [
        ("GPU0", "GPU4", "GPU1", "GPU5"),
        ("GPU2", "GPU6", "GPU3", "GPU7"),
    ]

    cases = [
        (
            "pcie_pxb_single_contiguous",
            pcie_pxb,
            contiguous_single,
            PathType.PXB,
            False,
            False,
        ),
        (
            "pcie_pxb_single_strided",
            pcie_pxb,
            strided_single,
            PathType.PXB,
            False,
            False,
        ),
        (
            "pcie_pxb_dual_contiguous",
            pcie_pxb,
            contiguous_dual,
            PathType.PXB,
            False,
            False,
        ),
        (
            "pcie_pxb_dual_strided",
            pcie_pxb,
            strided_dual,
            PathType.PXB,
            False,
            False,
        ),
        (
            "pcie_pxb_dual_contiguous_acs",
            pcie_pxb,
            contiguous_dual,
            PathType.PXB,
            False,
            True,
        ),
        (
            "pcie_phb_dual_contiguous_default",
            pcie_phb,
            contiguous_dual,
            PathType.PXB,
            False,
            False,
        ),
        (
            "pcie_phb_dual_contiguous_level_PHB",
            pcie_phb,
            contiguous_dual,
            PathType.PHB,
            False,
            False,
        ),
        (
            "pcie_phb_dual_contiguous_p2p_off",
            pcie_phb,
            contiguous_dual,
            PathType.PXB,
            True,
            False,
        ),
        (
            "pcie_phb_dual_strided_default",
            pcie_phb,
            strided_dual,
            PathType.PXB,
            False,
            False,
        ),
        (
            "hgx_h100_dual_contiguous",
            hgx_h100,
            contiguous_dual,
            PathType.PXB,
            False,
            False,
        ),
        (
            "hgx_h100_dual_strided",
            hgx_h100,
            strided_dual,
            PathType.PXB,
            False,
            False,
        ),
    ]

    results: list[dict[str, object]] = []
    for label, topo, groups, level, p2p_dis, acs in cases:
        rep = analyze_ring_allreduce_placement(
            topo.nodes,
            topo.adjacency,
            groups,
            message_bytes=MESSAGE_128_MIB,
            p2p_level=level,
            p2p_disable=p2p_dis,
            acs_enabled=acs,
        )
        results.append(
            {
                "case": label,
                "topology": topo.name,
                "tp_groups": [list(g) for g in rep.tp_groups],
                "message_mib": MESSAGE_128_MIB // MIB,
                "per_hop_mib": round(rep.per_hop_bytes / MIB, 3),
                "hop_transports": rep.hop_transports,
                "hop_path_types": rep.hop_path_types,
                "bottleneck_edge": list(rep.bottleneck_edge),
                "bottleneck_flows": rep.bottleneck_flows,
                "bottleneck_link_bw_gbps": round(rep.bottleneck_link_bw_gbps, 3),
                "effective_busbw_gbps": round(rep.effective_busbw_gbps, 3),
                "effective_algbw_gbps": round(rep.effective_algbw_gbps, 3),
                "allreduce_time_ms": round(rep.allreduce_time_ms, 4),
                "cross_upi_mib": round(rep.cross_upi_bytes / MIB, 3),
            }
        )
    return results


def _collect_nic_affinity_cases(
    pcie_phb: TopologyGraph, hgx_h100: TopologyGraph
) -> list[dict[str, object]]:
    rail_aligned = {f"GPU{i}": f"NIC{i}" for i in range(8)}
    cross_socket_misaligned = {f"GPU{i}": f"NIC{(i + 4) % 8}" for i in range(8)}
    nic_cases = [
        ("pcie_phb_rail_aligned", pcie_phb, rail_aligned, True),
        ("pcie_phb_cross_socket_misaligned", pcie_phb, cross_socket_misaligned, True),
        ("hgx_h100_rail_aligned", hgx_h100, rail_aligned, True),
        ("hgx_h100_misaligned_pxn_on", hgx_h100, cross_socket_misaligned, True),
        ("hgx_h100_misaligned_pxn_off", hgx_h100, cross_socket_misaligned, False),
    ]
    nic_results: list[dict[str, object]] = []
    for label, topo, mapping, pxn in nic_cases:
        nic_rep = analyze_gpu_nic_affinity(
            topo.nodes,
            topo.adjacency,
            mapping,
            egress_bytes_per_gpu=MESSAGE_128_MIB,
            gdr_level=PathType.PXB,
            pxn_enabled=pxn,
        )
        nic_results.append(
            {
                "case": label,
                "topology": topo.name,
                "pxn_enabled": pxn,
                "gdr_enabled_count": nic_rep.gdr_enabled_count,
                "pxn_relayed_count": nic_rep.pxn_relayed_count,
                "total_pairs": nic_rep.total_pairs,
                "bottleneck_edge": list(nic_rep.bottleneck_edge),
                "bottleneck_flows": nic_rep.bottleneck_flows,
                "per_gpu_min_bw_gbps": round(nic_rep.per_gpu_min_bw_gbps, 3),
                "aggregate_egress_bw_gbps": round(nic_rep.aggregate_egress_bw_gbps, 3),
                "cross_upi_mib": round(nic_rep.cross_upi_bytes / MIB, 3),
            }
        )
    return nic_results


def build_exercise2_report() -> dict[str, object]:
    """Run Exercise 2 TP=4 Ring AllReduce placement & GPU-NIC rail affinity sweeps."""
    pcie_phb = build_dual_socket_pcie_8gpu(
        name="pcie_gen5_phb_8gpu", cascaded_pxb=False
    )
    pcie_pxb = build_dual_socket_pcie_8gpu(name="pcie_gen5_pxb_8gpu", cascaded_pxb=True)
    hgx_h100 = build_hgx_h100_nvswitch_8gpu()

    return {
        "model_note": (
            "Analytical link-contention model built on NCCL v2.32.7-1 effective "
            "unidirectional link constants (PCIe Gen5 x16 = 48.0 GB/s, Intel SRP "
            "UPI = 22.0 GB/s, H100 SXM5 18x NVLink = 370.8 GB/s) plus an explicit "
            "0.75 SHM/host bounce-buffer efficiency factor; not live GPU benchmarks."
        ),
        "tp4_ring_allreduce_128mib": _collect_tp_placement_cases(
            pcie_phb, pcie_pxb, hgx_h100
        ),
        "gpu_nic_egress_128mib_per_gpu": _collect_nic_affinity_cases(
            pcie_phb, hgx_h100
        ),
    }


def _validate_output_target(output_dir: Path) -> Path:
    if output_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output-dir exists and is not a directory: {output_dir}")
    out_path = output_dir / "results.json"
    if out_path.is_symlink() or out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
    return out_path


def _atomic_exclusive_write(out_path: Path, payload: str) -> None:
    """Write ``payload`` to a sibling temp file, fsync, and hard-link atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=".results.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.link(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, compute verification report in memory, and save JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir
    out_path = _validate_output_target(output_dir)

    report: dict[str, object] = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "exercise1": build_exercise1_report(),
        "exercise2": build_exercise2_report(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_exclusive_write(out_path, payload)
    print(f"Saved {out_path} from actual CPU verification.")


if __name__ == "__main__":
    main()
