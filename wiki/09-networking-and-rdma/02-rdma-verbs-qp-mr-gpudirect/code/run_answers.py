#!/usr/bin/env python3
"""Run all numerical examples and CPU verifications for Section 09.02."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import answers


@dataclass(frozen=True)
class RunMetadata:
    generated_at_utc: str
    python_version: str
    platform: str
    device: str
    note: str


@dataclass(frozen=True)
class VerbsScenarioReport:
    nccl_gdr_payload_matched: bool
    nccl_gdr_imm_data_received: int | None
    nccl_gdr_sender_gpu_dma_bytes: int
    nccl_gdr_receiver_gpu_dma_bytes: int
    nccl_gdr_host_dma_bytes_total: int
    mr_cache_with_cache: answers.MrCacheStats
    mr_cache_without_cache_cost_us: float
    mr_cache_speedup_ratio: float
    wrong_rkey_status: str
    wrong_rkey_qp_state: str
    wrong_rkey_remote_untouched: bool
    oob_write_status: str
    unposted_rq_rnr_status: str
    unsignaled_sq_full_caught: bool


@dataclass(frozen=True)
class ExperimentReport:
    metadata: RunMetadata
    exercise1_verbs_simulator: VerbsScenarioReport
    exercise2_wire_framing_comparison: list[answers.WireFramingReport]
    exercise2_datapath_400g_sweep: list[answers.DataPathLedgerEntry]
    exercise2_datapath_link_speed_sweep_16m: list[answers.DataPathLedgerEntry]
    exercise2_multi_qp_4kib_no_split: list[answers.MultiQpTradeoffEntry]
    exercise2_multi_qp_4kib_split: list[answers.MultiQpTradeoffEntry]
    exercise2_multi_qp_4mib_no_split: list[answers.MultiQpTradeoffEntry]
    exercise2_multi_qp_4mib_split: list[answers.MultiQpTradeoffEntry]


@dataclass(frozen=True)
class _VerbsFixture:
    sim: answers.VerbsFabricSimulator
    pd0: int
    pd1: int
    cq0: int
    cq1: int
    mr0: answers.MemoryRegionHandle
    mr1: answers.MemoryRegionHandle
    payload: bytes
    mr_stats: answers.MrCacheStats


def _connect_rc_pair(
    sim: answers.VerbsFabricSimulator,
    *,
    pd0: int,
    pd1: int,
    cq0: int,
    cq1: int,
    max_send_wr: int = 8,
    max_recv_wr: int = 8,
) -> tuple[int, int]:
    qp0 = sim.create_qp(
        "node0", pd_id=pd0, send_cq_id=cq0, recv_cq_id=cq0, max_send_wr=max_send_wr
    )
    qp1 = sim.create_qp(
        "node1", pd_id=pd1, send_cq_id=cq1, recv_cq_id=cq1, max_recv_wr=max_recv_wr
    )
    for node, qp, peer, peer_qp in (
        ("node0", qp0, "node1", qp1),
        ("node1", qp1, "node0", qp0),
    ):
        sim.modify_qp_to_init(node, qp)
        sim.modify_qp_to_rtr(node, qp, peer_node_id=peer, peer_qp_num=peer_qp)
        sim.modify_qp_to_rts(node, qp, rnr_retry=7)
    return qp0, qp1


def _build_verbs_fixture() -> _VerbsFixture:
    sim = answers.VerbsFabricSimulator(
        page_size=4096, mr_miss_cost_us=45.0, mr_hit_cost_us=0.2
    )
    sim.add_node("node0")
    sim.add_node("node1")
    pd0 = sim.alloc_pd("node0")
    pd1 = sim.alloc_pd("node1")
    cq0 = sim.create_cq("node0")
    cq1 = sim.create_cq("node1")

    payload = b"GRADIENT_BUCKET_09_02:" + bytes(range(256)) * 15  # 3862 B
    sim.alloc_buffer(
        "node0",
        base_addr=0x1000_0000,
        size=16384,
        memory_kind=answers.MemoryKind.GPU_HBM_DMABUF,
        initial_data=payload,
    )
    sim.alloc_buffer(
        "node1",
        base_addr=0x2000_0000,
        size=16384,
        memory_kind=answers.MemoryKind.GPU_HBM_DMABUF,
    )

    rw_flags = (
        answers.AccessFlag.LOCAL_WRITE
        | answers.AccessFlag.REMOTE_WRITE
        | answers.AccessFlag.REMOTE_READ
        | answers.AccessFlag.RELAXED_ORDERING
    )
    # 1 cold registration + 99 sub-slice registrations hitting NCCL-style MR cache.
    mr0 = sim.reg_mr("node0", pd0, addr=0x1000_0000, length=16384, access=rw_flags)
    cached_handles = [
        sim.reg_mr(
            "node0",
            pd0,
            addr=0x1000_0000 + (step % 4) * 4096,
            length=4096,
            access=rw_flags,
        )
        for step in range(99)
    ]
    mr_stats = sim.mr_cache_stats("node0")
    for handle in cached_handles:
        sim.dereg_mr(handle)

    mr1 = sim.reg_mr("node1", pd1, addr=0x2000_0000, length=16384, access=rw_flags)
    return _VerbsFixture(
        sim=sim,
        pd0=pd0,
        pd1=pd1,
        cq0=cq0,
        cq1=cq1,
        mr0=mr0,
        mr1=mr1,
        payload=payload,
        mr_stats=mr_stats,
    )


def _run_gdr_happy_path(fx: _VerbsFixture) -> tuple[bool, int | None, int, int, int]:
    qp0, qp1 = _connect_rc_pair(fx.sim, pd0=fx.pd0, pd1=fx.pd1, cq0=fx.cq0, cq1=fx.cq1)
    # NCCL pattern: 0-byte Recv WR (sge=None) + RDMA_WRITE_WITH_IMM.
    fx.sim.post_recv("node1", qp1, answers.RecvWorkRequest(wr_id=7001, sge=None))
    fx.sim.post_send(
        "node0",
        qp0,
        answers.SendWorkRequest(
            wr_id=1001,
            opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
            sge=answers.ScatterGatherEntry(
                addr=0x1000_0000, length=len(fx.payload), lkey=fx.mr0.lkey
            ),
            signaled=True,
            remote_addr=0x2000_1000,
            rkey=fx.mr1.rkey,
            imm_data=len(fx.payload),
        ),
    )
    fx.sim.step_qp("node0", qp0)
    fx.sim.poll_cq("node0", fx.cq0)
    rx_cqes = fx.sim.poll_cq("node1", fx.cq1)
    rx_data = fx.sim.read_memory("node1", 0x2000_1000, len(fx.payload))
    host0, gpu0 = fx.sim.dma_counters("node0")
    host1, gpu1 = fx.sim.dma_counters("node1")
    imm = rx_cqes[0].imm_data if rx_cqes else None
    return (rx_data == fx.payload), imm, gpu0, gpu1, host0 + host1


def _run_verbs_failure_checks(
    fx: _VerbsFixture,
) -> tuple[str, str, bool, str, str, bool]:
    # Failure 1: Wrong rkey -> REM_ACCESS_ERR, remote untouched, QP -> ERR.
    sentinel = b"UNTOUCHED_SENTINEL"
    fx.sim.write_memory("node1", 0x2000_2000, sentinel)
    qp_bad_tx, qp_bad_rx = _connect_rc_pair(
        fx.sim, pd0=fx.pd0, pd1=fx.pd1, cq0=fx.cq0, cq1=fx.cq1
    )
    fx.sim.post_recv("node1", qp_bad_rx, answers.RecvWorkRequest(wr_id=7002, sge=None))
    fx.sim.post_send(
        "node0",
        qp_bad_tx,
        answers.SendWorkRequest(
            wr_id=1002,
            opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
            sge=answers.ScatterGatherEntry(
                addr=0x1000_0000, length=64, lkey=fx.mr0.lkey
            ),
            remote_addr=0x2000_2000,
            rkey=fx.mr1.rkey ^ 0xFFFF,
            imm_data=64,
        ),
    )
    fx.sim.step_qp("node0", qp_bad_tx)
    bad_rkey_cqe = fx.sim.poll_cq("node0", fx.cq0)[0]
    remote_untouched = (
        fx.sim.read_memory("node1", 0x2000_2000, len(sentinel)) == sentinel
    )

    # Failure 2: Out-of-bounds remote write -> REM_ACCESS_ERR.
    qp_oob_tx, _qp_oob_rx = _connect_rc_pair(
        fx.sim, pd0=fx.pd0, pd1=fx.pd1, cq0=fx.cq0, cq1=fx.cq1
    )
    fx.sim.post_send(
        "node0",
        qp_oob_tx,
        answers.SendWorkRequest(
            wr_id=1003,
            opcode=answers.WrOpcode.RDMA_WRITE,
            sge=answers.ScatterGatherEntry(
                addr=0x1000_0000, length=256, lkey=fx.mr0.lkey
            ),
            remote_addr=0x2000_3F80,
            rkey=fx.mr1.rkey,
        ),
    )
    fx.sim.step_qp("node0", qp_oob_tx)
    oob_cqe = fx.sim.poll_cq("node0", fx.cq0)[0]

    # Failure 3: RDMA_WRITE_WITH_IMM with unposted RQ -> RNR_RETRY_EXC_ERR.
    qp_rnr_tx, _qp_rnr_rx = _connect_rc_pair(
        fx.sim, pd0=fx.pd0, pd1=fx.pd1, cq0=fx.cq0, cq1=fx.cq1
    )
    fx.sim.post_send(
        "node0",
        qp_rnr_tx,
        answers.SendWorkRequest(
            wr_id=1004,
            opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
            sge=answers.ScatterGatherEntry(
                addr=0x1000_0000, length=64, lkey=fx.mr0.lkey
            ),
            remote_addr=0x2000_0000,
            rkey=fx.mr1.rkey,
            imm_data=64,
        ),
    )
    fx.sim.step_qp("node0", qp_rnr_tx)
    rnr_cqe = fx.sim.poll_cq("node0", fx.cq0)[0]

    # Failure 4: Unsignaled SQ exhaustion (matching NCCL p2p.cc:415-441).
    qp_sq, _qp_sq_rx = _connect_rc_pair(
        fx.sim, pd0=fx.pd0, pd1=fx.pd1, cq0=fx.cq0, cq1=fx.cq1, max_send_wr=2
    )
    for idx in range(2):
        fx.sim.post_send(
            "node0",
            qp_sq,
            answers.SendWorkRequest(
                wr_id=2000 + idx,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x1000_0000, length=64, lkey=fx.mr0.lkey
                ),
                signaled=False,
                remote_addr=0x2000_0000,
                rkey=fx.mr1.rkey,
            ),
        )
        fx.sim.step_qp("node0", qp_sq)
    sq_full_caught = False
    try:
        fx.sim.post_send(
            "node0",
            qp_sq,
            answers.SendWorkRequest(
                wr_id=2002,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x1000_0000, length=64, lkey=fx.mr0.lkey
                ),
                signaled=False,
                remote_addr=0x2000_0000,
                rkey=fx.mr1.rkey,
            ),
        )
    except answers.VerbsError:
        sq_full_caught = True

    return (
        bad_rkey_cqe.status.value,
        fx.sim.qp_state("node0", qp_bad_tx).value,
        remote_untouched,
        oob_cqe.status.value,
        rnr_cqe.status.value,
        sq_full_caught,
    )


def _run_exercise1_scenarios() -> VerbsScenarioReport:
    fx = _build_verbs_fixture()
    matched, imm, gpu0, gpu1, host_total = _run_gdr_happy_path(fx)
    without_cache_us = (fx.mr_stats.hits + fx.mr_stats.misses) * 45.0
    speedup = without_cache_us / fx.mr_stats.total_reg_cost_us
    (
        wrong_rkey_status,
        wrong_rkey_qp_state,
        remote_untouched,
        oob_status,
        rnr_status,
        sq_full_caught,
    ) = _run_verbs_failure_checks(fx)
    return VerbsScenarioReport(
        nccl_gdr_payload_matched=matched,
        nccl_gdr_imm_data_received=imm,
        nccl_gdr_sender_gpu_dma_bytes=gpu0,
        nccl_gdr_receiver_gpu_dma_bytes=gpu1,
        nccl_gdr_host_dma_bytes_total=host_total,
        mr_cache_with_cache=fx.mr_stats,
        mr_cache_without_cache_cost_us=round(without_cache_us, 4),
        mr_cache_speedup_ratio=round(speedup, 2),
        wrong_rkey_status=wrong_rkey_status,
        wrong_rkey_qp_state=wrong_rkey_qp_state,
        wrong_rkey_remote_untouched=remote_untouched,
        oob_write_status=oob_status,
        unposted_rq_rnr_status=rnr_status,
        unsignaled_sq_full_caught=sq_full_caught,
    )


def run_all_experiments() -> ExperimentReport:
    """Execute deterministic CPU simulations and analytical sweeps for 09.02."""
    ex1 = _run_exercise1_scenarios()

    framing_cases: list[answers.WireFramingReport] = []
    for msg_size in (4096, 16 * 1024 * 1024):
        for proto in (
            answers.WireProtocol.ROCEV2_IPV4,
            answers.WireProtocol.ROCEV2_IPV6,
            answers.WireProtocol.INFINIBAND_LOCAL,
        ):
            for mtu in (1024, 4096):
                framing_cases.append(
                    answers.compute_wire_framing(
                        msg_size,
                        protocol=proto,
                        pmtu_bytes=mtu,
                        link_gbps=400.0,
                    )
                )

    profile_400g = answers.HardwareProfile(link_gbps=400.0, pmtu_bytes=4096)
    msg_sizes = (
        4 * 1024,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1 * 1024 * 1024,
        4 * 1024 * 1024,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
    )
    paths = (
        answers.TransportPath.TCP_IP_SOCKET,
        answers.TransportPath.HOST_BOUNCE_RDMA,
        answers.TransportPath.GPUDIRECT_RDMA,
    )
    sweep_400g = [
        answers.evaluate_data_path(path, size, profile_400g)
        for size in msg_sizes
        for path in paths
    ]

    link_sweep_16m = [
        answers.evaluate_data_path(
            path,
            16 * 1024 * 1024,
            answers.HardwareProfile(link_gbps=link_gbps, pmtu_bytes=4096),
        )
        for link_gbps in (100.0, 200.0, 400.0)
        for path in paths
    ]

    qp_counts = (1, 2, 4, 8, 16, 32, 64)
    mqp_4k_nosplit = [
        answers.analyze_multi_qp_tradeoff(4096, q, split_data_on_qps=False)
        for q in qp_counts
    ]
    mqp_4k_split = [
        answers.analyze_multi_qp_tradeoff(4096, q, split_data_on_qps=True)
        for q in qp_counts
    ]
    mqp_4m_nosplit = [
        answers.analyze_multi_qp_tradeoff(4 * 1024 * 1024, q, split_data_on_qps=False)
        for q in qp_counts
    ]
    mqp_4m_split = [
        answers.analyze_multi_qp_tradeoff(4 * 1024 * 1024, q, split_data_on_qps=True)
        for q in qp_counts
    ]

    meta = RunMetadata(
        generated_at_utc=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        device="cpu-analytical-and-functional-sim",
        note=(
            "Ex1 verifies exact Verbs state/memory semantics; "
            "Ex2 values are analytical model estimates, not RNIC/GPU telemetry."
        ),
    )
    return ExperimentReport(
        metadata=meta,
        exercise1_verbs_simulator=ex1,
        exercise2_wire_framing_comparison=framing_cases,
        exercise2_datapath_400g_sweep=sweep_400g,
        exercise2_datapath_link_speed_sweep_16m=link_sweep_16m,
        exercise2_multi_qp_4kib_no_split=mqp_4k_nosplit,
        exercise2_multi_qp_4kib_split=mqp_4k_split,
        exercise2_multi_qp_4mib_no_split=mqp_4m_nosplit,
        exercise2_multi_qp_4mib_split=mqp_4m_split,
    )


def _json_default(obj: object) -> object:
    if isinstance(obj, Enum):
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_report_atomically(out_dir: Path, payload: str) -> Path:
    """Publish ``out_dir/results.json`` atomically via sibling temp file + os.link.

    Rejects path traversal (``..``), symlink directories/targets, and overwrites.
    """
    if ".." in out_dir.parts:
        raise ValueError(f"--output-dir must not contain '..': {out_dir}")
    if out_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--output-dir points to a non-directory path: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.is_symlink():
        raise ValueError(f"--output-dir became a symlink: {out_dir}")

    out_path = out_dir / "results.json"
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write to symlink target: {out_path}")

    tmp_name = f".results.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    tmp_path = out_dir / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o644)
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp_path, out_path)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
    return out_path


def _print_summary(report: ExperimentReport, out_path: Path) -> None:
    ex1 = report.exercise1_verbs_simulator
    print(f"Wrote Section 09.02 verification report to: {out_path}")
    print(
        f"[Ex1 Verbs GDR] payload_ok={ex1.nccl_gdr_payload_matched}, "
        f"imm={ex1.nccl_gdr_imm_data_received}, "
        f"gpu_dma=({ex1.nccl_gdr_sender_gpu_dma_bytes},"
        f"{ex1.nccl_gdr_receiver_gpu_dma_bytes})B, "
        f"host_dma={ex1.nccl_gdr_host_dma_bytes_total}B"
    )
    print(
        f"[Ex1 MR Cache] hits={ex1.mr_cache_with_cache.hits}, "
        f"misses={ex1.mr_cache_with_cache.misses}, "
        f"cost={ex1.mr_cache_with_cache.total_reg_cost_us:.2f}us vs "
        f"{ex1.mr_cache_without_cache_cost_us:.2f}us "
        f"({ex1.mr_cache_speedup_ratio:.2f}x)"
    )
    print(
        f"[Ex1 Failures] wrong_rkey={ex1.wrong_rkey_status} "
        f"(untouched={ex1.wrong_rkey_remote_untouched}, qp={ex1.wrong_rkey_qp_state}), "
        f"oob={ex1.oob_write_status}, rnr={ex1.unposted_rq_rnr_status}, "
        f"sq_full_caught={ex1.unsignaled_sq_full_caught}"
    )
    for row in report.exercise2_datapath_400g_sweep:
        if row.msg_bytes in (4096, 16 * 1024 * 1024):
            print(
                f"[Ex2 400G {row.msg_bytes // 1024}KiB {row.path.value}] "
                f"lat={row.estimated_latency_us:.2f}us, "
                f"goodput={row.estimated_goodput_gbps:.2f}Gbps "
                f"({row.estimated_goodput_gbytes_per_s:.2f}GB/s), "
                f"host_dram={row.host_dram_payload_bytes_end_to_end}B"
            )
    best_4m = max(
        report.exercise2_multi_qp_4mib_no_split,
        key=lambda r: r.effective_goodput_gbps,
    )
    worst_4m = report.exercise2_multi_qp_4mib_no_split[-1]
    print(
        f"[Ex2 Multi-QP 4MiB no-split] best qps={best_4m.qps_per_connection} "
        f"({best_4m.effective_goodput_gbps:.2f}Gbps, "
        f"miss={best_4m.qpc_cache_miss_rate:.2f}) vs "
        f"qps={worst_4m.qps_per_connection} "
        f"({worst_4m.effective_goodput_gbps:.2f}Gbps, "
        f"miss={worst_4m.qpc_cache_miss_rate:.2f})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Section 09.02 RDMA Verbs & GPUDirect RDMA CPU verification."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for atomic results.json (no symlinks/overwrite).",
    )
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir

    # Compute and serialize entirely in memory BEFORE touching the filesystem.
    report = run_all_experiments()
    payload = (
        json.dumps(
            asdict(report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n"
    )
    out_path = _write_report_atomically(out_dir, payload)
    _print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
