"""Reference implementations for Section 09.04 NCCL Topology & Tuning.

All algorithms and constants are anchored to:
- NVIDIA nccl-tests doc/PERFORMANCE.md (exact algbw / busbw conversion factors)
- NVIDIA NCCL v2.32.7-1 (commit 351f33fd087e0c4d0cfb99f1c61dc13da7996c28):
  - src/tuning/cost_model.cc (baseLatencies, hwLatencies, llMaxBws, parseList)
  - src/tuning/model.h (ncclTuningProtoBWFactor, nvlsEfficiency)
  - src/tuning/ring.cc, tree.cc, nvls.cc, tuning_general.cc
  - src/graph/search.cc, paths.cc; src/transport/net.cc; src/enqueue/enqueue.cc

Pure Python standard library; zero third-party dependencies.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from typing import Any, Final

from exercises import (
    Algorithm,
    CandidateCost,
    CeilingSource,
    ClusterCostSpec,
    CollectiveOp,
    CrossoverRegime,
    HardwareCeilingSpec,
    NcclBandwidthMetrics,
    ParsedNcclLog,
    PathType,
    Protocol,
    RemediationAction,
    RootCause,
    TriageDiagnosis,
)

# Protocol wire-payload efficiencies from NCCL v2.32.7-1 src/tuning/model.h:39-41.
PROTOCOL_PAYLOAD_EFFICIENCY: Final[dict[Protocol, float]] = {
    "LL": 0.5,  # 4B data + 4B inline flag per 8B slot
    "LL128": 120.0 / 128.0,  # 120B data + 8B flag per 128B NVLink line (93.75%)
    "Simple": 1.0,  # Full chunked payload with separate fence + tail sync
}

# Base launch latencies (us) from src/tuning/cost_model.cc:149-158.
BASE_LATENCIES_US: Final[dict[Algorithm, dict[Protocol, float]]] = {
    "Tree": {"LL": 6.8, "LL128": 14.0, "Simple": 8.4},
    "Ring": {"LL": 6.6, "LL128": 14.0, "Simple": 8.4},
    "NVLS_Tree": {"Simple": 0.0},
}

# Per-hop hardware latencies (us) from src/tuning/cost_model.cc:159-191.
HW_NVLINK_LATENCIES_US: Final[dict[Algorithm, dict[Protocol, float]]] = {
    "Tree": {"LL": 0.6, "LL128": 1.25, "Simple": 4.0},
    "Ring": {"LL": 0.6, "LL128": 1.9, "Simple": 3.4},
    "NVLS_Tree": {"Simple": 25.0},
}

HW_NET_LATENCIES_US: Final[dict[Algorithm, dict[Protocol, float]]] = {
    "Tree": {"LL": 5.0, "LL128": 8.5, "Simple": 14.0},
    "Ring": {"LL": 2.7, "LL128": 4.0, "Simple": 14.0},
    "NVLS_Tree": {"Simple": 20.9},
}

ALL_ALGORITHMS: Final[tuple[Algorithm, ...]] = ("Ring", "Tree", "NVLS_Tree")
ALL_PROTOCOLS: Final[tuple[Protocol, ...]] = ("LL", "LL128", "Simple")
ALL_COLLECTIVES: Final[tuple[CollectiveOp, ...]] = (
    "AllReduce",
    "AllGather",
    "ReduceScatter",
    "Broadcast",
    "AllToAll",
)

_PROTO_CANONICAL: Final[dict[str, Protocol]] = {p.upper(): p for p in ALL_PROTOCOLS}
_COLLECTIVE_PREFIXES: Final[frozenset[str]] = frozenset(
    {*(c.lower() for c in ALL_COLLECTIVES), "reduce"}
)

# Topology path distance ordering (src/include/graph.h:120-157, topo.cc:36).
PATH_ORDER: Final[dict[PathType, int]] = {
    "LOC": 0,
    "NVL": 1,
    "NVB": 2,
    "C2C": 3,
    "PIX": 4,
    "PXB": 5,
    "P2C": 6,
    "PXN": 7,
    "PHB": 8,
    "SYS": 9,
    "NET": 10,
    "DIS": 11,
}

_PATH_LOOKUP: Final[dict[str, PathType]] = {k: k for k in PATH_ORDER}

# Regex patterns anchored to NCCL v2.32.7-1 INFO log statements.
# Support network plugin names containing spaces (e.g., "AWS Libfabric").
_USING_NET_RE = re.compile(r"NCCL INFO Using network\s+([^\r\n]+?)\s*$")
_NET_CHANNEL_RE = re.compile(
    r"Channel\s+\d+/\d+\s*:.*via\s+NET/([^/\r\n]+)/\d+(?:\(\d+\))?(/GDRDMA)?"
)
_GRAPH_LINE_RE = re.compile(
    r"Pattern\s+\d+,\s*crossNic\s+\d+,\s*nChannels\s+(\d+),\s*"
    r"bw\s+([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?),\s*"
    r"type\s+([A-Z0-9]+)/([A-Z0-9]+)"
)
_ENV_SET_RE = re.compile(r"(NCCL_[A-Z0-9_]+)\s+set by environment to\s+(\S+)")
_BEST_TUNING_RE = re.compile(
    r"Best tuning,\s*algorithm,\s*([A-Za-z0-9_]+),\s*protocol,\s*([A-Za-z0-9_]+)"
)

_LARGE_MESSAGE_PROTO_THRESHOLD_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB

_STATIC_REMEDIATIONS: Final[dict[RootCause, tuple[RemediationAction, ...]]] = {
    "SOCKET_FALLBACK": (
        RemediationAction(
            priority=1,
            action="恢复 RDMA/IB 传输并排查为何回退到 NET/Socket",
            command_or_env=(
                "unset NCCL_IB_DISABLE; ibv_devinfo -v; "
                "NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET"
            ),
            rationale=(
                "日志出现 NET/Socket，跨机流量走了内核 TCP/IP 与主机拷贝，"
                "带宽通常跌至线速的 3%-15%。需检查 NCCL_IB_DISABLE、"
                "容器 /dev/infiniband 挂载与 rdma-core 库。"
            ),
        ),
        RemediationAction(
            priority=2,
            action="显式绑定高速 RDMA HCA 与 RoCE GID 索引",
            command_or_env="NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,... NCCL_IB_GID_INDEX=3",
            rationale=("避免 NCCL 误选管理网口或错误 GID 导致建链失败后回退 Socket。"),
        ),
    ),
    "GDR_DISABLED": (
        RemediationAction(
            priority=1,
            action="开启 GPUDirect RDMA（消除 Host DRAM 二次拷贝）",
            command_or_env=(
                "lsmod | grep nvidia_peermem; "
                "unset NCCL_NET_GDR_LEVEL (或显式设为 PXB/PIX)"
            ),
            rationale=(
                "IB 通道未显示 /GDRDMA，NIC 无法直接 DMA 读写显存，"
                "数据必须经 PCIe 拷入 Host DRAM 再发送。"
                "需检查 nvidia-peermem / dma-buf 内核支持及 PCIe ACS 状态。"
            ),
        ),
        RemediationAction(
            priority=2,
            action="用 NCCL_DEBUG_SUBSYS=NET,GRAPH 核实所有通道出现 /GDRDMA",
            command_or_env=(
                "NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET all_reduce_perf"
            ),
            rationale=(
                "确认所有 send/receive 通道均切换为 via NET/IB/<dev>/GDRDMA 后重测。"
            ),
        ),
    ),
    "INTRA_NODE_NVLINK_DEGRADATION": (
        RemediationAction(
            priority=1,
            action="检查机内 NVLink 链路状态、误码与 GPU 降频限流",
            command_or_env=(
                "nvidia-smi nvlink -s; nvidia-smi nvlink -e; "
                "nvidia-smi -q -d PERFORMANCE,POWER,TEMPERATURE"
            ),
            rationale=(
                "单机场景下 NCCL 日志无配置异常，但实测 busbw 显著低于机内 "
                "NVLink 天花板，优先排查 NVLink 掉线／CRC 重传误码、NVSwitch "
                "Fabric Manager 状态以及 GPU 过温／功耗降频。"
            ),
        ),
        RemediationAction(
            priority=2,
            action="确认未静默退化到 PCIe/SHM 并排查机内并发资源争抢",
            command_or_env=(
                "nvidia-smi topo -m; unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE"
            ),
            rationale=(
                "核对 P2P 通道确实经由 NVLink 通信，并排除同机其他进程抢占 "
                "NVLink 带宽、SM 或跨 NUMA PCIe 通道。"
            ),
        ),
    ),
    "EXTERNAL_FABRIC_CONGESTION": (
        RemediationAction(
            priority=1,
            action="转向底层 RoCEv2/IB 网络排查 PFC、ECN 与 ECMP 极化",
            command_or_env=(
                "ethtool -S <iface> | grep -E 'pause|ecn|cnp|drop'; mlxlink -d <dev>"
            ),
            rationale=(
                "NCCL 传输、GDRDMA、拓扑亲和、通道数与协议均正常，"
                "但实测 busbw 仍显著低于 NIC 线速，瓶颈在交换机拥塞控制"
                "（PFC 暂停帧、ECN/CNP 标记、丢包重传或 ECMP 碰撞，"
                "见第 09.03 节）。"
            ),
        ),
        RemediationAction(
            priority=2,
            action="用双机点对点二分法隔离慢节点或慢交换机上联口",
            command_or_env="同 Leaf 两机 -> 跨 Spine 两机逐对运行 all_reduce_perf",
            rationale="先排除单卡/光模块误码降速，再排查跨 Spine 均衡与流控水线。",
        ),
    ),
    "HEALTHY_NEAR_LINE_RATE": (
        RemediationAction(
            priority=1,
            action="维持当前健康配置并固化基线档案",
            command_or_env=(
                "记录当前 NCCL 版本、nccl-tests 曲线与 NCCL_TOPO_DUMP_FILE 作为基线"
            ),
            rationale="传输、GDRDMA、拓扑亲和、通道数与实测利用率均处于健康线速区间。",
        ),
    ),
}

_G_PIX = (
    "Pattern 4, crossNic 0, nChannels 16, bw 40.000000/25.000000, "
    "type NVL/PIX, sameChannels 1"
)
_G_SYS = (
    "Pattern 4, crossNic 0, nChannels 16, bw 40.000000/12.000000, "
    "type NVL/SYS, sameChannels 1"
)
_G_SOCK = (
    "Pattern 4, crossNic 0, nChannels 8, bw 40.000000/1.200000, "
    "type NVL/SYS, sameChannels 1"
)
_G_CH2 = (
    "Pattern 4, crossNic 0, nChannels 2, bw 40.000000/25.000000, "
    "type NVL/PIX, sameChannels 1"
)
_CH_GDR = "Channel 00/0 : 0[0] -> 8[0] [send] via NET/IB/0/GDRDMA"
_CH_NOGDR_S = "Channel 00/0 : 0[0] -> 8[0] [send] via NET/IB/0"
_CH_NOGDR_R = "Channel 00/0 : 8[0] -> 0[0] [receive] via NET/IB/0"
_CH_SOCK = "Channel 00/0 : 0[0] -> 8[0] [send] via NET/Socket/0"

_EXERCISE2_SCENARIOS: Final[tuple[tuple[str, CollectiveOp, str, float], ...]] = (
    (
        "socket_fallback",
        "AllReduce",
        "\n".join(
            [
                "host0:1001 [0] NCCL INFO NCCL_IB_DISABLE set by environment to 1.",
                "host0:1001 [0] NCCL INFO Using network Socket",
                f"host0:1001 [0] NCCL INFO {_G_SOCK}",
                f"host0:1001 [0] NCCL INFO {_CH_SOCK}",
                "host0:1001 [0] NCCL INFO Best tuning, algorithm, Ring, "
                "protocol, Simple",
            ]
        ),
        12.4,
    ),
    (
        "gdr_disabled",
        "AllReduce",
        "\n".join(
            [
                "host0:1002 [0] NCCL INFO Using network IB",
                "host0:1002 [0] NCCL INFO NCCL_NET_GDR_LEVEL set by environment to LOC",
                f"host0:1002 [0] NCCL INFO {_G_PIX}",
                f"host0:1002 [0] NCCL INFO {_CH_NOGDR_S}",
                f"host0:1002 [0] NCCL INFO {_CH_NOGDR_R}",
                "host0:1002 [0] NCCL INFO Best tuning, algorithm, NVLSTree, "
                "protocol, Simple",
            ]
        ),
        135.0,
    ),
    (
        "pxb_sys_mismatch",
        "AllReduce",
        "\n".join(
            [
                "host0:1003 [0] NCCL INFO Using network IB",
                f"host0:1003 [0] NCCL INFO {_G_SYS}",
                "host0:1003 [0] NCCL INFO Channel 00/0 : 0[0] -> 8[0] [send] "
                "via NET/IB/3",
                "host0:1003 [0] NCCL INFO Best tuning, algorithm, Tree, "
                "protocol, Simple",
            ]
        ),
        152.0,
    ),
    (
        "proto_override_mismatch",
        "AllReduce",
        "\n".join(
            [
                "host0:1004 [0] NCCL INFO Using network IB",
                "host0:1004 [0] NCCL INFO NCCL_PROTO set by environment to LL",
                f"host0:1004 [0] NCCL INFO {_G_PIX}",
                f"host0:1004 [0] NCCL INFO {_CH_GDR}",
                "host0:1004 [0] NCCL INFO Best tuning, algorithm, Tree, protocol, LL",
            ]
        ),
        34.0,
    ),
    (
        "under_channelled",
        "AllReduce",
        "\n".join(
            [
                "host0:1005 [0] NCCL INFO Using network IB",
                "host0:1005 [0] NCCL INFO NCCL_MAX_NCHANNELS set by environment to 2.",
                f"host0:1005 [0] NCCL INFO {_G_CH2}",
                f"host0:1005 [0] NCCL INFO {_CH_GDR}",
                "host0:1005 [0] NCCL INFO Best tuning, algorithm, Ring, "
                "protocol, Simple",
            ]
        ),
        92.0,
    ),
    (
        "external_fabric_congestion",
        "AllReduce",
        "\n".join(
            [
                "host0:1006 [0] NCCL INFO Using network IB",
                f"host0:1006 [0] NCCL INFO {_G_PIX}",
                f"host0:1006 [0] NCCL INFO {_CH_GDR}",
                "host0:1006 [0] NCCL INFO Best tuning, algorithm, NVLSTree, "
                "protocol, Simple",
            ]
        ),
        210.0,
    ),
    (
        "healthy_allreduce_near_line_rate",
        "AllReduce",
        "\n".join(
            [
                "host0:1007 [0] NCCL INFO Using network IB",
                f"host0:1007 [0] NCCL INFO {_G_PIX}",
                f"host0:1007 [0] NCCL INFO {_CH_GDR}",
                "host0:1007 [0] NCCL INFO Best tuning, algorithm, NVLSTree, "
                "protocol, Simple",
            ]
        ),
        364.0,
    ),
    (
        "healthy_alltoall_per_gpu_nic_ceiling",
        "AllToAll",
        "\n".join(
            [
                "host0:1008 [0] NCCL INFO Using network IB",
                f"host0:1008 [0] NCCL INFO {_G_PIX}",
                f"host0:1008 [0] NCCL INFO {_CH_GDR}",
                "host0:1008 [0] NCCL INFO Best tuning, algorithm, Ring, "
                "protocol, Simple",
            ]
        ),
        44.5,
    ),
)


def _validate_positive_finite(value: float, name: str) -> None:
    """Reject non-finite or non-positive floating-point inputs."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _validate_collective(collective: CollectiveOp) -> None:
    """Validate collective name at runtime."""
    if collective not in ALL_COLLECTIVES:
        raise ValueError(f"Unsupported collective operation: {collective!r}")


def _validate_algorithm(algorithm: Algorithm) -> None:
    """Validate algorithm name at runtime."""
    if algorithm not in ALL_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}")


def _validate_protocol(protocol: Protocol) -> None:
    """Validate protocol name at runtime."""
    if protocol not in PROTOCOL_PAYLOAD_EFFICIENCY:
        raise ValueError(f"Unsupported protocol: {protocol!r}")


def _validate_cluster(cluster: ClusterCostSpec) -> int:
    """Validate cluster geometry and parameters, returning n_nodes."""
    if cluster.n_ranks < 2:
        raise ValueError(f"n_ranks must be >= 2, got {cluster.n_ranks}")
    if cluster.gpus_per_node < 1:
        raise ValueError(f"gpus_per_node must be >= 1, got {cluster.gpus_per_node}")
    if cluster.n_ranks % cluster.gpus_per_node != 0:
        raise ValueError(
            f"n_ranks ({cluster.n_ranks}) must be divisible by "
            f"gpus_per_node ({cluster.gpus_per_node})"
        )
    _validate_positive_finite(
        cluster.intra_nvlink_busbw_gbps, "intra_nvlink_busbw_gbps"
    )
    _validate_positive_finite(
        cluster.inter_node_agg_nic_busbw_gbps, "inter_node_agg_nic_busbw_gbps"
    )
    _validate_positive_finite(cluster.per_gpu_nic_busbw_gbps, "per_gpu_nic_busbw_gbps")
    _validate_positive_finite(cluster.ll_max_bw_intra_gbps, "ll_max_bw_intra_gbps")
    _validate_positive_finite(cluster.ll_max_bw_inter_gbps, "ll_max_bw_inter_gbps")
    if not math.isfinite(cluster.net_overhead_us) or cluster.net_overhead_us < 0.0:
        raise ValueError(
            f"net_overhead_us must be finite and >= 0, got {cluster.net_overhead_us!r}"
        )
    if not (0.0 < cluster.tree_bw_efficiency <= 1.0):
        raise ValueError(
            f"tree_bw_efficiency must be in (0, 1], got {cluster.tree_bw_efficiency!r}"
        )
    if not (0.0 < cluster.nvls_efficiency <= 1.0):
        raise ValueError(
            f"nvls_efficiency must be in (0, 1], got {cluster.nvls_efficiency!r}"
        )
    if not math.isfinite(cluster.ring_simple_plateau_factor) or (
        cluster.ring_simple_plateau_factor < 1.0
    ):
        raise ValueError(
            "ring_simple_plateau_factor must be finite and >= 1.0, "
            f"got {cluster.ring_simple_plateau_factor!r}"
        )
    return cluster.n_ranks // cluster.gpus_per_node


def _validate_hardware_spec(hardware: HardwareCeilingSpec) -> None:
    """Validate HardwareCeilingSpec fields including expected_inter_path."""
    if hardware.n_nodes < 1:
        raise ValueError(f"hardware.n_nodes must be >= 1, got {hardware.n_nodes}")
    if hardware.gpus_per_node < 1:
        raise ValueError(
            f"hardware.gpus_per_node must be >= 1, got {hardware.gpus_per_node}"
        )
    _validate_positive_finite(
        hardware.intra_nvlink_busbw_gbps, "intra_nvlink_busbw_gbps"
    )
    _validate_positive_finite(
        hardware.node_aggregate_nic_busbw_gbps, "node_aggregate_nic_busbw_gbps"
    )
    _validate_positive_finite(hardware.per_gpu_nic_busbw_gbps, "per_gpu_nic_busbw_gbps")
    if hardware.expected_min_channels < 1:
        raise ValueError(
            f"expected_min_channels must be >= 1, got {hardware.expected_min_channels}"
        )
    if hardware.expected_inter_path not in PATH_ORDER:
        raise ValueError(
            f"Unsupported expected_inter_path: {hardware.expected_inter_path!r}"
        )
    if not (0.0 < hardware.healthy_utilization_threshold <= 1.0):
        raise ValueError(
            "healthy_utilization_threshold must be in (0, 1], "
            f"got {hardware.healthy_utilization_threshold!r}"
        )


def _resolve_ceiling(
    collective: CollectiveOp,
    n_nodes: int,
    *,
    intra_nvlink_gbps: float,
    node_agg_nic_gbps: float,
    per_gpu_nic_gbps: float,
) -> tuple[float, CeilingSource]:
    """Resolve the physical busbw ceiling (GB/s) and its source for a collective.

    - Single-node (n_nodes == 1): bounded by per-GPU intra-node NVLink.
    - Multi-node AllToAll: every GPU sends a distinct tensor across the fabric,
      so each GPU is bounded by its own NIC (per_gpu_nic_gbps).
    - Multi-node AllReduce/AllGather/ReduceScatter/Broadcast: intra-node ranks
      share one collective tensor striped across all NICs on the node, bounded
      by min(intra_nvlink_gbps, node_agg_nic_gbps) (matching NCCL
      busBw = bwInter * nChannels in src/tuning/ring.cc:38).
    """
    if n_nodes == 1:
        return intra_nvlink_gbps, "INTRA_NVLINK"
    if collective == "AllToAll":
        return min(intra_nvlink_gbps, per_gpu_nic_gbps), "INTER_NIC_PER_GPU"
    return min(intra_nvlink_gbps, node_agg_nic_gbps), "INTER_NIC_NODE_AGGREGATE"


def _log2_floor(n: int) -> int:
    """Exact integer floor(log2(n)) matching NCCL log2i() for n >= 1."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return n.bit_length() - 1


def busbw_correction_factor(collective: CollectiveOp, n_ranks: int) -> float:
    """Return the exact nccl-tests busbw/algbw correction factor."""
    _validate_collective(collective)
    if n_ranks < 1:
        raise ValueError(f"n_ranks must be >= 1, got {n_ranks}")
    if collective == "AllReduce":
        return 2.0 * (n_ranks - 1) / n_ranks
    if collective in ("AllGather", "ReduceScatter", "AllToAll"):
        return (n_ranks - 1) / n_ranks
    return 1.0


def compute_nccl_bandwidth_metrics(
    collective: CollectiveOp,
    size_bytes: int,
    time_us: float,
    n_ranks: int,
) -> NcclBandwidthMetrics:
    """Compute exact algbw and busbw (decimal GB/s) from size and latency.

    Dimensional check:
        algbw (GB/s) = (size_bytes / 1e9) / (time_us / 1e6)
                     = size_bytes / (1000.0 * time_us).
    """
    if size_bytes <= 0:
        raise ValueError(f"size_bytes must be > 0, got {size_bytes}")
    _validate_positive_finite(time_us, "time_us")
    if n_ranks < 2:
        raise ValueError(f"n_ranks must be >= 2 for collective metrics, got {n_ranks}")

    factor = busbw_correction_factor(collective, n_ranks)
    algbw_gbps = size_bytes / (1000.0 * time_us)
    busbw_gbps = algbw_gbps * factor
    return NcclBandwidthMetrics(
        collective=collective,
        n_ranks=n_ranks,
        size_bytes=size_bytes,
        time_us=time_us,
        correction_factor=factor,
        algbw_gbps=algbw_gbps,
        busbw_gbps=busbw_gbps,
    )


def _ring_linear_params(
    collective: CollectiveOp,
    protocol: Protocol,
    cluster: ClusterCostSpec,
    n_nodes: int,
    base_busbw: float,
) -> tuple[float, float]:
    """Compute (latency_us, effective_busbw_gbps) for Ring.

    Separates bandwidth step count from hop count so Broadcast has at most
    (n_ranks - 1) propagation hops and zero intra-node hops when gpus_per_node == 1
    (mirroring src/tuning/ring.cc:66-88 without phantom intra-node steps).
    """
    n_ranks = cluster.n_ranks
    if collective == "AllReduce":
        n_hops = 2 * (n_ranks - 1)
        n_inter_hops = 0 if n_nodes == 1 else 2 * (n_nodes - 1)
    else:
        n_hops = n_ranks - 1
        n_inter_hops = 0 if n_nodes == 1 else n_nodes - 1
    n_intra_hops = max(0, n_hops - n_inter_hops)

    eff_busbw = base_busbw * PROTOCOL_PAYLOAD_EFFICIENCY[protocol]
    if protocol == "LL":
        ll_cap = (
            cluster.ll_max_bw_intra_gbps
            if n_nodes == 1
            else cluster.ll_max_bw_inter_gbps
        )
        eff_busbw = min(eff_busbw, ll_cap)

    intra_lat = HW_NVLINK_LATENCIES_US["Ring"][protocol]
    inter_lat = intra_lat if n_nodes == 1 else HW_NET_LATENCIES_US["Ring"][protocol]
    if n_nodes > 1:
        net_oh = cluster.net_overhead_us * (3.0 if protocol == "Simple" else 1.0)
        intra_lat = max(intra_lat, net_oh)

    lat = (
        BASE_LATENCIES_US["Ring"][protocol]
        + n_intra_hops * intra_lat
        + n_inter_hops * inter_lat
    )
    if protocol == "Simple" and n_nodes > 1 and collective == "AllReduce":
        lat *= cluster.ring_simple_plateau_factor
    return lat, eff_busbw


def _tree_linear_params(
    protocol: Protocol,
    cluster: ClusterCostSpec,
    n_nodes: int,
    base_busbw: float,
) -> tuple[float, float]:
    """Compute (latency_us, effective_busbw_gbps) for Double Binary Tree AllReduce.

    Pedagogical simplification vs NCCL v2.32.7-1 src/tuning/tree.cc:34-44:
    - Uses exact nccl-tests algbw conversion eff_busbw / (2*(n-1)/n) downstream
      (whereas tree.cc:44 approximates n / (2*(n-1)) as 0.5).
    - Applies uniform protocol payload efficiency (0.5 / 120/128 / 1.0) times
      tree_bw_efficiency (0.92), omitting tree.cc's empirical 1/3.8 LL factor,
      single-node 7/9 LL128 factor, and log-bucketed treeCorrectionFactor.
    """
    eff_busbw = (
        base_busbw * cluster.tree_bw_efficiency * PROTOCOL_PAYLOAD_EFFICIENCY[protocol]
    )
    if protocol == "LL":
        ll_cap = (
            cluster.ll_max_bw_intra_gbps
            if n_nodes == 1
            else cluster.ll_max_bw_inter_gbps
        )
        eff_busbw = min(eff_busbw, ll_cap)

    intra_lat = HW_NVLINK_LATENCIES_US["Tree"][protocol]
    inter_lat = intra_lat if n_nodes == 1 else HW_NET_LATENCIES_US["Tree"][protocol]
    lat = BASE_LATENCIES_US["Tree"][protocol] + 2.0 * (
        (cluster.gpus_per_node - 1) * intra_lat + _log2_floor(n_nodes) * inter_lat
    )
    return lat, eff_busbw


def _nvls_tree_linear_params(
    cluster: ClusterCostSpec,
    n_nodes: int,
) -> tuple[float, float]:
    """Compute (latency_us, effective_busbw_gbps) for multi-node NVLS_Tree AllReduce."""
    intra_nvls_busbw = cluster.intra_nvlink_busbw_gbps * cluster.nvls_efficiency * 2.0
    eff_busbw = min(intra_nvls_busbw, cluster.inter_node_agg_nic_busbw_gbps)
    intra_lat = HW_NVLINK_LATENCIES_US["NVLS_Tree"]["Simple"]
    inter_lat = HW_NET_LATENCIES_US["NVLS_Tree"]["Simple"]
    lat = (
        BASE_LATENCIES_US["NVLS_Tree"]["Simple"]
        + intra_lat
        + 2.0 * _log2_floor(n_nodes) * inter_lat
    )
    return lat, eff_busbw


def _candidate_linear_params(
    collective: CollectiveOp,
    algorithm: Algorithm,
    protocol: Protocol,
    cluster: ClusterCostSpec,
) -> tuple[float, float, float] | None:
    """Return (latency_us, eff_busbw_gbps, eff_algbw_gbps) or None if illegal."""
    _validate_collective(collective)
    _validate_algorithm(algorithm)
    _validate_protocol(protocol)
    n_nodes = _validate_cluster(cluster)

    if protocol == "LL128" and not cluster.ll128_supported:
        return None
    if algorithm == "Tree" and collective != "AllReduce":
        return None
    if algorithm == "NVLS_Tree" and (
        collective != "AllReduce"
        or protocol != "Simple"
        or n_nodes <= 1
        or not cluster.nvls_supported
    ):
        return None

    factor = busbw_correction_factor(collective, cluster.n_ranks)
    base_busbw, _source = _resolve_ceiling(
        collective,
        n_nodes,
        intra_nvlink_gbps=cluster.intra_nvlink_busbw_gbps,
        node_agg_nic_gbps=cluster.inter_node_agg_nic_busbw_gbps,
        per_gpu_nic_gbps=cluster.per_gpu_nic_busbw_gbps,
    )

    if algorithm == "Ring":
        lat, eff_busbw = _ring_linear_params(
            collective, protocol, cluster, n_nodes, base_busbw
        )
    elif algorithm == "Tree":
        lat, eff_busbw = _tree_linear_params(protocol, cluster, n_nodes, base_busbw)
    elif algorithm == "NVLS_Tree":
        lat, eff_busbw = _nvls_tree_linear_params(cluster, n_nodes)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}")

    eff_algbw = eff_busbw / factor
    return lat, eff_busbw, eff_algbw


def estimate_candidate_cost(
    collective: CollectiveOp,
    algorithm: Algorithm,
    protocol: Protocol,
    size_bytes: int,
    cluster: ClusterCostSpec,
) -> CandidateCost | None:
    """Estimate latency, effective bandwidth, and total time (us) for a pair."""
    if size_bytes <= 0:
        raise ValueError(f"size_bytes must be > 0, got {size_bytes}")
    params = _candidate_linear_params(collective, algorithm, protocol, cluster)
    if params is None:
        return None
    lat_us, eff_busbw, eff_algbw = params
    # Matches src/tuning/tuning_general.cc:71: time = lat + nBytes / (1000 * bw)
    time_us = lat_us + size_bytes / (1000.0 * eff_algbw)
    return CandidateCost(
        algorithm=algorithm,
        protocol=protocol,
        latency_us=lat_us,
        effective_busbw_gbps=eff_busbw,
        effective_algbw_gbps=eff_algbw,
        time_us=time_us,
    )


def select_best_algo_proto(
    collective: CollectiveOp,
    size_bytes: int,
    cluster: ClusterCostSpec,
) -> tuple[CandidateCost, tuple[CandidateCost, ...]]:
    """Evaluate legal (algo, proto) pairs and return (winner, sorted_candidates)."""
    candidates: list[CandidateCost] = []
    for algo in ALL_ALGORITHMS:
        for proto in ALL_PROTOCOLS:
            est = estimate_candidate_cost(collective, algo, proto, size_bytes, cluster)
            if est is not None:
                candidates.append(est)
    if not candidates:
        raise ValueError(
            f"No legal (algorithm, protocol) candidate for collective={collective!r}"
        )
    ranked = tuple(
        sorted(
            candidates,
            key=lambda c: (c.time_us, c.latency_us, c.algorithm, c.protocol),
        )
    )
    return ranked[0], ranked


def find_allreduce_crossovers(cluster: ClusterCostSpec) -> tuple[CrossoverRegime, ...]:
    """Compute exact analytical message-size crossover regimes for AllReduce.

    Each legal candidate defines a line T_i(S) = L_i + m_i * S where
    m_i = 1 / (1000 * eff_algbw_i) (us per byte). We compute the exact lower
    envelope over S in [0, +inf) via monotone hull pruning.
    """
    lines: list[tuple[float, float, Algorithm, Protocol]] = []
    for algo in ALL_ALGORITHMS:
        for proto in ALL_PROTOCOLS:
            params = _candidate_linear_params("AllReduce", algo, proto, cluster)
            if params is None:
                continue
            lat_us, _busbw, eff_algbw = params
            slope = 1.0 / (1000.0 * eff_algbw)
            lines.append((slope, lat_us, algo, proto))

    if not lines:
        raise ValueError("No legal AllReduce candidates for cluster")

    lines.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    deduped: list[tuple[float, float, Algorithm, Protocol]] = []
    for slope, lat, algo, proto in lines:
        if deduped and math.isclose(deduped[-1][0], slope, rel_tol=1e-12, abs_tol=0.0):
            _prev_slope, prev_lat, prev_algo, prev_proto = deduped[-1]
            if (lat, algo, proto) < (prev_lat, prev_algo, prev_proto):
                deduped[-1] = (slope, lat, algo, proto)
            continue
        deduped.append((slope, lat, algo, proto))

    hull: list[tuple[float, float, float, Algorithm, Protocol]] = []
    for slope, lat, algo, proto in deduped:
        while hull:
            prev_start, prev_slope, prev_lat, _pa, _pp = hull[-1]
            cross = (lat - prev_lat) / (prev_slope - slope)
            if cross <= prev_start:
                hull.pop()
            else:
                hull.append((cross, slope, lat, algo, proto))
                break
        else:
            hull.append((0.0, slope, lat, algo, proto))

    return tuple(
        CrossoverRegime(
            algorithm=algo,
            protocol=proto,
            start_bytes=start_b,
            end_bytes=hull[idx + 1][0] if idx + 1 < len(hull) else None,
        )
        for idx, (start_b, _slope, _lat, algo, proto) in enumerate(hull)
    )


def _worst_path(
    current: PathType | None, candidate: PathType | None
) -> PathType | None:
    """Keep the more distant (higher-cost) topology path, upgrading from None."""
    if candidate is None:
        return current
    if current is None or PATH_ORDER[candidate] > PATH_ORDER[current]:
        return candidate
    return current


def parse_nccl_debug_log(log_text: str) -> ParsedNcclLog:
    """Parse NCCL_DEBUG=INFO init/graph/net/tuning lines into structured fields."""
    network_plugin = "UNKNOWN"
    gdr_channels = 0
    non_gdr_channels = 0
    socket_channels = 0
    graph_n_channels: int | None = None
    graph_type_intra: PathType | None = None
    graph_type_inter: PathType | None = None
    graph_bw_intra: float | None = None
    graph_bw_inter: float | None = None
    selected_algo: str | None = None
    selected_proto: str | None = None
    env_map: dict[str, str] = {}

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_net = _USING_NET_RE.search(line)
        if m_net:
            network_plugin = m_net.group(1)

        m_ch = _NET_CHANNEL_RE.search(line)
        if m_ch:
            transport = m_ch.group(1).strip()
            has_gdr = m_ch.group(2) is not None
            if transport.lower() == "socket":
                socket_channels += 1
            elif has_gdr:
                gdr_channels += 1
            else:
                non_gdr_channels += 1

        m_graph = _GRAPH_LINE_RE.search(line)
        if m_graph:
            n_ch = int(m_graph.group(1))
            if n_ch > 0:
                bw_intra = float(m_graph.group(2))
                bw_inter = float(m_graph.group(3))
                t_intra = _PATH_LOOKUP.get(m_graph.group(4))
                t_inter = _PATH_LOOKUP.get(m_graph.group(5))
                graph_n_channels = (
                    n_ch if graph_n_channels is None else min(graph_n_channels, n_ch)
                )
                graph_bw_intra = (
                    bw_intra
                    if graph_bw_intra is None
                    else min(graph_bw_intra, bw_intra)
                )
                graph_bw_inter = (
                    bw_inter
                    if graph_bw_inter is None
                    else min(graph_bw_inter, bw_inter)
                )
                graph_type_intra = _worst_path(graph_type_intra, t_intra)
                graph_type_inter = _worst_path(graph_type_inter, t_inter)

        m_env = _ENV_SET_RE.search(line)
        if m_env:
            env_map[m_env.group(1)] = m_env.group(2).rstrip(".")

        m_best = _BEST_TUNING_RE.search(line)
        if m_best:
            selected_algo = m_best.group(1)
            selected_proto = m_best.group(2)

    return ParsedNcclLog(
        network_plugin=network_plugin,
        gdr_channel_count=gdr_channels,
        non_gdr_channel_count=non_gdr_channels,
        socket_channel_count=socket_channels,
        graph_n_channels=graph_n_channels,
        graph_type_intra=graph_type_intra,
        graph_type_inter=graph_type_inter,
        graph_bw_intra=graph_bw_intra,
        graph_bw_inter=graph_bw_inter,
        forced_algo=env_map.get("NCCL_ALGO"),
        forced_proto=env_map.get("NCCL_PROTO"),
        selected_algo=selected_algo,
        selected_proto=selected_proto,
        env_overrides=tuple(sorted(env_map.items())),
    )


def _parse_proto_entry(
    raw_entry: str,
    *,
    allow_prefixless: bool,
) -> tuple[str | None, bool, tuple[Protocol, ...]] | None:
    """Parse one semicolon-delimited NCCL_PROTO entry into (prefix, negated, protos)."""
    entry = raw_entry.strip()
    if not entry:
        return None
    if ":" in entry:
        prefix_raw, elem_list = entry.split(":", 1)
        prefix: str | None = prefix_raw.strip().lower()
        if prefix not in _COLLECTIVE_PREFIXES:
            return None
    elif allow_prefixless:
        prefix = None
        elem_list = entry
    else:
        return None

    elem_list = elem_list.strip()
    negated = elem_list.startswith("^")
    if negated:
        elem_list = elem_list[1:]
    raw_tokens = [tok.strip().upper() for tok in elem_list.split(",") if tok.strip()]
    if not raw_tokens or any(tok not in _PROTO_CANONICAL for tok in raw_tokens):
        return None
    return prefix, negated, tuple(_PROTO_CANONICAL[tok] for tok in raw_tokens)


def _is_simple_protocol_enabled(
    proto_env: str,
    collective: CollectiveOp,
) -> bool | None:
    """Evaluate NCCL_PROTO via NCCL parseList semantics (src/tuning/cost_model.cc).

    Supports semicolon-separated entries with optional `<collective>:` prefix,
    comma-separated protocol lists (`LL,Simple`, `LL128,LL`), and leading `^`
    negation (`^Simple`, `^LL128,Simple`). Returns whether Simple remains enabled
    for `collective`, or None if `proto_env` is invalid/unparseable.
    """
    cleaned = proto_env.strip()
    if not cleaned:
        return None

    enabled: dict[Protocol, bool] = {"LL": True, "LL128": True, "Simple": True}
    target_prefix = collective.lower()

    for idx, raw_entry in enumerate(cleaned.split(";")):
        parsed_entry = _parse_proto_entry(raw_entry, allow_prefixless=(idx == 0))
        if parsed_entry is None:
            return None
        prefix, negated, protos = parsed_entry
        if prefix is None or prefix == target_prefix:
            for proto in ALL_PROTOCOLS:
                enabled[proto] = negated
            for proto in protos:
                enabled[proto] = not negated

    return enabled["Simple"]


def _remediations_for_cause(
    cause: RootCause,
    parsed: ParsedNcclLog,
    hardware: HardwareCeilingSpec,
) -> tuple[RemediationAction, ...]:
    """Generate ranked remediation steps for a classified NCCL bottleneck."""
    static = _STATIC_REMEDIATIONS.get(cause)
    if static is not None:
        return static

    if cause == "PXB_SYS_MISMATCH":
        inter_str = parsed.graph_type_inter or "SYS/PXB"
        expected = hardware.expected_inter_path
        return (
            RemediationAction(
                priority=1,
                action=(
                    f"修复 GPU-NIC 拓扑亲和（typeInter={inter_str}，期望 {expected}）"
                ),
                command_or_env="nvidia-smi topo -m; NCCL_TOPO_DUMP_FILE=topo.xml",
                rationale=(
                    f"GPU 到 NIC 路径退化为 {inter_str}，跨越了额外 PCIe Switch "
                    "或 CPU NUMA 互连（UPI/QPI），不仅拉低吞吐，还会在距离大于 "
                    "NCCL_NET_GDR_LEVEL（默认 PXB/P2C）时自动禁用 GDRDMA。"
                ),
            ),
            RemediationAction(
                priority=2,
                action="核对容器设备映射、NCCL_IB_HCA 白名单与 PXN 设置",
                command_or_env=(
                    "unset NCCL_PXN_DISABLE; "
                    "核对 CUDA_VISIBLE_DEVICES 与同 PCIe Switch 本地 NIC 对齐"
                ),
                rationale=(
                    "保证每个 rank 优先经 PIX 本地轨出网，"
                    "或允许 PXN 借 NVLink 代理出网。"
                ),
            ),
        )
    if cause == "PROTO_OVERRIDE_MISMATCH":
        proto_str = parsed.forced_proto or parsed.selected_proto or "LL"
        return (
            RemediationAction(
                priority=1,
                action=f"移除不当协议覆盖（当前强制/选中 {proto_str}）",
                command_or_env="unset NCCL_PROTO NCCL_ALGO",
                rationale=(
                    "大消息阶段禁用 Simple 或强锁 LL（50% 载荷且受 llMaxBws 封顶）"
                    "会严重损失吞吐；应交由 NCCL 代价模型自动切换 LL/LL128/Simple。"
                ),
            ),
            RemediationAction(
                priority=2,
                action="开启 TUNING 子系统确认大消息回到 Simple 协议",
                command_or_env="NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING",
                rationale="核对大消息阶段 Best tuning 是否回到 Simple 与预期算法。",
            ),
        )
    ch = parsed.graph_n_channels
    min_ch = hardware.expected_min_channels
    return (
        RemediationAction(
            priority=1,
            action=f"解除过低通道数限制（nChannels={ch}，建议 >= {min_ch}）",
            command_or_env=(f"unset NCCL_MAX_NCHANNELS; NCCL_MIN_NCHANNELS={min_ch}"),
            rationale=(
                "通道数过少无法并行喂满多张 NIC 与 NVLink 链路；"
                "适度提高通道数可恢复聚合线速，但需关注对计算 SM 的占用平衡。"
            ),
        ),
        RemediationAction(
            priority=2,
            action="按 2x 步长扫描 nChannels 观察 busbw 拐点与训练 MFU",
            command_or_env="对比 NCCL_MIN_NCHANNELS=4/8/16 下 busbw 与 step time",
            rationale="在喂满网卡线速与保留足够计算 SM 之间选取最小饱和通道数。",
        ),
    )


def _collect_log_findings(
    parsed: ParsedNcclLog,
    *,
    message_bytes: int,
    hardware: HardwareCeilingSpec,
    collective: CollectiveOp,
) -> list[RootCause]:
    """Extract ordered configuration/topology findings from parsed NCCL logs."""
    findings: list[RootCause] = []

    # NCCL src/init.cc:559 logs "Using network Socket" even on single-node runs;
    # flag Socket fallback only on multi-node or when Socket channels appear.
    if (
        hardware.n_nodes > 1 and parsed.network_plugin.lower() == "socket"
    ) or parsed.socket_channel_count > 0:
        findings.append("SOCKET_FALLBACK")

    if (
        hardware.n_nodes > 1
        and parsed.graph_type_inter is not None
        and PATH_ORDER[parsed.graph_type_inter]
        > PATH_ORDER[hardware.expected_inter_path]
    ):
        findings.append("PXB_SYS_MISMATCH")

    if hardware.n_nodes > 1 and parsed.non_gdr_channel_count > 0:
        findings.append("GDR_DISABLED")

    if message_bytes >= _LARGE_MESSAGE_PROTO_THRESHOLD_BYTES:
        simple_allowed = (
            _is_simple_protocol_enabled(parsed.forced_proto, collective)
            if parsed.forced_proto is not None
            else None
        )
        selected_is_ll = (parsed.selected_proto or "").strip().upper() == "LL"
        if simple_allowed is False or selected_is_ll:
            findings.append("PROTO_OVERRIDE_MISMATCH")

    if (
        parsed.graph_n_channels is not None
        and parsed.graph_n_channels < hardware.expected_min_channels
    ):
        findings.append("UNDER_CHANNELLED")

    return findings


def classify_nccl_bottleneck(
    log_text: str,
    *,
    measured_busbw_gbps: float,
    message_bytes: int,
    hardware: HardwareCeilingSpec,
    collective: CollectiveOp = "AllReduce",
) -> TriageDiagnosis:
    """Classify cross-node or intra-node NCCL bottleneck and rank fixes."""
    _validate_collective(collective)
    _validate_positive_finite(measured_busbw_gbps, "measured_busbw_gbps")
    if message_bytes <= 0:
        raise ValueError(f"message_bytes must be > 0, got {message_bytes}")
    _validate_hardware_spec(hardware)

    parsed = parse_nccl_debug_log(log_text)
    ceiling, ceiling_source = _resolve_ceiling(
        collective,
        hardware.n_nodes,
        intra_nvlink_gbps=hardware.intra_nvlink_busbw_gbps,
        node_agg_nic_gbps=hardware.node_aggregate_nic_busbw_gbps,
        per_gpu_nic_gbps=hardware.per_gpu_nic_busbw_gbps,
    )
    utilization = measured_busbw_gbps / ceiling
    findings = _collect_log_findings(
        parsed,
        message_bytes=message_bytes,
        hardware=hardware,
        collective=collective,
    )

    if findings:
        root_cause: RootCause = findings[0]
        secondary = tuple(findings[1:])
    elif utilization >= hardware.healthy_utilization_threshold:
        root_cause = "HEALTHY_NEAR_LINE_RATE"
        secondary = ()
    elif hardware.n_nodes == 1:
        root_cause = "INTRA_NODE_NVLINK_DEGRADATION"
        secondary = ()
    else:
        root_cause = "EXTERNAL_FABRIC_CONGESTION"
        secondary = ()

    return TriageDiagnosis(
        collective=collective,
        root_cause=root_cause,
        secondary_findings=secondary,
        relevant_ceiling_gbps=ceiling,
        ceiling_source=ceiling_source,
        measured_busbw_gbps=measured_busbw_gbps,
        utilization=utilization,
        parsed_log=parsed,
        remediations=_remediations_for_cause(root_cause, parsed, hardware),
    )


def run_exercise1_suite() -> dict[str, Any]:
    """Run deterministic Exercise 1 experiments across collectives and N."""
    sample_size = 512 * 1024 * 1024
    sample_time_us = 2900.0
    sample_ranks = 64
    collective_table = [
        asdict(
            compute_nccl_bandwidth_metrics(
                coll, sample_size, sample_time_us, sample_ranks
            )
        )
        for coll in ALL_COLLECTIVES
    ]

    probe_sizes = (
        4 * 1024,
        64 * 1024,
        1 * 1024 * 1024,
        8 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
        2048 * 1024 * 1024,
    )
    scale_studies: list[dict[str, Any]] = []
    for n_ranks in (8, 64, 512):
        for nvls_on in (True, False):
            if n_ranks == 8 and not nvls_on:
                continue
            spec = ClusterCostSpec(n_ranks=n_ranks, nvls_supported=nvls_on)
            regimes = find_allreduce_crossovers(spec)
            samples = [
                {
                    "size_bytes": msg_b,
                    "winner": asdict(
                        select_best_algo_proto("AllReduce", msg_b, spec)[0]
                    ),
                }
                for msg_b in probe_sizes
            ]
            scale_studies.append(
                {
                    "n_ranks": n_ranks,
                    "n_nodes": n_ranks // spec.gpus_per_node,
                    "nvls_supported": nvls_on,
                    "crossovers": [asdict(r) for r in regimes],
                    "probe_samples": samples,
                }
            )

    return {
        "collective_busbw_comparison": collective_table,
        "allreduce_scale_studies": scale_studies,
    }


def run_exercise2_suite() -> dict[str, Any]:
    """Run deterministic Exercise 2 log-triage scenarios covering all classes."""
    hw_multi = HardwareCeilingSpec(
        n_nodes=8,
        gpus_per_node=8,
        intra_nvlink_busbw_gbps=450.0,
        node_aggregate_nic_busbw_gbps=400.0,
        per_gpu_nic_busbw_gbps=50.0,
        expected_min_channels=8,
        expected_inter_path="PIX",
        healthy_utilization_threshold=0.80,
    )
    msg_512m = 512 * 1024 * 1024
    results = [
        {
            "scenario": name,
            "diagnosis": asdict(
                classify_nccl_bottleneck(
                    log_text,
                    measured_busbw_gbps=measured_bw,
                    message_bytes=msg_512m,
                    hardware=hw_multi,
                    collective=coll,
                )
            ),
        }
        for name, coll, log_text, measured_bw in _EXERCISE2_SCENARIOS
    ]
    return {
        "hardware": asdict(hw_multi),
        "message_bytes": msg_512m,
        "scenarios": results,
    }
