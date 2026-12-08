"""CLI demo script exporting numerical verification results for Section 13.02."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from answers import (
    HotspotReplicationTracker,
    LeaseProtectedPeerPool,
    plan_distributed_prefetch,
    select_best_replica,
    simulate_cluster_hotspot_routing,
    simulate_p2p_spillover,
)
from exercises import (
    ClusterRequest,
    ClusterRoutingConfig,
    NodeSnapshot,
    ReplicaCandidate,
)


def _demo_lease_protection() -> dict[str, object]:
    """Demonstrate monotonic read-lease protection and DMA quarantine."""
    pool = LeaseProtectedPeerPool(capacity_bytes=512 * 1024 * 1024)
    pool.put_local("c0_sys", 128 * 1024 * 1024, now_s=0.0)
    hits = pool.lookup_and_lock(["c0_sys"], now_s=1.0, ttl_s=10.0)
    safe_deadline = hits[0][1]
    evict_blocked = not pool.try_evict("c0_sys", now_s=2.0)
    ok_read = pool.complete_rdma_read(
        "c0_sys", now_s=2.5, safe_deadline_s=safe_deadline
    )
    evict_after_ttl = pool.try_evict("c0_sys", now_s=12.0)

    pool.put_local("c_hang", 64 * 1024 * 1024, now_s=13.0)
    hang_hits = pool.lookup_and_lock(["c_hang"], now_s=13.0, ttl_s=10.0)
    undrained = pool.complete_rdma_read(
        "c_hang",
        now_s=25.0,
        safe_deadline_s=hang_hits[0][1],
        timed_out=True,
        undrained_dma=True,
    )
    evict_quarantined = pool.try_evict("c_hang", now_s=30.0)
    return {
        "safe_deadline_s": safe_deadline,
        "evict_blocked_under_lease": evict_blocked,
        "normal_read": asdict(ok_read),
        "evict_after_ttl": evict_after_ttl,
        "undrained_dma": asdict(undrained),
        "evict_blocked_when_quarantined": not evict_quarantined,
        "quarantined_bytes": pool.quarantined_bytes,
    }


def _demo_exercise_1() -> dict[str, object]:
    """Run prefetch planning, lease safety, and P2P spillover demos."""
    chunk_keys = ["c0_sys", "c1_sys", "c2_doc", "c3_doc", "c4_tail"]
    local_l1 = {"c0_sys"}
    peer_hits = {0: {"c1_sys", "c2_doc", "c4_tail"}, 1: {"c1_sys", "c2_doc"}}
    prefix_plan = plan_distributed_prefetch(
        chunk_keys, local_l1, peer_hits, policy="prefix"
    )
    full_plan = plan_distributed_prefetch(
        chunk_keys, local_l1, peer_hits, policy="full"
    )
    spill = simulate_p2p_spillover(
        writes=[(f"k{i}", 128) for i in range(10)],
        local_capacity=1000,
        peer_capacities=[512, 512],
        usage_threshold=0.7,
    )
    return {
        "prefix_plan": asdict(prefix_plan),
        "full_plan": asdict(full_plan),
        "lease_protection": _demo_lease_protection(),
        "p2p_spillover": asdict(spill),
    }


def _build_hotspot_workload() -> list[ClusterRequest]:
    """Build 10 warmup requests followed by a 24-request concurrent burst."""
    warmup = [ClusterRequest(0, 0.0, "sys_prompt_4k", 4096, 512)] + [
        ClusterRequest(i, 260.0 + float((i - 1) * 30), "sys_prompt_4k", 4096, 512)
        for i in range(1, 10)
    ]
    burst = [
        ClusterRequest(10 + j, 600.0 + float(j // 8) * 15.0, "sys_prompt_4k", 4096, 512)
        for j in range(24)
    ]
    return warmup + burst


def _demo_exercise_2() -> dict[str, object]:
    """Run hotspot replication, HCA affinity, and routing strategy demos."""
    nodes = [
        NodeSnapshot(f"node-{i}", f"host-{i}", 64 * 1024**3, 512 * 1024**3)
        for i in range(8)
    ]
    tracker = HotspotReplicationTracker(
        heat_window_s=10.0,
        admission_qps_threshold=0.8,
        max_memory_replicas=3,
        cooldown_s=0.05,
        target_high_watermark=0.85,
    )
    decisions = []
    replicas = [nodes[0]]
    for i in range(12):
        dec = tracker.record_access(
            "sys_prompt_4k", 512 * 1024 * 1024, i * 0.02, replicas, nodes
        )
        if dec is not None:
            decisions.append(asdict(dec))
            replicas.append(next(n for n in nodes if n.node_id == dec.target_node))

    affinity_pick = select_best_replica(
        candidates=[
            ReplicaCandidate("node-1", "host-1", "memory", "tcp", "eth0"),
            ReplicaCandidate("node-2", "host-2", "memory", "rdma", "mlx5_1"),
            ReplicaCandidate("node-3", "host-3", "memory", "rdma", "mlx5_0"),
        ],
        local_node_id="node-5",
        preferred_hcas=("mlx5_0",),
        active_egress_flows={"node-2": 1, "node-3": 0},
    )

    workload = _build_hotspot_workload()
    rr = simulate_cluster_hotspot_routing(workload, nodes, "round_robin")
    strict = simulate_cluster_hotspot_routing(workload, nodes, "strict_prefix")
    hybrid_no_rep = simulate_cluster_hotspot_routing(
        workload,
        nodes,
        "mooncake_hybrid",
        ClusterRoutingConfig(enable_dynamic_replication=False),
    )
    hybrid = simulate_cluster_hotspot_routing(
        workload,
        nodes,
        "mooncake_hybrid",
        ClusterRoutingConfig(enable_dynamic_replication=True, max_memory_replicas=3),
    )
    return {
        "admission_min_hits": tracker.admission_min_hits,
        "replication_decisions": decisions,
        "affinity_selected": asdict(affinity_pick) if affinity_pick else None,
        "routing_comparison": {
            "round_robin": asdict(rr),
            "strict_prefix": asdict(strict),
            "mooncake_hybrid_no_replication": asdict(hybrid_no_rep),
            "mooncake_hybrid_with_replication": asdict(hybrid),
        },
    }


def main() -> int:
    """Parse CLI arguments, run demos, and export results.json."""
    parser = argparse.ArgumentParser(
        description="Run Section 13.02 CPU verification demos."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="Directory where results.json will be written.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "exercise_1": _demo_exercise_1(),
        "exercise_2": _demo_exercise_2(),
    }
    out_file = args.output_dir / "results.json"
    out_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
