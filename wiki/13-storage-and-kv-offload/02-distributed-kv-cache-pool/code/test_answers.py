"""Unit tests for Section 13.02 distributed KV cache pool exercises."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    HotspotReplicationTracker,
    LeaseProtectedPeerPool,
    fnv1a_stable_score,
    plan_distributed_prefetch,
    select_best_replica,
    simulate_cluster_hotspot_routing,
    simulate_p2p_spillover,
)
from exercises import (  # noqa: E402
    ClusterRequest,
    ClusterRoutingConfig,
    NodeSnapshot,
    ReplicaCandidate,
)


class TestExercise1DistributedPool(unittest.TestCase):
    """Verify P2P prefetch planning, lease safety, quarantine, and spillover."""

    def test_prefetch_plan_dedup_and_prefix_gap(self) -> None:
        chunks = ["c0", "c1", "c2", "c3", "c4"]
        local_l1 = {"c0"}
        peers = {0: {"c1", "c2", "c4"}, 1: {"c1", "c2"}}
        prefix = plan_distributed_prefetch(chunks, local_l1, peers, policy="prefix")
        self.assertEqual(prefix.l1_keys, ("c0",))
        self.assertEqual(prefix.peer_assignments[0], ("c1", "c2"))
        self.assertNotIn("c4", prefix.peer_assignments.get(0, ()))
        self.assertNotIn(1, prefix.peer_assignments)
        self.assertEqual(prefix.hit_chunks, 3)
        self.assertEqual(prefix.missed_chunks, ("c3", "c4"))

        full = plan_distributed_prefetch(chunks, local_l1, peers, policy="full")
        self.assertEqual(full.hit_chunks, 4)
        self.assertEqual(full.peer_assignments[0], ("c1", "c2", "c4"))
        self.assertEqual(full.missed_chunks, ("c3",))

    def test_lease_protection_eviction_and_quarantine(self) -> None:
        pool = LeaseProtectedPeerPool(capacity_bytes=200)
        self.assertTrue(pool.put_local("k1", 100, now_s=0.0))
        hits_long = pool.lookup_and_lock(["k1", "k1"], now_s=1.0, ttl_s=10.0)
        self.assertEqual(hits_long, [("k1", 10.0)])

        # Shorter lease must not shrink existing deadline (11.0 > 4.0)
        pool.lookup_and_lock(["k1"], now_s=2.0, ttl_s=2.0)
        self.assertFalse(pool.try_evict("k1", now_s=8.0))
        # Putting k2 (100B) fits alongside k1; locking k2 leaves no unleased victim
        self.assertTrue(pool.put_local("k2", 100, now_s=8.5))
        pool.lookup_and_lock(["k2"], now_s=8.5, ttl_s=10.0)
        self.assertFalse(pool.put_local("k3", 100, now_s=9.0))

        # After k1 lease expires at 11.0 (while k2 is still leased until 18.5),
        # k3 evicts unleased k1 and keeps leased k2 intact
        self.assertTrue(pool.put_local("k3", 100, now_s=11.0))
        self.assertFalse(pool.try_evict("k1", now_s=11.0))
        self.assertFalse(pool.try_evict("k2", now_s=11.0))

        # Margin-exceeded completion reports unsafe without quarantine
        late_hits = pool.lookup_and_lock(["k3"], now_s=11.5, ttl_s=10.0)
        late_res = pool.complete_rdma_read(
            "k3", now_s=20.8, safe_deadline_s=late_hits[0][1]
        )
        self.assertFalse(late_res.safe)
        self.assertFalse(late_res.quarantined)
        self.assertEqual(late_res.reason, "lease_margin_exceeded")

        # Margin >= ttl does not grant lease or mutate entry
        self.assertEqual(
            pool.lookup_and_lock(["k3"], now_s=22.0, ttl_s=2.0, margin_s=2.0), []
        )
        self.assertTrue(pool.try_evict("k3", now_s=22.0))

        # Quarantine on timeout/undrained DMA blocks reuse of same key and bytes
        res = pool.complete_rdma_read(
            "k2", now_s=23.0, safe_deadline_s=25.0, timed_out=True
        )
        self.assertTrue(res.quarantined)
        self.assertEqual(res.reason, "timeout")
        self.assertEqual(pool.quarantined_bytes, 100)
        self.assertFalse(pool.put_local("k2", 100, now_s=24.0))
        self.assertEqual(pool.lookup_and_lock(["k2"], now_s=25.0, ttl_s=10.0), [])
        self.assertFalse(pool.try_evict("k2", now_s=100.0))

        # Missing key returns explicit entry_missing
        missing = pool.complete_rdma_read(
            "no_such_key", now_s=26.0, safe_deadline_s=30.0, undrained_dma=True
        )
        self.assertFalse(missing.safe)
        self.assertFalse(missing.quarantined)
        self.assertEqual(missing.reason, "entry_missing")

    def test_p2p_spillover_round_robin_and_rejection(self) -> None:
        writes = [(f"k{i}", 200) for i in range(7)]
        summary = simulate_p2p_spillover(
            writes=writes,
            local_capacity=1000,
            peer_capacities=[400, 400],
            usage_threshold=0.7,
        )
        self.assertEqual(summary.local_retained_bytes, 800)
        self.assertEqual(summary.spilled_to_peer_bytes, 600)
        self.assertEqual(summary.per_peer_bytes, {0: 400, 1: 200})
        self.assertEqual(summary.rejected_bytes, 0)

        # Empty peers + overflow reject excess writes
        overflow = simulate_p2p_spillover(
            writes=[("a", 300), ("b", 300)],
            local_capacity=400,
            peer_capacities=[],
        )
        self.assertEqual(overflow.local_retained_bytes, 300)
        self.assertEqual(overflow.rejected_bytes, 300)


class TestExercise2HotspotAndRouting(unittest.TestCase):
    """Verify hotspot replication, replica selection, and cluster routing."""

    def test_hotspot_replication_window_cooldown_and_placement(self) -> None:
        nodes = [
            NodeSnapshot("n0", "h0", 100, 1000),
            NodeSnapshot("n1", "h0", 50, 1000),
            NodeSnapshot("n2", "h1", 200, 1000),
            NodeSnapshot("n3", "h2", 800, 1000),
        ]
        tracker = HotspotReplicationTracker(
            heat_window_s=10.0,
            admission_qps_threshold=0.8,
            max_memory_replicas=3,
            cooldown_s=5.0,
            target_high_watermark=0.85,
        )
        self.assertEqual(tracker.admission_min_hits, 8)
        # 4 hits before window reset at t=11.0 must not accumulate across reset
        for i in range(4):
            self.assertIsNone(
                tracker.record_access("hot_k", 100, float(i), [nodes[0]], nodes)
            )
        decisions = [
            tracker.record_access("hot_k", 100, 11.0 + i * 0.1, [nodes[0]], nodes)
            for i in range(8)
        ]
        self.assertTrue(all(d is None for d in decisions[:-1]))
        chosen = decisions[-1]
        assert chosen is not None
        self.assertEqual(chosen.target_node, "n2")
        self.assertNotEqual(
            fnv1a_stable_score("hot_k", "n0"), fnv1a_stable_score("hot_k", "n2")
        )
        # Cooldown blocks immediate second copy even with duplicate replica entries
        self.assertIsNone(
            tracker.record_access(
                "hot_k", 100, 12.0, [nodes[0], nodes[2], nodes[2]], nodes
            )
        )
        # After cooldown expires, second copy lands on n1 (n3 exceeds 0.85)
        second = tracker.record_access("hot_k", 100, 17.0, [nodes[0], nodes[2]], nodes)
        assert second is not None
        self.assertEqual(second.target_node, "n1")

    def test_select_best_replica_locality_hca_fanout_and_disk(self) -> None:
        candidates = [
            ReplicaCandidate("n1", "h1", "disk", "rdma", "mlx5_0"),
            ReplicaCandidate("n2", "h2", "memory", "tcp", "eth0"),
            ReplicaCandidate("n3", "h3", "memory", "rdma", "mlx5_1"),
            ReplicaCandidate("n4", "h4", "memory", "rdma", "mlx5_0"),
            ReplicaCandidate("n5", "h5", "memory", "rdma", "mlx5_0", is_complete=False),
        ]
        pick = select_best_replica(
            candidates,
            local_node_id="n0",
            preferred_hcas=("mlx5_0",),
            active_egress_flows={"n3": 0, "n4": 3},
        )
        assert pick is not None
        self.assertEqual(pick.node_id, "n4")

        tied = [
            ReplicaCandidate("n3", "h3", "memory", "rdma", "mlx5_0"),
            ReplicaCandidate("n4", "h4", "memory", "rdma", "mlx5_0"),
        ]
        pick_fanout = select_best_replica(
            tied,
            local_node_id="n0",
            preferred_hcas=("mlx5_0",),
            active_egress_flows={"n3": 1, "n4": 4},
        )
        assert pick_fanout is not None
        self.assertEqual(pick_fanout.node_id, "n3")

        # remote_scoring=False with no preferred_hcas picks first complete memory
        pick_unscored = select_best_replica(
            candidates, local_node_id="n0", remote_scoring=False
        )
        assert pick_unscored is not None
        self.assertEqual(pick_unscored.node_id, "n2")

        # Disk fallback when only disk replicas exist
        disk_pick = select_best_replica(
            [candidates[0]], local_node_id="n0", preferred_hcas=("mlx5_0",)
        )
        assert disk_pick is not None
        self.assertEqual(disk_pick.node_id, "n1")

    def test_cluster_routing_comparison_and_validation(self) -> None:
        nodes = [NodeSnapshot(f"n{i}", f"h{i}", 0, 64 * 1024**3) for i in range(8)]
        requests = (
            [ClusterRequest(0, 0.0, "hot_sys", 4096, 512)]
            + [
                ClusterRequest(i, 260.0 + float((i - 1) * 30), "hot_sys", 4096, 512)
                for i in range(1, 10)
            ]
            + [
                ClusterRequest(
                    10 + j, 600.0 + float(j // 8) * 15.0, "hot_sys", 4096, 512
                )
                for j in range(24)
            ]
        )
        strict = simulate_cluster_hotspot_routing(requests, nodes, "strict_prefix")
        hybrid_no_rep = simulate_cluster_hotspot_routing(
            requests,
            nodes,
            "mooncake_hybrid",
            ClusterRoutingConfig(enable_dynamic_replication=False),
        )
        hybrid_rep = simulate_cluster_hotspot_routing(
            requests,
            nodes,
            "mooncake_hybrid",
            ClusterRoutingConfig(
                enable_dynamic_replication=True, max_memory_replicas=3
            ),
        )
        self.assertGreater(hybrid_rep.dynamic_replicas_created, 0)
        self.assertLess(hybrid_rep.max_source_fanout, hybrid_no_rep.max_source_fanout)
        self.assertLess(hybrid_rep.avg_ttft_ms, strict.avg_ttft_ms)
        self.assertLess(hybrid_rep.p99_ttft_ms, strict.p99_ttft_ms)
        self.assertGreater(hybrid_rep.effective_prefix_hit_rate, 0.9)

        # Validation guards
        with self.assertRaises(ValueError):
            simulate_cluster_hotspot_routing(
                requests,
                nodes,
                "mooncake_hybrid",
                ClusterRoutingConfig(balancing_threshold=float("nan")),
            )
        with self.assertRaises(ValueError):
            simulate_cluster_hotspot_routing(
                [ClusterRequest(0, -1.0, "k", 0, 10)], nodes, "round_robin"
            )
        with self.assertRaises(ValueError):
            simulate_cluster_hotspot_routing(
                requests, [nodes[0], nodes[0]], "round_robin"
            )


if __name__ == "__main__":
    unittest.main()
