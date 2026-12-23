"""Unit tests for Section 13.05 distributed KV & Agentic sandbox isolation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import answers  # noqa: E402


class TestNamespaceAndSaltedHashing(unittest.TestCase):
    def test_validate_tenant_id_rules(self) -> None:
        self.assertTrue(answers.validate_tenant_id("tenant-a"))
        self.assertTrue(answers.validate_tenant_id("default"))
        self.assertTrue(answers.validate_tenant_id(" ~a:b/c"))  # printable bounds 0x20..0x7e
        self.assertFalse(answers.validate_tenant_id(""))
        self.assertFalse(answers.validate_tenant_id("_"))
        self.assertFalse(answers.validate_tenant_id("_reserved"))
        self.assertFalse(answers.validate_tenant_id("bad\x00id"))
        self.assertFalse(answers.validate_tenant_id("bad\x1fid"))
        self.assertFalse(answers.validate_tenant_id("bad\x7fid"))
        self.assertFalse(answers.validate_tenant_id("租户a"))

    def test_scoped_keys_prevent_delimiter_collision(self) -> None:
        k1 = answers.make_scoped_key("a", "b:c")
        k2 = answers.make_scoped_key("a:b", "c")
        self.assertNotEqual(k1, k2)
        with self.assertRaises(ValueError):
            answers.make_scoped_key("_bad", "k")

    def test_cross_engine_salt_orthogonality_and_boundaries(self) -> None:
        tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18]
        v_a = answers.compute_salted_prefix_hashes(tokens, 4, "sbx_A", "vllm_v1")
        v_b = answers.compute_salted_prefix_hashes(tokens, 4, "sbx_B", "vllm_v1")
        v_none = answers.compute_salted_prefix_hashes(tokens, 4, None, "vllm_v1")
        v_empty = answers.compute_salted_prefix_hashes(tokens, 4, "", "vllm_v1")
        self.assertEqual(len(v_a), 2)  # vLLM hashes complete blocks only
        self.assertEqual(v_none, v_empty)
        self.assertNotEqual(v_a[0], v_b[0])
        self.assertNotEqual(v_a[1], v_b[1])  # Block 0 salt propagates via chain
        self.assertNotEqual(v_a[0], v_none[0])

        s_a = answers.compute_salted_prefix_hashes(tokens, 4, "sbx_A", "sglang")
        s_b = answers.compute_salted_prefix_hashes(tokens, 4, "sbx_B", "sglang")
        s_none = answers.compute_salted_prefix_hashes(tokens, 4, None, "sglang")
        s_empty = answers.compute_salted_prefix_hashes(tokens, 4, "", "sglang")
        self.assertEqual(s_none, s_empty)
        self.assertEqual(len(s_a), 3)  # SGLang includes partial tail block
        for h_a, h_b in zip(s_a, s_b):
            self.assertNotEqual(h_a, h_b)

        # Short (< block_size) and empty token edge cases
        self.assertEqual(answers.compute_salted_prefix_hashes([], 4, "s", "vllm_v1"), [])
        self.assertEqual(answers.compute_salted_prefix_hashes([], 4, "s", "sglang"), [])
        self.assertEqual(answers.compute_salted_prefix_hashes([1, 2], 4, "s", "vllm_v1"), [])
        self.assertEqual(len(answers.compute_salted_prefix_hashes([1, 2], 4, "s", "sglang")), 1)

        with self.assertRaises(ValueError):
            answers.compute_salted_prefix_hashes(tokens, 0, None, "vllm_v1")
        with self.assertRaises(ValueError):
            answers.compute_salted_prefix_hashes(tokens, 4, None, "unknown_engine")
        with self.assertRaises(TypeError):
            answers.compute_salted_prefix_hashes(
                tokens, 4, 123, "vllm_v1"  # type: ignore[arg-type]
            )


class TestQuotaScalingAndPoolIsolation(unittest.TestCase):
    def test_hamilton_largest_remainder_exact_sum_and_tie_break(self) -> None:
        res = answers.allocate_effective_quotas(
            {"tenant_c": 10, "tenant_a": 10, "tenant_b": 10},
            allocatable_capacity_bytes=10,
        )
        self.assertEqual(sum(res.values()), 10)
        self.assertEqual(res["tenant_a"], 4)
        self.assertEqual(res["tenant_b"], 3)
        self.assertEqual(res["tenant_c"], 3)

    def test_quota_scaling_edge_cases(self) -> None:
        self.assertEqual(answers.allocate_effective_quotas({}, 100), {})
        exact = answers.allocate_effective_quotas({"t1": 30, "t2": 40}, 100)
        self.assertEqual(exact, {"t1": 30, "t2": 40})
        zero_cap = answers.allocate_effective_quotas({"t1": 30, "t2": 40}, 0)
        self.assertEqual(zero_cap, {"t1": 0, "t2": 0})
        zero_tenant = answers.allocate_effective_quotas({"t0": 0, "t1": 10, "t2": 10}, 10)
        self.assertEqual(zero_tenant, {"t0": 0, "t1": 5, "t2": 5})
        with self.assertRaises(ValueError):
            answers.allocate_effective_quotas({"t1": -1}, 10)
        with self.assertRaises(ValueError):
            answers.allocate_effective_quotas({"t1": 10}, -5)

    def test_pool_edge_cases_get_dup_oversized_and_account_guards(self) -> None:
        # Global LRU: colon in tenant_id, get promotes MRU, oversized step does not wipe cache.
        steps = [
            answers.PoolWorkloadStep("a:1", "k1", 40, "put"),
            answers.PoolWorkloadStep("b", "k2", 40, "put"),
            answers.PoolWorkloadStep("a:1", "k1", 0, "get"),  # promotes a:1 past b
            answers.PoolWorkloadStep("c", "huge", 999, "put"),  # skipped without wiping
            answers.PoolWorkloadStep("a:1", "k1", 50, "put"),  # duplicate put resize
            answers.PoolWorkloadStep("d", "k3", 45, "put"),  # evicts b (40), keeps a:1 (50)
        ]
        g = answers.simulate_global_lru_pool(100, steps)
        self.assertEqual(g["resident_keys"], {"a:1": 1, "d": 1})
        self.assertEqual(g["resident_bytes"], {"a:1": 50, "d": 45})
        self.assertEqual(g["evictions"], {"b": 1})

        # LMCache: empty armed bucket (quota=0) with oversized burst does not break eviction.
        lmc_steps = [
            answers.PoolWorkloadStep("agent", "k1", 60, "put"),
            answers.PoolWorkloadStep("burst", "huge", 999, "put"),
            answers.PoolWorkloadStep("burst", "k2", 60, "put"),
        ]
        lmc = answers.simulate_lmcache_isolated_pool(
            100, quotas={"agent": 80, "burst": 20}, default_limit_bytes=0, steps=lmc_steps
        )
        self.assertLessEqual(sum(lmc["resident_bytes"].values()), 100)

        # Mooncake account invariants
        acct = answers.MooncakeTenantAccount("t1", effective_quota_bytes=50, admission_closed=True)
        self.assertEqual(acct.try_charge(10), (False, "TENANT_NOT_REGISTERED"))
        acct.admission_closed = False
        self.assertEqual(acct.try_charge(40), (True, "OK"))
        with self.assertRaises(ValueError):
            acct.release(45)
        with self.assertRaises(ValueError):
            acct.try_charge(-1)

    def test_isolated_lru_and_mooncake_protect_steady_tenant(self) -> None:
        results = answers.run_all_experiments()["exercise_1_pool_isolation"]
        self.assertLess(results["global_lru"]["resident_keys"].get("tenant_agent", 0), 12)

        self.assertEqual(results["lmcache_boot_exempt"]["resident_keys"]["tenant_agent"], 12)
        self.assertEqual(results["lmcache_boot_exempt"]["resident_keys"]["tenant_unknown"], 4)
        self.assertEqual(results["lmcache_armed"]["resident_keys"]["tenant_agent"], 12)
        self.assertNotIn("tenant_unknown", results["lmcache_armed"]["resident_keys"])
        self.assertLessEqual(
            results["lmcache_armed"]["resident_bytes"]["tenant_burst"],
            32 * answers.MIB,
        )

        mc = results["mooncake_quota_policy"]
        self.assertEqual(mc["resident_keys"]["tenant_agent"], 12)
        self.assertEqual(mc["rejected"]["tenant_unknown"], 4)
        self.assertGreater(mc["rejected"]["tenant_burst"], 0)
        self.assertLessEqual(mc["charged_bytes"]["tenant_burst"], 32 * answers.MIB)


class TestBackfillIsolation(unittest.TestCase):
    def test_can_admit_prefetch_physical_and_idle_bypass(self) -> None:
        cap = 512 * answers.MIB
        ok_phys, reason_phys = answers.can_admit_prefetch(
            answers.PrefetchAdmissionState(
                l1_capacity_bytes=cap,
                l1_used_bytes=400 * answers.MIB,
                staging_bytes=0,
                lookup_bytes=0,
                prefetch_locked_bytes=0,
                inflight_watermark=0.5,
                idle=True,
            ),
            request_bytes=160 * answers.MIB,
        )
        self.assertFalse(ok_phys)
        self.assertEqual(reason_phys, "insufficient_free_l1")

        ok_idle, reason_idle = answers.can_admit_prefetch(
            answers.PrefetchAdmissionState(
                l1_capacity_bytes=cap,
                l1_used_bytes=100 * answers.MIB,
                staging_bytes=0,
                lookup_bytes=0,
                prefetch_locked_bytes=0,
                inflight_watermark=0.5,
                idle=True,
            ),
            request_bytes=320 * answers.MIB,
        )
        self.assertTrue(ok_idle)
        self.assertEqual(reason_idle, "idle_bypass")

    def test_can_admit_prefetch_watermark_and_admitted(self) -> None:
        cap = 512 * answers.MIB
        ok_wm, reason_wm = answers.can_admit_prefetch(
            answers.PrefetchAdmissionState(
                l1_capacity_bytes=cap,
                l1_used_bytes=100 * answers.MIB,
                staging_bytes=128 * answers.MIB,
                lookup_bytes=0,
                prefetch_locked_bytes=64 * answers.MIB,
                inflight_watermark=0.5,
                idle=True,
            ),
            request_bytes=128 * answers.MIB,
        )
        self.assertFalse(ok_wm)
        self.assertEqual(reason_wm, "inflight_watermark_exceeded")

        ok_adm, reason_adm = answers.can_admit_prefetch(
            answers.PrefetchAdmissionState(
                l1_capacity_bytes=cap,
                l1_used_bytes=200 * answers.MIB,
                staging_bytes=128 * answers.MIB,
                lookup_bytes=0,
                prefetch_locked_bytes=0,
                inflight_watermark=0.5,
                idle=False,
            ),
            request_bytes=128 * answers.MIB,
        )
        self.assertTrue(ok_adm)
        self.assertEqual(reason_adm, "admitted")

    def test_gated_backfill_protects_hot_l1_and_high_priority_latency(self) -> None:
        ex2 = answers.run_all_experiments()["exercise_2_backfill_isolation"]
        unbounded = ex2["unbounded_fifo"]
        gated = ex2["lmcache_gated"]

        self.assertGreater(unbounded["hot_l1_evicted_bytes"], 0)
        self.assertGreater(unbounded["write_rejections"], 0)
        self.assertEqual(gated["hot_l1_evicted_bytes"], 0)
        self.assertEqual(gated["write_rejections"], 0)
        self.assertLess(gated["high_priority_max_latency"], unbounded["high_priority_max_latency"])
        self.assertEqual(gated["high_priority_max_latency"], 1)

        with self.assertRaises(ValueError):
            answers.simulate_l1_backfill_isolation(
                512 * answers.MIB,
                0,
                {},
                answers.BackfillSimConfig(0, 32 * answers.MIB, "bad_mode"),
            )

    def test_mooncake_promotion_gates_and_cap_boundary(self) -> None:
        ex2 = answers.run_all_experiments()["exercise_2_backfill_isolation"]
        normal = ex2["mooncake_promotion_normal_dram"]
        high = ex2["mooncake_promotion_high_dram"]
        self.assertEqual(normal["rejected_frequency"], ["cold_scan_0"])
        self.assertEqual(normal["admitted"], ["hot_sys_0", "hot_sys_1"])
        self.assertEqual(normal["heartbeat_batches"], [["hot_sys_0"], ["hot_sys_1"]])
        self.assertEqual(high["rejected_watermark"], ["hot_sys_0"])
        self.assertEqual(high["admitted"], [])

        # Queue cap & exact watermark equality (0.85 >= 0.85) boundary
        reqs = [
            answers.BackfillRequest("h1", "t", "HIGH", 1, 16 * answers.MIB, freq=3),
            answers.BackfillRequest("h2", "t", "HIGH", 1, 16 * answers.MIB, freq=3),
        ]
        capped = answers.evaluate_mooncake_promotion_gates(
            reqs,
            dram_used_ratio=0.5,
            config=answers.PromotionGateConfig(promotion_queue_limit=1),
        )
        self.assertEqual(capped["admitted"], ["h1"])
        self.assertEqual(capped["rejected_cap"], ["h2"])

        eq_wm = answers.evaluate_mooncake_promotion_gates(
            reqs,
            dram_used_ratio=0.85,
            config=answers.PromotionGateConfig(eviction_high_watermark_ratio=0.85),
        )
        self.assertEqual(eq_wm["rejected_watermark"], ["h1", "h2"])


if __name__ == "__main__":
    unittest.main()
