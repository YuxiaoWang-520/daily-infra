"""Run end-to-end CPU experiments for 04.11 and optionally emit strict JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from answers import (
    SandboxedPrefixCache,
    alias_aware_deallocatable_slots,
    cacheblend_pipeline_decision,
    compute_optimal_ttl,
    rolling_chunk_match,
    sentinel_attention_output,
    simulate_promptpeek_lpm_probe,
    simulate_tool_pause_pool,
)


def _run_isolation_checks() -> dict[str, object]:
    """Run sandbox salt isolation and PROMPTPEEK LPM probe demonstrations."""
    cache = SandboxedPrefixCache(block_size=4)
    shared_prompt = [10, 11, 12, 13, 14, 15, 16, 17]
    hit_a0 = cache.insert_and_match(
        "sbxA_0", shared_prompt + [20, 21], cache_salt="sbx_A"
    )
    hit_a1 = cache.insert_and_match(
        "sbxA_1", shared_prompt + [30, 31], cache_salt="sbx_A"
    )
    hit_b0 = cache.insert_and_match(
        "sbxB_0", shared_prompt + [20, 21], cache_salt="sbx_B"
    )

    victim = [1, 2, 3, 4]
    cands = {
        "cand_a": [1, 2, 3, 9],
        "cand_an": [1, 2, 3, 4],
        "cand_the": [1, 2, 3, 8],
    }
    dummy = [1, 2, 3, 99]
    unsalted = simulate_promptpeek_lpm_probe(
        victim, cands, dummy, victim_salt=None, attacker_salt=None, block_size=1
    )
    salted = simulate_promptpeek_lpm_probe(
        victim, cands, dummy, victim_salt="sbx_A", attacker_salt="sbx_B", block_size=1
    )
    return {
        "sandbox_isolation": {
            "sbxA_0_matched": hit_a0.matched_tokens,
            "sbxA_1_fork_matched": hit_a1.matched_tokens,
            "sbxB_0_cross_salt_matched": hit_b0.matched_tokens,
            "sbxA_block0_ref_cnt": cache.ref_count(hit_a1.matched_block_ids[0]),
        },
        "promptpeek_probe": {
            "unsalted_leaked_cand": unsalted.matched_candidate,
            "unsalted_order": list(unsalted.returned_order),
            "salted_leaked_cand": salted.matched_candidate,
            "salted_order": list(salted.returned_order),
        },
    }


def _run_partial_invalidation_checks() -> dict[str, object]:
    """Run IntentKV sentinel slot-map and CacheBlend rolling chunk match checks."""
    q = [0.6, -0.3, 0.8, 0.1]
    keys = [
        [0.5, 0.2, 0.1, 0.0],
        [0.1, 0.9, -0.4, 0.2],
        [0.7, -0.1, 0.5, 0.3],
        [-0.2, 0.4, 0.6, -0.1],
    ]
    vals = [[1.0, 0.0], [0.0, 10.0], [2.0, 1.0], [0.5, 0.5]]
    sentinel_out, max_err = sentinel_attention_output(
        q, keys, vals, kept_indices=[0, 2, 3]
    )
    updated_map, freed_slots = alias_aware_deallocatable_slots(
        slot_map=[100, 101, 102, 103, 104, 105],
        pruned_positions=[2, 4, 5],
        kept_positions=[0, 1, 3],
        radix_protected_len=4,
        sentinel_slot=999,
        sibling_shared_slots={104},
    )

    cached_doc = [10, 11, 12, 13, 50, 51, 52, 53, 60, 61, 62, 63]
    new_req = [90, 91, 92, 93, 94, 50, 51, 52, 53, 60, 61, 62, 63, 99]
    blend_matches = rolling_chunk_match(
        cached_doc, new_req, chunk_size=4, cached_salt="sbx_A", query_salt="sbx_A"
    )
    blend_cross_salt = rolling_chunk_match(
        cached_doc, new_req, chunk_size=4, cached_salt="sbx_A", query_salt="sbx_B"
    )
    return {
        "intentkv_sentinel": {
            "sentinel_out": [round(x, 6) for x in sentinel_out],
            "max_abs_err": max_err,
            "updated_slot_map": updated_map,
            "freed_slots": freed_slots,
        },
        "cacheblend_match": {
            "same_salt_matches": [
                {
                    "old_start": m.old_start,
                    "cur_start": m.cur_start,
                    "rope_shift": m.rope_shift,
                }
                for m in blend_matches
            ],
            "cross_salt_match_count": len(blend_cross_salt),
        },
    }


def _run_scheduler_checks() -> dict[str, object]:
    """Run Continuum TTL solver/simulation and CacheBlend pipeline checks."""
    fast_samples = [0.2, 0.4, 0.4, 0.5, 0.6, 2.5]
    tau_fast, reward_fast = compute_optimal_ttl(
        fast_samples, reconstruct_sec=0.8, avg_queue_sec=0.6, memoryfulness_eta=0.9
    )
    tau_zero, reward_zero = compute_optimal_ttl(
        [1.5, 2.0, 3.0], reconstruct_sec=0.3, avg_queue_sec=0.6, memoryfulness_eta=0.0
    )
    sim_eager = simulate_tool_pause_pool("eager_evict")
    sim_inf = simulate_tool_pause_pool("infinite_pin")
    sim_ttl = simulate_tool_pause_pool("continuum_ttl")

    tiers_bw = {"DRAM": 32.0, "NVMe_SSD": 4.8}
    tiers_cost = {"DRAM": 0.012, "NVMe_SSD": 0.0015}
    dec_7b_nvme = cacheblend_pipeline_decision(
        context_len=4096,
        kv_bytes_per_token_per_layer=16384,
        full_prefill_ms_per_layer=20.0,
        tier_bandwidth_gbps={"NVMe_SSD": 4.8},
        tier_cost_per_gb_hr={"NVMe_SSD": 0.0015},
    )
    dec_7b = cacheblend_pipeline_decision(
        context_len=4096,
        kv_bytes_per_token_per_layer=16384,
        full_prefill_ms_per_layer=20.0,
        tier_bandwidth_gbps=tiers_bw,
        tier_cost_per_gb_hr=tiers_cost,
    )
    dec_70b = cacheblend_pipeline_decision(
        context_len=4096,
        kv_bytes_per_token_per_layer=4096,
        full_prefill_ms_per_layer=46.67,
        tier_bandwidth_gbps=tiers_bw,
        tier_cost_per_gb_hr=tiers_cost,
    )
    return {
        "continuum_ttl": {
            "fast_tool_tau_sec": tau_fast,
            "fast_tool_reward": round(reward_fast, 4),
            "memoryless_tau_sec": tau_zero,
            "memoryless_reward": round(reward_zero, 4),
            "eager_evict": sim_eager.__dict__,
            "infinite_pin": sim_inf.__dict__,
            "continuum_ttl": sim_ttl.__dict__,
        },
        "cacheblend_pipeline": {
            "llama7b_nvme_only": dec_7b_nvme.__dict__,
            "llama7b_style": dec_7b.__dict__,
            "llama70b_style": dec_70b.__dict__,
        },
    }


def collect_results() -> dict[str, object]:
    """Run all concrete examples and return a strict-JSON-serializable summary."""
    results: dict[str, object] = {}
    results.update(_run_isolation_checks())
    results.update(_run_partial_invalidation_checks())
    results.update(_run_scheduler_checks())
    return results


def main() -> None:
    """CLI entry point to execute all CPU checks and emit strict JSON."""
    parser = argparse.ArgumentParser(description="Run 04.11 CPU verification exercises.")
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Optional path to write JSON."
    )
    args = parser.parse_args()
    results = collect_results()
    rendered = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    print(rendered)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
