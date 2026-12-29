"""CLI demo script outputting verified numerical results for Section 14.05."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    DualCacheCoordinatedScheduler,
    ECCPUAdmissionPool,
    allocate_elastic_burst_instances,
    partition_vit_miss_chunks,
    route_multimodal_epd_request,
    simulate_heterogeneous_batching,
)
from exercises import (  # noqa: E402
    DualCacheRequest,
    ElasticGroupDemand,
    HeterogeneousRequest,
    MMImageSpan,
    ReplicaCacheView,
)


def build_mixed_workload() -> list[HeterogeneousRequest]:
    """Mixed steady text-only requests + periodic multi-image bursts."""
    reqs: list[HeterogeneousRequest] = []
    # 12 text requests + 4 multi-image burst requests
    for i in range(16):
        arrival = i * 18.0
        if i in (3, 7, 11, 14):
            reqs.append(
                HeterogeneousRequest(
                    req_id=f"mm_{i}",
                    arrival_ms=arrival,
                    prompt_tokens=640,
                    image_count=3,
                    output_tokens=8,
                    ttft_slo_ms=450.0,
                    tpot_slo_ms=45.0,
                )
            )
        else:
            reqs.append(
                HeterogeneousRequest(
                    req_id=f"txt_{i}",
                    arrival_ms=arrival,
                    prompt_tokens=160,
                    image_count=0,
                    output_tokens=12,
                    ttft_slo_ms=250.0,
                    tpot_slo_ms=45.0,
                )
            )
    return reqs


def run_all() -> dict:
    workload = build_mixed_workload()
    batching_results = {
        pol: vars(
            simulate_heterogeneous_batching(
                workload,
                policy=pol,  # type: ignore[arg-type]
                token_budget=256,
                image_budget=1,
            )
        )
        for pol in ("coupled_fcfs", "stage_level", "epd_disagg")
    }

    vit_dp = partition_vit_miss_chunks(
        [256, 512, 1024, 256, 768, 512],
        max_patches_per_rank=1280,
        dp_shards=2,
    )
    elastic = allocate_elastic_burst_instances(
        [
            ElasticGroupDemand("text_only", avg_instances=3.0),
            ElasticGroupDemand("multimodal", avg_instances=5.0),
        ],
        total_instances=12,
    )

    # Exercise 2a: DualCacheCoordinatedScheduler rollback & partial prefix hit
    sched = DualCacheCoordinatedScheduler(
        ec_capacity_embeds=200,
        kv_capacity_blocks=20,
        block_size=16,
        ec_compute_budget=100,
    )
    sched.seed_ec("img_old_0", 120)
    sched.seed_ec("img_old_1", 60)
    # Free EC = 20, freeable = 200, compute_budget = 100.
    # Req1: prefix hit lands inside img_miss_a (start=16, len=64) whose 110 embeds
    # exceed step EC compute budget -> num_new_tokens=0 and skip!
    r_partial = DualCacheRequest(
        req_id="req_partial_hit",
        total_tokens=128,
        prefix_hit_tokens=32,
        images=(MMImageSpan("img_miss_a", start_pos=16, length=64, num_embeds=110),),
    )
    # Req2: needs 100 EC embeds (triggers speculative eviction of img_old_0=120)
    # AND needs 25 KV blocks (> kv_capacity=20) -> KV OOM must restore img_old_0!
    r_kv_oom = DualCacheRequest(
        req_id="req_kv_oom",
        total_tokens=400,
        prefix_hit_tokens=0,
        images=(MMImageSpan("img_new_b", start_pos=10, length=100, num_embeds=100),),
    )
    # Req3: fits both EC (via evicting img_old_0=120) and KV (12 blocks <= 20)
    r_ok = DualCacheRequest(
        req_id="req_ok",
        total_tokens=192,
        prefix_hit_tokens=0,
        images=(MMImageSpan("img_new_c", start_pos=8, length=100, num_embeds=100),),
    )
    dual_step = sched.schedule_step([r_partial, r_kv_oom, r_ok])

    # Exercise 2b: ECCPUAdmissionPool blocked-waiter reclamation
    pool = ECCPUAdmissionPool(total_blocks=10)
    w_blocked_ok = pool.reserve_admission("w_blocked", {"h1": 6})
    pool.set_waiting_kv_lookup_blocked("w_blocked", True)
    r_ready_ok = pool.reserve_admission("r_ready", {"h2": 8}, running=False)
    pool.set_waiting_kv_lookup_blocked("w_blocked", False)
    restored_head = pool.first_eligible_waiter()

    # Exercise 2c: Joint KV+EC routing vs naive E-first routing
    route_req = DualCacheRequest(
        req_id="turn_2",
        total_tokens=256,
        prefix_hit_tokens=0,
        images=(
            MMImageSpan("img_turn1_cached", start_pos=16, length=64, num_embeds=64),
            MMImageSpan("img_turn2_new", start_pos=128, length=64, num_embeds=64),
        ),
    )
    replicas = [
        ReplicaCacheView("pd_0", "PD", kv_prefix_hit_tokens=96, queue_penalty_ms=4.0),
        ReplicaCacheView("pd_1", "PD", kv_prefix_hit_tokens=0, queue_penalty_ms=1.0),
        ReplicaCacheView(
            "e_0",
            "E",
            ec_resident_hashes=frozenset({"img_turn2_new"}),
            queue_penalty_ms=2.0,
        ),
        ReplicaCacheView(
            "e_1", "E", ec_resident_hashes=frozenset(), queue_penalty_ms=1.0
        ),
    ]
    naive_route = route_multimodal_epd_request(
        route_req, replicas, strategy="naive_e_first"
    )
    joint_route = route_multimodal_epd_request(
        route_req, replicas, strategy="joint_kv_first"
    )

    return {
        "exercise_1": {
            "batching": batching_results,
            "vit_dp_partition": {
                "chunks": [list(c) for c in vit_dp.chunks],
                "chunk_peak_loads": [list(x) for x in vit_dp.chunk_peak_loads],
                "used_fast_bound": vit_dp.used_fast_bound,
            },
            "elastic_burst_allocation": vars(elastic),
        },
        "exercise_2": {
            "dual_cache_step": {
                "admitted_req_ids": list(dual_step.admitted_req_ids),
                "skipped_partial_hit_req_ids": list(
                    dual_step.skipped_partial_hit_req_ids
                ),
                "failed_kv_oom_req_ids": list(dual_step.failed_kv_oom_req_ids),
                "metadata_missing_req_ids": list(dual_step.metadata_missing_req_ids),
                "ec_evicted_hashes": list(dual_step.ec_evicted_hashes),
                "ec_restored_hashes": list(dual_step.ec_restored_hashes),
                "ec_free_slots": dual_step.ec_free_slots,
                "ec_freeable_queue": list(dual_step.ec_freeable_queue),
                "kv_free_blocks": dual_step.kv_free_blocks,
            },
            "ec_cpu_admission_reclamation": {
                "w_blocked_initial": w_blocked_ok,
                "r_ready_reclaimed": r_ready_ok,
                "restored_waiter_head": restored_head,
                "free_blocks_after": pool.free_blocks,
            },
            "epd_routing": {
                "naive_e_first": {
                    "selected_pd_replica": naive_route.selected_pd_replica,
                    "covered_by_kv_hashes": list(naive_route.covered_by_kv_hashes),
                    "dispatched_to_e": naive_route.dispatched_to_e,
                    "ec_cache_hit_hashes": list(naive_route.ec_cache_hit_hashes),
                    "estimated_encode_ms": naive_route.estimated_encode_ms,
                },
                "joint_kv_first": {
                    "selected_pd_replica": joint_route.selected_pd_replica,
                    "covered_by_kv_hashes": list(joint_route.covered_by_kv_hashes),
                    "dispatched_to_e": joint_route.dispatched_to_e,
                    "ec_cache_hit_hashes": list(joint_route.ec_cache_hit_hashes),
                    "estimated_encode_ms": joint_route.estimated_encode_ms,
                },
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Section 14.05 CPU demonstrations."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    payload = run_all()
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "results.json"
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
