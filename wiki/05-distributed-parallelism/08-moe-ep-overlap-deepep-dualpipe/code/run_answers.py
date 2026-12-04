"""CLI runner producing reproducible CPU verification results for Section 05.08."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from answers import (
    compute_aligned_expert_layout,
    estimate_deep_ep_comm_sms,
    model_ep_overlap_step,
    plan_hybrid_dispatch,
    simulate_dualpipe_timeline,
    simulate_hybrid_dispatch_and_combine,
)
from exercises import PipelineTimingConfig, TopologyConfig


def _run_deepep_summary() -> dict[str, object]:
    cfg_small = TopologyConfig(
        num_scaleout_ranks=2,
        num_scaleup_ranks=2,
        num_experts=8,
        expert_alignment=4,
        hidden_bytes=2048,
        fp8_bytes=1056,
    )
    topk_r0 = torch.tensor([[4, 5, 6, 7], [0, 1, 2, -1]], dtype=torch.int64)
    plan_r0 = plan_hybrid_dispatch(topk_r0, src_rank=0, cfg=cfg_small)
    layouts = compute_aligned_expert_layout(
        [
            topk_r0,
            torch.tensor([[4, 7, -1, -1], [0, 4, -1, -1]], dtype=torch.int64),
            torch.tensor([[1, 4, -1, -1], [2, -1, -1, -1]], dtype=torch.int64),
            torch.tensor([[4, 5, -1, -1], [3, 6, -1, -1]], dtype=torch.int64),
        ],
        cfg_small,
    )
    sms_ep64 = estimate_deep_ep_comm_sms(
        num_ranks=64,
        num_scaleout_ranks=8,
        num_experts=256,
        num_topk=8,
        rdma_gbs=50.0,
        nvlink_gbs=160.0,
        prefer_overlap_with_compute=True,
    )

    torch.manual_seed(0)
    cfg_ep8 = TopologyConfig(
        num_scaleout_ranks=2, num_scaleup_ranks=4, num_experts=16, expert_alignment=4
    )
    weights = [torch.randn(4, 4, dtype=torch.float64) * 0.2 for _ in range(16)]
    x_list = [
        torch.randn(3, 4, dtype=torch.float64, requires_grad=True) for _ in range(8)
    ]
    w_list = [
        torch.softmax(torch.randn(3, 3, dtype=torch.float64), dim=-1)
        .detach()
        .requires_grad_(True)
        for _ in range(8)
    ]
    idx_list = [torch.randint(0, 16, (3, 3), dtype=torch.int64) for _ in range(8)]
    step_res = simulate_hybrid_dispatch_and_combine(
        x_list, idx_list, w_list, lambda eid, inp: inp @ weights[eid], cfg_ep8
    )

    return {
        "hand_example": {
            "naive_ib_tokens": plan_r0.naive_ib_tokens,
            "direct_ib_tokens": plan_r0.direct_ib_tokens,
            "hybrid_ib_tokens": plan_r0.hybrid_ib_tokens,
            "hybrid_nvlink_tokens": plan_r0.hybrid_nvlink_tokens,
            "hybrid_ib_bytes_bf16": plan_r0.hybrid_ib_bytes_bf16,
            "hybrid_ib_bytes_fp8": plan_r0.hybrid_ib_bytes_fp8,
            "rank2_unaligned": list(layouts[2].unaligned_counts),
            "rank2_aligned": list(layouts[2].aligned_counts),
            "rank2_psum": list(layouts[2].psum_per_expert),
        },
        "ep64_theoretical_sms": sms_ep64,
        "ep8_autograd_step": {
            "dispatch_ib_tokens": step_res.dispatch_ib_tokens,
            "dispatch_nvlink_tokens": step_res.dispatch_nvlink_tokens,
            "combine_ib_tokens": step_res.combine_ib_tokens,
            "combine_nvlink_tokens": step_res.combine_nvlink_tokens,
        },
    }


def _run_dualpipe_summary() -> dict[str, object]:
    sim_exact = simulate_dualpipe_timeline(
        PipelineTimingConfig(
            pp_size=8, num_chunks=20, f_time=1.0, b_time=2.0, w_time=1.0, fb_time=3.0
        )
    )
    sim_overlap = simulate_dualpipe_timeline(
        PipelineTimingConfig(
            pp_size=8, num_chunks=20, f_time=1.0, b_time=2.0, w_time=1.0, fb_time=2.4
        )
    )
    ov_bal = model_ep_overlap_step(
        0.4, 0.5, 0.6, 0.5, 0.1, total_sms=132, comm_sms=20, contention_alpha=0.05
    )
    ov_heavy = model_ep_overlap_step(
        0.4, 0.1, 0.6, 0.1, 0.02, total_sms=132, comm_sms=64, contention_alpha=0.25
    )
    return {
        "dualpipe_pp8_m20_exact": {
            "makespan": sim_exact.makespan,
            "rank0_idle": sim_exact.rank_idle_times[0],
            "theoretical_dualpipe_bubble": sim_exact.theoretical_dualpipe_bubble,
            "theoretical_zb1p_bubble": sim_exact.theoretical_zb1p_bubble,
            "theoretical_1f1b_bubble": sim_exact.theoretical_1f1b_bubble,
            "peak_activations_per_rank": list(sim_exact.rank_peak_activations),
            "max_wg_queue_depth": sim_exact.max_wg_queue_depth,
        },
        "dualpipe_pp8_m20_overlap": {
            "makespan": sim_overlap.makespan,
            "rank0_idle": sim_overlap.rank_idle_times[0],
        },
        "overlap_tradeoff": {
            "balanced_1_to_1_speedup": round(ov_bal.speedup_over_serial, 4),
            "balanced_fb_time": round(ov_bal.dualpipe_fb_time, 4),
            "compute_heavy_64sm_speedup": round(ov_heavy.speedup_over_serial, 4),
        },
    }


def main() -> None:
    """Run all Section 05.08 numerical demonstrations and optionally emit JSON."""
    parser = argparse.ArgumentParser(
        description="Run Section 05.08 CPU demonstrations."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json",
    )
    args = parser.parse_args()

    summary: dict[str, object] = {**_run_deepep_summary(), **_run_dualpipe_summary()}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "results.json"
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote experiment summary to {out_path}")


if __name__ == "__main__":
    main()
