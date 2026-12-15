"""CLI demo outputting reproducible numerical evidence for Chapter 14.03."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import answers


def _demo_frozen_pp() -> dict[str, object]:
    """Run frozen-aware PP stage partitioning walkthrough."""
    layers = [
        answers.LayerProfile("vit_0", 22.0, 40.0, 20.0, frozen=True),
        answers.LayerProfile("vit_1", 22.0, 40.0, 20.0, frozen=True),
        answers.LayerProfile("proj", 2.0, 2.0, 2.0, frozen=False),
        answers.LayerProfile("llm_0", 46.0, 65.0, 60.0, frozen=True),
        answers.LayerProfile("llm_1", 46.0, 65.0, 60.0, frozen=True),
        answers.LayerProfile("llm_2", 46.0, 65.0, 60.0, frozen=True),
    ]
    plan = answers.compute_frozen_aware_stage_costs(layers, num_stages=3)
    naive_s0 = layers[0].fwd_ms + layers[1].fwd_ms
    naive_s2 = (layers[4].fwd_ms + layers[4].bwd_d_ms) + (
        layers[5].fwd_ms + layers[5].bwd_d_ms
    )
    return {
        "per_layer_bwd_ms": list(plan.per_layer_bwd_ms),
        "per_layer_total_ms": list(plan.per_layer_total_ms),
        "stage_ranges": [list(r) for r in plan.stage_ranges],
        "stage_costs_ms": list(plan.stage_costs_ms),
        "bottleneck_ms": plan.bottleneck_ms,
        "naive_fwd_only_stage0_ms": naive_s0,
        "naive_fwd_only_stage2_ms": naive_s2,
    }


def _demo_dp_and_packing() -> tuple[dict[str, object], dict[str, object]]:
    """Run DP LPT, 1F1B reordering, and dual THD packing walkthroughs."""
    dp_groups, dp_loads = answers.lpt_balance_dp_samples(
        [10.0, 8.0, 3.0, 2.0], dp_size=2
    )
    ordered_mb, orig_1f1b, opt_1f1b = answers.order_1f1b_microbatches(
        [12.0, 3.0, 2.0, 2.0, 8.0, 10.0], pp_size=4, llm_stage_cost=4.0
    )
    samples = [
        answers.PackedSampleSpec((101, -200, 102, 103), (1, 0, 1, 1), (6,)),
        answers.PackedSampleSpec((201, 202, 203, 204, 205), (1, 1, 1, 1, 1), ()),
    ]
    full = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=16)
    trunc = answers.build_dual_packed_cu_seqlens(samples, max_llm_seq_len=12)
    dp_res: dict[str, object] = {
        "dp_groups": dp_groups,
        "dp_loads": dp_loads,
        "ordered_microbatches": ordered_mb,
        "naive_1f1b_makespan": orig_1f1b,
        "reordered_1f1b_makespan": opt_1f1b,
    }
    pack_res: dict[str, object] = {
        "vision_cu_seqlens": full.vision_cu_seqlens.tolist(),
        "llm_cu_seqlens_full": full.llm_cu_seqlens.tolist(),
        "expanded_loss_mask_full": full.expanded_loss_mask.tolist(),
        "llm_cu_seqlens_trunc12": trunc.llm_cu_seqlens.tolist(),
        "llm_max_seqlen_trunc12": trunc.llm_max_seqlen,
    }
    return dp_res, pack_res


def _demo_hetero_and_grad_sync() -> tuple[dict[str, object], dict[str, object]]:
    """Run DistTrain allocation solver and partial-participation grad sync."""
    plan = answers.solve_disaggregated_vlm_allocation(
        answers.HeteroClusterSpec(
            total_gpus=36,
            global_batch_size=128,
            microbatch_size=2,
            encoder_fwd_by_tp={1: 12.0, 2: 7.5, 4: 5.0, 8: 4.0},
            llm_fwd_by_tp={4: 64.0, 8: 36.0},
            max_pp_enc=2,
            max_pp_lm=4,
        )
    )
    report = answers.simulate_partial_participation_grad_sync(
        [
            torch.tensor([[1.0, -0.5, 0.25], [0.5, 1.5, -1.0]]),
            None,
            torch.tensor([[-0.25, 0.75, 1.25]]),
            None,
        ],
        rank_text_tokens=[30, 20, 35, 15],
    )
    alloc_res: dict[str, object] = {
        "x_enc_gpus": plan.x_enc_gpus,
        "tp_enc": plan.tp_enc,
        "dp_enc": plan.dp_enc,
        "pp_enc": plan.pp_enc,
        "y_llm_gpus": plan.y_llm_gpus,
        "tp_lm": plan.tp_lm,
        "dp_lm": plan.dp_lm,
        "pp_lm": plan.pp_lm,
        "t_enc_stage_ms": plan.t_enc_stage_ms,
        "t_llm_stage_ms": plan.t_llm_stage_ms,
        "iter_compute_ms": plan.iter_compute_ms,
    }
    grad_res: dict[str, object] = {
        "active_ranks": report.active_ranks,
        "total_dp_ranks": report.total_dp_ranks,
        "global_tokens": report.global_tokens,
        "missing_grad_without_anchor": report.has_missing_rank_grad_without_anchor,
        "naive_avg_max_abs_err": report.naive_avg_max_abs_err,
        "corrected_avg_max_abs_err": report.corrected_avg_max_abs_err,
        "per_token_sum_max_abs_err": report.per_token_sum_max_abs_err,
    }
    return alloc_res, grad_res


def _build_demo_results() -> dict[str, object]:
    """Assemble all Section 3 & Section 6 walkthrough outputs."""
    dp_res, pack_res = _demo_dp_and_packing()
    alloc_res, grad_res = _demo_hetero_and_grad_sync()
    return {
        "frozen_pp": _demo_frozen_pp(),
        "dp_and_1f1b": dp_res,
        "dual_packing": pack_res,
        "hetero_allocation": alloc_res,
        "grad_sync": grad_res,
    }


def main() -> int:
    """Parse CLI args, run demo, print JSON, and save to output-dir if set."""
    parser = argparse.ArgumentParser(description="Run Chapter 14.03 CPU demo.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output dir")
    args = parser.parse_args()

    results = _build_demo_results()
    rendered = json.dumps(results, indent=2, ensure_ascii=False)
    print(rendered)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "results.json"
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
