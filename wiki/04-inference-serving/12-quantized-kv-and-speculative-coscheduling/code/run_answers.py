"""CLI verification script for 04.12 CPU experiments and JSON evidence export."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from answers import (
    compute_kv_bytes_per_token,
    evaluate_dual_boundary_step,
    find_optimal_spec_config,
    optimize_vllm_adaptive_draft_budget,
    quantize_nvfp4_block16,
    simulate_adaptive_ema_controller,
    simulate_quantized_draft_acceptance,
)
from exercises import (
    AdaptiveSlotConfig,
    DualBoundaryPoint,
    HardwareSpec,
    ModelServingSpec,
    SpecScheduleCandidate,
)

_DARWIN_SYSTEM_SYMLINK_PARENTS = (
    frozenset({Path("/var"), Path("/tmp"), Path("/etc")})
    if sys.platform == "darwin"
    else frozenset()
)


class ResultsPayload(TypedDict):
    """Strict JSON schema for 04.12 CPU verification evidence."""

    kv_bytes_per_token_70b_tp8: Dict[str, int]
    short_context_s512_comparison: List[Dict[str, object]]
    long_context_s32k_sweep: List[Dict[str, object]]
    magicdec_sparse_draft_kv_sweep: List[Dict[str, object]]
    sglang_adaptive_ema_trace: List[Dict[str, object]]
    nvfp4_lm_head_compression: Dict[str, object]
    vllm_adaptive_budget_sweep: List[Dict[str, object]]
    quantized_draft_vs_target_fidelity: Dict[str, object]


def _check_no_symlink_path(target: Path) -> None:
    """Reject symlinks (including dangling symlinks) along target and user ancestors."""
    if target.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {target}")
    for parent in target.parents:
        if parent in _DARWIN_SYSTEM_SYMLINK_PARENTS:
            continue
        if parent.is_symlink():
            raise ValueError(f"Refusing to traverse symlink parent: {parent}")


def _write_text_nofollow(path: Path, text: str) -> None:
    """Write UTF-8 text safely without following symlinks on parent or target."""
    _check_no_symlink_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_no_symlink_path(path)
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    dir_fd = os.open(path.parent, dir_flags)
    try:
        file_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_TRUNC
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(path.name, file_flags, 0o644, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)


def _point_to_dict(pt: DualBoundaryPoint) -> Dict[str, object]:
    return {
        "candidate": pt.candidate_name,
        "batch_size": pt.batch_size,
        "seq_len": pt.seq_len,
        "kv_bytes_per_token": pt.kv_bytes_per_token,
        "max_feasible_batch": pt.max_feasible_batch,
        "feasible": pt.feasible,
        "weight_read_ms": round(pt.weight_read_ms, 4),
        "kv_read_ms": round(pt.kv_read_ms, 4),
        "verify_mem_ms": round(pt.verify_mem_ms, 4),
        "verify_comp_ms": round(pt.verify_comp_ms, 4),
        "draft_ms": round(pt.draft_ms, 4),
        "verify_ms": round(pt.verify_ms, 4),
        "step_ms": round(pt.step_ms, 4),
        "throughput_tok_per_s": round(pt.throughput_tok_per_s, 2),
        "speedup_vs_ar": round(pt.speedup_vs_ar, 4),
        "bottleneck": pt.bottleneck,
    }


def _run_short_context_sweep(
    hw: HardwareSpec,
    candidates: Sequence[SpecScheduleCandidate],
) -> List[Dict[str, object]]:
    models = (
        ModelServingSpec("70B_TP8_BF16_KV_BF16", 8.75, 2.0, 1.0, 80, 1, 8, 128, "bf16"),
        ModelServingSpec(
            "70B_TP8_W4A16_KV_FP8", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8"
        ),
    )
    rows: List[Dict[str, object]] = []
    for model in models:
        for batch in (1, 4, 8, 16, 32):
            for cand in candidates:
                row = _point_to_dict(
                    evaluate_dual_boundary_step(hw, model, cand, batch, 512)
                )
                row["model"] = model.name
                rows.append(row)
    return rows


def _run_long_context_sweep(
    hw: HardwareSpec,
    candidates: Sequence[SpecScheduleCandidate],
) -> List[Dict[str, object]]:
    models = (
        ModelServingSpec(
            "70B_TP8_W4A16_KV_BF16", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "bf16"
        ),
        ModelServingSpec(
            "70B_TP8_W4A16_KV_FP8", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "fp8"
        ),
        ModelServingSpec(
            "70B_TP8_W4A16_KV_NVFP4", 8.75, 0.5625, 1.0, 80, 1, 8, 128, "nvfp4"
        ),
    )
    rows: List[Dict[str, object]] = []
    for model in models:
        for batch in (1, 8, 32, 48, 64, 96, 128, 160):
            for cand in candidates:
                pt = evaluate_dual_boundary_step(hw, model, cand, batch, 32768)
                if pt.feasible or cand.name == "ar_baseline":
                    row = _point_to_dict(pt)
                    row["model"] = model.name
                    rows.append(row)
            try:
                best = find_optimal_spec_config(hw, model, candidates, batch, 32768)
                best_row = _point_to_dict(best)
                best_row["model"] = model.name
                best_row["is_optimal_pick"] = True
                rows.append(best_row)
            except ValueError:
                pass
    return rows


def _run_magicdec_sweep(
    hw: HardwareSpec,
    candidates: Sequence[SpecScheduleCandidate],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for label, budget in (("full_draft_kv", None), ("sparse_draft_kv_512", 512)):
        model = ModelServingSpec(
            name=label,
            num_params_b=8.75,
            weight_bytes_per_param=0.5625,
            weight_compute_mult=1.0,
            num_layers=80,
            num_kv_heads_per_rank=1,
            num_q_heads_per_rank=8,
            head_dim=128,
            kv_format="fp8",
            draft_param_ratio=0.10,
            draft_kv_budget_tokens=budget,
        )
        for cand in candidates:
            row = _point_to_dict(evaluate_dual_boundary_step(hw, model, cand, 64, 32768))
            row["draft_policy"] = label
            rows.append(row)
    return rows


def _run_ema_and_quant_demos() -> Tuple[
    List[Dict[str, object]],
    Dict[str, object],
    List[Dict[str, object]],
    Dict[str, object],
]:
    slot_cfg = AdaptiveSlotConfig(
        candidate_steps=(0, 1, 3, 5, 7),
        ema_alpha=0.2,
        update_interval=3,
        warmup_batches=3,
        down_hysteresis=-0.25,
        up_hysteresis=0.0,
        ceiling_coeff=0.0,
    )
    accepts_seq = [[5, 5, 5]] * 6 + [[0, 0, 0]] * 16 + [[1, 1, 1]] * 3
    ema_trace = [
        {
            "step_idx": item.step_idx,
            "batch_avg_accept": round(item.batch_avg_accept, 4),
            "ema_accept_len": round(item.ema_accept_len, 4),
            "selected_steps": item.selected_steps,
            "switched": item.switched,
        }
        for item in simulate_adaptive_ema_controller(5, slot_cfg, accepts_seq)
    ]

    synth_weight = [
        [
            (((r * 17 + c * 31) % 97) - 48)
            / 24.0
            * (1.0 if (r + c) % 11 else 3.5)
            for c in range(64)
        ]
        for r in range(64)
    ]
    _, _, nvfp4_res = quantize_nvfp4_block16(synth_weight)
    nvfp4_summary: Dict[str, object] = {
        "rows": nvfp4_res.rows,
        "cols": nvfp4_res.cols,
        "global_scale": round(nvfp4_res.global_scale, 6),
        "packed_bytes": nvfp4_res.packed_bytes,
        "scale_bytes": nvfp4_res.scale_bytes,
        "total_bytes": nvfp4_res.total_bytes,
        "bf16_bytes": nvfp4_res.bf16_bytes,
        "compression_ratio": round(nvfp4_res.compression_ratio, 6),
        "rel_l2_error": round(nvfp4_res.rel_l2_error, 6),
    }

    verify_table = [
        1.2 + (0.05 * m if m <= 8 else 0.40 + 0.55 * (m - 8))
        for m in range(64)
    ]
    budget_rows: List[Dict[str, object]] = []
    for label, kv_cost in (
        ("bf16_kv_heavy", 0.00040),
        ("fp8_kv_medium", 0.00020),
        ("nvfp4_kv_light", 0.00012),
    ):
        dec = optimize_vllm_adaptive_draft_budget(
            num_non_draft_tokens=[1, 1, 1, 1],
            scheduled_drafts=[4, 4, 4, 4],
            confidences=[
                [0.95, 0.90, 0.85, 0.80],
                [0.85, 0.70, 0.50, 0.30],
                [0.60, 0.40, 0.20, 0.10],
                [0.40, 0.20, 0.10, 0.05],
            ],
            kv_lens=[16384, 16384, 16384, 16384],
            draft_cost_ms=1.2,
            verify_cost_table=verify_table,
            kv_cost_ms_per_token=kv_cost,
            max_total_logits=64,
        )
        budget_rows.append(
            {
                "regime": label,
                "kv_cost_ms_per_token": kv_cost,
                "draft_budget": dec.draft_budget,
                "admitted_drafts_per_req": list(dec.admitted_drafts_per_req),
                "estimated_accepted_tokens": round(dec.estimated_accepted_tokens, 4),
                "estimated_step_cost_ms": round(dec.estimated_step_cost_ms, 4),
                "best_tokens_per_ms": round(dec.best_tokens_per_ms, 4),
            }
        )

    p_true = [0.40, 0.35, 0.15, 0.10]
    q_draft = [0.34, 0.36, 0.18, 0.12]
    p_lossy = [0.55, 0.25, 0.12, 0.08]
    res_draft = simulate_quantized_draft_acceptance(
        p_true, q_draft, 100_000, seed=20261224
    )
    res_target = simulate_quantized_draft_acceptance(
        p_true, q_draft, 100_000, seed=20261224, quantized_target_probs=p_lossy
    )
    fidelity: Dict[str, object] = {
        "draft_quant_only_lossless": {
            "tv_distance": round(float(res_draft["tv_distance_vs_true_target"]), 6),
            "empirical_accept_rate": round(
                float(res_draft["empirical_accept_rate"]), 6
            ),
            "theoretical_accept_rate": round(
                float(res_draft["theoretical_accept_rate"]), 6
            ),
        },
        "target_head_quant_lossy": {
            "tv_distance": round(float(res_target["tv_distance_vs_true_target"]), 6),
            "empirical_accept_rate": round(
                float(res_target["empirical_accept_rate"]), 6
            ),
            "theoretical_accept_rate": round(
                float(res_target["theoretical_accept_rate"]), 6
            ),
        },
    }
    return ema_trace, nvfp4_summary, budget_rows, fidelity


def run_all_experiments() -> ResultsPayload:
    """Execute all 04.12 CPU models and return deterministic structured output."""
    hw = HardwareSpec(
        name="Synthetic_H100_class_TP8_per_rank",
        peak_bf16_tflops=512.0,
        hbm_bandwidth_gbps=2560.0,
        kv_hbm_budget_gib=60.0,
    )
    kv_bytes = {
        fmt: compute_kv_bytes_per_token(80, 1, 128, fmt)
        for fmt in ("bf16", "fp8", "fp8_per_token_head", "nvfp4")
    }
    candidates = (
        SpecScheduleCandidate("ar_baseline", 0, 1, 1.0),
        SpecScheduleCandidate("chain_k4", 4, 5, 3.1),
        SpecScheduleCandidate("tree_16", 4, 16, 3.5),
        SpecScheduleCandidate("tree_48", 5, 48, 4.2),
    )
    ema_trace, nvfp4_summary, budget_rows, fidelity = _run_ema_and_quant_demos()
    return {
        "kv_bytes_per_token_70b_tp8": kv_bytes,
        "short_context_s512_comparison": _run_short_context_sweep(hw, candidates),
        "long_context_s32k_sweep": _run_long_context_sweep(hw, candidates),
        "magicdec_sparse_draft_kv_sweep": _run_magicdec_sweep(hw, candidates),
        "sglang_adaptive_ema_trace": ema_trace,
        "nvfp4_lm_head_compression": nvfp4_summary,
        "vllm_adaptive_budget_sweep": budget_rows,
        "quantized_draft_vs_target_fidelity": fidelity,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for running 04.12 CPU experiments."""
    parser = argparse.ArgumentParser(description="Run 04.12 CPU simulations.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json safely.",
    )
    args = parser.parse_args(argv)
    payload = run_all_experiments()
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output_dir is not None:
        _write_text_nofollow(args.output_dir / "results.json", rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
