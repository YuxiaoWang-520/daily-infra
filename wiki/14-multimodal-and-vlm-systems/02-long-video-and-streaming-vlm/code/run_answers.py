"""CLI verification and JSON evidence export for Section 14.02."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from answers import (
    EVSPruneSpec,
    MRoPESpec,
    StreamingPolicyConfig,
    StreamWorkloadConfig,
    VideoModelSpec,
    apply_mrope_rotary,
    compute_video_grid_and_kv_bytes,
    evs_prune_and_recompute_mrope,
    sample_qwen2vl_frame_indices,
    simulate_long_video_strategies,
)


def _run_sampling_demo(spec: VideoModelSpec) -> dict[str, Any]:
    """Demonstrate 60s @ 24fps -> 2fps sampling and 3D Conv Tube KV size."""
    sampled_60s = sample_qwen2vl_frame_indices(
        total_frames_num=1440,
        original_fps=24.0,
        target_fps=2.0,
    )
    grid_60s, tokens_60s, kv_bytes_60s = compute_video_grid_and_kv_bytes(
        len(sampled_60s), 392, 672, spec
    )
    return {
        "sampled_frames": len(sampled_60s),
        "first_5_indices": sampled_60s[:5],
        "last_5_indices": sampled_60s[-5:],
        "grid_thw": list(grid_60s),
        "merged_video_tokens": tokens_60s,
        "kv_cache_mib": round(kv_bytes_60s / (1024**2), 3),
    }


def _run_evs_demo() -> dict[str, Any]:
    """Demonstrate concrete 16-frame 56x56 EVS pruning and M-RoPE recomputation."""
    torch.manual_seed(42)
    t_grid, h_grid, w_grid = 8, 4, 4
    embeds = torch.zeros(t_grid, 2, 2, 16, dtype=torch.float32)
    embeds[:] = torch.tensor([1.0, 0.0] + [0.0] * 14)
    motion_vec = torch.tensor([0.0, 1.0] + [0.0] * 14)
    embeds[2, 0, 1] = motion_vec
    embeds[4, 1, 0] = motion_vec
    embeds[6, 1, 1] = motion_vec
    embeds += 1e-3 * torch.randn_like(embeds)
    flat_embeds = embeds.reshape(t_grid * 4, 16)

    evs_spec = EVSPruneSpec(
        spatial_merge_size=2,
        pruning_rate=0.5,
        prefix_len=5,
        suffix_len=3,
        tokens_per_second=2.0,
        second_per_grid_t=1.0,
    )
    mask, pruned_embeds, recomputed_pos, delta = evs_prune_and_recompute_mrope(
        flat_embeds, (t_grid, h_grid, w_grid), evs_spec
    )
    return {
        "grid_thw": [t_grid, h_grid, w_grid],
        "total_video_tokens": int(flat_embeds.shape[0]),
        "retained_video_tokens": int(pruned_embeds.shape[0]),
        "frame0_all_retained": bool(mask[:4].all().item()),
        "retained_t_coords": recomputed_pos[0, 5:-3].tolist(),
        "retained_h_coords": recomputed_pos[1, 5:-3].tolist(),
        "retained_w_coords": recomputed_pos[2, 5:-3].tolist(),
        "suffix_positions": recomputed_pos[0, -3:].tolist(),
        "mrope_position_delta": delta,
    }


def _run_mrope_checks() -> dict[str, float]:
    """Verify 1D RoPE equivalence for text across chunked and interleaved M-RoPE."""
    torch.manual_seed(42)
    q_demo = torch.randn(4, 2, 128)
    k_demo = torch.randn(4, 2, 128)
    pos_1d = torch.tensor([0, 1, 2, 3])
    pos_3d = pos_1d.unsqueeze(0).expand(3, -1)

    q1, k1 = apply_mrope_rotary(
        q_demo, k_demo, pos_1d, MRoPESpec((16, 24, 24), interleaved=False)
    )
    q3, k3 = apply_mrope_rotary(
        q_demo, k_demo, pos_3d, MRoPESpec((16, 24, 24), interleaved=False)
    )
    q3i, k3i = apply_mrope_rotary(
        q_demo, k_demo, pos_3d, MRoPESpec((24, 20, 20), interleaved=True)
    )
    return {
        "text_1d_equiv_max_diff": float(
            max((q1 - q3).abs().max().item(), (k1 - k3).abs().max().item())
        ),
        "text_interleaved_equiv_max_diff": float(
            max((q1 - q3i).abs().max().item(), (k1 - k3i).abs().max().item())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Section 14.02 CPU demonstrations and export JSON results."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="Directory where results.json will be written.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    spec = VideoModelSpec()
    strategies = simulate_long_video_strategies(
        spec, StreamWorkloadConfig(), StreamingPolicyConfig()
    )
    summary: dict[str, Any] = {
        "sampling_and_tube_60s": _run_sampling_demo(spec),
        "evs_concrete_example": _run_evs_demo(),
        "mrope_checks": _run_mrope_checks(),
        "streaming_1h_simulation": {
            name: asdict(res) for name, res in strategies.items()
        },
    }

    out_path = args.output_dir / "results.json"
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
