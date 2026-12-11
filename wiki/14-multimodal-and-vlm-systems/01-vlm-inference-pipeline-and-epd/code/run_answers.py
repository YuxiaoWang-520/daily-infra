"""CLI demo script for Section 14.01 VLM inference pipeline & EPD experiments."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    EncoderCacheSimulator,
    MixedRequestSpec,
    PlaceholderSpec,
    ScheduledRequestInput,
    ServingNodeConfig,
    compute_dynamic_grid_and_tokens,
    compute_mm_prefix_block_hashes,
    gather_chunked_mm_embeddings,
    pack_patches_and_build_cu_seqlens,
    schedule_step_with_encoder_budget,
    simulate_colocated_vs_epd,
)


def _demo_exercise_1() -> dict[str, object]:
    grids = {
        "224x224": compute_dynamic_grid_and_tokens(224, 224),
        "448x448": compute_dynamic_grid_and_tokens(448, 448),
        "1008x672": compute_dynamic_grid_and_tokens(1008, 672),
    }
    img_a = torch.arange(4 * 4, dtype=torch.float32).reshape(4, 4, 1)
    img_b = torch.arange(100, 108, dtype=torch.float32).reshape(2, 4, 1)
    packed, _, cu_seqlens = pack_patches_and_build_cu_seqlens([img_a, img_b])

    prompt = torch.tensor([10, 99, 99, 99, 99, 99, 11], dtype=torch.long)
    is_embed = torch.tensor([False, True, True, True, False], dtype=torch.bool)
    ph = PlaceholderSpec(mm_hash="doc_cover_v1", offset=1, length=5, is_embed=is_embed)
    vocab = torch.zeros((120, 2), dtype=torch.float32)
    cache = {"doc_cover_v1": torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])}
    _, mask_chunk1 = gather_chunked_mm_embeddings(prompt, [ph], cache, vocab, (0, 4))
    _, mask_chunk2 = gather_chunked_mm_embeddings(prompt, [ph], cache, vocab, (4, 7))

    tokens = [10, 99, 99, 99, 99, 11, 12, 13]
    hash_a = compute_mm_prefix_block_hashes(
        tokens, [PlaceholderSpec("img_a", 1, 4)], block_size=4
    )
    hash_b = compute_mm_prefix_block_hashes(
        tokens, [PlaceholderSpec("img_b", 1, 4)], block_size=4
    )
    return {
        "dynamic_grids": grids,
        "cu_seqlens": cu_seqlens.tolist(),
        "first_merged_2x2_group": packed.view(-1, 4)[0].tolist(),
        "chunk1_mm_mask": mask_chunk1.tolist(),
        "chunk2_mm_mask": mask_chunk2.tolist(),
        "prefix_hash_img_a_blk0": hash_a[0],
        "prefix_hash_img_b_blk0": hash_b[0],
    }


def _demo_exercise_2() -> dict[str, object]:
    mgr = EncoderCacheSimulator(cache_size=1200)
    req_multi = ScheduledRequestInput(
        request_id="req_1",
        num_tokens=1600,
        num_computed_tokens=0,
        placeholders=(
            PlaceholderSpec("img_sys", offset=10, length=256),
            PlaceholderSpec("img_page1", offset=300, length=1024),
        ),
    )
    dec_first = schedule_step_with_encoder_budget(
        mgr,
        req_multi,
        requested_new_tokens=600,
        encoder_compute_budget=1024,
        disable_chunked_mm_input=True,
    )

    cfg = ServingNodeConfig(
        total_hbm_gib=80.0,
        mme_weights_gib=3.0,
        llm_weights_gib=16.0,
        vit_peak_act_gib=12.0,
        kv_bytes_per_token=131072,
        vit_tflops=300.0,
        prefill_tflops=300.0,
        decode_step_ms=25.0,
        ec_transfer_gbps=200.0,
        embed_dim=3584,
    )
    workload = [
        MixedRequestSpec("req_text_0", 0.0, 256, (), 0.0, 1500.0),
        MixedRequestSpec("req_mm_1", 2.0, 128, (1024,) * 8, 4500.0, 12000.0),
        MixedRequestSpec("req_mm_2", 10.0, 128, (1024,) * 4, 4500.0, 6000.0),
        MixedRequestSpec("req_text_3", 15.0, 256, (), 0.0, 1500.0),
    ]
    epd_1w = simulate_colocated_vs_epd(cfg, workload, num_encoder_workers=1)
    epd_4w = simulate_colocated_vs_epd(cfg, workload, num_encoder_workers=4)

    return {
        "scheduler_partial_chunk_rollback": {
            "scheduled_input_ids": list(dec_first.scheduled_input_ids),
            "scheduled_new_tokens": dec_first.scheduled_new_tokens,
            "remaining_encoder_budget": dec_first.remaining_encoder_budget,
        },
        "colocated": asdict(epd_1w["colocated"]),
        "epd_1_worker": asdict(epd_1w["epd"]),
        "epd_4_workers_irp": asdict(epd_4w["epd"]),
    }


def run_demo(output_dir: Path | None = None) -> dict[str, object]:
    """Run both Section 14.01 CPU demonstrations and optionally write JSON."""
    payload: dict[str, object] = {
        "exercise_1": _demo_exercise_1(),
        "exercise_2": _demo_exercise_2(),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "results.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 14.01 VLM/EPD CPU demos.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    result = run_demo(args.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
