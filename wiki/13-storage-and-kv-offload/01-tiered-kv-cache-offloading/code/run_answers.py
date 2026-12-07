"""CLI demonstration script for Section 13.01 tiered KV cache offloading."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from answers import (
    PrefixPreservingTieredCache,
    analyze_offload_vs_recompute,
    compute_rolling_chunk_hashes,
    find_crossover_seq_len,
    pack_paged_kv_to_2ltd_chunk,
    simulate_lazy_offload_vs_eager,
    unpack_2ltd_chunk_to_paged_kv,
)
from exercises import (
    EvictionAwareConfig,
    LazyOffloadStepEvent,
    PrefillAndTransferSpec,
)


def _demo_exercise_1() -> dict[str, object]:
    """Run Exercise 1: paged-to-2LTD packing, rolling hash, and tiered LRU."""
    torch.manual_seed(7)
    num_blocks, num_layers, block_size, num_kv_heads, head_dim = 32, 4, 16, 8, 16
    chunk_size = 256
    block_ids = [29, 3, 17, 0, 24, 11, 7, 15, 22, 1, 19, 8, 30, 4, 13, 27]
    src_paged = torch.randn(
        (num_blocks, 2, num_layers, block_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
    )
    chunk_2ltd = pack_paged_kv_to_2ltd_chunk(
        src_paged, block_ids, block_size, chunk_size
    )
    dst_paged = torch.zeros_like(src_paged)
    unpack_2ltd_chunk_to_paged_kv(
        chunk_2ltd, dst_paged, block_ids, block_size, num_kv_heads, head_dim
    )
    bit_exact = all(torch.equal(src_paged[bid], dst_paged[bid]) for bid in block_ids)

    tokens = list(range(1050))
    hashes = compute_rolling_chunk_hashes(tokens, chunk_size=256)
    truncated_hashes = compute_rolling_chunk_hashes(tokens[16:], chunk_size=256)
    truncation_hits = sum(
        1 for a, b in zip(hashes, truncated_hashes, strict=False) if a == b
    )

    cache = PrefixPreservingTieredCache(l1_capacity=4, l2_capacity=4)
    cache.admit(hashes)
    cache.admit([b"hot-system-prompt"])
    l1_hex = [k.hex()[:8] for k in cache.l1_keys()]
    l2_hex = [k.hex()[:8] for k in cache.l2_keys()]
    lookup_res = cache.lookup_prefix(hashes, pin_in_l1=True, promote_l2=True)
    cache.unpin(cache.pinned_keys())

    return {
        "chunk_2ltd_shape": list(chunk_2ltd.shape),
        "bit_exact_roundtrip": bit_exact,
        "complete_chunks": len(hashes),
        "truncation_prefix_hits": truncation_hits,
        "l1_after_admit_4_chunks_lru_to_mru": l1_hex,
        "l2_after_admit_4_chunks": l2_hex,
        "lookup_after_promotion": asdict(lookup_res),
    }


def _demo_exercise_2() -> dict[str, object]:
    """Run Exercise 2: offload-vs-recompute crossover and lazy offload savings."""
    base_kwargs = {
        "num_layers": 32,
        "hidden_size": 4096,
        "num_q_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 14336,
    }
    spec_pcie5 = PrefillAndTransferSpec(
        **base_kwargs,
        link_bandwidth_bps=5.0e10,
        io_launch_latency_s=5.0e-6,
    )
    spec_slow_net = PrefillAndTransferSpec(
        **base_kwargs,
        link_bandwidth_bps=4.0e9,
        io_launch_latency_s=2.0e-5,
    )
    spec_nvme = PrefillAndTransferSpec(
        **base_kwargs,
        link_bandwidth_bps=7.0e9,
        io_launch_latency_s=1.5e-5,
    )

    free_q = list(range(16))
    lazy_events = [
        LazyOffloadStepEvent(
            new_allocations=4,
            new_computed_block_ids=tuple(range(100, 116)),
        ),
        LazyOffloadStepEvent(
            new_allocations=4,
            reused_block_ids=tuple(range(100, 108)),
            new_computed_block_ids=tuple(range(116, 124)),
        ),
        LazyOffloadStepEvent(
            new_allocations=6,
            reused_block_ids=tuple(range(100, 108)),
            new_computed_block_ids=(),
        ),
        LazyOffloadStepEvent(
            new_allocations=6,
            reused_block_ids=tuple(range(100, 108)),
            new_computed_block_ids=(),
        ),
    ]
    lazy_cmp = simulate_lazy_offload_vs_eager(
        free_q,
        lazy_events,
        block_bytes=2 * 32 * 8 * 128 * 2 * 16,
        config=EvictionAwareConfig(horizon_steps=2.5, max_drain_per_step=32),
    )

    return {
        "32k_page_64KiB_offload": asdict(
            analyze_offload_vs_recompute(
                32_768, 0, spec_pcie5, transfer_granularity_bytes=65_536
            )
        ),
        "32k_chunk_32MiB_offload": asdict(
            analyze_offload_vs_recompute(32_768, 0, spec_pcie5)
        ),
        "32k_prefix_plus_4k_suffix_layerwise": asdict(
            analyze_offload_vs_recompute(32_768, 4096, spec_pcie5)
        ),
        "crossover_tokens_32gbps": find_crossover_seq_len(
            spec_slow_net, min_tokens=1024, max_tokens=524_288, step_tokens=1024
        ),
        "crossover_tokens_7GBps_nvme": find_crossover_seq_len(
            spec_nvme, min_tokens=1024, max_tokens=524_288, step_tokens=1024
        ),
        "lazy_vs_eager_offload": asdict(lazy_cmp),
    }


def run_demo() -> dict[str, object]:
    """Run both exercises' reference demonstrations and collect JSON results."""
    return {
        "exercise_1": _demo_exercise_1(),
        "exercise_2": _demo_exercise_2(),
    }


def main() -> None:
    """Parse optional --output-dir and print JSON summary."""
    parser = argparse.ArgumentParser(
        description="Run Section 13.01 CPU reference solutions."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    results = run_demo()
    payload = json.dumps(results, indent=2)
    print(payload)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
