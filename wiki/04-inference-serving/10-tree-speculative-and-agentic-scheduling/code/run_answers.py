"""CLI runner exporting reproducible CPU verification results for Section 04.10."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from answers import (
    build_dynamic_draft_tree,
    build_tree_attention_mask,
    compact_accepted_kv_slots,
    evaluate_tool_wait_breakeven,
    evaluate_tree_verify_roofline,
    find_tree_crossover_batch_size,
    simulate_async_agentic_schedule,
    verify_tree_lossless,
)
from exercises import (
    AgenticScheduleConfig,
    AgenticTurnWorkload,
    DynamicDraftTree,
    HardwareSpec,
    TreeVerifyMode,
)


class MonteCarloEntry(TypedDict):
    """Summary stats for one tree verification mode."""

    empirical_step1: list[float]
    target_step1: list[float]
    tv_distance: float
    mean_emitted_tokens: float


class Exercise1Payload(TypedDict):
    """Structured output for Exercise 1 verification."""

    tree_nodes: list[dict[str, object]]
    positions: list[int]
    qlen_mask: list[list[bool]]
    mask_bytes: dict[str, int]
    monte_carlo: dict[str, MonteCarloEntry]
    kv_compaction: dict[str, object]


class Exercise2Payload(TypedDict):
    """Structured output for Exercise 2 verification."""

    roofline_tree_48_sweep: list[dict[str, object]]
    crossover_batch_48_nodes: int | None
    crossover_batch_16_nodes: int | None
    agentic_sim: dict[str, dict[str, object]]
    tool_wait_policy_32k: dict[str, object]


class RunAllPayload(TypedDict):
    """Top-level JSON schema exported by run_answers.py."""

    generated_at: str
    exercise1: Exercise1Payload
    exercise2: Exercise2Payload


def _shanghai_iso_now() -> str:
    tz: tzinfo
    try:
        tz = ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=8))
    return datetime.now(tz).isoformat(timespec="seconds")


def _check_no_symlink_ancestors(target_dir: Path) -> None:
    cur = target_dir
    while True:
        if cur.is_symlink():
            raise ValueError(f"Refusing to traverse symlink directory: {cur}")
        if cur.parent == cur or cur.exists():
            break
        cur = cur.parent


def _prepare_output_file(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {path}")
    _check_no_symlink_ancestors(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError(f"Refusing to write inside symlink dir: {path.parent}")


def _write_text_nofollow(path: Path, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)


def _toy_proposer(path: tuple[int, ...], depth: int) -> list[tuple[int, float]]:
    if depth == 1:
        return [(1, 0.45), (2, 0.35), (0, 0.12)]
    if depth == 2 and path[-1] == 1:
        return [(0, 0.50), (2, 0.30)]
    if depth == 2 and path[-1] == 2:
        return [(1, 0.60), (0, 0.25)]
    return [(0, 0.40), (1, 0.35)]


def _tree_monte_carlo(
    tree: DynamicDraftTree,
    target_probs: list[list[float]],
    trials: int = 120_000,
) -> dict[str, MonteCarloEntry]:
    p_root = target_probs[0]
    results: dict[str, MonteCarloEntry] = {}
    cases: list[tuple[str, TreeVerifyMode, float, float, int]] = [
        ("target_only_lossless", "target_only_tree", 1.0, 1.0, 42),
        ("relaxed_lossy_threshold", "target_only_tree", 0.30, 0.80, 43),
        ("buggy_independent", "buggy_naive_independent_tree", 1.0, 1.0, 44),
    ]

    for label, mode, t_single, t_acc, seed in cases:
        rng = random.Random(seed)
        counts = [0, 0, 0, 0]
        total_emitted = 0
        for _ in range(trials):
            res = verify_tree_lossless(
                tree,
                target_probs,
                rng,
                mode=mode,
                threshold_single=t_single,
                threshold_acc=t_acc,
            )
            counts[res.emitted_tokens[0]] += 1
            total_emitted += len(res.emitted_tokens)
        emp = [c / trials for c in counts]
        tv = 0.5 * math.fsum(abs(e - p) for e, p in zip(emp, p_root, strict=True))
        results[label] = {
            "empirical_step1": [round(x, 6) for x in emp],
            "target_step1": p_root,
            "tv_distance": round(tv, 6),
            "mean_emitted_tokens": round(total_emitted / trials, 4),
        }
    return results


def run_all() -> RunAllPayload:
    """Run deterministic Exercise 1 and Exercise 2 experiments."""
    tree = build_dynamic_draft_tree(
        root_token=0,
        proposer=_toy_proposer,
        topk=2,
        num_steps=2,
        max_verify_nodes=6,
    )
    layout = build_tree_attention_mask(tree.nodes, prefix_len=7)
    vocab_probs = [
        [0.10, 0.45, 0.35, 0.10],
        [0.50, 0.10, 0.30, 0.10],
        [0.20, 0.55, 0.15, 0.10],
        [0.40, 0.25, 0.25, 0.10],
        [0.30, 0.30, 0.20, 0.20],
        [0.35, 0.45, 0.10, 0.10],
    ]
    mc_summary = _tree_monte_carlo(tree, vocab_probs)
    compact = compact_accepted_kv_slots(
        verify_slot_ids=[100, 101, 102, 103, 104, 105],
        accepted_indices=[0, 2, 5],
        kv_store={
            100: "kv_root",
            101: "kv_b1",
            102: "kv_b2",
            103: "kv_b1_0",
            104: "kv_b1_2",
            105: "kv_b2_1",
        },
    )

    hw = HardwareSpec(
        target_params=14e9,
        bytes_per_param=2,
        effective_tflops=512.0,
        effective_bw_gbps=2560.0,
        draft_param_ratio=0.05,
    )
    roofline_sweep = [
        asdict(
            evaluate_tree_verify_roofline(
                hw,
                batch_size=b,
                tree_nodes=48,
                draft_steps=5,
                draft_topk=4,
                expected_accept_len=4.2,
            )
        )
        for b in (1, 4, 8, 16, 32, 64)
    ]
    crossover_48 = find_tree_crossover_batch_size(
        hw, tree_nodes=48, draft_steps=5, draft_topk=4, expected_accept_len=4.2
    )
    crossover_16 = find_tree_crossover_batch_size(
        hw, tree_nodes=16, draft_steps=4, draft_topk=2, expected_accept_len=3.4
    )

    workloads = [
        AgenticTurnWorkload(
            req_id=f"req-{i}",
            prompt_tokens=2048,
            turn1_decode_tokens=30,
            tool_wait_steps=15,
            turn2_decode_tokens=15,
            step_accept_tokens=3,
            spec_draft_k=4,
            start_step=0 if i < 2 else 12,
        )
        for i in range(4)
    ]
    sim_pin = simulate_async_agentic_schedule(
        workloads,
        AgenticScheduleConfig(
            kv_budget_blocks=540,
            block_size=16,
            async_scheduling=True,
            grammar_constrained=False,
            store_trigger="none",
            guard_committed_cap=True,
            pin_during_tool_wait=True,
        ),
    )
    sim_pin_tight = simulate_async_agentic_schedule(
        workloads,
        AgenticScheduleConfig(
            kv_budget_blocks=320,
            block_size=16,
            async_scheduling=True,
            grammar_constrained=False,
            store_trigger="none",
            guard_committed_cap=True,
            pin_during_tool_wait=True,
        ),
    )
    sim_offload_guarded = simulate_async_agentic_schedule(
        workloads,
        AgenticScheduleConfig(
            kv_budget_blocks=320,
            block_size=16,
            async_scheduling=True,
            grammar_constrained=False,
            store_trigger="on_preemption",
            guard_committed_cap=True,
            pin_during_tool_wait=False,
        ),
    )
    sim_offload_unguarded = simulate_async_agentic_schedule(
        workloads,
        AgenticScheduleConfig(
            kv_budget_blocks=260,
            block_size=16,
            async_scheduling=True,
            grammar_constrained=False,
            store_trigger="on_preemption",
            guard_committed_cap=False,
            pin_during_tool_wait=False,
        ),
    )
    sim_grammar = simulate_async_agentic_schedule(
        workloads,
        AgenticScheduleConfig(
            kv_budget_blocks=320,
            block_size=16,
            async_scheduling=True,
            grammar_constrained=True,
            store_trigger="on_preemption",
            guard_committed_cap=True,
            pin_during_tool_wait=False,
        ),
    )
    tool_policy_32k = evaluate_tool_wait_breakeven(
        context_tokens=32_768,
        kv_bytes_per_token=131_072,
        offload_bw_gbps=50.0,
        prefill_tps=22_000.0,
        tool_wait_s=10.0,
        arrival_rate_rps=2.0,
    )

    return {
        "generated_at": _shanghai_iso_now(),
        "exercise1": {
            "tree_nodes": [asdict(n) for n in tree.nodes],
            "positions": list(layout.positions),
            "qlen_mask": [list(row) for row in layout.qlen_mask],
            "mask_bytes": {
                "full_mask_bytes": layout.full_mask_bytes,
                "qlen_mask_bytes": layout.qlen_mask_bytes,
                "bitpacked_mask_bytes": layout.bitpacked_mask_bytes,
            },
            "monte_carlo": mc_summary,
            "kv_compaction": {
                "compacted_slots": list(compact.compacted_slots),
                "freed_slots": list(compact.freed_slots),
                "move_count": compact.move_count,
                "compacted_kv": compact.compacted_kv,
            },
        },
        "exercise2": {
            "roofline_tree_48_sweep": roofline_sweep,
            "crossover_batch_48_nodes": crossover_48,
            "crossover_batch_16_nodes": crossover_16,
            "agentic_sim": {
                "pin_ample_hbm": asdict(sim_pin),
                "pin_tight_hbm": asdict(sim_pin_tight),
                "offload_guarded": asdict(sim_offload_guarded),
                "offload_unguarded": asdict(sim_offload_unguarded),
                "grammar_constrained_async": asdict(sim_grammar),
            },
            "tool_wait_policy_32k": asdict(tool_policy_32k),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Export Exercise 1 and 2 CPU results to JSON and print a concise summary."""
    parser = argparse.ArgumentParser(
        description="Run Section 04.10 verification suite."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="Directory where results.json will be written.",
    )
    args = parser.parse_args(argv)
    payload = run_all()
    out_file = args.output_dir / "results.json"
    _prepare_output_file(out_file)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _write_text_nofollow(out_file, serialized)
    print(f"Wrote {out_file}")
    print(json.dumps(payload["exercise1"]["monte_carlo"], indent=2))
    print(
        "crossover_batch_48_nodes =", payload["exercise2"]["crossover_batch_48_nodes"]
    )
    print(
        "crossover_batch_16_nodes =", payload["exercise2"]["crossover_batch_16_nodes"]
    )
    print("agentic_sim =", json.dumps(payload["exercise2"]["agentic_sim"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
