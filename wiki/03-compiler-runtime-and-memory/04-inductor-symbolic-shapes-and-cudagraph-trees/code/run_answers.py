"""CLI runner that executes section 03.04 exercises and exports JSON results safely."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import TypedDict

from answers import (
    PyTorchProbePayload,
    evaluate_unbacked_branch,
    plan_inductor_fusion_and_indexing,
    run_pytorch_symbolic_probe,
    simulate_cudagraph_trees,
    simulate_symbolic_shape_sequence,
)
from exercises import CUDAGraphStepEvent, DimensionSpec, SchedulerNodeSpec


class Exercise1Payload(TypedDict):
    """Serialized outputs for Exercise 1 (Symbolic Shapes & Unbacked SymInts)."""

    dynamic_01_trap: list[dict[str, object]]
    mark_unbacked_sequence: list[dict[str, object]]
    unbacked_branch_error: dict[str, object]
    unbacked_branch_checked: dict[str, object]
    unbacked_branch_where: dict[str, object]


class Exercise2Payload(TypedDict):
    """Serialized outputs for Exercise 2 (Inductor Fusion, Indexing, CUDAGraphTrees)."""

    fusion_plan: dict[str, object]
    sample_modular_offset: int
    cudagraph_tree_branching: dict[str, object]
    cudagraph_rerecord_limit: dict[str, object]


class RunAllPayload(TypedDict):
    """Top-level JSON schema written to evidence/runs/cpu/results.json."""

    exercise1_symbolic_shapes: Exercise1Payload
    exercise2_inductor_and_cudagraph_trees: Exercise2Payload
    pytorch_live_probe: PyTorchProbePayload


def _check_no_symlink_ancestors(target_dir: Path) -> None:
    """Reject symlinks along target_dir and its existing ancestors before mkdir."""
    if target_dir.is_symlink():
        raise ValueError(f"refusing symlink output directory: {target_dir}")
    for parent in target_dir.parents:
        if parent.is_symlink():
            raise ValueError(f"refusing symlink ancestor directory: {parent}")


def _write_text_nofollow(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file without following symlinks."""
    if path.is_symlink():
        raise ValueError(f"refusing symlink target file: {path}")
    _check_no_symlink_ancestors(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(tmp_fd)
    os.unlink(tmp_name)
    tmp_path = Path(tmp_name)
    fd = os.open(tmp_path, flags, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)


def _build_exercise1_payload() -> Exercise1Payload:
    """Execute Exercise 1 symbolic shape and unbacked SymInt models."""
    seq_dyn = (
        (DimensionSpec(2, "dynamic"), DimensionSpec(4, "static")),
        (DimensionSpec(4, "dynamic"), DimensionSpec(4, "static")),
        (DimensionSpec(1, "dynamic"), DimensionSpec(4, "static")),
        (DimensionSpec(5, "dynamic"), DimensionSpec(4, "static")),
    )
    seq_unbacked = (
        (DimensionSpec(2, "unbacked"), DimensionSpec(4, "static")),
        (DimensionSpec(4, "unbacked"), DimensionSpec(4, "static")),
        (DimensionSpec(1, "unbacked"), DimensionSpec(4, "static")),
        (DimensionSpec(5, "unbacked"), DimensionSpec(4, "static")),
    )
    return {
        "dynamic_01_trap": [
            dataclasses.asdict(r)
            for r in simulate_symbolic_shape_sequence(seq_dyn, specialize_zero_one=True)
        ],
        "mark_unbacked_sequence": [
            dataclasses.asdict(r)
            for r in simulate_symbolic_shape_sequence(seq_unbacked)
        ],
        "unbacked_branch_error": dataclasses.asdict(evaluate_unbacked_branch(">", 0)),
        "unbacked_branch_checked": dataclasses.asdict(
            evaluate_unbacked_branch(">", 0, check_lower_bound=1)
        ),
        "unbacked_branch_where": dataclasses.asdict(
            evaluate_unbacked_branch(">", 0, use_torch_where=True)
        ),
    }


def _build_exercise2_payload() -> Exercise2Payload:
    """Execute Exercise 2 Inductor fusion, indexing, and CUDAGraphTrees models."""
    ir_nodes = (
        SchedulerNodeSpec(
            name="op0_mm",
            op_kind="extern",
            iter_ranges=("s0", 16),
            reduce_ranges=(),
            reads=("x", "w"),
            writes=("buf0",),
            bytes_per_elem=2,
        ),
        SchedulerNodeSpec(
            name="op1_max",
            op_kind="reduction",
            iter_ranges=("s0",),
            reduce_ranges=(16,),
            reads=("buf0",),
            writes=("buf1",),
            bytes_per_elem=2,
        ),
        SchedulerNodeSpec(
            name="op2_sum",
            op_kind="reduction",
            iter_ranges=("s0",),
            reduce_ranges=(16,),
            reads=("buf0",),
            writes=("buf2",),
            bytes_per_elem=2,
        ),
        SchedulerNodeSpec(
            name="op3_epilogue",
            op_kind="pointwise",
            iter_ranges=("s0",),
            reduce_ranges=(),
            reads=("buf1", "buf2"),
            writes=("out",),
            bytes_per_elem=2,
        ),
    )
    fusion_plan, sample_offset = plan_inductor_fusion_and_indexing(
        ir_nodes,
        sym_bindings={"s0": 64},
        tensor_shape=(4, 8, 16),
        tensor_strides=(128, 16, 1),
        sample_xindex=19,
    )
    branch_events = (
        CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
        CUDAGraphStepEvent("G2", (4, 8), (0x2000,)),
        CUDAGraphStepEvent("G4", (4, 8), (0x3000,)),
        CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
        CUDAGraphStepEvent("G2", (4, 8), (0x2000,)),
        CUDAGraphStepEvent("G4", (4, 8), (0x3000,)),
        CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
        CUDAGraphStepEvent("G3", (4, 8), (0x4000,)),
        CUDAGraphStepEvent("G1", (4, 8), (0x1000,)),
        CUDAGraphStepEvent("G3", (4, 8), (0x4000,)),
        CUDAGraphStepEvent("G4", (4, 8), (0x5000,)),
    )
    limit_events = (
        CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
        CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
        CUDAGraphStepEvent("F", (4, 8), (0x1000,)),
        CUDAGraphStepEvent("F", (8, 8), (0x1000,)),
        CUDAGraphStepEvent("F", (2, 8), (0x1000,)),
    )
    return {
        "fusion_plan": dataclasses.asdict(fusion_plan),
        "sample_modular_offset": sample_offset,
        "cudagraph_tree_branching": dataclasses.asdict(
            simulate_cudagraph_trees(branch_events)
        ),
        "cudagraph_rerecord_limit": dataclasses.asdict(
            simulate_cudagraph_trees(limit_events, rerecord_limit=2)
        ),
    }


def build_all_results() -> RunAllPayload:
    """Run all section 03.04 models and live PyTorch CPU probes."""
    return {
        "exercise1_symbolic_shapes": _build_exercise1_payload(),
        "exercise2_inductor_and_cudagraph_trees": _build_exercise2_payload(),
        "pytorch_live_probe": run_pytorch_symbolic_probe(),
    }


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, execute labs, and write results.json."""
    parser = argparse.ArgumentParser(description="Run section 03.04 CPU experiments.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="Directory to write results.json into.",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    _check_no_symlink_ancestors(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "results.json"

    payload = build_all_results()
    _write_text_nofollow(
        out_file, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )

    ex1 = payload["exercise1_symbolic_shapes"]
    ex2 = payload["exercise2_inductor_and_cudagraph_trees"]
    live = payload["pytorch_live_probe"]
    print(f"PyTorch live version: {live['torch_version']}")
    print(f"Live dynamic=True calls: {live['dynamic_true_calls']}")
    print(f"Live mark_unbacked calls: {live['mark_unbacked_calls']}")
    print(
        f"Exercise 1 dynamic 0/1 compiles: "
        f"{[r['compile_count'] for r in ex1['dynamic_01_trap']]}"
    )
    print(
        f"Exercise 2 fusion groups: {ex2['fusion_plan']['fused_groups']}, "
        f"saved HBM bytes={ex2['fusion_plan']['saved_hbm_bytes']}, "
        f"ModularIndexing(xindex=19)={ex2['sample_modular_offset']}"
    )
    tree = ex2["cudagraph_tree_branching"]
    print(
        f"Exercise 2 CUDAGraphTree nodes={tree['total_nodes_recorded']}, "
        f"pool_checkpoints={tree['pool_checkpoints']}, "
        f"metadata_bytes={tree['graph_metadata_bytes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
