"""CLI runner that executes section 11.05 exercises and exports JSON safely."""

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
    build_exhaustive_gemm_configs,
    plan_gemm_epilogue_and_backends,
    plan_mix_order_reduction,
    prune_gemm_configs,
    run_pytorch_cpu_probe,
)
from exercises import (
    BackendPolicies,
    GemmProblem,
    GemmTileConfig,
    MixOrderProblem,
    PruneOptions,
    make_a100_target,
    make_h100_target,
    make_mi300x_target,
)


class Exercise1Payload(TypedDict):
    """Serialized outputs for Exercise 1 (GEMM Epilogue & Backend Competition)."""

    large_gemm_4096_hopper: dict[str, object]
    medium_gemm_512_ampere_no_evt: dict[str, object]
    skinny_k_decompose_k: dict[str, object]
    reduction_epilogue_cutlass_fallback: dict[str, object]


class Exercise2Payload(TypedDict):
    """Serialized outputs for Exercise 2 (Mix-Order Reduction & Multi-Arch Pruning)."""

    mix_order_admitted_8192x4096: dict[str, object]
    mix_order_rejected_l2_1024x4096: dict[str, object]
    mix_order_row_groups_b200: dict[str, object]
    exhaustive_pool_pruning_hopper: dict[str, object]
    hopper_smem_addmm_vs_mm: dict[str, object]
    rocm_kpack_pruning: dict[str, object]


class RunAllPayload(TypedDict):
    """Top-level JSON schema written to evidence/runs/cpu/results.json."""

    exercise1_gemm_epilogue_and_backends: Exercise1Payload
    exercise2_mix_order_and_pruning: Exercise2Payload
    pytorch_live_probe: PyTorchProbePayload


def _check_no_symlink_ancestors(target_dir: Path) -> None:
    """Reject symlinks along target_dir and its ancestors (resolve /var on macOS)."""
    if target_dir.is_symlink():
        raise ValueError(f"refusing symlink output directory: {target_dir}")
    abs_target = target_dir if target_dir.is_absolute() else (Path.cwd() / target_dir)
    for parent in abs_target.parents:
        if parent.is_symlink():
            raise ValueError(f"refusing symlink ancestor directory: {parent}")


def _write_text_nofollow(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via mkstemp + fchmod + os.replace."""
    if path.is_symlink():
        raise ValueError(f"refusing symlink target file: {path}")
    _check_no_symlink_ancestors(path.parent)

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    fd_owned = False
    try:
        os.fchmod(tmp_fd, 0o644)
        fh = os.fdopen(tmp_fd, "w", encoding="utf-8")
        fd_owned = True
        with fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if not fd_owned:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def _build_exercise1_payload() -> Exercise1Payload:
    h100 = make_h100_target()
    a100 = make_a100_target()
    policies = BackendPolicies()

    p_large = GemmProblem(
        m=4096,
        n=4096,
        k=4096,
        dtype_bytes=2,
        epilogue="bias_silu_residual",
        epilogue_extra_reads_bytes=4096 * 2 + 4096 * 4096 * 2,
        epilogue_writes_bytes=4096 * 4096 * 2,
    )
    p_medium = GemmProblem(
        m=512,
        n=2048,
        k=1024,
        dtype_bytes=2,
        epilogue="bias_silu_residual",
        epilogue_extra_reads_bytes=2048 * 2 + 512 * 2048 * 2,
        epilogue_writes_bytes=512 * 2048 * 2,
    )
    p_skinny_k = GemmProblem(
        m=32,
        n=64,
        k=16384,
        dtype_bytes=2,
        epilogue="bias_silu_residual",
        epilogue_extra_reads_bytes=64 * 2 + 32 * 64 * 2,
        epilogue_writes_bytes=32 * 64 * 2,
    )
    p_row_red = GemmProblem(
        m=1024,
        n=2048,
        k=2048,
        dtype_bytes=2,
        epilogue="row_reduction",
        epilogue_extra_reads_bytes=0,
        epilogue_writes_bytes=1024 * 2,
    )
    return {
        "large_gemm_4096_hopper": dataclasses.asdict(
            plan_gemm_epilogue_and_backends(p_large, h100, policies)
        ),
        "medium_gemm_512_ampere_no_evt": dataclasses.asdict(
            plan_gemm_epilogue_and_backends(p_medium, a100, policies)
        ),
        "skinny_k_decompose_k": dataclasses.asdict(
            plan_gemm_epilogue_and_backends(p_skinny_k, h100, policies)
        ),
        "reduction_epilogue_cutlass_fallback": dataclasses.asdict(
            plan_gemm_epilogue_and_backends(p_row_red, h100, policies)
        ),
    }


def _build_exercise2_payload() -> Exercise2Payload:
    h100 = make_h100_target()
    mi300x = make_mi300x_target()

    mor_admitted = plan_mix_order_reduction(
        MixOrderProblem(nrow=8192, ncol=4096, dtype_bytes=2), sm_count=h100.sm_count
    )
    mor_rejected = plan_mix_order_reduction(
        MixOrderProblem(nrow=1024, ncol=4096, dtype_bytes=2), sm_count=h100.sm_count
    )
    mor_row_groups = plan_mix_order_reduction(
        MixOrderProblem(nrow=65536, ncol=256, dtype_bytes=2, row_groups=16),
        sm_count=148,
    )

    exhaustive = build_exhaustive_gemm_configs()
    exh_summary = prune_gemm_configs(
        exhaustive, h100, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=True)
    )

    probe_tiles = (
        GemmTileConfig(block_m=128, block_n=256, block_k=64, num_stages=3, num_warps=8),
        GemmTileConfig(block_m=128, block_n=256, block_k=64, num_stages=4, num_warps=8),
    )
    smem_mm = prune_gemm_configs(
        probe_tiles, h100, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=True)
    )
    smem_addmm = prune_gemm_configs(
        probe_tiles, h100, PruneOptions(dtype_bytes=2, op_name="addmm", use_tma=True)
    )

    rocm_tiles = (
        GemmTileConfig(
            block_m=64, block_n=64, block_k=16, num_stages=2, num_warps=4, kpack=2
        ),
        GemmTileConfig(
            block_m=128, block_n=128, block_k=64, num_stages=2, num_warps=8, kpack=2
        ),
    )
    rocm_summary = prune_gemm_configs(
        rocm_tiles, mi300x, PruneOptions(dtype_bytes=2, op_name="mm", use_tma=False)
    )

    return {
        "mix_order_admitted_8192x4096": dataclasses.asdict(mor_admitted),
        "mix_order_rejected_l2_1024x4096": dataclasses.asdict(mor_rejected),
        "mix_order_row_groups_b200": dataclasses.asdict(mor_row_groups),
        "exhaustive_pool_pruning_hopper": {
            "total_candidates": exh_summary.total_candidates,
            "kept_count": exh_summary.kept_count,
            "rejected_by_reason": dict(exh_summary.rejected_by_reason),
        },
        "hopper_smem_addmm_vs_mm": {
            "mm_kept": smem_mm.kept_count,
            "mm_smem_bytes": [o.est_smem_bytes for o in smem_mm.outcomes],
            "addmm_kept": smem_addmm.kept_count,
            "addmm_smem_bytes": [o.est_smem_bytes for o in smem_addmm.outcomes],
        },
        "rocm_kpack_pruning": {
            "kept_count": rocm_summary.kept_count,
            "rejected_by_reason": dict(rocm_summary.rejected_by_reason),
        },
    }


def run_all() -> RunAllPayload:
    """Run all section 11.05 exercises and live PyTorch CPU checks."""
    return {
        "exercise1_gemm_epilogue_and_backends": _build_exercise1_payload(),
        "exercise2_mix_order_and_pruning": _build_exercise2_payload(),
        "pytorch_live_probe": run_pytorch_cpu_probe(),
    }


def main() -> int:
    """CLI entry point that prints summary metrics and writes results.json."""
    parser = argparse.ArgumentParser(description="Run section 11.05 exercises.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json.",
    )
    args = parser.parse_args()
    payload = run_all()

    ex1 = payload["exercise1_gemm_epilogue_and_backends"]
    ex2 = payload["exercise2_mix_order_and_pruning"]
    large_4096 = ex1["large_gemm_4096_hopper"]
    medium_512 = ex1["medium_gemm_512_ampere_no_evt"]
    skinny_k = ex1["skinny_k_decompose_k"]
    mor_8192 = ex2["mix_order_admitted_8192x4096"]
    exh_h100 = ex2["exhaustive_pool_pruning_hopper"]
    print(
        f"Exercise1 large_4096 winner={large_4096['winner_backend']} "
        f"| medium_512 winner={medium_512['winner_backend']} "
        f"| skinny_k decompose_k={skinny_k['use_decompose_k']}"
    )
    print(
        f"Exercise2 mix_order_8192x4096 split={mor_8192['split_size']} "
        f"saved_bytes={mor_8192['saved_hbm_bytes']} "
        f"| exhaustive_kept={exh_h100['kept_count']}/"
        f"{exh_h100['total_candidates']}"
    )
    print(f"Live PyTorch CPU probe: {payload['pytorch_live_probe']}")

    if args.output_dir is not None:
        _check_no_symlink_ancestors(args.output_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_file = args.output_dir / "results.json"
        _write_text_nofollow(out_file, json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
