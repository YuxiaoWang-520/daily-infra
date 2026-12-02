"""Run Section 08.04 CPU experiments and export structured evidence to results.json."""

from __future__ import annotations

import argparse
import json
import math
import platform
import struct
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import (
    E4M3FN_SPEC,
    E5M2_SPEC,
    build_synthetic_spike_workload,
    compare_fp8_int8_point_errors,
    decode_fp8_byte,
    encode_fp8_byte,
    simulate_accumulation_promotion,
    simulate_fp8_scaling_sequence,
)


def _sign_bit(x: float) -> int:
    bits = int(struct.unpack(">Q", struct.pack(">d", x))[0])
    return (bits >> 63) & 1


def _verify_all_256_summary() -> dict[str, dict[str, int | float]]:
    raw = torch.arange(256, dtype=torch.uint8)
    summary: dict[str, dict[str, int | float]] = {}
    for fmt, dt, spec in (
        ("e4m3fn", torch.float8_e4m3fn, E4M3FN_SPEC),
        ("e5m2", torch.float8_e5m2, E5M2_SPEC),
    ):
        t_vals = raw.view(dt).to(torch.float32)
        decode_matches = 0
        roundtrip_finite_matches = 0
        finite_count = 0
        for b in range(256):
            v_py = decode_fp8_byte(b, fmt)
            v_pt = float(t_vals[b].item())
            if math.isnan(v_py) and math.isnan(v_pt):
                if _sign_bit(v_py) == ((b >> 7) & 1):
                    decode_matches += 1
            elif v_py == v_pt and math.copysign(1.0, v_py) == math.copysign(1.0, v_pt):
                decode_matches += 1
            if math.isfinite(v_py):
                finite_count += 1
                if encode_fp8_byte(v_py, fmt) == b:
                    roundtrip_finite_matches += 1
        summary[fmt] = {
            "total_bytes": 256,
            "decode_matches_pytorch": decode_matches,
            "finite_codepoints": finite_count,
            "finite_roundtrip_matches": roundtrip_finite_matches,
            "max_finite": spec.max_finite,
            "min_normal": spec.min_normal,
            "min_subnormal": spec.min_subnormal,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing results.json in --output-dir.",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write into symlink directory: {out_dir}")
    out_path = out_dir / "results.json"
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write to symlink output file: {out_path}")
    if not args.overwrite and out_path.exists():
        raise FileExistsError(
            f"{out_path} already exists; pass --overwrite to replace."
        )

    acts, weight = build_synthetic_spike_workload()
    strategies = {
        "delayed_max_m0": simulate_fp8_scaling_sequence(
            acts, weight, "delayed", history_len=4, margin=0, amax_algo="max"
        ),
        "delayed_max_m2": simulate_fp8_scaling_sequence(
            acts, weight, "delayed", history_len=4, margin=2, amax_algo="max"
        ),
        "delayed_recent_m0": simulate_fp8_scaling_sequence(
            acts, weight, "delayed", history_len=4, margin=0, amax_algo="most_recent"
        ),
        "dynamic_per_token": simulate_fp8_scaling_sequence(
            acts, weight, "dynamic_per_token"
        ),
        "blockwise_1x128_128x128_f32": simulate_fp8_scaling_sequence(
            acts, weight, "blockwise", block_size=128, power_of_2_scale=False
        ),
        "blockwise_1x128_128x128_pow2": simulate_fp8_scaling_sequence(
            acts, weight, "blockwise", block_size=128, power_of_2_scale=True
        ),
    }

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "exercise_1_codec_audit": _verify_all_256_summary(),
        "exercise_1_point_comparison": compare_fp8_int8_point_errors(
            (0.05, 1.5, 400.0), int8_amax=400.0
        ),
        "exercise_2_workload": {
            "num_steps": len(acts),
            "activation_shape": list(acts[0].shape),
            "weight_shape": list(weight.shape),
            "step_amaxes": [round(float(x.abs().amax().item()), 6) for x in acts],
        },
        "exercise_2_strategies": strategies,
        "accumulation_promotion_demo": simulate_accumulation_promotion(
            k_dim=4096, promote_interval=128, narrow_mantissa_bits=13
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with out_path.open(mode, encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")

    print("Saved results.json from actual CPU FP8 experiments.")
    print("Step-3 (spike) comparison:")
    for name, rows in strategies.items():
        r = rows[3]
        print(
            f"  {name:30s} | clip={r['clip_count']:4d} "
            f"| underflow={r['underflow_count']:4d} "
            f"| rel_l2={r['output_rel_l2_error']:.6f}"
        )


if __name__ == "__main__":
    main()
