"""Export reproducible CPU experiment evidence for Section 08.02 without overwriting."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from answers import (
    FloatArray,
    RotationConfig,
    SmoothQuantConfig,
    apply_randomized_hadamard,
    compute_smoothquant_scales,
    crest_factor_stats,
    error_metrics,
    evaluate_hadamard_rotation,
    evaluate_online_rotation_vs_smoothquant,
    evaluate_smoothquant_sweep,
    fwht,
    make_rademacher_signs,
    quantize_symmetric_int,
    simulate_integer_linear,
)


def _hand_worked_smoothquant(
    x: FloatArray,
    w: FloatArray,
    y_ref: FloatArray,
) -> tuple[dict[str, object], dict[str, object]]:
    """Compute naive INT8 and SmoothQuant (alpha=0.5) numbers on the 2x4 example."""
    q_naive, s_naive = quantize_symmetric_int(x, bits=8, axis=1)
    y_naive = simulate_integer_linear(x, w, bits=8)
    naive_mse, naive_rel = error_metrics(y_ref, y_naive)
    naive_dict: dict[str, object] = {
        "x_scales": s_naive[:, 0].tolist(),
        "x_q": q_naive.tolist(),
        "x_dequant": (q_naive.astype(np.float64) * s_naive).tolist(),
        "y_q": y_naive.tolist(),
        "mse": naive_mse,
        "rel_l2": naive_rel,
    }

    scales = compute_smoothquant_scales(x, w, alpha=0.5)
    x_smooth, w_smooth = x / scales, scales[:, None] * w
    q_smooth, s_smooth = quantize_symmetric_int(x_smooth, bits=8, axis=1)
    y_smooth = simulate_integer_linear(x_smooth, w_smooth, bits=8)
    smooth_mse, smooth_rel = error_metrics(y_ref, y_smooth)
    smooth_dict: dict[str, object] = {
        "scales": scales.tolist(),
        "x_smooth": x_smooth.tolist(),
        "w_smooth": w_smooth.tolist(),
        "x_scales": s_smooth[:, 0].tolist(),
        "x_q": q_smooth.tolist(),
        "x_dequant": (q_smooth.astype(np.float64) * s_smooth).tolist(),
        "y_q": y_smooth.tolist(),
        "fp_equiv_max_diff": float(np.max(np.abs((x_smooth @ w_smooth) - y_ref))),
        "mse": smooth_mse,
        "rel_l2": smooth_rel,
    }
    return naive_dict, smooth_dict


def _hand_worked_hadamard(x: FloatArray) -> dict[str, object]:
    """Compute 4D Hadamard spike flattening and deterministic vs. randomized checks."""
    spike = np.array([[64.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    spike_h = fwht(spike, normalize=True)
    tok0_h = fwht(x[:1], normalize=True)
    uniform = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    signs_4 = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    return {
        "spike_in": spike[0].tolist(),
        "spike_after_H4": spike_h[0].tolist(),
        "spike_crest_before": crest_factor_stats(spike).mean,
        "spike_crest_after": crest_factor_stats(spike_h).mean,
        "token0_after_H4": tok0_h[0].tolist(),
        "uniform_after_deterministic_H4": fwht(uniform, normalize=True)[0].tolist(),
        "uniform_after_randomized_H4": apply_randomized_hadamard(
            uniform, signs_4, inverse=False
        )[0].tolist(),
    }


def _hand_worked_demo() -> dict[str, object]:
    """Reproduce every number from the 4-channel hand-worked example in README.md."""
    x = np.array(
        [[64.0, 1.0, -0.5, 0.25], [-56.0, -0.5, 1.0, -1.0]],
        dtype=np.float64,
    )
    w = np.array(
        [[0.5, -1.0], [1.0, 0.5], [-0.5, 1.0], [1.0, -0.5]],
        dtype=np.float64,
    )
    y_ref = x @ w
    naive_dict, smooth_dict = _hand_worked_smoothquant(x, w, y_ref)
    return {
        "y_ref": y_ref.tolist(),
        "naive_int8": naive_dict,
        "smoothquant_alpha_0_5": smooth_dict,
        "hadamard_4d": _hand_worked_hadamard(x),
    }


def _run_scenario_a() -> dict[str, object]:
    """Scenario A: systematic channel-wise outliers before RMSNorm + Linear."""
    rng = np.random.default_rng(42)
    tokens, in_dim, out_dim = 64, 256, 128
    h_raw = rng.normal(0.0, 1.0, size=(tokens, in_dim))
    h_raw[:, :2] *= 15.0
    norm_gamma = rng.uniform(0.8, 1.2, size=(in_dim,))
    norm_gamma[:2] *= 2.0
    weight = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(in_dim, out_dim))
    signs = make_rademacher_signs(in_dim, seed=2026)

    sq8_cfg = SmoothQuantConfig(alphas=(0.0, 0.25, 0.5, 0.75, 1.0), bits=8)
    sq4_cfg = SmoothQuantConfig(alphas=(0.0, 0.5, 0.75, 1.0), bits=4)
    rot_cfg = RotationConfig(bits_list=(8, 4))
    return {
        "shape": {
            "M": tokens,
            "K": in_dim,
            "N": out_dim,
            "outlier_channels": 2,
            "pre_norm_outlier_scale": 15.0,
            "gamma_boost": 2.0,
        },
        "smoothquant_w8a8_sweep": asdict(
            evaluate_smoothquant_sweep(h_raw, norm_gamma, weight, config=sq8_cfg)
        ),
        "smoothquant_w4a4_sweep": asdict(
            evaluate_smoothquant_sweep(h_raw, norm_gamma, weight, config=sq4_cfg)
        ),
        "hadamard_rotation": asdict(
            evaluate_hadamard_rotation(h_raw, norm_gamma, weight, signs, config=rot_cfg)
        ),
    }


def _run_scenario_b() -> dict[str, object]:
    """Scenario B: post-SwiGLU token-varying spikes across shifting channels."""
    rng = np.random.default_rng(77)
    tokens, in_dim, out_dim = 64, 256, 128
    x_post_swiglu = rng.normal(0.0, 1.0, size=(tokens, in_dim))
    for t in range(tokens):
        x_post_swiglu[t, (t * 3) % in_dim] += 25.0 * (1.0 if t % 2 == 0 else -1.0)
    weight = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(in_dim, out_dim))
    signs = make_rademacher_signs(in_dim, seed=314)
    cmp = evaluate_online_rotation_vs_smoothquant(
        x_post_swiglu, weight, signs, alpha=0.5, bits_list=(8, 4)
    )
    return {
        "shape": {"M": tokens, "K": in_dim, "N": out_dim, "spike_amplitude": 25.0},
        "comparison": asdict(cmp),
    }


def _build_report() -> dict[str, object]:
    """Assemble full structured CPU benchmark report."""
    return {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "hand_worked_4ch": _hand_worked_demo(),
        "synthetic_experiments": {
            "scenario_a_systematic_channel_outliers": _run_scenario_a(),
            "scenario_b_token_varying_post_swiglu_spikes": _run_scenario_b(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, compute CPU experiments, and write ``results.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir

    if out_dir.is_symlink():
        print(f"Refusing symlinked --output-dir: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "results.json"
    if out_file.is_symlink():
        print(f"Refusing symlinked output target: {out_file}", file=sys.stderr)
        return 1

    payload = (
        json.dumps(_build_report(), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    try:
        with out_file.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError:
        print(f"Refusing to overwrite existing report: {out_file}", file=sys.stderr)
        return 1

    print("Saved results.json from actual CPU experiments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
