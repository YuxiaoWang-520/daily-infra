"""Export reproducible CPU verification results for Section 08.03."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from answers import (
    AWQConfig,
    GPTQConfig,
    HardwareSpec,
    W4A16Layout,
    analyze_w4a16_roofline,
    awq_search_scales,
    build_toy_4x4_problem,
    gptq_quantize_layer,
    layer_output_mse,
    quantize_dequantize_groupwise,
)


def _run_toy_4x4_walkthrough() -> dict[str, object]:
    w, x_cal, x_ood = build_toy_4x4_problem()
    rtn_q, rtn_scales, _ = quantize_dequantize_groupwise(
        w, bits=4, group_size=4, symmetric=True
    )
    rtn_in_mse = layer_output_mse(w, rtn_q, x_cal)
    rtn_ood_mse = layer_output_mse(w, rtn_q, x_ood)

    gptq_no_act = gptq_quantize_layer(
        w,
        x_cal,
        GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=False),
    )
    gptq_act = gptq_quantize_layer(
        w,
        x_cal,
        GPTQConfig(bits=4, group_size=4, symmetric=True, actorder=True),
    )
    gptq_g2_dyn = gptq_quantize_layer(
        w,
        x_cal,
        GPTQConfig(
            bits=4, group_size=2, symmetric=True, actorder=True, static_groups=False
        ),
    )
    gptq_g2_static = gptq_quantize_layer(
        w,
        x_cal,
        GPTQConfig(
            bits=4, group_size=2, symmetric=True, actorder=True, static_groups=True
        ),
    )
    awq_sym = awq_search_scales(
        w, x_cal, AWQConfig(bits=4, group_size=4, symmetric=True, grid_size=20)
    )

    hessian = (2.0 / float(x_cal.shape[1])) * (x_cal @ x_cal.T)
    return {
        "weight": np.round(w, 6).tolist(),
        "hessian_diag": np.round(np.diag(hessian), 6).tolist(),
        "activation_mean_abs": np.round(awq_sym.activation_magnitude, 6).tolist(),
        "rtn_group_scales": np.round(rtn_scales[:, 0], 6).tolist(),
        "in_distribution_mse": {
            "rtn_int4_sym_g4": rtn_in_mse,
            "gptq_desc_act_false_g4": gptq_no_act.output_mse,
            "gptq_desc_act_true_g4": gptq_act.output_mse,
            "awq_sym_g4": awq_sym.output_mse,
        },
        "ood_correlation_flip_mse": {
            "rtn_int4_sym_g4": rtn_ood_mse,
            "gptq_desc_act_false_g4": layer_output_mse(w, gptq_no_act.q_weight, x_ood),
            "gptq_desc_act_true_g4": layer_output_mse(w, gptq_act.q_weight, x_ood),
            "awq_sym_g4": layer_output_mse(w, awq_sym.q_weight_effective, x_ood),
        },
        "gptq_g2_actorder_comparison": {
            "dynamic_g_idx": gptq_g2_dyn.g_idx.tolist(),
            "dynamic_mse": gptq_g2_dyn.output_mse,
            "static_groups_g_idx": gptq_g2_static.g_idx.tolist(),
            "static_groups_mse": gptq_g2_static.output_mse,
        },
        "awq_details": {
            "best_alpha": awq_sym.best_alpha,
            "scales_per_channel": np.round(awq_sym.scales_per_channel, 6).tolist(),
            "salient_channel_index": awq_sym.salient_channel_index,
            "salient_channel_scale": awq_sym.salient_channel_scale,
            "salient_group_delta_ratio": awq_sym.salient_group_delta_ratio,
            "salient_predicted_error_factor": awq_sym.salient_predicted_error_factor,
        },
    }


def _run_scaled_layer_benchmark() -> dict[str, object]:
    """Run a synthetic 32x128 layer with 2% salient channels and correlations."""
    rng = np.random.default_rng(20261202)
    d_row, d_col, n_samples = 32, 128, 256
    w = rng.standard_normal((d_row, d_col)) * 0.15

    # Correlated 8-channel blocks + 2 salient channels (~1.56%) with 12x magnitude.
    z = rng.standard_normal((d_col, n_samples))
    corr = np.eye(d_col)
    for start in range(0, d_col, 8):
        block = np.full((8, 8), 0.75)
        np.fill_diagonal(block, 1.0)
        corr[start : start + 8, start : start + 8] = block
    x = np.linalg.cholesky(corr) @ z
    x[15, :] *= 12.0
    x[111, :] *= 12.0

    gptq_no_act = gptq_quantize_layer(
        w, x, GPTQConfig(bits=4, group_size=32, symmetric=True, actorder=False)
    )
    gptq_static = gptq_quantize_layer(
        w,
        x,
        GPTQConfig(
            bits=4, group_size=32, symmetric=True, actorder=True, static_groups=True
        ),
    )
    gptq_dyn = gptq_quantize_layer(
        w,
        x,
        GPTQConfig(
            bits=4, group_size=32, symmetric=True, actorder=True, static_groups=False
        ),
    )
    awq_sym = awq_search_scales(
        w, x, AWQConfig(bits=4, group_size=32, symmetric=True, grid_size=20)
    )
    awq_asym = awq_search_scales(
        w, x, AWQConfig(bits=4, group_size=32, symmetric=False, grid_size=20)
    )

    return {
        "shape": [d_row, d_col],
        "num_samples": n_samples,
        "group_size": 32,
        "salient_channels": [15, 111],
        "rtn_sym_mse": gptq_no_act.rtn_output_mse,
        "gptq_desc_act_false_mse": gptq_no_act.output_mse,
        "gptq_static_groups_mse": gptq_static.output_mse,
        "gptq_dynamic_actorder_mse": gptq_dyn.output_mse,
        "awq_sym_best_alpha": awq_sym.best_alpha,
        "awq_sym_mse": awq_sym.output_mse,
        "awq_sym_salient_scale": awq_sym.salient_channel_scale,
        "awq_sym_delta_ratio": awq_sym.salient_group_delta_ratio,
        "awq_sym_error_factor": awq_sym.salient_predicted_error_factor,
        "rtn_asym_mse": awq_asym.rtn_output_mse,
        "awq_asym_best_alpha": awq_asym.best_alpha,
        "awq_asym_mse": awq_asym.output_mse,
    }


def _run_roofline_scenarios() -> dict[str, object]:
    batch_grid = [1, 4, 16, 32, 64, 128, 160, 256, 512, 1024]
    layout_awq_g128 = W4A16Layout(
        bits=4, group_size=128, scale_bytes=2, has_zero_point=True, zero_point_bits=4
    )
    layout_gptq_sym_g128 = W4A16Layout(
        bits=4, group_size=128, scale_bytes=2, has_zero_point=False, zero_point_bits=0
    )

    ref_a = HardwareSpec(
        name="Illustrative-300T-2000GBs-Ideal",
        peak_fp16_tflops=300.0,
        hbm_bandwidth_gbs=2000.0,
        dequant_compute_overhead=0.0,
    )
    ref_a_deq = HardwareSpec(
        name="Illustrative-300T-2000GBs-Deq15pct",
        peak_fp16_tflops=300.0,
        hbm_bandwidth_gbs=2000.0,
        dequant_compute_overhead=0.15,
    )
    ref_b_deq = HardwareSpec(
        name="Illustrative-989T-3350GBs-Deq25pct",
        peak_fp16_tflops=989.0,
        hbm_bandwidth_gbs=3350.0,
        dequant_compute_overhead=0.25,
    )

    return {
        "note": (
            "Analytical Roofline lower-bound estimates only, "
            "NOT measured GPU benchmarks."
        ),
        "layer_shape": {"in_features": 4096, "out_features": 4096},
        "effective_bytes_per_param": {
            "fp16": 2.0,
            "w4a16_sym_g128": layout_gptq_sym_g128.effective_bytes_per_param(4096),
            "w4a16_asym_g128": layout_awq_g128.effective_bytes_per_param(4096),
            "w4a16_asym_g32": W4A16Layout(
                bits=4,
                group_size=32,
                scale_bytes=2,
                has_zero_point=True,
                zero_point_bits=4,
            ).effective_bytes_per_param(4096),
        },
        "ref_300t_ideal": asdict(
            analyze_w4a16_roofline(ref_a, 4096, 4096, batch_grid, layout_awq_g128)
        ),
        "ref_300t_deq15": asdict(
            analyze_w4a16_roofline(ref_a_deq, 4096, 4096, batch_grid, layout_awq_g128)
        ),
        "ref_989t_deq25": asdict(
            analyze_w4a16_roofline(ref_b_deq, 4096, 4096, batch_grid, layout_awq_g128)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    if out_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {out_dir}")
    out_file = out_dir / "results.json"
    if out_file.is_symlink():
        raise ValueError(f"Refusing to write through symlinked target: {out_file}")

    report = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "toy_4x4": _run_toy_4x4_walkthrough(),
        "scaled_32x128": _run_scaled_layer_benchmark(),
        "roofline_estimates": _run_roofline_scenarios(),
    }
    serialized = (
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with out_file.open("x", encoding="utf-8") as stream:
        stream.write(serialized)

    print(f"Saved {out_file} from deterministic CPU experiments.")


if __name__ == "__main__":
    main()
