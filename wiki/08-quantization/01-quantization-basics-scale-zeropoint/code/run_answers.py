#!/usr/bin/env python3
"""Run all numerical examples and CPU verifications for Section 08.01."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver

import answers


@dataclass(frozen=True)
class RunMetadata:
    generated_at_utc: str
    python_version: str
    torch_version: str
    torch_git_version: str | None
    platform: str
    device: str


@dataclass(frozen=True)
class FourNumberModeResult:
    scale: float
    zero_point: int
    q: list[int]
    dequant: list[float]
    mse: float


@dataclass(frozen=True)
class FourNumberExampleReport:
    input: list[float]
    asymmetric_uint4: FourNumberModeResult
    symmetric_int4_restricted_7: FourNumberModeResult
    symmetric_int4_full_8: FourNumberModeResult


@dataclass(frozen=True)
class StrictlyPositiveCheck:
    include_zero_scale: float
    include_zero_zp: int
    pytorch_observer_scale: float
    pytorch_observer_zp: int
    no_zero_inclusion_scale: float
    no_zero_inclusion_zp: int
    no_zero_inclusion_q: list[int]
    no_zero_inclusion_mse: float
    no_zero_inclusion_zero_maps_to: float


@dataclass(frozen=True)
class SymmetricDenomCheck:
    default_m128_127_scale: float
    pytorch_default_scale: float
    default_pos_edge_dequant: float
    restricted_m127_127_scale: float
    pytorch_restricted_scale: float
    restricted_pos_edge_dequant: float


@dataclass(frozen=True)
class PyTorchObserverSubtletiesReport:
    strictly_positive_1_to_4_uint4: StrictlyPositiveCheck
    symmetric_qint8_127_5_vs_127: SymmetricDenomCheck


@dataclass(frozen=True)
class HundredElementUCurveReport:
    description: str
    minmax_1_40: answers.QuantizationErrorReport
    balanced_clip_0_70: answers.QuantizationErrorReport
    over_clip_0_35: answers.QuantizationErrorReport
    mse_grid: answers.QuantizationErrorReport


@dataclass(frozen=True)
class ModerateOutlierCalReport:
    minmax: answers.QuantizationErrorReport
    percentile_99_5: answers.QuantizationErrorReport
    percentile_99_9: answers.QuantizationErrorReport
    mse_grid: answers.QuantizationErrorReport
    mse_reduction_vs_minmax_ratio: float


@dataclass(frozen=True)
class ExtremeOutlierCalReport:
    minmax: answers.QuantizationErrorReport
    percentile_99_5: answers.QuantizationErrorReport
    mse_grid: answers.QuantizationErrorReport
    mse_reduction_vs_minmax_ratio: float
    minmax_actual_to_delta2_div_12_ratio: float


@dataclass(frozen=True)
class OutlierCalibration4096Report:
    moderate_outliers_3_5_to_4_2: ModerateOutlierCalReport
    extreme_outliers_7_2_to_9_5: ExtremeOutlierCalReport


@dataclass(frozen=True)
class UniformNoiseCheck:
    in_range_rounding_mse: float
    theoretical_delta2_div_12: float
    ratio_actual_to_theory: float


@dataclass(frozen=True)
class UniformNoiseGaussianReport:
    int8: UniformNoiseCheck
    int4: UniformNoiseCheck


@dataclass(frozen=True)
class GranularityEntry:
    scale_shape: list[int]
    mse: float
    max_abs_error: float


@dataclass(frozen=True)
class PyTorchNativeParityReport:
    per_tensor_observer_scale_close: bool
    per_tensor_observer_zp_equal: bool
    per_tensor_affine_exact_equal: bool
    per_tensor_affine_max_abs_diff: float
    per_channel_sym_exact_equal: bool
    per_channel_sym_max_abs_diff: float


@dataclass(frozen=True)
class IntegerMatmulCaseReport:
    has_data_dependent_cross_term: bool
    max_abs_diff_vs_dequant_ref: float
    max_abs_activation_sum_term: int
    max_abs_weight_sum_term: int
    constant_term_value: int


@dataclass(frozen=True)
class IntegerMatmulSuiteReport:
    asym_x_asym_w_per_tensor: IntegerMatmulCaseReport
    asym_x_sym_w_per_channel: IntegerMatmulCaseReport


@dataclass(frozen=True)
class ExperimentReport:
    metadata: RunMetadata
    example_4_numbers: FourNumberExampleReport
    pytorch_observer_subtleties: PyTorchObserverSubtletiesReport
    example_100_outlier_u_curve: HundredElementUCurveReport
    exercise2_outlier_calibration_4096: OutlierCalibration4096Report
    uniform_noise_heuristic_gaussian_8192: UniformNoiseGaussianReport
    granularity_comparison_2x8_int4: dict[str, GranularityEntry]
    effective_bits_per_weight: dict[str, answers.EffectiveBitwidthReport]
    pytorch_native_parity: PyTorchNativeParityReport
    exercise2_integer_matmul: IntegerMatmulSuiteReport


def _round_list(values: list[float], digits: int = 6) -> list[float]:
    return [round(v, digits) for v in values]


def _run_four_number_mode(
    x: torch.Tensor, *, symmetric: bool, restricted_symmetric: bool = True
) -> FourNumberModeResult:
    params = answers.compute_qparams(
        x, bits=4, symmetric=symmetric, restricted_symmetric=restricted_symmetric
    )
    q = answers.quantize_tensor(x, params)
    x_hat = answers.dequantize_tensor(q, params)
    q_list = [int(v) for v in q.tolist()]
    deq_list = [float(v) for v in x_hat.tolist()]
    return FourNumberModeResult(
        scale=float(params.scale.item()),
        zero_point=int(params.zero_point.item()),
        q=q_list,
        dequant=_round_list(deq_list, 6),
        mse=float((x_hat - x).pow(2).mean().item()),
    )


def _run_example_4_numbers() -> FourNumberExampleReport:
    x4 = torch.tensor([-0.20, 0.00, 0.60, 1.30], dtype=torch.float32)
    raw = [float(v) for v in x4.tolist()]
    return FourNumberExampleReport(
        input=_round_list(raw, 4),
        asymmetric_uint4=_run_four_number_mode(x4, symmetric=False),
        symmetric_int4_restricted_7=_run_four_number_mode(
            x4, symmetric=True, restricted_symmetric=True
        ),
        symmetric_int4_full_8=_run_four_number_mode(
            x4, symmetric=True, restricted_symmetric=False
        ),
    )


def _run_pytorch_observer_subtleties() -> PyTorchObserverSubtletiesReport:
    x_pos = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    p_inc = answers.compute_qparams(x_pos, bits=4, symmetric=False, include_zero=True)
    p_no = answers.compute_qparams(x_pos, bits=4, symmetric=False, include_zero=False)
    q_no = answers.quantize_tensor(x_pos, p_no)
    x_hat_no = answers.dequantize_tensor(q_no, p_no)
    zero_mapped = float(answers.fake_quantize_tensor(torch.tensor([0.0]), p_no).item())

    obs_pos = MinMaxObserver(
        dtype=torch.quint8, qscheme=torch.per_tensor_affine, quant_min=0, quant_max=15
    )
    obs_pos(x_pos)
    pt_pos_s, pt_pos_z = obs_pos.calculate_qparams()

    x_unit = torch.tensor([-1.0, 0.25, 0.5, 1.0], dtype=torch.float32)
    p_s128 = answers.compute_qparams(
        x_unit, bits=8, symmetric=True, restricted_symmetric=False
    )
    p_s127 = answers.compute_qparams(
        x_unit, bits=8, symmetric=True, restricted_symmetric=True
    )
    obs_s128 = MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    obs_s128(x_unit)
    pt_s128, _ = obs_s128.calculate_qparams()
    obs_s127 = MinMaxObserver(
        dtype=torch.qint8,
        qscheme=torch.per_tensor_symmetric,
        quant_min=-127,
        quant_max=127,
    )
    obs_s127(x_unit)
    pt_s127, _ = obs_s127.calculate_qparams()

    return PyTorchObserverSubtletiesReport(
        strictly_positive_1_to_4_uint4=StrictlyPositiveCheck(
            include_zero_scale=float(p_inc.scale.item()),
            include_zero_zp=int(p_inc.zero_point.item()),
            pytorch_observer_scale=float(pt_pos_s.item()),
            pytorch_observer_zp=int(pt_pos_z.item()),
            no_zero_inclusion_scale=float(p_no.scale.item()),
            no_zero_inclusion_zp=int(p_no.zero_point.item()),
            no_zero_inclusion_q=[int(v) for v in q_no.tolist()],
            no_zero_inclusion_mse=float((x_hat_no - x_pos).pow(2).mean().item()),
            no_zero_inclusion_zero_maps_to=zero_mapped,
        ),
        symmetric_qint8_127_5_vs_127=SymmetricDenomCheck(
            default_m128_127_scale=float(p_s128.scale.item()),
            pytorch_default_scale=float(pt_s128.item()),
            default_pos_edge_dequant=float(
                answers.fake_quantize_tensor(x_unit, p_s128)[-1].item()
            ),
            restricted_m127_127_scale=float(p_s127.scale.item()),
            pytorch_restricted_scale=float(pt_s127.item()),
            restricted_pos_edge_dequant=float(
                answers.fake_quantize_tensor(x_unit, p_s127)[-1].item()
            ),
        ),
    )


def _run_example_100_outlier_u_curve() -> HundredElementUCurveReport:
    x100 = torch.tensor([0.30] * 50 + [-0.30] * 49 + [1.40], dtype=torch.float32)
    return HundredElementUCurveReport(
        description=("50 of +0.30, 49 of -0.30, 1 outlier of +1.40 (INT4 sym [-7, 7])"),
        minmax_1_40=answers.calibrate_clipping_range(
            x100, bits=4, symmetric=True, method="minmax"
        ),
        balanced_clip_0_70=answers.evaluate_clipping_range(
            x100, alpha=-0.70, beta=0.70, bits=4, symmetric=True
        ),
        over_clip_0_35=answers.evaluate_clipping_range(
            x100, alpha=-0.35, beta=0.35, bits=4, symmetric=True
        ),
        mse_grid=answers.calibrate_clipping_range(
            x100, bits=4, symmetric=True, method="mse_grid", num_grid_steps=100
        ),
    )


def _run_outlier_calibration_4096() -> OutlierCalibration4096Report:
    gen = torch.Generator().manual_seed(42)
    x_mod = torch.randn(4096, generator=gen, dtype=torch.float32) * 0.25
    x_mod[0], x_mod[1], x_mod[2], x_mod[3] = 4.2, -3.8, 3.5, -4.0

    mod_mm = answers.calibrate_clipping_range(
        x_mod, bits=4, symmetric=True, method="minmax"
    )
    mod_p995 = answers.calibrate_clipping_range(
        x_mod, bits=4, symmetric=True, method="percentile", percentile=99.5
    )
    mod_p999 = answers.calibrate_clipping_range(
        x_mod, bits=4, symmetric=True, method="percentile", percentile=99.9
    )
    mod_mse = answers.calibrate_clipping_range(
        x_mod, bits=4, symmetric=True, method="mse_grid", num_grid_steps=120
    )

    x_ext = x_mod.clone()
    x_ext[0], x_ext[1], x_ext[2], x_ext[3] = 9.5, -8.8, 7.2, -9.1
    ext_mm = answers.calibrate_clipping_range(
        x_ext, bits=4, symmetric=True, method="minmax"
    )
    ext_p995 = answers.calibrate_clipping_range(
        x_ext, bits=4, symmetric=True, method="percentile", percentile=99.5
    )
    ext_mse = answers.calibrate_clipping_range(
        x_ext, bits=4, symmetric=True, method="mse_grid", num_grid_steps=120
    )

    return OutlierCalibration4096Report(
        moderate_outliers_3_5_to_4_2=ModerateOutlierCalReport(
            minmax=mod_mm,
            percentile_99_5=mod_p995,
            percentile_99_9=mod_p999,
            mse_grid=mod_mse,
            mse_reduction_vs_minmax_ratio=mod_mm.total_mse / mod_mse.total_mse,
        ),
        extreme_outliers_7_2_to_9_5=ExtremeOutlierCalReport(
            minmax=ext_mm,
            percentile_99_5=ext_p995,
            mse_grid=ext_mse,
            mse_reduction_vs_minmax_ratio=ext_mm.total_mse / ext_mse.total_mse,
            minmax_actual_to_delta2_div_12_ratio=(
                ext_mm.in_range_rounding_mse / ext_mm.theoretical_rounding_var
            ),
        ),
    )


def _run_uniform_noise_heuristic() -> UniformNoiseGaussianReport:
    gen = torch.Generator().manual_seed(1234)
    x_gauss = torch.randn(8192, generator=gen, dtype=torch.float32)
    r8 = answers.calibrate_clipping_range(
        x_gauss, bits=8, symmetric=True, method="minmax"
    )
    r4 = answers.calibrate_clipping_range(
        x_gauss, bits=4, symmetric=True, method="minmax"
    )
    return UniformNoiseGaussianReport(
        int8=UniformNoiseCheck(
            in_range_rounding_mse=r8.in_range_rounding_mse,
            theoretical_delta2_div_12=r8.theoretical_rounding_var,
            ratio_actual_to_theory=(
                r8.in_range_rounding_mse / r8.theoretical_rounding_var
            ),
        ),
        int4=UniformNoiseCheck(
            in_range_rounding_mse=r4.in_range_rounding_mse,
            theoretical_delta2_div_12=r4.theoretical_rounding_var,
            ratio_actual_to_theory=(
                r4.in_range_rounding_mse / r4.theoretical_rounding_var
            ),
        ),
    )


def _run_granularity_comparison() -> dict[str, GranularityEntry]:
    w = torch.tensor(
        [
            [-0.4, -0.1, 0.2, 0.4, -4.0, -1.0, 2.0, 4.0],
            [-0.2, 0.0, 0.1, 0.2, -0.5, -0.25, 0.25, 0.5],
        ],
        dtype=torch.float32,
    )
    configs: tuple[tuple[str, answers.Granularity, int, int | None], ...] = (
        ("per_tensor", "per_tensor", 0, None),
        ("per_channel", "per_channel", 0, None),
        ("per_group_g4", "per_group", 1, 4),
    )
    results: dict[str, GranularityEntry] = {}
    for name, gran, axis, gsize in configs:
        params = answers.compute_qparams(
            w, bits=4, symmetric=True, granularity=gran, axis=axis, group_size=gsize
        )
        err = answers.fake_quantize_tensor(w, params) - w
        results[name] = GranularityEntry(
            scale_shape=list(params.scale.shape),
            mse=float(err.pow(2).mean().item()),
            max_abs_error=float(err.abs().max().item()),
        )
    return results


def _run_effective_bits_table() -> dict[str, answers.EffectiveBitwidthReport]:
    configs = (
        ("INT8_per_tensor_sym", 8, 4096 * 4096, 16, 0),
        ("INT8_per_channel_sym_K4096", 8, 4096, 16, 0),
        ("INT4_per_group_128_sym_fp16s", 4, 128, 16, 0),
        ("INT4_per_group_128_asym_fp16s_i4z", 4, 128, 16, 4),
        ("INT4_per_group_128_asym_fp16s_fp16z", 4, 128, 16, 16),
        ("INT4_per_group_64_sym_fp16s", 4, 64, 16, 0),
        ("INT4_per_group_32_sym_fp16s", 4, 32, 16, 0),
    )
    return {
        label: answers.effective_bits_per_weight(
            weight_bits=wb, group_size=gs, scale_bits=sb, zero_point_bits=zb
        )
        for label, wb, gs, sb, zb in configs
    }


def _run_pytorch_native_parity() -> PyTorchNativeParityReport:
    gen = torch.Generator().manual_seed(2026)
    x_pt = torch.randn((8, 32), generator=gen, dtype=torch.float32) * 1.5 + 0.3

    p_tensor = answers.compute_qparams(x_pt, bits=8, symmetric=False)
    obs_tensor = MinMaxObserver(dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    obs_tensor(x_pt)
    obs_t_s, obs_t_z = obs_tensor.calculate_qparams()
    ours_tensor = answers.fake_quantize_tensor(x_pt, p_tensor)
    native_tensor = torch.fake_quantize_per_tensor_affine(
        x_pt, float(obs_t_s.item()), int(obs_t_z.item()), 0, 255
    )

    p_ch = answers.compute_qparams(
        x_pt,
        bits=8,
        symmetric=True,
        granularity="per_channel",
        axis=0,
        restricted_symmetric=True,
    )
    obs_ch = PerChannelMinMaxObserver(
        ch_axis=0,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        quant_min=-127,
        quant_max=127,
    )
    obs_ch(x_pt)
    obs_ch_s, obs_ch_z = obs_ch.calculate_qparams()
    ours_ch = answers.fake_quantize_tensor(x_pt, p_ch)
    native_ch = torch.fake_quantize_per_channel_affine(
        x_pt, obs_ch_s, obs_ch_z.to(dtype=torch.int32), 0, -127, 127
    )

    return PyTorchNativeParityReport(
        per_tensor_observer_scale_close=bool(
            torch.allclose(p_tensor.scale, obs_t_s, atol=1e-7)
        ),
        per_tensor_observer_zp_equal=int(p_tensor.zero_point.item())
        == int(obs_t_z.item()),
        per_tensor_affine_exact_equal=bool(torch.equal(ours_tensor, native_tensor)),
        per_tensor_affine_max_abs_diff=float(
            (ours_tensor - native_tensor).abs().max().item()
        ),
        per_channel_sym_exact_equal=bool(torch.equal(ours_ch, native_ch)),
        per_channel_sym_max_abs_diff=float((ours_ch - native_ch).abs().max().item()),
    )


def _run_matmul_case(
    qx: torch.Tensor,
    px: answers.QuantParams,
    qw: torch.Tensor,
    pw: answers.QuantParams,
) -> IntegerMatmulCaseReport:
    mm = answers.integer_domain_matmul(qx, px, qw, pw)
    ref = answers.dequantize_tensor(qx, px) @ answers.dequantize_tensor(qw, pw).T
    return IntegerMatmulCaseReport(
        has_data_dependent_cross_term=mm.has_data_dependent_cross_term,
        max_abs_diff_vs_dequant_ref=float((mm.output_float - ref).abs().max().item()),
        max_abs_activation_sum_term=int(mm.activation_sum_term.abs().max().item()),
        max_abs_weight_sum_term=int(mm.weight_sum_term.abs().max().item()),
        constant_term_value=int(mm.constant_term[0, 0].item()),
    )


def _run_integer_matmul_checks() -> IntegerMatmulSuiteReport:
    gen = torch.Generator().manual_seed(77)
    x_mat = torch.randn((4, 16), generator=gen, dtype=torch.float32) + 1.2
    w_mat = torch.randn((6, 16), generator=gen, dtype=torch.float32) - 0.6

    px_asym = answers.compute_qparams(x_mat, bits=8, symmetric=False)
    pw_asym = answers.compute_qparams(w_mat, bits=8, symmetric=False)
    pw_sym_ch = answers.compute_qparams(
        w_mat, bits=8, symmetric=True, granularity="per_channel", axis=0
    )

    qx_asym = answers.quantize_tensor(x_mat, px_asym)
    qw_asym = answers.quantize_tensor(w_mat, pw_asym)
    qw_sym_ch = answers.quantize_tensor(w_mat, pw_sym_ch)

    return IntegerMatmulSuiteReport(
        asym_x_asym_w_per_tensor=_run_matmul_case(qx_asym, px_asym, qw_asym, pw_asym),
        asym_x_sym_w_per_channel=_run_matmul_case(
            qx_asym, px_asym, qw_sym_ch, pw_sym_ch
        ),
    )


def run_all_experiments() -> ExperimentReport:
    """Execute article examples, PyTorch parity checks, and Exercises 1 & 2."""
    return ExperimentReport(
        metadata=RunMetadata(
            generated_at_utc=datetime.now(UTC).isoformat(),
            python_version=platform.python_version(),
            torch_version=torch.__version__,
            torch_git_version=torch.version.git_version,
            platform=platform.platform(),
            device="cpu",
        ),
        example_4_numbers=_run_example_4_numbers(),
        pytorch_observer_subtleties=_run_pytorch_observer_subtleties(),
        example_100_outlier_u_curve=_run_example_100_outlier_u_curve(),
        exercise2_outlier_calibration_4096=_run_outlier_calibration_4096(),
        uniform_noise_heuristic_gaussian_8192=_run_uniform_noise_heuristic(),
        granularity_comparison_2x8_int4=_run_granularity_comparison(),
        effective_bits_per_weight=_run_effective_bits_table(),
        pytorch_native_parity=_run_pytorch_native_parity(),
        exercise2_integer_matmul=_run_integer_matmul_checks(),
    )


def _print_summary(report: ExperimentReport, out_path: Path) -> None:
    ex4 = report.example_4_numbers
    cal_mod = report.exercise2_outlier_calibration_4096.moderate_outliers_3_5_to_4_2
    cal_ext = report.exercise2_outlier_calibration_4096.extreme_outliers_7_2_to_9_5
    parity = report.pytorch_native_parity
    mm_aa = report.exercise2_integer_matmul.asym_x_asym_w_per_tensor
    mm_as = report.exercise2_integer_matmul.asym_x_sym_w_per_channel

    print(f"Wrote CPU verification report to: {out_path}")
    print(
        f"[4-number INT4] asym MSE={ex4.asymmetric_uint4.mse:.6f}, "
        f"sym[-7,7] MSE={ex4.symmetric_int4_restricted_7.mse:.6f}, "
        f"sym[-8,7] MSE={ex4.symmetric_int4_full_8.mse:.6f}"
    )
    print(
        "[4096 moderate outlier INT4] "
        f"minmax MSE={cal_mod.minmax.total_mse:.6f}, "
        f"pct99.5 MSE={cal_mod.percentile_99_5.total_mse:.6f}, "
        f"mse_grid MSE={cal_mod.mse_grid.total_mse:.6f} "
        f"({cal_mod.mse_reduction_vs_minmax_ratio:.2f}x lower than minmax)"
    )
    print(
        "[4096 extreme outlier INT4] "
        f"minmax MSE={cal_ext.minmax.total_mse:.6f}, "
        f"pct99.5 MSE={cal_ext.percentile_99_5.total_mse:.6f} (over-clipped), "
        f"mse_grid MSE={cal_ext.mse_grid.total_mse:.6f} "
        f"({cal_ext.mse_reduction_vs_minmax_ratio:.2f}x lower than minmax)"
    )
    print(
        f"[PyTorch parity] per_tensor_exact={parity.per_tensor_affine_exact_equal}, "
        f"per_channel_exact={parity.per_channel_sym_exact_equal}"
    )
    print(
        "[Integer matmul] "
        f"asym x asym diff={mm_aa.max_abs_diff_vs_dequant_ref:.2e} "
        f"(data_dep={mm_aa.has_data_dependent_cross_term}), "
        f"asym x sym_ch diff={mm_as.max_abs_diff_vs_dequant_ref:.2e} "
        f"(data_dep={mm_as.has_data_dependent_cross_term})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Section 08.01 quantization CPU reference experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where results.json will be created (refuses overwrite).",
    )
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--output-dir points to a non-directory path: {out_dir}")

    report = run_all_experiments()
    payload = (
        json.dumps(asdict(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    with out_path.open("x", encoding="utf-8") as fh:
        fh.write(payload)

    _print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
