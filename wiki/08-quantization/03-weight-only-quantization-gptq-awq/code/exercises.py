"""Student starter stubs for Section 08.03 (W4A16, GPTQ, and AWQ).

Full contracts and acceptance criteria are documented in `code/README.md`
and Section 6 of `README.md`.
"""

from __future__ import annotations

from collections.abc import Sequence

from answers import (
    AWQConfig,
    AWQResult,
    FloatArray,
    GPTQConfig,
    GPTQResult,
    HardwareSpec,
    RooflineReport,
    W4A16Layout,
)


def exercise_one_gptq(
    weight: FloatArray,
    calibration_x: FloatArray,
    config: GPTQConfig | None = None,
) -> GPTQResult:
    """Quantize a linear weight matrix using Cholesky lazy-batch GPTQ.

    Args:
        weight: Float matrix of shape `(out_features, in_features)`.
        calibration_x: Float calibration input matrix of shape
            `(in_features, num_samples)`.
        config: Optional `GPTQConfig` specifying `bits`, `group_size`,
            `symmetric`, `damping_ratio`, `block_size`, `actorder`, and
            `static_groups`. Defaults to `GPTQConfig()`.

    Returns:
        `GPTQResult` containing the dequantized weight matrix, group scales,
        zero points, `g_idx`, GPTQ output MSE, and RTN baseline output MSE.
    """
    raise NotImplementedError(
        "Implement damped Hessian inverse Cholesky factorization and lazy-block GPTQ"
    )


def exercise_two_awq(
    weight: FloatArray,
    calibration_x: FloatArray,
    config: AWQConfig | None = None,
) -> AWQResult:
    """Search activation-aware per-channel scales `s = s_X^alpha` for AWQ.

    Args:
        weight: Float matrix of shape `(out_features, in_features)`.
        calibration_x: Float calibration input matrix of shape
            `(in_features, num_samples)`.
        config: Optional `AWQConfig` specifying `bits`, `group_size`,
            `symmetric`, and `grid_size`. Defaults to `AWQConfig()`.

    Returns:
        `AWQResult` containing `best_alpha`, per-channel `scales_per_channel`,
        effective dequantized weights, output MSE, RTN baseline MSE, and grid history.
    """
    raise NotImplementedError(
        "Implement per-channel activation magnitude s_X and alpha grid search"
    )


def exercise_two_roofline(
    hardware: HardwareSpec,
    in_features: int,
    out_features: int,
    batch_tokens_list: Sequence[int],
    layout: W4A16Layout | None = None,
) -> RooflineReport:
    """Analyze FP16 vs W4A16 Roofline latency, ridge tokens, and crossover point.

    Args:
        hardware: `HardwareSpec` with peak FP16 TFLOP/s, HBM GB/s, and optional
            fractional `dequant_compute_overhead`.
        in_features: Linear layer input dimension `K`.
        out_features: Linear layer output dimension `N`.
        batch_tokens_list: Sequence of positive token counts `M` to evaluate.
        layout: Optional `W4A16Layout` specifying bit-width, group size, scale
            bytes, and zero-point metadata. Defaults to `W4A16Layout()`.

    Returns:
        `RooflineReport` with effective bytes/param, ridge token counts, crossover
        token count, and per-batch speedup/regime entries.
    """
    raise NotImplementedError(
        "Implement W4A16 metadata byte accounting and Roofline crossover analysis"
    )
