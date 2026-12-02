"""Starter stubs for Section 08.02: Activation Outliers, SmoothQuant, and Rotation.

Readers should implement the two core exercises below without peeking at
``answers.py`` first, then verify against the contract in ``code/README.md``.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class ExerciseOneResult(TypedDict):
    """Return schema for Exercise 1 (SmoothQuant offline folding and W8A8 check)."""

    scales: FloatArray
    folded_gamma: FloatArray
    folded_weight: FloatArray
    max_abs_fp_diff: float
    naive_w8a8_mse: float
    smooth_w8a8_mse: float


class ExerciseTwoResult(TypedDict):
    """Return schema for Exercise 2 (FWHT rotation, RMSNorm commutation, and quant)."""

    rmsnorm_commutation_max_diff: float
    linear_equiv_max_diff: float
    crest_before: float
    crest_after: float
    unrotated_mse: float
    rotated_mse: float


def exercise_one_smoothquant(
    h_raw: FloatArray,
    norm_gamma: FloatArray,
    weight: FloatArray,
    alpha: float = 0.5,
    eps: float = 1e-5,
    norm_eps: float = 1e-6,
) -> ExerciseOneResult:
    """Compute SmoothQuant channel scales, fold offline into RMSNorm & weight,
    and compare FP32/FP64 equivalence and W8A8 quantization error.

    Args:
        h_raw: Pre-norm hidden states of shape ``(M, K)``.
        norm_gamma: RMSNorm affine scale vector of shape ``(K,)``.
        weight: Row-major linear weight matrix of shape ``(K, N)`` for ``Y = X @ W``.
        alpha: Migration strength in ``[0.0, 1.0]``.
        eps: Positive floor preventing division by zero in scale calculation.
        norm_eps: Positive RMSNorm numerical stability constant.

    Returns:
        ``ExerciseOneResult`` containing ``scales``, ``folded_gamma``,
        ``folded_weight``, ``max_abs_fp_diff``, ``naive_w8a8_mse``, and
        ``smooth_w8a8_mse``.
    """
    raise NotImplementedError(
        "Implement SmoothQuant scale calculation and offline folding."
    )


def exercise_two_hadamard_rotation(
    h_raw: FloatArray,
    norm_gamma: FloatArray,
    weight: FloatArray,
    signs: FloatArray,
    bits: int = 4,
    norm_eps: float = 1e-6,
) -> ExerciseTwoResult:
    """Implement FWHT-based randomized Hadamard rotation, verify invariance and
    RMSNorm commutativity, and measure crest-factor & quantization MSE reduction.

    Note:
        ``crest_before`` and ``crest_after`` measure the post-gamma-fold unit
        activation ``x_unit = RMSNorm_0(h_raw)`` before and after applying the
        orthogonal rotation ``R``, isolating the pure effect of rotation.

    Args:
        h_raw: Pre-norm hidden states of shape ``(M, K)`` with ``K`` a power of two.
        norm_gamma: RMSNorm affine scale vector of shape ``(K,)``.
        weight: Row-major linear weight matrix of shape ``(K, N)`` for ``Y = X @ W``.
        signs: Random sign vector of shape ``(K,)`` with entries in ``{-1.0, +1.0}``.
        bits: Symmetric signed quantization bit-width in ``[2, 8]`` (default ``4``).
        norm_eps: Positive RMSNorm numerical stability constant.

    Returns:
        ``ExerciseTwoResult`` containing ``rmsnorm_commutation_max_diff``,
        ``linear_equiv_max_diff``, ``crest_before``, ``crest_after``,
        ``unrotated_mse``, and ``rotated_mse``.
    """
    raise NotImplementedError(
        "Implement FWHT and randomized Hadamard rotation evaluation."
    )
