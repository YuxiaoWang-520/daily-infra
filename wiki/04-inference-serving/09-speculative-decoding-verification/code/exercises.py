"""Starter templates for Section 04.09: Speculative Decoding & Lossless Verification.

Implement each function according to its contract, then verify against
``test_answers.py`` or compare with ``answers.py``.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

ResampleMode = Literal["residual", "naive_target"]
RooflineRegime = Literal["memory_bound", "compute_bound"]


@dataclass(frozen=True)
class ExactMarginalReport:
    """Analytical marginal output distribution for one speculative position."""

    target_p: tuple[float, ...]
    draft_q: tuple[float, ...]
    resample_mode: ResampleMode
    acceptance_prob: float
    rejection_prob: float
    residual_p: tuple[float, ...]
    output_p: tuple[float, ...]
    max_abs_error: float
    total_variation_distance: float


@dataclass(frozen=True)
class StepVerificationResult:
    """Outcome of verifying gamma draft tokens in one target forward pass."""

    emitted_tokens: tuple[int, ...]
    num_draft_tokens: int
    num_accepted_drafts: int
    num_rejected_drafts: int
    used_bonus_token: bool
    first_rejected_pos: int | None
    kv_len_before: int
    tentative_kv_len: int
    kv_len_after: int
    rolled_back_kv_slots: int


@dataclass(frozen=True)
class HardwareModelSpec:
    """Simplified Roofline model specification for target and draft execution."""

    target_params: float
    bytes_per_param: float
    effective_peak_tflops: float
    effective_hbm_bw_gb_s: float
    draft_param_ratio: float
    kv_bytes_per_req: float = 0.0


@dataclass(frozen=True)
class BatchSpeedupPoint:
    """Roofline-aware speculative decoding analysis at one batch size."""

    batch_size: int
    gamma: int
    alpha: float
    expected_tokens: float
    target_base_ms: float
    target_verify_ms: float
    draft_total_ms: float
    baseline_regime: RooflineRegime
    verify_regime: RooflineRegime
    effective_speedup: float
    throughput_tok_s: float
    baseline_throughput_tok_s: float


def residual_distribution(
    target_p: Sequence[float],
    draft_q: Sequence[float],
) -> tuple[float, ...]:
    """Return normalized residual distribution norm(max(0, p(x) - q(x))).

    When ``target_p`` and ``draft_q`` are identical (total residual mass <= 1e-15),
    return a zero tuple of the same length because rejection never occurs.
    """
    raise NotImplementedError("Implement residual_distribution for Exercise 1.")


def exact_marginal_distribution(
    target_p: Sequence[float],
    draft_q: Sequence[float],
    *,
    resample_mode: ResampleMode = "residual",
) -> ExactMarginalReport:
    """Analytically sum all (draft token, accept/reject) paths for one step.

    Under ``resample_mode="residual"``, ``output_p`` must match ``target_p`` up
    to floating-point precision (``max_abs_error < 1e-12``).
    Under ``resample_mode="naive_target"``, rejected draws resample directly
    from ``target_p``, exposing the systematic distribution bias.
    """
    raise NotImplementedError("Implement exact_marginal_distribution for Exercise 1.")


def verify_speculative_step(
    draft_tokens: Sequence[int],
    target_probs: Sequence[Sequence[float]],
    draft_probs: Sequence[Sequence[float]],
    *,
    prefix_kv_len: int,
    rng: random.Random,
    resample_mode: ResampleMode = "residual",
) -> StepVerificationResult:
    """Run sequential modified rejection sampling over gamma draft tokens.

    Parameters
    ----------
    draft_tokens:
        Length-gamma sequence of candidate token IDs ``[d_0, ..., d_{gamma-1}]``.
    target_probs:
        Length-(gamma + 1) sequence of target probability distributions:
        positions ``0..gamma-1`` verify each draft token, and position ``gamma``
        is the bonus-token distribution used when all gamma drafts are accepted.
    draft_probs:
        Length-gamma sequence of draft distributions ``q_0, ..., q_{gamma-1}``.
        Supports both stochastic full distributions and one-hot greedy drafts.
    prefix_kv_len:
        Confirmed KV cache length ``L`` before this verification step. The step
        forwards ``query_len = 1 + gamma`` tokens (``[last_confirmed, d_0, ...]``)
        and rolls back ``num_rejected_drafts`` tentative KV slots on rejection.
    """
    raise NotImplementedError("Implement verify_speculative_step for Exercise 1.")


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Compute E[tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha) (or gamma + 1)."""
    raise NotImplementedError("Implement expected_tokens_per_step for Exercise 2.")


def ideal_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Compute Leviathan et al. Theorem 3.8 wall-clock speedup factor."""
    raise NotImplementedError("Implement ideal_speedup for Exercise 2.")


def optimal_gamma_ideal(
    alpha: float,
    cost_ratio: float,
    max_gamma: int = 16,
) -> tuple[int, float]:
    """Return (best_gamma, best_speedup) over gamma in 0..max_gamma."""
    raise NotImplementedError("Implement optimal_gamma_ideal for Exercise 2.")


def evaluate_batch_speedup(
    spec: HardwareModelSpec,
    batch_size: int,
    gamma: int,
    alpha: float,
) -> BatchSpeedupPoint:
    """Evaluate Roofline-aware speculative decoding speedup at batch_size."""
    raise NotImplementedError("Implement evaluate_batch_speedup for Exercise 2.")


def build_dynamic_sd_schedule(
    spec: HardwareModelSpec,
    alpha: float,
    max_batch_size: int,
    max_gamma: int = 8,
) -> list[tuple[int, int, int]]:
    """Build a compressed vLLM-style [(start_b, end_b, best_k), ...] schedule."""
    raise NotImplementedError("Implement build_dynamic_sd_schedule for Exercise 2.")
