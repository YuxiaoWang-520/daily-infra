"""Starter interfaces and data models for Section 10.04 exercises.

Exercise 1: Long-Tail Rollout Bubble & Mitigation Simulator.
Exercise 2: Off-Policy Staleness & Truncated Importance Sampling (IS) Estimator.

Standard library only; type-checked with ``mypy --strict``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalStepStats:
    """Analytical statistics for one synchronous GRPO rollout step."""

    num_prompts: int
    group_size: int
    num_trajectories: int
    median_length: float
    p95_length: float
    mean_length: float
    max_length: int
    total_tokens: int
    slot_utilization: float
    gpu_waste_fraction: float
    tail_after_p95_ticks: int
    tail_after_p95_time_fraction: float


@dataclass(frozen=True)
class PipelineSimConfig:
    """Configuration for multi-step rollout-training pipeline simulation."""

    batch_prompts: int
    group_size: int
    rollout_slots: int
    train_ticks: int
    sync_ticks: int
    num_steps: int


@dataclass(frozen=True)
class PipelineSimResult:
    """Summary metrics produced by simulating one RL rollout scheduling policy.

    ``staleness_histogram`` is exposed as a read-only mapping from staleness lag
    (in policy versions) to the number of consumed prompt groups at that lag.
    """

    strategy: str
    steps_completed: int
    total_ticks: int
    throughput_steps_per_10k_ticks: float
    rollout_slot_utilization: float
    rollout_bubble_fraction: float
    wasted_token_fraction: float
    mean_completed_length: float
    population_mean_length: float
    length_bias_ratio: float
    staleness_mean: float
    staleness_max: int
    staleness_histogram: Mapping[int, int]
    mixed_policy_fraction: float
    dropped_groups: int


@dataclass(frozen=True)
class StalenessEvalConfig:
    """Configuration for Exercise 2 off-policy staleness estimator evaluation."""

    kl_per_step: float = 0.05
    precision_kl: float = 0.001
    minibatch_kl: float = 0.002
    clip_eps: float = 0.2
    tis_cap: float = 2.0
    icepop_bounds: tuple[float, float] = (0.5, 2.0)
    vocab_size: int = 64
    batch_tokens: int = 256
    num_trials: int = 400
    seed: int = 1004


@dataclass(frozen=True)
class StalenessEstimatorResult:
    """Bias, variance, ESS, and dead-clipping metrics for one staleness level.

    Note on ESS denominators:
    - ``unclipped_is_ess`` is computed over the full Drift 1+2 importance ratios
      ``pi_curr / pi_behav`` used by unclipped off-policy REINFORCE.
    - ``decoupled_tis_ess`` is computed over the Drift 1 truncated weights
      ``min(tis_cap, pi_prox / pi_behav)`` matching verl
      ``rollout_corr_helper.compute_is_metrics``.
    """

    staleness: int
    target_kl: float
    realized_kl_behav_to_prox: float
    realized_kl_prox_to_curr: float
    chi2_divergence: float
    true_gradient: float
    unclipped_is_bias: float
    unclipped_is_std: float
    unclipped_is_mse: float
    unclipped_is_ess: float
    coupled_ppo_bias: float
    coupled_ppo_std: float
    coupled_ppo_mse: float
    coupled_ppo_clipfrac: float
    decoupled_tis_bias: float
    decoupled_tis_std: float
    decoupled_tis_mse: float
    decoupled_tis_ess: float
    decoupled_tis_clipfrac: float
    decoupled_icepop_bias: float
    decoupled_icepop_std: float
    decoupled_icepop_mse: float
    decoupled_icepop_oob_ratio: float


@dataclass(frozen=True)
class SequenceVsTokenISResult:
    """Comparison of token-level vs sequence-level IS under s=0 precision noise."""

    seq_length: int
    per_token_logprob_std: float
    token_is_ess: float
    token_tis_ess: float
    token_chi2: float
    seq_is_ess: float
    seq_tis_ess: float
    seq_chi2: float
    seq_fraction_above_cap: float


def build_heavy_tail_prompt_groups(
    num_prompts: int,
    group_size: int = 8,
    seed: int = 42,
    straggler_prob: float = 0.015,
    max_length: int = 16000,
) -> list[tuple[int, ...]]:
    """Generate heavy-tailed CoT prompt groups (lognormal + Pareto tail)."""
    raise NotImplementedError("Implement heavy-tailed prompt group generator.")


def analyze_canonical_sync_step(
    prompt_groups: Sequence[Sequence[int]],
) -> CanonicalStepStats:
    """Compute exact utilization, waste fraction (1 - mean/max), and tail metrics."""
    raise NotImplementedError("Implement canonical sync-step bubble analysis.")


def simulate_sync_barrier(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
) -> PipelineSimResult:
    """Simulate a synchronous barrier RL loop (colocated Rollout -> Train -> Sync)."""
    raise NotImplementedError("Implement synchronous barrier simulator.")


def simulate_oversample_cancel(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    oversample_factor: float = 1.5,
) -> PipelineSimResult:
    """Simulate oversampling prompts and cancelling stragglers once B groups finish."""
    raise NotImplementedError("Implement oversample-and-cancel simulator.")


def simulate_partial_rollout(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    prefetch_factor: float = 1.5,
    resume_prefill_ratio: float = 0.05,
) -> PipelineSimResult:
    """Simulate colocated partial rollout (interrupt unfinished & resume)."""
    raise NotImplementedError(
        "Implement partial rollout interrupt-and-resume simulator."
    )


def simulate_async_bounded_staleness(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    max_staleness: int,
    strategy: str = "wait",
    prefetch_factor: float = 2.0,
) -> PipelineSimResult:
    """Simulate a decoupled async Rollout-Trainer pipeline with bounded staleness."""
    raise NotImplementedError("Implement decoupled async bounded-staleness simulator.")


def evaluate_staleness_estimators(
    staleness: int,
    config: StalenessEvalConfig | None = None,
) -> StalenessEstimatorResult:
    """Evaluate Unclipped IS, Coupled PPO, Decoupled TIS, and IcePop at lag s."""
    raise NotImplementedError("Implement off-policy staleness estimator comparison.")


def simulate_sequence_vs_token_is(
    seq_length: int,
    per_token_logprob_std: float = 0.03,
    tis_cap: float = 2.0,
    num_sequences: int = 512,
    seed: int = 2026,
) -> SequenceVsTokenISResult:
    """Compare token-level vs sequence-level IS collapse under s=0 logprob noise."""
    raise NotImplementedError("Implement token vs sequence IS comparison.")
