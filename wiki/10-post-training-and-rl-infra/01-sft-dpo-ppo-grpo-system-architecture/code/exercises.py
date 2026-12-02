"""Starter stubs for Section 10.01 post-training & RL system exercises.

Complete the functions below without modifying their public signatures, then run:
    python3 -m unittest discover -s code -p "test_*.py" -v
against your implementation (or compare with answers.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

Paradigm = Literal["sft", "dpo", "ppo", "grpo"]
KlEstimator = Literal["k1", "k2", "k3", "k3+"]


@dataclass(frozen=True)
class PpoPolicyLossResult:
    """Outputs of PPO clipped surrogate policy loss computation."""

    loss: torch.Tensor
    clipfrac: float
    approx_kl: float
    ratio: torch.Tensor


@dataclass(frozen=True)
class DpoLossResult:
    """Outputs of offline DPO pairwise preference loss computation."""

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_margin: float
    accuracy: float


@dataclass(frozen=True)
class ModelSpec:
    """Transformer architecture parameters relevant to memory and FLOP accounting."""

    name: str
    params_billion: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weight_bytes: int = 2


@dataclass(frozen=True)
class ClusterSpec:
    """Homogeneous GPU cluster hardware and effective utilization parameters."""

    name: str
    num_gpus: int
    hbm_gib_per_gpu: float
    peak_bf16_tflops: float
    hbm_bw_gb_s: float
    sync_bw_gb_s: float
    train_mfu: float = 0.42
    fwd_mfu: float = 0.50
    prefill_mfu: float = 0.55
    decode_bw_eff: float = 0.72
    decode_compute_eff: float = 0.45


@dataclass(frozen=True)
class WorkloadSpec:
    """Post-training workload configuration for a single optimizer step."""

    paradigm: Paradigm
    prompts_per_step: int
    group_size: int
    prompt_len: int
    response_len: int
    max_response_len: int | None = None
    ppo_epochs: int = 1
    rollout_tp_size: int = 1
    use_prefix_caching: bool = True
    ref_precomputed: bool = False
    bypass_old_logprob: bool = False
    rm_params_billion: float | None = None
    rule_verifier_s: float = 0.05
    bytes_per_trainable_param: int = 16
    train_flops_per_param_token: float = 6.0


@dataclass(frozen=True)
class MemoryLedger:
    """Static model-state and rollout KV Cache memory breakdown (GiB)."""

    actor_gib: float
    critic_gib: float
    ref_gib: float
    rm_gib: float
    total_static_gib: float
    per_gpu_static_gib: float
    kv_cache_no_prefix_gib: float
    kv_cache_active_gib: float
    per_gpu_kv_gib: float
    per_gpu_static_plus_kv_gib: float
    hbm_headroom_gib_per_gpu: float


@dataclass(frozen=True)
class StepTimeBreakdown:
    """First-principles per-step wall-clock latency breakdown (seconds and shares)."""

    rollout_prefill_s: float
    rollout_decode_s: float
    rollout_s: float
    reward_s: float
    logprob_and_value_fwd_s: float
    train_update_s: float
    weight_sync_s: float
    total_step_s: float
    rollout_share: float
    reward_share: float
    logprob_share: float
    train_share: float
    sync_share: float
    total_response_tokens: int
    prompts_per_hour: float


@dataclass(frozen=True)
class PostTrainingAnalysis:
    """Combined memory and step-time report for one post-training setup."""

    label: str
    paradigm: Paradigm
    group_size: int
    memory: MemoryLedger
    timing: StepTimeBreakdown


def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
    whiten: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 1A: Compute masked PPO GAE advantages and value-function returns."""
    raise NotImplementedError("Implement masked backward GAE recursion.")


def compute_ppo_clipped_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    clip_ratio_c: float | None = 3.0,
) -> PpoPolicyLossResult:
    """Exercise 1B: Compute PPO clipped surrogate policy loss and clip metrics."""
    raise NotImplementedError("Implement PPO clipped surrogate loss.")


def compute_grpo_outcome_advantage(
    scores: torch.Tensor,
    group_ids: Sequence[int],
    response_mask: torch.Tensor,
    eps: float = 1e-6,
    unbiased_std: bool = False,
    norm_by_std: bool = True,
) -> torch.Tensor:
    """Exercise 1C: Compute GRPO group-normalized outcome advantage."""
    raise NotImplementedError("Implement GRPO group-normalized outcome advantage.")


def compute_kl_penalty(
    log_prob: torch.Tensor,
    ref_log_prob: torch.Tensor,
    estimator: KlEstimator = "k3",
) -> torch.Tensor:
    """Exercise 1D: Compute token-level KL divergence estimate (k1, k2, k3, or k3+)."""
    raise NotImplementedError("Implement Schulman k1/k2/k3/k3+ KL estimator.")


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> DpoLossResult:
    """Exercise 1E: Compute offline DPO pairwise preference loss."""
    raise NotImplementedError("Implement DPO Bradley-Terry pairwise loss.")


def analyze_post_training_step(
    model: ModelSpec,
    cluster: ClusterSpec,
    workload: WorkloadSpec,
    label: str = "",
) -> PostTrainingAnalysis:
    """Exercise 2: Analyze static state memory, KV Cache, and step-time breakdown."""
    raise NotImplementedError("Implement post-training memory and step-time analyzer.")
