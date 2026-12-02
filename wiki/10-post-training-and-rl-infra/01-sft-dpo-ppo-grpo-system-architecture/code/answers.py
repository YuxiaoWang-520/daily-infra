"""Reference solutions for Section 10.01 post-training & RL system exercises.

Exercise 1 implements exact PyTorch CPU versions of PPO GAE + Clipped Surrogate Loss,
GRPO Group-Normalized Outcome Advantage + Schulman k3 KL Penalty, and DPO Pairwise
Loss. Exercise 2 implements a first-principles memory ledger and Roofline step-time
analyzer comparing SFT, DPO, PPO (4-model), and GRPO (rule verifier, G in {4, 8, 16}).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import torch
import torch.nn.functional as F

from exercises import (
    ClusterSpec,
    DpoLossResult,
    KlEstimator,
    MemoryLedger,
    ModelSpec,
    Paradigm,
    PostTrainingAnalysis,
    PpoPolicyLossResult,
    StepTimeBreakdown,
    WorkloadSpec,
)

GIB_BYTES = float(1 << 30)
LOG_RATIO_CLAMP = 20.0
K3_CLAMP = 10.0
VALID_PARADIGMS: frozenset[str] = frozenset({"sft", "dpo", "ppo", "grpo"})


class GrpoWalkthroughReport(TypedDict):
    """Serialized GRPO hand-worked walkthrough results."""

    rewards: list[float]
    population_std_advantages: list[float]
    verl_sample_std_advantages: list[float]
    dr_grpo_unscaled_advantages: list[float]
    constant_group_advantages: list[float]


class PpoClipProbeRow(TypedDict):
    """Single ratio probe verifying PPO clip gradient zeroing."""

    advantage: float
    ratio: float
    grad_wrt_log_prob: float
    gradient_zeroed: bool


class KlPointwiseRow(TypedDict):
    """Pointwise comparison of Schulman k1, k2, and k3 KL estimators."""

    log_pi_minus_log_ref: float
    k1: float
    k2: float
    k3: float


class KlMonteCarloReport(TypedDict):
    """50,000-sample Monte Carlo bias and variance probe for k1/k2/k3."""

    exact_kl: float
    k1_mean: float
    k1_std: float
    k2_mean: float
    k2_std: float
    k3_mean: float
    k3_std: float
    k2_min: float
    k3_min: float
    k1_min: float


class GaeWalkthroughReport(TypedDict):
    """Serialized masked PPO GAE walkthrough."""

    gamma: float
    lam: float
    rewards: list[float]
    values: list[float]
    response_mask: list[int]
    advantages: list[float]
    returns: list[float]


class DpoWalkthroughReport(TypedDict):
    """Serialized offline DPO pairwise loss walkthrough."""

    beta: float
    chosen_reward: float
    rejected_reward: float
    reward_margin: float
    loss: float
    accuracy: float
    grad_chosen_logp: float
    grad_rejected_logp: float


class Exercise1Report(TypedDict):
    """Top-level report returned by run_exercise1_suite()."""

    grpo_walkthrough: GrpoWalkthroughReport
    ppo_clip_autograd_probe: list[PpoClipProbeRow]
    kl_pointwise: list[KlPointwiseRow]
    kl_monte_carlo_50k: KlMonteCarloReport
    gae_walkthrough: GaeWalkthroughReport
    dpo_walkthrough: DpoWalkthroughReport


class ModelSpecDict(TypedDict):
    """Serialized ModelSpec fields."""

    name: str
    params_billion: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weight_bytes: int


class ClusterSpecDict(TypedDict):
    """Serialized ClusterSpec fields."""

    name: str
    num_gpus: int
    hbm_gib_per_gpu: float
    peak_bf16_tflops: float
    hbm_bw_gb_s: float
    sync_bw_gb_s: float
    train_mfu: float
    fwd_mfu: float
    prefill_mfu: float
    decode_bw_eff: float
    decode_compute_eff: float


class MemoryLedgerDict(TypedDict):
    """Serialized MemoryLedger fields."""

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


class StepTimeBreakdownDict(TypedDict):
    """Serialized StepTimeBreakdown fields."""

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


class PostTrainingAnalysisDict(TypedDict):
    """Serialized PostTrainingAnalysis fields."""

    label: str
    paradigm: Paradigm
    group_size: int
    memory: MemoryLedgerDict
    timing: StepTimeBreakdownDict


class ClusterGridReport(TypedDict):
    """Serialized benchmark grid for one model and cluster setting."""

    model: ModelSpecDict
    cluster: ClusterSpecDict
    prompt_len: int
    response_len: int
    max_response_len: int
    prompts_per_step: int
    rollout_tp_size: int
    scenarios: list[PostTrainingAnalysisDict]


class Exercise2Report(TypedDict):
    """Top-level report returned by run_exercise2_suite()."""

    cluster_7b_8gpu_longtail: ClusterGridReport
    cluster_70b_64gpu_uniform: ClusterGridReport
    cluster_70b_64gpu_longtail: ClusterGridReport
    cluster_70b_32gpu_stress: list[PostTrainingAnalysisDict]
    old_logprob_bypass_ablation: list[PostTrainingAnalysisDict]


@dataclass(frozen=True)
class GridSpec:
    """Shared batch and sequence geometry for building a paradigm comparison grid."""

    prompts_per_step: int
    prompt_len: int
    response_len: int
    max_response_len: int
    rollout_tp_size: int


def _require_finite_positive(name: str, value: float | int) -> None:
    """Reject booleans, NaN/Inf, and non-positive numeric scalars."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _require_finite_nonnegative(name: str, value: float | int) -> None:
    """Reject booleans, NaN/Inf, and negative numeric scalars."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _require_finite_unit_closed(name: str, value: float) -> None:
    """Require a finite float inside [0.0, 1.0]."""
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be finite and lie in [0, 1], got {value!r}")


def _require_finite_unit_half_open(name: str, value: float) -> None:
    """Require a finite float inside (0.0, 1.0]."""
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError(f"{name} must be finite and lie in (0, 1], got {value!r}")


def _validate_same_device(*tensors: torch.Tensor) -> None:
    """Ensure all input tensors reside on the same torch.device."""
    ref_device = tensors[0].device
    for tensor in tensors[1:]:
        if tensor.device != ref_device:
            raise ValueError(
                f"Mismatched devices: expected {ref_device}, got {tensor.device}"
            )


def _promoted_float_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """Compute a common floating dtype, promoting integer inputs to default float."""
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    if not dtype.is_floating_point:
        return torch.get_default_dtype()
    return dtype


def _validate_binary_mask(mask: torch.Tensor) -> torch.Tensor:
    """Validate 2D non-empty response_mask contains only booleans or {0, 1}."""
    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2D response_mask (bs, response_len), got {tuple(mask.shape)}"
        )
    if mask.shape[0] <= 0:
        raise ValueError("response_mask batch size must be positive")
    if mask.shape[1] <= 0:
        raise ValueError("response_len must be positive")
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point() and not bool(torch.isfinite(mask).all().item()):
        raise ValueError("response_mask must be boolean or contain only 0 and 1")
    is_binary = bool(((mask == 0) | (mask == 1)).all().item())
    if not is_binary:
        raise ValueError("response_mask must be boolean or contain only 0 and 1")
    return mask == 1


def _validate_2d_same_shape(*tensors: torch.Tensor) -> None:
    """Ensure all input tensors are non-empty 2D with identical shapes and device."""
    first = tensors[0]
    if first.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors (bs, response_len), got shape {tuple(first.shape)}"
        )
    if first.shape[0] <= 0:
        raise ValueError("batch size must be positive")
    if first.shape[1] <= 0:
        raise ValueError("response_len must be positive")
    for tensor in tensors[1:]:
        if tensor.shape != first.shape:
            raise ValueError(
                f"Mismatched shapes: expected {tuple(first.shape)}, "
                f"got {tuple(tensor.shape)}"
            )
    _validate_same_device(*tensors)


def _masked_mean(values: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
    """Compute NaN-safe mean over True entries of boolean mask_b."""
    count = mask_b.sum()
    if int(count.item()) <= 0:
        raise ValueError("response_mask must contain at least one valid token")
    safe_vals = torch.where(mask_b, values, torch.zeros_like(values))
    return safe_vals.sum() / count.to(dtype=values.dtype)


def _masked_whiten(
    values: torch.Tensor, mask_b: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Whiten valid masked positions to zero mean and unit Bessel variance.

    Note on single-token edge case (`count <= 1`): returns masked values directly
    without dividing by `(count - 1) == 0`, avoiding NaN unlike `verl`'s raw
    unbiased `masked_whiten` when a batch contains only one valid token.
    """
    zeros = torch.zeros_like(values)
    safe_vals = torch.where(mask_b, values, zeros)
    count = int(mask_b.sum().item())
    if count <= 1:
        return safe_vals
    count_t = torch.tensor(float(count), dtype=values.dtype, device=values.device)
    mean = safe_vals.sum() / count_t
    centered = torch.where(mask_b, safe_vals - mean, zeros)
    var = (centered * centered).sum() / (count_t - 1.0)
    return torch.where(mask_b, centered / torch.sqrt(var + eps), zeros)


def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
    whiten: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked PPO GAE advantages and value-function returns.

    Mirrors `verl.trainer.ppo.core_algos.compute_gae_advantage_return`:
    - Walks backwards over response positions `t = T - 1 .. 0`.
    - Uses boolean `torch.where` masking so masked-out PAD positions (even if
      populated with NaN/Inf) never advance `nextvalues`/`lastgaelam` or poison
      valid positions.
    - Returns are computed from unwhitened advantages (`raw_adv + values`).
    """
    _validate_2d_same_shape(token_level_rewards, values, response_mask)
    mask_b = _validate_binary_mask(response_mask)
    _require_finite_unit_closed("gamma", gamma)
    _require_finite_unit_closed("lam", lam)

    out_dtype = _promoted_float_dtype(token_level_rewards, values)
    device = token_level_rewards.device
    zeros_2d = torch.zeros(token_level_rewards.shape, dtype=out_dtype, device=device)
    safe_rewards = torch.where(
        mask_b, token_level_rewards.to(dtype=out_dtype), zeros_2d
    )
    safe_values = torch.where(mask_b, values.to(dtype=out_dtype), zeros_2d)

    bsz, gen_len = token_level_rewards.shape
    with torch.no_grad():
        zeros_1d = torch.zeros(bsz, dtype=out_dtype, device=device)
        next_values = torch.zeros(bsz, dtype=out_dtype, device=device)
        last_gae_lam = torch.zeros(bsz, dtype=out_dtype, device=device)
        reversed_advs: list[torch.Tensor] = []

        for t in range(gen_len - 1, -1, -1):
            m_t = mask_b[:, t]
            delta = safe_rewards[:, t] + gamma * next_values - safe_values[:, t]
            cand_gae = delta + gamma * lam * last_gae_lam

            next_values = torch.where(m_t, safe_values[:, t], next_values)
            last_gae_lam = torch.where(m_t, cand_gae, last_gae_lam)
            reversed_advs.append(torch.where(m_t, last_gae_lam, zeros_1d))

        reversed_advs.reverse()
        raw_advantages = torch.stack(reversed_advs, dim=1)
        returns = torch.where(mask_b, raw_advantages + safe_values, zeros_2d)
        advantages = (
            _masked_whiten(raw_advantages, mask_b) if whiten else raw_advantages
        )
    return advantages, returns


def compute_ppo_clipped_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    clip_ratio_c: float | None = 3.0,
) -> PpoPolicyLossResult:
    """Compute PPO clipped surrogate policy loss (with optional dual-clip).

    Mirrors `verl.trainer.ppo.core_algos.compute_policy_loss_vanilla` (token-mean):
    - Sanitizes masked-out PAD positions via `torch.where` prior to arithmetic so
      masked NaN/Inf values cannot poison either forward loss or autograd grads.
    - `ratio = exp(clamp(log_prob - old_log_prob, -20, 20))`
    - `pg_losses = max(-A * ratio, -A * clip(ratio, 1 - eps_low, 1 + eps_high))`
    - Optional dual-clip for `A < 0`: `min(-A * clip_ratio_c, pg_losses)`.
    """
    _validate_2d_same_shape(old_log_prob, log_prob, advantages, response_mask)
    mask_b = _validate_binary_mask(response_mask)
    _require_finite_positive("clip_ratio_low", clip_ratio_low)
    if clip_ratio_low >= 1.0:
        raise ValueError(f"clip_ratio_low must lie in (0, 1), got {clip_ratio_low}")
    _require_finite_positive("clip_ratio_high", clip_ratio_high)
    if clip_ratio_c is not None and (
        isinstance(clip_ratio_c, bool)
        or not math.isfinite(clip_ratio_c)
        or clip_ratio_c <= 1.0
    ):
        raise ValueError(
            f"clip_ratio_c must be finite and > 1.0 when enabled, got {clip_ratio_c!r}"
        )

    out_dtype = _promoted_float_dtype(old_log_prob, log_prob, advantages)
    zeros = torch.zeros(log_prob.shape, dtype=out_dtype, device=log_prob.device)
    safe_old_lp = torch.where(mask_b, old_log_prob.to(dtype=out_dtype), zeros)
    safe_lp = torch.where(mask_b, log_prob.to(dtype=out_dtype), zeros)
    safe_adv = torch.where(mask_b, advantages.to(dtype=out_dtype), zeros)

    neg_approx_kl = torch.clamp(
        safe_lp - safe_old_lp, min=-LOG_RATIO_CLAMP, max=LOG_RATIO_CLAMP
    )
    ratio = torch.exp(neg_approx_kl)

    pg_losses1 = -safe_adv * ratio
    clipped_ratio = torch.clamp(
        ratio, min=1.0 - clip_ratio_low, max=1.0 + clip_ratio_high
    )
    pg_losses2 = -safe_adv * clipped_ratio
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)

    if clip_ratio_c is not None:
        pg_losses3 = -safe_adv * clip_ratio_c
        clip_pg_losses2 = torch.minimum(pg_losses3, clip_pg_losses1)
        pg_losses = torch.where(safe_adv < 0.0, clip_pg_losses2, clip_pg_losses1)
    else:
        pg_losses = clip_pg_losses1

    loss = _masked_mean(pg_losses, mask_b)
    with torch.no_grad():
        clipfrac_t = _masked_mean((pg_losses2 > pg_losses1).to(dtype=out_dtype), mask_b)
        approx_kl_t = _masked_mean(-neg_approx_kl, mask_b)
        masked_ratio = torch.where(mask_b, ratio.detach(), zeros)

    return PpoPolicyLossResult(
        loss=loss,
        clipfrac=float(clipfrac_t.item()),
        approx_kl=float(approx_kl_t.item()),
        ratio=masked_ratio,
    )


def compute_grpo_outcome_advantage(
    scores: torch.Tensor,
    group_ids: Sequence[int],
    response_mask: torch.Tensor,
    eps: float = 1e-6,
    unbiased_std: bool = False,
    norm_by_std: bool = True,
) -> torch.Tensor:
    """Compute GRPO group-normalized outcome advantage over valid response tokens.

    Args:
        scores: 1D scalar outcome rewards per trajectory, shape `(bs,)`. Integer
            tensors are promoted to `torch.get_default_dtype()` on output.
        group_ids: Prompt group identifier per trajectory, length `bs`.
        response_mask: 2D valid response token mask, shape `(bs, response_len)`.
        eps: Positive finite stabilizer added to std denominator.
        unbiased_std: If False, uses population std (`correction=0`), giving exact
            `[+1, -1, +1, -1]` for `[1, 0, 1, 0]`. If True, uses Bessel-corrected
            sample std (`correction=1`), matching `torch.std` in `verl`.
        norm_by_std: If False, omits std division (Dr.GRPO mode).
    """
    if scores.ndim != 1 or scores.numel() == 0:
        raise ValueError(
            f"Expected non-empty 1D scores of shape (bs,), got {tuple(scores.shape)}"
        )
    mask_b = _validate_binary_mask(response_mask)
    if response_mask.shape[0] != scores.shape[0]:
        raise ValueError("response_mask batch size must match scores batch size")
    _validate_same_device(scores, response_mask)
    if len(group_ids) != scores.shape[0]:
        raise ValueError(
            f"group_ids length {len(group_ids)} != batch size {scores.shape[0]}"
        )
    _require_finite_positive("eps", eps)

    out_dtype = (
        scores.dtype if scores.is_floating_point() else torch.get_default_dtype()
    )
    device = scores.device
    with torch.no_grad():
        id_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, gid in enumerate(group_ids):
            id_to_indices[gid].append(idx)

        scores_f64 = scores.to(dtype=torch.float64)
        normalized = torch.zeros_like(scores_f64)
        correction = 1 if unbiased_std else 0

        for indices in id_to_indices.values():
            idx_t = torch.tensor(indices, dtype=torch.long, device=device)
            grp = scores_f64.index_select(0, idx_t)
            if grp.numel() == 1:
                # Match verl: single-sample group uses mean=0, std=1.
                mean_val = torch.tensor(0.0, dtype=torch.float64, device=device)
                std_val = torch.tensor(1.0, dtype=torch.float64, device=device)
            else:
                mean_val = grp.mean()
                std_val = torch.std(grp, correction=correction)

            centered = grp - mean_val
            grp_adv = centered / (std_val + eps) if norm_by_std else centered
            normalized.index_copy_(0, idx_t, grp_adv)

        zeros = torch.zeros(response_mask.shape, dtype=out_dtype, device=device)
        expanded = normalized.to(dtype=out_dtype).unsqueeze(-1).expand_as(zeros)
        return torch.where(mask_b, expanded, zeros)


def compute_kl_penalty(
    log_prob: torch.Tensor,
    ref_log_prob: torch.Tensor,
    estimator: KlEstimator = "k3",
) -> torch.Tensor:
    """Compute token-level KL divergence estimate between `pi_theta` and `pi_ref`.

    Implements Schulman (2020) `k1`, `k2`, `k3`, and `verl`'s `k3+` straight-through
    variant (`k3` forward value with `k2` gradient).
    """
    if log_prob.shape != ref_log_prob.shape:
        raise ValueError(
            f"log_prob shape {tuple(log_prob.shape)} != "
            f"ref_log_prob shape {tuple(ref_log_prob.shape)}"
        )
    _validate_same_device(log_prob, ref_log_prob)
    out_dtype = _promoted_float_dtype(log_prob, ref_log_prob)
    lp = log_prob.to(dtype=out_dtype)
    ref_lp = ref_log_prob.to(dtype=out_dtype)

    if estimator == "k1":
        return lp - ref_lp
    if estimator == "k2":
        return 0.5 * (lp - ref_lp).square()

    if estimator in ("k3", "k3+"):
        # Let u = log(pi_ref / pi_theta) = ref_log_prob - log_prob.
        # k3 = exp(u) - u - 1 >= 0 for all real u.
        log_ratio = torch.clamp(ref_lp - lp, min=-LOG_RATIO_CLAMP, max=LOG_RATIO_CLAMP)
        # Keep min=-K3_CLAMP for verbatim parity with verl core_algos.py:2251
        # (guards slight negative rounding near 0 under bf16/fp16).
        k3_val = torch.clamp(
            torch.exp(log_ratio) - log_ratio - 1.0, min=-K3_CLAMP, max=K3_CLAMP
        )
        if estimator == "k3":
            return k3_val
        backward_score = 0.5 * (lp - ref_lp).square()
        return backward_score - backward_score.detach() + k3_val.detach()

    raise ValueError(f"Unsupported KL estimator: {estimator!r}")


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> DpoLossResult:
    """Compute offline DPO pairwise preference loss (Rafailov et al., 2023, Eq. 7)."""
    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
    )
    first_shape = policy_chosen_logps.shape
    if policy_chosen_logps.ndim != 1 or policy_chosen_logps.numel() == 0:
        raise ValueError(
            f"Expected non-empty 1D log-prob vectors, got shape {tuple(first_shape)}"
        )
    for tensor in tensors[1:]:
        if tensor.shape != first_shape:
            raise ValueError(
                f"All DPO log-prob inputs must share shape {tuple(first_shape)}"
            )
    _validate_same_device(*tensors)
    _require_finite_positive("beta", beta)

    out_dtype = _promoted_float_dtype(*tensors)
    pol_w = policy_chosen_logps.to(dtype=out_dtype)
    pol_l = policy_rejected_logps.to(dtype=out_dtype)
    ref_w = ref_chosen_logps.to(dtype=out_dtype)
    ref_l = ref_rejected_logps.to(dtype=out_dtype)

    chosen_rewards = beta * (pol_w - ref_w)
    rejected_rewards = beta * (pol_l - ref_l)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()

    with torch.no_grad():
        margin = float(logits.mean().item())
        accuracy = float((logits > 0.0).to(dtype=torch.float64).mean().item())

    return DpoLossResult(
        loss=loss,
        chosen_rewards=chosen_rewards.detach(),
        rejected_rewards=rejected_rewards.detach(),
        reward_margin=margin,
        accuracy=accuracy,
    )


def _validate_specs(
    model: ModelSpec, cluster: ClusterSpec, workload: WorkloadSpec
) -> None:
    """Validate physical positivity, finiteness, and divisibility constraints."""
    for name, val in (
        ("model.params_billion", model.params_billion),
        ("model.num_layers", model.num_layers),
        ("model.num_kv_heads", model.num_kv_heads),
        ("model.head_dim", model.head_dim),
        ("model.weight_bytes", model.weight_bytes),
        ("cluster.num_gpus", cluster.num_gpus),
        ("cluster.hbm_gib_per_gpu", cluster.hbm_gib_per_gpu),
        ("cluster.peak_bf16_tflops", cluster.peak_bf16_tflops),
        ("cluster.hbm_bw_gb_s", cluster.hbm_bw_gb_s),
        ("cluster.sync_bw_gb_s", cluster.sync_bw_gb_s),
        ("workload.prompts_per_step", workload.prompts_per_step),
        ("workload.group_size", workload.group_size),
        ("workload.prompt_len", workload.prompt_len),
        ("workload.response_len", workload.response_len),
        ("workload.ppo_epochs", workload.ppo_epochs),
        ("workload.rollout_tp_size", workload.rollout_tp_size),
        ("workload.bytes_per_trainable_param", workload.bytes_per_trainable_param),
        ("workload.train_flops_per_param_token", workload.train_flops_per_param_token),
    ):
        _require_finite_positive(name, val)

    for eff_name, eff_val in (
        ("cluster.train_mfu", cluster.train_mfu),
        ("cluster.fwd_mfu", cluster.fwd_mfu),
        ("cluster.prefill_mfu", cluster.prefill_mfu),
        ("cluster.decode_bw_eff", cluster.decode_bw_eff),
        ("cluster.decode_compute_eff", cluster.decode_compute_eff),
    ):
        _require_finite_unit_half_open(eff_name, eff_val)

    _require_finite_nonnegative("workload.rule_verifier_s", workload.rule_verifier_s)
    if workload.rm_params_billion is not None:
        _require_finite_positive(
            "workload.rm_params_billion", workload.rm_params_billion
        )
    if workload.max_response_len is not None:
        _require_finite_positive("workload.max_response_len", workload.max_response_len)
        if workload.max_response_len < workload.response_len:
            raise ValueError("max_response_len must be >= response_len")

    if workload.paradigm not in VALID_PARADIGMS:
        raise ValueError(
            f"Unsupported paradigm {workload.paradigm!r}; expected one of "
            f"{sorted(VALID_PARADIGMS)}"
        )
    if cluster.num_gpus % workload.rollout_tp_size != 0:
        raise ValueError("cluster.num_gpus must be divisible by rollout_tp_size")
    if workload.paradigm == "sft" and workload.group_size != 1:
        raise ValueError("SFT expects group_size=1")
    if workload.paradigm == "dpo" and workload.group_size != 2:
        raise ValueError("DPO pairwise preference expects group_size=2")
    if workload.paradigm == "grpo" and workload.group_size < 2:
        raise ValueError("GRPO requires group_size >= 2 to form a relative baseline")


def _compute_memory_ledger(
    model: ModelSpec, cluster: ClusterSpec, workload: WorkloadSpec
) -> MemoryLedger:
    """Compute per-role static model-state GiB and rollout KV Cache footprint."""
    params = model.params_billion * 1e9
    rm_params = (
        (workload.rm_params_billion * 1e9)
        if workload.rm_params_billion is not None
        else params
    )
    trainable_gib = (params * workload.bytes_per_trainable_param) / GIB_BYTES
    frozen_gib = (params * model.weight_bytes) / GIB_BYTES
    rm_frozen_gib = (rm_params * model.weight_bytes) / GIB_BYTES

    paradigm = workload.paradigm
    has_critic = paradigm == "ppo"
    has_ref = (paradigm in ("ppo", "grpo")) or (
        paradigm == "dpo" and not workload.ref_precomputed
    )
    has_neural_rm = paradigm == "ppo"
    is_online_rl = paradigm in ("ppo", "grpo")

    actor_gib = trainable_gib
    critic_gib = trainable_gib if has_critic else 0.0
    ref_gib = frozen_gib if has_ref else 0.0
    rm_gib = rm_frozen_gib if has_neural_rm else 0.0
    total_static_gib = actor_gib + critic_gib + ref_gib + rm_gib
    per_gpu_static_gib = total_static_gib / cluster.num_gpus

    kv_bytes_per_tok = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim * model.weight_bytes
    )
    # When rollout_tp_size > num_kv_heads, KV heads are replicated across TP ranks
    # (effective KV shard divisor is min(tp, num_kv_heads)), inflating total KV by
    # tp / kv_tp relative to zero-replication GQA sharding.
    tp = workload.rollout_tp_size
    kv_tp = min(tp, model.num_kv_heads)
    kv_replication_factor = tp / kv_tp

    num_trajs = workload.prompts_per_step * workload.group_size
    seq_len = workload.prompt_len + workload.response_len
    if is_online_rl:
        kv_no_prefix_bytes = (
            num_trajs * seq_len * kv_bytes_per_tok * kv_replication_factor
        )
        if workload.use_prefix_caching:
            # Prompt KV is shared among co-located trajectories of the same prompt;
            # if prompts_per_step < num_replicas, one prompt spans multiple replicas
            # so prompt KV is held once per replica storing its group.
            num_replicas = cluster.num_gpus // tp
            effective_prompt_copies = max(
                workload.prompts_per_step, min(num_trajs, num_replicas)
            )
            kv_active_bytes = (
                (
                    effective_prompt_copies * workload.prompt_len
                    + num_trajs * workload.response_len
                )
                * kv_bytes_per_tok
                * kv_replication_factor
            )
        else:
            kv_active_bytes = kv_no_prefix_bytes
    else:
        kv_no_prefix_bytes = 0.0
        kv_active_bytes = 0.0

    kv_no_prefix_gib = kv_no_prefix_bytes / GIB_BYTES
    kv_active_gib = kv_active_bytes / GIB_BYTES
    per_gpu_kv_gib = kv_active_gib / cluster.num_gpus
    per_gpu_static_plus_kv_gib = per_gpu_static_gib + per_gpu_kv_gib
    hbm_headroom = cluster.hbm_gib_per_gpu - per_gpu_static_plus_kv_gib

    return MemoryLedger(
        actor_gib=round(actor_gib, 2),
        critic_gib=round(critic_gib, 2),
        ref_gib=round(ref_gib, 2),
        rm_gib=round(rm_gib, 2),
        total_static_gib=round(total_static_gib, 2),
        per_gpu_static_gib=round(per_gpu_static_gib, 2),
        kv_cache_no_prefix_gib=round(kv_no_prefix_gib, 2),
        kv_cache_active_gib=round(kv_active_gib, 2),
        per_gpu_kv_gib=round(per_gpu_kv_gib, 2),
        per_gpu_static_plus_kv_gib=round(per_gpu_static_plus_kv_gib, 2),
        hbm_headroom_gib_per_gpu=round(hbm_headroom, 2),
    )


def _estimate_rollout_timing(
    model: ModelSpec, cluster: ClusterSpec, workload: WorkloadSpec
) -> tuple[float, float]:
    """Estimate online RL Rollout Prefill and Decode seconds via Roofline model.

    Straggler envelope note: when `max_response_len > response_len`, Decode keeps
    full `local_batch` active for steps `1..response_len` and decays linearly down
    to `1` over `(response_len, max_response_len]`. This represents a conservative
    upper-bound straggler envelope (implied active-step mean `(L_r + L_max) / 2`),
    while downstream packed training/logprob passes use exact mean length `L_r`.
    """
    if workload.paradigm not in ("ppo", "grpo"):
        return 0.0, 0.0

    params = model.params_billion * 1e9
    num_trajs = workload.prompts_per_step * workload.group_size
    tp = workload.rollout_tp_size
    num_replicas = cluster.num_gpus // tp
    kv_tp = min(tp, model.num_kv_heads)
    kv_bytes_per_tok = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim * model.weight_bytes
    )

    cluster_prefill_flops_s = (
        cluster.num_gpus * cluster.peak_bf16_tflops * 1e12 * cluster.prefill_mfu
    )
    if workload.use_prefix_caching:
        effective_prompt_copies = max(
            workload.prompts_per_step, min(num_trajs, num_replicas)
        )
        prefill_tokens = effective_prompt_copies * workload.prompt_len
    else:
        prefill_tokens = num_trajs * workload.prompt_len
    rollout_prefill_s = (2.0 * params * prefill_tokens) / cluster_prefill_flops_s

    local_batch = math.ceil(num_trajs / num_replicas)
    weight_bytes_per_gpu = (params * model.weight_bytes) / tp
    eff_hbm_bw_bytes_s = cluster.hbm_bw_gb_s * 1e9 * cluster.decode_bw_eff
    eff_decode_flops_s = cluster.peak_bf16_tflops * 1e12 * cluster.decode_compute_eff
    max_len = (
        workload.max_response_len
        if workload.max_response_len is not None
        else workload.response_len
    )
    tail_span = max(1, max_len - workload.response_len)

    rollout_decode_s = 0.0
    for step_idx in range(1, max_len + 1):
        if step_idx <= workload.response_len:
            active_batch = local_batch
        else:
            remaining_frac = (max_len - step_idx) / tail_span
            active_batch = max(1, round(local_batch * remaining_frac))

        if workload.use_prefix_caching:
            active_prompts = min(
                workload.prompts_per_step,
                max(1, math.ceil(active_batch / workload.group_size)),
            )
            kv_read_tokens = (
                active_prompts * workload.prompt_len + active_batch * step_idx
            )
        else:
            kv_read_tokens = active_batch * (workload.prompt_len + step_idx)
        kv_bytes_per_gpu = (kv_read_tokens * kv_bytes_per_tok) / kv_tp
        step_mem_s = (weight_bytes_per_gpu + kv_bytes_per_gpu) / eff_hbm_bw_bytes_s
        step_compute_s = (2.0 * params * active_batch / tp) / eff_decode_flops_s
        rollout_decode_s += max(step_mem_s, step_compute_s)

    return rollout_prefill_s, rollout_decode_s


def _compute_step_timing(
    model: ModelSpec, cluster: ClusterSpec, workload: WorkloadSpec
) -> StepTimeBreakdown:
    """Compute per-phase seconds, stage shares, and prompt throughput."""
    params = model.params_billion * 1e9
    rm_params = (
        (workload.rm_params_billion * 1e9)
        if workload.rm_params_billion is not None
        else params
    )
    paradigm = workload.paradigm
    is_online_rl = paradigm in ("ppo", "grpo")
    has_critic = paradigm == "ppo"

    num_trajs = workload.prompts_per_step * workload.group_size
    total_seq_tokens = num_trajs * (workload.prompt_len + workload.response_len)
    total_response_tokens = num_trajs * workload.response_len

    rollout_prefill_s, rollout_decode_s = _estimate_rollout_timing(
        model, cluster, workload
    )
    rollout_s = rollout_prefill_s + rollout_decode_s

    cluster_fwd_flops_s = (
        cluster.num_gpus * cluster.peak_bf16_tflops * 1e12 * cluster.fwd_mfu
    )
    cluster_train_flops_s = (
        cluster.num_gpus * cluster.peak_bf16_tflops * 1e12 * cluster.train_mfu
    )

    if paradigm == "ppo":
        reward_s = (2.0 * rm_params * total_seq_tokens) / cluster_fwd_flops_s
    elif paradigm == "grpo":
        reward_s = workload.rule_verifier_s
    else:
        reward_s = 0.0

    fwd_passes = 0
    if paradigm == "dpo" and not workload.ref_precomputed:
        fwd_passes += 1
    elif paradigm == "ppo":
        fwd_passes += (0 if workload.bypass_old_logprob else 1) + 1 + 1
    elif paradigm == "grpo":
        fwd_passes += (0 if workload.bypass_old_logprob else 1) + 1

    logprob_and_value_fwd_s = (
        fwd_passes * 2.0 * params * total_seq_tokens
    ) / cluster_fwd_flops_s

    trainable_models = 2 if has_critic else 1
    train_epochs = workload.ppo_epochs if is_online_rl else 1
    train_update_s = (
        trainable_models
        * train_epochs
        * workload.train_flops_per_param_token
        * params
        * total_seq_tokens
    ) / cluster_train_flops_s

    weight_sync_s = (
        (params * model.weight_bytes) / (cluster.sync_bw_gb_s * 1e9)
        if is_online_rl
        else 0.0
    )

    total_step_s = (
        rollout_s + reward_s + logprob_and_value_fwd_s + train_update_s + weight_sync_s
    )
    prompts_per_hour = workload.prompts_per_step * (3600.0 / total_step_s)

    return StepTimeBreakdown(
        rollout_prefill_s=round(rollout_prefill_s, 4),
        rollout_decode_s=round(rollout_decode_s, 4),
        rollout_s=round(rollout_s, 4),
        reward_s=round(reward_s, 4),
        logprob_and_value_fwd_s=round(logprob_and_value_fwd_s, 4),
        train_update_s=round(train_update_s, 4),
        weight_sync_s=round(weight_sync_s, 4),
        total_step_s=round(total_step_s, 4),
        rollout_share=round(rollout_s / total_step_s, 4),
        reward_share=round(reward_s / total_step_s, 4),
        logprob_share=round(logprob_and_value_fwd_s / total_step_s, 4),
        train_share=round(train_update_s / total_step_s, 4),
        sync_share=round(weight_sync_s / total_step_s, 4),
        total_response_tokens=total_response_tokens,
        prompts_per_hour=round(prompts_per_hour, 1),
    )


def analyze_post_training_step(
    model: ModelSpec,
    cluster: ClusterSpec,
    workload: WorkloadSpec,
    label: str = "",
) -> PostTrainingAnalysis:
    """First-principles memory ledger and Roofline step-time analyzer."""
    _validate_specs(model, cluster, workload)
    memory = _compute_memory_ledger(model, cluster, workload)
    timing = _compute_step_timing(model, cluster, workload)
    return PostTrainingAnalysis(
        label=label or f"{model.name}-{workload.paradigm}-G{workload.group_size}",
        paradigm=workload.paradigm,
        group_size=workload.group_size,
        memory=memory,
        timing=timing,
    )


def _serialize_model(model: ModelSpec) -> ModelSpecDict:
    return {
        "name": model.name,
        "params_billion": model.params_billion,
        "num_layers": model.num_layers,
        "num_kv_heads": model.num_kv_heads,
        "head_dim": model.head_dim,
        "weight_bytes": model.weight_bytes,
    }


def _serialize_cluster(cluster: ClusterSpec) -> ClusterSpecDict:
    return {
        "name": cluster.name,
        "num_gpus": cluster.num_gpus,
        "hbm_gib_per_gpu": cluster.hbm_gib_per_gpu,
        "peak_bf16_tflops": cluster.peak_bf16_tflops,
        "hbm_bw_gb_s": cluster.hbm_bw_gb_s,
        "sync_bw_gb_s": cluster.sync_bw_gb_s,
        "train_mfu": cluster.train_mfu,
        "fwd_mfu": cluster.fwd_mfu,
        "prefill_mfu": cluster.prefill_mfu,
        "decode_bw_eff": cluster.decode_bw_eff,
        "decode_compute_eff": cluster.decode_compute_eff,
    }


def _serialize_analysis(analysis: PostTrainingAnalysis) -> PostTrainingAnalysisDict:
    m = analysis.memory
    t = analysis.timing
    return {
        "label": analysis.label,
        "paradigm": analysis.paradigm,
        "group_size": analysis.group_size,
        "memory": {
            "actor_gib": m.actor_gib,
            "critic_gib": m.critic_gib,
            "ref_gib": m.ref_gib,
            "rm_gib": m.rm_gib,
            "total_static_gib": m.total_static_gib,
            "per_gpu_static_gib": m.per_gpu_static_gib,
            "kv_cache_no_prefix_gib": m.kv_cache_no_prefix_gib,
            "kv_cache_active_gib": m.kv_cache_active_gib,
            "per_gpu_kv_gib": m.per_gpu_kv_gib,
            "per_gpu_static_plus_kv_gib": m.per_gpu_static_plus_kv_gib,
            "hbm_headroom_gib_per_gpu": m.hbm_headroom_gib_per_gpu,
        },
        "timing": {
            "rollout_prefill_s": t.rollout_prefill_s,
            "rollout_decode_s": t.rollout_decode_s,
            "rollout_s": t.rollout_s,
            "reward_s": t.reward_s,
            "logprob_and_value_fwd_s": t.logprob_and_value_fwd_s,
            "train_update_s": t.train_update_s,
            "weight_sync_s": t.weight_sync_s,
            "total_step_s": t.total_step_s,
            "rollout_share": t.rollout_share,
            "reward_share": t.reward_share,
            "logprob_share": t.logprob_share,
            "train_share": t.train_share,
            "sync_share": t.sync_share,
            "total_response_tokens": t.total_response_tokens,
            "prompts_per_hour": t.prompts_per_hour,
        },
    }


def _run_grpo_walkthrough() -> GrpoWalkthroughReport:
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    mask_grpo = torch.ones((4, 3), dtype=torch.float64)
    adv_pop = compute_grpo_outcome_advantage(
        rewards, [0, 0, 0, 0], mask_grpo, eps=1e-12, unbiased_std=False
    )
    adv_sample = compute_grpo_outcome_advantage(
        rewards, [0, 0, 0, 0], mask_grpo, eps=1e-6, unbiased_std=True
    )
    adv_drgrpo = compute_grpo_outcome_advantage(
        rewards,
        [0, 0, 0, 0],
        mask_grpo,
        eps=1e-6,
        unbiased_std=False,
        norm_by_std=False,
    )
    adv_const = compute_grpo_outcome_advantage(
        torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
        [0, 0, 0, 0],
        mask_grpo,
        eps=1e-6,
        unbiased_std=False,
    )
    return {
        "rewards": [1.0, 0.0, 1.0, 0.0],
        "population_std_advantages": [
            round(float(x), 6) for x in adv_pop[:, 0].tolist()
        ],
        "verl_sample_std_advantages": [
            round(float(x), 6) for x in adv_sample[:, 0].tolist()
        ],
        "dr_grpo_unscaled_advantages": [
            round(float(x), 6) for x in adv_drgrpo[:, 0].tolist()
        ],
        "constant_group_advantages": [
            round(float(x), 6) for x in adv_const[:, 0].tolist()
        ],
    }


def _run_ppo_clip_probe() -> list[PpoClipProbeRow]:
    target_ratios = [0.70, 0.90, 1.00, 1.10, 1.35]
    old_lp = torch.full((1, len(target_ratios)), -2.0, dtype=torch.float64)
    mask_ppo = torch.ones_like(old_lp)
    rows: list[PpoClipProbeRow] = []

    for adv_sign in (1.0, -1.0):
        adv_tensor = torch.full_like(old_lp, adv_sign)
        deltas = torch.tensor([math.log(r) for r in target_ratios], dtype=torch.float64)
        cur_lp = (old_lp + deltas.unsqueeze(0)).detach().requires_grad_(True)
        res = compute_ppo_clipped_policy_loss(
            old_log_prob=old_lp,
            log_prob=cur_lp,
            advantages=adv_tensor,
            response_mask=mask_ppo,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=None,
        )
        grad_lp = torch.autograd.grad(res.loss * len(target_ratios), (cur_lp,))[0]
        for r_val, g_val in zip(
            target_ratios, grad_lp.squeeze(0).tolist(), strict=True
        ):
            rows.append(
                {
                    "advantage": adv_sign,
                    "ratio": r_val,
                    "grad_wrt_log_prob": round(float(g_val), 6),
                    "gradient_zeroed": abs(float(g_val)) == 0.0,
                }
            )
    return rows


def _run_kl_probes() -> tuple[list[KlPointwiseRow], KlMonteCarloReport]:
    delta_grid = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    ref_lp_grid = torch.full((len(delta_grid),), -2.0, dtype=torch.float64)
    pol_lp_grid = ref_lp_grid + torch.tensor(delta_grid, dtype=torch.float64)
    k1_vals = compute_kl_penalty(pol_lp_grid, ref_lp_grid, "k1").tolist()
    k2_vals = compute_kl_penalty(pol_lp_grid, ref_lp_grid, "k2").tolist()
    k3_vals = compute_kl_penalty(pol_lp_grid, ref_lp_grid, "k3").tolist()
    pointwise: list[KlPointwiseRow] = [
        {
            "log_pi_minus_log_ref": d,
            "k1": round(float(v1), 6),
            "k2": round(float(v2), 6),
            "k3": round(float(v3), 6),
        }
        for d, v1, v2, v3 in zip(delta_grid, k1_vals, k2_vals, k3_vals, strict=True)
    ]

    gen = torch.Generator().manual_seed(20261202)
    p_theta = torch.tensor([0.50, 0.30, 0.15, 0.05], dtype=torch.float64)
    p_ref = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    exact_kl = float((p_theta * (p_theta.log() - p_ref.log())).sum().item())
    samples = torch.multinomial(
        p_theta, num_samples=50_000, replacement=True, generator=gen
    )
    s_pol = p_theta[samples].log()
    s_ref = p_ref[samples].log()
    mc_k1 = compute_kl_penalty(s_pol, s_ref, "k1")
    mc_k2 = compute_kl_penalty(s_pol, s_ref, "k2")
    mc_k3 = compute_kl_penalty(s_pol, s_ref, "k3")
    mc_report: KlMonteCarloReport = {
        "exact_kl": round(exact_kl, 6),
        "k1_mean": round(float(mc_k1.mean().item()), 6),
        "k1_std": round(float(mc_k1.std().item()), 6),
        "k2_mean": round(float(mc_k2.mean().item()), 6),
        "k2_std": round(float(mc_k2.std().item()), 6),
        "k3_mean": round(float(mc_k3.mean().item()), 6),
        "k3_std": round(float(mc_k3.std().item()), 6),
        "k2_min": round(float(mc_k2.min().item()), 6),
        "k3_min": round(float(mc_k3.min().item()), 6),
        "k1_min": round(float(mc_k1.min().item()), 6),
    }
    return pointwise, mc_report


def _run_gae_and_dpo_walkthroughs() -> tuple[
    GaeWalkthroughReport, DpoWalkthroughReport
]:
    gae_rewards = torch.tensor([[0.0, 0.0, 1.0, 99.0]], dtype=torch.float64)
    gae_values = torch.tensor([[0.2, 0.4, 0.6, 50.0]], dtype=torch.float64)
    gae_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    gae_adv, gae_ret = compute_gae_advantage_return(
        gae_rewards, gae_values, gae_mask, gamma=1.0, lam=0.95, whiten=False
    )
    gae_report: GaeWalkthroughReport = {
        "gamma": 1.0,
        "lam": 0.95,
        "rewards": [0.0, 0.0, 1.0, 99.0],
        "values": [0.2, 0.4, 0.6, 50.0],
        "response_mask": [1, 1, 1, 0],
        "advantages": [round(float(x), 6) for x in gae_adv.squeeze(0).tolist()],
        "returns": [round(float(x), 6) for x in gae_ret.squeeze(0).tolist()],
    }

    pol_w = torch.tensor([-10.0], dtype=torch.float64, requires_grad=True)
    pol_l = torch.tensor([-12.0], dtype=torch.float64, requires_grad=True)
    ref_w = torch.tensor([-11.0], dtype=torch.float64)
    ref_l = torch.tensor([-11.0], dtype=torch.float64)
    dpo_res = compute_dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1)
    grad_w, grad_l = torch.autograd.grad(dpo_res.loss, (pol_w, pol_l))
    dpo_report: DpoWalkthroughReport = {
        "beta": 0.1,
        "chosen_reward": round(float(dpo_res.chosen_rewards[0].item()), 6),
        "rejected_reward": round(float(dpo_res.rejected_rewards[0].item()), 6),
        "reward_margin": round(dpo_res.reward_margin, 6),
        "loss": round(float(dpo_res.loss.item()), 6),
        "accuracy": dpo_res.accuracy,
        "grad_chosen_logp": round(float(grad_w[0].item()), 6),
        "grad_rejected_logp": round(float(grad_l[0].item()), 6),
    }
    return gae_report, dpo_report


def run_exercise1_suite() -> Exercise1Report:
    """Run all Exercise 1 hand-worked numerical checks and PyTorch autograd proofs."""
    kl_pointwise, kl_mc = _run_kl_probes()
    gae_report, dpo_report = _run_gae_and_dpo_walkthroughs()
    return {
        "grpo_walkthrough": _run_grpo_walkthrough(),
        "ppo_clip_autograd_probe": _run_ppo_clip_probe(),
        "kl_pointwise": kl_pointwise,
        "kl_monte_carlo_50k": kl_mc,
        "gae_walkthrough": gae_report,
        "dpo_walkthrough": dpo_report,
    }


def _build_grid_report(
    model: ModelSpec, cluster: ClusterSpec, grid: GridSpec
) -> ClusterGridReport:
    """Evaluate SFT, DPO, PPO, and GRPO (G in {4, 8, 16}) for one model/cluster."""
    specs: list[tuple[str, WorkloadSpec]] = [
        (
            "SFT",
            WorkloadSpec(
                paradigm="sft",
                prompts_per_step=grid.prompts_per_step,
                group_size=1,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
            ),
        ),
        (
            "DPO (online Ref)",
            WorkloadSpec(
                paradigm="dpo",
                prompts_per_step=grid.prompts_per_step,
                group_size=2,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
                ref_precomputed=False,
            ),
        ),
        (
            "DPO (precomputed Ref)",
            WorkloadSpec(
                paradigm="dpo",
                prompts_per_step=grid.prompts_per_step,
                group_size=2,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
                ref_precomputed=True,
            ),
        ),
        (
            "PPO (4-model + RM, G=1)",
            WorkloadSpec(
                paradigm="ppo",
                prompts_per_step=grid.prompts_per_step,
                group_size=1,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
            ),
        ),
        (
            "GRPO (rule verifier, G=4)",
            WorkloadSpec(
                paradigm="grpo",
                prompts_per_step=grid.prompts_per_step,
                group_size=4,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
            ),
        ),
        (
            "GRPO (rule verifier, G=8)",
            WorkloadSpec(
                paradigm="grpo",
                prompts_per_step=grid.prompts_per_step,
                group_size=8,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
            ),
        ),
        (
            "GRPO (rule verifier, G=16)",
            WorkloadSpec(
                paradigm="grpo",
                prompts_per_step=grid.prompts_per_step,
                group_size=16,
                prompt_len=grid.prompt_len,
                response_len=grid.response_len,
                max_response_len=grid.max_response_len,
                rollout_tp_size=grid.rollout_tp_size,
            ),
        ),
    ]
    return {
        "model": _serialize_model(model),
        "cluster": _serialize_cluster(cluster),
        "prompt_len": grid.prompt_len,
        "response_len": grid.response_len,
        "max_response_len": grid.max_response_len,
        "prompts_per_step": grid.prompts_per_step,
        "rollout_tp_size": grid.rollout_tp_size,
        "scenarios": [
            _serialize_analysis(analyze_post_training_step(model, cluster, wl, lbl))
            for lbl, wl in specs
        ],
    }


def _run_70b_stress_and_ablation(
    model_70b: ModelSpec, cluster_32: ClusterSpec, cluster_64: ClusterSpec
) -> tuple[list[PostTrainingAnalysisDict], list[PostTrainingAnalysisDict]]:
    """Run 32-GPU HBM stress comparison and old_log_prob bypass ablation."""
    stress_32 = [
        _serialize_analysis(
            analyze_post_training_step(
                model_70b,
                cluster_32,
                WorkloadSpec(
                    paradigm="ppo",
                    prompts_per_step=128,
                    group_size=1,
                    prompt_len=512,
                    response_len=2048,
                    max_response_len=6144,
                    rollout_tp_size=4,
                ),
                label="70B PPO (32x H100, no offload)",
            )
        ),
        _serialize_analysis(
            analyze_post_training_step(
                model_70b,
                cluster_32,
                WorkloadSpec(
                    paradigm="grpo",
                    prompts_per_step=128,
                    group_size=8,
                    prompt_len=512,
                    response_len=2048,
                    max_response_len=6144,
                    rollout_tp_size=4,
                ),
                label="70B GRPO G=8 (32x H100, no offload)",
            )
        ),
    ]
    old_lp_ablation = [
        _serialize_analysis(
            analyze_post_training_step(
                model_70b,
                cluster_64,
                WorkloadSpec(
                    paradigm="grpo",
                    prompts_per_step=128,
                    group_size=8,
                    prompt_len=512,
                    response_len=2048,
                    max_response_len=6144,
                    rollout_tp_size=4,
                    bypass_old_logprob=False,
                ),
                label="70B GRPO G=8 long-tail (recompute old_log_prob)",
            )
        ),
        _serialize_analysis(
            analyze_post_training_step(
                model_70b,
                cluster_64,
                WorkloadSpec(
                    paradigm="grpo",
                    prompts_per_step=128,
                    group_size=8,
                    prompt_len=512,
                    response_len=2048,
                    max_response_len=6144,
                    rollout_tp_size=4,
                    bypass_old_logprob=True,
                ),
                label="70B GRPO G=8 long-tail (bypass_mode)",
            )
        ),
    ]
    return stress_32, old_lp_ablation


def run_exercise2_suite() -> Exercise2Report:
    """Run Exercise 2 memory & step-time breakdown across 7B/8-GPU and 70B clusters."""
    model_7b = ModelSpec(
        name="7B-GQA", params_billion=7.0, num_layers=32, num_kv_heads=8, head_dim=128
    )
    cluster_8 = ClusterSpec(
        name="8x-H100-80GiB",
        num_gpus=8,
        hbm_gib_per_gpu=80.0,
        peak_bf16_tflops=989.0,
        hbm_bw_gb_s=3350.0,
        sync_bw_gb_s=300.0,
    )
    model_70b = ModelSpec(
        name="70B-GQA", params_billion=70.0, num_layers=80, num_kv_heads=8, head_dim=128
    )
    cluster_64 = ClusterSpec(
        name="64x-H100-80GiB",
        num_gpus=64,
        hbm_gib_per_gpu=80.0,
        peak_bf16_tflops=989.0,
        hbm_bw_gb_s=3350.0,
        sync_bw_gb_s=120.0,
    )
    cluster_32 = ClusterSpec(
        name="32x-H100-80GiB",
        num_gpus=32,
        hbm_gib_per_gpu=80.0,
        peak_bf16_tflops=989.0,
        hbm_bw_gb_s=3350.0,
        sync_bw_gb_s=120.0,
    )

    stress_32, old_lp_ablation = _run_70b_stress_and_ablation(
        model_70b, cluster_32, cluster_64
    )
    return {
        "cluster_7b_8gpu_longtail": _build_grid_report(
            model_7b,
            cluster_8,
            GridSpec(
                prompts_per_step=64,
                prompt_len=512,
                response_len=1024,
                max_response_len=3072,
                rollout_tp_size=1,
            ),
        ),
        "cluster_70b_64gpu_uniform": _build_grid_report(
            model_70b,
            cluster_64,
            GridSpec(
                prompts_per_step=128,
                prompt_len=512,
                response_len=2048,
                max_response_len=2048,
                rollout_tp_size=4,
            ),
        ),
        "cluster_70b_64gpu_longtail": _build_grid_report(
            model_70b,
            cluster_64,
            GridSpec(
                prompts_per_step=128,
                prompt_len=512,
                response_len=2048,
                max_response_len=6144,
                rollout_tp_size=4,
            ),
        ),
        "cluster_70b_32gpu_stress": stress_32,
        "old_logprob_bypass_ablation": old_lp_ablation,
    }
