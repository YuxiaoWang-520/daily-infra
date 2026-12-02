"""Reference solutions for Section 04.09: Speculative Decoding & Lossless Verification.

Pure Python standard-library implementation covering:
1. Exercise 1: Exact analytical modified rejection sampling verifier, naive
   resample-from-p bug contrast, one-hot greedy draft verification, and
   multi-token verification with bonus token & KV-cache rollback.
2. Exercise 2: Leviathan et al. (2023) Theorem 3.8 expected tokens & speedup,
   Roofline-aware batch-size crossover analysis, and vLLM-compatible dynamic
   speculative decoding schedule synthesis.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from exercises import (
    BatchSpeedupPoint,
    ExactMarginalReport,
    HardwareModelSpec,
    ResampleMode,
    RooflineRegime,
    StepVerificationResult,
)

_PROB_SUM_TOL = 1e-9
_RESIDUAL_ZERO_TOL = 1e-15
_ALPHA_ONE_TOL = 1e-8


@dataclass(frozen=True)
class SinglePositionMCReport:
    """Monte-Carlo verification report for single-position rejection sampling."""

    resample_mode: ResampleMode
    num_trials: int
    seed: int
    empirical_p: tuple[float, ...]
    target_p: tuple[float, ...]
    analytical_output_p: tuple[float, ...]
    empirical_acceptance_rate: float
    analytical_acceptance_rate: float
    max_abs_error_vs_target: float
    tv_distance_vs_target: float
    max_abs_error_vs_analytical: float


@dataclass(frozen=True)
class MarkovSequenceReport:
    """Multi-step Markov rollout report verifying distribution and KV rollback."""

    resample_mode: ResampleMode
    gamma: int
    num_episodes: int
    mean_tokens_per_target_forward: float
    draft_acceptance_rate: float
    bonus_token_rate: float
    mean_rolled_back_kv_slots_per_step: float
    step1_exact: tuple[float, ...]
    step1_empirical: tuple[float, ...]
    step1_tv_distance: float
    step2_exact: tuple[float, ...]
    step2_empirical: tuple[float, ...]
    step2_tv_distance: float


@dataclass(frozen=True)
class IdealSpeedupGridEntry:
    """One (alpha, cost_ratio) entry from Theorem 3.8 optimal-gamma search."""

    alpha: float
    cost_ratio: float
    optimal_gamma: int
    optimal_speedup: float
    expected_tokens_at_opt: float


@dataclass(frozen=True)
class Exercise1SuiteReport:
    """Structured output for all Exercise 1 CPU experiments."""

    textbook_3token_exact_residual: ExactMarginalReport
    textbook_3token_exact_naive_bug: ExactMarginalReport
    onehot_greedy_draft_exact_residual: ExactMarginalReport
    mc_single_position_residual: SinglePositionMCReport
    mc_single_position_naive_bug: SinglePositionMCReport
    markov_multi_step_residual: MarkovSequenceReport
    markov_multi_step_naive_bug: MarkovSequenceReport


@dataclass(frozen=True)
class Exercise2SuiteReport:
    """Structured output for all Exercise 2 Roofline & scheduling experiments."""

    reference_spec: HardwareModelSpec
    weight_only_ridge_tokens: float
    ideal_theorem38_grid: tuple[IdealSpeedupGridEntry, ...]
    batch_sweep_alpha075_gamma4: tuple[BatchSpeedupPoint, ...]
    crossover_batch_size_alpha075_gamma4: int | None
    synthesized_dynamic_sd_schedule_alpha075: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class _MarkovEpisodeConfig:
    """Internal parameters for running one multi-step Markov rollout."""

    start_token: int
    gamma: int
    target_new_tokens: int
    resample_mode: ResampleMode


@dataclass(frozen=True)
class _MarkovEpisodeOutcome:
    """Per-episode token observations and verification counters."""

    step1_token: int
    step2_token: int
    target_forwards: int
    emitted_tokens: int
    drafts: int
    accepted_drafts: int
    bonus_events: int
    rolled_back_slots: int


def _validate_resample_mode(resample_mode: str) -> ResampleMode:
    """Ensure resample_mode is one of the supported literal values."""
    if resample_mode == "residual":
        return "residual"
    if resample_mode == "naive_target":
        return "naive_target"
    raise ValueError(f"Unsupported resample_mode: {resample_mode!r}.")


def validate_distribution(probs: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate and convert a discrete probability vector to a float tuple."""
    if not probs:
        raise ValueError(f"{name} must be non-empty.")
    values = tuple(float(v) for v in probs)
    for idx, val in enumerate(values):
        if not math.isfinite(val) or val < -1e-12:
            raise ValueError(f"{name}[{idx}] must be finite and >= 0, got {val!r}.")
    clipped = tuple(0.0 if v < 0.0 else v for v in values)
    total = math.fsum(clipped)
    if abs(total - 1.0) > _PROB_SUM_TOL:
        raise ValueError(f"{name} must sum to 1.0 within {_PROB_SUM_TOL}, got {total}.")
    return clipped


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    """Sample a token index from a discrete probability vector."""
    u = rng.random()
    cumulative = 0.0
    last_positive = -1
    for idx, prob in enumerate(probs):
        if prob > 0.0:
            last_positive = idx
            cumulative += prob
            if u < cumulative:
                return idx
    if last_positive < 0:
        raise ValueError("Cannot sample from a distribution with zero total mass.")
    return last_positive


def acceptance_probability(
    target_p: Sequence[float],
    draft_q: Sequence[float],
    token_id: int,
) -> float:
    """Compute modified rejection acceptance probability min(1, p(x) / q(x)).

    Convention: a token with ``draft_q[token_id] == 0.0`` cannot be drawn by
    the draft distribution; if passed externally, returning ``0.0`` rejects it
    safely without division by zero.
    """
    p = validate_distribution(target_p, "target_p")
    q = validate_distribution(draft_q, "draft_q")
    if len(p) != len(q):
        raise ValueError(f"Vocab size mismatch: len(p)={len(p)} vs len(q)={len(q)}.")
    if not 0 <= token_id < len(p):
        raise ValueError(f"token_id {token_id} out of range [0, {len(p)}).")
    if q[token_id] == 0.0:
        return 0.0
    return min(1.0, p[token_id] / q[token_id])


def residual_distribution(
    target_p: Sequence[float],
    draft_q: Sequence[float],
) -> tuple[float, ...]:
    """Return normalized residual distribution norm(max(0, p(x) - q(x)))."""
    p = validate_distribution(target_p, "target_p")
    q = validate_distribution(draft_q, "draft_q")
    if len(p) != len(q):
        raise ValueError(f"Vocab size mismatch: len(p)={len(p)} vs len(q)={len(q)}.")
    raw = tuple(max(0.0, px - qx) for px, qx in zip(p, q, strict=True))
    mass = math.fsum(raw)
    if mass <= _RESIDUAL_ZERO_TOL:
        return (0.0,) * len(p)
    return tuple(val / mass for val in raw)


def exact_marginal_distribution(
    target_p: Sequence[float],
    draft_q: Sequence[float],
    *,
    resample_mode: ResampleMode = "residual",
) -> ExactMarginalReport:
    """Analytically compute exact output marginal over all (x, accept/reject) paths."""
    mode = _validate_resample_mode(resample_mode)
    p = validate_distribution(target_p, "target_p")
    q = validate_distribution(draft_q, "draft_q")
    if len(p) != len(q):
        raise ValueError(f"Vocab size mismatch: len(p)={len(p)} vs len(q)={len(q)}.")

    accept_mass_by_token = tuple(
        qx * min(1.0, px / qx) if qx > 0.0 else 0.0 for px, qx in zip(p, q, strict=True)
    )
    acceptance_prob = math.fsum(accept_mass_by_token)
    rejection_prob = max(0.0, 1.0 - acceptance_prob)
    res_p = residual_distribution(p, q)
    fallback = res_p if mode == "residual" else p
    output_p = tuple(
        acc_x + rejection_prob * fb_x
        for acc_x, fb_x in zip(accept_mass_by_token, fallback, strict=True)
    )
    diffs = tuple(abs(out_x - px) for out_x, px in zip(output_p, p, strict=True))

    return ExactMarginalReport(
        target_p=p,
        draft_q=q,
        resample_mode=mode,
        acceptance_prob=acceptance_prob,
        rejection_prob=rejection_prob,
        residual_p=res_p,
        output_p=output_p,
        max_abs_error=max(diffs),
        total_variation_distance=0.5 * math.fsum(diffs),
    )


def _validate_step_inputs(
    draft_tokens: Sequence[int],
    target_probs: Sequence[Sequence[float]],
    draft_probs: Sequence[Sequence[float]],
    prefix_kv_len: int,
    resample_mode: str,
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]], ResampleMode]:
    """Validate inputs for verify_speculative_step and return checked distributions."""
    mode = _validate_resample_mode(resample_mode)
    if prefix_kv_len < 0:
        raise ValueError(f"prefix_kv_len must be >= 0, got {prefix_kv_len}.")
    gamma = len(draft_tokens)
    if gamma <= 0:
        raise ValueError("draft_tokens must contain at least one candidate token.")
    if len(target_probs) != gamma + 1:
        raise ValueError(
            f"target_probs must have length gamma + 1 ({gamma + 1}), "
            f"got {len(target_probs)}."
        )
    if len(draft_probs) != gamma:
        raise ValueError(
            f"draft_probs must have length gamma ({gamma}), got {len(draft_probs)}."
        )

    validated_p = [
        validate_distribution(dist, f"target_probs[{i}]")
        for i, dist in enumerate(target_probs)
    ]
    validated_q = [
        validate_distribution(dist, f"draft_probs[{i}]")
        for i, dist in enumerate(draft_probs)
    ]
    vocab_size = len(validated_p[0])
    for i, dist in enumerate(validated_p):
        if len(dist) != vocab_size:
            raise ValueError(f"target_probs[{i}] vocab size mismatch.")
    for i, dist in enumerate(validated_q):
        if len(dist) != vocab_size:
            raise ValueError(f"draft_probs[{i}] vocab size mismatch.")
    for i, tok in enumerate(draft_tokens):
        if not 0 <= tok < vocab_size:
            raise ValueError(f"draft_tokens[{i}]={tok} out of range [0, {vocab_size}).")
    return validated_p, validated_q, mode


def _sample_correction_token(
    target_p: tuple[float, ...],
    draft_q: tuple[float, ...],
    resample_mode: ResampleMode,
    rng: random.Random,
) -> int:
    """Sample a correction token upon rejection using residual or naive fallback."""
    if resample_mode == "residual":
        res_p = residual_distribution(target_p, draft_q)
        if math.fsum(res_p) > 0.0:
            return _sample_categorical(res_p, rng)
    return _sample_categorical(target_p, rng)


def verify_speculative_step(
    draft_tokens: Sequence[int],
    target_probs: Sequence[Sequence[float]],
    draft_probs: Sequence[Sequence[float]],
    *,
    prefix_kv_len: int,
    rng: random.Random,
    resample_mode: ResampleMode = "residual",
) -> StepVerificationResult:
    """Verify gamma draft tokens sequentially with bonus token and KV rollback."""
    validated_p, validated_q, mode = _validate_step_inputs(
        draft_tokens, target_probs, draft_probs, prefix_kv_len, resample_mode
    )
    gamma = len(draft_tokens)
    query_len = 1 + gamma
    tentative_kv_len = prefix_kv_len + query_len

    emitted: list[int] = []
    first_rejected_pos: int | None = None
    for pos, cand in enumerate(draft_tokens):
        p_pos = validated_p[pos]
        q_pos = validated_q[pos]
        accept_prob = 0.0 if q_pos[cand] == 0.0 else min(1.0, p_pos[cand] / q_pos[cand])
        if rng.random() < accept_prob:
            emitted.append(cand)
            continue
        first_rejected_pos = pos
        emitted.append(_sample_correction_token(p_pos, q_pos, mode, rng))
        break

    used_bonus_token = first_rejected_pos is None
    if used_bonus_token:
        emitted.append(_sample_categorical(validated_p[gamma], rng))

    num_accepted_drafts = gamma if first_rejected_pos is None else first_rejected_pos
    num_rejected_drafts = gamma - num_accepted_drafts
    # Mirrors vLLM input_batch.py (_post_update_kernel):
    # computed_delta = query_len - num_rejected
    kv_len_after = prefix_kv_len + (query_len - num_rejected_drafts)

    return StepVerificationResult(
        emitted_tokens=tuple(emitted),
        num_draft_tokens=gamma,
        num_accepted_drafts=num_accepted_drafts,
        num_rejected_drafts=num_rejected_drafts,
        used_bonus_token=used_bonus_token,
        first_rejected_pos=first_rejected_pos,
        kv_len_before=prefix_kv_len,
        tentative_kv_len=tentative_kv_len,
        kv_len_after=kv_len_after,
        rolled_back_kv_slots=tentative_kv_len - kv_len_after,
    )


def simulate_single_position_mc(
    target_p: Sequence[float],
    draft_q: Sequence[float],
    *,
    num_trials: int = 100_000,
    seed: int = 20261202,
    resample_mode: ResampleMode = "residual",
) -> SinglePositionMCReport:
    """Monte-Carlo verification of single-position rejection sampling distribution."""
    if num_trials <= 0:
        raise ValueError(f"num_trials must be > 0, got {num_trials}.")
    mode = _validate_resample_mode(resample_mode)
    report = exact_marginal_distribution(target_p, draft_q, resample_mode=mode)
    rng = random.Random(seed)
    counts = [0] * len(report.target_p)
    accepted_count = 0
    has_residual_mass = math.fsum(report.residual_p) > 0.0
    fallback = (
        report.residual_p
        if mode == "residual" and has_residual_mass
        else report.target_p
    )

    for _ in range(num_trials):
        cand = _sample_categorical(report.draft_q, rng)
        accept_prob = min(1.0, report.target_p[cand] / report.draft_q[cand])
        if rng.random() < accept_prob:
            accepted_count += 1
            counts[cand] += 1
        else:
            counts[_sample_categorical(fallback, rng)] += 1

    empirical_p = tuple(c / num_trials for c in counts)
    diffs_vs_target = tuple(
        abs(e - t) for e, t in zip(empirical_p, report.target_p, strict=True)
    )
    diffs_vs_analytical = tuple(
        abs(e - a) for e, a in zip(empirical_p, report.output_p, strict=True)
    )
    return SinglePositionMCReport(
        resample_mode=mode,
        num_trials=num_trials,
        seed=seed,
        empirical_p=empirical_p,
        target_p=report.target_p,
        analytical_output_p=report.output_p,
        empirical_acceptance_rate=accepted_count / num_trials,
        analytical_acceptance_rate=report.acceptance_prob,
        max_abs_error_vs_target=max(diffs_vs_target),
        tv_distance_vs_target=0.5 * math.fsum(diffs_vs_target),
        max_abs_error_vs_analytical=max(diffs_vs_analytical),
    )


def _validate_markov_transitions(
    target_transitions: Sequence[Sequence[float]],
    draft_transitions: Sequence[Sequence[float]],
    start_token: int,
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Validate non-empty square Markov transition matrices and start_token."""
    vocab_size = len(target_transitions)
    if vocab_size == 0:
        raise ValueError("target_transitions must be non-empty.")
    if len(draft_transitions) != vocab_size:
        raise ValueError("Transition matrix vocab sizes must match.")
    if not 0 <= start_token < vocab_size:
        raise ValueError(f"start_token {start_token} out of range [0, {vocab_size}).")

    validated_p = [
        validate_distribution(row, f"target_transitions[{i}]")
        for i, row in enumerate(target_transitions)
    ]
    validated_q = [
        validate_distribution(row, f"draft_transitions[{i}]")
        for i, row in enumerate(draft_transitions)
    ]
    for i, row in enumerate(validated_p):
        if len(row) != vocab_size:
            raise ValueError(
                f"target_transitions[{i}] length {len(row)} != vocab_size {vocab_size}."
            )
    for i, row in enumerate(validated_q):
        if len(row) != vocab_size:
            raise ValueError(
                f"draft_transitions[{i}] length {len(row)} != vocab_size {vocab_size}."
            )
    return validated_p, validated_q


def _run_markov_episode(
    validated_p: Sequence[tuple[float, ...]],
    validated_q: Sequence[tuple[float, ...]],
    config: _MarkovEpisodeConfig,
    rng: random.Random,
) -> _MarkovEpisodeOutcome:
    """Execute one multi-step speculative rollout and check KV invariants."""
    seq = [config.start_token]
    kv_len = 0
    forwards = emitted = drafts = accepted = bonus = rolled_back = 0

    while len(seq) - 1 < config.target_new_tokens:
        cur = seq[-1]
        draft_toks: list[int] = []
        draft_ps: list[tuple[float, ...]] = []
        for _ in range(config.gamma):
            q_row = validated_q[cur]
            cand = _sample_categorical(q_row, rng)
            draft_toks.append(cand)
            draft_ps.append(q_row)
            cur = cand

        target_ps = [validated_p[seq[-1]]] + [validated_p[tok] for tok in draft_toks]
        res = verify_speculative_step(
            draft_toks,
            target_ps,
            draft_ps,
            prefix_kv_len=kv_len,
            rng=rng,
            resample_mode=config.resample_mode,
        )
        if res.rolled_back_kv_slots != res.num_rejected_drafts:
            raise RuntimeError("KV rollback mismatch invariant violated.")
        if res.kv_len_after != kv_len + 1 + res.num_accepted_drafts:
            raise RuntimeError("KV length advance invariant violated.")

        forwards += 1
        emitted += len(res.emitted_tokens)
        drafts += res.num_draft_tokens
        accepted += res.num_accepted_drafts
        bonus += int(res.used_bonus_token)
        rolled_back += res.rolled_back_kv_slots
        seq.extend(res.emitted_tokens)
        kv_len = res.kv_len_after

    return _MarkovEpisodeOutcome(
        step1_token=seq[1],
        step2_token=seq[2],
        target_forwards=forwards,
        emitted_tokens=emitted,
        drafts=drafts,
        accepted_drafts=accepted,
        bonus_events=bonus,
        rolled_back_slots=rolled_back,
    )


def simulate_markov_sequence_verification(
    target_transitions: Sequence[Sequence[float]],
    draft_transitions: Sequence[Sequence[float]],
    *,
    start_token: int = 0,
    gamma: int = 3,
    target_new_tokens: int = 12,
    num_episodes: int = 20_000,
    seed: int = 20261202,
    resample_mode: ResampleMode = "residual",
) -> MarkovSequenceReport:
    """Compare multi-step speculative decoding against pure target Markov rollouts."""
    mode = _validate_resample_mode(resample_mode)
    if gamma <= 0 or num_episodes <= 0:
        raise ValueError("gamma and num_episodes must be > 0.")
    if target_new_tokens < 2:
        raise ValueError(
            f"target_new_tokens must be >= 2 to compute step-2 marginals, "
            f"got {target_new_tokens}."
        )
    validated_p, validated_q = _validate_markov_transitions(
        target_transitions, draft_transitions, start_token
    )
    vocab_size = len(validated_p)
    step1_exact = validated_p[start_token]
    step2_exact = tuple(
        math.fsum(
            step1_exact[prev] * validated_p[prev][nxt] for prev in range(vocab_size)
        )
        for nxt in range(vocab_size)
    )

    config = _MarkovEpisodeConfig(
        start_token=start_token,
        gamma=gamma,
        target_new_tokens=target_new_tokens,
        resample_mode=mode,
    )
    rng = random.Random(seed)
    step1_counts = [0] * vocab_size
    step2_counts = [0] * vocab_size
    forwards = emitted = drafts = accepted = bonus = rolled_back = 0

    for _ in range(num_episodes):
        out = _run_markov_episode(validated_p, validated_q, config, rng)
        step1_counts[out.step1_token] += 1
        step2_counts[out.step2_token] += 1
        forwards += out.target_forwards
        emitted += out.emitted_tokens
        drafts += out.drafts
        accepted += out.accepted_drafts
        bonus += out.bonus_events
        rolled_back += out.rolled_back_slots

    step1_emp = tuple(c / num_episodes for c in step1_counts)
    step2_emp = tuple(c / num_episodes for c in step2_counts)
    return MarkovSequenceReport(
        resample_mode=mode,
        gamma=gamma,
        num_episodes=num_episodes,
        mean_tokens_per_target_forward=emitted / forwards,
        draft_acceptance_rate=accepted / drafts,
        bonus_token_rate=bonus / forwards,
        mean_rolled_back_kv_slots_per_step=rolled_back / forwards,
        step1_exact=step1_exact,
        step1_empirical=step1_emp,
        step1_tv_distance=0.5
        * math.fsum(abs(a - b) for a, b in zip(step1_emp, step1_exact, strict=True)),
        step2_exact=step2_exact,
        step2_empirical=step2_emp,
        step2_tv_distance=0.5
        * math.fsum(abs(a - b) for a, b in zip(step2_emp, step2_exact, strict=True)),
    )


# ---------------------------------------------------------------------------
# Exercise 2: Speedup Model & Roofline Batch-Size Crossover Analyzer
# ---------------------------------------------------------------------------


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Compute E[tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha) (or gamma + 1)."""
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}.")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}.")
    if gamma == 0:
        return 1.0
    if 1.0 - alpha < _ALPHA_ONE_TOL:
        return math.fsum(alpha**k for k in range(gamma + 1))
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def ideal_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Compute Leviathan et al. (2023) Theorem 3.8 wall-clock speedup factor."""
    if not math.isfinite(cost_ratio) or cost_ratio < 0.0:
        raise ValueError(f"cost_ratio must be finite and >= 0, got {cost_ratio!r}.")
    return expected_tokens_per_step(alpha, gamma) / (gamma * cost_ratio + 1.0)


def optimal_gamma_ideal(
    alpha: float,
    cost_ratio: float,
    max_gamma: int = 16,
) -> tuple[int, float]:
    """Search gamma in 0..max_gamma and return (best_gamma, best_speedup)."""
    if max_gamma < 0:
        raise ValueError(f"max_gamma must be >= 0, got {max_gamma}.")
    best_gamma = 0
    # Evaluates gamma=0 so alpha and cost_ratio are validated even if max_gamma == 0.
    best_speedup = ideal_speedup(alpha, 0, cost_ratio)
    for gamma in range(1, max_gamma + 1):
        spd = ideal_speedup(alpha, gamma, cost_ratio)
        if spd > best_speedup + 1e-12:
            best_gamma = gamma
            best_speedup = spd
    return best_gamma, best_speedup


def _validate_hardware_spec(spec: HardwareModelSpec) -> None:
    """Validate positive finite parameters in HardwareModelSpec."""
    for name, value in (
        ("target_params", spec.target_params),
        ("bytes_per_param", spec.bytes_per_param),
        ("effective_peak_tflops", spec.effective_peak_tflops),
        ("effective_hbm_bw_gb_s", spec.effective_hbm_bw_gb_s),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    if not math.isfinite(spec.draft_param_ratio) or not (
        0.0 < spec.draft_param_ratio <= 1.0
    ):
        raise ValueError(
            f"draft_param_ratio must be in (0, 1], got {spec.draft_param_ratio!r}."
        )
    if not math.isfinite(spec.kv_bytes_per_req) or spec.kv_bytes_per_req < 0.0:
        raise ValueError(
            f"kv_bytes_per_req must be finite and >= 0, got {spec.kv_bytes_per_req!r}."
        )


def ridge_point_tokens(spec: HardwareModelSpec) -> float:
    """Compute weight-only Roofline token ridge point M* = I* * bytes_per_param / 2."""
    _validate_hardware_spec(spec)
    # Peak FLOPs/s divided by HBM bytes/s gives hardware ridge intensity I* (FLOP/byte).
    # For dense GEMMs, M tokens do 2*N*M FLOPs while reading bytes_per_param*N bytes:
    # I(M) = 2 * M / bytes_per_param  =>  M* = I* * bytes_per_param / 2.
    peak_flops_s = spec.effective_peak_tflops * 1e12
    hbm_bw_bytes_s = spec.effective_hbm_bw_gb_s * 1e9
    return (peak_flops_s / hbm_bw_bytes_s) * spec.bytes_per_param / 2.0


def _roofline_forward_ms(
    spec: HardwareModelSpec,
    *,
    num_tokens: int,
    batch_size: int,
    is_draft: bool = False,
) -> tuple[float, RooflineRegime]:
    """Return (step_time_ms, regime) for one target or draft forward pass."""
    scale = spec.draft_param_ratio if is_draft else 1.0
    params = spec.target_params * scale
    total_bytes = (
        params * spec.bytes_per_param + batch_size * spec.kv_bytes_per_req * scale
    )
    mem_time_s = total_bytes / (spec.effective_hbm_bw_gb_s * 1e9)
    comp_time_s = (2.0 * params * num_tokens) / (spec.effective_peak_tflops * 1e12)
    if comp_time_s > mem_time_s:
        return comp_time_s * 1e3, "compute_bound"
    return mem_time_s * 1e3, "memory_bound"


def evaluate_batch_speedup(
    spec: HardwareModelSpec,
    batch_size: int,
    gamma: int,
    alpha: float,
) -> BatchSpeedupPoint:
    """Evaluate Roofline-aware speculative decoding speedup at batch_size."""
    _validate_hardware_spec(spec)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")
    expected_toks = expected_tokens_per_step(alpha, gamma)

    base_ms, base_regime = _roofline_forward_ms(
        spec, num_tokens=batch_size, batch_size=batch_size
    )
    base_tps = batch_size / (base_ms * 1e-3)
    if gamma == 0:
        return BatchSpeedupPoint(
            batch_size=batch_size,
            gamma=0,
            alpha=alpha,
            expected_tokens=1.0,
            target_base_ms=base_ms,
            target_verify_ms=base_ms,
            draft_total_ms=0.0,
            baseline_regime=base_regime,
            verify_regime=base_regime,
            effective_speedup=1.0,
            throughput_tok_s=base_tps,
            baseline_throughput_tok_s=base_tps,
        )

    verify_ms, verify_regime = _roofline_forward_ms(
        spec, num_tokens=batch_size * (gamma + 1), batch_size=batch_size
    )
    draft_step_ms, _ = _roofline_forward_ms(
        spec, num_tokens=batch_size, batch_size=batch_size, is_draft=True
    )
    draft_total_ms = gamma * draft_step_ms
    spec_tps = (batch_size * expected_toks) / ((verify_ms + draft_total_ms) * 1e-3)

    return BatchSpeedupPoint(
        batch_size=batch_size,
        gamma=gamma,
        alpha=alpha,
        expected_tokens=expected_toks,
        target_base_ms=base_ms,
        target_verify_ms=verify_ms,
        draft_total_ms=draft_total_ms,
        baseline_regime=base_regime,
        verify_regime=verify_regime,
        effective_speedup=spec_tps / base_tps,
        throughput_tok_s=spec_tps,
        baseline_throughput_tok_s=base_tps,
    )


def find_crossover_batch_size(
    spec: HardwareModelSpec,
    gamma: int,
    alpha: float,
    max_batch_size: int = 1024,
) -> int | None:
    """Return the smallest batch_size where fixed-gamma speedup drops below 1.0."""
    _validate_hardware_spec(spec)
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0 to find crossover, got {gamma}.")
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}.")
    expected_tokens_per_step(alpha, gamma)

    for batch_size in range(1, max_batch_size + 1):
        pt = evaluate_batch_speedup(spec, batch_size, gamma, alpha)
        if pt.effective_speedup < 1.0:
            return batch_size
    return None


def build_dynamic_sd_schedule(
    spec: HardwareModelSpec,
    alpha: float,
    max_batch_size: int,
    max_gamma: int = 8,
) -> list[tuple[int, int, int]]:
    """Synthesize a vLLM-compatible [(range_start, range_end, K), ...] schedule."""
    _validate_hardware_spec(spec)
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}.")
    if max_gamma < 0:
        raise ValueError(f"max_gamma must be >= 0, got {max_gamma}.")
    expected_tokens_per_step(alpha, 0)

    best_ks: list[int] = []
    for batch_size in range(1, max_batch_size + 1):
        best_k = 0
        best_speedup = 1.0
        for candidate_k in range(1, max_gamma + 1):
            pt = evaluate_batch_speedup(spec, batch_size, candidate_k, alpha)
            if pt.effective_speedup > best_speedup + 1e-12:
                best_k = candidate_k
                best_speedup = pt.effective_speedup
        best_ks.append(best_k)

    schedule: list[tuple[int, int, int]] = []
    range_start = 1
    current_k = best_ks[0]
    for offset in range(1, len(best_ks)):
        batch_size = offset + 1
        k_val = best_ks[offset]
        if k_val != current_k:
            schedule.append((range_start, batch_size - 1, current_k))
            range_start = batch_size
            current_k = k_val
    schedule.append((range_start, max_batch_size, current_k))
    return schedule


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run all Exercise 1 experiments (analytical + Monte-Carlo + multi-step KV)."""
    target_p = (0.4, 0.4, 0.2)
    draft_q = (0.6, 0.3, 0.1)
    greedy_one_hot_q = (1.0, 0.0, 0.0)
    target_transitions = (
        (0.4, 0.4, 0.2),
        (0.2, 0.5, 0.3),
        (0.3, 0.2, 0.5),
    )
    draft_transitions = (
        (0.6, 0.3, 0.1),
        (0.35, 0.45, 0.2),
        (0.15, 0.35, 0.5),
    )
    return Exercise1SuiteReport(
        textbook_3token_exact_residual=exact_marginal_distribution(
            target_p, draft_q, resample_mode="residual"
        ),
        textbook_3token_exact_naive_bug=exact_marginal_distribution(
            target_p, draft_q, resample_mode="naive_target"
        ),
        onehot_greedy_draft_exact_residual=exact_marginal_distribution(
            target_p, greedy_one_hot_q, resample_mode="residual"
        ),
        mc_single_position_residual=simulate_single_position_mc(
            target_p,
            draft_q,
            num_trials=200_000,
            seed=20261202,
            resample_mode="residual",
        ),
        mc_single_position_naive_bug=simulate_single_position_mc(
            target_p,
            draft_q,
            num_trials=200_000,
            seed=20261202,
            resample_mode="naive_target",
        ),
        markov_multi_step_residual=simulate_markov_sequence_verification(
            target_transitions,
            draft_transitions,
            start_token=0,
            gamma=3,
            target_new_tokens=12,
            num_episodes=20_000,
            seed=20261202,
            resample_mode="residual",
        ),
        markov_multi_step_naive_bug=simulate_markov_sequence_verification(
            target_transitions,
            draft_transitions,
            start_token=0,
            gamma=3,
            target_new_tokens=12,
            num_episodes=20_000,
            seed=20261202,
            resample_mode="naive_target",
        ),
    )


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run all Exercise 2 experiments (Theorem 3.8 + Roofline batch crossover)."""
    # Synthetic BF16 14B single-GPU reference model (ridge M* = 200 tokens).
    reference_spec = HardwareModelSpec(
        target_params=14e9,
        bytes_per_param=2.0,
        effective_peak_tflops=512.0,
        effective_hbm_bw_gb_s=2560.0,
        draft_param_ratio=0.05,
        kv_bytes_per_req=0.0,
    )
    ideal_grid = tuple(
        IdealSpeedupGridEntry(
            alpha=alpha,
            cost_ratio=cost_ratio,
            optimal_gamma=best_g,
            optimal_speedup=best_s,
            expected_tokens_at_opt=expected_tokens_per_step(alpha, best_g),
        )
        for alpha in (0.5, 0.7, 0.75, 0.85, 0.9)
        for cost_ratio in (0.02, 0.05, 0.10)
        for best_g, best_s in (optimal_gamma_ideal(alpha, cost_ratio, max_gamma=16),)
    )
    batch_sweep = tuple(
        evaluate_batch_speedup(reference_spec, b, gamma=4, alpha=0.75)
        for b in (1, 8, 16, 32, 40, 64, 96, 128, 160, 200, 256)
    )
    crossover = find_crossover_batch_size(
        reference_spec, gamma=4, alpha=0.75, max_batch_size=512
    )
    dynamic_schedule = tuple(
        build_dynamic_sd_schedule(
            reference_spec, alpha=0.75, max_batch_size=256, max_gamma=8
        )
    )
    return Exercise2SuiteReport(
        reference_spec=reference_spec,
        weight_only_ridge_tokens=ridge_point_tokens(reference_spec),
        ideal_theorem38_grid=ideal_grid,
        batch_sweep_alpha075_gamma4=batch_sweep,
        crossover_batch_size_alpha075_gamma4=crossover,
        synthesized_dynamic_sd_schedule_alpha075=dynamic_schedule,
    )
