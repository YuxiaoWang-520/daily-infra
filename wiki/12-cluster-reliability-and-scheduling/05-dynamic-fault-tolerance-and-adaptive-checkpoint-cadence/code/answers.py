"""Reference solutions for Section 12.05 exercises.

Pure Python standard library implementation (Python 3.9+ compatible) covering:
1. Weibull hazard rate and discounted Gamma-Poisson conjugate hazard estimation.
2. Exact Daly optimality solver and multi-constraint adaptive cadence controller
   with asymmetric safety floor bypass, hysteresis, and monotonic `next_ckpt_step`.
3. Overflow-safe Erlang-B blocking probability and dynamic spare pool sizing.
4. Event-driven 30-day non-stationary trace simulator comparing four policies.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from exercises import (
    CadenceControllerConfig,
    CadenceDecision,
    CadenceState,
    ClusterTraceConfig,
    ControlPolicyName,
    HazardEstimatorConfig,
    HazardPosteriorState,
    PolicySimResult,
    RegimeSegment,
)

_HOURS_PER_SEC = 1.0 / 3600.0
_SECS_PER_HOUR = 3600.0
_MINUTES_PER_HOUR = 60.0
_DALY_TOL = 1e-12
_MAX_NEWTON_ITERS = 64
_TINY_X = 1e-9
_TIME_EPS = 1e-12
_MIN_ALPHA_FLOOR = 1e-12
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_MUL1 = 0xBF58476D1CE4E5B9
_SPLITMIX_MUL2 = 0x94D049BB133111EB
_MASK64 = (1 << 64) - 1
_FLOAT53_INV = 1.0 / float(1 << 53)
_CADENCE_EVAL_HOURS = 0.25
_PERSIST_ATTACK_ALPHA = 0.9
_PERSIST_DECAY_ALPHA = 0.3


class _SplitMix64:
    """Deterministic 64-bit PRNG producing open-interval (0, 1) floats."""

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK64

    def next_u64(self) -> int:
        self._state = (self._state + _SPLITMIX_GAMMA) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * _SPLITMIX_MUL1) & _MASK64
        z = ((z ^ (z >> 27)) * _SPLITMIX_MUL2) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def next_uniform_open(self) -> float:
        return ((self.next_u64() >> 11) + 0.5) * _FLOAT53_INV

    def next_exp(self, mean: float) -> float:
        return -mean * math.log(self.next_uniform_open())

    def next_index(self, limit: int) -> int:
        return int(self.next_uniform_open() * limit) % limit


@dataclass(frozen=True)
class _FailureEvent:
    time_hours: float
    repair_hours: float
    persist_sec: float
    hw_risk_score: float
    group_idx: int


@dataclass(frozen=True)
class _SimContext:
    events: tuple[_FailureEvent, ...]
    regimes: tuple[RegimeSegment, ...]
    total_hours: float
    sim_cfg: ClusterTraceConfig
    est_cfg: HazardEstimatorConfig
    cad_cfg: CadenceControllerConfig


@dataclass
class _GlobalSimState:
    wall_hours: float = 0.0
    useful_hours: float = 0.0
    ckpt_block_hours: float = 0.0
    bp_stall_hours: float = 0.0
    rollback_hours: float = 0.0
    recovery_hours: float = 0.0
    uncommitted_compute: float = 0.0
    in_flight_ckpt: tuple[float, float] | None = None
    last_ckpt_step: int = 0
    last_change_step: int = 0
    current_steps: int = 1
    next_ckpt_step: int = 1
    cadence_switches: int = 0
    checkpoints_committed: int = 0
    failures_total: int = 0
    spare_exhaustions: int = 0
    spares_integral_hours: float = 0.0
    reserved_spares: int = 0
    pending_spares: list[tuple[float, int]] = field(default_factory=list)
    repair_heap: list[float] = field(default_factory=list)
    persist_ema_sec: float = 45.0
    step_cursor: int = 0
    last_eval_t: float = 0.0
    ev_idx: int = 0


@dataclass
class _QuorumSimState:
    wall_hours: float = 0.0
    useful_hours: float = 0.0
    ckpt_block_hours: float = 0.0
    bp_stall_hours: float = 0.0
    rollback_hours: float = 0.0
    recovery_hours: float = 0.0
    cap_weighted_useful: float = 0.0
    compute_hours_since_ckpt: float = 0.0
    in_flight_persist_end: float | None = None
    last_ckpt_step: int = 0
    last_change_step: int = 0
    current_steps: int = 1
    next_ckpt_step: int = 1
    cadence_switches: int = 0
    checkpoints_committed: int = 0
    failures_total: int = 0
    spare_exhaustions: int = 0
    repair_heap: list[float] = field(default_factory=list)
    group_recover_until: list[float] = field(default_factory=list)
    persist_ema_sec: float = 45.0
    step_cursor: int = 0
    last_eval_t: float = 0.0
    ev_idx: int = 0


def _validate_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _validate_non_negative_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_cluster_trace_cfg(sim_cfg: ClusterTraceConfig) -> None:
    if sim_cfg.active_nodes < 1:
        raise ValueError("active_nodes must be >= 1")
    if sim_cfg.base_hot_spares < 0 or sim_cfg.max_dynamic_spares < 0:
        raise ValueError("spare counts must be >= 0")
    _validate_non_negative_finite(
        "spare_lead_time_hours", sim_cfg.spare_lead_time_hours
    )
    if not math.isfinite(sim_cfg.target_exhaustion_prob) or not (
        0.0 < sim_cfg.target_exhaustion_prob <= 1.0
    ):
        raise ValueError("target_exhaustion_prob must be in (0, 1]")
    _validate_non_negative_finite("hot_recovery_min", sim_cfg.hot_recovery_min)
    _validate_non_negative_finite("cold_recovery_min", sim_cfg.cold_recovery_min)
    _validate_non_negative_finite("peer_recovery_min", sim_cfg.peer_recovery_min)
    if sim_cfg.replica_groups < 1 or not (
        1 <= sim_cfg.min_replica_groups <= sim_cfg.replica_groups
    ):
        raise ValueError("invalid replica_groups / min_replica_groups")
    if not math.isfinite(sim_cfg.base_mfu) or not (0.0 < sim_cfg.base_mfu <= 1.0):
        raise ValueError("base_mfu must be in (0, 1]")


def _update_asym_persist_ema(prev_sec: float, observed_sec: float) -> float:
    """Fast-attack, slow-decay smoother so contention spikes trigger immediate guard."""
    alpha = _PERSIST_ATTACK_ALPHA if observed_sec >= prev_sec else _PERSIST_DECAY_ALPHA
    return (1.0 - alpha) * prev_sec + alpha * observed_sec


def weibull_hazard_rate(
    elapsed_hours: float,
    scale_alpha_hours: float,
    shape_beta: float,
) -> float:
    """Compute instantaneous Weibull hazard h(t)."""
    _validate_non_negative_finite("elapsed_hours", elapsed_hours)
    _validate_positive_finite("scale_alpha_hours", scale_alpha_hours)
    _validate_positive_finite("shape_beta", shape_beta)
    if elapsed_hours == 0.0:
        if shape_beta < 1.0:
            raise ValueError("elapsed_hours must be > 0 when shape_beta < 1")
        return 1.0 / scale_alpha_hours if shape_beta == 1.0 else 0.0
    ratio = elapsed_hours / scale_alpha_hours
    return (shape_beta / scale_alpha_hours) * math.pow(ratio, shape_beta - 1.0)


def initial_hazard_state(
    cfg: HazardEstimatorConfig,
    hw_risk_score: float = 0.0,
) -> HazardPosteriorState:
    """Construct the prior HazardPosteriorState from estimator configuration."""
    _validate_positive_finite("prior_alpha", cfg.prior_alpha)
    _validate_positive_finite("prior_beta_hours", cfg.prior_beta_hours)
    _validate_non_negative_finite("telemetry_gain", cfg.telemetry_gain)
    if not math.isfinite(hw_risk_score) or not (0.0 <= hw_risk_score <= 1.0):
        raise ValueError(f"hw_risk_score must be in [0, 1], got {hw_risk_score!r}")
    base_rate = cfg.prior_alpha / cfg.prior_beta_hours
    eff_rate = base_rate * (1.0 + cfg.telemetry_gain * hw_risk_score)
    return HazardPosteriorState(
        alpha=cfg.prior_alpha,
        beta_hours=cfg.prior_beta_hours,
        lambda_hat_per_hour=eff_rate,
        mtbf_hat_hours=1.0 / eff_rate,
    )


def update_hazard_posterior(
    state: HazardPosteriorState,
    elapsed_hours: float,
    failures: int,
    hw_risk_score: float,
    cfg: HazardEstimatorConfig,
) -> HazardPosteriorState:
    """Update discounted Gamma-Poisson posterior with exposure & telemetry."""
    _validate_positive_finite("state.alpha", state.alpha)
    _validate_positive_finite("state.beta_hours", state.beta_hours)
    _validate_non_negative_finite("elapsed_hours", elapsed_hours)
    if failures < 0:
        raise ValueError(f"failures must be >= 0, got {failures!r}")
    if not math.isfinite(hw_risk_score) or not (0.0 <= hw_risk_score <= 1.0):
        raise ValueError(f"hw_risk_score must be in [0, 1], got {hw_risk_score!r}")
    gamma = cfg.discount_gamma_per_hour
    if not math.isfinite(gamma) or not (0.0 < gamma <= 1.0):
        raise ValueError(f"discount_gamma_per_hour must be in (0, 1], got {gamma!r}")
    _validate_non_negative_finite("telemetry_gain", cfg.telemetry_gain)

    decay = gamma**elapsed_hours
    new_alpha = max(_MIN_ALPHA_FLOOR, decay * state.alpha + float(failures))
    new_beta = max(_MIN_ALPHA_FLOOR, decay * state.beta_hours + elapsed_hours)
    base_rate = new_alpha / new_beta
    eff_rate = base_rate * (1.0 + cfg.telemetry_gain * hw_risk_score)
    return HazardPosteriorState(
        alpha=new_alpha,
        beta_hours=new_beta,
        lambda_hat_per_hour=eff_rate,
        mtbf_hat_hours=1.0 / eff_rate,
    )


def solve_daly_optimal_interval_hours(
    lambda_per_hour: float,
    block_hours: float,
) -> float:
    """Solve Daly's exact optimality equation (1 - lam * I) * exp(lam * (I + C)) = 1."""
    _validate_positive_finite("lambda_per_hour", lambda_per_hour)
    _validate_positive_finite("block_hours", block_hours)

    lam = lambda_per_hour
    lam_c = lam * block_hours
    lo = 0.0
    hi = 1.0
    young_guess = math.sqrt(2.0 * block_hours / lam)
    x = min(0.95, max(1e-12, lam * young_guess))

    for _ in range(_MAX_NEWTON_ITERS):
        exp_term = math.exp(min(x + lam_c, 700.0))
        f_val = (1.0 - x) * exp_term - 1.0
        if abs(f_val) <= _DALY_TOL:
            return x / lam
        if f_val > 0.0:
            lo = max(lo, x)
        else:
            hi = min(hi, x)
        deriv = -x * exp_term
        next_x = x - f_val / deriv if deriv < -_TINY_X else 0.5 * (lo + hi)
        if not (lo < next_x < hi):
            next_x = 0.5 * (lo + hi)
        if abs(next_x - x) <= _DALY_TOL * max(1.0, x):
            return next_x / lam
        x = next_x
    return x / lam


def _validate_cadence_inputs(
    state: CadenceState,
    lambda_per_hour: float,
    persist_sec: float,
    cfg: CadenceControllerConfig,
) -> None:
    if state.curr_step < 0 or state.last_ckpt_step < 0 or state.last_change_step < 0:
        raise ValueError("step indices must be >= 0")
    if (
        state.last_ckpt_step > state.curr_step
        or state.last_change_step > state.curr_step
    ):
        raise ValueError("last_ckpt_step and last_change_step must be <= curr_step")
    if state.current_steps < 1:
        raise ValueError(f"current_steps must be >= 1, got {state.current_steps!r}")
    _validate_positive_finite("lambda_per_hour", lambda_per_hour)
    _validate_non_negative_finite("persist_sec", persist_sec)
    _validate_positive_finite("step_time_sec", cfg.step_time_sec)
    _validate_positive_finite("staging_block_sec", cfg.staging_block_sec)
    if not (0.0 < cfg.max_overhead_frac < 1.0):
        raise ValueError("max_overhead_frac must be in (0, 1)")
    if not math.isfinite(cfg.persist_headroom) or cfg.persist_headroom < 1.0:
        raise ValueError("persist_headroom must be finite and >= 1.0")
    if not math.isfinite(cfg.hysteresis_rel) or not (0.0 <= cfg.hysteresis_rel < 1.0):
        raise ValueError("hysteresis_rel must be in [0, 1)")
    if cfg.min_dwell_steps < 0:
        raise ValueError("min_dwell_steps must be >= 0")
    if cfg.min_steps < 1 or cfg.max_steps < cfg.min_steps:
        raise ValueError("invalid min_steps/max_steps bounds")


def step_adaptive_cadence(
    state: CadenceState,
    lambda_per_hour: float,
    persist_sec: float,
    cfg: CadenceControllerConfig,
    *,
    enforce_bp_floor: bool = True,
) -> CadenceDecision:
    """Compute multi-constraint adaptive cadence with asymmetric safety & hysteresis."""
    _validate_cadence_inputs(state, lambda_per_hour, persist_sec, cfg)
    opt_hours = solve_daly_optimal_interval_hours(
        lambda_per_hour, cfg.staging_block_sec * _HOURS_PER_SEC
    )
    raw_daly_steps = max(1, round((opt_hours * _SECS_PER_HOUR) / cfg.step_time_sec))
    ovh_floor_steps = math.ceil(
        cfg.staging_block_sec / (cfg.max_overhead_frac * cfg.step_time_sec)
    )
    bp_floor_steps = math.ceil((cfg.persist_headroom * persist_sec) / cfg.step_time_sec)

    safety_floor = ovh_floor_steps
    if enforce_bp_floor:
        safety_floor = max(safety_floor, bp_floor_steps)
    target_steps = min(cfg.max_steps, max(cfg.min_steps, raw_daly_steps, safety_floor))

    # Asymmetric safety bypass: never let hysteresis trap cadence below safety floor.
    floor_violated = state.current_steps < min(cfg.max_steps, safety_floor)
    rel_delta = abs(target_steps - state.current_steps) / float(state.current_steps)
    dwell_elapsed = state.curr_step - state.last_change_step

    if target_steps == state.current_steps:
        applied_steps, changed, reason = state.current_steps, False, "steady"
    elif floor_violated:
        applied_steps, changed, reason = target_steps, True, "safety_floor_raise"
    elif dwell_elapsed < cfg.min_dwell_steps:
        applied_steps, changed, reason = state.current_steps, False, "held_by_dwell"
    elif rel_delta < cfg.hysteresis_rel:
        applied_steps, changed, reason = (
            state.current_steps,
            False,
            "held_by_hysteresis",
        )
    else:
        applied_steps, changed, reason = target_steps, True, "switch_accepted"

    next_ckpt_step = max(state.curr_step + 1, state.last_ckpt_step + applied_steps)
    return CadenceDecision(
        raw_daly_steps=raw_daly_steps,
        ovh_floor_steps=ovh_floor_steps,
        bp_floor_steps=bp_floor_steps,
        target_steps=target_steps,
        applied_steps=applied_steps,
        changed=changed,
        next_ckpt_step=next_ckpt_step,
        reason=reason,
    )


def erlang_b_exhaustion(spares: int, offered_load: float) -> float:
    """Compute overflow-safe Erlang-B blocking probability B(S, a).

    With zero arrival traffic (offered_load == 0.0), blocking is 0.0 for all S >= 0.
    """
    if spares < 0:
        raise ValueError(f"spares must be >= 0, got {spares!r}")
    _validate_non_negative_finite("offered_load", offered_load)
    if offered_load == 0.0:
        return 0.0
    blocking = 1.0
    for s in range(1, spares + 1):
        numerator = offered_load * blocking
        blocking = numerator / (float(s) + numerator)
    return blocking


def select_dynamic_spares(
    offered_load: float,
    max_spares: int,
    target_exhaustion_prob: float,
) -> int:
    """Select smallest spare count S in [0, max_spares] meeting B(S, a) <= target."""
    _validate_non_negative_finite("offered_load", offered_load)
    if max_spares < 0:
        raise ValueError(f"max_spares must be >= 0, got {max_spares!r}")
    if not math.isfinite(target_exhaustion_prob) or not (
        0.0 < target_exhaustion_prob <= 1.0
    ):
        raise ValueError("target_exhaustion_prob must be in (0, 1]")

    if offered_load == 0.0 or target_exhaustion_prob >= 1.0:
        return 0
    blocking = 1.0
    for s in range(1, max_spares + 1):
        numerator = offered_load * blocking
        blocking = numerator / (float(s) + numerator)
        if blocking <= target_exhaustion_prob:
            return s
    return max_spares


def _generate_failure_trace(
    regimes: tuple[RegimeSegment, ...],
    sim_cfg: ClusterTraceConfig,
) -> tuple[tuple[_FailureEvent, ...], float]:
    if not regimes:
        raise ValueError("regimes must not be empty")
    _validate_cluster_trace_cfg(sim_cfg)
    prng = _SplitMix64(sim_cfg.seed)
    events: list[_FailureEvent] = []
    cursor = 0.0
    for seg in regimes:
        _validate_positive_finite("duration_hours", seg.duration_hours)
        _validate_positive_finite("true_mtbf_hours", seg.true_mtbf_hours)
        _validate_non_negative_finite("persist_sec", seg.persist_sec)
        _validate_positive_finite("repair_hours", seg.repair_hours)
        if not math.isfinite(seg.hw_risk_score) or not (
            0.0 <= seg.hw_risk_score <= 1.0
        ):
            raise ValueError("hw_risk_score must be in [0, 1]")
        seg_end = cursor + seg.duration_hours
        t_cur = cursor
        while True:
            t_cur += prng.next_exp(seg.true_mtbf_hours)
            if t_cur >= seg_end:
                break
            events.append(
                _FailureEvent(
                    time_hours=t_cur,
                    repair_hours=prng.next_exp(seg.repair_hours),
                    persist_sec=seg.persist_sec,
                    hw_risk_score=seg.hw_risk_score,
                    group_idx=prng.next_index(sim_cfg.replica_groups),
                )
            )
        cursor = seg_end
    return tuple(events), cursor


def _regime_at(
    time_hours: float,
    regimes: tuple[RegimeSegment, ...],
) -> RegimeSegment:
    acc = 0.0
    for seg in regimes:
        acc += seg.duration_hours
        if time_hours < acc:
            return seg
    return regimes[-1]


def _ready_spares_at(state: _GlobalSimState, time_hours: float) -> int:
    while state.pending_spares and state.pending_spares[0][0] <= time_hours:
        _, target = state.pending_spares.pop(0)
        state.reserved_spares = target
    return state.reserved_spares


def _schedule_spares(
    state: _GlobalSimState,
    now_hours: float,
    target_spares: int,
    lead_time_hours: float,
) -> None:
    effective_cur = (
        state.pending_spares[-1][1] if state.pending_spares else state.reserved_spares
    )
    if target_spares == effective_cur:
        return
    if target_spares < state.reserved_spares and not state.pending_spares:
        state.reserved_spares = target_spares
    elif lead_time_hours <= 0.0:
        state.pending_spares.clear()
        state.reserved_spares = target_spares
    else:
        state.pending_spares.append((now_hours + lead_time_hours, target_spares))


def _commit_global_in_flight(state: _GlobalSimState) -> None:
    if state.in_flight_ckpt is None:
        return
    ckpt_prog, persist_done = state.in_flight_ckpt
    if persist_done <= state.wall_hours + _TIME_EPS:
        state.useful_hours += ckpt_prog
        state.checkpoints_committed += 1
        state.in_flight_ckpt = None


def _select_recovery_duration(
    repair_heap: list[float],
    spares_available: int,
    now_hours: float,
    sim_cfg: ClusterTraceConfig,
) -> tuple[float, bool]:
    while repair_heap and repair_heap[0] <= now_hours:
        heapq.heappop(repair_heap)
    if len(repair_heap) < spares_available:
        return sim_cfg.hot_recovery_min / _MINUTES_PER_HOUR, False
    return sim_cfg.cold_recovery_min / _MINUTES_PER_HOUR, True


def _handle_global_failure(
    ctx: _SimContext,
    state: _GlobalSimState,
    est: HazardPosteriorState,
    ev: _FailureEvent,
) -> HazardPosteriorState:
    state.failures_total += 1
    in_flight_prog = (
        state.in_flight_ckpt[0] if state.in_flight_ckpt is not None else 0.0
    )
    state.rollback_hours += state.uncommitted_compute + in_flight_prog
    state.uncommitted_compute = 0.0
    state.in_flight_ckpt = None
    state.step_cursor = state.last_ckpt_step

    dt_est = max(0.0, state.wall_hours - state.last_eval_t)
    est = update_hazard_posterior(est, dt_est, 1, ev.hw_risk_score, ctx.est_cfg)
    cur_spares = _ready_spares_at(state, state.wall_hours)
    rec_hours, exhausted = _select_recovery_duration(
        state.repair_heap, cur_spares, state.wall_hours, ctx.sim_cfg
    )
    if exhausted:
        state.spare_exhaustions += 1
    heapq.heappush(state.repair_heap, state.wall_hours + ev.repair_hours)

    rec_end = min(ctx.total_hours, state.wall_hours + rec_hours)
    events = ctx.events
    while state.ev_idx < len(events) and events[state.ev_idx].time_hours <= rec_end:
        nested = events[state.ev_idx]
        state.ev_idx += 1
        state.failures_total += 1
        est = update_hazard_posterior(est, 0.0, 1, nested.hw_risk_score, ctx.est_cfg)
        nested_spares = _ready_spares_at(state, nested.time_hours)
        nested_rec, nested_exh = _select_recovery_duration(
            state.repair_heap, nested_spares, nested.time_hours, ctx.sim_cfg
        )
        if nested_exh:
            state.spare_exhaustions += 1
        heapq.heappush(state.repair_heap, nested.time_hours + nested.repair_hours)
        rec_end = max(rec_end, min(ctx.total_hours, nested.time_hours + nested_rec))

    rec_dt = max(0.0, rec_end - state.wall_hours)
    state.recovery_hours += rec_dt
    state.spares_integral_hours += rec_dt * float(state.reserved_spares)
    state.wall_hours = rec_end
    state.last_eval_t = state.wall_hours
    return est


def _advance_global_blocking(
    ctx: _SimContext,
    state: _GlobalSimState,
    est: HazardPosteriorState,
    target_end: float,
    *,
    is_bp_stall: bool,
) -> tuple[bool, HazardPosteriorState]:
    events = ctx.events
    if state.ev_idx < len(events) and events[state.ev_idx].time_hours <= target_end:
        ev = events[state.ev_idx]
        state.ev_idx += 1
        dt = max(0.0, ev.time_hours - state.wall_hours)
        state.spares_integral_hours += dt * float(state.reserved_spares)
        if is_bp_stall:
            state.bp_stall_hours += dt
        else:
            state.uncommitted_compute += dt
        state.wall_hours = ev.time_hours
        est = _handle_global_failure(ctx, state, est, ev)
        return False, est

    dt = max(0.0, target_end - state.wall_hours)
    state.spares_integral_hours += dt * float(state.reserved_spares)
    if is_bp_stall:
        state.bp_stall_hours += dt
    else:
        state.ckpt_block_hours += dt
    state.wall_hours = target_end
    return True, est


def _execute_global_checkpoint(
    ctx: _SimContext,
    state: _GlobalSimState,
    est: HazardPosteriorState,
    seg: RegimeSegment,
    *,
    adaptive_cad: bool,
) -> HazardPosteriorState:
    if state.in_flight_ckpt is not None:
        ckpt_prog, persist_done = state.in_flight_ckpt
        wait_end = min(ctx.total_hours, persist_done)
        ok, est = _advance_global_blocking(ctx, state, est, wait_end, is_bp_stall=True)
        if not ok:
            return est
        if wait_end >= persist_done - _TIME_EPS:
            state.useful_hours += ckpt_prog
            state.checkpoints_committed += 1
            state.in_flight_ckpt = None

    if state.wall_hours >= ctx.total_hours - _TIME_EPS:
        return est

    stage_end = min(
        ctx.total_hours,
        state.wall_hours + ctx.cad_cfg.staging_block_sec * _HOURS_PER_SEC,
    )
    ok, est = _advance_global_blocking(ctx, state, est, stage_end, is_bp_stall=False)
    if not ok:
        return est

    state.last_ckpt_step = state.step_cursor
    state.persist_ema_sec = _update_asym_persist_ema(
        state.persist_ema_sec, seg.persist_sec
    )
    state.in_flight_ckpt = (
        state.uncommitted_compute,
        state.wall_hours + seg.persist_sec * _HOURS_PER_SEC,
    )
    state.uncommitted_compute = 0.0

    if not adaptive_cad:
        state.next_ckpt_step = state.last_ckpt_step + state.current_steps
        return est

    cad_state = CadenceState(
        curr_step=state.step_cursor,
        last_ckpt_step=state.last_ckpt_step,
        last_change_step=state.last_change_step,
        current_steps=state.current_steps,
    )
    dec = step_adaptive_cadence(
        cad_state, est.lambda_hat_per_hour, state.persist_ema_sec, ctx.cad_cfg
    )
    if dec.changed:
        state.cadence_switches += 1
        state.last_change_step = state.step_cursor
    state.current_steps = dec.applied_steps
    state.next_ckpt_step = dec.next_ckpt_step
    return est


def _init_cadence_steps(
    est: HazardPosteriorState,
    first_seg: RegimeSegment,
    cad_cfg: CadenceControllerConfig,
) -> int:
    init_state = CadenceState(0, 0, 0, max(1, cad_cfg.min_steps))
    return step_adaptive_cadence(
        init_state,
        est.lambda_hat_per_hour,
        first_seg.persist_sec,
        cad_cfg,
    ).target_steps


def _run_global_policy(
    policy: ControlPolicyName,
    ctx: _SimContext,
) -> PolicySimResult:
    adaptive_cad = policy in ("adaptive_cadence_only", "adaptive_cadence_dynamic_spare")
    dynamic_spare = policy == "adaptive_cadence_dynamic_spare"
    est = initial_hazard_state(ctx.est_cfg, ctx.regimes[0].hw_risk_score)
    init_steps = _init_cadence_steps(est, ctx.regimes[0], ctx.cad_cfg)
    state = _GlobalSimState(
        current_steps=init_steps,
        next_ckpt_step=init_steps,
        reserved_spares=ctx.sim_cfg.base_hot_spares,
        persist_ema_sec=ctx.regimes[0].persist_sec,
    )
    step_hours = ctx.cad_cfg.step_time_sec * _HOURS_PER_SEC

    while state.wall_hours < ctx.total_hours - _TIME_EPS:
        _ready_spares_at(state, state.wall_hours)
        seg = _regime_at(state.wall_hours, ctx.regimes)
        rem_ckpt = max(
            step_hours * 1e-6,
            (state.next_ckpt_step - state.last_ckpt_step) * step_hours
            - state.uncommitted_compute,
        )
        next_ckpt_t = state.wall_hours + rem_ckpt
        next_eval_t = max(
            state.wall_hours + 1e-9, state.last_eval_t + _CADENCE_EVAL_HOURS
        )
        next_fail_t = (
            ctx.events[state.ev_idx].time_hours
            if state.ev_idx < len(ctx.events)
            else ctx.total_hours
        )
        target_t = max(
            state.wall_hours,
            min(ctx.total_hours, next_ckpt_t, next_eval_t, next_fail_t),
        )

        dt = max(0.0, target_t - state.wall_hours)
        state.spares_integral_hours += dt * float(state.reserved_spares)
        state.wall_hours += dt
        state.uncommitted_compute += dt
        state.step_cursor = state.last_ckpt_step + round(
            state.uncommitted_compute / step_hours
        )
        _commit_global_in_flight(state)

        if state.ev_idx < len(ctx.events) and (
            ctx.events[state.ev_idx].time_hours <= state.wall_hours + _TIME_EPS
        ):
            ev = ctx.events[state.ev_idx]
            state.ev_idx += 1
            est = _handle_global_failure(ctx, state, est, ev)
            continue

        if state.wall_hours >= next_eval_t - _TIME_EPS:
            dt_eval = max(0.0, state.wall_hours - state.last_eval_t)
            est = update_hazard_posterior(
                est, dt_eval, 0, seg.hw_risk_score, ctx.est_cfg
            )
            state.last_eval_t = state.wall_hours
            if dynamic_spare:
                s_target = select_dynamic_spares(
                    seg.repair_hours * est.lambda_hat_per_hour,
                    ctx.sim_cfg.max_dynamic_spares,
                    ctx.sim_cfg.target_exhaustion_prob,
                )
                _schedule_spares(
                    state, state.wall_hours, s_target, ctx.sim_cfg.spare_lead_time_hours
                )

        if abs(state.wall_hours - next_ckpt_t) <= _TIME_EPS and (
            state.wall_hours < ctx.total_hours
        ):
            est = _execute_global_checkpoint(
                ctx, state, est, seg, adaptive_cad=adaptive_cad
            )

    tail_in_flight = (
        state.in_flight_ckpt[0] if state.in_flight_ckpt is not None else 0.0
    )
    state.useful_hours += state.uncommitted_compute + tail_in_flight
    avg_spares = state.spares_integral_hours / ctx.total_hours
    ettr = state.useful_hours / ctx.total_hours
    cap_ret = float(ctx.sim_cfg.active_nodes) / float(
        ctx.sim_cfg.active_nodes + avg_spares
    )
    net_eff = ettr * cap_ret
    return {
        "policy": policy,
        "total_hours": ctx.total_hours,
        "useful_hours": state.useful_hours,
        "ckpt_block_hours": state.ckpt_block_hours,
        "bp_stall_hours": state.bp_stall_hours,
        "rollback_hours": state.rollback_hours,
        "recovery_hours": state.recovery_hours,
        "ettr": ettr,
        "avg_capacity_retention": cap_ret,
        "net_cluster_efficiency": net_eff,
        "cluster_goodput": net_eff * ctx.sim_cfg.base_mfu,
        "failures_total": state.failures_total,
        "spare_exhaustions": state.spare_exhaustions,
        "checkpoints_committed": state.checkpoints_committed,
        "cadence_switches": state.cadence_switches,
        "avg_spares_reserved": avg_spares,
    }


def _handle_quorum_failure(
    ctx: _SimContext,
    state: _QuorumSimState,
    est: HazardPosteriorState,
    ev: _FailureEvent,
    dt_step: float,
) -> HazardPosteriorState:
    healthy = sum(1 for t_rec in state.group_recover_until if t_rec <= state.wall_hours)
    state.failures_total += 1
    est = update_hazard_posterior(
        est,
        max(0.0, state.wall_hours - state.last_eval_t),
        1,
        ev.hw_risk_score,
        ctx.est_cfg,
    )
    state.last_eval_t = state.wall_hours

    swap_hours, exhausted = _select_recovery_duration(
        state.repair_heap, ctx.sim_cfg.base_hot_spares, state.wall_hours, ctx.sim_cfg
    )
    if exhausted:
        state.spare_exhaustions += 1
    heapq.heappush(state.repair_heap, state.wall_hours + ev.repair_hours)

    step_hours = ctx.cad_cfg.step_time_sec * _HOURS_PER_SEC
    if healthy >= ctx.sim_cfg.min_replica_groups and state.useful_hours >= step_hours:
        vote_loss = min(step_hours, dt_step)
        state.useful_hours -= vote_loss
        state.cap_weighted_useful -= vote_loss * (
            float(healthy) / float(ctx.sim_cfg.replica_groups)
        )
        state.rollback_hours += vote_loss
        state.compute_hours_since_ckpt = max(
            0.0, state.compute_hours_since_ckpt - vote_loss
        )
        state.step_cursor = state.last_ckpt_step + round(
            state.compute_hours_since_ckpt / step_hours
        )

    peer_rec_hours = ctx.sim_cfg.peer_recovery_min / _MINUTES_PER_HOUR
    state.group_recover_until[ev.group_idx] = max(
        state.group_recover_until[ev.group_idx],
        state.wall_hours + swap_hours + peer_rec_hours,
    )
    return est


def _advance_quorum_blocking(
    ctx: _SimContext,
    state: _QuorumSimState,
    est: HazardPosteriorState,
    target_end: float,
    *,
    is_bp_stall: bool,
) -> tuple[bool, HazardPosteriorState]:
    events = ctx.events
    while state.ev_idx < len(events) and events[state.ev_idx].time_hours <= target_end:
        ev = events[state.ev_idx]
        state.ev_idx += 1
        dt = max(0.0, ev.time_hours - state.wall_hours)
        if is_bp_stall:
            state.bp_stall_hours += dt
        else:
            state.ckpt_block_hours += dt
        state.wall_hours = ev.time_hours
        est = _handle_quorum_failure(ctx, state, est, ev, 0.0)
        healthy = sum(
            1 for t_rec in state.group_recover_until if t_rec <= state.wall_hours
        )
        if healthy < ctx.sim_cfg.min_replica_groups:
            return False, est

    dt = max(0.0, target_end - state.wall_hours)
    if is_bp_stall:
        state.bp_stall_hours += dt
    else:
        state.ckpt_block_hours += dt
    state.wall_hours = target_end
    return True, est


def _execute_quorum_checkpoint(
    ctx: _SimContext,
    state: _QuorumSimState,
    est: HazardPosteriorState,
    seg: RegimeSegment,
) -> HazardPosteriorState:
    if state.in_flight_persist_end is not None:
        wait_end = min(ctx.total_hours, state.in_flight_persist_end)
        ok, est = _advance_quorum_blocking(ctx, state, est, wait_end, is_bp_stall=True)
        if not ok:
            return est
        if state.wall_hours >= state.in_flight_persist_end - _TIME_EPS:
            state.checkpoints_committed += 1
            state.in_flight_persist_end = None
    if state.wall_hours >= ctx.total_hours - _TIME_EPS:
        return est

    stage_end = min(
        ctx.total_hours,
        state.wall_hours + ctx.cad_cfg.staging_block_sec * _HOURS_PER_SEC,
    )
    ok, est = _advance_quorum_blocking(ctx, state, est, stage_end, is_bp_stall=False)
    if not ok:
        return est

    state.compute_hours_since_ckpt = 0.0
    state.last_ckpt_step = state.step_cursor
    state.persist_ema_sec = _update_asym_persist_ema(
        state.persist_ema_sec, seg.persist_sec
    )
    state.in_flight_persist_end = state.wall_hours + seg.persist_sec * _HOURS_PER_SEC

    cad_state = CadenceState(
        curr_step=state.step_cursor,
        last_ckpt_step=state.last_ckpt_step,
        last_change_step=state.last_change_step,
        current_steps=state.current_steps,
    )
    dec = step_adaptive_cadence(
        cad_state, est.lambda_hat_per_hour, state.persist_ema_sec, ctx.cad_cfg
    )
    if dec.changed:
        state.cadence_switches += 1
        state.last_change_step = state.step_cursor
    state.current_steps = dec.applied_steps
    state.next_ckpt_step = dec.next_ckpt_step
    return est


def _run_torchft_quorum_policy(ctx: _SimContext) -> PolicySimResult:
    est = initial_hazard_state(ctx.est_cfg, ctx.regimes[0].hw_risk_score)
    init_steps = _init_cadence_steps(est, ctx.regimes[0], ctx.cad_cfg)
    g_total = ctx.sim_cfg.replica_groups
    state = _QuorumSimState(
        current_steps=init_steps,
        next_ckpt_step=init_steps,
        group_recover_until=[0.0] * g_total,
        persist_ema_sec=ctx.regimes[0].persist_sec,
    )
    step_hours = ctx.cad_cfg.step_time_sec * _HOURS_PER_SEC

    while state.wall_hours < ctx.total_hours - _TIME_EPS:
        seg = _regime_at(state.wall_hours, ctx.regimes)
        healthy = sum(
            1 for t_rec in state.group_recover_until if t_rec <= state.wall_hours
        )
        rem_ckpt = max(
            step_hours * 1e-6,
            (state.next_ckpt_step - state.last_ckpt_step) * step_hours
            - state.compute_hours_since_ckpt,
        )
        next_ckpt_t = state.wall_hours + rem_ckpt
        next_eval_t = max(
            state.wall_hours + 1e-9, state.last_eval_t + _CADENCE_EVAL_HOURS
        )
        next_fail_t = (
            ctx.events[state.ev_idx].time_hours
            if state.ev_idx < len(ctx.events)
            else ctx.total_hours
        )
        target_t = max(
            state.wall_hours,
            min(ctx.total_hours, next_ckpt_t, next_eval_t, next_fail_t),
        )

        dt = max(0.0, target_t - state.wall_hours)
        if healthy >= ctx.sim_cfg.min_replica_groups:
            state.useful_hours += dt
            state.cap_weighted_useful += dt * (float(healthy) / float(g_total))
            state.compute_hours_since_ckpt += dt
            state.step_cursor = state.last_ckpt_step + round(
                state.compute_hours_since_ckpt / step_hours
            )
        else:
            state.recovery_hours += dt
        state.wall_hours += dt

        if (
            state.in_flight_persist_end is not None
            and state.wall_hours >= state.in_flight_persist_end - _TIME_EPS
        ):
            state.checkpoints_committed += 1
            state.in_flight_persist_end = None

        if state.ev_idx < len(ctx.events) and (
            ctx.events[state.ev_idx].time_hours <= state.wall_hours + _TIME_EPS
        ):
            ev = ctx.events[state.ev_idx]
            state.ev_idx += 1
            est = _handle_quorum_failure(ctx, state, est, ev, dt)
            continue

        if state.wall_hours >= next_eval_t - _TIME_EPS:
            dt_eval = max(0.0, state.wall_hours - state.last_eval_t)
            est = update_hazard_posterior(
                est, dt_eval, 0, seg.hw_risk_score, ctx.est_cfg
            )
            state.last_eval_t = state.wall_hours

        if (
            abs(state.wall_hours - next_ckpt_t) <= _TIME_EPS
            and state.wall_hours < ctx.total_hours
            and healthy >= ctx.sim_cfg.min_replica_groups
        ):
            est = _execute_quorum_checkpoint(ctx, state, est, seg)

    ettr = state.useful_hours / ctx.total_hours
    avg_cap = (
        state.cap_weighted_useful / state.useful_hours
        if state.useful_hours > 0.0
        else 0.0
    )
    total_node_cap = float(ctx.sim_cfg.active_nodes) / float(
        ctx.sim_cfg.active_nodes + ctx.sim_cfg.base_hot_spares
    )
    eff_cap_ret = avg_cap * total_node_cap
    net_eff = ettr * eff_cap_ret
    return {
        "policy": "torchft_quorum_adaptive",
        "total_hours": ctx.total_hours,
        "useful_hours": state.useful_hours,
        "ckpt_block_hours": state.ckpt_block_hours,
        "bp_stall_hours": state.bp_stall_hours,
        "rollback_hours": state.rollback_hours,
        "recovery_hours": state.recovery_hours,
        "ettr": ettr,
        "avg_capacity_retention": eff_cap_ret,
        "net_cluster_efficiency": net_eff,
        "cluster_goodput": net_eff * ctx.sim_cfg.base_mfu,
        "failures_total": state.failures_total,
        "spare_exhaustions": state.spare_exhaustions,
        "checkpoints_committed": state.checkpoints_committed,
        "cadence_switches": state.cadence_switches,
        "avg_spares_reserved": float(ctx.sim_cfg.base_hot_spares),
    }


def simulate_nonstationary_policies(
    regimes: tuple[RegimeSegment, ...],
    sim_cfg: ClusterTraceConfig,
    est_cfg: HazardEstimatorConfig,
    cad_cfg: CadenceControllerConfig,
) -> dict[ControlPolicyName, PolicySimResult]:
    """Simulate all four control policies over a shared non-stationary cluster trace."""
    events, total_hours = _generate_failure_trace(regimes, sim_cfg)
    ctx = _SimContext(
        events=events,
        regimes=regimes,
        total_hours=total_hours,
        sim_cfg=sim_cfg,
        est_cfg=est_cfg,
        cad_cfg=cad_cfg,
    )
    global_policies: tuple[ControlPolicyName, ...] = (
        "static_baseline",
        "adaptive_cadence_only",
        "adaptive_cadence_dynamic_spare",
    )
    results: dict[ControlPolicyName, PolicySimResult] = {
        pol: _run_global_policy(pol, ctx) for pol in global_policies
    }
    results["torchft_quorum_adaptive"] = _run_torchft_quorum_policy(ctx)
    return results


def detect_modulo_phase_jump(
    steps: tuple[int, ...],
    interval_by_step: dict[int, int],
) -> dict[str, int]:
    """Contrast modulo (`step % k == 0`) vs monotonic (`step >= next_ckpt_step`)."""
    if not steps:
        raise ValueError("steps must not be empty")
    mod_saves: list[int] = []
    mono_saves: list[int] = []
    next_mono = interval_by_step[steps[0]]
    prev_step = 0
    for step in steps:
        if step <= prev_step:
            raise ValueError("steps must be strictly increasing positive integers")
        prev_step = step
        k = interval_by_step[step]
        if k < 1:
            raise ValueError(f"interval must be >= 1, got {k!r}")
        if step % k == 0:
            mod_saves.append(step)
        if step >= next_mono:
            mono_saves.append(step)
            next_mono = step + k

    mod_gaps = [b - a for a, b in zip(mod_saves, mod_saves[1:])]
    mono_gaps = [b - a for a, b in zip(mono_saves, mono_saves[1:])]
    return {
        "modulo_count": len(mod_saves),
        "modulo_min_gap": min(mod_gaps) if mod_gaps else 0,
        "modulo_max_gap": max(mod_gaps) if mod_gaps else 0,
        "monotonic_count": len(mono_saves),
        "monotonic_min_gap": min(mono_gaps) if mono_gaps else 0,
        "monotonic_max_gap": max(mono_gaps) if mono_gaps else 0,
    }
