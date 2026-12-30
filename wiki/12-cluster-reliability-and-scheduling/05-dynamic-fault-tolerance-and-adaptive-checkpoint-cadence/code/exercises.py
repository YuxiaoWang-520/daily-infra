"""Starter templates and public contracts for Section 12.05 exercises.

All implementations use only the Python standard library (Python 3.9+) and run on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

ControlPolicyName = Literal[
    "static_baseline",
    "adaptive_cadence_only",
    "adaptive_cadence_dynamic_spare",
    "torchft_quorum_adaptive",
]

__all__ = [
    "CadenceControllerConfig",
    "CadenceDecision",
    "CadenceState",
    "ClusterTraceConfig",
    "ControlPolicyName",
    "HazardEstimatorConfig",
    "HazardPosteriorState",
    "PolicySimResult",
    "RegimeSegment",
    "detect_modulo_phase_jump",
    "erlang_b_exhaustion",
    "select_dynamic_spares",
    "simulate_nonstationary_policies",
    "solve_daly_optimal_interval_hours",
    "step_adaptive_cadence",
    "update_hazard_posterior",
    "weibull_hazard_rate",
]


@dataclass(frozen=True)
class HazardEstimatorConfig:
    """Configuration for discounted Gamma-Poisson online hazard estimation."""

    prior_alpha: float = 2.0
    prior_beta_hours: float = 6.0
    discount_gamma_per_hour: float = 0.85
    telemetry_gain: float = 1.0


@dataclass(frozen=True)
class HazardPosteriorState:
    """Conjugate posterior state for non-stationary failure intensity."""

    alpha: float
    beta_hours: float
    lambda_hat_per_hour: float
    mtbf_hat_hours: float


@dataclass(frozen=True)
class CadenceControllerConfig:
    """Multi-constraint adaptive checkpoint cadence controller configuration."""

    step_time_sec: float = 3.0
    staging_block_sec: float = 30.0
    max_overhead_frac: float = 0.05
    persist_headroom: float = 1.05
    min_steps: int = 20
    max_steps: int = 2400
    hysteresis_rel: float = 0.15
    min_dwell_steps: int = 120


@dataclass(frozen=True)
class CadenceState:
    """Mutable progress snapshot passed into the adaptive cadence controller."""

    curr_step: int
    last_ckpt_step: int
    last_change_step: int
    current_steps: int


@dataclass(frozen=True)
class CadenceDecision:
    """Output decision of one adaptive cadence controller step."""

    raw_daly_steps: int
    ovh_floor_steps: int
    bp_floor_steps: int
    target_steps: int
    applied_steps: int
    changed: bool
    next_ckpt_step: int
    reason: str


@dataclass(frozen=True)
class RegimeSegment:
    """One piecewise-stationary regime in a multi-week cluster trace."""

    name: str
    duration_hours: float
    true_mtbf_hours: float
    persist_sec: float
    repair_hours: float = 24.0
    hw_risk_score: float = 0.0


@dataclass(frozen=True)
class ClusterTraceConfig:
    """Configuration for simulating non-stationary multi-week cluster runs."""

    active_nodes: int = 2048
    base_hot_spares: int = 17
    max_dynamic_spares: int = 64
    spare_lead_time_hours: float = 0.5
    target_exhaustion_prob: float = 0.01
    hot_recovery_min: float = 5.0
    cold_recovery_min: float = 45.0
    replica_groups: int = 32
    min_replica_groups: int = 24
    peer_recovery_min: float = 1.5
    base_mfu: float = 0.45
    seed: int = 20261230


class PolicySimResult(TypedDict):
    """Summary metrics for one control policy over a simulated multi-week trace."""

    policy: ControlPolicyName
    total_hours: float
    useful_hours: float
    ckpt_block_hours: float
    bp_stall_hours: float
    rollback_hours: float
    recovery_hours: float
    ettr: float
    avg_capacity_retention: float
    net_cluster_efficiency: float
    cluster_goodput: float
    failures_total: int
    spare_exhaustions: int
    checkpoints_committed: int
    cadence_switches: int
    avg_spares_reserved: float


def weibull_hazard_rate(
    elapsed_hours: float,
    scale_alpha_hours: float,
    shape_beta: float,
) -> float:
    """Compute instantaneous Weibull hazard h(t).

    Formula: h(t) = (beta / alpha) * (t / alpha)^(beta - 1).

    Args:
        elapsed_hours: Time since last reset/burn-in in hours (>= 0; > 0 if beta < 1).
        scale_alpha_hours: Positive Weibull scale parameter alpha in hours.
        shape_beta: Positive Weibull shape parameter beta.

    Returns:
        Instantaneous hazard rate in failures per hour.
    """
    raise NotImplementedError


def update_hazard_posterior(
    state: HazardPosteriorState,
    elapsed_hours: float,
    failures: int,
    hw_risk_score: float,
    cfg: HazardEstimatorConfig,
) -> HazardPosteriorState:
    """Update discounted Gamma-Poisson posterior with exposure & telemetry.

    Args:
        state: Previous posterior state.
        elapsed_hours: Non-negative observation window duration in hours.
        failures: Non-negative observed failure count in the window.
        hw_risk_score: Normalized hardware telemetry risk score in [0, 1].
        cfg: Estimator hyperparameters.

    Returns:
        Updated HazardPosteriorState with effective failure intensity and MTBF.
    """
    raise NotImplementedError


def solve_daly_optimal_interval_hours(
    lambda_per_hour: float,
    block_hours: float,
) -> float:
    """Solve Daly's exact optimality equation (1 - lam * I) * exp(lam * (I + C)) = 1.

    Args:
        lambda_per_hour: Positive hazard rate in failures per hour.
        block_hours: Positive checkpoint blocking cost per save in hours.

    Returns:
        Optimal checkpoint compute interval I* in hours.
    """
    raise NotImplementedError


def step_adaptive_cadence(
    state: CadenceState,
    lambda_per_hour: float,
    persist_sec: float,
    cfg: CadenceControllerConfig,
    *,
    enforce_bp_floor: bool = True,
) -> CadenceDecision:
    """Compute multi-constraint adaptive cadence with asymmetric safety & hysteresis.

    Args:
        state: Current step, last checkpoint step, last change step, and interval.
        lambda_per_hour: Current effective cluster hazard estimate (failures/hour).
        persist_sec: Current smoothed async background persist latency in seconds.
        cfg: Controller constraints and hysteresis parameters.
        enforce_bp_floor: Whether to clamp target_steps above async backpressure floor.

    Returns:
        CadenceDecision including raw bounds, hysteresis decision, and next_ckpt_step.
    """
    raise NotImplementedError


def erlang_b_exhaustion(spares: int, offered_load: float) -> float:
    """Compute overflow-safe Erlang-B blocking probability B(S, a).

    Args:
        spares: Non-negative hot spare node count S.
        offered_load: Non-negative offered repair load a = T_repair * lambda.

    Returns:
        Steady-state probability B(S, a) in [0, 1] that all S spares are busy.
    """
    raise NotImplementedError


def select_dynamic_spares(
    offered_load: float,
    max_spares: int,
    target_exhaustion_prob: float,
) -> int:
    """Select the smallest spare count S in [0, max_spares] meeting B(S, a) <= target.

    Args:
        offered_load: Non-negative expected simultaneous nodes in repair.
        max_spares: Upper cap on reservable spare nodes.
        target_exhaustion_prob: Target Erlang-B blocking probability in (0, 1].

    Returns:
        Recommended spare node count S* (clamped to max_spares if unattainable).
    """
    raise NotImplementedError


def simulate_nonstationary_policies(
    regimes: tuple[RegimeSegment, ...],
    sim_cfg: ClusterTraceConfig,
    est_cfg: HazardEstimatorConfig,
    cad_cfg: CadenceControllerConfig,
) -> dict[ControlPolicyName, PolicySimResult]:
    """Simulate all four control policies over a shared non-stationary cluster trace.

    Args:
        regimes: Ordered tuple of piecewise-stationary workload/fault regimes.
        sim_cfg: Cluster hardware, recovery, and PRNG parameters.
        est_cfg: Online hazard estimator parameters.
        cad_cfg: Adaptive cadence controller parameters.

    Returns:
        Mapping from ControlPolicyName to PolicySimResult with wall-clock accounting.
    """
    raise NotImplementedError


def detect_modulo_phase_jump(
    steps: tuple[int, ...],
    interval_by_step: dict[int, int],
) -> dict[str, int]:
    """Contrast modulo (`step % k == 0`) vs monotonic (`step >= next_ckpt_step`).

    Args:
        steps: Monotonically increasing sequence of positive step indices.
        interval_by_step: Mapping from step index to active interval k at that step.

    Returns:
        Counts of saves and max/min step gaps under modulo vs monotonic scheduling.
    """
    raise NotImplementedError
