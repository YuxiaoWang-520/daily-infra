"""Reference implementations for Section 12.03: Elastic Training, Fault Recovery & ETTR.

All mathematical models and engineering regimes are grounded in:
- Young (1974), CACM 17(9):530-531 (first-order optimal checkpoint interval)
- Daly (2006), FGCS 22(3):303-312 (higher-order checkpoint interval & renewal model)
- Dubey et al. (2024), The Llama 3 Herd of Models (arXiv:2407.21783, Sec. 3.3.4)
- Jiang et al. (2024), MegaScale (NSDI '24, arXiv:2402.15627)
- Wang et al. (2023), Gemini (SOSP '23); Jang et al. (2023), Oobleck (SOSP '23)
- PyTorch TorchElastic (commit 66485cb7817fe710036e9d4be40ec567e62c3acb)

Pure Python standard library; zero third-party dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from exercises import (
    DEFAULT_HORIZON_DAYS,
    HOURS_PER_DAY,
    MINUTES_PER_HOUR,
    AnalyticalEttrResult,
    ArchitectureCompareSpec,
    ArchitectureComparisonResult,
    ArchitectureComparisonRow,
    ArchitectureName,
    ArchitectureRowDict,
    CheckpointIntervalRecommendation,
    EttrSpec,
    Exercise1ScenarioDict,
    Exercise1SuiteDict,
    Exercise2SuiteDict,
    HotSpareOptimizationResult,
    HotSparePoint,
    HotSparePointDict,
    HotSparePoolSpec,
    LifecycleSimSpec,
    LifecycleSimulationResult,
    RecoveryBreakdown,
    RecoverySensitivityDict,
)

__all__ = [
    "DEFAULT_HORIZON_DAYS",
    "HOURS_PER_DAY",
    "MINUTES_PER_HOUR",
    "AnalyticalEttrResult",
    "ArchitectureCompareSpec",
    "ArchitectureComparisonResult",
    "ArchitectureComparisonRow",
    "ArchitectureName",
    "ArchitectureRowDict",
    "CheckpointIntervalRecommendation",
    "EttrSpec",
    "Exercise1ScenarioDict",
    "Exercise1SuiteDict",
    "Exercise2SuiteDict",
    "HotSpareOptimizationResult",
    "HotSparePoint",
    "HotSparePointDict",
    "HotSparePoolSpec",
    "LifecycleSimSpec",
    "LifecycleSimulationResult",
    "RecoveryBreakdown",
    "RecoverySensitivityDict",
    "compare_recovery_architectures",
    "compute_analytical_ettr",
    "compute_young_daly_interval",
    "optimize_hot_spare_pool",
    "run_exercise1_suite",
    "run_exercise2_suite",
    "simulate_cluster_training_lifecycle",
]

# PRNG and numerical solver constants.
_MASK64 = (1 << 64) - 1
_INV_2_52 = 1.0 / float(1 << 52)
_EXP_OVERFLOW_THRESHOLD = 700.0
_SMALL_X_TAYLOR_THRESHOLD = 1e-5
_SMALL_EPS_TAYLOR_THRESHOLD = 1e-12
_LARGE_EPS_THRESHOLD = 50.0
_BISECT_ITERS = 80
_FIXED_POINT_ITERS = 4
_DALY_SMALL_CKPT_RATIO_LIMIT = 2.0

# Engineering benchmark regime constants (minutes / hours / counts).
_ZERO_CKPT_FALLBACK_INTERVAL_MIN = 1.0
_MIN_DEFAULT_SWEEP_SPARES = 32
_SWEEP_LOAD_MULTIPLIER = 4.0
_SWEEP_LOAD_MARGIN = 20
_COLD_SYNC_CKPT_MIN = 8.0
_COLD_RESTART_MIN = 30.0
_ASYNC_CKPT_MIN = 0.5
_HOT_SWAP_MIN = 5.0
_PEER_CKPT_MIN = 0.1
_PEER_LOAD_MIN = 1.5
_SCALE_UP_RESTART_FACTOR = 2.0
_BASE_CLUSTER_GPUS = 16384
_BASE_ACTIVE_NODES = 2048
_BASE_MTBF_MIN = 180.0
_BASE_MTBF_NODE_HOURS = 6144.0
_BASE_REPAIR_HOURS = 24.0
_BASE_COLD_WAIT_MIN = 45.0
_BASE_MFU = 0.45
_DEFAULT_TRIALS = 64
_DEFAULT_SEED = 20261202
_DEFAULT_SWEEP_MAX = 64

_ARCH_COLD: ArchitectureName = "Cold Restart (Sync 8m)"
_ARCH_HOT: ArchitectureName = "Hot Spare Swap (Async 0.5m)"
_ARCH_PEER: ArchitectureName = "In-Memory Peer Recovery"
_ARCH_ELASTIC: ArchitectureName = "Elastic DP-Shrink"


@dataclass(frozen=True)
class _TrialSpec:
    """Validated parameters for a single discrete-event Monte Carlo trajectory."""

    mtbf_minutes: float
    interval_minutes: float
    c_block_minutes: float
    recovery_minutes: float
    horizon_minutes: float
    allow_recovery_failure: bool


@dataclass(frozen=True)
class _HotSpareEvalContext:
    """Precomputed invariants shared across all spare counts in a sweep."""

    active_nodes: int
    offered_load: float
    cluster_mtbf_min: float
    interval_minutes: float
    c_block_minutes: float
    hot_recovery_minutes: float
    cold_recovery_minutes: float
    base_mfu: float


@dataclass(frozen=True)
class _ScaleEvalContext:
    """Validated cluster-wide invariants for comparing recovery architectures."""

    gpus_per_node: int
    mtbf_node_hours: float
    repair_hours: float
    base_mfu: float
    nodes_per_dp_replica: int
    min_dp_replica_fraction: float
    elastic_rec_minutes: float
    include_scale_up_restart: bool


@dataclass(frozen=True)
class _RegimeSpec:
    """One Exercise 1 benchmark regime definition."""

    name: str
    c_block_minutes: float
    recovery: RecoveryBreakdown
    seed: int


@dataclass(frozen=True)
class _SpareArchProfile:
    """Timing profile for one hot-spare-backed recovery architecture."""

    name: ArchitectureName
    c_block_minutes: float
    hot_recovery_minutes: float


def _require_int(
    value: int,
    name: str,
    *,
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter, strictly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_float(
    value: float,
    name: str,
    *,
    strict_positive: bool = False,
    min_value: float = 0.0,
    max_value: float | None = None,
) -> float:
    """Validate a finite floating-point parameter, strictly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    if not strict_positive and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val!r}")
    return val


def _resolve_recovery_minutes(recovery: RecoveryBreakdown | float) -> float:
    """Extract and validate total recovery duration in minutes."""
    if isinstance(recovery, RecoveryBreakdown):
        return _require_float(recovery.total_minutes, "recovery.total_minutes")
    return _require_float(recovery, "recovery")


class _SplitMix64Rng:
    """Deterministic 64-bit SplitMix64 PRNG for reproducible Monte Carlo simulation."""

    def __init__(self, seed: int) -> None:
        self._state = _require_int(seed, "seed", min_value=0) & _MASK64

    def next_u64(self) -> int:
        """Advance state and return an unsigned 64-bit integer."""
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def uniform_open(self) -> float:
        """Return a 52-bit float strictly inside (0, 1) without rounding to 1.0."""
        return ((self.next_u64() >> 12) + 0.5) * _INV_2_52

    def expovariate_mean(self, mean_duration: float) -> float:
        """Draw an exponential inter-arrival time with positive mean duration."""
        return -math.log(self.uniform_open()) * mean_duration


def _solve_exact_optimal_interval(mtbf_min: float, c_block: float) -> float:
    """Solve (1 - u) * exp(u + eps) = 1 for u = I / M in (0, 1) stably."""
    eps = c_block / mtbf_min
    if eps < _SMALL_EPS_TAYLOR_THRESHOLD:
        z = math.sqrt(2.0 * eps)
        return mtbf_min * (z * (1.0 - z / 3.0 + (z * z) / 36.0))
    if eps >= _LARGE_EPS_THRESHOLD:
        v = math.exp(-(1.0 + eps))
        for _ in range(_FIXED_POINT_ITERS):
            v = math.exp(-(1.0 + eps - v))
        return mtbf_min * (1.0 - v)

    lo, hi = 0.0, 1.0 - 1e-15
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if math.log1p(-mid) + mid + eps > 0.0:
            lo = mid
        else:
            hi = mid
    return mtbf_min * (0.5 * (lo + hi))


def compute_young_daly_interval(
    mtbf_minutes: float,
    checkpoint_block_minutes: float,
) -> CheckpointIntervalRecommendation:
    """Compute Young (1974), Daly (2006), and exact optimal checkpoint intervals."""
    m = _require_float(mtbf_minutes, "mtbf_minutes", strict_positive=True)
    c = _require_float(
        checkpoint_block_minutes, "checkpoint_block_minutes", strict_positive=True
    )
    # Factor sqrt(2) * sqrt(c) * sqrt(m) to avoid overflow/underflow on c * m.
    young = math.sqrt(2.0) * math.sqrt(c) * math.sqrt(m)
    if (c / m) < _DALY_SMALL_CKPT_RATIO_LIMIT:
        ratio = 0.5 * (c / m)
        daly_first = young - c
        daly_higher = young * (1.0 + math.sqrt(ratio) / 3.0 + ratio / 9.0) - c
    else:
        daly_first, daly_higher = m, m

    return CheckpointIntervalRecommendation(
        mtbf_minutes=m,
        checkpoint_block_minutes=c,
        young_first_order_minutes=young,
        daly_first_order_minutes=daly_first,
        daly_higher_order_minutes=daly_higher,
        exact_optimal_minutes=_solve_exact_optimal_interval(m, c),
    )


def _expected_rollback_ratio(x: float) -> float:
    """Compute dimensionless E[X/M | X/M < x] = 1 - x / expm1(x) stably."""
    if x < _SMALL_X_TAYLOR_THRESHOLD:
        return x * (0.5 - x / 12.0 + (x * x * x) / 720.0)
    if x > _EXP_OVERFLOW_THRESHOLD:
        return 1.0
    return 1.0 - (x / math.expm1(x))


def _effective_recovery_ratio(
    recovery_ratio: float,
    *,
    allow_recovery_failure: bool,
) -> float:
    """Compute dimensionless E[R_eff] / M, optionally allowing nested failures."""
    if not allow_recovery_failure or recovery_ratio == 0.0:
        return recovery_ratio
    if recovery_ratio > _EXP_OVERFLOW_THRESHOLD:
        return math.inf
    return math.expm1(recovery_ratio)


def _renewal_wall_fractions(
    interval_ratio: float,
    block_ratio: float,
    eff_recovery_ratio: float,
    *,
    fallback_useful_share: float,
) -> tuple[float, float, float, float, float]:
    """Return (p_succ, useful_f, ckpt_f, rollback_f, recovery_f) in M-units."""
    x = interval_ratio + block_ratio
    if x > _EXP_OVERFLOW_THRESHOLD or not math.isfinite(eff_recovery_ratio):
        if math.isfinite(eff_recovery_ratio):
            rb_frac = 1.0 / (1.0 + eff_recovery_ratio)
            return (0.0, 0.0, 0.0, rb_frac, 1.0 - rb_frac)
        return (0.0, 0.0, 0.0, 0.0, 1.0)
    if x == 0.0:
        return (1.0, fallback_useful_share, 1.0 - fallback_useful_share, 0.0, 0.0)

    p_succ = math.exp(-x)
    p_fail = -math.expm1(-x)
    e_useful = interval_ratio * p_succ
    e_ckpt = block_ratio * p_succ
    e_rollback = p_fail * _expected_rollback_ratio(x)
    e_recovery = p_fail * eff_recovery_ratio
    e_wall = e_useful + e_ckpt + e_rollback + e_recovery
    return (
        p_succ,
        e_useful / e_wall,
        e_ckpt / e_wall,
        e_rollback / e_wall,
        e_recovery / e_wall,
    )


def compute_analytical_ettr(spec: EttrSpec) -> AnalyticalEttrResult:
    """Compute exact Poisson renewal ETTR, wall-time fractions, and Goodput."""
    m = _require_float(spec.mtbf_minutes, "mtbf_minutes", strict_positive=True)
    interval = _require_float(
        spec.checkpoint_interval_minutes,
        "checkpoint_interval_minutes",
        strict_positive=True,
    )
    c_block = _require_float(spec.checkpoint_block_minutes, "checkpoint_block_minutes")
    rec_min = _resolve_recovery_minutes(spec.recovery)
    n_active = _require_int(spec.active_nodes, "active_nodes", min_value=1)
    n_spare = _require_int(spec.spare_nodes, "spare_nodes", min_value=0)
    mfu = _require_float(spec.base_mfu, "base_mfu", strict_positive=True, max_value=1.0)

    u, v, r_raw = interval / m, c_block / m, rec_min / m
    useful_share = interval / (interval + c_block)
    r_eff = _effective_recovery_ratio(r_raw, allow_recovery_failure=True)
    p_succ, u_f, c_f, rb_f, rec_f = _renewal_wall_fractions(
        u, v, r_eff, fallback_useful_share=useful_share
    )
    _, ettr_no_rec, _, _, _ = _renewal_wall_fractions(
        u, v, r_raw, fallback_useful_share=useful_share
    )
    # First-order cycle: (M * (I / (I + C)) - I / 2) / (M + R) in dimensionless form.
    ettr_1st = max(0.0, ((1.0 - 0.5 * (u + v)) * useful_share) / (1.0 + r_raw))
    goodput = u_f * (n_active / (n_active + n_spare)) * mfu
    return AnalyticalEttrResult(
        mtbf_minutes=m,
        checkpoint_interval_minutes=interval,
        checkpoint_block_minutes=c_block,
        recovery_minutes=rec_min,
        ettr_exact=u_f,
        ettr_no_recovery_failure=ettr_no_rec,
        ettr_first_order_cycle=ettr_1st,
        useful_fraction=u_f,
        checkpoint_fraction=c_f,
        rollback_fraction=rb_f,
        recovery_fraction=rec_f,
        expected_rollback_on_failure_minutes=m * _expected_rollback_ratio(u + v),
        first_order_rollback_minutes=0.5 * interval,
        effective_recovery_minutes=m * r_eff if math.isfinite(r_eff) else math.inf,
        segment_success_probability=p_succ,
        cluster_goodput=goodput,
    )


def _run_recovery_phase(
    rng: _SplitMix64Rng,
    trial: _TrialSpec,
    elapsed: float,
) -> tuple[float, float, int]:
    """Advance wall time across one recovery phase; return (t, rec_time, rec_fails)."""
    r_min, horizon = trial.recovery_minutes, trial.horizon_minutes
    if not trial.allow_recovery_failure or r_min == 0.0:
        dt = min(r_min, horizon - elapsed)
        return elapsed + dt, dt, 0

    t, rec_total, rec_fails = elapsed, 0.0, 0
    while t < horizon:
        ttf = rng.expovariate_mean(trial.mtbf_minutes)
        if ttf >= r_min:
            dt = min(r_min, horizon - t)
            return t + dt, rec_total + dt, rec_fails
        dt = min(ttf, horizon - t)
        t += dt
        rec_total += dt
        if t < horizon:
            rec_fails += 1
    return t, rec_total, rec_fails


def _simulate_single_trial(
    rng: _SplitMix64Rng,
    trial: _TrialSpec,
) -> tuple[float, float, float, float, int, int]:
    """Run one discrete-event trajectory over trial.horizon_minutes."""
    t = useful = ckpt = rollback = recovery = 0.0
    failures = rec_failures = 0
    seg = trial.interval_minutes + trial.c_block_minutes
    horizon = trial.horizon_minutes

    while t < horizon:
        ttf = rng.expovariate_mean(trial.mtbf_minutes)
        rem = horizon - t
        if ttf >= seg or ttf >= rem:
            step = min(seg, rem)
            useful += min(step, trial.interval_minutes)
            ckpt += max(0.0, step - trial.interval_minutes)
            t += step
            continue

        rollback += ttf
        t += ttf
        failures += 1
        t, rec_dt, r_fails = _run_recovery_phase(rng, trial, t)
        recovery += rec_dt
        rec_failures += r_fails

    return (
        useful / horizon,
        ckpt / horizon,
        rollback / horizon,
        recovery / horizon,
        failures,
        rec_failures,
    )


def _validate_sim_spec(spec: LifecycleSimSpec) -> tuple[_TrialSpec, int, int]:
    """Validate LifecycleSimSpec and return (_TrialSpec, num_trials, seed)."""
    if not isinstance(spec.allow_recovery_failure, bool):
        raise TypeError(
            "allow_recovery_failure must be a bool, "
            f"got {type(spec.allow_recovery_failure).__name__}"
        )
    trial = _TrialSpec(
        mtbf_minutes=_require_float(
            spec.mtbf_minutes, "mtbf_minutes", strict_positive=True
        ),
        interval_minutes=_require_float(
            spec.checkpoint_interval_minutes,
            "checkpoint_interval_minutes",
            strict_positive=True,
        ),
        c_block_minutes=_require_float(
            spec.checkpoint_block_minutes, "checkpoint_block_minutes"
        ),
        recovery_minutes=_resolve_recovery_minutes(spec.recovery),
        horizon_minutes=_require_float(
            spec.horizon_minutes, "horizon_minutes", strict_positive=True
        ),
        allow_recovery_failure=spec.allow_recovery_failure,
    )
    trials = _require_int(spec.num_trials, "num_trials", min_value=1)
    seed = _require_int(spec.seed, "seed", min_value=0)
    return trial, trials, seed


def simulate_cluster_training_lifecycle(
    spec: LifecycleSimSpec,
) -> LifecycleSimulationResult:
    """Simulate a cluster training run via discrete-event Monte Carlo."""
    trial, trials, seed = _validate_sim_spec(spec)
    rng = _SplitMix64Rng(seed)
    samples = [_simulate_single_trial(rng, trial) for _ in range(trials)]
    mean_u = sum(s[0] for s in samples) / trials
    var_u = (
        sum((s[0] - mean_u) ** 2 for s in samples) / (trials - 1) if trials > 1 else 0.0
    )
    analytical = compute_analytical_ettr(
        EttrSpec(
            mtbf_minutes=trial.mtbf_minutes,
            checkpoint_interval_minutes=trial.interval_minutes,
            checkpoint_block_minutes=trial.c_block_minutes,
            recovery=trial.recovery_minutes,
        )
    )
    ref = (
        analytical.ettr_exact
        if trial.allow_recovery_failure
        else analytical.ettr_no_recovery_failure
    )
    return LifecycleSimulationResult(
        horizon_minutes=trial.horizon_minutes,
        num_trials=trials,
        allow_recovery_failure=trial.allow_recovery_failure,
        mean_ettr=mean_u,
        std_ettr=math.sqrt(var_u),
        mean_useful_fraction=mean_u,
        mean_checkpoint_fraction=sum(s[1] for s in samples) / trials,
        mean_rollback_fraction=sum(s[2] for s in samples) / trials,
        mean_recovery_fraction=sum(s[3] for s in samples) / trials,
        mean_failures_per_trial=sum(s[4] for s in samples) / trials,
        mean_recovery_failures_per_trial=sum(s[5] for s in samples) / trials,
        analytical_ettr=ref,
        abs_error_vs_analytical=abs(mean_u - ref),
    )


def _erlang_b(servers: int, offered_load: float) -> float:
    """Compute exact Erlang-B blocking probability B(servers, offered_load)."""
    b = 1.0
    for k in range(1, servers + 1):
        b = (offered_load * b) / (k + offered_load * b)
    return b


def _mixture_ettr(
    ctx: _HotSpareEvalContext,
    cold_probability: float,
) -> float:
    """Compute exact renewal ETTR for a two-mode (hot vs cold) recovery mixture."""
    m = ctx.cluster_mtbf_min
    eff_hot = _effective_recovery_ratio(
        ctx.hot_recovery_minutes / m, allow_recovery_failure=True
    )
    eff_cold = _effective_recovery_ratio(
        ctx.cold_recovery_minutes / m, allow_recovery_failure=True
    )
    eff_mix = (1.0 - cold_probability) * eff_hot + cold_probability * eff_cold
    share = ctx.interval_minutes / (ctx.interval_minutes + ctx.c_block_minutes)
    _, ettr, _, _, _ = _renewal_wall_fractions(
        ctx.interval_minutes / m,
        ctx.c_block_minutes / m,
        eff_mix,
        fallback_useful_share=share,
    )
    return ettr


def _evaluate_hot_spare_point(
    spare_nodes: int,
    ctx: _HotSpareEvalContext,
) -> HotSparePoint:
    """Evaluate steady-state ETTR and Goodput for a single hot-spare count."""
    p_exhaust = _erlang_b(spare_nodes, ctx.offered_load)
    exp_rec = (
        1.0 - p_exhaust
    ) * ctx.hot_recovery_minutes + p_exhaust * ctx.cold_recovery_minutes
    ettr = _mixture_ettr(ctx, p_exhaust)
    cap_eff = ctx.active_nodes / (ctx.active_nodes + spare_nodes)
    net_eff = ettr * cap_eff
    return HotSparePoint(
        spare_nodes=spare_nodes,
        spare_ratio=spare_nodes / ctx.active_nodes,
        exhaust_probability=p_exhaust,
        expected_recovery_minutes=exp_rec,
        ettr=ettr,
        capacity_efficiency=cap_eff,
        net_cluster_efficiency=net_eff,
        cluster_goodput=net_eff * ctx.base_mfu,
    )


def _resolve_interval_and_sweep(
    spec: HotSparePoolSpec,
    n_active: int,
    mtbf_min: float,
    c_block: float,
    offered_load: float,
) -> tuple[float, int]:
    """Resolve checkpoint interval (with c_block==0 fallback) and sweep upper bound."""
    if spec.checkpoint_interval_minutes is not None:
        interval = _require_float(
            spec.checkpoint_interval_minutes,
            "checkpoint_interval_minutes",
            strict_positive=True,
        )
    elif c_block > 0.0:
        interval = compute_young_daly_interval(mtbf_min, c_block).exact_optimal_minutes
    else:
        interval = _ZERO_CKPT_FALLBACK_INTERVAL_MIN
    default_max = max(
        _MIN_DEFAULT_SWEEP_SPARES,
        min(
            n_active,
            int(math.ceil(offered_load * _SWEEP_LOAD_MULTIPLIER)) + _SWEEP_LOAD_MARGIN,
        ),
    )
    sweep_max = (
        _require_int(spec.max_spare_nodes, "max_spare_nodes", min_value=0)
        if spec.max_spare_nodes is not None
        else default_max
    )
    return interval, sweep_max


def _build_hot_spare_context(
    spec: HotSparePoolSpec,
) -> tuple[_HotSpareEvalContext, float, float, int]:
    """Validate HotSparePoolSpec and return (ctx, mtbf_h, t_repair, sweep_max)."""
    n_active = _require_int(spec.active_nodes, "active_nodes", min_value=1)
    mtbf_node = _require_float(
        spec.mtbf_per_node_hours, "mtbf_per_node_hours", strict_positive=True
    )
    t_repair = _require_float(
        spec.repair_time_hours, "repair_time_hours", strict_positive=True
    )
    c_block = _require_float(spec.checkpoint_block_minutes, "checkpoint_block_minutes")
    r_hot = _require_float(spec.hot_recovery_minutes, "hot_recovery_minutes")
    r_cold = _require_float(spec.cold_recovery_minutes, "cold_recovery_minutes")
    if r_cold < r_hot:
        raise ValueError(
            f"cold_recovery_minutes ({r_cold}) must be >= "
            f"hot_recovery_minutes ({r_hot})"
        )
    mfu = _require_float(spec.base_mfu, "base_mfu", strict_positive=True, max_value=1.0)
    mtbf_h = mtbf_node / n_active
    mtbf_min = mtbf_h * MINUTES_PER_HOUR
    offered_load = t_repair / mtbf_h
    if not math.isfinite(mtbf_min) or not math.isfinite(offered_load):
        raise ValueError("cluster_mtbf_minutes or offered_repair_load overflowed")
    interval, sweep_max = _resolve_interval_and_sweep(
        spec, n_active, mtbf_min, c_block, offered_load
    )
    ctx = _HotSpareEvalContext(
        active_nodes=n_active,
        offered_load=offered_load,
        cluster_mtbf_min=mtbf_min,
        interval_minutes=interval,
        c_block_minutes=c_block,
        hot_recovery_minutes=r_hot,
        cold_recovery_minutes=r_cold,
        base_mfu=mfu,
    )
    return ctx, mtbf_h, t_repair, sweep_max


def optimize_hot_spare_pool(spec: HotSparePoolSpec) -> HotSpareOptimizationResult:
    """Find the hot-spare pool size maximizing net cluster Goodput."""
    ctx, mtbf_h, t_repair, sweep_max = _build_hot_spare_context(spec)
    points = tuple(_evaluate_hot_spare_point(s, ctx) for s in range(sweep_max + 1))
    best = max(points, key=lambda pt: pt.net_cluster_efficiency)
    zero_pt = points[0]
    return HotSpareOptimizationResult(
        active_nodes=ctx.active_nodes,
        cluster_mtbf_hours=mtbf_h,
        repair_time_hours=t_repair,
        offered_repair_load=ctx.offered_load,
        optimal_spare_nodes=best.spare_nodes,
        optimal_spare_ratio=best.spare_ratio,
        optimal_point=best,
        zero_spare_point=zero_pt,
        net_efficiency_gain_vs_zero=best.net_cluster_efficiency
        - zero_pt.net_cluster_efficiency,
        sweep=points,
    )


def _elastic_shrink_steady_state(
    total_replicas: int,
    min_replicas: int,
    nodes_per_replica: int,
    mtbf_per_node_hours: float,
    repair_time_hours: float,
) -> tuple[float, float]:
    """Compute arrival-weighted floor-hit probability and expected active fraction.

    Because failure arrival rate lambda_k = (D - k) * N_rep / M_node depends on
    active replica count (D - k), PASTA does not apply strictly; weighting pi_k
    by (D - k) yields the exact probability that an arriving failure hits D_min.
    """
    max_offline = total_replicas - min_replicas
    if max_offline <= 0:
        return (1.0, 1.0)

    log_weights = [0.0]
    for k in range(1, max_offline + 1):
        lam_prev = (total_replicas - (k - 1)) * nodes_per_replica / mtbf_per_node_hours
        log_weights.append(
            log_weights[-1] + math.log(lam_prev / (k / repair_time_hours))
        )

    max_lw = max(log_weights)
    scaled = [math.exp(lw - max_lw) for lw in log_weights]
    z = sum(scaled)
    probs = [val / z for val in scaled]
    e_active_replicas = sum(
        (total_replicas - k) * probs[k] for k in range(max_offline + 1)
    )
    p_arrival_hits_min = (probs[-1] * min_replicas) / e_active_replicas
    return (p_arrival_hits_min, e_active_replicas / total_replicas)


def _resolve_replica_layout(nodes: int, ctx: _ScaleEvalContext) -> tuple[int, int, int]:
    """Return (eff_nodes_per_rep, total_replicas, min_replicas), checking parity."""
    if nodes > ctx.nodes_per_dp_replica and nodes % ctx.nodes_per_dp_replica != 0:
        raise ValueError(
            f"active_nodes ({nodes}) must be divisible by "
            f"nodes_per_dp_replica ({ctx.nodes_per_dp_replica}) "
            "when active_nodes > nodes_per_dp_replica"
        )
    eff_nodes_per_rep = min(nodes, ctx.nodes_per_dp_replica)
    total_replicas = nodes // eff_nodes_per_rep
    min_replicas = max(1, int(math.floor(total_replicas * ctx.min_dp_replica_fraction)))
    return eff_nodes_per_rep, total_replicas, min_replicas


def _evaluate_elastic_shrink_row(
    cluster_gpus: int,
    nodes: int,
    ctx: _ScaleEvalContext,
) -> ArchitectureComparisonRow:
    """Evaluate Elastic DP-Shrink for one cluster scale."""
    eff_n, total_rep, min_rep = _resolve_replica_layout(nodes, ctx)
    mtbf_h = ctx.mtbf_node_hours / nodes
    p_at_min, active_frac = _elastic_shrink_steady_state(
        total_rep, min_rep, eff_n, ctx.mtbf_node_hours, ctx.repair_hours
    )
    eff_mtbf_min = (mtbf_h * MINUTES_PER_HOUR) / active_frac
    interval = compute_young_daly_interval(
        eff_mtbf_min, _ASYNC_CKPT_MIN
    ).exact_optimal_minutes
    r_hot = ctx.elastic_rec_minutes * (
        _SCALE_UP_RESTART_FACTOR if ctx.include_scale_up_restart else 1.0
    )
    mix_ctx = _HotSpareEvalContext(
        active_nodes=nodes,
        offered_load=ctx.repair_hours / mtbf_h,
        cluster_mtbf_min=eff_mtbf_min,
        interval_minutes=interval,
        c_block_minutes=_ASYNC_CKPT_MIN,
        hot_recovery_minutes=r_hot,
        cold_recovery_minutes=_COLD_RESTART_MIN,
        base_mfu=ctx.base_mfu,
    )
    ettr = _mixture_ettr(mix_ctx, p_at_min)
    net_eff = ettr * active_frac
    return ArchitectureComparisonRow(
        cluster_gpus=cluster_gpus,
        active_nodes=nodes,
        cluster_mtbf_hours=mtbf_h,
        offered_repair_load=ctx.repair_hours / mtbf_h,
        architecture=_ARCH_ELASTIC,
        optimal_spare_nodes=0,
        active_capacity_fraction=active_frac,
        ettr=ettr,
        net_cluster_efficiency=net_eff,
        cluster_goodput=net_eff * ctx.base_mfu,
    )


def _evaluate_spare_arch_row(
    cluster_gpus: int,
    nodes: int,
    ctx: _ScaleEvalContext,
    profile: _SpareArchProfile,
) -> ArchitectureComparisonRow:
    """Evaluate one hot-spare-backed architecture at a single cluster scale."""
    opt = optimize_hot_spare_pool(
        HotSparePoolSpec(
            active_nodes=nodes,
            mtbf_per_node_hours=ctx.mtbf_node_hours,
            repair_time_hours=ctx.repair_hours,
            checkpoint_block_minutes=profile.c_block_minutes,
            hot_recovery_minutes=profile.hot_recovery_minutes,
            cold_recovery_minutes=_COLD_RESTART_MIN,
            base_mfu=ctx.base_mfu,
        )
    )
    pt = opt.optimal_point
    return ArchitectureComparisonRow(
        cluster_gpus=cluster_gpus,
        active_nodes=nodes,
        cluster_mtbf_hours=opt.cluster_mtbf_hours,
        offered_repair_load=opt.offered_repair_load,
        architecture=profile.name,
        optimal_spare_nodes=opt.optimal_spare_nodes,
        active_capacity_fraction=pt.capacity_efficiency,
        ettr=pt.ettr,
        net_cluster_efficiency=pt.net_cluster_efficiency,
        cluster_goodput=pt.cluster_goodput,
    )


def _evaluate_scale_rows(
    cluster_gpus: int,
    ctx: _ScaleEvalContext,
) -> list[ArchitectureComparisonRow]:
    """Evaluate all four recovery architectures for one cluster scale."""
    nodes = cluster_gpus // ctx.gpus_per_node
    mtbf_h = ctx.mtbf_node_hours / nodes
    mtbf_min = mtbf_h * MINUTES_PER_HOUR
    i_cold = compute_young_daly_interval(
        mtbf_min, _COLD_SYNC_CKPT_MIN
    ).exact_optimal_minutes
    ettr_cold = compute_analytical_ettr(
        EttrSpec(
            mtbf_minutes=mtbf_min,
            checkpoint_interval_minutes=i_cold,
            checkpoint_block_minutes=_COLD_SYNC_CKPT_MIN,
            recovery=_COLD_RESTART_MIN,
        )
    ).ettr_exact
    cold_row = ArchitectureComparisonRow(
        cluster_gpus=cluster_gpus,
        active_nodes=nodes,
        cluster_mtbf_hours=mtbf_h,
        offered_repair_load=ctx.repair_hours / mtbf_h,
        architecture=_ARCH_COLD,
        optimal_spare_nodes=0,
        active_capacity_fraction=1.0,
        ettr=ettr_cold,
        net_cluster_efficiency=ettr_cold,
        cluster_goodput=ettr_cold * ctx.base_mfu,
    )
    hot_prof = _SpareArchProfile(_ARCH_HOT, _ASYNC_CKPT_MIN, _HOT_SWAP_MIN)
    peer_prof = _SpareArchProfile(_ARCH_PEER, _PEER_CKPT_MIN, _PEER_LOAD_MIN)
    return [
        cold_row,
        _evaluate_spare_arch_row(cluster_gpus, nodes, ctx, hot_prof),
        _evaluate_spare_arch_row(cluster_gpus, nodes, ctx, peer_prof),
        _evaluate_elastic_shrink_row(cluster_gpus, nodes, ctx),
    ]


def _validate_compare_spec(spec: ArchitectureCompareSpec) -> _ScaleEvalContext:
    """Validate ArchitectureCompareSpec and return a _ScaleEvalContext."""
    if not spec.cluster_gpu_counts:
        raise ValueError("cluster_gpu_counts must be non-empty")
    if not isinstance(spec.include_scale_up_restart, bool):
        raise TypeError("include_scale_up_restart must be a bool")
    return _ScaleEvalContext(
        gpus_per_node=_require_int(spec.gpus_per_node, "gpus_per_node", min_value=1),
        mtbf_node_hours=_require_float(
            spec.mtbf_per_node_hours, "mtbf_per_node_hours", strict_positive=True
        ),
        repair_hours=_require_float(
            spec.repair_time_hours, "repair_time_hours", strict_positive=True
        ),
        base_mfu=_require_float(
            spec.base_mfu, "base_mfu", strict_positive=True, max_value=1.0
        ),
        nodes_per_dp_replica=_require_int(
            spec.nodes_per_dp_replica, "nodes_per_dp_replica", min_value=1
        ),
        min_dp_replica_fraction=_require_float(
            spec.min_dp_replica_fraction,
            "min_dp_replica_fraction",
            strict_positive=True,
            max_value=1.0,
        ),
        elastic_rec_minutes=_require_float(
            spec.elastic_shrink_recovery_minutes, "elastic_shrink_recovery_minutes"
        ),
        include_scale_up_restart=spec.include_scale_up_restart,
    )


def compare_recovery_architectures(
    spec: ArchitectureCompareSpec | None = None,
) -> ArchitectureComparisonResult:
    """Compare four recovery architectures across multiple GPU cluster scales."""
    cfg = ArchitectureCompareSpec() if spec is None else spec
    ctx = _validate_compare_spec(cfg)
    rows: list[ArchitectureComparisonRow] = []
    for raw_gpus in cfg.cluster_gpu_counts:
        gpus = _require_int(raw_gpus, "cluster_gpu_count", min_value=ctx.gpus_per_node)
        if gpus % ctx.gpus_per_node != 0:
            raise ValueError(
                f"cluster_gpu_count ({gpus}) must be divisible by "
                f"gpus_per_node ({ctx.gpus_per_node})"
            )
        rows.extend(_evaluate_scale_rows(gpus, ctx))
    return ArchitectureComparisonResult(
        mtbf_per_node_hours=ctx.mtbf_node_hours,
        repair_time_hours=ctx.repair_hours,
        base_mfu=ctx.base_mfu,
        rows=tuple(rows),
    )


def _compute_recovery_sensitivity(
    mtbf_minutes: float,
    checkpoint_block_minutes: float,
    baseline: RecoveryBreakdown,
    target: RecoveryBreakdown,
) -> list[RecoverySensitivityDict]:
    """Measure marginal ETTR lift from improving each individual recovery phase."""
    interval = compute_young_daly_interval(
        mtbf_minutes, checkpoint_block_minutes
    ).young_first_order_minutes
    base_ettr = compute_analytical_ettr(
        EttrSpec(
            mtbf_minutes=mtbf_minutes,
            checkpoint_interval_minutes=interval,
            checkpoint_block_minutes=checkpoint_block_minutes,
            recovery=baseline,
        )
    ).ettr_exact
    fields: tuple[tuple[str, str], ...] = (
        ("T_detect", "detect_minutes"),
        ("T_drain_cordon", "drain_cordon_minutes"),
        ("T_replace_schedule", "replace_schedule_minutes"),
        ("T_init_nccl", "init_nccl_minutes"),
        ("T_ckpt_load", "ckpt_load_minutes"),
    )
    results: list[RecoverySensitivityDict] = []
    for label, attr in fields:
        b_min = float(getattr(baseline, attr))
        r_min = float(getattr(target, attr))
        modified = replace(baseline, **{attr: r_min})
        imp_ettr = compute_analytical_ettr(
            EttrSpec(
                mtbf_minutes=mtbf_minutes,
                checkpoint_interval_minutes=interval,
                checkpoint_block_minutes=checkpoint_block_minutes,
                recovery=modified,
            )
        ).ettr_exact
        results.append(
            {
                "component": label,
                "baseline_minutes": round(b_min, 4),
                "reduced_minutes": round(r_min, 4),
                "delta_minutes": round(b_min - r_min, 4),
                "baseline_ettr": round(base_ettr, 6),
                "improved_ettr": round(imp_ettr, 6),
                "ettr_gain_pct_points": round((imp_ettr - base_ettr) * 100.0, 4),
            }
        )
    return results


def _format_regime_dict(
    regime: _RegimeSpec,
    yd: CheckpointIntervalRecommendation,
    at_y: AnalyticalEttrResult,
    at_opt: AnalyticalEttrResult,
    mc: LifecycleSimulationResult,
) -> Exercise1ScenarioDict:
    """Serialize one Exercise 1 regime evaluation into a JSON-ready TypedDict."""
    return {
        "name": regime.name,
        "checkpoint_block_minutes": regime.c_block_minutes,
        "recovery_minutes": round(regime.recovery.total_minutes, 4),
        "young_interval_minutes": round(yd.young_first_order_minutes, 4),
        "daly_higher_order_minutes": round(yd.daly_higher_order_minutes, 4),
        "exact_optimal_minutes": round(yd.exact_optimal_minutes, 4),
        "ettr_at_young_exact": round(at_y.ettr_exact, 6),
        "ettr_at_young_no_rec_fail": round(at_y.ettr_no_recovery_failure, 6),
        "ettr_at_young_first_order": round(at_y.ettr_first_order_cycle, 6),
        "ettr_at_exact_opt": round(at_opt.ettr_exact, 6),
        "useful_fraction": round(at_y.useful_fraction, 6),
        "checkpoint_fraction": round(at_y.checkpoint_fraction, 6),
        "rollback_fraction": round(at_y.rollback_fraction, 6),
        "recovery_fraction": round(at_y.recovery_fraction, 6),
        "cluster_goodput": round(at_y.cluster_goodput, 6),
        "mc_mean_ettr": round(mc.mean_ettr, 6),
        "mc_std_ettr": round(mc.std_ettr, 6),
        "mc_abs_error": round(mc.abs_error_vs_analytical, 6),
        "mc_mean_failures_54d": round(mc.mean_failures_per_trial, 2),
    }


def _evaluate_exercise1_regime(
    regime: _RegimeSpec,
    mtbf_min: float,
    horizon_min: float,
    num_trials: int,
    base_mfu: float,
) -> Exercise1ScenarioDict:
    """Evaluate analytical ETTR and Monte Carlo validation for one regime."""
    yd = compute_young_daly_interval(mtbf_min, regime.c_block_minutes)
    at_y = compute_analytical_ettr(
        EttrSpec(
            mtbf_minutes=mtbf_min,
            checkpoint_interval_minutes=yd.young_first_order_minutes,
            checkpoint_block_minutes=regime.c_block_minutes,
            recovery=regime.recovery,
            base_mfu=base_mfu,
        )
    )
    at_opt = compute_analytical_ettr(
        EttrSpec(
            mtbf_minutes=mtbf_min,
            checkpoint_interval_minutes=yd.exact_optimal_minutes,
            checkpoint_block_minutes=regime.c_block_minutes,
            recovery=regime.recovery,
            base_mfu=base_mfu,
        )
    )
    mc = simulate_cluster_training_lifecycle(
        LifecycleSimSpec(
            mtbf_minutes=mtbf_min,
            checkpoint_interval_minutes=yd.young_first_order_minutes,
            checkpoint_block_minutes=regime.c_block_minutes,
            recovery=regime.recovery,
            horizon_minutes=horizon_min,
            num_trials=num_trials,
            seed=regime.seed,
            allow_recovery_failure=True,
        )
    )
    return _format_regime_dict(regime, yd, at_y, at_opt, mc)


def run_exercise1_suite() -> Exercise1SuiteDict:
    """Run the standard Exercise 1 CPU verification suite (16,384 GPUs, 54 days)."""
    horizon_min = DEFAULT_HORIZON_DAYS * HOURS_PER_DAY * MINUTES_PER_HOUR
    cold = RecoveryBreakdown(3.0, 2.0, 10.0, 4.0, 6.0)
    hot = RecoveryBreakdown(0.5, 0.5, 1.0, 1.5, 1.5)
    peer = RecoveryBreakdown(0.25, 0.25, 0.25, 0.5, 0.25)
    regimes = (
        _RegimeSpec("Sync Checkpoint + Cold Restart", 8.0, cold, _DEFAULT_SEED),
        _RegimeSpec(
            "Async Checkpoint + Hot Spare + Fast Init", 0.5, hot, _DEFAULT_SEED + 1
        ),
        _RegimeSpec("In-Memory Peer Recovery", 0.1, peer, _DEFAULT_SEED + 2),
    )
    scenarios = [
        _evaluate_exercise1_regime(
            regime, _BASE_MTBF_MIN, horizon_min, _DEFAULT_TRIALS, _BASE_MFU
        )
        for regime in regimes
    ]
    return {
        "cluster_gpus": _BASE_CLUSTER_GPUS,
        "mtbf_minutes": _BASE_MTBF_MIN,
        "horizon_days": DEFAULT_HORIZON_DAYS,
        "num_trials": _DEFAULT_TRIALS,
        "base_mfu": _BASE_MFU,
        "scenarios": scenarios,
        "recovery_sensitivity": _compute_recovery_sensitivity(
            _BASE_MTBF_MIN, _ASYNC_CKPT_MIN, cold, hot
        ),
    }


def _row_to_dict(row: ArchitectureComparisonRow) -> ArchitectureRowDict:
    """Convert an ArchitectureComparisonRow dataclass into a JSON-ready TypedDict."""
    return {
        "cluster_gpus": row.cluster_gpus,
        "active_nodes": row.active_nodes,
        "cluster_mtbf_hours": round(row.cluster_mtbf_hours, 4),
        "offered_repair_load": round(row.offered_repair_load, 4),
        "architecture": row.architecture,
        "optimal_spare_nodes": row.optimal_spare_nodes,
        "active_capacity_fraction": round(row.active_capacity_fraction, 6),
        "ettr": round(row.ettr, 6),
        "net_cluster_efficiency": round(row.net_cluster_efficiency, 6),
        "cluster_goodput": round(row.cluster_goodput, 6),
    }


def _spare_point_to_dict(pt: HotSparePoint) -> HotSparePointDict:
    """Convert a HotSparePoint dataclass into a JSON-ready TypedDict."""
    return {
        "spare_nodes": pt.spare_nodes,
        "spare_ratio": round(pt.spare_ratio, 6),
        "exhaust_probability": round(pt.exhaust_probability, 6),
        "expected_recovery_minutes": round(pt.expected_recovery_minutes, 4),
        "ettr": round(pt.ettr, 6),
        "capacity_efficiency": round(pt.capacity_efficiency, 6),
        "net_cluster_efficiency": round(pt.net_cluster_efficiency, 6),
        "cluster_goodput": round(pt.cluster_goodput, 6),
    }


def run_exercise2_suite() -> Exercise2SuiteDict:
    """Run the standard Exercise 2 CPU verification suite."""
    opt = optimize_hot_spare_pool(
        HotSparePoolSpec(
            active_nodes=_BASE_ACTIVE_NODES,
            mtbf_per_node_hours=_BASE_MTBF_NODE_HOURS,
            repair_time_hours=_BASE_REPAIR_HOURS,
            checkpoint_block_minutes=_ASYNC_CKPT_MIN,
            hot_recovery_minutes=_HOT_SWAP_MIN,
            cold_recovery_minutes=_BASE_COLD_WAIT_MIN,
            max_spare_nodes=_DEFAULT_SWEEP_MAX,
            base_mfu=_BASE_MFU,
        )
    )
    marks = {0, 4, 8, 10, 12, 14, 16, 17, 20, 24, 32, 40, 64, opt.optimal_spare_nodes}
    sweep = [_spare_point_to_dict(pt) for pt in opt.sweep if pt.spare_nodes in marks]
    comp_3d = compare_recovery_architectures(
        ArchitectureCompareSpec(nodes_per_dp_replica=16)
    )
    comp_dp = compare_recovery_architectures(
        ArchitectureCompareSpec(nodes_per_dp_replica=1)
    )
    return {
        "active_nodes": opt.active_nodes,
        "cluster_mtbf_hours": round(opt.cluster_mtbf_hours, 4),
        "repair_time_hours": opt.repair_time_hours,
        "offered_repair_load": round(opt.offered_repair_load, 4),
        "optimal_spare_nodes": opt.optimal_spare_nodes,
        "optimal_spare_ratio": round(opt.optimal_spare_ratio, 6),
        "zero_spare_net_efficiency": round(
            opt.zero_spare_point.net_cluster_efficiency, 6
        ),
        "optimal_net_efficiency": round(opt.optimal_point.net_cluster_efficiency, 6),
        "net_efficiency_gain_pct_points": round(
            opt.net_efficiency_gain_vs_zero * 100.0, 4
        ),
        "hot_spare_sweep": sweep,
        "scale_comparison_3d_parallel": [_row_to_dict(r) for r in comp_3d.rows],
        "scale_comparison_pure_dp": [_row_to_dict(r) for r in comp_dp.rows],
    }
