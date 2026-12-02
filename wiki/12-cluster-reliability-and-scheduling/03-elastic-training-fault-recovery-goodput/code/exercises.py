"""Starter templates for Section 12.03: Elastic Training, Fault Recovery & ETTR/Goodput.

Exercise 1 models exact continuous-time Poisson renewal ETTR, the Young-Daly
optimal checkpoint interval, and discrete-event Monte Carlo lifecycle validation.

Exercise 2 optimizes finite hot-spare pool sizing under Erlang-B / birth-death
repair dynamics and compares Cold Restart, Hot Spare Swap, In-Memory Peer
Recovery, and Elastic DP-Shrink across cluster scales.

All public dataclasses, TypedDicts, type aliases, constants, and function
signatures match ``answers.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

MINUTES_PER_HOUR = 60.0
HOURS_PER_DAY = 24.0
DEFAULT_HORIZON_DAYS = 54.0

ArchitectureName = Literal[
    "Cold Restart (Sync 8m)",
    "Hot Spare Swap (Async 0.5m)",
    "In-Memory Peer Recovery",
    "Elastic DP-Shrink",
]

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


def _validate_non_negative_component(value: float, field_name: str) -> None:
    """Validate that a recovery phase duration is a finite non-negative number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a real number, got {type(value).__name__}"
        )
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")


@dataclass(frozen=True)
class RecoveryBreakdown:
    """Component-level breakdown of a single failure recovery duration (minutes)."""

    detect_minutes: float
    drain_cordon_minutes: float
    replace_schedule_minutes: float
    init_nccl_minutes: float
    ckpt_load_minutes: float

    def __post_init__(self) -> None:
        """Validate all five recovery phase durations at construction time."""
        _validate_non_negative_component(self.detect_minutes, "detect_minutes")
        _validate_non_negative_component(
            self.drain_cordon_minutes, "drain_cordon_minutes"
        )
        _validate_non_negative_component(
            self.replace_schedule_minutes, "replace_schedule_minutes"
        )
        _validate_non_negative_component(self.init_nccl_minutes, "init_nccl_minutes")
        _validate_non_negative_component(self.ckpt_load_minutes, "ckpt_load_minutes")

    @property
    def total_minutes(self) -> float:
        """Return total wall-clock recovery time across all five phases (minutes)."""
        return (
            float(self.detect_minutes)
            + float(self.drain_cordon_minutes)
            + float(self.replace_schedule_minutes)
            + float(self.init_nccl_minutes)
            + float(self.ckpt_load_minutes)
        )


@dataclass(frozen=True)
class EttrSpec:
    """Input configuration for exact analytical Poisson renewal ETTR calculation."""

    mtbf_minutes: float
    checkpoint_interval_minutes: float
    checkpoint_block_minutes: float
    recovery: RecoveryBreakdown | float
    active_nodes: int = 1
    spare_nodes: int = 0
    base_mfu: float = 1.0


@dataclass(frozen=True)
class LifecycleSimSpec:
    """Input configuration for discrete-event Monte Carlo lifecycle validation."""

    mtbf_minutes: float
    checkpoint_interval_minutes: float
    checkpoint_block_minutes: float
    recovery: RecoveryBreakdown | float
    horizon_minutes: float = DEFAULT_HORIZON_DAYS * HOURS_PER_DAY * MINUTES_PER_HOUR
    num_trials: int = 64
    seed: int = 20261202
    allow_recovery_failure: bool = True


@dataclass(frozen=True)
class HotSparePoolSpec:
    """Input configuration for Erlang-B hot-spare pool Goodput optimization."""

    active_nodes: int
    mtbf_per_node_hours: float
    repair_time_hours: float
    checkpoint_block_minutes: float
    hot_recovery_minutes: float
    cold_recovery_minutes: float
    max_spare_nodes: int | None = None
    base_mfu: float = 0.45
    checkpoint_interval_minutes: float | None = None


@dataclass(frozen=True)
class ArchitectureCompareSpec:
    """Input configuration for multi-scale recovery architecture comparison."""

    cluster_gpu_counts: Sequence[int] = (128, 1024, 4096, 16384)
    gpus_per_node: int = 8
    mtbf_per_node_hours: float = 6144.0
    repair_time_hours: float = 24.0
    base_mfu: float = 0.45
    nodes_per_dp_replica: int = 16
    min_dp_replica_fraction: float = 0.75
    elastic_shrink_recovery_minutes: float = 3.5
    include_scale_up_restart: bool = False


@dataclass(frozen=True)
class CheckpointIntervalRecommendation:
    """Comparison of Young, Daly, and exact optimal checkpoint compute intervals."""

    mtbf_minutes: float
    checkpoint_block_minutes: float
    young_first_order_minutes: float
    daly_first_order_minutes: float
    daly_higher_order_minutes: float
    exact_optimal_minutes: float


@dataclass(frozen=True)
class AnalyticalEttrResult:
    """Exact renewal-process ETTR, wall-time decomposition, and cluster Goodput."""

    mtbf_minutes: float
    checkpoint_interval_minutes: float
    checkpoint_block_minutes: float
    recovery_minutes: float
    ettr_exact: float
    ettr_no_recovery_failure: float
    ettr_first_order_cycle: float
    useful_fraction: float
    checkpoint_fraction: float
    rollback_fraction: float
    recovery_fraction: float
    expected_rollback_on_failure_minutes: float
    first_order_rollback_minutes: float
    effective_recovery_minutes: float
    segment_success_probability: float
    cluster_goodput: float


@dataclass(frozen=True)
class LifecycleSimulationResult:
    """Discrete-event Monte Carlo validation over a finite training horizon."""

    horizon_minutes: float
    num_trials: int
    allow_recovery_failure: bool
    mean_ettr: float
    std_ettr: float
    mean_useful_fraction: float
    mean_checkpoint_fraction: float
    mean_rollback_fraction: float
    mean_recovery_fraction: float
    mean_failures_per_trial: float
    mean_recovery_failures_per_trial: float
    analytical_ettr: float
    abs_error_vs_analytical: float


@dataclass(frozen=True)
class HotSparePoint:
    """Steady-state performance metrics for a given hot-spare pool size."""

    spare_nodes: int
    spare_ratio: float
    exhaust_probability: float
    expected_recovery_minutes: float
    ettr: float
    capacity_efficiency: float
    net_cluster_efficiency: float
    cluster_goodput: float


@dataclass(frozen=True)
class HotSpareOptimizationResult:
    """Optimal hot-spare pool sizing result maximizing net cluster Goodput."""

    active_nodes: int
    cluster_mtbf_hours: float
    repair_time_hours: float
    offered_repair_load: float
    optimal_spare_nodes: int
    optimal_spare_ratio: float
    optimal_point: HotSparePoint
    zero_spare_point: HotSparePoint
    net_efficiency_gain_vs_zero: float
    sweep: tuple[HotSparePoint, ...]


@dataclass(frozen=True)
class ArchitectureComparisonRow:
    """One (cluster scale, recovery architecture) evaluation row."""

    cluster_gpus: int
    active_nodes: int
    cluster_mtbf_hours: float
    offered_repair_load: float
    architecture: ArchitectureName
    optimal_spare_nodes: int
    active_capacity_fraction: float
    ettr: float
    net_cluster_efficiency: float
    cluster_goodput: float


@dataclass(frozen=True)
class ArchitectureComparisonResult:
    """Multi-scale comparison of four distributed training recovery architectures."""

    mtbf_per_node_hours: float
    repair_time_hours: float
    base_mfu: float
    rows: tuple[ArchitectureComparisonRow, ...]


class Exercise1ScenarioDict(TypedDict):
    """Serializable summary of one Exercise 1 recovery regime."""

    name: str
    checkpoint_block_minutes: float
    recovery_minutes: float
    young_interval_minutes: float
    daly_higher_order_minutes: float
    exact_optimal_minutes: float
    ettr_at_young_exact: float
    ettr_at_young_no_rec_fail: float
    ettr_at_young_first_order: float
    ettr_at_exact_opt: float
    useful_fraction: float
    checkpoint_fraction: float
    rollback_fraction: float
    recovery_fraction: float
    cluster_goodput: float
    mc_mean_ettr: float
    mc_std_ettr: float
    mc_abs_error: float
    mc_mean_failures_54d: float


class RecoverySensitivityDict(TypedDict):
    """Marginal ETTR sensitivity to each recovery phase component."""

    component: str
    baseline_minutes: float
    reduced_minutes: float
    delta_minutes: float
    baseline_ettr: float
    improved_ettr: float
    ettr_gain_pct_points: float


class Exercise1SuiteDict(TypedDict):
    """JSON-serializable payload produced by Exercise 1 verification."""

    cluster_gpus: int
    mtbf_minutes: float
    horizon_days: float
    num_trials: int
    base_mfu: float
    scenarios: list[Exercise1ScenarioDict]
    recovery_sensitivity: list[RecoverySensitivityDict]


class HotSparePointDict(TypedDict):
    """Serializable point on the hot-spare sizing sweep."""

    spare_nodes: int
    spare_ratio: float
    exhaust_probability: float
    expected_recovery_minutes: float
    ettr: float
    capacity_efficiency: float
    net_cluster_efficiency: float
    cluster_goodput: float


class ArchitectureRowDict(TypedDict):
    """Serializable multi-scale architecture comparison row."""

    cluster_gpus: int
    active_nodes: int
    cluster_mtbf_hours: float
    offered_repair_load: float
    architecture: ArchitectureName
    optimal_spare_nodes: int
    active_capacity_fraction: float
    ettr: float
    net_cluster_efficiency: float
    cluster_goodput: float


class Exercise2SuiteDict(TypedDict):
    """JSON-serializable payload produced by Exercise 2 verification."""

    active_nodes: int
    cluster_mtbf_hours: float
    repair_time_hours: float
    offered_repair_load: float
    optimal_spare_nodes: int
    optimal_spare_ratio: float
    zero_spare_net_efficiency: float
    optimal_net_efficiency: float
    net_efficiency_gain_pct_points: float
    hot_spare_sweep: list[HotSparePointDict]
    scale_comparison_3d_parallel: list[ArchitectureRowDict]
    scale_comparison_pure_dp: list[ArchitectureRowDict]


def compute_young_daly_interval(
    mtbf_minutes: float,
    checkpoint_block_minutes: float,
) -> CheckpointIntervalRecommendation:
    """Compute Young (1974), Daly (2006), and exact optimal checkpoint intervals."""
    raise NotImplementedError("Implement compute_young_daly_interval in answers.py")


def compute_analytical_ettr(spec: EttrSpec) -> AnalyticalEttrResult:
    """Compute exact Poisson renewal ETTR, wall-time fractions, and Goodput."""
    raise NotImplementedError("Implement compute_analytical_ettr in answers.py")


def simulate_cluster_training_lifecycle(
    spec: LifecycleSimSpec,
) -> LifecycleSimulationResult:
    """Simulate a cluster training run via discrete-event Monte Carlo."""
    raise NotImplementedError(
        "Implement simulate_cluster_training_lifecycle in answers.py"
    )


def optimize_hot_spare_pool(spec: HotSparePoolSpec) -> HotSpareOptimizationResult:
    """Find the hot-spare pool size maximizing net cluster Goodput."""
    raise NotImplementedError("Implement optimize_hot_spare_pool in answers.py")


def compare_recovery_architectures(
    spec: ArchitectureCompareSpec | None = None,
) -> ArchitectureComparisonResult:
    """Compare four recovery architectures across cluster scales."""
    raise NotImplementedError("Implement compare_recovery_architectures in answers.py")


def run_exercise1_suite() -> Exercise1SuiteDict:
    """Run the standard Exercise 1 CPU verification suite."""
    raise NotImplementedError("Implement run_exercise1_suite in answers.py")


def run_exercise2_suite() -> Exercise2SuiteDict:
    """Run the standard Exercise 2 CPU verification suite."""
    raise NotImplementedError("Implement run_exercise2_suite in answers.py")
