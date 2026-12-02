"""Starter scaffolding and shared public types for Section 12.01 CPU exercises.

All public dataclasses, Literal aliases, constants, and TypedDicts live here as
the single source of truth and are re-exported by ``answers.py``. Implement each
``NotImplementedError`` function to solve Exercise 1 (GEMM SDC / ABFT / cross-GPU
majority voting) and Exercise 2 (fleet screening funnel, ROI, and node triage).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch

FaultKind = Literal[
    "none",
    "exponent_bit_flip",
    "mantissa_bit_flip",
    "stuck_at_zero_lane",
    "intermittent_exponent_flip",
]
LocalizationStatus = Literal[
    "clean",
    "single_element_localized",
    "multi_element_or_lane_fault",
    "nonfinite_overflow",
]
TriageVerdict = Literal[
    "HEALTHY",
    "QUARANTINE_HARD_FAIL",
    "QUARANTINE_SDC_SUSPECT",
    "DEGRADED_LINK_OR_CLOCK",
]

VALID_FAULT_KINDS: frozenset[str] = frozenset(
    {
        "none",
        "exponent_bit_flip",
        "mantissa_bit_flip",
        "stuck_at_zero_lane",
        "intermittent_exponent_flip",
    }
)

# Aligned with NVIDIA/nccl v2.32.7-1 (351f33fd) src/ras/diagnostics_xid.cc L629-L634:
# resetGpu codes require GPU reset; 48/74/79 are hard hardware faults (DBE / NVLink /
# Fallen off bus); XID 94 is runtime RESTART_APPLICATION but escalated in screening.
NCCL_RESET_GPU_XIDS: frozenset[int] = frozenset(
    {46, 62, 64, 95, 109, 110, 119, 120, 136, 140, 143, 155, 156, 158}
)
HARDWARE_QUARANTINE_XIDS: frozenset[int] = frozenset({48, 74, 79})
CONTAINED_ECC_XIDS: frozenset[int] = frozenset({94})
FATAL_OR_RESET_XIDS: frozenset[int] = (
    NCCL_RESET_GPU_XIDS | HARDWARE_QUARANTINE_XIDS | CONTAINED_ECC_XIDS
)
WARNING_XIDS: frozenset[int] = frozenset({63})


@dataclass(frozen=True)
class FaultSpec:
    """Controlled Silent Data Corruption (SDC) fault injection specification."""

    fault_kind: FaultKind
    target_row: int = 0
    target_col: int = 0
    bit_position: int = 10
    trigger_period: int = 1
    lane_width: int = 1


@dataclass(frozen=True)
class ABFTCheckResult:
    """Result of row/column Algorithm-Based Fault Tolerance checksum check."""

    detected: bool
    max_row_residual: float
    max_col_residual: float
    max_row_tolerance: float
    max_col_tolerance: float
    suspected_rows: tuple[int, ...]
    suspected_cols: tuple[int, ...]
    max_abs_error_vs_ref: float
    has_nonfinite: bool
    suspected_row_tolerances: tuple[float, ...] = ()
    suspected_col_tolerances: tuple[float, ...] = ()


@dataclass(frozen=True)
class LocalizedFaultResult:
    """Outcome of localizing and estimating a single-element GEMM SDC fault."""

    status: LocalizationStatus
    row: int | None
    col: int | None
    estimated_delta: float | None
    corrected_max_error: float | None


@dataclass(frozen=True)
class MajorityScreenResult:
    """Outcome of deterministic N-GPU bitwise majority voting across repeats."""

    num_gpus: int
    repeats: int
    consensus_digest: str
    healthy_gpu_ids: tuple[int, ...]
    flagged_gpu_ids: tuple[int, ...]
    per_gpu_mismatch_steps: dict[int, tuple[int, ...]]
    detected_intermittent: bool


@dataclass(frozen=True)
class ScreeningStageSpec:
    """Single stage in a multi-stage pre-production cluster screening funnel."""

    name: str
    recall_hard: float
    recall_sdc: float
    false_positive_rate: float
    duration_hours: float
    node_fraction_tested: float = 1.0


@dataclass(frozen=True)
class FleetScreeningConfig:
    """Fleet scale, baseline defect rates, incident penalties, and stages."""

    total_nodes: int
    gpus_per_node: int
    hard_defect_rate: float
    sdc_defect_rate: float
    training_duration_hours: float
    rollback_loss_hours_hard: float
    rollback_loss_hours_sdc: float
    sdc_detection_delay_hours: float
    hard_incidents_per_bad_gpu: float
    sdc_incidents_per_bad_gpu: float
    stages: tuple[ScreeningStageSpec, ...]


@dataclass(frozen=True)
class NodeTelemetrySnapshot:
    """Structured pre-production or online node telemetry for health triage."""

    node_id: str
    expected_gpus: int
    visible_gpus: int
    pcie_link_width: int
    expected_pcie_width: int
    uncorrected_ecc_count: int
    corrected_ecc_rate_per_hour: float
    row_remap_pending: bool
    row_remap_failed: bool
    xid_codes: tuple[int, ...]
    nvlink_inactive_count: int
    nvlink_bw_gbps: float
    expected_nvlink_bw_gbps: float
    sustained_clock_ratio: float
    gemm_digest_mismatch_count: int
    abft_violation_count: int


@dataclass(frozen=True)
class NodeTriageDecision:
    """Priority-ordered health verdict and remediation action for one node."""

    node_id: str
    verdict: TriageVerdict
    reasons: tuple[str, ...]
    recommended_action: str


class BitFlipCaseReport(TypedDict):
    """Single BF16 bit-flip blast-radius demonstration record."""

    label: str
    original_value: float
    bit_position: int
    corrupted_value: float | str
    abs_delta: float | str
    is_finite: bool
    escaped_nan_inf_guard: bool


class ABFTCaseReport(TypedDict):
    """Summary of one ABFT fault injection and localization test case."""

    case_name: str
    dtype: str
    shape: list[int]
    fault_kind: FaultKind
    detected_by_abft: bool
    has_nonfinite: bool
    max_row_residual: float | str
    max_col_residual: float | str
    max_row_tolerance: float
    max_col_tolerance: float
    max_abs_error_vs_ref: float | str
    localization_status: LocalizationStatus
    localized_coord: list[int] | None
    estimated_delta: float | None
    corrected_max_error: float | None


class MajorityScreenReport(TypedDict):
    """Serialized summary of the cross-GPU deterministic majority screen."""

    num_gpus: int
    repeats: int
    consensus_digest_prefix: str
    healthy_gpu_ids: list[int]
    flagged_gpu_ids: list[int]
    per_gpu_mismatch_steps: dict[str, list[int]]
    detected_intermittent: bool


class Exercise1Report(TypedDict):
    """Structured CPU verification output for Exercise 1."""

    bf16_bit_flip_blast_radius: list[BitFlipCaseReport]
    hand_worked_4x4_abft: ABFTCaseReport
    bf16_64x64_abft_cases: list[ABFTCaseReport]
    fp32_64x64_abft_case: ABFTCaseReport
    cross_gpu_majority_screen: MajorityScreenReport


class StageScreeningOutcome(TypedDict):
    """Per-stage denominator, recall, quarantine, and GPU-hour accounting."""

    name: str
    tested_nodes: int
    tested_cards: int
    untested_nodes: int
    untested_cards: int
    caught_hard_gpus: float
    caught_sdc_gpus: float
    false_positive_gpus: float
    remaining_hard_gpus: float
    remaining_sdc_gpus: float
    screening_gpu_hours: float
    effective_stage_recall_sdc: float


class FleetFunnelReport(TypedDict):
    """End-to-end screening funnel outcome and GPU-hour economics."""

    total_nodes: int
    total_cards: int
    initial_expected_hard_gpus: float
    initial_expected_sdc_gpus: float
    final_expected_hard_gpus: float
    final_expected_sdc_gpus: float
    unscreened_job_sdc_prob: float
    screened_job_sdc_prob: float
    unscreened_any_bad_prob: float
    screened_any_bad_prob: float
    total_screening_gpu_hours: float
    expected_wasted_gpu_hours_without_screening: float
    expected_wasted_gpu_hours_with_screening: float
    net_saved_gpu_hours: float
    roi_ratio: float
    quarantined_healthy_gpus: float
    quarantine_card_rate: float
    coverage_warning: str | None
    stages: list[StageScreeningOutcome]


class FleetScenarioComparison(TypedDict):
    """Named scenario wrapper for fleet screening funnel evaluation."""

    scenario_name: str
    report: FleetFunnelReport


class NodeTriageReport(TypedDict):
    """Serialized node triage decision for JSON output."""

    node_id: str
    verdict: TriageVerdict
    reasons: list[str]
    recommended_action: str


class Exercise2Report(TypedDict):
    """Structured analytical and triage output for Exercise 2."""

    scale_contamination_curve: list[dict[str, float | int]]
    screening_scenarios: list[FleetScenarioComparison]
    node_triage_cases: list[NodeTriageReport]


def inject_gemm_sdc_fault(
    tensor: torch.Tensor,
    fault: FaultSpec,
    step_index: int = 0,
) -> torch.Tensor:
    """Inject a controlled bit-flip or stuck-at-zero lane fault into a 2D tensor."""
    raise NotImplementedError("Implement inject_gemm_sdc_fault in exercises.py")


def run_gemm_abft_check(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    fault: FaultSpec | None = None,
    step_index: int = 0,
    safety_factor: float = 1.5,
) -> ABFTCheckResult:
    """Execute C = A @ B with optional fault injection and verify ABFT checksums."""
    raise NotImplementedError("Implement run_gemm_abft_check in exercises.py")


def locate_single_sdc_fault(
    a: torch.Tensor,
    b: torch.Tensor,
    observed_c: torch.Tensor,
    check: ABFTCheckResult,
) -> LocalizedFaultResult:
    """Localize a single-element ABFT violation to (row, col) and estimate delta."""
    raise NotImplementedError("Implement locate_single_sdc_fault in exercises.py")


def run_cross_gpu_majority_screen(
    a: torch.Tensor,
    b: torch.Tensor,
    gpu_faults: Sequence[FaultSpec],
    *,
    repeats: int = 8,
) -> MajorityScreenResult:
    """Run deterministic GEMM across N >= 3 GPUs with SHA-256 majority vote."""
    raise NotImplementedError("Implement run_cross_gpu_majority_screen in exercises.py")


def compute_fleet_contamination_probability(
    num_gpus: int,
    defect_rate: float,
) -> float:
    """Compute exact probability 1 - (1 - defect_rate) ** num_gpus safely."""
    raise NotImplementedError(
        "Implement compute_fleet_contamination_probability in exercises.py"
    )


def evaluate_screening_funnel(config: FleetScreeningConfig) -> FleetFunnelReport:
    """Propagate fleet defect counts, denominators, and GPU-hour ROI across stages."""
    raise NotImplementedError("Implement evaluate_screening_funnel in exercises.py")


def triage_node_health_report(
    snapshot: NodeTelemetrySnapshot,
) -> NodeTriageDecision:
    """Classify one node telemetry snapshot into a priority-ordered health verdict."""
    raise NotImplementedError("Implement triage_node_health_report in exercises.py")


def run_exercise1_suite() -> Exercise1Report:
    """Run all Exercise 1 CPU experiments and return a typed JSON-ready report."""
    raise NotImplementedError("Implement run_exercise1_suite in exercises.py")


def run_exercise2_suite() -> Exercise2Report:
    """Run all Exercise 2 fleet economics and triage experiments."""
    raise NotImplementedError("Implement run_exercise2_suite in exercises.py")
