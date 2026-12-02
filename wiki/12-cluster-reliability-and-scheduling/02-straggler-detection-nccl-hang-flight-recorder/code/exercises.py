"""Starter scaffolding and shared public schema for Section 12.02 CPU exercises.

All public constants, enums, frozen dataclasses, and TypedDict schemas live here
and are imported and re-exported by ``answers.py`` so both modules share exact
runtime types (``isinstance`` compatibility) and 100% function-signature parity.
Implement the functions raising ``NotImplementedError`` and verify with
``test_answers.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict

UNEVEN_COLLECTIVES: frozenset[str] = frozenset({"all_to_all", "all_to_all_single"})
DEFAULT_TIMEOUT_MS: float = 600_000.0
DEFAULT_Z_THRESHOLD: float = 3.5
DEFAULT_PERSISTENT_RATIO_THRESHOLD: float = 0.5
MAD_NORMAL_SCALE: float = 0.6744897501960817
MIN_RELATIVE_SCALE_FLOOR: float = 0.01
MIN_RANKS_PER_STEP: int = 3
VICTIM_WAIT_EXCESS_FRACTION: float = 0.5

__all__ = [
    "AmplificationPoint",
    "AmplificationPointDict",
    "CollectiveMatchReport",
    "DEFAULT_PERSISTENT_RATIO_THRESHOLD",
    "DEFAULT_TIMEOUT_MS",
    "DEFAULT_Z_THRESHOLD",
    "EntryState",
    "Exercise1SuiteReport",
    "Exercise2SuiteReport",
    "FlightRecorderAnalysis",
    "FlightRecorderEntry",
    "HangClassification",
    "IncidentSummaryDict",
    "MAD_NORMAL_SCALE",
    "MIN_RANKS_PER_STEP",
    "MIN_RELATIVE_SCALE_FLOOR",
    "MatchOptions",
    "MatchState",
    "RankDump",
    "RankStragglerSummary",
    "StepRankTrace",
    "StepSummary",
    "StragglerDetectionReport",
    "StragglerPattern",
    "StragglerScenarioDict",
    "UNEVEN_COLLECTIVES",
    "VICTIM_WAIT_EXCESS_FRACTION",
    "analyze_flight_recorder_dumps",
    "compute_straggler_amplification",
    "detect_stragglers_from_step_traces",
    "match_collective_entries",
    "run_exercise1_suite",
    "run_exercise2_suite",
]


class EntryState(StrEnum):
    """Execution lifecycle state recorded per collective in Flight Recorder."""

    SCHEDULED = "scheduled"
    STARTED = "started"
    COMPLETED = "completed"


class MatchState(StrEnum):
    """Cross-rank matching state mirroring PyTorch flight_recorder types.py."""

    FULLY_MATCHED = "FULLY_MATCHED"
    COLLECTIVE_TYPE_MISMATCH = "COLLECTIVE_TYPE_MISMATCH"
    SIZE_OR_SYNTAX_MISMATCH = "SIZE_OR_SYNTAX_MISMATCH"
    COLLECTIVE_STATE_MISMATCH = "COLLECTIVE_STATE_MISMATCH"
    UNDECIDED = "UNDECIDED"


class HangClassification(StrEnum):
    """High-level hang / mismatch diagnosis for one (pg_name, seq_id) collective."""

    HEALTHY_COMPLETED = "HEALTHY_COMPLETED"
    RANK_NEVER_ENQUEUED = "RANK_NEVER_ENQUEUED"
    COLLECTIVE_OR_SIZE_MISMATCH = "COLLECTIVE_OR_SIZE_MISMATCH"
    PRIOR_KERNEL_STUCK_BEFORE_COMM = "PRIOR_KERNEL_STUCK_BEFORE_COMM"
    ALL_STARTED_FABRIC_HANG = "ALL_STARTED_FABRIC_HANG"
    MISSING_RANK_DUMP = "MISSING_RANK_DUMP"


class StragglerPattern(StrEnum):
    """Per-rank temporal classification across multi-step training traces."""

    HEALTHY = "HEALTHY"
    PERSISTENT_STRAGGLER = "PERSISTENT_STRAGGLER"
    TRANSIENT_STRAGGLER = "TRANSIENT_STRAGGLER"
    VICTIM_WAIT_RANK = "VICTIM_WAIT_RANK"


@dataclass(frozen=True)
class FlightRecorderEntry:
    """One collective operation record from a single rank's ring buffer dump."""

    record_id: int
    pg_name: str
    seq_id: int
    collective: str
    input_sizes: tuple[tuple[int, ...], ...]
    state: EntryState
    time_created_us: float
    time_started_us: float | None
    time_completed_us: float | None


@dataclass(frozen=True)
class RankDump:
    """Flight Recorder dump payload emitted by one global rank."""

    rank: int
    entries: tuple[FlightRecorderEntry, ...]


@dataclass(frozen=True)
class MatchOptions:
    """Optional configuration for matching one collective across expected ranks."""

    missing_dump_ranks: tuple[int, ...] = ()
    timeout_ms: float = DEFAULT_TIMEOUT_MS


@dataclass(frozen=True)
class CollectiveMatchReport:
    """Cross-rank diagnosis for one (pg_name, seq_id) collective operation."""

    pg_name: str
    seq_id: int
    classification: HangClassification
    match_state: MatchState
    expected_ranks: tuple[int, ...]
    observed_ranks: tuple[int, ...]
    missing_dump_ranks: tuple[int, ...]
    culprit_ranks: tuple[int, ...]
    first_reporter_rank: int | None
    first_reporter_timeout_us: float | None
    first_reporter_is_culprit: bool
    detail: str


@dataclass(frozen=True)
class FlightRecorderAnalysis:
    """Aggregate Flight Recorder diagnosis across all process groups and seq_ids."""

    collective_reports: tuple[CollectiveMatchReport, ...]
    first_incident: CollectiveMatchReport | None
    missing_dump_ranks: tuple[int, ...]
    total_collectives_checked: int


@dataclass(frozen=True)
class StepRankTrace:
    """Decomposed timing trace for one rank on one training step."""

    step: int
    rank: int
    compute_ms: float
    comm_wait_ms: float
    comm_exec_ms: float

    @property
    def total_ms(self) -> float:
        """Total observed wall-clock step time including barrier wait."""
        return self.compute_ms + self.comm_wait_ms + self.comm_exec_ms

    @property
    def intrinsic_ms(self) -> float:
        """Unblocked rank work time (compute plus collective execution)."""
        return self.compute_ms + self.comm_exec_ms


@dataclass(frozen=True)
class RankStragglerSummary:
    """Per-rank straggler vs victim summary across all observed steps."""

    rank: int
    pattern: StragglerPattern
    straggler_steps: int
    victim_wait_steps: int
    straggler_rate: float
    mean_compute_ms: float
    mean_comm_wait_ms: float
    mean_comm_exec_ms: float
    max_modified_z: float


@dataclass(frozen=True)
class StepSummary:
    """Per-step synchronization and straggler summary across all ranks."""

    step: int
    median_compute_ms: float
    max_compute_ms: float
    median_intrinsic_ms: float
    max_intrinsic_ms: float
    step_wall_ms: float
    straggler_ranks: tuple[int, ...]
    victim_ranks: tuple[int, ...]


@dataclass(frozen=True)
class StragglerDetectionReport:
    """Cluster-wide straggler detection and synchronous inflation report."""

    num_steps: int
    num_ranks: int
    rank_summaries: tuple[RankStragglerSummary, ...]
    step_summaries: tuple[StepSummary, ...]
    persistent_stragglers: tuple[int, ...]
    transient_stragglers: tuple[int, ...]
    victim_ranks: tuple[int, ...]
    compute_inflation_ratio: float
    step_inflation_ratio: float
    mean_step_wall_ms: float
    mean_victim_wait_ms: float


@dataclass(frozen=True)
class AmplificationPoint:
    """Analytical synchronous slowdown scaling at one cluster GPU count."""

    gpu_count: int
    per_gpu_slowdown_prob: float
    slowdown_factor: float
    step_hit_probability: float
    expected_step_multiplier: float
    effective_efficiency: float


class IncidentSummaryDict(TypedDict):
    """JSON-serializable summary of one Exercise 1 scenario."""

    scenario: str
    classification: str
    match_state: str
    culprit_ranks: list[int]
    first_reporter_rank: int | None
    first_reporter_timeout_us: float | None
    first_reporter_is_culprit: bool
    missing_dump_ranks: list[int]
    total_collectives_checked: int
    detail: str


class Exercise1SuiteReport(TypedDict):
    """JSON-serializable output of Exercise 1 reference suite."""

    scenarios: list[IncidentSummaryDict]


class StragglerScenarioDict(TypedDict):
    """JSON-serializable summary of one Exercise 2 trace scenario."""

    scenario: str
    num_steps: int
    num_ranks: int
    persistent_stragglers: list[int]
    transient_stragglers: list[int]
    victim_ranks: list[int]
    compute_inflation_ratio: float
    step_inflation_ratio: float
    mean_step_wall_ms: float
    mean_victim_wait_ms: float


class AmplificationPointDict(TypedDict):
    """JSON-serializable row of synchronous amplification scaling."""

    gpu_count: int
    per_gpu_slowdown_prob: float
    slowdown_factor: float
    step_hit_probability: float
    expected_step_multiplier: float
    effective_efficiency: float


class Exercise2SuiteReport(TypedDict):
    """JSON-serializable output of Exercise 2 reference suite."""

    scenarios: list[StragglerScenarioDict]
    amplification_curve: list[AmplificationPointDict]


def match_collective_entries(
    pg_name: str,
    seq_id: int,
    expected_ranks: Sequence[int],
    rank_entries: Mapping[int, FlightRecorderEntry],
    options: MatchOptions | None = None,
) -> CollectiveMatchReport:
    """Classify one (pg_name, seq_id) collective across its expected ranks."""
    raise NotImplementedError("Implement match_collective_entries in exercises.py")


def analyze_flight_recorder_dumps(
    pg_memberships: Mapping[str, Sequence[int]],
    dumps: Sequence[RankDump],
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> FlightRecorderAnalysis:
    """Align multi-rank Flight Recorder dumps and pinpoint the first incident."""
    raise NotImplementedError("Implement analyze_flight_recorder_dumps in exercises.py")


def detect_stragglers_from_step_traces(
    traces: Sequence[StepRankTrace],
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    persistent_ratio_threshold: float = DEFAULT_PERSISTENT_RATIO_THRESHOLD,
) -> StragglerDetectionReport:
    """Separate true compute stragglers from waiting victims and quantify inflation."""
    raise NotImplementedError(
        "Implement detect_stragglers_from_step_traces in exercises.py"
    )


def compute_straggler_amplification(
    gpu_counts: Sequence[int],
    per_gpu_slowdown_prob: float,
    slowdown_factor: float,
) -> tuple[AmplificationPoint, ...]:
    """Compute synchronous extreme-value slowdown scaling across cluster GPU counts."""
    raise NotImplementedError(
        "Implement compute_straggler_amplification in exercises.py"
    )


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Execute Exercise 1 reference scenarios and return a typed JSON report."""
    raise NotImplementedError("Implement run_exercise1_suite in exercises.py")


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Execute Exercise 2 reference scenarios and return a typed JSON report."""
    raise NotImplementedError("Implement run_exercise2_suite in exercises.py")
