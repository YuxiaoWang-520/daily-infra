"""Reference implementations for Section 12.02 CPU exercises.

Imports and re-exports the shared public schema from ``exercises.py`` to guarantee
100% ``isinstance`` compatibility and signature parity.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from exercises import (
    DEFAULT_PERSISTENT_RATIO_THRESHOLD,
    DEFAULT_TIMEOUT_MS,
    DEFAULT_Z_THRESHOLD,
    MAD_NORMAL_SCALE,
    MIN_RANKS_PER_STEP,
    MIN_RELATIVE_SCALE_FLOOR,
    UNEVEN_COLLECTIVES,
    VICTIM_WAIT_EXCESS_FRACTION,
    AmplificationPoint,
    AmplificationPointDict,
    CollectiveMatchReport,
    EntryState,
    Exercise1SuiteReport,
    Exercise2SuiteReport,
    FlightRecorderAnalysis,
    FlightRecorderEntry,
    HangClassification,
    IncidentSummaryDict,
    MatchOptions,
    MatchState,
    RankDump,
    RankStragglerSummary,
    StepRankTrace,
    StepSummary,
    StragglerDetectionReport,
    StragglerPattern,
    StragglerScenarioDict,
)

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

_T = TypeVar("_T")

_US_PER_MS = 1000.0
_MIN_RANKS_FOR_MAJORITY = 2
_MAX_PROBABILITY = 1.0
_MIN_SLOWDOWN_FACTOR = 1.0
_SCALE_MEDIAN_FLOOR = 1.0

# Reference scenario constants (8-rank textbook walkthroughs and 10-step traces).
_SCENARIO_NUM_RANKS = 8
_SCENARIO_CULPRIT_RANK = 5
_SCENARIO_BASE_SEQ = 41
_SCENARIO_INCIDENT_SEQ = 42
_SCENARIO_TENSOR_NUMEL = 4_194_304
_SCENARIO_ALT_NUMEL = 2_097_152
_SCENARIO_BASE_TIME_US = 10_000.0
_SCENARIO_BASE_RANK_STAGGER_US = 100.0
_SCENARIO_START_LAG_US = 50.0
_SCENARIO_BASE_DURATION_US = 4_200.0
_SCENARIO_INCIDENT_DURATION_US = 4_500.0
_SCENARIO_ARRIVALS_US: dict[int, float] = {
    0: 100_000.0,
    1: 102_000.0,
    2: 102_100.0,
    3: 102_200.0,
    4: 102_300.0,
    5: 180_000.0,
    6: 102_400.0,
    7: 102_500.0,
}
_SCENARIO_NUM_STEPS = 10
_SCENARIO_COMM_EXEC_MS = 15.0
_SCENARIO_BASE_COMPUTE_MS = 100.0
_SCENARIO_THROTTLE_COMPUTE_MS = 180.0
_SCENARIO_JITTER_MOD = 3
_SCENARIO_JITTER_STEP_MS = 0.5
_SCENARIO_TRANSIENT_OVERRIDES: dict[tuple[int, int], float] = {
    (2, 3): 190.0,
    (7, 6): 175.0,
}
_SCENARIO_GPU_COUNTS: tuple[int, ...] = (8, 64, 256, 1024, 4096, 16384)
_SCENARIO_SLOWDOWN_PROB = 0.002
_SCENARIO_SLOWDOWN_FACTOR = 2.0
_ROUND_RATIO_DIGITS = 6
_ROUND_MS_DIGITS = 4


@dataclass(frozen=True)
class _MatchContext:
    """Validated state bundle for matching a single (pg_name, seq_id) collective."""

    pg_name: str
    seq_id: int
    expected_sorted: tuple[int, ...]
    observed_sorted: tuple[int, ...]
    missing_for_pg: tuple[int, ...]
    rank_entries: Mapping[int, FlightRecorderEntry]
    timeout_ms: float


@dataclass(frozen=True)
class _CollectiveOutcome:
    """Classified hang result before first-reporter annotation."""

    classification: HangClassification
    match_state: MatchState
    culprit_ranks: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class _StepAggregates:
    """Accumulated per-step and per-rank metrics across a training trace window."""

    step_summaries: tuple[StepSummary, ...]
    straggler_counts: Mapping[int, int]
    victim_counts: Mapping[int, int]
    max_z_by_rank: Mapping[int, float]
    per_rank_traces: Mapping[int, Sequence[StepRankTrace]]
    victim_waits: tuple[float, ...]


# ---------------------------------------------------------------------------
# Strict runtime validation helpers
# ---------------------------------------------------------------------------


def _require_non_neg_int(value: int, name: str) -> int:
    """Validate that value is an integer >= 0 and not a bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_pos_int(value: int, name: str) -> int:
    """Validate that value is an integer >= 1 and not a bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_finite_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater: bool = False,
) -> float:
    """Validate finite real value (rejecting bool, NaN, Inf) with lower bound."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strictly_greater and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not strictly_greater and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_non_empty_str(value: str, name: str) -> str:
    """Validate non-empty string field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_unique_ranks(
    ranks: Sequence[int], name: str, *, allow_empty: bool = False
) -> tuple[int, ...]:
    """Validate non-negative unique rank IDs and return a sorted tuple."""
    if not allow_empty and not ranks:
        raise ValueError(f"{name} must not be empty")
    seen: set[int] = set()
    for rank in ranks:
        _require_non_neg_int(rank, f"{name} element")
        if rank in seen:
            raise ValueError(f"Duplicate rank {rank} in {name}")
        seen.add(rank)
    return tuple(sorted(seen))


def _validate_input_sizes(input_sizes: tuple[tuple[int, ...], ...]) -> None:
    """Validate nested tensor shape tuples."""
    if not isinstance(input_sizes, tuple) or not input_sizes:
        raise ValueError("input_sizes must be a non-empty tuple of shape tuples")
    for shape in input_sizes:
        if not isinstance(shape, tuple):
            raise ValueError(f"Each tensor shape must be a tuple, got {shape!r}")
        for dim in shape:
            _require_non_neg_int(dim, "tensor shape dimension")


def _validate_entry_timestamps(entry: FlightRecorderEntry) -> None:
    """Validate Flight Recorder timestamps against the lifecycle state invariant."""
    created = _require_finite_float(
        entry.time_created_us, "time_created_us", min_value=0.0
    )
    if entry.state == EntryState.SCHEDULED:
        if entry.time_started_us is not None or entry.time_completed_us is not None:
            raise ValueError("scheduled entry must have started/completed as None")
        return

    if entry.time_started_us is None:
        raise ValueError(f"{entry.state.value} entry requires time_started_us")
    started = _require_finite_float(
        entry.time_started_us, "time_started_us", min_value=created
    )
    if entry.state == EntryState.STARTED:
        if entry.time_completed_us is not None:
            raise ValueError("started entry must have time_completed_us as None")
        return

    if entry.time_completed_us is None:
        raise ValueError("completed entry requires time_completed_us")
    _require_finite_float(
        entry.time_completed_us, "time_completed_us", min_value=started
    )


def _validate_entry(entry: FlightRecorderEntry) -> None:
    """Validate all fields of a FlightRecorderEntry."""
    _require_non_neg_int(entry.record_id, "record_id")
    _require_non_empty_str(entry.pg_name, "pg_name")
    _require_non_neg_int(entry.seq_id, "seq_id")
    _require_non_empty_str(entry.collective, "collective")
    if not isinstance(entry.state, EntryState):
        raise ValueError(f"state must be an EntryState, got {entry.state!r}")
    _validate_input_sizes(entry.input_sizes)
    _validate_entry_timestamps(entry)


# ---------------------------------------------------------------------------
# Exercise 1: Flight Recorder Matcher & Hang Classifier
# ---------------------------------------------------------------------------


def _first_reporter_info(
    rank_entries: Mapping[int, FlightRecorderEntry],
    timeout_ms: float,
) -> tuple[int | None, float | None]:
    """Identify the incomplete rank that enqueues (time_created_us) first."""
    incomplete = [
        (entry.time_created_us, rank)
        for rank, entry in rank_entries.items()
        if entry.state != EntryState.COMPLETED
    ]
    if not incomplete:
        return None, None
    earliest_created_us, first_rank = min(incomplete)
    timeout_us = timeout_ms * _US_PER_MS
    deadline = earliest_created_us + timeout_us
    if not math.isfinite(deadline):
        raise ValueError(
            f"Computed first-reporter timeout overflows finite float: {deadline!r}"
        )
    return first_rank, deadline


def _strict_majority_outliers(
    values_by_rank: Mapping[int, _T],
) -> tuple[_T | None, tuple[int, ...]]:
    """Return (strict_majority_value, outlier_ranks), or (None, all_ranks) on a tie."""
    sorted_ranks = sorted(values_by_rank)
    counts = Counter(values_by_rank[r] for r in sorted_ranks)
    if len(counts) == 1:
        return next(iter(counts)), ()
    top_val, top_count = counts.most_common(1)[0]
    if top_count * 2 > len(sorted_ranks):
        outliers = tuple(r for r in sorted_ranks if values_by_rank[r] != top_val)
        return top_val, outliers
    return None, tuple(sorted_ranks)


def _majority_collective_mismatch(
    rank_entries: Mapping[int, FlightRecorderEntry],
) -> tuple[MatchState, tuple[int, ...], str] | None:
    """Detect collective type or input-shape divergence without lowest-rank bias."""
    if len(rank_entries) < _MIN_RANKS_FOR_MAJORITY:
        return None
    norm_colls = {r: e.collective.strip().lower() for r, e in rank_entries.items()}
    maj_coll, type_outliers = _strict_majority_outliers(norm_colls)
    if type_outliers:
        detail = (
            f"Expected '{maj_coll}', divergent ranks={list(type_outliers)}"
            if maj_coll is not None
            else (f"No strict majority on collective type (tie: {list(type_outliers)})")
        )
        return MatchState.COLLECTIVE_TYPE_MISMATCH, type_outliers, detail

    if maj_coll in UNEVEN_COLLECTIVES:
        return None

    sizes_by_rank = {r: e.input_sizes for r, e in rank_entries.items()}
    maj_sizes, size_outliers = _strict_majority_outliers(sizes_by_rank)
    if size_outliers:
        detail = (
            f"Expected sizes {maj_sizes}, divergent ranks={list(size_outliers)}"
            if maj_sizes is not None
            else f"No strict majority on input_sizes (tie across {list(size_outliers)})"
        )
        return MatchState.SIZE_OR_SYNTAX_MISMATCH, size_outliers, detail
    return None


def _classify_matched_states(
    expected_sorted: tuple[int, ...],
    rank_entries: Mapping[int, FlightRecorderEntry],
) -> _CollectiveOutcome:
    """Classify a collective where all ranks enqueued matching type and sizes."""
    states = {rank: rank_entries[rank].state for rank in expected_sorted}
    distinct = set(states.values())

    if distinct == {EntryState.COMPLETED}:
        return _CollectiveOutcome(
            HangClassification.HEALTHY_COMPLETED,
            MatchState.FULLY_MATCHED,
            (),
            "All expected ranks completed collective cleanly.",
        )

    match_state = (
        MatchState.FULLY_MATCHED
        if len(distinct) == 1
        else MatchState.COLLECTIVE_STATE_MISMATCH
    )
    scheduled = tuple(r for r in expected_sorted if states[r] == EntryState.SCHEDULED)
    if scheduled:
        return _CollectiveOutcome(
            HangClassification.PRIOR_KERNEL_STUCK_BEFORE_COMM,
            match_state,
            scheduled,
            (
                f"Ranks {list(scheduled)} enqueued collective on stream but never "
                "reached CUDA start event (prior compute kernel stalled)."
            ),
        )

    started = tuple(r for r in expected_sorted if states[r] == EntryState.STARTED)
    return _CollectiveOutcome(
        HangClassification.ALL_STARTED_FABRIC_HANG,
        match_state,
        started,
        (
            f"Ranks {list(started)} entered NCCL kernel (started) without completion "
            "(NVLink/RDMA transport stall or silent link drop)."
        ),
    )


def _validate_match_inputs(
    pg_name: str,
    seq_id: int,
    expected_ranks: Sequence[int],
    rank_entries: Mapping[int, FlightRecorderEntry],
    options: MatchOptions | None,
) -> _MatchContext:
    """Validate arguments for match_collective_entries and return a context bundle."""
    opts = MatchOptions() if options is None else options
    if not isinstance(opts, MatchOptions):
        raise ValueError(f"options must be a MatchOptions instance, got {opts!r}")
    _require_non_empty_str(pg_name, "pg_name")
    _require_non_neg_int(seq_id, "seq_id")
    timeout_ms = _require_finite_float(
        opts.timeout_ms, "timeout_ms", min_value=0.0, strictly_greater=True
    )
    expected_sorted = _validate_unique_ranks(expected_ranks, "expected_ranks")
    expected_set = set(expected_sorted)
    missing_all = set(
        _validate_unique_ranks(
            opts.missing_dump_ranks, "missing_dump_ranks", allow_empty=True
        )
    )
    for rank, entry in rank_entries.items():
        _require_non_neg_int(rank, "rank_entries key")
        if rank not in expected_set:
            raise ValueError(f"Unexpected rank {rank} not in expected_ranks")
        if rank in missing_all:
            raise ValueError(
                f"Rank {rank} present in both rank_entries and missing_dump_ranks"
            )
        _validate_entry(entry)
        if entry.pg_name != pg_name or entry.seq_id != seq_id:
            raise ValueError(
                f"Entry ({entry.pg_name}, {entry.seq_id}) != ({pg_name}, {seq_id})"
            )
    return _MatchContext(
        pg_name=pg_name,
        seq_id=seq_id,
        expected_sorted=expected_sorted,
        observed_sorted=tuple(sorted(rank_entries)),
        missing_for_pg=tuple(sorted(expected_set & missing_all)),
        rank_entries=rank_entries,
        timeout_ms=timeout_ms,
    )


def _determine_collective_outcome(ctx: _MatchContext) -> _CollectiveOutcome:
    """Evaluate proven mismatches and non-enqueuers before missing-dump fallback."""
    missing_note = (
        f" (missing dumps from ranks {list(ctx.missing_for_pg)})"
        if ctx.missing_for_pg
        else ""
    )
    mismatch = _majority_collective_mismatch(ctx.rank_entries)
    if mismatch is not None:
        m_state, culprits, detail = mismatch
        return _CollectiveOutcome(
            HangClassification.COLLECTIVE_OR_SIZE_MISMATCH,
            m_state,
            culprits,
            f"{detail}{missing_note}",
        )

    not_enqueued = tuple(
        sorted(
            set(ctx.expected_sorted)
            - set(ctx.observed_sorted)
            - set(ctx.missing_for_pg)
        )
    )
    if not_enqueued:
        return _CollectiveOutcome(
            HangClassification.RANK_NEVER_ENQUEUED,
            MatchState.COLLECTIVE_STATE_MISMATCH,
            not_enqueued,
            (
                f"Ranks {list(not_enqueued)} produced dump files but never enqueued "
                f"({ctx.pg_name}, seq_id={ctx.seq_id}){missing_note}."
            ),
        )

    if ctx.missing_for_pg:
        return _CollectiveOutcome(
            HangClassification.MISSING_RANK_DUMP,
            MatchState.UNDECIDED,
            ctx.missing_for_pg,
            f"Missing Flight Recorder dumps from ranks {list(ctx.missing_for_pg)}.",
        )
    return _classify_matched_states(ctx.expected_sorted, ctx.rank_entries)


def _build_match_report(
    ctx: _MatchContext, outcome: _CollectiveOutcome
) -> CollectiveMatchReport:
    """Assemble CollectiveMatchReport with first-reporter comparison."""
    if outcome.classification == HangClassification.HEALTHY_COMPLETED:
        first_rank, first_timeout = None, None
    else:
        first_rank, first_timeout = _first_reporter_info(
            ctx.rank_entries, ctx.timeout_ms
        )
    return CollectiveMatchReport(
        pg_name=ctx.pg_name,
        seq_id=ctx.seq_id,
        classification=outcome.classification,
        match_state=outcome.match_state,
        expected_ranks=ctx.expected_sorted,
        observed_ranks=ctx.observed_sorted,
        missing_dump_ranks=ctx.missing_for_pg,
        culprit_ranks=outcome.culprit_ranks,
        first_reporter_rank=first_rank,
        first_reporter_timeout_us=first_timeout,
        first_reporter_is_culprit=(
            first_rank is not None and first_rank in outcome.culprit_ranks
        ),
        detail=outcome.detail,
    )


def match_collective_entries(
    pg_name: str,
    seq_id: int,
    expected_ranks: Sequence[int],
    rank_entries: Mapping[int, FlightRecorderEntry],
    options: MatchOptions | None = None,
) -> CollectiveMatchReport:
    """Classify one (pg_name, seq_id) collective across its expected ranks."""
    ctx = _validate_match_inputs(pg_name, seq_id, expected_ranks, rank_entries, options)
    outcome = _determine_collective_outcome(ctx)
    return _build_match_report(ctx, outcome)


def _index_dumps(
    pg_map: Mapping[str, tuple[int, ...]],
    dumps: Sequence[RankDump],
) -> tuple[dict[tuple[str, int], dict[int, FlightRecorderEntry]], tuple[int, ...]]:
    """Validate dumps, detect missing ranks, and group entries by (pg_name, seq_id)."""
    all_expected = sorted({r for ranks in pg_map.values() for r in ranks})
    all_expected_set = set(all_expected)
    seen_ranks: set[int] = set()
    grouped: dict[tuple[str, int], dict[int, FlightRecorderEntry]] = {}

    for dump in dumps:
        _require_non_neg_int(dump.rank, "dump.rank")
        if dump.rank not in all_expected_set:
            raise ValueError(
                f"RankDump rank {dump.rank} does not belong to any process group"
            )
        if dump.rank in seen_ranks:
            raise ValueError(f"Duplicate RankDump for rank {dump.rank}")
        seen_ranks.add(dump.rank)
        seen_keys: set[tuple[str, int]] = set()
        for entry in dump.entries:
            _validate_entry(entry)
            if entry.pg_name not in pg_map:
                raise ValueError(f"Unknown process group {entry.pg_name!r} in dump")
            if dump.rank not in pg_map[entry.pg_name]:
                raise ValueError(
                    f"Rank {dump.rank} is not in process group {entry.pg_name!r}"
                )
            key = (entry.pg_name, entry.seq_id)
            if key in seen_keys:
                raise ValueError(f"Duplicate entry for rank {dump.rank} at {key!r}")
            seen_keys.add(key)
            grouped.setdefault(key, {})[dump.rank] = entry

    missing_dumps = tuple(r for r in all_expected if r not in seen_ranks)
    return grouped, missing_dumps


def _select_first_incident(
    reports: Sequence[CollectiveMatchReport],
) -> CollectiveMatchReport | None:
    """Prefer earliest incomplete/mismatched collective over historical missing rows."""
    non_healthy = [
        rep
        for rep in reports
        if rep.classification != HangClassification.HEALTHY_COMPLETED
    ]
    return next(
        (
            rep
            for rep in non_healthy
            if rep.first_reporter_rank is not None
            or rep.classification != HangClassification.MISSING_RANK_DUMP
        ),
        non_healthy[0] if non_healthy else None,
    )


def analyze_flight_recorder_dumps(
    pg_memberships: Mapping[str, Sequence[int]],
    dumps: Sequence[RankDump],
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> FlightRecorderAnalysis:
    """Align multi-rank Flight Recorder dumps and pinpoint the first incident."""
    if not pg_memberships:
        raise ValueError("pg_memberships must not be empty")
    if not dumps:
        raise ValueError("dumps must not be empty")
    valid_timeout = _require_finite_float(
        timeout_ms, "timeout_ms", min_value=0.0, strictly_greater=True
    )

    pg_map: dict[str, tuple[int, ...]] = {
        _require_non_empty_str(name, "pg_name"): _validate_unique_ranks(
            ranks, f"pg_memberships[{name!r}]"
        )
        for name, ranks in pg_memberships.items()
    }
    grouped, missing_dumps = _index_dumps(pg_map, dumps)
    opts = MatchOptions(missing_dump_ranks=missing_dumps, timeout_ms=valid_timeout)
    ordered_keys = sorted(grouped, key=lambda item: (item[1], item[0]))
    reports = tuple(
        match_collective_entries(
            pg_name=pg_name,
            seq_id=seq_id,
            expected_ranks=pg_map[pg_name],
            rank_entries=grouped[(pg_name, seq_id)],
            options=opts,
        )
        for pg_name, seq_id in ordered_keys
    )
    return FlightRecorderAnalysis(
        collective_reports=reports,
        first_incident=_select_first_incident(reports),
        missing_dump_ranks=missing_dumps,
        total_collectives_checked=len(reports),
    )


# ---------------------------------------------------------------------------
# Exercise 2: Straggler Detector & Synchronous Amplification Analyzer
# ---------------------------------------------------------------------------


def _validate_and_group_traces(
    traces: Sequence[StepRankTrace],
) -> tuple[dict[int, list[StepRankTrace]], tuple[int, ...]]:
    """Validate step traces and group by step with uniform rank coverage."""
    if not traces:
        raise ValueError("traces must not be empty")
    by_step: dict[int, list[StepRankTrace]] = {}
    seen_pairs: set[tuple[int, int]] = set()
    for item in traces:
        _require_non_neg_int(item.step, "step")
        _require_non_neg_int(item.rank, "rank")
        _require_finite_float(item.compute_ms, "compute_ms", min_value=0.0)
        _require_finite_float(item.comm_wait_ms, "comm_wait_ms", min_value=0.0)
        _require_finite_float(item.comm_exec_ms, "comm_exec_ms", min_value=0.0)
        pair = (item.step, item.rank)
        if pair in seen_pairs:
            raise ValueError(
                f"Duplicate StepRankTrace for step={item.step}, rank={item.rank}"
            )
        seen_pairs.add(pair)
        by_step.setdefault(item.step, []).append(item)

    ordered_steps = sorted(by_step)
    ref_ranks = tuple(sorted(t.rank for t in by_step[ordered_steps[0]]))
    if len(ref_ranks) < MIN_RANKS_PER_STEP:
        raise ValueError(
            f"Each step must include at least {MIN_RANKS_PER_STEP} ranks "
            "for MAD straggler detection"
        )
    for step in ordered_steps:
        step_ranks = tuple(sorted(t.rank for t in by_step[step]))
        if step_ranks != ref_ranks:
            raise ValueError(
                f"Step {step} rank set {step_ranks} does not match expected {ref_ranks}"
            )
        by_step[step].sort(key=lambda t: t.rank)
    return by_step, ref_ranks


def _analyze_one_step(
    step: int,
    step_traces: Sequence[StepRankTrace],
    z_threshold: float,
) -> tuple[StepSummary, dict[int, float]]:
    """Compute modified z-scores on compute_ms to isolate stragglers and victims."""
    computes = [t.compute_ms for t in step_traces]
    intrinsics = [t.intrinsic_ms for t in step_traces]
    med_compute = statistics.median(computes)
    mad = statistics.median(abs(val - med_compute) for val in computes)
    scale = max(
        mad / MAD_NORMAL_SCALE,
        MIN_RELATIVE_SCALE_FLOOR * max(med_compute, _SCALE_MEDIAN_FLOOR),
    )

    z_scores: dict[int, float] = {}
    stragglers: list[int] = []
    for t in step_traces:
        mod_z = (t.compute_ms - med_compute) / scale
        z_scores[t.rank] = mod_z
        if mod_z >= z_threshold:
            stragglers.append(t.rank)

    max_compute = max(computes)
    excess = max_compute - med_compute
    straggler_set = set(stragglers)
    victims = [
        t.rank
        for t in step_traces
        if stragglers
        and t.rank not in straggler_set
        and t.comm_wait_ms > 0.0
        and t.comm_wait_ms >= VICTIM_WAIT_EXCESS_FRACTION * excess
    ]
    summary = StepSummary(
        step=step,
        median_compute_ms=med_compute,
        max_compute_ms=max_compute,
        median_intrinsic_ms=statistics.median(intrinsics),
        max_intrinsic_ms=max(intrinsics),
        step_wall_ms=max(t.total_ms for t in step_traces),
        straggler_ranks=tuple(stragglers),
        victim_ranks=tuple(victims),
    )
    return summary, z_scores


def _classify_rank_pattern(
    straggler_steps: int,
    victim_wait_steps: int,
    straggler_rate: float,
    persistent_ratio_threshold: float,
) -> StragglerPattern:
    """Map per-rank step counts to its temporal straggler/victim pattern."""
    if straggler_steps > 0 and straggler_rate >= persistent_ratio_threshold:
        return StragglerPattern.PERSISTENT_STRAGGLER
    if straggler_steps > 0:
        return StragglerPattern.TRANSIENT_STRAGGLER
    if victim_wait_steps > 0:
        return StragglerPattern.VICTIM_WAIT_RANK
    return StragglerPattern.HEALTHY


def _collect_step_aggregates(
    by_step: Mapping[int, Sequence[StepRankTrace]],
    ref_ranks: tuple[int, ...],
    z_threshold: float,
) -> _StepAggregates:
    """Run per-step straggler detection and accumulate per-rank counters."""
    step_summaries: list[StepSummary] = []
    straggler_counts: dict[int, int] = {r: 0 for r in ref_ranks}
    victim_counts: dict[int, int] = {r: 0 for r in ref_ranks}
    max_z_by_rank: dict[int, float] = {r: float("-inf") for r in ref_ranks}
    per_rank_traces: dict[int, list[StepRankTrace]] = {r: [] for r in ref_ranks}
    victim_waits: list[float] = []

    for step in sorted(by_step):
        s_traces = by_step[step]
        summary, z_map = _analyze_one_step(step, s_traces, z_threshold)
        step_summaries.append(summary)
        victim_set = set(summary.victim_ranks)
        for r in summary.straggler_ranks:
            straggler_counts[r] += 1
        for r in summary.victim_ranks:
            victim_counts[r] += 1
        for t in s_traces:
            per_rank_traces[t.rank].append(t)
            max_z_by_rank[t.rank] = max(max_z_by_rank[t.rank], z_map[t.rank])
            if t.rank in victim_set:
                victim_waits.append(t.comm_wait_ms)
    return _StepAggregates(
        step_summaries=tuple(step_summaries),
        straggler_counts=straggler_counts,
        victim_counts=victim_counts,
        max_z_by_rank=max_z_by_rank,
        per_rank_traces=per_rank_traces,
        victim_waits=tuple(victim_waits),
    )


def _build_rank_summaries(
    ref_ranks: tuple[int, ...],
    agg: _StepAggregates,
    ratio_thresh: float,
) -> tuple[RankStragglerSummary, ...]:
    """Assemble per-rank straggler/victim summaries."""
    num_steps = len(agg.step_summaries)
    return tuple(
        RankStragglerSummary(
            rank=r,
            pattern=_classify_rank_pattern(
                agg.straggler_counts[r],
                agg.victim_counts[r],
                agg.straggler_counts[r] / num_steps,
                ratio_thresh,
            ),
            straggler_steps=agg.straggler_counts[r],
            victim_wait_steps=agg.victim_counts[r],
            straggler_rate=agg.straggler_counts[r] / num_steps,
            mean_compute_ms=statistics.fmean(
                t.compute_ms for t in agg.per_rank_traces[r]
            ),
            mean_comm_wait_ms=statistics.fmean(
                t.comm_wait_ms for t in agg.per_rank_traces[r]
            ),
            mean_comm_exec_ms=statistics.fmean(
                t.comm_exec_ms for t in agg.per_rank_traces[r]
            ),
            max_modified_z=agg.max_z_by_rank[r],
        )
        for r in ref_ranks
    )


def _build_detection_report(
    agg: _StepAggregates,
    rank_summaries: tuple[RankStragglerSummary, ...],
) -> StragglerDetectionReport:
    """Compute cluster-wide inflation ratios and build StragglerDetectionReport."""
    steps = agg.step_summaries
    mean_med_c = statistics.fmean(s.median_compute_ms for s in steps)
    mean_max_c = statistics.fmean(s.max_compute_ms for s in steps)
    mean_med_i = statistics.fmean(s.median_intrinsic_ms for s in steps)
    mean_max_i = statistics.fmean(s.max_intrinsic_ms for s in steps)
    return StragglerDetectionReport(
        num_steps=len(steps),
        num_ranks=len(rank_summaries),
        rank_summaries=rank_summaries,
        step_summaries=steps,
        persistent_stragglers=tuple(
            s.rank
            for s in rank_summaries
            if s.pattern == StragglerPattern.PERSISTENT_STRAGGLER
        ),
        transient_stragglers=tuple(
            s.rank
            for s in rank_summaries
            if s.pattern == StragglerPattern.TRANSIENT_STRAGGLER
        ),
        victim_ranks=tuple(
            s.rank
            for s in rank_summaries
            if s.pattern == StragglerPattern.VICTIM_WAIT_RANK
        ),
        compute_inflation_ratio=mean_max_c / mean_med_c if mean_med_c > 0.0 else 1.0,
        step_inflation_ratio=mean_max_i / mean_med_i if mean_med_i > 0.0 else 1.0,
        mean_step_wall_ms=statistics.fmean(s.step_wall_ms for s in steps),
        mean_victim_wait_ms=(
            statistics.fmean(agg.victim_waits) if agg.victim_waits else 0.0
        ),
    )


def detect_stragglers_from_step_traces(
    traces: Sequence[StepRankTrace],
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    persistent_ratio_threshold: float = DEFAULT_PERSISTENT_RATIO_THRESHOLD,
) -> StragglerDetectionReport:
    """Separate true compute stragglers from waiting victims and quantify inflation."""
    _require_finite_float(
        z_threshold, "z_threshold", min_value=0.0, strictly_greater=True
    )
    ratio_thresh = _require_finite_float(
        persistent_ratio_threshold,
        "persistent_ratio_threshold",
        min_value=0.0,
        strictly_greater=True,
    )
    if ratio_thresh > _MAX_PROBABILITY:
        raise ValueError(
            f"persistent_ratio_threshold must be <= 1.0, got {ratio_thresh}"
        )

    by_step, ref_ranks = _validate_and_group_traces(traces)
    agg = _collect_step_aggregates(by_step, ref_ranks, z_threshold)
    rank_summaries = _build_rank_summaries(ref_ranks, agg, ratio_thresh)
    return _build_detection_report(agg, rank_summaries)


def compute_straggler_amplification(
    gpu_counts: Sequence[int],
    per_gpu_slowdown_prob: float,
    slowdown_factor: float,
) -> tuple[AmplificationPoint, ...]:
    """Compute synchronous extreme-value slowdown scaling across cluster GPU counts."""
    if not gpu_counts:
        raise ValueError("gpu_counts must not be empty")
    prob = _require_finite_float(
        per_gpu_slowdown_prob, "per_gpu_slowdown_prob", min_value=0.0
    )
    if prob > _MAX_PROBABILITY:
        raise ValueError(f"per_gpu_slowdown_prob must be <= 1.0, got {prob}")
    factor = _require_finite_float(
        slowdown_factor, "slowdown_factor", min_value=_MIN_SLOWDOWN_FACTOR
    )

    points: list[AmplificationPoint] = []
    for n in gpu_counts:
        _require_pos_int(n, "gpu_count")
        if prob == 0.0:
            hit_prob = 0.0
        elif prob == _MAX_PROBABILITY:
            hit_prob = 1.0
        else:
            try:
                hit_prob = -math.expm1(n * math.log1p(-prob))
            except OverflowError:
                hit_prob = 1.0
        expected_mult = 1.0 + (factor - 1.0) * hit_prob
        points.append(
            AmplificationPoint(
                gpu_count=n,
                per_gpu_slowdown_prob=prob,
                slowdown_factor=factor,
                step_hit_probability=hit_prob,
                expected_step_multiplier=expected_mult,
                effective_efficiency=1.0 / expected_mult,
            )
        )
    return tuple(points)


# ---------------------------------------------------------------------------
# Reference Scenario Suites (exported by run_answers.py)
# ---------------------------------------------------------------------------


def _summarize_ex1(name: str, analysis: FlightRecorderAnalysis) -> IncidentSummaryDict:
    """Convert FlightRecorderAnalysis into a typed JSON summary dict."""
    target = analysis.first_incident or analysis.collective_reports[-1]
    return {
        "scenario": name,
        "classification": target.classification.value,
        "match_state": target.match_state.value,
        "culprit_ranks": list(target.culprit_ranks),
        "first_reporter_rank": target.first_reporter_rank,
        "first_reporter_timeout_us": target.first_reporter_timeout_us,
        "first_reporter_is_culprit": target.first_reporter_is_culprit,
        "missing_dump_ranks": list(analysis.missing_dump_ranks),
        "total_collectives_checked": analysis.total_collectives_checked,
        "detail": target.detail,
    }


def _build_base_completed(rank: int) -> FlightRecorderEntry:
    """Return healthy completed seq_id=41 entry shared across Exercise 1 scenarios."""
    base = _SCENARIO_BASE_TIME_US + rank * _SCENARIO_BASE_RANK_STAGGER_US
    return FlightRecorderEntry(
        record_id=_SCENARIO_BASE_SEQ,
        pg_name="dp_group",
        seq_id=_SCENARIO_BASE_SEQ,
        collective="all_reduce",
        input_sizes=((_SCENARIO_TENSOR_NUMEL,),),
        state=EntryState.COMPLETED,
        time_created_us=base,
        time_started_us=base + _SCENARIO_START_LAG_US,
        time_completed_us=base + _SCENARIO_BASE_DURATION_US,
    )


def _build_incident_entry(rank: int, mode: str) -> FlightRecorderEntry:
    """Build seq_id=42 entry for one rank under a canonical Exercise 1 scenario."""
    t0 = _SCENARIO_ARRIVALS_US[rank]
    is_culprit = rank == _SCENARIO_CULPRIT_RANK
    coll = "all_gather" if (mode == "mismatch" and is_culprit) else "all_reduce"
    numel = (
        _SCENARIO_ALT_NUMEL
        if (mode == "mismatch" and is_culprit)
        else _SCENARIO_TENSOR_NUMEL
    )
    if mode == "healthy":
        state, started, completed = (
            EntryState.COMPLETED,
            t0 + _SCENARIO_START_LAG_US,
            t0 + _SCENARIO_INCIDENT_DURATION_US,
        )
    elif mode == "scheduled" and is_culprit:
        state, started, completed = EntryState.SCHEDULED, None, None
    else:
        state, started, completed = (
            EntryState.STARTED,
            t0 + _SCENARIO_START_LAG_US,
            None,
        )
    return FlightRecorderEntry(
        record_id=_SCENARIO_INCIDENT_SEQ,
        pg_name="dp_group",
        seq_id=_SCENARIO_INCIDENT_SEQ,
        collective=coll,
        input_sizes=((numel,),),
        state=state,
        time_created_us=t0,
        time_started_us=started,
        time_completed_us=completed,
    )


def _scenario_dumps(mode: str) -> tuple[RankDump, ...]:
    """Construct 8-rank Flight Recorder dumps for a canonical hang archetype."""
    dumps: list[RankDump] = []
    for r in range(_SCENARIO_NUM_RANKS):
        if mode == "missing_dump" and r == _SCENARIO_CULPRIT_RANK:
            continue
        base = _build_base_completed(r)
        if mode == "never_enqueued" and r == _SCENARIO_CULPRIT_RANK:
            dumps.append(RankDump(r, (base,)))
            continue
        dumps.append(RankDump(r, (base, _build_incident_entry(r, mode))))
    return tuple(dumps)


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Execute all 6 canonical Flight Recorder hang/mismatch scenarios on 8 ranks."""
    pg = {"dp_group": tuple(range(_SCENARIO_NUM_RANKS))}
    cases = (
        ("healthy_completed", "healthy"),
        ("rank5_never_enqueued_first_reporter_rank0", "never_enqueued"),
        ("rank5_collective_and_size_mismatch", "mismatch"),
        ("rank5_prior_kernel_stuck_scheduled", "scheduled"),
        ("all_ranks_started_fabric_hang", "fabric"),
        ("rank5_missing_dump_process_dead", "missing_dump"),
    )
    return {
        "scenarios": [
            _summarize_ex1(
                name, analyze_flight_recorder_dumps(pg, _scenario_dumps(mode))
            )
            for name, mode in cases
        ]
    }


def _build_sync_step_traces(
    num_steps: int,
    num_ranks: int,
    slow_overrides: Mapping[tuple[int, int], float],
) -> tuple[StepRankTrace, ...]:
    """Generate deterministic synchronous step traces with exact barrier waits."""
    traces: list[StepRankTrace] = []
    for step in range(num_steps):
        computes = {
            rank: slow_overrides.get(
                (step, rank),
                _SCENARIO_BASE_COMPUTE_MS
                + ((step + rank) % _SCENARIO_JITTER_MOD) * _SCENARIO_JITTER_STEP_MS,
            )
            for rank in range(num_ranks)
        }
        barrier_ms = max(computes.values())
        for rank in range(num_ranks):
            traces.append(
                StepRankTrace(
                    step=step,
                    rank=rank,
                    compute_ms=computes[rank],
                    comm_wait_ms=round(
                        barrier_ms - computes[rank], _ROUND_RATIO_DIGITS
                    ),
                    comm_exec_ms=_SCENARIO_COMM_EXEC_MS,
                )
            )
    return tuple(traces)


def _summarize_ex2(
    name: str, report: StragglerDetectionReport
) -> StragglerScenarioDict:
    """Convert StragglerDetectionReport into a typed JSON summary dict."""
    return {
        "scenario": name,
        "num_steps": report.num_steps,
        "num_ranks": report.num_ranks,
        "persistent_stragglers": list(report.persistent_stragglers),
        "transient_stragglers": list(report.transient_stragglers),
        "victim_ranks": list(report.victim_ranks),
        "compute_inflation_ratio": round(
            report.compute_inflation_ratio, _ROUND_RATIO_DIGITS
        ),
        "step_inflation_ratio": round(report.step_inflation_ratio, _ROUND_RATIO_DIGITS),
        "mean_step_wall_ms": round(report.mean_step_wall_ms, _ROUND_MS_DIGITS),
        "mean_victim_wait_ms": round(report.mean_victim_wait_ms, _ROUND_MS_DIGITS),
    }


def _serialize_amp_point(pt: AmplificationPoint) -> AmplificationPointDict:
    """Convert AmplificationPoint into a rounded JSON-ready TypedDict."""
    return {
        "gpu_count": pt.gpu_count,
        "per_gpu_slowdown_prob": pt.per_gpu_slowdown_prob,
        "slowdown_factor": pt.slowdown_factor,
        "step_hit_probability": round(pt.step_hit_probability, _ROUND_RATIO_DIGITS),
        "expected_step_multiplier": round(
            pt.expected_step_multiplier, _ROUND_RATIO_DIGITS
        ),
        "effective_efficiency": round(pt.effective_efficiency, _ROUND_RATIO_DIGITS),
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Execute persistent/transient straggler detection and amplification scaling."""
    persistent_overrides = {
        (step, _SCENARIO_CULPRIT_RANK): _SCENARIO_THROTTLE_COMPUTE_MS
        for step in range(_SCENARIO_NUM_STEPS)
    }
    cases: tuple[tuple[str, Mapping[tuple[int, int], float]], ...] = (
        ("persistent_thermal_throttle_rank5", persistent_overrides),
        ("transient_gc_and_os_jitter", _SCENARIO_TRANSIENT_OVERRIDES),
        ("healthy_balanced_cluster", {}),
    )
    scenarios = [
        _summarize_ex2(
            name,
            detect_stragglers_from_step_traces(
                _build_sync_step_traces(
                    _SCENARIO_NUM_STEPS, _SCENARIO_NUM_RANKS, overrides
                )
            ),
        )
        for name, overrides in cases
    ]
    curve = compute_straggler_amplification(
        gpu_counts=_SCENARIO_GPU_COUNTS,
        per_gpu_slowdown_prob=_SCENARIO_SLOWDOWN_PROB,
        slowdown_factor=_SCENARIO_SLOWDOWN_FACTOR,
    )
    return {
        "scenarios": scenarios,
        "amplification_curve": [_serialize_amp_point(pt) for pt in curve],
    }
