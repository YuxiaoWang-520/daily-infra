"""Unit tests for Section 12.02 CPU exercises, validation, parity, and atomic CLI."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import answers
import exercises
import run_answers
from answers import (
    DEFAULT_TIMEOUT_MS,
    EntryState,
    FlightRecorderEntry,
    HangClassification,
    MatchOptions,
    MatchState,
    RankDump,
    StepRankTrace,
    StragglerPattern,
    analyze_flight_recorder_dumps,
    compute_straggler_amplification,
    detect_stragglers_from_step_traces,
    match_collective_entries,
    run_exercise1_suite,
    run_exercise2_suite,
)

_CODE_DIR = Path(__file__).resolve().parent


def _started(
    *,
    pg_name: str = "dp_group",
    seq_id: int = 42,
    collective: str = "all_reduce",
    size: int = 1024,
    created: float = 100_000.0,
) -> FlightRecorderEntry:
    """Construct a STARTED FlightRecorderEntry with concise arguments."""
    return FlightRecorderEntry(
        record_id=seq_id,
        pg_name=pg_name,
        seq_id=seq_id,
        collective=collective,
        input_sizes=((size,),),
        state=EntryState.STARTED,
        time_created_us=created,
        time_started_us=created + 50.0,
        time_completed_us=None,
    )


def _completed(
    *,
    pg_name: str = "dp_group",
    seq_id: int = 42,
    collective: str = "all_reduce",
    size: int = 1024,
    created: float = 100_000.0,
) -> FlightRecorderEntry:
    """Construct a COMPLETED FlightRecorderEntry with concise arguments."""
    return FlightRecorderEntry(
        record_id=seq_id,
        pg_name=pg_name,
        seq_id=seq_id,
        collective=collective,
        input_sizes=((size,),),
        state=EntryState.COMPLETED,
        time_created_us=created,
        time_started_us=created + 50.0,
        time_completed_us=created + 4_500.0,
    )


def _scheduled(
    *,
    pg_name: str = "dp_group",
    seq_id: int = 42,
    created: float = 100_000.0,
) -> FlightRecorderEntry:
    """Construct a SCHEDULED FlightRecorderEntry with concise arguments."""
    return FlightRecorderEntry(
        record_id=seq_id,
        pg_name=pg_name,
        seq_id=seq_id,
        collective="all_reduce",
        input_sizes=((1024,),),
        state=EntryState.SCHEDULED,
        time_created_us=created,
        time_started_us=None,
        time_completed_us=None,
    )


class TestExercise1FlightRecorder(unittest.TestCase):
    """Tests for Flight Recorder collective matching and hang triage."""

    def test_healthy_completed_and_case_insensitive_collective(self) -> None:
        """All ranks completed cleanly (even with mixed case/whitespace collective)."""
        entries = {
            0: _completed(collective="All_Reduce", created=100_000.0),
            1: _completed(collective=" all_reduce ", created=100_100.0),
            2: _completed(collective="ALL_REDUCE", created=100_200.0),
        }
        rep = match_collective_entries("dp_group", 42, range(3), entries)
        self.assertEqual(rep.classification, HangClassification.HEALTHY_COMPLETED)
        self.assertEqual(rep.match_state, MatchState.FULLY_MATCHED)
        self.assertEqual(rep.culprit_ranks, ())
        self.assertIsNone(rep.first_reporter_rank)
        self.assertFalse(rep.first_reporter_is_culprit)

    def test_rank_never_enqueued_and_created_time_tie(self) -> None:
        """Fastest arriving rank reports first; equal time_created_us breaks by rank."""
        entries = {
            0: _started(created=102_000.0),
            1: _started(created=100_000.0),
            2: _started(created=100_000.0),
        }
        rep = match_collective_entries("dp_group", 42, range(4), entries)
        self.assertEqual(rep.classification, HangClassification.RANK_NEVER_ENQUEUED)
        self.assertEqual(rep.culprit_ranks, (3,))
        self.assertEqual(rep.first_reporter_rank, 1)
        self.assertAlmostEqual(
            rep.first_reporter_timeout_us or 0.0,
            100_000.0 + DEFAULT_TIMEOUT_MS * 1000.0,
        )
        self.assertFalse(rep.first_reporter_is_culprit)

    def test_strict_majority_isolates_lowest_rank_and_flags_ties(self) -> None:
        """Strict majority isolates Rank 0; 1v1 and 2v2 ties implicate all ranks."""
        strict_entries = {
            0: _started(collective="all_gather", created=100_000.0),
            1: _started(created=101_000.0),
            2: _started(created=101_500.0),
            3: _started(created=102_000.0),
        }
        rep_strict = match_collective_entries("dp_group", 42, range(4), strict_entries)
        self.assertEqual(
            rep_strict.classification, HangClassification.COLLECTIVE_OR_SIZE_MISMATCH
        )
        self.assertEqual(rep_strict.match_state, MatchState.COLLECTIVE_TYPE_MISMATCH)
        self.assertEqual(rep_strict.culprit_ranks, (0,))

        rep_two = match_collective_entries(
            "dp_group",
            42,
            (0, 1),
            {
                0: _started(collective="all_reduce"),
                1: _started(collective="all_gather"),
            },
        )
        self.assertEqual(rep_two.culprit_ranks, (0, 1))
        self.assertIn("No strict majority", rep_two.detail)

        rep_four = match_collective_entries(
            "dp_group",
            42,
            range(4),
            {
                0: _started(size=1024),
                1: _started(size=1024),
                2: _started(size=2048),
                3: _started(size=2048),
            },
        )
        self.assertEqual(rep_four.match_state, MatchState.SIZE_OR_SYNTAX_MISMATCH)
        self.assertEqual(rep_four.culprit_ranks, (0, 1, 2, 3))
        self.assertIn("No strict majority", rep_four.detail)

    def test_uneven_all_to_all_allows_different_input_sizes(self) -> None:
        """Uneven all_to_all across ranks is not falsely flagged as size mismatch."""
        entries = {
            0: _completed(pg_name="ep_group", collective="all_to_all_single", size=512),
            1: _completed(
                pg_name="ep_group", collective="all_to_all_single", size=1536
            ),
        }
        rep = match_collective_entries("ep_group", 42, (0, 1), entries)
        self.assertEqual(rep.classification, HangClassification.HEALTHY_COMPLETED)
        self.assertEqual(rep.match_state, MatchState.FULLY_MATCHED)

    def test_all_scheduled_and_mixed_started_completed(self) -> None:
        """Handle all-SCHEDULED prior-kernel hang and mixed STARTED+COMPLETED hang."""
        all_sched = {r: _scheduled(created=100.0 + r) for r in range(3)}
        rep_sched = match_collective_entries("dp_group", 42, range(3), all_sched)
        self.assertEqual(
            rep_sched.classification, HangClassification.PRIOR_KERNEL_STUCK_BEFORE_COMM
        )
        self.assertEqual(rep_sched.match_state, MatchState.FULLY_MATCHED)
        self.assertEqual(rep_sched.culprit_ranks, (0, 1, 2))

        mixed = {
            0: _completed(created=100.0),
            1: _started(created=105.0),
            2: _started(created=102.0),
        }
        rep_mix = match_collective_entries("dp_group", 42, range(3), mixed)
        self.assertEqual(
            rep_mix.classification, HangClassification.ALL_STARTED_FABRIC_HANG
        )
        self.assertEqual(rep_mix.match_state, MatchState.COLLECTIVE_STATE_MISMATCH)
        self.assertEqual(rep_mix.culprit_ranks, (1, 2))
        self.assertEqual(rep_mix.first_reporter_rank, 2)

    def test_pure_missing_dump_in_multi_pg_analysis(self) -> None:
        """All surviving ranks match on ("dp", 2) so missing Rank 2 yields MISSING."""
        pure_dumps = (
            RankDump(
                0,
                (
                    _completed(pg_name="tp", seq_id=1, created=10.0),
                    _started(pg_name="dp", seq_id=2, created=50.0),
                ),
            ),
            RankDump(
                1,
                (
                    _completed(pg_name="tp", seq_id=1, created=12.0),
                    _started(pg_name="dp", seq_id=2, created=52.0),
                ),
            ),
        )
        analysis = analyze_flight_recorder_dumps(
            {"tp": (0, 1), "dp": (0, 1, 2)}, pure_dumps
        )
        self.assertEqual(analysis.missing_dump_ranks, (2,))
        inc = analysis.first_incident
        self.assertIsNotNone(inc)
        if inc is not None:
            self.assertEqual(inc.classification, HangClassification.MISSING_RANK_DUMP)
            self.assertEqual(inc.culprit_ranks, (2,))

    def test_partial_group_proven_faults_beat_missing_dump(self) -> None:
        """Observed mismatch and confirmed non-enqueuer precede MISSING_RANK_DUMP."""
        opts = MatchOptions(missing_dump_ranks=(3,))
        partial_mismatch = match_collective_entries(
            "dp_group",
            42,
            range(4),
            {
                0: _started(),
                1: _started(),
                2: _started(collective="all_gather"),
            },
            options=opts,
        )
        self.assertEqual(
            partial_mismatch.classification,
            HangClassification.COLLECTIVE_OR_SIZE_MISMATCH,
        )
        self.assertEqual(partial_mismatch.culprit_ranks, (2,))
        self.assertEqual(partial_mismatch.missing_dump_ranks, (3,))

        partial_missing_enq = match_collective_entries(
            "dp_group",
            42,
            range(4),
            {0: _started(), 2: _started()},
            options=opts,
        )
        self.assertEqual(
            partial_missing_enq.classification, HangClassification.RANK_NEVER_ENQUEUED
        )
        self.assertEqual(partial_missing_enq.culprit_ranks, (1,))
        self.assertEqual(partial_missing_enq.missing_dump_ranks, (3,))

    def test_exercise1_suite_covers_all_six_classifications(self) -> None:
        """Reference Exercise 1 suite exercises all 6 HangClassification variants."""
        suite = run_exercise1_suite()
        classes = {row["classification"] for row in suite["scenarios"]}
        self.assertEqual(classes, {c.value for c in HangClassification})
        missing_row = next(
            row
            for row in suite["scenarios"]
            if row["scenario"] == "rank5_missing_dump_process_dead"
        )
        self.assertEqual(missing_row["first_reporter_rank"], 0)
        self.assertEqual(missing_row["culprit_ranks"], [5])
        self.assertFalse(missing_row["first_reporter_is_culprit"])


class TestExercise2Stragglers(unittest.TestCase):
    """Tests for straggler detection, victim separation, and extreme-value scaling."""

    def test_persistent_straggler_separates_victims(self) -> None:
        """Rank 5 thermal throttle is isolated while 7 waiting peers become victims."""
        traces = [
            StepRankTrace(
                step,
                rank,
                180.0 if rank == 5 else 100.0,
                0.0 if rank == 5 else 80.0,
                15.0,
            )
            for step in range(8)
            for rank in range(8)
        ]
        rep = detect_stragglers_from_step_traces(traces)
        self.assertEqual(rep.persistent_stragglers, (5,))
        self.assertEqual(rep.transient_stragglers, ())
        self.assertEqual(rep.victim_ranks, (0, 1, 2, 3, 4, 6, 7))
        self.assertEqual(
            rep.rank_summaries[5].pattern, StragglerPattern.PERSISTENT_STRAGGLER
        )
        self.assertEqual(
            rep.rank_summaries[0].pattern, StragglerPattern.VICTIM_WAIT_RANK
        )
        self.assertAlmostEqual(rep.compute_inflation_ratio, 1.8, places=6)
        self.assertAlmostEqual(rep.step_inflation_ratio, 195.0 / 115.0, places=6)
        self.assertAlmostEqual(rep.mean_victim_wait_ms, 80.0, places=6)

    def test_transient_straggler_and_healthy_cluster(self) -> None:
        """One-off spikes classify as transient; tight jitter stays healthy."""
        traces = [
            StepRankTrace(
                step,
                rank,
                185.0 if (step == 3 and rank == 2) else 100.0 + (rank % 2) * 0.2,
                (185.0 if step == 3 else 100.2)
                - (185.0 if (step == 3 and rank == 2) else 100.0 + (rank % 2) * 0.2),
                10.0,
            )
            for step in range(10)
            for rank in range(8)
        ]
        rep = detect_stragglers_from_step_traces(traces)
        self.assertEqual(rep.persistent_stragglers, ())
        self.assertEqual(rep.transient_stragglers, (2,))
        self.assertIn(0, rep.victim_ranks)

        healthy = [
            StepRankTrace(
                step, rank, 100.0 + (rank % 3) * 0.2, 0.4 - (rank % 3) * 0.2, 10.0
            )
            for step in range(5)
            for rank in range(8)
        ]
        rep_ok = detect_stragglers_from_step_traces(healthy)
        self.assertEqual(rep_ok.persistent_stragglers, ())
        self.assertEqual(rep_ok.transient_stragglers, ())
        self.assertEqual(rep_ok.victim_ranks, ())

    def test_amplification_accuracy_zero_sign_tiny_p_and_huge_n(self) -> None:
        """Verify 1024-GPU math, +0.0 sign, tiny-p precision, and huge-N saturation."""
        pts = compute_straggler_amplification((1, 1024, 16384), 0.002, 2.0)
        self.assertAlmostEqual(pts[0].step_hit_probability, 0.002, places=9)
        expected_1024 = 1.0 - (0.998**1024)
        self.assertAlmostEqual(pts[1].step_hit_probability, expected_1024, places=9)
        self.assertGreater(pts[2].step_hit_probability, 0.999999)

        zero_pt = compute_straggler_amplification((1024,), 0.0, 2.0)[0]
        self.assertEqual(zero_pt.step_hit_probability, 0.0)
        self.assertEqual(math.copysign(1.0, zero_pt.step_hit_probability), 1.0)

        tiny_pt = compute_straggler_amplification((10**6,), 1e-17, 2.0)[0]
        self.assertAlmostEqual(tiny_pt.step_hit_probability, 1e-11, places=18)

        huge_pt = compute_straggler_amplification((10**400,), 0.002, 2.0)[0]
        self.assertEqual(huge_pt.step_hit_probability, 1.0)
        self.assertEqual(huge_pt.expected_step_multiplier, 2.0)

        one_pt = compute_straggler_amplification((8,), 1.0, 2.5)[0]
        self.assertEqual(one_pt.expected_step_multiplier, 2.5)

    def test_exercise2_suite_runs(self) -> None:
        """Reference Exercise 2 suite returns 3 trace scenarios and 6 scaling points."""
        suite = run_exercise2_suite()
        self.assertEqual(len(suite["scenarios"]), 3)
        self.assertEqual(len(suite["amplification_curve"]), 6)


class TestValidationParityAndAtomicCLI(unittest.TestCase):
    """Runtime validation, shared-type interop, and TOCTOU-free CLI tests."""

    def test_rejects_bad_ex1_entries(self) -> None:
        """Reject duplicate ranks, bad timestamps, overlap, and timeout overflow."""
        with self.assertRaises(ValueError):
            match_collective_entries("dp", 1, (0, 0), {})
        with self.assertRaises(ValueError):
            match_collective_entries(
                "dp",
                1,
                (0, 1),
                {0: _started(pg_name="dp", seq_id=1)},
                options=MatchOptions(missing_dump_ranks=(0,)),
            )
        bad_sched = dataclasses.replace(
            _scheduled(pg_name="dp", seq_id=1), time_started_us=100_050.0
        )
        with self.assertRaises(ValueError):
            match_collective_entries("dp", 1, (0, 1), {0: bad_sched})
        bad_comp = dataclasses.replace(
            _completed(pg_name="dp", seq_id=1), time_completed_us=100_010.0
        )
        with self.assertRaises(ValueError):
            match_collective_entries("dp", 1, (0, 1), {0: bad_comp})
        with self.assertRaises(ValueError):
            match_collective_entries(
                "dp",
                1,
                (0, 1),
                {0: _started(pg_name="dp", seq_id=1)},
                options=MatchOptions(timeout_ms=1e308),
            )

    def test_rejects_bad_ex1_dumps(self) -> None:
        """Reject unknown rank dumps, duplicate RankDumps, and duplicate seq entries."""
        with self.assertRaises(ValueError):
            analyze_flight_recorder_dumps({"dp": (0, 1)}, (RankDump(99, ()),))
        with self.assertRaises(ValueError):
            analyze_flight_recorder_dumps(
                {"dp": (0, 1)}, (RankDump(0, ()), RankDump(0, ()))
            )
        e = _started(pg_name="dp", seq_id=1)
        with self.assertRaises(ValueError):
            analyze_flight_recorder_dumps({"dp": (0, 1)}, (RankDump(0, (e, e)),))

    def test_rejects_bad_ex2_inputs_and_under_3_ranks(self) -> None:
        """Reject <3 ranks, mismatched step ranks, invalid thresholds/probs/NaNs."""
        two_ranks = (
            StepRankTrace(0, 0, 100.0, 0.0, 10.0),
            StepRankTrace(0, 1, 100.0, 0.0, 10.0),
        )
        with self.assertRaises(ValueError):
            detect_stragglers_from_step_traces(two_ranks)
        mismatched = (
            StepRankTrace(0, 0, 100.0, 0.0, 10.0),
            StepRankTrace(0, 1, 100.0, 0.0, 10.0),
            StepRankTrace(0, 2, 100.0, 0.0, 10.0),
            StepRankTrace(1, 0, 100.0, 0.0, 10.0),
            StepRankTrace(1, 1, 100.0, 0.0, 10.0),
            StepRankTrace(1, 3, 100.0, 0.0, 10.0),
        )
        with self.assertRaises(ValueError):
            detect_stragglers_from_step_traces(mismatched)
        valid_three = mismatched[:3]
        with self.assertRaises(ValueError):
            detect_stragglers_from_step_traces(valid_three, z_threshold=0.0)
        with self.assertRaises(ValueError):
            detect_stragglers_from_step_traces(
                valid_three, persistent_ratio_threshold=1.5
            )
        for bad_args in (
            ((True,), 0.002, 2.0),
            ((8,), math.nan, 2.0),
            ((8,), 1.2, 2.0),
            ((8,), 0.01, 0.9),
            ((8,), 0.01, math.inf),
            ((), 0.01, 2.0),
        ):
            with self.assertRaises(ValueError):
                compute_straggler_amplification(*bad_args)

    def test_exercises_answers_shared_types_and_interop(self) -> None:
        """Verify shared runtime types (assertIs) and direct cross-module calls."""
        shared_types = (
            "EntryState",
            "MatchState",
            "HangClassification",
            "StragglerPattern",
            "FlightRecorderEntry",
            "RankDump",
            "MatchOptions",
            "CollectiveMatchReport",
            "FlightRecorderAnalysis",
            "StepRankTrace",
            "RankStragglerSummary",
            "StepSummary",
            "StragglerDetectionReport",
            "AmplificationPoint",
        )
        for name in shared_types:
            self.assertIs(getattr(exercises, name), getattr(answers, name))

        ex_entry = exercises.FlightRecorderEntry(
            record_id=1,
            pg_name="dp",
            seq_id=1,
            collective="all_reduce",
            input_sizes=((64,),),
            state=exercises.EntryState.COMPLETED,
            time_created_us=1.0,
            time_started_us=2.0,
            time_completed_us=3.0,
        )
        rep = answers.match_collective_entries("dp", 1, (0,), {0: ex_entry})
        self.assertIsInstance(rep, exercises.CollectiveMatchReport)

    def test_exercises_signatures_and_not_implemented_stubs(self) -> None:
        """Verify 100% signature parity and NotImplementedError on all 6 stubs."""
        func_names = (
            "match_collective_entries",
            "analyze_flight_recorder_dumps",
            "detect_stragglers_from_step_traces",
            "compute_straggler_amplification",
            "run_exercise1_suite",
            "run_exercise2_suite",
        )
        for name in func_names:
            self.assertEqual(
                inspect.signature(getattr(exercises, name)),
                inspect.signature(getattr(answers, name)),
            )

        e = _completed(pg_name="dp", seq_id=1)
        with self.assertRaises(NotImplementedError):
            exercises.match_collective_entries("dp", 1, (0,), {0: e})
        with self.assertRaises(NotImplementedError):
            exercises.analyze_flight_recorder_dumps({"dp": (0,)}, (RankDump(0, (e,)),))
        with self.assertRaises(NotImplementedError):
            exercises.detect_stragglers_from_step_traces(())
        with self.assertRaises(NotImplementedError):
            exercises.compute_straggler_amplification((8,), 0.002, 2.0)
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise1_suite()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise2_suite()

    def test_run_answers_atomic_publish_and_security_guards(self) -> None:
        """Verify dir_fd publish, zero .tmp leftovers, and unsafe path rejections."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_dir = base / "nested" / "cpu_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_answers.main(["--output-dir", str(out_dir)])
            self.assertIn("results.json", buf.getvalue())
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual(list(out_dir.glob("*.tmp.*")), [])
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["exercise1"]["scenarios"]), 6)

            for bad in ("", "   ", "a\x00b", str(out_dir), str(out_dir / ".." / "x")):
                with self.assertRaises(SystemExit):
                    run_answers.main(["--output-dir", bad])

            reg_file = base / "not_a_dir"
            reg_file.write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(reg_file)])

            real_dir = base / "real_dir"
            real_dir.mkdir()
            link_anc = base / "link_anc"
            os.symlink(real_dir, link_anc)
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(link_anc / "child")])

            dangling_dir = base / "dangling_dir"
            dangling_dir.mkdir()
            os.symlink(base / "nonexistent_target", dangling_dir / "results.json")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(dangling_dir)])

    def test_run_answers_subprocess_and_tmp_root(self) -> None:
        """Verify CLI via subprocess including Darwin system symlink ancestors."""
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        darwin_tmp = Path(os.sep, "tmp") if sys.platform == "darwin" else None
        tmp_dir = str(darwin_tmp) if (darwin_tmp and darwin_tmp.is_dir()) else None
        with tempfile.TemporaryDirectory(dir=tmp_dir, prefix="sec1202_sub_") as tmp:
            out_dir = Path(tmp) / "sub_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_CODE_DIR / "run_answers.py"),
                    "--output-dir",
                    str(out_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((out_dir / "results.json").is_file())


if __name__ == "__main__":
    unittest.main()
