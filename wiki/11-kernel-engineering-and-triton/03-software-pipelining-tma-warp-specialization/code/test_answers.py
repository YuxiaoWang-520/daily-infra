"""Unit tests for Section 11.03 exercises, reference answers, and CLI exporter."""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import json
import math
import operator
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

import answers
import exercises

CODE_DIR = Path(__file__).resolve().parent


def _call_invalid(fn: Callable[..., object], *args: object, **kwargs: object) -> object:
    """Invoke a callable with intentionally invalid runtime argument types."""
    return fn(*args, **kwargs)


def _run_cli(
    output_dir: str, *, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Invoke run_answers.py with PYTHONDONTWRITEBYTECODE=1."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(CODE_DIR / "run_answers.py"), "--output-dir", output_dir],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestParityAndStubs(unittest.TestCase):
    """Ensure shared types, signature parity, and NotImplementedError stubs."""

    SHARED_SYMBOLS = (
        "PipelineConfig",
        "RingStepTrace",
        "PipelineSimulationResult",
        "StrategyComparisonRow",
        "GpuArchitectureSpec",
        "WarpSpecResourceConfig",
        "ResourceCheckResult",
        "PipelineWorkloadSpec",
        "PipelineSearchSpace",
        "CandidateEvaluation",
        "PipelineRecommendationResult",
        "HOPPER_H100_SPEC",
        "AMPERE_A100_SPEC",
        "DEFAULT_SEARCH_SPACE",
        "TMA_ISSUE_OVERHEAD_CYCLES",
        "TMA_BARRIER_OVERHEAD_CYCLES",
        "TMA_SETUP_OVERHEAD_CYCLES",
        "CPASYNC_ISSUE_OVERHEAD_CYCLES",
        "CPASYNC_BARRIER_OVERHEAD_CYCLES",
        "CPASYNC_SETUP_OVERHEAD_CYCLES",
    )

    PUBLIC_FUNCTIONS = (
        "simulate_software_pipeline",
        "compare_pipeline_strategies",
        "check_warp_spec_resources",
        "recommend_pipeline_config",
        "run_exercise1_suite",
        "run_exercise2_suite",
    )

    def test_shared_types_and_constants_are_identical_objects(self) -> None:
        for sym in self.SHARED_SYMBOLS:
            self.assertIs(
                getattr(exercises, sym),
                getattr(answers, sym),
                f"Expected answers.{sym} to re-export exercises.{sym}",
            )

    def test_function_signatures_match(self) -> None:
        def normalize_default(val: object) -> object:
            if dataclasses.is_dataclass(val) and not isinstance(val, type):
                return (type(val).__name__, dataclasses.asdict(val))
            return val

        for fn_name in self.PUBLIC_FUNCTIONS:
            ex_sig = inspect.signature(getattr(exercises, fn_name))
            ans_sig = inspect.signature(getattr(answers, fn_name))
            ex_params = [
                (p.name, p.kind, p.annotation, normalize_default(p.default))
                for p in ex_sig.parameters.values()
            ]
            ans_params = [
                (p.name, p.kind, p.annotation, normalize_default(p.default))
                for p in ans_sig.parameters.values()
            ]
            self.assertEqual(ex_params, ans_params, f"Params mismatch for {fn_name}")
            self.assertEqual(
                ex_sig.return_annotation,
                ans_sig.return_annotation,
                f"Return mismatch for {fn_name}",
            )

    def test_exercise_stubs_raise_not_implemented(self) -> None:
        cfg = exercises.PipelineConfig(
            num_stages=1, num_k_tiles=2, load_cycles=100, compute_cycles=50
        )
        res_cfg = exercises.WarpSpecResourceConfig(
            num_stages=1,
            stage_bytes=1024,
            epilogue_bytes=0,
            producer_warps=0,
            consumer_warps=4,
            prod_regs=0,
            cons_regs=128,
        )
        workload = exercises.PipelineWorkloadSpec(
            tile_m=64,
            tile_n=64,
            tile_k=32,
            element_bytes=2,
            epilogue_bytes=0,
            num_k_tiles=2,
            compute_cycles=100,
            min_consumer_regs_for_no_spill=64,
        )
        with self.assertRaises(NotImplementedError):
            exercises.simulate_software_pipeline(cfg)
        with self.assertRaises(NotImplementedError):
            exercises.compare_pipeline_strategies([("s1", cfg)])
        with self.assertRaises(NotImplementedError):
            exercises.check_warp_spec_resources(res_cfg)
        with self.assertRaises(NotImplementedError):
            exercises.recommend_pipeline_config(workload)
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise1_suite()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise2_suite()


class TestExercise1PipelineSimulator(unittest.TestCase):
    """Verify cycle-accurate pipelining, mbarrier parity, and persistent overlap."""

    def test_ideal_littles_law_sweep_exact_cycles(self) -> None:
        # K=8, T_load=550, T_mma=220 -> ceil(550/220) + 1 = 4 stages for zero stall.
        s1 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=1,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="serial",
            )
        )
        self.assertEqual(s1.min_stages_littles_law, 4)
        self.assertEqual(s1.total_cycles, 6160)
        self.assertEqual(s1.compute_cycles_total, 1760)
        self.assertEqual(s1.wait_full_cycles_total, 4400)
        self.assertAlmostEqual(s1.compute_utilization, 1760 / 6160, places=9)

        s2 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=2,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(s2.total_cycles, 3300)
        self.assertEqual(s2.prologue_cold_wait_cycles, 550)
        self.assertEqual(s2.steady_state_wait_full_cycles, 990)

        s3 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=3,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(s3.total_cycles, 2530)
        self.assertEqual(s3.prologue_cold_wait_cycles, 550)
        self.assertEqual(s3.steady_state_wait_full_cycles, 220)

        s4 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(s4.total_cycles, 2310)
        self.assertEqual(s4.prologue_cold_wait_cycles, 550)
        self.assertEqual(s4.steady_state_wait_full_cycles, 0)
        self.assertAlmostEqual(s4.compute_utilization, 1760 / 2310, places=9)

        s5 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=5,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(s5.total_cycles, s4.total_cycles)

    def test_exact_multiple_littles_law_boundary(self) -> None:
        # load=440, compute=220 -> exact ratio 2 -> min_stages = 2 + 1 = 3.
        s2 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=2,
                num_k_tiles=6,
                load_cycles=440,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        s3 = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=3,
                num_k_tiles=6,
                load_cycles=440,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(s3.min_stages_littles_law, 3)
        self.assertGreater(s2.steady_state_wait_full_cycles, 0)
        self.assertEqual(s3.steady_state_wait_full_cycles, 0)
        self.assertEqual(s3.total_cycles, 440 + 6 * 220)

    def test_mbarrier_ring_slot_and_parity_flip(self) -> None:
        res = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=10,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual([s.slot for s in res.trace], [0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
        self.assertEqual([s.phase for s in res.trace], [0, 0, 0, 0, 1, 1, 1, 1, 0, 0])
        for step in res.trace:
            self.assertEqual(step.full_wait_phase, step.phase)
            self.assertEqual(step.empty_wait_phase, step.phase ^ 1)
            self.assertGreaterEqual(step.compute_start, step.load_ready_cycle)

    def test_sync_barrier_matches_tma_when_zero_overhead_and_loses_with_overhead(
        self,
    ) -> None:
        for stages in (1, 2, 3, 4):
            sync_zero = answers.simulate_software_pipeline(
                answers.PipelineConfig(
                    num_stages=stages,
                    num_k_tiles=8,
                    load_cycles=550,
                    compute_cycles=220,
                    strategy="sync_barrier",
                )
            )
            tma_zero = answers.simulate_software_pipeline(
                answers.PipelineConfig(
                    num_stages=stages,
                    num_k_tiles=8,
                    load_cycles=550,
                    compute_cycles=220,
                    strategy="tma_mbarrier",
                )
            )
            self.assertEqual(sync_zero.total_cycles, tma_zero.total_cycles)

        # With realistic issue/barrier overheads, decoupled TMA beats sync barrier.
        sync_real = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=16,
                barrier_overhead_cycles=12,
                strategy="sync_barrier",
            )
        )
        tma_real = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=2,
                barrier_overhead_cycles=2,
                strategy="tma_mbarrier",
            )
        )
        self.assertLess(tma_real.total_cycles, sync_real.total_cycles)

    def test_persistent_amortizes_cold_prologue_across_strategies(self) -> None:
        # 1. TMA persistent eliminates 3 cold prologues and 3 setups across 4 tiles.
        non_pers = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=2,
                barrier_overhead_cycles=2,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=40,
                strategy="tma_mbarrier",
                persistent=False,
            )
        )
        pers = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=2,
                barrier_overhead_cycles=2,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=40,
                strategy="tma_mbarrier",
                persistent=True,
            )
        )
        self.assertEqual(non_pers.wait_full_cycles_total, 4 * 552)
        self.assertEqual(pers.wait_full_cycles_total, 552)
        self.assertEqual(pers.steady_state_wait_full_cycles, 0)
        self.assertEqual(non_pers.total_cycles - pers.total_cycles, 3 * (552 + 40))

        # 2. sync_barrier persistent also amortizes cold prologues across output tiles.
        sync_np = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=16,
                barrier_overhead_cycles=12,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=20,
                strategy="sync_barrier",
                persistent=False,
            )
        )
        sync_p = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=4,
                num_k_tiles=8,
                load_cycles=550,
                compute_cycles=220,
                issue_overhead_cycles=16,
                barrier_overhead_cycles=12,
                epilogue_store_cycles=160,
                num_output_tiles=4,
                descriptor_setup_cycles=20,
                strategy="sync_barrier",
                persistent=True,
            )
        )
        self.assertLess(sync_p.total_cycles, sync_np.total_cycles)
        self.assertEqual(sync_p.steady_state_wait_full_cycles, 0)

        # 3. serial persistent preserves continuous phase parity across odd K tiles
        # and amortizes per-CTA setup.
        ser_np = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=1,
                num_k_tiles=3,
                load_cycles=100,
                compute_cycles=50,
                num_output_tiles=2,
                descriptor_setup_cycles=30,
                strategy="serial",
                persistent=False,
            )
        )
        ser_p = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=1,
                num_k_tiles=3,
                load_cycles=100,
                compute_cycles=50,
                num_output_tiles=2,
                descriptor_setup_cycles=30,
                strategy="serial",
                persistent=True,
            )
        )
        self.assertEqual(ser_np.total_cycles - ser_p.total_cycles, 30)
        self.assertEqual([s.phase for s in ser_np.trace], [0, 1, 0, 0, 1, 0])
        self.assertEqual([s.phase for s in ser_p.trace], [0, 1, 0, 1, 0, 1])

    def test_producer_bottleneck_and_cycle_conservation(self) -> None:
        # When producer issue_overhead (300) > compute (100), consumer must wait on
        # producer pacing rather than only initial load latency.
        res = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=3,
                num_k_tiles=6,
                load_cycles=200,
                compute_cycles=100,
                issue_overhead_cycles=300,
                barrier_overhead_cycles=5,
                epilogue_store_cycles=50,
                descriptor_setup_cycles=10,
                strategy="tma_mbarrier",
            )
        )
        self.assertGreater(res.steady_state_wait_full_cycles, 0)
        # Consumer clock conservation identity:
        # setup + compute + wait_full + barrier_overheads + epilogue == total_cycles
        # (since producer finishes issuing before consumer finishes final compute).
        self.assertEqual(
            res.compute_cycles_total
            + res.wait_full_cycles_total
            + res.overhead_cycles_total
            + res.epilogue_cycles_total,
            res.total_cycles,
        )

        # Also check conservation on serial and sync_barrier with realistic overheads.
        strat_cases: tuple[tuple[answers.PipelineStrategy, int], ...] = (
            ("serial", 1),
            ("sync_barrier", 4),
        )
        for strat, stages in strat_cases:
            sim = answers.simulate_software_pipeline(
                answers.PipelineConfig(
                    num_stages=stages,
                    num_k_tiles=6,
                    load_cycles=550,
                    compute_cycles=220,
                    issue_overhead_cycles=16,
                    barrier_overhead_cycles=12,
                    epilogue_store_cycles=160,
                    num_output_tiles=2,
                    descriptor_setup_cycles=20,
                    strategy=strat,
                )
            )
            self.assertEqual(
                sim.compute_cycles_total
                + sim.wait_full_cycles_total
                + sim.overhead_cycles_total
                + sim.epilogue_cycles_total,
                sim.total_cycles,
            )

    def test_k_less_than_num_stages_boundary(self) -> None:
        res = answers.simulate_software_pipeline(
            answers.PipelineConfig(
                num_stages=5,
                num_k_tiles=2,
                load_cycles=550,
                compute_cycles=220,
                strategy="tma_mbarrier",
            )
        )
        self.assertEqual(res.total_k_steps, 2)
        self.assertEqual(res.total_cycles, 550 + 2 * 220)
        self.assertEqual(len(res.trace), 2)

    def test_compare_pipeline_strategies_and_derived_serial_fallback(self) -> None:
        tma_s4 = answers.PipelineConfig(
            num_stages=4,
            num_k_tiles=8,
            load_cycles=550,
            compute_cycles=220,
            strategy="tma_mbarrier",
        )
        # No serial config supplied -> derives equivalent serial baseline (6160 cycles).
        derived_rows = answers.compare_pipeline_strategies([("tma_s4", tma_s4)])
        self.assertEqual(len(derived_rows), 1)
        self.assertAlmostEqual(derived_rows[0].speedup_vs_serial, 6160 / 2310, places=9)

        # Invalid compare_pipeline_strategies inputs.
        with self.assertRaises(ValueError):
            answers.compare_pipeline_strategies([])
        with self.assertRaises(ValueError):
            _call_invalid(answers.compare_pipeline_strategies, "not-a-config-list")
        with self.assertRaises(ValueError):
            answers.compare_pipeline_strategies([("   ", tma_s4)])
        with self.assertRaises(ValueError):
            answers.compare_pipeline_strategies([("dup", tma_s4), ("dup", tma_s4)])

    def test_invalid_pipeline_inputs_rejected(self) -> None:
        base = answers.PipelineConfig(
            num_stages=1,
            num_k_tiles=4,
            load_cycles=100,
            compute_cycles=50,
            strategy="tma_mbarrier",
        )
        bad_configs: tuple[object, ...] = (
            "not-a-config",
            dataclasses.replace(base, num_stages=0),
            dataclasses.replace(base, num_stages=True),
            dataclasses.replace(base, num_k_tiles=0),
            dataclasses.replace(base, load_cycles=-1),
            dataclasses.replace(base, compute_cycles=0),
            dataclasses.replace(base, issue_overhead_cycles=-5),
            _call_invalid(dataclasses.replace, base, strategy="unknown"),
            dataclasses.replace(base, strategy="serial", num_stages=2),
            _call_invalid(dataclasses.replace, base, persistent=1),
            _call_invalid(dataclasses.replace, base, load_cycles=math.nan),
            _call_invalid(dataclasses.replace, base, compute_cycles=math.inf),
        )
        for bad in bad_configs:
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad!r}"):
                _call_invalid(answers.simulate_software_pipeline, bad)


class TestExercise2ResourceAndParetoSolver(unittest.TestCase):
    """Verify SMEM wall, setmaxnreg reallocation, and H100 vs A100 Pareto solver."""

    def test_smem_wall_h100_vs_a100_and_barrier_smem(self) -> None:
        stage_bytes = (128 * 64 + 64 * 256) * 2  # 48 KB
        self.assertEqual(stage_bytes, 48 * 1024)

        h100_s4 = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=16 * 1024,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
                min_consumer_regs_for_no_spill=192,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertTrue(h100_s4.feasible)
        self.assertEqual(h100_s4.cta_smem_bytes, 208 * 1024)
        self.assertEqual(h100_s4.allocated_cta_regs, 64_512)
        self.assertEqual(h100_s4.active_ctas_per_sm, 1)

        # Adding barrier_smem_bytes that pushes past 227 KB triggers smem_overflow.
        bar_overflow = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=16 * 1024,
                barrier_smem_bytes=20 * 1024,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertEqual(bar_overflow.cta_smem_bytes, 228 * 1024)
        self.assertFalse(bar_overflow.feasible)
        self.assertIn("smem_overflow", bar_overflow.violations)

        h100_s5 = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=5,
                stage_bytes=stage_bytes,
                epilogue_bytes=0,
                producer_warps=4,
                consumer_warps=8,
                prod_regs=24,
                cons_regs=240,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertFalse(h100_s5.feasible)
        self.assertIn("smem_overflow", h100_s5.violations)

        a100_s4 = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=stage_bytes,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=8,
                prod_regs=0,
                cons_regs=232,
            ),
            arch=answers.AMPERE_A100_SPEC,
        )
        self.assertFalse(a100_s4.feasible)
        self.assertIn("smem_overflow", a100_s4.violations)

    def test_setmaxnreg_alignment_min_bounds_spill_and_warp_overflow(self) -> None:
        # 1. Warpgroup alignment on vs off for producer_warps=1 @ 40 regs.
        wg_on = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=48 * 1024,
                epilogue_bytes=0,
                producer_warps=1,
                consumer_warps=8,
                prod_regs=40,
                cons_regs=240,
                use_warpgroup_alignment=True,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        wg_off = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=48 * 1024,
                epilogue_bytes=0,
                producer_warps=1,
                consumer_warps=8,
                prod_regs=40,
                cons_regs=240,
                use_warpgroup_alignment=False,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertEqual(wg_on.allocated_cta_regs, 66_560)
        self.assertFalse(wg_on.feasible)
        self.assertIn("reg_overflow", wg_on.violations)
        self.assertEqual(wg_off.allocated_cta_regs, 62_720)
        self.assertTrue(wg_off.feasible)

        # 2. Asymmetric setmaxnreg below min_setmaxnreg (24).
        prod_low = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=2,
                stage_bytes=16 * 1024,
                epilogue_bytes=0,
                producer_warps=4,
                consumer_warps=4,
                prod_regs=16,
                cons_regs=128,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertIn("prod_regs_below_setmaxnreg_min", prod_low.violations)

        cons_low = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=2,
                stage_bytes=16 * 1024,
                epilogue_bytes=0,
                producer_warps=4,
                consumer_warps=4,
                prod_regs=40,
                cons_regs=16,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertIn("cons_regs_below_setmaxnreg_min", cons_low.violations)

        # 3. Register spill check.
        spill = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=4,
                stage_bytes=48 * 1024,
                epilogue_bytes=16 * 1024,
                producer_warps=0,
                consumer_warps=12,
                prod_regs=0,
                cons_regs=168,
                min_consumer_regs_for_no_spill=192,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertFalse(spill.feasible)
        self.assertTrue(spill.register_spilling)
        self.assertEqual(spill.consumer_reg_headroom, -24)
        self.assertIn("register_spill", spill.violations)

        # 4. Per-CTA warp overflow (> max_warps_per_cta = 32, even though <= 64/SM).
        warp_ov = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=1,
                stage_bytes=4096,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=36,
                prod_regs=0,
                cons_regs=32,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertFalse(warp_ov.feasible)
        self.assertEqual(warp_ov.ctas_by_warps, 0)
        self.assertEqual(warp_ov.active_ctas_per_sm, 0)
        self.assertIn("warp_overflow", warp_ov.violations)

    def test_multi_cta_occupancy_with_per_cta_smem_reservation_and_override(
        self,
    ) -> None:
        # 32 KB user SMEM + 1 KB per-CTA reservation = 33 KB -> 228 // 33 = 6 CTAs/SM.
        res = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=2,
                stage_bytes=16 * 1024,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=4,
                prod_regs=0,
                cons_regs=128,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertTrue(res.feasible)
        self.assertEqual(res.ctas_by_smem, 6)
        self.assertEqual(res.ctas_by_regs, 4)
        self.assertEqual(res.ctas_by_warps, 16)
        self.assertEqual(res.active_ctas_per_sm, 4)
        self.assertEqual(res.limiting_resource, "registers")

        # 114 KB CTA on H100 (228 KB SM): 2 * (114 + 1) = 230 KB > 228 KB -> 1 CTA!
        boundary = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=1,
                stage_bytes=114 * 1024,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=4,
                prod_regs=0,
                cons_regs=64,
            ),
            arch=answers.HOPPER_H100_SPEC,
        )
        self.assertEqual(boundary.ctas_by_smem, 1)
        self.assertEqual(boundary.active_ctas_per_sm, 1)

        # With explicit smem_limit_override=228 KB (no implicit reservation): 2 CTAs!
        override = answers.check_warp_spec_resources(
            answers.WarpSpecResourceConfig(
                num_stages=1,
                stage_bytes=114 * 1024,
                epilogue_bytes=0,
                producer_warps=0,
                consumer_warps=4,
                prod_regs=0,
                cons_regs=64,
            ),
            arch=answers.HOPPER_H100_SPEC,
            smem_limit_override=228 * 1024,
        )
        self.assertEqual(override.ctas_by_smem, 2)
        self.assertEqual(override.active_ctas_per_sm, 2)

    def test_pareto_recommendation_h100_vs_a100_invariants_and_empty_feasible(
        self,
    ) -> None:
        workload = answers.PipelineWorkloadSpec(
            tile_m=128,
            tile_n=256,
            tile_k=64,
            element_bytes=2,
            epilogue_bytes=16 * 1024,
            num_k_tiles=8,
            compute_cycles=220,
            min_consumer_regs_for_no_spill=192,
        )
        h100 = answers.recommend_pipeline_config(
            workload, arch=answers.HOPPER_H100_SPEC
        )
        a100 = answers.recommend_pipeline_config(
            workload, arch=answers.AMPERE_A100_SPEC
        )

        h100_best = h100.best_config
        a100_best = a100.best_config
        if h100_best is None or a100_best is None:
            self.fail("Expected feasible recommendations for both H100 and A100")

        self.assertEqual(h100_best.num_stages, 4)
        self.assertEqual(h100_best.strategy, "tma_mbarrier")
        self.assertEqual(h100_best.producer_warps, 4)
        self.assertEqual(h100_best.consumer_warps, 8)
        self.assertEqual(h100_best.prod_regs, 24)
        self.assertEqual(h100_best.cons_regs, 240)
        self.assertEqual(h100_best.steady_state_wait_full_cycles, 0)

        self.assertEqual(a100_best.num_stages, 3)
        self.assertEqual(a100_best.strategy, "sync_barrier")
        self.assertEqual(a100_best.producer_warps, 0)
        self.assertLess(h100_best.total_cycles, a100_best.total_cycles)

        # Verify rejection_counts is an immutable Mapping.
        self.assertIsInstance(h100.rejection_counts, Mapping)
        self.assertIsInstance(h100.rejection_counts, MappingProxyType)
        self.assertEqual(h100.rejection_counts["smem_overflow"], 40)
        with self.assertRaises(TypeError):
            _call_invalid(operator.setitem, h100.rejection_counts, "smem_overflow", 0)

        # Verify Pareto non-dominance invariant across the returned frontier.
        for a, b in itertools.permutations(h100.pareto_frontier, 2):
            self.assertFalse(
                answers._dominates(a, b),
                f"Frontier member {a} should not dominate {b}",
            )

        # All-infeasible search space returns best_config=None cleanly.
        impossible = answers.recommend_pipeline_config(
            dataclasses.replace(workload, min_consumer_regs_for_no_spill=248),
            arch=answers.AMPERE_A100_SPEC,
            search_space=answers.PipelineSearchSpace(
                stages=(4, 5),
                producer_warps=(0,),
                consumer_warps=(8,),
                prod_regs=(24,),
                cons_regs=(128,),
            ),
        )
        self.assertIsNone(impossible.best_config)
        self.assertEqual(impossible.pareto_frontier, ())
        self.assertEqual(impossible.feasible_candidates, 0)
        self.assertGreater(impossible.rejection_counts["smem_overflow"], 0)
        self.assertGreater(impossible.rejection_counts["register_spill"], 0)

    def test_pareto_frontier_completeness_invariant(self) -> None:
        workload = answers.PipelineWorkloadSpec(
            tile_m=128,
            tile_n=256,
            tile_k=64,
            element_bytes=2,
            epilogue_bytes=16 * 1024,
            num_k_tiles=8,
            compute_cycles=220,
            min_consumer_regs_for_no_spill=192,
        )
        h100 = answers.recommend_pipeline_config(
            workload, arch=answers.HOPPER_H100_SPEC
        )
        validated = answers._validate_recommendation_inputs(
            workload, answers.HOPPER_H100_SPEC, answers.DEFAULT_SEARCH_SPACE
        )
        prod_pairs = [
            (pw, pr)
            for pw in validated.producer_warps
            for pr in ((0,) if pw == 0 else validated.prod_regs)
        ]
        grid = itertools.product(
            validated.stages, prod_pairs, validated.consumer_warps, validated.cons_regs
        )
        for stages, (pw, pr), cw, cr in grid:
            cand, _ = answers._evaluate_candidate(
                workload,
                answers.HOPPER_H100_SPEC,
                validated,
                (stages, pw, cw, pr, cr),
            )
            if cand is None:
                continue
            covered = cand in h100.pareto_frontier or any(
                answers._dominates(f, cand) for f in h100.pareto_frontier
            )
            self.assertTrue(covered, f"Feasible {cand} not covered by frontier")

    def test_invalid_arch_resource_and_search_space_inputs_rejected(self) -> None:
        # Invalid GpuArchitectureSpec cases.
        bad_arches = (
            dataclasses.replace(answers.HOPPER_H100_SPEC, name="  "),
            dataclasses.replace(
                answers.HOPPER_H100_SPEC,
                max_smem_per_cta_bytes=answers.HOPPER_H100_SPEC.smem_per_sm_bytes + 1,
            ),
            dataclasses.replace(
                answers.HOPPER_H100_SPEC,
                max_warps_per_cta=answers.HOPPER_H100_SPEC.max_warps_per_sm + 1,
            ),
            dataclasses.replace(answers.HOPPER_H100_SPEC, min_setmaxnreg=25),
        )
        valid_res_cfg = answers.WarpSpecResourceConfig(
            num_stages=2,
            stage_bytes=1024,
            epilogue_bytes=0,
            producer_warps=0,
            consumer_warps=4,
            prod_regs=0,
            cons_regs=128,
        )
        for bad_arch in bad_arches:
            with self.assertRaises(ValueError):
                answers.check_warp_spec_resources(valid_res_cfg, arch=bad_arch)

        # Invalid register granularity, >255, non-zero prod_regs, smem_override <= 0.
        with self.assertRaises(ValueError):
            answers.check_warp_spec_resources(
                dataclasses.replace(
                    valid_res_cfg, producer_warps=4, prod_regs=25, cons_regs=240
                )
            )
        with self.assertRaises(ValueError):
            answers.check_warp_spec_resources(
                dataclasses.replace(valid_res_cfg, cons_regs=256)
            )
        with self.assertRaises(ValueError):
            answers.check_warp_spec_resources(
                dataclasses.replace(valid_res_cfg, prod_regs=24)
            )
        with self.assertRaises(ValueError):
            answers.check_warp_spec_resources(valid_res_cfg, smem_limit_override=0)

        # Upfront candidate validation: invalid prod_regs MUST fail even when
        # producer_warps == (0,), plus string/non-Sequence/duplicate rejections.
        workload = answers.PipelineWorkloadSpec(
            tile_m=64,
            tile_n=64,
            tile_k=32,
            element_bytes=2,
            epilogue_bytes=0,
            num_k_tiles=4,
            compute_cycles=100,
            min_consumer_regs_for_no_spill=64,
        )
        bad_spaces: tuple[object, ...] = (
            answers.PipelineSearchSpace(producer_warps=(0,), prod_regs=(25,)),
            answers.PipelineSearchSpace(producer_warps=(0,), prod_regs=(256,)),
            answers.PipelineSearchSpace(stages=(2, 2)),
            answers.PipelineSearchSpace(stages=()),
            _call_invalid(answers.PipelineSearchSpace, stages="123"),
        )
        for space in bad_spaces:
            with self.assertRaises(ValueError, msg=f"Failed to reject {space!r}"):
                _call_invalid(
                    answers.recommend_pipeline_config, workload, search_space=space
                )

    def test_suite_runners_return_expected_reports(self) -> None:
        r1 = answers.run_exercise1_suite()
        self.assertEqual(len(r1["ideal_littles_law_sweep"]), 5)
        self.assertEqual(len(r1["s4_ring_buffer_trace"]), 8)
        self.assertEqual(len(r1["multi_tile_persistent_comparison"]), 4)

        r2 = answers.run_exercise2_suite()
        self.assertIn("h100_ws_S4_subtile_prod24_cons240", r2["spot_checks"])
        self.assertIsNotNone(r2["hopper_h100_recommendation"]["best_config"])
        self.assertIsNotNone(r2["ampere_a100_recommendation"]["best_config"])


class TestRunAnswersCLI(unittest.TestCase):
    """Verify dir_fd atomic output, no-overwrite, symlink, and traversal errors."""

    def test_atomic_write_no_leftover_tmp_and_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve() / "nested" / "out"
            proc1 = _run_cli(str(out_dir))
            self.assertEqual(proc1.returncode, 0, proc1.stderr)
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])

            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", data)
            self.assertIn("exercise2", data)

            # Second invocation must refuse to overwrite and leave no temp files.
            proc2 = _run_cli(str(out_dir))
            self.assertNotEqual(proc2.returncode, 0)
            self.assertIn("refusing to overwrite", proc2.stderr)
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])

    def test_reject_empty_whitespace_and_dotdot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            abs_dotdot = str(Path(tmp).resolve() / "a" / ".." / "b")
            for bad in ("", "   ", "../escape", abs_dotdot):
                proc = _run_cli(bad)
                self.assertNotEqual(proc.returncode, 0, f"Should reject {bad!r}")

    def test_reject_symlinks_and_non_directories_absolute_and_relative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_dir = base / "real"
            real_dir.mkdir()
            link_dir = base / "link"
            link_dir.symlink_to(real_dir)

            # 1. Symlinked target directory (absolute and relative).
            self.assertNotEqual(_run_cli(str(link_dir)).returncode, 0)
            self.assertNotEqual(_run_cli("link", cwd=base).returncode, 0)

            # 2. Symlinked ancestor directory (absolute and relative!).
            abs_anc = _run_cli(str(link_dir / "child" / "leaf"))
            self.assertNotEqual(abs_anc.returncode, 0)
            self.assertIn("symlink", abs_anc.stderr)

            rel_anc = _run_cli("link/child/leaf", cwd=base)
            self.assertNotEqual(rel_anc.returncode, 0)
            self.assertIn("symlink", rel_anc.stderr)

            # 3. Symlinked results.json inside a real directory.
            sym_target_dir = base / "sym_res"
            sym_target_dir.mkdir()
            (sym_target_dir / "results.json").symlink_to(base / "nonexistent.json")
            proc_sym_file = _run_cli(str(sym_target_dir))
            self.assertNotEqual(proc_sym_file.returncode, 0)
            self.assertIn("refusing to overwrite", proc_sym_file.stderr)

            # 4. Existing regular file as output_dir or ancestor.
            regular_file = base / "not_a_dir"
            regular_file.write_text("x", encoding="utf-8")
            self.assertNotEqual(_run_cli(str(regular_file)).returncode, 0)
            self.assertNotEqual(_run_cli(str(regular_file / "sub")).returncode, 0)


if __name__ == "__main__":
    unittest.main()
