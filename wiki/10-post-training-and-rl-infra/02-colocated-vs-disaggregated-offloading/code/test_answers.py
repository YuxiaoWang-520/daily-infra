"""Unit tests for Section 10.02 exercises and solutions (normal and -O safe)."""

from __future__ import annotations

import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import answers
import exercises
from answers import (
    default_32b_1node_spec,
    default_70b_1node_spec,
    default_70b_4node_spec,
    default_sleep_level2_policy,
    effective_pcie_bw_per_gpu,
    evaluate_strategies,
    find_drift_crossover_length,
    run_exercise1_suite,
    run_exercise2_suite,
    simulate_colocated_step,
    sweep_response_lengths,
    workload_gpu_seconds,
)
from exercises import (
    GIB_BYTES,
    SLEEP_DISABLED,
    SLEEP_LEVEL_DISCARD,
    SLEEP_LEVEL_OFFLOAD,
    ClusterWorkloadSpec,
    ModelClusterSpec,
    OffloadPolicy,
    PCIeLinkSpec,
)
from run_answers import _atomic_write_new_file
from run_answers import main as run_cli


class TestExercise1ColocatedMemoryAndSwitch(unittest.TestCase):
    """Verify HBM ledger, Host DRAM ceiling, and PCIe switch simulator."""

    def test_dual_socket_pcie_contention_and_pageable_penalty(self) -> None:
        spec = default_70b_4node_spec()
        pinned = PCIeLinkSpec(
            per_gpu_pinned_gib_s=24.0,
            sockets_per_node=2,
            socket_dram_bw_cap_gib_s=64.0,
            pinned_memory=True,
        )
        # 8 GPUs / 2 sockets = 4 GPUs/socket -> 64 / 4 = 16 GiB/s (< 24 GiB/s cap).
        self.assertAlmostEqual(effective_pcie_bw_per_gpu(spec, pinned), 16.0, places=6)

        pageable = PCIeLinkSpec(
            per_gpu_pinned_gib_s=24.0,
            sockets_per_node=2,
            socket_dram_bw_cap_gib_s=64.0,
            pinned_memory=False,
            pageable_efficiency=0.5,
        )
        self.assertAlmostEqual(effective_pcie_bw_per_gpu(spec, pageable), 8.0, places=6)

        uncapped = PCIeLinkSpec(
            per_gpu_pinned_gib_s=24.0,
            sockets_per_node=2,
            socket_dram_bw_cap_gib_s=200.0,
            pinned_memory=True,
        )
        self.assertAlmostEqual(
            effective_pcie_bw_per_gpu(spec, uncapped), 24.0, places=6
        )

    def test_single_gpu_and_fsdp1_edge_cases(self) -> None:
        spec_1gpu = ModelClusterSpec(
            name="1B-1gpu-unsharded",
            params_billions=1.0,
            num_layers=24,
            total_gpus=1,
            gpus_per_node=1,
            hbm_gib_per_gpu=80.0,
            host_dram_gib_per_node=256.0,
            fsdp_size=1,
            rollout_tp=1,
            train_activation_gib=4.0,
            eval_activation_gib=1.0,
        )
        pcie = PCIeLinkSpec(sockets_per_node=2)
        # 1 GPU on a 2-socket host uses ceil(1/2) = 1 GPU per socket -> 24 GiB/s.
        self.assertAlmostEqual(effective_pcie_bw_per_gpu(spec_1gpu, pcie), 24.0)

        rep = simulate_colocated_step(spec_1gpu, pcie, default_sleep_level2_policy())
        # fsdp_size == 1 has no sharding, so all-gather temp buffer must be 0.0.
        self.assertAlmostEqual(rep.fsdp_allgather_gib, 0.0, places=6)
        self.assertFalse(rep.hbm_oom)
        self.assertFalse(rep.host_dram_oom)

    def test_single_node_70b_fsdp8_exceeds_80gib_during_training(self) -> None:
        spec = default_70b_1node_spec()
        pcie = PCIeLinkSpec()
        rep = simulate_colocated_step(spec, pcie, default_sleep_level2_policy())
        expected_optim_gib = (70e9 * 12.0 / 8) / GIB_BYTES
        self.assertAlmostEqual(rep.fsdp_optim_gib, expected_optim_gib, places=3)
        self.assertGreater(rep.fsdp_optim_gib, spec.hbm_gib_per_gpu)
        self.assertTrue(rep.hbm_oom)
        self.assertGreater(rep.train_hbm_gib, 150.0)

    def test_70b_4node_policy_progression_hbm_and_host_dram(self) -> None:
        spec = default_70b_4node_spec()
        pcie = PCIeLinkSpec()

        no_offload = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy("no_offload", False, False, True, SLEEP_DISABLED),
        )
        self.assertTrue(no_offload.hbm_oom)
        self.assertFalse(no_offload.host_dram_oom)
        self.assertGreater(no_offload.train_hbm_gib, 115.0)
        self.assertAlmostEqual(no_offload.pcie_transfer_gib_per_gpu, 0.0, places=6)

        optim_only = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy("optim_only", True, False, True, SLEEP_DISABLED),
        )
        self.assertLess(optim_only.rollout_hbm_gib, spec.hbm_gib_per_gpu)
        self.assertTrue(optim_only.hbm_oom)
        self.assertGreater(optim_only.train_hbm_gib, 115.0)

        sleep_l1 = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy("l1", True, True, True, SLEEP_LEVEL_OFFLOAD, True),
        )
        sleep_l2 = simulate_colocated_step(
            spec,
            pcie,
            default_sleep_level2_policy(),
        )
        self.assertFalse(sleep_l1.hbm_oom)
        self.assertFalse(sleep_l2.hbm_oom)

        self.assertTrue(sleep_l1.host_dram_oom)
        self.assertFalse(sleep_l2.host_dram_oom)
        host_saved = (
            sleep_l1.peak_host_dram_gib_per_node - sleep_l2.peak_host_dram_gib_per_node
        )
        self.assertAlmostEqual(
            host_saved, spec.gpus_per_node * sleep_l2.vllm_weight_gib, places=2
        )

        pcie_saved = (
            sleep_l1.pcie_transfer_gib_per_gpu - sleep_l2.pcie_transfer_gib_per_gpu
        )
        self.assertAlmostEqual(pcie_saved, 2.0 * sleep_l2.vllm_weight_gib, places=2)
        self.assertLess(sleep_l2.total_switch_seconds, sleep_l1.total_switch_seconds)

    def test_two_stage_vs_single_stage_wake_prevents_sync_oom_on_32b_node(self) -> None:
        spec = default_32b_1node_spec()
        pcie = PCIeLinkSpec()
        two_stage = simulate_colocated_step(spec, pcie, default_sleep_level2_policy())
        single_stage = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy(
                "single_stage",
                True,
                True,
                True,
                SLEEP_LEVEL_DISCARD,
                two_stage_wake_up=False,
            ),
        )
        self.assertFalse(two_stage.hbm_oom)
        self.assertTrue(single_stage.hbm_oom)
        self.assertAlmostEqual(
            single_stage.sync_stage_a_hbm_gib - two_stage.sync_stage_a_hbm_gib,
            two_stage.vllm_kv_cache_gib,
            places=2,
        )

    def test_logprob_retains_unzeroed_resident_grads_and_kv_zero_clamp(self) -> None:
        spec = default_70b_4node_spec()
        pcie = PCIeLinkSpec()
        zeroed = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy("zeroed", True, False, True, SLEEP_LEVEL_DISCARD),
        )
        retained = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy("retained", True, False, False, SLEEP_LEVEL_DISCARD),
        )
        # When params stay on HBM and grads are not zeroed, logprob includes grad.
        self.assertAlmostEqual(
            retained.logprob_hbm_gib - zeroed.logprob_hbm_gib,
            zeroed.fsdp_grad_gib,
            places=3,
        )
        self.assertAlmostEqual(
            retained.rollout_hbm_gib - zeroed.rollout_hbm_gib,
            zeroed.fsdp_grad_gib,
            places=3,
        )

        # Tiny HBM budget clamps vllm_kv_cache_gib at 0.0 instead of going negative.
        tight_spec = ModelClusterSpec(
            name="70B-tight-kv",
            params_billions=70.0,
            num_layers=80,
            total_gpus=32,
            gpus_per_node=8,
            hbm_gib_per_gpu=40.0,
            host_dram_gib_per_node=512.0,
            fsdp_size=32,
            rollout_tp=4,
            rollout_gpu_mem_util=0.5,
        )
        tight_rep = simulate_colocated_step(
            tight_spec, pcie, default_sleep_level2_policy()
        )
        self.assertEqual(tight_rep.vllm_kv_cache_gib, 0.0)

    def test_eval_train_param_bounce_and_grad_offload_penalties(self) -> None:
        spec = default_70b_4node_spec()
        pcie = PCIeLinkSpec()
        clean = simulate_colocated_step(spec, pcie, default_sleep_level2_policy())
        bounced = simulate_colocated_step(
            spec,
            pcie,
            OffloadPolicy(
                "bounced",
                True,
                True,
                zero_grad_before_offload=False,
                vllm_sleep_level=SLEEP_LEVEL_DISCARD,
                keep_params_between_eval_and_train=False,
            ),
        )
        expected_extra_pcie = 2.0 * clean.fsdp_param_gib + 2.0 * clean.fsdp_grad_gib
        self.assertAlmostEqual(
            bounced.pcie_transfer_gib_per_gpu - clean.pcie_transfer_gib_per_gpu,
            expected_extra_pcie,
            places=2,
        )
        self.assertAlmostEqual(
            bounced.host_backup_gib_per_gpu - clean.host_backup_gib_per_gpu,
            clean.fsdp_grad_gib,
            places=3,
        )


class TestExercise2ColocatedVsDisaggregated(unittest.TestCase):
    """Verify throughput, Cauchy-Schwarz dominance, drift crossover, and lending."""

    def test_cauchy_schwarz_disagg_sync_dominance(self) -> None:
        spec = ClusterWorkloadSpec(coloc_switch_seconds=0.0, disagg_sync_seconds=0.0)
        for length in (256, 1024, 4096):
            w_r, w_t = workload_gpu_seconds(spec, length, spec.sync_tail_factor)
            res = evaluate_strategies(spec, length, static_rollout_gpus=32)
            expected_cs = ((math.sqrt(w_r) + math.sqrt(w_t)) ** 2) / spec.total_gpus
            self.assertAlmostEqual(res.disagg_sync_optimal_s, expected_cs, places=3)
            self.assertGreaterEqual(
                res.disagg_sync_static_s, res.disagg_sync_optimal_s - 1e-4
            )
            self.assertGreater(res.disagg_sync_optimal_s, res.coloc_sync_s)

    def test_short_vs_long_response_drift_and_crossover(self) -> None:
        spec = ClusterWorkloadSpec()
        short_res = evaluate_strategies(spec, response_len=256, static_rollout_gpus=32)
        long_res = evaluate_strategies(spec, response_len=4096, static_rollout_gpus=32)

        self.assertLess(short_res.disagg_async_static_s, short_res.coloc_sync_s)
        self.assertEqual(short_res.oracle_rollout_gpus, 32)

        self.assertEqual(long_res.disagg_async_static_bottleneck, "rollout")
        self.assertGreater(long_res.disagg_async_static_s, long_res.coloc_sync_s)
        self.assertGreater(long_res.disagg_async_static_idle_gpu_frac, 0.30)
        self.assertEqual(long_res.oracle_rollout_gpus, 48)

        tiny_res = evaluate_strategies(spec, response_len=64, static_rollout_gpus=32)
        self.assertEqual(tiny_res.disagg_async_static_bottleneck, "train")

        crossover = find_drift_crossover_length(spec, static_rollout_gpus=32)
        if crossover is None:
            self.fail("Expected a finite drift crossover length for 32R:32T split")
        before = evaluate_strategies(spec, crossover - 1, static_rollout_gpus=32)
        at = evaluate_strategies(spec, crossover, static_rollout_gpus=32)
        self.assertEqual(at.disagg_async_static_bottleneck, "rollout")
        self.assertLessEqual(before.disagg_async_static_s, before.coloc_sync_s)
        self.assertGreater(at.disagg_async_static_s, at.coloc_sync_s)

    def test_balanced_tie_and_no_drift_crossover(self) -> None:
        # Exact balanced tie: prefill=train=1000, decode=1000, tail=1.0 -> W_R == W_T.
        balanced_spec = ClusterWorkloadSpec(
            total_gpus=16,
            tp_granularity=4,
            prompts_per_step=8,
            group_size=4,
            prompt_len=512,
            ppo_epochs=1,
            prefill_tok_per_s_per_gpu=1000.0,
            decode_tok_per_s_per_gpu=1000.0,
            train_tok_per_s_per_gpu=1000.0,
            sync_tail_factor=1.0,
            async_tail_factor=1.0,
            coloc_switch_seconds=10.0,
            disagg_sync_seconds=1.0,
            lend_switch_seconds=10.0,
        )
        res = evaluate_strategies(
            balanced_spec, response_len=512, static_rollout_gpus=8
        )
        self.assertEqual(res.disagg_async_static_bottleneck, "balanced")
        self.assertEqual(res.disagg_async_static_idle_gpu_frac, 0.0)
        self.assertFalse(res.hybrid_lend_triggered)
        # Because W_R == W_T for all L, static 8:8 never becomes rollout-bound.
        self.assertIsNone(
            find_drift_crossover_length(balanced_spec, static_rollout_gpus=8)
        )

    def test_verl_hybrid_lending_gate_and_recovery(self) -> None:
        spec = ClusterWorkloadSpec()

        train_bound = evaluate_strategies(
            spec, response_len=256, static_rollout_gpus=48
        )
        self.assertEqual(train_bound.disagg_async_static_bottleneck, "train")
        self.assertFalse(train_bound.hybrid_lend_triggered)
        self.assertAlmostEqual(
            train_bound.disagg_async_hybrid_lend_s,
            train_bound.disagg_async_static_s,
            places=4,
        )

        rollout_bound = evaluate_strategies(
            spec, response_len=4096, static_rollout_gpus=32
        )
        self.assertTrue(rollout_bound.hybrid_lend_triggered)
        self.assertGreater(
            rollout_bound.hybrid_lend_benefit_s, spec.lend_switch_seconds
        )
        self.assertLess(
            rollout_bound.disagg_async_hybrid_lend_s, rollout_bound.coloc_sync_s
        )
        self.assertLess(
            rollout_bound.disagg_async_hybrid_lend_s,
            rollout_bound.disagg_async_static_s,
        )
        self.assertAlmostEqual(
            rollout_bound.disagg_async_hybrid_lend_s,
            rollout_bound.disagg_async_oracle_s,
            delta=2.0,
        )

        expensive_switch = ClusterWorkloadSpec(lend_switch_seconds=500.0)
        no_lend = evaluate_strategies(
            expensive_switch, response_len=4096, static_rollout_gpus=32
        )
        self.assertFalse(no_lend.hybrid_lend_triggered)
        self.assertAlmostEqual(
            no_lend.disagg_async_hybrid_lend_s,
            no_lend.disagg_async_static_s,
            places=4,
        )

    def test_sweep_monotonic_oracle_rollout_share(self) -> None:
        spec = ClusterWorkloadSpec()
        results = sweep_response_lengths(spec, (256, 512, 1024, 2048, 4096, 8192), 32)
        self.assertEqual(len(results), 6)
        oracle_r = [item.oracle_rollout_gpus for item in results]
        self.assertEqual(oracle_r, sorted(oracle_r))
        self.assertGreater(oracle_r[-1], oracle_r[0])


class TestValidationParityAndCLI(unittest.TestCase):
    """Verify strict validation, exercises/answers parity, and atomic CLI output."""

    def test_exercises_and_answers_signature_parity(self) -> None:
        public_funcs = (
            "effective_pcie_bw_per_gpu",
            "simulate_colocated_step",
            "workload_gpu_seconds",
            "evaluate_strategies",
            "sweep_response_lengths",
            "find_drift_crossover_length",
        )
        for func_name in public_funcs:
            ex_sig = inspect.signature(getattr(exercises, func_name))
            ans_sig = inspect.signature(getattr(answers, func_name))
            self.assertEqual(ex_sig, ans_sig, f"Signature mismatch for {func_name}")

    def test_nan_inf_and_bool_rejected_everywhere(self) -> None:
        for bad_float in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ModelClusterSpec("nan", bad_float, 80, 32, 8, 80.0, 512.0, 32, 4)
            with self.assertRaises(ValueError):
                ModelClusterSpec(
                    "nan_act",
                    70.0,
                    80,
                    32,
                    8,
                    80.0,
                    512.0,
                    32,
                    4,
                    train_activation_gib=bad_float,
                )
            with self.assertRaises(ValueError):
                PCIeLinkSpec(per_gpu_pinned_gib_s=bad_float)
            with self.assertRaises(ValueError):
                PCIeLinkSpec(vmm_and_barrier_fixed_s=bad_float)
            with self.assertRaises(ValueError):
                ClusterWorkloadSpec(decode_tok_per_s_per_gpu=bad_float)
            with self.assertRaises(ValueError):
                ClusterWorkloadSpec(sync_tail_factor=bad_float)
            with self.assertRaises(ValueError):
                workload_gpu_seconds(ClusterWorkloadSpec(), 512, tail_factor=bad_float)

        # Reject bool masquerading as int or float.
        with self.assertRaises(ValueError):
            OffloadPolicy("bool", True, True, True, cast(Any, True))
        with self.assertRaises(ValueError):
            ModelClusterSpec("bool", 70.0, cast(Any, True), 32, 8, 80.0, 512.0, 32, 4)
        with self.assertRaises(ValueError):
            PCIeLinkSpec(sockets_per_node=cast(Any, True))
        with self.assertRaises(ValueError):
            ClusterWorkloadSpec(prompts_per_step=cast(Any, True))
        with self.assertRaises(ValueError):
            workload_gpu_seconds(ClusterWorkloadSpec(), cast(Any, True), 1.0)
        with self.assertRaises(ValueError):
            evaluate_strategies(ClusterWorkloadSpec(), 512, cast(Any, True))
        with self.assertRaises(ValueError):
            find_drift_crossover_length(
                ClusterWorkloadSpec(), 32, min_len=cast(Any, True)
            )

    def test_topology_and_range_invariants_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            OffloadPolicy("bad", True, True, True, cast(Any, 3))
        with self.assertRaises(ValueError):
            ModelClusterSpec("bad_div_fsdp", 70.0, 80, 32, 8, 80.0, 512.0, 12, 4)
        with self.assertRaises(ValueError):
            ModelClusterSpec(
                "bad_prefetch",
                70.0,
                16,
                32,
                8,
                80.0,
                512.0,
                32,
                4,
                fsdp_allgather_prefetch_layers=17,
            )
        with self.assertRaises(ValueError):
            ModelClusterSpec("bad_tp", 70.0, 80, 32, 8, 80.0, 512.0, 32, 3)
        with self.assertRaises(ValueError):
            PCIeLinkSpec(pageable_efficiency=0.0)
        with self.assertRaises(ValueError):
            ClusterWorkloadSpec(sync_tail_factor=0.9)
        with self.assertRaises(ValueError):
            evaluate_strategies(ClusterWorkloadSpec(), 512, static_rollout_gpus=6)
        with self.assertRaises(ValueError):
            sweep_response_lengths(ClusterWorkloadSpec(), (), 32)
        with self.assertRaises(ValueError):
            find_drift_crossover_length(
                ClusterWorkloadSpec(), 32, min_len=500, max_len=100
            )
        with self.assertRaises(ValueError):
            find_drift_crossover_length(ClusterWorkloadSpec(), static_rollout_gpus=6)

    def test_cli_atomic_write_and_path_hardening(self) -> None:
        ex1 = run_exercise1_suite()
        ex2 = run_exercise2_suite()
        self.assertEqual(len(ex1["policies_70b_4node_pinned"]), 5)
        self.assertEqual(len(ex2["sweep_static_32R_32T"]), 6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run_out"
            run_cli(["--output-dir", str(out_dir)])
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", parsed)
            self.assertIn("exercise2", parsed)

            # Second write must raise FileExistsError and leave zero temp files.
            with self.assertRaises(FileExistsError):
                run_cli(["--output-dir", str(out_dir)])
            with self.assertRaises(FileExistsError):
                _atomic_write_new_file(out_dir, out_file, b"{}")
            leftover_tmps = list(out_dir.glob(".results.json.tmp.*"))
            self.assertEqual(leftover_tmps, [])

            # Path traversal (..) must be rejected.
            with self.assertRaises(ValueError):
                run_cli(["--output-dir", str(out_dir / ".." / "escaped")])

            # Symlinked output dir and symlinked ancestor must both be rejected.
            sym_dir = tmp_path / "sym_out"
            sym_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                run_cli(["--output-dir", str(sym_dir)])
            with self.assertRaises(ValueError):
                run_cli(["--output-dir", str(sym_dir / "nested_child")])

            # Existing regular file at --output-dir must be rejected.
            regular_file = tmp_path / "not_a_dir"
            regular_file.write_text("occupied", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_cli(["--output-dir", str(regular_file)])


if __name__ == "__main__":
    unittest.main()
