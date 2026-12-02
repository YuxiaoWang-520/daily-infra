"""Reference implementations for Section 10.02 exercises (Python stdlib only)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from exercises import (
    GIB_BYTES,
    SLEEP_DISABLED,
    SLEEP_LEVEL_DISCARD,
    SLEEP_LEVEL_OFFLOAD,
    BottleneckKind,
    ClusterWorkloadSpec,
    ColocatedMemoryReport,
    ModelClusterSpec,
    OffloadPolicy,
    PCIeLinkSpec,
    StrategyComparison,
    StrategyName,
    require_finite_at_least_one,
    require_int_in_range,
    require_positive_int,
)


@dataclass(frozen=True)
class _MemoryFootprints:
    """Per-GPU static and dynamic component footprints in binary GiB."""

    fsdp_param_gib: float
    fsdp_grad_gib: float
    fsdp_optim_gib: float
    fsdp_allgather_gib: float
    vllm_weight_gib: float
    vllm_kv_cache_gib: float
    vllm_total_awake_gib: float


@dataclass(frozen=True)
class _PhaseHbm:
    """Per-phase HBM peaks and overall step peak in GiB."""

    rollout_hbm_gib: float
    logprob_hbm_gib: float
    train_hbm_gib: float
    sync_stage_a_hbm_gib: float
    sync_stage_b_hbm_gib: float
    peak_hbm_gib: float


@dataclass(frozen=True)
class _HostAndPcie:
    """Host DRAM backup footprint and per-step PCIe transfer timing."""

    host_backup_gib_per_gpu: float
    peak_host_dram_gib_per_node: float
    effective_pcie_gib_s_per_gpu: float
    pcie_transfer_gib_per_gpu: float
    pcie_copy_seconds: float
    total_switch_seconds: float


def effective_pcie_bw_per_gpu(spec: ModelClusterSpec, pcie: PCIeLinkSpec) -> float:
    """Compute effective per-GPU PCIe DMA bandwidth under per-socket contention."""
    gpus_per_socket = math.ceil(spec.gpus_per_node / pcie.sockets_per_node)
    pinned_per_gpu = min(
        pcie.per_gpu_pinned_gib_s,
        pcie.socket_dram_bw_cap_gib_s / gpus_per_socket,
    )
    if pcie.pinned_memory:
        return pinned_per_gpu
    return pinned_per_gpu * pcie.pageable_efficiency


def _compute_memory_footprints(spec: ModelClusterSpec) -> _MemoryFootprints:
    """Compute per-GPU FSDP and vLLM memory blocks in binary GiB."""
    params_total = spec.params_billions * 1e9
    fsdp_param_gib = (
        params_total * spec.train_param_bytes / spec.fsdp_size
    ) / GIB_BYTES
    fsdp_grad_gib = (params_total * spec.train_grad_bytes / spec.fsdp_size) / GIB_BYTES
    fsdp_optim_gib = (
        params_total * spec.train_optim_bytes / spec.fsdp_size
    ) / GIB_BYTES
    fsdp_allgather_gib = (
        0.0
        if spec.fsdp_size == 1
        else (
            (params_total / spec.num_layers)
            * spec.train_param_bytes
            * spec.fsdp_allgather_prefetch_layers
        )
        / GIB_BYTES
    )
    vllm_weight_gib = (
        params_total * spec.rollout_weight_bytes / spec.rollout_tp
    ) / GIB_BYTES
    rollout_budget_gib = spec.hbm_gib_per_gpu * spec.rollout_gpu_mem_util
    vllm_kv_cache_gib = max(
        0.0,
        rollout_budget_gib
        - spec.cuda_nccl_base_gib
        - vllm_weight_gib
        - spec.rollout_runtime_cudagraph_gib,
    )
    vllm_total_awake_gib = (
        vllm_weight_gib + spec.rollout_runtime_cudagraph_gib + vllm_kv_cache_gib
    )
    return _MemoryFootprints(
        fsdp_param_gib=fsdp_param_gib,
        fsdp_grad_gib=fsdp_grad_gib,
        fsdp_optim_gib=fsdp_optim_gib,
        fsdp_allgather_gib=fsdp_allgather_gib,
        vllm_weight_gib=vllm_weight_gib,
        vllm_kv_cache_gib=vllm_kv_cache_gib,
        vllm_total_awake_gib=vllm_total_awake_gib,
    )


def _compute_phase_hbm(
    spec: ModelClusterSpec,
    policy: OffloadPolicy,
    fp: _MemoryFootprints,
) -> _PhaseHbm:
    """Compute per-phase GPU HBM usage across a colocated RL step."""
    grad_persists_idle = not (
        policy.zero_grad_before_offload or policy.offload_fsdp_params
    )
    fsdp_resident_rollout = (
        (0.0 if policy.offload_fsdp_params else fp.fsdp_param_gib)
        + (0.0 if policy.offload_fsdp_optimizer else fp.fsdp_optim_gib)
        + (fp.fsdp_grad_gib if grad_persists_idle else 0.0)
    )
    rollout_hbm = (
        spec.cuda_nccl_base_gib + fp.vllm_total_awake_gib + fsdp_resident_rollout
    )

    vllm_train = (
        fp.vllm_total_awake_gib if policy.vllm_sleep_level == SLEEP_DISABLED else 0.0
    )
    optim_eval = 0.0 if policy.offload_fsdp_optimizer else fp.fsdp_optim_gib
    grad_eval = fp.fsdp_grad_gib if grad_persists_idle else 0.0
    logprob_hbm = (
        spec.cuda_nccl_base_gib
        + vllm_train
        + fp.fsdp_param_gib
        + fp.fsdp_allgather_gib
        + optim_eval
        + grad_eval
        + spec.eval_activation_gib
    )

    train_hbm = (
        spec.cuda_nccl_base_gib
        + vllm_train
        + fp.fsdp_param_gib
        + fp.fsdp_grad_gib
        + fp.fsdp_optim_gib
        + fp.fsdp_allgather_gib
        + spec.train_activation_gib
    )

    vllm_stage_a = (
        fp.vllm_total_awake_gib
        if (policy.vllm_sleep_level == SLEEP_DISABLED or not policy.two_stage_wake_up)
        else fp.vllm_weight_gib + spec.rollout_runtime_cudagraph_gib
    )
    grad_sync = 0.0 if policy.zero_grad_before_offload else fp.fsdp_grad_gib
    sync_stage_a = (
        spec.cuda_nccl_base_gib
        + fp.fsdp_param_gib
        + fp.fsdp_allgather_gib
        + spec.weight_sync_bucket_gib
        + optim_eval
        + grad_sync
        + vllm_stage_a
    )
    sync_stage_b = rollout_hbm
    peak_hbm = max(rollout_hbm, logprob_hbm, train_hbm, sync_stage_a, sync_stage_b)
    return _PhaseHbm(
        rollout_hbm_gib=rollout_hbm,
        logprob_hbm_gib=logprob_hbm,
        train_hbm_gib=train_hbm,
        sync_stage_a_hbm_gib=sync_stage_a,
        sync_stage_b_hbm_gib=sync_stage_b,
        peak_hbm_gib=peak_hbm,
    )


def _compute_host_and_pcie(
    spec: ModelClusterSpec,
    pcie: PCIeLinkSpec,
    policy: OffloadPolicy,
    fp: _MemoryFootprints,
) -> _HostAndPcie:
    """Compute per-node Host DRAM peak and per-GPU PCIe switching cost."""
    keeps_grad_backup = (
        policy.offload_fsdp_params and not policy.zero_grad_before_offload
    )
    vllm_sleeps = policy.vllm_sleep_level in (SLEEP_LEVEL_OFFLOAD, SLEEP_LEVEL_DISCARD)

    host_backup_per_gpu = (
        (fp.fsdp_param_gib if policy.offload_fsdp_params else 0.0)
        + (fp.fsdp_optim_gib if policy.offload_fsdp_optimizer else 0.0)
        + (fp.fsdp_grad_gib if keeps_grad_backup else 0.0)
        + (
            fp.vllm_weight_gib
            if policy.vllm_sleep_level == SLEEP_LEVEL_OFFLOAD
            else 0.0
        )
        + (spec.rollout_runtime_cudagraph_gib if vllm_sleeps else 0.0)
    )
    peak_host_node = (
        spec.host_os_ray_overhead_gib
        + spec.extra_host_models_gib_per_node
        + spec.gpus_per_node * host_backup_per_gpu
    )

    pcie_gib = 2.0 * host_backup_per_gpu
    if policy.offload_fsdp_params and not policy.keep_params_between_eval_and_train:
        pcie_gib += 2.0 * fp.fsdp_param_gib

    eff_bw = effective_pcie_bw_per_gpu(spec, pcie)
    pcie_copy_s = pcie_gib / eff_bw
    uses_switch = (
        policy.vllm_sleep_level != SLEEP_DISABLED
        or policy.offload_fsdp_optimizer
        or policy.offload_fsdp_params
    )
    fixed_s = pcie.vmm_and_barrier_fixed_s if uses_switch else 0.0
    total_switch_s = pcie_copy_s + fixed_s + pcie.nvlink_weight_sync_s
    return _HostAndPcie(
        host_backup_gib_per_gpu=host_backup_per_gpu,
        peak_host_dram_gib_per_node=peak_host_node,
        effective_pcie_gib_s_per_gpu=eff_bw,
        pcie_transfer_gib_per_gpu=pcie_gib,
        pcie_copy_seconds=pcie_copy_s,
        total_switch_seconds=total_switch_s,
    )


def simulate_colocated_step(
    spec: ModelClusterSpec,
    pcie: PCIeLinkSpec,
    policy: OffloadPolicy,
) -> ColocatedMemoryReport:
    """Simulate per-phase HBM peak, Host DRAM peak, and PCIe switching latency."""
    fp = _compute_memory_footprints(spec)
    phases = _compute_phase_hbm(spec, policy, fp)
    host_pcie = _compute_host_and_pcie(spec, pcie, policy, fp)
    return ColocatedMemoryReport(
        policy_name=policy.name,
        fsdp_param_gib=round(fp.fsdp_param_gib, 4),
        fsdp_grad_gib=round(fp.fsdp_grad_gib, 4),
        fsdp_optim_gib=round(fp.fsdp_optim_gib, 4),
        fsdp_allgather_gib=round(fp.fsdp_allgather_gib, 4),
        vllm_weight_gib=round(fp.vllm_weight_gib, 4),
        vllm_kv_cache_gib=round(fp.vllm_kv_cache_gib, 4),
        rollout_hbm_gib=round(phases.rollout_hbm_gib, 4),
        logprob_hbm_gib=round(phases.logprob_hbm_gib, 4),
        train_hbm_gib=round(phases.train_hbm_gib, 4),
        sync_stage_a_hbm_gib=round(phases.sync_stage_a_hbm_gib, 4),
        sync_stage_b_hbm_gib=round(phases.sync_stage_b_hbm_gib, 4),
        peak_hbm_gib=round(phases.peak_hbm_gib, 4),
        hbm_oom=phases.peak_hbm_gib > spec.hbm_gib_per_gpu,
        host_backup_gib_per_gpu=round(host_pcie.host_backup_gib_per_gpu, 4),
        peak_host_dram_gib_per_node=round(host_pcie.peak_host_dram_gib_per_node, 4),
        host_dram_oom=host_pcie.peak_host_dram_gib_per_node
        > spec.host_dram_gib_per_node,
        effective_pcie_gib_s_per_gpu=round(host_pcie.effective_pcie_gib_s_per_gpu, 4),
        pcie_transfer_gib_per_gpu=round(host_pcie.pcie_transfer_gib_per_gpu, 4),
        pcie_copy_seconds=round(host_pcie.pcie_copy_seconds, 4),
        total_switch_seconds=round(host_pcie.total_switch_seconds, 4),
    )


def workload_gpu_seconds(
    spec: ClusterWorkloadSpec,
    response_len: int,
    tail_factor: float,
) -> tuple[float, float]:
    """Return (rollout_gpu_seconds, train_gpu_seconds) for one RL step."""
    require_positive_int(response_len, "response_len")
    valid_tail = require_finite_at_least_one(tail_factor, "tail_factor")
    total_seqs = spec.prompts_per_step * spec.group_size
    prefill_gpu_s = (total_seqs * spec.prompt_len) / spec.prefill_tok_per_s_per_gpu
    decode_gpu_s = (
        valid_tail * (total_seqs * response_len) / spec.decode_tok_per_s_per_gpu
    )
    rollout_gpu_s = prefill_gpu_s + decode_gpu_s

    train_tokens = total_seqs * (spec.prompt_len + response_len) * spec.ppo_epochs
    train_gpu_s = train_tokens / spec.train_tok_per_s_per_gpu
    return rollout_gpu_s, train_gpu_s


def _validate_static_rollout_gpus(
    spec: ClusterWorkloadSpec,
    static_rollout_gpus: int,
) -> int:
    """Validate static_rollout_gpus and return static_train_gpus."""
    require_int_in_range(
        static_rollout_gpus,
        "static_rollout_gpus",
        1,
        spec.total_gpus - 1,
    )
    if static_rollout_gpus % spec.tp_granularity != 0:
        raise ValueError("static_rollout_gpus must be a multiple of tp_granularity")
    return spec.total_gpus - static_rollout_gpus


def _classify_bottleneck(
    total_gpus: int,
    static_rollout_gpus: int,
    static_train_gpus: int,
    t_r_static: float,
    t_t_static: float,
) -> tuple[BottleneckKind, float]:
    """Classify the static async pipeline bottleneck and idle GPU fraction."""
    pipe_static = max(t_r_static, t_t_static)
    if t_r_static > t_t_static:
        idle_gpu_s = static_train_gpus * (t_r_static - t_t_static)
        return "rollout", idle_gpu_s / (total_gpus * pipe_static)
    if t_t_static > t_r_static:
        idle_gpu_s = static_rollout_gpus * (t_t_static - t_r_static)
        return "train", idle_gpu_s / (total_gpus * pipe_static)
    return "balanced", 0.0


def _find_oracle_split(
    spec: ClusterWorkloadSpec,
    w_r_async: float,
    w_t: float,
) -> tuple[float, int, int]:
    """Find the best TP-aligned (N_R, N_T) split for disaggregated async."""
    best_s = math.inf
    oracle_r = spec.tp_granularity
    for cand_r in range(spec.tp_granularity, spec.total_gpus, spec.tp_granularity):
        cand_t = spec.total_gpus - cand_r
        cand_s = max(w_r_async / cand_r, w_t / cand_t) + spec.disagg_sync_seconds
        if cand_s < best_s:
            best_s = cand_s
            oracle_r = cand_r
    return best_s, oracle_r, spec.total_gpus - oracle_r


def _evaluate_hybrid_lending(
    spec: ClusterWorkloadSpec,
    static_rollout_gpus: int,
    t_r_static: float,
    t_t_static: float,
    disagg_async_static_s: float,
) -> tuple[bool, float, float]:
    """Evaluate verl HybridRolloutSwitchConfig lending gate and step time."""
    if t_r_static <= t_t_static:
        return False, 0.0, disagg_async_static_s
    remaining_wait = t_r_static - t_t_static
    scaling_factor = spec.total_gpus / static_rollout_gpus
    benefit = remaining_wait * (1.0 - 1.0 / scaling_factor)
    if benefit <= spec.lend_switch_seconds:
        return False, benefit, disagg_async_static_s
    hybrid_s = (
        t_t_static
        + spec.lend_switch_seconds
        + remaining_wait / scaling_factor
        + spec.disagg_sync_seconds
    )
    return True, benefit, hybrid_s


def evaluate_strategies(
    spec: ClusterWorkloadSpec,
    response_len: int,
    static_rollout_gpus: int,
) -> StrategyComparison:
    """Compare colocated sync, disagg sync, static/oracle async, and hybrid lend."""
    static_train_gpus = _validate_static_rollout_gpus(spec, static_rollout_gpus)
    w_r_sync, w_t = workload_gpu_seconds(spec, response_len, spec.sync_tail_factor)
    w_r_async, _ = workload_gpu_seconds(spec, response_len, spec.async_tail_factor)

    coloc_sync_s = (w_r_sync + w_t) / spec.total_gpus + spec.coloc_switch_seconds
    disagg_sync_static_s = (
        w_r_sync / static_rollout_gpus
        + w_t / static_train_gpus
        + spec.disagg_sync_seconds
    )
    disagg_sync_optimal_s = (
        (math.sqrt(w_r_sync) + math.sqrt(w_t)) ** 2
    ) / spec.total_gpus + spec.disagg_sync_seconds

    t_r_static = w_r_async / static_rollout_gpus
    t_t_static = w_t / static_train_gpus
    disagg_async_static_s = max(t_r_static, t_t_static) + spec.disagg_sync_seconds
    bottleneck, idle_gpu_frac = _classify_bottleneck(
        spec.total_gpus,
        static_rollout_gpus,
        static_train_gpus,
        t_r_static,
        t_t_static,
    )
    best_oracle_s, oracle_r, oracle_t = _find_oracle_split(spec, w_r_async, w_t)
    lend_triggered, benefit, hybrid_lend_s = _evaluate_hybrid_lending(
        spec,
        static_rollout_gpus,
        t_r_static,
        t_t_static,
        disagg_async_static_s,
    )

    candidates: dict[StrategyName, float] = {
        "colocated_sync": coloc_sync_s,
        "disagg_sync_static": disagg_sync_static_s,
        "disagg_async_static": disagg_async_static_s,
        "disagg_async_hybrid_lend": hybrid_lend_s,
        "disagg_async_oracle": best_oracle_s,
    }
    best_strategy: StrategyName = min(candidates, key=lambda key: candidates[key])

    return StrategyComparison(
        response_len=response_len,
        static_rollout_gpus=static_rollout_gpus,
        static_train_gpus=static_train_gpus,
        coloc_sync_s=round(coloc_sync_s, 4),
        disagg_sync_static_s=round(disagg_sync_static_s, 4),
        disagg_sync_optimal_s=round(disagg_sync_optimal_s, 4),
        disagg_async_static_s=round(disagg_async_static_s, 4),
        disagg_async_static_bottleneck=bottleneck,
        disagg_async_static_idle_gpu_frac=round(idle_gpu_frac, 4),
        disagg_async_oracle_s=round(best_oracle_s, 4),
        oracle_rollout_gpus=oracle_r,
        oracle_train_gpus=oracle_t,
        hybrid_lend_triggered=lend_triggered,
        hybrid_lend_benefit_s=round(benefit, 4),
        disagg_async_hybrid_lend_s=round(hybrid_lend_s, 4),
        best_strategy=best_strategy,
    )


def sweep_response_lengths(
    spec: ClusterWorkloadSpec,
    response_lengths: Sequence[int],
    static_rollout_gpus: int,
) -> tuple[StrategyComparison, ...]:
    """Evaluate all placement strategies across a list of response lengths."""
    if not response_lengths:
        raise ValueError("response_lengths must not be empty")
    return tuple(
        evaluate_strategies(spec, response_len, static_rollout_gpus)
        for response_len in response_lengths
    )


def _solve_strict_linear_int_interval(
    slope: float,
    rhs: float,
    lo: int,
    hi: int,
) -> tuple[int, int] | None:
    """Return integer [start, end] subset of [lo, hi] where slope * x > rhs."""
    if slope == 0.0:
        return (lo, hi) if rhs < 0.0 else None
    if slope > 0.0:
        start = max(lo, math.floor(rhs / slope) + 1)
        while start > lo and slope * (start - 1) > rhs:
            start -= 1
        while start <= hi and not (slope * start > rhs):
            start += 1
        return (start, hi) if start <= hi else None
    end = min(hi, math.ceil(rhs / slope) - 1)
    while end < hi and slope * (end + 1) > rhs:
        end += 1
    while end >= lo and not (slope * end > rhs):
        end -= 1
    return (lo, end) if lo <= end else None


def _is_unrounded_rollout_drift_loss(
    spec: ClusterWorkloadSpec,
    response_len: int,
    static_rollout_gpus: int,
) -> bool:
    """Check unrounded predicate: rollout-bottlenecked AND static disagg > coloc."""
    static_train_gpus = spec.total_gpus - static_rollout_gpus
    w_r_sync, w_t = workload_gpu_seconds(spec, response_len, spec.sync_tail_factor)
    w_r_async, _ = workload_gpu_seconds(spec, response_len, spec.async_tail_factor)
    t_r_static = w_r_async / static_rollout_gpus
    t_t_static = w_t / static_train_gpus
    if t_r_static <= t_t_static:
        return False
    coloc_sync_s = (w_r_sync + w_t) / spec.total_gpus + spec.coloc_switch_seconds
    disagg_async_static_s = t_r_static + spec.disagg_sync_seconds
    return disagg_async_static_s > coloc_sync_s


def find_drift_crossover_length(
    spec: ClusterWorkloadSpec,
    static_rollout_gpus: int,
    min_len: int = 64,
    max_len: int = 16384,
) -> int | None:
    """Find smallest rollout-bound response length where static disagg loses (O(1))."""
    static_train_gpus = _validate_static_rollout_gpus(spec, static_rollout_gpus)
    require_positive_int(min_len, "min_len")
    require_positive_int(max_len, "max_len")
    if max_len < min_len:
        raise ValueError("Require 0 < min_len <= max_len")

    total_seqs = spec.prompts_per_step * spec.group_size
    prefill_const = (total_seqs * spec.prompt_len) / spec.prefill_tok_per_s_per_gpu
    train_const = (
        total_seqs * spec.prompt_len * spec.ppo_epochs
    ) / spec.train_tok_per_s_per_gpu
    train_slope = (total_seqs * spec.ppo_epochs) / spec.train_tok_per_s_per_gpu
    decode_async_slope = (
        spec.async_tail_factor * total_seqs
    ) / spec.decode_tok_per_s_per_gpu
    decode_sync_slope = (
        spec.sync_tail_factor * total_seqs
    ) / spec.decode_tok_per_s_per_gpu

    a_r = prefill_const / static_rollout_gpus
    b_r = decode_async_slope / static_rollout_gpus
    a_t = train_const / static_train_gpus
    b_t = train_slope / static_train_gpus
    a_c = (prefill_const + train_const) / spec.total_gpus + spec.coloc_switch_seconds
    b_c = (decode_sync_slope + train_slope) / spec.total_gpus

    iv_rollout = _solve_strict_linear_int_interval(
        b_r - b_t, a_t - a_r, min_len, max_len
    )
    if iv_rollout is None:
        return None
    iv_loss = _solve_strict_linear_int_interval(
        b_r - b_c,
        a_c - (a_r + spec.disagg_sync_seconds),
        iv_rollout[0],
        iv_rollout[1],
    )
    if iv_loss is None:
        return None

    # Verify exact unrounded predicate around the O(1) analytical candidate.
    lo_cand = max(min_len, iv_loss[0] - 1)
    hi_cand = min(max_len, iv_loss[0] + 1)
    for candidate in range(lo_cand, hi_cand + 1):
        if _is_unrounded_rollout_drift_loss(spec, candidate, static_rollout_gpus):
            return candidate
    return None


def default_sleep_level2_policy() -> OffloadPolicy:
    """Canonical colocated offload policy: full FSDP offload + vLLM sleep(level=2)."""
    return OffloadPolicy(
        name="full_offload_sleep_level2",
        offload_fsdp_optimizer=True,
        offload_fsdp_params=True,
        zero_grad_before_offload=True,
        vllm_sleep_level=SLEEP_LEVEL_DISCARD,
        two_stage_wake_up=True,
    )


def default_70b_4node_spec() -> ModelClusterSpec:
    """Canonical 70B dense GQA actor on 4 x 8x80 GiB nodes (FSDP=32, vLLM TP=4)."""
    return ModelClusterSpec(
        name="70B-4node-32x80GiB-FSDP32-TP4",
        params_billions=70.0,
        num_layers=80,
        total_gpus=32,
        gpus_per_node=8,
        hbm_gib_per_gpu=80.0,
        host_dram_gib_per_node=512.0,
        fsdp_size=32,
        rollout_tp=4,
    )


def default_70b_1node_spec() -> ModelClusterSpec:
    """Single-node 8x80 GiB 70B FSDP=8 attempt (optimizer shard alone exceeds HBM)."""
    return ModelClusterSpec(
        name="70B-1node-8x80GiB-FSDP8-TP8",
        params_billions=70.0,
        num_layers=80,
        total_gpus=8,
        gpus_per_node=8,
        hbm_gib_per_gpu=80.0,
        host_dram_gib_per_node=1024.0,
        fsdp_size=8,
        rollout_tp=8,
    )


def default_32b_1node_spec() -> ModelClusterSpec:
    """Single-node 8x80 GiB 32B FSDP=8, TP=4 (vLLM util=0.90 tests 2-stage wake)."""
    return ModelClusterSpec(
        name="32B-1node-8x80GiB-FSDP8-TP4",
        params_billions=32.0,
        num_layers=64,
        total_gpus=8,
        gpus_per_node=8,
        hbm_gib_per_gpu=80.0,
        host_dram_gib_per_node=512.0,
        fsdp_size=8,
        rollout_tp=4,
        train_activation_gib=10.0,
        eval_activation_gib=3.0,
        rollout_gpu_mem_util=0.90,
    )


def run_exercise1_suite() -> dict[str, Any]:
    """Run canonical Exercise 1 colocated HBM / Host-DRAM / PCIe scenarios."""
    spec_70b_4n = default_70b_4node_spec()
    spec_70b_1n = default_70b_1node_spec()
    spec_32b_1n = default_32b_1node_spec()

    pcie_pinned = PCIeLinkSpec(pinned_memory=True)
    pcie_pageable = PCIeLinkSpec(pinned_memory=False)
    sleep_l2_policy = default_sleep_level2_policy()
    single_stage_policy = OffloadPolicy(
        name="full_offload_sleep_level2_single_stage_wake",
        offload_fsdp_optimizer=True,
        offload_fsdp_params=True,
        zero_grad_before_offload=True,
        vllm_sleep_level=SLEEP_LEVEL_DISCARD,
        two_stage_wake_up=False,
    )

    policies = (
        OffloadPolicy(
            name="no_offload_no_sleep",
            offload_fsdp_optimizer=False,
            offload_fsdp_params=False,
            zero_grad_before_offload=True,
            vllm_sleep_level=SLEEP_DISABLED,
        ),
        OffloadPolicy(
            name="optimizer_offload_only_no_sleep",
            offload_fsdp_optimizer=True,
            offload_fsdp_params=False,
            zero_grad_before_offload=True,
            vllm_sleep_level=SLEEP_DISABLED,
        ),
        OffloadPolicy(
            name="full_offload_sleep_level1",
            offload_fsdp_optimizer=True,
            offload_fsdp_params=True,
            zero_grad_before_offload=True,
            vllm_sleep_level=SLEEP_LEVEL_OFFLOAD,
            two_stage_wake_up=True,
        ),
        sleep_l2_policy,
        single_stage_policy,
    )

    reports_70b_4n = [
        asdict(simulate_colocated_step(spec_70b_4n, pcie_pinned, p)) for p in policies
    ]
    return {
        "cluster_70b_4node": asdict(spec_70b_4n),
        "pcie_pinned": asdict(pcie_pinned),
        "policies_70b_4node_pinned": reports_70b_4n,
        "policy_70b_4node_sleep_level2_pageable": asdict(
            simulate_colocated_step(spec_70b_4n, pcie_pageable, sleep_l2_policy)
        ),
        "single_node_70b_fsdp8_collision": asdict(
            simulate_colocated_step(spec_70b_1n, pcie_pinned, sleep_l2_policy)
        ),
        "single_node_32b_two_stage_vs_single_stage": {
            "two_stage_wake": asdict(
                simulate_colocated_step(spec_32b_1n, pcie_pinned, sleep_l2_policy)
            ),
            "single_stage_wake": asdict(
                simulate_colocated_step(spec_32b_1n, pcie_pinned, single_stage_policy)
            ),
        },
    }


def run_exercise2_suite() -> dict[str, Any]:
    """Run canonical Exercise 2 Colocated vs Disaggregated throughput sweeps."""
    ex1_l2 = simulate_colocated_step(
        default_70b_4node_spec(),
        PCIeLinkSpec(pinned_memory=True),
        default_sleep_level2_policy(),
    )
    workload = ClusterWorkloadSpec(
        coloc_switch_seconds=ex1_l2.total_switch_seconds,
        lend_switch_seconds=ex1_l2.total_switch_seconds,
    )
    lengths = (256, 512, 1024, 2048, 4096, 8192)
    static_split_32_32 = sweep_response_lengths(
        workload, lengths, static_rollout_gpus=32
    )
    static_split_48_16 = sweep_response_lengths(
        workload, lengths, static_rollout_gpus=48
    )
    crossover_32_32 = find_drift_crossover_length(workload, static_rollout_gpus=32)

    low_tail_workload = ClusterWorkloadSpec(
        sync_tail_factor=1.05,
        async_tail_factor=1.05,
        coloc_switch_seconds=ex1_l2.total_switch_seconds,
        lend_switch_seconds=ex1_l2.total_switch_seconds,
    )
    crossover_low_tail_32_32 = find_drift_crossover_length(
        low_tail_workload, static_rollout_gpus=32
    )
    low_tail_sweep = sweep_response_lengths(
        low_tail_workload, lengths, static_rollout_gpus=32
    )

    return {
        "workload_spec": asdict(workload),
        "sweep_static_32R_32T": [asdict(item) for item in static_split_32_32],
        "sweep_static_48R_16T": [asdict(item) for item in static_split_48_16],
        "drift_crossover_len_32R_32T": crossover_32_32,
        "low_tail_drift_crossover_len_32R_32T": crossover_low_tail_32_32,
        "low_tail_sweep_32R_32T": [asdict(item) for item in low_tail_sweep],
    }
