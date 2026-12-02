"""Starter specifications and function signatures for Section 10.02 exercises.

Exercise 1: Colocated RL HBM + Host-DRAM + PCIe Offload Switch Simulator.
Exercise 2: Colocated vs Disaggregated Cluster Step-Throughput Comparator.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

GIB_BYTES: Final[int] = 1024**3

SleepLevel = Literal[0, 1, 2]
SLEEP_DISABLED: Final[SleepLevel] = 0
SLEEP_LEVEL_OFFLOAD: Final[SleepLevel] = 1
SLEEP_LEVEL_DISCARD: Final[SleepLevel] = 2
VALID_SLEEP_LEVELS: Final[tuple[SleepLevel, ...]] = (
    SLEEP_DISABLED,
    SLEEP_LEVEL_OFFLOAD,
    SLEEP_LEVEL_DISCARD,
)

BottleneckKind = Literal["rollout", "train", "balanced"]
StrategyName = Literal[
    "colocated_sync",
    "disagg_sync_static",
    "disagg_async_static",
    "disagg_async_hybrid_lend",
    "disagg_async_oracle",
]


def require_finite_positive(value: float, name: str) -> float:
    """Validate that value is a finite real number strictly greater than zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return numeric


def require_finite_non_negative(value: float, name: str) -> float:
    """Validate that value is a finite real number greater than or equal to zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return numeric


def require_finite_unit_interval(value: float, name: str) -> float:
    """Validate that value is finite and lies in (0, 1]."""
    numeric = require_finite_positive(value, name)
    if numeric > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return numeric


def require_finite_at_least_one(value: float, name: str) -> float:
    """Validate that value is finite and >= 1.0."""
    numeric = require_finite_positive(value, name)
    if numeric < 1.0:
        raise ValueError(f"{name} must be finite and >= 1.0, got {value!r}")
    return numeric


def require_positive_int(value: int, name: str) -> int:
    """Validate that value is a strictly positive int (rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def require_int_in_range(value: int, name: str, low: int, high: int) -> int:
    """Validate that value is an int (rejecting bool) within [low, high]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if not (low <= value <= high):
        raise ValueError(f"{name} must be in [{low}, {high}], got {value!r}")
    return value


@dataclass(frozen=True)
class ModelClusterSpec:
    """Hardware and model memory parameters for a colocated FSDP + vLLM RL cluster."""

    name: str
    params_billions: float
    num_layers: int
    total_gpus: int
    gpus_per_node: int
    hbm_gib_per_gpu: float
    host_dram_gib_per_node: float
    fsdp_size: int
    rollout_tp: int
    train_param_bytes: float = 2.0
    train_grad_bytes: float = 2.0
    train_optim_bytes: float = 12.0
    rollout_weight_bytes: float = 2.0
    fsdp_allgather_prefetch_layers: int = 2
    train_activation_gib: float = 16.0
    eval_activation_gib: float = 4.0
    rollout_gpu_mem_util: float = 0.85
    rollout_runtime_cudagraph_gib: float = 2.5
    cuda_nccl_base_gib: float = 6.0
    weight_sync_bucket_gib: float = 0.5
    host_os_ray_overhead_gib: float = 64.0
    extra_host_models_gib_per_node: float = 0.0

    def __post_init__(self) -> None:
        require_finite_positive(self.params_billions, "params_billions")
        require_positive_int(self.num_layers, "num_layers")
        require_positive_int(self.total_gpus, "total_gpus")
        require_positive_int(self.gpus_per_node, "gpus_per_node")
        if self.total_gpus % self.gpus_per_node != 0:
            raise ValueError("total_gpus must be divisible by gpus_per_node")
        require_finite_positive(self.hbm_gib_per_gpu, "hbm_gib_per_gpu")
        require_finite_positive(self.host_dram_gib_per_node, "host_dram_gib_per_node")
        require_int_in_range(self.fsdp_size, "fsdp_size", 1, self.total_gpus)
        if self.total_gpus % self.fsdp_size != 0:
            raise ValueError("total_gpus must be divisible by fsdp_size")
        require_int_in_range(self.rollout_tp, "rollout_tp", 1, self.gpus_per_node)
        if self.gpus_per_node % self.rollout_tp != 0:
            raise ValueError("gpus_per_node must be divisible by rollout_tp")
        require_finite_unit_interval(self.rollout_gpu_mem_util, "rollout_gpu_mem_util")
        require_int_in_range(
            self.fsdp_allgather_prefetch_layers,
            "fsdp_allgather_prefetch_layers",
            1,
            self.num_layers,
        )
        for field_name in (
            "train_param_bytes",
            "train_grad_bytes",
            "train_optim_bytes",
            "rollout_weight_bytes",
            "train_activation_gib",
            "eval_activation_gib",
            "rollout_runtime_cudagraph_gib",
            "cuda_nccl_base_gib",
            "weight_sync_bucket_gib",
            "host_os_ray_overhead_gib",
            "extra_host_models_gib_per_node",
        ):
            require_finite_non_negative(getattr(self, field_name), field_name)


@dataclass(frozen=True)
class PCIeLinkSpec:
    """Host-to-Device / Device-to-Host PCIe interconnect and switching overheads."""

    per_gpu_pinned_gib_s: float = 24.0
    sockets_per_node: int = 2
    socket_dram_bw_cap_gib_s: float = 64.0
    pinned_memory: bool = True
    pageable_efficiency: float = 0.5
    vmm_and_barrier_fixed_s: float = 1.5
    nvlink_weight_sync_s: float = 1.0

    def __post_init__(self) -> None:
        require_finite_positive(self.per_gpu_pinned_gib_s, "per_gpu_pinned_gib_s")
        require_finite_positive(
            self.socket_dram_bw_cap_gib_s, "socket_dram_bw_cap_gib_s"
        )
        require_positive_int(self.sockets_per_node, "sockets_per_node")
        require_finite_unit_interval(self.pageable_efficiency, "pageable_efficiency")
        require_finite_non_negative(
            self.vmm_and_barrier_fixed_s, "vmm_and_barrier_fixed_s"
        )
        require_finite_non_negative(self.nvlink_weight_sync_s, "nvlink_weight_sync_s")


@dataclass(frozen=True)
class OffloadPolicy:
    """Colocated offload and vLLM sleep-mode policy."""

    name: str
    offload_fsdp_optimizer: bool
    offload_fsdp_params: bool
    zero_grad_before_offload: bool
    vllm_sleep_level: SleepLevel
    two_stage_wake_up: bool = True
    keep_params_between_eval_and_train: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.vllm_sleep_level, bool)
            or self.vllm_sleep_level not in VALID_SLEEP_LEVELS
        ):
            raise ValueError(
                "vllm_sleep_level must be 0 (awake), 1 (offload), or 2 (discard)"
            )


@dataclass(frozen=True)
class ColocatedMemoryReport:
    """Detailed per-phase HBM, Host DRAM, and PCIe switch report for one policy."""

    policy_name: str
    fsdp_param_gib: float
    fsdp_grad_gib: float
    fsdp_optim_gib: float
    fsdp_allgather_gib: float
    vllm_weight_gib: float
    vllm_kv_cache_gib: float
    rollout_hbm_gib: float
    logprob_hbm_gib: float
    train_hbm_gib: float
    sync_stage_a_hbm_gib: float
    sync_stage_b_hbm_gib: float
    peak_hbm_gib: float
    hbm_oom: bool
    host_backup_gib_per_gpu: float
    peak_host_dram_gib_per_node: float
    host_dram_oom: bool
    effective_pcie_gib_s_per_gpu: float
    pcie_transfer_gib_per_gpu: float
    pcie_copy_seconds: float
    total_switch_seconds: float


@dataclass(frozen=True)
class ClusterWorkloadSpec:
    """Cluster sizing, throughput rates, and switching overheads for Exercise 2."""

    total_gpus: int = 64
    tp_granularity: int = 4
    prompts_per_step: int = 64
    group_size: int = 8
    prompt_len: int = 1024
    ppo_epochs: int = 1
    prefill_tok_per_s_per_gpu: float = 1800.0
    decode_tok_per_s_per_gpu: float = 140.0
    train_tok_per_s_per_gpu: float = 530.0
    sync_tail_factor: float = 1.40
    async_tail_factor: float = 1.05
    coloc_switch_seconds: float = 6.38
    disagg_sync_seconds: float = 1.50
    lend_switch_seconds: float = 6.38

    def __post_init__(self) -> None:
        require_positive_int(self.total_gpus, "total_gpus")
        require_positive_int(self.tp_granularity, "tp_granularity")
        if self.total_gpus % self.tp_granularity != 0:
            raise ValueError("total_gpus must be divisible by tp_granularity")
        if self.total_gpus < 2 * self.tp_granularity:
            raise ValueError(
                "total_gpus must accommodate at least one rollout and one train unit"
            )
        require_positive_int(self.prompts_per_step, "prompts_per_step")
        require_positive_int(self.group_size, "group_size")
        require_positive_int(self.prompt_len, "prompt_len")
        require_positive_int(self.ppo_epochs, "ppo_epochs")
        for rate_name in (
            "prefill_tok_per_s_per_gpu",
            "decode_tok_per_s_per_gpu",
            "train_tok_per_s_per_gpu",
        ):
            require_finite_positive(getattr(self, rate_name), rate_name)
        require_finite_at_least_one(self.sync_tail_factor, "sync_tail_factor")
        require_finite_at_least_one(self.async_tail_factor, "async_tail_factor")
        for overhead_name in (
            "coloc_switch_seconds",
            "disagg_sync_seconds",
            "lend_switch_seconds",
        ):
            require_finite_non_negative(getattr(self, overhead_name), overhead_name)


@dataclass(frozen=True)
class StrategyComparison:
    """Step-time and utilization comparison at one response length."""

    response_len: int
    static_rollout_gpus: int
    static_train_gpus: int
    coloc_sync_s: float
    disagg_sync_static_s: float
    disagg_sync_optimal_s: float
    disagg_async_static_s: float
    disagg_async_static_bottleneck: BottleneckKind
    disagg_async_static_idle_gpu_frac: float
    disagg_async_oracle_s: float
    oracle_rollout_gpus: int
    oracle_train_gpus: int
    hybrid_lend_triggered: bool
    hybrid_lend_benefit_s: float
    disagg_async_hybrid_lend_s: float
    best_strategy: StrategyName


def effective_pcie_bw_per_gpu(spec: ModelClusterSpec, pcie: PCIeLinkSpec) -> float:
    """Compute effective per-GPU PCIe DMA bandwidth under per-socket contention."""
    raise NotImplementedError("Implement effective_pcie_bw_per_gpu in answers.py")


def simulate_colocated_step(
    spec: ModelClusterSpec,
    pcie: PCIeLinkSpec,
    policy: OffloadPolicy,
) -> ColocatedMemoryReport:
    """Simulate per-phase HBM peak, Host DRAM peak, and PCIe switching latency."""
    raise NotImplementedError("Implement simulate_colocated_step in answers.py")


def workload_gpu_seconds(
    spec: ClusterWorkloadSpec,
    response_len: int,
    tail_factor: float,
) -> tuple[float, float]:
    """Return (rollout_gpu_seconds, train_gpu_seconds) for one RL step."""
    raise NotImplementedError("Implement workload_gpu_seconds in answers.py")


def evaluate_strategies(
    spec: ClusterWorkloadSpec,
    response_len: int,
    static_rollout_gpus: int,
) -> StrategyComparison:
    """Compare colocated sync, disagg sync, static/oracle async, and hybrid lend."""
    raise NotImplementedError("Implement evaluate_strategies in answers.py")


def sweep_response_lengths(
    spec: ClusterWorkloadSpec,
    response_lengths: Sequence[int],
    static_rollout_gpus: int,
) -> tuple[StrategyComparison, ...]:
    """Evaluate all placement strategies across a list of response lengths."""
    raise NotImplementedError("Implement sweep_response_lengths in answers.py")


def find_drift_crossover_length(
    spec: ClusterWorkloadSpec,
    static_rollout_gpus: int,
    min_len: int = 64,
    max_len: int = 16384,
) -> int | None:
    """Find smallest rollout-bound response length where static disagg loses."""
    raise NotImplementedError("Implement find_drift_crossover_length in answers.py")
