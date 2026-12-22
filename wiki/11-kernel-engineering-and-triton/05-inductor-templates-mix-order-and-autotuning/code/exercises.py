"""Starter templates and typed contracts for section 11.05 exercises."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ArchFamily = Literal["ampere", "hopper", "blackwell", "rocm"]
EpilogueOp = Literal["none", "bias_silu_residual", "row_reduction"]


@dataclass(frozen=True)
class GemmProblem:
    """Problem specification for GEMM + optional epilogue fusion analysis."""

    m: int
    n: int
    k: int
    dtype_bytes: int = 2
    epilogue: EpilogueOp = "bias_silu_residual"
    epilogue_extra_reads_bytes: int = 0
    epilogue_writes_bytes: int = 0


@dataclass(frozen=True)
class DeviceTarget:
    """Hardware parameters for multi-architecture Inductor template selection."""

    name: str
    arch_family: ArchFamily
    cuda_arch_cc: int
    peak_tflops: float
    hbm_bw_gb_s: float
    sm_count: int
    smem_optin_bytes: int
    warp_size: int = 32
    supports_tma: bool = False
    supports_ws: bool = False


@dataclass(frozen=True)
class BackendPolicies:
    """Inductor autotune and backend policy flags."""

    backends: tuple[str, ...] = ("ATEN", "TRITON", "CUTLASS")
    cutlass_epilogue_fusion_enabled: bool = True
    epilogue_fusion: bool = True
    decompose_k_threshold: int = 30
    aten_compute_efficiency: float = 0.85
    triton_compute_efficiency: float = 0.72
    cutlass_compute_efficiency: float = 0.82
    hbm_efficiency: float = 0.85
    launch_overhead_us: float = 3.0


@dataclass(frozen=True)
class BackendCandidateResult:
    """Evaluated outcome for one GEMM backend choice."""

    backend: str
    template_name: str
    eligible: bool
    epilogue_fused: bool
    reason: str
    hbm_bytes: int
    saved_hbm_bytes: int
    estimated_time_us: float


@dataclass(frozen=True)
class GemmDispatchReport:
    """Summary of backend competition, fusion eligibility, and winner."""

    use_decompose_k: bool
    candidates: tuple[BackendCandidateResult, ...]
    winner_backend: str | None
    winner_time_us: float | None


@dataclass(frozen=True)
class MixOrderProblem:
    """Problem geometry for orthogonal row + column reduction fusion."""

    nrow: int
    ncol: int
    dtype_bytes: int = 2
    num_common_inputs: int = 2
    num_partial_outputs: int = 2
    row_groups: int = 1
    non_strict_mode: bool = False


@dataclass(frozen=True)
class MixOrderPlanResult:
    """Admission decision, RSPLIT_SIZE, workspace size, and traffic ledger."""

    admitted: bool
    reason: str
    split_size: int | None
    num_splits: int | None
    workspace_bytes: int
    unfused_hbm_bytes: int
    fused_hbm_bytes: int
    saved_hbm_bytes: int


@dataclass(frozen=True)
class GemmTileConfig:
    """Candidate GEMM tile configuration across CUDA and ROCm architectures."""

    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_warps: int
    epilogue_subtile: int = 1
    kpack: int = 1
    mfma_nonkdim: int = 16


@dataclass(frozen=True)
class PruneOptions:
    """Options controlling multi-architecture GEMM config pruning."""

    dtype_bytes: int = 2
    op_name: Literal["mm", "addmm"] = "mm"
    use_tma: bool = False
    check_smem: bool = True
    check_reg_spill: bool = True


@dataclass(frozen=True)
class ConfigPruneOutcome:
    """Pruning decision for a single GEMM tile configuration."""

    config: GemmTileConfig
    kept: bool
    rejection_reasons: tuple[str, ...]
    est_acc_regs_per_thread: int
    est_smem_bytes: int


@dataclass(frozen=True)
class ConfigPruneSummary:
    """Aggregate pruning summary across a candidate pool."""

    total_candidates: int
    kept_count: int
    rejected_by_reason: Mapping[str, int]
    outcomes: tuple[ConfigPruneOutcome, ...]


def make_h100_target() -> DeviceTarget:
    """Return representative NVIDIA H100 SXM hardware parameters."""
    return DeviceTarget(
        name="NVIDIA H100 SXM",
        arch_family="hopper",
        cuda_arch_cc=90,
        peak_tflops=989.0,
        hbm_bw_gb_s=3350.0,
        sm_count=132,
        smem_optin_bytes=232_448,
        warp_size=32,
        supports_tma=True,
        supports_ws=False,
    )


def make_a100_target() -> DeviceTarget:
    """Return representative NVIDIA A100 SXM4 hardware parameters."""
    return DeviceTarget(
        name="NVIDIA A100 SXM4",
        arch_family="ampere",
        cuda_arch_cc=80,
        peak_tflops=312.0,
        hbm_bw_gb_s=2039.0,
        sm_count=108,
        smem_optin_bytes=166_912,
        warp_size=32,
        supports_tma=False,
        supports_ws=False,
    )


def make_b200_target() -> DeviceTarget:
    """Return representative NVIDIA B200 Blackwell hardware parameters."""
    return DeviceTarget(
        name="NVIDIA B200",
        arch_family="blackwell",
        cuda_arch_cc=100,
        peak_tflops=2250.0,
        hbm_bw_gb_s=8000.0,
        sm_count=148,
        smem_optin_bytes=232_448,
        warp_size=32,
        supports_tma=True,
        supports_ws=True,
    )


def make_mi300x_target() -> DeviceTarget:
    """Return representative AMD MI300X CDNA3 hardware parameters."""
    return DeviceTarget(
        name="AMD MI300X (CDNA3)",
        arch_family="rocm",
        cuda_arch_cc=0,
        peak_tflops=1307.0,
        hbm_bw_gb_s=5300.0,
        sm_count=304,
        smem_optin_bytes=65_536,
        warp_size=64,
        supports_tma=False,
        supports_ws=False,
    )


def plan_gemm_epilogue_and_backends(
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> GemmDispatchReport:
    """Exercise 1: Evaluate decompose_k, backend gating, and latency."""
    raise NotImplementedError("Implement Exercise 1 in answers.py or your solution.")


def plan_mix_order_reduction(
    problem: MixOrderProblem,
    sm_count: int,
    *,
    is_gpu: bool = True,
    is_rocm: bool = False,
    cpp_wrapper: bool = False,
) -> MixOrderPlanResult:
    """Exercise 2A: Evaluate Mix-Order Reduction gates, RSPLIT_SIZE, and HBM traffic."""
    raise NotImplementedError("Implement Exercise 2A in answers.py or your solution.")


def prune_gemm_configs(
    configs: tuple[GemmTileConfig, ...],
    target: DeviceTarget,
    options: PruneOptions | None = None,
) -> ConfigPruneSummary:
    """Exercise 2B: Prune GEMM tile configs using Inductor's multi-arch rules."""
    raise NotImplementedError("Implement Exercise 2B in answers.py or your solution.")
