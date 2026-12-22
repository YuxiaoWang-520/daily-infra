"""Reference solutions and live PyTorch CPU probe for section 11.05."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypedDict

from exercises import (
    BackendCandidateResult,
    BackendPolicies,
    ConfigPruneOutcome,
    ConfigPruneSummary,
    DeviceTarget,
    GemmDispatchReport,
    GemmProblem,
    GemmTileConfig,
    MixOrderPlanResult,
    MixOrderProblem,
    PruneOptions,
)

MIX_ORDER_MIN_TOTAL_ELEMS = 5 * 2**20
MIX_ORDER_MIN_ROWS = 4096
MIX_ORDER_MAX_COLS = 16384
ROW_GROUPS_MIN_COLS_16BIT = 64
ROW_GROUPS_MIN_COLS_32BIT = 32
ROW_GROUPS_MIN_OUTPUTS = 1024
MAX_ACC_REGS_PER_THREAD = 255
SMEM_BARRIER_OVERHEAD_BYTES = 128
FP32_BYTES = 4
BITS_PER_BYTE = 8
TMA_EPILOGUE_PAD_BITS = 128
ROCM_WAVE_ELEMS = 256
CDNA_MFMA_KDIM_16BIT = 16
CDNA_MFMA_KDIM_32BIT = 4
CDNA_MFMA_NONKDIM_32_16BIT = 8
VALID_MFMA_NONKDIMS = frozenset({0, 16, 32})
CUTLASS_SUPPORTED_CUDA_CCS = frozenset({80, 86, 89, 90, 100, 101, 103})


@dataclass(frozen=True)
class _GemmGeometry:
    """Precomputed FLOPs and HBM byte terms shared across backend evaluators."""

    flops: int
    gemm_reads: int
    c_bytes: int
    unfused_hbm_bytes: int


class PyTorchProbePayload(TypedDict):
    """Live PyTorch CPU fusion and backend-choice probe output."""

    torch_version: str
    default_max_autotune_backends: str
    epilogue_fusion_enabled: bool
    mix_order_reduction_enabled: bool
    probe1_extern_barrier_detected: bool
    probe2_no_valid_choices_error: str


def _ceildiv(a: int, b: int) -> int:
    """Return ceil(a / b) for positive integers."""
    return (a + b - 1) // b


def _last_power_of_2(n: int) -> int:
    """Return the largest power of 2 <= n, or 0 if n <= 0."""
    if n <= 0:
        return 0
    return 1 << (n.bit_length() - 1)


def _next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n (at least 1)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _roofline_time_us(
    flops: int,
    hbm_bytes: int,
    target: DeviceTarget,
    compute_eff: float,
    policies: BackendPolicies,
) -> float:
    """Estimate kernel latency in microseconds using a bounded Roofline model."""
    compute_us = (
        0.0 if flops == 0 else (flops / (target.peak_tflops * 1e12 * compute_eff)) * 1e6
    )
    memory_us = (hbm_bytes / (target.hbm_bw_gb_s * 1e9 * policies.hbm_efficiency)) * 1e6
    return max(compute_us, memory_us) + policies.launch_overhead_us


def _select_triton_template_name(target: DeviceTarget) -> str:
    """Pick the highest-tier Triton GEMM template for a hardware target."""
    if target.arch_family == "rocm":
        return (
            "persistent_tdm_mm_template"
            if target.supports_tma
            else "triton_mm_template"
        )
    if target.arch_family == "blackwell" and target.supports_tma and target.supports_ws:
        return "blackwell_ws_persistent_tma_mm_template"
    if target.arch_family == "hopper" and target.supports_tma:
        return "persistent_tma_mm_template"
    return "triton_mm_template"


def _evaluate_unfused_gemm(
    backend: str,
    template_base: str,
    compute_eff: float,
    reason_with_epilogue: str,
    geom: _GemmGeometry,
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> BackendCandidateResult:
    """Evaluate standalone GEMM or two-kernel GEMM + separate epilogue."""
    k1_bytes = geom.gemm_reads + geom.c_bytes
    t_k1 = _roofline_time_us(geom.flops, k1_bytes, target, compute_eff, policies)
    if problem.epilogue == "none":
        return BackendCandidateResult(
            backend=backend,
            template_name=template_base,
            eligible=True,
            epilogue_fused=False,
            reason=f"standalone {backend} GEMM (no epilogue)",
            hbm_bytes=k1_bytes,
            saved_hbm_bytes=0,
            estimated_time_us=round(t_k1, 4),
        )
    k2_bytes = (
        geom.c_bytes
        + problem.epilogue_extra_reads_bytes
        + problem.epilogue_writes_bytes
    )
    t_k2 = _roofline_time_us(0, k2_bytes, target, 1.0, policies)
    return BackendCandidateResult(
        backend=backend,
        template_name=f"{template_base} + separate_epilogue",
        eligible=True,
        epilogue_fused=False,
        reason=reason_with_epilogue,
        hbm_bytes=k1_bytes + k2_bytes,
        saved_hbm_bytes=0,
        estimated_time_us=round(t_k1 + t_k2, 4),
    )


def _evaluate_fused_gemm(
    backend: str,
    template_name: str,
    compute_eff: float,
    reason: str,
    geom: _GemmGeometry,
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> BackendCandidateResult:
    """Evaluate a fused GEMM + epilogue template avoiding intermediate HBM traffic."""
    fused_bytes = (
        geom.gemm_reads
        + problem.epilogue_extra_reads_bytes
        + problem.epilogue_writes_bytes
    )
    t_us = _roofline_time_us(geom.flops, fused_bytes, target, compute_eff, policies)
    return BackendCandidateResult(
        backend=backend,
        template_name=template_name,
        eligible=True,
        epilogue_fused=True,
        reason=reason,
        hbm_bytes=fused_bytes,
        saved_hbm_bytes=geom.unfused_hbm_bytes - fused_bytes,
        estimated_time_us=round(t_us, 4),
    )


def _reject_cutlass(reason: str) -> BackendCandidateResult:
    """Construct an ineligible CUTLASS candidate record."""
    return BackendCandidateResult(
        backend="CUTLASS",
        template_name="CUTLASS3xGemmTemplate",
        eligible=False,
        epilogue_fused=False,
        reason=reason,
        hbm_bytes=0,
        saved_hbm_bytes=0,
        estimated_time_us=float("inf"),
    )


def _evaluate_triton_candidate(
    geom: _GemmGeometry,
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> BackendCandidateResult:
    """Evaluate TritonTemplate GEMM with inline store_output or GemmReductionPlan."""
    template_name = _select_triton_template_name(target)
    if problem.epilogue != "none" and policies.epilogue_fusion:
        return _evaluate_fused_gemm(
            "TRITON",
            template_name,
            policies.triton_compute_efficiency,
            "TritonTemplateBuffer fused epilogue via store_output",
            geom,
            problem,
            target,
            policies,
        )
    return _evaluate_unfused_gemm(
        "TRITON",
        template_name,
        policies.triton_compute_efficiency,
        "epilogue_fusion disabled; separate epilogue kernel",
        geom,
        problem,
        target,
        policies,
    )


def _evaluate_cutlass_candidate(
    geom: _GemmGeometry,
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> BackendCandidateResult:
    """Evaluate CUTLASS 3.x GEMM template and SM90+ EVT epilogue fusion."""
    if target.arch_family == "rocm":
        return _reject_cutlass("rejected: CUTLASS backend disabled on ROCm")
    if target.cuda_arch_cc not in CUTLASS_SUPPORTED_CUDA_CCS:
        return _reject_cutlass(f"rejected: unsupported CUDA CC {target.cuda_arch_cc}")
    if problem.dtype_bytes not in (1, 2):
        return _reject_cutlass(
            "rejected: FP32 output not supported in CUTLASS template"
        )

    evt_eligible = (
        problem.epilogue == "bias_silu_residual"
        and policies.epilogue_fusion
        and policies.cutlass_epilogue_fusion_enabled
        and target.cuda_arch_cc >= 90
        and target.supports_tma
    )
    if evt_eligible:
        return _evaluate_fused_gemm(
            "CUTLASS",
            "CUTLASS3xGemmTemplate + EVT",
            policies.cutlass_compute_efficiency,
            "SM90+ TMA EVT epilogue fusion enabled",
            geom,
            problem,
            target,
            policies,
        )

    if problem.epilogue == "row_reduction":
        fallback = "EVT rejects reduction epilogue; separate reduction kernel"
    elif target.cuda_arch_cc < 90 or not target.supports_tma:
        fallback = "EVT requires SM90+ with TMA; separate epilogue kernel"
    else:
        fallback = "cutlass_epilogue_fusion_enabled is False; separate epilogue"
    return _evaluate_unfused_gemm(
        "CUTLASS",
        "CUTLASS3xGemmTemplate",
        policies.cutlass_compute_efficiency,
        fallback,
        geom,
        problem,
        target,
        policies,
    )


def _validate_gemm_inputs(
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> None:
    """Validate Exercise 1 problem, hardware target, and policy parameters."""
    if problem.m <= 0 or problem.n <= 0 or problem.k <= 0 or problem.dtype_bytes <= 0:
        raise ValueError("problem dimensions and dtype_bytes must be positive")
    if problem.epilogue_extra_reads_bytes < 0 or problem.epilogue_writes_bytes < 0:
        raise ValueError("epilogue byte counts must be non-negative")
    if (
        target.peak_tflops <= 0
        or target.hbm_bw_gb_s <= 0
        or target.sm_count <= 0
        or target.smem_optin_bytes <= 0
        or target.warp_size <= 0
    ):
        raise ValueError("target hardware metrics must be positive")
    if (
        policies.decompose_k_threshold <= 0
        or policies.aten_compute_efficiency <= 0
        or policies.triton_compute_efficiency <= 0
        or policies.cutlass_compute_efficiency <= 0
        or policies.hbm_efficiency <= 0
        or policies.launch_overhead_us < 0
    ):
        raise ValueError("policy efficiencies/threshold must be > 0 and launch >= 0")


def plan_gemm_epilogue_and_backends(
    problem: GemmProblem,
    target: DeviceTarget,
    policies: BackendPolicies,
) -> GemmDispatchReport:
    """Exercise 1: Evaluate decompose_k, backend gating, and latency."""
    _validate_gemm_inputs(problem, target, policies)
    use_decompose_k = (
        problem.k >= policies.decompose_k_threshold * problem.m
        and problem.k >= policies.decompose_k_threshold * problem.n
    )
    c_bytes = problem.m * problem.n * problem.dtype_bytes
    gemm_reads = (problem.m * problem.k + problem.k * problem.n) * problem.dtype_bytes
    unfused_bytes = (
        gemm_reads + c_bytes
        if problem.epilogue == "none"
        else gemm_reads
        + 2 * c_bytes
        + problem.epilogue_extra_reads_bytes
        + problem.epilogue_writes_bytes
    )
    geom = _GemmGeometry(
        flops=2 * problem.m * problem.n * problem.k,
        gemm_reads=gemm_reads,
        c_bytes=c_bytes,
        unfused_hbm_bytes=unfused_bytes,
    )

    candidates: list[BackendCandidateResult] = []
    seen_backends: set[str] = set()
    for raw_backend in policies.backends:
        backend = raw_backend.upper()
        if backend in seen_backends:
            continue
        seen_backends.add(backend)
        if backend == "ATEN":
            candidates.append(
                _evaluate_unfused_gemm(
                    "ATEN",
                    "aten_mm",
                    policies.aten_compute_efficiency,
                    "ExternKernel blocks Scheduler vertical fusion; extra C write+read",
                    geom,
                    problem,
                    target,
                    policies,
                )
            )
        elif backend == "TRITON":
            candidates.append(
                _evaluate_triton_candidate(geom, problem, target, policies)
            )
        elif backend == "CUTLASS":
            candidates.append(
                _evaluate_cutlass_candidate(geom, problem, target, policies)
            )
        else:
            candidates.append(
                BackendCandidateResult(
                    backend=backend,
                    template_name="unknown",
                    eligible=False,
                    epilogue_fused=False,
                    reason=f"unsupported backend {backend}",
                    hbm_bytes=0,
                    saved_hbm_bytes=0,
                    estimated_time_us=float("inf"),
                )
            )

    eligible_list = [c for c in candidates if c.eligible]
    if not eligible_list:
        return GemmDispatchReport(
            use_decompose_k=use_decompose_k,
            candidates=tuple(candidates),
            winner_backend=None,
            winner_time_us=None,
        )
    winner = min(eligible_list, key=lambda c: c.estimated_time_us)
    return GemmDispatchReport(
        use_decompose_k=use_decompose_k,
        candidates=tuple(candidates),
        winner_backend=winner.backend,
        winner_time_us=winner.estimated_time_us,
    )


def compute_mix_order_split_size(
    nrow: int,
    sm_count: int,
    row_groups: int = 1,
) -> int:
    """Compute RSPLIT_SIZE matching simd.py::_mix_order_split_size."""
    if nrow <= 0 or sm_count <= 0 or row_groups <= 0:
        raise ValueError("nrow, sm_count, and row_groups must be positive")
    if row_groups > 1 and nrow % row_groups != 0:
        raise ValueError("nrow must be divisible by row_groups")
    programs_per_sm, min_split, max_split, max_group_splits = 8, 16, 128, 128
    split_size = max(_last_power_of_2(nrow // (sm_count * programs_per_sm)), min_split)
    if row_groups > 1:
        rows_per_group = nrow // row_groups
        group_split = _next_power_of_2(_ceildiv(rows_per_group, max_group_splits))
        split_size = max(split_size, group_split)
    return min(split_size, max_split)


def _check_mix_order_admission(
    problem: MixOrderProblem,
    *,
    is_gpu: bool,
    is_rocm: bool,
    cpp_wrapper: bool,
) -> str | None:
    """Return rejection reason if Mix-Order Reduction gates fail, else None."""
    if not is_gpu or cpp_wrapper:
        return "rejected: requires GPU backend without cpp_wrapper"
    if problem.row_groups > 1:
        if is_rocm:
            return "rejected: row_groups mode runs only on NVIDIA GPUs"
        min_cols = (
            ROW_GROUPS_MIN_COLS_16BIT
            if problem.dtype_bytes <= 2
            else ROW_GROUPS_MIN_COLS_32BIT
        )
        if problem.ncol < min_cols or (
            problem.row_groups * problem.ncol < ROW_GROUPS_MIN_OUTPUTS
        ):
            return "rejected: row_groups output shape below profitability threshold"
    if problem.ncol > MIX_ORDER_MAX_COLS:
        return "rejected: ncol > 16384 exceeds persistent reduction limit"
    if not problem.non_strict_mode:
        if problem.nrow * problem.ncol < MIX_ORDER_MIN_TOTAL_ELEMS:
            return "rejected: nrow*ncol < 5*2^20 (likely fits in L2 cache)"
        if problem.nrow < MIX_ORDER_MIN_ROWS:
            return "rejected: nrow < 4096 (insufficient rows to split)"
    return None


def plan_mix_order_reduction(
    problem: MixOrderProblem,
    sm_count: int,
    *,
    is_gpu: bool = True,
    is_rocm: bool = False,
    cpp_wrapper: bool = False,
) -> MixOrderPlanResult:
    """Exercise 2A: Evaluate Mix-Order Reduction gates, RSPLIT_SIZE, and HBM traffic."""
    if problem.nrow <= 0 or problem.ncol <= 0 or problem.dtype_bytes <= 0:
        raise ValueError("problem dimensions and dtype_bytes must be positive")
    if problem.num_common_inputs <= 0 or problem.num_partial_outputs <= 0:
        raise ValueError("num_common_inputs and num_partial_outputs must be positive")
    if problem.row_groups <= 0 or sm_count <= 0:
        raise ValueError("row_groups and sm_count must be positive")
    if problem.row_groups > 1 and problem.nrow % problem.row_groups != 0:
        raise ValueError("nrow must be divisible by row_groups")

    common_bytes = (
        problem.num_common_inputs * problem.nrow * problem.ncol * problem.dtype_bytes
    )
    row_out_bytes = problem.nrow * problem.dtype_bytes
    col_out_bytes = (
        problem.num_partial_outputs
        * problem.row_groups
        * problem.ncol
        * problem.dtype_bytes
    )
    unfused_bytes = 2 * common_bytes + row_out_bytes + col_out_bytes

    rejection = _check_mix_order_admission(
        problem, is_gpu=is_gpu, is_rocm=is_rocm, cpp_wrapper=cpp_wrapper
    )
    if rejection is not None:
        return MixOrderPlanResult(
            admitted=False,
            reason=rejection,
            split_size=None,
            num_splits=None,
            workspace_bytes=0,
            unfused_hbm_bytes=unfused_bytes,
            fused_hbm_bytes=unfused_bytes,
            saved_hbm_bytes=0,
        )

    split_size = compute_mix_order_split_size(
        problem.nrow, sm_count, problem.row_groups
    )
    num_splits = _ceildiv(problem.nrow // problem.row_groups, split_size)
    workspace_bytes = (
        problem.num_partial_outputs
        * problem.ncol
        * problem.row_groups
        * num_splits
        * FP32_BYTES
    )
    fused_bytes = common_bytes + row_out_bytes + 2 * workspace_bytes + col_out_bytes
    return MixOrderPlanResult(
        admitted=True,
        reason="admitted: orthogonal reductions fused with FP32 partial workspace",
        split_size=split_size,
        num_splits=num_splits,
        workspace_bytes=workspace_bytes,
        unfused_hbm_bytes=unfused_bytes,
        fused_hbm_bytes=fused_bytes,
        saved_hbm_bytes=unfused_bytes - fused_bytes,
    )


def build_exhaustive_gemm_configs() -> tuple[GemmTileConfig, ...]:
    """Build the 1,875-entry Cartesian product used in EXHAUSTIVE GEMM search."""
    return tuple(
        GemmTileConfig(block_m=bm, block_n=bn, block_k=bk, num_stages=ns, num_warps=nw)
        for bm, bn, bk in itertools.product((16, 32, 64, 128, 256), repeat=3)
        for ns in (1, 2, 3, 4, 5)
        for nw in (2, 4, 8)
    )


def estimate_gemm_shared_mem_bytes(
    cfg: GemmTileConfig,
    dtype_bytes: int,
    *,
    has_sm_layout_conversion: bool,
    layout_conversion_byte_size: int,
) -> int:
    """Estimate CTA shared memory matching heuristics/template/triton.py."""
    if dtype_bytes <= 0 or cfg.num_stages <= 0 or cfg.epilogue_subtile <= 0:
        raise ValueError("dtype_bytes, num_stages, and epilogue_subtile must be > 0")
    if layout_conversion_byte_size <= 0:
        raise ValueError("layout_conversion_byte_size must be positive")
    shared_mem_loads = dtype_bytes * (
        cfg.block_m * cfg.block_k + cfg.block_n * cfg.block_k
    )
    shared_mem_epilogue = 0
    if has_sm_layout_conversion:
        eff_bn = _ceildiv(cfg.block_n, cfg.epilogue_subtile)
        max_padding = TMA_EPILOGUE_PAD_BITS // (
            layout_conversion_byte_size * BITS_PER_BYTE
        )
        shared_mem_epilogue = (
            layout_conversion_byte_size * cfg.block_m * (eff_bn + max_padding)
        )
    return (
        shared_mem_loads * cfg.num_stages
        + shared_mem_epilogue
        + (SMEM_BARRIER_OVERHEAD_BYTES)
    )


def _cdna_mfma_kdim(dtype_bytes: int, mfma_nonkdim: int) -> int:
    """Return CDNA MFMA K-extent for 16-bit vs 32-bit operands."""
    if dtype_bytes <= 2:
        return (
            CDNA_MFMA_KDIM_16BIT if mfma_nonkdim != 32 else CDNA_MFMA_NONKDIM_32_16BIT
        )
    return CDNA_MFMA_KDIM_32BIT


def _check_single_config(
    cfg: GemmTileConfig,
    target: DeviceTarget,
    options: PruneOptions,
) -> ConfigPruneOutcome:
    """Validate and evaluate one GEMM tile configuration against pruning rules."""
    if (
        cfg.block_m <= 0
        or cfg.block_n <= 0
        or cfg.block_k <= 0
        or cfg.num_warps <= 0
        or cfg.num_stages <= 0
        or cfg.epilogue_subtile <= 0
        or cfg.kpack <= 0
        or cfg.mfma_nonkdim not in VALID_MFMA_NONKDIMS
    ):
        raise ValueError("invalid GemmTileConfig parameters")

    has_sm_conv = options.use_tma and target.arch_family in ("hopper", "blackwell")
    conv_bytes = FP32_BYTES if options.op_name == "addmm" else options.dtype_bytes
    est_regs = math.ceil(
        (cfg.block_m * cfg.block_n) / (cfg.num_warps * target.warp_size)
    )
    est_smem = estimate_gemm_shared_mem_bytes(
        cfg,
        options.dtype_bytes,
        has_sm_layout_conversion=has_sm_conv,
        layout_conversion_byte_size=conv_bytes,
    )

    reasons: list[str] = []
    if options.use_tma and target.arch_family != "rocm" and cfg.num_warps == 2:
        reasons.append("tma_num_warps_2")
    if target.arch_family == "blackwell" and options.use_tma and cfg.block_m < 64:
        reasons.append("blackwell_mma_block_m_lt_64")
    if target.arch_family == "rocm":
        kdim = _cdna_mfma_kdim(options.dtype_bytes, cfg.mfma_nonkdim)
        if cfg.kpack > 1 and cfg.block_k < cfg.kpack * kdim:
            reasons.append("rocm_kpack_underfills_mfma")
        if cfg.num_warps > max(1, (cfg.block_m * cfg.block_n) // ROCM_WAVE_ELEMS):
            reasons.append("rocm_warps_exceed_tile_capacity")
    if options.check_reg_spill and est_regs > MAX_ACC_REGS_PER_THREAD:
        reasons.append("acc_register_spill_gt_255")
    if options.check_smem and est_smem > target.smem_optin_bytes:
        reasons.append("exceeds_optin_smem")

    return ConfigPruneOutcome(
        config=cfg,
        kept=len(reasons) == 0,
        rejection_reasons=tuple(reasons),
        est_acc_regs_per_thread=est_regs,
        est_smem_bytes=est_smem,
    )


def prune_gemm_configs(
    configs: tuple[GemmTileConfig, ...],
    target: DeviceTarget,
    options: PruneOptions | None = None,
) -> ConfigPruneSummary:
    """Exercise 2B: Prune GEMM tile configs using Inductor's multi-arch rules."""
    opts = options if options is not None else PruneOptions()
    if opts.dtype_bytes <= 0 or target.warp_size <= 0 or target.smem_optin_bytes <= 0:
        raise ValueError("dtype_bytes, warp_size, and smem_optin_bytes must be > 0")
    if opts.op_name not in ("mm", "addmm"):
        raise ValueError("op_name must be 'mm' or 'addmm'")

    rejected_by_reason: dict[str, int] = {}
    outcomes: list[ConfigPruneOutcome] = []
    kept_count = 0
    for cfg in configs:
        outcome = _check_single_config(cfg, target, opts)
        for reason in outcome.rejection_reasons:
            rejected_by_reason[reason] = rejected_by_reason.get(reason, 0) + 1
        if outcome.kept:
            kept_count += 1
        outcomes.append(outcome)

    return ConfigPruneSummary(
        total_candidates=len(configs),
        kept_count=kept_count,
        rejected_by_reason=MappingProxyType(rejected_by_reason),
        outcomes=tuple(outcomes),
    )


def run_pytorch_cpu_probe() -> PyTorchProbePayload:
    """Run live PyTorch CPU checks for Inductor ExternKernel barrier and errors."""
    try:
        import torch
        from torch._inductor.utils import run_and_get_code
    except ModuleNotFoundError:
        return {
            "torch_version": "unavailable",
            "default_max_autotune_backends": "",
            "epilogue_fusion_enabled": False,
            "mix_order_reduction_enabled": False,
            "probe1_extern_barrier_detected": False,
            "probe2_no_valid_choices_error": "torch not installed in interpreter",
        }

    def fused_candidate(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        return torch.relu(torch.mm(x, w) + b)

    compiled = torch.compile(fused_candidate, mode="max-autotune")
    y, codes = run_and_get_code(
        compiled, torch.randn(32, 64), torch.randn(64, 32), torch.randn(32)
    )
    code_str = codes[0] if codes else ""
    barrier_ok = (
        tuple(y.shape) == (32, 32)
        and "extern_kernels." in code_str
        and ("async_compile.cpp" in code_str or "cpp_fused" in code_str)
    )

    err_msg = ""
    old_backends = torch._inductor.config.max_autotune_gemm_backends
    try:
        torch._inductor.config.max_autotune_gemm_backends = "CPP"
        cf_fail = torch.compile(fused_candidate, mode="max-autotune", fullgraph=True)
        try:
            cf_fail(torch.randn(64, 128), torch.randn(128, 64), torch.randn(64))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0]}"
    finally:
        torch._inductor.config.max_autotune_gemm_backends = old_backends

    return {
        "torch_version": str(torch.__version__),
        "default_max_autotune_backends": str(old_backends),
        "epilogue_fusion_enabled": bool(torch._inductor.config.epilogue_fusion),
        "mix_order_reduction_enabled": bool(
            torch._inductor.config.triton.mix_order_reduction
        ),
        "probe1_extern_barrier_detected": barrier_ok,
        "probe2_no_valid_choices_error": err_msg,
    }
