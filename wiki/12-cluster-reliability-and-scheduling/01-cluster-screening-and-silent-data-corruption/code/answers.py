"""Reference implementation for Section 12.01 CPU exercises.

Re-exports all shared public dataclasses, Literals, constants, and TypedDicts
from ``exercises.py`` as the single source of truth. Implements:
- Exercise 1: Controlled BF16/FP32 GEMM SDC fault injection, FP64-accumulated
  Huang-Abraham ABFT checksum verification & single-fault localization, and
  deterministic N-GPU SHA-256 bitwise majority voting.
- Exercise 2: High-precision fleet contamination probability, multi-stage
  pre-production screening funnel with exact tested-node/tested-card
  denominators and GPU-hour ROI economics, and priority-ordered node telemetry
  triage aligned with NCCL RAS v2.32.7-1 XID guidance.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from exercises import (
    CONTAINED_ECC_XIDS,
    FATAL_OR_RESET_XIDS,
    HARDWARE_QUARANTINE_XIDS,
    NCCL_RESET_GPU_XIDS,
    VALID_FAULT_KINDS,
    WARNING_XIDS,
    ABFTCaseReport,
    ABFTCheckResult,
    BitFlipCaseReport,
    Exercise1Report,
    Exercise2Report,
    FaultKind,
    FaultSpec,
    FleetFunnelReport,
    FleetScenarioComparison,
    FleetScreeningConfig,
    LocalizationStatus,
    LocalizedFaultResult,
    MajorityScreenReport,
    MajorityScreenResult,
    NodeTelemetrySnapshot,
    NodeTriageDecision,
    NodeTriageReport,
    ScreeningStageSpec,
    StageScreeningOutcome,
    TriageVerdict,
)

__all__ = [
    "ABFTCaseReport",
    "ABFTCheckResult",
    "BitFlipCaseReport",
    "CONTAINED_ECC_XIDS",
    "Exercise1Report",
    "Exercise2Report",
    "FATAL_OR_RESET_XIDS",
    "FaultKind",
    "FaultSpec",
    "FleetFunnelReport",
    "FleetScenarioComparison",
    "FleetScreeningConfig",
    "HARDWARE_QUARANTINE_XIDS",
    "LocalizationStatus",
    "LocalizedFaultResult",
    "MajorityScreenReport",
    "MajorityScreenResult",
    "NCCL_RESET_GPU_XIDS",
    "NodeTelemetrySnapshot",
    "NodeTriageDecision",
    "NodeTriageReport",
    "ScreeningStageSpec",
    "StageScreeningOutcome",
    "TriageVerdict",
    "VALID_FAULT_KINDS",
    "WARNING_XIDS",
    "compute_fleet_contamination_probability",
    "evaluate_screening_funnel",
    "inject_gemm_sdc_fault",
    "locate_single_sdc_fault",
    "run_cross_gpu_majority_screen",
    "run_exercise1_suite",
    "run_exercise2_suite",
    "run_gemm_abft_check",
    "triage_node_health_report",
]

_MATRIX_NDIM = 2
_BF16_EXP_MIN = 7
_BF16_EXP_MAX = 14
_BF16_MAN_MAX = 6
_FP32_EXP_MIN = 23
_FP32_EXP_MAX = 30
_FP32_MAN_MAX = 22
_BF16_UNIT_ROUNDOFF = 2.0**-8
_FP32_UNIT_ROUNDOFF = 2.0**-24
_FP64_UNIT_ROUNDOFF = 2.0**-53
_MIN_ABS_TOL = 1e-6
_MIN_MAJORITY_GPUS = 3
_DEGRADED_BW_RATIO = 0.90
_DEGRADED_CLOCK_RATIO = 0.90
_MAX_CLOCK_RATIO = 2.0
_HIGH_SBE_RATE_PER_HOUR = 100.0


def _require_int(value: int, name: str, *, min_value: int = 0) -> int:
    """Validate an exact integer (rejecting bool) with a lower bound."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_bool(value: bool, name: str) -> bool:
    """Validate an exact boolean flag."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _require_nonempty_str(value: str, name: str) -> str:
    """Validate a non-empty string value."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _require_finite_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate a finite numeric scalar (rejecting bool) with optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and (
        fval <= min_value if strict_min else fval < min_value
    ):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _validate_2d_supported_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate a non-empty 2D BF16/FP32 tensor (does not check finiteness)."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.ndim != _MATRIX_NDIM:
        raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}")
    if tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"{name} dtype must be bfloat16 or float32, got {tensor.dtype}"
        )


def _validate_matmul_pair(a: torch.Tensor, b: torch.Tensor) -> None:
    """Validate a compatible pair of finite 2D matrices for GEMM."""
    _validate_2d_supported_tensor(a, "a")
    _validate_2d_supported_tensor(b, "b")
    if a.dtype != b.dtype:
        raise ValueError(f"a and b must have identical dtype: {a.dtype} vs {b.dtype}")
    if a.device != b.device:
        raise ValueError(f"a and b must share device: {a.device} vs {b.device}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"Incompatible GEMM shapes {tuple(a.shape)} and {tuple(b.shape)}"
        )
    with torch.no_grad():
        if not bool(torch.isfinite(a).all().item()):
            raise ValueError("Input matrix a contains NaN or Inf")
        if not bool(torch.isfinite(b).all().item()):
            raise ValueError("Input matrix b contains NaN or Inf")


def _validate_bit_position(fault: FaultSpec, dtype: torch.dtype) -> None:
    """Validate IEEE-754 / BF16 bit-field bounds for bit-flip fault kinds."""
    bit = _require_int(fault.bit_position, "bit_position", min_value=0)
    if dtype == torch.bfloat16:
        exp_lo, exp_hi, man_hi = _BF16_EXP_MIN, _BF16_EXP_MAX, _BF16_MAN_MAX
    else:
        exp_lo, exp_hi, man_hi = _FP32_EXP_MIN, _FP32_EXP_MAX, _FP32_MAN_MAX
    if fault.fault_kind in ("exponent_bit_flip", "intermittent_exponent_flip"):
        if not (exp_lo <= bit <= exp_hi):
            raise ValueError(
                f"exponent bit_position for {dtype} must be in "
                f"[{exp_lo}, {exp_hi}], got {bit}"
            )
    elif fault.fault_kind == "mantissa_bit_flip" and not (0 <= bit <= man_hi):
        raise ValueError(
            f"mantissa bit_position for {dtype} must be in [0, {man_hi}], got {bit}"
        )


def _validate_fault_spec(
    fault: FaultSpec,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> None:
    """Validate fault kind, coordinates, lane width, period, and bit index."""
    if not isinstance(fault, FaultSpec):
        raise ValueError(f"fault must be a FaultSpec, got {type(fault).__name__}")
    if fault.fault_kind not in VALID_FAULT_KINDS:
        raise ValueError(f"Unsupported fault_kind: {fault.fault_kind!r}")
    _require_int(fault.trigger_period, "trigger_period", min_value=1)
    if fault.fault_kind == "none":
        return
    row = _require_int(fault.target_row, "target_row", min_value=0)
    col = _require_int(fault.target_col, "target_col", min_value=0)
    if row >= rows or col >= cols:
        raise ValueError(
            f"Fault coordinate ({row}, {col}) out of bounds for shape ({rows}, {cols})"
        )
    if fault.fault_kind == "stuck_at_zero_lane":
        width = _require_int(fault.lane_width, "lane_width", min_value=1)
        if col + width > cols:
            raise ValueError(
                f"stuck_at_zero_lane [{col}:{col + width}] exceeds cols={cols}"
            )
    else:
        _validate_bit_position(fault, dtype)


def _flip_single_element_bit(
    out: torch.Tensor,
    row: int,
    col: int,
    bit_position: int,
) -> None:
    """Flip one raw IEEE-754/BF16 bit in-place on a detached contiguous 2D clone."""
    if out.dtype == torch.bfloat16:
        raw_u16 = out.view(torch.uint16)
        raw_u16[row, col] = raw_u16[row, col] ^ (1 << bit_position)
    else:
        raw_i32 = out.view(torch.int32)
        mask = torch.tensor(1 << bit_position, dtype=torch.int32, device=out.device)
        raw_i32[row, col] = torch.bitwise_xor(raw_i32[row, col], mask)


def inject_gemm_sdc_fault(
    tensor: torch.Tensor,
    fault: FaultSpec,
    step_index: int = 0,
) -> torch.Tensor:
    """Inject a controlled bit-flip or stuck-at-zero lane fault into a 2D tensor."""
    _validate_2d_supported_tensor(tensor, "tensor")
    step = _require_int(step_index, "step_index", min_value=0)
    _validate_fault_spec(fault, tensor.shape[0], tensor.shape[1], tensor.dtype)
    with torch.no_grad():
        out = tensor.detach().contiguous().clone()
        if fault.fault_kind == "none":
            return out
        if fault.fault_kind == "intermittent_exponent_flip":
            if (step + 1) % fault.trigger_period != 0:
                return out
            _flip_single_element_bit(
                out, fault.target_row, fault.target_col, fault.bit_position
            )
            return out
        if fault.fault_kind == "stuck_at_zero_lane":
            end_col = fault.target_col + fault.lane_width
            out[fault.target_row, fault.target_col : end_col] = 0
            return out
        _flip_single_element_bit(
            out, fault.target_row, fault.target_col, fault.bit_position
        )
        return out


def _abft_tolerances(
    a_fp64: torch.Tensor,
    b_fp64: torch.Tensor,
    work_dtype: torch.dtype,
    safety_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Higham-calibrated deterministic row/column ABFT tolerances in FP64.

    Uses only input magnitudes |A| and |B| so corrupted C_obs can never inflate
    its own tolerance threshold to evade detection.
    """
    u_work = (
        _BF16_UNIT_ROUNDOFF if work_dtype == torch.bfloat16 else _FP32_UNIT_ROUNDOFF
    )
    m_dim, k_dim = a_fp64.shape
    n_dim = b_fp64.shape[1]
    effective_u = (
        u_work
        + float(k_dim) * _FP32_UNIT_ROUNDOFF
        + float(m_dim + n_dim) * _FP64_UNIT_ROUNDOFF
    )
    abs_a = a_fp64.abs()
    abs_b = b_fp64.abs()
    row_scale = abs_a @ abs_b.sum(dim=1)
    col_scale = abs_a.sum(dim=0) @ abs_b
    row_tol = (safety_factor * effective_u) * row_scale + _MIN_ABS_TOL
    col_tol = (safety_factor * effective_u) * col_scale + _MIN_ABS_TOL
    return row_tol, col_tol


def _compute_abft_residuals(
    a_fp64: torch.Tensor,
    b_fp64: torch.Tensor,
    observed_c_fp64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute signed row-sum and column-sum ABFT residuals in FP64."""
    row_sums_ref = a_fp64 @ b_fp64.sum(dim=1)
    col_sums_ref = a_fp64.sum(dim=0) @ b_fp64
    row_residuals = observed_c_fp64.sum(dim=1) - row_sums_ref
    col_residuals = observed_c_fp64.sum(dim=0) - col_sums_ref
    return row_residuals, col_residuals


def run_gemm_abft_check(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    fault: FaultSpec | None = None,
    step_index: int = 0,
    safety_factor: float = 1.5,
) -> ABFTCheckResult:
    """Execute C = A @ B with optional fault injection and verify ABFT checksums."""
    _validate_matmul_pair(a, b)
    sf = _require_finite_float(
        safety_factor, "safety_factor", min_value=0.0, strict_min=True
    )
    effective_fault = fault if fault is not None else FaultSpec(fault_kind="none")
    with torch.no_grad():
        observed_c = inject_gemm_sdc_fault(
            a @ b, effective_fault, step_index=step_index
        )
        a_fp64 = a.detach().to(torch.float64)
        b_fp64 = b.detach().to(torch.float64)
        obs_fp64 = observed_c.to(torch.float64)
        ref_c = a_fp64 @ b_fp64
        has_nonfinite = not bool(torch.isfinite(obs_fp64).all().item())

        row_tol, col_tol = _abft_tolerances(a_fp64, b_fp64, a.dtype, sf)
        row_res, col_res = _compute_abft_residuals(a_fp64, b_fp64, obs_fp64)
        row_bad = torch.logical_or(row_res.abs() > row_tol, ~torch.isfinite(row_res))
        col_bad = torch.logical_or(col_res.abs() > col_tol, ~torch.isfinite(col_res))
        s_rows = tuple(
            int(i) for i in torch.nonzero(row_bad, as_tuple=False).flatten().tolist()
        )
        s_cols = tuple(
            int(j) for j in torch.nonzero(col_bad, as_tuple=False).flatten().tolist()
        )
        return ABFTCheckResult(
            detected=has_nonfinite or bool(s_rows) or bool(s_cols),
            max_row_residual=float(row_res.abs().max().item()),
            max_col_residual=float(col_res.abs().max().item()),
            max_row_tolerance=float(row_tol.max().item()),
            max_col_tolerance=float(col_tol.max().item()),
            suspected_rows=s_rows,
            suspected_cols=s_cols,
            max_abs_error_vs_ref=float((obs_fp64 - ref_c).abs().max().item()),
            has_nonfinite=has_nonfinite,
            suspected_row_tolerances=tuple(float(row_tol[i].item()) for i in s_rows),
            suspected_col_tolerances=tuple(float(col_tol[j].item()) for j in s_cols),
        )


def _validate_suspected_axis(
    indices: tuple[int, ...],
    tolerances: tuple[float, ...],
    limit: int,
    axis: str,
) -> None:
    """Validate suspected index bounds and optional per-index tolerances."""
    for idx in indices:
        val = _require_int(idx, f"suspected_{axis}", min_value=0)
        if val >= limit:
            raise ValueError(f"suspected_{axis} {val} out of bounds for limit={limit}")
    if tolerances:
        if len(tolerances) != len(indices):
            raise ValueError(f"suspected_{axis}_tolerances length mismatch")
        for tol in tolerances:
            _require_finite_float(tol, f"suspected_{axis}_tolerance", min_value=0.0)


def _validate_abft_check_for_shape(
    check: ABFTCheckResult,
    rows: int,
    cols: int,
) -> None:
    """Validate ABFTCheckResult fields and bounds against matrix shape."""
    if not isinstance(check, ABFTCheckResult):
        raise ValueError("check must be an ABFTCheckResult")
    _require_bool(check.detected, "check.detected")
    _require_bool(check.has_nonfinite, "check.has_nonfinite")
    _require_finite_float(check.max_row_tolerance, "max_row_tolerance", min_value=0.0)
    _require_finite_float(check.max_col_tolerance, "max_col_tolerance", min_value=0.0)
    _validate_suspected_axis(
        check.suspected_rows, check.suspected_row_tolerances, rows, "row"
    )
    _validate_suspected_axis(
        check.suspected_cols, check.suspected_col_tolerances, cols, "col"
    )


def locate_single_sdc_fault(
    a: torch.Tensor,
    b: torch.Tensor,
    observed_c: torch.Tensor,
    check: ABFTCheckResult,
) -> LocalizedFaultResult:
    """Localize a single-element ABFT violation to (row, col) and estimate delta."""
    _validate_matmul_pair(a, b)
    _validate_2d_supported_tensor(observed_c, "observed_c")
    expected_shape = (a.shape[0], b.shape[1])
    if tuple(observed_c.shape) != expected_shape:
        raise ValueError(
            f"observed_c shape {tuple(observed_c.shape)} != expected {expected_shape}"
        )
    if observed_c.dtype != a.dtype:
        raise ValueError(
            f"observed_c dtype {observed_c.dtype} != input dtype {a.dtype}"
        )
    if observed_c.device != a.device:
        raise ValueError("observed_c must reside on the same device as a and b")
    _validate_abft_check_for_shape(check, a.shape[0], b.shape[1])

    with torch.no_grad():
        if not check.detected:
            return LocalizedFaultResult("clean", None, None, None, None)
        if check.has_nonfinite or not bool(torch.isfinite(observed_c).all().item()):
            return LocalizedFaultResult("nonfinite_overflow", None, None, None, None)
        if len(check.suspected_rows) != 1 or len(check.suspected_cols) != 1:
            return LocalizedFaultResult(
                "multi_element_or_lane_fault", None, None, None, None
            )
        return _localize_single_pair(a, b, observed_c, check)


def _localize_single_pair(
    a: torch.Tensor,
    b: torch.Tensor,
    observed_c: torch.Tensor,
    check: ABFTCheckResult,
) -> LocalizedFaultResult:
    """Estimate and verify single-element delta at the unique violating (row, col)."""
    row_idx = check.suspected_rows[0]
    col_idx = check.suspected_cols[0]
    a_fp64 = a.detach().to(torch.float64)
    b_fp64 = b.detach().to(torch.float64)
    obs_fp64 = observed_c.detach().to(torch.float64)
    row_res, col_res = _compute_abft_residuals(a_fp64, b_fp64, obs_fp64)
    r_val = float(row_res[row_idx].item())
    c_val = float(col_res[col_idx].item())
    if not (math.isfinite(r_val) and math.isfinite(c_val)):
        return LocalizedFaultResult("nonfinite_overflow", None, None, None, None)

    row_tol_i = (
        check.suspected_row_tolerances[0]
        if check.suspected_row_tolerances
        else check.max_row_tolerance
    )
    col_tol_j = (
        check.suspected_col_tolerances[0]
        if check.suspected_col_tolerances
        else check.max_col_tolerance
    )
    if abs(r_val - c_val) > (row_tol_i + col_tol_j):
        return LocalizedFaultResult(
            "multi_element_or_lane_fault", None, None, None, None
        )

    est_delta = 0.5 * (r_val + c_val)
    repaired = obs_fp64.clone()
    repaired[row_idx, col_idx] = repaired[row_idx, col_idx] - est_delta
    ref_c = a_fp64 @ b_fp64
    corrected_err = float((repaired - ref_c).abs().max().item())
    if not (math.isfinite(est_delta) and math.isfinite(corrected_err)):
        return LocalizedFaultResult("nonfinite_overflow", None, None, None, None)
    return LocalizedFaultResult(
        status="single_element_localized",
        row=row_idx,
        col=col_idx,
        estimated_delta=est_delta,
        corrected_max_error=corrected_err,
    )


def _tensor_raw_sha256(tensor: torch.Tensor) -> str:
    """Compute a deterministic little-endian SHA-256 hex digest of raw bit patterns."""
    cpu_contig = tensor.detach().to("cpu").contiguous()
    if cpu_contig.dtype == torch.bfloat16:
        raw_bytes = (
            cpu_contig.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        )
    else:
        raw_bytes = (
            cpu_contig.view(torch.int32).numpy().astype("<i4", copy=False).tobytes()
        )
    return hashlib.sha256(raw_bytes).hexdigest()


def _run_majority_steps(
    base_c: torch.Tensor,
    gpu_faults: Sequence[FaultSpec],
    num_repeats: int,
) -> tuple[list[str], dict[int, list[int]]]:
    """Execute deterministic voting rounds and verify per-step strict majority."""
    num_gpus = len(gpu_faults)
    mismatch_map: dict[int, list[int]] = {g: [] for g in range(num_gpus)}
    consensus_digests: list[str] = []
    for step in range(num_repeats):
        step_digests = [
            _tensor_raw_sha256(inject_gemm_sdc_fault(base_c, f, step_index=step))
            for f in gpu_faults
        ]
        winner, count = Counter(step_digests).most_common(1)[0]
        if count <= num_gpus // 2:
            raise ValueError(
                f"No strict majority consensus at step {step}; too many faulty GPUs"
            )
        consensus_digests.append(winner)
        for gpu_id, digest in enumerate(step_digests):
            if digest != winner:
                mismatch_map[gpu_id].append(step)
    return consensus_digests, mismatch_map


def run_cross_gpu_majority_screen(
    a: torch.Tensor,
    b: torch.Tensor,
    gpu_faults: Sequence[FaultSpec],
    *,
    repeats: int = 8,
) -> MajorityScreenResult:
    """Run deterministic GEMM across N >= 3 GPUs with SHA-256 majority vote."""
    _validate_matmul_pair(a, b)
    num_gpus = len(gpu_faults)
    if num_gpus < _MIN_MAJORITY_GPUS:
        raise ValueError(
            f"Majority screening requires >= {_MIN_MAJORITY_GPUS} GPUs, got {num_gpus}"
        )
    num_repeats = _require_int(repeats, "repeats", min_value=1)
    with torch.no_grad():
        base_c = a @ b
        for fault in gpu_faults:
            _validate_fault_spec(fault, base_c.shape[0], base_c.shape[1], base_c.dtype)
        consensus_digests, mismatch_map = _run_majority_steps(
            base_c, gpu_faults, num_repeats
        )

    if len(set(consensus_digests)) != 1:
        raise ValueError(
            "Cross-step consensus digest drifted across identical repeats; "
            "correlated multi-GPU faults invalidated majority baseline"
        )
    healthy = tuple(g for g, steps in mismatch_map.items() if not steps)
    flagged = tuple(g for g, steps in mismatch_map.items() if steps)
    intermittent = any(0 < len(steps) < num_repeats for steps in mismatch_map.values())
    return MajorityScreenResult(
        num_gpus=num_gpus,
        repeats=num_repeats,
        consensus_digest=consensus_digests[0],
        healthy_gpu_ids=healthy,
        flagged_gpu_ids=flagged,
        per_gpu_mismatch_steps={g: tuple(steps) for g, steps in mismatch_map.items()},
        detected_intermittent=intermittent,
    )


def compute_fleet_contamination_probability(
    num_gpus: int,
    defect_rate: float,
) -> float:
    """Compute exact probability 1 - (1 - defect_rate) ** num_gpus safely."""
    n = _require_int(num_gpus, "num_gpus", min_value=0)
    p = _require_finite_float(defect_rate, "defect_rate", min_value=0.0, max_value=1.0)
    if n == 0 or p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    return float(-math.expm1(n * math.log1p(-p)))


def _validate_stage_spec(stage: ScreeningStageSpec, idx: int) -> None:
    """Validate one ScreeningStageSpec."""
    if not isinstance(stage, ScreeningStageSpec):
        raise ValueError(f"stage[{idx}] must be a ScreeningStageSpec")
    _require_nonempty_str(stage.name, f"stage[{idx}].name")
    _require_finite_float(
        stage.recall_hard, f"stage[{idx}].recall_hard", min_value=0.0, max_value=1.0
    )
    _require_finite_float(
        stage.recall_sdc, f"stage[{idx}].recall_sdc", min_value=0.0, max_value=1.0
    )
    _require_finite_float(
        stage.false_positive_rate,
        f"stage[{idx}].false_positive_rate",
        min_value=0.0,
        max_value=1.0,
    )
    _require_finite_float(
        stage.duration_hours, f"stage[{idx}].duration_hours", min_value=0.0
    )
    _require_finite_float(
        stage.node_fraction_tested,
        f"stage[{idx}].node_fraction_tested",
        min_value=0.0,
        max_value=1.0,
        strict_min=True,
    )


def _validate_screening_config(config: FleetScreeningConfig) -> None:
    """Validate fleet screening parameters and every stage specification."""
    if not isinstance(config, FleetScreeningConfig):
        raise ValueError("config must be a FleetScreeningConfig")
    _require_int(config.total_nodes, "total_nodes", min_value=1)
    _require_int(config.gpus_per_node, "gpus_per_node", min_value=1)
    p_hard = _require_finite_float(
        config.hard_defect_rate, "hard_defect_rate", min_value=0.0, max_value=1.0
    )
    p_sdc = _require_finite_float(
        config.sdc_defect_rate, "sdc_defect_rate", min_value=0.0, max_value=1.0
    )
    if p_hard + p_sdc > 1.0:
        raise ValueError(
            f"hard_defect_rate + sdc_defect_rate must be <= 1.0, got {p_hard + p_sdc}"
        )
    _require_finite_float(
        config.training_duration_hours,
        "training_duration_hours",
        min_value=0.0,
        strict_min=True,
    )
    for field_name, val in (
        ("rollback_loss_hours_hard", config.rollback_loss_hours_hard),
        ("rollback_loss_hours_sdc", config.rollback_loss_hours_sdc),
        ("sdc_detection_delay_hours", config.sdc_detection_delay_hours),
        ("hard_incidents_per_bad_gpu", config.hard_incidents_per_bad_gpu),
        ("sdc_incidents_per_bad_gpu", config.sdc_incidents_per_bad_gpu),
    ):
        _require_finite_float(val, field_name, min_value=0.0)
    if not config.stages:
        raise ValueError("FleetScreeningConfig.stages must contain at least one stage")
    for idx, stage in enumerate(config.stages):
        _validate_stage_spec(stage, idx)


def _compute_wasted_training_gpu_hours(
    total_cards: int,
    expected_hard_gpus: float,
    expected_sdc_gpus: float,
    config: FleetScreeningConfig,
) -> float:
    """Estimate expected training GPU-hours lost to hard crashes and SDC rollbacks."""
    hard_loss = config.rollback_loss_hours_hard
    sdc_loss = config.sdc_detection_delay_hours + config.rollback_loss_hours_sdc
    lost_hours = (
        expected_hard_gpus * config.hard_incidents_per_bad_gpu * hard_loss
        + expected_sdc_gpus * config.sdc_incidents_per_bad_gpu * sdc_loss
    )
    return float(total_cards) * min(lost_hours, config.training_duration_hours)


@dataclass(frozen=True)
class _FunnelAccum:
    """Internal accumulator returned after propagating all screening stages."""

    remaining_hard: float
    remaining_sdc: float
    total_false_positives: float
    total_screening_gpu_hours: float
    partial_stages: tuple[str, ...]
    stages: list[StageScreeningOutcome]


@dataclass(frozen=True)
class _StageStepState:
    """Mutable-free snapshot of card pools entering one screening stage."""

    rem_hard: float
    rem_sdc: float
    rem_healthy: float


def _evaluate_one_stage(
    stage: ScreeningStageSpec,
    state: _StageStepState,
    total_nodes: int,
    gpus_per_node: int,
) -> tuple[_StageStepState, StageScreeningOutcome, str | None]:
    """Propagate expected card pools through one screening stage."""
    total_cards = total_nodes * gpus_per_node
    tested_nodes = max(
        1, min(total_nodes, round(total_nodes * stage.node_fraction_tested))
    )
    tested_cards = tested_nodes * gpus_per_node
    untested_nodes = total_nodes - tested_nodes
    coverage = tested_cards / total_cards
    partial_note = (
        f"{stage.name} ({tested_nodes}/{total_nodes} nodes)"
        if untested_nodes > 0
        else None
    )
    caught_hard = state.rem_hard * coverage * stage.recall_hard
    caught_sdc = state.rem_sdc * coverage * stage.recall_sdc
    fp_gpus = state.rem_healthy * coverage * stage.false_positive_rate
    next_state = _StageStepState(
        state.rem_hard - caught_hard,
        state.rem_sdc - caught_sdc,
        state.rem_healthy - fp_gpus,
    )
    outcome: StageScreeningOutcome = {
        "name": stage.name,
        "tested_nodes": tested_nodes,
        "tested_cards": tested_cards,
        "untested_nodes": untested_nodes,
        "untested_cards": total_cards - tested_cards,
        "caught_hard_gpus": caught_hard,
        "caught_sdc_gpus": caught_sdc,
        "false_positive_gpus": fp_gpus,
        "remaining_hard_gpus": next_state.rem_hard,
        "remaining_sdc_gpus": next_state.rem_sdc,
        "screening_gpu_hours": float(tested_cards) * stage.duration_hours,
        "effective_stage_recall_sdc": coverage * stage.recall_sdc,
    }
    return next_state, outcome, partial_note


def _propagate_screening_stages(config: FleetScreeningConfig) -> _FunnelAccum:
    """Propagate expected defective and healthy card counts across stages."""
    total_cards = config.total_nodes * config.gpus_per_node
    state = _StageStepState(
        total_cards * config.hard_defect_rate,
        total_cards * config.sdc_defect_rate,
        total_cards * max(0.0, 1.0 - config.hard_defect_rate - config.sdc_defect_rate),
    )
    outcomes: list[StageScreeningOutcome] = []
    partial_stages: list[str] = []
    total_fp, total_gpu_h = 0.0, 0.0
    for stage in config.stages:
        state, out, note = _evaluate_one_stage(
            stage, state, config.total_nodes, config.gpus_per_node
        )
        if note is not None:
            partial_stages.append(note)
        total_fp += out["false_positive_gpus"]
        total_gpu_h += out["screening_gpu_hours"]
        outcomes.append(out)
    return _FunnelAccum(
        state.rem_hard,
        state.rem_sdc,
        total_fp,
        total_gpu_h,
        tuple(partial_stages),
        outcomes,
    )


def _clamp_unit_prob(value: float) -> float:
    """Clamp a probability ratio safely into [0.0, 1.0] against float rounding."""
    return min(1.0, max(0.0, value))


def _compute_contamination_probs(
    config: FleetScreeningConfig,
    acc: _FunnelAccum,
    total_cards: int,
) -> tuple[float, float, float, float]:
    """Compute clamped unscreened/screened SDC and any-bad probabilities."""
    p_sdc_0 = compute_fleet_contamination_probability(
        total_cards, _clamp_unit_prob(config.sdc_defect_rate)
    )
    p_sdc_1 = compute_fleet_contamination_probability(
        total_cards, _clamp_unit_prob(acc.remaining_sdc / total_cards)
    )
    p_any_0 = compute_fleet_contamination_probability(
        total_cards,
        _clamp_unit_prob(config.hard_defect_rate + config.sdc_defect_rate),
    )
    p_any_1 = compute_fleet_contamination_probability(
        total_cards,
        _clamp_unit_prob((acc.remaining_hard + acc.remaining_sdc) / total_cards),
    )
    return p_sdc_0, p_sdc_1, p_any_0, p_any_1


def _compute_funnel_economics(
    config: FleetScreeningConfig,
    acc: _FunnelAccum,
    total_cards: int,
) -> tuple[float, float, float, float, float]:
    """Return (wasted_no, wasted_yes, net_saved, roi, quarantine_rate)."""
    init_hard = total_cards * config.hard_defect_rate
    init_sdc = total_cards * config.sdc_defect_rate
    wasted_no = _compute_wasted_training_gpu_hours(
        total_cards, init_hard, init_sdc, config
    )
    wasted_yes = _compute_wasted_training_gpu_hours(
        total_cards, acc.remaining_hard, acc.remaining_sdc, config
    )
    saved_gross = wasted_no - wasted_yes
    roi = (
        saved_gross / acc.total_screening_gpu_hours
        if acc.total_screening_gpu_hours > 0.0
        else 0.0
    )
    quarantined = (
        (init_hard - acc.remaining_hard)
        + (init_sdc - acc.remaining_sdc)
        + acc.total_false_positives
    )
    return (
        wasted_no,
        wasted_yes,
        saved_gross - acc.total_screening_gpu_hours,
        roi,
        quarantined / total_cards,
    )


def evaluate_screening_funnel(config: FleetScreeningConfig) -> FleetFunnelReport:
    """Propagate fleet defect counts, denominators, and GPU-hour ROI across stages."""
    _validate_screening_config(config)
    total_cards = config.total_nodes * config.gpus_per_node
    acc = _propagate_screening_stages(config)
    wasted_no, wasted_yes, net_saved, roi, q_rate = _compute_funnel_economics(
        config, acc, total_cards
    )
    p_sdc_0, p_sdc_1, p_any_0, p_any_1 = _compute_contamination_probs(
        config, acc, total_cards
    )
    warning = (
        "Partial coverage detected — do not extrapolate to full fleet: "
        + ", ".join(acc.partial_stages)
        if acc.partial_stages
        else None
    )
    return {
        "total_nodes": config.total_nodes,
        "total_cards": total_cards,
        "initial_expected_hard_gpus": total_cards * config.hard_defect_rate,
        "initial_expected_sdc_gpus": total_cards * config.sdc_defect_rate,
        "final_expected_hard_gpus": acc.remaining_hard,
        "final_expected_sdc_gpus": acc.remaining_sdc,
        "unscreened_job_sdc_prob": p_sdc_0,
        "screened_job_sdc_prob": p_sdc_1,
        "unscreened_any_bad_prob": p_any_0,
        "screened_any_bad_prob": p_any_1,
        "total_screening_gpu_hours": acc.total_screening_gpu_hours,
        "expected_wasted_gpu_hours_without_screening": wasted_no,
        "expected_wasted_gpu_hours_with_screening": wasted_yes,
        "net_saved_gpu_hours": net_saved,
        "roi_ratio": roi,
        "quarantined_healthy_gpus": acc.total_false_positives,
        "quarantine_card_rate": q_rate,
        "coverage_warning": warning,
        "stages": acc.stages,
    }


def _validate_node_telemetry(snapshot: NodeTelemetrySnapshot) -> None:
    """Validate every field of a NodeTelemetrySnapshot."""
    if not isinstance(snapshot, NodeTelemetrySnapshot):
        raise ValueError("snapshot must be a NodeTelemetrySnapshot")
    _require_nonempty_str(snapshot.node_id, "node_id")
    _require_bool(snapshot.row_remap_pending, "row_remap_pending")
    _require_bool(snapshot.row_remap_failed, "row_remap_failed")
    _require_int(snapshot.expected_gpus, "expected_gpus", min_value=1)
    _require_int(snapshot.visible_gpus, "visible_gpus", min_value=0)
    _require_int(snapshot.expected_pcie_width, "expected_pcie_width", min_value=1)
    _require_int(snapshot.pcie_link_width, "pcie_link_width", min_value=0)
    _require_int(snapshot.uncorrected_ecc_count, "uncorrected_ecc_count", min_value=0)
    _require_finite_float(
        snapshot.corrected_ecc_rate_per_hour,
        "corrected_ecc_rate_per_hour",
        min_value=0.0,
    )
    _require_int(snapshot.nvlink_inactive_count, "nvlink_inactive_count", min_value=0)
    _require_finite_float(
        snapshot.expected_nvlink_bw_gbps,
        "expected_nvlink_bw_gbps",
        min_value=0.0,
        strict_min=True,
    )
    _require_finite_float(snapshot.nvlink_bw_gbps, "nvlink_bw_gbps", min_value=0.0)
    _require_finite_float(
        snapshot.sustained_clock_ratio,
        "sustained_clock_ratio",
        min_value=0.0,
        max_value=_MAX_CLOCK_RATIO,
    )
    _require_int(
        snapshot.gemm_digest_mismatch_count, "gemm_digest_mismatch_count", min_value=0
    )
    _require_int(snapshot.abft_violation_count, "abft_violation_count", min_value=0)
    for xid in snapshot.xid_codes:
        _require_int(xid, "xid_code", min_value=0)


def _collect_hard_fail_reasons(snapshot: NodeTelemetrySnapshot) -> list[str]:
    """Collect all hard-failure triggers requiring immediate node quarantine."""
    reasons: list[str] = []
    if snapshot.visible_gpus != snapshot.expected_gpus:
        reasons.append(
            f"GPU count mismatch ({snapshot.visible_gpus}/"
            f"{snapshot.expected_gpus} visible)"
        )
    if snapshot.uncorrected_ecc_count > 0:
        reasons.append(
            f"Uncorrected volatile ECC count={snapshot.uncorrected_ecc_count}"
        )
    if snapshot.row_remap_failed:
        reasons.append("Dynamic Row Remapping failure (InfoROM/spare bank exhausted)")
    xid_set = set(snapshot.xid_codes)
    reset_or_hw = sorted(xid_set & (NCCL_RESET_GPU_XIDS | HARDWARE_QUARANTINE_XIDS))
    if reset_or_hw:
        reasons.append(f"Reset/hardware-fault XID detected: {reset_or_hw}")
    contained = sorted(xid_set & CONTAINED_ECC_XIDS)
    if contained:
        reasons.append(
            f"Contained ECC XID {contained} detected "
            "(NCCL runtime: RESTART_APPLICATION; escalated to screening quarantine)"
        )
    if snapshot.nvlink_inactive_count > 0:
        reasons.append(f"Inactive NVLink count={snapshot.nvlink_inactive_count}")
    return reasons


def _collect_sdc_and_degraded_reasons(
    snapshot: NodeTelemetrySnapshot,
) -> tuple[list[str], list[str]]:
    """Collect SDC suspect triggers and degraded-link/clock/maintenance triggers."""
    sdc_reasons: list[str] = []
    if snapshot.gemm_digest_mismatch_count > 0:
        sdc_reasons.append(
            f"Deterministic GEMM digest mismatch={snapshot.gemm_digest_mismatch_count}"
        )
    if snapshot.abft_violation_count > 0:
        sdc_reasons.append(
            f"ABFT checksum violation count={snapshot.abft_violation_count}"
        )

    deg_reasons: list[str] = []
    if snapshot.pcie_link_width < snapshot.expected_pcie_width:
        deg_reasons.append(
            f"Degraded PCIe width x{snapshot.pcie_link_width} "
            f"< x{snapshot.expected_pcie_width}"
        )
    if snapshot.row_remap_pending:
        deg_reasons.append("Row Remapping pending — reboot required for spare row")
    if set(snapshot.xid_codes) & WARNING_XIDS:
        deg_reasons.append("Historical XID 63 (Row Remapping event) logged")
    if snapshot.corrected_ecc_rate_per_hour >= _HIGH_SBE_RATE_PER_HOUR:
        deg_reasons.append(
            f"High corrected ECC SBE rate={snapshot.corrected_ecc_rate_per_hour:.1f}/hr"
        )
    if snapshot.nvlink_bw_gbps < _DEGRADED_BW_RATIO * snapshot.expected_nvlink_bw_gbps:
        deg_reasons.append(
            f"NVLink bandwidth degraded ({snapshot.nvlink_bw_gbps:.1f} < "
            f"{_DEGRADED_BW_RATIO * snapshot.expected_nvlink_bw_gbps:.1f} GB/s)"
        )
    if snapshot.sustained_clock_ratio < _DEGRADED_CLOCK_RATIO:
        deg_reasons.append(
            f"Thermal/power clock droop ({snapshot.sustained_clock_ratio:.2f} "
            f"< {_DEGRADED_CLOCK_RATIO:.2f})"
        )
    return sdc_reasons, deg_reasons


def triage_node_health_report(
    snapshot: NodeTelemetrySnapshot,
) -> NodeTriageDecision:
    """Classify one node telemetry snapshot into a priority-ordered health verdict."""
    _validate_node_telemetry(snapshot)
    hard_reasons = _collect_hard_fail_reasons(snapshot)
    sdc_reasons, deg_reasons = _collect_sdc_and_degraded_reasons(snapshot)

    if hard_reasons:
        return NodeTriageDecision(
            node_id=snapshot.node_id,
            verdict="QUARANTINE_HARD_FAIL",
            reasons=tuple(hard_reasons + sdc_reasons + deg_reasons),
            recommended_action=(
                "Drain immediately, collect bug report, reset/power-cycle or RMA."
            ),
        )
    if sdc_reasons:
        return NodeTriageDecision(
            node_id=snapshot.node_id,
            verdict="QUARANTINE_SDC_SUSPECT",
            reasons=tuple(sdc_reasons + deg_reasons),
            recommended_action=(
                "Cordon from training, run isolated deterministic GEMM/EUD "
                "Level 3-4 burn-in, RMA on repeat."
            ),
        )
    if deg_reasons:
        return NodeTriageDecision(
            node_id=snapshot.node_id,
            verdict="DEGRADED_LINK_OR_CLOCK",
            reasons=tuple(deg_reasons),
            recommended_action=(
                "Hold from 10k-GPU synchronous pool; schedule reboot/thermal/"
                "PCIe remediation and re-screen."
            ),
        )
    return NodeTriageDecision(
        node_id=snapshot.node_id,
        verdict="HEALTHY",
        reasons=("All static, ECC/XID, interconnect, thermal, and SDC checks passed.",),
        recommended_action="Admit node to production training pool.",
    )


def _format_scalar_for_json(value: float) -> float | str:
    """Format a scalar cleanly for strict JSON (allow_nan=False)."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return value


def _build_bf16_bit_flip_table() -> list[BitFlipCaseReport]:
    """Build exact BF16 single-bit-flip blast-radius cases."""
    cases = [
        ("0.25 exponent bit 14 (+128 exp, finite blast)", 0.25, 14),
        ("2.0 exponent bit 13 (+64 exp, finite blast)", 2.0, 13),
        ("2.0 exponent bit 10 (+8 exp, 256x finite)", 2.0, 10),
        ("1.5 exponent bit 14 (e=255 non-zero mantissa -> NaN)", 1.5, 14),
        ("2.0 mantissa bit 0 (+1 ULP subtle drift)", 2.0, 0),
    ]
    reports: list[BitFlipCaseReport] = []
    for label, orig, bit in cases:
        t = torch.tensor([[orig]], dtype=torch.bfloat16)
        raw = t.view(torch.uint16).clone()
        raw[0, 0] = raw[0, 0] ^ (1 << bit)
        corrupted = float(raw.view(torch.bfloat16).item())
        is_fin = math.isfinite(corrupted)
        delta = abs(corrupted - orig) if is_fin else float("nan")
        reports.append(
            {
                "label": label,
                "original_value": orig,
                "bit_position": bit,
                "corrupted_value": _format_scalar_for_json(corrupted),
                "abs_delta": _format_scalar_for_json(delta),
                "is_finite": is_fin,
                "escaped_nan_inf_guard": is_fin,
            }
        )
    return reports


def _run_abft_case_report(
    case_name: str,
    a: torch.Tensor,
    b: torch.Tensor,
    fault: FaultSpec,
) -> ABFTCaseReport:
    """Run ABFT detection and localization for one test matrix pair and fault."""
    obs_c = inject_gemm_sdc_fault(a @ b, fault, step_index=0)
    check = run_gemm_abft_check(a, b, fault=fault, step_index=0)
    loc = locate_single_sdc_fault(a, b, obs_c, check)
    coord = [loc.row, loc.col] if loc.row is not None and loc.col is not None else None
    return {
        "case_name": case_name,
        "dtype": str(a.dtype).replace("torch.", ""),
        "shape": [int(a.shape[0]), int(a.shape[1]), int(b.shape[1])],
        "fault_kind": fault.fault_kind,
        "detected_by_abft": check.detected,
        "has_nonfinite": check.has_nonfinite,
        "max_row_residual": _format_scalar_for_json(check.max_row_residual),
        "max_col_residual": _format_scalar_for_json(check.max_col_residual),
        "max_row_tolerance": check.max_row_tolerance,
        "max_col_tolerance": check.max_col_tolerance,
        "max_abs_error_vs_ref": _format_scalar_for_json(check.max_abs_error_vs_ref),
        "localization_status": loc.status,
        "localized_coord": coord,
        "estimated_delta": loc.estimated_delta,
        "corrected_max_error": loc.corrected_max_error,
    }


def _build_bf16_64x64_abft_cases(
    a64: torch.Tensor, b64: torch.Tensor
) -> list[ABFTCaseReport]:
    """Run the 5 canonical 64x64 BF16 ABFT fault-injection cases."""
    specs: tuple[tuple[str, FaultSpec], ...] = (
        ("healthy_bf16_64x64", FaultSpec("none")),
        (
            "finite_exponent_bit10_flip",
            FaultSpec("exponent_bit_flip", target_row=0, target_col=0, bit_position=10),
        ),
        (
            "nonfinite_exponent_bit14_overflow",
            FaultSpec("exponent_bit_flip", target_row=0, target_col=2, bit_position=14),
        ),
        (
            "stuck_at_zero_8elem_lane",
            FaultSpec("stuck_at_zero_lane", target_row=23, target_col=40, lane_width=8),
        ),
        (
            "subtle_1ulp_mantissa_bit0_below_abft_floor",
            FaultSpec("mantissa_bit_flip", target_row=0, target_col=0, bit_position=0),
        ),
    )
    return [_run_abft_case_report(name, a64, b64, spec) for name, spec in specs]


def _build_majority_screen_report(
    a64: torch.Tensor, b64: torch.Tensor
) -> MajorityScreenReport:
    """Run the 8-GPU x 16-repeat deterministic SHA-256 majority screening suite."""
    gpu_faults = [
        FaultSpec("none"),
        FaultSpec("none"),
        FaultSpec("mantissa_bit_flip", target_row=0, target_col=0, bit_position=0),
        FaultSpec("none"),
        FaultSpec("none"),
        FaultSpec(
            "intermittent_exponent_flip",
            target_row=0,
            target_col=0,
            bit_position=10,
            trigger_period=7,
        ),
        FaultSpec("none"),
        FaultSpec("none"),
    ]
    maj = run_cross_gpu_majority_screen(a64, b64, gpu_faults, repeats=16)
    return {
        "num_gpus": maj.num_gpus,
        "repeats": maj.repeats,
        "consensus_digest_prefix": maj.consensus_digest[:16],
        "healthy_gpu_ids": list(maj.healthy_gpu_ids),
        "flagged_gpu_ids": list(maj.flagged_gpu_ids),
        "per_gpu_mismatch_steps": {
            str(g): list(s) for g, s in maj.per_gpu_mismatch_steps.items() if s
        },
        "detected_intermittent": maj.detected_intermittent,
    }


def run_exercise1_suite() -> Exercise1Report:
    """Run all Exercise 1 CPU experiments and return a typed JSON-ready report."""
    a4 = torch.tensor(
        [[1, 2, 1, 0], [2, 1, 0, 1], [1, 0, 2, 1], [0, 1, 1, 2]],
        dtype=torch.bfloat16,
    )
    b4 = torch.tensor(
        [[2, 1, 0, 1], [1, 2, 1, 0], [0, 1, 2, 1], [1, 0, 1, 2]],
        dtype=torch.bfloat16,
    )
    # C4[1, 2] = 2.0 (e=128); flipping bit 8 yields 2.0 * 4 = 8.0 (delta = +6.0).
    hand_4x4 = _run_abft_case_report(
        "hand_worked_4x4_bf16_exp_bit8_at_1_2",
        a4,
        b4,
        FaultSpec("exponent_bit_flip", target_row=1, target_col=2, bit_position=8),
    )

    gen = torch.Generator().manual_seed(1201)
    a64_fp32 = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.5
    b64_fp32 = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.5
    a64 = a64_fp32.to(torch.bfloat16)
    b64 = b64_fp32.to(torch.bfloat16)
    fp32_case = _run_abft_case_report(
        "fp32_64x64_mantissa_bit22_flip",
        a64_fp32,
        b64_fp32,
        FaultSpec("mantissa_bit_flip", target_row=0, target_col=0, bit_position=22),
    )
    return {
        "bf16_bit_flip_blast_radius": _build_bf16_bit_flip_table(),
        "hand_worked_4x4_abft": hand_4x4,
        "bf16_64x64_abft_cases": _build_bf16_64x64_abft_cases(a64, b64),
        "fp32_64x64_abft_case": fp32_case,
        "cross_gpu_majority_screen": _build_majority_screen_report(a64, b64),
    }


def _standard_stages(
    *,
    stage1_sdc_recall: float,
    stage3_coverage: float = 1.0,
) -> tuple[ScreeningStageSpec, ...]:
    """Construct the 4-stage pre-production cluster screening funnel."""
    return (
        ScreeningStageSpec("Stage0_Inventory_ECC_PCIe", 0.70, 0.05, 0.0005, 0.05, 1.0),
        ScreeningStageSpec(
            "Stage1_BurnIn_Majority_SDC", 0.75, stage1_sdc_recall, 0.0015, 0.50, 1.0
        ),
        ScreeningStageSpec("Stage2_IntraNode_NVLink", 0.60, 0.20, 0.0005, 0.15, 1.0),
        ScreeningStageSpec(
            "Stage3_InterNode_Fabric_NCCL", 0.50, 0.15, 0.0005, 0.30, stage3_coverage
        ),
    )


def _build_fleet_config(
    total_nodes: int,
    stages: tuple[ScreeningStageSpec, ...],
) -> FleetScreeningConfig:
    """Create a 30-day pre-training fleet screening configuration."""
    return FleetScreeningConfig(
        total_nodes=total_nodes,
        gpus_per_node=8,
        hard_defect_rate=0.005,
        sdc_defect_rate=0.001,
        training_duration_hours=720.0,
        rollback_loss_hours_hard=0.5,
        rollback_loss_hours_sdc=6.0,
        sdc_detection_delay_hours=8.0,
        hard_incidents_per_bad_gpu=1.0,
        sdc_incidents_per_bad_gpu=1.0,
        stages=stages,
    )


_SAMPLE_NODE_SNAPSHOTS: tuple[NodeTelemetrySnapshot, ...] = (
    NodeTelemetrySnapshot(
        "node-0001-healthy",
        8,
        8,
        16,
        16,
        0,
        1.2,
        False,
        False,
        (),
        0,
        440.0,
        450.0,
        0.99,
        0,
        0,
    ),
    NodeTelemetrySnapshot(
        "node-0042-xid95-uncontained",
        8,
        8,
        16,
        16,
        2,
        12.0,
        True,
        False,
        (95,),
        0,
        440.0,
        450.0,
        0.98,
        0,
        0,
    ),
    NodeTelemetrySnapshot(
        "node-0108-nvlink-down",
        8,
        8,
        16,
        16,
        0,
        0.5,
        False,
        False,
        (74,),
        2,
        310.0,
        450.0,
        0.99,
        0,
        0,
    ),
    NodeTelemetrySnapshot(
        "node-0256-silent-sdc-mercurial",
        8,
        8,
        16,
        16,
        0,
        0.8,
        False,
        False,
        (),
        0,
        442.0,
        450.0,
        0.99,
        3,
        1,
    ),
    NodeTelemetrySnapshot(
        "node-0512-pcie-x8-and-remap-pending",
        8,
        8,
        8,
        16,
        0,
        145.0,
        True,
        False,
        (63,),
        0,
        438.0,
        450.0,
        0.97,
        0,
        0,
    ),
    NodeTelemetrySnapshot(
        "node-0777-thermal-clock-droop",
        8,
        8,
        16,
        16,
        0,
        2.0,
        False,
        False,
        (),
        0,
        445.0,
        450.0,
        0.81,
        0,
        0,
    ),
)


def _build_screening_scenarios() -> list[FleetScenarioComparison]:
    """Evaluate the 4 canonical fleet screening comparison scenarios."""
    specs: tuple[tuple[str, int, float, float], ...] = (
        ("1024_gpu_standard_95pct_stage1", 128, 0.95, 1.0),
        ("16384_gpu_standard_95pct_stage1", 2048, 0.95, 1.0),
        ("16384_gpu_high_recall_995pct_stage1", 2048, 0.995, 1.0),
        ("16384_gpu_partial_50pct_stage3_pitfall", 2048, 0.95, 0.50),
    )
    return [
        {
            "scenario_name": name,
            "report": evaluate_screening_funnel(
                _build_fleet_config(
                    nodes,
                    _standard_stages(stage1_sdc_recall=r1, stage3_coverage=cov3),
                )
            ),
        }
        for name, nodes, r1, cov3 in specs
    ]


def run_exercise2_suite() -> Exercise2Report:
    """Run all Exercise 2 fleet economics and triage experiments."""
    scale_curve: list[dict[str, float | int]] = [
        {
            "num_gpus": gpus,
            "prob_at_least_one_sdc_p1e3": compute_fleet_contamination_probability(
                gpus, 1e-3
            ),
            "prob_at_least_one_sdc_p1e4": compute_fleet_contamination_probability(
                gpus, 1e-4
            ),
            "expected_sdc_gpus_p1e3": gpus * 1e-3,
        }
        for gpus in (8, 64, 512, 1024, 4096, 16384)
    ]
    triage_reports: list[NodeTriageReport] = [
        {
            "node_id": d.node_id,
            "verdict": d.verdict,
            "reasons": list(d.reasons),
            "recommended_action": d.recommended_action,
        }
        for d in (triage_node_health_report(s) for s in _SAMPLE_NODE_SNAPSHOTS)
    ]
    return {
        "scale_contamination_curve": scale_curve,
        "screening_scenarios": _build_screening_scenarios(),
        "node_triage_cases": triage_reports,
    }
