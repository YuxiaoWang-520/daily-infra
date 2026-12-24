"""Reference implementations for 04.12: Quantized KV and Speculative Co-Scheduling.

Uses only Python 3.9+ standard library modules so all exercises and tests run on
any CPU environment without external numeric dependencies.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from exercises import (
    AdaptiveBudgetDecision,
    AdaptiveSlotConfig,
    AdaptiveStepTraceItem,
    DualBoundaryPoint,
    HardwareSpec,
    ModelServingSpec,
    NVFP4QuantResult,
    SpecScheduleCandidate,
)

_GIB_BYTES = 1024 * 1024 * 1024
_E4M3_MAX = 448.0
_FP4_MAX = 6.0
_NVFP4_BLOCK = 16
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_KV_FORMATS = frozenset({"bf16", "fp8", "fp8_per_token_head", "nvfp4"})


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_finite_float(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return float(value)


def _validate_positive_float(value: float, name: str) -> float:
    val = _validate_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


def _validate_non_negative_float(value: float, name: str) -> float:
    val = _validate_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return val


def _validate_hardware_spec(hw: HardwareSpec) -> None:
    _validate_positive_float(hw.peak_bf16_tflops, "hw.peak_bf16_tflops")
    _validate_positive_float(hw.hbm_bandwidth_gbps, "hw.hbm_bandwidth_gbps")
    _validate_positive_float(hw.kv_hbm_budget_gib, "hw.kv_hbm_budget_gib")
    _validate_positive_float(hw.fp8_compute_mult, "hw.fp8_compute_mult")
    _validate_positive_float(hw.fp4_compute_mult, "hw.fp4_compute_mult")
    _validate_non_negative_float(
        hw.fp8_kv_dequant_overhead, "hw.fp8_kv_dequant_overhead"
    )
    _validate_non_negative_float(
        hw.nvfp4_kv_dequant_overhead, "hw.nvfp4_kv_dequant_overhead"
    )


def _validate_model_spec(model: ModelServingSpec) -> None:
    _validate_positive_float(model.num_params_b, "model.num_params_b")
    _validate_positive_float(
        model.weight_bytes_per_param, "model.weight_bytes_per_param"
    )
    _validate_positive_float(model.weight_compute_mult, "model.weight_compute_mult")
    _validate_positive_int(model.num_layers, "model.num_layers")
    _validate_positive_int(
        model.num_kv_heads_per_rank, "model.num_kv_heads_per_rank"
    )
    _validate_positive_int(model.num_q_heads_per_rank, "model.num_q_heads_per_rank")
    _validate_positive_int(model.head_dim, "model.head_dim")
    if model.kv_format not in _KV_FORMATS:
        raise ValueError(
            f"Unsupported kv_format={model.kv_format!r}; "
            f"expected one of {sorted(_KV_FORMATS)}"
        )
    _validate_positive_float(model.draft_param_ratio, "model.draft_param_ratio")
    if model.draft_kv_budget_tokens is not None:
        _validate_positive_int(
            model.draft_kv_budget_tokens, "model.draft_kv_budget_tokens"
        )


def _validate_candidate(candidate: SpecScheduleCandidate) -> None:
    _validate_non_negative_int(candidate.draft_steps, "candidate.draft_steps")
    _validate_positive_int(candidate.verify_nodes, "candidate.verify_nodes")
    _validate_positive_float(
        candidate.expected_accept_tokens, "candidate.expected_accept_tokens"
    )
    if candidate.expected_accept_tokens > candidate.verify_nodes:
        raise ValueError(
            "expected_accept_tokens cannot exceed verify_nodes: "
            f"{candidate.expected_accept_tokens} > {candidate.verify_nodes}"
        )


def compute_kv_bytes_per_token(
    num_layers: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    kv_format: str,
) -> int:
    """Return total KV bytes per token on one TP rank for the given KV format."""
    _validate_positive_int(num_layers, "num_layers")
    _validate_positive_int(num_kv_heads_per_rank, "num_kv_heads_per_rank")
    _validate_positive_int(head_dim, "head_dim")
    if kv_format not in _KV_FORMATS:
        raise ValueError(
            f"Unsupported kv_format={kv_format!r}; "
            f"expected one of {sorted(_KV_FORMATS)}"
        )

    if kv_format == "bf16":
        bytes_per_head_tok = 2 * head_dim * 2
    elif kv_format == "fp8":
        bytes_per_head_tok = 2 * head_dim
    elif kv_format == "fp8_per_token_head":
        # 2 * head_dim FP8 elements + 2 * fp32 (K/V) dynamic scales = +8 B/head-tok.
        bytes_per_head_tok = 2 * head_dim + 8
    else:
        # Matches vLLM NVFP4AttentionSpec: D//2 payload + D//16 E4M3 scales per side.
        if head_dim % _NVFP4_BLOCK != 0:
            raise ValueError(
                f"nvfp4 requires head_dim % {_NVFP4_BLOCK} == 0, got {head_dim}"
            )
        bytes_per_head_tok = 2 * (head_dim // 2 + head_dim // _NVFP4_BLOCK)
    return num_layers * num_kv_heads_per_rank * bytes_per_head_tok


def _kv_dequant_overhead(hw: HardwareSpec, kv_format: str) -> float:
    if kv_format == "bf16":
        return 0.0
    if kv_format in ("fp8", "fp8_per_token_head"):
        return hw.fp8_kv_dequant_overhead
    return hw.nvfp4_kv_dequant_overhead


def _effective_compute_tflops(hw: HardwareSpec, model: ModelServingSpec) -> float:
    """Cap model compute multiplier against hardware FP8/FP4 capability bounds."""
    max_hw_mult = max(1.0, hw.fp8_compute_mult, hw.fp4_compute_mult)
    return hw.peak_bf16_tflops * min(model.weight_compute_mult, max_hw_mult)


def _compute_draft_ms(
    model: ModelServingSpec,
    draft_steps: int,
    batch_size: int,
    seq_len: int,
    kv_bytes_per_tok: int,
    bw_bytes_per_ms: float,
    eff_tflops: float,
) -> float:
    if draft_steps == 0:
        return 0.0
    draft_kv_len = (
        min(seq_len, model.draft_kv_budget_tokens)
        if model.draft_kv_budget_tokens is not None
        else seq_len
    )
    w_bytes = model.num_params_b * 1e9 * model.weight_bytes_per_param
    draft_w_bytes = w_bytes * model.draft_param_ratio
    draft_kv_bytes = (
        batch_size * draft_kv_len * kv_bytes_per_tok * model.draft_param_ratio
    )
    draft_mem_ms = (draft_w_bytes + draft_kv_bytes) / bw_bytes_per_ms
    draft_linear = (
        2.0 * model.num_params_b * model.draft_param_ratio * 1e9 * batch_size
    )
    draft_attn = (
        4.0
        * model.num_layers
        * model.num_q_heads_per_rank
        * model.head_dim
        * draft_kv_len
        * batch_size
        * model.draft_param_ratio
    )
    draft_comp_ms = (draft_linear + draft_attn) / (eff_tflops * 1e9)
    return draft_steps * max(draft_mem_ms, draft_comp_ms)


def _eval_raw_step(
    hw: HardwareSpec,
    model: ModelServingSpec,
    candidate: SpecScheduleCandidate,
    batch_size: int,
    seq_len: int,
    kv_bytes_per_tok: int,
) -> Tuple[float, float, float, float, float, float, str]:
    """Compute memory, compute, draft, verify timings and active bottleneck."""
    w_bytes = model.num_params_b * 1e9 * model.weight_bytes_per_param
    bw_bytes_per_ms = hw.hbm_bandwidth_gbps * 1e6
    eff_tflops = _effective_compute_tflops(hw, model)

    weight_read_ms = w_bytes / bw_bytes_per_ms
    kv_read_bytes = batch_size * (seq_len + candidate.verify_nodes) * kv_bytes_per_tok
    kv_read_ms = kv_read_bytes / bw_bytes_per_ms
    verify_mem_ms = weight_read_ms + kv_read_ms

    total_verify_tokens = batch_size * candidate.verify_nodes
    linear_flops = 2.0 * model.num_params_b * 1e9 * total_verify_tokens
    attn_flops = (
        4.0
        * model.num_layers
        * model.num_q_heads_per_rank
        * model.head_dim
        * seq_len
        * total_verify_tokens
    )
    dequant_factor = 1.0 + _kv_dequant_overhead(hw, model.kv_format)
    verify_comp_ms = (linear_flops + attn_flops * dequant_factor) / (eff_tflops * 1e9)
    verify_ms = max(verify_mem_ms, verify_comp_ms)

    if verify_comp_ms >= verify_mem_ms:
        bottleneck = "compute_bound"
    elif kv_read_ms > weight_read_ms:
        bottleneck = "kv_bound"
    else:
        bottleneck = "weight_bound"

    draft_ms = _compute_draft_ms(
        model,
        candidate.draft_steps,
        batch_size,
        seq_len,
        kv_bytes_per_tok,
        bw_bytes_per_ms,
        eff_tflops,
    )
    return (
        weight_read_ms,
        kv_read_ms,
        verify_mem_ms,
        verify_comp_ms,
        draft_ms,
        verify_ms,
        bottleneck,
    )


def evaluate_dual_boundary_step(
    hw: HardwareSpec,
    model: ModelServingSpec,
    candidate: SpecScheduleCandidate,
    batch_size: int,
    seq_len: int,
) -> DualBoundaryPoint:
    """Evaluate memory, compute, capacity feasibility, and speedup for (B, S)."""
    _validate_hardware_spec(hw)
    _validate_model_spec(model)
    _validate_candidate(candidate)
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(seq_len, "seq_len")

    kv_bytes_per_tok = compute_kv_bytes_per_token(
        model.num_layers,
        model.num_kv_heads_per_rank,
        model.head_dim,
        model.kv_format,
    )
    kv_budget_bytes = hw.kv_hbm_budget_gib * _GIB_BYTES
    per_req_bytes = kv_bytes_per_tok * (seq_len + candidate.verify_nodes)
    max_feasible_batch = int(kv_budget_bytes // per_req_bytes)

    raw = _eval_raw_step(hw, model, candidate, batch_size, seq_len, kv_bytes_per_tok)
    weight_ms, kv_ms, mem_ms, comp_ms, draft_ms, verify_ms, bottleneck = raw
    step_ms = draft_ms + verify_ms
    throughput = (batch_size * candidate.expected_accept_tokens) / (step_ms / 1000.0)

    ar_baseline = SpecScheduleCandidate("ar_baseline", 0, 1, 1.0)
    _, _, _, _, _, ar_ms, _ = _eval_raw_step(
        hw, model, ar_baseline, batch_size, seq_len, kv_bytes_per_tok
    )
    speedup = throughput / (batch_size / (ar_ms / 1000.0))

    return DualBoundaryPoint(
        candidate_name=candidate.name,
        batch_size=batch_size,
        seq_len=seq_len,
        kv_bytes_per_token=kv_bytes_per_tok,
        max_feasible_batch=max_feasible_batch,
        feasible=batch_size <= max_feasible_batch,
        weight_read_ms=weight_ms,
        kv_read_ms=kv_ms,
        verify_mem_ms=mem_ms,
        verify_comp_ms=comp_ms,
        draft_ms=draft_ms,
        verify_ms=verify_ms,
        step_ms=step_ms,
        throughput_tok_per_s=throughput,
        speedup_vs_ar=speedup,
        bottleneck=bottleneck,
    )


def find_optimal_spec_config(
    hw: HardwareSpec,
    model: ModelServingSpec,
    candidates: Sequence[SpecScheduleCandidate],
    batch_size: int,
    seq_len: int,
) -> DualBoundaryPoint:
    """Pick the feasible speculative configuration maximizing throughput at (B, S)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    evaluated = [
        evaluate_dual_boundary_step(hw, model, cand, batch_size, seq_len)
        for cand in candidates
    ]
    feasible = [pt for pt in evaluated if pt.feasible]
    if not feasible:
        raise ValueError(
            f"No feasible candidate fits in kv_hbm_budget_gib={hw.kv_hbm_budget_gib} "
            f"at batch_size={batch_size}, seq_len={seq_len}"
        )
    return max(feasible, key=lambda pt: (pt.throughput_tok_per_s, -pt.step_ms))


def _validate_slot_cfg(slot_cfg: AdaptiveSlotConfig) -> List[int]:
    if not slot_cfg.candidate_steps:
        raise ValueError("slot_cfg.candidate_steps must be non-empty")
    for step in slot_cfg.candidate_steps:
        _validate_non_negative_int(step, "candidate_step")
    ema_alpha = _validate_finite_float(slot_cfg.ema_alpha, "ema_alpha")
    if not (0.0 < ema_alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in (0, 1], got {slot_cfg.ema_alpha!r}")
    _validate_positive_int(slot_cfg.update_interval, "update_interval")
    _validate_non_negative_int(slot_cfg.warmup_batches, "warmup_batches")
    _validate_finite_float(slot_cfg.down_hysteresis, "down_hysteresis")
    _validate_finite_float(slot_cfg.up_hysteresis, "up_hysteresis")
    _validate_non_negative_float(slot_cfg.ceiling_coeff, "ceiling_coeff")
    return sorted(set(slot_cfg.candidate_steps))


def _select_next_step(
    candidates: List[int],
    old_steps: int,
    ema_accept_len: float,
    slot_cfg: AdaptiveSlotConfig,
) -> Tuple[int, float]:
    """Replicate SGLang AdaptiveStepSlot._recompute_params exactly."""
    current_idx = candidates.index(old_steps)
    old_idx = current_idx

    if old_steps == 0:
        current_idx = min(current_idx + 1, len(candidates) - 1)
        target = candidates[current_idx]
        if target > 0 and ema_accept_len < 0.0:
            ema_accept_len = float(target - 1)
        return target, ema_accept_len

    while current_idx > 0:
        prev_step = candidates[current_idx - 1]
        drop_threshold = 0.5 if prev_step == 0 else prev_step - 0.5
        drop_threshold += slot_cfg.down_hysteresis
        if ema_accept_len <= drop_threshold:
            current_idx -= 1
        else:
            break

    if current_idx >= old_idx:
        while current_idx < len(candidates) - 1:
            curr_step = candidates[current_idx]
            rise_threshold = curr_step - 0.5 + slot_cfg.up_hysteresis
            if ema_accept_len > rise_threshold:
                current_idx += 1
            else:
                break

    target = candidates[current_idx]
    if slot_cfg.ceiling_coeff > 0.0:
        ceiling = max(1, math.ceil(ema_accept_len * slot_cfg.ceiling_coeff))
        if target > ceiling and target <= old_steps:
            while current_idx > 0 and candidates[current_idx] > ceiling:
                current_idx -= 1
            target = candidates[current_idx]
    return target, ema_accept_len


def simulate_adaptive_ema_controller(
    initial_steps: int,
    slot_cfg: AdaptiveSlotConfig,
    observed_accepts_per_batch: Sequence[Sequence[int]],
) -> List[AdaptiveStepTraceItem]:
    """Simulate SGLang-style AdaptiveStepSlot EMA updates and hysteresis switching.

    Note: Unlike upstream SGLang ``AdaptiveStepSlot.update`` which treats an empty
    inner batch as a no-op, this validator rejects empty inner batches explicitly.
    """
    _validate_non_negative_int(initial_steps, "initial_steps")
    candidates = _validate_slot_cfg(slot_cfg)

    current_steps = (
        initial_steps
        if initial_steps in candidates
        else candidates[len(candidates) // 2]
    )
    ema_accept_len = float(current_steps - 1)
    trace: List[AdaptiveStepTraceItem] = []

    for idx, batch_accepts in enumerate(observed_accepts_per_batch):
        if not batch_accepts:
            raise ValueError(f"observed_accepts_per_batch[{idx}] must be non-empty")
        for acc in batch_accepts:
            _validate_non_negative_int(acc, f"batch_accepts[{idx}]")

        batch_avg = sum(batch_accepts) / float(len(batch_accepts))
        if current_steps > 0:
            ema_accept_len = (
                1.0 - slot_cfg.ema_alpha
            ) * ema_accept_len + slot_cfg.ema_alpha * batch_avg

        batch_num = idx + 1
        switched = False
        if (
            batch_num > slot_cfg.warmup_batches
            and (batch_num - slot_cfg.warmup_batches) % slot_cfg.update_interval == 0
        ):
            target, ema_accept_len = _select_next_step(
                candidates, current_steps, ema_accept_len, slot_cfg
            )
            switched = target != current_steps
            current_steps = target

        trace.append(
            AdaptiveStepTraceItem(
                step_idx=idx,
                batch_avg_accept=batch_avg,
                ema_accept_len=ema_accept_len,
                selected_steps=current_steps,
                switched=switched,
            )
        )
    return trace


def _quantize_fp8_e4m3fn_scalar(x: float) -> float:
    """Round a non-negative scalar to the nearest representable IEEE E4M3FN value."""
    if not math.isfinite(x) or x <= 0.0:
        return 0.0
    if x >= _E4M3_MAX:
        return _E4M3_MAX
    sub_step = 2.0 ** -9
    if x < 2.0 ** -6:
        return round(x / sub_step) * sub_step
    exp = math.floor(math.log2(x))
    base = 2.0 ** exp
    mant_step = base / 8.0
    val = base + round((x - base) / mant_step) * mant_step
    return min(val, _E4M3_MAX)


def _quantize_e2m1_code(val: float) -> Tuple[int, float]:
    """Quantize a float into 4-bit E2M1 nibble code (0..15) and value with RTNE."""
    sign_bit = 1 if val < 0.0 else 0
    mag = min(abs(val), _FP4_MAX)
    idx = bisect.bisect_right(_E2M1_MIDPOINTS, mag)
    # Odd idx corresponds to odd-mantissa/exponent levels (0.5, 1.5, 3.0, 6.0);
    # midpoints tie-break to the adjacent even level (0.0, 1.0, 2.0, 4.0).
    if idx > 0 and mag == _E2M1_MIDPOINTS[idx - 1] and idx % 2 == 1:
        idx -= 1
    mag_q = _E2M1_LEVELS[idx]
    if idx == 0:
        return 0, 0.0
    return (sign_bit << 3) | idx, (-mag_q if sign_bit else mag_q)


def _validate_weight_matrix(weight: Sequence[Sequence[float]]) -> Tuple[int, int, float]:
    if not weight:
        raise ValueError("weight must have at least one row")
    rows = len(weight)
    cols = len(weight[0])
    if cols == 0 or cols % _NVFP4_BLOCK != 0:
        raise ValueError(
            f"NVFP4 requires K > 0 and K % {_NVFP4_BLOCK} == 0, got K={cols}"
        )
    amax = 0.0
    for r_idx, row in enumerate(weight):
        if len(row) != cols:
            raise ValueError(f"Row {r_idx} has length {len(row)} != {cols}")
        for val in row:
            amax = max(amax, abs(_validate_finite_float(val, f"weight[{r_idx}]")))
    return rows, cols, amax


def _quantize_nvfp4_row(
    row: Sequence[float],
    cols: int,
    global_scale: float,
) -> Tuple[List[int], List[float], float, float]:
    num_blocks = cols // _NVFP4_BLOCK
    row_scales = [0.0] * num_blocks
    row_nibbles = [0] * cols
    sq_err = 0.0
    sq_norm = 0.0

    for blk_idx in range(num_blocks):
        start = blk_idx * _NVFP4_BLOCK
        blk = [float(x) for x in row[start : start + _NVFP4_BLOCK]]
        blk_amax = max(abs(x) for x in blk)
        raw_scale = (
            blk_amax / (_FP4_MAX * global_scale)
            if (blk_amax > 0.0 and global_scale > 0.0)
            else 0.0
        )
        s_e4m3 = _quantize_fp8_e4m3fn_scalar(raw_scale)
        row_scales[blk_idx] = s_e4m3
        eff_step = s_e4m3 * global_scale
        for offset, orig in enumerate(blk):
            scaled = (orig / eff_step) if eff_step > 0.0 else 0.0
            code, q_mag = _quantize_e2m1_code(scaled)
            row_nibbles[start + offset] = code
            diff = q_mag * eff_step - orig
            sq_err += diff * diff
            sq_norm += orig * orig

    row_packed = [row_nibbles[k] | (row_nibbles[k + 1] << 4) for k in range(0, cols, 2)]
    return row_packed, row_scales, sq_err, sq_norm


def quantize_nvfp4_block16(
    weight: Sequence[Sequence[float]],
) -> Tuple[List[List[int]], List[List[float]], NVFP4QuantResult]:
    """Quantize a [N, K] weight matrix to NVFP4 (block=16, FP8 E4M3 block scale)."""
    rows, cols, amax = _validate_weight_matrix(weight)
    global_scale = amax / (_E4M3_MAX * _FP4_MAX) if amax > 0.0 else 1.0

    packed: List[List[int]] = []
    block_scales: List[List[float]] = []
    sq_err = 0.0
    sq_norm = 0.0
    for row in weight:
        row_packed, row_scales, row_err, row_norm = _quantize_nvfp4_row(
            row, cols, global_scale
        )
        packed.append(row_packed)
        block_scales.append(row_scales)
        sq_err += row_err
        sq_norm += row_norm

    packed_bytes = rows * (cols // 2)
    scale_bytes = rows * (cols // _NVFP4_BLOCK)
    total_bytes = packed_bytes + scale_bytes + 4
    bf16_bytes = rows * cols * 2
    rel_l2 = math.sqrt(sq_err / sq_norm) if sq_norm > 0.0 else 0.0
    summary = NVFP4QuantResult(
        rows=rows,
        cols=cols,
        global_scale=global_scale,
        packed_bytes=packed_bytes,
        scale_bytes=scale_bytes,
        total_bytes=total_bytes,
        bf16_bytes=bf16_bytes,
        compression_ratio=total_bytes / float(bf16_bytes),
        rel_l2_error=rel_l2,
    )
    return packed, block_scales, summary


@dataclass(frozen=True)
class _SlotScore:
    survival: float
    req_idx: int
    step_idx: int


def _collect_survival_slots(
    num_non_draft_tokens: Sequence[int],
    scheduled_drafts: Sequence[int],
    confidences: Sequence[Sequence[float]],
    kv_lens: Sequence[int],
) -> Tuple[int, int, int, List[_SlotScore]]:
    num_reqs = len(num_non_draft_tokens)
    if num_reqs == 0:
        raise ValueError("num_non_draft_tokens must be non-empty")
    if (
        len(scheduled_drafts) != num_reqs
        or len(confidences) != num_reqs
        or len(kv_lens) != num_reqs
    ):
        raise ValueError("Per-request inputs must have identical length")

    non_draft_total = 0
    total_drafts = 0
    total_kv = 0
    slots: List[_SlotScore] = []
    for req_idx in range(num_reqs):
        non_draft_total += _validate_positive_int(
            num_non_draft_tokens[req_idx], f"num_non_draft[{req_idx}]"
        )
        sd = _validate_non_negative_int(
            scheduled_drafts[req_idx], f"scheduled_drafts[{req_idx}]"
        )
        total_drafts += sd
        total_kv += _validate_non_negative_int(kv_lens[req_idx], f"kv_lens[{req_idx}]")
        if len(confidences[req_idx]) < sd:
            raise ValueError(
                f"confidences[{req_idx}] length {len(confidences[req_idx])} < {sd}"
            )
        surv = 1.0
        for step_idx in range(sd):
            conf = _validate_finite_float(
                confidences[req_idx][step_idx], f"confidences[{req_idx}][{step_idx}]"
            )
            if not (0.0 <= conf <= 1.0):
                raise ValueError(
                    f"confidences[{req_idx}][{step_idx}]={conf!r} must be in [0, 1]"
                )
            surv *= conf
            slots.append(_SlotScore(survival=surv, req_idx=req_idx, step_idx=step_idx))
    return non_draft_total, total_drafts, total_kv, slots


def optimize_vllm_adaptive_draft_budget(
    num_non_draft_tokens: Sequence[int],
    scheduled_drafts: Sequence[int],
    confidences: Sequence[Sequence[float]],
    kv_lens: Sequence[int],
    draft_cost_ms: float,
    verify_cost_table: Sequence[float],
    kv_cost_ms_per_token: float,
    max_total_logits: int,
    num_bonus_tokens: int = 1,
) -> AdaptiveBudgetDecision:
    """Solve vLLM AdaptiveVerificationManager optimal draft budget and per-req split."""
    _validate_non_negative_float(draft_cost_ms, "draft_cost_ms")
    _validate_non_negative_float(kv_cost_ms_per_token, "kv_cost_ms_per_token")
    _validate_positive_int(max_total_logits, "max_total_logits")
    _validate_positive_int(num_bonus_tokens, "num_bonus_tokens")
    if not verify_cost_table:
        raise ValueError("verify_cost_table must be non-empty")
    for idx, cost in enumerate(verify_cost_table):
        _validate_positive_float(cost, f"verify_cost_table[{idx}]")

    non_draft_total, total_drafts, total_kv, slots = _collect_survival_slots(
        num_non_draft_tokens, scheduled_drafts, confidences, kv_lens
    )
    if non_draft_total >= len(verify_cost_table):
        raise ValueError(
            f"verify_cost_table length {len(verify_cost_table)} must exceed "
            f"total non-draft tokens {non_draft_total}"
        )

    num_reqs = len(num_non_draft_tokens)
    max_budget = min(
        total_drafts,
        max(0, max_total_logits - num_reqs * num_bonus_tokens),
        len(verify_cost_table) - 1 - non_draft_total,
    )
    slots.sort(key=lambda s: (-s.survival, s.req_idx, s.step_idx))
    top_slots = slots[:max_budget]

    cum_accepted = [float(num_reqs)]
    for slot in top_slots:
        cum_accepted.append(cum_accepted[-1] + slot.survival)

    kv_read_cost = kv_cost_ms_per_token * float(total_kv)
    best_budget = 0
    best_rate = -1.0
    best_cost = 1.0
    for budget in range(max_budget + 1):
        step_cost = (
            draft_cost_ms
            + kv_read_cost
            + float(verify_cost_table[non_draft_total + budget])
        )
        rate = cum_accepted[budget] / step_cost
        if rate > best_rate:
            best_rate = rate
            best_budget = budget
            best_cost = step_cost

    admitted = [0] * num_reqs
    for slot in top_slots[:best_budget]:
        admitted[slot.req_idx] += 1

    return AdaptiveBudgetDecision(
        draft_budget=best_budget,
        best_tokens_per_ms=best_rate,
        admitted_drafts_per_req=tuple(admitted),
        estimated_accepted_tokens=cum_accepted[best_budget],
        estimated_step_cost_ms=best_cost,
    )


def _validate_prob_dist(probs: Sequence[float], name: str) -> List[float]:
    if not probs:
        raise ValueError(f"{name} must be non-empty")
    out = [_validate_non_negative_float(p, f"{name}[{i}]") for i, p in enumerate(probs)]
    total = sum(out)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{name} must sum to 1.0, got {total}")
    return out


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, prob in enumerate(probs):
        acc += prob
        if u < acc:
            return idx
    return len(probs) - 1


def simulate_quantized_draft_acceptance(
    target_probs: Sequence[float],
    draft_probs: Sequence[float],
    num_trials: int,
    seed: int = 42,
    *,
    quantized_target_probs: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Verify distribution fidelity and acceptance rate under draft vs target quant."""
    p_true = _validate_prob_dist(target_probs, "target_probs")
    q = _validate_prob_dist(draft_probs, "draft_probs")
    if len(p_true) != len(q):
        raise ValueError("target_probs and draft_probs must have identical vocab size")
    p_verify = (
        _validate_prob_dist(quantized_target_probs, "quantized_target_probs")
        if quantized_target_probs is not None
        else p_true
    )
    if len(p_verify) != len(p_true):
        raise ValueError("quantized_target_probs must match target_probs vocab size")
    _validate_positive_int(num_trials, "num_trials")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    rng = random.Random(seed)
    vocab = len(p_true)
    counts = [0] * vocab
    accepted = 0
    res = [max(0.0, p_verify[i] - q[i]) for i in range(vocab)]
    res_sum = sum(res)
    res_dist = [r / res_sum for r in res] if res_sum > 0.0 else list(p_verify)

    for _ in range(num_trials):
        draft_tok = _sample_categorical(q, rng)
        accept_prob = min(1.0, p_verify[draft_tok] / q[draft_tok]) if q[draft_tok] > 0.0 else 0.0
        if rng.random() < accept_prob:
            accepted += 1
            counts[draft_tok] += 1
        else:
            counts[_sample_categorical(res_dist, rng)] += 1

    empirical = [c / float(num_trials) for c in counts]
    tv_distance = 0.5 * sum(abs(empirical[i] - p_true[i]) for i in range(vocab))
    theoretical_accept = sum(min(p_verify[i], q[i]) for i in range(vocab))
    return {
        "empirical_dist": empirical,
        "tv_distance_vs_true_target": tv_distance,
        "empirical_accept_rate": accepted / float(num_trials),
        "theoretical_accept_rate": theoretical_accept,
    }
