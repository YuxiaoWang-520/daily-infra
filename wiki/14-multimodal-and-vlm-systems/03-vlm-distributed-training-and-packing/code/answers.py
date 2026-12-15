"""Reference implementations for Chapter 14.03: VLM distributed training & packing."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

_MAX_FLOAT = float("inf")


@dataclass(frozen=True)
class LayerProfile:
    """Per-layer forward and decomposed backward timing profile."""

    name: str
    fwd_ms: float
    bwd_w_ms: float
    bwd_d_ms: float
    frozen: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        for val in (self.fwd_ms, self.bwd_w_ms, self.bwd_d_ms):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("layer timings must be finite and non-negative")


@dataclass(frozen=True)
class FrozenPPPlan:
    """Result of frozen-aware pipeline stage partitioning."""

    per_layer_bwd_ms: tuple[float, ...]
    per_layer_total_ms: tuple[float, ...]
    stage_ranges: tuple[tuple[int, int], ...]
    stage_costs_ms: tuple[float, ...]
    bottleneck_ms: float


@dataclass(frozen=True)
class PackedSampleSpec:
    """One multimodal training sample before visual placeholder expansion."""

    text_tokens: tuple[int, ...]
    loss_mask: tuple[int, ...]
    image_patch_counts: tuple[int, ...]
    image_token_id: int = -200

    def __post_init__(self) -> None:
        if not self.text_tokens:
            raise ValueError("text_tokens must be non-empty")
        if len(self.text_tokens) != len(self.loss_mask):
            raise ValueError("text_tokens and loss_mask must have identical lengths")
        if any(m not in (0, 1) or isinstance(m, bool) for m in self.loss_mask):
            raise ValueError("loss_mask entries must be 0 or 1")
        if any(p <= 0 or isinstance(p, bool) for p in self.image_patch_counts):
            raise ValueError("image_patch_counts must contain positive integers")
        placeholders = sum(1 for tok in self.text_tokens if tok == self.image_token_id)
        if placeholders != len(self.image_patch_counts):
            raise ValueError(
                f"placeholder count ({placeholders}) != len(image_patch_counts) "
                f"({len(self.image_patch_counts)})"
            )


@dataclass(frozen=True)
class DualPackedResult:
    """Dual-space THD packing metadata for Vision Encoder and LLM Backbone."""

    vision_cu_seqlens: torch.Tensor
    vision_max_seqlen: int
    llm_cu_seqlens: torch.Tensor
    llm_max_seqlen: int
    expanded_tokens: torch.Tensor
    expanded_loss_mask: torch.Tensor
    num_valid_loss_tokens: int


@dataclass(frozen=True)
class HeteroClusterSpec:
    """Cluster budget and per-module TP timing curves for DistTrain allocation."""

    total_gpus: int
    global_batch_size: int
    microbatch_size: int
    encoder_fwd_by_tp: dict[int, float]
    llm_fwd_by_tp: dict[int, float]
    max_pp_enc: int = 4
    max_pp_lm: int = 16

    def __post_init__(self) -> None:
        if self.total_gpus < 2:
            raise ValueError("total_gpus must be >= 2")
        if self.global_batch_size <= 0 or self.microbatch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if self.global_batch_size % self.microbatch_size != 0:
            raise ValueError("global_batch_size must be divisible by microbatch_size")
        if not self.encoder_fwd_by_tp or not self.llm_fwd_by_tp:
            raise ValueError("encoder_fwd_by_tp and llm_fwd_by_tp must be non-empty")
        if self.max_pp_enc <= 0 or self.max_pp_lm <= 0:
            raise ValueError("max_pp_enc and max_pp_lm must be positive")
        for tp, val in (*self.encoder_fwd_by_tp.items(), *self.llm_fwd_by_tp.items()):
            if tp <= 0 or not math.isfinite(val) or val <= 0.0:
                raise ValueError("TP degrees and timings must be finite and positive")


@dataclass(frozen=True)
class AllocationPlan:
    """Disaggregated GPU allocation and parallelism configuration."""

    x_enc_gpus: int
    tp_enc: int
    dp_enc: int
    pp_enc: int
    y_llm_gpus: int
    tp_lm: int
    dp_lm: int
    pp_lm: int
    t_enc_stage_ms: float
    t_llm_stage_ms: float
    bottleneck_stage_ms: float
    iter_compute_ms: float


@dataclass(frozen=True)
class GradSyncReport:
    """Comparison of naive vs partial-participation compensated gradient sync."""

    active_ranks: int
    total_dp_ranks: int
    global_tokens: int
    has_missing_rank_grad_without_anchor: bool
    naive_avg_max_abs_err: float
    corrected_avg_max_abs_err: float
    per_token_sum_max_abs_err: float


@dataclass
class _1F1BSchedule:
    """Mutable state and costs for synchronous 1F1B makespan simulation."""

    encoder_costs: Sequence[float]
    pp_size: int
    llm_stage_cost: float
    stage_free: list[float]
    fwd_done: list[list[float]]
    bwd_done: list[list[float]]
    next_fwd: list[int]
    next_bwd: list[int]


@dataclass(frozen=True)
class _LLMChoice:
    """Fixed LLM grid choice passed to encoder search."""

    tp_lm: int
    pp_lm: int
    dp_lm: int
    t_llm_ms: float
    num_microbatches: int


@dataclass(frozen=True)
class _TinyVLM:
    """Three-layer CPU VLM used to verify gradient sync math."""

    encoder: nn.Linear
    projector: nn.Linear
    lm_head: nn.Linear

    @property
    def vision_params(self) -> tuple[torch.Tensor, ...]:
        """Trainable parameters in encoder and projector."""
        return (*self.encoder.parameters(), *self.projector.parameters())


def compute_frozen_aware_stage_costs(
    layers: Sequence[LayerProfile], num_stages: int
) -> FrozenPPPlan:
    """Compute Cornstarch Eqs. (1)-(3) backward costs and optimal PP split."""
    if not layers:
        raise ValueError("layers must be non-empty")
    if num_stages <= 0 or num_stages > len(layers):
        raise ValueError(f"num_stages ({num_stages}) must be in [1, {len(layers)}]")

    bwd_costs: list[float] = []
    total_costs: list[float] = []
    has_trainable_before = False
    for layer in layers:
        # Cornstarch Eq. (3): p(L_l) flips True once any earlier/current layer trains.
        has_trainable_before = has_trainable_before or (not layer.frozen)
        bwd_w = 0.0 if layer.frozen else layer.bwd_w_ms
        bwd_d = layer.bwd_d_ms if has_trainable_before else 0.0
        bwd_total = bwd_w + bwd_d
        bwd_costs.append(bwd_total)
        total_costs.append(layer.fwd_ms + bwd_total)

    stage_ranges = _partition_layers_min_bottleneck(total_costs, num_stages)
    stage_costs = tuple(sum(total_costs[start:end]) for start, end in stage_ranges)
    return FrozenPPPlan(
        per_layer_bwd_ms=tuple(bwd_costs),
        per_layer_total_ms=tuple(total_costs),
        stage_ranges=stage_ranges,
        stage_costs_ms=stage_costs,
        bottleneck_ms=max(stage_costs),
    )


def _partition_layers_min_bottleneck(
    costs: Sequence[float], num_stages: int
) -> tuple[tuple[int, int], ...]:
    """Partition layer costs into num_stages contiguous spans minimizing max cost."""
    n = len(costs)
    prefix = [0.0] * (n + 1)
    for idx, val in enumerate(costs):
        prefix[idx + 1] = prefix[idx] + val

    dp = [[_MAX_FLOAT] * (n + 1) for _ in range(num_stages + 1)]
    split = [[-1] * (n + 1) for _ in range(num_stages + 1)]
    for end in range(1, n + 1):
        dp[1][end] = prefix[end]
        split[1][end] = 0

    for stage in range(2, num_stages + 1):
        for end in range(stage, n + 1):
            for prev_end in range(stage - 1, end):
                candidate = max(dp[stage - 1][prev_end], prefix[end] - prefix[prev_end])
                if candidate < dp[stage][end]:
                    dp[stage][end] = candidate
                    split[stage][end] = prev_end

    ranges: list[tuple[int, int]] = []
    cur_end = n
    for stage in range(num_stages, 0, -1):
        start = split[stage][cur_end]
        if start < 0:
            raise ValueError("DP partitioning failed due to invalid layer costs")
        ranges.append((start, cur_end))
        cur_end = start
    ranges.reverse()
    return tuple(ranges)


def lpt_balance_dp_samples(
    sample_costs: Sequence[float], dp_size: int
) -> tuple[list[list[int]], list[float]]:
    """Assign samples to DP groups via LPT to minimize max per-rank load."""
    if dp_size <= 0:
        raise ValueError("dp_size must be positive")
    if not sample_costs:
        raise ValueError("sample_costs must be non-empty")
    if any(cost < 0.0 or not math.isfinite(cost) for cost in sample_costs):
        raise ValueError("sample_costs must be finite and non-negative")

    indexed = sorted(enumerate(sample_costs), key=lambda pair: (-pair[1], pair[0]))
    groups: list[list[int]] = [[] for _ in range(dp_size)]
    loads = [0.0] * dp_size
    heap: list[tuple[float, int]] = [(0.0, rank) for rank in range(dp_size)]
    heapq.heapify(heap)

    for sample_idx, cost in indexed:
        cur_load, rank = heapq.heappop(heap)
        groups[rank].append(sample_idx)
        new_load = cur_load + cost
        loads[rank] = new_load
        heapq.heappush(heap, (new_load, rank))
    return groups, loads


def simulate_1f1b_makespan(
    encoder_costs: Sequence[float],
    pp_size: int,
    llm_stage_cost: float = 4.0,
) -> float:
    """Simulate 1F1B makespan with Stage-0 encoder costs and uniform LLM stages."""
    _validate_1f1b_inputs(encoder_costs, pp_size, llm_stage_cost)
    num_mb = len(encoder_costs)
    sched = _1F1BSchedule(
        encoder_costs=encoder_costs,
        pp_size=pp_size,
        llm_stage_cost=llm_stage_cost,
        stage_free=[0.0] * pp_size,
        fwd_done=[[0.0] * num_mb for _ in range(pp_size)],
        bwd_done=[[0.0] * num_mb for _ in range(pp_size)],
        next_fwd=[0] * pp_size,
        next_bwd=[0] * pp_size,
    )
    progressed = True
    while progressed:
        progressed = False
        for stage in range(pp_size):
            if _advance_stage_1f1b(sched, stage):
                progressed = True

    return max(sched.stage_free)


def _validate_1f1b_inputs(
    encoder_costs: Sequence[float], pp_size: int, llm_stage_cost: float
) -> None:
    """Validate 1F1B simulation and ordering inputs."""
    if pp_size <= 0:
        raise ValueError("pp_size must be positive")
    if not math.isfinite(llm_stage_cost) or llm_stage_cost <= 0.0:
        raise ValueError("llm_stage_cost must be finite and positive")
    if not encoder_costs:
        raise ValueError("encoder_costs must be non-empty")
    if any(cost < 0.0 or not math.isfinite(cost) for cost in encoder_costs):
        raise ValueError("encoder_costs must be finite and non-negative")
    if len(encoder_costs) < pp_size:
        raise ValueError(
            f"1F1B requires num_microbatches ({len(encoder_costs)}) >= {pp_size}"
        )


def _advance_stage_1f1b(sched: _1F1BSchedule, stage: int) -> bool:
    """Advance warmup/steady/cooldown operations for one stage."""
    num_mb = len(sched.encoder_costs)
    warmup = sched.pp_size - 1 - stage
    did_work = False

    while sched.next_fwd[stage] < min(warmup, num_mb):
        if stage > 0 and sched.next_fwd[stage - 1] <= sched.next_fwd[stage]:
            break
        _exec_fwd(sched, stage)
        did_work = True

    while sched.next_bwd[stage] < num_mb:
        mb_bwd = sched.next_bwd[stage]
        if sched.next_fwd[stage] < min(mb_bwd + warmup + 1, num_mb):
            if stage > 0 and sched.next_fwd[stage - 1] <= sched.next_fwd[stage]:
                break
            _exec_fwd(sched, stage)
            did_work = True
            continue
        if stage < sched.pp_size - 1 and sched.next_bwd[stage + 1] <= mb_bwd:
            break
        _exec_bwd(sched, stage)
        did_work = True

    return did_work


def _exec_fwd(sched: _1F1BSchedule, stage: int) -> None:
    """Execute next forward microbatch on one stage."""
    mb = sched.next_fwd[stage]
    dep = sched.fwd_done[stage - 1][mb] if stage > 0 else 0.0
    cost = sched.encoder_costs[mb] if stage == 0 else sched.llm_stage_cost
    finish = max(sched.stage_free[stage], dep) + cost
    sched.stage_free[stage] = finish
    sched.fwd_done[stage][mb] = finish
    sched.next_fwd[stage] += 1


def _exec_bwd(sched: _1F1BSchedule, stage: int) -> None:
    """Execute next backward microbatch on one stage."""
    mb = sched.next_bwd[stage]
    dep = (
        sched.bwd_done[stage + 1][mb]
        if stage < sched.pp_size - 1
        else sched.fwd_done[stage][mb]
    )
    cost = 2.0 * (sched.encoder_costs[mb] if stage == 0 else sched.llm_stage_cost)
    finish = max(sched.stage_free[stage], sched.fwd_done[stage][mb], dep) + cost
    sched.stage_free[stage] = finish
    sched.bwd_done[stage][mb] = finish
    sched.next_bwd[stage] += 1


def _stage0_bubble_interval(
    prefix_costs: Sequence[float],
    pp_size: int,
    llm_stage_cost: float,
    bwd_mb_idx: int,
) -> float:
    """Estimate idle Stage-0 window before bwd_mb_idx returns from later stages."""
    if pp_size <= 1:
        return 0.0
    downstream_rt = 3.0 * (pp_size - 1) * llm_stage_cost
    prior_stage0_busy = sum(prefix_costs[1 : bwd_mb_idx + 1])
    return max(0.0, downstream_rt - prior_stage0_busy)


def order_1f1b_microbatches(
    encoder_costs: Sequence[float],
    pp_size: int,
    llm_stage_cost: float = 4.0,
) -> tuple[list[int], float, float]:
    """Order microbatches via DistTrain Alg. 2 (min first, next p-1 min at tail)."""
    _validate_1f1b_inputs(encoder_costs, pp_size, llm_stage_cost)
    orig_makespan = simulate_1f1b_makespan(encoder_costs, pp_size, llm_stage_cost)
    by_cost = sorted(enumerate(encoder_costs), key=lambda pair: (pair[1], pair[0]))

    first_idx = by_cost[0][0]
    tail_count = min(pp_size - 1, max(0, len(by_cost) - 1))
    tail_indices = [idx for idx, _ in by_cost[1 : 1 + tail_count]]
    middle_pool = [idx for idx, _ in by_cost[1 + tail_count :]]

    ordered = [first_idx]
    bwd_cursor = 0
    while middle_pool:
        interval = _stage0_bubble_interval(
            [encoder_costs[i] for i in ordered], pp_size, llm_stage_cost, bwd_cursor
        )
        best_pos = min(
            range(len(middle_pool)),
            key=lambda pos: abs(encoder_costs[middle_pool[pos]] - interval),
        )
        ordered.append(middle_pool.pop(best_pos))
        bwd_cursor += 1

    ordered.extend(tail_indices)
    ordered_costs = [encoder_costs[idx] for idx in ordered]
    opt_makespan = simulate_1f1b_makespan(ordered_costs, pp_size, llm_stage_cost)
    return ordered, orig_makespan, opt_makespan


def build_dual_packed_cu_seqlens(
    samples: Sequence[PackedSampleSpec], max_llm_seq_len: int
) -> DualPackedResult:
    """Build vision & LLM THD cu_seqlens with expansion and truncation clamping."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if max_llm_seq_len <= 0:
        raise ValueError("max_llm_seq_len must be positive")

    expanded_tokens, expanded_masks, raw_llm_cu, image_spans = _expand_all_samples(
        samples
    )
    truncated_tokens = expanded_tokens[:max_llm_seq_len]
    truncated_mask = expanded_masks[:max_llm_seq_len]
    actual_len = len(truncated_tokens)

    surviving_vision_lengths = _surviving_vision_lengths(image_spans, actual_len)
    vision_cu = _cumsum_int32(surviving_vision_lengths)
    vision_max = max(surviving_vision_lengths) if surviving_vision_lengths else 0

    llm_cu = _clamp_and_dedup_cu_seqlens(raw_llm_cu, actual_len)
    llm_max = int((llm_cu[1:] - llm_cu[:-1]).max().item()) if len(llm_cu) > 1 else 0
    tokens_tensor = torch.tensor(truncated_tokens, dtype=torch.int64)
    mask_tensor = torch.tensor(truncated_mask, dtype=torch.int64)
    return DualPackedResult(
        vision_cu_seqlens=vision_cu,
        vision_max_seqlen=vision_max,
        llm_cu_seqlens=llm_cu,
        llm_max_seqlen=llm_max,
        expanded_tokens=tokens_tensor,
        expanded_loss_mask=mask_tensor,
        num_valid_loss_tokens=int(mask_tensor.sum().item()),
    )


def _expand_all_samples(
    samples: Sequence[PackedSampleSpec],
) -> tuple[list[int], list[int], list[int], list[tuple[int, int]]]:
    """Expand placeholders across samples and track each image's token span."""
    expanded_tokens: list[int] = []
    expanded_masks: list[int] = []
    raw_llm_cu = [0]
    image_spans: list[tuple[int, int]] = []

    for sample in samples:
        offset = len(expanded_tokens)
        s_tokens, s_mask, s_spans = _expand_single_sample(sample, offset)
        expanded_tokens.extend(s_tokens)
        expanded_masks.extend(s_mask)
        image_spans.extend(s_spans)
        raw_llm_cu.append(raw_llm_cu[-1] + len(s_tokens))
    return expanded_tokens, expanded_masks, raw_llm_cu, image_spans


def _expand_single_sample(
    sample: PackedSampleSpec, base_offset: int
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """Expand <image> placeholders and return tokens, loss mask, and image spans."""
    tokens_out: list[int] = []
    mask_out: list[int] = []
    spans: list[tuple[int, int]] = []
    patch_iter = iter(sample.image_patch_counts)

    for tok, mask_val in zip(sample.text_tokens, sample.loss_mask, strict=True):
        if tok == sample.image_token_id:
            if mask_out:
                # Mirror llava_model.py L1010-1023: pre-image token skips image loss.
                mask_out[-1] = 0
            patches = next(patch_iter)
            start = base_offset + len(tokens_out)
            spans.append((start, start + patches))
            tokens_out.extend([sample.image_token_id] * patches)
            mask_out.extend([0] * patches)
        else:
            tokens_out.append(tok)
            mask_out.append(mask_val)
    return tokens_out, mask_out, spans


def _surviving_vision_lengths(
    image_spans: Sequence[tuple[int, int]], actual_len: int
) -> list[int]:
    """Keep image patch counts overlapping [0, actual_len) to sync with tokens."""
    lengths: list[int] = []
    for start, end in image_spans:
        overlap = min(end, actual_len) - start
        if overlap > 0:
            lengths.append(overlap)
    return lengths


def _clamp_and_dedup_cu_seqlens(raw_cu: Sequence[int], actual_len: int) -> torch.Tensor:
    """Mirror llava_model.py L1800-1818: clamp cu_seqlens and remove duplicates."""
    cu_tensor = torch.tensor(raw_cu, dtype=torch.int32).clamp(max=actual_len)
    keep = torch.ones(len(cu_tensor), dtype=torch.bool)
    keep[1:] = cu_tensor[1:] != cu_tensor[:-1]
    return cu_tensor[keep]


def _cumsum_int32(lengths: Sequence[int]) -> torch.Tensor:
    """Build [0, l1, l1+l2, ...] int32 cumulative sequence lengths."""
    if not lengths:
        return torch.tensor([0], dtype=torch.int32)
    t = torch.tensor(lengths, dtype=torch.int32)
    return torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(t, dim=0)])


def solve_disaggregated_vlm_allocation(spec: HeteroClusterSpec) -> AllocationPlan:
    """Find disaggregated (TP, DP, PP) and GPU split (x, y) for min bottleneck."""
    best: AllocationPlan | None = None
    bs = spec.global_batch_size
    m = spec.microbatch_size

    for tp_lm, c_lm in sorted(spec.llm_fwd_by_tp.items()):
        for pp_lm in range(1, spec.max_pp_lm + 1):
            for dp_lm in range(1, bs // m + 1):
                if bs % (dp_lm * m) != 0 or tp_lm * pp_lm * dp_lm >= spec.total_gpus:
                    continue
                llm = _LLMChoice(
                    tp_lm, pp_lm, dp_lm, (c_lm * m) / pp_lm, bs // (dp_lm * m)
                )
                candidate = _best_encoder_for_llm(spec, llm)
                if candidate is not None and (
                    best is None or _is_better_plan(candidate, best)
                ):
                    best = candidate

    if best is None:
        raise ValueError("No valid disaggregated GPU allocation found for cluster")
    return best


def _best_encoder_for_llm(
    spec: HeteroClusterSpec, llm: _LLMChoice
) -> AllocationPlan | None:
    """Evaluate all feasible encoder grids for a fixed LLM configuration."""
    y_gpus = llm.tp_lm * llm.pp_lm * llm.dp_lm
    remaining = spec.total_gpus - y_gpus
    best: AllocationPlan | None = None
    enc_flow = llm.dp_lm * spec.microbatch_size

    for tp_enc, c_me in sorted(spec.encoder_fwd_by_tp.items()):
        for pp_enc in range(1, spec.max_pp_enc + 1):
            for dp_enc in range(1, enc_flow + 1):
                x_gpus = tp_enc * pp_enc * dp_enc
                if enc_flow % dp_enc != 0 or x_gpus > remaining:
                    continue
                t_enc = (enc_flow / dp_enc) * (c_me / pp_enc)
                bottleneck = max(t_enc, llm.t_llm_ms)
                iter_ms = (llm.num_microbatches + llm.pp_lm - 1) * bottleneck
                plan = AllocationPlan(
                    x_enc_gpus=x_gpus,
                    tp_enc=tp_enc,
                    dp_enc=dp_enc,
                    pp_enc=pp_enc,
                    y_llm_gpus=y_gpus,
                    tp_lm=llm.tp_lm,
                    dp_lm=llm.dp_lm,
                    pp_lm=llm.pp_lm,
                    t_enc_stage_ms=t_enc,
                    t_llm_stage_ms=llm.t_llm_ms,
                    bottleneck_stage_ms=bottleneck,
                    iter_compute_ms=iter_ms,
                )
                if best is None or _is_better_plan(plan, best):
                    best = plan
    return best


def _is_better_plan(cand: AllocationPlan, cur: AllocationPlan) -> bool:
    """Compare allocation plans by iteration time, then GPU count, then balance."""
    if not math.isclose(
        cand.iter_compute_ms, cur.iter_compute_ms, rel_tol=1e-9, abs_tol=1e-9
    ):
        return cand.iter_compute_ms < cur.iter_compute_ms
    cand_gpus = cand.x_enc_gpus + cand.y_llm_gpus
    cur_gpus = cur.x_enc_gpus + cur.y_llm_gpus
    if cand_gpus != cur_gpus:
        return cand_gpus < cur_gpus
    return abs(cand.t_enc_stage_ms - cand.t_llm_stage_ms) < abs(
        cur.t_enc_stage_ms - cur.t_llm_stage_ms
    )


def simulate_partial_participation_grad_sync(
    rank_image_batches: Sequence[torch.Tensor | None],
    rank_text_tokens: Sequence[int],
) -> GradSyncReport:
    """Simulate DDP AVG vs per-token SUM sync when ranks have zero images."""
    in_dim, active_ranks = _validate_grad_sync_inputs(
        rank_image_batches, rank_text_tokens
    )
    vlm = _init_tiny_vlm(in_dim)
    n_global = sum(rank_text_tokens)
    ref_sum = _compute_reference_grads(vlm, rank_image_batches, float(n_global))
    ref_mean = _compute_reference_grads(vlm, rank_image_batches, float(active_ranks))

    summed_grads, missing_without_anchor = _collect_rank_grads(vlm, rank_image_batches)
    d_vis = len(rank_image_batches)
    naive_avg = [g / float(d_vis) for g in summed_grads]
    corrected_avg = [g * (float(d_vis) / float(active_ranks)) for g in naive_avg]
    per_token_sum = [g / float(n_global) for g in summed_grads]

    return GradSyncReport(
        active_ranks=active_ranks,
        total_dp_ranks=d_vis,
        global_tokens=n_global,
        has_missing_rank_grad_without_anchor=missing_without_anchor,
        naive_avg_max_abs_err=_max_abs_diff(naive_avg, ref_mean),
        corrected_avg_max_abs_err=_max_abs_diff(corrected_avg, ref_mean),
        per_token_sum_max_abs_err=_max_abs_diff(per_token_sum, ref_sum),
    )


def _validate_grad_sync_inputs(
    rank_image_batches: Sequence[torch.Tensor | None],
    rank_text_tokens: Sequence[int],
) -> tuple[int, int]:
    """Validate rank image batches and token counts; return (in_dim, active_ranks)."""
    if not rank_image_batches:
        raise ValueError("rank_image_batches must be non-empty")
    if len(rank_image_batches) != len(rank_text_tokens):
        raise ValueError("rank_image_batches and rank_text_tokens length mismatch")
    if any(isinstance(t, bool) or t <= 0 for t in rank_text_tokens):
        raise ValueError("rank_text_tokens must contain positive integers")

    active = [img for img in rank_image_batches if img is not None and img.numel() > 0]
    if not active:
        raise ValueError("At least one DP rank must contain image inputs")

    in_dim = active[0].shape[-1]
    for img in rank_image_batches:
        if img is None:
            continue
        if img.ndim != 2 or img.shape[-1] != in_dim:
            raise ValueError("Each image tensor must have shape [num_imgs, in_dim]")
        if not img.is_floating_point() or not torch.isfinite(img).all():
            raise ValueError("Image tensors must be finite floating-point tensors")
    return in_dim, len(active)


def _init_tiny_vlm(in_dim: int) -> _TinyVLM:
    """Initialize deterministic CPU linear modules without mutating global RNG."""
    with torch.random.fork_rng():
        torch.manual_seed(42)
        return _TinyVLM(
            encoder=nn.Linear(in_dim, 4, bias=False),
            projector=nn.Linear(4, 4, bias=False),
            lm_head=nn.Linear(4, 1, bias=False),
        )


def _collect_rank_grads(
    vlm: _TinyVLM, rank_image_batches: Sequence[torch.Tensor | None]
) -> tuple[list[torch.Tensor], bool]:
    """Accumulate per-rank vision gradients using zero-anchor on empty-image ranks."""
    missing_without_anchor = False
    summed = [torch.zeros_like(p) for p in vlm.vision_params]
    for img_batch in rank_image_batches:
        if img_batch is None or img_batch.numel() == 0:
            missing_without_anchor = True
            rank_grads = _zero_anchor_grads(vlm)
        else:
            loss = vlm.lm_head(vlm.projector(torch.tanh(vlm.encoder(img_batch)))).sum()
            rank_grads = [
                g.detach() for g in torch.autograd.grad(loss, vlm.vision_params)
            ]
        for acc, g in zip(summed, rank_grads, strict=True):
            acc.add_(g)
    return summed, missing_without_anchor


def _compute_reference_grads(
    vlm: _TinyVLM,
    rank_image_batches: Sequence[torch.Tensor | None],
    denom: float,
) -> list[torch.Tensor]:
    """Compute reference encoder+projector gradients over all active batches."""
    losses = [
        vlm.lm_head(vlm.projector(torch.tanh(vlm.encoder(img)))).sum()
        for img in rank_image_batches
        if img is not None and img.numel() > 0
    ]
    total_loss = torch.stack(losses).sum() / denom
    return [
        g.detach().clone() for g in torch.autograd.grad(total_loss, vlm.vision_params)
    ]


def _zero_anchor_grads(vlm: _TinyVLM) -> list[torch.Tensor]:
    """Compute zero-contribution anchor gradients matching encoder device and dtype."""
    dummy = torch.zeros(
        1,
        vlm.encoder.in_features,
        device=vlm.encoder.weight.device,
        dtype=vlm.encoder.weight.dtype,
    )
    anchor = 0.0 * vlm.projector(vlm.encoder(dummy)).sum()
    return [g.detach() for g in torch.autograd.grad(anchor, vlm.vision_params)]


def _max_abs_diff(lhs: Sequence[torch.Tensor], rhs: Sequence[torch.Tensor]) -> float:
    """Return max absolute elementwise difference across gradient tensor lists."""
    return max(float((a - b).abs().max().item()) for a, b in zip(lhs, rhs, strict=True))
