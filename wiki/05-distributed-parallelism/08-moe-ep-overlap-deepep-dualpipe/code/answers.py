"""Reference implementations for Section 05.08 DeepEP and DualPipe exercises."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from exercises import (
    HybridDispatchPlan,
    HybridStepResult,
    OverlapComparison,
    PipelineSimulationResult,
    PipelineTimingConfig,
    RankReceiveLayout,
    ScheduledOp,
    TopologyConfig,
)

BucketEntry = tuple[int, int, torch.Tensor, torch.Tensor]


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return ((value + alignment - 1) // alignment) * alignment


def _group_token_routes(
    expert_row: Sequence[int],
    cfg: TopologyConfig,
) -> dict[int, list[tuple[int, int, int, int]]]:
    """Group valid expert ids in one token by target scale-out node."""
    experts_per_rank = cfg.num_experts_per_rank
    node_groups: dict[int, list[tuple[int, int, int, int]]] = {}
    for k_i, raw_e in enumerate(expert_row):
        e = int(raw_e)
        if e < 0:
            continue
        if e >= cfg.num_experts:
            raise ValueError(f"expert index {e} exceeds num_experts {cfg.num_experts}")
        dst_rank = e // experts_per_rank
        dst_so = dst_rank // cfg.num_scaleup_ranks
        local_e = e % experts_per_rank
        node_groups.setdefault(dst_so, []).append((k_i, dst_rank, local_e, e))
    return node_groups


def plan_hybrid_dispatch(
    topk_idx: torch.Tensor,
    src_rank: int,
    cfg: TopologyConfig,
) -> HybridDispatchPlan:
    """Count naive, direct, and DeepEP hybrid dispatch traffic for a rank."""
    if topk_idx.ndim != 2:
        raise ValueError("topk_idx must have shape [num_tokens, num_topk]")
    if not (0 <= src_rank < cfg.num_ranks):
        raise ValueError(f"src_rank {src_rank} out of range [0, {cfg.num_ranks})")

    src_so = src_rank // cfg.num_scaleup_ranks
    src_su = src_rank % cfg.num_scaleup_ranks
    naive_ib = naive_nvl = direct_ib = direct_nvl = hybrid_ib = hybrid_nvl = 0
    max_nodes = 0

    for row in topk_idx.tolist():
        node_groups = _group_token_routes(row, cfg)
        dst_ranks = [item[1] for items in node_groups.values() for item in items]

        for r in dst_ranks:
            if r != src_rank:
                if r // cfg.num_scaleup_ranks != src_so:
                    naive_ib += 1
                else:
                    naive_nvl += 1

        for r in set(dst_ranks):
            if r != src_rank:
                if r // cfg.num_scaleup_ranks != src_so:
                    direct_ib += 1
                else:
                    direct_nvl += 1

        max_nodes = max(max_nodes, len(node_groups))
        for dst_so, items in node_groups.items():
            if dst_so != src_so:
                hybrid_ib += 1
            for dst_su in {it[1] % cfg.num_scaleup_ranks for it in items}:
                if dst_su != src_su:
                    hybrid_nvl += 1

    return HybridDispatchPlan(
        src_rank=src_rank,
        num_tokens=int(topk_idx.shape[0]),
        naive_ib_tokens=naive_ib,
        naive_nvlink_tokens=naive_nvl,
        direct_ib_tokens=direct_ib,
        direct_nvlink_tokens=direct_nvl,
        hybrid_ib_tokens=hybrid_ib,
        hybrid_nvlink_tokens=hybrid_nvl,
        hybrid_ib_bytes_bf16=hybrid_ib * cfg.hidden_bytes,
        hybrid_nvlink_bytes_bf16=hybrid_nvl * cfg.hidden_bytes,
        hybrid_ib_bytes_fp8=hybrid_ib * cfg.fp8_bytes,
        hybrid_nvlink_bytes_fp8=hybrid_nvl * cfg.fp8_bytes,
        max_target_nodes_per_token=max_nodes,
    )


def compute_aligned_expert_layout(
    all_topk_idx: Sequence[torch.Tensor],
    cfg: TopologyConfig,
) -> list[RankReceiveLayout]:
    """Compute Notify expert counts, alignment padding, and prefix sums."""
    if len(all_topk_idx) != cfg.num_ranks:
        raise ValueError(
            f"Expected {cfg.num_ranks} rank tensors, got {len(all_topk_idx)}"
        )

    per_rank_expert_counts = [
        [0] * cfg.num_experts_per_rank for _ in range(cfg.num_ranks)
    ]
    per_rank_dedup_recv = [[0] * cfg.num_ranks for _ in range(cfg.num_ranks)]

    for src_rank, topk_idx in enumerate(all_topk_idx):
        if topk_idx.ndim != 2:
            raise ValueError("Each topk_idx must be 2D [num_tokens, num_topk]")
        for row in topk_idx.tolist():
            node_groups = _group_token_routes(row, cfg)
            seen_ranks: set[int] = set()
            for items in node_groups.values():
                for _, dst_rank, local_e, _ in items:
                    per_rank_expert_counts[dst_rank][local_e] += 1
                    seen_ranks.add(dst_rank)
            for dst_rank in seen_ranks:
                per_rank_dedup_recv[dst_rank][src_rank] += 1

    layouts: list[RankReceiveLayout] = []
    for r in range(cfg.num_ranks):
        unaligned = tuple(per_rank_expert_counts[r])
        aligned = tuple(_align_up(c, cfg.expert_alignment) for c in unaligned)
        starts: list[int] = []
        psum: list[int] = []
        running = 0
        for u_cnt, a_cnt in zip(unaligned, aligned, strict=True):
            starts.append(running)
            psum.append(running + u_cnt)
            running += a_cnt

        layouts.append(
            RankReceiveLayout(
                rank=r,
                unaligned_counts=unaligned,
                aligned_counts=aligned,
                expert_starts=tuple(starts),
                psum_per_expert=tuple(psum),
                total_expanded_slots=running,
                dedup_recv_from_ranks=tuple(per_rank_dedup_recv[r]),
            )
        )
    return layouts


def _validate_step_inputs(
    x_per_rank: Sequence[torch.Tensor],
    topk_idx_per_rank: Sequence[torch.Tensor],
    topk_weights_per_rank: Sequence[torch.Tensor],
    cfg: TopologyConfig,
) -> int:
    if not (
        len(x_per_rank)
        == len(topk_idx_per_rank)
        == len(topk_weights_per_rank)
        == cfg.num_ranks
    ):
        raise ValueError("All per-rank sequences must have length cfg.num_ranks")
    for x in x_per_rank:
        if x.ndim != 2:
            raise ValueError("All x tensors must have shape [num_tokens, hidden]")
    hidden = int(x_per_rank[0].shape[1])
    for x, t_idx, t_w in zip(
        x_per_rank, topk_idx_per_rank, topk_weights_per_rank, strict=True
    ):
        if x.shape[1] != hidden:
            raise ValueError("All x tensors must share the same hidden dimension")
        if t_idx.ndim != 2 or t_idx.shape != t_w.shape or t_idx.shape[0] != x.shape[0]:
            raise ValueError("topk_idx and topk_weights shapes must match x.shape[0]")
    return hidden


def _dispatch_tokens(
    x_per_rank: Sequence[torch.Tensor],
    topk_idx_per_rank: Sequence[torch.Tensor],
    topk_weights_per_rank: Sequence[torch.Tensor],
    cfg: TopologyConfig,
) -> tuple[list[list[list[BucketEntry]]], int, int]:
    experts_per_rank = cfg.num_experts_per_rank
    expert_buckets: list[list[list[BucketEntry]]] = [
        [[] for _ in range(experts_per_rank)] for _ in range(cfg.num_ranks)
    ]
    dispatch_ib = 0
    dispatch_nvl = 0

    for src_rank in range(cfg.num_ranks):
        x = x_per_rank[src_rank]
        t_idx = topk_idx_per_rank[src_rank]
        t_w = topk_weights_per_rank[src_rank]
        src_so = src_rank // cfg.num_scaleup_ranks
        src_su = src_rank % cfg.num_scaleup_ranks

        for tok_i in range(int(x.shape[0])):
            node_groups = _group_token_routes(t_idx[tok_i].tolist(), cfg)
            for dst_so, items in node_groups.items():
                if dst_so != src_so:
                    dispatch_ib += 1
                seen_su: set[int] = set()
                for k_i, dst_rank, local_e, _ in items:
                    dst_su = dst_rank % cfg.num_scaleup_ranks
                    if dst_su != src_su and dst_su not in seen_su:
                        dispatch_nvl += 1
                    seen_su.add(dst_su)
                    expert_buckets[dst_rank][local_e].append(
                        (src_rank, tok_i, t_w[tok_i, k_i], x[tok_i])
                    )

    return expert_buckets, dispatch_ib, dispatch_nvl


def _execute_and_combine(
    expert_buckets: list[list[list[BucketEntry]]],
    layouts: list[RankReceiveLayout],
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    cfg: TopologyConfig,
    hidden: int,
    dtype: torch.dtype,
    device: torch.device,
    allow_multiple_reduction: bool,
) -> tuple[dict[tuple[int, int, int], list[torch.Tensor]], int, int]:
    experts_per_rank = cfg.num_experts_per_rank
    returned_parts: dict[tuple[int, int, int], list[torch.Tensor]] = {}
    combine_ib = 0
    combine_nvl = 0

    for dst_rank in range(cfg.num_ranks):
        layout = layouts[dst_rank]
        dst_so = dst_rank // cfg.num_scaleup_ranks
        dst_su = dst_rank % cfg.num_scaleup_ranks

        expanded = torch.zeros(
            (layout.total_expanded_slots, hidden), dtype=dtype, device=device
        )
        slots_meta: list[tuple[int, int, int, torch.Tensor]] = []

        for local_e in range(experts_per_rank):
            start = layout.expert_starts[local_e]
            bucket_items = expert_buckets[dst_rank][local_e]
            if not bucket_items:
                continue
            inputs = torch.stack([it[3] for it in bucket_items], dim=0)
            out_e = expert_fn(dst_rank * experts_per_rank + local_e, inputs)
            for offset, (src_rank, tok_i, w, _) in enumerate(bucket_items):
                slot = start + offset
                expanded[slot] = out_e[offset]
                slots_meta.append((slot, src_rank, tok_i, w))

        for local_e in range(experts_per_rank):
            pad_start = layout.expert_starts[local_e] + layout.unaligned_counts[local_e]
            pad_end = layout.expert_starts[local_e] + layout.aligned_counts[local_e]
            if pad_end > pad_start and bool(
                torch.any(expanded[pad_start:pad_end] != 0)
            ):
                raise AssertionError("Zero-padding invariant violated")

        by_src_token: dict[tuple[int, int], list[torch.Tensor]] = {}
        for slot, src_rank, tok_i, w in slots_meta:
            by_src_token.setdefault((src_rank, tok_i), []).append(
                expanded[slot] * w.to(dtype)
            )

        for (src_rank, tok_i), contribs in by_src_token.items():
            src_su = src_rank % cfg.num_scaleup_ranks
            parts = (
                [torch.stack(contribs, dim=0).sum(dim=0)]
                if allow_multiple_reduction
                else contribs
            )
            if dst_su != src_su:
                combine_nvl += len(parts)
            returned_parts.setdefault((src_rank, tok_i, dst_so), []).extend(parts)

    for (src_rank, _tok_i, dst_so), parts in returned_parts.items():
        if dst_so != src_rank // cfg.num_scaleup_ranks:
            combine_ib += 1 if allow_multiple_reduction else len(parts)

    return returned_parts, combine_ib, combine_nvl


def simulate_hybrid_dispatch_and_combine(
    x_per_rank: Sequence[torch.Tensor],
    topk_idx_per_rank: Sequence[torch.Tensor],
    topk_weights_per_rank: Sequence[torch.Tensor],
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    cfg: TopologyConfig,
    *,
    allow_multiple_reduction: bool = True,
) -> HybridStepResult:
    """Simulate DeepEP Dispatch -> aligned expert MLP -> Combine with autograd."""
    hidden = _validate_step_inputs(
        x_per_rank, topk_idx_per_rank, topk_weights_per_rank, cfg
    )
    layouts = compute_aligned_expert_layout(topk_idx_per_rank, cfg)
    dtype = x_per_rank[0].dtype
    device = x_per_rank[0].device

    expert_buckets, dispatch_ib, dispatch_nvl = _dispatch_tokens(
        x_per_rank, topk_idx_per_rank, topk_weights_per_rank, cfg
    )
    returned_parts, combine_ib, combine_nvl = _execute_and_combine(
        expert_buckets,
        layouts,
        expert_fn,
        cfg,
        hidden,
        dtype,
        device,
        allow_multiple_reduction,
    )

    per_rank_tok_contribs: list[list[list[torch.Tensor]]] = [
        [[] for _ in range(int(x_per_rank[r].shape[0]))] for r in range(cfg.num_ranks)
    ]
    for (src_rank, tok_i, _dst_so), parts in returned_parts.items():
        per_rank_tok_contribs[src_rank][tok_i].extend(parts)

    outputs: list[torch.Tensor] = []
    for src_rank in range(cfg.num_ranks):
        num_toks = int(x_per_rank[src_rank].shape[0])
        if num_toks == 0:
            outputs.append(x_per_rank[src_rank][:0] * 0)
            continue
        rows: list[torch.Tensor] = []
        for tok_i in range(num_toks):
            parts = per_rank_tok_contribs[src_rank][tok_i]
            if parts:
                rows.append(torch.stack(parts, dim=0).sum(dim=0))
            else:
                zero_row = torch.zeros((hidden,), dtype=dtype, device=device)
                rows.append(zero_row + x_per_rank[src_rank][tok_i] * 0)
        outputs.append(torch.stack(rows, dim=0))

    loss = torch.stack([out.square().sum() for out in outputs]).sum()
    if loss.requires_grad:
        grads = torch.autograd.grad(
            loss,
            [*x_per_rank, *topk_weights_per_rank],
            allow_unused=True,
        )
        dx_list = [
            g if g is not None else torch.zeros_like(x)
            for g, x in zip(grads[: cfg.num_ranks], x_per_rank, strict=True)
        ]
        dw_list = [
            g if g is not None else torch.zeros_like(w)
            for g, w in zip(grads[cfg.num_ranks :], topk_weights_per_rank, strict=True)
        ]
    else:
        dx_list = [torch.zeros_like(x) for x in x_per_rank]
        dw_list = [torch.zeros_like(w) for w in topk_weights_per_rank]

    return HybridStepResult(
        outputs=outputs,
        dx_list=dx_list,
        dweight_list=dw_list,
        dispatch_ib_tokens=dispatch_ib,
        dispatch_nvlink_tokens=dispatch_nvl,
        combine_ib_tokens=combine_ib,
        combine_nvlink_tokens=combine_nvl,
    )


def estimate_deep_ep_comm_sms(
    num_ranks: int,
    num_scaleout_ranks: int,
    num_experts: int,
    num_topk: int,
    rdma_gbs: float,
    nvlink_gbs: float,
    *,
    sm_read_gbs: float = 180.0,
    sm_write_gbs: float = 45.0,
    prefer_overlap_with_compute: bool = True,
    num_device_sms: int = 132,
) -> int:
    """Estimate comm SM count matching EPBuffer.get_theoretical_num_sms."""
    if num_ranks <= 0 or num_scaleout_ranks <= 0 or num_ranks % num_scaleout_ranks != 0:
        raise ValueError("num_ranks must be positive and divisible by scaleout ranks")
    if num_experts <= 0 or num_experts % num_ranks != 0 or num_topk <= 0:
        raise ValueError(
            "num_experts (>0) must be divisible by num_ranks and num_topk > 0"
        )
    if nvlink_gbs <= 0.0 or sm_read_gbs <= 0.0 or sm_write_gbs <= 0.0:
        raise ValueError("nvlink_gbs, sm_read_gbs, and sm_write_gbs must be > 0")
    if num_scaleout_ranks > 1 and rdma_gbs <= 0.0:
        raise ValueError("rdma_gbs must be > 0 when num_scaleout_ranks > 1")
    if num_device_sms < 4:
        raise ValueError("num_device_sms must be >= 4")

    num_scaleup_ranks = num_ranks // num_scaleout_ranks

    def get_expected_topk(num_groups: int) -> float:
        return num_groups * (
            1.0
            - math.comb(num_experts - num_experts // num_groups, num_topk)
            / math.comb(num_experts, num_topk)
        )

    num_expected_scaleout_topk = (
        get_expected_topk(num_scaleout_ranks) if num_scaleout_ranks > 1 else 0.0
    )
    num_expected_topk = get_expected_topk(num_ranks)

    sm_read = 1.0 / num_expected_topk
    sm_write = 0.0
    rdma_traffic = 0.0
    nvlink_traffic = 0.0

    if num_scaleout_ranks > 1:
        sm_write += 1.0 / num_expected_topk
        sm_write += (1.0 / num_expected_topk) * (
            num_expected_scaleout_topk / num_scaleout_ranks
        )
        rdma_traffic += (1.0 / num_expected_topk) * (
            num_expected_scaleout_topk * (1.0 - 1.0 / num_scaleout_ranks)
        )
        sm_read += num_expected_scaleout_topk / num_expected_topk
        sm_write += 1.0
        nvlink_traffic += 1.0 - (1.0 / num_scaleup_ranks)
    else:
        nvlink_traffic += 1.0 - (1.0 / num_scaleup_ranks)
        sm_write += 1.0

    if num_scaleout_ranks > 1 and (rdma_traffic / rdma_gbs) > (
        nvlink_traffic / nvlink_gbs
    ):
        bounded_traffic, bounded_gbs = rdma_traffic, rdma_gbs
    else:
        bounded_traffic, bounded_gbs = nvlink_traffic, nvlink_gbs

    est_sms = float(num_device_sms)
    if bounded_traffic > 0:
        est_sms = max(
            bounded_gbs / bounded_traffic * sm_read / sm_read_gbs,
            bounded_gbs / bounded_traffic * sm_write / sm_write_gbs,
            bounded_gbs / bounded_traffic * (sm_write - nvlink_traffic) / sm_read_gbs,
            bounded_gbs / bounded_traffic * (sm_read + nvlink_traffic) / sm_write_gbs,
        )

    num_sms = _align_up(max(4, math.ceil(est_sms * 1.3)), 4)
    if not prefer_overlap_with_compute:
        num_sms = max(num_sms, 64)
    return min(num_sms, (num_device_sms // 2) * 2)


def _build_rank_ops(r: int, cfg: PipelineTimingConfig) -> list[ScheduledOp]:
    pp = cfg.pp_size
    h_count = pp // 2
    m_dir = cfg.num_chunks // 2
    is_second_half = 1 if r >= h_count else 0
    half_rank = min(r, pp - 1 - r)
    is_first_rank = r == 0
    is_last_rank = r == pp - 1
    is_middle_rank = r in (h_count - 1, h_count)

    cf = [0, 0]
    cb = [0, 0]
    ops: list[ScheduledOp] = []

    def make_f(p: int, step_group: str) -> ScheduledOp:
        ph = p ^ is_second_half
        cid = cf[ph]
        cf[ph] += 1
        is_first_stage = (is_first_rank and ph == 0) or (is_last_rank and ph == 1)
        is_last_stage = (is_first_rank and ph == 1) or (is_last_rank and ph == 0)
        upstream = r - 1 if ph == 0 else r + 1
        deps = () if is_first_stage else (("F", upstream, ph, cid),)
        produces = () if is_last_stage else (("F", r, ph, cid),)
        return ScheduledOp(
            rank=r,
            step_group=step_group,
            kind="F",
            duration=cfg.f_time,
            deps=deps,
            produces=produces,
            activation_delta=1,
            wg_queue_delta=0,
        )

    def make_b(p: int, step_group: str, *, enable_zb: bool = False) -> ScheduledOp:
        ph = p ^ is_second_half
        cid = cb[ph]
        cb[ph] += 1
        is_first_stage = (is_first_rank and ph == 0) or (is_last_rank and ph == 1)
        is_last_stage = (is_first_rank and ph == 1) or (is_last_rank and ph == 0)
        downstream = r + 1 if ph == 0 else r - 1
        deps = () if is_last_stage else (("B", downstream, ph, cid),)
        produces = () if is_first_stage else (("B", r, ph, cid),)
        dur = (cfg.b_time - cfg.w_time) if enable_zb else cfg.b_time
        return ScheduledOp(
            rank=r,
            step_group=step_group,
            kind="B_in" if enable_zb else "B",
            duration=dur,
            deps=deps,
            produces=produces,
            activation_delta=-1,
            wg_queue_delta=1 if enable_zb else 0,
        )

    def make_w(step_group: str) -> ScheduledOp:
        return ScheduledOp(
            rank=r,
            step_group=step_group,
            kind="W",
            duration=cfg.w_time,
            deps=(),
            produces=(),
            activation_delta=0,
            wg_queue_delta=-1,
        )

    def make_fb(p_f: int, p_b: int, step_group: str) -> ScheduledOp:
        f_op = make_f(p_f, step_group)
        b_op = make_b(p_b, step_group, enable_zb=False)
        return ScheduledOp(
            rank=r,
            step_group=step_group,
            kind="FB",
            duration=cfg.fb_time,
            deps=f_op.deps + b_op.deps,
            produces=f_op.produces + b_op.produces,
            activation_delta=0,
            wg_queue_delta=0,
        )

    for _ in range((h_count - half_rank - 1) * 2):
        ops.append(make_f(0, "step_1_nF0"))
    for _ in range(half_rank + 1):
        ops.append(make_f(0, "step_2_nF0F1"))
        ops.append(make_f(1, "step_2_nF0F1"))
    for _ in range(h_count - half_rank - 1):
        ops.append(make_b(1, "step_3_nB1W1F1", enable_zb=True))
        ops.append(make_w("step_3_nB1W1F1"))
        ops.append(make_f(1, "step_3_nB1W1F1"))
    for i in range(m_dir - pp + half_rank + 1):
        if i == 0 and is_middle_rank:
            ops.append(make_f(0, "step_4_nF0B1F1B0_mid"))
            ops.append(make_b(1, "step_4_nF0B1F1B0_mid"))
        else:
            ops.append(make_fb(0, 1, "step_4_nF0B1F1B0"))
        ops.append(make_fb(1, 0, "step_4_nF0B1F1B0"))
    for _ in range(h_count - half_rank - 1):
        ops.append(make_b(1, "step_5_nB1F1B0"))
        ops.append(make_fb(1, 0, "step_5_nB1F1B0"))
    enable_zb = False
    step_6 = half_rank + 1
    for i in range(step_6):
        if i == step_6 // 2 and half_rank % 2 == 1:
            enable_zb = True
        ops.append(make_b(1, "step_6_nB1B0", enable_zb=enable_zb))
        if i == step_6 // 2 and half_rank % 2 == 0:
            enable_zb = True
        ops.append(make_b(0, "step_6_nB1B0", enable_zb=enable_zb))
    for _ in range(h_count - half_rank - 1):
        ops.append(make_w("step_7_nWB0"))
        ops.append(make_b(0, "step_7_nWB0", enable_zb=True))
    for _ in range(half_rank + 1):
        ops.append(make_w("step_8_nW"))
    return ops


def build_dualpipe_schedule(cfg: PipelineTimingConfig) -> list[list[ScheduledOp]]:
    """Build the 8-step bidirectional DualPipe schedule across all PP ranks."""
    pp = cfg.pp_size
    m = cfg.num_chunks
    if pp < 2 or pp % 2 != 0:
        raise ValueError("pp_size must be an even integer >= 2")
    if m <= 0 or m % 2 != 0 or m < pp * 2:
        raise ValueError("num_chunks must be even and >= 2 * pp_size")
    return [_build_rank_ops(r, cfg) for r in range(pp)]


def simulate_dualpipe_timeline(
    cfg: PipelineTimingConfig,
) -> PipelineSimulationResult:
    """Simulate DualPipe dependencies and compare against closed-form bubbles."""
    rank_ops = build_dualpipe_schedule(cfg)
    pp = cfg.pp_size

    peak_acts: list[int] = []
    max_wg_depth = 0
    for r in range(pp):
        act = peak = wg = 0
        for op in rank_ops[r]:
            if op.kind == "FB":
                peak = max(peak, act + 1)
            act += op.activation_delta
            peak = max(peak, act)
            wg += op.wg_queue_delta
            if wg < 0:
                raise AssertionError(f"WeightGradStore underflow on rank {r}")
            max_wg_depth = max(max_wg_depth, wg)
        if wg != 0 or act != 0:
            raise AssertionError(
                f"Unbalanced state at end of step on rank {r}: act={act}, wg={wg}"
            )
        peak_acts.append(peak)

    idx = [0] * pp
    rank_t = [0.0] * pp
    ready_msg: dict[tuple[str, int, int, int], float] = {}

    while any(idx[r] < len(rank_ops[r]) for r in range(pp)):
        progressed = False
        for r in range(pp):
            while idx[r] < len(rank_ops[r]):
                op = rank_ops[r][idx[r]]
                if all(dep in ready_msg for dep in op.deps):
                    dep_times = [ready_msg[d] + cfg.p2p_comm_time for d in op.deps]
                    t_start = max([rank_t[r], *dep_times])
                    t_end = t_start + op.duration
                    rank_t[r] = t_end
                    for prod in op.produces:
                        ready_msg[prod] = t_end
                    idx[r] += 1
                    progressed = True
                else:
                    break
        if not progressed:
            raise RuntimeError("DualPipe schedule deadlocked")

    makespan = max(rank_t)
    busy = tuple(sum(op.duration for op in rank_ops[r]) for r in range(pp))
    idle = tuple(makespan - b for b in busy)

    theo_dp = (pp / 2 - 1) * (cfg.fb_time + cfg.b_time - 3 * cfg.w_time)
    theo_1f1b = (pp - 1) * (cfg.f_time + cfg.b_time)
    theo_zb1p = (pp - 1) * (cfg.f_time + cfg.b_time - 2 * cfg.w_time)

    return PipelineSimulationResult(
        makespan=makespan,
        rank_end_times=tuple(rank_t),
        rank_busy_times=busy,
        rank_idle_times=idle,
        rank_peak_activations=tuple(peak_acts),
        theoretical_dualpipe_bubble=theo_dp,
        theoretical_1f1b_bubble=theo_1f1b,
        theoretical_zb1p_bubble=theo_zb1p,
        max_wg_queue_depth=max_wg_depth,
    )


def model_ep_overlap_step(
    attn_time: float,
    dispatch_time: float,
    moe_time: float,
    combine_time: float,
    p2p_time: float,
    *,
    total_sms: int = 132,
    comm_sms: int = 20,
    contention_alpha: float = 0.0,
) -> OverlapComparison:
    """Compare serial, 2-microbatch ping-pong, and DualPipe F&B overlap."""
    if not (0 <= comm_sms < total_sms):
        raise ValueError("comm_sms must be in [0, total_sms)")
    if (
        attn_time < 0.0
        or dispatch_time < 0.0
        or moe_time < 0.0
        or combine_time < 0.0
        or p2p_time < 0.0
        or contention_alpha < 0.0
    ):
        raise ValueError("Timing durations and contention_alpha must be >= 0")

    compute_slowdown = (total_sms / (total_sms - comm_sms)) * (1.0 + contention_alpha)
    serial_one_layer = attn_time + dispatch_time + moe_time + combine_time + p2p_time

    comp_a = attn_time * compute_slowdown
    comm_a = (dispatch_time + combine_time) * 0.5
    comp_b = moe_time * compute_slowdown
    pingpong_two_mb = max(comp_a, comm_a) + max(comp_b, comm_a) + p2p_time

    fb_compute = 3.0 * (attn_time + moe_time) * compute_slowdown
    fb_comm = 2.0 * (dispatch_time + combine_time + p2p_time)
    dualpipe_fb = max(fb_compute, fb_comm)
    if dualpipe_fb <= 0.0:
        raise ValueError("Total step time must be > 0")

    serial_fb = 3.0 * (attn_time + moe_time) + 2.0 * (
        dispatch_time + combine_time + p2p_time
    )
    return OverlapComparison(
        serial_time=serial_one_layer,
        pingpong_2mb_time=pingpong_two_mb,
        dualpipe_fb_time=dualpipe_fb,
        compute_slowdown_factor=compute_slowdown,
        dualpipe_param_multiplier=2,
        speedup_over_serial=serial_fb / dualpipe_fb,
    )
