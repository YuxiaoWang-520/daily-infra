"""Reference solutions for Section 04.08: Prefill-Decode Disaggregation & KV Transfer.

All models use only the Python standard library and separate analytical
first-principles calculations from hardware measurements.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict
from typing import Literal

from exercises import (
    BYTES_PER_GB_SI,
    BYTES_PER_GIB,
    ClusterNodeBudget,
    DisaggPlanResult,
    LeaseOutcome,
    LeasePolicyConfig,
    LeaseRequest,
    LeaseSimulationReport,
    LinkTransferSpec,
    ModelKVSpec,
    RequestLeaseTrace,
    TransferOverlapReport,
    WorkloadSpec,
)

_FLOAT_EPS = 1e-12
_RATIO_EPS = 1e-9
_VALID_LEASE_POLICIES = frozenset({"fixed_short", "fixed_long", "heartbeat_lease"})

# ======================================================================
# Exercise 1: Exact KV Transfer & Layer-wise Overlap Model
# ======================================================================


def _validate_model_spec(model: ModelKVSpec) -> None:
    if model.num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {model.num_layers}")
    if model.num_kv_heads <= 0:
        raise ValueError(f"num_kv_heads must be positive, got {model.num_kv_heads}")
    if model.head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {model.head_dim}")
    if model.kv_dtype_bytes <= 0:
        raise ValueError(f"kv_dtype_bytes must be positive, got {model.kv_dtype_bytes}")


def _validate_link_spec(link: LinkTransferSpec) -> None:
    if not math.isfinite(link.effective_bw_gbps_si) or link.effective_bw_gbps_si <= 0:
        raise ValueError(
            f"effective_bw_gbps_si must be positive and finite, "
            f"got {link.effective_bw_gbps_si}"
        )
    if link.num_parallel_links <= 0:
        raise ValueError(
            f"num_parallel_links must be positive, got {link.num_parallel_links}"
        )
    if not math.isfinite(link.request_overhead_ms) or link.request_overhead_ms < 0:
        raise ValueError(
            f"request_overhead_ms must be non-negative, got {link.request_overhead_ms}"
        )
    if not math.isfinite(link.layer_overhead_ms) or link.layer_overhead_ms < 0:
        raise ValueError(
            f"layer_overhead_ms must be non-negative, got {link.layer_overhead_ms}"
        )


def kv_bytes_per_token(model: ModelKVSpec) -> int:
    """Return exact KV cache bytes per token across all layers (before TP).

    Formula:
        bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes
    """
    _validate_model_spec(model)
    return (
        2
        * model.num_layers
        * model.num_kv_heads
        * model.head_dim
        * model.kv_dtype_bytes
    )


def _simulate_layerwise_pipeline_ms(
    num_layers: int,
    prefill_compute_ms: float,
    pure_transfer_ms: float,
    request_overhead_ms: float,
    layer_overhead_ms: float,
) -> float:
    """Simulate exact discrete L-layer two-stage flow shop (compute -> RDMA send).

    Layer i finishes compute at C_i = (i + 1) * t_c.
    Transfer of layer 0 begins after C_0 + request_overhead_ms; subsequent layers
    begin at max(C_i, F_{i-1}). Each layer transfer consumes t_x = T_tx / L + tau_layer.
    """
    t_c = prefill_compute_ms / num_layers
    t_x = pure_transfer_ms / num_layers + layer_overhead_ms
    tx_finish = t_c + request_overhead_ms + t_x
    for layer_idx in range(1, num_layers):
        compute_finish = (layer_idx + 1) * t_c
        tx_finish = max(compute_finish, tx_finish) + t_x
    return tx_finish


def analyze_kv_transfer_overlap(
    model: ModelKVSpec,
    link: LinkTransferSpec,
    prompt_tokens: int,
    prefill_compute_ms: float,
) -> TransferOverlapReport:
    """Compare full-request sequential vs layer-wise pipelined KV transfer.

    Notes on units:
    - Memory footprint uses binary GiB (1 GiB = 2**30 bytes).
    - Network bandwidth uses SI decimal GB/s (1 GB/s = 10**9 bytes/s;
      e.g. 400 Gbps line rate = 50.0 GB/s).
    """
    _validate_model_spec(model)
    _validate_link_spec(link)
    if prompt_tokens <= 0:
        raise ValueError(f"prompt_tokens must be positive, got {prompt_tokens}")
    if not math.isfinite(prefill_compute_ms) or prefill_compute_ms <= 0:
        raise ValueError(
            f"prefill_compute_ms must be positive and finite, got {prefill_compute_ms}"
        )

    b_per_tok = kv_bytes_per_token(model)
    total_bytes = b_per_tok * prompt_tokens
    total_gib = total_bytes / BYTES_PER_GIB

    # Convert Gbps (SI bits/s) to aggregate GB/s (SI bytes/s).
    aggregate_bw_gb_s = (link.effective_bw_gbps_si / 8.0) * link.num_parallel_links
    aggregate_bw_bytes_per_s = aggregate_bw_gb_s * BYTES_PER_GB_SI
    pure_transfer_ms = (total_bytes / aggregate_bw_bytes_per_s) * 1000.0

    # Mode A: Sequential whole-request transfer after prefill finishes.
    sequential_exposed_ms = link.request_overhead_ms + pure_transfer_ms
    sequential_ttft_ms = prefill_compute_ms + sequential_exposed_ms

    # Mode B: Layer-wise pipelined transfer via discrete flow-shop recurrence.
    pipelined_ttft_ms = _simulate_layerwise_pipeline_ms(
        num_layers=model.num_layers,
        prefill_compute_ms=prefill_compute_ms,
        pure_transfer_ms=pure_transfer_ms,
        request_overhead_ms=link.request_overhead_ms,
        layer_overhead_ms=link.layer_overhead_ms,
    )
    pipelined_exposed_ms = pipelined_ttft_ms - prefill_compute_ms

    # Exact crossover effective bandwidth B* where the two pipeline branches meet:
    #   Branch 1 (compute-paced): T_p + T_tx / L + tau_l
    #   Branch 2 (network-bound): T_p / L + tau_r + T_tx + L * tau_l
    # Setting Branch 1 == Branch 2 yields:
    #   T_tx* = T_p - (L / (L - 1)) * tau_r - L * tau_l   (for L > 1)
    # If T_tx* <= 0 (or L == 1), transfer can never be fully hidden behind compute.
    layers = model.num_layers
    crossover_bw_gb_s: float | None
    if layers == 1:
        crossover_bw_gb_s = None
    else:
        available_hide_ms = (
            prefill_compute_ms
            - (layers / (layers - 1)) * link.request_overhead_ms
            - layers * link.layer_overhead_ms
        )
        if available_hide_ms <= 0:
            crossover_bw_gb_s = None
        else:
            crossover_bw_bytes_per_s = total_bytes / (available_hide_ms / 1000.0)
            crossover_bw_gb_s = crossover_bw_bytes_per_s / BYTES_PER_GB_SI

    compute_paced_branch_ms = (
        prefill_compute_ms + pure_transfer_ms / layers + link.layer_overhead_ms
    )
    network_bound_branch_ms = (
        prefill_compute_ms / layers
        + link.request_overhead_ms
        + pure_transfer_ms
        + layers * link.layer_overhead_ms
    )
    is_transfer_exposed = (crossover_bw_gb_s is None) or (
        network_bound_branch_ms > compute_paced_branch_ms + _FLOAT_EPS
    )
    layerwise_is_faster = pipelined_ttft_ms < sequential_ttft_ms - _FLOAT_EPS

    return TransferOverlapReport(
        model_name=model.name,
        link_name=link.name,
        prompt_tokens=prompt_tokens,
        bytes_per_token=b_per_tok,
        total_kv_bytes=total_bytes,
        total_kv_gib=round(total_gib, 6),
        aggregate_bw_gb_s=round(aggregate_bw_gb_s, 4),
        prefill_compute_ms=round(prefill_compute_ms, 4),
        pure_transfer_ms=round(pure_transfer_ms, 4),
        sequential_ttft_ms=round(sequential_ttft_ms, 4),
        sequential_exposed_ms=round(sequential_exposed_ms, 4),
        pipelined_ttft_ms=round(pipelined_ttft_ms, 4),
        pipelined_exposed_ms=round(pipelined_exposed_ms, 4),
        crossover_bw_gb_s=(
            round(crossover_bw_gb_s, 4) if crossover_bw_gb_s is not None else None
        ),
        is_transfer_exposed=is_transfer_exposed,
        layerwise_is_faster=layerwise_is_faster,
    )


# ======================================================================
# Exercise 2A: P:D Pool Capacity & Ratio Planner
# ======================================================================


def _validate_workload(workload: WorkloadSpec) -> None:
    if workload.prompt_tokens <= 0:
        raise ValueError(
            f"prompt_tokens must be positive, got {workload.prompt_tokens}"
        )
    if workload.output_tokens <= 0:
        raise ValueError(
            f"output_tokens must be positive, got {workload.output_tokens}"
        )
    if not math.isfinite(workload.target_qps) or workload.target_qps <= 0:
        raise ValueError(
            f"target_qps must be positive and finite, got {workload.target_qps}"
        )


def _validate_budget(budget: ClusterNodeBudget) -> None:
    for field_name in ("total_gpus", "gpus_per_p", "gpus_per_d", "gpus_per_coloc"):
        val = getattr(budget, field_name)
        if val <= 0:
            raise ValueError(f"{field_name} must be positive, got {val}")
    if budget.gpus_per_p + budget.gpus_per_d > budget.total_gpus:
        raise ValueError(
            f"total_gpus ({budget.total_gpus}) cannot fit even 1P+1D "
            f"({budget.gpus_per_p}+{budget.gpus_per_d})"
        )
    if budget.gpus_per_coloc > budget.total_gpus:
        raise ValueError(
            f"total_gpus ({budget.total_gpus}) cannot fit even 1 colocated instance "
            f"({budget.gpus_per_coloc})"
        )
    for field_name in ("p_prefill_tok_per_s", "d_decode_tok_per_s", "itl_slo_ms"):
        val = getattr(budget, field_name)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"{field_name} must be positive and finite, got {val}")
    if budget.d_kv_token_capacity <= 0:
        raise ValueError(
            f"d_kv_token_capacity must be positive, got {budget.d_kv_token_capacity}"
        )
    if not (0.0 < budget.coloc_prefill_efficiency <= 1.0):
        raise ValueError(
            "coloc_prefill_efficiency must be in (0, 1], "
            f"got {budget.coloc_prefill_efficiency}"
        )
    if not (0.0 < budget.coloc_decode_efficiency <= 1.0):
        raise ValueError(
            "coloc_decode_efficiency must be in (0, 1], "
            f"got {budget.coloc_decode_efficiency}"
        )
    for field_name in (
        "coloc_prefill_tok_per_s",
        "coloc_decode_tok_per_s",
    ):
        opt_val = getattr(budget, field_name)
        if opt_val is not None and (not math.isfinite(opt_val) or opt_val <= 0):
            raise ValueError(f"{field_name} must be positive and finite, got {opt_val}")
    if (
        budget.coloc_kv_token_capacity is not None
        and budget.coloc_kv_token_capacity <= 0
    ):
        raise ValueError(
            "coloc_kv_token_capacity must be positive, "
            f"got {budget.coloc_kv_token_capacity}"
        )


def _kv_limited_decode_qps(
    kv_token_capacity: float,
    prompt_tokens: int,
    output_tokens: int,
    itl_slo_ms: float,
) -> float:
    """Little's Law upper bound on QPS imposed by KV cache token capacity.

    An active decode request holds on average (L_in + L_out / 2) KV tokens over a
    decode lifetime of W_D = L_out * (itl_slo_ms / 1000).
    """
    avg_seq_tokens = prompt_tokens + 0.5 * output_tokens
    max_concurrency = kv_token_capacity / avg_seq_tokens
    decode_residence_s = output_tokens * (itl_slo_ms / 1000.0)
    return max_concurrency / decode_residence_s


def _evaluate_fixed_pd_split_raw(
    workload: WorkloadSpec,
    budget: ClusterNodeBudget,
    n_p: int,
    n_d: int,
) -> tuple[DisaggPlanResult, float, float]:
    """Evaluate (n_p, n_d) and return (rounded result, raw goodput, raw imbalance)."""
    used_gpus = n_p * budget.gpus_per_p + n_d * budget.gpus_per_d
    if used_gpus > budget.total_gpus:
        raise ValueError(
            f"Split ({n_p}P, {n_d}D) requires {used_gpus} GPUs > {budget.total_gpus}"
        )

    mu_p = budget.p_prefill_tok_per_s / workload.prompt_tokens
    mu_d_bw = budget.d_decode_tok_per_s / workload.output_tokens
    mu_d_kv = _kv_limited_decode_qps(
        float(budget.d_kv_token_capacity),
        workload.prompt_tokens,
        workload.output_tokens,
        budget.itl_slo_ms,
    )
    mu_d = min(mu_d_bw, mu_d_kv)

    p_cap = n_p * mu_p
    d_cap = n_d * mu_d
    disagg_qps = min(p_cap, d_cap)

    coloc_instances = budget.total_gpus // budget.gpus_per_coloc
    # Normalize un-interfered colocated base rates to `gpus_per_coloc` GPUs when
    # explicit colocated rates are not provided, preventing apples-to-oranges GPU
    # counts when gpus_per_coloc != gpus_per_p or gpus_per_d.
    base_coloc_p = (
        budget.coloc_prefill_tok_per_s
        if budget.coloc_prefill_tok_per_s is not None
        else budget.p_prefill_tok_per_s * (budget.gpus_per_coloc / budget.gpus_per_p)
    )
    base_coloc_d = (
        budget.coloc_decode_tok_per_s
        if budget.coloc_decode_tok_per_s is not None
        else budget.d_decode_tok_per_s * (budget.gpus_per_coloc / budget.gpus_per_d)
    )
    eff_p = budget.coloc_prefill_efficiency * base_coloc_p
    eff_d = budget.coloc_decode_efficiency * base_coloc_d
    coloc_compute_qps = 1.0 / (
        workload.prompt_tokens / eff_p + workload.output_tokens / eff_d
    )
    coloc_kv_cap = (
        float(budget.coloc_kv_token_capacity)
        if budget.coloc_kv_token_capacity is not None
        else budget.d_kv_token_capacity * (budget.gpus_per_coloc / budget.gpus_per_d)
    )
    coloc_kv_qps = _kv_limited_decode_qps(
        coloc_kv_cap,
        workload.prompt_tokens,
        workload.output_tokens,
        budget.itl_slo_ms,
    )
    coloc_qps = coloc_instances * min(coloc_compute_qps, coloc_kv_qps)

    if abs(p_cap - d_cap) <= _RATIO_EPS * max(p_cap, d_cap, 1.0):
        bottleneck: Literal["prefill", "decode", "balanced"] = "balanced"
    elif p_cap < d_cap:
        bottleneck = "prefill"
    else:
        bottleneck = "decode"

    result = DisaggPlanResult(
        workload_name=workload.name,
        n_p=n_p,
        n_d=n_d,
        used_gpus=used_gpus,
        idle_gpus=budget.total_gpus - used_gpus,
        p_qps_capacity=round(p_cap, 4),
        d_qps_capacity=round(d_cap, 4),
        disagg_goodput_qps=round(disagg_qps, 4),
        coloc_instances=coloc_instances,
        coloc_goodput_qps=round(coloc_qps, 4),
        goodput_speedup=round(disagg_qps / coloc_qps, 4),
        bottleneck=bottleneck,
        meets_target_qps=disagg_qps >= workload.target_qps - _RATIO_EPS,
    )
    return result, disagg_qps, abs(p_cap - d_cap)


def evaluate_fixed_pd_split(
    workload: WorkloadSpec,
    budget: ClusterNodeBudget,
    n_p: int,
    n_d: int,
) -> DisaggPlanResult:
    """Evaluate a specific integer (n_p, n_d) split against the colocated baseline."""
    _validate_workload(workload)
    _validate_budget(budget)
    if n_p <= 0 or n_d <= 0:
        raise ValueError(f"n_p and n_d must be positive, got ({n_p}, {n_d})")
    result, _, _ = _evaluate_fixed_pd_split_raw(workload, budget, n_p, n_d)
    return result


def plan_pd_pool(
    workload: WorkloadSpec,
    budget: ClusterNodeBudget,
) -> DisaggPlanResult:
    """Compute optimal integer (N_P, N_D) split maximizing SLO-compliant goodput."""
    _validate_workload(workload)
    _validate_budget(budget)

    # _validate_budget guarantees gpus_per_p + gpus_per_d <= total_gpus, so
    # max_p >= 1 and every n_p in 1..max_p yields n_d >= 1.
    max_p = (budget.total_gpus - budget.gpus_per_d) // budget.gpus_per_p
    candidates = [
        _evaluate_fixed_pd_split_raw(
            workload,
            budget,
            n_p,
            (budget.total_gpus - n_p * budget.gpus_per_p) // budget.gpus_per_d,
        )
        for n_p in range(1, max_p + 1)
    ]
    # Rank on unrounded floats: maximize cluster goodput, break ties by smaller
    # P/D imbalance, then fewer idle GPUs.
    best_result, _, _ = max(
        candidates,
        key=lambda item: (item[1], -item[2], -item[0].idle_gpus),
    )
    return best_result


# ======================================================================
# Exercise 2B: P-Node KV Block Lease Lifecycle Simulator
# ======================================================================


def _validate_lease_config(config: LeasePolicyConfig) -> float:
    if config.policy not in _VALID_LEASE_POLICIES:
        raise ValueError(
            f"policy must be one of {sorted(_VALID_LEASE_POLICIES)}, "
            f"got {config.policy!r}"
        )
    if config.p_pool_blocks <= 0:
        raise ValueError(f"p_pool_blocks must be positive, got {config.p_pool_blocks}")
    if not math.isfinite(config.initial_lease_s) or config.initial_lease_s <= 0:
        raise ValueError(
            f"initial_lease_s must be positive, got {config.initial_lease_s}"
        )
    if (
        not math.isfinite(config.heartbeat_interval_s)
        or config.heartbeat_interval_s < 0
    ):
        raise ValueError(
            "heartbeat_interval_s must be finite and non-negative, "
            f"got {config.heartbeat_interval_s}"
        )
    if not math.isfinite(config.lease_extension_s) or config.lease_extension_s < 0:
        raise ValueError(
            "lease_extension_s must be finite and non-negative, "
            f"got {config.lease_extension_s}"
        )
    if config.policy == "heartbeat_lease":
        if config.heartbeat_interval_s <= 0:
            raise ValueError(
                "heartbeat_interval_s must be positive for heartbeat_lease, "
                f"got {config.heartbeat_interval_s}"
            )
        if config.lease_extension_s <= 0:
            raise ValueError(
                "lease_extension_s must be positive for heartbeat_lease, "
                f"got {config.lease_extension_s}"
            )
    if config.safety_margin_s is not None:
        if not math.isfinite(config.safety_margin_s) or config.safety_margin_s < 0:
            raise ValueError(
                f"safety_margin_s must be non-negative, got {config.safety_margin_s}"
            )
        return config.safety_margin_s
    # Mirrors vLLM docs/design/nixl_kv_cache_lease.md:
    # min(5.0s, kv_lease_duration / 6) so short leases remain renewable.
    return min(5.0, config.initial_lease_s / 6.0)


def _validate_lease_request(req: LeaseRequest) -> None:
    if not req.req_id:
        raise ValueError("req_id must be non-empty")
    if req.blocks_needed <= 0:
        raise ValueError(
            f"blocks_needed must be positive for {req.req_id}, got {req.blocks_needed}"
        )
    for field_name in ("prefill_done_s", "router_hold_s", "d_queue_wait_s"):
        val = getattr(req, field_name)
        if not math.isfinite(val) or val < 0:
            raise ValueError(
                f"{field_name} must be non-negative for {req.req_id}, got {val}"
            )
    if not math.isfinite(req.rdma_read_s) or req.rdma_read_s <= 0:
        raise ValueError(
            f"rdma_read_s must be positive for {req.req_id}, got {req.rdma_read_s}"
        )
    if req.d_crash_after_enter_s is not None and (
        not math.isfinite(req.d_crash_after_enter_s) or req.d_crash_after_enter_s < 0
    ):
        raise ValueError(
            f"d_crash_after_enter_s must be finite and non-negative for {req.req_id}, "
            f"got {req.d_crash_after_enter_s}"
        )


def _advance_heartbeats(
    *,
    t_enter_d: float,
    start_k: int,
    limit_s: float,
    expiry: float,
    modelled_expiry: float,
    safety_margin_s: float,
    config: LeasePolicyConfig,
) -> tuple[int, float, float]:
    """Advance D-side heartbeat loop from index `start_k` up to `limit_s`.

    Gated on D's observable expiry (`modelled_expiry` when the stale-read guard
    is enabled, else P's `expiry`) so D never sends zombie heartbeats past its
    own observable lease deadline.
    """
    if config.policy != "heartbeat_lease":
        return start_k, expiry, modelled_expiry

    k = start_k
    while True:
        t_hb = t_enter_d + k * config.heartbeat_interval_s
        observable_expiry = (
            modelled_expiry if config.enable_stale_read_guard else expiry
        )
        if t_hb >= limit_s - _FLOAT_EPS or t_hb >= observable_expiry - _FLOAT_EPS:
            break
        expiry = max(expiry, t_hb + config.lease_extension_s)
        if t_hb + safety_margin_s < modelled_expiry - _FLOAT_EPS:
            modelled_expiry = max(modelled_expiry, t_hb + config.lease_extension_s)
        k += 1
    return k, expiry, modelled_expiry


def _simulate_single_request_lease(
    req: LeaseRequest,
    config: LeasePolicyConfig,
    safety_margin_s: float,
) -> tuple[RequestLeaseTrace, float, float]:
    """Simulate one admitted request; return (trace, reclaim_time_s, dead_block_s)."""
    expiry = req.prefill_done_s + config.initial_lease_s
    modelled_expiry = expiry
    t_enter_d = req.prefill_done_s + req.router_hold_s
    t_read_start = t_enter_d + req.d_queue_wait_s
    t_read_end = t_read_start + req.rdma_read_s

    crash_time: float | None = None
    if req.d_crashed:
        offset = (
            req.d_crash_after_enter_s if req.d_crash_after_enter_s is not None else 0.0
        )
        crash_time = t_enter_d + offset

    # Phase 1: Heartbeats while request waits in D's queue before RDMA READ starts.
    pre_limit = (
        min(t_read_start, crash_time) if crash_time is not None else t_read_start
    )
    hb_count, expiry, modelled_expiry = _advance_heartbeats(
        t_enter_d=t_enter_d,
        start_k=0,
        limit_s=pre_limit,
        expiry=expiry,
        modelled_expiry=modelled_expiry,
        safety_margin_s=safety_margin_s,
        config=config,
    )

    outcome: LeaseOutcome
    reclaim_time: float
    recorded_read_end: float | None
    dead_block_seconds = 0.0

    if crash_time is not None and crash_time <= t_read_start + _FLOAT_EPS:
        outcome = "crashed_reclaimed"
        reclaim_time = expiry
        recorded_read_end = None
        dead_block_seconds = req.blocks_needed * max(0.0, reclaim_time - crash_time)
    elif (
        config.enable_stale_read_guard
        and t_read_start + safety_margin_s >= modelled_expiry - _FLOAT_EPS
    ):
        # Pre-read guard declines before issuing RDMA READ: stop heartbeating
        # and record read_end_s=None because the transfer never started.
        outcome = "declined_expired_read"
        reclaim_time = expiry
        recorded_read_end = None
    else:
        # Phase 2: RDMA READ actually starts; continue heartbeats while in flight.
        inflight_limit = (
            min(t_read_end, crash_time) if crash_time is not None else t_read_end
        )
        hb_count, expiry, modelled_expiry = _advance_heartbeats(
            t_enter_d=t_enter_d,
            start_k=hb_count,
            limit_s=inflight_limit,
            expiry=expiry,
            modelled_expiry=modelled_expiry,
            safety_margin_s=safety_margin_s,
            config=config,
        )
        if crash_time is not None and crash_time <= t_read_end + _FLOAT_EPS:
            outcome = "crashed_reclaimed"
            reclaim_time = expiry
            recorded_read_end = None
            dead_block_seconds = req.blocks_needed * max(0.0, reclaim_time - crash_time)
        elif config.enable_stale_read_guard:
            recorded_read_end = t_read_end
            if t_read_end + safety_margin_s >= modelled_expiry - _FLOAT_EPS:
                # Post-read guard (_get_lease_lapsed_recvs): discard KV safely.
                outcome = "declined_expired_read"
                reclaim_time = expiry
            else:
                outcome = "completed"
                reclaim_time = t_read_end
        elif expiry <= t_read_end + _FLOAT_EPS:
            outcome = "corrupted_stale_read"
            reclaim_time = expiry
            recorded_read_end = t_read_end
        else:
            outcome = "completed"
            reclaim_time = t_read_end
            recorded_read_end = t_read_end

    trace = RequestLeaseTrace(
        req_id=req.req_id,
        outcome=outcome,
        admitted=True,
        heartbeats_sent=hb_count,
        final_lease_expiry_s=round(expiry, 4),
        reclaim_time_s=round(reclaim_time, 4),
        read_end_s=(
            round(recorded_read_end, 4) if recorded_read_end is not None else None
        ),
    )
    return trace, reclaim_time, dead_block_seconds


def simulate_kv_leases(
    requests: Sequence[LeaseRequest],
    config: LeasePolicyConfig,
) -> LeaseSimulationReport:
    """Simulate P-side KV block leasing, D-side heartbeats, crashes, and guards.

    Models vLLM NIXL's lease semantics (docs/design/nixl_kv_cache_lease.md):
    1. When P finishes prefill at `prefill_done_s`, it pins `blocks_needed` blocks
       with initial expiry `prefill_done_s + initial_lease_s`.
    2. While held by an external router (`router_hold_s`), D sends NO heartbeats.
    3. Under `heartbeat_lease`, once the request enters D (`t_enter_d`), D sends
       heartbeats every `heartbeat_interval_s` while alive and before D's
       observable expiry, extending P's lease to `max(expiry, t_hb + extension)`.
    4. Before starting RDMA READ and upon observing completion, an active
       stale-read guard declines reads within `safety_margin_s` of D's modelled
       lease deadline instead of silently reading recycled GPU memory.
    """
    safety_margin_s = _validate_lease_config(config)
    for req in requests:
        _validate_lease_request(req)

    ordered = sorted(requests, key=lambda r: r.prefill_done_s)
    active_pins: list[tuple[float, int]] = []
    used_blocks = 0
    peak_used_blocks = 0
    total_dead_block_seconds = 0.0
    counts: dict[LeaseOutcome, int] = {
        "completed": 0,
        "corrupted_stale_read": 0,
        "declined_expired_read": 0,
        "crashed_reclaimed": 0,
        "pool_exhausted": 0,
    }
    traces: list[RequestLeaseTrace] = []

    for req in ordered:
        now = req.prefill_done_s
        still_active: list[tuple[float, int]] = []
        for reclaim_t, blks in active_pins:
            if reclaim_t <= now + _FLOAT_EPS:
                used_blocks -= blks
            else:
                still_active.append((reclaim_t, blks))
        active_pins = still_active

        if used_blocks + req.blocks_needed > config.p_pool_blocks:
            counts["pool_exhausted"] += 1
            traces.append(
                RequestLeaseTrace(
                    req_id=req.req_id,
                    outcome="pool_exhausted",
                    admitted=False,
                    heartbeats_sent=0,
                    final_lease_expiry_s=None,
                    reclaim_time_s=None,
                    read_end_s=None,
                )
            )
            continue

        used_blocks += req.blocks_needed
        peak_used_blocks = max(peak_used_blocks, used_blocks)
        trace, reclaim_time, dead_s = _simulate_single_request_lease(
            req, config, safety_margin_s
        )
        active_pins.append((reclaim_time, req.blocks_needed))
        total_dead_block_seconds += dead_s
        counts[trace.outcome] += 1
        traces.append(trace)

    return LeaseSimulationReport(
        policy=config.policy,
        enable_stale_read_guard=config.enable_stale_read_guard,
        total_requests=len(ordered),
        completed=counts["completed"],
        corrupted_stale_reads=counts["corrupted_stale_read"],
        declined_expired_reads=counts["declined_expired_read"],
        crashed_reclaimed=counts["crashed_reclaimed"],
        pool_exhausted=counts["pool_exhausted"],
        peak_used_blocks=peak_used_blocks,
        total_dead_block_seconds=round(total_dead_block_seconds, 4),
        traces=tuple(traces),
    )


# ======================================================================
# Suite Runners for Textbook Tables & CPU Experiment Archival
# ======================================================================


def run_exercise1_suite() -> dict[str, object]:
    """Run standardized Exercise 1 sweeps matching Section 04.08 textbook tables."""
    llama70b_gqa_bf16 = ModelKVSpec(
        name="70B-GQA8-BF16",
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,
    )
    llama70b_gqa_fp8 = ModelKVSpec(
        name="70B-GQA8-FP8",
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=1,
    )
    llama70b_mha_bf16 = ModelKVSpec(
        name="70B-MHA64-BF16",
        num_layers=80,
        num_kv_heads=64,
        head_dim=128,
        kv_dtype_bytes=2,
    )

    links = [
        LinkTransferSpec(
            name="NVLink-IntraNode-300GBs",
            effective_bw_gbps_si=2400.0,  # 300 GB/s effective unidirectional
            num_parallel_links=1,
            request_overhead_ms=0.2,
            layer_overhead_ms=0.02,
        ),
        LinkTransferSpec(
            name="IB-RoCE-400Gbps-1NIC",
            effective_bw_gbps_si=400.0,  # 50 GB/s line rate
            num_parallel_links=1,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        ),
        LinkTransferSpec(
            name="IB-RoCE-400Gbps-80pctEff",
            effective_bw_gbps_si=320.0,  # 40 GB/s effective goodput
            num_parallel_links=1,
            request_overhead_ms=0.5,
            layer_overhead_ms=0.05,
        ),
        LinkTransferSpec(
            name="Eth-100Gbps-1NIC",
            effective_bw_gbps_si=100.0,  # 12.5 GB/s line rate
            num_parallel_links=1,
            request_overhead_ms=0.8,
            layer_overhead_ms=0.05,
        ),
        LinkTransferSpec(
            name="Eth-100Gbps-80pctEff",
            effective_bw_gbps_si=80.0,  # 10.0 GB/s effective goodput
            num_parallel_links=1,
            request_overhead_ms=0.8,
            layer_overhead_ms=0.05,
        ),
    ]

    # 1. Core 70B GQA BF16 ledger for 4K (prefill ~200 ms) and 32K (prefill ~2000 ms)
    gqa_ledger = [
        asdict(analyze_kv_transfer_overlap(llama70b_gqa_bf16, link, prompt_tok, t_p))
        for prompt_tok, t_p in ((4096, 200.0), (32768, 2000.0))
        for link in links
    ]

    # 2. Fast-compute / MoE-like regime (4K prompt, T_prefill = 40 ms):
    #    shows exact crossover where 100 Gbps gets exposed while 1x 400 Gbps
    #    stays hidden, and how FP8 KV halves crossover bandwidth.
    fast_prefill_sweep = [
        asdict(analyze_kv_transfer_overlap(model, link, 4096, 40.0))
        for model in (llama70b_gqa_bf16, llama70b_gqa_fp8)
        for link in (links[1], links[2], links[3], links[4])
    ]

    # 3. MHA vs GQA comparison at 4K prompt (T_prefill = 200 ms) on 1x 400 Gbps eff
    mha_vs_gqa = [
        asdict(analyze_kv_transfer_overlap(model, links[2], 4096, 200.0))
        for model in (llama70b_mha_bf16, llama70b_gqa_bf16, llama70b_gqa_fp8)
    ]

    # 4. Splitwise small-prompt fallback demo (128 tokens, T_prefill = 3.0 ms):
    #    per-layer sync overhead (80 * 0.05 ms = 4.0 ms) makes layer-wise SLOWER.
    small_prompt_fallback = asdict(
        analyze_kv_transfer_overlap(llama70b_gqa_bf16, links[2], 128, 3.0)
    )

    return {
        "gqa_70b_bf16_ledger": gqa_ledger,
        "fast_prefill_crossover_40ms": fast_prefill_sweep,
        "mha_vs_gqa_vs_fp8_4k": mha_vs_gqa,
        "small_prompt_fallback_128tok": small_prompt_fallback,
    }


def run_exercise2_suite() -> dict[str, object]:
    """Run standardized Exercise 2A (P:D planner) & 2B (lease simulator) suites."""
    # 64-GPU cluster (16 instances at TP=4):
    # Representative 70B-class per-instance SLO budgets (analytical model):
    #   - 1 P instance (TP=4): 16,000 prompt tok/s under TTFT SLO
    #   - 1 D instance (TP=4):  2,400 decode tok/s under 35 ms ITL SLO,
    #                           196,608 KV token slots
    budget_homog = ClusterNodeBudget(
        total_gpus=64,
        gpus_per_p=4,
        gpus_per_d=4,
        gpus_per_coloc=4,
        p_prefill_tok_per_s=16_000.0,
        d_decode_tok_per_s=2_400.0,
        d_kv_token_capacity=196_608,
        itl_slo_ms=35.0,
        coloc_prefill_efficiency=0.70,
        coloc_decode_efficiency=0.65,
    )

    workloads = [
        WorkloadSpec("RAG-LongInput-8K-128", 8192, 128, 12.0),
        WorkloadSpec("Chat-Balanced-1K-512", 1024, 512, 32.0),
        WorkloadSpec("CoT-LongOutput-512-4K", 512, 4096, 8.0),
    ]
    optimal_plans = [asdict(plan_pd_pool(w, budget_homog)) for w in workloads]

    # Demonstrate fragility of static P:D split when traffic shifts from RAG to CoT:
    rag_plan = plan_pd_pool(workloads[0], budget_homog)
    cot_on_rag_split = evaluate_fixed_pd_split(
        workloads[2], budget_homog, rag_plan.n_p, rag_plan.n_d
    )

    # Demonstrate synergy of FP8 KV cache on D (2x KV slots) for long-input RAG:
    budget_fp8_kv = ClusterNodeBudget(
        total_gpus=64,
        gpus_per_p=4,
        gpus_per_d=4,
        gpus_per_coloc=4,
        p_prefill_tok_per_s=16_000.0,
        d_decode_tok_per_s=2_400.0,
        d_kv_token_capacity=393_216,
        itl_slo_ms=35.0,
        coloc_prefill_efficiency=0.70,
        coloc_decode_efficiency=0.65,
    )
    rag_fp8_kv_plan = plan_pd_pool(workloads[0], budget_fp8_kv)

    # Heterogeneous TP demo: P uses TP=2 (lower AllReduce overhead: 9,000 tok/s
    # on 2 GPUs), D uses TP=8 (5,600 tok/s & 458,752 KV slots on 8 GPUs).
    # Colocated TP=8 suffers AllReduce scaling loss on prefill (30,000 base
    # vs 4x9,000=36,000 linear) plus PD interference (0.65 / 0.65).
    budget_hetero = ClusterNodeBudget(
        total_gpus=64,
        gpus_per_p=2,
        gpus_per_d=8,
        gpus_per_coloc=8,
        p_prefill_tok_per_s=9_000.0,
        d_decode_tok_per_s=5_600.0,
        d_kv_token_capacity=458_752,
        itl_slo_ms=30.0,
        coloc_prefill_efficiency=0.65,
        coloc_decode_efficiency=0.65,
        coloc_prefill_tok_per_s=30_000.0,
        coloc_decode_tok_per_s=5_600.0,
    )
    hetero_plans = [asdict(plan_pd_pool(w, budget_hetero)) for w in workloads]

    # Exercise 2B: KV Lease Lifecycle Stress Trace (8 requests, P pool = 60 blocks):
    # - req_1, req_2: D crashes shortly after receiving request (stranding test!)
    # - req_3, req_4: D overloaded, waits 45s in D's waiting queue (heartbeat test!)
    # - req_5: External router stalls for 35s BEFORE forwarding to D (stale read!)
    # - req_6, req_7, req_8: Later healthy requests arriving at t=52s..56s
    #   (tests whether dead blocks from req_1/req_2 exhaust P's 60-block pool!)
    stress_trace = [
        LeaseRequest("req_1_d_crash", 0.0, 20, 0.2, 2.0, 0.5, True, 1.0),
        LeaseRequest("req_2_d_crash", 1.0, 20, 0.2, 2.0, 0.5, True, 1.0),
        LeaseRequest("req_3_d_overload", 2.0, 10, 0.2, 45.0, 0.5, False),
        LeaseRequest("req_4_d_overload", 3.0, 10, 0.2, 45.0, 0.5, False),
        LeaseRequest("req_5_router_stall", 50.0, 15, 35.0, 2.0, 0.5, False),
        LeaseRequest("req_6_later_ok", 52.0, 15, 0.2, 5.0, 0.5, False),
        LeaseRequest("req_7_later_ok", 54.0, 15, 0.2, 5.0, 0.5, False),
        LeaseRequest("req_8_later_ok", 56.0, 15, 0.2, 5.0, 0.5, False),
    ]

    lease_configs = [
        LeasePolicyConfig(
            policy="fixed_long",
            p_pool_blocks=60,
            initial_lease_s=480.0,
            enable_stale_read_guard=False,
        ),
        LeasePolicyConfig(
            policy="fixed_short",
            p_pool_blocks=60,
            initial_lease_s=15.0,
            enable_stale_read_guard=False,
        ),
        LeasePolicyConfig(
            policy="heartbeat_lease",
            p_pool_blocks=60,
            initial_lease_s=30.0,
            heartbeat_interval_s=5.0,
            lease_extension_s=20.0,
            enable_stale_read_guard=False,
        ),
        LeasePolicyConfig(
            policy="heartbeat_lease",
            p_pool_blocks=60,
            initial_lease_s=30.0,
            heartbeat_interval_s=5.0,
            lease_extension_s=20.0,
            enable_stale_read_guard=True,
        ),
    ]

    lease_reports = [asdict(simulate_kv_leases(stress_trace, c)) for c in lease_configs]

    return {
        "homogeneous_tp4_plans": optimal_plans,
        "rag_fp8_kv_plan": asdict(rag_fp8_kv_plan),
        "cot_on_static_rag_split": asdict(cot_on_rag_split),
        "heterogeneous_tp2p_tp8d_plans": hetero_plans,
        "lease_lifecycle_comparison": lease_reports,
    }
