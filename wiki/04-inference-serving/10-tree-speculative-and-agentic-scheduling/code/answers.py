"""Reference implementations for Section 04.10 exercises."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from exercises import (
    AgenticScheduleConfig,
    AgenticSimResult,
    AgenticTurnWorkload,
    CandidateProposer,
    DynamicDraftTree,
    HardwareSpec,
    KVCompactionResult,
    RooflineRegime,
    ToolWaitPolicyDecision,
    ToolWaitPolicyMode,
    TreeAttentionLayout,
    TreeNode,
    TreeRooflinePoint,
    TreeVerifyMode,
    TreeVerifyStepResult,
)

_MAX_SIM_STEPS = 500
_BASE_STEP_MS = 10.0
_STALL_STEP_MS = 11.5
_PIN_RESUME_MS = 0.5


@dataclass(frozen=True)
class _RawCandidate:
    creation_order: int
    parent_raw_idx: int
    depth: int
    token_id: int
    step_prob: float
    path_value: float
    token_path: tuple[int, ...]


@dataclass
class _SimRequestState:
    workload: AgenticTurnWorkload
    status: (
        str  # "waiting_arrival" | "running_t1" | "tool_wait" | "running_t2" | "done"
    )
    num_tokens: int
    num_computed_tokens: int
    num_output_placeholders: int
    wait_remaining: int
    allocated_blocks: int
    offloaded_blocks: int
    offloaded_tokens: int
    has_corrupt_offload: bool


@dataclass
class _SimAccumulator:
    used_blocks: int
    preemptions: int = 0
    async_spec_bubbles: int = 0
    grammar_deferred_stalls: int = 0
    leaked_draft_tokens: int = 0
    offloaded_blocks: int = 0
    recomputed_tokens: int = 0
    total_step_ms: float = 0.0
    resume_ttft_samples: list[float] | None = None

    def __post_init__(self) -> None:
        if self.resume_ttft_samples is None:
            self.resume_ttft_samples = []


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _validate_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def _validate_finite_float(
    name: str,
    value: float,
    *,
    min_val: float | None = None,
    strict_positive: bool = False,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value!r}")
    return val


def _validate_prob_vector(probs: Sequence[float], label: str) -> list[float]:
    if not probs:
        raise ValueError(f"{label} must be non-empty")
    vals = [
        _validate_finite_float(f"{label}[{i}]", p, min_val=0.0)
        for i, p in enumerate(probs)
    ]
    total = math.fsum(vals)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{label} must sum to 1.0, got {total}")
    return vals


def _filter_proposer_candidates(
    candidates: Sequence[tuple[int, float]],
    topk: int,
) -> list[tuple[int, float]]:
    seen_tokens: set[int] = set()
    filtered: list[tuple[int, float]] = []
    for tok_id, prob in candidates:
        _validate_non_negative_int("token_id", tok_id)
        if tok_id in seen_tokens:
            continue
        valid_prob = _validate_finite_float("prob", prob, min_val=0.0, max_val=1.0)
        seen_tokens.add(tok_id)
        filtered.append((tok_id, valid_prob))
    filtered.sort(key=lambda item: (-item[1], item[0]))
    return filtered[:topk]


def _expand_draft_candidates(
    root_token: int,
    proposer: CandidateProposer,
    topk: int,
    num_steps: int,
) -> list[_RawCandidate]:
    raw: list[_RawCandidate] = [
        _RawCandidate(
            creation_order=0,
            parent_raw_idx=-1,
            depth=0,
            token_id=root_token,
            step_prob=1.0,
            path_value=1.0,
            token_path=(root_token,),
        )
    ]
    frontier: list[int] = [0]

    for depth in range(1, num_steps + 1):
        parents = sorted(
            frontier,
            key=lambda idx: (-raw[idx].path_value, raw[idx].depth, idx),
        )[:topk]
        next_frontier: list[int] = []
        for parent_idx in parents:
            parent = raw[parent_idx]
            for tok_id, prob in _filter_proposer_candidates(
                proposer(parent.token_path, depth), topk
            ):
                cand_idx = len(raw)
                raw.append(
                    _RawCandidate(
                        creation_order=cand_idx,
                        parent_raw_idx=parent_idx,
                        depth=depth,
                        token_id=tok_id,
                        step_prob=prob,
                        path_value=parent.path_value * prob,
                        token_path=(*parent.token_path, tok_id),
                    )
                )
                next_frontier.append(cand_idx)
        if not next_frontier:
            break
        frontier = next_frontier

    return raw


def build_dynamic_draft_tree(
    root_token: int,
    proposer: CandidateProposer,
    topk: int,
    num_steps: int,
    max_verify_nodes: int,
) -> DynamicDraftTree:
    """Build an EAGLE-2 style dynamic draft tree via expansion and reranking."""
    _validate_non_negative_int("root_token", root_token)
    _validate_positive_int("topk", topk)
    _validate_positive_int("num_steps", num_steps)
    _validate_positive_int("max_verify_nodes", max_verify_nodes)

    raw = _expand_draft_candidates(root_token, proposer, topk, num_steps)
    reranked = sorted(
        raw[1:],
        key=lambda c: (-c.path_value, c.depth, c.creation_order),
    )[: max(0, max_verify_nodes - 1)]
    selected_raw = [raw[0], *sorted(reranked, key=lambda c: c.creation_order)]

    raw_to_new = {c.creation_order: new_i for new_i, c in enumerate(selected_raw)}
    children_lists: list[list[int]] = [[] for _ in selected_raw]
    nodes: list[TreeNode] = []

    for new_i, cand in enumerate(selected_raw):
        if new_i == 0:
            parent_new = -1
        else:
            if cand.parent_raw_idx not in raw_to_new:
                raise RuntimeError("Reranked tree lost parent connectivity invariant")
            parent_new = raw_to_new[cand.parent_raw_idx]
            children_lists[parent_new].append(new_i)
        nodes.append(
            TreeNode(
                node_idx=new_i,
                parent_idx=parent_new,
                depth=cand.depth,
                token_id=cand.token_id,
                step_prob=cand.step_prob,
                path_value=cand.path_value,
            )
        )

    return DynamicDraftTree(
        nodes=tuple(nodes),
        children=tuple(tuple(ch) for ch in children_lists),
    )


def _validate_tree_nodes(nodes: Sequence[TreeNode]) -> None:
    n = len(nodes)
    for i, node in enumerate(nodes):
        _validate_non_negative_int(f"nodes[{i}].node_idx", node.node_idx)
        if node.node_idx != i:
            raise ValueError(f"nodes[{i}].node_idx must be {i}, got {node.node_idx}")
        _validate_non_negative_int(f"nodes[{i}].depth", node.depth)
        if isinstance(node.parent_idx, bool) or not isinstance(node.parent_idx, int):
            raise ValueError(f"Invalid parent_idx {node.parent_idx!r}")
        if i == 0:
            if node.parent_idx != -1:
                raise ValueError(
                    f"Root node must have parent_idx == -1, got {node.parent_idx}"
                )
        elif node.parent_idx < 0 or node.parent_idx >= n or node.parent_idx == i:
            raise ValueError(
                f"nodes[{i}].parent_idx out of valid range: {node.parent_idx}"
            )


def build_tree_attention_mask(
    nodes: Sequence[TreeNode],
    prefix_len: int,
) -> TreeAttentionLayout:
    """Construct tree RoPE positions and FULL / QLEN_ONLY / BITPACKED masks."""
    if not nodes:
        raise ValueError("nodes must be non-empty")
    _validate_non_negative_int("prefix_len", prefix_len)
    _validate_tree_nodes(nodes)

    n = len(nodes)
    positions = tuple(prefix_len + node.depth for node in nodes)
    qlen_rows: list[tuple[bool, ...]] = []
    full_rows: list[tuple[bool, ...]] = []
    bitpacked_rows: list[int] = []
    prefix_cols = (True,) * prefix_len

    for i in range(n):
        ancestors: set[int] = set()
        cur = i
        while cur != -1:
            if cur in ancestors:
                raise ValueError(f"Cycle detected in tree parent links at node {cur}")
            if cur < 0 or cur >= n:
                raise ValueError(f"Parent link out of bounds: {cur}")
            ancestors.add(cur)
            cur = nodes[cur].parent_idx
        row_q = tuple(j in ancestors for j in range(n))
        qlen_rows.append(row_q)
        full_rows.append(prefix_cols + row_q)
        packed = 0
        for j, visible in enumerate(row_q):
            if visible:
                packed |= 1 << j
        bitpacked_rows.append(packed)

    if n <= 8:
        bit_width_bytes = 1
    elif n <= 16:
        bit_width_bytes = 2
    elif n <= 32:
        bit_width_bytes = 4
    elif n <= 64:
        bit_width_bytes = 8
    else:
        bit_width_bytes = (n + 7) // 8

    return TreeAttentionLayout(
        positions=positions,
        qlen_mask=tuple(qlen_rows),
        full_mask=tuple(full_rows),
        bitpacked_mask=tuple(bitpacked_rows),
        full_mask_bytes=n * (prefix_len + n),
        qlen_mask_bytes=n * n,
        bitpacked_mask_bytes=n * bit_width_bytes,
    )


def _sample_from_weights(
    weights: Sequence[float],
    rng: random.Random,
) -> int:
    total = math.fsum(weights)
    if total <= 0.0:
        raise ValueError("Residual distribution has zero total probability mass")
    target = rng.random() * total
    acc = 0.0
    last_positive = -1
    for idx, w in enumerate(weights):
        if w > 0.0:
            last_positive = idx
            acc += w
            if acc > target:
                return idx
    if last_positive < 0:
        raise ValueError("No positive weight found")
    return last_positive


def _validate_child_token(tok: int, vocab_size: int) -> None:
    _validate_non_negative_int("token_id", tok)
    if tok >= vocab_size:
        raise ValueError(f"token_id {tok} out of vocab range {vocab_size}")


def _verify_node_children_target_only(
    tree: DynamicDraftTree,
    cur_node: int,
    probs: Sequence[float],
    rng: random.Random,
    threshold_single: float,
    threshold_acc: float,
) -> tuple[int | None, list[int]]:
    """Scan siblings along retrieve_next_token / retrieve_next_sibling."""
    coin = rng.random()
    prob_acc = 0.0
    rejected_tokens: list[int] = []

    for child_idx in tree.children[cur_node]:
        tok = tree.nodes[child_idx].token_id
        _validate_child_token(tok, len(probs))
        p = probs[tok]
        prob_acc += p
        if p > 0.0 and (coin < (prob_acc / threshold_acc) or p >= threshold_single):
            return child_idx, rejected_tokens
        rejected_tokens.append(tok)
    return None, rejected_tokens


def _verify_node_children_buggy(
    tree: DynamicDraftTree,
    cur_node: int,
    probs: Sequence[float],
    rng: random.Random,
) -> int | None:
    """Buggy baseline: independent coin tosses without sibling interval partition."""
    for child_idx in tree.children[cur_node]:
        tok = tree.nodes[child_idx].token_id
        _validate_child_token(tok, len(probs))
        if rng.random() < probs[tok]:
            return child_idx
    return None


def _build_verify_result(
    accepted_indices: Sequence[int],
    accepted_tokens: Sequence[int],
    bonus_token: int,
) -> TreeVerifyStepResult:
    tokens = tuple(accepted_tokens)
    return TreeVerifyStepResult(
        accepted_indices=tuple(accepted_indices),
        accepted_tokens=tokens,
        bonus_token=bonus_token,
        emitted_tokens=(*tokens, bonus_token),
        num_accepted_drafts=len(tokens),
    )


def verify_tree_lossless(
    tree: DynamicDraftTree,
    target_probs_per_node: Sequence[Sequence[float]],
    rng: random.Random,
    *,
    mode: TreeVerifyMode = "target_only_tree",
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> TreeVerifyStepResult:
    """Verify a draft tree using SGLang target-only traversal or a buggy baseline."""
    if not tree.nodes:
        raise ValueError("tree.nodes must be non-empty")
    if len(tree.children) != len(tree.nodes):
        raise ValueError("tree.children length must match tree.nodes")
    if len(target_probs_per_node) != len(tree.nodes):
        raise ValueError("target_probs_per_node length must match tree.nodes")
    if mode not in ("target_only_tree", "buggy_naive_independent_tree"):
        raise ValueError(f"Unsupported verify mode: {mode!r}")

    _validate_finite_float(
        "threshold_single", threshold_single, strict_positive=True, max_val=1.0
    )
    _validate_finite_float(
        "threshold_acc", threshold_acc, strict_positive=True, max_val=1.0
    )

    validated_probs = [
        _validate_prob_vector(row, f"target_probs_per_node[{idx}]")
        for idx, row in enumerate(target_probs_per_node)
    ]

    accepted_indices: list[int] = [0]
    accepted_tokens: list[int] = []
    visited: set[int] = {0}
    cur_node = 0

    while tree.children[cur_node]:
        probs = validated_probs[cur_node]
        if mode == "target_only_tree":
            sibling_tokens = [tree.nodes[c].token_id for c in tree.children[cur_node]]
            if len(sibling_tokens) != len(set(sibling_tokens)):
                raise ValueError("Duplicate sibling tokens under same parent")
            accepted_child, rejected_tokens = _verify_node_children_target_only(
                tree, cur_node, probs, rng, threshold_single, threshold_acc
            )
            if accepted_child is not None:
                if accepted_child in visited:
                    raise ValueError(
                        f"Cycle detected in tree.children at {accepted_child}"
                    )
                visited.add(accepted_child)
                accepted_indices.append(accepted_child)
                accepted_tokens.append(tree.nodes[accepted_child].token_id)
                cur_node = accepted_child
                continue

            residual = list(probs)
            for rej_tok in rejected_tokens:
                residual[rej_tok] = 0.0
            if math.fsum(residual) <= 1e-15:
                residual = list(probs)
            return _build_verify_result(
                accepted_indices, accepted_tokens, _sample_from_weights(residual, rng)
            )

        accepted_child = _verify_node_children_buggy(tree, cur_node, probs, rng)
        if accepted_child is not None:
            if accepted_child in visited:
                raise ValueError(f"Cycle detected in tree.children at {accepted_child}")
            visited.add(accepted_child)
            accepted_indices.append(accepted_child)
            accepted_tokens.append(tree.nodes[accepted_child].token_id)
            cur_node = accepted_child
            continue

        return _build_verify_result(
            accepted_indices, accepted_tokens, _sample_from_weights(probs, rng)
        )

    bonus = _sample_from_weights(validated_probs[cur_node], rng)
    return _build_verify_result(accepted_indices, accepted_tokens, bonus)


def compact_accepted_kv_slots(
    verify_slot_ids: Sequence[int],
    accepted_indices: Sequence[int],
    kv_store: dict[int, str],
) -> KVCompactionResult:
    """Compact accepted non-contiguous tree KV slots to the contiguous front."""
    if not verify_slot_ids or not accepted_indices:
        raise ValueError("verify_slot_ids and accepted_indices must be non-empty")
    for slot_id in verify_slot_ids:
        _validate_non_negative_int("verify_slot_ids[]", slot_id)
    if len(set(verify_slot_ids)) != len(verify_slot_ids):
        raise ValueError("verify_slot_ids must be distinct")

    n_slots = len(verify_slot_ids)
    for idx in accepted_indices:
        _validate_non_negative_int("accepted_indices[]", idx)
        if idx >= n_slots:
            raise ValueError(f"accepted index {idx} out of bounds [0, {n_slots})")
    if accepted_indices[0] != 0:
        raise ValueError("accepted_indices must start at root index 0")
    if len(set(accepted_indices)) != len(accepted_indices):
        raise ValueError("accepted_indices must not contain duplicates")

    staged: list[str] = []
    for idx in accepted_indices:
        src_slot = verify_slot_ids[idx]
        if src_slot not in kv_store:
            raise ValueError(f"Accepted KV slot {src_slot} missing from kv_store")
        staged.append(kv_store[src_slot])

    new_store = dict(kv_store)
    compacted_slots: list[int] = []
    move_count = 0

    for dst_pos, (src_tree_idx, payload) in enumerate(
        zip(accepted_indices, staged, strict=True)
    ):
        dst_slot = verify_slot_ids[dst_pos]
        src_slot = verify_slot_ids[src_tree_idx]
        if dst_slot != src_slot:
            move_count += 1
        new_store[dst_slot] = payload
        compacted_slots.append(dst_slot)

    freed_slots = tuple(verify_slot_ids[len(accepted_indices) :])
    for free_slot in freed_slots:
        new_store.pop(free_slot, None)

    return KVCompactionResult(
        compacted_slots=tuple(compacted_slots),
        freed_slots=freed_slots,
        move_count=move_count,
        compacted_kv=new_store,
    )


def _validate_hardware_spec(spec: HardwareSpec) -> None:
    _validate_finite_float("target_params", spec.target_params, strict_positive=True)
    _validate_positive_int("bytes_per_param", spec.bytes_per_param)
    _validate_finite_float(
        "effective_tflops", spec.effective_tflops, strict_positive=True
    )
    _validate_finite_float(
        "effective_bw_gbps", spec.effective_bw_gbps, strict_positive=True
    )
    _validate_finite_float(
        "draft_param_ratio", spec.draft_param_ratio, strict_positive=True
    )
    _validate_finite_float("kv_bytes_per_req", spec.kv_bytes_per_req, min_val=0.0)


def _roofline_time_ms(
    spec: HardwareSpec,
    num_tokens: int,
    param_scale: float,
    batch_size: int,
) -> tuple[float, RooflineRegime]:
    weight_bytes = spec.target_params * spec.bytes_per_param * param_scale
    kv_bytes = spec.kv_bytes_per_req * batch_size
    mem_bytes = weight_bytes + kv_bytes
    flops = 2.0 * spec.target_params * param_scale * num_tokens

    t_mem_ms = (mem_bytes / (spec.effective_bw_gbps * 1e9)) * 1e3
    t_comp_ms = (flops / (spec.effective_tflops * 1e12)) * 1e3
    if t_comp_ms > t_mem_ms:
        return t_comp_ms, "compute_bound"
    return t_mem_ms, "memory_bound"


def evaluate_tree_verify_roofline(
    spec: HardwareSpec,
    batch_size: int,
    tree_nodes: int,
    draft_steps: int,
    draft_topk: int,
    expected_accept_len: float,
) -> TreeRooflinePoint:
    """Evaluate Roofline latency, speedup, and compute/memory regime for a tree."""
    _validate_hardware_spec(spec)
    _validate_positive_int("batch_size", batch_size)
    _validate_positive_int("tree_nodes", tree_nodes)
    _validate_positive_int("draft_steps", draft_steps)
    _validate_positive_int("draft_topk", draft_topk)
    _validate_finite_float("expected_accept_len", expected_accept_len, min_val=1.0)

    base_ms, _ = _roofline_time_ms(spec, batch_size, 1.0, batch_size)
    verify_tokens = batch_size * tree_nodes
    verify_ms, verify_regime = _roofline_time_ms(spec, verify_tokens, 1.0, batch_size)

    draft_ms = 0.0
    for step in range(draft_steps):
        width = 1 if step == 0 else draft_topk
        step_ms, _ = _roofline_time_ms(
            spec,
            batch_size * width,
            spec.draft_param_ratio,
            batch_size,
        )
        draft_ms += step_ms

    total_tree_ms = verify_ms + draft_ms
    speedup = (expected_accept_len * base_ms) / total_tree_ms
    baseline_tps = (batch_size / base_ms) * 1e3
    tree_tps = ((batch_size * expected_accept_len) / total_tree_ms) * 1e3

    return TreeRooflinePoint(
        batch_size=batch_size,
        tree_nodes=tree_nodes,
        verify_tokens=verify_tokens,
        baseline_ms=base_ms,
        verify_ms=verify_ms,
        draft_ms=draft_ms,
        speedup=speedup,
        baseline_tps=baseline_tps,
        tree_tps=tree_tps,
        verify_regime=verify_regime,
    )


def find_tree_crossover_batch_size(
    spec: HardwareSpec,
    tree_nodes: int,
    draft_steps: int,
    draft_topk: int,
    expected_accept_len: float,
    max_batch_size: int = 256,
) -> int | None:
    """Return smallest batch_size where tree verification speedup drops below 1.0."""
    _validate_positive_int("max_batch_size", max_batch_size)
    for b in range(1, max_batch_size + 1):
        pt = evaluate_tree_verify_roofline(
            spec, b, tree_nodes, draft_steps, draft_topk, expected_accept_len
        )
        if pt.speedup < 1.0:
            return b
    return None


def _tokens_to_blocks(tokens: int, block_size: int) -> int:
    return (tokens + block_size - 1) // block_size


def _validate_agentic_inputs(
    workloads: Sequence[AgenticTurnWorkload],
    config: AgenticScheduleConfig,
) -> None:
    if not workloads:
        raise ValueError("workloads must be non-empty")
    _validate_positive_int("kv_budget_blocks", config.kv_budget_blocks)
    _validate_positive_int("block_size", config.block_size)
    if config.store_trigger not in ("none", "on_preemption"):
        raise ValueError(f"Unsupported store_trigger: {config.store_trigger!r}")
    _validate_finite_float(
        "offload_bw_gbps", config.offload_bw_gbps, strict_positive=True
    )
    _validate_finite_float("prefill_tps", config.prefill_tps, strict_positive=True)
    _validate_positive_int("kv_bytes_per_token", config.kv_bytes_per_token)

    for w in workloads:
        _validate_positive_int(f"{w.req_id}.prompt_tokens", w.prompt_tokens)
        _validate_non_negative_int(
            f"{w.req_id}.turn1_decode_tokens", w.turn1_decode_tokens
        )
        _validate_non_negative_int(f"{w.req_id}.tool_wait_steps", w.tool_wait_steps)
        _validate_non_negative_int(
            f"{w.req_id}.turn2_decode_tokens", w.turn2_decode_tokens
        )
        _validate_non_negative_int(f"{w.req_id}.spec_draft_k", w.spec_draft_k)
        _validate_non_negative_int(f"{w.req_id}.start_step", w.start_step)
        _validate_positive_int(f"{w.req_id}.step_accept_tokens", w.step_accept_tokens)
        if w.step_accept_tokens > w.spec_draft_k + 1:
            raise ValueError(
                f"{w.req_id}.step_accept_tokens ({w.step_accept_tokens}) "
                f"exceeds spec_draft_k + 1 ({w.spec_draft_k + 1})"
            )
        peak_tokens = (
            w.prompt_tokens
            + w.turn1_decode_tokens
            + w.turn2_decode_tokens
            + w.spec_draft_k
            + 1
        )
        if _tokens_to_blocks(peak_tokens, config.block_size) > config.kv_budget_blocks:
            raise ValueError(
                f"{w.req_id} peak blocks exceed kv_budget_blocks "
                f"({config.kv_budget_blocks})"
            )


def _preempt_victim(
    reqs: Sequence[_SimRequestState],
    config: AgenticScheduleConfig,
    running_tokens_per_req: int,
    exclude: _SimRequestState | None = None,
) -> tuple[int, int, int]:
    """Preempt the lowest-priority tool-wait or tail holding request."""
    wait_victims = [
        r
        for r in reqs
        if r is not exclude and r.status == "tool_wait" and r.allocated_blocks > 0
    ]
    if wait_victims and not config.pin_during_tool_wait:
        victim = wait_victims[-1]
    else:
        holding = [r for r in reqs if r is not exclude and r.allocated_blocks > 0]
        if not holding:
            return 0, 0, 0
        victim = holding[-1]

    freed = victim.allocated_blocks
    victim.allocated_blocks = 0
    offloaded_blocks = 0
    leaked_tokens = 0

    if config.store_trigger == "on_preemption":
        # Match OnPreemptionStoreHandler (on_preemption.py#L112-L113).
        committed_cap = max(victim.workload.prompt_tokens, victim.num_tokens - 1)
        raw_horizon = victim.num_computed_tokens + running_tokens_per_req
        if config.guard_committed_cap:
            stored_tokens = min(raw_horizon, committed_cap)
        else:
            stored_tokens = raw_horizon
            leaked_tokens = max(0, stored_tokens - committed_cap)
            if leaked_tokens > 0:
                victim.has_corrupt_offload = True
        offloaded_blocks = _tokens_to_blocks(stored_tokens, config.block_size)
        victim.offloaded_blocks = offloaded_blocks
        victim.offloaded_tokens = stored_tokens

    victim.num_computed_tokens = 0
    victim.num_output_placeholders = 0
    return freed, offloaded_blocks, leaked_tokens


def _drain_blocks_to_fit(
    reqs: Sequence[_SimRequestState],
    config: AgenticScheduleConfig,
    acc: _SimAccumulator,
    needed_extra: int,
    running_tokens_per_req: int = 0,
    exclude: _SimRequestState | None = None,
) -> None:
    while acc.used_blocks + needed_extra > config.kv_budget_blocks:
        freed, off_b, leaked = _preempt_victim(
            reqs, config, running_tokens_per_req, exclude=exclude
        )
        if freed == 0:
            raise RuntimeError(
                "Insufficient KV budget to satisfy single-request admission"
            )
        acc.used_blocks -= freed
        acc.preemptions += 1
        acc.offloaded_blocks += off_b
        acc.leaked_draft_tokens += leaked


def _restore_request_kv_state(
    r: _SimRequestState,
    config: AgenticScheduleConfig,
    acc: _SimAccumulator,
    needed_blocks: int,
    record_ttft: bool,
) -> None:
    if r.offloaded_blocks > 0 and not r.has_corrupt_offload:
        reload_bytes = r.offloaded_tokens * config.kv_bytes_per_token
        reload_ms = (reload_bytes / (config.offload_bw_gbps * 1e9)) * 1e3
        missing = max(0, r.num_tokens - r.offloaded_tokens)
        acc.recomputed_tokens += missing
        tail_ms = (missing / config.prefill_tps) * 1e3
        if record_ttft and acc.resume_ttft_samples is not None:
            acc.resume_ttft_samples.append(reload_ms + tail_ms)
    else:
        acc.recomputed_tokens += r.num_tokens
        recompute_ms = (r.num_tokens / config.prefill_tps) * 1e3
        if record_ttft and acc.resume_ttft_samples is not None:
            acc.resume_ttft_samples.append(recompute_ms)

    r.num_computed_tokens = r.num_tokens
    r.allocated_blocks = needed_blocks
    acc.used_blocks += needed_blocks
    r.offloaded_blocks = 0
    r.offloaded_tokens = 0
    r.has_corrupt_offload = False


def _admit_arrivals(
    reqs: Sequence[_SimRequestState],
    step_idx: int,
    config: AgenticScheduleConfig,
    acc: _SimAccumulator,
) -> None:
    for r in reqs:
        if r.status == "waiting_arrival" and step_idx >= r.workload.start_step:
            needed_blocks = _tokens_to_blocks(
                r.workload.prompt_tokens, config.block_size
            )
            _drain_blocks_to_fit(reqs, config, acc, needed_blocks)
            r.status = "running_t1"
            r.num_computed_tokens = r.workload.prompt_tokens
            r.allocated_blocks = needed_blocks
            acc.used_blocks += needed_blocks


def _step_tool_waits(
    reqs: Sequence[_SimRequestState],
    config: AgenticScheduleConfig,
    acc: _SimAccumulator,
) -> None:
    for r in reqs:
        if r.status != "tool_wait":
            continue
        if not config.pin_during_tool_wait and r.allocated_blocks > 0:
            freed, off_b, leaked = _preempt_victim([r], config, 0)
            acc.used_blocks -= freed
            acc.preemptions += 1
            acc.offloaded_blocks += off_b
            acc.leaked_draft_tokens += leaked
        r.wait_remaining -= 1
        if r.wait_remaining <= 0:
            r.status = "running_t2"
            if r.allocated_blocks == 0:
                needed_blocks = _tokens_to_blocks(r.num_tokens, config.block_size)
                _drain_blocks_to_fit(reqs, config, acc, needed_blocks)
                _restore_request_kv_state(
                    r, config, acc, needed_blocks, record_ttft=True
                )
            elif acc.resume_ttft_samples is not None:
                acc.resume_ttft_samples.append(_PIN_RESUME_MS)


def _step_active_request(
    r: _SimRequestState,
    reqs: Sequence[_SimRequestState],
    config: AgenticScheduleConfig,
    acc: _SimAccumulator,
) -> float:
    lookahead = r.workload.spec_draft_k + 1
    if r.allocated_blocks == 0:
        needed = _tokens_to_blocks(r.num_tokens + lookahead, config.block_size)
        _drain_blocks_to_fit(
            reqs, config, acc, needed, running_tokens_per_req=lookahead, exclude=r
        )
        _restore_request_kv_state(r, config, acc, needed, record_ttft=False)
    else:
        needed = _tokens_to_blocks(r.num_computed_tokens + lookahead, config.block_size)
        delta = max(0, needed - r.allocated_blocks)
        _drain_blocks_to_fit(
            reqs, config, acc, delta, running_tokens_per_req=lookahead, exclude=r
        )
        r.allocated_blocks += delta
        acc.used_blocks += delta

    step_cost = _BASE_STEP_MS
    if config.async_scheduling:
        if config.grammar_constrained:
            acc.grammar_deferred_stalls += 1
            step_cost = _STALL_STEP_MS
        else:
            r.num_output_placeholders += lookahead
    else:
        acc.async_spec_bubbles += 1
        step_cost = _STALL_STEP_MS

    accept = r.workload.step_accept_tokens
    r.num_tokens += accept
    r.num_computed_tokens += lookahead
    rejected = lookahead - accept
    r.num_computed_tokens -= rejected
    if r.num_output_placeholders > 0:
        r.num_output_placeholders = max(
            0, r.num_output_placeholders - accept - rejected
        )

    if r.status == "running_t1":
        if r.num_tokens >= r.workload.prompt_tokens + r.workload.turn1_decode_tokens:
            r.num_computed_tokens = r.num_tokens
            r.num_output_placeholders = 0
            r.status = "tool_wait"
            r.wait_remaining = r.workload.tool_wait_steps
    elif r.status == "running_t2":
        target_total = (
            r.workload.prompt_tokens
            + r.workload.turn1_decode_tokens
            + r.workload.turn2_decode_tokens
        )
        if r.num_tokens >= target_total:
            r.status = "done"
            acc.used_blocks -= r.allocated_blocks
            r.allocated_blocks = 0

    return step_cost


def simulate_async_agentic_schedule(
    workloads: Sequence[AgenticTurnWorkload],
    config: AgenticScheduleConfig,
) -> AgenticSimResult:
    """Simulate async placeholders, grammar stalls, and tool-wait offload."""
    _validate_agentic_inputs(workloads, config)

    reqs = [
        _SimRequestState(
            workload=w,
            status="waiting_arrival" if w.start_step > 0 else "running_t1",
            num_tokens=w.prompt_tokens,
            num_computed_tokens=w.prompt_tokens if w.start_step == 0 else 0,
            num_output_placeholders=0,
            wait_remaining=0,
            allocated_blocks=(
                _tokens_to_blocks(w.prompt_tokens, config.block_size)
                if w.start_step == 0
                else 0
            ),
            offloaded_blocks=0,
            offloaded_tokens=0,
            has_corrupt_offload=False,
        )
        for w in workloads
    ]
    acc = _SimAccumulator(used_blocks=sum(r.allocated_blocks for r in reqs))
    _drain_blocks_to_fit(reqs, config, acc, 0)

    for step_idx in range(_MAX_SIM_STEPS):
        if all(r.status == "done" for r in reqs):
            break
        _admit_arrivals(reqs, step_idx, config, acc)
        _step_tool_waits(reqs, config, acc)
        active = [r for r in reqs if r.status in ("running_t1", "running_t2")]
        if not active:
            acc.total_step_ms += _BASE_STEP_MS
            continue
        step_cost = max(_step_active_request(r, reqs, config, acc) for r in active)
        acc.total_step_ms += step_cost

    samples = acc.resume_ttft_samples or []
    avg_resume_ttft = math.fsum(samples) / len(samples) if samples else 0.0
    return AgenticSimResult(
        completed_turns=sum(1 for r in reqs if r.status == "done"),
        preemptions=acc.preemptions,
        async_spec_bubbles=acc.async_spec_bubbles,
        grammar_deferred_stalls=acc.grammar_deferred_stalls,
        leaked_draft_tokens=acc.leaked_draft_tokens,
        offloaded_blocks=acc.offloaded_blocks,
        recomputed_tokens=acc.recomputed_tokens,
        total_step_ms=acc.total_step_ms,
        turn_resume_ttft_ms=avg_resume_ttft,
    )


def evaluate_tool_wait_breakeven(
    context_tokens: int,
    kv_bytes_per_token: int,
    offload_bw_gbps: float,
    prefill_tps: float,
    tool_wait_s: float,
    io_setup_ms: float = 0.05,
    hbm_capacity_bytes: int = 60 * 1024**3,
    arrival_rate_rps: float = 2.0,
) -> ToolWaitPolicyDecision:
    """Evaluate reload vs recompute latency and Little's Law pin capacity."""
    _validate_positive_int("context_tokens", context_tokens)
    _validate_positive_int("kv_bytes_per_token", kv_bytes_per_token)
    _validate_positive_int("hbm_capacity_bytes", hbm_capacity_bytes)
    _validate_finite_float("offload_bw_gbps", offload_bw_gbps, strict_positive=True)
    _validate_finite_float("prefill_tps", prefill_tps, strict_positive=True)
    _validate_finite_float("arrival_rate_rps", arrival_rate_rps, strict_positive=True)
    _validate_finite_float("io_setup_ms", io_setup_ms, min_val=0.0)
    _validate_finite_float("tool_wait_s", tool_wait_s, min_val=0.0)

    kv_bytes = context_tokens * kv_bytes_per_token
    reload_ms = io_setup_ms + (kv_bytes / (offload_bw_gbps * 1e9)) * 1e3
    recompute_ms = (context_tokens / prefill_tps) * 1e3
    offload_wins = reload_ms < recompute_ms

    hbm_slots = hbm_capacity_bytes // kv_bytes
    max_safe_pin_wait_s = hbm_slots / arrival_rate_rps

    if tool_wait_s <= max_safe_pin_wait_s and hbm_slots >= 1:
        policy: ToolWaitPolicyMode = "pin_hbm"
    elif offload_wins:
        policy = "offload_on_preemption"
    else:
        policy = "recompute_on_preempt"

    return ToolWaitPolicyDecision(
        reload_ms=reload_ms,
        recompute_ms=recompute_ms,
        offload_beats_recompute=offload_wins,
        hbm_slot_capacity=hbm_slots,
        max_safe_pin_wait_s=max_safe_pin_wait_s,
        recommended_policy=policy,
    )
