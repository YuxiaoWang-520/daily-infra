"""Reference solutions for 04.11: KV isolation, partial invalidation, and TTL."""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import heapq
import math
from typing import Optional

from exercises import BlockHitResult, PipelineDecision

DEFAULT_NONE_HASH_SEED = "vllm-none-hash"
POLY_BASE_U64 = 0x9E3779B97F4A7C15
MASK_U64 = (1 << 64) - 1


class SandboxedPrefixCache:
    """Chained SHA-256 prefix cache modeled on vLLM kv_cache_utils.py."""

    def __init__(self, block_size: int = 4) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self._none_hash = hashlib.sha256(
            DEFAULT_NONE_HASH_SEED.encode("utf-8")
        ).hexdigest()
        self._hash_to_block: dict[str, int] = {}
        self._ref_cnt: dict[int, int] = {}
        self._req_blocks: dict[str, list[int]] = {}
        self._next_block_id = 0

    def compute_block_hashes(
        self, token_ids: Sequence[int], cache_salt: Optional[str] = None
    ) -> list[str]:
        """Hash full blocks via SHA-256(parent_hash, tokens, salt_at_block0)."""
        n_full = len(token_ids) // self.block_size
        parent_hash = self._none_hash
        hashes: list[str] = []
        for block_idx in range(n_full):
            start = block_idx * self.block_size
            end = start + self.block_size
            block_tokens = tuple(token_ids[start:end])
            # Mirror vLLM kv_cache_utils.py:698-702: inject salt only at block 0.
            salt_part = cache_salt if (start == 0 and cache_salt) else ""
            payload = f"{parent_hash}|{block_tokens}|{salt_part}".encode("utf-8")
            block_hash = hashlib.sha256(payload).hexdigest()
            hashes.append(block_hash)
            parent_hash = block_hash
        return hashes

    def match_prefix_len(
        self, token_ids: Sequence[int], cache_salt: Optional[str] = None
    ) -> int:
        """Return contiguous cached prefix length in tokens without mutating state."""
        matched = 0
        for bhash in self.compute_block_hashes(token_ids, cache_salt=cache_salt):
            if bhash not in self._hash_to_block:
                break
            matched += self.block_size
        return matched

    def insert_and_match(
        self,
        req_id: str,
        token_ids: Sequence[int],
        cache_salt: Optional[str] = None,
    ) -> BlockHitResult:
        """Match contiguous cached prefix blocks, allocate missing, track ref_cnt."""
        if req_id in self._req_blocks:
            raise ValueError(f"Request {req_id!r} already holds active blocks")
        hashes = self.compute_block_hashes(token_ids, cache_salt=cache_salt)
        matched_ids: list[int] = []
        req_ids: list[int] = []
        still_matching = True

        for bhash in hashes:
            if still_matching and bhash in self._hash_to_block:
                bid = self._hash_to_block[bhash]
                matched_ids.append(bid)
                req_ids.append(bid)
                self._ref_cnt[bid] += 1
            else:
                still_matching = False
                bid = self._next_block_id
                self._next_block_id += 1
                self._hash_to_block[bhash] = bid
                self._ref_cnt[bid] = 1
                req_ids.append(bid)

        self._req_blocks[req_id] = req_ids
        return BlockHitResult(
            matched_tokens=len(matched_ids) * self.block_size,
            matched_block_ids=tuple(matched_ids),
            block_hashes=tuple(hashes),
        )

    def release(self, req_id: str) -> list[int]:
        """Decrement ref_cnt for req_id (no-op if unknown) and return zero-ref IDs."""
        block_ids = self._req_blocks.pop(req_id, [])
        freed_zero_ref: list[int] = []
        for bid in block_ids:
            self._ref_cnt[bid] -= 1
            if self._ref_cnt[bid] == 0:
                freed_zero_ref.append(bid)
        return freed_zero_ref

    def ref_count(self, block_id: int) -> int:
        """Return active reference count for a physical block ID."""
        return self._ref_cnt[block_id]


@dataclass(frozen=True)
class LpmProbeStep:
    """Simulated serving order in PROMPTPEEK's [Pre-Dummy | Cands | Post-Dummy]."""

    matched_candidate: Optional[str]
    returned_order: tuple[str, ...]
    side_channel_leaked: bool


def simulate_promptpeek_lpm_probe(
    victim_tokens: Sequence[int],
    candidate_prompts: Mapping[str, Sequence[int]],
    dummy_tokens: Sequence[int],
    *,
    victim_salt: Optional[str],
    attacker_salt: Optional[str],
    block_size: int = 1,
) -> LpmProbeStep:
    """Demonstrate NDSS'25 PROMPTPEEK LPM queue reordering vs cache_salt isolation."""
    cache = SandboxedPrefixCache(block_size=block_size)
    cache.insert_and_match("victim", victim_tokens, cache_salt=victim_salt)
    # Seed dummy prefix into the attacker's own cache namespace (as in PROMPTPEEK).
    cache.insert_and_match("pre_seed", dummy_tokens, cache_salt=attacker_salt)
    dummy_len = cache.match_prefix_len(dummy_tokens, cache_salt=attacker_salt)

    queued: list[tuple[int, int, str]] = []
    arrival = 0
    for idx in range(2):
        queued.append((-dummy_len, arrival, f"pre_dummy_{idx}"))
        arrival += 1
    for name, toks in candidate_prompts.items():
        hit_len = cache.match_prefix_len(toks, cache_salt=attacker_salt)
        queued.append((-hit_len, arrival, name))
        arrival += 1
    for idx in range(2):
        queued.append((-dummy_len, arrival, f"post_dummy_{idx}"))
        arrival += 1

    queued.sort(key=lambda item: (item[0], item[1]))
    order = tuple(name for _, _, name in queued)
    pre_idx = order.index("pre_dummy_1")
    post_idx = order.index("post_dummy_0")
    sandwiched = [
        name
        for name in order[pre_idx + 1 : post_idx]
        if not name.startswith(("pre_dummy", "post_dummy"))
    ]
    return LpmProbeStep(
        matched_candidate=sandwiched[0] if sandwiched else None,
        returned_order=order,
        side_channel_leaked=bool(sandwiched),
    )


def _softmax_attend(
    query: Sequence[float],
    seq_k: Sequence[Sequence[float]],
    seq_v: Sequence[Sequence[float]],
    inv_sqrt_d: float,
) -> list[float]:
    """Compute numerically stable scaled dot-product attention output."""
    logits = [sum(q * k for q, k in zip(query, key)) * inv_sqrt_d for key in seq_k]
    max_logit = max(logits)
    weights = [math.exp(lgt - max_logit) for lgt in logits]
    denom = sum(weights)
    probs = [w / denom for w in weights]
    out = [0.0] * len(seq_v[0])
    for prob, val in zip(probs, seq_v):
        for d_idx, v_el in enumerate(val):
            out[d_idx] += prob * v_el
    return out


def sentinel_attention_output(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    kept_indices: Sequence[int],
) -> tuple[list[float], float]:
    """Verify IntentKV Eq. (7) sentinel slot (K=-1e4*1_D, V=0) vs masked attention.

    Note: Literal ``K = -1e4 * 1_D`` suppresses softmax weight only when
    ``sum(query) > 0``; negative-sum queries require sign-aligned sentinel keys
    or explicit ``-inf`` masking and are rejected here.
    """
    dim = len(query)
    if dim == 0 or not keys:
        raise ValueError("query and keys must be non-empty")
    if len(keys) != len(values):
        raise ValueError("keys and values must have equal length")
    if not kept_indices:
        raise ValueError("kept_indices must be non-empty")
    if any(len(k) != dim for k in keys):
        raise ValueError("all key vectors must match query dimension")
    v_dim = len(values[0])
    if v_dim == 0 or any(len(v) != v_dim for v in values):
        raise ValueError("all value vectors must be non-empty with uniform dimension")
    if any(idx < 0 or idx >= len(keys) for idx in kept_indices):
        raise ValueError("kept_indices contains out-of-range index")
    if sum(query) <= 1e-6:
        raise ValueError("literal K=-1e4*1_D sentinel requires sum(query) > 1e-6")

    inv_sqrt_d = 1.0 / math.sqrt(dim)
    kept_set = set(kept_indices)
    masked_k = [keys[i] for i in range(len(keys)) if i in kept_set]
    masked_v = [values[i] for i in range(len(values)) if i in kept_set]
    exact_out = _softmax_attend(query, masked_k, masked_v, inv_sqrt_d)

    sentinel_k = [-1e4] * dim
    sentinel_v = [0.0] * v_dim
    redir_k = [keys[i] if i in kept_set else sentinel_k for i in range(len(keys))]
    redir_v = [values[i] if i in kept_set else sentinel_v for i in range(len(values))]
    sentinel_out = _softmax_attend(query, redir_k, redir_v, inv_sqrt_d)

    max_abs_err = max(abs(a - b) for a, b in zip(exact_out, sentinel_out))
    return sentinel_out, max_abs_err


def alias_aware_deallocatable_slots(
    slot_map: Sequence[int],
    pruned_positions: Sequence[int],
    kept_positions: Sequence[int],
    *,
    radix_protected_len: int,
    sentinel_slot: int,
    sibling_shared_slots: set[int],
) -> tuple[list[int], list[int]]:
    """Apply IntentKV §3.4 Eq. (7) and deduplicated alias-aware deallocation."""
    n_slots = len(slot_map)
    for pos in (*pruned_positions, *kept_positions):
        if pos < 0 or pos >= n_slots:
            raise ValueError(f"Position {pos} out of range for slot_map length {n_slots}")

    kept_slots = {slot_map[i] for i in kept_positions}
    freed: list[int] = []
    seen_freed: set[int] = set()
    updated = list(slot_map)
    for pos in pruned_positions:
        phys = updated[pos]
        updated[pos] = sentinel_slot
        # Conditions: (a) outside radix prefix, (b) != sentinel, (c) no kept/sibling alias.
        if (
            pos >= radix_protected_len
            and phys != sentinel_slot
            and phys not in kept_slots
            and phys not in sibling_shared_slots
            and phys not in seen_freed
        ):
            seen_freed.add(phys)
            freed.append(phys)
    return updated, freed


@dataclass(frozen=True)
class ChunkMatch:
    """Non-prefix rolling-hash match with position shift delta for Re-RoPE."""

    old_start: int
    cur_start: int
    length: int
    rope_shift: int


def rolling_chunk_match(
    cached_tokens: Sequence[int],
    query_tokens: Sequence[int],
    chunk_size: int = 4,
    *,
    cached_salt: str = "",
    query_salt: str = "",
) -> list[ChunkMatch]:
    """LMCache BlendIndex-style rolling poly-hash probe + exact verify."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if cached_salt != query_salt:
        return []
    if len(cached_tokens) < chunk_size or len(query_tokens) < chunk_size:
        return []

    def poly_hash(seq: Sequence[int]) -> int:
        acc = 0
        for tok in seq:
            acc = ((acc * POLY_BASE_U64) + (tok & MASK_U64)) & MASK_U64
        return acc

    index: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for pos in range(0, len(cached_tokens) - chunk_size + 1, chunk_size):
        chunk = tuple(cached_tokens[pos : pos + chunk_size])
        index.setdefault(poly_hash(chunk), []).append((pos, chunk))

    matches: list[ChunkMatch] = []
    cur_pos = 0
    while cur_pos <= len(query_tokens) - chunk_size:
        window = tuple(query_tokens[cur_pos : cur_pos + chunk_size])
        candidates = index.get(poly_hash(window), ())
        matched_old = next(
            (old_pos for old_pos, chunk in candidates if chunk == window), None
        )
        if matched_old is not None:
            matches.append(
                ChunkMatch(
                    old_start=matched_old,
                    cur_start=cur_pos,
                    length=chunk_size,
                    rope_shift=cur_pos - matched_old,
                )
            )
            cur_pos += chunk_size
        else:
            cur_pos += 1
    return matches


def compute_optimal_ttl(
    tool_samples_sec: Sequence[float],
    reconstruct_sec: float,
    avg_queue_sec: float,
    memoryfulness_eta: float,
) -> tuple[float, float]:
    """Solve Continuum Eq. (2): max_tau P(tau, f)*(T*eta + Prefill_Reload) - tau."""
    if not tool_samples_sec:
        raise ValueError("tool_samples_sec must be non-empty")
    if any(sample < 0.0 for sample in tool_samples_sec):
        raise ValueError("tool_samples_sec values must be non-negative")
    if reconstruct_sec < 0.0 or avg_queue_sec < 0.0:
        raise ValueError("reconstruct_sec and avg_queue_sec must be non-negative")

    sorted_samples = sorted(tool_samples_sec)
    candidates = sorted({0.0, *sorted_samples})
    benefit_scale = avg_queue_sec * memoryfulness_eta + reconstruct_sec
    n_samples = len(sorted_samples)

    best_tau = candidates[0]
    best_cdf = bisect.bisect_right(sorted_samples, best_tau) / n_samples
    best_reward = best_cdf * benefit_scale - best_tau

    for tau in candidates[1:]:
        cdf = bisect.bisect_right(sorted_samples, tau) / n_samples
        reward = cdf * benefit_scale - tau
        if reward > best_reward + 1e-12:
            best_reward = reward
            best_tau = tau
    return best_tau, best_reward


@dataclass(frozen=True)
class PauseSimConfig:
    """Configuration for bounded KV pool tool-pause simulation."""

    capacity_blocks: int = 8
    blocks_per_program: int = 4
    tool_output_blocks: int = 2
    num_programs: int = 4
    tool_pause_sec: float = 0.5
    ttl_sec: float = 1.0
    recompute_sec: float = 0.4
    prefill_sec: float = 0.2
    stagger_sec: float = 0.25


@dataclass(frozen=True)
class PauseSimMetrics:
    """Discrete-event simulation metrics for tool-pause KV retention policies."""

    policy: str
    completed_programs: int
    deadlocked: bool
    recomputed_blocks: int
    unpinned_victims: int
    avg_jct_sec: Optional[float]


def _required_blocks(
    cfg: PauseSimConfig, *, is_pinned_hit: bool, is_turn2: bool
) -> int:
    if is_pinned_hit:
        return cfg.tool_output_blocks
    if is_turn2:
        return cfg.blocks_per_program + cfg.tool_output_blocks
    return cfg.blocks_per_program


def _evict_latest_victim(
    pinned: dict[int, tuple[float, float]], current_pid: int, cfg: PauseSimConfig
) -> int:
    victims = [p for p in pinned if p != current_pid] or list(pinned.keys())
    victim_pid = max(victims, key=lambda p: pinned[p][0])
    pinned.pop(victim_pid)
    return cfg.blocks_per_program


def simulate_tool_pause_pool(
    policy: str, config: Optional[PauseSimConfig] = None
) -> PauseSimMetrics:
    """Compare eager_evict vs infinite_pin (deadlocks) vs continuum_ttl."""
    if policy not in {"eager_evict", "infinite_pin", "continuum_ttl"}:
        raise ValueError(f"Unsupported policy: {policy}")
    cfg = config or PauseSimConfig()

    free_blocks = cfg.capacity_blocks
    pinned: dict[int, tuple[float, float]] = {}  # pid -> (arrival_t, expire_t)
    # Heap entries: (event_time, seq_no, kind, pid)
    event_heap: list[tuple[float, int, str, int]] = []
    seq = 0
    for pid in range(cfg.num_programs):
        heapq.heappush(event_heap, (pid * cfg.stagger_sec, seq, "arrive", pid))
        seq += 1

    waiting: list[tuple[float, int, bool]] = []
    jcts: dict[int, float] = {}
    recomputed = 0
    unpinned_victims = 0

    def push_event(ev_time: float, kind: str, pid: int) -> None:
        nonlocal seq
        heapq.heappush(event_heap, (ev_time, seq, kind, pid))
        seq += 1

    def try_schedule(now: float) -> None:
        nonlocal free_blocks, recomputed, unpinned_victims
        waiting.sort(key=lambda item: (0 if item[1] in pinned else 1, item[0]))
        remaining: list[tuple[float, int, bool]] = []
        idx = 0
        while idx < len(waiting):
            _, pid, is_turn2 = waiting[idx]
            is_pinned_hit = pid in pinned
            needed = _required_blocks(
                cfg, is_pinned_hit=is_pinned_hit, is_turn2=is_turn2
            )

            while free_blocks < needed and policy == "continuum_ttl" and pinned:
                free_blocks += _evict_latest_victim(pinned, pid, cfg)
                unpinned_victims += 1
                is_pinned_hit = pid in pinned
                needed = _required_blocks(
                    cfg, is_pinned_hit=is_pinned_hit, is_turn2=is_turn2
                )

            if free_blocks < needed:
                remaining.extend(waiting[idx:])
                break

            free_blocks -= needed
            if is_turn2:
                if is_pinned_hit:
                    pinned.pop(pid)
                    dur = cfg.prefill_sec * 0.25
                else:
                    recomputed += cfg.blocks_per_program
                    dur = cfg.recompute_sec
                push_event(now + dur, "turn2_done", pid)
            else:
                push_event(now + cfg.prefill_sec, "turn1_done", pid)
            idx += 1
        waiting[:] = remaining

    while event_heap:
        now, _, kind, pid = heapq.heappop(event_heap)
        if kind == "arrive":
            waiting.append((pid * cfg.stagger_sec, pid, False))
        elif kind == "tool_done":
            waiting.append((pid * cfg.stagger_sec, pid, True))
        elif kind == "turn1_done":
            if policy == "eager_evict":
                free_blocks += cfg.blocks_per_program
            elif policy == "infinite_pin":
                pinned[pid] = (pid * cfg.stagger_sec, float("inf"))
            else:
                exp = now + cfg.ttl_sec
                pinned[pid] = (pid * cfg.stagger_sec, exp)
                push_event(exp, "ttl_expire", pid)
            push_event(now + cfg.tool_pause_sec, "tool_done", pid)
        elif kind == "ttl_expire":
            # Only unpin if not actively running/waiting in Turn-2.
            if pid in pinned and all(w_pid != pid for _, w_pid, _ in waiting):
                pinned.pop(pid)
                free_blocks += cfg.blocks_per_program
        elif kind == "turn2_done":
            free_blocks += cfg.blocks_per_program + cfg.tool_output_blocks
            jcts[pid] = now - (pid * cfg.stagger_sec)
        try_schedule(now)

    deadlocked = len(jcts) < cfg.num_programs
    avg_jct: Optional[float] = (
        sum(jcts.values()) / len(jcts) if not deadlocked and jcts else None
    )
    return PauseSimMetrics(
        policy=policy,
        completed_programs=len(jcts),
        deadlocked=deadlocked,
        recomputed_blocks=recomputed,
        unpinned_victims=unpinned_victims,
        avg_jct_sec=avg_jct,
    )


def cacheblend_pipeline_decision(
    context_len: int,
    kv_bytes_per_token_per_layer: int,
    full_prefill_ms_per_layer: float,
    tier_bandwidth_gbps: Mapping[str, float],
    tier_cost_per_gb_hr: Mapping[str, float],
    min_quality_ratio: float = 0.15,
) -> PipelineDecision:
    """Select cheapest tier where T_recompute(r*, L) >= T_load(L, tier)."""
    if context_len <= 0 or kv_bytes_per_token_per_layer <= 0:
        raise ValueError("context_len and kv_bytes_per_token_per_layer must be > 0")
    if full_prefill_ms_per_layer <= 0.0:
        raise ValueError("full_prefill_ms_per_layer must be positive")
    if not 0.0 <= min_quality_ratio <= 1.0:
        raise ValueError("min_quality_ratio must lie in [0.0, 1.0]")
    if not tier_bandwidth_gbps:
        raise ValueError("tier_bandwidth_gbps must be non-empty")

    min_recompute_ms = min_quality_ratio * full_prefill_ms_per_layer
    total_layer_bytes = kv_bytes_per_token_per_layer * context_len

    feasible: list[tuple[float, float, str]] = []
    all_tiers: list[tuple[float, float, str]] = []
    for tier, bw_gbps in tier_bandwidth_gbps.items():
        if bw_gbps <= 0.0:
            raise ValueError(f"Bandwidth for tier {tier!r} must be positive")
        if tier not in tier_cost_per_gb_hr:
            raise ValueError(f"Missing cost entry for tier {tier!r}")
        load_ms = (total_layer_bytes / (bw_gbps * 1e9)) * 1e3
        cost = tier_cost_per_gb_hr[tier]
        all_tiers.append((load_ms, cost, tier))
        if min_recompute_ms >= load_ms:
            feasible.append((cost, load_ms, tier))

    if feasible:
        feasible.sort(key=lambda item: (item[0], item[1], item[2]))
        _, load_ms, tier = feasible[0]
        return PipelineDecision(
            recompute_ratio=min_quality_ratio,
            recompute_ms_per_layer=min_recompute_ms,
            load_ms_per_layer=load_ms,
            compute_hidden_by_io=False,
            chosen_tier=tier,
        )

    load_ms, _, tier = min(all_tiers, key=lambda item: (item[0], item[1], item[2]))
    r_hide = min(1.0, load_ms / full_prefill_ms_per_layer)
    effective_ratio = max(min_quality_ratio, r_hide)
    return PipelineDecision(
        recompute_ratio=effective_ratio,
        recompute_ms_per_layer=effective_ratio * full_prefill_ms_per_layer,
        load_ms_per_layer=load_ms,
        compute_hidden_by_io=True,
        chosen_tier=tier,
    )
