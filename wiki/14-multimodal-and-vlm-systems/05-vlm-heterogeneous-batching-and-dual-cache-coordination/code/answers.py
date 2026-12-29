"""Reference answers for Chapter 14 Section 05.

Implements:
1. Heterogeneous MLLM batching simulator comparing coupled FCFS, HydraInfer
   stage-level batching (Algorithm 1), and EPD disaggregation.
2. SGLang patch-bounded ViT chunking with DP fast upper bound & greedy shard LB.
3. ElasticMM proactive burst-tolerance greedy allocation across modality groups.
4. vLLM two-level KV + Encoder cache coordinated scheduler (partial-hit rollback,
   speculative eviction restore, metadata-only safety rejection).
5. vLLM ECCPUScheduler waiting-admission reclamation with min-heap FIFO restore.
6. Joint KVEvents + ECEvents cache-aware EPD router resolving the routing paradox.
"""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from collections.abc import Sequence
from itertools import count
from typing import Literal

from exercises import (
    ClusterBatchSimResult,
    DualCacheRequest,
    DualCacheStepReport,
    DualRouteDecision,
    ElasticAllocationResult,
    ElasticGroupDemand,
    HeterogeneousRequest,
    MMImageSpan,
    ReplicaCacheView,
    VitChunkPartitionResult,
    _check_finite_non_negative,
    _check_finite_positive,
    _check_non_empty_str,
    _check_positive_int,
)


def _percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile on non-empty values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


class _SimReqState:
    """Mutable per-request simulation state."""

    __slots__ = (
        "spec",
        "encoded_images",
        "prefilled_tokens",
        "decoded_tokens",
        "first_token_ms",
        "finish_ms",
        "decode_times",
        "ep_ready_ms",
    )

    def __init__(self, spec: HeterogeneousRequest) -> None:
        self.spec = spec
        self.encoded_images = 0
        self.prefilled_tokens = 0
        self.decoded_tokens = 0
        self.first_token_ms: float | None = None
        self.finish_ms: float | None = None
        self.decode_times: list[float] = []
        self.ep_ready_ms = spec.arrival_ms


def _run_epd_encode_pool(
    requests: Sequence[HeterogeneousRequest],
    encode_ms_per_image: float,
    ep_transfer_ms: float,
) -> dict[str, float]:
    """Simulate an independent FCFS Encoder pool transferring embeddings to PD."""
    encoder_free_at = 0.0
    ready_at: dict[str, float] = {}
    for req in sorted(requests, key=lambda r: (r.arrival_ms, r.req_id)):
        if req.image_count == 0:
            ready_at[req.req_id] = req.arrival_ms
        else:
            start = max(req.arrival_ms, encoder_free_at)
            end = start + req.image_count * encode_ms_per_image
            encoder_free_at = end
            ready_at[req.req_id] = end + ep_transfer_ms
    return ready_at


def _consume_prefill_chunks(
    candidates: Sequence[_SimReqState], token_budget: int
) -> tuple[int, list[_SimReqState]]:
    """Consume prefill tokens in candidate order up to token_budget."""
    rem_tokens = token_budget
    prefill_tokens_step = 0
    prefilled: list[_SimReqState] = []
    for st in candidates:
        if rem_tokens <= 0:
            break
        take = min(rem_tokens, st.spec.prompt_tokens - st.prefilled_tokens)
        st.prefilled_tokens += take
        prefill_tokens_step += take
        rem_tokens -= take
        prefilled.append(st)
    return prefill_tokens_step, prefilled


def _advance_step_tokens(
    decoders: Sequence[_SimReqState],
    prefilled_this_step: Sequence[_SimReqState],
    now: float,
) -> int:
    """Update decoded token counts and timestamps; return newly finished count."""
    finished = 0
    for st in decoders:
        st.decoded_tokens += 1
        st.decode_times.append(now)
        if st.decoded_tokens >= st.spec.output_tokens:
            st.finish_ms = now
            finished += 1

    for st in prefilled_this_step:
        if st.prefilled_tokens >= st.spec.prompt_tokens and st.first_token_ms is None:
            st.first_token_ms = now
            st.decoded_tokens += 1
            st.decode_times.append(now)
            if st.decoded_tokens >= st.spec.output_tokens:
                st.finish_ms = now
                finished += 1
    return finished


def simulate_heterogeneous_batching(
    requests: Sequence[HeterogeneousRequest],
    *,
    policy: Literal["coupled_fcfs", "stage_level", "epd_disagg"],
    token_budget: int,
    image_budget: int,
    decode_step_base_ms: float = 12.0,
    decode_ms_per_seq: float = 0.25,
    prefill_ms_per_token: float = 0.04,
    encode_ms_per_image: float = 25.0,
    ep_transfer_ms: float = 3.0,
) -> ClusterBatchSimResult:
    """Simulate heterogeneous batching and report TTFT, TPOT, and Goodput."""
    if not requests:
        raise ValueError("requests must not be empty")
    if policy not in ("coupled_fcfs", "stage_level", "epd_disagg"):
        raise ValueError(f"unsupported policy: {policy!r}")
    _check_positive_int(token_budget, "token_budget")
    _check_positive_int(image_budget, "image_budget")
    _check_finite_positive(decode_step_base_ms, "decode_step_base_ms")
    _check_finite_non_negative(decode_ms_per_seq, "decode_ms_per_seq")
    _check_finite_positive(prefill_ms_per_token, "prefill_ms_per_token")
    _check_finite_positive(encode_ms_per_image, "encode_ms_per_image")
    _check_finite_non_negative(ep_transfer_ms, "ep_transfer_ms")

    req_ids = [r.req_id for r in requests]
    if len(set(req_ids)) != len(req_ids):
        raise ValueError("duplicate req_id in requests")

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    states = [_SimReqState(r) for r in ordered]
    if policy == "epd_disagg":
        ep_ready = _run_epd_encode_pool(ordered, encode_ms_per_image, ep_transfer_ms)
        for st in states:
            st.ep_ready_ms = ep_ready[st.spec.req_id]
            st.encoded_images = st.spec.image_count

    now = 0.0
    tpot_violation_steps = 0
    done_count = 0
    total = len(states)

    while done_count < total:
        arrived = [
            st for st in states if st.finish_ms is None and st.spec.arrival_ms <= now
        ]
        if not arrived:
            now = max(
                now,
                min(st.spec.arrival_ms for st in states if st.finish_ms is None),
            )
            continue

        decoders = [
            st
            for st in arrived
            if st.prefilled_tokens >= st.spec.prompt_tokens
            and st.decoded_tokens < st.spec.output_tokens
        ]
        encode_images_step = 0
        prefill_tokens_step = 0
        prefilled_this_step: list[_SimReqState] = []

        if policy == "coupled_fcfs":
            rem_tokens = token_budget
            for st in arrived:
                if st.prefilled_tokens >= st.spec.prompt_tokens:
                    continue
                if rem_tokens <= 0:
                    break
                if st.encoded_images < st.spec.image_count:
                    encode_images_step += st.spec.image_count - st.encoded_images
                    st.encoded_images = st.spec.image_count
                take = min(rem_tokens, st.spec.prompt_tokens - st.prefilled_tokens)
                st.prefilled_tokens += take
                prefill_tokens_step += take
                rem_tokens -= take
                prefilled_this_step.append(st)
        elif policy == "stage_level":
            prefill_ready = sorted(
                (
                    st
                    for st in arrived
                    if st.encoded_images >= st.spec.image_count
                    and st.prefilled_tokens < st.spec.prompt_tokens
                ),
                key=lambda s: (0 if s.prefilled_tokens > 0 else 1, s.spec.arrival_ms),
            )
            prefill_tokens_step, prefilled_this_step = _consume_prefill_chunks(
                prefill_ready, token_budget
            )
            if prefill_tokens_step == 0:
                rem_imgs = image_budget
                for st in arrived:
                    if st.encoded_images >= st.spec.image_count:
                        continue
                    if rem_imgs <= 0:
                        break
                    take_imgs = min(rem_imgs, st.spec.image_count - st.encoded_images)
                    st.encoded_images += take_imgs
                    encode_images_step += take_imgs
                    rem_imgs -= take_imgs
        else:
            prefill_ready = sorted(
                (
                    st
                    for st in arrived
                    if st.ep_ready_ms <= now
                    and st.prefilled_tokens < st.spec.prompt_tokens
                ),
                key=lambda s: (0 if s.prefilled_tokens > 0 else 1, s.spec.arrival_ms),
            )
            if not prefill_ready and not decoders:
                now = min(
                    st.ep_ready_ms
                    for st in states
                    if st.finish_ms is None and st.ep_ready_ms > now
                )
                continue
            prefill_tokens_step, prefilled_this_step = _consume_prefill_chunks(
                prefill_ready, token_budget
            )

        step_decode_count = len(decoders)
        compute_ms = (
            encode_images_step * encode_ms_per_image
            + prefill_tokens_step * prefill_ms_per_token
        )
        decode_ms = (
            decode_step_base_ms + step_decode_count * decode_ms_per_seq
            if step_decode_count > 0
            else 0.0
        )
        step_ms = decode_ms + compute_ms
        if step_decode_count > 0 and step_ms > min(
            st.spec.tpot_slo_ms for st in decoders
        ):
            tpot_violation_steps += 1

        now += step_ms
        done_count += _advance_step_tokens(decoders, prefilled_this_step, now)

    ttfts: list[float] = []
    req_tpots: list[float] = []
    slo_met = 0
    for st in states:
        if st.first_token_ms is None:
            raise RuntimeError(f"request {st.spec.req_id} never received first token")
        ttft = st.first_token_ms - st.spec.arrival_ms
        ttfts.append(ttft)
        if len(st.decode_times) >= 2:
            gaps = [
                st.decode_times[i] - st.decode_times[i - 1]
                for i in range(1, len(st.decode_times))
            ]
            max_gap = max(gaps)
            req_tpots.extend(gaps)
        else:
            max_gap = 0.0
        if ttft <= st.spec.ttft_slo_ms and max_gap <= st.spec.tpot_slo_ms:
            slo_met += 1

    total_span_s = max(1e-6, (now - ordered[0].arrival_ms) / 1000.0)
    return ClusterBatchSimResult(
        policy_name=policy,
        total_requests=total,
        slo_met_requests=slo_met,
        slo_attainment=slo_met / total,
        goodput_rps=slo_met / total_span_s,
        p99_ttft_ms=_percentile(ttfts, 0.99),
        p99_tpot_ms=_percentile(req_tpots, 0.99),
        max_tpot_ms=max(req_tpots) if req_tpots else 0.0,
        tpot_violation_steps=tpot_violation_steps,
    )


def _dp_greedy_peak_load(
    costs: Sequence[int],
    dp_shards: int,
    pinned_ranks: Sequence[int | None] | None = None,
) -> tuple[int, ...]:
    """Greedy least-loaded placement matching SGLang get_dp_encoder_lb_assignment."""
    loads = [0] * dp_shards
    for idx, cost in enumerate(costs):
        pin = pinned_ranks[idx] if pinned_ranks is not None else None
        if pin is not None:
            if (
                isinstance(pin, bool)
                or not isinstance(pin, int)
                or not 0 <= pin < dp_shards
            ):
                raise ValueError(f"pinned rank {pin!r} out of [0, {dp_shards})")
            loads[pin] += cost
        else:
            target = min(range(dp_shards), key=lambda r: (loads[r], r))
            loads[target] += cost
    return tuple(loads)


def _dp_unpinned_fits_fast_bound(
    total: int, max_cost: int, max_patches_per_rank: int, dp_shards: int
) -> bool:
    """SGLang fast bound: (total + (dp_shards - 1) * max_cost) // dp_shards <= cap."""
    return (total + (dp_shards - 1) * max_cost) // dp_shards <= max_patches_per_rank


def partition_vit_miss_chunks(
    patches: Sequence[int],
    max_patches_per_rank: int,
    *,
    dp_shards: int = 1,
    pinned_ranks: Sequence[int | None] | None = None,
) -> VitChunkPartitionResult:
    """Partition ViT cache-miss images into patch-bounded chunks across DP shards.

    Follows SGLang's contiguous slice partitioning: if a single image exceeds
    ``max_patches_per_rank``, it cannot be split and forms a singleton chunk.
    """
    _check_positive_int(max_patches_per_rank, "max_patches_per_rank")
    _check_positive_int(dp_shards, "dp_shards")
    if not patches:
        return VitChunkPartitionResult(
            chunks=(), chunk_peak_loads=(), used_fast_bound=False
        )
    for idx, p in enumerate(patches):
        _check_positive_int(p, f"patches[{idx}]")
    if pinned_ranks is not None:
        if len(pinned_ranks) != len(patches):
            raise ValueError("pinned_ranks length must match patches length")
        for idx, pin in enumerate(pinned_ranks):
            if pin is not None and (
                isinstance(pin, bool)
                or not isinstance(pin, int)
                or not 0 <= pin < dp_shards
            ):
                raise ValueError(f"pinned_ranks[{idx}]={pin!r} out of [0, {dp_shards})")

    n = len(patches)
    total_patches = sum(patches)
    if dp_shards == 1:
        chunks: list[tuple[int, int]] = []
        start = 0
        acc = 0
        for idx, cost in enumerate(patches):
            if idx > start and acc + cost > max_patches_per_rank:
                chunks.append((start, idx))
                start = idx
                acc = cost
            else:
                acc += cost
        chunks.append((start, n))
        loads = tuple((sum(patches[s:e]),) for s, e in chunks)
        return VitChunkPartitionResult(
            chunks=tuple(chunks), chunk_peak_loads=loads, used_fast_bound=False
        )

    max_aggregate = max_patches_per_rank * dp_shards
    chunks = []
    used_fast_bound = False
    start = 0
    remaining = total_patches

    def slice_fits(s: int, e: int, slice_sum: int, slice_max: int) -> bool:
        nonlocal used_fast_bound
        if slice_sum <= max_patches_per_rank and pinned_ranks is None:
            return True
        if slice_sum > max_aggregate:
            return False
        if pinned_ranks is None and _dp_unpinned_fits_fast_bound(
            slice_sum, slice_max, max_patches_per_rank, dp_shards
        ):
            used_fast_bound = True
            return True
        cand_pin = pinned_ranks[s:e] if pinned_ranks is not None else None
        return (
            max(_dp_greedy_peak_load(patches[s:e], dp_shards, cand_pin))
            <= max_patches_per_rank
        )

    while start < n:
        if start == n - 1 or (
            remaining <= max_patches_per_rank and pinned_ranks is None
        ):
            chunks.append((start, n))
            break
        if remaining <= max_aggregate and slice_fits(
            start, n, remaining, max(patches[start:n]) if pinned_ranks is None else 0
        ):
            chunks.append((start, n))
            break

        end = start + 1
        prefix_sum = patches[start]
        prefix_max = patches[start]
        while end < n - 1:
            next_end = end + 1
            cost = patches[end]
            next_sum = prefix_sum + cost
            next_max = cost if cost > prefix_max else prefix_max
            if slice_fits(start, next_end, next_sum, next_max):
                end = next_end
                prefix_sum = next_sum
                prefix_max = next_max
            else:
                break
        chunks.append((start, end))
        remaining -= prefix_sum
        start = end

    chunk_loads = tuple(
        _dp_greedy_peak_load(
            patches[s:e],
            dp_shards,
            pinned_ranks[s:e] if pinned_ranks is not None else None,
        )
        for s, e in chunks
    )
    return VitChunkPartitionResult(
        chunks=tuple(chunks),
        chunk_peak_loads=chunk_loads,
        used_fast_bound=used_fast_bound,
    )


def allocate_elastic_burst_instances(
    groups: Sequence[ElasticGroupDemand],
    total_instances: int,
) -> ElasticAllocationResult:
    """Greedily allocate elastic instances to maximize min burst tolerance bt(i)."""
    if not groups:
        raise ValueError("groups must not be empty")
    _check_positive_int(total_instances, "total_instances")
    if total_instances < len(groups):
        raise ValueError("total_instances must be at least len(groups)")

    names = [g.group_name for g in groups]
    if len(set(names)) != len(names):
        raise ValueError("duplicate group_name in groups")

    assigned = {g.group_name: 1 for g in groups}
    avg_map = {g.group_name: g.avg_instances for g in groups}
    remaining = total_instances - len(groups)

    while remaining > 0:
        # ElasticMM §3.1 Eq. (1): maximize minimum bt(i) = N_i^peak / N_i^avg.
        target = min(
            names,
            key=lambda name: (assigned[name] / avg_map[name], -avg_map[name], name),
        )
        assigned[target] += 1
        remaining -= 1

    bts = {name: assigned[name] / avg_map[name] for name in names}
    return ElasticAllocationResult(
        assigned_instances=assigned,
        burst_tolerances=bts,
        min_burst_tolerance=min(bts.values()),
    )


class DualCacheCoordinatedScheduler:
    """Simulate vLLM EncoderCacheManager + KVCacheManager step coordination."""

    def __init__(
        self,
        *,
        ec_capacity_embeds: int,
        kv_capacity_blocks: int,
        block_size: int = 16,
        ec_compute_budget: int | None = None,
    ) -> None:
        self.ec_capacity = _check_positive_int(ec_capacity_embeds, "ec_capacity_embeds")
        self.kv_capacity_blocks = _check_positive_int(
            kv_capacity_blocks, "kv_capacity_blocks"
        )
        self.block_size = _check_positive_int(block_size, "block_size")
        self.ec_compute_budget = (
            _check_positive_int(ec_compute_budget, "ec_compute_budget")
            if ec_compute_budget is not None
            else None
        )

        self.ec_free_slots = self.ec_capacity
        self.ec_freeable_slots = self.ec_capacity
        self.ec_cached: dict[str, set[str]] = {}
        self.ec_embeds_by_hash: dict[str, int] = {}
        self.ec_freeable: OrderedDict[str, int] = OrderedDict()

        self.kv_allocated_blocks: dict[str, int] = {}
        self.kv_free_blocks = self.kv_capacity_blocks

    def seed_ec(self, mm_hash: str, num_embeds: int) -> None:
        """Seed an unreferenced entry into EC freeable FIFO."""
        _check_non_empty_str(mm_hash, "mm_hash")
        _check_positive_int(num_embeds, "num_embeds")
        if mm_hash in self.ec_cached:
            raise ValueError(f"{mm_hash!r} already in EC cache")
        if num_embeds > self.ec_free_slots:
            raise ValueError("insufficient free EC slots to seed")
        self.ec_cached[mm_hash] = set()
        self.ec_embeds_by_hash[mm_hash] = num_embeds
        self.ec_freeable[mm_hash] = num_embeds
        self.ec_free_slots -= num_embeds

    def _ec_check_hit(self, req_id: str, mm_hash: str) -> bool:
        if mm_hash not in self.ec_cached:
            return False
        if not self.ec_cached[mm_hash]:
            num_embeds = self.ec_freeable.pop(mm_hash)
            self.ec_freeable_slots -= num_embeds
        self.ec_cached[mm_hash].add(req_id)
        return True

    def _ec_free_req(self, req_id: str) -> None:
        for mm_hash, refs in self.ec_cached.items():
            if req_id in refs:
                refs.discard(req_id)
                if not refs:
                    num_embeds = self.ec_embeds_by_hash[mm_hash]
                    self.ec_freeable[mm_hash] = num_embeds
                    self.ec_freeable_slots += num_embeds

    def _ec_evict(self, mm_hash: str) -> int:
        num_embeds = self.ec_freeable.pop(mm_hash)
        del self.ec_cached[mm_hash]
        del self.ec_embeds_by_hash[mm_hash]
        self.ec_free_slots += num_embeds
        return num_embeds

    def _ec_restore_head(self, mm_hash: str, num_embeds: int) -> None:
        self.ec_freeable[mm_hash] = num_embeds
        self.ec_freeable.move_to_end(mm_hash, last=False)
        self.ec_cached[mm_hash] = set()
        self.ec_embeds_by_hash[mm_hash] = num_embeds
        self.ec_free_slots -= num_embeds

    def _ec_can_allocate(
        self,
        num_embeds: int,
        scheduled_embeds: int,
        remaining_compute_budget: int | None,
        pending_evictions: list[tuple[str, int]],
    ) -> bool:
        if (
            remaining_compute_budget is not None
            and num_embeds > remaining_compute_budget
        ):
            return False
        needed = num_embeds + scheduled_embeds
        if needed <= self.ec_free_slots:
            return True
        if needed > self.ec_freeable_slots:
            return False
        while needed > self.ec_free_slots:
            victim_hash = next(iter(self.ec_freeable))
            freed = self._ec_evict(victim_hash)
            pending_evictions.append((victim_hash, freed))
        return True

    def _rollback_step_attempt(
        self,
        req_id: str,
        pending_evictions: list[tuple[str, int]],
        saved_freeable_order: list[str],
        restored_evictions: list[str],
    ) -> None:
        """Restore speculative EC evictions and original freeable FIFO ordering."""
        for mm_hash, num_embeds in reversed(pending_evictions):
            self._ec_restore_head(mm_hash, num_embeds)
            restored_evictions.append(mm_hash)
        self._ec_free_req(req_id)
        if self.ec_freeable:
            reordered: OrderedDict[str, int] = OrderedDict()
            for mm_hash in saved_freeable_order:
                if mm_hash in self.ec_freeable:
                    reordered[mm_hash] = self.ec_freeable.pop(mm_hash)
            reordered.update(self.ec_freeable)
            self.ec_freeable = reordered

    def schedule_step(
        self, requests: Sequence[DualCacheRequest]
    ) -> DualCacheStepReport:
        """Run one coordinated EC planning + KV slot allocation step."""
        req_ids = [r.req_id for r in requests]
        if len(set(req_ids)) != len(req_ids):
            raise ValueError("duplicate req_id in requests")
        for rid in req_ids:
            if rid in self.kv_allocated_blocks:
                raise ValueError(f"req_id {rid!r} already admitted in KV cache")

        admitted: list[str] = []
        skipped_partial: list[str] = []
        failed_kv_oom: list[str] = []
        metadata_missing: list[str] = []
        committed_evictions: list[str] = []
        restored_evictions: list[str] = []
        remaining_compute_budget = self.ec_compute_budget

        for req in requests:
            saved_freeable_order = list(self.ec_freeable.keys())
            pending_evictions: list[tuple[str, int]] = []
            to_encode: list[MMImageSpan] = []
            scheduled_embeds = 0
            blocked = False
            meta_fail = False
            seen_hashes: set[str] = set()

            for span in req.images:
                if span.end_pos <= req.prefix_hit_tokens:
                    continue
                if span.mm_hash in seen_hashes:
                    continue
                if self._ec_check_hit(req.req_id, span.mm_hash):
                    seen_hashes.add(span.mm_hash)
                    continue

                if not span.has_raw_media:
                    meta_fail = True
                    blocked = True
                    break

                if not self._ec_can_allocate(
                    span.num_embeds,
                    scheduled_embeds,
                    remaining_compute_budget,
                    pending_evictions,
                ):
                    blocked = True
                    break
                seen_hashes.add(span.mm_hash)
                scheduled_embeds += span.num_embeds
                if remaining_compute_budget is not None:
                    remaining_compute_budget -= span.num_embeds
                to_encode.append(span)

            if blocked:
                self._rollback_step_attempt(
                    req.req_id,
                    pending_evictions,
                    saved_freeable_order,
                    restored_evictions,
                )
                if remaining_compute_budget is not None:
                    remaining_compute_budget += scheduled_embeds
                if meta_fail:
                    metadata_missing.append(req.req_id)
                else:
                    skipped_partial.append(req.req_id)
                continue

            uncached_tokens = req.total_tokens - req.prefix_hit_tokens
            needed_blocks = (uncached_tokens + self.block_size - 1) // self.block_size
            if needed_blocks > self.kv_free_blocks:
                self._rollback_step_attempt(
                    req.req_id,
                    pending_evictions,
                    saved_freeable_order,
                    restored_evictions,
                )
                if remaining_compute_budget is not None:
                    remaining_compute_budget += scheduled_embeds
                failed_kv_oom.append(req.req_id)
                continue

            self.kv_free_blocks -= needed_blocks
            self.kv_allocated_blocks[req.req_id] = needed_blocks
            committed_evictions.extend(mm_hash for mm_hash, _ in pending_evictions)
            for span in to_encode:
                self.ec_cached.setdefault(span.mm_hash, set()).add(req.req_id)
                self.ec_embeds_by_hash[span.mm_hash] = span.num_embeds
                self.ec_free_slots -= span.num_embeds
                self.ec_freeable_slots -= span.num_embeds
            admitted.append(req.req_id)

        return DualCacheStepReport(
            admitted_req_ids=tuple(admitted),
            skipped_partial_hit_req_ids=tuple(skipped_partial),
            failed_kv_oom_req_ids=tuple(failed_kv_oom),
            metadata_missing_req_ids=tuple(metadata_missing),
            ec_evicted_hashes=tuple(committed_evictions),
            ec_restored_hashes=tuple(restored_evictions),
            ec_free_slots=self.ec_free_slots,
            ec_freeable_queue=tuple(self.ec_freeable.keys()),
            kv_free_blocks=self.kv_free_blocks,
        )


class ECCPUAdmissionPool:
    """Simulate vLLM ECCPUScheduler capacity waiters and KV-blocked reclamation."""

    def __init__(self, total_blocks: int) -> None:
        self.total_blocks = _check_positive_int(total_blocks, "total_blocks")
        self.reserved_by_key: dict[str, int] = {}
        self.claims: dict[str, set[str]] = {}
        self._running_owners: set[str] = set()
        self.kv_blocked: set[str] = set()
        self._waiter_seq = count(1)
        self._waiters: OrderedDict[str, tuple[int, str, bool]] = OrderedDict()
        self._eligible: OrderedDict[str, tuple[int, str, bool]] | None = None
        self._restored: list[tuple[int, str]] = []

    @property
    def free_blocks(self) -> int:
        return self.total_blocks - sum(self.reserved_by_key.values())

    def set_waiting_kv_lookup_blocked(self, req_id: str, blocked: bool) -> None:
        _check_non_empty_str(req_id, "req_id")
        if blocked:
            self.kv_blocked.add(req_id)
        elif req_id in self.kv_blocked:
            self.kv_blocked.remove(req_id)
            item = self._waiters.get(req_id)
            if (
                item is not None
                and self._eligible is not None
                and req_id not in self._eligible
            ):
                heapq.heappush(self._restored, (item[0], req_id))

    def _first_eligible_waiter(self) -> str | None:
        while self._restored:
            order, rid = self._restored[0]
            item = self._waiters.get(rid)
            if item is None or item[0] != order or rid in self.kv_blocked:
                heapq.heappop(self._restored)
            else:
                break
        waiters = self._waiters if self._eligible is None else self._eligible
        while waiters:
            rid, (order, _, running) = next(iter(waiters.items()))
            if self._restored and self._restored[0][0] < order:
                return self._restored[0][1]
            if running or rid not in self.kv_blocked:
                return rid
            if self._eligible is None:
                self._eligible = waiters.copy()
                waiters = self._eligible
            waiters.popitem(last=False)
        return self._restored[0][1] if self._restored else None

    def first_eligible_waiter(self) -> str | None:
        return self._first_eligible_waiter()

    def _enqueue_waiter(self, req_id: str, *, running: bool) -> None:
        if req_id in self._waiters and not running:
            return
        seq = next(self._waiter_seq)
        order = -seq if running else seq
        item = (order, req_id, running)
        self._waiters[req_id] = item
        if self._eligible is not None:
            self._eligible[req_id] = item
        if running:
            self._waiters.move_to_end(req_id, last=False)
            if self._eligible is not None:
                self._eligible.move_to_end(req_id, last=False)

    def _remove_waiter(self, req_id: str) -> None:
        self._waiters.pop(req_id, None)
        if self._eligible is not None:
            self._eligible.pop(req_id, None)

    def _additional_blocks_needed(
        self, req_id: str, required_blocks: dict[str, int]
    ) -> int:
        existing_claims = self.claims.get(req_id, set())
        dropped_freed = sum(
            self.reserved_by_key[key]
            for key in existing_claims.difference(required_blocks)
            if not any(
                other_id != req_id and key in keys
                for other_id, keys in self.claims.items()
            )
        )
        new_needed = sum(
            blocks
            for key, blocks in required_blocks.items()
            if key not in self.reserved_by_key
        )
        return new_needed - dropped_freed

    def _reclaimable_victims(self, req_id: str, *, only_blocked: bool) -> list[str]:
        return [
            rid
            for rid, keys in self.claims.items()
            if rid != req_id
            and rid not in self._running_owners
            and keys
            and (not only_blocked or rid in self.kv_blocked)
        ]

    def _reclaim_waiting_admissions(
        self,
        req_id: str,
        required_blocks: dict[str, int],
        *,
        only_blocked: bool,
    ) -> bool:
        victims = self._reclaimable_victims(req_id, only_blocked=only_blocked)
        if not victims:
            return False

        needed = self._additional_blocks_needed(req_id, required_blocks)
        if needed <= self.free_blocks:
            return True

        # Pre-check feasibility across all eligible victims before mutating state
        # so failed reclamation leaves existing reservations untouched.
        victim_set = set(victims)
        reclaimable_keys = {
            key
            for v in victims
            for key in self.claims[v]
            if key not in required_blocks
            and not any(
                owner != req_id and owner not in victim_set and key in keys
                for owner, keys in self.claims.items()
            )
        }
        max_reclaimable = sum(self.reserved_by_key[key] for key in reclaimable_keys)
        if self.free_blocks + max_reclaimable < needed:
            return False

        for victim_id in reversed(victims):
            self.release_admission(victim_id, leave_queue=True)
            self._enqueue_waiter(victim_id, running=False)
            if (
                self._additional_blocks_needed(req_id, required_blocks)
                <= self.free_blocks
            ):
                return True
        return False

    def reserve_admission(
        self, req_id: str, required_blocks: dict[str, int], *, running: bool = False
    ) -> bool:
        """Reserve CPU EC blocks; reclaim eligible waiting owners if needed."""
        _check_non_empty_str(req_id, "req_id")
        if not isinstance(running, bool):
            raise ValueError("running must be a bool")
        for key, blk in required_blocks.items():
            _check_non_empty_str(key, "key")
            _check_positive_int(blk, f"required_blocks[{key}]")
            if key in self.reserved_by_key and self.reserved_by_key[key] != blk:
                raise ValueError(
                    f"block count mismatch for key {key!r}: "
                    f"existing={self.reserved_by_key[key]} vs requested={blk}"
                )

        if not required_blocks:
            self.release_admission(req_id)
            return True

        if sum(required_blocks.values()) > self.total_blocks:
            self.release_admission(req_id, leave_queue=True)
            return False

        existing_claims = self.claims.get(req_id, set())
        extra_keys = {
            k: b for k, b in required_blocks.items() if k not in existing_claims
        }
        can_claim = (
            bool(existing_claims)
            or running
            or not extra_keys
            or self._first_eligible_waiter() in (None, req_id)
        )
        needed = self._additional_blocks_needed(req_id, required_blocks)
        reserved = can_claim and needed <= self.free_blocks
        if not reserved and can_claim:
            if running:
                reserved = self._reclaim_waiting_admissions(
                    req_id, required_blocks, only_blocked=False
                )
            elif self.kv_blocked:
                reserved = self._reclaim_waiting_admissions(
                    req_id, required_blocks, only_blocked=True
                )

        if reserved:
            claims = self.claims.setdefault(req_id, set())
            for key in list(claims.difference(required_blocks)):
                claims.remove(key)
                if not any(key in other for other in self.claims.values()):
                    self.reserved_by_key.pop(key, None)
            for key, blk in required_blocks.items():
                self.reserved_by_key.setdefault(key, blk)
                claims.add(key)
            if running:
                self._running_owners.add(req_id)
            self._remove_waiter(req_id)
            return True

        self.release_admission(req_id, leave_queue=True)
        self._enqueue_waiter(req_id, running=running)
        return False

    def release_admission(self, req_id: str, *, leave_queue: bool = False) -> None:
        """Release all CPU EC block reservations held by req_id."""
        self._running_owners.discard(req_id)
        keys = self.claims.pop(req_id, set())
        for key in keys:
            if not any(key in other for other in self.claims.values()):
                self.reserved_by_key.pop(key, None)
        if not leave_queue:
            self._remove_waiter(req_id)


def _dispatch_spans_to_e(
    spans: Sequence[MMImageSpan],
    e_replicas: Sequence[ReplicaCacheView],
    encode_ms_per_image: float,
) -> tuple[dict[str, str], tuple[str, ...], float]:
    """Dispatch unique uncached image spans to best E replicas."""
    dispatched: dict[str, str] = {}
    ec_hits: list[str] = []
    miss_count = 0
    seen_hashes: set[str] = set()

    for span in spans:
        if span.mm_hash in seen_hashes:
            continue
        seen_hashes.add(span.mm_hash)
        best = min(
            e_replicas,
            key=lambda r: (
                0 if span.mm_hash in r.ec_resident_hashes else 1,
                r.queue_penalty_ms,
                r.replica_id,
            ),
        )
        dispatched[span.mm_hash] = best.replica_id
        if span.mm_hash in best.ec_resident_hashes:
            ec_hits.append(span.mm_hash)
        else:
            miss_count += 1
    return dispatched, tuple(ec_hits), miss_count * encode_ms_per_image


def route_multimodal_epd_request(
    request: DualCacheRequest,
    replicas: Sequence[ReplicaCacheView],
    *,
    encode_ms_per_image: float = 35.0,
    strategy: Literal["naive_e_first", "joint_kv_first"] = "joint_kv_first",
) -> DualRouteDecision:
    """Compare naive E-first routing against KV-first + EC-aware joint routing."""
    _check_finite_positive(encode_ms_per_image, "encode_ms_per_image")
    if strategy not in ("naive_e_first", "joint_kv_first"):
        raise ValueError(f"unsupported routing strategy: {strategy!r}")

    pd_replicas = [r for r in replicas if r.role == "PD"]
    e_replicas = [r for r in replicas if r.role == "E"]
    if not pd_replicas or not e_replicas:
        raise ValueError("replicas must include at least one PD and one E replica")

    if strategy == "naive_e_first":
        dispatched, ec_hits, encode_ms = _dispatch_spans_to_e(
            request.images, e_replicas, encode_ms_per_image
        )
        best_pd = min(
            pd_replicas,
            key=lambda r: (-r.kv_prefix_hit_tokens, r.queue_penalty_ms, r.replica_id),
        )
        return DualRouteDecision(
            strategy=strategy,
            selected_pd_replica=best_pd.replica_id,
            covered_by_kv_hashes=(),
            dispatched_to_e=dispatched,
            ec_cache_hit_hashes=ec_hits,
            estimated_encode_ms=encode_ms,
        )

    best_pd = min(
        pd_replicas,
        key=lambda r: (
            -(r.kv_prefix_hit_tokens - r.queue_penalty_ms),
            -r.kv_prefix_hit_tokens,
            r.replica_id,
        ),
    )
    kv_covered: list[str] = []
    uncovered_spans: list[MMImageSpan] = []
    seen_kv_covered: set[str] = set()
    for span in request.images:
        if span.end_pos <= best_pd.kv_prefix_hit_tokens:
            if span.mm_hash not in seen_kv_covered:
                seen_kv_covered.add(span.mm_hash)
                kv_covered.append(span.mm_hash)
        else:
            uncovered_spans.append(span)

    dispatched, ec_hits, encode_ms = _dispatch_spans_to_e(
        uncovered_spans, e_replicas, encode_ms_per_image
    )
    return DualRouteDecision(
        strategy=strategy,
        selected_pd_replica=best_pd.replica_id,
        covered_by_kv_hashes=tuple(kv_covered),
        dispatched_to_e=dispatched,
        ec_cache_hit_hashes=ec_hits,
        estimated_encode_ms=encode_ms,
    )
