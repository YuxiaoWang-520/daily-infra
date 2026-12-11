"""Complete reference solutions for Section 14.01 VLM inference pipeline & EPD."""

from __future__ import annotations

import hashlib
import heapq
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class PlaceholderSpec:
    """Placeholder span and optional boolean embedding mask for one MM item."""

    mm_hash: str
    offset: int
    length: int
    is_embed: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not self.mm_hash:
            raise ValueError("mm_hash must be non-empty")
        if self.offset < 0 or self.length <= 0:
            raise ValueError("offset must be >= 0 and length must be positive")
        if self.is_embed is not None and (
            self.is_embed.dtype != torch.bool or self.is_embed.shape != (self.length,)
        ):
            raise ValueError(
                "is_embed must be a 1D bool tensor matching placeholder length"
            )

    def get_num_embeds(self) -> int:
        """Return total number of embeddings expected for this item."""
        if self.is_embed is None:
            return self.length
        return int(self.is_embed.sum().item())

    def get_embeds_indices_in_range(
        self, start_idx: int, end_idx: int
    ) -> tuple[int, int]:
        """Return [embeds_start, embeds_end) for prompt [start_idx, end_idx)."""
        if start_idx < 0 or end_idx > self.length or start_idx > end_idx:
            raise ValueError(
                f"Invalid slice [{start_idx}, {end_idx}) for length={self.length}"
            )
        if self.is_embed is None:
            return start_idx, end_idx
        embeds_start = int(self.is_embed[:start_idx].sum().item())
        embeds_end = embeds_start + int(self.is_embed[start_idx:end_idx].sum().item())
        return embeds_start, embeds_end


def _validate_sorted_placeholders(
    placeholders: Sequence[PlaceholderSpec], total_tokens: int | None = None
) -> None:
    prev_end = 0
    for ph in placeholders:
        if ph.offset < prev_end:
            raise ValueError("placeholders must be sorted and non-overlapping")
        if total_tokens is not None and ph.offset + ph.length > total_tokens:
            raise ValueError(
                f"Placeholder [{ph.offset}, {ph.offset + ph.length}) exceeds "
                f"prompt length {total_tokens}"
            )
        prev_end = ph.offset + ph.length


@dataclass(frozen=True)
class ScheduledRequestInput:
    """One request's multimodal placeholders and token cursor for scheduling."""

    request_id: str
    num_tokens: int
    num_computed_tokens: int
    placeholders: tuple[PlaceholderSpec, ...]

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        if not (0 <= self.num_computed_tokens <= self.num_tokens):
            raise ValueError("num_computed_tokens must satisfy 0 <= c <= num_tokens")
        _validate_sorted_placeholders(self.placeholders, self.num_tokens)


@dataclass(frozen=True)
class EncoderScheduleDecision:
    """Result of planning encoder inputs within a single scheduler step."""

    scheduled_input_ids: tuple[int, ...]
    cache_hit_input_ids: tuple[int, ...]
    scheduled_new_tokens: int
    remaining_encoder_budget: int


@dataclass(frozen=True)
class ServingNodeConfig:
    """Hardware and memory parameters for comparing Colocated vs EPD serving."""

    total_hbm_gib: float
    mme_weights_gib: float
    llm_weights_gib: float
    vit_peak_act_gib: float
    kv_bytes_per_token: int
    vit_tflops: float
    prefill_tflops: float
    decode_step_ms: float
    ec_transfer_gbps: float
    embed_dim: int
    embed_dtype_bytes: int = 2

    def __post_init__(self) -> None:
        float_fields = (
            self.total_hbm_gib,
            self.mme_weights_gib,
            self.llm_weights_gib,
            self.vit_peak_act_gib,
            self.vit_tflops,
            self.prefill_tflops,
            self.decode_step_ms,
            self.ec_transfer_gbps,
        )
        if not all(math.isfinite(val) for val in float_fields):
            raise ValueError("All float hardware metrics must be finite")
        non_neg = (
            self.mme_weights_gib,
            self.llm_weights_gib,
            self.vit_peak_act_gib,
            self.decode_step_ms,
        )
        if any(val < 0 for val in non_neg):
            raise ValueError("Weights, activation, and decode_step_ms must be >= 0")
        if self.vit_tflops <= 0 or self.prefill_tflops <= 0:
            raise ValueError("vit_tflops and prefill_tflops must be positive")
        if self.total_hbm_gib <= self.llm_weights_gib + self.mme_weights_gib:
            raise ValueError("total_hbm_gib must exceed combined model weights")
        if (
            self.kv_bytes_per_token <= 0
            or self.embed_dim <= 0
            or self.embed_dtype_bytes <= 0
        ):
            raise ValueError("kv_bytes_per_token, embed_dim, dtype bytes must be > 0")
        if self.ec_transfer_gbps <= 0:
            raise ValueError("ec_transfer_gbps must be positive")


@dataclass(frozen=True)
class MixedRequestSpec:
    """One multimodal or text-only request in a mixed inference workload."""

    request_id: str
    arrival_ms: float
    text_tokens: int
    image_tokens_list: tuple[int, ...]
    vit_gflops_per_image: float
    prefill_gflops: float

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if not (
            math.isfinite(self.arrival_ms)
            and math.isfinite(self.vit_gflops_per_image)
            and math.isfinite(self.prefill_gflops)
        ):
            raise ValueError("Workload floats must be finite")
        if self.arrival_ms < 0 or self.text_tokens <= 0:
            raise ValueError("arrival_ms must be >= 0 and text_tokens > 0")
        if self.vit_gflops_per_image < 0 or self.prefill_gflops < 0:
            raise ValueError("FLOPs estimates must be non-negative")
        if any(tok <= 0 for tok in self.image_tokens_list):
            raise ValueError("Each image token count must be positive")


@dataclass(frozen=True)
class ModeComparisonResult:
    """Memory, latency, and throughput summary for one serving topology."""

    mode_name: str
    prefill_kv_capacity_gib: float
    prefill_kv_tokens: int
    mean_ttft_ms: float
    p99_ttft_ms: float
    max_decode_itl_ms: float
    total_makespan_ms: float


def _round_to_factor(value: int, factor: int) -> int:
    return max(factor, round(value / factor) * factor)


def _clamp_down_to_max_pixels(
    h_bar: int, w_bar: int, factor: int, max_pixels: int
) -> tuple[int, int]:
    beta = math.sqrt((h_bar * w_bar) / max_pixels)
    h_scaled = max(factor, math.floor(h_bar / beta / factor) * factor)
    w_scaled = max(factor, math.floor(w_bar / beta / factor) * factor)
    if h_scaled * w_scaled > max_pixels:
        if h_scaled >= w_scaled:
            h_scaled = max(factor, (max_pixels // w_scaled // factor) * factor)
        else:
            w_scaled = max(factor, (max_pixels // h_scaled // factor) * factor)
    return h_scaled, w_scaled


def compute_dynamic_grid_and_tokens(
    height: int,
    width: int,
    *,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> tuple[int, int, int]:
    """Compute Qwen2-VL dynamic (grid_h, grid_w, merged_tokens)."""
    if height <= 0 or width <= 0:
        raise ValueError("Image height and width must be positive")
    if patch_size <= 0 or spatial_merge_size <= 0:
        raise ValueError("patch_size and spatial_merge_size must be positive")
    factor = patch_size * spatial_merge_size
    if min_pixels <= 0 or max_pixels < factor * factor or max_pixels < min_pixels:
        raise ValueError("Invalid pixel area bounds for patch/merge factor")

    h_bar = _round_to_factor(height, factor)
    w_bar = _round_to_factor(width, factor)

    if h_bar * w_bar > max_pixels:
        h_bar, w_bar = _clamp_down_to_max_pixels(h_bar, w_bar, factor, max_pixels)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h_bar * w_bar))
        h_bar = math.ceil(h_bar * beta / factor) * factor
        w_bar = math.ceil(w_bar * beta / factor) * factor

    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    merged_tokens = (grid_h // spatial_merge_size) * (grid_w // spatial_merge_size)
    return grid_h, grid_w, merged_tokens


def _reorder_single_grid(
    grid: torch.Tensor,
    spatial_merge_size: int,
    expected_dim: int,
    expected_dtype: torch.dtype,
    expected_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if grid.ndim != 3:
        raise ValueError("Each patch grid must have shape (grid_h, grid_w, dim)")
    grid_h, grid_w, dim = grid.shape
    if grid_h <= 0 or grid_w <= 0 or dim <= 0:
        raise ValueError("Patch grid dimensions must be non-zero")
    if dim != expected_dim or grid.dtype != expected_dtype:
        raise ValueError("All patch grids must share hidden_dim and dtype")
    if grid.device != expected_device:
        raise ValueError("All patch grids must reside on the same device")
    if grid.is_floating_point() and not torch.isfinite(grid).all():
        raise ValueError("Patch grid contains non-finite values")
    if grid_h % spatial_merge_size != 0 or grid_w % spatial_merge_size != 0:
        raise ValueError(
            f"Grid ({grid_h}, {grid_w}) not divisible by merge={spatial_merge_size}"
        )

    merge_h = grid_h // spatial_merge_size
    merge_w = grid_w // spatial_merge_size
    reordered = (
        grid.reshape(merge_h, spatial_merge_size, merge_w, spatial_merge_size, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(grid_h * grid_w, dim)
    )
    h_ids = (
        torch.arange(grid_h, dtype=torch.int64, device=grid.device)
        .unsqueeze(1)
        .expand(grid_h, grid_w)
    )
    w_ids = (
        torch.arange(grid_w, dtype=torch.int64, device=grid.device)
        .unsqueeze(0)
        .expand(grid_h, grid_w)
    )
    pos_ids = torch.stack(
        (
            h_ids.reshape(merge_h, spatial_merge_size, merge_w, spatial_merge_size)
            .permute(0, 2, 1, 3)
            .flatten(),
            w_ids.reshape(merge_h, spatial_merge_size, merge_w, spatial_merge_size)
            .permute(0, 2, 1, 3)
            .flatten(),
        ),
        dim=-1,
    )
    return reordered, pos_ids


def pack_patches_and_build_cu_seqlens(
    patch_features_by_image: Sequence[torch.Tensor],
    *,
    spatial_merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-resolution patch grids into 2x2 order and cu_seqlens."""
    if not patch_features_by_image:
        raise ValueError("patch_features_by_image must be non-empty")
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    first = patch_features_by_image[0]
    if first.ndim != 3:
        raise ValueError("Each patch grid must have shape (grid_h, grid_w, dim)")

    packed_parts: list[torch.Tensor] = []
    pos_parts: list[torch.Tensor] = []
    cu_seqlens = [0]

    for grid in patch_features_by_image:
        reordered, pos_ids = _reorder_single_grid(
            grid, spatial_merge_size, first.shape[2], first.dtype, first.device
        )
        packed_parts.append(reordered)
        pos_parts.append(pos_ids)
        cu_seqlens.append(cu_seqlens[-1] + reordered.shape[0])

    return (
        torch.cat(packed_parts, dim=0).contiguous(),
        torch.cat(pos_parts, dim=0),
        torch.tensor(cu_seqlens, dtype=torch.int32, device=first.device),
    )


def _validate_chunk_inputs(
    prompt_token_ids: torch.Tensor,
    placeholders: Sequence[PlaceholderSpec],
    text_embed_weight: torch.Tensor,
    chunk_range: tuple[int, int],
) -> tuple[int, int]:
    if prompt_token_ids.ndim != 1 or prompt_token_ids.is_floating_point():
        raise ValueError("prompt_token_ids must be a 1D integer tensor")
    if text_embed_weight.ndim != 2 or not torch.isfinite(text_embed_weight).all():
        raise ValueError("text_embed_weight must be a finite 2D tensor")
    vocab_size = text_embed_weight.shape[0]
    if prompt_token_ids.numel() > 0 and (
        int(prompt_token_ids.min().item()) < 0
        or int(prompt_token_ids.max().item()) >= vocab_size
    ):
        raise ValueError("prompt_token_ids contains out-of-range token index")
    chunk_start, chunk_end = chunk_range
    if (
        chunk_start < 0
        or chunk_end > prompt_token_ids.shape[0]
        or chunk_start >= chunk_end
    ):
        raise ValueError(f"Invalid chunk range [{chunk_start}, {chunk_end})")
    _validate_sorted_placeholders(placeholders, prompt_token_ids.shape[0])
    return chunk_start, chunk_end


def _splice_single_placeholder(
    ph: PlaceholderSpec,
    encoder_cache: Mapping[str, torch.Tensor],
    inputs_embeds: torch.Tensor,
    is_mm_embed: torch.Tensor,
    chunk_range: tuple[int, int],
) -> None:
    chunk_start, chunk_end = chunk_range
    start_rel = max(0, chunk_start - ph.offset)
    end_rel = min(ph.length, chunk_end - ph.offset)
    emb_start, emb_end = ph.get_embeds_indices_in_range(start_rel, end_rel)
    if emb_start == emb_end:
        return

    cached_emb = encoder_cache.get(ph.mm_hash)
    if cached_emb is None:
        raise KeyError(f"Missing encoder output for mm_hash={ph.mm_hash!r}")
    expected_rows = ph.get_num_embeds()
    if cached_emb.ndim != 2 or cached_emb.shape[0] != expected_rows:
        raise ValueError(
            f"Cached embed shape {tuple(cached_emb.shape)} != ({expected_rows}, D)"
        )
    if cached_emb.shape[1] != inputs_embeds.shape[1]:
        raise ValueError("Cached embed hidden_size mismatch with text_embed_weight")
    if not torch.isfinite(cached_emb).all():
        raise ValueError("Cached encoder embedding contains non-finite values")

    dst_start = ph.offset + start_rel - chunk_start
    dst_end = ph.offset + end_rel - chunk_start
    emb_slice = cached_emb[emb_start:emb_end].to(
        device=inputs_embeds.device, dtype=inputs_embeds.dtype
    )
    if ph.is_embed is None:
        inputs_embeds[dst_start:dst_end] = emb_slice
        is_mm_embed[dst_start:dst_end] = True
        return

    mask_slice = ph.is_embed[start_rel:end_rel].to(device=inputs_embeds.device)
    local_positions = torch.nonzero(mask_slice, as_tuple=False).flatten()
    inputs_embeds[dst_start + local_positions] = emb_slice
    is_mm_embed[dst_start:dst_end] |= mask_slice


def gather_chunked_mm_embeddings(
    prompt_token_ids: torch.Tensor,
    placeholders: Sequence[PlaceholderSpec],
    encoder_cache: Mapping[str, torch.Tensor],
    text_embed_weight: torch.Tensor,
    chunk_range: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splice multimodal embeddings into Prefill slice [chunk_start, chunk_end)."""
    chunk_start, chunk_end = _validate_chunk_inputs(
        prompt_token_ids, placeholders, text_embed_weight, chunk_range
    )
    chunk_tokens = prompt_token_ids[chunk_start:chunk_end].to(text_embed_weight.device)
    inputs_embeds = text_embed_weight[chunk_tokens].clone()
    is_mm_embed = torch.zeros(
        chunk_end - chunk_start, dtype=torch.bool, device=inputs_embeds.device
    )

    for ph in placeholders:
        if ph.offset >= chunk_end:
            break
        if ph.offset + ph.length <= chunk_start:
            continue
        _splice_single_placeholder(
            ph, encoder_cache, inputs_embeds, is_mm_embed, chunk_range
        )
    return inputs_embeds, is_mm_embed


def compute_mm_prefix_block_hashes(
    token_ids: Sequence[int],
    placeholders: Sequence[PlaceholderSpec],
    block_size: int,
) -> list[str]:
    """Compute prefix-cache block hashes mixed with ('mm', mm_hash, rel_offset)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    sorted_phs = sorted(placeholders, key=lambda p: p.offset)
    _validate_sorted_placeholders(sorted_phs, len(token_ids))
    num_full_blocks = len(token_ids) // block_size
    parent_hash = "GENESIS"
    hashes: list[str] = []

    for blk_idx in range(num_full_blocks):
        blk_start = blk_idx * block_size
        blk_end = blk_start + block_size
        mm_keys = [
            ("mm", ph.mm_hash, ph.offset - blk_start)
            for ph in sorted_phs
            if ph.offset < blk_end and ph.offset + ph.length > blk_start
        ]
        payload = (
            f"{parent_hash}|{tuple(token_ids[blk_start:blk_end])}|{tuple(mm_keys)}"
        )
        parent_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        hashes.append(parent_hash)
    return hashes


def _validate_input_id(req: ScheduledRequestInput, input_id: int) -> PlaceholderSpec:
    if not (0 <= input_id < len(req.placeholders)):
        raise IndexError(
            f"input_id={input_id} out of range for request {req.request_id}"
        )
    return req.placeholders[input_id]


@dataclass
class EncoderCacheSimulator:
    """Reference-counted GPU EncoderCache manager modeled on vLLM V1."""

    cache_size: int
    num_free_slots: int = field(init=False)
    num_freeable_slots: int = field(init=False)
    cached: dict[str, set[str]] = field(default_factory=dict, init=False)
    num_embeds_by_hash: dict[str, int] = field(default_factory=dict, init=False)
    request_cached_ids: dict[str, set[int]] = field(default_factory=dict, init=False)
    request_hash_refs: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )
    freeable: OrderedDict[str, int] = field(default_factory=OrderedDict, init=False)
    freed: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.cache_size <= 0:
            raise ValueError("cache_size must be positive")
        self.num_free_slots = self.cache_size
        self.num_freeable_slots = self.cache_size

    def _add_cached_input_id(self, req_id: str, input_id: int, mm_hash: str) -> None:
        cached_ids = self.request_cached_ids.setdefault(req_id, set())
        if input_id in cached_ids:
            return
        cached_ids.add(input_id)
        hash_refs = self.request_hash_refs.setdefault(req_id, {})
        hash_refs[mm_hash] = hash_refs.get(mm_hash, 0) + 1

    def check_and_update_cache(self, req: ScheduledRequestInput, input_id: int) -> bool:
        """Return True and pin entry if mm_hash is already cached."""
        ph = _validate_input_id(req, input_id)
        mm_hash = ph.mm_hash
        if mm_hash not in self.cached:
            return False
        expected = self.num_embeds_by_hash[mm_hash]
        if ph.get_num_embeds() != expected:
            raise ValueError(f"Embed count mismatch on cache hit for {mm_hash!r}")
        if not self.cached[mm_hash]:
            num_embeds = self.freeable.pop(mm_hash)
            self.num_freeable_slots -= num_embeds
        self.cached[mm_hash].add(req.request_id)
        self._add_cached_input_id(req.request_id, input_id, mm_hash)
        return True

    def can_allocate(
        self,
        req: ScheduledRequestInput,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
    ) -> bool:
        """Evict unreferenced entries FIFO if needed and report whether input fits."""
        if encoder_compute_budget < 0 or num_embeds_to_schedule < 0:
            raise ValueError("Budgets and scheduled embed counts must be non-negative")
        num_embeds = _validate_input_id(req, input_id).get_num_embeds()
        if num_embeds > encoder_compute_budget:
            return False
        total_needed = num_embeds + num_embeds_to_schedule
        if total_needed <= self.num_free_slots:
            return True
        if total_needed > self.num_freeable_slots:
            return False
        while total_needed > self.num_free_slots:
            victim_hash, victim_embeds = self.freeable.popitem(last=False)
            del self.cached[victim_hash]
            del self.num_embeds_by_hash[victim_hash]
            self.num_free_slots += victim_embeds
            self.freed.append(victim_hash)
        return True

    def allocate(self, req: ScheduledRequestInput, input_id: int) -> None:
        """Reserve cache slots for a newly scheduled multimodal input."""
        ph = _validate_input_id(req, input_id)
        mm_hash = ph.mm_hash
        if mm_hash in self.cached:
            raise RuntimeError(
                f"mm_hash={mm_hash!r} already cached; use check_and_update_cache"
            )
        num_embeds = ph.get_num_embeds()
        if self.num_free_slots < num_embeds or self.num_freeable_slots < num_embeds:
            raise RuntimeError("Insufficient encoder cache slots at allocate()")

        self.cached[mm_hash] = {req.request_id}
        self.num_embeds_by_hash[mm_hash] = num_embeds
        self._add_cached_input_id(req.request_id, input_id, mm_hash)
        self.num_free_slots -= num_embeds
        self.num_freeable_slots -= num_embeds

    def free_encoder_input(self, req: ScheduledRequestInput, input_id: int) -> None:
        """Release one input_id reference; move hash to freeable only on last ref."""
        ph = _validate_input_id(req, input_id)
        req_id = req.request_id
        mm_hash = ph.mm_hash
        cached_ids = self.request_cached_ids.get(req_id)
        if cached_ids is not None and input_id in cached_ids:
            cached_ids.remove(input_id)
            hash_refs = self.request_hash_refs[req_id]
            hash_refs[mm_hash] -= 1
            if hash_refs[mm_hash] == 0:
                del hash_refs[mm_hash]
            if not cached_ids:
                del self.request_cached_ids[req_id]
                del self.request_hash_refs[req_id]

        if not self.cached.get(mm_hash) or mm_hash in self.request_hash_refs.get(
            req_id, ()
        ):
            return
        self.cached[mm_hash].discard(req_id)
        if not self.cached[mm_hash]:
            num_embeds = self.num_embeds_by_hash[mm_hash]
            self.freeable[mm_hash] = num_embeds
            self.num_freeable_slots += num_embeds

    def free(self, req: ScheduledRequestInput) -> None:
        """Release all encoder cache references held by req."""
        for input_id in list(self.request_cached_ids.get(req.request_id, ())):
            self.free_encoder_input(req, input_id)


@dataclass
class _ScheduleLoopState:
    num_new_tokens: int
    encoder_compute_budget: int
    num_embeds_to_schedule: int = 0
    scheduled_ids: list[int] = field(default_factory=list)
    duplicate_ids: list[int] = field(default_factory=list)
    cache_hit_ids: list[int] = field(default_factory=list)
    seen_hashes: dict[str, int] = field(default_factory=dict)


def _plan_single_placeholder(
    cache_mgr: EncoderCacheSimulator,
    req: ScheduledRequestInput,
    idx: int,
    state: _ScheduleLoopState,
    *,
    disable_chunked_mm_input: bool,
) -> bool:
    ph = req.placeholders[idx]
    num_computed = req.num_computed_tokens
    if disable_chunked_mm_input and (num_computed + state.num_new_tokens) < (
        ph.offset + ph.length
    ):
        state.num_new_tokens = max(0, ph.offset - num_computed)
        return False

    num_embeds = ph.get_num_embeds()
    if ph.mm_hash in state.seen_hashes:
        if state.seen_hashes[ph.mm_hash] != num_embeds:
            raise ValueError(f"Embed count mismatch in step for {ph.mm_hash!r}")
        state.duplicate_ids.append(idx)
        state.cache_hit_ids.append(idx)
        return True
    if cache_mgr.check_and_update_cache(req, idx):
        state.cache_hit_ids.append(idx)
        return True
    if not cache_mgr.can_allocate(
        req, idx, state.encoder_compute_budget, state.num_embeds_to_schedule
    ):
        state.num_new_tokens = max(0, ph.offset - num_computed)
        return False

    state.num_embeds_to_schedule += num_embeds
    state.encoder_compute_budget -= num_embeds
    state.seen_hashes[ph.mm_hash] = num_embeds
    state.scheduled_ids.append(idx)
    return True


def schedule_step_with_encoder_budget(
    cache_mgr: EncoderCacheSimulator,
    req: ScheduledRequestInput,
    requested_new_tokens: int,
    encoder_compute_budget: int,
    *,
    disable_chunked_mm_input: bool = True,
) -> EncoderScheduleDecision:
    """Plan encoder inputs overlapping [num_computed_tokens, +new_tokens)."""
    if encoder_compute_budget < 0:
        raise ValueError("encoder_compute_budget must be non-negative")
    if requested_new_tokens <= 0:
        return EncoderScheduleDecision((), (), 0, encoder_compute_budget)

    num_computed = req.num_computed_tokens
    num_new_tokens = min(requested_new_tokens, req.num_tokens - num_computed)
    if num_new_tokens <= 0:
        return EncoderScheduleDecision((), (), 0, encoder_compute_budget)

    window_end = num_computed + num_new_tokens
    state = _ScheduleLoopState(num_new_tokens, encoder_compute_budget)

    for idx, ph in enumerate(req.placeholders):
        if ph.offset + ph.length <= num_computed:
            continue
        if ph.offset >= window_end:
            break
        if not _plan_single_placeholder(
            cache_mgr,
            req,
            idx,
            state,
            disable_chunked_mm_input=disable_chunked_mm_input,
        ):
            break

    for idx in state.scheduled_ids:
        cache_mgr.allocate(req, idx)
    for idx in state.duplicate_ids:
        cache_mgr.check_and_update_cache(req, idx)

    return EncoderScheduleDecision(
        scheduled_input_ids=tuple(state.scheduled_ids),
        cache_hit_input_ids=tuple(state.cache_hit_ids),
        scheduled_new_tokens=state.num_new_tokens,
        remaining_encoder_budget=state.encoder_compute_budget,
    )


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not (0.0 <= q <= 1.0):
        raise ValueError("Percentile q must lie in [0.0, 1.0]")
    if not sorted_values:
        return 0.0
    idx = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def _simulate_colocated(
    node_cfg: ServingNodeConfig,
    workload: Sequence[MixedRequestSpec],
) -> ModeComparisonResult:
    free_kv_gib = (
        node_cfg.total_hbm_gib
        - node_cfg.mme_weights_gib
        - node_cfg.llm_weights_gib
        - node_cfg.vit_peak_act_gib
    )
    if free_kv_gib <= 0:
        raise ValueError("Colocated node has non-positive KV Cache headroom")

    kv_tokens = int((free_kv_gib * (1024**3)) // node_cfg.kv_bytes_per_token)
    cursor_ms = 0.0
    ttfts: list[float] = []
    max_itl = node_cfg.decode_step_ms

    for req in sorted(workload, key=lambda r: r.arrival_ms):
        start_ms = max(cursor_ms, req.arrival_ms)
        vit_ms = (
            len(req.image_tokens_list) * req.vit_gflops_per_image
        ) / node_cfg.vit_tflops
        prefill_ms = req.prefill_gflops / node_cfg.prefill_tflops
        finish_ms = start_ms + vit_ms + prefill_ms
        ttfts.append(finish_ms - req.arrival_ms)
        max_itl = max(max_itl, node_cfg.decode_step_ms + vit_ms + prefill_ms)
        cursor_ms = finish_ms

    sorted_ttfts = sorted(ttfts)
    return ModeComparisonResult(
        mode_name="colocated_epd",
        prefill_kv_capacity_gib=round(free_kv_gib, 3),
        prefill_kv_tokens=kv_tokens,
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3),
        p99_ttft_ms=round(_percentile(sorted_ttfts, 0.99), 3),
        max_decode_itl_ms=round(max_itl, 3),
        total_makespan_ms=round(cursor_ms, 3),
    )


def _simulate_epd(
    node_cfg: ServingNodeConfig,
    workload: Sequence[MixedRequestSpec],
    num_encoder_workers: int,
) -> ModeComparisonResult:
    if num_encoder_workers <= 0:
        raise ValueError("num_encoder_workers must be positive")
    free_kv_gib = node_cfg.total_hbm_gib - node_cfg.llm_weights_gib
    kv_tokens = int((free_kv_gib * (1024**3)) // node_cfg.kv_bytes_per_token)

    worker_free_ms = [0.0] * num_encoder_workers
    heapq.heapify(worker_free_ms)
    prefill_free_ms = 0.0
    ttfts: list[float] = []

    for req in sorted(workload, key=lambda r: r.arrival_ms):
        ready_for_prefill_ms = req.arrival_ms
        single_img_vit_ms = req.vit_gflops_per_image / node_cfg.vit_tflops
        for img_tokens in req.image_tokens_list:
            earliest_worker_ms = heapq.heappop(worker_free_ms)
            enc_done = max(req.arrival_ms, earliest_worker_ms) + single_img_vit_ms
            heapq.heappush(worker_free_ms, enc_done)
            payload_bits = (
                img_tokens * node_cfg.embed_dim * node_cfg.embed_dtype_bytes * 8
            )
            xfer_ms = payload_bits / (node_cfg.ec_transfer_gbps * 1e6)
            ready_for_prefill_ms = max(ready_for_prefill_ms, enc_done + xfer_ms)

        prefill_done = (
            max(prefill_free_ms, ready_for_prefill_ms)
            + req.prefill_gflops / node_cfg.prefill_tflops
        )
        prefill_free_ms = prefill_done
        ttfts.append(prefill_done - req.arrival_ms)

    sorted_ttfts = sorted(ttfts)
    return ModeComparisonResult(
        mode_name=f"disaggregated_epd_irp_{num_encoder_workers}w",
        prefill_kv_capacity_gib=round(free_kv_gib, 3),
        prefill_kv_tokens=kv_tokens,
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3),
        p99_ttft_ms=round(_percentile(sorted_ttfts, 0.99), 3),
        max_decode_itl_ms=round(node_cfg.decode_step_ms, 3),
        total_makespan_ms=round(prefill_free_ms, 3),
    )


def simulate_colocated_vs_epd(
    node_cfg: ServingNodeConfig,
    workload: Sequence[MixedRequestSpec],
    *,
    num_encoder_workers: int = 1,
) -> dict[str, ModeComparisonResult]:
    """Compare Colocated E+PD vs Disaggregated EPD (with optional IRP workers)."""
    if not workload:
        raise ValueError("workload must be non-empty")
    return {
        "colocated": _simulate_colocated(node_cfg, workload),
        "epd": _simulate_epd(
            node_cfg, workload, num_encoder_workers=num_encoder_workers
        ),
    }
