"""Starter skeletons for Section 14.01 VLM inference pipeline & EPD exercises."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class PlaceholderSpec:
    """Placeholder span and optional mask for one multimodal item in a prompt."""

    mm_hash: str
    offset: int
    length: int
    is_embed: torch.Tensor | None = None

    def get_num_embeds(self) -> int:
        """Return total number of embeddings expected for this item."""
        raise NotImplementedError

    def get_embeds_indices_in_range(
        self, start_idx: int, end_idx: int
    ) -> tuple[int, int]:
        """Return [embeds_start, embeds_end) for prompt [start_idx, end_idx)."""
        raise NotImplementedError


@dataclass(frozen=True)
class ScheduledRequestInput:
    """One request's multimodal placeholders and token cursor for scheduling."""

    request_id: str
    num_tokens: int
    num_computed_tokens: int
    placeholders: tuple[PlaceholderSpec, ...]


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


@dataclass(frozen=True)
class MixedRequestSpec:
    """One multimodal or text-only request in a mixed inference workload."""

    request_id: str
    arrival_ms: float
    text_tokens: int
    image_tokens_list: tuple[int, ...]
    vit_gflops_per_image: float
    prefill_gflops: float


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
    raise NotImplementedError


def pack_patches_and_build_cu_seqlens(
    patch_features_by_image: Sequence[torch.Tensor],
    *,
    spatial_merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-resolution patch grids into 2x2 order and cu_seqlens."""
    raise NotImplementedError


def gather_chunked_mm_embeddings(
    prompt_token_ids: torch.Tensor,
    placeholders: Sequence[PlaceholderSpec],
    encoder_cache: Mapping[str, torch.Tensor],
    text_embed_weight: torch.Tensor,
    chunk_range: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splice multimodal embeddings into Prefill slice [chunk_start, chunk_end)."""
    raise NotImplementedError


def compute_mm_prefix_block_hashes(
    token_ids: Sequence[int],
    placeholders: Sequence[PlaceholderSpec],
    block_size: int,
) -> list[str]:
    """Compute prefix-cache block hashes mixed with ('mm', mm_hash, rel_offset)."""
    raise NotImplementedError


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

    def check_and_update_cache(self, req: ScheduledRequestInput, input_id: int) -> bool:
        """Return True and pin entry if mm_hash is already cached."""
        raise NotImplementedError

    def can_allocate(
        self,
        req: ScheduledRequestInput,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
    ) -> bool:
        """Evict unreferenced entries FIFO if needed and report whether input fits."""
        raise NotImplementedError

    def allocate(self, req: ScheduledRequestInput, input_id: int) -> None:
        """Reserve cache slots for a newly scheduled multimodal input."""
        raise NotImplementedError

    def free_encoder_input(self, req: ScheduledRequestInput, input_id: int) -> None:
        """Release one input_id reference; move hash to freeable only on last ref."""
        raise NotImplementedError

    def free(self, req: ScheduledRequestInput) -> None:
        """Release all encoder cache references held by req."""
        raise NotImplementedError


def schedule_step_with_encoder_budget(
    cache_mgr: EncoderCacheSimulator,
    req: ScheduledRequestInput,
    requested_new_tokens: int,
    encoder_compute_budget: int,
    *,
    disable_chunked_mm_input: bool = True,
) -> EncoderScheduleDecision:
    """Plan encoder inputs overlapping [num_computed_tokens, +new_tokens)."""
    raise NotImplementedError


def simulate_colocated_vs_epd(
    node_cfg: ServingNodeConfig,
    workload: Sequence[MixedRequestSpec],
    *,
    num_encoder_workers: int = 1,
) -> dict[str, ModeComparisonResult]:
    """Compare Colocated E+PD vs Disaggregated EPD (with optional IRP workers)."""
    raise NotImplementedError
