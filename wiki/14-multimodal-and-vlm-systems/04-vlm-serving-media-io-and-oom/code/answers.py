"""Reference solutions for Chapter 14 Section 04.

All algorithms reproduce vLLM V1 (`56fd4fe2`) production mechanisms on CPU:
1. Decoded-media byte gate, uint8/ShmTensorArena IPC & NVDEC VRAM reservation.
2. P0/P1 mirrored cache drift, batched MultiModalCacheMissError & recovery.
3. Encoder budget resolution, EncoderCacheManager admission & TTFT diagnosis.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

GiB_BYTES = 1024**3
MiB_BYTES = 1024**2
DEFAULT_MAX_MEDIA_REQUEST_DECODE_BYTES = 715_827_880
PYNVVC_DEFAULT_DECODER_BYTES = 128 * MiB_BYTES
PYNVVC_DECODER_CACHE_SIZE = 2
PYNVVC_CUDA_CONTEXT_BYTES = int(1.8 * 1024 * MiB_BYTES)
PYNVVC_LEASE_MULTIPLIER = 3
SHM_ARENA_MIN_BYTES = 8 * MiB_BYTES
SHM_ARENA_SLOT_BYTES = 256 * MiB_BYTES


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _check_finite_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return out


def _check_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class VideoWorkloadSpec:
    """Decoded video tensor specification for one multimodal request."""

    num_frames: int
    height: int
    width: int
    channels: int = 3

    def __post_init__(self) -> None:
        _check_positive_int(self.num_frames, "num_frames")
        _check_positive_int(self.height, "height")
        _check_positive_int(self.width, "width")
        _check_positive_int(self.channels, "channels")

    @property
    def raw_uint8_bytes(self) -> int:
        return self.num_frames * self.height * self.width * self.channels


@dataclass(frozen=True)
class ServingTopologyConfig:
    """Cluster process topology and multimodal caching/decoding configuration."""

    api_server_count: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    data_parallel_external_lb: bool = False
    mm_processor_cache_gb: float = 4.0
    mm_processor_cache_type: Literal["lru", "shm"] = "lru"
    mm_device_do_normalize: bool = True
    enable_shm_tensor_arena: bool = False
    video_backend: Literal["opencv", "torchcodec", "pynvvideocodec"] = "opencv"
    hw_decoders: int = 2
    max_decoder_width: int | None = None
    max_decoder_height: int | None = None
    mm_ipc_gpu_memory_gb: float = 0.0
    available_kv_cache_bytes: int = 40 * GiB_BYTES
    max_media_request_decode_bytes: int = DEFAULT_MAX_MEDIA_REQUEST_DECODE_BYTES

    def __post_init__(self) -> None:
        _check_positive_int(self.api_server_count, "api_server_count")
        _check_positive_int(self.data_parallel_size, "data_parallel_size")
        _check_positive_int(self.tensor_parallel_size, "tensor_parallel_size")
        if not isinstance(self.data_parallel_external_lb, bool):
            raise ValueError("data_parallel_external_lb must be a bool")
        _check_finite_non_negative(self.mm_processor_cache_gb, "mm_processor_cache_gb")
        if self.mm_processor_cache_type not in ("lru", "shm"):
            raise ValueError(
                f"invalid mm_processor_cache_type: {self.mm_processor_cache_type!r}"
            )
        if not isinstance(self.mm_device_do_normalize, bool):
            raise ValueError("mm_device_do_normalize must be a bool")
        if not isinstance(self.enable_shm_tensor_arena, bool):
            raise ValueError("enable_shm_tensor_arena must be a bool")
        if self.video_backend not in ("opencv", "torchcodec", "pynvvideocodec"):
            raise ValueError(f"invalid video_backend: {self.video_backend!r}")
        _check_positive_int(self.hw_decoders, "hw_decoders")
        if (self.max_decoder_width is None) != (self.max_decoder_height is None):
            raise ValueError(
                "max_decoder_width and max_decoder_height must be set together"
            )
        if self.max_decoder_width is not None:
            _check_positive_int(self.max_decoder_width, "max_decoder_width")
        if self.max_decoder_height is not None:
            _check_positive_int(self.max_decoder_height, "max_decoder_height")
        _check_finite_non_negative(self.mm_ipc_gpu_memory_gb, "mm_ipc_gpu_memory_gb")
        _check_positive_int(self.available_kv_cache_bytes, "available_kv_cache_bytes")
        _check_non_negative_int(
            self.max_media_request_decode_bytes, "max_media_request_decode_bytes"
        )


@dataclass(frozen=True)
class MediaBudgetReport:
    """Computed decoding admission, IPC traffic, host cache, and VRAM reservation."""

    decode_gate_passed: bool
    raw_uint8_bytes: int
    ipc_payload_bytes: int
    worker_transport_copies: int
    total_ipc_traffic_bytes: int
    resolved_cache_mode: Literal["disabled", "processor_only", "lru", "shm"]
    host_processor_cache_bytes: int
    per_api_ipc_pool_bytes: int
    nvdec_lease_bytes: int
    nvdec_lease_fits: bool
    frontend_vram_reserved_bytes: int
    remaining_kv_cache_bytes: int


@dataclass(frozen=True)
class CacheStepOutcome:
    """Result of processing one multimodal request through P0/P1 caches."""

    sent_payload_hashes: tuple[str, ...]
    shadow_hit_hashes: tuple[str, ...]
    drifted_hashes: tuple[str, ...]
    local_dedup_recovered_hashes: tuple[str, ...]
    succeeded: bool


@dataclass(frozen=True)
class RecoverySimulationResult:
    """Comparison of batched hash invalidation vs single-hash fail-fast retry."""

    initial_drifted_hashes: tuple[str, ...]
    batched_retries: int
    batched_succeeded: bool
    single_miss_attempts: int
    single_miss_succeeded: bool


@dataclass(frozen=True)
class EncoderBudgetSpec:
    """Resolved vLLM V1 multimodal encoder compute and cache capacity budgets."""

    encoder_compute_budget: int
    encoder_cache_size: int
    effective_step_budget: int
    raised_cache_size: bool


@dataclass(frozen=True)
class TTFTTraceSample:
    """Per-stage TTFT timing breakdown in milliseconds."""

    fetch_decode_ms: float
    processor_cache_ms: float
    ipc_h2d_ms: float
    scheduler_queue_ms: float
    encoder_forward_ms: float
    llm_prefill_ms: float

    def __post_init__(self) -> None:
        _check_finite_non_negative(self.fetch_decode_ms, "fetch_decode_ms")
        _check_finite_non_negative(self.processor_cache_ms, "processor_cache_ms")
        _check_finite_non_negative(self.ipc_h2d_ms, "ipc_h2d_ms")
        _check_finite_non_negative(self.scheduler_queue_ms, "scheduler_queue_ms")
        _check_finite_non_negative(self.encoder_forward_ms, "encoder_forward_ms")
        _check_finite_non_negative(self.llm_prefill_ms, "llm_prefill_ms")

    @property
    def total_ttft_ms(self) -> float:
        return (
            self.fetch_decode_ms
            + self.processor_cache_ms
            + self.ipc_h2d_ms
            + self.scheduler_queue_ms
            + self.encoder_forward_ms
            + self.llm_prefill_ms
        )


@dataclass(frozen=True)
class TTFTDiagnosis:
    """Actionable diagnosis for a multimodal TTFT latency trace."""

    total_ttft_ms: float
    dominant_stage: str
    dominant_share: float
    secondary_stage: str
    recommended_actions: tuple[str, ...]


def _resolve_cache_mode(
    config: ServingTopologyConfig,
) -> Literal["disabled", "processor_only", "lru", "shm"]:
    if config.mm_processor_cache_gb <= 0.0:
        return "disabled"
    ipc_supported = config.api_server_count == 1 and (
        config.data_parallel_size == 1 or config.data_parallel_external_lb
    )
    if not ipc_supported:
        return "processor_only"
    return config.mm_processor_cache_type


def _compute_nvdec_reservation_bytes(config: ServingTopologyConfig) -> int:
    raw_frame_reserved = int(config.mm_ipc_gpu_memory_gb * GiB_BYTES)
    if config.video_backend != "pynvvideocodec":
        return raw_frame_reserved

    if config.max_decoder_width is not None and config.max_decoder_height is not None:
        surface_bytes = (
            config.max_decoder_width
            * config.max_decoder_height
            * 3
            * PYNVVC_DECODER_CACHE_SIZE
        )
        decoder_bytes = max(PYNVVC_DEFAULT_DECODER_BYTES, surface_bytes)
    else:
        decoder_bytes = PYNVVC_DEFAULT_DECODER_BYTES

    per_server = decoder_bytes * config.hw_decoders + PYNVVC_CUDA_CONTEXT_BYTES
    return raw_frame_reserved + config.api_server_count * per_server


def _compute_host_cache_bytes(
    config: ServingTopologyConfig,
    cache_mode: Literal["disabled", "processor_only", "lru", "shm"],
) -> int:
    if cache_mode == "disabled":
        return 0
    if cache_mode == "shm":
        return int(config.mm_processor_cache_gb * GiB_BYTES)
    return int(
        config.mm_processor_cache_gb
        * GiB_BYTES
        * (config.api_server_count + config.data_parallel_size)
    )


def evaluate_media_budget(
    workload: VideoWorkloadSpec,
    config: ServingTopologyConfig,
) -> MediaBudgetReport:
    """Evaluate decode gate, IPC traffic, cache mode, and GPU VRAM reservation."""
    raw_bytes = workload.raw_uint8_bytes
    decode_gate_passed = (
        config.max_media_request_decode_bytes == 0
        or raw_bytes <= config.max_media_request_decode_bytes
    )

    elem_bytes = 1 if config.mm_device_do_normalize else 2
    ipc_payload_bytes = raw_bytes * elem_bytes
    diverted_to_arena = (
        config.enable_shm_tensor_arena
        and config.tensor_parallel_size > 1
        and SHM_ARENA_MIN_BYTES <= ipc_payload_bytes <= SHM_ARENA_SLOT_BYTES
    )
    worker_copies = 1 if diverted_to_arena else config.tensor_parallel_size
    cache_mode = _resolve_cache_mode(config)
    per_api_pool_bytes = (
        int(config.mm_ipc_gpu_memory_gb * GiB_BYTES) // config.api_server_count
        if config.mm_ipc_gpu_memory_gb > 0.0
        else 0
    )
    nvdec_lease_bytes = (
        raw_bytes * PYNVVC_LEASE_MULTIPLIER
        if config.video_backend == "pynvvideocodec"
        else 0
    )
    nvdec_lease_fits = (
        config.video_backend != "pynvvideocodec"
        or per_api_pool_bytes == 0
        or nvdec_lease_bytes <= per_api_pool_bytes
    )
    reserved_vram = _compute_nvdec_reservation_bytes(config)
    remaining_kv = config.available_kv_cache_bytes - reserved_vram
    if remaining_kv <= 0:
        raise ValueError(
            f"Frontend multimodal reservation ({reserved_vram} B) leaves no memory "
            f"from KV cache budget ({config.available_kv_cache_bytes} B)."
        )

    return MediaBudgetReport(
        decode_gate_passed=decode_gate_passed,
        raw_uint8_bytes=raw_bytes,
        ipc_payload_bytes=ipc_payload_bytes,
        worker_transport_copies=worker_copies,
        total_ipc_traffic_bytes=ipc_payload_bytes * worker_copies,
        resolved_cache_mode=cache_mode,
        host_processor_cache_bytes=_compute_host_cache_bytes(config, cache_mode),
        per_api_ipc_pool_bytes=per_api_pool_bytes,
        nvdec_lease_bytes=nvdec_lease_bytes,
        nvdec_lease_fits=nvdec_lease_fits,
        frontend_vram_reserved_bytes=reserved_vram,
        remaining_kv_cache_bytes=remaining_kv,
    )


class _SizedLRU:
    """Byte-bounded LRU cache mirroring vLLM LRUCache eviction behavior."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = _check_positive_int(capacity_bytes, "capacity_bytes")
        self._items: OrderedDict[str, int] = OrderedDict()
        self.used_bytes = 0

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def keys(self) -> tuple[str, ...]:
        return tuple(self._items.keys())

    def get(self, key: str) -> int | None:
        size = self._items.get(key)
        if size is not None:
            self._items.move_to_end(key)
        return size

    def pop(self, key: str) -> int | None:
        size = self._items.pop(key, None)
        if size is not None:
            self.used_bytes -= size
        return size

    def put_if_fits(self, key: str, size_bytes: int) -> bool:
        _check_non_empty_str(key, "key")
        _check_positive_int(size_bytes, "size_bytes")
        if size_bytes > self.capacity_bytes:
            return False
        self.pop(key)
        while self.used_bytes + size_bytes > self.capacity_bytes and self._items:
            _, evicted_size = self._items.popitem(last=False)
            self.used_bytes -= evicted_size
        self._items[key] = size_bytes
        self.used_bytes += size_bytes
        return True


class MirroredProcessorCacheCluster:
    """Simulates P0 shadow LRU and P1 receiver LRU with drift detection & recovery."""

    def __init__(self, capacity_bytes: int) -> None:
        self.p0_shadow = _SizedLRU(capacity_bytes)
        self.p1_receiver = _SizedLRU(capacity_bytes)

    def seed(
        self,
        p0_items: Sequence[tuple[str, int]],
        p1_items: Sequence[tuple[str, int]],
    ) -> None:
        for key, size in p0_items:
            self.p0_shadow.put_if_fits(key, size)
        for key, size in p1_items:
            self.p1_receiver.put_if_fits(key, size)

    def invalidate_p0(self, mm_hashes: Sequence[str]) -> None:
        for mm_hash in mm_hashes:
            self.p0_shadow.pop(mm_hash)

    def _step_p0(
        self, request_items: Sequence[tuple[str, int]]
    ) -> tuple[list[str], list[str], list[tuple[str, int | None]]]:
        sent_payload: list[str] = []
        shadow_hits: list[str] = []
        transmitted: list[tuple[str, int | None]] = []
        for mm_hash, size_bytes in request_items:
            _check_non_empty_str(mm_hash, "mm_hash")
            _check_positive_int(size_bytes, "size_bytes")
            if self.p0_shadow.get(mm_hash) is not None:
                shadow_hits.append(mm_hash)
                transmitted.append((mm_hash, None))
            else:
                self.p0_shadow.put_if_fits(mm_hash, size_bytes)
                sent_payload.append(mm_hash)
                transmitted.append((mm_hash, size_bytes))
        return sent_payload, shadow_hits, transmitted

    @staticmethod
    def _reorder_p1(
        p1_items: Sequence[tuple[str, int | None]],
        request_payloads: dict[str, int],
    ) -> list[tuple[str, int | None]]:
        ordered = [item for item in p1_items if item[0] not in request_payloads]
        payload_processed: set[str] = set()
        deferred: dict[str, list[tuple[str, int | None]]] = {}
        for item in p1_items:
            mm_hash, payload_size = item
            if mm_hash not in request_payloads:
                continue
            if payload_size is None and mm_hash not in payload_processed:
                deferred.setdefault(mm_hash, []).append(item)
                continue
            ordered.append(item)
            if payload_size is not None:
                payload_processed.add(mm_hash)
                ordered.extend(deferred.pop(mm_hash, ()))
        return ordered

    def send_request(
        self,
        request_items: Sequence[tuple[str, int]],
        *,
        p1_order: Sequence[int] | None = None,
        collect_all_misses: bool = True,
    ) -> CacheStepOutcome:
        if not request_items:
            raise ValueError("request_items must not be empty")
        if p1_order is not None and (
            any(isinstance(idx, bool) or not isinstance(idx, int) for idx in p1_order)
            or sorted(p1_order) != list(range(len(request_items)))
        ):
            raise ValueError("p1_order must be a permutation of request_items indices")

        sent_payload, shadow_hits, transmitted = self._step_p0(request_items)
        p1_items = (
            [transmitted[idx] for idx in p1_order]
            if p1_order is not None
            else transmitted
        )
        request_payloads = {
            mm_hash: size for mm_hash, size in p1_items if size is not None
        }
        ordered = self._reorder_p1(p1_items, request_payloads)

        drifted: list[str] = []
        local_recovered: list[str] = []
        for mm_hash, payload_size in ordered:
            if payload_size is not None:
                self.p1_receiver.pop(mm_hash)
                self.p1_receiver.put_if_fits(mm_hash, payload_size)
                continue
            if self.p1_receiver.get(mm_hash) is not None:
                continue
            if mm_hash in request_payloads:
                local_recovered.append(mm_hash)
                continue
            drifted.append(mm_hash)
            if not collect_all_misses:
                break

        return CacheStepOutcome(
            sent_payload_hashes=tuple(sent_payload),
            shadow_hit_hashes=tuple(shadow_hits),
            drifted_hashes=tuple(dict.fromkeys(drifted)),
            local_dedup_recovered_hashes=tuple(dict.fromkeys(local_recovered)),
            succeeded=len(drifted) == 0,
        )


def _count_retries(
    p0_initial_items: Sequence[tuple[str, int]],
    p1_initial_items: Sequence[tuple[str, int]],
    capacity_bytes: int,
    request_items: Sequence[tuple[str, int]],
    *,
    collect_all_misses: bool,
) -> tuple[tuple[str, ...], int, bool]:
    cluster = MirroredProcessorCacheCluster(capacity_bytes)
    cluster.seed(p0_initial_items, p1_initial_items)

    first = cluster.send_request(request_items, collect_all_misses=collect_all_misses)
    initial_misses = first.drifted_hashes
    if first.succeeded:
        return initial_misses, 0, True

    retries = 0
    outcome = first
    max_attempts = len(request_items) + 1
    while not outcome.succeeded and retries < max_attempts:
        retries += 1
        cluster.invalidate_p0(outcome.drifted_hashes)
        outcome = cluster.send_request(
            request_items, collect_all_misses=collect_all_misses
        )
    return initial_misses, retries, outcome.succeeded


def simulate_p0_p1_cache_drift_recovery(
    p0_initial_items: Sequence[tuple[str, int]],
    p1_initial_items: Sequence[tuple[str, int]],
    capacity_bytes: int,
    request_items: Sequence[tuple[str, int]],
) -> RecoverySimulationResult:
    """Simulate P0/P1 cache drift on a request and verify single-retry recovery."""
    initial_drifted, batched_retries, batched_ok = _count_retries(
        p0_initial_items,
        p1_initial_items,
        capacity_bytes,
        request_items,
        collect_all_misses=True,
    )
    _, single_retries, single_ok = _count_retries(
        p0_initial_items,
        p1_initial_items,
        capacity_bytes,
        request_items,
        collect_all_misses=False,
    )
    return RecoverySimulationResult(
        initial_drifted_hashes=initial_drifted,
        batched_retries=batched_retries,
        batched_succeeded=batched_ok,
        single_miss_attempts=single_retries,
        single_miss_succeeded=single_ok,
    )


def resolve_encoder_budget(
    max_num_batched_tokens: int,
    encoder_cache_size: int | None,
    max_tokens_per_mm_item: int,
    disable_chunked_mm_input: bool = False,
) -> EncoderBudgetSpec:
    """Compute vLLM V1 encoder compute budget and resident cache size."""
    _check_positive_int(max_num_batched_tokens, "max_num_batched_tokens")
    _check_positive_int(max_tokens_per_mm_item, "max_tokens_per_mm_item")
    if not isinstance(disable_chunked_mm_input, bool):
        raise ValueError("disable_chunked_mm_input must be a bool")

    if disable_chunked_mm_input and max_tokens_per_mm_item > max_num_batched_tokens:
        raise ValueError(
            f"disable_chunked_mm_input=True but max_tokens_per_mm_item "
            f"({max_tokens_per_mm_item}) > max_num_batched_tokens "
            f"({max_num_batched_tokens})."
        )

    requested_cache = (
        _check_positive_int(encoder_cache_size, "encoder_cache_size")
        if encoder_cache_size is not None
        else max_num_batched_tokens
    )
    compute_budget = max(max_num_batched_tokens, max_tokens_per_mm_item)
    resolved_cache = max(requested_cache, max_tokens_per_mm_item)
    return EncoderBudgetSpec(
        encoder_compute_budget=compute_budget,
        encoder_cache_size=resolved_cache,
        effective_step_budget=min(compute_budget, resolved_cache),
        raised_cache_size=resolved_cache > requested_cache,
    )


class EncoderAdmissionPlanner:
    """Models vLLM V1 EncoderCacheManager reference counting and FIFO eviction."""

    def __init__(self, cache_size: int) -> None:
        self.cache_size = _check_positive_int(cache_size, "cache_size")
        self.num_free_slots = cache_size
        self.num_freeable_slots = cache_size
        self.cached: dict[str, set[str]] = {}
        self.num_embeds_by_hash: dict[str, int] = {}
        self.request_hash_refs: dict[str, dict[str, int]] = {}
        self.freeable: OrderedDict[str, int] = OrderedDict()

    def check_and_pin(self, request_id: str, mm_hash: str) -> bool:
        """Pin a cached encoder entry for a request occurrence, preventing eviction."""
        _check_non_empty_str(request_id, "request_id")
        _check_non_empty_str(mm_hash, "mm_hash")
        if mm_hash not in self.cached:
            return False
        if not self.cached[mm_hash]:
            num_embeds = self.freeable.pop(mm_hash)
            self.num_freeable_slots -= num_embeds
        self.cached[mm_hash].add(request_id)
        refs = self.request_hash_refs.setdefault(request_id, {})
        refs[mm_hash] = refs.get(mm_hash, 0) + 1
        return True

    def try_allocate(
        self,
        request_id: str,
        mm_hash: str,
        num_embeds: int,
        compute_budget: int,
        scheduled_embeds: int = 0,
    ) -> bool:
        """Attempt admission under step compute budget and resident cache capacity."""
        _check_non_empty_str(request_id, "request_id")
        _check_non_empty_str(mm_hash, "mm_hash")
        _check_positive_int(num_embeds, "num_embeds")
        _check_positive_int(compute_budget, "compute_budget")
        _check_non_negative_int(scheduled_embeds, "scheduled_embeds")

        if self.check_and_pin(request_id, mm_hash):
            cached_embeds = self.num_embeds_by_hash[mm_hash]
            if cached_embeds != num_embeds:
                raise ValueError(
                    f"Encoder cache embed mismatch for {mm_hash!r}: "
                    f"cached {cached_embeds} vs requested {num_embeds}"
                )
            return True
        if num_embeds > compute_budget:
            return False

        needed = num_embeds + scheduled_embeds
        if needed > self.num_freeable_slots:
            return False

        while needed > self.num_free_slots:
            victim_hash, victim_embeds = self.freeable.popitem(last=False)
            del self.cached[victim_hash]
            del self.num_embeds_by_hash[victim_hash]
            self.num_free_slots += victim_embeds

        self.cached[mm_hash] = {request_id}
        self.num_embeds_by_hash[mm_hash] = num_embeds
        refs = self.request_hash_refs.setdefault(request_id, {})
        refs[mm_hash] = refs.get(mm_hash, 0) + 1
        self.num_free_slots -= num_embeds
        self.num_freeable_slots -= num_embeds
        return True

    def release_occurrence(self, request_id: str, mm_hash: str) -> None:
        """Release one occurrence; entry becomes freeable only after last reference."""
        _check_non_empty_str(request_id, "request_id")
        _check_non_empty_str(mm_hash, "mm_hash")
        refs = self.request_hash_refs.get(request_id)
        if not refs or mm_hash not in refs:
            return
        refs[mm_hash] -= 1
        if refs[mm_hash] <= 0:
            del refs[mm_hash]
        if not refs:
            del self.request_hash_refs[request_id]
        if mm_hash in refs:
            return

        req_set = self.cached.get(mm_hash)
        if not req_set:
            return
        req_set.discard(request_id)
        if not req_set:
            embeds = self.num_embeds_by_hash[mm_hash]
            self.freeable[mm_hash] = embeds
            self.num_freeable_slots += embeds


_STAGE_ACTIONS: dict[str, tuple[str, ...]] = {
    "fetch_decode": (
        "Switch video backend from opencv to torchcodec or pynvvideocodec",
        "Enable VLLM_MEDIA_CACHE and cap sampling via --media-io-kwargs",
        "Set --mm-ipc-gpu-memory-gb when using NVDEC to protect KV VRAM",
    ),
    "processor_cache": (
        "Enable --mm-processor-cache-type shm on single-API / external-LB setups",
        "Keep --mm-device-do-normalize=True so CPU skips float normalization",
        "Scale --api-server-count to bypass single-worker _mm_executor serialization",
    ),
    "ipc_h2d": (
        "Keep --mm-device-do-normalize=True to halve IPC/PCIe payload via uint8",
        "Enable --enable-shm-tensor-arena when TP > 1 for 1-copy pinned DMA",
        "Verify /dev/shm capacity covers shm cache + 2 GiB ShmTensorArena",
    ),
    "scheduler_queue": (
        "Raise --max-num-batched-tokens or isolate E/P/D stages via ECConnector",
        "Cap concurrent bursts with --limit-mm-per-prompt and --max-num-seqs",
    ),
    "encoder_forward": (
        "Enable --mm-encoder-tp-mode data for batch-level ViT parallelism",
        "Enable FP8 ViT attention (--mm-encoder-attn-dtype fp8) or video pruning",
        "Offload ViT to dedicated Encoder nodes via MMEncoderModelRunner",
    ),
    "llm_prefill": (
        "Enable chunked prefill or video token pruning (EVS / VidCom2)",
        "Check Prefix Caching block hash hits and disaggregated Prefill sizing",
    ),
}


def diagnose_vlm_ttft_bottleneck(trace: TTFTTraceSample) -> TTFTDiagnosis:
    """Identify the dominant TTFT stage and concrete vLLM configuration levers."""
    stages = (
        ("fetch_decode", trace.fetch_decode_ms),
        ("processor_cache", trace.processor_cache_ms),
        ("ipc_h2d", trace.ipc_h2d_ms),
        ("scheduler_queue", trace.scheduler_queue_ms),
        ("encoder_forward", trace.encoder_forward_ms),
        ("llm_prefill", trace.llm_prefill_ms),
    )
    total = trace.total_ttft_ms
    if total <= 0.0:
        raise ValueError("total_ttft_ms must be positive to diagnose a bottleneck")

    ranked = sorted(stages, key=lambda item: (-item[1], item[0]))
    dominant_stage, dominant_ms = ranked[0]
    secondary_stage, _ = ranked[1]
    return TTFTDiagnosis(
        total_ttft_ms=round(total, 3),
        dominant_stage=dominant_stage,
        dominant_share=round(dominant_ms / total, 4),
        secondary_stage=secondary_stage,
        recommended_actions=_STAGE_ACTIONS[dominant_stage],
    )
