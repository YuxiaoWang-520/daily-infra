"""Exercise skeletons for Chapter 14 Section 04.

Covers VLM serving media I/O, P0/P1 processor cache drift & encoder OOM.
All functions run on plain CPU without GPU or vLLM runtime dependencies.
"""

from __future__ import annotations

import math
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


def evaluate_media_budget(
    workload: VideoWorkloadSpec,
    config: ServingTopologyConfig,
) -> MediaBudgetReport:
    """Evaluate decode gate, IPC traffic, cache mode, and GPU VRAM reservation."""
    raise NotImplementedError("Implement evaluate_media_budget")


def simulate_p0_p1_cache_drift_recovery(
    p0_initial_items: Sequence[tuple[str, int]],
    p1_initial_items: Sequence[tuple[str, int]],
    capacity_bytes: int,
    request_items: Sequence[tuple[str, int]],
) -> RecoverySimulationResult:
    """Simulate P0/P1 cache drift on a request and verify single-retry recovery."""
    raise NotImplementedError("Implement simulate_p0_p1_cache_drift_recovery")


def resolve_encoder_budget(
    max_num_batched_tokens: int,
    encoder_cache_size: int | None,
    max_tokens_per_mm_item: int,
    disable_chunked_mm_input: bool = False,
) -> EncoderBudgetSpec:
    """Compute vLLM V1 encoder compute budget and resident cache size."""
    raise NotImplementedError("Implement resolve_encoder_budget")


def diagnose_vlm_ttft_bottleneck(trace: TTFTTraceSample) -> TTFTDiagnosis:
    """Identify the dominant TTFT stage and concrete vLLM configuration levers."""
    raise NotImplementedError("Implement diagnose_vlm_ttft_bottleneck")
