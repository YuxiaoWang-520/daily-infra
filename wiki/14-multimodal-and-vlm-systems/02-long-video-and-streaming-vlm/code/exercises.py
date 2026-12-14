"""Starter skeleton for Section 14.02 CPU exercises.

Implements the core mathematical and systems components of long-video and
streaming VLM inference:
1. Dynamic FPS frame sampling & 3D Conv Tube KV-cache accounting.
2. 3D M-RoPE (chunked and interleaved) rotation verification.
3. EVS post-encoder token pruning with position-preserving M-RoPE recomputation.
4. Long-video KV-cache simulation comparing Dense, EVS, StreamingVLM, and ReKV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VideoModelSpec:
    """Architecture and KV-cache geometry for a Qwen2.5-VL style VLM."""

    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    tokens_per_second: float = 2.0
    num_layers: int = 28
    num_kv_heads: int = 4
    head_dim: int = 128
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        for name, val in (
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
            ("num_layers", self.num_layers),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("dtype_bytes", self.dtype_bytes),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {self.head_dim}")
        if not math.isfinite(self.tokens_per_second) or self.tokens_per_second <= 0.0:
            raise ValueError(
                "tokens_per_second must be positive and finite, "
                f"got {self.tokens_per_second}"
            )

    @property
    def kv_bytes_per_token(self) -> int:
        """Bytes needed to store K and V for one token across all layers."""
        return (
            2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes
        )


@dataclass(frozen=True)
class VideoSamplingConfig:
    """Bounds and temporal tube alignment for dynamic FPS sampling."""

    temporal_patch_size: int = 2
    min_frames: int = 4
    max_frames: int = 768
    max_fps: float = 30.0

    def __post_init__(self) -> None:
        if self.temporal_patch_size <= 0:
            raise ValueError(
                f"temporal_patch_size must be positive, got {self.temporal_patch_size}"
            )
        if self.min_frames <= 0 or self.max_frames < self.min_frames:
            raise ValueError(
                f"Invalid frame bounds: min={self.min_frames}, max={self.max_frames}"
            )
        if not math.isfinite(self.max_fps) or self.max_fps <= 0.0:
            raise ValueError(f"max_fps must be positive and finite, got {self.max_fps}")


@dataclass(frozen=True)
class MRoPESpec:
    """Configuration for 1D/3D multimodal rotary position embeddings."""

    mrope_section: tuple[int, int, int] = (16, 24, 24)
    base: float = 1_000_000.0
    interleaved: bool = False

    def __post_init__(self) -> None:
        if len(self.mrope_section) != 3 or any(s <= 0 for s in self.mrope_section):
            raise ValueError(
                f"mrope_section must be 3 positive ints, got {self.mrope_section}"
            )
        if not math.isfinite(self.base) or self.base <= 1.0:
            raise ValueError(f"RoPE base must be > 1.0 and finite, got {self.base}")


@dataclass(frozen=True)
class EVSPruneSpec:
    """Parameters for EVS token pruning and M-RoPE position recomputation."""

    spatial_merge_size: int = 2
    pruning_rate: float = 0.5
    prefix_len: int = 1
    suffix_len: int = 0
    tokens_per_second: float = 2.0
    second_per_grid_t: float = 1.0

    def __post_init__(self) -> None:
        if self.spatial_merge_size <= 0:
            raise ValueError(
                f"spatial_merge_size must be positive, got {self.spatial_merge_size}"
            )
        if not math.isfinite(self.pruning_rate) or not (0.0 <= self.pruning_rate < 1.0):
            raise ValueError(f"pruning_rate must be in [0, 1), got {self.pruning_rate}")
        if self.prefix_len < 1:
            raise ValueError(
                "prefix_len must be >= 1 (includes vision_start), "
                f"got {self.prefix_len}"
            )
        if self.suffix_len < 0:
            raise ValueError(f"suffix_len must be non-negative, got {self.suffix_len}")
        if not math.isfinite(self.tokens_per_second) or self.tokens_per_second <= 0.0:
            raise ValueError(
                "tokens_per_second must be positive and finite, "
                f"got {self.tokens_per_second}"
            )
        if not math.isfinite(self.second_per_grid_t) or self.second_per_grid_t <= 0.0:
            raise ValueError(
                "second_per_grid_t must be positive and finite, "
                f"got {self.second_per_grid_t}"
            )


@dataclass(frozen=True)
class StreamWorkloadConfig:
    """Long-video or streaming workload parameters."""

    duration_s: int = 3600
    sample_fps: float = 1.0
    frame_height: int = 392
    frame_width: int = 672
    text_tokens_per_sec: float = 2.0
    qa_prompt_tokens: int = 64
    qa_answer_tokens: int = 128
    gpu_kv_budget_gib: float = 8.0
    max_model_len: int = 32768
    pcie_bw_gb_s: float = 32.0

    def __post_init__(self) -> None:
        for name, val in (
            ("duration_s", self.duration_s),
            ("frame_height", self.frame_height),
            ("frame_width", self.frame_width),
            ("max_model_len", self.max_model_len),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        for name, val in (
            ("qa_prompt_tokens", self.qa_prompt_tokens),
            ("qa_answer_tokens", self.qa_answer_tokens),
        ):
            if val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")
        for name, fval in (
            ("sample_fps", self.sample_fps),
            ("gpu_kv_budget_gib", self.gpu_kv_budget_gib),
            ("pcie_bw_gb_s", self.pcie_bw_gb_s),
        ):
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {fval}")
        if (
            not math.isfinite(self.text_tokens_per_sec)
            or self.text_tokens_per_sec < 0.0
        ):
            raise ValueError(
                "text_tokens_per_sec must be non-negative and finite, "
                f"got {self.text_tokens_per_sec}"
            )


@dataclass(frozen=True)
class StreamingPolicyConfig:
    """Compression, window, and retrieval policy parameters."""

    evs_pruning_rate: float = 0.75
    sink_tokens: int = 512
    text_window_tokens: int = 512
    vision_window_sec: int = 16
    rekv_window_tokens: int = 4096
    rekv_retrieve_frames: int = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.evs_pruning_rate) or not (
            0.0 <= self.evs_pruning_rate < 1.0
        ):
            raise ValueError(
                f"evs_pruning_rate must be in [0, 1), got {self.evs_pruning_rate}"
            )
        for name, val in (
            ("sink_tokens", self.sink_tokens),
            ("text_window_tokens", self.text_window_tokens),
            ("vision_window_sec", self.vision_window_sec),
            ("rekv_window_tokens", self.rekv_window_tokens),
            ("rekv_retrieve_frames", self.rekv_retrieve_frames),
        ):
            if val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")


@dataclass(frozen=True)
class StrategyResult:
    """Simulated memory, context bound, and retrieval latency for one policy."""

    strategy: str
    retained_gpu_tokens: int
    peak_gpu_kv_gib: float
    offloaded_host_gib: float
    max_rope_pos_id: int
    exceeds_kv_budget: bool
    exceeds_context_len: bool
    qa_reload_ms: float
    supports_arbitrary_past_qa: bool


def sample_qwen2vl_frame_indices(
    total_frames_num: int,
    original_fps: float,
    target_fps: float,
    config: VideoSamplingConfig | None = None,
) -> list[int]:
    """Sample frame indices aligned to temporal_patch_size for Qwen2/2.5-VL."""
    raise NotImplementedError("Implement sample_qwen2vl_frame_indices")


def compute_video_grid_and_kv_bytes(
    num_sampled_frames: int,
    height: int,
    width: int,
    spec: VideoModelSpec,
) -> tuple[tuple[int, int, int], int, int]:
    """Compute (grid_t, grid_h, grid_w), merged LLM video token count, and KV bytes."""
    raise NotImplementedError("Implement compute_video_grid_and_kv_bytes")


def apply_mrope_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    spec: MRoPESpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D or 3D M-RoPE (chunked or interleaved) to query and key tensors."""
    raise NotImplementedError("Implement apply_mrope_rotary")


def evs_prune_and_recompute_mrope(
    video_embeds: torch.Tensor,
    video_grid_thw: tuple[int, int, int],
    spec: EVSPruneSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run EVS pruning and recompute position-preserving 3D M-RoPE coordinates."""
    raise NotImplementedError("Implement evs_prune_and_recompute_mrope")


def simulate_long_video_strategies(
    spec: VideoModelSpec,
    workload: StreamWorkloadConfig,
    policy: StreamingPolicyConfig,
) -> dict[str, StrategyResult]:
    """Simulate Dense, EVS, StreamingVLM, and ReKV over a long video stream."""
    raise NotImplementedError("Implement simulate_long_video_strategies")
