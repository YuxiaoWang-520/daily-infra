"""Reference implementation for Section 14.02 CPU exercises.

All implementations align with vLLM main (42dfe1d2) multimodal video sampling,
MRotaryEmbedding, Efficient Video Sampling (EVS), and the StreamingVLM / ReKV
memory-and-RoPE models on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as func_nn

_GIB_BYTES = 1024**3
_EVS_FIRST_FRAME_SENTINEL = 255.0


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
    """Sample frame indices aligned to temporal_patch_size for Qwen2/2.5-VL.

    Uses float64 multiplicative indexing so the returned length always equals
    the aligned frame count (avoiding float32 torch.arange step drift).
    """
    cfg = VideoSamplingConfig() if config is None else config
    tp = cfg.temporal_patch_size
    if total_frames_num < tp:
        raise ValueError(
            f"total_frames_num ({total_frames_num}) must be >= "
            f"temporal_patch_size ({tp})"
        )
    if not math.isfinite(original_fps) or original_fps <= 0.0:
        raise ValueError(
            f"original_fps must be positive and finite, got {original_fps}"
        )
    if not math.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive and finite, got {target_fps}")

    eff_max = (min(cfg.max_frames, total_frames_num) // tp) * tp
    if eff_max <= 0:
        raise ValueError("Effective max_frames collapsed to 0 after temporal rounding")

    raw_n = total_frames_num / original_fps * min(target_fps, cfg.max_fps)
    clamped_n = min(
        max(raw_n, float(cfg.min_frames)), float(eff_max), float(total_frames_num)
    )
    aligned_n = max(tp, (int(clamped_n) // tp) * tp)

    step = total_frames_num / aligned_n
    indices = (torch.arange(aligned_n, dtype=torch.float64) * step).int()
    clamped = torch.clamp(indices, max=total_frames_num - 1)
    return [int(v) for v in clamped.tolist()]


def compute_video_grid_and_kv_bytes(
    num_sampled_frames: int,
    height: int,
    width: int,
    spec: VideoModelSpec,
) -> tuple[tuple[int, int, int], int, int]:
    """Compute (grid_t, grid_h, grid_w), merged LLM video token count, and KV bytes."""
    if num_sampled_frames <= 0:
        raise ValueError(
            f"num_sampled_frames must be positive, got {num_sampled_frames}"
        )
    factor = spec.patch_size * spec.spatial_merge_size
    if height <= 0 or width <= 0 or height % factor != 0 or width % factor != 0:
        raise ValueError(
            f"height ({height}) and width ({width}) must be positive multiples of "
            f"patch_size * spatial_merge_size ({factor})"
        )

    padded_frames = num_sampled_frames + (
        -num_sampled_frames % spec.temporal_patch_size
    )
    grid_t = max(1, padded_frames // spec.temporal_patch_size)
    grid_h = height // spec.patch_size
    grid_w = width // spec.patch_size

    merged_h = grid_h // spec.spatial_merge_size
    merged_w = grid_w // spec.spatial_merge_size
    num_tokens = grid_t * merged_h * merged_w
    kv_bytes = num_tokens * spec.kv_bytes_per_token
    return (grid_t, grid_h, grid_w), num_tokens, kv_bytes


def _rotate_half_neox(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply NeoX split-half RoPE: x=[..., head_dim], cos/sin=[..., half]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_b = cos.unsqueeze(-2)
    sin_b = sin.unsqueeze(-2)
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x2 * cos_b + x1 * sin_b
    return torch.cat((out1, out2), dim=-1)


def _select_mrope_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: tuple[int, int, int],
    interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select T/H/W channels from (3, num_tokens, half_dim) (chunked/interleaved)."""
    if not interleaved:
        sec_t, sec_h, sec_w = mrope_section
        t_end = sec_t
        h_end = t_end + sec_h
        cos_sel = torch.cat(
            (
                cos[0, ..., :t_end],
                cos[1, ..., t_end:h_end],
                cos[2, ..., h_end : h_end + sec_w],
            ),
            dim=-1,
        )
        sin_sel = torch.cat(
            (
                sin[0, ..., :t_end],
                sin[1, ..., t_end:h_end],
                sin[2, ..., h_end : h_end + sec_w],
            ),
            dim=-1,
        )
        return cos_sel, sin_sel

    half_dim = cos.shape[-1]
    channels = torch.arange(half_dim, device=cos.device)
    is_height = (channels % 3 == 1) & (channels < mrope_section[1] * 3)
    is_width = (channels % 3 == 2) & (channels < mrope_section[2] * 3)

    def _interleave(x: torch.Tensor) -> torch.Tensor:
        res = torch.where(is_height, x[1], x[0])
        return torch.where(is_width, x[2], res)

    return _interleave(cos), _interleave(sin)


def _validate_mrope_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    spec: MRoPESpec,
) -> None:
    """Validate Q/K tensor shapes, devices, finiteness, positions, and sections."""
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError(
            "q and k must be 3D (num_tokens, heads, head_dim), "
            f"got {q.shape} and {k.shape}"
        )
    if q.device != k.device:
        raise ValueError(
            f"q ({q.device}) and k ({k.device}) must be on the same device"
        )
    if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must match in num_tokens and head_dim, got {q.shape} vs {k.shape}"
        )
    if not torch.isfinite(q).all() or not torch.isfinite(k).all():
        raise ValueError("q and k must contain only finite values")

    num_tokens, _, head_dim = q.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half_dim = head_dim // 2
    if sum(spec.mrope_section) != half_dim:
        raise ValueError(
            f"sum(mrope_section)={sum(spec.mrope_section)} must equal "
            f"head_dim // 2 ({half_dim})"
        )
    if spec.interleaved and (
        spec.mrope_section[1] * 3 > half_dim or spec.mrope_section[2] * 3 > half_dim
    ):
        raise ValueError(
            f"interleaved mrope_section {spec.mrope_section} exceeds "
            f"stride-3 bounds for half_dim={half_dim}"
        )

    if positions.ndim == 1 and positions.shape[0] != num_tokens:
        raise ValueError(
            f"1D positions length {positions.shape[0]} != num_tokens {num_tokens}"
        )
    if positions.ndim == 2 and positions.shape != (3, num_tokens):
        raise ValueError(f"2D positions shape {positions.shape} != (3, {num_tokens})")
    if positions.ndim not in (1, 2):
        raise ValueError(f"positions must be 1D or 2D, got ndim={positions.ndim}")
    if not torch.isfinite(positions.to(torch.float64)).all():
        raise ValueError("positions must contain only finite values")
    if num_tokens > 0 and (positions < 0).any():
        raise ValueError("positions must be non-negative")


def apply_mrope_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    spec: MRoPESpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D or 3D M-RoPE (chunked or interleaved) to query and key tensors."""
    _validate_mrope_inputs(q, k, positions, spec)
    num_tokens, _, head_dim = q.shape
    if num_tokens == 0:
        return q.clone(), k.clone()

    compute_dtype = torch.float32
    inv_freq = 1.0 / (
        spec.base
        ** (
            torch.arange(0, head_dim, 2, device=q.device, dtype=compute_dtype)
            / head_dim
        )
    )
    angles = positions.to(device=q.device, dtype=compute_dtype).unsqueeze(-1) * inv_freq
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    if positions.ndim == 2:
        cos, sin = _select_mrope_cos_sin(
            cos, sin, spec.mrope_section, interleaved=spec.interleaved
        )

    q_out = _rotate_half_neox(q.to(compute_dtype), cos, sin).to(q.dtype)
    k_out = _rotate_half_neox(k.to(compute_dtype), cos, sin).to(k.dtype)
    return q_out, k_out


def _retained_token_count(
    total_tokens: int, tokens_per_frame: int, pruning_rate: float
) -> int:
    """Compute exact retained token count matching EVS floor and rounding."""
    kept = int(round(total_tokens * (1.0 - pruning_rate), 9))
    return max(tokens_per_frame, kept)


def _compute_evs_retention_mask(
    video_embeds: torch.Tensor,
    grid_t: int,
    merged_h: int,
    merged_w: int,
    pruning_rate: float,
) -> torch.Tensor:
    """Compute EVS cosine-dissimilarity retention mask with frame-0 anchor."""
    tokens_per_frame = merged_h * merged_w
    retain_count = _retained_token_count(
        grid_t * tokens_per_frame, tokens_per_frame, pruning_rate
    )
    embeds_4d = video_embeds.reshape(grid_t, merged_h, merged_w, video_embeds.size(-1))
    if grid_t == 1:
        dissimilarity = torch.full(
            (1, merged_h, merged_w),
            _EVS_FIRST_FRAME_SENTINEL,
            dtype=video_embeds.dtype,
            device=video_embeds.device,
        )
    else:
        similarity = func_nn.cosine_similarity(embeds_4d[1:], embeds_4d[:-1], dim=-1)
        frame0 = torch.full(
            (1, merged_h, merged_w),
            _EVS_FIRST_FRAME_SENTINEL,
            dtype=similarity.dtype,
            device=similarity.device,
        )
        dissimilarity = torch.cat((frame0, 1.0 - similarity), dim=0)

    flat_dissim = dissimilarity.reshape(-1)
    order = torch.argsort(flat_dissim, dim=-1, descending=True, stable=True)
    mask = torch.zeros_like(flat_dissim, dtype=torch.bool)
    mask.index_fill_(0, order[:retain_count], True)
    return mask


def _build_full_video_positions(
    grid_t: int,
    merged_h: int,
    merged_w: int,
    spec: EVSPruneSpec,
    device: torch.device,
) -> torch.Tensor:
    """Construct unpruned (3, T*H'*W') physical-time M-RoPE coordinates."""
    t_factor = spec.tokens_per_second * spec.second_per_grid_t
    t_coords = (
        torch.arange(grid_t, device=device, dtype=torch.float64)
        .view(grid_t, 1, 1)
        .expand(grid_t, merged_h, merged_w)
        .mul(t_factor)
        .long()
        .reshape(-1)
    )
    h_coords = (
        torch.arange(merged_h, device=device, dtype=torch.long)
        .view(1, merged_h, 1)
        .expand(grid_t, merged_h, merged_w)
        .reshape(-1)
    )
    w_coords = (
        torch.arange(merged_w, device=device, dtype=torch.long)
        .view(1, 1, merged_w)
        .expand(grid_t, merged_h, merged_w)
        .reshape(-1)
    )
    return torch.stack((t_coords, h_coords, w_coords), dim=0)


def evs_prune_and_recompute_mrope(
    video_embeds: torch.Tensor,
    video_grid_thw: tuple[int, int, int],
    spec: EVSPruneSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run EVS pruning and recompute position-preserving 3D M-RoPE coordinates."""
    if video_embeds.ndim != 2 or video_embeds.shape[1] <= 0:
        raise ValueError(
            f"video_embeds must be 2D with hidden_dim > 0, got {video_embeds.shape}"
        )
    if not video_embeds.is_floating_point():
        raise ValueError(
            f"video_embeds must be floating point, got {video_embeds.dtype}"
        )
    if not torch.isfinite(video_embeds).all():
        raise ValueError("video_embeds must contain only finite values")

    grid_t, grid_h, grid_w = video_grid_thw
    if grid_t <= 0 or grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"video_grid_thw must be positive, got {video_grid_thw}")
    if grid_h % spec.spatial_merge_size != 0 or grid_w % spec.spatial_merge_size != 0:
        raise ValueError(
            f"grid_h ({grid_h}) and grid_w ({grid_w}) must be divisible by "
            f"spatial_merge_size ({spec.spatial_merge_size})"
        )

    merged_h = grid_h // spec.spatial_merge_size
    merged_w = grid_w // spec.spatial_merge_size
    expected_tokens = grid_t * merged_h * merged_w
    if video_embeds.shape[0] != expected_tokens:
        raise ValueError(
            f"video_embeds rows ({video_embeds.shape[0]}) != "
            f"expected ({expected_tokens})"
        )

    retention_mask = _compute_evs_retention_mask(
        video_embeds, grid_t, merged_h, merged_w, spec.pruning_rate
    )
    pruned_embeds = video_embeds[retention_mask]
    device = video_embeds.device

    full_video_pos = _build_full_video_positions(
        grid_t, merged_h, merged_w, spec, device
    )
    pruned_video_pos = full_video_pos[:, retention_mask] + spec.prefix_len
    max_video_pos = int((full_video_pos.max() + spec.prefix_len).item())

    prefix_pos = (
        torch.arange(spec.prefix_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(3, -1)
    )
    suffix_pos = (
        (
            torch.arange(spec.suffix_len, device=device, dtype=torch.long)
            + max_video_pos
            + 1
        )
        .unsqueeze(0)
        .expand(3, -1)
    )

    recomputed = torch.cat((prefix_pos, pruned_video_pos, suffix_pos), dim=1)
    max_pos = max(max_video_pos, int(recomputed.max().item()))
    mrope_delta = max_pos + 1 - recomputed.shape[1]
    return retention_mask, pruned_embeds, recomputed, mrope_delta


def _interleaved_rope_max_pos(
    spec: VideoModelSpec,
    workload: StreamWorkloadConfig,
    grid_t: int,
    total_text_tokens: int,
    qa_tokens: int,
) -> int:
    """Compute max RoPE position ID for an interleaved V/T stream without eviction."""
    merged_h = (workload.frame_height // spec.patch_size) // spec.spatial_merge_size
    merged_w = (workload.frame_width // spec.patch_size) // spec.spatial_merge_size
    t_step = max(
        1,
        round(
            (spec.temporal_patch_size / workload.sample_fps) * spec.tokens_per_second
        ),
    )
    rope_advance_per_tube = max(t_step, merged_h, merged_w)
    return grid_t * rope_advance_per_tube + total_text_tokens + qa_tokens - 1


def _simulate_dense_and_evs(
    spec: VideoModelSpec,
    workload: StreamWorkloadConfig,
    policy: StreamingPolicyConfig,
    grid_t: int,
    total_video_tokens: int,
) -> tuple[StrategyResult, StrategyResult]:
    """Simulate unpruned Dense and EVS-pruned O(T) strategies."""
    tokens_per_tube = total_video_tokens // grid_t
    total_text = round(workload.duration_s * workload.text_tokens_per_sec)
    qa_tokens = workload.qa_prompt_tokens + workload.qa_answer_tokens
    bytes_per_token = spec.kv_bytes_per_token
    max_pos = _interleaved_rope_max_pos(spec, workload, grid_t, total_text, qa_tokens)

    dense_tokens = total_video_tokens + total_text + qa_tokens
    dense_gib = dense_tokens * bytes_per_token / _GIB_BYTES
    dense_res = StrategyResult(
        strategy="dense_full",
        retained_gpu_tokens=dense_tokens,
        peak_gpu_kv_gib=dense_gib,
        offloaded_host_gib=0.0,
        max_rope_pos_id=max_pos,
        exceeds_kv_budget=dense_gib > workload.gpu_kv_budget_gib,
        exceeds_context_len=max(dense_tokens, max_pos + 1) > workload.max_model_len,
        qa_reload_ms=0.0,
        supports_arbitrary_past_qa=True,
    )

    evs_video = _retained_token_count(
        total_video_tokens, tokens_per_tube, policy.evs_pruning_rate
    )
    evs_tokens = evs_video + total_text + qa_tokens
    evs_gib = evs_tokens * bytes_per_token / _GIB_BYTES
    evs_res = StrategyResult(
        strategy="evs_pruned",
        retained_gpu_tokens=evs_tokens,
        peak_gpu_kv_gib=evs_gib,
        offloaded_host_gib=0.0,
        max_rope_pos_id=max_pos,
        exceeds_kv_budget=evs_gib > workload.gpu_kv_budget_gib,
        exceeds_context_len=max(evs_tokens, max_pos + 1) > workload.max_model_len,
        qa_reload_ms=0.0,
        supports_arbitrary_past_qa=True,
    )
    return dense_res, evs_res


def _simulate_streaming_and_rekv(
    spec: VideoModelSpec,
    workload: StreamWorkloadConfig,
    policy: StreamingPolicyConfig,
    grid_t: int,
    total_video_tokens: int,
) -> tuple[StrategyResult, StrategyResult]:
    """Simulate StreamingVLM (Sink+Window+Contiguous RoPE) and ReKV."""
    tokens_per_tube = total_video_tokens // grid_t
    video_tokens_per_sec = total_video_tokens / workload.duration_s
    total_text = round(workload.duration_s * workload.text_tokens_per_sec)
    qa_tokens = workload.qa_prompt_tokens + workload.qa_answer_tokens
    bytes_per_token = spec.kv_bytes_per_token

    eff_vision_sec = min(workload.duration_s, policy.vision_window_sec)
    stream_vision = round(eff_vision_sec * video_tokens_per_sec)
    stream_text = min(total_text, policy.sink_tokens + policy.text_window_tokens)
    stream_tokens = stream_text + stream_vision + qa_tokens
    stream_gib = stream_tokens * bytes_per_token / _GIB_BYTES
    stream_max_pos = max(0, stream_tokens - 1)
    stream_res = StrategyResult(
        strategy="streaming_vlm",
        retained_gpu_tokens=stream_tokens,
        peak_gpu_kv_gib=stream_gib,
        offloaded_host_gib=0.0,
        max_rope_pos_id=stream_max_pos,
        exceeds_kv_budget=stream_gib > workload.gpu_kv_budget_gib,
        exceeds_context_len=stream_tokens > workload.max_model_len,
        qa_reload_ms=0.0,
        supports_arbitrary_past_qa=False,
    )

    retrieved_tubes = (
        0
        if policy.rekv_retrieve_frames == 0
        else min(
            grid_t,
            math.ceil(policy.rekv_retrieve_frames / spec.temporal_patch_size),
        )
    )
    retrieved_tokens = retrieved_tubes * tokens_per_tube
    rekv_tokens = max(policy.rekv_window_tokens, retrieved_tokens + qa_tokens)
    rekv_gib = rekv_tokens * bytes_per_token / _GIB_BYTES
    offloaded_gib = total_video_tokens * bytes_per_token / _GIB_BYTES
    qa_reload_ms = (
        retrieved_tokens * bytes_per_token / (workload.pcie_bw_gb_s * 1e9)
    ) * 1e3
    rekv_max_pos = max(0, rekv_tokens - 1)
    rekv_res = StrategyResult(
        strategy="rekv_retrieval",
        retained_gpu_tokens=rekv_tokens,
        peak_gpu_kv_gib=rekv_gib,
        offloaded_host_gib=offloaded_gib,
        max_rope_pos_id=rekv_max_pos,
        exceeds_kv_budget=rekv_gib > workload.gpu_kv_budget_gib,
        exceeds_context_len=rekv_tokens > workload.max_model_len,
        qa_reload_ms=qa_reload_ms,
        supports_arbitrary_past_qa=True,
    )
    return stream_res, rekv_res


def simulate_long_video_strategies(
    spec: VideoModelSpec,
    workload: StreamWorkloadConfig,
    policy: StreamingPolicyConfig,
) -> dict[str, StrategyResult]:
    """Simulate Dense, EVS, StreamingVLM, and ReKV over a long video stream."""
    factor = spec.patch_size * spec.spatial_merge_size
    if workload.frame_height % factor != 0 or workload.frame_width % factor != 0:
        raise ValueError(
            f"Frame size ({workload.frame_height}, {workload.frame_width}) must be "
            f"multiples of {factor}"
        )

    total_frames = max(1, math.floor(workload.duration_s * workload.sample_fps))
    (grid_t, _, _), total_video_tokens, _ = compute_video_grid_and_kv_bytes(
        total_frames, workload.frame_height, workload.frame_width, spec
    )
    dense_res, evs_res = _simulate_dense_and_evs(
        spec, workload, policy, grid_t, total_video_tokens
    )
    stream_res, rekv_res = _simulate_streaming_and_rekv(
        spec, workload, policy, grid_t, total_video_tokens
    )
    return {
        "dense_full": dense_res,
        "evs_pruned": evs_res,
        "streaming_vlm": stream_res,
        "rekv_retrieval": rekv_res,
    }
