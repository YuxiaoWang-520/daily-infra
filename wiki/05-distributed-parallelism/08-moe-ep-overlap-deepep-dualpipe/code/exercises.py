"""Starter interfaces and dataclasses for Section 05.08 exercises."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class TopologyConfig:
    """Cluster and MoE topology parameters for DeepEP routing and traffic modeling."""

    num_scaleout_ranks: int
    num_scaleup_ranks: int
    num_experts: int
    expert_alignment: int = 128
    hidden_bytes: int = 2048
    fp8_bytes: int = 1056
    ib_bw_gbs: float = 50.0
    nvlink_bw_gbs: float = 160.0

    def __post_init__(self) -> None:
        if self.num_scaleout_ranks <= 0 or self.num_scaleup_ranks <= 0:
            raise ValueError("num_scaleout_ranks and num_scaleup_ranks must be > 0")
        if self.num_experts <= 0 or self.expert_alignment <= 0:
            raise ValueError("num_experts and expert_alignment must be > 0")
        if self.hidden_bytes <= 0 or self.fp8_bytes <= 0:
            raise ValueError("hidden_bytes and fp8_bytes must be > 0")
        if self.ib_bw_gbs <= 0.0 or self.nvlink_bw_gbs <= 0.0:
            raise ValueError("ib_bw_gbs and nvlink_bw_gbs must be > 0")

    @property
    def num_ranks(self) -> int:
        """Total EP world size."""
        return self.num_scaleout_ranks * self.num_scaleup_ranks

    @property
    def num_experts_per_rank(self) -> int:
        """Number of local experts hosted by each rank."""
        if self.num_experts % self.num_ranks != 0:
            raise ValueError("num_experts must be divisible by num_ranks")
        return self.num_experts // self.num_ranks

    @property
    def num_experts_per_scaleout(self) -> int:
        """Number of experts hosted by each scale-out node."""
        return self.num_experts_per_rank * self.num_scaleup_ranks


@dataclass(frozen=True)
class HybridDispatchPlan:
    """Per-rank communication volume summary for naive vs direct vs hybrid."""

    src_rank: int
    num_tokens: int
    naive_ib_tokens: int
    naive_nvlink_tokens: int
    direct_ib_tokens: int
    direct_nvlink_tokens: int
    hybrid_ib_tokens: int
    hybrid_nvlink_tokens: int
    hybrid_ib_bytes_bf16: int
    hybrid_nvlink_bytes_bf16: int
    hybrid_ib_bytes_fp8: int
    hybrid_nvlink_bytes_fp8: int
    max_target_nodes_per_token: int


@dataclass(frozen=True)
class RankReceiveLayout:
    """Receive counts and alignment prefix sums on one rank after Notify."""

    rank: int
    unaligned_counts: tuple[int, ...]
    aligned_counts: tuple[int, ...]
    expert_starts: tuple[int, ...]
    psum_per_expert: tuple[int, ...]
    total_expanded_slots: int
    dedup_recv_from_ranks: tuple[int, ...]


@dataclass(frozen=True)
class HybridStepResult:
    """Outputs and gradient checks from Hybrid Dispatch -> MoE -> Combine."""

    outputs: list[torch.Tensor]
    dx_list: list[torch.Tensor]
    dweight_list: list[torch.Tensor]
    dispatch_ib_tokens: int
    dispatch_nvlink_tokens: int
    combine_ib_tokens: int
    combine_nvlink_tokens: int


@dataclass(frozen=True)
class PipelineTimingConfig:
    """Timing and scale configuration for DualPipe schedule simulation."""

    pp_size: int
    num_chunks: int
    f_time: float = 1.0
    b_time: float = 2.0
    w_time: float = 1.0
    fb_time: float = 3.0
    p2p_comm_time: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.f_time < 0.0
            or self.b_time < 0.0
            or self.w_time < 0.0
            or self.fb_time < 0.0
            or self.p2p_comm_time < 0.0
        ):
            raise ValueError("All pipeline timing fields must be >= 0")
        if self.b_time < self.w_time:
            raise ValueError("b_time must be >= w_time so B_in is non-negative")


OpKind = Literal["F", "B", "B_in", "W", "FB"]


@dataclass(frozen=True)
class ScheduledOp:
    """One scheduled computation unit on a DualPipe rank."""

    rank: int
    step_group: str
    kind: OpKind
    duration: float
    deps: tuple[tuple[str, int, int, int], ...]
    produces: tuple[tuple[str, int, int, int], ...]
    activation_delta: int
    wg_queue_delta: int


@dataclass(frozen=True)
class PipelineSimulationResult:
    """Execution metrics from event-driven DualPipe schedule simulation."""

    makespan: float
    rank_end_times: tuple[float, ...]
    rank_busy_times: tuple[float, ...]
    rank_idle_times: tuple[float, ...]
    rank_peak_activations: tuple[int, ...]
    theoretical_dualpipe_bubble: float
    theoretical_1f1b_bubble: float
    theoretical_zb1p_bubble: float
    max_wg_queue_depth: int


@dataclass(frozen=True)
class OverlapComparison:
    """Step latency and memory comparison across overlap strategies."""

    serial_time: float
    pingpong_2mb_time: float
    dualpipe_fb_time: float
    compute_slowdown_factor: float
    dualpipe_param_multiplier: int
    speedup_over_serial: float


def plan_hybrid_dispatch(
    topk_idx: torch.Tensor,
    src_rank: int,
    cfg: TopologyConfig,
) -> HybridDispatchPlan:
    """Count naive, direct, and DeepEP hybrid dispatch traffic for a rank."""
    raise NotImplementedError("Implement plan_hybrid_dispatch in answers.py")


def compute_aligned_expert_layout(
    all_topk_idx: Sequence[torch.Tensor],
    cfg: TopologyConfig,
) -> list[RankReceiveLayout]:
    """Compute Notify expert counts, alignment padding, and prefix sums."""
    raise NotImplementedError("Implement compute_aligned_expert_layout in answers.py")


def simulate_hybrid_dispatch_and_combine(
    x_per_rank: Sequence[torch.Tensor],
    topk_idx_per_rank: Sequence[torch.Tensor],
    topk_weights_per_rank: Sequence[torch.Tensor],
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    cfg: TopologyConfig,
    *,
    allow_multiple_reduction: bool = True,
) -> HybridStepResult:
    """Simulate DeepEP Dispatch -> aligned expert MLP -> Combine with autograd."""
    raise NotImplementedError(
        "Implement simulate_hybrid_dispatch_and_combine in answers.py"
    )


def estimate_deep_ep_comm_sms(
    num_ranks: int,
    num_scaleout_ranks: int,
    num_experts: int,
    num_topk: int,
    rdma_gbs: float,
    nvlink_gbs: float,
    *,
    sm_read_gbs: float = 180.0,
    sm_write_gbs: float = 45.0,
    prefer_overlap_with_compute: bool = True,
    num_device_sms: int = 132,
) -> int:
    """Estimate comm SM count matching EPBuffer.get_theoretical_num_sms."""
    raise NotImplementedError("Implement estimate_deep_ep_comm_sms in answers.py")


def build_dualpipe_schedule(cfg: PipelineTimingConfig) -> list[list[ScheduledOp]]:
    """Build the 8-step bidirectional DualPipe schedule across all PP ranks."""
    raise NotImplementedError("Implement build_dualpipe_schedule in answers.py")


def simulate_dualpipe_timeline(
    cfg: PipelineTimingConfig,
) -> PipelineSimulationResult:
    """Simulate DualPipe dependencies and compare against closed-form bubbles."""
    raise NotImplementedError("Implement simulate_dualpipe_timeline in answers.py")


def model_ep_overlap_step(
    attn_time: float,
    dispatch_time: float,
    moe_time: float,
    combine_time: float,
    p2p_time: float,
    *,
    total_sms: int = 132,
    comm_sms: int = 20,
    contention_alpha: float = 0.0,
) -> OverlapComparison:
    """Compare serial, 2-microbatch ping-pong, and DualPipe F&B overlap."""
    raise NotImplementedError("Implement model_ep_overlap_step in answers.py")
