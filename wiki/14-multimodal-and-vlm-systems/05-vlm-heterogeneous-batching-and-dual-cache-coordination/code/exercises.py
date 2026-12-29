"""Exercise skeletons for Chapter 14 Section 05.

Covers heterogeneous MLLM batching (HydraInfer stage-level batching, SGLang
DP patch chunking, ElasticMM burst-tolerance allocation) and two-level
KV/Encoder cache coordination (vLLM partial-hit rollback, speculative eviction
restore, blocked-waiter admission reclamation, and joint KV/EC routing).
All functions run on plain CPU without GPU or vLLM/SGLang runtime dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _check_finite_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return out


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
class HeterogeneousRequest:
    """One incoming text-only or multimodal serving request."""

    req_id: str
    arrival_ms: float
    prompt_tokens: int
    image_count: int
    output_tokens: int
    ttft_slo_ms: float
    tpot_slo_ms: float

    def __post_init__(self) -> None:
        _check_non_empty_str(self.req_id, "req_id")
        _check_finite_non_negative(self.arrival_ms, "arrival_ms")
        _check_positive_int(self.prompt_tokens, "prompt_tokens")
        _check_non_negative_int(self.image_count, "image_count")
        _check_positive_int(self.output_tokens, "output_tokens")
        _check_finite_positive(self.ttft_slo_ms, "ttft_slo_ms")
        _check_finite_positive(self.tpot_slo_ms, "tpot_slo_ms")


@dataclass(frozen=True)
class ClusterBatchSimResult:
    """Summary metrics from simulating heterogeneous multimodal batching."""

    policy_name: str
    total_requests: int
    slo_met_requests: int
    slo_attainment: float
    goodput_rps: float
    p99_ttft_ms: float
    p99_tpot_ms: float
    max_tpot_ms: float
    tpot_violation_steps: int


@dataclass(frozen=True)
class VitChunkPartitionResult:
    """Patch-bounded contiguous ViT chunking and per-DP-rank load summary."""

    chunks: tuple[tuple[int, int], ...]
    chunk_peak_loads: tuple[tuple[int, ...], ...]
    used_fast_bound: bool


@dataclass(frozen=True)
class ElasticGroupDemand:
    """Average instance demand of one modality group."""

    group_name: str
    avg_instances: float

    def __post_init__(self) -> None:
        _check_non_empty_str(self.group_name, "group_name")
        _check_finite_positive(self.avg_instances, "avg_instances")


@dataclass(frozen=True)
class ElasticAllocationResult:
    """Proactive ElasticMM burst-tolerance allocation across modality groups."""

    assigned_instances: dict[str, int]
    burst_tolerances: dict[str, float]
    min_burst_tolerance: float


@dataclass(frozen=True)
class MMImageSpan:
    """One multimodal feature span inside an expanded prompt."""

    mm_hash: str
    start_pos: int
    length: int
    num_embeds: int
    has_raw_media: bool = True

    def __post_init__(self) -> None:
        _check_non_empty_str(self.mm_hash, "mm_hash")
        _check_non_negative_int(self.start_pos, "start_pos")
        _check_positive_int(self.length, "length")
        _check_positive_int(self.num_embeds, "num_embeds")
        if not isinstance(self.has_raw_media, bool):
            raise ValueError("has_raw_media must be a bool")

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.length


@dataclass(frozen=True)
class DualCacheRequest:
    """Request queued for coordinated KV + Encoder cache admission."""

    req_id: str
    total_tokens: int
    prefix_hit_tokens: int
    images: tuple[MMImageSpan, ...]

    def __post_init__(self) -> None:
        _check_non_empty_str(self.req_id, "req_id")
        _check_positive_int(self.total_tokens, "total_tokens")
        _check_non_negative_int(self.prefix_hit_tokens, "prefix_hit_tokens")
        if self.prefix_hit_tokens > self.total_tokens:
            raise ValueError("prefix_hit_tokens cannot exceed total_tokens")
        if not isinstance(self.images, tuple):
            raise ValueError("images must be a tuple of MMImageSpan")
        prev_end = 0
        for img in self.images:
            if img.start_pos < prev_end or img.end_pos > self.total_tokens:
                msg = (
                    f"invalid image span [{img.start_pos}, {img.end_pos}) "
                    f"in request {self.req_id}"
                )
                raise ValueError(msg)
            prev_end = img.end_pos


@dataclass(frozen=True)
class DualCacheStepReport:
    """Outcome of one coordinated scheduling step."""

    admitted_req_ids: tuple[str, ...]
    skipped_partial_hit_req_ids: tuple[str, ...]
    failed_kv_oom_req_ids: tuple[str, ...]
    metadata_missing_req_ids: tuple[str, ...]
    ec_evicted_hashes: tuple[str, ...]
    ec_restored_hashes: tuple[str, ...]
    ec_free_slots: int
    ec_freeable_queue: tuple[str, ...]
    kv_free_blocks: int


@dataclass(frozen=True)
class ReplicaCacheView:
    """Snapshot of one P/PD or E replica's KV and Encoder cache residency."""

    replica_id: str
    role: Literal["E", "PD"]
    kv_prefix_hit_tokens: int = 0
    ec_resident_hashes: frozenset[str] = frozenset()
    queue_penalty_ms: float = 0.0

    def __post_init__(self) -> None:
        _check_non_empty_str(self.replica_id, "replica_id")
        if self.role not in ("E", "PD"):
            raise ValueError(f"invalid role: {self.role!r}")
        _check_non_negative_int(self.kv_prefix_hit_tokens, "kv_prefix_hit_tokens")
        if not isinstance(self.ec_resident_hashes, frozenset):
            raise ValueError("ec_resident_hashes must be a frozenset")
        _check_finite_non_negative(self.queue_penalty_ms, "queue_penalty_ms")


@dataclass(frozen=True)
class DualRouteDecision:
    """Joint EPD routing outcome across PD and E replicas."""

    strategy: str
    selected_pd_replica: str
    covered_by_kv_hashes: tuple[str, ...]
    dispatched_to_e: dict[str, str]
    ec_cache_hit_hashes: tuple[str, ...]
    estimated_encode_ms: float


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
    raise NotImplementedError("Implement simulate_heterogeneous_batching in answers.py")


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
    raise NotImplementedError("Implement partition_vit_miss_chunks in answers.py")


def allocate_elastic_burst_instances(
    groups: Sequence[ElasticGroupDemand],
    total_instances: int,
) -> ElasticAllocationResult:
    """Greedily allocate elastic instances to maximize min burst tolerance bt(i)."""
    raise NotImplementedError(
        "Implement allocate_elastic_burst_instances in answers.py"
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
        _check_positive_int(ec_capacity_embeds, "ec_capacity_embeds")
        _check_positive_int(kv_capacity_blocks, "kv_capacity_blocks")
        _check_positive_int(block_size, "block_size")
        if ec_compute_budget is not None:
            _check_positive_int(ec_compute_budget, "ec_compute_budget")
        raise NotImplementedError(
            "Implement DualCacheCoordinatedScheduler in answers.py"
        )

    def seed_ec(self, mm_hash: str, num_embeds: int) -> None:
        """Seed an unreferenced entry into EC freeable FIFO."""
        raise NotImplementedError

    def schedule_step(
        self, requests: Sequence[DualCacheRequest]
    ) -> DualCacheStepReport:
        """Run one coordinated EC planning + KV slot allocation step."""
        raise NotImplementedError


class ECCPUAdmissionPool:
    """Simulate vLLM ECCPUScheduler capacity waiters and KV-blocked reclamation."""

    def __init__(self, total_blocks: int) -> None:
        _check_positive_int(total_blocks, "total_blocks")
        raise NotImplementedError("Implement ECCPUAdmissionPool in answers.py")

    def set_waiting_kv_lookup_blocked(self, req_id: str, blocked: bool) -> None:
        raise NotImplementedError

    def reserve_admission(
        self, req_id: str, required_blocks: dict[str, int], *, running: bool = False
    ) -> bool:
        raise NotImplementedError

    def release_admission(self, req_id: str, *, leave_queue: bool = False) -> None:
        raise NotImplementedError

    def first_eligible_waiter(self) -> str | None:
        raise NotImplementedError


def route_multimodal_epd_request(
    request: DualCacheRequest,
    replicas: Sequence[ReplicaCacheView],
    *,
    encode_ms_per_image: float = 35.0,
    strategy: Literal["naive_e_first", "joint_kv_first"] = "joint_kv_first",
) -> DualRouteDecision:
    """Compare naive E-first routing against KV-first + EC-aware joint routing."""
    raise NotImplementedError("Implement route_multimodal_epd_request in answers.py")
