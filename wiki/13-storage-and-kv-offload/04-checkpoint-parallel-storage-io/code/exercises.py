"""Starter stubs for Section 13.04: Checkpoint parallel storage I/O and tail latency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

MIB = 1024 * 1024
GIB = 1024 * MIB
S3_MIN_PART_BYTES = 5 * MIB
S3_MAX_PART_BYTES = 5 * GIB
S3_MAX_PARTS = 10_000
# AWS S3 qfacts.html (2026): max object size 48.8 TiB (= 10,000 * 5 GiB = 50,000 GiB)
S3_MAX_OBJECT_BYTES = S3_MAX_PARTS * S3_MAX_PART_BYTES


@dataclass(frozen=True)
class WriteOp:
    """Single contiguous checkpoint write request issued by one rank."""

    rank: int
    offset: int
    size_bytes: int


@dataclass(frozen=True)
class StripingAnalysis:
    """Stripe mapping, cross-boundary split count, and LDLM extent-lock conflicts."""

    mode: Literal["shared_file", "file_per_rank"]
    stripe_size: int
    stripe_count: int
    total_bytes: int
    total_stripe_segments: int
    cross_boundary_splits: int
    ldlm_conflict_pairs: int
    ost_bytes: tuple[int, ...]


@dataclass(frozen=True)
class SliceWriteAmpReport:
    """Storage write-amplification check for a CPU Tensor view vs minimal clone."""

    logical_bytes: int
    raw_storage_bytes: int
    cloned_storage_bytes: int
    raw_amplification_ratio: float
    cloned_matches_values: bool
    isolated_from_mutation: bool


@dataclass(frozen=True)
class S3MultipartPlan:
    """Validated S3/object-store multipart upload plan with hash-partitioned prefix."""

    object_key: str
    object_size_bytes: int
    part_size_bytes: int
    num_parts: int
    last_part_bytes: int
    min_compliant_part_bytes: int
    prefix_bucket: str


@dataclass(frozen=True)
class SaveItemSpec:
    """Checkpoint state item eligible for saving by one or more replica ranks."""

    item_id: str
    size_bytes: int
    candidate_ranks: tuple[int, ...]


@dataclass(frozen=True)
class WorkloadBalanceReport:
    """Per-rank load summary after deduplicating replicated DP checkpoint items."""

    mode: Literal["lowest_rank", "worst_fit"]
    rank_bytes: tuple[int, ...]
    max_bytes: int
    min_bytes: int
    mean_bytes: float
    imbalance_ratio: float


@dataclass(frozen=True)
class TailSimConfig:
    """Configuration for Monte Carlo cluster checkpoint save tail-latency simulation."""

    num_ranks: int
    rank_bytes: tuple[int, ...]
    per_rank_nominal_bw_gbps: float
    cluster_agg_cap_gbps: float
    ckpt_interval_s: float
    load_time_s: float
    sync_block_s: float
    lognormal_sigma: float = 0.25
    straggler_prob: float = 0.01
    straggler_slowdown: float = 3.5
    lock_penalty_factor: float = 1.0
    trials: int = 200
    seed: int = 42


@dataclass(frozen=True)
class TailSimReport:
    """Aggregated tail-latency percentiles, backpressure stalls, and ETTR metrics."""

    p50_save_s: float
    p95_save_s: float
    p99_save_s: float
    mean_save_s: float
    mean_effective_block_s: float
    backpressure_rate: float
    ettr_bytecheckpoint: float


@dataclass(frozen=True)
class AtomicCommitReport:
    """Verification summary of LPT bucketed files and atomic metadata commit."""

    bucket_count: int
    file_sizes: tuple[int, ...]
    metadata_exists: bool
    leftover_tmp_files: int
    total_written_bytes: int


def analyze_lustre_striping(
    writes: tuple[WriteOp, ...],
    stripe_size: int,
    stripe_count: int,
    mode: Literal["shared_file", "file_per_rank"],
) -> StripingAnalysis:
    """Map rank writes onto Lustre stripes/OSTs and count LDLM extent-lock conflicts."""
    raise NotImplementedError("Implement analyze_lustre_striping in Exercise 1.")


def measure_tensor_slice_write_amplification(
    tensor: torch.Tensor,
) -> SliceWriteAmpReport:
    """Measure storage write amplification on a Tensor view and check isolation."""
    raise NotImplementedError(
        "Implement measure_tensor_slice_write_amplification in Exercise 1."
    )


def plan_s3_multipart_upload(
    object_size_bytes: int,
    target_part_size_bytes: int,
    base_prefix: str,
    object_name: str,
    prefix_hex_chars: int = 2,
) -> S3MultipartPlan:
    """Validate S3 multipart limits and attach a deterministic hash prefix."""
    raise NotImplementedError("Implement plan_s3_multipart_upload in Exercise 1.")


def balance_dp_save_workload(
    items: tuple[SaveItemSpec, ...],
    num_ranks: int,
    mode: Literal["lowest_rank", "worst_fit"],
) -> WorkloadBalanceReport:
    """Assign each replicated item to a single writer rank and measure load skew."""
    raise NotImplementedError("Implement balance_dp_save_workload in Exercise 2.")


def simulate_tail_latency_and_ettr(cfg: TailSimConfig) -> TailSimReport:
    """Simulate cluster-wide max-rank save time, async backpressure, and ETTR."""
    raise NotImplementedError("Implement simulate_tail_latency_and_ettr in Exercise 2.")


def verify_atomic_checkpoint_dir(
    target_dir: Path,
    item_payloads: tuple[tuple[str, bytes], ...],
    thread_count: int,
    single_file_per_rank: bool,
) -> AtomicCommitReport:
    """Write LPT-bucketed payload files and commit metadata via fsync + replace."""
    raise NotImplementedError("Implement verify_atomic_checkpoint_dir in Exercise 2.")
