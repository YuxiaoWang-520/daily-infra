"""Starter definitions and interfaces for Section 10.03 weight-sync exercises.

Exercise 1: Exact Parallelism Resharding & Tensor-Name Remapper
    Transform a training model sharded with (TP_train, PP_train, FSDP_train) and
    split HF projections (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
    down_proj) — plus Megatron-Core GQA interleaved linear_qkv un-interleaving —
    into Rollout replicas sharded with (TP_rollout, PP_rollout=1) and vLLM fused
    qkv_proj / gate_up_proj in BF16. Verify raw-bit-exact reconstruction and
    compute exact cross-rank bytes moved.

Exercise 2: Bucketed Weight-Sync Memory & Latency Model
    Compare disk checkpoint roundtrip, unbucketed full-gather, and double-buffered
    bucketed pipelined transfer across bucket_size_mb in {64, 256, 512, 2048, full}
    for a 70B BF16 model under colocated NVLink and disaggregated RDMA topologies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

import torch

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
GB_SI = 1_000_000_000

ShardKind = Literal["col", "row"]
Topology = Literal["colocated_nvlink", "disaggregated_rdma"]
SyncMode = Literal["disk_checkpoint", "unbucketed_full", "bucketed_pipelined"]

VALID_TOPOLOGIES: tuple[Topology, ...] = ("colocated_nvlink", "disaggregated_rdma")
VALID_SYNC_MODES: tuple[SyncMode, ...] = (
    "disk_checkpoint",
    "unbucketed_full",
    "bucketed_pipelined",
)


@dataclass(frozen=True)
class QkvHeadSpec:
    """Attention head geometry for Megatron-Core <-> HF QKV layout conversion."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int

    def validate(self) -> None:
        """Validate positive head counts/dimensions and GQA group divisibility."""
        if self.num_q_heads <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("num_q_heads, num_kv_heads, and head_dim must be positive")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")

    @property
    def heads_per_group(self) -> int:
        """Number of Query heads sharing each Key/Value head (GQA group size)."""
        return self.num_q_heads // self.num_kv_heads

    @property
    def q_dim(self) -> int:
        """Total Query projection output rows (num_q_heads * head_dim)."""
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        """Total Key or Value projection output rows (num_kv_heads * head_dim)."""
        return self.num_kv_heads * self.head_dim


@dataclass(frozen=True)
class TransformerSpec:
    """Tiny GQA Transformer layer dimensions used for exact resharding tests."""

    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int

    def validate(self) -> None:
        """Validate layer dimensions and attention head consistency."""
        if self.num_layers <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError(
                "num_layers, hidden_size, and intermediate_size must be positive"
            )
        self.qkv_head_spec.validate()
        if self.num_q_heads * self.head_dim != self.hidden_size:
            raise ValueError("num_q_heads * head_dim must equal hidden_size")

    @property
    def qkv_head_spec(self) -> QkvHeadSpec:
        """Attention head specification derived from this TransformerSpec."""
        return QkvHeadSpec(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )

    @property
    def q_dim(self) -> int:
        """Total Query projection output rows (num_q_heads * head_dim)."""
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        """Total Key or Value projection output rows (num_kv_heads * head_dim)."""
        return self.num_kv_heads * self.head_dim


@dataclass(frozen=True)
class ParallelConfig:
    """Parallelism degrees for training and colocated rollout."""

    tp_train: int
    pp_train: int
    fsdp_train: int
    tp_rollout: int
    pp_rollout: int = 1

    @property
    def world_size(self) -> int:
        """Total GPU count W = tp_train * pp_train * fsdp_train."""
        return self.tp_train * self.pp_train * self.fsdp_train

    @property
    def num_rollout_replicas(self) -> int:
        """Number of independent colocated rollout DP replicas W // tp_rollout."""
        return self.world_size // self.tp_rollout


@dataclass(frozen=True)
class ReshardTrafficReport:
    """Exact cross-rank byte movement comparison for colocated resharding.

    ``savings_vs_naive_ratio`` is:
      - ``naive_gather_broadcast_bytes / direct_min_overlap_bytes`` when direct > 0;
      - ``1.0`` when both naive and direct traffic are 0 (e.g., ``world_size == 1``);
      - ``None`` when direct traffic is 0 while naive traffic > 0 (unbounded ratio,
        represented as JSON ``null`` so strict ``allow_nan=False`` never fails).
    """

    world_size: int
    total_model_bf16_bytes: int
    per_rollout_gpu_required_bytes: int
    avg_local_hit_bytes: float
    naive_gather_broadcast_bytes: int
    subgroup_allgather_bytes: int
    direct_min_overlap_bytes: int
    subgroup_size: int
    savings_vs_naive_ratio: float | None


@dataclass(frozen=True)
class SyncHardwareProfile:
    """Analytical hardware and topology parameters for Exercise 2."""

    name: str
    topology: Topology
    total_params: int
    dtype_bytes: int
    num_rollout_ranks: int
    gather_bw_gb_s: float
    transfer_bw_gb_s: float
    bucket_ctrl_overhead_ms: float
    tree_hop_latency_ms: float
    available_hbm_gib: float
    disk_write_bw_gb_s: float
    disk_read_bw_gb_s: float
    disk_fsync_overhead_s: float
    num_layers: int = 80


@dataclass(frozen=True)
class BucketSyncMetrics:
    """Predicted transient memory, latency breakdown, and feasibility for one mode."""

    mode: SyncMode
    bucket_label: str
    bucket_size_bytes: int
    num_buckets: int
    peak_transient_hbm_gib: float
    fits_hbm: bool
    fixed_overhead_s: float
    data_transfer_s: float
    pipeline_bubble_s: float
    total_sync_s: float
    effective_bw_gb_s: float


class TransformerSpecDict(TypedDict):
    """JSON-serializable representation of TransformerSpec."""

    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int


class ParallelConfigDict(TypedDict):
    """JSON-serializable representation of ParallelConfig."""

    tp_train: int
    pp_train: int
    fsdp_train: int
    tp_rollout: int
    pp_rollout: int


class ReshardTrafficReportDict(TypedDict):
    """JSON-serializable representation of ReshardTrafficReport."""

    world_size: int
    total_model_bf16_bytes: int
    per_rollout_gpu_required_bytes: int
    avg_local_hit_bytes: float
    naive_gather_broadcast_bytes: int
    subgroup_allgather_bytes: int
    direct_min_overlap_bytes: int
    subgroup_size: int
    savings_vs_naive_ratio: float | None


class Exercise1CaseDict(TypedDict):
    """Result record for one parallelism configuration in Exercise 1."""

    config: ParallelConfigDict
    num_rollout_replicas: int
    all_replicas_bit_exact_bf16: bool
    traffic: ReshardTrafficReportDict


class Exercise1SuiteReport(TypedDict):
    """Structured CPU verification report for Exercise 1."""

    spec: TransformerSpecDict
    megatron_qkv_roundtrip_bit_exact: bool
    naive_contiguous_split_corrupts_gqa: bool
    cases: list[Exercise1CaseDict]


class SyncHardwareProfileDict(TypedDict):
    """JSON-serializable representation of SyncHardwareProfile."""

    name: str
    topology: Topology
    total_params: int
    dtype_bytes: int
    num_rollout_ranks: int
    gather_bw_gb_s: float
    transfer_bw_gb_s: float
    bucket_ctrl_overhead_ms: float
    tree_hop_latency_ms: float
    available_hbm_gib: float
    disk_write_bw_gb_s: float
    disk_read_bw_gb_s: float
    disk_fsync_overhead_s: float
    num_layers: int


class BucketSyncMetricsDict(TypedDict):
    """JSON-serializable representation of BucketSyncMetrics."""

    mode: SyncMode
    bucket_label: str
    bucket_size_bytes: int
    num_buckets: int
    peak_transient_hbm_gib: float
    fits_hbm: bool
    fixed_overhead_s: float
    data_transfer_s: float
    pipeline_bubble_s: float
    total_sync_s: float
    effective_bw_gb_s: float


class Exercise2ProfileReport(TypedDict):
    """Sweep results for one 70B hardware profile in Exercise 2."""

    profile: SyncHardwareProfileDict
    results: list[BucketSyncMetricsDict]
    best_feasible_bucket: str
    best_feasible_sync_s: float


class Exercise2SuiteReport(TypedDict):
    """Structured analytical sweep report for Exercise 2."""

    profiles: list[Exercise2ProfileReport]


def uninterleave_megatron_qkv(
    linear_qkv_weight: torch.Tensor,
    head_spec: QkvHeadSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert Megatron GQA interleaved linear_qkv into HF (q_proj, k_proj, v_proj).

    Megatron-Core stores linear_qkv with logical layout:
        [num_kv_heads, heads_per_group + 2, head_dim, hidden_size]
    flattened to [(num_q_heads + 2 * num_kv_heads) * head_dim, hidden_size].
    """
    raise NotImplementedError(
        "Implement Megatron GQA linear_qkv un-interleaving in answers.py"
    )


def interleave_hf_to_megatron_qkv(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    head_spec: QkvHeadSpec,
) -> torch.Tensor:
    """Pack HF (q_proj, k_proj, v_proj) into Megatron-Core interleaved linear_qkv."""
    raise NotImplementedError(
        "Implement HF-to-Megatron GQA linear_qkv interleaving in answers.py"
    )


def shard_training_weights(
    full_weights_fp32: dict[str, torch.Tensor],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> list[dict[str, torch.Tensor]]:
    """Shard full FP32 HF weights across W = TP_train * PP_train * FSDP_train GPUs."""
    raise NotImplementedError("Implement training weight sharding in answers.py")


def reshard_training_to_rollout(
    train_shards: list[dict[str, torch.Tensor]],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> tuple[list[dict[str, torch.Tensor]], ReshardTrafficReport]:
    """Reshard FP32 training shards into BF16 vLLM rollout replicas with fused QKV."""
    raise NotImplementedError("Implement training-to-rollout resharding in answers.py")


def model_bucketed_weight_sync(
    profile: SyncHardwareProfile,
    bucket_size_mb: int | None,
    *,
    mode: SyncMode = "bucketed_pipelined",
) -> BucketSyncMetrics:
    """Compute transient HBM, latency breakdown, and total sync wall-clock time."""
    raise NotImplementedError("Implement bucketed weight-sync model in answers.py")
