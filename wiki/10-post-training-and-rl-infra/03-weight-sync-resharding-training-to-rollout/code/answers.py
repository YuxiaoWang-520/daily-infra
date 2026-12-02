"""Reference answers for Section 10.03: training-to-rollout weight sync and resharding.

All implementations run deterministically on CPU using PyTorch and the Python stdlib,
with strict static typing and explicit runtime input validation (no assert-based guards,
so tests pass under both normal and ``python3 -O`` execution).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from exercises import (
    GB_SI,
    GIB,
    MIB,
    VALID_SYNC_MODES,
    VALID_TOPOLOGIES,
    BucketSyncMetrics,
    BucketSyncMetricsDict,
    Exercise1CaseDict,
    Exercise1SuiteReport,
    Exercise2ProfileReport,
    Exercise2SuiteReport,
    ParallelConfig,
    ParallelConfigDict,
    QkvHeadSpec,
    ReshardTrafficReport,
    ReshardTrafficReportDict,
    ShardKind,
    SyncHardwareProfile,
    SyncHardwareProfileDict,
    SyncMode,
    TransformerSpec,
    TransformerSpecDict,
)

# Standard HF parameter suffixes per Transformer layer and TP sharding axis:
# "col" -> ColumnParallel (dim 0), "row" -> RowParallel (dim 1).
LAYER_PARAM_SHARDING: tuple[tuple[str, ShardKind], ...] = (
    ("self_attn.q_proj.weight", "col"),
    ("self_attn.k_proj.weight", "col"),
    ("self_attn.v_proj.weight", "col"),
    ("self_attn.o_proj.weight", "row"),
    ("mlp.gate_proj.weight", "col"),
    ("mlp.up_proj.weight", "col"),
    ("mlp.down_proj.weight", "row"),
)

_BF16_BYTES = 2
_Box2D = tuple[int, int, int, int]

_RAW_BIT_VIEW_DTYPE: dict[torch.dtype, torch.dtype] = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def tensors_bit_equal(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Compare two tensors by raw bit pattern (distinguishing -0.0 from +0.0)."""
    if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape or lhs.device != rhs.device:
        return False
    raw_dtype = _RAW_BIT_VIEW_DTYPE.get(lhs.dtype)
    if raw_dtype is not None:
        return bool(
            torch.equal(
                lhs.contiguous().view(raw_dtype),
                rhs.contiguous().view(raw_dtype),
            )
        )
    return bool(torch.equal(lhs, rhs))


def validate_parallel_config(spec: TransformerSpec, cfg: ParallelConfig) -> None:
    """Validate model dimensions and training/rollout parallelism compatibility."""
    spec.validate()
    if cfg.tp_train <= 0 or cfg.pp_train <= 0 or cfg.fsdp_train <= 0:
        raise ValueError("tp_train, pp_train, and fsdp_train must be positive")
    if cfg.tp_rollout <= 0:
        raise ValueError("tp_rollout must be positive")
    if cfg.pp_rollout != 1:
        raise ValueError(f"Rollout expects pp_rollout == 1, got {cfg.pp_rollout}")
    if cfg.world_size % cfg.tp_rollout != 0:
        raise ValueError(
            f"world_size ({cfg.world_size}) must be divisible by "
            f"tp_rollout ({cfg.tp_rollout})"
        )
    if spec.num_layers % cfg.pp_train != 0:
        raise ValueError(
            f"num_layers ({spec.num_layers}) must be divisible by "
            f"pp_train ({cfg.pp_train})"
        )
    for label, tp in (("tp_train", cfg.tp_train), ("tp_rollout", cfg.tp_rollout)):
        if spec.num_q_heads % tp != 0 or spec.num_kv_heads % tp != 0:
            raise ValueError(
                f"num_q_heads ({spec.num_q_heads}) and "
                f"num_kv_heads ({spec.num_kv_heads}) must be divisible by "
                f"{label} ({tp})"
            )
        if spec.intermediate_size % tp != 0:
            raise ValueError(
                f"intermediate_size ({spec.intermediate_size}) must be divisible by "
                f"{label} ({tp})"
            )

    local_dim0_candidates = (
        ("q_proj", spec.q_dim // cfg.tp_train),
        ("k_proj", spec.kv_dim // cfg.tp_train),
        ("v_proj", spec.kv_dim // cfg.tp_train),
        ("o_proj", spec.hidden_size),
        ("gate_proj", spec.intermediate_size // cfg.tp_train),
        ("up_proj", spec.intermediate_size // cfg.tp_train),
        ("down_proj", spec.hidden_size),
    )
    for name, dim0 in local_dim0_candidates:
        if dim0 % cfg.fsdp_train != 0:
            raise ValueError(
                f"Local TP dim0 of {name} ({dim0}) must be divisible by "
                f"fsdp_train ({cfg.fsdp_train}) for FSDP2 Shard(0)"
            )


def _param_full_shape(spec: TransformerSpec, suffix: str) -> tuple[int, int]:
    """Return full (rows, cols) logical shape of one HF parameter suffix."""
    if suffix == "self_attn.q_proj.weight":
        return (spec.q_dim, spec.hidden_size)
    if suffix in ("self_attn.k_proj.weight", "self_attn.v_proj.weight"):
        return (spec.kv_dim, spec.hidden_size)
    if suffix == "self_attn.o_proj.weight":
        return (spec.hidden_size, spec.q_dim)
    if suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
        return (spec.intermediate_size, spec.hidden_size)
    if suffix == "mlp.down_proj.weight":
        return (spec.hidden_size, spec.intermediate_size)
    raise ValueError(f"Unsupported parameter suffix: {suffix}")


def _train_coords(gpu_id: int, cfg: ParallelConfig) -> tuple[int, int, int]:
    """Map global GPU id -> (fsdp_rank, pp_rank, tp_rank) with TP innermost."""
    tp_rank = gpu_id % cfg.tp_train
    pp_rank = (gpu_id // cfg.tp_train) % cfg.pp_train
    fsdp_rank = gpu_id // (cfg.tp_train * cfg.pp_train)
    return fsdp_rank, pp_rank, tp_rank


def _rollout_coords(gpu_id: int, cfg: ParallelConfig) -> tuple[int, int]:
    """Map global GPU id -> (replica_rank, tp_rollout_rank)."""
    return gpu_id // cfg.tp_rollout, gpu_id % cfg.tp_rollout


def _train_box(
    shape: tuple[int, int],
    shard_kind: ShardKind,
    tp_rank: int,
    fsdp_rank: int,
    cfg: ParallelConfig,
) -> _Box2D:
    """Return logical 2D box (r0, r1, c0, c1) owned by one training rank."""
    rows, cols = shape
    if shard_kind == "col":
        tp_rows = rows // cfg.tp_train
        fsdp_rows = tp_rows // cfg.fsdp_train
        r0 = tp_rank * tp_rows + fsdp_rank * fsdp_rows
        return (r0, r0 + fsdp_rows, 0, cols)
    tp_cols = cols // cfg.tp_train
    fsdp_rows = rows // cfg.fsdp_train
    r0 = fsdp_rank * fsdp_rows
    c0 = tp_rank * tp_cols
    return (r0, r0 + fsdp_rows, c0, c0 + tp_cols)


def _rollout_box(
    shape: tuple[int, int],
    shard_kind: ShardKind,
    tp_rollout_rank: int,
    cfg: ParallelConfig,
) -> _Box2D:
    """Return logical 2D box (r0, r1, c0, c1) needed by one rollout TP rank."""
    rows, cols = shape
    if shard_kind == "col":
        tp_rows = rows // cfg.tp_rollout
        r0 = tp_rollout_rank * tp_rows
        return (r0, r0 + tp_rows, 0, cols)
    tp_cols = cols // cfg.tp_rollout
    c0 = tp_rollout_rank * tp_cols
    return (0, rows, c0, c0 + tp_cols)


def _intersect_box(box_a: _Box2D, box_b: _Box2D) -> _Box2D | None:
    """Return intersection (r0, r1, c0, c1) of two 2D boxes, or None if disjoint."""
    r0 = max(box_a[0], box_b[0])
    r1 = min(box_a[1], box_b[1])
    c0 = max(box_a[2], box_b[2])
    c1 = min(box_a[3], box_b[3])
    if r0 >= r1 or c0 >= c1:
        return None
    return (r0, r1, c0, c1)


def build_synthetic_hf_weights(
    spec: TransformerSpec,
    *,
    seed: int = 20261202,
) -> dict[str, torch.Tensor]:
    """Generate deterministic FP32 HF model weights with unique per-entry values."""
    spec.validate()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    weights: dict[str, torch.Tensor] = {}
    for layer_idx in range(spec.num_layers):
        for suffix, _kind in LAYER_PARAM_SHARDING:
            shape = _param_full_shape(spec, suffix)
            name = f"model.layers.{layer_idx}.{suffix}"
            tensor = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25
            weights[name] = tensor
    return weights


def interleave_hf_to_megatron_qkv(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    head_spec: QkvHeadSpec,
) -> torch.Tensor:
    """Pack HF (q_proj, k_proj, v_proj) into Megatron-Core GQA interleaved linear_qkv.

    Logical layout: [num_kv_heads, heads_per_group + 2, head_dim, hidden_size],
    flattened to [(num_q_heads + 2 * num_kv_heads) * head_dim, hidden_size].
    """
    head_spec.validate()
    if q_proj.ndim != 2 or k_proj.ndim != 2 or v_proj.ndim != 2:
        raise ValueError("q_proj, k_proj, and v_proj must be 2D matrices")
    if not (q_proj.dtype == k_proj.dtype == v_proj.dtype):
        raise ValueError(
            f"q_proj, k_proj, and v_proj dtypes must match, got "
            f"{q_proj.dtype}, {k_proj.dtype}, {v_proj.dtype}"
        )
    if not (q_proj.device == k_proj.device == v_proj.device):
        raise ValueError(
            f"q_proj, k_proj, and v_proj devices must match, got "
            f"{q_proj.device}, {k_proj.device}, {v_proj.device}"
        )

    hidden_size = q_proj.shape[1]
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")

    expected_q = (head_spec.q_dim, hidden_size)
    expected_kv = (head_spec.kv_dim, hidden_size)
    if tuple(q_proj.shape) != expected_q:
        raise ValueError(
            f"Expected q_proj shape {expected_q}, got {tuple(q_proj.shape)}"
        )
    if tuple(k_proj.shape) != expected_kv or tuple(v_proj.shape) != expected_kv:
        raise ValueError(
            f"Expected k_proj/v_proj shape {expected_kv}, got "
            f"{tuple(k_proj.shape)} and {tuple(v_proj.shape)}"
        )

    q_grouped = q_proj.reshape(
        head_spec.num_kv_heads,
        head_spec.heads_per_group,
        head_spec.head_dim,
        hidden_size,
    )
    k_grouped = k_proj.reshape(
        head_spec.num_kv_heads, 1, head_spec.head_dim, hidden_size
    )
    v_grouped = v_proj.reshape(
        head_spec.num_kv_heads, 1, head_spec.head_dim, hidden_size
    )
    interleaved = torch.cat([q_grouped, k_grouped, v_grouped], dim=1)
    total_rows = head_spec.q_dim + 2 * head_spec.kv_dim
    return interleaved.reshape(total_rows, hidden_size)


def uninterleave_megatron_qkv(
    linear_qkv_weight: torch.Tensor,
    head_spec: QkvHeadSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert Megatron GQA interleaved linear_qkv to HF (q_proj, k_proj, v_proj)."""
    head_spec.validate()
    if linear_qkv_weight.ndim != 2:
        raise ValueError("linear_qkv_weight must be a 2D tensor")

    expected_rows = head_spec.q_dim + 2 * head_spec.kv_dim
    if linear_qkv_weight.shape[0] != expected_rows:
        raise ValueError(
            f"Expected linear_qkv rows {expected_rows}, "
            f"got {linear_qkv_weight.shape[0]}"
        )
    hidden_size = linear_qkv_weight.shape[1]
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")

    g = head_spec.heads_per_group
    grouped = linear_qkv_weight.reshape(
        head_spec.num_kv_heads, g + 2, head_spec.head_dim, hidden_size
    )
    q_proj = grouped[:, :g, :, :].reshape(head_spec.q_dim, hidden_size)
    k_proj = grouped[:, g : g + 1, :, :].reshape(head_spec.kv_dim, hidden_size)
    v_proj = grouped[:, g + 1 : g + 2, :, :].reshape(head_spec.kv_dim, hidden_size)
    return q_proj.contiguous(), k_proj.contiguous(), v_proj.contiguous()


def shard_training_weights(
    full_weights_fp32: dict[str, torch.Tensor],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> list[dict[str, torch.Tensor]]:
    """Shard full FP32 HF weights across W = TP_train * PP_train * FSDP_train GPUs."""
    validate_parallel_config(spec, cfg)
    layers_per_pp = spec.num_layers // cfg.pp_train
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg.world_size)]

    for layer_idx in range(spec.num_layers):
        owner_pp = layer_idx // layers_per_pp
        for suffix, shard_kind in LAYER_PARAM_SHARDING:
            name = f"model.layers.{layer_idx}.{suffix}"
            if name not in full_weights_fp32:
                raise KeyError(f"Missing parameter in full_weights_fp32: {name}")
            tensor = full_weights_fp32[name]
            expected_shape = _param_full_shape(spec, suffix)
            if tensor.ndim != 2 or tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {expected_shape}, "
                    f"got {tuple(tensor.shape)}"
                )
            for gpu_id in range(cfg.world_size):
                fsdp_rank, pp_rank, tp_rank = _train_coords(gpu_id, cfg)
                if pp_rank != owner_pp:
                    continue
                r0, r1, c0, c1 = _train_box(
                    expected_shape, shard_kind, tp_rank, fsdp_rank, cfg
                )
                shards[gpu_id][name] = tensor[r0:r1, c0:c1].clone()
    return shards


def _overlapping_train_tp_ranks(
    tp_rollout_rank: int,
    tp_train: int,
    tp_rollout: int,
) -> list[int]:
    """Return training TP ranks whose partition overlaps rollout tp_rollout_rank."""
    lcm_tp = math.lcm(tp_train, tp_rollout)
    r_step = lcm_tp // tp_rollout
    t_step = lcm_tp // tp_train
    r_start = tp_rollout_rank * r_step
    r_end = r_start + r_step
    return [
        t_rank
        for t_rank in range(tp_train)
        if max(r_start, t_rank * t_step) < min(r_end, (t_rank + 1) * t_step)
    ]


@dataclass(frozen=True)
class _ParamCopyContext:
    """Shared context for copying one rollout GPU's parameter slices."""

    spec: TransformerSpec
    cfg: ParallelConfig
    train_shards: list[dict[str, torch.Tensor]]
    dst_gpu: int
    overlap_tp_set: frozenset[int]


@dataclass(frozen=True)
class _ParamTarget:
    """Descriptor for one HF parameter copied into a fused rollout tensor."""

    layer_idx: int
    suffix: str
    shard_kind: ShardKind
    dst_row_base: int


def _validate_single_train_gpu_shards(
    shard_map: dict[str, torch.Tensor],
    src_gpu: int,
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> None:
    """Validate all expected shard keys and exact 2D shapes for one training GPU."""
    layers_per_pp = spec.num_layers // cfg.pp_train
    fsdp_t, pp_t, tp_t = _train_coords(src_gpu, cfg)
    layer_start = pp_t * layers_per_pp
    for layer_idx in range(layer_start, layer_start + layers_per_pp):
        for suffix, shard_kind in LAYER_PARAM_SHARDING:
            src_name = f"model.layers.{layer_idx}.{suffix}"
            if src_name not in shard_map:
                raise KeyError(f"Missing shard {src_name!r} on training GPU {src_gpu}")
            tensor = shard_map[src_name]
            full_shape = _param_full_shape(spec, suffix)
            r0, r1, c0, c1 = _train_box(full_shape, shard_kind, tp_t, fsdp_t, cfg)
            expected = (r1 - r0, c1 - c0)
            if tensor.ndim != 2 or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"Shard {src_name!r} on training GPU {src_gpu} has shape "
                    f"{tuple(tensor.shape)}, expected {expected}"
                )


def _validate_train_shards(
    train_shards: list[dict[str, torch.Tensor]],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> None:
    """Validate that every training GPU holds exact 2D shard shapes for its PP stage."""
    if len(train_shards) != cfg.world_size:
        raise ValueError(
            f"Expected {cfg.world_size} training shards, got {len(train_shards)}"
        )
    for src_gpu, shard_map in enumerate(train_shards):
        _validate_single_train_gpu_shards(shard_map, src_gpu, spec, cfg)


def _allocate_rollout_shards(
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> list[dict[str, torch.Tensor]]:
    """Allocate zero-initialized BF16 vLLM fused parameter buffers per rollout GPU."""
    q_local = spec.q_dim // cfg.tp_rollout
    kv_local = spec.kv_dim // cfg.tp_rollout
    inter_local = spec.intermediate_size // cfg.tp_rollout

    rollout_shards: list[dict[str, torch.Tensor]] = []
    for _gpu_id in range(cfg.world_size):
        shard: dict[str, torch.Tensor] = {}
        for layer_idx in range(spec.num_layers):
            prefix = f"model.layers.{layer_idx}"
            shard[f"{prefix}.self_attn.qkv_proj.weight"] = torch.zeros(
                (q_local + 2 * kv_local, spec.hidden_size), dtype=torch.bfloat16
            )
            shard[f"{prefix}.self_attn.o_proj.weight"] = torch.zeros(
                (spec.hidden_size, q_local), dtype=torch.bfloat16
            )
            shard[f"{prefix}.mlp.gate_up_proj.weight"] = torch.zeros(
                (2 * inter_local, spec.hidden_size), dtype=torch.bfloat16
            )
            shard[f"{prefix}.mlp.down_proj.weight"] = torch.zeros(
                (spec.hidden_size, inter_local), dtype=torch.bfloat16
            )
        rollout_shards.append(shard)
    return rollout_shards


def _rollout_dest_mapping(
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> dict[str, tuple[str, int]]:
    """Map HF parameter suffixes to vLLM fused tensor suffixes and row offsets."""
    q_local = spec.q_dim // cfg.tp_rollout
    kv_local = spec.kv_dim // cfg.tp_rollout
    inter_local = spec.intermediate_size // cfg.tp_rollout
    return {
        "self_attn.q_proj.weight": ("self_attn.qkv_proj.weight", 0),
        "self_attn.k_proj.weight": ("self_attn.qkv_proj.weight", q_local),
        "self_attn.v_proj.weight": ("self_attn.qkv_proj.weight", q_local + kv_local),
        "self_attn.o_proj.weight": ("self_attn.o_proj.weight", 0),
        "mlp.gate_proj.weight": ("mlp.gate_up_proj.weight", 0),
        "mlp.up_proj.weight": ("mlp.gate_up_proj.weight", inter_local),
        "mlp.down_proj.weight": ("mlp.down_proj.weight", 0),
    }


def _copy_and_account_param(
    ctx: _ParamCopyContext,
    param: _ParamTarget,
    dst_tensor: torch.Tensor,
) -> tuple[int, int, int, int]:
    """Copy all intersecting training boxes for one param into dst_tensor.

    Returns ``(local_hit_bytes, direct_bytes, subgroup_bytes, written_elems)``.
    """
    layers_per_pp = ctx.spec.num_layers // ctx.cfg.pp_train
    owner_pp = param.layer_idx // layers_per_pp
    full_shape = _param_full_shape(ctx.spec, param.suffix)
    src_name = f"model.layers.{param.layer_idx}.{param.suffix}"
    _rep_r, tp_r = _rollout_coords(ctx.dst_gpu, ctx.cfg)
    dst_box = _rollout_box(full_shape, param.shard_kind, tp_r, ctx.cfg)

    local_hit = 0
    direct = 0
    subgroup = 0
    written_elems = 0

    for src_gpu in range(ctx.cfg.world_size):
        fsdp_t, pp_t, tp_t = _train_coords(src_gpu, ctx.cfg)
        if pp_t != owner_pp:
            continue
        src_box = _train_box(full_shape, param.shard_kind, tp_t, fsdp_t, ctx.cfg)

        if tp_t in ctx.overlap_tp_set and src_gpu != ctx.dst_gpu:
            shard_elems = (src_box[1] - src_box[0]) * (src_box[3] - src_box[2])
            subgroup += shard_elems * _BF16_BYTES

        ov = _intersect_box(src_box, dst_box)
        if ov is None:
            continue
        ov_r0, ov_r1, ov_c0, ov_c1 = ov
        ov_elems = (ov_r1 - ov_r0) * (ov_c1 - ov_c0)
        ov_bytes = ov_elems * _BF16_BYTES
        written_elems += ov_elems
        if src_gpu == ctx.dst_gpu:
            local_hit += ov_bytes
        else:
            direct += ov_bytes

        src_tensor = ctx.train_shards[src_gpu][src_name]
        src_slice = src_tensor[
            ov_r0 - src_box[0] : ov_r1 - src_box[0],
            ov_c0 - src_box[2] : ov_c1 - src_box[2],
        ].to(dtype=torch.bfloat16)
        dst_r0 = param.dst_row_base + (ov_r0 - dst_box[0])
        dst_r1 = param.dst_row_base + (ov_r1 - dst_box[0])
        dst_tensor[dst_r0:dst_r1, ov_c0 - dst_box[2] : ov_c1 - dst_box[2]].copy_(
            src_slice
        )

    return local_hit, direct, subgroup, written_elems


def _build_traffic_report(
    spec: TransformerSpec,
    cfg: ParallelConfig,
    total_local_hit_bytes: int,
    direct_cross_rank_bytes: int,
    subgroup_cross_rank_bytes: int,
) -> ReshardTrafficReport:
    """Compute naive baseline and assemble ReshardTrafficReport."""
    single_layer_bytes = sum(
        rows * cols * _BF16_BYTES
        for suffix, _kind in LAYER_PARAM_SHARDING
        for rows, cols in (_param_full_shape(spec, suffix),)
    )
    total_model_bf16_bytes = spec.num_layers * single_layer_bytes

    rank0_local_bytes = total_model_bf16_bytes // cfg.world_size
    naive_gather_bytes = total_model_bf16_bytes - rank0_local_bytes
    naive_broadcast_bytes = (cfg.world_size - 1) * total_model_bf16_bytes
    naive_total_bytes = naive_gather_bytes + naive_broadcast_bytes

    per_rollout_required = total_model_bf16_bytes // cfg.tp_rollout
    overlap_tp_count = max(
        len(_overlapping_train_tp_ranks(r, cfg.tp_train, cfg.tp_rollout))
        for r in range(cfg.tp_rollout)
    )
    subgroup_size = overlap_tp_count * cfg.pp_train * cfg.fsdp_train

    if direct_cross_rank_bytes == 0:
        savings_ratio: float | None = 1.0 if naive_total_bytes == 0 else None
    else:
        savings_ratio = naive_total_bytes / direct_cross_rank_bytes

    return ReshardTrafficReport(
        world_size=cfg.world_size,
        total_model_bf16_bytes=total_model_bf16_bytes,
        per_rollout_gpu_required_bytes=per_rollout_required,
        avg_local_hit_bytes=total_local_hit_bytes / cfg.world_size,
        naive_gather_broadcast_bytes=naive_total_bytes,
        subgroup_allgather_bytes=subgroup_cross_rank_bytes,
        direct_min_overlap_bytes=direct_cross_rank_bytes,
        subgroup_size=subgroup_size,
        savings_vs_naive_ratio=savings_ratio,
    )


def reshard_training_to_rollout(
    train_shards: list[dict[str, torch.Tensor]],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> tuple[list[dict[str, torch.Tensor]], ReshardTrafficReport]:
    """Reshard FP32 training shards into BF16 vLLM rollout replicas (fused QKV/MLP).

    Every rollout GPU pulls ONLY intersecting sub-boxes from training GPUs (converting
    FP32 -> BF16 on export), writes directly into vLLM's fused layout, and validates
    exact element coverage across all destination tensors.
    """
    validate_parallel_config(spec, cfg)
    _validate_train_shards(train_shards, spec, cfg)

    rollout_shards = _allocate_rollout_shards(spec, cfg)
    dest_mapping = _rollout_dest_mapping(spec, cfg)

    direct_cross_rank_bytes = 0
    subgroup_cross_rank_bytes = 0
    total_local_hit_bytes = 0
    total_written_elems = 0

    for dst_gpu in range(cfg.world_size):
        _rep_r, tp_r = _rollout_coords(dst_gpu, cfg)
        ctx = _ParamCopyContext(
            spec=spec,
            cfg=cfg,
            train_shards=train_shards,
            dst_gpu=dst_gpu,
            overlap_tp_set=frozenset(
                _overlapping_train_tp_ranks(tp_r, cfg.tp_train, cfg.tp_rollout)
            ),
        )
        for layer_idx in range(spec.num_layers):
            prefix = f"model.layers.{layer_idx}"
            for suffix, shard_kind in LAYER_PARAM_SHARDING:
                dst_suffix, dst_row_base = dest_mapping[suffix]
                dst_tensor = rollout_shards[dst_gpu][f"{prefix}.{dst_suffix}"]
                target = _ParamTarget(layer_idx, suffix, shard_kind, dst_row_base)
                hit, direct, subgroup, written = _copy_and_account_param(
                    ctx, target, dst_tensor
                )
                total_local_hit_bytes += hit
                direct_cross_rank_bytes += direct
                subgroup_cross_rank_bytes += subgroup
                total_written_elems += written

    report = _build_traffic_report(
        spec=spec,
        cfg=cfg,
        total_local_hit_bytes=total_local_hit_bytes,
        direct_cross_rank_bytes=direct_cross_rank_bytes,
        subgroup_cross_rank_bytes=subgroup_cross_rank_bytes,
    )
    expected_written_elems = (
        cfg.world_size * report.per_rollout_gpu_required_bytes // _BF16_BYTES
    )
    if total_written_elems != expected_written_elems:
        raise RuntimeError(
            f"Internal resharding coverage mismatch: wrote {total_written_elems} "
            f"elements, expected {expected_written_elems}"
        )
    return rollout_shards, report


def _validate_fused_shard_tensor(
    shard: dict[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, int],
    gpu_id: int,
) -> torch.Tensor:
    """Fetch and validate one fused BF16 rollout shard tensor."""
    if key not in shard:
        raise KeyError(f"Missing rollout tensor {key!r} on GPU {gpu_id}")
    tensor = shard[key]
    if tensor.ndim != 2 or tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Rollout tensor {key!r} on GPU {gpu_id} has shape "
            f"{tuple(tensor.shape)}, expected {expected_shape}"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError(
            f"Rollout tensor {key!r} on GPU {gpu_id} has dtype {tensor.dtype}, "
            f"expected torch.bfloat16"
        )
    return tensor


def _reconstruct_layer_from_replica(
    rollout_shards: list[dict[str, torch.Tensor]],
    base_gpu: int,
    layer_idx: int,
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> dict[str, torch.Tensor]:
    """Reassemble one Transformer layer's HF BF16 weights from a rollout replica."""
    q_local = spec.q_dim // cfg.tp_rollout
    kv_local = spec.kv_dim // cfg.tp_rollout
    inter_local = spec.intermediate_size // cfg.tp_rollout
    prefix = f"model.layers.{layer_idx}"
    parts: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("q", "k", "v", "o", "gate", "up", "down")
    }
    for tp_r in range(cfg.tp_rollout):
        gpu_id = base_gpu + tp_r
        shard = rollout_shards[gpu_id]
        qkv = _validate_fused_shard_tensor(
            shard,
            f"{prefix}.self_attn.qkv_proj.weight",
            (q_local + 2 * kv_local, spec.hidden_size),
            gpu_id,
        )
        o_proj = _validate_fused_shard_tensor(
            shard,
            f"{prefix}.self_attn.o_proj.weight",
            (spec.hidden_size, q_local),
            gpu_id,
        )
        gu = _validate_fused_shard_tensor(
            shard,
            f"{prefix}.mlp.gate_up_proj.weight",
            (2 * inter_local, spec.hidden_size),
            gpu_id,
        )
        down = _validate_fused_shard_tensor(
            shard,
            f"{prefix}.mlp.down_proj.weight",
            (spec.hidden_size, inter_local),
            gpu_id,
        )
        parts["q"].append(qkv[:q_local, :])
        parts["k"].append(qkv[q_local : q_local + kv_local, :])
        parts["v"].append(qkv[q_local + kv_local :, :])
        parts["o"].append(o_proj)
        parts["gate"].append(gu[:inter_local, :])
        parts["up"].append(gu[inter_local:, :])
        parts["down"].append(down)

    return {
        f"{prefix}.self_attn.q_proj.weight": torch.cat(parts["q"], dim=0),
        f"{prefix}.self_attn.k_proj.weight": torch.cat(parts["k"], dim=0),
        f"{prefix}.self_attn.v_proj.weight": torch.cat(parts["v"], dim=0),
        f"{prefix}.self_attn.o_proj.weight": torch.cat(parts["o"], dim=1),
        f"{prefix}.mlp.gate_proj.weight": torch.cat(parts["gate"], dim=0),
        f"{prefix}.mlp.up_proj.weight": torch.cat(parts["up"], dim=0),
        f"{prefix}.mlp.down_proj.weight": torch.cat(parts["down"], dim=1),
    }


def reconstruct_hf_from_rollout_replica(
    rollout_shards: list[dict[str, torch.Tensor]],
    spec: TransformerSpec,
    cfg: ParallelConfig,
    replica_id: int,
) -> dict[str, torch.Tensor]:
    """Reassemble full HF BF16 weights from one Rollout DP replica for verification."""
    validate_parallel_config(spec, cfg)
    if len(rollout_shards) != cfg.world_size:
        raise ValueError(
            f"Expected {cfg.world_size} rollout shards, got {len(rollout_shards)}"
        )
    if replica_id < 0 or replica_id >= cfg.num_rollout_replicas:
        raise ValueError(
            f"replica_id {replica_id} out of range [0, {cfg.num_rollout_replicas})"
        )

    base_gpu = replica_id * cfg.tp_rollout
    reconstructed: dict[str, torch.Tensor] = {}
    for layer_idx in range(spec.num_layers):
        reconstructed.update(
            _reconstruct_layer_from_replica(
                rollout_shards, base_gpu, layer_idx, spec, cfg
            )
        )
    return reconstructed


# ---------------------------------------------------------------------------
# Exercise 2: Bucketed Weight-Sync Memory & Latency Model
# ---------------------------------------------------------------------------


def _validate_hardware_profile(profile: SyncHardwareProfile) -> None:
    """Validate hardware profile fields, finiteness, and physical bounds."""
    if profile.topology not in VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported topology: {profile.topology}")
    if (
        profile.total_params <= 0
        or profile.dtype_bytes <= 0
        or profile.num_rollout_ranks <= 0
        or profile.num_layers <= 0
    ):
        raise ValueError(
            "total_params, dtype_bytes, num_rollout_ranks, and num_layers "
            "must be positive"
        )
    float_fields = (
        ("gather_bw_gb_s", profile.gather_bw_gb_s),
        ("transfer_bw_gb_s", profile.transfer_bw_gb_s),
        ("bucket_ctrl_overhead_ms", profile.bucket_ctrl_overhead_ms),
        ("tree_hop_latency_ms", profile.tree_hop_latency_ms),
        ("available_hbm_gib", profile.available_hbm_gib),
        ("disk_write_bw_gb_s", profile.disk_write_bw_gb_s),
        ("disk_read_bw_gb_s", profile.disk_read_bw_gb_s),
        ("disk_fsync_overhead_s", profile.disk_fsync_overhead_s),
    )
    for field_name, val in float_fields:
        if not math.isfinite(val):
            raise ValueError(f"{field_name} must be finite, got {val}")
    if profile.gather_bw_gb_s <= 0 or profile.transfer_bw_gb_s <= 0:
        raise ValueError("gather_bw_gb_s and transfer_bw_gb_s must be positive")
    if profile.bucket_ctrl_overhead_ms < 0 or profile.tree_hop_latency_ms < 0:
        raise ValueError("latency overheads must be non-negative")
    if profile.available_hbm_gib <= 0:
        raise ValueError("available_hbm_gib must be positive")
    if profile.disk_write_bw_gb_s <= 0 or profile.disk_read_bw_gb_s <= 0:
        raise ValueError("disk bandwidths must be positive")
    if profile.disk_fsync_overhead_s < 0:
        raise ValueError("disk_fsync_overhead_s must be non-negative")


def _pipeline_time(
    bucket_sizes: list[int],
    gather_bw_bps: float,
    transfer_bw_bps: float,
    fixed_per_bucket_s: float,
) -> float:
    """Compute exact 2-stage double-buffered pipeline wall-clock time."""
    if not bucket_sizes:
        return 0.0
    t_prod = [b / gather_bw_bps for b in bucket_sizes]
    t_xfer = [fixed_per_bucket_s + (b / transfer_bw_bps) for b in bucket_sizes]
    if len(bucket_sizes) == 1:
        return t_prod[0] + t_xfer[0]
    total = t_prod[0]
    for idx in range(1, len(bucket_sizes)):
        total += max(t_prod[idx], t_xfer[idx - 1])
    total += t_xfer[-1]
    return total


def _model_disk_checkpoint(
    profile: SyncHardwareProfile,
    total_bytes: int,
) -> BucketSyncMetrics:
    """Model layer-streamed disk checkpoint write + fsync + read roundtrip."""
    write_s = total_bytes / (profile.disk_write_bw_gb_s * GB_SI)
    read_s = total_bytes / (profile.disk_read_bw_gb_s * GB_SI)
    data_s = write_s + read_s
    total_s = data_s + profile.disk_fsync_overhead_s
    staging_bytes = max(1, total_bytes // profile.num_layers)
    peak_hbm_gib = staging_bytes / GIB
    return BucketSyncMetrics(
        mode="disk_checkpoint",
        bucket_label="disk",
        bucket_size_bytes=staging_bytes,
        num_buckets=profile.num_layers,
        peak_transient_hbm_gib=peak_hbm_gib,
        fits_hbm=peak_hbm_gib <= profile.available_hbm_gib,
        fixed_overhead_s=profile.disk_fsync_overhead_s,
        data_transfer_s=data_s,
        pipeline_bubble_s=0.0,
        total_sync_s=total_s,
        effective_bw_gb_s=(total_bytes / GB_SI) / total_s,
    )


def _model_unbucketed_full(
    profile: SyncHardwareProfile,
    total_bytes: int,
    fixed_per_bucket_s: float,
) -> BucketSyncMetrics:
    """Model unbucketed single-shot full-model gather followed by wire transfer."""
    t_prod = total_bytes / (profile.gather_bw_gb_s * GB_SI)
    t_xfer_data = total_bytes / (profile.transfer_bw_gb_s * GB_SI)
    total_s = t_prod + fixed_per_bucket_s + t_xfer_data
    bottleneck_s = max(t_prod, t_xfer_data)
    bubble_s = min(t_prod, t_xfer_data)
    peak_hbm_gib = total_bytes / GIB
    return BucketSyncMetrics(
        mode="unbucketed_full",
        bucket_label="full",
        bucket_size_bytes=total_bytes,
        num_buckets=1,
        peak_transient_hbm_gib=peak_hbm_gib,
        fits_hbm=peak_hbm_gib <= profile.available_hbm_gib,
        fixed_overhead_s=fixed_per_bucket_s,
        data_transfer_s=bottleneck_s,
        pipeline_bubble_s=bubble_s,
        total_sync_s=total_s,
        effective_bw_gb_s=(total_bytes / GB_SI) / total_s,
    )


def _model_bucketed_pipelined(
    profile: SyncHardwareProfile,
    total_bytes: int,
    bucket_size_mb: int,
    fixed_per_bucket_s: float,
) -> BucketSyncMetrics:
    """Model double-buffered (2 * bucket_size HBM) pipelined bucketed transfer."""
    gather_bw_bps = profile.gather_bw_gb_s * GB_SI
    transfer_bw_bps = profile.transfer_bw_gb_s * GB_SI

    bucket_bytes = min(bucket_size_mb * MIB, total_bytes)
    num_full, rem = divmod(total_bytes, bucket_bytes)
    bucket_sizes = [bucket_bytes] * num_full
    if rem > 0:
        bucket_sizes.append(rem)

    total_s = _pipeline_time(
        bucket_sizes, gather_bw_bps, transfer_bw_bps, fixed_per_bucket_s
    )
    zero_fixed_s = _pipeline_time(bucket_sizes, gather_bw_bps, transfer_bw_bps, 0.0)
    fixed_contrib_s = total_s - zero_fixed_s
    bottleneck_data_s = total_bytes / min(gather_bw_bps, transfer_bw_bps)
    bubble_s = max(0.0, zero_fixed_s - bottleneck_data_s)

    # Double buffering allocates send_buf + recv_buf (verl NCCL: 2 * bucket_size).
    peak_hbm_gib = (2 * bucket_bytes) / GIB
    return BucketSyncMetrics(
        mode="bucketed_pipelined",
        bucket_label=f"{bucket_size_mb}MiB",
        bucket_size_bytes=bucket_bytes,
        num_buckets=len(bucket_sizes),
        peak_transient_hbm_gib=peak_hbm_gib,
        fits_hbm=peak_hbm_gib <= profile.available_hbm_gib,
        fixed_overhead_s=fixed_contrib_s,
        data_transfer_s=bottleneck_data_s,
        pipeline_bubble_s=bubble_s,
        total_sync_s=total_s,
        effective_bw_gb_s=(total_bytes / GB_SI) / total_s,
    )


def model_bucketed_weight_sync(
    profile: SyncHardwareProfile,
    bucket_size_mb: int | None,
    *,
    mode: SyncMode = "bucketed_pipelined",
) -> BucketSyncMetrics:
    """Model peak transient HBM and wall-clock latency for a 70B-scale weight sync.

    Supported modes:
      - ``"disk_checkpoint"``: Write BF16 weights to shared PFS + fsync + read back
        (requires ``bucket_size_mb is None``).
      - ``"unbucketed_full"``: Materialize full model at once in a single buffer
        (requires ``bucket_size_mb is None``).
      - ``"bucketed_pipelined"``: Double-buffered transfer (2 * bucket_size HBM)
        matching verl's ``NCCLCheckpointEngine`` ping-pong schedule (requires a
        positive integer ``bucket_size_mb``).
    """
    _validate_hardware_profile(profile)
    if mode not in VALID_SYNC_MODES:
        raise ValueError(f"Unsupported mode: {mode}")

    total_bytes = profile.total_params * profile.dtype_bytes
    if profile.topology == "colocated_nvlink":
        tree_hops = 1
    else:
        tree_hops = math.ceil(math.log2(profile.num_rollout_ranks + 1))
    fixed_per_bucket_s = (
        profile.bucket_ctrl_overhead_ms + tree_hops * profile.tree_hop_latency_ms
    ) / 1000.0

    if mode == "disk_checkpoint":
        if bucket_size_mb is not None:
            raise ValueError(
                f"bucket_size_mb must be None for mode='disk_checkpoint', "
                f"got {bucket_size_mb}"
            )
        return _model_disk_checkpoint(profile, total_bytes)

    if mode == "unbucketed_full":
        if bucket_size_mb is not None:
            raise ValueError(
                f"bucket_size_mb must be None for mode='unbucketed_full', "
                f"got {bucket_size_mb}"
            )
        return _model_unbucketed_full(profile, total_bytes, fixed_per_bucket_s)

    if bucket_size_mb is None or bucket_size_mb <= 0:
        raise ValueError(
            f"bucket_size_mb must be a positive int for mode='bucketed_pipelined', "
            f"got {bucket_size_mb}"
        )
    return _model_bucketed_pipelined(
        profile, total_bytes, bucket_size_mb, fixed_per_bucket_s
    )


def default_70b_profiles() -> list[SyncHardwareProfile]:
    """Return canonical 70B BF16 hardware profiles (NVLink & disaggregated RDMA)."""
    return [
        SyncHardwareProfile(
            name="70B_colocated_8xH100_nvlink",
            topology="colocated_nvlink",
            total_params=70_000_000_000,
            dtype_bytes=2,
            num_rollout_ranks=8,
            gather_bw_gb_s=250.0,
            transfer_bw_gb_s=300.0,
            bucket_ctrl_overhead_ms=1.0,
            tree_hop_latency_ms=0.2,
            available_hbm_gib=20.0,
            disk_write_bw_gb_s=4.0,
            disk_read_bw_gb_s=4.0,
            disk_fsync_overhead_s=2.0,
            num_layers=80,
        ),
        SyncHardwareProfile(
            name="70B_disaggregated_rdma_multi_sender_R32",
            topology="disaggregated_rdma",
            total_params=70_000_000_000,
            dtype_bytes=2,
            num_rollout_ranks=32,
            gather_bw_gb_s=250.0,
            transfer_bw_gb_s=100.0,
            bucket_ctrl_overhead_ms=1.5,
            tree_hop_latency_ms=0.25,
            available_hbm_gib=16.0,
            disk_write_bw_gb_s=4.0,
            disk_read_bw_gb_s=4.0,
            disk_fsync_overhead_s=2.0,
            num_layers=80,
        ),
        SyncHardwareProfile(
            name="70B_disaggregated_rdma_single_nic_R32",
            topology="disaggregated_rdma",
            total_params=70_000_000_000,
            dtype_bytes=2,
            num_rollout_ranks=32,
            gather_bw_gb_s=250.0,
            transfer_bw_gb_s=40.0,
            bucket_ctrl_overhead_ms=1.5,
            tree_hop_latency_ms=0.25,
            available_hbm_gib=16.0,
            disk_write_bw_gb_s=4.0,
            disk_read_bw_gb_s=4.0,
            disk_fsync_overhead_s=2.0,
            num_layers=80,
        ),
    ]


def _spec_to_dict(spec: TransformerSpec) -> TransformerSpecDict:
    return {
        "num_layers": spec.num_layers,
        "hidden_size": spec.hidden_size,
        "num_q_heads": spec.num_q_heads,
        "num_kv_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "intermediate_size": spec.intermediate_size,
    }


def _cfg_to_dict(cfg: ParallelConfig) -> ParallelConfigDict:
    return {
        "tp_train": cfg.tp_train,
        "pp_train": cfg.pp_train,
        "fsdp_train": cfg.fsdp_train,
        "tp_rollout": cfg.tp_rollout,
        "pp_rollout": cfg.pp_rollout,
    }


def _traffic_to_dict(report: ReshardTrafficReport) -> ReshardTrafficReportDict:
    return {
        "world_size": report.world_size,
        "total_model_bf16_bytes": report.total_model_bf16_bytes,
        "per_rollout_gpu_required_bytes": report.per_rollout_gpu_required_bytes,
        "avg_local_hit_bytes": report.avg_local_hit_bytes,
        "naive_gather_broadcast_bytes": report.naive_gather_broadcast_bytes,
        "subgroup_allgather_bytes": report.subgroup_allgather_bytes,
        "direct_min_overlap_bytes": report.direct_min_overlap_bytes,
        "subgroup_size": report.subgroup_size,
        "savings_vs_naive_ratio": report.savings_vs_naive_ratio,
    }


def _profile_to_dict(profile: SyncHardwareProfile) -> SyncHardwareProfileDict:
    return {
        "name": profile.name,
        "topology": profile.topology,
        "total_params": profile.total_params,
        "dtype_bytes": profile.dtype_bytes,
        "num_rollout_ranks": profile.num_rollout_ranks,
        "gather_bw_gb_s": profile.gather_bw_gb_s,
        "transfer_bw_gb_s": profile.transfer_bw_gb_s,
        "bucket_ctrl_overhead_ms": profile.bucket_ctrl_overhead_ms,
        "tree_hop_latency_ms": profile.tree_hop_latency_ms,
        "available_hbm_gib": profile.available_hbm_gib,
        "disk_write_bw_gb_s": profile.disk_write_bw_gb_s,
        "disk_read_bw_gb_s": profile.disk_read_bw_gb_s,
        "disk_fsync_overhead_s": profile.disk_fsync_overhead_s,
        "num_layers": profile.num_layers,
    }


def _metrics_to_dict(metrics: BucketSyncMetrics) -> BucketSyncMetricsDict:
    return {
        "mode": metrics.mode,
        "bucket_label": metrics.bucket_label,
        "bucket_size_bytes": metrics.bucket_size_bytes,
        "num_buckets": metrics.num_buckets,
        "peak_transient_hbm_gib": metrics.peak_transient_hbm_gib,
        "fits_hbm": metrics.fits_hbm,
        "fixed_overhead_s": metrics.fixed_overhead_s,
        "data_transfer_s": metrics.data_transfer_s,
        "pipeline_bubble_s": metrics.pipeline_bubble_s,
        "total_sync_s": metrics.total_sync_s,
        "effective_bw_gb_s": metrics.effective_bw_gb_s,
    }


def _verify_all_replicas_exact(
    rollout_shards: list[dict[str, torch.Tensor]],
    ref_bf16: dict[str, torch.Tensor],
    spec: TransformerSpec,
    cfg: ParallelConfig,
) -> bool:
    """Return True iff every rollout DP replica matches ref_bf16 bit-for-bit."""
    for replica_id in range(cfg.num_rollout_replicas):
        rebuilt = reconstruct_hf_from_rollout_replica(
            rollout_shards, spec, cfg, replica_id
        )
        for name, ref_tensor in ref_bf16.items():
            if not tensors_bit_equal(rebuilt[name], ref_tensor):
                return False
    return True


def _verify_megatron_qkv_roundtrip(
    full_fp32: dict[str, torch.Tensor],
    spec: TransformerSpec,
) -> tuple[bool, bool]:
    """Return (roundtrip_bit_exact, naive_contiguous_split_corrupts_gqa)."""
    q0 = full_fp32["model.layers.0.self_attn.q_proj.weight"]
    k0 = full_fp32["model.layers.0.self_attn.k_proj.weight"]
    v0 = full_fp32["model.layers.0.self_attn.v_proj.weight"]
    head_spec = spec.qkv_head_spec

    mcore_qkv = interleave_hf_to_megatron_qkv(q0, k0, v0, head_spec)
    q_rec, k_rec, v_rec = uninterleave_megatron_qkv(mcore_qkv, head_spec)
    bit_exact = (
        tensors_bit_equal(q0, q_rec)
        and tensors_bit_equal(k0, k_rec)
        and tensors_bit_equal(v0, v_rec)
    )
    naive_q, naive_k, naive_v = torch.split(
        mcore_qkv, [spec.q_dim, spec.kv_dim, spec.kv_dim], dim=0
    )
    naive_corrupt = not (
        tensors_bit_equal(q0, naive_q)
        and tensors_bit_equal(k0, naive_k)
        and tensors_bit_equal(v0, naive_v)
    )
    return bit_exact, naive_corrupt


def run_exercise1_suite() -> Exercise1SuiteReport:
    """Run Exercise 1 across diverse (TP_train, PP_train, FSDP_train) setups."""
    spec = TransformerSpec(
        num_layers=4,
        hidden_size=64,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=8,
        intermediate_size=128,
    )
    full_fp32 = build_synthetic_hf_weights(spec, seed=20261202)
    ref_bf16 = {name: t.to(dtype=torch.bfloat16) for name, t in full_fp32.items()}
    megatron_bit_exact, naive_split_corrupt = _verify_megatron_qkv_roundtrip(
        full_fp32, spec
    )

    configs = (
        ParallelConfig(tp_train=4, pp_train=2, fsdp_train=1, tp_rollout=2),
        ParallelConfig(tp_train=4, pp_train=2, fsdp_train=2, tp_rollout=2),
        ParallelConfig(tp_train=4, pp_train=2, fsdp_train=2, tp_rollout=4),
        ParallelConfig(tp_train=2, pp_train=2, fsdp_train=2, tp_rollout=4),
        ParallelConfig(tp_train=1, pp_train=1, fsdp_train=4, tp_rollout=2),
    )

    cases: list[Exercise1CaseDict] = []
    for cfg in configs:
        train_shards = shard_training_weights(full_fp32, spec, cfg)
        rollout_shards, traffic = reshard_training_to_rollout(train_shards, spec, cfg)
        all_exact = _verify_all_replicas_exact(rollout_shards, ref_bf16, spec, cfg)
        cases.append(
            {
                "config": _cfg_to_dict(cfg),
                "num_rollout_replicas": cfg.num_rollout_replicas,
                "all_replicas_bit_exact_bf16": all_exact,
                "traffic": _traffic_to_dict(traffic),
            }
        )

    return {
        "spec": _spec_to_dict(spec),
        "megatron_qkv_roundtrip_bit_exact": megatron_bit_exact,
        "naive_contiguous_split_corrupts_gqa": naive_split_corrupt,
        "cases": cases,
    }


def run_exercise2_suite() -> Exercise2SuiteReport:
    """Run Exercise 2 sweep across disk, full, and bucketed modes for 70B profiles."""
    bucket_sweep: tuple[int | None, ...] = (64, 256, 512, 2048, None)
    profiles_out: list[Exercise2ProfileReport] = []

    for profile in default_70b_profiles():
        rows: list[BucketSyncMetricsDict] = [
            _metrics_to_dict(
                model_bucketed_weight_sync(profile, None, mode="disk_checkpoint")
            )
        ]
        for bucket_mb in bucket_sweep:
            mode: SyncMode = (
                "unbucketed_full" if bucket_mb is None else "bucketed_pipelined"
            )
            rows.append(
                _metrics_to_dict(
                    model_bucketed_weight_sync(profile, bucket_mb, mode=mode)
                )
            )

        feasible = [
            r for r in rows if r["fits_hbm"] and r["mode"] == "bucketed_pipelined"
        ]
        if not feasible:
            raise ValueError(
                f"No feasible bucketed configuration fits HBM for {profile.name}"
            )
        best = min(feasible, key=lambda r: r["total_sync_s"])
        profiles_out.append(
            {
                "profile": _profile_to_dict(profile),
                "results": rows,
                "best_feasible_bucket": best["bucket_label"],
                "best_feasible_sync_s": best["total_sync_s"],
            }
        )

    return {"profiles": profiles_out}
