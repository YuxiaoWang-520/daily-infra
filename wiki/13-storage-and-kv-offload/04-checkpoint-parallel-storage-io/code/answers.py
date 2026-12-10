"""Reference implementations for Section 13.04: Checkpoint parallel storage I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Buffer
from pathlib import Path
from typing import Literal

import torch

from exercises import (
    S3_MAX_OBJECT_BYTES,
    S3_MAX_PART_BYTES,
    S3_MAX_PARTS,
    S3_MIN_PART_BYTES,
    AtomicCommitReport,
    S3MultipartPlan,
    SaveItemSpec,
    SliceWriteAmpReport,
    StripingAnalysis,
    TailSimConfig,
    TailSimReport,
    WorkloadBalanceReport,
    WriteOp,
)

_BYTES_PER_DECIMAL_GB = 1_000_000_000


def _validate_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_float(
    value: float, name: str, minimum: float = 0.0, strict: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value}")
    if (fval <= minimum) if strict else (fval < minimum):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be {op} {minimum}, got {value}")
    return fval


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("sorted_vals must be non-empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _map_write_to_stripes(
    op: WriteOp,
    stripe_size: int,
    stripe_count: int,
    mode: Literal["shared_file", "file_per_rank"],
) -> list[tuple[int, int, int]]:
    """Return list of (ost_id, stripe_idx, chunk_bytes) touched by one write."""
    base_ost = (op.rank % stripe_count) if mode == "file_per_rank" else 0
    chunks: list[tuple[int, int, int]] = []
    end = op.offset + op.size_bytes
    pos = op.offset
    while pos < end:
        s_idx = pos // stripe_size
        next_boundary = min(end, (s_idx + 1) * stripe_size)
        ost = (base_ost + s_idx) % stripe_count
        chunks.append((ost, s_idx, next_boundary - pos))
        pos = next_boundary
    return chunks


def analyze_lustre_striping(
    writes: tuple[WriteOp, ...],
    stripe_size: int,
    stripe_count: int,
    mode: Literal["shared_file", "file_per_rank"],
) -> StripingAnalysis:
    """Map rank writes onto Lustre stripes/OSTs and count LDLM extent-lock conflicts."""
    _validate_int(stripe_size, "stripe_size", minimum=1)
    _validate_int(stripe_count, "stripe_count", minimum=1)
    if mode not in ("shared_file", "file_per_rank"):
        raise ValueError(f"Unsupported mode: {mode}")
    if not writes:
        raise ValueError("writes must be non-empty")

    ost_bytes = [0] * stripe_count
    total_bytes = 0
    total_segments = 0
    cross_splits = 0
    stripe_writers: dict[int, set[int]] = {}

    for op in writes:
        _validate_int(op.rank, "op.rank", minimum=0)
        _validate_int(op.offset, "op.offset", minimum=0)
        _validate_int(op.size_bytes, "op.size_bytes", minimum=1)
        total_bytes += op.size_bytes
        segments = _map_write_to_stripes(op, stripe_size, stripe_count, mode)
        total_segments += len(segments)
        cross_splits += max(0, len(segments) - 1)
        for ost, s_idx, seg_len in segments:
            ost_bytes[ost] += seg_len
            if mode == "shared_file":
                stripe_writers.setdefault(s_idx, set()).add(op.rank)

    conflict_pairs = 0
    if mode == "shared_file":
        for writers in stripe_writers.values():
            n = len(writers)
            if n > 1:
                conflict_pairs += n * (n - 1) // 2

    return StripingAnalysis(
        mode=mode,
        stripe_size=stripe_size,
        stripe_count=stripe_count,
        total_bytes=total_bytes,
        total_stripe_segments=total_segments,
        cross_boundary_splits=cross_splits,
        ldlm_conflict_pairs=conflict_pairs,
        ost_bytes=tuple(ost_bytes),
    )


def measure_tensor_slice_write_amplification(
    tensor: torch.Tensor,
) -> SliceWriteAmpReport:
    """Measure storage write amplification on a Tensor view and check isolation."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device.type != "cpu":
        raise ValueError(f"tensor must be on CPU, got {tensor.device}")

    detached = tensor.detach()
    logical_bytes = detached.numel() * detached.element_size()
    raw_storage_bytes = detached.untyped_storage().nbytes()
    minimal = detached.clone()

    cloned_storage_bytes = minimal.untyped_storage().nbytes()
    matches = torch.equal(minimal, detached)

    if detached.numel() == 0:
        isolated = True
    else:
        first_idx = (0,) * detached.ndim
        orig_val = detached[first_idx].item()
        probe_val: bool | int | float = (
            (not orig_val)
            if minimal.dtype == torch.bool
            else (0 if orig_val != 0 else 1)
        )
        minimal[first_idx] = probe_val
        ptr_distinct = (
            minimal.untyped_storage().data_ptr()
            != detached.untyped_storage().data_ptr()
        )
        isolated = (
            ptr_distinct
            and detached[first_idx].item() == orig_val
            and minimal[first_idx].item() != orig_val
        )
        minimal[first_idx] = orig_val

    amp_ratio = raw_storage_bytes / logical_bytes if logical_bytes > 0 else 1.0
    return SliceWriteAmpReport(
        logical_bytes=logical_bytes,
        raw_storage_bytes=raw_storage_bytes,
        cloned_storage_bytes=cloned_storage_bytes,
        raw_amplification_ratio=amp_ratio,
        cloned_matches_values=matches,
        isolated_from_mutation=isolated,
    )


def _validate_s3_inputs(
    object_size_bytes: int,
    target_part_size_bytes: int,
    object_name: str,
    prefix_hex_chars: int,
) -> tuple[int, str]:
    _validate_int(object_size_bytes, "object_size_bytes", minimum=1)
    _validate_int(target_part_size_bytes, "target_part_size_bytes", minimum=1)
    _validate_int(prefix_hex_chars, "prefix_hex_chars", minimum=1)
    if prefix_hex_chars > 16:
        raise ValueError("prefix_hex_chars must be <= 16")
    clean_obj = object_name.strip().lstrip("/")
    if not clean_obj:
        raise ValueError("object_name must be non-empty")
    if object_size_bytes > S3_MAX_OBJECT_BYTES:
        raise ValueError(
            f"object_size_bytes={object_size_bytes} exceeds "
            f"S3 limit {S3_MAX_OBJECT_BYTES}"
        )
    if (
        target_part_size_bytes < object_size_bytes
        and target_part_size_bytes < S3_MIN_PART_BYTES
    ):
        raise ValueError(
            f"target_part_size_bytes={target_part_size_bytes} is below S3 minimum "
            f"{S3_MIN_PART_BYTES} bytes for multi-part objects"
        )
    if target_part_size_bytes > S3_MAX_PART_BYTES:
        raise ValueError(
            f"target_part_size_bytes={target_part_size_bytes} exceeds S3 maximum "
            f"{S3_MAX_PART_BYTES} bytes"
        )
    min_part = max(S3_MIN_PART_BYTES, _ceil_div(object_size_bytes, S3_MAX_PARTS))
    return min_part, clean_obj


def plan_s3_multipart_upload(
    object_size_bytes: int,
    target_part_size_bytes: int,
    base_prefix: str,
    object_name: str,
    prefix_hex_chars: int = 2,
) -> S3MultipartPlan:
    """Validate S3 multipart limits and attach a deterministic hash prefix."""
    min_compliant_part, clean_obj = _validate_s3_inputs(
        object_size_bytes, target_part_size_bytes, object_name, prefix_hex_chars
    )
    num_parts = _ceil_div(object_size_bytes, target_part_size_bytes)
    if num_parts > S3_MAX_PARTS:
        raise ValueError(
            f"part_size={target_part_size_bytes} produces {num_parts} parts "
            f"(> {S3_MAX_PARTS}); min compliant part is {min_compliant_part} B"
        )

    remainder = object_size_bytes % target_part_size_bytes
    last_part_bytes = target_part_size_bytes if remainder == 0 else remainder
    prefix_bucket = hashlib.sha256(clean_obj.encode("utf-8")).hexdigest()[
        :prefix_hex_chars
    ]
    clean_base = base_prefix.strip("/")
    object_key = (
        f"{clean_base}/{prefix_bucket}/{clean_obj}"
        if clean_base
        else f"{prefix_bucket}/{clean_obj}"
    )
    return S3MultipartPlan(
        object_key=object_key,
        object_size_bytes=object_size_bytes,
        part_size_bytes=target_part_size_bytes,
        num_parts=num_parts,
        last_part_bytes=last_part_bytes,
        min_compliant_part_bytes=min_compliant_part,
        prefix_bucket=prefix_bucket,
    )


def _partition_dp_items(
    items: tuple[SaveItemSpec, ...],
    num_ranks: int,
) -> tuple[list[SaveItemSpec], list[SaveItemSpec]]:
    seen_ids: set[str] = set()
    unique_items: list[SaveItemSpec] = []
    replicated_items: list[SaveItemSpec] = []
    for item in items:
        if item.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id: {item.item_id}")
        seen_ids.add(item.item_id)
        _validate_int(item.size_bytes, f"item[{item.item_id}].size_bytes", minimum=1)
        if not item.candidate_ranks:
            raise ValueError(f"item[{item.item_id}] has no candidate_ranks")
        for r in item.candidate_ranks:
            _validate_int(r, "candidate_rank", minimum=0)
            if r >= num_ranks:
                raise ValueError(f"candidate rank {r} >= num_ranks={num_ranks}")
        target = unique_items if len(item.candidate_ranks) == 1 else replicated_items
        target.append(item)
    return unique_items, replicated_items


def balance_dp_save_workload(
    items: tuple[SaveItemSpec, ...],
    num_ranks: int,
    mode: Literal["lowest_rank", "worst_fit"],
) -> WorkloadBalanceReport:
    """Assign each replicated item to a single writer rank and measure load skew."""
    _validate_int(num_ranks, "num_ranks", minimum=1)
    if mode not in ("lowest_rank", "worst_fit"):
        raise ValueError(f"Unsupported mode: {mode}")
    if not items:
        raise ValueError("items must be non-empty")

    unique_items, replicated_items = _partition_dp_items(items, num_ranks)
    rank_loads = [0] * num_ranks
    for item in unique_items:
        rank_loads[item.candidate_ranks[0]] += item.size_bytes

    for item in sorted(replicated_items, key=lambda x: (-x.size_bytes, x.item_id)):
        chosen = (
            min(item.candidate_ranks)
            if mode == "lowest_rank"
            else min(item.candidate_ranks, key=lambda r: (rank_loads[r], r))
        )
        rank_loads[chosen] += item.size_bytes

    max_b = max(rank_loads)
    mean_b = sum(rank_loads) / num_ranks
    return WorkloadBalanceReport(
        mode=mode,
        rank_bytes=tuple(rank_loads),
        max_bytes=max_b,
        min_bytes=min(rank_loads),
        mean_bytes=mean_b,
        imbalance_ratio=max_b / mean_b if mean_b > 0 else 1.0,
    )


def _validate_tail_sim_config(cfg: TailSimConfig) -> None:
    _validate_int(cfg.num_ranks, "num_ranks", minimum=1)
    if len(cfg.rank_bytes) != cfg.num_ranks:
        raise ValueError("len(rank_bytes) must equal num_ranks")
    for idx, rb in enumerate(cfg.rank_bytes):
        _validate_int(rb, f"rank_bytes[{idx}]", minimum=0)
    _validate_float(
        cfg.per_rank_nominal_bw_gbps, "per_rank_nominal_bw_gbps", 0.0, strict=True
    )
    _validate_float(cfg.cluster_agg_cap_gbps, "cluster_agg_cap_gbps", 0.0, strict=True)
    _validate_float(cfg.ckpt_interval_s, "ckpt_interval_s", 0.0, strict=True)
    _validate_float(cfg.load_time_s, "load_time_s", 0.0, strict=False)
    _validate_float(cfg.sync_block_s, "sync_block_s", 0.0, strict=False)
    _validate_float(cfg.lognormal_sigma, "lognormal_sigma", 0.0, strict=False)
    _validate_float(cfg.straggler_prob, "straggler_prob", 0.0, strict=False)
    if cfg.straggler_prob > 1.0:
        raise ValueError("straggler_prob must be <= 1.0")
    _validate_float(cfg.straggler_slowdown, "straggler_slowdown", 1.0, strict=False)
    _validate_float(cfg.lock_penalty_factor, "lock_penalty_factor", 1.0, strict=False)
    _validate_int(cfg.trials, "trials", minimum=1)
    _validate_int(cfg.seed, "seed", minimum=0)


def _sample_rank_save_time(
    rng: random.Random,
    bytes_to_write: int,
    nominal_bw_bytes_s: float,
    lognormal_sigma: float,
    straggler_prob: float,
    straggler_slowdown: float,
    lock_penalty_factor: float,
) -> float:
    base_s = (bytes_to_write / nominal_bw_bytes_s) * lock_penalty_factor
    noise = rng.lognormvariate(0.0, lognormal_sigma)
    slow = straggler_slowdown if rng.random() < straggler_prob else 1.0
    return base_s * noise * slow


def simulate_tail_latency_and_ettr(cfg: TailSimConfig) -> TailSimReport:
    """Simulate cluster-wide max-rank save time, async backpressure, and ETTR."""
    _validate_tail_sim_config(cfg)
    rng = random.Random(cfg.seed)
    nom_bw_bps = cfg.per_rank_nominal_bw_gbps * _BYTES_PER_DECIMAL_GB
    cap_bps = cfg.cluster_agg_cap_gbps * _BYTES_PER_DECIMAL_GB
    agg_floor_s = (sum(cfg.rank_bytes) / cap_bps) * cfg.lock_penalty_factor

    trial_saves: list[float] = []
    trial_blocks: list[float] = []
    backpressure_hits = 0

    for _ in range(cfg.trials):
        rank_times = [
            _sample_rank_save_time(
                rng,
                rb,
                nom_bw_bps,
                cfg.lognormal_sigma,
                cfg.straggler_prob,
                cfg.straggler_slowdown,
                cfg.lock_penalty_factor,
            )
            for rb in cfg.rank_bytes
        ]
        t_save = max(max(rank_times), agg_floor_s)
        overflow = max(0.0, t_save - cfg.ckpt_interval_s)
        if overflow > 0.0:
            backpressure_hits += 1
        trial_saves.append(t_save)
        trial_blocks.append(cfg.sync_block_s + overflow)

    sorted_saves = sorted(trial_saves)
    mean_save = sum(trial_saves) / cfg.trials
    mean_block = sum(trial_blocks) / cfg.trials
    # ByteCheckpoint Appendix C Eq. (1)-(2): async block + background save risk
    t_wasted = mean_block + mean_save + cfg.load_time_s + cfg.ckpt_interval_s / 2.0
    t_cycle = mean_block + mean_save + cfg.load_time_s + cfg.ckpt_interval_s
    ettr = 1.0 - (t_wasted / t_cycle) if t_cycle > 0.0 else 0.0

    return TailSimReport(
        p50_save_s=_percentile(sorted_saves, 50.0),
        p95_save_s=_percentile(sorted_saves, 95.0),
        p99_save_s=_percentile(sorted_saves, 99.0),
        mean_save_s=mean_save,
        mean_effective_block_s=mean_block,
        backpressure_rate=backpressure_hits / cfg.trials,
        ettr_bytecheckpoint=ettr,
    )


def _lpt_bucket_payloads(
    item_payloads: tuple[tuple[str, bytes], ...],
    bins: int,
) -> list[list[tuple[str, bytes]]]:
    if bins == 1:
        return [list(item_payloads)]
    buckets: list[list[tuple[str, bytes]]] = [[] for _ in range(bins)]
    sizes = [0] * bins
    for name, data in sorted(item_payloads, key=lambda x: (-len(x[1]), x[0])):
        idx = min(range(bins), key=lambda i: (sizes[i], i))
        buckets[idx].append((name, data))
        sizes[idx] += len(data)
    return buckets


def _fsync_write_bytes(path: Path, data: Buffer) -> None:
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_dir(target_dir: Path) -> None:
    if not hasattr(os, "O_RDONLY"):
        return
    dir_fd = os.open(target_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _validate_item_payloads(
    item_payloads: tuple[tuple[str, bytes], ...],
) -> None:
    if not item_payloads:
        raise ValueError("item_payloads must be non-empty")
    seen_names: set[str] = set()
    for item_name, _ in item_payloads:
        if not item_name.strip():
            raise ValueError("item_name must be non-empty")
        if item_name in seen_names:
            raise ValueError(f"Duplicate item_name: {item_name}")
        seen_names.add(item_name)


def verify_atomic_checkpoint_dir(
    target_dir: Path,
    item_payloads: tuple[tuple[str, bytes], ...],
    thread_count: int,
    single_file_per_rank: bool,
) -> AtomicCommitReport:
    """Write LPT-bucketed payload files and commit metadata via fsync + replace."""
    _validate_int(thread_count, "thread_count", minimum=1)
    _validate_item_payloads(item_payloads)

    target_dir.mkdir(parents=True, exist_ok=True)
    raw_buckets = (
        _lpt_bucket_payloads(item_payloads, thread_count)
        if single_file_per_rank
        else [[item] for item in item_payloads]
    )
    buckets = [b for b in raw_buckets if b]
    file_sizes: list[int] = []
    manifest: dict[str, dict[str, int | str]] = {}

    for idx, bucket in enumerate(buckets):
        fname = f"__0_{idx}.distcp"
        buf = bytearray()
        for item_name, payload in bucket:
            manifest[item_name] = {
                "file": fname,
                "offset": len(buf),
                "length": len(payload),
            }
            buf.extend(payload)
        fpath = target_dir / fname
        _fsync_write_bytes(fpath, buf)
        file_sizes.append(fpath.stat().st_size)

    tmp_meta = target_dir / ".metadata.tmp"
    final_meta = target_dir / ".metadata"
    _fsync_write_bytes(tmp_meta, json.dumps(manifest, sort_keys=True).encode("utf-8"))
    os.replace(tmp_meta, final_meta)
    _fsync_dir(target_dir)

    leftover_tmp = sum(1 for p in target_dir.iterdir() if p.name.endswith(".tmp"))
    return AtomicCommitReport(
        bucket_count=len(buckets),
        file_sizes=tuple(file_sizes),
        metadata_exists=final_meta.is_file(),
        leftover_tmp_files=leftover_tmp,
        total_written_bytes=sum(file_sizes),
    )
