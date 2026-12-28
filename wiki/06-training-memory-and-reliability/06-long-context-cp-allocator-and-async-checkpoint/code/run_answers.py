"""CLI runner and PyTorch CPU probes for Section 06.06."""

from __future__ import annotations

import argparse
import dataclasses
import errno
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional, cast

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    AllocatorEvent,
    HostPinnedConfig,
    JointScheduleConfig,
    UspModelConfig,
    analyze_host_pinned_memory,
    plan_usp_parallelism,
    simulate_expandable_pool,
    simulate_joint_cp_ckpt_schedule,
)

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _open_dir_nofollow_mkdir(path: Path) -> int:
    """Safely open or create a directory without following symlinks on any component."""
    if ".." in path.parts:
        raise ValueError(f"Refusing path containing '..': {path}")
    if path.is_absolute():
        cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        parts = path.parts[1:]
    else:
        cur_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
        parts = path.parts

    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    try:
        for part in parts:
            if not part or part == ".":
                continue
            try:
                try:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | nofollow_flag,
                        dir_fd=cur_fd,
                    )
                except FileNotFoundError:
                    try:
                        os.mkdir(part, mode=0o755, dir_fd=cur_fd)
                    except FileExistsError:
                        pass
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | nofollow_flag,
                        dir_fd=cur_fd,
                    )
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(
                        f"Refusing symlink or non-directory component {part!r} in {path}"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _atomic_write_json(out_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    """Atomically write JSON into out_dir using O_NOFOLLOW + dir_fd replacement."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid filename: {filename!r}")
    dir_fd = _open_dir_nofollow_mkdir(out_dir)
    tmp_name = f".{filename}.{os.getpid()}.tmp"
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    created_tmp = False
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow_flag,
            0o644,
            dir_fd=dir_fd,
        )
        created_tmp = True
        try:
            data = (
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode("utf-8")
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
        return out_dir / filename
    finally:
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
        os.close(dir_fd)


def run_cpu_probes() -> dict[str, Any]:
    """Run PyTorch CPU verification for Ulysses KV repeat, HeadTail balance, and DCP staging."""
    try:
        import torch
        from torch.distributed.checkpoint._state_dict_stager import StateDictStager
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc)}

    torch.manual_seed(20261228)
    seq_len, n_q_heads, n_kv_heads, head_dim = 16, 8, 2, 4
    cp_u = 4
    q = torch.randn(seq_len, n_q_heads, head_dim, dtype=torch.float32)
    k = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)
    v = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)

    def causal_sdpa(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
        s_len = q_t.shape[0]
        h_q = q_t.shape[1]
        h_kv = k_t.shape[1]
        group = h_q // h_kv
        k_exp = k_t.repeat_interleave(group, dim=1)
        v_exp = v_t.repeat_interleave(group, dim=1)
        scores = torch.einsum("shd,thd->hst", q_t, k_exp) / math.sqrt(q_t.shape[2])
        mask = torch.triu(torch.ones(s_len, s_len, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hst,thd->shd", probs, v_exp)

    ref_out = causal_sdpa(q, k, v)

    # Simulate Ulysses CP=4 when n_kv_heads=2 < CP=4 (repeat_interleave by 2 before AllToAll).
    repeat_factor = cp_u // n_kv_heads
    k_rep = k.repeat_interleave(repeat_factor, dim=1)
    v_rep = v.repeat_interleave(repeat_factor, dim=1)
    q_shards = torch.split(q, seq_len // cp_u, dim=0)
    k_shards = torch.split(k_rep, seq_len // cp_u, dim=0)
    v_shards = torch.split(v_rep, seq_len // cp_u, dim=0)

    # Forward AllToAll: token-sharded -> head-sharded full sequence per rank.
    q_full = torch.cat(q_shards, dim=0)
    k_full = torch.cat(k_shards, dim=0)
    v_full = torch.cat(v_shards, dim=0)
    q_head_shards = torch.split(q_full, n_q_heads // cp_u, dim=1)
    k_head_shards = torch.split(k_full, (n_kv_heads * repeat_factor) // cp_u, dim=1)
    v_head_shards = torch.split(v_full, (n_kv_heads * repeat_factor) // cp_u, dim=1)
    o_head_shards = [
        causal_sdpa(q_head_shards[r], k_head_shards[r], v_head_shards[r]) for r in range(cp_u)
    ]
    ulysses_out = torch.cat(o_head_shards, dim=1)
    ulysses_max_diff = float((ulysses_out - ref_out).abs().max().item())

    # Simulate HeadTail permutation + online softmax chunked Ring merge over CP_r=4.
    cp_r = 4
    chunks = torch.arange(seq_len).chunk(2 * cp_r)
    perm = torch.cat([torch.cat([chunks[r], chunks[2 * cp_r - 1 - r]]) for r in range(cp_r)])
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(seq_len)

    # Reorder Q, K, V and check per-rank online softmax across 2 blocks per rank.
    q_perm = q[perm]
    k_perm = k[perm]
    v_perm = v[perm]
    group = n_q_heads // n_kv_heads
    k_perm_exp = k_perm.repeat_interleave(group, dim=1)
    v_perm_exp = v_perm.repeat_interleave(group, dim=1)

    ring_outs: list[torch.Tensor] = []
    local_len = seq_len // cp_r
    for r in range(cp_r):
        q_r = q_perm[r * local_len : (r + 1) * local_len]
        q_pos = perm[r * local_len : (r + 1) * local_len]
        m_acc = torch.full((n_q_heads, local_len), float("-inf"))
        l_acc = torch.zeros((n_q_heads, local_len))
        u_acc = torch.zeros((n_q_heads, local_len, head_dim))
        for owner in range(cp_r):
            k_blk = k_perm_exp[owner * local_len : (owner + 1) * local_len]
            v_blk = v_perm_exp[owner * local_len : (owner + 1) * local_len]
            kv_pos = perm[owner * local_len : (owner + 1) * local_len]
            scores = torch.einsum("shd,thd->hst", q_r, k_blk) / math.sqrt(head_dim)
            valid = kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
            m_blk = scores.max(dim=-1).values
            m_new = torch.maximum(m_acc, m_blk)
            # Guard all-masked rows where m_new is -inf.
            safe_m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.where(
                torch.isfinite(m_acc), torch.exp(m_acc - safe_m_new), torch.zeros_like(m_acc)
            )
            exp_scores = torch.where(
                valid.unsqueeze(0),
                torch.exp(scores - safe_m_new.unsqueeze(-1)),
                torch.zeros_like(scores),
            )
            l_new = alpha * l_acc + exp_scores.sum(dim=-1)
            u_new = alpha.unsqueeze(-1) * u_acc + torch.einsum("hst,thd->hsd", exp_scores, v_blk)
            m_acc, l_acc, u_acc = m_new, l_new, u_new
        out_r = (u_acc / l_acc.unsqueeze(-1)).permute(1, 0, 2)
        ring_outs.append(out_r)
    ring_out = torch.cat(ring_outs, dim=0)[inv_perm]
    ring_headtail_max_diff = float((ring_out - ref_out).abs().max().item())

    # Real PyTorch StateDictStager probe: shared-storage dedup + isolation on CPU.
    base_weight = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    alias_view = base_weight[:2]
    scalar_step = torch.tensor([7], dtype=torch.int32)
    state_dict = {
        "weight": base_weight,
        "alias": alias_view,
        "step": scalar_step,
    }
    stager = StateDictStager(pin_memory=False, share_memory=False)
    try:
        staged = stager.stage(state_dict)
        base_weight.add_(100.0)
        shared_storage_preserved = (
            staged["weight"].untyped_storage().data_ptr()
            == staged["alias"].untyped_storage().data_ptr()
        )
        isolated_from_mutation = torch.allclose(
            staged["weight"], torch.tensor([1.0, 2.0, 3.0, 4.0])
        )
    finally:
        cast(Any, stager).close()

    return {
        "available": True,
        "torch_version": torch.__version__,
        "ulysses_kv_repeat_max_diff": ulysses_max_diff,
        "ring_headtail_online_softmax_max_diff": ring_headtail_max_diff,
        "stager_shared_storage_preserved": shared_storage_preserved,
        "stager_isolated_from_mutation": isolated_from_mutation,
    }


def build_report() -> dict[str, Any]:
    """Generate canonical Section 06.06 scenario numbers and CPU probe outputs."""
    # Example 1: 128K sequence, Llama3-like GQA (32 Q heads, 8 KV heads, H=4096), TP=2, CP=8.
    usp_only_ring = plan_usp_parallelism(
        UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=1,
            cp_ring=8,
            dtype_bytes=2,
            num_layers=32,
        )
    )
    usp_only_ulysses = plan_usp_parallelism(
        UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=8,
            cp_ring=1,
            dtype_bytes=2,
            num_layers=32,
        )
    )
    usp_hybrid = plan_usp_parallelism(
        UspModelConfig(
            seq_len=131072,
            batch_size=1,
            hidden_dim=4096,
            num_q_heads=32,
            num_kv_heads=8,
            tp_degree=2,
            cp_ulysses=4,
            cp_ring=2,
            dtype_bytes=2,
            num_layers=32,
        )
    )

    # Example 2: 20 MiB VMM page pinning by a 1 MiB sliver + VA split impact on next 25 MiB temp.
    # In sliver_pinned_after_unmap: 22 MiB temp lands in [0, 22), 1 MiB sliver lands in [22, 23) (Page 1).
    # Freeing 22 MiB unmaps Page 0, leaving Page 1 pinned (20 MiB mapped, 19 MiB wasted), AND a new 25 MiB
    # temp cannot fit in [0, 22), forcing [23, 48) across Pages 1 & 2 -> 40 MiB mapped (+1 extra page)
    # after re-allocating, whereas sliver_first packs [0, 1) + [1, 26) across Pages 0 & 1 (only 40 MiB)
    # and on release unmaps Page 1 cleanly! Wait: compare exact post-25MiB mapped bytes:
    # sliver_pinned: Page 1 [20,40) + Page 2 [40,60) = 40 MiB, while Page 0 stays unmapped;
    # better yet: 38 MiB temp + 1 MiB sliver -> free 38 -> unmap Page 0 -> alloc 25 MiB temp:
    # [0, 25) fits in Pages 0 & 1 (40 MiB mapped). Contrast with 22 MiB temp + 1 MiB sliver -> free 22
    # -> alloc 25 MiB -> forced to [23, 48) (Pages 1 & 2 = 40 MiB) -> if another 18 MiB arrives on sliver_first
    # vs sliver_pinned: in sliver_first [0, 1) + [1, 26) leaves [26, 80) contiguous!
    # Simplest crystal-clear contrast: sliver_pinned (38 MiB temp + 1 MiB sliver -> free temp -> unmap -> 19 MiB pinned)
    # vs clean_after_gc (same + free sliver -> unmap -> 0 MiB mapped).
    sliver_pool = simulate_expandable_pool(
        (
            AllocatorEvent("alloc", "cp_a2a_tmp", 38 * MIB, stream_id=0),
            AllocatorEvent("alloc", "sliver_keep", 1 * MIB, stream_id=0, deferred=False),
            AllocatorEvent("free", "cp_a2a_tmp", stream_id=0),
            AllocatorEvent("unmap", "gc_reclaim"),
        ),
        page_size_bytes=20 * MIB,
        stream_reserve_bytes=80 * MIB,
        total_va_budget_bytes=256 * MIB,
        physical_hbm_budget_bytes=120 * MIB,
    )
    clean_pool = simulate_expandable_pool(
        (
            AllocatorEvent("alloc", "cp_a2a_tmp", 38 * MIB, stream_id=0),
            AllocatorEvent("alloc", "sliver_keep", 1 * MIB, stream_id=0, deferred=False),
            AllocatorEvent("free", "cp_a2a_tmp", stream_id=0),
            AllocatorEvent("free", "sliver_keep", stream_id=0),
            AllocatorEvent("unmap", "gc_reclaim"),
        ),
        page_size_bytes=20 * MIB,
        stream_reserve_bytes=80 * MIB,
        total_va_budget_bytes=256 * MIB,
        physical_hbm_budget_bytes=120 * MIB,
    )

    # Example 3: Host pinned power-of-two rounding vs pinned_max_round_threshold_mb=1.
    shards = tuple([260 * MIB] * 16 + [12 * MIB] * 16 + [4])
    host_default_round_1inflight = analyze_host_pinned_memory(
        HostPinnedConfig(
            shard_sizes_bytes=shards,
            pinned_max_round_threshold_mb=None,
            share_memory=True,
            cpu_offloaded_moments_bytes=4 * GIB,
            concurrent_inflight_saves=1,
            host_ram_budget_bytes=20 * GIB,
            shm_budget_bytes=16 * GIB,
        )
    )
    host_default_round = analyze_host_pinned_memory(
        HostPinnedConfig(
            shard_sizes_bytes=shards,
            pinned_max_round_threshold_mb=None,
            share_memory=True,
            cpu_offloaded_moments_bytes=4 * GIB,
            concurrent_inflight_saves=2,
            host_ram_budget_bytes=20 * GIB,
            shm_budget_bytes=16 * GIB,
        )
    )
    host_tuned_round = analyze_host_pinned_memory(
        HostPinnedConfig(
            shard_sizes_bytes=shards,
            pinned_max_round_threshold_mb=1,
            share_memory=True,
            cpu_offloaded_moments_bytes=4 * GIB,
            concurrent_inflight_saves=1,
            host_ram_budget_bytes=20 * GIB,
            shm_budget_bytes=16 * GIB,
        )
    )

    # Example 4: Joint schedule (bad sync GC=50 + 1-inflight unrounded host vs tuned GC=10 + threshold=1 + async_with_pinned_mem).
    sched_bad = simulate_joint_cp_ckpt_schedule(
        JointScheduleConfig(
            total_steps=40,
            save_interval=20,
            step_compute_s=2.0,
            staging_s=1.5,
            persist_s=6.0,
            async_mode="disabled",
            gc_freq=50,
            base_device_bytes=60 * GIB,
            cp_peak_transient_bytes=16 * GIB,
            leaked_cycle_bytes_per_step=300 * MIB,
            page_size_bytes=20 * MIB,
            device_hbm_budget_bytes=80 * GIB,
            ckpt_host_footprint_bytes=host_default_round_1inflight.total_host_peak_bytes,
            host_ram_budget_bytes=12 * GIB,
        )
    )
    sched_tuned = simulate_joint_cp_ckpt_schedule(
        JointScheduleConfig(
            total_steps=40,
            save_interval=20,
            step_compute_s=2.0,
            staging_s=1.5,
            persist_s=6.0,
            async_mode="async_with_pinned_mem",
            gc_freq=10,
            base_device_bytes=60 * GIB,
            cp_peak_transient_bytes=16 * GIB,
            leaked_cycle_bytes_per_step=300 * MIB,
            page_size_bytes=20 * MIB,
            device_hbm_budget_bytes=80 * GIB,
            ckpt_host_footprint_bytes=host_tuned_round.total_host_peak_bytes,
            host_ram_budget_bytes=12 * GIB,
        )
    )

    return {
        "usp_comparison": {
            "ring_only_8": dataclasses.asdict(usp_only_ring),
            "ulysses_only_8_kv_repeat": dataclasses.asdict(usp_only_ulysses),
            "hybrid_u4_r2": dataclasses.asdict(usp_hybrid),
        },
        "expandable_pool": {
            "sliver_pinned_after_unmap": dataclasses.asdict(sliver_pool),
            "after_gc_sliver_freed_unmap": dataclasses.asdict(clean_pool),
        },
        "host_pinned_audit": {
            "default_pow2_rounding_1inflight": dataclasses.asdict(host_default_round_1inflight),
            "default_pow2_rounding_2inflight": dataclasses.asdict(host_default_round),
            "threshold_1mb_1inflight": dataclasses.asdict(host_tuned_round),
        },
        "joint_schedule": {
            "untuned_sync_gc50": dataclasses.asdict(sched_bad),
            "tuned_async_pinned_gc10": dataclasses.asdict(sched_tuned),
        },
        "cpu_probes": run_cpu_probes(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint to run probes and export results.json."""
    parser = argparse.ArgumentParser(description="Run Section 06.06 exercises and CPU probes.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="Directory to write results.json.",
    )
    args = parser.parse_args(argv)
    report = build_report()
    out_path = _atomic_write_json(args.output_dir, "results.json", report)
    print(f"Wrote {out_path}")
    probes = report["cpu_probes"]
    if probes.get("available"):
        print(
            "CPU probes OK: "
            f"torch={probes['torch_version']} "
            f"ulysses_max_diff={probes['ulysses_kv_repeat_max_diff']:.3e} "
            f"ring_headtail_max_diff={probes['ring_headtail_online_softmax_max_diff']:.3e} "
            f"stager_isolated={probes['stager_isolated_from_mutation']}"
        )
    else:
        print(f"CPU probes skipped: {probes.get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
