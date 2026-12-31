"""Reproducible CPU experiment runner for Section 12.06."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
    generate_colocation_trace,
    normalize_eviction_key,
    predict_batch_latency_ms,
    simulate_elastic_colocation,
    solve_slo_token_budget,
)
from exercises import (  # noqa: E402
    ElasticClusterConfig,
    LatencyModelConfig,
    PolicyName,
    PolicySimResult,
)


def _write_json_no_overwrite(
    output_dir: Path, filename: str, payload: dict[str, object]
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    dir_fd = os.open(output_dir, os.O_RDONLY | o_dir | o_nofollow)
    tmp_name = f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow,
            0o644,
            dir_fd=dir_fd,
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.link(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output_dir / filename}"
            ) from exc
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    return output_dir / filename


def _summarize_policy(rows: list[PolicySimResult]) -> dict[str, float]:
    if not rows:
        raise ValueError("rows must be non-empty")
    n = float(len(rows))
    return {
        "online_slo_rate": round(sum(r.online_slo_rate for r in rows) / n, 4),
        "online_p99_ttft_ms": round(sum(r.online_p99_ttft_ms for r in rows) / n, 2),
        "online_p99_itl_ms": round(sum(r.online_p99_itl_ms for r in rows) / n, 2),
        "deadline_rate": round(sum(r.deadline_rate for r in rows) / n, 4),
        "offline_tokens_per_sec": round(
            sum(r.offline_tokens_per_sec for r in rows) / n, 2
        ),
        "preemptions": round(sum(r.preemptions for r in rows) / n, 2),
        "recompute_tokens_wasted": round(
            sum(r.recompute_tokens_wasted for r in rows) / n, 1
        ),
        "total_goodput_score": round(sum(r.total_goodput_score for r in rows) / n, 2),
        "mean_kv_utilization": round(sum(r.mean_kv_utilization for r in rows) / n, 4),
    }


def run_benchmark(horizon_sec: float, seeds: tuple[int, ...]) -> dict[str, object]:
    """Run single-step analytical checks and multi-seed cluster simulation."""
    lat_cfg = LatencyModelConfig()
    analytical = {
        "lat_p2048_c0_ms": round(predict_batch_latency_ms(2048, 0, lat_cfg), 3),
        "lat_p2048_c40960_ms": round(predict_batch_latency_ms(2048, 40960, lat_cfg), 3),
        "slo_budget_on16_c16384_40ms": solve_slo_token_budget(
            16, 16384, 40.0, 4096, lat_cfg
        ),
        "slo_budget_on16_c40960_40ms": solve_slo_token_budget(
            16, 40960, 40.0, 4096, lat_cfg
        ),
        "evict_key_low_first_on0": list(normalize_eviction_key(0, 100.0, True)),
        "evict_key_low_first_off10": list(normalize_eviction_key(10, 105.0, True)),
    }

    policies: tuple[PolicyName, ...] = (
        "static_segregated",
        "naive_colocate_fcfs",
        "priority_static_quota",
        "elastic_slo_bidding",
    )
    per_policy: dict[PolicyName, list[PolicySimResult]] = {p: [] for p in policies}

    for seed in seeds:
        cfg = ElasticClusterConfig(horizon_sec=horizon_sec, seed=seed)
        events = generate_colocation_trace(cfg)
        for pol in policies:
            per_policy[pol].append(simulate_elastic_colocation(events, pol, cfg))

    summary = {pol: _summarize_policy(per_policy[pol]) for pol in policies}
    per_seed_dicts = {
        pol: [asdict(item) for item in items] for pol, items in per_policy.items()
    }

    return {
        "horizon_sec": horizon_sec,
        "seeds": list(seeds),
        "analytical": analytical,
        "summary_mean": summary,
        "per_seed": per_seed_dicts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Section 12.06 CPU experiments.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon-sec", type=float, default=120.0)
    args = parser.parse_args()

    payload = run_benchmark(args.horizon_sec, (20261231, 20270101, 20270102, 20270103))
    out_file = _write_json_no_overwrite(args.output_dir, "results.json", payload)
    print(f"Wrote {out_file}")
    print(json.dumps(payload["summary_mean"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
