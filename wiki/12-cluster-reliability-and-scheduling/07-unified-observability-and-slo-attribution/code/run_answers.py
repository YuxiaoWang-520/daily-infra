"""Reproducible CPU experiment runner for Section 12.07."""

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
    attribute_serving_slo_breach,
    classify_mycroft_chunk_state,
    compute_ring_buffer_drop_bound,
    generate_cluster_scenario,
    simulate_observability_policy,
)
from exercises import (  # noqa: E402
    ChunkProgress,
    InfraTelemetryWindow,
    PolicyEvaluation,
    PolicyName,
    RingBufferConfig,
    ServingTraceSample,
)

DEFAULT_SEEDS = (42, 101, 2027, 9001)
POLICIES: tuple[PolicyName, ...] = (
    "naive_first_reporter",
    "single_layer_zscore",
    "cross_layer_no_guard",
    "unified_cog_map_guarded",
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


def _summarize_policy(rows: list[PolicyEvaluation]) -> dict[str, float]:
    if not rows:
        raise ValueError("rows must be non-empty")
    n = float(len(rows))
    return {
        "root_cause_precision": round(sum(r.root_cause_precision for r in rows) / n, 4),
        "root_cause_recall": round(sum(r.root_cause_recall for r in rows) / n, 4),
        "false_evictions": round(sum(r.false_evictions for r in rows) / n, 2),
        "true_evictions": round(sum(r.true_evictions for r in rows) / n, 2),
        "noise_false_alarms": round(sum(r.noise_false_alarms for r in rows) / n, 2),
        "mean_detection_ticks": round(sum(r.mean_detection_ticks for r in rows) / n, 2),
        "effective_cluster_availability": round(
            sum(r.effective_cluster_availability for r in rows) / n, 4
        ),
        "serving_slo_attainment": round(
            sum(r.serving_slo_attainment for r in rows) / n, 4
        ),
    }


def run_benchmark(seeds: tuple[int, ...] = DEFAULT_SEEDS) -> dict[str, object]:
    """Run Exercise 1 analytical probes and Exercise 2 multi-seed cluster simulation."""
    ring_prom_30s = compute_ring_buffer_drop_bound(
        RingBufferConfig(
            coll_rate_hz=200.0,
            burst_factor=1.5,
            dump_interval_sec=30.0,
            ring_capacity=1024,
            bytes_per_record=192,
        )
    )
    ring_otel_2s = compute_ring_buffer_drop_bound(
        RingBufferConfig(
            coll_rate_hz=200.0,
            burst_factor=1.5,
            dump_interval_sec=2.0,
            ring_capacity=1024,
            bytes_per_record=192,
        )
    )
    chunk_cases = {
        "local_pcie": asdict(
            classify_mycroft_chunk_state(
                ChunkProgress(0, 64, 24, 24), ChunkProgress(1, 64, 64, 64)
            )
        ),
        "network_drop": asdict(
            classify_mycroft_chunk_state(
                ChunkProgress(0, 64, 64, 20), ChunkProgress(1, 64, 40, 40)
            )
        ),
        "gpu_sm_slow": asdict(
            classify_mycroft_chunk_state(ChunkProgress(0, 48, 48, 48))
        ),
    }
    serving_ckpt_case = attribute_serving_slo_breach(
        ServingTraceSample(
            request_id="req-ckpt-1",
            replica_id="R-2-0",
            node_id="N2",
            tor_id="ToR0",
            router_ms=4.0,
            queue_wait_ms=16.0,
            kv_fetch_ms=310.0,
            prefill_exec_ms=150.0,
            pd_xfer_ms=12.0,
            scheduler_overhead_ms=3.0,
            observed_p99_itl_ms=25.0,
            ttft_slo_ms=400.0,
            itl_slo_ms=40.0,
        ),
        InfraTelemetryWindow(
            node_gpu_temp_c=68.0,
            node_sm_clock_ratio=1.0,
            node_nic_pfc_rate=12.0,
            tor_pfc_rate=15.0,
            tor_ecn_rate=20.0,
            shared_storage_write_mbps=4200.0,
            colocated_ckpt_active=True,
        ),
        healthy_peer_prefill_ms=150.0,
        healthy_peer_decode_itl_ms=24.0,
    )

    per_seed_rows: list[dict[str, object]] = []
    by_policy: dict[PolicyName, list[PolicyEvaluation]] = {p: [] for p in POLICIES}
    for seed in seeds:
        topo, injections, ticks = generate_cluster_scenario(seed=seed, num_ticks=120)
        for policy in POLICIES:
            res = simulate_observability_policy(
                policy, topo, injections, ticks, seed=seed
            )
            by_policy[policy].append(res)
            per_seed_rows.append(asdict(res))

    summary = {p: _summarize_policy(rows) for p, rows in by_policy.items()}
    return {
        "exercise_1": {
            "ring_prom_30s": asdict(ring_prom_30s),
            "ring_otel_2s": asdict(ring_otel_2s),
            "mycroft_chunk_cases": chunk_cases,
            "serving_ckpt_case": asdict(serving_ckpt_case),
        },
        "exercise_2": {
            "seeds": list(seeds),
            "summary_by_policy": summary,
            "per_seed_rows": per_seed_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 12.07 CPU benchmark.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where results.json will be written without overwriting.",
    )
    args = parser.parse_args()
    payload = run_benchmark()
    out_file = _write_json_no_overwrite(args.output_dir, "results.json", payload)
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
