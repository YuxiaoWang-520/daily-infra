"""Export verified CPU experiments and PyTorch CPU probes for Section 12.05."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import secrets
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from answers import (
    detect_modulo_phase_jump,
    erlang_b_exhaustion,
    initial_hazard_state,
    select_dynamic_spares,
    simulate_nonstationary_policies,
    solve_daly_optimal_interval_hours,
    step_adaptive_cadence,
    update_hazard_posterior,
    weibull_hazard_rate,
)
from exercises import (
    CadenceControllerConfig,
    CadenceState,
    ClusterTraceConfig,
    HazardEstimatorConfig,
    RegimeSegment,
)

_RESULT_FILENAME = "results.json"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW
_DARWIN_ROOT_SYMLINKS = frozenset({"tmp", "var", "etc"})
_PHASE_SWITCH_STEP = 115


def _parse_output_dir(raw: str) -> tuple[Path, tuple[str, ...]]:
    if not raw.strip() or "\x00" in raw:
        raise SystemExit(f"Error: invalid output directory: {raw!r}")
    path = Path(raw)
    if not path.parts or ".." in path.parts:
        raise SystemExit(f"Error: unsafe output directory path: {raw!r}")
    if path.is_absolute():
        parts = tuple(p for p in path.parts if p != path.anchor)
        if not parts:
            raise SystemExit(f"Error: refusing root directory: {raw!r}")
        return path, parts
    cwd = Path(os.getcwd())
    cwd_parts = tuple(p for p in cwd.parts if p != cwd.anchor)
    return path, cwd_parts + path.parts


def _step_dir_fd(cur_fd: int, part: str, *, create: bool, raw: str) -> int | None:
    try:
        return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
    except FileNotFoundError:
        if not create:
            return None
        with contextlib.suppress(FileExistsError):
            os.mkdir(part, 0o755, dir_fd=cur_fd)
        try:
            return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
        except OSError as exc:
            raise SystemExit(
                f"Error creating component {part!r} in {raw!r}: {exc}"
            ) from exc
    except OSError as exc:
        raise SystemExit(f"Error opening component {part!r} in {raw!r}: {exc}") from exc


def _expand_darwin_root_prefix(parts: tuple[str, ...]) -> tuple[str, ...]:
    if sys.platform == "darwin" and parts and parts[0] in _DARWIN_ROOT_SYMLINKS:
        with contextlib.suppress(OSError):
            if os.readlink(f"/{parts[0]}") == f"private/{parts[0]}":
                return ("private", *parts)
    return parts


def _open_verified_dir_fd(
    parts: tuple[str, ...],
    *,
    create: bool,
    raw: str,
) -> int | None:
    walk_parts = _expand_darwin_root_prefix(parts)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in walk_parts:
            next_fd = _step_dir_fd(cur_fd, part, create=create, raw=raw)
            os.close(cur_fd)
            cur_fd = -1
            if next_fd is None:
                return None
            cur_fd = next_fd
        result_fd = cur_fd
        cur_fd = -1
        return result_fd
    finally:
        if cur_fd >= 0:
            os.close(cur_fd)


def _atomic_write_no_clobber(raw_dir: str, payload: dict[str, Any]) -> Path:
    output_dir, abs_parts = _parse_output_dir(raw_dir)
    check_fd = _open_verified_dir_fd(abs_parts, create=False, raw=raw_dir)
    if check_fd is not None:
        try:
            with contextlib.suppress(FileNotFoundError):
                os.stat(_RESULT_FILENAME, dir_fd=check_fd, follow_symlinks=False)
                target = output_dir / _RESULT_FILENAME
                raise SystemExit(f"Error: refusing to overwrite existing {target}")
        finally:
            os.close(check_fd)

    dir_fd = _open_verified_dir_fd(abs_parts, create=True, raw=raw_dir)
    if dir_fd is None:
        raise RuntimeError(f"failed to open target directory {raw_dir!r}")
    tmp_name = f".results-{secrets.token_hex(6)}.tmp"
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        try:
            tmp_fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW,
                0o644,
                dir_fd=dir_fd,
            )
            with os.fdopen(tmp_fd, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(
                    tmp_name, _RESULT_FILENAME, src_dir_fd=dir_fd, dst_dir_fd=dir_fd
                )
            except FileExistsError as exc:
                target = output_dir / _RESULT_FILENAME
                raise SystemExit(
                    f"Error: refusing to overwrite existing {target}"
                ) from exc
            os.fsync(dir_fd)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    return output_dir / _RESULT_FILENAME


def _run_pytorch_cpu_probe() -> dict[str, Any]:
    """Run a PyTorch CPU probe on DefaultStager + dcp.async_save if available."""
    try:
        import torch
        from torch.distributed.checkpoint.filesystem import (
            FileSystemReader,
            FileSystemWriter,
        )
        from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
        from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
        from torch.distributed.checkpoint.state_dict_saver import AsyncSaveResponse
        from torch.distributed.checkpoint.state_dict_saver import (
            async_save as dcp_async_save,
        )
    except ImportError as exc:
        return {"available": False, "reason": str(exc)}

    with tempfile.TemporaryDirectory(prefix="sec1205_dcp_") as tmpdir:
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        stager = DefaultStager(
            StagingOptions(
                use_pinned_memory=False,
                use_shared_memory=False,
                use_async_staging=True,
                use_non_blocking_copy=False,
            )
        )
        try:
            resp = dcp_async_save(
                {"weight": weight},
                storage_writer=FileSystemWriter(tmpdir),
                checkpoint_id=tmpdir,
                no_dist=True,
                async_stager=stager,
            )
            if not isinstance(resp, AsyncSaveResponse):
                raise RuntimeError("expected AsyncSaveResponse from async_save")
            resp.staging_completion.result()
            # Mutate live tensor after staging completes; persisted value stays clean.
            weight.add_(100.0)
            resp.upload_completion.result()

            restored = {"weight": torch.zeros_like(weight)}
            dcp_load(
                restored,
                storage_reader=FileSystemReader(tmpdir),
                no_dist=True,
            )
            isolated_ok = bool(
                torch.equal(
                    restored["weight"],
                    torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
                )
            )
        finally:
            stager.close()

    return {
        "available": True,
        "torch_version": torch.__version__,
        "async_save_response_verified": True,
        "staging_isolation_verified": isolated_ok,
    }


def _build_posterior_trace(est_cfg: HazardEstimatorConfig) -> list[dict[str, Any]]:
    st = initial_hazard_state(est_cfg, 0.0)
    trace: list[dict[str, Any]] = [
        {
            "event": "prior",
            "mtbf_hat_h": round(st.mtbf_hat_hours, 4),
            "lam": round(st.lambda_hat_per_hour, 4),
        }
    ]
    st = update_hazard_posterior(st, 2.0, 3, 0.5, est_cfg)
    trace.append(
        {
            "event": "storm_3_in_2h_hw0.5",
            "mtbf_hat_h": round(st.mtbf_hat_hours, 4),
            "lam": round(st.lambda_hat_per_hour, 4),
        }
    )
    for idx in range(1, 5):
        st = update_hazard_posterior(st, 2.0, 0, 0.0, est_cfg)
        trace.append(
            {
                "event": f"calm_+{idx * 2}h_0fail",
                "mtbf_hat_h": round(st.mtbf_hat_hours, 4),
                "lam": round(st.lambda_hat_per_hour, 4),
            }
        )
    return trace


def _build_cadence_decisions(cad_cfg: CadenceControllerConfig) -> dict[str, Any]:
    cad_normal = step_adaptive_cadence(
        CadenceState(300, 300, 0, 250), 1.0 / 3.0, 45.0, cad_cfg
    )
    cad_storm_bp = step_adaptive_cadence(
        CadenceState(600, 600, 300, 262),
        1.0 / 0.85,
        900.0,
        cad_cfg,
        enforce_bp_floor=True,
    )
    cad_storm_nobp = step_adaptive_cadence(
        CadenceState(600, 600, 300, 262),
        1.0 / 0.85,
        900.0,
        cad_cfg,
        enforce_bp_floor=False,
    )
    cad_storm_clean = step_adaptive_cadence(
        CadenceState(900, 900, 600, cad_storm_bp.applied_steps),
        1.0 / 0.85,
        45.0,
        cad_cfg,
        enforce_bp_floor=True,
    )
    cad_dwell_held = step_adaptive_cadence(
        CadenceState(640, 600, 600, cad_storm_bp.applied_steps),
        1.0 / 0.85,
        45.0,
        cad_cfg,
        enforce_bp_floor=True,
    )
    return {
        "normal_hysteresis": cad_normal.__dict__,
        "storm_with_bp_floor": cad_storm_bp.__dict__,
        "storm_without_bp_floor": cad_storm_nobp.__dict__,
        "storm_clean_ovh_floor": cad_storm_clean.__dict__,
        "held_by_dwell": cad_dwell_held.__dict__,
    }


def _aggregate_multi_seed(
    regimes: tuple[RegimeSegment, ...],
    sim_cfg: ClusterTraceConfig,
    est_cfg: HazardEstimatorConfig,
    cad_cfg: CadenceControllerConfig,
    num_seeds: int = 16,
) -> dict[str, dict[str, float]]:
    acc: dict[str, dict[str, float]] = {}
    for offset in range(num_seeds):
        seed_cfg = replace(sim_cfg, seed=sim_cfg.seed + offset)
        res = simulate_nonstationary_policies(regimes, seed_cfg, est_cfg, cad_cfg)
        for pol, row in res.items():
            bucket = acc.setdefault(
                pol,
                {"ettr": 0.0, "net": 0.0, "goodput": 0.0, "exhaust": 0.0, "bp": 0.0},
            )
            bucket["ettr"] += row["ettr"]
            bucket["net"] += row["net_cluster_efficiency"]
            bucket["goodput"] += row["cluster_goodput"]
            bucket["exhaust"] += float(row["spare_exhaustions"])
            bucket["bp"] += row["bp_stall_hours"]
    return {
        pol: {
            "mean_ettr": round(b["ettr"] / num_seeds, 6),
            "mean_net_efficiency": round(b["net"] / num_seeds, 6),
            "mean_goodput": round(b["goodput"] / num_seeds, 6),
            "mean_spare_exhaustions": round(b["exhaust"] / num_seeds, 2),
            "mean_bp_stall_hours": round(b["bp"] / num_seeds, 4),
        }
        for pol, b in acc.items()
    }


def build_experiment_report() -> dict[str, Any]:
    """Execute all Section 12.05 numerical checks and simulations."""
    est_cfg = HazardEstimatorConfig()
    cad_cfg = CadenceControllerConfig()
    sim_cfg = ClusterTraceConfig()

    weibull_samples = [
        {
            "t_hours": t,
            "beta_0_7": round(weibull_hazard_rate(t, 10.0, 0.7), 6),
            "beta_1_0": round(weibull_hazard_rate(t, 10.0, 1.0), 6),
            "beta_1_8": round(weibull_hazard_rate(t, 10.0, 1.8), 6),
        }
        for t in (0.5, 2.0, 5.0, 10.0, 20.0)
    ]

    daly_normal_h = solve_daly_optimal_interval_hours(1.0 / 3.0, 30.0 / 3600.0)
    daly_storm_h = solve_daly_optimal_interval_hours(1.0 / 0.85, 30.0 / 3600.0)

    steps_seq = tuple(range(1, 301))
    interval_map = {s: (100 if s < _PHASE_SWITCH_STEP else 60) for s in steps_seq}
    phase_jump = detect_modulo_phase_jump(steps_seq, interval_map)

    erlang_table = [
        {
            "mtbf_h": mtbf,
            "offered_load": round(24.0 / mtbf, 3),
            "b_at_17_spares": round(erlang_b_exhaustion(17, 24.0 / mtbf), 6),
            "s_star_1pct": select_dynamic_spares(24.0 / mtbf, 64, 0.01),
        }
        for mtbf in (3.0, 2.0, 1.2, 0.85)
    ]

    regimes = (
        RegimeSegment("steady_phase1", 240.0, 3.0, 45.0, hw_risk_score=0.0),
        RegimeSegment("storm_io_phase2a", 48.0, 0.85, 900.0, hw_risk_score=0.6),
        RegimeSegment("storm_clean_phase2b", 48.0, 0.85, 45.0, hw_risk_score=0.5),
        RegimeSegment("recovery_phase3", 384.0, 3.2, 45.0, hw_risk_score=0.05),
    )
    sim_results = simulate_nonstationary_policies(regimes, sim_cfg, est_cfg, cad_cfg)
    multi_seed = _aggregate_multi_seed(regimes, sim_cfg, est_cfg, cad_cfg)

    return {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "weibull_samples": weibull_samples,
        "posterior_trace": _build_posterior_trace(est_cfg),
        "daly_intervals_min": {
            "normal_3h_min": round(daly_normal_h * 60.0, 4),
            "storm_0_85h_min": round(daly_storm_h * 60.0, 4),
        },
        "cadence_decisions": _build_cadence_decisions(cad_cfg),
        "modulo_phase_jump": phase_jump,
        "erlang_table": erlang_table,
        "single_trace_30d": sim_results,
        "multi_seed_16x30d": multi_seed,
        "pytorch_cpu_probe": _run_pytorch_cpu_probe(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Section 12.05 non-clobbering report generation."""
    parser = argparse.ArgumentParser(description="Export Section 12.05 CPU results.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Target directory for atomic non-clobbering results.json export.",
    )
    args = parser.parse_args(argv)
    report = build_experiment_report()
    out_path = _atomic_write_no_clobber(args.output_dir, report)
    print(f"Wrote verified Section 12.05 report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
