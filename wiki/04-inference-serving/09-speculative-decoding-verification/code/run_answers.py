"""Export reproducible CPU verification results for Section 04.09."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from answers import run_exercise1_suite, run_exercise2_suite


def _shanghai_iso_now() -> str:
    """Return current ISO-8601 timestamp in Asia/Shanghai with UTC+8 fallback."""
    try:
        tz: timezone | ZoneInfo = ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=8))
    return datetime.now(tz).isoformat()


def _prepare_output_file(output_dir: Path) -> Path:
    """Validate output_dir and results.json are non-symlinks and create directory."""
    if output_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output-dir exists and is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {output_dir}")

    out_file = output_dir / "results.json"
    if out_file.is_symlink():
        raise ValueError(f"Output file must not be a symlink: {out_file}")
    return out_file


def main(argv: Sequence[str] | None = None) -> int:
    """Run Exercise 1 and Exercise 2 CPU suites and write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out_file = _prepare_output_file(args.output_dir)

    ex1 = run_exercise1_suite()
    ex2 = run_exercise2_suite()
    report = {
        "at": _shanghai_iso_now(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": "Python standard library only (CPU)",
        },
        "exercise1": asdict(ex1),
        "exercise2": asdict(ex2),
    }

    # Serialize in memory first so serialization errors never truncate out_file.
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    out_file.write_text(payload, encoding="utf-8")

    ex1_res = ex1.textbook_3token_exact_residual
    ex1_bug = ex1.textbook_3token_exact_naive_bug
    mc_tv = ex1.mc_single_position_residual.tv_distance_vs_target
    seq_tv = ex1.markov_multi_step_residual.step2_tv_distance
    cross_b = ex2.crossover_batch_size_alpha075_gamma4
    dyn_sched = [list(entry) for entry in ex2.synthesized_dynamic_sd_schedule_alpha075]
    print(f"Saved {out_file} from CPU experiments.")
    print(
        f"[Exercise 1] exact residual max_abs_err={ex1_res.max_abs_error:.2e}, "
        f"naive bug max_abs_err={ex1_bug.max_abs_error:.4f}, "
        f"MC residual TV={mc_tv:.5f}, Markov step2 TV={seq_tv:.5f}"
    )
    print(
        f"[Exercise 2] ridge M*={ex2.weight_only_ridge_tokens:.1f} tokens, "
        f"crossover B(alpha=0.75, gamma=4)={cross_b}, "
        f"dynamic schedule={dyn_sched}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
