"""Export fresh CPU analytical & simulation results for Section 04.08."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and write fresh CPU experiment results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write into symlinked --output-dir: {out_dir}")
    out_file = out_dir / "results.json"
    if out_file.is_symlink() or out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_file}")

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "mode": "cpu-standard-library-analytical-and-discrete-event",
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    out_dir.mkdir(parents=True, exist_ok=True)
    with out_file.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Saved {out_file} from CPU analytical and lease simulation suites.")


if __name__ == "__main__":
    main()
