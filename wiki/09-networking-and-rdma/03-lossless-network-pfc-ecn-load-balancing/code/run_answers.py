"""Export fresh native CPU experiment results for Section 09.03 without overwriting."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir is unsafe or results.json already exists."""
    if ".." in output_dir.parts:
        raise SystemExit(f"Error: output directory must not contain '..': {output_dir}")
    if output_dir.is_symlink():
        raise SystemExit(f"Error: output directory must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise SystemExit(
            f"Error: output path exists and is not a directory: {output_dir}"
        )
    out_file = output_dir / "results.json"
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )
    return out_file


def _atomic_write_new(out_file: Path, payload: str) -> None:
    """Write payload to a sibling temp file, fsync, and hard-link atomically."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_file.parent,
            prefix=".results-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_path, out_file)
    except FileExistsError as exc:
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    """Run stdlib CPU experiments and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    out_file = _validate_output_target(output_dir)

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": "Python standard library only",
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_new(out_file, payload)

    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
