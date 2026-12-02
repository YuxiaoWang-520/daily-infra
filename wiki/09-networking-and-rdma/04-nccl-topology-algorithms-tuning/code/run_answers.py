"""Export fresh CPU verification results for Section 09.04 without overwriting."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite

_RESULT_FILENAME = "results.json"


def _validate_output_dir(output_dir: Path) -> None:
    """Fail fast if output_dir contains '..', is a symlink, or already has results."""
    if ".." in output_dir.parts:
        raise SystemExit(f"Error: output directory must not contain '..': {output_dir}")
    if output_dir.is_symlink():
        raise SystemExit(f"Error: output directory must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise SystemExit(
            f"Error: output path exists and is not a directory: {output_dir}"
        )
    out_file = output_dir / _RESULT_FILENAME
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )


def _write_json_exclusively(output_dir: Path, payload: str) -> Path:
    """Create output_dir and atomically write results.json via O_NOFOLLOW/O_EXCL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(output_dir, dir_flags)
    except OSError as exc:
        raise SystemExit(
            f"Error: refusing unsafe output directory {output_dir}: {exc}"
        ) from exc

    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    out_file = output_dir / _RESULT_FILENAME
    try:
        try:
            fd = os.open(_RESULT_FILENAME, file_flags, 0o644, dir_fd=dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: {out_file}"
            ) from exc
        except OSError as exc:
            raise SystemExit(
                f"Error: failed to create output file {out_file}: {exc}"
            ) from exc
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
    finally:
        os.close(dir_fd)
    return out_file


def main() -> None:
    """Parse CLI args, compute JSON in memory, and write results.json exclusively."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    _validate_output_dir(output_dir)

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "stdlib_only": True,
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    # Compute and serialize JSON strictly in memory before creating directories/files.
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    out_file = _write_json_exclusively(output_dir, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
