"""Export fresh native CPU experiment results for Section 10.04 without overwriting."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite

# Read-only allowlist for macOS top-level OS symlinks (/var -> /private/var, etc.).
_SYSTEM_SYMLINK_ALLOWLIST = frozenset(
    {Path("/var"), Path("/tmp"), Path("/etc")}  # noqa: S108
)


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir traverses '..' or symlinks, or results.json exists."""
    if ".." in output_dir.parts:
        raise SystemExit(f"Error: output directory must not contain '..': {output_dir}")
    for ancestor in (output_dir, *output_dir.parents):
        if ancestor in _SYSTEM_SYMLINK_ALLOWLIST:
            continue
        if ancestor.is_symlink():
            raise SystemExit(f"Error: output path traverses a symlink: {ancestor}")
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


def _publish_exclusive_atomic(output_dir: Path, out_file: Path, payload: str) -> None:
    """Write payload to a sibling O_EXCL|O_NOFOLLOW temp file, fsync, and link."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise SystemExit(f"Error: unsafe output directory: {output_dir}")

    tmp_path = output_dir / f".results.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp_path, out_file)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: {out_file}"
            ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Run stdlib CPU experiments and atomically publish results.json."""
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
    _publish_exclusive_atomic(output_dir, out_file, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
