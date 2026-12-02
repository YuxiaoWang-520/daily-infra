"""Export fresh CPU analytical and simulation results for Section 10.02."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite


def _is_macos_private_alias(path: Path) -> bool:
    """Allow standard macOS top-level /private/* aliases (e.g. /tmp, /var)."""
    return (
        path.is_symlink()
        and path.parent == Path("/")
        and path.resolve() == Path("/private") / path.name
    )


def _validate_output_dir(out_dir: Path) -> Path:
    """Validate --output-dir against traversal, symlinked ancestors, and overwrites."""
    if ".." in out_dir.parts:
        raise ValueError(f"Refusing path traversal in --output-dir: {out_dir}")
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write into symlinked --output-dir: {out_dir}")
    for ancestor in out_dir.parents:
        if ancestor.is_symlink() and not _is_macos_private_alias(ancestor):
            raise ValueError(
                f"Refusing symlinked ancestor {ancestor} in --output-dir: {out_dir}"
            )
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--output-dir exists and is not a directory: {out_dir}")

    out_file = out_dir / "results.json"
    if out_file.is_symlink() or out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_file}")
    return out_dir


def _atomic_write_new_file(out_dir: Path, out_file: Path, payload_bytes: bytes) -> None:
    """Write payload to a unique temp file, fsync, and hard-link without overwrite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise ValueError(
            f"Refusing to write into non-directory or symlinked dir: {out_dir}"
        )

    tmp_path = out_dir / f".results.json.tmp.{os.getpid()}.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_path, out_file)
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, compute/serialize in memory, and write JSON atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    out_dir = _validate_output_dir(args.output_dir)
    out_file = out_dir / "results.json"

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "mode": "cpu-standard-library-analytical-and-memory-simulator",
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_new_file(out_dir, out_file, payload.encode("utf-8"))
    print(f"Saved {out_file} from Section 10.02 CPU simulation suites.")


if __name__ == "__main__":
    main()
