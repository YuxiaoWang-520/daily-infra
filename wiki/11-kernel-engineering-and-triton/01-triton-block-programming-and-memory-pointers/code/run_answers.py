"""Export fresh native CPU experiment results for Section 11.01 safely and atomically."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import sys
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite

_DARWIN_SYSTEM_SYMLINKS: frozenset[Path] = (
    frozenset(Path("/", seg) for seg in ("tmp", "var", "etc"))
    if sys.platform == "darwin"
    else frozenset()
)
_OUTPUT_FILENAME = "results.json"


def _validate_output_dir(raw_output_dir: str) -> tuple[Path, Path]:
    """Reject empty paths, traversal, symlinks, file ancestors, and existing results.json."""
    if not raw_output_dir.strip():
        raise ValueError("Refusing empty or whitespace-only --output-dir")
    output_dir = Path(raw_output_dir)
    if ".." in output_dir.parts:
        raise ValueError(f"Refusing path traversal in --output-dir: {output_dir}")
    if output_dir.is_symlink():
        raise ValueError(f"Refusing symlinked --output-dir: {output_dir}")

    cur = Path("/") if output_dir.is_absolute() else Path(".")
    for part in output_dir.parts:
        if part in ("", "/"):
            continue
        cur = cur / part
        if cur in _DARWIN_SYSTEM_SYMLINKS and cur != output_dir:
            continue
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink component in --output-dir: {cur}")
        if cur.exists() and not cur.is_dir():
            raise ValueError(f"Non-directory path component in --output-dir: {cur}")

    out_file = output_dir / _OUTPUT_FILENAME
    if out_file.is_symlink() or out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_file}")
    return output_dir, out_file


def _write_temp_in_dir(parent_fd: int, tmp_name: str, payload: bytes) -> None:
    """Create and fsync a mode-0600 sibling temp file inside a pinned directory descriptor."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_name, flags, 0o600, dir_fd=parent_fd)
    try:
        stream = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_write_new_file(output_dir: Path, payload: bytes) -> None:
    """Pin output_dir with dir_fd, write sibling temp file, link atomically, and fsync dir."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parent_fd = os.open(output_dir, dir_flags)
    tmp_name = f".{_OUTPUT_FILENAME}.tmp.{os.getpid()}.{secrets.token_hex(8)}"
    try:
        _write_temp_in_dir(parent_fd, tmp_name, payload)
        try:
            os.link(tmp_name, _OUTPUT_FILENAME, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            os.fsync(parent_fd)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def main(argv: Sequence[str] | None = None) -> int:
    """Run Section 11.01 CPU suites and atomically write results.json without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)

    try:
        output_dir, out_file = _validate_output_dir(args.output_dir)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "mode": "cpu-standard-library-triton-spmd-and-jit-simulator",
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError(f"Refusing unsafe --output-dir after mkdir: {output_dir}")
        _atomic_write_new_file(output_dir, payload)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"Saved {out_file} from Section 11.01 CPU simulation suites.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
