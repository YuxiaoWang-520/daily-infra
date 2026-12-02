"""Atomically export CPU experiment and analytical results for Section 11.02."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import secrets
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import run_exercise1_suite, run_exercise2_suite

OUTPUT_FILENAME: str = "results.json"


def _parse_output_dir(raw_output_dir: str) -> Path:
    """Reject empty/whitespace paths before constructing a Path object."""
    if not raw_output_dir or not raw_output_dir.strip():
        raise SystemExit("Error: --output-dir must be a non-empty path")
    return Path(raw_output_dir)


def _reject_unsafe_path(output_dir: Path) -> None:
    """Reject '..' traversal and symlinks on output_dir or any of its prefixes."""
    if ".." in output_dir.parts:
        raise SystemExit(
            f"Error: output directory must not contain '..' traversal: {output_dir}"
        )

    accumulated = Path(output_dir.anchor) if output_dir.is_absolute() else Path()
    for part in output_dir.parts:
        if output_dir.is_absolute() and part == output_dir.anchor:
            continue
        accumulated = accumulated / part
        if accumulated.is_symlink():
            raise SystemExit(
                f"Error: output path component must not be a symlink: {accumulated}"
            )

    if output_dir.exists() and not output_dir.is_dir():
        raise SystemExit(
            f"Error: output path exists and is not a directory: {output_dir}"
        )


def _validate_output_target(output_dir: Path) -> Path:
    """Validate output directory and refuse overwriting an existing file or symlink."""
    _reject_unsafe_path(output_dir)
    out_file = output_dir / OUTPUT_FILENAME
    if out_file.is_symlink() or out_file.exists():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )
    return out_file


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte to fd, raising OSError on unexpected zero-byte progress."""
    view = memoryview(data)
    written = 0
    while written < len(data):
        step = os.write(fd, view[written:])
        if step <= 0:
            raise OSError("short write: os.write returned 0 bytes")
        written += step


def _atomic_write_new_file(output_dir: Path, filename: str, payload: str) -> None:
    """Pin output_dir with dir_fd, write sibling temp file, link, and fsync dir."""
    encoded = payload.encode("utf-8")
    dir_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        dir_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        dir_flags |= os.O_NOFOLLOW

    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        file_flags |= os.O_NOFOLLOW

    temp_name = f".{filename}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    dir_fd = os.open(output_dir, dir_flags)
    temp_created = False
    try:
        fd = os.open(temp_name, file_flags, 0o644, dir_fd=dir_fd)
        temp_created = True
        try:
            _write_all(fd, encoded)
            os.fsync(fd)
        finally:
            os.close(fd)

        try:
            os.link(temp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                "Error: refusing to overwrite existing output file: "
                f"{output_dir / filename}"
            ) from exc
        os.unlink(temp_name, dir_fd=dir_fd)
        temp_created = False
        os.fsync(dir_fd)
    finally:
        if temp_created:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temp_name, dir_fd=dir_fd)
        os.close(dir_fd)


def main(argv: list[str] | None = None) -> None:
    """Run CPU verification and analytical suites, exporting results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    output_dir = _parse_output_dir(args.output_dir)
    out_file = _validate_output_target(output_dir)

    report: dict[str, object] = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "cpu",
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    output_dir.mkdir(parents=True, exist_ok=True)
    _reject_unsafe_path(output_dir)
    _atomic_write_new_file(output_dir, OUTPUT_FILENAME, payload)
    print(f"Saved {out_file} from CPU experiments and analytical models.")


if __name__ == "__main__":
    main()
