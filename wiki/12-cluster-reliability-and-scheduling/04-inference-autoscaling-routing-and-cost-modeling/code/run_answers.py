"""Export fresh CPU experiment results for Section 12.04 atomically without clobber."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import secrets
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

from answers import (
    Exercise1SuiteReport,
    Exercise2SuiteReport,
    run_exercise1_suite,
    run_exercise2_suite,
)

_OUTPUT_FILENAME = "results.json"
_DARWIN_SYSTEM_ROOT_SYMLINKS = frozenset({"tmp", "var", "etc"})
_DIR_MODE = 0o755
_FILE_MODE = 0o644
_TEMP_TOKEN_BYTES = 8
_MIN_ROOT_PREFIX_PARTS = 2


class EnvironmentDict(TypedDict):
    """Execution environment metadata embedded in results.json."""

    python: str
    platform: str
    dependencies: str


class ExperimentReport(TypedDict):
    """Top-level schema for Section 12.04 results.json."""

    at: str
    environment: EnvironmentDict
    exercise1: Exercise1SuiteReport
    exercise2: Exercise2SuiteReport


def _parse_and_normalize_parts(raw: str) -> tuple[bool, tuple[str, ...]]:
    """Validate raw --output-dir string and split into safe traversal components."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise SystemExit(
            f"Error: --output-dir must be a non-empty path without NUL bytes: {raw!r}"
        )
    path = Path(raw)
    if ".." in path.parts:
        raise SystemExit(f"Error: parent traversal '..' is not allowed: {raw!r}")

    is_abs = path.is_absolute()
    parts = [p for p in path.parts if p not in ("", ".", path.anchor)]

    # Explicitly allow macOS system root symlinks (/tmp, /var, /etc -> private/*)
    # while still forbidding all user/non-system symlinks via O_NOFOLLOW traversal.
    if (
        sys.platform == "darwin"
        and is_abs
        and len(path.parts) >= _MIN_ROOT_PREFIX_PARTS
        and parts
        and parts[0] in _DARWIN_SYSTEM_ROOT_SYMLINKS
    ):
        root_name = parts[0]
        with contextlib.suppress(OSError):
            if os.readlink(f"/{root_name}") == f"private/{root_name}":
                parts = ["private", *parts]

    return is_abs, tuple(parts)


def _open_or_create_dir_fd(is_abs: bool, parts: tuple[str, ...], raw: str) -> int:
    """Traverse components via O_DIRECTORY|O_NOFOLLOW, creating missing leaf dirs."""
    dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    anchor = "/" if is_abs else "."
    try:
        cur_fd = os.open(anchor, dir_flags)
    except OSError as exc:
        raise SystemExit(
            f"Error: cannot open base directory {anchor!r}: {exc}"
        ) from exc

    try:
        for part in parts:
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, _DIR_MODE, dir_fd=cur_fd)
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except OSError as exc:
        os.close(cur_fd)
        raise SystemExit(
            f"Error: unsafe or non-directory component in --output-dir {raw!r}: {exc}"
        ) from exc
    return cur_fd


def _ensure_target_absent(dir_fd: int, raw: str) -> None:
    """Fail fast if results.json already exists (including dangling symlinks)."""
    try:
        os.lstat(_OUTPUT_FILENAME, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    raise SystemExit(
        f"Error: refusing to overwrite existing output file in {raw!r}: "
        f"{_OUTPUT_FILENAME}"
    )


def _write_all_and_fsync(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])
    os.fsync(fd)


def _atomic_publish_in_dir_fd(dir_fd: int, payload: str, raw: str) -> None:
    """Write payload to an exclusive temp file and link+fsync atomically via dir_fd."""
    tmp_name = f".{_OUTPUT_FILENAME}.tmp.{secrets.token_hex(_TEMP_TOKEN_BYTES)}"
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = payload.encode("utf-8")
    tmp_created = False

    try:
        fd = os.open(tmp_name, file_flags, _FILE_MODE, dir_fd=dir_fd)
        tmp_created = True
        try:
            _write_all_and_fsync(fd, data)
        finally:
            os.close(fd)
        try:
            os.link(tmp_name, _OUTPUT_FILENAME, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file in {raw!r}: "
                f"{_OUTPUT_FILENAME}"
            ) from exc
        os.fsync(dir_fd)
    finally:
        if tmp_created:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
                os.fsync(dir_fd)


def main(argv: Sequence[str] | None = None) -> None:
    """Run stdlib CPU experiments and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    raw_dir: str = args.output_dir
    is_abs, parts = _parse_and_normalize_parts(raw_dir)

    dir_fd = _open_or_create_dir_fd(is_abs, parts, raw_dir)
    try:
        _ensure_target_absent(dir_fd, raw_dir)
        report: ExperimentReport = {
            "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "dependencies": "Python standard library only",
            },
            "exercise1": run_exercise1_suite(),
            "exercise2": run_exercise2_suite(),
        }
        payload = (
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        _atomic_publish_in_dir_fd(dir_fd, payload, raw_dir)
    finally:
        os.close(dir_fd)

    out_path = Path(raw_dir) / _OUTPUT_FILENAME
    print(f"Saved {out_path} from CPU experiments.")


if __name__ == "__main__":
    main()
