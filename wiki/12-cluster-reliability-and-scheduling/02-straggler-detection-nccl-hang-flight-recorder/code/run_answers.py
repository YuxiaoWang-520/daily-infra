"""Export CPU verification results for Section 12.02 atomically without clobber."""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import platform
import secrets
import sys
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

_RESULT_FILENAME = "results.json"
_DARWIN_SYSTEM_SYMLINKS: frozenset[str] = frozenset({"tmp", "var", "etc"})
_DIR_OPEN_FLAGS: int = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
_TMP_OPEN_FLAGS: int = (
    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
)
_DIR_MODE = 0o755
_TMP_MODE = 0o600
_TMP_TOKEN_BYTES = 8


class EnvironmentDict(TypedDict):
    """Typed environment metadata saved alongside CPU verification results."""

    python: str
    platform: str
    dependencies: str


class VerificationReportDict(TypedDict):
    """Top-level typed JSON schema exported by run_answers.py."""

    at: str
    environment: EnvironmentDict
    exercise1: Exercise1SuiteReport
    exercise2: Exercise2SuiteReport


def _parse_output_dir(raw: str) -> Path:
    """Validate raw --output-dir string before constructing a Path."""
    if not raw.strip():
        raise SystemExit("Error: --output-dir must not be empty or whitespace")
    if "\x00" in raw:
        raise SystemExit("Error: --output-dir must not contain null bytes")
    output_dir = Path(raw)
    if ".." in output_dir.parts:
        raise SystemExit(f"Error: parent traversal '..' is not allowed: {output_dir}")
    return output_dir


def _open_darwin_system_dir(cur_fd: int, part: str) -> int | None:
    """Resolve Darwin depth-1 /tmp, /var, /etc -> private/<part> without symlinks."""
    if sys.platform != "darwin" or part not in _DARWIN_SYSTEM_SYMLINKS:
        return None
    try:
        target = os.readlink(part, dir_fd=cur_fd)
    except OSError:
        return None
    if target != f"private/{part}":
        return None
    private_fd = os.open("private", _DIR_OPEN_FLAGS, dir_fd=cur_fd)
    try:
        return os.open(part, _DIR_OPEN_FLAGS, dir_fd=private_fd)
    finally:
        os.close(private_fd)


def _step_into_dir(
    cur_fd: int,
    part: str,
    *,
    allow_darwin_root: bool,
    create_missing: bool,
) -> int | None:
    """Open one dir component via dir_fd with O_NOFOLLOW (creating if needed)."""
    try:
        return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
    except FileNotFoundError:
        if not create_missing:
            return None
        with contextlib.suppress(FileExistsError):
            os.mkdir(part, _DIR_MODE, dir_fd=cur_fd)
            os.fsync(cur_fd)
        try:
            return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
        except OSError as exc:
            raise SystemExit(
                f"Error: unsafe or non-directory path component {part!r}: {exc}"
            ) from exc
    except OSError as exc:
        if allow_darwin_root and exc.errno in (errno.ELOOP, errno.ENOTDIR):
            resolved = _open_darwin_system_dir(cur_fd, part)
            if resolved is not None:
                return resolved
        raise SystemExit(
            f"Error: symlink or non-directory component rejected ({part!r}): {exc}"
        ) from exc


def _traverse_output_dir(output_dir: Path, *, create_missing: bool) -> int | None:
    """Walk output_dir component-by-component with dir_fd and O_NOFOLLOW."""
    is_abs = output_dir.is_absolute()
    base = output_dir.anchor if is_abs else "."
    parts = [p for p in output_dir.parts if p not in (output_dir.anchor, ".")]
    cur_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for depth, part in enumerate(parts):
            next_fd = _step_into_dir(
                cur_fd,
                part,
                allow_darwin_root=(is_abs and depth == 0),
                create_missing=create_missing,
            )
            os.close(cur_fd)
            if next_fd is None:
                return None
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(cur_fd)
        raise


def _preflight_output_dir(output_dir: Path) -> None:
    """Fail fast without mkdir if ancestors are unsafe or output already exists."""
    dir_fd = _traverse_output_dir(output_dir, create_missing=False)
    if dir_fd is None:
        return
    try:
        try:
            os.lstat(_RESULT_FILENAME, dir_fd=dir_fd)
        except FileNotFoundError:
            return
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: "
            f"{output_dir / _RESULT_FILENAME}"
        )
    finally:
        os.close(dir_fd)


def _write_all_and_fsync(fd: int, data: bytes) -> None:
    """Write every byte to fd and flush to durable storage."""
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])
    os.fsync(fd)


def _atomic_publish_in_dir(output_dir: Path, payload: str) -> Path:
    """Create output_dir via dir_fd and atomically publish results.json via os.link."""
    dir_fd = _traverse_output_dir(output_dir, create_missing=True)
    if dir_fd is None:
        raise SystemExit(f"Error: unable to open output directory: {output_dir}")
    tmp_name = f".{_RESULT_FILENAME}.tmp.{secrets.token_hex(_TMP_TOKEN_BYTES)}"
    out_file = output_dir / _RESULT_FILENAME
    try:
        try:
            fd = os.open(tmp_name, _TMP_OPEN_FLAGS, _TMP_MODE, dir_fd=dir_fd)
        except OSError as exc:
            raise SystemExit(
                f"Error: failed to create temp file in {output_dir}: {exc}"
            ) from exc
        try:
            try:
                _write_all_and_fsync(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            try:
                os.link(
                    tmp_name,
                    _RESULT_FILENAME,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
            except FileExistsError as exc:
                raise SystemExit(
                    f"Error: refusing to overwrite existing output file: {out_file}"
                ) from exc
            os.fsync(dir_fd)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            with contextlib.suppress(OSError):
                os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return out_file


def main(argv: list[str] | None = None) -> None:
    """Run stdlib CPU experiments and atomically publish results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    output_dir = _parse_output_dir(args.output_dir)
    _preflight_output_dir(output_dir)

    report: VerificationReportDict = {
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
    out_file = _atomic_publish_in_dir(output_dir, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
