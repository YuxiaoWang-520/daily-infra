"""Export fresh CPU experiment results for Section 12.03 atomically without clobber."""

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

from answers import run_exercise1_suite, run_exercise2_suite

_RESULT_FILENAME = "results.json"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW
_DARWIN_ROOT_SYMLINKS = frozenset({"tmp", "var", "etc"})


def _parse_output_dir(raw: str) -> tuple[Path, tuple[str, ...]]:
    """Reject empty/whitespace/NUL/traversal/CWD paths and return absolute parts."""
    if not raw.strip() or "\x00" in raw:
        raise SystemExit(
            f"Error: output directory must be a non-empty valid path: {raw!r}"
        )
    path = Path(raw)
    if not path.parts or ".." in path.parts:
        raise SystemExit(f"Error: unsafe output directory path: {raw!r}")
    if path.is_absolute():
        parts = tuple(p for p in path.parts if p != path.anchor)
        if not parts:
            raise SystemExit(f"Error: refusing root directory as output path: {raw!r}")
        return path, parts
    cwd = Path(os.getcwd())
    cwd_parts = tuple(p for p in cwd.parts if p != cwd.anchor)
    return path, cwd_parts + path.parts


def _step_dir_fd(cur_fd: int, part: str, *, create: bool, raw: str) -> int | None:
    """Advance one directory component via O_DIRECTORY|O_NOFOLLOW, optionally mkdir."""
    try:
        return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
    except FileNotFoundError:
        if not create:
            return None
        with contextlib.suppress(FileExistsError):
            os.mkdir(part, 0o755, dir_fd=cur_fd)
        try:
            return os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
        except OSError as exc:
            raise SystemExit(
                f"Error: unsafe or non-directory component {part!r} in {raw!r}: {exc}"
            ) from exc
    except OSError as exc:
        raise SystemExit(
            f"Error: unsafe or symlink component {part!r} in {raw!r}: {exc}"
        ) from exc


def _expand_darwin_root_prefix(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Allow Darwin's OS-managed depth-1 /tmp, /var, /etc -> private/* symlinks."""
    if sys.platform == "darwin" and parts and parts[0] in _DARWIN_ROOT_SYMLINKS:
        target = f"/{parts[0]}"
        with contextlib.suppress(OSError):
            if os.readlink(target) == f"private/{parts[0]}":
                return ("private", *parts)
    return parts


def _open_verified_dir_fd(
    parts: tuple[str, ...],
    *,
    create: bool,
    raw: str,
) -> int | None:
    """Walk from '/' with O_NOFOLLOW per component and return pinned dir_fd."""
    walk_parts = _expand_darwin_root_prefix(parts)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in walk_parts:
            next_fd = _step_dir_fd(cur_fd, part, create=create, raw=raw)
            os.close(cur_fd)
            cur_fd = -1
            if next_fd is None:
                return None
            cur_fd = next_fd
        result_fd = cur_fd
        cur_fd = -1
        return result_fd
    finally:
        if cur_fd >= 0:
            os.close(cur_fd)


def _ensure_no_existing_result(dir_fd: int, out_display: Path) -> None:
    """Fail if results.json exists (including as a dangling symlink) inside dir_fd."""
    try:
        os.stat(_RESULT_FILENAME, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise SystemExit(
        f"Error: refusing to overwrite existing output file: {out_display}"
    )


def _validate_output_target(raw: str) -> tuple[Path, tuple[str, ...]]:
    """Fail fast before compute if path is unsafe or results.json already exists."""
    output_dir, abs_parts = _parse_output_dir(raw)
    dir_fd = _open_verified_dir_fd(abs_parts, create=False, raw=raw)
    if dir_fd is not None:
        try:
            _ensure_no_existing_result(dir_fd, output_dir / _RESULT_FILENAME)
        finally:
            os.close(dir_fd)
    return output_dir, abs_parts


def _write_and_sync_temp(dir_fd: int, tmp_name: str, data: bytes) -> None:
    """Create an exclusive temp file inside dir_fd, write all bytes, and fsync."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
    fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_new_file(
    raw: str,
    payload: str,
) -> Path:
    """Pin output directory via dir_fd, write sibling temp file, link, and fsync."""
    output_dir, abs_parts = _parse_output_dir(raw)
    out_display = output_dir / _RESULT_FILENAME
    dir_fd = _open_verified_dir_fd(abs_parts, create=True, raw=raw)
    if dir_fd is None:
        raise SystemExit(f"Error: failed to open output directory: {raw!r}")

    tmp_name = f".{_RESULT_FILENAME}.tmp.{secrets.token_hex(8)}"
    data = payload.encode("utf-8")
    try:
        _ensure_no_existing_result(dir_fd, out_display)
        _write_and_sync_temp(dir_fd, tmp_name, data)
        try:
            os.link(
                tmp_name,
                _RESULT_FILENAME,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            os.fsync(dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: {out_display}"
            ) from exc
        except OSError as exc:
            raise SystemExit(
                f"Error: failed to publish output file {out_display}: {exc}"
            ) from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name, dir_fd=dir_fd)
            os.fsync(dir_fd)
        os.close(dir_fd)
    return out_display


def main(argv: list[str] | None = None) -> None:
    """Run stdlib CPU experiments and atomically publish results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    raw_dir: str = args.output_dir
    _validate_output_target(raw_dir)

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
    out_file = _atomic_write_new_file(raw_dir, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
