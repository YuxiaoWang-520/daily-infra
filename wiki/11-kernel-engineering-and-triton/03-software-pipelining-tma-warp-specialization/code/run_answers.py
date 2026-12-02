"""Export CPU experiment results for Section 11.03 atomically without overwrite."""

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
from zoneinfo import ZoneInfo

from answers import run_exercise1_suite, run_exercise2_suite

_DARWIN_PLATFORM_SYMLINKS = frozenset(
    Path("/") / name for name in ("tmp", "var", "etc")
)
_RESULTS_FILENAME = "results.json"


def _is_allowlisted_darwin_symlink(path: Path) -> bool:
    """Allow only macOS depth-1 system symlinks (/tmp, /var, /etc -> private/*)."""
    if sys.platform != "darwin" or path not in _DARWIN_PLATFORM_SYMLINKS:
        return False
    try:
        return os.readlink(path) == f"private/{path.name}"
    except OSError:
        return False


def _validate_output_dir(raw_output_dir: str) -> Path:
    """Reject empty/traversal paths, non-allowlisted symlinks, and existing targets."""
    if not raw_output_dir or not raw_output_dir.strip():
        raise SystemExit("Error: --output-dir must be a non-empty path")
    output_dir = Path(raw_output_dir)
    if ".." in output_dir.parts:
        raise SystemExit(
            f"Error: output directory must not contain '..' segments: {output_dir}"
        )

    current = Path(output_dir.anchor) if output_dir.is_absolute() else Path()
    for part in output_dir.parts:
        if output_dir.is_absolute() and part == output_dir.anchor:
            continue
        current = current / part
        if current.is_symlink():
            if not _is_allowlisted_darwin_symlink(current):
                raise SystemExit(
                    f"Error: output directory path contains a symlink: {current}"
                )
        elif current.exists() and not current.is_dir():
            raise SystemExit(
                f"Error: output path ancestor exists and is not a directory: {current}"
            )

    out_file = output_dir / _RESULTS_FILENAME
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )
    return output_dir


def _step_open_dir(cur_fd: int, segment: str, full_display: Path) -> int:
    """Open or create one directory segment relative to cur_fd with O_NOFOLLOW."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        return os.open(segment, dir_flags, dir_fd=cur_fd)
    except FileNotFoundError:
        with contextlib.suppress(FileExistsError):
            os.mkdir(segment, 0o755, dir_fd=cur_fd)
        try:
            return os.open(segment, dir_flags, dir_fd=cur_fd)
        except OSError as exc:
            raise SystemExit(
                f"Error: unsafe or non-directory output path: {full_display} ({exc})"
            ) from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(
                f"Error: output directory path contains a symlink: {full_display}"
            ) from exc
        raise SystemExit(
            f"Error: output path exists and is not a directory: {full_display}"
        ) from exc


def _open_pinned_output_dir(output_dir: Path) -> int:
    """Walk and create output_dir step-by-step via dir_fd + O_NOFOLLOW."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    is_abs = output_dir.is_absolute()
    cur_fd = os.open(output_dir.anchor if is_abs else ".", dir_flags)
    current = Path(output_dir.anchor) if is_abs else Path()
    try:
        for part in output_dir.parts:
            if is_abs and part == output_dir.anchor:
                continue
            current = current / part
            segments: tuple[str, ...] = (
                ("private", current.name)
                if current.is_symlink() and _is_allowlisted_darwin_symlink(current)
                else (part,)
            )
            for seg in segments:
                next_fd = _step_open_dir(cur_fd, seg, current)
                os.close(cur_fd)
                cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _atomic_write_new_file(output_dir: Path, payload: str) -> Path:
    """Write payload into dir_fd-pinned sibling temp file and hard-link atomically."""
    encoded = payload.encode("utf-8")
    tmp_name = f".{_RESULTS_FILENAME}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    out_file = output_dir / _RESULTS_FILENAME

    dir_fd = _open_pinned_output_dir(output_dir)
    try:
        fd = os.open(tmp_name, file_flags, 0o600, dir_fd=dir_fd)
        try:
            try:
                view = memoryview(encoded)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
                os.fsync(fd)
            finally:
                os.close(fd)
            os.link(
                tmp_name,
                _RESULTS_FILENAME,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            os.fsync(dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: {out_file}"
            ) from exc
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    return out_file


def main(argv: list[str] | None = None) -> None:
    """Parse CLI args, run stdlib CPU experiments, and atomically write JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    output_dir = _validate_output_dir(args.output_dir)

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
    out_file = _atomic_write_new_file(output_dir, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
