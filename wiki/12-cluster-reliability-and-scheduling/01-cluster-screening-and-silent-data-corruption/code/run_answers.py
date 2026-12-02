"""Export fresh CPU experiment results for Section 12.01 atomically without clobber."""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import platform
import secrets
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import run_exercise1_suite, run_exercise2_suite

# Permit macOS root system symlinks (var/tmp/etc -> private/...) so standard
# tempfile directories work while user-controlled symlinks are rejected.
_ALLOWED_MACOS_ROOT_NAMES = frozenset({"var", "tmp", "etc"})
_RESULTS_FILENAME = "results.json"


def _is_allowed_macos_root_symlink(path: Path) -> bool:
    """Return True only for macOS root /var, /tmp, /etc pointing to private/<name>."""
    if (
        sys.platform != "darwin"
        or path.parent != Path("/")
        or path.name not in _ALLOWED_MACOS_ROOT_NAMES
    ):
        return False
    try:
        return os.readlink(path) == f"private/{path.name}"
    except OSError:
        return False


def _parse_output_dir(raw: str) -> Path:
    """Validate raw --output-dir CLI argument before constructing a Path."""
    if not raw.strip() or "\x00" in raw:
        raise SystemExit(f"Error: invalid empty or NUL --output-dir: {raw!r}")
    return Path(raw)


def _reject_parent_traversal_and_symlinks(path: Path) -> None:
    """Reject '..' segments and user-controlled symlinks along path/ancestors."""
    if ".." in path.parts:
        raise SystemExit(f"Error: parent traversal '..' is not allowed: {path}")
    current = Path(path.anchor) if path.is_absolute() else Path(".")
    for part in path.parts:
        if part == path.anchor:
            continue
        current = current / part
        if current.is_symlink() and not _is_allowed_macos_root_symlink(current):
            raise SystemExit(f"Error: symlink component is not allowed: {current}")


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir is unsafe or results.json already exists."""
    out_file = output_dir / _RESULTS_FILENAME
    _reject_parent_traversal_and_symlinks(out_file)
    if output_dir.exists() and not output_dir.is_dir():
        raise SystemExit(
            f"Error: output path exists and is not a directory: {output_dir}"
        )
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )
    return out_file


def _open_pinned_output_dir(output_dir: Path) -> int:
    """Create missing components and return a kernel-pinned dir_fd without symlinks."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    is_abs = output_dir.is_absolute()
    parts = [p for p in output_dir.parts if p not in (output_dir.anchor, "", ".")]
    cur_fd = os.open("/" if is_abs else ".", dir_flags)
    try:
        for depth, part in enumerate(parts):
            allow_sys = (
                depth == 0
                and is_abs
                and _is_allowed_macos_root_symlink(Path("/") / part)
            )
            open_flags = dir_flags if allow_sys else (dir_flags | nofollow)
            try:
                next_fd = os.open(part, open_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                next_fd = os.open(part, dir_flags | nofollow, dir_fd=cur_fd)
            except OSError as exc:
                raise SystemExit(
                    f"Error: unsafe output directory component {part!r}: {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _fsync_dir_fd(dir_fd: int) -> None:
    """Fsync directory fd, explicitly tolerating only EINVAL/EBADF on unsupported FS."""
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF):
            raise


def _atomic_write_new_file(output_dir: Path, filename: str, payload: str) -> None:
    """Write payload to an exclusive temp file inside pinned dir_fd and os.link it."""
    dir_fd = _open_pinned_output_dir(output_dir)
    tmp_name = f".{filename}.tmp.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = payload.encode("utf-8")
    try:
        fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: "
                f"{output_dir / filename}"
            ) from exc
        _fsync_dir_fd(dir_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name, dir_fd=dir_fd)
        os.close(dir_fd)


def main(argv: Sequence[str] | None = None) -> None:
    """Run PyTorch CPU experiments and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args(argv)
    output_dir = _parse_output_dir(args.output_dir)
    out_file = _validate_output_target(output_dir)

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "exercise1": run_exercise1_suite(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_new_file(output_dir, _RESULTS_FILENAME, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
