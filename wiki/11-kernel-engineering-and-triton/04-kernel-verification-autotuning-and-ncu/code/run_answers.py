"""Export fresh CPU experiment results for Section 11.04 atomically without clobber."""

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


def _reject_parent_traversal_and_symlinks(path: Path) -> None:
    """Reject '..' segments and symlinks along the path and its existing ancestors."""
    if ".." in path.parts:
        raise SystemExit(f"Error: parent traversal '..' is not allowed: {path}")
    current = Path(path.anchor) if path.is_absolute() else Path(".")
    for part in path.parts:
        if part == path.anchor:
            continue
        current = current / part
        if current.is_symlink():
            raise SystemExit(f"Error: symlink component is not allowed: {current}")


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir is unsafe or results.json already exists."""
    _reject_parent_traversal_and_symlinks(output_dir)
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


def _write_all_and_fsync(fd: int, data: bytes) -> None:
    """Write full buffer to file descriptor and flush to storage."""
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])
    os.fsync(fd)


def _atomic_write_new_file(out_file: Path, payload: str) -> None:
    """Validate target before mkdir, pin parent dir_fd, and atomically publish file."""
    _reject_parent_traversal_and_symlinks(out_file)
    parent = out_file.parent
    if parent.exists() and not parent.is_dir():
        raise SystemExit(f"Error: output parent is not a directory: {parent}")
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )

    parent.mkdir(parents=True, exist_ok=True)
    _reject_parent_traversal_and_symlinks(out_file)

    dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    dir_fd = os.open(parent, dir_flags)
    tmp_name = f".{out_file.name}.tmp.{secrets.token_hex(8)}"
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = payload.encode("utf-8")
    tmp_created = False

    try:
        fd = os.open(tmp_name, file_flags, 0o600, dir_fd=dir_fd)
        tmp_created = True
        try:
            _write_all_and_fsync(fd, data)
        finally:
            os.close(fd)
        try:
            os.link(tmp_name, out_file.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise SystemExit(
                f"Error: refusing to overwrite existing output file: {out_file}"
            ) from exc
        os.fsync(dir_fd)
    finally:
        if tmp_created:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        os.close(dir_fd)


def main(argv: list[str] | None = None) -> None:
    """Run stdlib CPU experiments and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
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
    _atomic_write_new_file(out_file, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
