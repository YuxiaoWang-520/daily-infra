"""Export fresh native CPU experiment results for Section 10.01 without overwriting."""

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

import torch

from answers import run_exercise1_suite, run_exercise2_suite

_DARWIN_SYSTEM_ROOT_SYMLINKS = frozenset(
    Path("/", name) for name in ("var", "tmp", "etc")
)


def _is_allowed_system_symlink(candidate: Path) -> bool:
    """Allow macOS canonical root ancestor symlinks so tempfile paths work."""
    return sys.platform == "darwin" and candidate in _DARWIN_SYSTEM_ROOT_SYMLINKS


def _check_no_symlinks_in_hierarchy(output_dir: Path) -> None:
    """Reject '..' traversal and any user-controlled symlink along output_dir."""
    if ".." in output_dir.parts:
        raise SystemExit(f"Error: output directory must not contain '..': {output_dir}")

    for parent in reversed(output_dir.parents):
        if str(parent) in ("", ".", "/"):
            continue
        if parent.is_symlink() and not _is_allowed_system_symlink(parent):
            raise SystemExit(
                f"Error: output ancestor directory must not be a symlink: {parent}"
            )
    if output_dir.is_symlink():
        raise SystemExit(f"Error: output directory must not be a symlink: {output_dir}")


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir is unsafe or results.json already exists."""
    _check_no_symlinks_in_hierarchy(output_dir)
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


def _atomic_write_new_file(output_dir: Path, out_file: Path, payload: str) -> None:
    """Write payload to sibling temp file, fsync, and link without overwriting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _check_no_symlinks_in_hierarchy(output_dir)
    if out_file.exists() or out_file.is_symlink():
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        )

    tmp_name = f".results.json.tmp.{os.getpid()}.{secrets.token_hex(8)}"
    tmp_path = output_dir / tmp_name
    open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = payload.encode("utf-8")

    fd = os.open(tmp_path, open_flags, 0o644)
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        with stream:
            stream.write(data)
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

    # Best-effort directory fsync so the new directory entry is durable on crash.
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(output_dir, dir_flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def main() -> None:
    """Run CPU suites, serialize JSON in memory, and atomically write output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    out_file = _validate_output_target(output_dir)

    report = {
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
    _atomic_write_new_file(output_dir, out_file, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
