"""Export fresh CPU verification results for Section 10.03 without overwriting."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import sys
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import torch

from answers import run_exercise1_suite, run_exercise2_suite
from exercises import Exercise1SuiteReport, Exercise2SuiteReport

_DARWIN_SYSTEM_ROOT_SYMLINKS = frozenset({Path("/var"), Path("/tmp"), Path("/etc")})


class EnvironmentReport(TypedDict):
    """Runtime environment metadata written into results.json."""

    python: str
    torch: str
    platform: str
    device: str


class FullVerificationReport(TypedDict):
    """Top-level schema serialized to results.json."""

    at: str
    environment: EnvironmentReport
    exercise1: Exercise1SuiteReport
    exercise2: Exercise2SuiteReport


def _check_no_symlink_ancestors(output_dir: Path) -> None:
    """Reject symlinked parent directories while permitting macOS root system links."""
    for parent in output_dir.parents:
        if sys.platform == "darwin" and parent in _DARWIN_SYSTEM_ROOT_SYMLINKS:
            continue
        if parent.is_symlink():
            raise SystemExit(
                f"Error: output parent directory must not be a symlink: {parent}"
            )


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast on traversal, symlinks, non-dir target, or existing results.json."""
    if ".." in output_dir.parts:
        raise SystemExit(
            f"Error: output directory must not contain '..' components: {output_dir}"
        )
    if output_dir.is_symlink():
        raise SystemExit(f"Error: output directory must not be a symlink: {output_dir}")
    _check_no_symlink_ancestors(output_dir)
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


def _atomic_exclusive_publish(output_dir: Path, out_file: Path, payload: str) -> None:
    """Write+flush+fsync to an exclusive sibling temp file and link atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise SystemExit(f"Error: unsafe output directory after mkdir: {output_dir}")

    tmp_path = output_dir / f".results.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd: int | None = None
    created_tmp = False
    try:
        fd = os.open(tmp_path, flags, 0o644)
        created_tmp = True
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = None
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_path, out_file)
    except FileExistsError as exc:
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        ) from exc
    except OSError as exc:
        raise SystemExit(f"Error: failed writing {out_file}: {exc}") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if created_tmp:
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Parse CLI args, run experiments in memory, and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    out_file = _validate_output_target(output_dir)

    report: FullVerificationReport = {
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
    # Compute and serialize JSON strictly in memory before touching the filesystem.
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_exclusive_publish(output_dir, out_file, payload)
    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
