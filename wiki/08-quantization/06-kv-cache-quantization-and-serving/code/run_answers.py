"""Export fresh native CPU experiment results for Section 08.06 without overwriting."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import (
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    evaluate_kv_quant_modes,
    run_exercise2_suite,
)


def _validate_output_target(output_dir: Path) -> Path:
    """Fail fast if output_dir is unsafe or results.json already exists."""
    if output_dir.is_symlink():
        raise SystemExit(f"Error: output directory must not be a symlink: {output_dir}")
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


def main() -> None:
    """Parse CLI arguments, run CPU experiments, and atomically write results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    out_file = _validate_output_target(output_dir)

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "fp8_e4m3fn_max": FP8_E4M3_MAX,
            "fp8_e5m2_max": FP8_E5M2_MAX,
        },
        "exercise1": evaluate_kv_quant_modes(),
        "exercise2": run_exercise2_suite(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with out_file.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise SystemExit(
            f"Error: refusing to overwrite existing output file: {out_file}"
        ) from exc

    print(f"Saved {out_file} from CPU experiments.")


if __name__ == "__main__":
    main()
