"""Export fresh native CPU evidence without overwriting existing results."""

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import Schedule, noam_rate
from runtime_demo import (
    amp_demo,
    clock_demo,
    native_curve,
    order_demo,
    resume_demo,
    zero_lr_demo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as stream:
        report = {
            "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_git_version": torch.version.git_version,
                "cuda_available": torch.cuda.is_available(),
            },
            "schedule_config": asdict(Schedule()),
            "native_curve": native_curve(),
            "order": order_demo(),
            "clocks": clock_demo(),
            "amp_correct": amp_demo(),
            "amp_attempt_clock": amp_demo(True),
            "zero_lr": zero_lr_demo(),
            "resume": resume_demo(),
            "original_transformer_equation": {
                str(step): noam_rate(step) for step in (1, 2000, 4000, 8000)
            },
        }
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("Saved results.json from actual CPU experiments.")


if __name__ == "__main__":
    main()
