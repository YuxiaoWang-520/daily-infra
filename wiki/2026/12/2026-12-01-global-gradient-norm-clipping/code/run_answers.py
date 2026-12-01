"""Export one real experiment report; refuse to overwrite an existing report."""

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import accumulate, clip_l2, ownership_norm
from distributed_demo import run_distributed
from runtime_demo import cpu_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Reserve the final path before launching workers or doing other work.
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
            "analytic": {
                "full": asdict(clip_l2([[3, 4]], 1)),
                "disjoint_shards": asdict(clip_l2([[3], [4]], 1)),
                "accumulated": accumulate([[3, 0], [0, 4]], [1, 1]),
                "mixed_ownership_norm": ownership_norm([[3], [4]], [12]),
            },
            "cpu": cpu_results(),
            "distributed": run_distributed(),
        }
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("Saved results.json; inspect distributed.status for actual coverage.")


if __name__ == "__main__":
    main()
