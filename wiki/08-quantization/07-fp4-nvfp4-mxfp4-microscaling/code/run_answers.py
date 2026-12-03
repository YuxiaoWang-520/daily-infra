"""CLI runner exporting Section 08.07 CPU experiment results to JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from answers import run_all_experiments


def main() -> None:
    """Parse CLI arguments, execute CPU experiments, and write results.json."""
    parser = argparse.ArgumentParser(
        description="Run Section 08.07 FP4 microscaling experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where results.json will be written.",
    )
    args = parser.parse_args()
    payload = run_all_experiments()
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "results.json"
    out_file.write_text(serialized, encoding="utf-8")
    print(f"Wrote experiment summary to {out_file}")


if __name__ == "__main__":
    main()
