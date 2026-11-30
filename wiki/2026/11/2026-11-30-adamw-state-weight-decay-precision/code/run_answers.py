"""Export actual CPU traces and arithmetic memory models as strict JSON."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import torch

from answers import AdamState, adam_step, state_budget
from runtime_demo import (
    decay_schedule_probe,
    precision_probe,
    state_inventory,
    torch_trace,
    zero_grad_probe,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    gradients = [1, 0, None, -0.5, 0.2]
    baseline = torch_trace(gradients)
    restored = torch_trace(gradients, restore_after=2)
    weights_only = torch_trace(gradients, restore_after=2, restore_optimizer=False)
    profiles = {
        "fp32_parameter_gradient_moments": state_budget(1_000_000_000),
        "fp32_with_amsgrad": state_budget(1_000_000_000, amsgrad=True),
        "all_bf16_arithmetic_only": state_budget(
            1_000_000_000,
            parameter_element_bytes=2,
            gradient_element_bytes=2,
            moment_element_bytes=2,
        ),
        "bf16_copy_with_fp32_master_gradient_and_moments": state_budget(
            1_000_000_000,
            parameter_element_bytes=2,
            gradient_element_bytes=4,
            master_element_bytes=4,
        ),
    }
    budgets = {
        name: {
            **values,
            "GB": values["total_bytes"] / 1e9,
            "GiB": values["total_bytes"] / 2**30,
        }
        for name, values in profiles.items()
    }
    payload = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_build_commit": torch.version.git_version,
            "platform": platform.system(),
            "machine": platform.machine(),
            "cuda_available": torch.cuda.is_available(),
        },
        "scope": {
            "device": "cpu",
            "trace_dtype": "float64",
            "implementation": "ordinary Adam/AdamW, foreach=False, fused=False",
            "precision": "constant synthetic gradients and explicit master recipe",
            "memory": "logical tensor payload or arithmetic model, not allocator peak",
            "gpu_or_convergence_measured": False,
            "resume": "in-memory public state_dict reload",
        },
        "first_step": asdict(adam_step(1, 2, AdamState())),
        "zero_gradient_comparison": {
            "adamw": asdict(adam_step(1, 0, AdamState())),
            "adam_l2": asdict(adam_step(1, 0, AdamState(), decoupled=False)),
        },
        "adamw_trace": baseline,
        "adam_l2_trace": torch_trace(gradients, optimizer_kind="adam"),
        "restore_all_records_equal": restored == baseline,
        "weights_only_final_parameter": weights_only["records"][-1]["parameter"],
        "weights_only_final_step": weights_only["records"][-1]["step"],
        "state_inventory": {
            "fp32": state_inventory("float32"),
            "bf16": state_inventory("bfloat16"),
            "fp32_amsgrad": state_inventory("float32", amsgrad=True),
        },
        "precision": precision_probe(),
        "learning_rate_and_decay": decay_schedule_probe(),
        "zero_grad": zero_grad_probe(),
        "memory_models": budgets,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as result_file:
        result_file.write(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
