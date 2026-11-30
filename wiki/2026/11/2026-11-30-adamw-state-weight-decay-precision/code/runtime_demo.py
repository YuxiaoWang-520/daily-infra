"""Actual CPU optimizers, public state_dict reload and synthetic precision probes."""

import copy
import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from answers import finite, integer


def _optimizer(parameter: nn.Parameter, kind: str = "adamw") -> torch.optim.Optimizer:
    constructors = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}
    if kind not in constructors:
        raise ValueError("optimizer_kind must be adamw or adam")
    return constructors[kind](
        [parameter], lr=0.1, weight_decay=0.1, foreach=False, fused=False
    )


def _record(
    parameter: nn.Parameter, optimizer: torch.optim.Optimizer, gradient: float | None
) -> dict[str, Any]:
    state = optimizer.state.get(parameter, {})
    return {
        "gradient": gradient,
        "parameter": parameter.item(),
        "step": int(state["step"].item()) if state else 0,
        "m": state["exp_avg"].item() if state else None,
        "v": state["exp_avg_sq"].item() if state else None,
        "state_tensors": len(state),
    }


def torch_trace(
    gradients: Sequence[float | None],
    *,
    optimizer_kind: str = "adamw",
    restore_after: int | None = None,
    restore_optimizer: bool = True,
) -> dict[str, Any]:
    """Fixed float64 CPU reference; None means absent gradient, not a scaler skip."""
    gradients = [None if g is None else finite(g, "gradient") for g in gradients]
    if restore_after is not None:
        integer(restore_after, "restore_after")
        if restore_after > len(gradients):
            raise ValueError("restore_after must be a valid completed boundary")
    if type(restore_optimizer) is not bool:
        raise TypeError("restore_optimizer must be bool")
    parameter = nn.Parameter(torch.tensor([1.0], dtype=torch.float64, device="cpu"))
    optimizer = _optimizer(parameter, optimizer_kind)
    records = []

    def reload_state() -> None:
        nonlocal parameter, optimizer
        snapshot = copy.deepcopy(
            {
                "parameter": parameter.detach().clone(),
                "optimizer": optimizer.state_dict(),
            }
        )
        parameter = nn.Parameter(snapshot["parameter"].clone())
        optimizer = _optimizer(parameter, optimizer_kind)
        if restore_optimizer:
            optimizer.load_state_dict(snapshot["optimizer"])

    if restore_after == 0:
        reload_state()
    for cursor, gradient in enumerate(gradients, 1):
        optimizer.zero_grad(set_to_none=True)
        if gradient is not None:
            parameter.grad = torch.full_like(parameter, gradient)
        optimizer.step()
        records.append(_record(parameter, optimizer, gradient))
        optimizer.zero_grad(set_to_none=True)
        if cursor == restore_after:
            reload_state()
    return {
        "records": records,
        "device": str(parameter.device),
        "parameter_dtype": str(parameter.dtype),
        "optimizer": optimizer_kind,
        "foreach": False,
        "fused": False,
    }


def _tensor_info(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "numel": tensor.numel(),
        "element_bytes": tensor.element_size(),
        "nbytes": tensor.numel() * tensor.element_size(),
    }


def state_inventory(dtype: str, *, amsgrad: bool = False) -> dict[str, Any]:
    """Count actual tensor payload bytes for eight explicitly CPU parameters."""
    dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    if dtype not in dtypes:
        raise ValueError("dtype must be float32 or bfloat16")
    if type(amsgrad) is not bool:
        raise TypeError("amsgrad must be bool")
    parameter = nn.Parameter(torch.ones(8, dtype=dtypes[dtype], device="cpu"))
    optimizer = torch.optim.AdamW(
        [parameter], amsgrad=amsgrad, foreach=False, fused=False
    )
    before = len(optimizer.state)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    state = {
        key: _tensor_info(value) for key, value in optimizer.state[parameter].items()
    }
    param_info, grad_info = _tensor_info(parameter), _tensor_info(parameter.grad)
    return {
        "parameter": param_info,
        "gradient": grad_info,
        "state": state,
        "state_before_first_step": before,
        "logical_bytes_including_step": param_info["nbytes"]
        + grad_info["nbytes"]
        + sum(x["nbytes"] for x in state.values()),
        "scope": "Logical CPU tensor payload, not allocator or peak GPU memory",
    }


def precision_probe(*, steps: int = 100) -> dict[str, Any]:
    """Isolate parameter rounding using constant gradients and betas=(0,0).

    The explicit master recipe copies a BF16 unit gradient into a FP32 parameter,
    applies its update, then copies back to a BF16 compute representation.
    There is no real forward/backward model, autocast or GPU measurement here.
    """
    steps = integer(steps, "steps", minimum=1)
    direct = nn.Parameter(torch.ones(1, dtype=torch.bfloat16, device="cpu"))
    reference = nn.Parameter(torch.ones(1, dtype=torch.float32, device="cpu"))
    master = nn.Parameter(torch.ones(1, dtype=torch.float32, device="cpu"))
    compute_copy = torch.ones(1, dtype=torch.bfloat16, device="cpu")
    parameters = (direct, reference, master)
    optimizers = [
        torch.optim.AdamW(
            [p],
            lr=1e-4,
            betas=(0.0, 0.0),
            eps=1e-8,
            weight_decay=0,
            foreach=False,
            fused=False,
        )
        for p in parameters
    ]
    first_values = None
    for cursor in range(steps):
        for parameter, optimizer in zip(parameters, optimizers, strict=True):
            parameter.grad = (
                torch.ones_like(compute_copy).to(torch.float32)
                if parameter is master
                else torch.ones_like(parameter)
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            compute_copy.copy_(master)
        if cursor == 0:
            first_values = [p.item() for p in parameters]
    return {
        "steps": steps,
        "lr": 1e-4,
        "betas": [0, 0],
        "weight_decay": 0,
        "direct_bf16": direct.item(),
        "fp32_parameter": reference.item(),
        "master_fp32": master.item(),
        "master_bf16_copy": compute_copy.item(),
        "after_first_update": first_values,
        "direct_moment_dtype": str(optimizers[0].state[direct]["exp_avg"].dtype),
        "master_moment_dtype": str(optimizers[2].state[master]["exp_avg"].dtype),
        "scope": "Synthetic constant gradients; isolated parameter-update rounding",
    }


def decay_schedule_probe() -> dict[str, Any]:
    parameter = nn.Parameter(torch.ones(1, dtype=torch.float64, device="cpu"))
    optimizer = torch.optim.AdamW(
        [parameter],
        lr=0.1,
        weight_decay=0.1,
        betas=(0.0, 0.0),
        foreach=False,
        fused=False,
    )
    rates = [0.1, 0.05, 0.0]
    for rate in rates:
        optimizer.param_groups[0]["lr"] = rate
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
    return {
        "learning_rates": rates,
        "weight_decay": 0.1,
        "actual": parameter.item(),
        "product_formula": math.prod(1 - rate * 0.1 for rate in rates),
        "parameter_steps": int(optimizer.state[parameter]["step"].item()),
    }


def zero_grad_probe() -> dict[str, Any]:
    parameter = nn.Parameter(torch.ones(1, dtype=torch.float64, device="cpu"))
    optimizer = _optimizer(parameter)
    optimizer.zero_grad(set_to_none=False)
    missing_stays_missing = parameter.grad is None
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    first = parameter.item()
    steps = [int(optimizer.state[parameter]["step"].item())]
    optimizer.zero_grad(set_to_none=False)
    optimizer.step()
    second = parameter.item()
    steps.append(int(optimizer.state[parameter]["step"].item()))
    optimizer.zero_grad(set_to_none=True)
    optimizer.step()
    third = parameter.item()
    steps.append(int(optimizer.state[parameter]["step"].item()))
    return {
        "none_stays_none_after_zero_grad_false": missing_stays_missing,
        "zero_gradient_step_changes_parameter": second != first,
        "none_gradient_step_preserves_parameter": third == second,
        "parameter_steps": steps,
        "parameters": [first, second, third],
    }
