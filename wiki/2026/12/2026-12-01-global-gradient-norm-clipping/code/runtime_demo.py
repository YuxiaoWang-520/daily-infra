"""Deterministic native CPU experiments, without claiming GPU/FSDP coverage."""

import math

import torch


def _parameter(values: list[float]) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor(values, dtype=torch.float64, device="cpu"))


def native_clip(
    vectors: list[list[float]], max_norm: float, *, foreach: bool = False
) -> dict[str, object]:
    """Clip dense CPU gradients and report the returned pre-clipping norm."""
    parameters = [_parameter([0.0] * len(row)) for row in vectors]
    for parameter, row in zip(parameters, vectors, strict=True):
        parameter.grad = torch.tensor(row, dtype=torch.float64, device="cpu")
    before = torch.nn.utils.clip_grad_norm_(
        parameters, max_norm, error_if_nonfinite=True, foreach=foreach
    )
    gradients = [p.grad.tolist() for p in parameters if p.grad is not None]
    return {
        "returned_pre_norm": before.item(),
        "gradients": gradients,
        "post_norm": math.hypot(*(x for row in gradients for x in row)),
    }


def accumulation_demo() -> dict[str, object]:
    """Compare clipping once with mutating the partial accumulated gradient."""
    results: dict[str, object] = {}
    for mode in ("clip_once", "clip_partial_each_backward"):
        parameter = _parameter([0.0, 0.0])
        for row in ([3.0, 0.0], [0.0, 4.0]):
            (parameter * torch.tensor(row, device="cpu")).sum().backward()
            if mode == "clip_partial_each_backward":
                torch.nn.utils.clip_grad_norm_([parameter], 1.0, foreach=False)
        if mode == "clip_once":
            torch.nn.utils.clip_grad_norm_([parameter], 1.0, foreach=False)
        results[mode] = parameter.grad.tolist()
    return results


def amp_order_demo() -> dict[str, object]:
    """Real CPU GradScaler API experiment; no CUDA/FP16 claim."""
    results: dict[str, object] = {}
    for mode in ("unscale_then_clip", "clip_then_unscale"):
        parameter = _parameter([0.0, 0.0])
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
        loss = (parameter * torch.tensor([3.0, 4.0], device="cpu")).sum()
        scaler.scale(loss).backward()
        if mode == "clip_then_unscale":
            torch.nn.utils.clip_grad_norm_([parameter], 1.0, foreach=False)
        scaler.unscale_(optimizer)
        if mode == "unscale_then_clip":
            torch.nn.utils.clip_grad_norm_([parameter], 1.0, foreach=False)
        results[mode] = parameter.grad.tolist()
    return {"scale": 8.0, "gradients": results}


def optimizer_bound_demo() -> dict[str, object]:
    """A gradient bound is an SGD bound, but not an AdamW update bound."""
    results: dict[str, object] = {"max_norm": 0.1, "lr": 0.1}
    for name, optimizer_type in (
        ("sgd", torch.optim.SGD),
        ("adamw", torch.optim.AdamW),
    ):
        parameter = _parameter([1.0, 1.0])
        before = parameter.detach().clone()
        optimizer = optimizer_type([parameter], lr=0.1, weight_decay=0.0)
        parameter.grad = torch.tensor([3.0, 4.0], dtype=torch.float64, device="cpu")
        pre_norm = torch.nn.utils.clip_grad_norm_([parameter], 0.1, foreach=False)
        clipped = parameter.grad.tolist()
        optimizer.step()
        delta = (before - parameter.detach()).tolist()
        results[name] = {
            "returned_pre_norm": pre_norm.item(),
            "clipped_gradient": clipped,
            "parameter_delta": delta,
            "update_norm": math.hypot(*delta),
        }
    return results


def nonfinite_demo() -> dict[str, object]:
    """Store intentional nonfinite outputs as strings for strict JSON."""
    results: dict[str, object] = {}
    for flag in (True, False):
        parameter = _parameter([0.0, 0.0])
        parameter.grad = torch.tensor(
            [math.inf, 1.0], dtype=torch.float64, device="cpu"
        )
        error_type = None
        returned = None
        try:
            returned = torch.nn.utils.clip_grad_norm_(
                [parameter], 1.0, error_if_nonfinite=flag, foreach=False
            ).item()
        except RuntimeError as error:
            error_type = type(error).__name__

        def safe(value: float) -> float | str:
            return value if math.isfinite(value) else str(value)

        results[str(flag).lower()] = {
            "error_type": error_type,
            "returned_pre_norm": None if returned is None else safe(returned),
            "gradients": [safe(x) for x in parameter.grad.tolist()],
        }
    return results


def cpu_results() -> dict[str, object]:
    """Run only dense, single-process native CPU experiments."""
    return {
        "full_gradient": native_clip([[3.0, 4.0]], 1.0),
        "split_parameter_tensors": native_clip([[3.0], [4.0]], 1.0),
        "accumulation": accumulation_demo(),
        "amp_order": amp_order_demo(),
        "optimizer_bound": optimizer_bound_demo(),
        "nonfinite": nonfinite_demo(),
    }
