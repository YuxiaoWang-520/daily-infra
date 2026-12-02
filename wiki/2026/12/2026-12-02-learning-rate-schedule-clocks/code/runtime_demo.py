"""Native CPU scheduler order, AMP skip, and trusted checkpoint experiments."""

import hashlib
import io
import warnings
from dataclasses import asdict
from typing import Any

import torch

from answers import Counters, Schedule


def _make(
    plan: Schedule, momentum: float = 0.0
) -> tuple[torch.nn.Parameter, torch.optim.SGD, torch.optim.lr_scheduler.LambdaLR]:
    parameter = torch.nn.Parameter(
        torch.tensor([1.0], dtype=torch.float64, device="cpu")
    )
    optimizer = torch.optim.SGD(
        [parameter], lr=plan.peak_lr, momentum=momentum, foreach=False, fused=False
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda completed: plan.lr_at(completed) / plan.peak_lr
    )
    return parameter, optimizer, scheduler


def order_demo() -> dict[str, Any]:
    """Observe constructor initialization and the skipped first learning rate."""
    result = {}
    for mode in ("optimizer_then_scheduler", "scheduler_then_optimizer"):
        parameter, optimizer, scheduler = _make(Schedule())
        initial = float(optimizer.param_groups[0]["lr"])
        initial_epoch = scheduler.last_epoch
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parameter.grad = torch.ones_like(parameter)
            if mode == "scheduler_then_optimizer":
                scheduler.step()
            used = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if mode == "optimizer_then_scheduler":
                scheduler.step()
        result[mode] = {
            "constructor_last_epoch": initial_epoch,
            "constructor_lr": initial,
            "lr_used": used,
            "parameter_after": parameter.item(),
            "next_lr": float(optimizer.param_groups[0]["lr"]),
            "warnings": [str(w.message) for w in caught],
        }
    return result


def native_curve() -> list[dict[str, float | int]]:
    """Our explicit clamped curve implemented through LambdaLR, not built-in cosine."""
    parameter, optimizer, scheduler = _make(Schedule())
    rows = []
    for _ in range(8):
        rows.append(
            {
                "completed": scheduler.last_epoch,
                "lr_available": float(optimizer.param_groups[0]["lr"]),
            }
        )
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        scheduler.step()
    return rows


def clock_demo() -> list[dict[str, Any]]:
    """Synthetic global valid-token accounting; not a distributed token measurement."""
    state = Counters()
    plans = {
        "updates": Schedule(),
        "seen_tokens": Schedule(warmup=8, total=24),
        "updated_tokens": Schedule(warmup=8, total=24),
    }
    rows = []
    events = (([2, 2], True), ([4, 4], False), ([1, 3], True), ([2, 6], True))
    for tokens, ran in events:
        before = {key: plan.lr_at(state.position(key)) for key, plan in plans.items()}
        state = state.after_window(tokens, ran)
        rows.append(
            {
                "micro_tokens": tokens,
                "optimizer_ran": ran,
                "lr_available_before_attempt": before,
                "lr_used_if_update": before if ran else None,
                "counters_after": asdict(state),
                "lr_available_after": {
                    key: plan.lr_at(state.position(key)) for key, plan in plans.items()
                },
            }
        )
    return rows


def amp_demo(advance_on_attempt: bool = False) -> dict[str, Any]:
    """One ordinary non-fused SGD and CPU GradScaler; hooks observe actual calls."""
    plan = Schedule()
    parameter, optimizer, scheduler = _make(plan)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=2)
    calls = 0

    def on_step(
        opt: torch.optim.Optimizer, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> None:
        nonlocal calls
        calls += 1

    handle = optimizer.register_step_post_hook(on_step)
    state = Counters()
    rows = []
    try:
        for index, tokens in enumerate(([2, 2], [4, 4], [1, 3], [2, 6])):
            optimizer.zero_grad(set_to_none=True)
            scale = scaler.get_scale()
            for _ in tokens:
                multiplier = float("inf") if index == 1 else 0.5
                scaler.scale((parameter * multiplier).sum()).backward()
            lr = float(optimizer.param_groups[0]["lr"])
            before_parameter = parameter.item()
            before_calls = calls
            before_epoch = scheduler.last_epoch
            returned = scaler.step(optimizer)
            ran = calls > before_calls
            scaler.update()
            state = state.after_window(tokens, ran)
            if ran or advance_on_attempt:
                scheduler.step()
            rows.append(
                {
                    "window": index + 1,
                    "overflow_injected": index == 1,
                    "optimizer_ran": ran,
                    "step_return_is_none": returned is None,
                    "lr_available_before_attempt": lr,
                    "lr_used_by_optimizer": lr if ran else None,
                    "parameter_before": before_parameter,
                    "parameter_after": parameter.item(),
                    "scheduler_before": before_epoch,
                    "scheduler_after": scheduler.last_epoch,
                    "scale_before": scale,
                    "scale_after": scaler.get_scale(),
                    "counters_after": asdict(state),
                }
            )
    finally:
        handle.remove()
    return {
        "advance_policy": "every_attempt" if advance_on_attempt else "optimizer_call",
        "scope": "ordinary non-fused SGD, one optimizer, CPU GradScaler",
        "rows": rows,
        "optimizer_calls": calls,
        "scheduler_last_epoch": scheduler.last_epoch,
    }


def zero_lr_demo() -> dict[str, Any]:
    """A real optimizer call can occur without moving a parameter."""
    parameter, optimizer, scheduler = _make(Schedule(start_factor=0.0))
    calls = []
    handle = optimizer.register_step_post_hook(lambda *args: calls.append(1))
    try:
        parameter.grad = torch.ones_like(parameter)
        before = parameter.item()
        used = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        return {
            "lr_used": used,
            "parameter_unchanged": parameter.item() == before,
            "optimizer_calls": len(calls),
            "scheduler_last_epoch": scheduler.last_epoch,
        }
    finally:
        handle.remove()


def _update(
    parameter: torch.nn.Parameter,
    optimizer: torch.optim.SGD,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    gradient: float,
) -> dict[str, float | int]:
    parameter.grad = torch.full_like(parameter, gradient)
    lr = float(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step()
    return {
        "lr_used": lr,
        "parameter": parameter.item(),
        "momentum": optimizer.state[parameter]["momentum_buffer"].item(),
        "completed_after": scheduler.last_epoch,
    }


def resume_demo() -> dict[str, Any]:
    """Trusted in-memory torch.save/load round trip; no external pickle inputs."""
    plan = Schedule()
    parameter, optimizer, scheduler = _make(plan, momentum=0.9)
    prefix = [_update(parameter, optimizer, scheduler, g) for g in (1.0, 2.0)]
    state = Counters().after_window([4], True).after_window([4], True)
    snapshot = {
        "parameter": parameter.detach().clone(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "schedule_config": asdict(plan),
        "counters": asdict(state),
    }
    buffer = io.BytesIO()
    torch.save(snapshot, buffer)
    serialized = buffer.getvalue()
    continuous = [_update(parameter, optimizer, scheduler, g) for g in (3.0, 4.0, 5.0)]

    def restore(wrong_order: bool) -> dict[str, Any]:
        saved = torch.load(
            io.BytesIO(serialized), weights_only=True, map_location="cpu"
        )
        restored_plan = Schedule(**saved["schedule_config"])
        restored_state = Counters(**saved["counters"])
        p = torch.nn.Parameter(saved["parameter"].clone())
        opt = torch.optim.SGD(
            [p], lr=restored_plan.peak_lr, momentum=0.9, foreach=False, fused=False
        )
        if wrong_order:
            opt.load_state_dict(saved["optimizer"])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda c: restored_plan.lr_at(c) / restored_plan.peak_lr
        )
        sched.load_state_dict(saved["scheduler"])
        if not wrong_order:
            opt.load_state_dict(saved["optimizer"])
        before = {
            "optimizer_lr": float(opt.param_groups[0]["lr"]),
            "scheduler_reported_lr": float(sched.get_last_lr()[0]),
            "scheduler_last_epoch": sched.last_epoch,
            "saved_counter_updates": restored_state.updates,
        }
        tail = []
        for gradient in (3.0, 4.0, 5.0):
            tail.append(_update(p, opt, sched, gradient))
            restored_state = restored_state.after_window([4], True)
        return {
            "before_next_update": before,
            "tail": tail,
            "counters": asdict(restored_state),
        }

    correct = restore(False)
    wrong = restore(True)
    return {
        "prefix": prefix,
        "continuous_tail": continuous,
        "correct_restore": correct,
        "wrong_restore": wrong,
        "correct_tail_exactly_equal": correct["tail"] == continuous,
        "lambda_function_state": snapshot["scheduler"]["lr_lambdas"],
        "serialized_bytes": len(serialized),
        "serialized_sha256": hashlib.sha256(serialized).hexdigest(),
        "scope": "fixed synthetic gradients; no RNG/data-loader/distributed restore",
    }
