"""Finite scalar Adam/AdamW reference and explicit training-state accounting."""

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class AdamState:
    step: int = 0
    m: float = 0.0
    v: float = 0.0


@dataclass(frozen=True)
class Update:
    parameter: float
    state: AdamState
    applied: bool
    gradient_used: float | None
    m_hat: float | None
    v_hat: float | None
    decay_delta: float
    adaptive_delta: float


def finite(value: Real, name: str, *, minimum: float | None = None) -> float:
    """Reject bool, non-real inputs and values outside finite float range."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, excluding bool")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} is outside finite float range") from error
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{name} must be finite and satisfy its lower bound")
    return number


def integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, excluding bool")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def adam_step(
    parameter: float,
    gradient: float | None,
    state: AdamState,
    *,
    lr: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    decoupled: bool = True,
) -> Update:
    """One finite scalar update, no AMSGrad/maximize/fused/complex support.

    None is an absent gradient, so the parameter and its state stay unchanged.
    epsilon is outside sqrt. The reference rejects nonfinite intermediates.
    """
    parameter = finite(parameter, "parameter")
    if not isinstance(state, AdamState):
        raise TypeError("state must be AdamState")
    step = integer(state.step, "state.step")
    old_m = finite(state.m, "state.m")
    old_v = finite(state.v, "state.v", minimum=0)
    lr = finite(lr, "lr", minimum=0)
    weight_decay = finite(weight_decay, "weight_decay", minimum=0)
    eps = finite(eps, "eps")
    if eps <= 0:
        raise ValueError("eps must be positive in this reference")
    if len(betas) != 2:
        raise ValueError("betas must have length 2")
    beta1, beta2 = (finite(x, "beta", minimum=0) for x in betas)
    if beta1 >= 1 or beta2 >= 1:
        raise ValueError("betas must be less than 1")
    if type(decoupled) is not bool:
        raise TypeError("decoupled must be bool")
    if gradient is None:
        return Update(parameter, state, False, None, None, None, 0.0, 0.0)
    gradient = finite(gradient, "gradient")
    used = finite(
        gradient if decoupled else gradient + weight_decay * parameter,
        "adjusted gradient",
    )
    step += 1
    m = finite(beta1 * old_m + (1 - beta1) * used, "first moment")
    v = finite(beta2 * old_v + (1 - beta2) * used * used, "second moment", minimum=0)
    m_hat = finite(m / (1 - beta1**step), "corrected first moment")
    v_hat = finite(v / (1 - beta2**step), "corrected second moment", minimum=0)
    decay_delta = finite(
        lr * weight_decay * parameter if decoupled else 0, "decay delta"
    )
    adaptive_delta = finite(lr * m_hat / (math.sqrt(v_hat) + eps), "adaptive delta")
    updated = finite(parameter - decay_delta - adaptive_delta, "updated parameter")
    return Update(
        updated,
        AdamState(step, m, v),
        True,
        used,
        m_hat,
        v_hat,
        decay_delta,
        adaptive_delta,
    )


def state_budget(
    numel: int,
    *,
    parameter_element_bytes: int = 4,
    gradient_element_bytes: int = 4,
    moment_element_bytes: int = 4,
    master_element_bytes: int = 0,
    amsgrad: bool = False,
) -> dict[str, int]:
    """Logical bytes, excluding scalar steps, activations, workspace and allocator."""
    numel = integer(numel, "numel")
    parameter_element_bytes = integer(
        parameter_element_bytes, "parameter bytes", minimum=1
    )
    gradient_element_bytes = integer(
        gradient_element_bytes, "gradient bytes", minimum=1
    )
    moment_element_bytes = integer(moment_element_bytes, "moment bytes", minimum=1)
    master_element_bytes = integer(master_element_bytes, "master bytes")
    if type(amsgrad) is not bool:
        raise TypeError("amsgrad must be bool")
    components = {
        "parameter_bytes": numel * parameter_element_bytes,
        "gradient_bytes": numel * gradient_element_bytes,
        "first_moment_bytes": numel * moment_element_bytes,
        "second_moment_bytes": numel * moment_element_bytes,
        "max_second_moment_bytes": numel * moment_element_bytes if amsgrad else 0,
        "master_bytes": numel * master_element_bytes,
    }
    return {**components, "total_bytes": sum(components.values())}
