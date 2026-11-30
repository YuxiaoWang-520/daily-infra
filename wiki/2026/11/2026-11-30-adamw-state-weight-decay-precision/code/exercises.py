"""Exercise starters with complete contracts and intentional missing implementations."""

from collections.abc import Sequence
from typing import Any

from answers import AdamState, Update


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
    """Exercise 1: bias-corrected scalar AdamW, or coupled Adam+L2.

    None preserves parameter and state; zero is an actual gradient.
    Update m and v with the effective gradient, keep epsilon outside sqrt,
    and apply decay separately only in the decoupled path. Reject invalid
    inputs and nonfinite intermediates. Full output fields are in README.md.
    """
    raise NotImplementedError("Exercise 1: scalar state and decay semantics")


def torch_trace(
    gradients: Sequence[float | None],
    *,
    optimizer_kind: str = "adamw",
    restore_after: int | None = None,
    restore_optimizer: bool = True,
) -> dict[str, Any]:
    """Exercise 2: actual float64 CPU optimizer with public-state reload.

    Initialize parameter [1], lr=.1, betas=(.9,.999), eps=1e-8, weight_decay=.1.
    Set foreach=False and fused=False. None leaves .grad absent; a numerical
    input creates that gradient. Record parameter, m, v and the parameter's
    own step counter. At the chosen boundary restore the parameter and
    optionally optimizer.state_dict; compare full restore to weights-only.
    """
    raise NotImplementedError("Exercise 2: real optimizer state and restoration")


def state_budget(
    numel: int,
    *,
    parameter_element_bytes: int = 4,
    gradient_element_bytes: int = 4,
    moment_element_bytes: int = 4,
    master_element_bytes: int = 0,
    amsgrad: bool = False,
) -> dict[str, int]:
    """Exercise 2 extension: count parameter, gradient and state logical bytes.

    Include two moment buffers and optional max-second-moment/master buffers.
    Exclude scalar step tensors, activations, workspace and allocator overhead.
    """
    raise NotImplementedError("Exercise 2: distinguish memory-accounting policies")
