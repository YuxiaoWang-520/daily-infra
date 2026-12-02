"""Student stubs. Contracts and acceptance cases are in code/README.md."""

from collections.abc import Sequence


def exercise_one(
    completed: int,
    warmup: int,
    total: int,
    peak_lr: float,
    start_factor: float,
    min_lr: float,
) -> float:
    """Evaluate the explicitly indexed, clamped warmup-and-cosine schedule."""
    raise NotImplementedError("Implement the piecewise formula and its boundaries")


def exercise_two(
    windows: Sequence[tuple[Sequence[int], bool]], clock: str
) -> list[int]:
    """Return selected progress after each window; do not infer updates from returns."""
    raise NotImplementedError("Track actual optimizer events and valid-token counts")
