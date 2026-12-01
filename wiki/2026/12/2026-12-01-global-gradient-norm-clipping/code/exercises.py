"""Student entry points. See code/README.md for contracts and acceptance cases."""

from collections.abc import Iterable, Sequence


def exercise_one(
    vectors: Iterable[Iterable[float]], max_norm: float
) -> tuple[float, float, tuple[tuple[float, ...], ...]]:
    """Return ideal pre-norm, shared coefficient, and clipped coordinates."""
    raise NotImplementedError("Implement global L2 clipping without torch")


def exercise_two(
    microgradients: Sequence[Sequence[float]],
    weights: Sequence[float],
    shards: Iterable[Iterable[float]],
    replicated: Iterable[float],
) -> tuple[tuple[float, ...], float]:
    """Return weighted accumulated gradient and ownership-aware global norm."""
    raise NotImplementedError("Implement accumulation and unique ownership accounting")
