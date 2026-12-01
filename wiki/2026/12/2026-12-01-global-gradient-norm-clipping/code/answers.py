"""Finite, real-valued teaching model for logical gradient L2 clipping."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class ClipResult:
    total_norm: float
    coefficient: float
    gradients: tuple[tuple[float, ...], ...]


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} is outside the finite float range") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vectors(vectors: Iterable[Iterable[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(_finite(x, "gradient") for x in row) for row in vectors)


def l2_norm(vectors: Iterable[Iterable[float]]) -> float:
    """Norm of all supplied coordinates, counted once; reject overflow."""
    rows = _vectors(vectors)
    result = math.hypot(*(x for row in rows for x in row))
    if not math.isfinite(result):
        raise ValueError("gradient norm is outside the finite float range")
    return result


def clip_l2(vectors: Iterable[Iterable[float]], max_norm: float) -> ClipResult:
    """Clip one logical gradient vector; mathematical model without epsilon."""
    limit = _finite(max_norm, "max_norm")
    if limit < 0:
        raise ValueError("max_norm must be nonnegative")
    rows = _vectors(vectors)
    total = l2_norm(rows)
    coefficient = 1.0 if total <= limit else limit / total
    return ClipResult(
        total,
        coefficient,
        tuple(tuple(x * coefficient for x in row) for row in rows),
    )


def accumulate(
    microgradients: Sequence[Sequence[float]], weights: Sequence[float]
) -> tuple[float, ...]:
    """Combine equally shaped microgradients using supplied loss weights."""
    rows = _vectors(microgradients)
    scales = tuple(_finite(w, "weight") for w in weights)
    if not rows or len(rows) != len(scales):
        raise ValueError("provide one weight per microgradient, with at least one row")
    width = len(rows[0])
    if any(len(row) != width for row in rows) or any(w < 0 for w in scales):
        raise ValueError("microgradients need equal widths and nonnegative weights")
    try:
        result = tuple(
            math.fsum(w * row[i] for row, w in zip(rows, scales, strict=True))
            for i in range(width)
        )
    except (OverflowError, ValueError) as error:
        raise ValueError("weighted sum is outside the finite float range") from error
    if any(not math.isfinite(x) for x in result):
        raise ValueError("weighted sum must be finite")
    return result


def ownership_norm(
    shards: Iterable[Iterable[float]], replicated: Iterable[float] = ()
) -> float:
    """Count disjoint shards and one copy of replicated coordinates."""
    rows = _vectors(shards)
    shared = tuple(_finite(x, "replicated gradient") for x in replicated)
    return l2_norm((*rows, shared))
