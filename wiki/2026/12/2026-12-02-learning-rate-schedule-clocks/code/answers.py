"""Explicit progress units for a finite warmup-and-cosine teaching schedule."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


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


@dataclass(frozen=True)
class Schedule:
    peak_lr: float = 0.2
    warmup: int = 2
    total: int = 6
    start_factor: float = 0.25
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        _count(self.warmup, "warmup")
        _count(self.total, "total")
        for name in ("peak_lr", "start_factor", "min_lr"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.total <= self.warmup:
            raise ValueError("total must be greater than warmup")
        if self.peak_lr <= 0 or not 0 <= self.min_lr <= self.peak_lr:
            raise ValueError("require peak_lr > 0 and 0 <= min_lr <= peak_lr")
        if not 0 <= self.start_factor <= 1:
            raise ValueError("start_factor must be between zero and one")

    def lr_at(self, completed: int) -> float:
        """Learning rate available before the next update at this progress."""
        position = min(_count(completed, "completed"), self.total)
        if self.warmup and position < self.warmup:
            factor = self.start_factor + (1 - self.start_factor) * (
                position / self.warmup
            )
            return self.peak_lr * factor
        fraction = (position - self.warmup) / (self.total - self.warmup)
        return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1 + math.cos(math.pi * fraction)
        )


@dataclass(frozen=True)
class Counters:
    microbatches: int = 0
    windows: int = 0
    updates: int = 0
    seen_tokens: int = 0
    updated_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "microbatches",
            "windows",
            "updates",
            "seen_tokens",
            "updated_tokens",
        ):
            _count(getattr(self, name), name)
        if not self.updates <= self.windows <= self.microbatches:
            raise ValueError("require updates <= windows <= microbatches")
        if not self.updates <= self.updated_tokens <= self.seen_tokens:
            raise ValueError("invalid updated/seen token counts")
        if self.seen_tokens < self.windows:
            raise ValueError("every recorded window needs at least one valid token")
        if self.windows == 0 and (self.microbatches != 0 or self.seen_tokens != 0):
            raise ValueError("an empty history cannot contain microbatches or tokens")
        if self.updates == 0 and self.updated_tokens != 0:
            raise ValueError("no optimizer updates means no updated tokens")
        if self.updates == self.windows and self.updated_tokens != self.seen_tokens:
            raise ValueError("if all windows updated, all seen tokens are updated")
        if self.seen_tokens - self.updated_tokens < self.windows - self.updates:
            raise ValueError("every skipped window needs at least one seen token")

    def after_window(
        self, micro_tokens: Sequence[int], optimizer_ran: bool
    ) -> "Counters":
        """Advance explicit counts; positive global valid-token total required."""
        tokens = tuple(_count(value, "micro token count") for value in micro_tokens)
        if not tokens or sum(tokens) == 0:
            raise ValueError("window must contain at least one valid token")
        if not isinstance(optimizer_ran, bool):
            raise ValueError("optimizer_ran must be bool")
        total = sum(tokens)
        return Counters(
            self.microbatches + len(tokens),
            self.windows + 1,
            self.updates + int(optimizer_ran),
            self.seen_tokens + total,
            self.updated_tokens + (total if optimizer_ran else 0),
        )

    def position(self, clock: str) -> int:
        """Choose updates, seen_tokens, or updated_tokens explicitly."""
        if not isinstance(clock, str) or clock not in {
            "updates",
            "seen_tokens",
            "updated_tokens",
        }:
            raise ValueError("select updates, seen_tokens, or updated_tokens")
        return getattr(self, clock)


def noam_rate(step: int, model_dim: int = 512, warmup: int = 4000) -> float:
    """Original Transformer equation (3), with a positive 1-based step."""
    for value, name in ((step, "step"), (model_dim, "model_dim"), (warmup, "warmup")):
        if _count(value, name) == 0:
            raise ValueError(f"{name} must be positive")
    number = _finite(step, "step")
    dimension = _finite(model_dim, "model_dim")
    warm = _finite(warmup, "warmup")
    # This order avoids a large intermediate step * warmup**(-1.5).
    if step <= warmup:
        return dimension**-0.5 * (number / warm) * warm**-0.5
    return dimension**-0.5 * number**-0.5
