"""Reference solutions for Section 10.04 CPU exercises.

Exercise 1: Long-Tail Rollout Bubble & Mitigation Simulator.
Exercise 2: Off-Policy Staleness & Truncated Importance Sampling (IS) Estimator.

Uses Python standard library only and passes ``mypy --strict`` and ``ruff``.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypedDict

from exercises import (
    CanonicalStepStats,
    PipelineSimConfig,
    PipelineSimResult,
    SequenceVsTokenISResult,
    StalenessEstimatorResult,
    StalenessEvalConfig,
)

SAFETY_LOG_BOUND = 20.0
_EPS = 1e-12
_MAX_BISECTION_ALPHA = 200.0


class CanonicalStatsDict(TypedDict):
    """JSON-serializable representation of CanonicalStepStats."""

    num_prompts: int
    group_size: int
    num_trajectories: int
    median_length: float
    p95_length: float
    mean_length: float
    max_length: int
    total_tokens: int
    slot_utilization: float
    gpu_waste_fraction: float
    tail_after_p95_ticks: int
    tail_after_p95_time_fraction: float


class PipelineConfigDict(TypedDict):
    """JSON-serializable representation of PipelineSimConfig."""

    batch_prompts: int
    group_size: int
    rollout_slots: int
    train_ticks: int
    sync_ticks: int
    num_steps: int


class WorkloadSummaryDict(TypedDict):
    """JSON-serializable summary of the heavy-tailed Exercise 1 workload."""

    num_prompts: int
    group_size: int
    num_trajectories: int
    median_length: float
    p95_length: float
    mean_length: float
    max_length: int
    config: PipelineConfigDict


class PipelineResultDict(TypedDict):
    """JSON-serializable representation of PipelineSimResult."""

    strategy: str
    steps_completed: int
    total_ticks: int
    throughput_steps_per_10k_ticks: float
    rollout_slot_utilization: float
    rollout_bubble_fraction: float
    wasted_token_fraction: float
    mean_completed_length: float
    population_mean_length: float
    length_bias_ratio: float
    staleness_mean: float
    staleness_max: int
    staleness_histogram: dict[int, int]
    mixed_policy_fraction: float
    dropped_groups: int


class Exercise1SuiteDict(TypedDict):
    """JSON-serializable output of run_exercise1_suite."""

    canonical_64_prompts: CanonicalStatsDict
    workload_summary: WorkloadSummaryDict
    strategies: list[PipelineResultDict]


class StalenessResultDict(TypedDict):
    """JSON-serializable representation of StalenessEstimatorResult."""

    staleness: int
    target_kl: float
    realized_kl_behav_to_prox: float
    realized_kl_prox_to_curr: float
    chi2_divergence: float
    true_gradient: float
    unclipped_is_bias: float
    unclipped_is_std: float
    unclipped_is_mse: float
    unclipped_is_ess: float
    coupled_ppo_bias: float
    coupled_ppo_std: float
    coupled_ppo_mse: float
    coupled_ppo_clipfrac: float
    decoupled_tis_bias: float
    decoupled_tis_std: float
    decoupled_tis_mse: float
    decoupled_tis_ess: float
    decoupled_tis_clipfrac: float
    decoupled_icepop_bias: float
    decoupled_icepop_std: float
    decoupled_icepop_mse: float
    decoupled_icepop_oob_ratio: float


class SeqVsTokenDict(TypedDict):
    """JSON-serializable representation of SequenceVsTokenISResult."""

    seq_length: int
    per_token_logprob_std: float
    token_is_ess: float
    token_tis_ess: float
    token_chi2: float
    seq_is_ess: float
    seq_tis_ess: float
    seq_chi2: float
    seq_fraction_above_cap: float


class Exercise2SuiteDict(TypedDict):
    """JSON-serializable output of run_exercise2_suite."""

    staleness_sweep: list[StalenessResultDict]
    sequence_vs_token_precision_mismatch: list[SeqVsTokenDict]


@dataclass
class _TrajectoryState:
    group_id: int
    traj_idx: int
    total_length: int
    remaining_length: int
    generated_tokens: int = 0
    prefill_overhead_ticks: int = 0


@dataclass
class _GroupState:
    group_id: int
    trajectories: list[_TrajectoryState]
    start_version: int | None = None
    max_version: int | None = None
    completed_trajs: int = 0
    completion_tick: int = -1

    @property
    def is_finished(self) -> bool:
        return self.completed_trajs == len(self.trajectories)

    @property
    def total_length(self) -> int:
        return sum(t.total_length for t in self.trajectories)

    @property
    def generated_tokens(self) -> int:
        return sum(t.generated_tokens for t in self.trajectories)

    def record_decode_version(self, version: int) -> None:
        """Stamp policy version only when tokens actually decode under it."""
        if self.start_version is None:
            self.start_version = version
        if self.max_version is None or version > self.max_version:
            self.max_version = version


@dataclass
class _SimAccumulator:
    """Mutable counters collected during a rollout-training simulation."""

    rollout_slots: int
    population_mean: float
    total_ticks: int = 0
    rollout_wall_ticks: int = 0
    useful_tokens: int = 0
    wasted_tokens: int = 0
    completed_lengths: list[int] = field(default_factory=list)
    staleness_values: list[int] = field(default_factory=list)
    mixed_count: int = 0
    dropped_groups: int = 0

    def record_consumed_group(self, grp: _GroupState, train_version: int) -> None:
        """Record metrics for one prompt group consumed by the trainer."""
        self.useful_tokens += grp.total_length
        self.completed_lengths.extend(t.total_length for t in grp.trajectories)
        start_v = train_version if grp.start_version is None else grp.start_version
        max_v = start_v if grp.max_version is None else grp.max_version
        self.staleness_values.append(train_version - start_v)
        if max_v > start_v:
            self.mixed_count += 1

    def to_result(self, strategy: str, steps_completed: int) -> PipelineSimResult:
        """Build an immutable PipelineSimResult from accumulated counters."""
        slot_capacity = self.rollout_slots * max(1, self.rollout_wall_ticks)
        slot_util = self.useful_tokens / slot_capacity
        bubble_frac = max(0.0, 1.0 - slot_util)
        total_gen = self.useful_tokens + self.wasted_tokens
        wasted_frac = self.wasted_tokens / total_gen if total_gen > 0 else 0.0
        mean_completed = sum(self.completed_lengths) / max(
            1, len(self.completed_lengths)
        )
        hist: dict[int, int] = {}
        for s in self.staleness_values:
            hist[s] = hist.get(s, 0) + 1
        stale_mean = sum(self.staleness_values) / max(1, len(self.staleness_values))
        stale_max = max(self.staleness_values) if self.staleness_values else 0
        mixed_frac = self.mixed_count / max(1, len(self.staleness_values))
        throughput = (steps_completed / max(1, self.total_ticks)) * 10000.0

        return PipelineSimResult(
            strategy=strategy,
            steps_completed=steps_completed,
            total_ticks=self.total_ticks,
            throughput_steps_per_10k_ticks=throughput,
            rollout_slot_utilization=slot_util,
            rollout_bubble_fraction=bubble_frac,
            wasted_token_fraction=wasted_frac,
            mean_completed_length=mean_completed,
            population_mean_length=self.population_mean,
            length_bias_ratio=mean_completed / self.population_mean,
            staleness_mean=stale_mean,
            staleness_max=stale_max,
            staleness_histogram=MappingProxyType(dict(sorted(hist.items()))),
            mixed_policy_fraction=mixed_frac,
            dropped_groups=self.dropped_groups,
        )


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def _validate_sim_inputs(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
) -> None:
    positive_fields = (
        ("batch_prompts", config.batch_prompts),
        ("group_size", config.group_size),
        ("rollout_slots", config.rollout_slots),
        ("num_steps", config.num_steps),
    )
    for name, val in positive_fields:
        if val <= 0:
            raise ValueError(f"{name} must be positive, got {val}")
    if config.train_ticks < 0 or config.sync_ticks < 0:
        raise ValueError("train_ticks and sync_ticks must be non-negative")
    if not prompt_groups:
        raise ValueError("prompt_groups must be non-empty")
    for idx, grp in enumerate(prompt_groups):
        if len(grp) != config.group_size:
            raise ValueError(
                f"prompt_groups[{idx}] has length {len(grp)} "
                f"!= group_size={config.group_size}"
            )
        for length in grp:
            if length <= 0:
                raise ValueError(f"trajectory length must be positive, got {length}")


def build_canonical_64_prompt_groups() -> list[tuple[int, ...]]:
    """Construct the exact hand-worked 64-prompt (512-trajectory) CoT batch.

    Distribution of the 512 trajectories:
    - 160 trajectories at   600 tokens (31.25%)
    - 192 trajectories at 1,000 tokens (37.50%, ranks 161..352 -> median = 1,000)
    - 136 trajectories at 2,500 tokens (26.56%, cumulative 488/512 = 95.31% <= 2,500)
    -  20 trajectories at 6,000 tokens ( 3.91%)
    -   4 trajectories at 16,000 tokens (0.78%, placed in 4 distinct prompts)

    Total tokens = 812,000; mean = 1,585.9375; max = 16,000.
    """
    lengths = [600] * 160 + [1000] * 192 + [2500] * 136 + [6000] * 20 + [16000] * 4
    groups: list[list[int]] = [[] for _ in range(64)]
    for idx, length in enumerate(lengths):
        groups[idx % 64].append(length)
    return [tuple(g) for g in groups]


def build_heavy_tail_prompt_groups(
    num_prompts: int,
    group_size: int = 8,
    seed: int = 42,
    straggler_prob: float = 0.015,
    max_length: int = 16000,
) -> list[tuple[int, ...]]:
    """Generate heavy-tailed CoT prompt groups (lognormal + Pareto tail)."""
    if num_prompts <= 0 or group_size <= 0:
        raise ValueError("num_prompts and group_size must be positive")
    _require_finite("straggler_prob", straggler_prob)
    if not (0.0 <= straggler_prob < 1.0):
        raise ValueError(f"straggler_prob must be in [0, 1), got {straggler_prob}")
    if max_length < 256:
        raise ValueError(f"max_length must be >= 256, got {max_length}")

    rng = random.Random(seed)  # noqa: S311  # Deterministic simulation PRNG.
    groups: list[tuple[int, ...]] = []
    base_mu = math.log(950.0)
    for _ in range(num_prompts):
        prompt_shift = rng.gauss(0.0, 0.35)
        trajs: list[int] = []
        for _ in range(group_size):
            if rng.random() < straggler_prob:
                raw = 4000.0 * rng.paretovariate(1.5)
            else:
                raw = math.exp(base_mu + prompt_shift + rng.gauss(0.0, 0.45))
            length = max(128, min(max_length, int(round(raw))))
            trajs.append(length)
        groups.append(tuple(trajs))
    return groups


def _percentile(sorted_vals: Sequence[int], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("sorted_vals must be non-empty")
    if pct == 50.0:
        n = len(sorted_vals)
        mid = n // 2
        if n % 2 == 1:
            return float(sorted_vals[mid])
        return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
    rank = max(1, min(len(sorted_vals), math.ceil((pct / 100.0) * len(sorted_vals))))
    return float(sorted_vals[rank - 1])


def analyze_canonical_sync_step(
    prompt_groups: Sequence[Sequence[int]],
) -> CanonicalStepStats:
    """Compute exact utilization, waste fraction (1 - mean/max), and tail metrics."""
    if not prompt_groups:
        raise ValueError("prompt_groups must be non-empty")
    group_size = len(prompt_groups[0])
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    flat: list[int] = []
    for grp in prompt_groups:
        if len(grp) != group_size:
            raise ValueError("all prompt groups must share the same group_size")
        for length in grp:
            if length <= 0:
                raise ValueError(f"trajectory length must be positive, got {length}")
            flat.append(length)

    flat.sort()
    total_tokens = sum(flat)
    num_trajs = len(flat)
    mean_len = total_tokens / num_trajs
    max_len = flat[-1]
    median_len = _percentile(flat, 50.0)
    p95_len = _percentile(flat, 95.0)
    slot_util = mean_len / max_len
    tail_ticks = max(0, max_len - int(round(p95_len)))

    return CanonicalStepStats(
        num_prompts=len(prompt_groups),
        group_size=group_size,
        num_trajectories=num_trajs,
        median_length=median_len,
        p95_length=p95_len,
        mean_length=mean_len,
        max_length=max_len,
        total_tokens=total_tokens,
        slot_utilization=slot_util,
        gpu_waste_fraction=1.0 - slot_util,
        tail_after_p95_ticks=tail_ticks,
        tail_after_p95_time_fraction=tail_ticks / max_len,
    )


def _population_mean(prompt_groups: Sequence[Sequence[int]]) -> float:
    total = sum(sum(grp) for grp in prompt_groups)
    count = sum(len(grp) for grp in prompt_groups)
    return total / count


def _make_group_state(group_id: int, lengths: Sequence[int]) -> _GroupState:
    trajs = [
        _TrajectoryState(
            group_id=group_id,
            traj_idx=idx,
            total_length=length,
            remaining_length=length,
        )
        for idx, length in enumerate(lengths)
    ]
    return _GroupState(group_id=group_id, trajectories=trajs)


# Heap entry: (finish_tick, start_tick, group_id, traj_idx, slot_version)
_SlotEntry = tuple[int, int, int, int, int]


def _assign_slots(
    now: int,
    rollout_slots: int,
    active_heap: list[_SlotEntry],
    waiting: deque[_TrajectoryState],
    rollout_version: int,
) -> None:
    """Fill free decode slots from FIFO waiting queue tagged with rollout_version."""
    while len(active_heap) < rollout_slots and waiting:
        traj = waiting.popleft()
        duration = traj.remaining_length + traj.prefill_overhead_ticks
        heapq.heappush(
            active_heap,
            (now + duration, now, traj.group_id, traj.traj_idx, rollout_version),
        )


def simulate_sync_barrier(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
) -> PipelineSimResult:
    """Simulate a synchronous barrier RL loop (colocated Rollout -> Train -> Sync)."""
    _validate_sim_inputs(prompt_groups, config)
    acc = _SimAccumulator(config.rollout_slots, _population_mean(prompt_groups))
    total_prompts = len(prompt_groups)
    cursor = 0

    for step_idx in range(config.num_steps):
        groups: dict[int, _GroupState] = {}
        waiting: deque[_TrajectoryState] = deque()
        for local_id in range(config.batch_prompts):
            grp = _make_group_state(local_id, prompt_groups[cursor % total_prompts])
            cursor += 1
            groups[local_id] = grp
            waiting.extend(grp.trajectories)

        active_heap: list[_SlotEntry] = []
        now = 0
        _assign_slots(now, config.rollout_slots, active_heap, waiting, step_idx)
        while active_heap:
            finish_tick, _st, grp_id, traj_idx, slot_v = heapq.heappop(active_heap)
            now = finish_tick
            grp = groups[grp_id]
            traj = grp.trajectories[traj_idx]
            traj.generated_tokens += traj.remaining_length
            traj.remaining_length = 0
            grp.record_decode_version(slot_v)
            grp.completed_trajs += 1
            _assign_slots(now, config.rollout_slots, active_heap, waiting, step_idx)

        acc.rollout_wall_ticks += now
        acc.total_ticks += now + config.train_ticks + config.sync_ticks
        for grp in groups.values():
            acc.record_consumed_group(grp, train_version=step_idx)

    return acc.to_result("sync_barrier", config.num_steps)


def simulate_oversample_cancel(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    oversample_factor: float = 1.5,
) -> PipelineSimResult:
    """Simulate oversampling prompts and cancelling stragglers once B groups finish."""
    _validate_sim_inputs(prompt_groups, config)
    _require_finite("oversample_factor", oversample_factor)
    if oversample_factor < 1.0:
        raise ValueError(f"oversample_factor must be >= 1.0, got {oversample_factor}")

    acc = _SimAccumulator(config.rollout_slots, _population_mean(prompt_groups))
    total_prompts = len(prompt_groups)
    dispatch_prompts = max(
        config.batch_prompts, math.ceil(config.batch_prompts * oversample_factor)
    )
    cursor = 0

    for step_idx in range(config.num_steps):
        groups: dict[int, _GroupState] = {}
        waiting: deque[_TrajectoryState] = deque()
        for local_id in range(dispatch_prompts):
            grp = _make_group_state(local_id, prompt_groups[cursor % total_prompts])
            cursor += 1
            groups[local_id] = grp
            waiting.extend(grp.trajectories)

        now, selected = _run_oversample_step(groups, waiting, config, step_idx)
        for grp_id, grp in groups.items():
            if grp_id in selected:
                acc.record_consumed_group(grp, train_version=step_idx)
            else:
                acc.wasted_tokens += grp.generated_tokens
                acc.dropped_groups += 1

        acc.rollout_wall_ticks += now
        acc.total_ticks += now + config.train_ticks + config.sync_ticks

    return acc.to_result(
        f"oversample_cancel_{oversample_factor:.2f}x", config.num_steps
    )


def _run_oversample_step(
    groups: dict[int, _GroupState],
    waiting: deque[_TrajectoryState],
    config: PipelineSimConfig,
    step_idx: int,
) -> tuple[int, set[int]]:
    active_heap: list[_SlotEntry] = []
    now = 0
    finished_ids: list[int] = []
    _assign_slots(now, config.rollout_slots, active_heap, waiting, step_idx)

    while active_heap and len(finished_ids) < config.batch_prompts:
        finish_tick, _st, grp_id, traj_idx, slot_v = heapq.heappop(active_heap)
        now = finish_tick
        grp = groups[grp_id]
        traj = grp.trajectories[traj_idx]
        traj.generated_tokens += traj.remaining_length
        traj.remaining_length = 0
        grp.record_decode_version(slot_v)
        grp.completed_trajs += 1
        if grp.is_finished:
            finished_ids.append(grp_id)
            if len(finished_ids) >= config.batch_prompts:
                break
        _assign_slots(now, config.rollout_slots, active_heap, waiting, step_idx)

    for _ft, start_tick, grp_id, traj_idx, _sv in active_heap:
        groups[grp_id].trajectories[traj_idx].generated_tokens += max(
            0, now - start_tick
        )
    return now, set(finished_ids[: config.batch_prompts])


class _PartialRolloutSimulator:
    """Colocated partial-rollout interrupt-and-resume simulator."""

    def __init__(
        self,
        prompt_groups: Sequence[Sequence[int]],
        config: PipelineSimConfig,
        prefetch_factor: float,
        resume_prefill_ratio: float,
    ) -> None:
        self.prompt_groups = prompt_groups
        self.config = config
        self.resume_prefill_ratio = resume_prefill_ratio
        self.target_pool = max(
            config.batch_prompts, math.ceil(config.batch_prompts * prefetch_factor)
        )
        self.acc = _SimAccumulator(
            config.rollout_slots, _population_mean(prompt_groups)
        )
        self.cursor = 0
        self.next_gid = 0
        self.inflight: dict[int, _GroupState] = {}
        self.ready: list[_GroupState] = []
        self.waiting: deque[_TrajectoryState] = deque()

    def _refill(self, count: int) -> None:
        total_prompts = len(self.prompt_groups)
        for _ in range(count):
            grp = _make_group_state(
                self.next_gid, self.prompt_groups[self.cursor % total_prompts]
            )
            self.cursor += 1
            self.inflight[self.next_gid] = grp
            self.next_gid += 1
            self.waiting.extend(grp.trajectories)

    def _run_step_decode(self, step_idx: int) -> tuple[int, list[_SlotEntry]]:
        active_heap: list[_SlotEntry] = []
        now = 0
        _assign_slots(
            now, self.config.rollout_slots, active_heap, self.waiting, step_idx
        )
        while len(self.ready) < self.config.batch_prompts and active_heap:
            finish_tick, _st, grp_id, traj_idx, slot_v = heapq.heappop(active_heap)
            now = finish_tick
            grp = self.inflight[grp_id]
            traj = grp.trajectories[traj_idx]
            traj.generated_tokens += traj.remaining_length
            traj.remaining_length = 0
            traj.prefill_overhead_ticks = 0
            grp.record_decode_version(slot_v)
            grp.completed_trajs += 1
            if grp.is_finished:
                grp.completion_tick = self.acc.total_ticks + now
                self.ready.append(self.inflight.pop(grp_id))
                if len(self.ready) >= self.config.batch_prompts:
                    break
            _assign_slots(
                now, self.config.rollout_slots, active_heap, self.waiting, step_idx
            )
        return now, active_heap

    def _pause_active(
        self, now: int, active_heap: list[_SlotEntry], step_idx: int
    ) -> None:
        paused_front: list[_TrajectoryState] = []
        for _ft, start_tick, grp_id, traj_idx, slot_v in active_heap:
            grp = self.inflight[grp_id]
            traj = grp.trajectories[traj_idx]
            elapsed = max(0, now - start_tick)
            decode_progress = min(
                traj.remaining_length, max(0, elapsed - traj.prefill_overhead_ticks)
            )
            traj.generated_tokens += decode_progress
            traj.remaining_length -= decode_progress
            if decode_progress > 0:
                grp.record_decode_version(slot_v)
            if traj.remaining_length == 0:
                traj.prefill_overhead_ticks = 0
                grp.completed_trajs += 1
                if grp.is_finished:
                    grp.completion_tick = self.acc.total_ticks + now
                    self.ready.append(self.inflight.pop(grp_id))
            else:
                traj.prefill_overhead_ticks = (
                    math.ceil(traj.generated_tokens * self.resume_prefill_ratio)
                    if traj.generated_tokens > 0 and self.resume_prefill_ratio > 0.0
                    else 0
                )
                paused_front.append(traj)
        for traj in reversed(paused_front):
            self.waiting.appendleft(traj)

    def run(self, strategy_name: str) -> PipelineSimResult:
        self._refill(self.target_pool)
        for step_idx in range(self.config.num_steps):
            now, active_heap = self._run_step_decode(step_idx)
            self._pause_active(now, active_heap, step_idx)

            self.ready.sort(
                key=lambda g: (
                    step_idx if g.start_version is None else g.start_version,
                    g.completion_tick,
                    g.group_id,
                )
            )
            selected = self.ready[: self.config.batch_prompts]
            self.ready = self.ready[self.config.batch_prompts :]
            for grp in selected:
                self.acc.record_consumed_group(grp, train_version=step_idx)

            self.acc.rollout_wall_ticks += now
            self.acc.total_ticks += (
                now + self.config.train_ticks + self.config.sync_ticks
            )

            deficit = max(0, self.target_pool - (len(self.inflight) + len(self.ready)))
            if deficit > 0 and step_idx + 1 < self.config.num_steps:
                self._refill(deficit)
        return self.acc.to_result(strategy_name, self.config.num_steps)


def simulate_partial_rollout(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    prefetch_factor: float = 1.5,
    resume_prefill_ratio: float = 0.05,
) -> PipelineSimResult:
    """Simulate colocated partial rollout (interrupt unfinished & resume)."""
    _validate_sim_inputs(prompt_groups, config)
    _require_finite("prefetch_factor", prefetch_factor)
    _require_finite("resume_prefill_ratio", resume_prefill_ratio)
    if prefetch_factor < 1.0:
        raise ValueError(f"prefetch_factor must be >= 1.0, got {prefetch_factor}")
    if resume_prefill_ratio < 0.0:
        raise ValueError(
            f"resume_prefill_ratio must be non-negative, got {resume_prefill_ratio}"
        )
    sim = _PartialRolloutSimulator(
        prompt_groups, config, prefetch_factor, resume_prefill_ratio
    )
    return sim.run(f"partial_rollout_{prefetch_factor:.2f}x")


class _AsyncPipelineSimulator:
    """Decoupled async Rollout-Trainer pipeline with strict bounded staleness."""

    def __init__(
        self,
        prompt_groups: Sequence[Sequence[int]],
        config: PipelineSimConfig,
        max_staleness: int,
        strategy: str,
        prefetch_factor: float,
    ) -> None:
        self.prompt_groups = prompt_groups
        self.config = config
        self.max_staleness = max_staleness
        self.strategy = strategy
        self.target_pool = (
            config.batch_prompts
            if max_staleness == 0
            else min(
                (max_staleness + 1) * config.batch_prompts,
                max(
                    config.batch_prompts,
                    math.ceil(config.batch_prompts * prefetch_factor),
                ),
            )
        )
        self.acc = _SimAccumulator(
            config.rollout_slots, _population_mean(prompt_groups)
        )
        self.cursor = 0
        self.next_gid = 0
        self.inflight: dict[int, _GroupState] = {}
        self.ready: list[_GroupState] = []
        self.waiting: deque[_TrajectoryState] = deque()
        self.active_heap: list[_SlotEntry] = []

        self.now = 0
        # rollout_version advances atomically with trainer_version at weight sync.
        self.trainer_version = 0
        self.rollout_version = 0
        self.trainer_busy_until: int | None = None
        self.steps_completed = 0

    def _allowed_pool_size(self) -> int:
        if self.max_staleness == 0:
            return self.config.batch_prompts if self.trainer_busy_until is None else 0
        if self.strategy == "wait":
            # Dropless pigeonhole bound: unconsumed groups at rollout_version must fit
            # within remaining steps before lag > max_staleness.
            steps_left = self.max_staleness + (
                1 if self.trainer_busy_until is None else 0
            )
            return min(self.target_pool, steps_left * self.config.batch_prompts)
        return self.target_pool

    def _refill_to_capacity(self) -> None:
        deficit = max(
            0, self._allowed_pool_size() - (len(self.inflight) + len(self.ready))
        )
        total_prompts = len(self.prompt_groups)
        for _ in range(deficit):
            grp = _make_group_state(
                self.next_gid, self.prompt_groups[self.cursor % total_prompts]
            )
            self.cursor += 1
            self.inflight[self.next_gid] = grp
            self.next_gid += 1
            self.waiting.extend(grp.trajectories)
        _assign_slots(
            self.now,
            self.config.rollout_slots,
            self.active_heap,
            self.waiting,
            self.rollout_version,
        )

    def _commit_active_decode_versions(self) -> None:
        """Stamp start/max version for any slot that has decoded >= 1 token."""
        for _ft, start_tick, gid, _tidx, slot_v in self.active_heap:
            if self.now > start_tick:
                self.inflight[gid].record_decode_version(slot_v)

    def _evict_stale_ready(self) -> None:
        if self.strategy != "drop":
            return
        kept: list[_GroupState] = []
        evicted = 0
        for grp in self.ready:
            start_v = (
                self.trainer_version if grp.start_version is None else grp.start_version
            )
            if self.trainer_version - start_v > self.max_staleness:
                self.acc.wasted_tokens += grp.total_length
                self.acc.dropped_groups += 1
                evicted += 1
            else:
                kept.append(grp)
        self.ready = kept
        if evicted > 0 and self.max_staleness > 0:
            self._refill_to_capacity()

    def _satisfies_wait_pigeonhole(self) -> bool:
        """Verify cumulative dropless capacity across every started/ready version u."""
        self._commit_active_decode_versions()
        inflight_versions = [
            g.start_version
            for g in self.inflight.values()
            if g.start_version is not None
        ]
        ready_versions = [
            self.trainer_version if g.start_version is None else g.start_version
            for g in self.ready
        ]
        distinct_versions = sorted(set(inflight_versions) | set(ready_versions))
        batch_b = self.config.batch_prompts
        for u in distinct_versions:
            inflight_le = sum(1 for v in inflight_versions if v <= u)
            ready_le = sum(1 for v in ready_versions if v <= u)
            remaining_after = (inflight_le + ready_le) - min(batch_b, ready_le)
            future_capacity = (
                max(0, u + self.max_staleness - self.trainer_version) * batch_b
            )
            if remaining_after > future_capacity:
                return False
        return True

    def _can_start_train(self) -> bool:
        if (
            self.trainer_busy_until is not None
            or self.steps_completed >= self.config.num_steps
            or len(self.ready) < self.config.batch_prompts
        ):
            return False
        if self.max_staleness == 0:
            return len(self.inflight) == 0
        if self.strategy == "wait":
            return self._satisfies_wait_pigeonhole()
        return True

    def _maybe_start_train(self) -> None:
        self._evict_stale_ready()
        if not self._can_start_train():
            return
        self.ready.sort(
            key=lambda g: (
                self.trainer_version if g.start_version is None else g.start_version,
                g.completion_tick,
                g.group_id,
            )
        )
        selected = self.ready[: self.config.batch_prompts]
        self.ready = self.ready[self.config.batch_prompts :]
        for grp in selected:
            self.acc.record_consumed_group(grp, train_version=self.trainer_version)

        self.trainer_busy_until = self.now + self.config.train_ticks
        if self.max_staleness > 0:
            self._refill_to_capacity()

    def _handle_train_done(self, train_end_tick: int) -> None:
        self.now = train_end_tick
        self._commit_active_decode_versions()
        self.trainer_busy_until = None
        self.steps_completed += 1
        self.trainer_version += 1

        sync_ticks = self.config.sync_ticks
        self.now += sync_ticks
        self.rollout_version = self.trainer_version
        if self.active_heap:
            self.active_heap = [
                (ft + sync_ticks, self.now, gid, tidx, self.rollout_version)
                for ft, _st, gid, tidx, _sv in self.active_heap
            ]
            heapq.heapify(self.active_heap)

        if self.steps_completed < self.config.num_steps:
            self._refill_to_capacity()
            self._maybe_start_train()

    def _handle_rollout_done(self) -> None:
        finish_tick, _st, grp_id, traj_idx, slot_v = heapq.heappop(self.active_heap)
        self.now = finish_tick
        grp = self.inflight[grp_id]
        traj = grp.trajectories[traj_idx]
        traj.generated_tokens += traj.remaining_length
        traj.remaining_length = 0
        grp.record_decode_version(slot_v)
        grp.completed_trajs += 1
        if grp.is_finished:
            grp.completion_tick = self.now
            self.ready.append(self.inflight.pop(grp_id))
        _assign_slots(
            self.now,
            self.config.rollout_slots,
            self.active_heap,
            self.waiting,
            self.rollout_version,
        )
        self._maybe_start_train()

    def run(self) -> PipelineSimResult:
        self._refill_to_capacity()
        self._maybe_start_train()
        while self.steps_completed < self.config.num_steps:
            next_rollout = self.active_heap[0][0] if self.active_heap else None
            next_train = self.trainer_busy_until
            if next_rollout is None and next_train is None:
                raise RuntimeError(
                    "Deadlock in async simulation: no rollout or trainer events remain."
                )
            # Drain rollout completions at exact tick before pausing slots for sync.
            if next_train is not None and (
                next_rollout is None or next_train < next_rollout
            ):
                self._handle_train_done(next_train)
            else:
                self._handle_rollout_done()

        self.acc.total_ticks = self.now
        self.acc.rollout_wall_ticks = self.now
        return self.acc.to_result(
            f"async_{self.strategy}_s{self.max_staleness}", self.steps_completed
        )


def simulate_async_bounded_staleness(
    prompt_groups: Sequence[Sequence[int]],
    config: PipelineSimConfig,
    max_staleness: int,
    strategy: str = "wait",
    prefetch_factor: float = 2.0,
) -> PipelineSimResult:
    """Simulate a decoupled async Rollout-Trainer pipeline with bounded staleness."""
    _validate_sim_inputs(prompt_groups, config)
    if max_staleness < 0:
        raise ValueError(f"max_staleness must be non-negative, got {max_staleness}")
    if strategy not in ("wait", "drop"):
        raise ValueError(f"strategy must be 'wait' or 'drop', got {strategy!r}")
    _require_finite("prefetch_factor", prefetch_factor)
    if prefetch_factor < 1.0:
        raise ValueError(f"prefetch_factor must be >= 1.0, got {prefetch_factor}")
    sim = _AsyncPipelineSimulator(
        prompt_groups, config, max_staleness, strategy, prefetch_factor
    )
    return sim.run()


# ---------------------------------------------------------------------------
# Exercise 2: Off-Policy Staleness & Truncated Importance Sampling Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CalibratedPolicies:
    target_kl: float
    realized_kl_1: float
    realized_kl_2: float
    chi2_exact: float
    true_grad: float
    cdf: tuple[float, ...]
    advantages: tuple[float, ...]
    score_curr: tuple[float, ...]
    r_total: tuple[float, ...]
    w_drift1: tuple[float, ...]
    r_prox: tuple[float, ...]


@dataclass(frozen=True)
class _TrialOutcome:
    g_is: float
    g_ppo: float
    g_tis: float
    g_ice: float
    ess_is: float
    ess_tis: float
    ppo_clips: int
    tis_clips: int
    ice_oob: int


def _softmax(logits: Sequence[float]) -> list[float]:
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def _kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    kl = 0.0
    for pi, qi in zip(p, q, strict=True):
        if pi > 0.0:
            kl += pi * math.log(pi / max(qi, _EPS))
    return kl


def _calibrate_shifted_logits(
    base_logits: Sequence[float],
    direction: Sequence[float],
    target_kl: float,
) -> list[float]:
    """Find alpha >= 0 via bisection so KL(softmax(z+alpha*u) || softmax(z)) == KL."""
    _require_finite("target_kl", target_kl)
    if target_kl < 0.0:
        raise ValueError(f"target_kl must be non-negative, got {target_kl}")
    if target_kl == 0.0:
        return list(base_logits)

    p_base = _softmax(base_logits)
    lo = 0.0
    hi = 1.0
    while True:
        cand = _softmax(
            [z + hi * u for z, u in zip(base_logits, direction, strict=True)]
        )
        if _kl_divergence(cand, p_base) >= target_kl:
            break
        if hi >= _MAX_BISECTION_ALPHA:
            raise ValueError(
                f"target_kl={target_kl} exceeds achievable KL before softmax saturation"
            )
        hi = min(_MAX_BISECTION_ALPHA, hi * 2.0)

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cand = _softmax(
            [z + mid * u for z, u in zip(base_logits, direction, strict=True)]
        )
        if _kl_divergence(cand, p_base) < target_kl:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    return [z + alpha * u for z, u in zip(base_logits, direction, strict=True)]


def _compute_ess(weights: Sequence[float]) -> float:
    """Normalized Effective Sample Size (matching verl rollout_corr_helper.py:782)."""
    if not weights:
        return 0.0
    mean_w = sum(weights) / len(weights)
    if mean_w <= _EPS:
        return 0.0
    mean_sq_norm = sum((w / mean_w) ** 2 for w in weights) / len(weights)
    return 1.0 / max(mean_sq_norm, _EPS)


def _sample_categorical(cdf: Sequence[float], u: float) -> int:
    lo = 0
    hi = len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if u <= cdf[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _validate_staleness_inputs(staleness: int, cfg: StalenessEvalConfig) -> None:
    if staleness < 0:
        raise ValueError(f"staleness must be non-negative, got {staleness}")
    float_fields = (
        ("kl_per_step", cfg.kl_per_step),
        ("precision_kl", cfg.precision_kl),
        ("minibatch_kl", cfg.minibatch_kl),
        ("clip_eps", cfg.clip_eps),
        ("tis_cap", cfg.tis_cap),
        ("icepop_bounds[0]", cfg.icepop_bounds[0]),
        ("icepop_bounds[1]", cfg.icepop_bounds[1]),
    )
    for name, val in float_fields:
        _require_finite(name, val)
    if cfg.kl_per_step < 0.0 or cfg.precision_kl < 0.0 or cfg.minibatch_kl < 0.0:
        raise ValueError("KL drift parameters must be non-negative")
    if not (0.0 < cfg.clip_eps < 1.0):
        raise ValueError(f"clip_eps must be in (0, 1), got {cfg.clip_eps}")
    if cfg.tis_cap <= 0.0:
        raise ValueError(f"tis_cap must be positive, got {cfg.tis_cap}")
    ice_lo, ice_hi = cfg.icepop_bounds
    if ice_lo <= 0.0 or ice_lo > ice_hi:
        raise ValueError(f"Invalid icepop_bounds: {cfg.icepop_bounds}")
    if cfg.vocab_size < 4 or cfg.batch_tokens <= 0 or cfg.num_trials <= 0:
        raise ValueError("vocab_size >= 4, batch_tokens > 0, num_trials > 0 required")


def _build_calibrated_policies(
    staleness: int, cfg: StalenessEvalConfig
) -> _CalibratedPolicies:
    setup_rng = random.Random(20261202)  # noqa: S311  # Fixed toy policy seed.
    base_logits = [-1.4 * math.log(rank + 1.0) for rank in range(cfg.vocab_size)]
    precision_dir = [setup_rng.gauss(0.0, 1.0) for _ in range(cfg.vocab_size)]
    direction = [
        (2.2 if rank >= cfg.vocab_size // 2 else -0.4) + setup_rng.gauss(0.0, 0.7)
        for rank in range(cfg.vocab_size)
    ]
    raw_adv = [0.6 * u + setup_rng.gauss(0.0, 0.8) for u in direction]
    mean_adv = sum(raw_adv) / cfg.vocab_size
    advantages = tuple(a - mean_adv for a in raw_adv)

    prec_logits = _calibrate_shifted_logits(
        base_logits, precision_dir, cfg.precision_kl
    )
    staleness_kl = staleness * cfg.kl_per_step
    prox_logits = _calibrate_shifted_logits(prec_logits, direction, staleness_kl)
    curr_logits = _calibrate_shifted_logits(prox_logits, direction, cfg.minibatch_kl)

    pi_behav = _softmax(base_logits)
    pi_prox = _softmax(prox_logits)
    pi_curr = _softmax(curr_logits)

    mean_u = sum(p * u for p, u in zip(pi_curr, direction, strict=True))
    score_curr = tuple(u - mean_u for u in direction)
    true_grad = sum(
        p * a * s for p, a, s in zip(pi_curr, advantages, score_curr, strict=True)
    )
    chi2_exact = (
        sum((p * p) / max(q, _EPS) for p, q in zip(pi_curr, pi_behav, strict=True))
        - 1.0
    )

    log_b = [math.log(max(p, _EPS)) for p in pi_behav]
    log_p = [math.log(max(p, _EPS)) for p in pi_prox]
    log_c = [math.log(max(p, _EPS)) for p in pi_curr]

    def _safe_ratio(
        num_logs: Sequence[float], den_logs: Sequence[float]
    ) -> tuple[float, ...]:
        return tuple(
            math.exp(max(-SAFETY_LOG_BOUND, min(SAFETY_LOG_BOUND, a - b)))
            for a, b in zip(num_logs, den_logs, strict=True)
        )

    cdf: list[float] = []
    running = 0.0
    for p in pi_behav:
        running += p
        cdf.append(running)
    cdf[-1] = 1.0

    return _CalibratedPolicies(
        target_kl=staleness_kl + cfg.precision_kl,
        realized_kl_1=_kl_divergence(pi_prox, pi_behav),
        realized_kl_2=_kl_divergence(pi_curr, pi_prox),
        chi2_exact=chi2_exact,
        true_grad=true_grad,
        cdf=tuple(cdf),
        advantages=advantages,
        score_curr=score_curr,
        r_total=_safe_ratio(log_c, log_b),
        w_drift1=_safe_ratio(log_p, log_b),
        r_prox=_safe_ratio(log_c, log_p),
    )


def _is_ppo_clipped(ratio: float, adv: float, lo_clip: float, hi_clip: float) -> bool:
    return (adv > 0.0 and ratio > hi_clip) or (adv < 0.0 and ratio < lo_clip)


def _run_staleness_trial(
    pol: _CalibratedPolicies,
    cfg: StalenessEvalConfig,
    rng: random.Random,
) -> _TrialOutcome:
    lo_clip = 1.0 - cfg.clip_eps
    hi_clip = 1.0 + cfg.clip_eps
    ice_lo, ice_hi = cfg.icepop_bounds

    w_is: list[float] = []
    w_tis: list[float] = []
    g_is = g_ppo = g_tis = g_ice = 0.0
    ppo_clips = tis_clips = ice_oob = 0

    for _ in range(cfg.batch_tokens):
        tok = _sample_categorical(pol.cdf, rng.random())
        adv_sc = pol.advantages[tok] * pol.score_curr[tok]
        adv = pol.advantages[tok]
        r_tot = pol.r_total[tok]
        raw_w1 = pol.w_drift1[tok]
        r_prx = pol.r_prox[tok]

        w_is.append(r_tot)
        g_is += r_tot * adv_sc

        if _is_ppo_clipped(r_tot, adv, lo_clip, hi_clip):
            ppo_clips += 1
        else:
            g_ppo += r_tot * adv_sc

        capped_w = min(cfg.tis_cap, raw_w1)
        w_tis.append(capped_w)
        prox_clipped = _is_ppo_clipped(r_prx, adv, lo_clip, hi_clip)
        if prox_clipped:
            tis_clips += 1
        else:
            g_tis += capped_w * r_prx * adv_sc

        if raw_w1 < ice_lo or raw_w1 > ice_hi:
            ice_oob += 1
        elif not prox_clipped:
            g_ice += raw_w1 * r_prx * adv_sc

    inv_n = 1.0 / cfg.batch_tokens
    return _TrialOutcome(
        g_is=g_is * inv_n,
        g_ppo=g_ppo * inv_n,
        g_tis=g_tis * inv_n,
        g_ice=g_ice * inv_n,
        ess_is=_compute_ess(w_is),
        ess_tis=_compute_ess(w_tis),
        ppo_clips=ppo_clips,
        tis_clips=tis_clips,
        ice_oob=ice_oob,
    )


def _summarize_estimator(
    vals: Sequence[float], true_grad: float
) -> tuple[float, float, float]:
    mean_v = sum(vals) / len(vals)
    bias = mean_v - true_grad
    var = sum((v - mean_v) ** 2 for v in vals) / len(vals)
    mse = sum((v - true_grad) ** 2 for v in vals) / len(vals)
    return bias, math.sqrt(var), mse


def evaluate_staleness_estimators(
    staleness: int,
    config: StalenessEvalConfig | None = None,
) -> StalenessEstimatorResult:
    """Evaluate Unclipped IS, Coupled PPO, Decoupled TIS, and IcePop at lag s."""
    cfg = StalenessEvalConfig() if config is None else config
    _validate_staleness_inputs(staleness, cfg)
    pol = _build_calibrated_policies(staleness, cfg)

    rng = random.Random(cfg.seed + staleness * 97)  # noqa: S311  # Monte Carlo PRNG.
    trials = [_run_staleness_trial(pol, cfg, rng) for _ in range(cfg.num_trials)]
    total_samples = cfg.num_trials * cfg.batch_tokens

    is_bias, is_std, is_mse = _summarize_estimator(
        [t.g_is for t in trials], pol.true_grad
    )
    ppo_bias, ppo_std, ppo_mse = _summarize_estimator(
        [t.g_ppo for t in trials], pol.true_grad
    )
    tis_bias, tis_std, tis_mse = _summarize_estimator(
        [t.g_tis for t in trials], pol.true_grad
    )
    ice_bias, ice_std, ice_mse = _summarize_estimator(
        [t.g_ice for t in trials], pol.true_grad
    )

    return StalenessEstimatorResult(
        staleness=staleness,
        target_kl=pol.target_kl,
        realized_kl_behav_to_prox=pol.realized_kl_1,
        realized_kl_prox_to_curr=pol.realized_kl_2,
        chi2_divergence=pol.chi2_exact,
        true_gradient=pol.true_grad,
        unclipped_is_bias=is_bias,
        unclipped_is_std=is_std,
        unclipped_is_mse=is_mse,
        unclipped_is_ess=sum(t.ess_is for t in trials) / len(trials),
        coupled_ppo_bias=ppo_bias,
        coupled_ppo_std=ppo_std,
        coupled_ppo_mse=ppo_mse,
        coupled_ppo_clipfrac=sum(t.ppo_clips for t in trials) / total_samples,
        decoupled_tis_bias=tis_bias,
        decoupled_tis_std=tis_std,
        decoupled_tis_mse=tis_mse,
        decoupled_tis_ess=sum(t.ess_tis for t in trials) / len(trials),
        decoupled_tis_clipfrac=sum(t.tis_clips for t in trials) / total_samples,
        decoupled_icepop_bias=ice_bias,
        decoupled_icepop_std=ice_std,
        decoupled_icepop_mse=ice_mse,
        decoupled_icepop_oob_ratio=sum(t.ice_oob for t in trials) / total_samples,
    )


def simulate_sequence_vs_token_is(
    seq_length: int,
    per_token_logprob_std: float = 0.03,
    tis_cap: float = 2.0,
    num_sequences: int = 512,
    seed: int = 2026,
) -> SequenceVsTokenISResult:
    """Compare token-level vs sequence-level IS collapse under s=0 logprob noise.

    Models BF16/FP8 rollout vs FSDP/Megatron train logprob discrepancy where each
    token's log-ratio ``log(pi_train / pi_rollout) ~ Normal(-0.5*sigma^2, sigma^2)``
    so ``E[exp(log_ratio)] == 1.0``. Uses the non-negative centered sample chi2
    estimator ``mean((w - 1)^2)``.
    """
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}")
    _require_finite("per_token_logprob_std", per_token_logprob_std)
    _require_finite("tis_cap", tis_cap)
    if per_token_logprob_std < 0.0:
        raise ValueError(
            f"per_token_logprob_std must be non-negative, got {per_token_logprob_std}"
        )
    if tis_cap <= 0.0:
        raise ValueError(f"tis_cap must be positive, got {tis_cap}")
    if num_sequences <= 0:
        raise ValueError(f"num_sequences must be positive, got {num_sequences}")

    rng = random.Random(seed + seq_length)  # noqa: S311  # Monte Carlo PRNG.
    mu = -0.5 * per_token_logprob_std * per_token_logprob_std

    token_raw: list[float] = []
    token_tis: list[float] = []
    seq_raw: list[float] = []
    seq_tis: list[float] = []
    seq_above_cap = 0

    for _ in range(num_sequences):
        seq_log_sum = 0.0
        for _ in range(seq_length):
            lr = rng.gauss(mu, per_token_logprob_std)
            seq_log_sum += lr
            lr_safe = max(-SAFETY_LOG_BOUND, min(SAFETY_LOG_BOUND, lr))
            w_tok = math.exp(lr_safe)
            token_raw.append(w_tok)
            token_tis.append(min(tis_cap, w_tok))
        seq_lr_safe = max(-SAFETY_LOG_BOUND, min(SAFETY_LOG_BOUND, seq_log_sum))
        w_seq = math.exp(seq_lr_safe)
        seq_raw.append(w_seq)
        seq_tis.append(min(tis_cap, w_seq))
        if w_seq > tis_cap:
            seq_above_cap += 1

    tok_chi2 = sum((w - 1.0) ** 2 for w in token_raw) / len(token_raw)
    seq_chi2 = sum((w - 1.0) ** 2 for w in seq_raw) / len(seq_raw)

    return SequenceVsTokenISResult(
        seq_length=seq_length,
        per_token_logprob_std=per_token_logprob_std,
        token_is_ess=_compute_ess(token_raw),
        token_tis_ess=_compute_ess(token_tis),
        token_chi2=tok_chi2,
        seq_is_ess=_compute_ess(seq_raw),
        seq_tis_ess=_compute_ess(seq_tis),
        seq_chi2=seq_chi2,
        seq_fraction_above_cap=seq_above_cap / num_sequences,
    )


def _canonical_to_dict(s: CanonicalStepStats) -> CanonicalStatsDict:
    return {
        "num_prompts": s.num_prompts,
        "group_size": s.group_size,
        "num_trajectories": s.num_trajectories,
        "median_length": s.median_length,
        "p95_length": s.p95_length,
        "mean_length": s.mean_length,
        "max_length": s.max_length,
        "total_tokens": s.total_tokens,
        "slot_utilization": s.slot_utilization,
        "gpu_waste_fraction": s.gpu_waste_fraction,
        "tail_after_p95_ticks": s.tail_after_p95_ticks,
        "tail_after_p95_time_fraction": s.tail_after_p95_time_fraction,
    }


def _pipeline_result_to_dict(r: PipelineSimResult) -> PipelineResultDict:
    return {
        "strategy": r.strategy,
        "steps_completed": r.steps_completed,
        "total_ticks": r.total_ticks,
        "throughput_steps_per_10k_ticks": r.throughput_steps_per_10k_ticks,
        "rollout_slot_utilization": r.rollout_slot_utilization,
        "rollout_bubble_fraction": r.rollout_bubble_fraction,
        "wasted_token_fraction": r.wasted_token_fraction,
        "mean_completed_length": r.mean_completed_length,
        "population_mean_length": r.population_mean_length,
        "length_bias_ratio": r.length_bias_ratio,
        "staleness_mean": r.staleness_mean,
        "staleness_max": r.staleness_max,
        "staleness_histogram": dict(r.staleness_histogram),
        "mixed_policy_fraction": r.mixed_policy_fraction,
        "dropped_groups": r.dropped_groups,
    }


def _staleness_to_dict(r: StalenessEstimatorResult) -> StalenessResultDict:
    return {
        "staleness": r.staleness,
        "target_kl": r.target_kl,
        "realized_kl_behav_to_prox": r.realized_kl_behav_to_prox,
        "realized_kl_prox_to_curr": r.realized_kl_prox_to_curr,
        "chi2_divergence": r.chi2_divergence,
        "true_gradient": r.true_gradient,
        "unclipped_is_bias": r.unclipped_is_bias,
        "unclipped_is_std": r.unclipped_is_std,
        "unclipped_is_mse": r.unclipped_is_mse,
        "unclipped_is_ess": r.unclipped_is_ess,
        "coupled_ppo_bias": r.coupled_ppo_bias,
        "coupled_ppo_std": r.coupled_ppo_std,
        "coupled_ppo_mse": r.coupled_ppo_mse,
        "coupled_ppo_clipfrac": r.coupled_ppo_clipfrac,
        "decoupled_tis_bias": r.decoupled_tis_bias,
        "decoupled_tis_std": r.decoupled_tis_std,
        "decoupled_tis_mse": r.decoupled_tis_mse,
        "decoupled_tis_ess": r.decoupled_tis_ess,
        "decoupled_tis_clipfrac": r.decoupled_tis_clipfrac,
        "decoupled_icepop_bias": r.decoupled_icepop_bias,
        "decoupled_icepop_std": r.decoupled_icepop_std,
        "decoupled_icepop_mse": r.decoupled_icepop_mse,
        "decoupled_icepop_oob_ratio": r.decoupled_icepop_oob_ratio,
    }


def _seq_vs_token_to_dict(r: SequenceVsTokenISResult) -> SeqVsTokenDict:
    return {
        "seq_length": r.seq_length,
        "per_token_logprob_std": r.per_token_logprob_std,
        "token_is_ess": r.token_is_ess,
        "token_tis_ess": r.token_tis_ess,
        "token_chi2": r.token_chi2,
        "seq_is_ess": r.seq_is_ess,
        "seq_tis_ess": r.seq_tis_ess,
        "seq_chi2": r.seq_chi2,
        "seq_fraction_above_cap": r.seq_fraction_above_cap,
    }


def run_exercise1_suite() -> Exercise1SuiteDict:
    """Run the Exercise 1 canonical & heavy-tail rollout mitigation benchmark."""
    canonical_stats = analyze_canonical_sync_step(build_canonical_64_prompt_groups())
    heavy_groups = build_heavy_tail_prompt_groups(
        num_prompts=2048,
        group_size=8,
        seed=42,
        straggler_prob=0.015,
        max_length=16000,
    )
    config = PipelineSimConfig(
        batch_prompts=64,
        group_size=8,
        rollout_slots=512,
        train_ticks=1000,
        sync_ticks=150,
        num_steps=20,
    )

    strategies: list[PipelineSimResult] = [
        simulate_sync_barrier(heavy_groups, config),
        simulate_oversample_cancel(heavy_groups, config, oversample_factor=1.25),
        simulate_oversample_cancel(heavy_groups, config, oversample_factor=1.50),
        simulate_partial_rollout(
            heavy_groups, config, prefetch_factor=1.50, resume_prefill_ratio=0.05
        ),
        simulate_async_bounded_staleness(
            heavy_groups, config, max_staleness=0, strategy="wait", prefetch_factor=1.0
        ),
        simulate_async_bounded_staleness(
            heavy_groups, config, max_staleness=1, strategy="wait", prefetch_factor=2.0
        ),
        simulate_async_bounded_staleness(
            heavy_groups, config, max_staleness=2, strategy="wait", prefetch_factor=2.0
        ),
        simulate_async_bounded_staleness(
            heavy_groups, config, max_staleness=4, strategy="wait", prefetch_factor=2.5
        ),
        simulate_async_bounded_staleness(
            heavy_groups, config, max_staleness=2, strategy="drop", prefetch_factor=2.0
        ),
    ]

    flat_heavy = sorted(length for grp in heavy_groups for length in grp)
    cfg_dict: PipelineConfigDict = {
        "batch_prompts": config.batch_prompts,
        "group_size": config.group_size,
        "rollout_slots": config.rollout_slots,
        "train_ticks": config.train_ticks,
        "sync_ticks": config.sync_ticks,
        "num_steps": config.num_steps,
    }
    return {
        "canonical_64_prompts": _canonical_to_dict(canonical_stats),
        "workload_summary": {
            "num_prompts": len(heavy_groups),
            "group_size": config.group_size,
            "num_trajectories": len(flat_heavy),
            "median_length": _percentile(flat_heavy, 50.0),
            "p95_length": _percentile(flat_heavy, 95.0),
            "mean_length": sum(flat_heavy) / len(flat_heavy),
            "max_length": flat_heavy[-1],
            "config": cfg_dict,
        },
        "strategies": [_pipeline_result_to_dict(res) for res in strategies],
    }


def run_exercise2_suite() -> Exercise2SuiteDict:
    """Run the Exercise 2 off-policy staleness & TIS/PPO estimator benchmark."""
    eval_cfg = StalenessEvalConfig(
        kl_per_step=0.05,
        precision_kl=0.001,
        minibatch_kl=0.002,
        clip_eps=0.2,
        tis_cap=2.0,
        icepop_bounds=(0.5, 2.0),
        vocab_size=64,
        batch_tokens=256,
        num_trials=400,
        seed=1004,
    )
    staleness_sweep = [
        _staleness_to_dict(evaluate_staleness_estimators(staleness=s, config=eval_cfg))
        for s in (0, 1, 2, 4, 8)
    ]
    seq_vs_token = [
        _seq_vs_token_to_dict(
            simulate_sequence_vs_token_is(
                seq_length=length,
                per_token_logprob_std=0.03,
                tis_cap=2.0,
                num_sequences=512,
                seed=2026,
            )
        )
        for length in (128, 512, 1000, 4000)
    ]
    return {
        "staleness_sweep": staleness_sweep,
        "sequence_vs_token_precision_mismatch": seq_vs_token,
    }
