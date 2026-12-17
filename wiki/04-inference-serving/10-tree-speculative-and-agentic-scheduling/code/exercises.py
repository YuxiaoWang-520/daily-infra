"""Exercise contracts and data models for Section 04.10.

Covers:
1. EAGLE-2 style dynamic draft tree construction (expansion + reranking),
   Tree Attention topological masks (`FULL_MASK` / `QLEN_ONLY` / `BITPACKING`),
   lossless target-only tree verification vs buggy independent verification,
   and non-contiguous accepted KV slot compaction.
2. Tree verification Roofline ridge-point analysis and async agentic
   tool-wait scheduling with `OnPreemptionStoreHandler` `committed_cap` safety.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

TreeVerifyMode = Literal["target_only_tree", "buggy_naive_independent_tree"]
RooflineRegime = Literal["memory_bound", "compute_bound"]
StoreTriggerMode = Literal["none", "on_preemption"]
ToolWaitPolicyMode = Literal["pin_hbm", "offload_on_preemption", "recompute_on_preempt"]
CandidateProposer = Callable[[tuple[int, ...], int], Sequence[tuple[int, float]]]


@dataclass(frozen=True)
class TreeNode:
    """One node in a flattened speculative verification tree."""

    node_idx: int
    parent_idx: int
    depth: int
    token_id: int
    step_prob: float
    path_value: float


@dataclass(frozen=True)
class DynamicDraftTree:
    """Flattened connected draft tree with parent-to-children adjacency."""

    nodes: tuple[TreeNode, ...]
    children: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class TreeAttentionLayout:
    """Flattened RoPE positions and three Tree Attention mask encodings."""

    positions: tuple[int, ...]
    qlen_mask: tuple[tuple[bool, ...], ...]
    full_mask: tuple[tuple[bool, ...], ...]
    bitpacked_mask: tuple[int, ...]
    full_mask_bytes: int
    qlen_mask_bytes: int
    bitpacked_mask_bytes: int


@dataclass(frozen=True)
class TreeVerifyStepResult:
    """Outcome of verifying one draft tree against target distributions."""

    accepted_indices: tuple[int, ...]
    accepted_tokens: tuple[int, ...]
    bonus_token: int
    emitted_tokens: tuple[int, ...]
    num_accepted_drafts: int


@dataclass(frozen=True)
class KVCompactionResult:
    """Result of moving accepted non-contiguous tree KV slots to the front."""

    compacted_slots: tuple[int, ...]
    freed_slots: tuple[int, ...]
    move_count: int
    compacted_kv: dict[int, str]


@dataclass(frozen=True)
class HardwareSpec:
    """Hardware and model specification for Roofline evaluation."""

    target_params: float
    bytes_per_param: int
    effective_tflops: float
    effective_bw_gbps: float
    draft_param_ratio: float
    kv_bytes_per_req: float = 0.0


@dataclass(frozen=True)
class TreeRooflinePoint:
    """Single batch-size Roofline evaluation for tree verification."""

    batch_size: int
    tree_nodes: int
    verify_tokens: int
    baseline_ms: float
    verify_ms: float
    draft_ms: float
    speedup: float
    baseline_tps: float
    tree_tps: float
    verify_regime: RooflineRegime


@dataclass(frozen=True)
class AgenticTurnWorkload:
    """One request's multi-turn agentic execution profile."""

    req_id: str
    prompt_tokens: int
    turn1_decode_tokens: int
    tool_wait_steps: int
    turn2_decode_tokens: int
    step_accept_tokens: int
    spec_draft_k: int
    start_step: int = 0


@dataclass(frozen=True)
class AgenticScheduleConfig:
    """Configuration for async agentic scheduling and preemption KV offload."""

    kv_budget_blocks: int
    block_size: int
    async_scheduling: bool
    grammar_constrained: bool
    store_trigger: StoreTriggerMode
    guard_committed_cap: bool
    pin_during_tool_wait: bool
    offload_bw_gbps: float = 32.0
    prefill_tps: float = 8000.0
    kv_bytes_per_token: int = 131072


@dataclass(frozen=True)
class ToolWaitPolicyDecision:
    """Analytical policy summary for pinning vs preemption offload vs recompute."""

    reload_ms: float
    recompute_ms: float
    offload_beats_recompute: bool
    hbm_slot_capacity: int
    max_safe_pin_wait_s: float
    recommended_policy: ToolWaitPolicyMode


@dataclass(frozen=True)
class AgenticSimResult:
    """Aggregated telemetry from simulating async agentic tool-wait steps."""

    completed_turns: int
    preemptions: int
    async_spec_bubbles: int
    grammar_deferred_stalls: int
    leaked_draft_tokens: int
    offloaded_blocks: int
    recomputed_tokens: int
    total_step_ms: float
    turn_resume_ttft_ms: float


def build_dynamic_draft_tree(
    root_token: int,
    proposer: CandidateProposer,
    topk: int,
    num_steps: int,
    max_verify_nodes: int,
) -> DynamicDraftTree:
    """Build an EAGLE-2 style dynamic draft tree via expansion and reranking."""
    raise NotImplementedError("Implement build_dynamic_draft_tree in answers.py")


def build_tree_attention_mask(
    nodes: Sequence[TreeNode],
    prefix_len: int,
) -> TreeAttentionLayout:
    """Construct tree RoPE positions and FULL / QLEN_ONLY / BITPACKED masks."""
    raise NotImplementedError("Implement build_tree_attention_mask in answers.py")


def verify_tree_lossless(
    tree: DynamicDraftTree,
    target_probs_per_node: Sequence[Sequence[float]],
    rng: random.Random,
    *,
    mode: TreeVerifyMode = "target_only_tree",
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> TreeVerifyStepResult:
    """Verify a draft tree using SGLang target-only traversal or a buggy baseline."""
    raise NotImplementedError("Implement verify_tree_lossless in answers.py")


def compact_accepted_kv_slots(
    verify_slot_ids: Sequence[int],
    accepted_indices: Sequence[int],
    kv_store: dict[int, str],
) -> KVCompactionResult:
    """Compact accepted non-contiguous tree KV slots to the contiguous front."""
    raise NotImplementedError("Implement compact_accepted_kv_slots in answers.py")


def evaluate_tree_verify_roofline(
    spec: HardwareSpec,
    batch_size: int,
    tree_nodes: int,
    draft_steps: int,
    draft_topk: int,
    expected_accept_len: float,
) -> TreeRooflinePoint:
    """Evaluate Roofline latency, speedup, and compute/memory regime for a tree."""
    raise NotImplementedError("Implement evaluate_tree_verify_roofline in answers.py")


def find_tree_crossover_batch_size(
    spec: HardwareSpec,
    tree_nodes: int,
    draft_steps: int,
    draft_topk: int,
    expected_accept_len: float,
    max_batch_size: int = 256,
) -> int | None:
    """Return smallest batch_size where tree verification speedup drops below 1.0."""
    raise NotImplementedError("Implement find_tree_crossover_batch_size in answers.py")


def simulate_async_agentic_schedule(
    workloads: Sequence[AgenticTurnWorkload],
    config: AgenticScheduleConfig,
) -> AgenticSimResult:
    """Simulate async placeholders, grammar stalls, and tool-wait offload."""
    raise NotImplementedError("Implement simulate_async_agentic_schedule in answers.py")


def evaluate_tool_wait_breakeven(
    context_tokens: int,
    kv_bytes_per_token: int,
    offload_bw_gbps: float,
    prefill_tps: float,
    tool_wait_s: float,
    io_setup_ms: float = 0.05,
    hbm_capacity_bytes: int = 60 * 1024**3,
    arrival_rate_rps: float = 2.0,
) -> ToolWaitPolicyDecision:
    """Evaluate reload vs recompute latency and Little's Law pin capacity."""
    raise NotImplementedError("Implement evaluate_tool_wait_breakeven in answers.py")
