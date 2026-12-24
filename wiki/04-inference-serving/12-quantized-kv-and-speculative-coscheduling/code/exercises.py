"""Exercise scaffolding for 04.12: Quantized KV Cache and Speculative Decoding Co-Scheduling.

Pure Python 3.9+ standard-library starter templates for two CPU-runnable
engineering exercises covering dual-boundary Roofline scheduling, SGLang-style
EMA adaptive step control, NVFP4 draft lm_head compression, and vLLM-style
cost-model draft budget optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class HardwareSpec:
    """Effective hardware compute and memory-bandwidth parameters."""

    name: str
    peak_bf16_tflops: float
    hbm_bandwidth_gbps: float
    kv_hbm_budget_gib: float
    fp8_compute_mult: float = 2.0
    fp4_compute_mult: float = 4.0
    fp8_kv_dequant_overhead: float = 0.05
    nvfp4_kv_dequant_overhead: float = 0.18


@dataclass(frozen=True)
class ModelServingSpec:
    """Target + draft serving configuration on one tensor-parallel rank."""

    name: str
    num_params_b: float
    weight_bytes_per_param: float
    weight_compute_mult: float
    num_layers: int
    num_kv_heads_per_rank: int
    num_q_heads_per_rank: int
    head_dim: int
    kv_format: str
    draft_param_ratio: float = 0.05
    draft_kv_budget_tokens: Optional[int] = None


@dataclass(frozen=True)
class SpecScheduleCandidate:
    """One candidate speculative decoding shape (AR, chain, or tree)."""

    name: str
    draft_steps: int
    verify_nodes: int
    expected_accept_tokens: float


@dataclass(frozen=True)
class DualBoundaryPoint:
    """Evaluated Roofline latency, throughput, and bottleneck breakdown."""

    candidate_name: str
    batch_size: int
    seq_len: int
    kv_bytes_per_token: int
    max_feasible_batch: int
    feasible: bool
    weight_read_ms: float
    kv_read_ms: float
    verify_mem_ms: float
    verify_comp_ms: float
    draft_ms: float
    verify_ms: float
    step_ms: float
    throughput_tok_per_s: float
    speedup_vs_ar: float
    bottleneck: str


@dataclass(frozen=True)
class AdaptiveSlotConfig:
    """Configuration for one SGLang-style per-batch-size AdaptiveStepSlot."""

    candidate_steps: Tuple[int, ...]
    ema_alpha: float = 0.2
    update_interval: int = 5
    warmup_batches: int = 10
    down_hysteresis: float = -0.25
    up_hysteresis: float = 0.0
    ceiling_coeff: float = 0.0


@dataclass(frozen=True)
class AdaptiveStepTraceItem:
    """One step observation from AdaptiveStepSlot simulation."""

    step_idx: int
    batch_avg_accept: float
    ema_accept_len: float
    selected_steps: int
    switched: bool


@dataclass(frozen=True)
class NVFP4QuantResult:
    """Result of block-16 NVFP4 quantization + nibble packing."""

    rows: int
    cols: int
    global_scale: float
    packed_bytes: int
    scale_bytes: int
    total_bytes: int
    bf16_bytes: int
    compression_ratio: float
    rel_l2_error: float


@dataclass(frozen=True)
class AdaptiveBudgetDecision:
    """Result of vLLM-style cost-model draft budget optimization."""

    draft_budget: int
    best_tokens_per_ms: float
    admitted_drafts_per_req: Tuple[int, ...]
    estimated_accepted_tokens: float
    estimated_step_cost_ms: float


def compute_kv_bytes_per_token(
    num_layers: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    kv_format: str,
) -> int:
    """Return total KV bytes per token on one TP rank for the given KV format.

    Supported formats: ``bf16``, ``fp8``, ``fp8_per_token_head``, ``nvfp4``.
    """
    raise NotImplementedError("Implement compute_kv_bytes_per_token in answers.py")


def evaluate_dual_boundary_step(
    hw: HardwareSpec,
    model: ModelServingSpec,
    candidate: SpecScheduleCandidate,
    batch_size: int,
    seq_len: int,
) -> DualBoundaryPoint:
    """Evaluate memory, compute, capacity feasibility, and speedup for (B, S)."""
    raise NotImplementedError("Implement evaluate_dual_boundary_step in answers.py")


def find_optimal_spec_config(
    hw: HardwareSpec,
    model: ModelServingSpec,
    candidates: Sequence[SpecScheduleCandidate],
    batch_size: int,
    seq_len: int,
) -> DualBoundaryPoint:
    """Pick the feasible speculative configuration maximizing throughput at (B, S)."""
    raise NotImplementedError("Implement find_optimal_spec_config in answers.py")


def simulate_adaptive_ema_controller(
    initial_steps: int,
    slot_cfg: AdaptiveSlotConfig,
    observed_accepts_per_batch: Sequence[Sequence[int]],
) -> List[AdaptiveStepTraceItem]:
    """Simulate SGLang-style AdaptiveStepSlot EMA updates and hysteresis switching."""
    raise NotImplementedError(
        "Implement simulate_adaptive_ema_controller in answers.py"
    )


def quantize_nvfp4_block16(
    weight: Sequence[Sequence[float]],
) -> Tuple[List[List[int]], List[List[float]], NVFP4QuantResult]:
    """Quantize a [N, K] weight matrix to NVFP4 (block=16, FP8 E4M3 block scale)."""
    raise NotImplementedError("Implement quantize_nvfp4_block16 in answers.py")


def optimize_vllm_adaptive_draft_budget(
    num_non_draft_tokens: Sequence[int],
    scheduled_drafts: Sequence[int],
    confidences: Sequence[Sequence[float]],
    kv_lens: Sequence[int],
    draft_cost_ms: float,
    verify_cost_table: Sequence[float],
    kv_cost_ms_per_token: float,
    max_total_logits: int,
    num_bonus_tokens: int = 1,
) -> AdaptiveBudgetDecision:
    """Solve vLLM AdaptiveVerificationManager optimal draft budget and per-req split."""
    raise NotImplementedError(
        "Implement optimize_vllm_adaptive_draft_budget in answers.py"
    )


def simulate_quantized_draft_acceptance(
    target_probs: Sequence[float],
    draft_probs: Sequence[float],
    num_trials: int,
    seed: int = 42,
    *,
    quantized_target_probs: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Verify distribution fidelity and acceptance rate under draft vs target quant."""
    raise NotImplementedError(
        "Implement simulate_quantized_draft_acceptance in answers.py"
    )
