"""Starter stubs and shared data models for Section 11.01 CPU Triton exercises."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

ParamKind = Literal["tensor", "int", "float", "bool", "constexpr"]

ALLOWED_PARAM_KINDS: frozenset[str] = frozenset({"tensor", "int", "float", "bool", "constexpr"})
ALLOWED_TENSOR_DTYPES: frozenset[str] = frozenset(
    {"fp16", "bf16", "fp32", "fp64", "int8", "uint8", "int32", "int64", "fp8e4nv", "fp8e5"}
)
PAIR_LEN = 2
WARP_SIZE = 32
MAX_VECTOR_BYTES = 16
DIVISIBILITY_ALIGNMENT = 16
BITS_PER_BYTE = 8
DEFAULT_CACHE_LINE_BYTES = 128
DEFAULT_SECTOR_BYTES = 32
HIGH_TAIL_WASTE_THRESHOLD = 0.20
LOW_WAVE_EFFICIENCY_THRESHOLD = 0.75
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
UINT64_MAX = 2**64 - 1


@dataclass(frozen=True)
class BlockedLayoutConfig:
    """TTGIR #ttg.blocked layout parameters for a 2D tensor tile."""

    size_per_thread: tuple[int, int]
    threads_per_warp: tuple[int, int]
    warps_per_cta: tuple[int, int]
    order: tuple[int, int] = (1, 0)


@dataclass(frozen=True)
class ThreadElementOwnership:
    """Logical (row, col) coordinates owned by one (warp_id, lane_id) thread."""

    warp_id: int
    lane_id: int
    elements: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class BlockedLayoutOwnership:
    """Complete mapping between (warp_id, lane_id) and 2D tile coordinates."""

    tensor_shape: tuple[int, int]
    cta_tile_shape: tuple[int, int]
    repetitions: tuple[int, int]
    num_warps: int
    threads_per_cta: int
    owner_grid: tuple[tuple[tuple[int, int], ...], ...]
    thread_elements: tuple[ThreadElementOwnership, ...]


@dataclass(frozen=True)
class CoalescingMemorySpec:
    """Memory strides, element size, base offset, and cache granularity for coalescing analysis."""

    row_stride: int
    col_stride: int
    elem_bytes: int
    base_byte_offset: int = 0
    cache_line_bytes: int = DEFAULT_CACHE_LINE_BYTES
    sector_bytes: int = DEFAULT_SECTOR_BYTES


@dataclass(frozen=True)
class CoalescingReport:
    """Global-memory vectorization and cache-line coalescing metrics for a 2D tile load."""

    tensor_shape: tuple[int, int]
    elem_bytes: int
    vector_width: int
    load_instruction_name: str
    instructions_per_warp: int
    total_warp_instructions: int
    total_cache_line_transactions: int
    total_sector_transactions: int
    useful_bytes: int
    cache_line_efficiency: float
    sector_efficiency: float


@dataclass(frozen=True)
class L2SwizzleAnalysis:
    """Wave-level L2 tile reuse metrics for a 2D GEMM program launch grid."""

    num_pid_m: int
    num_pid_n: int
    num_k_tiles: int
    group_size_m: int
    wave_size: int
    total_programs: int
    first_wave_pids: tuple[tuple[int, int], ...]
    first_wave_unique_a_tiles: int
    first_wave_unique_b_tiles: int
    first_wave_logical_tile_loads: int
    first_wave_unique_hbm_tile_loads: int
    first_wave_l2_hit_rate: float
    avg_wave_unique_hbm_tile_loads: float
    overall_l2_hit_rate: float


@dataclass(frozen=True)
class MatmulSimSpec:
    """Shape, stride, tile, swizzle, and masking specification for 2D Triton matmul."""

    m: int
    n: int
    k: int
    stride_am: int
    stride_ak: int
    stride_bk: int
    stride_bn: int
    block_m: int
    block_n: int
    block_k: int
    group_size_m: int = 1
    wave_size: int = 8
    use_mask: bool = True
    other: float = 0.0


@dataclass(frozen=True)
class MatmulSimulationResult:
    """Exact CPU simulation output of Triton Block-SPMD 2D matmul programs."""

    m: int
    n: int
    k: int
    num_pid_m: int
    num_pid_n: int
    total_programs: int
    program_order: tuple[tuple[int, int], ...]
    output: tuple[tuple[float, ...], ...]
    masked_a_lanes: int
    masked_b_lanes: int
    masked_c_lanes: int
    l2_swizzle: L2SwizzleAnalysis


@dataclass(frozen=True)
class KernelParamSpec:
    """Signature specification for one Triton @triton.jit parameter."""

    name: str
    kind: ParamKind
    do_not_specialize: bool = False
    do_not_specialize_on_alignment: bool = False


@dataclass(frozen=True)
class TensorArg:
    """Runtime tensor descriptor passed to a Triton JIT kernel."""

    dtype: str
    data_ptr: int
    is_const: bool = False


@dataclass(frozen=True)
class LaunchOptions:
    """Triton compilation launch options included in the JIT cache key."""

    num_warps: int = 4
    num_stages: int = 3
    num_ctas: int = 1
    maxnreg: int | None = None


@dataclass(frozen=True)
class SpecializationResult:
    """Triton JIT specialization key, signature, constexprs, and divisibility attributes."""

    signature: tuple[tuple[str, str], ...]
    specialization_entries: tuple[tuple[str, object], ...]
    constexprs: tuple[tuple[int, object], ...]
    divisibility_attrs: tuple[tuple[int, int], ...]
    cache_key_repr: str
    cache_key_sha256: str


@dataclass(frozen=True)
class RecompilationTrace:
    """JIT cache hit/miss statistics across a sequence of kernel invocations."""

    total_calls: int
    unique_compilations: int
    cache_hits: int
    recompilation_indices: tuple[int, ...]
    cache_keys: tuple[str, ...]


@dataclass(frozen=True)
class SMHardwareSpec:
    """Physical SM resource limits for GPU occupancy analysis."""

    name: str
    sm_count: int
    max_regs_per_sm: int
    max_regs_per_thread: int
    max_warps_per_sm: int
    max_ctas_per_sm: int
    max_smem_bytes_per_sm: int
    max_smem_bytes_per_cta: int
    max_warps_per_cta: int = 32
    num_sm_partitions: int = 4
    warp_size: int = WARP_SIZE
    reg_alloc_granularity_per_warp: int = 256
    smem_alloc_granularity_bytes: int = 128


A100_SM80 = SMHardwareSpec(
    name="A100-SM80",
    sm_count=108,
    max_regs_per_sm=65536,
    max_regs_per_thread=255,
    max_warps_per_sm=64,
    max_ctas_per_sm=32,
    max_smem_bytes_per_sm=167936,
    max_smem_bytes_per_cta=166912,
)

H100_SM90 = SMHardwareSpec(
    name="H100-SM90",
    sm_count=132,
    max_regs_per_sm=65536,
    max_regs_per_thread=255,
    max_warps_per_sm=64,
    max_ctas_per_sm=32,
    max_smem_bytes_per_sm=233472,
    max_smem_bytes_per_cta=232448,
)


@dataclass(frozen=True)
class LaunchGeometrySpec:
    """Problem shape, tile size, warps, registers, shared memory, and optional maxnreg cap."""

    m: int
    n: int
    block_m: int
    block_n: int
    num_warps: int
    regs_per_thread: int
    smem_bytes_per_cta: int
    maxnreg: int | None = None


@dataclass(frozen=True)
class LaunchGeometryReport:
    """Grid geometry, tail waste, SM occupancy limiters, and diagnostics for a Triton config."""

    sm_name: str
    grid_m: int
    grid_n: int
    total_ctas: int
    logical_elements: int
    launched_elements: int
    tail_waste_ratio: float
    threads_per_cta: int
    effective_regs_per_thread: int
    regs_per_cta: int
    smem_bytes_aligned: int
    ctas_by_warps: int
    ctas_by_regs: int
    ctas_by_smem: int
    ctas_by_cta_slot: int
    active_ctas_per_sm: int
    active_warps_per_sm: int
    theoretical_occupancy: float
    limiters: tuple[str, ...]
    full_gpu_wave_ctas: int
    wave_count: float
    wave_quantization_efficiency: float
    register_spill_risk: bool
    diagnostics: tuple[str, ...]


def compute_swizzled_pid(
    pid: int,
    num_pid_m: int,
    num_pid_n: int,
    group_size_m: int,
) -> tuple[int, int]:
    """Map a 1D Triton program_id to 2D (pid_m, pid_n) with L2 cache super-grouping."""
    raise NotImplementedError("Implement compute_swizzled_pid in Exercise 1.")


def analyze_l2_swizzle_waves(
    num_pid_m: int,
    num_pid_n: int,
    num_k_tiles: int,
    group_size_m: int,
    wave_size: int,
) -> L2SwizzleAnalysis:
    """Quantify wave-level L2 tile reuse for a 2D GEMM launch grid under GROUP_SIZE_M swizzling."""
    raise NotImplementedError("Implement analyze_l2_swizzle_waves in Exercise 1.")


def simulate_triton_2d_matmul_programs(
    a_buffer: Sequence[float],
    b_buffer: Sequence[float],
    spec: MatmulSimSpec,
) -> MatmulSimulationResult:
    """Simulate Triton 2D matmul programs with exact pointer arithmetic, masking, and swizzling."""
    raise NotImplementedError("Implement simulate_triton_2d_matmul_programs in Exercise 1.")


def map_blocked_layout_ownership(
    tensor_shape: tuple[int, int],
    layout: BlockedLayoutConfig,
) -> BlockedLayoutOwnership:
    """Compute exact (warp_id, lane_id) -> (row, col) ownership for TTGIR #ttg.blocked."""
    raise NotImplementedError("Implement map_blocked_layout_ownership in Exercise 1.")


def evaluate_coalesced_transactions(
    tensor_shape: tuple[int, int],
    layout: BlockedLayoutConfig,
    memory: CoalescingMemorySpec,
) -> CoalescingReport:
    """Count warp load instructions, 128B cache-line transactions, and 32B sectors for a tile."""
    raise NotImplementedError("Implement evaluate_coalesced_transactions in Exercise 1.")


def compute_jit_specialization_key(
    params: Sequence[KernelParamSpec],
    call_args: Sequence[object],
    launch_options: LaunchOptions | None = None,
) -> SpecializationResult:
    """Compute Triton JIT specialization key, constexprs, and tt.divisibility attributes."""
    raise NotImplementedError("Implement compute_jit_specialization_key in Exercise 2.")


def count_jit_recompilations(
    params: Sequence[KernelParamSpec],
    call_sequence: Sequence[Sequence[object]],
    launch_options_sequence: Sequence[LaunchOptions] | None = None,
) -> RecompilationTrace:
    """Count unique Triton JIT compilations and cache hits across a sequence of kernel calls."""
    raise NotImplementedError("Implement count_jit_recompilations in Exercise 2.")


def analyze_launch_geometry(
    config: LaunchGeometrySpec,
    sm_spec: SMHardwareSpec | None = None,
) -> LaunchGeometryReport:
    """Analyze Triton launch grid, tail waste, SM occupancy limiters, and wave quantization."""
    raise NotImplementedError("Implement analyze_launch_geometry in Exercise 2.")


__all__ = [
    "A100_SM80",
    "ALLOWED_PARAM_KINDS",
    "ALLOWED_TENSOR_DTYPES",
    "BITS_PER_BYTE",
    "BlockedLayoutConfig",
    "BlockedLayoutOwnership",
    "CoalescingMemorySpec",
    "CoalescingReport",
    "DEFAULT_CACHE_LINE_BYTES",
    "DEFAULT_SECTOR_BYTES",
    "DIVISIBILITY_ALIGNMENT",
    "H100_SM90",
    "HIGH_TAIL_WASTE_THRESHOLD",
    "INT32_MAX",
    "INT32_MIN",
    "INT64_MAX",
    "INT64_MIN",
    "KernelParamSpec",
    "L2SwizzleAnalysis",
    "LaunchGeometryReport",
    "LaunchGeometrySpec",
    "LaunchOptions",
    "LOW_WAVE_EFFICIENCY_THRESHOLD",
    "MAX_VECTOR_BYTES",
    "MatmulSimSpec",
    "MatmulSimulationResult",
    "PAIR_LEN",
    "ParamKind",
    "RecompilationTrace",
    "SMHardwareSpec",
    "SpecializationResult",
    "TensorArg",
    "ThreadElementOwnership",
    "UINT64_MAX",
    "WARP_SIZE",
    "analyze_l2_swizzle_waves",
    "analyze_launch_geometry",
    "compute_jit_specialization_key",
    "compute_swizzled_pid",
    "count_jit_recompilations",
    "evaluate_coalesced_transactions",
    "map_blocked_layout_ownership",
    "simulate_triton_2d_matmul_programs",
]
