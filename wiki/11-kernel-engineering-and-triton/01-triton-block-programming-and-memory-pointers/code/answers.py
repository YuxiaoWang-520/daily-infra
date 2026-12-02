"""Reference implementations for Section 11.01 CPU Triton simulation and analysis exercises."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from exercises import (
    A100_SM80,
    ALLOWED_PARAM_KINDS,
    ALLOWED_TENSOR_DTYPES,
    BITS_PER_BYTE,
    DEFAULT_CACHE_LINE_BYTES,
    DEFAULT_SECTOR_BYTES,
    DIVISIBILITY_ALIGNMENT,
    H100_SM90,
    HIGH_TAIL_WASTE_THRESHOLD,
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    LOW_WAVE_EFFICIENCY_THRESHOLD,
    MAX_VECTOR_BYTES,
    PAIR_LEN,
    UINT64_MAX,
    WARP_SIZE,
    BlockedLayoutConfig,
    BlockedLayoutOwnership,
    CoalescingMemorySpec,
    CoalescingReport,
    KernelParamSpec,
    L2SwizzleAnalysis,
    LaunchGeometryReport,
    LaunchGeometrySpec,
    LaunchOptions,
    MatmulSimSpec,
    MatmulSimulationResult,
    ParamKind,
    RecompilationTrace,
    SMHardwareSpec,
    SpecializationResult,
    TensorArg,
    ThreadElementOwnership,
)


@dataclass(frozen=True)
class _TileAccessParams:
    """Internal bundled parameters for one 2D matrix tile load."""

    starts: tuple[int, int]
    tile_shape: tuple[int, int]
    bounds: tuple[int, int]
    strides: tuple[int, int]
    use_mask: bool
    other: float


@dataclass(frozen=True)
class _WarpIssueContext:
    """Internal bundled geometry and memory parameters for one warp coalescing issue."""

    layout: BlockedLayoutConfig
    cta_tile: tuple[int, int]
    vec_axis: int
    vec_width: int
    memory: CoalescingMemorySpec


@dataclass(frozen=True)
class _SMLimitsSummary:
    """Internal bundled SM resource alignment and per-factor CTA limits."""

    regs_per_cta: int
    smem_aligned: int
    ctas_warps: int
    ctas_regs: int
    ctas_smem: int
    ctas_slot: int


@dataclass(frozen=True)
class _ParamSpecOutcome:
    """Internal specialization result for a single kernel parameter."""

    sig_type: str
    hint: object
    is_constexpr: bool
    constexpr_value: object
    divisibility: int | None


def _require_strict_int(value: object, name: str) -> int:
    """Ensure value is a true int (rejecting bool) and return it."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_strict_bool(value: object, name: str) -> bool:
    """Ensure value is a strict bool and return it."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_non_empty_name(value: object, name: str) -> str:
    """Validate that value is a str with non-whitespace characters."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty and non-whitespace, got {value!r}")
    return value


def _require_positive_int(value: object, name: str) -> int:
    """Validate that value is a strictly positive int."""
    ival = _require_strict_int(value, name)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0, got {ival}")
    return ival


def _require_non_negative_int(value: object, name: str) -> int:
    """Validate that value is a non-negative int."""
    ival = _require_strict_int(value, name)
    if ival < 0:
        raise ValueError(f"{name} must be >= 0, got {ival}")
    return ival


def _require_power_of_two(value: object, name: str) -> int:
    """Validate that value is a positive power of two."""
    ival = _require_positive_int(value, name)
    if ival & (ival - 1) != 0:
        raise ValueError(f"{name} must be a power of two, got {ival}")
    return ival


def _require_finite_float(value: object, name: str) -> float:
    """Validate that value is a finite real number (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _cdiv(numerator: int, denominator: int) -> int:
    """Ceiling integer division for non-negative numerator and positive denominator."""
    return (numerator + denominator - 1) // denominator


def _validate_2d_pair_pow2(pair: tuple[int, int], name: str) -> tuple[int, int]:
    """Validate a 2-tuple of positive powers of two."""
    if len(pair) != PAIR_LEN:
        raise ValueError(f"{name} must have length {PAIR_LEN}, got {len(pair)}")
    return (
        _require_power_of_two(pair[0], f"{name}[0]"),
        _require_power_of_two(pair[1], f"{name}[1]"),
    )


def _validate_layout_order(order: tuple[int, int]) -> tuple[int, int]:
    """Validate strict integer elements of a 2D blocked layout order."""
    if len(order) != PAIR_LEN:
        raise ValueError(f"order must have length {PAIR_LEN}, got {len(order)}")
    o0 = _require_strict_int(order[0], "order[0]")
    o1 = _require_strict_int(order[1], "order[1]")
    if (o0, o1) not in ((1, 0), (0, 1)):
        raise ValueError(f"order must be (1, 0) or (0, 1), got {(o0, o1)!r}")
    return (o0, o1)


def _validate_blocked_layout(
    tensor_shape: tuple[int, int],
    layout: BlockedLayoutConfig,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Validate 2D tensor shape and #ttg.blocked parameters, returning CTA tile and repetitions."""
    shape = _validate_2d_pair_pow2(tensor_shape, "tensor_shape")
    spt = _validate_2d_pair_pow2(layout.size_per_thread, "size_per_thread")
    tpw = _validate_2d_pair_pow2(layout.threads_per_warp, "threads_per_warp")
    wpc = _validate_2d_pair_pow2(layout.warps_per_cta, "warps_per_cta")
    if tpw[0] * tpw[1] != WARP_SIZE:
        raise ValueError(f"threads_per_warp product must equal {WARP_SIZE}, got {tpw[0] * tpw[1]}")
    _validate_layout_order(layout.order)
    cta_tile = (spt[0] * tpw[0] * wpc[0], spt[1] * tpw[1] * wpc[1])
    if shape[0] % cta_tile[0] != 0 or shape[1] % cta_tile[1] != 0:
        raise ValueError(f"tensor_shape {shape} must be divisible by single-CTA tile {cta_tile}")
    return shape, cta_tile, (shape[0] // cta_tile[0], shape[1] // cta_tile[1])


def compute_swizzled_pid(
    pid: int,
    num_pid_m: int,
    num_pid_n: int,
    group_size_m: int,
) -> tuple[int, int]:
    """Map a 1D Triton program_id to 2D (pid_m, pid_n) with L2 cache super-grouping."""
    m_tiles = _require_positive_int(num_pid_m, "num_pid_m")
    n_tiles = _require_positive_int(num_pid_n, "num_pid_n")
    group_m = _require_positive_int(group_size_m, "group_size_m")
    total = m_tiles * n_tiles
    pid_val = _require_non_negative_int(pid, "pid")
    if pid_val >= total:
        raise ValueError(f"pid must be in [0, {total}), got {pid_val}")

    num_pid_in_group = group_m * n_tiles
    group_id = pid_val // num_pid_in_group
    first_pid_m = group_id * group_m
    eff_group_m = min(m_tiles - first_pid_m, group_m)
    in_group = pid_val % num_pid_in_group
    return (first_pid_m + (in_group % eff_group_m), in_group // eff_group_m)


def _wave_tile_counts(wave: tuple[tuple[int, int], ...], k_tiles: int) -> tuple[int, int, int, int]:
    """Compute (unique_a, unique_b, logical_loads, unique_hbm_loads) for one program wave."""
    uniq_a = len({pm for pm, _ in wave})
    uniq_b = len({pn for _, pn in wave})
    return (uniq_a, uniq_b, len(wave) * 2 * k_tiles, (uniq_a + uniq_b) * k_tiles)


def analyze_l2_swizzle_waves(
    num_pid_m: int,
    num_pid_n: int,
    num_k_tiles: int,
    group_size_m: int,
    wave_size: int,
) -> L2SwizzleAnalysis:
    """Quantify wave-level L2 tile reuse for a 2D GEMM launch grid under GROUP_SIZE_M swizzling."""
    m_tiles = _require_positive_int(num_pid_m, "num_pid_m")
    n_tiles = _require_positive_int(num_pid_n, "num_pid_n")
    k_tiles = _require_positive_int(num_k_tiles, "num_k_tiles")
    group_m = _require_positive_int(group_size_m, "group_size_m")
    w_size = _require_positive_int(wave_size, "wave_size")

    total = m_tiles * n_tiles
    all_pids = tuple(compute_swizzled_pid(p, m_tiles, n_tiles, group_m) for p in range(total))
    waves = [all_pids[s : s + w_size] for s in range(0, total, w_size)]
    stats = [_wave_tile_counts(wave, k_tiles) for wave in waves]
    first_a, first_b, first_logical, first_unique = stats[0]
    total_logical = sum(s[2] for s in stats)
    total_unique = sum(s[3] for s in stats)

    return L2SwizzleAnalysis(
        num_pid_m=m_tiles,
        num_pid_n=n_tiles,
        num_k_tiles=k_tiles,
        group_size_m=group_m,
        wave_size=w_size,
        total_programs=total,
        first_wave_pids=waves[0],
        first_wave_unique_a_tiles=first_a,
        first_wave_unique_b_tiles=first_b,
        first_wave_logical_tile_loads=first_logical,
        first_wave_unique_hbm_tile_loads=first_unique,
        first_wave_l2_hit_rate=(first_logical - first_unique) / first_logical,
        avg_wave_unique_hbm_tile_loads=total_unique / len(stats),
        overall_l2_hit_rate=(total_logical - total_unique) / total_logical,
    )


def _validate_matmul_spec(spec: MatmulSimSpec) -> MatmulSimSpec:
    """Validate all fields of MatmulSimSpec."""
    return MatmulSimSpec(
        m=_require_positive_int(spec.m, "m"),
        n=_require_positive_int(spec.n, "n"),
        k=_require_positive_int(spec.k, "k"),
        stride_am=_require_non_negative_int(spec.stride_am, "stride_am"),
        stride_ak=_require_non_negative_int(spec.stride_ak, "stride_ak"),
        stride_bk=_require_non_negative_int(spec.stride_bk, "stride_bk"),
        stride_bn=_require_non_negative_int(spec.stride_bn, "stride_bn"),
        block_m=_require_power_of_two(spec.block_m, "block_m"),
        block_n=_require_power_of_two(spec.block_n, "block_n"),
        block_k=_require_power_of_two(spec.block_k, "block_k"),
        group_size_m=_require_positive_int(spec.group_size_m, "group_size_m"),
        wave_size=_require_positive_int(spec.wave_size, "wave_size"),
        use_mask=_require_strict_bool(spec.use_mask, "use_mask"),
        other=_require_finite_float(spec.other, "other"),
    )


def _validate_matmul_buffer(
    buf: Sequence[float],
    shape: tuple[int, int],
    strides: tuple[int, int],
    name: str,
) -> list[float]:
    """Validate finite buffer contents and that all in-bounds strided offsets lie in buffer."""
    values = [_require_finite_float(v, f"{name}[{i}]") for i, v in enumerate(buf)]
    if not values:
        raise ValueError(f"{name} must be non-empty")
    max_addr = (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1]
    if max_addr >= len(values):
        raise ValueError(
            f"{name} length {len(values)} too small for shape {shape} "
            f"with strides {strides}; requires > {max_addr}"
        )
    return values


def _load_2d_tile(buf: Sequence[float], access: _TileAccessParams) -> tuple[list[list[float]], int]:
    """Load one 2D tile via Triton pointer arithmetic with optional mask/other bounds guard."""
    tile: list[list[float]] = []
    masked_count = 0
    for dr in range(access.tile_shape[0]):
        r = access.starts[0] + dr
        row_vals: list[float] = []
        for dc in range(access.tile_shape[1]):
            c = access.starts[1] + dc
            if access.use_mask and (r >= access.bounds[0] or c >= access.bounds[1]):
                row_vals.append(access.other)
                masked_count += 1
            else:
                addr = r * access.strides[0] + c * access.strides[1]
                if addr < 0 or addr >= len(buf):
                    raise IndexError(
                        f"Unmasked OOB read at ({r}, {c}) -> offset {addr} outside len {len(buf)}"
                    )
                row_vals.append(buf[addr])
        tile.append(row_vals)
    return tile, masked_count


def _store_2d_tile(
    c_out: list[list[float]],
    acc: list[list[float]],
    starts: tuple[int, int],
    bounds: tuple[int, int],
    use_mask: bool,
) -> int:
    """Store one accumulated 2D output tile with optional mask guard; return masked lane count."""
    masked = 0
    for r, row in enumerate(acc):
        out_r = starts[0] + r
        for c, val in enumerate(row):
            out_c = starts[1] + c
            if out_r < bounds[0] and out_c < bounds[1]:
                c_out[out_r][out_c] = val
            elif use_mask:
                masked += 1
            else:
                raise IndexError(f"Unmasked OOB store at ({out_r}, {out_c}) for shape {bounds}")
    return masked


def _accumulate_tile_dot(
    acc: list[list[float]],
    a_tile: list[list[float]],
    b_tile: list[list[float]],
) -> None:
    """Accumulate block matrix product a_tile @ b_tile into acc in place."""
    bk = len(b_tile)
    bn = len(acc[0])
    for r, acc_row in enumerate(acc):
        a_row = a_tile[r]
        for c in range(bn):
            acc_row[c] += sum(a_row[kk] * b_tile[kk][c] for kk in range(bk))


def _run_single_matmul_program(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    c_out: list[list[float]],
    pid_coord: tuple[int, int],
    spec: MatmulSimSpec,
) -> tuple[int, int, int]:
    """Execute one Triton 2D matmul program instance and return (masked_a, masked_b, masked_c)."""
    pm, pn = pid_coord
    acc = [[0.0] * spec.block_n for _ in range(spec.block_m)]
    masked_a = masked_b = 0
    for k_idx in range(_cdiv(spec.k, spec.block_k)):
        a_access = _TileAccessParams(
            starts=(pm * spec.block_m, k_idx * spec.block_k),
            tile_shape=(spec.block_m, spec.block_k),
            bounds=(spec.m, spec.k),
            strides=(spec.stride_am, spec.stride_ak),
            use_mask=spec.use_mask,
            other=spec.other,
        )
        b_access = _TileAccessParams(
            starts=(k_idx * spec.block_k, pn * spec.block_n),
            tile_shape=(spec.block_k, spec.block_n),
            bounds=(spec.k, spec.n),
            strides=(spec.stride_bk, spec.stride_bn),
            use_mask=spec.use_mask,
            other=spec.other,
        )
        a_t, ma = _load_2d_tile(a_vals, a_access)
        b_t, mb = _load_2d_tile(b_vals, b_access)
        masked_a += ma
        masked_b += mb
        _accumulate_tile_dot(acc, a_t, b_t)
    masked_c = _store_2d_tile(
        c_out, acc, (pm * spec.block_m, pn * spec.block_n), (spec.m, spec.n), spec.use_mask
    )
    return (masked_a, masked_b, masked_c)


def simulate_triton_2d_matmul_programs(
    a_buffer: Sequence[float],
    b_buffer: Sequence[float],
    spec: MatmulSimSpec,
) -> MatmulSimulationResult:
    """Simulate Triton 2D matmul programs with exact pointer arithmetic, masking, and swizzling."""
    cfg = _validate_matmul_spec(spec)
    a_vals = _validate_matmul_buffer(
        a_buffer, (cfg.m, cfg.k), (cfg.stride_am, cfg.stride_ak), "a_buffer"
    )
    b_vals = _validate_matmul_buffer(
        b_buffer, (cfg.k, cfg.n), (cfg.stride_bk, cfg.stride_bn), "b_buffer"
    )
    num_m = _cdiv(cfg.m, cfg.block_m)
    num_n = _cdiv(cfg.n, cfg.block_n)
    num_k = _cdiv(cfg.k, cfg.block_k)
    l2 = analyze_l2_swizzle_waves(num_m, num_n, num_k, cfg.group_size_m, cfg.wave_size)
    c_out = [[0.0] * cfg.n for _ in range(cfg.m)]
    order = tuple(
        compute_swizzled_pid(p, num_m, num_n, cfg.group_size_m) for p in range(num_m * num_n)
    )
    totals = [_run_single_matmul_program(a_vals, b_vals, c_out, coord, cfg) for coord in order]
    return MatmulSimulationResult(
        m=cfg.m,
        n=cfg.n,
        k=cfg.k,
        num_pid_m=num_m,
        num_pid_n=num_n,
        total_programs=num_m * num_n,
        program_order=order,
        output=tuple(tuple(row) for row in c_out),
        masked_a_lanes=sum(t[0] for t in totals),
        masked_b_lanes=sum(t[1] for t in totals),
        masked_c_lanes=sum(t[2] for t in totals),
        l2_swizzle=l2,
    )


def _decode_2d_linear_id(
    linear_id: int, shape: tuple[int, int], order: tuple[int, int]
) -> tuple[int, int]:
    """Decode a 1D index into 2D (dim0, dim1) where order[0] is the fastest-changing axis."""
    if order[0] == 1:
        return (linear_id // shape[1], linear_id % shape[1])
    return (linear_id % shape[0], linear_id // shape[0])


def _ordered_2d_pairs(
    shape: tuple[int, int], order: tuple[int, int]
) -> tuple[tuple[int, int], ...]:
    """Iterate 2D coordinates with order[0] fastest, matching BlockedEncoding LinearLayout."""
    if order[0] == 1:
        return tuple(itertools.product(range(shape[0]), range(shape[1])))
    return tuple((r0, r1) for r1, r0 in itertools.product(range(shape[1]), range(shape[0])))


def _thread_coords(
    warp_coord: tuple[int, int],
    lane_coord: tuple[int, int],
    layout: BlockedLayoutConfig,
    cta_tile: tuple[int, int],
    rep_and_reg_pairs: tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
) -> tuple[tuple[int, int], ...]:
    """Return ordered (row, col) coordinates owned by one (warp_coord, lane_coord) thread."""
    spt, tpw = layout.size_per_thread, layout.threads_per_warp
    rep_pairs, reg_pairs = rep_and_reg_pairs
    off0 = (warp_coord[0] * tpw[0] + lane_coord[0]) * spt[0]
    off1 = (warp_coord[1] * tpw[1] + lane_coord[1]) * spt[1]
    return tuple(
        (rep0 * cta_tile[0] + off0 + r0, rep1 * cta_tile[1] + off1 + r1)
        for (rep0, rep1), (r0, r1) in itertools.product(rep_pairs, reg_pairs)
    )


def map_blocked_layout_ownership(
    tensor_shape: tuple[int, int],
    layout: BlockedLayoutConfig,
) -> BlockedLayoutOwnership:
    """Compute exact (warp_id, lane_id) -> (row, col) ownership for TTGIR #ttg.blocked."""
    shape, cta_tile, reps = _validate_blocked_layout(tensor_shape, layout)
    num_warps = layout.warps_per_cta[0] * layout.warps_per_cta[1]
    owner_grid = [[(-1, -1) for _ in range(shape[1])] for _ in range(shape[0])]
    rep_and_reg = (
        _ordered_2d_pairs(reps, layout.order),
        _ordered_2d_pairs(layout.size_per_thread, layout.order),
    )
    records: list[ThreadElementOwnership] = []

    for warp_id, lane_id in itertools.product(range(num_warps), range(WARP_SIZE)):
        w_coord = _decode_2d_linear_id(warp_id, layout.warps_per_cta, layout.order)
        l_coord = _decode_2d_linear_id(lane_id, layout.threads_per_warp, layout.order)
        coords = _thread_coords(w_coord, l_coord, layout, cta_tile, rep_and_reg)
        for r, c in coords:
            owner_grid[r][c] = (warp_id, lane_id)
        records.append(ThreadElementOwnership(warp_id, lane_id, coords))

    return BlockedLayoutOwnership(
        tensor_shape=shape,
        cta_tile_shape=cta_tile,
        repetitions=reps,
        num_warps=num_warps,
        threads_per_cta=num_warps * WARP_SIZE,
        owner_grid=tuple(tuple(row) for row in owner_grid),
        thread_elements=tuple(records),
    )


def _validate_coalescing_memory(memory: CoalescingMemorySpec) -> CoalescingMemorySpec:
    """Validate memory stride, natural scalar alignment, and cache granularity parameters."""
    r_st = _require_positive_int(memory.row_stride, "row_stride")
    c_st = _require_positive_int(memory.col_stride, "col_stride")
    e_bytes = _require_power_of_two(memory.elem_bytes, "elem_bytes")
    if e_bytes > MAX_VECTOR_BYTES:
        raise ValueError(f"elem_bytes must be <= {MAX_VECTOR_BYTES}, got {e_bytes}")
    base_off = _require_non_negative_int(memory.base_byte_offset, "base_byte_offset")
    if base_off % e_bytes != 0:
        raise ValueError(
            f"base_byte_offset ({base_off}) must be naturally aligned to elem_bytes ({e_bytes})"
        )
    cl_bytes = _require_power_of_two(memory.cache_line_bytes, "cache_line_bytes")
    sec_bytes = _require_power_of_two(memory.sector_bytes, "sector_bytes")
    if sec_bytes > cl_bytes:
        raise ValueError(f"sector_bytes ({sec_bytes}) cannot exceed cache_line_bytes ({cl_bytes})")
    return CoalescingMemorySpec(r_st, c_st, e_bytes, base_off, cl_bytes, sec_bytes)


def _issue_offsets(
    reps: tuple[int, int],
    spt: tuple[int, int],
    vec_axis: int,
    vec_width: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Enumerate (rep0, rep1, r0, r1) vector issue start offsets within a CTA tile."""
    step0 = vec_width if vec_axis == 0 else 1
    step1 = vec_width if vec_axis == 1 else 1
    return tuple(
        itertools.product(
            range(reps[0]), range(reps[1]), range(0, spt[0], step0), range(0, spt[1], step1)
        )
    )


def _are_vector_starts_aligned(
    own: BlockedLayoutOwnership,
    layout: BlockedLayoutConfig,
    memory: CoalescingMemorySpec,
    vec_spec: tuple[int, int],
) -> bool:
    """Verify every thread's vector load start coordinate is aligned to vec_width * elem_bytes."""
    vec_axis, cand = vec_spec
    vec_bytes = cand * memory.elem_bytes
    issues = _issue_offsets(own.repetitions, layout.size_per_thread, vec_axis, cand)
    spt, tpw, cta_tile = layout.size_per_thread, layout.threads_per_warp, own.cta_tile_shape
    for warp_id, lane_id in itertools.product(range(own.num_warps), range(WARP_SIZE)):
        w0, w1 = _decode_2d_linear_id(warp_id, layout.warps_per_cta, layout.order)
        l0, l1 = _decode_2d_linear_id(lane_id, tpw, layout.order)
        base0 = (w0 * tpw[0] + l0) * spt[0]
        base1 = (w1 * tpw[1] + l1) * spt[1]
        for rep0, rep1, r0, r1 in issues:
            rr = rep0 * cta_tile[0] + base0 + r0
            cc = rep1 * cta_tile[1] + base1 + r1
            addr_bytes = (
                memory.base_byte_offset
                + (rr * memory.row_stride + cc * memory.col_stride) * memory.elem_bytes
            )
            if addr_bytes % vec_bytes != 0:
                return False
    return True


def _select_vector_width(
    own: BlockedLayoutOwnership,
    layout: BlockedLayoutConfig,
    memory: CoalescingMemorySpec,
) -> tuple[int, int]:
    """Return (vector_axis, vector_width) up to 16-byte LDG.128 when contiguous and aligned."""
    spt = layout.size_per_thread
    max_vec = max(1, MAX_VECTOR_BYTES // memory.elem_bytes)
    if memory.col_stride == 1 and spt[1] > 1:
        axis, cand = 1, min(spt[1], max_vec)
    elif memory.row_stride == 1 and spt[0] > 1:
        axis, cand = 0, min(spt[0], max_vec)
    else:
        return (1, 1)

    while cand > 1:
        if _are_vector_starts_aligned(own, layout, memory, (axis, cand)):
            return (axis, cand)
        cand //= 2
    return (axis, 1)


def _count_warp_issue_transactions(
    ctx: _WarpIssueContext,
    warp_coord: tuple[int, int],
    issue: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Count unique (cache_lines, sectors) touched by 32 lanes of one warp in one load issue."""
    rep0, rep1, r0, r1 = issue
    spt, tpw, mem = ctx.layout.size_per_thread, ctx.layout.threads_per_warp, ctx.memory
    cl_set: set[int] = set()
    sec_set: set[int] = set()
    for lane_id in range(WARP_SIZE):
        l0, l1 = _decode_2d_linear_id(lane_id, tpw, ctx.layout.order)
        base0 = rep0 * ctx.cta_tile[0] + (warp_coord[0] * tpw[0] + l0) * spt[0] + r0
        base1 = rep1 * ctx.cta_tile[1] + (warp_coord[1] * tpw[1] + l1) * spt[1] + r1
        for v in range(ctx.vec_width):
            rr = base0 + (v if ctx.vec_axis == 0 else 0)
            cc = base1 + (v if ctx.vec_axis == 1 else 0)
            b_start = (
                mem.base_byte_offset + (rr * mem.row_stride + cc * mem.col_stride) * mem.elem_bytes
            )
            for b in range(b_start, b_start + mem.elem_bytes):
                cl_set.add(b // mem.cache_line_bytes)
                sec_set.add(b // mem.sector_bytes)
    return (len(cl_set), len(sec_set))


def evaluate_coalesced_transactions(
    tensor_shape: tuple[int, int],
    layout: BlockedLayoutConfig,
    memory: CoalescingMemorySpec,
) -> CoalescingReport:
    """Count warp load instructions, 128B cache-line transactions, and 32B sectors for a tile."""
    own = map_blocked_layout_ownership(tensor_shape, layout)
    mem = _validate_coalescing_memory(memory)
    vec_axis, vec_width = _select_vector_width(own, layout, mem)
    issues = _issue_offsets(own.repetitions, layout.size_per_thread, vec_axis, vec_width)
    ctx = _WarpIssueContext(layout, own.cta_tile_shape, vec_axis, vec_width, mem)

    txs = [
        _count_warp_issue_transactions(
            ctx, _decode_2d_linear_id(wid, layout.warps_per_cta, layout.order), issue
        )
        for wid, issue in itertools.product(range(own.num_warps), issues)
    ]
    total_cl = sum(t[0] for t in txs)
    total_sec = sum(t[1] for t in txs)
    useful = own.tensor_shape[0] * own.tensor_shape[1] * mem.elem_bytes
    return CoalescingReport(
        tensor_shape=own.tensor_shape,
        elem_bytes=mem.elem_bytes,
        vector_width=vec_width,
        load_instruction_name=f"LDG.{vec_width * mem.elem_bytes * BITS_PER_BYTE}",
        instructions_per_warp=len(issues),
        total_warp_instructions=own.num_warps * len(issues),
        total_cache_line_transactions=total_cl,
        total_sector_transactions=total_sec,
        useful_bytes=useful,
        cache_line_efficiency=useful / (total_cl * mem.cache_line_bytes),
        sector_efficiency=useful / (total_sec * mem.sector_bytes),
    )


def _validate_constexpr_value(value: object, name: str) -> None:
    """Recursively ensure constexpr values contain no non-finite floats."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"constexpr {name} must be finite, got {value!r}")
    if isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            _validate_constexpr_value(item, f"{name}[{idx}]")


def _typed_cache_token(value: object) -> object:
    """Produce a type-tagged canonical key token preventing None/'None' or 1.5/'1.5' collisions."""
    if isinstance(value, tuple):
        return ("tuple", tuple(_typed_cache_token(v) for v in value))
    if isinstance(value, list):
        return ("list", tuple(_typed_cache_token(v) for v in value))
    return (type(value).__qualname__, value)


def _specialize_int_arg(value: object, param: KernelParamSpec) -> _ParamSpecOutcome:
    """Apply Triton native_specialize_impl rules for one integer kernel argument."""
    ival = _require_strict_int(value, param.name)
    if not param.do_not_specialize and ival == 1:
        return _ParamSpecOutcome("constexpr", 1, True, 1, None)
    if INT32_MIN <= ival <= INT32_MAX:
        ty = "i32"
    elif INT64_MIN <= ival <= INT64_MAX:
        ty = "i64"
    elif 0 <= ival <= UINT64_MAX:
        ty = "u64"
    else:
        raise OverflowError(f"{param.name}={ival} outside 64-bit integer range")
    if param.do_not_specialize:
        return _ParamSpecOutcome(ty, None, False, None, None)
    if not param.do_not_specialize_on_alignment and (ival % DIVISIBILITY_ALIGNMENT == 0):
        return _ParamSpecOutcome(ty, "D", False, None, DIVISIBILITY_ALIGNMENT)
    return _ParamSpecOutcome(ty, "", False, None, None)


def _specialize_tensor_arg(value: object, param: KernelParamSpec) -> _ParamSpecOutcome:
    """Apply Triton native_specialize_impl rules for one TensorArg pointer argument."""
    if not isinstance(value, TensorArg):
        raise TypeError(f"{param.name} expects TensorArg, got {type(value).__name__}")
    if value.dtype not in ALLOWED_TENSOR_DTYPES:
        raise ValueError(f"Unsupported tensor dtype {value.dtype!r} for {param.name}")
    is_const = _require_strict_bool(value.is_const, f"{param.name}.is_const")
    ptr = _require_non_negative_int(value.data_ptr, f"{param.name}.data_ptr")
    if ptr > UINT64_MAX:
        raise OverflowError(f"{param.name}.data_ptr={ptr} exceeds 64-bit unsigned range")
    ty = f"{'*k' if is_const else '*'}{value.dtype}"
    if param.do_not_specialize:
        return _ParamSpecOutcome(ty, None, False, None, None)
    if not param.do_not_specialize_on_alignment and (ptr % DIVISIBILITY_ALIGNMENT == 0):
        return _ParamSpecOutcome(ty, "D", False, None, DIVISIBILITY_ALIGNMENT)
    return _ParamSpecOutcome(ty, "", False, None, None)


def _specialize_single_param(param: KernelParamSpec, arg: object) -> _ParamSpecOutcome:
    """Validate flags and specialize one parameter."""
    _require_strict_bool(param.do_not_specialize, f"{param.name}.do_not_specialize")
    _require_strict_bool(
        param.do_not_specialize_on_alignment, f"{param.name}.do_not_specialize_on_alignment"
    )
    if param.kind not in ALLOWED_PARAM_KINDS:
        raise ValueError(f"Unknown param kind {param.kind!r} for {param.name}")
    if param.kind == "constexpr":
        _validate_constexpr_value(arg, param.name)
        return _ParamSpecOutcome("constexpr", arg, True, arg, None)
    if param.kind == "int":
        return _specialize_int_arg(arg, param)
    if param.kind == "tensor":
        return _specialize_tensor_arg(arg, param)
    if param.kind == "float":
        _require_finite_float(arg, param.name)
        return _ParamSpecOutcome("fp32", None, False, None, None)
    _require_strict_bool(arg, param.name)
    return _ParamSpecOutcome("u1", None, False, None, None)


def _validate_launch_options(options: LaunchOptions) -> LaunchOptions:
    """Validate LaunchOptions invariants matching Triton CUDAOptions.__post_init__."""
    _require_power_of_two(options.num_warps, "num_warps")
    _require_positive_int(options.num_stages, "num_stages")
    _require_power_of_two(options.num_ctas, "num_ctas")
    if options.maxnreg is not None:
        _require_positive_int(options.maxnreg, "maxnreg")
    return options


def compute_jit_specialization_key(
    params: Sequence[KernelParamSpec],
    call_args: Sequence[object],
    launch_options: LaunchOptions | None = None,
) -> SpecializationResult:
    """Compute Triton JIT specialization key, constexprs, and tt.divisibility attributes."""
    if not params:
        raise ValueError("params must be non-empty")
    if len(params) != len(call_args):
        raise ValueError(f"Expected {len(params)} call_args, got {len(call_args)}")
    opts = _validate_launch_options(launch_options or LaunchOptions())

    seen_names: set[str] = set()
    signature: list[tuple[str, str]] = []
    entries: list[tuple[str, object]] = []
    tokens: list[tuple[str, object]] = []
    constexprs: list[tuple[int, object]] = []
    div_attrs: list[tuple[int, int]] = []

    for idx, (param, arg) in enumerate(zip(params, call_args, strict=True)):
        pname = _require_non_empty_name(param.name, f"params[{idx}].name")
        if pname in seen_names:
            raise ValueError(f"Duplicate parameter name: {pname!r}")
        seen_names.add(pname)
        out = _specialize_single_param(param, arg)
        signature.append((pname, out.sig_type))
        entries.append((out.sig_type, out.hint))
        tokens.append((out.sig_type, _typed_cache_token(out.hint)))
        if out.is_constexpr:
            constexprs.append((idx, out.constexpr_value))
        if out.divisibility is not None:
            div_attrs.append((idx, out.divisibility))

    opt_repr = (
        f"num_warps={opts.num_warps},num_stages={opts.num_stages},"
        f"num_ctas={opts.num_ctas},maxnreg={opts.maxnreg}"
    )
    key_repr = f"{tuple(tokens)}|{opt_repr}"
    return SpecializationResult(
        signature=tuple(signature),
        specialization_entries=tuple(entries),
        constexprs=tuple(constexprs),
        divisibility_attrs=tuple(div_attrs),
        cache_key_repr=key_repr,
        cache_key_sha256=hashlib.sha256(key_repr.encode("utf-8")).hexdigest(),
    )


def count_jit_recompilations(
    params: Sequence[KernelParamSpec],
    call_sequence: Sequence[Sequence[object]],
    launch_options_sequence: Sequence[LaunchOptions] | None = None,
) -> RecompilationTrace:
    """Count unique Triton JIT compilations and cache hits across a sequence of kernel calls."""
    if not call_sequence:
        raise ValueError("call_sequence must be non-empty")
    if launch_options_sequence is not None and len(launch_options_sequence) != len(call_sequence):
        raise ValueError("launch_options_sequence length must match call_sequence")

    seen: set[str] = set()
    misses: list[int] = []
    keys: list[str] = []
    for idx, args in enumerate(call_sequence):
        opts = None if launch_options_sequence is None else launch_options_sequence[idx]
        spec = compute_jit_specialization_key(params, args, opts)
        keys.append(spec.cache_key_sha256)
        if spec.cache_key_sha256 not in seen:
            seen.add(spec.cache_key_sha256)
            misses.append(idx)

    return RecompilationTrace(
        total_calls=len(call_sequence),
        unique_compilations=len(seen),
        cache_hits=len(call_sequence) - len(seen),
        recompilation_indices=tuple(misses),
        cache_keys=tuple(keys),
    )


def _validate_sm_spec(spec: SMHardwareSpec) -> None:
    """Validate physical SM hardware limits including CTA warp cap and sub-partitions."""
    _require_non_empty_name(spec.name, "SMHardwareSpec.name")
    _require_positive_int(spec.sm_count, "sm_count")
    max_regs = _require_positive_int(spec.max_regs_per_sm, "max_regs_per_sm")
    _require_positive_int(spec.max_regs_per_thread, "max_regs_per_thread")
    max_warps = _require_positive_int(spec.max_warps_per_sm, "max_warps_per_sm")
    max_cta_warps = _require_positive_int(spec.max_warps_per_cta, "max_warps_per_cta")
    if max_cta_warps > max_warps:
        raise ValueError(f"max_warps_per_cta ({max_cta_warps}) > max_warps_per_sm ({max_warps})")
    parts = _require_positive_int(spec.num_sm_partitions, "num_sm_partitions")
    if max_regs % parts != 0:
        raise ValueError(f"max_regs_per_sm ({max_regs}) must be divisible by partitions ({parts})")
    _require_positive_int(spec.max_ctas_per_sm, "max_ctas_per_sm")
    max_smem = _require_positive_int(spec.max_smem_bytes_per_sm, "max_smem_bytes_per_sm")
    cta_smem = _require_positive_int(spec.max_smem_bytes_per_cta, "max_smem_bytes_per_cta")
    if cta_smem > max_smem:
        raise ValueError(
            f"max_smem_bytes_per_cta ({cta_smem}) > max_smem_bytes_per_sm ({max_smem})"
        )
    _require_power_of_two(spec.warp_size, "warp_size")
    _require_positive_int(spec.reg_alloc_granularity_per_warp, "reg_alloc_granularity_per_warp")
    _require_positive_int(spec.smem_alloc_granularity_bytes, "smem_alloc_granularity_bytes")


def _validate_launch_geometry_spec(config: LaunchGeometrySpec) -> LaunchGeometrySpec:
    """Validate LaunchGeometrySpec fields."""
    return LaunchGeometrySpec(
        m=_require_positive_int(config.m, "m"),
        n=_require_positive_int(config.n, "n"),
        block_m=_require_power_of_two(config.block_m, "block_m"),
        block_n=_require_power_of_two(config.block_n, "block_n"),
        num_warps=_require_power_of_two(config.num_warps, "num_warps"),
        regs_per_thread=_require_positive_int(config.regs_per_thread, "regs_per_thread"),
        smem_bytes_per_cta=_require_non_negative_int(
            config.smem_bytes_per_cta, "smem_bytes_per_cta"
        ),
        maxnreg=None
        if config.maxnreg is None
        else _require_positive_int(config.maxnreg, "maxnreg"),
    )


def _compute_sm_cta_limits(
    warps: int, eff_regs: int, smem: int, spec: SMHardwareSpec
) -> _SMLimitsSummary:
    """Compute per-CTA aligned resources and SM80/SM90 4-sub-partition CTA limits."""
    gran_r = spec.reg_alloc_granularity_per_warp
    regs_per_warp = _cdiv(eff_regs * spec.warp_size, gran_r) * gran_r
    regs_per_cta = regs_per_warp * warps
    gran_s = spec.smem_alloc_granularity_bytes
    smem_aligned = 0 if smem == 0 else _cdiv(smem, gran_s) * gran_s

    ctas_warps = 0 if warps > spec.max_warps_per_cta else spec.max_warps_per_sm // warps
    regs_per_part = spec.max_regs_per_sm // spec.num_sm_partitions
    max_warps_by_regs = (regs_per_part // regs_per_warp) * spec.num_sm_partitions
    ctas_regs = 0 if eff_regs > spec.max_regs_per_thread else max_warps_by_regs // warps

    if smem_aligned == 0:
        ctas_smem = spec.max_ctas_per_sm
    elif smem_aligned > spec.max_smem_bytes_per_cta:
        ctas_smem = 0
    else:
        ctas_smem = spec.max_smem_bytes_per_sm // smem_aligned

    return _SMLimitsSummary(
        regs_per_cta, smem_aligned, ctas_warps, ctas_regs, ctas_smem, spec.max_ctas_per_sm
    )


def _build_launch_diagnostics(
    active_ctas: int,
    limiters: tuple[str, ...],
    tail_waste: float,
    wave_eff: float,
    spill_risk: bool,
) -> tuple[str, ...]:
    """Generate actionable configuration diagnostics from occupancy and launch metrics."""
    if active_ctas == 0:
        return ("infeasible_config: resource demand exceeds SM hardware limit",)
    notes: list[str] = []
    if spill_risk:
        notes.append(
            "register_spill_risk: regs_per_thread exceeds maxnreg; expect local-memory spills"
        )
    saturated_slots = "warps" in limiters or "cta_slots" in limiters
    if "registers" in limiters and not saturated_slots:
        notes.append("register_limited: reduce tile size, tune num_warps, or evaluate maxnreg")
    if "shared_memory" in limiters and not saturated_slots:
        notes.append("smem_limited: lower num_stages or tile size to fit more resident CTAs")
    if tail_waste >= HIGH_TAIL_WASTE_THRESHOLD:
        notes.append("tail_waste_high: >=20% of launched tile lanes are masked out")
    if wave_eff < LOW_WAVE_EFFICIENCY_THRESHOLD:
        notes.append("wave_quantization_loss: partial tail wave leaves >25% SM capacity idle")
    if not notes:
        notes.append("balanced_config: occupancy and launch geometry have no severe bottleneck")
    return tuple(notes)


def _assemble_launch_report(
    cfg: LaunchGeometrySpec,
    spec: SMHardwareSpec,
    lim: _SMLimitsSummary,
    eff_regs: int,
    spill_risk: bool,
) -> LaunchGeometryReport:
    """Compute final occupancy, wave quantization, and diagnostics from validated SM limits."""
    grid_m, grid_n = _cdiv(cfg.m, cfg.block_m), _cdiv(cfg.n, cfg.block_n)
    total_ctas = grid_m * grid_n
    logical, launched = cfg.m * cfg.n, grid_m * cfg.block_m * grid_n * cfg.block_n
    tail_waste = (launched - logical) / launched
    factors = (
        ("warps", lim.ctas_warps),
        ("registers", lim.ctas_regs),
        ("shared_memory", lim.ctas_smem),
        ("cta_slots", lim.ctas_slot),
    )
    active_ctas = min(val for _, val in factors)
    limiters = tuple(name for name, val in factors if val == active_ctas)
    wave_ctas = active_ctas * spec.sm_count
    wave_count = total_ctas / wave_ctas if wave_ctas > 0 else 0.0
    wave_eff = total_ctas / (_cdiv(total_ctas, wave_ctas) * wave_ctas) if wave_ctas > 0 else 0.0
    diag = _build_launch_diagnostics(active_ctas, limiters, tail_waste, wave_eff, spill_risk)
    return LaunchGeometryReport(
        spec.name,
        grid_m,
        grid_n,
        total_ctas,
        logical,
        launched,
        tail_waste,
        cfg.num_warps * spec.warp_size,
        eff_regs,
        lim.regs_per_cta,
        lim.smem_aligned,
        lim.ctas_warps,
        lim.ctas_regs,
        lim.ctas_smem,
        lim.ctas_slot,
        active_ctas,
        active_ctas * cfg.num_warps,
        (active_ctas * cfg.num_warps) / spec.max_warps_per_sm,
        limiters,
        wave_ctas,
        wave_count,
        wave_eff,
        spill_risk,
        diag,
    )


def analyze_launch_geometry(
    config: LaunchGeometrySpec,
    sm_spec: SMHardwareSpec | None = None,
) -> LaunchGeometryReport:
    """Analyze Triton launch grid, tail waste, SM occupancy limiters, and wave quantization."""
    cfg = _validate_launch_geometry_spec(config)
    spec = H100_SM90 if sm_spec is None else sm_spec
    _validate_sm_spec(spec)
    spill_risk = cfg.maxnreg is not None and cfg.regs_per_thread > cfg.maxnreg
    eff_regs = (
        min(cfg.regs_per_thread, cfg.maxnreg) if cfg.maxnreg is not None else cfg.regs_per_thread
    )
    lim = _compute_sm_cta_limits(cfg.num_warps, eff_regs, cfg.smem_bytes_per_cta, spec)
    return _assemble_launch_report(cfg, spec, lim, eff_regs, spill_risk)


def _pack_swizzle(res: L2SwizzleAnalysis) -> dict[str, object]:
    """Serialize key L2SwizzleAnalysis metrics."""
    return {
        "first_wave_pids": [list(p) for p in res.first_wave_pids],
        "first_wave_unique_hbm_tile_loads": res.first_wave_unique_hbm_tile_loads,
        "first_wave_logical_tile_loads": res.first_wave_logical_tile_loads,
        "first_wave_l2_hit_rate": round(res.first_wave_l2_hit_rate, 6),
    }


def _pack_coalescing(rep: CoalescingReport) -> dict[str, object]:
    """Serialize key CoalescingReport metrics."""
    return {
        "load_instruction": rep.load_instruction_name,
        "total_warp_instructions": rep.total_warp_instructions,
        "total_128b_transactions": rep.total_cache_line_transactions,
        "total_32b_sectors": rep.total_sector_transactions,
        "cache_line_efficiency": round(rep.cache_line_efficiency, 6),
        "sector_efficiency": round(rep.sector_efficiency, 6),
    }


def _run_ex1_matmul_scenario() -> dict[str, object]:
    """Run strided non-aligned 2D matmul simulation and verify against exact reference."""
    spec = MatmulSimSpec(5, 6, 7, 8, 1, 8, 1, 4, 4, 4, group_size_m=2, wave_size=2)
    a_buf = [float((i % 5) + 1) * 0.5 for i in range(spec.m * spec.stride_am)]
    b_buf = [float((j % 4) + 1) * 0.25 for j in range(spec.k * spec.stride_bk)]
    sim = simulate_triton_2d_matmul_programs(a_buf, b_buf, spec)
    max_err = max(
        abs(
            sim.output[r][c]
            - sum(
                a_buf[r * spec.stride_am + kk] * b_buf[kk * spec.stride_bk + c]
                for kk in range(spec.k)
            )
        )
        for r, c in itertools.product(range(spec.m), range(spec.n))
    )
    return {
        "shape": [spec.m, spec.n, spec.k],
        "grid": [sim.num_pid_m, sim.num_pid_n],
        "program_order": [list(p) for p in sim.program_order],
        "masked_a_lanes": sim.masked_a_lanes,
        "masked_b_lanes": sim.masked_b_lanes,
        "masked_c_lanes": sim.masked_c_lanes,
        "max_abs_err_vs_reference": max_err,
    }


def run_exercise1_suite() -> dict[str, object]:
    """Run all Section 11.01 Exercise 1 numerical scenarios and return JSON-serializable summary."""
    layout_1_4 = BlockedLayoutConfig((1, 4), (8, 4), (4, 1), (1, 0))
    layout_4_8 = BlockedLayoutConfig((1, 4), (4, 8), (4, 1), (1, 0))
    layout_bad = BlockedLayoutConfig((4, 1), (8, 4), (1, 4), (0, 1))
    own = map_blocked_layout_ownership((32, 16), layout_1_4)
    return {
        "strided_masked_matmul": _run_ex1_matmul_scenario(),
        "l2_swizzle_8x8_wave8": {
            "group_size_1": _pack_swizzle(analyze_l2_swizzle_waves(8, 8, 8, 1, 8)),
            "group_size_4": _pack_swizzle(analyze_l2_swizzle_waves(8, 8, 8, 4, 8)),
            "group_size_8": _pack_swizzle(analyze_l2_swizzle_waves(8, 8, 8, 8, 8)),
        },
        "l2_swizzle_9x9_tutorial_wave9": {
            "group_size_1_unique_loads": analyze_l2_swizzle_waves(
                9, 9, 9, 1, 9
            ).first_wave_unique_hbm_tile_loads,
            "group_size_3_unique_loads": analyze_l2_swizzle_waves(
                9, 9, 9, 3, 9
            ).first_wave_unique_hbm_tile_loads,
        },
        "ttgir_blocked_coalescing": {
            "sample_warp0_lane0_coords": [list(c) for c in own.thread_elements[0].elements],
            "sample_warp0_lane3_coords": [list(c) for c in own.thread_elements[3].elements],
            "sample_warp0_lane4_coords": [list(c) for c in own.thread_elements[4].elements],
            "sample_warp1_lane0_coords": [list(c) for c in own.thread_elements[32].elements],
            "tight_32x16_aligned": _pack_coalescing(
                evaluate_coalesced_transactions(
                    (32, 16), layout_1_4, CoalescingMemorySpec(16, 1, 4, 0)
                )
            ),
            "tight_32x16_unaligned_plus4B": _pack_coalescing(
                evaluate_coalesced_transactions(
                    (32, 16), layout_1_4, CoalescingMemorySpec(16, 1, 4, 4)
                )
            ),
            "row_stride_1024_coalesced_4x8": _pack_coalescing(
                evaluate_coalesced_transactions(
                    (32, 32), layout_4_8, CoalescingMemorySpec(1024, 1, 4, 0)
                )
            ),
            "row_stride_1024_strided_bad": _pack_coalescing(
                evaluate_coalesced_transactions(
                    (32, 32), layout_bad, CoalescingMemorySpec(1024, 1, 4, 0)
                )
            ),
        },
    }


def _pack_geo(r: LaunchGeometryReport) -> dict[str, object]:
    """Serialize key LaunchGeometryReport metrics."""
    return {
        "grid": [r.grid_m, r.grid_n],
        "total_ctas": r.total_ctas,
        "tail_waste_ratio": round(r.tail_waste_ratio, 6),
        "active_ctas_per_sm": r.active_ctas_per_sm,
        "active_warps_per_sm": r.active_warps_per_sm,
        "theoretical_occupancy": round(r.theoretical_occupancy, 6),
        "limiters": list(r.limiters),
        "wave_count": round(r.wave_count, 4),
        "wave_quantization_efficiency": round(r.wave_quantization_efficiency, 6),
        "diagnostics": list(r.diagnostics),
    }


def _pack_trace(trace: RecompilationTrace) -> dict[str, object]:
    """Serialize key RecompilationTrace metrics."""
    return {
        "unique_compilations": trace.unique_compilations,
        "cache_hits": trace.cache_hits,
        "recompilation_indices": list(trace.recompilation_indices),
    }


def _run_ex2_h100_scenarios() -> dict[str, object]:
    """Compare four representative H100 launch geometries across distinct bottleneck regimes."""
    return {
        "balanced_high_occupancy_w4": _pack_geo(
            analyze_launch_geometry(LaunchGeometrySpec(8192, 8192, 128, 128, 4, 32, 8192))
        ),
        "register_limited_128x256_w8": _pack_geo(
            analyze_launch_geometry(LaunchGeometrySpec(4096, 4096, 128, 256, 8, 192, 98304))
        ),
        "smem_limited_high_stages": _pack_geo(
            analyze_launch_geometry(LaunchGeometrySpec(4096, 4096, 128, 128, 4, 96, 163840))
        ),
        "tail_waste_and_wave_loss_300x300": _pack_geo(
            analyze_launch_geometry(LaunchGeometrySpec(300, 300, 256, 256, 4, 64, 32768))
        ),
    }


def run_exercise2_suite() -> dict[str, object]:
    """Run all Section 11.01 Exercise 2 JIT specialization and occupancy analysis scenarios."""
    p_def = (
        KernelParamSpec("x_ptr", "tensor"),
        KernelParamSpec("n_elements", "int"),
        KernelParamSpec("stride", "int"),
        KernelParamSpec("BLOCK_SIZE", "constexpr"),
    )
    p_dns = (
        p_def[0],
        KernelParamSpec("n_elements", "int", do_not_specialize=True),
        p_def[2],
        p_def[3],
    )
    p_cex = (p_def[0], KernelParamSpec("n_elements", "constexpr"), p_def[2], p_def[3])
    p_ok, p_bad = TensorArg("fp16", 0x10000), TensorArg("fp16", 0x10004)
    calls = (
        (p_ok, 128, 1, 256),
        (p_ok, 144, 1, 256),
        (p_ok, 129, 1, 256),
        (p_ok, 256, 1, 256),
        (p_ok, 1, 1, 256),
        (p_bad, 128, 1, 256),
    )
    sample = compute_jit_specialization_key(p_def, calls[0])
    return {
        "jit_specialization_sample_call0": {
            "signature": [list(s) for s in sample.signature],
            "specialization_entries": [list(e) for e in sample.specialization_entries],
            "constexprs": [list(c) for c in sample.constexprs],
            "divisibility_attrs": [list(d) for d in sample.divisibility_attrs],
        },
        "recompilation_comparison_6_calls": {
            "default_specialize": _pack_trace(count_jit_recompilations(p_def, calls)),
            "do_not_specialize_n": _pack_trace(count_jit_recompilations(p_dns, calls)),
            "misused_constexpr_n": _pack_trace(count_jit_recompilations(p_cex, calls)),
        },
        "h100_launch_geometry": _run_ex2_h100_scenarios(),
    }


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
    "run_exercise1_suite",
    "run_exercise2_suite",
    "simulate_triton_2d_matmul_programs",
]
