"""第 11.06 节参考答案：MoE 低延迟 EP 通信融合、FP8 块级缩放与 PyTorch CPU 探针。"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from typing import Any, Optional

from exercises import (
    ALIGNED_SF_PACKS,
    FP8_E4M3_MAX,
    FP8_MARGIN,
    GROUP_SIZE,
    MBARRIER_BYTES,
    RDMA_ALIGNMENT_BYTES,
    TMA_ALIGNMENT_BYTES,
    CombinePathComparison,
    EPAnalyticalConfig,
    EPAnalyticalReport,
    QuantizeBlockResult,
    RecvSfLayoutReport,
    RecvSfLayoutSpec,
    TokenLayoutReport,
    TokenLayoutSpec,
    WireLatencyComparison,
)


def ceil_div(x: int, y: int) -> int:
    """向上整除。"""
    if y <= 0:
        raise ValueError(f"除数 y 必须为正整数，当前为 {y}")
    return (x + y - 1) // y


def align_up(x: int, alignment: int) -> int:
    """将非负整数向上对齐到 alignment 的倍数。"""
    if x < 0 or alignment <= 0:
        raise ValueError(f"非法对齐参数：x={x}, alignment={alignment}")
    return ceil_div(x, alignment) * alignment


def _pack_f32_checked(val: float) -> bytes:
    """将有限浮点值打包为 IEEE 754 float32 字节，溢出时按 ValueError 拒绝。"""
    if not math.isfinite(val):
        raise ValueError(f"浮点计算要求有限值，当前为 {val}")
    try:
        return struct.pack("<f", float(val))
    except OverflowError as exc:
        raise ValueError(f"数值 {val} 超出 IEEE 754 float32 表示范围") from exc


def _round_bf16(val: float) -> float:
    """将有限 float64 舍入至最接近偶数（RTNE）的 BF16 数值。"""
    bits = int(struct.unpack("<I", _pack_f32_checked(val))[0])
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    bf16_bits = (bits + rounding_bias) >> 16
    fp32_bits = (bf16_bits & 0xFFFF) << 16
    return float(struct.unpack("<f", struct.pack("<I", fp32_bits))[0])


def _encode_decode_e4m3fn(val: float) -> tuple[int, float]:
    """按 NVIDIA FP8 E4M3FN（无 Inf、NaN=0x7F/0xFF、饱和至 ±448）编码并还原数值。"""
    if math.isnan(val):
        return 0x7F, float("nan")
    sign = 1 if math.copysign(1.0, val) < 0 else 0
    ax = min(abs(val), FP8_E4M3_MAX)
    if ax == 0.0:
        return sign << 7, -0.0 if sign else 0.0

    best_code = 0
    best_val = 0.0
    best_diff = float("inf")
    for code in range(127):  # 0x00..0x7E 覆盖全部非负有限 E4M3FN 格点
        exp_bits = (code >> 3) & 0xF
        man_bits = code & 0x7
        if exp_bits == 0:
            grid = (man_bits / 8.0) * (2.0**-6)
        else:
            grid = (1.0 + man_bits / 8.0) * (2.0 ** (exp_bits - 7))
        diff = abs(ax - grid)
        # 严格按最近格点选择；平局时选偶数尾数（最低位为 0）
        if diff < best_diff or (diff == best_diff and (code & 1) == 0):
            best_diff = diff
            best_code = code
            best_val = grid

    full_code = (sign << 7) | best_code
    signed_val = -best_val if sign else best_val
    return full_code, signed_val


def _fast_log2_ceil_ieee(x: float) -> int:
    """复现 DeepEP utils.cuh::fast_log2_ceil：直接拆解 FP32 指数与尾数比特向上取整。"""
    if x <= 0.0 or not math.isfinite(x):
        raise ValueError(f"fast_log2_ceil 要求正有限浮点输入，当前为 {x}")
    bits = int(struct.unpack("<I", struct.pack("<f", x))[0])
    exp_x = (bits >> 23) & 0xFF
    man_bits = bits & ((1 << 23) - 1)
    return exp_x - 127 + (1 if man_bits != 0 else 0)


def _compute_group_scale(amax: float, round_scale: bool) -> tuple[float, float, int]:
    """计算单个 128 通道组的正向缩放、反向还原缩放以及 UE8M0 指数编码字节。"""
    if round_scale:
        exp_scale_inv = _fast_log2_ceil_ieee(amax / FP8_E4M3_MAX)
        if not (-126 <= exp_scale_inv <= 127):
            raise ValueError(f"指数越出 FP32 正规数范围：{exp_scale_inv}")
        scale = math.ldexp(1.0, -exp_scale_inv)
        scale_inv = math.ldexp(1.0, exp_scale_inv)
        ue8m0_byte = exp_scale_inv + 127
        return scale, scale_inv, ue8m0_byte
    scale_inv = amax / FP8_E4M3_MAX
    scale = FP8_E4M3_MAX / amax
    bits = struct.unpack("<I", struct.pack("<f", scale_inv))[0]
    return scale, scale_inv, (bits >> 23) & 0xFF


def _compute_error_metrics(
    approx: Sequence[float],
    ref: Sequence[float],
) -> tuple[float, float]:
    """统计近似序列相对参考序列的最大绝对误差与相对 L2 误差。"""
    if len(approx) != len(ref):
        raise ValueError("approx 与 ref 长度必须一致")
    max_err = 0.0
    sq_err = 0.0
    sq_ref = 0.0
    for idx, a in enumerate(approx):
        r = ref[idx]
        diff = a - r
        max_err = max(max_err, abs(diff))
        sq_err += diff * diff
        sq_ref += r * r
    rel_l2 = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
    return max_err, rel_l2


def quantize_row_fp8_blockwise(
    values: Sequence[float],
    round_scale: bool = False,
    use_ue8m0: bool = False,
) -> QuantizeBlockResult:
    """对单行输入执行 1x128 块级 FP8 E4M3FN 量化，并支持幂次缩放与 UE8M0x4 打包。"""
    n = len(values)
    if n == 0 or n % GROUP_SIZE != 0:
        raise ValueError(f"隐藏维长度必须为 {GROUP_SIZE} 的正整数倍，当前为 {n}")
    if use_ue8m0 and not round_scale:
        raise ValueError("UE8M0 缩放编码要求先开启 round_scale=True")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("输入张量不能包含 NaN 或 Inf")

    bf16_inputs = [_round_bf16(v) for v in values]
    q_codes: list[int] = []
    q_vals: list[float] = []
    scales_inv: list[float] = []
    ue8m0_bytes: list[int] = []

    for start in range(0, n, GROUP_SIZE):
        group = bf16_inputs[start : start + GROUP_SIZE]
        amax = max([FP8_MARGIN, *(abs(v) for v in group)])
        scale, scale_inv, ue8m0_byte = _compute_group_scale(amax, round_scale)
        scales_inv.append(scale_inv)
        ue8m0_bytes.append(ue8m0_byte)
        for v in group:
            code, fp8_val = _encode_decode_e4m3fn(v * scale)
            q_codes.append(code)
            q_vals.append(fp8_val * scale_inv)

    if use_ue8m0:
        sf_packs: list[int] = []
        for idx in range(0, len(ue8m0_bytes), 4):
            chunk = ue8m0_bytes[idx : idx + 4]
            packed = sum(byte << (8 * pos) for pos, byte in enumerate(chunk))
            sf_packs.append(packed)
    else:
        sf_packs = [struct.unpack("<I", struct.pack("<f", s))[0] for s in scales_inv]

    max_abs_err, rel_l2_err = _compute_error_metrics(q_vals, bf16_inputs)
    return QuantizeBlockResult(
        q_vals=tuple(q_vals),
        q_codes=tuple(q_codes),
        scales_inv=tuple(scales_inv),
        ue8m0_bytes=tuple(ue8m0_bytes),
        sf_packs_u32=tuple(sf_packs),
        max_abs_err=max_abs_err,
        rel_l2_err=rel_l2_err,
    )


def compute_token_layout(spec: TokenLayoutSpec) -> TokenLayoutReport:
    """按 DeepEP layout::TokenLayout 规则计算各字段字节偏移与总包大小。"""
    if spec.hidden <= 0 or spec.elem_size not in (1, 2):
        raise ValueError(f"hidden 必须为正整数且 elem_size 为 1 或 2，当前为 {spec}")
    if spec.num_sf_packs < 0 or spec.num_topk <= 0 or spec.num_topk > 32:
        raise ValueError(f"非法的 SF 包数或 topk 配置：{spec}")

    num_hidden_bytes = spec.hidden * spec.elem_size
    if num_hidden_bytes % TMA_ALIGNMENT_BYTES != 0:
        raise ValueError(
            f"num_hidden_bytes={num_hidden_bytes} 必须能被 {TMA_ALIGNMENT_BYTES} 整除"
        )

    num_sf_bytes = spec.num_sf_packs * 4
    num_metadata_bytes = spec.num_topk * 8 + (
        (1 + spec.num_topk) * 4 if spec.with_metadata else 0
    )

    sf_offset = align_up(num_hidden_bytes, TMA_ALIGNMENT_BYTES)
    metadata_offset = sf_offset + align_up(num_sf_bytes, TMA_ALIGNMENT_BYTES)
    raw_end = metadata_offset + align_up(num_metadata_bytes, TMA_ALIGNMENT_BYTES)
    data_bytes = align_up(raw_end, RDMA_ALIGNMENT_BYTES)
    mbarrier_offset = data_bytes if spec.with_mbarrier else None
    total_bytes = data_bytes + (
        align_up(MBARRIER_BYTES, TMA_ALIGNMENT_BYTES) if spec.with_mbarrier else 0
    )
    return TokenLayoutReport(
        num_hidden_bytes=num_hidden_bytes,
        num_sf_bytes=num_sf_bytes,
        num_metadata_bytes=num_metadata_bytes,
        data_bytes=data_bytes,
        total_bytes=total_bytes,
        sf_offset=sf_offset,
        metadata_offset=metadata_offset,
        mbarrier_offset=mbarrier_offset,
    )


def plan_recv_sf_layout(spec: RecvSfLayoutSpec) -> RecvSfLayoutReport:
    """计算 do_cpu_sync=False 最坏分配行高及 Row-Major vs TMA Col-Major SF 步长。"""
    if (
        spec.num_ranks <= 0
        or spec.num_max_tokens_per_rank <= 0
        or spec.num_experts <= 0
        or spec.num_experts % spec.num_ranks != 0
        or spec.num_topk <= 0
        or spec.hidden <= 0
        or spec.hidden % GROUP_SIZE != 0
        or spec.expert_alignment <= 0
    ):
        raise ValueError(f"RecvSfLayoutSpec 参数非法：{spec}")

    num_local_experts = spec.num_experts // spec.num_ranks
    worst_recv = spec.num_max_tokens_per_rank * spec.num_ranks
    raw_expanded = (
        spec.num_ranks
        * spec.num_max_tokens_per_rank
        * min(spec.num_topk, num_local_experts)
        + (spec.expert_alignment - 1) * num_local_experts
    )
    worst_expanded = align_up(raw_expanded, spec.expert_alignment)
    num_allocated = worst_expanded if spec.do_expand else worst_recv

    num_groups = ceil_div(spec.hidden, GROUP_SIZE)
    num_sf_packs = ceil_div(num_groups, 4) if spec.use_ue8m0 else num_groups

    if spec.use_tma_aligned_col_major_sf:
        token_stride = 1
        hidden_stride = align_up(num_allocated, ALIGNED_SF_PACKS)
        sf_buffer_bytes = hidden_stride * num_sf_packs * 4
    else:
        token_stride = num_sf_packs
        hidden_stride = 1
        sf_buffer_bytes = num_allocated * num_sf_packs * 4

    return RecvSfLayoutReport(
        worst_case_recv_tokens=worst_recv,
        worst_case_expanded_tokens=worst_expanded,
        num_allocated_tokens=num_allocated,
        num_sf_packs=num_sf_packs,
        sf_token_stride=token_stride,
        sf_hidden_stride=hidden_stride,
        sf_buffer_bytes=sf_buffer_bytes,
    )


def decode_ibgda_finish_counter(raw_counter: int) -> Optional[int]:
    """解码 DeepEP v1.2.1 IBGDA 负编码完成计数器（0 表示未到达，否则 -val - 1）。"""
    if raw_counter == 0:
        return None
    decoded = -raw_counter - 1
    if decoded < 0:
        raise ValueError(f"非法的接收计数编码值：{raw_counter}")
    return decoded


def encode_ibgda_finish_counter(num_tokens_sent: int) -> int:
    """将发送 token 计数编码为非零负整数（-num_tokens_sent - 1）。"""
    if num_tokens_sent < 0:
        raise ValueError(f"发送计数不能为负：{num_tokens_sent}")
    return -num_tokens_sent - 1


def compare_combine_reduction_paths(
    expert_outputs: Sequence[Sequence[float]],
    biases: Sequence[Sequence[float]] = (),
    output_fp32: bool = False,
) -> CombinePathComparison:
    """模拟 combine_utils.cuh 中 hadd2 快路径与 FP32 累加路径的数值精度差异。"""
    if not expert_outputs:
        raise ValueError("expert_outputs 不能为空")
    hidden = len(expert_outputs[0])
    if hidden == 0 or any(len(row) != hidden for row in expert_outputs):
        raise ValueError("所有 expert_outputs 行必须等长且非空")
    if any(len(b) != hidden for b in biases):
        raise ValueError("所有 bias 行长度必须等于 hidden")

    if not all(math.isfinite(v) for row in expert_outputs for v in row) or not all(
        math.isfinite(v) for b in biases for v in b
    ):
        raise ValueError("expert_outputs 与 biases 中所有元素必须为有限浮点数")

    enable_hadd_bypass = (
        not output_fp32 and len(biases) == 0 and len(expert_outputs) <= 2
    )
    bf16_experts = [[_round_bf16(v) for v in row] for row in expert_outputs]
    bf16_biases = [[_round_bf16(v) for v in row] for row in biases]

    fp64_ref: list[float] = []
    fp32_accum: list[float] = []
    hadd_vals: list[float] = []

    for col in range(hidden):
        ref_sum = sum(float(row[col]) for row in expert_outputs) + sum(
            float(b[col]) for b in biases
        )
        fp64_ref.append(ref_sum)

        # 通用 FP32 累加路径
        acc_f32 = 0.0
        for b in bf16_biases:
            acc_f32 = float(struct.unpack("<f", _pack_f32_checked(acc_f32 + b[col]))[0])
        for row in bf16_experts:
            acc_f32 = float(
                struct.unpack("<f", _pack_f32_checked(acc_f32 + row[col]))[0]
            )
        fp32_accum.append(acc_f32 if output_fp32 else _round_bf16(acc_f32))

        # BF162 硬件加法逐对归约（当专家数 > 2 时仍按顺序 BF16 加法给出对照上界）
        cur_bf16 = 0.0
        for b in bf16_biases:
            cur_bf16 = _round_bf16(cur_bf16 + b[col])
        for row in bf16_experts:
            cur_bf16 = _round_bf16(cur_bf16 + row[col])
        hadd_vals.append(cur_bf16)

    hadd_max, hadd_rel = _compute_error_metrics(hadd_vals, fp64_ref)
    f32_max, f32_rel = _compute_error_metrics(fp32_accum, fp64_ref)
    return CombinePathComparison(
        enable_hadd_bypass=enable_hadd_bypass,
        hadd_bypass_vals=tuple(hadd_vals),
        fp32_accum_vals=tuple(fp32_accum),
        fp64_ref_vals=tuple(fp64_ref),
        hadd_max_abs_err=hadd_max,
        fp32_accum_max_abs_err=f32_max,
        hadd_rel_l2_err=hadd_rel,
        fp32_accum_rel_l2_err=f32_rel,
    )


def _expected_unique_groups(num_experts: int, num_topk: int, num_groups: int) -> float:
    """计算均衡路由下每 token 命中的期望不同分组数。"""
    experts_per_group = num_experts // num_groups
    return num_groups * (
        1.0
        - math.comb(num_experts - experts_per_group, num_topk)
        / math.comb(num_experts, num_topk)
    )


def _validate_analytical_cfg(cfg: EPAnalyticalConfig) -> int:
    """校验 SM/QP 解析配置并返回总 EP rank 数。"""
    if (
        cfg.num_scaleout_ranks <= 0
        or cfg.num_scaleup_ranks <= 0
        or cfg.num_experts <= 0
        or cfg.num_topk <= 0
        or cfg.device_sms < 4
    ):
        raise ValueError(f"EPAnalyticalConfig 参数必须为正且 device_sms >= 4：{cfg}")
    num_ranks = cfg.num_scaleout_ranks * cfg.num_scaleup_ranks
    if cfg.num_experts % num_ranks != 0 or cfg.num_topk > cfg.num_experts:
        raise ValueError(
            f"专家数 {cfg.num_experts} 须整除总 rank 数 {num_ranks} "
            f"且 >= topk={cfg.num_topk}"
        )
    bws = (cfg.rdma_gbs, cfg.nvlink_gbs, cfg.sm_read_gbs, cfg.sm_write_gbs)
    if not all(math.isfinite(bw) and bw > 0.0 for bw in bws):
        raise ValueError("所有硬件带宽必须为有限正数")
    return num_ranks


def estimate_ep_sms_and_qps(cfg: EPAnalyticalConfig) -> EPAnalyticalReport:
    """复现 deep_ep/buffers/ep.py 的理论 SM 数量、QP 配额与域瓶颈计算。"""
    num_ranks = _validate_analytical_cfg(cfg)
    use_hybrid = cfg.num_scaleout_ranks > 1 and cfg.allow_hybrid_mode
    num_expected_so = (
        _expected_unique_groups(cfg.num_experts, cfg.num_topk, cfg.num_scaleout_ranks)
        if use_hybrid
        else 0.0
    )
    num_expected_topk = _expected_unique_groups(
        cfg.num_experts, cfg.num_topk, num_ranks
    )

    sm_read = 1.0 / num_expected_topk
    sm_write = 0.0
    rdma_traffic = 0.0
    nvlink_traffic = 0.0

    if use_hybrid:
        sm_write += 1.0 / num_expected_topk
        sm_write += (1.0 / num_expected_topk) * (
            num_expected_so / cfg.num_scaleout_ranks
        )
        rdma_traffic += (1.0 / num_expected_topk) * (
            num_expected_so * (1.0 - 1.0 / cfg.num_scaleout_ranks)
        )
        sm_read += num_expected_so / num_expected_topk
        sm_write += 1.0
        nvlink_traffic += 1.0 - (1.0 / cfg.num_scaleup_ranks)
    else:
        num_rdma_ranks = cfg.num_scaleout_ranks
        num_nvl_ranks = cfg.num_scaleup_ranks
        if num_rdma_ranks > 1:
            sm_write += 1.0 / num_expected_topk
        sm_write += num_nvl_ranks / num_ranks
        nvlink_traffic += (num_nvl_ranks / num_ranks) * (1.0 - 1.0 / num_nvl_ranks)
        rdma_traffic += (num_ranks - num_nvl_ranks) / num_ranks

    if rdma_traffic > 0.0 and (rdma_traffic / cfg.rdma_gbs) > (
        nvlink_traffic / cfg.nvlink_gbs
    ):
        bounded_domain = "RDMA"
        bounded_traffic, bounded_gbs = rdma_traffic, cfg.rdma_gbs
    else:
        bounded_domain = "NVLink"
        bounded_traffic, bounded_gbs = nvlink_traffic, cfg.nvlink_gbs

    raw_sms: float = float(cfg.device_sms)
    if bounded_traffic > 0.0:
        raw_sms = max(
            bounded_gbs / bounded_traffic * sm_read / cfg.sm_read_gbs,
            bounded_gbs / bounded_traffic * sm_write / cfg.sm_write_gbs,
            bounded_gbs
            / bounded_traffic
            * max(0.0, sm_write - nvlink_traffic)
            / cfg.sm_read_gbs,
            bounded_gbs
            / bounded_traffic
            * (sm_read + nvlink_traffic)
            / cfg.sm_write_gbs,
        )
    num_sms = align_up(max(4, math.ceil(raw_sms * 1.3)), 4)
    if not cfg.prefer_overlap_with_compute:
        num_sms = max(num_sms, 64)
    num_sms = min(num_sms, (cfg.device_sms // 2) * 2)

    allocated_qps = (65 if cfg.fast_rdma_atomic else 129) if use_hybrid else 17
    raw_qps = (num_sms * 16 + 1) if use_hybrid else min(num_sms, 9)
    return EPAnalyticalReport(
        recommended_sms=num_sms,
        recommended_qps=min(raw_qps, allocated_qps),
        allocated_qps=allocated_qps,
        bounded_domain=bounded_domain,
        rdma_traffic=rdma_traffic,
        nvlink_traffic=nvlink_traffic,
        sm_read=sm_read,
        sm_write=sm_write,
    )


def compare_wire_latencies(
    num_tokens: int,
    hidden: int,
    num_topk: int,
    num_scaleout_ranks: int,
    rdma_gbs: float = 50.0,
    alpha_us: float = 2.0,
    attn_us: float = 180.0,
) -> tuple[WireLatencyComparison, ...]:
    """按 alpha + bytes/BW 解析模型比较四种通信编码在跨机阶段的传输耗时与重叠比例。"""
    if (
        num_tokens <= 0
        or hidden <= 0
        or hidden % GROUP_SIZE != 0
        or num_topk <= 0
        or num_scaleout_ranks <= 1
        or not math.isfinite(rdma_gbs)
        or rdma_gbs <= 0.0
        or not math.isfinite(alpha_us)
        or alpha_us < 0.0
        or not math.isfinite(attn_us)
        or attn_us <= 0.0
    ):
        raise ValueError("compare_wire_latencies 参数非法")

    num_groups = ceil_div(hidden, GROUP_SIZE)
    specs = (
        ("Dispatch BF16", 2, 0, True),
        ("Dispatch FP8+FP32", 1, num_groups, True),
        ("Dispatch FP8+UE8M0x4", 1, ceil_div(num_groups, 4), True),
    )
    results: list[WireLatencyComparison] = []
    # 最坏情况假设每 token 命中远端节点集合按 min(num_topk, num_scaleout_ranks - 1) 估算
    remote_copies = float(min(num_topk, num_scaleout_ranks - 1))
    for name, elem_size, sf_packs, with_meta in specs:
        layout = compute_token_layout(
            TokenLayoutSpec(
                hidden=hidden,
                elem_size=elem_size,
                num_sf_packs=sf_packs,
                num_topk=num_topk,
                with_metadata=with_meta,
                with_mbarrier=False,
            )
        )
        total_wire_bytes = num_tokens * remote_copies * layout.data_bytes
        wire_us = alpha_us + total_wire_bytes / (rdma_gbs * 1e3)
        results.append(
            WireLatencyComparison(
                mode=name,
                payload_bytes_per_token=layout.data_bytes,
                wire_latency_us=wire_us,
                overlap_ratio_vs_attn=wire_us / attn_us,
            )
        )

    # Combine v1.2.1 LogFMT-10 对照（每 128 通道 160B 载荷 + 4B amax/amin 元数据）
    logfmt_payload = num_groups * (128 * 10 // 8 + 4)
    logfmt_total_bytes = num_tokens * remote_copies * logfmt_payload
    logfmt_us = alpha_us + logfmt_total_bytes / (rdma_gbs * 1e3)
    results.append(
        WireLatencyComparison(
            mode="Combine LogFMT-10 (v1.2.1)",
            payload_bytes_per_token=logfmt_payload,
            wire_latency_us=logfmt_us,
            overlap_ratio_vs_attn=logfmt_us / attn_us,
        )
    )
    return tuple(results)


def run_pytorch_cpu_probe() -> dict[str, Any]:
    """在支持 PyTorch 的 CPU 环境下实测 FP8 E4M3FN、UE8M0 还原与 TMA 步长。"""
    try:
        import torch
    except ModuleNotFoundError:
        return {"torch_available": False, "status": "skipped_torch_unavailable"}

    torch.manual_seed(1106)
    m, n = 4, 256
    x = torch.randn((m, n), dtype=torch.bfloat16) * 1.5
    # 注入通道级离群值，验证 1x128 分组隔离效应
    x[0, 3] = 320.0
    x[0, 200] = 0.05

    # 1. 对照 DeepEP per_token_cast_to_fp8（非幂次连续缩放）
    x_view = x.view(m, -1, GROUP_SIZE)
    amax = x_view.abs().float().amax(dim=2).clamp(FP8_MARGIN)
    q_torch = (x_view * (FP8_E4M3_MAX / amax.unsqueeze(2))).to(torch.float8_e4m3fn)
    scale_inv_torch = amax / FP8_E4M3_MAX
    recon_torch = (q_torch.to(torch.float32) * scale_inv_torch.unsqueeze(2)).view(m, n)

    row0_ref = quantize_row_fp8_blockwise(
        [float(v) for v in x[0].tolist()], round_scale=False, use_ue8m0=False
    )
    row0_torch = [float(v) for v in recon_torch[0].tolist()]
    max_diff_vs_torch = max(abs(row0_ref.q_vals[i] - row0_torch[i]) for i in range(n))

    # 2. 验证 round_scale + UE8M0 指数字节移位还原（对应 deep_ep/utils/math.py:51-53）
    row0_ue8 = quantize_row_fp8_blockwise(
        [float(v) for v in x[0].tolist()], round_scale=True, use_ue8m0=True
    )
    packed_i32 = torch.tensor([[row0_ue8.sf_packs_u32[0]]], dtype=torch.int32)
    unpacked_u8 = packed_i32.view(torch.uint8)[:1, :2]
    restored_f32 = (unpacked_u8.to(torch.int32) << 23).view(torch.float32)
    ue8_diff = max(
        abs(float(restored_f32[0, i].item()) - row0_ue8.scales_inv[i]) for i in range(2)
    )

    # 3. 验证 TMA 对齐列优先 stride（对应 csrc/buffers/ep.hpp:718-722）
    num_alloc, num_sf_packs = 13, 2
    col_major_stride = (1, align_up(num_alloc, ALIGNED_SF_PACKS))
    sf_col = torch.empty_strided(
        (num_alloc, num_sf_packs), col_major_stride, dtype=torch.float32
    )
    sf_col.zero_()
    sf_col[:, 0] = torch.arange(num_alloc, dtype=torch.float32)
    sf_col[:, 1] = torch.arange(num_alloc, dtype=torch.float32) + 100.0
    flat_storage = sf_col.untyped_storage()
    col1_base_elem = sf_col.stride(1)

    return {
        "torch_available": True,
        "torch_version": torch.__version__,
        "row0_max_diff_vs_torch_fp8": max_diff_vs_torch,
        "ue8m0_shift_restore_max_diff": ue8_diff,
        "tma_col_major_shape": list(sf_col.shape),
        "tma_col_major_stride": list(sf_col.stride()),
        "tma_col_major_is_contiguous": bool(sf_col.is_contiguous()),
        "tma_col_major_storage_bytes": int(flat_storage.nbytes()),
        "tma_col1_aligned_to_16B": (col1_base_elem * 4) % 16 == 0,
    }
