"""第 11.06 节代码练习模板：MoE 低延迟 EP 通信与 FP8 块级缩放融合。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

GROUP_SIZE = 128
FP8_E4M3_MAX = 448.0
FP8_MARGIN = 1e-4
TMA_ALIGNMENT_BYTES = 32
RDMA_ALIGNMENT_BYTES = 64
ALLOC_ALIGNMENT_BYTES = 2 * 1024 * 1024
MBARRIER_BYTES = 8
ALIGNED_SF_PACKS = 4


@dataclass(frozen=True)
class QuantizeBlockResult:
    """单行输入经 1x128 块级 FP8 量化与 UE8M0 打包后的数值与误差报告。"""

    q_vals: tuple[float, ...]
    q_codes: tuple[int, ...]
    scales_inv: tuple[float, ...]
    ue8m0_bytes: tuple[int, ...]
    sf_packs_u32: tuple[int, ...]
    max_abs_err: float
    rel_l2_err: float


@dataclass(frozen=True)
class TokenLayoutSpec:
    """对应 DeepEP layout::TokenLayout 的单 token 消息字节布局配置。"""

    hidden: int
    elem_size: int
    num_sf_packs: int
    num_topk: int
    with_metadata: bool = True
    with_mbarrier: bool = False


@dataclass(frozen=True)
class TokenLayoutReport:
    """单个 token 在片上 SMEM 或网络包中的字节偏移与对齐总大小。"""

    num_hidden_bytes: int
    num_sf_bytes: int
    num_metadata_bytes: int
    data_bytes: int
    total_bytes: int
    sf_offset: int
    metadata_offset: int
    mbarrier_offset: Optional[int]


@dataclass(frozen=True)
class RecvSfLayoutSpec:
    """无 CPU 同步（do_cpu_sync=False）下接收端缩放因子缓冲区分配参数。"""

    num_ranks: int
    num_max_tokens_per_rank: int
    num_experts: int
    num_topk: int
    hidden: int
    use_ue8m0: bool
    expert_alignment: int
    do_expand: bool
    use_tma_aligned_col_major_sf: bool


@dataclass(frozen=True)
class RecvSfLayoutReport:
    """接收端缩放因子张量步长与最坏容量占用结果。"""

    worst_case_recv_tokens: int
    worst_case_expanded_tokens: int
    num_allocated_tokens: int
    num_sf_packs: int
    sf_token_stride: int
    sf_hidden_stride: int
    sf_buffer_bytes: int


@dataclass(frozen=True)
class CombinePathComparison:
    """对比 DeepEP combine_utils.cuh 中 BF162 快路径与 FP32 累加路径的误差。"""

    enable_hadd_bypass: bool
    hadd_bypass_vals: tuple[float, ...]
    fp32_accum_vals: tuple[float, ...]
    fp64_ref_vals: tuple[float, ...]
    hadd_max_abs_err: float
    fp32_accum_max_abs_err: float
    hadd_rel_l2_err: float
    fp32_accum_rel_l2_err: float


@dataclass(frozen=True)
class EPAnalyticalConfig:
    """对应 DeepEP EPBuffer.get_theoretical_num_sms/qps 的解析估算配置。"""

    num_experts: int
    num_topk: int
    num_scaleout_ranks: int
    num_scaleup_ranks: int
    device_sms: int
    prefer_overlap_with_compute: bool = True
    allow_hybrid_mode: bool = True
    rdma_gbs: float = 50.0
    nvlink_gbs: float = 160.0
    sm_read_gbs: float = 12.0
    sm_write_gbs: float = 12.0
    fast_rdma_atomic: bool = True


@dataclass(frozen=True)
class EPAnalyticalReport:
    """解析模型输出的 SM、QP 配额与瓶颈通信域报告。"""

    recommended_sms: int
    recommended_qps: int
    allocated_qps: int
    bounded_domain: str
    rdma_traffic: float
    nvlink_traffic: float
    sm_read: float
    sm_write: float


@dataclass(frozen=True)
class WireLatencyComparison:
    """给定 batch 下不同载荷编码的跨机传输延迟与微批重叠占比（解析模型）。"""

    mode: str
    payload_bytes_per_token: int
    wire_latency_us: float
    overlap_ratio_vs_attn: float


def quantize_row_fp8_blockwise(
    values: Sequence[float],
    round_scale: bool = False,
    use_ue8m0: bool = False,
) -> QuantizeBlockResult:
    """对单行张量执行 1x128 块级 FP8 E4M3FN 量化，并支持幂次缩放与 UE8M0x4 打包。"""
    raise NotImplementedError("请在练习一中实现 1x128 块级 FP8 量化与 UE8M0 打包")


def compute_token_layout(spec: TokenLayoutSpec) -> TokenLayoutReport:
    """按 DeepEP TokenLayout 对齐规则计算 hidden、SF、metadata 与 mbarrier 偏移。"""
    raise NotImplementedError("请在练习一中实现 TokenLayout 字节偏移与对齐计算")


def plan_recv_sf_layout(spec: RecvSfLayoutSpec) -> RecvSfLayoutReport:
    """按 do_cpu_sync=False 最坏容量公式规划行优先或 TMA 列优先缩放因子布局。"""
    raise NotImplementedError("请在练习一中实现接收端缩放因子布局规划")


def compare_combine_reduction_paths(
    expert_outputs: Sequence[Sequence[float]],
    biases: Sequence[Sequence[float]] = (),
    output_fp32: bool = False,
) -> CombinePathComparison:
    """模拟 combine_utils.cuh 的 BF162 快路径与 FP32 累加路径并统计相对 FP64 的误差。"""
    raise NotImplementedError("请在练习二中实现 Combine 双路径数值对比")


def estimate_ep_sms_and_qps(cfg: EPAnalyticalConfig) -> EPAnalyticalReport:
    """复现 DeepEP V2.6 的理论 SM 数量、QP 数量及 RDMA/NVLink 瓶颈判断。"""
    raise NotImplementedError("请在练习二中实现 SM 与 QP 解析预算模型")


def compare_wire_latencies(
    num_tokens: int,
    hidden: int,
    num_topk: int,
    num_scaleout_ranks: int,
    rdma_gbs: float = 50.0,
    alpha_us: float = 2.0,
    attn_us: float = 180.0,
) -> tuple[WireLatencyComparison, ...]:
    """比较 BF16、FP8+FP32、FP8+UE8M0x4 与 LogFMT-10 的跨机传输延迟与掩盖率。"""
    raise NotImplementedError("请在练习二中实现跨机载荷编码传输延迟模型")
