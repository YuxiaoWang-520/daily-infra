"""第 11.06 节实验导出脚本：运行练习参考实现与 PyTorch CPU 探针并原子写入 JSON。"""

from __future__ import annotations

import argparse
import json
import os
import stat
from dataclasses import asdict
from pathlib import Path
from typing import Any

from answers import (
    compare_combine_reduction_paths,
    compare_wire_latencies,
    compute_token_layout,
    decode_ibgda_finish_counter,
    encode_ibgda_finish_counter,
    estimate_ep_sms_and_qps,
    plan_recv_sf_layout,
    quantize_row_fp8_blockwise,
    run_pytorch_cpu_probe,
)
from exercises import (
    EPAnalyticalConfig,
    RecvSfLayoutSpec,
    TokenLayoutSpec,
)


def _open_dir_nofollow_mkdir(target_dir: Path) -> int:
    """逐级无符号链接校验并打开目标目录的文件描述符（拒绝 '..' 与 symlink）。"""
    if ".." in target_dir.parts:
        raise ValueError(f"安全拒绝：路径中不允许包含 '..'：{target_dir}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    if target_dir.is_absolute():
        cur_fd = os.open(target_dir.anchor, dir_flags)
        rel_parts = target_dir.relative_to(target_dir.anchor).parts
    else:
        cur_fd = os.open(".", dir_flags)
        rel_parts = target_dir.parts

    for part in rel_parts:
        if part in ("", "."):
            continue
        try:
            os.mkdir(part, mode=0o755, dir_fd=cur_fd)
        except FileExistsError:
            pass
        try:
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
        except OSError as exc:
            os.close(cur_fd)
            raise ValueError(f"安全拒绝：路径分量 {part!r} 为符号链接或非目录") from exc
        os.close(cur_fd)
        cur_fd = next_fd
    return cur_fd


def _write_text_nofollow(path: Path, content: str) -> None:
    """基于 dir_fd + O_NOFOLLOW + mkstemp + os.replace 原子写入，消除 TOCTOU。"""
    if path.name in ("", ".", ".."):
        raise ValueError(f"非法输出文件名：{path}")
    dir_fd = _open_dir_nofollow_mkdir(path.parent)
    tmp_name = f".{path.name}.{os.getpid()}.tmp"
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    tmp_fd = -1
    fd_wrapped = False
    try:
        tmp_fd = os.open(tmp_name, file_flags, mode=0o644, dir_fd=dir_fd)
        fh = os.fdopen(tmp_fd, "w", encoding="utf-8")
        fd_wrapped = True
        with fh:
            fh.write(content)
        try:
            st = os.lstat(path.name, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"安全拒绝：目标文件 {path} 是符号链接")
        except FileNotFoundError:
            pass
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        if tmp_fd >= 0 and not fd_wrapped:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def build_summary() -> dict[str, Any]:
    """汇总两道练习的关键数值算例、解析估算与 PyTorch CPU 实测结果。"""
    sample_row = [0.05] * 127 + [3.0] + [0.01] * 127 + [320.0]
    q_cont = quantize_row_fp8_blockwise(sample_row, round_scale=False, use_ue8m0=False)
    q_ue8 = quantize_row_fp8_blockwise(sample_row, round_scale=True, use_ue8m0=True)

    token_bf16 = compute_token_layout(
        TokenLayoutSpec(hidden=7168, elem_size=2, num_sf_packs=0, num_topk=8)
    )
    token_fp8_fp32 = compute_token_layout(
        TokenLayoutSpec(hidden=7168, elem_size=1, num_sf_packs=56, num_topk=8)
    )
    token_fp8_ue8 = compute_token_layout(
        TokenLayoutSpec(hidden=7168, elem_size=1, num_sf_packs=14, num_topk=8)
    )
    token_fp8_smem = compute_token_layout(
        TokenLayoutSpec(
            hidden=7168,
            elem_size=1,
            num_sf_packs=14,
            num_topk=8,
            with_metadata=True,
            with_mbarrier=True,
        )
    )

    sf_row = plan_recv_sf_layout(
        RecvSfLayoutSpec(
            num_ranks=8,
            num_max_tokens_per_rank=128,
            num_experts=64,
            num_topk=8,
            hidden=7168,
            use_ue8m0=True,
            expert_alignment=128,
            do_expand=True,
            use_tma_aligned_col_major_sf=False,
        )
    )
    sf_col = plan_recv_sf_layout(
        RecvSfLayoutSpec(
            num_ranks=8,
            num_max_tokens_per_rank=128,
            num_experts=64,
            num_topk=8,
            hidden=7168,
            use_ue8m0=True,
            expert_alignment=128,
            do_expand=True,
            use_tma_aligned_col_major_sf=True,
        )
    )

    # 模拟 Combine 抵消型强数值场景：
    # 1) 2 个专家（hadd_bypass=True）：[100.0, 0.375] 在 BF16 下舍入为 100.5
    # 2) 3 个专家（hadd_bypass=False）：[512.0, 0.25, -512.0] BF16 吞掉 0.25，FP32 保留
    combine_2exp = compare_combine_reduction_paths(
        [[100.0, 0.05], [0.375, 0.05]], output_fp32=False
    )
    combine_3exp = compare_combine_reduction_paths(
        [[512.0, 1.0], [0.25, 1.0], [-512.0, 1.0]],
        output_fp32=False,
    )

    ep_h800_hybrid = estimate_ep_sms_and_qps(
        EPAnalyticalConfig(
            num_experts=256,
            num_topk=8,
            num_scaleout_ranks=8,
            num_scaleup_ranks=8,
            device_sms=132,
            prefer_overlap_with_compute=True,
            allow_hybrid_mode=True,
            rdma_gbs=50.0,
            nvlink_gbs=160.0,
        )
    )
    wire_m64 = compare_wire_latencies(
        num_tokens=64,
        hidden=7168,
        num_topk=8,
        num_scaleout_ranks=8,
        rdma_gbs=50.0,
        alpha_us=2.0,
        attn_us=180.0,
    )

    return {
        "exercise1_fp8_quant": {
            "continuous_scales_inv": list(q_cont.scales_inv),
            "continuous_rel_l2_err": q_cont.rel_l2_err,
            "ue8m0_scales_inv": list(q_ue8.scales_inv),
            "ue8m0_bytes_hex": [hex(b) for b in q_ue8.ue8m0_bytes],
            "ue8m0_pack_u32_hex": [hex(p) for p in q_ue8.sf_packs_u32],
            "ue8m0_rel_l2_err": q_ue8.rel_l2_err,
        },
        "exercise1_token_layouts": {
            "bf16": asdict(token_bf16),
            "fp8_fp32_sf": asdict(token_fp8_fp32),
            "fp8_ue8m0x4_sf": asdict(token_fp8_ue8),
            "fp8_ue8m0x4_smem_mbarrier": asdict(token_fp8_smem),
        },
        "exercise1_recv_sf_layouts": {
            "row_major": asdict(sf_row),
            "tma_col_major": asdict(sf_col),
        },
        "exercise2_ibgda_counter": {
            "zero_sent_encoded": encode_ibgda_finish_counter(0),
            "zero_sent_decoded": decode_ibgda_finish_counter(
                encode_ibgda_finish_counter(0)
            ),
            "sixteen_sent_encoded": encode_ibgda_finish_counter(16),
            "sixteen_sent_decoded": decode_ibgda_finish_counter(
                encode_ibgda_finish_counter(16)
            ),
            "not_arrived_decoded": decode_ibgda_finish_counter(0),
        },
        "exercise2_combine_precision": {
            "two_experts_hadd_bypass": {
                "enable_hadd_bypass": combine_2exp.enable_hadd_bypass,
                "hadd_max_abs_err": combine_2exp.hadd_max_abs_err,
                "fp32_accum_max_abs_err": combine_2exp.fp32_accum_max_abs_err,
            },
            "three_experts_fp32_path": {
                "enable_hadd_bypass": combine_3exp.enable_hadd_bypass,
                "hadd_bypass_vals_col0": combine_3exp.hadd_bypass_vals[0],
                "fp32_accum_vals_col0": combine_3exp.fp32_accum_vals[0],
                "hadd_max_abs_err": combine_3exp.hadd_max_abs_err,
                "fp32_accum_max_abs_err": combine_3exp.fp32_accum_max_abs_err,
            },
        },
        "exercise2_analytical_ep64": asdict(ep_h800_hybrid),
        "exercise2_wire_latency_m64": [asdict(item) for item in wire_m64],
        "pytorch_cpu_probe": run_pytorch_cpu_probe(),
    }


def main() -> int:
    """CLI 入口：运行算例与探针并导出 JSON。"""
    parser = argparse.ArgumentParser(description="导出第 11.06 节验证结果。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/runs/cpu"),
        help="结果 JSON 输出目录",
    )
    args = parser.parse_args()
    summary = build_summary()
    out_file = args.output_dir / "results.json"
    _write_text_nofollow(
        out_file, json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"Exported verification summary to {out_file}")
    layouts = summary["exercise1_token_layouts"]
    print(
        "TokenLayout(H=7168, topk=8): "
        f"BF16={layouts['bf16']['data_bytes']} B, "
        f"FP8+FP32={layouts['fp8_fp32_sf']['data_bytes']} B, "
        f"FP8+UE8M0x4={layouts['fp8_ue8m0x4_sf']['data_bytes']} B"
    )
    probe = summary["pytorch_cpu_probe"]
    if probe.get("torch_available"):
        print(
            f"PyTorch {probe['torch_version']} CPU probe: "
            f"fp8_diff={probe['row0_max_diff_vs_torch_fp8']:.3e}, "
            f"ue8m0_diff={probe['ue8m0_shift_restore_max_diff']:.3e}, "
            f"col_stride={probe['tma_col_major_stride']}"
        )
    else:
        print(f"PyTorch probe skipped: {probe['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
