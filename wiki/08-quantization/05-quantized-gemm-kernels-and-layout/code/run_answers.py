"""Export fresh CPU verification results for Section 08.05 without overwriting."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from answers import (
    A100_SXM4_SPEC,
    H100_SXM5_SPEC,
    DequantOverheadSpec,
    GemmWorkload,
    dequant_interleaved_uint32_fp16,
    dequant_nibble_fp16_trick,
    evaluate_gemm_schemes,
    find_crossover_batch_sizes,
    pack_int4_uint32,
    repack_marlin_tile_16x64,
    simulate_marlin_tile_matmul_16x64,
    unpack_int4_uint32,
)


def build_exercise1_report() -> dict[str, object]:
    """Run exhaustive Exercise 1 checks against torch.float16."""
    sample = [0, 1, 2, 3, 4, 5, 6, 7]
    seq_word = pack_int4_uint32(sample, interleaved=False)
    ilv_word = pack_int4_uint32(sample, interleaved=True)

    all_16_nibbles: list[dict[str, object]] = []
    all_16_exact = True
    for q in range(16):
        raw_bits, u4_val = dequant_nibble_fp16_trick(q, signed_k_u4b8=False)
        _, s4_val = dequant_nibble_fp16_trick(q, signed_k_u4b8=True)
        torch_val = (
            torch.tensor([raw_bits], dtype=torch.uint16).view(torch.float16)
            - torch.tensor(1024.0, dtype=torch.float16)
        ).item()
        exact = u4_val == torch_val and s4_val == float(q - 8)
        all_16_exact = all_16_exact and exact
        all_16_nibbles.append(
            {
                "q": q,
                "injected_fp16_hex": f"0x{raw_bits:04X}",
                "unsigned_fp16": u4_val,
                "signed_kU4B8_fp16": s4_val,
                "torch_fp16_exact_match": exact,
            }
        )

    # Verify Marlin 16x64 tile repack + register dequant GEMM against torch.matmul
    gen = torch.Generator().manual_seed(20261202)
    q_grid = torch.randint(0, 16, (16, 64), generator=gen, dtype=torch.int64)
    scales = torch.rand(64, generator=gen, dtype=torch.float16) * 0.25 + 0.05
    act = torch.randn(4, 16, generator=gen, dtype=torch.float16) * 0.5
    repacked = repack_marlin_tile_16x64(q_grid.tolist())
    sim_out = torch.tensor(
        simulate_marlin_tile_matmul_16x64(
            act.tolist(), repacked, scales.tolist(), signed_k_u4b8=True
        ),
        dtype=torch.float32,
    )
    w_deq = (q_grid.to(torch.float16) - 8.0) * scales.unsqueeze(0)
    ref_out = torch.matmul(act.to(torch.float32), w_deq.to(torch.float32))
    max_abs_err = float((sim_out - ref_out).abs().max().item())

    return {
        "sample_logical_8x_int4": sample,
        "sequential_uint32_hex": f"0x{seq_word:08X}",
        "interleaved_uint32_hex": f"0x{ilv_word:08X}",
        "unpacked_interleaved": list(unpack_int4_uint32(ilv_word, interleaved=True)),
        "dequant_9inst_unsigned": list(dequant_interleaved_uint32_fp16(ilv_word)),
        "dequant_9inst_signed_kU4B8": list(
            dequant_interleaved_uint32_fp16(ilv_word, signed_k_u4b8=True)
        ),
        "all_16_nibble_verification": all_16_nibbles,
        "all_16_exact_match": all_16_exact,
        "marlin_16x64_tile_repack_words": len(repacked),
        "marlin_16x64_tile_gemm_max_abs_err": max_abs_err,
    }


def build_exercise2_report() -> dict[str, object]:
    """Run analytical HBM traffic and Roofline batch-size sweeps for 4096x4096."""
    sample_ms = [1, 8, 16, 32, 64, 128, 192, 256, 384, 512]
    h100_deq = DequantOverheadSpec(
        tile_m=64,
        dequant_throughput_gweights_s=12000.0,
        unhidden_dequant_fraction=0.25,
        tc_efficiency_ratio=0.90,
    )
    ideal_deq = DequantOverheadSpec(
        tile_m=64,
        dequant_throughput_gweights_s=1e9,
        unhidden_dequant_fraction=0.0,
        tc_efficiency_ratio=1.0,
    )
    a100_deq = DequantOverheadSpec(
        tile_m=64,
        dequant_throughput_gweights_s=8000.0,
        unhidden_dequant_fraction=0.25,
        tc_efficiency_ratio=0.90,
    )

    h100_sweep: list[dict[str, object]] = []
    for m in sample_ms:
        wl = GemmWorkload(m=m, n=4096, k=4096, group_size=128, has_zero_point=False)
        res = evaluate_gemm_schemes(wl, H100_SXM5_SPEC, h100_deq)
        h100_sweep.append(
            {
                "m": m,
                "schemes": {name: asdict(val) for name, val in res.items()},
                "fused_vs_fp16_speedup": (
                    res["fp16_baseline"].total_time_us
                    / res["fused_w4a16"].total_time_us
                ),
                "naive_vs_fp16_speedup": (
                    res["fp16_baseline"].total_time_us
                    / res["naive_two_kernel_w4a16"].total_time_us
                ),
                "fp8_vs_fused_speedup": (
                    res["fused_w4a16"].total_time_us / res["fp8_w8a8"].total_time_us
                ),
            }
        )

    g32_m1 = evaluate_gemm_schemes(
        GemmWorkload(m=1, n=4096, k=4096, group_size=32, has_zero_point=False),
        H100_SXM5_SPEC,
        h100_deq,
    )

    return {
        "model_note": (
            "Analytical HBM byte-traffic and Roofline + dequant overhead estimates "
            "using published GPU datasheet peaks; not GPU hardware measurements."
        ),
        "h100_spec": asdict(H100_SXM5_SPEC),
        "a100_spec": asdict(A100_SXM4_SPEC),
        "h100_dequant_spec": asdict(h100_deq),
        "a100_dequant_spec": asdict(a100_deq),
        "h100_4096x4096_g128_sweep": h100_sweep,
        "h100_4096x4096_g32_m1_hbm_mib": {
            name: round(val.hbm_mib, 6) for name, val in g32_m1.items()
        },
        "crossovers": {
            "h100_realistic_dequant_g128": find_crossover_batch_sizes(
                4096, 4096, H100_SXM5_SPEC, h100_deq, group_size=128, max_m=512
            ),
            "h100_ideal_zero_overhead_g128": find_crossover_batch_sizes(
                4096, 4096, H100_SXM5_SPEC, ideal_deq, group_size=128, max_m=512
            ),
            "a100_realistic_dequant_g128": find_crossover_batch_sizes(
                4096, 4096, A100_SXM4_SPEC, a100_deq, group_size=128, max_m=512
            ),
            "a100_ideal_zero_overhead_g128": find_crossover_batch_sizes(
                4096, 4096, A100_SXM4_SPEC, ideal_deq, group_size=128, max_m=512
            ),
        },
    }


def _validate_output_target(output_dir: Path) -> Path:
    if output_dir.is_symlink():
        raise ValueError(f"--output-dir must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output-dir exists and is not a directory: {output_dir}")
    out_path = output_dir / "results.json"
    if out_path.is_symlink() or out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
    return out_path


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, compute verification report in memory, and save JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir
    out_path = _validate_output_target(output_dir)

    report = {
        "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "exercise1": build_exercise1_report(),
        "exercise2": build_exercise2_report(),
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    output_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Saved {out_path} from actual CPU verification.")


if __name__ == "__main__":
    main()
