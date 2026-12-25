"""第 11.06 节单元测试：覆盖 FP8 1x128 量化、TokenLayout、TMA SF、IBGDA 与解析估算。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import typing
import unittest
from pathlib import Path
from unittest import mock

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from answers import (  # noqa: E402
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
from exercises import (  # noqa: E402
    EPAnalyticalConfig,
    RecvSfLayoutSpec,
    TokenLayoutReport,
    TokenLayoutSpec,
)


class TestMoELowLatencyEP(unittest.TestCase):
    """验证练习一与练习二的数值正确性、布局对齐与边界检查。"""

    def test_blockwise_fp8_and_ue8m0_packing(self) -> None:
        """验证 1x128 分组隔离、2 的幂缩放上界、全零与饱和边界及 UE8M0 打包。"""
        row = [0.05] * 127 + [3.0] + [0.01] * 127 + [320.0]
        res_cont = quantize_row_fp8_blockwise(row, round_scale=False, use_ue8m0=False)
        res_ue8 = quantize_row_fp8_blockwise(row, round_scale=True, use_ue8m0=True)

        self.assertEqual(len(res_cont.q_vals), 256)
        self.assertEqual(len(res_cont.scales_inv), 2)
        self.assertAlmostEqual(res_cont.scales_inv[0], 3.0 / 448.0, places=7)
        self.assertAlmostEqual(res_cont.scales_inv[1], 320.0 / 448.0, places=6)
        # Group 0: 3.0/448 -> ceil(log2) = -7 -> 2^-7 (bias 120=0x78)
        # Group 1: 320/448 -> ceil(log2) = 0 -> 2^0 (bias 127=0x7F)
        self.assertEqual(res_ue8.scales_inv, (2.0**-7, 1.0))
        self.assertEqual(res_ue8.ue8m0_bytes, (0x78, 0x7F))
        self.assertEqual(res_ue8.sf_packs_u32, (0x7F78,))
        self.assertLess(res_cont.rel_l2_err, 0.05)
        self.assertLess(res_ue8.rel_l2_err, 0.05)

        # 全零与极端大值边界（FP8_MARGIN=1e-4 防除零与 ±448 饱和）
        zeros = quantize_row_fp8_blockwise([0.0] * 128)
        self.assertAlmostEqual(zeros.scales_inv[0], 1e-4 / 448.0, places=10)
        self.assertEqual(zeros.rel_l2_err, 0.0)
        large = quantize_row_fp8_blockwise([448.0] * 128)
        self.assertEqual(large.scales_inv[0], 1.0)
        self.assertEqual(large.q_vals[0], 448.0)

    def test_token_layout_and_tma_col_major_sf(self) -> None:
        """验证 TokenLayout 对齐与 do_cpu_sync=False 下行/列优先与非扩展布局。"""
        bf16_rep = compute_token_layout(
            TokenLayoutSpec(hidden=7168, elem_size=2, num_sf_packs=0, num_topk=8)
        )
        fp8_rep = compute_token_layout(
            TokenLayoutSpec(hidden=7168, elem_size=1, num_sf_packs=14, num_topk=8)
        )
        smem_rep = compute_token_layout(
            TokenLayoutSpec(
                hidden=7168,
                elem_size=1,
                num_sf_packs=14,
                num_topk=8,
                with_mbarrier=True,
            )
        )
        self.assertEqual(bf16_rep.data_bytes, 14464)
        self.assertEqual(fp8_rep.data_bytes, 7360)
        self.assertEqual(smem_rep.total_bytes - fp8_rep.total_bytes, 32)
        self.assertEqual(smem_rep.mbarrier_offset, fp8_rep.data_bytes)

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
        self.assertEqual(sf_col.worst_case_recv_tokens, 1024)
        self.assertEqual(sf_col.worst_case_expanded_tokens, 9216)
        self.assertEqual(sf_col.num_sf_packs, 14)
        self.assertEqual((sf_col.sf_token_stride, sf_col.sf_hidden_stride), (1, 9216))

        sf_row_no_exp = plan_recv_sf_layout(
            RecvSfLayoutSpec(
                num_ranks=8,
                num_max_tokens_per_rank=13,
                num_experts=64,
                num_topk=4,
                hidden=7168,
                use_ue8m0=False,
                expert_alignment=128,
                do_expand=False,
                use_tma_aligned_col_major_sf=False,
            )
        )
        self.assertEqual(sf_row_no_exp.num_allocated_tokens, 104)
        self.assertEqual(sf_row_no_exp.num_sf_packs, 56)
        self.assertEqual(
            (sf_row_no_exp.sf_token_stride, sf_row_no_exp.sf_hidden_stride), (56, 1)
        )

    def test_ibgda_counter_and_combine_precision(self) -> None:
        """验证 IBGDA 负编码计数、bias 强制关闭 hadd_bypass 与高精度累加。"""
        self.assertIsNone(decode_ibgda_finish_counter(0))
        for count in (0, 1, 64):
            enc = encode_ibgda_finish_counter(count)
            self.assertNotEqual(enc, 0)
            self.assertEqual(decode_ibgda_finish_counter(enc), count)

        cmp_3 = compare_combine_reduction_paths(
            [[512.0], [0.25], [-512.0]], output_fp32=False
        )
        self.assertFalse(cmp_3.enable_hadd_bypass)
        self.assertEqual(cmp_3.fp64_ref_vals[0], 0.25)
        self.assertEqual(cmp_3.hadd_bypass_vals[0], 0.0)
        self.assertAlmostEqual(cmp_3.fp32_accum_vals[0], 0.25, places=6)

        cmp_2 = compare_combine_reduction_paths([[100.0], [0.375]], output_fp32=False)
        self.assertTrue(cmp_2.enable_hadd_bypass)
        self.assertEqual(cmp_2.hadd_bypass_vals[0], 100.5)

        cmp_2_fp32 = compare_combine_reduction_paths(
            [[100.0], [0.375]], output_fp32=True
        )
        self.assertFalse(cmp_2_fp32.enable_hadd_bypass)
        self.assertEqual(cmp_2_fp32.fp32_accum_vals[0], 100.375)

        cmp_bias = compare_combine_reduction_paths(
            [[512.0], [-512.0]], biases=[[0.25]], output_fp32=False
        )
        self.assertFalse(cmp_bias.enable_hadd_bypass)
        self.assertAlmostEqual(cmp_bias.fp32_accum_vals[0], 0.25, places=6)

    def test_analytical_sms_qps_and_wire_latencies(self) -> None:
        """验证 Hybrid、Direct 多机（RDMA 瓶颈）与 LogFMT-10 延迟比较。"""
        rep_hybrid = estimate_ep_sms_and_qps(
            EPAnalyticalConfig(
                num_experts=256,
                num_topk=8,
                num_scaleout_ranks=8,
                num_scaleup_ranks=8,
                device_sms=132,
                prefer_overlap_with_compute=True,
                allow_hybrid_mode=True,
                fast_rdma_atomic=False,
            )
        )
        self.assertEqual(rep_hybrid.recommended_sms % 4, 0)
        self.assertGreaterEqual(rep_hybrid.recommended_sms, 4)
        self.assertEqual(rep_hybrid.allocated_qps, 129)
        self.assertEqual(rep_hybrid.bounded_domain, "RDMA")

        rep_direct_multinode = estimate_ep_sms_and_qps(
            EPAnalyticalConfig(
                num_experts=256,
                num_topk=8,
                num_scaleout_ranks=8,
                num_scaleup_ranks=8,
                device_sms=132,
                prefer_overlap_with_compute=True,
                allow_hybrid_mode=False,
            )
        )
        self.assertEqual(rep_direct_multinode.bounded_domain, "RDMA")
        self.assertLess(rep_direct_multinode.recommended_sms, 32)
        self.assertEqual(rep_direct_multinode.allocated_qps, 17)

        rep_no_overlap = estimate_ep_sms_and_qps(
            EPAnalyticalConfig(
                num_experts=256,
                num_topk=8,
                num_scaleout_ranks=1,
                num_scaleup_ranks=8,
                device_sms=132,
                prefer_overlap_with_compute=False,
            )
        )
        self.assertGreaterEqual(rep_no_overlap.recommended_sms, 64)
        self.assertEqual(rep_no_overlap.allocated_qps, 17)

        latencies = compare_wire_latencies(
            num_tokens=64, hidden=7168, num_topk=8, num_scaleout_ranks=8
        )
        by_mode = {item.mode: item for item in latencies}
        self.assertEqual(
            by_mode["Combine LogFMT-10 (v1.2.1)"].payload_bytes_per_token, 9184
        )
        self.assertLess(
            by_mode["Dispatch FP8+UE8M0x4"].wire_latency_us,
            by_mode["Dispatch FP8+FP32"].wire_latency_us,
        )
        self.assertLess(
            by_mode["Combine LogFMT-10 (v1.2.1)"].wire_latency_us,
            by_mode["Dispatch BF16"].wire_latency_us,
        )

    def test_validation_guards_and_py39_type_hints(self) -> None:
        """验证非法参数、NaN/Inf、float32 溢出与 Python 3.9 get_type_hints 兼容。"""
        # 验证 Python 3.9 运行期 get_type_hints 可正常解析 Optional[int]
        self.assertIn("mbarrier_offset", typing.get_type_hints(TokenLayoutReport))
        self.assertIn("return", typing.get_type_hints(decode_ibgda_finish_counter))

        for bad_row in ([], [1.0] * 100, [float("nan")] * 128, [float("inf")] * 128):
            with self.assertRaises(ValueError):
                quantize_row_fp8_blockwise(bad_row)
        with self.assertRaises(ValueError):
            quantize_row_fp8_blockwise([1.0] * 128, round_scale=False, use_ue8m0=True)
        with self.assertRaises(ValueError):
            compute_token_layout(
                TokenLayoutSpec(hidden=16, elem_size=1, num_sf_packs=1, num_topk=4)
            )
        with self.assertRaises(ValueError):
            compute_token_layout(
                TokenLayoutSpec(hidden=128, elem_size=4, num_sf_packs=1, num_topk=4)
            )
        with self.assertRaises(ValueError):
            compute_token_layout(
                TokenLayoutSpec(hidden=128, elem_size=1, num_sf_packs=0, num_topk=33)
            )
        with self.assertRaises(ValueError):
            plan_recv_sf_layout(
                RecvSfLayoutSpec(
                    num_ranks=8,
                    num_max_tokens_per_rank=128,
                    num_experts=63,
                    num_topk=8,
                    hidden=7168,
                    use_ue8m0=True,
                    expert_alignment=128,
                    do_expand=True,
                    use_tma_aligned_col_major_sf=True,
                )
            )
        with self.assertRaises(ValueError):
            encode_ibgda_finish_counter(-1)
        with self.assertRaises(ValueError):
            decode_ibgda_finish_counter(5)
        with self.assertRaises(ValueError):
            compare_combine_reduction_paths([[float("nan")]])
        with self.assertRaises(ValueError):
            compare_combine_reduction_paths([[1e39], [1.0]])
        with self.assertRaises(ValueError):
            estimate_ep_sms_and_qps(
                EPAnalyticalConfig(
                    num_experts=256,
                    num_topk=8,
                    num_scaleout_ranks=2,
                    num_scaleup_ranks=4,
                    device_sms=132,
                    rdma_gbs=float("nan"),
                )
            )
        with self.assertRaises(ValueError):
            compare_wire_latencies(
                num_tokens=64,
                hidden=7168,
                num_topk=8,
                num_scaleout_ranks=8,
                rdma_gbs=float("inf"),
            )

    def test_pytorch_probe_fallback_and_cli_security(self) -> None:
        """验证 PyTorch 探针、Mock 降级分支及 CLI 符号链接/父级逃逸防护。"""
        probe = run_pytorch_cpu_probe()
        if probe["torch_available"]:
            self.assertLess(probe["row0_max_diff_vs_torch_fp8"], 1e-6)
            self.assertEqual(probe["ue8m0_shift_restore_max_diff"], 0.0)
            self.assertTrue(probe["tma_col1_aligned_to_16B"])
        else:
            self.assertEqual(probe["status"], "skipped_torch_unavailable")

        with mock.patch.dict(sys.modules, {"torch": None}):
            fallback = run_pytorch_cpu_probe()
            self.assertEqual(
                fallback,
                {"torch_available": False, "status": "skipped_torch_unavailable"},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir).resolve()
            out_dir = tmp_path / "runs"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CODE_DIR / "run_answers.py"),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=CODE_DIR.parent,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIn("exercise1_token_layouts", data)

            # 拒绝直接 symlink 与 nonexistent/../symlink 路径逃逸
            link_dir = tmp_path / "link_out"
            link_dir.symlink_to(out_dir)
            for bad_out in (link_dir, tmp_path / "nonexistent" / ".." / "link_out"):
                proc_bad = subprocess.run(
                    [
                        sys.executable,
                        str(CODE_DIR / "run_answers.py"),
                        "--output-dir",
                        str(bad_out),
                    ],
                    cwd=CODE_DIR.parent,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
