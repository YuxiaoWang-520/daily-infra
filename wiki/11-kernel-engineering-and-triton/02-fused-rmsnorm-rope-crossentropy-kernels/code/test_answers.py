"""Unit tests for Section 11.02 exercises, reference answers, and atomic runner."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F

import answers
import exercises
import run_answers


def _independent_rope_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: answers.RoPELayout,
) -> torch.Tensor:
    """Completely independent 3D/4D RoPE reference via explicit 2x2 matrix ops."""
    half = cos.shape[-1]
    rotary_dim = 2 * half
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_rot = x[..., :rotary_dim].to(acc_dtype)
    c = cos.unsqueeze(-2).to(acc_dtype)
    s = sin.unsqueeze(-2).to(acc_dtype)

    out_rot = torch.empty_like(x_rot)
    if layout == "neox":
        for k in range(half):
            u = x_rot[..., k]
            v = x_rot[..., half + k]
            out_rot[..., k] = u * c[..., k] - v * s[..., k]
            out_rot[..., half + k] = v * c[..., k] + u * s[..., k]
    else:
        for k in range(half):
            u = x_rot[..., 2 * k]
            v = x_rot[..., 2 * k + 1]
            out_rot[..., 2 * k] = u * c[..., k] - v * s[..., k]
            out_rot[..., 2 * k + 1] = v * c[..., k] + u * s[..., k]

    rotated = out_rot.to(x.dtype)
    if rotary_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


class TestExerciseParity(unittest.TestCase):
    """Ensure exercises.py and answers.py keep 100% public signature parity."""

    PUBLIC_DATACLASSES: tuple[str, ...] = (
        "ResidualRMSNormForwardOutput",
        "ResidualRMSNormBackwardOutput",
        "RoPEOutput",
        "RoPEBackwardOutput",
        "LinearCEOptions",
        "FusedLinearCrossEntropyOutput",
        "RMSNormCostConfig",
        "RoPECostConfig",
        "FusionCostSummary",
        "LinearCEConfig",
        "LinearCEMemoryTrafficReport",
        "VocabularySweepRow",
    )

    PUBLIC_FUNCTIONS: tuple[str, ...] = (
        "fused_residual_rmsnorm_forward",
        "fused_residual_rmsnorm_backward",
        "build_rope_cos_sin_cache",
        "fused_rope_forward",
        "fused_rope_backward",
        "chunked_fused_linear_cross_entropy",
        "analyze_rmsnorm_fusion",
        "analyze_rope_fusion",
        "analyze_fused_linear_ce_memory_and_traffic",
        "sweep_vocab_configs",
        "run_exercise1_suite",
        "run_exercise2_suite",
    )

    def test_dataclass_identity_and_field_parity(self) -> None:
        for name in self.PUBLIC_DATACLASSES:
            ex_cls = getattr(exercises, name)
            an_cls = getattr(answers, name)
            self.assertIs(ex_cls, an_cls, msg=f"Re-export mismatch for {name}")
            ex_fields = [
                (f.name, f.type, f.default) for f in dataclasses.fields(ex_cls)
            ]
            an_fields = [
                (f.name, f.type, f.default) for f in dataclasses.fields(an_cls)
            ]
            self.assertEqual(ex_fields, an_fields, msg=f"Dataclass mismatch for {name}")

    def test_function_signature_parity_and_not_implemented(self) -> None:
        for name in self.PUBLIC_FUNCTIONS:
            ex_fn = getattr(exercises, name)
            an_fn = getattr(answers, name)
            self.assertEqual(
                inspect.signature(ex_fn),
                inspect.signature(an_fn),
                msg=f"Signature mismatch for {name}",
            )

        dummy_2d = torch.ones((2, 4), dtype=torch.float32)
        dummy_1d = torch.ones((4,), dtype=torch.float32)
        dummy_rstd = torch.ones((2,), dtype=torch.float32)
        dummy_q = torch.ones((2, 2, 4), dtype=torch.float32)
        dummy_cs = torch.ones((2, 2), dtype=torch.float32)
        dummy_tgt = torch.zeros((2,), dtype=torch.int64)

        with self.assertRaises(NotImplementedError):
            exercises.fused_residual_rmsnorm_forward(dummy_2d, dummy_2d, dummy_1d)
        with self.assertRaises(NotImplementedError):
            exercises.fused_residual_rmsnorm_backward(
                dummy_2d, None, dummy_2d, dummy_rstd, dummy_1d
            )
        with self.assertRaises(NotImplementedError):
            exercises.build_rope_cos_sin_cache(4, 4)
        with self.assertRaises(NotImplementedError):
            exercises.fused_rope_forward(dummy_q, dummy_q, dummy_cs, dummy_cs)
        with self.assertRaises(NotImplementedError):
            exercises.fused_rope_backward(dummy_q, dummy_q, dummy_cs, dummy_cs)
        with self.assertRaises(NotImplementedError):
            exercises.chunked_fused_linear_cross_entropy(dummy_2d, dummy_2d, dummy_tgt)
        with self.assertRaises(NotImplementedError):
            exercises.analyze_rmsnorm_fusion(
                exercises.RMSNormCostConfig(num_tokens=16, hidden_size=64)
            )
        with self.assertRaises(NotImplementedError):
            exercises.analyze_rope_fusion(
                exercises.RoPECostConfig(
                    num_tokens=16, num_q_heads=4, num_kv_heads=2, head_dim=64
                )
            )
        with self.assertRaises(NotImplementedError):
            exercises.analyze_fused_linear_ce_memory_and_traffic(
                exercises.LinearCEConfig(num_tokens=16, hidden_size=64, vocab_size=128)
            )
        with self.assertRaises(NotImplementedError):
            exercises.sweep_vocab_configs()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise1_suite()
        with self.assertRaises(NotImplementedError):
            exercises.run_exercise2_suite()


class TestExercise1RMSNorm(unittest.TestCase):
    """Numerical, autograd, dtype, device, and boundary tests for Residual + RMSNorm."""

    def test_fp32_forward_and_backward_match_autograd_3d(self) -> None:
        gen = torch.Generator().manual_seed(110201)
        x = torch.randn((3, 7, 32), generator=gen, dtype=torch.float32)
        r = torch.randn((3, 7, 32), generator=gen, dtype=torch.float32)
        w = torch.randn((32,), generator=gen, dtype=torch.float32)
        dy = torch.randn((3, 7, 32), generator=gen, dtype=torch.float32)
        dr = torch.randn((3, 7, 32), generator=gen, dtype=torch.float32)
        eps = 1e-6

        fwd = answers.fused_residual_rmsnorm_forward(x, r, w, eps=eps)
        bwd = answers.fused_residual_rmsnorm_backward(
            dy.clone().requires_grad_(True),
            dr.clone().requires_grad_(True),
            fwd.residual_out.clone().requires_grad_(True),
            fwd.rstd,
            w.clone().requires_grad_(True),
        )
        self.assertFalse(bwd.d_x.requires_grad)
        self.assertFalse(bwd.d_residual.requires_grad)
        self.assertFalse(bwd.d_weight.requires_grad)

        x_ref = x.clone().requires_grad_(True)
        r_ref = r.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        s_ref = x_ref + r_ref
        y_ref = (
            s_ref * torch.rsqrt(s_ref.pow(2).mean(dim=-1, keepdim=True) + eps) * w_ref
        )
        gx_ref, gr_ref, gw_ref = torch.autograd.grad(
            (y_ref * dy + s_ref * dr).sum(), (x_ref, r_ref, w_ref)
        )

        self.assertLess(float((fwd.norm_out - y_ref.detach()).abs().max().item()), 1e-6)
        self.assertLess(
            float((fwd.residual_out - s_ref.detach()).abs().max().item()), 1e-6
        )
        self.assertLess(float((bwd.d_x - gx_ref).abs().max().item()), 1e-5)
        self.assertLess(float((bwd.d_residual - gr_ref).abs().max().item()), 1e-5)
        self.assertLess(float((bwd.d_weight - gw_ref).abs().max().item()), 1e-5)

    def test_bf16_and_fp16_forward_and_backward_bounds(self) -> None:
        gen = torch.Generator().manual_seed(110202)
        base_x = torch.randn((16, 64), generator=gen, dtype=torch.float32)
        base_r = torch.randn((16, 64), generator=gen, dtype=torch.float32)
        base_w = torch.randn((64,), generator=gen, dtype=torch.float32)
        base_dy = torch.randn((16, 64), generator=gen, dtype=torch.float32)
        eps = 1e-5

        for dtype, out_tol, dx_tol, dw_tol in (
            (torch.bfloat16, 2e-2, 5e-2, 1.5e-1),
            (torch.float16, 5e-3, 1e-2, 3e-2),
        ):
            x = base_x.to(dtype)
            r = base_r.to(dtype)
            w = base_w.to(dtype)
            dy = base_dy.to(dtype)

            fwd = answers.fused_residual_rmsnorm_forward(x, r, w, eps=eps)
            bwd = answers.fused_residual_rmsnorm_backward(
                dy, None, fwd.residual_out, fwd.rstd, w
            )
            self.assertEqual(fwd.norm_out.dtype, dtype)
            self.assertEqual(fwd.rstd.dtype, torch.float32)
            self.assertEqual(bwd.d_x.dtype, dtype)
            self.assertEqual(bwd.d_weight.dtype, dtype)

            x_ref = x.to(torch.float32).requires_grad_(True)
            r_ref = r.to(torch.float32).requires_grad_(True)
            w_ref = w.to(torch.float32).requires_grad_(True)
            s_ref = x_ref + r_ref
            y_ref = (
                s_ref
                * torch.rsqrt(s_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
                * w_ref
            )
            gx_ref, gw_ref = torch.autograd.grad(
                (y_ref * dy.to(torch.float32)).sum(), (x_ref, w_ref)
            )
            self.assertLess(
                float(
                    (fwd.norm_out.to(torch.float32) - y_ref.detach()).abs().max().item()
                ),
                out_tol,
            )
            self.assertLess(
                float((bwd.d_x.to(torch.float32) - gx_ref).abs().max().item()), dx_tol
            )
            self.assertLess(
                float((bwd.d_weight.to(torch.float32) - gw_ref).abs().max().item()),
                dw_tol,
            )

    def test_fp64_large_magnitude_avoids_fp32_overflow(self) -> None:
        # (1e40)^2 = 1e80 overflows FP32 max (~3.4e38) if downcast to float32
        x = torch.tensor([[1e40, -1e40, 2e40, -2e40]], dtype=torch.float64)
        r = torch.tensor([[1e40, 1e40, 0.0, 2e40]], dtype=torch.float64)
        w = torch.tensor([1.0, 2.0, 0.5, 1.0], dtype=torch.float64)
        dy = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)

        fwd = answers.fused_residual_rmsnorm_forward(x, r, w, eps=1e-6)
        bwd = answers.fused_residual_rmsnorm_backward(
            dy, None, fwd.residual_out, fwd.rstd, w
        )
        self.assertEqual(fwd.rstd.dtype, torch.float64)
        self.assertTrue(bool(torch.isfinite(fwd.norm_out).all().item()))
        self.assertTrue(bool(torch.isfinite(bwd.d_x).all().item()))
        self.assertAlmostEqual(float(fwd.norm_out[0, 0].item()), math.sqrt(2.0), 12)

    def test_rmsnorm_validation_errors(self) -> None:
        x = torch.ones((4, 8), dtype=torch.float32)
        r = torch.ones((4, 8), dtype=torch.float32)
        w = torch.ones((8,), dtype=torch.float32)
        rstd = torch.ones((4,), dtype=torch.float32)

        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r, w, eps=0.0)
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r, w, eps=-1e-6)
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r, w, eps=float("nan"))
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r[:, :4], w)
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r, w[:4])
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, r.to(torch.bfloat16), w)
        bad_x = x.clone()
        bad_x[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(bad_x, r, w)
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_backward(
                x, None, r, torch.zeros((4,), dtype=torch.float32), w
            )
        # Backward dtype parity checks
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_backward(
                x.to(torch.bfloat16), None, r, rstd, w
            )
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_backward(x, x.to(torch.bfloat16), r, rstd, w)
        # Cross-tensor device mismatch checks (meta vs cpu)
        meta_r = torch.empty((4, 8), dtype=torch.float32, device="meta")
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_forward(x, meta_r, w)
        with self.assertRaises(ValueError):
            answers.fused_residual_rmsnorm_backward(x, meta_r, r, rstd, w)


class TestExercise1RoPE(unittest.TestCase):
    """Exact 2x2 rotation, independent 4D reference, dtypes, strided QKV, devices."""

    def test_hand_worked_4dim_vector_both_layouts(self) -> None:
        cos, sin = answers.build_rope_cos_sin_cache(
            max_seq_len=2, rotary_dim=4, base=10000.0
        )
        c0, s0 = math.cos(1.0), math.sin(1.0)
        c1, s1 = math.cos(0.01), math.sin(0.01)

        vec = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32)
        cos_m1, sin_m1 = cos[1:2], sin[1:2]

        out_neox = answers.fused_rope_forward(vec, vec, cos_m1, sin_m1, layout="neox")
        expected_neox = torch.tensor(
            [
                [
                    [
                        1.0 * c0 - 3.0 * s0,
                        2.0 * c1 - 4.0 * s1,
                        3.0 * c0 + 1.0 * s0,
                        4.0 * c1 + 2.0 * s1,
                    ]
                ]
            ],
            dtype=torch.float32,
        )
        self.assertLess(
            float((out_neox.query - expected_neox).abs().max().item()), 1e-6
        )

        out_inter = answers.fused_rope_forward(
            vec, vec, cos_m1, sin_m1, layout="interleaved"
        )
        expected_inter = torch.tensor(
            [
                [
                    [
                        1.0 * c0 - 2.0 * s0,
                        2.0 * c0 + 1.0 * s0,
                        3.0 * c1 - 4.0 * s1,
                        4.0 * c1 + 3.0 * s1,
                    ]
                ]
            ],
            dtype=torch.float32,
        )
        self.assertLess(
            float((out_inter.query - expected_inter).abs().max().item()), 1e-6
        )

    def test_independent_4d_reference_gqa_partial_and_non_contiguous_qkv(self) -> None:
        gen = torch.Generator().manual_seed(110203)
        b_sz, seq_len, h_q, h_kv, head_dim, rotary_dim = 2, 11, 8, 2, 32, 16
        cos_1d, sin_1d = answers.build_rope_cos_sin_cache(
            seq_len, rotary_dim, base=500000.0
        )
        cos = cos_1d.unsqueeze(0).expand(b_sz, seq_len, rotary_dim // 2)
        sin = sin_1d.unsqueeze(0).expand(b_sz, seq_len, rotary_dim // 2)

        # Packed non-contiguous QKV view [B, S, H_q + 2*H_kv, D]
        qkv = torch.randn(
            (b_sz, seq_len, h_q + 2 * h_kv, head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        q = qkv[:, :, :h_q, :]
        k = qkv[:, :, h_q : h_q + h_kv, :]
        self.assertFalse(q.is_contiguous())
        self.assertFalse(k.is_contiguous())
        dq = torch.randn_like(q)
        dk = torch.randn_like(k)

        for layout in ("neox", "interleaved"):
            layout_lit: answers.RoPELayout = (
                "neox" if layout == "neox" else "interleaved"
            )
            fwd = answers.fused_rope_forward(q, k, cos, sin, layout=layout_lit)
            bwd = answers.fused_rope_backward(
                dq.clone().requires_grad_(True),
                dk.clone().requires_grad_(True),
                cos,
                sin,
                layout=layout_lit,
            )
            self.assertFalse(bwd.d_query.requires_grad)
            self.assertFalse(bwd.d_key.requires_grad)

            self.assertTrue(
                torch.equal(fwd.query[..., rotary_dim:], q[..., rotary_dim:])
            )
            self.assertTrue(torch.equal(fwd.key[..., rotary_dim:], k[..., rotary_dim:]))

            q_ref = q.clone().requires_grad_(True)
            k_ref = k.clone().requires_grad_(True)
            ref_q = _independent_rope_ref(q_ref, cos, sin, layout_lit)
            ref_k = _independent_rope_ref(k_ref, cos, sin, layout_lit)
            gq_ref, gk_ref = torch.autograd.grad(
                (ref_q * dq).sum() + (ref_k * dk).sum(), (q_ref, k_ref)
            )
            self.assertLess(
                float((fwd.query - ref_q.detach()).abs().max().item()), 1e-6
            )
            self.assertLess(float((fwd.key - ref_k.detach()).abs().max().item()), 1e-6)
            self.assertLess(float((bwd.d_query - gq_ref).abs().max().item()), 1e-6)
            self.assertLess(float((bwd.d_key - gk_ref).abs().max().item()), 1e-6)

    def test_rope_fp16_bf16_and_fp64_large_magnitude(self) -> None:
        gen = torch.Generator().manual_seed(110205)
        for dtype, tol in (
            (torch.float16, 2e-3),
            (torch.bfloat16, 2e-2),
            (torch.float64, 1e-12),
        ):
            cos, sin = answers.build_rope_cos_sin_cache(6, 16, dtype=dtype)
            q = torch.randn((6, 4, 16), generator=gen, dtype=torch.float64).to(dtype)
            k = torch.randn((6, 2, 16), generator=gen, dtype=torch.float64).to(dtype)
            fwd = answers.fused_rope_forward(q, k, cos, sin, layout="neox")
            rec = answers.fused_rope_backward(
                fwd.query, fwd.key, cos, sin, layout="neox"
            )
            self.assertEqual(fwd.query.dtype, dtype)
            self.assertLess(
                float(
                    (rec.d_query.to(torch.float64) - q.to(torch.float64))
                    .abs()
                    .max()
                    .item()
                ),
                tol,
            )

        # Large-magnitude float64 (1e40) must not overflow to Inf/NaN
        cos64, sin64 = answers.build_rope_cos_sin_cache(2, 4, dtype=torch.float64)
        q64 = torch.tensor([[[1e40, 2e40, 3e40, 4e40]]], dtype=torch.float64)
        fwd64 = answers.fused_rope_forward(q64, q64, cos64[1:2], sin64[1:2])
        self.assertTrue(bool(torch.isfinite(fwd64.query).all().item()))

    def test_rope_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            answers.build_rope_cos_sin_cache(4, 3)
        with self.assertRaises(ValueError):
            answers.build_rope_cos_sin_cache(0, 4)
        with self.assertRaises(ValueError):
            answers.build_rope_cos_sin_cache(True, 4)
        q = torch.ones((4, 2, 8), dtype=torch.float32)
        k = torch.ones((4, 2, 8), dtype=torch.float32)
        cos_wide, sin_wide = answers.build_rope_cos_sin_cache(4, 10)
        with self.assertRaises(ValueError):
            answers.fused_rope_forward(q, k, cos_wide, sin_wide, layout="neox")
        cos_bad_len, sin_bad_len = answers.build_rope_cos_sin_cache(3, 8)
        with self.assertRaises(ValueError):
            answers.fused_rope_forward(q, k, cos_bad_len, sin_bad_len, layout="neox")
        cos_ok, sin_ok = answers.build_rope_cos_sin_cache(4, 8)
        bad_layout = cast(answers.RoPELayout, "gpt2_invalid")
        with self.assertRaises(ValueError):
            answers.fused_rope_forward(q, k, cos_ok, sin_ok, layout=bad_layout)
        # Cross-device mismatch (meta vs cpu)
        meta_k = torch.empty((4, 2, 8), dtype=torch.float32, device="meta")
        with self.assertRaises(ValueError):
            answers.fused_rope_forward(q, meta_k, cos_ok, sin_ok)
        with self.assertRaises(ValueError):
            answers.fused_rope_backward(q, meta_k, cos_ok, sin_ok)


class TestExercise1LinearCrossEntropy(unittest.TestCase):
    """Exactness, zero-graph retention, dtypes, and edge cases for Fused Linear CE."""

    def test_requires_grad_inputs_retain_zero_autograd_saved_tensors(self) -> None:
        hidden = torch.randn((24, 16), dtype=torch.float32, requires_grad=True)
        weight = torch.randn((64, 16), dtype=torch.float32, requires_grad=True)
        targets = torch.randint(0, 64, (24,), dtype=torch.int64)
        opts = answers.LinearCEOptions(chunk_tokens=8, vocab_block_size=16)

        saved_count = 0

        def _pack(t: torch.Tensor) -> torch.Tensor:
            nonlocal saved_count
            saved_count += 1
            return t

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out = answers.chunked_fused_linear_cross_entropy(
                hidden, weight, targets, opts
            )
        self.assertEqual(saved_count, 0)
        self.assertFalse(out.loss.requires_grad)
        self.assertFalse(out.per_token_lse.requires_grad)
        self.assertIsNotNone(out.d_hidden)
        self.assertIsNotNone(out.d_weight)
        if out.d_hidden is not None and out.d_weight is not None:
            self.assertFalse(out.d_hidden.requires_grad)
            self.assertFalse(out.d_weight.requires_grad)

    def test_all_reductions_temperature_and_transposed_weight_match_autograd(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(110204)
        n_tok, d_hid, v_size = 53, 24, 179
        hidden = torch.randn((n_tok, d_hid), generator=gen, dtype=torch.float32) * 0.4
        raw_w = torch.randn((d_hid, v_size), generator=gen, dtype=torch.float32) * 0.4
        weight = raw_w.T  # non-contiguous transposed view
        self.assertFalse(weight.is_contiguous())
        targets = torch.randint(0, v_size, (n_tok,), generator=gen, dtype=torch.int64)
        targets[[0, 7, 19, 52]] = -100

        for reduction_name in ("mean", "sum", "none"):
            red_lit: answers.ReductionMode = (
                "mean"
                if reduction_name == "mean"
                else ("sum" if reduction_name == "sum" else "none")
            )
            opts = answers.LinearCEOptions(
                chunk_tokens=11,
                vocab_block_size=37,
                ignore_index=-100,
                reduction=red_lit,
                temperature=0.8,
                compute_grads=True,
            )
            out = answers.chunked_fused_linear_cross_entropy(
                hidden, weight, targets, opts
            )
            h_ref = hidden.clone().requires_grad_(True)
            w_ref = weight.clone().requires_grad_(True)
            logits_ref = (h_ref @ w_ref.T) / 0.8
            loss_ref = F.cross_entropy(
                logits_ref, targets, ignore_index=-100, reduction=red_lit
            )
            scalar_ref = loss_ref.sum() if red_lit == "none" else loss_ref
            gh_ref, gw_ref = torch.autograd.grad(scalar_ref, (h_ref, w_ref))
            if out.d_hidden is None or out.d_weight is None:
                self.fail("Expected Linear CE gradients")

            self.assertEqual(out.valid_tokens, n_tok - 4)
            self.assertTrue(
                torch.allclose(out.loss, loss_ref.detach(), atol=1e-5, rtol=1e-5)
            )
            if red_lit != "sum":
                self.assertLess(
                    float((out.loss - loss_ref.detach()).abs().max().item()), 1e-5
                )
            else:
                rel_err = float(
                    (
                        (out.loss - loss_ref.detach()).abs() / loss_ref.detach().abs()
                    ).item()
                )
                self.assertLess(rel_err, 1e-6)
            self.assertLess(float((out.d_hidden - gh_ref).abs().max().item()), 1e-5)
            self.assertLess(float((out.d_weight - gw_ref).abs().max().item()), 1e-5)
            self.assertEqual(out.peak_logits_tile_bytes, 11 * 37 * 4)
            self.assertLess(out.peak_logits_tile_bytes, n_tok * v_size * 4)

    def test_edge_cases_compute_grads_false_int32_ignore_zero_unit_shape_fp16_fp64(
        self,
    ) -> None:
        # 1. compute_grads=False, int32 targets, ignore_index=0
        gen = torch.Generator().manual_seed(110206)
        h = torch.randn((10, 8), generator=gen, dtype=torch.float32)
        w = torch.randn((15, 8), generator=gen, dtype=torch.float32)
        t_i32 = torch.tensor([0, 1, 2, 0, 5, 6, 0, 14, 3, 4], dtype=torch.int32)
        opts_nograd = answers.LinearCEOptions(
            chunk_tokens=4, vocab_block_size=5, ignore_index=0, compute_grads=False
        )
        out_ng = answers.chunked_fused_linear_cross_entropy(h, w, t_i32, opts_nograd)
        ref_ng = F.cross_entropy(h @ w.T, t_i32.to(torch.int64), ignore_index=0)
        self.assertIsNone(out_ng.d_hidden)
        self.assertIsNone(out_ng.d_weight)
        self.assertEqual(out_ng.valid_tokens, 7)
        self.assertLess(float((out_ng.loss - ref_ng).abs().item()), 1e-5)

        # 2. N=1, V=1, chunk=1, vocab_block=1
        out_1x1 = answers.chunked_fused_linear_cross_entropy(
            torch.tensor([[2.5, -1.0]], dtype=torch.float32),
            torch.tensor([[0.5, 0.2]], dtype=torch.float32),
            torch.tensor([0], dtype=torch.int64),
            answers.LinearCEOptions(chunk_tokens=1, vocab_block_size=1),
        )
        self.assertAlmostEqual(float(out_1x1.loss.item()), 0.0, places=6)
        self.assertIsNotNone(out_1x1.d_hidden)
        if out_1x1.d_hidden is not None:
            self.assertAlmostEqual(
                float(out_1x1.d_hidden.abs().max().item()), 0.0, places=6
            )

        # 3. FP16 and FP64 stability (large 1e40 logits in FP64? Scale logits to ~1e2)
        h16 = h.to(torch.float16)
        w16 = w.to(torch.float16)
        t64 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64)
        out_16 = answers.chunked_fused_linear_cross_entropy(
            h16, w16, t64, answers.LinearCEOptions(chunk_tokens=4, vocab_block_size=5)
        )
        ref_16 = F.cross_entropy(h16.float() @ w16.float().T, t64)
        self.assertLess(float((out_16.loss - ref_16).abs().item()), 1e-4)
        self.assertIsNotNone(out_16.d_hidden)
        if out_16.d_hidden is not None:
            self.assertEqual(out_16.d_hidden.dtype, torch.float16)

        h64 = torch.tensor([[1e40, 0.0]], dtype=torch.float64)
        w64 = torch.tensor([[1e-38, 0.0], [0.5e-38, 0.0]], dtype=torch.float64)
        out_64 = answers.chunked_fused_linear_cross_entropy(
            h64,
            w64,
            torch.tensor([0], dtype=torch.int64),
            answers.LinearCEOptions(chunk_tokens=1, vocab_block_size=1),
        )
        self.assertEqual(out_64.loss.dtype, torch.float64)
        self.assertTrue(bool(torch.isfinite(out_64.loss).item()))

    def test_all_ignored_targets_and_mixed_all_ignored_chunk_no_nan(self) -> None:
        hidden = torch.randn((12, 16), dtype=torch.float32)
        weight = torch.randn((32, 16), dtype=torch.float32)
        targets = torch.full((12,), -100, dtype=torch.int64)

        for red in ("mean", "sum", "none"):
            red_lit: answers.ReductionMode = (
                "mean" if red == "mean" else ("sum" if red == "sum" else "none")
            )
            out = answers.chunked_fused_linear_cross_entropy(
                hidden,
                weight,
                targets,
                answers.LinearCEOptions(
                    chunk_tokens=5,
                    vocab_block_size=10,
                    ignore_index=-100,
                    reduction=red_lit,
                    compute_grads=True,
                ),
            )
            self.assertEqual(out.valid_tokens, 0)
            self.assertTrue(bool(torch.isfinite(out.loss).all().item()))
            self.assertEqual(float(out.loss.abs().max().item()), 0.0)
            if out.d_hidden is not None and out.d_weight is not None:
                self.assertEqual(float(out.d_hidden.abs().max().item()), 0.0)
                self.assertEqual(float(out.d_weight.abs().max().item()), 0.0)

        # First chunk all-ignored (exercises fast skip), second chunk valid
        mixed_targets = torch.tensor(
            [-100, -100, -100, -100, 1, 2, 3, 4, -100, -100, -100, -100],
            dtype=torch.int64,
        )
        out_mix = answers.chunked_fused_linear_cross_entropy(
            hidden,
            weight,
            mixed_targets,
            answers.LinearCEOptions(chunk_tokens=4, vocab_block_size=8),
        )
        self.assertIsNotNone(out_mix.d_hidden)
        if out_mix.d_hidden is not None:
            self.assertEqual(float(out_mix.d_hidden[:4].abs().max().item()), 0.0)
            self.assertEqual(float(out_mix.d_hidden[8:].abs().max().item()), 0.0)

    def test_extreme_logit_magnitudes_remain_numerically_stable(self) -> None:
        hidden = torch.tensor([[10.0, 0.0], [-10.0, 0.0]], dtype=torch.float32)
        weight = torch.tensor(
            [[8.5, 0.0], [-8.5, 0.0], [8.4, 0.0], [0.0, 1.0]], dtype=torch.float32
        )
        targets = torch.tensor([0, 1], dtype=torch.int64)

        out = answers.chunked_fused_linear_cross_entropy(
            hidden,
            weight,
            targets,
            answers.LinearCEOptions(chunk_tokens=1, vocab_block_size=2),
        )
        loss_ref = F.cross_entropy(hidden @ weight.T, targets, reduction="mean")
        self.assertTrue(bool(torch.isfinite(out.loss).item()))
        self.assertLess(float((out.loss - loss_ref).abs().item()), 1e-5)

    def test_linear_ce_validation_errors(self) -> None:
        h = torch.ones((4, 8), dtype=torch.float32)
        w = torch.ones((10, 8), dtype=torch.float32)
        t = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, torch.tensor([0, 1, 2, 10])
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, torch.tensor([0, -1, 2, 3])
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, t, answers.LinearCEOptions(temperature=0.0)
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, t, answers.LinearCEOptions(chunk_tokens=0)
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, t, answers.LinearCEOptions(chunk_tokens=True)
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, t, answers.LinearCEOptions(ignore_index=True)
            )
        with self.assertRaises(TypeError):
            answers.chunked_fused_linear_cross_entropy(
                h,
                w,
                t,
                answers.LinearCEOptions(compute_grads=cast(bool, 1)),
            )
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(h, w, t.to(torch.float32))
        bad_red = cast(answers.ReductionMode, "median")
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(
                h, w, t, answers.LinearCEOptions(reduction=bad_red)
            )
        meta_w = torch.empty((10, 8), dtype=torch.float32, device="meta")
        with self.assertRaises(ValueError):
            answers.chunked_fused_linear_cross_entropy(h, meta_w, t)


class TestExercise2AnalyticalModels(unittest.TestCase):
    """Exact byte-ledger, memory-wall, and Roofline assertions on Qwen-scale config."""

    def test_qwen_scale_rmsnorm_byte_ledger_and_variants(self) -> None:
        res = answers.analyze_rmsnorm_fusion(
            answers.RMSNormCostConfig(
                num_tokens=16384,
                hidden_size=4096,
                element_bytes=2,
                rstd_bytes=4,
                include_residual=True,
            )
        )
        t_bytes = 16384 * 4096 * 2
        r_bytes = 16384 * 4
        w_bytes = 4096 * 2
        self.assertEqual(res.evidence_type, "analytical_model_only")
        self.assertEqual(res.fused_read_bytes, 2 * t_bytes + w_bytes)
        self.assertEqual(res.fused_write_bytes, 2 * t_bytes + r_bytes)
        self.assertEqual(res.unfused_total_bytes, 6 * t_bytes + 2 * r_bytes + w_bytes)
        self.assertAlmostEqual(res.bandwidth_traffic_reduction_x, 1.5, places=3)
        self.assertAlmostEqual(res.eager_fp32_cast_traffic_reduction_x, 3.75, places=2)
        self.assertTrue(res.is_memory_bound_fused)
        self.assertLess(res.fused_arithmetic_intensity, 1.0)

        # Standalone RMSNorm (include_residual=False) and FP64 element_bytes=8
        no_res = answers.analyze_rmsnorm_fusion(
            answers.RMSNormCostConfig(
                num_tokens=16384, hidden_size=4096, include_residual=False
            )
        )
        self.assertEqual(no_res.fused_read_bytes, t_bytes + w_bytes)
        self.assertEqual(
            no_res.unfused_total_bytes, 3 * t_bytes + 2 * r_bytes + w_bytes
        )
        fp64_res = answers.analyze_rmsnorm_fusion(
            answers.RMSNormCostConfig(num_tokens=64, hidden_size=128, element_bytes=8)
        )
        self.assertGreaterEqual(
            fp64_res.unfused_eager_fp32_cast_bytes, fp64_res.unfused_total_bytes
        )
        with self.assertRaises(TypeError):
            answers.analyze_rmsnorm_fusion(
                answers.RMSNormCostConfig(
                    num_tokens=64,
                    hidden_size=128,
                    include_residual=cast(bool, 1),
                )
            )
        with self.assertRaises(ValueError):
            answers.analyze_rmsnorm_fusion(
                answers.RMSNormCostConfig(num_tokens=True, hidden_size=128)
            )

    def test_qwen_scale_rope_byte_ledger_and_partial_rotary(self) -> None:
        res = answers.analyze_rope_fusion(
            answers.RoPECostConfig(
                num_tokens=16384,
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=128,
                rotary_dim=128,
                element_bytes=2,
                cache_bytes=2,
            )
        )
        rot_bytes = 16384 * 40 * 128 * 2
        cache_bytes = 16384 * 128 * 2
        self.assertEqual(res.fused_total_bytes, 2 * rot_bytes + cache_bytes)
        self.assertEqual(res.unfused_total_bytes, 9 * rot_bytes + 2 * cache_bytes)
        self.assertEqual(
            res.unfused_eager_fp32_cast_bytes,
            res.unfused_total_bytes + 6 * rot_bytes,
        )
        self.assertEqual(res.fused_peak_intermediate_bytes, 0)
        self.assertEqual(res.unfused_peak_intermediate_bytes, 4 * rot_bytes)
        self.assertGreater(res.bandwidth_traffic_reduction_x, 4.4)
        self.assertTrue(res.is_memory_bound_fused)

        # Partial rotary (rotary_dim < head_dim) adds cat pass-through copy in unfused
        partial = answers.analyze_rope_fusion(
            answers.RoPECostConfig(
                num_tokens=1024,
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=128,
                rotary_dim=64,
            )
        )
        rot_p = 1024 * 10 * 64 * 2
        pass_p = 1024 * 10 * 64 * 2
        cs_p = 1024 * 64 * 2
        self.assertEqual(
            partial.unfused_total_bytes,
            9 * rot_p + 2 * cs_p + 2 * (rot_p + pass_p),
        )

    def test_qwen_scale_linear_ce_logits_wall_and_verl_liger_hbm(self) -> None:
        cfg = answers.LinearCEConfig(
            num_tokens=16384,
            hidden_size=4096,
            vocab_size=152064,
            chunk_tokens=1024,
            vocab_block_size=4096,
            verl_fwd_vocab_per_split=1024,
            verl_bwd_vocab_per_split=9504,
        )
        rep = answers.analyze_fused_linear_ce_memory_and_traffic(cfg)
        n, d, v = 16384, 4096, 152064
        h_b = n * d * 2
        h_f32 = n * d * 4
        w_b = v * d * 2
        logits_f32 = n * v * 4
        logits_act = n * v * 2

        self.assertEqual(rep.unfused_fwd_logits_bytes, 9_965_666_304)
        self.assertEqual(rep.unfused_peak_logits_and_grad_bytes, 19_931_332_608)
        self.assertEqual(rep.liger_token_chunk_peak_bytes, 1024 * v * 4)
        self.assertEqual(rep.verl_split_dlogits_n_peak_bytes, n * 9504 * 2)
        self.assertEqual(rep.online_tiled_scratch_bytes, 1024 * 4096 * 4)
        # Verify exact dtype-consistent Liger (16 chunks) & veRL (16 vocab splits) HBM
        expected_liger_hbm = 3 * h_b + 63 * w_b + 2 * logits_f32 + 3 * logits_act
        fwd_stats = 3 * n * math.ceil(v / 1024) * 4
        expected_verl_hbm = (
            34 * h_b + 34 * h_f32 + 4 * w_b + 2 * fwd_stats + 3 * logits_act
        )
        self.assertEqual(rep.liger_chunked_total_hbm_bytes, expected_liger_hbm)
        self.assertEqual(rep.verl_split_n_total_hbm_bytes, expected_verl_hbm)
        self.assertLess(rep.verl_split_n_total_hbm_bytes, rep.unfused_total_hbm_bytes)
        self.assertAlmostEqual(rep.liger_memory_reduction_vs_fwd_bwd_x, 32.0, places=6)
        self.assertAlmostEqual(rep.verl_memory_reduction_vs_fwd_bwd_x, 64.0, places=6)
        self.assertGreater(rep.online_tile_memory_reduction_vs_fwd_bwd_x, 1000.0)
        self.assertAlmostEqual(rep.recompute_flop_overhead_ratio, 1.0 / 3.0, places=6)

    def test_vocab_sweep_returns_expected_matrix(self) -> None:
        rows = answers.sweep_vocab_configs()
        self.assertEqual(len(rows), 9)
        qwen_16k = next(
            r for r in rows if "Qwen" in r.model_family and r.num_tokens == 16384
        )
        self.assertAlmostEqual(qwen_16k.unfused_fwd_logits_gb, 9.9657, places=4)
        self.assertAlmostEqual(qwen_16k.unfused_fwd_logits_gib, 9.2812, places=4)


class TestRunnerSafety(unittest.TestCase):
    """Verify atomic dir_fd write, symlink/traversal/empty rejection, and CLI."""

    def test_runner_writes_valid_json_and_refuses_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve() / "run_out"
            run_answers.main(["--output-dir", str(out_dir)])
            out_file = out_dir / "results.json"
            self.assertTrue(out_file.is_file())
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("exercise1", payload)
            self.assertIn("exercise2", payload)

            # Second run must fail cleanly without modifying existing file
            before = out_file.read_text(encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(out_file.read_text(encoding="utf-8"), before)

    def test_runner_rejects_empty_traversal_symlink_ancestor_and_dangling_target(
        self,
    ) -> None:
        with self.assertRaises(SystemExit):
            run_answers.main(["--output-dir", ""])
        with self.assertRaises(SystemExit):
            run_answers.main(["--output-dir", "   "])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_dir = base / "real"
            real_dir.mkdir()
            link_dir = base / "link"
            link_dir.symlink_to(real_dir)

            # Symlinked leaf directory
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(link_dir)])
            # Symlinked ancestor directory
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(link_dir / "nested" / "out")])
            # Parent traversal
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(base / ".." / "escape")])
            # Dangling results.json symlink inside a clean directory
            dangling_dir = base / "dangling_case"
            dangling_dir.mkdir()
            (dangling_dir / "results.json").symlink_to(base / "nonexistent_target")
            with self.assertRaises(SystemExit):
                run_answers.main(["--output-dir", str(dangling_dir)])

    def test_runner_cli_subprocess_without_bytecode(self) -> None:
        script_path = Path(run_answers.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve() / "cli_subproc"
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, str(script_path), "--output-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out_dir / "results.json").is_file())


if __name__ == "__main__":
    unittest.main()
