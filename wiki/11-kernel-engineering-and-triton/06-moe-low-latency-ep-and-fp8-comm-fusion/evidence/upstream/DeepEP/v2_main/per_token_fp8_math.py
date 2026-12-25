// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/utils/math.py:29-57)
29: 
30: @torch.compile(dynamic=True)
31: def per_token_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
32:     assert x.dim() == 2
33:     m, n = x.shape
34:     aligned_n = align(n, 128)
35:     x_padded = torch.nn.functional.pad(x, (0, aligned_n - n), mode='constant', value=0)
36:     x_padded_view = x_padded.view(m, -1, 128)
37:     x_amax = x_padded_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
38:     return (x_padded_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(
39:         m, aligned_n)[:, :n].contiguous(), (x_amax / 448.0).view(m, -1)
40: 
41: 
42: @torch.compile(dynamic=True)
43: def per_token_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor) -> torch.Tensor:
44:     if x_fp8.numel() == 0:
45:         return x_fp8.to(torch.bfloat16)
46: 
47:     assert x_fp8.dim() == 2
48:     m, n = x_fp8.shape
49:     aligned_n = align(n, 128)
50:     x_fp8_padded = torch.nn.functional.pad(x_fp8, (0, aligned_n - n), mode='constant', value=0)
51:     if x_scales.dtype == torch.int:
52:         x_scales = x_scales.view(dtype=torch.uint8).to(torch.int) << 23
53:         x_scales = x_scales.view(dtype=torch.float)
54:     x_fp32_padded = x_fp8_padded.to(torch.float32).view(x_fp8.shape[0], -1, 128)
55:     x_scales = x_scales.view(x_fp8.shape[0], -1, 1)
56:     return (x_fp32_padded * x_scales).view(x_fp8_padded.shape).to(torch.bfloat16)[:, :n].contiguous()
57: 
