// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, csrc/kernels/utils.cuh:449-486)
449: 
450: constexpr float kFP8Margin = 1e-4;
451: constexpr float kFinfoAmaxE4M3 = 448.0f;
452: constexpr float kFinfoAmaxInvE4M3 = 1 / 448.0f;
453: 
454: __forceinline__ __device__ float fast_pow2(int x) {
455:     // We can ensure `-126 <= x and x <= 127`
456:     uint32_t bits_x = (x + 127) << 23;
457:     return *reinterpret_cast<float*>(&bits_x);
458: }
459: 
460: __forceinline__ __device__ int fast_log2_ceil(float x) {
461:     auto bits_x = *reinterpret_cast<uint32_t*>(&x);
462:     auto exp_x = (bits_x >> 23) & 0xff;
463:     auto man_bits = bits_x & ((1 << 23) - 1);
464:     return exp_x - 127 + (man_bits != 0);
465: }
466: 
467: __forceinline__ __device__ void calculate_fp8_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
468:     if (round_scale) {
469:         auto exp_scale_inv = fast_log2_ceil(amax * kFinfoAmaxInvE4M3);
470:         scale = fast_pow2(-exp_scale_inv);
471:         scale_inv = fast_pow2(exp_scale_inv);
472:     } else {
473:         scale_inv = amax * kFinfoAmaxInvE4M3;
474:         scale = kFinfoAmaxE4M3 / amax;
475:     }
476: }
477: 
478: template <bool kIsUE8M0, typename out_dtype_t = std::conditional_t<kIsUE8M0, uint8_t, float>>
479: __forceinline__ __device__ out_dtype_t extract_required_scale_format(float value) {
480:     if constexpr (kIsUE8M0) {
481:         return static_cast<uint8_t>((*reinterpret_cast<uint32_t*>(&value)) >> 23);
482:     } else {
483:         return value;
484:     }
485: }
486: 
