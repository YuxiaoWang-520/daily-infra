// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, csrc/kernels/internode_ll.cu:393-475)
393: }
394: 
395: template <int kNumSendUnrolls>
396: __forceinline__ __device__ int logfmt_encode(void* buffer, nv_bfloat162 *shared_amaxmin, const int& lane_id) {
397:     constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(nv_bfloat16);
398:     constexpr float kLogThreshold = 0;
399:     constexpr float kMinClip = 32; // `== log_2(2 ^ (2 ^ 5))`
400:     constexpr int kNumBits = 10;
401:     constexpr int kNumValues = 1 << (kNumBits - 1);
402: 
403:     int4 int4_values[kNumSendUnrolls];
404:     const auto& uint32_values = reinterpret_cast<uint32_t*>(int4_values);
405:     const auto& bf162_values = reinterpret_cast<nv_bfloat162*>(int4_values);
406: 
407:     // Calculate lane offset
408:     const auto& ld_buffer = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buffer) + lane_id * (kNumSendUnrolls * sizeof(int4)));
409:     const auto& st_buffer = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buffer) + lane_id * (kNumSendUnrolls * sizeof(int4) * 10 / 16));
410: 
411:     // Local log amax
412:     auto bf162_amax = __nv_bfloat162(CUDART_ZERO_BF16, CUDART_ZERO_BF16);
413:     auto bf162_amin = __nv_bfloat162(CUDART_INF_BF16, CUDART_INF_BF16);
414:     uint32_t local_signs = 0;
415:     #pragma unroll
416:     for (int k = 0; k < kNumSendUnrolls * kNumElemsPerInt4 / 2; ++ k) {
417:         // TODO: eliminate bank conflicts
418:         uint32_values[k] = ld_buffer[k];
419:         local_signs |= ((uint32_values[k] >> 15) & 1) << (k * 2);
420:         local_signs |= ((uint32_values[k] >> 31) & 1) << (k * 2 + 1);
421:         uint32_values[k] &= 0x7fff7fff;
422: 
423:         bf162_amax = __hmax2(bf162_amax, bf162_values[k]);
424:         bf162_amin = __hmin2(bf162_amin, bf162_values[k]);
425:     }
426: 
427:     // Reduce per 128 channels
428:     // TODO: figure out how hardware do 2-byte min/max
429:     auto amax = std::max(static_cast<float>(bf162_amax.x), static_cast<float>(bf162_amax.y));
430:     auto amin = std::min(static_cast<float>(bf162_amin.x), static_cast<float>(bf162_amin.y));
431:     constexpr static int kNumLanesToReduce = 128 * sizeof(nv_bfloat16) / (kNumSendUnrolls * sizeof(int4));
432:     amax = warp_reduce_max<kNumLanesToReduce>(amax);
433:     amin = warp_reduce_min<kNumLanesToReduce>(amin);
434: 
435:     // Write min/max into the shared memory
436:     if (shared_amaxmin != nullptr)
437:         *shared_amaxmin = __nv_bfloat162(amax, amin);
438:     __syncwarp();
439: 
440:     // Calculate log amin/amax float
441:     const auto& log_amax = log2f_approx(amax);
442:     const auto& log_amin = fmaxf(log2f_approx(amin), log_amax - kMinClip);
443:     const bool& enable_cast = warp_reduce_and<kNumLanesToReduce, true>(log_amax < kLogThreshold and log_amin < log_amax);
444: 
445:     // Case into LogFMT-10 if satisfied
446:     if (enable_cast) {
447:         const auto step = (log_amax - log_amin) / static_cast<float>(kNumValues - 2);
448:         const auto step_inv = 1.0f / step;
449:         const auto rounding = 2.0f - log2f_approx((1.0f + exp2f_approx(step)) * 0.5f) * step_inv;
450:         const auto fused_rounding = rounding - log_amin * step_inv;
451: 
452:         // Pack every 256 bits into 160 bits
453:         EP_STATIC_ASSERT(kNumSendUnrolls == 2 or kNumSendUnrolls == 4, "kNumSendUnrolls == 2 or 4 only");
454:         uint32_t encoded[kNumElemsPerInt4 * 2];
455:         #pragma unroll 1
456:         for (int i = 0; i < kNumSendUnrolls / 2; ++ i) {
457:             #pragma unroll
458:             for (int k = 0; k < kNumElemsPerInt4; ++ k) {
459:                 const auto& [x, y] = __bfloat1622float2(bf162_values[i * kNumElemsPerInt4 + k]);
460:                 encoded[k * 2 + 0] = __float2uint_rd(fmaxf(log2f_approx(x) * step_inv + fused_rounding, 0));
461:                 encoded[k * 2 + 1] = __float2uint_rd(fmaxf(log2f_approx(y) * step_inv + fused_rounding, 0));
462:             }
463:             st_buffer[i * 5 + 0] = (encoded[ 0] >> 0) | (encoded[ 1] << 9) | (encoded[ 2] << 18) | (encoded[ 3] << 27);
464:             st_buffer[i * 5 + 1] = (encoded[ 3] >> 5) | (encoded[ 4] << 4) | (encoded[ 5] << 13) | (encoded[ 6] << 22) | (encoded[7]  << 31);
465:             st_buffer[i * 5 + 2] = (encoded[ 7] >> 1) | (encoded[ 8] << 8) | (encoded[ 9] << 17) | (encoded[10] << 26);
466:             st_buffer[i * 5 + 3] = (encoded[10] >> 6) | (encoded[11] << 3) | (encoded[12] << 12) | (encoded[13] << 21) | (encoded[14] << 30);
467:             st_buffer[i * 5 + 4] = (encoded[14] >> 2) | (encoded[15] << 7) | ((i == 0) ? (local_signs << 16) : (local_signs & 0xffff0000u));
468:         }
469:         tma_store_fence();
470:         __syncwarp();
471:     }
472: 
473:     // Return TMA copy bytes
474:     return enable_cast ? (32 * (kNumSendUnrolls * sizeof(int4) * 8 * 10 / 16 / 8)):
475:                          (32 * (kNumSendUnrolls * sizeof(int4)));
