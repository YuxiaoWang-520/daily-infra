// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/impls/ep/dispatch.cuh:258-405)
258:     } else {
259:         const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;
260: 
261:         // Buffer layouts
262:         const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
263:         const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumDispatchWarps, 1,
264:             math::advance_ptr<int>(smem, kNumSmemBytesForNotify)).get_rank_buffer(dispatch_warp_idx).get_token_buffer(0);
265:         auto recv_buffer = layout::BufferLayout<false>(token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
266:         auto send_buffer = layout::BufferLayout<false>(token_layout, 1, kNumMaxTokensPerRank, recv_buffer.get_buffer_end_ptr());
267:         recv_buffer = recv_buffer.get_rank_buffer(rank_idx);
268: 
269:         // Init TMA
270:         ptx::arrival_phase phase = 0;
271:         const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
272:         if (ptx::elect_one_sync())
273:             ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
274:         __syncwarp();
275: 
276:         // Iterate all tokens
277:         const auto token_start = dispatch_warp_idx * kNumSMs + sm_idx;
278:         const auto token_stride = kNumDispatchWarps * kNumSMs;
279:         for (int token_idx = token_start; token_idx < num_tokens; token_idx += token_stride) {
280:             const auto token_i64_idx = static_cast<int64_t>(token_idx);
281: 
282:             // Wait TMA store arrivals
283:             ptx::tma_store_wait();
284:             __syncwarp();
285: 
286:             // Issue data TMA
287:             if (ptx::elect_one_sync()) {
288:                 ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
289:                                  mbarrier_ptr, kNumHiddenBytes);
290:             }
291:             __syncwarp();
292: 
293:             // Issue SF TMA or cp.async
294:             if constexpr (kNumSFPacks > 0) {
295:                 EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
296:                 const auto gmem_src_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
297:                 const auto smem_dst_ptr = tma_buffer.get_sf_ptr();
298: 
299:                 constexpr auto kNumFullIters = kNumSFPacks / 32;
300:                 #pragma unroll
301:                 for (int k = 0; k < kNumFullIters; ++ k) {
302:                     ptx::cp_async_ca(gmem_src_ptr + (k * 32 + lane_idx) * sf_hidden_stride,
303:                                      smem_dst_ptr + k * 32 + lane_idx);
304:                 }
305:                 if (kNumFullIters * 32 + lane_idx < kNumSFPacks) {
306:                     ptx::cp_async_ca(gmem_src_ptr + (kNumFullIters * 32 + lane_idx) * sf_hidden_stride,
307:                                      smem_dst_ptr + kNumFullIters * 32 + lane_idx);
308:                 }
309:                 ptx::cp_async_mbarrier_arrive(mbarrier_ptr);
310:                 __syncwarp();
311:             }
312: 
313:             // Load top-k indices and weights
314:             EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
315:             int stored_dst_rank_idx = -1;
316:             if (lane_idx < kNumTopk) {
317:                 const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
318:                 stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
319:                 tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
320:                 if (topk_weights != nullptr)
321:                     tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
322:             }
323:             __syncwarp();
324: 
325:             // Add source metadata (rank index and token index)
326:             // Please ensure no TMA buffer shared memory writes after this part
327:             if (ptx::elect_one_sync())
328:                 *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
329:             ptx::tma_store_fence();
330:             __syncwarp();
331: 
332:             // Deduplicate ranks and assign slots
333:             int stored_dst_slot_idx = -1;
334:             if constexpr (kReuseSlotIndices) {
335:                 if (lane_idx < kNumTopk)
336:                     stored_dst_slot_idx = __ldg(dst_buffer_slot_idx + token_idx * kNumTopk + lane_idx);
337:                 stored_dst_slot_idx = stored_dst_slot_idx >= 0 ?
338:                     (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
339:             } else {
340:                 if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
341:                     stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);
342:                 if (lane_idx < kNumTopk) {
343:                     const auto value = stored_dst_slot_idx >= 0 ?
344:                         rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
345:                     dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
346:                 }
347:             }
348:             __syncwarp();
349: 
350:             // Wait TMA load arrival
351:             // NOTES: this arrive must be after the `ptx::cp_async_mbarrier_arrive`
352:             if (ptx::elect_one_sync()) {
353:                 ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
354:                 ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
355:             }
356:             __syncwarp();
357: 
358:             // TMA store to send buffer
359:             auto send_buffer_ptr = send_buffer.get_token_buffer(token_idx).get_base_ptr();
360:             if constexpr (not kIsScaleupNVLink) {
361:                 if (ptx::elect_one_sync())
362:                     ptx::tma_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
363:                 ptx::tma_store_commit();
364:                 __syncwarp();
365:             }
366: 
367:             // Issue TMA NVLink stores
368:             EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
369:             const auto dst_ptr = stored_dst_slot_idx >= 0 ?
370:                 gin.get_data_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
371:                 nullptr;
372:             if (dst_ptr != nullptr)
373:                 ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
374:             ptx::tma_store_commit();
375:             __syncwarp();
376: 
377:             // Issue RDMA put
378:             if constexpr (not kIsScaleupNVLink) {
379:                 // Wait the send buffer store to arrive
380:                 ptx::tma_store_wait<1>();
381:                 __syncwarp();
382: 
383:                 // NOTES: we should skip the NVLink accessible ranks
384:                 if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
385:                     gin.put_data<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
386:                                     send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
387:                 }
388:                 __syncwarp();
389:             }
390:         }
391:     }
392: 
393:     // Barrier to ensure data arrival
394:     comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
395:                       kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag1, true, true, false>(
396:         gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
397: 
398:     // Trigger the copy epilogue kernel
399:     cudaTriggerProgrammaticLaunchCompletion();
400: 
401:     // Clean atomic counters
402:     EP_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");
403:     if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumRanks)
404:         workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
405: }
