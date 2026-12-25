// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (csrc/buffers/ep.hpp:274-386)
274:     static int64_t calculate_buffer_size(const int64_t& nccl_comm,
275:                                          const int& num_max_tokens_per_rank, const int& hidden,
276:                                          int num_topk, const bool& use_fp8_dispatch,
277:                                          const bool& allow_hybrid_mode,
278:                                          const bool& allow_multiple_reduction) {
279:         EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and hidden > 0);
280: 
281:         // The worst case SF bytes must be less than the main part
282:         EP_HOST_ASSERT(math::ceil_div(hidden, 32) * sizeof(float) <= hidden);
283: 
284:         // NOTES: there are lots of `kNumTopk <= 32` restrictions, so we use 32 to calculate token size
285:         num_topk = num_topk == 0 ? 32 : num_topk;
286: 
287:         // Topology
288:         const auto [num_rdma_ranks, num_nvl_ranks] = comm::get_physical_domain_size(nccl_comm);
289:         const auto [num_scaleout_ranks, num_scaleup_ranks] = comm::get_logical_domain_size(nccl_comm, allow_hybrid_mode);
290:         const auto is_scaleup_nvlink = num_scaleup_ranks == num_nvl_ranks;
291: 
292:         // Dispatch size
293:         const auto elem_size = use_fp8_dispatch ? sizeof(__nv_fp8_e4m3) : sizeof(nv_bfloat16);
294:         const auto num_sf_packs = use_fp8_dispatch ? math::ceil_div(hidden, 32) : 0; // An approximation for number of SF packs
295:         const auto num_dispatch_bytes = get_dispatch_buffer_size(
296:             num_max_tokens_per_rank, hidden, num_sf_packs, num_topk, elem_size,
297:             num_scaleout_ranks, num_scaleup_ranks,
298:             is_scaleup_nvlink);
299: 
300:         // Combine layout
301:         const auto num_combine_bytes = get_combine_buffer_size(
302:             num_max_tokens_per_rank, hidden, num_topk,
303:             num_scaleout_ranks, num_scaleup_ranks,
304:             is_scaleup_nvlink, allow_multiple_reduction);
305: 
306:         // Return the maximum of those layouts, aligned to 2 MB
307:         return math::align<int64_t>(std::max(num_dispatch_bytes, num_combine_bytes), kNumAllocationAlignmentBytes);
308:     }
309: 
310:     pybind11::tuple
311:     dispatch(const torch::Tensor& x,
312:              const std::optional<torch::Tensor>& sf,
313:              const torch::Tensor& topk_idx,
314:              const std::optional<torch::Tensor>& topk_weights,
315:              const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
316:              const std::optional<int>& cached_num_recv_tokens,
317:              const std::optional<int>& cached_num_expanded_tokens,
318:              const std::optional<std::vector<int>>& cached_num_recv_tokens_per_expert_list,
319:              const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_scaleup_rank,
320:              const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_expert,
321:              const std::optional<torch::Tensor>& cached_num_unaligned_recv_tokens_per_expert,
322:              const std::optional<torch::Tensor>& cached_dst_buffer_slot_idx,
323:              const std::optional<torch::Tensor>& cached_token_metadata_at_forward,
324:              const std::optional<torch::Tensor>& cached_recv_src_metadata,
325:              const std::optional<torch::Tensor>& cached_channel_linked_list,
326:              const int& num_max_tokens_per_rank,
327:              const int& num_experts, const int& expert_alignment,
328:              const int& num_sms, const int& num_qps,
329:              const std::optional<EventHandle>& previous_event,
330:              const bool& async_with_compute_stream,
331:              const bool& allocate_on_comm_stream,
332:              const bool& do_cpu_sync,
333:              const bool& do_expand, const bool& do_zero_padding,
334:              const bool& use_tma_aligned_col_major_sf,
335:              const bool& defer_epilogue) const {
336:         // Check SM count
337:         EP_HOST_ASSERT(num_sms > 0 and num_sms <= jit->device.get_num_sms());
338:         EP_HOST_ASSERT((num_sms > 1 or context->num_scaleout_ranks == 1 or context->num_scaleup_ranks == 1) and
339:                        "Hybrid dispatch requires at least 2 SMs");
340: 
341:         // Zero padding only makes sense with expand mode
342:         EP_HOST_ASSERT(not do_zero_padding or do_expand);
343: 
344:         // Cached mode must have responding handles
345:         const bool cached_mode = cached_num_recv_tokens.has_value();
346:         if (cached_mode) {
347:             EP_HOST_ASSERT(cached_num_recv_tokens.has_value());
348:             EP_HOST_ASSERT(cached_num_recv_tokens_per_expert_list.has_value());
349:             EP_HOST_ASSERT(cached_num_expanded_tokens.has_value());
350:             EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_scaleup_rank.has_value());
351:             EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_expert.has_value());
352:             EP_HOST_ASSERT(cached_dst_buffer_slot_idx.has_value());
353:             EP_HOST_ASSERT(cached_recv_src_metadata.has_value());
354:             EP_HOST_ASSERT(cached_recv_src_metadata->is_cuda() and cached_recv_src_metadata->is_contiguous());
355: 
356:             // Hybrid kernels require more
357:             if (context->num_scaleout_ranks > 1) {
358:                 EP_HOST_ASSERT(cached_token_metadata_at_forward.has_value());
359:                 EP_HOST_ASSERT(cached_channel_linked_list.has_value());
360:             }
361:         }
362: 
363:         // Check data tensor
364:         const auto [num_tokens, hidden] = get_shape<2>(x);
365:         const auto num_hidden_bytes = hidden * static_cast<int>(x.element_size());
366:         const auto num_local_experts = num_experts / context->num_ranks;
367:         EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous());
368:         EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
369:         EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
370: 
371:         // Check SF stuffs
372:         int num_sf_packs = 0;
373:         void* sf_ptr = nullptr;
374:         int sf_token_stride = 0, sf_hidden_stride = 0;
375:         if (sf.has_value()) {
376:             // SF must be FP32 or packed UE8M0x4
377:             const auto [num_tokens_, num_sf_packs_] = get_shape<2>(sf.value());
378:             EP_HOST_ASSERT(num_tokens == num_tokens_);
379:             EP_HOST_ASSERT(sf->is_cuda());
380:             EP_HOST_ASSERT(sf->element_size() == sizeof(sf_pack_t));
381:             num_sf_packs = num_sf_packs_;
382:             sf_ptr = sf->data_ptr();
383:             sf_token_stride = sf->stride(0);
384:             sf_hidden_stride = sf->stride(1);
385:         }
386: 
