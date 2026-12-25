// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, csrc/kernels/ibgda_device.cuh:339-390)
339: nvshmemi_ibgda_put_nbi_warp(uint64_t req_rptr, uint64_t req_lptr, size_t bytes, int dst_pe, int qp_id, int lane_id, int message_idx) {
340:     // Get lkey and rkey, store them into lanes
341:     uint32_t num_wqes = 0;
342:     __be32 my_lkey = 0;
343:     uint64_t my_laddr = 0;
344:     __be32 my_rkey = 0;
345:     uint64_t my_raddr = 0;
346:     uint64_t my_chunk_size = 0;
347: 
348:     auto qp = ibgda_get_rc(dst_pe, qp_id);
349: 
350:     // Decide how many messages (theoretically 3 for maximum)
351:     auto remaining_bytes = bytes;
352:     while (remaining_bytes > 0) {
353:         if (lane_id == num_wqes) {
354:             my_chunk_size = min(remaining_bytes,
355:                                 ibgda_get_lkey_and_rkey(my_laddr = req_lptr,
356:                                                         &my_lkey,
357:                                                         req_rptr,
358:                                                         dst_pe,
359:                                                         &my_raddr,
360:                                                         &my_rkey,
361:                                                         qp->dev_idx));
362:         }
363: 
364:         // Move one more message
365:         auto chunk_size = __shfl_sync(0xffffffff, my_chunk_size, static_cast<int>(num_wqes));
366:         remaining_bytes -= chunk_size;
367:         req_lptr += chunk_size;
368:         req_rptr += chunk_size;
369:         ++ num_wqes;
370:     }
371:     EP_DEVICE_ASSERT(num_wqes <= 32);
372: 
373:     // Process WQE
374:     uint64_t base_wqe_idx = 0;
375:     if (lane_id == 0)
376:         base_wqe_idx = ibgda_reserve_wqe_slots(qp, num_wqes);
377:     base_wqe_idx = __shfl_sync(0xffffffff, base_wqe_idx, 0);
378:     if (lane_id < num_wqes) {
379:         auto wqe_idx = base_wqe_idx + lane_id;
380:         auto wqe_ptr = ibgda_get_wqe_ptr(qp, wqe_idx);
381:         ibgda_write_rdma_write_wqe(qp, my_laddr, my_lkey, my_raddr, my_rkey, my_chunk_size,
382:                                    wqe_idx, &wqe_ptr);
383:     }
384:     __syncwarp();
385: 
386:     // Submit
387:     if (lane_id == 0)
388:         ibgda_submit_requests<kAlwaysDoPostSend>(qp, base_wqe_idx, num_wqes, message_idx);
389:     __syncwarp();
390: }
