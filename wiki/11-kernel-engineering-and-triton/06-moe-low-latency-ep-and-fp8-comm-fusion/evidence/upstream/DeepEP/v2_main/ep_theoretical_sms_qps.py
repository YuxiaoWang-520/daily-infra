// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/buffers/ep.py:462-593)
462:     @weak_lru(maxsize=None)
463:     def get_theoretical_num_sms(self, num_experts: int, num_topk: int,
464:                                 num_scaleout_topk: int = 0,
465:                                 rdma_gbs: float = 0, nvlink_gbs: float = 0,
466:                                 sm_read_gbs: float = 0, sm_write_gbs: float = 0) -> int:
467:         """
468:         Estimate the optimal number of SMs for dispatch/combine kernels based on bandwidth modeling.
469:         The result is cached. This assumes a balanced gate distribution.
470: 
471:         Arguments:
472:             num_experts: the number of all experts.
473:             num_topk: the number of top-k experts per token.
474:             num_scaleout_topk: reserved for balanced gate (must be 0 currently).
475:             rdma_gbs: the RDMA bandwidth in GB/s (0 for auto-detect).
476:             nvlink_gbs: the NVLink bandwidth in GB/s (0 for auto-detect).
477:             sm_read_gbs: the per-SM HBM read bandwidth in GB/s (0 for the default).
478:             sm_write_gbs: the per-SM HBM write bandwidth in GB/s (0 for the default).
479: 
480:         Returns:
481:             num_sms: the recommended SM count (even, at least 4).
482:         """
483:         # TODO: support `do_expand` and `allow_multiple_reduction`
484: 
485:         # The `1` in this function means scale-up traffic
486:         # i.e. the HBM read volume of the dispatch copy epilogue, equals to "the number of tokens" * "num_expected_topk" * "data size per token"
487:         # NOTES: this is for balanced gate
488:         # For V3.0's group-limited gate, please do not use this function
489:         # TODO: support this
490:         assert num_scaleout_topk == 0
491: 
492:         # Get bandwidth
493:         sm_read_gbs = get_sm_read_gbs() if sm_read_gbs == 0 else sm_read_gbs
494:         sm_write_gbs = get_sm_write_gbs() if sm_write_gbs == 0 else sm_write_gbs
495:         if rdma_gbs == 0 and self.num_rdma_ranks > 1:
496:             rdma_gbs = get_rdma_gbs()
497:         if nvlink_gbs == 0:
498:             nvlink_gbs = get_nvlink_gbs()
499: 
500:         # Initial count
501:         # NOTES: we don't count HBM traffic
502:         sm_read, sm_write = 0, 0
503:         rdma_traffic, nvlink_traffic = 0, 0
504: 
505:         def get_expected_topk(num_groups: int) -> float:
506:             assert num_experts % num_groups == 0
507:             return num_groups * (1 - math.comb(num_experts - num_experts // num_groups, num_topk) / math.comb(num_experts, num_topk))
508: 
509:         # Expected top-k scale-out ranks
510:         num_expected_scaleout_topk = get_expected_topk(self.num_scaleout_ranks) if self.num_scaleout_ranks > 1 else 0
511: 
512:         # Expected top-k scale-up ranks
513:         num_expected_topk = get_expected_topk(self.num_ranks)
514: 
515:         # Read tokens
516:         sm_read += 1 / num_expected_topk
517: 
518:         # NOTES: we don't consider the skip-send-buffer cases (all selections fall in the local)
519:         if self.num_scaleout_ranks > 1:
520:             # Scaleout warps: write send buffer
521:             sm_write += 1 / num_expected_topk
522: 
523:             # Scaleout traffic
524:             sm_write += (1 / num_expected_topk) * (num_expected_scaleout_topk / self.num_scaleout_ranks)  # Local bypass
525:             rdma_traffic += (1 / num_expected_topk) * (num_expected_scaleout_topk * (1 - 1 / self.num_scaleout_ranks))
526: 
527:             # Forward warps
528:             sm_read += num_expected_scaleout_topk / num_expected_topk
529:             sm_write += 1  # Issue scaleup
530:             nvlink_traffic += 1 - (1 / self.num_scaleup_ranks)
531:         else:
532:             # Write send buffer
533:             if self.num_rdma_ranks > 1:
534:                 sm_write += 1 / num_expected_topk
535: 
536:             # Issue NVLink
537:             sm_write += self.num_nvlink_ranks / self.num_ranks
538: 
539:             # NVLink and RDMA traffic
540:             nvlink_traffic += self.num_nvlink_ranks / self.num_ranks * (1 - 1 / self.num_nvlink_ranks)  # Except local bypass
541:             rdma_traffic += (self.num_ranks - self.num_nvlink_ranks) / self.num_ranks
542: 
543:         # Found the bounded one
544:         if self.num_scaleout_ranks > 1 and (rdma_traffic / rdma_gbs) > (nvlink_traffic / nvlink_gbs):
545:             bounded_traffic, bounded_gbs = rdma_traffic, rdma_gbs
546:         else:
547:             bounded_traffic, bounded_gbs = nvlink_traffic, nvlink_gbs
548: 
549:         # Calculate SM count
550:         # NOTES: will try to use more SMs if not overlap with compute
551:         num_device_sms = torch.cuda.get_device_properties('cuda').multi_processor_count
552:         num_sms = num_device_sms  # No traffic, e.g., EP=1
553:         if bounded_traffic > 0:
554:             num_sms = max(
555:                 # Dispatch
556:                 bounded_gbs / bounded_traffic * sm_read / sm_read_gbs,
557:                 bounded_gbs / bounded_traffic * sm_write / sm_write_gbs,
558:                 # Combine
559:                 bounded_gbs / bounded_traffic * (sm_write - nvlink_traffic) / sm_read_gbs,
560:                 bounded_gbs / bounded_traffic * (sm_read + nvlink_traffic) / sm_write_gbs,
561:             )
562:         num_sms = align(max(4, math.ceil(num_sms * 1.3)), 4)
563:         num_sms = num_sms if self.prefer_overlap_with_compute else max(num_sms, 64)
564:         num_sms = min(num_sms, num_device_sms // 2 * 2)
565: 
566:         # Summary
567:         if os.environ.get('EP_BUFFER_DEBUG', 0):
568:             print(f'EP SM approximation: '
569:                   f'{sm_read=}, {sm_write=}, {rdma_traffic=}, {nvlink_traffic=}, '
570:                   f'{rdma_gbs=}, {nvlink_gbs=}, '
571:                   f'{num_expected_scaleout_topk=}, {num_expected_topk=}, '
572:                   f'{bounded_traffic=}, {bounded_gbs=}, {num_sms=}')
573:         return num_sms
574: 
575:     def get_theoretical_num_qps(self, num_sms: int) -> int:
576:         """
577:         Estimate the optimal number of RDMA QPs based on SM count and mode.
578: 
579:         Arguments:
580:             num_sms: the number of SMs used for the dispatch/combine kernel.
581: 
582:         Returns:
583:             num_qps: the recommended QP count, capped by `num_allocated_qps`.
584:         """
585:         # For direct mode, we encourage less QPs to reduce DB ringing overhead
586:         num_qps = min(num_sms, 8 + 1)
587: 
588:         # For hybrid mode, we encourage every channel (and notify) to have an independent QP
589:         if self.allow_hybrid_mode:
590:             num_qps = num_sms * 16 + 1
591: 
592:         return min(num_qps, self.num_allocated_qps)
593: 
