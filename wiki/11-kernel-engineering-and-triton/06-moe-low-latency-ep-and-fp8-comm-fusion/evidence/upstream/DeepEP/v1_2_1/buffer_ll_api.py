// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, deep_ep/buffer.py:530-645)
530:     def low_latency_dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor,
531:                              num_max_dispatch_tokens_per_rank: int, num_experts: int,
532:                              cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
533:                              dispatch_wait_recv_cost_stats: Optional[torch.Tensor] = None,
534:                              use_fp8: bool = True, round_scale: bool = False, use_ue8m0: bool = False,
535:                              async_finish: bool = False, return_recv_hook: bool = False) -> \
536:             Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable]:
537:         """
538:         A low-latency implementation for dispatching with IBGDA.
539:         This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
540:             (specifically, IBGDA must be enabled).
541:         Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
542:             low-latency kernels' result tensors at a single moment.
543: 
544:         Arguments:
545:             x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
546:                 supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
547:             topk_idx: `torch.Tensor` with `torch.int64`, shaped as `[num_tokens, num_topk]`, only several top-k shapes
548:                 are supported. `-1` indices (not selecting any expert) are supported.
549:             num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
550:             num_experts: the number of all experts.
551:             cumulative_local_expert_recv_stats: a cumulative expert count tensor for statistics, which should have shape
552:                 `[num_local_experts]` and be typed as `torch.int`. This is useful for online service EP load balance
553:                 monitoring.
554:             dispatch_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
555:                 which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
556:                 This is useful for detecting and precisely localizing slow anomalies.
557:             use_fp8: whether to enable FP8 casting, with this, the received data will be a tuple of FP8 tensor and scaling factors.
558:             round_scale: whether round the scaling factors into power of 2.
559:             use_ue8m0: whether use UE8M0 as scaling factor format (available only with `round_scale=True`).
560:             async_finish: the current stream will not wait for the communication kernels to be finished if set.
561:             return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
562:                 but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
563:                 If you do not set this flag, the kernel will ensure the data's arrival.
564: 
565:         Returns:
566:             recv_x: a tensor or tuple with received tokens for each expert.
567:                 With `use_fp8=True`: the first element is a `torch.Tensor` shaped as
568:                 `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.float8_e4m3fn`.
569:                 The second tensor is the corresponding scales for the first element with shape
570:                 `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 128]` with `torch.float`,
571:                 if `use_ue8m0=False`. With `use_ue8m0=True`, the second one is packed and shaped as
572:                 `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 512]` with type `torch.int`.
573:                 Notice that, the last-two-dimension of the scaling tensors are in column-major for TMA compatibility.
574:                 With `use_fp8=False`, the result would be a tensor shaped as
575:                 `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`.
576:                 Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
577:                 as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph if synced).
578:             recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
579:                 expert receives. As mentioned before, not all tokens are valid in `recv_x`.
580:             handle: the communication handle to be used in the `low_latency_combine` function.
581:             event: the event after executing the kernel (valid only if `async_finish` is set).
582:             hook: the receiving hook function (valid only if `return_recv_hook` is set).
583:         """
584:         packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, hook = \
585:             self.runtime.low_latency_dispatch(x, topk_idx,
586:                                               cumulative_local_expert_recv_stats,
587:                                               dispatch_wait_recv_cost_stats,
588:                                               num_max_dispatch_tokens_per_rank, num_experts,
589:                                               use_fp8, round_scale, use_ue8m0,
590:                                               async_finish, return_recv_hook)
591:         handle = (packed_recv_src_info, packed_recv_layout_range, num_max_dispatch_tokens_per_rank, x.size(1), num_experts)
592:         tensors_to_record = (x, topk_idx,
593:                              packed_recv_x, packed_recv_x_scales, packed_recv_count,
594:                              packed_recv_src_info, packed_recv_layout_range,
595:                              cumulative_local_expert_recv_stats)
596:         return (packed_recv_x, packed_recv_x_scales) if use_fp8 else packed_recv_x, packed_recv_count, handle, \
597:             EventOverlap(event, tensors_to_record if async_finish else None), hook
598: 
599:     # noinspection PyTypeChecker
600:     def low_latency_combine(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
601:                             handle: tuple, use_logfmt: bool = False, zero_copy: bool = False, async_finish: bool = False,
602:                             return_recv_hook: bool = False, out: Optional[torch.Tensor] = None,
603:                             combine_wait_recv_cost_stats: Optional[torch.Tensor] = None) -> \
604:             Tuple[torch.Tensor, EventOverlap, Callable]:
605:         """
606:         A low-latency implementation for combining tokens (reduce **with weights**) with IBGDA.
607:         This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
608:             (specifically, IBGDA must be enabled).
609:         Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
610:             low-latency kernels' result tensors at a single moment.
611: 
612:         Arguments:
613:             x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
614:                 the local calculated tokens to be sent to this original rank and reduced.
615:             topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected by the dispatched
616:                 tokens. `-1` indices (not selecting any expert) are supported. Note that, `num_combined_tokens` equals
617:                 to the number of dispatched tokens.
618:             topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`, the expert weights selected by the dispatched
619:                 tokens. The received tokens will be reduced with the weights in this tensor.
620:             handle: the communication handle given by the `dispatch` function.
621:             use_logfmt: whether to use an internal "LogFMT with dynamic per-64-channel cast" format (10 bits).
622:             zero_copy: whether the tensor is already copied into the RDMA buffer, should be cooperative
623:                 with `get_next_low_latency_combine_buffer`.
624:             async_finish: the current stream will not wait for the communication kernels to be finished if set.
625:             return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
626:                 but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
627:                 If you do not set this flag, the kernel will ensure the data's arrival.
628:             out: the in-place output tensor, if set, the kernel will write the result to this tensor and return it directly.
629:             combine_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
630:                 which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
631:                 This is useful for detecting and pre-cisely localizing slow anomalies.
632: 
633:         Returns:
634:             combined_x: the reduced token tensor, with shape `[num_combined_tokens, hidden]` and type `torch.bfloat16`.
635:             event: the event after executing the kernel (valid only if `async_finish` is set).
636:             hook: the receiving hook function (valid only if `return_recv_hook` is set).
637:         """
638:         src_info, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
639:         combined_x, event, hook = self.runtime.low_latency_combine(x, topk_idx, topk_weights, src_info, layout_range,
640:                                                                    combine_wait_recv_cost_stats,
641:                                                                    num_max_dispatch_tokens_per_rank, num_experts,
642:                                                                    use_logfmt, zero_copy, async_finish, return_recv_hook,
643:                                                                    out)
644:         tensors_to_record = (x, topk_idx, topk_weights, src_info, layout_range, combined_x)
645:         return combined_x, EventOverlap(event, tensors_to_record if async_finish else None), hook
