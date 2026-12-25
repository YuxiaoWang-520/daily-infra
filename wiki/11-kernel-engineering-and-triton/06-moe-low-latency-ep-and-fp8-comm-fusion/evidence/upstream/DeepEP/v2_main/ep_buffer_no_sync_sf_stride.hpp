// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (csrc/buffers/ep.hpp:688-769)
688:             } else {
689:                 // Non-cached mode without CPU sync, allocate with the worst case
690:                 num_recv_tokens = num_max_tokens_per_rank * context->num_ranks;
691:                 num_expanded_tokens = context->num_ranks * num_max_tokens_per_rank * std::min(num_topk, num_local_experts);
692:                 num_expanded_tokens += (expert_alignment - 1) * num_local_experts;
693:                 num_expanded_tokens = math::align(num_expanded_tokens, expert_alignment);
694:             }
695: 
696:             // Allocate received tensors
697:             // `recv_src_metadata` includes source token indices and buffer slot indices
698:             const auto num_allocated_tokens = do_expand ? num_expanded_tokens : num_recv_tokens;
699:             auto recv_x = torch::empty({num_allocated_tokens, hidden}, x.options());
700:             auto recv_sf = std::optional<torch::Tensor>();
701:             auto recv_topk_idx = std::optional<torch::Tensor>();
702:             auto recv_topk_weights = std::optional<torch::Tensor>();
703:             auto recv_src_metadata = cached_mode ?
704:                 cached_recv_src_metadata.value() :
705:                 torch::empty({num_recv_tokens, num_topk + 2},
706:                              torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));
707: 
708:             // Optional tensors
709:             void* recv_sf_ptr = nullptr;
710:             topk_idx_t* recv_topk_idx_ptr = nullptr;
711:             float* recv_topk_weights_ptr = nullptr;
712:             int recv_sf_token_stride = 0, recv_sf_hidden_stride = 0;
713:             if (sf.has_value()) {
714:                 if (not use_tma_aligned_col_major_sf) {
715:                     recv_sf_token_stride = num_sf_packs, recv_sf_hidden_stride = 1;
716:                 } else {
717:                     // TMA-aligned layout for the next GEMM input
718:                     recv_sf_token_stride = 1, recv_sf_hidden_stride = math::align(num_allocated_tokens, kNumAlignedSFPacks);
719:                 }
720:                 recv_sf = torch::empty_strided({num_allocated_tokens, num_sf_packs},
721:                                                {recv_sf_token_stride, recv_sf_hidden_stride},
722:                                                sf->options());
723:                 recv_sf_ptr = recv_sf->data_ptr();
724:             }
725:             if (not do_expand) {
726:                 recv_topk_idx = torch::empty({num_allocated_tokens, num_topk}, topk_idx.options());
727:                 recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
728:             }
729:             if (topk_weights.has_value()) {
730:                 recv_topk_weights = do_expand ?
731:                     torch::empty({num_allocated_tokens}, topk_weights->options()) :
732:                     torch::empty({num_allocated_tokens, num_topk}, topk_weights->options());
733:                 recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
734:             }
735: 
736:             // Process prefix sum, in expanding mode, it is also atomic counters
737:             if (not cached_mode) {
738:                 if (do_expand) {
739:                     // Slice the exclusive part and do atomic additions into inclusive
740:                     psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert.slice(0, 0, num_local_experts);
741:                 } else {
742:                     // Slice the inclusive part (and will not be used in the epilogue)
743:                     psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert.slice(0, 1, num_local_experts + 1);
744:                 }
745:             }
746:             EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.size(0) == num_local_experts);
747: 
748:             // Launch copy kernels with full SMs
749:             launch_dispatch_copy_epilogue(context->buffer, context->workspace,
750:                                           psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
751:                                           psum_num_recv_tokens_per_expert.data_ptr<int>(),
752:                                           recv_x.data_ptr(), recv_sf_ptr,
753:                                           recv_topk_idx_ptr, recv_topk_weights_ptr,
754:                                           recv_src_metadata.data_ptr<int>(),
755:                                           channel_linked_list_ptr,
756:                                           num_unaligned_recv_tokens_per_expert_ptr,
757:                                           num_recv_tokens, num_max_tokens_per_rank,
758:                                           num_hidden_bytes,
759:                                           num_sf_packs, recv_sf_token_stride, recv_sf_hidden_stride,
760:                                           num_experts, num_topk, expert_alignment,
761:                                           context->scaleout_rank_idx, context->scaleup_rank_idx,
762:                                           context->num_scaleout_ranks, context->num_scaleup_ranks,
763:                                           jit->device.get_num_sms(),
764:                                           jit->device.get_num_smem_bytes(),
765:                                           num_channels,
766:                                           do_expand, cached_mode,
767:                                           do_zero_padding,
768:                                           stream);
769: 
