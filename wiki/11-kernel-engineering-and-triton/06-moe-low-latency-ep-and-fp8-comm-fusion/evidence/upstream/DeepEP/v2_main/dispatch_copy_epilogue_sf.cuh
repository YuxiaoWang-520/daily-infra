// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh:45-208)
45:     // Buffer layouts
46:     extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
47:     const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
48:     const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
49:         .get_rank_buffer(warp_idx).get_token_buffer(0);
50:     const auto scaleup_buffer = layout::BufferLayout<false>(token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
51: 
52:     // Init TMA
53:     ptx::arrival_phase phase = 0;
54:     const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
55:     if (ptx::elect_one_sync())
56:         ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
57:     __syncwarp();
58: 
59:     // Will block until the main dispatch kernel has finished and all data are visible
60:     // NOTES: PDL is used, please do not use `__ldg`
61:     cudaGridDependencySynchronize();
62: 
63:     // For no CPU sync case, the number of received tokens should be read from the GPU tensor
64:     if (num_recv_tokens == kNumMaxTokensPerRank * kNumRanks)
65:         num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumScaleupRanks - 1];
66: 
67:     // Current rank indices should be maintained
68:     int current_rank_idx = -1, stored_psum_num_recv_tokens;
69:     int current_rank_start = 0, current_rank_end = 0;
70:     #pragma unroll
71:     for (int i = global_warp_idx; i < num_recv_tokens; i += kNumWarps * kNumSMs) {
72:         // Calculate token index in the buffer
73:         while (i >= current_rank_end) {
74:             current_rank_idx += 1;
75:             EP_DEVICE_ASSERT(current_rank_idx < kNumScaleupRanks);
76:             const auto stored_lane_idx = current_rank_idx % 32;
77:             if (stored_lane_idx == 0 and current_rank_idx + lane_idx < kNumScaleupRanks)
78:                 stored_psum_num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[current_rank_idx + lane_idx];
79:             current_rank_start = current_rank_end;
80:             current_rank_end = ptx::exchange(stored_psum_num_recv_tokens, stored_lane_idx);
81:         }
82:         const auto buffer_token = scaleup_buffer.get_rank_buffer(current_rank_idx).get_token_buffer(i - current_rank_start);
83: 
84:         // Wait buffer releases
85:         ptx::tma_store_wait();
86:         __syncwarp();
87: 
88:         // Issue TMA loads
89:         // Including all stuffs: data, SF, top-k metadata
90:         if (ptx::elect_one_sync()) {
91:             ptx::tma_load_1d(tma_buffer.get_base_ptr(), buffer_token.get_base_ptr(),
92:                              mbarrier_ptr, tma_buffer.get_num_bytes<false>());
93:             ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, tma_buffer.get_num_bytes<false>());
94:         }
95:         __syncwarp();
96: 
97:         // Load target expert indices separately to tolerate TMA load latency
98:         EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
99:         int dst_expert_idx = -1;
100:         if (lane_idx < kNumTopk)
101:             dst_expert_idx = buffer_token.get_topk_idx_ptr()[lane_idx];
102:         __syncwarp();
103: 
104:         // Validate target expert indices and store for non-expand mode
105:         const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
106:         const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
107:         dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
108:         EP_DEVICE_ASSERT(ptx::deduplicate(dst_expert_idx, lane_idx) or dst_expert_idx == -1);
109:         if (not kDoExpand and lane_idx < kNumTopk)
110:             recv_topk_idx[i * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);
111:         __syncwarp();
112: 
113:         // Calculate target indices in the tensor
114:         constexpr int kMetadataStride = 2 + kNumTopk;
115:         int dst_tensor_idx = -1;
116:         if (not kDoExpand and ptx::elect_one_sync()) {
117:             dst_tensor_idx = i;
118:         } else if (kDoExpand and kCachedMode and lane_idx < kNumTopk) {
119:             // Cached expand mode: read pre-computed dst_tensor_idx from metadata
120:             dst_tensor_idx = recv_src_metadata[i * kMetadataStride + 2 + lane_idx];
121:         } else if (kDoExpand and not kCachedMode and dst_expert_idx >= 0) {
122:             dst_tensor_idx = atomicAdd(psum_num_recv_tokens_per_expert + dst_expert_idx, 1);
123:         }
124:         __syncwarp();
125: 
126:         // Wait for TMA arrival
127:         if (ptx::elect_one_sync())
128:             ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
129:         __syncwarp();
130: 
131:         // Maintain linked list
132:         if constexpr (kDoCreateLinkedList) {
133:             if (ptx::elect_one_sync())
134:                 channel_linked_list[tma_buffer.get_linked_list_idx_ptr()[master_src_topk_idx]] = i;
135:             __syncwarp();
136:         }
137: 
138:         // Issue TMA stores for data
139:         if (kDoExpand ? (dst_tensor_idx >= 0) : ptx::elect_one_sync()) {
140:             ptx::tma_store_1d(math::advance_ptr(recv_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes),
141:                               tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
142:             ptx::tma_store_commit();
143:         }
144:         __syncwarp();
145: 
146:         // Store SF
147:         if constexpr (kNumSFPacks > 0) {
148:             constexpr auto kNumFullIters = kNumSFPacks / 32;
149:             const bool do_last_iter = (kNumSFPacks % 32 != 0) and (kNumFullIters * 32 + lane_idx < kNumSFPacks);
150:             EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
151: 
152:             // Load into registers
153:             const auto smem_src_ptr = tma_buffer.get_sf_ptr();
154:             sf_pack_t reg_src[kNumFullIters + 1];
155:             #pragma unroll
156:             for (int k = 0; k < kNumFullIters; ++ k)
157:                 reg_src[k] = smem_src_ptr[k * 32 + lane_idx];
158:             if (do_last_iter)
159:                 reg_src[kNumFullIters] = smem_src_ptr[kNumFullIters * 32 + lane_idx];
160: 
161:             // Prepare strides
162:             const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
163:             const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);
164: 
165:             // Iterate through all valid indices and store into output buffer
166:             auto mask = kDoExpand ? ptx::gather(dst_tensor_idx >= 0) : 1;
167:             while (mask) {
168:                 const int valid_lane_idx = __ffs(mask) - 1;
169:                 const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
170:                     ptx::exchange(dst_tensor_idx, valid_lane_idx) * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
171:                 #pragma unroll
172:                 for (int k = 0; k < kNumFullIters; ++ k)
173:                     gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[k];
174:                 if (do_last_iter)
175:                     gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[kNumFullIters];
176:                 mask ^= 1 << valid_lane_idx;
177:             }
178:         }
179: 
180:         // Store the top-k weights
181:         if (kDoExpand and recv_topk_weights != nullptr and dst_tensor_idx >= 0) {
182:             recv_topk_weights[dst_tensor_idx] = tma_buffer.get_topk_weights_ptr()[lane_idx];
183:         } else if (not kDoExpand and recv_topk_weights != nullptr and lane_idx < kNumTopk) {
184:             // For backward, weights are optional
185:             recv_topk_weights[i * kNumTopk + lane_idx] = tma_buffer.get_topk_weights_ptr()[lane_idx];
186:         }
187:         __syncwarp();
188: 
189:         // Write source token index (skip in cached mode as metadata is reused)
190:         // And:
191:         //   - Non-hybrid mode: the source scaleup peer rank index and master top-k lane index
192:         //   - Hybrid mode: the slot index and master top-k lane index
193:         if constexpr (not kCachedMode) {
194:             if (ptx::elect_one_sync()) {
195:                 recv_src_metadata[i * kMetadataStride + 0] = *tma_buffer.get_src_token_global_idx_ptr();
196:                 if constexpr (kNumScaleoutRanks == 1) {
197:                     recv_src_metadata[i * kMetadataStride + 1] = current_rank_idx * kNumTopk + master_src_topk_idx;
198:                 } else {
199:                     recv_src_metadata[i * kMetadataStride + 1] = (i - current_rank_start) * kNumTopk + master_src_topk_idx;
200:                 }
201:             }
202:             __syncwarp();
203: 
204:             // Write reduction source indices
205:             if (kDoExpand and lane_idx < kNumTopk)
206:                 recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
207:             __syncwarp();
208:         }
