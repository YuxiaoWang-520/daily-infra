// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/impls/ep/combine.cuh:45-244)
45:     // We should assign the real number of received tokens if without CPU sync
46:     if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
47:         num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1);
48: 
49:     // Buffer layouts
50:     extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
51:     const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
52:     const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
53:         .get_rank_buffer(warp_idx).get_token_buffer(0);
54:     const auto recv_buffer = layout::BufferLayout<false>(
55:         token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
56:     const auto send_buffer = layout::BufferLayout<false>(
57:         token_layout, kNumRanks,
58:         kNumMaxTokensPerRank * (kDoExpandedSend ? kNumTopk : 1),
59:         recv_buffer.get_buffer_end_ptr());
60: 
61:     // Init TMA
62:     ptx::arrival_phase phase = 0;
63:     const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
64:     if (ptx::elect_one_sync())
65:         ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
66:     __syncwarp();
67: 
68:     // Expanding send mode must not be backward
69:     if constexpr (kDoExpandedSend)
70:         EP_DEVICE_ASSERT(topk_weights == nullptr);
71: 
72:     // Gin handle
73:     // We treat each warp as a "channel"
74:     const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumWarps>(sm_idx, warp_idx);
75:     const auto gin = comm::NCCLGin(nccl_dev_comm, data_window, signal_window, qp_idx, sharing_mode);
76: 
77:     // Full barrier to ensure the remote buffer is available
78:     const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
79:     comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
80:                       kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
81:         gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
82: 
83:     // Do TMA writes into the remote buffers
84:     int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumSMs * kNumWarps);
85:     const int token_start_idx = num_tokens_per_warp * global_warp_idx;
86:     const int token_end_idx = min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
87:     for (int i = token_start_idx; i < token_end_idx; ++ i) {
88:         // The master slot index during dispatch
89:         constexpr int kMetadataStride = 2 + kNumTopk;
90:         const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
91:         const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
92:         const int src_rank_idx = src_rank_topk_idx / kNumTopk;
93:         const int src_topk_idx = src_rank_topk_idx % kNumTopk;
94: 
95:         // Directly to the remote or via RDMA
96:         const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
97:         layout::TokenLayout master_token_buffer = [=]() {
98:             // NVLink bypass
99:             if (nvlink_bypass) {
100:                 auto token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
101:                 token_buffer.set_base_ptr(gin.get_data_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
102:                 return token_buffer;
103:             }
104: 
105:             // Use RDMA
106:             return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
107:         }();
108: 
109:         // Hidden requirements
110:         EP_STATIC_ASSERT(kHidden % (32 * sizeof(int2) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");
111:         using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
112:         constexpr int kHiddenVec = kHidden * sizeof(nv_bfloat16) / sizeof(combine_vec_t);
113: 
114:         // Read source indices for expand mode
115:         int stored_topk_slot_idx = -1;
116:         if constexpr (kUseExpandedLayout) {
117:             if (lane_idx < kNumTopk)
118:                 stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
119:             __syncwarp();
120:         }
121: 
122:         // 3 cases:
123:         //  - no expand + no reduce, or expand + no reduce
124:         //  - expand + reduce
125:         //  - expand + send all
126:         auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
127:         auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
128:         if (no_local_reduce) {
129:             int token_idx_in_tensor = i;
130:             if constexpr (kUseExpandedLayout)
131:                 token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));
132: 
133:             // No reduce
134:             if (ptx::elect_one_sync()) {
135:                 const auto load_ptr =
136:                     math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
137:                 ptx::tma_store_wait();
138:                 ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
139:                 ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
140:                 ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
141:                 ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
142:                 ptx::tma_store_commit();
143:             }
144:             __syncwarp();
145:         } else if constexpr (kAllowMultipleReduction) {
146:             // Do local reduction
147:             // Sort valid top-k indices to front
148:             int topk_slot_idx[kNumTopk];
149:             compute_topk_slots(
150:                 topk_slot_idx, reduce_valid_mask,
151:                 [=](const int& idx) {
152:                     return ptx::exchange(stored_topk_slot_idx, idx);
153:                 }
154:             );
155: 
156:             // Reduce into shared memory
157:             constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
158:             combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks), false>(
159:                 lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
160:                 /* Get source base */ [=](const int& slot_idx) {
161:                     return math::advance_ptr<combine_vec_t>(
162:                         x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
163:                 },
164:                 /* Wait buffer release */ [=]() {
165:                     ptx::tma_store_wait();
166:                     __syncwarp();
167:                 }
168:             );
169:             ptx::tma_store_fence();
170:             __syncwarp();
171: 
172:             // Issue TMA stores
173:             if (ptx::elect_one_sync()) {
174:                 ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
175:                 ptx::tma_store_commit();
176:             }
177:             __syncwarp();
178:         } else {
179:             // No local reduction, send all data (expanded send)
180:             #pragma unroll
181:             for (int k = 0; k < kNumTopk; ++ k) {
182:                 const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
183:                 if (slot_idx >= 0) {
184:                     const auto src_token_ptr = math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
185:                     const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
186:                     if (ptx::elect_one_sync()) {
187:                         // Load
188:                         ptx::tma_store_wait();
189:                         ptx::tma_load_1d(tma_buffer.get_base_ptr(), src_token_ptr, mbarrier_ptr, kNumHiddenBytes);
190:                         ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
191:                         ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
192: 
193:                         if (nvlink_bypass) {
194:                             // Write into the same position
195:                             ptx::tma_store_1d(gin.get_data_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx),
196:                                               tma_buffer.get_base_ptr(), kNumHiddenBytes);
197:                             ptx::tma_store_commit();
198:                         } else {
199:                             // Write to the RDMA send buffer
200:                             const auto send_token_buffer =
201:                                 send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
202:                             ptx::tma_store_1d(send_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
203:                             ptx::tma_store_commit();
204:                             ptx::tma_store_wait();
205: 
206:                             // Issue RDMA
207:                             gin.put_data<team_t>(token_buffer.get_base_ptr(), send_token_buffer.get_base_ptr(),
208:                                             kNumHiddenBytes, src_rank_idx);
209:                         }
210:                     }
211:                     __syncwarp();
212:                 }
213:             }
214:         }
215: 
216:         // Write topk weights
217:         if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
218:             float value = 0;
219:             if constexpr (kUseExpandedLayout) {
220:                 if (stored_topk_slot_idx >= 0)
221:                     value = __ldg(topk_weights + stored_topk_slot_idx);
222:             } else {
223:                 value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
224:             }
225:             master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
226:         }
227:         __syncwarp();
228: 
229:         // Wait send buffer's TMA store and issue RDMA send
230:         // NOTES: `kDoExpandedSend` mode has already issued
231:         if (not kDoExpandedSend and not nvlink_bypass and ptx::elect_one_sync()) {
232:             ptx::tma_store_wait();
233:             const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
234:                 .get_token_buffer(src_token_idx).get_base_ptr();
235:             gin.put_data<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
236:                             master_token_buffer.get_num_bytes<false>(), src_rank_idx);
237:         }
238:     }
239: 
240:     // Final barrier to ensure data arrival
241:     comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
242:                       kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, false>(
243:         gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
244: }
