// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, csrc/kernels/internode_ll.cu:39-340)
39: template <bool kUseFP8, bool kUseUE8M0, int kHidden>
40: __global__ __launch_bounds__(1024, 1) void
41: dispatch(void* packed_recv_x, void* packed_recv_x_scales,
42:          int* packed_recv_src_info, int64_t* packed_recv_layout_range,
43:          int* packed_recv_count,
44:          int* cumulative_local_expert_recv_stats,
45:          int64_t* dispatch_wait_recv_cost_stats,
46:          void* rdma_recv_x, int* rdma_recv_count, void* rdma_x,
47:          const void* x, const int64_t* topk_idx,
48:          int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
49:          int* next_clean, int num_next_clean_int,
50:          int num_tokens, int num_max_dispatch_tokens_per_rank,
51:          int num_topk, int num_experts, int rank, int num_ranks,
52:          int num_warp_groups, int num_warps_per_group,
53:          bool round_scale, int phases) {
54:     const auto sm_id = static_cast<int>(blockIdx.x);
55:     const auto thread_id = static_cast<int>(threadIdx.x);
56:     const auto warp_id = thread_id / 32, lane_id = get_lane_id();
57:     const auto num_sms = static_cast<int>(gridDim.x);
58:     const auto num_warps = num_warp_groups * num_warps_per_group;
59:     const auto num_local_experts = num_experts / num_ranks;
60:     const auto warp_group_id = warp_id / num_warps_per_group;
61:     const auto sub_warp_id = warp_id % num_warps_per_group;
62:     const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
63: 
64:     // May extract UE8M0 from the scales
65:     using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
66:     using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;
67:     EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");
68: 
69:     // FP8 staffs
70:     constexpr int kNumPerChannels = 128;
71:     const int num_scales = kHidden / kNumPerChannels;
72:     const size_t hidden_bytes = kHidden * (kUseFP8 ? sizeof(__nv_fp8_storage_t) : sizeof(nv_bfloat16));
73:     const size_t hidden_int4 = hidden_bytes / sizeof(int4);
74: 
75:     // Message package: index at source (int), 3 reserved int fields, hidden data, FP8 scales
76:     // NOTES: currently we have 3 reserved int fields for future use
77:     using vec_t = std::conditional_t<kUseFP8, int2, int4>;
78:     const size_t num_bytes_per_msg = sizeof(int4) + (kUseFP8 ? (kHidden + num_scales * sizeof(float)) : (kHidden * sizeof(nv_bfloat16)));
79:     const size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
80:     EP_DEVICE_ASSERT(num_bytes_per_msg % sizeof(int4) == 0);
81: 
82:     // Expert counts
83:     constexpr int kNumMaxWarpGroups = 32;
84:     __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];
85: 
86:     // Sending phase
87:     if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
88:         goto LOW_LATENCY_DISPATCH_RECV;
89: 
90:     // There are 2 kinds of warps in this part:
91:     // 1. The first-kind warps for FP8 cast and sending top-k tokens
92:     // 2. The last warp for reading `topk_idx` and count for per-expert information
93:     if (warp_id < num_warps - 1) {
94:         constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(nv_bfloat16);
95:         EP_STATIC_ASSERT(kHidden % (32 * kNumElemsPerRead) == 0, "Invalid hidden");
96:         EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
97:         const auto num_threads = (num_warps - 1) * 32;
98:         const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
99: 
100:         for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
101:             const auto x_int4 = static_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
102:             const auto rdma_x_src_idx = reinterpret_cast<int*>(static_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg);
103:             const auto rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
104:             const auto rdma_x_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);
105: 
106:             // Overlap top-k index read and source token index writes
107:             auto dst_expert_idx = warp_id < num_topk ? static_cast<int>(__ldg(topk_idx + token_idx * num_topk + warp_id)) : -1;
108:             thread_id == 0 ? (*rdma_x_src_idx = token_idx) : 0;
109: 
110:             // FP8 cast
111:             EP_STATIC_ASSERT(hidden_bf16_int4 % 32 == 0, "Must use the full warp to reduce");
112:             #pragma unroll
113:             for (int i = thread_id; i < hidden_bf16_int4; i += num_threads) {
114:                 // Read
115:                 auto int4_value = __ldg(x_int4 + i);
116: 
117:                 if constexpr (kUseFP8) {
118:                     // Calculate local amax
119:                     auto bf16_values = reinterpret_cast<nv_bfloat16*>(&int4_value);
120:                     float fp32_values[kNumElemsPerRead];
121:                     float amax = kFP8Margin, scale, scale_inv;
122:                     #pragma unroll
123:                     for (int j = 0; j < kNumElemsPerRead; ++ j) {
124:                         fp32_values[j] = static_cast<float>(bf16_values[j]);
125:                         amax = fmaxf(amax, fabsf(fp32_values[j]));
126:                     }
127: 
128:                     // Reduce amax and scale
129:                     EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");
130:                     amax = warp_reduce_max<16>(amax);
131:                     calculate_fp8_scales(amax, scale, scale_inv, round_scale);
132:                     if (lane_id == 0 or lane_id == 16)
133:                         rdma_x_scales[i * kNumElemsPerRead / 128] = scale_inv;
134: 
135:                     // Cast into send buffer
136:                     vec_t int2_value;
137:                     auto fp8x2_values = reinterpret_cast<__nv_fp8x2_storage_t*>(&int2_value);
138:                     #pragma unroll
139:                     for (int j = 0; j < kNumElemsPerRead; j += 2) {
140:                         float2 fp32x2 = {fp32_values[j] * scale, fp32_values[j + 1] * scale};
141:                         fp8x2_values[j / 2] = __nv_cvt_float2_to_fp8x2(fp32x2, __NV_SATFINITE, __NV_E4M3);
142:                     }
143:                     rdma_x_vec[i] = int2_value;
144:                 } else {
145:                     // Reinterpret-cast is for C++14 compatibility
146:                     rdma_x_vec[i] = *reinterpret_cast<vec_t*>(&int4_value);
147:                 }
148:             }
149:             asm volatile("bar.sync 1, %0;" :: "r"(num_threads));
150: 
151:             // Issue IBGDA sends
152:             if (dst_expert_idx >= 0) {
153:                 int slot_idx = lane_id == 0 ? atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1) : 0;
154:                 slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);
155:                 const auto dst_rank = dst_expert_idx / num_local_experts;
156:                 const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;
157:                 const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
158:                 const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) +
159:                                      dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
160:                                      rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
161:                                      slot_idx * num_bytes_per_msg;
162:                 const auto dst_p2p_ptr = nvshmemi_get_p2p_ptr(dst_ptr, rank, dst_rank);
163:                 if (dst_p2p_ptr == 0) {
164:                     nvshmemi_ibgda_put_nbi_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rank, dst_expert_local_idx, lane_id, slot_idx);
165:                 } else {
166:                     // NOTES: only 2 load iterations for 7K hidden with 8 unrolls
167:                     const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
168:                     const auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
169:                     UNROLLED_WARP_COPY(8, lane_id, num_int4_per_msg, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
170:                 }
171: 
172:                 // Increase counter after finishing
173:                 __syncwarp();
174:                 lane_id == 0 ? atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx, 1) : 0;
175:             }
176:         }
177:     } else if (warp_id == num_warps - 1) {
178:         EP_DEVICE_ASSERT(num_sms > 1);
179:         if (sm_id == 0) {
180:             // The first SM is also responsible for checking QPs
181:             EP_DEVICE_ASSERT(ibgda_get_state()->num_rc_per_pe >= num_local_experts);
182: 
183:             // The first SM is also responsible for cleaning the next buffer
184:             #pragma unroll
185:             for (int i = lane_id; i < num_next_clean_int; i += 32)
186:                 next_clean[i] = 0;
187: 
188:             // Notify before executing `int_p`
189:             __syncwarp();
190:             #pragma unroll
191:             for (int i = lane_id; i < num_experts; i += 32)
192:                 atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG);
193:         }
194: 
195:         // This SM should be responsible for some destination experts, read `topk_idx` for them
196:         int expert_count[kNumMaxWarpGroups] = {0};
197:         const auto expert_begin_idx = sm_id * num_warp_groups;
198:         const auto expert_end_idx = min(expert_begin_idx + num_warp_groups, num_experts);
199: 
200:         // Per lane count
201:         #pragma unroll 8
202:         for (int i = lane_id; i < num_tokens * num_topk; i += 32) {
203:             auto idx = static_cast<int>(__ldg(topk_idx + i));
204:             if (idx >= expert_begin_idx and idx < expert_end_idx)
205:                 expert_count[idx - expert_begin_idx] ++;
206:         }
207: 
208:         // Warp reduce
209:         #pragma unroll
210:         for (int i = expert_begin_idx; i < expert_end_idx; ++ i) {
211:             auto sum = warp_reduce_sum(expert_count[i - expert_begin_idx]);
212:             if (lane_id == 0) {
213:                 shared_num_tokens_sent_per_expert[i - expert_begin_idx] = sum;
214:                 atomic_add_release_global(atomic_finish_counter_per_expert + i, FINISHED_SUM_TAG - sum);
215:             }
216:         }
217:     }
218:     __syncthreads();
219: 
220:     // Issue count sends
221:     if (responsible_expert_idx < num_experts and sub_warp_id == 0 and lane_id == 0) {
222:         const auto dst_rank = responsible_expert_idx / num_local_experts;
223:         const auto dst_expert_local_idx = responsible_expert_idx % num_local_experts;
224:         const auto num_tokens_sent = shared_num_tokens_sent_per_expert[responsible_expert_idx - sm_id * num_warp_groups];
225: 
226:         // Wait local sends issued and send expert counts
227:         while (ld_acquire_global(atomic_finish_counter_per_expert + responsible_expert_idx) != FINISHED_SUM_TAG * 2);
228:         auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank);
229:         auto dst_p2p_ptr = nvshmemi_get_p2p_ptr(dst_ptr, rank, dst_rank);
230:         if (dst_p2p_ptr == 0) {
231:             nvshmemi_ibgda_amo_nonfetch_add(reinterpret_cast<int*>(dst_ptr), -num_tokens_sent - 1, dst_rank, dst_expert_local_idx);
232:         } else {
233:             st_release_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), -num_tokens_sent - 1);
234:         }
235: 
236:         // Clean workspace for next use
237:         atomic_counter_per_expert[responsible_expert_idx] = 0;
238:         atomic_finish_counter_per_expert[responsible_expert_idx] = 0;
239: 
240:         // Clean `packed_recv_count`
241:         if (dst_rank == 0)
242:             packed_recv_count[dst_expert_local_idx] = 0;
243:     }
244:     __syncwarp();
245: 
246:     // Receiving phase
247:     LOW_LATENCY_DISPATCH_RECV:
248:     if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
249:         return;
250: 
251:     // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
252:     if (phases & LOW_LATENCY_SEND_PHASE)
253:         cg::this_grid().sync();
254: 
255:     // Receiving and packing
256:     if (responsible_expert_idx < num_experts) {
257:         const auto src_rank = responsible_expert_idx / num_local_experts;
258:         const auto local_expert_idx = responsible_expert_idx % num_local_experts;
259:         const auto rdma_recv_x_uint8 = static_cast<uint8_t*>(rdma_recv_x) +
260:                 local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg +
261:                 src_rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg;
262:         const auto recv_x_int4 = static_cast<int4*>(packed_recv_x) +
263:                 local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
264:         const auto recv_src_info = packed_recv_src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
265:         const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;
266:         const auto num_aligned_scales = align<int>(num_scales, sizeof(float) / sizeof(scale_t));
267:         const auto recv_x_scales = static_cast<scale_t*>(packed_recv_x_scales) + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_aligned_scales;
268: 
269:         // Shared between sub-warps in warp groups
270:         __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];
271: 
272:         // Wait tokens to arrive
273:         // NOTES: using sub-warp 1 to overlap with sub-warp 0
274:         int num_recv_tokens, recv_token_begin_idx;
275:         EP_DEVICE_ASSERT(num_warps_per_group > 1 and num_warp_groups < 15);
276:         if (sub_warp_id == 1 and lane_id == 0) {
277:             auto start_time = clock64();
278:             while ((num_recv_tokens = ld_acquire_sys_global(rdma_recv_count + local_expert_idx * num_ranks + src_rank)) == 0);
279:             auto wait_recv_cost = clock64() - start_time;
280:             num_recv_tokens = -num_recv_tokens - 1;
281:             recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
282:             shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
283:             shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
284:             recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
285: 
286:             // Add stats for diagnosis
287:             if (cumulative_local_expert_recv_stats != nullptr)
288:                 atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx, num_recv_tokens);
289:             if (dispatch_wait_recv_cost_stats != nullptr)
290:                 atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank), wait_recv_cost);
291:         }
292:         asm volatile("bar.sync %0, %1;" :: "r"(warp_group_id + 2), "r"(num_warps_per_group * 32));
293:         num_recv_tokens = shared_num_recv_tokens[warp_group_id];
294:         recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];
295: 
296:         // Copy tokens
297:         EP_DEVICE_ASSERT(num_scales <= 64);
298:         for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
299:             // Copy source info
300:             const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg);
301:             if (lane_id == 0)
302:                 recv_src_info[recv_token_begin_idx + i] = ld_nc_global(src_src_idx);
303:             __syncwarp();
304: 
305:             // Copy data
306:             // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
307:             const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
308:             const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
309:             UNROLLED_WARP_COPY(7, lane_id, hidden_int4, dst_data, src_data, ld_nc_global, st_na_global);
310: 
311:             // Copy scales
312:             if constexpr (kUseFP8) {
313:                 // Equivalent CuTe layout:
314:                 //   (num_tokens, (num_packed, num_elems_per_pack)):(num_elems_per_pack, (num_tokens * num_elems_per_pack, 1))
315:                 const auto src_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
316:                 const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
317:                 const auto token_idx = recv_token_begin_idx + i;
318:                 const auto token_stride = num_elems_per_pack;
319:                 const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;
320:                 if (lane_id < num_scales) {
321:                     const auto pack_idx = lane_id / num_elems_per_pack;
322:                     const auto elem_idx = lane_id % num_elems_per_pack;
323:                     auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
324:                     recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
325:                 }
326:                 if (lane_id + 32 < num_scales) {
327:                     const auto pack_idx = (lane_id + 32) / num_elems_per_pack;
328:                     const auto elem_idx = (lane_id + 32) % num_elems_per_pack;
329:                     auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + 32));
330:                     recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
331:                 }
332:             }
333:         }
334:     }
335: }
336: 
337: void dispatch(void* packed_recv_x, void* packed_recv_x_scales,
338:               int* packed_recv_src_info, int64_t* packed_recv_layout_range,
339:               int* packed_recv_count,
340:               int* cumulative_local_expert_recv_stats,
