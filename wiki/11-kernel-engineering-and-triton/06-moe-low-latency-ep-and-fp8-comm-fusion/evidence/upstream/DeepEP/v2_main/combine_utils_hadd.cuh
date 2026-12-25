// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/impls/ep/combine_utils.cuh:50-176)
50: template <int kHiddenVec, int kUnrollFactor, int kNumExpectedTopk, bool kOutputFP32, int kNumValidTopk,
51:           typename vec_t, typename get_src_buffer_ptr_func_t, typename wait_buffer_func_t>
52: __device__ __forceinline__
53: void combine_reduce(const int& lane_idx, int (&topk_slot_idx)[kNumValidTopk],
54:                     vec_t* dst_buffer_ptr,
55:                     const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func,
56:                     const wait_buffer_func_t& wait_buffer_func,
57:                     vec_t* bias_0 = nullptr, vec_t* bias_1 = nullptr) {
58:     constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(nv_bfloat16);
59:     EP_STATIC_ASSERT(kNumElemsPerVec % 2 == 0, "Invalid number of elements");
60:     EP_STATIC_ASSERT(kHiddenVec % (kUnrollFactor * 32) == 0, "Invalid unrolling");
61: 
62:     // We use BF16 add as much as possible, as casting is slow
63:     const bool enable_hadd_bypass =
64:         not kOutputFP32 and
65:         (bias_0 == nullptr and bias_1 == nullptr) and
66:         (kNumValidTopk <= 2 or topk_slot_idx[2] < 0);
67:     EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");
68: 
69:     if (enable_hadd_bypass) {
70:         #pragma unroll 1
71:         for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
72:             // Read values 0
73:             const auto slot_0 = topk_slot_idx[0];
74:             const auto src_base_ptr_0 = get_src_buffer_ptr_func(slot_0);
75:             vec_t values_0[kUnrollFactor] = {};
76:             #pragma unroll
77:             for (int j = 0; j < kUnrollFactor; ++ j) {
78:                 values_0[j] = ptx::ldg_with_ge_pred(
79:                     src_base_ptr_0 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_0, 0);
80:             }
81: 
82:             // Read values 1
83:             vec_t values_1[kUnrollFactor] = {};
84:             const auto slot_1 = kNumValidTopk == 1 ? -1 : topk_slot_idx[1];
85:             const auto src_base_ptr_1 = get_src_buffer_ptr_func(slot_1);
86:             #pragma unroll
87:             for (int j = 0; j < kUnrollFactor; ++ j) {
88:                 values_1[j] = ptx::ldg_with_ge_pred(
89:                     src_base_ptr_1 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_1, 0);
90:             }
91: 
92:             // Wait buffer releases for the first write
93:             if (i == 0)
94:                 wait_buffer_func();
95: 
96:             // Reduce into shared memory
97:             const auto bf162_view_0 = reinterpret_cast<nv_bfloat162*>(values_0);
98:             const auto bf162_view_1 = reinterpret_cast<nv_bfloat162*>(values_1);
99:             #pragma unroll
100:             for (int j = 0; j < kUnrollFactor; ++ j) {
101:                 #pragma unroll
102:                 for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
103:                     bf162_view_0[j * (kNumElemsPerVec / 2) + l] += bf162_view_1[j * (kNumElemsPerVec / 2) + l];
104:                 dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = values_0[j];
105:             }
106:         }
107:     } else {
108:         #pragma unroll 1
109:         for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
110:             // Add bias
111:             alignas(vec_t) float2 reduced[kUnrollFactor * kNumElemsPerVec / 2] = {};
112:             const auto add_bias = [&](const vec_t* base_ptr) {
113:                 // Read
114:                 vec_t values[kUnrollFactor];
115:                 #pragma unroll
116:                 for (int j = 0; j < kUnrollFactor; ++ j)
117:                     values[j] = ptx::ldg(base_ptr + i * (kUnrollFactor * 32) + j * 32 + lane_idx);
118: 
119:                 // Reduce
120:                 const auto bf162_view = reinterpret_cast<nv_bfloat162*>(values);
121:                 #pragma unroll
122:                 for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
123:                     ptx::accumulate(reduced[j], bf162_view[j]);
124:             };
125:             bias_0 != nullptr ? add_bias(bias_0) : void();
126:             bias_1 != nullptr ? add_bias(bias_1) : void();
127: 
128:             #pragma unroll
129:             for (int k = 0; k < kNumValidTopk; ++ k) {
130:                 // We have a limitation on `k` to reduce the branch instruction count
131:                 if (k >= kNumExpectedTopk and topk_slot_idx[k] < 0)
132:                     break;
133: 
134:                 // Read values
135:                 const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[k]);
136:                 vec_t values[kUnrollFactor] = {};
137:                 #pragma unroll
138:                 for (int j = 0; j < kUnrollFactor; ++ j) {
139:                     values[j] = ptx::ldg_with_ge_pred(
140:                         src_base_ptr + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), topk_slot_idx[k], 0);
141:                 }
142: 
143:                 // Reduce
144:                 const auto bf162_view = reinterpret_cast<nv_bfloat162*>(values);
145:                 #pragma unroll
146:                 for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
147:                     ptx::accumulate(reduced[j], bf162_view[j]);
148:             }
149: 
150:             // Wait buffer releases for the first write
151:             if (i == 0)
152:                 wait_buffer_func();
153: 
154:             // Store FP32 accumulators directly, or round to BF16
155:             #pragma unroll
156:             for (int j = 0; j < kUnrollFactor; ++ j) {
157:                 const auto dst_idx = i * (kUnrollFactor * 32) + j * 32 + lane_idx;
158:                 if constexpr (kOutputFP32) {
159:                     constexpr int kNumVecs = sizeof(float) / sizeof(nv_bfloat16);
160:                     const auto values = reinterpret_cast<const vec_t*>(reduced + j * (kNumElemsPerVec / 2));
161:                     const auto dst = dst_buffer_ptr + dst_idx * kNumVecs;
162:                     #pragma unroll
163:                     for (int k = 0; k < kNumVecs; ++ k)
164:                         dst[k] = values[k];
165:                 } else {
166:                     vec_t casted_value;
167:                     auto bf162_view = reinterpret_cast<nv_bfloat162*>(&casted_value);
168:                     #pragma unroll
169:                     for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
170:                         bf162_view[l] = __float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
171:                     dst_buffer_ptr[dst_idx] = casted_value;
172:                 }
173:             }
174:         }
175:     }
176: }
