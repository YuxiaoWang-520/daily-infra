// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/layout/ep/token.cuh:10-145)
10: struct TokenLayout {
11:     int num_hidden_bytes, num_sf_bytes;
12:     // NOTES: the top-k index is always 32-bit
13:     bool with_metadata;
14:     int num_topk, num_metadata_bytes;
15:     void* base;
16: 
17:     __forceinline__ __device__ __host__
18:     TokenLayout(const int& num_hidden_bytes, const int& num_sf_bytes,
19:                 const int& num_topk, const bool& with_metadata, void* base = nullptr) :
20:         num_hidden_bytes(num_hidden_bytes),
21:         num_sf_bytes(num_sf_bytes),
22:         // Metadata includes: top-k indices, weight and source rank/token index
23:         with_metadata(with_metadata),
24:         num_topk(num_topk),
25:         num_metadata_bytes(num_topk * (sizeof(int) + sizeof(float)) +
26:                            (with_metadata ? (1 + num_topk) * sizeof(int) : 0)),
27:         base(base) {
28:         EP_STATIC_ASSERT(sizeof(int) == sizeof(float), "Invalid size assumption");
29:         EP_UNIFIED_ASSERT(num_hidden_bytes % kNumTMAAlignmentBytes == 0);
30:     }
31: 
32:     template <bool kWithMBarrier, typename dtype_t = int>
33:     __forceinline__ __device__ __host__ dtype_t get_num_bytes() const {
34:         const auto num_data_bytes = math::align<int>(
35:             math::align(num_hidden_bytes, kNumTMAAlignmentBytes) +
36:             math::align(num_sf_bytes, kNumTMAAlignmentBytes) +
37:             math::align(num_metadata_bytes, kNumTMAAlignmentBytes), kNumRDMAAlignmentBytes);
38:         const auto num_bytes =
39:             num_data_bytes + math::align<int>(kWithMBarrier ? sizeof(ptx::mbarrier) : 0, kNumTMAAlignmentBytes);
40:         return static_cast<dtype_t>(num_bytes);
41:     }
42: 
43:     __forceinline__ __device__ __host__ void* get_base_ptr() const {
44:         return base;
45:     }
46: 
47:     __forceinline__ __device__ __host__ void set_base_ptr(void* ptr) {
48:         base = ptr;
49:     }
50: 
51:     __forceinline__ __device__ __host__ void* get_hidden_ptr() const {
52:         return get_base_ptr();
53:     }
54: 
55:     __forceinline__ __device__ __host__ sf_pack_t* get_sf_ptr() const {
56:         return math::advance_ptr<sf_pack_t>(base, math::align(num_hidden_bytes, kNumTMAAlignmentBytes));
57:     }
58: 
59:     __forceinline__ __device__ __host__ int* get_metadata_ptr() const {
60:         return math::advance_ptr<int>(get_sf_ptr(), math::align(num_sf_bytes, kNumTMAAlignmentBytes));
61:     }
62: 
63:     __forceinline__ __device__ __host__ int* get_topk_idx_ptr() const {
64:         return get_metadata_ptr();
65:     }
66: 
67:     __forceinline__ __device__ __host__ float* get_topk_weights_ptr() const {
68:         return math::advance_ptr<float>(get_metadata_ptr(), num_topk * sizeof(int));
69:     }
70: 
71:     __forceinline__ __device__ __host__ int* get_src_token_global_idx_ptr() const {
72:         return math::advance_ptr<int>(get_topk_weights_ptr(), num_topk * sizeof(float));
73:     }
74: 
75:     __forceinline__ __device__ __host__ int* get_linked_list_idx_ptr() const {
76:         return get_src_token_global_idx_ptr() + 1;
77:     }
78: 
79:     __forceinline__ __device__ ptx::mbarrier* get_mbarrier_ptr() const {
80:         return math::advance_ptr<ptx::mbarrier>(base, get_num_bytes<false>());
81:     }
82: };
83: 
84: template <bool kWithMBarrier>
85: struct BufferLayout {
86:     TokenLayout token_layout;
87:     int num_ranks;
88:     int num_max_tokens_per_rank;
89: 
90:     void* base;
91: 
92:     __forceinline__ __device__ __host__
93:     BufferLayout(const TokenLayout& token_layout,
94:                  const int& num_ranks,
95:                  const int& max_num_tokens_per_rank,
96:                  void* base = nullptr) :
97:         token_layout(token_layout),
98:         num_ranks(num_ranks), num_max_tokens_per_rank(max_num_tokens_per_rank),
99:         base(base) {}
100: 
101:     __forceinline__ __device__ __host__
102:     int64_t get_num_bytes_per_token() const {
103:         return token_layout.get_num_bytes<kWithMBarrier, int64_t>();
104:     }
105: 
106:     __forceinline__ __device__ __host__
107:     int64_t get_num_bytes_per_rank() const {
108:         return num_max_tokens_per_rank * get_num_bytes_per_token();
109:     }
110: 
111:     __forceinline__ __device__ __host__
112:     int64_t get_num_bytes() const {
113:         return get_num_bytes_per_rank() * num_ranks;
114:     }
115: 
116:     __forceinline__ __device__ __host__
117:     void* get_buffer_end_ptr() const {
118:         return math::advance_ptr(base, get_num_bytes());
119:     }
120: 
121:     __forceinline__ __device__ __host__
122:     BufferLayout get_rank_buffer(const int& rank_idx) const {
123:         return BufferLayout(token_layout,
124:                             1, num_max_tokens_per_rank,
125:                             static_cast<int8_t*>(base) + get_num_bytes_per_rank() * rank_idx);
126:     }
127: 
128:     template <int kNumTokensPerChannel>
129:     __forceinline__ __device__ __host__
130:     BufferLayout get_channel_buffer(const int& channel_idx) const {
131:         EP_UNIFIED_ASSERT(num_max_tokens_per_rank % kNumTokensPerChannel == 0);
132:         return BufferLayout(token_layout,
133:                             // Do not use `num_max_tokens_per_rank / kNumTokensPerChannel` as the false stride
134:                             num_ranks, num_max_tokens_per_rank,
135:                             static_cast<int8_t*>(base) + get_num_bytes_per_token() * kNumTokensPerChannel * channel_idx);
136:     }
137: 
138:     __forceinline__ __device__ __host__
139:     TokenLayout get_token_buffer(const int& token_idx, const bool& global = false) const {
140:         EP_UNIFIED_ASSERT(num_ranks == 1 or global);
141:         return TokenLayout(token_layout.num_hidden_bytes, token_layout.num_sf_bytes, token_layout.num_topk, token_layout.with_metadata,
142:                            static_cast<int8_t*>(base) + token_layout.get_num_bytes<kWithMBarrier, int64_t>() * token_idx);
143:     }
144: };
145: 
