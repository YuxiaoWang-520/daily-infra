// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/layout/ep/workspace.cuh:10-118)
10: struct alignas(kNumRDMAAlignmentBytes) EPSignals {
11:     static constexpr int kNumMaxExperts = 2048;
12:     static constexpr int kNumMaxExpertsPerRank = 512;
13:     static constexpr int kNumMaxChannels = 1280;
14: 
15:     BarrierSignals barrier_signals;
16:     int64_t notify_reduction[kNumMaxRanks + kNumMaxExperts];
17:     int64_t scaleup_rank_expert_count[2][kNumMaxRanks + kNumMaxExperts];
18:     int scaleup_atomic_sender_count[kNumMaxRanks];
19:     int scaleout_rank_expert_count[2][kNumMaxRanks + kNumMaxExperts];
20:     int64_t scaleout_channel_signaled_tail[kNumMaxChannels][kNumMaxRanks];
21:     int channel_scaleup_tail[kNumMaxChannels][kNumMaxRanks];
22:     int lb_chunk_idx_counter;
23:     LBPrepareSignals lb_prepare_signals;
24: };
25: EP_STATIC_ASSERT(sizeof(EPSignals) <= kNumMaxSignalBytes, "Too many signals");
26: 
27: struct EPWorkspaceLayout {
28:     EPSignals& signals;
29: 
30:     int num_ranks;
31:     int num_scaleout_ranks, num_scaleup_ranks;
32:     int num_experts, num_experts_per_rank;
33: 
34:     __forceinline__ __device__ __host__
35:     EPWorkspaceLayout(void* base,
36:                       const int& num_scaleout_ranks,
37:                       const int& num_scaleup_ranks,
38:                       const int& num_experts):
39:         signals(*static_cast<EPSignals*>(base)),
40:         num_ranks(num_scaleout_ranks * num_scaleup_ranks),
41:         num_scaleout_ranks(num_scaleout_ranks),
42:         num_scaleup_ranks(num_scaleup_ranks),
43:         num_experts(num_experts),
44:         num_experts_per_rank(num_experts / num_ranks) {
45:         EP_UNIFIED_ASSERT(num_experts % num_ranks == 0);
46:         EP_UNIFIED_ASSERT(num_ranks <= kNumMaxRanks);
47:         EP_UNIFIED_ASSERT(num_experts <= EPSignals::kNumMaxExperts);
48:         EP_UNIFIED_ASSERT(num_experts_per_rank <= EPSignals::kNumMaxExpertsPerRank);
49:     }
50: 
51:     __forceinline__ __device__ __host__ static constexpr int64_t get_num_bytes() {
52:         return sizeof(EPSignals);
53:     }
54: 
55:     __forceinline__ __device__ __host__ BarrierSignals& get_barrier_signals() const {
56:         return signals.barrier_signals;
57:     }
58: 
59:     __forceinline__ __device__ __host__ int64_t* get_notify_reduction_workspace_ptr() const {
60:         return signals.notify_reduction;
61:     }
62: 
63:     template <bool kIsSendBuffer>
64:     __forceinline__ __device__ __host__ int64_t* get_scaleup_rank_expert_count_ptr() const {
65:         return signals.scaleup_rank_expert_count[not kIsSendBuffer];
66:     }
67: 
68:     template <bool kIsSendBuffer>
69:     __forceinline__ __device__ __host__ int64_t* get_scaleup_rank_count_ptr() const {
70:         return get_scaleup_rank_expert_count_ptr<kIsSendBuffer>();
71:     }
72: 
73:     template <bool kIsSendBuffer>
74:     __forceinline__ __device__ __host__ int64_t* get_scaleup_expert_count_ptr() const {
75:         return get_scaleup_rank_expert_count_ptr<kIsSendBuffer>() + num_scaleup_ranks;
76:     }
77: 
78:     __forceinline__ __device__ __host__ int* get_scaleup_atomic_sender_counter() const {
79:         return signals.scaleup_atomic_sender_count;
80:     }
81: 
82:     template <bool kIsSendBuffer>
83:     __forceinline__ __device__ __host__ int* get_scaleout_rank_expert_count_ptr() const {
84:         return signals.scaleout_rank_expert_count[not kIsSendBuffer];
85:     }
86: 
87:     template <bool kIsSendBuffer>
88:     __forceinline__ __device__ __host__ int* get_scaleout_rank_count_ptr(
89:         const int& scaleout_rank_idx = 0, const int& scaleup_rank_idx = 0) const {
90:         return get_scaleout_rank_expert_count_ptr<kIsSendBuffer>() +
91:                scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx;
92:     }
93: 
94:     template <bool kIsSendBuffer>
95:     __forceinline__ __device__ __host__ int* get_scaleout_expert_count_ptr(
96:         const int& scaleout_rank_idx = 0, const int& expert_idx = 0) const {
97:         return get_scaleout_rank_expert_count_ptr<kIsSendBuffer>() + num_ranks +
98:                scaleout_rank_idx * num_scaleup_ranks * num_experts_per_rank + expert_idx;
99:     }
100: 
101:     __forceinline__ __device__ __host__ int64_t* get_scaleout_channel_signaled_tail_ptr(
102:         const int& channel_idx, const int& scaleout_rank_idx) const {
103:         // Pack densely by runtime rank count; sparse `kNumMaxRanks` strides degrade responder NIC atomic throughput.
104:         return &signals.scaleout_channel_signaled_tail[0][0] +
105:                (channel_idx * num_scaleout_ranks + scaleout_rank_idx);
106:     }
107: 
108:     __forceinline__ __device__ __host__ int* get_channel_scaleup_tail_ptr(
109:         const int& channel_idx, const int& scaleup_rank_idx) const {
110:         return &signals.channel_scaleup_tail[0][0] +
111:                (channel_idx * num_scaleup_ranks + scaleup_rank_idx);
112:     }
113: 
114:     __forceinline__ __device__ __host__ int* get_lb_chunk_idx_counter_ptr() const {
115:         return &signals.lb_chunk_idx_counter;
116:     }
117: };
118: 
