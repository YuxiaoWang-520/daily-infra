// Source: deepseek-ai/DeepEP @ 009ee50ae7f076c2e73a15318a4429a442971c5f (deep_ep/include/deep_ep/common/compiled.cuh:50-85)
50: 
51: template <int kNumBits> struct int_with_bits;
52: template <> struct int_with_bits<8>  { using type = int8_t;  };
53: template <> struct int_with_bits<16> { using type = int16_t; };
54: template <> struct int_with_bits<32> { using type = int32_t; };
55: template <> struct int_with_bits<64> { using type = int64_t; };
56: 
57: using topk_idx_t = int_with_bits<EP_NUM_TOPK_IDX_BITS>::type;
58: 
59: union sf_pack_t {
60:     float fp32;
61:     int ue8m0x4;
62: };
63: 
64: constexpr int kNumAlignedSFPacks = 16 / sizeof(sf_pack_t);
65: 
66: // Alignment requirements
67: constexpr int kNumTMAAlignmentBytes = 32;
68: constexpr int kNumRDMAAlignmentBytes = 64;
69: constexpr int kNumAllocationAlignmentBytes = 2 * 1024 * 1024;
70: static_assert(kNumRDMAAlignmentBytes % kNumTMAAlignmentBytes == 0);
71: static_assert(kNumAllocationAlignmentBytes % kNumRDMAAlignmentBytes == 0);
72: 
73: // Communication limits
74: constexpr int kNumMaxRanks = 1024;
75: constexpr int kNumMaxRDMARanks = kNumMaxRanks;
76: constexpr int kNumMaxNVLRanks = kNumMaxRanks;
77: constexpr int kNumMaxScaleoutRanks = kNumMaxRanks;
78: constexpr int kNumMaxScaleupRanks = kNumMaxRanks;
79: constexpr int kNumMaxContexts = 8;
80: constexpr int kNumMaxQPs = 1024;
81: constexpr int kFlushAllAllocatedQPs = -1;
82: constexpr int kDefaultQPDepth = 1024;
83: constexpr int kNumMaxSignalBytes = 32 * 1024 * 1024;
84: 
85: } // namespace deep_ep
