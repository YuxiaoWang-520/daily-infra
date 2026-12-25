// Source: deepseek-ai/DeepEP @ 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (tag v1.2.1, csrc/kernels/ibgda_device.cuh:147-170)
147: void ibgda_submit_requests(nvshmemi_ibgda_device_qp_t *qp, uint64_t base_wqe_idx,
148:                            uint32_t num_wqes, int message_idx = 0) {
149:     auto state = ibgda_get_state();
150:     nvshmemi_ibgda_device_qp_management_t *mvars = &qp->mvars;
151:     uint64_t new_wqe_idx = base_wqe_idx + num_wqes;
152: 
153:     // WQE writes must be finished first
154:     __threadfence();
155: 
156:     unsigned long long int *ready_idx =
157:         (unsigned long long int *)(state->use_async_postsend ? qp->tx_wq.prod_idx
158:                                                              : &mvars->tx_wq.ready_head);
159: 
160:     // Wait for prior WQE slots to be filled first
161:     while (atomicCAS(ready_idx, base_wqe_idx, new_wqe_idx) != base_wqe_idx);
162: 
163:     // Always post, not in batch
164:     if (!state->use_async_postsend) {
165:         constexpr int kNumRequestInBatch = 4;
166:         if (kAlwaysDoPostSend or (message_idx + 1) % kNumRequestInBatch == 0)
167:             ibgda_post_send(qp, new_wqe_idx);
168:     }
169: }
170: 
