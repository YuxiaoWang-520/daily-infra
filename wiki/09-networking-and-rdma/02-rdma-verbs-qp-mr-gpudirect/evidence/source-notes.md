# NCCL 上游源码核验笔记（`v2.32.7-1` / `351f33fd`）

- 仓库：`https://github.com/NVIDIA/nccl.git`
- 核验分支：`origin/master`（对应发布标签 `v2.32.7-1`，提交信息 `Merge v2.32.7-1 release into master`，提交时间 `2026-11-23 16:38:49 -0800`）
- 完整 Commit SHA：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
- 本地缓存抓取时间：`2026-12-02T15:23:12+08:00`
- 源码许可证：Apache-2.0（部分文件保留原始 BSD 许可，见 [LICENSE.txt](upstream/nccl/LICENSE.txt)）
- 核验时间：`2026-12-02T16:28:00+08:00`

## 1. PD、CQ 与 RC QP 的创建和状态机（`connect.cc` + `ibvcore.h`）

1. **PD 与 CQ 生命周期**：`ncclIbInitCommDevBase`（`src/transport/net_ib/connect.cc:113-131`）在每个物理 IB/RoCE 设备上以引用计数 `ibDev->pdRefs` 共享同一个 `ibv_pd`（首次调用 `wrap_ibv_alloc_pd` 分配，全部通信器释放后再 `wrap_ibv_dealloc_pd`），并为每个 `ncclIbNetCommDevBase` 分配独立的 `ibv_cq`（`wrap_ibv_create_cq`）。
2. **传输类型与队列上限**：`ncclIbSenderQpsCreate`（`connect.cc:725-785`）显式设置 `qpCreateAttrs.type = IBV_QPT_RC`（可靠连接），发送侧 `maxRecvWorkRequest = 0`、`maxSendWorkRequest = 2 * NET_IB_MAX_REQUESTS`（最多两个 WR：`RDMA_WRITE` 加 `RDMA_WRITE_WITH_IMM`）。`ncclIbQpCreate`（`connect.cc:458-477`）调用 `wrap_ibv_create_qp` 创建处于 `RESET` 状态的 QP，并在启用 `NCCL_IB_USE_INLINE` 时设置 `max_inline_data = sizeof(struct ncclIbSendFifo)`。
3. **标准四态迁移（`RESET → INIT → RTR → RTS`）**：
   - `ncclIbQpInit`（`connect.cc:416-426`）：将 QP 置为 `IBV_QPS_INIT`，配置 `pkey_index`、`port_num` 与 `qp_access_flags`（发送侧为 `IBV_ACCESS_REMOTE_WRITE`，用于接收对端写回的 CTS FIFO）。
   - `ncclIbQpRtr`（`connect.cc:479-534`）：交换带外元数据后将 QP 置为 `IBV_QPS_RTR`，填写 `path_mtu`、`dest_qp_num`、`rq_psn = 0`、`max_dest_rd_atomic = 1`、`min_rnr_timer = 12`。若 `linkLayer == IBV_LINK_LAYER_ETHERNET`（RoCEv2），强制 `ah_attr.is_global = 1` 并填充 `dgid`、`sgid_index`、`hop_limit = 255`、`traffic_class = tc`；原生 IB 同子网则使用 `dlid`（跨子网再开启 GRH 与 FLID）。
   - `ncclIbQpRts`（`connect.cc:536-552`）：置为 `IBV_QPS_RTS`，配置 `timeout`、`retry_cnt`、`rnr_retry = 7`（硬件规范中的无限 RNR 重试）、`max_rd_atomic = 1`、`sq_psn = 0`。
4. **多 QP 配置与分片策略**：
   - `NCCL_IB_QPS_PER_CONNECTION` 定义在 `connect.cc:106-109`，默认值 `1`，合法范围 `[1, 128]`。
   - `NCCL_IB_SPLIT_DATA_ON_QPS` 定义在 `common.cc:23`，在 `v2.32.7-1` 中默认值为 `0`（历史旧版本曾默认为 `1`）。
   - `ncclIbCommBaseGetNqpsPerRequest`（`common.h:450-465`）与 `ncclIbCommBaseGetQpForRequest`（`common.h:475-486`）决定了两种多 QP 模式：
     - `splitDataOnQps == 0`：单条请求仅用 `nDataQps`（等于单侧最大虚拟合并 NIC 设备数，单 NIC 时为 `1`）个 QP，不同请求按 `(id * nQps + qpIndex) % nqps` 在全部 QP 间轮转（按消息级条带化，避免把小消息切碎增加 WQE 开销）；
     - `splitDataOnQps == 1`：单条请求在全部 `nqps` 个 QP 上并行分块发送，块大小在 `p2p.cc:186-192` 按设备权重和 `IB_WRITE_CHUNK_ALIGNMENT`（128 B）向上对齐。

## 2. MR 注册缓存、`dma-buf` 与 `nvidia-peermem`（`reg.cc` + `gdr.cc` + `init.cc` + `net.cc`）

1. **为什么必须做 MR 缓存**：注册 MR 需经过内核锁页（pinning）、构建 IOMMU／页表映射并通过固件命令写入 NIC 的 MTT／MPT 表，代价极高。NCCL 在每个物理设备上维护按虚拟地址排序的 `ncclIbMrCache`（`common.h:45-55`），由 `ncclIbDevs[dev].mutex` 保护。
2. **页对齐与区间命中**：`ncclIbRegMrDmaBufInternal2`（`reg.cc:10-68`）先将 `data` 向下对齐到 `sysconf(_SC_PAGESIZE)` 并计算页数 `pages`。若缓存槽位满足 `addr >= slot.addr` 且 `(addr - slot.addr) / pageSize + pages <= slot.pages`，仅递增 `slot.refs += 1` 并直接复用已有 `ibv_mr*`；仅在未命中时发起真实 Verbs 注册。注销时 `ncclIbDeregMrInternal`（`reg.cc:102-121`）仅在 `refs` 降为 `0` 时调用 `wrap_ibv_dereg_mr`。
3. **权限标志与 Relaxed Ordering**：注册标志为 `IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC`，在 `ncclIbRelaxedOrderingEnabled` 且未设置 `NCCL_NET_MR_FLAG_FORCE_SO` 时追加 `IBV_ACCESS_RELAXED_ORDERING`（`reg.cc:28-31`），此时非 `dma-buf` 路径切换为 `wrap_ibv_reg_mr_iova2`（IBVERBS 1.8 API，`reg.cc:41-46`）。
4. **`dma-buf` 与 `nvidia-peermem` 双路径探测与调用**：
   - `gdr.cc:14-43`：`ncclIbGdrSupport()` 检查 `/sys/kernel/mm/memory_peers/nv_mem/version`、`nv_mem_nc/version` 或 `/sys/module/nvidia_peermem/version`。
   - `gdr.cc:46-83`：`ncclIbDmaBufSupport()` 通过向内核发起一次 `fd = -1` 的哑调用 `wrap_direct_ibv_reg_dmabuf_mr` 探测内核是否支持 `dma-buf` MR（只要 `errno` 不是 `EOPNOTSUPP` 或 `EPROTONOSUPPORT` 即判定支持）。
   - `init.cc:711-718`：`ncclIbGetPhysProperties` 分别向 `props->ptrSupport` 置位 `NCCL_PTR_HOST`、`NCCL_PTR_CUDA`（`nvidia_peermem`）和 `NCCL_PTR_DMABUF`（`dma-buf`）。
   - `net.cc:1010-1029`：当 `type == NCCL_PTR_CUDA && resources->useDmaBuf` 时，NCCL 先调用 CUDA Driver API `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)` 获取 Linux `dma-buf` 文件描述符，再调用 `regMrDmaBuf`（落到 `reg.cc:32-39` 的 `wrap_ibv_reg_dmabuf_mr` 或 mlx5 DataDirect 扩展 `wrap_mlx5dv_reg_dmabuf_mr`），随后立即 `close(dmabuf_fd)`；否则回退到 `regMr`（`nvidia-peermem` 或主机内存）。

## 3. CTS 握手 + 零字节 Recv + `IBV_WR_RDMA_WRITE_WITH_IMM` 数据路径（`p2p.cc`）

1. **接收端预投递零字节 RQ WR 与 CTS 通知**：
   - `common.cc:88` 初始化静态接收请求 `ibRecvWorkRequest = {.wr_id = NCCL_IB_RECV_WR_ID_DUMMY, .next = NULL, .sg_list = NULL, .num_sge = 0}`——即 **0 字节、0 个 SGE 的 Recv WR**。
   - `ncclIbIrecv`（`p2p.cc:459-569`）向本次请求涉及的每个 QP 投递该零字节 Recv WR（或由 `prepostReceiveWorkRequests` 预投递），然后把接收端 GPU／主机缓冲区的 `(addr, rkeys[], nreqs, size, tag, idx)` 填入 `ncclIbSendFifo`，调用 `ncclIbPostFifo`（`p2p.cc:393-457`）。
   - `ncclIbPostFifo` 用一条单边 `IBV_WR_RDMA_WRITE`（通常带 `IBV_SEND_INLINE`）把 CTS 元数据直接写入发送端主机内存的 `ctsFifo[slot]`，并周期性附加 `IBV_SEND_SIGNALED` 以排空发送队列（源码注释还专门引用了 Unsignaled Completion 的经典 SQ 满溢陷阱）。
2. **发送端用户态轮询 CTS 并发起单边写带立即数**：
   - `ncclIbIsend`（`p2p.cc:275-391`）在用户态内存直接检查 `comm->ctsFifo[slot][0].idx == fifoHead + 1`（无系统调用、无中断），取回对端的 `addr` 与 `rkeys`，收集本地 `lkeys`，然后调用 `ncclIbMultiSend`（`p2p.cc:83-273`）。
   - `ncclIbMultiSend` 为每个子请求构造 `IBV_WR_RDMA_WRITE`，并把链上最后一个 WR（或在多收／开启 Adaptive Routing 且载荷大于 `ncclIbArThreshold` 时追加的尾 WR）设置为 `IBV_WR_RDMA_WRITE_WITH_IMM`（`p2p.cc:156-159`），将 `imm_data = htobe32(immData)`（`BY_INDEX` 模式携带消息字节数，`BY_ID` 模式携带请求 ID）与 `IBV_SEND_SIGNALED` 绑定后调用 `wrap_ibv_post_send`。
3. **完成轮询与 PCIe Flush**：
   - `ncclIbTest`（`p2p.cc:926-1003`）通过 `wrap_ibv_poll_cq(cq, 4, wcs, &wrDone)` 批量轮询 CQE；接收端收到 `IBV_WC_RECV_RDMA_WITH_IMM`（`p2p.cc:853-887`）后从 `be32toh(wc->imm_data)` 还原字节数或请求 ID。
   - 在 Ampere 及更早架构（`cudaCompCap < 90`）上，`ncclTopoNeedFlush`（`src/graph/paths.cc:585-610`）判定需要 `iflush`：`ncclIbIflush`（`p2p.cc:571-615`）发起一次小尺寸 `IBV_WR_RDMA_READ` 回读刚写入的 GPU 缓冲区首字节，利用 PCIe 读请求冲刷先前未落盘的 Posted Write，保证 GPU Kernel 读取到最新数据；Hopper（`cudaCompCap >= 90`）在标准 PCIe 路径上无需额外 flush（C2C DataDirect 场景除外）。

## 4. GPUDirect RDMA 距离门限与主机中转回退（`paths.cc` + `graph.h` + `net.cc`）

1. **拓扑距离枚举**：`src/include/graph.h:120-157` 定义从小到大的路径距离：`PATH_LOC (0) < PATH_NVL (1) < PATH_NVB (2) < PATH_C2C (3) < PATH_PIX (4) < PATH_PXB (5) < PATH_P2C (6) < PATH_PXN (7) < PATH_PHB (8) < PATH_SYS (9) < PATH_NET (10) < PATH_DIS (11)`。
2. **默认 GDR 判定**：`ncclTopoCheckGdr`（`src/graph/paths.cc:494-579`）默认允许的最大距离为 `PATH_PXB`（同 PCIe 交换机或多级 PCIe 交换机，不跨 CPU Root Complex；C2C 平台可放宽至 `PATH_P2C`），可被 `NCCL_NET_GDR_LEVEL` 覆盖。一旦 `distance > netGdrLevel`（例如 GPU 与 NIC 隔着 Root Complex 属于 `PATH_PHB` 或跨 NUMA 属于 `PATH_SYS`），GDR 被关闭（`*gdrMode = ncclTopoGdrModeDisable`）。
3. **关闭 GDR 时的 Host Bounce Buffer**：`src/transport/net.cc:936-978` 显示，当 `resources->useGdr == 0` 时，通信缓冲区被分配在 `NCCL_NET_MAP_HOSTMEM`（通过 `ncclCudaHostCalloc` 分配的锁页主机内存），并以 `NCCL_PTR_HOST` 向 NIC 注册——数据必须先从 GPU HBM 经 PCIe 拷贝到锁页主机内存，再由 NIC 从主机内存 DMA 发出，接收端再反向拷贝回 GPU HBM。
