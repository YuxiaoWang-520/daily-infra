# 官方规范、手册与关键论文阅读笔记

检索与整理时间：`2026-12-02T16:28:00+08:00`。本节以协议规范与系统实现为主，不涉及单一算法论文，因此以 InfiniBand／RoCEv2 官方规范、Linux `rdma-core` 手册、NVIDIA GPUDirect RDMA／NCCL 官方文档及一篇 RNIC 微架构经典论文（Kalia et al., USENIX ATC 2016）共同作为一手依据。

---

## 1. InfiniBand Architecture Specification Volume 1 & Annex A17（RoCEv2）

- 规范名称：InfiniBand Architecture Specification Volume 1（Transport Layer）与 Annex A17：RoCEv2（RDMA over Converged Ethernet v2）
- 发布机构：InfiniBand Trade Association（IBTA）
- 访问与核对日期：`2026-12-02`
- 覆盖章节与要点：
  1. **UDP 封装与 ECMP 熵源（Annex A17）**：RoCEv2 将 IB 传输层报文封装在以太网＋IP＋UDP 报文中，使其具备 L3 路由能力。IANA 为 RoCEv2 分配的固定目的端口为 **UDP 4791**；发送端 HCA 通常把连接／QP 哈希值写入 UDP 源端口，使 L3 交换机能够基于五元组执行 ECMP 等价多路径散列。IPv4 下 UDP 校验和通常置 `0`（依靠端到端 ICRC 保护），IPv6 下需按规范计算或遵循 RFC 6935／6936。
  2. **逐层字节开销与报文结构**：
     - **RoCEv2 over IPv4（L2 帧口径，无 VLAN）**：Ethernet Header（14 B）+ IPv4 Header（20 B）+ UDP Header（8 B）+ BTH（12 B）+ 可选扩展传输头（RETH 16 B／ImmDt 4 B）+ Payload（按 4 B 对齐填充，PadCnt 占 0–3 B）+ ICRC（4 B）+ Ethernet FCS（4 B）。
       - 不含 RETH／ImmDt 的常规中间数据包（`RDMA WRITE MIDDLE`）：固定 L2 帧头尾为 `14 + 20 + 8 + 12 + 4 + 4 = 62 B`（若叠加 4 B 802.1Q VLAN 标签则为 `66 B`；若按以太网 L1 线速占用，需再计入 8 B Preamble/SFD + 12 B IFG = 20 B，总计 `82 B`）。
       - IPv6 场景下 IP 头由 20 B 增至 40 B，每包固定 L2 开销增加 20 B（`82 B` L2 / `102 B` L1）。
     - **原生 InfiniBand（同子网，无 GRH）**：LRH（8 B）+ BTH（12 B）+ 可选扩展传输头 + Payload + ICRC（4 B）+ VCRC（2 B）。常规中间包固定开销为 `8 + 12 + 4 + 2 = 26 B`（远低于 RoCEv2）。
  3. **多包 `RDMA WRITE WITH IMMEDIATE` 切分规则（IBA Vol. 1 Ch. 9）**：
     - 若消息长度 $\le \mathrm{PMTU}$：仅发 1 个 `RDMA WRITE ONLY WITH IMMEDIATE` 包，携带 BTH（12 B）+ RETH（16 B：8 B Remote VA + 4 B R_Key + 4 B DMA Length）+ ImmDt（4 B）+ Payload + ICRC（4 B）。
     - 若消息长度 $> \mathrm{PMTU}$、切分为 $K \ge 2$ 个包：
       - 第 1 包 `RDMA WRITE FIRST`：携带 BTH（12 B）+ **RETH（16 B）** + PMTU 字节载荷 + ICRC（4 B）；
       - 中间 $K - 2$ 包 `RDMA WRITE MIDDLE`：仅携带 BTH（12 B）+ PMTU 字节载荷 + ICRC（4 B），**不重复携带 RETH 或 ImmDt**；
       - 末包 `RDMA WRITE LAST WITH IMMEDIATE`：携带 BTH（12 B）+ **ImmDt（4 B）** + 剩余载荷（4 B 对齐）+ ICRC（4 B）。
  4. **ICRC 计算规则（Annex A17.3.3）**：32 位不变 CRC 覆盖从 IP 头开始直至 IB 载荷末尾的数据，并将经过路由器可能改动的字段（如 IPv4 TTL、ToS/DSCP、IPv4 头部校验和，以及 BTH 中预留／FECN／BECN 变动位）统一掩码为全 `1` 后计算，实现跨 L3 跳数的端到端完整性保护。

---

## 2. Linux `rdma-core` / `libibverbs` 官方手册

- 来源：`https://github.com/linux-rdma/rdma-core`（`libibverbs/man/ibv_reg_mr.3`、`ibv_post_send.3`、`ibv_post_recv.3`、`ibv_modify_qp.3`、`ibv_poll_cq.3`）
- 访问与核对日期：`2026-12-02`
- 核对要点：
  1. **保护域与内存注册**：`ibv_alloc_pd` 创建保护域 PD，所有共享访问的 QP 与 MR 必须隶属同一 PD。`ibv_reg_mr` 锁定虚拟内存页并生成 32 位 `lkey`（本地 DMA 授权）与 `rkey`（远端单边访问授权）。
  2. **`ibv_reg_dmabuf_mr` 签名与语义**：
     ```c
     struct ibv_mr *ibv_reg_dmabuf_mr(struct ibv_pd *pd, uint64_t offset,
                                      size_t length, uint64_t iova,
                                      int fd, int access);
     ```
     支持 `IBV_ACCESS_LOCAL_WRITE`、`IBV_ACCESS_REMOTE_WRITE`、`IBV_ACCESS_REMOTE_READ`、`IBV_ACCESS_REMOTE_ATOMIC`、`IBV_ACCESS_RELAXED_ORDERING`；`iova` 与 `offset` 的页内偏移必须对齐。
  3. **操作语义差异（`ibv_post_send(3)`）**：
     - `IBV_WR_SEND`（双边）：必须匹配对端 RQ 中已投递的 Recv WR，对端由 Recv WR 的 SGE 决定写入地址，消耗 1 个 RQ 条目并生成对端 CQE。
     - `IBV_WR_RDMA_WRITE`（纯单边）：携带对端 `remote_addr` 与 `rkey`，直接写入对端内存，**不消耗对端 RQ，也不生成对端 CQE**（接收端应用必须靠轮询内存标记位感知到达）。
     - `IBV_WR_RDMA_WRITE_WITH_IMM`（单边数据＋轻量双边通知）：载荷按 `remote_addr`/`rkey` 直接落入对端内存，同时把 32 位 `imm_data` 送入对端 CQ，**要求对端 RQ 上必须有一个预投递的 Recv WR（但 SGE 长度可为 0 字节！）**；若对端 RQ 为空，RC QP 会返回 RNR NAK 并在超出 `rnr_retry` 后进入错误态。
     - `IBV_WR_RDMA_READ`（纯单边读）：由发起端主动从对端 `remote_addr`/`rkey` 拉取数据并写入本地 `sg_list`/`lkey`，不消耗对端 RQ／CQ，但在 RC 模式下受 `max_rd_atomic` / `max_dest_rd_atomic` 并发深度限制。

---

## 3. NVIDIA GPUDirect RDMA 与 NCCL 官方文档

- 官方 URL：
  - GPUDirect RDMA：`https://docs.nvidia.com/cuda/gpudirect-rdma/index.html`
  - NCCL Environment Variables：`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html`
- 访问与核对日期：`2026-12-02`
- 核对要点：
  1. **PCIe BAR1 窗口**：GPU 将显存（HBM/VRAM）通过 PCIe Base Address Register 1（BAR1）暴露到系统物理地址空间，同级 PCIe 交换机下的 RDMA NIC 可直接向该 BAR1 地址发起 PCIe P2P DMA 读写，彻底绕过主机系统内存（Host DRAM）与 CPU 拷贝。
  2. **`nvidia-peermem` vs Linux `dma-buf`**：
     - 传统方案依赖专有内核模块 `nvidia-peermem.ko`（原 `nv_peer_mem`），把 NVIDIA GPU 驱动挂接到 `ib_core` 的 peer-memory 回调中；
     - 现代 Linux 内核与 CUDA（`>= 11.7`）推荐标准 `dma-buf` 框架：用户态调用 `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)` 导出 GPU 显存区间的标准 `fd`，交给 `ibv_reg_dmabuf_mr`，无需闭源内核钩子模块。
  3. **硬件与系统前提**：GPU 与 NIC 最好位于同一 PCIe Switch 下（`PATH_PIX`/`PATH_PXB`），避免穿越 CPU Root Complex（`PATH_PHB`）或跨 NUMA 互联（`PATH_SYS`）；需在 PCIe Switch 上关闭 ACS（Access Control Services）防止 P2P 流量被强制绕行 Root Complex；IOMMU 建议关闭或设为 `iommu=pt`（Passthrough）；启用 PCIe Relaxed Ordering（`NCCL_IB_PCI_RELAXED_ORDERING=2` 默认自动探测）避免写后读保序阻塞流水线。
  4. **版本差异提醒**：NCCL 文档提及 `NCCL_IB_QPS_PER_CONNECTION`（1–128，默认 1）与 `NCCL_IB_SPLIT_DATA_ON_QPS`；在本文核验的 NCCL `v2.32.7-1` 源码中，`NCCL_IB_SPLIT_DATA_ON_QPS` 默认值为 `0`（整条消息在 QP 间轮转），与早期 NCCL 2.18 时期默认 `1`（单消息切片并发）不同，调优时须以当前版本源码或 `NCCL_DEBUG=INFO` 实际输出为准。

---

## 4. 关键论文：RNIC 片上上下文缓存与可扩展性瓶颈

- 论文题名：*Design Guidelines for High Performance RDMA Systems*
- 作者与发表：Anuj Kalia, Michael Kaminsky, David G. Andersen；USENIX ATC 2016（2016 年 6 月）
- 官方链接：`https://www.usenix.org/conference/atc16/technical-sessions/presentation/kalia`
- 访问与核对日期：`2026-12-02`
- 核心结论与本节对应关系：
  1. **RNIC 片上 SRAM 缓存容量有限**：RDMA NIC 片上仅有数 MB 级 SRAM，用于缓存活跃的 **QPC（Queue Pair Context）**、**CQC（Completion Queue Context）** 与 **MTT／MPT（Memory Translation & Protection Table）**。
  2. **缓存抖动（ICM Thrashing）的物理代价**：当活跃 QP 数量超过片上 QPC 缓存容量，且流量在大量 QP 间均匀散列缺乏局部性时，每次包处理都会触发片上 QPC 缺失——NIC 必须发起额外的 PCIe DMA 读操作，从主机内存的 ICM（Internal Context Memory）拉取 QP 上下文并驱逐旧条目。这不仅抬高单包延迟，还与载荷数据争抢 PCIe 带宽，导致小消息吞吐和尾延迟出现悬崖式退化。
  3. **对本节多 QP 调优的指导**：调大 `NCCL_IB_QPS_PER_CONNECTION` 可以增加 RoCEv2 UDP 源端口熵（改善 ECMP 负载均衡）并提升小消息流水并发，但同时会按倍放大全节点活跃 QP 总数（`ranks_per_node × peers × channels × qps_per_conn`）。超过 NIC 片上 QPC 缓存拐点后，多 QP 反过来造成性能下降——这正是本节练习二建模的工程权衡。
- 原文未直接归档原因：USENIX 会议论文受出版版权条款约束，本仓库不直接镜像 PDF 全文，保留官方会议页 URL 与核对笔记。
