---
title: "跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "09-networking-and-rdma"
section: "02"
article_id: "09.02"
topics: [networking, rdma, roce, infiniband, verbs, qp, mr, gpudirect-rdma, nccl]
prerequisites: ["05.02", "09.01"]
source_checked_at: "2026-12-02T16:28:00+08:00"
---

# 跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？

<!-- textbook-nav -->
> 所属章节：[第 9 章：集群互联、RDMA 网络与集合通信调优](../README.md) ｜ 本节编号：`09.02` ｜ 发布日期：`2026-12-02`
> 上一节：[机内互联拓扑：PCIe、NVLink 与 NVSwitch](../01-intranode-pcie-nvlink-nvswitch/README.md) ｜ 下一节：[RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md) ｜ [全书总目录](../../index.md)

> 在单卡 400 Gbps（50 GB/s）级别的跨机 AI 训练集群中，传统 TCP/IP Socket 会把每一次 GPU 通信变成“GPU 显存 ↔ 主机内存 ↔ 内核 `sk_buff` ↔ 网卡”的多重拷贝、系统调用与软中断风暴，哪怕把网卡从 100 Gbps 升级到 400 Gbps，单流吞吐仍会被 CPU 内核协议栈牢牢锁死。RDMA（Remote Direct Memory Access，远程直接内存访问）通过 **PD／MR 预注册锁页键控**、**用户态 QP／CQ 队列与 Doorbell 旁路内核**以及 **硬件卸载传输协议（InfiniBand 或 RoCEv2）** 消除内核拷贝与 CPU 中断，而 **GPUDirect RDMA（经 Linux `dma-buf` 或 `nvidia-peermem`）** 进一步允许网卡经 PCIe Switch 直接 P2P DMA 读写 GPU HBM，把主机内存数据拷贝降到零。读完本节后，你能从字节拷贝账本、Verbs 状态机、RoCEv2 报头开销、NCCL `net_ib` 源码路径到多 QP 缓存拐点，系统诊断并调优跨机 RDMA 与 GDR 链路。

## 1. 从一个真实场景开始

在 [09.01 机内互联拓扑：PCIe、NVLink 与 NVSwitch](../01-intranode-pcie-nvlink-nvswitch/README.md) 中，机内 8 张 GPU 借助 NVLink 与 NVSwitch 以数百 GB/s 互联；在 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 中，一旦训练规模跨越单机（例如 16 节点、128 张 GPU 做数据并行或 FSDP 梯度同步），每轮 AllReduce 都要把数十 MiB 的梯度分片送出机箱、跨越集群交换机抵达远端节点的 GPU HBM。

假设我们把集群中每张 GPU 配套一张 **400 Gbps（线速 50 GB/s）** 网卡，单次点对点需要把一块 **16 MiB（16,777,216 B）** 的梯度桶从 Node 0 的 GPU 0 显存发到 Node 1 的 GPU 0 显存。工程师很快会遇到三个直击根基的现象：

1. **换了 400 Gbps 网卡，走普通 TCP/IP 却只有 ~2 GB/s**：把网卡从 100 Gbps 升级到 200 Gbps 再到 400 Gbps，如果不改传输栈，有效吞吐几乎纹丝不动，CPU 核却被 `ksoftirqd` 与内存拷贝打满。
2. **开了 RoCE／IB RDMA，为什么带宽还是只有理想值的一半甚至三分之一？** 打开 `NCCL_DEBUG=INFO` 一看，日志里少了 `/GDRDMA` 字样——数据虽绕开了 Linux 内核协议栈，却仍在“GPU → 主机内存 → 网卡”反复中转。
3. **打开了 GPUDirect RDMA，为什么调大 `NCCL_IB_QPS_PER_CONNECTION` 从 1 到 4 带宽上升，调到 64 反而倒退？** 为什么把网卡 MTU 从 4096 B 错配成 1024 B 会白白丢掉超过 20 Gbps 有效带宽？

本节围绕唯一主问题展开：**跨机 GPU 通信为什么必须引入 RDMA（RoCEv2／InfiniBand），QP、MR 与 GPUDirect RDMA 分别在哪个环节消除了内核拷贝、CPU 干预与主机内存中转，以及在 NCCL 中如何落地与取舍？**

## 2. 先补齐必要基础：400 Gbps 下 TCP/IP 为什么会崩塌？

先把所有术语放到一边，直接拿一把尺子数清楚：**把 16 MiB 数据从 Node 0 的 GPU HBM 搬到 Node 1 的 GPU HBM，字节究竟在主板和 CPU 里来回跑了多少趟？**

### 2.1 三条路径的字节拷贝账本

对比三种跨机通信路径（图解见下文，[图源](figures/rdma-gpudirect-datapath.mmd)）：

- **路径 A：传统 TCP/IP Socket（内核态协议栈）**
  1. **发送端拷贝 1（GPU → 用户态 Host DRAM）**：CPU 无法直接把 GPU HBM 指针传给 `write()`／`send()`，GPU 必须先通过 PCIe 把 16 MiB 拷贝到主机内存（写入 Host DRAM 1 次）。
  2. **发送端拷贝 2（用户态 → 内核态 `sk_buff`）**：应用发起 `send()` 系统调用陷入内核，CPU 把 16 MiB 从用户态缓冲区 `memcpy` 到内核套接字缓冲 `sk_buff`（读 Host DRAM 1 次、写 Host DRAM 1 次），并由 CPU 执行 TCP 分段、校验和／协议状态机管理。
  3. **发送端 NIC DMA**：网卡通过 PCIe 从内核 `sk_buff` 读取 16 MiB 发上网线（读 Host DRAM 1 次）。
  4. **接收端反向镜像**：网卡 DMA 写入接收端内核 `sk_buff`（触发硬中断与 `NAPI`／`softirq` 软中断）→ CPU 执行 TCP 重组并 `memcpy` 到用户态缓冲区（系统调用 `recv()`）→ 经 PCIe 拷贝回接收端 GPU HBM。
  - **总账**：单次 16 MiB 跨机传输，两端合计经历 **2 次 GPU PCIe 拷贝 + 2 次 CPU 内存拷贝 + 2 次 NIC DMA**，端到端触碰主机内存高达 **$8 \times 16\,\mathrm{MiB} = 128\,\mathrm{MiB}$**，并伴随数百次系统调用／软中断！即使假设单核 CPU 跑内核 TCP/IP 协议栈能达到较乐观的 `12 Gbps`（`1.5 GB/s`），要喂饱一张 400 Gbps 网卡的有效线速（~`392 Gbps`），仅协议栈就需要 **$392 / 12 \approx 32.7$ 个 CPU 物理核**——如果一台 8 卡服务器配 8 张 400G 网卡，光做网络协议处理就需要 260+ 核，这在物理上完全不可行。

- **路径 B：主机中转 RDMA（Host-Bounce RDMA，例如 NCCL `useGdr = 0`）**
  - **什么是 RDMA（Remote Direct Memory Access）？** 顾名思义，就是允许本端网卡（RNIC／HCA，Host Channel Adapter）绕过本端与远端的操作系统内核和 CPU，**直接**把数据从一块预授权内存通过硬件协议栈发往远端网卡，再由远端网卡直接 DMA 写入远端目标内存。
  - 于是路径 B 彻底消灭了内核 `sk_buff`、CPU `memcpy`、`send/recv` 系统调用与软中断。但是，如果网卡无法直接访问 GPU 显存，数据仍需在锁页主机内存（Pinned Host DRAM）做“跳板（Bounce Buffer）”：发送端 `GPU HBM → 锁页 Host MR → NIC`，接收端 `NIC → 锁页 Host MR → GPU HBM`。
  - **总账**：CPU 拷贝与内核中断归零，但两端仍有 **2 次 GPU PCIe 拷贝 + 2 次 NIC DMA**，触碰主机内存 **$4 \times 16\,\mathrm{MiB} = 64\,\mathrm{MiB}$**，且单侧 PCIe 总线要反复搬运同一份载荷两次，单消息延迟还要叠加上下两次“GPU↔Host 拷贝＋CPU／GPU 同步握手”开销。

- **路径 C：GPUDirect RDMA（GDR，例如 NCCL `useGdr = 1`）**
  - **PCIe BAR1 窗口与 P2P DMA**：GPU 通过 PCIe 的 **BAR1（Base Address Register 1）** 寄存器把显存（HBM）映射到系统 PCIe 物理地址空间。只要 GPU 与 RDMA 网卡挂在同一 PCIe Switch（或支持 PCIe P2P 的根复合体同侧）下，并通过 Linux `dma-buf` 或 `nvidia-peermem` 把 GPU HBM 注册给网卡，发送端网卡就能直接发起 **PCIe Peer-to-Peer（P2P）DMA 读**，穿过 PCIe Switch 直接从 GPU HBM 抓出字节发上网线；接收端网卡收包后直接发起 **PCIe P2P DMA 写**，把载荷落进远端 GPU HBM！
  - **总账**：端到端 **0 次 CPU 内存拷贝、0 次内核系统调用与软中断、0 字节 Host DRAM 载荷流量**！数据全程只穿过发送端和接收端各 1 次 PCIe 链路与 1 次物理网线。

```mermaid
flowchart TB
    subgraph S1["路径 A：传统 TCP/IP Socket（GPU 通信经历多次拷贝与内核中断）"]
        direction LR
        A1["发送端 GPU HBM"] -->|"拷贝 1：PCIe D2H"| A2["用户态锁页 Host DRAM"]
        A2 -->|"拷贝 2：syscall + CPU memcpy"| A3["内核态 sk_buff（TCP/IP 协议栈）"]
        A3 -->|"DMA 1：NIC 读取"| A4["物理网线 400 Gbps"]
        A4 -->|"DMA 2 + 软中断 softirq"| A5["接收端内核 sk_buff"]
        A5 -->|"拷贝 3：syscall + CPU memcpy"| A6["接收端用户态 Host DRAM"]
        A6 -->|"拷贝 4：PCIe H2D"| A7["接收端 GPU HBM"]
    end

    subgraph S2["路径 B：主机中转 RDMA（内核旁路，但仍经 Host DRAM 中转）"]
        direction LR
        B1["发送端 GPU HBM"] -->|"拷贝 1：PCIe D2H"| B2["锁页 Host MR（lkey）"]
        B2 -->|"NIC DMA 零内核拷贝"| B3["物理网线（IB / RoCEv2）"]
        B3 -->|"NIC DMA 直写（rkey）"| B4["接收端锁页 Host MR"]
        B4 -->|"拷贝 2：PCIe H2D"| B5["接收端 GPU HBM"]
    end

    subgraph S3["路径 C：GPUDirect RDMA + NCCL RDMA_WRITE_WITH_IMM（零主机数据拷贝）"]
        direction LR
        C1["发送端 GPU HBM（dma-buf / peermem MR, lkey）"] -->|"PCIe Switch P2P DMA（绕过 CPU 与 Host DRAM）"| C2["发送端 RNIC（RC QP SQ）"]
        C2 -->|"RoCEv2 UDP/4791 或 IB 硬件卸载"| C3["接收端 RNIC（校验 rkey / PD / 越界）"]
        C3 -->|"PCIe Switch P2P DMA 直写 BAR1"| C4["接收端 GPU HBM（目标 VA）"]
        C3 -.->|"消耗 0 字节 Recv WR 并写入 32 位 imm_data"| C5["接收端 CQ（用户态 poll_cq 感知完成）"]
    end
```

> **初学者常见误解澄清 #1：“只要装了 IB／RoCE 网卡并跑 RDMA，就自动零拷贝直连 GPU 了？”**
> **错。** 普通 RDMA 只解决“**内核旁路（Kernel Bypass）**”，即消除主机用户态与内核 `sk_buff` 之间的 CPU 拷贝；如果没有 **GPUDirect RDMA**（满足驱动模块 `dma-buf`／`nvidia-peermem` + PCIe 拓扑距离不超限 + 关闭 PCIe ACS），RDMA 依然只能读写 Host DRAM（路径 B）。按本节练习二解析模型估算（400 Gbps 链路、16 MiB 单次未流水消息）：TCP/IP 仅 `16.48 Gbps`（`2.06 GB/s`），主机中转 RDMA 跃升至 `134.74 Gbps`（`16.84 GB/s`），但仍受制于每端两次 PCIe 穿越与 `64 MiB` 主机内存访问；启用 GPUDirect RDMA 后才逼近线速 `388.52 Gbps`（`48.56 GB/s`）且主机内存载荷流量归零。即使 NCCL 用分块流水线把路径 B 的大消息稳态吞吐拉高，它仍要白白吞掉 4 倍主机内存带宽并把小消息延迟拉长近 3 倍（`4 KiB` 下 `8.84 us` vs `3.28 us`）。

## 3. 用具体例子走一遍：QP、MR、Verbs 状态机与单双边操作

光知道“绕过内核直写 GPU”还不够——**如果网卡不需要操作系统实时介入，它凭什么知道用户态虚拟地址 `0x1000_0000` 对应的物理页在哪里？又怎么防止远端一个恶意或写错地址的包把本机其他进程的内存写爆？**

这正是 **RDMA Verbs**（Linux 中由 `rdma-core`／`libibverbs` 提供的编程语义）设计 **PD、MR、QP、CQ** 四个核心对象的原因。下面我们用本节练习一中一模一样的具体数值，从零走完一次跨机 GPU 梯度块传输：把 Node 0 GPU HBM `0x1000_0000` 处的 **`3,862 B`** 数据直接写进 Node 1 GPU HBM `0x2000_1000`。

### 3.1 第一步：划定安全边界（PD）与注册锁页内存（MR）

1. **PD（Protection Domain，保护域，`ibv_alloc_pd`）**：相当于一张网卡内部的安全“容器”。所有能互相访问的 QP 与 MR 必须属于同一个 PD。哪怕远端拿到了合法的 `rkey`，只要它关联的 MR 属于另一个 PD，接收端 RNIC 硬件也会立刻拒绝写入。
2. **MR（Memory Region，内存区域，`ibv_reg_mr` / `ibv_reg_dmabuf_mr`）**：在数据路径开始之前（控制面，允许走一次内核），应用把一块连续虚拟地址区间（如 Node 0 的 `0x1000_0000` 起 `16 KiB` GPU HBM）交给内核驱动注册，内核与 NIC 协同完成三件昂贵的工作：
   - **锁页（Pinning）**：保证这些虚拟页不会被操作系统换出或迁移物理页帧（对 GPU HBM 则是锁定 BAR1 物理映射或绑定 `dma-buf` 生命周期）；
   - **写入硬件页表（MTT／MPT）**：把虚拟地址到物理／总线地址的映射表写入 RNIC 的 **MTT（Memory Translation Table）**，把读写权限与边界写入 **MPT（Memory Protection Table）**；
   - **签发两把 32 位钥匙**：
     - **`lkey`（Local Key）**：本端提交本地读写描述（SGE，Scatter/Gather Entry）时出示给本端 RNIC；
     - **`rkey`（Remote Key）**：发给远端节点，让远端 RNIC 在单边 RDMA 报文里携带，供本端 RNIC 硬件做权限与越界校验。

> **为什么真实系统绝不能在每次 `send` 前临时注册 MR？**
> 每次真实 `ibv_reg_mr` 涉及系统调用、锁页、IOMMU 建表与固件命令，开销在数十微秒量级（大块内存可达毫秒级），而发完一包 4 KiB 只要 ~3 us！如果做 100 次 4 KiB 切片传输且每次都冷注册（按 `45 us`/次建模），光注册就要耗掉 **`4,500.00 us`**；而像 NCCL 那样把 `16 KiB` 父区间做页对齐缓存，首次冷注册 `45.00 us`，后续 99 次子区间查询仅走用户态互斥锁＋数组命中（`0.20 us`/次），总注册开销降到 **`64.80 us`**——足足省下 **69.44 倍**！（详见练习一实测结果 [results.json](evidence/runs/cpu/results.json)。）

### 3.2 第二步：建队（QP／CQ）与 RC 四态握手

传统 Socket 用文件描述符 `fd` 读写内核缓冲区；RDMA 则在用户态与 RNIC 硬件之间直接映射环形队列：

- **QP（Queue Pair，队列对）**：由一条 **SQ（Send Queue，发送队列）** 和一条 **RQ（Receive Queue，接收队列）** 组成。应用把指令写成 **WR（Work Request，工作请求）**，驱动把它翻译成硬件格式 **WQE（Work Queue Element）** 填进环形缓冲，随后通过一次用户态 **MMIO 写 Doorbell（门铃寄存器）** 通知 RNIC——**全程零系统调用**！
- **CQ（Completion Queue，完成队列）**：RNIC 做完一个 WQE 后，经 DMA 把一条 **CQE（Completion Queue Element，对应 `struct ibv_wc`）** 写回主机内存的 CQ 环形缓冲；应用线程在用户态直接调用 `ibv_poll_cq()` 轮询内存即可感知完成——**全程零硬中断、零上下文切换**！

训练框架（NCCL）使用 **RC（Reliable Connection，可靠连接，`IBV_QPT_RC`）** 传输模式：一条 QP 一对一绑定远端一条 QP，由网卡硬件保证按序、可靠交付与重传。一条 RC QP 必须严格走完四态状态机（`ibv_modify_qp`）才能收发数据：

| 阶段 | 状态迁移 | 必须配置的关键参数 | 此时允许的操作 |
| --- | --- | --- | --- |
| 1. 创建 | `→ RESET` | `ibv_create_qp`（绑定 PD、Send/Recv CQ、`max_send_wr`、`max_recv_wr`） | 不可 `post_recv`、不可 `post_send` |
| 2. 初始化 | `RESET → INIT` | 本地 `port_num`、`pkey_index`、`qp_access_flags`（如 `REMOTE_WRITE`） | **允许预投递 `post_recv`**，仍不可 `post_send` |
| 3. 就绪收包 | `INIT → RTR` | 带外（通常经 TCP）交换对端信息后填入 `dest_qp_num`、`path_mtu`、`rq_psn`、`min_rnr_timer` 以及寻址信息（RoCEv2 填 `dgid`/`sgid_index`/`traffic_class`，原生 IB 同子网填 `dlid`） | 可接收对端发来的包，仍不可主动 `post_send` |
| 4. 就绪发包 | `RTR → RTS` | `sq_psn`、`timeout`、`retry_cnt`、`rnr_retry`（NCCL 设 `7` 表示无限 RNR 重试）、`max_rd_atomic` | 完整双向收发，允许 `post_send` |
| 异常态 | `任意 → ERR` | 越界、`rkey`/`lkey` 错误、PD 不匹配、RNR 超限等硬件异常 | 队列冻结，所有未完成 WR 以错误 CQE 冲出，须重建或重置 QP |

### 3.3 第三步：双边 vs 单边 vs `RDMA_WRITE_WITH_IMM`——NCCL 为什么偏爱它？

QP 进入 `RTS` 后，Verbs 提供四类核心数据操作，它们的“对端参与度”截然不同：

| Verbs 操作 | 归类 | 数据落点由谁指定 | 消耗对端 RQ？ | 生成对端 CQE？ | 典型适用场景 |
| --- | --- | --- | --- | --- | --- |
| `IBV_WR_SEND` | 双边（Two-sided） | **接收端**（Recv WR 的 SGE） | 是（须带足额缓冲） | 是（`IBV_WC_RECV`） | 小控制消息、未知长度 RPC |
| `IBV_WR_RDMA_WRITE` | 纯单边（One-sided） | **发送端**（`remote_addr` + `rkey`） | **否** | **否**（对端无感知） | 写入控制元数据（如 NCCL CTS FIFO）、轮询尾标志协议 |
| `IBV_WR_RDMA_READ` | 纯单边（One-sided） | 发送端指定远端源地址和本地目的地址 | **否** | **否** | 参数拉取、NCCL `iflush` 冲刷 PCIe Posted Write |
| `IBV_WR_RDMA_WRITE_WITH_IMM` | **单边载荷＋轻量通知** | **发送端**（`remote_addr` + `rkey`） | **是（允许 0 字节！）** | **是（`IBV_WC_RECV_RDMA_WITH_IMM` + 32 位 `imm_data`）** | **NCCL 主数据路径**：载荷直写目标 GPU HBM，同时把消息字节数／请求 ID 推送到接收端 CQ |

沿着练习一的 `3,862 B` 例子，看看为什么 `IBV_WR_RDMA_WRITE_WITH_IMM` 是分布式训练的“天选之子”：

1. **为什么不用双边 `SEND/RECV`？** 用 `SEND/RECV` 时，接收端在提前投递 `ibv_post_recv` 时必须绑定好固定目标缓冲；在多通道、多并发、甚至用户注册张量（User Buffer Registration）直写场景下，远端很难提前猜中下一个到达的梯度块该放在哪段 GPU HBM 偏移上。
2. **为什么不用纯单边 `RDMA_WRITE`？** 纯 `RDMA_WRITE` 写完后对端 CQ 毫无动静，接收端只能自己去轮询 GPU HBM 里的“魔数标记位”，不仅污染载荷布局，还可能碰上 PCIe 乱序或弱内存序问题。
3. **`RDMA_WRITE_WITH_IMM` 鱼与熊掌兼得**：
   - Node 1（接收端）先在 `qp1` 的 RQ 上投递一条 **0 字节、0 SGE 的哑 Recv WR**（`wr_id = 7001, sge = None`），再通过控制通道（CTS）把目标 GPU HBM 地址 `0x2000_1000` 和 `mr1.rkey` 告诉 Node 0。
   - Node 0（发送端）向 `qp0` 的 SQ 投递一条 `IBV_WR_RDMA_WRITE_WITH_IMM`（`sge = (0x1000_0000, 3862, mr0.lkey)`、`remote_addr = 0x2000_1000`、`rkey = mr1.rkey`、`imm_data = 3862`、`signaled = True`），写 Doorbell。
   - Node 0 RNIC 核验 `mr0.lkey` 与 `pd0` 后，经 PCIe P2P DMA 直接从 Node 0 GPU HBM 读出 `3,862 B`，封装上网线。
   - Node 1 RNIC 收到报文，硬件核验 `mr1.rkey`、属于 `pd1`、具备 `REMOTE_WRITE`、且 `[0x2000_1000, 0x2000_1000 + 3862)` 未越界——全通过后直接经 PCIe P2P DMA 把 `3,862 B` 落入 Node 1 GPU HBM，同时消耗掉 RQ 头部那条 0 字节 Recv WR，向 `cq1` 写入一条 `IBV_WC_RECV_RDMA_WITH_IMM`（`imm_data = 3862`）。
   - 全程 Host DRAM 拷贝为 **0 B**，接收端 CPU 直到调用 `poll_cq` 取出 `imm_data = 3862` 才知道“3,862 B 梯度已经原封不动躺进 GPU HBM 了”。

> **初学者常见误解澄清 #2：“`RDMA_WRITE_WITH_IMM` 既然是 RDMA Write，接收端是不是不用 `post_recv`？”**
> **大错特错！** 只要带了 `WITH_IMM`，根据 InfiniBand 规范与 `ibv_post_send(3)` 手册，接收端 RNIC **必须**从 RQ 消耗一条已投递的 Recv WR 来承载这 32 位立即数并生成 CQE（只是它的 `sg_list` 可以为空、`num_sge = 0`）。如果接收端忘了投递 Recv WR，对端 RNIC 会回复 **RNR NAK（Receiver Not Ready）**；当 `rnr_retry` 耗尽，发送端就会收到致命错误 **`IBV_WC_RNR_RETRY_EXC_ERR`**，整条 QP 跌入 `ERR` 状态（练习一中已复现该故障）。类似地，若 `rkey` 错 1 位、跨 PD 或写入区间越界 1 字节，远端 RNIC 在写显存之前就会硬件拦截，目标 GPU 内存**原封不动**，发送端收到 **`IBV_WC_REM_ACCESS_ERR`** 且 QP 跌入 `ERR`。

### 3.4 第四步：线缆上究竟封装了多少字节？——原生 InfiniBand vs RoCEv2（UDP/4791）

RDMA Verbs 是统一的软件接口，跑在底层的线缆协议主要有两种：

- **原生 InfiniBand（IB）**：专为高性能计算设计的无损网络，同子网二层帧头只需 **LRH（Local Routing Header，8 B）** + **BTH（Base Transport Header，12 B）**，帧尾为 **ICRC（端到端不变校验，4 B）** + **VCRC（逐跳可变校验，2 B）**，每包基础固定开销仅 **$8 + 12 + 4 + 2 = 26\,\mathrm{B}$**。
- **RoCEv2（RDMA over Converged Ethernet v2，IBTA Annex A17）**：为了复用廉价通用的三层以太网交换机生态，把 IB 传输层（BTH 及以内）直接塞进标准的 **Ethernet（14 B，带 802.1Q VLAN 为 18 B）+ IPv4（20 B；IPv6 为 40 B）+ UDP（8 B，IANA 固定目的端口 `4791`）** 里，帧尾携带 **ICRC（4 B，计算时把 IP TTL／DSCP／校验和等逐跳可变字段掩码为全 `1`，从而跨 L3 路由仍保持端到端完整校验）+ Ethernet FCS（4 B）**。若再计入以太网物理层 L1 的 **8 B Preamble/SFD + 12 B IFG（帧间隙）= 20 B**：
  - RoCEv2（IPv4，无 VLAN）每个中间数据包的固定 L2 开销为 $14 + 20 + 8 + 12 + 4 + 4 = 62\,\mathrm{B}$，计入 L1 线速占用为 **$62 + 20 = 82\,\mathrm{B}$**；IPv6 则再增 20 B 至 **102 B**！
  - **ECMP 路由熵的巧妙来源**：虽然 UDP 目的端口固定为 `4791`，但发送端 RNIC 会把连接／QP 的哈希值写入 **UDP 源端口**，从而让普通三层以太网交换机能按五元组把不同 QP 的流量散列到多条 ECMP 等价路径上！

那么，发一条长度为 $L$ 字节、路径最大传输单元为 $\mathrm{PMTU}$（IB 规范合法值 `256 / 512 / 1024 / 2048 / 4096 B`）的 `RDMA_WRITE_WITH_IMM` 消息，总计要拆成几个包？**RETH（16 B：8 B 远端虚址 + 4 B `rkey` + 4 B DMA 长度）** 和 **ImmDt（4 B 立即数）** 会不会每个包都重复发？

**不会！** 根据 InfiniBand Architecture Specification Volume 1 第 9 章：
- 拆包数 $K = \lceil L / \mathrm{PMTU} \rceil$，末包载荷需按 4 字节对齐填充 $P_{\mathrm{pad}} = (4 - (L_{\mathrm{last}} \bmod 4)) \bmod 4$（记入 BTH 的 `PadCnt` 字段）。
- 若 $K = 1$：发 1 个 `RDMA WRITE ONLY WITH IMMEDIATE` 包，携带 `BTH (12 B) + RETH (16 B) + ImmDt (4 B)`。
- 若 $K \ge 2$：第 1 包 `RDMA WRITE FIRST` 只带 `BTH + RETH (16 B)`；中间 $K - 2$ 包 `RDMA WRITE MIDDLE` **只带 `BTH`，不带 RETH 也不带 ImmDt**；末包 `RDMA WRITE LAST WITH IMMEDIATE` 只带 `BTH + ImmDt (4 B)`。

因此，无论消息切多少包，整条消息的扩展头总开销恒为 $16 + 4 = 20\,\mathrm{B}$，总 L1 线速字节数为：

$$
B_{\mathrm{wire}}(L, \mathrm{PMTU}) = L + P_{\mathrm{pad}} + 20 + K \cdot H_{\mathrm{pkt}},
\qquad
\eta_{\mathrm{wire}} = \frac{L}{B_{\mathrm{wire}}(L, \mathrm{PMTU})},
$$

其中同子网原生 IB 的 $H_{\mathrm{pkt}} = 26\,\mathrm{B}$，RoCEv2 IPv4（无 VLAN，含 L1 20 B）的 $H_{\mathrm{pkt}} = 82\,\mathrm{B}$，RoCEv2 IPv6（含 L1 20 B）的 $H_{\mathrm{pkt}} = 102\,\mathrm{B}$。例如发送单包 `4,096 B`（`PMTU = 4096 B`，即 $K = 1, P_{\mathrm{pad}} = 0$）的 RoCEv2 IPv4 消息时，L2 帧开销为 $62 + 20 = 82\,\mathrm{B}$，叠加 L1 的 $20\,\mathrm{B}$ 后总线上占用 $4096 + 0 + 20 + 1 \times 82 = 4,198\,\mathrm{B}$（$\eta_{\mathrm{wire}} = 97.57\%$）。再代入 `16 MiB`（`16,777,216 B`）在 **400 Gbps** 链路上实算（结果来自 `code/run_answers.py` → [results.json](evidence/runs/cpu/results.json)）：

| 协议与 PMTU | 16 MiB 拆包数 $K$ | L2 帧开销 | L1 额外开销 | L1 线速有效率 $\eta_{\mathrm{wire}}$ | 400 Gbps 理论净载荷上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoCEv2 IPv4，`PMTU = 4096 B` | 4,096 | 253,972 B | 81,920 B | **98.04%** | **392.15 Gbps（49.02 GB/s）** |
| RoCEv2 IPv4，`PMTU = 1024 B` | 16,384 | 1,015,828 B | 327,680 B | **92.59%** | **370.34 Gbps（46.29 GB/s）** |
| RoCEv2 IPv6，`PMTU = 4096 B` | 4,096 | 335,892 B | 81,920 B | 97.57% | 390.28 Gbps（48.79 GB/s） |
| RoCEv2 IPv6，`PMTU = 1024 B` | 16,384 | 1,343,508 B | 327,680 B | 90.94% | 363.77 Gbps（45.47 GB/s） |
| 原生 IB（同子网），`PMTU = 4096 B` | 4,096 | 106,516 B | 0 B | **99.37%** | **397.48 Gbps（49.68 GB/s）** |
| 原生 IB（同子网），`PMTU = 1024 B` | 16,384 | 426,004 B | 0 B | 97.52% | 390.09 Gbps（48.76 GB/s） |

一眼就能看出一个常见线上事故的根源：**在 RoCEv2 IPv4 集群里，哪怕只是忘了把交换机和主机网卡开启 Jumbo Frame（常见以太网 MTU ≥ 4200 B 以承载 4096 B IB PMTU），让 RoCEv2 退回 `PMTU = 1024 B`，每张 400G 网卡就会在还没开始通信前就永久蒸发掉 `21.81 Gbps`（5.45 个百分点）的线速，并把每秒包速率（PPS）放大 4 倍！**

## 4. 从原理走到当前代码：NCCL `v2.32.7-1` `net_ib` 源码精读

下面直接核对 **NVIDIA NCCL** 上游仓库（`https://github.com/NVIDIA/nccl.git`，核验分支 `origin/master`，对应发布标签 **`v2.32.7-1`**，固定 Commit SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`，抓取时间 `2026-12-02T15:23:12+08:00`）。本节所有源码摘录均已逐字归档在 `evidence/upstream/nccl/`。读每一段源码前，我们先明确它回答前面哪个问题。

### 4.1 问题 1：NCCL 如何同时支持 `dma-buf` 与 `nvidia-peermem`，并靠 MR 缓存省掉锁页开销？

前文提到：GPUDirect RDMA 有“老派专有内核模块 `nvidia-peermem.ko`”和“现代 Linux 原生 `dma-buf`”两条注册路径，而且每次 `ibv_reg_mr` 代价高昂。NCCL 的落地方案分三层：

1. **能力探测**（[`src/transport/net_ib/gdr.cc:14-83`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/gdr.cc#L14-L83)，本地归档 [gdr.cc](evidence/upstream/nccl/master-src-transport-net_ib-gdr.cc-L1-L83.txt)）：
   - `ncclIbGdrSupport()` 检查 `/sys/kernel/mm/memory_peers/nv_mem/version`、`nv_mem_nc/version` 或 `/sys/module/nvidia_peermem/version` 是否加载；
   - `ncclIbDmaBufSupport()` 巧妙地向内核发一次 `fd = -1` 的哑调用 `wrap_direct_ibv_reg_dmabuf_mr(pd, 0, 0, 0, -1, 0)`，只要 `errno` 不是 `EOPNOTSUPP` 或 `EPROTONOSUPPORT`（而是 `EBADF`）就判定内核支持 `dma-buf` MR；
   - [`src/transport/net_ib/init.cc:711-718`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/init.cc#L711-L718) 据此在 `props->ptrSupport` 上按位打开 `NCCL_PTR_HOST`、`NCCL_PTR_CUDA`（`nvidia-peermem`）和 `NCCL_PTR_DMABUF`（`dma-buf`）。
2. **优先走 `dma-buf` 导出 GPU 显存**（[`src/transport/net.cc:1008-1029`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L1008-L1029)，默认开关 `NCCL_DMABUF_ENABLE=1` 定义于 [`src/init.cc:471`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L471)，本地归档 [net.cc](evidence/upstream/nccl/master-src-transport-net.cc-L934-L1035.txt)）：当缓冲区在 GPU HBM（`type == NCCL_PTR_CUDA`）且 `resources->useDmaBuf` 为真时，调用 CUDA Driver API `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)` 获取标准 Linux `dmabuf_fd`，交给 `regMrDmaBuf(...)`，注册完成后立即 `close(dmabuf_fd)`；否则回退到 `regMr(...)`（经 `nvidia-peermem` 或锁页主机内存）。
3. **每设备页对齐 MR 缓存与引用计数**（[`src/transport/net_ib/reg.cc:10-68`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/reg.cc#L10-L68)，本地归档 [reg.cc](evidence/upstream/nccl/master-src-transport-net_ib-reg.cc-L1-L135.txt)）：

```cpp
// src/transport/net_ib/reg.cc:15-65（节选，固定 SHA 351f33fd）
uintptr_t addr = (uintptr_t)data & -pageSize;
size_t pages = ((uintptr_t)data + size - addr + pageSize - 1) / pageSize;
std::lock_guard<std::mutex> lock(ncclIbDevs[base->ibDevN].mutex);
for (int slot = 0; /*true*/; slot++) {
  if (slot == cache->population || addr < cache->slots[slot].addr) {
    // 缓存未命中：配置本地写 + 远端读写原子 + 可选 PCIe Relaxed Ordering
    unsigned int flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE
                       | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
    if (relaxedOrdering) flags |= IBV_ACCESS_RELAXED_ORDERING;
    if (fd != -1) {
      // DMA-BUF 注册路径（若 NIC 支持 mlx5 DataDirect 则走扩展接口）
      NCCLCHECK(wrap_ibv_reg_dmabuf_mr(&mr, base->pd, offset, pages * pageSize, addr, fd, flags));
    } else if (relaxedOrdering) {
      NCCLCHECK(wrap_ibv_reg_mr_iova2(&mr, base->pd, (void*)addr, pages * pageSize, addr, flags));
    } else {
      NCCLCHECK(wrap_ibv_reg_mr(&mr, base->pd, (void*)addr, pages * pageSize, flags));
    }
    // 插入按虚拟地址排序的 mrCache，refs = 1
    ...
  } else if ((addr >= cache->slots[slot].addr) &&
             ((addr - cache->slots[slot].addr) / pageSize + pages) <= cache->slots[slot].pages) {
    cache->slots[slot].refs += 1;      // 命中已有超集区间：直接复用 ibv_mr*
    *mhandle = cache->slots[slot].mr;
    return ncclSuccess;
  }
}
```

而在 `ncclIbDeregMrInternal`（[`reg.cc:102-121`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/reg.cc#L102-L121)）中，只有 `--cache->slots[i].refs == 0` 时才会调用 `wrap_ibv_dereg_mr`，把同一块大显存池上的反复子区间注册成本压到几乎为零。

### 4.2 问题 2：NCCL 怎样把 RC QP 拉到 `RTS`，并抹平 RoCEv2 与原生 IB 的差异？

在 [`src/transport/net_ib/connect.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L416-L552)（本地归档 [connect.cc](evidence/upstream/nccl/master-src-transport-net_ib-connect.cc-L416-L560.txt)）中，可以看到我们在 §3.2 推导的完整四态状态机与协议分支：

- **共享 PD + 独立 CQ**：`ncclIbInitCommDevBase`（`connect.cc:113-131`）在同一物理设备上以 `ibDev->pdRefs` 引用计数共享一个 `ibv_pd`，为每个通信器分配独立 `ibv_cq`。
- **`RESET → INIT`**：`ncclIbSenderQpsCreate`（[`connect.cc:725-785`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L725-L785)）创建 `IBV_QPT_RC` 队列对，发送侧 `maxRecvWorkRequest = 0`、`maxSendWorkRequest = 2 * NET_IB_MAX_REQUESTS`，随后由 `ncclIbQpInit` 切至 `IBV_QPS_INIT`。
- **`INIT → RTR`（RoCEv2 vs IB 分叉点）**：`ncclIbQpRtr`（`connect.cc:479-534`）设置 `path_mtu`、`dest_qp_num`、`rq_psn = 0`、`min_rnr_timer = 12`。若 `rtrAttr->linkLayer == IBV_LINK_LAYER_ETHERNET`（RoCEv2），强制置 `ah_attr.is_global = 1`，填入远端 `dgid`、本地 `sgid_index`、`hop_limit = 255` 和 QoS 流量类 `traffic_class = tc`（对应 IP DSCP，用于下一节的 PFC／ECN 队列映射）；若为同子网原生 IB，则直接用二层 `dlid` 寻址（跨子网才开启 GRH）。
- **`RTR → RTS`**：`ncclIbQpRts`（`connect.cc:536-552`）填入 `timeout`、`retry_cnt` 与 **`rnr_retry = 7`**（硬件无限 RNR 重试，防止短暂未及时补发 Recv WR 就把集合通信整条连接打挂）。

### 4.3 问题 3：接收端怎样把 GPU 目标地址和 `rkey` 传给发送端，又如何收尾 `RDMA_WRITE_WITH_IMM`？

这组源码揭示了 NCCL 最高明的两级单边流水设计（[`src/transport/net_ib/p2p.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L83-L615)，本地归档 [p2p.cc MultiSend](evidence/upstream/nccl/master-src-transport-net_ib-p2p.cc-L80-L273.txt)、[p2p.cc Irecv/PostFifo/Iflush](evidence/upstream/nccl/master-src-transport-net_ib-p2p.cc-L393-L615.txt)）：

1. **零字节 Recv WR 初始化**（[`src/transport/net_ib/common.cc:88`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L88)）：
   ```cpp
   recvComm->ibRecvWorkRequest = {.wr_id = NCCL_IB_RECV_WR_ID_DUMMY, .next = NULL, .sg_list = NULL, .num_sge = 0};
   ```
   正印证了 §3.3：**接收端 RQ 不挂任何数据缓冲区（`num_sge = 0`）**，纯粹为了承接 `IBV_WR_RDMA_WRITE_WITH_IMM` 带回的 32 位 `imm_data`！
2. **接收端发 CTS（Clear-To-Send）**：`ncclIbIrecv`（`p2p.cc:459-569`）先把零字节 `ibRecvWorkRequest` 投递到相关 QP 的 RQ，然后把本次接收缓冲区的 `(addr, rkeys[], nreqs, size, tag, idx)` 填进 32 字节对齐的 `struct ncclIbSendFifo`（[`common.h:279-286`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L279-L286)），由 `ncclIbPostFifo`（`p2p.cc:393-457`）用一条带 `IBV_SEND_INLINE` 的单边 **`IBV_WR_RDMA_WRITE`** 直接写进发送端主机内存的 `ctsFifo[slot]`！注意 `p2p.cc:415-441` 专门有一段长注释警示：**即便为了省开销用 Unsignaled WR 发送 CTS，也必须周期性（`slot == ctsQp->devIndex` 时）带上 `IBV_SEND_SIGNALED`**，否则 SQ 里的未确认条目永远不会排空，最终导致 SQ 溢出卡死——这一细节我们也在练习一中做了精确建模。
3. **发送端轮询 CTS 并组装 `IBV_WR_RDMA_WRITE_WITH_IMM`**：
   - `ncclIbIsend`（[`p2p.cc:275-391`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L275-L391)）在用户态直接轮询本机 `ctsFifo[slot][0].idx == fifoHead + 1`（零系统调用），拿到对端 `addr` 和 `rkeys[]` 后调用 `ncclIbMultiSend`（`p2p.cc:83-273`）：
   ```cpp
   // src/transport/net_ib/p2p.cc:140-159（节选，固定 SHA 351f33fd）
   uint32_t immData = comm->base.recvMatchingScheme == BY_ID ? (uint32_t)reqs[0]->id : reqs[0]->send.size;
   struct ibv_send_wr* lastWr = comm->wrs + nreqs - 1;
   if (nreqs > 1 ||
       (!(comm->base.remOooRq && comm->base.localOooRq) && comm->ar && reqs[0]->send.size > ncclIbArThreshold)) {
     // 多收或开启 Adaptive Routing 时，大块载荷先用 RDMA_WRITE，再用尾 WR 发 RDMA_WRITE_WITH_IMM
     lastWr++;
     ...
   }
   lastWr->wr_id = wr_id;
   lastWr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
   lastWr->imm_data = htobe32(immData);
   lastWr->next = NULL;
   lastWr->send_flags = IBV_SEND_SIGNALED;
   ```
   - 随后 `ncclIbTest`（[`p2p.cc:926-1003`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L926-L1003)）每次批量 `wrap_ibv_poll_cq(cq, 4, wcs, &wrDone)`；接收端在 `ncclIbCompletionEventProcess`（[`p2p.cc:853-887`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L853-L887)）中识别 `IBV_WC_RECV_RDMA_WITH_IMM`，用 `be32toh(wc->imm_data)` 还原发送字节数（或请求 ID）。
4. **一个容易被忽略的硬件保序细节——`ncclIbIflush`**：接收端收到 `IBV_WC_RECV_RDMA_WITH_IMM` CQE 时，通知 CQE 是写入 Host DRAM 的，而数据是作为 PCIe Posted Write 发往 GPU BAR1 的——在 Ampere 及更早架构（`cudaCompCap < 90`）上，当 CPU 看到 CQE 并唤醒 GPU Kernel 读取显存时，最后几个 PCIe 写事务可能还在 PCIe 桥缓中未对 GPU 可见！因此 [`src/graph/paths.cc:585-610`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L585-L610) 的 `ncclTopoNeedFlush` 要求 Ampere 及更早架构执行 `ncclIbIflush`（[`p2p.cc:571-615`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L571-L615)）——通过专门的本地回环 Flush QP 发起一次极小的 **`IBV_WR_RDMA_READ`** 回读刚写入的 GPU 显存，利用 PCIe 读必须等待先前所有 Posted Write 落盘的强序规则确保可见性；到 Hopper（`cudaCompCap >= 90`）在标准 PCIe 路径上硬件改进了该保序，默认设 `ncclTopoFlushNone` 省掉这一跳往返（C2C DataDirect 场景除外）。

### 4.4 问题 4：多 QP（`NCCL_IB_QPS_PER_CONNECTION`）与 `NCCL_IB_SPLIT_DATA_ON_QPS` 到底如何分工？

查阅 [`connect.cc:106-109`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L106-L109)、[`common.cc:23`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L23) 与 [`common.h:450-486`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L450-L486)（本地归档 [common.h](evidence/upstream/nccl/master-src-transport-net_ib-common.h-L447-L487.txt)），能看到**一条非常重要且很多旧博客已经过时的版本事实**：

- `NCCL_IB_QPS_PER_CONNECTION` 默认值为 `1`，合法范围 `[1, 128]`。
- **`NCCL_IB_SPLIT_DATA_ON_QPS` 在 NCCL `v2.32.7-1` 中默认值为 `0`！**（早期 NCCL 2.18 曾默认为 `1`。）
- 两者组合由 `ncclIbCommBaseGetNqpsPerRequest`（`common.h:463`）和 `ncclIbCommBaseGetQpForRequest`（`common.h:479`）精准控制：
  ```cpp
  *nQps = (baseComm->splitDataOnQps == 1) ? baseComm->nqps : baseComm->nDataQps;
  *outQpIndex = (id * nQps + qpIndex) % baseComm->nqps;
  ```
  - 当 `NCCL_IB_SPLIT_DATA_ON_QPS=0`（默认）：单条消息不切碎，仅走 `nDataQps`（单物理 NIC 时为 `1`）条 QP，但连续的请求 `id = 0, 1, 2, ...` 在全部 `nqps` 条 QP 间轮转（**消息级条带化**）。既获得了不同 QP 对应的不同 RoCEv2 UDP 源端口（打破 ECMP 哈希极化），又不会把一条 4 KiB 小消息拆成几份增加 WQE 和报头开销！
  - 当 `NCCL_IB_SPLIT_DATA_ON_QPS=1`：单条消息在 [`p2p.cc:186-197`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L186-L197) 被按设备权重和 `IB_WRITE_CHUNK_ALIGNMENT`（`128 B`）向上对齐切块，同时发往所有 `nqps` 条 QP。只适合单个通信步里只有极少巨型消息且需要单消息瞬时打散多条 Spine 链路的场景。

### 4.5 问题 5：什么时候 GPUDirect RDMA 会回退成主机中转？

在 [`src/graph/paths.cc:494-579`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L494-L579)（本地归档 [paths.cc](evidence/upstream/nccl/master-src-graph-paths.cc-L487-L610.txt)）与 [`src/include/graph.h:120-157`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L120-L157) 中，NCCL 将 GPU 到 NIC 的拓扑距离编码为递增整数：`PATH_LOC (0) < PATH_NVL (1) < PATH_NVB (2) < PATH_C2C (3) < PATH_PIX (4，同 PCIe Switch) < PATH_PXB (5，跨多级 PCIe Switch) < PATH_P2C (6) < PATH_PXN (7，借 NVLink 经邻居 GPU 出网卡) < PATH_PHB (8，经 CPU Root Complex) < PATH_SYS (9，跨 NUMA QPI/UPI/xGMI)`。

`ncclTopoCheckGdr` 默认将最大允许距离 `netGdrLevel` 设为 **`PATH_PXB`**（C2C 平台可放宽至 `PATH_P2C`），可由环境变量 **`NCCL_NET_GDR_LEVEL`** 覆盖。一旦实测 `distance > netGdrLevel`（例如双路服务器里 GPU 与网卡不在同一 PCIe Switch 下，或者跨了 CPU Root Complex 落到 `PATH_PHB`），`useGdr` 被置为禁用；紧接着 [`src/transport/net.cc:936-978`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L936-L978) 会把通道缓冲区分配在 **`NCCL_NET_MAP_HOSTMEM`**（`ncclCudaHostCalloc` 锁页主机内存）而非 `NCCL_NET_MAP_DEVMEM`（GPU HBM），整条连接静默退化回路径 B（Host-Bounce RDMA）！（注：`net.cc:937` 也保留了一个有意思的特例：`p != NCCL_PROTO_LL && resources->useGdr`，极小消息的 `LL` 协议即便开启 GDR 仍有意留在主机内存以利用 CPU/GPU 写合并轮询优势，大中消息 `SIMPLE`/`LL128` 才走 GPU HBM。）

## 5. 工程上怎样选择与验证

### 5.1 跨消息尺寸与跨链路速率的三路径定量对比（模型估算）

下表全部数值由 `code/run_answers.py` 基于统一解析模型算得（原始输出见 [results.json](evidence/runs/cpu/results.json)），属于**参数公开的解析模型估算，而非真实 RNIC／GPU 集群微基准实测**。基准参数：RoCEv2 IPv4、`PMTU = 4096 B`（含 L1 20 B 开销）、有效单向 PCIe Gen5 x16 带宽 `52 GB/s`、单核 Host `memcpy` `18 GB/s`、单核内核 TCP/IP 协议栈 `12 Gbps`（单连接上限 2 核收发）、GPUDirect RDMA 固定延迟 `2.2 + 2×0.5 = 3.2 us`、Host-Bounce 每侧额外 `3.2 us` 拷贝同步延迟、单消息未分块流水模型。

**表 1：400 Gbps 链路下不同消息尺寸的三路径性能与拷贝账本（模型估算）**

| 消息尺寸 | 路径 | 端到端 Host DRAM 载荷流量 | 端到端拷贝（GPU PCIe / CPU / NIC DMA） | 估算延迟（us） | 估算有效带宽（Gbps / GB/s） | 主瓶颈 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `4 KiB` | TCP/IP Socket | 32 KiB（8×） | 2 / 2 / 2（4 次 syscall/IRQ） | 43.38 | 0.76 / 0.09 | 内核 TCP 协议栈＋高基础延迟 |
| `4 KiB` | Host-Bounce RDMA | 16 KiB（4×） | 2 / 0 / 2（0 次） | 8.84 | 3.71 / 0.46 | 两次 GPU↔Host 拷贝与同步 |
| `4 KiB` | **GPUDirect RDMA** | **0 B** | **0 / 0 / 2（0 次）** | **3.28** | **9.98 / 1.25** | 固定协议延迟主导 |
| `64 KiB` | TCP/IP Socket | 512 KiB（8×） | 2 / 2 / 2（4 次） | 73.05 | 7.18 / 0.90 | 内核 TCP 协议栈 |
| `64 KiB` | Host-Bounce RDMA | 256 KiB（4×） | 2 / 0 / 2（0 次） | 12.46 | 42.09 / 5.26 | PCIe 主机中转串行化 |
| `64 KiB` | **GPUDirect RDMA** | **0 B** | **0 / 0 / 2（0 次）** | **4.54** | **115.55 / 14.44** | 延迟向线速过渡 |
| `1 MiB` | TCP/IP Socket | 8 MiB（8×） | 2 / 2 / 2（34 次） | 547.76 | 15.31 / 1.91 | 内核 TCP 协议栈 |
| `1 MiB` | Host-Bounce RDMA | 4 MiB（4×） | 2 / 0 / 2（0 次） | 70.32 | 119.29 / 14.91 | PCIe 主机中转串行化 |
| `1 MiB` | **GPUDirect RDMA** | **0 B** | **0 / 0 / 2（0 次）** | **24.59** | **341.12 / 42.64** | 逼近 400G 线速 |
| `16 MiB` | TCP/IP Socket | 128 MiB（8×） | 2 / 2 / 2（514 次） | 8,143.22 | 16.48 / 2.06 | 内核 TCP 协议栈（满线速需 32.68 核） |
| `16 MiB` | Host-Bounce RDMA | 64 MiB（4×） | 2 / 0 / 2（0 次） | 996.14 | 134.74 / 16.84 | PCIe 主机中转串行化 |
| `16 MiB` | **GPUDirect RDMA** | **0 B** | **0 / 0 / 2（0 次）** | **345.46** | **388.52 / 48.56** | **RoCEv2 线速（98.04% 帧效率）** |
| `64 MiB` | TCP/IP Socket | 512 MiB（8×） | 2 / 2 / 2（2,050 次） | 32,448.67 | 16.55 / 2.07 | 内核 TCP 协议栈 |
| `64 MiB` | Host-Bounce RDMA | 256 MiB（4×） | 2 / 0 / 2（0 次） | 3,958.76 | 135.62 / 16.95 | PCIe 主机中转串行化 |
| `64 MiB` | **GPUDirect RDMA** | **0 B** | **0 / 0 / 2（0 次）** | **1,372.25** | **391.24 / 48.90** | **RoCEv2 线速** |

> 模型边界提示：上表中 Host-Bounce RDMA 采用“单消息 D2H → RDMA → H2D 串行模型”；真实 NCCL 开启 `NCCL_STEPS=8` 环形分块流水线后，大消息（如 64 MiB）的 D2H、网口发送与 H2D 可以重叠，稳态吞吐会高于表中串行值，但若 GPU 与 NIC 共享同一 Root Complex 或内存通道，Host-Bounce 仍会吃掉双倍 PCIe／四倍 Host DRAM 带宽并触发严重的 CPU 内存总线争用。

**表 2：把网卡从 100 Gbps 升级到 200 / 400 Gbps（16 MiB 消息，模型估算）**

| 物理链路速率 | TCP/IP 估算带宽（满线速需 CPU 核） | Host-Bounce RDMA 估算带宽 | **GPUDirect RDMA 估算带宽** |
| ---: | ---: | ---: | ---: |
| `100 Gbps` | 16.48 Gbps（需 8.17 核） | 66.35 Gbps（8.29 GB/s） | **97.81 Gbps（12.23 GB/s）** |
| `200 Gbps` | 16.48 Gbps（需 16.34 核） | 100.28 Gbps（12.54 GB/s） | **195.16 Gbps（24.40 GB/s）** |
| `400 Gbps` | 16.48 Gbps（需 32.68 核） | 134.74 Gbps（16.84 GB/s） | **388.52 Gbps（48.56 GB/s）** |

结论非常尖锐：**只有消除内核协议栈并拿掉主机内存跳板（GPUDirect RDMA），花大价钱采购的 200G／400G 网卡才能近似线性地转化为有效训练带宽。**

### 5.2 多 QP 的甜蜜点与悬崖：ECMP 熵增 vs RNIC QPC 片上缓存抖动

调大 `NCCL_IB_QPS_PER_CONNECTION` 并非“越大越好”。正如 Kalia 等人在 USENIX ATC 2016 论文（笔记见 [paper-notes.md](evidence/paper-notes.md)）中揭示的 RNIC 微架构限制：网卡片上用于缓存活跃 **QPC（Queue Pair Context）** 和 **MTT** 的 SRAM 容量非常有限（通常仅数 MB，只够常驻数百至数千条活跃 QP）；一旦某张网卡承载的活跃 QP 总数

$$
N_{\mathrm{QP,active}} = N_{\mathrm{peers}} \times N_{\mathrm{channels}} \times Q_{\mathrm{per\_conn}}
$$

超过片上 QPC 缓存容量，每次轮转到不在片上的 QP，RNIC 就必须停下来发一次额外的 **PCIe DMA 读**，从主机内存 **ICM（Internal Context Memory）** 拉取上下文并驱逐旧条目——既拉高延迟，又和载荷抢占 PCIe 带宽。

以一张 400G RNIC 连接 `32` 个对端 rank、每对端 `4` 条通道（基础 `128` 条逻辑连接）、8 条 Spine ECMP 路径、片上 QPC 有效缓存 `512` 条为例（模型估算来自 [results.json](evidence/runs/cpu/results.json)）：

| `qps_per_conn` | 活跃 QP 总数 | ECMP 路径利用率 | QPC 缓存缺失率 | `4 MiB` 不拆包（`split=0`）延迟 / 带宽 | `4 MiB` 拆包（`split=1`）延迟 / 带宽 | `4 KiB` 不拆包（`split=0`）延迟 / 带宽 | `4 KiB` 拆包（`split=1`）延迟 / 带宽 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 128 | 65.00% | 0.0% | 134.24 us / 249.96 Gbps | 134.24 us / 249.96 Gbps | 2.73 us / 12.01 Gbps | 2.73 us / 12.01 Gbps |
| `2` | 256 | 79.19% | 0.0% | 110.65 us / 303.24 Gbps | 110.90 us / 302.56 Gbps | 2.71 us / 12.11 Gbps | 2.96 us / 11.08 Gbps |
| **`4`** | **512** | **87.63%** | **0.0%** | **100.25 us / 334.71 Gbps** | **101.00 us / 332.22 Gbps** | **2.70 us / 12.16 Gbps** | 3.45 us / 9.49 Gbps |
| `8` | 1,024 | 92.64% | 50.0% | 115.25 us / 291.14 Gbps | 121.91 us / 275.25 Gbps | 3.41 us / 9.61 Gbps | 10.08 us / 3.25 Gbps |
| `16` | 2,048 | 92.64% | 75.0% | 128.89 us / 260.34 Gbps | 148.40 us / 226.12 Gbps | 3.77 us / 8.69 Gbps | 23.32 us / 1.41 Gbps |
| `64` | 8,192 | 92.64% | 93.75% | 141.38 us / 237.33 Gbps | 239.86 us / 139.89 Gbps | 4.05 us / 8.10 Gbps | 52.59 us / 0.62 Gbps |

表格直观展示了两条黄金调优原则：
1. **甜蜜点在“ECMP 接近打散且总活跃 QP 未溢出 QPC 缓存”的位置**（本模型中为 `qps = 4`）：相比 `qps = 1` 带宽提升 **+33.9%**（`249.96 → 334.71 Gbps`）；但一旦盲目拉到 `qps = 64`，`93.75%` 的 QPC 缓存缺失反把吞吐压到比单 QP 还低（`237.33 Gbps`）。
2. **默认保持 `NCCL_IB_SPLIT_DATA_ON_QPS=0`（与 NCCL `v2.32.7-1` 一致）**：当消息很小（`4 KiB`）时，强开 `split=1` 不仅每多 1 条 QP 就要多发 1 次 WQE／Doorbell 和全套 RoCEv2 报头，在触发 QPC 缺失时还会把单消息的 ICM 缺失次数乘以 $Q$ 倍，让 `4 KiB` 延迟从 `4.05 us` 暴跌至 `52.59 us`！

### 5.3 生产集群 GPUDirect RDMA 与 RoCEv2 排障核对清单

上线或排障跨机训练性能骤降时，按以下 6 步逐项实测确认：

1. **确认 GDR 是否真正开启**：跑 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET`，查看 `Channel ... via NET/IB/.../GDRDMA`。若缺少 `/GDRDMA`，说明已回退 Host-Bounce，立刻检查第 2、3 项。
2. **确认 `dma-buf` 或 `nvidia-peermem` 可用**：优先核查内核版本与 CUDA 是否支持 `dma-buf`（`NCCL_DMABUF_ENABLE=1`），或检查 `lsmod | grep nvidia_peermem` 与 `/sys/module/nvidia_peermem/version`。
3. **确认 PCIe 拓扑与 ACS／IOMMU**：运行 `nvidia-smi topo -m` 核对每张 GPU 与绑定 NIC 是否为 `PIX`／`PXB`（非 `PHB`／`SYS`）；运行 `lspci -vvv` 确认 PCIe Switch 上 **`ACSCtl: SrcValid- ...`** 已全部关闭；核查内核启动参数开启 `iommu=pt` 或关闭 IOMMU 避免 DMAR 翻译开销；保持 `NCCL_IB_PCI_RELAXED_ORDERING=2`（自动开启 Relaxed Ordering，除非命中特定硬件版本勘误）。
4. **确认 PMTU 与 RoCEv2 GID**：运行 `ibv_devinfo -v` 核查 `active_mtu: 4096` 与 `link_layer: Ethernet`（RoCE）或 `InfiniBand`；运行 `show_gids` 确认 `NCCL_IB_GID_INDEX` 指向正确的 **RoCEv2 IPv4** 条目而非 RoCEv1。
5. **用 `perftest` 做独立底噪核验**：在跑 NCCL 前先用 `ib_write_bw -d mlx5_0 --use_cuda=0 -s 16777216 -q 4` 验证单卡 GPUDirect RDMA 能否跑满 ~95%+ 线速，把“硬件／驱动问题”和“NCCL／集合算法问题”彻底切开。
6. **观察错误计数器并衔接无损网络**：查看 `ethtool -S <iface>` 与 `/sys/class/infiniband/mlx5_0/ports/1/hw_counters/` 中的 `out_of_sequence`、`rnr_nak_retry_err`、`packet_seq_err` 与 `np_ecn_marked_roce_packets`。一旦硬件重传飙升，问题就进入下一节 [09.03 RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md)——因为 RDMA 网卡硬件卸载为了低延迟采用极简重传机制，对以太网丢包极其敏感，必须靠 PFC 流量暂停与 DCQCN／ECN 拥塞控制托底。

## 6. 代码练习

两道练习均仅使用 Python 标准库、可在普通 CPU 环境数毫秒内完成。起始骨架在 [code/exercises.py](code/exercises.py)，使用说明见 [code/README.md](code/README.md)。

### 练习一：实现 RDMA Verbs 状态机与数据路径模拟器

- **目标**：在 `code/exercises.py` 中补全 `VerbsFabricSimulator`，用纯 Python 内存字节数组模拟两台节点间的 RNIC 硬件数据路径与 Verbs 控制面，深入理解为什么 PD、MR、QP、CQ 的每一道检查都不可或缺。
- **输入与接口要求**：
  1. 支持 `add_node`、`alloc_buffer`（区分 `HOST_DRAM`、`GPU_HBM_DMABUF`、`GPU_HBM_PEERMEM`）、`alloc_pd`、`create_cq`。
  2. 实现 `reg_mr` 与 `dereg_mr`：按 `page_size` 对齐虚拟区间；维护同 PD 下的页对齐 **MR 缓存**（区间被已有缓存槽覆盖且权限满足时命中缓存并递增引用计数 `refs`，未命中时分配唯一 `lkey`／`rkey` 并计入冷注册耗时 `mr_miss_cost_us`；仅在 `refs == 0` 时真正注销）。
  3. 实现 RC QP 严格状态机：`create_qp`（`RESET`）→ `modify_qp_to_init`（`INIT`）→ `modify_qp_to_rtr`（`RTR`）→ `modify_qp_to_rts`（`RTS`），非法跳转或状态不符时抛出 `VerbsError`。
  4. 实现 `post_recv`、`post_send`、`step_qp`、`poll_cq`：
     - 完整支持 `SEND`、`RDMA_WRITE`（静默不碰对端 RQ／CQ）、`RDMA_WRITE_WITH_IMM`（支持 **0 字节 Recv WR** `sge=None`，并将 32 位 `imm_data` 送入对端 CQ）与 `RDMA_READ`；
     - 真实搬运字节并分别累计 `host_dma_bytes` 与 `gpu_p2p_dma_bytes`；
     - 正确处理故障并把 QP 置为 `ERR`：`lkey`／本地权限错报 `IBV_WC_LOC_PROT_ERR`；`rkey` 错、跨 PD、缺远端权限或地址越界报 `IBV_WC_REM_ACCESS_ERR` 且**绝不能修改远端内存**；对端 RQ 为空报 `IBV_WC_RNR_RETRY_EXC_ERR`；连续投递超过 `max_send_wr` 条 Unsignaled WR 未用 Signaled WR 排空时在 `post_send` 抛出 `VerbsError`。
- **验收条件**：运行 `unittest` 覆盖正常收发、0 字节 Recv + `RDMA_WRITE_WITH_IMM`、MR 缓存命中与引用计数、PD 隔离与上述全部错误态；通过 `mypy --strict` 与 `ruff check`。

<details>
<summary>详解与参考答案</summary>

- **解题思路**：
  1. **页对齐缓存查找（对应 NCCL `reg.cc:15-65`）**：先把 `addr` 向下掩码 `addr & ~(page_size - 1)`，计算覆盖尾字节所需页数 `pages`，仅在 `slot.pd_id == pd_id`、区间被完全包含且 `(slot.access & access) == access` 时命中复用，保证缓存命中绝不会绕过 PD 隔离或越权提权。
  2. **先校验、后写内存（硬件原子防护）**：在 `_exec_rdma_write` 中，必须先校验接收端 QP 的 `REMOTE_WRITE` 标志、校验 `rkey` 对应 MR 的 PD 与字节区间边界、再检查 `with_imm` 时 RQ 非空；任意一步失败立即把发送端 QP 切到 `ERR` 并写入错误 CQE，确保目标缓冲保持原值。
  3. **Unsignaled SQ 计数排空（对应 NCCL `p2p.cc:415-441`）**：每次 `post_send` 递增 `sq_outstanding`；当一条 `signaled=False` 的 WR 执行完毕时只递增 `sq_pending_unsignaled` 而不释放 `sq_outstanding`；直到一条 `signaled=True` 的 WR 完成，一次性把 `sq_pending_unsignaled + 1` 个槽位归还给 SQ。
- **完整参考实现**：[code/answers.py](code/answers.py)（`VerbsFabricSimulator` 类），单元测试见 [code/test_answers.py](code/test_answers.py)。
- **运行命令**：
  ```bash
  python3 -m unittest discover -s code -p "test_*.py" -v
  python3 code/run_answers.py --output-dir /tmp/sec0902-ex1
  ```
- **实测结果**（来自 [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
  - `3,862 B` GPUDirect `RDMA_WRITE_WITH_IMM`（0 字节 Recv WR）精确交付至远端 HBM，`imm_data = 3862`，`gpu_p2p_dma = (3862 B, 3862 B)`，`host_dma = 0 B`。
  - 1 次冷注册 + 99 次子区间缓存命中：总注册耗时 `64.80 us` vs 无缓存 `4,500.00 us`（**69.44×** 加速）。
  - 错误 `rkey` 返回 `IBV_WC_REM_ACCESS_ERR`、QP 转为 `ERR` 且远端哨兵字节未改动；越界写返回 `IBV_WC_REM_ACCESS_ERR`；未投递 RQ 返回 `IBV_WC_RNR_RETRY_EXC_ERR`；Unsignaled SQ 满溢被成功拦截。
- **常见错误**：
  - 在 `RDMA_READ` 路径忘了检查**本地** MR 的 `AccessFlag.LOCAL_WRITE`（因为 `RDMA_READ` 是把远端数据**写进**本地缓冲，缺 `LOCAL_WRITE` 在真实 HCA 上必报 `IBV_WC_LOC_PROT_ERR`）；
  - 缓存命中时忘了校验 `pd_id`，导致不同保护域误共享了同一把 `lkey`/`rkey`。

</details>

### 练习二：建立跨机数据路径账本、RoCEv2／IB 帧效率与多 QP 权衡分析器

- **目标**：在 `code/exercises.py` 中补全 `compute_wire_framing`、`evaluate_data_path` 与 `analyze_multi_qp_tradeoff`，定量回答“为什么 400 Gbps 必须用 GPUDirect RDMA”“MTU 从 4096 降到 1024 丢了多少带宽”以及“多 QP 在哪里遇到 QPC 缓存拐点”。
- **输入、输出与约束**：
  1. `compute_wire_framing(payload_bytes, protocol, pmtu_bytes, link_gbps, include_vlan, include_l1_wire_overhead)`：严格按 IB 规范计算 `RDMA_WRITE_WITH_IMM` 的拆包数、4 字节对齐填充 `padding_bytes`、L2／L1 字节开销、有效率及理论净带宽上限（注意 RETH 16 B 与 ImmDt 4 B 整条消息只出现一次，不随包数倍增）。
  2. `evaluate_data_path(path, msg_bytes, profile)`：输出三路径（`TCP_IP_SOCKET`、`HOST_BOUNCE_RDMA`、`GPUDIRECT_RDMA`）的拷贝数、系统调用／中断数、端到端 Host DRAM 载荷字节数、满线速所需 CPU 核数、估算延迟、估算带宽与瓶颈标签。注意 `HardwareProfile` 的严格单位约定：`link_gbps`／`tcp_stack_gbps_per_core` 以 **Gb/s** 计，而 `pcie_effective_gbytes_per_s`／`host_dram_copy_gbytes_per_s_per_core` 以 **GB/s** 计，并校验所有浮点参数为有限正数／非负数。
  3. `analyze_multi_qp_tradeoff(msg_bytes, qps_per_connection, split_data_on_qps, ...)`：在给定对端数、通道数、ECMP 路径数与 RNIC 片上 QPC 缓存条目数下，量化 ECMP 利用率、QPC 缓存缺失率、拆包额外 WQE 开销、ICM 缺失惩罚、有效延迟与吞吐（拆包模式需用 `divmod` 精确切分非整除字节数，避免高估封包开销）。
- **验收条件**：覆盖 `4 KiB..64 MiB` 与 `100/200/400 Gbps` 扫描，验证 `4096 B` 单包 RoCEv2 IPv4 L2 开销严格等于 `82 B`、L1 线速总字节严格等于 `4,198 B`；验证 3 路径严格延迟与带宽单调序；验证多 QP 在 `qps = 4` 达到峰值而在 `qps = 64` 显著跌落，且 `4 KiB` 下 `split=True` 劣于 `split=False`。

<details>
<summary>详解与参考答案</summary>

- **关键推导**：
  1. **单包 vs 多包报头不变式**：1 包 `ONLY_WITH_IMM` 携带 1 个 RETH（16 B）+ 1 个 ImmDt（4 B）；$K \ge 2$ 包中，第 1 包带 1 个 RETH、末包带 1 个 ImmDt、中间 $K-2$ 包均不带——因此两类情况的扩展头合计都是精确的 `20 B`。对 `4096 B`、`PMTU = 4096 B` 的 RoCEv2 IPv4：`L2 = 14 + 20 + 8 + 12 + 16 + 4 + 4 + 4 = 82 B`，再加 L1 `20 B`（8 B Preamble/SFD + 12 B IFG）得 `102 B`，总字节 `4,198 B`，L1 有效率 `97.57%`。
  2. **单位换算防踩坑**：网络速率 `*_gbps` 采用十进制 **Gb/s**（$1\,\mathrm{Gbps} = 10^9\,\mathrm{bit/s}$），总线与内存带宽 `*_gbytes_per_s`（如 `pcie_effective_gbytes_per_s`、`host_dram_copy_gbytes_per_s_per_core`）采用十进制 **GB/s**，切勿混写后缀导致 8 倍偏差；`msg_bytes` 与 `us` 组合时，`1 GB/s = 1,000 B/us`，有效带宽（Gbps）$= 8 \times \mathrm{msg\_bytes} / (\mathrm{latency\_us} \times 10^3)$。
  3. **多 QP 拆包对小消息的放大效应**：`split_data_on_qps=True` 时，单条消息被切成 $Q_{\mathrm{eff}} = \min(Q, \lceil L/128 \rceil)$ 段（以 `divmod(L, Q_eff)` 精确分配余数字节），每段不仅多一次 `wqe_post_overhead_us` 与独立首尾帧开销，还在溢出片上 QPC 缓存后把 ICM PCIe 缺失惩罚放大为 `Q_eff × miss_rate × icm_miss_penalty_us`。
- **完整参考实现**：[code/answers.py](code/answers.py)（`compute_wire_framing`、`evaluate_data_path`、`analyze_multi_qp_tradeoff`）与 [code/run_answers.py](code/run_answers.py)。
- **验证与结果位置**：全部 13 项单元测试在普通与 `-O` 优化模式下均以退出码 `0` 通过（[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)），静态检查与严格类型检查零告警（[ruff.txt](evidence/runs/ruff.txt)、[mypy.txt](evidence/runs/mypy.txt)），完整数值归档于 [results.json](evidence/runs/cpu/results.json)。
- **需要额外硬件验证的边界**：模型中的 PCIe 有效带宽、单核 TCP 速率、片上 QPC 缓存容量及 ICM 缺失罚时均为显式假设参数；真实集群（如 ConnectX-7 + H100/B200 配合不同交换机 ECMP 哈希种子）的精确拐点必须通过 `ib_write_bw` 和 `nccl-tests`（`all_reduce_perf`）在目标硬件上实测校准。

</details>

## 7. 面试官继续追问

| 层次 | 面试追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | RDMA 已经实现了内核旁路和零拷贝，为什么大模型训练里还非要强调 **GPUDirect RDMA**？ | 普通 RDMA 只免除了主机用户态与内核 `sk_buff` 之间的 CPU 拷贝和中断，但网卡默认仍只访问锁页 Host DRAM；训练梯度躺在 GPU HBM 里，没有 GDR 时每发一包仍要经过“GPU → Host DRAM → NIC → 网线 → NIC → Host DRAM → GPU”两次 PCIe 拷贝与 4× 主机内存访问，既吃满 PCIe 与 DDR 带宽又把延迟拉高数倍。GDR 让 RNIC 通过 PCIe BAR1 窗口和 `dma-buf`／`nvidia-peermem` 直接 P2P DMA 读写 GPU HBM，把主机内存数据拷贝降为 0。 |
| 基础解释 | `RDMA_WRITE`、`RDMA_WRITE_WITH_IMM` 和 `SEND/RECV` 到底有什么区别？为什么 NCCL 不用纯 `RDMA_WRITE` 也不用 `SEND/RECV`？ | `SEND/RECV` 要求接收端提前指定目标缓冲，不适合动态／用户注册显存偏移；纯 `RDMA_WRITE` 可以由发送端指定目标地址，但写完后对端 CQ 无任何通知，难以高效感知到达与消息长度；`RDMA_WRITE_WITH_IMM` 结合了两者优点——载荷按 `remote_addr` + `rkey` 直写远端 GPU HBM，同时把 32 位 `imm_data`（NCCL 用来传字节数或请求 ID）推进接收端 CQ，且接收端只需投递 **0 字节的 Recv WR**（`num_sge=0`），零数据拷贝、带轻量完成通知。 |
| 实现分析 | NCCL 在注册 GPU 显存 MR 时，Linux `dma-buf` 和旧的 `nvidia-peermem` 在内核里有什么本质区别？为什么 NCCL 还要自己做一套 `mrCache`？ | `nvidia-peermem` 依赖专有内核模块挂接 `ib_core` 的 peer-memory 回调；`dma-buf` 是 Linux 主线标准跨设备缓冲共享框架，NCCL 先调 CUDA `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)` 导出标准 `fd`，再调 `ibv_reg_dmabuf_mr` 交给驱动注册，无需闭源钩子模块。无论哪种方式，真实 MR 注册都要锁页并写入网卡 MTT/MPT，耗时数十微秒以上，因此 NCCL 在 `reg.cc` 中按物理设备维护页对齐、引用计数的有序 `mrCache`，子区间直接复用父 MR，仅在 `refs == 0` 时真正 `ibv_dereg_mr`。 |
| 实现分析 | 为什么 NCCL 在 `p2p.cc` 的 `ncclIbPostFifo` 里发 CTS 时，大多用 Unsignaled WR，但每轮必须定期塞一条 `IBV_SEND_SIGNALED`？又为什么在 Ampere 上收完 `RDMA_WRITE_WITH_IMM` 后还要再发一次 `IBV_WR_RDMA_READ`（`ncclIbIflush`）？ | 第一个问题：Verbs 规范中，Unsignaled Send WR 不会产生 CQE，但它占用的 SQ 槽位只有等到**后续某条 Signaled WR 的 CQE 被 poll 出来**才会连带释放；如果一直发 Unsignaled，SQ 很快填满且永远无法排空，导致连接永久卡死。第二个问题：CQE 写主机内存与载荷 PCIe Posted Write 写 GPU BAR1 走不同终点，在 Ampere 及更早 GPU 上存在 CPU 先看到 CQE 但数据尚未对 GPU 可见的竞态，`ncclIbIflush` 发一次小尺寸 `RDMA_READ` 强制按 PCIe 读冲刷前序写；Hopper（`cc >= 90`）标准 PCIe 路径硬件已消除该需求，默认关闭 flush。 |
| 方案选择 | 400G RoCEv2 集群跑 128 卡 AllReduce 发现单流跑不满，把 `NCCL_IB_QPS_PER_CONNECTION` 设为 1、4、16、64 各会怎样？`NCCL_IB_SPLIT_DATA_ON_QPS` 该开还是关？ | 设为 `1` 时单连接只有一个固定 UDP 源端口，在多 Spine ECMP 网络中极易发生哈希冲突极化；适度调到 `2~4` 可显著提升 ECMP 路径分散度且全卡活跃 QP 总数仍装得进 RNIC 片上 QPC SRAM 缓存；拉到 `16~64` 会令活跃 QP 溢出片上缓存，触发高频 PCIe ICM 读抖动（Kalia ATC'16），吞吐不升反降。在 NCCL `v2.32.7-1` 中 `NCCL_IB_SPLIT_DATA_ON_QPS` 默认 `0`（整条消息在 QP 间轮转），通常应保持 `0`，避免强开 `1` 把小消息切碎放大 WQE、报头和 QPC 缺失惩罚。 |
| 排障验证 | 线上新上架一批 8×H100 + 8×400G RoCE 机器，双机 `all_reduce_perf` 只有 18 GB/s（远低于期望的 ~45 GB/s），你按什么顺序 5 分钟定位根因？ | ① `NCCL_DEBUG=INFO` 先看通道是否带 `/GDRDMA`（排除因缺 `dma-buf`/`nvidia-peermem` 或 `NCCL_NET_GDR_LEVEL` 拓扑超限退化成 Host-Bounce）；② `nvidia-smi topo -m` + `lspci -vvv` 查 GPU/NIC 是否同 Switch（`PIX`/`PXB`）且 **PCIe ACS 已关闭**、内核启用 `iommu=pt`；③ `ibv_devinfo -v` 查 `active_mtu` 是否误落回 `1024` 而非 `4096`；④ 用 `ib_write_bw --use_cuda=0` 隔离验证单流底噪；⑤ 查 `ethtool -S`／`hw_counters` 中 `out_of_sequence`、`rnr_nak_retry_err` 和 ECN/PFC 计数，确认是否落入无损网络拥塞与重传（下一节 `09.03`）。 |

## 8. 适用范围与延伸

- **教学简化与证据边界**：
  - 练习一的 `VerbsFabricSimulator` 忠实实现了 PD 隔离、页对齐 MR 缓存与引用计数、RC 四态迁移、单双边语义、0 字节 Recv WR、错误态与 SQ 排空规则，但省略了底层 PSN 滑动窗口重传、SRQ（NCCL 亦未使用，见 `common.cc:205`）、ECE 协商与自适应路由（AR）乱序重排逻辑。
  - 练习二的全部延迟、吞吐、CPU 核数与多 QP 曲线均为显式参数化的**解析模型估算**，用于建立数量级直觉和定位主要瓶颈，**不是真实 ConnectX／H100 集群硬件实测**。
  - 本节未在具备真实 RDMA 网卡与 NVIDIA GPU 的机器上运行 `ib_write_bw` 或 `nccl-tests`，相关线上核验命令已作为操作指南列出。
- **前置与延伸阅读**：
  - 前置基础：[05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)、[09.01 机内互联拓扑：PCIe、NVLink 与 NVSwitch](../01-intranode-pcie-nvlink-nvswitch/README.md)。
  - 下一步问题：当我们用 GPUDirect RDMA 把 400 Gbps RoCEv2 线速全部灌进以太网交换机后，一旦多条 AllReduce 流在某个出端口瞬间拥塞丢包，RDMA 硬件的 Go-Back-N 重传为什么会把整条链路打崩？PFC（Priority Flow Control）、ECN（Explicit Congestion Notification）与 DCQCN 怎样联手打造“无损以太网”，又为何可能触发 PFC 死锁？请继续阅读下一节 [09.03 RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
