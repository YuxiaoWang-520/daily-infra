---
title: "机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "09-networking-and-rdma"
section: "01"
article_id: "09.01"
topics: [networking, pcie, nvlink, nvswitch, p2p, numa, pxb, pix, topology, nccl]
prerequisites: ["02.01", "05.02", "05.04"]
source_checked_at: "2026-12-02T16:25:00+08:00"
---

# 机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？

<!-- textbook-nav -->
> 所属章节：[第 9 章：集群互联、RDMA 网络与集合通信调优](../README.md) ｜ 本节编号：`09.01` ｜ 发布日期：`2026-12-02`
> 上一节：无（本章首节） ｜ 下一节：[RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在同一台 8 卡多路服务器上，任意两张 GPU 之间并不天然等价。物理上决定同机通信带宽的不是“都在一台机器里”，而是数据实际穿越的**互联层级（NVSwitch `NV#`、同 PCIe 交换机 `PIX`、跨多级交换机 `PXB`、跨 CPU Host Bridge `PHB`、跨 NUMA 互联 `SYS`）**以及是否允许 **GPUDirect P2P／RDMA**。在纯 PCIe Gen5 双路节点上，错误的 `TP=4` 跨 NUMA 交错放置或误开 PCIe ACS 会触发 P2P 回退到宿主机共享内存（`SHM`）并打满 CPU 间 UPI 链路，使同一块主板上的集合通信有效带宽相差 **10 倍以上**；而在 8 卡 NVSwitch 节点上，虽然机内 GPU 两两全二分对称，但 **GPU 与 NIC 的同交换机轨道对齐（rail-aligned `PIX`）**以及 NCCL 的 PXN 机制仍然决定了跨机 RDMA 是否绕开 CPU 与 UPI。读完本节后，你能独立读懂 `nvidia-smi topo -m`、用 NCCL 源码解释每一条传输路径选择，并定量评估 TP 放置与 GPU–NIC 亲和方案。

---

## 1. 从一个真实场景开始

在 [05.04 Tensor Parallel 线性层切分与通信位置](../../05-distributed-parallelism/04-tensor-parallel-linear/README.md) 中，我们推导出每个 Transformer 层在前向和反向各有两次 `TP` 维度的 `AllReduce`（总计每层 4 次）；在 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 中，我们证明了大小为 $P$ 的逻辑环对每张卡大小为 $S$ 的张量做一次 `AllReduce`，每条逻辑环边要搬运 $V_{\text{hop}} = 2 \cdot \frac{P-1}{P} \cdot S$ 的数据。

假设你在同一台 **8 卡双路 PCIe Gen5 服务器**（两颗 CPU Socket，每颗 CPU 下挂 4 张 GPU）上启动了一个 `DP=2 × TP=4` 的训练或推理作业，每次 `TP=4` 的 `AllReduce` 张量大小 $S = 128\text{ MiB}$（每条逻辑环边需发送 $1.5 \times 128 = 192\text{ MiB}$）。你只改了两个看似无害的配置：

1. **变更 A（排布顺序）**：原本按连续编号分配 `TP 组 0 = [GPU0, GPU1, GPU2, GPU3]`、`TP 组 1 = [GPU4, GPU5, GPU6, GPU7]`；某次调度脚本按偶奇或跨槽位交错分配成了 `[GPU0, GPU4, GPU1, GPU5]` 和 `[GPU2, GPU6, GPU3, GPU7]`。结果 `AllReduce` 耗时从约 `4.2 ms` 暴涨到近 `48.8 ms`（**吞吐暴跌超过 11 倍**）。
2. **变更 B（机房 BIOS 策略）**：运维为了统一虚拟化安全基线，在 BIOS 中打开了 **PCIe ACS（Access Control Services）**；虽然你保持了 `[GPU0, GPU1, GPU2, GPU3]` 的连续放置，且 `nvidia-smi topo -p2p p` 仍可能打印 `OK`，但实测同机 `AllReduce` 吞吐却瞬间跌去超过 5 倍。
3. **变更 C（换用 8 卡 HGX H100 NVSwitch 节点跑跨机训练）**：机内 `TP=4` 的耗时一举降到了 `0.54 ms` 级别，无论怎么排布 8 张卡顺序都几乎无差别；然而当你在容器里错误地只暴露了错位的网卡映射（把 Socket 0 上的 `GPU0..3` 绑定去走 Socket 1 的 `NIC4..7`）且禁用了 PXN 后，跨机 `DP` 梯度同步的节点出向带宽同样从接近 `384 GB/s` 暴跌到约 `33 GB/s`。

**本节唯一主问题**：**机内互联的物理层级（PCIe 树、NVLink／NVSwitch、CPU Root Complex、跨 NUMA 互联）与 GPUDirect P2P／RDMA 规则，是如何逐层决定两张 GPU 之间以及 GPU 与 NIC 之间的真实有效带宽与最优亲和放置的？**

---

## 2. 先补齐必要基础

不要急着背诵 `PIX`、`PXB`、`PHB`、`SYS` 这一串缩写。我们先从一个最小例子数清：**一根链路标称的带宽到底该怎么算？数据包究竟经过了哪些硬件节点？**

### 2.1 单向 vs 双向带宽、编码开销与有效吞吐

在硬件规格表和面试中，最容易踩的第一个坑就是**混淆双向原始速率和单向有效吞吐**。

- **全双工（Full-Duplex）**：PCIe 与 NVLink 都是全双工差分串行链路，每条通道（lane）内部有独立的发送（TX）线对和接收（RX）线对，可以**同时发送并接收**。
- **单向（Unidirectional）vs 双向（Bidirectional）**：
  - 如果一张 GPU 仅向另一张 GPU 发送张量，它只占用了自身的 TX 方向与对端的 RX 方向，上限受**单向带宽**约束。
  - 只有当两端**同时互相满速收发**时，收发速率相加才等于**双向带宽（$= 2 \times$ 单向带宽）**。
  - **常见误区澄清**：规格书常写“PCIe Gen5 x16 = `128 GB/s`”、“H100 NVLink = `900 GB/s`”，这两个数字都是**双向原始峰值**；若只看单向带宽，必须立刻除以 2，即 PCIe Gen5 x16 单向原始约 `64 GB/s`（扣编码后 `63.015 GB/s`）、H100 NVLink 单向原始 `450 GB/s`。
- **物理层线路编码开销（128b/130b）**：
  - PCIe Gen3／Gen4／Gen5 每传输 130 bit 物理符号承载 128 bit 有效数据（`2/130 ≈ 1.54%` 开销）。每 lane 的物理符号速率单位是 **GT/s（Gigatransfers per second）**。
  - 设 lane 数为 $W$（主流 GPU／高端网卡为 `x16`），每 lane 速率为 $R_{\text{GT/s}}$，则**十进制（$1\text{ GB} = 10^9\text{ B}$）单向物理层有效载荷带宽**为：
    $$\mathrm{BW}_{\text{raw, uni}} = \frac{W \times R_{\text{GT/s}} \times (128 / 130)}{8}\ \text{GB/s}$$
  - 代入 PCIe Gen5 x16（$W = 16$，$R = 32\text{ GT/s}$）：
    $$\mathrm{BW}_{\text{raw, uni}} = \frac{16 \times 32 \times 128 / 130}{8} = 63.015\ \text{GB/s},\qquad \mathrm{BW}_{\text{raw, bi}} = 126.031\ \text{GB/s}$$
- **协议封装开销与 NCCL 内部有效带宽口径**：
  - 物理层之上还有事务层包头（TLP header，通常 12–16 B 相对 128 B／256 B Max Payload Size）、数据链路层流控包（DLLP／ACK）与 DMA 调度开销。
  - 在本文核验的 NCCL `v2.32.7-1`（commit `351f33fd...`）`src/graph/topo.cc:637-649, 741-750` 中，NCCL 直接用公式 `bw = width * speed / 80.0` 为每代 PCIe 赋予**单向有效带宽**（约物理有效载荷的 `76.2%`），并为每代 NVLink 赋予单条有效单向带宽（`src/graph/topo.h:21-27, 315-324`）。

下表将 PCIe、NVLink／NVSwitch 与跨 Socket CPU 互联放在同一把尺子下对比（所有带宽均区分原始值与 NCCL 内部有效单向模型值）：

| 互联技术与规格 | 物理参数 | 单向原始载荷 | 双向原始载荷 | NCCL 内部有效单向模型值 | 来源定位 |
| --- | --- | --- | --- | --- | --- |
| PCIe Gen3 x16 | `8 GT/s × 16`，128b/130b | `15.754 GB/s` | `31.508 GB/s` | `12.0 GB/s` (`16×60/80`) | PCI-SIG；NCCL `topo.cc:644,749` |
| PCIe Gen4 x16 | `16 GT/s × 16`，128b/130b | `31.508 GB/s` | `63.015 GB/s` | `24.0 GB/s` (`16×120/80`) | PCI-SIG；NCCL `topo.cc:645,749` |
| PCIe Gen5 x16 | `32 GT/s × 16`，128b/130b | `63.015 GB/s` | `126.031 GB/s` | `48.0 GB/s` (`16×240/80`) | PCI-SIG；NCCL `topo.cc:646,749` |
| PCIe Gen6 x16 | `64 GT/s × 16`，PAM4／FLIT | `~121 GB/s` | `~242 GB/s` | `96.0 GB/s` (`16×480/80`) | PCI-SIG；NCCL `topo.cc:647,749` |
| NVLink Gen3（A100 SXM4） | `12` 条链路／卡 | `300 GB/s` | `600 GB/s` | `240.0 GB/s` (`12×20.0`) | NVIDIA A100；NCCL `topo.h:23` |
| NVLink Gen4（H100 SXM5） | `18` 条链路／卡 + 4×NVSwitch | `450 GB/s` | `900 GB/s` | `370.8 GB/s` (`18×20.6`) | NVIDIA DGX H100；NCCL `topo.h:24` |
| NVLink Gen5（B200 SXM） | `18` 条链路／卡 + 5th NVSwitch | `900 GB/s` | `1800 GB/s` | `721.8 GB/s` (`18×40.1`) | NVIDIA B200；NCCL `topo.h:26` |
| CPU 跨 Socket（Intel SKL／SRP／ERP UPI） | 双路 NUMA 间 SMP 互联 | 视平台配置 | 视平台配置 | `10.0 / 22.0 / 40.0 GB/s` | NCCL `topo.h:33-35` |
| CPU 跨 Socket（AMD Zen3/4／Zen5 xGMI） | 双路 NUMA 间 SMP 互联 | 视平台配置 | 视平台配置 | `24.0 / 32.0 GB/s` | NCCL `topo.h:30-31` |

> **第二个常见误区澄清：“既然 PCIe 和 NVLink 都是全双工，那把单向 Ring AllReduce 改成双向 2-Ring，带宽就能翻倍吗？”**
> **不能。** 在 [05.02](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 的单向环 `0 → 1 → 2 → 3 → 0` 中，每张卡在任意时刻**已经同时在用 TX 向右发、用 RX 从左收**——它的 TX 线对和 RX 线对都已 100% 满载！改成双向 2-Ring（顺时针发一半 $V_{\text{hop}}/2$，逆时针发一半 $V_{\text{hop}}/2$），两股发向不同邻居的数据依然都要从**同一张卡唯一的出口 TX 链路**离开，总量仍是 $V_{\text{hop}}/2 + V_{\text{hop}}/2 = V_{\text{hop}}$，单卡有效 `busbw` 上限仍然是单向有效带宽（例如 `48.0 GB/s` 或 `370.8 GB/s`），不会翻倍为双向峰值。双向环的工程价值在于平衡非对称链路、增加并发通道（channel）和降低小消息延迟，而不是突破单卡单向 TX 物理上限。我们在练习二的单元测试中也直接验证了这一点。

### 2.2 机内物理层次与 `nvidia-smi topo -m` 分类体系

一台典型的 8 卡双路服务器内部有两张相互正交的互联网络：

1. **PCIe 树形层次网络（所有服务器必有）**：
   - **CPU Socket 与 NUMA 节点**：双路服务器有 `CPU 0`（NUMA 0）和 `CPU 1`（NUMA 1），各自拥有本地内存控制器与 **PCIe Root Complex（根复合体／Host Bridge）**；两颗 CPU 之间通过跨 Socket 一致性总线（Intel **UPI／QPI** 或 AMD **Infinity Fabric／xGMI**）相连。
   - **PCIe Switch（PCIe 交换芯片，如 Broadcom PEX）**：因为 CPU 的原生 PCIe lane 数量有限，主板常把 CPU 的一条 x16 上行口接入一颗 PCIe Switch，再扇出给 2 张 GPU 和 2 张 RDMA NIC。**关键能力**：挂在同一颗 PCIe Switch 下的设备之间可以直接在交换芯片内部完成转发，**数据根本不需要上行到 CPU Root Complex**！
2. **NVLink／NVSwitch 正交高速平面（SXM 高端服务器配备）**：
   - 在 DGX／HGX H100 上，每张 H100 SXM5 除了插在 PCIe Gen5 树上用于和 CPU／NIC 通信之外，还有 18 条 4th-Gen NVLink 直接连到主板上独立的 **4 颗 4th-Gen NVSwitch 交换芯片**。
   - 这 4 颗 NVSwitch 构成一个**全二分无阻塞（non-blocking full-bisection）**交换矩阵：8 张 GPU 可以同时两两满速通信（每卡 `450 GB/s` 原始单向），完全绕开 PCIe 树和 CPU。

当你在一台 GPU 节点上执行 `nvidia-smi topo -m` 时，矩阵中每个单元格的缩写正是描述这两个设备之间**必须翻越的最高物理层级**（由近到远、由快到慢）：

- **`X`（Self）**：设备自身，对应 NCCL `PATH_LOC (0)`。
- **`NV#`（如 `NV12`、`NV18`）**：经 `#` 条绑定 NVLink 互联（直连或经 NVSwitch），对应 NCCL `PATH_NVL (1)`；若经 1 跳中间 GPU 中转 NVLink，NCCL 另细分为 `PATH_NVB (2)`。
- **`PIX`（Single PCIe Bridge／Switch）**：两设备共享**同一颗 PCIe Switch**，数据在交换芯片内部直接掉头，不经过 CPU。对应 NCCL `PATH_PIX (4)`。
- **`PXB`（Multiple PCIe Bridges）**：两设备跨越多颗级联 PCIe Switch（例如经上游聚合 PCIe Switch 互通），但**仍然不经过 CPU Host Bridge**。对应 NCCL `PATH_PXB (5)`。
- **`PHB`（PCIe Host Bridge）**：数据必须向上穿过 **CPU 内部的 PCIe Host Bridge（Root Complex）**才能到达同 Socket 下的另一颗 PCIe 根端口。对应 NCCL `PATH_PHB (8)`。
- **`NODE`（Same NUMA, Cross Host Bridge）**：`nvidia-smi` 用来细分“同一 NUMA 节点内跨不同 Host Bridge”的连接；NCCL 将同一 NUMA 节点建模为单个 `CPU` 顶点，因此与 `PHB` 统一归入 `PATH_PHB (8)`。
- **`SYS`（Cross-NUMA SMP Interconnect）**：两设备分属不同 CPU Socket，数据必须穿越 **UPI／QPI／xGMI** 跨路总线。对应 NCCL `PATH_SYS (9)`。

### 2.3 GPUDirect P2P、SHM 宿主机两跳，以及 PCIe ACS／IOMMU 的破坏力

两张同机 GPU 要传输显存数据，底层有两条完全不同的数据通路：

1. **GPUDirect P2P（Peer-to-Peer）直通**：
   - 源 GPU 通过 CUDA IPC 或 `cuMem` 映射直接拿到目标 GPU 的显存地址（经 NVLink 或 PCIe BAR1 窗口），**单跳直写（P2P Write）或直读（P2P Read）**到目标 GPU HBM，**完全不经过 CPU 内存**。
   - **为什么 PCIe 上偏好 P2P Write 而非 P2P Read？** 在 PCIe 协议中，写请求是 **Posted** 事务（发出去就继续流水线，无需阻塞等回复），而读请求是 **Non-Posted** 事务（必须等对端发回 Completion 包，受 RTT 延迟与读请求队列深度严重制约）。后面我们会在 NCCL 源码中亲眼看到：NCCL 默认仅在 Ampere (`sm_80`) + NVLink 上启用 `P2P_READ`，而在所有 PCIe 路径（及 Hopper／Blackwell 默认配置）上使用 `P2P_WRITE`。
2. **回退到 `SHM`（Shared Memory，宿主机内存两跳）**：
   - 一旦 P2P 被禁用或被判定不可用，NCCL 会退而求其次使用 `/dev/shm` 宿主机共享锁定内存作为中转站：
     $$\text{GPU}_{\text{src}}\text{ HBM} \xrightarrow{\text{DMA 写（经 PCIe / UPI）}} \text{Host RAM（接收端 NUMA 锁定内存）} \xrightarrow{\text{DMA 读（经 PCIe）}} \text{GPU}_{\text{dst}}\text{ HBM}$$
   - 这不仅让每字节数据**多走一遍 PCIe 并双倍消耗 Host DRAM 带宽**，还把原本应该留在 `SW0` 内部的 `PIX` 流量强行顶上了 `SW0 ↔ CPU0` 上行口，瞬间挤占同交换机其他流量！
3. **三大 P2P 杀手：默认 `NCCL_P2P_LEVEL=PXB`、Intel Host Bridge 64B TLP 与 PCIe ACS／IOMMU**：
   - **Host Bridge 默认禁 P2P**：许多服务器 CPU 的 Root Complex 对跨根端口 PCIe P2P 支持极差（例如 Intel CPU Root Complex 会把 GPU P2P 拆成 64 B 小包 TLP，导致有效带宽额外损失约 1/6，见后文 NCCL `INTEL_P2P_OVERHEAD`），甚至出现死锁或性能反不如 `SHM`。因此 NCCL **默认只允许到 `PATH_PXB`**，遇到 `PHB` 和 `SYS` 会主动放弃 P2P、回退到 `SHM`！
   - **PCIe ACS（Access Control Services）**：原本用于多租户虚拟机隔离，防止直通设备绕过 IOMMU 互相窥探内存。但只要 PCIe Switch 端口启用了 ACS Upstream Forwarding／Redirect，交换机就会拒绝在本地直接转发 `GPU0 → GPU1` 的 `PIX` 数据包，而是把每个包**强行重定向到 CPU Root Complex 过安检再绕回来**！这相当于把原本 `PIX`/`PXB` 的本地直通硬生生打回 `PHB` 甚至触发挂死。
   - **IOMMU（Intel VT-d／AMD-Vi）**：未开启透传模式（`iommu=pt`）时，每笔设备 DMA 都要走 IOMMU 页表翻译甚至拦截 P2P 地址映射。
   - **第三个常见误区澄清：“我跑了 `nvidia-smi topo -p2p p` 全是 `OK`，是不是说明 P2P 一定在高速跑？”**
     **不是！** `nvidia-smi topo -p2p p` 只反映驱动层是否认为硬件具备 P2P 能力，并不检查 `NCCL_P2P_LEVEL`（默认把 `PHB`/`SYS` 挡掉）、不检查 `NCCL_P2P_DISABLE=1`，也无法提前暴露硬件级 PCIe ACS 重定向造成的真实带宽腰斩或集合通信挂死。真正确认 P2P 生效，必须看 `NCCL_DEBUG=INFO` 日志中是 `via P2P/...` 还是 `via SHM/...`，并用 `p2pBandwidthLatencyTest` 或 `nccl-tests` 实测吞吐。

### 2.4 Rail-Aligned（轨道对齐）的 GPU–NIC PCIe 亲和性

机内拓扑不仅决定同机 `TP` 通信，还直接决定跨机 `DP`/`PP`/`EP` 的 RDMA 吞吐！

在 [下一节（09.02 RDMA 与 GPUDirect RDMA）](../02-rdma-verbs-qp-mr-gpudirect/README.md) 会深入 Verbs 与 QP／MR 细节；在机内物理层，**GPUDirect RDMA（GDR）**的核心要求只有一句话：**NIC 与 GPU 在 PCIe 拓扑上要足够近**。

- 如果 `NIC 0` 和 `GPU 0` 挂在**同一颗 PCIe Gen5 Switch（`SW0`，关系为 `PIX`）**下，`NIC 0` 可以直接通过 `SW0` 读写 `GPU 0` 的 HBM，**完全不占 `SW0 ↔ CPU0` 上行口，也不碰 UPI**。8 张 GPU 各自配对同交换机的 `NIC 0..7`（对应集群网络中的 8 条物理轨道 Rail 0..7），这就是 DGX／HGX H100 的 **Rail-Aligned（轨道对齐）**设计：8 路 400 Gb/s NIC 并发出向时，机内有效总出向带宽可达 $8 \times 48.0 = 384.0\text{ GB/s}$，跨 UPI 流量为 `0`。
- 如果把 `GPU 0..3` 错误绑定给了另一颗 CPU 下的 `NIC 4..7`（关系为 `SYS`）：
  - 在纯 PCIe 节点上，因为 `PATH_SYS > NCCL_NET_GDR_LEVEL（默认 PXB）`，NCCL **直接关闭 GDR**，全部流量被迫经宿主机内存两跳并挤爆 4 路并发的 `CPU0 ↔ CPU1` UPI（`22.0 GB/s`）！
  - 在 NVSwitch 节点上，NCCL 启动独门绝技 **PXN（PCIe × NVLink，`PATH_PXN`）**：让 `GPU 0` 先借道 `370.8 GB/s` 的 NVLink 把数据交给与 `NIC 4` 同在 `SW2` 下的 `GPU 4`，再由 `GPU 4` 通过本地 `PIX` GDR 发出——用极快的内网绕过极慢的 CPU／UPI！

---

## 3. 用具体例子走一遍

现在我们把第 1 节的 8 卡双路服务器完整画出来，并亲手推演每个设备对的拓扑关系、传输决策与物理链路争用。

### 3.1 8 卡双路服务器双平面物理拓扑图

下图统一展示了本节的基准 8 卡双路服务器（[可重建 Mermaid 图源](figures/intranode-topology.mmd)）：上半部分是所有服务器都具备的**双路 PCIe Gen5 树与 8 网卡轨道对齐拓扑**（两颗 CPU 下共 4 颗 PCIe Gen5 Switch，每颗 Switch 下挂 2 张 GPU + 2 张 400G NIC）；下半部分是 HGX／DGX H100 额外叠加的**正交 4 × 4th-Gen NVSwitch 满二分高速平面**。

```mermaid
flowchart TB
    subgraph S0["Socket 0 (NUMA 0)"]
        CPU0["CPU 0 (PCIe Root Complex / Host Bridge)"]
        SW0["PCIe Gen5 Switch 0 (PIX 域)"]
        SW1["PCIe Gen5 Switch 1 (PIX 域)"]
        G0["GPU 0"]
        G1["GPU 1"]
        N0["NIC 0 (400G Rail 0)"]
        N1["NIC 1 (400G Rail 1)"]
        G2["GPU 2"]
        G3["GPU 3"]
        N2["NIC 2 (400G Rail 2)"]
        N3["NIC 3 (400G Rail 3)"]

        CPU0 <-->|"PCIe Gen5 x16 (48 GB/s 有效单向)"| SW0
        CPU0 <-->|"PCIe Gen5 x16 (48 GB/s 有效单向)"| SW1
        SW0 <--> G0
        SW0 <--> G1
        SW0 <--> N0
        SW0 <--> N1
        SW1 <--> G2
        SW1 <--> G3
        SW1 <--> N2
        SW1 <--> N3
    end

    subgraph S1["Socket 1 (NUMA 1)"]
        CPU1["CPU 1 (PCIe Root Complex / Host Bridge)"]
        SW2["PCIe Gen5 Switch 2 (PIX 域)"]
        SW3["PCIe Gen5 Switch 3 (PIX 域)"]
        G4["GPU 4"]
        G5["GPU 5"]
        N4["NIC 4 (400G Rail 4)"]
        N5["NIC 5 (400G Rail 5)"]
        G6["GPU 6"]
        G7["GPU 7"]
        N6["NIC 6 (400G Rail 6)"]
        N7["NIC 7 (400G Rail 7)"]

        CPU1 <-->|"PCIe Gen5 x16 (48 GB/s 有效单向)"| SW2
        CPU1 <-->|"PCIe Gen5 x16 (48 GB/s 有效单向)"| SW3
        SW2 <--> G4
        SW2 <--> G5
        SW2 <--> N4
        SW2 <--> N5
        SW3 <--> G6
        SW3 <--> G7
        SW3 <--> N6
        SW3 <--> N7
    end

    CPU0 <-->|"跨 Socket UPI / xGMI (SYS: 22 GB/s 有效单向)"| CPU1

    subgraph NVF["正交高速互联平面：4 x 4th-Gen NVSwitch (H100 SXM 满二分无阻塞)"]
        NVS["NVSwitch Fabric (每卡 18 x NVLink 4.0 = 450 GB/s 原始单向 / 370.8 GB/s NCCL 有效单向)"]
    end

    G0 <==> NVS
    G1 <==> NVS
    G2 <==> NVS
    G3 <==> NVS
    G4 <==> NVS
    G5 <==> NVS
    G6 <==> NVS
    G7 <==> NVS
```

> **变体说明**：如果主板在 `CPU0` 与 `SW0`/`SW1` 之间额外增加一颗根级 PCIe Switch（`SW_S0`），让 `SW0` 与 `SW1` 通过 `SW_S0` 互通而不穿过 `CPU0`，那么 `GPU0 ↔ GPU2` 的路径就会从 `PHB` 升级为 `PXB`（下文表格同时对比 `PHB` 型与 `PXB` 型双路 PCIe 节点）。

### 3.2 亲手读懂 `nvidia-smi topo -m` 矩阵

对上面两种服务器（**无 NVSwitch 的纯 PCIe PHB 机** vs **带 4×NVSwitch 的 HGX H100**），由本节练习一代码 [answers.py](code/answers.py) 自动生成的 `nvidia-smi topo -m` 矩阵（摘自实际运行输出 [results.json](evidence/runs/cpu/results.json)）对比如下：

**情况 A：纯 PCIe Gen5 双路服务器（`SW0`/`SW1` 直连 `CPU0`，`SW2`/`SW3` 直连 `CPU1`）**

```text
      GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 NIC0 NIC4
GPU0     X  PIX  PHB  PHB  SYS  SYS  SYS  SYS  PIX  SYS
GPU1   PIX    X  PHB  PHB  SYS  SYS  SYS  SYS  PIX  SYS
GPU2   PHB  PHB    X  PIX  SYS  SYS  SYS  SYS  PHB  SYS
GPU3   PHB  PHB  PIX    X  SYS  SYS  SYS  SYS  PHB  SYS
GPU4   SYS  SYS  SYS  SYS    X  PIX  PHB  PHB  SYS  PIX
GPU5   SYS  SYS  SYS  SYS  PIX    X  PHB  PHB  SYS  PIX
GPU6   SYS  SYS  SYS  SYS  PHB  PHB    X  PIX  SYS  PHB
GPU7   SYS  SYS  SYS  SYS  PHB  PHB  PIX    X  SYS  PHB
NIC0   PIX  PIX  PHB  PHB  SYS  SYS  SYS  SYS    X  SYS
NIC4   SYS  SYS  SYS  SYS  PIX  PIX  PHB  PHB  SYS    X
```

**情况 B：8 卡 HGX／DGX H100（叠加 NVSwitch，每卡 18 条 NVLink 4.0）**

```text
      GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 NIC0 NIC4
GPU0     X NV18 NV18 NV18 NV18 NV18 NV18 NV18  PIX  SYS
GPU1  NV18    X NV18 NV18 NV18 NV18 NV18 NV18  PIX  SYS
GPU2  NV18 NV18    X NV18 NV18 NV18 NV18 NV18  PHB  SYS
GPU3  NV18 NV18 NV18    X NV18 NV18 NV18 NV18  PHB  SYS
GPU4  NV18 NV18 NV18 NV18    X NV18 NV18 NV18  SYS  PIX
GPU5  NV18 NV18 NV18 NV18 NV18    X NV18 NV18  SYS  PIX
GPU6  NV18 NV18 NV18 NV18 NV18 NV18    X NV18  SYS  PHB
GPU7  NV18 NV18 NV18 NV18 NV18 NV18 NV18    X  SYS  PHB
NIC0   PIX  PIX  PHB  PHB  SYS  SYS  SYS  SYS    X  SYS
NIC4   SYS  SYS  SYS  SYS  PIX  PIX  PHB  PHB  SYS    X
```

**一眼看透矩阵的“30 秒体检法”**：
1. **看 GPU×GPU 子块**：若全块是 `NV18`／`NV12`，说明拥有全二分 NVSwitch 平面，8 卡内部任意切分 `TP=2/4/8` 带宽几乎一致；若呈现 `2×2` 的 `PIX` 小方块套 `4×4` 的 `PXB`/`PHB` 大方块、外围全 `SYS`，则属于典型的双路 PCIe 树，**切 `TP=4` 时必须把 4 张卡锁死在同一个 `4×4` NUMA 方块内**！
2. **看 GPU×NIC 子块**：核对每张 GPU 是否至少对应一张标为 `PIX`（或 `PXB`）的本地 NIC。注意在情况 B 中，即便 GPU 之间全是 `NV18`，**`GPU0 ↔ NIC4` 依然是 `SYS`**——因为 NIC 挂在 PCIe 树上，并不直接接入 NVSwitch！

### 3.3 一步步手算：为什么同一块主板 `TP=4` 带宽能差 11.6 倍？

固定统一建模口径（采用 NCCL `v2.32.7-1` 内部有效单向常数：`PCIe Gen5 x16 = 48.0 GB/s`、`Intel SRP UPI = 22.0 GB/s`、`H100 18×NVLink = 370.8 GB/s`，并为 `SHM` 宿主机内存二次拷贝设置显式教学效率系数 `0.75`；十进制 `1 GB = 10^9 B`）。

设两套 `TP=4` 副本同时在 8 卡节点上执行 `S = 128 MiB`（`134,217,728 B`）的单向 Ring AllReduce。按 [05.02](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 公式，每条逻辑环边发送量为：

$$V_{\text{hop}} = 2 \cdot \frac{4 - 1}{4} \cdot 128\text{ MiB} = 192\text{ MiB} = 201,326,592\text{ B} \approx 0.201327\text{ GB}$$

1. **方案一：级联 `PXB` 双路 PCIe 机 + 同 Socket 连续放置（`[0,1,2,3]` 与 `[4,5,6,7]`）**
   - 拆解 Socket 0 的 4 条逻辑环边：
     - `GPU0 → GPU1`：经 `SW0`（`PIX`，P2P，占 `GPU0→SW0` 与 `SW0→GPU1` 各 1 路流）。
     - `GPU1 → GPU2`：经 `SW0 → SW_S0 → SW1`（`PXB`，P2P，占每条有向物理边各 1 路流）。
     - `GPU2 → GPU3`：经 `SW1`（`PIX`，P2P）。
     - `GPU3 → GPU0`：经 `SW1 → SW_S0 → SW0`（`PXB`，P2P）。
   - Socket 1 的 `[4,5,6,7]` 完全镜像。
   - **数物理边并发流数**：所有被经过的有向物理边上**并发流数均为 `1`**，跨 UPI 流量 **`0 MiB`**，全部 8 条逻辑边走 P2P！
   - 瓶颈链路速率 = `48.0 GB/s`，`AllReduce` 耗时：
     $$T = \frac{0.201326592\text{ GB}}{48.0\text{ GB/s}} = 4.1943\text{ ms},\qquad \text{busbw} = 48.0\text{ GB/s},\qquad \text{algbw} = 32.0\text{ GB/s}$$
2. **方案二：同一台 `PXB` 双路 PCIe 机 + 跨 Socket 交错放置（`[0,4,1,5]` 与 `[2,6,3,7]`）**
   - 看看这 8 条逻辑环边发生了什么灾难：
     - 组 0：`0→4`、`1→5` 向右跨 UPI（`CPU0 → CPU1`），`4→1`、`5→0` 向左跨 UPI（`CPU1 → CPU0`）；
     - 组 1：`2→6`、`3→7` 向右跨 UPI（`CPU0 → CPU1`），`6→3`、`7→2` 向左跨 UPI（`CPU1 → CPU0`）。
   - **双重打击**：
     1. 8 条边全部是 `PATH_SYS > NCCL_P2P_LEVEL(PXB)`，**100% 回退为 `SHM` 宿主机内存两跳**；
     2. 单根 `CPU0 → CPU1` UPI（`22.0 GB/s`）上同时压着 **4 路并发流**（总跨 UPI 流量 $8 \times 192 = 1536\text{ MiB}$）！
   - 即使按纯链路平分，每路流仅剩 $22.0 / 4 = 5.5\text{ GB/s}$；叠加 `SHM` 二次拷贝效率因子 `0.75`，有效 `busbw` 跌至 **`4.125 GB/s`**（`algbw = 2.75 GB/s`），耗时飙升至 **`48.8064 ms`**——相比同一块主板上的方案一慢了 **`11.64×`**！
3. **方案三：保持连续放置，但在 BIOS 中打开 PCIe ACS**
   - `GPU0 → GPU1`（原本 `PIX`）和 `GPU1 → GPU2`（原本 `PXB`）全部被 ACS 重定向到 `CPU0` Host Bridge，退化为 `PHB` 进而触发 `SHM` 回退。
   - 结果 Socket 0 的全部 4 条环边统统挤向唯一的上行边 `SW_S0 → CPU0`（`48.0 GB/s` 上压着 **4 路并发流**），每路流仅剩 $(48.0 / 4) \times 0.75 = 9.0\text{ GB/s}$，耗时飙升至 **`22.3696 ms`**（**慢了 `5.33×`**）。
4. **方案四：换用 8 卡 HGX H100 NVSwitch**
   - 无论连续放置还是交错放置，8 条环边全部走 `GPU_i → NVS0 → GPU_j`（`NVL`，每条 `GPU ↔ NVS0` 边仅 1 路流，带宽 `370.8 GB/s`，`0 MiB` 跨 UPI）。
   - 耗时仅 $0.201326592 / 370.8 = 0.5430\text{ ms}$（`busbw = 370.8 GB/s`、`algbw = 247.2 GB/s`），比纯 PCIe 错配方案快 **`89.9×`**！

---

## 4. 从原理走到当前代码

上面每条判断规则都不是经验口诀，而是写死在 NCCL 源码里的精确逻辑。本节直接核验 **NVIDIA NCCL 官方仓库 `origin/master` 的固定 commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`**（对应合并发布 tag `v2.32.7-1`，本地拉取时间 `2026-12-02T15:23:12+08:00`；全部摘录与 `LICENSE.txt` 归档于 [evidence/upstream/nccl/](evidence/upstream/nccl/)）。

阅读每段源码前，我们先明确它要回答前文的哪一个具体问题。

### 4.1 问题一：NCCL 用什么数据结构表示拓扑与路径等级？

NCCL 将机内硬件抽象成一张带权有向图 `ncclTopoSystem`，节点类型定义在 [`src/graph/topo.h:47-56`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.h#L47-L56)（`GPU`、`PCI`、`NVS`、`CPU`、`NIC`、`NET`、`DEV` 等，[本地归档](evidence/upstream/nccl/master-src-graph-topo.h-L19-L92.txt)），而**路径距离等级**按“数值越小越近”严格排序定义在 [`src/include/graph.h:119-158`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L119-L158)（[本地归档](evidence/upstream/nccl/master-src-include-graph.h-L119-L160.txt)）：

```c
// src/include/graph.h:119-158 (commit 351f33fd087e0c4d0cfb99f1c61dc13da7996c28)
#define PATH_LOC 0   // Local (myself)
#define PATH_NVL 1   // Connection traversing NVLink (含 NVSwitch)
#define PATH_NVB 2   // Connection through NVLink using an intermediate GPU
#define PATH_C2C 3   // Connection through C2C
#define PATH_PIX 4   // Connection traversing at most a single PCIe bridge
#define PATH_PXB 5   // Connection traversing multiple PCIe bridges (no Host Bridge)
#define PATH_P2C 6   // GPU <-> NIC via C2C to CPU + PCIe to NIC
#define PATH_PXN 7   // GPU <-> NIC via an intermediate NVLink-connected GPU
#define PATH_PHB 8   // Connection traversing PCIe as well as a PCIe Host Bridge (CPU)
#define PATH_SYS 9   // Connection traversing PCIe + SMP interconnect (QPI/UPI)
#define PATH_NET 10  // Connection through the network
#define PATH_DIS 11  // Disconnected
```

而在构造图的边权时：
- **PCIe 边权**（[`src/graph/topo.cc:637-649, 741-750`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L729-L795)，[本地归档](evidence/upstream/nccl/master-src-graph-topo.cc-L729-L795.txt)）：读取 Linux sysfs 的 `link_width` 和 `link_speed`，查 `kvDictPciGen`（单位 `100 Mbps/lane`：Gen3=`60`、Gen4=`120`、Gen5=`240`、Gen6=`480`），计算 `bw = width * speed / 80.0`，因此 Gen5 x16 精确对应 `48.0 GB/s`。
- **NVLink／NVSwitch 边权**（[`src/graph/topo.cc:925-985`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L925-L985)，[本地归档](evidence/upstream/nccl/master-src-graph-topo.cc-L925-L985.txt)）：根据计算能力调用 `ncclTopoNVLinkBw`（`sm_80`=`20.0`、`sm_90`=`20.6`、`sm_100`=`40.1 GB/s`），若对端为 NVSwitch 则将各 GPU 的 `DEV` 节点连接到共享的逻辑 `NVS` 节点，边权为 `count * nvlBw`。

### 4.2 问题二：NCCL 如何自动判断两个设备是 `NVL`、`PIX`、`PXB`、`PHB` 还是 `SYS`？

答案在 [`src/graph/paths.cc:52-148`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L52-L148) 的 `ncclTopoSetPaths`（[本地归档](evidence/upstream/nccl/master-src-graph-paths.cc-L52-L148.txt)）。它从每个目标节点出发做广度松弛，核心只有 15 行代码：

```c
// src/graph/paths.cc:98-114 (commit 351f33fd087e0c4d0cfb99f1c61dc13da7996c28)
int newType = link->type == LINK_NET ? LINK_LOC : link->type;
// Differentiate between one and multiple PCI switches
if (node->type == PCI && remNode->type == PCI) newType = PATH_PXB;
// Consider a path going through the CPU as PATH_PHB
if (link->type == LINK_PCI && (node->type == CPU || link->remNode->type == CPU)) newType = PATH_PHB;
// Set 1 hop NVLink as NVB.
if (node->type == DEV && path->type == PATH_NVL && newType == PATH_NVL && path->count == pathMaxLength)
  newType = PATH_NVB;
newType = std::max(path->type, newType);

// Update if better path type, OR same type with higher bw, OR same type/bw with strickly fewer hops.
if (newType < remPath->type || (newType == remPath->type && remPath->bw < bw) ||
    (newType == remPath->type && remPath->bw == bw && remPath->count > (path->count + 1))) {
```

看懂这四条升级规则，你就彻底看透了拓扑分类器：
1. 只经过 1 颗 `PCI` Switch 时，边都是 `DEV ↔ PCI` 或 `PCI ↔ NIC`，`newType` 保持 `LINK_PCI = PATH_PIX (4)`；
2. 一旦经过 `PCI ↔ PCI` 边（级联多颗交换机），立刻升级为 `PATH_PXB (5)`；
3. 一旦经过 `PCI ↔ CPU` 边（触碰 Host Bridge），立刻升级为 `PATH_PHB (8)`；
4. 一旦经过 `CPU ↔ CPU` 的 `LINK_SYS` 边，立刻升级为 `PATH_SYS (9)`；
5. 全程取 `max(path->type, newType)` 作为路径最弱环节等级，取 `min(path->bw, link->bw)` 作为瓶颈带宽，并严格按照 **`(路径等级升序, 瓶颈带宽降序, 跳数升序)`** 的字典序松弛最优解！（注：因为三元组沿路径扩展单调不减，本节练习一的 Python 实现用标准堆优化 Dijkstra 即可保证全局精确最优。）

### 4.3 问题三：为什么 `PHB`/`SYS` 默认不走 P2P？P2P 失败后如何精确回退到 `SHM`？

完整的决策链分布在 4 个文件里，首尾严密相扣：

1. **环境变量与默认门限**（[`src/graph/paths.cc:264-462`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L264-L462)，[本地归档](evidence/upstream/nccl/master-src-graph-paths.cc-L264-L462.txt)）：
   - `ncclTopoCheckP2p` 第 383 行明确写着：
     ```c
     // By default don't use P2P across CPU Host Bridges and further apart
     int p2pLevel = PATH_PXB;
     ```
     仅在 AMD x86 且设备数 `<= 2` 时放宽到 `PATH_SYS`（第 388–389 行）。
   - 接着调用 `ncclGetUserP2pLevel(&p2pLevel)`：若 `NCCL_P2P_DISABLE=1`，直接将 `p2pLevel` 压死为 `PATH_LOC`；否则按 `NCCL_P2P_LEVEL` 覆盖。
   - 第 395 行判断 `if (path->type <= p2pLevel) *p2p = 1;`；随后（第 404–439 行）再核对 `ncclNvmlDevicePairs[d1][d2]` 的 `p2pStatusRead` 和 `p2pStatusWrite` 是否都等于 `NVML_P2P_STATUS_OK`。若任一失败（如硬件／ACS／IOMMU 阻断），`*p2p` 被清零（对 NVLink 连接甚至直接报错退出，提示检查硬件或设置 `NCCL_IGNORE_DISABLED_P2P=1`）。
2. **`p2pRead` vs `p2pWrite`**（[`src/graph/paths.cc:441-445`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L441-L445) 与 [`src/transport/p2p.cc:340-356, 403-455`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L403-L455)，[本地归档](evidence/upstream/nccl/master-src-transport-p2p.cc-L403-L455.txt)）：
   - 默认只有当 `path->type == PATH_NVL` 且双方均为 Ampere（`cudaCompCap == 80`）时才把 `*read = 1`（`NCCL_P2P_READ`）；其他情况（包括全部 PCIe P2P 以及 Hopper／Blackwell 默认路径）一律走 `NCCL_P2P_WRITE`（可由 `NCCL_P2P_READ_ENABLE` 覆盖）。
3. **传输层回退链**（[`src/transport.cc:15-45`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport.cc#L15-L45)、[`src/transport/p2p.cc:129-215`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L129-L215)、[`src/transport/shm.cc:53-84`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/shm.cc#L53-L84)）：
   - `ncclTransports[]` 固定按 `{ &p2pTransport, &shmTransport, &netTransport, &collNetTransport }` 顺序注册。
   - `selectTransport` 依次探测 `canConnect`：先调 `p2pCanConnect`（校验 `ncclTopoCheckP2p`、`ncclTopoCheckNet` 和 `cudaDeviceCanAccessPeer`）；返回 `0` 后自动顺延至 `shmCanConnect`（校验 `NCCL_SHM_DISABLE != 1`、同 `hostHash`、同 `/dev/shm` 的 `shmDev`）。
   - 更妙的是，在 [`src/graph/paths.cc:776-787`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L776-L787)（[本地归档](evidence/upstream/nccl/master-src-graph-paths.cc-L734-L878.txt)）中，只要某对 GPU 的 `p2p == 0`，NCCL 会主动调用 `addInterStep(system, CPU, cpu, GPU, p, GPU, g)` 把它们在拓扑图里的路径**显式改道经过接收端本地 CPU**——这样后续的环／树图搜索在扣减链路带宽时，就能把 `SHM` 对 `SW ↔ CPU` 上行口和 UPI 的真实拥塞全部算进去！
4. **Intel Root Complex 64B TLP 惩罚**（[`src/graph/topo.h:42-44`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.h#L42-L44) 与 [`src/graph/search.cc:88-91`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L81-L120)，[本地归档](evidence/upstream/nccl/master-src-graph-search.cc-L81-L120.txt)）：
   - 即使用户手动放开 `NCCL_P2P_LEVEL=PHB`，在图搜索 `followPath` 中，只要 `PATH_PHB` 经过 Intel x86 CPU，每字节流量会按 `INTEL_P2P_OVERHEAD(bw) = bw * 6 / 5` 消耗 1.2 倍 PCIe 链路配额（等效吞吐最多只有 `48 × 5/6 = 40.0 GB/s`）。

### 4.4 问题四：NCCL 如何决定 GPU–NIC 是否启用 GPUDirect RDMA 及何时启用 PXN？

在 [`src/graph/paths.cc:494-580`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L494-L580)（`ncclTopoCheckGdr`，[本地归档](evidence/upstream/nccl/master-src-graph-paths.cc-L494-L580.txt)）中：
- `netGdrLevel` 默认设为 `PATH_PXB`（在 Grace C2C 平台且 `NCCL_NET_GDR_C2C=1` 时放宽为 `PATH_P2C`），可被 `NCCL_NET_GDR_LEVEL` 覆盖。
- 若 `GPU → NIC` 距离 `> netGdrLevel`（如 `PHB` 或 `SYS`），返回 `ncclTopoGdrModeDisable`，随后 `paths.cc:857-868` 同样用 `addInterStep` 将该 GPU–NIC 流量强行改道经过本地 CPU 宿主机内存。
- 而在 [`src/graph/paths.cc:829-856`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L734-L878) 中，只要 `NCCL_PXN_DISABLE != 1`，NCCL 会查找与目标 NIC 距离 `<= PATH_PXB` 且 GDR 可用的本地 GPU（`peerNode`）；如果当前 GPU 与 `peerNode` 之间有 `PATH_NVL` 相连且借道更快或能避免穿越 CPU（`gpu->paths[NET][n].type > PATH_PXN`），就插入 `peerNode` 构造出 **`PATH_PXN`** 路径！

> **教学简化标注**：NCCL 实际拓扑还支持多机 NVLink（MNNVL，如 GB200 NVL72 的跨机架 `fabricInfo` clique 判定）、Grace Hopper／Blackwell 的 `PATH_C2C`／`PATH_P2C`、多进程共享单卡（`MLOPart`）以及动态图搜索（`src/graph/search.cc` 多通道 Ring／Tree／NVLS 联合带宽分配）。本节聚焦单机 8 卡最核心的 `LOC`/`NVL`/`NVB`/`PIX`/`PXB`/`PXN`/`PHB`/`SYS` 路径分类与争用机理，这些高级扩展可在后续小节与源码中继续追踪。

---

## 5. 工程上怎样选择与验证

### 5.1 关键配置与放置取舍表

| 工程决策维度 | 推荐策略 | 收益来源 | 代价与失效条件 |
| --- | --- | --- | --- |
| **纯 PCIe 双路机的 `TP` 放置** | `TP=2` 锁在同 `PIX` 交换机（如 `[0,1]`）；`TP=4` 锁在同 CPU NUMA 内（`[0,1,2,3]`） | 消除跨 UPI 争用与 `SYS` 回退 `SHM`，避免 5×–11× 吞吐塌方 | 若强行在无 NVLink 机上跑 `TP=8`，必然跨 UPI，应优先改用 `PP`/`DP` 跨 Socket |
| **NVSwitch 8 卡机的 `TP` 与 `NIC` 放置** | `TP<=8` 内部任意排布皆对称；跨机时必须保持 **GPU–NIC 轨道对齐**（或保留 `NCCL_PXN_DISABLE=0`） | 机内享全二分 NVSwitch；跨机经 `PIX` 本地 GDR 达满速且 0 UPI 占用 | 若在容器／K8s 里把 8 卡切分成 4 卡子容器但没同步按 NUMA 挂载同侧 NIC，会丢失 `PIX` 亲和且同容器内没有对侧 GPU 做 PXN |
| **PCIe ACS 与 IOMMU** | 裸金属训练机在 BIOS 关闭 VT-d／AMD-Vi 与 PCIe ACS；必须保留虚拟化时配置 `iommu=pt` 并关闭非隔离端口 ACS | 恢复 `PIX`/`PXB` 交换机本地转发，消除 Root Complex 折返与 P2P 挂死 | 多租户强安全隔离场景不可关闭 ACS／IOMMU，需在安全隔离与 P2P 性能之间显式权衡 |
| **`NCCL_P2P_LEVEL` 调优** | 默认保持 `PXB`；仅在**已实测确认** CPU Root Complex 支持稳定高速 P2P 时尝试 `PHB` | 在无级联 `PXB` 的同 Socket 双交换机上避开 `SHM` 二次拷贝（如模型中 `36.0 → 40.0 GB/s`） | 部分旧主板／BIOS 跨 `PHB`/`SYS` 强开 P2P 会出现性能反降或直接 hang，必须先跑压测验证 |
| **CPU 线程与 NUMA 绑定** | 将每个 GPU 进程绑核到 `nvidia-smi topo -m` 对应的 `CPU Affinity`（与 `NUMA Affinity`） | 减少 `SHM`、DataLoader、RDMA 代理线程跨 NUMA 访问远端内存带来的 UPI 抖动 | 绑核过窄可能让多线程数据预处理争抢 CPU，需按每卡分配独立物理核区间 |

### 5.2 生产排障与实测验证清单（5 步闭环）

> **证据边界提醒**：本节代码练习运行于本地 CPU，产出的是**基于 NCCL 链路常数与显式 `SHM` 效率参数的解析模型估算**，绝不能等同于某台生产 GPU 节点的实测吞吐。上线或排障时，务必在目标 GPU 节点按以下 5 步采集一手硬件证据：

1. **查看物理拓扑与 NUMA 亲和**：
   ```bash
   nvidia-smi topo -m
   nvidia-smi topo -p2p p
   ```
   确认 GPU×GPU 是否符合预期（`NV18`／`PIX`／`PXB`）以及每张 GPU 是否有 `PIX` 本地 NIC。
2. **排查 ACS 与 IOMMU 配置**：
   ```bash
   sudo lspci -vvv | grep -i -E "PCI bridge|ACSCtl"
   cat /sys/kernel/iommu_groups/*/type 2>/dev/null | sort | uniq -c
   ```
   若 PCIe Switch 下行口显示 `ACSCtl: SrcValid+ ... ReqRedir+ CmpltRedir+ UpstreamFwd+`，即可高度怀疑 ACS 重定向正在破坏 `PIX`/`PXB` P2P。
3. **抓 NCCL 初始化拓扑与传输选择日志**：
   ```bash
   NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P \
     torchrun --nproc_per_node=8 ...
   ```
   检索关键词 `via P2P/`、`via SHM/`、`via NET/` 与 `PXN`：若本应 `PIX`/`NVL` 的卡对出现了 `via SHM/direct`，立刻排查 `NCCL_P2P_DISABLE`、`NCCL_P2P_LEVEL`、容器 `/dev/shm` 或 ACS／IOMMU。
4. **运行点对点微基准（剥离集合通信干扰）**：
   使用 CUDA Samples 的 `p2pBandwidthLatencyTest` 直接测量 8×8 矩阵中每对 GPU 在 P2P Enabled vs Disabled 下的单向／双向带宽与延迟，立刻定位异常链路或掉速槽位。
5. **运行集合通信基准并核对 `busbw`**：
   使用 `nccl-tests` 的 `all_reduce_perf -b 8M -e 512M -f 2 -g 4`（分别对比连续 `CUDA_VISIBLE_DEVICES=0,1,2,3` 与跨路 `0,4,1,5`），记录硬件型号、CUDA／NCCL 版本、消息字节数、warmup 次数与 `algbw`/`busbw` 口径。

---

## 6. 代码练习

本节两道练习均仅使用 Python 标准库，可在任意普通 CPU 环境完成并复现全部数值结论。请先阅读题目并在起始模板 [code/exercises.py](code/exercises.py) 中自行实现，再对照折叠详解与参考代码 [code/answers.py](code/answers.py) 验收。

### 练习一：机内拓扑路径图与 NCCL 路径等级分类器

- **目标**：实现一个严格复刻 NCCL `src/graph/paths.cc` 规则的机内拓扑路径求解器、P2P／SHM 传输决策器与 `nvidia-smi topo -m` 矩阵渲染器。
- **输入**：
  - 拓扑节点映射 `nodes: Mapping[str, TopoNode]`（类型含 `GPU`/`PCI`/`NVS`/`CPU`/`NIC`）与有向邻接表 `adjacency: Mapping[str, Sequence[TopoLink]]`（边类型含 `LOC`/`NVL`/`PCI`/`SYS`，边权为单向有效带宽 `bw_gbps`）。
  - 传输策略参数：`p2p_level`（默认 `PathType.PXB`）、`p2p_disable`、`nvml_p2p_ok`、`acs_enabled`、`shm_disable`、`intel_cpu_rc`、`shm_efficiency`。
- **输出**：
  1. `compute_best_paths(...) -> dict[str, PathResult]`：按 **`(path_type 升序, bottleneck_bw 降序, hops 升序)`** 求解从 `src_id` 到每个节点的最优路径，正确识别 `LOC`、`NVL`、`NVB`（1 跳中间 GPU NVLink 中转）、`PIX`、`PXB`、`PHB`、`SYS`、`DIS`，并禁止普通流量借道中间 NIC 或非 NVB 的中间 GPU。
  2. `evaluate_p2p_decision(...) -> P2PDecision`：输出 `transport`（`LOC`/`P2P`/`SHM`/`NET`）、`effective_path_type` 与 `effective_bw_gbps`，正确处理 `NCCL_P2P_DISABLE`、默认 `PXB` 门限、PCIe ACS 将 `PIX`/`PXB` 重定向到 `PHB`（但不影响 `NVL`）、Intel `PHB` `5/6` TLP 开销及 `SHM` 回退。
  3. `render_nvidia_smi_topo_matrix(...) -> str`：输出对齐的 ASCII 拓扑矩阵（`X`、`NV18`、`PIX`、`PXB`、`PHB`、`SYS`）。
- **限制条件**：仅使用 Python 标准库；非法输入（未知节点、负带宽、越界效率）必须显式抛出 `ValueError`，不得依赖 `assert`（须通过 `python3 -O` 测试）。
- **起始代码与验收**：编辑 [code/exercises.py](code/exercises.py)，运行 `python3 -m unittest discover -s code -p "test_*.py" -v` 验证 `TestExercise1TopologyAndP2P` 全部通过。

<details>
<summary>详解与参考答案</summary>

1. **核心推导（为何可以直接用 Dijkstra？）**：
   沿路径扩展时，三元组代价 `(int(path_type), -bottleneck_bw, hops)` 的每一维都**单调不减**：
   - `path_type' = max(path_type, edge_type) >= path_type`；
   - `-bottleneck_bw' = -min(bottleneck_bw, link.bw) >= -bottleneck_bw`；
   - `hops' = hops + 1 > hops`。
   因此以该三元组为堆键的 Dijkstra 算法在 $O((V + E)\log V)$ 时间内就能得到与 NCCL `ncclTopoSetPaths` 严格一致的全局最优路径，无需担忧负权或重复松弛发散。
2. **完整参考实现**：见 [code/answers.py](code/answers.py) 中的 `compute_best_paths`、`evaluate_p2p_decision`、`evaluate_gdr_decision` 与 `render_nvidia_smi_topo_matrix`。
3. **运行命令**：
   ```bash
   python3 -m unittest discover -s code -p "test_*.py" -v
   python3 -O -m unittest discover -s code -p "test_*.py" -v
   python3 code/run_answers.py --output-dir /tmp/sec0901-run
   ```
4. **实测 CPU 验证摘要**（原始输出见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，基于 NCCL 带宽模型与 `shm_efficiency = 0.75`）：

| 拓扑与配置 | `GPU0→GPU1` | `GPU0→GPU2` | `GPU0→GPU4` | 关键机制说明 |
| --- | --- | --- | --- | --- |
| `pcie_phb` 默认 (`PXB`) | `PIX` / `P2P` / `48.0 GB/s` | `PHB` / `SHM` / `36.0 GB/s` | `SYS` / `SHM` / `16.5 GB/s` | `PHB` 与 `SYS` 均超默认 `PXB` 门限，回退 `SHM` |
| `pcie_phb` 放开 `PHB` | `PIX` / `P2P` / `48.0 GB/s` | `PHB` / `P2P` / `40.0 GB/s` | `SYS` / `SHM` / `16.5 GB/s` | Intel RC 64B TLP 开销扣减至 `48 × 5/6 = 40.0 GB/s` |
| `pcie_pxb` 默认 (`PXB`) | `PIX` / `P2P` / `48.0 GB/s` | `PXB` / `P2P` / `48.0 GB/s` | `SYS` / `SHM` / `16.5 GB/s` | 级联交换机让 `GPU0→GPU2` 保持 P2P 满速 |
| `pcie_pxb` 开启 ACS | `PIX→PHB` / `SHM` / `36.0 GB/s` | `PXB→PHB` / `SHM` / `36.0 GB/s` | `SYS` / `SHM` / `16.5 GB/s` | ACS 把本地交换机流量强制顶回 Host Bridge |
| `hgx_h100` 开启 ACS | `NVL` / `P2P` / `370.8 GB/s` | `NVL` / `P2P` / `370.8 GB/s` | `NVL` / `P2P` / `370.8 GB/s` | NVLink／NVSwitch 绕开 PCIe，不受 PCIe ACS 影响 |

5. **边界条件与常见错误**：
   - **忘记限制中间 GPU／NIC 透传**：若允许路径随意经过中间 GPU，就会错误地把 `GPU0 → SW0 → GPU1 → ...` 当作合法 PCIe 转发路径。必须仅在 `allow_nvb=True` 且 1 跳 `NVL` 到另一 `GPU` 时放行 `NVB`。
   - **误让 PCIe ACS 影响 `NVL`**：ACS 仅作用于 PCIe 树，NVLink 物理平面完全独立。
   - **忽略 `GPU → NIC` 的 PXN 代理**：在 `hgx_h100` 上，`GPU0 → NIC4` 直接路径是 `SYS`（GDR 禁用），但启用 PXN 后会经 `NVLink` 借道同交换机的 `GPU4` 实现 `48.0 GB/s` 本地 GDR。

</details>

### 练习二：拓扑感知的 `TP=4` 放置与 GPU–NIC 轨道亲和瓶颈分析器

- **目标**：在练习一的路径图之上，建立物理链路并发争用模型，定量比较**纯 PCIe 双路服务器**与 **HGX H100 NVSwitch 服务器**在不同 `TP=4` 排布（连续 vs 跨 NUMA 交错、单组 vs 双并发组、正常 vs 开启 ACS／禁 P2P）以及不同 GPU–NIC 绑定（轨道对齐 vs 跨 Socket 错配、PXN 开 vs 关）下的瓶颈链路、有效 `busbw`/`algbw`、耗时与跨 UPI 流量。
- **输入**：
  - `analyze_ring_allreduce_placement(...)`：拓扑图、1 个或多个并发 `TP` 组（每组为有序 GPU 环）、每卡张量大小 `message_bytes`（如 `128 MiB`）、`p2p_level`/`p2p_disable`/`acs_enabled`/`bidirectional_ring`。
  - `analyze_gpu_nic_affinity(...)`：拓扑图、8 卡 `gpu_to_nic` 映射、`egress_bytes_per_gpu`、`gdr_level`/`pxn_enabled`。
- **输出**：
  - `RingPlacementReport`：包含各传输方式计数、最慢物理有向边 `bottleneck_edge` 及并发流数 `bottleneck_flows`、`effective_busbw_gbps`、`effective_algbw_gbps`、`allreduce_time_ms`、`cross_upi_bytes`。
  - `NicAffinityReport`：包含 GDR 启用数、PXN 代理数、最慢物理边、单卡最小出向带宽、整机聚合出向带宽与跨 UPI 流量。
- **核心建模要求**：
  - 对退化为 `SHM` 或被 ACS 重定向的逻辑跳，必须按 NCCL `paths.cc:781-786` 将其物理轨迹改道经过接收端本地 `CPU`（从而真实反映 `PIX` 禁 P2P 后争抢 `SW ↔ CPU` 上行口的拥塞）。
  - 对同时共享同一有向物理边 $(u, v)$ 的多路流，累加该边上的有效字节需求并除以边带宽 $\mathrm{BW}_{(u, v)}$ 得到该边排空时间；所有边中的最大排空时间即为全局瓶颈耗时。
- **起始代码与验收**：实现 [code/exercises.py](code/exercises.py) 中两函数，运行 `unittest` 验证 `TestExercise2PlacementAndContention` 与 `TestRunAnswersCLI` 全部通过。

<details>
<summary>详解与参考答案</summary>

1. **核心推导**：
   - 逻辑环中每条跳的原始传输字节数为 $V_{\text{hop}} = 2 \cdot \frac{P-1}{P} \cdot S$（双向 2-Ring 时每个方向各搬运 $V_{\text{hop}}/2$，但同一张 GPU 的唯一物理出向边仍汇合两股流，总字节仍为 $V_{\text{hop}}$）。
   - 对被映射到的每条有向物理边 $e = (u, v)$，累加经过 $e$ 的全部并发流的有效需求：
     - 正常 P2P 流：需求 $= V_{\text{flow}}$；
     - Intel `PHB` P2P 流：按 NCCL `INTEL_P2P_OVERHEAD` 计为 $V_{\text{flow}} \times \frac{6}{5}$；
     - `SHM` 或 CPU 暂存流：按显式效率因子 $\eta_{\text{shm}}$ 计为 $V_{\text{flow}} / \eta_{\text{shm}}$。
   - 物理边 $e$ 的排空时间为 $T_e = \frac{\sum_{f \ni e} V_{\text{eff}}(f)}{\mathrm{BW}_e}$，全局完成时间 $T = \max_e T_e$，从而严格导出：
     $$\text{busbw} = \frac{V_{\text{hop}}}{T},\qquad \text{algbw} = \frac{S}{T} = \frac{\text{busbw}}{2(P-1)/P}$$
2. **完整参考实现**：见 [code/answers.py](code/answers.py) 中的 `analyze_ring_allreduce_placement` 与 `analyze_gpu_nic_affinity`。
3. **实测 CPU 解析模型结果汇总**（`S = 128 MiB`，`V_hop = 192 MiB`，原始输出见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)；**注：为解析模型估算，非实机 GPU 压测**）：

**实验 2A：8 卡节点并发两组 `TP=4`（`DP=2 × TP=4`）Ring AllReduce 对比**

| 场景编号 | 物理拓扑与放置／开关 | 8 条环边传输分布 | 瓶颈物理边（并发流数） | 有效 `busbw` | 有效 `algbw` | 耗时 (`ms`) | 跨 UPI 流量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hgx_h100_dual_contiguous` | HGX H100 连续 `[0..3],[4..7]` | `8 P2P (NVL)` | `NVS0→GPU7` (`1`) | `370.800 GB/s` | `247.200 GB/s` | `0.5430` | `0.0 MiB` |
| `hgx_h100_dual_strided` | HGX H100 交错 `[0,4,1,5],[2,6,3,7]` | `8 P2P (NVL)` | `NVS0→GPU7` (`1`) | `370.800 GB/s` | `247.200 GB/s` | `0.5430` | `0.0 MiB` |
| `pcie_pxb_dual_contiguous` | PCIe PXB 连续 `[0..3],[4..7]` | `8 P2P (4 PIX+4 PXB)` | `SW_S1→SW3` (`1`) | `48.000 GB/s` | `32.000 GB/s` | `4.1943` | `0.0 MiB` |
| `pcie_phb_dual_contiguous_level_PHB` | PCIe PHB 连续 + `LEVEL=PHB` | `8 P2P (4 PIX+4 PHB)` | `SW3→GPU6` (`1`) | `40.000 GB/s` | `26.667 GB/s` | `5.0332` | `0.0 MiB` |
| `pcie_phb_dual_contiguous_default` | PCIe PHB 连续 + 默认 `PXB` | `4 P2P + 4 SHM` | `SW3→GPU6` (`1`) | `36.000 GB/s` | `24.000 GB/s` | `5.5924` | `0.0 MiB` |
| `pcie_phb_dual_contiguous_p2p_off` | PCIe PHB 连续 + `P2P_DISABLE=1` | `8 SHM` | `SW3→CPU1` (`2`) | `18.000 GB/s` | `12.000 GB/s` | `11.1848` | `0.0 MiB` |
| `pcie_pxb_dual_contiguous_acs` | PCIe PXB 连续 + **开启 ACS** | `8 SHM (全退回 PHB)` | `SW_S1→CPU1` (`4`) | `9.000 GB/s` | `6.000 GB/s` | `22.3696` | `0.0 MiB` |
| `pcie_pxb_dual_strided` | PCIe PXB **跨路交错** | `8 SHM (SYS)` | `CPU1→CPU0` (`4`) | `4.125 GB/s` | `2.750 GB/s` | `48.8064` | `1536.0 MiB` |

**实验 2B：8 卡并发跨机出向（每卡 `128 MiB`）GPU–NIC 轨道亲和对比**

| 场景编号 | 拓扑与绑定策略 | GDR 启用 | PXN 代理 | 瓶颈物理边（并发流数） | 单卡有效出向 | 整机聚合出向 | 跨 UPI 流量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pcie_phb_rail_aligned` | PCIe 双路 + 轨道对齐 (`GPU i→NIC i`) | `8 / 8` | `0` | `SW3→NIC7` (`1`) | `48.000 GB/s` | `384.000 GB/s` | `0.0 MiB` |
| `pcie_phb_cross_socket_misaligned` | PCIe 双路 + 跨路错配 (`GPU i→NIC (i+4)%8`) | `0 / 8` | `0` | `CPU1→CPU0` (`4`) | `4.125 GB/s` | `33.000 GB/s` | `1024.0 MiB` |
| `hgx_h100_rail_aligned` | HGX H100 + 轨道对齐 | `8 / 8` | `0` | `SW3→NIC7` (`1`) | `48.000 GB/s` | `384.000 GB/s` | `0.0 MiB` |
| `hgx_h100_misaligned_pxn_on` | HGX H100 + 跨路错配 + **PXN 开** | `8 / 8` | `8` | `SW3→NIC7` (`1`) | `48.000 GB/s` | `384.000 GB/s` | `0.0 MiB` |
| `hgx_h100_misaligned_pxn_off` | HGX H100 + 跨路错配 + **PXN 关** | `0 / 8` | `0` | `CPU1→CPU0` (`4`) | `4.125 GB/s` | `33.000 GB/s` | `1024.0 MiB` |

4. **边界条件、常见错误与真实硬件验证边界**：
   - **PXN 代理卡平局分配错误**：如果 `SW2` 下挂着 `GPU4`、`GPU5` 和 `NIC4`、`NIC5`，两者到两网卡均为 `PIX`；若不按轨道索引（如 NCCL `ncclTopoGetLocalGpu`）将 `NIC4→GPU4`、`NIC5→GPU5` 错开，而把两路流量都交给 `GPU4` 中转，就会把 `GPU4→SW2` 链路打满成 2 路争用而减半！
   - **真实硬件还需补充验证的因素**：实机中小消息受内核启动／同步延迟（$\alpha$ 项）主导，且 NCCL 会按消息大小在 Ring、Tree 与 NVLS（NVSwitch SHARP 硬件在网归约）之间切换；本模型验证的是大消息带宽主导区间（bandwidth-bound）下的物理链路瓶颈规律。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 标称 `128 GB/s` 的 PCIe Gen5 x16 为什么单向拷显存实测只有 `~50 GB/s`？同一块主板为什么两张卡之间会差 10 倍？ | 先拆口径：`128 GB/s` 是双向理论值，单向扣 `128b/130b` 编码后仅 `63.0 GB/s`，再扣 TLP 包头／DLLP／DMA 开销，NCCL 按 `48.0 GB/s` 建模。同主板差 10 倍来自拓扑层级与回退叠加：`PIX` 同交换机 P2P 满速 `48 GB/s`，而跨 Socket `SYS` 默认超 `NCCL_P2P_LEVEL=PXB` 回退到 `SHM`（Host DRAM 二次拷贝），再叠加多流争抢 `22 GB/s` UPI，单流会跌到 `~4–8 GB/s`。 |
| **实现分析** | NCCL 源码里怎么计算设备间路径类型，又怎么在 P2P 不可用时切到 SHM？ | `src/graph/paths.cc` 的 `ncclTopoSetPaths` 按 `(path_type ASC, bw DESC, hops ASC)` 松弛：`PCI↔PCI` 升 `PATH_PXB`，`PCI↔CPU` 升 `PATH_PHB`，`LINK_SYS` 升 `PATH_SYS`，`NVS` 保持 `PATH_NVL`。`ncclTopoCheckP2p` 默认设 `p2pLevel = PATH_PXB`，并校验 `NCCL_P2P_DISABLE`/`NCCL_P2P_LEVEL` 与 NVML `p2pStatusRead/Write`。若不通过，`src/transport.cc` 的 `selectTransport` 按 `p2p → shm → net` 顺序自动落入 `shmTransport`，且 `ncclTopoComputePaths` 会用 `addInterStep(CPU)` 把图路径显式绕行本地 CPU。 |
| **方案选择** | 我们买了 8 卡 HGX H100（全 NVSwitch），是不是调度时就完全不用关心 PCIe 亲和性了？ | **不对**。NVSwitch 只解决**同机 GPU↔GPU** 的互联（因此机内 `TP<=8` 顺序基本对称）；但网卡（NIC）与存储 NVMe 依然挂在 PCIe 树上。如果跨机 `DP`/`PP`/`EP` 时 GPU 没有配对同 PCIe Switch 下的本地 NIC（`PIX`），就会失去直连 GDR。虽说同机有满 8 卡且开着 `PXN` 时 NCCL 能借道邻居 GPU 绕过 CPU，但一旦切分半机容器（如只分 Socket 0 的 4 张 GPU 却误挂 Socket 1 的 NIC）或关闭 PXN，仍会打爆 UPI；同时 CPU DataLoader 线程仍须绑定本地 NUMA。 |
| **排障验证** | 线上 8 卡 PCIe 节点 `TP=4` 训练突然变慢 5 倍，`nvidia-smi topo -p2p p` 显示全 `OK`，你怎么一步步定位？ | ① 先跑 `nvidia-smi topo -m` 核对所选 4 卡是否落在同一 NUMA／`PXB` 域，排除调度器跨路分配；② 开 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P` 看日志是 `via P2P` 还是 `via SHM`，并检查环境是否混入 `NCCL_P2P_DISABLE=1` 或低 `NCCL_P2P_LEVEL`；③ 查 `lspci -vvv` 的 `ACSCtl` 与 `/sys/kernel/iommu_groups/*/type`，确认是否因 BIOS 误开 PCIe ACS 或非透传 IOMMU 把 `PIX`/`PXB` 流量重定向到 Host Bridge；④ 用 `p2pBandwidthLatencyTest` 与 `nccl-tests` 对比单对卡与 4 卡 `busbw` 闭环验证修复效果。 |

---

## 8. 适用范围与延伸

- **前置知识衔接**：
  - [02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md)：将通信耗时与计算耗时放回同一套时间预算，判断 `TP` 通信是否把系统推入通信受限区。
  - [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)：本节所用的 $V_{\text{hop}} = 2 \cdot \frac{P-1}{P} \cdot S$ 流量公式与 `algbw`/`busbw` 口径来源。
  - [05.04 Tensor Parallel 线性层切分与通信位置](../../05-distributed-parallelism/04-tensor-parallel-linear/README.md)：解释为何 `TP` 落在关键路径上、对机内高带宽极度敏感。
- **本节的简化假设与未验证边界**：
  - 本节未在真实多卡 GPU 集群运行 `p2pBandwidthLatencyTest` 或 `nccl-tests`，练习中的毫秒与 `GB/s` 结果属于基于 NCCL 链路有效带宽常数与 `0.75` SHM 折损假设的**解析争用模型估算**，不替代特定主板与驱动版本的实机压测。
  - 未展开固定延迟项 $\alpha$（小消息微秒级抖动）、多机架 NVLink 域（MNNVL，如 GB200 NVL72）、NVSwitch SHARP 在网归约（NVLS）及跨机 RDMA 拥塞控制。
- **下一步自然延伸**：机内数据终于无损、零拷贝地送到了同交换机下的 ConnectX-7 NIC 门口——下一节 [09.02 RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md) 将沿着这根网线走出单机，拆解跨机网络为何必须绕开内核 TCP/IP 协议栈，以及 Verbs 的 QP、CQ、MR 与 `nvidia-peermem`／`dma-buf` 如何打通端到端零拷贝通路。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
