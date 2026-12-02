# 论文与官方文档阅读笔记

本文件归档第 `09.04` 节（NCCL 拓扑探测、Ring／Tree／NVLS 算法、LL／LL128／Simple 协议与跨机带宽排障）所依据的原始论文、官方基准规范和官方文档阅读笔记。

检索与核验日期：`2026-12-02`（`Asia/Shanghai`）。

---

## 1. Sanders, Speck & Träff (2009)：双二叉树（Two-Tree / Double Binary Trees）

- **题名**：*Two-tree algorithms for full bandwidth broadcast, reduction and scan*
- **作者**：Peter Sanders、Jochen Speck、Jesper Larsson Träff
- **期刊与出版信息**：*Parallel Computing*，Volume 35, Issue 12，2009 年 12 月，pp. 581–594
- **DOI**：`10.1016/j.parco.2009.09.001`（官方解析链接：`https://doi.org/10.1016/j.parco.2009.09.001`）
- **原文归档说明**：论文发表于 Elsevier *Parallel Computing*，受期刊版权限制，本目录不直接再分发 PDF 原文，仅归档基于公开论文摘要、定理结构及对应 NCCL 开源实现的阅读笔记。

### 核心问题与直觉

在全双工（full-duplex，每个节点可同时发一条、收一条）点对点通信模型下，经典的单棵二叉树（Single Binary Tree）规约／广播存在根本矛盾：

1. **延迟优势**：树高为 $O(\log N)$，流水线化分块后启动步数仅随 $\log N$ 增长，远优于 Ring 的 $O(N)$。
2. **带宽减半缺陷**：在单棵二叉树中，约一半节点是**叶子节点**（不向下转发，发送端空转一半），另一半是**内部节点**（最多有 2 个子节点，向下转发每块需发两次，形成瓶颈）。若每条出边带宽为 $B$，单棵二叉树最高只能打到约 $B/2$ 的有效带宽。

### 关键构造（Two-Tree / 双互补树）

论文提出构造**两棵生成二叉树** $T_1$ 与 $T_2$，使所有非根节点满足互补角色约束：

- 任何在 $T_1$ 中充当**内部节点**（最多 2 个子节点）的进程，在 $T_2$ 中必须是**叶子节点**（0 个子节点）；
- 反之，在 $T_1$ 中充当**叶子节点**的进程，在 $T_2$ 中充当**内部节点**。
- 将待传输消息均分为两半（或交替块），一半走 $T_1$，另一半走 $T_2$ 并行流水线传输。

结果：

- 每个节点在两棵树上的入度之和与出度之和都不超过 2，且每半数据只占各节点一半的收发能力，两者叠加正好打满 $100\%$ 全双工链路带宽；
- 同时，每棵树的深度仍为 $\lceil \log_2 N \rceil$，故同时实现了 **$O(\log N)$ 启动延迟 + 满链路带宽**。

### 与 NCCL 实现的对应与差异

- **直接对应**：NCCL 在 `src/graph/trees.cc`（`ncclGetBtree` 与 `ncclGetDtree`）中直接实现了该双二叉树思想（对应 NVIDIA 2019 年技术博客 *Massively Scale Your Deep Learning Training with NCCL 2.4*）。
  - 第 1 棵树 `ncclGetBtree` 用二进制最低置位（`bit & rank`）构造奇偶交替的二叉树：奇数 rank（`1, 3, 5, 7, ...`）全部为叶子，偶数 rank（`2, 4, 6, 8, ...`）为内部节点，rank 0 只有一个孩子。
  - 第 2 棵树 `ncclGetDtree`：当 `nranks` 为**偶数**时做**镜像**（`nranks - 1 - rank`），奇数变偶数、偶数变奇数，原内部节点恰好全部变为叶子；当 `nranks` 为**奇数**时做**循环右移 1 位**（`(rank - 1 + nranks) % nranks`），同样实现奇偶角色互换。
- **工程差异**：
  1. **层级化混合拓扑**：论文假设平铺全双工同构网络；而真实 GPU 集群机内是高带宽 NVLink、机间是 RDMA NIC。NCCL 的 `Tree` 在**机内走链式 NVLink（`localRanks - 1` 跳）**，只在**机间构建双二叉树（`log2i(nNodes)` 跳）**。这在 `src/tuning/tree.cc:58` 的延迟公式中一目了然：`2 * ((nRanks / nNodes - 1) * intraLat + log2i(nNodes) * interLat)`。
  2. **AllReduce 专用**：NCCL 将双二叉树（Reduce-up + Broadcast-down）仅用于 `AllReduce`（`src/tuning/tree.cc:23` 显式禁用其他集合操作），因为 `AllGather`/`ReduceScatter` 各 rank 需要不同数据分片，无法像 `AllReduce` 那样先规约到根再统一广播。
  3. **多通道并行**：NCCL 还会在 `ncclTopoCompute` 中将双二叉树与多个 `channel` 及 `BALANCED_TREE`（把父边与子边拆到不同 GPU/NIC 上分担压力）结合，进一步消除单 NIC 热点。

---

## 2. NVIDIA `nccl-tests` 官方性能口径（`doc/PERFORMANCE.md`）

- **来源**：NVIDIA `nccl-tests` 仓库 `doc/PERFORMANCE.md`（`https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md`）
- **访问日期**：`2026-12-02`

### 两个核心带宽指标

设 $S$ 为被测集合通信操作的数据规模（单位：字节，具体口径见下表），$t$ 为单次集合通信平均耗时（单位：秒），$n$ 为参与通信的 rank 总数：

1. **算法带宽（Algorithm Bandwidth，`algbw`）**：
   $$\text{algbw} = \frac{S}{t}$$
   - 含义：从应用视角看，每秒完成了多少有效数组字节。
   - 局限：即使物理链路速度完全不变，随着 $n$ 增大，完成一次 `AllReduce` 所需实际搬运的字节占比 $\frac{2(n-1)}{n}$ 从 $n=2$ 的 $1.0$ 升到 $n \to \infty$ 的 $2.0$，因此 `algbw` 会随 $n$ 下降，难以直接跨规模比较硬件利用率。

2. **总线带宽（Bus Bandwidth，`busbw`）**：
   $$\text{busbw} = \text{algbw} \times f_{\text{coll}}(n)$$
   - 含义：将算法耗时折算为“假设使用带宽最优的纯点对点算法时，每个 rank 单向物理总线必须提供的有效吞吐”，用于直接对照硬件理论带宽上限（如单卡 NVLink 单向带宽或单机跨机 RDMA NIC 聚合带宽）。

### 各集合通信的 $S$ 口径与折算系数 $f_{\text{coll}}(n)$

| 集合通信 | `nccl-tests` 中 $S$ 的含义 | 折算系数 $f_{\text{coll}}(n)$ | 公式推导直觉 |
| --- | --- | --- | --- |
| **AllReduce** | 每个 rank 输入／输出缓冲区的大小（字节） | $\dfrac{2(n-1)}{n}$ | ReduceScatter + AllGather 共两阶段，每阶段单 rank 发送 $\frac{n-1}{n}S$ |
| **ReduceScatter** | 每个 rank 输入缓冲区的总大小（输出为 $S/n$） | $\dfrac{n-1}{n}$ | 自身留 $1/n$，向其他 $n-1$ 个 rank 发送其余 $\frac{n-1}{n}S$ |
| **AllGather** | 每个 rank 输出缓冲区的总大小（输入为 $S/n$） | $\dfrac{n-1}{n}$ | 自身已有 $1/n$，从其他 $n-1$ 个 rank 接收其余 $\frac{n-1}{n}S$ |
| **AllToAll** | 每个 rank 发送（或接收）缓冲区的总大小 | $\dfrac{n-1}{n}$ | 自身到自身占 $1/n$，真正跨 rank 传输占 $\frac{n-1}{n}S$ |
| **Broadcast** | 根 rank 广播的数据总量 | $1$ | 每个非根 rank 完整接收 $S$，流水线满载时链路需提供 $S/t$ |
| **Reduce** | 最终规约到根 rank 的数据总量 | $1$ | 每个非根 rank 完整发送 $S$，流水线满载时链路需提供 $S/t$ |

### 工程解读陷阱（异构互联下，AllReduce 与 AllToAll 的物理天花板完全不同）

- **单机 8 卡 H100（NVLink 4.0，单卡单向 450 GB/s）**：机内跑 `all_reduce_perf`，`busbw` 天花板受机内 NVLink 限制（非 NVLS 常见实测 360–400+ GB/s，开启 NVLS 可达 450–480 GB/s）。
- **跨机 8 机 × 8 卡 H100 + 8 × 400 Gbps（50 GB/s／张）NDR IB／RoCE 集群**：
  - **`AllReduce`／`AllGather`／`ReduceScatter`／`Broadcast`**：机内 8 张卡参与规约／广播的是同一份大小为 $S$ 的全局张量，机内合并后的单份张量 $S$ 会被条带化切分到本机全部 **8 张 NIC** 并行出网（与 NCCL `src/tuning/ring.cc:38` `busBw = bwInter * nChannels = 25 GB/s × 16 = 400 GB/s` 一致）。因此其跨机 `busbw` 物理上限是**整机聚合 NIC 线速** $\min(B_{\text{NVLink}},\; K \cdot B_{\text{NIC}}) = \min(450, 8 \times 50) = 400\text{ GB/s}$（生产健康值约 350–390 GB/s）；如果机器只配了 1×400G 或 2×200G（整机聚合 50 GB/s），则上限才是 50 GB/s。
  - **`AllToAll`**：每张 GPU 发送的是互不相同的独立数据块，无法在机内合并降维，8 张卡总计有 $8 \cdot \frac{M-1}{M} S$ 必须经 8 张 NIC 出网，平均每张 NIC 独立扛下 $\frac{M-1}{M} S$。因此跨机 `alltoall_perf` 的 `busbw` 物理上限退回**单卡 NIC 线速**（400 Gbps = 50 GB/s，实测健康值约 42–48 GB/s，多机混合机内比例下略高一点）。
  - 同一套 8×400G 集群上，`alltoall_perf` 跑出 45 GB/s 是**近 90% 线速健康态**，而 `all_reduce_perf` 只跑出 45 GB/s 则是**近 90% 严重掉速**（常见于只用上单轨 NIC、GDR 失效或 Socket 回退）！
- **与 NCCL 内部调优模型的互逆关系**：在 `src/tuning/ring.cc:47` 中，`generalBandwidths[c][algo][proto] = busBw * comm->nRanks / nSteps`，其中 `AllReduce` 的 `nSteps = 2 * (nRanks - 1)`，正是把 `busbw` 除以 $\frac{2(n-1)}{n}$ 还原成 `algbw`，再用 `nBytes / (1000 * algbw)` 预测微秒级耗时。

---

## 3. NVIDIA NCCL 官方用户指南与技术博客

- **NVIDIA NCCL User Guide — Environment Variables**：`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html`（访问日期：`2026-12-02`）
- **NVIDIA Technical Blog — *Massively Scale Your Deep Learning Training with NCCL 2.4***：`https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/`（访问日期：`2026-12-02`）
- **关键核验要点**：
  1. `NCCL_ALGO`：逗号分隔列表（如 `Ring`、`Tree`、`CollnetDirect`、`CollnetChain`、`NVLS`、`NVLSTree`），支持前缀 `^` 排除以及按集合操作分号细粒度语法（已在 `src/tuning/cost_model.cc:24-33` 核验）。
  2. `NCCL_PROTO`：支持 `LL`、`LL128`、`Simple` 及 `^` 排除。官方文档明确警告：生产环境不应随意强行指定 `NCCL_PROTO=LL128`，因为在不支持 128B 原子顺序写入的 PCIe／芯片组平台上强开 `LL128` 可能导致静默数据损坏（`src/tuning/cost_model.cc:125-145` 中的 `isLL128Enabled` 也正是因此默认将其限制在 `intraType <= PATH_NVB` 与合规互联路径上）。
  3. `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS`：限制通信通道数（每个通道对应 GPU 上的一组 CTA），在 `src/graph/connect.cc:345-373` 解析。通道太少喂不满多 NIC／高带宽链路，通道太多又会抢占训练计算的 SM 资源。
  4. `NCCL_DEBUG=INFO` 与 `NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING`：最核心的线上诊断入口；配合 `NCCL_TOPO_DUMP_FILE=topo.xml` 可导出 NCCL 实际感知到的 PCIe／NVLink／NIC／NUMA 拓扑图（`src/init.cc:1445`、`src/graph/topo.cc:2170`）。
  5. `NCCL_NET_GDR_LEVEL`：控制启用 GPUDirect RDMA 的最大拓扑距离（`LOC`/`PIX`/`PXB`/`P2C`/`PHB`/`SYS`），默认基线为 `PATH_PXB`（在支持 C2C 的平台上提升到 `PATH_P2C`，详见 `src/graph/paths.cc:536-544`）。
