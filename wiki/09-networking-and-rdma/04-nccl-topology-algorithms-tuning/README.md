---
title: "NCCL 怎样探测拓扑并选择 Ring／Tree／NVLS 与 LL／Simple 协议，跨机带宽掉速时怎么定位调优？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "09-networking-and-rdma"
section: "04"
article_id: "09.04"
topics: [networking, nccl, topology, ring, tree, nvls, ll, ll128, simple, busbw, tuning]
prerequisites: ["05.02", "09.01", "09.02", "09.03"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# NCCL 怎样探测拓扑并选择 Ring／Tree／NVLS 与 LL／Simple 协议，跨机带宽掉速时怎么定位调优？

<!-- textbook-nav -->
> 所属章节：[第 9 章：集群互联、RDMA 网络与集合通信调优](../README.md) ｜ 本节编号：`09.04` ｜ 发布日期：`2026-12-02`
> 上一节：[RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：NCCL 并非靠静态消息阈值“拍脑袋”选通信路径，而是分三步工作：初始化时先探测 PCIe／NVLink／NVSwitch／NIC 拓扑并搜索多通道图，再沿算法轴（Ring、双二叉树 Tree、NVLS／NVLS-Tree）与协议轴（`LL` 50%、`LL128` 93.75%、`Simple` 100%）建立解析代价模型，最后在每次 launch 时对所有合法组合预测耗时 $T = \text{lat} + \text{nBytes} / (1000 \cdot \text{algbw})$ 并择优执行。排查跨机掉速时，必须先按集合通信语义对齐正确的物理上限（单机看 NVLink，跨机 `AllReduce` 看整机聚合 NIC 线速，跨机 `AllToAll` 看单卡 NIC 线速），再按 `NCCL_DEBUG=INFO` 日志逐层排除 Socket 回退、跨 NUMA 拓扑错配、GDRDMA 关闭、协议覆盖、通道不足与底层网络拥塞。

读完本节，你将能够：

1. 准确换算 `nccl-tests` 中 `AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll` 与 `Broadcast` 的 `algbw` 与 `busbw`，讲清为什么同一套 8×400G 集群上 `AllReduce` 与 `AllToAll` 的跨机 `busbw` 天花板相差整整 8 倍；
2. 用具体数字推演 Ring、双二叉树（Double Binary Tree）与 NVLS-Tree 的跳数与带宽差异，以及 `LL`／`LL128`／`Simple` 的字节布局、同步原语与安全边界；
3. 对照 NCCL `v2.32.7-1` 一手源码追踪拓扑探测、代价模型与 launch 选型链路，并用一份可落地的分诊清单快速定位跨机带宽掉速根因。

---

## 1. 从一个真实场景开始

假设你在验收一个 8 机 64 卡训练集群：每台机器配有 8 张 Hopper 级 GPU（机内 NVSwitch 全互联，单卡单向 NVLink 4.0 理论带宽 `450 GB/s`）和 8 张 400 Gbps（单卡 `50 GB/s`、整机聚合 `400 GB/s`）NDR InfiniBand 或 RoCEv2 网卡（每卡与本地一张 NIC 挂在同一 PCIe Switch 下）。上线前你运行 `nccl-tests`，在同一批机器上看到了三组让新手一头雾水的数字：

- **现象 A（健康基线的“反直觉对比”）**：512 MiB `all_reduce_perf` 跨 8 机耗时 `2.90 ms`，屏幕打印 `algbw = 185.13 GB/s`、`busbw = 364.47 GB/s`；但换跑 `alltoall_perf` 时，`busbw` 只有 `44.5 GB/s`。有人以为 `AllToAll` 掉速近 90%——其实这两组数字都已跑到了各自物理线速的约 **90%**！
- **现象 B（换了新容器镜像后的真实掉速）**：同一套硬件上，512 MiB `all_reduce_perf` 的 `busbw` 从 `364 GB/s` 暴跌到 `135 GB/s`（甚至另一组作业跌到 `12.4 GB/s` 或 `34.0 GB/s`），训练每步通信时间翻了数倍。
- **现象 C（64 机 512 卡小消息延迟飙升）**：有人沿用历史调优脚本在 512 卡上强加了 `NCCL_ALGO=Ring`，结果小梯度桶与频繁同步延迟瞬间从几十微秒飙到几毫秒。

这三类现象归结为本节唯一的主问题：**NCCL 在初始化与运行期究竟怎样探测硬件拓扑，并在 Ring／Tree／NVLS 算法与 LL／LL128／Simple 协议之间做出最优组合；一旦跨机带宽掉速，我们怎样沿着它的内部机制系统性地定位并调优？**

本节承接 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 的流量账本、[09.01 机内互联拓扑：PCIe、NVLink 与 NVSwitch](../01-intranode-pcie-nvlink-nvswitch/README.md) 的机内互联层次、[09.02 RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md) 的数据面路径，以及 [09.03 RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md) 的底层拥塞机制，完成第 9 章从物理链路到集合通信调优的闭环。

---

## 2. 先补齐必要基础

### 2.1 读懂 `nccl-tests`：不要被 `algbw`、`busbw` 和异构天花板骗了

先拿一个能手算清楚的例子建立口径。在 64 张 GPU 上执行一次 `512 MiB`（$S = 512 \times 1024^2 = 536{,}870{,}912\text{ B}$）的集合通信，实测平均耗时 $t = 2900\text{ }\mu\text{s} = 0.0029\text{ s}$。

按 NVIDIA `nccl-tests` 官方 `doc/PERFORMANCE.md` 的定义，先算**算法带宽（Algorithm Bandwidth，`algbw`）**，单位采用十进制 GB/s（$1\text{ GB/s} = 10^9\text{ B/s}$）：

$$
\text{algbw} = \frac{S}{t} = \frac{S\text{ (bytes)}}{1000 \cdot t\text{ (}\mu\text{s)}} = \frac{536{,}870{,}912}{1000 \times 2900} \approx 185.1279\text{ GB/s}.
$$

做一个量纲检查：字节换十进制 GB 除以 $10^9$，$\mu\text{s}$ 换秒除以 $10^6$，相除留下因子 $1000$。后文我们会看到，NCCL 源码 `src/tuning/tuning_general.cc:71` 预测耗时的 `nBytes / (1000 * bw)` 正是完全互逆的同一套量纲。

为什么不能拿 `algbw` 直接评判硬件利用率？回忆 [05.02](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 的流量账本：做一次 `AllReduce`，每张卡需要经历 $(n-1)$ 轮 `ReduceScatter` 和 $(n-1)$ 轮 `AllGather`，单 rank 实际单向发出的有效字节数不是 $S$，而是：

$$
V_{\text{TX,rank}} = \frac{2(n-1)}{n} \cdot S.
$$

当 $n=2$ 时系数是 $1.0$；当 $n=64$ 时系数涨到 $\frac{126}{64} = 1.96875$。即便物理链路线速分毫不差，64 卡的 `algbw` 也天然只有 2 卡的约一半。为了让不同 rank 数、不同算子都能横向对齐硬件线速，`nccl-tests` 定义了**总线带宽（Bus Bandwidth，`busbw`）**：

$$
\text{busbw} = \text{algbw} \times f_{\text{coll}}(n).
$$

在相同的 $S = 512\text{ MiB}$、$t = 2900\text{ }\mu\text{s}$、$n = 64$ 条件下，5 类集合通信的精确换算如下（全部经本节 CPU 代码复算验证）：

| 集合通信 | $S$ 的口径（`nccl-tests`） | 折算系数 $f_{\text{coll}}(n)$ | $n=64$ 系数值 | `algbw`（GB/s） | `busbw`（GB/s） |
| --- | --- | --- | ---: | ---: | ---: |
| `AllReduce` | 每 rank 输入／输出缓冲区大小 | $\dfrac{2(n-1)}{n}$ | `1.968750` | `185.1279` | `364.4706` |
| `AllGather` | 每 rank 聚合后输出总大小（输入为 $S/n$） | $\dfrac{n-1}{n}$ | `0.984375` | `185.1279` | `182.2353` |
| `ReduceScatter` | 每 rank 规约前输入总大小（输出为 $S/n$） | $\dfrac{n-1}{n}$ | `0.984375` | `185.1279` | `182.2353` |
| `AllToAll` | 每 rank 发送／接收缓冲区总大小 | $\dfrac{n-1}{n}$ | `0.984375` | `185.1279` | `182.2353` |
| `Broadcast` | 根 rank 广播的数据总量 | $1$ | `1.000000` | `185.1279` | `185.1279` |

#### 关键澄清：跨机异构互联下，`busbw` 到底该和哪个硬件上限比？

这是最容易让初学者——甚至不少有经验的工程师——算错账的地方。设集群有 $M = 8$ 台机器、每台 $K = 8$ 张 GPU、每台配有 $K = 8$ 张 400 Gbps（单卡 $B_{\text{NIC}} = 50\text{ GB/s}$，整机聚合 $B_{\text{node}} = 8 \times 50 = 400\text{ GB/s}$）网卡，单卡单向 NVLink 为 $B_{\text{NVL}} = 450\text{ GB/s}$：

1. **单机 8 卡（$M = 1$）**：数据全部在机内流动，任意算子的 `busbw` 上限是单卡 NVLink 单向带宽 $B_{\text{NVL}} = 450\text{ GB/s}$（开启 NVLS 硬件多播规约后，单机大消息 `all_reduce_perf` 常见实测可达 `450–480 GB/s`）。
2. **跨机 `AllReduce`／`AllGather`／`ReduceScatter`（$M \ge 2$）**：机内 8 张卡参与的是**同一份大小为 $S$ 的全局张量**。在节点边界上，8 张卡本地归约后的单份张量 $S$ 会被条带化切分到本机**全部 8 张 NIC** 并行出网（每张 NIC 只负责 $S / 8$ 的跨机规约与广播）。因此，节点出网总时间由**整机聚合 NIC 线速**决定：
   $$
   \text{busbw}_{\text{ceiling}}(\text{AllReduce}) \approx \min(B_{\text{NVL}},\; B_{\text{node}}) = \min(450,\; 8 \times 50) = 400\text{ GB/s}.
   $$
   （这与后文 NCCL `src/tuning/ring.cc:38` 中 `busBw = bwInter * nChannels = 25 GB/s × 16 = 400 GB/s` 完全吻合！）所以 8 机 8×400G H100 跑 `all_reduce_perf` 达到 **`350–380 GB/s`** 才算接近线速；如果机器只配了 1×400G 或 2×200G（整机聚合仅 `50 GB/s`），那它的 `AllReduce` 上限才会降到 `50 GB/s`。
3. **跨机 `AllToAll`（$M \ge 2$，例如 MoE Dispatch／Combine）**：每张 GPU 发送的是**各自独立、互不相同**的数据块 $S$，机内无法合并降维！本机 8 张卡共有 $8 \times \frac{M-1}{M} S$ 必须经 8 张 NIC 离开节点，平均每张 NIC 必须独自扛下 $\frac{M-1}{M} S$。因此跨机 `alltoall_perf` 的 `busbw` 物理天花板瞬间退回**单卡 NIC 线速 $B_{\text{NIC}} = 50\text{ GB/s}$**（实测健康值约 `42–48 GB/s`，多机占比越小机内 NVLink 混合拉高越多）。

把这两条并排看，开篇“现象 A”的谜底就彻底解开了：在同一套 8×400G 集群上，**`alltoall_perf` 跑出 `44.5 GB/s` 是 89% 线速的健康表现，而 `all_reduce_perf` 若只跑出 `45 GB/s` 则是丢了将近 90% 带宽的严重事故！**

### 2.2 两个正交维度：算法轴（走哪张图）与协议轴（每跳怎么同步）

在任何物理拓扑上，集合通信耗时都可以分解为固定启动项与数据搬运项：

$$
T(S) \approx L_{\text{startup}}(\text{algo}, \text{proto}, N) + \frac{S}{B_{\text{alg}}(\text{algo}, \text{proto}, N)}.
$$

NCCL 用两个几乎正交的轴来分别优化这两项：

1. **算法轴（Algorithm）**：决定 rank 间的逻辑连接图，决定跳数是 $O(N)$ 还是 $O(\log N)$，以及是否借助 NVSwitch 硬件完成网内规约。核心选项包括 `Ring`、`Tree`（双二叉树）、`NVLS` 与 `NVLS_Tree`（另有网络交换机内规约 `CollNetDirect`／`CollNetChain` 及超大节点 `AllGather`/`ReduceScatter` 算法 `PAT`）。
2. **协议轴（Protocol）**：决定相邻两跳之间**怎样传递有效数据与“数据已就绪”的同步标记**。`LL`、`LL128` 与 `Simple` 本质是在“把同步 flag 夹进数据里免除独立 memory fence”和“把多少线速让给 flag”之间做三档权衡。

---

## 3. 用具体例子走一遍

### 3.1 算法轴：Ring、双二叉树（Double Binary Tree）与 NVLS-Tree

#### 为什么 Ring 在大规模集群上会被小消息拖垮？

按 [05.02](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) 的推导，$N$ 卡逻辑环做一次 `AllReduce` 必须串行推进 $2(N-1)$ 步：

- $N = 8$（单机 8 卡）：仅 $14$ 步且全在 NVLink 上；按 `LL` 每跳 `0.6 μs` 计，跳数累加延迟不到 `10 μs`。
- $N = 512$（64 机 × 8 卡）：跳数暴涨到 **$1022$ 步**（其中 $126$ 步跨网卡、$896$ 步机内）！哪怕只传 4 KiB 小张量，也必须沿环走完上千跳，在 NCCL `v2.32.7-1` 模型下 `Ring/Simple` 的启动延迟高达 `6.75 ms`。

#### 为什么单棵二叉树带宽减半，而“双二叉树”能兼得 $O(\log N)$ 延迟与满带宽？

为了把 $O(N)$ 跳压成 $O(\log N)$ 跳，直观做法是建一棵二叉树：先叶子向根规约（Reduce-up），再根向叶子广播（Broadcast-down），总深度仅 $2\log_2 N$。

亲手数一下 8 个节点（`0..7`）的单棵二叉树，就能一眼看穿它的短板：

```text
Tree 0（奇数为叶子，偶数为内部节点）：
  0 ── 4
      / \
     2   6
    / \ / \
   1  3 5  7
```

- 内部节点 `2`、`4`、`6` 既连父节点又连 **2 个子节点**：广播每 1 块数据要向下发 2 份，出带宽被 2 个子节点平分；
- 叶子节点 `1`、`3`、`5`、`7` 只有父边，另一半全双工发／收能力彻底闲置。

因此，单棵二叉树最高只能打到约 **50% 的全双工带宽**。

**Sanders、Speck 与 Träff（2009）** 在 *Parallel Computing* 发表的经典论文 *Two-tree algorithms for full bandwidth broadcast, reduction and scan* 给出了完美解法：同时构造**两棵互补二叉树 $T_0$ 与 $T_1$**，要求任何非根节点在 $T_0$ 里是内部节点时，在 $T_1$ 里必须是叶子节点，反之亦然！

按 NCCL `src/graph/trees.cc`（`ncclGetDtree`）对偶数 $N = 8$ 的构造规则，将 $T_0$ 按 `rank' = 7 - rank` 做镜像即得 $T_1$：

```text
Tree 0 (原树)                  Tree 1 (镜像 7 - rank)
  0 ── 4                         7 ── 3
      / \                            / \
     2   6                          5   1
    / \ / \                        / \ / \
   1  3 5  7                      6  4 2  0
```

逐个检查每个 rank 在两棵树上的角色：

| Rank | 在 $T_0$ 中的子节点数 | 在 $T_1$ 中的子节点数 | 两棵树合计子节点数 |
| :---: | :---: | :---: | :---: |
| `1, 3, 5` | 0（叶子） | 2（内部节点） | **2** |
| `2, 4, 6` | 2（内部节点） | 0（叶子） | **2** |
| `0` | 1（根，孩子为 `4`） | 0（叶子） | **1** |
| `7` | 0（叶子） | 1（根，孩子为 `3`） | **1** |

把待规约数据对半分，一半走 $T_0$、一半走 $T_1$ 并发流水线执行：每个节点在一棵树当内部节点（半份数据 × 2 倍转发 = 满载一半）、在另一棵树当叶子（半份数据 = 满载另一半），合起来恰好打满 **100% 全双工链路带宽**，同时保留了 **$O(\log N)$ 的树深启动延迟**！当 $N$ 为奇数时，NCCL 改用循环右移 1 位（`(rank - 1 + nranks) % nranks`），同样实现奇偶角色互换。

#### 为什么 Hopper+ 还要引入 NVLS 与 NVLS-Tree？

在 8 卡 NVSwitch 节点上，经典双二叉树在**机内**依然要把 8 张卡串成链（来回 $2 \times (8-1) = 14$ 跳），既耗时又消耗 GPU SM 做中间规约。

Hopper（SM90）搭配第 3 代 NVSwitch 引入了 **NVLink SHARP（NVLS）**——由 NVSwitch 芯片硬件直接执行多播（multicast）与网内规约（`multimem` 内存指令）：

- **单机 `NVLS`**：8 张卡同时把分片写向 NVSwitch 多播地址，交换机硬件就地规约并广播回所有 GPU，机内链式跳数坍缩为单次硬件多播往返；
- **跨机 `NVLS_Tree`**：**机内用 NVLS 一步规约／多播，机间把每台机器视为一个节点再跑双二叉树**。这样既省去机内 14 跳延迟，又在机间维持 $O(\log(\text{nNodes}))$ 跳数与满整机聚合 NIC 线速（后文 `src/tuning/nvls.cc:117` 直接印证）。

---

### 3.2 协议轴：`LL`（50%）、`LL128`（93.75%）与 `Simple`（100%）

明确了逻辑图，再看相邻两张 GPU 之间怎样同步单跳数据。如果发送端先写完一大块数据，再发一次系统级内存屏障 `fence_acq_rel_sys()`，最后更新独立的 `tail` 步进计数器通知接收端，虽然传输线上 100% 是有效数据，但每跳都要支付微秒级的屏障 + 独立 flag 握手延迟。

NCCL 为此提供了三档协议，用不同粒度的“数据内嵌 flag”在延迟和载荷效率之间分层取舍：

| 协议 | 物理帧布局（Verified in NCCL `v2.32.7-1`） | 理论载荷比 | 同步方式 | 优势区间 | 工程代价与安全边界 |
| --- | --- | :---: | --- | --- | --- |
| **`LL`**（Low Latency） | 16 B `ncclLLFifoLine`：`data1(4B) \| flag1(4B) \| data2(4B) \| flag2(4B)` | **50.0%** | 单条 16B `st.volatile` 把数据与 flag 同时写出；接收端轮询 `flag1 == flag && flag2 == flag`，**免独立 fence** | 极小消息（如 `< 1 MiB`）：NVLink 单跳仅 `0.6 μs`，NET 仅 `2.7–5.0 μs` | 带宽天然腰斩，且跨机受 `llMaxBws` 硬封顶（Hopper 4+ 机仅 `35 GB/s`） |
| **`LL128`** | 128 B 缓存行：`15 × 8B data (120B) \| 1 × 8B flag (8B)` | **93.75%**（`120/128`） | 依赖 NVLink 128B 合并写原子／顺序性：行尾 8B flag 到达即代表整行 120B 数据落盘 | 中等消息（几 MiB 至上百 MiB）：低延迟且逼近线速 | **强硬件约束**：要求 `intraType <= PATH_NVB`，在不保证 128B 原子顺序的 PCIe Switch 上强开可能导致**静默数据损坏** |
| **`Simple`** | 整块连续 FIFO 或直接用户缓冲区（DirectWrite／NetReg） | **~100%** | 写完整 chunk 后显式执行 `fence_acq_rel_sys()`，再更新 `connStepPtr` 通知对端／代理线程 | 大消息及所有 `NVLS`/`NVLS_Tree` 场景：吃满 100% 物理线速 | 需攒 chunk + 显式 fence + 代理握手，单跳延迟最高（NVLink `3.4–4.0 μs`，NET `14.0 μs`） |

用一个具体数字对比 8 机 64 卡（整机 8×400G = `400 GB/s` NIC）上的行为：

- **4 KiB 小消息**：数据搬运本身不到 `0.3 μs`，全看固定延迟——`Tree/LL` 总耗时仅 `45.4 μs`，而 `Tree/Simple` 仅固定延迟就要 `148.4 μs`，慢了 3 倍多；
- **8 MiB 中消息**：`Tree/LL` 被跨机 `llMaxBws = 35 GB/s` 死死锁住（搬运需 `472 μs`），而 `Tree/LL128` 带宽跃升至 `345 GB/s`（`400 × 0.92 × 93.75%`），总耗时仅 `130.4 μs`，立刻反超；
- **256 MiB 大梯度桶**：数据传输超过 1.3 ms，启动延迟被摊薄；此时 `LL128` 损失的 6.25% 载荷和 Tree 的 8% 管线损耗变成实打实的数百微秒差距，`NVLS_Tree/Simple` 以 `400 GB/s` 满速胜出（总耗时 `1.47 ms`）。

### 3.3 端到端流程图：从拓扑探测到跨机排障

下图串起了 NCCL `v2.32.7-1` 从拓扑发现、通道搜索、代价模型选型到跨机掉速排查的完整决策流（[Mermaid 图源](figures/nccl-algo-proto-selection.mmd)）：

```mermaid
flowchart TD
    A["1. 硬件拓扑探测 (ncclTopoGetSystem / XML)"] --> B["2. 计算设备路径与 GDR 检查 (ncclTopoComputePaths / ncclTopoCheckGdr)"]
    B --> C["路径分级: NVL / NVB / PIX / PXB / P2C / PXN / PHB / SYS"]
    C --> D["3. 通道图搜索 (ncclTopoCompute)"]
    D --> D1["Ring 图: nChannels 与跨机 NIC 绑定"]
    D --> D2["Balanced Tree 图: 机内链 + 机间双二叉树 (ncclGetDtree)"]
    D --> D3["NVLS 图: Hopper+ 且含 NVSwitch 时开启"]

    D1 --> E["4. 代价模型建表 (ncclTuningInit)"]
    D2 --> E
    D3 --> E
    E --> F["5. Launch 时选型 (fillCollTuningInput -> ncclTuningCompute)"]

    F --> G{"枚举合法 (Algorithm, Protocol) 预测 T = lat + nBytes / (1000 * algbw)"}
    G --> H1["极小消息: Tree / Ring + LL (50% 载荷且受 llMaxBws 封顶, 无独立 fence)"]
    G --> H2["中等消息: Tree / Ring + LL128 (93.75% 载荷, 需 NVLink 128B 原子写)"]
    G --> H3["大消息 (多机含 NVSwitch): NVLS_Tree + Simple (机内单跳多播 + 100% 载荷)"]
    G --> H4["大消息 (无 NVSwitch): Tree / Ring + Simple (100% 载荷, 显式 fence + tail)"]

    H3 --> T0["6. 跨机 busbw 排障 (AllReduce 对照整机聚合 NIC, AllToAll 对照单卡 NIC)"]
    H4 --> T0
    T0 --> T1{"Using network IB?"}
    T1 -- "否: NET/Socket" --> R1["SOCKET_FALLBACK: 查 NCCL_IB_DISABLE / HCA / 容器挂载"]
    T1 -- "是" --> T2{"typeInter 为 PIX/局部轨?"}
    T2 -- "否: SYS/PHB/PXB" --> R2["PXB_SYS_MISMATCH: 查 nvidia-smi topo -m / topo.xml / PXN"]
    T2 -- "是" --> T3{"所有通道日志含 /GDRDMA?"}
    T3 -- "否" --> R3["GDR_DISABLED: 查 nvidia-peermem / ACS / NCCL_NET_GDR_LEVEL"]
    T3 -- "是" --> T4{"大消息协议为 Simple 且通道充足?"}
    T4 -- "否" --> R4["PROTO_OVERRIDE / UNDER_CHANNELLED: 清理 NCCL_PROTO / MAX_NCHANNELS"]
    T4 -- "是" --> R5["NCCL 侧正常 -> 查底层 RoCEv2/IB 拥塞 (PFC / ECN / ECMP, 见 09.03)"]
```

---

## 4. 从原理走到当前代码

本节所有源码追踪均固定在官方仓库 [`NVIDIA/nccl`](https://github.com/NVIDIA/nccl) 默认分支 `origin/master` 的 tag **`v2.32.7-1`**（完整 commit SHA：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`，获取时间 `2026-12-02T15:23:12+08:00`），所有原文摘录与许可证已归档至 [`evidence/upstream/nccl/`](evidence/upstream/nccl/SOURCE_METADATA.json)。

> **版本架构演进说明**：大量早期博客和面试资料把 NCCL 代价模型写在 `src/graph/tuning.cc`（`ncclTopoTuneModel` 与 `ncclTopoGetAlgoTime`）。在本次核验的 **`v2.32.7-1`** 中，这两个历史声明仍保留在 [`src/include/graph.h:219-220`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L219-L220)，但真实实现已经模块化重构到 **`src/tuning/`**（`tuning.cc`、`cost_model.cc`、`ring.cc`、`tree.cc`、`nvls.cc`、`tuning_general.cc` 与 `model.h`），launch 期调度入口也迁至 `src/enqueue/task_prep/task_pretuning.cc` 与 `src/enqueue/enqueue.cc`。以下全部追踪 `v2.32.7-1` 实际执行路径。

### 4.1 阶段一：拓扑发现、路径分级与 GDR 判定

**这段源码回答什么问题？** NCCL 初始化时怎样摸清本机 GPU、NVSwitch 和 NIC 的连接结构，搜索出多条并行通道，并判定能否开启 GPUDirect RDMA？

在 [`src/init.cc:1443-1528`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L1443-L1528) 中，NCCL 按固定流水线构建通信图：

1. 若设置了 `NCCL_TOPO_DUMP_FILE`，调用 `ncclTopoGetSystem(comm, NULL, dumpXmlFile)` 将融合后的全机 XML 拓扑写出（见 [`src/graph/topo.cc:2169-2172`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L2169-L2172)）；
2. 执行 `ncclTopoGetSystem` → `ncclTopoComputePaths` → `ncclTopoTrimSystem`（裁掉不可见 GPU 与未用 NIC）→ 再次 `ncclTopoComputePaths` → `ncclTopoSearchInit`；
3. 依次对 `ringGraph`（`NCCL_TOPO_PATTERN_RING`）、`treeGraph`（`NCCL_TOPO_PATTERN_BALANCED_TREE`，固定与 Ring 等通道数）、`collNet*Graph` 以及 `nvlsGraph`（当 `comm->nvlsSupport` 为真时）调用 `ncclTopoCompute`，再由 `ncclTopoPrintGraph` 输出 `Pattern ..., nChannels ..., bw .../..., type .../...` 日志（见 [`src/graph/search.cc:1494-1527`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L1494-L1527)）。

路径距离分级定义在 [`src/include/graph.h:120-158`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L120-L158)（数值越小越近）：

```text
LOC(0) < NVL(1) < NVB(2) < C2C(3) < PIX(4) < PXB(5) < P2C(6) < PXN(7) < PHB(8) < SYS(9) < NET(10) < DIS(11)
```

排障中最关键的跨机路径字段是 `typeInter`：`PIX` 表示 GPU 与 NIC 共挂同一 PCIe Switch（最优），`PXB` 跨越多个 PCIe Switch，`PXN` 借由 NVLink 走同机本地 GPU 代理出网，而 `PHB`/`SYS` 则穿过了 CPU Host Bridge 甚至跨 NUMA 互连（UPI／QPI）。

为什么路径一旦退化到 `PHB`/`SYS` 往往同时丢失 GPUDirect RDMA？看 [`src/graph/paths.cc:536-565`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L536-L565) 中 `ncclTopoCheckGdr` 的核心判断（本地归档见 [`paths.cc-L487-L579.txt`](evidence/upstream/nccl/paths.cc-L487-L579.txt)）：

```cpp
// Check if we are close enough that it makes sense to enable GDR
int netGdrLevel = PATH_PXB;
if (ncclParamNetGdrC2c()) {
  bool gdrSupport = system->cuMemGdrSupport && system->minDriverVersion >= 13040;
  if (gpu->gpu.mloPart == NCCL_TOPO_UNDEF || gdrSupport) netGdrLevel = PATH_P2C;
}
NCCLCHECK(ncclGetLevel(&ncclTopoUserGdrLevel, NULL, "NCCL_NET_GDR_LEVEL"));
if (ncclTopoUserGdrLevel != -2) netGdrLevel = ncclTopoUserGdrLevel;
int distance = gpu->paths[NET][n].type;
if (distance == PATH_PXN) {
  // In case of PXN, use the intermediate GPU distance instead
  ...
}
if (distance > netGdrLevel) {
  // GPU Direct RDMA Disabled -> 退回主机内存拷贝
  return ncclSuccess;
}
```

默认 `netGdrLevel` 为 `PATH_PXB`（C2C 平台提升至 `PATH_P2C`）。当 GPU 到 NIC 的距离退化到 `PHB`（8）或 `SYS`（9）时，`distance > netGdrLevel` 立刻触发，NCCL 自动关闭 GDRDMA，随后 [`src/transport/net.cc:323-325`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L323-L325) 打印的通道日志中 `/GDRDMA` 后缀消失；且只要有任意一条通道 `req.useGdr == 0`，[`src/transport/net.cc:374`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L374) 就会置 `comm->useGdr = 0`。

通道搜索函数 `ncclTopoCompute`（[`src/graph/search.cc:1245-1420`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L1245-L1420)）采用“从高目标带宽向下回溯”策略：先以最高单通道带宽尝试全一致通道（`sameChannels = 1`），无解时依次放宽 `sameChannels` → 降级简化树 → 放宽 `typeIntra`/`typeInter` → 尝试 `crossNic` → 降低 `speedArray[++speedIndex]`。此外 [`search.cc:1306`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L1306) 明确要求：`NVLS` 必须在节点存在 NVSwitch（`system->nodes[NVS].count > 0`）且 `ccMin >= 90`（Hopper+）时才开启。

### 4.2 阶段二：双二叉树实现与原始论文差异

**这段源码回答什么问题？** 第 3.1 节的互补双二叉树，在 NCCL 里是怎样用位运算与镜像／移位直接落地的？

查看 [`src/graph/trees.cc:90-112`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc#L90-L112)（完整归档于 [`trees.cc-L1-L112.txt`](evidence/upstream/nccl/trees.cc-L1-L112.txt)）：

```cpp
ncclResult_t ncclGetDtree(int nranks, int rank, int* s0, int* d0_0, int* d0_1, int* parentChildType0, int* s1,
                          int* d1_0, int* d1_1, int* parentChildType1) {
  // First tree ... use a btree
  ncclGetBtree(nranks, rank, s0, d0_0, d0_1, parentChildType0);
  // Second tree ... mirror or shift
  if (nranks % 2 == 1) {
    int shiftrank = (rank - 1 + nranks) % nranks;
    ...
  } else {
    int u, d0, d1;
    ncclGetBtree(nranks, nranks - 1 - rank, &u, &d0, &d1, parentChildType1);
    *s1 = u == -1 ? -1 : nranks - 1 - u;
    *d1_0 = d0 == -1 ? -1 : nranks - 1 - d0;
    *d1_1 = d1 == -1 ? -1 : nranks - 1 - d1;
  }
  return ncclSuccess;
}
```

对照 **Sanders、Speck 与 Träff（2009）** 原论文，NCCL 实现有三处工程演化：

1. **机内链 + 机间双树的层级结构**：原论文面向扁平同构全双工网络；NCCL 只在**节点间**（`nNodes`）构造双二叉树，**节点内**通过 NVLink 链串起同机 GPU（`localRanks - 1` 跳），充分利用机内超高带宽。
2. **仅限 `AllReduce`**：[`src/tuning/tree.cc:23-28`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tree.cc#L23-L28) 将 `AllGather`、`ReduceScatter`、`Broadcast`、`Reduce` 全部硬禁用。
3. **多卡分摊 NIC 负载**：利用 `NCCL_TOPO_PATTERN_BALANCED_TREE`（[`src/include/graph.h:163-165`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L163-L165)）将父边 + 一个子边挂在头卡，另一个子边分摊到同机另一张 GPU／NIC，消除单卡 NIC 热点。

### 4.3 阶段三：代价模型建表与 Launch 实时选型

**这段源码回答什么问题？** NCCL 究竟用什么公式把 `Ring`、`Tree`、`NVLS_Tree` 和 `LL`、`LL128`、`Simple` 放到同一把尺子上比快慢？

在 `ncclTuningInit`（[`src/tuning/tuning.cc:42-105`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning.cc#L42-L105)）中，NCCL 先加载默认硬件常量表 `ncclTunerConstantsDefaults`（[`src/tuning/cost_model.cc:148-235`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/cost_model.cc#L148-L235)），再分别调用各算法初始化函数填充 `generalLatencies[coll][algo][proto]` 与 `generalBandwidths[coll][algo][proto]`：

- **协议载荷效率**（[`src/tuning/model.h:39-41`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/model.h#L39-L41)）：
  ```cpp
  inline float ncclTuningProtoBWFactor(int proto) {
    return (proto == NCCL_PROTO_LL) ? 0.5f : (proto == NCCL_PROTO_LL128) ? 120.0f / 128.0f : 1.0f;
  }
  ```
- **Ring 模型**（[`src/tuning/ring.cc:35-88`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc#L35-L88)）：
  - `busBw = bw * comm->graphs[algo].nChannels`（多机时 `bw = bwInter`，例如 16 通道 × `25 GB/s` = 整机聚合 `400 GB/s`）；`LL` 乘 `0.5` 并受 `llMaxBws` 封顶（Hopper 4+ 机为 `35.0 GB/s`），`LL128` 按 `0.92`（`/*120.0/128.0*/`）与每通道上限裁剪，随后乘 `nRanks / nSteps` 折算回 `algbw`；
  - 延迟按 `(nSteps - nInterSteps) * intraLat + nInterSteps * interLat` 随 $N$ 线性增长，且多机 `Ring/Simple` 在 [`ring.cc:117-139`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc#L117-L139) 乘以平台期惩罚系数 `plateauFactor`（Ampere+ 为 `1.4`）。
- **Tree 模型**（[`src/tuning/tree.cc:32-59`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tree.cc#L32-L59)）：
  - `AllReduce` 总线带宽乘以 `0.92` 并受 `perChMaxTreeBw` 限制；
  - 延迟为 `baseLat + 2 * ((nRanks / nNodes - 1) * intraLat + log2i(nNodes) * interLat)`（机内链 + 机间 $O(\log(\text{nNodes}))$ 树），模拟阶段再叠按对数尺寸分桶的 `treeCorrectionFactor`。
- **NVLS / NVLS-Tree 模型**（[`src/tuning/nvls.cc:22-119`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/nvls.cc#L22-L119)）：
  - 强制只启用 `NCCL_PROTO_SIMPLE`；`NVLS_Tree` 仅限多机 `AllReduce`；
  - 机内带宽享受 NVSwitch 网内规约增益 `2.0f * nvlsEfficiency`（Hopper 为 `0.85`，见 [`model.h:34`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/model.h#L34)），机间受 `interBw` 约束；
  - `NVLS_Tree` 延迟为 `intraLat + 2 * log2i(nNodes) * interLat`（机内链坍缩为单跳硬件多播）。
- **`LL128` 硬件守卫**（[`src/tuning/cost_model.cc:125-145`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/cost_model.cc#L125-L145)）：
  - `isLL128Enabled` 要求 `intraType <= PATH_NVB` 且 `interType <= PATH_PXB`（Hopper+ 且 `NCCL_LL128_C2C=1` 时放宽到 `PATH_PXN`），否则在用户未强制指定时自动关闭 `LL128`。

运行期发起集合通信时，[`src/enqueue/task_prep/task_pretuning.cc:24-87`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/task_prep/task_pretuning.cc#L24-L87) 先填充 `ncclTuningInput_t`（含 `nBytes`、注册缓冲区与 `nvlsSupport`），随后 [`src/enqueue/enqueue.cc:2267-2294`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L2267-L2294) 调用 `ncclTuningCompute`，通过 [`src/tuning/tuning_general.cc:58-73`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning_general.cc#L58-L73) 的 `ncclTuningGetTime` 计算每个合法候选的微秒耗时：

```cpp
float time = lat * latCount * precision_ratio;
if (bw > 0) time += inputs->nBytes / (1000 * bw) * precision_ratio;
```

最终由 `ncclTuningSelectBestTuning`（[`src/tuning/tuning.cc:153-173`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning.cc#L153-L173)）挑出耗时最短的 `(algo, proto)` 并打印 `Best tuning, algorithm, %s, protocol, %s`。顺带一提，[`tuning_general.cc:64-68`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning_general.cc#L64-L68) 还内置了一条 FP8 精度保护：`fp8` 规约在 `nRanks > 8` 时会把 `Ring` 的预测时间乘以 `1024.0`，避免长环串行累加放大低精度舍入误差。

### 4.4 阶段四：三档协议设备端同步源码核验

- **`LL`**（[`ll__types.h:14-26`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/impl/ll__types.h#L14-L26)、[`prims_ll.h:102-152`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h#L102-L152)）：`ncclLLFifoLine` 固定 16 字节（`data1, flag1, data2, flag2`）；`storeLL` 用单条 `st.volatile.global.v4.u32` 写入，`readLL` 用 `ld.volatile.global.v4.u32` 自旋等待两个 flag 均匹配。
- **`LL128`**（[`ll128__types.h:13-15`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/impl/ll128__types.h#L13-L15)）：`NCCL_LL128_LINESIZE = 128`，共 16 个 `uint64_t`，其中 `DATAELEMS = 15`（120 B 数据 + 8 B flag）。
- **`Simple`**（[`prims_simple.h:168-175`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L168-L175)）：`postPeer` 在推进 `connStepPtr` 前显式调用 `fence_acq_rel_sys()`，以完整内存屏障换取 100% 载荷效率。

### 4.5 代价模型推演：规模从 8 → 64 → 512 卡，拐点怎样移动？

> **数据口径说明**：下表数据为**本节 CPU 代价模型解析推演结果**（依据 NCCL `v2.32.7-1` `cost_model.cc` Hopper 参数，单卡 NVLink `450 GB/s`、8×400G 整机聚合 NIC `400 GB/s`、跨机 `llMaxBws = 35 GB/s`，省略了分桶 `treeCorrectionFactor` 与对称内核 `symk` 分支，完整 JSON 见 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)），用于定量理解拐点移动规律，不等同于特定物理机群的 GPU 实测曲线。

| 集群规模 | NVLS 支持 | 极小消息区间 | 中消息区间 | 大消息区间 | 超大消息区间 |
| --- | :---: | --- | --- | --- | --- |
| **8 卡（1 机）** | 仅机内（`NVLS_Tree` 禁用） | `Ring / LL`（`0–1.99 MiB`） | `Tree / LL128`（`1.99–24.06 MiB`）→ `Ring / LL128`（`24.06–56.65 MiB`） | `Ring / Simple`（`>= 56.65 MiB`） | `Ring / Simple` |
| **64 卡（8 机）** | 开启 | `Tree / LL`（`0–0.70 MiB`） | `Tree / LL128`（`0.70–82.53 MiB`） | `NVLS_Tree / Simple`（`>= 82.53 MiB`） | `NVLS_Tree / Simple` |
| **64 卡（8 机）** | 关闭 | `Tree / LL`（`0–0.70 MiB`） | `Tree / LL128`（`0.70–176.21 MiB`） | `Tree / Simple`（`176.21–1283.48 MiB`）→ `Ring / LL128`（`1283.48–1559.24 MiB`） | `Ring / Simple`（`>= 1559.24 MiB`） |
| **512 卡（64 机）** | 开启 | `Tree / LL`（`0–1.08 MiB`） | `Tree / LL128`（`1.08–170.58 MiB`） | `NVLS_Tree / Simple`（`>= 170.58 MiB`） | `NVLS_Tree / Simple` |
| **512 卡（64 机）** | 关闭 | `Tree / LL`（`0–1.08 MiB`） | `Tree / LL128`（`1.08–260.83 MiB`） | `Tree / Simple`（`260.83–14315.92 MiB`） | `Ring / Simple`（`>= 14315.92 MiB`） |

这张表直观揭示了三个决定线上性能的关键事实：

1. **为什么大规模集群严禁强锁 `Ring`**：从 64 卡扩到 512 卡，`Tree/LL` 启动延迟只从 `45.2 μs` 涨到 `75.2 μs`（`1.66x`），而 `Ring/Simple` 从 `819.3 μs` 暴涨到 **`6746.3 μs`**（`8.23x`）。在 400 GB/s 高速跨机网络下关闭 NVLS 时，`Ring/Simple` 直到 **`~14.0 GiB`** 才能靠 8% 带宽微弱优势摊平 `6.75 ms` 的启动开销——对常规百 MiB 级梯度桶而言几乎永无出头之日。
2. **为什么 `NVLS_Tree` 在多机训练大消息区占绝对优势**：512 卡下 `NVLS_Tree/Simple` 启动延迟仅 `275.8 μs`（不到 `Ring/Simple` 的 `1/24`），同时可吃满整机聚合 `400 GB/s` 线速，超过约 `170.6 MiB` 即全面接管。
3. **下包络涌现现象**：64 卡关闭 NVLS 时，在 `1283.48–1559.24 MiB` 间出现了一段窄窗口由 `Ring/LL128` 胜出——因为 `Ring/LL128` 有效带宽（`400 × 93.75% = 375 GB/s`）略超 `Tree/Simple`（`400 × 0.92 = 368 GB/s`），且绕开了 `Ring/Simple` 的 `1.4x` 平台期延迟惩罚。这再次说明 NCCL 的决策来自连续代价函数下包络，而非粗糙的手工规则。

---

## 5. 工程上怎样选择与验证

### 5.1 关键调优环境变量：收益、代价与失效边界

| 环境变量 | 控制对象 | 常见适用场景 | 潜在代价与失效边界 |
| --- | --- | --- | --- |
| `NCCL_DEBUG=INFO`<br>`NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING` | 启动拓扑与选型日志 | 几乎所有跨机掉速定位的第一步 | `TUNING`/`TRACE` 在高频小算子下日志量大，仅排障或采样使用 |
| `NCCL_TOPO_DUMP_FILE=topo.xml` | 导出 NCCL 感知的 XML 硬件拓扑 | 排查 PCIe／NUMA／NIC 亲和错配与容器设备挂载异常 | 仅初始化写一次，几乎零运行开销 |
| `NCCL_ALGO` | 允许或排除算法（如 `^Ring`、`allreduce:Tree`） | 定向 A/B 验证或规避特定算法驱动问题 | 全局强锁 `Ring` 会重创大规模小消息；强锁 `Tree` 对 `AllGather`/`ReduceScatter` 无效 |
| `NCCL_PROTO` | 允许或排除协议（如 `^LL128`） | 排查特定 PCIe／芯片组兼容性问题 | **生产严禁随意强开 `NCCL_PROTO=LL128`**（不支持平台存在静默数据损坏风险）；大消息强锁 `LL` 会把 400G 集群压到 `~35 GB/s` |
| `NCCL_MIN_NCHANNELS`<br>`NCCL_MAX_NCHANNELS` | 通信通道数下限／上限（每通道占用 GPU 上一组 CTA） | 多 NIC 吃不满时抬高下限，或重叠训练中压低通道数归还 SM 给 GEMM | 通道过少打不满多张 NIC；通道过多会抢占计算 SM，使端到端训练 MFU 反而下降 |
| `NCCL_NET_GDR_LEVEL` | 开启 GDRDMA 的最大路径距离（默认 `PXB`/`P2C`） | 核实是否因拓扑距离超限导致 GDR 关闭 | 在跨 NUMA（`SYS`）强设 `NCCL_NET_GDR_LEVEL=SYS` 虽能拉起 GDR，但 UPI/QPI 拥塞可能导致抖动，治本仍是修复 GPU-NIC 亲和 |
| `NCCL_CROSS_NIC` | 是否允许单条 Ring/Tree 跨不同轨道 NIC（`0`/`1`/`2`） | 非 Rail-Optimized 拓扑或单轨容错 | 在标准 Rail-Optimized Fat-Tree 上强开可能放大跨 Spine 流量与 ECMP 碰撞（见 [09.03](../03-lossless-network-pfc-ecn-load-balancing/README.md)） |

### 5.2 跨机带宽掉速 6 步分诊 SOP

当多机 `all_reduce_perf`（如 `512 MiB`）实测 `busbw` 显著低于 **整机聚合 NIC 线速的 80%**（8×400G 节点低于 `320 GB/s`），或 `alltoall_perf` 显著低于 **单卡 NIC 线速的 80%**（单卡 400G 低于 `40 GB/s`）时，开启 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING`，按下面固定顺序逐层排除：

1. **第 1 步：看 `Using network`——是不是回退到 `Socket` 了？**
   - 特征：`NCCL INFO Using network Socket` 或 `via NET/Socket/0`；带宽跌至线速 3%–15%（如 `12.4 GB/s`）。
   - 修复：查 `NCCL_IB_DISABLE`、容器 `/dev/infiniband` 挂载、`ibv_devinfo -v` 端口 `PORT_ACTIVE` 状态以及 RoCE 下 `NCCL_IB_GID_INDEX`。
2. **第 2 步：看 `Pattern ... type intra/inter`——GPU 到 NIC 是不是跨了 NUMA（`SYS`/`PHB`）？**
   - 特征：`type NVL/SYS`（期望 `NVL/PIX`），且常连带触发 GDR 关闭；带宽跌至约 30%–40%（如 `152 GB/s`）。
   - 修复：用 `nvidia-smi topo -m` 与 `NCCL_TOPO_DUMP_FILE=topo.xml` 核对物理亲和，修正 `CUDA_VISIBLE_DEVICES` 与 `NCCL_IB_HCA` 对应关系，确认未误关 `NCCL_PXN_DISABLE`。
3. **第 3 步：看每条 `Channel ... via NET/IB/...`——是否全部带 `/GDRDMA`？**
   - 特征：`typeInter` 虽是 `PIX`，但部分或全部通道只打印 `via NET/IB/0` 而缺少 `/GDRDMA`（缺任意一条就会置 `comm->useGdr = 0` 拖垮全组）；数据经 Host DRAM 二次搬运，带宽跌至约 30%–40%（如 `135 GB/s`）。
   - 修复：查 `nvidia_peermem` 模块或内核 `dma-buf`、BIOS PCIe ACS 关闭状态以及是否误设 `NCCL_NET_GDR_LEVEL=0`/`LOC`。
4. **第 4 步：看环境变量与 `Best tuning`——大消息是否被错锁 `LL` 或排除 `Simple`？**
   - 特征：`NCCL_PROTO set by environment to LL`（或 `^Simple`），`Best tuning, ..., protocol, LL`；带宽被死死卡在 `llMaxBws`（如 Hopper 多机仅 `~34 GB/s`，利用率不到 10%！）。
   - 修复：`unset NCCL_PROTO NCCL_ALGO`，交回代价模型自动选型。
5. **第 5 步：看 `nChannels`——是不是通道数太少喂不满多张 NIC？**
   - 特征：`nChannels 2` 或误设 `NCCL_MAX_NCHANNELS=2`；带宽跌至 `~92 GB/s`（约 23%）。
   - 修复：解除过低的 `NCCL_MAX_NCHANNELS`，按 `4 / 8 / 16` 步长扫描找到喂满线速且不明显抢占训练 SM 的最小通道数。
6. **第 6 步：NCCL 日志全绿但依然掉速——转向底层网络拥塞／丢包！**
   - 特征：`Using network IB` + `NVL/PIX` + 全通道 `/GDRDMA` + 充足通道 + `NVLSTree / Simple`，但大消息 `busbw` 只有 `~210 GB/s`（约 52%）。
   - 修复：立刻衔接 [09.03 RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md)：查 `ethtool -S` 的 PFC pause、ECN/CNP、丢包重传计数与 `mlxlink` 链路误码，并用“同 Leaf 两机 → 跨 Spine 两机 → 全量多机”二分法迅速隔离故障光模块、ECMP 极化或水线错配。

---

## 6. 代码练习

本节两道练习均仅依赖 Python 标准库，可在普通 CPU 上完整运行与自测。起始代码见 [`code/exercises.py`](code/exercises.py)，单元测试见 [`code/test_answers.py`](code/test_answers.py)，命令行说明见 [`code/README.md`](code/README.md)。

### 练习一：`nccl-tests` 带宽换算与 NCCL `(Algorithm, Protocol)` 代价模型选择器

**目标**：

1. 在 [`code/exercises.py`](code/exercises.py) 中实现 `busbw_correction_factor` 与 `compute_nccl_bandwidth_metrics`，精确换算 `AllReduce`、`AllGather`、`ReduceScatter`、`Broadcast`、`AllToAll` 5 类集合通信的十进制 `algbw` 与 `busbw`（GB/s），并对非法输入抛出 `ValueError`。
2. 实现 `estimate_candidate_cost`、`select_best_algo_proto` 与 `find_allreduce_crossovers`：
   - 区分跨机 `AllReduce`（整机聚合 NIC 上限 `400 GB/s`）与跨机 `AllToAll`（单卡 NIC 上限 `50 GB/s`）；
   - 建模 `Ring`／`Tree`／`NVLS_Tree` × `LL`（50% + `llMaxBws`）／`LL128`（93.75%）／`Simple`（100%）及其合法性守卫；
   - 用精确线性下包络求出 $N \in \{8, 64, 512\}$ GPUs（8 卡／机）在开启／关闭 NVLS 下的消息尺寸切换拐点。

**验收条件**：

- `512 MiB`、耗时 `2900 μs`、64 ranks 下，`AllReduce` 的 `busbw`（`364.4706 GB/s`）精确为 `AllGather`/`ReduceScatter`/`AllToAll` 的 `2x`，`Broadcast` 满足 `busbw == algbw`；
- 多机 `AllToAll` 的 `Ring/Simple` 有效 `busbw` 为 `50 GB/s`，而 `AllReduce` 为 `400 GB/s`；
- $N$ 从 `64` 增至 `512` 时，`Ring/LL` 启动延迟增长大于 `7x`，`Tree/LL` 小于 `2x`；每个拐点区间中点与 `select_best_algo_proto` 逐点结果严格一致。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`code/answers.py`](code/answers.py)，核心设计如下：

1. **量纲与物理天花板分离**：`algbw = size_bytes / (1000.0 * time_us)`，`busbw = algbw * factor`；`_base_busbw_for_collective` 严格区分单机 NVLink、跨机 `AllToAll` 单卡 NIC 与跨机 `AllReduce` 等整机聚合 NIC。
2. **单调栈下包络精确求拐点**：把每个合法 `(algo, proto)` 视为直线 $T_i(S) = L_i + m_i S$（斜率 $m_i = 1 / (1000 \cdot B_{\text{alg},i})$），按斜率从大到小排序（同斜率留最小截距），依次求与栈顶直线的交点 $S^* = (L_{\text{new}} - L_{\text{prev}}) / (m_{\text{prev}} - m_{\text{new}})$；若 $S^* \le S_{\text{prev\_start}}$ 则弹栈淘汰被完全支配的候选。无需网格近似即可给出精确字节拐点。
3. **常见错误**：
   - 把跨机 `AllReduce` 上限误写成单卡 NIC `50 GB/s`（忽略机内 8 卡共享单份张量并条带化利用 8 张 NIC）；
   - 忘记把 `busbw` 除以折算系数换回 `algbw` 就直接拿 `size_bytes / (1000 * busbw)` 估算时间，导致 `AllReduce` 耗时被低估近一倍；
   - 漏掉 `NVLS_Tree` 仅限多机 `AllReduce + Simple` 或 `Tree` 仅限 `AllReduce` 的合法性守卫。

**运行命令**（仓库根目录执行）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code/run_answers.py \
  --output-dir /tmp/nccl-09-04-verify
```

**实测摘要**（完整数据见 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)，18 项单元测试在普通与 `-O` 模式下均 100% 通过）：

- `N = 64` 开启 NVLS：`Tree/LL`（`0–0.70 MiB`）→ `Tree/LL128`（`0.70–82.53 MiB`）→ `NVLS_Tree/Simple`（`>= 82.53 MiB`）；
- `N = 512` 开启 NVLS：`Tree/LL`（`0–1.08 MiB`）→ `Tree/LL128`（`1.08–170.58 MiB`）→ `NVLS_Tree/Simple`（`>= 170.58 MiB`，启动延迟 `275.80 μs`）；
- `N = 512` 关闭 NVLS：`Tree/Simple` 领先至 `14315.92 MiB`（`~14.0 GiB`），`Ring/Simple` 直到 `>= 14.0 GiB` 才追平其 `6746.32 μs` 启动开销。

</details>

### 练习二：确定性 `NCCL_DEBUG=INFO` 日志分诊与跨机掉速分类器

**目标**：

在 [`code/exercises.py`](code/exercises.py) 中实现 `parse_nccl_debug_log` 与 `classify_nccl_bottleneck`：

1. 解析符合 NCCL `v2.32.7-1` 格式的 `Using network`（支持含空格的插件名，如 `AWS Libfabric`）、`Channel ... via NET/.../GDRDMA`（兼容 PXN 代理 `(rank)`、`(PCI)` 与 `/flush=` 后缀）、多行 `Pattern ... nChannels ... bw ... type .../...`（跳过 `nChannels 0` 并跨行合并最差路径）、`NCCL_* set by environment to ...`（剥离句末 `.` 并按 `src/tuning/cost_model.cc` `parseList` 语义解析 `NCCL_PROTO` 的逗号列表、`^` 取反与 `<collective>:` 前缀）以及 `Best tuning, algorithm, ..., protocol, ...`。
2. 根据 `n_nodes` 与 `collective` 自动选用正确天花板（单机 `INTRA_NVLINK = 450 GB/s`、跨机 `AllReduce` 等 `INTER_NIC_NODE_AGGREGATE = 400 GB/s`、跨机 `AllToAll` `INTER_NIC_PER_GPU = 50 GB/s`），区分 8 类诊断结果（含单机日志无异常但带宽掉速的 `INTRA_NODE_NVLINK_DEGRADATION`），输出主因、次级并发问题与排序后的修复命令。

**验收条件**：

- 同一套 8×400G 集群上，`AllReduce 364 GB/s`（`91.0%`）与 `AllToAll 44.5 GB/s`（`89.0%`）均正确判定为 `HEALTHY_NEAR_LINE_RATE`；单机（`n_nodes = 1`）日志打印 `Using network Socket` 不得误判为 `SOCKET_FALLBACK`，单机无配置异常但实测掉速须归类为 `INTRA_NODE_NVLINK_DEGRADATION`；
- 哪怕仅部分通道丢失 `/GDRDMA`，仍必须识别 `GDR_DISABLED`；跨 NUMA 退化为 `SYS` 导致 GDR 关闭时，主因为 `PXB_SYS_MISMATCH` 且次级发现包含 `GDR_DISABLED`；
- `NCCL_PROTO=LL,Simple` 不得误报 `PROTO_OVERRIDE_MISMATCH`，而 `^LL128,Simple`、`LL128,LL` 与 `AllReduce:LL`（作用于 `AllReduce`）须准确捕获；小消息（如 `8 KiB`）选中 `LL` 不得误报。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`code/answers.py`](code/answers.py)，8 组典型场景的离线诊断结果归档于 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)：

| 场景 | 算子 | 实测 `busbw` | 参照天花板 | 利用率 | 主因分类 | 次级发现 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `socket_fallback` | `AllReduce` | `12.4 GB/s` | `400.0 GB/s`（整机 NIC） | `3.1%` | `SOCKET_FALLBACK` | `PXB_SYS_MISMATCH` |
| `gdr_disabled` | `AllReduce` | `135.0 GB/s` | `400.0 GB/s`（整机 NIC） | `33.8%` | `GDR_DISABLED` | 无 |
| `pxb_sys_mismatch` | `AllReduce` | `152.0 GB/s` | `400.0 GB/s`（整机 NIC） | `38.0%` | `PXB_SYS_MISMATCH` | `GDR_DISABLED` |
| `proto_override_mismatch` | `AllReduce` | `34.0 GB/s` | `400.0 GB/s`（整机 NIC） | `8.5%` | `PROTO_OVERRIDE_MISMATCH` | 无 |
| `under_channelled` | `AllReduce` | `92.0 GB/s` | `400.0 GB/s`（整机 NIC） | `23.0%` | `UNDER_CHANNELLED` | 无 |
| `external_fabric_congestion` | `AllReduce` | `210.0 GB/s` | `400.0 GB/s`（整机 NIC） | `52.5%` | `EXTERNAL_FABRIC_CONGESTION` | 无 |
| `healthy_allreduce_near_line_rate` | `AllReduce` | `364.0 GB/s` | `400.0 GB/s`（整机 NIC） | `91.0%` | `HEALTHY_NEAR_LINE_RATE` | 无 |
| `healthy_alltoall_per_gpu_nic_ceiling` | `AllToAll` | `44.5 GB/s` | `50.0 GB/s`（单卡 NIC） | `89.0%` | `HEALTHY_NEAR_LINE_RATE` | 无 |

**常见错误与验证边界**：

- **漏判半残集群的 GDR 失效**：不能只检查 `gdr_channel_count == 0`，必须检查 `non_gdr_channel_count > 0`；
- **误把 `AllToAll` 对照整机聚合 400 GB/s**：会把健康的 `44.5 GB/s` 误判为严重拥塞；
- **硬件验证边界**：本练习在 CPU 上验证确定性日志解析与归因逻辑；线上定位 `EXTERNAL_FABRIC_CONGESTION` 仍需结合真实网卡／交换机硬件计数器与多机 `nccl-tests` 二分实测。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 同一套 8 机 × 8 卡 H100 + 8×400G NDR IB 集群，为什么 `all_reduce_perf` 的健康 `busbw` 在 `360 GB/s` 左右，而 `alltoall_perf` 的健康 `busbw` 只有 `45 GB/s` 左右？ | `AllReduce` 中同机 8 张卡规约的是同一份大小为 $S$ 的全局张量，机内合并后的单份张量条带化分摊到本机全部 8 张 NIC 并行出网，故跨机 `busbw` 上限是整机聚合 NIC 线速 `8 × 50 = 400 GB/s`（对齐 NCCL `busBw = bwInter * nChannels`）；而 `AllToAll` 中每张卡发出互不相同的独立数据，无法机内合并，平均每张 NIC 必须独立扛下一张卡的跨机流量，上限退回单卡 NIC 线速 `50 GB/s`。 |
| **实现分析** | 单棵二叉树已经把跳数降到了 $O(\log N)$，NCCL 为什么还要做双二叉树（`ncclGetDtree`）？它是怎样构造第二棵树的？ | 单棵树里约一半节点是叶子（发送闲置）、内部节点要给两个孩子发（带宽减半）。按 Sanders et al.（2009），双二叉树让两棵树角色互补：偶数 rank 用镜像 `nranks - 1 - rank`、奇数 rank 用循环移位 `(rank - 1 + nranks) % nranks`，原内部节点全部变成第二棵树的叶子，数据对半并发走两棵树，同时拿满 100% 带宽和 $O(\log N)$ 延迟。此外 NCCL 机内走 NVLink 链、机间建双树，且仅用于 `AllReduce`。 |
| **方案选择** | `LL`、`LL128`、`Simple` 协议各赢在什么区间？为什么不能在所有机器上全局强设 `NCCL_PROTO=LL128`？ | `LL`（4B+4B=50%，免独立 fence，受 `llMaxBws` 封顶）赢在极小消息；`LL128`（120B+8B=93.75%）兼顾低延迟与高载荷，主导中消息；`Simple`（100%，显式 `fence_acq_rel_sys` + `connStepPtr`）主导大消息和 `NVLS`/`NVLS_Tree`。`LL128` 依赖 NVLink 的 128B 原子顺序写（`isLL128Enabled` 限制 `intraType <= PATH_NVB`），在不支持的 PCIe 路径上强开可能导致接收端先读到新 flag 却读出半截旧数据，引发静默数据损坏。 |
| **排障验证** | 线上 8 机 64 卡（8×400G）训练突然变慢，`all_reduce_perf` 512 MiB 只有 `135 GB/s`（基线 `364 GB/s`），你怎么在 5 分钟内定位根因？ | 开启 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING` 与 `NCCL_TOPO_DUMP_FILE=topo.xml`，按固定优先级排查：① `Using network` 是否回退 `Socket`；② `Pattern ... type` 是否从 `PIX` 退化到 `SYS`/`PHB`（超过默认 `PXB`/`P2C` 会自动关 GDR）；③ 所有通道是否均含 `/GDRDMA`（缺一条即拖垮全组，检查 `nvidia_peermem`／ACS／`NCCL_NET_GDR_LEVEL`）；④ `NCCL_PROTO`/`MAX_NCHANNELS` 是否被错误覆盖；⑤ 若 NCCL 日志全绿，转查网卡 `ethtool -S` 的 PFC/ECN/丢包计数并用双机二分法隔离慢链路。 |

---

## 8. 适用范围与延伸

### 教学简化与未验证边界

- **本节已验证内容**：NCCL `v2.32.7-1`（`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）源码逻辑与常量表、Sanders et al.（2009）与 `nccl-tests` 官方公式、两道纯 Python 标准库 CPU 练习与 18 项单元测试（均在 `macOS arm64` CPU 环境通过）。
- **教学简化**：练习一的代价模型提取了 NCCL 核心线性项 $L + S / (1000 \cdot B_{\text{alg}})$、Hopper 延迟与 `llMaxBws` 常量、协议载荷系数与 `Ring/Simple` 平台期系数；其中 Tree 模型为与 `nccl-tests` 保持严格统一，采用精确折算 $B_{\text{alg}} = B_{\text{bus}} / \frac{2(n-1)}{n}$ 与统一协议载荷比（`0.5`／`120/128`／`1.0`），而 `src/tuning/tree.cc:34-44` 将 $\frac{n}{2(n-1)}$ 近似为 `0.5` 并对 Tree `LL` 使用经验因子 `1/3.8`、单机 `LL128` 使用 `7/9` 且叠加对数分桶 `treeCorrectionFactor`。此外模型省略了 2 机 `bwIntra` 特判、Blackwell／Rubin 专属 `pipeline_model` 与对称内核 `sym_model`，以及外部 Tuner 插件覆盖。
- **未在物理多机 GPU 集群执行**：本节未在真实多机 H100／IB／RoCE 集群上运行 `nccl-tests` 二进制采集硬件实测曲线；文中延迟、拐点与 8 组排障场景均为模型推演或合成诊断验证，实际集群上线仍需执行物理微基准。

### 常见误区速查

1. **混淆不同算子的跨机 `busbw` 天花板**：8×400G 节点上跨机 `AllReduce` 应盯整机聚合 NIC `400 GB/s`，而跨机 `AllToAll` 应盯单卡 NIC `50 GB/s`。
2. **照搬老脚本硬锁 `NCCL_ALGO=Ring` 或 `NCCL_PROTO=LL128`**：既会破坏大规模小消息与多机 NVLS-Tree 性能，也可能在非 NVLink 路径引入静默正确性隐患。
3. **只抽查 rank 0 日志**：单机掉轨、单卡缺 `/GDRDMA` 或单根光模块误码降速都会按木桶效应拖垮全体 rank，排障时需注意跨节点全量或分组核对。

### 延伸阅读与全书导航

- 向前巩固：[05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md) · [09.01 机内互联拓扑：PCIe、NVLink 与 NVSwitch](../01-intranode-pcie-nvlink-nvswitch/README.md) · [09.02 RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md) · [09.03 RoCEv2 无损网络、PFC／ECN 与负载均衡](../03-lossless-network-pfc-ecn-load-balancing/README.md)
- 后续探索：当集合通信原语本身已接近物理线速后，进一步缩短端到端训练 step time 的核心战场在于**计算与通信重叠**（Overlap，如 FSDP2／Megatron 异步分桶、MoE Token Dispatch-Combine 隐藏、以及 NCCL User Buffer Registration／Symmetric Memory 降低显存拷贝与 SM 占用）。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
