---
title: "RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "09-networking-and-rdma"
section: "03"
article_id: "09.03"
topics: [networking, rocev2, pfc, ecn, dcqcn, ecmp, congestion-control, rail-optimized, nccl]
prerequisites: ["05.02", "09.02"]
source_checked_at: "2026-12-02T16:30:00+08:00"
---

# RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？

<!-- textbook-nav -->
> 所属章节：[第 9 章：集群互联、RDMA 网络与集合通信调优](../README.md) ｜ 本节编号：`09.03` ｜ 发布日期：`2026-12-02`
> 上一节：[RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md) ｜ 下一节：[NCCL 拓扑探测、算法选择与跨机调优](../04-nccl-topology-algorithms-tuning/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在 RoCEv2 大规模训练网络中，无损、低拥塞与高利用率依赖三层防线严密协同：**第一层用多路径负载均衡（Rail-Optimized 拓扑、Multi-QP + E-ECMP 或支持乱序容忍的逐包喷洒）防止大象流哈希碰撞制造局部热点；第二层用严格低于 `XOFF` 的 ECN／DCQCN 闭环在微秒级端到端降速；第三层把 PFC（IEEE 802.1Qbb）作为配有精确 Headroom 净空与 Watchdog 熔断的最后安全网**。一旦 ECN 阈值错配到 `XOFF` 以上、PFC 净空算小，或单 QP 5-Tuple ECMP 把多条集合通信大象流撞到同一条 Spine 链路，就会立即触发受害者流队头阻塞、暂停帧风暴、静默丢包重传或 40%—60% 的集群带宽蒸发。读完本节，你将能亲手算清 PFC 净空字节与 DCQCN 状态转移、看懂 NCCL `net_ib` 关键 RoCE 参数源码，并用标准库 Python 仿真验证无损调优与多路径均衡方案。

---

## 1. 从一个真实场景开始

假设你在维护一套 64 节点 × 8 卡（512 GPU）的 400 Gbps RoCEv2 训练集群，正在跑大模型分布式训练：跨机数据并行／张量并行需要高频执行 `AllReduce`，MoE 专家并行需要全连接 `AllToAll`（集合通信的环／树流量模型见 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)，RDMA 零拷贝与 RC QP 语义见 [09.02 RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md)）。

某天集群上线新业务后，你观察到三个彼此矛盾的怪现象：

1. **物理链路远未满载，AllReduce 带宽却掉了一半**：监控里某几条 Spine 上行口常年飙到 100% 且疯狂打 PFC 暂停帧，旁边几条等价 Spine 上行口利用率却接近 0%。
2. **调高 ECN 阈值“减少误降速”后，无关任务反而集体变慢**：原本跑在不同目标节点上的检查点同步流与推理流量，吞吐骤降 70% 以上，随后甚至触发了某台交换机端口 `PFC Watchdog` 告警或整批 NCCL 报 `IBV_WC_RETRY_EXC_ERR`（约 30 秒超时中断）。
3. **机房换了更长的 100 m 光纤后，开启了 PFC 却依然出现 RDMA 丢包**：网卡硬件计数器里的 `out_of_sequence` 与重传计数每次一涨，集合通信步时就突然拉长几个数量级。

这三个故障看似分散，背后其实指向同一个主问题：

> **本节主问题**：在基于标准以太网的 RoCEv2 集群中，为何一次微小的丢包或哈希碰撞就能击穿整场同步训练？PFC、ECN／DCQCN 与多路径负载均衡三套机制各自解决哪一环、为什么缺一不可，以及在交换机参数和 NCCL 源码里应该怎样对齐与排障？

---

## 2. 先补齐必要基础

我们先不用抽象术语表开场，而是从四个能亲手数清楚的物理事实逐层推演。

### 2.1 为什么“只丢一个包”就会把 RDMA 集合通信拖入深渊？

在传统 TCP 网络里，主机内核维护复杂的拥塞窗口与 SACK（选择性确认），偶尔丢一个 1500 B 数据包只需局部重传。但硬件卸载的 **RoCEv2 RC（Reliable Connection）QP** 为了把延迟压到微秒级、省掉昂贵的网卡片上重排缓冲，经典实现采用的是**顺序接收 + Go-Back-N 重传**机制（[Zhu et al., 2015](references.md#论文记录与阅读笔记)；[Guo et al., 2016](references.md#论文记录与阅读笔记)）：

- 接收端 RNIC 为每条 RC QP 只记录一个期望的包序号 `ePSN`（Expected Packet Sequence Number）。
- 假设发送端在 $100\,\text{Gbps}$（$12.5\,\text{KB}/\mu\text{s}$）、往返时延 $\text{RTT} = 10\,\mu\text{s}$ 的链路上连续发出序号 `100, 101, ..., 130` 共 31 个 4 KB 数据包（在途窗口约 $125\,\text{KB}$）。
- 如果第 `101` 号包因为交换机瞬时溢流被丢弃，接收端收到 `102` 时发现 `PSN (102) != ePSN (101)`，于是直接丢弃 `102, 103, ..., 130` 全部后续包，并回发一个 Out-of-Sequence NACK，迫使发送端**回退到 `101` 号包把整段在途窗口全部重传**（Go-Back-N）。
- 更糟的是，如果丢掉的是这批请求的**最后一个包（尾包）**或 ACK／NACK 自身丢失，接收端根本收不到后续包来触发快速 NACK，发送端只能硬等硬件 QP 的本地 ACK 超时定时器（`ibv_qp_attr.timeout`）到期！
- 按 IB Verbs 规范与 NCCL `v2.32.7-1` 默认配置（[`src/transport/net_ib/connect.cc` L26-L34](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L26-L34)），单次 ACK 超时为 $4.096\,\mu\text{s} \times 2^{\text{timeout}}$：即使只设 `timeout = 14`，单次超时也高达 $67.1\,\text{ms}$；在 NCCL 默认 `NCCL_IB_TIMEOUT = 20` 下，单次超时更是 **$4.295\,\text{s}$**，比一次 16 MB 400G 传输本身（$320\,\mu\text{s}$）慢了 **13,000 倍**！而分布式训练的 `AllReduce` 是全集群栅栏同步的，**只要 512 张卡里任意一条 QP 卡住一次，其余 511 张 GPU 全部原地空等**。

> **自然疑问**：既然丢包代价如此惨烈，能不能让交换机在缓冲区快满时，直接喊上游“先别发了”来彻底杜绝丢包？这就是 **PFC（Priority Flow Control）** 诞生的直接动机。

### 2.2 PFC（IEEE 802.1Qbb）：为什么它是必需的安全网，但单独使用会引发灾难？

**PFC（基于优先级的流量控制，IEEE 802.1Qbb）** 将以太网链路划分为 8 个独立的优先级队列（Priority 0—7），允许交换机**只暂停特定无损优先级**（工业界常将 RoCEv2 映射至 Priority 3，通过 IP 头 **DSCP** 跨越 L3 路由边界而非受限于 L2 VLAN，见 [Guo et al., 2016 Section 3](references.md#论文记录与阅读笔记)），同时放行普通 TCP／管理流量。

PFC 的工作状态机由入端口缓冲区的三条水位线定义：

- **`XOFF` 阈值**：入端口无损队列占用达到 `XOFF` 时，本端交换机向上游发出 64 字节 PFC 暂停帧（携带 16-bit 暂停时长 `quanta`，取 `1..65535`）。IEEE 802.1Qbb 定义 **$1\text{ quantum} = 512\text{ bit times}$**：在 $100\,\text{Gbps}$ 下为 $5.12\,\text{ns}$（最大单帧暂停 $335.54\,\mu\text{s}$），在 $400\,\text{Gbps}$ 下为 $1.28\,\text{ns}$（最大单帧暂停 $83.88\,\mu\text{s}$）。
- **`Headroom`（净空缓冲区）**：位于 `XOFF` 之上的专用预留缓冲。因为 `XOFF` 帧传到对端、对端解析并真正停发、以及链路中已在飞行的最后一个大帧全部抵达本端，都需要时间；这段“刹车距离”内涌入的字节必须全部装进 `Headroom`，否则依然会溢出丢包！
- **`XON` 阈值**：队列向下游排空至 `XON` 以下时，发出 `quanta = 0` 的恢复帧（`XON`），通知上游恢复发送。

#### 亲手算一遍 PFC 无损 Headroom

上游“踩刹车”期间的在途反应总时间与最小净空公式为：

$$
T_{\text{react}} = 2 T_{\text{prop}} + T_{\text{pfc\_tx}} + T_{\text{rx\_proc}} + T_{\text{tx\_react}}, \qquad
H_{\min} = \left\lceil R_{\text{link}} \cdot T_{\text{react}} \right\rceil + L_{\text{MTU}}
$$

以光纤传播时延 $5\,\text{ns/m}$、本端与对端硬件处理共 $T_{\text{rx\_proc}} + T_{\text{tx\_react}} = 200 + 200 = 400\,\text{ns}$、RoCEv2 4 KB 载荷以太网帧长 $L_{\text{MTU}} = 4200\,\text{B}$、PFC 控制帧 $64\,\text{B}$ 为例（复算代码见 [answers.py](code/answers.py) 与 [results.json](evidence/runs/cpu/results.json)）：

| 链路规格 | 线速（B/ns） | 往返传播 $2T_{\text{prop}}$ | PFC 帧串行化 $T_{\text{pfc\_tx}}$ | 总反应时间 $T_{\text{react}}$ | 在途字节 | 最小无损 Headroom（含 1 帧 MTU） | 1 Quantum 时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 Gbps ／ 50 m 光纤 ／ 4200 B MTU | 12.5 | 500.0 ns | 5.12 ns | 905.12 ns | 11,314 B | **15,514 B**（约 15.2 KiB） | 5.12 ns |
| 400 Gbps ／ 100 m 光纤 ／ 4200 B MTU | 50.0 | 1000.0 ns | 1.28 ns | 1401.28 ns | 70,064 B | **74,264 B**（约 72.5 KiB） | 1.28 ns |
| 400 Gbps ／ 100 m ／ 9216 B 巨帧 × 1.2 余量 | 50.0 | 1000.0 ns | 1.28 ns | 1401.28 ns | 70,064 B | **95,136 B**（约 92.9 KiB） | 1.28 ns |

**看懂这张表的工程含义**：从 100G／50 m 升级到 400G／100 m 时，速度翻 4 倍、光缆翻 2 倍，最小无损 Headroom 骤增近 **5 倍**（15.5 KB → 74.3 KB）！如果直接沿用旧机房的 16 KB 或 20 KB 净空模板，开篇故障（3）就会准时出现——**PFC 明明开了，却照样静默丢包**。

#### 为什么不能只靠 PFC？三大副作用与死锁

即便 Headroom 算得绝对充足，**单靠 PFC 依然会在大规模集群中酿成灾难**（[Guo et al., 2016 Section 4](references.md#论文记录与阅读笔记)）：

1. **受害者流与队头阻塞（Victim Flows & Head-of-Line Blocking）**：PFC 是**端口 + 优先级粒度**的，看不见单个流。假如交换机入端口的无损队列里既有发往拥塞出端口 $B$ 的 4 条 Incast 流，也有发往完全空闲出端口 $C$ 的 1 条无辜流（受害者流）。一旦该入端口触发 `XOFF`，上游整条 Priority 3 链路暂停，无辜的受害者流也跟着彻底停发。
2. **拥塞扩散与暂停帧风暴（Congestion Spreading & Pause Storm）**：下游交换机向上游发 `XOFF` 会导致上游交换机出队列堆积，继而迫使上游交换机向更上游发 `XOFF`，形成多跳树状反压扩散。微软在 SIGCOMM 2016 论文中披露，单块接收流水线卡死的故障网卡持续狂发 `XOFF`，足以通过逐跳反压瘫痪整排机架。
3. **PFC 死锁（Cyclic Buffer Deadlock）**：一旦多台交换机与网卡的无损队列形成循环等待依赖（$A$ 等 $B$ 释放缓冲、$B$ 等 $C$、$C$ 等 $A$，例如广播／组播报文误入无损队列或路由瞬态环路），整片网络将**永久锁死**。因此生产网络必须同时守住两条红线：
   - **广播与组播流量绝不能进入 PFC 无损优先级**；
   - **在交换机与网卡部署 PFC Watchdog**：当某端口持续处于暂停态超过安全阈值（通常百毫秒级）时，强行临时关闭该端口 PFC 并丢弃积压报文，用“局部牺牲丢包”熔断“全网死锁”。

> **自然疑问**：既然 PFC 只能作为避免瞬时溢流的“紧急气囊”，怎样才能在队列触及 `XOFF` 之前，**只让制造拥塞的那几条流精准降速**，而完全不误伤无辜流量？答案是端到端闭环拥塞控制 **ECN + DCQCN**。

### 2.3 ECN + DCQCN 端到端闭环：三端角色与精确数学

**DCQCN（Data Center Quantized Congestion Notification）** 由微软与 Mellanox 在 SIGCOMM 2015 提出（[Zhu et al., 2015](references.md#论文记录与阅读笔记)），将端到端拥塞控制拆分为三个硬件自动执行的闭环角色：

1. **CP（Congestion Point，交换机出端口队列）**：监控瞬时队列深度 $q$，按 RED 风格分段线性概率为经过的 RoCEv2 数据包置上 IP 头 ECN `CE`（Congestion Experienced，低 2 bit 由 `ECT(0)=10` 改为 `11`）：
   $$
   p(q) =
   \begin{cases}
   0, & q \le K_{\min}, \\
   P_{\max} \cdot \dfrac{q - K_{\min}}{K_{\max} - K_{\min}}, & K_{\min} < q \le K_{\max}, \\
   1, & q > K_{\max}.
   \end{cases}
   $$
2. **NP（Notification Point，接收端 RNIC）**：收到带 `CE` 标记的数据包后，立即向源端回发一个极小的 **CNP（Congestion Notification Packet，InfiniBand BTH Opcode `0x81`）**；为避免反馈风暴，单条流在冷却间隔 $N$（论文典型值 $50\,\mu\text{s}$）内至多发 1 个 CNP。
3. **RP（Reaction Point，发送端 RNIC 限速器）**：为每条 QP 独立维护当前发送速率 $R_C$、目标恢复速率 $R_T$ 与拥塞因子 $\alpha \in [0, 1]$（**初始值 $\alpha = 1$**，平滑系数论文推荐 $g = 1/256$）：
   - **收到 CNP 时立即降速并抬升 $\alpha$**：
     $$
     R_T \leftarrow R_C, \qquad
     R_C \leftarrow R_C \left(1 - \frac{\alpha}{2}\right), \qquad
     \alpha \leftarrow (1 - g)\alpha + g
     $$
     同时重置字节计数器 $BC$ 与恢复计时器 $T$。正因为 $\alpha$ 初始为 $1$，**首个 CNP 就能把发送速率干脆地砍半**（$R_C \leftarrow 0.5 R_C$），迅速遏制队列继续膨胀。
   - **无 CNP 期间衰减 $\alpha$**：每过一个 $\alpha$ 定时周期（论文默认 $55\,\mu\text{s}$）未收到 CNP，则 $\alpha \leftarrow (1 - g)\alpha$，使后续偶然收到单个 CNP 时降速幅度更温和。
   - **三阶段速率恢复**：当不再收到 CNP 时，由**恢复定时器**（每 $T_{\text{rate}}$ 计次 $T$，默认 $55\,\mu\text{s}$）和**发送字节计数器**（每发满 $B$ 字节计次 $BC$）双轨驱动，以阈值 $F = 5$ 划分三个阶段：
     - **Fast Recovery（快速恢复，$\max(T, BC) < F$）**：保持 $R_T$ 不变，每次触发令 $R_C \leftarrow (R_T + R_C)/2$，指数级逼近降速前的目标速率。
     - **Active Increase（主动加性增长，$\max(T, BC) \ge F$ 且 $\min(T, BC) < F$）**：先线性试探抬升 $R_T \leftarrow \min(C, R_T + R_{AI})$，再令 $R_C \leftarrow (R_T + R_C)/2$。
     - **Hyper Increase（超加性增长，$\min(T, BC) \ge F$）**：长时间无拥塞时以更大幅度 $R_{HAI}$ 加速抬高 $R_T$，快速抢回空闲带宽直至线速 $C$。

> **生死红线（核心阈值顺序）**：整套无损闭环生效的绝对前提是
> $$
> 0 < K_{\min} < K_{\max} < \text{XOFF} < \text{XOFF} + H_{\text{headroom}}.
> $$
> 只要错把 $K_{\min}$ 或 $K_{\max}$ 设到 `XOFF` 以上，交换机在凑够 ECN 标记触发降速之前就会先砸下 PFC `XOFF` 锁死整条端口，DCQCN 形同虚设。

### 2.4 为什么 AI 集合通信会让经典 5-Tuple ECMP 崩溃？

就算每个端口的 ECN 和 PFC 都调得一丝不苟，在两层／三层 Clos 网络中依然会遇到开篇故障（1）：**等价多路径负载严重失衡**。

传统以太网交换机用 **ECMP（Equal-Cost Multi-Path）** 在 $K$ 条等价 Spine 上行链路中选路：对每个数据包的 **5-Tuple（源 IP、目的 IP、源端口、目的端口、协议号）** 计算哈希并取模 $K$。这套算法在传统 Web／微服务场景工作良好，因为同时存在成千上万条短小“老鼠流”，大数定律会自动把总流量抹平。

但 AI 分布式训练流量截然相反（[Gangidi et al., 2024](references.md#论文记录与阅读笔记)）：**流的数量极少（低熵），每条流却持续以线速轰炸数十兆到数吉字节（大象流），且所有流受同步集合通信栅栏约束**！

用最简单的**生日悖论**一算便知：假设一台 8-GPU 节点通过 8 条跨 Spine 大象流（$F = 8$）向 $K = 8$ 条 400G Spine 上行口做 5-Tuple 均匀哈希，**完全不发生碰撞**的概率只有：

$$
P(\text{零碰撞}) = \frac{K!}{(K - F)! K^F} = \frac{8!}{8^8} = \frac{40320}{16777216} \approx 0.002403 \quad (0.24\%!)
$$

也就是说，**99.76% 的概率至少有 2 条甚至 3 条大象流撞进同一条 Spine 链路**！只要最忙的那条 Spine 链路被塞进 $m_{\max}$ 条等量流（均值 $\bar{m} = F / K = 1$），该链路上的每条流只能分到 $1 / m_{\max}$ 的线速，而集合通信必须等最慢的流结束才能过栅栏，于是整网有效集合通信利用率瞬间跌至：

$$
U_{\text{eff}} = \frac{\bar{m}}{m_{\max}}.
$$

撞上 2 条流，全网吞吐直接腰斩到 **50%**；撞上 3 条流，直接跌到 **33.3%**——与此同时旁边总有约三分之一的 Spine 链路彻底空转！这正是 Meta 在 SIGCOMM 2024 报告中测得“标准 ECMP 白白困死 35%—50% 聚合带宽”的数学根源。

---

## 3. 用具体例子走一遍

下面我们用两个完全可手算复核的具体场景，串联起全链路闭环与多路径架构。

### 3.1 闭环全景图与微秒级手算推演：为什么 $K_{\max} \ge \text{XOFF}$ 会彻底击毁 DCQCN？

先看三层防线的端到端交互路径（图源保存于 [figures/roce-pfc-ecn-loop.mmd](figures/roce-pfc-ecn-loop.mmd)）：

```mermaid
flowchart LR
    subgraph RP["Sender RNIC (Reaction Point, RP)"]
        QP["Multi-QP / E-ECMP Striping\nDSCP -> TC (e.g. DSCP 26 -> TC 106)"]
        RL["DCQCN Rate Limiter\nR_C, R_T, alpha (g=1/256)"]
        QP --> RL
    end

    subgraph Fabric["Clos Fabric: Switch Port (Congestion Point, CP)"]
        LB["Leaf -> K Spine Links\n5-Tuple ECMP / E-ECMP / Rail / Spraying"]
        Q["Shared Lossless Queue (Priority 3)\n0 .. K_min .. K_max < XOFF .. XOFF + Headroom"]
        ECN{"q > K_min ?\nProbabilistic ECN\nMark IP CE=11"}
        PFC{"q >= XOFF ?\nEmergency Safety Net\nSend 802.1Qbb XOFF"}
        WD["PFC Watchdog\nBreak Deadlock / Pause Storm"]
        LB --> Q
        Q --> ECN
        Q --> PFC
        PFC -. "Stuck > Watchdog Timeout" .-> WD
    end

    subgraph NP["Receiver RNIC (Notification Point, NP)"]
        RX["Receive Packet\nCheck IP ECN == CE (11)"]
        CNP["Generate CNP (BTH Opcode 0x81)\nMax 1 CNP / flow / 50 us"]
        RX --> CNP
    end

    RL -- "RoCEv2 Data (ECT=10)" --> LB
    ECN -- "CE-Marked Data" --> RX
    CNP -- "End-to-End CNP Feedback\nR_C <- R_C * (1 - alpha/2)" --> RL
    PFC -. "Hop-by-Hop Pause (XOFF / XON)\nBlocks ALL Flows on Priority 3 (Victim HoL!)" .-> RL
```

现在用具体数字走一遍 **4-to-1 Incast + 1 条受害者流** 的微秒级时序（与练习一 `answers.py` 完全同口径）：

- **场景设定**：100 Gbps 链路（$12.5\,\text{KB}/\mu\text{s}$），4 条拥塞流初始各以 $100\,\text{Gbps}$ 涌向同一拥塞出端口（总入队 $50\,\text{KB}/\mu\text{s}$，出队 $12.5\,\text{KB}/\mu\text{s}$，净堆积速率 $+37.5\,\text{KB}/\mu\text{s}$）；另有 1 条 50 Gbps 的无辜受害者流共享同一入端口 Priority 3，但发往完全空闲的另一出端口。交换机配置 `XOFF = 1500 KB`、`XON = 1000 KB`、`Headroom = 200 KB`，$\text{RTT} = 10\,\mu\text{s}$，CNP 冷却 $50\,\mu\text{s}$，PFC 反应延迟 $2\,\mu\text{s}$。

**路径 A（正确配置：$K_{\min} = 100\,\text{KB},\; K_{\max} = 600\,\text{KB} < \text{XOFF} = 1500\,\text{KB}$）**：

1. $t = 2\text{--}7\,\mu\text{s}$：队列在第 3 步（$112.5\,\text{KB}$）越过 $K_{\min} = 100\,\text{KB}$ 后开始概率标记 `CE`；到第 7 个微秒步结束（$t_{\text{end}} = 7\,\mu\text{s}$，瞬时观测队列 $275.0\,\text{KB}$，标记概率 $p(q) = 0.175$），累计期望标记数满 1 个完整 4096 B 数据包，接收端（NP）立即回发 **CNP #1**。
2. $t = 17\,\mu\text{s}$（经过完整 $\text{RTT}=10\,\mu\text{s}$）：CNP #1 抵达发送端（RP），此时队列恰好堆积到 $17 \times 37.5 = 637.5\,\text{KB}$（远低于 `XOFF = 1500 KB`）。发送端按 $\alpha = 1.0$ 立即砍半：$R_C: 100 \to 50\,\text{Gbps}$！总入队速率骤降至 $200\,\text{Gbps}$，净堆积速率从 $+37.5$ 降为 $+12.5\,\text{KB}/\mu\text{s}$。
3. $t = 17\text{--}67\,\mu\text{s}$（受 $50\,\mu\text{s}$ CNP 冷却期约束，CNP #2 于 $t_{\text{end}} = 57\,\mu\text{s}$、队列 $1150.0\,\text{KB}$ 处发出并在 $t = 67\,\mu\text{s}$ 抵达）：这 $50\,\mu\text{s}$ 内队列再缓涨 $50 \times 12.5 = 625.0\,\text{KB}$，排空后达 $637.5 + 625.0 = 1262.5\,\text{KB}$，入队瞬时峰值恰好为 **$1275.0\,\text{KB}$**（与 [results.json](evidence/runs/cpu/results.json) 中的 `peak_queue_bytes = 1275000` 逐字节吻合，仍严格低于 `XOFF = 1500 KB`！）。
4. $t = 67\,\mu\text{s}$：CNP #2 抵达，$R_C: 50 \to 25\,\text{Gbps}$（4 条流合计恰好 $100\,\text{Gbps}$ 线速），随后随队列排空经 Fast Recovery → Active Increase → Hyper Increase 稳定收敛在公平份额附近。全程 **0 次 PFC 暂停、0 字节丢包、受害者流维持 100% 吞吐（50 Gbps）**！

**路径 B（错误配置：$K_{\min} = 1650\,\text{KB} > \text{XOFF} = 1500\,\text{KB}$）**：

1. $t_{\text{end}} = 40\,\mu\text{s}$（第 40 个微秒步结束）：队列以 $+37.5\,\text{KB}/\mu\text{s}$ 径直撞上 `XOFF = 1500.0 KB`，此时仍低于 $K_{\min}$，**ECN 标记数为 0、CNP 为 0**。
2. $t = 40\text{--}42\,\mu\text{s}$：因 PFC 存在完整 $2\,\mu\text{s}$ 反应滞后，上游在 $t = 42\,\mu\text{s}$ 真正停发前还会多涌入 2 步满载流量（净增 $2 \times 37.5 = 75.0\,\text{KB}$ 落入净空，排空后达 $1575.0\,\text{KB}$，入队瞬时峰值 **$1587.5\,\text{KB}$**，依然低于 $K_{\min} = 1650\,\text{KB}$，ECN 始终静默！）。
3. $t = 42\text{--}90\,\mu\text{s}$：上游整条 Priority 3 停发，队列以 $12.5\,\text{KB}/\mu\text{s}$ 缓慢排空至 `XON = 1000.0 KB`（$t_{\text{end}} = 88\,\mu\text{s}$ 发出 `XON`、$t = 90\,\mu\text{s}$ 生效，单轮连续冻结 **$48\,\mu\text{s}$**），期间无辜受害者流吞吐掉到 **0 Gbps**！
4. $t = 90\,\mu\text{s}$ 后：`XON` 放行，但因为 DCQCN 从未收到 CNP，4 条流仍以满载 $100\,\text{Gbps}$ 猛冲，约 $14\,\mu\text{s}$ 后再次撞墙 `XOFF`……在 6 ms 仿真窗口内反复触发 **94 次 PFC 暂停**，链路 74.5% 的时间处于暂停态，**无辜受害者流吞吐暴跌至 25.5%**，且平均排队深度高达 **1272.0 KB**（是路径 A `57.7 KB` 的 22.1 倍）！

### 3.2 初学者最易误解的三个具体问题澄清

| 常见误区 | 为什么错？ | 用数字／代码直接澄清 |
| --- | --- | --- |
| **误区 1**：“把 ECN 的 $K_{\min}$、$K_{\max}$ 调得越低（例如 10 KB）越安全，反正是 0 PFC。” | 阈值过低会让微突发立刻触发高频 CNP，队列反复排空归零，链路在恢复爬坡期间白白空转。 | 练习一实测（同恢复参数下把 $K_{\min}/K_{\max}$ 从 100/600 KB 压到 10/20 KB）：虽然保持 0 PFC 与 0 丢包，但稳态瓶颈利用率从 **94.9% 暴跌至 70.7%**（白损 24.2 个百分点）。 |
| **误区 2**：“只要开了 PFC，网络就绝对不会丢包。” | PFC 只能拦住对端**未来**发出的包，拦不住已经在线路上传输和正在串行化的字节。 | 练习一 `undersized_headroom_overflow` 工况：把净空从 200 KB 降到 20 KB（小于 2 $\mu\text{s}$ 反应期净涌入的 75 KB），虽开了 PFC 仍短短 6 ms 静默丢包 **9.97 MB**。 |
| **误区 3**：“建了 Rail-Optimized（轨道优化）Clos 拓扑，就不再需要多 QP 或逐包喷洒了。” | Rail-Optimized 让**同号 GPU 之间**的 AllReduce 留在单台 Rail Leaf 交换机内（0 跳 Spine），但 MoE 的 **AllToAll** 有 $(R-1)/R$ 的跨轨道流量仍必须穿越 Spine！ | 练习二 8-Rail / 8-Spine 实测：`allreduce_rail_aligned` 有效利用率 **100%**；但同一物理拓扑跑 `alltoall_cross_rail`（1-QP）时，7 条跨 Spine 流碰撞率 98.1%，利用率立刻跌回 **39.0%**！ |

---

## 4. 从原理走到当前代码（NVIDIA NCCL `v2.32.7-1` 源码追踪）

为了把上面的协议概念直接映射到真实训练集群的配置开关，我们拉取并固定核验了上游 NVIDIA NCCL 官方仓库默认分支 `origin/master`（同时对应发布标签 **`v2.32.7-1`**，commit [`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`](https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28)，提交日期 `2026-11-23`，本地节选归档于 [evidence/upstream/nccl/](evidence/upstream/nccl/SOURCE_METADATA.json)）。下面逐段按“回答前文哪个问题”的顺序精读 `src/transport/net_ib/`。

### 4.1 回答“RoCEv2 怎样把流量放进正确的 DSCP／ECN／PFC 队列？”

先看 [`connect.cc` L13-L68](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L13-L68) 与 `ncclIbQpRtr`（[`connect.cc` L480-L534](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L480-L534)）：

```cpp
// src/transport/net_ib/connect.cc (commit 351f33fd, L493-L501 & L526)
if (rtrAttr->linkLayer == IBV_LINK_LAYER_ETHERNET) {
  qpAttr.ah_attr.is_global = 1;
  qpAttr.ah_attr.grh.dgid.global.subnet_prefix = rtrAttr->remoteGid.global.subnet_prefix;
  qpAttr.ah_attr.grh.dgid.global.interface_id = rtrAttr->remoteGid.global.interface_id;
  qpAttr.ah_attr.grh.flow_label = 0;
  qpAttr.ah_attr.grh.sgid_index = rtrAttr->localGidIndex;
  qpAttr.ah_attr.grh.hop_limit = 255;
  qpAttr.ah_attr.grh.traffic_class = rtrAttr->tc;
}
...
qpAttr.ah_attr.sl = rtrAttr->sl;
```

这段源码直接揭示了 RoCEv2 部署里三个高频踩坑点：

1. **GID 与 RoCE 版本自动发现**：`ncclIbGetGidIndex`（[`connect.cc` L340-L377](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L340-L377)）在 `NCCL_IB_GID_INDEX=AUTO` 时，会读取 `/sys/class/infiniband/<dev>/ports/<port>/gid_attrs/types/<idx>`，匹配 `NCCL_IB_ROCE_VERSION_NUM`（默认 `2`，即基于 UDP/IP 可路由的 RoCEv2）并跳过无效或链路本地 `fe80::` 地址。一旦选错成 RoCEv1 GID，数据将无法跨 L3 Clos 路由。
2. **`NCCL_IB_TC` 写的是完整 8-bit ToS／Traffic Class 字节，不是 6-bit DSCP**：`qpAttr.ah_attr.grh.traffic_class` 对应 IPv4 ToS／IPv6 Traffic Class（高 6 bit 为 DSCP、低 2 bit 为 ECN）。如果集群用 **DSCP 26** 映射无损 Priority 3，必须左移 2 位得 `26 << 2 = 104`，再叠加上 `ECT(0) = 0b10`（`+2`），所以生产常见配置是 **`NCCL_IB_TC=106`**（或设 `104` 由网卡自动置 `ECT`），而绝非直接填 `26`！若误填 `26`，右移 2 位后变成 DSCP 6，整批训练流量会掉进有损默认队列导致疯狂丢包。
3. **控制面隔离参数 `NCCL_IB_FIFO_TC`**（[`connect.cc` L57-L64, L1335-L1337](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L1335-L1337)）：在接收端回复 CTS（Clear-To-Send）控制流时，NCCL 支持用 `NCCL_IB_FIFO_TC` 单独指定与数据面不同的 Traffic Class，防止大象流把数据队列塞满或触发 PFC 时把小尺寸控制包一起卡死。

### 4.2 回答“为什么断链前会挂起约 30 秒，超时参数怎样生效？”

在 `ncclIbQpRts`（[`connect.cc` L536-L552](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L536-L552)）中，NCCL 将环境变量写入 RC QP 状态机：

```cpp
// src/transport/net_ib/connect.cc (commit 351f33fd, L542-L548)
if (qp->qp->qp_type != IBV_QPT_UC) {
  qpAttr.timeout = rtsAttr->timeout;     // 默认 NCCL_IB_TIMEOUT = 20 -> 4.096us * 2^20 ≈ 4.295s
  qpAttr.retry_cnt = rtsAttr->retryCnt;  // 默认 NCCL_IB_RETRY_CNT = 7
  qpAttr.rnr_retry = 7;                  // IB 规范中 7 表示无限次 RNR 重试
  qpAttr.max_rd_atomic = 1;
  attrMask |= IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
}
```

结合 [`common.h` L771-L776](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L771-L776) 的官方报错提示：单次 ACK 超时 $4.096\,\mu\text{s} \times 2^{20} \approx 4.295\,\text{s}$，重试 7 次合计约 **$30.1\,\text{s}$** 后才抛出 `IBV_WC_RETRY_EXC_ERR`。这也是为什么排障时看到 `IBV_WC_RETRY_EXC_ERR` **千万不能只想着调大 `NCCL_IB_TIMEOUT` 掩盖症状**——先查交换机 PFC 暂停风暴、Watchdog 丢包与 ECN 阈值错配！

### 4.3 回答“Multi-QP 在 NCCL 里到底是逐消息轮询，还是单消息切片？”

这是很多老博客容易写错、但读最新源码一眼能看透的细节！看 [`common.cc` L23](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L23)、[`connect.cc` L106-L109, L966-L971](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L966-L971) 与 [`common.h` L450-L486](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L450-L486)：

```cpp
// src/transport/net_ib/common.cc (L23)
NCCL_PARAM(IbSplitDataOnQps, "IB_SPLIT_DATA_ON_QPS", 0);

// src/transport/net_ib/common.h (L463 & L479)
*nQps = (baseComm->splitDataOnQps == 1) ? baseComm->nqps : baseComm->nDataQps;
*outQpIndex = (id * nQps + qpIndex) % baseComm->nqps;
```

- `NCCL_IB_QPS_PER_CONNECTION` 默认为 `1`（范围 `1..128`），配置为 $Q > 1$ 后，单网卡连接会创建 `nqps = Q` 条 QP，而 `nDataQps = 1`（单 NIC 情形）。
- **在 NCCL `v2.32.7-1` 中，`NCCL_IB_SPLIT_DATA_ON_QPS` 默认值是 `0`（与早期版本默认 `1` 不同！）**：
  - `= 0`（默认）：每个发送请求（chunk）按请求编号 `id` 轮询选 1 条 QP 发送（`id % nqps`）。它避免把中小 chunk 拆成太碎的 WQE 增加门铃开销，在连续多 chunk 的集合通信中依然把不同 chunk 分散到 $Q$ 条 QP（对应不同源 UDP 端口／目的 QP 号，提升 E-ECMP 熵）。
  - `= 1`：在 `ncclIbMultiSend`（[`p2p.cc` L186-L198](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L186-L198)）中把**同一条大消息**按 `IB_WRITE_CHUNK_ALIGNMENT = 128` 字节对齐切分并同时提交到全部 $Q$ 条 QP，连单条超大 P2P 消息也能同时跑满多条 Spine，代价是每条消息产生 $Q$ 倍 WR 与 CQE 开销。

### 4.4 回答“为什么 RoCEv2 默认关闭自适应路由，开启后 NCCL 怎样防乱序？”

看 [`init.cc` L596-L597](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/init.cc#L596-L597) 与 [`p2p.cc` L142-L159](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L142-L159)：

```cpp
// src/transport/net_ib/init.cc (L596-L597)
ncclIbDevs[ncclNIbDevs].ar = (portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND) ? 1 : 0;
if (ncclParamIbAdaptiveRouting() != -2) ncclIbDevs[ncclNIbDevs].ar = ncclParamIbAdaptiveRouting();

// src/transport/net_ib/p2p.cc (L143-L159)
if (nreqs > 1 ||
    (!(comm->base.remOooRq && comm->base.localOooRq) && comm->ar && reqs[0]->send.size > ncclIbArThreshold)) {
  // When Adaptive Routing is enabled, send the bulk of the data first as an RDMA Write.
  lastWr++;
  ...
}
lastWr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
```

这段逻辑非常精妙：

1. **链路层默认分化**：InfiniBand 默认开自适应路由（`ar = 1`），而 **RoCE／Ethernet 默认关闭（`ar = 0`）**，除非硬件和交换机确实支持乱序容忍并由运维显式设置 `NCCL_IB_ADAPTIVE_ROUTING=1`。
2. **完成栅栏保护**：在未开启端到端硬件乱序接收队列（`NCCL_IB_OOO_RQ=0`）但开启 `AR` 时，凡超过 `ncclIbArThreshold`（默认 8192 B）的消息，NCCL 会把数据主载荷作为普通 `IBV_WR_RDMA_WRITE` 发出，并在链尾追加一个 `IBV_WR_RDMA_WRITE_WITH_IMM` 完成信号——利用 NIC 对同一 QP 完成语义的保序栅栏，防止数据尚在慢路径乱序在途时接收端提前看见完成事件而读到半截脏数据；若两端均启用硬件 `NCCL_IB_OOO_RQ=1`（同时切换至按请求 ID 匹配的 `BY_ID` 模式，见 [`common.cc` L76-L81](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L76-L81)），则可跳过该阈值拆分。

---

## 5. 工程上怎样选择与验证

### 5.1 多路径负载均衡四方案横向对比

| 方案 | 消除热点原理 | 典型吞吐效果（8-Spine 仿真／论文参考） | 主要代价与硬件前提 | 失效条件 |
| --- | --- | --- | --- | --- |
| **标准 5-Tuple ECMP（1 QP）** | 交换机按 5-Tuple 静态哈希选路 | 练习二仿真均值 **41.3%**（P10 仅 **25.0%**）；Meta SIGCOMM 2024 实测困死 **35%—50%** 带宽 | 零额外硬件要求；天然保序（0% 乱序） | AI 低熵大象流（8 流撞 8 链路概率 **99.76%**） |
| **Multi-QP + E-ECMP（`Q = 4..16`）** | 把逻辑流拆成多条 QP，交换机 UDF 把目的 QP 号／源 UDP 端口纳入哈希 | 练习二 `Q=4` 均值 **58.6%**（相对 1-QP **+41.7%**）、`Q=16` 达 **73.3%**；Meta 报告 AllReduce 最高 **+40%** | 需交换机支持 E-ECMP（UDP 源端口或 RoCE Dest QP UDF）；每 NIC QP 上下文缓存随 $N_{\text{peer}} \times Q$ 增长 | 超大规模全连接 AllToAll 下 $Q$ 过大引发 RNIC ICM／SRAM QP cache thrashing，且随机哈希仍有长尾倾斜 |
| **Rail-Optimized Clos** | 同号 GPU（Rail $r$）直连同一 Leaf 交换机，把同轨流量收敛在单跳内 | 同轨 AllReduce 跨 Spine 流量 **0%**，有效利用率 **100%**（练习二验证） | 需要按 Rail 规划布线与主机—交换机物理映射；拓扑感知调度 | **跨轨流量（如 MoE EP AllToAll）** 仍有 $(R-1)/R$ 必须穿越 Spine，需与 Multi-QP 或喷洒叠加 |
| **逐包喷洒（Packet Spraying）／AR** | 按包／小流片均匀分散到所有等价 Spine | 练习二利用率 **100.0%**，彻底消除流级哈希碰撞 | 必须配备支持 OOO 接收重排／选择性重传的新一代 NIC 与交换机；否则练习二 800 ns 抖动下 **57.9%** 包乱序会瞬间击穿 Go-Back-N | 传统只认顺序 `ePSN` 的 RoCEv2 NIC 开启后会触发雪崩式 NACK 重传 |

> **口径声明**：上表中练习二百分比为本机 CPU 离散仿真与解析计算结果（详见 [results.json](evidence/runs/cpu/results.json)），Meta SIGCOMM 2024 百分比为论文公开的 16K／24K GPU 400G RoCEv2 生产集群实测结论（[Gangidi et al., 2024](references.md#论文记录与阅读笔记)），二者不可混淆为同环境实测。

### 5.2 生产调优与排障核查清单（Checklist）

上线或排查 RoCEv2 训练集群时，按从底层到上层的顺序检查以下 5 项计数器：

1. **先查丢包与物理层**：检查交换机与网卡 `out_of_sequence`、`packet_seq_err`、`rnr_nak_retry_err`、`rx_discards` 与光模块 FEC 纠错计数；任何非零持续增长的 `out_of_sequence` 都意味着**要么净空算小／ECN 失效导致溢流丢包，要么误开了无硬件支撑的乱序路由**。
2. **再查 PFC 与 ECN 比例**：健康 RoCEv2 网络应该是 **ECN／CNP 计数器活跃（`ecn_marked`、`np_cnp_sent`、`rp_cnp_handled` 稳定递增），而 `pfc_pause_frames` 接近 0**。如果出现“**PFC 暴涨但 CNP 几乎为 0**”，九成是 $K_{\min}/K_{\max} \ge \text{XOFF}$、DSCP／`NCCL_IB_TC` 映射错队列、或网卡未开 `ECT(0)`／DCQCN。
3. **查 Watchdog 与死锁隔离**：确认所有交换机端口均启用 `PFC Watchdog`，且 ARP／广播／组播流严格隔离在有损队列。
4. **查 Spine 上行口利用率方差**：跑一次 `all_reduce_perf` 或 `alltoall_perf` 时同时看同一 Leaf 全部 Spine 上行口的吞吐分布——若出现明显两极分化（有的 100%、有的 0%），检查是否未做 Rail 对齐，以及 `NCCL_IB_QPS_PER_CONNECTION` 与交换机 E-ECMP 哈希字段是否生效。
5. **最后再看 `NCCL_IB_TIMEOUT` 与控制面队列**：切勿盲目把超时从 `20` 往上猛加来掩盖底层风暴；确认 `NCCL_IB_GID_INDEX` 指向 RoCEv2、并评估是否为 CTS 控制面设置独立 `NCCL_IB_FIFO_TC`。

---

## 6. 代码练习

两道练习均只依赖 Python 标准库，在普通 CPU 环境不到 1 秒即可完整运行。起始接口见 [code/exercises.py](code/exercises.py)，完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)，操作指南见 [code/README.md](code/README.md)。

### 练习一：建立基础模型——PFC 净空计算器与 ECN／DCQCN／PFC 闭环仿真器

**题目要求**：

1. 在 [code/exercises.py](code/exercises.py) 中实现 `compute_pfc_headroom(spec: HeadroomSpec) -> HeadroomReport`：
   - 输入链路速率（Gbps）、光缆长度（m）、单位传播延迟（默认 `5.0 ns/m`）、收发处理延迟、MTU 字节数、PFC 控制帧长（$\ge 64$ B）与安全系数（$\ge 1.0$）；对非正、非有限或越界输入抛出 `ValueError`。
   - 精确计算每纳秒线速字节数、往返传播延迟、PFC 帧串行化时间、在途字节数、最小无损 Headroom（向上取整）以及单个 512 bit-time Quantum 时长和最大单帧暂停时长。
2. 实现 `ecn_marking_probability(queue_bytes, k_min_bytes, k_max_bytes, p_max)`，严格遵循 Zhu et al. (2015) 分段线性 ECN 概率曲线，并拒绝非法阈值（如 $K_{\min} \ge K_{\max}$ 或 $P_{\max} \notin (0, 1]$）。
3. 实现 `simulate_dcqcn_pfc(config: DcqcnPfcConfig) -> DcqcnPfcResult`：模拟共享同一无损优先级队列的瓶颈端口（默认 4 条 100 Gbps Incast 拥塞流 + 1 条发往空闲端口的 50 Gbps 受害者流，时长 6 ms，步长 $1\,\mu\text{s}$），运行完整 DCQCN 降速（$R_T \leftarrow R_C,\; R_C \leftarrow R_C(1-\alpha/2),\; \alpha \leftarrow (1-g)\alpha+g$）、$\alpha$ 定时衰减、Fast Recovery／Active Increase／Hyper Increase 恢复、以及带反应延迟的 PFC `XOFF`/`XON` 与净空溢出统计。

**验收条件**：
- 100 Gbps／50 m／4200 B 精确产出 `inflight_bytes = 11314`、`min_headroom_bytes = 15514`、`pause_quantum_ns = 5.12`；400 Gbps／100 m／4200 B 产出 `min_headroom_bytes = 74264`、`pause_quantum_ns = 1.28`。
- `well_tuned_ecn_below_xoff` 实现 0 PFC 暂停、0 丢包、受害者流 100% 吞吐且稳态瓶颈利用率 $> 90\%$；`misconfigured_ecn_above_xoff` 复现 0 CNP、$> 50$ 次 PFC 暂停、受害者流吞吐 $< 50\%$ 且平均排队深度超过调优工况 10 倍；`undersized_headroom_overflow` 出现正的 `dropped_bytes`；`over_aggressive_ecn_low_util` 稳态利用率比调优工况低 15 个百分点以上。

<details>
<summary>详解与参考答案</summary>

**思路与核心建模**：
- **Headroom 计算**：`link_bytes_per_ns = link_gbps / 8.0`；`total_reaction_ns = 2 * cable_length_m * propagation_ns_per_m + pfc_frame_bytes / link_bytes_per_ns + rx_proc_ns + tx_react_ns`；`inflight_bytes = ceil(total_reaction_ns * link_bytes_per_ns)`；`min_headroom_bytes = ceil((inflight_bytes + mtu_bytes) * safety_factor)`。
- **双轨仿真核心**：用两个 FIFO 延迟队列分别模拟 **CNP 端到端反馈时延（`rtt_us`）** 和 **PFC 链路反压滞后（`pfc_lag_us`）**；用确定性小数累加器累计每步 ECN 标记包数以保证跨平台 100% 可复现；当入队后 `queue_bytes > xoff_bytes + headroom_bytes` 时计入 `dropped_bytes` 并将队列截断到物理上限。

完整实现见 [code/answers.py](code/answers.py) 中的 `compute_pfc_headroom`、`ecn_marking_probability`、`simulate_dcqcn_pfc` 与 `run_exercise1_suite`。

**运行与验收命令**：
```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code -p "test_*.py" -v
```

**本机 CPU 实测输出摘要**（完整 JSON 归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 仿真工况 | ECN 标记包 | 收到 CNP | PFC 暂停次数 | PFC 暂停占比 | 丢包字节 | 峰值／均值队列（KB） | 稳态瓶颈利用率 | 受害者流吞吐比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `well_tuned_ecn_below_xoff`（$K$: 100/600 KB） | 662 | 20 | **0** | **0.0%** | **0** | 1275.0 ／ 57.7 | **94.9%** | **100.0%** |
| `misconfigured_ecn_above_xoff`（$K$: 1650/1850 KB） | 0 | 0 | **94** | **74.5%** | 0 | 1587.5 ／ 1272.0 | 100.0% | **25.5%** |
| `undersized_headroom_overflow`（净空仅 20 KB） | 0 | 0 | **100** | **71.3%** | **9,967,500** | 1520.0 ／ 1247.9 | 100.0% | **28.8%** |
| `over_aggressive_ecn_low_util`（$K$: 10/20 KB） | 267 | 22 | **0** | **0.0%** | **0** | 550.0 ／ 4.7 | **70.7%** | **100.0%** |

**边界条件与常见错误**：
- 把单程传播延迟 `T_prop` 误当作往返 `2 * T_prop`，会导致计算出的净空少算整整一趟光缆传输字节；
- 忘记把 `alpha_init` 设为 `1.0`（误设为 `0.0`），会让首个 CNP 完全降不动速率，首波 Incast 瞬间击穿 `XOFF`；
- 在计算 `victim_throughput_ratio` 时如果只看瓶颈出端口利用率（`misconfigured` 下瓶颈端口自身维持 100% 排水！），就会产生“吞吐挺满”的错觉，忽略了无辜受害者流已经惨跌到 25.5% 且排队时延暴涨 22.1 倍。

</details>

### 练习二：解决一个工程情境——ECMP 碰撞 vs Multi-QP／Rail-Optimized／逐包喷洒分析器

**题目要求**：

1. 在 [code/exercises.py](code/exercises.py) 中实现 `ecmp_collision_probability(num_flows: int, num_spines: int) -> float`，精确返回 $F$ 条流均匀映射到 $K$ 条 Spine 链路时至少发生一次碰撞的概率（含 $F \le 1 \Rightarrow 0$ 与 $F > K \Rightarrow 1$ 边界）。
2. 实现 `analyze_collective_load_balancing(...) -> LoadBalanceReport`：在 8-Spine × 400 Gbps Clos 架构（8 条 16 MiB 大象流、4096 B MTU、8-Rail）下，使用确定性随机种子运行 `num_trials = 400` 次蒙特卡洛试验，按同步集合通信木桶公式 $U_{\text{eff}} = \bar{m} / m_{\max}$ 统计：
   - 非轨道对齐 AllReduce 在 `qps_per_flow = 1, 2, 4, 8, 16` 下的均值／P10／最坏利用率、最大—均值倾斜比、空转 Spine 比例与总 QP 数；
   - 轨道优化 Clos 下同轨 AllReduce（`allreduce_rail_aligned`，跨 Spine 流为 0）与跨轨 AllToAll（`alltoall_cross_rail`，7/8 流量跨 Spine）的对比；
   - 逐包喷洒（`packet_spraying`）在达到近 100% 利用率的同时，当各条 Spine 存在 `800 ns` 排队抖动时引发的乱序包比例（`expected_ooo_packet_ratio`）。

**验收条件**：
- `ecmp_collision_probability(8, 8)` 精确等于 $1 - 8!/8^8 \approx 0.997597$。
- 非轨道对齐 AllReduce 下 1-QP 平均有效利用率 $< 50\%$ 且空转 Spine 比例 $> 25\%$；`Q = 1, 2, 4, 8, 16` 平均利用率严格单调递增且 OOO 比例恒为 `0.0`。
- `allreduce_rail_aligned` 利用率 `100%`；`alltoall_cross_rail`（1-QP）跌回 $< 50\%$；`alltoall_cross_rail`（`packet_spraying`）利用率 $\ge 99\%$，但 800 ns 抖动下 OOO 比例 $> 20\%$（0 ns 抖动时为 `0.0`）。

<details>
<summary>详解与参考答案</summary>

**推导与关键实现**：
- **解析碰撞公式**：逐项连乘 $P(\text{无碰撞}) = \prod_{i=0}^{F-1} (K-i)/K$，避免大阶乘浮点溢出。
- **同步木桶瓶颈**：每条逻辑流切成 $Q$ 条等量 QP 后共有 $M = F_{\text{spine}} \cdot Q$ 个独立子流，均匀落入 $K$ 条 Spine 链路。最重链路承载 $m_{\max}$ 个子流，均值为 $\bar{m} = M/K$，则栅栏完成时间被拉长 $m_{\max}/\bar{m}$ 倍，有效带宽利用率为 $\bar{m}/m_{\max}$。
- **逐包喷洒乱序模型**：在 400 Gbps 链路上，相邻两个 4096 B 数据包的发送间隔仅 $4096 \times 8 / 400 = 81.92\,\text{ns}$。若相邻 Spine 路径间的排队时延差分布于 $[0, 800\,\text{ns}]$（接近 10 个包间隔），后发包走快路径便会超车先发包。将到达序列按时间戳排序，凡 `seq < max_seen_seq` 即计为乱序包。

完整实现见 [code/answers.py](code/answers.py) 中的 `ecmp_collision_probability`、`analyze_collective_load_balancing` 与 `run_exercise2_suite`。

**本机 CPU 实测输出摘要**（400 次确定性试验，`seed=20261202`，完整数据见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 工作负载与路由方案 | 跨 Spine 流 | 总 QP 数 | 平均利用率 | P10 利用率 | 最大／均值倾斜 | 空转 Spine 占比 | 乱序包比例（OOO） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 非轨对齐 AllReduce ／ ECMP `Q=1` | 8 | 8 | **41.3%** | **25.0%** | 2.60× | **34.4%** | 0.0% |
| 非轨对齐 AllReduce ／ E-ECMP `Q=2` | 8 | 16 | 49.8% | 40.0% | 2.10× | 11.6% | 0.0% |
| 非轨对齐 AllReduce ／ E-ECMP `Q=4` | 8 | 32 | **58.6%** | 50.0% | 1.76× | 1.1% | 0.0% |
| 非轨对齐 AllReduce ／ E-ECMP `Q=8` | 8 | 64 | 66.2% | 57.1% | 1.54× | 0.0% | 0.0% |
| 非轨对齐 AllReduce ／ E-ECMP `Q=16` | 8 | 128 | **73.3%** | 64.0% | 1.38× | 0.0% | 0.0% |
| 轨道对齐 AllReduce ／ ECMP `Q=1` | **0** | 8 | **100.0%** | **100.0%** | 1.00× | 0.0% | 0.0% |
| 跨轨道 AllToAll ／ ECMP `Q=1` | 7 | 7 | **39.0%** | 29.2% | 2.73× | **38.7%** | 0.0% |
| 跨轨道 AllToAll ／ E-ECMP `Q=8` | 7 | 56 | **65.2%** | 53.8% | 1.56× | 0.0% | 0.0% |
| 跨轨道 AllToAll ／ 逐包喷洒 `Q=1` | 7 | 7 | **100.0%** | **100.0%** | 1.00× | 0.0% | **57.9%** |

**硬件验证边界说明**：本实验用 Balls-into-Bins 与离散抖动模型清晰量化了路由熵、尾延迟木桶效应与乱序权衡；真实集群还受交换机动态共享缓冲（Shared Buffer）、RNIC 片上 QP 缓存命中率（$Q$ 过大引发 PCIe 访问回退）与真实多跳 VOQ 信用机制影响，需在实机上用 `nccl-tests` 与交换机硬件计数器最终定标。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | RoCEv2 已经开启了 PFC 保证链路无损，为什么还必须叠加 ECN 和 DCQCN？ | PFC 是端口+优先级粒度的粗暴“紧急急刹”：无法区分大象流与无辜流（导致受害者流队头阻塞）、会逐跳反压扩散成暂停帧风暴、遇到环路或广播误入还会永久死锁。ECN + DCQCN 在队列达到 `XOFF` 之前（$K_{\min} < K_{\max} < \text{XOFF}$）通过 CE 标记与 CNP 精准通知**制造拥塞的源头 QP** 端到端降速，让队列稳在低水位，把 PFC 留作极少数微突发的兜底气囊。 |
| **实现分析** | 在最新 NCCL 源码里，设置 `NCCL_IB_QPS_PER_CONNECTION=4` 时单条消息会被切分到 4 个 QP 吗？开启 `NCCL_IB_ADAPTIVE_ROUTING=1` 又会怎样改变 WR 发送方式？ | 在 NCCL `v2.32.7-1` 中 `NCCL_IB_SPLIT_DATA_ON_QPS` 默认为 **`0`**（`common.cc:23`），因此默认不是切分单条消息，而是按请求 `id` 轮询选 QP（`common.h:479`）；只有显式置 `NCCL_IB_SPLIT_DATA_ON_QPS=1` 才在 `ncclIbMultiSend` 里把单条消息按 128 B 对齐拆到全部 QP。开启自适应路由（RoCE 默认 `0`）且未启用 `NCCL_IB_OOO_RQ=1` 时，对超过 `8192 B`（`ncclIbArThreshold`）的发送，NCCL 会把主载荷作为 `IBV_WR_RDMA_WRITE` 发出并追加独立尾部 `IBV_WR_RDMA_WRITE_WITH_IMM` 完成栅栏（`p2p.cc:143-159`），防止乱序导致接收端提前读到未写完的脏数据。 |
| **方案选择** | 你负责搭建一个 1024 卡 400G RoCEv2 集群，同时要跑稠密大模型（重 AllReduce）和 MoE 模型（重 AllToAll），网络拓扑与多路径策略怎么选型？ | 首先物理拓扑采用 **Rail-Optimized Clos**，把同号卡 AllReduce 消解在单跳 Rail Leaf 内（零 Spine 竞争）；其次面向跨轨 MoE AllToAll，若网卡是传统顺序 RC RNIC，采用 **Multi-QP（如 `Q = 4..8`，评估 QP cache 上限）+ 交换机 E-ECMP（哈希含目的 QP／源 UDP 端口）**；若采用新一代支持硬件 OOO RQ 与选择性重传的 400G／800G 网卡及支持 DLB／喷洒的交换机，再逐步开启 **逐包喷洒／自适应路由 + `NCCL_IB_OOO_RQ=1`** 把跨轨利用率推向 100%，并始终保留低阈值 ECN、足额 400G 净空 PFC 与 PFC Watchdog。 |
| **排障验证** | 线上训练偶发 `IBV_WC_RETRY_EXC_ERR` 报错，或部分节点 AllReduce 慢了一倍，你第一步到第三步分别看什么监控和配置？ | 第一步看网卡与交换机硬计数器：比对 `out_of_sequence`／`rx_discards`、PFC `pause_frames`、ECN `marked` 与 CNP 计数，以及 `PFC Watchdog` 日志——若“高 PFC + 0 CNP”，立即核查 $K_{\min}/K_{\max} < \text{XOFF}$ 与 **`NCCL_IB_TC` 是否正确左移 2 位对应 DSCP（如 DSCP 26 → TC 106）**；若“开 PFC 仍丢包”，立即复算光缆长度与线速对应的最小 Headroom。第二步查同 Leaf 各 Spine 上行口吞吐方差，定位是否发生 ECMP 哈希碰撞或单条光模块降速。第三步才核对 `NCCL_IB_GID_INDEX`（确保 RoCEv2）、`NCCL_IB_FIFO_TC` 与 `NCCL_IB_TIMEOUT`（切忌未排障就盲目调大超时掩盖问题）。 |

---

## 8. 适用范围与延伸

- **教学简化与未验证部分**：
  1. 本节练习一的队列仿真采用单瓶颈端口、对称流、离散微秒步长与确定性期望标记累加模型，用于清晰分离四类阈值工况，未模拟真实交换机 ASIC 的动态共享缓冲池（Dynamic Threshold $\alpha$-sharing）、多跳反压拓扑和真实 ConnectX／Broadcom 硬件管线细节。
  2. 练习二采用独立均匀哈希（Balls-into-Bins）与均匀排队抖动区间近似 Clos Spine 负载和乱序，未对具体硬件的 CRC 哈希极化、RNIC QP 上下文缓存淘汰（ICM cache miss）以及集合通信层主动窗口流控（如 Meta 在 [Gangidi et al., 2024](references.md#论文记录与阅读笔记) 中结合 VOQ 与集合库调度的端到端优化）做实机压测。
  3. 随着 Ultra Ethernet Consortium（UEC）与新一代支持选择性重传／无序投递（OOO）的 RoCEv2 网卡演进，“强制全网无损 PFC”正在逐步向“轻 PFC／有损可快速恢复 + 逐包喷洒”过渡，但当前主流生产 RoCEv2 集群仍以本节所述的三层协同机制为基石。
- **前置与后续衔接**：
  - 前置知识：[05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)、[09.02 RDMA 零拷贝、QP／MR 与 GPUDirect RDMA](../02-rdma-verbs-qp-mr-gpudirect/README.md)。
  - 下一节：[09.04 NCCL 拓扑探测、算法选择与跨机调优](../04-nccl-topology-algorithms-tuning/README.md)——我们将向上进入 NCCL 拓扑图构建、Ring／Tree／NVLS 算法自动选择，以及跨机通道与环境变量的端到端系统调优。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
