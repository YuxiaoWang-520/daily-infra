# 论文与规范阅读笔记：RoCEv2 无损网络、PFC／ECN／DCQCN 与多路径负载均衡

检索与核验时间：`2026-12-02T16:30:00+08:00`（`Asia/Shanghai`）。原文 PDF 受 ACM／IEEE 版权与访问许可限制未直接镜像至本公开仓库，本文档保存核验后的元数据、核心公式、机制对应关系及与工程实现的差异说明。

---

## 1. Zhu et al. (SIGCOMM 2015) — DCQCN

- **题名**：*Congestion Control for Large-Scale RDMA Deployments*
- **作者**：Yibo Zhu, Haggai Eran, Daniel Firestone, Chuanxiong Guo, Marina Lipshteyn, Yehonatan Liron, Jitendra Padhye, Shachar Raindel, Mohamad Haj Yahia, Ming Zhang（Microsoft & Mellanox）
- **发表会议与日期**：ACM SIGCOMM 2015（2015 年 8 月）
- **DOI 与官方链接**：`10.1145/2785956.2787484`（<https://doi.org/10.1145/2785956.2787484>）
- **访问日期**：`2026-12-02`
- **核验要点（Section 3 算法设计与流体模型参数）**：

### 1.1 三端闭环角色

1. **CP（Congestion Point，交换机出端口队列）**：基于瞬时队列长度 $q$ 做 RED 风格概率 ECN 标记（将 IP 头低 2 bit ECN 字段由 `ECT(0)`=`10` 或 `ECT(1)`=`01` 置为 `CE`=`11`）：
   $$
   p(q) =
   \begin{cases}
   0, & q \le K_{\min}, \\
   P_{\max} \cdot \dfrac{q - K_{\min}}{K_{\max} - K_{\min}}, & K_{\min} < q \le K_{\max}, \\
   1, & q > K_{\max}.
   \end{cases}
   $$
2. **NP（Notification Point，接收端 RNIC）**：收到带 `CE` 标记的 RoCEv2 数据包后，向发送端回发 **CNP（Congestion Notification Packet，InfiniBand BTH Opcode `0x81`，符合 RoCEv2 Annex A17）**。为防止反馈风暴，每个流（QP）在 $N\,\mu\text{s}$ 冷却窗口（论文典型值 $N = 50\,\mu\text{s}$）内至多发送 1 个 CNP。
3. **RP（Reaction Point，发送端 RNIC 限速器）**：为每条流维护当前发送速率 $R_C$、目标恢复速率 $R_T$ 与拥塞程度指数滑动平均 $\alpha \in [0, 1]$：
   - **收到 CNP 时立即降速**：
     $$
     R_T \leftarrow R_C, \qquad
     R_C \leftarrow R_C \left(1 - \frac{\alpha}{2}\right), \qquad
     \alpha \leftarrow (1 - g)\alpha + g
     $$
     同时重置字节计数器与速率恢复计时器。其中平滑权重论文推荐 $g = 1/256$（或按硬件精度取 $2^{-8}$）。
   - **无 CNP 期间衰减 $\alpha$**：每经过时间间隔 $K$（论文典型值 $55\,\mu\text{s}$）未收到 CNP，则
     $$
     \alpha \leftarrow (1 - g)\alpha.
     $$
   - **三阶段速率恢复**：由独立的字节计数器（每发送 $B$ 字节计次 $BC$，论文 40G 场景示例 $B = 10\,\text{MB}$）与定时器（每经过 $T_{\text{rate}}$ 计次 $T$，论文典型值 $55\,\mu\text{s}$）驱动，阈值 $F = 5$：
     1. **Fast Recovery（快速恢复）**：当 $\max(T, BC) < F$ 时，$R_T$ 保持不变，每次触发做折半逼近 $R_C \leftarrow (R_T + R_C)/2$。
     2. **Active Increase（主动加性增长）**：当 $\max(T, BC) \ge F$ 且 $\min(T, BC) < F$ 时，$R_T \leftarrow \min(C, R_T + R_{AI})$，$R_C \leftarrow (R_T + R_C)/2$（$C$ 为链路速率）。
     3. **Hyper Increase（超加性增长）**：当 $\min(T, BC) \ge F$ 时，以更大幅度 $R_{HAI}$ 抬高 $R_T$（步长可随计数递增），再将 $R_C$ 折半逼近 $R_T$ 并截断至链路速率 $C$。

### 1.2 关键门槛约束与论文—工程差异

- **核心约束**：$K_{\min} < K_{\max} < \text{XOFF}$。若 $K_{\min}$ 或 $K_{\max}$ 设置在 PFC `XOFF` 之上，队列在发出足量 ECN 标记前就触发链路级 PFC 暂停，DCQCN 端到端降速失去先发窗口。
- **论文与现代集群实现差异**：
  - 论文主要在 40GbE 环境下给出 $R_{AI}$（如 $5\text{--}40\,\text{Mbps}$）与 $R_{HAI}$（如 $50\,\text{Mbps}$）等绝对值参数；现代 100G／200G／400G AI 集群需按线速比例缩放 $K_{\min}$、$K_{\max}$、$B$、$R_{AI}$、$R_{HAI}$ 以及 CNP 间隔（部分硬件采用更短的微秒级周期或与线速成比例的步长）。
  - 论文中首次收到 CNP 会直接执行 $R_T \leftarrow R_C$；后续硬件实现（常称 DCQCN+）为避免连续多跳 CNP 把 $R_T$ 压得过低，引入了首包不覆盖 $R_T$ 或最短降速间隔保护。
  - 教学模拟器中（见本节练习一）将连续字节流离散为微秒级时间步与确定性期望 ECN 标记或可复现随机种子，重点呈现 $K_{\min} < K_{\max} < \text{XOFF}$ 与错误阈值下的定性与定量分歧，不替代真实交换机 ASIC 芯片微架构仿真。

---

## 2. Guo et al. (SIGCOMM 2016) — RDMA over Commodity Ethernet at Scale

- **题名**：*RDMA over Commodity Ethernet at Scale*
- **作者**：Chuanxiong Guo, Haitao Wu, Zhong Deng, Gaurav Soni, Jianxi Ye, Jitu Padhye, Marina Lipshteyn（Microsoft Research & Microsoft）
- **发表会议与日期**：ACM SIGCOMM 2016（2016 年 8 月）
- **DOI 与官方链接**：`10.1145/2934872.2934908`（<https://doi.org/10.1145/2934872.2934908>）
- **访问日期**：`2026-12-02`
- **核验要点（Section 3 与 Section 4 生产安全事故与机制）**：

1. **DSCP-based PFC（Section 3）**：传统 PFC 依赖 L2 IEEE 802.1Q VLAN Tag 中的 3-bit PCP 字段，既会与裸机 PXE 启动冲突，也无法直接跨越 L3 Clos 路由边界。将优先级承载到 IP 头的 **DSCP（高 6 bit）** 后，RoCEv2 无损队列可跨 L3 路由域端到端一致映射。
   - 在 NCCL 中，`NCCL_IB_TC` 写入的是完整的 8-bit IPv4 ToS／IPv6 Traffic Class 字节（高 6 bit 为 DSCP、低 2 bit 为 ECN），因此 DSCP `26` 对应左移 2 位后的 `104`（`26 << 2`），叠加 `ECT(0)`=`0b10` 时为 `106`（`104 + 2`）。
2. **受害者流与队头阻塞（Victim Flows & Head-of-Line Blocking）**：PFC 以物理端口上的整个优先级队列为单位暂停，而不区分五元组流。当端口 $A$ 的部分流量发往拥塞下游端口 $B$ 触发 `XOFF` 时，共享同一无损优先级队列、原本发往空闲端口 $C$ 的无关流同样被完全停发。
3. **PFC 死锁（Section 4.2, "Yes, it happened!"）**：多台交换机与网卡之间的无损队列依赖一旦形成环路（例如环网路由瞬态环路、或广播／组播报文错误落入无损优先级），上游全部被 `XOFF` 锁死，缓冲区永不排空，整片集群通信永久冻结。关键工程红线：**广播与组播流量绝不可进入 PFC 无损优先级队列**。
4. **NIC PFC 暂停帧风暴与 PFC Watchdog（Section 4.3）**：单块故障网卡因接收流水线卡死或驱动 Bug 持续向上游 ToR 发射 PFC `XOFF` 帧，触发逐跳反压扩散（congestion spreading），将整机架乃至跨机架网络拖垮。防御手段是在交换机与网卡部署 **PFC Watchdog**：当某端口无损队列持续处于暂停态超过安全阈值（通常百毫秒级），强制断开 PFC、丢弃卡死队列内的报文以隔离故障点，宁可让局部连接丢包重传，也不允许整网死锁。

---

## 3. Gangidi et al. (SIGCOMM 2024) — RDMA over Ethernet for Distributed Training at Meta Scale

- **题名**：*RDMA over Ethernet for Distributed Training at Meta Scale*
- **作者**：Adithya Gangidi, Rui Miao, Shengbao Zheng, Sai Jayesh Bondu, Guilherme Goes, Hany Morsy, Rohit Puri, Mohammad Riftadi, Ashmitha Jeevaraj Shetty, Jingyi Yang, Shuqiang Zhang, Mikel Jimenez Fernandez, Shuk Eventov, Katharina Pfreundtner, et al.（Meta）
- **发表会议与日期**：ACM SIGCOMM 2024（2024 年 8 月）
- **DOI 与官方链接**：`10.1145/3651890.3672233`（<https://doi.org/10.1145/3651890.3672233>）
- **访问日期**：`2026-12-02`
- **核验要点**：

1. **AI 训练流量低熵与 5-Tuple ECMP 哈希碰撞**：大规模 LLM 训练（如 16K／24K GPU、400G RoCEv2 后端网络）的集合通信由少量长期存在的大象流（elephant flows）组成，与传统 Web／RPC 的海量短流截然不同。标准静态 5-Tuple ECMP 哈希将多条大象流碰撞到同一条 Spine 上行链路，同时让相邻上行链路空转，可白白损失约 **35%—50%** 的聚合可用带宽，并在碰撞链路上诱发严重 ECN／PFC 拥塞。
2. **Rail-Optimized（轨道优化）Clos 拓扑**：将每台服务器的第 $i$ 块 GPU／NIC 连入同一个 Rail 交换机（RTSW／Leaf），使同号 GPU 之间的集合通信（例如跨节点同号卡的 AllReduce／ReduceScatter）在单跳 Rail 交换机内部完成，无需经过 Spine，从物理拓扑上消除了大部分跨 Spine 的多路径哈希竞争。
3. **QP 扩展与增强型 ECMP（QP Scaling + E-ECMP）**：在主机侧将连接拆分为多条并行 Queue Pair，同时在交换机 ASIC 侧通过 UDF（User-Defined Fields）将 RoCEv2 BTH 中的 **Destination QP（目的 QP 号）**（或源 UDP 端口熵）纳入 ECMP 哈希输入，将单条大象流打散到更多等价路径上。论文报告该组合在大型 `AllReduce` 集合通信上可带来最高约 **40%** 的性能提升。
4. **逐包喷洒（Packet Spraying）、VOQ 与集合通信层协同**：进一步消除流级哈希不均的方向是逐包喷洒／自适应路由（Adaptive Routing），但它会引入同流数据包乱序到达（Out-of-Order, OOO），要求网卡硬件支持 OOO 接收队列与选择性重传，或由集合通信库采用完成栅栏（如 NCCL 的 `RDMA_WRITE` + 尾部 `RDMA_WRITE_WITH_IMM`）。Meta 在论文中也指出，在超大规模训练集群上单纯依赖反应式 DCQCN 调参并不充分，还结合了交换机 VOQ（Virtual Output Queue）信用调优与集合通信层主动流量整形／窗口控制。

---

## 4. IEEE 802.1Qbb PFC 与 IBTA RoCEv2 协议关键规格

- **PFC 暂停帧与 Quanta（IEEE 802.1Qbb / IEEE 802.1Q Clause 36）**：
  - 64 字节 MAC 控制帧，携带 8 个优先级的暂停使能向量与各自的 16-bit 暂停时长 `quanta`（`0..65535`）。
  - $1\text{ quantum} = 512\text{ bit times}$：在 100 Gbps 下为 $5.12\,\text{ns}$，在 400 Gbps 下为 $1.28\,\text{ns}$。
  - `quanta > 0` 为 `XOFF`（暂停发送）；`quanta = 0` 为 `XON`（立即恢复发送）。
- **无损 Headroom（净空缓冲区）公式**：交换机发出 `XOFF` 后，对端真正停发并排空在线路上的在途字节需要经历完整往返反应时间：
  $$
  H_{\text{headroom}} \ge R_{\text{link}} \cdot \left(2 T_{\text{prop}} + T_{\text{tx\_pfc}} + T_{\text{rx\_proc}} + T_{\text{tx\_react}}\right) + L_{\text{MTU}}
  $$
  其中 $T_{\text{prop}}$ 为单程光缆传播时延（光纤约 $5\,\text{ns/m}$），往返为 $2 T_{\text{prop}}$（`XOFF` 帧发到对端 + 对端停发前已发出的数据包抵达本端）；$L_{\text{MTU}}$ 吸收收到 `XOFF` 时对端已经开始串行化的那个最大以太网帧（例如 RoCEv2 4096 B 载荷对应约 4200 B 帧长，或 9000–9216 B 巨帧）。若可用净空小于 $H_{\text{headroom}}$，即使开启 PFC 依然会因缓冲溢出而丢包。
- **IB Verbs 超时编码（IBTA Spec / NCCL `connect.cc:26-34`）**：
  - `ibv_qp_attr.timeout` 字段对应的本地 ACK 超时公式为 $T_{\text{ack}} = 4.096\,\mu\text{s} \times 2^{\text{timeout}}$（`timeout` 取值 `1..31`；`0` 或 `>=32` 表示无限超时）。
  - NCCL `v2.32.7-1` 默认 `NCCL_IB_TIMEOUT=20`（单次超时约 $4.295\,\text{s}$）、`NCCL_IB_RETRY_CNT=7`（连续 7 次超时约 $30.1\,\text{s}$ 后触发 `IBV_WC_RETRY_EXC_ERR`）。
