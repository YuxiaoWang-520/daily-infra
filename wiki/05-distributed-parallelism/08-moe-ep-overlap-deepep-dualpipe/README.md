---
title: "MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？"
date: "2026-12-04"
timezone: "Asia/Shanghai"
status: published
chapter: "05-distributed-parallelism"
section: "08"
article_id: "05.08"
topics: [MoE, Expert Parallel, AllToAll, DeepEP, DualPipe, RDMA, NVLink, 通信计算重叠]
prerequisites: ["05.05", "05.07", "09.02", "09.04"]
source_checked_at: "2026-12-04T11:02:18+08:00，固定 DeepEP (091d5083)、DualPipe (030ce432) 与 arXiv:2412.19437v2"
---

# MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？

<!-- textbook-nav -->
> 所属章节：[第 5 章：分布式并行与集合通信](../README.md) ｜ 本节编号：`05.08` ｜ 发布日期：`2026-12-04`
> 上一节：[MoE 路由与 Expert Parallel AllToAll](../07-moe-expert-parallel-alltoall/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：当 MoE 把大量细粒度专家分散到几十甚至上百台机器（如 EP64／EP320）时，单步跨机 `AllToAll` 的通信耗时常常与计算耗时接近 `1:1`。**DeepEP** 通过“节点级去重 + 跨机 IB 直传同轨代理 + 机内 NVLink 即时转发”的层次化通信设计，在不牺牲专家选择灵活性的前提下把跨机 IB 流量压到每个命中节点最多 `1` 份 token 拷贝，并在一个通信内核内通过 Warp Specialization 只占用极少 SM（如 `8`–`20` 个 SM）就吃满双网带宽；而 **DualPipe** 则进一步把每个计算块拆成 `Attention / Dispatch / MLP / Combine` 并引入双向流水线与 ZeroBubble 权重梯度延迟队列（`WeightGradStore`），用成对的前反向微批 `F&B` 在执行期间把 `AllToAll` 与流水线 P2P 通信掩盖在计算之下，同时把理论流水线气泡压低到 $(\frac{PP}{2}-1)(F\&B + B - 3W)$（代价是 `2×` 参数副本与 `PP + 1` 激活槽位）。

前置知识：[05.05 流水线并行调度与气泡分析](../05-pipeline-parallel-schedules/README.md)、[05.07 MoE 路由与 Expert Parallel AllToAll](../07-moe-expert-parallel-alltoall/README.md)、[09.02 RDMA Verbs 与 GPUDirect RDMA](../../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md)、[09.04 NCCL 拓扑探测、算法选型与调优](../../09-networking-and-rdma/04-nccl-topology-algorithms-tuning/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [05.07 MoE 路由与 Expert Parallel AllToAll](../07-moe-expert-parallel-alltoall/README.md) 中，我们看到了单个 token 选出 $k$ 个专家后需要一次 `Dispatch` `AllToAll` 把激活送到专家宿主卡，算完后再经过一次 `Combine` `AllToAll` 把加权结果收回来。但在 **DeepSeek-V3**（`671B` 总参数、`37B` 激活参数、每层 `256` 个路由专家、每 token 选 `Top-8`）这类大规模跨机 MoE 训练和推理集群中，工程团队一上线就撞上了一堵硬墙（见 [paper-notes.md](evidence/paper-notes.md)）：

1. **通信算比高达 `1:1`**：跨机 IB 出口每卡只有约 `50 GB/s`，而每层要经历两次跨机 `AllToAll`；如果按传统做法在同一个流上串行执行 `Attention → Dispatch → MoE MLP → Combine`，差不多一半的 GPU 时间都在等网线收发。
2. **朴素点对点发送把跨机带宽浪费数倍**：假如一个 token 选中的 `8` 个专家中有 `4` 个正好落在同一台远端 8 卡机器的不同 GPU 上，朴素按专家（或按目标 GPU）直发会走 IB 把同一个 token 向那台机器重复发送多遍，白白浪费珍贵的跨机 IB 带宽。
3. **传统集合通信与单向流水线无法全掩盖**：单卡只开一个 micro-batch 时，`Dispatch` 必须等 `Attention` 算完、`MoE` 必须等 `Dispatch` 收齐，同一条数据链上存在强因果依赖；而普通通信内核动辄占满大量 SM，即使另开一个 CUDA Stream 并发执行，剩余算力不足也会把计算拉慢。

这三条现实压力共同指向本节唯一的主问题：

> **当跨机 EP 的 `AllToAll` 耗时接近甚至逼近计算耗时，且多专家路由会放大跨机冗余流量时，DeepEP 如何靠分层转发与极少 SM 压缩通信代价，DualPipe（及推理双微批流水）又如何重构前后向调度来彻底隐藏 `AllToAll` 与流水线通信？**

---

## 2. 先补齐必要基础：为什么“两跳分层转发”反而比直发更快？

### 2.1 先数清楚一个 `2` 节点 × `2` 卡小例子

暂时忘掉上百张卡的大集群，我们先看一个只有 **`2` 台机器（Node 0、Node 1）**、每台机器 **`2` 张 GPU**（共 `EP = 4`、`8` 个专家）的极简系统：

- **Rank 0**（Node 0, 机内下标 `0`）：托管专家 `0, 1`
- **Rank 1**（Node 0, 机内下标 `1`）：托管专家 `2, 3`
- **Rank 2**（Node 1, 机内下标 `0`）：托管专家 `4, 5`
- **Rank 3**（Node 1, 机内下标 `1`）：托管专家 `6, 7`

假设 **Rank 0** 上有一个 token `t0`（隐藏维占 `2048` 字节，即 BF16 `1024` 维），经过路由器选出了 `Top-4` 专家 **`[4, 5, 6, 7]`**——正好全在 Node 1 上，其中 `4, 5` 在 Rank 2、`6, 7` 在 Rank 3。

把这张 token 送到目标专家，有三种发送方案：

1. **朴素按专家发送**：4 个专家各发 1 份，Rank 0 通过 IB 向 Rank 2 发 2 份、向 Rank 3 发 2 份，跨机 IB 总流量 = **`4 × 2048 = 8192 B`**。
2. **直连卡级去重（Direct）**：先发现 `4` 和 `5` 都在 Rank 2、`6` 和 `7` 都在 Rank 3，于是每张目标卡只发 1 份，跨机 IB 总流量减半为 **`2 × 2048 = 4096 B`**。
3. **节点级去重 + 同轨代理转发（DeepEP Hybrid）**：Rank 0 先按**目标节点**去重，发现 4 个专家全在 Node 1，于是通过 IB **只发 `1` 份（`2048 B`）**给 Node 1 上与自己机内下标相同的**同轨代理卡（same in-node index，即 Rank 2，下标同为 `0`）**；Rank 2 收到后，发现专家 `6, 7` 在同机的 Rank 3 上，立即通过高速 **NVLink** 转发 **`1` 份（`2048 B`）**给 Rank 3。

一个自然疑问立刻浮现：**从直发（`1` 跳）变成先 IB 再 NVLink（`2` 跳），不是多了一次转发吗，为什么整体反而更快？**

### 2.2 带宽不对称定律与关键术语定义

答案在于机内与跨机互联的巨大带宽落差。在 H800 集群中（见 [paper-notes.md](evidence/paper-notes.md) 与 [09.01 机内互联拓扑](../../09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md)）：

- **Scale-out 域（跨机网络）**：节点间通过 InfiniBand / RoCE RDMA 相连，单卡有效带宽 $B_{\text{IB}} \approx 50\text{ GB/s}$。
- **Scale-up 域（机内高速域）**：同一节点内 8 卡通过 NVLink / NVSwitch 全互联，单卡带宽 $B_{\text{NVL}} \approx 160\text{ GB/s}$。

两者之比高达：

$$\frac{B_{\text{NVL}}}{B_{\text{IB}}} = \frac{160\text{ GB/s}}{50\text{ GB/s}} = \mathbf{3.2}$$

这意味着只要**每个 token 在单个目标节点上平均命中的去重卡数（或需要 NVLink 转发的专家副本数）不超过 $3.2$**，把“多份 IB 直发”换成“1 份 IB + 机内 NVLink 流水转发”，NVLink 转发就会**完全被 IB 传输时间掩盖**而不形成新瓶颈！反过来，DeepSeek-V3 在算法侧专门加入**节点限制路由（Node-limited Routing）**：限制每个 token 最多发往 **$M_{\text{node}} = 4$** 个节点。于是即便选择 `Top-8` 甚至扩展到 `4 × 3.2 ≈ 13` 个路由专家，只要分摊在 4 个节点内，跨机 IB 流量最多只相当于每个 token 发送 4 份，远低于朴素的 8 份，而且与多出来那 5 个机内专家的跨机通信开销完全无关。

为了把后文讨论对齐同一套语言，这里先就地定义后面会用到的五个核心术语：

- **同轨代理（Same In-Node Index / Rail-Aligned Proxy）**：源卡 $(s_{\text{out}}, u)$ 与目标节点 $d_{\text{out}}$ 上具有相同机内编号 $u$ 的卡 $(d_{\text{out}}, u)$ 之间走同一条物理 IB 轨道（Rail $u$，见 [09.01](../../09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md)），跨机直达不经过机内跨卡绕行。
- **Warp Specialization（线程束特化）**：在同一个 CUDA Kernel 中，不同 Warp 被静态划分成不同流水线角色——例如部分 Warp 专责统计计数并通知，部分专责把本地 token 通过 IB 发出，另一部分专责轮询远端 IB 到达并立刻用 TMA 经 NVLink 转发——彼此靠共享内存与屏障异步配合，从而用极少 SM（如 `8`–`20` 个 SM）同时驱动 IB 和 NVLink。
- **双向流水线（DualPipe）**：同时从 `Rank 0` 和 `Rank PP-1` 两个方向往流水线里喂入微批（micro-batch），使每张卡在稳态时同时拥有正向流与反向流的任务，把单向 1F1B 的冷启动和排空气泡直接砍半。
- **ZeroBubble（`B_input` 与 `W` 拆分）**：线性层反向传播包含两部分相互独立的运算——对激活输入求导 $B_{\text{input}} = \text{d}Y \cdot W^\top$（必须在流水线关键路径上立刻传给上游）与对权重求导 $W_{\text{grad}} = X^\top \cdot \text{d}Y$（只更新本地参数，不阻塞上游依赖）。把 $W$ 拆出来放进延迟队列 `WeightGradStore`，就可以拿去填补流水线中的空闲气泡。
- **微批乒乓重叠（2-Microbatch Ping-Pong）**：推理阶段（无反向传播、无法使用 DualPipe）把一个 batch 对半拆成 Micro-batch 0 与 Micro-batch 1，在双流或分阶段接力下，用一个微批的计算阶段去掩盖另一个微批的 `Dispatch`／`Combine` 通信。

---

## 3. 用具体例子走一遍

### 3.1 DeepEP 分层转发：从 Dispatch 到对称 Combine

继续用上面的 `2` 节点 × `2` 卡（`EP = 4`、`8` 个专家、`expert_alignment = 4`）小例子，我们在 **Rank 0** 放 `2` 个 token：
- `t0` 选中专家 `[4, 5, 6, 7]`（全在 Node 1：`4,5` 在 Rank 2，`6,7` 在 Rank 3）；
- `t1` 选中专家 `[0, 1, 2, -1]`（全在 Node 0：`0,1` 在本卡 Rank 0，`2` 在 Rank 1，`-1` 表示占位无选择）。

下表把本节 CPU 练习一实测统计的逐阶段流量摊开（见 [results.json](evidence/runs/cpu/results.json)）：

| 阶段／方式 | 跨机 IB 发送次数 | 机内 NVLink 转发次数 | IB 字节（BF16 `2048 B`） | IB 字节（FP8+SF `1056 B`，即 `1024 + 8×4`） | 关键动作 |
| --- | --- | --- | --- | --- | --- |
| 朴素按专家发送 | `4` | `1`（`t1` 到 Rank 1） | `8192 B` | `4224 B` | `t0` 重复跨机 4 次 |
| Direct 卡级去重 | `2`（Rank 2, Rank 3） | `1` | `4096 B` | `2112 B` | `t0` 仍向 Node 1 发 2 次 |
| **DeepEP Hybrid** | **`1`**（`t0`→Rank 2） | **`2`**（`t0`: R2→R3；`t1`: R0→R1） | **`2048 B`** | **`1056 B`** | `t1` 跳过 IB，`t0` 仅发 1 次 IB |

再看接收侧的**分组对齐与零填充（Expanded Zero-Padded Layout）**：为了配合后端Grouped GEMM（如 DeepGEMM 要求的 `M` 维 `128` 对齐），接收卡在正式拷贝前必须通过 **Notify Warp** 统计出每张卡每个本地专家的准确收包数，并把每个专家的槽位数向上对齐到 `expert_alignment`。在本例中，4 张卡把全部路由汇给 **Rank 2**（托管专家 `4, 5`）后，专家 `4` 实收 `5` 个（`run_answers.py` 样例）或 `6` 个（`test_answers.py` 样例）token、专家 `5` 实收 `2` 个 token。按 `alignment = 4`：
- 若实收 `(5, 2)`，对齐后槽位为 `(8, 4)`，起始偏移 `(0, 8)`，前缀和数组 `psum_per_expert = (5, 10)`；
- 若实收 `(6, 2)`，对齐后槽位为 `(8, 4)`，起始偏移 `(0, 8)`，前缀和数组 `psum_per_expert = (6, 10)`，且其中间空隙 `[6..7]` 与 `[10..11]` 在 `do_zero_padding=True` 下保证全零，既能直接送给分组 GEMM，又能用公式 `unaligned[i] = psum[i] - align(psum[i-1], align)` 还原真实有效行数！

下面这幅流程图展示了 DeepEP Hybrid 在 **源节点 → 跨机 IB → 目标节点同轨代理 → 机内 NVLink 宿主卡** 之间的完整数据流与对称 `Combine` 逆流（图源见 [deepep-hybrid-pipeline.mmd](figures/deepep-hybrid-pipeline.mmd)）：

```mermaid
flowchart LR
  subgraph SrcNode["源节点 Node s (Scale-out s, Scale-up u)"]
    NW["Notify Warps<br/>统计去重 rank / 专家计数与对齐前缀和"]
    SW["Scale-out Warps<br/>TMA Load SMEM -> 节点级去重<br/>仅每目标节点发 1 份 IB gin.put (ncclTeamTagRail)"]
    NW -. "确定偏移与槽位" .-> SW
  end

  subgraph DstNode["目标节点 Node d (同轨代理 Scale-up u -> 宿主卡)"]
    Proxy["同轨代理 GPU (Node d, Scale-up u)<br/>scaleout_recv_buffer 按通道接收<br/>Forward Warps 轮询 signaled_tail"]
    Owner1["宿主 GPU (Node d, Local a)<br/>NVLink TMA Store (ncclTeamTagLsa)<br/>写入 scaleup_buffer"]
    Owner2["宿主 GPU (Node d, Local b)<br/>NVLink TMA Store<br/>记录 token_metadata_at_forward"]
    Proxy -- "NVLink 转发 (3.2x IB 带宽)" --> Owner1
    Proxy -- "NVLink 转发 (跳过未命中卡)" --> Owner2
  end

  SW -- "IB 跨机直写 (按节点去重, 跳过本地 Node s)" --> Proxy
  Owner1 -. "Combine 对称逆流: 本地先归约 -> NVLink -> 代理 -> IB 返回" .-> SW
```

注意图中最底部那条虚线：**Combine 为什么要记录 `token_metadata_at_forward` 和 `channel_linked_list`？**
当 `t0` 在 Node 1 上算完专家 `4, 5, 6, 7` 准备返回 Rank 0 时，如果每张卡直接按原路各自发回，Rank 2 和 Rank 3 又会发 2 次 IB！对称地，**Combine 反向走两跳**：
1. **机内先归约（`allow_multiple_reduction=True`）**：Rank 2 先把本地专家 `4` 和 `5` 的加权输出就地累加为 1 份，Rank 3 把专家 `6` 和 `7` 累加为 1 份后经 NVLink 交给同轨代理 Rank 2；
2. **跨机仅回 1 份**：代理 Rank 2 把收到的多份同源输出累加（或经由原路发送），通过 IB **只发 `1` 份**回 Rank 0，彻底守住对称的 `1:1` 流量上限。

### 3.2 DualPipe：为什么双向流水线能把 `1:1` 的通信完全藏起来？

光把每次 `AllToAll` 的字节数压到最小还不够——即便每次只发 `4` 份跨机 token，由于跨机 IB 只有 `50 GB/s`，`Dispatch + Combine` 加起来耗时仍然大约等于 `Attention + MoE` 计算。想要让通信不阻塞计算，必须找到**同一时刻没有数据依赖的另一份计算**来填坑。

DualPipe 在两个维度上同时制造了可重叠的无依赖任务（见 [dualpipe-bidirectional-overlap.mmd](figures/dualpipe-bidirectional-overlap.mmd)）：

```mermaid
flowchart TB
  subgraph ChunkPair["DualPipe 稳态单个 F&B 重叠单元（同卡同时执行 F0 与 B1）"]
    direction LR
    S1["1. Attention(F) ‖ Combine(B)<br/>计算 Stream 跑 Attention<br/>通信 Stream 跑 B 的 EP Combine"]
    S2["2. Dispatch(F) ‖ MLP_B_in(B)<br/>通信 Stream 跑 F 的 EP Dispatch<br/>计算 Stream 跑 B 对输入求导"]
    S3["3. MLP(F) ‖ Dispatch_B(B)<br/>计算 Stream 跑 F 的 MoE MLP<br/>通信 Stream 跑 B 的梯度 Dispatch"]
    S4["4. Combine(F) ‖ Attn_B(B) + W<br/>通信 Stream 跑 F 的 EP Combine<br/>计算 Stream 跑 B 的 Attn + 延迟队列 W"]
    S1 --> S2 --> S3 --> S4
  end

  subgraph Schedule8["DualPipe 8 阶段全流程状态机（dualpipe/dualpipe.py）"]
    direction LR
    P1["1: nF0<br/>预热前向"] --> P2["2: nF0F1<br/>双端汇合"]
    P2 --> P3["3: nB1W1F1<br/>启用 ZB 拆 W"]
    P3 --> P4["4: nF0B1F1B0<br/>稳态全重叠"]
    P4 --> P5["5: nB1F1B0<br/>尾段过渡"]
    P5 --> P6["6: nB1B0<br/>后半开启 ZB"]
    P6 --> P7["7: nWB0<br/>排空反向"]
    P7 --> P8["8: nW<br/>清空权重梯度队列"]
  end

  ChunkPair -. "支撑 Step 4/5 核心重叠块" .-> P4
```

先看上半部分**微观 `F&B` 重叠**：在常规单向流水里，如果一张卡先算 `F` 再算 `B`，每个块内部还是得等自己的 `Dispatch` 回来才能算 `MLP`。但在 DualPipe 里，同一个稳态调度步把**正向 micro-batch 的前向 `F`** 和**反向 micro-batch 的反向 `B`** 配成一对 `F&B` 并发执行：
- 当流 0 在算 `F` 的 `Attention` 时，流 1 正好在跑 `B` 的 `Combine`（两者无依赖）；
- 当流 0 把 `F` 送入 `Dispatch` 通信时，流 1 正好利用释放出来的计算 SM 跑 `B` 的 `MLP` 对输入求导（以及延迟 `W`）；
- 接着流 0 跑 `F` 的 `MLP`，流 1 跑 `B` 的梯度 `Dispatch`；
- 最后流 0 跑 `F` 的 `Combine`，流 1 跑 `B` 的 `Attention` 与权重梯度 `W`。

再看下半部分**宏观 `8` 阶段双向调度与气泡公式**：设总共有偶数个流水线阶段 $PP$、微批总数 $M$（偶数且 $M \ge 2 \cdot PP$），令半数卡数 $H = PP / 2$。设单块前向耗时 $F$、完整反向耗时 $B = B_{\text{in}} + W$、权重梯度耗时 $W$、合并重叠块耗时 $F\&B$。

把 `PP = 8, M = 20`（与 DeepSeek-V3 Figure 5 及 `dualpipe/README.md` 完全一致）代入平衡参数 $F = 1.0, B = 2.0, W = 1.0, F\&B = 3.0$（仅衡量流水线调度本身的气泡，尚未计入 `F&B` 通信重叠带来的缩减），我们在练习二的离散事件仿真中精确测得 `Rank 0` 的工作与等待明细（见 [results.json](evidence/runs/cpu/results.json)）：
- 总执行时长 `makespan = 66.0`，`Rank 0` 忙时 `busy = 60.0`，**总空闲气泡 `idle = 6.0`**（中段 `Step 4` 首次 `F0`/`B1` 汇合等待 `3.0` + 尾段 `Step 5` 的 `3 × 1.0`）；
- 与论文 Table 2 闭式公式对照：

| 流水线调度算法 | 理论气泡公式 | `PP=8, F=1, B=2, W=1, FB=3` 气泡值 | 单卡参数副本 | 单卡峰值激活槽位 | 设备数 |
| --- | --- | --- | --- | --- | --- |
| **1F1B**（[05.05](../05-pipeline-parallel-schedules/README.md)） | $(PP - 1)(F + B)$ | **`21.0`** | `1×` | $PP$（`8`） | $PP$ |
| **ZB1P**（ZeroBubble 1F1B） | $(PP - 1)(F + B - 2W)$ | **`7.0`** | `1×` | $PP$（`8`） | $PP$ |
| **DualPipe** | $(\frac{PP}{2} - 1)(F\&B + B - 3W)$ | **`6.0`**（仿真实测精确 **`6.0`**） | **`2×`** | $PP + 1$（实测 **`9`**） | $PP$ |
| **DualPipeV** | $(\frac{PP}{2} - 1)(F\&B + B - 3W)$ | **`6.0`** | **`2×`** | $PP + 1$（`9`） | **$PP / 2$** |

当计算和通信在 `F&B` 内实现真正重叠（例如原本含串行通信的 `F + B = 3.0` 被重叠压缩为 `F&B = 2.4`），仿真测得 `PP = 8, M = 20` 的端到端 `makespan` 直接从 `1F1B` 理想无通信的 `81.0` 跌至 **`57.6`**，连无气泡的串行理想界 `60.0` 都被打破——因为通信成本被彻底藏进了计算时间窗里。

> **初学者最容易误解的一点**：为什么 Table 2 的公式 $(\frac{PP}{2} - 1)(F\&B + B - 3W)$ 在我们把 `W` 改成 `0.8` 时，仿真的 `Rank 0` 空闲是 `7.2` 而不是公式算出的 `7.8`？因为 Table 2（与 ZB1P 公式一样）隐含了各阶段近似平衡的假设 $F \approx W \approx B - W$。当 $W < F$ 时，$B_{\text{in}} = B - W > F$ 会在 Step 3／Step 7 多吃掉部分等待，使临界路径上的局部气泡与简化代数差一个 $(H - 1)(F - W)$ 项，而不会突破公式上界。

---

## 4. 从原理走到当前代码

本节所有源码均核验于 `2026-12-04T11:02:18+08:00` 拉取的官方 `main` 分支：
- `deepseek-ai/DeepEP`：`main` commit [`091d508330867de3e77c00c2c1afda14bb6e1219`](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)（V2.6）；
- `deepseek-ai/DualPipe`：`main` commit [`030ce4325f4ebeb437da4ebc6d00a70469dd58ae`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md)；
- 原始论文：DeepSeek-V3 Technical Report（`arXiv:2412.19437v2`，2025-02-18）。

> **版本边界提示**：DeepSeek-V3 论文发布时期（2024-12／2025-02）与早期 DeepEP V1 基于 **NVSHMEM（含 IBGDA）**，固定使用 `20` 个 SM（`10` 通道），并将高吞吐模式与低延迟模式分开；而当前 `DeepEP` `main`（V2.6）已**完全移除 NVSHMEM**，全面迁移到 **NCCL Gin 设备端通信原语**，并把训练／Prefill 与 Decode 统一到了单一的 `EPBuffer` 接口。下面逐一连接原理与源码。

### 4.1 问题一：DeepEP 如何在 Python／C++ 侧预算通信 SM 并与计算流异步重叠？

对应前面“如何不让通信流拖死计算流”的问题，先看 [`EPBuffer.get_theoretical_num_sms`](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/buffers/ep.py#L463-L573)（归档片段 [ep.py-excerpt.txt](evidence/upstream/DeepEP/ep.py-excerpt.txt)）：

- 它不再靠拍脑袋手填 `20` 个 SM，而是先按均匀路由假设算出**期望命中的跨机节点数** `num_expected_scaleout_topk` 和**期望卡数** `num_expected_topk`；
- 接着分别累算出每 token 带来的本地写发送缓冲区流量、跨机 RDMA 流量 `rdma_traffic`、转发读与 NVLink 写流量 `nvlink_traffic`；
- 取 `max(rdma_traffic / rdma_gbs, nvlink_traffic / nvlink_gbs)` 作为瓶颈侧，再除以单 SM 的 HBM 读写极限（默认 `sm_read_gbs = 180`、`sm_write_gbs = 45` GB/s），乘以 `1.3` 安全冗余并按 `4` 对齐；当 `prefer_overlap_with_compute=True` 时把 SM 压在最小饱和值，否则（无重叠需求时）直接拉高到至少 `64` 个 SM。

再看 C++ 侧的双流协调 [`stream_control_prologue` / `stream_control_epilogue`](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp#L147-L200)（归档片段 [ep.hpp-excerpt.txt](evidence/upstream/DeepEP/ep.hpp-excerpt.txt)）：
- 通信 kernel 统一跑在专用 `comm_stream` 上，通过 `previous_event` 等待计算流完成前置 Attention；
- 当设置 `async_with_compute_stream=True` 时，函数不等通信结束就立刻切回 `compute_stream` 并返回一个 `EventHandle`（若配合 `defer_epilogue=True`，连 CPU 侧等接收计数与拷贝尾声也延迟到 `event.current_stream_wait()` 才触发），从而与并行分支（如共享专家或另一微批）实现真正的流并发。

### 4.2 问题二：一个 Kernel 内如何同时做 Notify、IB 发送与 NVLink 转发？

对应第 3.1 节的物理传输路径，追踪 [`hybrid_dispatch_impl`](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L106-L635)（归档片段 [hybrid_dispatch.cuh-excerpt.txt](evidence/upstream/DeepEP/hybrid_dispatch.cuh-excerpt.txt)）：

整个协作式（cooperative）Kernel 把一个 SM 内的 Warp 切分成三种角色：

1. **Notify Warps（`warp_idx < kNumNotifyWarps`，默认 4 个 Warp）**：
   - 在共享内存里对所有输入 token 的 `topk_idx` 累加本地专家计数，并用 `ptx::deduplicate(dst_rank_idx, lane_idx)` 做卡级去重；
   - SM 0 汇总结算后，通过 `gin.put<ncclTeamTagRail>` 把各节点/各专家计数写到远端节点，再用 warp 内 `do_psum` 算出 `psum_num_recv_tokens_per_scaleup_rank` 与对齐的 `psum_num_recv_tokens_per_expert`。
   - 若 `do_cpu_sync=True`（训练／Prefill），同步写回 `mapped_host_workspace` 供 CPU 精确分配输出张量；若 `do_cpu_sync=False`（Decode 或缓存 handle 复用），跳过 CPU 同步直接按最大容量走 GPU 侧偏移。
2. **Scale-out Warps（`kNumScaleoutWarps`）**：
   - 使用 Hopper `tma_load_1d` 异步加载 token 数据（如果是 FP8 模式，同时用 `cp.async` 搬运 scale factors）进 SMEM 的 `tma_buffer`；
   - 按 `dst_expert_idx / kNumExpertsPerScaleout` 计算目标节点 `stored_dst_scaleout_rank_idx` 并用 `ptx::deduplicate` 做**节点级去重**；
   - 本地节点直接走共享内存/TMA 旁路写进 `scaleout_recv_buffer`，跨节点则调用 **`gin.put<ncclTeamTagRail>`** 经由同轨 IB 写进目标节点同下标代理卡的 `scaleout_recv_buffer`，并每间隔 `kScaleoutUpdateInterval = 6` 个 token 用 `gin.red_add_rel` 更新远端尾指针 `signaled_tail`。
3. **Forward Warps（`kNumForwardWarps`）**：
   - 在目标节点代理卡上轮询各源节点写来的 `signaled_tail`，一旦一批（最多 `kNumSlotsPerForwardChunk = 6`）token 到达，立即 `tma_load_1d` 读入 SMEM；
   - 二次按机内卡号 `stored_dst_scaleup_rank_idx` 去重并申请槽位，再用 **`tma_store_1d`** 通过 NVLink（`ncclTeamTagLsa` 对称地址）直写入本节点内所有命中宿主卡的 `scaleup_buffer`；
   - 同时把 `src_token_global_idx`、命中的机内卡列表和槽位写入 `token_metadata_at_forward` 与 `channel_linked_list`。

对称地，追踪 [`hybrid_combine_impl`](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh#L100-L395)（归档片段 [hybrid_combine.cuh-excerpt.txt](evidence/upstream/DeepEP/hybrid_combine.cuh-excerpt.txt)），有两个极具工程巧思的细节：
- **Hopper 寄存器动态重分配**：`hybrid_combine.cuh` L103–112 对只负责发 NVLink 搬运的 `ScaleupWarps` 调用 `ptx::warpgroup_reg_realloc<40>`，把省出来的寄存器全让给做归约与 IB 回传的 `ForwardWarps`（`216` 个寄存器），防止局部归约发生寄存器溢出。
- **元数据重放保证零冲突**：`ForwardWarps` 直接顺序读取 Dispatch 阶段留下的 `token_metadata_at_forward`，等所有参与的本地卡尾指针到达后在本地做归约，最后通过 `gin.put<ncclTeamTagRail>` 把归约后的单份结果精准送回源节点。

### 4.3 问题三：DualPipe 如何用状态机实现双向零气泡调度与成对重叠？

追踪 [`DualPipe.step()`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipe.py#L330-L427) 与 [`WeightGradStore`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py#L8-L35)（归档片段 [dualpipe.py-excerpt.txt](evidence/upstream/DualPipe/dualpipe.py-excerpt.txt)、[utils.py-excerpt.txt](evidence/upstream/DualPipe/utils.py-excerpt.txt)）：

1. **对称镜像路由（L68, L232, L355–357）**：
   每张卡通过 `self.module = nn.ModuleList(modules)` 持有**两套对称位置的层参数**（例如 `PP = 8` 时，Rank `0` 持有最前面阶段和最后面阶段，Rank `3` 持有第 `3` 和第 `4` 阶段）。代码利用 `phase ^= self.is_in_second_half` 自动把前半段卡的“正向=0／反向=1”与后半段卡对调，因此只需一套状态机就能从两端同时推流。
2. **8 阶段调度与 `WeightGradStore`（L359–425）**：
   - `Step 1 (nF0)` → `Step 2 (nF0F1)` → `Step 3 (nB1W1F1)`（开始开启 `enable_zb=True`：自定义算子在反向只算 `B_input`，把权重梯度闭包 `grad_weight_fn` 放进 `WeightGradStore.put` 缓存，`flush` 进 FIFO 队列，待后续空闲位置调用 `_weight_chunk()` / `WeightGradStore.pop()` 消化）→ `Step 4 (nF0B1F1B0)` 稳态全重叠 → `Step 5 (nB1F1B0)` → `Step 6 (nB1B0)`（按奇偶 `half_rank` 在中点切换开启 ZeroBubble）→ `Step 7 (nWB0)` → `Step 8 (nW)` 排空剩余全部权重梯度。
   - 注意 `Step 4` 首轮对中间两卡 `is_middle_rank` 的特判（L385–391）：不把首对 `F0` 与 `B1` 绑成 `F&B`，而是错开先发送，进一步压小中间卡转发引起的气泡。
3. **业务接入点 `_forward_backward_compute_chunk`（L121–184）**：
   `DualPipe` 仓库本身只提供调度骨架——只有当模型模块类实现了类方法 `overlapped_forward_backward` 时，才会在 `Step 4/5` 真正调用你的自定义重叠逻辑（按论文 Figure 4 编排 `Attention`/`Dispatch`/`MLP`/`Combine` 的双流协同与 SM 配比）；否则退化为串行执行 `F` 与 `B`（只享受流水线气泡减半，不享受算通重叠）。
4. **后续演进 `DualPipeV`（[`dualpipe/dualpipev.py`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py)）**：
   借鉴 Sea AI Lab 的“V 形切半”思路，在保持 $2\times$ 单卡参数（第 `0` 卡同时持有首尾层，不再有反向输入端）与 $(\frac{PP}{2}-1)(F\&B + B - 3W)$ 气泡不变的前提下，把流水线并行组需要的设备数从 `PP` 减半为 `PP / 2`，适合不想把全局 Batch 切得太大或设备受限的场景。

---

## 5. 工程上怎样选择与验证

把上述论文与两套源码放进生产系统，工程决策必须算清**收益来源、适用条件、代价与失效边界**：

| 维度／方案 | 核心适用场景 | 主要收益来源 | 必须付出的代价与隐含约束 | 常见失效／负收益边界 |
| --- | --- | --- | --- | --- |
| **DeepEP Hybrid 分层转发** | 跨机 EP（`num_scaleout > 1`），且机内 NVLink 带宽明显高于跨机 IB（如 `3.2×`） | 节点级去重把 IB 流量降为最多 1 份/命中节点；Warp 分工以极少 SM 吃满双网 | 需要预留固定 SM 与对称缓冲区内存；需要节点限制路由配合 | 若单机内多卡跨 NUMA 走 PCIe 而非 NVLink，或平均每节点命中卡数 $> B_{\text{NVL}}/B_{\text{IB}}$，NVLink 转发反成新瓶颈 |
| **DeepEP Direct / Decode IBGDA** | 单机 NVLink 全互联；或低延迟在线 Decode（如 EP320 每卡 1 专家） | 省去中间代理一跳延迟；V1 IBGDA 后台门铃模式可做到计算期间几乎不占通信 SM | 无节点级去重，跨机大 batch 时 IB 流量随去重目标卡数上升 | 若在 V2.6 `EPBuffer` 上期望“零 SM 通信”会直接失效——V2.6 明确依赖 GPU SM 执行搬运（不支持 zero-SM RDMA EP） |
| **DualPipe 双向流水** | 大规模预训练（尤其跨机 EP 通信算比接近 `1:1` 且单卡/EP 组能放下 `2×` PP 阶段参数） | 气泡较 1F1B 砍半以上；成对 `F&B` 掩盖 EP AllToAll 与 PP P2P | **单卡参数显存翻倍（`2×`）**、激活槽位升至 `PP + 1`；要求偶数 `PP` 与 `num_chunks >= 2*PP`；需侵入式重写 `overlapped_forward_backward` | 若模型参数本身就卡在 HBM 边界，翻倍参数会逼着缩小 micro-batch 或提高重算，反而亏掉吞吐；当通信耗时远小于计算时，抽走过多 SM 引发计算降速（见练习二 `speedup = 0.47×` 反例） |
| **2-Microbatch 乒乓重叠** | 推理在线服务（Prefill EP32 / Decode EP320，无反向传播可用） | 无需修改参数存储，靠两个微批交错隐藏 `Dispatch + Combine` | 在极小并发（batch = 1 请求无法再拆成两个均衡微批）时无法启动 | 两个微批专家路由负载极度不均时，长尾微批会把重叠窗口拉垮，需配合定期冗余专家重排（EPLB） |

**排障与验证方法**：
1. **通信 SM 与计算竞争观测**：对照 [06.05 训练 Profiler 时间轴](../../06-training-memory-and-reliability/05-training-profiler-timeline/README.md) 打开 Nsight Systems，观察通信流（`comm_stream`）与计算流重叠时，同一块 `Attention` 或 `MoE GEMM` 内核的执行时长是否因 SM 抢占和 L2 污染（需检查是否开启类似 PTX cache hint 绕过 L2）而明显拉长；
2. **显存与流生命周期检查**：开启 DeepEP `async_with_compute_stream=True` 时，务必保留 `record_stream` 或 `EP_AVOID_RECORD_STREAM` 生命周期追踪（见 [03.03 CUDA caching allocator](../../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md)），防止分配器在通信还没完成时提前回收复用缓冲区造成静默数据覆盖。

---

## 6. 代码练习

本节两道练习全部可在普通 CPU PyTorch 环境中直接运行与单元测试，无需多机 IB/NVLink 硬件。完整入口与环境命令见 [code/README.md](code/README.md)。

### 练习一：DeepEP 分层转发去重、前缀和对齐布局与对称 Dispatch/Combine

在 [exercises.py](code/exercises.py) 中，基于 `TopologyConfig` 实现以下 4 个函数：
1. `plan_hybrid_dispatch(topk_idx, src_rank, cfg) -> HybridDispatchPlan`：分别统计朴素按专家发送、Direct 卡级去重与 DeepEP Hybrid（节点级去重 + 同轨代理 NVLink 转发）的跨机 IB 与机内 NVLink 次数及 BF16/FP8 字节量；要求正确跳过 `-1` 无效槽位与本节点/本卡本地流量。
2. `compute_aligned_expert_layout(all_topk_idx, cfg) -> list[RankReceiveLayout]`：按 `cfg.expert_alignment` 计算每卡各本地专家的对齐槽位数、`expert_starts`，以及与 `EPHandle` 一致的 `psum_per_expert[i] = expert_starts[i] + unaligned_counts[i]`。
3. `simulate_hybrid_dispatch_and_combine(...) -> HybridStepResult`：实现完整两跳 Dispatch → 对齐零填充专家计算 → 对称两跳 Combine（支持 `allow_multiple_reduction=True/False`），保留 PyTorch `autograd` 图以核对 `dx` 与 `dweights` 梯度。
4. `estimate_deep_ep_comm_sms(...) -> int`：按 `EPBuffer.get_theoretical_num_sms` 公式估算最优通信 SM 数。

**验收条件**：
- 在 `2` 节点 × `2` 卡手算例中，`naive_ib_tokens=4`、`direct_ib_tokens=2`、`hybrid_ib_tokens=1`、`hybrid_nvlink_tokens=2`；
- 在 `EP = 8`（`2` 节点 × `4` 卡）随机含 `-1` 与重复卡命中的路由下，输出、输入梯度与门控权重梯度和独立无分片 dense 参考绝对／相对误差均在 `1e-12` 以内（`float64`）。

<details>
<summary>详解与参考答案（点击展开）</summary>

完整参考实现见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)。核心实现要点：

1. **两级去重核心逻辑（`plan_hybrid_dispatch`）**：
   先把有效专家映射为 `(dst_scaleout, dst_scaleup)`，建立字典 `node_to_scaleups`。对每个命中节点 `so != src_scaleout` 只计 `1` 次 IB 跨机发射；而在目标节点 `so` 上，代理卡的机内编号与源卡同为 `src_scaleup`，只需向 `su != src_scaleup` 的机内卡各发 `1` 次 NVLink 转发。
2. **`EPHandle` 前缀和不变量（`compute_aligned_expert_layout`）**：
   注意 DeepEP 的 `psum_per_expert[i]` 存的是“前 `i-1` 个专家对齐后的总和加上第 `i` 个专家的**未对齐**真实长度”，因此消费端既可以用 `align(psum[i], align)` 跳到下一专家起点，又可以用 `psum[i] - align(psum[i-1], align)` 还原实际 token 数，我们在 `test_notify_alignment_and_psum_invariant` 中验证了该恒等式精确成立。
3. **零填充与梯度检查（`simulate_hybrid_dispatch_and_combine`）**：
   扩展缓冲区 `expanded` 按对齐尺寸预先清零，每个本地专家把自己的输入批量送入 `expert_fn` 并把结果填回切片，保证间隙行全零。Combine 阶段开启 `allow_multiple_reduction=True` 时，先按 `(src_rank, tok_i)` 在目标卡本地归约后再走 NVLink 与 IB，实测随机 `EP=8` 用例与独立 dense 参考最大误差 `< 1e-12`（测试通过）。
4. **本地实测命令与结果**（见 [unittest.txt](evidence/runs/unittest.txt) 与 [cli.txt](evidence/runs/cli.txt)）：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     -m unittest discover -s wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code -p "test_*.py" -v
   ```
   `10` 项测试全部 `OK`，手算例与 `EP=8` 前反向数值等价全部通过；在 `EP64, 256 专家, Top-8, rdma=50 GB/s, nvlink=160 GB/s` 下解析预算返回 **`8` 个 SM**（切换 `prefer_overlap_with_compute=False` 返回 `64` 个 SM；若把网卡升级到 `400 GB/s` IB + `900 GB/s` NVLink 则预算升至 `36` 个 SM，与公式单调性一致）。

</details>

### 练习二：DualPipe 双向流水线调度与算通重叠拐点模型

在 [exercises.py](code/exercises.py) 中，基于 `PipelineTimingConfig` 实现以下 3 个函数：
1. `build_dualpipe_schedule(cfg) -> list[list[ScheduledOp]]`：严格复现 `dualpipe/dualpipe.py` 的 8 阶段状态机（`nF0`、`nF0F1`、`nB1W1F1`、`nF0B1F1B0`、`nB1F1B0`、`nB1B0`、`nWB0`、`nW`），为每个操作标注跨 rank 依赖键 `deps`／`produces`、激活变化 `activation_delta` 以及 `WeightGradStore` 入出队变化 `wg_queue_delta`。
2. `simulate_dualpipe_timeline(cfg) -> PipelineSimulationResult`：运行事件驱动拓扑执行，检查全程无死锁、无队列下溢、结束时激活与队列归零，统计各卡峰值激活数与真实空闲气泡，并与论文 Table 2 闭式公式对照。
3. `model_ep_overlap_step(...) -> OverlapComparison`：在给定 `attn_time`、`dispatch_time`、`moe_time`、`combine_time`、`p2p_time`、通信 SM 占比与竞争系数 `contention_alpha` 下，对比串行、2-microbatch 乒乓与 DualPipe `F&B` 重叠耗时及加速比。

**验收条件**：
- 拒绝奇数 `pp_size` 或 `num_chunks < 2 * pp_size`；
- 对 `(PP=4, M=8)`、`(PP=8, M=20)`、`(PP=8, M=24)` 在 `F=1, B=2, W=1, FB=3` 下，仿真 `rank0_idle` 与 `(PP/2 - 1)(FB + B - 3W)` 误差 `< 1e-9`，且每卡峰值激活槽位精确等于 `PP + 1`；
- 构造 `1:1` 算通比（`comm_sms=20/132`）加速正收益用例（加速比 `> 1.35×`）与通信极少却强占 `64` 个 SM 的负收益用例（加速比 `< 1.0×`）。

<details>
<summary>详解与参考答案（点击展开）</summary>

完整参考实现见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)。核心实现要点：

1. **对称阶段映射与 `Step 6` 奇偶开关**：
   `build_dualpipe_schedule` 严格按 `dualpipe/dualpipe.py` L359–424 构造操作流，特别是 `Step 4` `i=0` 对中间两卡取消 `F&B` 合并、以及 `Step 6` 按 `half_rank % 2` 决定在每对 `(B1, B0)` 之前还是中间打开 `enable_zb`。这样才能保证每个 `rank` 的激活队列与 `WeightGradStore` FIFO 深度在结束时精确归零（最大队列深度在 `PP=8, M=20` 时实测为 `4`）。
2. **峰值激活 `PP + 1` 的精确由来**：
   在 `Step 2` 结束时，各卡已累积 `PP` 份激活；进入 `Step 4` 的 `FB`（先算 `F` 产生第 `PP + 1` 份激活，再算 `B` 释放 `1` 份）或中间卡单独执行 `F0` 再执行 `B1` 时，瞬间峰值恰好触达 `PP + 1`（`PP=8` 时实测全卡均为 `9`），多出 1F1B 仅 `1` 个微批激活。
3. **本地实测输出摘要**（见 [results.json](evidence/runs/cpu/results.json) 与 [mypy.txt](evidence/runs/mypy.txt)）：
   - `PP=8, M=20, F=1, B=2, W=1, FB=3`：`makespan = 66.0`，`rank0_idle = 6.0`，与理论公式 `6.0` 零误差（对比 `ZB1P = 7.0`、`1F1B = 21.0`）；
   - 重叠压缩 `FB = 2.4` 时：`makespan = 57.6`，远低于无重叠 1F1B 的 `81.0`；
   - `model_ep_overlap_step`：`1:1` 算通比下配 `20/132` SM（`alpha=0.05`）加速 **`1.4007×`**；若通信本来很轻（`dispatch=combine=0.1`）却强划 `64/132` SM（`alpha=0.25`），算力降速使加速比跌至 **`0.4726×`**。
   - 静态检查：`ruff check`、`ruff format --check`、`mypy --strict` 与 `python3 -O -m unittest` 均 0 错误通过（见 [ruff.txt](evidence/runs/ruff.txt)、[mypy.txt](evidence/runs/mypy.txt)）。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | DeepEP 分层转发变成“先 IB 再 NVLink”两跳，为什么反而比直接按专家或按卡 IB 发送更快？ | 因为同一节点内 NVLink 带宽（H800 约 `160 GB/s`）远高于跨机 IB 出口（约 `50 GB/s`，比例约 `3.2:1`）。先按目标节点去重，每个被命中的远端节点只发 1 份 IB 拷贝到同轨代理卡，再由代理卡经 NVLink 并行分发给本地多个宿主卡；只要每节点平均选中专家/卡数不超过 `3.2`，NVLink 转发被 IB 掩盖，跨机 IB 字节数最多下降数倍。 |
| **实现分析** | DualPipe 里的 `WeightGradStore` 在做什么，如果不拆 `B_input` 和 `W` 会发生什么？ | `WeightGradStore` 在启用 ZeroBubble（`enable_zb=True`）时把线性层反向中对权重求导的闭包 `grad_weight_fn` 缓存进 FIFO 队列，当步只先算出不阻塞上游依赖的激活梯度 `B_input` 发回前序 stage；权重梯度 `W` 延后塞入气泡空位弹出执行。若不拆分，整个 `B` 必须紧连执行，`Step 3/7/8` 的气泡填补能力会消失，退化成接近常规双向 1F1B 的气泡。 |
| **方案选择** | 什么情况下不应该直接上 DualPipe？它和 DualPipeV、推理双微批乒乓各解决什么约束？ | 当模型单卡参数已经逼近 HBM 上限时，DualPipe 的 **`2×` 参数副本**会触发 OOM 或迫使降 batch／加激活重算，此时不宜强上；另外微批总数必须 $\ge 2 \cdot PP$ 且 `PP` 为偶数。如果只想要 DualPipe 的低气泡但希望控制流水线并行组规模，可选 `DualPipeV`（设备数减半为 `PP/2`，单卡仍 `2×` 参数）。而推理没有反向阶段，不能用 DualPipe，只能采用 Prefill 两微批交错（配 DeepEP Hybrid）或 Decode 两微批 Attention 与 IBGDA `Dispatch+MoE+Combine` 重叠。 |
| **排障验证** | 上线重叠后发现训练反而变慢，或者偶发静默数值错乱，应该从哪几步排查？ | ① 用 Profiler（Nsight Systems）对比重叠前后同一段 `Attention`/`MoE GEMM` 单核耗时：若算子显著变慢，说明通信 SM 抢占过多或通信内核污染了 L2 Cache，应减少 `num_sms`（如 `prefer_overlap_with_compute=True`）或检查 L2 旁路提示；② 检查异步流内存生命周期（`EPBuffer` 的 `record_stream` / `EventHandle` 与 `allocate_on_comm_stream`），确认没有在通信未完时被 PyTorch caching allocator 提前覆写；③ 核对 `Notify` 的 `do_cpu_sync` 与 `expert_alignment` 零填充边界是否对齐后端分组 GEMM。 |

---

## 8. 适用范围与延伸

- **教学简化与版本边界**：
  - 本篇第 6 节的 CPU 代码练习严格验证了节点级去重流量、对齐前缀和恒等式、两跳前反向梯度数值等价以及 DualPipe 8 阶段状态机气泡与峰值激活边界；但因为本机为 macOS CPU 环境，**未实际编译或实测 DeepEP CUDA/NCCL Gin 内核与多机 IB/NVLink 真实吞吐**，文中的 `160 GB/s`、`50 GB/s`、`20 SMs` 与 `1:1` 算通比数据均引用自 DeepSeek-V3 技术报告（`arXiv:2412.19437v2`）对 H800 集群的实测描述。
  - 注意区别论文时期（2024-12／2025-02，NVSHMEM + IBGDA）与当前 `DeepEP` `main`（V2.6，`091d5083`）的差异：V2.6 已改用 NCCL Gin 并明确不再支持 zero-SM RDMA EP。
- **常见误区**：
  - 误以为“开启重叠通信就是白嫖 0 开销”：通信抢占 SM 与 L2/HBM 带宽必然带来一定计算降速，只有当通信占比较高且通信 SM 压在饱和拐点时才划算；
  - 误以为 `DualPipeV` 把参数也减半了：实际上 `DualPipeV` 把需要的 **GPU 设备数** 减半为 $PP/2$，但每张卡上依然持有 `2×` 模型参数和 $PP+1$ 激活。
- **前置与延伸阅读**：
  - 前置：[05.05 流水线并行调度与气泡分析](../05-pipeline-parallel-schedules/README.md)、[05.07 MoE 路由与 Expert Parallel AllToAll](../07-moe-expert-parallel-alltoall/README.md)、[09.02 RDMA Verbs 与 GPUDirect RDMA](../../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md)
  - 延伸：想进一步解决多机路由倾斜下的动态专家冗余与负载重平衡，可继续查看 `DeepEP` V2.5/V2.6 的 `EPBuffer.lb_get_redundancy_mapping` 与 `lb_prefetch_weights`（参见 [05.07](../07-moe-expert-parallel-alltoall/README.md) 与 [第 12 章集群可靠性](../../12-cluster-reliability-and-scheduling/README.md)）。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
