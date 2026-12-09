---
title: "分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？"
date: "2026-12-08"
timezone: "Asia/Shanghai"
status: published
chapter: "13-storage-and-kv-offload"
section: "02"
article_id: "13.02"
topics: [Distributed KV Cache, Mooncake Store, LMCache P2P, RDMA TransferEngine, Dynamic Replication, Prefix Routing, Read Lease]
prerequisites: ["13.01", "04.08", "09.02", "12.04"]
source_checked_at: "2026-12-08T11:01:26+08:00，固定 Mooncake (a2d8a51e)、LMCache (7e3161c9 / v0.6.0rc1-4-g7e3161c) 与 arXiv:2407.00079v5 / arXiv:2510.09665v2"
---

# 分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？

<!-- textbook-nav -->
> 所属章节：[第 13 章：AI 存储系统与分级 KV Offload](../README.md) ｜ 本节编号：`13.02` ｜ 发布日期：`2026-12-08`
> 上一节：[13.01 分级 KV Cache 卸载](../01-tiered-kv-cache-offloading/README.md) ｜ 下一节：[13.03 大规模训练数据集分布式缓存](../03-training-dataset-distributed-cache/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：单机分级 KV 卸载（[13.01](../01-tiered-kv-cache-offloading/README.md)）把单台机器的 Host DRAM 与 NVMe 变成了 HBM 延伸，但多机集群里“命中在节点 A、请求落到节点 B”以及“全集群共享系统提示词砸爆单台出向网卡”很快会成为新瓶颈。现代分布式 KV Cache 池通过三条协同闭环解决这个问题：**① 控制面与数据面解耦**——无论是中心化元数据的 **Mooncake Store**（`MasterService` + 全局 Segment + `Lease`）还是去中心化互助的 **LMCache P2P**（`P2PController` + `P2PL2Adapter` + `P2PStorePolicy`），都在控制面交换偏移、布局与**单调延长的读租约**防驱逐，在数据面通过 Mooncake `TransferEngine` / NIXL 走**单边 RDMA 大块批量读写**；**② 并发读与超时隔离安全**——客户端基于 TTL 扣减安全边际，一旦远端 RDMA 超时或出现未排干 DMA（`-2`），本地接收缓冲必须永久隔离（`quarantine`）以防内存分配器复用引起静默数据踩踏；**③ 热点动态复制 + KVCache 感知路由**——针对真实负载“> 50% 块只读一次、少数系统提示词被读上万次”的极端偏斜，由 `DynamicReplicationController`（时间窗 QPS 准入 + 跨主机低水位复制）与 Conductor `Algorithm 1` 联合权衡“远端拉取排队总耗时”与“本地增量重算”，在 8 节点突发压测中把平均 TTFT 从纯本地最长前缀路由的 `228.8 ms` 压低至 **`51.2 ms`**、源端 NIC 最大并发扇出从 `5` 降至 `3`。

前置阅读：[13.01 分级 KV Cache 卸载](../01-tiered-kv-cache-offloading/README.md)、[04.08 PD 分离与 KV 传输](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)、[09.02 RDMA Verbs 与 GPUDirect](../../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md)、[12.04 多机推理 KV 路由与扩缩容](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [13.01](../01-tiered-kv-cache-offloading/README.md) 中，你已经为每台推理节点配置了 `512 GB` Pinned Host DRAM 和本地 NVMe，单机长上下文前缀命中率提升显著。现在业务上线到 **8 台节点组成的推理集群**（每台配备 `400 Gbps = 50 GB/s` RoCEv2/IB NIC，运行 `Llama-3.1-8B-Instruct`，每 token KV 为 `128 KiB`）：

- **困境 A（跨机算力与缓存错配）**：某企业用户刚刚在 `Node 0` 完成一份 `32K` tokens 代码库（`4 GiB` KV）的问答，紧接着下一次追问被负载均衡器路由到了空闲的 `Node 4`——`Node 4` 本地 DRAM 命中为零，只能重算 `32K` Prefill，而 `Node 0` 的 DRAM 里正躺着热乎乎的 `4 GiB` KV。
- **困境 B（系统提示词热点打爆单口网卡）**：早高峰全公司共用一份 `4,096` tokens（`512 MiB`）的 Agent 系统提示词 + 工具定义。若采用 [12.04](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) 里讲过的死板前缀哈希路由，请求全部排队堵死在 `Node 0`；如果改成“允许 `Node 1..7` 跨机去 `Node 0` 拉取”，早高峰 `16` 路并发同时去拉 `Node 0` 的唯一副本，`Node 0` 的 `400 Gbps` 网卡瞬间变成 `16` 路均分，单路带宽暴跌到 `3.125 GB/s`，`10 ms` 的拉取拖成 `~164 ms`！
- **困境 C（节点间容量冷热不均与并发撕裂）**：`Node 0` 上涌入大量长文档请求，DRAM 很快冲到 `85%` 开始疯狂驱逐，而隔壁 `Node 5` 的 DRAM 只用了 `20%`；更吓人的是，如果 `Node 0` 刚把某块内存地址发给 `Node 4` 做 RDMA Read，紧接着自己就把那块 DRAM 释放并写进了别的用户请求 KV——`Node 4` 读到的将是张冠李戴的**静默乱码**！

这一连串集群级难题收敛成本节唯一的主问题：

> **当单机存储受限于本机容量与单卡槽位时，分布式 KV Cache 池（Mooncake Store 与 LMCache P2P）怎样协同跨节点 RDMA 拉取、并发读租约隔离、热点副本扩散以及前缀感知调度，才能把多机闲置 DRAM 变成低延迟高命中的统一缓存？**

---

## 2. 先补齐必要基础：跨节点 KV 池的三笔底层账

### 2.1 为什么跨节点读 KV 必须走“控制面元数据 + 单边 RDMA 数据面”？

在普通 RPC 微服务里，向远端要一份数据往往是一次同步 gRPC 调用，把 payload 放进 protobuf 响应体里发回来。但 KV Cache 动辄数百 MB 到数 GB，走传统 TCP/gRPC 数据面会连续踩中三堵墙（衔接 [09.02](../../09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/README.md) 与 [13.01](../01-tiered-kv-cache-offloading/README.md)）：

1. **CPU 序列化与多趟拷贝墙**：如果走用户态序列化 + 内核 Socket 缓冲拷贝，`4 GiB` 数据足以打满多核 CPU 并触发严重的跨线程上下文切换；
2. **小消息粒度墙**：LMCache 论文（`arXiv:2510.09665v2` §3.1.1 Table 1）在 `8×400 Gbps` 网卡上实测 UCCL 跨节点传输发现，发送 `64 KB` 小消息时有效带宽仅 **`4 GBps`**，`256 KB` 升至 `13 GBps`，`1 MB` 达 `30 GBps`，必须批量合并到 **`16 MB` 级别**才能吃满 **`49 GBps`** 的线速！
3. **对端计算线程无干扰要求**：远端节点 `Node 0` 的 GPU 与调度线程正在高速跑在线推理，不能停下来替 `Node 4` 打包发送内存。

因此，**Mooncake Store** 与 **LMCache P2P** 不约而同地采用 **Control Plane / Data Plane 分离**：
- **控制面（RPC / gRPC）**：只传极小的元数据——“有哪些 Chunk 键命中、它们锁在远端哪块注册内存区域（`Segment` / `MemoryRegion`）的什么偏移（`offset` + `size`）、读租约有效期（`TTL`）到什么时候”；
- **数据面（单边 RDMA `READ` / `WRITE`）**：在进程启动时把本地 Pinned DRAM L1 整体通过 `ibv_reg_mr` 预先注册给网卡（`Mooncake TransferEngine` 或 `NIXL`），拉取方拿到远端虚拟地址与密钥后，**直接由本地 NIC 发起单边 RDMA Read，绕过远端 CPU 与操作系统内核**，以 `256-token` 乃至多层批量 Chunk 为粒度把 KV 搬回本地 DRAM！

### 2.2 跨节点拉取 vs 本地重算 vs 源端拥塞公式

假设请求携带长度为 $L_{\text{total}} = N_{\text{prefix}} + N_{\text{new}}$ tokens，单 token KV 字节数为 $S_{\text{token}}$（`Llama-3.1-8B-Instruct` 为 `128 KiB = 131,072 B`），集群某空闲计算节点 `i` 本地仅缓存了 $N_{\text{local}}$ tokens，而集群中某源节点 `s` 缓存了更长的前缀 $N_{\text{best}}$ tokens（需迁移长度 $\Delta N = N_{\text{best}} - N_{\text{local}}$）。

1. **单次跨机拉取耗时**：设控制面查询固定往返开销为 $\alpha_{\text{ctrl}}$（如 `~0.3 ms`），单边 RDMA 链路可用物理带宽为 $B_{\text{NIC}}$，当前同时向源节点 `s` 拉取数据的并发扇出度为 $k \ge 1$（所有并发流共享源节点出向网卡带宽 $B_{\text{eff}} = \frac{B_{\text{NIC}}}{k}$），则传输耗时为：
   $$T_{\text{transfer}}(s, \Delta N) = \alpha_{\text{ctrl}} + \frac{\Delta N \cdot S_{\text{token}}}{B_{\text{NIC}} / k} = \alpha_{\text{ctrl}} + \frac{k \cdot \Delta N \cdot S_{\text{token}}}{B_{\text{NIC}}}$$
2. **用具体数字算一笔拥塞账**：以 `4,096` tokens 系统提示词为例（$\Delta N \cdot S_{\text{token}} = 4,096 \times 128\text{ KiB} = \mathbf{512\text{ MiB}} \approx 536.87\text{ MB}$），在 `400 Gbps`（`50 GB/s`）网卡上：
   - 无拥塞单流（$k = 1$）：纯传输耗时 $\frac{536.87\text{ MB}}{50\text{ GB/s}} \approx \mathbf{10.7\text{ ms}}$（含 `0.3 ms` 控制开销约 **`11.0 ms`**），而本地重算 `4,096` tokens（按 `20,000 tok/s` 单机 Prefill 速率）需要 **`204.8 ms`**——拉取比重算快 **`18.6×`**！
   - 若全集群只有 `1` 份热点副本且遭遇 $k = 16$ 并发扇出：$T_{\text{transfer}} = 0.3 + 16 \times 10.74 \approx \mathbf{172.1\text{ ms}}$，几乎快追上重算时间；而如果把热点扩散到 $r = 3$ 份跨机副本，每份副本扇出降为 $k \approx 5\text{–}6$，传输时间立刻回落到 **`~54–65 ms`**！
3. **Mooncake Conductor 调度判决（`Algorithm 1`，`arXiv:2407.00079v5` §6.2）**：
   调度器不盲目把所有请求塞给最长命中节点，而是先用 `kvcache_balancing_threshold`（记为 $\theta$）过滤微弱优势：
   $$\frac{N_{\text{best}}}{N_{\text{local}}} < \theta \implies \text{留在本地重算增量 } (L_{\text{total}} - N_{\text{local}}),\quad \text{比较 } T_{\text{queue},i} + T_{\text{prefill}}(L_{\text{total}}, N_{\text{local}})$$
   $$\frac{N_{\text{best}}}{N_{\text{local}}} \ge \theta \implies \text{跨机拉取 } \Delta N\text{ 后再算 } (L_{\text{total}} - N_{\text{best}}),\quad \text{比较 } T_{\text{transfer}} + T_{\text{queue},i} + T_{\text{prefill}}(L_{\text{total}}, N_{\text{best}})$$
   这样既避开了高排队热点机器，又在跨机传输把 KV 拉到本地后，顺水推舟完成了**热点副本向空闲节点的扩散**。

### 2.3 两种主流工程范式：中心化元数据池 vs 去中心化 P2P 互助池

初学者在翻开源仓库时很容易把几个名字混在一起，尤其是 Mooncake 仓库里竟然同时存在 **`mooncake-store`** 和 **`mooncake-p2p-store`**：

| 维度 | Mooncake Store（`mooncake-store/`） | LMCache P2P（`LMCache` `v1/distributed`） | 易混淆概念：Mooncake `p2p-store`（`docs/source/design/p2p-store.md`） |
| --- | --- | --- | --- |
| **定位与场景** | **全局分布式 KV Cache 内存/SSD 池**（多机推理/PD 分离共享前缀） | **去中心化实例级 L1 DRAM 互助与内存溢出扩展** | **基于 etcd 的 BitTorrent 式权重/Checkpoint 分发工具**（Go 编写，面向训推权重下发，非动态前缀 KV 池） |
| **元数据与发现** | 中心化 **`MasterService`**（支持 HA 主从与 OpLog）：统一掌管对象目录、Segment 配额、读租约与动态副本 | **无中心目录**：`Coordinator` 仅提供 `/instances` 心跳名单；实例通过 gRPC 直接互查 | 依赖 `etcd` 注册文件 `PayloadInfo`（`Register` / `GetReplica`） |
| **数据面传输** | `Mooncake TransferEngine`（RDMA / TCP / NVLink / Ascend） | `TransferChannel` 抽象，可插拔 **`MooncakeTeTransferChannelClient`** 或 `NIXL` | `Mooncake TransferEngine`（目前仅 RDMA） |
| **防驱逐保护** | Master `Lease::GrantReadLease` 原子 CAS 单调延长 TTL（默认 `10,000 ms`） | Peer `p2p_lookup_and_lock` 上 L1 读锁 + 客户端本地安全边际扣减 + 超时 `quarantine` | `Register`/`GetReplica` 期间要求调用方保证内存不释放，直到 `Unregister`/`DeleteReplica` |
| **写放置与溢出** | `PutStart` 调用 `FreeRatioFirstAllocationStrategy` 等按空闲率分散写入全局 Segment | `P2PStorePolicy` 本地 DRAM 低于 `0.7` 留本地，超阈值轮询 `p2p_reserve_write` 溢出写至 Peer 并删本地 | 按 `maxShardSize`（建议 `64 MB`）分片做种，下游拉取后自动成为新种子 |

---

## 3. 用具体例子走一遍：架构交互、防重拉与热点拥塞消解

下面两幅图把**两种架构的控制/数据面交互**以及**热点扩散协同路由**并列画清，图中每个状态转换都对应到真实源码与练习仿真：

### 3.1 两种分布式池架构对照（图源：[distributed-kv-pool-architectures.mmd](figures/distributed-kv-pool-architectures.mmd)）

```mermaid
flowchart TB
  subgraph MC["范式 A：Mooncake Store（中心化 Master + 全局池化 Segment）"]
    direction TB
    M["MasterService<br/>元数据／分配／读租约／DynamicReplicationController"]
    MC1["Client / P1<br/>PutStart -> PutEnd<br/>GetReplicaList + SelectBestReplica"]
    MC2["Client / P2<br/>本地 MemorySegment<br/>RDMA 注册区（源副本 1）"]
    MC3["Client / P3<br/>动态副本目标 Segment<br/>（HCA 亲和／低水位跨机）"]
    MC1 -- "1. PutStart/GetReplicaList<br/>授予 ReadLease (10s TTL)" --> M
    M -. "2. 热点 QPS 达标<br/>下发 REPLICA_COPY 租约" .-> MC2
    MC2 -- "3. 单边 RDMA 扩散<br/>避开源节点单口拥塞" --> MC3
    MC1 <-- "4. TransferEngine 单边 RDMA Read<br/>按 HCA 亲和与协议评分择优" --> MC2
  end

  subgraph LM["范式 B：LMCache P2P（去中心化实例互助 + P2PStorePolicy 溢出）"]
    direction TB
    Coord["Coordinator (/instances)<br/>仅做实例列表与心跳发现"]
    L1A["Instance A (L1 DRAM)<br/>P2PController + P2PL2Adapter<br/>PrefetchController"]
    L1B["Instance B (L1 DRAM)<br/>本地 L1 注册至 TransferChannel"]
    Coord -. "周期轮询 /instances<br/>建删 Peer 适配器" .-> L1A
    L1A -- "1. gRPC: p2p_lookup_and_lock<br/>返回锁住的 shm_offset 与 TTL" --> L1B
    L1A <-- "2. Mooncake TE / NIXL<br/>单边 RDMA batch_transfer_async_read" --> L1B
    L1A -- "3. L1 使用率 >= 0.7 (P2PStorePolicy)<br/>p2p_reserve_write -> RDMA Write -> finish_write" --> L1B
  end
```

### 3.2 跨节点查找规划、读锁租约与超时隔离的数值推演

我们用练习一（[results.json](evidence/runs/cpu/results.json)）的实际输出走一遍 **LMCache P2P 的一次跨节点前缀加载**：

1. **多源查重与空洞截断（`plan_distributed_prefetch`）**：
   - 请求需要 5 个顺序 Chunk：`["c0_sys", "c1_sys", "c2_doc", "c3_doc", "c4_tail"]`。
   - 当前本地 DRAM L1 只有 `{"c0_sys"}`；Peer 0 锁住了 `{"c1_sys", "c2_doc", "c4_tail"}`，Peer 1 也锁住了 `{"c1_sys", "c2_doc"}`。
   - 在默认 **`"prefix"`** 策略下，由于 `c3_doc` 全网缺失，前缀连续匹配在第 3 块后截断，所以：
     - `l1_keys = ["c0_sys"]`（本地直接用，不走网卡）；
     - `peer_assignments = {0: ["c1_sys", "c2_doc"]}`（Peer 0 按下标优先承包 `c1_sys, c2_doc` 之后把它们从待拉集合扣掉，**Peer 1 的同款副本不会被重复拉取**，且 **`c4_tail` 因前面存在 `c3_doc` 空洞被自动舍弃**，由本地计算或按需解锁）；
     - 若切到 **`"full"`** 稀疏策略（例如配合支持稀疏复用或重算桥接的场景），`peer_assignments[0]` 才会额外包含 `c4_tail`，命中升至 `4` 块。
2. **并发读锁租约与未排干 DMA 隔离（`LeaseProtectedPeerPool`）**：
   - 节点 B 在 `t = 1.0 s` 向节点 A 查锁 `c0_sys`（`128 MiB`），节点 A 授予 `ttl = 10.0 s`（即远端读租约截止至 `11.0 s`）。节点 B 按 LMCache 客户端公式扣减安全边际 $\min(1.0,\ \text{ttl}/10) = 1.0\text{ s}$，得到本地安全截止期 **`safe_deadline_s = 10.0 s`**。
   - 在 `t = 2.0 s`，即便节点 A 内存吃紧触发驱逐，`try_evict("c0_sys", 2.0)` 返回 `False`（被读锁挡住）；`t = 2.5 s` 节点 B 顺利在安全窗口内读完；直到 `t = 12.0 s` 租约过期后，`try_evict` 才放行淘汰。
   - **最危险的边界场景**：假设 `t = 13.0 s` 查锁 `c_hang`（`64 MiB`）发起单边 RDMA Read，但网卡拥塞或对端失联导致到 `t = 25.0 s` 超时返回 **`undrained_dma`（状态码 `-2`）**——此时本地内核驱动或网卡可能仍有未排干的散列表 DMA 在往这块本地目标内存里写字节！如果分配器现在把这块 `64 MiB` 回收再分给下一个请求，迟到的 DMA 数据就会把新请求 KV 悄悄写花！因此必须把该缓冲区永久标记为 `quarantined`（占用 **`67,108,864 B`** 且 `try_evict` 永不释放），宁可损失一点可用内存容量，也绝不发生静默内存踩踏。

### 3.3 热点副本扩散 + 前缀均衡路由的数值演化（图源：[hotspot-replication-and-prefix-routing.mmd](figures/hotspot-replication-and-prefix-routing.mmd)）

```mermaid
flowchart LR
  Req["4,096-token 热点系统提示词<br/>单份 KV = 512 MiB（Llama-3.1-8B）<br/>k = 16 并发请求同时需要此前缀"]

  subgraph Bad["无副本扩散 + 死板前缀路由"]
    N0["Node 0（唯一副本源 + 高排队）<br/>400 Gbps (50 GB/s) 单向出口<br/>k=16 均分带宽 -> 3.125 GB/s/路<br/>拉取耗时从 ~11.0 ms 暴涨至 ~172 ms"]
    Req --> N0
  end

  subgraph Good["热点动态复制 + KVCache 感知均衡调度"]
    DRC["DynamicReplicationController<br/>热窗口 hits >= ceil(QPS * W)<br/>选跨 host_id 低利用率目标<br/>（util_after < high_watermark）"]
    S0["Node 0 (Replica 1)<br/>分流 5-6 路并发"]
    S1["Node 3 (Replica 2)<br/>分流 5-6 路并发"]
    S2["Node 6 (Replica 3)<br/>分流 4-6 路并发"]
    Cond["Conductor（Algorithm 1）<br/>比对 T_transfer + T_queue + T_prefill<br/>低于阈值时宁可本地增量重算"]
    Req --> Cond
    Cond --> DRC
    DRC --> S0
    DRC --> S1
    DRC --> S2
  end
```

在练习二（[results.json](evidence/runs/cpu/results.json)）的 8 节点、34 请求（10 个预热请求 + 24 个并发突发请求，`4,096`-token 系统提示词 + `512`-token 新提问）完整仿真中，四种策略的定量表现一目了然：

| 策略 | 平均 TTFT (ms) | P99 TTFT (ms) | 有效前缀命中率 | 最大源节点并发扇出 | 动态副本数 | 总 RDMA 拉取量 |
| --- | --- | --- | --- | --- | --- | --- |
| `round_robin`（盲目轮询，不跨机拉） | `182.318` | `731.6` | `55.88%` | `0` | `0` | `0` |
| `strict_prefix`（死板最长前缀路由） | `228.847` | `584.4` | `97.06%` | `0` | `0` | `0` |
| `mooncake_hybrid`（关闭动态复制） | `59.772` | `230.4` | `97.06%` | `5` | `0` | `8.00 GiB` |
| `mooncake_hybrid`（开启动态复制 `max=3`） | **`51.170`** | **`230.4`**（第 0 笔冷算本身） | **`97.06%`** | **`3`**（降 40%） | **`2`** | **`5.50 GiB`** |

可以看到：**盲目轮询**把 `7/8` 的突发请求打去重算（P99 高达 `731.6 ms`）；**死板最长前缀**虽然命中率高，但把全部请求排到 `Node 0` 同一条算力队列里（平均 TTFT 反而飙升到 `228.8 ms`）；而 **Conductor 均衡调度 + `DynamicReplicationController` 提前跨主机扩展至 3 副本**后，突发并发由 `Node 0` 与新复制节点共同消化，不仅把平均 TTFT 压低 **`4.47×`** 至 `51.17 ms`，还把源节点最大出向并发扇出从 `5` 压到 `3`、RDMA 传输总量省下 **`31.25%`**！

---

## 4. 从原理走到当前代码

本节所有源码证据均于 `2026-12-08` 实地更新自官方默认分支，**请注意区分默认分支最新演进与已发布论文／早期 tag 之间的差异**。

### 4.1 LMCache P2P：从 `P2PController` 到 `MooncakeTeTransferChannelClient`

固定上游版本：`LMCache/LMCache` `dev` 分支 @ [`7e3161c9c9e12d6546576188b1fb8c95447d3d0d`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/multiprocess/modules/p2p_controller.py)（基于 `v0.6.0rc1` 之上 4 个提交）。

1. **它回答什么问题？——怎样在不引入中心元数据单点的前提下，把各节点的本地 DRAM L1 互连成可查、可借、可溢出的 P2P 池？**
   - **发现与内存注册**（[`P2PController._start_orchestration`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/multiprocess/modules/p2p_controller.py#L230-L268)）：控制器在本地 `StorageManager` 查找唯一标识为 `_P2P_L1_TAGS = MemoryTags(DRAM, LOCAL)` 的 L1 管理器，提取其预分配虚拟地址描述符 `l1_memory_desc`，通过 `initialize_transfer_channel_context` 注册为可供远端直接读写的 DMA 基址；随后用周期线程轮询 Coordinator 的 `/instances` 接口，动态为每个存活 Peer 增删一个 `P2PL2Adapter`。
   - **查锁分离与非阻塞通知**（[`P2PClient`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/p2p.py#L78-L160) & [`P2PController.p2p_lookup_and_lock`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/multiprocess/modules/p2p_controller.py#L312-L360)）：请求端调用 gRPC `p2p_lookup_and_lock` 后拿到远端 `task_id`，回调链式发起 `p2p_query_lookup_results`；远端在收到查锁请求时，仅允许查询本地 DRAM L1（`allowed_l2_memory_tags=frozenset()`，避免 P2P 递归套娃查 L2！）且强制使用 `fetching_policy="full"` 锁住所有命中块，再经 [`_build_addresses`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/multiprocess/modules/p2p_controller.py#L568-L610) 转成 `TransferChannelAddress(offset=obj.shm_offset, size=obj.shm_byte_length)`。
   - **跨 Peer 去重与“Prefix / Full”最终裁决**（[`DefaultPrefetchPolicy.plan_load`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/storage_controllers/prefetch_policy.py#L205-L283)）：即使某台 Peer 在查锁阶段用 `"full"` 锁住了稀疏块，回到请求端的 `PrefetchController` 后，仍由 `plan_load` 统一先合入本地 L1、执行前缀折叠（`fold_unfold_grouped`）或全块过滤，再经 `_plan_tier` 按 Adapter 索引依次扣除 `remaining = remaining - local`，**确保同一个 Chunk 只向一个 Peer 拉取**，未选中的远端读锁立刻由 `submit_unlock` 异步释放。
   - **时间边界与 DMA 未排干隔离**（[`P2PL2Adapter`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py#L965-L1285)）：客户端以发起时刻 `started_at + ttl - min(_OWNER_TTL_MARGIN_S, ttl/10)` 保守判定对端租约是否仍可安全发起读取；而在 `query_load_result` 检测到任务超时或 `TransferChannel` 返回 `undrained_mask`（对应 Mooncake TE 返回 `-2`）时，调用 `_quarantine_objects` 把本地接收 `MemoryObj` 全部 `pin()` 并留存在 `_quarantined_objects` 列表中，永不还给 L1 分配器。
   - **超越本地水位的 P2P 内存借用**（[`P2PStorePolicy`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/storage_controllers/p2p_store_policy.py#L38-L117) & [`P2PL2Adapter.submit_store_task`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py#L1113-L1160)）：当本机 DRAM L1 使用率达到 `write_l1_usage_threshold`（默认 `0.7`）时，`P2PStorePolicy` 轮询选出一台启用了 `write_enabled=True` 的 Peer，先发 `p2p_reserve_write` 预留对端 L1 空间，通过单边 RDMA Write 写入后发 `p2p_finish_write` 提交（`L1Manager.finish_write(..., tag="p2p")`），提交成功后 `select_l1_deletions` 立即删除本地副本，从而把集群零散闲置 DRAM 借用起来。
   - **底层单边批量传输**（[`MooncakeTeTransferChannelClient._submit_transfer`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/transfer_channel/impl/mooncake_te_impl.py#L311-L378)）：把每个对象的 `(offset, size)` 加上两端基址 `base_ptr`，一次性打包进 `engine.batch_transfer_async_read / write(remote_session_id, local_ptrs, remote_ptrs, data_lengths)`。

### 4.2 Mooncake Store：中心化 Master 池化、`Lease`、动态副本与 HCA 亲和选源

固定上游版本：`kvcache-ai/Mooncake` `main` 分支 @ [`a2d8a51ebe3bbbd1cf405439054830a8097e6182`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/master_service.cpp)。

1. **写入放置与去重延续**（[`MasterService::PutStart`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/master_service.cpp#L5461-L5544) & [`FreeRatioFirstAllocationStrategy`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/allocation_strategy.h#L738-L785)）：
   - 写入先向 Master 申请分配空间，支持 `RANDOM`、`FREE_RATIO_FIRST`、`LOCAL_FIRST` 等策略；`FreeRatioFirstAllocationStrategy` 遍历可用 Segment 计算当前空闲比例 `total_free / total_capacity` 降序分配；有趣的是，如果发现同名对象已经存在且有可读副本，`PutStart` 在返回 `OBJECT_ALREADY_EXISTS` 前也会顺手调用一次 `metadata.GrantReadLease`——因为写入方刚刚证明了这个键仍被需要！
2. **无锁单调最大读租约**（[`Lease::GrantReadLease`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/lease.h#L20-L30)）：
   - `MasterService::ReadReplicaList` 返回可读副本前把 `new_deadline = now + default_kv_lease_ttl_`（默认 `DEFAULT_DEFAULT_KV_LEASE_TTL = 10000 ms`）通过原子 CAS 循环写入 `deadline_ns_`，**只允许单调增大、绝不回退**，从而确保较短并发读不会意外缩短先到长请求的保护期。
3. **热点识别与动态副本扩散**（[`DynamicReplicationController`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/dynamic_replication_controller.cpp#L51-L168) & [`SelectPlan`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/dynamic_replication_controller.cpp#L286-L431)）：
   - 每次 `ReadReplicaList` 且当前内存副本数 `< max_memory_replicas`（默认配置为 `2`，`dynamic_replication_mode` 默认 `"off"`，可选 `"observe"` 或 `"enforce"`）时调用 `RecordAccess`；当时间窗 `heat_window_seconds`（默认 `10 s`）内命中达到 `AdmissionMinHits = ceil(admission_qps_threshold * heat_window_seconds)`（默认 `0.8 * 10 = 8` 次）时，异步提交 `REPLICA_COPY` 任务。
   - `SelectPlan` 先用 FNV-1a `StableScore(object_key, segment)` 确定性选源，再筛选未持有该副本、可用空间充足且复制后利用率 `< kTargetHighWatermark` 的目标 Segment，打分元组依次比较 **`(different_host, util, StableScore)`**——优先把热点副本放到**不同的物理主机（`host_id`）**，其次选当前内存占用率最低的节点；随后 Master 颁发携带 `version_epoch`（对象版本纪元，防止对象被删并重建后旧副本任务错写——即防 ABA 竞态）的 `ReplicaActionLease` 与冷却窗口，防止对同一键重复轰炸。
4. **客户端多副本择优与 HCA 亲和**（[`SelectBestReplica`](https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/replica_selection.h#L133-L195)）：
   - 客户端拿到多个副本后，严格按 **`local MEMORY > local NOF_SSD > remote MEMORY > remote NOF_SSD > SHARED_NVME_KV > LOCAL_DISK > DFS > DISK`** 挑选；当开启 `MC_STORE_REPLICA_SCORING=1` 或传入 `preferred_hcas` 时，`PickBestRemoteMemory` 先比 HCA 亲和层级，再比协议分（`rdma = 0.0 < tcp = 1.0`），避免无意识挑中慢速 TCP 副本或跨 NUMA 远端网卡。
5. **两大体系的合流点**：LMCache 已提供 [`MooncakeStoreL2AdapterConfig`](https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/l2_adapters/mooncake_store_l2_adapter.py#L46-L218)，直接将 Mooncake Store C++ 客户端作为共享远端 L2 接入 LMCache（启用 `protocol="rdma"` 时强制预注册 LMCache L1 DRAM 指针）。

### 4.3 与论文设计的边界对照

- **论文与当前主干代码的差异**：Mooncake 论文（`arXiv:2407.00079v5` §6.2）的 `Algorithm 1` 位于全局 **Conductor 调度层**（结合各节点排队长度做 Prefill 选路并在空闲节点触发拉取扩散）；而开源 `mooncake-store` 专注于存储层本身，把“无感知调度侧热点扩散”演进成了主控端基于时间窗 QPS 驱动的 `DynamicReplicationController`（需显式设 `dynamic_replication_mode="enforce"` 开启）。同样地，LMCache 论文（`arXiv:2510.09665v2` §7）描述了中心化 Controller Manager 的 `lookup/move` 视图，而当前 `dev` 分支已新增了完全无中心目录查询开销的 `P2PController` + `P2PL2Adapter`。

---

## 5. 工程上怎样选择、调优与排障

| 选型维度 | 选 **LMCache P2P**（实例互助） | 选 **Mooncake Store**（全局池化） | 选 **LMCache + MooncakeStore L2 组合** |
| --- | --- | --- | --- |
| **适用集群规模** | `2–16` 实例，已有 LMCache L1 DRAM，希望零额外 Master 进程即插即用 | 数十至上百卡大规模集群、PD 分离池、多租户严格配额隔离 | 前端想保留 LMCache `2LTD`/懒卸载/多级 L1，后端需要全局统一持久化与多副本池 |
| **控制面依赖与瓶颈** | 仅 Coordinator `/instances` 发现；但每增加 1 个 Peer 都会触发 O(N) 广播查锁，实例数过大时扇出 RPC 膨胀 | 依赖 `MasterService`（需配 HA 主从）；热点键查询高频集中于 Master，大批量查询须走 `BatchGetReplicaList` | 兼具两者，本地先走 L1 / P2P，未命中回源 Mooncake 全局池 |
| **内存溢出与容量弹性** | 靠 `P2PStorePolicy` 在本地超 `70%` 时向邻机借用内存，**无全局统一水位线与多副本控制** | 由 `FreeRatioFirstAllocationStrategy` 与租户高水位淘汰统一治理全局容量，支持 SSD 预取与动态多副本 | 兼顾本地快速缓冲与全局池大容量 |

**工程上的四个常见代价与失效边界**：
1. **广播查锁扇出膨胀（LMCache P2P）**：实例数从 `8` 涨到 `64` 时，每次 Prefetch 向 `63` 个 Peer 并发发 `p2p_lookup_and_lock` 会造成控制面长尾抖动；此时应改用中心化元数据索引（如 Mooncake Store 或 LMCache Controller）或把 P2P 限定在同机架/同 Pod 子域内。
2. **跨 NUMA / 跨 Rail 降速**：开启 RDMA 后若未绑定与 GPU 同 NUMA Socket / 同 PCIe Switch 的网卡（[09.01](../../09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md)），跨 Socket 走 UPI/QPI 会让实际带宽腰斩；Mooncake 中应开启 `MC_STORE_REPLICA_SCORING=1` 与 `hca_affinity` 优先匹配本侧 HCA。
3. **`DynamicReplicationController` 冷启动窗口与误扩风险**：默认 `admission_qps_threshold = 0.8`、`heat_window_seconds = 10`（即 10 秒至少 8 次读）才扩散；如果 `max_memory_replicas` 设得过大且集群本就处于高水位（`>= target_high_watermark`），副本复制反而挤占常规冷长上下文空间。
4. **`quarantined_bytes` 缓慢泄漏**：在 LMCache P2P 中，若网络长期抖动或 `load_timeout_s` 设得比实际大块 RDMA 传输时间更短，频繁触发超时会把大量 L1 缓冲永久打入 `_quarantined_objects` 导致可用 DRAM 逐渐缩水，必须监控 `quarantined_bytes` 指标并合理放大 `load_timeout_s`。

---

## 6. 代码练习

完整起始框架见 [exercises.py](code/exercises.py)，参考答案见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)，本地运行方法与环境见 [code/README.md](code/README.md)。

### 练习一：分布式查锁规划、单调读租约隔离与 P2P 溢出

**目标**：
1. 在 `exercises.py` 中实现 `plan_distributed_prefetch`：按照 L1 优先、再按 Peer 编号升序分配的原则，对请求的 `chunk_keys` 生成拉取计划。要求支持 `"prefix"`（遇到第一个全网缺失 Chunk 即截断，且不拉取空洞之后的块）与 `"full"` 两种模式，并保证**同一 Chunk 至多被分配到一个源**。
2. 实现 `LeaseProtectedPeerPool`：模拟 Peer 端并发读租约与客户端安全窗口——`lookup_and_lock` 对命中键用单调最大值更新 `lease_expires_at = max(cur, now + ttl_s)`，并返回扣减安全边际 `min(1.0, ttl_s / 10)` 后的 `safe_deadline`；`try_evict` 必须拒绝淘汰仍在租约期内或被隔离的键；`complete_rdma_read` 在 `timed_out=True` 或 `undrained_dma=True` 时把本地接收缓冲永久计入 `quarantined_bytes`（禁止后续驱逐和再分配）。
3. 实现 `simulate_p2p_spillover`：模拟 `P2PStorePolicy`，当本地 DRAM 已用空间达到 `usage_threshold * local_capacity` 后，将后续写入按轮询溢出至有空余容量的 Peer 并释放本地占用。

**验收条件**：
- `"prefix"` 模式下存在空洞 `c3` 时，即使 Peer 0 持有 `c4` 也不得拉取；Peer 0 与 Peer 1 同时持有的 `c1, c2` 只出现在 Peer 0 的任务中；
- 短 TTL 续租（`now=2, ttl=2`）不得缩短先前长租约（`now=1, ttl=10`）的过期时间；触发 `undrained_dma` 后 `quarantined_bytes` 永久增长且不可被新写入挤出；
- 满足 `test_answers.py` 中 `TestExercise1DistributedPool` 全部 3 项单元测试，退出码为 `0`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [answers.py](code/answers.py#L57-L317)，CLI 演示见 [run_answers.py](code/run_answers.py#L26-L81)。

1. **多源去重与空洞截断**：先用 `all_available = local_l1 | union(peer_hits)` 决定哪些 Chunk 有资格进入 `needed_keys`（`"prefix"` 在首次缺失处 `break`），再依次从 `needed_set` 中扣减本地 L1 与按 `sorted(peer_hits)` 遍历的各 Peer 命中集，从而严格保证不重拉、不跨洞。
2. **单调租约与未排干 DMA 隔离**（[results.json](evidence/runs/cpu/results.json#L35-L53)）：`c0_sys`（`128 MiB`）在 `t=1.0 s` 获 `10.0 s` 租约后安全截止期为 `10.0 s`，`t=2.0 s` 驱逐被拒绝，`t=12.0 s` 过期后方才淘汰；`c_hang`（`64 MiB`）触发 `undrained_dma` 后 `quarantined_bytes = 67,108,864 B` 且永久阻塞后续驱逐与覆盖分配。P2P 溢出演示（[results.json](evidence/runs/cpu/results.json#L54-L62)）中，本地容量 `1000 B`（`70%` 阈值 = `700 B`），连续写入 10 份 `128 B` 对象后，前 6 份（`768 B >= 700 B`）留在本地，后 4 份（`512 B`）轮询溢出各 `256 B` 到 Peer 0 与 Peer 1。
3. **常见错误**：在 `"prefix"` 模式下忘记先把各 Peer 视图合并成全局存在位图就各自做前缀截断，会把“本地有 `c0`、Peer 0 有 `c1`、Peer 1 有 `c2`”的接力前缀错判为在 `c1` 处断链。

</details>

### 练习二：热点动态复制、HCA 亲和选源与前缀均衡路由协同仿真

**目标**：
1. 实现 `fnv1a_stable_score` 与 `HotspotReplicationTracker`：按 Mooncake `DynamicReplicationController` 语义在滑动/固定窗口 `heat_window_s` 内统计命中次数，达到 `ceil(admission_qps_threshold * heat_window_s)` 且未处于冷却期、当前内存副本数 `< max_memory_replicas` 时，用 FNV-1a 哈希选源并优先挑选**不同 `host_id`、复制后利用率 `< target_high_watermark` 且当前利用率最低**的目标节点生成副本计划。
2. 实现 `select_best_replica`：严格按 `local MEMORY > remote MEMORY > local DISK > remote DISK` 选源；在多个远端内存副本间依次按 `HCA 亲和层级`、`协议分（rdma=0.0 < tcp=1.0）` 与 `当前出向并发扇出 active_egress_flows` 择优。
3. 实现 `simulate_cluster_hotspot_routing`：在 8 节点（`400 Gbps` NIC，`20,000 tok/s` 单机 Prefill 速率）集群上对比 `round_robin`、`strict_prefix` 与 `mooncake_hybrid`（开/关动态复制）在 10 次预热 + 24 路突发热点系统提示词请求下的平均／P99 TTFT、有效前缀命中率与源端最大并发扇出。

**验收条件**：
- 达到 `admission_min_hits` 前不触发副本创建；跨 `host_id` 且不超 `0.85` 高水位线的节点胜出同主机更空闲节点；
- 相同 HCA 亲和且同为 `rdma` 时，出向并发流更少的源节点胜出；
- 集群突发压测中，`mooncake_hybrid`（开启动态复制）相对 `strict_prefix` 明显降低平均与 P99 TTFT 并保持 `> 90%` 有效命中率，通过 `TestExercise2HotspotAndRouting` 全部 3 项单元测试。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [answers.py](code/answers.py#L320-L893)，CLI 演示见 [run_answers.py](code/run_answers.py#L84-L156)。

1. **窗口准入与跨主机放置**（[results.json](evidence/runs/cpu/results.json#L65-L89)）：`heat_window_s = 10.0, admission_qps_threshold = 0.8` 时 `admission_min_hits = 8`；第 8 次访问触发将 `sys_prompt_4k` 从 `node-0 (host-0)` 复制到 `node-1 (host-1)`，冷却后进一步复制到 `node-3 (host-3)`，达到 `max_memory_replicas = 3`。
2. **四策略仿真数值对比**（[results.json](evidence/runs/cpu/results.json#L90-L131)）：`round_robin` 平均 `182.318 ms` / P99 `731.6 ms`（命中率 `55.88%`）；`strict_prefix` 命中率虽达 `97.06%`，但全排队堵死在 `node-0` 上导致平均 TTFT 恶化至 `228.847 ms`（P99 `584.4 ms`）；`mooncake_hybrid` 关复制将平均 TTFT 降到 `59.772 ms`，但 `node-0` 出向最大扇出达 `5`、总 RDMA 达 `8.00 GiB`；开启动态复制（3 副本）后平均 TTFT 进一步降至 **`51.170 ms`**、最大扇出降至 **`3`**、总 RDMA 降至 **`5.50 GiB`**。
3. **常见错误**：在模拟多路并发 RDMA 拉取时把 `t_transfer` 当成固定 `size / nic_bw` 常数，忽略源节点出向网卡带宽被 $k$ 路平分，会导致单副本热点完全看不到拥塞拐点、低估动态复制收益。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 分布式 KV 池为什么不能直接用普通对象存储／gRPC 把 KV 传过来，而一定要用 RDMA 单边原语和预注册内存？ | 跨节点 `64 KB` 小消息带宽在 `8×400 Gbps` 网卡上会塌陷到 `4 GBps`（须 `16 MB` 级大块批量才跑满 `49 GBps`）；走 gRPC/Socket 会引入序列化与内核多趟内存拷贝并阻塞远端推理线程；预注册 Pinned DRAM 配合 `Mooncake TransferEngine` 单边 RDMA Read 可绕过远端 CPU 直接零拷贝拉取大 Chunk。 |
| **实现分析** | 并发情况下，如果节点 A 正在用单边 RDMA Read 读取节点 B 的某个块，节点 B 突然内存满了把该块淘汰覆盖了怎么办？ | 必须由控制面租约加代码级隔离双保险防住：① 查锁/查询时在远端授出写死安全边界的读租约（如 Mooncake `Lease::GrantReadLease` 原子单调最大延长 `default_kv_lease_ttl_`、LMCache `p2p_lookup_and_lock` 锁住 L1 键），未过期时严禁驱逐；② 客户端扣减网络时间余量，一旦超时或出现未排干 DMA（`-2`），像 `P2PL2Adapter._quarantine_objects` 那样把本地目标缓冲永久 `pin()` 隔离，防止分配器复用引起静默内存踩踏。 |
| **方案选择** | 在集群中已经有 KV 感知网关路由（如第 `12.04` 节）了，为什么还要做 Mooncake Store / LMCache P2P 跨机拉取与热点复制？ | 路由只能把请求发给“已有前缀的副本”，一旦某租户或系统提示词流量超过单副本算力上限（如占集群 40% 流量），单纯 KV 路由要么被迫丢弃命中打去空节点冷重算，要么把热节点排队拉爆；把远端 DRAM 池化并做动态多副本扩散后，空闲节点可以十几毫秒从邻机零重算拉来大前缀并自然形成新副本，打破“缓存亲和”与“算力均衡”的死结。 |
| **排障验证** | 上线分布式 KV 池后，发现跨机拉取反而比本地重算更慢，或者集群可用内存越跑越少（疑似泄漏），怎么定位？ | **① 跨机比重算慢**：核查是否未开启 RDMA 而回退了 `tcp`（查 Mooncake `MC_STORE_REPLICA_SCORING=1` 与协议分布）、是否跨 NUMA 选了远端网卡（检查 HCA 亲和）、是否热点单副本出向扇出 $k$ 过高未启用 `DynamicReplicationController`、或 Chunk 过小导致控制面与小包开销反超 Prefill；**② 可用内存持续缩水**：重点监控 LMCache `quarantined_bytes`（若 `load_timeout_s` 过短触发频繁超时隔离会永久锁死 L1 空间）以及异常断连后残留未释放的读租约 TTL 是否过长。 |

---

## 8. 适用范围与延伸

- **教学简化与硬件验证边界**：本机（macOS CPU）无多机 InfiniBand/RoCEv2 网卡与 `ibv_reg_mr` 内核驱动，未实机运行 `Mooncake TransferEngine` 与 `LMCache P2PL2Adapter` 跨机压测；文中 `4 GBps` vs `49 GBps` 传输消息粒度表、23,608-req trace 热点偏斜与 `525%`/`75%` 吞吐数据均引自 `arXiv:2510.09665v2` 与 `arXiv:2407.00079v5` 对应实验环境，CPU 练习代码通过可控并发排队与带宽平分模型复现核心机制。
- **下一步问题**：推理侧的跨机 KV 池解决了热前缀共享，但在大规模预训练与微调集群上，同样有另一类严重的集群 I/O 墙——成百上千万个小样本文件引发的元数据风暴与多机共享读抖动。下一节 **`13.03` 大规模训练数据集分布式缓存** 将分析样本打包、元数据缓存、本地 NVMe 预热与多机一致性协同。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
