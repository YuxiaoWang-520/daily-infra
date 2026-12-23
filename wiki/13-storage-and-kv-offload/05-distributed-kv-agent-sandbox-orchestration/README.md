---
title: "分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？"
date: "2026-12-23"
timezone: "Asia/Shanghai"
status: published
chapter: "13-storage-and-kv-offload"
section: "05"
article_id: "13.05"
topics: [Distributed KV Cache, Multi-Tenant Isolation, Quota Management, Mooncake Store, Mooncake Conductor, LMCache Coordinator, IsolatedLRU, PrefetchController]
prerequisites: ["04.11", "12.04", "13.02"]
source_checked_at: "2026-12-23T11:10:00+08:00，固定 Mooncake (801c6971)、LMCache (ef784ecd) 与 arXiv:2407.00079v5 / arXiv:2510.09665v2 / NDSS 2025 PROMPTPEEK / arXiv:2511.02230v7"
---

# 分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？

<!-- textbook-nav -->
> 所属章节：[第 13 章：AI 存储系统与分级 KV Offload](../README.md) ｜ 本节编号：`13.05` ｜ 发布日期：`2026-12-23`
> 上一节：[13.04 大规模 Checkpoint 与并行文件系统](../04-checkpoint-parallel-storage-io/README.md) ｜ 下一节：无（第 13 章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：当多租户 Agent 沙箱从单机扩展到跨节点分布式 KV 池（Mooncake Store／Conductor 与 LMCache Coordinator／P2P）时，单靠引擎本地的 `cache_salt` 会同时在**全局索引旁路、共享池挤占（noisy neighbor）与长上下文回源拥堵**三处失守。生产级分布式 KV 编排必须打通三层协同控制：**① 盐值命名空间全链路贯通**——Mooncake 通过 `TenantId`（`'\0'` 分隔作用域键 + `NamespaceTable` 独立路由与淘汰索引）及 Conductor `ContextKey`（逐引擎还原 vLLM V1 块 0 `cache_salt` 与 SGLang 命名空间种子）阻断跨机与跨引擎侧信道；LMCache 则在 `KeyDirectory` 的前缀 `/directory/lookup` 与非前缀 `/directory/blend-lookup`（`BlendNamespace`）上同步校验 `cache_salt`，并通过 `EventGate`（`incarnation` 围栏 + `seq` 去重）区分私有 L1 与共享 L2（`owner=""`，防 $N$ 倍重复计费与误清）；**② 租户配额防挤占与生命周期保护**——LMCache 采用“双轴账本 `CacheUsageManager` + 启动豁免／武装白名单 `QuotaManager` + 分桶 `IsolatedLRU` + 全局 `/cache/pins`”做异步按盐淘汰，Mooncake 采用“64-bit 原子 `TenantQuotaAccount` + 写前 `OnGrow` 硬拦截 + Hamilton 最大余数法按容缩放 + `OnMaintenance` 独立巡检 + `SoftPin` 延迟淘汰”，在噪声租户洪峰下把稳态租户热点前缀留存率从全局 LRU 的 `33.3%` 拉回 **`100%`**；**③ 长上下文回源与写回干扰隔离**——LMCache `PrefetchController` 用 `HIGH/NORMAL` 双队列 + `inflight_watermark=0.5`（限制 `staging + lookup + locked + request` 上限）+ `skip_l1` 仅缓冲旁路防止大上下文回源 pin 死 L1，在仿真中将在线高优延迟从 `7` ticks 压回 **`1` tick**、零写拒绝与零热缓存驱逐；Mooncake 则以 Count-Min Sketch 频次门控（默认 `2`）、DRAM 水位门控、全局队列上限与每次心跳 `1` 任务的节流阀隔离冷扫盘晋升对在线内存的冲击。

前置阅读：[04.11 面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享](../../04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md)、[12.04 多机推理 KV 路由与扩缩容](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md)、[13.02 分布式 KV Cache 池](../02-distributed-kv-cache-pool/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [04.11](../../04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md) 中，我们已经搞定了单台推理实例上的 `cache_salt` 防 *PROMPTPEEK* 侧信道、工具暂停期 TTL 以及局部修改复用；在 [12.04](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) 中，我们搭起了多副本 KV 感知路由；在 [13.02](../02-distributed-kv-cache-pool/README.md) 中，我们用 Mooncake Store 和 LMCache P2P 把集群各节点的 Host DRAM、本地 NVMe 和共享后端池化成了一张分布式 RDMA KV 缓存网。

现在你把一个 **`8` 节点（每节点 `512 MiB` 仿真缩放基准／生产级 `512 GiB` L1 DRAM + 共享 NVMe/S3 L2）多租户 Agent 沙箱集群**上线，上面同时跑着上百个用户的 Coding Agent 与长文档分析任务。三天内你连续接到三起线上告警：

- **故障 A（跨机路由与共享池把单机隔离撕了个口子）**：每个 vLLM／SGLang 节点都传了 `cache_salt`，可上线两天后安全团队发现两件事——第一，全局前缀路由器收到引擎发的 ZMQ `BlockStored` 事件后，如果没按 `(tenant_id, cache_salt)` 与引擎同源算法重算哈希，或者一个实例重启后旧的 L1 记录没被清除（incarnation 未围栏），路由器要么错算命中、要么让两个沙箱在共享池正则扫描／Blend 索引里撞到同一批物理块；第二，S3/Mooncake 共享 L2 池被 `8` 个节点同时上报，后台统计出来的租户用量居然凭空膨胀成了真实大小的 `8` 倍！
- **故障 B（噪声邻居一夜洗空全集群热前缀）**：租户 A（稳态编码沙箱）有 `48 GiB` 高频复用的系统提示词与仓库骨架前缀；凌晨 2 点租户 B 突然发起批量 128K 长代码库扫描，连续写入 `96+ GiB` 只读一次的冷 KV 块。由于共享 L2 池和各节点缓存仍用全局 LRU，租户 B 在几分钟内把租户 A 辛辛苦苦暖起来的 `48 GiB` 热前缀全部踢出了缓存池！更吓人的是，尝试给 Coordinator 重启升级时，刚一启动内存里配额表还没来得及从外部控制面同步完，差点把全部已有租户的缓存当成“未注册零配额”一口气清零！
- **故障 C（长上下文回源把在线短请求拖死、L1 缓冲直接卡死）**：早高峰几十个挂起等待工具返回的长上下文 Agent（`64K` tokens）同时唤醒，蜂拥从远端 NVMe/S3 L2 往本地 DRAM L1 预取回源。回源任务一口气把 L1 的 `staging` 缓冲区和读锁占满，结果不仅当前正在跑的 `4K` 在线高优请求被堵在回源队列后面、TTFT 暴涨，连正在生成新 token 的本地写请求 `reserve_write` 都因为申请不到 L1 内存而连续失败甚至触发晋升抖动（刚从盘晋升进 DRAM 就被高压驱逐踢掉）。

这三个跨节点故障汇聚成第 13 章扩展收官节唯一的主问题：

> **当单机 Agent 沙箱扩展到跨节点分布式 KV 池（Mooncake Store／LMCache P2P）时，存储系统与全局编排层怎样实现跨机多租户盐值命名空间隔离、热点配额防挤占（noisy neighbor），以及长上下文回源／预取对在线延迟的干扰隔离？**

---

## 2. 先补齐必要基础：跨节点隔离、配额账本与回源预算的三笔底账

在打开 C++ 和 Python 上游源码前，我们先用初学者也能手算的小例子把三个最核心的概念建立起来，并澄清两个极易踩坑的直觉误区。

### 2.1 从单机 `cache_salt` 到跨节点全局命名空间

在单机引擎内（[04.11](../../04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md)），`cache_salt` 只是计算块哈希时混入的一个额外字符串。但到了分布式存储与全局编排层，**“谁属于哪个租户”必须在三条不同的通道上保持严格对齐**：

1. **计算通道（Engine + Global Router）**：如果集群同时混部了 vLLM 和 SGLang 实例，或者路由器要替客户端向多个节点做前缀匹配，路由器不能盲信“某节点随口上报的 64 位整数”，而必须用**和引擎完全一致的盐值哈希配方**自己复算一遍前缀链（例如 Mooncake Conductor 的 `VllmV1HashChain` 与 `SglangHashChain`）。
2. **存储键通道（Distributed KV Store）**：在 Mooncake Store 里，同一个用户键（例如 `"block_hash_0x1234"`）可能被不同租户使用，甚至租户名里可能带冒号 `:` 或斜杠 `/`。如果简单用 `:` 拼接，`"a"` + `"b:c"` 和 `"a:b"` + `"c"` 就会撞成同一个字符串 `"a:b:c"`！因此 Mooncake `TenantId::MakeScopedKey` 选用 **NUL 字节 `'\0'` 作为隔离分隔符**（`tenant_id + '\0' + user_key`），并且严格禁止 `tenant_id` 为空、禁止以保留前缀 `'_'` 开头或包含非打印 ASCII 字符（`0x20 <= c < 0x7f`）。
3. **非前缀／全局目录通道（Coordinator Directory & Blend）**：LMCache 的全局目录（`KeyDirectory`）不仅服务前缀匹配，还服务非前缀融合（CacheBlend `/directory/blend-lookup`）。哪怕两个沙箱对某段文档算出了相同的 `chunk_hash`，匹配也必须严格限制在同一个 `BlendNamespace(model_name, cache_salt, world_size, tags)` 内。

### 2.2 为什么“全局 LRU”和“按节点限额”在分布式共享池都会失效？

我们先用一组能手算的小数字对比三种常见做法。设分布式共享 KV 池总容量为 `128 MiB`（`32` 个 `4 MiB` Chunk）：
- **稳态租户 `tenant_agent`** 配额 `64 MiB`，先写入 `12` 个热前缀 Chunk（共 `48 MiB`）；
- **突发租户 `tenant_burst`** 配额 `32 MiB`，随后一股脑写入 `24` 个一次性冷扫描 Chunk（共 `96 MiB`）；
- **未注册租户 `tenant_unknown`** 随后写入 `4` 个 Chunk（`16 MiB`）。

如果用**全局共享 LRU**（无租户隔离）：总写入 `12 + 24 + 4 = 40` 个 Chunk（`160 MiB`），超出池容量 `32 MiB`（`8` 个 Chunk）。由于 `tenant_agent` 的 `12` 个块写入最早，全局 LRU 毫不犹豫地把最老的 `8` 个块全部踢掉！结果 `tenant_agent` 只剩 `4` 个块（`16 MiB`，**留存率暴跌至 `33.3%`**），而越界洪峰 `tenant_burst` 反而稳稳霸占了 `24` 个块（`96 MiB`，是自己配额的 `3` 倍）！

> **初学者最容易误解的具体问题（一）：“既然每台机器都有本地 `IsolatedLRU`，我在集群每台服务器上直接配好单机配额上限不就行了，为什么还需要集群级的 Coordinator 配额编排？”**
>
> **因为共享存储池（如 S3、共享 NVMe 或跨机 Mooncake 池）和“全集群总容量”对单台节点都是不可见的！**
> 1. 假设集群有 `8` 台推理节点共用同一个 S3/L2 池，租户 B 的集群总配额是 `32 GiB`。如果在每台节点本地各自配 `32 GiB`，租户 B 把请求打散到 `8` 台节点上就能偷偷写满 `8 × 32 = 256 GiB`；反过来如果每台强行拆成 `4 GiB`，只要某台节点热一点就会提前把租户 B 踢空，而另一台节点上的配额闲着不能借用。
> 2. 更危险的是**双端不同步冲突**：LMCache 官方文档特别警告（`docs/source/mp/coordinator.rst#L716-L726`）——**绝对不要同时开启节点本地 `/quota` 与 Coordinator `/quota`！** 因为节点本地的 `QuotaManager.get_limit_bytes` 对本地未注册盐值一律返回 `0`，一旦配额只注册在 Coordinator 上，节点本地的淘汰循环会认为这些盐值配额为 `0`，瞬间把全池合法租户的缓存全部清零！

### 2.3 长上下文回源（Backfill / Promotion）为什么会 pin 死 L1 并拖垮在线请求？

最后看第三笔底账：L2（NVMe／S3／远端池）到 L1（Host DRAM）的**异步回源／预取（Prefetch / Promotion）**。

很多人误以为“回源反正是后台异步读，不占 GPU 显存，想发多少就发多少”。让我们算一笔账：
设单节点 L1 DRAM 总容量为 `512 MiB`，其中 **`160 MiB`** 已经放着高频热前缀。此时有 `3` 个 `64K` 长上下文突发任务（每个需要回源 `224 MiB`、`14` 个 `16 MiB` 块，带宽每 tick `32 MiB`）在 `tick = 0` 到达；紧接着 `tick = 1` 来了 `2` 个高优短在线请求（各 `16 MiB`），同时每 tick 在线新请求需要向 L1 写入 `96 MiB`。

1. **如果不做回源水位控制（Unbounded FIFO）**：`tick = 0` 时系统看到 `512 MiB` 空着 `352 MiB`，先把 `cold_0`（`224 MiB`）放进队列，接着为了给 `cold_1`（`224 MiB`）腾 `staging` 缓冲，直接把那 `160 MiB` 热 L1 全部踢光！两个 `cold` 任务一共把 **`448 MiB` L1 内存全部用写锁（staging lock）钉死在路上**！结果 `tick = 1` 到来时：
   - 在线新写要 `96 MiB`，可空闲只剩 `64 MiB`，且那 `448 MiB` 全被回源钉住无法驱逐 $\rightarrow$ **在线写连续被拒（`write_rejections = 6`）**；
   - 高优短请求 `hot_0`、`hot_1` 排在长上下文 FIFO 后面干等 `cold_0/cold_1` 搬完，延迟飙升到 `7` ticks！
2. **如果加上回源水位门控 + 优先级队列 + `skip_l1`**：只要规定“所有在途回源占用 `staging + lookup + prefetch_locked + req` 不得超过 `inflight_watermark * C_L1 = 0.5 × 512 = 256 MiB`”：
   - `tick = 0` 只能放行 `cold_0`（`224 MiB`），`cold_1` 被优雅拦在等待队列中——那 `160 MiB` 热 L1 **一字节都没被挤掉**；
   - `tick = 1` 高优请求 `hot_0`、`hot_1`（共 `32 MiB`）正好钻进剩下的 `256 - 224 = 32 MiB` 在途配额窗口，并插队到 `NORMAL` 队列之前，**`1` tick 立刻完成**，同时剩余 `512 - 160 - 224 - 32 = 96 MiB` 空闲完美接住在线新写（**`0` 次写拒绝**）！
   - 更进一步，如果对一次性冷扫描 `cold_0` 启用 `skip_l1`（`BufferOnlyPrefetchPolicy`），它拷贝进 GPU L0 后立刻从 L1 释放，根本不会在 L1 LRU 里留下一堆一次性垃圾。

---

## 3. 用具体例子走一遍：两大工业级架构全链路对照

目前开源生态中，**Mooncake（Store + Conductor）** 与 **LMCache（Coordinator + MP Server）** 代表了多租户分布式 KV 编排的两种典型工程路径：前者是**中心化元数据强准入**（写前原子扣配额 + 独立租户命名空间），后者是**事件流汇总 + 异步按盐淘汰**（`EventGate` 围栏 + `IsolatedLRU` 后台清退）。

### 图解 1：多租户盐值命名空间、双轴账本与配额隔离（图源：[figures/multi-tenant-kv-pool-isolation.mmd](figures/multi-tenant-kv-pool-isolation.mmd)）

```mermaid
flowchart TB
  subgraph Router["1. 全局前缀路由与盐值命名空间隔离"]
    Req["多租户请求<br/>(tenant_id, model, cache_salt, tokens)"] --> Cond["Mooncake Conductor<br/>ContextKey=(tenant, model, lora, block_size)"]
    Cond --> VllmH["VllmV1HashChain<br/>Block 0 注入 cache_salt (tagged/untagged)"]
    Cond --> SglH["SglangHashChain<br/>sglang-cache-namespace-v1 / event-namespace-v1"]
    Req --> LmcDir["LMCache KeyDirectory<br/>ObjectKeyIdentity.cache_salt + BlendNamespace"]
  end

  subgraph MooncakePath["2A. Mooncake Store：准入前硬配额 + NamespaceTable"]
    MT["TenantId::MakeScopedKey<br/>tenant_id + '\\0' + user_key"] --> NT["NamespaceTable<br/>per-tenant ObjectRoute + LeaseEvictionIndex"]
    NT --> TQP["TenantQuotaPolicy::OnGrow<br/>64-bit 原子 Account::TryCharge"]
    TQP -- "charged + bytes > Q_eff" --> Reject["TENANT_QUOTA_EXCEEDED<br/>(写前拦截，零分配)"]
    TQP -- "OnCapacityChanged" --> Ham["Hamilton 最大余数法<br/>按 C_alloc 比例重算 Q_eff"]
    TQP -- "OnMaintenance 独立巡检" --> Shed["EvictNamespaceMemory<br/>仅裁剪超水位租户并尊重 SoftPin"]
  end

  subgraph LMCachePath["2B. LMCache Coordinator：事件双轴账本 + IsolatedLRU"]
    EG["EventGate<br/>incarnation 围栏 + seq 去重"] --> CUM["CacheUsageManager<br/>轴1:(tier,salt) / 轴2:(tier,inst,backend)"]
    CUM -- "shared=True -> owner=''" --> NoDup["共享池只记 1 份，节点重启不归零"]
    CUM --> FEC["FleetEvictionController<br/>IsolatedLRU + /cache/pins 保护"]
    QM["QuotaManager<br/>启动 default=None 豁免 -> 同步后 PUT 0 武装"] --> FEC
    FEC -- "usage >= watermark * limit" --> Del["DELETE /cache/objects<br/>仅淘汰超限 salt 的 LRU"]
  end

  Router --> MooncakePath
  Router --> LMCachePath
```

### 3.1 具体数值推演一：多租户配额缩放与四模式淘汰对比

以下全部数值由 [code/answers.py](code/answers.py) 在 CPU 实测并归档于 [results.json](evidence/runs/cpu/results.json)：

1. **Hamilton 最大余数法按容缩容（Mooncake `BuildEffectiveQuotaAssignmentsImpl`）**：
   假设集群当前可分配内存容量因节点下线缩水到 $C_{\text{alloc}} = 100\text{ MiB} = 104{,}857{,}600\text{ B}$，三个租户申请的配额分别为 `tenant_a = 70 MiB`、`tenant_b = 40 MiB`、`tenant_c = 30 MiB`（总申请 `140 MiB > 100 MiB`，超卖 `40%`）。按比例下取整并按最大余数（同余数按 `tenant_id` 字典序）分配剩余字节：
   - `tenant_a`: $\lfloor 100\text{ MiB} \times \frac{70}{140} \rfloor = \mathbf{52{,}428{,}800\text{ B}}$（恰好 `50.0 MiB`）；
   - `tenant_b`: $\lfloor 104{,}857{,}600 \times \frac{40}{140} \rfloor = \mathbf{29{,}959{,}314\text{ B}}$（余数 $40/140$，约 `28.57 MiB`）；
   - `tenant_c`: $\lfloor 104{,}857{,}600 \times \frac{30}{140} \rfloor = \mathbf{22{,}469{,}486\text{ B}}$（余数 $100/140$，分得最后的零头字节，约 `21.43 MiB`）；
   - 严格满足总和 $= 52{,}428{,}800 + 29{,}959{,}314 + 22{,}469{,}486 = \mathbf{104{,}857{,}600\text{ B}}$，**既不超分也不浪费 1 字节**！

2. **噪声邻居工作负载四模式对照（池容量 `128 MiB`，Chunk `4 MiB`）**：

| 策略模式 | `tenant_agent` 留存（申请 `12` 块 / `48 MiB`） | `tenant_burst` 留存（写入 `24` 块 / 配额 `32 MiB`） | `tenant_unknown` 留存（未注册 `4` 块 / `16 MiB`） | 关键机制行为 |
| --- | --- | --- | --- | --- |
| **全局共享 LRU（无隔离）** | **`4` 块（`16 MiB`，被踢 `8` 块）** | `24` 块（`96 MiB`） | `4` 块（`16 MiB`） | 最早写入的稳态热前缀沦为牺牲品 |
| **LMCache `IsolatedLRU`（启动豁免 `default=None`）** | **`12` 块（`48 MiB`，`0` 驱逐）** | `8` 块（`32 MiB`，逐出 `16` 块） | `4` 块（`16 MiB`，豁免保留） | Coordinator 冷启动未同步完配额前，保护未知租户不被误杀 |
| **LMCache `IsolatedLRU`（武装白名单 `default=0`）** | **`12` 块（`48 MiB`，`0` 驱逐）** | `8` 块（`32 MiB`，逐出 `16` 块） | **`0` 块（逐出 `4` 块）** | 外部控制器 `PUT /quota/config` 设为 `0` 后全量清退未授权盐值 |
| **Mooncake `TenantQuotaPolicy`（`hwm=0.85, r=0.25`）** | **`12` 块（`48 MiB`，`0` 驱逐）** | `4` 块（`16 MiB`，写前拒 `16` 次 + 巡检踢 `4` 块） | **`0` 块（写前全拒 `4` 次）** | `OnGrow` 写前硬截断不许超分，`OnMaintenance` 回收到目标水位 `60%` 以下 |

### 图解 2：长上下文回源（Prefetch）与晋升（Promotion）干扰隔离（图源：[figures/backfill-and-promotion-isolation.mmd](figures/backfill-and-promotion-isolation.mmd)）

```mermaid
flowchart LR
  subgraph Problem["无隔离长上下文回源（Unbounded FIFO）"]
    direction TB
    Burst0["64K 冷长文回源突发<br/>占据全部 L1 Staging + 挤压热前缀"] --> Starve["在线新写 reserve_write 被拒<br/>短高优请求排长队阻塞"]
  end

  subgraph LMCacheGate["LMCache PrefetchController 隔离闭环"]
    direction TB
    QHigh["_high_priority_queue (优先排空)"] --> Adm{"_can_admit_new_prefetch"}
    QNorm["_pending_queue (NORMAL 长文)"] --> Adm
    Adm -- "idle 且 locked==0" --> Bypass["空载旁路防饿死"]
    Adm -- "staging+lookup+locked+req <= w * C_L1<br/>且 free - lookup >= req" --> Load["执行 L2 -> L1 异步加载"]
    Adm -- "超限" --> Wait["保留在队列等待 L1 释放唤醒"]
    Load --> Ret{"PrefetchPolicy.plan_l1_retention"}
    Ret -- "skip_l1 (BufferOnly)" --> DelAfter["L1->L0 拷贝完即删<br/>零污染热 L1 LRU"]
    Ret -- "default (retain)" --> Keep["保留在 L1 供后续复用"]
  end

  subgraph MooncakeGate["Mooncake Promotion 三道门控 + 心跳限流"]
    direction TB
    Miss["Get 仅命中 LOCAL_DISK"] --> G1{"Gate 1: Count-Min Sketch<br/>freq >= threshold (默认 2)?"}
    G1 -- "一次扫盘 freq=1" --> Drop1["拒绝晋升，零 DRAM 污染"]
    G1 -- "达标" --> G2{"Gate 2: DRAM used_ratio<br/>< eviction_high_watermark?"}
    G2 -- "高压" --> Cand["记入 promotion_candidates<br/>降压后重试"]
    G2 -- "低压" --> G3{"Gate 3: promotion_in_flight<br/>< queue_limit (默认 50000)?"}
    G3 -- "入队" --> HB["PromotionObjectHeartbeat<br/>每次至多取 max_per_heartbeat (默认 1)"]
  end
```

### 3.2 具体数值推演二：L1 回源干扰隔离与 Mooncake 晋升门控

在练习二仿真（[results.json](evidence/runs/cpu/results.json)）中，设定 `L1 = 512 MiB`、已驻留热前缀 `160 MiB`、`inflight_watermark = 0.5`（在途上限 `256 MiB`）、搬运带宽 `32 MiB/tick`、每 tick 在线新写 `96 MiB`：

- **无隔离 FIFO 基线**：`tick=0` 同时放入 `cold_0`（`224 MiB`）与 `cold_1`（`224 MiB`），直接驱逐光全部 **`160 MiB` 热 L1**；在线新写遭遇 **`6` 次写拒绝**；`tick=1` 到达的高优请求 `hot_0`／`hot_1` 被迫排队到 **`7` ticks** 才完成。
- **LMCache 门控隔离（`HIGH` 优先 + `inflight_watermark=0.5` + `skip_l1`）**：`tick=0` 仅放行 `cold_0`（`224 MiB`）；`tick=1` 的 `hot_0`/`hot_1`（共 `32 MiB`）立即插队进入 `256 - 224 = 32 MiB` 剩余配额窗口，在 **`1` tick** 内完成（`7×` 加速）；热 L1 驱逐为 **`0` 字节**，在线写拒绝 **`0` 次**！
- **Mooncake 三道晋升门控**：当 `dram_used_ratio = 0.72`（低于 `0.85` 水位）时，只访问 1 次的 `cold_scan_0` 被 Count-Min Sketch 门控直接拒绝（零 DRAM 污染），而 `freq >= 2` 的 `hot_sys_0`、`hot_sys_1` 顺利入队，并按 `promotion_max_per_heartbeat = 1` 拆成两批下发；当 `dram_used_ratio = 0.90 >= 0.85` 时，`hot_sys_0` 也被水位门控拦截并记入 `promotion_candidates` 等待压力解除。

---

## 4. 从原理走到当前代码

以下源码追踪均基于 `2026-12-23` 检索并固定的上游默认分支：
- **Mooncake**（`main` @ [`801c6971`](https://github.com/kvcache-ai/Mooncake/tree/801c6971faaa0cdb98be73011d5d08ea97d07d97)）
- **LMCache**（`dev` @ [`ef784ecd`](https://github.com/LMCache/LMCache/tree/ef784ecd9898b6a894d1a6b3b53c8c35143532dd)）

### 4.1 跨机多租户盐值命名空间：Mooncake `TenantId` + Conductor vs. LMCache `KeyDirectory`

#### 1) Mooncake Store 命名空间与 `\0` 隔离键

这一段源码回答：**为什么仅靠网关拼接字符串前缀会埋下越权或碰撞隐患，Mooncake Store 如何在内核元数据层把租户彻底分开？**

- **租户标识校验与 `\0` 分隔**（[`tenant_id.h#L12-L59`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/tenant_id.h#L12-L59)）：`TenantId::IsValid()` 拒绝空字符串、拒绝以保留字符 `'_'`（`kReservedPrefix`）开头以及任何非可打印 ASCII 字符；`MakeScopedKey()` 使用 `'\0'`（`kScopedKeySeparator`）连接 `tenant_id` 与 `user_key`，从根源上消灭普通可见字符分隔符引起的解析歧义。
- **分片命名空间表**（[`namespace_table.h#L42-L106`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/metadata/namespace_table.h#L42-L106) 与 [`namespace.h#L49-L159`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/metadata/namespace.h#L49-L159)）：`NamespaceTable` 在 `std::shared_mutex` 下维护 `TenantId -> std::unique_ptr<Namespace>`，并为开启多租户前的默认租户 `default_` 专门提供无锁 `std::atomic<Namespace*>` 快路径。每个 `Namespace` 独立拥有一套 `route::ObjectRoute` 与 `LeaseEvictionIndex`——于是诸如 `GetReplicaListByRegex`、`RemoveByRegex` 与 `RemoveAll` 仅扫描该租户自家的 `ObjectRoute`，绝不会跨过租户边界。
- **多租户开关门禁**（[`master_service.cpp#L1547-L1557`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/master_service.cpp#L1547-L1557)）：`ResolveTenantIdForWrite` 在 `enable_multi_tenants_=false` 时统一折叠回 `TenantId::Default()`（`"default"`）；开启后则必须通过 `IsTenantRegistered()` 白名单校验，未注册租户直接返回 `TENANT_NOT_REGISTERED`。

#### 2) Mooncake Conductor 全局前缀路由的跨引擎 `cache_salt` 还原

这一段源码回答：**在跨机混部 vLLM 与 SGLang 时，全局路由器如何既读懂引擎上报的哈希事件，又不把不同租户或盐值混到一起？**

- **四元组上下文分区**（[`conductor_service.cpp#L10-L89`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-conductor/src/kvevent/conductor_service.cpp#L10-L89)）：`PrefixCacheTable` 严格以 `ContextKey = (tenant_id, model_name, lora_name, block_size)` 为一级分桶边界，每个上下文绑定唯一的 `HashProfile`，不同租户或模型注册冲突的哈希配置会被直接拒绝。
- **vLLM V1 双格式盐值注入与 SGLang 命名空间种子**（[`hash_strategy.cpp#L50-L72,L928-L1257`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-conductor/src/prefixindex/hash_strategy.cpp#L50-L72)）：
  - 在 `VllmV1HashChain::ComputeBlock` 中，只有 `block_index == 0` 且 `cache_salt` 非空时才传入盐值，且兼容 `vLLM < v0.31` 的裸元组 `(lora_name, cache_salt)` 与 `vLLM >= v0.31` 的标签化元组 `(("cache_salt", salt),)`；
  - 在 `SglangHashChain` 中，当处于存储域（`kSglangStorage`）时通过 `SglangNamespaceSeed("sglang-cache-namespace-v1", extra_key, cache_salt)` 生成初始父摘要；当处于事件／Dynamo 域（`kSglangEvent` / `kSglangDynamo`）时，仅对导出投影摘要叠加 `event_seed`，同时保持内部链式父摘要不偏移。这精确对应了我们在 [04.11](../../04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md) 中看到的 SGLang 内部匹配与事件上报分离设计！

#### 3) LMCache Coordinator：`EventGate` 围栏、双轴账本与非前缀盐值隔离

这一段源码回答：**当推理节点不断扩缩容或重启，LMCache Coordinator 怎样避免共享 L2 池被重复计费、又不让已重启节点的幽灵 L1 数据污染路由？**

- **事件围栏与共享池 `owner=""` 去重**（[`event_gate.py#L149-L243`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/ingest/event_gate.py#L149-L243) 与 [`usage_manager.py#L52-L165`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/views/usage_manager.py#L52-L165)）：
  - `EventGate` 为每个实例维护 `(incarnation, last_seq)` 游标，丢弃旧 incarnation 的迟到批次并检测序列号空洞；当某实例重启（incarnation 升高）或心跳超时被 `drop_instance` 摘除时，广播 `fence_instance(instance_id)`。
  - `CacheUsageManager` 用四元组 `_PlacementId = (tier, key, owner, backend)` 记账：如果上报批次 `batch.shared == True`（如 `8` 个节点挂载同一个 S3 或共享池），`owner` 统一置为 `""`！因此 **`8` 个节点上报同一份共享块只算 `1` 份字节**，且 `fence_instance` 只清理私有 `L1` 放置记录（`self._l1_by_instance`），绝不误删共享 L2 用量。
- **非前缀 Blend 同样锁死在 `BlendNamespace`**：在 `/directory/blend-lookup`（[`directory_api.py#L119-L171`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/http_apis/directory_api.py#L119-L171)）中，滚动哈希检索被强约束在 `BlendNamespace(model_name, cache_salt, world_size, tags)` 内，防止不同沙箱通过 RAG 非前缀片段互相探测。

---

### 4.2 热点配额防挤占：写前硬原子拦截 vs. 异步事件软淘汰

#### 1) Mooncake `TenantQuotaPolicy`：写前原子扣费、Upsert 防双倍与按容缩容

这一段源码回答：**如何在不阻塞高并发读写的条件下做到“写前即拒绝超额租户”，同时在缩容或覆盖写时一字节不错？**

- **64-bit 原子账号与删除互斥**（[`quota.h#L50-L94`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/tenant/quota.h#L50-L94) 与 [`quota.cpp#L89-L231`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota.cpp#L89-L231)）：
  - `TenantQuotaAccount` 将 `kAdmissionClosed`（bit 63）和 `charged_bytes`（bits 0..62）压进同一个缓存行对齐的 `std::atomic<uint64_t> charged_state_`，配合奇数写序锁 `policy_sequence_` 实现无锁 `TryCharge`：先验未关门且 `bytes <= effective_quota_bytes - charged_bytes`，CAS 成功后再次校验 `policy_sequence_` 未发生并发策略修改（否则立刻回滚 `Release(bytes)`）。
  - `BeginWrite()` 与 `DisableTenantPolicyIfEmpty()` 之间通过 `std::memory_order_seq_cst` 相互可见 `writes_in_flight_` 与 `kAdmissionClosed`，保证“要么写请求看见租户已关闭并被拒，要么删租户接口看见在途写并返回 `TENANT_NOT_EMPTY`”。
- **Upsert 覆盖写的 `Carried` 账本**（[`quota_policy.cpp#L58-L256`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota_policy.cpp#L58-L256)）：当一个键被 `Upsert` 替换时，旧对象在后台释放前仍占着物理内存。`OnReplace` 把旧对象费用暂存到键的第二个策略字 `Carried(ctx)`；只有当写锁释放且新对象不再处于 `PROCESSING` 状态时，`OnWriteRelease` 才把 `Carried` 清零并精确多退少补，彻底消除“替换写期间瞬间双倍占用绕过配额”或“重复扣减”Bug。
- **超卖缩放数学模型与后台租户级淘汰**（[`quota.cpp#L28-L85`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota.cpp#L28-L85) 与 [`quota_policy.cpp#L281-L330`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota_policy.cpp#L281-L330)）：
  当集群物理可分配内存 $C_{\text{alloc}}$ 变化触发 `OnCapacityChanged()` 时，若显式申请配额之和 $\sum_i Q_i^{\text{req}} > C_{\text{alloc}}$，Mooncake 用 `__int128` 精度执行 Hamilton 最大余数分配：
  $$Q_i^{\text{base}} = \left\lfloor \frac{C_{\text{alloc}} \cdot Q_i^{\text{req}}}{\sum_j Q_j^{\text{req}}} \right\rfloor, \qquad r_i = (C_{\text{alloc}} \cdot Q_i^{\text{req}}) \bmod \sum_j Q_j^{\text{req}}$$
  按 $r_i$ 降序（同余数按 `tenant_id` 升序）依次补 `1 B`，确保 $\sum_i Q_i^{\text{eff}} = C_{\text{alloc}}$。而后台淘汰线程在每轮循环中无条件调用 `policy_->OnMaintenance()`（[`master_service.cpp#L10685`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/master_service.cpp#L10685)），即便**全局池尚未触及高水位**，只要单个租户使用率超过 `eviction_high_watermark_ratio`，就会单独对它调用 `EvictNamespaceMemory(tenant_id, target_bytes)` 裁剪至 `(watermark - eviction_ratio) * effective_quota_bytes`，且在 `MemoryEviction::Policy::Decide`（[`master_service.cpp#L209-L246`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/master_service.cpp#L209-L246)）中仍尊重 `SoftPin` 保护。

#### 2) LMCache `QuotaManager` + `IsolatedLRU` + `FleetEvictionController`

这一段源码回答：**在去中心化或事件驱动架构里，Coordinator 重启时为什么不能直接用 `limit = 0` 淘汰未知租户，Pin 保护又是怎样避免多副本误删的？**

- **双语义默认配额防止重启误杀**（[`quota_manager.py#L91-L143`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/quota_manager.py#L91-L143)）：节点本地控制器调用 `get_limit_bytes`（未注册盐值返回 `0`）；而 `FleetEvictionController` 调用 `effective_limit_bytes`，开机默认 `_default_limit_bytes = None`（豁免淘汰），防止 Coordinator 重启后外部配额控制器尚未重新下发期间把所有租户缓存误判为零配额清空。待外部控制器同步完各租户 `/quota/{cache_salt}` 后，显式调用 `PUT /quota/config {"default_limit_gb": 0}` 才武装严格白名单。
- **按盐分桶与跨组/跨 Rank 规范化 Pin**（[`isolated_lru.py#L39-L194`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/eviction_policy/isolated_lru.py#L39-L194) 与 [`eviction_controller.py#L136-L424,L557-L574`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/controllers/eviction_controller.py#L136-L424)）：
  - `IsolatedLRUEvictionPolicy` 为每个 `cache_salt` 维护独立 `OrderedDict`（且写入时逆序入队，从而优先淘汰请求尾块、保住前缀头块！），未传 `cache_salt` 直接抛出 `ValueError`，彻底杜绝退化回全局淘汰；
  - `FleetEvictionController.consume` 仅在该键的**最后一个 L2 副本**被删除（`get_key_bytes(Tier.L2, key) == 0`）时才将其从 LRU 移除，防止多副本场景下删掉一份就失去对剩余副本的配额追踪；
  - 对通过 `POST /cache/pins` 锁住的工具等待期或热前缀块，`_pinned_chunk_key` 统一折叠到 `object_group_id=0, kv_rank=rank_0` 粒度上锁，避免多 TP Rank／多对象组只被踢掉其中一片而整块报废。

---

### 4.3 长上下文回源／预取与写回干扰隔离

#### 1) LMCache `PrefetchController` + `skip_l1` + `StoreController`

这一段源码回答：**为什么必须对 L1 上面的在途回源和异步写回分别设置“硬水位预算”，`skip_l1` 又在什么场景下不可或缺？**

- **双优先级与在途字节水位门控**（[`prefetch_controller.py#L617-L639,L1211-L1304`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/prefetch_controller.py#L1211-L1304)）：
  `PrefetchController._drain_submission_queue` 把请求分流进 `_high_priority_queue` 与 `_pending_queue`，`_start_pending_requests` 始终先排空高优队列再看普通队列，每次准入必须同时满足两条数学不等式：
  $$\text{staging\_bytes} + \text{lookup\_bytes} + \text{locked\_bytes} + \text{request\_bytes} \le w_{\text{inflight}} \cdot C_{\text{L1}}$$
  $$C_{\text{L1}} - \text{used\_bytes} - \text{lookup\_bytes} \ge \text{request\_bytes}$$
  其中 `inflight_watermark` 默认 `0.5`。更巧妙的是第 1294 行的**空载防饿死旁路**：如果当前没有任何在途预取（`idle and locked_bytes == 0`），哪怕单次请求很大也会放行，防止一条大请求永久堵死队列；同时在 [`l1_manager/base.py#L1023-L1073`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/l1_manager/base.py#L1023-L1073) 中严格保证 `staging_bytes` 与 `prefetch_locked_bytes` 互斥不重复计数。
- **仅缓冲旁路（`skip_l1`）与写回预算（`StoreController._over_budget`）**：
  - 当回源的是只用一次的长上下文（或 L1 容量远小于 L2），配对使用 `--l2-store-policy skip_l1` 与 `--l2-prefetch-policy skip_l1`（[`prefetch_policy.py#L310-L339`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/prefetch_policy.py#L310-L339)），`plan_l1_retention` 返回全 `False`，数据借道 L1 拷进 GPU 后即刻删除，不挤占热 L1；
  - 反向写出路径 `StoreController._over_budget`（[`store_controller.py#L694-L703`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/store_controller.py#L694-L703)）将异步写回持有的读锁上限卡在 $C_{\text{L1}} \cdot w_{\text{evict}} \cdot (1 - r_{\text{evict}})$，并配 `read_ttl_seconds` 超时兜底，防止慢盘／慢 S3 拖垮 L1 驱逐；
  - Coordinator 侧主动预热 `POST /cache/prefetches`（[`prefetch_manager.py`](https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/controllers/prefetch_manager.py)）则采用无锁 `NO_LOCK` 加载，预热完即可在高压下被驱逐，不会因为调用方失联留下僵尸锁。

#### 2) Mooncake 三道晋升门控 + `PrefetchThrottle`

这一段源码回答：**Mooncake 如何在自动 SSD→DRAM 晋升时防止“一次扫盘洗劫热 DRAM”以及“高压下晋升即驱逐抖动”？**

在 [`master_service.cpp#L10002-L10260`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/master_service.cpp#L10002-L10260) 与 [`master_config.h#L229-L237`](https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/master_config.h#L229-L237) 中：
1. **Count-Min Sketch 频次门控**：以 `\0` 作用域键递增频次草图，未达到 `promotion_admission_threshold`（默认 `2`）直接拒绝，把占比超过 `50%` 的一次性长上下文冷块（Mooncake 论文 `arXiv:2407.00079v5` §4.2 Figure 6）挡在 DRAM 外；
2. **DRAM 高水位门控**：一旦 `segment_pool_.GetMemoryUsage().used_ratio() >= eviction_high_watermark_ratio_`，停止接纳晋升并改记入 `promotion_candidates_`，待后台淘汰降压后再重试；
3. **全局队列上限与心跳节流**：共享 `promotion_queue_limit`（默认 `50,000`）且 `PromotionObjectHeartbeat` 每次只派发 `promotion_max_per_heartbeat`（默认 `1` 个任务），防止同步 SSD 读 + RDMA 写卡死客户端保活心跳；而显式 `exist(..., prefetch_to_memory=true)` 则在客户端经过 16 分片 `PrefetchThrottle`（`ssd_prefetch_dedup_ttl_sec=30s`、`ssd_prefetch_cooldown_sec=5s`）在遇到 `NO_AVAILABLE_HANDLE` 时自动退避让路给淘汰线程。

---

## 5. 工程上怎样选择与验证

### 5.1 两大方案选型对照表

| 维度 | Mooncake Store + Conductor | LMCache Coordinator + MP Server | 适用场景与选型建议 |
| --- | --- | --- | --- |
| **配额拦截时机** | **写前硬拦截**（`OnGrow` 原子 `TryCharge`，超额直接拒写）+ 独立后台水位淘汰 | **写后异步软淘汰**（事件流汇总后由 `FleetEvictionController` 周期淘汰） | 金融／严格多租户 SLO 防超分选 **Mooncake 硬准入**；允许短暂突发且重吞吐低开销选 **LMCache 软配额** |
| **跨引擎盐值路由** | 内置 `Conductor`，同步还原 vLLM V1（含 `>=v0.31` tagged）与 SGLang 哈希 | 提供 `/directory/lookup`、`/directory/blend-lookup`（支持非前缀 RAG） | 混部 vLLM/SGLang 前缀路由选 **Conductor**；重度使用非前缀 CacheBlend 融合选 **LMCache** |
| **重启／失联安全** | `writes_in_flight` + OpLog / HA 主从 + `TenantQuotaPolicyStore` 持久化 | `DurableComponent` 持久化 + `EventGate` incarnation 围栏 + `default=None` 启动豁免 | 注意 LMCache 严禁本地 `/quota` 与 Coordinator `/quota` 混用 |
| **回源干扰隔离** | 频次草图 + DRAM 水位 + 心跳 `1`/次节流 + `PrefetchThrottle` 退避 | `HIGH/NORMAL` 双队列 + `inflight_watermark=0.5` + `skip_l1` + `StoreController` 预算 | 频繁冷扫盘优先开 Mooncake 频次门控或 LMCache `skip_l1` |

### 5.2 上线常见失效条件与排障清单

1. **排障 1：开了 LMCache Coordinator `/quota`，结果某些租户缓存每隔 1 秒莫名清空**
   - **根因**：MP Server 本地配置了 `IsolatedLRU` 并开启了节点本地淘汰循环，本地 `QuotaManager.get_limit_bytes` 返回 `0` 把只在 Coordinator 注册的盐值全删了。
   - **验证与修复**：检查各 MP Server 是否误设了本地配额或 `IsolatedLRU` 冲突，按官方规范把配额全部收口到 Coordinator，确认 `GET /quota/config` 在外部控制器重同步完成后再 `PUT` 设为 `0.0`。
2. **排障 2：共享 S3/CXL L2 用量报表是实际存储容量的 $N$ 倍（$N$ 为实例数）**
   - **根因**：L2 adapter 上报 `CacheEventBatch` 时未设置 `shared=True`，导致 `CacheUsageManager` 以 `owner=instance_id` 分别建了 $N$ 条 `_PlacementId` 账本，或者在其中一个实例重启时被 `fence_instance` 误减。
   - **验证与修复**：核查 `GET /instances/usage` 中共享池是否独立归类在 `shared_modules`（`owner=""`），确保多节点挂载的同一共享池配置了统一容量声明。
3. **排障 3：长上下文并发唤醒导致高优在线 TTFT 毛刺甚至 L1 OOM**
   - **根因**：`prefetch_inflight_watermark` 调得过高（接近 `1.0`），或者大吞吐冷回源未开 `skip_l1` 导致热前缀被批量洗出，亦或单次跨节点传输消息粒度过小（`64 KB` 有效带宽仅 `4 GBps`，参考 `arXiv:2510.09665v2` Table 1）拖长了在途锁持有时间。
   - **验证与修复**：监控 `lmcache_mp.inflight_load_memory_usage_bytes` 与 `lmcache_mp.num_inflight_l2_loads` 指标，将 `prefetch_inflight_watermark` 锚定在 `0.3–0.5`，确保批量粒度 $\ge 16\text{ MB}$ 并对一次性长文开启 `skip_l1`。

> **口径声明**：本节第 3 节与第 6 节的对比实验均为 **CPU 确定性离散仿真**（Python 3.9.6），用于验证命名空间隔离、配额数学缩放及水位状态机逻辑；真实生产集群的端到端 P99 TTFT、RDMA 线速与 NVMe 并发抖动需在目标 GPU+NIC+存储拓扑上实机压测校准。

---

## 6. 代码练习

完整代码模板、参考实现、单元测试与实测记录均归档于 [code/](code/README.md)。

### 练习一：多租户盐值命名空间、Hamilton 按容缩放与隔离淘汰仿真

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `validate_tenant_id`、`compute_salted_prefix_hashes` 与 `allocate_effective_quotas`，并结合多租户噪声邻居工作负载对比全局 LRU、LMCache `IsolatedLRU + QuotaManager`（冷启动豁免 vs. 武装白名单）与 Mooncake `TenantQuotaPolicy` 的隔离效果。
- **输入与约束**：
  1. `validate_tenant_id` 禁止空串、`'_'` 开头及非打印 ASCII（`0x20 <= ord(c) < 0x7f`）；
  2. `compute_salted_prefix_hashes` 在 `vllm_v1` 下仅在 block 0 注入盐值并跳过尾部不足一块的 token，在 `sglang` 下将盐值混入初始种子并包含尾块；
  3. `allocate_effective_quotas` 在总申请不超过 $C_{\text{alloc}}$ 时原样返回，超卖时使用按比例下取整 + Hamilton 最大余数法（同余数按 `tenant_id` 字典序优先）确保 $\sum Q_i^{\text{eff}} = C_{\text{alloc}}$。
- **验收方式**：运行单元测试全部通过，且在 `128 MiB` 池、`tenant_agent`（`48 MiB`）+ `tenant_burst`（`96 MiB`）+ `tenant_unknown`（`16 MiB`）负载下，`tenant_agent` 在隔离模式下保持 `12/12` 块（`100%`）留存。

<details>
<summary>详解与参考答案</summary>

1. **核心思路**：
   - `make_scoped_key` 用 `'\x00'` 隔离租户与键体，杜绝字符串前缀拼接冲突；
   - Hamilton 最大余数法先以整数除法求基准份额 $\lfloor C_{\text{alloc}} \cdot Q_i / S \rfloor$，再按余数降序、`tenant_id` 升序逐字节分发剩余余量，确保零字节浪费且完全确定性；
   - LMCache 模式通过 `QuotaRegistry._default_limit_bytes` 区分 `None`（重启保护豁免）与 `0`（武装严格白名单），Mooncake 模式则在 `OnGrow` 写前硬截断并由 `OnMaintenance` 将超水位租户降回目标比率。
2. **完整参考实现**：见 [code/answers.py](code/answers.py) 与 [code/test_answers.py](code/test_answers.py)。
3. **运行命令与实测结果**（已于 CPU 环境验证，日志见 [unittest.txt](evidence/runs/unittest.txt)、[cli.txt](evidence/runs/cli.txt) 与 [results.json](evidence/runs/cpu/results.json)）：
   ```bash
   python3 -m unittest discover -s wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code -p 'test_*.py' -v
   python3 wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code/answers.py --output-json wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/evidence/runs/cpu/results.json
   ```
   - `Ran 11 tests in 0.001s — OK`（常规与 `python3 -O` 均通过）；
   - `hamilton_scaling`：`100 MiB` 分配给 `70/40/30 MiB` 得到 `52,428,800` / `29,959,314` / `22,469,486 B`，总和精确等于 `104,857,600 B`；
   - `exercise_1_pool_isolation`：全局 LRU 中 `tenant_agent` 仅剩 `4` 块（损失 `8` 块）；LMCache 武装模式与 Mooncake 均保住 `tenant_agent` 全部 `12` 块（`48 MiB`）且清空 `tenant_unknown`。
4. **常见错误**：
   - 把 `default_limit_bytes=None` 当成 `0` 导致 Coordinator 刚启动就把全集群缓存误删；
   - 忽略最大余数排序时的 `tenant_id` 确定性平局规则，导致跨副本重算有效配额结果不一致。

</details>

### 练习二：长上下文 L2→L1 回源水位门控、优先级插队与 Mooncake 晋升门控仿真

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `can_admit_prefetch`，并在 `L1 = 512 MiB`、`hot_l1 = 160 MiB`、`inflight_watermark = 0.5`、`online_write = 96 MiB/tick` 的混合负载下，对比无隔离 FIFO 与 LMCache 门控隔离，以及验证 Mooncake 三道晋升门控。
- **输入与约束**：
  1. `can_admit_prefetch` 接收 `PrefetchAdmissionState` 与 `request_bytes`，依次校验物理剩余容量 `cap - used - lookup >= request`、空载防饿死旁路（`idle and prefetch_locked_bytes == 0`）以及在途水位 `staging + lookup + locked + request <= inflight_watermark * cap`；
  2. `lmcache_gated` 模式需优先排空 `HIGH` 队列并在 `skip_l1=True` 时于拷贝完成后立刻释放 L1 占用；
  3. `evaluate_mooncake_promotion_gates` 依次检查频次草图 `freq >= 2`、DRAM 水位 `< 0.85`、在途队列上限及单次心跳拉取配额。
- **验收方式**：`lmcache_gated` 实现 `0` 热 L1 驱逐、`0` 在线写拒绝，且高优请求最大延迟严格小于 `unbounded_fifo`（`1 tick` vs. `7 ticks`）。

<details>
<summary>详解与参考答案</summary>

1. **核心思路**：
   - **为什么双不等式缺一不可**：仅检查 `free >= request` 会让突发回源吃干整个物理空闲区并驱逐热缓存；仅检查 `inflight_watermark` 而忽略 `free` 则可能在普通写入占满 L1 时超分 OOM。两者叠加上空载旁路，才构成工程可用闭环。
   - **为什么 `skip_l1` 是长上下文救命稻草**：`224 MiB` 的一次性冷分析哪怕被放进 L1，如果不启用 `skip_l1` 也会把 `160 MiB` 热模板顶出内存；用完即删则只借用暂存窗口不留脏尾。
2. **完整参考实现与实测结果**：见 [code/answers.py](code/answers.py) 中 `can_admit_prefetch`、`simulate_l1_backfill_isolation` 与 `evaluate_mooncake_promotion_gates`。实测输出（[results.json](evidence/runs/cpu/results.json)）：
   - `unbounded_fifo`：`hot_l1_evicted_bytes = 167,772,160 B (160 MiB)`，`write_rejections = 6`，`high_priority_max_latency = 7` ticks；
   - `lmcache_gated`：`hot_l1_evicted_bytes = 0`，`write_rejections = 0`，`high_priority_max_latency = 1` tick；
   - Mooncake 门控在 `dram_used_ratio=0.72` 时拦截 `cold_scan_0`（`freq=1`）并放行 `hot_sys_0/1`，在 `dram_used_ratio=0.90` 时于水位门拦截全部晋升。
3. **常见错误**：
   - 把 `staging_bytes` 和 `prefetch_locked_bytes` 当成同一块或遗漏 `lookup_bytes`，导致并发准入时瞬间超订 L1；
   - 在硬件验证时忘记 `skip_l1` 需同时配置 `--l2-store-policy skip_l1` 与 `--l2-prefetch-policy skip_l1`（否则写回仍会滞留 L1 触发警告）。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么单机已经加了 `cache_salt`，扩展到分布式 KV 池和全局路由器后还是会出隔离或性能事故？ | 跨节点引入了三个新断层：① **路由与 KV 事件旁路**——若全局路由器（如 Conductor）不按各引擎一致配方重算 `cache_salt` 哈希或未按 `tenant_id` 分区，不同租户会在路由与非前缀 Blend 索引处发生信息泄露或错配；② **共享池跨机挤占**——单租户把大批量写入分散到多台实例，若没有全集群按盐配额和分桶 LRU，就会打穿邻租户的热前缀；③ **回源内存与带宽争抢**——长上下文并发预取会用 staging/读锁钉死全机 L1 并淹没在线请求。 |
| **实现分析** | Mooncake Store 的 `TenantQuotaPolicy` 在做 `Upsert` 覆盖写和删除租户时，怎样避免原子计数竞态与错账？ | ① **删租户互斥**：`TenantQuotaAccount` 在 `BeginWrite` 与 `DisableTenantPolicyIfEmpty` 中用 `std::memory_order_seq_cst` 相互检查 `writes_in_flight_` 与 `charged_state_` 第 63 位 `kAdmissionClosed`，同时由 `TryCharge` 配合 `policy_sequence_` seqlock 在策略更新期间原子回滚；② **Upsert 防漏记**：旧对象被替换后直到后台真正淘汰前仍占着物理内存，`OnReplace` 将旧费用记入 `Carried(ctx)`，直到写锁释放且新副本脱离 `PROCESSING` 后才在 `OnWriteRelease` 统一清零并结算差额。 |
| **方案选择** | LMCache Coordinator 的 `QuotaManager` 为什么默认把未知租户限额设为 `None`（豁免）而不是 `0`？与 Mooncake 的写前拒写策略相比各自如何取舍？ | ① Coordinator 的配额表重启后需等待外部配额控制面重新同步，如果默认设为 `0`，重启窗口内的一轮后台扫描就会把全集群所有已有租户的合法缓存当成未注册全数清零；因此先用 `None` 豁免，待同步完成由外部显式 `PUT /quota/config {"default_limit_gb": 0}` 才开启白名单清退；② Mooncake `OnGrow` 写前硬截断零超分、适合强隔离 SLA，LMCache 写后异步周期按盐淘汰、写入路径零同步 RPC 阻塞、适合高吞吐弹性缓冲，但要求严禁混用节点本地与 Coordinator 两套 `/quota` API。 |
| **排障验证** | 线上发现 S3/共享 KV 池监控用量暴涨成真实物理大小的 8 倍，且早高峰高频出现长上下文回源把在线短请求堵死，你按什么顺序排查定位？ | ① 先查 `GET /instances/usage` 与上报配置，核实共享 L2 池批次是否设置了 `shared=True`（让 `CacheUsageManager` 用 `owner=""` 合并计账，避免 8 个实例各自累加）；② 查 `lmcache_mp.inflight_load_memory_usage_bytes` 与 `PrefetchController` 状态，确认 `prefetch_inflight_watermark`（建议 `0.3–0.5`）是否设得过高、是否启用了 `HIGH/NORMAL` 优先级以及一次性长上下文是否打开 `skip_l1`；③ 若底层走了 Mooncake 晋升，核查 `promotion_admission_threshold` 与 `eviction_high_watermark_ratio` 指标，防止一次扫盘反复晋升并驱逐造成抖动。 |

---

## 8. 适用范围与延伸

- **教学简化与验证边界**：本节两道练习在 CPU 上以确定性离散时钟仿真与 SHA-256 哈希链验证命名空间正交性、Hamilton 按容缩放算法、双层配额隔离与水位门控状态机；未在本机直接编译运行 Mooncake C++ Master 二进制或连接真实多机 RDMA NIC（`TransferEngine`）与 S3 集群。真实部署时，仍需在目标 GPU+RDMA 集群上结合真实工作负载实测 P99 TTFT、NIC 拥塞与磁盘读写并发尾延迟。
- **常见误区小结**：① 在 LMCache 中同时启用 MP Server 本地 `/quota` 与 Coordinator `/quota`；② 对未设置 `shared=True` 的共享存储池按实例累加用量；③ 误以为异步回源不占 GPU 显存就可以无限并发，忽视 L1 staging 锁死与热前缀洗出。
- **延伸阅读**：
  - 前置核心机制：[04.11 Agent 沙箱与 Tool-Use 隔离](../../04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/README.md) · [12.04 多机推理 KV 路由](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) · [13.02 分布式 KV Cache 池](../02-distributed-kv-cache-pool/README.md)
  - 同章后续关联：第 13 章核心主干与存储池编排至此形成完整闭环，可进一步结合 [第 14 章：多模态与长视频 VLM 系统](../../14-multimodal-and-vlm-systems/README.md) 探索视觉编码缓存（`EncoderCacheManager`）与跨机媒体存储协同。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
