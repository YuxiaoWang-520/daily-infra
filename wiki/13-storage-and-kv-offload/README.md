---
chapter: "13-storage-and-kv-offload"
title: "第 13 章：AI 存储系统与分级 KV Offload"
status: completed
published_sections: 5
planned_sections: 0
---

# 第 13 章：AI 存储系统与分级 KV Offload

> 上一章：[第 12 章：大规模集群调度、故障自愈与可靠性](../12-cluster-reliability-and-scheduling/README.md) ｜ [返回全书总目录](../index.md)

## 本章核心问题

大模型训练与长上下文推理不仅受算力和网络约束，越来越多场景的吞吐、首字延迟（TTFT）与恢复时间直接卡在**存储系统与分级缓存**上：

- 在线多轮问答、RAG 与 Agent 工作流中，历史 KV Cache 工作集迅速膨胀到 TB 级，远超单机 `80–141 GB` GPU HBM；把 KV 卸载到 Host DRAM、CXL、本地 NVMe 或分布式缓存池时，如果传输粒度过小、没有算传流水掩盖，或者前缀驱逐把“头块”先踢掉，卸载反而比重新算一遍更慢；
- 分布式推理集群里，跨节点的 KV 池化（如 Mooncake Store 与 LMCache P2P）必须在网卡拥塞、热点副本复制、异步预取与前缀路由之间取得平衡；
- 大规模训练侧，千万级样本小文件元数据风暴、本地 NVMe 缓存命中与并行文件系统（Lustre／CPFS／3FS／对象存储）上的 Checkpoint 并发写入尾延迟，同样决定着集群有效训练时间（ETTR）。

本章承接第 4 章推理缓存调度与第 7 章训练数据流水线，沿着**“单机分级 KV 卸载（HBM → DRAM／NVMe／GDS）→ 分布式 KV Cache 池与跨机传输 → 大规模训练数据分布式缓存 → Checkpoint 并行文件系统 I/O 建模”**展开完整 AI 存储体系。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["13.01 分级 KV Cache 卸载<br/>HBM/DRAM/NVMe/GDS 与拐点"] --> S2["13.02 分布式 KV Cache 池<br/>Mooncake Store / LMCache P2P"]
  S2 --> S3["13.03 训练数据集分布式缓存<br/>元数据、预热与共享读"]
  S3 --> S4["13.04 Checkpoint 并行存储 I/O<br/>条带对齐与写放大建模"]
  S4 --> S5["13.05 分布式 KV 池与 Agentic 沙箱编排<br/>盐值命名空间、配额隔离与回源门控"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `13.01` | 已发布 | [分级 KV Cache 卸载：GPU HBM 装不下长上下文时，怎样跨 Host DRAM、NVMe 与 GDS 分层存储，带宽拐点和重算边界在哪里？](01-tiered-kv-cache-offloading/README.md) | 存储金字塔、`2LTD` 分块聚散、滚动前缀哈希、L1/L2 前缀保序 LRU、GDS/`O_DIRECT`、懒卸载与重算拐点 $N^*$ | `04.01`—`04.03`、`04.06`、`04.08` |
| `13.02` | 已发布 | [分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？](02-distributed-kv-cache-pool/README.md) | 分布式 KV 池、RDMA `TransferEngine`、读租约隔离、热点动态复制与 `Algorithm 1` 前缀路由 | `13.01`、`04.08`、`09.02`、`12.04` |
| `13.03` | 已发布 | [大规模训练数据集分布式缓存：千万级小文件元数据、本地 NVMe 缓存与多机共享读怎样消除 I/O 抖动？](03-training-dataset-distributed-cache/README.md) | `.mds` 打包与 `Spanner`、OS Page Cache 颠簸、`py1s` 规范节点亲和、`singleflight`、JuiceFS `BCAST` 元数据失效、CoorDL／Quiver | `07.01`、`07.02`、`13.01` |
| `13.04` | 已发布 | [大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？](04-checkpoint-parallel-storage-io/README.md) | Lustre/CPFS 条带与 LDLM 锁对齐、`untyped_storage` 切片克隆、DeepSeek 3FS USRBIO + CRAQ、S3 Multipart 与哈希前缀、Worst-Fit 去重与极值尾延迟 | `06.03`、`06.04`、`12.03`、`13.01` |
| `13.05` | 已发布 | [分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？](05-distributed-kv-agent-sandbox-orchestration/README.md) | Mooncake `TenantId`／Conductor `cache_salt`、`TenantQuotaPolicy` 原子扣费与 Hamilton 缩容、LMCache `EventGate`／双轴账本／`IsolatedLRU`、`PrefetchController` 水位门控与 `skip_l1` | `04.11`、`12.04`、`13.02` |

## 本章核心机制与工程取舍对照

| 存储层级／机制 | 解决的核心瓶颈 | 成立前提 | 代价与失效边界 | 对应小节 |
| --- | --- | --- | --- | --- |
| **Pinned Host DRAM + `2LTD` 大块卸载** | 突破单卡 HBM 容量上限并消除 `16-token` 散页造成的 PCIe 带宽塌陷 | 锁页内存容量充足、PCIe 通道未跨 NUMA 降速、连续 Chunk（如 `256` tokens）聚散 | 锁页内存不可换出易挤占宿主机 RAM；左端滑动截断会摧毁前缀哈希链 | `13.01` |
| **NVMe `O_DIRECT`／GPUDirect Storage (GDS)** | 以 TB 级低成本介质保留长上下文冷／温 KV | 设备逻辑块与缓冲地址对齐；GDS 需 GPU 与 NVMe 同 Root Complex／PCIe P2P | 低速盘／短序列下加载可能慢于重算，须结合 `KVLoadPolicy` 与层间流水线 | `13.01` |
| **驱逐感知懒卸载（`EvictionAwarePolicy`）** | 消除“刚算完就在 GPU 原地复用”造成的无效 D2H 写放大 | 能观测引擎空闲页队列消耗速度并及时在危险深度内完成 Pin 与拷贝 | 突发流量暴涨且 `max_drain_per_step` 偏小时出现 `dropped_evicted` 丢块 | `13.01` |
| **Mooncake Store（中心 Master + `Lease` + 动态复制）** | 大规模集群全局内存/SSD 池化，消解热点单源扇出拥塞与跨主机失衡 | 内存预先注册至 RDMA `TransferEngine`；热点开启 `dynamic_replication_mode="enforce"` | 中心 Master 元数据依赖 HA 主从；跨 NUMA 选卡需显式开启 `MC_STORE_REPLICA_SCORING=1` | `13.02` |
| **LMCache P2P（`P2PController` + `P2PStorePolicy`）** | 无中心目录即插即用共享多实例 DRAM L1，超水位向邻机借用空间 | Coordinator `/instances` 发现与同节点唯一本地 DRAM L1 预注册 | 广播查锁随实例数 $O(N)$ 膨胀；超时未排干 DMA 触发 `quarantine` 永久扣减 L1 | `13.02` |
| **MosaicML `.mds` 分片 + `py1s` 规范节点洗牌** | 消除千万级小文件元数据风暴（`512×`+ RPC 降幅）与全局随机读引起的 NVMe 颠簸 | 离线打包 `64 MiB` 分片 + `index.json`；物理节点数可良好匹配 `num_canonical_nodes` | 跨规范节点边界有轻微分布偏置；弹性扩缩容改变节点数后跨边界分片会被重复拉取 | `13.03` |
| **JuiceFS 本地 NVMe + `singleflight` + Redis `BCAST`** | 无需改写 POSIX 路径即可合并同节点并发回源、防双份 Page Cache 污染并实时失效元数据 | 启用 `--open-cache` 配合 Redis RESP3 `BCAST` 订阅失效；`--cache-eviction=none` 抑制颠簸 | 纯 TTL 无 `BCAST` 会在文件变更后读到陈旧属性；开源社区版无跨节点共享 NVMe 缓存池 | `13.03` |
| **CoorDL `Partitioned MinIO` / Quiver 可替代双缓冲** | 在单机缓存装不下全集时池化跨节点容量或靠 `10×` 预查避免极小缓存颠簸 | 集群机间网络显著快于远端冷盘（CoorDL），或作业允许 epoch 内样本顺序动态调整（Quiver） | Quiver 可替代命中不适合要求严格确定性样本序的断点续训流水线 | `13.03` |
| **Lustre／CPFS 私有分桶 + 条带对齐 + 原子提交** | 消除多 Rank 写共享文件 LDLM 范围锁乒乓与上千小文件 MDS 元数据风暴 | `single_file_per_rank=True` + 私有文件 `stripe_count=1`，`fsync` 后 `rename(.metadata.tmp, .metadata)` | 关闭 `sync_files` 易丢脏页；`thread_count > 1` 需配独立 `DefaultStager` 防止 D2H 退化为串行 | `13.04` |
| **DeepSeek 3FS USRBIO + CRAQ + S3 Multipart 哈希前缀** | 绕过 FUSE 自旋锁达到单节点 `>10 GiB/s` 刷盘，或利用多前缀分片上传安全落入低成本对象存储 | 3FS 需 RDMA Fat-Tree + `hf3fs_iov/ior` 零拷贝环；S3 须满足 `5 MiB`—`5 GiB`、$\le 10{,}000$ 片与前缀哈希 | S3 突发未预热前缀易触发 `503 Slow Down`；万卡全局屏障需 Worst-Fit 去重与树形收集控制极值尾延迟 | `13.04` |
| **Mooncake 多租户命名空间 + `TenantQuotaPolicy`** | 在跨机共享 RDMA 池与 Conductor 路由器中阻断盐值碰撞并做到写前零超分 | 开启 `enable_multi_tenants` 并按 `ContextKey` 同步 vLLM／SGLang 盐值链；配额超卖用 Hamilton 缩放 | `OnGrow` 写前硬拒在高突发时直接拦截写入；未达频次阈值（`>=2`）的冷扫盘不晋升 DRAM | `13.05` |
| **LMCache Coordinator `EventGate` + `PrefetchController` 隔离** | 避免共享 L2 重复计费与重启误杀，同时防止长上下文回源锁死 L1 与饿死在线请求 | L2 adapter 共享池正确设置 `shared=True`（`owner=""`）；严格禁止混用本地与 Coordinator `/quota` | 写后异步周期按盐淘汰存在短窗突发余量；回源开启 `skip_l1` 不留存 L1 复用副本 | `13.05` |

## 本章闭环总结

第 13 章从**推理侧本地存储金字塔**（`13.01`）与**跨机 RDMA KV 池化**（`13.02`）出发，进一步覆盖了**训练输入侧千万级小文件打包与防颠簸缓存**（`13.03`）、**Checkpoint 持久化与集群尾延迟治理**（`13.04`），最终在**跨机多租户分布式 KV 池与 Agentic 沙箱全局编排**（`13.05`）形成完整闭环：一条贯穿推理与训练全栈的铁律是——存储系统性能崩塌很少源于盘面带宽本身不够，而几乎总是源于**小粒度 RPC 风暴、缓存淘汰颠簸、未对齐并发锁冲突、多租户共享池挤占与无界回源争抢**。把 I/O 粒度聚合成百 MB/Chunk 级别、用盐值命名空间与配额账本隔离写域与容限、并以在途水位门控与异步暂存流水线约束回源和刷盘尾延迟，才能把存储底座真正转化为可预期的算力吞吐。

## 跨章衔接

- **前置准备**：建议先阅读 [第 4 章：大模型推理引擎与服务调度](../04-inference-serving/README.md)（重点 `04.03`、`04.06`、`04.08`）、[第 6 章：`06.04` 异步 Checkpoint](../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 与 [第 7 章：`07.01` DataLoader 输入流水线](../07-training-data-and-optimization/01-dataloader-input-pipeline/README.md)。
- **后续延伸**：分布式多机 KV 路由与推理集群成本建模可结合 [第 12 章：`12.04` 多机推理路由、扩缩容与成本建模](../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) 阅读。
