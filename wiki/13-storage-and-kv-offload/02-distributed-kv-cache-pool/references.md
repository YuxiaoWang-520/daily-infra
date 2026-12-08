# 参考资料与证据

主题：分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？

检索时间：`2026-12-08T11:01:26+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 跨节点传输小消息会导致带宽塌陷：`64 KB` 仅 `4 GBps`、`256 KB` `13 GBps`、`1 MB` `30 GBps`，需 `16 MB` 才能吃满 `49 GBps`（`8×400 Gbps` NIC）；因此分布式 KV 池仍依赖大 Chunk 聚合与单边批量 RDMA | `arXiv:2510.09665v2` §3.1.1 Table 1；`LMCache` (`7e3161c9`) `lmcache/v1/distributed/transfer_channel/impl/mooncake_te_impl.py` L311–378 | [paper-notes.md](evidence/paper-notes.md)；[mooncake_te_impl.py-excerpt.txt](evidence/upstream/LMCache/mooncake_te_impl.py-excerpt.txt) | Table 1 基于 UCCL 8×400 Gbps 测试；实际吞吐受 Chunk 大小与批次并发数影响 |
| S2 | LMCache P2P 由 `P2PController` 通过 Coordinator `/instances` 发现对端，将本地 DRAM L1 注册至 `TransferChannel`；读路径由 `P2PL2Adapter` 发起两阶段 gRPC 查锁（`p2p_lookup_and_lock` + `p2p_query_lookup_results`）并用 `MooncakeTeTransferChannelClient` 单边拉取 | `LMCache` (`7e3161c9`) `lmcache/v1/multiprocess/modules/p2p_controller.py` L171–268、L312–360、L568–610；`lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py` L468–542、L1215–1285 | [p2p_controller.py-excerpt.txt](evidence/upstream/LMCache/p2p_controller.py-excerpt.txt)；[p2p_l2_adapter.py-excerpt.txt](evidence/upstream/LMCache/p2p_l2_adapter.py-excerpt.txt) | 仅对 `MemoryTags(DRAM, LOCAL)` 注册内存生效；`p2p_lookup_and_lock` 在服务端采用 `"full"` 策略锁住全部驻留键 |
| S3 | 并发读防驱逐与内存隔离：`PeerL2AdapterBase` 在客户端以 `started_at + ttl - min(margin, ttl/10)` 保守扣减锁过期余量；当远端 DMA 超时或返回 `-2`（undrained）时，`P2PL2Adapter._quarantine_objects` 永久 `pin()` 目标缓冲防止 L1 分配器复用引发内存踩踏 | `LMCache` (`7e3161c9`) `lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py` L965–1005、L1188–1285；`Mooncake` (`a2d8a51e`) `mooncake-store/include/lease.h` L14–55 | [p2p_l2_adapter.py-excerpt.txt](evidence/upstream/LMCache/p2p_l2_adapter.py-excerpt.txt)；[lease.h-excerpt.txt](evidence/upstream/Mooncake/lease.h-excerpt.txt) | Mooncake `Lease::GrantReadLease` 使用原子 CAS 单调最大值延长截止时间，默认 `DEFAULT_DEFAULT_KV_LEASE_TTL = 10000 ms` |
| S4 | 跨节点多源查重与内存溢出：`DefaultPrefetchPolicy.plan_load` 先 L1 后 L2 按下标依次扣减 `remaining = remaining - local`，保证同一 Chunk 至多由一个源拉取；`P2PStorePolicy` 在本地 DRAM L1 达到 `write_l1_usage_threshold`（默认 `0.7`）后将新块轮询 `p2p_reserve_write` → RDMA Write → `p2p_finish_write` 到对端并删去本地副本 | `LMCache` (`7e3161c9`) `lmcache/v1/distributed/storage_controllers/prefetch_policy.py` L68–95、L197–283；`lmcache/v1/distributed/storage_controllers/p2p_store_policy.py` L38–117；`p2p_controller.py` L470–518；`p2p_l2_adapter.py` L1113–1160、L1398–1499 | [prefetch_policy.py-excerpt.txt](evidence/upstream/LMCache/prefetch_policy.py-excerpt.txt)；[p2p_store_policy.py-excerpt.txt](evidence/upstream/LMCache/p2p_store_policy.py-excerpt.txt) | `P2PStorePolicy` 仅在 `write_enabled=True` 且本地 DRAM 达到阈值时跨机卸载；未设全局副本数上限 |
| S5 | Mooncake Store 中心池化路径：写入经 `PutStart` 调用 `FreeRatioFirstAllocationStrategy`（按可用容量比例降序择优分配并排除已有 Segment）；读取经 `ReadReplicaList` 授予读租约并汇报访问；客户端 `SelectBestReplica` 按 `local MEMORY > local NOF_SSD > remote MEMORY > ...` 选源，开启 `MC_STORE_REPLICA_SCORING=1` 或 HCA 亲和时 `PickBestRemoteMemory` 优先 HCA 亲和并偏爱 `rdma` (`0.0`) 胜过 `tcp` (`1.0`) | `Mooncake` (`a2d8a51e`) `mooncake-store/include/allocation_strategy.h` L738–785；`mooncake-store/src/master_service.cpp` L4749–4832；`mooncake-store/include/replica_selection.h` L71–195 | [allocation_strategy.h-excerpt.txt](evidence/upstream/Mooncake/allocation_strategy.h-excerpt.txt)；[master_service.cpp-excerpt.txt](evidence/upstream/Mooncake/master_service.cpp-excerpt.txt)；[replica_selection.h-excerpt.txt](evidence/upstream/Mooncake/replica_selection.h-excerpt.txt) | 亦可通过 `MooncakeStoreL2AdapterConfig` 接 `LMCache` 作为共享远端 L2 后端（RDMA 模式强制预注册 L1 内存） |
| S6 | 热点偏斜与动态复制／前缀均衡调度：真实 1 小时 23,608-req trace 中超 50% 块仅读一次而极少数热点被访问上万次；Mooncake `DynamicReplicationController` 用时间窗 `AdmissionMinHits = ceil(admission_qps_threshold * heat_window_seconds)` 识别热点，经 `SelectPlan` 挑选跨主机低利用率（`< kTargetHighWatermark`）节点配合 `version_epoch` 租约异步追加副本；Conductor Algorithm 1 比较传输、排队与 `kvcache_balancing_threshold` 下的本地重算 | `arXiv:2407.00079v5` §4.2 Figure 6、§6.2 Algorithm 1；`Mooncake` (`a2d8a51e`) `mooncake-store/src/dynamic_replication_controller.cpp` L51–168、L286–431；`mooncake-store/src/master_service.cpp` L8975–9108 | [paper-notes.md](evidence/paper-notes.md)；[dynamic_replication_controller.cpp-excerpt.txt](evidence/upstream/Mooncake/dynamic_replication_controller.cpp-excerpt.txt)；[master_service.cpp-excerpt.txt](evidence/upstream/Mooncake/master_service.cpp-excerpt.txt) | `DynamicReplicationController` 默认 `mode = "off"`（可选 `"observe"` / `"enforce"`），默认 `max_memory_replicas = 2` |
| S7 | 术语边界区分：Mooncake 仓库中的 `mooncake-p2p-store`（基于 etcd 的 Go BitTorrent 式分发工具）面向 Checkpoint 与模型权重分发；而跨请求复用 KV Cache 的全局内存/SSD 池化由 `mooncake-store`（C++ Master/Client + TransferEngine）承担 | `Mooncake` (`a2d8a51e`) `docs/source/design/p2p-store.md` L1–10；`mooncake-store/` | [SOURCE_METADATA.json](evidence/upstream/Mooncake/SOURCE_METADATA.json) | 两组件共用 `TransferEngine`，但语义与生命周期完全不同 |

## 源码记录

### 1. kvcache-ai/Mooncake
- **官方仓库与远端 URL**：`https://github.com/kvcache-ai/Mooncake.git`
- **获取时间及 UTC offset**：`2026-12-08T11:01:26+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/Mooncake pull --ff-only`（成功更新至最新提交）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`a2d8a51ebe3bbbd1cf405439054830a8097e6182`
- **稳定版本／tag 与默认分支的关系**：`main` 为当前默认主干分支（最新提交 `[Bugfix][TENT] Configure MemFabric host RDMA NIC URL (#6072)`），与 2025 年初发表的 `FAST25-release` 分支相比，`main` 已演进出完整的 `DynamicReplicationController`、`SelectBestReplica` HCA 亲和/远端评分以及 `Lease` 单调最大 TTL 保护机制。
- **相关文件、函数、配置与实际执行路径**：
  - `mooncake-store/include/master_config.h`：`default_kv_lease_ttl`、`dynamic_replication_mode = "off"`、`dynamic_replication_heat_window_seconds = 10`、`dynamic_replication_admission_qps_threshold = 0.8`、`dynamic_replication_max_memory_replicas = 2`
  - `mooncake-store/include/types.h`：`DEFAULT_DEFAULT_KV_LEASE_TTL = 10000`
  - `mooncake-store/include/lease.h`：`Lease::GrantReadLease`
  - `mooncake-store/include/allocation_strategy.h`：`FreeRatioFirstAllocationStrategy`、`RankedAllocationStrategy::AllocateRanked`
  - `mooncake-store/include/replica_selection.h`：`SelectBestReplica`、`PickBestRemoteMemory`、`BuiltinRemoteReplicaScore`
  - `mooncake-store/src/dynamic_replication_controller.cpp`：`DynamicReplicationController::ObserveAccess`、`AdmissionMinHits`、`SelectPlan`、`StableScore`
  - `mooncake-store/src/master_service.cpp`：`MasterService::ReadReplicaList`、`SubmitReplicaActionProposalLocked`、`SubmitDynamicReplicaCopyTask`
- **固定 commit 的源码永久链接**：
  - <https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/lease.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/allocation_strategy.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/include/replica_selection.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/dynamic_replication_controller.cpp>
  - <https://github.com/kvcache-ai/Mooncake/blob/a2d8a51ebe3bbbd1cf405439054830a8097e6182/mooncake-store/src/master_service.cpp>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/Mooncake/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/Mooncake/LICENSE-APACHE)。

### 2. LMCache/LMCache
- **官方仓库与远端 URL**：`https://github.com/LMCache/LMCache.git`
- **获取时间及 UTC offset**：`2026-12-08T11:01:26+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/LMCache pull --ff-only`（成功更新至最新提交）
- **核验的默认分支**：`dev`
- **完整 commit SHA**：`7e3161c9c9e12d6546576188b1fb8c95447d3d0d`
- **稳定版本／tag 与默认分支的关系**：基于 `v0.6.0rc1` 之上 4 个提交（`v0.6.0rc1-4-g7e3161c`，最新提交 `[MP] Release the GIL while preopening CUDA IPC mappings (#7254)`）；`arXiv:2510.09665v2` 论文第 7 节描述了中心化 Controller API 设计，而当前 `dev` 上的 `v1/distributed` 与 `multiprocess` 模块已提供直接点对点的 `P2PController`、`P2PL2Adapter` 与 `P2PStorePolicy`，并新增了对接 `MooncakeStore` 的 `MooncakeStoreL2AdapterConfig`。
- **相关文件、函数、配置与实际执行路径**：
  - `lmcache/v1/multiprocess/modules/p2p_controller.py`：`P2PController`（`_start_orchestration`、`p2p_lookup_and_lock`、`p2p_finish_write`、`_build_addresses`）
  - `lmcache/v1/distributed/p2p.py`：`P2PClient`
  - `lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py`：`PeerL2AdapterBase`、`P2PL2AdapterConfig`、`P2PL2Adapter`（`_quarantine_objects`、`submit_load_task`、`submit_store_task`）
  - `lmcache/v1/distributed/storage_controllers/p2p_store_policy.py`：`P2PStorePolicy`
  - `lmcache/v1/distributed/storage_controllers/prefetch_policy.py`：`DefaultPrefetchPolicy.plan_load`、`_plan_tier`
  - `lmcache/v1/distributed/transfer_channel/impl/mooncake_te_impl.py`：`MooncakeTeTransferChannelClient._submit_transfer`
  - `lmcache/v1/distributed/l2_adapters/mooncake_store_l2_adapter.py`：`MooncakeStoreL2AdapterConfig`、`_create_mooncake_store_l2_adapter`
- **固定 commit 的源码永久链接**：
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/multiprocess/modules/p2p_controller.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/p2p.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/storage_controllers/p2p_store_policy.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/storage_controllers/prefetch_policy.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/transfer_channel/impl/mooncake_te_impl.py>
  - <https://github.com/LMCache/LMCache/blob/7e3161c9c9e12d6546576188b1fb8c95447d3d0d/lmcache/v1/distributed/l2_adapters/mooncake_store_l2_adapter.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/LMCache/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/LMCache/LICENSE)。

## 论文记录与阅读笔记

1. **Mooncake 论文**
   - 题名：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*（Ruoyu Qin 等，v5 更新于 `2026-10-08`，USENIX FAST '25 会议版）
   - arXiv ID：`arXiv:2407.00079v5 [cs.DC]`，<https://arxiv.org/abs/2407.00079>
   - 重点章节：§§1、3、4.2（Figure 6）、6.1–6.2（Algorithm 1）、7、8.1
2. **LMCache 技术报告**
   - 题名：*LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*（Yuhan Liu 等，v2 发布于 `2025-12-05`）
   - arXiv ID：`arXiv:2510.09665v2 [cs.LG]`，<https://arxiv.org/abs/2510.09665>
   - 重点章节：§3.1.1（Table 1）、§7（Table 3）
- 详细对照笔记见 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
