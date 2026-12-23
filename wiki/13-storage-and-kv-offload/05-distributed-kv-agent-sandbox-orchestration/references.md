# 参考资料与证据

主题：分布式 KV 池与 Agentic 沙箱全局编排（跨机 RDMA 缓存池与多租户盐值命名空间协同调度、热点配额与长上下文回源隔离）。检索时间：`2026-12-23T11:10:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Mooncake Store 通过 `TenantId`（禁止空串与 `_` 开头、以 `'\0'` 分隔 `MakeScopedKey`）与 `NamespaceTable`（`std::shared_mutex` + `default_` 无锁原子路径）为每个租户建立独立 `ObjectRoute` 与 `LeaseEvictionIndex` | `Mooncake@801c6971`：`mooncake-store/include/tenant_id.h#L12-L85`、`metadata/namespace_table.h#L42-L106`、`metadata/namespace.h#L49-L159`、`src/master_service.cpp#L1547-L1557` | [tenant_id.h](evidence/upstream/Mooncake/tenant_id.h)、[namespace_table.h](evidence/upstream/Mooncake/namespace_table.h)、[namespace.h](evidence/upstream/Mooncake/namespace.h) | 多租户校验在 `enable_multi_tenants=true` 时激活；未开启时一律归一化到 `default` |
| S2 | Mooncake Conductor 全局前缀索引按 `ContextKey=(tenant_id, model_name, lora_name, block_size)` 分区，在 `VllmV1HashChain`（支持 vLLM `< v0.31` 非标签与 `>= v0.31` 标签化 `("cache_salt", salt)`，仅 Block 0 注入）与 `SglangHashChain`（`sglang-cache-namespace-v1` / `sglang-kv-event-namespace-v1`）下还原各引擎的盐值隔离哈希链 | `Mooncake@801c6971`：`mooncake-conductor/src/kvevent/conductor_service.cpp#L10-L89`、`mooncake-conductor/src/prefixindex/hash_strategy.cpp#L50-L72,L928-L1257` | [conductor_service.cpp](evidence/upstream/Mooncake/conductor_service.cpp)、[conductor_hash_strategy.cpp-excerpt.txt](evidence/upstream/Mooncake/conductor_hash_strategy.cpp-excerpt.txt) | Conductor 不支持带有多模态或 prompt-embedding extra keys 的 vLLM 块编码 |
| S3 | Mooncake `TenantQuotaPolicy` 在 `OnGrow` 写前通过 `TenantQuotaAccount::TryCharge`（64-bit `charged_state_` 含最高位关闭标记、`policy_sequence_` seqlock、`writes_in_flight_` `seq_cst` 互斥删租户）拦截超限写入（`TENANT_QUOTA_EXCEEDED`），并用 `Carried` 防止 upsert 替换写双倍释放或漏记账；超卖缩容时用 Hamilton 最大余数法重算 `effective_quota_bytes`；后台 `OnMaintenance` 独立于全局水位触发租户级淘汰且尊重 `SoftPin` | `Mooncake@801c6971`：`mooncake-store/include/tenant/quota.h#L50-L141`、`src/tenant/quota.cpp#L28-L224`、`src/tenant/quota_policy.cpp#L55-L330`、`src/master_service.cpp#L209-L250,L10683-L10687,L10994-L11005` | [quota.h](evidence/upstream/Mooncake/quota.h)、[quota.cpp-excerpt.txt](evidence/upstream/Mooncake/quota.cpp-excerpt.txt)、[quota_policy.cpp](evidence/upstream/Mooncake/quota_policy.cpp)、[master_service.cpp-excerpt.txt](evidence/upstream/Mooncake/master_service.cpp-excerpt.txt) | 硬件配置变化通过 `OnCapacityChanged` 触发 `Recompute()`；`Carried` 在非 `PROCESSING` 后清零 |
| S4 | LMCache Coordinator 通过 `EventGate`（`incarnation` 围栏 + `seq` 去重）驱动 `CacheUsageManager`（区分私有 L1 与共享池 `owner=""` 防 $N$ 倍重复计费，节点重启仅清 L1 不清共享 L2）与 `FleetEvictionController`（基于 `IsolatedLRUEvictionPolicy` 按 `cache_salt` 独立淘汰并跳过 `/cache/pins`） | `LMCache@ef784ecd`：`lmcache/v1/mp_coordinator/ingest/event_gate.py#L149-L243`、`views/usage_manager.py#L52-L165`、`controllers/eviction_controller.py#L77-L425`、`distributed/eviction_policy/isolated_lru.py#L39-L194` | [usage_manager.py](evidence/upstream/LMCache/usage_manager.py)、[fleet_eviction_controller.py](evidence/upstream/LMCache/fleet_eviction_controller.py)、[isolated_lru.py](evidence/upstream/LMCache/isolated_lru.py) | 共享池识别依赖上报批次 `batch.shared=True`；`FleetEvictionController` 配额仅作用于 L2，采用后台周期软淘汰而非写前硬拦截 |
| S5 | LMCache `QuotaManager` 区分 `get_limit_bytes`（节点本地未注册即 `0`）与 `effective_limit_bytes`（Coordinator 启动默认 `None` 豁免未知盐值，待外部控制器同步配额后经 `PUT /quota/config` 设为 `0` 武装严格白名单）；官方明确禁止同时使用节点本地 `/quota` 与 Coordinator `/quota` | `LMCache@ef784ecd`：`lmcache/v1/distributed/quota_manager.py#L10-L143`、`docs/design/v1/mp_coordinator/usage_and_eviction.md#L166-L192`、`docs/source/mp/coordinator.rst#L716-L748` | [quota_manager.py](evidence/upstream/LMCache/quota_manager.py) | Coordinator 内存配额虽经 `DurableComponent` 持久化，但重启窗口仍可能存在外部控制器重新同步期 |
| S6 | 长上下文回源与离线写回干扰隔离：LMCache `PrefetchController` 用 `_high_priority_queue` 与 `_pending_queue` 分层，并用 `_can_admit_new_prefetch` 把 `staging + lookup + locked + request` 限制在 `inflight_watermark * C_L1`（默认 `0.5`，含空载防饿死旁路）；`skip_l1`（`BufferOnlyPrefetchPolicy`）让冷回源用完即删；`StoreController._over_budget` 限制异步刷盘占用；Mooncake `TryPushPromotionQueue` 用频次草图（默认 `2`）、DRAM 水位门控、队列上限（`50000`）与心跳限流（`1`/心跳）防护 | `LMCache@ef784ecd`：`prefetch_controller.py#L617-L639,L1211-L1304,L1637-L1673`、`prefetch_policy.py#L310-L339`、`store_controller.py#L694-L703`；`Mooncake@801c6971`：`src/master_service.cpp#L10002-L10260`、`docs/source/design/store/ssd-prefetch.md` | [prefetch_controller.py-excerpt.txt](evidence/upstream/LMCache/prefetch_controller.py-excerpt.txt)、[prefetch_policy.py-excerpt.txt](evidence/upstream/LMCache/prefetch_policy.py-excerpt.txt)、[store_controller.py-excerpt.txt](evidence/upstream/LMCache/store_controller.py-excerpt.txt)、[master_service.cpp-excerpt.txt](evidence/upstream/Mooncake/master_service.cpp-excerpt.txt) | 跨机小块消息带宽塌陷数据源自 `arXiv:2510.09665v2` §3.1.1 Table 1（`64 KB` 仅 `4 GBps` vs `16 MB` 达 `49 GBps`）；CPU 仿真收益需在生产 GPU+NIC 上结合真实流量验证 |

## 源码记录

### 1. kvcache-ai/Mooncake
- **官方仓库与远端 URL**：<https://github.com/kvcache-ai/Mooncake.git>
- **获取时间及 UTC offset**：`2026-12-23T11:10:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/Mooncake fetch --depth 1 git@github.com:kvcache-ai/Mooncake.git main`（成功拉取最新 `FETCH_HEAD` 并经 `git show FETCH_HEAD:...` 只读核验，未强行修改浅克隆历史）。
- **核验的默认分支**：`main`
- **完整 commit SHA**：`801c6971faaa0cdb98be73011d5d08ea97d07d97`（CommitDate `2026-12-23T02:40:00+00:00`，`[Bugfix][Store-RS] Treat materialized NoF backings as readable in route filter (#6735)`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/tenant_id.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/metadata/namespace_table.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/metadata/namespace.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/include/tenant/quota.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota.cpp>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/tenant/quota_policy.cpp>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-store/src/master_service.cpp>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-conductor/src/kvevent/conductor_service.cpp>
  - <https://github.com/kvcache-ai/Mooncake/blob/801c6971faaa0cdb98be73011d5d08ea97d07d97/mooncake-conductor/src/prefixindex/hash_strategy.cpp>
- **本地归档与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/Mooncake/SOURCE_METADATA.json)，许可证 [LICENSE-APACHE](evidence/upstream/Mooncake/LICENSE-APACHE)。

### 2. LMCache/LMCache
- **官方仓库与远端 URL**：<https://github.com/LMCache/LMCache.git>
- **获取时间及 UTC offset**：`2026-12-23T11:10:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/LMCache fetch --depth 1 git@github.com:LMCache/LMCache.git dev`（成功拉取最新 `FETCH_HEAD` 并经 `git show FETCH_HEAD:...` 只读核验）。
- **核验的默认分支**：`dev`
- **完整 commit SHA**：`ef784ecd9898b6a894d1a6b3b53c8c35143532dd`（CommitDate `2026-12-23T03:07:36+00:00`，`[Core] Describe L1 memory through one read-only StorageManager method (#7622)`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/quota_manager.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/eviction_policy/isolated_lru.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/eviction_controller.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/prefetch_controller.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/prefetch_policy.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/distributed/storage_controllers/store_controller.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/controllers/eviction_controller.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/views/usage_manager.py>
  - <https://github.com/LMCache/LMCache/blob/ef784ecd9898b6a894d1a6b3b53c8c35143532dd/lmcache/v1/mp_coordinator/controllers/prefetch_manager.py>
- **本地归档与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/LMCache/SOURCE_METADATA.json)，许可证 [LICENSE](evidence/upstream/LMCache/LICENSE)。

## 论文记录与阅读笔记

详见 [evidence/paper-notes.md](evidence/paper-notes.md)，覆盖 Mooncake（`arXiv:2407.00079v5`）、LMCache（`arXiv:2510.09665v2`）、PROMPTPEEK（NDSS 2025）与 Continuum（`arXiv:2511.02230v7`）。

## 可复现证据

- 代码练习与单元测试：[code/README.md](code/README.md)、[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)
- 图源：[figures/multi-tenant-kv-pool-isolation.mmd](figures/multi-tenant-kv-pool-isolation.mmd)、[figures/backfill-and-promotion-isolation.mmd](figures/backfill-and-promotion-isolation.mmd)
- 运行与测试输出：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
