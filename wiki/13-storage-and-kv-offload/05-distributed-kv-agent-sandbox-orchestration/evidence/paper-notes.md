# 论文阅读与对照笔记

检索时间：`2026-12-23T11:10:00+08:00`。以下一手论文原文已本地缓存在 `.cache/upstream/papers/`（遵循 arXiv 与会议论文许可，仅归档阅读笔记，不随仓库再分发原文），并与当天更新的 `Mooncake`（`801c6971`）与 `LMCache`（`ef784ecd`）源码逐项核对。

## 1. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving

- **来源与版本**：Ruoyu Qin 等，`arXiv:2407.00079v5 [cs.DC]`（2026-10-08；USENIX FAST '25 会议版），<https://arxiv.org/abs/2407.00079>。本地缓存：`.cache/upstream/papers/mooncake/2407.00079.pdf` 与 `.html`。
- **核心章节与论断**：
  - **§4.2（Figure 6）偏斜与局部性**：开源 1 小时 `23,608` 条请求 trace 显示超过 `50%` 的块只读一次，而极少数系统前缀热点被读取上万次。这解释了为何多租户共享分布式 KV 池中如果不做频次门控（如 `promotion_sketch`）或盐值/配额隔离，大量只读一次的长上下文会快速冲刷掉少数高复用热点。
  - **§6.2（Algorithm 1）缓存感知与重算权衡**：调度器结合 `kvcache_balancing_threshold` 在“跨节点拉取”与“本地增量重算”之间权衡排队耗时与传输耗时。
- **论文与当前 `main@801c6971` 工程演进差异**：
  - 论文主要聚焦单信任域全局池化与 `Conductor` 原型；截至 `2026-12-23`，上游 `Mooncake` 仓库已演化出生产级多租户控制面：`TenantId`（`'\0'` 隔离键）、`NamespaceTable` / `NamespacePolicy`、`TenantQuotaPolicy`（64-bit 原子账号 + Hamilton 最大余数法按容量比例缩放 + 租户级高水位淘汰）、`SoftPin` 租约延迟，以及独立服务 `mooncake-conductor`（支持按 `(tenant_id, model_name, lora_name, block_size)` 建树并同步还原 vLLM V1 / SGLang `cache_salt` 哈希链）。

## 2. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference

- **来源与版本**：Yuhan Liu 等，`arXiv:2510.09665v2 [cs.LG]`（2025-12-05），<https://arxiv.org/abs/2510.09665>。本地缓存：`.cache/upstream/papers/lmcache/2510.09665.pdf` 与 `.html`。
- **核心章节与论断**：
  - **§3.1.1（Table 1）跨机消息粒度**：在 `8×400 Gbps` UCCL 实测中，`64 KB` 有效带宽仅 `4 GBps`、`256 KB` 升至 `13 GBps`、`1 MB` 达 `30 GBps`，需 `16 MB` 级别批量传输才能跑满 `49 GBps`。这决定了跨机回源不能以单页碎块阻塞在线请求，必须做大块异步流水与严格的内存水位预算。
  - **§7（Table 3）Controller 双层控制面**：定义内部事件上报（`batched_admit` / `batched_evict`）与外部全局控制接口（`lookup` / `move` / `pin` / `clear`）。
- **论文与当前 `dev@ef784ecd` 工程演进差异**：
  - `dev` 分支在 `lmcache/v1/mp_coordinator/` 中补齐了完整的集群编排闭环：`EventGate`（`incarnation` 围栏 + `seq` 去重）、`CacheUsageManager`（区分私有 L1 与共享池 `owner=""` 的双轴账本）、`FleetEvictionController`（按 `cache_salt` 的 `IsolatedLRU` + `QuotaManager` 启停豁免语义 + 全局 `pin_counts`），以及节点侧 `PrefetchController`（`HIGH/NORMAL` 双队列 + `inflight_watermark=0.5`）与 `skip_l1` 仅缓冲旁路策略。

## 3. PROMPTPEEK 与 Continuum（跨节点隔离与工具等待期生命周期约束）

- **PROMPTPEEK（NDSS 2025，DOI `10.14722/ndss.2025.241772`，本地缓存 `.cache/upstream/papers/agent_kv/ndss2025-promptpeek.txt`）**：§III-A、§IV-A 与表 II 证明共享前缀索引（即便不读取张量内容）会通过延迟与 LPM 队列反转泄露提示词，平均逆向成功率达 `95%–99%`。当扩展到跨机分布式池时，任何遗漏 `cache_salt` 的全球索引（如 KV-event 路由器或跨节点共享 CacheBlend 索引）都会重新打开该侧信道。
- **Continuum（`arXiv:2511.02230v7`，本地缓存 `.cache/upstream/papers/agent_kv/2511.02230.txt`）**：§4.1–§4.3 与 §5.2 揭示了多轮 Agent 工具调用暂停期间 Pin 住 KV 的两难——不保护会被淘汰，无限制保护会造成显存死锁。对应到存储池层，LMCache Coordinator 提供了集群级 `/cache/pins` 与 `/cache/delete`（非强制删除跳过已 Pin 块），而 Mooncake Store 提供了 `SoftPinAction`（带 `default_kv_soft_pin_ttl` / `max_kv_soft_pin_ttl` 上限及 `LeaseEvictionIndex::Options::defer_until_soft_pin_expiry` 延迟驱逐）防止无限期占满池子。
- **多租户扩展延伸参考**：对于跨租户选择性共享与细粒度隐私检测，学术界另有 *SafeKV*（`arXiv:2508.08438`）与 *KVShare*（`arXiv:2503.16525`）等探索（本节未直接复现其敏感度检测器代码，工程实现均以生产主流 `cache_salt` / `TenantId` 物理隔离体系为准）。
