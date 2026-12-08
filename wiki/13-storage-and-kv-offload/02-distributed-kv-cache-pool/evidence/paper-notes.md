# 论文阅读笔记：Mooncake（arXiv:2407.00079v5）与 LMCache（arXiv:2510.09665v2）分布式池化篇

## 1. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving

- **题名**：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- **作者**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu（Moonshot AI & Tsinghua University）
- **arXiv ID 与版本**：`arXiv:2407.00079v5 [cs.DC]`（2026-10-08；USENIX FAST '25 会议版为 *Mooncake: Trading More Storage for Less Computation*）
- **官方链接**：<https://arxiv.org/abs/2407.00079> / <https://arxiv.org/html/2407.00079>
- **本地缓存位置**：`.cache/upstream/papers/mooncake/2407.00079.pdf` 与 `.cache/upstream/papers/mooncake/2407.00079.html`（遵循 arXiv 非独占分发许可，仅归档阅读笔记）
- **检索日期**：`2026-12-08T11:03:57+08:00`

### 分布式 KV 池、热点复制与前缀调度论断定位

1. **KVCache 中心化全局池与 Conductor 协同（§1、§3、§6.1–§6.2）**：
   - 将整个 GPU 集群中各节点闲置的 CPU DRAM、本地 SSD 与 RDMA NIC 池化为分布式 KVCache Store；每个请求到达后，全局调度器（Conductor）选择 Prefill/Decode 实例对 `(p, d)`：先尽可能将远端可复用的历史 KVCache 块传输到目标 Prefill 实例 `p`，再以 Chunk/Layer 方式完成增量 Prefill 并向 Decode 实例 `d` 流式传输新生成 KV。
2. **Algorithm 1：KVCache 感知负载均衡调度（§6.2，Algorithm 1）**：
   - 对请求前缀计算块哈希 `block_keys <- PrefixHash(R.prompt_tokens, B)`，找到全局最长前缀匹配 `(best_prefix_len, best_matched_instance)`。
   - 遍历候选 Prefill 实例 `instance`，估计排队等待时间 `T_queue = EstimatePrefillQueueTime(instance)`：
     - **本地增量重算分支**（当 `best_prefix_len / instance.prefix_len < kvcache_balancing_threshold` 时）：若远端最长前缀比当前节点的本地可用前缀并没有长出阈值倍，宁可直接在 `instance` 上计算剩余部分 `T_prefill(len(prompt), instance.prefix_len)`，比较 `T_queue + T_prefill`，避免为了少量缓存命中去跨节点拉取或往高排队节点拥挤；
     - **跨机传输 + 热点自动扩散分支**（当远端前缀优势超过阈值时）：计算迁移长度 `transfer_len = best_prefix_len - instance.prefix_len` 与跨机传输耗时 `T_transfer`，并比较 `T_transfer + T_queue + T_prefill(len(prompt), best_prefix_len)`。一旦把请求调度到较空闲节点 `instance` 并从 `best_matched_instance` 拉取 KVCache 存入本地，该热点前缀自然就在多台机器上形成了新副本。
3. **热点访问极度偏斜（§4.2，Figure 6）**：
   - 开源 1 小时真实 trace（`23,608` 条请求，`512`-token 块）表明超过 `50%` 的块仅被访问一次，而极少数系统提示词热点块被高频访问上万次。如果不做副本扩散与均衡分流，单机 RDMA 出向带宽会在并发拉取时严重拥塞。
4. **过载与实测吞吐收益（§7、§8.1）**：
   - 当集群过载时采用基于预测的 Early Rejection；在长上下文模拟场景中可带来高达 `525%` 的有效吞吐提升（在满足 SLO 前提下），真实业务 Kimi 负载可多承接 `75%` 请求。

---

## 2. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference

- **题名**：*LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*
- **作者**：Yuhan Liu, Jiayi Yao, Yihua Cheng 等（Tensormesh Inc. & University of Chicago）
- **arXiv ID 与版本**：`arXiv:2510.09665v2 [cs.LG]`（2025-12-05）
- **官方链接**：<https://arxiv.org/abs/2510.09665> / <https://arxiv.org/html/2510.09665>
- **本地缓存位置**：`.cache/upstream/papers/lmcache/2510.09665.pdf` 与 `.cache/upstream/lmcache/2510.09665.html`
- **检索日期**：`2026-12-08T11:03:57+08:00`

### 跨机传输消息粒度与控制面 API 定位

1. **跨节点传输粒度与有效带宽（§3.1.1，Table 1）**：
   - 使用 UCCL 在 `8×400 Gbps` NIC 集群上测试跨节点消息大小与吞吐：`64 KB` 仅为 `4 GBps`，`256 KB` 升至 `13 GBps`，`1 MB` 达 `30 GBps`，须达到 `16 MB` 级批量传输才能跑满 `49 GBps`（`100 MB` 同样为 `49 GBps`）。这说明跨机 RDMA KV 池不能按单个 `16-token` 分页碎发，必须配合 `256`-token 甚至多层批量打包。
2. **分布式控制器双层模型与 P2P 查寻接口（§7，Table 3）**：
   - **内部接口**：`batched_admit/batched_evict(hashes, inst_id, device)` 向控制器汇总准入/淘汰；`batched_p2p_lookup(hashes) -> list[inst_id, device, hit_chunks]` 查询 Peer 上的 KV 分布。
   - **外部控制接口**：`lookup(tokens)`、`move((src_inst_id, src_device), (dst_inst_id, dst_device), tokens)`、`clear`、`pin/unpin` 与 `compress/decompress`，为上层 KV 感知路由器提供元数据视图。
3. **与当前 `dev` 分支演进的差异说明**：
   - 论文 §7 重点描述中心化的 Controller Manager（维护全局哈希映射并响应 `lookup`/`move`）；而在当前 `LMCache` `dev` 分支（`7e3161c9`）中，多实例共享 L1 DRAM 还进一步实现了更轻量的 **`P2PController` + `P2PL2Adapter` + `P2PStorePolicy`** 架构——Coordinator 仅负责 `/instances` 实例发现，各节点通过直连 gRPC RPC（`p2p_lookup_and_lock`／`p2p_query_lookup_results`／`p2p_reserve_write`／`p2p_finish_write`）直接协商 Peer L1 地址与读锁租约，并通过 `MooncakeTeTransferChannelClient` 或 `NIXL` 直接做单边 RDMA 读写。
