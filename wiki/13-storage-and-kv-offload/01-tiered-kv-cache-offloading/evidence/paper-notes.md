# 论文阅读笔记：LMCache（arXiv:2510.09665v2）与 Mooncake（arXiv:2407.00079v5）

## 1. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference

- **题名**：*LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*
- **作者**：Yuhan Liu, Jiayi Yao, Yihua Cheng 等（Tensormesh Inc. & University of Chicago）
- **arXiv ID 与版本**：`arXiv:2510.09665v2 [cs.LG]`（2025-12-05）
- **官方链接**：<https://arxiv.org/abs/2510.09665> / <https://arxiv.org/html/2510.09665>
- **本地缓存位置**：`.cache/upstream/papers/lmcache/2510.09665.pdf` 与 `.cache/upstream/papers/lmcache/2510.09665.html`（遵循 arXiv 非独占分发许可，仅归档阅读笔记）
- **检索日期**：`2026-12-07T11:02:17+08:00`

### 核心论断与章节定位

1. **生产 KV 工作集超 GPU 容量与跨请求重用趋势（§2.2，Figure 3–4）**：
   - 用户持续累积的 KV Cache 总量远超单机 GPU 显存，超出 GPU 容量的非 GPU 存储占比随周显著增长，且超过 `19%` 的用户对其存储的 token 复用次数超过 `1.5×`。
2. **分页内存下小粒度 I/O 带宽塌陷（§3.1.1、§5.1、Table 1、Table 5）**：
   - 现代引擎（vLLM、SGLang）采用 16-token 单层分页（典型每页 `20 KB–63 KB`，如 Llama-3.1-8B-Instruct 单层 16-token 页按十进制约 `62.5 KB` / 二进制为 `2×8×128×2×16 = 65,536 B = 64 KiB`）。直接按页传输会触发海量小 I/O 与逐页 CUDA memcpy／同步开销。
   - Table 1（UCCL 跨节点传输）：`64 KB` 消息仅跑出 `4 GBps`，`256 KB` 跑出 `13 GBps`，`1 MB` 跑出 `30 GBps`，需达到 `16 MB` 才能吃满 `49 GBps`（8×400 Gbps NIC）；PCIe 5.0 同样需要 `1–2 MB` 级传输才能达到理论带宽的 `75–80%`。
   - 为此 LMCache 把多页跨层聚合为可配置的 **Chunk**（默认 `256` tokens，对应 `2LTD` 连续缓冲），配合定制 CUDA kernel（`multi_layer_block_kv_transfer`）完成散页与连续缓冲转换。Table 5 实测 CPU DRAM 加载带宽：**LMCache 达 `400 Gbps`，而 vLLM 原生逐页逐层 CPU offloading 仅为 `88 Gbps`**。
3. **计算与 I/O 重叠、零拷贝与三指针动态卸载（§5.2–§5.3、Figure 7、Figure 13）**：
   - **层间流水线（Layer-wise pipelining）**：在独立 CUDA stream 上提前异步加载第 $l+1$ 层 KV 到固定 1-layer GPU staging buffer，与第 $l$ 层计算重叠，仅需单层缓冲即可隐藏延迟；在请求级别，队列等待期间从慢速层（远端／磁盘）预取到快层（CPU／GPU），在 Figure 13 中把端到端延迟降低 `1.46×`。
   - **三指针动态卸载（Figure 7）**：针对 vLLM 的 GPU free-page 池，用 `Start`、`Current`、`End` 三个指针（窗口大小 `End - Start`）只提前复制即将被驱逐的一小段空闲页，在“GPU/CPU 重复占比”与“新请求分配阻塞停顿”之间折中。（对应仓库 `dev` 分支 `EvictionAwarePolicy`，通过监控空闲队列消费 EMA 与 `horizon_steps` 实现。）
4. **重算 vs 加载拐点与上下文截断陷阱（§8.7 Figure 15、§9）**：
   - Figure 15（B200 测试）：在 `32 Gbps` 低带宽下，只有上下文长度超过 **`256K` tokens** 时从网络加载 KV 才比重新 Prefill 更快；而在 `64 Gbps` 或 `128 Gbps` 下，全长范围加载都快于重算。因此需要基于带宽与长度自适应决策（对应源码 `KVLoadPolicy`）。
   - §9 生产经验：企业广泛采用滑动窗口截断旧 token（只保留最新 token），会导致前缀哈希链从头部断裂，实测把企业 trace 的前缀缓存命中率从约 **`85%` 腰斩至 `45%`**。

---

## 2. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving

- **题名**：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- **作者**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu（Moonshot AI & Tsinghua University）
- **arXiv ID 与版本**：`arXiv:2407.00079v5 [cs.DC]`（2026-10-08；FAST '25 同名会议版为 *Mooncake: Trading More Storage for Less Computation*）
- **官方链接**：<https://arxiv.org/abs/2407.00079>
- **本地缓存位置**：`.cache/upstream/papers/mooncake/2407.00079.pdf` 与 `.cache/upstream/papers/mooncake/2407.00079.html`
- **检索日期**：`2026-12-07T11:02:17+08:00`

### 核心论断与章节定位

1. **以 KVCache 为中心的多级资源池化（§1、§3 Figure 1 & 3）**：
   - 将 GPU 集群闲置的 CPU DRAM、本地 SSD 与 RDMA NIC 池化为分布式分级 KVCache 池，用“更多廉价存储换取更少重复 Prefill 计算”。每个块采用前缀链哈希（`A=Hash(a), B=Hash(A+b), ...`）做全局去重。
2. **Trace 复现与热点偏斜（§4、Table 1、Figure 6）**：
   - 开源 1 小时真实 trace（`23,608` 条请求，块大小 `512` tokens，平均输入 `8,590` tokens、平均输出 `182` tokens）。
   - Table 1 对比单池容量从 `1,000` 增至 `100,000` 块：LRU 命中率从 `0.34` 升至 `0.55`（在 `50,000` 块时即达 `0.55` 上限），优于或平齐 LFU 与 LengthAwareCache。同时超过 `50%` 块从不二次命中，而极少数系统提示热点块被访问上万次（Figure 6），需热点复制防传输拥塞。
3. **Layer-wise Prefill 与异步存储隐藏（§5.2、Figure 7）**：
   - 将每层的 KVCache 加载与异步写回与该层计算重叠：8k—128k 序列长度下，序列化先算后存随长度线性增长至 ~`0.8s+` 额外延迟，而 Layer-wise 异步存储几乎把写回延迟完全隐藏到零额外开销。
4. **KVCache 感知调度 vs 重算迁移（§6.1–§6.2、Algorithm 1）**：
   - 当最长前缀缓存所在节点排队过重时，Conductor 比较“远端传输 KVCache 时间 $T_{\text{transfer}}$”与“本地重算增量时间”，若远程前缀长度未超过本地可用前缀的阈值倍（`kvcache_balancing_threshold`），宁可本地重算一部分以分散负载，否则触发跨机迁移并顺便实现热点副本扩散。
