# 论文阅读与对照笔记

检索时间：`2026-12-21T11:04:28+08:00`。原文均缓存于 `.cache/upstream/papers/agent_kv/`（未随仓库再分发整篇 PDF／HTML 原文，仅归档核心公式、章节定位与引擎对照笔记）。

## 1. PROMPTPEEK：多租户 KV 共享侧信道攻击（NDSS 2025）

- **题名与作者**：*I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving*，Guanlong Wu, Jianyu Niu, Zheng Zhang, Ye Wu, Yao Zhang, Weili Wang, Yinqian Zhang（SUSTech & ByteDance）。
- **来源与版本**：Network and Distributed System Security (NDSS) Symposium 2025（2025-02-24 至 28 日），DOI `10.14722/ndss.2025.241772`，PDF：<https://www.ndss-symposium.org/wp-content/uploads/2025-1772-paper.pdf>。
- **核心定位与章节**：§III-A 系统模型（连续批处理 + LPM 调度 + Radix KV 共享）、§IV-A Token Extraction（候选生成 + 前后 Dummy 包夹观察 LPM 服务顺序反转）、§VI-B/C 攻击成功率与请求成本评估（摘要及表 II：三类场景平均逆向成功率 `95%`–`99%`，其中已知模板反推输入 `Req./tok` 为 `50–132`，已知输入反推模板 `Req./tok` 为 `18–59`）。
- **关键机制与启示**：
  - 即使服务端不返回其他用户的 KV 数据，只要多个不互信租户共享同一前缀缓存索引，且调度器按最长匹配前缀（LPM）重排队列或跳过命中块的 Prefill 计算，攻击者就能通过 `[Pre-Dummy | Candidates | Post-Dummy]` 三明治发包观察返回次序，逐 token 窃取敏感提示（如个人健康／财务占位符，仅 `60` 次请求即可还原）。
- **与当前源码对照**：
  - vLLM（`vllm@36a0cca3`）：通过 `cache_salt` 注入第 0 块 `extra_keys`（`kv_cache_utils.py#L698-L702`）隔离不同租户的块哈希链；同时文档提醒 **Suffix Decoding 语料库** 默认跨 `cache_salt` 共享（`docs/features/speculative_decoding/suffix.md#L42-L43`），高隔离租户必须设 `suffix_decoding_corpus_tokens: 0`。
  - SGLang（`sglang@2795198f`）：通过 `RadixKey.child_key_at`（`radix_cache.py#L324-L326`）将 `(extra_key, cache_salt)` 纳入节点键，并严格区分匹配用 `cache_salt` 与事件上报用 `request_cache_salt`。

## 2. Continuum：面向多轮 Agent 工具调用的 KV TTL 调度（`arXiv:2511.02230v7`）

- **题名与作者**：*Continnum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live*（原题拼写如此），Hanchen Li, Runyuan He, Qiuyang Mang, Qizheng Zhang, Huanzhi Mao, Xiaokun Chen, Hangrui Zhou, Huanchen Zhang, Alvin Cheung, Joseph Gonzalez, Ion Stoica（UC Berkeley / Stanford / Tsinghua）。
- **来源与版本**：`arXiv:2511.02230v7 [cs.OS]`，2026-09-08，<https://arxiv.org/abs/2511.02230>。
- **核心定位与章节**：§4.1 效用模型（Cost / Benefit / 记忆性因子 $\eta$）、§4.2 最优 TTL 公式（Eq. 1–2）与冷启动、§4.3 TTL 优先调度、§5.2 `pin_request` / `unpin_requests` 与死锁打破机制。
- **符号与公式**：
  - 占用成本：$\mathsf{Cost}(\tau, r) = \frac{\mathsf{MemUsage}(r)}{\mathcal{M}} \cdot \tau$；
  - 命中收益：$\mathsf{Benefit}(r) = \frac{\mathsf{MemUsage}(r)}{\mathcal{M}} \big(\mathsf{Prefill\text{-}Reload}(r) + \mathcal{T}\cdot \eta\big)$，其中 $\eta = -\mathrm{Corr}(k, N-k)$ 刻画工作负载在完成 $k$ 步后剩余步数 $N-k$ 可预测收窄的程度；
  - 目标函数（Eq. 2）：$\tau^* = \arg\max_{\tau \in \{0\} \cup S[f]} \mathcal{P}(\tau, f)\big(\mathcal{T}\cdot\eta + \mathsf{Prefill\text{-}Reload}(r)\big) - \tau$，其中 $\mathcal{P}(\tau, f) = \frac{1}{|S[f]|}\sum_{t\in S[f]}\mathbb{I}[t\le\tau]$。
- **工程边界**：
  - 若工具调用全部超时或并发过高把显存 Pin 满，会引发队列死锁；Continuum §5.2 规定在调度无法分配新请求时，按**最晚 `program_id` 到达时间**迭代挑选牺牲者 unpin 并释放其 KV，保持 FCFS 连续性与防死锁。
  - 当前开源 `vllm@36a0cca3` 主线尚未合入 Continuum TTL 插件（主要依赖 `WAITING_FOR_STREAMING_REQ` 或 `on_preemption` 卸载至主机内存，见 `04.10`）。

## 3. CacheBlend：非前缀 KV 复用与选择性重算（`arXiv:2405.16444v2`）

- **题名与作者**：*CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*，Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, Junchen Jiang（University of Chicago）。
- **来源与版本**：`arXiv:2405.16444v2 [cs.LG]`，2024-06-03，<https://arxiv.org/abs/2405.16444>。
- **核心定位与章节**：§3.2–§3.3 为什么纯 Prefix Caching 与零重算 Full KV Reuse（PromptCache）不够、§4.2–§4.3 Re-RoPE 修正与 HKVD（High-KV-Deviation）逐层渐进过滤、§5.1 Loading Controller 算传重叠与公式。
- **符号与公式**：
  - 论文 §5.1 计算隐藏条件：$T_{\text{recompute}}(r\%, \text{LLM}, L) \approx r\% \cdot \text{Prefill}(\text{LLM}, L)$，加载延迟 $T_{\text{load}} = \frac{\text{PerTokenKVSize}\cdot L}{\text{Throughput}}$，要求选择满足 $T_{\text{recompute}} \ge T_{\text{load}}$ 且 $r \ge r^*$（经验最小保真比例约 `15%`，对应 `5%–18%` 区间）的方案；
  - 典型数字对照：4K 上下文在 NVMe SSD（`4.8 GB/s`）上，Llama-7B 重算 `15%` 每层约 `3 ms`、加载约 `16 ms`（加载主导，可藏下更高重算率）；Llama-70B 重算 `15%` 每层约 `7 ms`、加载约 `4 ms`（计算已高于加载）。
- **与 LMCache 源码对照（`LMCache@c44fcd0e`）**：
  - LMCache 生产化实现了 `BlendIndex` / `BlendTokenRangeMatcher`（滚动多项式哈希 `POLY_BASE = 0x9E3779B97F4A7C15` + token-exact 核对）、`BlendNamespace(model_name, cache_salt, world_size, tags)` 多租户隔离、`_CBRopeState`（NeoX/GPT-J Re-RoPE 并跳过 MLA latent 与非浮点量化组），以及不改模型的重排规划器 `reorder.plan()`（`LMIN=16, GLUE=3`）。

## 4. IntentKV：与 Radix 前缀树兼容的跨轮 KV 剪枝（`arXiv:2606.09916v1`）

- **题名与作者**：*IntentKV: Cross-Turn Intent-Aware KV Cache Pruning for Agent Inference*，Junjie Li, Jiong Lou, Jie Li（Shanghai Jiao Tong University）。
- **来源与版本**：`arXiv:2606.09916v1 [cs.LG]`，2026-06-06，<https://arxiv.org/abs/2606.09916>。
- **核心定位与章节**：§3.2 跨轮 `QueryMemory`（Eq. 2–3）、§3.3 零初始化残差头（Eq. 4–6）、§3.4 Slot-Map Eviction 与哨兵死槽 $s^\dagger$（Eq. 7）及 Alias-aware 物理释放条件、§4.2–§4.3 8K/16K 预算下对 SGLang Radix 命中率对比。
- **核心公式与差异**：
  - 跨轮查询记忆：$\mathbf{M}_t = e^{-\lambda}\mathbf{M}_{t-1} + \mathrm{Enc}(\mathbf{q}_t)$ 后按头维度单位化，避免随轮次线性膨胀导致 softmax 坍缩；
  - 哨兵死槽重定向（Eq. 7）：被剪位置 $j$ 保持逻辑 `fill_ids` 与长度 $N$ 不变，仅改请求级槽映射 $\mathbf{S}_r[j] \leftarrow s^\dagger$，全局哨兵槽存放 $\mathbf{K}[s^\dagger] = -10^4\mathbf{1}_D,\;\mathbf{V}[s^\dagger] = \mathbf{0}_D$，使 softmax 权重为 $\exp(-10^4\sqrt{D})\to 0$ 且值贡献为 `0`，从而不搬移保留 token、不重算 RoPE，令 SGLang Radix 命中率维持 `20.7%–26.0%`（紧缩方案跌至 `0%–3%`）。
  - 释放物理槽位 $u = \mathbf{S}_r[j]$ 前必须同时满足：① 在 radix 保护前缀之外；② $u \ne s^\dagger$；③ $u$ 不再被当前请求的保留位置或同分支兄弟节点别名引用。
