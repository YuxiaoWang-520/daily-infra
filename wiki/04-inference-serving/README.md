---
chapter: "04-inference-serving"
title: "第 4 章：大模型推理引擎与服务调度"
status: active
published_sections: 12
planned_sections: 0
---

# 第 4 章：大模型推理引擎与服务调度

> 上一章：[第 3 章：编译、运行时与显存管理](../03-compiler-runtime-and-memory/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 5 章：分布式并行与集合通信](../05-distributed-parallelism/README.md)

## 本章核心问题

把一个训练好的大模型上线提供服务，难点不再是单次前向能否算出来，而是**如何在有限显存下同时承载大量长度各异的并发请求，兼顾首字延迟（TTFT）、生成间隔（ITL）与整体 Goodput，并在多机集群规模下合理评估容量、解耦 Prefill／Decode 干扰以及突破 Decode 带宽瓶颈？**

本章以真实推理引擎（vLLM V1 等）的数据流与调度链路为主线，从单请求自回归生成的 Prefill／Decode 差异讲起，依次拆解 KV Cache 容量模型、分页块表（PagedAttention）、连续批处理（Continuous Batching）、分块预填充（Chunked Prefill）、跨请求前缀缓存（Prefix Caching），并进一步延伸到线上压测与容量规划、PD 分离部署与投机解码无损加速。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["04.01 Prefill / Decode<br/>与 KV Cache 复用"] --> S2["04.02 KV 容量计算<br/>MHA / GQA / MQA"]
  S2 --> S3["04.03 分页 KV Cache<br/>块表与物理块管理"]
  S3 --> S4["04.04 连续批处理<br/>准入、预算与延迟权衡"]
  S4 --> S5["04.05 Chunked Prefill<br/>拆分长 Prompt 消除干扰"]
  S5 --> S6["04.06 Prefix Caching<br/>前缀哈希、共享块与隔离"]
  S6 --> S7["04.07 在线压测与容量规划<br/>开环 vs 闭环与 Goodput"]
  S5 --> S8["04.08 PD 分离部署<br/>KV 传输流水线与租约"]
  S4 --> S9["04.09 投机解码<br/>无损拒绝采样与大 batch 拐点"]
  S9 --> S10["04.10 多分支树状校验与<br/>异步 Agentic 调度协同"]
  S10 --> S11["04.11 Agent 沙箱隔离、<br/>TTL 保留与局部失效复用"]
  S11 --> S12["04.12 量化 KV 与<br/>投机采样协同调度"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `04.01` | 已发布 | [生成一个 token 时，哪些数据可以复用？](01-prefill-decode-kv-cache/README.md) | 自回归生成、因果不变性、Prefill 与 Decode 差异、KV Cache 生命周期 | `01.01`、`01.03`、`02.07` |
| `04.02` | 已发布 | [KV Cache 怎么算大小，MHA、GQA、MQA 各改变了什么？](02-kv-cache-capacity-gqa/README.md) | 逐 token 显存公式、GQA／MQA head 分组、缓存精度与 TP 切分 | `01.03`、`02.07`、`04.01` |
| `04.03` | 已发布 | [KV Cache 为什么需要分页，逻辑 token 怎样找到物理块？](03-paged-kv-block-table/README.md) | 连续预留碎片、物理块池、Block Table 槽映射、页尾余量与回收复用 | `02.07`、`04.01`、`04.02` |
| `04.04` | 已发布 | [请求为何需要逐步调度，batch 大小由什么决定？](04-continuous-batching-scheduling/README.md) | 静态批处理空等、iteration-level 调度、token 预算、KV 容量与 TTFT／ITL | `04.01`—`04.03` |
| `04.05` | 已发布 | [长 Prompt 为什么会干扰其他请求，如何拆分 Prefill？](05-chunked-prefill-interference/README.md) | 长 Prefill 阻塞 Decode 尾延迟、跨块因果等价性、token 预算与抢占取舍 | `02.07`、`04.01`、`04.03`、`04.04` |
| `04.06` | 已发布 | [多个请求什么时候能安全复用同一段前缀？](06-prefix-cache-safe-reuse/README.md) | 链式前缀哈希、块对齐边界、引用计数、驱逐策略与多租户隔离 | `04.01`、`04.03`—`04.05` |
| `04.07` | 已发布 | [在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？](07-serving-benchmark-open-vs-closed-loop/README.md) | 开环到达率 vs 闭环并发、协调遗漏、Little 定律、TPOT 掩盖 ITL 尖峰与 SLO Goodput | `02.03`、`04.04`、`04.05`、`06.05` |
| `04.08` | 已发布 | [Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？](08-prefill-decode-disaggregation/README.md) | 算力／带宽解耦、层间流水线传输、P:D 集群配比、TP 映射与 NIXL KV 租约生命周期 | `04.01`、`04.02`、`04.05`、`05.02` |
| `04.09` | 已发布 | [投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？](09-speculative-decoding-verification/README.md) | 修正拒绝采样无损证明、Bonus Token、KV 回滚、EAGLE／MTP 与大 batch Roofline 拐点 | `02.01`、`04.01`、`04.04` |
| `04.10` | 已发布 | [多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？](10-tree-speculative-and-agentic-scheduling/README.md) | Tree Attention 隔离、EAGLE-2 动态树、EAGLE-3 特征融合／TTT、非连续 KV 压缩、异步占位符／Grammar 延迟与 `on_preemption` 截断 | `04.04`、`04.06`、`04.09`、`13.01` |
| `04.11` | 已发布 | [面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享：如何同时解决跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用？](11-agent-sandbox-tool-use-kv-isolation/README.md) | `cache_salt` 防 *PROMPTPEEK*、Suffix／`KVEvents` 旁路、Continuum TTL 防死锁、CacheBlend 非前缀与 IntentKV 哨兵槽位 | `04.06`、`04.10`、`12.04`、`13.02` |
| `04.12` | 已发布 | [推理 Engine 量化与投机采样协同调度：FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界如何协同调优？](12-quantized-kv-and-speculative-coscheduling/README.md) | 双项 Roofline 脊点左移、MagicDec 长序列拐点与稀疏草稿 KV、vLLM `AdaptiveVerificationManager`／`num_speculative_tokens_per_batch_size`、SGLang `AdaptiveController`、`draft_lm_head` 量化与 `NVFP4AttentionSpec` | `04.10`、`08.06`、`08.07` |

## 本章核心机制与指标对照

| 优化层 | 解决的核心瓶颈 | 改善的主要指标 | 需付出的代价或新约束 |
| --- | --- | --- | --- |
| KV Cache + GQA（`04.01`、`04.02`） | 重复计算历史 token 的 K／V，以及长上下文显存膨胀 | 降低 Decode 计算量、扩大最大并发槽位 | 显存被历史状态占满；Decode 转为访存带宽受限；修改 GQA 需改模型结构 |
| Paged KV（`04.03`） | 预留最大长度造成的大块内部／外部显存碎片 | 提高显存利用率与有效并发请求数 | 引入块表寻址间接层与页尾最多 `block_size - 1` 槽位余量 |
| Continuous Batching + Chunked Prefill（`04.04`、`04.05`） | 静态批长尾空等；长 Prompt 把同批 Decode 拖慢 | 提升有效吞吐，压低 Decode 的 ITL 尾延迟 | 增大单步调度复杂度；拆分过细会拉长单个长请求的 TTFT |
| Prefix Caching（`04.06`） | 多请求重复对同一 system prompt／文档做 Prefill | 显著降低命中请求的 TTFT 与计算开销 | 仅块对齐且前缀完全一致才能命中；需防跨租户信息侧信道与缓存抖动 |
| 开环压测与 SLO Goodput（`04.07`） | 闭环压测协调遗漏与 TPOT 均值掩盖长尾卡顿 | 得到满足 TTFT／ITL 双 SLO 的真实副本容量 | 需控制到达突发度、预热／冷却窗并同时审计单 token ITL 分布 |
| PD 分离部署（`04.08`） | 混部时 Prefill 算力密集与 Decode 带宽密集互相干扰 | 独立扩缩 P／D 节点与并行度，提升有效 Goodput | 暴露跨机 KV 传输带宽约束；需动态调节 P:D 比例并防止租约泄漏或早回收 |
| 投机解码（`04.09`） | 小 batch Decode 访存受限导致单步只产 1 个 token | 利用空闲算力并行校验 $\gamma+1$ 步，降低 ITL | 仅在低 batch 访存受限区有效；大 batch 跨过脊点后反增算力开销，拒绝时需回滚 KV |
| 多分支树校验 + 异步 Agentic 调度（`04.10`） | 高熵工具分支断链、同步调度气泡与长上下文工具等待 HBM 挤压 | 拉长低并发单步产出，并把长等待恢复 TTFT 由秒级重算压至毫秒级重载 | 树节点在极低批量即跨入计算受限（如 48 节点 $B=17$）；需非连续 KV 压缩与 `committed_cap` 截断防脏写 |
| Agent 沙箱隔离 + TTL 保留 + 局部失效复用（`04.11`） | 跨沙箱前缀侧信道、工具暂停早逐出／死锁、删改乱序导致的链式哈希雪崩 | 在不跨盐泄露的前提下维持同域分支复用、缩短多轮 JCT 并挽回非前缀与剪枝后命中 | 须封堵 Suffix 共享语料与 `KVEvents` 旁路；TTL 需防死锁；IntentKV 保留逻辑长度不减 `max_model_len` 占位 |
| 量化 KV 与投机采样协同调度（`04.12`） | W4A16 压垮胖草稿树与 FP8／NVFP4 KV 释放大并发后验证斜率、草稿 KV 膨胀的矛盾 | 按并发和 KV 成本协同调节 $K$／预算并保持目标高精度无损校验 | 动态 $(B, K)$ 需剪枝捕获 CUDA Graph；非 SM100 设备 NVFP4 KV 回退 FA2 软反量化会抬高计算斜率 |

## 跨章衔接

- **上承**：依赖 [第 2 章 `02.07` Attention 与分块](../02-gpu-and-kernels/07-attention-online-softmax/README.md) 及 [第 3 章](../03-compiler-runtime-and-memory/README.md) 的显存与图执行基础。
- **下启**：想通过低比特进一步突破推理阶段的权重与 KV Cache 带宽／容量瓶颈，直接延伸阅读 [第 8 章：模型量化原理、算法与工程落地](../08-quantization/README.md)；想深入跨机 KV 传输所依赖的 RDMA 网络与集合通信调优，衔接 [第 9 章：集群互联、RDMA 网络与集合通信调优](../09-networking-and-rdma/README.md)。
