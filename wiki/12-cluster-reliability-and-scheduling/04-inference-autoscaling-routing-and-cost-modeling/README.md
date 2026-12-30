---
title: "多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "04"
article_id: "12.04"
topics: [inference-serving, kv-aware-routing, prefix-cache, autoscaling, cold-start, slo, cost-modeling, vllm]
prerequisites: ["03.01", "04.03", "04.06", "04.07", "04.08", "08.04", "12.03"]
source_checked_at: "2026-12-02T17:43:00+08:00"
---

# 多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) / 第 12.04 节
> 上一节：[12.03 大规模弹性训练、故障容错恢复与 Goodput（ETTR）建模](../03-elastic-training-fault-recovery-goodput/README.md)
> 下一节：[12.05 训练动态容错与自适应 Checkpoint 节拍协同](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md)

> **核心结论**：多机大模型推理集群的延迟与成本不是由单机推理引擎单独决定的，而是由**KV 感知负载均衡路由（数据面）**、**冷启动与 SLO 信号驱动的自动扩缩容（控制面）**以及**单百万 Token 单位经济账本（成本面）**三条闭环共同决定的。单纯轮询会打散前缀缓存，单纯前缀哈希会把热门租户砸成单点雪崩，只有基于轻量级 KV 事件流做“重算代价 + 排队等待 + KV 压力溢出”的联合打分，才能同时保住 `~83%` 命中率与低尾延迟；自动扩缩容必须放弃失真的 `nvidia-smi` GPU 利用率，改用 `vllm:kv_cache_usage_perc`、`vllm:num_requests_waiting` 与 `TTFT`/`ITL`/`preemptions` 指标，配合本地 NVMe／DRAM 预热缓存把冷启动从 `110 s` 压到 `18–20 s`、并用非对称冷却与优雅排水防抖防断流；最终将 KV 命中率、昼夜集群利用率、FP8 量化与 PD 分离统一折算进输入／输出 `$/1M tokens` 模型，就能看清为什么输出 Token 的算力成本天然比输入高 `5×`（命中前缀缓存后更高达 `25×`），以及如何把综合推理成本压降一个数量级。

读完本节，你将能够：

1. 用具体数字推演 8 副本 RAG 集群上 `Round-Robin`、`Least-KV-Loaded`、`Strict Prefix Hash` 与 `KV-Aware Load Balanced` 四种路由策略在前缀命中率、排队雪崩与 P99 TTFT 上的根本权衡；
2. 讲清为什么 `nvidia-smi` GPU 利用率作为 LLM 扩缩容指标会从两个相反方向误导决策，并追踪 vLLM V1 固定版本（`16463f0f`）的 ZMQ KV 事件流、Prometheus 可观测指标与 `/health_generate` 就绪探针实现；
3. 解剖 70B BF16 模型 `110 s` 冷启动的逐段耗时，理解冷启动长度如何通过排队雪崩倒逼静态超配，并设计前瞻水位、非对称缩容冷却与优雅排水控制环路；
4. 独立搭建可复算的输入／输出／综合单百万 Token（`$/1M tokens`）单位经济模型，定量评估 Prefix Caching、快速扩缩容、FP8 与 PD 分离四项降本杠杆的边际贡献。

---

## 1. 从一个真实场景开始

假设你负责维护一个 8 副本线上推理集群，部署 70B 参数的 BF16 模型（每副本 `TP=4`，共 `32` 张 H100 级 GPU），承接多租户企业知识库（RAG）与多轮对话业务。单条请求的典型形态是：共享系统提示词与检索文档前缀 `4,096` tokens + 本轮新输入 `512` tokens + 输出生成 `256` tokens，业务要求 P99 首字延迟 `TTFT <= 800 ms`。

上线两周后，你连续碰到了三个让传统微服务运维百思不得其解的事故：

- **事故 A（路由的两难死结）**：最初网关采用经典轮询（Round-Robin），8 个副本 QPS 完全均摊，但线上前缀缓存（Prefix Cache）命中率暴跌，大量请求反复重算 `4,096` tokens 的 Prefill，P99 TTFT 飙到数秒。团队连夜把网关改成“按前缀做一致性哈希（Strict Prefix Hash）”，命中率立刻升到 `84%+`，结果早高峰某大客户（占总流量 `40%`）把哈希命中的单个副本彻底打穿，P99 TTFT 反倒恶化到 `22 s` 以上，而另外几个副本却空着！
- **事故 B（HPA 越扩越乱，突发流量照样雪崩）**：运维给 Kubernetes HPA 配了“GPU 利用率 `> 70%` 扩容”。结果业务刚来 8 个短并发请求，`nvidia-smi` 利用率就飙到 `95%` 触发盲目扩容；另一天换成长上下文批处理，GPU 算力利用率才 `35%`，但显存 KV Cache 早已逼近 `95%` 开始疯狂抢占（Preemption），HPA 却一动不动！更糟的是，上午 9 点突发 `3×` 流量时，新 Pod 从对象存储拉取 `140 GB` 权重加捕获 CUDA Graph 足足花了 **`110 s`**，等新副本好不容易就绪，积压队列早已突破数千条，SLA 彻底击穿。
- **事故 C（财务复盘算不清账）**：老板拿着月度账单问：“我们单张 GPU 峰值明明能跑上千 token/s，为什么按月均分摊下来，每百万综合 Token 成本还是接近 `$0.90`？而且同样是 Token，为什么云 API 厂商对输出 Token 的定价比输入高 `3×–5×`，开了前缀缓存后输入还能再打折？”

这三个事故表面分散在网关、K8s 控制面和成本核算里，底层却指向本节唯一的主问题：**多机推理集群究竟怎样把 KV 感知路由、冷启动延迟与 LLM 专属 SLO 指标串成闭环，既守住尾延迟 SLO，又把单百万 Token 的真实算力成本压到最低？**

本节建立在 [03.01 CUDA Graph 捕获与复放](../../03-compiler-runtime-and-memory/01-cuda-graph-replay/README.md)、[04.03 分页 KV 块表](../../04-inference-serving/03-paged-kv-block-table/README.md)、[04.06 单机 Prefix Caching 安全复用](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)、[04.07 开环压测与 SLO Goodput](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md)、[04.08 PD 分离](../../04-inference-serving/08-prefill-decode-disaggregation/README.md) 与 [08.04 FP8 量化](../../08-quantization/04-fp8-quantization-and-scaling/README.md) 的基础上，承接 [12.03 弹性训练与 Goodput 建模](../03-elastic-training-fault-recovery-goodput/README.md)，为全书完成从单卡算子到多机生产推理集群与商业成本账本的最终收束。

---

## 2. 先补齐必要基础

不要急着堆公式，我们先把三个初学者最容易混淆的直觉用最小数字数清楚。

### 2.1 为什么多机推理路由不是普通 L7 负载均衡？

普通无状态 Web 服务里，请求打到副本 0 还是副本 1 的计算开销完全相同，所以“把请求数分均匀”（Round-Robin 或 Least Connections）几乎就是最优解。

但在大模型推理里，**每个副本的 GPU 显存里都沉淀了昂贵的历史状态——前缀 KV Cache**（见 [04.06](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)）。我们用最小例子算一笔账：

- 设每副本有效 Prefill 算力为 `14,000 tok/s`，每条请求包含 `4,096` tokens 共享前缀 + `512` tokens 新提问 = `4,608` tokens。
- **冷启动重算（Cache Miss）**：需要完整计算 `4,608` tokens，单次 Prefill 耗时
  $$T_{\text{prefill,miss}} = \frac{4608}{14000} \approx 329.1\text{ ms}.$$
- **命中前缀缓存（Cache Hit）**：`4,096` tokens 的 KV 块直接复用，只需计算新增的 `512` tokens，耗时骤降 **9 倍**：
  $$T_{\text{prefill,hit}} = \frac{512}{14000} \approx 36.6\text{ ms}.$$

> **初学者常见误区澄清 1**：很多人以为“只要集群里有 8 个副本，轮询让每台机器承受 `1/8` 流量总归最安全”。让我们算清楚：如果一个 8 轮对话或 8 个同文档 RAG 请求被轮询打散到 8 个副本上，第 1 轮在副本 0 算完并缓存了 `4,096` tokens，第 2 轮去了副本 1（Miss！），第 3 轮去了副本 2（Miss！）……**前 8 次请求里有 7 次都在做全量重算，理论冷热交错下命中率暴跌至 $\approx 1/8 = 12.5\%$**（在有限 KV 显存下，多租户前缀还会互相把刚缓存的块淘汰出 LRU 池，引发缓存抖动 Thrashing）。

反过来，如果走向另一个极端——**严格前缀哈希（Strict Prefix Hash）**，把同一个前缀永远锁死到同一个副本上，又会发生什么？用 [04.07](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md) 的 **Little 定律**一算就露馅了：

- 假设单条请求生成 `256` tokens，每步 Decode 耗时 `20 ms`，那么一条请求从首字到结束的 Decode 驻留时间为 $T_{\text{decode}} = 256 \times 0.02\text{ s} = 5.12\text{ s}$。
- 若单副本最大并发槽位（受 ITL 与 KV 预算约束）为 $B_{\max} = 24$，则**单副本可持续稳态吞吐上限**只有：
  $$\lambda_{\max,\text{replica}} = \frac{B_{\max}}{T_{\text{decode}}} = \frac{24}{5.12\text{ s}} \approx 4.69\text{ req/s}.$$
- 整个 8 副本集群的总容量是 $8 \times 4.69 = 37.5\text{ req/s}$。当前全集群总流量 `24.0 req/s`（仅占集群容量的 `64%`，看起来绰绰有余！）。
- 但若热门租户 0 占了 `40%` 的流量，它独自就产生 $24.0 \times 40\% = 9.6\text{ req/s}$——**足足是单副本稳态极限 `4.69 req/s` 的 `2.05` 倍**！严格前缀哈希把这 `9.6 req/s` 死锁到同一个副本上，该副本每秒净积压 `9.6 - 4.69 = 4.91` 条请求，队列在几秒内就会无界膨胀！

这就是 Preble 论文（Srivatsa et al., ICLR 2025, `arXiv:2407.00023`）揭示的分布式推理核心矛盾：**缓存亲和（Exploitation）与负载均衡（Exploration）的根本冲突**。正确解法不是二选一，而是**有界负载溢出（Bounded-Load Spillover）**：当热点副本的排队等待 + KV 压力代价超过“去冷副本重算一次 `4,096` tokens 前缀”的一次性代价（`292.6 ms`）时，路由器主动把超额流量溢出到第 2 台空闲副本，在集群中按需复制出 **2 份而非 1 份或 8 份**热前缀！

### 2.2 为什么 `nvidia-smi` GPU 利用率是糟糕的 LLM 扩缩容指标？

> **初学者常见误区澄清 2**：传统运维习惯看 `nvidia-smi` 的 `GPU-Util`（即 NVML 在过去采样窗口内“至少有一个 CUDA Kernel 在 GPU 上运行的时间占比”）。但在 LLM 推理中，这个数字会从**两个完全相反的方向撒谎**：
>
> 1. **假满载（Decode 带宽受限虚高）**：Decode 阶段每步只算少量 token，严重受 HBM 带宽限制（见 [04.01](../../04-inference-serving/01-prefill-decode-kv-cache/README.md)）。哪怕当前 batch 只有 `8`（远低于该卡在 ITL SLO 下能承载的 `32` 并发，实际 Goodput 仅用到 `25%`），GPU 只要每个毫秒都在不停搬运权重执行 GEMV，`nvidia-smi` 照样显示 **`95%` GPU-Util**！按它扩容会白白多开 3 倍机器。
> 2. **假空闲（KV Cache 显存枯竭漏报）**：面对 `16k–32k` 长上下文请求，只要并发数达到显存池上限，`vllm:kv_cache_usage_perc` 就冲上 `92%+`，引擎不得不把正在生成的请求**抢占（Preempt）**退回等待队列甚至重算（`vllm:num_preemptions_total` 飙升），新请求在 `waiting` 队列越排越长；但此时因为批次被显存卡得很小，SM 算力利用率或聚合 `GPU-Util` 可能只有 **`35%`**！按 GPU 利用率扩容完全看不见这场即将到来的 OOM／抢占雪崩。

因此，生产级 LLM 扩缩容（如 AIBrix `arXiv:2504.03648` 中的 KPA／APA 与 vLLM Production Stack）必须盯紧引擎原生暴露的四组 **SLO 领先指标**：

| 指标类别 | vLLM V1 指标名称 | 为什么比 `GPU-Util` 靠谱 |
| --- | --- | --- |
| **KV 容量水位** | `vllm:kv_cache_usage_perc` | 直接反映物理分页 KV 块池的已用比例（范围 `0.0–1.0`）；超过 `0.70–0.80` 即逼近抢占悬崖 |
| **排队拥塞深度** | `vllm:num_requests_waiting`（细分 `capacity` vs `deferred`） | 直接度量进不了执行批次的积压请求数；区分“真缺算力／KV 容量”与“等异步 KV 传输／LoRA” |
| **SLO 延迟实测** | `vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds` | 直接对齐业务合同的 TTFT 与 ITL 分位数（P95／P99） |
| **故障前兆与缓存效率** | `vllm:num_preemptions_total`、`vllm:prefix_cache_hits` / `queries` | `preemptions > 0` 是 KV 过载的硬红灯；命中率骤降提示路由失效或缓存池太小 |

### 2.3 冷启动物理常数与单百万 Token 成本账本

扩缩容能不能真正省钱，还受制于一个硬物理约束：**单副本冷启动时间 $T_{\text{cold}}$**。对一个 70B BF16 模型（权重约 `140 GB`，4×H100 TP4 部署）：

- **从对象存储冷拉取**：以 `2 GB/s` 有效拉取速率下载权重需 `140 / 2 = 70 s`，容器启动 + PyTorch／NCCL TP 组初始化需 `15 s`，CUDA Graph 多 batch 形状捕获（见 [03.01](../../03-compiler-runtime-and-memory/01-cuda-graph-replay/README.md)）需 `25 s`，合计 **`110 s`**。
- **本地 NVMe／Host DRAM 预热缓存**（ServerlessLLM, OSDI 2024, `arXiv:2401.14351` 的核心思路）：通过顺序化 Checkpoint 布局与多级本地存储以 `20 GB/s` 搬运权重仅需 `140 / 20 = 7 s`，叠加预热容器快速初始化 `5 s` 与精简／预缓存图捕获 `6 s`，合计仅 **`18 s`**（加速 `6.1×`）。

理解了路由命中率 $h$ 与昼夜利用率 $U$，我们就可以写出透明的**单百万 Token 单位经济公式**。设单副本含 $G$ 张 GPU，单卡小时费率为 $P_{\text{gpu}}$（`$/GPU-hr`，下文统一用 `$3.50/GPU-hr` 作为**参数化示例费率**，不代表实时云商报价），则单副本每秒算力成本为：

$$
C_{\text{rep,s}} = \frac{G \cdot P_{\text{gpu}}}{3600} \quad [\$/\text{s}].
$$

设单副本在满足 SLO 的前提下，有效 Prefill 吞吐为 $R_P$（`tok/s`）、有效 Decode 吞吐为 $R_D$（`tok/s`），PD 分离带来的有效 SLO Goodput 增益倍数为 $g_{\text{pd}} \ge 1$，集群 24 小时平均计费利用率为 $U \in (0, 1]$，前缀缓存命中率为 $h \in [0, 1]$。则每处理 1 个输入 Token 与 1 个输出 Token 摊销的有效副本秒数分别为：

$$
t_{\text{in,eff}} = \frac{1 - h}{R_P \cdot g_{\text{pd}} \cdot U}, \qquad
t_{\text{out,eff}} = \frac{1}{R_D \cdot g_{\text{pd}} \cdot U}.
$$

由此立刻得到**每百万输入 Token 成本**、**每百万输出 Token 成本**与单条请求（含 $N_{\text{in}}$ 输入 + $N_{\text{out}}$ 输出 Token）的**综合每百万 Token 成本**：

$$
\text{Cost}_{\text{in,1M}} = 10^6 \cdot t_{\text{in,eff}} \cdot C_{\text{rep,s}}, \qquad
\text{Cost}_{\text{out,1M}} = 10^6 \cdot t_{\text{out,eff}} \cdot C_{\text{rep,s}},
$$

$$
\text{Cost}_{\text{blend,1M}} = \frac{N_{\text{in}} \cdot \text{Cost}_{\text{in,1M}} + N_{\text{out}} \cdot \text{Cost}_{\text{out,1M}}}{N_{\text{in}} + N_{\text{out}}}.
$$

> **初学者常见误区澄清 3**：把输出与输入单价相除，所有公共因子 $C_{\text{rep,s}}$、$g_{\text{pd}}$、$U$ 全部消掉，只剩一个极其干净的物理比值：
> $$\frac{\text{Cost}_{\text{out,1M}}}{\text{Cost}_{\text{in,1M}}} = \frac{R_P}{R_D \cdot (1 - h)}.$$
> 哪怕不开前缀缓存（$h=0$），由于 Prefill 是计算密集型并行矩阵乘（例如 $R_P = 12{,}000\text{ tok/s}$），而 Decode 是访存密集型自回归逐 token 读全量权重与 KV（例如 $R_D = 2{,}400\text{ tok/s}$），**输出 Token 消耗的 GPU-秒天然就是输入 Token 的 `12,000 / 2,400 = 5.0` 倍**！这就是公有云 LLM API 输出定价比输入高 `3×–5×` 的硬物理根源。而一旦开启 KV 感知路由把前缀命中率做到 $h = 80\%$，输入只需重算 `20%`，输出／输入成本比进一步拉大到 **`25.0` 倍**——这正是各大厂商能给“命中缓存的输入 Token”提供 `75%–90%` 折扣，却无法对输出 Token 同等降价的数学原因。

---

## 3. 用具体例子走一遍

先把数据面路由、控制面扩缩容和成本面账本的完整闭环画成架构图（图源归档于 [figures/kv-routing-autoscaling-cost-loop.mmd](figures/kv-routing-autoscaling-cost-loop.mmd)）：

```mermaid
flowchart TB
  CLIENT["多租户客户端请求 (RAG / 多轮对话 / Agent)"] --> GATEWAY["KV 感知网关 (llm-d / AIBrix / SGLang Router)"]

  subgraph ROUTING["1. 数据面：KV 感知 + 负载均衡路由 (Preble E2 / 代价打分)"]
    INDEX["全局前缀块哈希索引 (BlockHash → Replica Set)"]
    SCORER["综合代价打分: alpha*重算Prefill + beta*排队等待 + gamma*KV压力与溢出"]
    INDEX --> SCORER
  end

  GATEWAY --> SCORER
  SCORER -->|"命中且未过载: 复用前缀 KV"| R0["vLLM 副本 0 (Paged KV Pool + Prefix Cache)"]
  SCORER -->|"热点溢出: 复制第 2 份热前缀"| R1["vLLM 副本 1 (Paged KV Pool + Prefix Cache)"]
  SCORER -->|"冷前缀均衡分发"| RN["vLLM 副本 R-1 (Paged KV Pool + Prefix Cache)"]

  R0 -. "ZMQ PUB/ROUTER: BlockStored / BlockRemoved / AllBlocksCleared" .-> INDEX
  R1 -. "ZMQ KVEventBatch (无张量载荷, 仅元数据)" .-> INDEX
  RN -. "/kv_event_sources 发现端点" .-> INDEX

  subgraph CONTROL["2. 控制面：SLO 可观测指标与弹性扩缩容闭环"]
    PROM["Prometheus 指标采集: kv_cache_usage_perc / num_requests_waiting / TTFT / ITL / num_preemptions_total"]
    HPA["LLM 专属扩缩容控制器 (前瞻水位 70% + 快速扩容 + 300s 缩容冷却)"]
    WARM["本地 NVMe / Host DRAM 权重缓存 + 预热容器 (冷启动 110s → 18s)"]
    DRAIN["优雅缩容摘流 (/health_generate 503 + 30s Drain 等待 Decode 完成)"]
    PROM --> HPA
    HPA -->|"扩容: 避开慢冷启动雪崩"| WARM
    HPA -->|"缩容: 零断流回收闲置 GPU"| DRAIN
  end

  R0 --> PROM
  R1 --> PROM
  RN --> PROM
  WARM -->|"新副本就绪加入路由池"| GATEWAY
  DRAIN -->|"先摘流后终止 Pod"| GATEWAY

  subgraph COST["3. 单位经济模型 ($/1M Tokens 成本账本)"]
    ECON["单百万 Token 成本 = (GPU单价 * GPU小时) / (有效 Goodput * 集群利用率)"]
    LEVERS["四大降本杠杆: 路由保命中 + 快扩容提利用率 + FP8 降卡数 + PD 分离提 Goodput"]
    ECON --> LEVERS
  end

  PROM --> ECON
  HPA --> ECON
```

下面我们用本节配套 CPU 仿真代码（全部结果来自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）把三个环节的真实数字完整走一遍。

### 3.1 算例 A：8 副本偏态 RAG 集群的四种路由策略对决

实验配置（与练习一完全一致）：`8` 个副本，块大小 `16` tokens，单副本有限分页 KV 池 `2,048` blocks（`32,768` tokens 容量），`prefill_tokens_per_s = 14,000`，`decode_step_ms = 20 ms`，`max_active_requests = 24`，业务 SLO `TTFT <= 800 ms`。连续注入 `240` 条多租户请求（到达率 `24.0 req/s`，共 `12` 个租户，热门租户 0 占 `40%` 即 `96` 条，每条含 `4,096` tokens 共享前缀 + `512` tokens 新提问 + `256` tokens 输出）。

KV 感知负载均衡路由为每个候选副本 $r$ 计算综合代价分数（越低越优）：

$$
\text{score}(r) = \alpha \cdot T_{\text{prefill,unmatched}}(r) + \beta \cdot W_{\text{queue}}(r) + \gamma \cdot u_{\text{kv}}(r) + 4\gamma \cdot \max\!\big(0,\; u_{\text{kv}}(r) - \theta_{\text{spill}}\big),
$$

本算例取 $\alpha = 1.0$、$\beta = 1.3$、$\gamma = 500\text{ ms}$、溢出阈值 $\theta_{\text{spill}} = 0.78$。四种策略在同一条请求流上的仿真结果如下（来源：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 路由策略 | 前缀命中率 | 省去 Prefill Tokens | 副本负载不均度（`max/mean`） | 峰值单副本排队 | KV 块 LRU 淘汰数 | P50 TTFT（ms） | P99 TTFT（ms） | TTFT SLO 达成率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | `60.46%` | `668,672` | `1.00` | `12` | `7,568` | `536.4` | `5,550.5` | `51.3%` |
| `least_kv_loaded` | `58.56%` | `647,680` | `1.23` | `7` | `8,944` | `898.9` | `4,892.2` | `48.3%` |
| `strict_prefix_hash` | **`84.44%`** | `933,888` | **`4.63`** | **`97`** | `0` | `3,137.6` | **`22,697.0`** | `32.1%` |
| `kv_aware_load_balanced` | **`82.59%`** | `913,408` | **`1.57`** | **`2`** | **`0`** | **`36.6`** | **`329.1`** | **`100.0%`** |

观察这组数字背后正在发生的物理过程：

1. **`round_robin` 为什么崩了？** 请求计数完美均匀 `[30, 30, 30, 30, 30, 30, 30, 30]`，但每个副本都被迫轮流缓存全部 12 个租户的 `256` 块前缀（总需求 `3,072` blocks 远超单副本 `2,048` blocks 上限），触发 `7,568` 次叶先于根（Leaf-before-Root）的 LRU 淘汰！即便高频租户 0 与头部 Zipf 租户在各副本保留了部分缓存把平均命中率撑到 `60.46%`，大量失配请求仍频繁触发 `329 ms` 全量 Prefill，单副本峰值排队拉到 `12` 条，P99 TTFT 恶化至 `5.55 s`，SLO 达成率仅 `51.3%`。
2. **`least_kv_loaded` 为什么还是不行？** 它盯紧排队与活跃 KV 占用，负载不均度压到 `1.23`，但因为完全无视前缀归属，把热门前缀反复打散到冷副本，命中率反而低至 `58.56%`、淘汰 `8,944` 块，P99 TTFT 仍高达 `4.89 s`，SLO 仅 `48.3%`。
3. **`strict_prefix_hash` 为什么一骑绝尘却惨败？** 命中率最高（`84.44%`）且零淘汰，但哈希分布 `[0, 64, 6, 8, 4, 139, 9, 10]` 把热门租户 0（96 条）连同碰撞冷租户（43 条）全砸进了副本 5（`139/240` 条，`4.63×` 均值），而副本 0 挂零！副本 5 瞬间撞上 `4.69 req/s` 的 Little 定律并发墙，真实排队峰值积压到 **`97` 条**，P50 飙至 `3.14 s`、P99 爆炸到 **`22.70 s`**，SLO 达成率跌到垫底的 `32.1%`。
4. **`kv_aware_load_balanced` 怎样破局？** 查看它的副本分布：`[43, 27, 42, 23, 47, 18, 20, 20]`。当首发副本承接热门租户 0 并开始累积排队等待时，代价函数自动判定“继续排队等热副本比去空闲副本一次性重算 `292.6 ms` 前缀更贵”，于是**自动将租户 0 溢出复制到另外两台较空闲副本（在 8 副本中按需维持 3 份热拷贝）**！结果它几乎完整保住了前缀命中率（`82.59%`，与严格哈希仅差 `1.85%`），淘汰数为 `0`，峰值排队压到仅 `2` 条，P50 TTFT 直降到单次增量 Prefill 理论下限 `36.6 ms`，P99 TTFT 压到 `329.1 ms`（仅冷租户首次预热一次全量 Prefill），**SLO 达成率跃升至 `100.0%`**！

### 3.2 算例 B：24 小时潮汐 + 3× 突发下的冷启动与自动扩缩容对决

设某 70B BF16（4×H100 TP4）集群的 24 小时昼夜波形在凌晨 03:00 谷底 `12 QPS` 与下午 15:00 峰值 `48 QPS` 之间按余弦起伏（日内峰谷比 `4:1`），且在上午 09:00（基线 `30 QPS`）突发一场持续 `15` 分钟的 **`3×` 流量洪峰（`90 QPS`）**。单副本 SLO 承载上限为 `4.5 QPS`（即 `90 QPS` 峰值需 `20–21` 个就绪副本），SLO 容忍最大排队等待 `1.0 s`，平均 Decode 驻留时长 `5.0 s`。

在 `10 s` 离散控制步长（按每步区间终点 `time_s + step_dt` 执行扩缩容动作、精确计费完整冷启动与排水时长）下运行 24 小时仿真（总到达约 `2,647,048` 条请求），三种扩缩容方案的对比结果如下（来源：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 扩缩容策略 | 冷启动耗时 | 目标水位 / 排水 | 24h 总计费 GPU-时 | 平均利用率 | 峰值排队（req） | 最大排队等待（s） | SLO 违约请求数（比例） | 缩容强制断流估算 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_peak_21_replicas` | `—` | 固定 `21` 副本 | `2,016.0` | `32.42%` | `0.0` | `0.00` | `0`（`0.00%`） | `0.0` |
| `reactive_slow_cold_start_110s` | **`110 s`** | 水位 `85%` / 无排水（`0 s`） | `835.5` | `78.23%` | **`7,350.1`** | **`180.72`** | **`56,542`（`2.14%`）** | **`301.4` 条** |
| `proactive_warm_cache_20s` | **`20 s`** | 水位 `70%` + 斜率前瞻 / `30 s` 排水 | **`989.7`** | **`66.04%`** | **`1,351.2`** | **`30.03`** | **`9,018`（`0.34%`）** | **`0.0` 条** |

这组对照直接回答了生产运维最关心的三个问题：

1. **为什么静态按峰值部署极其烧钱？** 即使日内正常峰谷比只有 `4:1`，但只要必须扛住上午 09:00 短暂 15 分钟的 `3×` 洪峰，静态部署就得全天 24 小时常驻 `21` 副本（`84` 卡 × `24 h = 2,016 GPU-hrs`），全天平均利用率低至 **`32.42%`**（有三分之二的昂贵 GPU 算力在夜里和正常时段空转）。
2. **为什么慢冷启动（`110 s`）的反应式 HPA 会制造“队列海啸”？** 09:00 突发 `90 QPS` 时，反应式 HPA 手里只留着 `85%` 高水位下的 `8–9` 个就绪副本（`~36–40.5 QPS` 吞吐）。在漫长的 `110 s` 冷启动窗口里，集群每秒净欠账 `~50` 条请求，队列滚雪球般飙到 **`7,350` 条**，最大排队等待 **`180.72 s`**，哪怕 `110 s` 后新副本全到位，消化这座队列大山还要额外再坏几分钟，最终打坏 **`56,542` 条**用户请求；更糟的是缩容时未做优雅排水（`0 s`），硬杀 Pod 截断了约 `301.4` 条正在输出的流式回复！
3. **为什么“本地预热缓存（`20 s`）+ 前瞻余量（`70%`）+ 非对称冷却（`10 s` 扩 / `300 s` 缩）+ 优雅排水（`30 s`）”是工程最优解？** 它比静态峰值省下 **`50.9%` 的 GPU-时**（`2,016.0 -> 989.7 GPU-hrs`，利用率翻倍至 `66.04%`），同时把洪峰 SLO 违约请求压低 **`6.27×`**（`56,542 -> 9,018`）、最大排队等待压低 **`6.0×`**（`180.72 s -> 30.03 s`），冷启动期间白交费的 GPU-时仅 `0.60 GPU-hrs`、优雅排水开销仅 `0.83 GPU-hrs`（合计占总账单仅 `0.14%`），却换来了 **0 条断流**！

### 3.3 算例 C：单百万 Token（`$/1M tokens`）逐层降本账本

采用**参数化示例费率** `P_gpu = $3.50/GPU-hr`（H100 级云上示例单价，非实时报价），目标工作负载为 `4,096` 输入 + `256` 输出 Token 的 70B 推理服务。注意利用率口径：算例 B 中因为必须额外扛住 09:00 的 `3×` 突发洪峰，静态峰值部署利用率被压到 `32.42%`（快速扩缩容 `66.04%`）；在算例 C 的标准成本对比表中，我们采用不含极端洪峰的常规 `4:1` 平滑昼夜潮汐代表值——静态部署平均利用率 **`45%`** 对比快速自动扩缩容 **`72%`**——按“裸 BF16 静态部署 → 开启快速扩缩容 + 80% 前缀缓存 → 切换 FP8 TP2 量化 → 叠加 PD 分离（`1.20×` SLO Goodput 增益）”四步逐层核算（来源：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 演进阶段（70B 模型，示例费率 `$3.50/GPU-hr`） | 副本卡数与小时费 | 有效 Prefill / Decode（`tok/s/rep`） | 命中率 $h$ / 利用率 $U$ / $g_{\text{pd}}$ | 输入成本（`$/1M`） | 输出成本（`$/1M`） | 输出／输入比 | 综合成本（`$/1M`） | Prefill / Decode 成本占比 | 单卡有效 Goodput（`tok/s/GPU`） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1. BF16 静态 + 无缓存 | `4` 卡（`$14/h`） | `12,000 / 2,400` | `0% / 45% / 1.0×` | `$0.7202` | `$3.6008` | `5.0×` | **`$0.8896`** | `76.2% / 23.8%` | `1,092.9` |
| 2. + 快速扩缩容 + 80% 前缀缓存 | `4` 卡（`$14/h`） | `12,000 / 2,400` | `80% / 72% / 1.0×` | `$0.0900` | `$2.2505` | `25.0×` | **`$0.2171`** | `39.0% / 61.0%` | `4,478.0` |
| 3. + FP8 量化（TP4 → TP2） | `2` 卡（`$7/h`） | `14,000 / 2,800` | `80% / 72% / 1.0×` | `$0.0386` | `$0.9645` | `25.0×` | **`$0.0930`** | `39.0% / 61.0%` | `10,448.8` |
| 4. + PD 分离（消除 P/D 干扰） | `2` 卡（`$7/h`） | `14,000 / 2,800` | `80% / 72% / 1.2×` | **`$0.0322`** | **`$0.8038`** | `25.0×` | **`$0.0775`** | `39.0% / 61.0%` | **`12,538.5`** |

手算复核第 1 行与第 2 行（确认公式无黑盒）：
- 第 1 行：$C_{\text{rep,s}} = 14 / 3600 = \$0.0038889/\text{s}$。每百万输入耗时 $10^6 / (12000 \times 0.45) = 185.185\text{ s}$，乘以每秒费用得 **`$0.7202 / 1M`**；每百万输出耗时 $10^6 / (2400 \times 0.45) = 925.926\text{ s}$，乘以每秒费用得 **`$3.6008 / 1M`**；加权综合 $(4096 \times 0.7202 + 256 \times 3.6008) / 4352 = \mathbf{\$0.8896 / 1M}$。
- 第 2 行：集群利用率从 `45%` 升至 `72%`（成本除以 `1.6`），同时前缀缓存砍掉 `80%` Prefill 计算（输入成本再除以 `5`），于是输入成本直降 `8×` 至 **`$0.0900 / 1M`**，综合成本直降 `4.1×` 至 **`$0.2171 / 1M`**！而且请特别注意倒数第二列的变化：**系统成本主矛盾发生了反转——Prefill 占比从 `76.2%` 跌到 `39.0%`，Decode 占比从 `23.8%` 跃升至 `61.0%`**！此时再拼命压榨 Prefill 算力边际收益已经很低，下一步最值钱的杠杆变成了减少卡数与提升 Decode 带宽效率的 **FP8 量化**（见 [08.04](../../08-quantization/04-fp8-quantization-and-scaling/README.md)）和 **PD 分离**（见 [04.08](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)），四管齐下最终将综合成本从 `$0.8896` 压缩至 **`$0.0775 / 1M tokens`（降幅 `11.48×`）**！

---

## 4. 从原理走到当前代码

前面的架构图提出了三个必须落到真实源码的问题：
1. 外部网关（`llm-d`／`AIBrix`／`SGLang Router`）怎么在不搬运庞大 KV 张量的前提下，实时知道哪个副本缓存了哪些前缀块、又淘汰了哪些块？
2. 扩缩容控制器该去哪里拉取准确区分“真缺容量”和“等待异步传输”的 KV 水位、排队深度与 TTFT／ITL／抢占指标？
3. 副本在冷启动加载或休眠缩容时，负载均衡器靠什么接口避免把流量发给未就绪或正在排水的 Pod？

以下全部追踪自 **`vllm-project/vllm`** 固定 commit **`16463f0f386fe6260fb6c0c037f28f687c8a122b`**（`origin/main`，核验时间 `2026-12-02T17:43:00+08:00`，许可证与原文摘录归档于 [evidence/upstream/vllm/SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)）。

### 4.1 问题 1：vLLM V1 怎样向外部网关推送轻量级 KV 事件流？

**设计要点**：千万不要让路由器去轮询每台推理机“你显存里有哪些前缀”，也不要在路由层复制 KV 张量。vLLM 采用**异步发布—订阅（ZMQ PUB）+ 断线重放（ZMQ ROUTER Replay）**协议，只广播极轻量的块哈希与生命周期事件。

1. **配置入口与传输开关**（[`vllm/config/kv_events.py#L10-L78`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/config/kv_events.py#L10-L78)，本地摘录 [config-kv_events.py-L1-L78.txt](evidence/upstream/vllm/config-kv_events.py-L1-L78.txt)）：
   - `KVEventsConfig` 继承 `PublisherConfig`，由 `enable_kv_cache_events: bool = False` 控制总开关；默认 `endpoint = "tcp://*:5557"`，并提供 `replay_endpoint`（默认 `None`）、`buffer_steps = 10_000` 与 `hwm = 100_000`。当开关关闭时，`__post_init__` 自动解析为 `publisher = "null"`（零额外开销）。
2. **三大事件载荷结构**（[`vllm/distributed/kv_events.py#L32-L151`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_events.py#L32-L151)，本地摘录 [distributed-kv_events.py-L32-L151.txt](evidence/upstream/vllm/distributed-kv_events.py-L32-L151.txt)）：
   - 所有事件基于 `msgspec.Struct(omit_defaults=True, gc=False, tag=True)` 零拷贝风格序列化，打包进 `KVEventBatch(ts, events, data_parallel_rank)`：
     - `BlockStored`：携带 `block_hashes`、`parent_block_hash`（串起前缀链！）、`token_ids`、`block_size`、`medium`（`GPU`／`CPU`／`STORAGE`）、`lora_name`、`extra_keys`（含 LoRA、多模态摘要与 `cache_salt` 防跨租户碰撞，衔接 [04.06](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)）、`group_idx` 与 `locality`。**完全不含任何浮点 KV 张量**。
     - `BlockRemoved`：块被 LRU 淘汰时仅需广播 `block_hashes`、`medium`、`group_idx`、`locality`，让网关及时把失效前缀从全局索引删掉，避免路由命中“幽灵缓存”。
     - `AllBlocksCleared`：当权重更新或 `reset_prefix_cache()` 清空整池时一次通知全量失效。
3. **事件产生与后台 ZMQ 线程发送**（[`vllm/v1/core/block_pool.py#L350-L396`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/block_pool.py#L350-L396)、[`#L626-L640`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/block_pool.py#L626-L640)、[`#L913-L961`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/block_pool.py#L913-L961)；[`vllm/v1/core/sched/scheduler.py#L2800-L2822`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/sched/scheduler.py#L2800-L2822)；[`vllm/distributed/kv_events.py#L319-L551`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_events.py#L319-L551)）：
   - `BlockPool` 在新写满块（`cache_full_blocks`）、复用已有前缀块（`emit_cached_block_events`）、淘汰缓存块（`_emit_block_removed_events`）与重置缓存（`reset_prefix_cache`）时，仅把轻量事件追加进内存列表 `self.kv_event_queue`。
   - `Scheduler` 在步末原子取走事件（`take_events()`），连同外部 `KVConnector` 事件一起封装为 `KVEventBatch`，调用 `self.kv_event_publisher.publish(batch)` 投递到线程队列，绝不阻塞主推理调度循环。
   - `ZmqEventPublisher._publisher_thread` 在后台守护线程用 `msgspec.msgpack.Encoder` 编码，附带 8 字节大端单调递增序号 `seq` 经 `PUB` 套接字发出，同时写入环形缓冲 `self._buffer`（容量 `buffer_steps`）。若网关短暂重启发现序号断档，只需向 `replay_endpoint`（`ROUTER` 套接字）发一个 8 字节起始序号，`_service_replay` 便会流式补发缺失批次并以 `END_SEQ = -1` 收尾！在多 Data Parallel 副本模式下，`offset_endpoint_port` 自动按 `data_parallel_rank` 递增端口号，并通过 HTTP 路由 `GET /kv_event_sources`（[`vllm/entrypoints/serve/instrumentator/basic.py#L59-L63`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/entrypoints/serve/instrumentator/basic.py#L59-L63)）暴露给外部控制面自动发现。

```python
# 摘自 vllm/distributed/kv_events.py#L517-L525 (16463f0f)
seq = next(self._seq_gen)
payload = self._pack.encode(event)
seq_bytes = seq.to_bytes(8, "big")
self._pub.send_multipart((self._topic_bytes, seq_bytes, payload))
self._buffer.append((seq, payload))
```

### 4.2 问题 2：vLLM V1 怎样计算并暴露扩缩容所需的 Prometheus 指标？

追踪从调度器内部状态到 `/metrics` 暴露的完整链路：

1. **KV 池使用率定义**（[`vllm/v1/core/block_pool.py#L937-L948`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/block_pool.py#L937-L948)，本地摘录 [block_pool.py-L875-L961.txt](evidence/upstream/vllm/block_pool.py-L875-L961.txt)）：
   - `BlockPool.get_usage()` 专门扣除保留的 `null_block`（`total_gpu_blocks = self.num_gpu_blocks - 1`），返回 `1.0 - (self.get_num_free_blocks() / total_gpu_blocks)`（范围 `[0.0, 1.0]`）。注意：未被引用的前缀缓存块仍留在 `free_block_queue` 中等待按需淘汰，所以 `kv_cache_usage_perc` 度量的是**真正被活跃请求钉住（pinned）的不可抢占容量压力**，不会因为缓存热前缀而误报“100% 满载”——这是一个极其关键的实现细节！
2. **调度器与迭代统计快照**（[`vllm/v1/metrics/stats.py#L226-L359`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/metrics/stats.py#L226-L359)、[`#L500-L660`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/metrics/stats.py#L500-L660)，本地摘录 [metrics-stats.py-L226-L359.txt](evidence/upstream/vllm/metrics-stats.py-L226-L359.txt) 与 [metrics-stats.py-L500-L660.txt](evidence/upstream/vllm/metrics-stats.py-L500-L660.txt)）：
   - `SchedulerStats` 区分 `num_waiting_reqs`（因算力／KV 容量不足排队）与 `num_skipped_waiting_reqs`（因 LoRA 配额、异步 KV 传输或临时阻塞被延迟），同时记录 `num_preempted_reqs`、`kv_cache_usage` 与 `prefix_cache_stats`。
   - `IterationStats.update_from_output` 在请求首字吐出时计算 `first_token_latency = iteration_timestamp - req_stats.arrival_time` 写入 `time_to_first_tokens_iter`，后续每步计算 `itl = engine_core_timestamp - req_stats.last_token_ts` 写入 `inter_token_latencies_iter`；请求结束时 `update_from_finished_request` 拆解出 `queued_time`、`prefill_time`、`decode_time` 与 `mean_time_per_output_token`。
3. **Prometheus 指标注册与多进程聚合**（[`vllm/v1/metrics/loggers.py#L541-L1005`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/metrics/loggers.py#L541-L1005)、[`#L1152-L1345`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/metrics/loggers.py#L1152-L1345) 与 [`vllm/v1/metrics/prometheus.py#L17-L54`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/metrics/prometheus.py#L17-L54)，本地摘录 [metrics-loggers.py-L538-L834.txt](evidence/upstream/vllm/metrics-loggers.py-L538-L834.txt)、[metrics-loggers.py-L941-L1005.txt](evidence/upstream/vllm/metrics-loggers.py-L941-L1005.txt)、[metrics-loggers.py-L1152-L1348.txt](evidence/upstream/vllm/metrics-loggers.py-L1152-L1348.txt) 与 [metrics-prometheus.py-L1-L82.txt](evidence/upstream/vllm/metrics-prometheus.py-L1-L82.txt)）：
   - `PrometheusStatLogger` 注册并实时更新以下核心指标：
     - Gauge：`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:num_requests_waiting_by_reason`（标签 `reason="capacity"` / `"deferred"`）、`vllm:kv_cache_usage_perc`；
     - Counter：`vllm:num_preemptions`、`vllm:prefix_cache_queries`、`vllm:prefix_cache_hits`、`vllm:prompt_tokens_cached_by_source`（按 `device`/`host`/`disk`/`p2p` 分层统计缓存来源）、`vllm:generation_tokens`（注：`prometheus_client.Counter` 在 `/metrics` 文本导出时会自动为所有 Counter 名称追加 `_total` 后缀，因此在 PromQL 中查询为 `vllm:num_preemptions_total`、`vllm:prefix_cache_hits_total` 等）；
     - Histogram：`vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds`、`vllm:request_queue_time_seconds`。
   - 当 API Server 采用多 Worker 进程部署时，`prometheus.py` 通过 `PROMETHEUS_MULTIPROC_DIR` 与 `MultiProcessCollector` 聚合跨进程指标，且所有 Gauge 均标注 `multiprocess_mode="mostrecent"` 防止多进程重复累加队列数。

### 4.3 问题 3：就绪探针与缩容优雅摘流怎么联动？

在扩缩容生命周期中，最危险的瞬间是“Pod 进程刚拉起但权重还没加载／CUDA Graph 还没捕获完”以及“缩容发了 `SIGTERM` 或进入休眠但网关还在往里灌新请求”。

vLLM 在 Python FastAPI 端（[`vllm/entrypoints/serve/instrumentator/health.py#L24-L71`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/entrypoints/serve/instrumentator/health.py#L24-L71)，本地摘录 [health.py-L1-L71.txt](evidence/upstream/vllm/health.py-L1-L71.txt)）与 Rust 服务端（[`rust/src/server/src/routes/health.rs#L18-L111`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/rust/src/server/src/routes/health.rs#L18-L111)，本地摘录 [health.rs-L1-L111.txt](evidence/upstream/vllm/health.rs-L1-L111.txt)）同时实现了两层探针：

- **`GET /health`（存活探针 Liveness）**：检查 `client.check_health()`，仅在引擎进程死亡（`EngineDeadError`）时返回 `503`。
- **`GET /health_generate?timeout_s=20.0`（生成就绪探针 Readiness）**：端到端探查所有 Engine Rank 是否真正具备执行模型前向推理的能力；在 Rust 实现中明确区分 5 种 `503` 不可服务原因：`engine_dead`、`sleeping`（引擎已进入省电／权重卸载休眠态）、`probe_timeout`（某个 rank 卡死超时）、`probe_failed` 与 `remote_not_serving`。

工程上结合 K8s 生命周期的标准缩容顺序必须是：
1. 控制面先让该副本的 Readiness 探针转 `503`（或通过 `preStop` Hook + 网关摘流通知），停止路由任何**新请求**；
2. 保持已有 HTTP／SSE 长连接存活至少 `graceful_drain_s`（例如 `30–60 s`，大于 P99 单请求 Decode 时长），等待 `vllm:num_requests_running` 归零；
3. 确认在途 Decode 流全部自然结束后，再向引擎发 `SIGTERM` 终止容器并释放 GPU。

### 4.4 三篇核心论文与当前实现对照

| 论文 | 核心机制 | 与当前 vLLM / 生产控制面的主要差异 |
| --- | --- | --- |
| **Preble**（ICLR 2025, `arXiv:2407.00023`） | 全局前缀树 + E2（利用缓存 vs 负载溢出探索）调度算法 | 论文为一体化调度原型；现代生产栈拆分为“vLLM 推送 ZMQ `KVEventBatch` + 外部网关维护全局前缀哈希索引并打分” |
| **ServerlessLLM**（OSDI 2024, `arXiv:2401.14351`） | 顺序化 Checkpoint 格式、本地 NVMe／Host DRAM + `O_DIRECT` 多级加载（LLaMA-2-70B 较 Safetensors 快 `4.7×`）、令牌级热迁移 | 生产 K8s 集群通常优先落地本地 NVMe／DRAM 预热缓存与 `safetensors` 并发直读；跨节点无感热迁移（不中断长流）仍需网关与引擎深度配合 |
| **AIBrix**（`arXiv:2504.03648`） | Envoy 扩展 LLM Gateway + 面向队列／KV 指标的 KPA／APA 扩缩容 + 异构 GPU 成本优化 | 证明了将路由、指标扩缩容与异构算力规划放在统一控制面中的必要性；本节练习将其抽象为可复算的 CPU 仿真模型 |

---

## 5. 工程上怎样选择与验证

### 5.1 路由、扩缩容与降本方案选型矩阵

| 决策维度 | 推荐默认策略 | 核心收益来源 | 代价与风险 | 失效条件／慎用场景 |
| --- | --- | --- | --- | --- |
| **多副本路由** | **KV 感知 + 排队与 KV 压力联合打分（含溢出阈值）** | 保住 `~80%+` 前缀命中同时自动多拷贝热点前缀 | 需部署网关订阅 ZMQ KV 事件流，并调优 $\alpha/\beta/\gamma$ | 几乎无共享前缀的一次性短请求（此时退化为普通最少排队即可） |
| **扩缩容信号** | **`kv_cache_usage_perc` + `waiting_by_reason{reason="capacity"}` + P95 TTFT／ITL** | 精准反映容量瓶颈，避开 `GPU-Util` 假满载与假空闲 | 需配置 Prometheus Adapter／KEDA 或专属控制面（AIBrix／KPA） | 把 `reason="deferred"`（等远端 KV 拉取或 LoRA 加载）混入扩容信号会导致误扩 |
| **冷启动加速** | **本地 NVMe／Host DRAM 权重缓存 + 预热镜像 + 精简 CUDA Graph** | 冷启动从 `~110 s` 压到 `~18–20 s`，大幅减少峰值超配 | 占用宿主机本地 SSD／内存容量，需维护模型镜像分发一致性 | 集群频繁切换上百个冷门大模型（本地盘装不下，需分层缓存淘汰） |
| **缩容策略** | **非对称冷却（快扩 `10–30 s` / 慢缩 `300 s`）+ 优雅排水（`>= 30 s`）** | 消除副本震荡（Flapping），实现零断流缩容 | 流量回落后多付几分钟 GPU 费（算例中排水仅占总账单 `< 0.1%`） | 若未调大 K8s `terminationGracePeriodSeconds`，排水还没完就被强杀 `SIGKILL` |
| **成本杠杆排序** | **① KV 路由提命中 → ② 快扩缩容提利用率 → ③ FP8 降卡数 → ④ PD 分离** | 长上下文下四项叠乘可将综合 `$/1M` 降一个数量级 | FP8 需通过业务精度验收；PD 分离需高速 RDMA／NVLink 网络与 P:D 比例调优 | 极短 Prompt + 极长思考链（CoT）工作负载中，Decode 占主导，Prefix Caching 收益收窄，应优先上 FP8、Speculative Decoding 与大 batch Decode |

### 5.2 线上排障与验证 SOP（从报警到根因定位）

当线上出现 **P99 TTFT 飙升** 或 **月度单百万 Token 成本异常升高** 时，按以下 4 步逐层核验（每步均对应可直接观测的指标，不靠猜）：

1. **先查路由与前缀命中**：对比各副本的 `rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])` 与每副本 `vllm:num_requests_running` 方差。
   - 若全集群命中率 `< 30%` 而业务确有共享前缀 → 检查网关是否回退为 Round-Robin，或 ZMQ `KVEventBatch` 是否因 `hwm` 过小丢事件导致全局索引陈旧。
   - 若命中率 `> 80%` 但单副本 `num_requests_waiting` 远超其他副本 → 典型“严格哈希热点击穿”，需调高负载权重 $\beta$ 或调低 KV 溢出阈值 $\theta_{\text{spill}}$。
2. **再查容量与抢占信号**：检查 `vllm:kv_cache_usage_perc`、`vllm:num_requests_waiting_by_reason{reason="capacity"}` 与 `increase(vllm:num_preemptions_total[5m])`。
   - 只要 `preemptions > 0`，说明显存 KV 池已经过载，即便 `nvidia-smi` 利用率很低也必须立刻降低目标水位或扩容（并排查是否有超长上下文请求打穿了 `max_model_len` 预算）。
3. **三查冷启动与扩缩容滞后**：拉取 Pod 事件时间戳，拆解 `Scheduled -> ImagePulled -> WeightsLoaded -> /health_generate 200 OK` 各阶段耗时。若总冷启动 `> 60 s`，任何反应式 HPA 都无法扛住 3× 突发，必须优先把权重拉取迁到本地 NVMe／DRAM 缓存，同时保留 `target_kv_util <= 0.70` 缓冲余量。
4. **最后对账成本模型**：用 Prometheus 实际采集的 `prompt_tokens`、`prompt_tokens_cached`、`generation_tokens` 与云账单真实 `GPU-hours` 反推实测有效利用率 $U$ 与单百万 Token 成本，和理论账本比对差距——差距往往暴露在夜间未缩容、冷启动空转或过多重试／超时废弃请求（Wasted Goodput）上。

> **口径声明**：本节第 3 节与第 6 节所有数值均来自**纯 CPU 离散事件与解析模型仿真**（Python `3.12.16`，标准库，结果固化在 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)），`$3.50/GPU-hr` 为参数化示例费率而非实时云商报价；真实 GPU 集群上部署前仍需结合具体型号、权重格式与实测开环压测（见 [04.07](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md)）校准 $R_P$、$R_D$ 与 $T_{\text{cold}}$。

---

## 6. 代码练习

本节配套两道纯 Python 标准库 CPU 练习（起始脚手架 [code/exercises.py](code/exercises.py)，完整参考答案 [code/answers.py](code/answers.py)，使用说明 [code/README.md](code/README.md)）。

### 练习一：多副本 KV 感知路由与热点溢出仿真器

**目标**：在 `code/exercises.py` 中实现 `build_skewed_rag_workload(spec: SkewedWorkloadSpec | None = None)`、`simulate_cluster_routing`、`compare_routing_policies` 与 `run_exercise1_suite`，构建带有限分页 KV 池（引用计数固定 + 叶先于根 LRU 淘汰）的离散事件多副本推理路由仿真器，量化对比 `round_robin`、`least_kv_loaded`、`strict_prefix_hash` 与 `kv_aware_load_balanced` 四种策略。

**输入与输出**：
- 输入：`requests: Sequence[InferenceRequest]`、`config: ReplicaClusterConfig`、`policy: RoutingPolicy`（工作负载参数封装在 `SkewedWorkloadSpec` 中）。
- 输出：`RoutingSimulationResult`（包含前缀缓存命中率、省去 Prefill Token 数、P50／P95／P99 TTFT、SLO 达成率、每副本请求数、峰值队列深度、负载不均度 `max/mean` 与 KV 淘汰总次数）。

**约束与验收条件**：
1. 仅使用 Python 标准库；运行期严格校验所有数值（拒绝 `bool`、`NaN`/`Inf`、负到达时间、前缀内重复块哈希、非法策略枚举以及单条请求超出单副本 `kv_capacity_blocks` 的输入）；空请求序列安全返回零值且不除零；乱序请求按 `arrival_ms` 稳定排序。
2. 必须严格按**真实离散事件时钟**推进：路由决策前仅将各副本推进至当前 `arrival_ms`（不得提前把副本状态推进到未来 `start_ms` 掩盖排队深度！），请求入队等待并在实际 `start_ms` 才更新前缀缓存与淘汰、在实际 `finish_ms` 退休，所有到达结束后排空剩余队列。
3. 前缀匹配满足**连续前缀链语义**（遇第一个未命中块即停止）；活跃请求块按引用计数固定不可淘汰，未固定块须按**叶先于根（Leaf-before-Root）**顺序 LRU 淘汰以保护共享前缀根块；冷租户按确定性 Zipf 权重分发（无 `gcd` 饥饿）。
4. 在标准 8 副本偏态 RAG 负载（`240` 条请求、`24 QPS`、`4,096` 前缀 + `512` 新提问 + `256` 输出、12 租户中租户 0 占 `40%`、`slo_ttft_ms = 800`）下，验证 `kv_aware_load_balanced` 同时满足：前缀命中率 `> 80%`、负载不均度 `< 2.0`、P99 TTFT `< 500 ms`（低于 `round_robin` 与 `strict_prefix_hash` 至少 10 倍）、SLO 达成率 `100%`。

<details>
<summary>详解与参考答案</summary>

1. **核心思路与关键状态**：
   - 每个副本 `_ReplicaState` 维护独立的 `clock_ms`、在途执行列表 `active`、FIFO 等待队列 `waiting`、LRU 前缀缓存 `OrderedDict[str, None]`、活跃共享块引用计数 `pinned_ref_cnt`（模拟 vLLM `KVCacheBlock.ref_cnt`）以及 Prefill 空闲时刻 `prefill_free_ms`。
   - 每次请求到达 `arrival_ms` 时，先对所有副本调用 `advance_to(arrival_ms)` 结算截至当前的完成与 FIFO 准入；评分阶段在只读克隆 `_ProjectionState` 上投影完整等待队列的预期等待时长，绝不提前篡改副本真实时钟与 `waiting` 长度。
   - 准入更新缓存时按 `reversed(req.prefix_blocks)` 逆序触达，确保叶子块位于 LRU 前端先淘汰、根块留在 MRU 尾部最后淘汰（对齐 vLLM `BlockPool`／RadixAttention 行为）。
   - `strict_prefix_hash` 使用确定性 `hashlib.sha256`；`build_skewed_rag_workload` 对冷租户采用确定性平滑赤字加权轮询（Zipf-1），避免任何 `num_tenants` 下的模步长饥饿。
2. **完整参考实现**：见 [code/answers.py](code/answers.py)（直接导入并复导出 [code/exercises.py](code/exercises.py) 的共享类型）与单元测试 [code/test_answers.py](code/test_answers.py)。
3. **运行命令**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code -p 'test_*.py' -v
   ```
4. **预期结果**（完整实测记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/unittest.txt](evidence/runs/unittest.txt)）：
   - `round_robin`：命中率 `60.46%`，P99 TTFT `5,550.5 ms`，SLO `51.25%`，峰值队列 `12`，淘汰 `7,568` 块；
   - `least_kv_loaded`：命中率 `58.56%`，P99 TTFT `4,892.2 ms`，SLO `48.33%`，不均度 `1.23`，淘汰 `8,944` 块；
   - `strict_prefix_hash`：命中率 `84.44%`，副本 5 涌入 `139` 条（不均度 `4.63`、峰值队列 **`97`**），P99 TTFT `22,697.0 ms`，SLO `32.08%`；
   - `kv_aware_load_balanced`：命中率 `82.59%`，热门租户自动按需分摊（不均度 `1.57`、峰值队列 `2`），P50 `36.6 ms`、P99 `329.1 ms`，SLO **`100.0%`**，淘汰 `0` 块。
5. **常见错误**：
   - 在 `arrival_ms` 就提前把副本时钟推进到未来 `start_ms` 并提前退休在途请求，会严重低估真实峰值排队深度（例如 60 条并发请求错算成 24 而不是 59）并污染后续路由的 `active_kv_blocks`；
   - 正序插入 LRU 缓存会导致根块先被淘汰，使整条前缀链瞬间全失配；
   - `least_kv_loaded` 若不把 `len(r.waiting)` 放在首位而只看 `active_kv_blocks`，会因共享前缀块去重反而在热门副本上触发“越热占块越少、越少越往里灌”的病理雪崩！

</details>

### 练习二：24 小时冷启动扩缩容仿真与单百万 Token 成本模型

**目标**：在 `code/exercises.py` 中实现 `compute_cold_start_latency`、`diurnal_qps_at`、`simulate_autoscaling_diurnal`、`compute_cost_per_million_tokens` 与 `run_exercise2_suite`，把冷启动解剖、昼夜潮汐 + 3× 突发扩缩容控制环路与输入／输出／综合 `$/1M tokens` 账本打通。

**输入与输出**：
- 冷启动解剖：`ColdStartBreakdownSpec -> ColdStartBreakdownResult`；
- 扩缩容仿真：`(DiurnalTrafficProfile, ReplicaServiceSpec, AutoscalerConfig) -> AutoscalingSimulationResult`（输出总计费 GPU-时、冷启动与排水浪费 GPU-时、平均利用率、峰值排队、最大排队等待、SLO 违约比例与缩容断流估算）；
- 单位经济模型：`TokenCostModelInput -> TokenCostModelResult`（输出单副本小时费、输入／输出／综合 `$/1M tokens`、输出／输入成本比、Prefill／Decode 占比与单卡有效 Goodput）。

**约束与验收条件**：
1. 扩缩容动作在观测并计费完 `[time_s, time_s + step_dt)` 后的区间终点 `action_time_s = time_s + step_dt` 触发，确保 `cold_start_s` 与 `graceful_drain_s` 完整计费（不丢首步），并兼容非整除 `step_seconds`（末尾截断 `step_dt = min(dt_s, total_s - time_s)` 且时间加权计算 `avg_ready_replicas`）；`graceful_drain_s < avg_request_service_s` 时估算缩容断流数。
2. 处理好边界情况：全天 `0 QPS`（`base_qps = peak_qps = 0`）不除零；`prefix_cache_hit_rate = 1.0` 时 `input_cost_per_1m_usd == 0.0` 且 `output_to_input_cost_ratio` 返回 JSON 安全的 `None`（不返回 `inf`/`NaN`）；允许任意正值 `pd_disaggregation_gain > 0`（含 `< 1.0` 负收益建模）。
3. 验收标准：在 24 小时 `12–48 QPS` + 09:00 `3×`（15 min）洪峰下，`proactive_warm_cache_20s` 相比 `static_peak_21_replicas` 节省 `> 45%` GPU-时且利用率提升 `> 1.9×`，相比 `reactive_slow_cold_start_110s` 将 SLO 违约率与最大排队等待均降低 `> 5×` 且断流为 `0`；成本模型满足加权恒等式 $(N_{\text{in}} C_{\text{in}} + N_{\text{out}} C_{\text{out}}) / (N_{\text{in}} + N_{\text{out}}) = C_{\text{blend}}$。

<details>
<summary>详解与参考答案</summary>

1. **核心推导与控制逻辑**：
   - 昼夜波形 $q(h) = q_{\text{base}} + (q_{\text{peak}} - q_{\text{base}}) \cdot \frac{1 - \cos(2\pi(h-3)/24)}{2}$ 在 03:00 达谷底、15:00 达日峰，在 `[9.0, 9.25)` 叠加 `3×` 突增至 `90 QPS`。
   - 前瞻式 HPA 综合当前速率、短窗口上升斜率（`lookahead_slope_gain`）与存量队列泄放需求计算目标副本数，并将目标水位设在 `0.70` 留足缓冲；扩容动作以区间终点 `action_time_s = time_s + step_dt` 计时（`ready_at = action_time_s + cold_start_s`），扣除已在启动中的 `starting` 副本防止重复过扩；缩容必须同时满足“无启动中副本、队列为空、距上次扩／缩容超过 `300 s` 冷却期”，并将缩容副本移入 `30 s` `draining` 队列再销毁。
2. **完整参考实现与原子导出**：见 [code/answers.py](code/answers.py) 与 [code/run_answers.py](code/run_answers.py)。
3. **运行与导出命令**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/code/run_answers.py --output-dir /tmp/sec1204-check
   ```
4. **预期结果**（完整实测记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/cli.txt](evidence/runs/cli.txt)）：
   - 冷启动：`cold_object_store_70b_bf16` 为 `70 + 15 + 25 = 110.0 s`，`warm_nvme_dram_cache_70b_bf16` 为 `7 + 5 + 6 = 18.0 s`；
   - 24h 扩缩容：`static_peak_21_replicas`（`2,016.0 GPU-hrs`、利用率 `32.42%`、违约 `0%`）vs `reactive_slow_cold_start_110s`（`835.5 GPU-hrs`、违约 `2.14%`、最大等 `180.7 s`、断流 `301.4` 条）vs `proactive_warm_cache_20s`（`989.7 GPU-hrs`、利用率 `66.04%`、违约 `0.34%`、最大等 `30.0 s`、断流 `0.0` 条）；
   - 单百万 Token 成本（`$3.50/GPU-hr` 示例）：BF16 静态 `$0.8896` → +扩缩容与 80% 前缀缓存 `$0.2171` → +FP8 TP2 `$0.0930` → +PD 分离 `$0.0775`。
5. **硬件验证边界**：本练习为 CPU 流体队列与解析成本仿真，未建模单步 Batch 内 Chunked Prefill 混排抖动与真实集群节点申请（Cluster Autoscaler 抢不到卡）的随机延迟；线上容量签核需配合实机开环压测数据回填参数。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么云上大模型 API 的输出 Token 单价普遍比输入高 `3×–5×`，开了 Prompt Caching 后差距还能拉到 `20×` 以上？ | 从单位时间有效吞吐推导：Prefill 并行吃满 Tensor Core（计算受限，单副本 `R_P` 可达上万 tok/s），Decode 逐 token 搬运全量权重与 KV（带宽受限，SLO 下单副本 `R_D` 常为数千 tok/s），单输出 Token 占用 GPU-秒天然是输入的 $R_P / R_D \approx 5\times$；开启前缀缓存命中 $h=80\%$ 后，输入仅需重算 $(1-h)=20\%$，比值放大为 $R_P / (R_D (1-h)) = 25\times$。 |
| **实现分析** | 在 vLLM V1 中，外部路由网关怎样实时感知各副本的前缀缓存变化？如果网关短暂重启丢消息怎么办？ | vLLM 在 `BlockPool` 写满、复用、淘汰或清空前缀块时记录极轻量元数据事件（`BlockStored`/`BlockRemoved`/`AllBlocksCleared`，不含 KV 张量），由 `Scheduler` 打包为 `KVEventBatch`，交由 `ZmqEventPublisher` 后台线程经 `msgpack` 编码并附 8 字节单调 `seq` 发布（`PUB` 套接字），同时保留最近 `buffer_steps`（默认 `10,000`）批在内存环形缓冲；网关重启检测到序号跳变时，向 `replay_endpoint`（`ROUTER` 套接字）发送起始序号即可增量重放追平。 |
| **方案选择** | 如果业务同时有“多租户高共享 RAG 前缀”和“每天早高峰 3× 突发流量”，网关路由和 K8s 扩缩容该怎么组合设计？ | 数据面采用 KV 感知 + 排队与 KV 水位溢出路由（如 Preble E2／AIBrix Gateway），避免严格哈希单点打爆；控制面放弃 `GPU-Util`，以 `vllm:kv_cache_usage_perc`（目标 `<= 0.70`）+ `vllm:num_requests_waiting_by_reason{reason="capacity"}` + P95 TTFT 驱动前瞻扩容；把模型权重缓存到节点本地 NVMe／Host DRAM 压低冷启动至 `~20 s`；缩容采用 `300 s` 长冷却 + `/health_generate` 先摘流后排水 `>= 30 s`，确保零断流。 |
| **排障验证** | 线上 P99 TTFT 突然从 `400 ms` 涨到 `8 s`，但 `nvidia-smi` 显示平均 GPU 利用率只有 `40%`，你怎么在 5 分钟内定位根因？ | 按四步指标链排查：① 看 `vllm:num_preemptions_total` 与 `vllm:kv_cache_usage_perc`——若 KV 水位 `> 90%` 且出现抢占，属于长上下文显存枯竭导致的“假空闲真拥塞”；② 拆分 `vllm:num_requests_waiting_by_reason` 的 `capacity` 与 `deferred`，排除外部 KV 传输或 LoRA 阻塞；③ 对比单副本间 `num_requests_running` 与 `prefix_cache_hits/queries`，定位是路由热点击穿（单副本排队爆表）还是 ZMQ 断流导致全局缓存失配；④ 核对扩容事件日志中的权重下载与 CUDA Graph 耗时，确认是否陷入慢冷启动滞后。 |

---

## 8. 适用范围与延伸

- **本节的简化假设与未验证部分**：
  1. 练习一路由仿真器以“块级连续前缀匹配 + 串行 Prefill + 固定步长 Decode”刻画核心权衡，未展开单步内 Chunked Prefill 混排干扰（见 [04.05](../../04-inference-serving/05-chunked-prefill-interference/README.md)）及跨实例远端 KV 池（如 Mooncake／LMCache 经 `KVConnector` 拉取远端 KV）。
  2. 练习二扩缩容仿真假设新 GPU 节点可按时调度到位，未计入公有云 Spot 实例回收或 GPU 库存紧缺（Insufficient Capacity）导致的额外节点拉起排队时间；成本模型使用参数化示例单价 `$3.50/GPU-hr`，不含网络出口费、对象存储流量费与机房运维分摊。
  3. 本节所有代码在 CPU 环境下通过静态分析、严格类型检查与单元测试验证，未在多机物理 H100 集群执行端到端压测。
- **全书收束与后续延伸**：随着第 `12.04` 节完成，本全书已从第 1 章张量内存与数值表示出发，一路贯穿 GPU 算子与 Triton Kernel、编译与显存运行时、单机与分布式推理引擎、3D／MoE 并行训练、量化、RDMA／NCCL 网络、后训练 RL 系统，直至第 12 章大规模集群节点筛查、慢卡诊断、弹性训练容错与多机推理调度成本闭环。若需继续深入生产演进，可沿着 **跨实例分层 KV 缓存池（HBM → DRAM → NVMe／RDMA）**、**PD 分离集群的动态 P:D 配比弹性伸缩** 与 **异构 GPU 混部 SLO 成本优化** 三个前沿方向继续拓展。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
