---
title: "推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价"
date: "2026-12-31"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "06"
article_id: "12.06"
topics: [multi-tenant-serving, elastic-pool, online-offline-colocation, slo-scheduling, preemption, kv-quota, goodput-bidding, vllm, sglang]
prerequisites: ["04.07", "04.08", "12.04"]
source_checked_at: "2026-12-31T11:05:00+08:00，固定 vLLM main (afd85c20) 与 SGLang main (eea46927)，以及 Llumnix (OSDI '24) / MuxServe (ICML '24) / ConServe (arXiv:2410.01228) / HyGen (arXiv:2501.14808) / JITServe (arXiv:2504.20068)"
---

# 推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价

<!-- textbook-nav -->
> 所属章节：[第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) ｜ 本节编号：`12.06` ｜ 发布日期：`2026-12-31`
> 上一节：[12.05 训练动态容错与自适应 Checkpoint 节拍协同](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) ｜ 下一节：[12.07 训练-推理统一可观测平台与全链路 SLO 归因](../07-unified-observability-and-slo-attribution/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：把在线交互（TTFT <= 500 ms、ITL <= 40 ms）、有截止期的批处理（Deadline）与离线吞吐任务（Offline）放进同一座推理集群，不能靠“物理拆池”或“打开 `priority` 开关”就一劳永逸。① **静态固定 chunk 与粗糙抢占都会失效**：按 ConServe 的 H100 实测与五项二次延迟模型，同一份 P = 2,048 令牌的 prefill chunk 在上下文 C = 0 时仅需 51 ms，在 C = 40K 时会涨到 124 ms；朴素迭代级抢占在 H100 混部实验里反而让在线 P99 TTFT 恶化 3.59×、TBT 恶化 3.01×，同时离线吞吐跌落 4.27×。② **当前主流引擎的优先级支持仍有关键缺口**：vLLM V1（commit `afd85c20`）的 `SchedulingPolicy.PRIORITY` 仅在运行中请求缺块时按 `(priority, arrival_time)` 抢占低优请求，而在 `WAITING` 队列分配失败时直接设置 `stopped_on_kv = True` 退出，不会主动抢占已在跑的低优任务；SGLang（commit `eea46927`）通过 `PrefillAdder.preempt_to_schedule` 支持等待高优抢占运行低优，但 `RadixCache` 的 `PriorityStrategy` 硬编码小值先逐且未随 `schedule_low_priority_values_first` 翻转极性，若混用参数反而会先淘汰高优前缀。③ **四层协同才能同时保住在线 SLO 与离线吞吐**：在 4 个随机种子的多模态混部 CPU 仿真中，静态物理拆池在突发高峰下在线达标率跌至 48.50%（P99 TTFT 11,157.51 ms），无隔离混部将在线达标率打穿到 26.06%（P99 ITL 64.71 ms），静态硬切 KV 配额虽守住 99.51% 在线达标却把 Deadline 达标率压垮至 7.17%、离线吞吐压到 118.00 tok/s；而结合**二次延迟闭式 SLO 预算、硬地板可借用弹性 KV 配额、增量检查点抢占、极性一致缓存淘汰、Goodput 边际出价与虚拟用量重平衡**的协同调度，把在线 SLO 达标率保持在 99.33%（P99 ITL 36.70 ms），同时将 Deadline 达标率抬回 98.74%、离线吞吐提升 2.84×（至 335.67 tok/s）、重算浪费归零，并取得四策略最高的 Goodput 总分 2,079.57。

读完本节，你将能够：

1. 用上下文感知二次延迟方程，在给定活跃上下文 C 与目标 ITL 预算下闭式求解可安全塞入批中的最大离线令牌数 $P_{\text{off}}$；
2. 分辨迭代级全重算、请求级阻塞 swap 与子迭代层间 safepoint + 增量 KV 检查点三类抢占的真实延迟／重算账本，并追踪 vLLM V1 与 SGLang 主干源码的优先级调度边界；
3. 设计“保护在线／死线硬地板 + 闲时借用余量 + 按需即时回收”的弹性 KV 配额池，并规避 SGLang `RadixCache` 优先级极性倒挂陷阱；
4. 用“单位计算与 KV 影子成本下的边际 Goodput 出价”替代僵硬静态优先级，并与 Llumnix 式虚拟用量路由及弹性池联动。

前置阅读：[04.07 在线推理压测开环 vs 闭环与容量规划](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md)、[04.08 PD 分离部署与 KV 传输](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)、[12.04 多机推理路由、冷启动扩缩容与单百万 Token 成本建模](../04-inference-autoscaling-routing-and-cost-modeling/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [12.04](../04-inference-autoscaling-routing-and-cost-modeling/README.md) 中，我们为单类在线 RAG 业务搭好了 KV 感知路由、自动扩缩容与单百万 Token 成本模型。但当集群真正进入多业务线共享阶段后，你会立刻遇到一个新的经济悖论：

白天早高峰，在线交互（Tier-0 Chat / Coding Agent）要求极严的体验底线（TTFT <= 500 ms、ITL <= 40 ms），流量瞬时脉冲高达波谷的 7× 以上；到了凌晨 1 点至上午 9 点，在线流量只剩波峰的 15% 左右，如果把集群按峰值专池隔离，整座集群有超过 60%–70% 的 H100 算力整夜空转。与此同时，数据合成、批量文档总结、模型夜间评测等离线任务（Tier-2 Offline）以及带 6–15 s 截止期的异步业务批（Tier-1 Deadline）正排着长队等待 GPU。

你决定把 8 个推理副本（每个副本配有 640 个 KV 物理块、每块 16 个 token、总计 10,240 个 KV 槽位）合并成一座多租户混部集群。结果三天之内，线上连续炸出三起互锁事故：

1. **事故 A（静态 chunk 拖垮在线 ITL）**：团队开了 Chunked Prefill，并把 `max_num_batched_tokens` 设为固定的 2,048，希望没填满时顺手跑离线 prefill。半夜还风平浪静，白天一有长上下文在线会话挂在 Decode 队列里（总活跃上下文 C 达到 40K tokens），同样塞入 2,048 个令牌的离线 chunk，单步前向时间从 51 ms 陡增到 124 ms，正在吐字的几十条在线请求每一步都在 40 ms ITL 红线上剧烈卡顿，P99 在线 SLO 达标率暴跌到 26.06%。
2. **事故 B（KV 池挤占与抢占越抢越卡）**：为了防止离线占满显存，团队把在线和离线都放进优先队列，但线上突发一轮 11 req/s 的脉冲时，某些副本上离线任务早已吞掉 90% 的 KV 块。在 vLLM V1 默认路径下，排队的高优请求因 `allocate_slots` 失败直接中断准入，眼睁睁被还在跑的离线请求挡在门外；换用静态硬切配额（在线锁死 320 块、死线锁死 128 块、离线锁死 192 块），在线确实稳住了，可凌晨在线只用 40 块时，离线被卡死在 192 块里寸步难行，吞吐腰斩成 118 tok/s，死线批任务违约率超过 92%！更离谱的是在某 SGLang 混部节点上同时开了 `--schedule-low-priority-values-first`（令小整数 0 为最高优先级）和 `--radix-eviction-policy priority`，结果高优在线缓存反而在显存紧张时第一个被踢出前缀树。
3. **事故 C（静态优先级饿死临期死线任务）**：另一台节点开启了无条件优先级，只要有新来的低价值批任务插队或高频碎片请求不断到达，只剩 1 秒就过期的 Deadline 任务要么无限延后最终超时归零，要么已经彻底来不及赶上截止期了还占着宝贵的 KV 与算力，白白挤占其他能按时交付的请求。

这三起事故共同指向本节唯一的主问题：

> **在多租户、在线交互与离线批推理混部的弹性 GPU 集群中，如何协同设计 SLO 感知的 Prefill/Decode 令牌预算与抢占粒度、可防挤占的 KV 配额与前缀缓存淘汰隔离，以及基于 Goodput 边际收益的最优准入与弹性池扩缩调度？**

---

## 2. 先补齐必要基础：四把尺子量清混部代价

### 2.1 为什么“固定 chunk 大小”在混部场景一定会违约？

在 [04.05 Chunked Prefill](../../04-inference-serving/05-chunked-prefill-interference/README.md) 中，我们习惯把单步令牌上限（如 512 或 2,048 tokens）当成单步延迟的近似尺子：只要总计算令牌数 P 不超预算，单步耗时就大致可控。

在单类低负载场景下这勉强够用，但在**长上下文在线 + 高饱和离线混部**下，这个近似会彻底失真。ConServe（`arXiv:2410.01228`, §4.2）指出，Transformer 单步迭代时间由当前步计算令牌数 P 与当前批内全部已有上下文长度 C 共同决定：

$$
\text{Latency}(P, C) = \underbrace{k_1 P}_{\text{线性投影}} + \underbrace{k_2 P(P + C)}_{\text{Attention 二次项}} + \underbrace{k_3 P}_{\text{TP 通信}} + \underbrace{k_4 (P + C)}_{\text{KV 访存}} + \underbrace{k_5}_{\text{权重与固定启动}}
$$

公式里每一项的物理含义和单位非常明确（结果单位为 ms）：

- $k_1 P$（ms）：QKV 与 MLP 线性投影，FLOPs 与活跃令牌数 P 呈线性关系；
- $k_2 P(P + C)$（ms）：**最容易被忽略的上下文交叉项**。本步的 P 个 Query 令牌不仅要彼此做注意力（$P^2$），还要扫过全部已驻留 KV 缓存里的 C 个历史令牌（$P \cdot C$）。当 C 从 0 涨到 40,960 时，这一项直接放大十余倍；
- $k_3 P$（ms）：Tensor Parallel 下 AllReduce 通信量随激活令牌数 P 增长；
- $k_4 (P + C)$（ms）：Attention 算子与读写 KV 缓存触发的 HBM 访存带宽开销；
- $k_5$（ms）：每步固定搬运模型权重与 kernel launch 的常数基底（带宽受限时主要由权重大小除以 HBM 带宽决定）。

ConServe 在单张 H100 上对 Llama-3.1 8B（FP16）实测给出了极其直观的反例：同样塞入 P = 2,048 个令牌的 prefill chunk，当历史上下文 C = 0 时单步耗时仅 51 ms；当活跃历史上下文 C = 40K 时，单步耗时飙升至 **124 ms**！如果我们用本节代码中校准过的五项参数（$k_1 = 0.015,\ k_2 = 8 \times 10^{-7},\ k_3 = 0.002,\ k_4 = 1.5 \times 10^{-4},\ k_5 = 12.5$）复算一遍：

- $P = 2048,\ C = 0$：$30.720 + 3.355 + 4.096 + 0.307 + 12.500 = \mathbf{50.979\text{ ms}}$；
- $P = 2048,\ C = 40960$：$30.720 + 70.464 + 4.096 + 6.451 + 12.500 = \mathbf{124.232\text{ ms}}$。

HyGen（`arXiv:2501.14808`, §4.2 Eq. (1)）采用了同一思路的六特征线性回归 $T_{\text{batch}} = f(S_p, S_d, S_p^2, S_d^2, N_p, N_d)$，先用回归器扣掉在线请求的预测耗时，再把剩余延迟预算安全分给离线批。

### 2.2 抢占粒度与“重算 vs 阻塞 Swap”的生死两难

当在线突发脉冲打满 GPU 算力或 KV 池时，必须迅速中断低优先级离线任务。按照调度器与执行器能切分的细度，业界存在三种抢占层次：

1. **迭代级全重算（Iteration-Level Recompute）**：等到当前 GPU 前向步跑完，把低优请求从运行队列踢出，并**直接清空其 KV 块（将 `num_computed_tokens` 重置为 0）**。代价：如果刚才那一步跑了 124 ms 的大离线 chunk，新来的在线请求仍被队头阻塞百毫秒；同时离线请求辛辛苦苦算出来的 4,096 个 token KV 瞬间清零，恢复后只能从头重算。
2. **请求级同步阻塞 Swap（Request-Level Swap-out）**：暂停时把整条序列的 KV 块拷贝到 Host DRAM。代价：整条长序列的 D2H 搬运占住调度关键路径或 PCIe 带宽，若等拷贝完再释放 GPU 块，在线首字照样被卡；ConServe §3.2 引用实测指出，在显存高压下粗粒度重算与阻塞换出最高可浪费 **69%** 的 GPU 时间。
3. **子迭代层间 Safepoint + 增量令牌级 KV 检查点（ConServe §4.3–4.4）**：
   - **计算抢占解耦迭代原子性**：在 Transformer 层与层之间插入轻量级安全点（Safepoint）。监控线程发现新在线请求等不及当前批次跑完（$t_{\text{remaining}} + t_{\text{on}} > t_{\text{TTFT}}$）时，写入共享 pinned host 标志；各 TP rank 通过一次 `ncclBroadcast` 同步读取标志（H100 NVLink 上检查仅约 `21 μs`：`7 μs` host 读 + `13 μs` 广播），在单层结束后立即剥离离线请求、只让在线部分跑完剩余层。
   - **状态抢占解耦请求长度**：利用 KV Cache **只追加不修改（append-only）** 的特性，在独立后台 CUDA stream 上每生成新页就异步复制到 Host DRAM（64 GB/s PCIe 下每 token 192 KB 的 Qwen-2.5 14B 理论上可达 349K tok/s）。抢占瞬间直接回收 GPU 页且**无需阻塞搬运，更不必从零重算**；恢复时在后台预取流重叠回填即可。

> **初学者常见误区澄清 1：“PagedAttention 已经按 16-token 分页了，为什么抢占时还是一整条请求全部清空？”**
>
> **分配粒度不等于生命周期管理粒度**。PagedAttention 让物理显存块不必连续存放，但在 vLLM V1（`scheduler.py#L2121-L2126`）与 SGLang 默认回退路径中，一个请求的全部物理块依然和请求对象绑定同生共死（fate-sharing）：一旦触发 `_preempt_request`，引擎直接释放该请求持有的所有页并将 `num_computed_tokens` 归零。只有把页表扩展为“逐页/逐 token 追踪驻留层级（GPU HBM / Host DRAM / 待重算）”并配合异步增量拷贝，才能真正实现近零代价抢占。

### 2.3 弹性 KV 配额隔离与前缀淘汰的“极性陷阱”

为了既防住离线噪声邻居挤占在线缓存，又不让硬性切分在低峰期浪费显存，我们需要**硬地板可借用弹性配额（Hard-Floor Elastic Quota）**。

设单副本 KV 物理块总数为 $B_{\text{total}}$，为每类租户 $t \in \{\text{online}, \text{deadline}, \text{offline}\}$ 设定：
- **硬保护地板 $F_t$**（Hard Floor）：集群承诺无论多拥堵都必须留给租户 $t$ 的保底块数，满足 $\sum_t F_t \le B_{\text{total}}$；
- **弹性上限 $C_t$**（Hard Cap）：允许突发时借用空闲区的最大上限（例如在线与离线均可借用至 $B_{\text{total}}$）。

当租户 $t$ 申请新增 $\Delta b$ 个块时，先统计其他租户**尚未消费完的地板留存总额**：

$$
R_{-t} = \sum_{u \neq t} \max\bigl(0,\ F_u - U_u\bigr)
$$

其中 $U_u$ 是租户 $u$ 当前已占用的 KV 块数。当前真正可安全分配给 $t$ 的块数上限为：

$$
A_t = \min\Bigl(C_t - U_t,\ \max\bigl(0,\ (B_{\text{total}} - \sum_u U_u) - R_{-t}\bigr)\Bigr)
$$

这样一来：当夜间在线只用了 $U_{\text{online}} = 40 < F_{\text{online}} = 320$ 块时，系统自动为在线锁定 $320 - 40 = 280$ 块保底空间，其余空闲块全部借给离线与死线批做高并发；当白天在线并发暴涨吃进属于它的 320 块地板时，甚至进一步触发优先级抢占回收离线超借块，既**永不击穿在线保底容量**，又**不在波谷锁死闲置显存**。

> **初学者常见误区澄清 2：“在引擎里把在线设成 `priority=0`、离线设成 `priority=10`，缓存淘汰不就自动保住在线前缀了吗？”**
>
> **未必！如果不核对优先级符号极性，可能反而第一个踢掉在线前缀。**
> - 在 **vLLM V1**（`request.py#L433-L443`）里，固定规定**整数越小优先级越高**（`0 < 10`）；
> - 在 **SGLang**（`scheduler.py#L5219`、`prefill_admission.py#L1493`）里，调度器支持 `--schedule-low-priority-values-first` 开关控制 `priority_sign`（默认是“较大值优先”，开启该开关才切换为“较小值优先”）；
> - 但 SGLang `RadixCache`（`radix_cache.py#L573, L822`）插入节点时直接做 `node.priority = max(node.priority, priority)`，而 `PriorityStrategy`（`evict_policy.py#L45-L47`）在最小堆里返回 `(node.priority, node.last_access_time)` 并弹出**最小值**！这意味着一旦同时打开 `--schedule-low-priority-values-first` 与 `--radix-eviction-policy priority`，在线的 `priority=0` 会排在最小堆最前面，**比离线的 `priority=10` 更早被淘汰**！生产多租户接入层必须做显式极性归一化：当 `low_value_first=True` 时，将淘汰堆键映射为 `(-priority, last_access_sec)`。

### 2.4 从“固定优先级”到“Goodput 边际出价”与跨实例弹性池

解决了单副本算力预算和 KV 配额，还剩下两个集群级问题：
1. **同级或跨类混部排谁先跑？** JITServe（`arXiv:2504.20068`, §4.2）指出，混部调度真正要最大化的是**服务有效吞吐（Service Goodput）**——即按时满足各自 SLO／截止期的请求总价值，而不是虚高的原始吞吐。对于每一条候选请求 $r$，把“按时完成的边际收益（含截止期紧迫度）”除以“本步消耗的时间与 KV 稀缺影子价格”：

$$
\text{bid}(r) = \frac{G_r \cdot \psi_{\text{urgency}}(r, t_{\text{now}})}{T_{\text{step}}(r) \cdot \bigl(1 + w_{\text{kv}} \cdot \rho_{\text{kv}} \cdot \max(1, b_r)\bigr)}
$$

其中 $G_r$ 为完成奖励，$\rho_{\text{kv}} \in [0, 1]$ 为当前副本 KV 水位压力，$b_r$ 为还需占用的 KV 块数，$w_{\text{kv}}$ 为影子价格权重。尤其关键的是**过期剪枝（Feasibility Cutoff）**：对于 Deadline 请求，如果当前剩余时间 $t_{\text{rem}}$ 已经小于完成剩余生成所需的最小耗时估计，其边际 Goodput 归零（`bid = 0.0`），调度器立即停止给已注定违约的请求投喂算力，把资源让给救得回来的临期请求。

2. **单副本过载了怎么办？** Llumnix（`arXiv:2406.03243`, §4.3–4.4）在全局路由器与实例本地调度器 `llumlet` 之间引入了**虚拟用量（Virtual Usage）**：在物理 KV 用量上叠加高优请求的干扰保护余量 `headroom` 与队头等待需求，全局路由器只需把新请求派往虚拟用量最低的副本，并在副本间差值过大时把低优待处理或运行中请求迁向冷清副本（利用 KV append-only 特性做多阶段流水迁移，最后仅停顿 1 步）。而 MuxServe（`arXiv:2404.02015`, §3）进一步从集群放置层面证明：当不同负载出现波峰波谷错峰时，弹性时空复用池比固定物理拆分（Static Segregated）能在保持 SLO 下释放巨大吞吐红利。

---

## 3. 用具体例子走一遍

为了不让公式悬在空中，我们用一组可口算的数字，完整走一遍单副本在一拍调度内的全部决策，并把整体架构画进系统闭环图。

```mermaid
flowchart TB
  subgraph Ingress["1. 多租户请求入口与 Goodput 出价"]
    T0["Tier-0 在线交互<br/>TTFT <= 500 ms, ITL <= 40 ms"]
    T1["Tier-1 死线批处理<br/>Deadline <= 6 s, 边际 Goodput"]
    T2["Tier-2 离线吞吐池<br/>高批处理, 可增量抢占"]
    Bid["Goodput 出价器<br/>bid = reward * urgency / (step_ms * kv_shadow)"]
    T0 --> Bid
    T1 --> Bid
    T2 --> Bid
  end

  subgraph GlobalPool["2. 弹性池控制面（Virtual Usage 路由与迁移）"]
    Router["虚拟用量路由器<br/>V(rep) = KV_used + online_headroom + hol_demand"]
    Migrator["弹性重平衡器<br/>高虚拟负载副本 -> 低负载副本迁移离线/死线请求"]
    Bid --> Router
    Router <--> Migrator
  end

  subgraph Replica["3. 单副本 SLO-KV 协同执行环"]
    Budget["二次延迟 SLO 预算器<br/>Latency(P_on + P_off, C) <= T_itl - T_safepoint"]
    Quota["弹性 KV 配额池<br/>保护 Online/Deadline 硬地板, 闲时借用余量"]
    Preempt["层间 Safepoint 与优先级抢占<br/>仅驱逐低优/超配租户, 增量检查点保留离线前缀"]
    Radix["极性一致前缀缓存<br/>key = (-prio if low_first else prio, last_access)"]
    Router --> Budget
    Budget --> Quota
    Quota -->|KV 不足| Preempt
    Preempt -->|更新保护状态| Radix
  end
```

### 3.1 一步算清：给定 C = 16,384，还能安全混塞多少离线令牌？

假设某副本此刻已经有 **16 条在线请求正在 Decode**（每条占 1 个计算令牌，共 $P_{\text{on}} = 16$；合计已驻留上下文 $C = 16,384$ tokens），业务要求单步 ITL 不超过 40.0 ms（为异步检查点或 safepoint 预留后目标预算取 $T_{\text{budget}} = 40.0\text{ ms}$ 先看解析上限）。代入第 2.1 节的五项模型参数：

1. **先算纯在线部分已经花掉多少时间**：
   $$\text{Latency}(16, 16384) = 0.015(16) + 8\times 10^{-7}(16)(16400) + 0.002(16) + 1.5\times 10^{-4}(16400) + 12.5$$
   $$= 0.240 + 0.210 + 0.032 + 2.460 + 12.500 = \mathbf{15.442\text{ ms}}$$
   看起来还剩 $40.0 - 15.442 = 24.558\text{ ms}$ 余量！
2. **解二次不等式求最大安全总令牌 $P = P_{\text{on}} + P_{\text{off}}$**：
   把 $C = 16,384$、$T_{\text{budget}} = 40.0$ 代入二次不等式 $a P^2 + b P + c_0 \le 0$：
   - $a = k_2 = 8.0 \times 10^{-7}$；
   - $b = k_1 + k_2 C + k_3 + k_4 = 0.015 + 0.0131072 + 0.002 + 0.00015 = 0.0302572$；
   - $c_0 = k_4 C + k_5 - 40.0 = 2.4576 + 12.5 - 40.0 = -25.0424$。
   由求根公式得最大整数总令牌 $P_{\max} = \lfloor (-b + \sqrt{b^2 - 4 a c_0}) / (2a) \rfloor = \mathbf{810}$ tokens，扣除在线的 16 tokens 后，本步最多只能再安全塞入 **$P_{\text{off}} = 794$ tokens**！
3. **验证上下文飙升时的自适应缩手**：
   如果同一组解码会话上下文涨到 $C = 40,960$（40K），再次运行同一求解器（见 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)），`solve_slo_token_budget(16, 40960, 40.0, 4096)` 会自动把允许混塞的离线令牌从 **794 收缩到 408**——比固定 2,048 chunk 缩减逾 80%，刚好卡在 $\text{Latency}(424, 40960) \le 40.0\text{ ms}$ 的安全边线内。

### 3.2 算清 KV 弹性配额、极性归一化与 Goodput 出价

接着看同一时刻的 KV 配额与队列出价（设 `total_blocks = 100`，`hard_floors = {online: 40, deadline: 20, offline: 0}`）：

1. **硬地板弹性分配**：假设此刻 `used = {online: 10, deadline: 10, offline: 0}`。其他租户未用完的保底地板合计 $R_{-\text{offline}} = (40 - 10) + (20 - 10) = 40$ 块。总空闲 80 块扣掉 40 块保底后，离线可安全借用 **40 块**；一旦离线企图借第 41 块，`allocate_with_elastic_quota` 立即拒绝，从而确保在线随后突发申请自己的 30 块地板时 100% 当场成功。
2. **缓存淘汰极性保护**：若启用 `low_value_first=True`（在线 `priority=0`、离线 `priority=10`），直接把原始值塞进小顶堆会让 0 排在 10 前面先被淘汰；经 `normalize_eviction_key` 取负后，在线键变为 `(0, 100.0)`、离线键变为 `(-10, 105.0)`，最小堆严格先弹出 `-10`（离线），安全保住在线前缀。
3. **死线 Goodput 出价排序**：在 $t_{\text{now}} = 4.0\text{ s}$、KV 压力 $\rho_{\text{kv}} = 0.5$ 时，一条即将于 $5.0\text{ s}$ 到期的 Deadline 请求（`deadline_sec = 5.0`、奖励 2.0）紧迫度升至 $1 + 2.0 \times (1 - 1.0/5.0) = 2.6$，其出价显著高于同奖励但宽松的同类请求（$t_{\text{now}} = 0.5\text{ s}$）以及离线批任务；而一条仅剩 0.05 s 却还差 200 个 token（最小完成时间远超剩余窗口）的死线请求出价直接判为 **0.0**，不再浪费算力。

---

## 4. 从原理走到当前代码

先明确版本与代码基线：**以下全部结论均来自 2026-12-31 拉取的官方仓库默认分支 `origin/main` 固定 commit 快照，不等同于历史上已发布的稳定 tag 默认行为。**

### 4.1 vLLM V1（`afd85c20`，最新参考 tag `v0.36.0rc0`）源码核验

前面我们问到：**“在 vLLM V1 中打开 `--scheduling-policy priority`，为什么在线高优请求还是会被已经在跑的离线请求挡在门外、且一抢占就全量重算？”** 我们沿调度入口逐段核验如下：

1. **优先级定义与等待队列排序**（[`vllm/v1/request.py#L433-L443`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/request.py#L433-L443)、[`vllm/v1/core/sched/request_queue.py#L14-L199`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/request_queue.py#L14-L199)）：
   `SchedulingPolicy` 仅包含 `FCFS` 与 `PRIORITY`。在 `PriorityRequestQueue` 内部用 `heapq` 配合 `Request.__lt__` 按 `(priority, arrival_time, request_id)` 升序出队，即**严格小整数优先**。
2. **运行循环 vs 等待队列的非对称抢占边界**（[`vllm/v1/core/sched/scheduler.py#L1014-L1106`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L1014-L1106) vs [`#L1671-L1702`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L1671-L1702)）：
   - 在调度 `self.running` 请求的第一阶段（`#L1015-L1021`），如果 `kv_cache_manager.allocate_slots` 返回 `None`，当 `self.policy == SchedulingPolicy.PRIORITY` 时，调度器调用 `max(self.running, key=lambda r: (r.priority, r.arrival_time))` 挑出优先级最低的运行中请求进行抢占，甚至当自己就是最低优时抢占自身让位给队列后续更高优请求（`#L1092-L1101`）；
   - 但是到了调度 `WAITING` 队列的第二阶段（`#L1671-L1702`），当刚抵达的高优请求申请块返回 `new_blocks is None` 时，调度器**直接设置 `stopped_on_kv = True; break` 退出循环**，根本**不会跨回 `self.running` 去驱逐正在执行的低优先级离线请求**！
3. **抢占即全量清空重算与无配额全局水位**（[`scheduler.py#L2103-L2150`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/sched/scheduler.py#L2103-L2150)、[`kv_cache_manager.py#L269-L274`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/kv_cache_manager.py#L269-L274)、[`block_pool.py#L737-L773`](https://github.com/vllm-project/vllm/blob/afd85c20444aa718cbe81e6161d54b2bce15e656/vllm/v1/core/block_pool.py#L737-L773)）：
   `_preempt_request` 调用 `self._free_request_blocks(request)` 并把 `request.num_computed_tokens = 0` 硬清零；而 `KVCacheManager` 仅维护全局 `watermark_blocks = int(watermark * num_blocks)`，`BlockPool.free_blocks` 仅按“无哈希 LIFO / 有哈希 FIFO（LRU）”回收空闲块，没有按租户的硬地板配额，也没有按优先级保护热前缀。

### 4.2 SGLang（`eea46927`）源码核验

再看 SGLang 如何补上“等待队列抢占运行队列”，以及代码里埋着哪两个尚未打通的边界：

1. **等待高优主动抢占运行低优**（[`scheduler.py#L5163-L5240`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler.py#L5163-L5240)、[`prefill_admission.py#L1482-L1564`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1482-L1564)）：
   当开启 `--enable-priority-scheduling`（默认不启用时通过 `abort_on_priority_when_disabled` 拒收带优先级请求）后，SGLang 用 `priority_sign = 1 if schedule_low_priority_values_first else -1` 统一管理排队与队列满驱逐。更关键的是 `PrefillAdder.preempt_to_schedule`：当等待队列高优请求因容量不足遇阻时，它会按 `(x.priority * (-priority_sign), -x.time_stats.wait_queue_entry_time)` 从低优且后到的运行中请求开始筛选，**仅当优先级差值严格超过 `--priority-scheduling-preemption-threshold`** 时才计入受害者，累加 `victim_tokens` 直到抵消缺口 `min_tokens_to_remove <= 0`，再执行 `retract_victim` 释放预算。
2. **统一出价池 TODO 与 RadixCache 极性陷阱**（[`scheduler.py#L1876-L1885`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/managers/scheduler.py#L1876-L1885)、[`evict_policy.py#L42-L48`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/evict_policy.py#L42-L48)、[`radix_cache.py#L570-L605`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L570-L605)、[`#L655-L684`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L655-L684)、[`#L808-L845`](https://github.com/sgl-project/sglang/blob/eea469271c3e677347dd8b82fba3346e8109f06b/python/sglang/srt/mem_cache/radix_cache.py#L808-L845)）：
   - 在 `init_priority_preemption` 上方，上游源码明确注释：`# TODO(ch-wan): a unified pool admits by pricing demands, and preemption does not yet ask admission itself whether its victims make room`，且当开启统一内存池（`enable_unified_memory`）时会自动关闭优先级抢占；
   - 在 `RadixCache` 中，`_insert_cache` 直接写入 `priority = req.priority or 0`（并在 `split_prompt` 设 `priority + 1`），`_insert_helper` 执行 `node.priority = max(node.priority, priority)`，而 `PriorityStrategy.get_priority` 返回 `(node.priority, node.last_access_time)` 喂给 `heapq.heappop` 最小堆淘汰。**该树层未检查 `schedule_low_priority_values_first`**：若按 vLLM 习惯配置小整数为高优先级，必须由外围网关／适配层先做符号翻转再下发，或避免同时启用 `--radix-eviction-policy priority`。

### 4.3 论文机制与工程实现对照

| 维度 | 经典学术原型与定位 | 当前开源引擎主干实现（2026-12-31） | 本节模型／工程补齐与简化边界 |
| --- | --- | --- | --- |
| **SLO 令牌预算** | ConServe §4.2 五项二次模型；HyGen §4.2 批延迟回归 + 二分 SLO 阈值 | vLLM/SGLang 默认采用固定 `max_num_batched_tokens` / `chunked_prefill_size`（SGLang 另带 `dynamic_chunk_sizer`） | `solve_slo_token_budget` 对五项二次方程解析求根并保留 5 ms 安全余量 |
| **抢占与恢复** | ConServe §4.3–4.4 `21 μs` 层间 Safepoint + 增量 token/页异步检查点 | vLLM `_preempt_request` 全量清零重算；SGLang `preempt_to_schedule` 支持阈值驱逐并可配 `retract` | 仿真对比无检查点全重算（`priority_static_quota`）与增量检查点零重算（`elastic_slo_bidding`） |
| **KV 配额与前缀保护** | SGLang `PriorityStrategy` / 13.05 分布式盐值与配额池 | vLLM 仅全局 `watermark_blocks`；SGLang `RadixCache` 未对齐小值优先极性 | `allocate_with_elastic_quota` 保护多租户硬地板并放开闲时余量借用；`normalize_eviction_key` 纠正极性 |
| **出价与跨实例弹性** | JITServe §4.2 `GMAX`（`goodput_Δ / bw_Δ`）；Llumnix §4.4 `CalcVirtualUsage`；MuxServe §3 时空复用 | SGLang `scheduler.py#L1878` 仍保留统一出价池 TODO；跨实例迁移需外部控制面（如 Llumnix / Router） | `compute_marginal_goodput_bid` 叠加 KV 影子价格与截止期剪枝，并与虚拟用量路由与迁移联动 |

---

## 5. 工程上怎样选择与验证

> **证据边界声明**：下表汇总数字来自本节纯 Python 标准库离散事件 CPU 仿真（8 副本集群，每副本 640 块 × 16 tokens，参数化拟合 ConServe H100 延迟曲线，4 个随机种子均值，单次视野 120 s 覆盖波谷 1.5 req/s → 爬坡 4.5 req/s → 突发波峰 11.0 req/s → 恢复 2.5 req/s），**用于隔离对比四种调度策略的机理差异，不等同于真实多机 GPU 集群端到端物理压测**。原始日志与 JSON 见 [`evidence/runs/cli.txt`](evidence/runs/cli.txt) 与 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)。

### 5.1 四种集群混部策略多随机种子定量对照

| 调度策略 | 在线 SLO 达标率 | 在线 P99 TTFT (ms) | 在线 P99 ITL (ms) | 死线批达标率 | 离线吞吐 (tok/s) | 抢占次数 / 重算浪费 tokens | Goodput 总分 | 均值 KV 利用率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static_segregated`（3 在线 + 5 混杂静态切分） | 48.50% | 11,157.51 | 14,095.40 | 79.35% | 833.67 | 0.0 / 0.0 | 1,302.72 | 59.39% |
| `naive_colocate_fcfs`（8 副本无隔离 FCFS） | 26.06% | 131.54 | 64.71 | 98.74% | 1,120.33 | 0.0 / 0.0 | 1,067.72 | 53.37% |
| `priority_static_quota`（优先级 + 静态硬配额 + 固定 chunk） | 99.51% | 106.25 | 31.59 | 7.17% | 118.00 | 0.0 / 0.0 | 1,748.40 | 55.33% |
| `elastic_slo_bidding`（二次 SLO + 硬地板借用 + 出价 + 增量抢占） | **99.33%** | **160.79** | **36.70** | **98.74%** | **335.67** | **55.50 / 0.0** | **2,079.57** | 36.94% |

仔细解读这组反直觉但完全符合工程物理的现象：

1. **为什么 `static_segregated`（静态切分）和 `naive_colocate_fcfs` 双双崩盘？**
   静态切分仅划给在线 3 个副本，在 11.0 req/s 突发波峰下队列瞬间堆积并有尾部请求跨越统计窗口停滞，P99 TTFT 与尾滞后 ITL 分别飙至 11,157.51 ms 与 14,095.40 ms；而 `naive_colocate_fcfs` 虽然借到了全部 8 个副本把 TTFT 压回 131.54 ms，却因静态 2,048 chunk 把 P99 ITL 拉高到 64.71 ms（超过 40 ms 底线），在线 SLO 达标率仅剩 26.06%，Goodput 反而比静态切分更低。
2. **为什么 `priority_static_quota` 拿到 99.51% 在线达标却把整体搞瘸了？**
   因为硬切分把在线锁在 320 块、Deadline 锁在 128 块（每条 1,024–2,048 token 批任务一次就吃掉 64–128 块）、离线锁在 192 块，且不许借用闲置块；离线与 Deadline 被死死卡在狭小配额里无法并发，Deadline 达标率跌到 7.17%，离线吞吐跌到 118.00 tok/s。
3. **为什么 `elastic_slo_bidding` 能同时拉高四项核心指标且重算浪费为 0？**
   - 当波谷期（1.5 req/s）在线几乎不占显存时，离线与死线任务放开借用每副本多出来的空闲块，让离线吞吐达到静态硬配额的 **2.84×**（335.67 vs 118.00 tok/s）；
   - 一旦波峰涌入，`elastic_slo_bidding` 通过**硬地板保底 + 平均 55.50 次增量检查点抢占**迅速腾出 KV 空间，因离线上下文受增量检查点保护，**重算浪费令牌为 0.0**；
   - 再叠加二次延迟求解把单步 P99 ITL 稳稳压在 **36.70 ms**（< 40 ms），同时用 Goodput 出价与过期剪枝把 Deadline 达标率从 7.17% 救回 **98.74%**（在保持 99.33% 在线达标率下追平无隔离混部的死线完成率），最终整体 Goodput 达到 **2,079.57**（比静态切分高 +59.6%，比无隔离混部高 +94.8%，比静态硬配额高 +18.9%）。
   - 注意均值 KV 利用率从 55.33% 降到 36.94% 并非效率低，而是离线与死线批处理更快消化了队列积压且在线不再无界排队滞留。

### 5.2 什么时候混部会失效，应该退回物理隔离或 PD 分离？

1. **在线全天候高饱和**：如果集群全天 24 小时在线利用率都在 80%+ 且无显著波谷，混部能收割的残余算力与 KV 极其有限，此时应直接扩充在线池或转用 [04.08 PD 分离](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)。
2. **极苛刻 ITL（例如 < 15 ms）与高抖动敏感场景**：当单步权重搬运基线 $k_5$ 本身已经占到 12–13 ms 时，几乎不存在安全的 $P_{\text{off}}$ 填充窗口；任何混部都会挤压安全边际，必须改用空间隔离或异步 PD 分离。
3. **PCIe D2H 带宽打满或 Host DRAM 不足**：若多卡同时高频增量检查点并触发大批离线抢占回填，PCIe 通道与 CPU 内存带宽将成为新瓶颈，此时应通过 `min_priority_gap` 抑制频繁来回抢占（防抖动 Thrashing）或限制同时在途增量传输数。
4. **强合规物理隔离租户**：金融／政企等禁止同卡共享 SM 与 HBM 时钟／侧信道域的租户，不能依赖逻辑配额，必须结合 MIG 或独立节点池隔离。

### 5.3 线上混部排障速查表

| 线上故障现象 | 首选排查指标与源码位置 | 常见根因与快速止血手段 |
| --- | --- | --- |
| **在线 ITL P99 突然破线，但并发在线数不多** | 检查运行步长中实际 prefill/decode 混合令牌数、活跃总上下文 C 与 `max_num_batched_tokens` | 固定 chunk 忽略了长上下文 $k_2 P C$ 二次项；临时下调在线混跑时的 `max_num_batched_tokens`，长期接入二次延迟预算器 |
| **离线吃满 KV，高优在线卡在 `WAITING`** | vLLM 检查 `vllm:num_requests_waiting` 与 `scheduler.py#L1701`；SGLang 检查 `priority_scheduling_preemption_threshold` | vLLM V1 等待队列分配失败不主动抢占低优运行请求；或 SGLang 阈值设太高导致 `priority_diff` 未过门槛。开启安全硬地板并修复等待抢占路径 |
| **高优在线 Prefix Cache 命中率反常暴跌** | 核对 SGLang `--schedule-low-priority-values-first` 与 `--radix-eviction-policy priority` 配置 | 极性错配导致高优小整数反而排在最小堆前端被先驱逐；关闭优先级淘汰或统一极性符号后再下发 |
| **Deadline 任务大量刚好超时 0.5–2 s** | 统计排队队列内已过期但仍被调度的无效令牌占比 | 缺乏截止期紧迫度加权与 `rem_sec < min_finish` 过期剪枝；切换至 Goodput 边际出价并丢弃不可救药请求 |

---

## 6. 代码练习

两道练习均只需 Python 3.9+ 标准库即可在普通 CPU 上完成。起始模板见 [`code/exercises.py`](code/exercises.py)，完整参考答案见 [`code/answers.py`](code/answers.py)，单元测试见 [`code/test_answers.py`](code/test_answers.py)。

### 练习一：实现单副本混部四大核心原语

在 [`code/exercises.py`](code/exercises.py) 中实现以下 6 个函数（保留全部函数签名与不可变数据类结构）：

1. `predict_batch_latency_ms(compute_tokens, context_tokens, cfg)`：计算五项上下文感知批延迟，校验非负整数与非负有限参数；
2. `solve_slo_token_budget(online_compute_tokens, total_context_tokens, latency_budget_ms, max_batch_tokens, cfg)`：在保证 `Latency(P_on + P_off, C) <= latency_budget_ms` 且总令牌不超过 `max_batch_tokens` 的前提下，解析求根返回最大可混塞的低优先级令牌数 $P_{\text{off}}$；
3. `normalize_eviction_key(priority, last_access_sec, low_value_first)`：返回用于最小堆缓存淘汰的键 `(evict_order_prio, last_access_sec)`，确保无论调度器使用“小值优先”还是“大值优先”，高优前缀永远最后被驱逐；
4. `select_preemption_victims(running_reqs, query)`：按优先级最低、到达最晚的顺序筛选满足 `priority_diff > min_priority_gap` 的受害者直到补足 `needed_blocks` 与 `needed_compute_tokens`，并区分增量检查点（仅计 `ic_overhead_ms`）与无检查点（计 `recompute_tokens_lost`）；
5. `allocate_with_elastic_quota(pool, tier, blocks_needed)`：保护其他租户未消耗完的 `hard_floors`、遵守自身 `hard_caps`，在空闲可借用区间内返回新的不可变 `QuotaPoolState` 与分配布尔结果；
6. `compute_marginal_goodput_bid(req, ctx, cfg)`：计算在线、死线与离线请求的单位有效成本边际 Goodput 出价，并在死线剩余时间不足最小完成估算的一半时返回 `0.0`。

**验收条件**：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/06-multi-tenant-elastic-pool-and-slo-scheduling/code
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -k "not simulation"
```

（或使用 `discover -s <code_dir> -p "test_*.py"` 运行前 5 个单元测试。）

<details>
<summary>详解与参考答案</summary>

1. **二次预算求根细节**：记 $P = P_{\text{on}} + P_{\text{off}}$，原不等式等价于 $k_2 P^2 + (k_1 + k_2 C + k_3 + k_4) P + (k_4 C + k_5 - T_{\text{budget}}) \le 0$。当 $k_2 = 0$ 时退化为线性不等式；当判别式 $\Delta < 0$ 或纯在线本身已超时时返回 `0`。为消除浮点 `floor` 边界舍入误差，取整后再用 `predict_batch_latency_ms` 做一次 `while` 微调回退（最多回退 1），确保严守预算上限。
2. **极性归一与配额边界**：最小堆永远优先弹出最小键，因此当 `low_value_first=True`（如 `0` 比 `10` 更重要）时必须令 `evict_order_prio = -priority`（`-10 < 0`，先淘汰 `10`）。配额计算中容易误把其他租户“已用超出地板”的负数直接相加，必须逐项取 `max(0, floor[u] - used[u])`。
3. **完整实现与验证**：参考实现见 [`code/answers.py`](code/answers.py)（第 42–264 行），全部 5 项单测与 `mypy --strict` / `ruff` 检查记录见 [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) 与 [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)。

</details>

### 练习二：搭建四策略多模态弹性混部集群仿真器

在 [`code/exercises.py`](code/exercises.py) 中继续实现：

1. `generate_colocation_trace(cfg)`：按确定性随机种子生成四阶段负载流（0–25% 波谷 1.5 req/s、25%–50% 爬坡 4.5 req/s、50%–72% 突发波峰 11.0 req/s、72%–100% 恢复 2.5 req/s），同时混入在线（带 35% 概率共享前缀命中）、Deadline（6 s 截止期）与离线吞吐任务；
2. `simulate_elastic_colocation(events, policy, cfg)`：基于离散事件最小堆驱动 8 副本集群逐拍执行，完整对比 `static_segregated`、`naive_colocate_fcfs`、`priority_static_quota` 与 `elastic_slo_bidding` 四种策略。

**关键约束与验收条件**：

- 必须保持严格的请求守恒（任何策略下 `online_total`、`deadline_total` 均应与输入事件流总量 100% 一致，不得在列表迭代中就地修改队列导致丢包或重复计数）；
- `elastic_slo_bidding` 须同时满足：`online_slo_rate > naive`、`online_slo_rate > static_segregated`、`online_p99_itl_ms <= cfg.online_itl_budget_ms`、`offline_tokens_per_sec > priority_static_quota`、`deadline_rate > priority_static_quota` 以及 `total_goodput_score` 高于静态切分与无隔离混部；
- 运行命令（包含三环境单测、防覆盖导出与严格检查）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
CODE_DIR=wiki/12-cluster-reliability-and-scheduling/06-multi-tenant-elastic-pool-and-slo-scheduling/code
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$CODE_DIR" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" "$CODE_DIR/run_answers.py" --output-dir "$(mktemp -d)/sec1206"
```

<details>
<summary>详解与参考答案</summary>

1. **避免两个常见仿真陷阱**：
   - **同级 Decode 先于 Prefill**：在同一优先级内，已经进入 Decode 阶段的请求每步只需 1 个令牌就能守住 ITL，而 Prefill chunk 动辄吃掉数百上千令牌。运行排序键必须把阶段标识（Decode=0, Prefill=1）放在到达时间之前，防止同级新 Prefill 饿死在跑的 Decode。
   - **迭代中禁止就地插回队列**：抢占释放出来的低优请求必须先暂存进 `preempted_waiting` 缓冲区，等 `waiting` 扫描结束后再合并回队头；同时若低优请求申请扩容被自身静态 `hard_cap` 挡住，不得触发跨租户抢占（否则会无意义地驱逐其他租户却解不开自己的上限锁）。
2. **实测输出摘要**：4 种子均值下 `elastic_slo_bidding` 达到 `online_slo_rate = 0.9933`、`online_p99_itl_ms = 36.70`、`deadline_rate = 0.9874`、`offline_tokens_per_sec = 335.67`、`total_goodput_score = 2079.57`。完整日志与 JSON 见 [`evidence/runs/cli.txt`](evidence/runs/cli.txt) 与 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)。
3. **验证边界**：该仿真采用 CPU 离散事件模型与参数化延迟回归，未在多机 H100 GPU 集群上实际压测 RDMA 跨卡热迁移与真实 PCIe 异步拷贝竞争。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么已经有了 Chunked Prefill，混部在线和离线时还要用上下文感知二次延迟模型，而不能固定一个 `chunk_size = 512`？ | 因为 Attention 计算项 $k_2 P(P+C)$ 与 KV 读取项 $k_4(P+C)$ 都直接依赖当前批内总上下文 C。ConServe 实测同一 2,048 chunk 在 C = 0 时仅 51 ms，到 C = 40K 时暴涨到 124 ms。固定小 chunk 在短上下文时浪费吞吐，在长上下文时依然会击穿 40 ms ITL 底线；只有按当前 C 闭式求解 $P_{\text{off}}$ 才能兼顾吞吐与尾延迟。 |
| 实现分析 | 你看过 vLLM V1 和 SGLang 的优先级调度源码吗？它们分别在哪些地方还没做到真正的混部隔离？ | 在 2026-12-31 的主干源码中：vLLM V1（`afd85c20`）的 `PriorityRequestQueue` 虽按 `(priority, arrival_time)` 排等待队列，但 `scheduler.py#L1671-L1702` 在 `WAITING` 分配 KV 失败时直接 `stopped_on_kv = True; break`，不会抢占已在运行的低优请求，且 `_preempt_request` 将计算进度归零重算；SGLang（`eea46927`）通过 `PrefillAdder.preempt_to_schedule` 支持等待高优抢占低优，但 `RadixCache` 的 `PriorityStrategy` 未同步翻转 `--schedule-low-priority-values-first` 极性，且调度器显式标注统一出价准入仍在 TODO 状态。 |
| 方案选择 | 什么场景该用“弹性硬地板可借用配额 + 混部”，什么场景必须切回“物理拆池 + PD 分离”？ | 当在线存在明显昼夜／突发波谷、ITL SLO 留有一定余量（如 30-50 ms 相对 12-15 ms 基线）且离线可容忍短暂让路时，弹性混部收益最大（如仿真里 Goodput 比静态切分高 59.6%）。反之，若在线全天候满载、ITL 要求逼近单步物理极限（< 15 ms）、或存在金融／合规硬物理隔离需求，则应选择独立节点池或 PD 分离。 |
| 排障验证 | 线上混部集群突然出现“在线 P99 TTFT 和 ITL 同时飙升，而监控显示整体 KV 利用率才 55%”，你会按什么顺序定位？ | 第一步先查各副本**单步批内总上下文 C 与实际混塞的 prefill token 数**，排查是否因固定 chunk 在长上下文下超时（导致 `step_ms` 突破 ITL）；第二步查**副本间负载倾斜与虚拟用量差异**，确认是否某热点前缀或长序列把少数副本卡死而未被路由器／迁移器绕开；第三步查引擎版本与优先级参数配置（如 vLLM 等待未抢占运行低优、或 SGLang 极性反转误踢在线前缀）。 |

---

## 8. 适用范围与延伸

- **本文简化与未验证部分**：本文的多策略对比基于纯标准库离散事件 CPU 仿真（模型参数锚定 ConServe 已发布的 H100 拟合趋势，未在多机真实 GPU 集群上运行 NCCL/RDMA 实时迁移与 CUDA stream 后台拷贝并发压测）；文中未显式建模多机 PD 分离实例之间动态角色转换（P ↔ D 弹性互转）导致的权重加载与通信域重建时间。
- **常见误区**：误以为开启 `--scheduling-policy priority` 就自带 KV 防挤占与在线零干扰；误以为固定 `chunk_size` 能跨所有上下文长度守住 ITL；误以为不带过期剪枝的死线调度能靠单纯提优先级提高 Goodput。
- **上下衔接**：本节建立在 [04.07 压测与 Goodput](../../04-inference-serving/07-serving-benchmark-open-vs-closed-loop/README.md)、[04.08 PD 分离](../../04-inference-serving/08-prefill-decode-disaggregation/README.md) 与 [12.04 多机路由与扩缩容](../04-inference-autoscaling-routing-and-cost-modeling/README.md) 之上，与 [13.05 分布式 KV 池多租户隔离](../../13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/README.md) 共同补齐从单机调度器、单副本配额池到跨机分布式缓存网的完整多租户隔离拼图。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
