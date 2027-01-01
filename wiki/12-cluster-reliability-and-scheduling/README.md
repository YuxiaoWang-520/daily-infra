---
chapter: "12-cluster-reliability-and-scheduling"
title: "第 12 章：大规模集群调度、故障自愈与可靠性"
status: active
published_sections: 7
planned_sections: 0
---

# 第 12 章：大规模集群调度、故障自愈与可靠性

> 上一章：[第 11 章：自定义 Kernel、Triton 与底层性能调优](../11-kernel-engineering-and-triton/README.md) ｜ [返回全书总目录](../index.md)

## 本章核心问题

前面 11 章我们从单张张量一路写到 Triton 自定义 Kernel、量化推理引擎、多机 RDMA 网络与后训练 RL 系统。但在 1,024 卡、16,384 卡乃至更大规模的真实生产集群上，决定训练能否按期收敛、推理能否稳住 SLO 并赚到钱的，往往不再是单个算子再快 5%，而是**大规模集群的可靠性工程与算力经济性**：

- 万卡集群里只要混进 1 张发生静默计算错误（SDC）的“柠檬卡”，就能在没有任何崩溃日志的情况下毒化整批梯度与 Checkpoint；
- 一张降频或链路退化的慢卡（Straggler）可以通过同步集合通信拖垮其余 1,023 张健康卡，而最先报 NCCL Watchdog 超时的往往是无辜的最快卡（首报者幻觉）；
- 16,384 卡集群的平均无故障时间（MTBF）会被压缩到 3—5 小时，如果每次故障都冷重启 25 分钟再回滚半小时进度，整座集群的真实有效训练时间（ETTR）会腰斩到 60% 左右；
- 在多机在线推理集群上，路由不懂 KV 前缀就会浪费 80% Prefill 算力，只盯前缀又会打爆热门租户单副本；扩缩容只看 GPU 利用率会被 Decode 带宽受限误导，而冷启动一旦拖到百秒级，就只能靠高额常驻冗余买单。

本章作为全书收官之章，沿着**“投产前筛卡与 SDC 防护 → 运行期慢卡与 Hang 诊断 → 故障期弹性容错与 ETTR 建模 → 推理集群 KV 路由、自动扩缩容与成本建模”**的完整生产闭环展开。

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["12.01 集群投产筛选与静默计算错误（SDC）：ABFT、跨卡投票与漏斗"] --> S2["12.02 慢卡检测与 NCCL Hang：Watchdog、Flight Recorder 与时间轴"]
  S2 --> S3["12.03 弹性训练、热备池与快速重启：Young-Daly 与 ETTR / Goodput"]
  S3 --> S4["12.04 多机推理 KV 感知路由、冷启动自动扩缩容与单百万 Token 成本"]
  S4 --> S5["12.05 动态容错、自适应 Checkpoint 节拍、热备池与 TorchFT Quorum 协同"]
  S5 --> S6["12.06 多租户弹性池与 SLO 混部：二次延迟预算、KV 硬地板与 Goodput 出价"]
  S6 --> S7["12.07 训练-推理统一可观测平台与全链路 SLO 归因：COG/Mycroft 与双门控止损"]
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `12.01` | 已发布 | [万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？](01-cluster-screening-and-silent-data-corruption/README.md) | Fail-Stop vs SDC、ECC 盲区、BF16 位翻转爆炸半径、FP64 ABFT 校验和、跨卡投票、四级筛卡漏斗与 XID 分诊 | `01.03`、`05.02`、`06.03`、`09.04` |
| `12.02` | 已发布 | [训练慢卡（Straggler）与集体通信 Hang 怎样用 NCCL Watchdog、Flight Recorder 与时间轴精准定位？](02-straggler-detection-nccl-hang-flight-recorder/README.md) | 同步慢卡极值放大、首报者幻觉、Flight Recorder 四类 Hang 分类、NCCL RAS 与 MAD 慢卡归因 | `05.02`、`06.05`、`09.04`、`12.01` |
| `12.03` | 已发布 | [大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？](03-elastic-training-fault-recovery-goodput/README.md) | 集群 MTBF 缩放、Poisson 更新过程精确 ETTR、Young-Daly 最优周期、Erlang-B 热备池与弹性 DP 缩容 | `05.05`、`06.03`、`06.04`、`07.07`、`12.02` |
| `12.04` | 已发布 | [多机推理集群怎样结合 KV 感知路由、冷启动与 SLO 指标做自动扩缩容和单百万 Token 成本建模？](04-inference-autoscaling-routing-and-cost-modeling/README.md) | vLLM `kv_events` 感知路由与热点溢出、冷启动解剖与优雅排空、SLO 扩缩容与 `$/1M tokens` 经济模型 | `03.01`、`04.03`、`04.06`—`04.08`、`08.04`、`12.03` |
| `12.05` | 已发布 | [训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？](05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) | Weibull 风险率、右删失折扣 Gamma-Poisson、非对称背压安全地板、单调 `next_ckpt_step`、动态 Erlang-B 热备与 TorchFT `step_committed` 协同 | `06.04`、`07.07`、`12.02`、`12.03` |
| `12.06` | 已发布 | [推理集群多租户弹性池与 SLO 混部调度：在线交互与离线批推理混部下的 Prefill/Decode 抢占、KV 配额隔离与 Goodput 最优出价](06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) | ConServe 五项二次延迟预算、vLLM／SGLang 抢占非对称与极性陷阱、硬地板可借用弹性 KV 配额、增量检查点、Goodput 边际出价与虚拟用量重平衡 | `04.07`、`04.08`、`12.04` |
| `12.07` | 已发布 | [训练-推理统一可观测平台与全链路 SLO 归因：跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的全栈根因聚合与自动止损](07-unified-observability-and-slo-attribution/README.md) | NCCL Inspector 环形缓冲界与计时源、NCCL RAS XID 半开窗口、SGLang ZMQ 异步 OTel、Holmes COG+MAP、Mycroft 三指针、`SpanAttributes` 关键路径拆解与双门控止损 | `06.05`、`09.04`、`12.02`、`12.05`、`12.06` |

## 本章大规模生产可靠性与成本决策对照总表

| 生命周期阶段 | 核心失效模式或成本黑洞 | 关键观测信号与量化指标 | 工程治理抓手与收益边界 | 对应小节 |
| --- | --- | --- | --- | --- |
| 投产前验收与在线 SDC 防护 | ECC 无法覆盖的 ALU／Tensor Core 静默翻转、降宽 PCIe／退化 NVLink、未测全超节点误外推 | 严格实测卡／节点分母、XID（`48/64/74/79/94/95`）、Row Remap、跨卡 SHA-256 多数投票与 ABFT 残差 | 四级漏斗筛除柠檬卡，在线 ABFT 仅约 `~1%` 开销定位单点异常，严禁将局部覆盖率外推整机柜 | `12.01` |
| 训练运行期慢卡与 Hang 定位 | 把最快到达栅栏并先超时的 Rank 当作罪魁；误把高 `comm_wait` 受害者当慢卡 | Flight Recorder `(pg, seq_id)` 状态（`scheduled`/`started`/`completed`）、NCCL RAS `ncclras -v`、各卡 `compute_ms` MAD z-score | 先查缺入队／形态错配／前序算子卡死再查网络；用低 `comm_wait` + 高 `compute_ms` 揪出持久慢卡 | `12.02` |
| 故障恢复与集群 Goodput | 16K 卡 `MTBF ≈ 3 h` 下同步落盘 + 冷重启导致 ETTR 跌至 `~63.5%` | 精确 Poisson 更新过程 ETTR、Young-Daly 最优间隔 $\sqrt{2 C_{\text{block}} M}$、Erlang-B 热备耗尽概率与净集群 Goodput | 异步 Checkpoint（`06.04`）+ `~1%` 热备池把 ETTR 抬升至 `~90%`，内存对等恢复可破 `95%` | `12.03` |
| 在线推理路由、扩缩容与成本 | 轮询毁掉前缀缓存、纯哈希打爆热点副本、百秒冷启动迫使静态按峰值翻倍冗余 | `kv_cache_usage_perc`、`num_requests_waiting`、TTFT／ITL P99、Prefix Hit Rate 与 `$/1M tokens`（输入／输出非对称） | 负载均衡 KV 感知路由兼顾 `>82%` 命中与 100% SLO；热缓存 20s 冷启动 + 优雅排空省 `~51%` GPU-hr，叠加 FP8／PD 分离可将单价压降超 `10×` | `12.04` |
| 训练动态容错与节拍协同 | 故障风暴（`MTBF 0.85 h`）打爆静态热备（耗尽率 `43.79%`）；I/O 拥塞（`900 s`）撞死 `maybe_wait_for_saving()`；热改取模相位跳变与学习率时钟漂移 | 折扣 Gamma-Poisson $\hat{\lambda}(t)$、快升慢降 `persist_sec`、`k_daly`/`k_ovh`/`k_bp` 三界、动态 Erlang-B $S^*(t)$ 与 `step_committed` | 非对称安全旁路将 30 天背压压低 `275×`（至 `0.0080 h`）；动态热备将净效率从 `81.36%` 抬至 `84.47%`；TorchFT 局部 Quorum 达 `96.34%` ETTR／`95.02%` 净效率 | `12.05` |
| 推理多租户弹性池与混部 | 固定 chunk 在 C = 40K 时翻倍违约（51 ms → 124 ms）；静态切池峰值违约、硬配额饿死死线（7.17%）与离线；SGLang 前缀极性错配 | `Latency(P, C)` 二次求根、硬地板可借用额度、`normalize_eviction_key`、增量检查点抢占、Goodput 边际出价与虚拟用量 | 四种子混部仿真将在线 SLO 稳在 99.33%（P99 ITL 36.70 ms）、死线达标率 98.74%、离线吞吐相对硬配额升 2.84×、重算浪费归零且 Goodput 居首（2,079.57） | `12.06` |
| 训练-推理统一可观测与自动止损 | Inspector 30 s 模式 1,024 环溢出 88.62%；首报者幻觉与步耗时 Z-score 双双 0% 归因；Ckpt 突发打穿推理 TTFT；ToR 风暴无护栏驱逐 32.5 卡 | 环形缓冲吞吐界、Mycroft `(GPU_ready, RDMA_tx, RDMA_done)`、Holmes COG 搜索、6 段 TTFT 拆解、双窗连续性与爆炸半径门控 | 四种子 64 卡仿真实现 100.0% 根因精准率与召回率、0 误驱逐健康卡、0 毛刺误报、98.80% 有效集群可用率与 99.21% 在线 SLO 达标率 | `12.07` |

## 跨章衔接

- **上承**：汇集全书核心基础——[第 4 章：推理引擎](../04-inference-serving/README.md)、[第 5 章：分布式并行](../05-distributed-parallelism/README.md)、[第 6 章：显存、容错与 Profiler](../06-training-memory-and-reliability/README.md)、[第 8 章：模型量化](../08-quantization/README.md)、[第 9 章：集群网络与 RDMA](../09-networking-and-rdma/README.md)、[第 10 章：后训练与 RL 系统](../10-post-training-and-rl-infra/README.md) 以及 [第 11 章：自定义 Kernel 与数值验收](../11-kernel-engineering-and-triton/README.md)。
- **全书收束**：至此 AI Infra 12 章核心教科书主干（64 篇完整小节）全部闭环。可返回 [全书总目录](../index.md) 按个人目标路线查漏补缺，或查看 [选题路线](../../ROADMAP.md) 了解后续前沿深化方向。
