---
title: "训练-推理统一可观测平台与全链路 SLO 归因：跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的全栈根因聚合与自动止损"
date: "2027-01-01"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "07"
article_id: "12.07"
topics: [observability, slo-attribution, root-cause-analysis, nccl-inspector, nccl-ras, flight-recorder, opentelemetry, holmes, mycroft, minder, auto-mitigation]
prerequisites: ["06.05", "09.04", "12.02", "12.05", "12.06"]
source_checked_at: "2027-01-01T11:01:00+08:00，固定 NCCL v2.32.7-1 (351f33fd)、PyTorch main (fd5a8b5c)、TorchFT main (85fbd2f1)、vLLM main (3a5cc38a)、SGLang main (357bac8c)，以及 MegaScale (arXiv:2402.15627) / Minder (NSDI '25, arXiv:2411.01791) / Holmes (NSDI '25) / Mycroft (SOSP '25, arXiv:2509.03018)"
---

# 训练-推理统一可观测平台与全链路 SLO 归因：跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的全栈根因聚合与自动止损

<!-- textbook-nav -->
> 所属章节：[第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) ｜ 本节编号：`12.07` ｜ 发布日期：`2027-01-01`
> 上一节：[12.06 推理集群多租户弹性池与 SLO 混部调度](../06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：当一座 GPU 集群同时承载千卡同步训练与多副本在线推理，仅靠分团队的孤立监控和静态阈值告警会在混合故障下集体失灵。① **高频遥测必须在“缓冲不丢包”与“低开销异步卸载”之间做量化取舍**：NCCL `v2.32.7-1`（commit `351f33fd`）的 `NCCL Inspector` 默认完成环容量为 1,024 条，若开启 Prometheus 文本导出（强制最小 `30 s` 转储周期），在 `200 Hz` 集合通信触发率与 `1.5` 突发系数下会覆盖丢弃 88.62%（7,976/9,000）的记录；而在推理端，SGLang（commit `357bac8c`）通过 `SGLANG_TRACE_ASYNC=1` 把 OpenTelemetry Span 构建经 ZMQ 移出调度器热路径，vLLM（commit `3a5cc38a`）用 `SpanAttributes` 与 `KVEvents` 对齐请求分段耗时与缓存生命周期。② **单一指标和“首报者视角”都会指鹿为马**：Minder（NSDI '25）7 个月生产统计表明硬件故障与监测指标呈多对多 OR 关系（PCIe 降级 100% 触发 PFC 飙升但 CPU 指示率 0.0%）；在同步集体通信中，单卡降速与硬件挂死还会让健康同侪率先触发 Watchdog 或呈现相同步耗时膨胀，导致单层 Z-score 与首报者隔离在 64 卡仿真中双双录得 0.0% 根因准确率。③ **统一依赖图归因 + 双门控自动止损才能兼顾高精度与零误杀**：结合 Holmes（NSDI '25）的通信分组归约 COG 搜索（9—10K 算子下将单步日志拉取从 24.36 GB 降至 0.84 GB）、Mycroft（SOSP '25）的 `(GPU_ready, RDMA_transmitted, RDMA_done)` 三指针状态机与推理 6 段关键路径对照，再叠加连续窗口置信度与爆炸半径门控（区分单卡／单机故障与 ToR／共享存储耦合故障），在 4 个随机种子的 64 卡共享集群 CPU 仿真中将根因精准率与召回率双双提升至 100.0%、误隔离健康 GPU 降至 0.0 张、瞬时毛刺误报归零，同时将有效集群可用率稳定在 98.80%、推理 SLO 达标率守在 99.21%。

读完本节，你将能够：

1. 用环形缓冲吞吐不等式排查 `NCCL Inspector`、`Flight Recorder` 与异步 OTel 采集中的隐性丢包与计时口径失真问题；
2. 结合 `NCCL RAS`、`Flight Recorder`、Holmes 通信算子图（COG）与 Mycroft 三指针状态机，把“高等待受害卡”和“本机 PCIe／网络链路／对端故障”一次剥离清楚；
3. 用请求级 6 段互斥 TTFT 拆解与基础设施遥测交叉验证，定位“训练 Checkpoint 写突发或 ToR PFC 风暴打穿在线推理 SLO”的跨工作负载耦合根因；
4. 设计带“连续性互证门控 + 爆炸半径上限”的分级自动止损状态机，避免误隔离健康卡或抽空整座机架。

前置阅读：[06.05 训练 Profiler 时间轴](../../06-training-memory-and-reliability/05-training-profiler-timeline/README.md)、[09.04 NCCL 拓扑探测与掉速调优](../../09-networking-and-rdma/04-nccl-topology-algorithms-tuning/README.md)、[12.02 训练慢卡与集体通信 Hang 定位](../02-straggler-detection-nccl-hang-flight-recorder/README.md)、[12.05 动态容错与自适应 Checkpoint 节拍协同](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md)、[12.06 推理集群多租户弹性池与 SLO 混部调度](../06-multi-tenant-elastic-pool-and-slo-scheduling/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [12.02](../02-straggler-detection-nccl-hang-flight-recorder/README.md) 中，我们学会了用 `Flight Recorder` 和分阶段时间轴把训练慢卡从受害卡里挑出来；在 [12.05](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) 和 [12.06](../06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) 中，我们又分别优化了训练动态容错节拍与推理多租户混部调度。当公司把这三套能力真正合流到同一座跨机架 GPU 集群后，值班工程师却在某天凌晨收到了一场“全栈同时失明”的连环故障：

集群共有 8 个节点（64 张 GPU，分属 `ToR0` 与 `ToR1` 两台架顶交换机，共享一套后端并行存储 `Storage0`）。节点 `N0`、`N1`、`N4`、`N5` 运行 3D 并行训练（DP=2、PP=2、TP=8），其余节点 `N2`、`N3`、`N6`、`N7` 运行 8 个在线推理副本（TTFT SLO <= 400 ms，ITL SLO <= 40 ms）。

1. **事故一（训练变慢，推理 TTFT 同时飙红，但 GPU 温度和显存全正常）**：凌晨 02:15，训练组触发了异步 Checkpoint 全量落盘，写入带宽冲到 4,200 MB/s；同一分钟内，全部 8 个在线推理副本的 P99 TTFT 从 180 ms 飙升到 495 ms（SLO 达标率跌到 78%）。推理平台值班员只看到 `vLLM` 队列指标告警，误以为遭遇模型算力不足，连续重调度并隔离了 `R-2-0` 副本所在的 4 张健康 GPU，结果越踢卡剩余副本越雪崩。
2. **事故二（ToR 交换机突发 PFC 风暴，自动止损脚本险些清空半座机房）**：02:40，`ToR0` 出现光模块抖动引发 PFC 反压，横跨 `ToR0` 的训练节点 `N0`、`N1` 与推理节点 `N2`、`N3` 同步掉速。一套只看单层异常但没有爆炸半径护栏的自动化脚本，判定这 4 台机器全部“网络不可用”，一口气发起 32 张 GPU 的整排驱逐，直接令训练作业失去半数节点而彻底宕机。
3. **事故三（NCCL Inspector 指标失踪与 10 秒毛刺误杀）**：事后复盘排障平台，工程师开启了 `NCCL_INSPECTOR_PROM_DUMP=1`，却发现高频微批 `AllReduce` 下的局部掉速事件几乎没进仪表盘——原来默认 1,024 槽位的环形缓冲在 30 秒聚合窗里被覆盖掉了 88% 以上；而另一个激进的单窗 Z-score 检测器又把一次持续不到 10 秒的宿主 Python GC 毛刺当成持久慢卡踢掉了健康节点。

这三起事故指向本节唯一的主问题：**当多工作负载共享网络、存储与硬件底座时，为什么各层独立监控仍会互相误导甚至触发“自毁式止损”；我们如何构建跨硬件遥测、NCCL/RDMA 依赖图、Checkpoint 背压与推理路由事件流的统一可观测与全链路 SLO 归因平台？**

---

## 2. 先补齐必要基础：为什么“全量 Trace + 分层均值”走不通？

在真正把训练与推理的信号接到一起之前，必须先解决可观测数据面本身的三个基础误区：**采样失真、口径错位与指标非对称**。

### 2.1 从一个能数清楚的小例子算起：环形缓冲为什么会“静默丢失”异常？

生产环境中，PyTorch Profiler 或 Nsight Systems 不能全天候常驻。Mycroft（SOSP '25，[`arXiv:2509.03018`](https://arxiv.org/abs/2509.03018) §7.3）在 32 张 A100 上的实测表明，开启带调用栈的 Nsight backtrace 会把 Megatron GPT 单步时间从 1,116 ms 拖慢到 1,900 ms，单卡单步产生超过 15 MB（全栈追踪甚至更高）的日志，而轻量通信级追踪每机每步仅 46.8 KB，千机规模也仅约 186 KB、计算开销低于 1%。

因此，工业界常驻采集普遍采用**进程内定长环形缓冲区 + 后台独立转储线程**（例如 PyTorch `FlightRecorder` 与 `NCCL Inspector`）。这就引出一个自然疑问：**既然开了环形缓冲，为什么仪表盘还是会漏掉关键故障？**

我们亲手算一个具体例子。查阅 NCCL `v2.32.7-1`（commit `351f33fd`）源码中的 [`inspector.cc`](evidence/upstream/nccl/inspector.cc-L43-L74.txt) 和官方插件说明 [`README.md`](evidence/upstream/nccl/SOURCE_METADATA.json)：

- 每个通信组（communicator）的已完成集合通信环形缓冲默认容量 `ncclInspectorDumpCollRingSize = 1024`；
- 后台转储线程默认间隔 `ncclInspectorDumpIntervalUsecs = -1`（即运行期不定期转储，仅在通信组销毁时才写出）；
- 一旦开启 Prometheus 文本导出模式（`NCCL_INSPECTOR_PROM_DUMP=1`），插件会强制执行最小 `30,000,000` 微秒（即 `30 s`）的转储间隔以匹配 node exporter 抓取周期（见 [`README.md-L81-L141.txt`](evidence/upstream/nccl/README.md-L81-L141.txt)）。

假设一个 3D 并行训练 Rank 每秒触发 $\lambda_{\text{coll}} = 200$ 次集合通信（包含 TP `AllReduce` / `AllGather`、PP P2P 与 DP `ReduceScatter`），且在梯度同步或微批密集窗口的突发倍率 $\beta_{\text{burst}} = 1.5$。则在单个 $\Delta t_{\text{dump}} = 30\text{ s}$ 窗口内：

$$
N_{\text{expected}} = \lambda_{\text{coll}} \cdot \Delta t_{\text{dump}} = 200 \times 30 = 6{,}000\text{ 条}
$$

$$
N_{\text{peak}} = N_{\text{expected}} \cdot \beta_{\text{burst}} = 6{,}000 \times 1.5 = 9{,}000\text{ 条}
$$

当环形缓冲容量仅为 $R_{\text{ring}} = 1{,}024$ 条时，溢出的记录数为：

$$
N_{\text{drop}} = \max\!\left(0,\; N_{\text{peak}} - R_{\text{ring}}\right) = 9{,}000 - 1{,}024 = 7{,}976\text{ 条}
$$

丢弃率高达 $7{,}976 / 9{,}000 = 88.62\%$！更隐蔽的是，`NCCL Inspector` 默认把超过 `NCCL_INSPECTOR_DUMP_MIN_SIZE_BYTES = 8192`（8 KiB）的操作才记入缓冲，而在 Prometheus 模式下，`nccl_collectives_dropped_total` 计数器默认还是关闭的（须显式打开 `NCCL_INSPECTOR_PROM_DUMP_STATS=1`，参见 [`inspector_otel.cc`](evidence/upstream/nccl/inspector_otel.cc-L546-L586.txt)）。**如果只看均值聚合后的带宽图表而不监控环丢弃率，短时故障尖峰早已在写盘前被环形指针覆盖抹平。**

要做到不丢包，必须满足环形缓冲不溢出不等式：

$$
R_{\text{ring}} \ge \lceil \lambda_{\text{coll}} \cdot \Delta t_{\text{dump}} \cdot \beta_{\text{burst}} \rceil
\quad\Longleftrightarrow\quad
\Delta t_{\text{dump}} \le \frac{R_{\text{ring}}}{\lambda_{\text{coll}} \cdot \beta_{\text{burst}}}
$$

按上述参数反算：如果保留 `1,024` 槽位不变，最大安全转储间隔只有 $1{,}024 / (200 \times 1.5) \approx 3.413\text{ s}$（例如改用 `NCCL_INSPECTOR_OTEL_EXPORT=1` 配合 `2 s` OTLP 推送，此时峰值 600 条完全不溢出）；如果必须按 `30 s` 导出，则安全环容量至少要调到 `9,000` 条（按 2 的幂次取 `16,384`），单通信组内存仅需 $9{,}000 \times 192\text{ B} / 1024 = 1{,}687.5\text{ KiB} \approx 1.65\text{ MiB}$（本节练习一代码已复算验证）。

### 2.2 四层遥测体系的固有盲区与口径陷阱

要把训练与推理装进同一套排障平台，必须明确每一层原生工具能看到什么、**绝对看不到什么**以及常见的口径陷阱：

| 层次 | 代表数据源与固定版本依据 | 核心观测字段 | 固有盲区与常见口径误区 |
| --- | --- | --- | --- |
| 硬件与节点层 | DCGM Exporter、`NCCL RAS` [`diagnostics_xid.cc`](evidence/upstream/nccl/diagnostics_xid.cc-L131-L160.txt) | `DCGM_FI_DEV_SM_CLOCK`、`XID`/`SXid`（半开窗口 `[t_start, t_end)` 去重）、RNIC `PFC Tx` / `ECN` | 看不到分布式依赖关系；Minder 统计显示 55.8% 硬件故障在单机 CPU/GPU/PFC 上呈多对多 OR 映射，无单一指标能覆盖全部故障 |
| 集合通信与同步层 | `NCCL Inspector` (`351f33fd`)、`PyTorch Flight Recorder` (`fd5a8b5c`)、Mycroft Chunk 状态 | `coll_sn`、`busbw_gbs`、`timingSource`、`(pg_id, seq_id, state)`、`(GPU_ready, RDMA_tx, RDMA_done)` | `Flight Recorder` 只见入队/完成三态，不知卡在 NIC 还是对端；`NCCL Inspector` 若降级为 `kernel_cpu` 或 `collective_cpu` 会掺入主机调度延迟；`NCCL RAS` [`progress_monitor.cc`](evidence/upstream/nccl/progress_monitor.cc-L25-L30.txt) 的设备计数拷贝仅暴露停滞，不直接指明因果方向 |
| 训练控制与存储层 | `TorchFT` [`otel.py`](evidence/upstream/torchft/otel.py-L75-L150.txt)、Async Checkpoint 状态 | `step_committed`、暂存队列深度、`ckpt_write_mbps`、OTLP `Resource` 属性 | 单看训练侧步耗时只会把异步 Checkpoint 阻塞归因成“存储慢”，看不到它同时打爆同机架推理的 KV 回源带宽 |
| 在线推理路由层 | `vLLM` (`3a5cc38a`) `tracing/utils.py` & `loggers.py`、`SGLang` (`357bac8c`) `trace_async.py` & `scheduler_stage_metrics.py` | W3C `traceparent`、`SpanAttributes` 延迟拆解、`KVEvents` (`BlockStored`/`BlockRemoved`)、调度阶段重叠标签 | 同步 OTel 会拖慢调度热路径（故 SGLang 用 ZMQ 异步卸载）；`SchedulerStageMetricsRecorder` 注释明确指出端点采样标签 `full/partial/none` **并不度量真实重叠秒数** |

---

## 3. 用具体例子走一遍：一条统一因果图如何看穿跨层伪装？

下面用第 1 节事故中的两个典型切面，走一遍统一因果归因的推演过程，并附上全栈架构流水线图（图源归档于 [`figures/unified-observability-pipeline.mmd`](figures/unified-observability-pipeline.mmd)）。

```mermaid
flowchart TB
  subgraph L1["Layer 1: 常驻低开销采集面 (Always-on Telemetry)"]
    HW["硬件与网络层<br/>DCGM XID/SXid 半开窗口 · SM 时钟 · RNIC PFC/ECN"]
    CCL["集合通信与同步层<br/>NCCL Inspector (kernel_gpu / ring drop) · NCCL RAS · Flight Recorder (3 态) · Mycroft Chunk ①②③"]
    CTL["训练控制与存储层<br/>Async Checkpoint 队列背压 · step_committed · TorchFT OTLP 日志"]
    SRV["在线推理路由层<br/>W3C traceparent · SGLang ZMQ 异步 Span · vLLM SpanAttributes · KVEvents"]
  end

  subgraph L2["Layer 2: 统一四维时空对齐 (Clock & Topology Alignment)"]
    ALIGN["统一事件索引<br/>(cluster_ts_ns, domain_id, topology_coord, causal_link)<br/>跨层关联：GPU ↔ Node ↔ ToR ↔ Storage0 ↔ DP/PP/TP 通信组"]
  end

  subgraph L3["Layer 3: 双向因果归因引擎 (Cross-Stack Attribution)"]
    TR_RCA["训练侧归因<br/>Holmes COG (CC-BFS / P2P-DFS) + Mycroft ①②③<br/>+ 多迭代 MAP 累加 I(d) 剥离 comm_wait 受害卡"]
    SV_RCA["推理侧归因<br/>TTFT 6 段互斥关键路径拆解 + 同域健康副本对照<br/>+ 共享域下钻 (ToR PFC / 共置 Ckpt 存储突发)"]
  end

  subgraph L4["Layer 4: 双门控自动止损状态机 (Continuity + Blast-Radius Guard)"]
    GATE1{"门控 1：连续性 / 多维互证<br/>(非 XID 需连续 >= 2 窗且 MAP 达标)"}
    GATE2{"门控 2：爆炸半径检查<br/>(受影响实体 <= 热备预算?)"}
    ACT_EVICT["局部隔离与切备机<br/>GPU / 单机 PCIe 故障 → Evict & Failover"]
    ACT_THROTTLE["共享域降载与旁路<br/>ToR 风暴 → 流量避让告警<br/>Ckpt 突发 → 存储旁路节流 (0 误杀卡)"]
    ACT_IGNORE["瞬时毛刺静默过滤<br/>记录观测指标，不触发隔离"]
  end

  HW --> ALIGN
  CCL --> ALIGN
  CTL --> ALIGN
  SRV --> ALIGN
  ALIGN --> TR_RCA
  ALIGN --> SV_RCA
  TR_RCA --> GATE1
  SV_RCA --> GATE1
  GATE1 -- "单步抖动未互证" --> ACT_IGNORE
  GATE1 -- "硬 XID 或持续异常" --> GATE2
  GATE2 -- "scope in {gpu, node_io} 且不超预算" --> ACT_EVICT
  GATE2 -- "scope in {tor, shared_storage} 或超预算" --> ACT_THROTTLE
```

### 3.1 例子一：训练单机 PCIe 降级引发集合通信阻塞，谁是罪魁？

假设训练 DP 组包含 `N0`（Rank 0）和 `N1`（Rank 1），单步正常计算 `100 ms`、通信 `20 ms`。第 38 个 10 秒采样窗起，`N0` 主板 PCIe 链路突发降速（可用带宽跌至 `52%`）。

- **表象（传统单层视角）**：所有 Rank 的总步耗时同步拉长；`N1` 因先完成本地计算进入栅栏空等，反而在 `NCCL Watchdog` 上率先倒计时告警。若按首报者隔离，健康的 `N1` 被踢出；若只看端到端步耗时做 Z-score，全员均值一起抬高导致 Z-score 失效（甚至在 XID Hang 时挂死卡没进通信而呈现出“最短总耗时”的负 Z-score 假象）。
- **统一归因走查**：
  1. **Holmes COG 遍历**：在 DP 集合通信组内执行 BFS，发现全组通信耗时同时膨胀（`20 ms → 48 ms`），判断并非单纯某卡算前计算慢（若是计算慢，慢卡的通信等时最短且前序算子异常，其它卡通信本身正常而 `comm_wait` 飙升）。
  2. **Mycroft 三指针下钻**：调取局部通信流上的三指针计数（`① GPU_ready`、`② RDMA_transmitted`、`③ RDMA_done`）。观察到 `N0` 呈 `(①=64, ②=24, ③=24)` 且 `host_pfc_rate = 260`，而同机架 `ToR0` 的全交换机 PFC 仍低于 10；对端 `N1` 的 `GPU_ready = 64`。
  3. **交叉定界**：`① > ②` 且对端就绪，证明数据卡在 `N0` 本机 PCIe/RNIC 发送通道而非全交换机拥塞，作用域精准锁定为 `node_io`（`N0`，共 8 张 GPU），不误伤任何健康节点。

### 3.2 例子二：推理 TTFT 违约到 495 ms，为何凶手在训练 Checkpoint？

同一时刻看事故一中的一条违约推理请求（副本 `R-2-0` 在节点 `N2`，TTFT SLO = 400 ms）：

1. **vLLM `SpanAttributes` 6 段互斥拆解**（练习一实算复现）：
   - `router_ms = 4.0`（0.81%）
   - `queue_wait_ms = 16.0`（3.23%）
   - `kv_fetch_ms = 310.0`（**62.63%**）
   - `prefill_exec_ms = 150.0`（30.30%）
   - `pd_xfer_ms = 12.0`（2.42%）
   - `scheduler_overhead_ms = 3.0`（0.61%）
   - 总观测 TTFT = `495.0 ms`，其中传输与加载占比 `62.63% + 2.42% = 65.05%`。
2. **同域对照与基础设施下钻**：对比健康期同副本的 `prefill_exec_ms = 150 ms`、`observed_p99_itl_ms = 25 ms`，说明算力本身未发生降频（`sm_clock_ratio = 1.0`，温度 `68°C`）；节点与 ToR 交换机的 `PFC` 也都在安全水位（`12` 和 `15`）。但把同一时间窗口对齐到 `Storage0` 和训练控制面后，系统立刻发现 `colocated_ckpt_active = True` 且 `shared_storage_write_mbps = 4,200 MB/s`。
3. **根因定性**：这是典型的 `colocated_ckpt_or_host_nic_contention`（共享存储域 `shared_storage` 耦合竞争）。**如果把推理副本踢掉重拉，不仅无济于事，还会进一步扩大缺口；正确动作是向训练控制面下发 [12.05](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) 的异步 Checkpoint 背压节流指令，零驱逐直接恢复推理 TTFT。**

---

## 4. 从原理走到当前代码

本节把工程实践与四项核心系统（`NCCL Inspector`/`RAS`、`PyTorch Flight Recorder`、`vLLM`/`SGLang`、`Holmes`/`Mycroft`/`Minder`）的一手源码对齐到统一的四层平台模型上。

### 4.1 统一事件对齐与无偏采样原则

为了把训练与推理、软件 Span 与硬件计数合并到同一查询引擎，每个事件至少归一化为四维索引：

$$
e = \bigl(\text{cluster\_ts\_ns},\; \text{domain\_id},\; \text{topology\_coord},\; \text{causal\_link}\bigr)
$$

- **时间口径对齐与退化防御**：在 `NCCL Inspector` [`inspector.cc`](evidence/upstream/nccl/inspector.cc-L1709-L1755.txt) 中，插件对同一操作按严格优先级选择计时源：`inspectorTimingSourceKernelGpu`（GPU 硬件核时间戳）> `inspectorTimingSourceKernelCpu` > `inspectorTimingSourceCollectiveCpu`。默认开关 `NCCL_INSPECTOR_REQUIRE_KERNEL_TIMING=1` 会直接丢弃无 GPU 核计时的退化事件；在统一平台入库时必须保留 `timingSource` 字段，严禁把 CPU 回退时间戳与 GPU 硬件耗时混在一起做 Z-score 比较。
- **跨窗扫描去重**：`NCCL RAS` 的 XID 扫描器 [`diagnostics_xid.cc`](evidence/upstream/nccl/diagnostics_xid.cc-L131-L160.txt) 在 RAS 线程启动前同时锚定 `CLOCK_MONOTONIC` 与 `CLOCK_REALTIME` 游标，每次扫描严格读取半开区间 `[start, end)`，确保连续巡检绝不把同一条 XID 错误重复累加两次，防止误触发多次驱逐。
- **零热路径阻塞的端到端链路**：
  - 推理侧：`vLLM` 通过 [`tracing/utils.py`](evidence/upstream/vllm/tracing_utils.py-L16-L60.txt) 的 `TRACE_HEADERS` (`traceparent`, `tracestate`) 透传全局调用链，并用 `PrometheusStatLogger`（[`loggers.py`](evidence/upstream/vllm/loggers.py-L1180-L1285.txt)）暴露分类等待理由（`CAPACITY` vs `DEFERRED`）与按源缓存命中量；`SGLang` 在 [`trace_async.py`](evidence/upstream/sglang/trace_async.py-L16-L56.txt) 中更进一步：调度线程只生成 64-bit `span_id` 并通过 ZMQ PUSH/PULL 把事件批量发往独立 exporter 进程，经 `last_span_context` 串联跨进程父子边，把全部 OTel 序列化开销剥离出推理关键路径。
  - 训练侧：`TorchFT` 通过 [`otel.py`](evidence/upstream/torchft/otel.py-L75-L150.txt) 借助 `TeeLogExporter` 与 `BatchLogRecordProcessor` 将 Quorum 与 Checkpoint 故障日志直推 OTLP 管道；`PyTorch Flight Recorder`（[`FlightRecorder.hpp`](evidence/upstream/pytorch/FlightRecorder.hpp-L16-L150.txt)，`version_val = "2.10"`）在每卡保留 2,000 条环形记录，记录 `scheduled` / `started` / `completed` 三态以配合被动按需转储。

### 4.2 跨层归因算法：COG 渐进搜索、Mycroft 三指针与 MAP 多迭代聚合

直接拉取千卡全量算子日志会在诊断瞬间打爆管理网。Holmes（NSDI '25 §4.3—§4.4）在 9—10K 算子规模下实测，全量收集需要 `24.36 GB/iter`，而先构造**通信分组归约图（COG）** $\hat{G} = (O, C, E)$ 再按需渐进拉取可将单步流量压缩至 `0.84 GB/iter`（降幅 `96.6%`），在 8,192 卡上于 `30.3 s` 内完成根因定位：

1. **分组归约**：把数千张 GPU 上的集体通信按通信组（`DP` / `EP` / `TP` 对应 NCCL communicator）合并为稀疏边，仅 P2P 保留点对点连接。
2. **CC-BFS 与 PP-DFS 双向回溯**（Holmes Algorithm 1）：
   - 当某监控卡上报集合通信异常时，在对应通信组内做 **BFS**：若仅有一张卡在该集合通信算子表现正常而其余全员超时，说明其他卡在等它，立刻回溯该卡前序计算算子；若全员该通信均异常，则定性为网络或通信传输故障。
   - 当异常落在 PP `Send`/`Recv` 时，沿对端阶段做 **DFS** 顺藤摸瓜。
3. **Mycroft 机内/机间三指针不变量**（Mycroft SOSP '25 Table 4）：一旦进入网络或传输分支，对比 `(① GPU_ready, ② RDMA_transmitted, ③ RDMA_done)` 计数：
   - `① = ② = ③ = 0`：未初始化或上游算子未入队（联动 `Flight Recorder` 与 `py-spy`）；
   - `① > ②`：已准备好未发包，检查对端是否 `GPU_ready = 0`，否则锁定本机 PCIe/RNIC 发送阻塞；
   - `② > ③`：已发包未收齐 CQE，若对端已挂死则为对端失败，否则锁定网络丢包或拥塞；
   - `① = ② = ③ > 0`：网络与发送无滞留，瓶颈在 GPU 计算或 SM 拷贝本身。
4. **跨迭代 Pearson 相关率与 MAP 累加**（Holmes §4.4）：在时间窗口 $[t_s, t_s + T)$ 内，计算异常算子耗时 $x$ 与整体步耗时 $I$ 的相关度 $R(x, t_s, T) = \frac{\text{Cov}(x, I)}{\sigma_x \sigma_I}$，累加进对应嫌疑设备（GPU 或通信路径上的交换机/链路）的异常分 $I(d)$ 中，结合先验概率输出 Top-$K$ 疑凶。

### 4.3 双门控自动止损状态机（Continuity + Blast-Radius Guard）

高准确率归因之后，最危险的工程误区是“只要报了异常就立刻自动踢卡”。我们的状态机强制引入两道硬门控（对应 [`answers.py`](code/answers.py) 中的 `simulate_observability_policy`）：

1. **门控一：连续性互证门控（防止毛刺误杀）**：借鉴 Minder（NSDI '25 §3.2）连续性过滤与 Holmes 跨窗口累计思想，除明确致命硬件故障（如 `XID 48/63/64/74/79/94/95` 高置信直通触发）外，其他性能退化（计算慢卡、PCIe 降级、ToR 拥塞、存储竞争）必须满足**连续至少 $W_{\text{cont}} = 2$ 个采样窗出现且累计 MAP 置信分达到门限**才允许切换为可行动告警。
2. **门控二：作用域与爆炸半径护栏（防止自毁式驱逐）**：
   - 若归因作用域为局部硬件（`scope in {"gpu", "node_io"}`）且待驱逐 GPU 数不超过集群热备余量（参考 [12.05](../05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/README.md) 的动态 Erlang-B 备机池），执行 `evict_and_failover`（隔离节点并用热备顶替）；
   - 若归因作用域落在共享基础设施（`scope == "tor"` 涉及整机架交换机，或 `scope == "shared_storage"` 涉及共享并行存储/Checkpoint），**硬性禁止节点驱逐**，转而自动执行 `reroute_and_throttle_tor`（将在线推理路由权重切离受影响 ToR 并上报网络工单）或 `throttle_async_ckpt`（限流训练侧异步落盘带宽，立竿见影保住在线 TTFT）。

---

## 5. 工程上怎样选择与验证

### 5.1 关键设计取舍与失效边界

| 设计维度 | 典型方案 | 收益 | 代价与失效条件 |
| --- | --- | --- | --- |
| 通信采集粒度 | Op 级（Flight Recorder）vs Flow+Chunk 级（Mycroft）vs Kernel 级（Nsight） | Mycroft 开销 `< 1%`、单机每步 `46.8–186 KB` 即可拆出机内/网络原因 | Mycroft 无法单独区分刻意 overlap 与真拥塞，仍需与框架执行图配合；NCCL Inspector Prometheus 模式必须防 30 s 环溢出 |
| 推理追踪架构 | 同步 OTel Span vs `SGLANG_TRACE_ASYNC=1` ZMQ 异步卸载 | 异步卸载将 Span 构建移出调度器关键路径，保留完整跨进程因果链 | 异步队列积压时存在尾部追踪丢失风险，生产建议仅对慢请求或按 `SGLANG_TRACE_LEVEL` 采样开启详细级追踪 |
| 止损响应速度 | 单窗即踢（`W=1`）vs 双窗连续门控（`W=2`）+ 硬 XID 直通 | 10 s 级单步抖动误报降至 0%，硬宕机 XID 仍能 1 窗（<= 10 s）秒级响应 | 软退化多等 1 个窗（均值检测延迟从 1.0 tick 升至 1.8 tick），对超短命作业收益减小 |
| 共享域故障动作 | 统一驱逐节点 vs 作用域分级止损（驱逐 vs 降载/切流） | ToR 风暴与 Checkpoint 突发下 0 误杀健康卡，保住集群可用性与在线 SLO | 若物理 ToR 彻底断网而非轻微抖动，仅做推理切流无法自愈训练，仍须触发人工或调度器重排机架 |

### 5.2 64 卡共享集群多随机种子 CPU 仿真实验验证

为验证上述机制在混合负载与多类交错故障下的实际表现，我们在 [`code/run_answers.py`](code/run_answers.py) 构建了一个可复现的纯 CPU 64 卡集群仿真器（8 节点 × 8 GPU，分属 `ToR0`/`ToR1` 并共享 `Storage0`；4 节点跑 3D 并行训练，4 节点跑 8 个推理副本）。每个随机种子模拟 120 个 10 秒采样窗（共 20 分钟），依次注入 6 类事件：1 窗瞬时计算抖动、单卡热降频慢卡（健康快卡率先报 Watchdog）、单节点 PCIe 降宽引发主机 PFC、Checkpoint 写突发打穿推理 `kv_fetch_ms`、ToR 交换机 PFC 风暴以及静默 `XID 79` 挂死。

下表汇总了 4 个随机种子（`[42, 101, 2027, 9001]`）下的实测均值（原始 JSON 见 [`results.json`](evidence/runs/cpu/results.json)，属基于合成遥测流的 CPU 仿真实验，非真实 GPU 集群压测）：

| 归因与止损策略 | 根因精准率 | 根因召回率 | 误驱逐健康 GPU 数 | 正确隔离故障 GPU 数 | 毛刺误报次数 | 平均检出延迟（ticks） | 集群有效可用率 | 推理 SLO 达标率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_first_reporter`（首报者隔离） | 0.00% | 0.00% | 8.75 | 0.0 | 1.0 | 120.00 | 64.22% | 89.48% |
| `single_layer_zscore`（单层步耗时 Z-score） | 0.00% | 0.00% | 33.25 | 0.0 | 1.0 | 120.00 | 51.56% | 48.09% |
| `cross_layer_no_guard`（跨层归因无门控） | 83.33% | 100.00% | 32.50 | 10.0 | 1.0 | 1.00 | 81.32% | 82.09% |
| **`unified_cog_map_guarded`（统一图归因 + 双门控）** | **100.00%** | **100.00%** | **0.00** | **10.0** | **0.0** | **1.80** | **98.80%** | **99.21%** |

从实验结果可以直观看到三处关键分水岭：

1. **为什么 `naive_first_reporter` 与 `single_layer_zscore` 精准率和召回率均为 0%**：首报者每次都错踢最先到达栅栏的健康卡（误踢 8.75 张卡），不仅没修好故障，还白白砍掉集群有效可用率（64.22%）；而单层总耗时 Z-score 因同步栅栏拉齐了全员步耗时，甚至在推理 `kv_fetch` 飙高时把 4 个节点下的推理副本卡一并踢光（误驱逐 33.25 张卡，把推理 SLO 达标率打崩到 48.09%）。
2. **为什么仅有跨层归因还不够（`cross_layer_no_guard` 仍误杀 32.5 张卡）**：`cross_layer_no_guard` 能准确找到全部 5 类真实故障（Recall 100%），但缺少连续性门控导致被 10 秒瞬时毛刺骗出 1 次误报，且缺少爆炸半径护栏导致遇到 `ToR` 风暴时直接驱逐该交换机下整整 32 张健康 GPU，令集群可用率跌至 81.32%。
3. **双门控统一归因（`unified_cog_map_guarded`）**：以仅多等 0.8 个 tick（1.80 ticks）的代价，把瞬时毛刺误报和误驱逐双双压到 0.0，在 `ToR` 风暴与 `Checkpoint` 竞争下通过切流与写节流保留了全量健康 GPU，使有效可用率达到 98.80%、推理 SLO 守在 99.21%。

---

## 6. 代码练习

本节两道练习均仅依赖 Python 标准库（兼容 Python 3.9+），模板在 [`code/exercises.py`](code/exercises.py)，参考实现在 [`code/answers.py`](code/answers.py)，完整验收测试在 [`code/test_answers.py`](code/test_answers.py)。

### 练习一：建立基础模型（环形缓冲不丢包核算、Mycroft 三指针判定与推理关键路径拆解）

在 `code/exercises.py` 中实现以下三个基础函数（接口签名已给出）：

1. `compute_ring_buffer_drop_bound(cfg: RingBufferConfig) -> RingBufferReport`：给定集合通信触发率、突发倍数、转储周期、环形缓冲槽位与单条字节数，输出是否溢出、丢弃数量与比例、最小安全槽位数、2 的幂次建议槽位数及最大安全转储间隔；对非正参数抛出 `ValueError`。
2. `classify_mycroft_chunk_state(local_state: ChunkProgress, remote_state: ChunkProgress | None = None) -> ChunkDiagnosis`：依据 Mycroft 表 4 逻辑，由 `(gpu_ready_chunks, rdma_transmitted_chunks, rdma_done_chunks)` 与对端状态分类出 `not_started`、`not_transmitted`（区分本端 PCIe/RNIC 阻塞与对端未就绪）、`not_delivered`（区分网络丢包与对端挂死）、`gpu_not_ready` 及 `counter_skew` 异常情况。
3. `attribute_serving_slo_breach(req: ServingTraceSample, infra: InfraTelemetryWindow, healthy_peer_prefill_ms: float, healthy_peer_decode_itl_ms: float) -> ServingAttribution`：完成 6 段互斥 TTFT 份额计算、TTFT/ITL 违约判定，并结合同域基线与基础设施信号（XID、Checkpoint 写入带宽、Host/ToR PFC、GPU 温度与降频比例）输出唯一根因与作用域。

**验收条件**：通过 `unittest` 中 `TestRingBufferAndMycroft` 与 `TestServingAttribution` 全部测试。

<details>
<summary>详解与参考答案</summary>

1. **解题思路**：
   - 环形缓冲的关键是把“平均速率”换成“突发峰值 $\lambda \cdot \Delta t \cdot \beta$”，避免 `NCCL Inspector` 在 Prometheus 强制 30 s 间隔下发生静默覆盖；
   - Mycroft 三指针利用单调流水约束 $\text{GPU\_ready} \ge \text{RDMA\_tx} \ge \text{RDMA\_done}$：哪两个相邻指针之间出现明显剪刀差，瓶颈就在两指针对应的硬件边界上；
   - 推理 SLO 归因先剥离“未违约”和“致命 XID”，再优先判断传输份额是否超过 25% 以定位共享存储／ToR 拥塞，最后才检查算力降频与调度队列积压，避免把外部存储抢占误判成算力不足。
2. **完整代码**：见 [`code/answers.py`](code/answers.py) 第 125–305 行。
3. **运行命令与真实验证记录**：
   - 命令：`PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/07-unified-observability-and-slo-attribution/code -p "test_*.py" -v`
   - 预期与实测输出：8 项测试全部 `OK`（已在 Python 3.12、`-O` 模式及 Python 3.9 通过，原始日志见 [`unittest.txt`](evidence/runs/unittest.txt)、[`unittest-py39.txt`](evidence/runs/unittest-py39.txt)）。
4. **边界条件与常见错误**：
   - 忘记处理 `NCCL_INSPECTOR_PROM_DUMP=1` 最小 30 s 限制或忽略非 2 幂次槽位向上取整；
   - 计数器出现逆序（`tx > gpu_ready`）时未识别 `counter_skew` 而落入默认分支；
   - 推理各段耗时全 0 时未做除零保护。

</details>

### 练习二：解决一个工程情境（64 卡共享集群统一归因与双门控自动止损仿真）

在 `code/exercises.py` 中实现 `generate_cluster_scenario(...)` 与 `simulate_observability_policy(...)`，在 8 节点 64 GPU（训练与在线推理共享 `ToR0`/`ToR1` 和 `Storage0`）的 120-tick 多故障trace上，对比 `naive_first_reporter`、`single_layer_zscore`、`cross_layer_no_guard` 与 `unified_cog_map_guarded` 四种策略。

**验收条件**：

- `unified_cog_map_guarded` 在 4 个随机种子下均达到 `root_cause_precision == 1.0`、`root_cause_recall == 1.0`、`false_evictions == 0`、`noise_false_alarms == 0`；
- 在有效可用率与推理 SLO 达标率上显著优于其余三项基线；
- 运行 `run_answers.py` 能通过 TOCTOU 防护原子导出生成 `results.json` 且拒绝覆盖已存在文件。

<details>
<summary>详解与参考答案</summary>

1. **核心机制**：
   - **训练侧**：用按角色隔离的 MAD 鲁棒 Z-score（`compute_ms` 高且 `comm_wait_ms < 20 ms`）捕捉计算慢卡；用 Mycroft `① > ②` + 本机高 PFC 识别 `node_io`；用多节点高 `tor_pfc_rate` 识别 `tor` 域故障；用 `XID in FATAL_XID_CODES` 走立即高置信通道。
   - **推理跨层耦合**：当训练侧 `ckpt_write_mbps >= 2,400` 且推理副本 `kv_fetch_ms > 200 ms` 同窗共现时，归因为 `shared_storage` 竞争而非推理副本故障。
   - **双门控**：非硬 XID 事件需连续 2 窗出现且 MAP 累计分 $\ge 2.0$ 才触发；触发后仅 `gpu`/`node_io` 允许驱逐节点，`tor` 与 `shared_storage` 转为流量避让或 Checkpoint 写节流。
2. **完整代码与导出验证**：见 [`code/answers.py`](code/answers.py) 与 [`code/run_answers.py`](code/run_answers.py)。运行命令见 [`code/README.md`](code/README.md)，4 种子汇总结果归档于 [`results.json`](evidence/runs/cpu/results.json)，`mypy --strict` 与 `ruff` 全量检查均零告警通过（[`mypy.txt`](evidence/runs/mypy.txt)、[`ruff.txt`](evidence/runs/ruff.txt)）。
3. **仿真边界**：本练习用离散 10 秒窗与固定故障倍增系数近似真实多机集群遥测，旨在定量比较“有无跨层依赖图、有无连续性与爆炸半径门控”的机制差异，不能替代真实生产硬件上的 NCCL/RDMA 混沌演练。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么全集群同时报 `NCCL timeout` 时，往往最先报错的 Rank 反而是最健康的卡？ | 最健康的卡计算最快、最早到达集合通信栅栏并开启 Watchdog 计时器，因此最先耗尽超时窗口打印错误并退出；真正卡死在前序计算、DataLoader 或硬件挂死（XID）的故障卡还没进入通信调用或已无响应，必须结合 `Flight Recorder` 全员三态表与 COG 搜索逆向锁定。 |
| 实现分析 | 开启 `NCCL Inspector` 的 Prometheus 导出后，为什么长跑作业偶尔会发现某些短时集合通信掉速记录丢失？如何从源码参数上解决？ | `NCCL_INSPECTOR_PROM_DUMP=1` 强制至少 `30 s` 导出间隔，而默认 `ncclInspectorDumpCollRingSize = 1024` 在高频微批下会溢出覆盖旧记录。应打开 `NCCL_INSPECTOR_PROM_DUMP_STATS=1` 监控 `nccl_collectives_dropped_total`，并按 $\lambda \cdot \Delta t \cdot \beta$ 调大环形槽位，或改用 `NCCL_INSPECTOR_OTEL_EXPORT=1` 配合 `2 s` 级 OTLP 推送。 |
| 方案选择 | 为什么在共享集群上“全链路归因准确”还不够，自动化止损还要加“爆炸半径门控”？ | 当故障位于共享 ToR 交换机或共享并行存储（如异步 Checkpoint 抢占带宽）时，准确归因会让整台交换机下的数十张卡或全部推理节点同时呈异常。如果止损器不分作用域一律做节点驱逐，会瞬间抽空半座机房算力；加上门控后，局部故障走驱逐切备机，共享域故障自动降级为切流避让或写限流。 |
| 排障验证 | 线上遇到推理 P99 TTFT 突然从 180 ms 飙升到 500 ms，GPU 利用率与温度却正常，你会按什么顺序下钻验证？ | 先查请求 OTel `SpanAttributes` 确认耗时集中在 `queue_wait`、`kv_fetch` 还是 `prefill_exec`；若集中在 `kv_fetch` / `pd_xfer` 且同副本 `ITL` 与健康基线无异，再对齐同时间窗内宿主网卡 `host_pfc_rate`、交换机 `tor_pfc_rate` 以及共置训练作业的异步 Checkpoint 写入带宽（`shared_storage_write_mbps`），区分本机网卡、ToR 拥塞与存储抢占。 |

---

## 8. 适用范围与延伸

- **教学简化与硬件验证边界**：本文所引用的 `MegaScale`、`Minder`、`Holmes`、`Mycroft` 生产实测数据分别基于其原论文描述的 A100/H800 万卡级训练集群；本节归档的可执行仿真在纯 CPU 环境完成，用于隔离并验证跨层归因算法与止损门控的逻辑有效性，真实集群部署前仍需结合具体硬件型号（如 H100/B200 与 RoCE/IB 交换机配置）标定阈值与先验概率。
- **常见误区**：① 误把 `NCCL Inspector` 的 `collective_cpu` 回退计时当成纯 GPU 通信耗时；② 误把 `SGLang` `SchedulerStageMetricsRecorder` 的端点重叠标签（`full`/`partial`）当成精确的重叠秒数；③ 仅凭单指标阈值或首报超时做自动踢卡。
- **下一步建议**：可回看 [第 12 章总览](../README.md) 梳理大规模训练与推理可靠性闭环，或依据 [选题路线](../../../ROADMAP.md) 探索《大规模异构推理集群 PD 角色弹性转换与带宽治理》（`12.08`）。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
