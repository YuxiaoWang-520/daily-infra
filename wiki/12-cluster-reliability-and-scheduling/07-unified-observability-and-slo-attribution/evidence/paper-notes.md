# 第 12.07 节一手论文与架构笔记

检索日期：`2027-01-01T11:02:00+08:00`。以下全部结论均核对自 `.cache/upstream/papers/` 本地归档文本或 PDF，并明确区分论文原始测量环境与本节 CPU 仿真边界。

## 1. MegaScale (arXiv:2402.15627)

- **题名与作者**：*MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs*，Ziheng Jiang 等（ByteDance & Peking University），2024-02-23。
- **本地缓存**：`.cache/upstream/papers/2402.15627.html` / `2402.15627.txt`（§4.1—§5.2）。
- **核心机制**：
  1. **非侵入式 CUDA Event Monitor（§5.1）**：摒弃在生产开启全量 PyTorch Profiler 带来的同步开销，改用异步 CUDA Event 记录关键阶段时间并逐行写入本地缓冲，再由独立 streamer 进程经 Kafka 送入分析数据库；生产热力图发现约 `0.5%` 机器出现长尾慢化即可拖垮整批 MFU，剔除异常节点后各次运行的峰值 MFU 恢复一致。
  2. **多粒度混合采集（§4.2）**：RDMA 流量监控区分“秒级健康/配置检查（ECN/PFC/QoS/link flapping）”与“毫秒级拥塞与物理带宽打满诊断”。
  3. **3D 拓扑超时逆向定位（§5.2）**：当概率性 NCCL Hang 触发全集群超时时，**健康节点等待超时并写出当前操作日志，而真正卡死的故障节点可能挂死无日志**；结合 DP/PP/TP 逻辑拓扑图即可避免误踢先报超时的健康节点。
- **局限**：CUDA Event Monitor 仍偏重计算与粗粒度通信段，当慢卡由单条 NCCL channel 或 PCIe 局部退化引起时，缺少通信算子内 Chunk/Flow 进度视图。

## 2. Minder (USENIX NSDI '25 / arXiv:2411.01791)

- **题名与作者**：*Minder: Faulty Machine Detection for Large-scale Distributed Model Training*，Yangtao Deng 等（Tsinghua, ByteDance, Northeastern, Harvard），arXiv 2024-11-04 / NSDI 2025。
- **本地缓存**：`.cache/upstream/papers/2411.01791.html` / `2411.01791.txt`（§2.1—§4.4）。
- **核心观测与数据（§2.3 Table 1 / Table 2）**：
  1. 7 个月生产故障分布：主机内硬件故障占 `55.8%`（其中 ECC 错误 `38.9%`、PCIe 降级 `6.6%`、NIC 掉线 `5.7%`、GPU 掉卡 `2.0%`、NVLink 错误 `1.7%`、AOC 错误 `0.9%`），主机内软件占 `28.0%`（CUDA 执行错误 `14.6%`、GPU 执行错误 `7.7%`、HDFS 错误 `5.7%`），机间网络失联 `6.0%`。
  2. **无单一万能指标**：ECC 错误有 `80.0%` 可由 CPU 指标指示、`65.7%` 由 GPU 指标指示，而 PCIe 降级 `100%` 体现在 PFC 飙升但 CPU 指示率 `0.0%`、GPU 仅 `8.3%`。因此“指标与故障之间是多对多的 OR 关系”，不能把异构指标硬揉进单一监督模型。
- **四大设计原则（§3.1—§3.4）**：
  1. **机器级对称性（Similarity）**：3D 并行在同构角色机器间产生高度相似的秒级负载曲线，通过比对跨机去噪向量欧氏距离发现异常机，摆脱任务特定绝对阈值依赖；
  2. **异常连续性（Continuity）**：生产抖动多为瞬时毛刺，而真实退化通常持续超过 5 分钟，因此以连续时间窗（如 4 分钟）过滤突发噪声；
  3. **分指标 LSTM-VAE 去噪**：每个指标独立建模；
  4. **决策树指标优先级**：按跨机 Z-score 区分度排序（CPU、GPU、PFC、NVLink 位于树根优先检查）。
- **生产实测指标**：平均 `3.6 s` 做出反应，precision `0.904`、F1-score `0.893`。

## 3. Holmes (USENIX NSDI '25)

- **题名与作者**：*Holmes: Localizing Irregularities in LLM Training with Mega-scale GPU Clusters*，Zhiyi Yao 等（Fudan, Tencent, UChicago），USENIX NSDI '25（2025-04-28—30），pp. 523–541。
- **本地缓存**：`.cache/upstream/papers/nsdi25-holmes.pdf`（§3—§5）。
- **核心发现（§3.1）**：
  1. **$\delta$-Irregularity 隐性拖慢的损失高于硬宕机**：在 `352—8,192` 卡 H800 集群 3 个月观测中，8,192 卡作业的异常迭代频率达 `0.17`（近 352 卡的 3 倍），一个月由性能波动、毛刺与持久退化累积浪费 `32.38 小时`，其中 `86.2%` 的人工定位超过 `4 小时`。
  2. 异常毛刺主因占比（Figure 5b）：机间网络问题（fabric、link flapping、链路故障、NIC）占 `41.6%`，GPU 执行占 `34.6%`。
- **三大核心算法（§4.2—§4.4）**：
  1. **CommOps 轻量日志 + 分布漂移自适应随机森林**：仅记录通信算子日志，定期对树分裂阈值施加均值漂移偏移（如月度步耗时上升 `5.92%—7.03%` 时平移节点阈值，无需重新标注训练）。
  2. **通信分组归约 COG（$\hat{G} = (O, C, E)$）与按需渐进拉取（Algorithm 1）**：把 4,096 卡原始二部图 `6.71e10` 条边按通信组（`DP/EP/TP`）压缩为稀疏组边；对 CC 采用 **BFS**（同组仅 1 张卡该集合通信正常而其余均超时等待，则追溯该卡前序算子定位慢计算；若全员该通信异常则归因为网络），对 PP P2P 采用 **DFS** 顺着依赖链回溯。仅拉取搜索路径触及的 GPU 日志，在 9—10K 算子规模下把单步拉取流量从 `24.36 GB` 压到 `0.84 GB`（降幅 `96.6%`）。
  3. **跨迭代 Pearson 相关率 + MAP 定位**：计算异常算子耗时与整步迭代耗时的皮尔逊相关系数 $R(x, t_s, T)$，分别累加到责任 GPU（计算问题）或路径上物理链路/交换机（网络问题）的异常指标 $I(d)$ 中，输出 Top-$K$ 疑凶（默认 $K=2$）。
- **实测效果（§5）**：模拟精度 `97.21%`（2,048 卡 `97.2%`、8,192 卡 `88.2%`）；3,072 卡平均端到端定位延迟 `21.2 s`（8,192 卡 `30.3 s`，比基线快 `6.52×`）。

## 4. Mycroft (SOSP '25 / arXiv:2509.03018)

- **题名与作者**：*Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training*，Yangtao Deng 等（Tsinghua, ByteDance, CUHK, Harvard），SOSP '25（2025-09 arXiv:2509.03018）。
- **本地缓存**：`.cache/upstream/papers/2509.03018.html` / `2509.03018.txt`（§2.3—§7.4）。
- **关键突破（§3.2—§5.3）**：
  1. **填补 Op-level 与 Kernel-level 之间的鸿沟**：Op 级（如 Kineto / Flight Recorder）看不到 NCCL 内部卡在哪里；Kernel 级（如 Nsight / NPKit）要么产生 `15 MB/iter` 以上巨量追踪、要么令 busbw 暴跌至约三分之一。Mycroft 采用 **Flow-level（channel/QP）+ Chunk-level（几 MB 切片进度计数器）**，每机器每迭代仅产生 `46.8 KB`（千机规模约 `186 KB`，万卡日均约 `3 TB/day`），GPT 迭代开销 `< 1%`（`1116 ms → 1119 ms`）。
  2. **三指针状态机定位机内与机间根因（Table 4）**：追踪 `① GPU_ready`、`② RDMA_transmitted`、`③ RDMA_done` 三个 chunk 累计计数：
     - `① = ② = ③ = 0`：未初始化或上游阻塞；
     - `① > ②`：数据已在 GPU 就绪但未发出 → 若对端 `GPU_ready = 0` 则为对端未就绪，否则为**本端 PCIe / RNIC 发送阻塞**；
     - `② > ③`：已发送未收齐 CQE → 若对端停摆则为对端失效，否则为**网络丢包或拥塞延迟**；
     - `① = ② = ③ > 0`（且进展缓慢）：RDMA 与网络通道畅通，问题在 **GPU 计算或 SM 拷贝慢**。
  3. **采样触发 + 被动联动（§4.3, §6.2）**：每个 DP 组至少采样 1 个 Rank（上限 10 个 Rank）做常驻触发（10 秒轮询，吞吐腰斩或间隔翻倍或无完成记录即触发），命中后拉取最近 10 s 局部日志，并联动 `py-spy` 栈聚合网格与 PyTorch `Flight Recorder` 定位死锁或 DataLoader 卡死。
- **生产数据（§7.4）**：90% 卡死在 `15 s` 内触发、全部根因分析在 `1 min` 内完成（约 60% 在 `20 s` 内），1,253 次根因分析中在 705 例定位到单条异常网络流。
