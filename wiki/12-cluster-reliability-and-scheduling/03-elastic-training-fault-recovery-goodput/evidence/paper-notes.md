# 论文与一手技术报告阅读笔记（第 12.03 节）

检索与核验时间：`2026-12-02T17:41:45+08:00`（`Asia/Shanghai`）。
说明：本笔记整理支撑第 12.03 节（大规模训练弹性容错、热备节点、快速重启与 ETTR／Goodput 建模）的核心原始论文与系统报告。受限于期刊／会议版权条款，本目录仅归档阅读笔记与推导对照，不重新分发受版权保护的论文 PDF 原文；所有条目均保留可精确定位的 DOI、arXiv ID 或官方仓库链接。

---

## 1. Young (1974) — 一阶最优 Checkpoint 间隔

- **题名**：*A First Order Approximation to the Optimum Checkpoint Interval*
- **作者**：John W. Young
- **发表信息**：*Communications of the ACM (CACM)*, Vol. 17, No. 9, pp. 530–531, September 1974
- **DOI**：`10.1145/361147.361115`（`https://doi.org/10.1145/361147.361115`）
- **访问日期**：`2026-12-02`
- **核心符号与假设**：
  - 故障到达服从速率为 $\lambda = 1 / M$ 的齐次泊松过程（指数分布故障间隔，均值 $M = \text{MTBF}$）。
  - $T_c$（本文中记为 $I$ 或 $\tau$）：两次 checkpoint 之间的纯计算间隔；$T_s$（本文中记为 $C_{\text{block}}$）：一次同步 checkpoint 阻塞计算的耗时。
  - 一阶假设：$C_{\text{block}} \ll M$ 且 $I \ll M$，忽略保存与恢复期间的二次故障，且近似认为故障在 $[0, I]$ 内均匀分布（平均回滚损失 $I / 2$）。
- **核心公式**：
  - 每单位故障周期内的 checkpoint 总耗时约为 $\frac{M}{I} C_{\text{block}}$，加上平均一次回滚损失 $\frac{I}{2}$。
  - 对总浪费函数 $W(I) = \frac{C_{\text{block}} M}{I} + \frac{I}{2}$ 求导并令 $W'(I) = 0$，得经典一阶最优间隔：
    $$I_{\text{Young}}^* = \sqrt{2 C_{\text{block}} M}$$
- **工程边界与与本节对应**：
  - 在大集群中若使用同步 checkpoint（例如 $C_{\text{block}} = 8\text{ min}$、$M = 180\text{ min}$），$I^* = 53.7\text{ min}$ 已达 $M$ 的 $30\%$，一阶近似会低估“周期内发生故障导致 checkpoint 尚未完成就被打断”的概率；因此本节练习一同时实现了精确连续时间更新过程（Poisson renewal）公式与 Monte Carlo 离散事件仿真进行对照。

---

## 2. Daly (2006) — 高阶最优 Checkpoint 间隔与恢复期故障修正

- **题名**：*A higher order estimate of the optimum checkpoint interval for restart dumps*
- **作者**：John T. Daly
- **发表信息**：*Future Generation Computer Systems (FGCS)*, Vol. 22, Issue 3, pp. 303–312, February 2006
- **DOI**：`10.1016/j.future.2004.11.016`（`https://doi.org/10.1016/j.future.2004.11.016`）
- **访问日期**：`2026-12-02`
- **核心贡献**：
  - 构建包含故障期间回滚、重启加载耗时 $R$ 以及 checkpoint 写入期间发生故障的完整墙钟耗时目标函数，使用 Lambert $W$ 函数与微扰展开得到高阶最优间隔。
  - 当 $C_{\text{block}} < 2 M$ 时，著名的 Daly 修正形式（保留到 $O(C_{\text{block}})$ 项）为：
    $$\tau_{\text{Daly}}^* = \sqrt{2 C_{\text{block}} (M + R)} - C_{\text{block}} \quad \text{或经典无 } R \text{ 项展开}\quad \tau_{\text{Daly},0}^* = \sqrt{2 C_{\text{block}} M} - C_{\text{block}}$$
    （精确形式通过最大化有效推进率，在 $C_{\text{block}} \ll M$ 时收敛到 Young 公式 $\sqrt{2 C_{\text{block}} M}$，而当 $C_{\text{block}}$ 不可忽略时比 Young 公式略短，且在 $R$ 较大时考虑到重启损耗会略微调整周期）。
  - 同时明确指出：在泊松故障率 $\lambda$ 下，一段长为 $I$ 的计算段在遭遇故障时，条件期望回滚时间并非简单的 $I / 2$，而是精确的截断指数均值：
    $$\mathbb{E}[\text{loss} \mid T_{\text{fail}} < I] = \frac{1}{\lambda} - \frac{I}{e^{\lambda I} - 1}$$
    当 $\lambda I \to 0$ 时泰勒展开为 $\frac{I}{2} - \frac{\lambda I^2}{12} + O(\lambda^2 I^3)$（因为指数分布是左偏的，越早发生故障的概率密度略高于越晚）。
- **与现代异步 Checkpoint 的对应差异**：
  - Young 与 Daly 的原始模型默认 checkpoint 写入全程阻塞计算（$C_{\text{block}} = C_{\text{total}}$）。在现代大模型训练中（见第 `06.04` 节异步暂存），GPU 仅被**同步暂存阶段**（D2H 拷贝或快照隔离，数秒至数十秒）阻塞，后台落盘与训练重叠；但后台落盘仍带来额外的“未落盘窗口（exposure window）”——若在后台写入完成前崩溃，只能回滚到上上个已提交 checkpoint。因此 Young-Daly 中的 $C$ 应代入阻塞开销 $C_{\text{block}}$，而回滚损失评估需计入异步落盘延迟带来的额外暴露期。

---

## 3. Dubey et al. (2024, Meta) — Llama 3 405B 万卡训练可靠性实测

- **题名**：*The Llama 3 Herd of Models*
- **作者**：Abhimanyu Dubey et al.（Llama Team, AI @ Meta）
- **发布信息**：`arXiv:2407.21783`（初版 `2024-07-31`），URL：`https://arxiv.org/abs/2407.21783`
- **访问日期**：`2026-12-02`
- **关键章节与一手数据**：Section 3.3.4 *Reliability and Operational Challenges*
  - **集群规模**：`16,384` 张 NVIDIA H100 80GB GPU（`2,048` 台 8 卡节点）。
  - **统计窗口与故障频次**：在一个 `54` 天（`1,296` 小时）的预训练快照窗口内，共发生 `466` 次作业中断，其中 `47` 次为计划内维护（固件升级、集群调优等），**`419` 次为非计划（unexpected）中断**。
  - **推算集群 MTBF**：仅计非计划中断时，$\text{MTBF}_{\text{unexpected}} = \frac{54 \times 24}{419} \approx 3.09\text{ 小时}$（`185.6` 分钟）；计入全部中断时约为 `2.78` 小时。
  - **故障根因分布**：GPU 与 HBM3 显存相关硬件故障占非计划中断的绝对大头（约 58.7% 来自 GPU 与 HBM3，加上主机／网络／存储等硬件问题超过 78%）。
  - **有效训练时间（Effective Training Time）**：通过自动化故障诊断与健康检查、隔离坏节点（quarantine）、热备节点池（spare pool）快速替换以及缩短作业重启与 checkpoint 加载时间，在平均每 `3` 小时就中断一次的严苛环境下，依然维持了 **$> 90\%$ 的有效训练时间（ETTR）**。
- **与本节建模的对应**：
  - 本节以 `16,384` GPU、`MTBF = 3.0 h`（`180 min`）作为核心教学数值基准，并用解析更新模型与 54 天 Monte Carlo 仿真复现“为何同步 checkpoint + 冷重启只能做到约 `65%` ETTR，而异步 checkpoint + 热备 + 快速初始化才能跨过 `90%` 门槛”。

---

## 4. Jiang et al. (2024, ByteDance) — MegaScale 万卡级训练容错工程

- **题名**：*MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs*
- **作者**：Ziheng Jiang, Haibin Lin, Yinmin Zhong, Qi Huang, Yangrui Chen, Zhi Zhang, Yanghua Peng, Xiang Li, Cong Xie, Shibiao Nong, Yulu Jia, Sun He, Hongmin Chen, Zhihao Bai, Qi Hou, Shipeng Yan, Ding Zhou, Yiyao Sheng, Zhuo Jiang, Haohan Xu, Haoran Wei, Zhang Zhang, Pengfei Nie, Leqi Zou, Sida Zhao, Liang Xiang, Zhiang Liu, Zhe Li, Xiaoying Jia, Jianxi Ye, Xin Jin, Xin Liu
- **发表信息**：*21st USENIX Symposium on Networked Systems Design and Implementation (NSDI '24)*，`arXiv:2402.15627`（`2024-02-23`），URL：`https://arxiv.org/abs/2402.15627`
- **访问日期**：`2026-12-02`
- **核心机制与实测边界**：
  - **两阶段异步 Checkpoint**：训练进程先将 GPU 状态快速拷贝到本机 Host 内存／本地盘后立即恢复训练，后台进程再异步刷入分布式持久化存储（HDFS），极大压缩 $C_{\text{block}}$。
  - **分组读 + RDMA 广播恢复**：重启加载 checkpoint 时，避免上万张 GPU 同时冲击 HDFS 带宽瓶颈；改为同一数据并行冗余组内仅由单个代表节点从 HDFS 读取一份权重／状态，再经集群高速网络广播给同组其他副本，显著压缩 $T_{\text{ckpt\_load}}$。
  - **Kubernetes 集成守护进程与自动诊断**：平均故障检测、节点自检与健康排查时间控制在 `< 10 min`，恢复后在 `15 min` 内追回进度，从而在超万卡规模下实现 **$> 90\%$ 的有效训练时间**。

---

## 5. Wang et al. (SOSP '23) — Gemini 内存级 Peer Checkpoint 快速恢复

- **题名**：*Gemini: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints*
- **作者**：Zhuang Wang, Zhen Jia, Shuai Zheng, Zhen Zhang, Xinwei Fu, T. S. Eugene Ng, Yida Wang
- **发表信息**：*Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP '23)*, pp. 364–381, October 2023
- **DOI**：`10.1145/3600006.3613145`（`https://doi.org/10.1145/3600006.3613145`）
- **访问日期**：`2026-12-02`
- **核心机制与差异**：
  - **动机**：远程分布式存储（S3／HDFS／Lustre）的聚合读写带宽远低于万卡集群内各节点的 Host DRAM 聚合带宽，导致 checkpoint 写入频率受限且恢复耗时常达 10–20 分钟。
  - **核心设计**：利用训练节点自身庞大的 Host CPU 内存构成分布式内存 checkpoint 池；采用**近最优跨机副本放置策略（near-optimal placement）**，把某节点的模型状态异步备份到不同故障域的对等节点 CPU 内存中，使单机（乃至少数节点）宕机时几乎 100% 能直接从集群内存拉回，而不必回落到慢速远端存储；同时交错调度 checkpoint 网络流量，避免与训练期集合通信争抢带宽。
  - **效果**：相比远端持久化存储方案，恢复速度提升 **$> 13\times$**（从十几分钟压缩至分钟以内甚至数十秒级）。
  - **局限与工程补齐**：纯内存副本无法抵御全集群断电或关联性机架级大面积宕机，生产系统通常将其作为**高频快恢复层**，同时保留低频异步远端持久化存储作为灾备兜底。

---

## 6. Jang et al. (SOSP '23) — Oobleck 流水线模板与无重启弹性恢复

- **题名**：*Oobleck: Resilient Distributed Training of Large Models Using Pipeline Templates*
- **作者**：Insu Jang, Zhenning Yang, Zhen Zhang, Xin Jin, Mosharaf Chowdhury
- **发表信息**：*Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP '23)*, pp. 382–395, October 2023
- **DOI**：`10.1145/3600006.3613152`（`https://doi.org/10.1145/3600006.3613152`）
- **访问日期**：`2026-12-02`
- **核心机制与取舍**：
  - 通过规划-执行协同设计，预先生成多种不同节点规模的**异构流水线模板（pipeline templates）**，并维护 $f + 1$ 个逻辑等价的数据并行流水线副本。
  - 发生节点故障时，不必等待全局从远端存储重启，而是立即把受影响流水线上的健康节点重组为更小规模的合法模板，直接从存活副本拉取对应层的模型与优化器状态继续训练。
  - **工程边界**：缩容或异构流水线重组必须保持**全局等价 batch size 与优化动力学语义一致**（例如动态调整梯度累积步数或按比例缩放学习率，衔接第 `07.07` 节）；若集群本身采用严格固定 3D 拓扑（如大规模 TP × PP × CP 静态编排），异构模板的负载均衡与编译／CUDA Graph 重新捕获开销会成为额外成本。

---

## 7. Meta / PyTorch TorchFT — 副本组隔离与 Lighthouse 仲裁的局部容错

- **来源**：PyTorch 生态开源项目 `meta-pytorch/torchft`（文档与设计说明，访问日期 `2026-12-02`，`https://github.com/meta-pytorch/torchft`）
- **核心架构**：
  - 将整集群大作业拆分为多个可独立容错的 **Replica Group（副本组，通常按 HSDP／DP 维度划分）**，由轻量中心协调器 **Lighthouse** 通过每步心跳动态计算当前存活的 **Quorum（法定集合）**。
  - 单个副本组内出现单卡／单机故障时，仅踢出该故障副本组，其余健康副本组**无需 stop-the-world 全局重启**即可在降级 Quorum 下继续推进（通过调整 AllReduce 组与梯度缩放保持同步语义）；故障副本组被外部调度器替换或修复后，通过**在线状态传输（peer checkpoint transport）**直接从健康副本组内存／显存拉取最新权重与优化器状态并重新并入 Quorum。
  - **与 TorchElastic 的本质差异**：原生 `torch.distributed.elastic`（`SimpleElasticAgent` + `DynamicRendezvousHandler`）采取**全局重会合（stop-the-world re-rendezvous）**——任何单个节点失败都会让全部健康节点的 worker 退出、重新完成 rendezvous 并重载 checkpoint；而 TorchFT 把故障爆炸半径（blast radius）从“全集群”缩小到“单个 DP 副本组”，彻底消除了健康副本组的停机与重启开销。
