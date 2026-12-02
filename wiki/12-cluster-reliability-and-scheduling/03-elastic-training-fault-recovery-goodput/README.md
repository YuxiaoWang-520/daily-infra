---
title: "大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "03"
article_id: "12.03"
topics: [elastic-training, fault-recovery, ettr, goodput, young-daly, hot-spare, torchelastic, rendezvous]
prerequisites: ["05.05", "06.03", "06.04", "07.07", "12.02"]
source_checked_at: "2026-12-02T17:41:45+08:00"
---

# 大规模训练故障频发时，弹性容错、热备节点与快速重启怎样决定有效训练时间（ETTR／Goodput）？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) / 第 12.03 节
> 上一节：[12.02 慢卡检测与 NCCL Hang：Watchdog、Flight Recorder 与时间轴定位](../02-straggler-detection-nccl-hang-flight-recorder/README.md)
> 下一节：[12.04 多机推理路由、冷启动自动扩缩容与单百万 Token 成本建模](../04-inference-autoscaling-routing-and-cost-modeling/README.md)

> **核心结论**：在万卡同步训练中，单机看起来“非常稳定”的年故障率会随节点数线性放大——`16,384` 张 GPU 集群的实际平均无故障间隔（MTBF）常跌到 `3–5` 小时（Meta Llama 3 405B 实测 `54` 天内发生 `419` 次非计划中断，约每 `3.09` 小时一次）。在这种频次下，决定真实集群产出（Cluster Goodput）的已不再只是单步算力利用率（MFU），而是**有效训练时间占比（ETTR）与容量留存率的乘积**。只有同时把**同步保存阻塞 $C_{\text{block}}$** 压到亚分钟级（异步暂存／内存副本）、用**恰当规模的热备池（Erlang-B 均衡）或低爆炸半径弹性缩容**把五阶段恢复时间 $R$ 压到 `1.5–5` 分钟，并在协调层区分 `redundancy_list` 与 `wait_list` 避免多余重启，才能把万卡集群的 ETTR 从传统冷重启的 `~63.5%` 抬升到 `> 90%` 乃至 `~96%`。

读完本节，你将能够：

1. 用泊松故障叠加与精确连续时间更新过程，手算并编程验证任意集群规模下的 **Young-Daly 最优 checkpoint 间隔**、四项墙钟时间占比与 **ETTR／Cluster Goodput**；
2. 沿着 PyTorch TorchElastic（固定提交 `66485cb`）一手源码，追踪 `SimpleElasticAgent`、`LocalElasticAgent` 与 `DynamicRendezvousHandler` 的心跳超时、CAS 状态机、`redundancy_list` 热备机制与 `wait_list` 扩缩容重启路径；
3. 用 **Erlang-B 排队模型**精确求解热备池最优规模，并量化对比**冷重启、热备秒切、内存级 Peer 恢复与弹性 DP 缩容**在 `128` 到 `16,384` 卡以及 3D 并行 vs 纯 DP 拓扑下的真实工程拐点。

---

## 1. 从一个真实场景开始

假设你负责一个 `16,384` 张 H100 GPU（`2,048` 台 8 卡节点）的 405B 大模型预训练任务。团队花了好几个月把 3D 并行（`TP=8 × PP=16 × DP=128`）和算子融合调到单步 **MFU = 45%**，在 64 卡小集群上跑得像钟表一样稳定。但作业推到 `2,048` 台机器后，周报上的有效训练进度却惨不忍睹：

- **故障像潮水一样密集**：在 `54` 天预训练窗口里，作业遭遇了 `419` 次非计划中断（平均每 `3.09` 小时就断一次——这正是 Meta 在 *The Llama 3 Herd of Models* 第 3.3.4 节公开的真实数据，`arXiv:2407.21783`）。即便你已经按上一节 [12.02 慢卡检测与 NCCL Hang](../02-straggler-detection-nccl-hang-flight-recorder/README.md) 配好了 Watchdog 与 Flight Recorder，能迅速发现死锁和挂死，坏卡、HBM3 不可纠正 ECC 错误、光模块闪断和内核驱动卡死依然接踵而至。
- **传统容错策略在万卡规模下直接塌方**：如果沿用小集群习惯——每小时做一次同步持久化 checkpoint（阻塞 `8` 分钟），坏机后从调度器冷申请新节点、重拉 NCCL 并从远端存储重新加载权重（恢复总耗时 `25` 分钟），你会惊恐地发现，真正推进训练步数的有效时间只剩约 **`63.5%`**。换句话说，单步 `45%` 的 MFU 乘上 `63.5%` 的 ETTR，集群真实算力利用率直接跌到 **`28.6%`**——超过三分之一的万卡算力在反复“存盘 → 崩溃 → 回滚 → 重启”中白白蒸发。
- **反直觉的架构争议**：运维同事提出“给 `2,048` 台机器额外闲置 `17–40` 台热备节点”，有人反对：“这不等于白白浪费 `0.8%–2%` 的昂贵 GPU 吗？”另一位算法同事建议：“干脆不要热备，坏一台机器就用 TorchElastic 弹性缩容继续跑！”结果上线一测，弹性缩容在大规模 3D 并行下净吞吐反而比热备低了 `3.5` 个百分点。

这些冲突汇聚成本节唯一的主问题：**当大规模训练集群的故障间隔被压缩到小时级，checkpoint 间隔、五阶段恢复耗时、热备节点池与弹性缩容各自如何影响有效训练时间（ETTR）与净集群 Goodput，又该怎样在源码与架构层做量化取舍？**

本节承接 [06.03 训练 Checkpoint 一致性恢复](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md) 的状态一致性、[06.04 异步 Checkpoint 暂存与重叠](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 的快照阻塞模型、[07.07 学习率调度时钟](../../07-training-data-and-optimization/07-learning-rate-schedule-clocks/README.md) 的步数／Token 进度对齐，以及 [12.02 慢卡检测与 NCCL Hang](../02-straggler-detection-nccl-hang-flight-recorder/README.md) 的故障探测，把局部容错组件串联成万卡集群级的可靠性与收益账本。

---

## 2. 先补齐必要基础

### 2.1 为什么单机很稳，万卡集群却每 3 小时就断一次？

先从一个能数清楚的小例子开始。假设一台 8 卡服务器的**年故障率（AFR，Annual Failure Rate）**是 `8%`——也就是说，平均每台机器跑满 `12.5` 年才会坏一次。听起来很可靠，对吧？我们把单位换算成小时（一年 `365 × 24 = 8,760` 小时）：

- 在小 AFR 近似下，单台节点的**平均无故障间隔（MTBF，Mean Time Between Failures）**约为：
  $$\text{MTBF}_{\text{node}} \approx \frac{8{,}760}{\text{AFR}} = \frac{8{,}760}{0.08} = 109{,}500\text{ 小时}$$
  （注：严格指数分布关系为 $\text{AFR} = 1 - e^{-8760 / \text{MTBF}_{\text{node}}}$，对应精确值约 `105,059` 小时，两者量级一致。）
- 对应的单节点泊松故障率（单位时间发生故障的期望次数）为 $\lambda_{\text{node}} = 1 / \text{MTBF}_{\text{node}}$。

现在把 `N = 2,048` 台这样的机器连成一个**同步训练作业（All-or-Nothing）**：任何一台机器的任何一张卡挂掉，全局集合通信（AllReduce／AllGather）就会卡死，整个作业必须中断。假设各节点故障相互独立且服从泊松过程，那么由泊松过程叠加定理，整个集群的故障率等于所有节点故障率之和：

$$\lambda_{\text{cluster}} = N \cdot \lambda_{\text{node}}, \qquad \text{MTBF}_{\text{cluster}} = \frac{1}{\lambda_{\text{cluster}}} = \frac{\text{MTBF}_{\text{node}}}{N}$$

代入 `N = 2,048`：仅凭 `8%` 的纯主板／节点年故障率，集群 MTBF 就瞬间从 `12.5` 年暴跌到 `109,500 / 2,048 = 53.47` 小时（约两天断一次）！而在真实万卡训练环境里，故障源远不止主机硬件——每台机器还有 `8` 张高功耗 GPU（HBM3 不可纠正 ECC、NVLink 链路掉线）、`8` 张 400G InfiniBand／RoCE 网卡与光模块、交换机端口闪断、存储挂载抖动以及 CUDA／NCCL 软件异常。把这些全部叠加进来后，单个 8 卡节点的**有效等效中断间隔**常落在 `6,000–10,000` 小时左右，对应 `2,048` 台节点（`16,384` 卡）的实测集群 MTBF 就掉到了 **`3–5` 小时**。

核对一手数据：Meta Llama 3 405B 在 `16,384` 张 H100 上统计的 `54` 天（`1,296` 小时）内共有 `419` 次非计划中断，`1,296 / 419 = 3.09` 小时（若计入 `47` 次计划内维护则为 `1,296 / 466 = 2.78` 小时）。本节后续所有数值推导均以 `N = 2,048` 节点（`16,384` GPU）、**集群 `MTBF = 3.0 h = 180 min`**（对应单节点等效 $\text{MTBF}_{\text{node}} = 2{,}048 \times 3.0 = 6{,}144\text{ h}$）作为标准教学基准。

### 2.2 区分三个核心指标：ETTR、容量留存率与 Cluster Goodput

初学者常把“机器在线率”“MFU”和“有效训练时间”混为一谈。在万卡容错工程里，必须严格拆开三个相乘的维度：

1. **有效训练时间占比（ETTR，Effective Training Time Ratio）**：在全部挂钟时间（Wall-Clock Time）里，真正被 checkpoint 提交并永久保留下来的前向／反向／优化器计算时间所占比例：
   $$\text{ETTR} = \frac{T_{\text{useful}}}{T_{\text{wall}}} = \frac{T_{\text{useful}}}{T_{\text{useful}} + T_{\text{ckpt\_block}} + T_{\text{rollback}} + T_{\text{recovery}}}$$
   注意分母由**四块互不重叠的时间**构成：
   - $T_{\text{useful}}$：已安全落盘提交的有效训练时间；
   - $T_{\text{ckpt\_block}}$：已成功完成的 checkpoint 所阻塞 GPU 计算的时间（异步 checkpoint 下仅包含同步快照／D2H 暂存阻塞，而非后台刷盘时间，见第 [06.04](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 节）；
   - $T_{\text{rollback}}$：从上一次成功 checkpoint 到崩溃瞬间之间白跑的计算与未完成保存时间；
   - $T_{\text{recovery}}$：崩溃后重新回到训练的五阶段恢复停机时间：
     $$R = T_{\text{detect}} + T_{\text{drain/cordon}} + T_{\text{replace/schedule}} + T_{\text{init/NCCL}} + T_{\text{ckpt\_load}}$$
2. **容量留存率（Active Capacity Fraction）**：如果集群总共付钱采购了 $N_{\text{active}} + N_{\text{spare}}$ 台节点，其中 $N_{\text{spare}}$ 台作为热备空转待命（或者在弹性缩容期间平均只有 $\mathbb{E}[N_{\text{running}}]$ 台在干活），那么实际参与计算的硬件比例为：
   $$\eta_{\text{cap}} = \frac{N_{\text{active}}}{N_{\text{active}} + N_{\text{spare}}} \quad \text{（热备模式）}, \qquad \eta_{\text{cap}} = \frac{\mathbb{E}[N_{\text{running}}]}{N_{\text{total}}} \quad \text{（弹性缩容模式）}$$
3. **净集群效率与 Cluster Goodput**：把时间效率、容量效率与单步计算效率（MFU）乘在一起，才是老板和财务账单上真正关心的**有效算力产出（Cluster Goodput）**：
   $$\text{Net Cluster Efficiency} = \text{ETTR} \times \eta_{\text{cap}}, \qquad \text{Cluster Goodput} = \text{ETTR} \times \eta_{\text{cap}} \times \text{MFU}$$

### 2.3 先建立 Young-Daly 直觉，再澄清初学者最容易算错的两个坑

假设集群每 $M = 180\text{ min}$ 坏一次，每做一次同步 checkpoint 会卡住训练 $C_{\text{block}} = 8\text{ min}$。如果你每隔 $I$ 分钟存一次盘，该怎么选 $I$？

- **$I$ 选得太小**（例如每 `5` 分钟存一次）：崩溃时最多丢 `2.5` 分钟，但光是存盘阻塞就占了 `8 / (5 + 8) = 61.5%` 的时间，根本没空训练。
- **$I$ 选得太大**（例如每 `150` 分钟存一次）：存盘开销很小，但平均每 `180` 分钟就坏一次，每次坏掉平均白干大约 `75` 分钟，甚至经常撑不到下一次存盘就又崩了。

1974 年 John Young 在 *CACM* 上给出了经典的一阶近似：在一个长度约为 $M$ 的无故障区间内，存盘总阻塞约为 $(M / I) \cdot C_{\text{block}}$，而崩溃时平均回滚损失约为 $I / 2$。最小化总浪费 $W(I) = \frac{C_{\text{block}} M}{I} + \frac{I}{2}$，令导数 $-\frac{C_{\text{block}} M}{I^2} + \frac{1}{2} = 0$，立刻得到著名的 **Young 一阶最优间隔公式**：

$$I_{\text{Young}}^* = \sqrt{2 C_{\text{block}} M}$$

> **初学者最容易误解的具体问题（一）：为什么不能直接把三个损耗百分比相减，也不能盲信 $I/2$ 回滚近似？**
>
> 很多同学在估算 `M = 180 min`、`C_block = 8 min`、`R = 25 min`、`I = 53.67 min` 的 ETTR 时，会顺手写下：
> - 存盘占比 $C / I = 8 / 53.67 = 14.91\%$
> - 回滚占比 $(I / 2) / M = 26.83 / 180 = 14.91\%$
> - 恢复占比 $R / M = 25 / 180 = 13.89\%$
>
> 然后直接拿 $1 - 14.91\% - 14.91\% - 13.89\% = \mathbf{56.29\%}$（或者写成 $1 / (1 + 0.1491 + 0.1491 + 0.1389) = \mathbf{69.59\%}$）。这两个数和真实精确值 **`63.51%`** 居然差出了 **6 到 7 个百分点**！为什么？因为这里漏掉了三个真实物理效应：
> 1. **分母基准不统一**：$C / I$ 的分母是“有效计算时间”，而 $R / M$ 的分母是“无故障运行时间”，直接加减相当于把不同分母的分数硬加在一起；
> 2. **checkpoint 写到一半也可能崩溃**：一次完整段长为 $T_{\text{seg}} = I + C_{\text{block}} = 61.67\text{ min}$，只有以概率 $p = e^{-\lambda(I + C_{\text{block}})} = e^{-61.67/180} = 70.99\%$ 熬过整段，这 $I$ 分钟才真正落袋为安；其余 $29.01\%$ 的段都会在半途崩溃，不仅白干了部分计算，连正在写的半截 checkpoint 也作废；
> 3. **恢复期间同样可能发生二次故障（Nested Failure）**：在 `25` 分钟冷重启期间，集群仍有 $1 - e^{-25/180} = 12.97\%$ 的概率再次遇到新机器宕机，导致重启被迫重新来过，期望恢复耗时从 `25.00` 分钟拉长到 $\frac{e^{25/180} - 1}{1/180} = \mathbf{26.82}$ 分钟！
>
> 下面第 3 节我们将直接推导把这三项全部囊括进去的**精确连续时间泊松更新（Exact Poisson Renewal）闭式公式**，并用 54 天离散事件 Monte Carlo 仿真验证它精确到小数点后第四位。

---

## 3. 用具体例子走一遍

### 3.1 精确连续时间泊松更新公式推导

把训练过程看作一段接一段的**更新周期（Renewal Epoch）**：每当上一次 checkpoint 成功提交或上一次故障恢复完成后，系统开始尝试执行一段长度为 $T_{\text{seg}} = I + C_{\text{block}}$ 的计算与保存周期，集群故障到达率恒为 $\lambda = 1 / M$。

1. **本段成功提交的概率**：$p_{\text{succ}} = e^{-\lambda (I + C_{\text{block}})}$。
   - 若成功，获得有效计算时间 $I$，付出已提交的存盘阻塞 $C_{\text{block}}$。
2. **本段半途崩溃的概率**：$p_{\text{fail}} = 1 - e^{-\lambda (I + C_{\text{block}})}$。
   - 给定故障发生在 $[0, T_{\text{seg}})$ 内，指数分布的**精确条件期望回滚时间**不是粗略的 $T_{\text{seg}} / 2$，而是：
     $$\mathbb{E}[X \mid X < T_{\text{seg}}] = \frac{1}{\lambda} - \frac{T_{\text{seg}}}{e^{\lambda T_{\text{seg}}} - 1}$$
     （当 $\lambda T_{\text{seg}} \ll 1$ 时泰勒展开为 $\frac{T_{\text{seg}}}{2} - \frac{\lambda T_{\text{seg}}^2}{12} + \cdots$，略小于一半，因为指数分布密度在越早时刻越高。）
   - 崩溃后进入长度为 $R$ 的恢复阶段。如果允许恢复期间发生二次故障并重头恢复，由 Wald 恒等式，完成一次恢复的**精确期望壁钟耗时**为：
     $$\mathbb{E}[R_{\text{eff}}] = \frac{(1 - e^{-\lambda R}) / \lambda}{e^{-\lambda R}} = \frac{e^{\lambda R} - 1}{\lambda}$$
     （若假设恢复期间不会二次故障，则 $\mathbb{E}[R_{\text{eff}}] = R$。）
3. **四项期望壁钟时间精确守恒**：把单次尝试里的四块期望时间写在一起：
   - $\mathbb{E}[\text{Useful}] = I \cdot p_{\text{succ}}$
   - $\mathbb{E}[\text{Ckpt}] = C_{\text{block}} \cdot p_{\text{succ}}$
   - $\mathbb{E}[\text{Rollback}] = p_{\text{fail}} \cdot \mathbb{E}[X \mid X < T_{\text{seg}}] = \frac{p_{\text{fail}}}{\lambda} - (I + C_{\text{block}}) p_{\text{succ}}$
   - $\mathbb{E}[\text{Recovery}] = p_{\text{fail}} \cdot \mathbb{E}[R_{\text{eff}}]$

神奇的是，把四项相加后，$(I + C_{\text{block}}) p_{\text{succ}}$ 项**精确抵消**，得到总期望周期壁钟耗时 $\mathbb{E}[W] = p_{\text{fail}} \left(\frac{1}{\lambda} + \mathbb{E}[R_{\text{eff}}]\right)$！在允许恢复期二次故障时，$\frac{1}{\lambda} + \frac{e^{\lambda R} - 1}{\lambda} = \frac{e^{\lambda R}}{\lambda}$，立刻得到极致简洁的**精确泊松更新 ETTR 公式**：

$$\text{ETTR}_{\text{exact}} = \frac{\mathbb{E}[\text{Useful}]}{\mathbb{E}[W]} = \frac{\lambda I}{e^{\lambda R}\left(e^{\lambda (I + C_{\text{block}})} - 1\right)}$$

（当不计恢复期二次故障时，仅需把分母的 $e^{\lambda R}$ 替换为 $1 + \lambda R$；代码实现中用 `math.expm1` 计算 $e^x - 1$，即使 $\lambda I = 10^{-9}$ 也没有有效数字抵消。）

更妙的是，对 $\text{ETTR}_{\text{exact}}$ 关于 $I$ 求导并令导数为零，发现 $e^{\lambda R}$ 消掉了，得到 **Daly（2006）精确最优间隔方程**：

$$(1 - \lambda I^*) e^{\lambda (I^* + C_{\text{block}})} = 1$$

它在 $C_{\text{block}} \ll M$ 时的高阶微扰展开正是 Daly（2006）Eq. (13)：

$$I_{\text{Daly,ho}}^* = \sqrt{2 C_{\text{block}} M}\left[1 + \frac{1}{3}\sqrt{\frac{C_{\text{block}}}{2 M}} + \frac{1}{9}\left(\frac{C_{\text{block}}}{2 M}\right)\right] - C_{\text{block}} \approx \sqrt{2 C_{\text{block}} M} - \frac{2}{3} C_{\text{block}}$$

### 3.2 在 16,384 GPU（MTBF = 3.0 h）上逐档手算三种工程架构

下面我们固定集群 `16,384` GPU、`M = 180.0 min`（`3.0 h`）、单步 `MFU = 45%`，对比从传统冷重启到现代内存级恢复的三档典型架构（全部精确值与 `64` 次 `54` 天 Monte Carlo 实测对照均来自 [CPU 验证记录](evidence/runs/cpu/results.json)）：

| 工程架构档位 | $C_{\text{block}}$ | 恢复耗时 $R$（分项拆分） | Young 间隔 $I_{\text{Young}}^*$ | 精确最优 $I^*$ | 精确 ETTR（含恢复期故障） | 一阶周期近似 | 54 天 MC 均值（误差） | 四项墙钟分解（Useful／Ckpt／Rollback／Recovery） | Cluster Goodput（MFU=45%） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **档位 1：同步 Ckpt + 冷重启** | `8.0 min` | `25.0 min`（`3+2+10+4+6`） | `53.67 min` | `48.47 min` | **`63.51%`**（最优 `63.60%`） | `63.32%` | `63.48%`（`0.03%`） | `63.51%` ／ `9.47%` ／ `14.06%` ／ `12.97%` | **`28.58%`** |
| **档位 2：异步 Ckpt + 热备 + 快初始化** | `0.5 min` | `5.0 min`（`0.5+0.5+1+1.5+1.5`） | `13.42 min` | `13.09 min` | **`90.19%`**（最优 `90.19%`） | `90.18%` | `90.23%`（`0.05%`） | `90.19%` ／ `3.36%` ／ `3.71%` ／ `2.74%` | **`40.58%`** |
| **档位 3：内存级 Peer 恢复（Gemini 范式）** | `0.1 min` | `1.5 min`（`0.25+0.25+0.25+0.5+0.25`） | `6.00 min` | `5.93 min` | **`95.90%`**（$R=1.0$m 达 `96.17%`） | `95.89%` | `95.92%`（`0.02%`） | `95.90%` ／ `1.60%` ／ `1.67%` ／ `0.83%` | **`43.16%`** |

请仔细体会这张表背后的**杠杆效应**：

1. **只优化 checkpoint，不优化恢复，或者只优化恢复，不优化 checkpoint，都过不了 90% 门槛**：
   - 在档位 1 中，仅仅因为 $C_{\text{block}} = 8\text{ min}$ 太大，哪怕把 $I$ 调到最优 `48.47 min`，`Ckpt + Rollback` 两项就已经吞掉了 **`23.5%`** 的总墙钟时间；再加上 `25 min` 冷重启吞掉 `13.0%`，ETTR 锁死在 `63.5%`。
   - 反过来，如果只把 checkpoint 改成异步（$C_{\text{block}} = 0.5\text{ min}$），但恢复仍停留在 `25 min` 冷重启，我们的敏感性实验测出 ETTR 只能升到 **`80.70%`**（仍离 `90%` 差近 `10` 个百分点）。
2. **异步 checkpoint + 热备 + 快速初始化形成“双击共振”**：把 $C_{\text{block}}$ 砍掉 `16×`（`8 → 0.5 min`），使最优保存间隔从 `53.67 min` 缩短到 `13.42 min`，**同步把回滚损耗从 `14.06%` 砍到 `3.71%`**；同时热备池和分组广播加载把恢复耗时从 `25 min` 压到 `5 min`，使恢复占比跌到 `2.74%`——两者叠加把 ETTR 一举推过 **`90.19%`**（54 天仿真平均中断 `418.06` 次，几乎精准复现 Llama 3 的 `419` 次中断与 `> 90%` ETTR！）。
3. **Young 公式的工程稳健性**：尽管档位 1 中 Young 估计 `53.67 min` 比精确最优 `48.47 min` 偏长了 `5.2 min`，但因为 ETTR 曲线在极值点附近很平缓，两者 ETTR 仅差 `0.09` 个百分点（`63.51%` vs `63.60%`）；在异步与内存级恢复下两者差距甚至小于 `0.002%`。这说明**把精力花在压缩 $C_{\text{block}}$ 和 $R$ 上，远比把 $I$ 精细调到小数点后两位重要得多**。

### 3.3 端到端故障恢复生命周期与四项时间账本图解

下图对应本地图源 [`figures/elastic-recovery-ettr-lifecycle.mmd`](figures/elastic-recovery-ettr-lifecycle.mmd)，把一次泊松更新周期、五阶段恢复路径以及下一节源码里的 `redundancy_list`／`wait_list` 分支放在同一张因果图里：

```mermaid
flowchart TB
  subgraph Cycle["1. 单次泊松更新周期与四项墙钟耗时分解"]
    direction LR
    Train["有效训练阶段 I (Useful Compute)"] --> Ckpt["同步暂存阻塞 C_block (Checkpoint Block)"]
    Ckpt -->|"周期内无故障 p = exp(-lambda*(I+C))"| Commit["安全提交进度 I，进入下一段"]
    Train -->|"段内发生故障 1 - p"| Rollback["回滚损耗 E[loss] (Rollback Waste)"]
    Ckpt -->|"保存期故障"| Rollback
  end

  subgraph Recovery["2. 五阶段恢复链路 R = T_detect + T_drain + T_replace + T_init + T_ckpt_load"]
    direction LR
    Detect["故障探测 T_detect (NCCL Watchdog / D-state / 心跳超时)"] --> Drain["排空与隔离 T_drain (停止本地 Worker / Cordon 坏机)"]
    Drain --> Branch{"节点补位与拓扑决策"}
    Branch -->|"热备池有余量: redundancy_list 顶替"| HotSwap["热备秒级替换 T_replace ~ 1 min"]
    Branch -->|"热备耗尽 B(S,a) / 无热备"| ColdWait["冷调度等待或维修 T_replace ~ 10-40 min"]
    Branch -->|"弹性缩容 D' 介于 D_min 与 D 之间"| Shrink["弹性降副本继续训练 (需对齐 Batch / LR 时钟)"]
    HotSwap --> Rdzv["Dynamic Rendezvous 重会合与 NCCL 建链 T_init"]
    ColdWait --> Rdzv
    Shrink --> Rdzv
    Rdzv --> Load["加载状态 T_ckpt_load (远端存储广播 或 Peer 内存拉取)"]
  end

  Rollback --> Detect
  Load -->|"恢复完成，重回训练"| Train
  Load -->|"恢复期二次故障 (Nested Failure)"| Detect
  Shrink -. "坏机修好回归进入 wait_list: num_nodes_waiting 非零可能触发二次重会合" .-> Rdzv
```

---

## 4. 从原理走到当前代码

上面我们把恢复过程抽象成了一个数字 $R = T_{\text{detect}} + T_{\text{drain/cordon}} + T_{\text{replace/schedule}} + T_{\text{init/NCCL}} + T_{\text{ckpt\_load}}$。现在我们深入 PyTorch 分布式弹性训练框架 **TorchElastic** 的一手源码（仓库 `pytorch/pytorch`，分支 `origin/main`，固定提交 [`66485cb7817fe710036e9d4be40ec567e62c3acb`](https://github.com/pytorch/pytorch/tree/66485cb7817fe710036e9d4be40ec567e62c3acb)，2026-12-02 核验），回答四个最关键的实现问题：

1. 一个 worker 崩掉或卡死时，本地 Agent 怎样探测并决定“重试重启”还是“放弃本机”？
2. 节点增减（弹性缩容、新节点补位）时，为什么会触发所有健康节点一起重启？会不会消耗 `max_restarts`？
3. `c10d` Dynamic Rendezvous 如何在没有中心调度器锁的情况下，靠 CAS 状态机和心跳剔除死节点，并区分 **`wait_list` 与 `redundancy_list`**？
4. 原生 TorchElastic 的全局重会合（Stop-the-World）天花板在哪里，Llama 3、MegaScale、Gemini、Oobleck 与 TorchFT 又是怎样突破它的？

### 4.1 监督主循环：`SimpleElasticAgent._invoke_run` 如何处理失败与成员变化？

这段源码回答的问题是：**当某个 GPU 进程崩溃，或者有新节点加入时，Agent 主循环怎样把状态变化翻译成“重启（`_restart_workers`）”或“终止作业”？**

查看 [`torch/distributed/elastic/agent/server/api.py#L911-L980`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L911-L980)（本地归档 [`api.py-L911-L980.txt`](evidence/upstream/pytorch/api.py-L911-L980.txt)）以及 `WorkerState` 定义（[`api.py#L210-L261`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L210-L261)）：

```python
# pytorch/pytorch @ 66485cb7817fe710036e9d4be40ec567e62c3acb
# torch/distributed/elastic/agent/server/api.py (精简对照，保留核心控制流)
while True:
    time.sleep(monitor_interval)              # 默认 0.1 s (WorkerSpec.monitor_interval, L96)
    run_result = self._monitor_workers(self._worker_group)
    state = run_result.state
    self._worker_group.state = state

    if state == WorkerState.SUCCEEDED:
        self._exit_barrier()
        return run_result
    elif state in {WorkerState.UNHEALTHY, WorkerState.FAILED}:
        if self._remaining_restarts > 0:      # 初始等于 WorkerSpec.max_restarts (默认 3, L95)
            self._remaining_restarts -= 1
            self._restart_workers(self._worker_group)  # _stop_workers -> STOPPED -> _initialize_workers
        else:
            self._stop_workers(self._worker_group)
            self._worker_group.state = WorkerState.FAILED
            return run_result
    elif state == WorkerState.HEALTHY:
        # membership changes do not count as retries (L963)
        num_nodes_waiting = rdzv_handler.num_nodes_waiting()
        if num_nodes_waiting > 0:
            self._restart_workers(self._worker_group)
```

读懂这 25 行代码，就能看透 TorchElastic 的三个核心工程机制：

1. **全有或全无（All-or-Nothing）的节点组重会合**：`_restart_workers`（[`api.py#L735-L741`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L735-L741)）依次执行 `_stop_workers` → 置状态 `WorkerState.STOPPED` → `_initialize_workers`（即 `_rendezvous` + `_start_workers`）。本机只要有 1 张卡退出，本机其余 7 张卡会被立即杀停；而远端健康节点上的 worker 会在下一次 NCCL 集合通信因超时或远端断连报错退出（依赖 `_start_workers` 默认注入的 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`，见 [`local_elastic_agent.py#L450-L452`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/local_elastic_agent.py#L450-L452)），进而也进入 `_restart_workers` 汇入新一轮 rendezvous。这就是为什么原生 TorchElastic 中任何单卡故障都会拉动全集群重会合。
2. **成员变更重启不扣减 `max_restarts`（`L962-L975`）**：当本机所有 worker 都是 `HEALTHY` 时，Agent 每隔 `monitor_interval` 轮询 `rdzv_handler.num_nodes_waiting()`。一旦发现有新节点在 `wait_list` 等待加入，健康节点会主动停掉当前 worker 触发扩缩容重会合，且**不消耗 `_remaining_restarts`**。但这也埋下了一个经典陷阱——若弹性缩容后修好的节点零散回归，**每次单台节点回来都会再次把全集群停掉重拉一遍**！
3. **重会合后的全局 Rank 分配瓶颈（[`api.py#L590-L695`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/api.py#L590-L695)）**：`_assign_worker_ranks` 提供了两条路径——默认慢路径（Slow Path）要求全部 `group_world_size` 个 Agent 把角色信息写进 Rank 0 的 `TCPStore`，由 Rank 0 聚合并写回，总体复杂度 $O(N)$；而设置环境变量 `TORCH_ELASTIC_WORKER_IDENTICAL=1`（同构每机固定卡数场景）则走 $O(1)$ 快路径，直接用 `base_global_rank = group_rank * spec.local_world_size` 算完，零 TCPStore 往返，在 `2,048` 节点规模下能直接砍掉重会合尾部的 store 拥塞。

### 4.2 坏机探测与防毒机制：`LocalElasticAgent` 为何对 D-state 直接清零重启次数？

这段源码回答的问题是：**如果一张 GPU 驱动卡死或 PCIe 掉线导致 worker 进程陷入 Linux 不可中断内核睡眠（D-state），`kill -9` 都杀不死，原地重启不是会撞死在同一块坏卡上吗？**

看 [`torch/distributed/elastic/agent/server/local_elastic_agent.py#L554-L670`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/agent/server/local_elastic_agent.py#L554-L670)（本地归档 [`local_elastic_agent.py-L542-L670.txt`](evidence/upstream/pytorch/local_elastic_agent.py-L542-L670.txt)）：

- `_monitor_workers`（`L624-L670`）先调用非阻塞 `self._pcontext.wait(0)` 检查子进程退出；若所有本地进程都还活着，且配置了 `TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT > 0`（默认 `0` 关闭，Linux 专属），就会调用 `_check_uninterruptible_state_timeout`（`L554-L594`）读取 `/proc/<pid>/stat`。
- 一旦发现任意 worker 连续停留在 D-state 超过阈值，`L592-L593` 会做一件非常关键的事：
  ```python
  self._remaining_restarts = 0
  return RunResult(state=WorkerState.UNHEALTHY)
  ```
- 源码注释（`L588-L591`）道出了生产血泪史：**一个卡死在内核态的僵尸 worker 仍然霸占着 GPU／NIC 内核资源，如果 Agent 在同一台宿主机上继续原地重启，新进程只会立刻冲突或再次挂死！** 因此强制把 `_remaining_restarts = 0`，让 `SimpleElasticAgent._invoke_run` 直接走终止分支退出本机，把控制权交还给外部集群调度器（Slurm／Kubernetes）去隔离（cordon）这台坏节点，并从热备池拉一台干净机器顶替。

### 4.3 `c10d` Dynamic Rendezvous 状态机：CAS、心跳驱逐与 `redundancy_list` 热备

这段源码回答的问题是：**成千上万台节点同时涌入重会合时，没有中心主控进程，怎样保证所有人对“谁参与本轮、各自分到哪个 `group_rank`、哪些节点已经宕机”达成强一致？热备节点又藏在哪里？**

先做一次**源码级术语对齐**：许多文档在概念上把动态 rendezvous 描述为 `INIT → JOINING → JOINED → CLOSING → CLOSED` 五阶段生命周期；而在 PyTorch `66485cb` 的实际实现 [`torch/distributed/elastic/rendezvous/dynamic_rendezvous.py`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py) 中，并没有这样一个枚举类，而是用 **`_RendezvousState` 共享状态快照（`L295-L338`）+ `_Action` 动作枚举（`L549-L564`）+ 乐观并发 CAS 执行循环（`L660-L736`）**来精确表达这些状态：

| 概念生命周期阶段 | `_RendezvousState` 中的真实表示（`L321-L338`） | 关键驱动操作与超时配置（`L145-L226`、`L882-L1016`） |
| --- | --- | --- |
| **INIT（初始／新轮次）** | `round = 0`（或全员退出后 `round += 1`），`complete = False`，`participants = {}` | `C10dRendezvousBackend.__init__` 写入哨兵 `_NULL_SENTINEL`（[`c10d_rendezvous_backend.py#L47-L66`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py#L47-L66)） |
| **JOINING（凑齐法定人数）** | `complete = False`，节点通过 `ADD_TO_PARTICIPANTS` 加入 `participants` | 凑满 `min_nodes` 时设 `deadline = now + last_call_timeout`（默认 **`30 s`**，`L147, L768-L769`）；凑满 `max_nodes` 时**立刻**标为完成（`L771-L772`）；整体等待不超过 `join_timeout`（默认 **`600 s`**，`L146`） |
| **JOINED（本轮锁定运行）** | `complete = True`，`participants` 经自然序 `_natural_sort_key` 分配 `rank`（`L858-L859`） | 后台 `_PeriodicTimer` 按 `keep_alive_interval`（默认 **`5 s`**，`L1044`）刷心跳；其他节点在 `_sanitize` 中剔除超过 `keep_alive_interval × keep_alive_max_attempt`（默认 `5 × 3 = 15 s`，`L498-L500`）无心跳的死节点 |
| **STANDBY（候补／热备）** | `complete = True` 时后到的节点分流至 `wait_list` 或 `redundancy_list`（`L947-L959`） | **`len(participants) < max_nodes` 进 `wait_list`**（触发扩缩容重启）；**`len(participants) == max_nodes` 进 `redundancy_list`**（热备静默保活，**豁免 `join_timeout`**，`L906-L919`） |
| **CLOSING → CLOSED** | `_RendezvousCloseOp` 发出 `MARK_RENDEZVOUS_CLOSED` → `state.closed = True`（`L997-L1005`） | 超时由 `close_timeout` 控制（默认 **`30 s`**，`L148`）；已关闭后，`redundancy_list` 里的热备节点抛出 `RendezvousGracefulExitError` 优雅退出（`L900-L903`），而非报错 |

这里有三个极容易被忽略、但直接决定万卡重启速度的源码细节：

1. **无锁乐观 CAS 与惊群退避（`C10dRendezvousBackend.set_state` + `cas_backoff_max_seconds`）**：
   - `C10dRendezvousBackend.set_state`（[`c10d_rendezvous_backend.py#L79-L110`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py#L79-L110)）把整个 `_RendezvousState` `pickle` + `base64` 编码后，拿上次读到的密文当 fencing token 调用 `TCPStore.compare_set`。如果 `2,048` 台节点同时写，每轮 CAS 只有 `1` 台能成功，其余 `2,047` 台都会冲突重试！这就是源码在 `L684-L685` 加入随机退避参数 **`cas_backoff_max_seconds`**（默认 `0.0` 关闭，超大规模集群务必开启）并在首轮加入 `(0, 0.3)` 秒随机抖动（`L1196-L1197`）的原因。
2. **`round` 前缀隔离 Store 命名空间（`L1403-L1408`）**：
   - 每完成一轮重会合，`_wrap_store` 会返回 `PrefixStore(f"torch.rendezvous.{run_id}.{round}", store)`，把上一轮遗留的 NCCL UniqueId 和 barrier 键值彻底隔离，防止重启后读到旧一轮的脏数据。
3. **`redundancy_list` 天生就是协议层的热备池（[`dynamic_rendezvous.py#L906-L959`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L906-L959)）**：
   - 当你在集群上提交 `max_nodes = 2048`，但实际启动了 `2048 + 17 = 2065` 台节点的 `torchrun` Agent 时，前 `2048` 台凑齐 `participants` 后立刻锁定进入训练；多出的 `17` 台在 `L954-L959` 自动落入 `redundancy_list`！
   - 它们既不会让 `num_nodes_waiting()` 变非零（`L1304` 只统计 `wait_list`），也不会因为空等超过 `join_timeout = 600 s` 而超时自杀（`L906-L914` 显式跳过 deadline 检查，只定期发心跳保活）。
   - 一旦某台活跃节点宕机并被心跳剔除，`len(participants) < max_nodes` 立刻触发，热备节点在 `L915-L919` 自动退出 `redundancy_list`、刷新 deadline 并秒级抢入下一轮 `participants`！

### 4.4 论文与前沿工业系统如何突破“全局重启”天花板？

原生 TorchElastic 解决的是“自动拉起”，但仍然停留在**全局 Stop-the-World 重启 + 远端持久化存储加载**的范式。近年的顶会论文与万卡工业系统沿着三条路线把 $C_{\text{block}}$ 和 $R$ 压到极限（完整论文对照与 DOI 见 [论文阅读笔记](evidence/paper-notes.md)）：

| 系统／论文 | 核心瓶颈定位 | 关键机制创新 | 对 ETTR 公式中参数的改变 | 工程代价与边界 |
| --- | --- | --- | --- | --- |
| **Llama 3（Meta, 2024）** | `16,384` GPU 下平均 `3.09 h` 一次中断，人工介入与冷调度太慢 | 自动化健康巡检与坏机隔离、热备池秒级置换、快速启动链路 | 大幅压低 $T_{\text{detect}}$、$T_{\text{replace}}$ 与 $T_{\text{init}}$，实现 `> 90%` ETTR | 需要全栈监控、自动 quarantine 与维护一定比例的热备节点 |
| **MegaScale（NSDI '24）** | 万卡同时读写 HDFS 触发存储带宽雪崩 | 两阶段异步本地暂存 + 后台刷盘；**分组单点读 HDFS + 高速网络广播**恢复 | $C_{\text{block}}$ 压到秒级，$T_{\text{ckpt\_load}}$ 不随 DP 规模线性恶化 | 后台刷盘期仍有暴露窗口；需要高速 RDMA 拓扑支撑广播 |
| **Gemini（SOSP '23）** | 远端存储（S3／Lustre）读写带宽远低于主机 DRAM 聚合带宽 | **跨节点 Host CPU 内存分布式副本（In-Memory Checkpoint）**，近最优跨故障域放置 + 流量交错调度 | $C_{\text{block}} \to 0.1\text{ min}$，恢复提速 `> 13×`（$T_{\text{ckpt\_load}}$ 压至数十秒） | 无法防御全机房断电／整机柜同时故障，需与低频远端持久化存储分层并用 |
| **Oobleck（SOSP '23）** | 固定流水线拓扑下，单节点故障导致整条流水线或全集群重启 | 预规划异构**流水线模板（Pipeline Templates）** + $f + 1$ 逻辑等价副本，故障后免存储加载直接内存重组 | 消除冷重启和远端加载，把 $R$ 压至秒级 | 异构流水线均衡与重编译／CUDA Graph 重捕获开销高 |
| **TorchFT（PyTorch 生态）** | 原生 TorchElastic 的 Stop-the-World 爆炸半径等于全集群 | 按 DP／HSDP 拆分独立 **Replica Group**，由 **Lighthouse** 每步仲裁动态 **Quorum**；单组故障仅剔除该组，其余组**不停机继续训**，修好后直接从健康组内存拉权重并回 | 把健康副本组的停机时间 $R \to 0$，仅受损副本组短暂缺席 | 缩减 Quorum 期间有效 global batch size 变化，需同步处理梯度缩放与学习率／token 时钟 |

---

## 5. 工程上怎样选择与验证

### 5.1 热备池不是越多越好：用 Erlang-B 求出唯一最优解 $S^*$

回到第 1 节那场真实的争论：在 `2,048` 台活跃节点（`MTBF_cluster = 3.0 h`）的作业里，应该配多少台热备节点 $S$？如果单台坏机从隔离、诊断、换件／重装到通过压力测试回到可用池平均需要维修时间 $T_{\text{repair}} = 24\text{ h}$，那么系统任意时刻平均在修的坏机数量——即排队论中的**提供负荷（Offered Repair Load）**——为：

$$a = \frac{T_{\text{repair}}}{\text{MTBF}_{\text{cluster}}} = \frac{24.0}{3.0} = 8.0\text{ 台}$$

> **初学者最容易误解的具体问题（二）：“平均有 8 台坏机在修，那我配 8 台热备不就刚好够用了吗？”**
>
> **错得非常离谱！** 故障到达是泊松随机的，维修时长也有波动，坏机数量经常一阵一阵地聚堆爆发。把 $S$ 台热备槽位看作经典的 **Erlang-B（M/M/S/S）损失系统**：每有一台活跃机器坏掉就占走 1 个热备槽并开始并行维修（速率 $\mu = 1 / T_{\text{repair}}$）；如果此时 $S$ 个热备槽已经全空，新坏的机器只能遭遇**热备池耗尽（Exhaustion）**，迫使全集群从 `5 min` 热切跌回 `45 min` 冷等待！其精确稳态耗尽概率为无溢出递推：
> $$B(0, a) = 1, \qquad B(s, a) = \frac{a \cdot B(s - 1, a)}{s + a \cdot B(s - 1, a)}$$
> 代入 $a = 8.0$ 一算：**配 $S = 8$ 台热备时，耗尽概率高达 $B(8, 8) = 23.56\%$**——将近每四次故障就有一次撞上空池子！

下面是我们的程序（[CPU 验证结果](evidence/runs/cpu/results.json)）在 `N_active = 2,048`、`MTBF = 3.0 h`、`T_repair = 24 h`、`C_block = 0.5 min`、`R_hot = 5 min`、`R_cold = 45 min`、`MFU = 45%` 下扫出的**净集群效率倒 U 形曲线**：

| 热备数 $S$ | 备机占比 $S / N_{\text{active}}$ | 热备耗尽概率 $B(S, 8)$ | 期望恢复耗时 $\mathbb{E}[R]$ | ETTR | 容量留存率 $\frac{N}{N+S}$ | **净集群效率（ETTR × 容量）** | **Cluster Goodput** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | `0.00%` | `100.00%` | `45.00 min` | `72.22%` | `100.00%` | `72.22%` | `32.50%` |
| `4` | `0.20%` | `57.46%` | `27.99 min` | `78.91%` | `99.81%` | `78.75%` | `35.44%` |
| `8`（平均坏机数） | `0.39%` | **`23.56%`** | `14.42 min` | `85.20%` | `99.61%` | `84.86%` | `38.19%` |
| `12` | `0.59%` | `5.14%` | `7.06 min` | `89.05%` | `99.42%` | `88.53%` | `39.84%` |
| **`17`（最优 $S^*$）** | **`0.83%`** | **`0.21%`** | **`5.09 min`** | **`90.14%`** | **`99.18%`** | **`89.40%`（峰值）** | **`40.23%`** |
| `24` | `1.17%` | `0.0003%` | `5.00 min` | `90.19%` | `98.84%` | `89.15%` | `40.12%` |
| `40` | `1.95%` | `0.00%` | `5.00 min` | `90.19%` | `98.08%` | `88.46%` | `39.81%` |
| `64` | `3.13%` | `0.00%` | `5.00 min` | `90.19%` | `96.97%` | `87.46%` | `39.36%` |

从表里可以提炼出一条极具实战价值的热备定容经验法则：
- **花 `0.83%` 的闲置备机税（`17` 台），换回 `+17.18` 个百分点的净效率暴涨（`72.22% → 89.40%`）**！这是因为 $17 \approx a + 3.2\sqrt{a}$，刚好把泊松波动的 3-sigma 尾部吸干（耗尽率压到 `0.21%`）。
- 如果现场硬件 RMA + 烤机周期是 **`72` 小时（3 天）**而非 `24` 小时，那么提供负荷 $a = 72 / 3 = 24.0$ 台，同样跑一遍我们的 `optimize_hot_spare_pool` 就能算出最优热备变为 **`S* = 36` 台（`1.76%`）**，净效率从 `72.22%` 跃升至 **`88.52%`**——这就是工业界常说万卡集群要备 **`~1%–2%`（约 `20–40` 台）热备节点**的定量出处！
- 反过来，如果超出最优值继续盲目堆热备（例如 `T_repair = 24 h` 时配 `64` 台），ETTR 早已饱和在 `90.19%` 纹丝不动，每多加一台热备都在纯扣容量税，净效率反而倒跌 `1.94` 个百分点。

### 5.2 热备替换 vs 弹性 DP 缩容：爆炸半径与规模拐点

为什么同样在 `16,384` GPU（`2,048` 节点、`T_repair = 24 h`、`R_cold = 30 min`）上，有时候热备完胜弹性缩容，有时候弹性缩容反而反超热备？关键取决于一个隐藏变量：**单个数据并行（DP）副本占用的节点数 $N_{\text{per\_replica}}$（即故障爆炸半径）**！

- **大规模 3D 并行模型（如 405B，每条 DP 副本占 `TP=8 × PP=16 → 16` 台节点，共 `128` 个 DP 副本，流水线调度基础见 [05.05 流水线并行调度](../../05-distributed-parallelism/05-pipeline-parallel-schedules/README.md)）**：在严格同构流水线下，坏掉 `1` 台节点意味着**整条 `16` 节点（`128` 张 GPU）的 DP 副本全部下线**，直到这台坏机修好回归！平均同时有 `~7.5` 台坏机在修，就等于平白闲置了 `~120` 台机器（活跃容量骤降到 **`94.12%`**）。而热备池是按**单节点粒度 1 换 1** 顶替，只需 `16` 台备机（活跃容量 **`99.22%`**）就能保持 `128` 条流水线满编固定拓扑运行！
- **纯单机 DP／FSDP 模型（每条 DP 副本仅占 `1` 台节点，共 `2,048` 个 DP 副本）**：坏 `1` 台节点只损失 `1` 台机器，平均活跃容量高达 **`99.61%`**，此时免留专职备机的弹性缩容反而占优！
- **优化动力学与工程隐性代价（衔接第 [07.07](../../07-training-data-and-optimization/07-learning-rate-schedule-clocks/README.md) 节）**：
  - 弹性缩容从 $D$ 降到 $D'$ 后，为了保持全局有效 batch size $B_{\text{global}}$ 不变，必须动态提高梯度累积步数 $G' = G \cdot D / D'$（当 $D'$ 不能整除 $G \cdot D$ 时会出现步内样本数抖动）；若改用缩小 $B_{\text{global}}$ 并同步缩放学习率，则会改变基于 optimizer step 与基于 seen tokens 的调度时钟对齐（见 `07.07` 节）。
  - 如果使用原生 TorchElastic 的 `wait_list` 默认行为（`include_scale_up_restart=True`），每台坏机修好回归都会触发**第二次全局重会合**，在 `16,384` GPU 上会把纯 DP 弹性缩容的净效率从 `90.61%` 拉低到 `88.87%`——瞬间失去相对热备（`89.43%`）的优势！因此弹性缩容在生产上必须**批处理回归节点**，或采用 TorchFT 式的在线 Peer 同步。

下表汇总了我们的多规模对比套件在 `128` 到 `16,384` GPU 下的精确计算结果（`MTBF_node = 6,144 h`、`T_repair = 24 h`、`R_cold = 30 min`、`MFU = 45%`；注：相比第 5.1 节的 `R_cold = 45 min`，此处冷等惩罚略小，因此 `16,384` GPU 的最优热备由 `17` 台微调为 `16` 台）：

| 集群规模（节点数／MTBF） | Cold Restart（Sync 8m）净效率 | Hot Spare Swap（Async 0.5m）净效率（$S^*$） | In-Memory Peer 净效率（$S^*$） | Elastic DP-Shrink（3D 并行 16n/副本）净效率 | Elastic DP-Shrink（纯 DP 1n/副本）净效率 | 工程选型结论 |
| --- | --- | --- | --- | --- | --- | --- |
| **`128` GPUs**（16n／`384 h`） | `97.26%` | **`99.21%`**（`S*=0`） | **`99.58%`**（`S*=0`） | `99.21%`（单副本无法缩） | `98.94%` | **不要配专职热备**（1 台备机扣 `5.88%` 税），开异步 ckpt 即可 |
| **`1,024` GPUs**（128n／`48 h`） | `91.77%` | **`97.13%`**（`S*=0`） | **`98.14%`**（`S*=0`） | `92.57%`（Act `94.4%`） | **`97.65%`**（Act `99.6%`） | 异步 ckpt 收益最大；千卡起建议用集群共享缓冲池 |
| **`4,096` GPUs**（512n／`12 h`） | `82.32%` | **`94.61%`**（`S*=5`） | **`97.05%`**（`S*=5`） | `90.34%`（Act `94.1%`） | **`95.49%`**（Act `99.6%`） | 同步冷重启跌破 83%；3D 并行选热备，纯 DP 可选弹性缩容 |
| **`16,384` GPUs**（2048n／`3 h`） | **`61.85%`** | **`89.43%`**（`S*=16`） | **`95.08%`**（`S*=16`） | `85.89%`（Act `94.1%`） | **`90.61%`**（Act `99.6%`） | 万卡必须上异步／内存级恢复 + 热备池（3D 并行）或 TorchFT 局部 Quorum |

### 5.3 五阶段恢复敏感性：钱和人力先砸在哪里？

当作业已经切到异步 checkpoint（$C_{\text{block}} = 0.5\text{ min}$），但恢复仍长达 `25.0 min`（ETTR = `80.70%`）时，把五个阶段逐一优化到目标值，单因素边际收益排序如下（摘自 `results.json`）：

1. **压缩 $T_{\text{replace/schedule}}$（`10.0 → 1.0 min`，上热备秒换）**：单点暴涨 **`+4.14` 个百分点**（`80.70% → 84.84%`）——**投资回报率最高的第一优先级**；
2. **压缩 $T_{\text{ckpt\_load}}$（`6.0 → 1.5 min`，分组单读 + RDMA 广播或内存拉取）**：单点提升 **`+2.04` 个百分点**（`80.70% → 82.75%`）；
3. **压缩 $T_{\text{detect}}$（`3.0 → 0.5 min`，收紧 Watchdog／健康探针）**与 **$T_{\text{init/NCCL}}$（`4.0 → 1.5 min`，开 `TORCH_ELASTIC_WORKER_IDENTICAL=1`、预编译缓存与并行建链）**：各提升 **`+1.13` 个百分点**；
4. **压缩 $T_{\text{drain/cordon}}$（`2.0 → 0.5 min`，自动化排空隔离）**：提升 **`+0.68` 个百分点**。

---

## 6. 代码练习

本节两道练习均只需 Python 3.12 标准库，在普通 CPU 上不到 `1` 秒即可完成全部解析计算与 `64 × 54` 天离散事件仿真。起始代码见 [`code/exercises.py`](code/exercises.py)，运行方式与验收命令见 [`code/README.md`](code/README.md)。

### 练习一：精确泊松更新 ETTR、Young-Daly 最优间隔与 54 天 Monte Carlo 仿真

**目标**：建立大规模集群故障恢复的精确数学与仿真验证模型，量化 $C_{\text{block}}$ 和五阶段恢复时间 $R$ 对 ETTR 与 Cluster Goodput 的决定性作用。

**要求**：在 [`code/exercises.py`](code/exercises.py) 中实现以下三个函数（保持全部 dataclass／TypedDict 与函数签名完全一致）：

1. `compute_young_daly_interval(mtbf_minutes, checkpoint_block_minutes) -> CheckpointIntervalRecommendation`：
   - 计算 Young 一阶估计 $\sqrt{2} \sqrt{C} \sqrt{M}$（避免 $C \cdot M$ 中间溢出）、Daly 一阶估计 $\sqrt{2 C M} - C$、Daly 高阶估计（当 $C \ge 2 M$ 时回落到渐近值 $M$），以及满足 $(1 - \lambda I^*) e^{\lambda (I^* + C)} = 1$ 的精确最优间隔（对数域求解并含极小 $\epsilon < 10^{-12}$ 泰勒分支，禁止指数溢出与精度抵消）。
2. `compute_analytical_ettr(spec: EttrSpec) -> AnalyticalEttrResult`：
   - 通过不可变配置 `EttrSpec` 接收 `mtbf_minutes`、`checkpoint_interval_minutes`、`checkpoint_block_minutes`、`recovery`（标量或 `RecoveryBreakdown`）、`active_nodes`、`spare_nodes` 与 `base_mfu`；全程使用无量纲比值 $(I/M, C/M, R/M)$ 计算精确 ETTR（含恢复期二次故障与不含恢复期故障两个版本）、无双重折扣的一阶周期近似 $(M \cdot \frac{I}{I+C} - \frac{I}{2})/(M+R)$、精确四项壁钟占比（须严格相加等于 `1.0`）、条件期望回滚时间（`math.expm1` + 极小 $x$ 泰勒展开 + 极大 $x > 700$ 防溢出），以及 `cluster_goodput`。
3. `simulate_cluster_training_lifecycle(spec: LifecycleSimSpec) -> LifecycleSimulationResult`：
   - 通过不可变配置 `LifecycleSimSpec` 接收仿真参数，使用 52 位开区间输出（严格落入 $(0, 1)$ 永不舍入到 `1.0`）的确定性 SplitMix64 PRNG 对指定墙钟时长（默认 `54` 天 = `77,760 min`）跑 `num_trials` 次离散事件仿真，完整模拟段内故障、回滚以及可选的恢复期二次故障，并输出与精确解析 ETTR 的绝对误差。

**验收条件**：
- 所有非法输入（`bool` 伪装整数、`NaN`／`Inf`、非正 `MTBF`／间隔、负恢复时间、`base_mfu > 1`）均须抛出 `TypeError` 或 `ValueError`。
- 精确最优间隔在 $\pm 10\%$ 扰动下必须严格取得更高 ETTR；四项壁钟占比之和与 `1.0` 误差小于 $10^{-11}$；`54` 天 Monte Carlo 均值与解析 ETTR 的绝对误差小于 `1%`（`0.01`）。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`code/answers.py`](code/answers.py)，单元测试见 [`code/test_answers.py`](code/test_answers.py)，实测日志见 [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) 与 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)。

**核心推导与避坑要点**：
1. **对数域求解精确最优 $I^*$**：方程 $(1 - u) e^{u + \epsilon} = 1$（其中 $u = \lambda I \in (0, 1)$，$\epsilon = \lambda C > 0$）等价于单调递减函数 $g(u) = \ln(1 - u) + u + \epsilon = 0$。用 `math.log1p(-u) + u + eps` 二分 `80` 步即可在常规区间达到机器精度且永不溢出；当 $\epsilon \ge 50$ 时令 $v = 1 - u$ 做不动点迭代 $v \leftarrow e^{-(1 + \epsilon - v)}$，避免 $1 - u$ 丢失精度。
2. **极小与极大 $\lambda T$ 的数值稳定性**：
   - 当 $x = \lambda(I + C) < 10^{-5}$ 时，直接算 $\frac{1}{\lambda} - \frac{T}{e^x - 1}$ 会出现两个巨大数相减的灾难性抵消，应切换至泰勒展开 $T(\frac{1}{2} - \frac{x}{12} + \frac{x^3}{720})$；同时用 $\mathbb{E}[\text{Rollback}] = p_{\text{fail}} \cdot \mathbb{E}[X \mid X < T]$ 保证非负精确。
   - 当 $x > 700$ 或 $\lambda R > 700$ 时 `math.exp` 会抛出 `OverflowError`，应直接进入极限分支（$p_{\text{succ}} = 0$，回滚与恢复按期望时长占比分配）。
3. **验证命令与实测结果**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/code -p "test_*.py" -v
   ```
   - `Sync + Cold (C=8m, R=25m)`：解析 ETTR = **`63.51%`**，54 天 64 次 MC 均值 = **`63.48%`**（误差 `0.027%`，平均 `376.08` 次故障）。
   - `Async + Hot Spare (C=0.5m, R=5m)`：解析 ETTR = **`90.19%`**，54 天 64 次 MC 均值 = **`90.23%`**（误差 `0.046%`，平均 `418.06` 次故障）。
   - `In-Memory Peer (C=0.1m, R=1.5m)`：解析 ETTR = **`95.90%`**，54 天 64 次 MC 均值 = **`95.92%`**（误差 `0.016%`，平均 `426.86` 次故障）。

</details>

### 练习二：Erlang-B 热备池最优定容与多规模容错架构选型器

**目标**：在热备容量税与冷等停机惩罚之间建立精确排队优化模型，并横向对比四大恢复架构在不同集群规模与并行拓扑下的真实净产出。

**要求**：在 [`code/exercises.py`](code/exercises.py) 中实现以下两个函数：

1. `optimize_hot_spare_pool(spec: HotSparePoolSpec) -> HotSpareOptimizationResult`：
   - 通过不可变配置 `HotSparePoolSpec` 接收节点数、单机 MTBF、维修时长、保存阻塞与热／冷恢复耗时，计算集群 MTBF 与提供负荷 $a = T_{\text{repair}} / \text{MTBF}_{\text{cluster}}$（检查溢出），用无溢出 Erlang-B 递推计算每个热备数 $S \in [0, S_{\max}]$ 的耗尽概率 $B(S, a)$、两态混合恢复精确 ETTR、容量留存率 $N_{\text{active}} / (N_{\text{active}} + S)$ 与净集群 Goodput，返回使净效率最大化的最优热备数 $S^*$ 及完整扫描序列。
2. `compare_recovery_architectures(spec: ArchitectureCompareSpec | None = None) -> ArchitectureComparisonResult`：
   - 通过不可变配置 `ArchitectureCompareSpec` 对每个集群规模（要求 `nodes > nodes_per_dp_replica` 时整除副本节点数，避免静默丢弃余数节点）评估 `Cold Restart (Sync 8m)`、`Hot Spare Swap (Async 0.5m)`、`In-Memory Peer Recovery` 与 `Elastic DP-Shrink`（基于生灭过程对数归一化稳态分布与到达率加权触底概率求平均活跃副本比，支持 `include_scale_up_restart` 开关量化原生 `wait_list` 二次重启税）。

**验收条件**：
- 在 `N_active = 2,048`、`MTBF_node = 6,144 h`、`T_repair = 24 h`、`C = 0.5 m`、`R_hot = 5 m`、`R_cold = 45 m` 下，必须求出精确峰值 **`optimal_spare_nodes = 17`**（净效率增益 `> +17` 个百分点），且 `S = 64` 的净效率必须低于 `S = 17`；`N_active = 16` 的小集群必须求出 `optimal_spare_nodes = 0`。
- 在 `16,384` GPU、`nodes_per_dp_replica = 16` 下，`In-Memory Peer > Hot Spare Swap > Elastic DP-Shrink > Cold Restart`；切换到 `nodes_per_dp_replica = 1` 时，`Elastic DP-Shrink` 的活跃容量比须跃升 `4` 个百分点以上；开启 `include_scale_up_restart=True` 须严格降低 `Elastic DP-Shrink` 的 ETTR。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [`code/answers.py`](code/answers.py)，单元测试见 [`code/test_answers.py`](code/test_answers.py)，原子导出结果见 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)。

**关键推导与常见错误**：
1. **绝对不要用阶乘直接算 Erlang-B**：当 $a = 24$、$S = 64$ 时直接算 $a^S / S!$ 极易溢出或下溢；递推式 $B(s, a) = \frac{a B(s - 1, a)}{s + a B(s - 1, a)}$ 始终落在 $[0, 1]$ 内，数值绝对稳定。
2. **生灭过程对数权重归一化**：对于弹性缩容状态 $k \in \{0, \dots, D - D_{\min}\}$（$k$ 个副本离线待修），由细致平衡 $\pi_k / \pi_{k-1} = \lambda_{k-1} / \mu_k = \frac{(D - k + 1) N_{\text{rep}} T_{\text{repair}}}{k \cdot \text{MTBF}_{\text{node}}}$，累加 `log_weights` 后做 `log-sum-exp`（减去最大值再 `exp`），即使 $D = 2{,}048$ 个副本也不会溢出。
3. **验证边界说明**：本练习的 CPU 数值验证覆盖精确泊松更新与稳态排队规律；真实集群中的**关联性故障**（如整机柜掉电、交换机重启、共享文件系统抖动）以及 **CUDA Graph／编译重捕获耗时**需要在真实多机集群上通过故障注入演练额外标定。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么单台机器年故障率只有 `8%`、看似很稳定，万卡集群却每几小时就会中断一次？ETTR 和 MFU、Cluster Goodput 是什么关系？ | 同步分布式训练是串联系统，独立泊松故障率按节点数 $N$ 线性叠加（$\text{MTBF}_{\text{cluster}} = \text{MTBF}_{\text{node}} / N$），再叠加 GPU／HBM3 ECC、IB／RoCE 链路与软件异常，16k GPU 实测 MTBF 跌至 `3–5 h`（Llama 3 为 `3.09 h`）。**MFU** 只反映健康跑一步时的计算效率；**ETTR** 是提交的有效训练时间占总墙钟时间的比例（扣除了保存阻塞、回滚与五阶段恢复）；**Cluster Goodput = ETTR × 容量留存率 × MFU**，三者缺一不可。 |
| **实现分析** | PyTorch `DynamicRendezvousHandler` 中 `wait_list` 和 `redundancy_list` 有什么区别？为什么 `LocalElasticAgent` 检测到 D-state 会把 `_remaining_restarts` 清零？ | 在 `dynamic_rendezvous.py` 中，本轮已 `complete` 后新到的节点：若 `len(participants) < max_nodes` 则进入 `wait_list`，`num_nodes_waiting() > 0` 会让 `SimpleElasticAgent._invoke_run` 主动重启全部健康 worker（且不扣 `max_restarts`）；若 `len(participants) == max_nodes` 则进入 `redundancy_list`，既不触发多余重启，也豁免 `join_timeout`，充当协议层热备，等活跃节点心跳超时被 `_sanitize` 剔除后立刻顶上。D-state 进程被内核卡死且无法被 `SIGKILL` 回收，仍占用 GPU／NIC 资源，原地重启必冲突，因此 `LocalElasticAgent` 清零重启次数强制退出，交由调度器隔离换机。 |
| **方案选择** | `16,384` 卡训 405B（3D 并行）时，该选“保留 ~1–2% 热备节点”还是“不留热备、坏机就弹性 DP 缩容”？什么情况下结论会反转？ | **405B 3D 并行选热备池（+ 异步／内存恢复）**：单条 DP 副本占 `16` 节点（`128` 卡），弹性缩容坏 `1` 台机就让整条 `16` 节点流水线陪葬闲置，平均活跃容量跌到 `~94.1%`，且还要处理梯度累积／学习率时钟对齐与重编译；而 `17` 台热备（`0.83%`，维修期 24h）按 1 节点粒度顶替，净效率达 `89.4%`（比弹性缩容高 `3.5` 个百分点）。**反转条件**：（1）单副本仅占 `1` 节点的纯 DP／FSDP 作业（爆炸半径缩小 `16×`，活跃容量 `99.6%`）；（2）Spot／抢占式弹性算力池没有固定配额；（3）采用 **TorchFT** 副本组隔离消除健康组重启，或 **Oobleck** 异构模板把受损流水线的其余 15 台机器重新拼起来。 |
| **排障验证** | 万卡作业 ETTR 只有 `70%` 左右，你上线后按什么顺序排查并验证优化效果？ | 先按四项墙钟账本（Useful／Ckpt／Rollback／Recovery）和五阶段恢复时间戳（`T_detect`、`T_drain`、`T_replace`、`T_init`、`T_ckpt_load`）做归因，不要盲改参数。（1）若 `Ckpt + Rollback > 15%`：检查是否仍在同步写远端存储或 `I` 严重偏离 Young-Daly $\sqrt{2 C_{\text{block}} M}$；（2）若 `T_replace` 占比最高：查热备池耗尽率 $B(S, a)$ 和坏机维修周期 $T_{\text{repair}}$，优先补齐热备至 $a + 2.5\text{–}3\sqrt{a}$ 并接入自动健康筛选；（3）若 `T_init` 飙升：检查是否开启 `TORCH_ELASTIC_WORKER_IDENTICAL=1` 和 `cas_backoff_max_seconds` 避免 TCPStore 惊群，核对 NCCL 建链日志（见 [09.04 NCCL 拓扑探测与调优](../../09-networking-and-rdma/04-nccl-topology-algorithms-tuning/README.md)）；（4）若 `T_ckpt_load` 慢：改为 DP 组单读 + RDMA 广播或内存级 Peer 恢复；（5）用受控故障注入（主动 kill 1 张卡／cordon 1 台机）实测端到端恢复 SLA，并与 54 天仿真预测对照。 |

---

## 8. 适用范围与延伸

### 简化假设与边界限制

1. **独立齐次泊松故障假设**：本文解析模型与仿真假设故障按恒定速率 $\lambda$ 独立到达，未显式建模**相关联批量故障（correlated failures）**——例如整台 Top-of-Rack 交换机重启、机房供电闪断、共享存储（Lustre／GPFS）全局抖动，或训练初期“婴儿夭折期（bath-tub curve）”的较高失效率。关联性故障会瞬时击穿按独立故障估算的热备池，因此生产定容通常会在 Erlang-B 理论峰值 $S^*$ 基础上再叠加单个故障域（如 1 个机柜／IB 叶子交换机）的冗余余量。
2. **异步 Checkpoint 的暴露窗口（Exposure Window）**：Young-Daly 公式代入的是同步阻塞时间 $C_{\text{block}}$；但在第 [06.04](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 节所述的两阶段异步落盘中，如果后台刷盘需要 $C_{\text{async}}$ 分钟，那么在刷盘完成前发生集群级崩溃，仍需回滚到上一个已持久化的 checkpoint。只要 $C_{\text{async}} \ll I$（且不触发背压阻塞），额外回滚期望仅增加 $\approx \lambda C_{\text{async}} I$，属于二阶小量。
3. **验证边界**：本节所有数值结论均在 CPU 上通过精确解析公式与离散事件 Monte Carlo 仿真完成闭环验证，不涉及真实万卡 GPU 集群的硬件实测；真实生产中 `T_init` 与 `T_ckpt_load` 还受容器镜像拉取、CUDA 初始化、内核编译缓存（`TORCHINDUCTOR_CACHE_DIR`）与共享存储 QoS 限制。

### 常见误区速查

- **误区 1**：“只要单步 MFU 高，训练就快。”——万卡规模下，把 ETTR 从 `63.5%` 提到 `90.2%` 等价于凭空多出 `42%` 的集群算力，收益常远超数月艰苦的算子调优。
- **误区 2**：“热备节点平白闲置，一定是浪费。”——当集群规模跨过千卡—四千卡拐点后，不到 `1%` 的热备税换来十几个百分点的净 Goodput 提升；只有百卡级小集群才不应预留专职热备。
- **误区 3**：“`min_nodes < max_nodes` 开了弹性缩容就万事大吉。”——若忽视 3D 并行副本爆炸半径、batch／LR 时钟漂移和 `wait_list` 频繁回归触发的二次重会合，弹性缩容反而可能跑输热备池。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
