---
title: "训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？"
date: "2026-12-30"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "05"
article_id: "12.05"
topics: [adaptive-checkpointing, dynamic-fault-tolerance, weibull-hazard, backpressure, hot-spare, torchft, torchtitan, dcp]
prerequisites: ["06.04", "07.07", "12.02", "12.03"]
source_checked_at: "2026-12-30T11:02:00+08:00，固定 PyTorch main (6a177fbd)、TorchTitan main (ef71112a) 与 TorchFT main (85fbd2f1)，以及 CheckFreq (FAST '21) / Bougeret et al. (SC '11) / ByteCheckpoint (arXiv:2407.20143v4)"
---

# 训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？

<!-- textbook-nav -->
> 所属章节：[第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) ｜ 本节编号：`12.05` ｜ 发布日期：`2026-12-30`
> 上一节：[12.04 多机推理路由、冷启动自动扩缩容与单百万 Token 成本建模](../04-inference-autoscaling-routing-and-cost-modeling/README.md) ｜ 下一节：[12.06 推理集群多租户弹性池与 SLO 混部调度](../06-multi-tenant-elastic-pool-and-slo-scheduling/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在第 12.03 节的稳态泊松模型里，只要一次算出固定的 Young-Daly 间隔、同步阻塞与热备数似乎就能高枕无忧；但在连续数周的万卡预训练中，故障率 $\lambda(t)$ 会随光模块退化、HBM 温升与重启磨合剧烈漂移，并行存储后台落盘耗时 $W_{\text{persist}}(t)$ 会因评估并发抢占带宽暴涨十倍，而静态热备池也会在故障风暴中瞬间耗尽。多策略 30 天（720 h）非平稳仿真证明：**① 单独缩短 Checkpoint 周期而不看存储背压和热备容量是危险的**——当 $W_{\text{persist}}$ 飙升至 900 s 时，若按风暴期 Daly 理论值强行缩到 6.81 min，每次保存都会撞上未完成的 `save_future` 引发背压停顿；而只改节拍不动静态热备池（S = 17），30 天均值 ETTR 仅从 82.04% 微升至 82.08%（热备耗尽仍高达 97.62 次）。**② 非对称安全地板 + 折扣 Gamma-Poisson 估计 + 动态热备定容形成真正协同**——用带右删失暴露的折扣后验追踪 $\hat{\lambda}(t)$，配合“快升慢降”平滑 $W_{\text{persist}}(t)$ 与**非对称安全旁路**（安全地板违规时立即抬升周期、其余调整才受迟滞与驻留期约束），将 30 天平均背压停顿从 2.1964 h 压至 0.0080 h（降幅 275×）；联动 Erlang-B 动态热备池把耗尽次数砍到 15.88 次，净集群效率抬升至 84.47%；若进一步用 TorchFT 副本组局部 Quorum 隔离爆炸半径，30 天均值 ETTR 与净效率可跃升至 96.34% 与 95.02%。**③ 控制面必须守住单调步号与提交门控**——绝不可在运行期直接修改取模公式 `curr_step % interval == 0`，而应由协调者统一计算并广播单调目标步 `next_ckpt_step = last_ckpt_step + applied_steps`，并在 TorchFT 下由 `step_committed` 门控学习率与优化步计数。

读完本节，你将能够：

1. 用 Weibull 瞬时风险率与**带右删失暴露的折扣 Gamma-Poisson 共轭后验**，定量刻画集群故障率漂移、突发风暴与无故障恢复期；
2. 设计兼具 **Daly 精确周期、CheckFreq 开销地板、异步持久化背压地板、非对称安全旁路与迟滞／驻留门控**的自适应节拍控制器，并避免取模相位跳变与跨卡死锁；
3. 基于 PyTorch DCP（`6a177fbd`）、TorchTitan（`ef71112a`）与 TorchFT（`85fbd2f1`）一手源码，追踪两阶段 `AsyncSaveResponse`、`maybe_wait_for_saving()`、`participating_rank() == 0` 写盘与 `step_committed` 时钟保护；
4. 用 30 天非平稳离散事件仿真，量化对比静态基线、仅自适应节拍、自适应节拍 + 动态热备池以及 TorchFT 局部 Quorum 四种协同架构的真实收益边界。

前置阅读：[06.04 异步 checkpoint 暂存与落盘边界](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md)、[07.07 学习率调度时钟](../../07-training-data-and-optimization/07-learning-rate-schedule-clocks/README.md)、[12.02 慢卡检测与 NCCL Hang](../02-straggler-detection-nccl-hang-flight-recorder/README.md)、[12.03 弹性训练与 ETTR 建模](../03-elastic-training-fault-recovery-goodput/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在上一章训练可靠性主线 [12.03](../03-elastic-training-fault-recovery-goodput/README.md) 中，我们为 16,384 张 GPU（2,048 台 8 卡节点）的 405B 训练任务算出了漂亮的稳态配置：按历史 `MTBF = 3.0 h`、异步暂存阻塞 `C_block = 30 s` 与平均维修时长 24 h，配 `S = 17` 台热备节点、每 262 步（13.09 min，单步 3.0 s）保存一次，集群 ETTR 稳稳站在 90%+。

但任务真正连续跑满第 10 天后，三个原本互相“解耦”的假设同时失灵了：

1. **故障率非平稳漂移（故障风暴）**：机房东侧两排风冷与光模块温升，叠加一批 HBM 边缘健康卡连续触发不可纠正 ECC，集群等效 MTBF 在 48 小时内从 3.0 h 骤降到 0.85 h（每 51 分钟断一次）。此时在修坏机期望负载 $a = 24 / 0.85 = 28.24$ 台，远超静态备机 17 台，热备池耗尽率飙升到 43.79%，作业反复卡在 45 min 冷等待里。
2. **共享存储背压波动**：恰逢评估集群与另外两个训练任务同时冲击并行存储，原本 45 s 完成的后台 `persist()` 拉长到 900 s（15 min）。某工程师看到故障变频繁，拍脑袋把保存周期从 262 步手动压成 136 步（6.81 min）——结果每次触发新保存，TorchTitan 的 `maybe_wait_for_saving()` 都被上一轮没写完的 `save_future` 硬生生卡住 8 min 多，GPU 算力直接空转！
3. **热改周期引发同步崩溃与学习率漂移**：另一位同学在代码里把 `self.interval` 从 100 改成 60 时，忘记底层还是 `curr_step % interval == 0` 的取模判断，更忘记各个 rank 如果各自看本地计时器改周期，会导致部分 rank 进了 `dcp.async_save` 集合通信而另一半跳过，当场通信卡死；而切到 TorchFT 局部 Quorum 弹性降容后，被踢出重拉的副本组如果照常推进 `lr_scheduler.step()`，权重与学习率就会彻底错位。

这些问题共同构成今天唯一的核心主问题：

> **当万卡训练集群遭遇故障率漂移 $\lambda(t)$、异步落盘背压波动 $W_{\text{persist}}(t)$ 与局部副本组弹缩时，如何把在线风险估计、多约束自适应 Checkpoint 节拍、动态热备定容与 Quorum 提交时钟协同成一个稳定闭环？**

---

## 2. 先补齐必要基础：为什么“恒定泊松 + 固定周期”在长跑中会失灵？

不要一上来就堆控制器代码，先把两个直觉概念和两个常见数学陷阱用小数字数清楚。

### 2.1 非平稳故障：Weibull 风险率与“只统计已发生故障”的陷阱

1974 年 Young 与 2006 年 Daly 的经典模型都建立在**齐次泊松过程（Homogeneous Poisson Process）**上：无论机器连续跑了 10 分钟还是 100 小时，下一小时坏掉的概率永远是常数 $\lambda$。Bougeret 等人在 SC '11 论文（`DOI: 10.1145/2063384.2063428`）中严格证明：**只有故障间隔服从无记忆指数分布时，等周期 Checkpoint 才是最优的**。

工程上刻画时变故障最基础的工具是 **Weibull 瞬时风险率（Hazard Rate）**——给定系统已经存活到时刻 $t$，在 $[t, t+\mathrm{d}t)$ 内发生故障的条件概率密度为：

$$h(t) = \frac{\beta}{\alpha} \left(\frac{t}{\alpha}\right)^{\beta - 1}, \qquad \alpha > 0,\ \beta > 0$$

其中 $\alpha$ 是尺度参数（特征寿命），$\beta$ 是决定风险走向的形状参数。下面这组由 [`run_answers.py`](code/run_answers.py) 算出的精确数值（固定 $\alpha = 10.0\text{ h}$）把三种物理形态摆在同一张表上：

| 运行时长 $t$ | $\beta = 0.7$（磨合期递减 DHR） | $\beta = 1.0$（恒定泊松） | $\beta = 1.8$（老化／温升递增 IHR） | 工程含义 |
| --- | --- | --- | --- | --- |
| 0.5 h | **0.171952 /h** | 0.100000 /h | 0.016385 /h | 刚重启完：软件／配置／冷卡暴露高发（$\beta<1$）或最干净（$\beta>1$） |
| 2.0 h | 0.113446 /h | 0.100000 /h | 0.049670 /h | 磨合期风险快速回落 |
| 5.0 h | 0.086180 /h | 0.100000 /h | 0.103383 /h | 交叉点附近 |
| 10.0 h | 0.070000 /h | 0.100000 /h | 0.180000 /h | 进入老化区：$\beta=1.8$ 已反超 $\beta=1.0$ 近 1.8× |
| 20.0 h | 0.056858 /h | 0.100000 /h | **0.313398 /h** | 热累积／软错积累使下一小时崩溃风险翻到基线 3.13× |

> **初学者最容易犯的第一个错误：用“最近几次已发生故障的平均间隔”估算实时故障率。**
>
> 假设第 10 天 `10:00–12:00` 集群在 2 小时内连续崩了 3 次（每次间隔 ~40 min），之后工程师紧急隔离了那批坏卡，到 `20:00` 为止连续 8 小时一次都没再崩。如果你只记录“最近 3 次故障之间的间隔”，算出来的 MTBF 永远卡在 **40 min（0.67 h）**！因为你忽略了这 8 小时里一直在累加的**无故障存活时间（右删失暴露，Right-Censored Exposure）**。

解决这个问题最优雅的模型是**带指数遗忘因子的 Gamma-Poisson 共轭后验**。记先验为 $\text{Gamma}(\alpha_0, \beta_0)$（本节默认 $\alpha_0 = 2.0$ 次、$\beta_0 = 6.0\text{ h}$，对应先验均值 $\lambda_0 = \alpha_0 / \beta_0 = 1/3\text{ h}^{-1}$、$\text{MTBF}_0 = 3.0\text{ h}$），设每小时遗忘因子为 $\gamma \in (0, 1]$（本节取 0.85，半衰期约 4.27 h）。每经过一段时长 $\Delta t$ 且期间观测到 $n \ge 0$ 次故障时，执行：

$$\alpha' = \gamma^{\Delta t} \alpha + n, \qquad \beta' = \gamma^{\Delta t} \beta + \Delta t, \qquad \hat{\lambda}_{\text{eff}} = \frac{\alpha'}{\beta'} \cdot \left(1 + \kappa \cdot s_{\text{hw}}\right)$$

其中 $s_{\text{hw}} \in [0, 1]$ 是根据机群可纠正 ECC（CEE）突增、NVLink CRC 错包或温度告警归一化的前兆评分，$\kappa \ge 0$ 为遥测增益系数（本节取 1.0）。注意看右删失是如何自动生效的：
- **风暴刚来（2 小时内崩 3 次 + $s_{\text{hw}} = 0.5$）**：$\hat{\lambda}_{\text{eff}}$ 立刻从 0.3333 /h 跃升至 **1.0525 /h**（估计 MTBF 瞬间压到 **0.9501 h**）；
- **风暴平息后连续 0 故障**：即使 $n = 0$，每过 2 小时 $\beta'$ 都在累加暴露时间而 $\alpha'$ 按 $0.85^2$ 衰减，因此估计 MTBF 按 **2.0480 h → 2.9099 h → 4.1029 h → 5.7541 h** 平滑回稳，不会死锁在历史风暴里。

### 2.2 异步 Checkpoint 里的“两道地板”：为什么不能只套 Young-Daly 公式？

在第 [06.04](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 节中我们已经知道，现代异步 Checkpoint 由**阻塞计算的关键路径暂存 $C_{\text{block}}$**（对应 CheckFreq 中的暴露同步延迟 $T_o$）和**后台落盘持久化 $W_{\text{persist}}$** 组成。假设单步耗时 $T_{\text{iter}} = 3.0\text{ s}$、同步暂存耗时 $C_{\text{block}} = 30\text{ s}$：

1. **Daly 风险目标步数 $k_{\text{daly}}$**：解精确最优方程 $(1 - \hat{\lambda} I)e^{\hat{\lambda}(I + C_{\text{block}})} = 1$（见 12.03 节推导），换算为步数 $k_{\text{daly}} = \text{round}(I^* / T_{\text{iter}})$。当 `MTBF = 3.0 h` 时，$I^* = 13.0852\text{ min} \to k_{\text{daly}} = 262$ 步；当 `MTBF` 跌至 0.85 h 时，$I^* = 6.8121\text{ min} \to k_{\text{daly}} = 136$ 步。
2. **CheckFreq 开销地板 $k_{\text{ovh}}$**：来自 CheckFreq（FAST '21）Algorithm 1。若允许的暂存运行时开销上限为 $p_{\max} = 5\%$，则每次 $30\text{ s}$ 的关键路径阻塞至少需要摊销到：
   $$k_{\text{ovh}} = \left\lceil \frac{C_{\text{block}}}{p_{\max} \cdot T_{\text{iter}}} \right\rceil = \left\lceil \frac{30}{0.05 \times 3.0} \right\rceil = 200\text{ 步}$$
3. **异步落盘背压地板 $k_{\text{bp}}$**：如果允许最多 1 个在途异步保存（保证崩溃最多回滚 1 个在途 + 1 个完整间隔，同时不挤爆主机 `/dev/shm` 与 Pinned 内存），那么在下一轮触发保存前，上一轮后台持久化最好已经落盘完成。引入安全裕度系数 $\eta_w = 1.05$：
   $$k_{\text{bp}} = \left\lceil \frac{\eta_w \cdot \hat{W}_{\text{persist}}}{T_{\text{iter}}} \right\rceil$$
   当存储空载 $\hat{W}_{\text{persist}} = 45\text{ s}$ 时，$k_{\text{bp}} = 16$ 步，远小于 262；可一旦存储拥塞把 $\hat{W}_{\text{persist}}$ 拉到 900 s，**$k_{\text{bp}}$ 直接飙升到 315 步（15.75 min）**！

此时把三个条件合并成统一目标周期：

$$k_{\text{target}} = \text{clamp}\Big(\max(k_{\text{daly}},\ k_{\text{ovh}},\ k_{\text{bp}}),\ k_{\min},\ k_{\max}\Big)$$

Look closely：在“故障风暴 + 存储拥塞”双碰头下，$k_{\text{daly}} = 136$ 想**缩短**周期少丢步，而 $k_{\text{bp}} = 315$ 必须**拉长**周期避开 `maybe_wait_for_saving()` 硬等待！如果违背背压地板硬跑 200 步（600 s），每一轮保存都会在 `save_future.result()` 上干等 300 s（5 分钟白白空转，甚至比多跑几步的回滚风险更大）。

---

## 3. 用具体例子走一遍：四项决策门控、取模跳变陷阱与动态热备

下图（图源 [`adaptive-fault-tolerance-cadence-loop.mmd`](figures/adaptive-fault-tolerance-cadence-loop.mmd)）把**观测面 → 多约束与防震荡控制器 → 动态热备／TorchFT 协同执行面**串成一条闭环。

```mermaid
flowchart TB
  subgraph Obs["1. 非平稳观测面：故障率漂移与存储背压"]
    direction LR
    FailEv["故障事件与无故障存活时间 (右删失暴露 delta_t)"] --> Est["折扣 Gamma-Poisson 后验 alpha, beta 与硬件风险评分 s_hw"]
    Tele["硬件前兆遥测 (CEE / NVLink CRC / 温升)"] --> Est
    Persist["后台 persist_sec 实测延迟"] --> EMA["非对称 EMA 平滑 (快升 0.9 / 慢降 0.3)"]
  end

  subgraph Ctrl["2. 多约束自适应控制器与防震荡门控"]
    direction TB
    Est -->|"lambda_hat(t)"| Daly["Daly 精确最优周期 k_daly"]
    EMA -->|"W_persist(t)"| Floors["双下界约束：CheckFreq 开销地板 k_ovh 与背压地板 k_bp"]
    Daly --> Merge["目标周期 k_target = clamp(max(k_daly, k_ovh, k_bp))"]
    Floors --> Merge
    Merge --> Gate{"非对称安全门控：k_current 小于安全地板？"}
    Gate -->|"是：立即抬升防止背压雪崩"| CommitCad["更新 applied_steps"]
    Gate -->|"否：校验 min_dwell_steps 与 hysteresis_rel"| Hyst{"满足驻留期且相对变化 >= 15%？"}
    Hyst -->|"是"| CommitCad
    Hyst -->|"否：保持原节拍"| KeepCad["维持 current_steps"]
    CommitCad --> Mono["协调者广播单调计划点 next_ckpt_step = last_ckpt_step + applied_steps"]
    KeepCad --> Mono
  end

  subgraph Exec["3. 容量与落盘协同执行面"]
    direction LR
    Est -->|"offered_load = T_repair * lambda_hat"| Spare["动态热备池 Erlang-B 定容 S*(t) (含预热提前期 L_prov)"]
    Mono -->|"step_committed 后触发"| Save["TorchTitan / DCP 两阶段 async_save (staging -> persist)"]
    Quorum["TorchFT Lighthouse 局部 Quorum：坏组剥离与 Peer 内存拉取"] -->|"participating_rank == 0 写主盘"| Save
  end

  Save -. "下一轮实测 persist 耗时反馈" .-> Persist
```

### 3.1 例子一：为什么“普通迟滞”会卡死安全地板，又怎样用非对称旁路解决？

假设我们配置了防震荡门控：最小驻留期 `min_dwell_steps = 120` 步、相对迟滞阈值 `hysteresis_rel = 15%`（即正常情况下，除非目标周期变化幅度 $\ge 15\%$ 且距上次调频已过 120 步，否则不切换）。下面直接看 [`results.json`](evidence/runs/cpu/results.json) 里算出的 5 组典型决策边界：

| 场景 | 当前步 / 上次改频步 / 当前周期 | 估计 MTBF / 实测 `persist_sec` | `k_daly` / `k_ovh` / `k_bp` | 决策输出与触发原因 |
| --- | --- | --- | --- | --- |
| **正常微调被迟滞拦截** | 300 / 0 / 250 步 | 3.0 h / 45 s | 262 / 200 / 16 | `applied=250`，`changed=False`（4.8% < 15%，`held_by_hysteresis`） |
| **拥塞突袭触发非对称安全抬升** | 600 / 580 / 290 步 | 0.85 h / 900 s | 136 / 200 / **315** | **`applied=315`**，`changed=True`（**仅距上次改频 20 步、变化 8.6%，因违背安全地板直接旁路放行：`safety_floor_raise`**） |
| **对比：关闭背压地板的后果** | 600 / 300 / 262 步 | 0.85 h / 900 s | 136 / 200 / 315 | `applied=200`（600 s），之后每次必等 `900 - 600 = 300 s` 硬背压 |
| **存储恢复后切回高频** | 900 / 600 / 315 步 | 0.85 h / 45 s | 136 / **200** / 16 | `applied=200`，`changed=True`（`36.5% >= 15%` 且已驻留 `300 >= 120` 步，`switch_accepted`） |
| **过早缩回被驻留期拦截** | 640 / 600 / 315 步 | 0.85 h / 45 s | 136 / 200 / 16 | `applied=315`，`changed=False`（40 < 120，`held_by_dwell`） |

> **初学者最容易踩的第二个陷阱（我们在初版仿真中亲手抓到的真实 Bug）**：
>
> 当后台写盘延迟从 45 s 跳到 900 s 时，如果采用对称平滑（例如 0.5 EMA）+ 普通 15% 迟滞，平滑值爬坡到 793 s -> 847 s 时，`bp_floor` 从 278 步小步涨到 297 步（相对涨幅仅 6.8% < 15%）。普通迟滞会把当前周期死死锁在 278 步（834 s < 900 s），导致之后**每一轮**都白等 66 s 背压！
>
> 因此，生产控制器必须采用**两条非对称规则**：① 观测侧对 `persist_sec` 用**快升慢降非对称 EMA**（突增权重 0.9、回落权重 0.3）；② 决策侧引入**安全地板旁路**（一旦 `current_steps < safety_floor`，无视迟滞与驻留期立即向上抬升到 `target_steps`；仅当周期向下放松或围绕 Daly 最优值微调时，才受迟滞与驻留期保护）。仿真结果证实，这一改动把 30 天平均背压停顿从数小时直接压缩到 **0.0080 h（不足 30 秒）**。

### 3.2 例子二：取模相位跳变 vs 单调计划步

假设训练本来每 100 步保存一次（在第 100 步刚存完）。第 115 步检测到故障风暴，控制器决定把间隔切到 60 步。
- 如果沿用 `curr_step % interval == 0`：由于 `120 % 60 == 0`，系统在第 120 步**立刻又存一次**——距第 100 步仅隔 **20 步**！如果反向从 60 改成 100（例如在第 125 步切换），下一次 `step % 100 == 0` 要等到第 200 步，间隔突然拉长到 **75 步**，恰好违背刚刚算出来的风险上界。
- 在 `detect_modulo_phase_jump` 验证（`1..300` 步，第 115 步从 100 切到 60）中：`modulo` 共触发 **5** 次、最小间隔坍缩到 **20 步**（最大 60 步）；而改用单调计划点 **`next_ckpt_step = last_ckpt_step + applied_steps`** 后，触发点严格落在 `100 -> 160 -> 220 -> 280`（共 3 次，最小间隔 60、最大 100，零相位抖动）。

### 3.3 例子三：静态热备在故障风暴下如何按 Erlang-B 崩溃？

在维修时间 $T_{\text{repair}} = 24\text{ h}$ 下，热备池容量 $S$ 与实测提供负荷 $a(t) = T_{\text{repair}} \cdot \hat{\lambda}(t)$ 的关系（无溢出递推 $B(s, a) = \frac{a B(s-1, a)}{s + a B(s-1, a)}$）如下表（来自 [`results.json`](evidence/runs/cpu/results.json)）：

| 集群等效 MTBF | 在修坏机期望负载 $a = 24 / \text{MTBF}$ | 若静态锁死 `S = 17` 的耗尽率 $B(17, a)$ | 守住 $\le 1\%$ 耗尽率所需动态热备 $S^*$ |
| --- | --- | --- | --- |
| 3.00 h（稳态基线） | 8.000 台 | 0.21%（0.002127） | 15 台 |
| 2.00 h（轻度波动） | 12.000 台 | 4.09%（0.040900） | 20 台 |
| 1.20 h（中度退化） | 20.000 台 | 25.57%（0.255714） | 30 台 |
| 0.85 h（突发风暴） | 28.235 台 | **43.79%**（0.437888） | **40 台** |

看清这个数字反差：**平时只需 15-17 台热备，风暴期一旦 $a$ 爬到 28.24，静态 17 台就会出现接近二分之一的冷等待概率；而把热备动态扩容到 40 台（仅占 2,048 活跃节点的 1.95%），就能把耗尽概率重新压回 1% 以内。**

---

## 4. 从原理走到当前代码

下面我们对照 `pytorch/pytorch`（固定提交 `6a177fbd`）、`pytorch/torchtitan`（固定提交 `ef71112a`）与 `meta-pytorch/torchft`（固定提交 `85fbd2f1`）的三份一手源码，逐一回答自适应节拍落地到生产框架时必须踩准的四个工程接口。

### 4.1 PyTorch DCP 与 TorchTitan `CheckpointManager`：异步两阶段边界与背压锚点

这段源码回答的问题是：**自适应控制器所需的“关键路径阻塞 $C_{\text{block}}$”“后台落盘耗时 $W_{\text{persist}}$”和“在途背压检查点”在真实框架里分别对应哪些对象？**

查看 PyTorch [`torch/distributed/checkpoint/state_dict_saver.py#L298-L396`](https://github.com/pytorch/pytorch/blob/6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea/torch/distributed/checkpoint/state_dict_saver.py#L298-L396)（本地归档 [`state_dict_saver.py-L298-L396.txt`](evidence/upstream/pytorch/state_dict_saver.py-L298-L396.txt)）与 TorchTitan [`torchtitan/components/checkpointer/dcp.py#L420-L515`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/components/checkpointer/dcp.py#L420-L515)（本地归档 [`dcp.py-L402-L567.txt`](evidence/upstream/torchtitan/dcp.py-L402-L567.txt)）：

```python
# pytorch/torchtitan @ ef71112a64745758bc585616a732aa930cfa26a1
# torchtitan/components/checkpointer/dcp.py (L421-L508 精简对照，保留真实控制流)
if not self._should_save(curr_step, last_step):
    return False

self.maybe_wait_for_saving()  # 背压锚点：若上一轮 save_future 未完成，此处硬阻塞！
self._purge_stale_checkpoints(saving_step=curr_step)
...
if self.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
    GarbageCollector.collect("GC collection invoked by checkpointer.")
    staging_stream = self.stager._staging_stream
    staging_stream.wait_stream(torch.accelerator.current_stream())
    async_save_started_at = time.monotonic()
    result = self.dcp_save(states, checkpoint_id=checkpoint_id, async_mode=self.async_mode)
    self.staging_future = result.staging_completion   # 阶段 1：设备->Pinned 暂存 Future
    self.save_future = result.upload_completion       # 阶段 2：后台写存储 Future

self.save_future.add_done_callback(
    lambda _: sl.log_trace_scalar(
        {"train.checkpoint_write.native_dcp.execute.async_total.latency_ms": (time.monotonic() - async_save_started_at) * 1000}
    )
)
```

读懂这几行，就能把第 2 节的公式和真实工程代码逐一扣合：
1. **背压是如何真正发生卡顿的**：`dcp.async_save` 在传入异步 `DefaultStager`（[`staging.py#L133-L271`](https://github.com/pytorch/pytorch/blob/6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea/torch/distributed/checkpoint/staging.py#L133-L271)）时返回 `AsyncSaveResponse(staging_completion, upload_completion)`，而 TorchTitan `CheckpointManager._save` 在发起下一次保存前**必然先执行 `self.maybe_wait_for_saving()`**（调用 `self.save_future.result()`）。因此，只要 $k \cdot T_{\text{iter}} < W_{\text{persist}}$，下一次触发 `_save` 就会把训练线程硬生生挂死在 `upload_completion` 上——这就是我们公式里 $k_{\text{bp}}$ 的物理来源。
2. **现成的反馈信号在哪里**：TorchTitan 在 `L499-L508` 已经通过 `self.save_future.add_done_callback` 自动测量了 `async_total.latency_ms`，并在 `L509-L512` 记录了同步 `staging` 阻塞耗时（与 ByteCheckpoint `§5.3` 装饰器监控异曲同工）。自适应控制器只需订阅这两条时延流作为 $\hat{W}_{\text{persist}}(t)$ 与 $C_{\text{block}}$ 的在线输入即可。
3. **CPU 实测验证**：我们用本地 `PyTorch 2.15.0` 在 CPU 上实测了 `dcp.async_save` + `DefaultStager`（[`results.json`](evidence/runs/cpu/results.json) 中 `pytorch_cpu_probe`）：等待 `resp.staging_completion.result()` 返回后立即原地执行 `weight.add_(100.0)` 覆写训练张量，再等待 `resp.upload_completion.result()` 并用 `dcp.load` 读回，读回张量仍保持原始值 `[[1.0, 2.0], [3.0, 4.0]]`（`staging_isolation_verified: true`）。

### 4.2 为什么不能直接热改 `BaseCheckpointManager._should_save`？

查看 [`torchtitan/components/checkpointer/base.py#L593-L600`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/components/checkpointer/base.py#L593-L600)（本地归档 [`base.py-L555-L645.txt`](evidence/upstream/torchtitan/base.py-L555-L645.txt)）：

```python
def _should_save(self, curr_step: int, last_step: bool = False) -> bool:
    """Whether ``curr_step`` is a checkpointing step."""
    if self.load_only:
        return False
    if curr_step == 1 and self.enable_first_step_checkpoint:
        return True
    return last_step or curr_step % self.interval == 0
```

这里暗藏两个在静态配置下绝对不会暴露、但一旦改成自适应就会立刻炸掉的陷阱：
1. **取模相位跳变**：第 3.2 节已经用数字证明，`curr_step % self.interval == 0` 在热改 `interval` 时会造成过密双触发或超长空窗。正确做法是维护 `self.next_ckpt_step`，每次保存后计算 `next_ckpt_step = curr_step + applied_steps`。
2. **分布式集合通信死锁风险**：`dcp.async_save` 内部使用 `process_group` 做跨 rank 元数据规划与屏障同步（`ByteCheckpoint §5.2` 在 8,960 卡上用树形 gRPC 替代 NCCL 正是为了稳住这一步的协调面）。因此，**绝对不能让每个 rank 根据各自磁盘 I/O 延迟或本地时钟独立决定 `next_ckpt_step`**；必须由单一协调者（如全局 Rank 0 或 TorchFT 中的 `participating_rank() == 0`）汇总遥测并计算 `next_ckpt_step`，再经轻量控制面广播到同组所有 rank 保持严格步号一致。

### 4.3 TorchFT + TorchTitan 协同：局部 Quorum、Owner 写盘与 `step_committed` 时钟保护

当集群进一步切入**局部容错（Replica-Group Quorum）**架构时，动态容错如何与自适应 Checkpoint 和学习率时钟协同？查看 `meta-pytorch/torchft`（`85fbd2f1`）和 `torchtitan/experiments/torchft/`（`ef71112a`）：

1. **Lighthouse 仲裁与防脑裂**：在 [`src/lighthouse.rs#L141-L269`](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/src/lighthouse.rs#L141-L269)（本地归档 [`lighthouse.rs-L140-L269.txt`](evidence/upstream/torchft/lighthouse.rs-L140-L269.txt)）中，Rust Lighthouse 服务端通过 `heartbeat_timeout_ms`（默认 5,000 ms）筛选健康副本组，要求同时满足 `healthy_participants >= min_replicas` 且 `healthy_participants > healthy_replicas / 2`（防脑裂过半法则）；若全员健康则走 `Fast quorum` 立即放行，若有掉队者则等待最多 `join_timeout_ms`（默认 60,000 ms）再放行合法子集。
2. **单主写盘 + 每步每副本 Dataloader 快照**：在 [`torchtitan/experiments/torchft/checkpoint.py#L188-L255`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/checkpoint.py#L188-L255)（本地归档 [`torchft_checkpoint.py-L188-L271.txt`](evidence/upstream/torchtitan/torchft_checkpoint.py-L188-L271.txt)）中，`TorchFTCheckpointManager._save` 做了精巧的职责拆分：
   - **全量权重与优化器 Checkpoint**：仅当 `_is_checkpoint_owner()`（即 `ft_manager.participating_rank() == 0`）为真时才执行 `super()._save(curr_step, last_step)`。这样无论当前 Quorum 里剩下 32 组还是降容到 25 组，存储系统永远只承受 1 份全量持久化压力，不会因副本组数波动引发写风暴；但这也要求自适应控制器必须把**`participating_rank() == 0` 的存储 `persist_sec` 反馈作为全 Quorum 节拍依据**，且万一原 Rank 0 组掉线、新晋级 `participating_rank() == 0` 的副本组必须继承同一 `last_ckpt_step`／`next_ckpt_step`（保存在 `ft_manager` 同步状态或目录列表 `_find_load_step` 中）。
   - **每副本轻量 Dataloader 快照（`_ft_save`）**：**每步都异步写**各自 `ft-replicat-{id}` 下的 dataloader 进度，防止某副本掉线重启后重复训练同一批数据导致过拟合（这与 CheckFreq §4.3.1 可恢复迭代器的目标一致，但在多副本并行中必须按 `replica_id` 隔离）。
3. **`step_committed` 守住步数与学习率时钟（衔接第 07.07 节）**：查看 [`torchtitan/experiments/torchft/optimizer.py#L121-L191`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/optimizer.py#L121-L191) 与 [`trainer.py#L156-L180`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/trainer.py#L156-L180)：
   - 梯度同步遇错时，[`torchft/manager.py#L965-L1065`](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/torchft/manager.py#L965-L1065) 的 `should_commit()` 返回 `False` 投出否决票（`_step` 与 `_batches_committed` **不递增**）。
   - `TorchFTOptimizersContainer.step` 遇到 `not self.step_committed` 时直接返回而不更新权重；`TorchFTOptim.step` 仅在 `step_committed` 为真时调用 `self.lr_schedulers.step()`；`FaultTolerantTrainingEngine.optim_step` 同样仅在 `step_committed` 为真时递增 `self.num_completed_steps += 1`。若中途发生恢复，则直接从健康对等组内存拉取最新的训练步号、优化器状态与学习率调度器状态。这就保证了**动态容错的重试与局部掉线，永远不会让优化步计数、Checkpoint 步号和学习率时钟发生漂移**。

---

## 5. 工程上怎样选择与验证

### 5.1 30 天非平稳仿真对照：单靠自适应节拍为什么不够？

为了检验各项机制在真实长周期多变的环境下的表现，我们在 [`run_answers.py`](code/run_answers.py) 中构造了一个标准 30 天（720.0 h）、2,048 活跃节点（16,384 GPU、`MFU = 45%`、`C_block = 30 s`、`R_hot = 5 min`、`R_cold = 45 min`、`T_repair = 24 h`）的四阶段非平稳 Trace：

1. **阶段 1（0-240 h，10 天稳态）**：`MTBF = 3.0 h`，`persist = 45 s`；
2. **阶段 2a（240-288 h，2 天故障风暴 + 存储拥塞）**：`MTBF = 0.85 h`（$s_{\text{hw}} = 0.6$），`persist = 900 s`；
3. **阶段 2b（288-336 h，2 天净盘故障风暴）**：`MTBF = 0.85 h`（$s_{\text{hw}} = 0.5$），存储恢复为 `persist = 45 s`；
4. **阶段 3（336-720 h，16 天平稳恢复）**：`MTBF = 3.2 h`，`persist = 45 s`。

下表汇总了同源单条 Trace（`seed = 20261230`）与 16 组随机种子 30 天均值（全部数据源自 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)）：

| 协同策略 | 单 Trace 有效训练 (`useful`) / 回滚 / 恢复 / 背压 | 单 Trace 热备耗尽 / 改频次数 / 均占备机 | **16 组均值 ETTR** | **16 组均值净效率** | **16 组均值 Goodput** | **16 组均值背压** |
| --- | --- | --- | --- | --- | --- | --- |
| **1. 静态基线**（固定 262 步，S = 17） | 589.60 h / 36.40 h / 69.10 h / 2.14 h | 110 / 0 / 17.00 | 82.04% | 81.36% | 36.61% | 2.1964 h |
| **2. 仅自适应节拍**（S = 17 固定） | 590.21 h / 38.04 h / 69.10 h / **0.01 h** | 110 / 282 / 17.00 | 82.08% | 81.40% | 36.63% | **0.0080 h** |
| **3. 自适应节拍 + 动态热备**（预热 0.5 h） | 609.88 h / 48.44 h / **38.02 h** / **0.01 h** | **22** / 280 / 20.30 | **85.31%** | **84.47%** | **38.01%** | **0.0080 h** |
| **4. TorchFT 局部 Quorum + 自适应节拍**（32 组，min = 24，S = 17） | **693.62 h** / **0.26 h** / **0.00 h** / **0.01 h** | 110（单组）/ 303 / 17.00 | **96.34%** | **95.02%** | **42.76%** | **0.0079 h** |

仔细看表里的四条工程规律——每一条都和“直觉猜测”不一样：

1. **只靠自适应节拍，救不了大规模热备耗尽**：策略 2 把 30 天平均背压停顿砍掉了 **275×**（2.1964 h -> 0.0080 h），但 16 组均值 ETTR 几乎停在原地（82.04% -> 82.08%）。原因是整整 69.10 h 的停机时间来自热备耗尽后的 45 min 冷等待（110 次，含恢复期嵌套故障），这是算力／节点调度层面问题，调保存步频解决不了。
2. **注意表里那个“反直觉的回滚增加”**：策略 3 的单 Trace `rollback_hours`（48.44 h）比策略 1（36.40 h）反而高了 12.0 h！为什么？因为策略 1 在风暴期动辄死等 45 min 冷重启，很多故障落在了停机空等期外；策略 3 把恢复停机砍掉接近一半（69.10 h -> 38.02 h），多跑出了 20.3 h 的真实有效时间，同时在阶段 2a 存储 900 s 拥塞与阶段 2b `k_ovh = 200` 地板下不能无限制高频保存，于是承受了正常推进期间的回滚成本——**最终看总账，净效率仍净涨 +3.11 个百分点，且全月平均仅多占用 3.30 台热备（17.00 -> 20.30）**。
3. **动态热备池成立的前提是“可借用弹性池 + 合理预热提前期”**：如果所有备机都必须独占整整 30 天不释放，静态配 40 台会常驻扣税；只有把多出的 23 台备机平时放在低优先级评测／离线推理池，在 $\hat{\lambda}(t)$ 爬坡时以 ~30 min 提前期抢占回拉，才能以 3.30 台均摊税换回 3.11% 的万卡净效率。
4. **局部 Quorum 是降低爆炸半径的终极放大器**：策略 4 允许其余 31 个健康副本组在单组坏卡期间照常推进，把全局停机 `recovery_hours` 直接清零，即便单组级别同样遇到 110 次热备耗尽等待，全局均值 ETTR 依然高达 **96.34%**，Goodput 达 **42.76%**。但它也有明确边界：要求模型架构支持多 DP 副本组切分（如 HSDP／FSDP+DP），不能套用于单副本占满全集群的超大流水线，且需配套 `participating_rank() == 0` 的单主保存与跨组学习率／batch 同步语义。

### 5.2 上线核验清单与排障入口

在把自适应节拍与动态容错推上生产前，至少核对五项运行期指标与安全护栏：
1. **步号严格同步检查**：监控所有 rank 每次触发 `dcp.async_save` 时的 `curr_step` 与 `next_ckpt_step`，确认跨 rank 一致，杜绝 `step % interval == 0` 或本地壁钟各自触发导致的集合通信卡死。
2. **背压监控锚点**：记录 `maybe_wait_for_saving()` 的阻塞时长分布；若 P95 长期 `> 0`，说明 $\eta_w$ 过小或平滑衰减过快，未能跟上存储毛刺。
3. **非平稳估计追踪**：同时上报 `alpha`、`beta_hours` 与 `hw_risk_score`；确认在长达数小时无故障后 $\hat{\lambda}(t)$ 能随右删失暴露回落，不会锁死在高位。
4. **震荡计数器**：跟踪单位天数 `cadence_switches`；若一天切换超过数十次，优先调大 `min_dwell_steps` 或 `hysteresis_rel`，并检查安全地板旁路是否因瞬时存储抖动频繁触发。
5. **TorchFT 提交一致性**：在 Quorum 切分下持续核对各存活副本组的 `step_committed`、`num_completed_steps` 与 `step_lr` 一致性，确认单组恢复后能无缝接续同一学习率进度。

---

## 6. 代码练习

所有代码位于 [`code/`](code/README.md)，纯 Python 3.9+ 标准库实现，CPU 即可秒级跑完并验收。

### 练习一：建立非平稳风险估计与多约束自适应节拍控制器

请在 [`code/exercises.py`](code/exercises.py) 中实现以下四个函数，并在 `code/answers.py` 中对照参考实现与边界校验：

1. `weibull_hazard_rate(elapsed_hours, scale_alpha_hours, shape_beta)`：计算 Weibull 瞬时风险率 $h(t)$；正确处理 $t = 0$ 在 $\beta < 1$（抛 `ValueError`）、$\beta = 1$（返回 $1/\alpha$）和 $\beta > 1$（返回 `0.0`）处的边界行为。
2. `update_hazard_posterior(state, elapsed_hours, failures, hw_risk_score, cfg)`：实现带指数遗忘因子的 Gamma-Poisson 共轭更新与硬件前兆风险加成，保证无故障期间的右删失暴露 $\Delta t$ 能持续拉低过高风险估计。
3. `solve_daly_optimal_interval_hours(lambda_per_hour, block_hours)`：在 $(0, 1/\lambda)$ 区间内用牛顿-二分混合法求解 Daly 精确最优方程 $(1 - \lambda I)e^{\lambda(I + C)} = 1$（容差 `<= 1e-12`）。
4. `step_adaptive_cadence(state, lambda_per_hour, persist_sec, cfg, *, enforce_bp_floor=True)`：综合 `raw_daly_steps`、`ovh_floor_steps` 与 `bp_floor_steps`，实现**非对称安全旁路 + 驻留期 + 相对迟滞门控**，并输出单调计划点 `next_ckpt_step = max(curr_step + 1, last_ckpt_step + applied_steps)`；另实现 `detect_modulo_phase_jump` 对比热改取模周期与单调计划步的间隔跳变。

**验收方式**：运行 `test_answers.py` 中的 `test_weibull_hazard_shapes_and_validation`、`test_gamma_poisson_right_censoring_and_telemetry`、`test_daly_exact_equation_and_controller_gates` 与 `test_modulo_phase_jump_vs_monotonic` 全部通过。

<details>
<summary>详解与参考答案</summary>

1. **核心推导要点**：
   - Daly 方程令 $x = \lambda I \in (0, 1)$，等价于求 $f(x) = (1 - x)e^{x + \lambda C} - 1 = 0$ 的根，导数为 $f'(x) = -x e^{x + \lambda C} < 0$，函数在 $(0, 1)$ 上严格单调递减，牛顿步配合二分夹逼保证全局收敛且无数值下溢。
   - 当 `state.current_steps < min(cfg.max_steps, safety_floor)` 时直接走 `safety_floor_raise` 旁路，确保存储突然拥塞时不会被 `hysteresis_rel` 锁死在背压悬崖之下；只有向上或向下满足安全下界后，才校验 `dwell_elapsed >= min_dwell_steps` 与 `rel_delta >= hysteresis_rel`。
2. **完整参考实现**：见 [`code/answers.py`](code/answers.py) 与导出脚本 [`code/run_answers.py`](code/run_answers.py)。
3. **验证命令与实测结果**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     -m unittest discover -s wiki/12-cluster-reliability-and-scheduling/05-dynamic-fault-tolerance-and-adaptive-checkpoint-cadence/code -p "test_*.py" -v
   ```
   - 7 项测试在 Python 3.12（普通模式、`-O` 模式）与系统 Python 3.9 下全部 `OK`；[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json) 实测显示 Storm 下 `bp_floor=315`、`safety_floor_raise` 立即生效，`detect_modulo_phase_jump` 验证取模最小间隔跌至 20 步而单调调度稳定保持 `[60, 100]`。
4. **常见错误**：直接用已完成故障间的时间差做滑动平均（忽略右删失导致风暴后恢复太慢）；或把对称迟滞放在安全地板检查之前导致 278 < 315 长期卡死。

</details>

### 练习二：30 天非平稳 Trace 仿真与动态热备／TorchFT 局部 Quorum 协同评估

在 [`code/exercises.py`](code/exercises.py) 中实现以下三个函数，对比四种协同策略在 30 天故障风暴与存储拥塞下的墙钟账本：

1. `erlang_b_exhaustion(spares, offered_load)`：用无溢出递推计算热备耗尽概率 $B(S, a)$。
2. `select_dynamic_spares(offered_load, max_spares, target_exhaustion_prob)`：求解满足 $B(S, a) \le p_{\text{target}}$ 的最小备机数 $S^*$。
3. `simulate_nonstationary_policies(regimes, sim_cfg, est_cfg, cad_cfg)`：使用同一组 `SplitMix64` 确定性随机故障与维修流，模拟 `static_baseline`、`adaptive_cadence_only`、`adaptive_cadence_dynamic_spare`（含 0.5 h 备机预热提前期与快升慢降 `persist` 平滑）以及 `torchft_quorum_adaptive`（32 副本组、`min_replica_groups=24`、单组坏机热切加 1.5 min Peer 恢复），并输出精确守恒的五项墙钟拆解（`useful + ckpt_block + bp_stall + rollback + recovery == total_hours`）。

**验收方式**：运行 `test_erlang_b_and_dynamic_spares`、`test_nonstationary_simulation_conservation_and_ordering` 与 `test_run_answers_atomic_non_clobber` 全数通过，且 `adaptive_cadence_only` 背压停顿小于基线的 25%、动态热备净效率高于静态基线、TorchFT ETTR 高于全局基线。

<details>
<summary>详解与参考答案</summary>

1. **仿真会计恒等式与关键边界**：
   - 全局停机策略每次发生故障时，把自上次成功提交以来的 `uncommitted_compute` 与在途未落盘部分计入 `rollback_hours`；若故障发生在 `bp_stall` 或 `staging` 窗口内，也由 `_advance_global_blocking` 精准截断并计入嵌套恢复，保证五项墙钟之和严格等于 `total_hours`（单元测试要求误差 `< 1e-7`）。
   - TorchFT 局部 Quorum 在单组掉线期间，其余健康组不回滚长段计算（只丢当前未提交的 1 个投票步 `<= 3 s`），但有效算力容量按当前健康组比例 `healthy / G` 加权折算进 `avg_capacity_retention`。
2. **完整参考实现与执行记录**：
   - 完整实现见 [`code/answers.py`](code/answers.py) 与 [`code/run_answers.py`](code/run_answers.py)。
   - 单元测试日志：[`evidence/runs/unittest.txt`](evidence/runs/unittest.txt)、[`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)、[`evidence/runs/unittest-py39.txt`](evidence/runs/unittest-py39.txt)。
   - 静态与安全检查：`mypy --strict`（[`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)）、`ruff check`/`S`/`C90,PLR`/`format`（[`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)、[`ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)）全部零错误通过。
   - **需额外 GPU 实测验证的边界**：本仿真未在真实多机 GPU 集群执行物理链路注入，也未实测 `TORCHFT` 真实跨机 RDMA Peer 拉取在高并发 HSDP 下的显存峰值。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么不能直接用“过去 5 次故障的平均时间间隔”估计实时 MTBF，而要带入无故障存活时间？ | 只统计已发生故障的平均间隔忽略了**右删失存活样本**。当集群坏卡隔离完毕并连续稳定运行 8 小时时，零故障窗口本身也在不断证明当前失效率在下降；只看历史故障间隔会把估计值死锁在风暴期，造成长期不必要的过度保存和备机浪费。用带遗忘因子的 Gamma-Poisson 后验可以把每次 $\Delta t$ 的无故障暴露加进分母 $\beta$，实现故障期快升、稳定期自然回落。 |
| **实现分析** | 在 TorchTitan 源码里，如果直接在线修改 `BaseCheckpointManager.interval`，会触发哪两个具体事故？ | 第一，`_should_save` 用的是 `curr_step % self.interval == 0`（`base.py#L599`），热改 `interval` 会立刻引发取模相位跳变，刚存完 20 步又触发重存或跳过预期保存点；第二，`dcp.async_save` 内部带跨 rank 集合通信规划，若各 rank 各自用本地计时器或本地磁盘延迟估算周期，会造成一部分 rank 进入保存而另一部分跳过，直接死锁。必须由协调者统一计算并广播单调 `next_ckpt_step`。 |
| **方案选择** | 故障风暴期 $\hat{\lambda}(t)$ 升高时存储刚好也拥塞到 900 s，Daly 公式要求缩短周期，背压地板要求拉长周期，该听谁的？ | 当 `enqueue` 周期小于后台 `persist` 完成耗时，每次触发都会在 TorchTitan `maybe_wait_for_saving()`（`dcp.py#L426`）硬卡住训练线程，不仅无法靠高频保存降低风险（因为前一个仍未落盘时后一个也写不出去，甚至积压内存），还会白白吞掉全部重叠收益。因此多约束控制必须以不撞爆存储与内存的背压地板及开销上界为硬下界，并配合非对称安全旁路在拥塞突发时立即拉长周期；真正的降回滚要靠升级异步内存副本或降低重启爆炸半径。 |
| **排障验证** | 线上开启了动态节拍和 TorchFT 局部 Quorum 后，发现某个从故障恢复回来的副本组损失曲线突刺或震荡，如何排查？ | 首先检查该副本组恢复时的步号与学习率对齐：查看 `TorchFTOptim.step`（`optimizer.py#L187`）与 `FaultTolerantTrainingEngine.optim_step`（`trainer.py#L178`）是否严格按 `step_committed` 门控了 `lr_schedulers.step()` 与 `num_completed_steps`，避免被否决的步重复推进 LR；其次检查每副本 Dataloader 快照（`TorchFTCheckpointManager._ft_save`）是否开启，避免重启副本组重复消费同一段样本；最后对比 `participating_rank() == 0` 切换前后的 `next_ckpt_step` 与 `save_future` 耗时日志。 |

---

## 8. 适用范围与延伸

1. **简化假设与未验证边界**：
   - 本文离散事件仿真将故障流建模为分段非齐次泊松过程（分段内独立同分布）与独立指数维修，未建模机架断电／交换机故障引发的多节点**强关联并发雪崩**；
   - `PyTorch 2.15.0` CPU 探针实测验证了单机 `DefaultStager` + `dcp.async_save` 的两阶段张量隔离，但未在真实多机 GPU 集群执行物理断网与热备置换注入，TorchFT Peer 恢复耗时（1.5 min）与冷热替换耗时（5 min / 45 min）均沿用与第 12.03 节一致的参数化教学基准。
2. **常见误区汇总**：
   - 把“动态自适应调频”当成万灵药，忽略了当 $a(t) > S$ 时热备耗尽才是主导停机项；
   - 在安全地板和普通调频之间共用同一道对称迟滞，导致存储延迟缓慢爬升时周期被锁死在悬崖下沿；
   - 忽略学习率时钟与单调步号协调，在线改频导致取模跳变或跨 rank 死锁。
3. **延伸方向**：结合 [06.06 长上下文 CP/VMM 与异步落盘协同](../../06-training-memory-and-reliability/06-long-context-cp-allocator-and-async-checkpoint/README.md) 与 [13.04 并行存储 Checkpoint I/O](../../13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/README.md)，可进一步把宿主端 Pinned 内存水位与 Lustre/3FS OST 拥塞指标也接入本节的多约束控制回路。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
