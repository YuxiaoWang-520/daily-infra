---
title: "为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "10-post-training-and-rl-infra"
section: "04"
article_id: "10.04"
topics: [rlhf, grpo, long-tail, straggler, async-rl, staleness, off-policy, importance-sampling, verl]
prerequisites: ["04.04", "10.01", "10.02", "10.03"]
source_checked_at: "2026-12-02T16:53:20+08:00"
---

# 为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？

<!-- textbook-nav -->
> 所属章节：[第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）](../README.md) ｜ 本节编号：`10.04` ｜ 发布日期：`2026-12-02`
> 上一节：[训练到 Rollout 权重同步与重分片](../03-weight-sync-resharding-training-to-rollout/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> 在面向长思维链（Long-CoT）推理的在线 RL（PPO／GRPO）中，同步屏障架构让整座集群的步长受制于**单批中最长那几条拖尾（straggler）轨迹**：当 95% 的样本已生成完毕时，剩余 99% 的 Rollout 批槽位与全部训练 GPU 都在空转，理论气泡占比高达 $1 - \bar{L}/L_{\max}$。消除长尾气泡的三条主流工程路径——过采样截断、部分生成中断续写（Partial Rollout）与全异步解耦流水线——本质上是用**算力浪费／长度选择偏差**或**策略陈旧度（staleness）**换取 GPU 利用率；只有将系统层的有界陈旧度控制（$\eta$ 上限）与算法层的三策略解耦目标（Decoupled PPO）及截断重要性采样（TIS）配合，才能在显著提升吞吐的同时避免方差爆炸与“死裁剪（dead clipping）”崩塌。读完本节后，你能定量核算同步长尾气泡、排查 `verl` v1 异步流水线与 `rollout_corr_helper` 关键路径，并在不同硬件预算与任务长度分布下选定合理的异步与修正配置。

---

## 1. 从一个真实场景开始

在 [10.01 SFT／DPO 到在线 RL（PPO／GRPO）多角色架构](../01-sft-dpo-ppo-grpo-system-architecture/README.md)、[10.02 Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) 与 [10.03 训练到 Rollout 权重同步与重分片](../03-weight-sync-resharding-training-to-rollout/README.md) 中，我们已经打通了多角色显存编排与秒级权重同步。然而，当你真正启动一个数学竞赛或代码推理的 GRPO 在线训练任务时，往往会在监控面板上看到一种令人困惑的现象：

- 输入负载：每步抽取 `64` 道推理题（`batch_prompts = 64`），每题采样 $G = 8$ 条回答（共 `512` 条轨迹），单条最大生成长度设为 `16,000` tokens；
- 阶段耗时拆解：权重同步已被优化到数秒级，反向更新也只需约数十秒，但**每一步的 Rollout 阶段却吃掉 70%–85% 以上的端到端墙钟时间**；
- GPU 监控曲线：Rollout 启动后的前几十秒里推理 GPU 的 SM 与显存带宽利用率饱满，随后批内活跃请求数骤降；在最后漫长的几分钟里，整片推理集群只剩三四条还没输出 `EOS` 的超长思维链在慢吞吞解码，而训练侧全部 GPU（在共置模式下）或独立训练集群（在分离同步模式下）只能原地干等。

我们希望同时优化两个互相拉扯的目标：**系统吞吐（有效训练步数／单位 GPU 小时）**与**算法收敛稳定性（不因样本分布偏离或长度截断导致推理能力退化）**。由此引出本节唯一的主问题：

> **为什么在线 RL 经常大部分时间卡在少数长尾样本生成？工程上如何通过过采样、部分生成与异步流水线拆掉同步屏障，又该如何定量控制并修正随之而来的 off-policy 策略陈旧度？**

---

## 2. 先补齐必要基础

在搬出公式和框架源码之前，我们先用一个只有 **4 条轨迹**的极小例子把核心矛盾数清楚。

### 2.1 先数清一个 4 槽位小例子

假设一台推理节点提供 `4` 个并发解码槽位（slot），每过 1 个解码步（tick），每个活跃槽位为一条轨迹吐出 `1` 个 token。某一步的 Rollout 需要生成 4 条轨迹，它们的自然结束长度分别是：`100`、`100`、`100`、`1,600` tokens。

- 在第 `1` 到第 `100` 个 tick：4 个槽位全部满载，共吐出 $4 \times 100 = 400$ 个有效 token；
- 在第 `101` 到第 `1,600` 个 tick：前 3 条轨迹已经结束，**同步全局屏障（synchronous barrier）**规定“必须等本批全部轨迹写完、算完组内优势并完成本步权重更新后，才能发下一批题目”。于是这 `1,500` 个 tick 里只有 1 个槽位在工作，其余 3 个槽位空转；
- 算一笔账：整个 Rollout 阶段一共占用 $4 \times 1,600 = 6,400$ 个槽位-tick，但有效产出只有 $100 + 100 + 100 + 1,600 = 1,900$ 个 token。槽位利用率仅为 $1,900 / 6,400 = 29.69\%$，**空转气泡占比（bubble fraction）**高达 $1 - 29.69\% = 70.31\%$。

推广到任意批量为 $N$ 条轨迹、平均长度为 $\bar{L} = \frac{1}{N}\sum_{i=1}^N L_i$、最长拖尾长度为 $L_{\max} = \max_i L_i$ 且单批可一次装入并发槽位的同步 Rollout：

$$
\text{Rollout 槽位利用率} = \frac{\sum_{i=1}^N L_i}{N \cdot L_{\max}} = \frac{\bar{L}}{L_{\max}}, \qquad
\text{气泡占比} = 1 - \frac{\bar{L}}{L_{\max}}
$$

只要响应长度呈重尾分布（$\bar{L} \ll L_{\max}$），同步屏障就会把昂贵的 GPU 算力大量消耗在等待那条决定 $L_{\max}$ 的**拖尾样本（straggler）**上。

### 2.2 澄清两个初学者最容易误解的问题

看到这里，读者很自然会冒出两个疑问：

**疑问 1：我们在 [04.04 Continuous Batching 与请求调度](../../04-inference-serving/04-continuous-batching-scheduling/README.md) 学过连续批处理，为什么它救不了同步 RL？**
Continuous Batching 的威力前提是**队列里源源不断有新请求可以补位**。当某一步的同步 RL 只有固定 `512` 条轨迹，且批内所有短请求结束后系统禁止提前拉取下一步的题目（因为下一步必须用更新后的权重 $\theta_{t+1}$ 生成），调度器手里根本**没有新请求可补位**。此时即使推理引擎支持最先进的 Continuous Batching，也只能眼睁睁看着活跃批大小从 `512` 跌到 `4`。

**疑问 2：活跃批大小从 `512` 降到 `4` 后，KV Cache 读取量变小了，每步解码延迟不是会变快很多吗？气泡真有 $1 - \bar{L}/L_{\max}$ 那么夸张吗？**
这是非常关键的屋顶线（Roofline）直觉修正。在自回归解码阶段，每生成一个 token，GPU 至少要把整份模型权重 $M_{\text{weights}}$ 从 HBM 读入片上一次，同时读入当前活跃请求的 KV Cache $M_{\text{KV,active}}$，单步解码延迟近似满足：

$$
t_{\text{decode}}(B_{\text{act}}) \approx \frac{M_{\text{weights}} + M_{\text{KV,active}}(B_{\text{act}})}{\text{BW}_{\text{HBM}}}
$$

以 BF16 精度的 70B 模型为例，单份模型权重 $M_{\text{weights}} \approx 140\text{ GB}$ 是一个**固定地板**。当活跃批大小从 `512` 骤降到 `4` 时，虽然 $M_{\text{KV,active}}$ 显著缩小，每步解码延迟可能缩短 $1.5\times$–$2\times$，但**绝对不可能缩短 $128\times$**；而每步产出的 token 数却实打实地少了 $128\times$！因此，尾段单位时间的有效 token 吞吐仍会暴跌几十倍，气泡占比略小于理想常数步长模型给出的 $1 - \bar{L}/L_{\max}$，但依然占据整步耗时的大头。

### 2.3 拆掉屏障后的新概念：策略版本、陈旧度与三策略视角

一旦为了填满空位而允许“不等拖尾完成就提前启动下一步训练”或“用旧权重先生成后续题目”，就必然打破**同策略（on-policy）**前提，进入**异策略（off-policy）**区间。下面把后面反复用到的四个基础术语就地讲透：

1. **策略版本（policy version）与陈旧度（staleness）**：每完成一次参数更新，训练器将权重版本号加 1（记作 $v = 0, 1, 2, \dots$）。如果一条轨迹在权重版本 $v_{\text{behav}}$ 下开始采样，却在训练器推进到版本 $v_{\text{curr}}$ 时才被拿去算梯度，那么它的版本滞后量称为**陈旧度**：
   $$
   s = v_{\text{curr}} - v_{\text{behav}} \ge 0
   $$
   $s = 0$ 表示完全同步的同策略样本；$s > 0$ 表示陈旧的异策略样本。如果一条长轨迹中途被暂停并在更新后的权重上续写，它就会跨越多个版本区间 $[v_{\min}, v_{\max}]$，称为**混合策略轨迹（mixed-policy trajectory）**。
2. **三个不同的策略角色**：在现代异步 LLM RL 中，不能再笼统地只谈“新策略”和“旧策略”，必须拆成三个清晰的角色：
   - **行为策略 $\pi_{\text{behav}}$（在 `verl` 中记为 $\pi_{\text{rollout}}$）**：真正执行采样、吐出每个 token $a_t$ 并记录其采样对数概率 $\log \pi_{\text{rollout}}(a_t \mid s_t)$ 的推理引擎策略；
   - **近端锚点策略 $\pi_{\text{prox}}$（在 `verl` 中记为 $\pi_{\text{old}}$）**：训练器拿到这批样本准备更新前，用当前冻结的训练权重前向重算一次得到的稳定锚点，用来约束本轮 mini-batch 更新步幅（PPO 信任域）；
   - **当前在线策略 $\pi_\theta$**：在每个 mini-batch 梯度步中正在被反向传播更新的策略。
3. **重要性采样比率（importance ratio）**：由于样本实际来自 $\pi_{\text{behav}}$，而我们想估计 $\pi_{\text{prox}}$（或 $\pi_\theta$）下的期望梯度，需要乘以概率比值来校正分布测度：
   $$
   \rho_t = \frac{\pi_{\text{prox}}(a_t \mid s_t)}{\pi_{\text{behav}}(a_t \mid s_t)} = \exp\!\left(\log \pi_{\text{prox}}(a_t \mid s_t) - \log \pi_{\text{behav}}(a_t \mid s_t)\right)
   $$
4. **有效样本量（ESS）与 $\chi^2$ 散度**：衡量重要性采样权重是否健康的核心诊断量。设一批 $N$ 个有效 token 的权重为 $w_1, \dots, w_N$，归一化后均值 $\bar{w} = \frac{1}{N}\sum_i w_i$，则归一化有效样本量（Effective Sample Size，取值范围 $(0, 1]$，越接近 `1` 越健康）定义为：
   $$
   \text{ESS} = \frac{1}{\frac{1}{N}\sum_{i=1}^N (w_i / \bar{w})^2} = \frac{\left(\sum_{i=1}^N w_i\right)^2}{N \sum_{i=1}^N w_i^2}
   $$
   在理论上，未截断权重方差直接由卡方散度控制：$\operatorname{Var}_{\mu}(\rho) = \mathbb{E}_{\mu}[\rho^2] - 1 = \chi^2(\pi \| \mu)$。只要少数样本的 $\rho_i$ 暴涨到几十甚至上百，$\chi^2$ 便会急剧飙升，导致 ESS 塌缩到接近 `0`，梯度估计几乎全被一两条极端样本主导。

---

## 3. 用具体例子走一遍

现在回到开篇那个 `64` 道 CoT 推理题的真实尺度，亲手把每一笔账算清。

### 3.1 64 题 × 8 轨迹（512 条）的同步气泡手算

设本步有 `64` 个 prompt，每题 $G = 8$ 条回复，共 `512` 条轨迹，部署在具备 `512` 个并发解码槽位的 Rollout 池上。设 512 条轨迹的长度分布如下（按升序排列，可直接用 `code/answers.py` 中的 `build_canonical_64_prompt_groups()` 复算）：

| 长度档位 | 轨迹条数 | 占比 | 累计完成比例 | 本档总 tokens | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| `600` tokens | `160` | `31.25%` | `31.25%` | `96,000` | 简单一步直出题 |
| `1,000` tokens | `192` | `37.50%` | `68.75%` | `192,000` | 第 256／257 位均在此档，**中位数 = `1,000`** |
| `2,500` tokens | `136` | `26.56%` | `95.31%` | `340,000` | 第 487 位（p95）= **`2,500`** |
| `6,000` tokens | `20` | `3.91%` | `99.22%` | `120,000` | 中长推理链 |
| `16,000` tokens | `4` | `0.78%` | `100.00%` | `64,000` | **4 条拖尾长样本**（分布在不同 prompt 中） |
| **合计** | **`512`** | **`100.00%`** | — | **`812,000`** | **均值 $\bar{L} = 1,585.9375$，$L_{\max} = 16,000$** |

逐段追踪这 `16,000` 个解码 tick 的槽位占用情况：

1. **Tick `1`–`600`**：512 个槽位全满（利用率 `100%`）；
2. **Tick `601`–`1,000`**：`352 / 512` 个槽位活跃（利用率 `68.75%`）；
3. **Tick `1,001`–`2,500`**：`160 / 512` 个槽位活跃（利用率 `31.25%`）；到第 `2,500` 个 tick 时，**488 / 512 = `95.31%`** 的轨迹已经全部写完；
4. **Tick `2,501`–`6,000`（3,500 个 tick）**：只剩 `24 / 512` 个槽位在工作，`95.31%` 的槽位空转；
5. **Tick `6,001`–`16,000`（10,000 个 tick，占整段 Rollout 墙钟时间的 `62.50%`）**：只剩 **4 / 512 = `0.78%`** 的槽位在运行，**`99.22%` 的 Rollout 批槽位全部闲置**，而训练阶段（或训练 GPU 集群）被迫死等这最后 `13,500` 个 tick（占 Rollout 总时间的 `84.38%`）。

最终算得整步 Rollout 的精确利用率和浪费比例（理论估算，恒定单槽步速假设；实际因低 batch 解码略快而略有缓和，但量级不变）：

$$
\text{总分配槽位-tick} = 512 \times 16,000 = 8,192,000, \qquad
\text{利用率} = \frac{812,000}{8,192,000} = 9.912\%
$$

$$
\text{Rollout GPU 时间浪费（气泡占比）} = 1 - \frac{1,585.9375}{16,000} = 90.088\%
$$

如果按每条轨迹 `40 tok/s`（`25 ms/token`）估算墙钟时间：`16,000` 个 token 需要 `400 s`（6.67 分钟），其中 p95 之后的 `13,500` 个 token 耗掉 `337.5 s`，仅最后 4 条拖尾在 `6,000`–`16,000` 区间就独吞了 `250 s`；若本步训练 + 权重同步只需 `65 s`，那么 **4 条轨迹就把整个 RL 集群 53.8% 的墙钟时间白白拖死**。

### 3.2 三条工程破局路径的时序对比

为了打掉那片 `90%` 的空白气泡，业界演化出了三种递进的流水线设计。下图对比了同步屏障、共置部分生成（Partial Rollout）与全异步解耦流水线的执行时序（图源保存在 [figures/sync-vs-async-rl-timeline.mmd](figures/sync-vs-async-rl-timeline.mmd)）：

```mermaid
flowchart TD
    subgraph S1["模式 A：同步屏障（Sync Barrier，staleness = 0）"]
        A1["64 个 Prompt / 512 条轨迹并发解码"] --> A2["前 488 条（95.3%）在 2,500 tokens 内结束"]
        A2 --> A3["4 条 16,000-token 拖尾占据后 13,500 ticks（99.2% 槽位空转）"]
        A3 --> A4["全局屏障后整批训练（Train）与权重同步（Sync v0 -> v1）"]
    end

    subgraph S2["模式 B：共置部分生成（Partial Rollout，Kimi k1.5 / verl colocate_async）"]
        B1["预取 1.5x Prompt 池并发解码"] --> B2["凑满 64 组即触发 abort_replicas（保留长轨迹已生成前缀）"]
        B2 --> B3["sleep_replicas 释放显存 -> 训练更新 -> 同步权重（v0 -> v1）"]
        B3 --> B4["resume_generation_replicas：长轨迹携带前缀续写（形成混合策略轨迹）"]
    end

    subgraph S3["模式 C：有界陈旧度全异步解耦（Decoupled Async，AReaL / verl separate_async）"]
        C1["独立 Rollout GPU 池持续流式生成，打标 start_version / log_probs"] --> C2["TransferQueue / ReplayBuffer（按 max_off_policy_threshold 截流：wait 或 drop）"]
        C2 --> C3["独立 Trainer GPU 池并行训练：三策略解耦（pi_rollout / pi_old / pi_theta）"]
        C3 --> C4["截断 IS（TIS）修正 Drift 1，PPO Clip 控制 Drift 2，周期权重同步"]
        C4 -.->|"异步权重推送（更新 rollout_version）"| C1
    end

    S1 --> S2
    S2 --> S3
```

把三种缓解方案放到放大镜下逐一拆解，它们的收益与代价泾渭分明：

1. **方案一：过采样与动态截断（Oversampling & Dynamic Filtering）**
   - **做法**：需要 `64` 组已完成 prompt 时，一口气下发 `1.25×`–`1.5×`（例如 `80`–`96` 个 prompt）；一旦任意 `64` 组率先完成全部 $G=8$ 条回复，立即取消其余未完成请求并进入训练。
   - **收益**：保持 `staleness = 0`（纯同策略），实现简单，不需要改 PPO 损失函数。
   - **隐蔽代价（两个大坑）**：
     - **算力浪费**：在 GRPO 中，一个 prompt 组只要有 1 条拖尾没写完，哪怕同组另外 7 条已经写完，整组取消时这 7 条已完成轨迹加上第 8 条已解码前缀都会直接作废（练习一的 CPU 仿真中，`1.50×` 过采样会扔掉 **`42.4%`** 的已生成 token）；
     - **长度选择偏差（length selection bias）**：被取消的几乎全是需要长思维链的难题！如果训练器长期只消费“跑得快、写得短”的样本，模型会被隐式诱导成“少思考、早作答”，直接伤害难题推理上限（练习一中 `1.50×` 过采样使入选样本平均长度比真实总体骤降 **`22.2%`**）。这也是为什么单纯靠“早停取消”在 Long-CoT RL 中风险极高；DAPO 等动态过滤若要安全使用，通常按**组内奖励方差为零**（全对或全错、无优势信号）来淘汰，而不是单纯按“谁跑得慢”一刀切。

2. **方案二：部分生成与中断续写（Partial Rollout: Interrupt & Resume）**
   - **做法**（源自 *Kimi k1.5* Section 2.6.2 与 `verl` `colocate_async`）：在单步中预设预取池或输出 token 预算；凑满 `64` 组后**不丢弃**未完成的长轨迹，而是暂停它们并将 `prompt + 已生成前缀` 存入 Replay Buffer；待本步权重更新同步完毕（$v_t \to v_{t+1}$）后，在下一步把这些半成品原样送回推理引擎，基于新权重 $\pi_{\theta_{t+1}}$ 续写剩余部分。
   - **收益**：彻底消除取消浪费（`wasted_token_fraction = 0%`），也不再系统性抛弃长难题（长轨迹只是晚 1–2 步交卷），且在共置 GPU 架构上就能落地。
   - **代价**：
     - 生成出**混合策略轨迹**（前半段由 $\pi_{\theta_t}$ 采样，后半段由 $\pi_{\theta_{t+1}}$ 甚至 $\pi_{\theta_{t+k}}$ 采样），必须在生成时逐 token 保留当时的行为对数概率 $\log \pi_{\text{rollout}}$；
     - 共置模式下训练前需要 `sleep_replicas()` 释放 KV Cache，下一步续写时需要对已生成前缀做一次额外 Prefill（好在 Prefill 计算密度远高于 Decode，单 token 开销通常仅为 Decode 的约 `5%` 左右）；
     - 如果不对最大跨越步数加封顶，极少数 16k 拖尾可能跨越 5–7 个版本，带来失控的陈旧度。

3. **方案三：有界陈旧度全异步解耦流水线（Fully Async Decoupled Pipeline with Bounded Staleness）**
   - **做法**（源自 *AReaL* `arXiv:2505.24298` 与 `verl` `separate_async`）：将 Rollout 与 Trainer 拆到独立 GPU 池并发运行（延续 [10.02](../02-colocated-vs-disaggregated-offloading/README.md) 的分离部署）。Rollout worker 持续流式生成并在每条轨迹上打标策略版本 `start_version` 与采样 `log_probs`；Replay Buffer 攒够一批即喂给 Trainer 并行训练，Trainer 仅在周期末通过高速通信（见 [10.03](../03-weight-sync-resharding-training-to-rollout/README.md)）把新权重推送给 Rollout。
   - **核心旋钮——最大陈旧度上限 $\eta$（`max_staleness`）**：若允许拖尾轨迹跨越最多 $\eta$ 步，同时稳态下每步训练＋正常主体生成耗时为 $T_{\text{step,steady}}$，则完全消化一条长达 $L_{\max}$ 的拖尾大致需要：
     $$
     \eta_{\text{needed}} \approx \left\lceil \frac{L_{\max} - L_{\text{body}}}{T_{\text{step,steady}}} \right\rceil
     $$
     $\eta$ 太小（如 `0` 或 `1`）时，无丢弃阻塞模式（`wait`）仍会在拖尾处停机等待；$\eta$ 太大时，缓冲区里堆积过旧的样本会让 off-policy 偏移失控。因此异步流水线必须与下文的重要性采样修正协同设计。

---

## 4. 从原理走到当前代码

### 4.1 数学原理：Off-Policy 漂移、死裁剪崩塌与三策略解耦

#### 1. 为什么直接把陈旧样本塞进标准 PPO 会崩塌？

在标准（耦合）PPO 中，只有一个旧策略 $\pi_{\text{old}} = \pi_{\text{behav}}$，比率 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{behav}}(a_t \mid s_t)}$ 同时承担两份工作：**（1）修正采样分布偏移**，以及**（2）约束单步梯度更新幅度**。其代理目标为：

$$
\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}_{(s_t, a_t) \sim \pi_{\text{behav}}} \left[ \min\!\left(r_t(\theta) A_t,\; \operatorname{clip}\!\left(r_t(\theta), 1 - \epsilon, 1 + \epsilon\right) A_t\right) \right]
$$

当陈旧度 $s \ge 1$ 时，这会出现一个极其反直觉的灾难——**零梯度死裁剪（dead clipping collapse）**：

- 在刚拿到一批陈旧样本、**连第一步 mini-batch 梯度都还没迈出去时**，因为 $\pi_\theta$ 已经比 $\pi_{\text{behav}}$ 前进了 $s$ 步，那些在过去几步里被反复强化的正向推理 token（$A_t > 0$），其比率 $r_t$ 早就超过了 $1 + \epsilon$（例如 `1.2`）；而被抑制的负向 token（$A_t < 0$），其比率早已跌破 $1 - \epsilon$（`0.8`）；
- 一旦 $(A_t > 0 \text{ 且 } r_t > 1+\epsilon)$ 或 $(A_t < 0 \text{ 且 } r_t < 1-\epsilon)$，代理目标落在常数裁剪平台上，**对 $\theta$ 的梯度精确为 `0`**！
- 结果就是：越是高杠杆、携带核心学习信号的 token，越容易被耦合 PPO 直接一刀切死（在练习二的仿真中，只要陈旧度 $s = 1$，耦合 PPO 的裁剪率就从 `2.8%` 暴涨至 `30.5%`，直接丢失约 `91.9%` 的真实梯度幅值）。

#### 2. 为什么不裁剪的纯重要性采样（Unclipped IS）也会爆炸？

那如果干脆去掉裁剪，用无偏的 off-policy REINFORCE（$\hat{g}_{\text{IS}} = \frac{1}{N}\sum_i \frac{\pi_\theta}{\pi_{\text{behav}}} A_i \nabla \log \pi_\theta$）呢？

数学上它的期望虽然精确无偏（$\mathbb{E}_{\pi_{\text{behav}}}[\hat{g}_{\text{IS}}] = g^*$），但重要性权重 $\rho = \pi_\theta / \pi_{\text{behav}}$ 的方差与卡方散度 $\chi^2(\pi_\theta \| \pi_{\text{behav}}) = \mathbb{E}_{\pi_{\text{behav}}}[\rho^2] - 1$ 绑定。在语言模型呈长尾 Zipf 分布的词表上，只要经过几步更新把某个原先低概率（$p \sim 10^{-4}$）的推理 token 提升 $10\times$，单点权重平方就会放大 $100\times$，导致有效样本量 ESS 骤降、单步梯度剧烈震荡。

#### 3. IMPALA 截断重要性采样（TIS）与 AReaL／`verl` 三策略解耦 PPO

解决这对矛盾的两块基石来自两篇经典与前沿论文的汇合：

- **基石一：截断重要性采样（IMPALA V-trace，Espeholt et al., ICML 2018, Section 4, `arXiv:1802.01561`）**
  在分布式 Actor-Learner 架构中，IMPALA 提出给重要性权重加上一个截断上界 $\bar{\rho}$（如 `1.0`–`2.0`）：
  $$
  \tilde{\rho}_t = \min\!\left(\bar{\rho},\; \frac{\pi(a_t \mid s_t)}{\mu(a_t \mid s_t)}\right)
  $$
  当 $\bar{\rho} = \infty$ 时估计无偏但方差可能发散；当 $\bar{\rho}$ 有限时，方差被严格封顶，代价是估计的收敛不动点向行为策略 $\mu$ 产生可控偏差。IMPALA 论文证明了用极小的可控偏差换取有界方差，是异步分布式 RL 可扩展到大规模集群的根本前提。

- **基石二：三策略解耦 PPO（Hilton et al., 2021 `arXiv:2110.00641`；AReaL, Fu et al., 2025 Section 5.2 `arXiv:2505.24298`；`verl` `docs/algo/rollout_corr_math.md`）**
  既然“修正旧数据分布偏移（Drift 1）”和“限制当前步更新幅度（Drift 2）”是两件不同的事，就用冻结的近端策略 $\pi_{\text{prox}}$（即 `verl` 中的 $\pi_{\text{old}}$）把它们彻底拆开：
  $$
  \mathcal{L}_{\text{Decoupled-TIS}}(\theta) = -\mathbb{E}_{(s_t, a_t) \sim \pi_{\text{rollout}}} \left[ \underbrace{\operatorname{sg}\!\left(\min\!\left(C_{\text{IS}},\, \frac{\pi_{\text{old}}(a_t \mid s_t)}{\pi_{\text{rollout}}(a_t \mid s_t)}\right)\right)}_{\text{Drift 1：截断 IS 权重 } w_t \text{（不回传梯度）}} \cdot \underbrace{\min\!\left(r_t(\theta) A_t,\; \operatorname{clip}\!\left(r_t(\theta), 1 - \epsilon, 1 + \epsilon\right) A_t\right)}_{\text{Drift 2：近端 PPO 信任域，} r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}} \right]
  $$
  其中 $\operatorname{sg}(\cdot)$ 表示停止梯度（stop-gradient / `.detach()`），因为 $w_t$ 改变的是期望测度而不是优化目标本身。观察这个公式的妙处：
  1. 在第一个 mini-batch 开始时，$\pi_\theta = \pi_{\text{old}}$，故 $r_t(\theta) \equiv 1$，**彻底消灭了陈旧样本引发的零梯度死裁剪**；
  2. 后续 mini-batch 更新时，PPO 裁剪继续温和地保护 $\pi_\theta$ 不偏离 $\pi_{\text{old}}$ 过远；
  3. 行为策略 $\pi_{\text{rollout}}$ 与锚点 $\pi_{\text{old}}$ 之间的历史偏移则由截断权重 $w_t$ 独立修正，既控制了方差，又清晰暴露了“为什么陈旧度上限 $\eta$ 仍不能设太大”——当 $s$ 过大时，$w_t$ 频繁撞上 $C_{\text{IS}}$，截断偏差会持续累积。

#### 4. 即使 `staleness = 0`，为什么仍然需要 Rollout 修正？

`verl` 官方数学文档与 Liu, Li et al. (2025) 揭示了一个在生产线上极易踩坑的事实：**就算采用完全同步的 `staleness = 0`，推理引擎与训练引擎对同一份权重算出的对数概率也不相等**（vLLM／SGLang 的 FP8／BF16 GEMM、PagedAttention 归约顺序、MoE Top-K 路由边界 vs FSDP／Megatron 的 BF16／FP32 实现）。

更致命的是粒度选择：如果单 token 对数概率噪声仅为 $\sigma = 0.03$（满足 $\log \rho_t \sim \mathcal{N}(-\frac{1}{2}\sigma^2, \sigma^2)$ 使 $\mathbb{E}[\rho_t] = 1$）：
- 在 **token 级**，单个权重方差约为 $e^{\sigma^2} - 1 \approx 0.0009$，ESS 保持在 `0.999`；
- 但在 **sequence 级**（把一条 $L$ 个 token 的比率连乘：$\rho_{\text{seq}} = \exp(\sum_{t=1}^L \log \rho_t)$），对数和的方差线性放大 $L$ 倍至 $L \sigma^2$，于是序列级 $\chi^2$ 散度按指数级膨胀为 $e^{L\sigma^2} - 1$！当 $L = 1,000$ 时，$L\sigma^2 = 0.9$，ESS 跌破 `0.40`；当 $L = 4,000$ 时，$L\sigma^2 = 3.6$，ESS 崩塌到约 `0.12`！这也是为什么在 Long-CoT 场景中，`verl` 提供 token 级 TIS 作为默认防线，并配套 KL 拒绝采样（RS）过滤离群极端样本。

---

### 4.2 `verl` 源码逐层追踪

以下源码分析全部基于本地已核验的 `volcengine/verl` 官方仓库 `origin/main` 分支（开发版 `0.10.0.dev`，固定 commit [`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`](https://github.com/volcengine/verl/commit/60340a1e25d2069f6ab47cbc46ea1bce79cbee66)，拉取时间 `2026-12-02T15:27:22+08:00`；注：这是 `origin/main` 的最新研发代码，v1 异步训练器配置与行为不同于早期稳定版默认路径，实际线上部署需以对应 release tag 为准）。所有逐行证据已节选归档在 `evidence/upstream/verl/` 目录。

#### 问题 1：Partial Rollout 被打断后，怎样让多轮 AgentLoop 毫无感知地续写并保住 token 预算与版本账本？

先看共置异步训练器 [`PPOTrainerColocateAsync`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_colocate_async.py#L19-L50)（归档：[trainer_colocate_async.py-partial-rollout.txt](evidence/upstream/verl/trainer_colocate_async.py-partial-rollout.txt)）：当 `ReplayBuffer` 采满一批样本进入 `on_sample_end()` 时，训练器直接调用 `self.checkpoint_manager.abort_replicas()` 中断所有在途请求，再调用 `sleep_replicas()` 释放权重和 KV Cache 给训练；等本步训练结束进入 `on_step_end()` 后，再唤醒推理副本完成权重同步并执行 `resume_generation_replicas()`。

真正把“中断—续写”封装得对上层 `AgentLoop` 完全透明的核心实现在 [`FullyAsyncLLMServerClient.generate()`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/llm_server.py#L172-L370)（归档：[llm_server.py-partial-rollout-resume.txt](evidence/upstream/verl/llm_server.py-partial-rollout-resume.txt)）：

```python
# verl/workers/rollout/llm_server.py (L290-L368, 节选)
while True:
    # 1. 把历史已生成的 final_output.token_ids 拼回 prompt_ids，以新权重继续生成
    output = await super().generate(
        request_id=request_id,
        prompt_ids=prompt_ids + final_output.token_ids,
        sampling_params=sampling_params,
        ...
    )
    # 2. 逐段拼接 token_ids、行为 log_probs（以及 MoE 场景的 routed_experts）
    final_output.token_ids.extend(output.token_ids)
    if output.log_probs is not None:
        final_output.log_probs.extend(output.log_probs)
    ...
    # 追踪单条轨迹跨越的起始／结束模型权重版本
    global_steps = output.extra_fields.get("global_steps", None)
    if min_global_steps is None:
        min_global_steps = global_steps
    max_global_steps = global_steps

    # 3. 扣减累计 max_tokens 预算，避免每次续写都重新给满 response_length
    if original_max_tokens is not None:
        sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
        if len(final_output.token_ids) >= original_max_tokens:
            final_output.stop_reason = "length"
            break

    # 4. 仅当因权重同步／切换被 abort 且开启 partial_rollout 时才重试续写
    if output.stop_reason not in ("aborted", "abort") or not should_retry:
        break
    await asyncio.sleep(1)
```

这里有三个极易写错的工程细节值得拍案叫绝：
1. **累计 `max_tokens` 锁定（L265–L275、L348–L352）**：如果不显式固定初始总预算，续写时服务端把 `prompt + 已生成前缀` 当成新 prompt，就会把已生成 token 算进 prompt 额度而不是 response 额度，导致每次续写又允许重新吐满一整段 `response_length`；
2. **MoE 路由对齐（L309–L315）**：续写时模型权重版本已变，只拼接新增 token 对应的 `routed_experts[-len(output.token_ids):]`，保留前段在旧版本下的真实路由，保证后续训练重放一致；
3. **版本跨度审计（L342–L345、L365–L368）**：忠实记录 `min_global_steps` 与 `max_global_steps`，随后由 [`AgentLoopWorkerTQ._agent_loop_postprocess()`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/agent_loop_tq.py#L210-L225)（归档：[agent_loop_tq.py-version-tags.txt](evidence/upstream/verl/agent_loop_tq.py-version-tags.txt)）连同 prompt 来源步 `global_steps` 一起写入 `TransferQueue` 的元数据标签（tag）中。

#### 问题 2：异步缓冲区怎样同时管住 GRPO 组完整性、DAPO 零方差过滤与有界陈旧度？

答案在 [`ReplayBuffer` 与 `ReplayBufferAsync`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/replay_buffer.py#L517-L630)（归档：[replay_buffer.py-async-staleness.txt](evidence/upstream/verl/replay_buffer.py-async-staleness.txt)、[replay_buffer.py-dapo-and-selection.txt](evidence/upstream/verl/replay_buffer.py-dapo-and-selection.txt)）：

- **GRPO 组级状态机**：`TransferQueue` 为每个 prompt 单独存一条 `{uid}` 元数据，状态在 `pending → running → finished / failure` 之间流转；只有当同一 prompt 的全部 `n` 个并发协程（由 `AgentLoopWorkerTQ._run_prompt` 的 `_settle_session_tasks` 等待）都落地后，该组才进入可采样终态。
- **DAPO 零方差过滤（L264–L318）**：若配置了 `filter_groups_metric`（如 `"reward"`），对所有同组轨迹奖励标准差 `np.std(values) == 0.0`（全对或全错、GRPO 组内优势恒为 0）的已完成组自动淘汰并触发 `refill_fn` 补采。
- **按最旧优先出队（L386–L395）**：`_select_prompt_uids()` 按 `prompt_global_steps` 升序挑选最早进入系统的样本组，防止老样本在队列里无限饥饿。
- **两种显式陈旧度控制策略**（默认配置见 [`ppo_trainer.yaml`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/config/ppo_trainer.yaml#L331-L350)，`max_off_policy_threshold: 8`、`max_off_policy_strategy: drop`）：
  1. **`drop` 策略（L523–L532、L617–L628）**：在每次轮询时检查所有已完成组，凡跨越版本数 `global_steps - prompt_global_steps + 1 > max_off_policy_threshold` 的样本组一律淘汰（同时记录 `off_policy/evicted_samples` 与陈旧度均值／最大值），并立即调用 `refill_fn(len(evicted_uids))` 补充等量新题；
  2. **`wait` 策略（无丢弃／dropless，L544–L559）**：
     ```python
     # verl/trainer/ppo/v1/replay_buffer.py (L551-L559)
     if self.max_off_policy_threshold is not None and self.max_off_policy_strategy == "wait":
         for key in self.pending_keys[partition_id] | self.running_keys[partition_id]:
             prompt_global_steps = self.prompt_global_steps[partition_id][key]
             if (global_steps - prompt_global_steps + 1) >= self.max_off_policy_threshold:
                 return False
     return len(sampleable_keys) >= batch_size
     ```
     只要仍有任意在途（`pending` 或 `running`）的长尾 prompt 触及阈值上限，训练器就主动暂停采样等它写完并优先入选本步训练——**用可控的短暂等待换取零样本丢弃与零长度选择偏差**！

#### 问题 3：全异步分离训练器如何落地 Decoupled PPO 的稳定 $\pi_{\text{old}}$，并在训练器饿死时动态借调 GPU？

看 [`PPOTrainerSeparateAsync`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_separate_async.py#L202-L230)（归档：[trainer_separate_async.py-decoupled-old-log-prob.txt](evidence/upstream/verl/trainer_separate_async.py-decoupled-old-log-prob.txt) 与 [trainer_separate_async.py-switch-and-sync.txt](evidence/upstream/verl/trainer_separate_async.py-switch-and-sync.txt)）：

1. **跨 mini-batch 冻结近端锚点 $\pi_{\text{old}}$（L202–L229）**：在 `separate_async` 模式下，一个全局步被切分为 `parameter_sync_step`（默认 `4`）个本地触发更新步，满足 `train_batch_size == parameter_sync_step * ppo_mini_batch_size`（L60）。为了保证这 4 个陆续从 Replay Buffer 抽出来的 mini-batch 共享同一份稳定的近端锚点 $\pi_{\text{old}}$，`_compute_old_log_prob()` 在 `local_trigger_step == 0` 时调用 `save_model_to_cpu(0)` 快照初始权重；到 `local_trigger_step >= 1` 时，先把当前已更新权重暂存到 CPU，临时恢复快照 `0` 算出该 mini-batch 的 `old_log_probs`，再恢复当前权重继续更新。这一步把理论上的三策略解耦 $\pi_{\text{rollout}} \to \pi_{\text{old}} \to \pi_\theta$ 严丝合缝地落到了分布式显存调度上（当开启 `bypass_mode=True` 时则直接复用 `rollout_log_probs` 作为 `old_log_probs`，省去一次前向但退回两策略）。
2. **训练器闲置时的自适应混合切换（`hybrid_rollout.enable_switch`，L357–L415）**：如果 Rollout 生产速度偶发跟不上 Trainer 导致训练 GPU 饿死，开启该开关后（默认 `False`），训练器会在 `on_step_end()` 估算剩余缺口 `remaining` 的等待收益 `benefit` 与来回切换开销 `effective_switch_cost`（取最近 `switch_cost_window_size = 3` 次滑窗均值），仅当 `benefit > effective_switch_cost` 时才把训练 GPU 临时切到 Rollout 模式加入全局负载均衡器帮忙解码，待可采样样本数达标后再切回训练。

#### 问题 4：`rollout_corr_helper.py` 具体怎样算出 TIS／IcePop 权重并乘进 PPO 损失？

在 [`compute_rollout_correction_weights()`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/rollout_corr_helper.py#L531-L665)（归档：[rollout_corr_helper.py-tis-icepop.txt](evidence/upstream/verl/rollout_corr_helper.py-tis-icepop.txt)、[rollout_corr_helper.py-is-metrics.txt](evidence/upstream/verl/rollout_corr_helper.py-is-metrics.txt)）中：

1. **对数空间安全指数**：先将 `log_ratio = old_log_prob - rollout_log_prob` 钳位到 `[-SAFETY_BOUND, +SAFETY_BOUND]`（`SAFETY_BOUND = 20.0`，防止 `exp()` 上溢或下溢）；支持 `rollout_is="token"`（低方差、有偏）与 `rollout_is="sequence"`（连乘求和、无偏但长序列高方差）；
2. **两种权重约束形态（L607–L616）**：
   - 当 `rollout_is_threshold` 为单个浮点数（默认 `2.0`）时，执行 **TIS（Truncated Importance Sampling）**：`raw_rollout_is_weights.clamp(max=rollout_is_threshold_upper)`；
   - 当 `rollout_is_threshold` 为 `"lower_upper"` 字符串（如 `"0.5_2.0"`）时，执行 **IcePop**：落在区间 `[lower, upper]` 之外的 token 权重直接置 `0`；
3. **强制截断梯度（L638）**：执行 `rollout_is_weights = rollout_is_weights.detach()`，严格遵循测度变换不回传梯度的数学前提；
4. **配套拒绝采样与全套诊断指标**：`compute_rollout_rejection_mask()` 支持按 `token_k{1,2,3}`、`seq_sum_k*`、`seq_mean_k*`、`seq_max_k*` 对极端离群样本硬掩码；同时计算 `rollout_is_eff_sample_size`（ESS，L782–L784）、`chi2_token` 与 `chi2_seq`（L1044–L1055）及 `log_ppl_diff`／`ppl_ratio`；
5. **注入策略损失**：最终在 [`core_algos.py`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L1368-L1369)（归档：[core_algos.py-ppo-rollout-is.txt](evidence/upstream/verl/core_algos.py-ppo-rollout-is.txt)）中，将 `pg_losses = pg_losses * rollout_is_weights` 直接乘在（基于 `log_prob - old_log_prob` 算出的）双裁剪 PPO 逐 token 损失矩阵上。

#### 论文与工程实现的关键差异汇总

| 维度 | 原始论文设定 | `verl` `origin/main`（`60340a1e`）实现 | 工程影响 |
| --- | --- | --- | --- |
| 陈旧度控制 | AReaL 通过全局吞吐调控与 $\eta$ 约束版本差 | `ReplayBufferAsync` 提供 `drop`（超阈丢弃补采）与 `wait`（阻塞等最旧在途完成）双模式，默认 `max_off_policy_threshold=8`、`drop` | `drop` 吞吐最高但可能引入长尾样本丢弃偏差；`wait` 零丢弃但长尾极端时仍会短暂等待 |
| Partial Rollout 触发 | Kimi k1.5 Section 2.6.2 按单次迭代固定 token 预算截断并放回 Replay Buffer | `colocate_async` 在凑满 `batch_prompts` 组时统一 `abort_replicas()`，由 `FullyAsyncLLMServerClient` 在下步拼接续写 | 按“批完成数”而非“单轨迹固定 token 预算”切分，步长更紧贴主体分布，但混合策略跨度随负载波动 |
| 截断重要性采样 | IMPALA V-trace 在多步 TD 中同时截断 $\rho_t$ 与迹系数 $c_t$ | GRPO／LLM 场景无多步 Critic 迹，直接对 $\pi_{\text{old}}/\pi_{\text{rollout}}$ 实施 token／seq 级 TIS 或 IcePop，并叠加 KL 拒绝采样（RS） | 同时覆盖 $s>0$ 异步滞后与 $s=0$ 推理—训练数值失配两种偏移 |

---

## 5. 工程上怎样选择与验证

### 5.1 五种调度形态的工程权衡总表

| 方案 | 硬件部署 | 核心收益来源 | 主要代价与风险 | 适用条件 | 失效信号 |
| --- | --- | --- | --- | --- | --- |
| 同步屏障（`sync`） | 共置或分离 | 实现最简单、`staleness = 0`、零长度偏差 | 长尾气泡高达 $1 - \bar{L}/L_{\max}$ | 输出长度集中（$L_{\max}/\bar{L} < 2$），如短对话 RLHF | Rollout 占步时 $> 70\%$ 且后半程活跃 batch 骤降 |
| 过采样早停（Oversample + Cancel） | 共置 | 保持 `staleness = 0`，快速切掉极端拖尾 | 丢弃大量已生成 token（`25%–45%`），**严重偏向短回答** | 仅适合配合奖励零方差过滤（如 DAPO）或离线数据筛选，**不建议单靠早停截长尾** | 入选样本平均长度持续下滑、难题验证准确率停滞或倒退 |
| 共置部分生成（`colocate_async`） | 共置 | 零丢弃浪费、无需拆分训练／推理卡池、保留长尾难题 | 产生混合策略轨迹、唤醒需少量前缀重算 Prefill、无上限时极端样本跨多步 | 中小规模集群（例如 8–64 卡）希望不开分离池就压掉长尾气泡 | `max_global_steps - min_global_steps` 失控飙升 |
| 全异步解耦 + `wait`（无丢弃） | 分离（可选混合借调） | Rollout 与训练重叠、零长度选择偏差、严格满足 $s \le \eta$ | 需合理划分 Rollout／Trainer 卡比；$\eta$ 过小仍会被极长拖尾阻塞 | 中大规模 Long-CoT 推理 RL，对长推理链质量敏感 | Trainer 周期性 `sample_wait` 飙升（说明 $\eta$ 偏小或 Rollout 卡数不足） |
| 全异步解耦 + `drop`（超阈丢弃） | 分离 | 吞吐上限最高，彻底免疫单条“僵尸长尾”卡死流水线 | 丢弃超阈长尾（浪费部分算力并引入轻度短长度偏差） | 超大规模集群且存在重复复读／环境超时等病态长尾，须搭配合理较大的 $\eta$ 与重复检测 | `off_policy/evicted_samples` 占比 $> 10\%$ 或被淘汰样本显著长于平均长度 |

### 5.2 性能口径边界与排障观测清单

为了不把不同层级的数字混为一谈，本节明确区分三类证据口径：

1. **理论估算**：如 3.1 节恒定单槽步速下的 `90.09%` 气泡占比与 $\eta_{\text{needed}} \approx \lceil (L_{\max} - L_{\text{body}})/T_{\text{step,steady}} \rceil$，用于建立量级直觉；
2. **本节 CPU 离散事件与蒙特卡洛教学实验**（详见第 6 节及 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：在固定重尾分布与校准词表模型上对比各策略的相对趋势、偏差—方差权衡与守恒不变量，**不直接等同于真实 GPU 端到端秒数**（因未建模动态 batch 下的 HBM 带宽曲线与 NVLink／RDMA 拥塞）；
3. **公开论文集群实测**：*AReaL*（`arXiv:2505.24298`）报告在数学与代码推理基准上相比同卡数高度优化的同步基线取得最高 `2.57×–2.77×` 训练加速。该加速比强依赖于具体的任务长度偏度（$L_{\max}/\bar{L}$）、Rollout／Trainer 卡数配比以及权重同步带宽，迁移到自有集群前必须重新实测。

线上排障时，建议把以下四组指标放在同一块监控看板上联动诊断：

1. **长尾与气泡指标**：单步 `p50 / p95 / max response_len`、Rollout 阶段时间占比、`separate_async/switch/wait_samples`（判断训练器是否被 Rollout 饿死）；
2. **陈旧度与淘汰指标**：消费批次的 `staleness` 分布（`mean / max`）、`training/off_policy/evicted_samples` 与被淘汰样本的平均长度（检查 `drop` 是否悄悄切掉了长难题）；
3. **分布漂移与权重健康度**：`rollout_corr/rollout_is_eff_sample_size`（ESS 若持续低于 `0.5` 说明陈旧度或引擎失配已过重）、`rollout_corr/chi2_token`、`rollout_corr/chi2_seq`、`rollout_corr/log_ppl_diff`；
4. **优化器死裁剪指标**：`actor/pg_clipfrac`（在 Decoupled 模式下若仍异常高，说明单个 mini-batch 学习率或 `ppo_epochs` 过大；若在 Bypass／耦合模式下随异步度升高而飙升，则说明必须切回 Decoupled 三策略模式）。

---

## 6. 代码练习

两道练习均仅依赖 Python 标准库，在普通 CPU 环境数秒内即可完成全部实验与测试。起始接口定义在 [code/exercises.py](code/exercises.py)，请勿提前翻看参考答案再读题。

### 练习一：长尾 Rollout 气泡与四种缓解策略模拟器

**目标**：构建一个可复现的 GRPO 重尾长尾负载生成器与离散事件流水线模拟器，定量对比同步屏障、过采样取消、共置部分生成与全异步有界陈旧度流水线（`max_staleness ∈ {0, 1, 2, 4}` 及 `wait` vs `drop`）在 GPU 槽位利用率、步吞吐、算力浪费、长度选择偏差与陈旧度分布上的权衡。

**输入、输出与约束**：
- 在 [code/exercises.py](code/exercises.py) 中实现以下 6 个函数（保持严格类型标注，可通过 `mypy --strict` 且仅用标准库）：
  1. `build_heavy_tail_prompt_groups(num_prompts, group_size=8, seed=42, straggler_prob=0.015, max_length=16000)`：生成组内相关的对数正态主体 + Pareto 拖尾（上限 `max_length`）的 prompt 长度分组；
  2. `analyze_canonical_sync_step(prompt_groups)`：计算中位数、p95、均值、最大值、总 token、槽位利用率 $\bar{L}/L_{\max}$、气泡占比 $1 - \bar{L}/L_{\max}$ 以及 p95 之后的尾段 tick 占比；
  3. `simulate_sync_barrier(prompt_groups, config)`：模拟同步屏障（每步等最后 1 条轨迹完成，再串行执行 `train_ticks + sync_ticks`）；
  4. `simulate_oversample_cancel(prompt_groups, config, oversample_factor=1.5)`：每步派发 $\lceil B \cdot \text{oversample\_factor} \rceil$ 组，凑满 $B$ 个完整组即立刻取消未完成组，**必须精确统计被取消组已消耗的 token 浪费率与入选样本长度偏差比 `mean_completed / population_mean`**；
  5. `simulate_partial_rollout(prompt_groups, config, prefetch_factor=1.5, resume_prefill_ratio=0.05)`：模拟共置中断续写（保留已生成前缀，不丢弃 token，在下一步续写时对已生成前缀计入 `ceil(generated * resume_prefill_ratio)` 的重算 Prefill 开销，并统计混合策略比例与陈旧度分布）；
  6. `simulate_async_bounded_staleness(prompt_groups, config, max_staleness, strategy="wait", prefetch_factor=2.0)`：模拟独立 Rollout 池与 Trainer 池并发运行，支持无丢弃阻塞（`wait`）与超阈淘汰补采（`drop`），严格保证所有消费样本满足 `staleness <= max_staleness`。
- **验收条件**：
  - 对非法参数（非正批量、负陈旧度、未知策略名等）显式抛出 `ValueError`（不能依赖 `assert`，须在 `python3 -O` 下同样通过）；
  - 64 题标准例子精确复现 `mean = 1585.9375`、`gpu_waste_fraction = 1 - 1585.9375 / 16000`；
  - `oversample_cancel(1.5x)` 提速明显但 `wasted_token_fraction > 0.15` 且 `length_bias_ratio < 0.92`；
  - `async_bounded_staleness` 在任意 `max_staleness ∈ {0, 1, 2, 4}` 与 `wait / drop` 策略下均严格满足 `staleness_max <= max_staleness`，且 `wait` 模式下 `dropped_groups == 0`。

<details>
<summary>详解与参考答案</summary>

#### 解题思路与关键实现

完整实现归档在 [code/answers.py](code/answers.py)（含单元测试 [code/test_answers.py](code/test_answers.py) 与导出脚本 [code/run_answers.py](code/run_answers.py)）。工程实现中最容易踩坑的三个要点如下：

1. **用最小堆做事件跳转，而非逐 tick 轮询**：20 步同步仿真长达 `310,799` 个 tick，若逐 tick 扫描 512 个槽位效率低下；用 `heapq` 维护活跃槽位 `(finish_tick, start_tick, group_id, traj_idx)`，每次直接跳到下一个轨迹结束或训练完成事件，20 步完整仿真只需数毫秒。
2. **GRPO 组级取消浪费统计**：在 `simulate_oversample_cancel` 中，即使某组已完成 7 条轨迹、只剩第 8 条在跑，只要整组未满 $G = 8$ 条就被截断，这 7 条已完成轨迹加上第 8 条已推进的 `now - start_tick` 个 token 全部计入 `wasted_tokens`。
3. **`wait` 模式的累计鸽巢容量不变量（常见暗坑）**：这是我们在实现自测与独立代码审查中捕获的一个经典分布式队列问题。一方面，若在训练期间不加约束地继续用旧权重往缓冲区补题，缓冲区可能堆积超过 $(s+1)B$ 组旧版本样本；另一方面，即便限制了单版本准入上限，当较新版本的短样本率先写完并与旧版本拖尾共存时，若允许新样本在当前步抢占批次名额，仍可能导致剩余旧版本组数超过未来剩余步数的总容量。参考答案在 `_AsyncPipelineSimulator` 中同时落地了两道防线：① 仅在轨迹**实际进入解码槽位并推进 token** 后才打标 `start_version`（消除排队期造成的伪陈旧度与伪混合策略）；② 在 `_allowed_pool_size()` 限制准入规模的基础上，由 `_satisfies_wait_pigeonhole()` 对每个活跃／就绪版本 $u$ 逐一验证累计剩余容量 `remaining_after <= max(0, u + max_staleness - trainer_version) * batch_prompts`，从而在任意 `prefetch_factor` 与槽位配比下均严格保证 `staleness <= max_staleness` 且零丢弃。

#### 运行命令与本地 CPU 实测结果

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```

以下数据直接来自本地原生 CPU 实测归档 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)（环境：`Python 3.12.16`、`macOS-27.0-arm64`、纯标准库；工作负载：`2,048` 题 × `8` 轨迹，中位数 `954` tokens、p95 `2,602` tokens、均值 `1,212.40` tokens、最大值 `16,000` tokens；仿真参数：`batch_prompts=64`、`rollout_slots=512`、`train_ticks=1000`、`sync_ticks=150`、`num_steps=20`）：

| 策略 | 总耗时（ticks） | 相对同步加速比 | 吞吐（steps／10k ticks） | Rollout 槽位利用率 | 浪费 token 占比 | 长度偏差比（入选／总体） | 陈旧度均值／最大值 | 混合策略比例 | 淘汰组数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sync_barrier` | `310,799` | `1.00×` | `0.64` | `8.4%` | `0.0%` | `0.998` | `0.00 / 0` | `0.0%` | `0` |
| `oversample_cancel_1.25x` | `89,447` | `3.47×` | `2.24` | `30.8%` | `27.4%` | `0.845` | `0.00 / 0` | `0.0%` | `320` |
| `oversample_cancel_1.50x` | `76,139` | `4.08×` | `2.63` | `35.5%` | `42.4%` | `0.778` | `0.00 / 0` | `0.0%` | `640` |
| `partial_rollout_1.50x` | `74,788` | `4.16×` | `2.67` | `45.6%` | `0.0%` | `0.973` | `0.45 / 7` | `27.9%` | `0` |
| `async_wait_s0` | `310,799` | `1.00×` | `0.64` | `7.8%` | `0.0%` | `0.998` | `0.00 / 0` | `0.0%` | `0` |
| `async_wait_s1` | `160,684` | `1.93×` | `1.24` | `15.1%` | `0.0%` | `0.998` | `0.95 / 1` | `20.5%` | `0` |
| `async_wait_s2` | `151,951` | `2.05×` | `1.32` | `15.9%` | `0.0%` | `0.998` | `1.85 / 2` | `86.7%` | `0` |
| `async_wait_s4` | `74,923` | `4.15×` | `2.67` | `31.7%` | `0.0%` | `0.979` | `2.26 / 4` | `85.9%` | `0` |
| `async_drop_s2` | `44,790` | `6.94×` | `4.47` | `48.0%` | `19.6%` | `0.886` | `1.31 / 2` | `82.3%` | `162` |

#### 结果解读、边界条件与常见错误

- **为什么 `async_wait_s1` 与 `async_wait_s2` 提速有限，而 `async_wait_s4` 一下翻倍？** 因为单步稳态处理只需约 `2,500–3,000` ticks，面对 `16,000` ticks 的拖尾，只容忍 `1–2` 步滞后仍会撞上 `wait` 屏障；放宽到 `s = 4` 后，拖尾可以在后台跨越 4 步完成，总耗时从 `151,951` 骤降至 `74,923`（`4.15×` 加速），且保持零丢弃、`length_bias_ratio = 0.979`。
- **`async_drop_s2` vs `async_wait_s2` 的直观教训**：在相同的 `max_staleness = 2` 上限下，改用 `drop` 让总耗时进一步砍到 `44,790`（`6.94×` 加速），但代价是淘汰了 `162` 组超阈长尾、浪费 `19.6%` 生成 token，且引入 `11.4%` 的短长度偏差（`0.886`）——这正是 `verl` 同时保留 `drop` 与 `wait` 两种策略的根本原因。
- **边界条件**：所有数值均为离散事件 CPU 仿真结果；真实 GPU 上还需叠加动态 batch 解码延迟变化、权重广播通信抖动及不同 Rollout／Trainer 卡数切分比。

</details>

---

### 练习二：Off-Policy 陈旧度与截断重要性采样（TIS／Decoupled PPO／IcePop）估计器

**目标**：建立一个具备**精确闭式真值梯度**的离散词表策略漂移模型，在陈旧度 $s \in \{0, 1, 2, 4, 8\}$ 下定量比较（a）未截断 IS、（b）耦合 PPO 裁剪、（c）三策略解耦 + 截断 IS（TIS）与（d）三策略解耦 + 双边区间过滤（IcePop）的偏差、标准差、MSE、有效样本量（ESS）与裁剪率；再单独验证 `staleness = 0` 时微小的推理—训练对数概率噪声在长序列上如何摧毁 sequence 级 IS。

**输入、输出与约束**：
- 在 [code/exercises.py](code/exercises.py) 中实现以下 2 个函数：
  1. `evaluate_staleness_estimators(staleness, config=None)`（其中 `config: StalenessEvalConfig | None` 默认配置 `kl_per_step=0.05`、`precision_kl=0.001`、`minibatch_kl=0.002`、`clip_eps=0.2`、`tis_cap=2.0`、`icepop_bounds=(0.5, 2.0)`、`vocab_size=64`、`batch_tokens=256`、`num_trials=400`、`seed=1004`）：
     - 构造 Zipf 长尾分布的基线策略 $\pi_{\text{behav}} = \operatorname{softmax}(z^{(0)})$；
     - 用精确二分搜索先沿独立正交方向施加 `precision_kl`（模拟 $s=0$ 数值失配），再沿策略更新方向 $u$ 施加 `staleness * kl_per_step` 得到近端锚点 $\pi_{\text{prox}}$，最后再推进 `minibatch_kl` 得到当前策略 $\pi_\theta$；若 `target_kl` 超出 softmax 饱和可达上界须抛出 `ValueError`；
     - 精确计算闭式真值方向梯度 $g^* = \sum_v \pi_\theta(v) A(v)\bigl(u_v - \mathbb{E}_{\pi_\theta}[u]\bigr)$ 与精确卡方散度 $\chi^2(\pi_\theta \| \pi_{\text{behav}})$；
     - 从 $\pi_{\text{behav}}$ 重复采样 `num_trials` 批（每批 `batch_tokens` 个 token），计算四种估计器的 `bias`、`std`、`mse`、归一化 `ESS`（`unclipped_is_ess` 基于全偏移权重 $\pi_\theta/\pi_{\text{behav}}$，`decoupled_tis_ess` 基于 Drift 1 截断权重 $\min(\bar{\rho}, \pi_{\text{prox}}/\pi_{\text{behav}})$）以及 `clipfrac / oob_ratio`（对数比率须施加 `±20.0` 安全钳位）。
  2. `simulate_sequence_vs_token_is(seq_length, per_token_logprob_std=0.03, tis_cap=2.0, num_sequences=512, seed=2026)`：
     - 模拟每 token 对数概率误差 $\log \rho_t \sim \mathcal{N}(-\frac{1}{2}\sigma^2, \sigma^2)$（满足 $\mathbb{E}[\rho_t] = 1$），使用非负中心化样本卡方估计量 $\frac{1}{N}\sum_i (w_i - 1)^2$，比较 `seq_length ∈ {128, 512, 1000, 4000}` 下 token 级与 sequence 级的 ESS、$\chi^2$ 及超阈值比例。
- **验收条件**：
  - 单轴校准下 `realized_kl_behav_to_prox` 与目标 KL 误差 $< 10^{-5}$；
  - 随 `staleness` 增大，`chi2_divergence` 与 `unclipped_is_std` 严格单调递增，`unclipped_is_ess` 严格单调递减，而 `unclipped_is_bias` 保持在 0 附近；
  - 在 $s \ge 1$ 时，耦合 PPO 的 `clipfrac > 25%`，而三策略解耦 TIS 的 `clipfrac < 5%`、`std` 显著低于未截断 IS、`MSE` 显著低于耦合 PPO；
  - 在 `seq_length = 4000` 时，`token_is_ess > 0.99` 而 `seq_is_ess < 0.25`。

<details>
<summary>详解与参考答案</summary>

#### 数学推导与完整实现

对参数化类别策略 $\pi_\theta(v) = \operatorname{softmax}(z + \alpha u)_v$，其得分函数（score function）具有精确解析形式：

$$
\frac{\partial \log \pi_\theta(v)}{\partial \alpha} = u_v - \sum_{k=0}^{V-1} \pi_\theta(k) u_k = u_v - \mathbb{E}_{\pi_\theta}[u]
$$

因此当前策略 $\pi_\theta$ 下的真实方向策略梯度可直接由解析求和算出：$g^* = \sum_{v=0}^{V-1} \pi_\theta(v) A(v)\bigl(u_v - \mathbb{E}_{\pi_\theta}[u]\bigr)$。当样本 $v_i \sim \pi_{\text{behav}}$ 时，四种梯度估计器分别按如下规则累加（完整代码见 [code/answers.py](code/answers.py)）：

1. **未截断 IS**：$r_i = \pi_\theta(v_i)/\pi_{\text{behav}}(v_i)$，累加 $r_i A(v_i) \nabla \log \pi_\theta(v_i)$；
2. **耦合 PPO**：若 $(A_i > 0 \land r_i > 1+\epsilon)$ 或 $(A_i < 0 \land r_i < 1-\epsilon)$ 则梯度置 `0`（计入 `coupled_ppo_clipfrac`），否则累加 $r_i A_i \nabla \log \pi_\theta$；
3. **三策略解耦 + TIS**：Drift 1 权重 $\tilde{w}_i = \min(\bar{\rho}, \pi_{\text{prox}}/\pi_{\text{behav}})$（无梯度），Drift 2 裁剪仅检查 $r_i^{\text{prox}} = \pi_\theta / \pi_{\text{prox}}$ 是否越出 $[1-\epsilon, 1+\epsilon]$，未裁剪时累加 $\tilde{w}_i r_i^{\text{prox}} A_i \nabla \log \pi_\theta$；
4. **三策略解耦 + IcePop**：若原始 Drift 1 权重 $\pi_{\text{prox}}/\pi_{\text{behav}} \notin [C_{\text{low}}, C_{\text{high}}]$ 则整项置 `0`（计入 `oob_ratio`），否则同上。

#### 本地 CPU 实测结果

来自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 的实测汇总：

**表 2A：陈旧度 $s \in \{0, 1, 2, 4, 8\}$ 下四种估计器对比（`kl_per_step=0.05`、`precision_kl=0.001`、`minibatch_kl=0.002`、`tis_cap=2.0`、`400 × 256` tokens）**

| 陈旧度 $s$ | 实际 KL ($\pi_{\text{behav}}\to\pi_{\text{prox}}$) | $\chi^2$ 散度 | 真值 $g^*$ | 未截断 IS（偏差 / std / ESS） | 耦合 PPO（偏差 / std / 裁剪率） | 解耦 TIS（偏差 / std / ESS / 裁剪率） | 解耦 IcePop（偏差 / std / 丢弃率） |
| ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `0` | `0.001` | `0.005` | `0.4349` | `+0.0070` / `0.0705` / `0.995` | `-0.0984` / `0.0476` / `2.8%` | `-0.1192` / `0.0424` / `0.998` / `2.9%` | `-0.1192` / `0.0424` / `0.0%` |
| `1` | `0.048` | `0.198` | `0.6669` | `-0.0045` / `0.1462` / `0.838` | `-0.6126` / `0.0132` / **`30.5%`** | `-0.1625` / `0.0747` / `0.933` / **`0.6%`** | `-0.3008` / `0.0329` / `3.2%` |
| `2` | `0.098` | `0.412` | `0.7759` | `+0.0067` / `0.1887` / `0.720` | `-0.7115` / `0.0106` / **`34.0%`** | `-0.1968` / `0.0813` / `0.906` / **`0.1%`** | `-0.4058` / `0.0320` / `5.3%` |
| `4` | `0.197` | `0.921` | `0.9280` | `+0.0228` / `0.2514` / `0.535` | `-0.8459` / `0.0092` / **`36.6%`** | `-0.3199` / `0.0794` / `0.869` / **`0.0%`** | `-0.5563` / `0.0268` / `11.4%` |
| `8` | `0.397` | `2.215` | `1.1150` | `-0.0371` / `0.3441` / `0.336` | `-0.9869` / `0.0114` / **`37.8%`** | `-0.5253` / `0.0698` / `0.817` / **`0.0%`** | `-0.8849` / `0.0191` / `29.0%` |

**表 2B：`staleness = 0` 下推理—训练数值失配（$\sigma_{\log p} = 0.03$）的 token 级 vs sequence 级对比（中心化非负 $\chi^2 = \frac{1}{N}\sum(w_i - 1)^2$）**

| 序列长度 $L$ | Token 级 ESS（原始／TIS） | Token 级 $\chi^2$ | Sequence 级 ESS（原始／TIS） | Sequence 级 $\chi^2$ | 序列权重超上界（$> 2.0$）比例 |
| ---: | --- | ---: | --- | ---: | ---: |
| `128` | `0.9991` / `0.9991` | `0.0009` | `0.9040` / `0.9056` | `0.101` | `0.8%` |
| `512` | `0.9991` / `0.9991` | `0.0009` | `0.5585` / `0.7425` | `0.801` | `9.4%` |
| `1,000` | `0.9991` / `0.9991` | `0.0009` | **`0.3809`** / `0.6556` | `1.678` | `12.1%` |
| `4,000` | `0.9991` / `0.9991` | `0.0009` | **`0.1190`** / `0.3495` | `4.671` | `8.2%` |

#### 关键观察与验证边界

1. **直观看到偏差—方差三角**：未截断 IS 几乎无偏，但到 $s = 8$ 时标准差暴涨 `4.9×`（方差暴涨 `24×`）、ESS 跌至 `0.336`；耦合 PPO 在 $s = 1$ 就因为死裁剪丢掉超过 `90%` 的真实梯度；解耦 TIS 把 $s = 8$ 的标准差压低了 `4.9×` 且几乎零死裁剪，但它的截断偏差也从 `-0.16` 扩大到 `-0.53`——**这就定量解释了为什么不能光靠 TIS 无限放开陈旧度，必须在系统层设上限 $\eta$（例如 `1–4` 步）**！
2. **为什么表 2B 中 `L = 4,000` 的超上界比例（`8.2%`）反而略低于 `L = 1,000`（`12.1%`）？** 这是一个很经典的对数正态分布（LogNormal）陷阱：因为均值固定为 `1` 时对数均值为 $-\frac{1}{2}L\sigma^2$，随着 $L$ 增大，绝大多数序列的连乘权重其实**指数塌缩到接近 `0`**（中位数为 $e^{-0.5 L\sigma^2} = e^{-1.8} \approx 0.165$），只有极少数右尾序列飙到几十倍把 $\chi^2$ 拉爆到 `4.67`、把 ESS 拖垮到 `0.119`！
3. **额外硬件验证需求**：本实验验证了单步类别分布上的梯度估计统计特性，尚未覆盖真实多层 Transformer 在数百步连续梯度更新后的长期动力学、熵坍塌或奖励黑客效应，后者须在真实 GPU RL 训练闭环中用验证集准确率与熵曲线检验。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么同样用了 vLLM 的 Continuous Batching，在线服务吞吐很高，但同步 RL 的 Rollout 还是出现 80% 以上的长尾气泡？ | 连续批处理的前提是有源源不断的新请求补位。同步 RL 在全局屏障前禁止提前拉取下一步的题目（否则新题会用旧权重生成变成 off-policy），导致短样本结束后槽位无任务可填；同时解码阶段受 HBM 权重读取地板约束，批大小从 512 降到 4 时单步延迟远不能缩小 128 倍，因此有效 token 吞吐在尾段骤降。 |
| 实现分析 | 在 `verl` v1 的 `separate_async` 与 `colocate_async` 中，一条被中途打断再续写的长轨迹怎么防止总长度超限，又怎么防止它变得太陈旧？ | 第一，`FullyAsyncLLMServerClient.generate()` 在循环前锁定初始累计 `max_tokens`（默认取配置 `response_length`），每次 `aborted` 后把 `prompt_ids + final_output.token_ids` 拼接送入并逐轮扣减剩余 `max_tokens`，同时拼接各段真实 `log_probs` 与 MoE `routed_experts`；第二，`AgentLoopWorkerTQ` 将 `global_steps`、`min_global_steps`、`max_global_steps` 写入 `TransferQueue` 标签；第三，`ReplayBufferAsync` 按 `max_off_policy_threshold` 对超阈组执行 `drop`（淘汰补采）或 `wait`（阻塞等最旧在途完成）。 |
| 方案选择 | 给你一个 64 卡集群训 32B Long-CoT 推理模型（p50=1k、max=16k），你会选过采样取消、共置 Partial Rollout，还是全异步分离？如果选全异步，`wait` 和 `drop` 怎么选？ | 排除单纯过采样早停，因为它会系统性砍掉长难题引入严重短长度偏差；如果不想拆池且权重同步较快，可先用 `colocate_async`（Partial Rollout）压掉气泡并加陈旧度上限；若追求最高吞吐且 Rollout 占比持续 $> 75\%$，选 `separate_async`（如 48 卡 Rollout + 16 卡 Trainer，或启用 `hybrid_rollout.enable_switch` 防训练器饿死）。在策略上，优先 `wait`（配合重复检测剔除死循环复读）以保证难题零长度偏差；只有在存在不可控长尾／工具超时时才切 `drop`，并把 `max_off_policy_threshold` 设到 $\ge \lceil (L_{\max}-L_{\text{body}})/T_{\text{step,steady}} \rceil$ 以把淘汰率压到 `< 5%`。 |
| 排障验证 | 线上把同步 GRPO 切成全异步（`max_staleness=4`）后，吞吐翻了 3 倍，但第 50 步开始奖励停滞、甚至模型输出乱码，你按什么顺序排查？ | 四步定位：① 先查 `actor/pg_clipfrac` 与是否误开 `bypass_mode=True`——如果未解耦 $\pi_{\text{old}}$ 与 $\pi_{\text{rollout}}$，死裁剪会扼杀梯度，应启用 Decoupled 三策略模式；② 查 `rollout_corr/rollout_is_eff_sample_size`（ESS）和 `chi2_token / chi2_seq`——若 `s=0` 回退测试仍有高 `log_ppl_diff`，先排查推理—训练引擎精度失配（FP8／BF16、温度／top-p 参数对齐、MoE 路由）；③ 查是否误用了 `rollout_is="sequence"`（长序列连乘必炸方差），改为 `token` 级 TIS（如 `threshold=2.0`）并叠加 KL 拒绝采样；④ 查消费批次实际 `staleness` 分布与 `off_policy/evicted_samples` 长度均值，若 `s=4` 下截断偏差过大则收紧 `max_off_policy_threshold` 至 `1–2` 或缩小单步学习率／KL 步幅。 |

---

## 8. 适用范围与延伸

- **本节的教学简化**：
  1. 练习一的离散事件模拟器将单槽解码速度近似为常数（每 tick 1 token），未展开 HBM 带宽随活跃 batch size 变化的非线性曲线与多节点网络拥塞；
  2. 练习二采用单步 Zipf 类别策略（$V = 64$）验证各估计器的单步偏差—方差与 ESS 特性，未模拟多轮优化中的奖励塑形、价值函数漂移或熵坍塌动力学；
  3. 实际生产中的多轮工具调用（Agentic RL，如代码沙箱执行、搜索 API 延迟）还会叠加 CPU／IO 外部环境长尾，除了 LLM 生成级异步外，还需要工具沙箱并发池与超时熔断机制配合。
- **常见误区速查**：
  - 误区一：“只要开了异步并加上 TIS，陈旧度 $\eta$ 设多大都无所谓。”——错。练习二已定量证明，$s$ 越大，截断权重撞上 $C_{\text{IS}}$ 的比例越高，截断偏差持续增长；TIS 解决的是**有界陈旧度内的方差稳定**，而不是免除陈旧度上限。
  - 误区二：“同步 RL（`staleness = 0`）就绝对是严格 on-policy，不需要记录 `rollout_log_probs`。”——错。推理引擎与训练引擎的数值实现差异本身就会引入 off-policy 漂移，在长思维链和 FP8 Rollout 下同样可能引发训练崩塌。
  - 误区三：“为了防止单条长尾拖慢进度，直接过采样 2×、先完成一半就取消另一半最省事。”——错。这会同时付出高额废算力与严重的短长度选择偏差，悄悄阉割模型的深度推理能力。
- **后续延伸问题**：在打通多角色架构（`10.01`）、共置 vs 分离编排（`10.02`）、权重同步（`10.03`）与异步长尾流水线（`10.04`）之后，后训练系统的下一个工程前沿是 **Agentic 多轮工具环境编排、Prefix Cache 跨步复用，以及 FP8 Rollout 下的推理—训练一致性保障**。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
