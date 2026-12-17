---
title: "投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "09"
article_id: "04.09"
topics: [speculative-decoding, rejection-sampling, lossless, acceptance-rate, draft-model, eagle, mtp, vllm]
prerequisites: ["02.01", "04.01", "04.04"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# 投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.09` ｜ 发布日期：`2026-12-02`
> 上一节：[Prefill／Decode 分离部署与 KV 传输](../08-prefill-decode-disaggregation/README.md) ｜ 下一节：[多分支树状投机解码与异步 Agentic 调度](../10-tree-speculative-and-agentic-scheduling/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在小批量 Decode 阶段，GPU 读取一次完整目标模型权重只能产出 1 个 token，算力单元严重闲置；投机解码先用极轻量的草稿源串行“猜”出 $\gamma$ 个候选 token，再让目标模型在**单次并行前向**中同时校验 $\gamma + 1$ 个位置，用近似不变的访存耗时换取单步推进 $1 \sim \gamma + 1$ 个 token，并通过**修正拒绝采样（残差分布重采样）**在数学上严格保证输出分布与纯目标模型完全一致。但它并非“免费加速”：一旦并发批量 $B$ 增大、总校验 token 数 $B(\gamma + 1)$ 越过硬件 Roofline 计算拐点，校验成本会线性放大，投机解码反而会显著降低吞吐。读完本节后，你能从零推导分布无损性、定位错误重采样偏差、读懂 vLLM V1 的拒绝采样与 KV 回滚代码，并用 Roofline 模型计算出特定业务下该开多大前瞻步数或何时关闭投机解码。

---

## 1. 从一个真实场景开始

假设你在维护一个面向开发者的代码补全与对话服务，线上单卡部署着一个 14B 参数的 BF16 稠密模型（权重共 28 GB）。在非高峰时段或低延迟 VIP 队列里，单张 GPU 上经常只有 $B = 1 \sim 8$ 个并发请求正在 Decode。

即使你已经开启了 KV Cache、PagedAttention 与 Continuous Batching，单请求的生成速度依然卡在大约 **91 token/s**（每 token 延迟 ITL 约 **10.9 ms**）。你打开 GPU 性能监控，发现一个非常刺眼的反差：

- 显存带宽（HBM Bandwidth）几乎打满；
- Tensor Core 算力利用率却只有不到 **1%**——算力单元绝大多数时间都在干等权重从 HBM 搬进片上缓存。

在 [04.04 Continuous Batching 与请求调度](../04-continuous-batching-scheduling/README.md) 中，常规解法是攒更大的并发批量 $B$，让多条请求分摊同一遍权重读取。可如果业务场景本身并发就低，或者单请求必须满足极严苛的 ITL SLO（例如实时代码补全、语音交互、长推理链 Agent），你不能为了等凑批而把用户晾在队列里。

这就引出了本节唯一的主问题：

> **在低并发 Decode 受限于显存带宽的条件下，投机解码怎样借助便宜的草稿源并行校验多个未来 token 来压低延迟，同时严格保证输出概率分布与原目标模型分毫不差？在什么并发批量与模型条件下，这种加速会彻底失效甚至倒退？**

---

## 2. 先补齐必要基础

要真正理解投机解码，我们不需要背诵论文摘要，只需把两块已经在前文建立好的积木拼在一起：[02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md) 和 [04.01 Prefill／Decode 与 KV Cache 复用](../01-prefill-decode-kv-cache/README.md)。

### 2.1 为什么“一次校验 5 个 token”几乎和“算 1 个 token”一样快？

我们先数清楚一个具体数字。假设单卡跑一个 14B 参数（$N = 1.4 \times 10^{10}$）的 BF16 模型，每个参数占 2 字节，权重总量：

$$W_{\text{bytes}} = 2 \times 1.4 \times 10^{10} = 28 \times 10^9\text{ bytes（28 GB）}$$

设该卡在当前算子实现下的**有效**持续 HBM 带宽为 $2560\text{ GB/s}$、**有效**持续 BF16 算力为 $512\text{ TFLOP/s}$（注：这是一组便于心算的合成参考规格，用于建立 Roofline 物理直觉，不代表特定型号 GPU 的实测值）。那么硬件的**算术强度拐点（ridge point）**为：

$$I^* = \frac{512 \times 10^{12}\text{ FLOP/s}}{2560 \times 10^9\text{ byte/s}} = 200\text{ FLOP/byte}$$

在 Transformer 线性层（GEMM）中，同时前向计算 $M$ 个 token 时，每个参数只需从 HBM 读 1 遍（2 字节），却会对这 $M$ 个 token 各做 1 次乘加（$2M$ FLOPs）。忽略 KV Cache 读取时，权重主导层的算术强度恰好等于 token 数本身：

$$I(M) = \frac{2 N \cdot M}{2 N} = M\text{ FLOP/byte}$$

由此直接得出 **token 拐点 $M^* = 200$**：

- **读一遍权重的时间（访存下界）**：$T_{\text{mem}} = \frac{28\text{ GB}}{2560\text{ GB/s}} = 10.9375\text{ ms}$。
- **算 1 个 token 的时间（计算下界）**：$T_{\text{comp}}(1) = \frac{2 \times 1.4 \times 10^{10} \times 1}{512 \times 10^{12}} = 0.0547\text{ ms}$。
- **同时算 5 个 token 的时间（计算下界）**：$T_{\text{comp}}(5) = 5 \times 0.0547 = 0.2734\text{ ms}$。

对比这两个数字：无论是前向 1 个 token 还是并行前向 5 个 token，计算耗时都远小于读一遍权重所需的 $10.9375\text{ ms}$！也就是说，只要总 token 数 $M \le M^*$，**目标模型前向 5 个 token 的延迟和前向 1 个 token 几乎完全一样**。

### 2.2 为什么标准 Decode 不能直接一次算 5 个 token？

一个自然的疑问立刻浮现：既然一次算 5 个 token 几乎免费，为什么标准自回归（autoregressive）解码不一次直接生成 5 个？

答案在于**数据依赖**：要算第 $t+2$ 个位置的 logits（未归一化词表打分），必须先知道第 $t+1$ 个位置到底采样出了哪个 token；而第 $t+1$ 个 token 要等第 $t$ 步前向算完才能确定。这迫使标准 Decode 每一步只能喂进 $M = 1$ 个新 token（单请求时），白白浪费了 $199$ 个 token 槽位的“免费算力”。

### 2.3 投机解码的直觉：先“廉价猜”，再“并行验”

CPU 体系结构早在几十年前就遇到过类似的串行依赖难题——分支预测与**投机执行（speculative execution）**：与其干等条件算出来，不如先猜一条最可能走的路径提前算，等真实条件就绪后验证猜得对不对，猜对就赚到了时间，猜错就回滚重来。

**投机解码（Speculative Decoding）**把同一思想搬进了大模型 Decode：

1. **草稿阶段（Drafting）**：用一个极小、极快的**草稿源**（例如参数量仅为目标模型 $5\%$ 的小模型 $M_q$，或共享特征的轻量预测头），基于当前前缀串行自回归“猜”出未来 $\gamma$ 个候选 token $[d_0, d_1, \dots, d_{\gamma-1}]$（$\gamma$ 称为**前瞻步数 / lookahead**，在 vLLM 中对应配置 `num_speculative_tokens`，源码里也常记作 $K$）。因为草稿模型很小，跑 4 步总耗时仅约 $4 \times 0.05 \times 10.9375 \approx 2.19\text{ ms}$。
2. **目标并行校验（Parallel Verification）**：把上一步末尾已确认的 token $y_0$ 和这 $\gamma$ 个草稿拼成一段长度为 $\gamma + 1$ 的连续输入 $[y_0, d_0, \dots, d_{\gamma-1}]$，喂给**目标大模型（target model，$M_p$）**做**一次**带因果掩码（causal mask）的并行前向。因为每个草稿已经给出，不再存在等待依赖；目标模型只读 1 遍权重，就能一次吐出 $\gamma + 1$ 个位置上的真实目标概率分布 $p_0, p_1, \dots, p_\gamma$！
3. **验证与修正（Rejection Sampling & Rollback）**：从左到右逐位检查草稿 $d_i$ 能否被接受：
   - 如果全部 $\gamma$ 个草稿都通过校验，目标模型在第 $\gamma$ 位（即第 $\gamma + 1$ 组 logits）其实已经顺手算出了下一个 token 的分布 $p_\gamma$，可以直接再多采 1 个**奖励 token（bonus token）**——单次目标前向最多推进 **$\gamma + 1$ 个 token**！
   - 如果在第 $j$ 位（$0 \le j < \gamma$）首次被拒绝，则丢弃 $d_j$ 及之后所有草稿（连同它们刚写入 KV Cache 的临时槽位一并**回滚**），并在位置 $j$ 采样 1 个修正 token——即使第 0 位就被拒，本轮也至少推进 **1 个 token**，绝不倒退。

但这里藏着整套机制最精妙、也最容易写错的关口：

> **如果是贪心解码（temperature = 0），只要 `d_i == argmax(p_i)` 就接受、不等就换成 `argmax(p_i)`，显然与原模型逐字一致。可线上大量服务开启了随机采样（temperature > 0、top-p／top-k），这时“草稿先猜、目标再验”要怎么设计接受和重采样规则，才能保证最终输出的随机分布和纯目标模型 $p(x)$ 丝毫不差？**

---

## 3. 用具体例子走一遍

我们先抛开抽象证明，直接拿一个只有 **3 个 token（词表 $\{0, 1, 2\}$）** 的最小例子亲手算一遍。

### 3.1 单位置修正拒绝采样：手算 3-token 例子

假设在某个位置，目标大模型算出的真实概率分布是 $p$，草稿小模型算出的概率分布是 $q$：

$$p = [0.4,\; 0.4,\; 0.2], \qquad q = [0.6,\; 0.3,\; 0.1]$$

观察这两个分布的差异：

- 对 token `0`：草稿高估了它（$q(0) = 0.6 > p(0) = 0.4$），多猜了 $0.2$ 的概率质量。
- 对 token `1` 和 `2`：草稿低估了它们（$q(1) = 0.3 < p(1) = 0.4$；$q(2) = 0.1 < p(2) = 0.2$），各少猜了 $0.1$。

现在草稿按 $q$ 抽出了一个候选 $x$。直觉上我们该怎样“削峰填谷”，把草稿多猜的概率精准挪给被低估的 token？

**第一步：按比例削峰（接受判定）**。对抽出的候选 $x$，以概率

$$A(x) = \min\left(1,\; \frac{p(x)}{q(x)}\right)$$

决定接受它（实现时抽一个随机数 $u \sim \text{Uniform}(0, 1)$，若 $u < A(x)$ 则接受）：

| 候选 token $x$ | 草稿概率 $q(x)$ | 目标概率 $p(x)$ | 接受概率 $A(x) = \min(1, p/q)$ | 被抽中且被接受的联合概率 $q(x) A(x) = \min(p, q)$ | 被抽中但被拒绝的联合概率 $q(x)(1 - A(x))$ |
| --- | --- | --- | --- | --- | --- |
| `0` | $0.6$ | $0.4$ | $\min(1, 0.4/0.6) = 2/3$ | $0.6 \times \frac{2}{3} = \mathbf{0.4}$ | $0.6 \times \frac{1}{3} = \mathbf{0.2}$ |
| `1` | $0.3$ | $0.4$ | $\min(1, 0.4/0.3) = 1.0$ | $0.3 \times 1.0 = \mathbf{0.3}$ | $0.0$ |
| `2` | $0.1$ | $0.2$ | $\min(1, 0.2/0.1) = 1.0$ | $0.1 \times 1.0 = \mathbf{0.1}$ | $0.0$ |
| **合计** | $1.0$ | $1.0$ | — | 总接受率 $\beta = \mathbf{0.8}$ | 总拒绝率 $1 - \beta = \mathbf{0.2}$ |

停下来看“被抽中且被接受”这一列：$[0.4,\; 0.3,\; 0.1]$！

- token `0` 已经拿到了它**全部**的目标概率 $0.4$，一分不多，一分不少！
- token `1` 目前只有 $0.3$，离目标 $0.4$ 还缺 $0.1$；
- token `2` 目前只有 $0.1$，离目标 $0.2$ 还缺 $0.1$；
- 而被拒绝退回来的总概率质量，不多不少刚好是 $1 - \beta = 0.2 = 0.1 + 0.1$！

**第二步：按缺口填谷（残差分布重采样）**。一旦发生拒绝，我们就把这 $0.2$ 的退回质量**只分给缺货的 token**，按每个 token 的缺口 $\max(0, p(x) - q(x))$ 归一化得到**残差分布（residual distribution）** $p'(x)$：

$$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$$

代入具体数字：

- $\max(0, p - q) = [\max(0, 0.4 - 0.6),\; \max(0, 0.4 - 0.3),\; \max(0, 0.2 - 0.1)] = [0.0,\; 0.1,\; 0.1]$；
- 归一化分母 $Z = 0.0 + 0.1 + 0.1 = 0.2$（恒等于总拒绝率 $1 - \beta$！）；
- 残差分布 $p' = [0.0,\; 0.5,\; 0.5]$。

**第三步：核对最终输出边际概率**（接受路径 $+$ 拒绝后重采路径）：

- $P_{\text{out}}(0) = 0.4 + 0.2 \times 0.0 = \mathbf{0.4} = p(0)$
- $P_{\text{out}}(1) = 0.3 + 0.2 \times 0.5 = \mathbf{0.4} = p(1)$
- $P_{\text{out}}(2) = 0.1 + 0.2 \times 0.5 = \mathbf{0.2} = p(2)$

严丝合缝，与目标分布 $p$ 完全相等！

### 3.2 初学者最常见的误区：拒绝后直接从 $p(x)$ 重采样行不行？

很多初学者写第一版投机解码时，会觉得残差分布太麻烦，心想：“反正草稿被拒了，我手里本来就有目标分布 $p(x)$，直接按 $p(x)$ 重新采一个不就无损了吗？”

**错！而且偏差大得惊人。** 我们把上面的 3-token 例子代进去算一下就知道为什么会坏掉：

如果拒绝后直接从 $p = [0.4, 0.4, 0.2]$ 重采，最终边际输出概率会变成：

- $P_{\text{bug}}(0) = 0.4 + 0.2 \times 0.4 = \mathbf{0.48}$（目标仅 $0.40$，**凭空多出 $+0.08$**！）
- $P_{\text{bug}}(1) = 0.3 + 0.2 \times 0.4 = \mathbf{0.38}$（目标 $0.40$，**少了 $-0.02$**！）
- $P_{\text{bug}}(2) = 0.1 + 0.2 \times 0.2 = \mathbf{0.14}$（目标 $0.20$，**少了 $-0.06$**！）

原因一目了然：**凡是草稿高估的 token（$q(x) > p(x)$，本例中的 token `0`），在接受路径上就已经吃满了 $100\%$ 的目标份额 $\min(p, q) = p(x)$；如果拒绝后还让它参与从 $p(x)$ 的重采样，就会给它二次加餐 $+(1 - \beta)p(x)$！** 一般化地，对任意词表元素 $x$，错误重采样的系统偏差恒为：

$$P_{\text{bug}}(x) - p(x) = \min(p(x), q(x)) + (1 - \beta) p(x) - p(x) = \min(p(x), q(x)) - \beta p(x)$$

这意味着：所有被草稿偏爱的 token（$q(x) > p(x)$）必定被**系统性过采样**（偏差严格为正 $(1 - \beta)p(x) > 0$），而被目标模型偏爱、草稿严重低估的 token（满足 $q(x) < \beta p(x)$）则会被**系统性欠采样**。这正是练习一要你亲手对照验证的反例。

### 3.3 特殊情况澄清：如果草稿只做贪心（不传 $q$ 分布），随机采样还能无损吗？

这是一个极重要的工程追问。缓存草稿模型完整词表 logits 需要 $[B, \gamma, V]$ 的显存与带宽（当词表 $V = 152{,}064$ 时非常可观）。如果草稿阶段直接取 `argmax`（例如 vLLM 默认的 `draft_sample_method="greedy"`，或者 N-gram 匹配根本没有概率分布），相当于草稿分布退化成一个 **one-hot 分布**：对选中的候选 token $d$ 有 $q(d) = 1$，其余词表位置均为 $0$。

把 $q = [1.0,\; 0.0,\; 0.0]$（草稿确定猜 token `0`）代入上面的修正拒绝公式：

- 接受概率 $A(0) = \min(1, p(0)/1) = p(0) = 0.4$；拒绝概率 $1 - p(0) = 0.6$。
- 残差分布：对 $x = 0$，缺口 $\max(0, 0.4 - 1.0) = 0$；对 $x \neq 0$，缺口就是 $p(x)$ 本身！归一化后 $p' = [0.0,\; 0.4/0.6,\; 0.2/0.6] = [0.0,\; 2/3,\; 1/3]$——**只需把被拒绝的那个草稿 token 的目标 logit 设为 $-\infty$，再直接对目标 logits 正常采样即可！**
- 核对边际分布：$P_{\text{out}}(0) = 0.4 + 0.6 \times 0 = 0.4$；$P_{\text{out}}(1) = 0 + 0.6 \times \frac{2}{3} = 0.4$；$P_{\text{out}}(2) = 0 + 0.6 \times \frac{1}{3} = 0.2$！

**同样严格无损！** 代价只是接受率从 $\sum_x \min(p(x), q(x)) = 0.8$ 降到了 $p(d) = 0.4$（当温度较高、目标分布较平坦时，one-hot 草稿的接受率低于完整分布草稿；当温度较低、分布尖锐时两者差距很小，因此 vLLM 将更省带宽的 `greedy` 设为默认草稿采样方式，并允许按需切换 `probabilistic`）。

### 3.4 多 token 并行校验、奖励 token 与 KV Cache 回滚图解

现在我们把单位置拉成完整的一步多 token 校验。假设当前请求已经确认了前缀长度 $L = 10$（KV Cache 中已存好位置 `0..9`），上一步末尾刚采出 token $y_0$（位于位置 `10`，尚未写入 KV）。本轮设 $\gamma = 3$，草稿提议 $[d_0, d_1, d_2]$（对应位置 `11, 12, 13`）。

目标模型把 `query_len = 1 + gamma = 4` 个 token $[y_0, d_0, d_1, d_2]$ 打包送入一次前向，同时写入位置 `10, 11, 12, 13` 的临时 KV 槽位（tentative KV 长度变为 $14$），并吐出 4 组目标分布：

- 位置 `10`（输入 $y_0$）输出 $p_0$：用来校验位置 `11` 的草稿 $d_0$；
- 位置 `11`（输入 $d_0$）输出 $p_1$：用来校验位置 `12` 的草稿 $d_1$；
- 位置 `12`（输入 $d_1$）输出 $p_2$：用来校验位置 `13` 的草稿 $d_2$；
- 位置 `13`（输入 $d_2$）输出 $p_3$：**奖励分布（Bonus）**，仅当 $d_0, d_1, d_2$ 全部通过时使用。

观察两种典型分支的 KV 状态变化：

- **分支 A（中途拒绝，$j = 1$）**：$d_0$ 通过，$d_1$ 被拒，按残差 $p'_1$ 重采修正 token $c_1$。本轮输出 2 个有效 token $[d_0, c_1]$（位于位置 `11, 12`）。被拒草稿数 `num_rejected = 3 - 1 = 2`（对应 $d_1, d_2$）。临时写入的 KV 槽位 `10`（$y_0$）与 `11`（$d_0$）完全有效，而槽位 `12`（$d_1$）与 `13`（$d_2$）基于错误 token 算出来、必须丢弃！因此有效 KV 长度回滚为 $14 - 2 = 12$（即 $L + \text{query\_len} - \text{num\_rejected} = 10 + 4 - 2 = 12$）。下一轮从位置 `12`（输入 $c_1$ 及新草稿）继续覆写。
- **分支 B（全部接受）**：$d_0, d_1, d_2$ 全部通过，直接从 $p_3$ 采出奖励 token $b$。本轮输出 4 个有效 token $[d_0, d_1, d_2, b]$，`num_rejected = 0`，全部 14 个 KV 槽位保留，下一轮从位置 `14`（输入 $b$ 及新草稿）继续。

整个单轮闭环如下图所示（独立图源见 [figures/speculative-verify-loop.mmd](figures/speculative-verify-loop.mmd)，为教学逻辑示意图，非真实 GPU trace）：

```mermaid
flowchart TD
    PREV["已确认前缀（KV 长度 L）+ 上一步末尾 token y0（位置 L）"] --> DRAFT["草稿阶段：Draft 模型／EAGLE／MTP／N-gram 提议 gamma 个候选 [d0..d_{gamma-1}]"]
    DRAFT -- "拼成 1 + gamma 个连续 query：[y0, d0, ..., d_{gamma-1}]" --> TARGET["目标模型单次并行前向（只读 1 遍权重，算 gamma + 1 组 logits 与 tentative KV）"]
    TARGET -- "位置 0..gamma-1 校验草稿；位置 gamma 留作 Bonus" --> VERIFY["逐位修正拒绝采样：i = 0..gamma-1 判定 u < min(1, p_i(d_i) / q_i(d_i))"]

    VERIFY -- "在首个位置 j < gamma 被拒绝" --> RESID["残差分布重采样修正 token：p'_j(x) = norm(max(0, p_j(x) - q_j(x)))"]
    RESID --> ROLLBACK["KV 回滚：保留位置 0..L+j，丢弃 num_rejected = gamma - j 个无效 KV 槽位"]
    ROLLBACK --> NEXT["本轮产出 j + 1 个严格服从 p 的 token，进入下一轮提议"]

    VERIFY -- "全部 gamma 个草稿均被接受（num_rejected = 0）" --> BONUS["直接从位置 gamma 的目标 logits 采样 1 个奖励 token（Bonus Token）"]
    BONUS --> COMMIT["保留全部 L + 1 + gamma 个 KV 槽位，本轮推进 gamma + 1 个 token"]
    COMMIT --> NEXT
```

---

## 4. 从原理走到当前代码

### 4.1 数学推导：分布无损证明与期望加速比模型

#### 1. 严格分布无损证明（Leviathan et al., 2023 Appendix A.1；Chen et al., 2023 Appendix A）

设目标条件分布为 $p(x)$、草稿分布为 $q(x)$，定义单位置总接受率：

$$\beta = \sum_{y \in \mathcal{V}} q(y)\min\left(1, \frac{p(y)}{q(y)}\right) = \sum_{y \in \mathcal{V}} \min(p(y), q(y)) = 1 - D_{\text{TV}}(p, q)$$

其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_y |p(y) - q(y)|$ 是全变差距离。于是总拒绝概率为：

$$1 - \beta = \sum_{y \in \mathcal{V}} p(y) - \sum_{y \in \mathcal{V}} \min(p(y), q(y)) = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))$$

它恰好等于残差分布 $p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$ 的归一化分母。因此对词表中**任意** token $x$，当 $\beta < 1$ 时（$\beta = 1$ 时 $p = q$ 永不拒绝，显然成立）：

$$P_{\text{out}}(x) = \underbrace{q(x)\min\left(1, \frac{p(x)}{q(x)}\right)}_{\text{接受路径}} + \underbrace{(1 - \beta) \cdot \frac{\max(0, p(x) - q(x))}{1 - \beta}}_{\text{拒绝后残差重采路径}} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$

对任意多步序列，由概率链式法则与因果掩码可知：一旦位置 $i$ 接受了草稿 $d_i$，后续位置 $i+1$ 的目标分布 $p_{i+1}(\cdot \mid \text{prefix}, d_{\le i})$ 与草稿分布 $q_{i+1}(\cdot \mid \text{prefix}, d_{\le i})$ 均以完全相同的已接受前缀为条件；一旦在位置 $j$ 拒绝，后文草稿全部作废、只采出服从 $p_j$ 的修正 token；若全部接受，奖励 token 直接采自 $p_\gamma$。因此，**整条生成序列的联合分布与纯目标模型逐步自回归严格一致**（前提是浮点误差忽略不计，且目标模型在 `query_len = gamma + 1` 与 `query_len = 1` 下数值一致；工程上不同 batch/GEMM 切分带来的微弱 BF16/FP16 舍入差异属于硬件数值噪声，不属于算法分布偏差）。

#### 2. 期望产出 token 数与 Theorem 3.8 墙钟加速比（Leviathan et al., 2023 §3）

在各草稿位置接受事件独立同分布、期望接受率均为 $\alpha = \mathbb{E}[\beta] \in [0, 1)$ 的理想假设下：

- 在第 $k$ 位（$k = 0, 1, \dots, \gamma - 1$）首次被拒的概率为 $\alpha^k (1 - \alpha)$，此时本轮产出 $k + 1$ 个 token；
- 全部 $\gamma$ 个草稿均被接受的概率为 $\alpha^\gamma$，加上奖励 token 本轮共产出 $\gamma + 1$ 个 token。

对截断几何分布求期望，得单轮期望推进 token 数：

$$\mathbb{E}[\#\text{tokens}] = \sum_{k=0}^{\gamma-1} (k + 1)\alpha^k(1 - \alpha) + (\gamma + 1)\alpha^\gamma = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\alpha = 1\text{ 时为 }\gamma + 1)$$

进一步设单步草稿延迟与目标单 token Decode 延迟之比为成本系数 $c = T(M_q) / T(M_p)$，并**假设并行校验 $\gamma + 1$ 个 token 仍完全处于访存带宽受限区**（即 $T_{\text{verify}} \approx T(M_p)$），则单轮耗时约 $(\gamma c + 1) T(M_p)$，相对标准解码的期望墙钟加速比为（Leviathan et al., 2023 Theorem 3.8）：

$$S_{\text{ideal}}(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

代入具体数值检验直观规律（完整网格见练习二）：

- 若 $\alpha = 0.75$、$c = 0.05$、$\gamma = 4$：$\mathbb{E}[\#\text{tokens}] = \frac{1 - 0.75^5}{0.25} = 3.051$，分母 $4 \times 0.05 + 1 = 1.20$，理想加速比 **$2.542\times$**；
- 当 $\gamma = 1$ 时，$S_{\text{ideal}} = \frac{1 + \alpha}{1 + c} > 1$ 当且仅当 **$\alpha > c$**。也就是说，哪怕只前瞻 1 步，草稿接受率也必须高于草稿相对耗时，否则开投机必亏；
- 当 $\gamma$ 继续增大时，分子受限于几何级数上界 $\frac{1}{1 - \alpha}$（本例上限 $4.0$），分母 $\gamma c + 1$ 却线性上涨，因此存在有限的最优前瞻步数 $\gamma^*$（本例为 $\gamma^* = 7$，理想加速比 $2.666\times$）。

#### 3. 超越 Theorem 3.8：为什么大并发批量 $B$ 会让投机解码反向减速？

Theorem 3.8 有一个极其关键的隐藏前提：$T_{\text{verify}}(B(\gamma + 1)) \approx T_{\text{base}}(B)$。一旦把 [02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md) 引入多请求并发场景，真实单轮耗时应当写成：

$$T_{\text{verify}}(B, \gamma) = \max\Bigl(T_{\text{mem}}(B),\; T_{\text{comp}}\bigl(B(\gamma + 1)\bigr)\Bigr)$$

当批量 $B$ 增大到令 $B(\gamma + 1)$ 跨过硬件 token 拐点 $M^*$（例如前文 14B 模型的 $M^* = 200$，对 $\gamma = 4$ 只需 $B > 40$！）时，目标校验率先进入**计算受限区**，$T_{\text{verify}}$ 随 $B(\gamma + 1)$ 线性攀升；而标准 Decode（只算 $B$ 个 token）此时还在访存受限区，耗时纹丝不动。于是有效加速比急速滑坡：

- 当 $B = 115$ 时，加速比跌破 $1.0\times$（**收益反转点**）；
- 当 $B > M^*$（标准 Decode 也进入计算受限区）后，目标校验的计算量严格是标准 Decode 的 $(\gamma + 1)$ 倍，哪怕完全不计草稿开销，有效加速比也必定满足：

$$S_{\text{compute-bound}} < \frac{\mathbb{E}[\#\text{tokens}]}{\gamma + 1} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma + 1)} < 1 \quad (\forall\,\alpha < 1)$$

这是一个极其硬核的普遍结论：**在完全计算受限的大批量区间，只要接受率 $\alpha < 1$，固定步数投机解码就必然损害系统总吞吐**——因为你实打实付出了 $(\gamma + 1)$ 倍的 Tensor Core FLOPs，却因为拒绝率回收不到 $(\gamma + 1)$ 个有效 token！唯一例外的场景是**超长上下文下标准 Decode 长期被 KV Cache 带宽锁死**（见第 5 节与练习二验证），此时单次校验复用同一份历史 KV 仍可能摊薄访存成本。

---

### 4.2 四类主流草稿源架构对比

从 2023 年到 2026 年，投机解码最大的工程演进不在拒绝采样公式（公式几乎未变），而在**草稿源如何同时压低成本比 $c$ 并拉高接受率 $\alpha$**：

| 草稿方案 | 核心思想 | 额外显存与延迟成本 $c$ | 训练／适配要求 | 典型适用场景与局限 |
| --- | --- | --- | --- | --- |
| **独立小草稿模型**（Draft Model，Leviathan 2023／Chen 2023） | 独立部署同词表小模型（如 70B 配 4B/8B，或同系量化版） | 需单独存权重与全层草稿 KV；$c$ 偏高（约 $0.05 \sim 0.15$） | 要求与目标模型词表完全一致；无需改目标模型 | 通用性好，但小模型与大模型分布差异大时 $\alpha$ 受限，且双份 KV 占显存 |
| **N-gram ／ Prompt Lookup**（无模型匹配） | 直接在当前 prompt 与已生成后缀中检索最长匹配 $n$-gram，把紧随其后的 token 当草稿 | **零模型参数、零额外 KV**，$c \approx 0$ | 免训练、即插即用 | 代码编辑、RAG 摘录、文档摘要、多轮改写等高重复片段场景奇效；开放创意写作 $\alpha$ 极低 |
| **原生多步预测头（MTP）**（DeepSeek-V3，2024 §2.2） | 预训练阶段即在主干末尾挂轻量链式 Transformer 模块，**共享主模型 Embedding 与 `lm_head`** | 仅 1 层轻量块参数，$c$ 极低（通常 $< 0.05$） | 需预训练／后训练阶段联合训练 MTP 模块 | 训推一体，DeepSeek-V3 报告第 2 token 接受率 $85\% \sim 90\%$、约 $1.8\times$ TPS（仅对应该报告配置）；依赖模型原生提供 MTP 权重 |
| **特征级草稿头（EAGLE / EAGLE-3）**（Li et al., 2024） | 不在离散 token 空间自回归，而直接基于目标模型倒数第二层（或 EAGLE-3 多层）隐藏特征 + 前移 1 步 token embedding 做轻量预测，**共享目标 `lm_head`** | 仅 1 层轻量解码器，$c$ 极低（约 $0.02 \sim 0.06$） | 需针对目标模型冻结主干单独蒸馏训练轻量草稿头 | 兼顾高 $\alpha$ 与极低 $c$（原论文在 LLaMA2-Chat 70B 报告 $2.7\times \sim 3.5\times$ 延迟加速）；需维护各目标模型对应的 EAGLE 权重 |

---

### 4.3 真实引擎源码走读：vLLM V1 怎样落盘校验、回滚与动态调度？

本节核验上游官方仓库 `https://github.com/vllm-project/vllm.git` 的默认分支 `origin/main`，固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`，本地检索时间 `2026-12-02T15:23:12+08:00`；以下仅描述该默认分支快照的实现，不代表所有历史稳定发行版的默认行为）。所有引用的原始代码片段与 Apache-2.0 许可证均已归档至 [`evidence/upstream/vllm/`](evidence/upstream/vllm/SOURCE_METADATA.json)。

我们带着前文留下的 **5 个具体工程问题**逐段追踪源码：

#### 问题 1：目标模型前向完成后，单步执行流怎样衔接拒绝采样与下一轮草稿提议？

在 GPU Runner 的采样入口 [`vllm/v1/worker/gpu/model_runner.py#L1788-L1800`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/model_runner.py#L1788-L1800)（本地摘录见 [model_runner.py-sample-and-propose.txt](evidence/upstream/vllm/model_runner.py-sample-and-propose.txt)），引擎先检查当前批是否包含草稿 token；若有，直接路由给 `self.rejection_sampler`，并传入 `self.speculator.draft_logits`（在默认 `draft_sample_method="greedy"` 下为 `None`，在 `probabilistic` 下为缓存的草稿 logits）：

```python
# vllm/v1/worker/gpu/model_runner.py (16463f0f386fe6260fb6c0c037f28f687c8a122b, L1788-L1800)
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    assert self.sampler is not None
    sampler_output = self.sampler(logits, input_batch)
else:
    # Rejection sampling for spec decoding.
    assert self.rejection_sampler is not None
    assert self.speculator is not None
    sampler_output = self.rejection_sampler(
        logits,
        input_batch,
        # Draft logits are needed for probabilistic rejection sampling.
        self.speculator.draft_logits,
    )
```

随后在 `sample_tokens`（[`model_runner.py#L2419-L2460`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/model_runner.py#L2419-L2460)）中，按严格顺序执行三件事：
1. 先启动异步 D2H 输出拷贝（与后续草稿计算重叠，隐藏传输延迟）；
2. 调用 `self.postprocess_sampled(..., num_sampled, num_rejected, ...)` 在 GPU 侧原位回滚已计算 token 计数并追加确认 token；
3. 调用 `self.speculator.propose(..., spec_hidden_states, aux_hidden_states, num_sampled, num_rejected, ..., num_speculative_tokens=num_spec_tokens)`，把刚刚确认的末尾 token、目标隐藏状态（给 EAGLE／MTP 复用）和动态 $K$ 喂给草稿器，生成下一轮候选草稿。

#### 问题 2：Triton Kernel 怎样在对数域稳定实现拒绝判定、残差重采样与奖励 token？

先看外层包装 [`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L276-L315`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L276-L315)（摘录见 [rejection_sampler.py-verify-and-call.txt](evidence/upstream/vllm/rejection_sampler.py-verify-and-call.txt)）：进入核函数前，先对目标 logits 统一施加 temperature、top-k、top-p、penalties（`apply_sampling_params`），确保拒绝采样看到的目标分布 $p$ 已经包含全部采样约束（并且为控制临时 FP32 显存，按 `MAX_CHUNK_BYTES = 1GB` 分请求块处理）。

核心算法拆成三个 Triton 核函数，位于 [`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)（摘录见 [rejection_sampler_utils.py-verify-and-resample.txt](evidence/upstream/vllm/rejection_sampler_utils.py-verify-and-resample.txt)）：

1. **逐位接受／拒绝核 `_rejection_kernel`（L582-L762）**：每条请求由一个 Triton program 处理，循环遍历 `i in range(num_draft_tokens)`（注意 `num_draft_tokens = end_idx - start_idx - 1`，减去的 1 正是末尾预留的奖励位置）：
   - 遇到 `temp == 0.0`（贪心）直接比较 `target_argmax == draft_sampled`，若被拒立刻写入 `target_argmax`，后续直接跳过重采样核；
   - 遇到随机采样（标准 Leviathan 2023 模式）在对数域执行比率检验，避免直接做指数除法下溢：
     ```python
     # rejection_sampler_utils.py (L714-L716)
     # Probability ratio test: p(x) > u * q(x)
     # Equivalent log form: log_p(x) > log(u) + log_q(x)
     accepted = target_logprob > tl.log(u) + draft_logprob
     ```
   - 遇到 `-1` 占位草稿（例如结构化输出或动态 $K$ 裁剪后的 padding 槽）强制拒绝，停止继续接受。

2. **残差分布与奖励 token 采样核 `_resample_kernel`（L880-L1005）**：针对每条请求需要重采样的那 1 个位置 `resample_idx`（若全部接受，则 `resample_token_idx == end_idx - 1`，即 `is_bonus = True`），按词表分块并行计算残差 logits 再做 Gumbel-max 采样：
   - **奖励 token 或 `-1` 占位被拒**：直接令 `residual_logits = target_logits`（全目标分布采样）；
   - **持有完整草稿分布（`HAS_DRAFT_LOGITS = True`）**：为了在 logits 空间稳定表达 $\log\max(p(x) - q(x), 0)$，采用恒等式 $\log(e^a - e^b) = a + \log(1 - e^{b-a})$：
     ```python
     # rejection_sampler_utils.py (L980-L991)
     ratio = tl.exp(draft_log_probs - target_log_probs)
     residual_logits = tl.where(
         ratio < 1.0,
         target_log_probs + tldevice.log1p(-ratio),
         float("-inf"),
     ).to(tl.float32)
     ```
   - **默认贪心草稿（`HAS_DRAFT_LOGITS = False`，one-hot $q$）**：直接把被拒绝的草稿 token 屏蔽为 $-\infty$，其余保持 `target_logits`（正如我们在第 3.3 节手算证明的精确无损公式！）：
     ```python
     # rejection_sampler_utils.py (L1000-L1004)
     residual_logits = tl.where(
         block != rejected_draft_token,
         target_logits,
         float("-inf"),
     ).to(tl.float32)
     ```

3. **写回核 `_insert_resampled_kernel`（L1061-L1126）**：把重采出的修正 token 或奖励 token 写入 `sampled[req_idx, accepted_length]`，并把 `num_sampled` 加 1（于是每条请求单步严格输出 `accepted_length + 1` 个 token）。

#### 问题 3：草稿被拒绝后，目标模型与草稿器的 KV Cache 怎么干净回滚？

在 PagedAttention 架构里，回滚并不需要把显存物理清零，而是精确维护**已计算逻辑长度 `num_computed_tokens`**，让下一次前向的 `slot_mapping` 直接从回滚后的逻辑位置覆盖旧的无效槽位，同时防止未校验的草稿块污染 Prefix Cache：

- **GPU 侧计数与回滚**：先由 [`input_batch.py#L516-L563`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/input_batch.py#L516-L563) 的 `_get_num_sampled_and_rejected_kernel` 计算 `num_rejected = num_logits - num_sampled`；再由 [`input_batch.py#L628-L634`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/input_batch.py#L628-L634)（摘录见 [input_batch.py-sampled-rejected-post-update.txt](evidence/upstream/vllm/input_batch.py-sampled-rejected-post-update.txt)）的 `_post_update_kernel` 推进有效 KV 长度：
  ```python
  # vllm/v1/worker/gpu/input_batch.py (L630-L633)
  computed_delta = query_len - num_rejected
  if computed_delta != 0:
      num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
      tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)
  ```
- **Scheduler 侧回滚与 Prefix Cache 隔离**：调度器在调度阶段乐观加上了本步的全部 `num_new_tokens`（含待验草稿），等输出回来后在 [`scheduler.py#L2521-L2533`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/sched/scheduler.py#L2521-L2533)（摘录见 [scheduler.py-spec-rollback-and-dynamic.txt](evidence/upstream/vllm/scheduler.py-spec-rollback-and-dynamic.txt)）精确减去被拒数量（注意这里的局部变量 `num_sampled` 取自 `self.num_sampled_tokens_per_step`，对常规自回归模型恒为 `1`，代表保底的 1 个修正／奖励 token，不同于 GPU 侧 `input_batch.py` 中表示总产出数的 `num_sampled`）：
  ```python
  # vllm/v1/core/sched/scheduler.py (L2521-L2533)
  num_sampled = self.num_sampled_tokens_per_step
  num_accepted = max(len(generated_token_ids) - num_sampled, 0)
  num_rejected = len(scheduled_spec_token_ids) - num_accepted
  if not output_is_stale:
      if request.num_computed_tokens > 0:
          request.num_computed_tokens -= num_rejected
      if request.num_output_placeholders > 0:
          request.num_output_placeholders -= num_rejected
  ```
  并且 [`KVCacheManager.allocate_slots`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/kv_cache_manager.py#L428-L525)（摘录见 [kv_cache_manager.py-lookahead-slots.txt](evidence/upstream/vllm/kv_cache_manager.py-lookahead-slots.txt)）明确约定：**包含未校验草稿的新 token 只会按 `request.num_tokens` 封顶登记前缀哈希缓存，绝不把未确认的草稿 KV 写进可共享的 Prefix Cache**；同时针对自带 KV Cache 的草稿器（如 EAGLE／MTP／独立草稿模型），会按 `num_lookahead_tokens` 预留额外块槽位并在下一步 `propose` 时把 `num_rejected` 传入草稿器以同步回退草稿位置。

#### 问题 4：大批量时 vLLM 怎样防止投机解码反噬吞吐？线上如何监控接受率？

- **动态按批量缩减前瞻步数（Dynamic Speculative Decoding）**：[`vllm/config/speculative.py#L565-L570`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/config/speculative.py#L565-L570) 暴露了 `num_speculative_tokens_per_batch_size` 配置，接受一组闭区间 `[(range_start, range_end, K), ...]`。初始化时由 [`vllm/v1/spec_decode/dynamic/utils.py#L77-L148`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/spec_decode/dynamic/utils.py#L77-L148) 展开成 $O(1)$ 查表数组 `dense_schedule`；每步调度结束时，[`scheduler.py#L1789-L1793`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/sched/scheduler.py#L1789-L1793) 直接按当前并发请求数 `len(num_scheduled_tokens)` 查出本步应提议的 $K$，当批量大到算力受限时自动降到 $K = 0$。
- **核心观测指标**：[`vllm/v1/spec_decode/metrics.py#L123-L155`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/spec_decode/metrics.py#L123-L155)（摘录见 [metrics.py-spec-decoding-stats.txt](evidence/upstream/vllm/metrics.py-spec-decoding-stats.txt)）同时导出两项最关键的线上指标：
  1. `mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)`：包含奖励／修正 token 在内的单步平均推进长度（范围 $[1, K + 1]$），直接对应理论公式的 $\mathbb{E}[\#\text{tokens}]$；
  2. `Per-position acceptance rate`（`num_accepted_tokens_per_pos[i] / num_drafts`）：每个草稿位置 $i = 0 \dots K - 1$ 的无条件通过率（即前 $i + 1$ 个草稿全部通过的概率），可以直接一眼看出第几步之后衰减断崖，指导裁剪 $K$。

#### 问题 5：四类草稿源在 vLLM 里的类层级如何统一？

在 `vllm/v1/worker/gpu/spec_decode/` 中，四类草稿源清晰地落进同一抽象 `BaseSpeculator`：
- **独立草稿模型**：[`standalone_ar/speculator.py`](evidence/upstream/vllm/standalone_ar_speculator.py-L32-L73.txt)（`StandaloneARSpeculator`），维护独立模型与草稿 KV Cache，完全不依赖目标隐藏状态；
- **EAGLE 与 MTP**：[`eagle/speculator.py`](evidence/upstream/vllm/eagle_speculator.py-L1-L18.txt)（`EagleSpeculator`）与 [`mtp/speculator.py`](evidence/upstream/vllm/mtp_speculator.py-L1-L63.txt)（`MTPSpeculator`），共同继承 `TargetDependentARSpeculator`，消费目标模型 `last_hidden_states`（EAGLE-3 另取多层 `aux_hidden_states`）并共享目标 `lm_head`；
- **N-gram 匹配**：[`ngram/speculator.py`](evidence/upstream/vllm/ngram_speculator.py-L20-L100.txt) 中的 `_ngram_scan_kernel` 直接在 GPU 上用 Triton 扫描每个请求的 token 历史，按“最长匹配 $n$ 优先、最右出现位置优先”提取草稿，无需任何神经网络权重。

#### 论文理想模型 vs 当前引擎实现的四处关键差异

1. **草稿分布缓存**：Leviathan 2023 与 Chen 2023 假设保留完整 $q(x)$；vLLM V1 默认 `draft_sample_method="greedy"` 用 one-hot 分布省掉 $[B, K, V]$ 读写带宽，仍保无损，按需开启 `probabilistic` 才写 `DraftLogitsCache`。
2. **接受率平稳性**：论文 Theorem 3.8 假设各位置接受率 $\alpha$ 独立同分布；线上往往位置越靠后条件接受率越低，因此必须盯紧 `Per-position acceptance rate`。
3. **非 i.i.d. 与扩展验证模式**：当前 vLLM `RejectionSampleMethod` 除标准 `"standard"` 外，还支持无损的块联合验证 `"block"`（Sun et al., 2024），以及**有损的**高熵延迟窗口 `"fly"` 和基准测试专用 `"synthetic"`——上线要求严格分布无损时必须确认使用 `"standard"` 或 `"block"`，切勿误开 `"fly"`。
4. **Prefill 与 Chunked Prefill 交互**：非末尾 prefill chunk 不会采样新 token，调度器通过 `_drafts_unused` 跳过不必要的草稿前向，避免在纯 prefill 步白耗算力。

---

## 5. 工程上怎样选择与验证

### 5.1 什么时候该开、什么时候该关？

结合 Roofline 模型与 vLLM 源码机制，可以把线上决策浓缩为四个可量化的判断条件：

1. **看批量与算术强度（最关键）**：
   - 在低并发（$B(\gamma + 1) \lesssim M^*$，典型如实时交互、单用户 Agent、代码补全、长思维链推理 $B \le 32$）时，目标校验几乎“搭顺风车”免费，投机解码可把单请求 ITL 压低 $1.5\times \sim 3\times$（取决于 $\alpha$ 与 $c$）。
   - 在离线批处理或高并发饱和集群（$B$ 已经把单步 Decode 推近甚至超过 $M^*$）时，固定 $\gamma$ 的投机解码会直接把吞吐拉低 $10\% \sim 40\%$ 以上！此时应配置 `num_speculative_tokens_per_batch_size`，随并发上升阶梯式降低 $K$，超过临界批量后自动降为 `0`。
2. **看上下文长度（KV 带宽摊薄效应）**：
   - 前文以纯权重访存算出 $M^* = 200$。如果业务请求上下文极长（例如每请求 KV Cache 达数百 MB，使得标准 Decode 连在大批量下都死死卡在 KV 带宽而非 Tensor Core 算力），由于并行校验 $\gamma + 1$ 个 query token 时可复读同一份历史 KV，**反转批量 $B_{\text{cross}}$ 会显著后移**（我们在练习二测试中验证了中等 KV 延迟反转、超长 KV 甚至可在 $B = 256$ 保持正收益的理论趋势）。但注意：超长上下文下 Attention 自身计算量与显存压力同步增长，真实反转点必须用目标硬件微基准压测标定。
3. **选草稿源的工程优先级**：
   - 若目标模型**自带官方 MTP 权重**（如 DeepSeek-V3 系列、Qwen3-Next／Qwen3.5 等）：优先启用 MTP，免维护外挂模型，接受率与成本比最均衡；
   - 若目标模型**有成熟 EAGLE／EAGLE-3 权重**：次优首选，极低 $c$ 且对任意高温度随机采样表现稳健；
   - 若业务是**代码补全／修改、RAG 摘录、结构化改写**且不想引入任何额外显存：优先试零参数的 N-gram／Suffix 解码；
   - 若以上皆无，再考虑同词表独立小草稿模型，并提前核对 `draft_model` 显存与 TP 切分开销。
4. **警惕四类隐蔽线上退化与 Bug**：
   - **采样参数不一致**：若草稿阶段用了和目标完全不同的温度或未同步语法掩码（structured output bitmask），会造成接受率骤降。
   - **KV 块预留引发额外抢占**：开启带 KV 的草稿器会为每条运行中请求额外预留 `num_lookahead_tokens` 对应块槽；若显存本就逼近水位线，反而会诱发抢占（preemption）抖动。
   - **CUDA Graph 维度膨胀**：若 `num_speculative_tokens_per_batch_size` 档位过多，会增加 CUDA Graph 捕获数量与启动显存；生产中通常只切 $3 \sim 4$ 档（例如 `[(1, 16, 4), (17, 48, 2), (49, 96, 1), (97, 256, 0)]`）。
   - **只看 `draft_acceptance_rate` 不看端到端 ITL／TPS**：如果草稿模型太大（$c$ 过高）或批量进入计算受限区，即使接受率高达 $75\%$，墙钟时间依然可能变慢！

### 5.2 证据与性能口径边界

为避免混淆不同层级的数据，本节将全部数值严格分层标注：

- **理论 Roofline 估算**：第 2 节与练习二中针对合成 14B BF16 模型（512 TFLOP/s、2560 GB/s）给出的 $M^* = 200$、理想加速比 $2.542\times$、反转批量 $B = 115$ 及大批量减速 $0.587\times$，均为**理想 Roofline 解析估算**，忽略了 kernel launch 延迟、AllReduce 通信、Attention 非线性项与 CUDA Graph padding 开销。
- **CPU 合成数值验证**：练习一与练习二的 Python 脚本在 macOS arm64 CPU（Python 3.12.16 纯标准库）上真实运行，用于验证拒绝采样分布等价性、错误基线偏差、KV 回滚不变量与 Roofline 解析模型，结果归档于 [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)。
- **论文原始 GPU 报告**：文中引用的 Chinchilla 70B（$2\times \sim 2.5\times$）、EAGLE LLaMA2-Chat 70B（$2.7\times \sim 3.5\times$）、DeepSeek-V3 MTP（$85\% \sim 90\%$ 接受率、约 $1.8\times$ TPS）均来自对应一手论文在其特定模型与硬件上的报告，不可直接外推到任意业务。
- **未执行项**：本节未在真实 GPU 上启动 vLLM 服务进程，未对真实大模型权重运行吞吐／ITL 端到端压测。

---

## 6. 代码练习

本节两道练习均仅依赖 Python 标准库，可在任意普通 CPU 环境直接运行。起始模板见 [code/exercises.py](code/exercises.py)，详细契约见 [code/README.md](code/README.md)。

### 练习一：实现无损修正拒绝采样、暴露错误重采样偏差并验证多步 KV 回滚

**目标**：从零实现投机解码最核心的验证逻辑，并从解析与 Monte-Carlo 两个维度证明分布无损，同时验证 KV Cache 回滚不变量。

**输入、输出与契约**（接口定义在 [code/exercises.py](code/exercises.py)）：
1. `residual_distribution(target_p, draft_q) -> tuple[float, ...]`：输入两个合法离散概率分布 $p, q$，返回归一化残差分布 $\operatorname{norm}(\max(0, p(x) - q(x)))$；若两者完全一致（总残差质量 $\le 10^{-15}$），返回全零元组。
2. `exact_marginal_distribution(target_p, draft_q, *, resample_mode="residual") -> ExactMarginalReport`：解析遍历所有 `(draft_token, accept/reject)` 路径，计算总接受率 $\beta$、总拒绝率 $1 - \beta$、输出边际分布 $P_{\text{out}}$、最大绝对误差 `max_abs_error` 与全变差距离 `total_variation_distance`。支持对比 `"residual"`（正确残差重采）与 `"naive_target"`（拒绝后直接从 $p$ 重采的常见错误实现）。
3. `verify_speculative_step(draft_tokens, target_probs, draft_probs, *, prefix_kv_len, rng, resample_mode="residual") -> StepVerificationResult`：对 $\gamma$ 个候选草稿顺序执行修正拒绝采样；全部通过时从 `target_probs[gamma]` 采 1 个奖励 token；记录本轮发射 token 序列、首次拒绝位置、临时 KV 长度 `prefix_kv_len + 1 + gamma`、回滚后有效 KV 长度及回滚槽位数。

**限制与验收条件**：
- 对非法分布（空序列、负概率、和不为 1、词表长度不一致）与非法 `target_probs` 长度（必须为 $\gamma + 1$）抛出 `ValueError`。
- 在 3-token 例子 $q = [0.6, 0.3, 0.1]$、$p = [0.4, 0.4, 0.2]$ 及 one-hot 贪心草稿 $q = [1.0, 0.0, 0.0]$ 下，`"residual"` 模式解析误差必须满足 `max_abs_error < 1e-12`；`"naive_target"` 模式必须精确暴露 `[0.48, 0.38, 0.14]` 偏差。
- 多步校验每次严格满足 `rolled_back_kv_slots == num_rejected_drafts` 与 `kv_len_after == prefix_kv_len + 1 + num_accepted_drafts`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

**核心思路**：
- 解析验证直接按两条互斥事件求和：接受路径对 token $x$ 贡献 $q(x)\min(1, p(x)/q(x)) = \min(p(x), q(x))$，总拒绝概率 $1 - \beta$ 按 `fallback` 分布（残差 $p'$ 或错误的 $p$）再分配。
- 多步验证按 `query_len = 1 + gamma` 模拟目标前向的临时 KV 写入，遇到首个拒绝位置 $j$ 时立刻截断并按残差重采修正 token，回滚槽位数恰好为 `gamma - j`（与 vLLM `input_batch.py` 的 `computed_delta = query_len - num_rejected` 完全对应）；若循环走完未拒绝，则从 `target_probs[gamma]` 采样奖励 token，`num_rejected = 0`。

**执行命令**：
```bash
cd wiki/04-inference-serving/09-speculative-decoding-verification
python3 -m unittest discover -s code -p 'test_*.py' -v
python3 code/run_answers.py --output-dir evidence/runs/cpu
```

**实测 CPU 结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，Python 3.12.16，macOS arm64）**：

| 实验项 | 模式 | 输出分布（或 Step-2 分布） | 相对真实 $p$ 最大误差 / TV 距离 | 结论 |
| --- | --- | --- | --- | --- |
| 3-token 解析验证（$q=[0.6,0.3,0.1]$） | `residual` | `[0.4, 0.4, 0.2]` | `max_err = 5.55e-17` / `TV = 2.78e-17` | 机器精度级精确无损 |
| 3-token 解析验证（同上） | `naive_target` | `[0.48, 0.38, 0.14]` | `max_err = 0.0800` / `TV = 0.0800` | token `0` 过采样 $+0.08$，严重有偏 |
| one-hot 贪心草稿（$q=[1.0,0.0,0.0]$） | `residual` | `[0.4, 0.4, 0.2]` | `max_err = 5.55e-17` / `TV = 4.16e-17` | 接受率降为 $0.4$，但分布仍严格无损 |
| 单位置 20 万次 Monte-Carlo | `residual` | `[0.4013, 0.3998, 0.1990]` | `TV = 0.00128`（接受率 `0.8015`） | 与目标 $p$ 吻合 |
| 单位置 20 万次 Monte-Carlo | `naive_target` | `[0.4802, 0.3805, 0.1393]` | `TV = 0.08019` | 与有偏解析解 `[0.48, 0.38, 0.14]` 高度一致 |
| 3-token 马尔可夫链多步（$\gamma=3$，2 万条序列） | `residual` | Step-2 `[0.2958, 0.3983, 0.3060]`（真实 `[0.3, 0.4, 0.3]`） | `Step-1 TV = 0.00135` / `Step-2 TV = 0.00595` | 平均每步推进 `3.093` token、奖励触发率 `57.68%`、平均回滚 `0.907` KV 槽位 |
| 同上马尔可夫链多步 | `naive_target` | Step-2 `[0.3450, 0.4145, 0.2406]` | `Step-1 TV = 0.08415` / `Step-2 TV = 0.05945` | 偏差沿自回归链持续传递 |

**边界条件与常见错误**：
1. **$p = q$ 除零陷阱**：当两个分布完全相等时，$\sum \max(0, p - q) = 0$，直接归一化会触发 `ZeroDivisionError`；需显式判断残差质量 $\le 10^{-15}$ 并返回零向量（此时接受率恒为 $1$，不会进入残差分支）。
2. **`q[x] == 0` 的除法保护**：若调用方传入草稿概率为 0 的候选（例如外部强行校验某个非法 token），应直接令接受率为 0 而不是 `p[x] / 0.0`。
3. **KV 回滚差一（off-by-one）错误**：目标前向计算了 `[last_confirmed, d_0, ..., d_{gamma-1}]` 共 `1 + gamma` 个槽位；即使 $d_0$ 被拒绝（`num_accepted = 0`），`last_confirmed` 的槽位仍有效，因此回滚的是 `gamma` 个而非 `1 + gamma` 个！新采出的修正 token 尚未算 KV，留待下一步作为新的 `last_confirmed` 写入。

</details>

---

### 练习二：实现投机解码加速比分析器、批量 Roofline 拐点求解与动态 $K$ 调度生成

**目标**：建立从理想 Theorem 3.8 到多批量 Roofline 性能边界的分析工具，定位投机解码由“加速”翻转为“减速”的精确临界批量，并自动合成兼容 vLLM `num_speculative_tokens_per_batch_size` 格式的动态调度表。

**输入、输出与契约**（接口定义在 [code/exercises.py](code/exercises.py)）：
1. `expected_tokens_per_step(alpha, gamma) -> float`：计算 $\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$（精确处理 $\alpha = 1$ 和 $\gamma = 0$）。
2. `ideal_speedup(alpha, gamma, cost_ratio) -> float`：计算 Theorem 3.8 理想加速比 $\frac{\mathbb{E}[\#\text{tokens}]}{\gamma c + 1}$。
3. `optimal_gamma_ideal(alpha, cost_ratio, max_gamma=16) -> tuple[int, float]`：在 $\gamma \in \{0, \dots, \text{max\_gamma}\}$ 中寻找使理想加速比最大的 $(\gamma^*, S^*)$；当所有 $\gamma \ge 1$ 均不如基线时返回 `(0, 1.0)`。
4. `evaluate_batch_speedup(spec, batch_size, gamma, alpha) -> BatchSpeedupPoint`：基于 `HardwareModelSpec`（目标参数量、每参数字节数、有效峰值 TFLOP/s、有效 HBM 带宽 GB/s、草稿参数比例、可选每请求 KV 字节数）分别按 Roofline $\max(T_{\text{mem}}, T_{\text{comp}})$ 计算标准 Decode（$M = B$）、目标并行校验（$M = B(\gamma + 1)$）与 $\gamma$ 步草稿（每步 $M = B$）耗时，返回瓶颈状态（`memory_bound`／`compute_bound`）、有效加速比与系统吞吐。
5. `build_dynamic_sd_schedule(spec, alpha, max_batch_size, max_gamma=8) -> list[tuple[int, int, int]]`：对每个 $B \in [1, B_{\max}]$ 搜索最优 $K^*(B) \in [0, \gamma_{\max}]$，合并相邻相同 $K$ 的区间，输出以 $B = 1$ 起步、连续非重叠的 `[(range_start, range_end, K), ...]`。

**限制与验收条件**：
- 在合成 14B BF16 参考规格（有效算力 512 TFLOP/s、有效带宽 2560 GB/s、权重拐点 $M^* = 200$ tokens、$c = 0.05$）下，$\alpha = 0.75, \gamma = 4$ 须在 $B \le 40$ 精确复现 Theorem 3.8 加速比 $2.542\times$，在 $B = 115$ 首次跌破 $1.0\times$，在 $B = 256$ 进入双计算受限并严格低于理论天花板 $\mathbb{E}[\#\text{tokens}]/(\gamma + 1) \approx 0.610\times$。
- 动态调度表必须满足：首个区间从 `1` 开始、末尾区间到 `max_batch_size` 结束、区间严格首尾相连不重叠，且 $K$ 随 $B$ 增大单调递减直至大批量降为 `0`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

**推导与解析反转点核对**：
在参考规格（$N = 14\text{B}$、BF16 2 bytes/param、$T_{\text{mem}} = 10.9375\text{ ms}$、$M^* = 200$ tokens、草稿比 $c = 0.05$）且 $\alpha = 0.75, \gamma = 4$ 时：
- 单轮期望产出 $\mathbb{E}[\#\text{tokens}] = \frac{1 - 0.75^5}{0.25} = 3.05078125$；
- 当 $B \le 40$ 时，$5B \le 200$，目标校验访存受限（$T_{\text{verify}} = T_{\text{mem}}$），草稿总耗时 $4 \times 0.05 T_{\text{mem}} = 0.20 T_{\text{mem}}$，有效加速比恒为 $3.05078125 / 1.20 = 2.5423\times$；
- 当 $40 < B \le 200$ 时，基线仍访存受限（$T_{\text{base}} = T_{\text{mem}}$），但校验进入计算受限（$T_{\text{verify}} = \frac{5B}{200} T_{\text{mem}}$），草稿仍访存受限（$0.20 T_{\text{mem}}$）。令有效加速比 $< 1$：
  $$\frac{5B}{200} + 0.20 > 3.05078125 \implies B > \frac{2.85078125 \times 200}{5} = 114.03125$$
  故精确反转批量为 **$B = 115$**！

**实测 CPU 运行结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，属于理论 Roofline 解析估算，非 GPU 实测）**：

| 批量 $B$ | 校验 token 数 $5B$ | 基线耗时 / 瓶颈 | 校验耗时 / 瓶颈 | 草稿总耗时 | 有效加速比 | 基线吞吐 (tok/s) | 投机吞吐 (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `5` | `10.94 ms` / 访存 | `10.94 ms` / 访存 | `2.19 ms` | **`2.542×`** | `91.4` | `232.4` |
| `40` | `200` | `10.94 ms` / 访存 | `10.94 ms` / 访存 | `2.19 ms` | **`2.542×`** | `3,657.1` | `9,297.6` |
| `64` | `320` | `10.94 ms` / 访存 | `17.50 ms` / 计算 | `2.19 ms` | **`1.695×`** | `5,851.4` | `9,917.5` |
| `96` | `480` | `10.94 ms` / 访存 | `26.25 ms` / 计算 | `2.19 ms` | **`1.173×`** | `8,777.1` | `10,298.9` |
| `128` | `640` | `10.94 ms` / 访存 | `35.00 ms` / 计算 | `2.19 ms` | **`0.897×`（减速）** | `11,702.9` | `10,500.8` |
| `200` | `1000` | `10.94 ms` / 访存 | `54.69 ms` / 计算 | `2.19 ms` | **`0.587×`（减速）** | `18,285.7` | `10,728.0` |
| `256` | `1280` | `14.00 ms` / 计算 | `70.00 ms` / 计算 | `2.80 ms` | **`0.587×`（减速）** | `18,285.7` | `10,728.0` |

可以注意到，$B = 200$ 与 $B = 256$ 两行的基线吞吐与投机吞吐完全相同，这是因为到达 $M^* = 200$ 后基线、目标校验与草稿全部被 Tensor Core 峰值算力封顶，继续扩大批量只会等比例拉长单步延迟而不再增加总吞吐，加速比稳定锁死在 $0.587\times < 3.0508 / 5 = 0.610\times$。

自动合成的 vLLM 兼容动态调度表（$\alpha = 0.75, \gamma_{\max} = 8$）：
`[(1, 25, 7), (26, 29, 6), (30, 34, 5), (35, 43, 4), (44, 57, 3), (58, 85, 2), (86, 169, 1), (170, 256, 0)]`

注意一个极具启发性的细节：在每个切换点附近，$B \cdot (K + 1)$ 都紧贴着硬件拐点 $M^* = 200$（例如 $25 \times 8 = 200$、$40 \times 5 = 200$、$50 \times 4 = 200$），而且即使固定 $K = 4$ 在 $B = 115$ 就开始亏损，动态降到 $K = 1$ 后直到 $B = 169$ 仍有正收益，到 $B \ge 170$ 才彻底关闭投机（$K = 0$）。

**需要额外硬件验证的结论**：真实 GPU 上存在 kernel launch 固定开销、非均匀序列长度引起的 Attention 负载不均、MoE 路由激活专家数随 $B(\gamma + 1)$ 扩张（对 MoE 模型而言，多 token 校验可能同时激活更多专家权重，使访存量本身也上升！），因此生产配置 `num_speculative_tokens_per_batch_size` 必须以目标模型与卡型上的实测吞吐／ITL 曲线校准，本分析器提供的是精确的结构洞察与初始搜索区间。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么投机解码说自己“数学上完全无损”，那如果草稿猜得很烂、接受率只有 $10\%$，输出质量会变差吗？ | 不会变差，只会变慢。修正拒绝采样对**任意**草稿分布 $q$ 都恒满足 $P_{\text{out}}(x) = \min(p, q) + \max(0, p - q) = p(x)$，与 $q$ 的好坏无关；$q$ 越差只是总接受率 $\beta = \sum \min(p, q)$ 越低、绝大多数步在第 0 位就被拒并回退到残差采样，单步产出退化到接近 1 个 token，白付了草稿开销和额外校验算力。 |
| **基础解释** | 拒绝采样里如果拒绝后直接按目标分布 $p(x)$ 重采样，具体错在哪里？会偏向哪类 token？ | 会严重破坏分布无损性。凡是草稿高估的 token（$q(x) > p(x)$），在接受分支已经拿满了全部目标概率 $p(x)$，直接按 $p(x)$ 重采等于给它们额外增加 $(1 - \beta)p(x)$，导致草稿偏爱的 token 被系统性过采样，而 $q(x) < \beta p(x)$ 的目标偏爱 token 被系统性欠采样。 |
| **实现分析** | 为什么 vLLM 默认把 `draft_sample_method` 设为 `"greedy"` 而不是保存完整草稿分布 `"probabilistic"`？在 `temperature > 0` 时这样还无损吗？ | 仍然严格无损。`greedy` 等价于把草稿分布视作在候选 $d$ 处的 one-hot 分布 $q(d)=1$，接受率为 $p(d)$，残差分布恰好退化为“把被拒草稿 $d$ 的目标 logit 置为 $-\infty$ 后按目标分布重采样”（见 `rejection_sampler_utils.py#L1000-L1004`）。这样省去了 $[B, K, V]$ 草稿 logits 的显存与带宽；缺点是高温度平坦分布下接受率低于完整分布草稿。 |
| **实现分析** | 草稿在第 $j$ 位被拒时，目标模型和草稿模型的 KV Cache 分别怎么处理？会不会污染 Prefix Cache？ | 目标前向对 `query_len = 1 + K` 个位置写入了临时 KV，被拒后通过 `num_computed_tokens -= num_rejected`（或 GPU 侧 `computed_delta = query_len - num_rejected`）把有效长度回退到 `L + 1 + j`，下轮直接从逻辑位置 `L + 1 + j` 覆写无效槽位，无需清零物理块。Prefix Cache 登记时以已确认的 `request.num_tokens` 封顶，不会把未校验草稿块放进共享前缀池；带 KV 的草稿器同步接收 `num_rejected` 回退自身位置。 |
| **方案选择** | 线上从 $B = 8$ 压测到 $B = 128$ 时，发现开了投机解码后吞吐反而比不开低了 $20\%$，怎么解释和改造？ | 当 $B(K + 1)$ 越过 GPU 算术强度拐点 $M^*$ 后，校验转入计算受限，消耗 $(K + 1)\times$ 算力却只能换回 $< (K + 1)$ 个有效 token（在双计算受限区加速比严格低于 $\mathbb{E}[\#\text{tokens}]/(K + 1) < 1$）。改造手段是按实测批量曲线配置 vLLM 的 `num_speculative_tokens_per_batch_size` 动态缩减 $K$，并在高并发饱和区自动降到 `0`。对 MoE 模型还要额外检查校验多 token 是否放大了单步激活的专家权重访存量。 |
| **排障验证** | 线上开启投机解码后，看哪些指标才能快速判断瓶颈在“接受率太低”、“草稿太慢”还是“批量算力饱和”？ | 按三步排查：（1）先看 vLLM 日志／Prometheus 的 `mean_acceptance_length` 与 `Per-position acceptance rate`，若第 0 位接受率就低或逐位断崖下跌，检查草稿权重版本、tokenizer／chat template 一致性、采样温度／structured output 掩码或业务分布漂移；（2）若接受率正常（如平均推进 $> 2.5$）但单步总延迟仍涨，拆分 profile 目标前向时间 vs `speculator.propose` 时间，判断是草稿步数过多导致 $c$ 偏高，还是并发批量推高了目标校验耗时；（3）若出现频繁抢占，检查 `num_lookahead_tokens` 额外 KV 预留是否压垮了显存余量。 |

---

## 8. 适用范围与延伸

### 简化假设与未验证边界

- **教学模型简化**：本节 Roofline 推导假设稠密模型权重访存固定且忽略 kernel launch、TP AllReduce 通信、Attention 随上下文长度的二次计算项以及 CUDA Graph padding；对 MoE 架构而言，并行校验 $B(\gamma + 1)$ 个 token 会增加单步路由命中的专家数量，导致 HBM 权重读取量随 $\gamma$ 同步增大，实际加速拐点会早于稠密模型。
- **未涵盖的进阶变体**：本节聚焦单链草稿（chain drafting）与逐位标准拒绝采样；基于树状注意力（Tree Attention）并行验证多条候选分支的方案（如 Medusa、EAGLE-2 动态树、Sequoia），以及无损块验证（Block Verification，Sun et al. 2024）和有损高熵跳过验证（FLy），仅在源码对比处点明边界，留待后续专题展开。
- **未执行的实测项**：本节所有可执行验证均在 CPU 合成环境完成，未在真实 GPU 集群上测量特定模型与引擎版本的端到端 ITL／吞吐与显存峰值。

### 常见误区速览

1. **误区一：“草稿越长（$\gamma$ 越大）越快”**——$\mathbb{E}[\#\text{tokens}]$ 上界被 $\frac{1}{1-\alpha}$ 锁死，过大的 $\gamma$ 只会线性拉长草稿耗时并提前撞上 Roofline 计算天花板。
2. **误区二：“投机解码既降延迟又永远提吞吐”**——低批量下延迟与吞吐双赢；高批量计算受限区不仅不提吞吐，还会因被拒 token 浪费算力而大幅拉低吞吐。
3. **误区三：“拒绝后直接从目标分布重采就行”**——会系统性过采样草稿高估的 token、破坏分布无损性，必须从归一化残差分布 $\operatorname{norm}(\max(0, p - q))$ 重采样。

### 前置回顾与延伸阅读

- **前置小节**：[02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md) · [04.01 Prefill／Decode 与 KV Cache 复用](../01-prefill-decode-kv-cache/README.md) · [04.04 Continuous Batching 与请求调度](../04-continuous-batching-scheduling/README.md)
- **延伸方向**：如果单请求权重访存本身仍嫌过慢，可以将投机解码与权重量化（W4A16／FP8，见 [第 8 章：模型量化原理、算法与工程落地](../../08-quantization/README.md)）组合——权重量化缩小 $W_{\text{bytes}}$，但会同步降低硬件 token 拐点 $M^*$，二者叠加时需重新标定动态 $K$ 曲线。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
