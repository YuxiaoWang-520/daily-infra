---
title: "从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "10-post-training-and-rl-infra"
section: "01"
article_id: "10.01"
topics: [post-training, rlhf, sft, dpo, ppo, grpo, verl, actor-critic, rollout]
prerequisites: ["04.01", "05.03", "06.01", "07.03"]
source_checked_at: "2026-12-02T15:27:22+08:00"
---

# 从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？

<!-- textbook-nav -->
> 所属章节：[第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）](../README.md) ｜ 本节编号：`10.01` ｜ 发布日期：`2026-12-02`
> 上一节：无（本章首节） ｜ 下一节：[Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：预训练、SFT 和 DPO 之所以能用“单一训练引擎 + 静态数据加载器”的同构循环跑通，是因为训练样本全部事先落在磁盘上、整步只有计算密集型前反向 GEMM；而在线 RL（PPO／GRPO）把**“由当前策略实时自回归采样（Rollout）→ 奖励打分／验证 → 锚点与参考对数概率重算 → 优势估计 → 策略（与价值）更新 → 跨引擎权重同步”**焊进了每一个优化步里。这一变化同时打破了显存模型（4 模型 PPO 将 70B 静态模型状态从 `16P` 拉升至 `36P`，即 2.25 倍 SFT；GRPO 取消 Critic 与神经 RM 后将其精确砍半回 `18P`，但把显存和算力压力转嫁到了 $G$ 路 Rollout 的 KV Cache 与长尾 Decode）和执行引擎假设（访存受限的推理引擎与算力受限的训练引擎必须在同一步内交替接力并防数值失配）。读完本节，你将能亲手算清 GRPO／PPO／DPO 的核心公式与梯度边界、盘点 7B／70B 集群的显存与步时账本，并看懂 `verl` V1 同步训练器的真实多角色编排源码。

---

## 1. 从一个真实场景开始

假设你刚在 64 张 80 GiB H100 上跑完 70B 模型的全参 SFT（有监督微调）：代码就是一个标准的 PyTorch／FSDP 或 Megatron 训练循环，读一批离线 `(prompt, response)`，一次 `forward -> backward -> optimizer.step()` 约 **5.18 秒**，静态模型状态每卡仅占 **16.30 GiB**（[06.01 训练显存账本：参数、梯度、状态与激活](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md)、[05.03 FSDP／ZeRO 参数、梯度与优化器分片](../../05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md)），集群 MFU 稳定在 40% 以上。

现在业务进入后训练对齐与推理强化阶段，你把同一个 70B 模型分别切到 DPO、PPO 和 GRPO，立刻撞上三个完全超出传统训练引擎经验的工程冲击：

1. **换到 4 模型 PPO 后，32 卡集群直接 OOM**：同样是 70B 模型，在 32 张 80 GiB H100 上跑 SFT 每卡静态状态只要 `32.60 GiB`，换到经典 4 模型 PPO（Actor + Critic + Reference + Reward Model）且不做卸载时，光静态参数／梯度／优化器状态就暴涨到 **73.34 GiB/GPU**，再加上 Rollout KV Cache（`3.12 GiB/GPU`），每卡只剩 **3.53 GiB** 留给激活值、通信缓冲和 PyTorch 内存碎片，第一步前向尚未结束就触发 OOM。
2. **换成无 Critic 的 GRPO 救回了一半显存，单步耗时却暴涨 25—50 倍**：砍掉 Critic 和独立 Reward Model 后，70B 静态模型状态从 `2,346.93 GiB` 精确砍半到 `1,173.47 GiB`（与在线 Ref 的 DPO 相同）；但每条 Prompt 需要在线采样 $G = 8$ 条推理轨迹，在 64 卡上跑一次同步更新居然要 **175.60 秒**（SFT 的 34 倍），Profiler 里 **62.5%** 的时间全耗在生成阶段（Rollout），而且后半段几乎所有 GPU 都在干等某几条长达 6,144 token 的“长尾思考链”吐完 `<EOS>`。
3. **想省掉一次前向直接复用推理引擎吐出的 `rollout_log_probs`，训练突然发散**：既然 vLLM／SGLang 采样时顺手就能返回每个生成 token 的对数概率，为什么 `verl` 默认还要让 FSDP／Megatron 训练引擎把整批轨迹再前向算一遍 `old_log_prob`？一关掉重算，原本平稳的策略熵和 KL 曲线开始抖动，甚至出现训练崩塌。

这三个现象并非彼此孤立的调参事故，而是后训练从离线学习跨越到在线强化学习时的结构性拐点。本节围绕唯一主问题展开：

> **本节主问题**：从 SFT、DPO 演进到在线 RL（PPO、GRPO），算法目标的哪些改变迫使后训练系统放弃单一训练循环，重构为包含推理引擎、训练引擎、多模型状态与跨引擎同步的多角色协同架构？

---

## 2. 先补齐必要基础

我们先不急着堆术语表，而是顺着“训练样本从哪来、更新需要谁打分、每步要驻留几份权重”这条最朴素的线索，一层层把四个后训练范式拆清楚。

### 2.1 四种后训练范式的本质差异：谁在产生数据，谁在提供学习信号？

假设当前任务是让语言模型解一道数学题 $x$。

1. **SFT（Supervised Fine-Tuning，有监督微调）**：
   - 数据集里已经提前准备好了标准答案 $y^*$。
   - 模型要做的事与预训练完全同构：把拼接好的 `(x, y*)` 一次性喂进训练引擎，用因果掩码并行算出所有 response 位置的交叉熵损失 $\mathcal{L}_{\text{SFT}} = -\sum_t \log \pi_\theta(y^*_t \mid x, y^*_{<t})$，反向传播更新一份参数 $\theta$。
   - **系统特征**：数据完全静态离线（off-policy 模仿学习），全集群只维护 **1 份可训练模型**，没有自回归逐 token 生成，也没有外部打分器。

2. **DPO（Direct Preference Optimization，直接偏好优化）**：
   - 人类标注有时很难直接写出完美答案，但很容易对两条已有回答分出高下：给定同一个问题 $x$，离线数据集中有一条更好回答 $y_w$（chosen／winner）和一条较差回答 $y_l$（rejected／loser）。
   - Rafailov 等人（NeurIPS 2023，[arXiv:2305.18290](https://arxiv.org/abs/2305.18290)）证明：在带 KL 散度约束的 RLHF 目标下，最优策略与隐式奖励函数存在闭式解析关系，可以把奖励函数直接改写成当前策略 $\pi_\theta$ 与冻结参考模型 $\pi_{\text{ref}}$（通常是 SFT 起点模型）的对数概率比：
     $$r_\theta(x, y) = \beta \log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
     将 $r_\theta(x, y_w) - r_\theta(x, y_l)$ 代入 **Bradley-Terry 成对偏好模型**后，难以计算的配分函数 $\beta \log Z(x)$ 恰好在相减时抵消，得到纯离线损失（原文 Eq. 7）：
     $$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)\sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
     其中 $\sigma(z) = 1 / (1 + e^{-z})$ 为 Sigmoid 函数，$\beta > 0$ 控制偏离参考策略的惩罚力度。
   - **系统特征**：**依然是离线单循环**！不需要在线生成（零 Rollout），只需要在每个微批里把 $y_w$ 和 $y_l$ 成对喂入可训练策略模型 $\pi_\theta$（算力翻倍），并查询一次冻结的 $\pi_{\text{ref}}$。如果数据集固定且磁盘空间充足，甚至可以在训练开始前**离线预计算并缓存**全部 $\log \pi_{\text{ref}}(y_w \mid x)$ 与 $\log \pi_{\text{ref}}(y_l \mid x)$，训练期显存直接退化回与 SFT 相同的 `16P`。

> **自然疑问**：既然 DPO 这么省事，为什么大模型做复杂推理（数学、代码、多步 Agent）时还要咬牙引入昂贵的在线 RL？
> 因为 DPO 只能被动消费静态离线样本（off-policy）：当策略 $\pi_\theta$ 更新几十步后，它自己生成的新回答分布已经远离离线数据集里的 $(y_w, y_l)$，模型不知道自己当下刚犯的错错在哪里。要想让模型“自己尝试解题 → 当场判对错 → 强化对的路径、抑制错的路径”，就必须切入 **On-Policy（在线策略）RL**。

3. **经典四模型 PPO（Proximal Policy Optimization，近端策略优化）**：
   - Ouyang 等人在 InstructGPT（NeurIPS 2022，[arXiv:2203.02155](https://arxiv.org/abs/2203.02155)）中将 Schulman 等人的 PPO（[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)）引入 LLM 对齐，一套标准在线 RLHF 步同时牵涉 **4 个模型角色**：
     - **Actor（策略模型 $\pi_\theta$，可训练）**：先扮演“考生”，逐 token 自回归生成回答 $y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$（这一步叫 **Rollout**）；随后再扮演“学员”，根据反馈做反向传播更新权重。
     - **Reward Model（奖励模型 $r_\phi$，冻结推理）**：扮演“阅卷老师”，读完 `(x, y)` 后给出标量偏好总分（通常打在回答的最后一个有效 token 上）。
     - **Reference Policy（参考模型 $\pi_{\text{ref}}$，冻结推理）**：扮演“防跑偏锚点”（通常是 SFT 模型），输出每个 token 的参考对数概率 $\log \pi_{\text{ref}}(y_t \mid x, y_{<t})$，通过 **KL 惩罚**防止 Actor 为讨好不完美的 Reward Model 而输出乱码或模板化废话（即 **Reward Hacking**）。
     - **Critic（价值模型 $V_\psi$，可训练）**：扮演“逐步骤估分器”。只靠整句末尾一个总分，很难判断中间哪一步推理写得好、哪一步写歪了，导致策略梯度方差极大；Critic 为每个中间位置 $t$ 预测“从当前前缀出发最终能拿多少分” $V_\psi(s_t)$，配合 **GAE（广义优势估计）**算出每个 token 超出预期的**优势（Advantage $\hat{A}_t$）**。代价极其沉重：**Critic 通常与 Actor 同等参数量，同样需要维护完整的权重、梯度与 AdamW 优化器状态**！

4. **GRPO（Group Relative Policy Optimization，组相对策略优化）**：
   - Shao 等人在 DeepSeekMath（[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)，Section 4.1）提出了一个改变后训练系统格局的思路：**既然 Critic 的核心作用只是提供一个降方差的基线（baseline）来判断“这次回答比平均水平好还是差”，为什么不干脆对同一个问题 $x$ 让 Actor 平行做 $G$ 遍（例如 $G = 4, 8, 16$），直接拿组内平均分当基线？**
   - 组内 $G$ 条轨迹分别经由验证器（数学答案比对／代码单测沙箱等 **Rule Verifier**，或可选的 RM）打分得到 $\{r_1, \dots, r_G\}$，每条轨迹共享同一个组内标准化优势：
     $$\hat{A}_{i,t} = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
   - **系统后果**：**彻底消灭了可训练的 Critic 网络**！如果奖励由 CPU 规则验证器给出（数学／代码推理场景），连神经 Reward Model 也一并省去。70B 模型的静态模型状态从 4 模型 PPO 的 `36P` 瞬间腰斩到 `18P`（仅保留可训练 Actor `16P` + 冻结 Ref `2P`）；但与此同时，每个优化步的 Rollout 生成量放大了 $G$ 倍，把系统瓶颈彻底推向了高并发推理引擎！

下面用一张总表对照四个范式的角色与系统特征（后续第 3.3 节会逐项算出具体 GiB 和秒数）：

| 维度 | SFT | DPO | PPO（4 模型 RLHF） | GRPO（规则验证器） |
| --- | --- | --- | --- | --- |
| 数据来源 | 静态离线 `(x, y*)` | 静态离线 `(x, y_w, y_l)` | **在线自回归 Rollout**（$G=1$） | **在线 $G$ 路 Rollout**（$G \in \{4, 8, 16\}$） |
| 可训练模型（`16P`／份） | 1（Policy） | 1（Policy） | **2（Actor + Critic）** | 1（Actor，**无 Critic**） |
| 冻结推理模型（`2P`／份） | 0 | 1（Ref，可离线预计算） | **2（Ref + RM）** | 1（Ref；验证器在 CPU） |
| 总静态状态（无卸载） | `16P` | `18P`（预计算为 `16P`） | **`36P`（2.25× SFT）** | **`18P`（较 PPO 降 50%）** |
| KL 约束位置 | 无 | 隐含在闭式损失 $\beta$ 中 | 常见加在逐 token reward（`use_kl_in_reward`） | 直接作可微 $k_3$ KL Loss 加在目标函数（`use_kl_loss`） |
| 核心执行引擎 | 单一训练引擎 | 单一训练引擎 | **推理引擎 + 训练引擎 + 权重同步** | **推理引擎 + 训练引擎 + 权重同步** |
| 核心瓶颈 | 训练计算（MFU） | 训练计算（2× 序列） | 静态显存墙 + 低批 Rollout Decode | $G$ 路 KV Cache 墙 + 长尾同步 Rollout |

### 2.2 为什么在线 RL 不能只用训练引擎顺手做 `model.generate()`？

初学者常有一个非常合理的直觉：**Actor 权重本来就在 FSDP／Megatron 训练引擎里，为什么不直接调用 `actor.generate()` 采样，非要大费周章引入 vLLM／SGLang 推理引擎，再忍受跨引擎权重同步和显存切换的折磨？**

把 [04.01 Prefill／Decode 与 KV Cache 复用](../../04-inference-serving/01-prefill-decode-kv-cache/README.md) 和 [05.03 FSDP／ZeRO 参数、梯度与优化器分片](../../05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md) 放在一起对比，答案瞬间明朗——**Rollout Decode 与训练前反向对 GPU 硬件和并行拓扑的要求截然相反**：

1. **计算形态相反（访存受限 vs 算力受限）**：
   - 训练阶段已知完整序列，所有 $B \cdot G \cdot S$ 个 token 并行送入大矩阵乘（GEMM），加上 Sequence Packing（[07.03 变长序列分桶、packing 与损失分母](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md)），算术强度轻松超过 H100 的 Roofline 拐点，目标是在高 MFU 下喂饱 Tensor Core。
   - Rollout 的 Decode 阶段必须一个 token 接一个 token 顺序吐字，每吐 1 个 token 都要把整份 70B 权重（`140 GB`）和全部活跃 KV Cache 从 HBM 完整搬一遍；没有 Continuous Batching、PagedAttention、Prefix Caching 和 CUDA Graph 的原生训练框架跑 `generate()`，吞吐往往比专用推理引擎慢 **5—20 倍**。
2. **并行切分策略相反（FSDP 通信风暴 vs 低 TP 高 DP 推理）**：
   - 训练 70B 模型常用 FSDP（ZeRO-3）或 Megatron 3D 并行把权重切碎到 64 张卡上。如果在 ZeRO-3 分片状态下逐 token Decode，**每生成 1 个 token、每一层 Transformer 都要触发一次跨卡 `AllGather` 拼回完整权重**——生成 2,048 个 token × 80 层就是超过 16 万次跨节点集合通信！
   - 相反，推理引擎只需要常驻 1 份 BF16 权重（70B 仅 130.39 GiB），在 64 卡集群上可以拆成 **16 个独立的 `TP=4` 推理副本**（机内 NVLink 做 TP，跨副本零通信数据并行），再把同一条 Prompt 的 $G$ 路轨迹调度到同一个副本上共享 Prefix KV Cache！
3. **显存生命周期冲突**：
   - 推理引擎需要把显存剩余空间几乎全部预分配给 Paged KV Cache 池；而训练引擎需要把显存让给梯度、优化器状态和反向激活值。如果两套引擎粗暴常驻同一批卡且互不让位，就会互相挤爆 HBM——这正是下一节 [10.02 Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) 以及后续 `10.03`（跨引擎参数高效同步）的核心主题，也是 HybridFlow／`verl` 设计 `sleep_replicas` 与 3D-HybridEngine Resharding 的根本原因。

### 2.3 为什么推理引擎已经算出 `rollout_log_probs`，训练引擎通常还要重算 `old_log_prob`？

这是在线 RL 工程里最隐蔽的“双引擎陷阱”之一：**训练-推理数值失配（Train-Inference Mismatch）**。

在 PPO／GRPO 策略更新中，重要性采样比率定义为：
$$r_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})} = \exp\bigl(\log \pi_\theta - \log \pi_{\text{old}}\bigr)$$
从纯数学看，刚同步完权重的推理引擎（$\pi_{\text{rollout}}$）与更新前的训练引擎（$\pi_{\text{old}}$）拥有**完全相同的参数张量**。但落到 GPU 硬件执行时，两者算出的 token 对数概率却**并不逐 bit 相等**：

- **算子与精度路径不同**：推理引擎（vLLM／SGLang）使用 PagedAttention、量化或融合 Decode Kernel、动态变长批大小与特定矩阵归约顺序；训练引擎（FSDP／Megatron）使用 FlashAttention 变长打包、不同的矩阵分块形状与 TP 归约顺序，且可能在 `lm_head`／`softmax` 使用 FP32 累加。
- **采样器截断与温度差异**：推理侧常有 top-p／top-k 过滤或不同并行切分下的 BF16 舍入漂移。
- **单步更新的直接后果**：如果在第 1 个 mini-batch 更新前（此时 $\theta$ 尚未改动一步！）直接拿推理侧的 `rollout_log_probs` 当 `old_log_prob`，那么第一步计算 $r_t(\theta)$ 时，本应严格等于 `1.0000` 的概率比会出现非零偏差（在低概率长尾 token 上甚至可能漂出 `[0.8, 1.2]` 触发误裁剪，或造成 PPO 代理梯度与真实策略梯度方向扭曲，引发熵崩塌）。

因此，工业界框架（包括本文第 4 节核验的 `verl`）默认采用 **Decoupled Mode（三策略解耦模式：$\pi_{\text{rollout}}$、$\pi_{\text{old}}$、$\pi_\theta$）**：Rollout 结束后，先由**训练引擎本身**关闭梯度跑一遍前向，产出严格同构、同算子的近端锚点 `old_log_prob`（确保首步更新前 $\log \pi_\theta - \log \pi_{\text{old}} = 0$、$r_t \equiv 1$），同时按需记录 `rollout_log_probs` 来计算训练-推理漂移监控与重要性采样纠偏权重（`rollout_is_weights`）。我们在第 3.3 节和练习二里会实测算出：在 70B 长尾 GRPO 中，重算 `old_log_prob` 只占整步耗时的 **6.6%**，却能换来极高的数值稳定性！

---

## 3. 用具体例子走一遍

下面我们用三组可逐行手算的小规模数值，彻底把算法公式、裁剪梯度和 70B 集群显存／步时账本打通。所有数字均已通过本节 [answers.py](code/answers.py) 在 CPU 上精确复算并归档至 [results.json](evidence/runs/cpu/results.json)。

### 3.1 手算一遍 GRPO 组内优势：1 个 Prompt、$G = 4$ 条轨迹

假设我们给模型一道数学题 $q$，推理引擎采样了 $G = 4$ 条完整解答 $\{o_1, o_2, o_3, o_4\}$，规则验证器判分得到结果奖励：
$$r = [1.0,\; 0.0,\; 1.0,\; 0.0]$$
1. **组内均值**：
   $$\mu = \frac{1.0 + 0.0 + 1.0 + 0.0}{4} = 0.5$$
2. **组内标准差（注意论文与 `verl` 的细微口径差！）**：
   - **总体标准差（教科书常见口径，`correction=0`）**：
     $$\sigma_{\text{pop}} = \sqrt{\frac{(1-0.5)^2 + (0-0.5)^2 + (1-0.5)^2 + (0-0.5)^2}{4}} = \sqrt{0.25} = 0.5$$
     代入 $\hat{A}_i = (r_i - \mu) / (\sigma_{\text{pop}} + \epsilon)$（$\epsilon \to 0$），得到干净对称的优势向量：
     $$\hat{A}_{\text{pop}} = [+1.0,\; -1.0,\; +1.0,\; -1.0]$$
   - **样本标准差（`verl` PyTorch 默认 `torch.std`，`correction=1`）**：
     $$\sigma_{\text{sample}} = \sqrt{\frac{1.0}{4 - 1}} = \sqrt{\frac{1}{3}} \approx 0.577350$$
     加上 $\epsilon = 10^{-6}$ 后，实际进入 `verl` 策略损失的优势向量为：
     $$\hat{A}_{\text{verl}} = [+0.866024,\; -0.866024,\; +0.866024,\; -0.866024]$$
     两者只差一个与组大小有关的常数因子 $\sqrt{(G-1)/G}$（当 $G=16$ 时两者已相差不到 3.2%），但在写单元测试对照 `verl` 时必须分清！
   - **Dr.GRPO 模式（`norm_adv_by_std_in_grpo=False`）**：不做标准差归一化，直接取中心化差值 $r_i - \mu = [+0.5, -0.5, +0.5, -0.5]$，避免“极易题（3 对 1 错，std 小）和极难题（1 对 3 错，std 小）”获得比“中等题（2 对 2 错，std 最大）”更高的优势放大倍数。
3. **广播到逐 token 掩码与全常数组退化**：
   - 每条轨迹的标量优势 $\hat{A}_i$ 会广播到该轨迹所有有效响应 token 上（`response_mask == 1`），填充位（`response_mask == 0`）严格置 `0`。
   - **临界退化检查**：如果这 4 条轨迹全做对了（`[1, 1, 1, 1]`）或全做错了（`[0, 0, 0, 0]`），则 $\sigma = 0$，分子 $r_i - \mu = 0$，因分母有 $\epsilon = 10^{-6}$ 保护，优势安全地等于 **`[0.0, 0.0, 0.0, 0.0]`**（绝不会出现 `NaN`），但**这组轨迹对 Actor 的策略梯度贡献也为 0**——白白消耗了 4 次 Rollout！这就是为什么现代 GRPO／DAPO 系统会在采样缓冲里引入动态过滤重采（`algorithm.filter_groups`）。

### 3.2 手算一遍 PPO 裁剪梯度归零、GAE 掩码递推与 $k_3$ 非负 KL

#### （1）PPO 裁剪代理目标：初学者最常搞反的“单边归零”

> **常见误区澄清**：很多初学者以为 PPO 裁剪（$\epsilon = 0.2$）是“只要概率比 $r_t$ 跑出 $[0.8, 1.2]$，梯度就一律变成 0”。**这是错的！** PPO 取的是悲观下界 $\min\bigl(r_t \hat{A}_t,\; \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)$（等价于最小化损失 $\max\bigl(-r_t\hat{A}_t,\; -\operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)$），它**只截断“继续把目标推得更乐观”的那一侧，而完整保留“把跑偏策略拉回安全区”那一侧的梯度**！

我们把 $\log \pi_{\text{old}} = -2.0$、概率比 $r_t \in \{0.70, 0.90, 1.00, 1.10, 1.35\}$ 与 $\epsilon = 0.2$ 放进 PyTorch 自动求导（`torch.autograd.grad`），直接看单 token 损失对 $\log \pi_\theta$ 的精确梯度 $\frac{\partial \ell_t}{\partial \log \pi_\theta}$（实测数据见 [results.json](evidence/runs/cpu/results.json)）：

| 优势 $\hat{A}_t$ | 概率比 $r_t$ | 相对安全区 `[0.8, 1.2]` | 未裁剪损失 $-\hat{A}_t r_t$ | 裁剪损失 $-\hat{A}_t \operatorname{clip}(r_t)$ | `max` 选中项 | 实测梯度 $\partial \ell_t / \partial \log\pi_\theta$ | 行为解读 |
| ---: | ---: | --- | ---: | ---: | --- | ---: | --- |
| `+1.0` | `0.70` | 偏低（违背好动作方向） | `-0.70` | `-0.80` | **未裁剪** | **`-0.700000`** | **不归零！** 拉回偏低概率 |
| `+1.0` | `1.00` | 区间内 | `-1.00` | `-1.00` | 未裁剪 | `-1.000000` | 正常提升好动作概率 |
| `+1.0` | `1.35` | 偏高（已过度拉升） | `-1.35` | `-1.20` | **裁剪项** | **`0.000000`** | **梯度归零！** 刹车防步子过大 |
| `-1.0` | `0.70` | 偏低（已过度打压） | `+0.70` | `+0.80` | **裁剪项** | **`0.000000`** | **梯度归零！** 刹车防打压过猛 |
| `-1.0` | `1.00` | 区间内 | `+1.00` | `+1.00` | 未裁剪 | `+1.000000` | 正常降低坏动作概率 |
| `-1.0` | `1.35` | 偏高（违背坏动作方向） | `+1.35` | `+1.20` | **未裁剪** | **`+1.350000`** | **不归零！** 强力压回坏动作 |

顺带一提：看表格最后一行（$\hat{A}_t = -1.0$ 且 $r_t$ 意外冲到很大，例如 `5.0`）：未裁剪损失 $+5.0$ 会产生巨大的梯度冲击，这正是 `verl` 引入 **Dual-Clip PPO**（`clip_ratio_c = 3.0`）的原因——对负优势额外封顶为 $\min(-\hat{A}_t \cdot c,\; \ell_{\text{clip}})$，在 `r = 5.0` 时将损失封死在 `3.0` 且梯度归零（单测 `test_ppo_dual_clip_caps_large_negative_advantage_ratio` 已验证）。

#### （2）Schulman $k_3$ KL 估计量：为什么 GRPO 不用朴素 $k_1$？

令 $u = \log\pi_{\text{ref}} - \log\pi_\theta$，则概率比 $\rho = \pi_{\text{ref}} / \pi_\theta = e^u$。反向 KL 散度 $D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \mathbb{E}_{y\sim \pi_\theta}[\log\pi_\theta - \log\pi_{\text{ref}}]$ 有三种经典逐样本估计量（Schulman, 2020）：

- $k_1 = \log\pi_\theta - \log\pi_{\text{ref}} = -u$：期望无偏，但单点可负（只要模型把某个采样 token 的概率降得比参考模型低，单 token $k_1 < 0$，当作正则损失项直接最小化时会激励模型疯狂制造负 $k_1$ 钻空子！）。
- $k_2 = \frac{1}{2}(\log\pi_\theta - \log\pi_{\text{ref}})^2 = \frac{1}{2}u^2$：严格非负、方差低，但**有偏**。
- $k_3 = e^u - u - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$：因 $\mathbb{E}_{y\sim\pi_\theta}[\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} - 1] = \sum_y \pi_{\text{ref}}(y) - 1 = 0$，它**严格无偏**；又因凸函数不等式 $e^u \ge 1 + u$ 对任意实数 $u$ 恒成立，它**逐点严格非负（$k_3 \ge 0$）**，且方差低于 $k_1$！

我们在 CPU 上对 4 类离散分布 $\pi_\theta = [0.50, 0.30, 0.15, 0.05]$ vs $\pi_{\text{ref}} = [0.25, 0.25, 0.25, 0.25]$（精确解析 $D_{\text{KL}} = 0.244174$）抽取 50,000 个样本（固定随机种子 `20261202`，见 [results.json](evidence/runs/cpu/results.json)），直接验证三者的偏差、方差与符号边界：

| 估计量 | 50,000 样本均值（精确值 `0.244174`） | 样本标准差 | 单点最小值 | 性质结论 |
| --- | ---: | ---: | ---: | --- |
| $k_1 = \log\pi_\theta - \log\pi_{\text{ref}}$ | `0.243822`（无偏） | `0.597408`（最高） | **`-1.609438`**（负值！） | 仅适合监控或进 reward，不宜直接作非负 KL Loss |
| $k_2 = \frac{1}{2}(\log\pi_\theta - \log\pi_{\text{ref}})^2$ | **`0.208169`**（低估 14.7%） | `0.266254`（最低） | `0.016621` | 有偏，但梯度形式平滑（被 `verl` 用于 `k3+` 反向） |
| $k_3 = e^u - u - 1$ | **`0.242375`**（无偏） | `0.495842`（较 $k_1$ 降 17%） | **`0.015655`**（严格 $\ge 0$） | **无偏 + 逐点非负 + 低方差**，GRPO 标准 KL Loss |

#### （3）PPO GAE 掩码倒推与 DPO 成对损失手算对照

- **PPO GAE 最小轨迹**（4 个位置，`response_mask = [1, 1, 1, 0]`，其中 $t=3$ 为无效填充位且故意填入脏数 `reward=99, V=50`；有效位 `rewards=[0, 0, 1]`，`values=[0.2, 0.4, 0.6]`，$\gamma = 1.0, \lambda = 0.95$）：
  - $t=3$（`mask=0`）：跳过不更新 `nextvalues=0` 与 `lastgaelam=0`，输出 $\hat{A}_3 = 0, R_3 = 0$。
  - $t=2$：$\delta_2 = 1.0 + 1.0 \times 0 - 0.6 = 0.4 \Rightarrow \hat{A}_2 = 0.4$，$R_2 = 0.4 + 0.6 = 1.0$。
  - $t=1$：$\delta_1 = 0.0 + 1.0 \times 0.6 - 0.4 = 0.2 \Rightarrow \hat{A}_1 = 0.2 + 0.95 \times 0.4 = 0.58$，$R_1 = 0.58 + 0.4 = 0.98$。
  - $t=0$：$\delta_0 = 0.0 + 1.0 \times 0.4 - 0.2 = 0.2 \Rightarrow \hat{A}_0 = 0.2 + 0.95 \times 0.58 = 0.751$，$R_0 = 0.751 + 0.2 = 0.951$。
- **DPO 成对损失最小样例**（$\beta = 0.1$，$\log\pi_\theta(y_w) = -10, \log\pi_\theta(y_l) = -12, \log\pi_{\text{ref}}(y_w) = \log\pi_{\text{ref}}(y_l) = -11$）：
  - 隐式奖励 $r_w = 0.1 \times (-10 - (-11)) = +0.1$，$r_l = 0.1 \times (-12 - (-11)) = -0.1$，边际 $\Delta r = +0.2$；
  - $\mathcal{L}_{\text{DPO}} = -\log\sigma(0.2) = \mathbf{0.598139}$；
  - 对 $\log\pi_\theta(y_w)$ 的梯度为 $-\beta(1 - \sigma(0.2)) = \mathbf{-0.045017}$（拉高胜出回答概率），对 $\log\pi_\theta(y_l)$ 的梯度为 $\mathbf{+0.045017}$（压低落败回答概率）。

### 3.3 70B 集群显存账本与单步耗时解剖（理论分析模型）

下面用本节练习二的第一性原理分析模型（[answers.py](code/answers.py)，完整输出见 [results.json](evidence/runs/cpu/results.json)）对比 **70B GQA 模型**（$P = 70\times 10^9$，$L = 80$ 层，$n_{\text{kv}} = 8$，$d_{\text{head}} = 128$，单 token BF16 KV Cache 精确为 $2 \times 80 \times 8 \times 128 \times 2 = \mathbf{320\,\text{KiB}}$）在 **64× 80 GiB H100** 集群上的显存与单步时延。

**模型口径与假设（与生产实测严格区分）**：按 [06.01](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md) 的标准 BF16 混合精度 + FP32 Master + FP32 AdamW 账本计，每个可训练模型占 **`16 bytes/param`**（2 B BF16 权重 + 2 B BF16 梯度 + 4 B FP32 Master + 8 B FP32 $m, v$，合 $1,043.08\,\text{GiB}$；若保留 FP32 梯度则为 `18 bytes/param`，此处按 16 B 统一对照），每个冻结推理模型占 **`2 bytes/param`**（$130.39\,\text{GiB}$），FSDP／ZeRO-3 全卡分片、无 CPU Offload。单步输入 `prompts_per_step = 128`，`prompt_len = 512`，平均 `response_len = 2048`，Rollout 采用 16 个 `TP=4` 副本（满足 `TP <= num_kv_heads = 8`，无 KV 头复制；当 `TP > num_kv_heads` 时分析器自动按 `kv_tp = min(TP, num_kv_heads)` 计入 KV 复制开销）并开启 Prefix Caching；时间模型按 H100 峰值 `989 TFLOP/s` BF16、`3,350 GB/s` HBM 带宽、`train_mfu=0.42`、`fwd_mfu=0.50`、`decode_bw_eff=0.72`、`sync_bw=120 GB/s` 建模，同时对照**理想均长（$L_{\max}=2048$）**与**典型长尾思考链（$L_{\max}=6144$，3× 长尾）**两种同步生成情境。其中长尾 Decode 曲线采用“前 $\bar{L}_r$ 步满批并发、尾段 $(\bar{L}_r, L_{\max}]$ 存活并发线性衰减至 1”的保守上界包络（对应活跃步均长 $(\bar{L}_r + L_{\max})/2$），而下游打包训练与 LogProb 前向按实际均长 $\bar{L}_r$ 计费。

#### 表 A：70B 静态模型状态与 $G$ 路 Rollout KV Cache 账本（64× 80 GiB H100）

| 范式配置 | Actor (GiB) | Critic (GiB) | Ref (GiB) | RM (GiB) | 静态总计 (GiB) | 每卡静态 (GiB) | 活跃 KV Cache（含 Prefix 共享） | 每卡静态 + KV | 每卡剩余 HBM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT** | `1043.08` | `0.00` | `0.00` | `0.00` | **`1043.08`**（`16P`） | `16.30` | `0.00` | `16.30` | `63.70` |
| **DPO（在线 Ref）** | `1043.08` | `0.00` | `130.39` | `0.00` | `1173.47`（`18P`） | `18.34` | `0.00` | `18.34` | `61.66` |
| **DPO（预计算 Ref）** | `1043.08` | `0.00` | `0.00` | `0.00` | `1043.08`（`16P`） | `16.30` | `0.00` | `16.30` | `63.70` |
| **PPO（4 模型 + 70B RM, $G=1$）** | `1043.08` | **`1043.08`** | `130.39` | `130.39` | **`2346.93`**（`36P`） | **`36.67`** | `100.00`（无共享同为 `100`） | `38.23` | `41.77` |
| **GRPO（规则验证, $G=4$）** | `1043.08` | `0.00` | `130.39` | `0.00` | **`1173.47`**（`18P`） | `18.34` | `340.00`（无共享 `400.00`） | `23.65` | `56.35` |
| **GRPO（规则验证, $G=8$）** | `1043.08` | `0.00` | `130.39` | `0.00` | `1173.47`（`18P`） | `18.34` | `660.00`（无共享 `800.00`） | `28.65` | `51.35` |
| **GRPO（规则验证, $G=16$）** | `1043.08` | `0.00` | `130.39` | `0.00` | `1173.47`（`18P`） | `18.34` | **`1300.00`**（无共享 `1600.00`） | **`38.65`** | `41.35` |

> **关键发现 1（32 卡压力测试）**：若将上述 70B 集群缩至 **32× 80 GiB H100**（[results.json](evidence/runs/cpu/results.json) `cluster_70b_32gpu_stress`），4 模型 PPO 光静态状态就吞掉 **`73.34 GiB/GPU`**（加上 KV Cache 达 `76.47 GiB/GPU`，仅剩 **`3.53 GiB/GPU`**，必然 OOM）；而 GRPO（$G=8$）把静态状态精确腰斩至 **`36.67 GiB/GPU`**，即使承载 660 GiB 并发 KV Cache（`20.62 GiB/GPU`），每卡仍留有 **`22.70 GiB`** 空间！但同时也请注意表 A 末行：**当 GRPO 的 $G$ 推到 16 时，活跃 KV Cache（`1,300.00 GiB`）反而反超了 Actor 本身全部静态状态（`1,043.08 GiB`）**——GRPO 并非“免费省显存”，而是把显存主战场从“静态 Critic 状态”转移到了“动态 $G$ 路 KV Cache”。

#### 表 B：70B 单步端到端耗时分解（64× H100，对比均匀长度 vs 3× 长尾思考链）

| 范式与长度情境 | 总步时 (s) | Rollout (s / 占比) | 奖励评估 (s) | LogProb／Values 前向 (s / 占比) | 训练更新 (s / 占比) | 权重同步 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT**（离线） | **`5.18`** | `0.00`（0.0%） | `0.00` | `0.00`（0.0%） | `5.18`（100.0%） | `0.00` |
| **DPO（在线 Ref）** | `13.25` | `0.00`（0.0%） | `0.00` | `2.90`（21.9%） | `10.35`（78.1%） | `0.00` |
| **PPO（均匀 $L_{\max}=2048$）** | `48.16` | **`30.84`（64.0%）** | `1.45` | `4.35`（9.0%） | `10.35`（21.5%） | `1.17` |
| **GRPO $G=8$（均匀 $L_{\max}=2048$）** | `100.65` | `34.83`（34.6%） | `0.05` | `23.19`（23.0%） | `41.42`（41.1%） | `1.17` |
| **PPO（长尾 $L_{\max}=6144$）** | `109.83` | **`92.51`（84.2%）** | `1.45` | `4.35`（4.0%） | `10.35`（9.4%） | `1.17` |
| **GRPO $G=4$（长尾 $L_{\max}=6144$）** | `133.43` | **`99.90`（74.9%）** | `0.05` | `11.60`（8.7%） | `20.71`（15.5%） | `1.17` |
| **GRPO $G=8$（长尾 $L_{\max}=6144$）** | `175.60` | **`109.78`（62.5%）** | `0.05` | `23.19`（13.2%） | `41.42`（23.6%） | `1.17` |
| **GRPO $G=16$（长尾 $L_{\max}=6144$）** | `259.96` | **`129.53`（49.8%）** | `0.05` | `46.39`（17.8%） | `82.83`（31.9%） | `1.17` |

> **关键发现 2（打破“Rollout 永远占比 80%”的刻板印象）**：对照“均匀长度”与“3× 长尾”两组数据，你会看到在线 RL 步时分布背后隐藏着**两股相互博弈的物理力量**：
> 1. **小批量访存瓶颈与长尾等待把 Rollout 推成绝对主角**：PPO（$G=1$）每个 `TP=4` 副本上只有 8 条并发轨迹，Decode 深度卡死在每步搬运 `35 GB/GPU` 权重的 HBM 带宽上，即使长度完全均匀，Rollout 也已占 **64.0%**；一旦出现推理模型常见的 3× 长尾思考链（均值 `2048`、最大 `6144`），同步训练必须等最慢那条轨迹吐完，Rollout 占比立即飙升至 **84.2%（PPO）**、**74.9%（GRPO $G=4$）** 和 **62.5%（GRPO $G=8$）**！
> 2. **高 $G$ 并发摊薄 Decode 读权重开销，反向拉高训练与 LogProb 占比**：当 $G$ 从 $4 \to 8 \to 16$ 翻倍时，如果所有并发轨迹能塞进 KV Cache 且长度较均匀，Decode 每步的权重搬运被更多轨迹分摊，Rollout 耗时增长温和（`32.55 s -> 34.83 s -> 39.39 s`），而 `old_log_prob + ref_log_prob + update_actor` 的计算量严格按 $G$ 线性暴涨（`32.3 s -> 64.6 s -> 129.2 s`），最终在 $G=16$ 均匀情境下训练与前向反而占到 **76.1%**！因此优化集群前必须先看 Profiler 拆分，而不能盲目套用经验口号。

### 3.4 多角色协同数据流总图

下面用 Mermaid 流程图把离线单循环（SFT／DPO）与在线 RL 多角色协同引擎（对应 `verl` V1 同步训练器）放在同一张图里，图源保存在 [figures/post-training-architectures.mmd](figures/post-training-architectures.mmd)：

```mermaid
flowchart TD
    subgraph SFT_DPO["离线单循环范式: SFT 与 DPO (无在线 Rollout)"]
        D1["离线数据集 (x, y) 或 (x, y_w, y_l)"] --> M1["训练引擎: Policy Fwd + Bwd + AdamW"]
        D1 -. "DPO 需静态参考" .-> R1["冻结 Reference Fwd (或离线预计算)"]
        R1 -. "ref_log_prob" .-> M1
    end

    subgraph RL_ENGINE["在线 RL 多角色协同引擎 (HybridFlow / verl Sync)"]
        P0["Prompt 批次 B_p"] --> G1["1. 推理引擎 Rollout (vLLM / SGLang, G 路自回归采样 + Paged KV Cache)"]
        G1 --> SL["on_sample_end: sleep_replicas 释放推理权重与 KV 显存"]
        SL --> RW["2. 奖励评估: PPO 调冻结 RM / GRPO 调规则验证器"]
        RW --> BAL["3. 序列长度重平衡 _balance_batch (跨 DP 负载均衡)"]
        BAL --> OLP["4. 训练引擎前向: 重算 old_log_prob 建立近端锚点 pi_old"]
        OLP --> REF["5. 冻结 Reference 前向: ref_log_prob (用于 KL 正则)"]
        REF --> VAL["6. PPO 分支: Critic 前向 V_psi (GRPO 跳过此步)"]
        VAL --> ADV["7. Driver 计算优势: PPO 跑 GAE / GRPO 跑组内标准化"]
        ADV --> UC["8. PPO 分支: 更新 Critic (GRPO 跳过, 省去一半静态训练显存)"]
        UC --> UA["9. 训练引擎更新 Actor: PPO-Clip + k3 KL Loss (FSDP / Megatron)"]
        UA --> WS["10. on_step_end: update_weights 将新权重同步回推理引擎"]
        WS --> G1
    end
```

---

## 4. 从原理走到当前代码

下面我们把前面推导的数学与系统直觉，逐行对齐到实际工业级框架 **`volcengine/verl`**（基于 HybridFlow，EuroSys 2025，[arXiv:2409.19256](https://arxiv.org/abs/2409.19256)）的真实源码。本次核验固定在 `origin/main` 分支 commit **`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`**（版本文件 `0.10.0.dev`，拉取时间 `2026-12-02T15:27:22+08:00`，本地原文节选与 Apache-2.0 许可证均已归档于 [evidence/upstream/verl/](evidence/upstream/verl/SOURCE_METADATA.json)）。注意：`origin/main` 属于前沿开发分支，部分 V1 编排细节（如 `TransferQueue` 与 `v1/trainer_sync.py`）较早期稳定发行版 `ray_trainer.py` 更模块化，但核心数据流与算法数学完全同源。

### 4.1 为什么架构是“单控制器 + 多控制器”？（HybridFlow 编程模型）

如果把上述 10 个步骤硬写进传统 SPMD（多控制器，如纯 Megatron-LM）的单一训练循环里，每当你要把 PPO 改成 GRPO、把共置模式改成 PD／训推分离、或增加一个多轮工具调用环境，就得在几十个通信进程组之间手动改写全局控制流和 `AllGather`/`Send`/`Recv`；反过来，如果把 GPU 内每个算子都交给中心调度器逐条下发（纯单控制器），RPC 调度延迟又会把分布式 GEMM 拖垮。

HybridFlow／`verl` 的解法是**两层分离**：
- **顶层单控制器（Driver，例如 `PPOTrainer`）**：以顺序 Python 代码清晰编排整张跨角色 DAG（Rollout → Reward → Old/Ref LogProb → Values → Advantage → Update → Weight Sync）；
- **底层多控制器（`RayWorkerGroup` + `LLMServerManager`）**：每个角色内部独立运行原生高性能分布式引擎（FSDP／Megatron／VeOmni 做训练，vLLM／SGLang／TRT-LLM 做推理），单控制器只按批次粒度触发远程角色方法。

### 4.2 角色如何按算法自动装配？（回答“GRPO 为什么真能把 Critic 显存清零”）

先看 `verl/trainer/ppo/utils.py`（[`L27-L108`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/utils.py#L27-L108)，归档见 [utils.py-roles-and-switches.txt](evidence/upstream/verl/utils.py-roles-and-switches.txt)）：

```python
class Role(Enum):
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    Env = 7
    TeacherModel = 8

def need_reference_policy(config: DictConfig) -> bool:
    return config.algorithm.get("use_kl_in_reward", False) or config.actor_rollout_ref.actor.use_kl_loss

def need_critic(config: DictConfig) -> bool:
    if config.critic.enable is not None:
        return bool(config.critic.enable)
    elif config.algorithm.adv_estimator == AdvantageEstimator.GAE:
        return True
    else:
        warnings.warn("Disabled critic as algorithm.adv_estimator != gae...")
        return False
```

这段 20 行的角色开关直接印证了前文结论：
- 当你把 `algorithm.adv_estimator` 从 `"gae"` 切成 `"grpo"` 且不强制打开 `critic.enable` 时，`need_critic` 返回 `False`，整个 Critic 的 `RayWorkerGroup` 根本不会被实例化——`16P` 静态显存与 `values`/`update_critic` 两阶段计算直接归零。
- 当你使用 LoRA 微调 Actor 时，`trainer_base.py`（L255—L258、L1854—L1858）还会自动将 `self.ref_in_actor = True`，算 `ref_log_prob` 时只需给 Actor 传入 `no_lora_adapter=True` 关闭旁路即可，连 `2P` 的独立 Reference 权重副本也一并省掉！

### 4.3 单步 9+1 阶段编排与显存接力（回答“一个 RL Step 到底按什么顺序跑”）

接着看 `verl` V1 同步训练器的核心步进主循环：`verl/trainer/ppo/v1/trainer_base.py` 的 `_step_once`（[`L630-L680`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L630-L680)）以及子类 `verl/trainer/ppo/v1/trainer_sync.py` 的 `PPOTrainerSync`（[`L24-L44`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L24-L44)，归档见 [trainer_sync.py-full.txt](evidence/upstream/verl/trainer_sync.py-full.txt) 与 [trainer_base.py-step-and-logprobs.txt](evidence/upstream/verl/trainer_base.py-step-and-logprobs.txt)）：

```python
# verl/trainer/ppo/v1/trainer_base.py (_step_once, L630-L680, 精简展示关键编排)
with marked_timer("gen", timing_raw, color="red"):
    self.on_sample_begin()
    batch, off_policy_metrics = self.replay_buffer.sample(
        global_steps=self.global_steps, partition_id="train", batch_size=sample_batch_size
    )
    self.on_sample_end()                      # Sync 子类在此调用 sleep_replicas() 腾出显存!

if self.reward_loop_manager.reward_loop_worker_handles is None:
    with marked_timer("reward", timing_raw, color="yellow"):
        batch = self._compute_reward_colocate(batch, metrics=metrics)

batch = self._balance_batch(batch, metrics=metrics)  # 跨 DP 序列长度重平衡

with marked_timer("old_log_prob", timing_raw, color="blue"):
    batch = self._compute_old_log_prob(batch, metrics=metrics)

if self.use_reference_policy:
    with marked_timer("ref", timing_raw, color="olive"):
        batch = self._compute_ref_log_prob(batch, metrics=metrics)

if self.use_critic:
    with marked_timer("values", timing_raw, color="cyan"):
        batch = self._compute_values(batch, metrics=metrics)

with marked_timer("adv", timing_raw, color="brown"):
    batch = self._compute_advantage(batch, metrics=metrics)

if self.use_critic:
    with marked_timer("update_critic", timing_raw, color="pink"):
        batch = self._update_critic(batch, metrics=metrics)

if self.config.trainer.critic_warmup <= self.global_steps:
    with marked_timer("update_actor", timing_raw, color="red"):
        batch = self._update_actor(batch, metrics=metrics)
```

再对照 `PPOTrainerSync` 覆写的三个钩子（[`trainer_sync.py` L31-L44](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L31-L44)）：
- `on_init_end()`：初始化完成后调用 `self.checkpoint_manager.update_weights(self.global_steps)` 把初始权重推入推理副本；
- `on_sample_end()`：Rollout 刚结束立刻调用 **`self.checkpoint_manager.sleep_replicas()`**，让共置的 vLLM／SGLang 推理副本休眠并释放推理权重与 KV Cache 显存，把整块 HBM 腾出来交给随后的 FSDP／Megatron 训练引擎；
- `on_step_end()`（在 `fit()` L528 触发）：Actor 梯度更新完成后调用 **`self.checkpoint_manager.update_weights(self.global_steps)`** 唤醒推理副本并同步最新权重，开启下一轮 Rollout！

还要留意第 3 步 `self._balance_batch`：因为在线 Rollout 出来的轨迹长短参差不齐，如果直接按采样顺序分给各个 DP Rank，某些卡会撞上全是长回答的微批而拖慢全局 `AllReduce`；`_balance_batch` 利用 `get_seqlen_balanced_partitions` 重新分配样本，把 [07.03 变长序列分桶与负载平衡](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md) 的思想无缝衔接到了在线 RL 的训练前夕。

### 4.4 `old_log_prob` 的两种模式（回答“为什么默认要重算一遍前向”）

看 `verl/trainer/ppo/v1/trainer_base.py` 的 `_compute_old_log_prob`（[`L1785-L1844`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L1785-L1844)）：

```python
# Operating Mode Selection:
# - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
# - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"])
    data["old_log_probs"] = data.pop("rollout_log_probs")
    tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data)
    return batch

output: KVBatchMeta = self.actor_rollout_wg.compute_log_prob(batch)
```

注释一针见血地指出了两种工程模式：
- **默认 Decoupled Mode（三策略：$\pi_{\text{rollout}}, \pi_{\text{old}}, \pi_\theta$）**：调用训练侧 `actor_rollout_wg.compute_log_prob(batch)` 产出与训练更新完全同算子的 `old_log_probs`，并把 `rollout_log_probs` 交给 `calculate_debug_metrics` 和 `compute_rollout_correction_and_add_to_batch`（见 `rollout_corr_helper.py`）计算训练-推理 KL 漂移与截断重要性采样权重 `rollout_is_weights`。此外，在 `verl/workers/utils/losses.py` L136，训练侧还持续记录 `actor/old_logprobs_mismatch_count`，专门捕获前向更新与 `old_log_probs` 的逐 bit 偏离。
- **可选 Bypass Mode（二策略：$\pi_{\text{rollout}}, \pi_\theta$）**：直接把 `rollout_log_probs` 改名塞进 `old_log_probs` 省去 1 次前向。仅在严格验证过训推精度对齐或开启了专门的 `bypass_mode` 损失纠偏后才建议启用。

### 4.5 核心算法实现与原始论文的四处关键工程差异

把 `verl/trainer/ppo/core_algos.py`（[core_algos.py-gae-grpo.txt](evidence/upstream/verl/core_algos.py-gae-grpo.txt)、[core_algos.py-policy-loss-and-kl.txt](evidence/upstream/verl/core_algos.py-policy-loss-and-kl.txt)）和 `verl/workers/utils/losses.py`（[losses.py-sft-and-ppo-kl.txt](evidence/upstream/verl/losses.py-sft-and-ppo-kl.txt)）与原始论文逐行比对，可以清晰标出 **4 处极易在面试和复现中被忽略的论文-实现差异**：

| 算法模块 | `verl` 源码位置（固定 SHA `60340a1e`） | 原始论文公式 | `verl` 工程实现差异与工程动因 |
| --- | --- | --- | --- |
| **GAE 优势估计** | [`core_algos.py` L216-L263](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L216-L263) `compute_gae_advantage_return` | Schulman et al. (2015, Eq. 16) 倒推 TD 残差 | 在计算出 `returns = advantages + values` 之后，对有效 token 额外执行 **`verl_F.masked_whiten(advantages, response_mask)`** 零均值单位方差白化，稳定不同 batch 奖励尺度下的策略梯度幅度。 |
| **GRPO 组内优势** | [`core_algos.py` L268-L331](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L268-L331) `compute_grpo_outcome_advantage` | Shao et al. (2024, Eq. 3) 组内减均值除标准差 | ① 调用 PyTorch `torch.std`（默认 `correction=1` 样本标准差）并加 `epsilon=1e-6`；② 单样本组特判 `mean=0, std=1`；③ 提供 `norm_adv_by_std_in_grpo=False` 支持 Dr.GRPO。 |
| **PPO 裁剪与聚合** | [`core_algos.py` L1140-L1206, L1286-L1382](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L1286-L1382) `agg_loss`, `compute_policy_loss_vanilla` | Schulman et al. (2017, Eq. 7) 对称裁剪；DeepSeekMath Eq. 3 按句均再组均 | ① `log_prob - old_log_prob` 钳位在 `[-20, 20]` 防 `exp` 溢出；② 支持非对称 `clip_ratio_low/high`（DAPO Clip-Higher）和负优势 **Dual-Clip**（`clip_ratio_c=3.0`）；③ `agg_loss` 默认按全局 **`token-mean`**（并用 `dp_size / batch_num_tokens` 对齐跨 DP 梯度，见 [07.03](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md)），而非 DeepSeekMath 原文的 `seq-mean-token-mean`。 |
| **KL 正则与 $k_3^+$** | [`core_algos.py` L2194-L2258](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/core_algos.py#L2194-L2258) `kl_penalty`；[`losses.py` L178-L189](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/utils/losses.py#L178-L189) | Schulman (2020) $k_3 = e^u - u - 1$；InstructGPT 加在 reward，DeepSeekMath 加在 loss | ① `verl` 同时支持 `use_kl_in_reward`（PPO 风格，先减 reward 再过 GAE）与 `use_kl_loss`（GRPO 风格，在 `ppo_loss` 中直加 `kl_loss * kl_loss_coef`）；② `k3` 钳位 `log_ratio` 到 `[-20, 20]`、输出到 `[-10, 10]`；③ 独创 **`k3+` 直通估计器**（`backward_score - backward_score.detach() + forward_score.detach()`），前向保留无偏非负 $k_3$ 数值，反向借道 $k_2$ 给出更准确的 KL 梯度方向！ |

---

## 5. 工程上怎样选择与验证

### 5.1 四种后训练范式的架构选型决策

| 场景与约束 | 推荐范式 | 核心收益来源 | 主要代价与失效边界 |
| --- | --- | --- | --- |
| 指令格式冷启动、领域知识注入、有高质量标准答案 | **SFT** | 单引擎单模型（`16P`），最高吞吐与最低工程复杂度 | 无法从“试错”中学习长链条反思，易过拟合表面格式。 |
| 通用对话风格／安全偏好对齐、已有充足高质量离线偏好对、算力预算有限 | **DPO（优先离线预计算 Ref）** | 零在线 Rollout、零 Critic／RM，显存可压至 `16P`，吞吐比在线 RL 高 10—20 倍 | 强依赖离线偏好数据覆盖度；策略分布飘移后易出现 chosen 与 rejected 概率双双下降的退化。 |
| 数学、代码、逻辑、工具调用等**可程序化验证**（Rule Verifier／Sandbox）的推理任务 | **GRPO（及其变体 DAPO／Dr.GRPO）** | 砍掉 Critic 与神经 RM，70B 静态显存精确减半（`18P`），天然支持高探索组采样 | 组内全对／全错导致零方差浪费 Rollout；大 $G$（如 16）引爆 KV Cache；长尾思考链拖垮同步步时。 |
| 开放式对话／创意写作／长视野多步奖励分配，需要**逐 token 密集信用分配**与精细偏好模型 | **PPO（4 模型或共享骨干 Critic）** | Critic + GAE 在单次 Rollout（$G=1$）即可提供逐 token 细粒度基线，样本效率高 | 静态模型状态高达 `36P`（2.25× SFT），且 Critic 本身易过拟合或冷启动滞后（需配合 `critic_warmup`）。 |

### 5.2 线上排障与关键消融验证

1. **是否值得为了提速开启 `bypass_mode` 跳过 `old_log_prob` 重算？**
   - 看练习二 `old_logprob_bypass_ablation` 的定量消融（70B GRPO $G=8$、64× H100、3× 长尾，见 [results.json](evidence/runs/cpu/results.json)）：
     - 重算 `old_log_prob`（默认 Decoupled Mode）：总步时 **`175.60 s`**，其中 `old_log_prob` 占 `11.60 s`（**仅占全步 6.6%**）；
     - 开启 `bypass_mode`：总步时降至 **`164.01 s`**（仅快了 **6.6%**，因为真正的巨无霸是占 62.5% 的 `109.78 s` Rollout Decode！）。
   - **工程建议**：除非你的场景已把 Rollout 压缩到极短且通过了 `rollout_log_probs` vs `old_log_probs` 的逐 token KL 审计，否则**默认保留训练引擎重算 `old_log_prob`**，用 6%—7% 的时间成本换取免受训推数值失配崩塌的安全护栏。
2. **排查在线 RL 异常必看的 5 个黄金指标**：
   - `timing/gen` 占比与 $L_{\max} / \bar{L}_r$（最长轨迹／平均长度比）：若占比超 60% 且尾长比 $> 2.5$，优化重点在推理引擎 Prefix Caching、分批调度与异步流水线（见后续 `10.04`），而非继续压榨训练 MFU；
   - `actor/pg_clipfrac` 与 `actor/ppo_kl`：若 `pg_clipfrac` 长期大于 `0.25`—`0.30`，说明单步策略迈得太猛（学习率过高或 `ppo_epochs` 过多），大量 token 处于梯度归零的无效裁剪区；
   - `actor/old_logprobs_mismatch_count` 与训推 KL 差：若开启 `bypass_mode` 后首轮 mini-batch 的 `ppo_kl` 就远非 0，说明训推精度失配已污染重要性采样比；
   - **GRPO 有效组比例（Non-zero-std group fraction）**：若大量题组出现全 0 或全 1 奖励，有效梯度样本数骤降，需调整题目难度配比、增大 $G$ 或开启动态组过滤；
   - **Critic 解释方差（Explained Variance，仅 PPO）**：若接近 0 或为负，说明 Critic 还没学会估分，必须检查 `critic_warmup` 步数与 Critic 学习率。

> **实验与估算口径声明**：本文第 3.1—3.2 节及练习一的所有数值、自动求导梯度与 50,000 次蒙特卡洛统计均来自本机 macOS arm64 CPU（Python 3.12.16 + PyTorch 2.15.0）精确执行；第 3.3 节及练习二的 7B／70B 集群显存与步时数据基于**第一性原理静态账本与 Roofline 分析模型**推导，用于揭示架构演进中的结构性瓶颈与敏感性规律，不等同于特定 GPU 集群的硬件实测 trace（论文中 HybridFlow 的 `1.53x—20.57x` 吞吐数据属于原论文特定实验平台的公开实测，已单独标明）。

---

## 6. 代码练习

本节两道练习均可在普通 CPU 环境（安装 PyTorch 的 Python 3.12 环境）完整运行，起始模板见 [code/exercises.py](code/exercises.py)，完整参考答案见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)，运行说明见 [code/README.md](code/README.md)。

### 练习一：实现 PPO／GRPO／DPO 核心算子并验证数值与梯度边界

**目标**：在 [code/exercises.py](code/exercises.py) 中独立补全以下 5 个函数（不要修改函数签名与返回数据结构）：
1. `compute_gae_advantage_return(token_level_rewards, values, response_mask, gamma=1.0, lam=0.95, whiten=False)`：实现掩码倒推 GAE 与回报 `returns = raw_advantages + values`（屏蔽 `response_mask == 0` 的填充位，支持可选 `whiten=True` 批内白化）。
2. `compute_ppo_clipped_policy_loss(old_log_prob, log_prob, advantages, response_mask, clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0)`：实现带 log-ratio `[-20, 20]` 钳位、非对称裁剪及可选 Dual-Clip 的 PPO 损失，保留 `loss` 的 PyTorch 计算图以支持自动求导。
3. `compute_grpo_outcome_advantage(scores, group_ids, response_mask, eps=1e-6, unbiased_std=False, norm_by_std=True)`：按 `group_ids` 分组计算相对优势，同时支持总体标准差（`unbiased_std=False`）、`verl` 样本标准差（`unbiased_std=True`）及 Dr.GRPO 无缩放模式（`norm_by_std=False`），确保全常数组（零标准差）安全返回全 `0` 无 `NaN/Inf`。
4. `compute_kl_penalty(log_prob, ref_log_prob, estimator="k3")`：实现 `k1`、`k2`、`k3`（输出钳位至 `[-10, 10]`）与 `verl` 直通估计器 `k3+`。
5. `compute_dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1)`：实现 DPO 成对损失、隐式奖励、边际与偏好准确率，保留 `loss` 的自动求导图。

**验收条件**：
- 对奖励 `[1.0, 0.0, 1.0, 0.0]`，`unbiased_std=False` 给出精确 `[+1, -1, +1, -1]`，`unbiased_std=True` 给出约 `[+0.866024, -0.866024, +0.866024, -0.866024]`；全常数组 `[1, 1, 1, 1]` 严格输出全 `0.0` 且有限。
- 用 `torch.autograd.grad` 验收 PPO 裁剪梯度（$\epsilon = 0.2$）：$\hat{A}=+1$ 时 $r=1.35$ 梯度严格为 `0.0` 而 $r=0.70$ 梯度为 `-0.70`；$\hat{A}=-1$ 时 $r=0.70$ 梯度严格为 `0.0` 而 $r=1.35$ 梯度为 `+1.35`。
- 对 `[-5.0, 5.0]` 上 201 个点验证 `k3 >= 0` 恒成立，且 `k3+` 前向数值等于 `k3`、反向梯度等于 `k2` 的导数 `log_prob - ref_log_prob`。
- GAE 掩码测试中 `mask=0` 的脏数值不得污染有效位置；DPO 对 `chosen` 的梯度严格为负、对 `rejected` 的梯度严格为正。

<details>
<summary>详解与参考答案</summary>

1. **核心思路与避坑点**：
   - **GAE 掩码推进**：倒推时 `next_values` 和 `last_gae_lam` 必须按 `m_t * new + (1 - m_t) * old` 更新，否则右侧 PAD 位置的脏 `values` 或 `rewards` 会顺着 $\gamma V_{t+1}$ 反向泄漏进最后一个有效 token！且 `returns` 必须在 `whiten` 之前用原始 `raw_advantages + values` 计算（与 `verl` `core_algos.py` L261-L262 完全一致）。
   - **GRPO 精度与除零**：用 `torch.float64` 累积组内均值与标准差可避免低精度累加漂移；当某组所有样本奖励相同时，`std == 0`，分子 `centered == 0`，分母 `0 + eps > 0`，自然得到严格有限的 `0.0`。
   - **PPO 裁剪与自动求导**：`torch.maximum(pg_losses1, pg_losses2)` 在取到 `pg_losses2` 且 `ratio` 已被 `torch.clamp` 钳住常数值时，导数通过 `clamp` 的饱和区自然归零；不要对 `ratio` 错误调用 `.detach()`，否则未裁剪区梯度也会消失！
   - **`k3+` 直通技巧**：`backward_score - backward_score.detach() + k3_val.detach()` 前向两项 `backward_score` 抵消只剩 `k3_val`，反向 `detach` 项导数为 0 只剩 `backward_score`（即 `k2`）的导数。
2. **完整代码与运行命令**：完整实现见 [code/answers.py](code/answers.py)（L225—L624 与 L1022—L1190），单元测试见 [code/test_answers.py](code/test_answers.py)（`TestExercise1Algorithms` 8 项测试，另含 `TestApiParity` 签名一致性锁）。
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     -m unittest discover -s wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code -p "test_*.py" -v
   ```
3. **实测输出验证**：在 `macOS-27.0-arm64` + Python `3.12.16` + PyTorch `2.15.0` 上，标准模式与 `-O` 模式均 14/14 全部通过（日志见 [unittest.txt](evidence/runs/unittest.txt) 与 [unittest-optimized.txt](evidence/runs/unittest-optimized.txt)），全部数值验证结果归档于 [results.json](evidence/runs/cpu/results.json)。

</details>

### 练习二：构建后训练显存账本与单步时延拆解分析器

**目标**：在 [code/exercises.py](code/exercises.py) 中实现 `analyze_post_training_step(model, cluster, workload, label="") -> PostTrainingAnalysis`，输入模型结构 `ModelSpec`、集群参数 `ClusterSpec` 与工作负载配置 `WorkloadSpec`（支持 `sft`、`dpo`、`ppo`、`grpo`），输出：
1. **静态显存与 KV Cache 账本（`MemoryLedger`）**：按角色拆出 `actor_gib`、`critic_gib`、`ref_gib`、`rm_gib`、`total_static_gib`、`per_gpu_static_gib`，以及在线 RL 的并发 KV Cache（对比关闭／开启 Prefix Caching）和每卡剩余 HBM 头空间。
2. **第一性原理单步时延拆解（`StepTimeBreakdown`）**：基于 Roofline 分别建模 Rollout Prefill、Rollout Decode（支持 `max_response_len > response_len` 的同步长尾退化：前 `response_len` 步满批并发，尾段存活批大小线性衰减至 1）、Reward 评估、`old_log_prob`/`ref_log_prob`/`values` 前向、训练更新与跨引擎权重同步耗时，输出各阶段秒数、占比与每小时处理 Prompt 数。
3. **参数校验**：对非法维度、集群卡数不能被 `rollout_tp_size` 整除、`max_response_len < response_len`、以及不合法的 `group_size`（SFT 非 1、DPO 非 2、GRPO $< 2$）抛出 `ValueError`。

**验收条件**：
- 70B 静态模型状态严格满足 `PPO / SFT = 2.25`、`GRPO / PPO = 0.50`、`DPO(online Ref) == GRPO`、`SFT` 与 `DPO` 的 KV Cache 均为 `0.0`。
- 70B 64× H100 上，均匀长度 PPO 的 `rollout_share > 0.60`，3× 长尾 GRPO（$G=8$）的 `rollout_share > 0.55`；开启 Prefix Caching 严格降低活跃 KV Cache；五项阶段占比之和等于 `1.0`（舍入误差内）。
- 使用 `run_answers.py` 导出 7B（8× H100）与 70B（64× / 32× H100）全量对比表，并核对 `old_log_prob` 重算 vs `bypass_mode` 消融。

<details>
<summary>详解与参考答案</summary>

1. **核心建模推导**：
   - **静态状态**：可训练模型按 $P \times 16 / 2^{30}\,\text{GiB}$ 计算，冻结模型按 $P \times 2 / 2^{30}\,\text{GiB}$ 计算。PPO 含 2 个可训练（Actor + Critic）+ 2 个冻结（Ref + RM）= `36P`；GRPO（规则验证）含 1 可训练 + 1 冻结 = `18P`，静态显存恰好为 PPO 的 50%。
   - **KV Cache 共享**：单 token KV 占 $2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot w_{\text{bytes}}$ 字节。无 Prefix Caching 时 $B_p \cdot G$ 条轨迹各自保存完整 $L_p + L_r$；开启后 Prompt 段只需保存 $B_p \cdot L_p$，Response 段仍需保存 $B_p \cdot G \cdot L_r$（70B $G=16$ 时从 `1,600.00 GiB` 降至 `1,300.00 GiB`，省下 300 GiB）。
   - **长尾同步 Decode**：每个 `TP` 副本每步必须从 HBM 读入 `2P / TP` 字节权重加上活跃 KV 字节，与该步算力时间 `2P * active_batch / (TP * eff_flops)` 取 Roofline 最大值。即便后 4,096 步只剩极少数长尾序列存活，每步权重搬运量丝毫不减，因此 Rollout 耗时几乎随 $L_{\max}$ 线性膨胀。
2. **完整代码与运行命令**：实现见 [code/answers.py](code/answers.py)（L627—L952 与 L1193—L1449），CLI 导出脚本见 [code/run_answers.py](code/run_answers.py)（内存中完成 `json.dumps(..., allow_nan=False)` 后通过同目录临时文件 `O_CREAT | O_EXCL | O_NOFOLLOW` + `os.fsync` + `os.link` 崩溃原子且无覆盖地写出，同时拒绝 `..` 穿越与用户祖先软链接）。
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture/code/run_answers.py \
     --output-dir /tmp/sec10_01_verify
   ```
3. **关键实测结果与硬件验证边界**：
   - 7B（8× H100，3× 长尾 `response=1024, max=3072`）：SFT `1.24 s`、DPO `3.18 s`、PPO `23.33 s`（Rollout 83.2%）、GRPO $G=4/8/16$ 分别为 `30.22 s`（74.0%）／`41.92 s`（62.8%）／`65.33 s`（52.4%）。
   - 70B 32× H100 压力测试：4 模型 PPO 静态状态达 `73.34 GiB/GPU`（剩余仅 `3.53 GiB/GPU`），GRPO $G=8$ 静态状态降至 `36.67 GiB/GPU`（含 KV 剩余 `22.70 GiB/GPU`）。
   - **需要真实多机 GPU 补充验证的项**：本分析模型未计入 TP 逐层小包 AllReduce 延迟、PagedAttention 显存碎片、激活重算（8P FLOPs）与跨机 RDMA 权重同步拥塞；真实集群上线前需以实际 Nsight／`verl` `timing_raw` 剖面校准 `decode_bw_eff` 与 `sync_bw_gb_s`。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | DPO 和 PPO／GRPO 最本质的系统区别是什么？为什么不能把 DPO 简单理解成“更快的在线 RL”？ | DPO 是**离线（off-policy）单循环**：消费磁盘上固定好的 `(x, y_w, y_l)` 对，无 Rollout、无 Critic、无 RM，甚至可离线预计算 Ref log-prob；PPO／GRPO 是**在线（on-policy）多角色闭环**，必须在每步用最新策略自回归生成新轨迹并实时评估，因此迫使集群引入推理引擎与跨引擎权重同步。两者不仅是速度差异，更是探索分布是否随策略实时演化的范式差异。 |
| **基础解释** | GRPO 取消 Critic 后省掉了多少显存？它的代价转嫁到哪里去了？ | 以 70B BF16+AdamW（`16P` 可训练、`2P` 冻结）为例，4 模型 PPO（Actor+Critic+Ref+RM）静态模型状态为 `36P`（`2,346.93 GiB`），规则验证 GRPO（Actor+Ref）降至 `18P`（`1,173.47 GiB`），**精确砍半**；但代价转嫁给了 **$G$ 路并发 Rollout**：不仅单步生成的响应 token 放大 $G$ 倍、KV Cache 随 $G$ 暴涨（70B $G=16$ 时活跃 KV 达 `1,300 GiB`，反超 Actor 静态状态），还会出现全对／全错组零方差浪费采样的问题。 |
| **实现分析** | 为什么 `verl` 默认要在训练引擎里重算一遍 `old_log_prob`，而不是直接拿 vLLM／SGLang 采样时算出来的 `rollout_log_probs`？ | 推理引擎（PagedAttention／动态批处理／特定精度归约）与训练引擎（FlashAttention 打包／FSDP 或 Megatron 切分）对同一份权重输出的 token log-prob 存在微小数值失配。直接复用会导致更新第一步尚未改权重时重要性采样比 $r_t = \exp(\log\pi_\theta - \log\pi_{\text{old}}) \ne 1$，污染裁剪与梯度方向；因此 `verl` 默认采用 Decoupled Mode 重算近端锚点 `old_log_prob`（实测 70B 长尾 GRPO 中仅增 6.6% 步时），仅在开启配套纠偏时才允许 `bypass_mode`。 |
| **实现分析** | `verl` 源码里的 GRPO 优势和 KL Penalty 与 DeepSeekMath 原论文有哪些容易踩坑的实现细节差异？ | 至少四点：① `core_algos.py` 用 `torch.std` 默认 Bessel 样本标准差（`correction=1`）加 `1e-6`，小 $G$ 时与总体标准差有 $\sqrt{(G-1)/G}$ 缩放差，并支持 Dr.GRPO（`norm_adv_by_std_in_grpo=False`）；② 损失聚合默认全局 `token-mean` 而非原论文 `seq-mean-token-mean`；③ `compute_policy_loss_vanilla` 内置非对称裁剪与负优势 Dual-Clip（`clip_ratio_c=3.0`）；④ `kl_penalty` 除 `k3` 钳位外，还支持 `k3+` 直通估计器（前向 $k_3$、反向借道 $k_2$ 梯度）。 |
| **方案选择** | 如果你的团队只有 32 张 80 GiB H100 想微调 70B 推理模型，选 PPO 还是 GRPO？如果必须保留 Critic，系统层要做什么改造？ | 优先选规则验证的 **GRPO**（`18P` 仅占 `36.67 GiB/GPU`，无需激进卸载即可留足激活与 KV 空间，同时用 `sleep_replicas` 实现训推共置分时复用 HBM）。若业务场景无确定性验证器、必须上 4 模型 PPO，32 卡常驻 `73.34 GiB/GPU` 必然 OOM，系统层必须引入**训推共置显存休眠 + 优化器／参数 CPU Offload**（见下节 `10.02`），或采用更小尺寸的 Critic／RM、LoRA 共享基座（`ref_in_actor=True`）。 |
| **排障验证** | 上线 GRPO 后发现集群 GPU 利用率周期性归零、单步耗时从 30 秒飙到 180 秒，且 Loss 偶尔发散，你按什么顺序定位？ | 第一步看 `timing_raw` 拆分：若 `gen` 占 60%—80%+，检查 $L_{\max}/\bar{L}_r$ 与各副本完成时间差，定位是否被极少数死循环／超长思考链拖垮同步栅栏（需设最大长度截断或切异步局部 Rollout）；第二步看零方差组比例，排查是否存在大量全对／全错题目导致有效梯度归零；第三步检查 `actor/pg_clipfrac`、`actor/ppo_kl`、`actor/old_logprobs_mismatch_count` 与 KL 类型（确认未误把单点可负的 `k1` 直接当作非负 KL Loss，且未在无纠偏下乱开 `bypass_mode`）。 |

---

## 8. 适用范围与延伸

- **本节的简化与未覆盖边界**：
  1. **未展开共置卸载与分离式调度细节**：本节仅在 `PPOTrainerSync` 中点出了 `sleep_replicas` 与 `update_weights` 的生命周期位置，关于“训推共置（Colocated）+ CPU Offload vs 训推分离（Disaggregated）资源配比”将在下一节 [10.02 Rollout 与训练共置 vs 分离及显存卸载](../02-colocated-vs-disaggregated-offloading/README.md) 深入定量拆解。
  2. **未展开跨引擎权重同步传输机制**：本节分析模型将权重同步简化为单次 `2P / sync_bw`，真实集群中 FSDP／Megatron 到 vLLM／SGLang 的分桶重构、NCCL Broadcast 与 CUDA IPC 零拷贝将在 `10.03` 专题讲解。
  3. **未展开异步流水线与部分轨迹复用**：本节聚焦同步步（`PPOTrainerSync`），长尾轨迹生成导致的 GPU 空转、Partial Rollout 与异步 Off-Policy 过时度（Staleness）控制将在 `10.04` 展开。
  4. **未覆盖真实多卡 GPU 微基准**：本文 CPU 实验已完全验证算法数学、自动求导与分析模型的一致性，但未在真实多机 H100 集群采集 `verl` 运行态 trace。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
