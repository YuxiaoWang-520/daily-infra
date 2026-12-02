---
title: "学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "07-training-data-and-optimization"
section: "07"
article_id: "07.07"
legacy_seq: 38
topics: [learning-rate, warmup, scheduler, optimizer-step, token-budget, checkpoint]
prerequisites: ["17", "22", "34", "35", "36", "37"]
source_checked_at: "2026-12-02T11:07:28.963345+08:00"
---

# 学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？

<!-- textbook-nav -->
> 所属章节：[第 7 章：训练数据流、混合精度与优化动力学](../README.md) ｜ 本节编号：`07.07`（原第 38 篇） ｜ 发布日期：`2026-12-02`
> 上一节：[累积与分片场景下的全局梯度范数裁剪](../06-global-gradient-norm-clipping/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> 学习率调度需要同时定义曲线、进度单位和取样时点。梯度累积会让 microbatch 次数多于更新次数；AMP 跳步会让尝试次数多于实际更新次数；变长 batch 又会让每次更新包含不同数量的有效 token。先决定希望曲线跟随什么进度，再保存并恢复相应计数，才能避免换并行规模、累积长度或恢复训练后悄悄换了一条学习率序列。

## 1. 同样写着“第 1000 步”，为什么学习率不同？

假设一份梯度需要累计 `4` 个 microbatch 才执行一次优化器更新。处理了 `1000` 个 microbatch，实际只到第 `250` 次更新。如果 warmup 配成 `1000`，每个 microbatch 调一次调度器，和每次优化器更新后调一次，升温速度就差了 `4` 倍。

再考虑一次真实 CPU 小实验：学习率依次计划为 `0.05`、`0.125`、`0.2`；第二个累积窗口因梯度为 Inf 被 AMP 跳过。如果按实际 SGD 调用推进，第三个窗口使用 `0.125`；如果每个尝试窗口都推进，第三个窗口就使用 `0.2`。两种政策在同一份数据上产生不同更新。

本篇围绕一个问题展开：**学习率应该随着哪一种进度变化，怎样让初始值、累积、跳步与恢复都遵循同一约定？** 我们用手算曲线、真实 PyTorch CPU 实验和当前源码逐层回答，而不是把 `scheduler.step()` 当成知道训练进度的自动计数器。

前置阅读：[第 17 篇：累积与梯度通信](../../05-distributed-parallelism/01-ddp-gradient-overlap/README.md)、[第 22 篇：恢复进度](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md)、[第 34 篇：有效 token 与损失分母](../03-length-bucketing-sequence-packing/README.md)、[第 35 篇：AMP 跳步](../04-amp-loss-scaling-skipped-steps/README.md)、[第 36 篇：AdamW](../05-adamw-state-weight-decay-precision/README.md)、[第 37 篇：裁剪的更新边界](../06-global-gradient-norm-clipping/README.md)。

## 2. 先区分学习率、曲线与计数

### 2.1 学习率控制的是一次更新的尺度

在没有动量和衰减的 SGD 中：

$$
\theta_{u+1}=\theta_u-\eta_u g_u.
$$

$\theta$ 是参数，$g$ 是本次梯度，$\eta$ 是学习率。例如参数为 `1`、梯度为 `2`、学习率为 `0.1`，更新后为 `0.8`。AdamW 的方向还经过历史统计归一化，但学习率同样参与缩放最终的更新项；它并不直接等于“每次改动参数的百分比”。

**调度器负责选择学习率，优化器负责使用它更新。** 在本篇所用的普通 PyTorch 优化器中，更新前的 `optimizer.param_groups[i]["lr"]` 才是这次调用会读取的值。更新后调用调度器通常设置的是下一次使用的值。

### 2.2 给“步”补上单位

| 计数 | 本篇定义 | 累积或跳步后怎样变化 |
| --- | --- | --- |
| microbatch 次数 | 分次处理小批数据的次数 | 一个更新窗口可以增加多次 |
| window／尝试次数 | 完成一个累积窗口并尝试更新的次数 | AMP 跳步的窗口也计入 |
| update 次数 | 本例普通优化器的 `step()` 确实调用并完成的事件数 | 被 GradScaler 拦住时不增加 |
| seen tokens | 所有已处理窗口的全局有效目标 token 数 | 跳步窗口也计入，表示处理过的数据暴露量 |
| updated tokens | 实际执行更新的窗口所包含的全局有效目标 token 数 | 跳步窗口不计入，是本篇明确定义的另一种政策 |

这里的更新事件不保证参数发生数值变化：学习率为 `0`、梯度为零等情况，都可能执行了优化器但参数未动；更不保证 loss 一定下降。本篇另有真实的零学习率对照，不通过“参数是否变化”猜测事件是否发生。

最后两行是两种不同的 token 时钟（用累计进度为曲线计时），不是全行业统一命名。只写 `consumed_tokens` 不足以判断它在跳步时会不会前进；训练栈必须写清政策。

### 2.3 没有一种单位适合所有目标

希望每次实际更新沿着既定序列前进，可以选择 update 时钟。希望在固定的数据暴露预算内衰减，可以选择 seen-token 时钟。希望只给实际更新的窗口累计 token 进度，可以选择 updated-token 时钟。按 epoch 调度，也需要定义一轮数据的边界以及何时调用。

如果目标本来就是按尝试窗口推进，那么跳步后仍推进并非接口错误；但它与“每次实际更新一档”不同。错误来自**配置想表达一种政策，代码却执行了另一种政策**。本文的 AMP 主实验采用实际更新时钟，同时保留按尝试窗口推进的对照。

## 3. 一条能手算的 warmup 与衰减曲线

### 3.1 warmup 先控制初期步长，不保证所有训练都会稳定

warmup 是在训练开始的一段进度内，把学习率从较小值逐渐升到目标值。对相同的 SGD 梯度，更小的学习率直接减小本次更新，避免一开始就采用过大的步长；之后再按计划衰减。

Goyal 等的原论文讨论大 batch SGD：把多个小 batch 更新近似为一次大 batch 更新，需要这些更新期间梯度没有改变太多。论文指出训练初期参数变化快时，该近似容易失效，并采用逐渐增加学习率的 warmup。这个解释和 ImageNet／SGD 实验有明确范围，不代表所有 AdamW 模型的 warmup 都只由同一个原因决定。[原论文 v2，§2.1—2.2](https://arxiv.org/html/1706.02677v2)、[阅读笔记](evidence/paper-notes.md)

因此，warmup 的时长、起点、峰值和后续曲线都属于训练方案。它不会修复错误的 loss 分母、非有限数据或错误恢复的优化器状态，也不是训练质量的通用保证。

### 3.2 先定义进度，再写公式

令 $c$ 为已经完成的进度，单位可以是 update 或有效 token。设总预算 $T>W\ge0$，其中 $W$ 是 warmup 长度；峰值为 $\eta_{\max}>0$，衰减终值为 $\eta_{\min}$，初始比例为 $a\in[0,1]$。本题选择：

$$
\eta(c)=
\begin{cases}
\eta_{\max}\left[a+(1-a)c/W\right],&0\le c<W,\ W>0,\\
\eta_{\min}+\dfrac{\eta_{\max}-\eta_{\min}}{2}
\left[1+\cos\left(\pi\dfrac{c-W}{T-W}\right)\right],&W\le c\le T,\\
\eta_{\min},&c>T.
\end{cases}
$$

升温段是线性插值。衰减段把 $c-W$ 映射到 `[0,π]`：`cos(0)=1`，对应峰值；`cos(π)=-1`，对应终值。`W=0` 时直接从衰减段开始。本题预算结束后保持终值；这是明确的教学设计，不是对所有 PyTorch 内置调度器的承诺。`min_lr` 指衰减终值，若初始比例为零，升温起点仍可小于它。

余弦段可与 SGDR 论文 §3、公式 **（5）** 对照；SGDR 还包含学习率重启政策。本题只使用一个余弦衰减段，不实现其周期性重启。**warm restart（重启）与初期 warmup（逐渐升温）是不同概念。**[SGDR v5](https://arxiv.org/html/1608.03983v5)

### 3.3 第一次更新到底用哪个点？

本题约定：**下一次更新使用 $\eta(c_{\mathrm{before}})$；执行更新后再增加进度，为下一次准备学习率。** 取 `peak_lr=0.2`、`a=0.25`、`W=2`、`T=6`、`min_lr=0`：

| 更新前已经完成 c 次更新 | 下一次可用学习率 | 含义 |
| --- | --- | --- |
| `0` | `0.05` | 第一次更新使用初始档 |
| `1` | `0.125` | 第二次更新使用升温中间档 |
| `2` | `0.2` | 完成两次更新后达到峰值，第三次使用峰值 |
| `3` | `0.1707106781` | 余弦衰减 |
| `4` | `0.1` | 衰减中点 |
| `5` | `0.0292893219` | 接近预算末尾 |
| `6` 及以后 | `0` | 本题保持衰减终值 |

有的训练栈使用从 `1` 开始的更新序号取样，会在另一处达到峰值。不能只比较配置里的 `warmup_steps=2`，就认定实际序列相同。先比较第一档、边界档以及日志记录的是本次值还是下次值。[真实 LambdaLR 对照](evidence/runs/cpu/results.json)

### 3.4 原始 Transformer 并不是这条“独立峰值＋余弦”曲线

Transformer 原论文 §5.3、公式（3）使用：

$$
\eta(s)=d_{\mathrm{model}}^{-1/2}
\min\left(s^{-1/2},\ s\,W^{-3/2}\right),\qquad s\ge1.
$$

这里 $s$ 是正的、从 `1` 开始的训练步，$d_{\mathrm{model}}$ 是模型宽度。升温后按逆平方根衰减；不是余弦。两项在 $s=W$ 相交，因此峰值为 $1/\sqrt{d_{\mathrm{model}}W}$。若模型宽度不变而增加 $W$，峰值也会降低，不能说“只延长升温，其他不变”。

取论文中的 `d_model=512`、`W=4000`，在 `s=2000`、`4000`、`8000` 的学习率约为 `0.000349386`、`0.000698771`、`0.000494106`。[原论文 v7，公式（3）](https://arxiv.org/html/1706.03762v7)、[完整公式实现与测试](code/answers.py)。这些数值是公式计算，不是本篇训练 Transformer 的结果。

## 4. 累积、跳步与有效 token 怎样改变进度？

### 4.1 累积窗口内，不把每次 backward 当成一次更新

多个 microbatch 在相同参数上累积梯度。单次更新采用窗口整体的梯度与正确损失分母，再使用一个学习率。若目标是每次实际更新前进一档，窗口内不推进该调度器；不要让最后一个 microbatch 之前的多次调用把曲线提前消耗掉。

把累积次数从 `4` 改成 `8`，但保留相同 update 预算，会改变每次更新的数据量；保留相同 microbatch 预算又会改变更新次数。这是训练方案的变化，不是某个整数计数器能自动消除的差异。可比实验需要同时记录有效 batch、总数据预算和学习率单位。

### 4.2 一个含跳步的四窗口例子

每个 microbatch 的数字表示它贡献的**全局有效目标 token 数**。第二个窗口被跳过：

| 窗口 | 各 microbatch 有效 token | 优化器执行？ | 累计 microbatch | 累计 update | seen tokens | updated tokens |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | `[2,2]` | 是 | `2` | `1` | `4` | `4` |
| `2` | `[4,4]` | 否 | `4` | `1` | `12` | `4` |
| `3` | `[1,3]` | 是 | `6` | `2` | `16` | `8` |
| `4` | `[2,6]` | 是 | `8` | `3` | `24` | `16` |

按 update 时钟，下一档取 `η(3)`；按 seen tokens 取 `η(24)`；按 updated tokens 取 `η(16)`。注意后两种的 $W$ 和 $T$ 也必须换成 token 单位，不能拿 `24 token` 直接代入原来表示 `6 update` 的预算。

```mermaid
flowchart TD
    A["窗口内累计多个 microbatch；scale 保持一致"] --> B["完成梯度同步、unscale 与必要裁剪"]
    B --> C["用当前学习率尝试 optimizer step"]
    C --> D{"本例普通优化器确实执行？"}
    D -- "是" --> E["updates + 1；updated_tokens + 本窗口有效 token"]
    D -- "否" --> F["updates 与 updated_tokens 保持"]
    E --> G["两种情况都增加 windows、microbatches、seen_tokens"]
    F --> G
    G --> H["按显式选定的时钟取进度；准备下一次学习率"]
```

[图源](figures/schedule-clocks.mmd) 描述本篇计数政策，不是实测 GPU 时间轴。若策略是按实际更新推进，跳步时也保持当前档；若策略是按 seen tokens 推进，跳步后进度仍会改变。

### 4.3 什么时候 step 调度与 token 调度等价？

若每次实际更新恒定包含 $B$ 个有效 token，且两种政策同样处理跳步，则 $c_{\mathrm{token}}=B\,c_{\mathrm{update}}$。同时设置 $W_{\mathrm{token}}=B W_{\mathrm{update}}$、$T_{\mathrm{token}}=B T_{\mathrm{update}}$，曲线中的比例不变，两条序列可以对应。

当有效 token 数变化，或一条时钟计入了跳步窗口、另一条没有，这个等式就不再成立。按 token 调度可以把预算与数据暴露联系得更直接，但不保证改变 batch 后训练轨迹或质量不变：梯度噪声、更新次数、优化器统计和数据顺序仍可能不同。

### 4.4 “全局 token”不能简单乘 GPU 总数

先定义 token：本文指实际参与 loss 的目标位置，排除 padding 与被忽略的 label。若 DP 的两个数据副本分别处理互不重叠的 `100`、`120` 个有效位置，则合计 `220`。若每个数据副本又在 `4` 个 TP rank 上执行同一批数据，不能再乘 `4`，得到虚假的 `880`。PP 的多个 stage 也不是额外的训练样本。

应根据数据分片和复制关系统计每次数据暴露中的有效位置；同一训练样本在之后再次被读取，属于新的暴露，不是永久按样本 ID 去重。CP 等布局还要明确目标位置由谁统计。本文的计数练习接收已经正确得到的全局计数，没有运行分布式 token 归约，不提供适用于所有拓扑的 world-size 公式。

## 5. PyTorch 的调度器实际做了什么？

### 5.1 三份版本证据分开

今天实际 fetch 官方默认分支 `main`，固定：

`8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe`

GitHub 最新稳定发行记录是 `v2.15.0`（`2026-10-28`），tag 对应：

`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`

实际 CPU 运行环境为 Python `3.12.16`、PyTorch `2.15.0`，构建 SHA 为 `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`，macOS arm64，CUDA 不可用。没有编译运行今天的源码 checkout。[源码更新与比较](evidence/source-update.json)、[实际环境与结果](evidence/runs/cpu/results.json)

三个相关文件在 main 与稳定 tag 间均非全文相同；本篇比较的六个调度器方法 AST 相同，也不能据此断言所有依赖和后端行为相同。实现论断固定到具体符号，运行论断固定到本机构建。

### 5.2 构造 LambdaLR 就设置第一档

先回答“我还没有手动 step，为什么学习率已经从 `0.2` 变成 `0.05`？”

1. `LRScheduler.__init__` 记录 `initial_lr`／`base_lrs`，保存 `last_epoch`。
2. 构造末尾执行 `_initial_step()`，其中调用一次 `step()`。
3. 在默认 `last_epoch=-1` 的初始化路径，进度变成 `0`。
4. `LambdaLR.get_lr` 计算 `base_lr × lambda(0)`，写回 optimizer 的参数组。

本例传入的函数是 `plan.lr_at(c)/plan.peak_lr`，所以 `0.2×0.25=0.05`。第一次优化器更新应该直接使用它；如果先手动 `scheduler.step()`，就提前跳到 `0.125`。[固定初始化 L145—180](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/optim/lr_scheduler.py#L145-L180)、[固定 LambdaLR 计算 L461—466](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/optim/lr_scheduler.py#L461-L466)

实际 CPU 实验中，参数初始为 `1`、梯度为 `1`。正确顺序第一次更新后为 `0.95`；先调度再更新则为 `0.875`，并收到顺序警告。[order_demo](code/runtime_demo.py)、[真实结果](evidence/runs/cpu/results.json)

### 5.3 last_epoch 不会读懂你的数据循环

普通 `step()` 路径会增加 `last_epoch`，求下一个值，再写入参数组。变量名字叫 `last_epoch`，并不意味着它知道一个 epoch 包含多少 microbatch；你每个 batch 调一次，它就按这个调用频率前进。`LambdaLR` 也不知道一次 AMP 尝试是否跳过了更新。[固定更新路径 L279—301](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/optim/lr_scheduler.py#L279-L301)

官方常见示例把调度放在 optimizer 更新之后。本篇让它每次实际更新后调用一次，因此 `last_epoch` 与该事件计数对应。其他调度器还有不同接口，例如 `ReduceLROnPlateau` 接收指标；不能给所有 `step()` 都塞入一个 token 数来实现 token 调度。需要显式的 token 进度实现或训练框架支持。[PyTorch 2.15：How to adjust learning rate](https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate)

### 5.4 AMP 的返回值为什么不能告诉你是否更新？

在本篇核对的普通 GradScaler 路径，`_maybe_opt_step` 只有在非有限标志允许时才调用 `optimizer.step()`，并返回其结果。普通 SGD 的正常调用也可以返回 `None`，所以 `scaler.step(...) is None` 不能作为跳步判据。[固定源码 L368—378](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/amp/grad_scaler.py#L368-L378)

本机使用一个普通、非 fused 的 SGD 和 CPU GradScaler，通过优化器公开的 step post-hook 记录真实调用。四个窗口的返回值全是 `None`，实际调用却为 `[是,否,是,是]`。采用实际更新时钟时，三次调用分别使用 `0.05`、`0.125`、`0.2`，最终参数为 `0.625`。按尝试时钟则分别使用 `0.05`、`0.2`、约 `0.17071`，最终参数约为 `0.5792893`。

这里的 hook 方法有明确边界：如果 fused／自定义优化器的外层 `step()` 始终被调用、内部再决定是否跳过，hook 不能直接表示参数更新被应用。真实训练应使用对应训练栈可靠的事件反馈，并让需要一致更新的 rank 遵循同一决定。单个 scale 的变化，也不能替多优化器分别判定更新。本篇没有声称解决所有 AMP 后端的跳步检测。[完整 CPU 实验](code/runtime_demo.py)、[前置 AMP 边界](../04-amp-loss-scaling-skipped-steps/README.md)

## 6. 恢复后学习率日志正确，为什么实际更新却错了？

### 6.1 只存一个整数不够

checkpoint 至少需要把本次方案依赖的状态放在同一个一致边界：模型、优化器、调度器、曲线配置、进度单位与计数；使用 AMP 时还需要 GradScaler 状态。若要完整恢复训练，还包括数据位置、随机状态等前置文章中的内容。

`LambdaLR.state_dict()` 不会保存普通 Python lambda／函数的实现。本机保存结果的 `lr_lambdas` 为 `[None]`。恢复时必须重建同一函数与配置，而不是假定加载 `last_epoch` 就恢复了所有规则。[固定 state_dict／load_state_dict L397—438](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/optim/lr_scheduler.py#L397-L438)

### 6.2 调度器先构造，再加载优化器状态

本篇单优化器恢复顺序如下。`parameter` 已从保存的参数恢复；完整可运行代码见 [resume_demo](code/runtime_demo.py)。

```python
plan = Schedule(**saved["schedule_config"])
optimizer = torch.optim.SGD([parameter], lr=plan.peak_lr, momentum=0.9)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lr_lambda=lambda c: plan.lr_at(c) / plan.peak_lr
)
scheduler.load_state_dict(saved["scheduler"])
optimizer.load_state_dict(saved["optimizer"])
counters = Counters(**saved["counters"])
```

原因是调度器构造会写学习率。如果先加载优化器，再构造调度器，可能覆盖保存的当前学习率。之后只加载调度器状态，也不等于把 optimizer 的参数组恢复正确。[官方恢复警告与示例](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html)、[固定状态加载 L192—199](https://github.com/pytorch/pytorch/blob/8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe/torch/optim/lr_scheduler.py#L192-L199)

### 6.3 用下一次更新验证，别只看截图里的曲线

真实实验使用带 `0.9` momentum 的 SGD，先运行两个更新，再将参数、优化器、调度器、配置和计数通过内存 `torch.save`／`torch.load(weights_only=True)` 往返保存。之后比较剩余三个更新：

| 恢复方式 | 下一次 optimizer 实际 lr | scheduler.get_last_lr | 结论 |
| --- | --- | --- | --- |
| 正确顺序 | `0.2` | `0.2` | 学习率、参数、momentum 的后续序列与连续运行逐项相同 |
| 优化器先加载，之后才构造调度器 | `0.05` | `0.2` | 日志可能看似正确，下一次实际更新已不同 |

因此，恢复验收应同时比对下一次要使用的参数组学习率、对应计数、优化器状态和接下来若干次更新。本文实验是固定合成梯度下的 CPU 对照，未验证完整训练的数据／随机状态恢复，也没有在该恢复实验中启用 AMP。[真实恢复记录](evidence/runs/cpu/results.json)

## 7. 工程上怎样选择与验证？

| 目标或现象 | 选择与代价 |
| --- | --- |
| 固定每次实际更新的学习率序列 | 在相应 optimizer 的真实更新事件后推进；跳步多时，同一序列会花费更多尝试窗口和数据暴露 |
| 固定处理数据预算的衰减位置 | 明确定义 seen-token 单位；跳过的窗口仍消耗预算，实际更新次数可能减少 |
| 变长 batch 或 packing 后曲线改变 | 检查有效目标 token、忽略位置和全局重复计数；token 时钟需要正确汇总，不能自动消除所有 batch 影响 |
| batch／GPU 数增加后想提高学习率 | Goyal 的线性缩放有 SGD 与近似条件；不要无条件把学习率乘 GPU 数并推广到所有 AdamW 配置 |
| 第一档或峰值早了一次 | 核对初始化、采样起点、scheduler 调用顺序和日志时点，打印短序列再上长任务 |
| 恢复后 loss 变化，但 scheduler 日志正常 | 先检查 optimizer 参数组的真实 lr、momentum／Adam 状态、计数与函数配置是否同时恢复 |

调度公式的标量计算通常很小，但全局有效 token 的汇总可能需要通信；为获取标量进行不必要的 CPU／设备同步也会增加等待。尽量利用已有的可靠计数，在清楚拥有关系的参与组内汇总。本文没有测量此类开销，不提供 GPU 吞吐收益百分比。

建议每个更新边界至少能追溯：尝试窗口、实际更新计数、有效 token 政策、当前曲线配置、本次 optimizer 的 lr、跳步事件和下一档 lr。多参数组需要逐组记录；本篇 CPU 例子只使用一个参数组。把“本次使用的值”和“更新后准备的值”分开，避免同一条日志在恢复前后换了含义。

## 8. 两道练习与完整答案

### 练习一：写一条进度单位明确的曲线

从 [exercises.py](code/exercises.py) 的 `exercise_one` 开始。不依赖 PyTorch，实现第 3 节分段公式。输入已经完成的非负整数进度、同单位的 warmup／total、峰值、起始比例和衰减终值。输出下一次可用的学习率。

验收：默认参数下 `c=0,1,2,4,6` 得到 `0.05,0.125,0.2,0.1,0`；预算结束保持终值；`W=0` 无除零；拒绝负数／浮点计数、布尔、非有限学习率和 `T<=W`。将 update 计划乘以恒定每次 token 数，验证曲线可对应；再用变长窗口构造不对应的例子。

<details>
<summary>详解：先约定 c，再处理边界</summary>

参考实现 [Schedule.lr_at](code/answers.py) 先验证整数进度，把超过总预算的部分 clamp 到终点；warmup 段做线性插值，衰减段归一化到余弦的半周期。`W=0` 直接走衰减，不执行 `c/W`。配置不可变，避免运行到一半被意外改动。

在固定 `B=4` token／update 且跳步政策一致的条件下，`W=2,T=6` 的 update 曲线，与 `W=8,T=24` 的 token 曲线满足 `η_update(u)=η_token(4u)`。完整测试同时包含反例：相同 update 次数但有效 token 不同，会处在不同 token 进度。

额外的 `noam_rate` 单独实现原始 Transformer 公式，采用正的 `1` 起始索引，不能把本题的 `c=0` 直接塞入 `s^-1/2`。两种公式在代码和资料中保持分开。

</details>

### 练习二：跳步后怎么计数，恢复后怎么验收？

实现 `exercise_two(windows, clock)`：每个窗口提供一组已经正确汇总的全局有效目标 token，以及显式布尔 `optimizer_ran`。返回每个窗口结束后的所选进度。仅支持 `updates`、`seen_tokens`、`updated_tokens`，不得通过 `step()` 返回值或参数变化推断事件。

验收：第 4 节四个窗口结束后，三种计数分别为 `3`、`24`、`16`，microbatch 总数为 `8`；窗口必须包含正的有效 token 总量，可包含个别零 token microbatch。把计数保存成字典再恢复，拒绝不可能的状态，例如“没有更新却有 updated tokens”。然后运行原生 CPU 对照，解释顺序错误、AMP 跳步与恢复覆盖为什么产生不同结果。

<details>
<summary>详解：事件来源与计数政策分开</summary>

[Counters.after_window](code/answers.py) 对所有窗口增加 seen tokens、window 和 microbatch 数，只在显式事件为真时增加 updates 与 updated tokens。它返回新对象，不改旧状态。构造时验证更新数不大于窗口数、更新 token 不大于 seen token，以及空历史、全部更新、全部跳步等一致性条件。

恢复不是随便加载几个整数：没有窗口的历史不能已经有 token，没有更新不能已经有 updated tokens；每个被跳过的窗口也应至少对应一个 seen token。测试先复现了四种不可能状态被错误接受的问题，再补上这些校验；原始失败记录和修正后的测试一起归档。

原生 [amp_demo](code/runtime_demo.py) 用普通 SGD 的公开 post-hook 取得本例可靠事件；[resume_demo](code/runtime_demo.py) 实际进行可信内存序列化，并比较连续运行和正确恢复的后续 lr、参数及 momentum。它还保留错误恢复顺序的反例。完整答案没有依赖未公开的调度器内部计数标志判断每次跳步。

这些合成例子把 token 计数与控制流程绑定，用固定小梯度展示顺序；它们没有运行真实变长语料的损失，也没有实现分布式 token 汇总。真实训练需自行提供正确全局 token 和对应优化器的更新事件。

</details>

在本篇目录使用现有环境运行：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p test_answers.py -v
<ruff> check code
<ruff> format --check code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/my-lr-clock-run
```

输出目录不能已经包含 `results.json`，程序拒绝覆盖。完整契约、答案入口与限制见 [代码说明](code/README.md)；真实命令、代码哈希和退出码见 [运行清单](evidence/runs/manifest.json)。

## 9. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 学习率曲线还需要定义什么？ | 横轴单位、采样时点、起始索引、warmup／总预算及终点政策 |
| 基础解释 | 4 个 microbatch 累积后更新一次，调度器该调几次？ | 若按实际更新计时，是一次；其他政策必须明确，不能混用计数 |
| 实现分析 | 构造 LambdaLR 后为何第一档已经改变？ | 初始化调用 step，默认索引到 0，由 base_lr 与函数共同设置初始值 |
| 实现分析 | scheduler.step 放在 optimizer.step 前有什么影响？ | 可能跳过第一档；用小梯度直接检查第一次实际使用的学习率 |
| 实现分析 | scaler.step 返回 None 是否代表跳步？ | 否，普通优化器成功执行也可返回 None；需对应路径可靠的更新事件 |
| 方案选择 | token 调度比 step 调度一定更好吗？ | 取决于要保持更新序列还是数据暴露预算，变 batch 仍会影响噪声与状态 |
| 方案选择 | 变长 batch 的 token 怎么数？ | 定义有效目标位置；合并不同数据的贡献，避免 TP／PP 等副本重复计数 |
| 方案选择 | 原始 Transformer 增加 warmup 后峰值不变吗？ | 不变的是自定义独立峰值方案；原公式峰值与 W 的平方根成反比 |
| 排障验证 | 恢复后 get_last_lr 正确就够了吗？ | 不够，构造顺序可能覆盖 optimizer lr；比较下一次实际使用值与后续状态 |
| 排障验证 | lr 为零，参数没变，能判定 optimizer 没执行吗？ | 不能，调用和状态事件不等于参数数值变化；本篇有真实零 lr 反例 |

## 10. 适用范围与延伸

本篇实际运行有限数值教学模型、一个参数组的普通 CPU SGD／LambdaLR、CPU GradScaler 跳步及固定梯度 checkpoint 往返。未运行 CUDA FP16、fused／自定义 AMP 优化器、多优化器协调、多机 token 归约、完整模型训练或训练质量对比；没有验证完整的数据、随机状态与分布式恢复。

原始论文的梯度近似条件、三种曲线的差异、main／稳定 tag／本机构建，以及合成实验与训练效果，都在文中分别标明。下一步可以转向推理服务：在线压测的开环与闭环有什么不同，测得的吞吐和尾延迟能否支撑容量规划？

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [Wiki 索引](../../index.md)。
