---
title: "训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？"
date: "2026-12-01"
timezone: "Asia/Shanghai"
status: published
chapter: "07-training-data-and-optimization"
section: "06"
article_id: "07.06"
legacy_seq: 37
topics: [gradient-norm, gradient-clipping, accumulation, FSDP, DTensor]
prerequisites: ["17", "21", "35", "36"]
source_checked_at: "2026-12-01T11:06:04.476708+08:00"
---

# 训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？

<!-- textbook-nav -->
> 所属章节：[第 7 章：训练数据流、混合精度与优化动力学](../README.md) ｜ 本节编号：`07.06`（原第 37 篇） ｜ 发布日期：`2026-12-01`
> 上一节：[AdamW 状态、解耦权重衰减与更新精度](../05-adamw-state-weight-decay-precision/README.md) ｜ 下一节：[学习率调度时钟、warmup 与跳步恢复](../07-learning-rate-schedule-clocks/README.md) ｜ [全书总目录](../../index.md)

> 全局梯度范数描述的是一次更新所用的那一份逻辑梯度：先完成有效批次的累积、归一化与必要通信，再消除 loss scaling；每个逻辑坐标只统计一次，用同一个系数缩放所有分片。分片需要合起来数，副本需要避免重复数。读完可以手算裁剪，选择 DDP／FSDP 对应的接口，并解释为什么梯度被裁剪后，AdamW 的参数更新仍可能很大。

## 1. 两张卡各自裁到 1，合起来怎么超过了 1？

某次反向传播得到两个梯度数值 `[3,4]`，现在希望它的整体长度不超过 `1`。这里的“长度”是 L2 范数：把每个坐标平方、相加，再开平方，所以原长度为 `sqrt(3²+4²)=5`。

如果这两个数放在一张卡上，把它们同时乘 `1/5`，得到 `[0.6,0.8]`，长度正好为 `1`。如果参数分片后，卡 0 只有 `[3]`，卡 1 只有 `[4]`，两张卡分别把自己的梯度裁到 `1`，结果却是 `[1,1]`，整体长度变成 `sqrt(2)`，而且方向也变了。

这不是浮点误差，而是**把局部梯度当成了完整梯度**。反过来，如果两张卡各自已经有完整的 `[3,4]`，再把两张卡的平方和相加，又会重复计算。本篇的主问题就是：**在累积、缩放和分片之后，怎样找回一次更新真正应该使用的梯度，并且只裁剪一次？**

前置阅读：[第 17 篇：梯度通信](../../05-distributed-parallelism/01-ddp-gradient-overlap/README.md)、[第 21 篇：状态分片](../../05-distributed-parallelism/03-fsdp-zero-state-sharding/README.md)、[第 35 篇：loss scaling](../04-amp-loss-scaling-skipped-steps/README.md)、[第 36 篇：AdamW](../05-adamw-state-weight-decay-precision/README.md)。本篇先讨论有限实数、稠密梯度和 L2 范数；其他范数、稀疏梯度与特定并行组合不直接套用所有公式。

## 2. “全局”究竟在数什么？

### 2.1 先把一份模型的梯度看成一条长向量

梯度是目标损失对参数的导数。例如一个层有两个参数张量，梯度分别是 `[3]` 和 `[4]`。数学上可以把它们拼成 `[3,4]`，无需真的分配一个拼接张量。设第 `p` 个参数张量的梯度为 $g_p$，整体梯度写作 $g$：

$$
G=\|g\|_2=\sqrt{\sum_p\sum_j g_{p,j}^2}
=\sqrt{\sum_p\|g_p\|_2^2}.
$$

这里的 `p` 枚举参与本次裁剪的参数，`j` 枚举其中的元素。**全局是这组逻辑参数坐标的整体，不是把日志里所有 rank 的某个数字相加。** `rank` 是一个分布式进程的编号；不同 rank 可能持有不同坐标，也可能持有同一坐标的副本。

这个范数不等于 loss，不是各层范数的普通和，也不是“每个参数平均多大”。`[3]`、`[4]` 两组张量的范数相加是 `7`，正确整体范数是 `5`。模型规模、损失分母、参与梯度的参数范围变化，都可能改变它，不能跨口径直接比较曲线。

### 2.2 用一个共同系数保留方向

对非负阈值 $C$，理想的范数裁剪为：

$$
a=\begin{cases}
1,&G\le C,\\
C/G,&G>C,
\end{cases}
\qquad g'_p=a\,g_p.
$$

当梯度很小时，不把它放大；超过阈值时，所有坐标乘相同的非负系数，因此保留原向量方向。当 $G=0$ 时直接保持零；当 $C=0<G$ 时输出零向量。逐坐标限制绝对值，或每层／每片分别求系数，都是不同算法，通常会改变方向。

Pascanu、Mikolov 与 Bengio 的 ICML 2013 论文在 §3.2、Algorithm 1 给出了按梯度范数统一缩放的算法，并在 RNN 问题上研究它。这里使用其缩放机制，不把该论文的 RNN 实验结论推广成现代大模型的收敛保证，也不把它对阈值的经验讨论当作统一配置。[原论文 PDF，第 6 页](https://proceedings.mlr.press/v28/pascanu13.pdf)、[本地阅读笔记](evidence/paper-notes.md)

### 2.3 PyTorch 为什么算出 0.9999998，而不是恰好 1？

实际核对的 PyTorch 实现使用：

$$
a_{\mathrm{impl}}=\min\left(1,\frac{C}{G+10^{-6}}\right).
$$

本机 float64 CPU 实验中，`[3,4]`、`C=1` 得到 `[0.599999880000024,0.799999840000032]`，裁后范数为 `0.99999980000004`。这个微小差别来自分母中的 epsilon。它也意味着阈值附近的实际行为应按实现公式理解。下文手算默认采用不含 epsilon 的理想公式；真实结果始终单独标明。[固定源码 L175—179](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/nn/utils/clip_grad.py#L175-L179)、[运行结果](evidence/runs/cpu/results.json)

## 3. 梯度累积之后，为什么只能在窗口末尾裁剪？

### 3.1 累加是线性的，裁剪不是

`microbatch` 是为节省显存而分次处理的一小批数据。一次优化器更新可以先处理多个 microbatch，把梯度累积到 `.grad` 中。在相同参数上，两份已经按目标损失正确加权的梯度为：

$$
g_1=[3,0],\quad g_2=[0,4],\quad g=g_1+g_2=[3,4].
$$

窗口结束后裁剪一次，得到 `[0.6,0.8]`。如果分别裁剪两份独立梯度，再把裁剪结果相加，则得到 `[1,1]`。即：

$$
\operatorname{clip}(g_1+g_2)\ne
\operatorname{clip}(g_1)+\operatorname{clip}(g_2).
$$

还有一种更常见的错误：每次 `backward()` 之后直接裁剪同一个 `.grad`。第一次把 `[3,0]` 改成约 `[1,0]`，第二次反向再加上 `[0,4]`，变成约 `[1,4]`；再次裁剪得到约 `[0.24253549,0.97014228]`。它虽然长度接近 `1`，方向却已经偏了。这个真实 autograd 实验在 [runtime_demo.py](code/runtime_demo.py)，不是把两个错误流程混为一谈。

### 3.2 “先除累积次数”什么时候才正确？

假设 microbatch 内使用平均损失，平均梯度分别为 $h_m$，有效样本或有效 token 数为 $n_m$。要优化整个窗口的平均损失，应得到：

$$
g=\sum_m\frac{n_m}{\sum_k n_k}h_m.
$$

只有各 microbatch 的有效分母相同，权重才是 `1/M`。例如两批平均梯度为 `[8]`、`[2]`，有效数为 `1`、`3`，正确梯度是 `8×1/4+2×3/4=3.5`，直接平均却是 `5`。更一般的目标可以有不同权重，关键是先明确目标函数。裁剪不能修正错误的损失分母。[第 34 篇：有效 token 与损失分母](../03-length-bucketing-sequence-packing/README.md)

分布式数据并行还要考虑梯度通信的 SUM／AVG 约定和各 rank 的有效数：不要既在 loss 中补偿了一次，又在范数里补偿一次。**先让最终梯度等于目标批次的梯度，再求它的范数。** 若改变 batch 或归一化口径，相同阈值不一定代表相同的训练行为。

### 3.3 loss scaling 应放在哪一边？

若所有 microbatch 使用相同正缩放系数 $S$，累积出的梯度是 $Sg$。直接对它应用阈值 $C$，再除 $S$，近似相当于把真实梯度裁到 $C/S$。本机真实 CPU `GradScaler` 取 `S=8`：

| 顺序 | 最终梯度约值 | 最终范数约值 |
| --- | --- | --- |
| 累积完成 → unscale → clip | `[0.6,0.8]` | `1` |
| 累积完成 → clip → unscale | `[0.075,0.1]` | `0.125` |

正确顺序是完成该优化器的累积窗口，`unscale_` 一次，再按正确布局裁剪，再执行 step／update。累积期间不能混合不同的 scale，也不能提前把部分梯度 unscale。多优化器需要分别管理参数范围和缩放状态。[PyTorch 2.15 AMP 示例：Working with Unscaled Gradients、Gradient accumulation](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)

下面是单优化器、参数范围一致、必要梯度通信已经完成时的**训练接入示意**；没有作为 CUDA 训练运行。CPU 实验的完整可执行版本见 [代码目录](code/README.md)。

```python
optimizer.zero_grad(set_to_none=True)
for microbatch, loss_weight in accumulation_window:
    with torch.autocast("cuda", dtype=torch.float16):
        contribution = loss_weight * loss_fn(model(microbatch))
    scaler.scale(contribution).backward()

scaler.unscale_(optimizer)
# 单设备或持有完整同步梯度的普通 DDP；FSDP 接口见下一节。
pre_clip_norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(), max_norm=1.0, error_if_nonfinite=True
)
scaler.step(optimizer)
scaler.update()
```

这里 `loss_weight` 必须对应目标损失，不能无条件写成 `1/累积次数`。DDP 若使用 `no_sync()`，还要确保窗口最终完成应有的梯度同步。`error_if_nonfinite=True` 是遇到非有限范数就抛异常的策略，异常会中断这段顺序；它不等于“继续执行并自动跳步”。要采用 AMP 跳步策略，须另外定义一致的异常／跳步控制，不能让部分 rank 更新、部分 rank 退出。

## 4. 分片和副本，怎样只统计一次？

### 4.1 不重叠的分片：先加平方和，再开方

设 rank $r$ 保存逻辑向量中不重叠的坐标集合 $S_r$，这些集合的并集恰好覆盖待裁剪梯度。每个 rank 计算局部平方和 $q_r$：

$$
q_r=\sum_{j\in S_r}g_j^2,\qquad
G=\sqrt{\operatorname{SUM}_r q_r}.
$$

在 `[3]`、`[4]` 的例子中，两个 rank 提交 `9`、`16`，通过 AllReduce 得到 `25`，每个 rank 开方得到 `5`，再用相同系数缩放自己的片段。AllReduce 是把一组参与者的数值归约后，让每个参与者都取得结果的通信操作。**这里合并的是平方和，不是直接相加局部范数 `3+4`。**

```mermaid
flowchart TD
    A["一次更新的逻辑梯度 g = [3,4]"] --> B{"存储布局是什么？"}
    B --> C["不重叠分片：rank 0=[3]；rank 1=[4]"]
    C --> D["局部平方和：9 和 16"]
    D --> E["分片组 AllReduce SUM：25；开方 G=5"]
    B --> F["完整副本：两个 rank 都有 [3,4]"]
    F --> G["每份本地平方和已是 25；各自 G=5"]
    E --> H["共同系数 a=1/5；逻辑结果 [0.6,0.8]"]
    G --> H
    F -. "错误地再相加" .-> I["50；G≈7.071；过度缩小梯度"]
```

图采用理想公式；[可编辑图源](figures/global-norm.mmd) 与正文一致。

### 4.2 完整副本：本地已经包含全模型，不再对副本求和

普通 DDP 在相应通信完成后，每个副本已经持有同步后的完整模型梯度。两份 `[3,4]` 各自的范数都是 `5`。把两份平方和 `25+25` 再开方，得到 `5√2≈7.071`，裁剪系数被多除一个 `√2`，结果比所需更小。

因此，“为了求全局范数，总要在所有 GPU 间再做一次 AllReduce”是不成立的。DDP 的**梯度同步**与分片布局中的**范数重建**解决不同问题，不能因为都可能调用 AllReduce 就重复执行。

### 4.3 一部分分片、一部分复制：先说明坐标归谁

再添加一个未分片、两张卡都有的梯度 `[12]`。逻辑梯度为 `[3,4,12]`，正确范数是 `sqrt(9+16+144)=13`。如果两张卡分别提交 `3²+12²`、`4²+12²` 再 SUM，就把 `12²` 数了两次。

在这一简单布局中，正确公式为：

$$
G^2=\operatorname{SUM}_{\text{分片组}}q_r^{\mathrm{sharded}}
+q^{\mathrm{replicated}}.
$$

分片部分跨组归约；已经相同的复制部分只加一次。复制部分应先完成它本来需要的梯度同步，不能把尚未同步的不同值假装成副本。更复杂的 TP／PP／EP 与混合分片布局，需要依照参数的真实拥有关系选择通信组。Pipeline 不同 stage 的坐标也不能仅因不在本进程就忽略；若目标是全模型裁剪，应覆盖它们。每 stage／每层独立裁剪可以是有意设计，但它与本篇的全模型裁剪不同。

**不要把整个 world 的平方和无条件求和，也不要无条件除以 world size。** 后者只有在确知被统计项的重复次数一致且值相同时才能抵消重复；不同参数拥有不同复制维度时并不成立。手工拼接参数列表还要避免重复传入同一参数。

## 5. 到 PyTorch 源码中，谁负责这件事？

### 5.1 先分清三个版本

本次实际更新官方仓库 `pytorch/pytorch` 的默认分支 `main`，固定完整 commit：

`c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7`

GitHub 最新稳定发行记录为 `v2.15.0`，发布于 `2026-10-28`，tag 对应：

`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`

本机实际执行的是 Python `3.12.16`、PyTorch `2.15.0`，构建提交为 `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`，macOS arm64 CPU，CUDA 不可用。**版本名相同不代表构建提交相同；本机没有编译运行今天的 main。** 三个相关源码文件在 main 与稳定 tag 间均非全文相同，不能用稳定版标签替代 main 的证据。[源码更新与比较](evidence/source-update.json)、[真实环境](evidence/runs/cpu/results.json)

### 5.2 普通 Tensor：入口只看你传入的梯度

先回答“为什么返回 `5`，而梯度已经变成长度约 `1`？”本次固定代码的调用链为：

1. `clip_grad_norm_` 把参数 iterable 物化，收集 `.grad is not None` 的梯度。
2. `_get_total_norm` 计算各张量范数，再计算这些范数组成的向量的范数。
3. `_clip_grads_with_norm_` 用同一个系数原地修改梯度。
4. 返回步骤 2 的 **裁前范数**，不是裁后的范数。

`None` 梯度不参与；显式零张量参与但贡献为零。普通本地 Tensor 不带分片身份，入口不会凭空知道其他 rank 有哪些坐标。`foreach` 可以把多张量操作批量交给后端，减少逐张量调度；它不负责修复错误的参数范围或通信组。[固定入口 L229—243](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/nn/utils/clip_grad.py#L229-L243)、[完整本地证据索引](evidence/source-notes.md)

另一个容易忽略的版本差异是累计精度：今天的 main 给 `_get_total_norm` 增加了可选 `dtype`，但本篇核对的公开 `clip_grad_norm_` 入口没有这个参数，也没有传入它。稳定 tag 的对应 helper 没有该参数。因此不能向本机 `clip_grad_norm_` 随意添加 `dtype=torch.float32`，也不能宣称所有梯度范数路径都会自动用 FP32。低精度输入和很大的有限值，可能在求范数时就发生溢出。本机另做了一个 float32 CPU 验证：输入 `[1e20,1e20]` 的元素都有限，求得的 norm 却为 `inf`，开启非有限检查后抛异常且梯度保持不变。[真实边界探针](evidence/runs/finite-overflow-probe.json)；前面的 float64 小例子不证明所有 dtype 的数值稳定性。

### 5.3 FSDP1：它自己区分分片与未分片参数

在类 `FullyShardedDataParallel` 的 `clip_grad_norm_` 方法中，源码先区分分片参数和未分片参数，计算两部分局部范数。对本篇的 L2 情形，它把分片范数平方后在 `self.process_group` 中 SUM，再加未分片部分的平方，最后开方。这正对应上一节“分片归约，副本只计一次”。局部 helper 强制使用 FP32；不要把这条规则挪到所有普通 Tensor 路径。[固定 FSDP1 路径 L1176—1214](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/distributed/fsdp/fully_sharded_data_parallel.py#L1176-L1214)

使用这一类的分片策略时，应在根 FSDP 实例上调用对应方法，所有需要参与的 rank 都要调用。所有实例均为 `NO_SHARD` 时，该方法可转到普通 `nn.utils` 路径。该方法的签名和普通入口不同，例如本篇核对的 FSDP1 方法没有 `error_if_nonfinite` 参数，不能直接复制上面的调用参数。[PyTorch 2.15 FSDP1 文档](https://docs.pytorch.org/docs/2.15/fsdp.html)、[固定方法与约束](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/distributed/fsdp/fully_sharded_data_parallel.py#L1083-L1135)

### 5.4 FSDP2：相同函数名，由 DTensor 布局承载分片语义

FSDP2 的 `fully_shard` 使用 DTensor 表示参数与梯度。DTensor 是带设备网格和布局信息的张量，能区分某一维是 `Shard`（分片）还是 `Replicate`（复制）。官方教程使用普通的 `torch.nn.utils.clip_grad_norm_(model.parameters(), ...)`，让 DTensor 的算子分派按布局保留逻辑张量语义。**函数名看似与单卡相同，并不意味着内部只处理本地片段。**[官方 FSDP2 教程：Gradient Clipping and Optimizer with DTensor](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

今天的 main 中，`linalg_vector_norm` 和 `_foreach_norm` 注册了 DTensor 策略；`_NormPartial` 描述把局部范数还原成整体范数的变换：取 $p$ 次方、SUM、取 $1/p$ 次方。对 L2 即平方、求和、开方。[固定策略 L978—1021](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/distributed/tensor/_ops/_math_ops.py#L978-L1021)、[固定 `_NormPartial` L63—118](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/distributed/tensor/_ops/_math_ops.py#L63-L118)

本篇用两个本地 Gloo rank，实际构造了 `Shard(0)` DTensor 参数和梯度，调用普通裁剪函数，两个 rank 返回的裁前范数均为 `5`，本地梯度分别约为 `[0.6]`、`[0.8]`。实验中的 `full_tensor()` 只用于对照检查，会额外通信，不是建议每次训练都把完整梯度 gather 出来。这个实验覆盖 DTensor 裁剪，**没有运行 FSDP 包装的模型训练，也没有运行 NCCL 或 GPU**。[完整实验与数值断言](code/distributed_demo.py)、[真实结果](evidence/runs/cpu/results.json)

不要先对参数或梯度 `to_local()`，再以普通 Tensor 的局部裁剪冒充 DTensor 逻辑裁剪；那样会丢失这条布局语义。

## 6. 梯度裁到 0.1，为什么 AdamW 仍走了约 0.141？

对没有动量、没有衰减的普通 SGD，$\Delta\theta=-\eta g'$，所以理想情形下：

$$
\|\Delta\theta\|_2\le\eta C.
$$

AdamW 会根据历史平方统计量逐坐标归一化。取第一次更新、初始状态全零、无衰减，忽略小 epsilon，则每个非零坐标近似得到：

$$
\Delta\theta_j\approx-\eta\frac{g'_j}{|g'_j|}
=-\eta\operatorname{sign}(g'_j).
$$

以 `[3,4]` 为梯度、`C=0.1`、`lr=0.1`，裁后梯度约为 `[0.06,0.08]`。SGD 的更新长度约为 `0.01`；AdamW 在两个坐标上各走约 `0.1`，整体更新长度约为 `sqrt(2)×0.1≈0.1414`。真实 float64 CPU 结果分别为 `0.009999998000000399` 与 `0.14142133561336073`。[实验](code/runtime_demo.py)、[结果](evidence/runs/cpu/results.json)

这不是裁剪失效。裁剪限制的是输入优化器的梯度，而 AdamW 会对该输入做变换；动量和解耦衰减还会进一步改变参数更新。因此，观察训练异常时，应区分裁前梯度范数、裁剪系数、优化器历史状态和实际参数更新量。[第 36 篇的完整 AdamW 推导](../05-adamw-state-weight-decay-precision/README.md)

## 7. 怎样使用、优化并排查异常？

先记录“这条 norm 到底是什么”：参与的参数范围、有效损失分母、累积窗口、是否 unscale、是否已完成梯度通信、是逻辑张量还是本地分片、日志记的是裁前还是裁后。缺少这些信息，单个数值无法判断健康与否。

| 现象／选择 | 检查与取舍 |
| --- | --- |
| 增加数据并行副本后 norm 多了 `√R` | 检查是否把已经同步的完整梯度又按副本 SUM；`R` 必须真是相同梯度的复制数，不能随手用整个 world size |
| 增加 microbatch 数后裁剪更频繁 | 检查损失的 sum／mean 口径和有效分母，再考虑真实数据变化；不要靠调阈值掩盖分母错误 |
| 各分片系数不同 | 检查是否局部裁剪；全模型裁剪应共享正确重建的 norm 和系数 |
| 有限梯度却报告非有限 norm | 检查累计 dtype 和平方／归约溢出；有限输入不保证有限中间量 |
| 使用 `foreach` | 可能减少多张量操作的调度开销，是否更快需在目标硬件和张量集合上测量；不改变应该统计哪些坐标 |
| 分片只为 norm 而 AllGather 全梯度 | 在本篇不重叠分片的模型中，可归约局部平方和来重建 norm，避免搬回完整梯度；仍有归约启动、同步和局部遍历成本 |
| 只在 rank 0 调用分布式裁剪 | 涉及 collective 时会造成参与不匹配；按对应接口要求让所有参与 rank 进入相同顺序 |

求 norm 至少要读取参与的梯度，原地缩放还需访问梯度；大量小张量的调度和集体通信的等待都可能成为成本。上面的标量归约是范数重建的逻辑通信量说明，不表示省掉反向传播本来的梯度同步，也不等同于特定后端实际发出的全部报文。本篇没有测量 GPU 性能，没有提供吞吐收益百分比。

对 NaN／Inf，也不能指望裁剪自动修复。本机输入 `[inf,1]` 时，`error_if_nonfinite=True` 在修改梯度前抛异常；设为 `False` 时返回 `inf`，缩放后得到 `[nan,0]`。`inf×0` 并不会变成正常值。应保留发生位置与一致的失败／跳步策略，检查数据、损失、scale、归约及优化器状态。[固定非有限检查 L120—126](https://github.com/pytorch/pytorch/blob/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7/torch/nn/utils/clip_grad.py#L120-L126)、[真实非有限实验](evidence/runs/cpu/results.json)

阈值应结合匹配口径的 norm 分布、裁剪频率和训练质量选择。`1.0` 只是本篇容易复算的示例，不是所有模型的默认正确答案。持续被裁剪也不等于数值稳定问题已经解决。

## 8. 两道代码练习与完整答案

### 练习一：跨张量与跨分片的统一裁剪

从 [exercises.py](code/exercises.py) 的 `exercise_one` 开始。输入一个可以只遍历一次的二维 iterable，各行表示同一个逻辑梯度的不同片段，以及非负有限阈值。返回裁前 L2 范数、共同系数和裁后片段，不得原地改变输入，不使用 PyTorch。

验收：`[[3,4]]` 和 `[[3],[4]]` 的范数同为 `5`、系数同为 `0.2`；`C=0`、全零、空输入均有定义；不放大小梯度；拒绝非有限值、布尔值、负阈值和无法用有限 float 表示的结果。额外比较各片分别裁剪为何错误。详细契约见 [代码说明](code/README.md)。

<details>
<summary>详解：先求一个 norm，再共享一个系数</summary>

把所有片段消费到不可变的 tuple 中，然后计算所有坐标的 L2 长度。参考实现使用标准库 `math.hypot`，避免先显式平方大数而提前溢出；这是一份有限实数教学模型，不是对 PyTorch 所有 dtype 的复刻。如果最终范数本身也超出 float 范围，就明确报错。

按第 2 节公式计算一个系数，再逐坐标乘它。不要每行计算不同系数。完整实现包括类型、有限性和溢出检查：[answers.py 的 `clip_l2`、`l2_norm`](code/answers.py)。两行输出重新拼回去仍应是约 `[0.6,0.8]`；独立逐片裁剪会得到 `[1,1]`。

实际执行了 [28 项测试](evidence/runs/unittest.txt)，包括 iterable、零梯度、不放大、极端有限输入和原地修改保护。`run_answers.py` 同时输出实际 PyTorch 对照，后者含 `1e-6`，所以不能用逐位相等比较理想公式。

</details>

### 练习二：恢复目标梯度，辨别分片与副本

实现 `exercise_two`：给定等宽 microgradient 和与目标损失一致的非负权重，返回加权累积梯度；另给定互不重叠的 shard 坐标，以及只提供一份的 replicated 坐标，返回它们的逻辑整体范数。两组输入分别用于练习累积和布局，不要求表示同一个样本。

验收：`[[8],[2]]`、权重 `[0.25,0.75]` 输出 `[3.5]`；shards 为 `[[3],[4]]`、replicated 为 `[12]` 时 norm 为 `13`。比较先裁再累积与先累积再裁；构造重复统计完整 `[3,4]` 得到 `sqrt(50)` 的反例。最后阅读并运行 [两个 Gloo rank 的实际实验](code/distributed_demo.py)，判断 DTensor 普通入口是否仍能取得逻辑范数。

<details>
<summary>详解：权重来自损失，计数来自布局</summary>

每个坐标独立计算 `sum(weight[m] * gradient[m][j])`，用 `math.fsum` 减少普通累加的舍入误差；检查形状、权重和结果。权重由目标函数给定，不自动推断 batch size，也不要求总和一定为 `1`，例如输入已经是正确加权贡献时可以全部为 `1`。[完整 `accumulate`](code/answers.py)

对 shard 把所有互不重叠坐标计入，再加一份 replicated 坐标。`ownership_norm` 明确要求调用者提供正确拥有关系，不能识别用户把同一副本伪装成不同 shard 的错误。[完整 `ownership_norm`](code/answers.py)

真实分布式程序在两个本地进程中分别提交 `9`、`16`，归约得 `25`；对重复副本反例分别提交 `25`，归约得 `50`；共享坐标的 `144` 仅在分片归约后加入一次。它还直接调用 DTensor 裁剪，对两个 rank 的 norm、本地坐标和完整对照结果逐项检查，任一不匹配就失败。不是只凭进程退出码认定数值正确。

本机 Gloo 可用且实验通过；若运行环境不支持，程序会明确标记 `not_run`，不能把该状态称为分布式验证通过。程序采用临时目录 rendezvous、collective 超时和子进程回收；验证完成后删除自己创建的临时数据。调用 `full_tensor()` 只服务于答案验收。

</details>

运行命令（在本篇目录，使用现有 Python／Ruff，不安装依赖）：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p test_answers.py -v
<ruff> check code
<ruff> format --check code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/my-gradient-norm-run
```

最后一条需选择尚无 `results.json` 的输出目录；程序拒绝覆盖已有报告。真实命令、版本、退出码、代码哈希与原始输出见 [运行清单](evidence/runs/manifest.json)。

## 9. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | `[3]`、`[4]` 的全局 L2 范数为何不是 `7`？ | 范数是拼接后的平方和开方，得到 `5`；张量分组不应改变逻辑向量 |
| 基础解释 | 范数裁剪和逐坐标裁剪有什么差别？ | 前者共用系数，理想情况下保留方向；后者独立截断坐标，通常改变方向 |
| 实现分析 | `clip_grad_norm_` 返回的数是否已经小于阈值？ | 返回裁前 norm，梯度在函数内原地修改；裁后值要另行求范数验证 |
| 实现分析 | FSDP1 和 FSDP2 为什么不能按函数名机械替换？ | 前者专用方法处理分片；后者利用 DTensor 布局与算子分派，普通入口也可能通信；签名和约束不同 |
| 方案选择 | DDP 是否要为 norm 再 AllReduce？ | 完整同步梯度副本本地已覆盖全模型；再次 SUM 副本会重复计数；与梯度同步区分 |
| 方案选择 | 想省掉梯度 AllGather，如何恢复 shard 的 norm？ | 在覆盖唯一坐标的组内归约平方和，共用系数；复制参数另处理，不能错误使用 world 组 |
| 方案选择 | 只在窗口末尾裁剪与每次 backward 后裁剪等价吗？ | 不等价，裁剪非线性；部分梯度被修改后再加新梯度，也会改变方向 |
| 排障验证 | norm 在改变并行规模后多了 `√R`，怎么查？ | 先确认相同目标梯度，再核对布局、参数范围、复制次数和 SUM／AVG；用小向量建立基准 |
| 排障验证 | 有裁剪为什么 AdamW 更新仍可能大？ | 输入梯度界不等于自适应更新界；检查历史状态、学习率、衰减及实际更新 norm |
| 排障验证 | 出现 Inf 时把阈值调小能修好吗？ | 不能保证；Inf 乘零可能成为 NaN，应检查首个非有限位置并一致失败或跳步 |

## 10. 适用范围与延伸

本篇理想推导以有限、稠密、实数 L2 梯度为基础，已把数学公式、CPU 原生操作、两进程 Gloo／DTensor 实验和 main 源码观察分开。未验证 CUDA／NCCL 性能、FSDP 包装的训练、复杂多维网格、PP／EP 混合拓扑、稀疏／complex 梯度及其他范数。共享参数、混合 dtype 和特殊优化器还要按实际接口核对。

理解了“本次真正参与更新的梯度”之后，下一步可问：学习率调度应该跟随 microbatch、optimizer step，还是有效 token？溢出跳步和变长 batch 又会怎样改变 warmup 的进度？

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [Wiki 索引](../../index.md)。
