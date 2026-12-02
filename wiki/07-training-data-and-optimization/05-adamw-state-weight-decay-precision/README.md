---
title: "AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？"
date: "2026-11-30"
timezone: "Asia/Shanghai"
status: published
chapter: "07-training-data-and-optimization"
section: "05"
article_id: "07.05"
legacy_seq: 36
topics: [AdamW, optimizer-state, weight-decay, precision]
prerequisites: ["03", "18", "22", "35"]
source_checked_at: "2026-11-30T11:03:29+08:00"
---

# AdamW 的动量、权重衰减与更新精度，怎样影响显存和训练行为？

<!-- textbook-nav -->
> 所属章节：[第 7 章：训练数据流、混合精度与优化动力学](../README.md) ｜ 本节编号：`07.05`（原第 36 篇） ｜ 发布日期：`2026-11-30`
> 上一节：[AMP loss scaling、溢出检测与跳步](../04-amp-loss-scaling-skipped-steps/README.md) ｜ 下一节：[累积与分片场景下的全局梯度范数裁剪](../06-global-gradient-norm-clipping/README.md) ｜ [全书总目录](../../index.md)

> AdamW 更新参数时，需要保留梯度的一阶、二阶统计量；权重衰减另行作用于参数，不进入这些统计量。参数、梯度与状态实际用什么数据类型（dtype），才决定它们占多少字节；低精度前向不会自动把所有状态也变小。读完可以手算一次更新，解释零梯度为何仍可能改参数，并检查状态恢复和低精度更新是否符合预期。

## 1. 梯度已经是零，参数为什么还在变化？

先做一个小实验：参数 `w=1`，显式提供零梯度，优化器刚创建，没有历史动量。学习率 `lr=0.1`，`weight_decay=0.1`，其余采用普通 Adam 默认的 `betas=(0.9,0.999)`、`eps=1e-8`。

| 用法 | 第一次更新后的参数约值 | 一阶统计量 m |
| --- | --- | --- |
| AdamW，梯度是零张量 | `0.99` | `0` |
| Adam 的耦合 L2 方式，同样传入零梯度 | `0.90000001` | `0.01` |
| AdamW，梯度为 `None` | `1.0` | 尚未创建 |

L2 惩罚是把参数平方和加进 loss，下文会推导它改变梯度的方式。前两行的差别来自衰减进入更新的方式；最后一行则是该参数根本没有参与本次更新。完整真实 CPU 验证在 [测试记录](evidence/runs/unittest.txt)，参考数值与轨迹在 [results.json](evidence/runs/cpu/results.json)。本篇的主问题是：**AdamW 的一次更新要读取、改变和保存哪些状态，这怎样决定参数行为、显存与恢复的一致性？**

前置知识包括 [第 03 篇：范围与精度](../../01-tensor-and-numerics/03-floating-point-formats/README.md)、[第 18 篇：训练状态显存](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md)、[第 22 篇：恢复进度](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md) 和 [第 35 篇：缩放与跳步](../04-amp-loss-scaling-skipped-steps/README.md)。这里从单个标量讲起，向量版本逐元素应用相同公式；不讨论 complex、稀疏梯度或高阶可微优化器。

## 2. Adam 为什么要为每个参数多存两组数？

### 2.1 当前梯度之外，还记住什么？

梯度 $g_t$ 表示本次 loss（损失函数的输出）对参数的导数。最简单的梯度下降使用 $w\leftarrow w-\gamma_t g_t$，其中 $\gamma_t$ 是学习率。

Adam 还维护两组指数移动平均：新状态由旧状态和本次观测按比例混合。

$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2.
$$

$m$ 记录带符号梯度的平均方向，$v$ 记录梯度平方的平均尺度。`beta1=0.9` 表示保留旧 $m$ 的 `90%`、加入当前梯度的 `10%`；`beta2=0.999` 则让平方统计变化得更慢。**$v$ 是二阶原始矩，不是已经减掉均值平方的统计方差。** 从 $\sqrt{v}$ 估计尺度，再归一化更新，是自适应步长的来源。[Adam 原论文 Algorithm 1、§2](https://arxiv.org/pdf/1412.6980v9)

如果参数有 $P$ 个元素，$m$、$v$ 通常也各有 $P$ 个元素。它们要跨训练步保存，不能在每次反向结束后丢掉。

### 2.2 为什么刚开始还要除一个修正系数？

初始 $m_0=v_0=0$。若每步恰好得到相同梯度 $g$，展开等比数列可得：

$$
m_t=(1-\beta_1^t)g,\qquad v_t=(1-\beta_2^t)g^2.
$$

零初始化在早期压小了这两个估计。因此做偏差修正：

$$
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
$$

在这个常数梯度例子里，修正后恰好恢复 $g$ 和 $g^2$。$t$ 是该参数实际参与更新的次数；它也是恢复状态的一部分。[原论文 Algorithm 1、§3；本地阅读笔记](evidence/paper-notes.md)

分母还放一个 $\epsilon$，得到梯度驱动的更新量：

$$
\Delta_t^{\mathrm{adaptive}}=
\gamma_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
$$

这里的 $\epsilon$ 在平方根外。它避免有限零统计量产生零分母，也会影响小梯度时的实际步长，不能当作随便可换的摆设。实现可以重排运算，但需要核对偏差修正和 epsilon 的位置；低精度下也不应假定不同重排逐位相同。

### 2.3 亲手算一次 AdamW

取 $w_0=1$、$g_1=2$、$\gamma=0.1$、$\lambda=0.1$、$\beta_1=0.9$、$\beta_2=0.999$：

1. $m_1=0.1\times2=0.2$，$v_1=0.001\times4=0.004$。
2. $\widehat m_1=2$，$\widehat v_1=4$。
3. 单独衰减参数：$1\times(1-0.1\times0.1)=0.99$。
4. 再减去自适应更新：$0.99-0.1\times2/(2+10^{-8})\approx0.8900000005$。

注意第一步更新量不是简单的 `lr × 原梯度 = 0.2`。它经过平方统计归一化；这里不含 epsilon 的理想值约为 `0.1`。完整标量实现见 [answers.py](code/answers.py)，真实 PyTorch 对照使用 float64 CPU，并以容差比较，不声称 bitwise 等价。

## 3. AdamW 的 weight decay 为什么不等于给 loss 加 L2？

### 3.1 两条更新路径在哪处分开？

若把 L2 惩罚加进目标函数：

$$
L_{\mathrm{reg}}(w)=L(w)+\frac{\lambda}{2}w^2,
\qquad \widetilde g_t=g_t+\lambda w_{t-1}.
$$

耦合 Adam 用 $\widetilde g_t$ 更新 $m$、$v$，因此惩罚项也进入历史统计和自适应归一化。AdamW 使用原本来自目标函数的 $g_t$ 更新统计量，同时单独衰减：

$$
w_t=(1-\gamma_t\lambda)w_{t-1}
-\gamma_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
$$

这对应开头的零梯度例子。AdamW 中，首次的 $m=v=0$，只做 `1 → 0.99`；耦合 Adam 中，优化器实际使用的梯度变成 `0.1`，其偏差修正后的归一化更新约为 `0.1`，于是参数约为 `0.9`。

对普通无动量 SGD，适当对应系数后，两者可以等价；对 Adam 这种逐坐标自适应更新，不能普遍互换。AdamW 原论文 §2、Proposition 2 和 Algorithm 2 讨论的正是这个区别；本文不外推论文的数据集收益。[Decoupled Weight Decay Regularization v3](https://arxiv.org/html/1711.05101v3#S2)

```mermaid
flowchart TD
    A[该参数的 grad] --> B{grad 是 None 吗}
    B -->|是| C[普通 AdamW 跳过该参数，参数与状态不变]
    B -->|否，包括零张量| D[读取并推进该参数的 step]
    D --> E[AdamW：原梯度进入 m 与 v]
    D --> F[参数单独乘以 1 - lr × weight_decay]
    E --> G[偏差修正后计算自适应更新]
    F --> H[减去自适应更新并保存参数]
    G --> H
    D -. 耦合 Adam 对照 .-> I[先把 weight_decay × 参数加进梯度]
    I -.-> J[修改后的梯度进入 m 与 v]
```

[可编辑图源](figures/adamw-update.mmd)。实线表示本文 AdamW 路径，虚线是耦合 Adam 的对照。图只解释依赖关系，不表示 GPU 并行时间轴；基础公式中的 $g_t$ 已经是反向计算出的梯度，不能在衰减参数后重新计算并偷换它。

### 3.2 “解耦”为什么仍然乘学习率？

在 PyTorch 这个 API 中，单步衰减因子明确是 `1 - lr * weight_decay`。“解耦”指不把衰减混进 $m$、$v$，不表示实际衰减量独立于学习率。

当梯度一直为零且没有历史动量时，经过 $T$ 次参与更新：

$$
w_T=w_0\prod_{t=1}^{T}(1-\gamma_t\lambda).
$$

用学习率 `[0.1,0.05,0]`、`weight_decay=0.1`，参数实际得到 `1 × 0.99 × 0.995 × 1 = 0.98505`。最后一次虽然学习率为零，该参数的 step 仍前进，因为它提供了零梯度张量；本例的参数值不变。

称它为朝零收缩，本文例子满足 `0 < lr * weight_decay < 1`；极端系数不受这个直觉保证。

还有一个容易漏掉的版本对应：原论文 Algorithm 2 的衰减写成 $\eta_t\lambda_{\mathrm{paper}}$，梯度步长是 $\eta_t\alpha$。若令 PyTorch 的 $\gamma_t=\eta_t\alpha$，要得到相同的衰减因子，需要 $\lambda_{\mathrm{paper}}=\alpha\lambda_{\mathrm{PyTorch}}$。**不能只看参数名一样，就照搬论文与库中的 lambda 数字。** 本文未使用论文附录中的归一化衰减或 warm restart 策略。[论文笔记](evidence/paper-notes.md)、[真实学习率对照](evidence/runs/cpu/results.json)

## 4. 从公式到当前 PyTorch：状态何时创建，哪些参数真的更新？

### 4.1 先固定源码与运行版本

2026-11-30 实际 fetch 官方默认分支 `main`，固定完整 SHA 为 `b092b64cfdac8860cb1979526c38b3e61e0cc797`。当前最新稳定 release 为 `v2.15.0`，tag commit 为 `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。本次 `adamw.py`、`adam.py` 在这两个对象中全文件字节一致；`optimizer.py` 全文件不同，不把它们笼统说成同一版本。[获取及比较记录](evidence/source-update.json)

实验环境是现有 PyTorch 2.15.0，安装包 build commit 为 `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。它不是这次 fetch 后重新编译的源码。所有真实实验都显式使用 CPU、`foreach=False`、`fused=False`，不依赖后端自动选择。

### 4.2 一次普通 step 的实际调用路径

先问“AdamW 与 Adam 共用哪些代码”：`AdamW` 继承 `Adam`，构造时传入 `decoupled_weight_decay=True`，并在载入旧状态时维持该标记。[固定构造器](https://github.com/pytorch/pytorch/blob/b092b64cfdac8860cb1979526c38b3e61e0cc797/torch/optim/adamw.py#L20-L56)

再问“参数是不是每次都参与”：`Adam.step` 逐参数组调用 `_init_group`；后者只选择 `p.grad is not None` 的参数。首次参与时才初始化 `step`、`exp_avg`、`exp_avg_sq`。这解释了为什么优化器构造时内存尚不完整，第一次真正更新可能额外分配状态。[初始化片段](evidence/upstream/pytorch/main-adam.py-L140-L191.txt)、[step 入口](evidence/upstream/pytorch/main-adam.py-L216-L273.txt)

随后函数分派选择单 Tensor、foreach 或 fused 路径。本文强制普通单 Tensor 路径，对应 `_single_tensor_adam`：

1. 该参数 `step_t += 1`。
2. 若解耦，执行 `param.mul_(1 - lr * weight_decay)`；否则先执行 `grad.add(param, alpha=weight_decay)`。
3. `exp_avg.lerp_` 更新 $m$，`exp_avg_sq.mul_().addcmul_()` 更新 $v$。
4. 计算偏差修正与分母，最后 `param.addcdiv_(..., value=-step_size)`。

这把前面的每个公式落到了实际操作上。[衰减分支](evidence/upstream/pytorch/main-adam.py-L393-L430.txt)、[统计量更新](evidence/upstream/pytorch/main-adam.py-L453-L478.txt)、[普通偏差修正与更新](evidence/upstream/pytorch/main-adam.py-L530-L547.txt)、[后端分派](evidence/upstream/pytorch/main-adam.py-L930-L966.txt)

### 4.3 为什么 None 与零梯度不是一回事？

| 本参数当前状态 | 这次传入的 grad | 参数与统计量的结果 |
| --- | --- | --- |
| 尚无优化器状态 | `None` | 不初始化，不衰减，不推进该参数 step |
| 尚无优化器状态 | 零 Tensor | 初始化状态，推进 step；AdamW 可以执行衰减 |
| 已有非零 m／v | `None` | 参数、m、v、step 都保持 |
| 已有非零 m／v | 零 Tensor | m、v 继续衰减，历史 m 仍可能产生更新，权重衰减也继续 |

`zero_grad(set_to_none=False)` 只会清零已有的梯度 Tensor，不会把原本缺失的 `None` 自动创建成零 Tensor。本机验证的逐参数 step 是 `[1,2,2]`：一次正常梯度、一次清零后更新、一次设为 None 后跳过。[清理梯度源码](evidence/upstream/pytorch/main-optimizer.py-L1109-L1156.txt)、[真实对照](evidence/runs/cpu/results.json)

同一个优化器中，参与情况不同的参数可以拥有不同的 step；不要用已处理 batch 数替代这里的 $t$。前一篇 GradScaler 跳过整个普通优化器调用，则是另一层边界：没有进入这个 step，自然也不会执行其中的衰减和状态更新。本文 `None` 实验只跳过该参数，不等同于一次全优化器的溢出决策。[第 35 篇](../04-amp-loss-scaling-skipped-steps/README.md)

### 4.4 两份状态究竟是什么 dtype，要占多少字节？

普通类初始化 `exp_avg` 和 `exp_avg_sq` 使用 `zeros_like(p)`，不自动变成另一种 dtype。8 个元素的真实 CPU 清单如下。

| 参数及梯度 dtype | m／v dtype | 参数＋梯度＋m＋v | 再加 step Tensor |
| --- | --- | --- | --- | --- |
| FP32 | FP32 | `8 × (4+4+4+4) = 128` 字节 | `132` 字节 |
| BF16 | BF16 | `8 × (2+2+2+2) = 64` 字节 | `68` 字节 |
| FP32，启用 AMSGrad | FP32，另有同形状的 max v | `160` 字节 | `164` 字节 |

这里普通路径的 step 是 CPU FP32 标量，4 字节；实验没有修改默认浮点 dtype。其他 fused／capturable 配置的 step 放置不能由此推断。AMSGrad 这里只验证额外缓冲区的存在与字节数，不展开其算法或收敛性质。[实际 Tensor 清单](evidence/runs/cpu/results.json)

若 $P=10^9$，仅按 Tensor 逻辑载荷算账：

| 明确假设 | 每元素字节数 | 总量 |
| --- | --- | --- |
| FP32 参数、梯度、m、v | `4+4+4+4=16` | `16 GB ≈ 14.90 GiB` |
| 上行再加 AMSGrad 的 max v | `4+4+4+4+4=20` | `20 GB ≈ 18.63 GiB` |
| BF16 参数、梯度、m、v 的算术模型 | `2+2+2+2=8` | `8 GB ≈ 7.45 GiB` |
| 显式 BF16 计算副本＋FP32 主参数、主梯度、m、v | `2+4+4+4+4=18` | `18 GB ≈ 16.76 GiB` |

最后一行对应本篇手工维护主参数的组成假设，不是 AdamW 自动增加的隐含副本。主参数用于高精度累计更新，再把值舍入复制给计算副本；若系统另存低精度梯度、复用缓冲区或采用不同更新方案，应重新数实际存在的 Tensor。

以上是算术模型，不是 GPU 峰值：未计入每参数 Tensor 的 step、小对象、激活、临时梯度转换、临时工作区或内存分配器开销。`1 GB=10^9` 字节，`1 GiB=2^30` 字节。AMP 的逐算子类型选择也不自动改变你保留的 FP32 参数及其普通 AdamW 状态。[第 18 篇](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md)、[完整算账代码](code/answers.py)

## 5. 更新精度和状态恢复，怎样改变真实行为？

### 5.1 梯度算得出来，为什么参数仍然不动？

BF16 在 `1` 下方最近的较小可表示值是 `0.99609375`，差为 `0.00390625`。一次约 `1e-4` 的向下更新比这个间隔的一半还小，舍入可能仍回到 `1`。

为隔离参数写回舍入，本篇用固定单位梯度、`betas=(0,0)`、`weight_decay=0`、`eps=1e-8`、`lr=1e-4`，执行 100 次普通 CPU AdamW。结果如下。

| 存储／更新方法 | 100 次后的值 |
| --- | --- |
| 直接更新 BF16 参数 | `1.0` |
| 直接更新 FP32 参数 | `0.9899983406066895` |
| 手工维护的 FP32 主参数 | `0.9899983406066895` |
| 每次从主参数复制回的 BF16 计算副本 | `0.98828125` |

直接 BF16 写回每次都丢掉很小的变化；FP32 主参数可以先累计这些变化，计算副本再间歇地跨过 BF16 的舍入边界。主参数配方是本篇显式编写的实验，不是 `AdamW` 为 BF16 参数自动建立了 FP32 主权重。

这里没有真实模型前向／反向，单位梯度是合成输入；使用 `(0,0)` 是为了去掉历史统计的影响，不是训练超参数建议。低精度 m／v 还会改变统计数值，但本篇没有测它对完整训练收敛的影响。Loss scaling 主要保护反向中的小梯度，不能替代参数更新的存储精度。[完整实验](code/runtime_demo.py)、[真实结果](evidence/runs/cpu/results.json)

当前官方 functional AdamW 的文档还说明了 CUDA fused 路径支持 FP32 参数／梯度配 BF16 moment buffers。那是显式状态和特定后端的能力，不代表普通类默认这么初始化；本次没有运行它，也不给出性能或收敛结论。[官方 functional 文档](https://docs.pytorch.org/docs/2.15/generated/torch.optim.adamw.adamw_function.html)、[固定源码说明](evidence/source-notes.md)

### 5.2 为什么只恢复参数，还不能继续同一条训练轨迹？

假设在第二次更新之后保存 $w$，重建一个全新 AdamW。后面的梯度序列即使一样，新优化器的 $m$、$v$ 和 $t$ 已经重新从零开始，自适应更新就会不同。

本篇分别运行不断点基线、恢复参数＋公开 `optimizer.state_dict()`、只恢复参数三个版本。在第 `0、1、2、3、5` 个完成边界恢复完整状态，后续记录与基线逐条相同；只恢复参数的反例则产生不同的最终参数与 step。完成边界指当前 step 已结束、没有待累计梯度。

这是同进程 CPU 内存深拷贝与公共状态重载，没有磁盘崩溃恢复实验，也没有随机数据或分布式进程。完整训练还要恢复学习率调度器、scaler、RNG（随机数生成器）、数据进度及参数组配置。本篇学习率固定，参数组匹配，不能把这个小实验当作完整 checkpoint 方案。[测试与源码](code/test_answers.py)、[第 22 篇](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md)

### 5.3 工程上怎么选，怎样验证？

| 需求或现象 | 先检查什么 | 收益和代价的边界 |
| --- | --- | --- |
| 第一次 optimizer.step 才 OOM | 状态是否延迟创建，m／v／可选 max v 的实际 dtype 和 numel | 构造器后的容量快照不能代表完整训练状态 |
| 想靠 BF16 前向减少优化器显存 | 参数和状态是否仍是 FP32 | 逐算子 autocast 与状态存储是两件事，按实际 Tensor 清单算账 |
| 打算把参数或状态也降精度 | 小更新能否写入、统计值能否保留，是否有明确主参数方案 | 内存模型能算出收益，数值／收敛代价仍需目标工作负载验证 |
| zero_grad 后部分参数仍改变 | grad 是 None 还是零，是否已有动量、是否启用 decay | 不参与反向与梯度数值为零有不同更新语义 |
| 恢复后 loss 或参数轨迹改变 | 是否漏掉 m、v、逐参数 step 或参数组配置 | 仅恢复权重不足以复现同一优化器状态 |
| 优化器更新耗时较高 | 比较普通、foreach、fused 的支持条件和测量结果 | foreach 的中间 Tensor list 可能增加参数载荷量级的峰值内存；融合也不消除全部持久状态 |
| 需要不同参数使用不同 decay | 明确参数组的归属与策略，并检查是否遗漏／重复 | bias 或归一化参数是否排除应由模型与训练配方决定，没有统一必选规则 |

foreach 的额外峰值开销来自官方说明和源码，不是本机 GPU 测量；本文普通路径被显式固定，不宣称该后端最快。目标 GPU 上还要固定参数列表、dtype、flags、warmup、同步、正确性误差与峰值内存口径，才能比较。[官方实现选项](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)、[本地源码说明](evidence/upstream/pytorch/main-optimizer.py-L272-L282.txt)

## 6. 两道代码练习

### 练习一：写出可与框架核对的标量 AdamW

从 [exercises.py](code/exercises.py) 的 `adam_step` 开始。输入为参数、梯度（允许 None）、不可变的 `AdamState(step,m,v)`，以及学习率、betas、epsilon、weight_decay、decoupled 标记。输出 `Update` 的字段定义见 [代码合同](code/README.md)。

要求：

- `decoupled=True` 时统计原梯度，再单独计算衰减；`False` 时先把 `weight_decay × 参数` 加进梯度，进入同一套 m／v 递推。
- 做偏差修正，epsilon 在平方根外。None 原样保留参数和状态，零梯度仍参与更新。
- 输入及中间结果有限，拒绝 bool 冒充数值；step 是非负整数，v 非负，betas 属于 `[0,1)`，学习率和衰减非负。本教学参考要求 `eps>0`，这是比库更窄的合同，不是说 PyTorch 禁止零 epsilon。
- 不实现 AMSGrad、maximize、complex、稀疏梯度或 fused 路径。

验收：`w=1,g=2` 的首次更新约为 `0.8900000005`；首次零梯度在 AdamW／耦合 Adam 下分别约为 `0.99`／`0.90000001`；固定梯度的偏差修正结果保持该梯度及其平方。再与真实 float64 CPU 优化器逐步对照，比较参数、m、v、step。

<details>
<summary>详解与完整答案</summary>

[answers.py](code/answers.py) 保留完整实现。先检查状态与参数，再根据是否解耦决定 `gradient_used`；更新两组统计量，分别计算 `decay_delta` 和 `adaptive_delta`，最后更新参数。用不可变结果便于检查每个分量，避免把被修改过的参数误用于同一时刻的 L2 梯度。

None 分支不推进 step；零梯度没有进入这个分支。二阶原始矩使用梯度平方，不是平方根，也不是 `m*m`。有限输入仍可能产生非有限中间结果，例如极大梯度相乘，因此答案在计算后也检查，并把不可表示的数值拒绝为 ValueError。

从本篇目录运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s code -p test_answers.py -v
```

[真实单测](evidence/runs/unittest.txt) 包含公式、恒定梯度偏差修正、None／零、无效状态、布尔值和极端数值，以及真实 AdamW 和耦合 Adam 的逐步对照。标量答案是 Python 浮点参考，不模拟低精度内核重排；测试使用明确容差。

</details>

### 练习二：查明状态占用，并比较两种恢复与更新精度

实现 [exercises.py](code/exercises.py) 中的 `torch_trace`：

1. 参数初始化为显式 CPU float64 的 `[1]`，普通 AdamW 使用 `lr=.1`、`betas=(.9,.999)`、`eps=1e-8`、`weight_decay=.1`；显式设置 `foreach=False,fused=False`。
2. 接收 `[1,0,None,-.5,.2]`，每次将缺失梯度与数值梯度分别处理，记录参数、m、v、逐参数 step 和状态 Tensor 数量。
3. 在指定完成边界深拷贝参数与公开 optimizer state，重建后继续；再对照故意只恢复参数的错误版本。
4. 扩展 `state_budget`，计算参数、梯度、两组 moment、可选 max moment 和主参数的逻辑字节数。区分 GB 和 GiB。

验收：None 不创建或推进该参数状态，零梯度会参与；五个指定边界的完整恢复记录与基线相同，只恢复参数有差异。8 个 FP32 元素的参数＋梯度＋状态含 step 共 `132` 字节，BF16 普通路径为 `68` 字节，FP32 AMSGrad 为 `164` 字节。

进一步阅读提供的精度对照：解释为什么直接 BF16 的 100 次小更新仍为 `1`，而 FP32 主参数约为 `0.9899983`。不需要把该标量实验包装成真实模型训练。

<details>
<summary>详解与完整答案</summary>

真实执行答案在 [runtime_demo.py](code/runtime_demo.py)，算账函数在 [answers.py](code/answers.py)。`torch_trace` 每次先清理梯度，只在存在数值输入时创建该梯度；状态从优化器实际字典读取，不能自己根据 batch 数伪造 step。

恢复用 `copy.deepcopy` 防止快照引用继续被原状态修改，重建参数和匹配的优化器后载入公开 state_dict。只恢复参数的版本保留同样后续梯度，因此差异能定位到丢失的优化器历史，而不是随机输入变化。

`state_inventory` 按实际 `numel × element_size` 加总，包括当前普通路径的 step 标量；它不读取 GPU allocator。`state_budget` 是明确假设的算术模型，排除标量与临时内存。主参数精度实验显式持有 FP32 梯度，不能为了凑常见字节数把它写成 BF16。

运行全部例子，输出目录不能已有 results.json：

```bash
PYTHONDONTWRITEBYTECODE=1 python code/run_answers.py --output-dir /tmp/adamw-wiki-nov30-example
```

该脚本导出严格 JSON，使用 `allow_nan=False` 拒绝非法 JSON 数值，排他创建结果文件以保护已有证据。[stdout](evidence/runs/cli.txt)、[结果](evidence/runs/cpu/results.json) 与 [运行清单](evidence/runs/manifest.json) 保留实际输入、环境和结果。测试还检查 CPU 张量工厂不受 meta 默认设备影响，以及固定例子不消耗默认 RNG。

</details>

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础 | m、v 分别是什么，v 是方差吗？ | 梯度均值和梯度平方的移动平均；v 未减均值平方，是二阶原始矩 |
| 推导 | 为什么初始化为零后要偏差修正？ | 常数梯度展开会得到 `(1-beta^t)` 因子，早期估计被压小 |
| 机制 | AdamW 和给 loss 加 L2 差在哪？ | 后者把惩罚梯度送进 m／v 和归一化；AdamW 单独乘参数衰减因子 |
| 取舍 | 解耦是否意味着 decay 不依赖 lr？ | PyTorch 中仍有 `1-lr*weight_decay`，累计效果依赖学习率与参与更新次数 |
| 实现 | 梯度为零时为什么还会更新？ | 仍可能有历史动量和权重衰减；None 才会在本文路径过滤掉该参数 |
| 实现 | 构造优化器后为什么还没分配全部状态？ | 首次有梯度时才初始化，第一次 step 可能出现额外容量压力 |
| 数值 | BF16 前向是否必然意味着 BF16 状态？ | 看参数与状态初始化；普通类 zeros_like 参数，专用实现需单独核对 |
| 数值 | 已有 loss scaling，为什么还要关注主参数精度？ | 保护梯度范围与保留写回更新是不同阶段，小参数变化仍可能被舍入丢掉 |
| 恢复 | 只有模型权重能否继续同一轨迹？ | 通常不足，m／v／逐参数 step 和训练进度等也需要一致 |
| 性能 | fused 是否意味着不需要 m、v？ | 融合改变执行与临时开销，不等于消除算法持久状态；实际布局和 dtype 仍要检查 |

## 8. 适用范围与下一步

本文实现有限标量参考，运行普通 CPU Adam／AdamW，做公开状态的内存重载和合成更新精度实验。没有测 GPU、fused／foreach 性能、CUDA BF16 状态、FSDP／ZeRO、实际模型收敛或磁盘崩溃恢复。公式里的理想算术、Python 浮点参考和真实低精度写回分别标明。

下一步可讨论：**训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？** 它能衔接上一篇的反缩放顺序、本篇的真实更新单位和前面的分布式梯度布局。

资料：[参考资料与证据](references.md)。实际审查与运行：[审查记录](review.md)。返回 [Wiki 索引](../../index.md)。
