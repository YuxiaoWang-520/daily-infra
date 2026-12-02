---
title: "量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "01"
article_id: "08.01"
topics: [quantization, affine, symmetric, granularity, rounding-error, clipping-error]
prerequisites: ["01.03", "02.01"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# 量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.01` ｜ 发布日期：`2026-12-02`
> 上一节：无（本章首节） ｜ 下一节：[激活离群值、SmoothQuant 与旋转变换](../02-activation-outliers-smoothquant-rotation/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：均匀量化用**缩放步长（scale, $s$）**与**整数零点（zero-point, $z$）**把一段连续浮点区间 $[\alpha, \beta]$ 线性映射到离散整数网格，使存储与带宽按位宽线性压缩，同时在实数 $0$ 处保持零误差表示。量化总误差可精确分解为界内**舍入误差（rounding error）**与界外**截断误差（clipping error）**两项：放大 $[\alpha, \beta]$ 会消除截断却把步长 $\Delta$ 撑大，缩小 $[\alpha, \beta]$ 能压低舍入却可能过度截断离群值；而把缩放参数从 per-tensor 细化到 per-channel 与 per-group，则是用极小的元数据位宽开销换取局部动态范围收缩，从而在相同位宽下显著压低误差。读完本节后，你能从零推导仿射／对称量化与纯整型矩阵乘的零点交叉项、精确核算分组量化的有效位宽，并对照 PyTorch 源码与原生算子完成 CPU 逐比特核验。

## 1. 从一个真实场景开始

在 [02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md) 中我们看到，大语言模型在小 batch Decode 阶段每生成一个 token，都要把几乎整份模型权重从 HBM 搬进片上缓存做一次矩阵向量乘，算术强度极低，性能死死卡在**显存带宽**与**显存容量**上。以一个 7B 参数模型为例（仅作参数存储量估算，不含 KV Cache 与框架开销）：

- 用 [01.03 FP32、BF16、FP16 表示与数值误差](../../01-tensor-and-numerics/03-floating-point-formats/README.md) 讨论的 FP16／BF16（每参数 2 字节）存储，权重约占 **14 GB**；
- 压到 **INT8**（每参数 1 字节），理论权重体积降到约 **7 GB**（带宽搬运减半）；
- 压到 **INT4**（每参数 0.5 字节，外加少量分组缩放参数），理论权重体积可压到约 **3.6 GB**（相对 FP16 接近 $3.88\times$ 压缩）。

如果只是“粗暴把小数截掉”，神经网络权重通常集中在 $[-0.5, 0.5]$ 附近，直接转成整数会全部变成 `0`，模型瞬间失效。我们需要一套既能保留数值相对大小、又能支持高效低精度硬件运算的映射规则。

因此，本节只回答一个核心主问题：**量化怎样把连续浮点数映射到低比特整数网格，截断范围与量化粒度如何改变舍入误差、截断误差、元数据开销以及矩阵乘计算代价？**

## 2. 先补齐必要基础

先不抛任何抽象符号，我们直接用 **4 个具体的浮点数**走一遍映射到 4-bit 整数网格的过程。

### 2.1 从 4 个具体数字建立直觉：非对称仿射 vs 对称网格

假设某一层激活里出现这 4 个数：
$$x = [-0.20,\; 0.00,\; 0.60,\; 1.30]$$

4-bit 整数一共只有 $2^4 = 16$ 个离散刻度。我们可以怎样把 $[-0.20, 1.30]$ 这段长度 $1.50$ 的连续区间塞进 16 个格子里？

#### 方案一：用满无符号网格 `UINT4` $\{0, 1, \dots, 15\}$（非对称仿射量化）

这 16 个整数之间共有 $15 - 0 = 15$ 个等宽间隔。如果把 $-0.20$ 对齐到最小刻度 `0`，把 $+1.30$ 对齐到最大刻度 `15`，每个格子代表的实数宽度——即**缩放步长（scale，记作 $s$ 或 $\Delta$）**——正好是：
$$s = \frac{1.30 - (-0.20)}{15 - 0} = \frac{1.50}{15} = 0.10$$

接下来看实数 `0.00` 落在第几个整数刻度上：从 `-0.20`（刻度 `0`）往前走 `0.20`，正好走 $0.20 / 0.10 = 2$ 格，所以实数 `0.00` 对应整数刻度 **`2`**。这个代表实数 $0$ 的整数刻度就叫做**零点（zero-point，记作 $z$）**。现在把 4 个数逐个除以步长 $s = 0.10$、取最近整数、再加上零点 $z = 2$：

| 原始浮点 $x$ | $x / s$ | 四舍五入 $\lfloor x / s \rceil$ | 加零点 $q = \lfloor x / s \rceil + 2$ | 反量化 $\hat{x} = 0.10 \times (q - 2)$ | 误差 $\hat{x} - x$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `-0.20` | `-2.0` | `-2` | `0` | `-0.20` | `0.00` |
| `0.00` | `0.0` | `0` | `2` | `0.00` | `0.00` |
| `0.60` | `6.0` | `6` | `8` | `0.60` | `0.00` |
| `1.30` | `13.0` | `13` | `15` | `1.30` | `0.00` |

4 个数全部精准落点，均方误差（MSE）在 float32 下仅约 $3.55 \times 10^{-15}$（纯浮点表示误差）。

#### 方案二：强制零点 $z = 0$，改用有符号网格 `INT4`（对称量化）

如果我们不想额外存一个非零的 $z$，强制实数 `0.00` 必须对应整数 `0`（即 $z = 0$），就必须使用正负对称的步长去覆盖绝对值最大的那一端 $\max(|-0.20|, |1.30|) = 1.30$。此时有符号 4-bit 网格有两种常见边界约定：

1. **受限对称范围（restricted symmetric）`[-7, 7]`**（舍弃 `-8`，正负刻度数严格相等，共有 $14$ 个间隔，对 INT8 即 `[-127, 127]`）：
   $$s = \frac{1.30}{7} \approx 0.185714$$
   逐元素计算 $q = \operatorname{clamp}(\lfloor x / s \rceil, -7, 7)$：
   - `-0.20 / 0.185714 = -1.077` $\to q = -1 \to \hat{x} = -0.185714$；
   - `0.00` $\to q = 0 \to \hat{x} = 0.000000$；
   - `0.60 / 0.185714 = 3.231` $\to q = 3 \to \hat{x} = 0.557143$；
   - `1.30 / 0.185714 = 7.000` $\to q = 7 \to \hat{x} = 1.300000$。
   虽然 `-7` 到 `-2` 这 6 个负刻度几乎全部闲置浪费，步长 $s$ 扩大了 $1.86\times$，整体 MSE 从 $0$ 升至 **$0.000510$**；但它换来了 $z = 0$ 的计算极简性。
2. **全二补码范围（full two's complement）`[-8, 7]`**（对 INT8 即 `[-128, 127]`）：
   这里藏着一个初学者极容易踩坑的工程细节。在 PyTorch 的 `MinMaxObserver`（详见 §4）中，对称步长按整段整数跨度的一半计算：
   $$s = \frac{\max(|x_{\min}|, |x_{\max}|)}{(q_{\max} - q_{\min}) / 2} = \frac{1.30}{(7 - (-8)) / 2} = \frac{1.30}{7.5} \approx 0.173333$$
   结果最大正值 `1.30` 除以 $s$ 得到 `7.5`，按 IEEE 754 偶舍入变成 `8`，再被强行截断回 `q_max = 7`，反量化变成 $7 \times 0.173333 = 1.213333$（正端反而引入了 `0.0867` 的边沿截断误差！），使本例 MSE 升到 **$0.003656$**。到了 INT8（`[-128, 127]`），同样会出现分母为 **`127.5`** 而非 `127` 的现象，导致输入 `[-1.0, 1.0]` 的正端 `1.0` 反量化成 `0.996078`（实测见 `evidence/runs/cpu/results.json`）。

### 2.2 统一公式：均匀仿射量化与对称量化

把上面的手算过程抽象为标准形式（对照 Jacob et al., 2018 §2.1 Eq. 1 与 Nagel et al., 2021 §2.2 Eq. 4–8）：

给定目标整数网格 $[q_{\min}, q_{\max}]$（对 $b$-bit 无符号常取 $[0, 2^b - 1]$；对有符号对称取 $[-(2^{b-1}-1), 2^{b-1}-1]$ 或 $[-2^{b-1}, 2^{b-1}-1]$）以及选定的浮点截断区间 $[\alpha, \beta]$：

1. **量化（Quantize）**：
   $$q = \operatorname{clamp}\left(\left\lfloor \frac{x}{s} \right\rceil + z;\; q_{\min},\; q_{\max}\right)$$
   其中 $\lfloor \cdot \rceil$ 为最近整数舍入（PyTorch 与多数硬件采用 IEEE 754 四舍六入五成双，round-half-to-even），$\operatorname{clamp}(v; a, c) = \min(\max(v, a), c)$。
2. **反量化（Dequantize）**：
   $$\hat{x} = s \cdot (q - z)$$
3. **非对称参数（Asymmetric / Uniform Affine）**：
   $$s = \frac{\beta - \alpha}{q_{\max} - q_{\min}}, \qquad z = \operatorname{clamp}\left(q_{\min} - \left\lfloor \frac{\alpha}{s} \right\rceil;\; q_{\min},\; q_{\max}\right)$$
4. **对称参数（Symmetric）**：强制 $z = 0$（若用无符号容器如 `quint8` 承载对称网格，则 $z$ 固定取中点 $128$），步长仅由最大绝对值决定：
   $$s = \frac{\max(|\alpha|, |\beta|)}{(q_{\max} - q_{\min}) / 2} \quad (\text{受限对称时即 } \frac{\max(|\alpha|, |\beta|)}{2^{b-1} - 1})$$

> **术语速记（首次出现说明）**：
> - **伪量化（Fake Quantization）**：在浮点张量上执行“量化再立刻反量化” $\hat{x} = s(\operatorname{clamp}(\lfloor x/s \rceil + z, q_{\min}, q_{\max}) - z)$，输出仍是浮点数，用于在浮点硬件上模拟低比特舍入与截断误差（PTQ 评估或 QAT 训练）。
> - **离线校准（Calibration）**：在训练后量化（PTQ）中，用少量代表性样本跑前向传播统计张量分布，进而确定每层 $[\alpha, \beta]$ 与 $(s, z)$ 的过程。

### 2.3 一个容易忽略的约束：为什么实数 `0.0` 必须精确可表示？

**初学者常见误区**：“如果一个 ReLU 后的激活张量全部落在 $[1.0, 4.0]$，我把 `1.0` 映射到 `q=0`、`4.0` 映射到 `q=15`，步长只要 $(4-1)/15 = 0.20$，不是比包含 `0.0` 更省精度吗？”

**反例与原因**：Jacob et al. (2018) §2.1 与 Nagel et al. (2021) §2.2 明确指出，神经网络中广泛存在**零填充（zero-padding）**与 ReLU 产生的精确零值。假设你把 $[1.0, 4.0]$ 硬塞进 `[0, 15]` 且不要求 `0.0` 在区间内（即设置 `include_zero=False`），虽然 `[1.0, 2.0, 3.0, 4.0]` 可以用步长 $s = 0.20$、未截断零点 $z = 0 - \lfloor 1.0 / 0.20 \rceil = -5$ 精确映射到 `[0, 5, 10, 15]`（MSE 严格为 `0.0`），但 $z = -5$ **已经掉出无符号网格 `[0, 15]` 之外**！一旦卷积核做 zero-padding 需要填一个实数 `0.0`，它会被饱和截断到 `q = 0`，反量化变成 **`1.0` 而非 `0.0`**（CPU 实测见 `evidence/runs/cpu/results.json` 中 `no_zero_inclusion_zero_maps_to: 1.0`），每次 padding 都会向特征图注入巨大的固定偏移噪声。

因此，PyTorch 在计算仿射参数时（见 §4 `observer.py:374-375`）会**强制把区间扩充到包含 `0.0`**：
$$\alpha_{\text{eff}} = \min(\alpha, 0), \qquad \beta_{\text{eff}} = \max(\beta, 0)$$
对 `[1.0, 2.0, 3.0, 4.0]` 量化到 `UINT4 [0, 15]` 时，实际区间变成 `[0.0, 4.0]`，步长变为 $4.0 / 15 \approx 0.266667$、$z = 0$，确保 `dequant(quant(0.0)) == 0.0` 严格成立（CPU 实测与 `MinMaxObserver` 逐位一致，见 `evidence/runs/cpu/results.json`）。只有当某些张量永不做零填充、也不走纯整型偏置合并（如嵌入表查表 `per_channel_affine_float_qparams`）时，才会放弃整数零点改用浮点偏移。

### 2.4 当 $z \neq 0$ 时，纯整型矩阵乘为什么多出“交叉项”？

理解对称与非对称工程取舍的关键，是把仿射反量化公式直接代进矩阵乘 $Y = \hat{X} \hat{W}^T$（$X \in \mathbb{R}^{M \times K}$ 为激活，$W \in \mathbb{R}^{N \times K}$ 为权重）。设激活量化参数为 $(s_x, z_x)$、权重量化参数为 $(s_w, z_w)$（支持权重按输出通道 $j$ 独立取 $s_{w,j}, z_{w,j}$）：

$$Y_{i,j} = \sum_{k=1}^{K} \hat{X}_{i,k} \hat{W}_{j,k} = s_x s_{w,j} \sum_{k=1}^{K} \left(q_{x,ik} - z_x\right)\left(q_{w,jk} - z_{w,j}\right)$$

如果在内层循环里先做 $q_{x,ik} - z_x$ 和 $q_{w,jk} - z_{w,j}$ 再相乘，一方面需要把 8-bit 整数提前扩宽到 16-bit（减法可能越界），另一方面会带来 $2MNK$ 次额外减法。Jacob et al. (2018) §2.3 Eq. (7)–(9) 与 Nagel et al. (2021) §2.3 Eq. (13) 给出标准展开：

$$Y_{i,j} = s_x s_{w,j} \Biggl[ \underbrace{\sum_{k=1}^{K} q_{x,ik} q_{w,jk}}_{\text{① 纯低比特整型 GEMM}} \;-\; \underbrace{z_x \sum_{k=1}^{K} q_{w,jk}}_{\text{② 静态权重行和（可离线折叠）}} \;-\; \underbrace{z_{w,j} \sum_{k=1}^{K} q_{x,ik}}_{\text{③ 动态激活行和（在线额外开销）}} \;+\; \underbrace{K z_x z_{w,j}}_{\text{④ 静态常数项（可离线折叠）}} \Biggr]$$

请紧盯括号里的 4 项：
- **第 ① 项**是纯低比特整型乘加（如 `INT8 × INT8 → INT32` 累加），复杂度 $O(MNK)$，直接吃满整型 Tensor Core／SIMD 吞吐。
- **第 ② 项与第 ④ 项**只依赖静态权重 $q_w$ 和校准常量，**推理前即可离线算好并直接加进线性层的 bias 中**，在线开销几乎为零！
- **第 ③ 项** $-z_{w,j} \sum_k q_{x,ik}$ 依赖实时输入激活 $q_x$，每个推理 batch 都必须在运行时额外扫描输入求行和（复杂度 $O(MK)$）再乘以 $z_{w,j}$ 写回累加器。

现在一下子就能看穿工业界最经典的配置——**权重对称量化（$z_w = 0$）＋ 激活非对称量化（$z_x \neq 0$）**：只要令 $z_w = 0$，**第 ③ 项（数据相关交叉项）和第 ④ 项立刻恒等于 `0`**！激活仍然享有非对称网格对偏态分布（如 ReLU／SiLU 输出）的高利用率，而矩阵乘热路径上只剩纯整型 GEMM 加一个离线折叠好的 bias，零额外在线归约成本！

## 3. 用具体例子走一遍

现在我们用两个完全可手算的例子，看清**截断范围**与**量化粒度**如何主导量化误差，并用一张端到端流程图串起所有环节。

### 3.1 舍入误差 vs 截断误差：手算 U 型权衡曲线

先给出误差的严格分解。给定 $[\alpha, \beta]$ 与对应的 $(s, z)$，对张量中每个元素 $x_i$，先算未截断的取整坐标 $q_i^{\text{raw}} = \lfloor x_i / s \rceil + z$。按 $q_i^{\text{raw}}$ 是否落在 $[q_{\min}, q_{\max}]$ 内（注意这恰好与 PyTorch `FakeQuantize` 保存的截断掩码完全一致），把全部 $N$ 个元素划分为互不相交的两组：

$$\text{MSE}_{\text{total}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{x}_i - x_i)^2 = \underbrace{\frac{1}{N} \sum_{i \in \text{界内}} (\hat{x}_i - x_i)^2}_{\text{MSE}_{\text{round}} \text{（舍入误差）}} + \underbrace{\frac{1}{N} \sum_{i \in \text{越界}} (\hat{x}_i - x_i)^2}_{\text{MSE}_{\text{clip}} \text{（截断误差）}}$$

- **界内元素**：与最近整数网格点的距离不超过半个步长，即 $|\hat{x}_i - x_i| \le \frac{\Delta}{2}$（记步长 $\Delta = s$）。
- **均匀噪声方差启发式 $\Delta^2 / 12$**：在经典高率量化近似下，若满足三个前提——① 无截断、② 步长远小于信号标准差（$\Delta \ll \sigma$）、③ 分布在每个量化格内近似光滑均匀——则界内舍入误差 $e = \hat{x} - x$ 近似服从 $[-\Delta/2, \Delta/2]$ 上的均匀分布，其方差可直接积分得到：
  $$\operatorname{Var}(e) = \frac{1}{\Delta} \int_{-\Delta/2}^{\Delta/2} e^2\,de = \left.\frac{e^3}{3\Delta}\right|_{-\Delta/2}^{\Delta/2} = \frac{\Delta^2}{12}$$
  这告诉我们一个关键标度律：**步长 $\Delta$ 每放大 $2\times$，界内舍入均方误差会按平方放大 $4\times$**（即每少 1 bit，步长翻倍，理论舍入噪声功率增加 $4\times \approx 6.02\text{ dB}$）。但请务必牢记其前提：一旦离群值把 $\Delta$ 拉得比密集区标准差 $\sigma$ 还大，所有密集元素会集体塌缩进 `0` 这一个格子，实测舍入 MSE 就会大幅偏离 $\Delta^2 / 12$！

下面用一个 **100 元素、10 秒可口算** 的例子亲手体验截断与舍入的拉锯战：
假设张量由 **50 个 `+0.30`、49 个 `-0.30` 和 1 个离群值 `+1.40`** 组成，采用受限对称 INT4（`[-7, 7]`）：

1. **保守 Min-Max（$[-1.40, 1.40]$）**：
   - 步长 $\Delta = 1.40 / 7 = 0.20$；
   - `+1.40` 精准落到 $q = 7 \to \hat{x} = +1.40$（截断误差 $= 0$）；
   - 但 99 个密集值 $\pm 0.30$ 除以 $0.20$ 得到 $\pm 1.5$，按偶舍入全变成 $\pm 2 \to \hat{x} = \pm 0.40$，每个误差 $\pm 0.10$（平方 $0.01$）！
   - $\text{MSE}_{\text{total}} = \frac{99 \times 0.01 + 0}{100} = \mathbf{0.009900}$（舍入 `0.009900` ＋ 截断 `0`）。
2. **适度截断（$[-0.70, 0.70]$）**：
   - 步长腰斩为 $\Delta = 0.70 / 7 = 0.10$；
   - 99 个密集值 $\pm 0.30 / 0.10 = \pm 3$ 全部**零误差落格**（舍入误差降为 `0`！）；
   - 仅 1 个离群值 `+1.40` 被截断到 `+0.70`，误差 $-0.70$（平方 $0.49$），分摊到 100 个元素上仅贡献 $0.49 / 100 = 0.004900$；
   - $\text{MSE}_{\text{total}} = \mathbf{0.004900}$——**总误差直接砍掉一半以上！**
3. **过度截断（$[-0.35, 0.35]$）**：
   - 步长进一步压到 $\Delta = 0.05$，99 个密集值误差仍是 `0`，但离群值被狠截到 `+0.35`（误差 $-1.05$，平方 $1.1025$）；
   - $\text{MSE}_{\text{total}} = \mathbf{0.011025}$——**反超 Min-Max，变得更差！**

如果再用网格搜索（`mse_grid`，100 步）寻找最优界，在 $[-1.091, 1.091]$（$\Delta \approx 0.1559$）处还能把总 MSE 进一步压到 **$0.001091$**（详见 `evidence/runs/cpu/results.json`）。这就是典型的 **U 型误差曲线**：不截断吃大舍入，截过头吃大饱和，只有平衡点才最优。

### 3.2 量化粒度与精确有效位宽核算

当矩阵不同行（或同一行不同段）的数值尺度相差 $10\times$ 时，就算把截断范围调到最优，全张量共用一个 scale 依然捉襟见肘。看一个 $2 \times 8$ 的权重矩阵（第 0 行前半段幅值 `0.4`、后半段突然跳到 `4.0`；第 1 行整体幅值在 `0.2` 到 `0.5`）：

```text
Row 0: [-0.4, -0.1,  0.2, 0.4  |  -4.0, -1.0,  2.0, 4.0]
Row 1: [-0.2,  0.0,  0.1, 0.2  |  -0.5, -0.25, 0.25, 0.5]
```

对其做受限对称 INT4（`[-7, 7]`）量化，比较三种粒度（CPU 实测自 `evidence/runs/cpu/results.json`）：

| 量化粒度 | `scale` 形状 | 共享范围 | 实测 MSE | 误差下降倍数（相对 per-tensor） |
| --- | --- | --- | ---: | ---: |
| **per-tensor**（逐张量） | `(1,)` | 全部 16 个元素共用 $\Delta = 4/7$ | `0.027251` | $1.00\times$ |
| **per-channel**（逐输出行） | `(2,)` | Row 0 用 $4/7$，Row 1 独立用 $0.5/7$ | `0.013412` | $2.03\times$ |
| **per-group**（`group_size=4`） | `(2, 2)` | 每 4 个相邻权重独立 1 个 scale | `0.006614` | **$4.12\times$** |

粒度越细、误差越小，但缩放参数本身也要占显存和带宽！设权重本身占 $b$ bit，每 $g$ 个权重共享 1 个占 $b_{\text{scale}}$ bit 的缩放因子和 1 个占 $b_{\text{zp}}$ bit 的零点（对称量化时 $b_{\text{zp}} = 0$），则**精确有效位宽（effective bits per weight）**为：

$$\text{bits}_{\text{eff}} = b + \frac{b_{\text{scale}} + b_{\text{zp}}}{g}, \qquad \text{相对 FP16 压缩比} = \frac{16}{\text{bits}_{\text{eff}}}$$

带入大模型常见配置（由 `effective_bits_per_weight` 精确复算）：

| 配置方案 | 权重 $b$ | 组大小 $g$ | $b_{\text{scale}}$ | $b_{\text{zp}}$ | 元数据开销（bit/w） | 有效位宽（bit/w） | 相对 FP16 理论压缩比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8 per-tensor 对称（$4096^2$） | 8 | 16,777,216 | 16 | 0 | `0.000001` | `8.0000` | `2.000×` |
| INT8 per-channel 对称（$K=4096$） | 8 | 4,096 | 16 | 0 | `0.003906` | `8.0039` | `1.999×` |
| **INT4 per-group 128 对称（FP16 scale）** | 4 | 128 | 16 | 0 | **`0.125000`** | **`4.1250`** | **`3.879×`** |
| **INT4 per-group 128 非对称（FP16 s + INT4 z）** | 4 | 128 | 16 | 4 | **`0.156250`** | **`4.15625`** | **`3.850×`** |
| INT4 per-group 128 非对称（FP16 s + FP16 z） | 4 | 128 | 16 | 16 | `0.250000` | `4.2500` | `3.765×` |
| INT4 per-group 64 对称（FP16 scale） | 4 | 64 | 16 | 0 | `0.250000` | `4.2500` | `3.765×` |
| INT4 per-group 32 对称（FP16 scale） | 4 | 32 | 16 | 0 | `0.500000` | `4.5000` | `3.556×` |

一目了然：当 `group_size=128` 时，每组多存一个 FP16 scale 仅增加 **0.125 bit／权重**（总有效位宽 `4.125 bit`），却能把大跨度行内的误差打掉数倍——这正是 GPTQ／AWQ／GGUF 等 W4A16 方案普遍默认 `group_size=128` 的根本原因；而如果进一步缩到 `group_size=32`，元数据开销蹿升到 `0.50 bit`（有效位宽 `4.50 bit`），同时反量化循环中加载 scale 的频率也翻了 $4\times$。

### 3.3 端到端量化、误差与计算路径图解

下图对应本地可重建图源 [figures/quantization-pipeline.mmd](figures/quantization-pipeline.mmd)，把粒度选择、截断范围、对称／非对称分支、两类误差来源与两类矩阵乘路径串成一张完整链路图：

```mermaid
flowchart TD
    A["连续浮点张量 x (FP32 / FP16 / BF16)"] --> B["选择量化粒度<br/>per-tensor / per-channel / per-group"]
    B --> C["确定截断范围 [alpha, beta]<br/>Min-Max / Percentile / MSE 搜索"]
    C --> D{"对称还是非对称?"}
    D -->|"对称 (z = 0)"| E1["s = max(|alpha|, |beta|) / q_scale<br/>无零点偏移，消去数据相关交叉项"]
    D -->|"非对称 (z != 0)"| E2["s = (beta - alpha) / (q_max - q_min)<br/>z = clamp(q_min - round(alpha / s), q_min, q_max)"]
    E1 --> F["量化映射<br/>q = clamp(round_even(x / s) + z, q_min, q_max)"]
    E2 --> F
    F --> G1["超界元素: 截断误差 (Clipping Error)<br/>|x| 越界被饱和到 q_min 或 q_max"]
    F --> G2["界内元素: 舍入误差 (Rounding Error)<br/>逐元素界在 [-s/2, s/2]，高率近似 Var ≈ s^2 / 12"]
    F --> H["反量化近似<br/>x_hat = s * (q - z)"]
    H --> I{"矩阵乘计算路径"}
    I -->|"纯整型路径 (W8A8)"| J1["INT8 x INT8 -> INT32 累加<br/>按 Jacob 展开处理 z 交叉项 + 重缩放"]
    I -->|"仅权重量化 (W4A16)"| J2["按 group 读取 INT4 + s/z<br/>寄存器内反量化为 FP16/BF16 计算"]
```

## 4. 从原理走到当前代码

教科书公式很容易记住，但工程排障时真正决定数值是否逐位对齐的，是框架源码里的每一个边界条件。本节直接核验官方 **PyTorch** 仓库 `origin/main` 固定提交 `66485cb7817fe710036e9d4be40ec567e62c3acb`（本地缓存获取时间 `2026-12-02T15:23:12+08:00`），并与本机运行的稳定发行版 PyTorch `2.15.0`（构建 commit `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`，CPU）逐行比对（完整片段与差异核对见 [源码笔记](evidence/source-notes.md) 与 [evidence/upstream/pytorch/](evidence/upstream/pytorch/LICENSE)）。

### 4.1 源码问题一：`observer.py` 如何计算 `scale` 与 `zero_point`，以及如何保证 0 可表示？

读下面代码前，先回想 §2.1 与 §2.3 的两个问题：① 全正张量怎么防止实数 `0` 掉出网格？② 对称量化用 `[-128, 127]` 还是 `[-127, 127]` 会怎样改变分母？

查看固定版本 [`torch/ao/quantization/observer.py` L348–L428](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L348-L428)（本地归档 [main-observer.py-L348-L428.txt](evidence/upstream/pytorch/main-observer.py-L348-L428.txt)）中 `UniformQuantizationObserverBase._calculate_qparams` 的核心逻辑：

```python
quant_min, quant_max = self.quant_min, self.quant_max
min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
max_val_pos = torch.max(max_val, torch.zeros_like(max_val))
...
if (
    self.qscheme == torch.per_tensor_symmetric
    or self.qscheme == torch.per_channel_symmetric
):
    max_val_pos = torch.max(-min_val_neg, max_val_pos)
    scale = max_val_pos / (float(quant_max - quant_min) / 2)
    scale = torch.max(scale, self.eps)
    if self.dtype in [torch.quint8, torch.uint8]:
        ...
        zero_point = zero_point.new_full(zero_point.size(), 128)
...
else:
    scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
    scale = torch.max(scale, self.eps)
    zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int)
    zero_point = torch.clamp(zero_point, quant_min, quant_max)
```

这不到 20 行代码一次性解答了四个关键工程细节：
1. **强制包零（L374–L375）**：`min_val_neg` 上限压在 `0`，`max_val_pos` 下限抬到 `0`，确保 `0.0` 永远在统计区间内。
2. **全零／常数张量防除零（L387, L408）**：`scale = torch.max(scale, self.eps)`，默认 `eps = torch.finfo(torch.float32).eps`（约 `1.192e-7`），避免输入全 0 时出现 `0 / 0 = NaN`。
3. **对称分母 `127.5` vs `127.0`（L386）**：分母固定写成 `float(quant_max - quant_min) / 2`。若沿用 `qint8` 默认的 `[-128, 127]`，分母就是 `127.5`；若显式传入 `quant_min=-127, quant_max=127`，分母才是 `127.0`。
4. **per-tensor 与 per-channel 复用同一套公式**：`MinMaxObserver.forward`（[`observer.py` L558–L585](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L558-L585)）用全局 `torch.aminmax(x)` 维护标量极值；`PerChannelMinMaxObserver._forward`（[`observer.py` L763–L797](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/observer.py#L763-L797)）先把 `ch_axis` 换到第 0 维、`torch.flatten(y, start_dim=1)`，再按 `dim=1` 调 `torch.aminmax(y, dim=1)` 得到一维极值向量，随后统一交给 `_calculate_qparams`。

经比对，本机已安装 PyTorch `2.15.0` 与 `origin/main` 在上述 per-tensor／per-channel 整型仿射及对称路径上**代码逐行一致**（唯一 1 行差异在本文不使用的 `per_channel_affine_float_qparams` 浮点零点分支，见 [源码笔记](evidence/source-notes.md)）。

### 4.2 源码问题二：C++ 内核怎样处理乘法、舍入平局与截断掩码？

接着追下去：`FakeQuantize.forward`（[`torch/ao/quantization/fake_quantize.py` L228–L261](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/ao/quantization/fake_quantize.py#L228-L261)）按 `self.is_per_channel` 分别调用 `torch.fake_quantize_per_tensor_affine`（[`FakeQuantPerTensorAffine.cpp` L31–L110](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/FakeQuantPerTensorAffine.cpp#L31-L110)）与 `torch.fake_quantize_per_channel_affine`（[`FakeQuantPerChannelAffine.cpp` L32–L107](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/FakeQuantPerChannelAffine.cpp#L32-L107)），最终落到 CPU 内核 [`QuantizedOpKernels.cpp` L2656–L2739](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L2656-L2739) 与 [L2795–L2873](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L2795-L2873)：

```cpp
float inv_scale = 1.0f / sc;
...
auto qval_f = z_point + std::nearbyint(*input_val * inv_scale);
const auto qval = static_cast<int64_t>(std::fmin(std::fmax(qval_f, quant_min), quant_max));
*output_val = (qval - z_point) * sc;
*mask_val = ((quant_min <= qval_f) && (qval_f <= quant_max));
```

这里同样藏着三个决定“为什么我的手写量化和 PyTorch 差了 1 个格”的关键细节：
1. **先乘倒数 `inv_scale = 1.0f / sc`，而不是直接做浮点除法 `*input_val / sc`**：在 IEEE 754 float32 下，两者在半整数边界偶尔会相差 1 ULP，从而翻动取整结果。
2. **使用 `std::nearbyint`（四舍六入五成双 / round-half-to-even）而非 `std::round`（half-away-from-zero）**：在 [`AffineQuantizerBase.cpp` L35–L172](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/aten/src/ATen/native/quantized/AffineQuantizerBase.cpp#L35-L172) 注释中（L39–L46, L119–L125），作者明确写明原因——`std::nearbyint` 遵循 CPU 默认舍入模式，能直接与 x86 AVX-512（如 `_mm512_cvtps_epi32`）和 ARM NEON 向量指令保持一致，且吞吐更高。例如 `[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]` 会舍入到 `[-2, -2, 0, 0, 2, 2]`。
3. **保存截断掩码 `mask_val`**：QAT 反向传播使用直通估计器（STE），对界内元素传回梯度 `1`，对被截断饱和的界外元素把梯度清零 `0`（见 `FakeQuantPerTensorAffine.cpp` L133：`return dY * mask`）。

### 4.3 论文定义、PyTorch 原生实现与现代 LLM 工程的差异对照

| 维度 | 论文定义（Jacob 2018 / Nagel 2021） | PyTorch `torch.ao.quantization`（`main` `66485cb7`） | 现代 LLM 量化工程（如 W4A16 / W8A8） |
| --- | --- | --- | --- |
| 舍入规则 | 通用记号 $\lfloor \cdot \rceil$，未限定平局规则 | `std::nearbyint(x * (1.0f / sc))`（round-half-to-even） | 随具体 CUDA／Triton 内核而定（常见 `rint`／`__float2int_rn` 偶舍入） |
| 对称 INT8 范围 | Nagel Eq. 8c 给出 `[-128, 127]`；亦常用 `[-127, 127]` | 默认 `qint8` `[-128, 127]` 分母取 `127.5`；显式设 `[-127, 127]` 时分母为 `127.0` | 多取受限对称 `[-127, 127]` 或 `[-7, 7]`，避免正端边沿截断与 `-128 × -128` 溢出风险 |
| per-group 粒度 | Nagel §2.2 提及分组粒度但受限于早期加速器未展开 | `FakeQuantize` 原生只内置 per-tensor 与 per-channel | 权重按 `group_size=128` 分组（等价 reshape 为 2D 逐行量化），由 `torchao` 或 Marlin／CUTLASS 算子融合反量化 |
| 缩放乘子表示 | Jacob §2.2 Eq. 6 定点化 $M = 2^{-n} M_0$ 避免浮点乘法 | 伪量化直接用 FP32 `scale` 乘回 | GPU 推理常保留 FP16／FP32 scale 在 Tensor Core 累加后做浮点重缩放 |

### 4.4 本机 CPU 逐比特核验结果

我们在本地 CPU 环境（Python `3.12.16` + PyTorch `2.15.0`）把 [code/answers.py](code/answers.py) 与 PyTorch 原生算子逐元素对比（完整记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/unittest.txt](evidence/runs/unittest.txt)）：

- `per_tensor` 非对称 UINT8 对照 `MinMaxObserver` + `torch.fake_quantize_per_tensor_affine`：`torch.equal == True`，**最大绝对误差 `0.0`**；
- `per_channel` 对称 INT8（`axis=0` 与 `axis=1`）对照 `PerChannelMinMaxObserver` + `torch.fake_quantize_per_channel_affine`：`torch.equal == True`，**最大绝对误差 `0.0`**。

## 5. 工程上怎样选择与验证

把前面的原理、源码与数值结果汇总为一套可落地的决策表。需要强调：**以下对比中，位宽与显存占用属于理论估算，误差与算子对齐来自本机 CPU 数值验证，而 GPU 端到端吞吐与延迟受内核融合、权重重排和 Tensor Core 形态支配，不从本节 CPU 实验外推**（GPU 算子专题见后续 `08.05`）。

### 5.1 对称 vs 非对称、粒度的工程选型

| 选型维度 | 常见工程默认 | 收益来源 | 付出的代价与失效条件 |
| --- | --- | --- | --- |
| **权重：对称 vs 非对称** | W8A8 选**对称**；W4A16 可选对称或非对称 | W8A8 令 $z_w = 0$ 直接消去在线数据相关交叉项；W4A16 寄存器内反量化，非对称可更好利用 16 档 | 若 W4A16 非对称用 FP16 存 `zp`，`g=128` 时元数据从 `0.125` 翻倍至 `0.25 bit/w`（通常改用 INT4 打包存 `zp` 压到 `0.15625 bit/w`） |
| **激活：对称 vs 非对称** | 单尾分布（ReLU）用非对称；双尾近似零均值（GELU／SiLU／Linear 输入）多用对称或动态非对称 | 非对称不浪费负半轴刻度；对称免去偏置重算 | 大模型激活存在跨通道极端离群值，单纯靠对称／非对称切换无法解决（须引入 `08.02` 的 SmoothQuant 或旋转变换） |
| **权重粒度** | W8A8 用 **per-channel（按输出行）**；W4A16 用 **per-group（`g=128`）** | 按输出行缩放可完全提到 GEMM 内积求和号 $\sum_k$ 之外；`g=128` 用 `0.125 bit/w` 代价压低组内尺度方差 | 权重按输入通道分 scale 无法提到求和号之外；`g` 过小（如 `g=32`）会抬高有效位宽（`4.5 bit`）并加重反量化指令比 |
| **激活粒度** | **per-token（逐行）** 动态量化或 **per-tensor** 静态量化 | 对输入矩阵 $X \in \mathbb{R}^{M \times K}$，每个 token $i$ 的 scale $s_{x,i}$ 可以提到求和号 $\sum_k$ 之外，硬件友好 | **per-input-channel（逐列）激活量化不能直接提到 $\sum_k$ 之外**（Nagel et al. §2.3 `Per-tensor and per-channel quantization`），这是 `08.02` 必须把激活通道方差迁移到权重上的核心原因！ |

### 5.2 截断范围校准（Min-Max vs Percentile vs MSE 搜索）及 $\Delta^2 / 12$ 的边界

我们用 4096 元素合成分布（主体 $N(0, 0.25^2)$ ＋ 4 个占比约 `0.1%` 的离群值）做 INT4 受限对称量化 CPU 实测（详见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)），直接对比两种离群强度：

| 测试分布（INT4 `[-7, 7]`） | 校准方法 | 截断界 $\beta$ | 步长 $\Delta$ | 舍入 MSE | 截断 MSE | **总 MSE** | 相对 Min-Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **中等离群**（`3.5–4.2`，约 $15\sigma$） | `minmax` | `4.200` | `0.6000` | `0.029022` | `0.000000` | `0.029022` | `1.00×` |
| 中等离群 | `percentile (99.5%)` | `0.717` | `0.1025` | `0.000860` | `0.009834` | `0.010694` | `2.71×` 更低 |
| 中等离群 | `percentile (99.9%)` | `0.953` | `0.1362` | `0.001544` | `0.008401` | `0.009945` | `2.92×` 更低 |
| **中等离群** | **`mse_grid`（120 步）** | **`1.283`** | **`0.1833`** | **`0.002750`** | **`0.006627`** | **`0.009376`** | **`3.10×` 更低** |
| **极端离群**（`7.2–9.5`，约 $35\sigma$） | `minmax` | `9.500` | `1.3571` | `0.060796` | `0.000000` | `0.060796` | `1.00×` |
| **极端离群** | **`percentile (99.5%)`** | **`0.717`** | **`0.1025`** | `0.000860` | **`0.062229`** | **`0.063090`** | **反而变差！** |
| **极端离群** | **`mse_grid`（120 步）** | **`3.205`** | **`0.4579`** | `0.017395` | `0.029695` | **`0.047090`** | **`1.29×` 更低** |

从上表能直接读出两条极有价值的排障规律：
1. **盲选分位数会“过截断”**：在极端离群场景下，`percentile (99.5%)` 把 4 个高达 `9.5` 的值一刀切到 `0.717`，截断 MSE 暴涨到 `0.062229`，总误差甚至不如什么都不截的 `minmax`（`0.060796`）；而显式平衡两项误差的 `mse_grid` 无论中等还是极端离群都能稳定拿到最低总 MSE。
2. **$\Delta^2 / 12$ 何时准、何时失效**：在干净的 8192 元素标准高斯 $N(0, 1)$ 上，INT8 实测界内舍入 MSE（`8.543e-5`）与理论 $\Delta^2 / 12$（`8.553e-5`）比值为 **`0.9988`**，高度吻合；但在极端离群 `minmax` 场景下，步长 $\Delta = 1.3571$ 远大于主体标准差 $\sigma = 0.25$，绝大多数元素塌缩到 `0` 刻度，理论预测 $\Delta^2 / 12 = 0.1535$ 而实测界内舍入 MSE 仅为 `0.0608`（比值 **`0.396`**，偏差达 $2.5\times$）。

## 6. 代码练习

本节两道练习均可在普通 CPU 环境直接运行，题目起始骨架在 [code/exercises.py](code/exercises.py)，验收脚本与测试在 [code/test_answers.py](code/test_answers.py) 与 [code/run_answers.py](code/run_answers.py)，使用说明见 [code/README.md](code/README.md)。请先只看题目契约完成 `code/exercises.py`，再展开对照答案。

### 练习一：实现多粒度仿射／对称量化器并与 PyTorch 原生算子逐比特对齐

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `compute_qparams`、`quantize_tensor`、`dequantize_tensor`、`fake_quantize_tensor` 与 `effective_bits_per_weight`。
- **输入与契约**：
  - 支持 `bits` $\in [2, 16]$、`symmetric`（含 `restricted_symmetric=True/False` 区分 `[-127, 127]` 与 `[-128, 127]`）、`include_zero`（默认强制包含实数 `0.0`）以及 `eps` 下界保护；
  - 支持 `per_tensor`、`per_channel`（沿任意合法 `axis`，支持负索引）与 `per_group`（沿 `axis` 按 `group_size` 连续切组，不可整除时抛出 `ValueError`）；
  - 量化取整与 PyTorch CPU 内核一致：在 `float32` 下先算 `inv_scale = 1.0 / scale`，再用偶舍入 `torch.round(x * inv_scale) + zero_point` 并截断至 `[quant_min, quant_max]`，返回 `torch.int64`；
  - `effective_bits_per_weight` 返回精确元数据位宽、总有效位宽与相对 FP16 压缩比。
- **边界与验收条件**：
  - 正确拒绝空张量、含 `NaN`/`Inf` 张量、非法 `bits`、不可整除的 `group_size`、非整型 `q` 传入 `dequantize_tensor`；
  - 全零张量不出现 `NaN`，且严格输出全零；
  - 与 `MinMaxObserver` + `torch.fake_quantize_per_tensor_affine` 及 `PerChannelMinMaxObserver` + `torch.fake_quantize_per_channel_affine` 逐元素完全相等（`torch.equal == True`）。

<details>
<summary>详解与参考答案</summary>

完整参考实现归档于 [code/answers.py](code/answers.py)（`compute_qparams`、`quantize_tensor`、`dequantize_tensor`、`fake_quantize_tensor`、`effective_bits_per_weight`）。

**关键思路与容易踩的坑**：
1. **`per_group` 形状广播**：沿标准化后的 `norm_axis` 把维度 `D` 拆成 `(D // group_size, group_size)`，在 `dim=norm_axis + 1` 上用 `torch.aminmax` 得到形状为 `(*shape[:norm_axis], D // group_size, *shape[norm_axis + 1:])` 的 `scale`／`zero_point`；量化／反量化时用 `repeat_interleave(group_size, dim=norm_axis)` 还原回原张量形状，避免手写错位的 `view` 广播。
2. **与 PyTorch 原生算子逐比特对齐的两个细节**：
   - 对称步长公式须写成 `max_abs / (float(quant_max - quant_min) / 2.0)`，这样 `restricted_symmetric=False` 自动给出 `127.5` 分母、对齐 PyTorch 默认 `qint8` observer，`restricted_symmetric=True` 则给出 `127.0`；
   - 量化内核必须使用 `x * (1.0 / scale)` 而非 `x / scale`，并且使用 `torch.round`（偶舍入）匹配 C++ `std::nearbyint`。
3. **常见错误**：忘记把全正张量的 `min_val` 压到 `<= 0`（导致 `0.0` 无法精确表示）；忘记对全零张量的 `scale` 取 `max(scale, eps)` 导致 `0 / 0 = NaN`；把 `bool` 当作 `int` 通过 `isinstance(val, int)` 检查（Python 中 `bool` 是 `int` 子类，必须显式排掉）。

**运行命令与实测结果**（在 `wiki/08-quantization/01-quantization-basics-scale-zeropoint/` 目录下执行）：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```
- 实测 18 项单元测试在普通模式与 `-O` 优化模式下全部通过（退出码 `0`），详见 [unittest.txt](evidence/runs/unittest.txt) 与 [unittest-optimized.txt](evidence/runs/unittest-optimized.txt)；`ruff format --check`、`ruff check` 与 `mypy --strict` 均退出 `0`（详见 [ruff.txt](evidence/runs/ruff.txt) 与 [mypy.txt](evidence/runs/mypy.txt)）；
- 与 PyTorch 原生 `fake_quantize_per_tensor_affine` 及 `fake_quantize_per_channel_affine` 对比最大绝对误差均为 **`0.0`**（`torch.equal == True`），完整 JSON 见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)。

</details>

### 练习二：截断范围误差分解校准与纯整型矩阵乘交叉项验证

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `evaluate_clipping_range`、`calibrate_clipping_range` 与 `integer_domain_matmul`。
- **输入与契约**：
  - `evaluate_clipping_range` 对任意合法候选区间 $[\alpha, \beta]$（$\alpha \le \beta$）计算 `QuantizationErrorReport`，满足精确可加恒等式 `total_mse == rounding_mse + clipping_mse`（按未截断取整坐标是否在 `[quant_min, quant_max]` 内严格划分），同时报告 `in_range_rounding_mse`、`clipped_fraction` 与理论值 `step_size**2 / 12`；
  - `calibrate_clipping_range` 支持 `minmax`、`percentile`（对称模式按 `|x|` 的 `percentile` 分位，非对称模式两侧对称裁尾）与 `mse_grid`（沿缩放比例网格搜索最小 `total_mse`）；
  - `integer_domain_matmul` 接收 2D 整型矩阵 `q_x (M, K)`（`per_tensor`）与 `q_w (N, K)`（`per_tensor` 或 `per_channel` 且 `axis=0`），完全在 `int64` 累加域内按 Jacob Eq. 7–9／Nagel Eq. 13 显式拆出 `raw_int_dot`、`weight_sum_term`、`activation_sum_term` 与 `constant_term` 四项后再乘以 $s_x s_w$，返回 `IntegerMatmulReport` 并标注 `has_data_dependent_cross_term`。
- **边界与验收条件**：
  - 拒绝内维不匹配、权重为 `per_group` 或沿输入通道 `axis=1` 量化（不可提到内积求和号外）的矩阵乘输入；
  - 复现 100 元素手算 U 型曲线（`0.0099 → 0.0049 → 0.011025`）以及 4096 元素离群分布上 `mse_grid` 优于 `minmax` 和过截断 `percentile`；
  - `integer_domain_matmul` 输出与浮点反量化参考乘积 `dequant(q_x) @ dequant(q_w).T` 误差在 float32 舍入精度内（`< 1e-4`），且当 `W` 采用对称量化（`z_w == 0`）时 `activation_sum_term` 与 `constant_term` 严格全零、`has_data_dependent_cross_term == False`。

<details>
<summary>详解与参考答案</summary>

完整参考实现归档于 [code/answers.py](code/answers.py)（`evaluate_clipping_range`、`calibrate_clipping_range`、`integer_domain_matmul`）。

**核心推导与实现要点**：
1. **精确误差分解的关键**：不要用连续坐标 `alpha <= x <= beta` 去切分舍入与截断，因为一个略超 `beta` 但仍在 `beta + 0.5 * scale` 内的元素（如果 `beta` 恰好对齐网格点）本来就应该取整到 `quant_max`，或者在非对称舍入 `zero_point` 后网格端点 `(quant_max - zp) * scale` 会略偏离原始 `beta`。以 `in_range_mask = (q_unclipped >= quant_min) & (q_unclipped <= quant_max)` 切分，不仅使 `total_mse == rounding_mse + clipping_mse` 在 float64 累加下精确成立（误差 `< 1e-12`），而且与 PyTorch C++ `QuantizedOpKernels.cpp:2687` 的 STE 截断掩码完全同源。
2. **纯整型矩阵乘的四项展开**：
   ```python
   raw_int_dot = qx_i64 @ qw_i64.T          # (M, N)
   w_row_sum = qw_i64.sum(dim=1).reshape(1, -1)  # (1, N) 离线静态
   x_row_sum = qx_i64.sum(dim=1).reshape(-1, 1)  # (M, 1) 在线动态
   weight_sum_term = -zx * w_row_sum
   activation_sum_term = -x_row_sum * zw
   constant_term = k_dim * zx * zw
   output_float = (raw_int_dot + weight_sum_term + activation_sum_term + constant_term).to(torch.float32) * (sx * sw)
   ```
   这里使用 `int64` 防止大内维演示溢出；真实硬件 W8A8 通常用 `int32` 累加器（对 8-bit 有符号乘积最大单步 $128^2 = 16384$，`int32` 可无溢出累加超过 $1.3 \times 10^5$ 项）。
3. **常见错误**：
   - 对非对称 `mse_grid` 搜索直接把 `alpha` 和 `beta` 同时乘以 `ratio` 却忘了当 `include_zero=False` 且区间全正时 `0` 不在区间内（锚点应取区间中点，仅当 `include_zero=True` 时锚点为 `0.0`）；
   - 把 `per_channel` 权重放在 `axis=1`（输入通道维）还试图在求和外乘 `sw`——数学上 $s_{w,k}$ 落在 $\sum_k$ 内部，无法提公因式，因此代码必须显式拒绝 `axis != 0`。

**CPU 实测结果摘要**（见 [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
- 4096 元素中等离群 INT4：`minmax` 总 MSE `0.029022` $\to$ `percentile 99.5%` `0.010694` $\to$ `mse_grid` **`0.009376`**（相对 `minmax` 降低 **`3.10×`**）；
- 4096 元素极端离群 INT4：`minmax` `0.060796`，`percentile 99.5%` 过截断升至 `0.063090`，`mse_grid` 压至 **`0.047090`**；
- 纯整型矩阵乘对照浮点反量化参考：`asym × asym (per_tensor)` 最大绝对误差 `1.91e-6`（`has_data_dependent_cross_term=True`，`activation_sum_term` 最大幅值 `346049`）；`asym × sym (per_channel axis=0)` 最大绝对误差 `1.91e-6`（`has_data_dependent_cross_term=False`，`activation_sum_term` 与 `constant_term` 严格为 `0`）。
- **需额外 GPU 验证的部分**：本练习在 CPU 上验证数学等价性与数值误差，不测量 INT8 Tensor Core（`dp4a`／`mma.sync`）或 W4A16 融合反量化内核的真实延迟与吞吐。

</details>

## 7. 面试官继续追问

| 层次 | 面试官追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么量化必须要求实数 `0.0` 能被整数零点 $z$ 精确表示？如果激活全部是正数（如 `[1.0, 4.0]`）会发生什么？ | 卷积 zero-padding 与 ReLU 稀疏激活大量依赖精确 `0.0`；若 `0.0` 不在可表示网格内，每次 padding 都会引入系统性偏移误差（Jacob 2018 §2.1）。PyTorch 的 `_calculate_qparams` 会显式做 `min(min_val, 0)` 和 `max(max_val, 0)`，把 `[1.0, 4.0]` 扩成 `[0.0, 4.0]`，代价是浪费 `[0, 1)` 这段网格区间以换取零值零误差。 |
| **实现分析** | 为什么自己手写的 INT8 对称量化和 PyTorch `MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)` 在最大值附近偶尔差 1 个格？ | 两个一手源码原因：① PyTorch 默认 `qint8` 范围是 `[-128, 127]`，而 `observer.py:386` 的分母是 `(quant_max - quant_min) / 2 = 127.5` 而非 `127.0`，正端最大值 `x/s = 127.5` 经偶舍入变 `128` 再被 clamp 回 `127`；② PyTorch C++ 内核（`QuantizedOpKernels.cpp`、`AffineQuantizerBase.cpp`）用 `std::nearbyint(x * (1.0f / sc))`（round-half-to-even + 乘倒数），而不是 `std::round(x / sc)`。 |
| **方案选择** | W8A8 推理为什么常见“权重对称 per-channel ＋ 激活非对称 per-tensor／per-token”，而几乎不给权重做非对称、也不给激活做 per-input-channel？ | 从矩阵乘展开式看：权重非对称（$z_w \neq 0$）会引入数据相关交叉项 $-z_w \sum_k q_{x,ik}$，每个在线 batch 都要额外算激活行和；而权重对称（$z_w = 0$）直接消去该项，只剩激活非对称带来的静态权重和项 $-z_x \sum_k q_{w,jk}$ 可离线折叠进 bias。粒度上，权重 per-output-channel 和激活 per-token 的 scale 都能提到 $\sum_k$ 之外，而激活 per-input-channel 的 scale 落在求和号内部，无法直接用标准整型 GEMM 累加。 |
| **排障验证** | INT4 离线校准后某层输出 MSE 不降反升，或者用 Percentile 99.5% 反而比 Min-Max 精度更差，怎么定位？ | 第一步按界内／界外掩码把总 MSE 拆成 `rounding_mse` 与 `clipping_mse`：若 `clipping_mse` 占主导（如极端离群值被 99.5% 分位数一刀切死），说明**过截断**，应改用 `mse_grid` 校准、缩小 `group_size` 或对异常通道做变换；若 `rounding_mse` 占主导且远偏离 $\Delta^2 / 12$，说明极少数大离群值把步长 $\Delta$ 撑到远大于主体标准差 $\sigma$，大量权重／激活塌缩到零刻度，需要检查 per-channel／per-group 粒度或转向 `08.02` 的激活离群值平滑与旋转。 |

## 8. 适用范围与延伸

### 简化假设、常见误区与未验证边界

- **本文范围**：聚焦**均匀整型量化（INT8／INT4）**的数学表示、误差分解、粒度与元数据核算、PyTorch 源码路径及 CPU 数值验证。非均匀浮点低比特格式（FP8 E4M3／E5M2）将在 `08.04` 展开。
- **常见误区提醒**：
  1. “INT4 就是正好 4 bit、显存严格省 $4\times$”——忽略了分组 scale／zero-point 的元数据开销（`g=128` 对称有效位宽为 `4.125 bit`，压缩比 `3.88×`；`g=32` 为 `4.50 bit`，压缩比 `3.56×`）。
  2. “$\Delta^2 / 12$ 对任意低比特张量都成立”——仅在无截断且 $\Delta \ll \sigma$ 的光滑高率条件下近似成立；有极端离群值或高度稀疏时实测误差会大幅偏离。
  3. “张量级 MSE 最小就一定等于大模型下游困惑度（PPL）最优”——权重／激活的逐元素 MSE 对所有通道一视同仁，忽略了激活幅值对输出误差的加权放大作用（这正是 `08.03` GPTQ／AWQ 进一步引入 Hessian 与激活感知缩放的原因）。
- **未验证部分**：未在 GPU 上测量真实 INT8 Tensor Core 或 W4A16 融合内核的延迟与带宽利用率，也未在完整 LLM 权重上运行端到端 PPL／下游基准；相关算子融合与硬件拐点留待 `08.05` 实测。

### 下一步问题

本节已经发现一个绕不开的硬墙：如果某层**激活**里极少数输入通道长期存在几十倍于常规通道的离群值，既不能对激活直接做 per-input-channel 量化（scale 落进 GEMM 求和号内），做 per-tensor／per-token 量化又会被离群通道把步长撑爆。下一节 [08.02 激活离群值、SmoothQuant 与旋转变换](../02-activation-outliers-smoothquant-rotation/README.md) 将沿着这里的数学结构，讲清如何用通道缩放迁移与正交旋转拆掉这堵墙。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
