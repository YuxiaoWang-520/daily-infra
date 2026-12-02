---
title: "W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "03"
article_id: "08.03"
topics: [quantization, w4a16, gptq, awq, weight-only, roof-line, calibration]
prerequisites: ["02.01", "04.01", "08.01"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.03` ｜ 发布日期：`2026-12-02`
> 上一节：[激活离群值、SmoothQuant 与旋转变换](../02-activation-outliers-smoothquant-rotation/README.md) ｜ 下一节：[FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：W4A16 仅权重量化不提升矩阵乘的峰值算力，它只把权重 HBM 搬运量从每参数 `2.0 B` 压低到 `group_size=128` 下的约 `0.52 B`（约 `3.85×` 压缩），因此**仅在算术强度低于硬件拐点的小 batch Decode（显存带宽受限区）显著提速**；当总 token 数越过拐点进入大 batch Decode 或 Prefill（算力受限区）时，反量化开销甚至可能令其慢于 FP16。在压低 INT4 误差的路径上，**GPTQ 通过校准激活的二阶 Hessian 逆矩阵动态修改未量化权重以抵消前序舍入残差**，而 **AWQ 不重构权重值，仅通过激活感知的逐通道等价缩放（$W \operatorname{diag}(s)$、$\operatorname{diag}(s)^{-1} X$）缩小约 1% 显著通道的相对量化步长**，从而规避二阶过拟合与 `g_idx` 查表代价。读完本节，你将能算出任意线性层的 W4A16 Roofline 拐点、手推并实现精确 GPTQ 与 AWQ，并能对照 vLLM 源码做出模型与内核选型。

---

## 1. 从一个真实场景开始

假设你在生产环境部署一个 70B 参数级别的自回归语言模型：

- FP16 权重单是模型参数就占约 `140 GB` 显存，单张 80 GB 显存的 GPU 放不下；即使切分到多卡，在低并发在线服务（例如同时解码 $B = 1 \sim 32$ 条请求）时，每生成一个 token 都要把整套权重从 HBM 完整读一遍，GPU 的 Tensor Core 大部分时间都在等显存数据，单 token 生成延迟（ITL）居高不下。
- 团队尝试把所有线性层权重压缩为 **W4A16（Weight 4-bit、Activation 16-bit）**：显存瞬间降到原来的约四分之一，单卡就能装下小模型、两卡就能装下 70B 模型，低并发 Decode 延迟也明显下降。
- 然而上线灰度很快暴露出两个反直觉现象：
  1. **性能反噬**：一到高峰期大并发合批（或者长 Prompt 的 Prefill 阶段），吞吐非但没有继续保持 3× 以上加速，部分算子甚至比原版 FP16 还慢。
  2. **精度崩塌**：如果直接对每组权重做朴素的**就近舍入（RTN，Round-To-Nearest）**量化到 INT4，模型困惑度明显飙升，长文本逻辑和代码生成质量掉崖；改用 GPTQ 与 AWQ 后精度稳住了，但同样标着“W4A16 g128”，带 `desc_act=True` 的旧 GPTQ 权重却在最新版 vLLM 加载时直接报错，而 AWQ 权重却能直接跑进 Marlin 融合算子。

本节围绕唯一主问题展开：**W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？**

---

## 2. 先补齐必要基础：W4A16 为什么只在小 batch Decode 提速？

开始前建议先熟悉三节前置基础：[02.01 算术强度与 Roofline 瓶颈判断](../../02-gpu-and-kernels/01-roofline-basics/README.md)、[04.01 Prefill／Decode 与 KV Cache 复用](../../04-inference-serving/01-prefill-decode-kv-cache/README.md) 与 [08.01 量化基础、粒度与误差](../01-quantization-basics-scale-zeropoint/README.md)。下面先把首次出现的“仅权重量化”与“有效每参数字节数”落到具体数字上。

### 2.1 什么是 W4A16（仅权重量化）？

在标准线性层 $Y = X W^\top$ 中，输入激活 $X \in \mathbb{R}^{M \times K}$ 保持 FP16 或 BF16（`A16`，每元素 2 字节），而权重 $W \in \mathbb{R}^{N \times K}$ 在显存（HBM）中以 4-bit 整数打包存储（`W4`，每 8 个 4-bit 权重打包进 1 个 `int32`）。

运行时，GPU 线程把打包后的 `int32` 从 HBM 读入片上寄存器或 Shared Memory，利用该分组保存的 FP16 `scale`（及可选的 4-bit `zero_point`）**在线反量化（on-the-fly dequantization）回 FP16／BF16**，再送入 **FP16／BF16 Tensor Core** 完成矩阵乘累加。

> **初学者常见误区澄清 #1**：“权重位宽从 16 bit 降到 4 bit，难道计算速度不是也变快 4 倍吗？”
>
> **不是。** W4A16 的矩阵乘依然跑在 FP16／BF16 Tensor Core 上，峰值计算能力 $P_{\text{fp16}}$ 一点也没有变高；相反，把 4-bit 整数解包、移位、转浮点再乘 `scale` 还会消耗额外的整数／浮点指令周期（记作相对算力开销 $\eta \ge 0$）。W4A16 唯一缩减的是**权重从 HBM 到计算单元的数据搬运字节数**。

### 2.2 精确数清有效字节数 $b_W$ 与算术强度 $I(M)$

在分组量化（per-group quantization，分组大小为 $g$，工业界常用 $g = 128$）下，沿输入维 $K$ 每 $g$ 个权重共享 1 个 FP16 `scale`（2 字节），非对称量化还会额外存 1 个 4-bit `zero_point`（0.5 字节）。因此平均每个权重参数在 HBM 中实际占用的有效字节数 $b_W$ 为：

$$b_W = \frac{b}{8} + \frac{s_{\text{bytes}} + z_{\text{bytes}}}{g}$$

代入常见配置（可由 [answers.py](code/answers.py) 与 [results.json](evidence/runs/cpu/results.json) 复算）：

| 存储格式 | 权重本体 | 每组元数据（`group_size`） | 有效字节 $b_W$（B/param） | 有效位宽（bit/param） | 相对 FP16 权重压缩比 |
| --- | --- | --- | --- | --- | --- |
| FP16 基线 | 2.0 B | 无 | `2.000000` | `16.0000` | `1.00×` |
| W4A16 对称 g128（如 vLLM GPTQ Marlin） | 0.5 B | 2 B scale，无运行时 `zp` | `0.515625` | `4.1250` | `3.88×` |
| W4A16 非对称 g128（如 AWQ） | 0.5 B | 2 B scale + 0.5 B `qzeros` | `0.519531` | `4.15625` | `3.85×` |
| W4A16 非对称 g32 | 0.5 B | 2 B scale + 0.5 B `qzeros` | `0.578125` | `4.6250` | `3.46×` |

现在把一个形状为 $K = 4096, N = 4096$ 的线性层放进 [02.01](../../02-gpu-and-kernels/01-roofline-basics/README.md) 的理想 Roofline 账本。一次批量处理 $M$ 个 token（Decode 阶段 $M$ 等于当前 batch 内并发请求数；Prefill 阶段 $M = \text{batch} \times \text{seq\_len}$）：

- 浮点计算量：$F(M) = 2 M K N$（一次乘加计 2 FLOPs）。
- 理想 HBM 读写量（读一次 FP16 激活 $2 M K$、读一次权重及元数据 $b_W K N$、写一次 FP16 输出 $2 M N$）：
  $$Q(M) = b_W K N + 2 M (K + N)$$
- 算术强度（FLOP/byte）：
  $$I(M) = \frac{F(M)}{Q(M)} = \frac{2 M K N}{b_W K N + 2 M (K + N)} \xrightarrow{M \ll K, N} \frac{2 M}{b_W}$$

设机器 FP16 峰值算力为 $P_{\text{fp16}}$、HBM 带宽为 $B_{\text{hbm}}$，硬件拐点（ridge point）为 $R_{\text{fp16}} = P_{\text{fp16}} / B_{\text{hbm}}$；若 W4A16 反量化带来比例为 $\eta \ge 0$ 的有效算力折损，则其有效计算屋顶为 $P_{\text{w4,eff}} = P_{\text{fp16}} / (1 + \eta)$，对应有效拐点 $R_{\text{w4}} = R_{\text{fp16}} / (1 + \eta)$。令 $I(M^*) = R$，可精确解出跨入算力受限区的临界 token 数：

$$M^* = \frac{R \cdot b_W}{2 \left[ 1 - R \left( \frac{1}{K} + \frac{1}{N} \right) \right]}$$

### 2.3 三段加速区间：为什么总有一个反转点 $M_{\text{cross}}$？

下面用一组**纯理想 Roofline 解析估算**（非真实 GPU 实测，十进制单位 `1 TFLOP/s = 10^12 FLOP/s`、`1 GB/s = 10^9 B/s`，完整数据见 [results.json](evidence/runs/cpu/results.json)）观察 $K = N = 4096$、W4A16 非对称 g128（$b_W = 0.519531\text{ B}$）随 $M$ 增长的三段变化。参考情景 A 设定教学机器 $P_{\text{fp16}} = 300\text{ TFLOP/s}$、$B_{\text{hbm}} = 2000\text{ GB/s}$（$R_{\text{fp16}} = 150\text{ FLOP/byte}$），反量化开销 $\eta = 15\%$：

- FP16 拐点：$M^*_{\text{fp16}} \approx 161.85\text{ tokens}$
- W4A16 拐点：$M^*_{\text{w4a16}} \approx 36.19\text{ tokens}$（$\eta = 0$ 时为 `42.04`）
- 性能反转点（令 W4A16 计算时间等于 FP16 访存时间，即 $I_{\text{fp16}}(M_{\text{cross}}) = R_{\text{fp16}} / (1 + \eta)$）：$M_{\text{cross}} \approx 139.31\text{ tokens}$

| Batch tokens $M$ | FP16 强度（FLOP/B） | W4A16 强度（FLOP/B） | FP16 受限区 | W4A16 受限区 | 理论加速比（$\eta = 0$） | 理论加速比（$\eta = 15\%$） |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | `1.00` | `3.84` | 带宽受限 | 带宽受限 | `3.84×` | `3.84×` |
| `16` | `15.88` | `59.80` | 带宽受限 | 带宽受限 | `3.77×` | `3.77×` |
| `32` | `31.51` | `116.20` | 带宽受限 | 带宽受限 | `3.69×` | `3.69×` |
| `64` | `62.06` | `219.92` | 带宽受限 | **算力受限** | `2.42×` | `2.10×` |
| `128` | `120.47` | `397.19` | 带宽受限 | **算力受限** | `1.25×` | `1.08×` |
| `160` | `148.41` | `473.53` | 带宽受限 | **算力受限** | `1.01×` | **`0.88×`（变慢）** |
| `256` | `227.56` | `665.34` | **算力受限** | **算力受限** | `1.00×` | **`0.87×`（变慢）** |
| `1024` | `682.67` | `1347.78` | **算力受限** | **算力受限** | `1.00×` | **`0.87×`（变慢）** |

规律一目了然：
1. **区间一（$M \le M^*_{\text{w4a16}}$，小 batch Decode）**：FP16 和 W4A16 都在带宽斜坡上，加速比近似等于权重字节压缩比 $2.0 / b_W \approx 3.8\times$。
2. **区间二（$M^*_{\text{w4a16}} < M < M^*_{\text{fp16}}$，过渡区）**：W4A16 因为算术强度已提前抬高近 4 倍，**率先撞上 FP16 Tensor Core 算力屋顶**，而 FP16 仍在吃带宽红利，加速比随 $M$ 线性下滑；只要存在反量化计算开销 $\eta > 0$，反转点 $M_{\text{cross}}$ 会**早于** $M^*_{\text{fp16}}$ 出现。
3. **区间三（$M \ge M^*_{\text{fp16}}$，大 batch Decode／Prefill）**：两者均被同一块 FP16 Tensor Core 算力屋顶锁死，理想加速比最高 `1.0×`，计入反量化开销后固定跌至 $\frac{1}{1+\eta} < 1$。

如果把机器参数换算到更高算力带宽比的情景 B（$P_{\text{fp16}} = 989\text{ TFLOP/s}$、$B_{\text{hbm}} = 3350\text{ GB/s}$、$R_{\text{fp16}} \approx 295.2\text{ FLOP/byte}$，$\eta = 25\%$），同一 `4096 × 4096` 层的解析结果为：$M^*_{\text{w4a16}} \approx 69.35$、$M^*_{\text{fp16}} \approx 344.95$、**反转点 $M_{\text{cross}} \approx 266.97\text{ tokens}$**（$M=256$ 时仅剩 `1.04×`，$M=512$ 跌至 `0.80×`）。第 4.3 节我们将在 vLLM 源码中亲眼看到一个恰好落在 `256` token 处的启发式切换阈值。

---

## 3. 用具体 4×4 例子走一遍：为什么 RTN 会崩，GPTQ 与 AWQ 各自怎么做？

先用一幅总览图把 Roofline 加速区间与 GPTQ／AWQ 两条误差压低路线串起来（[图源](figures/gptq-vs-awq.mmd)）：

```mermaid
flowchart TB
    subgraph R["阶段一：W4A16 仅权重量化何时提速（Roofline 视角）"]
        direction LR
        IN["线性层 GEMM Y = X W^T｜有效每参数字节 b_W：FP16 2.0 B vs W4A16 g128 约 0.52 B"]
        DEC["小 batch Decode（M 小）｜I 约 2M / b_W 位于拐点左侧｜显存带宽受限，理论加速逼近 3.8x"]
        PRE["大 batch Decode 或 Prefill（M 大）｜I 越过拐点 P / B 进入算力屋顶｜仍用 FP16 计算并叠加反量化开销，加速回落"]
        IN --> DEC
        IN --> PRE
    end

    subgraph CMP["阶段二：降低 W4A16 误差的两条本质不同路线"]
        direction LR
        subgraph G["GPTQ：二阶 Hessian 误差补偿（动态修改未量化权重）"]
            G1["计算校准 Hessian：H = 2 X X^T + lambda I"]
            G2["Cholesky 预分解求逆：U = Cholesky(H^-1)^T"]
            G3["逐列量化与延迟分块更新：以 delta_F 抵消当前列舍入误差"]
            G4["精度与内核权衡：desc_act=True 需 g_idx；vLLM 当前拒绝动态 desc_act，须用 static_groups 或 desc_act=False"]
            G1 --> G2 --> G3 --> G4
        end

        subgraph A["AWQ：激活感知等价缩放（放缩显著通道尺度）"]
            A1["统计每通道平均激活幅值 s_X = mean(|X|) 定位约 1% 显著通道"]
            A2["一维网格搜索 alpha in [0, 1]：s = s_X^alpha 最小化层输出 MSE"]
            A3["等价缩放后均匀量化：W diag(s) 与 diag(s)^-1 X，误差按 Delta' / (Delta * s) 缩小"]
            A4["离线吸收 s^-1 至前层 Norm 或线性层｜无 g_idx 查表，天然连续分块适配 Marlin"]
            A1 --> A2 --> A3 --> A4
        end
    end

    R --> CMP
```

现在用一个能手算核对的 `4 × 4` 权重矩阵 $W$ 和 `4 × 64` 校准激活 $X_{\text{cal}}$（代码见 [answers.py](code/answers.py) 的 `build_toy_4x4_problem`，完整运行记录见 [results.json](evidence/runs/cpu/results.json)）走完整个过程。

### 3.1 构造的 4×4 问题：为什么“权重不大，输出误差却极大”？

矩阵 $W \in \mathbb{R}^{4 \times 4}$ 为：

$$W = \begin{bmatrix} 0.62 & -0.58 & 0.44 & 0.27 \\ -0.49 & 0.71 & -0.35 & -0.31 \\ 0.53 & 0.38 & -0.64 & 0.24 \\ -0.66 & -0.42 & 0.51 & -0.29 \end{bmatrix}$$

校准激活 $X_{\text{cal}} \in \mathbb{R}^{4 \times 64}$ 同时具备真实 LLM 隐藏层的两个典型特征：
1. **显著激活离群通道**：第 3 列（最后一个输入通道）的激活幅值比前 3 列大一个数量级，各通道平均绝对激活为 $s_X = [0.647, 0.691, 0.752, \mathbf{7.923}]$，经验 Hessian $H = \frac{2}{N} X_{\text{cal}} X_{\text{cal}}^\top$ 的对角元为 $\operatorname{diag}(H) = [1.355, 1.548, 1.702, \mathbf{191.931}]$；而第 3 列自身的权重绝对值仅 `0.24–0.31`，甚至比前 3 列还小！
2. **通道相关性**：第 2 列与第 3 列存在强正相关（$X_2 = 0.92 z_3 + 0.20 z_2$，$X_3 = 10.0 z_3$，因而 $H_{3, 2} = +17.560$）。

先看 **朴素 RTN 对称 INT4（`group_size = 4`）** 在第 2 行 `[0.53, 0.38, -0.64, 0.24]` 上发生了什么：
- 该行最大绝对值为 `0.64`，对称 INT4（$q \in [-8, 7]$）步长为 $\Delta = 0.64 / 7 = 0.091429$。
- 第 3 列权重 $w_{2,3} = 0.24$ 除以步长得到 `2.625`，四舍五入至整数 `3`，反量化为 $q_{2,3} = 3 \times 0.091429 = 0.274286$，权重舍入误差为 $e_{2,3} = w_{2,3} - q_{2,3} = -0.034286$。
- 单独看 `-0.0343` 似乎微不足道，但在做矩阵乘 $W X_{\text{cal}}$ 时，它要乘上幅值约 `7.92`（标准差约 `10`）的激活 $X_3$！仅这一列就把整层输出 MSE 拉高到 **`0.031694`**。

### 3.2 GPTQ 的解法：先量化“贵”的列，再用相关列把误差补回来

GPTQ 盯着的是最终输出误差 $\| W X - \hat{W} X \|_F^2$，而不是权重自身误差 $\| W - \hat{W} \|_F^2$。

1. **如果不开启 `desc_act`（按原始顺序 `0 → 1 → 2 → 3` 量化）**：
   - 第 3 列排在最后。等轮到量化第 3 列时，它右侧已经**没有任何尚未量化的列**可以调整来抵消它的误差！在本例 4×4 矩阵上，前 3 列微小的残差传递未能令其他列跨过取整边界，导致 `GPTQ (desc_act=False)` 的输出 MSE 停在 `0.031694`，与 RTN 毫无差别。
2. **开启 `desc_act=True`（按 $\operatorname{diag}(H)$ 降序 `3 → 2 → 1 → 0` 量化）**：
   - 加入 1% 对角阻尼 $\lambda = 0.01 \times \operatorname{mean}(\operatorname{diag}(H)) = 0.491339$，对 $H_{\text{damped}}^{-1}$ 做 Cholesky 分解得到上三角矩阵 $U$，首行更新比例为 $U_{0, :} / U_{0, 0} = [1.0,\ \mathbf{-7.9376},\ 0.1563,\ 0.6729]$。
   - **关键一步发生在第 2 行**：第 3 列先被量化，$w_{2,3} = 0.24 \to q_{2,3} = 0.274286$，误差 $e_{2,3} = -0.034286$（输出多算了 $+0.0343 X_3$）。因为 $X_2$ 与 $X_3$ 正相关，GPTQ 立刻算出对尚未量化的第 2 列的补偿更新量：
     $$\delta_{2,2} = -e_{2,3} \cdot \frac{U_{0,1}}{U_{0,0}} = -(-0.034286) \times (-7.9376) = -0.272148$$
     于是第 2 列权重从 `-0.64` 被人为压低到 `-0.912148`，经对称 INT4 下界 `q_min = -8` 截断后落到 `-8 × 0.091429 = -0.731429`（比 RTN 低了整整 1 个量化格！）。
   - 同理在第 1 行，$w_{1,3} = -0.31 \to -0.304286$（$e_{1,3} = -0.005714$）把第 2 列从 `-0.35` 推到 `-0.395358`，取整落到 `-4 × 0.101429 = -0.405714`（同样低了 1 个量化格）。
   - **效果**：仅仅靠第 2 列上这两处 `-1` 格的反向补偿，整层校准输出 MSE 就从 `0.031694` 降到 **`0.017349`（下降 45.3%）**！
3. **如果再把 `group_size` 缩小到 `2`**：
   - `desc_act=True` 且 `static_groups=False`（动态分组）会先把排在前面的原列 `[3, 2]` 划为第 0 组、原列 `[1, 0]` 划为第 1 组，还原回原始列序后组索引表为 `g_idx = [1, 1, 0, 0]`（**不再连续递增**，大矩阵下会彻底打乱原连续分块），MSE 为 `0.025100`。
   - 改用 `static_groups=True`（先在原连续分块 `[0, 1]` 和 `[2, 3]` 上固定 scale，再按 `[3, 2, 1, 0]` 顺序做误差补偿），`g_idx` 保持连续的 `[0, 0, 1, 1]`，MSE 为 `0.025353`——几乎无损却消除了运行时 `g_idx` 查表。

### 3.3 AWQ 的解法：不改权重语义，只把显著通道放大再量化

AWQ 换了完全不同的思路：**既然第 3 列权重不大（`0.24`），只是因为和 `-0.64` 共用同一个大步长 `0.091429` 才被粗糙地四舍五入，那我先给第 3 列乘上一个系数 $s_3 > 1$、同时给对应激活 $X_3$ 除以 $s_3$，不就把第 3 列在量化网格上的分辨率提高了 $s_3$ 倍吗？**

在同一个 4×4 例子上运行 AWQ 20 步网格搜索（$\alpha \in [0, 1]$，对称 INT4 `group_size = 4`）：
- 搜索挑出最优 $\alpha^* = 0.35$，归一化后相对组中位数的通道缩放倍数为 $s_{\text{rel}} = [0.9629,\ 0.9853,\ 1.0147,\ \mathbf{2.3140}]$。
- **盯着第 2 行算一遍**：
  - 缩放后的权重为 $w_2 \odot s_{\text{rel}} = [0.5103,\ 0.3744,\ -0.6494,\ \mathbf{0.5554}]$。
  - **奇迹就在这里**：第 3 列被放大了 `2.314×`（`0.24 → 0.5554`），但它**仍然没有超过同组最大的 `|-0.6494|`**！因此该组的新量化步长 $\Delta' = 0.6494 / 7 = 0.092777$，相对原步长 `0.091429` 仅仅涨了 `+1.47%`（4 行平均仅涨 `+1.24%`，即 $\Delta' / \Delta = 1.0124$）。
  - 对放大后的 `0.5554` 量化：`0.5554 / 0.092777 = 5.986 → 6`，反量化后再除以 $s_{\text{rel}, 3} = 2.3140$，等效权重为 `6 × 0.092777 / 2.3140 = 0.240566`！
  - 第 3 列的误差从 RTN 的 `-0.034286` 骤降到 **`-0.000566`（缩小 60 倍）**，4×4 整层 MSE 从 `0.031694` 断崖式降到 **`0.002034`（下降 93.6%）**，而且**完全不依赖列顺序**。

### 3.4 关键反例：如果线上激活的相关性变了（OOD 分布偏移）怎么办？

> **初学者常见误区澄清 #2**：“既然 GPTQ 是二阶最优解，是不是只要开了 `desc_act=True`，在任何输入上都一定比 AWQ 更稳？”
>
> **不是。** GPTQ 的补偿更新依赖校准集上的协方差结构 $X X^\top$；而 AWQ 依赖的只是通道幅值恒等变换 $W \operatorname{diag}(s) \cdot \operatorname{diag}(s)^{-1} X \equiv W X$。

把刚才 4×4 量化好的权重原封不动拿去测一组**分布外测试输入 $X_{\text{ood}}$**（第 3 列依然是 10× 显著通道，但第 2 列与第 3 列的相关性由正变负），以及再测一个更大的 `32 × 128` 相关合成层（`group_size = 32`，含 2 个 12× 显著通道与 8 通道相关块，全表均来自 [results.json](evidence/runs/cpu/results.json)）：

| 实验与方法（对称 INT4） | 4×4 校准分布 MSE | 4×4 OOD 相关性翻转 MSE | 32×128 同分布相关层 MSE | 运行时 `g_idx` |
| --- | --- | --- | --- | --- |
| 朴素 RTN INT4 | `0.031694` | `0.039910` | `0.092683` | 连续 |
| GPTQ（`desc_act=False`） | `0.031694`（`-0.0%`） | `0.039910` | `0.056716`（`-38.8%`） | 连续 |
| GPTQ（`desc_act=True`, 动态） | `0.017349`（`-45.3%`） | **`0.063042`（反增 `+58.0%`）** | `0.020621`（`-77.8%`） | **非连续** |
| GPTQ（`actorder + static_groups`） | `0.017349`（`g=4`；`g=2` 为 `0.025353`） | `0.063042`（`g=4`） | **`0.020200`（`-78.2%`）** | **连续** |
| AWQ（`grid_size=20`） | **`0.002034`（`-93.6%`）** | **`0.002549`（仍降 `-93.6%`）** | `0.036063`（`-61.1%`） | **连续（无 `g_idx`）** |

两张结果放在一起才能看清本质：
- **在同分布、强相关通道上（32×128 列）**：GPTQ 同时利用了激活幅值和跨通道相关性，把 MSE 压低了 `78.2%`，甚至优于 AWQ 的 `61.1%`；
- **一旦测试分布的相关性发生翻转（4×4 OOD 列）**：GPTQ 当初加在第 2 列上的 `-1` 格“补偿”与 $X_3$ 变成**同向叠加**，误差飙到 `0.063042`，反比朴素 RTN 还差 `58%`；而 AWQ 因为恒等变换不依赖跨通道相关性，OOD 误差依然稳稳压低 `93.6%`。

---

## 4. 从原理走到当前代码

### 4.1 GPTQ：从二阶 OBS 到 Cholesky 延迟分块（Frantar 等，ICLR 2023）

在原始论文（`arXiv:2210.17323v2`，Section 3.1—3.4，详见 [论文笔记](evidence/paper-notes.md)）中，单层量化被建模为二次重构问题（Eq. 1）：

$$\arg\min_{\hat{W}} \| W X - \hat{W} X \|_2^2 = \sum_{r=1}^{d_{\text{row}}} (w_r - \hat{w}_r) (X X^\top) (w_r - \hat{w}_r)^\top$$

每一行的目标函数都是关于权重行向量 $w_r$ 的严格二次型，所有行共享同一个 Hessian 矩阵 $H = 2 X X^\top$（加入 1% 对角均值阻尼后为 $H_{\text{damped}} = H + \lambda I$，其中 $\lambda = 0.01 \cdot \frac{1}{d_{\text{col}}} \operatorname{tr}(H)$，确保样本不足或存在死通道时矩阵可逆）。

1. **最优单列补偿（OBQ，§3.2，Eq. 2—3）**：
   设 $F$ 为尚未量化的列集合。将列 $q \in F$ 强行量化为 $\operatorname{quant}(w_q)$（引入约束 $e_q^\top \delta_F = \operatorname{quant}(w_q) - w_q$），用拉格朗日乘子法最小化 $\frac{1}{2} \delta_F^\top H_F \delta_F$，可得最优残差补偿向量：
   $$\delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}} (H_F^{-1})_{:, q}$$
   随后从逆 Hessian 中消去列 $q$（Schur 补更新）：
   $$H_{-q}^{-1} = \left( H_F^{-1} - \frac{1}{[H_F^{-1}]_{qq}} (H_F^{-1})_{:, q} (H_F^{-1})_{q, :} \right)_{-q}$$

2. **为什么 Cholesky 预分解等价于逐步 Schur 补（§3.4，Algorithm 1）？**
   直接按列反复做原地减法既慢又容易因为浮点累积误差破坏正定性。GPTQ 把所有行统一为**相同的固定列序**，并预先计算 $H_{\text{damped}}^{-1}$ 的 Cholesky 分解 $H_{\text{damped}}^{-1} = L L^\top$，取其转置上三角矩阵 $U = L^\top$（满足 $U^\top U = H_{\text{damped}}^{-1}$）。把 $L$ 按首列与剩余分块：
   $$H_{\text{damped}}^{-1} = \begin{bmatrix} L_{00} & 0 \\ \ell & L_{11} \end{bmatrix} \begin{bmatrix} L_{00} & \ell^\top \\ 0 & L_{11}^\top \end{bmatrix} = \begin{bmatrix} L_{00}^2 & L_{00}\ell^\top \\ L_{00}\ell & \ell\ell^\top + L_{11}L_{11}^\top \end{bmatrix}$$
   做一次 Schur 补消去第 0 列后，剩余逆 Hessian 恰好是 $(\ell\ell^\top + L_{11}L_{11}^\top) - \frac{(L_{00}\ell)(L_{00}\ell^\top)}{L_{00}^2} = L_{11}L_{11}^\top = U_{1:,1:}^\top U_{1:,1:}$！且首行更新系数 $\frac{[H^{-1}]_{0, k}}{[H^{-1}]_{0, 0}} = \frac{L_{00} \ell_k}{L_{00}^2} = \frac{U_{0, k}}{U_{0, 0}}$。按归纳法，第 $j$ 步所需的全部更新比例早已静态编码在 $U$ 的第 $j$ 行中！

3. **延迟分块更新（Lazy Batch Updates）与复杂度**：
   为了避免每量化 1 列就读写一次整个大矩阵 $W$，Algorithm 1 每次处理宽为 $B$（默认 $B = 128$）的列块：块内逐列更新当前块，并把归一化误差 $E_{:, j-i} = (W_{:, j} - Q_{:, j}) / U_{j, j}$ 缓存进 $d_{\text{row}} \times B$ 矩阵；块结束时用一次高效 GEMM 批量更新右侧所有未量化列 $W_{:, (i+B):} \leftarrow W_{:, (i+B):} - E \cdot U_{i:(i+B), (i+B):}$。总复杂度为 $O(\max\{d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3\})$，相比 OBQ 的 $O(d_{\text{row}} d_{\text{col}}^3)$ 提速上千倍。

   > **实现边界提示**：若动态分组（`static_groups=False`）的组边界恰好落在延迟块内部且延伸到块右边界 $i_2$ 之外（例如 $g$ 不整除 $B$），拟合新组量化参数前必须先把块内尚未冲刷的更新 $-E_{:, :j-i_1} U_{i_1:j, i_2:j+g}$ 计入视图，否则会偏离精确 OBQ；本篇参考实现 [answers.py](code/answers.py) 已针对该边界做精确处理并通过了与显式 Schur 补的逐元素等价单测。

### 4.2 AWQ：激活感知缩放的误差比推导（Lin 等，MLSys 2024）

原始论文（`arXiv:2306.00978v6`，Section 3.1—3.2，详见 [论文笔记](evidence/paper-notes.md)）从单组均匀量化的误差公式出发（Eq. 1—2）：

$$\operatorname{Err}(Q(w) x) = \Delta \cdot \operatorname{RoundErr}\!\left(\frac{w}{\Delta}\right) \cdot x$$

引入逐通道缩放因子 $s > 1$（等价变换 $w x = (w \cdot s)(s^{-1} \cdot x)$）后，新步长记为 $\Delta'$：

$$\operatorname{Err}\!\left(Q(w \cdot s) \cdot \frac{x}{s}\right) = \Delta' \cdot \operatorname{RoundErr}\!\left(\frac{w \cdot s}{\Delta'}\right) \cdot \frac{x}{s}$$

由于 $\operatorname{RoundErr}(\cdot) \in [-0.5, 0.5]$ 的期望幅值近似不变（约 `0.25`），显著通道的输出误差缩放比为：

$$\frac{\operatorname{Err}\!\left(Q(w \cdot s)(x/s)\right)}{\operatorname{Err}(Q(w) x)} \approx \frac{\Delta'}{\Delta} \cdot \frac{1}{s}$$

这公式清晰揭示了一个**两难权衡**：
- 当只把约 `0.1%–1%` 显著通道乘以适度 $s > 1$ 时，只要放大后的显著权重未显著抬高整组最大值，则 $\Delta' \approx \Delta$，显著通道误差直接乘以 $1/s$；
- 一旦 $s$ 过大导致显著权重反超成为组内最大绝对值，整个组的步长 $\Delta'$ 就会同比例膨胀，反而损害同组其余约 `99%` 非显著通道的精度。

因此 AWQ 把缩放向量参数化为通道平均绝对激活 $s_X = \mathbb{E}[|X|]$ 的单参数幂函数 $s = s_X^\alpha$（Eq. 3—5），只需在 $\alpha \in [0, 1]$ 上做 `grid_size = 20` 的一维网格搜索最小化层输出重构误差：

$$\alpha^* = \arg\min_{\alpha \in [0, 1]} \left\| W X - Q\!\left(W \operatorname{diag}(s_X^\alpha)\right) \operatorname{diag}(s_X^\alpha)^{-1} X \right\|_2^2$$

求解完成后，$s^{-1}$ 可离线吸收进前一层 RMSNorm／LayerNorm 的权重或前一层线性投影的输出权重中，推理期**无需任何额外在线缩放算子，也不改变权重通道顺序**。论文在完整实现中还会紧接着搜索组级权重截断（weight clipping）以进一步平衡截断误差与舍入误差；本节练习二聚焦缩放搜索主机制，未实现额外截断子步骤。

### 4.3 真实引擎落地：vLLM 源码对照（固定 `origin/main` commit）

下面直接追踪 vLLM 官方仓库（`https://github.com/vllm-project/vllm.git`）固定快照 `origin/main` commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02T14:22:14+08:00`，本地拉取时间 `2026-12-02T15:23:12+08:00`；以下为该 `main` 快照行为，不代表全部历史稳定发行版均一致）。所有节选原文与 Apache-2.0 许可证均保存在 [evidence/upstream/vllm/](evidence/source-manifest.json)。

#### 问题一：GPTQ 与 AWQ 的 checkpoint 打包布局和对称／非对称支持有何不同？

看 [auto_gptq.py#L104-L167](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_gptq.py#L104-L167) 与 [L362-L468](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_gptq.py#L362-L468)（本地归档 [auto_gptq_snippets.py](evidence/upstream/vllm/auto_gptq_snippets.py)）：

- `AutoGPTQConfig.TYPE_MAP` 仅映射对称类型 `{(4, True): scalar_types.uint4b8, (8, True): scalar_types.uint8b128}`；在 `AutoGPTQLinearMethod.create_weights` 中向 `MPLinearLayerConfig` 固定传入 `zero_points=False`（虽然仍声明 `qzeros` 以兼容 checkpoint 加载，但 Marlin 推理期使用固定偏置 `8`，并在预处理权重路径中退休丢弃 `qzeros`）。
- `qweight` 形状为 `(input_size_per_partition // pack_factor, output_size_per_partition)`，即**沿输入维 `packed_dim=0` 打包**，按标准位序 `[0, 4, 8, ..., 28]` 存放连续 8 个 4-bit 权重。

对比 [auto_awq.py#L74-L174](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L74-L174) 与 [L442-L528](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L442-L528)（本地归档 [auto_awq_snippets.py](evidence/upstream/vllm/auto_awq_snippets.py)）：

- `AutoAWQConfig.TYPE_MAP = {4: scalar_types.uint4}`，且将 `zero_points=self.quant_config.zero_point` 透传给内核（原生支持非对称 INT4 零点）。
- AWQ checkpoint 的 `qweight` 形状为 `(input_size_per_partition, output_size_per_partition // pack_factor)`，即**沿输出维 `packed_dim=1` 打包**，并在 `int32` 内部使用交错位序 `_REVERSE_AWQ_PACK_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]`（沿用原 AWQ／TinyChat 的 SIMD 快速解包位序）。
- 当走默认 CUDA Marlin 路径 `AutoAWQMarlinLinearMethod` 时，`process_weights_after_loading()` 会先调用 `_convert_awq_to_standard_format()` 把 AWQ 的 `qweight` 与 `qzeros` 还原成标准位序并重排为沿输入维打包（GPTQ-like 布局），再统一交给 `MarlinLinearKernel.process_weights_after_loading()` 执行 `ops.gptq_marlin_repack`（[marlin.py#L80-L122](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L80-L122)，支持的分组大小由 [marlin_utils.py#L32](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L32) 限定为 `MARLIN_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]`）。

#### 问题二：为什么旧 GPTQ 的动态 `desc_act=True` 在当前 vLLM 主分支被直接拒绝？

打开 [gptq_utils.py#L23-L50](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L23-L50)（本地归档 [gptq_utils_snippets.py](evidence/upstream/vllm/gptq_utils_snippets.py)）：

```python
def normalize_and_validate_gptq_desc_act(
    desc_act: bool,
    group_size: int | None,
    dynamic: Mapping[str, Any],
) -> bool:
    base_desc_act = desc_act
    if desc_act and group_size == -1:
        # With one group per output channel, activation ordering is a no-op.
        desc_act = False
    if desc_act:
        raise ValueError(
            "GPTQ group activation ordering (desc_act=True) is no longer "
            "supported. Use a checkpoint with static activation ordering "
            "or desc_act=False."
        )
```

紧接着，[base_config.py#L266-L271](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/base_config.py#L266-L271)（本地归档 [base_config_g_idx_snippet.py](evidence/upstream/vllm/base_config_g_idx_snippet.py)）通过 `WeightsMapper(orig_to_new_suffix={".g_idx": None})` 在加载阶段直接丢弃 `.g_idx`。

这段代码非常直观地解释了第 3 节看到的矛盾：动态 `desc_act=True` 会把原本连续的 128 通道分块打散，强制融合算子在线重排激活或查表读取 `g_idx`，既拖慢高速内核（Marlin）又大幅增加维护复杂度。因此当前 vLLM `main` 干脆要求 GPTQ checkpoint 使用 `desc_act=False` 或**静态激活排序（`static_groups=True`）**，而 AWQ 天生不打乱通道顺序，从设计上就避开了这一包袱。

#### 问题三：第 2 节推出来的“大 batch 反转点”，在 vLLM 代码里真的有体现吗？

看 [auto_awq.py#L888-L912](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L888-L912)（非 Marlin 回退路径 `AutoAWQLinearMethod.apply`）：

```python
        # num_tokens >= threshold
        FP16_MATMUL_HEURISTIC_CONDITION = x.shape[:-1].numel() >= 256
        # Batch invariant mode requires torch.matmul path
        # for Triton override
        if FP16_MATMUL_HEURISTIC_CONDITION or envs.VLLM_BATCH_INVARIANT:
            out = ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0)
            out = torch.matmul(reshaped_x, out)
        else:
            out = ops.awq_gemm(reshaped_x, qweight, scales, qzeros, pack_factor)
```

当 `num_tokens < 256`（小 batch Decode，显存带宽受限）时，走融合的 `ops.awq_gemm`；一旦 `num_tokens >= 256`（接近或越过算力拐点），该路径干脆放弃未极致调优的 W4A16 融合 kernel，先把权重整体反量化回 FP16，再交给成熟高效的 FP16 GEMM（`torch.matmul`）去吃满 Tensor Core！（在支持 CUDA Marlin 的默认路径 `AutoAWQMarlinLinearMethod` 下，Marlin 通过寄存器级反量化流水线隐藏大部分解包指令，因此不必切回两阶段解包，但其相对 FP16 的加速比在大 batch 下同样受限于 Roofline 屋顶而收敛至 `~1×`；具体硬件算子重排原理将在 `08.05` 展开。）

---

## 5. 工程上怎样选择与验证

### 5.1 GPTQ 与 AWQ 核心差异对照

| 对比维度 | GPTQ（`desc_act=False`） | GPTQ（`static_groups=True` + `actorder`） | GPTQ（动态 `desc_act=True`） | AWQ（`group_size=128`） |
| --- | --- | --- | --- | --- |
| 降低误差机制 | 固定列序二阶 Hessian 误差补偿 | 先拟合原连续分块，再按 `diag(H)` 降序补偿 | 排序后再动态拟合分块并补偿 | 激活感知逐通道等价缩放（+ 可选截断） |
| 校准数据依赖与过拟合风险 | 依赖校准集二阶协方差 $X X^\top$，跨领域存在过拟合风险 | 同左，但对显著列保护显著好于无序 | 校准分布误差最低之一，OOD 风险仍在 | 仅依赖通道平均幅值 $s_X$，一维搜索，跨领域／指令微调／多模态泛化更稳 |
| 离线校准成本 | 需逐层累积 Hessian 与 Cholesky 分解，较慢 | 同左 | 同左 | 无需二阶矩阵求逆，仅少量前向与 20 步网格搜索，明显更快 |
| 运行时 `g_idx` 与内核友好度 | 连续分块，无 `g_idx` 开销，Marlin 友好 | 连续分块，无 `g_idx` 开销，vLLM 当前推荐 | 非连续 `g_idx`，vLLM `16463f0f` 已拒绝 | 无 `g_idx`，天然连续分块，加载重排后直通 Marlin |
| vLLM 当前 `main` 对称性支持 | `AutoGPTQConfig` 仅对称（`uint4b8`/`uint8b128`） | 同左 | 校验阶段抛 `ValueError` | 原生支持非对称 `uint4` + `qzeros` |

### 5.2 什么时候选 W4A16，什么时候不该选？

- **强烈适合 W4A16 的场景**：
  - 显存容量卡死（例如单卡／双卡硬塞 7B—70B 模型）；
  - 低到中等并发的交互式 Decode 服务（batch token 数明显低于硬件 $M^*_{\text{fp16}}$），目标优化 **ITL（每 token 生成延迟）** 和单卡可服务模型规模；
  - 硬件为 Ampere／Ada／Hopper 等具备高速 FP16 Tensor Core 但缺少原生 FP8 或 FP4 矩阵指令的机型。
- **收益消失或应转向其他方案的场景**：
  - 长 Prompt Prefill 主导（目标优化 **TTFT**）或极高并发持续大 batch Decode（总 token 数长期高于 $M_{\text{cross}}$）：W4A16 进入算力屋顶，收益退化甚至慢于 FP16，此时应评估 **W8A8-INT**（见 `08.02`）或 **FP8（W8A8-FP8）**（见下一节 `08.04`）以真正把算力屋顶翻倍；
  - 极长上下文高并发下，**KV Cache 显存与带宽**反超权重成为瓶颈，仅压缩权重治标不治本，必须配合 KV Cache 量化（见 `08.06`）。

### 5.3 上线前验收与排障步骤

1. **先做 Roofline 算账（本节工具）**：拿目标 GPU 的实测可持续 FP16 吞吐与 HBM 带宽算出 $M^*_{\text{w4a16}}$ 与 $M_{\text{cross}}$，确认线上 P50／P95 的 Decode batch 确实落在收益区。
2. **核对 checkpoint 元数据**：检查 `quantize_config.json` 中的 `bits`、`group_size`（Marlin 仅支持 `-1, 32, 64, 128`）、`sym`、`zero_point` 与 `desc_act`；若为 GPTQ 且 `desc_act=True`，先确认是否带 `static_groups=True` 或重新导出，避免线上启动失败。
3. **分离三类指标验收，切忌混用**：
   - **质量口径**：在域内与**域外（如代码、数学、长文本指令）**测试集上同时核对困惑度（PPL）与任务准确率，专门防范 GPTQ 校准集过拟合；
   - **微基准口径**：在目标 GPU 上固定 shape、dtype、warmup 与 CUDA Event 同步，按 $M = 1, 8, 32, 64, 128, 256, 512$ 扫描单层线性算子延迟，标出真实反转点；
   - **端到端服务口径**：分别汇报 TTFT、ITL 与整机吞吐（tok/s），不拿单层 W4A16 理论 3.8× 去承诺端到端 3.8×（Attention 与 KV Cache 读取未被 W4A16 压缩）。

---

## 6. 代码练习

两道练习均可在纯 CPU Python／NumPy 环境下完成并自动验证。起始框架见 [code/exercises.py](code/exercises.py)，契约与命令说明见 [code/README.md](code/README.md)。

### 练习一：实现小规模精确 GPTQ（Cholesky 延迟分块与 `actorder`／`static_groups`）

**目标**：在不查阅答案的前提下，补全 [code/exercises.py](code/exercises.py) 中的 `exercise_one_gptq(weight, calibration_x, config=None) -> GPTQResult`：

- **输入**：`weight`（shape `(d_row, d_col)`）、`calibration_x`（shape `(d_col, N)`）与 `GPTQConfig(bits=4, group_size=128, symmetric=True, damping_ratio=0.01, block_size=128, actorder=False, static_groups=False)`（`group_size` 支持 `-1`）。
- **要求**：
  1. 计算经验 Hessian $H = \frac{2}{N} X X^\top$，正确处理 `diag(H) == 0` 的死通道，添加 1% 相对阻尼 $\lambda = \text{damping\_ratio} \cdot \operatorname{mean}(\operatorname{diag}(H))$，并通过 Cholesky 分解计算上三角因子 $U = \operatorname{Cholesky}(H_{\text{damped}}^{-1})^\top$。
  2. 实现延迟分块更新（block size $B$），并支持 `actorder` 与 `static_groups`：
     - `actorder=True, static_groups=False` 时返回反映重排后分组关系的非连续 `g_idx`；
     - `actorder=True, static_groups=True` 时先在原连续分块预拟合量化参数，保持 `g_idx` 连续。
  3. 拒绝非法维度、非整除 `group_size`、非正阻尼、布尔值伪装整数、以及 `NaN`／`Inf`。
- **验收条件**：
  - 在 `6 × 12`、`group_size = 4` 的随机相关矩阵上，对 `block_size ∈ {1, 3, 4, 12}`（对称与非对称），结果必须与逐步显式求逆 Schur 补 OBQ 误差 `< 1e-10`；
  - 在 `32 × 64` 强相关输入上，GPTQ 输出 MSE 必须低于 RTN INT4 的 `50%`；
  - 在第 3 节 4×4 算例上，`actorder=True` 严格优于 `actorder=False`，且在 `group_size = 2` 下复现动态非连续 `g_idx = [1, 1, 0, 0]` 与静态连续 `g_idx = [0, 0, 1, 1]`。

<details>
<summary>详解与参考答案</summary>

1. **核心思路**：先通过 `cholesky(H_damped)` 配合三角方程求解稳定求出 $H_{\text{damped}}^{-1}$（并强制对称化 `0.5 * (H_inv + H_inv.T)`），再求 `U = cholesky(H_inv).T`。块内每次量化列 $j$ 后仅更新块内后续列 `j+1 : i2`，块末再用一次矩阵乘 `err_block @ U[i1:i2, i2:]` 更新右侧全部剩余列。
2. **关键隐蔽边界（开发实测踩坑）**：若动态分组（`static_groups=False`）的新组起点 $j$ 满足 `i1 < j < i2 < j + gs`（即某分组跨越当前延迟块的右边界 `i2`，例如 `group_size = 4`、`block_size = 3`），此时 `w_work[:, i2 : j + gs]` 尚未收到本块前序 `[i1 : j]` 列的延迟更新。如果不把这段待冲刷更新预先叠加到拟合视图上，就会导致组 scale 与逐步 OBQ 出现偏差！本篇单元测试 `test_cholesky_lazy_block_matches_explicit_schur_oracle` 实际复现了该偏差（修复前日志留存在 [gptq-block-boundary-before-fix.txt](evidence/runs/gptq-block-boundary-before-fix.txt)），修复后所有 `block_size` 与显式 Schur 补误差均 `< 1e-10`。
3. **常见错误**：
   - 把 `U = cholesky(H_inv)` 的下三角矩阵直接当上三角用（缺少 `.T` 转置），导致更新方向全错；
   - 忘记处理 `diag(H) == 0` 的死通道，导致 Cholesky 遇到奇异矩阵抛 `LinAlgError`；
   - 用权重本身误差 $\|W - \hat{W}\|_F^2$ 而不是输出误差 $\|W X - \hat{W} X\|_F^2$ 评估 GPTQ（GPTQ 的权重 MSE 往往高于 RTN，降低的是激活加权后的输出 MSE！）。
4. **完整实现与验证**：见 [code/answers.py](code/answers.py) 中的 `gptq_quantize_layer` 与 [code/test_answers.py](code/test_answers.py)。在文章目录下运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v
```

实际 CPU 核验结果保存在 [unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt) 与 [results.json](evidence/runs/cpu/results.json)。

</details>

### 练习二：实现 AWQ 通道缩放网格搜索与 W4A16 Roofline 拐点分析器

**目标**：补全 [code/exercises.py](code/exercises.py) 中的 `exercise_two_awq` 与 `exercise_two_roofline`：

1. **`exercise_two_awq(weight, calibration_x, config=None) -> AWQResult`**（配置对象 `AWQConfig(bits=4, group_size=128, symmetric=False, grid_size=20)`）：
   - 统计 $s_X = \operatorname{mean}(|X|)$（安全处理全零通道），在 $\alpha \in \{0, \frac{1}{G}, \dots, 1\}$ 上做网格搜索，对候选缩放向量 $s = s_X^\alpha$ 做防溢出的几何均值归一化 $s / (\sqrt{\max(s)} \cdot \sqrt{\min(s)})$，评估 $\| W X - Q(W \operatorname{diag}(s)) \operatorname{diag}(s)^{-1} X \|_F^2$，返回最优 $\alpha^*$、每通道缩放因子、有效反量化权重、网格记录，以及最显著通道的相对缩放倍数、步长膨胀比 $\Delta' / \Delta$ 与预测误差比 $\Delta' / (\Delta \cdot s)$。
2. **`exercise_two_roofline(hardware, in_features, out_features, batch_tokens_list, layout=None) -> RooflineReport`**（接受 `HardwareSpec` 与 `W4A16Layout`）：
   - 精确计算含分组元数据（scale 与可选 zero-point）的有效字节 $b_W$ 及 FP16 激活读写 $2 M (K + N)$，返回 FP16 与 W4A16 各自的理论拐点 token 数 $M^*$、反量化算力开销 $\eta > 0$ 且有效压缩 $b_W < 2.0$ 时的反转点 $M_{\text{cross}}$，以及各 batch 的算术强度、时间下界、受限区间和理论加速比。
- **验收条件**：
  - `alpha = 0.0` 对应的网格 MSE 必须与 RTN 基线一致（误差 `< 1e-12`）；
  - 在 `32 × 128`（`group_size = 32`，含 2 个 15× 显著通道）合成层上，AWQ 选出 $\alpha^* > 0$，整层 MSE 降幅超过 `50%`，显著通道自身 MSE 降幅超过 `60%`，且预测误差比 `< 1.0`；对同组内列重排保持完全不变；
  - Roofline 分析器必须精确复现 `w4a16_sym_g128 = 0.515625`、`w4a16_asym_g128 = 0.51953125`、三段受限区间切换，以及 $\eta = 20\%$ 下 $M_{\text{cross}} < M^*_{\text{fp16}}$ 且大 batch 加速比收敛至 `1 / 1.20`。

<details>
<summary>详解与参考答案</summary>

1. **AWQ 缩放归一化为何不改变量化误差？** 将整组通道缩放向量同乘任意正常数 $c$，同组权重最大值和步长 $\Delta$ 同步乘以 $c$，整数编码 $q$ 完全不变，反缩放除以 $c$ 后精确抵消。因此用 $\sqrt{\max(s)\min(s)}$ 把缩放范围锚定在 `1.0` 附近可避免浮点下溢，同时在报告单通道相对缩放与 $\Delta' / \Delta$ 时以组中位数为基准，使 $\frac{\Delta'}{\Delta \cdot s}$ 直接对应论文 Eq. (2)。
2. **Roofline 反转点推导**：当 $\eta > 0$ 时，在中间区间 $M^*_{\text{w4a16}} < M < M^*_{\text{fp16}}$ 内，W4A16 受有效算力限制 $t_{\text{w4}} = (1+\eta) F / P_{\text{fp16}}$，而 FP16 仍受带宽限制 $t_{\text{fp16}} = Q_{\text{fp16}} / B_{\text{hbm}}$。令两者相等即得 $I_{\text{fp16}}(M_{\text{cross}}) = \frac{R_{\text{fp16}}}{1 + \eta}$，直接代入 $M^*$ 解析式即可一步求解；当 $\eta = 0$ 时，W4A16 理论时间永不超过 FP16，反转点为 `None`。
3. **常见错误**：
   - 忽略 `group_size` 元数据或激活读写 $2 M (K+N)$，高估 W4A16 压缩比（错写成精确 `4.0×`）或漏算分母修正项 $1 - R (1/K + 1/N)$；
   - 混淆十进制 `GB/s`、`TFLOP/s` 与二进制 `GiB/s`；
   - 把解析 Roofline 理论加速比当成真实 CUDA kernel 实测成绩（实际 GPU 还受 L2 缓存命中、tile 对齐、波次量化与寄存器溢出影响，必须在目标 GPU 上用 CUDA Event 与 Nsight Compute 验证）。
4. **完整实现与导出命令**：见 [code/answers.py](code/answers.py) 中的 `awq_search_scales` 与 `analyze_w4a16_roofline`。导出完整 CPU 报告：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir /tmp/w4a16-run
```

本篇归档运行输出见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 与 [evidence/runs/cli.txt](evidence/runs/cli.txt)。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | W4A16 既然激活还是 FP16、计算还是 FP16 Tensor Core，为什么 Decode 能提速接近 3×？ | 小 batch Decode 的算术强度极低（$M=1$ 时 FP16 仅约 `1 FLOP/byte`），远低于现代 GPU 上百 FLOP/byte 的拐点，瓶颈在权重 HBM 读取带宽而非算力；W4A16 g128 把每参数字节从 `2.0 B` 降到约 `0.52 B`，在带宽受限区直接缩减近 3.85× 权重搬运时间。 |
| 原理推导 | GPTQ 和 AWQ 都在用校准集降低 W4A16 误差，两者在数学目标和修改对象上有什么本质区别？ | GPTQ 基于二阶泰勒展开（Hessian $H = 2 X X^\top$）逐列求解最优误差补偿 $\delta_F$，**直接改写未量化权重的数值**去抵消已量化列的输出残差；AWQ 不重构权重值，而是基于激活幅值 $s_X = \mathbb{E}[|X|]$ 做等价通道缩放（$W \operatorname{diag}(s)$、$\operatorname{diag}(s)^{-1} X$），靠几乎不增大组步长 $\Delta'$ 的前提下把约 1% 显著通道的相对量化误差压低为 $\Delta' / (\Delta \cdot s)$。 |
| 原理推导 | 为什么 AWQ 的 $\alpha$ 不能直接设为 `1.0` 把显著通道放得无限大？ | 缩放系数过大时，显著通道权重会反超成为同组最大绝对值，导致整组量化步长 $\Delta'$ 随 $s$ 成比例膨胀；此时显著通道收益封顶，但同组其余约 99% 非显著通道的舍入误差会被整体放大，因此需要网格搜索平衡点 $\alpha^* \in (0, 1)$。 |
| 实现分析 | 为什么 GPTQ 开启 `desc_act=True` 能降误差，vLLM 最新主分支却直接禁止动态 `desc_act=True`？ | 按 $\operatorname{diag}(H)$ 降序量化可先处理高激活列，把残差甩给低激活列吸收，大幅降 MSE；但动态重排会打散原始连续 group，生成非连续 `g_idx`，强迫 Marlin 等高速内核做激活重排或非连续 scale 查表。vLLM `16463f0f` 的 `normalize_and_validate_gptq_desc_act` 已拒绝动态 `desc_act=True`，要求改用 `static_groups=True`（预先固定连续分块）或 `desc_act=False`。 |
| 方案选择 | 业务同时存在高并发短输出（重 Decode）和长 Prompt 摘要（重 Prefill），只上 W4A16 够吗？ | 不够。长 Prompt Prefill 的 token 数 $M$ 轻松达到数千，远超 W4A16 的算力反转点 $M_{\text{cross}}$，此时 W4A16 无法加速 TTFT，甚至因反量化开销变慢（vLLM 非 Marlin AWQ 路径在 `num_tokens >= 256` 直接退回先解包再 FP16 GEMM）。若硬件支持 FP8 Tensor Core，可考虑 W8A8-FP8（`08.04`）或 Prefill／Decode 分离异构部署。 |
| 排障验证 | 上线 W4A16 模型后，测试集 PPL 正常但线上代码／数学任务质量明显下降，且大并发延迟反而变高，怎么排查？ | 质量侧优先查校准集领域偏移（尤其是 GPTQ 二阶 Hessian 过拟合），检查是否误量化了 `lm_head` 或敏感层，并在域外评测集复测对比 AWQ 或 `static_groups` GPTQ；性能侧检查实际触发的 kernel 后端（是否因形状未对齐或 `VLLM_BATCH_INVARIANT` 从 Marlin 回退到未优化路径）、`group_size` 是否合法，以及高峰期 batch token 数是否已越过 $M_{\text{cross}}$。 |

---

## 8. 适用范围与延伸

- **本节教学简化与未覆盖边界**：
  - 所有量化误差对比（4×4 与 32×128 算例）均在 CPU 上基于合成激活与 `float64` 假量化执行，用于精确验证算法数学性质；**未在真实 GPU 上运行 7B／70B 模型的 WikiText-2／MMLU 评测**。
  - Roofline 加速比与拐点属于**理想单次访存解析估算**，未计入 L2 缓存命中、Shared Memory bank conflict、Warp 调度、Kernel 启动延迟及 KV Cache 读取占比，不能直接替代目标 GPU 上的 Nsight Compute 实测。
  - 练习二 AWQ 实现聚焦一维缩放搜索主干（$s = s_X^\alpha$），未包含原论文第二阶段的组级权重截断（weight clipping）搜索；亦未模拟离线将 $s^{-1}$ 吸收进前层 RMSNorm 的整网图改写。
  - vLLM 源码事实严格限定于 `origin/main` commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，不外推到旧版本中仍保留 ExLlama／旧 GPTQ `g_idx` 内核的发行版。
- **下一步学习衔接**：
  - 当大 batch Decode 与 Prefill 撞上 FP16 算力屋顶时，需要用低精度矩阵指令真正翻倍算力：下一节 [08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md) 将展开 E4M3／E5M2 与块级缩放。
  - 若想继续深挖 vLLM 中 `gptq_marlin_repack` 如何把 4-bit 权重重排进 Tensor Core 寄存器并在流水线中藏掉反量化指令，可接着阅读本章规划中的 `08.05 量化 GEMM 算子：权重重排与反量化融合`。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
