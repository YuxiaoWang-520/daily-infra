---
title: "FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "04"
article_id: "08.04"
topics: [quantization, fp8, e4m3, e5m2, delayed-scaling, blockwise-scaling, tensor-core]
prerequisites: ["01.03", "02.05", "08.01"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.04` ｜ 发布日期：`2026-12-02`
> 上一节：[W4A16 仅权重量化：GPTQ 与 AWQ](../03-weight-only-quantization-gptq-awq/README.md) ｜ 下一节：[量化 GEMM 算子与打包布局](../05-quantized-gemm-kernels-and-layout/README.md) ｜ [全书总目录](../../index.md)

> 同样占用 1 个字节（8 bit），INT8 是**均匀整数网格**，而 FP8（E4M3／E5M2）把位数拆给指数和尾数，形成**非均匀对数网格**，因此能同时照顾小数值与大数值、显著缓解普通离群值带来的精度崩塌；但 FP8 的动态范围仍远窄于 BF16／FP32，必须配合缩放因子使用。**缩放策略直接决定硬件数据流**：延迟缩放省去在线全张量规约但承受一步滞后截断风险；动态逐 token 缩放消除滞后但难以隔离跨通道巨型离群值；细粒度块级缩放（如 `1×128` 激活 × `128×128` 权重）能把离群值锁在局部块内，代价是必须把缩放反量化搬进 GEMM 主循环，每 128 维内积就把 Tensor Core 部分和提升到 CUDA Core 的 FP32 寄存器做全精度累加。

## 1. 从一个真实场景开始

假设你在 Ada（L40S／RTX 4090）、Hopper（H100／H800）或 Blackwell GPU 上部署或训练大语言模型，准备把 Linear 层的 `W` 和激活 `X` 都压到 8 bit（W8A8），让权重和激活带宽减半，同时吃满硬件 8-bit Tensor Core 算力（详见 [02.05 Tensor Core 的适用条件与指令路径](../../02-gpu-and-kernels/05-tensor-core-conditions/README.md)）。

如果直接用 INT8，前两节已经看到一个顽固痛点：只要某个激活通道出现比其他通道大几十倍的离群值，均匀网格的步长就会被这个最大值拉宽，把同行的正常小激活全部压进少数几个整数格，甚至直接舍入成 `0`，不得不引入 SmoothQuant 或离线旋转变换。换成 FP8 以后，工程师马上会碰到两个看似矛盾的现实：

1. **为什么同样叫 FP8，却要拆成 E4M3 和 E5M2 两种格式，而且 E4M3 居然连 `Inf` 都不要了？**
2. **FP8 自己已经带了指数位，为什么训练框架（TransformerEngine）要维护复杂的 `amax_history` 延迟缩放，推理引擎（vLLM）要区分 per-tensor／per-token 动态缩放，DeepSeek-V3 又要大动干戈改成 `1×128`／`128×128` 块级缩放并重写 GEMM 主循环累加路径？**

这就是本节要彻底打通的唯一主问题：**FP8（E4M3／E5M2）与 INT8 的数值本质差异是什么？延迟缩放、动态缩放与块级缩放三种策略各自改变了什么误差特性，又怎样改写 GPU 的访存次数与 Tensor Core 累加执行路径？**

阅读本节前建议已了解 [01.03 FP32、BF16、FP16 表示与数值误差](../../01-tensor-and-numerics/03-floating-point-formats/README.md) 中的符号／指数／尾数概念，以及 [08.01 量化基础、粒度与误差](../01-quantization-basics-scale-zeropoint/README.md) 中的对称量化步长与截断／舍入权衡。

## 2. 先补齐必要基础：同样 8 位，FP8 与 INT8 的刻度为何完全不同？

### 2.1 先拿三个具体的数算一遍：`0.05`、`1.5`、`400.0`

不要先背位宽表，直接把同一个激活向量里可能同时出现的三个数 **`[0.05, 1.5, 400.0]`** 分别塞进 INT8、FP8 E4M3FN 和 FP8 E5M2。

先算 **对称 INT8**（表示范围 $[-127, 127]$）：为了不截断最大值 `400.0`，整行步长必须设为：

$$
s_{\text{INT8}} = \frac{400.0}{127} \approx 3.1496
$$

于是任意相邻两个可表示刻度之间都相距 `3.15`：

- `0.05 / 3.1496 ≈ 0.0159` $\rightarrow$ 四舍五入为整数 `0` $\rightarrow$ 反量化得 `0.0`（相对误差 **100%**）。
- `1.5 / 3.1496 ≈ 0.4762` $\rightarrow$ 四舍五入还是 `0` $\rightarrow$ 反量化得 `0.0`（相对误差 **100%**）。
- `400.0 / 3.1496 = 127.0` $\rightarrow$ 精确落到 `127` $\rightarrow$ 反量化得 `400.0`（相对误差 **0%**）。

再看把同样三个数直接存进 **FP8 E4M3FN** 与 **FP8 E5M2**（不额外乘缩放因子，结果由本节 [answers.py](code/answers.py) 与 PyTorch `2.15.0` CPU 实测一致，见 [results.json](evidence/runs/cpu/results.json)）：

| 输入值 $x$ | 对称 INT8（$s = 400/127$） | INT8 相对误差 | FP8 E4M3FN（字节与还原值） | E4M3FN 相对误差 | FP8 E5M2（字节与还原值） | E5M2 相对误差 |
| --- | --- | --- | --- | --- | --- | --- |
| `0.05` | `q = 0` $\rightarrow$ `0.0` | **100.00%** | `0x15` $\rightarrow$ `0.05078125` | **1.56%** | `0x2a` $\rightarrow$ `0.046875` | **6.25%** |
| `1.5` | `q = 0` $\rightarrow$ `0.0` | **100.00%** | `0x3c` $\rightarrow$ `1.5` | **0.00%** | `0x3e` $\rightarrow$ `1.5` | **0.00%** |
| `400.0` | `q = 127` $\rightarrow$ `400.0` | **0.00%** | `0x7c` $\rightarrow$ `384.0` | **4.00%** | `0x5e` $\rightarrow$ `384.0` | **4.00%** |

数字一下子把本质照亮了：

- **INT8 的刻度全程等距**：步长固定为 `3.15`。大数 `400.0` 占尽便宜，小值 `0.05` 和 `1.5` 被彻底抹平。
- **FP8 的刻度按 $2$ 的幂次分档（非均匀对数网格）**：在 `0.05` 附近，E4M3 的相邻刻度间距只有 $2^{-8} \approx 0.0039$；在 `1.5` 附近间距是 $2^{-3} = 0.125$；到了 `400.0` 所在区间 $[256, 448]$，间距才自动放宽到 $32$（所以 `400.0` 与 `384.0`、`416.0` 等距，按最近偶数舍入到偶数尾数 `0x7c = 384.0`）。
- 换句话说，INT8 控制的是**绝对误差上界恒定**，而 FP8 在整个正规数区间内控制的是**相对误差上界恒定**（E4M3 最坏约 $6.25\%$，E5M2 最坏约 $12.5\%$）。神经网络权重与激活通常呈近似钟形分布，大量数值集中在零附近、极少数落在长尾，这恰恰是浮点网格最擅长的形状。

### 2.2 逐位拆解 E4M3FN 与 E5M2：为什么 E4M3 上限是 `448` 且没有 `Inf`？

按 Micikevicius 等（2022，*FP8 Formats for Deep Learning*，arXiv:`2209.05433` Table 1）的规范，8 个 bit 拆成 `1` 位符号 $S$、$E$ 位指数 $e$ 和 $M$ 位尾数 $m$。把原始字节 $b \in [0, 255]$ 解码为实数的规则与 [01.03](../../01-tensor-and-numerics/03-floating-point-formats/README.md) 的 FP16／BF16 一脉相承：

- **正规数（$e \ge 1$ 且非特殊码点）**：
  $$
  v = (-1)^S \times \left(1 + \frac{m}{2^M}\right) \times 2^{e - \text{bias}}
  $$
- **次正规数（$e = 0, m \neq 0$）**：取消隐含前导 `1`，指数锁在 $1 - \text{bias}$，用来平滑过渡到 `0`：
  $$
  v = (-1)^S \times \frac{m}{2^M} \times 2^{1 - \text{bias}}
  $$
- **带符号零（$e = 0, m = 0$）**：`0x00` 为 `+0.0`，`0x80` 为 `-0.0`。

把两套格式的参数并排数清楚：

| 指标 | FP8 E4M3FN（`torch.float8_e4m3fn`） | FP8 E5M2（`torch.float8_e5m2`） |
| --- | --- | --- |
| 位布局（S-E-M） | `1 - 4 - 3`（偏置 $\text{bias} = 7$） | `1 - 5 - 2`（偏置 $\text{bias} = 15$） |
| 正规数指数范围 $e - \text{bias}$ | $[-6, +8]$（注意 $e = 15$ 参与有限数！） | $[-14, +15]$（与 FP16 指数范围完全一致） |
| 最小正次正规数 | $2^{-9} = 0.001953125$（`0x01`） | $2^{-16} \approx 1.5259 \times 10^{-5}$（`0x01`） |
| 最小正正规数 | $2^{-6} = 0.015625$（`0x08`） | $2^{-14} \approx 6.1035 \times 10^{-5}$（`0x04`） |
| 最大有限值 | $(1 + 6/8) \times 2^{15-7} = \mathbf{448.0}$（`0x7E`） | $(1 + 3/4) \times 2^{30-15} = \mathbf{57344.0}$（`0x7B`） |
| 特殊值编码 | **无 $\pm\infty$**；仅 `0x7F`／`0xFF` 两个 NaN | IEEE 754 风格：`0x7C`／`0xFC` 为 $\pm\infty$，`0x7D..0x7F`／`0xFD..0xFF` 共 6 个 NaN |
| 有限码点总数（含 `±0`） | `254`（正有限数 `126` 个） | `248`（正有限数 `123` 个） |
| 典型分工 | 前向激活与权重（尾数多 1 位，相对精度高一倍） | 训练反向梯度（动态范围宽，防小梯度下溢） |

这里有一个面试高频问题：**为什么 E4M3 的最大有限值是 `448`，而不是按 IEEE 754 惯例算出来的 `240`？**

亲自算一下就明白了：4 位指数 $e \in \{0, 1, \dots, 15\}$ 总共只有 16 档。如果像 IEEE 754 那样把整个 $e = 15$ 档全部拿去表示 `Inf` 和 7 种 `NaN`，那最大正规指数就只剩 $e = 14$，最大有限值变成 $(1 + 7/8) \times 2^{14 - 7} = 1.875 \times 128 = 240$。对只有 4 位指数的格式来说，白白浪费一整档指数代价太惨重。所以 NVIDIA／Arm／Intel 联合规范给 E4M3 做了关键改动（PyTorch 命名里的后缀 `fn` 即 *Finite, No infinities*）：**放弃无穷大，仅把全 1 编码 `S.1111.111`（`0x7F`／`0xFF`）留给 NaN**，从而把 $e = 15, m \in \{0, \dots, 6\}$ 释放成 7 个正规数 `256, 288, 320, 352, 384, 416, 448`，直接把动态范围上限从 `240` 拉高到 `448`（扩大 $1.87\times$，几乎白赚一整档 2 的幂次）。

另一个必须核清的编码边界是**溢出行为**：本机 PyTorch `2.15.0` CPU 实测表明，将 `float32` 转为 `torch.float8_e4m3fn` 时采用**饱和截断**语义（对应 Hopper PTX 的 `satfinite` 转换）：超过 `448.0` 的有限值（如 `464.0`、`65536.0`）乃至 `±inf` 都会饱和到 `±448.0`（`0x7E`／`0xFE`），仅输入为 `NaN` 时才输出 `0x7F`／`0xFF`。相反，`torch.float8_e5m2` 遵守 IEEE 754 最近偶数舍入溢出规则：最大有限值 `57344.0`（`0x7B`）与下一档起点 `65536.0` 的中点是 `61440.0`；输入 `60000.0` 仍舍入为 `57344.0`，而输入 `>= 61440.0` 会直接溢出为 `+inf`（`0x7C`）。

### 2.3 两个初学者最容易误解的问题

**误区一：“FP8 自己已经有指数位了，为什么还要像 INT8 一样折腾缩放因子（scale）？”**

把范围摆在一起看答案就一目了然：BF16 的正规数跨度是 $[1.18 \times 10^{-38}, 3.39 \times 10^{38}]$，而 FP8 E4M3 的正规数跨度只有 $[0.015625, 448]$，次正规下限也不过 $0.00195$。在真实大模型里：

- 反向传播的梯度经常小到 $10^{-6}\sim 10^{-4}$——直接转成 E4M3 会**全部下溢归零**；
- 大语言模型某些激活通道的离群值会冲到 `500`～`3000`——直接转成 E4M3 会**全部被截断在 `448`**。

因此 FP8 必须像放大镜一样，先用一个 FP32（或 2 的幂次 E8M0）的**缩放因子**把当前张量或子块的整体量级搬移到 E4M3 的“黄金正规窗口” $[2^{-6}, 448]$ 里面，算完矩阵乘再把缩放因子乘回去。缩放的本质不是在弥补均匀网格的不足，而是**补足 FP8 较窄的指数偏置覆盖区间**。

**误区二：“是不是只要激活里出现 `10×`～`100×` 的通道离群值，逐 token FP8 就会像 INT8 一样精度崩溃，必须立刻上块级缩放？”**

这是从 INT8 直接套用到 FP8 时最常见的误判。亲自算一下 E4M3 的**正规数动态比**：

$$
\frac{\text{max\_finite}}{\text{min\_normal}} = \frac{448}{2^{-6}} = 28{,}672
$$

也就是说，只要某一行内最大离群值与普通小元素的比值在几十到几千倍之间，缩小后把最大值对齐到 `448`，那些小元素依然稳稳落在 $[2^{-6}, 448]$ 的正规区内，照样享有完整的 3 位尾数精度（相对误差上界不变）！**真正把 per-tensor 或 per-token FP8 逼到悬崖边上的，是跨通道超过 $10^4\sim 10^5$ 倍的巨型离群值（massive activations）或权重跨块剧烈缩放**：当比值超过 $28{,}672$ 时，小通道被压进次正规区丢失尾数位；当比值超过 $448 / 2^{-10} \approx 4.59 \times 10^5$ 时，小通道直接冲刷成 `0`。后面练习二的实测数据会亲手验证这条分界线。

## 3. 用具体例子走一遍：三种缩放策略怎样改写硬件执行路径？

理解完数值格式，就能直击硬件执行核心。给定高精度的激活矩阵 $X \in \mathbb{R}^{M \times K}$ 与权重 $W \in \mathbb{R}^{N \times K}$，我们要在 FP8 Tensor Core 上近似计算 $Y = X W^T$。三种主流缩放策略的核心分歧在于：**缩放因子在何时算出、按多大粒度共享、以及在 GEMM 的哪一步乘回去。**

先看完整的数据流与硬件执行对比图（图源保存在 [figures/fp8-scaling-strategies.mmd](figures/fp8-scaling-strategies.mmd)）：

```mermaid
flowchart TD
    IN["输入激活 X (BF16/FP16) 与权重 W"] --> A1["路径 A：Delayed Scaling (训练常见)"]
    IN --> B1["路径 B：Dynamic Current / Per-Token Scaling (推理常见)"]
    IN --> C1["路径 C：Blockwise Scaling 1x128 与 128x128 (DeepSeek-V3 风格)"]

    subgraph DELAYED["延迟缩放：单次 HBM 读取，承担一步滞后风险"]
        A1 --> A2["读取上一步历史 amax_history 算出的 scale"]
        A2 --> A3["单 pass 缩放并转为 FP8，同时顺带记录本步真实 amax"]
        A3 --> A4["Tensor Core 全张量 FP8 GEMM (快速内部累加)"]
        A4 --> A5["Epilogue 乘标量 scale_inv_A * scale_inv_W 写回"]
        A3 -. "步末滚动更新历史，供下一步使用" .-> A2
    end

    subgraph DYNAMIC["在线动态缩放：零滞后，增加规约开销"]
        B1 --> B2["在线求本步 amax：全张量需二次 HBM 读，逐 token 可 CTA 内规约"]
        B2 --> B3["即时算出 scale = amax / 448 并截断转 FP8"]
        B3 --> B4["Tensor Core FP8 GEMM"]
        B4 --> B5["Epilogue 按张量或逐行乘 scale_A * scale_W 还原"]
    end

    subgraph BLOCKWISE["细粒度块级缩放：隔离离群值，强制 K=128 主循环提升累加"]
        C1 --> C2["每 1x128 激活组缓存至 Shared Memory 单次读 HBM 求组 scale"]
        C2 --> C3["主循环沿 K 每 128 维切分：执行 4 条 Hopper WGMMA (每条 K=32)"]
        C3 --> C4["退出 Tensor Core 低位宽累加，提升部分和至 CUDA Core FP32 寄存器"]
        C4 --> C5["乘块缩放 s_A(m,bk) * s_W(bk,n) 累加进全精度 FP32 累加器"]
        C5 -. "循环下一 K=128 块直至 K 结束" .-> C3
    end
```

下面逐条把三条路径的数值过程与硬件账算清楚。

### 3.1 路径 A：Delayed Scaling（延迟缩放）——用“一步滞后”换单次 HBM 读取

训练时激活张量很大，如果每次把 `X` 转为 FP8 前都要先把整张 `X` 从 HBM 读一遍求全局最大值 `amax`、再读第二遍做缩放转换，会白白多出一整次带宽受限的全张量读写，还要在 kernel 间同步。

Micikevicius 等（2022）提出 **Delayed Scaling** 绕开这次额外读取：
- 为每个张量维护一段历史队列 `amax_history`（TransformerEngine 默认长度 `1024`）和一个缓存好的缩放因子；
- 第 $t$ 步前向／反向量化时，**直接拿历史窗口算好的缩放因子**把 `X` 一步转为 FP8，顺手在同一个算子（如融合的 LayerNorm／GeLU 输出）里统计第 $t$ 步的真实 `amax_t`；
- 等到步末统一更新历史并刷新第 $t+1$ 步的缩放因子（按 TransformerEngine 记法，`scaled_max = fp8_max * 2^(-margin)`，新缩放因子 `scale = scaled_max / amax_rep`）。

**用一组具体数字看它的两面性**（取自本节练习二真实 CPU 运行结果 [results.json](evidence/runs/cpu/results.json)，序列为 6 步 $16 \times 256$ 激活）：
- 前三步（$t=0, 1, 2$）激活最大绝对值稳定在 `148`～`177`，历史最大值 `177.05` 对应的反量化步长 `dequant_scale = 177.05 / 448 = 0.3952`。
- 第 3 步（$t=3$）突然出现一次局部激活尖峰，`amax` 从 `177` 暴涨到 **`1338.58`**！因为延迟缩放还在沿用旧步长 `0.3952`，所有超过 `177.05` 的尖峰元素全部被硬生生削平在 `448 × 0.3952 = 177.05`（实测 `7` 个尖峰元素截断），瞬间把整层输出相对 L2 误差炸到 **`78.95%`**。
- 如果想靠调大 `margin = 2`（把目标上限降为 $448 \times 2^{-2} = 112$，提前留出 $4\times$ 余量）硬扛尖峰，第 3 步误差虽降到 `30.15%`，但代价是第 4～5 步尖峰过去后，因为 `amax_history` 在 `algo="max"` 模式下仍牢牢记住峰值 `1338.58`，`dequant_scale` 被推高到 `11.95`，导致超过 **`50%`** 的非零元素直接下溢归零！

由此可见，延迟缩放最适合**分布平稳、单步变化缓慢、且追求极致吞吐的大批量预训练**；一旦遇到训练初期 loss spike 或分布突变，就需要仔细权衡 `margin`、`history_len` 与 `amax_compute_algo`（`max` 保守防截断但滞留久，`most_recent` 恢复快但遇波动更易截断）。

### 3.2 路径 B：Dynamic Current / Per-Token Scaling（在线动态缩放）——零滞后，但注意全张量 vs 逐 token 的访存差别

推理场景下，不同请求的长度、提示词和解码步数差异巨大，历史队列根本不可靠，所以推理引擎普遍改用**当步在线动态缩放**（训练侧在遇到高动态变化层时也会启用 Current Scaling）。

同样叫“在线动态缩放”，硬件执行成本却因粒度不同分出两条路：

1. **Per-Tensor Current Scaling（全张量在线缩放）**：
   - 必须等 GPU 上所有线程块（CTA）扫描完整张输入并通过 `atomicMaxFloat` 汇总出唯一的全局 `amax` 后，才能启动第二个 kernel 重读输入并量化。
   - **硬件代价**：输入张量被从 HBM **读两次**，外加两次 kernel 启动开销。
2. **Per-Token Dynamic Scaling（逐 token 在线缩放）**：
   - 每个 token 对应矩阵的一行 $X[m, :]$，长度仅为隐藏维度 $K$（例如 `4096` 或 `8192`）。
   - 一个 CTA 就能包揽一整行：先在片上做块内规约（`cub::BlockReduce`）求出该行最大值 $a_m = \max_k |X[m, k]|$ 与行缩放因子 $s_m = a_m / 448$，紧接着在同一个 CTA 内完成该行量化写回。行数据热在 L1／L2 缓存里，**省掉跨 CTA 全局同步和额外 kernel 启动**；GEMM 算完后再在 Epilogue 给第 $m$ 行输出乘上标量 $s_m \cdot s_W$ 即可，**完全不改动 Tensor Core 主循环**！

但在我们上面的 6 步实测中，逐 token 动态缩放虽然把突发尖峰第 3 步的截断数降到了 **`0`**（误差从 `78.95%` 锐减至 `3.14%`），却在第 3 步仍然出现了 **`368` 个元素下溢归零（占比 `8.98%`）**。原因很简单：如果第 $m$ 个 token 的前 128 个通道里藏着 `1338` 的巨型离群值，同一行的后 128 个安静通道（量级 `0.0025`）就会被迫共用 `s_m = 2.988`，缩放后只剩 `0.00084 < 2^-10`，直接冲刷为 `0`。

### 3.3 路径 C：Blockwise Scaling（`1×128` × `128×128` 块级缩放）——如何倒逼 GEMM 主循环重写？

为了既不让离群值污染同一行的安静通道，又不让大权重块污染安静权重块，DeepSeek-V3（arXiv:`2412.19437`，Section 3.3.2 & Figure 7）将缩放粒度进一步切细到：
- **激活**：沿通道维每 `128` 个元素一组（`1×128` tile），每个 token 有 $K / 128$ 个独立缩放因子 $s_A[m, b_k]$；
- **权重**：按 `128×128` 切二维块，共有 $(N / 128) \times (K / 128)$ 个静态缩放因子 $s_W[b_n, b_k]$。

先看量化的访存技巧：128 个 BF16 元素只有 `256 B`，极易放进**共享内存（Shared Memory）**或寄存器。因此量化 kernel 可以由 16 个线程协同一次从 HBM 读入这 128 个元素并缓存在共享内存里，做完 warp 级 `shfl_xor` 规约拿到组缩放因子后，直接从共享内存读出完成量化写回——**彻底避免第二次 HBM 读取**。

再看最核心的硬件变化——**GEMM 主循环数学公式被迫拆分**：

在全张量或逐 token 缩放下，缩放因子只依赖 $m$ 或 $n$，不依赖内积归约维 $k$，所以能直接提到求和号外面，在 GEMM 全部算完后的 Epilogue 乘一次即可：

$$
Y[m, n] \approx s_A[m] \cdot s_W[n] \cdot \underbrace{\sum_{k=0}^{K-1} X_q[m, k] \cdot W_q[n, k]}_{\text{整条 } K \text{ 维一口气在 Tensor Core 里累加}}
$$

但一旦引入沿 $K$ 维每 128 维一变的块缩放因子 $s_A[m, b_k]$ 和 $s_W[b_n, b_k]$，它们**无法再提到 $\sum_{b_k}$ 外面**，矩阵乘必须改写为按 $K$-tile 切段求和：

$$
Y[m, n] \approx \sum_{b_k = 0}^{K/128 - 1} \Bigl(s_A[m, b_k] \cdot s_W[b_n, b_k]\Bigr) \cdot \underbrace{\sum_{j=0}^{127} X_q[m, 128 b_k + j] \cdot W_q[n, 128 b_k + j]}_{\text{每 } 128 \text{ 维（4 条 Hopper WGMMA）算一次局部块乘}}
$$

**这恰好撞上并顺带解决了 Hopper FP8 Tensor Core 的一个隐蔽硬件瓶颈！** DeepSeek-V3 技术报告（Section 3.3.2 & Figure 7b）通过实测指出：Hopper 架构（如 H800）的 FP8 `WGMMA` 指令虽然把结果写回 FP32 累加寄存器，但其内部流水线累加实际仅保留约 **14 位有效精度**。如果沿大维度（例如 $K = 4096$）连续做 128 条 WGMMA 而不干预，低位截断误差会持续累积，最大相对误差可达约 **2%**。

采用块级缩放后，每做完 **4 条 WGMMA**（每条处理 $K = 32$，合起来正好是 $N_C = 128$ 个元素），kernel 就把 Tensor Core 里的部分和提升（promote）到 **CUDA Core 的全精度 FP32 寄存器**中，顺手乘上该块的 $s_A[m, b_k] \cdot s_W[b_n, b_k]$ 并做真正的 FP32 累加。在 Hopper 上再借助两个 warpgroup 流水重叠（一组执行 WGMMA，另一组执行 CUDA Core 的缩放累加），既把大 $K$ 累加漂移压低一个数量级，又把离群值牢牢关在 128 通道的笼子里，使得 DeepSeek-V3 全程前反向都能只用精度更高的 **E4M3** 而不再切回 E5M2，相对 BF16 训练损失误差控制在 **0.25%** 以内。

在我们本节的 CPU 实测（[results.json](evidence/runs/cpu/results.json)）中：
- 同样面对第 3 步 `1338.58` 的巨型尖峰，块级缩放把下溢元素从逐 token 的 `368` 个直接打到仅剩 **`1` 个**（6 步总下溢从 `1033` 骤降至 **`6`**，减少 **`172×`**）；
- 在 `K = 4096` 的教学用 14-bit 尾数截断累加对照中，连续窄精度累加的相对 L2 误差为 `0.003350`（`0.335%`），每 `128` 维提升到 FP32 累加后误差骤降至 `0.000117`（`0.0117%`，降低约 **`28.6×`**）。（注：这是 CPU 软件尾数截断教学模型，用于展示截断误差积累规律，不声称等价于 Hopper 硅片逐比特电路。）

## 4. 从原理走到当前代码：TransformerEngine 与 vLLM 源码对照

所有上游源码均于 `2026-12-02T15:23:12+08:00` 从官方仓库 `origin/main` 固定 commit 核验并归档，不混用历史发布版默认行为：

- **NVIDIA TransformerEngine**：`origin/main` commit [`3326e96e83035d66662b6e613cefa70e7087819f`](https://github.com/NVIDIA/TransformerEngine/tree/3326e96e83035d66662b6e613cefa70e7087819f)
- **vLLM**：`origin/main` commit [`16463f0f386fe6260fb6c0c037f28f687c8a122b`](https://github.com/vllm-project/vllm/tree/16463f0f386fe6260fb6c0c037f28f687c8a122b)

### 4.1 TransformerEngine：训练侧怎样落地三种配方与 2 的幂次缩放？

阅读代码前先明确要回答的问题：**TransformerEngine 的 `DelayedScaling`、`Float8CurrentScaling` 和 `Float8BlockScaling` 各自怎样维护缩放状态、处理 `margin` 与 2 的幂次缩放，以及何时强制打开 split accumulation？**

1. **格式定义与默认配方分派**：
   - 在 [`transformer_engine/common/recipe/__init__.py` L25–L60](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/__init__.py#L25-L60)（本地归档 [main-recipe-__init__.py-L25-L60.txt](evidence/upstream/TransformerEngine/main-recipe-__init__.py-L25-L60.txt)）中，`Format.E4M3` 绑定上限 `448`，`Format.E5M2` 绑定上限 `57344`，`Format.HYBRID` 表示前向 E4M3、反向 E5M2。
   - 注意原 `transformer_engine/pytorch/fp8.py` 在该 commit 已标记 `DEPRECATED`，活跃入口已迁至 [`transformer_engine/pytorch/quantization.py` L307–L320](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/pytorch/quantization.py#L307-L320)（[归档](evidence/upstream/TransformerEngine/main-quantization.py-L307-L325.txt)）：`get_default_fp8_recipe()` 在支持 MXFP8 的新硬件（如 Blackwell）默认返回 `MXFP8BlockScaling()`，否则在算力 `>= (12, 0)` 返回 `Float8CurrentScaling()`，而在 Ada／Hopper 上默认返回 `DelayedScaling()`。
2. **Delayed Scaling 的历史滚动与 `margin` 公式**：
   - 核验 [`transformer_engine/common/recipe/delayed_scaling.cu` L31–L155, L259–L311](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/delayed_scaling.cu#L31-L155)（[片段 1](evidence/upstream/TransformerEngine/main-delayed_scaling.cu-L31-L155.txt)、[片段 2](evidence/upstream/TransformerEngine/main-delayed_scaling.cu-L259-L311.txt)）：

```cpp
// TransformerEngine delayed_scaling.cu:L140-L152, L300 (SHA 3326e96e...)
const float scaled_max = fp8_dtype_max(fp8_dtype) * std::pow(2.f, -margin);
// kernel 内在 tid == 0 更新 scale：
if (isfinite(amax) && amax > 0) {
  scale = scaled_max / amax;
} else {
  scale = scale_ptr[bid];
}
if (isinf(scale)) {
  scale = std::numeric_limits<float>::max();
}
updated_scale_ptr[bid] = scale;
```

   - 可以清楚看到：若本步张量全零或出现非有限数，它**保留旧 `scale`** 而不是除零炸出 `Inf`；多卡训练时，[`quantization.py` L763–L819](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/pytorch/quantization.py#L763-L819)（[归档](evidence/upstream/TransformerEngine/main-quantization.py-L763-L819.txt)）将各层 `amax` 拼成一个连续缓冲区执行一次 `all-reduce(MAX)`，再调用融合 kernel 批量更新所有历史与缩放因子。
3. **Current Scaling 与 2 的幂次缩放技巧**：
   - [`current_scaling.cu` L36–L81](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/current_scaling.cu#L36-L81)（[归档](evidence/upstream/TransformerEngine/main-current_scaling.cu-L36-L81.txt)）的 `amax_kernel` 通过向量化读取 + block 规约 + `atomicMaxFloat` 统计全张量当前 `amax`；
   - [`recipe_common.cuh` L17–L57](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/recipe_common.cuh#L17-L57)（[归档](evidence/upstream/TransformerEngine/main-recipe_common.cuh-L17-L57.txt)）里，当启用 `force_pow_2_scales` 时，直接对 FP32 `scale` 执行 `scale_bits &= 0xFF800000`——**一行位与直接清零 23 位尾数**，把放大系数向下取整到最大 $2^k$，从而保证缩放后的最大元素绝不超过 `448`（不会因取整引入新截断）。
4. **Blockwise Scaling 的强约束**：
   - [`recipe/__init__.py` L427–L530](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/__init__.py#L427-L530)（[归档](evidence/upstream/TransformerEngine/main-recipe-__init__.py-L427-L530.txt)）定义 `Float8BlockScaling`：默认 `fp8_format=Format.E4M3`、`x_block_scaling_dim=1`、`w_block_scaling_dim=2`、`grad_block_scaling_dim=1`（即激活与梯度 1D 块、权重 2D 块，且在 [`fp8_block_scaling.cu` L15–L75](https://github.com/NVIDIA/TransformerEngine/blob/3326e96e83035d66662b6e613cefa70e7087819f/transformer_engine/common/recipe/fp8_block_scaling.cu#L15-L75) 固定 `kTileDim = 128`）。
   - 更值得注意的是 `__post_init__` 中的三条硬断言：**`fprop`、`dgrad`、`wgrad` 全部强制 `use_split_accumulator=True`**（与 DeepSeek-V3 的高精度提升思路完全呼应），且默认强制 2 的幂次缩放（仅在 Hopper 上允许 `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` 放宽，文档注释明确写明 Blackwell 及更新架构要求 2 的幂次缩放）。

### 4.2 vLLM：推理侧怎样在 per-tensor、per-token 与 DeepSeek 块级 FP8 之间分派？

接下来看推理引擎要回答的问题：**vLLM 面对不同检查点配置时，怎样在静态／动态 per-tensor、动态 per-token 与 `[128, 128]` 块级 FP8 间选择算子，并在 CUDA 里消除块级量化的二次 HBM 读取？**

1. **配置与 `QuantKey` 自动分派**：
   - 在 [`vllm/model_executor/layers/quantization/fp8.py` L92–L165, L245–L365](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/fp8.py#L245-L365)（[片段 1](evidence/upstream/vllm/main-fp8.py-L92-L165.txt)、[片段 2](evidence/upstream/vllm/main-fp8.py-L245-L365.txt)）中：
     - `Fp8LinearMethod` 明确说明仅使用 `torch.float8_e4m3fn`（推理无反向梯度，无需 E5M2）。
     - 当检查点声明 `weight_block_size`（例如 DeepSeek-V3 的 `[128, 128]`）时，`Fp8Config.__init__` 强制校验 `activation_scheme == "dynamic"`，注册名为 `weight_scale_inv` 的块级权重缩放参数（支持 `float32` 或 `torch.float8_e8m0fnu`），并把激活设为 `GroupShape(1, weight_block_size[0])` 的动态分组量化（对应 [`quant_utils.py` L240–L249](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/quant_utils.py#L240-L249) 的 `kFp8Dynamic128Sym`）。
     - 若为非块级 FP8 检查点，权重走 `kFp8StaticTensorSym`；动态激活在支持 CUTLASS FP8（或 XPU）的硬件上自动优先选择逐 token 量化 `kFp8DynamicTokenSym`，仅在不支持时才回退到全张量动态量化 `kFp8DynamicTensorSym`。
2. **三套量化 CUDA kernel 的访存本质对比**：
   - **全张量动态**（[`csrc/quantization/w8a8/fp8/common.cu` L176–L218](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/common.cu#L176-L218)，[归档](evidence/upstream/vllm/main-common.cu-L176-L260.txt)）：`segmented_max_reduction_strided` 先跑一遍全局 `atomicMaxFloat`，再启动 `scaled_fp8_quant_kernel_strided_dynamic` 第二次读取输入。
   - **逐 token 动态**（同文件 `L220–L259`）：`dynamic_per_token_scaled_fp8_quant_kernel_strided` 每个 CTA 独自用 `cub::BlockReduce` 求出该 token 行的 `block_max` 并立即执行量化写回。
   - **`1×128` 分组块级动态**（[`csrc/quantization/w8a8/fp8/per_token_group_quant.cu` L43–L175](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/per_token_group_quant.cu#L43-L175)，[归档](evidence/upstream/vllm/main-per_token_group_quant.cu-L43-L175.txt)）：

```cpp
// vLLM per_token_group_quant.cu:L67-L74, L86-L92, L127-L130 (SHA 16463f0f...)
// shared memory to cache each group's data to avoid double DRAM reads.
local_absmax = GroupReduceMax(local_absmax);
float y_s = local_absmax / max_8bit;
if constexpr (SCALE_UE8M0) {
  y_s = exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))));
}
// 第二阶段直接从 smem_group 读取，乘倒数 inv_y = 1.0f / y_s 并显式 clamp：
float q = fminf(fmaxf(static_cast<float>(src) * inv_y, min_8bit), max_8bit);
dst = DST_DTYPE(q);
```

   - 注意这里一个极细微的工程细节：为何计算了 `y_s = local_absmax / max_8bit` 还要显式 `fminf(fmaxf(..., min_8bit), max_8bit)`？因为 FP32 除法与乘倒数 `1.0f / y_s` 会产生 1 ULP 舍入误差，可能导致最大元素算出 `448.00003`；显式 clamp 确保不触发非饱和转换溢出。
   - 在 Hopper 块级 GEMM 后端，[`csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh` L25–L75](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh#L25-L75)（[归档](evidence/upstream/vllm/main-scaled_mm_blockwise_sm90_fp8_dispatch.cuh-L25-L75.txt)）使用 CUTLASS 3.x 的 `Sm90BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN, ScaleGranularityK, ...>`，把 `ElementAB = cutlass::float_e4m3_t`、`ElementAccumulator = float` 与块缩放布局一起编入 `CollectiveMainloop`。

### 4.3 生产里最容易踩的跨框架暗坑：`scale` 的乘除方向完全相反！

对比完两份源码，必须单独标红一个在“训练导出 FP8 权重 $\rightarrow$ 推理引擎加载”时高频引发精度崩塌的约定差异：

| 源码位置 | 变量名 | 数学定义 | 量化写法 | GEMM 反量化还原写法 |
| --- | --- | --- | --- | --- |
| TransformerEngine（`delayed_scaling.cu:L141`） | `scale` | $\text{scaled\_max} / \text{amax}$（**放大倍率**） | $x_q = \text{cast}(x \cdot \text{scale})$ | $\hat{x} = x_q \cdot \text{scale\_inv}$（即 $1 / \text{scale}$） |
| vLLM（`common.cu:L249`、`per_token_group_quant.cu:L69`） | `scale`／`weight_scale_inv` | $\text{amax} / \text{max\_fp8}$（**反量化步长**） | $x_q = \text{cast}(x / \text{scale})$ | $\hat{x} = x_q \cdot \text{scale}$ |

两者恰好互为倒数！写检查点转换脚本时，一旦把 TransformerEngine 的 `scale` 当作 vLLM 的 `weight_scale` 直接灌进去，整个权重矩阵就会被错误缩放 $\text{scale}^2$ 倍。

## 5. 工程上怎样选择与验证

### 5.1 四种主流 FP8 缩放方案工程取舍总表

| 维度 | Delayed Scaling（全张量延迟） | Dynamic Per-Token（逐行在线） | Blockwise FP32（`1×128` × `128×128`） | Blockwise UE8M0／MXFP8（2 的幂次块缩放） |
| --- | --- | --- | --- | --- |
| HBM 激活读取次数 | **1 次**（常融合进前序算子） | 近似 **1 次**（单 CTA 行规约，热在 L1／L2） | **1 次**（`1×128` 缓存进共享内存） | **1 次**（片上缓存，硬件原生指令更友好） |
| 缩放元数据体积（相对 FP8 本体） | 几乎为 0（每张量 1 个 FP32） | 极小（每 token 1 个 FP32） | 权重约 `+0.024%`（每 $128^2$ 存 1 个 FP32），激活 `+3.1%`（每 128 存 1 个 FP32） | 激活仅 `+0.78%`（每 128 存 1 个 1-byte E8M0；MXFP8 每 32 存 1 个为 `+3.1%`） |
| 突发尖峰抗性 | **弱**（滞后 1 步必截断，靠 `margin` 换余量会增加下溢） | **强**（零滞后、零截断） | **强**（零滞后、零截断） | **强**（向上取 2 的幂次保证零截断） |
| 通道巨型离群值抗性 | **弱**（全张量共用一把尺） | **中**（隔离 token 间，无法隔离同行通道间） | **极强**（128 通道局部隔离，下溢锐减） | **极强**（仅最大值本身因不对齐 `448` 带来约 $1\%$ 额外相对误差） |
| GEMM 硬件累加路径 | Epilogue 乘标量；Hopper 需注意大 $K$ 内部累加精度 | Epilogue 逐行乘缩放因子；不改主循环 | **改写主循环**：每 $K=128$ 提升到 CUDA Core FP32 累加 | Hopper 走主循环提升；Blackwell 原生硬件块缩放指令直接支持 |
| 适用场景 | 分布平稳、追求低开销的 Ada／Hopper 训练 | 常规 FP8 推理部署（如 Llama／Qwen W8A8-FP8） | 超大规模 MoE／存在巨型离群值的训练与推理（DeepSeek-V3） | Blackwell（SM100+）及下一代原生微缩放硬件栈 |

### 5.2 本机实测 vs 论文硬件报告的边界划分

严格区分两类证据口径，不跨界外推：

1. **本机 CPU 实测（可完全复现，见 [results.json](evidence/runs/cpu/results.json)）**：在 macOS arm64、Python `3.12.16`、PyTorch `2.15.0` CPU 上，使用原生 `torch.float8_e4m3fn` 与 `torch.float8_e5m2` 验证了全部 256 个字节的位级解码／编码、6 步含巨型跨块离群值（稳态 `amax ≈ 148–177`，第 3 步尖峰 `1338.58`）的 6 种缩放配方误差对照，以及 `K = 4096` 教学尾数截断累加对照。
2. **外部论文与源码硬件结论（本机未在 Hopper GPU 上复测吞吐）**：Hopper H800 上 FP8 WGMMA 的 ~14 位有效内部累加精度、大 $K$ 下最高 ~2% 误差、双 warpgroup 重叠掩盖 CUDA Core 提升开销，以及相对 BF16 训练 loss 误差 `< 0.25%`，均引自 DeepSeek-V3 技术报告（arXiv:`2412.19437` §3.3.2），在真实集群上线前需按目标 GPU（H100／H800／B200）与目标模型尺寸自行压测吞吐与精度。

### 5.3 线上排障与验收清单

- **精度突然崩塌（输出全 0 或暴涨几个数量级）**：第一时间核对检查点缩放参数是 `scale` 还是 `scale_inv`（TransformerEngine 与 vLLM 互为倒数）。
- **训练前中期出现 NaN 或 loss 尖峰**：检查是否开启了 `DelayedScaling` 且 `margin=0`、`amax_compute_algo="most_recent"`；打印每层截断计数与梯度 E5M2 是否出现 `±inf`（检查点值超过 `61440`）。
- **推理开启块级 FP8 后长 $K$ 层误差异常**：确认 Hopper 后端确实启用了按 $K=128$ 的高精度累加提升（TransformerEngine 中检查 `use_split_accumulator=True`，vLLM 中确认走了 CUTLASS 3.x blockwise SM90 或 DeepGEMM，而非错误退化到低精度快累加路径）。
- **对比 UE8M0 2 的幂次缩放与 FP32 块缩放**：如果观察到相对 L2 误差从 ~`3%` 轻微涨到 ~`4%`（如本节实验二中 `0.0297` $\rightarrow$ `0.0398`），先检查是否源于最大离群值不再恰好对齐 `448.0` 而落在 `(224, 448]` 区间内；这属于幂次缩放的固有精度代价，而非实现 bug。

## 6. 代码练习

本节两道练习均可在普通 CPU 环境运行，不要求 GPU，起始代码见 [code/exercises.py](code/exercises.py)，运行说明见 [code/README.md](code/README.md)。请先独立实现，再对照参考答案与测试。

### 练习一：纯 Python 位级实现 FP8 E4M3FN 与 E5M2 编解码器

**目标**：在不调用 PyTorch 转换接口的前提下，仅用 Python 标准库（`math`、`struct`）实现 `decode_fp8_byte(byte_val: int, fmt: str) -> float` 与 `encode_fp8_byte(value: float, fmt: str) -> int`。

**输入输出与约束**：
- `byte_val` 必须是 `[0, 255]` 内的 `int`（显式拒绝 `bool` 与越界整数），`fmt` 仅接受 `"e4m3fn"` 或 `"e5m2"`。
- `decode_fp8_byte` 必须正确处理正规数、次正规数、带符号零（`+0.0`／`-0.0`）、`e4m3fn` 的无无穷大编码（`e=15, m=0..6` 为 `256..448`，`0x7F`/`0xFF` 为带符号 NaN）以及 `e5m2` 的 IEEE 无穷与 6 个 NaN 码点。
- `encode_fp8_byte` 必须实现 IEEE 754 最近偶数舍入（ties-to-even），并在溢出边界匹配 PyTorch CPU 行为：`e4m3fn` 对 `|x| >= 448.0`（含 `±inf`）饱和到 `0x7E`／`0xFE`；`e5m2` 对 `|x| >= 61440.0`（含 `±inf`）溢出到 `0x7C`／`0xFC`。

**验收方式**：遍历全部 `256` 个字节与 `1,000+` 个覆盖次正规、正规中点、溢出边界及随机 log-uniform 的 `float32` 数值，与 `torch.float8_e4m3fn`、`torch.float8_e5m2` 逐比特一致，并复现 `[0.05, 1.5, 400.0]` 上 INT8 与 FP8 的误差对照。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py) 中的 `decode_fp8_byte`、`encode_fp8_byte` 与 `compare_fp8_int8_point_errors`，测试见 [code/test_answers.py](code/test_answers.py) 的 `Exercise1CodecTests`。

**关键推导与易错点**：
1. **带符号零与带符号 NaN**：不能用 `x < 0` 判断符号位（`-0.0 < 0` 和 `-nan < 0` 均为 `False`），必须通过 `struct.unpack(">Q", struct.pack(">d", x))[0] >> 63` 直接提取 IEEE 754 符号位。
2. **次正规到正规的进位边界**：例如 E4M3FN 的最大次正规数为 `7 * 2^-9`，最小正规数为 `8 * 2^-9 = 2^-6`。当输入 `7.5 * 2^-9` 按最近偶数舍入时，进位得到 `q = 8`，此时编码不能留在 `e = 0`，而必须进位成最小正规数 `e = 1, m = 0`（`0x08`）。
3. **正规尾数进位触发溢出**：在 E5M2 中，`61440.0 = 1.875 * 2^15` 对应 `e = 30, mant_scaled = 3.5`，最近偶数舍入把尾数进位到 `4`，导致 `e` 进位为 `31` 从而精确触发 `+inf`（`0x7C`）；而在 E4M3FN 中，`e = 15, m = 7` 对应 NaN 码点，因此饱和逻辑必须拦截 `(e > 15) or (e == 15 and m == 7)` 并回落到 `0x7E`（`448.0`）。

**运行命令与实测结果**（记录于 [evidence/runs/unittest.txt](evidence/runs/unittest.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p test_answers.py -v
```
实测 E4M3FN 全部 `256/256` 字节解码、`254/254` 有限码点往返编码，E5M2 全部 `256/256` 字节解码、`248/248` 有限码点往返编码，以及全部 `1,068` 个边界与随机 `float32` 编码点均与 PyTorch `2.15.0` CPU 逐比特零偏差通过。

</details>

### 练习二：在突发尖峰与跨块离群值下对比延迟、动态逐 token 与块级 FP8 GEMM

**目标**：实现 `simulate_fp8_scaling_sequence(...)`，在包含持久通道离群值、安静低幅通道块以及第 3 步突发尖峰的 6 步激活序列（形状 `16×256`，权重 `256×256`）上，使用原生 `torch.float8_e4m3fn` 模拟并对比三种缩放策略（以及可选的 2 的幂次 UE8M0 缩放）。

**输入输出与约束**：
- 支持 `"delayed"`（含 `history_len`、`margin`、`amax_algo`）、`"dynamic_per_token"` 与 `"blockwise"`（`1×128` 激活块 × `128×128` 权重块，显式按 `K=128` 切块做局部乘积再乘块缩放累加到 FP32）。
- 严格校验输入维度、有限性、`block_size` 整除性与全零张量安全处理（不可依赖 `assert`，保证 `python -O` 下校验仍生效）。
- 每步输出 `clip_count`、`clip_rate`、`underflow_count`、`underflow_rate` 与相对 FP32 参考输出的 `output_rel_l2_error`。

**验收方式**：验证块级 `K=128` 切块累加与直接反量化 GEMM 在 `1e-5` 容差内等价；在突发尖峰步验证延迟缩放发生截断且误差远大于在线策略；验证块级缩放大幅削减跨块下溢并取得最低平均相对误差；验证向上取 2 的幂次缩放满足 `pow2_scale >= scale` 且零截断。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py) 中的 `DelayedScalingState`、`blockwise_fp8_gemm_cpu`、`simulate_fp8_scaling_sequence` 与 `simulate_accumulation_promotion`，CLI 导出见 [code/run_answers.py](code/run_answers.py)。

**本机真实 CPU 运行结果**（`activations` 6 步 `amax` 为 `[177.05, 167.48, 148.11, 1338.58, 159.46, 158.02]`，完整 JSON 见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 策略 | 6 步总截断数 | 6 步总下溢数 | 第 3 步（尖峰）相对 L2 误差 | 第 4 步（尖峰后）下溢数与误差 | 第 5 步下溢数与误差 | 6 步平均相对 L2 误差 |
| --- | --- | --- | --- | --- | --- | --- |
| `delayed_max_m0`（`hist=4, m=0`） | `7` | `4,179` | `0.78951`（`78.95%`） | `1,566`（`38.23%`）／`0.06558` | `1,564`（`38.18%`）／`0.06294` | `0.17245` |
| `delayed_max_m2`（`hist=4, m=2`） | `4` | `8,003` | `0.30154`（`30.15%`） | `2,092`（`51.07%`）／`0.08734` | `2,082`（`50.83%`）／`0.08505` | `0.10157` |
| `delayed_recent_m0`（`recent, m=0`） | `9` | `2,804` | `0.82139`（`82.14%`） | `1,566`（`38.23%`）／`0.06558` | `233`（`5.69%`）／`0.03517` | `0.17347` |
| `dynamic_per_token` | `0` | `1,033` | `0.03139`（`3.14%`） | `117`（`2.86%`）／`0.02915` | `114`（`2.78%`）／`0.03137` | `0.03034` |
| `blockwise_1x128_128x128_f32` | `0` | **`6`** | **`0.03100`**（`3.10%`） | **`3`**（`0.07%`）／`0.02924` | **`1`**（`0.02%`）／`0.03013` | **`0.02966`** |
| `blockwise_1x128_128x128_pow2` | `0` | `11` | `0.04425`（`4.43%`） | `3`（`0.07%`）／`0.03742` | `2`（`0.05%`）／`0.04119` | `0.03982` |

**结果中值得深挖的三个工程细节**：
1. **FP32 除法的 1-ULP 误报陷阱**：在线计算 `scale = amax / 448.0` 后，对最大值本身执行 `amax / scale` 可能因 FP32 除法向下舍入 0.5 ULP 而得到 `448.00003`；判定截断事件时须剔除这 1 ULP 的浮点噪声，同时这也正是 vLLM `per_token_group_quant.cu` 在转换前仍做显式 clamp 的直接原因。
2. **`amax_algo="max"` vs `"most_recent"` 的拖尾差异**：第 5 步时，`delayed_recent_m0` 已经恢复到正常缩放（下溢 `233`、误差 `3.52%`），而 `delayed_max_m0` 仍被第 3 步的峰值拖住（下溢 `1,564`、误差 `6.29%`）。
3. **2 的幂次缩放为何误差略高于 FP32 块缩放**：在精确 FP32 缩放下，块内能量最大的离群值永远严格对齐 `448.0`（零舍入误差）；向上取整到 2 的幂次后，最大离群值会落在 `(224, 448]` 的任意位置，触发 E4M3 3 位尾数最高约 `6.25%` 的自身舍入误差，换取的是 1-byte E8M0 存储与 Blackwell 硬件原生支持。

**运行命令**（普通模式与 `-O` 模式均 12 项全通过，CLI 退出码 0）：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p test_answers.py -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir /tmp/fp8-run
```
**硬件验证边界**：上述实验测量的是 CPU 上 FP8 量化与显式分块 FP32 累加的数值行为，不代表 Hopper／Blackwell 上真实 kernel 的执行时延与 Tensor Core 利用率。

</details>

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 同样都是 8 bit，为什么 FP8 E4M3 放弃了 `Inf` 却保留了 `NaN`，且它比 INT8 抗离群值的物理极限在哪里？ | 4 位指数仅 16 档，若按 IEEE 保留整档 $e=15$ 给 Inf／NaN，上限会腰斩到 `240`；放弃 Inf 只留 `0x7F`/`0xFF` 为 NaN 可把上限拉到 `448`，同时仍保留传播异常值的 NaN 能力。E4M3 正规区动态比为 $448/2^{-6}=28{,}672\times$，中等 `10×`～`100×` 离群值不会像 INT8 那样抹平小值；只有跨通道动态比超过 $10^4\sim 10^5\times$ 时才会把安静通道压进次正规区甚至归零。 |
| 实现分析 | 为什么全张量动态 FP8 需要两次 HBM 读取，而 vLLM 的 `1×128` 块级量化和逐 token 量化却能压回一次？块级缩放又为何逼迫 GEMM 主循环改写？ | 全张量 `amax` 必须跨所有 CTA 全局归约（`atomicMaxFloat`）后才能开始转换，必然读两遍 HBM；逐 token 由单 CTA 块内规约完成，`1×128` 分组更只有 256 B，直接缓存在 Shared Memory（`per_token_group_quant.cu`）即可单次读 HBM。块级缩放因子随内积维 $K$ 变化，不能提到求和外在 Epilogue 乘一次，必须每 $K=128$（4 条 Hopper WGMMA）就提升到 CUDA Core 的 FP32 寄存器乘 $s_A \cdot s_W$ 累加，顺带规避了 Hopper WGMMA ~14 位内部累加漂移。 |
| 方案选择 | 给你一台 H800 做大模型推理，再给你一组 H800 做大规模 MoE 训练，分别选哪套 FP8 缩放配方？如果升级到 Blackwell（B200）决策怎么变？ | H800 推理：常规稠密模型优先 vLLM 权重静态 per-tensor + 激活逐 token 动态（零滞后、不改主循环、开销极低）；DeepSeek-V3 类带 `[128,128]` 检查点的 MoE 必须用 `1×128`/`128×128` 块级动态 + CUTLASS SM90／DeepGEMM。H800 训练：分布平稳且吞吐优先可用 `DelayedScaling(HYBRID)`，遇到巨型离群值或 MoE 稳定性压力转向 `Float8BlockScaling(E4M3, use_split_accumulator=True)`。升级 Blackwell 后，硬件原生支持 MXFP8（32 元素 1-byte E8M0 块缩放）与 2 的幂次缩放指令，TE 默认配方也会自动切换到 `MXFP8BlockScaling()`。 |
| 排障验证 | 从 TransformerEngine 导出的 FP8 权重放进 vLLM 推理后 PPL 直接爆炸，怎么在 5 分钟内定位是缩放方向反了、累加精度不够还是溢出截断？ | 第一步核对缩放因子量级与语义：TE 的 `scale = 448 / amax` 通常远大于 `1`（对小权重可达数千），而 vLLM 期望的 `weight_scale`／`weight_scale_inv = amax / 448` 通常远小于 `1`，两者互为倒数；第二步逐层对比单个 Linear 与 BF16 参考输出的余弦相似度与相对 L2 误差，若单层短 $K$ 正常而长 $K$（如 MLP down_proj）偏大，重点检查是否误关了 Hopper split accumulation；第三步统计每层激活的截断率与下溢率，确认静态激活 scale 是否过期或未对敏感层（Embedding／LM Head／MoE Gate／RMSNorm）加到 `ignored_layers`。 |

## 8. 适用范围与延伸

- **本文简化与未验证范围**：本节 CPU 实验覆盖 FP8 位级编解码、三类缩放策略的数值误差与截断／下溢统计，以及教学用 14-bit 尾数截断累加对照；**未在真实 NVIDIA Ada／Hopper／Blackwell GPU 上测量 kernel 吞吐、延迟、TMA 搬运与双 warpgroup 流水重叠效率**，相关硬件行为引自原始论文与固定 commit 源码。
- **常见边界误区**：不要把 TransformerEngine `origin/main` 的默认配方（会按算力切换 MXFP8／CurrentScaling／DelayedScaling）误当作旧稳定版的固定默认；也不要把 E4M3FN 的饱和转换规则套用到遵循 IEEE 溢出的 E5M2 上。
- **后续延伸**：
  - 搞清楚 FP8 的数值格式与三类缩放路径后，下一节 [08.05 量化 GEMM 算子与打包布局](../05-quantized-gemm-kernels-and-layout/README.md) 将深入切开量化 GEMM 内部的权重离线重排、在线反量化融合与算术强度拐点；
  - 而在长上下文推理里，FP8 同样广泛用于压缩 KV Cache，如何把 FP8 缩放因子与 PagedAttention 分页块表和 Prefix Caching 结合将在 [08.06 KV Cache 量化与引擎落地](../README.md) 中展开。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
