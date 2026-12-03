---
title: "KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "06"
article_id: "08.06"
topics: [quantization, kv-cache, fp8, paged-attention, prefix-cache, serving, validation]
prerequisites: ["04.02", "04.03", "08.01", "08.04"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.06` ｜ 发布日期：`2026-12-02`
> 上一节：[量化 GEMM 算子与打包布局](../05-quantized-gemm-kernels-and-layout/README.md) ｜ 下一节：[Blackwell／FP4（NVFP4／MXFP4）与微缩放量化](../07-fp4-nvfp4-mxfp4-microscaling/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在长上下文与高并发 Decode 服务中，即便权重已压到 W4A16，KV Cache 仍同时主导 **HBM 容量上限** 与 **Decode Attention 显存读取带宽**。生产引擎（如 vLLM）在写入路径通过 `reshape_and_cache` 按 `slot_mapping` 将新 token 的 K／V 以 `clamp(x / scale)` 量化进定长分页物理块，在读取路径由 PagedAttention／FlashAttention 借助 `k_descale`／`v_descale` 于寄存器内反量化（`q * scale`）；其中 **FP8 E4M3 + 校准静态 scale（或 per-token-head 动态 scale）** 是兼顾 2× 容量／带宽收益与块表零改动的工程默认甜点，而 4-bit 及更低位宽则必须直面 **Key 通道离群、Value token 尖峰、RoPE 混叠与 Attention Sink** 四重数值约束。上线前不仅要把 KV 格式与校准版本绑定进跨实例 Prefix Cache 命名空间以防静默别名，更不能只看短文本 PPL，而须按“长上下文精确召回 + 分阶段容量／延迟／SLO”闭环门禁验收。

前置知识：[04.02 KV Cache 容量估算与 MHA／GQA／MQA](../../04-inference-serving/02-kv-cache-capacity-gqa/README.md)、[04.03 分页 KV Cache 与块表地址映射](../../04-inference-serving/03-paged-kv-block-table/README.md)、[04.06 Prefix Caching 命中条件与安全隔离](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)、[08.01 量化基础、粒度与误差](../01-quantization-basics-scale-zeropoint/README.md)、[08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设团队已经把一款 70B 级 GQA 模型（`L = 80` 层、`H_kv = 8` 个 KV head、`D = 128`，张量并行 `TP = 8`）的权重压到了 W4A16（含 group scale 平均约 `0.56 byte / param`，整机约 `36.5 GiB`，分摊到 8 张 80 GiB GPU 上每卡仅 **`4.56 GiB`**）。按理说，每张卡还空出超过 `60 GiB` 的 HBM，应该能轻松承接大并发长上下文请求。

然而业务要求支持 **`32,768` token** 上下文、目标并发 **`B = 64`** 时，服务很快触发频繁抢占（preemption）且 Decode 阶段每 token 延迟（ITL）居高不下。把字节账本摊开一算，原因立现：

1. **权重被所有并发请求共享，KV Cache 却按 `B × T` 线性膨胀**。按照 [04.02](../../04-inference-serving/02-kv-cache-capacity-gqa/README.md) 的容量公式，在 `TP = 8` 下每张卡保存 `H_kv / TP = 1` 个本地 KV head；BF16（`b = 2 byte`）下单个 token 跨 80 层在单卡占用的字节数为：
   $$2 \times 80 \times 1 \times 128 \times 2 = 40{,}960\text{ byte} = 40\text{ KiB / token / GPU}$$
   一条 `32,768` token 的请求仅单卡就要吃掉 `1.25 GiB`（8 卡合计 `10 GiB`）。单卡留出 `60 GiB` KV 池，最多只能塞下 **`48` 条** 并发请求，根本装不下 `64` 条！
2. **Decode 阶段的 HBM 读取量完全被 KV Cache 统治**。每生成一个新 token，权重只需从 HBM 读一次（`4.56 GiB / GPU`），可 64 条请求的全部历史 KV 彼此独立、无法跨请求复用，若强行排满 64 条 `32K` 请求，单步 Decode 仅单卡就要读取 `64 × 1.25 = 80.0 GiB` 的 KV——是 W4A16 权重读取量的 **`17.53×`**！

此时，再怎么把权重从 W4 压到 W3 也救不了吞吐；唯一能同时撬动 **并发上限** 与 **Decode Attention 显存读取量** 的杠杆，就是 **KV Cache 量化**。本节聚焦一个贯穿算法、算子与线上服务的唯一主问题：

> **KV Cache 量化怎样与分页块表（PagedAttention）、Prefix Caching 和 Attention 计算无缝结合，又该在上线前如何设计精度与吞吐验收门禁？**

---

## 2. 先补齐必要基础：为什么 Key 与 Value 的量化不能“一刀切”？

很多工程师刚接触 KV 量化时，会自然套用激活量化的直觉：“一个 token 算完 K 和 V，各自找个最大绝对值除以网格上限存下来不就行了？”要看清为什么这在 **FP8** 下勉强可行、但在 **INT4／2-bit** 下会惨败，我们先用一个能口算的小例子把 Key、Value 和 RoPE 拆开数一遍。

### 2.1 一个 4×4 的最小例子：Key 通道离群 vs Value Token 尖峰

假设某一个 KV head 有 `4` 个历史 token（行）和 `4` 个特征通道（列）。在真实大模型中，KIVI（Liu et al., 2024，§3）通过统计 Llama／Falcon／Mistral 的 KV 分布，发现了显著的 **K／V 分布不对称性**：

- **Key Cache（持久通道离群，per-channel outlier）**：不同 token 在极少数固定通道（例如下面第 `0` 列）上持续出现远大于其他通道的幅值：

```text
Key [4 tokens × 4 channels]:
          ch0     ch1    ch2    ch3
tok 0: [ 600.0,   0.8,  -0.5,   1.2 ]
tok 1: [ 620.0,  -0.6,   0.9,  -0.4 ]
tok 2: [ 590.0,   1.1,  -0.8,   0.7 ]
tok 3: [ 610.0,  -0.9,   0.4,  -1.0 ]
```

假设使用 **4-bit 非对称整型量化**（整数格点 `0..15`，共 `15` 个间隔，步长 $\Delta = (\max - \min) / 15$）：
- **如果按 token 量化（per-token，沿行共享一个 $\Delta$）**：对 `tok 0`，范围是 `[-0.5, 600.0]`，步长 $\Delta \approx 40.03$。这意味着 `ch1=0.8`、`ch2=-0.5`、`ch3=1.2` 全都被压缩进同一个整数格点 `0`，三条语义通道的信息瞬间抹平！
- **如果按通道量化（per-channel，沿列共享一个 $\Delta$）**：`ch0` 自己的范围是 `[590, 620]`（$\Delta = 2.0$），而 `ch1` 的范围只有 `[-0.9, 1.1]`（$\Delta = 0.133$），正常通道的精细区分度完整保留。

- **Value Cache（token 级尖峰，per-token spike）**：与 Key 相反，Value 通常没有固定离群列，而是少数关键 token（例如下面 `tok 2`）整条向量的幅值明显大于相邻 token：

```text
Value [4 tokens × 4 channels]:
          ch0    ch1    ch2    ch3
tok 0: [  0.5,  -0.8,   0.6,  -0.4 ]
tok 1: [ -0.7,   0.4,  -0.5,   0.9 ]
tok 2: [ 420.0, -380.0, 510.0, -460.0 ]   <-- 单个 token 整行尖峰
tok 3: [  0.3,  -0.6,   0.8,  -0.5 ]
```

- **如果对 Value 错误采用 per-channel（沿列共享）**：`ch0` 范围被 `tok 2` 拉成 `[-0.7, 420.0]`（$\Delta \approx 28.05$），同组另外三个正常 token（`tok 0, 1, 3`）的 Value 被全部压扁成 `0`！
- **如果对 Value 采用 per-token（沿行共享）**：`tok 2` 自己用大步长（$\Delta \approx 64.7$），而 `tok 0, 1, 3` 各自只需 $\Delta \approx 0.1$，每个 token 都保持低相对误差。

> **一个初学者极易掉进的评估陷阱**：在上面这个 Value 例子里，如果你用**整张张量的全局相对 L2 误差**（$\|\hat{V} - V\|_2 / \|V\|_2$）来评判，反而会看到 per-channel 似乎比 per-token 更小！原因很狡猾：`tok 2` 的模长占了整个 $\|V\|_2$ 的绝大部分，而它在 per-channel 中恰好落在各列 `min`／`max` 端点上（端点量化误差为 `0`），把 `tok 0, 1, 3` 全毁掉造成的误差在全局 L2 里被分母淹没了。我们在练习一的 CPU 实测中也验证了这一现象：per-channel Value 的全局 L2 为 `0.0124`，看似优于 per-token 的 `0.0518`，但**逐 token 平均相对 L2 误差**却从 `5.38%` 恶化到了 **`31.84%`**（恶化近 `6×`）！

### 2.2 第二个自然疑问：RoPE 旋转与 Attention Sink 又捣了什么乱？

既然 Key 想按通道量化，只要在算出最终 Key 之后沿 token 轴分组就行了吗？KVQuant（Hooper et al., 2024，§3.2 & §3.5）指出了两个隐藏杀手：

1. **RoPE 会把离群通道“甩进”配对通道，并随位置剧烈震荡**。
   旋转位置编码（RoPE）在位置 $m$ 对相邻偶数／奇数通道对 $(k_{2i}, k_{2i+1})$ 乘以二维旋转矩阵：
   $$\begin{bmatrix} k'_{2i}(m) \\ k'_{2i+1}(m) \end{bmatrix} = \begin{bmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{bmatrix} \begin{bmatrix} k_{2i} \\ k_{2i+1} \end{bmatrix}$$
   用数字走一遍：设旋转前 `Pre-RoPE` 某对通道恒为 $(k_0, k_1) = (600, 1)$。经过 RoPE 后，在 $m\theta_0 = 0$ 时它是 $(600, 1)$；在 $m\theta_0 = \pi/2$ 时变成 $(-1, 600)$；在 $m\theta_0 = \pi$ 时变成 $(-600, -1)$！原来高度集中的 `[590, 620]`（跨度仅 `30`），经过 Post-RoPE 后被拉扯成了 `[-600, +600]`（跨度暴涨 **`40×`** 到 `1200`！），而且原本安静的通道 $k_1$ 也被污染了。因此 **Pre-RoPE per-channel Key 量化** 的误差远低于 Post-RoPE，但代价是 Attention 读取时必须在线（on-the-fly）补算 RoPE。
2. **Attention Sink（注意力汇点）会放大全局误差**。
   自回归大模型常把极高的 softmax 概率权重（例如 `30% ~ 80%`）持续投向序列开头的极少数 token（尤其是 `pos = 0`）。因为 softmax 共享归一化分母 $\sum_{j=0}^{t} \exp(q\cdot k_j / \sqrt{d})$，一旦开头 sink token 的 Key 或 Value 出现粗糙截断，不仅 sink 自身权重漂移，还会通过分母连带扭曲后面所有内容 token 的注意力分布。因此超低比特方案往往把最开头的 `1 ~ 4` 个 sink token 豁免为高精度。

### 2.3 第三个自然疑问：那为什么生产环境（vLLM）默认首选 FP8，而不是 KIVI 的 2-bit／4-bit？

把上面 KIVI／KVQuant 的约束和 [08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md) 放在一起对比，就能立刻明白原因：

1. **FP8 是非均匀浮点网格，天然扛住通道动态范围差异**：NVIDIA OCP `float8_e4m3fn` 拥有 4 位指数 + 3 位尾数（正常数范围 `[2^-6, 448] = [0.015625, 448.0]`），在覆盖约 `28,672×` 动态范围的同时，处处保持约 `6% ~ 12.5%` 的相对分辨率。同一个 token 里的 `400` 和 `0.5` 在 FP8 下都有各自对应的指数档位，不会像均匀整型 INT4 那样直接把 `0.5` 压成 `0`。
2. **FP8 保持严格逐 token 写入（append-only），不破坏分页块表与 Prefix Caching**：
   - Per-channel Key 量化（如 KIVI）需要把连续 $G$ 个 token 的同一通道凑成一组再计算 `min/max`，因此在 Decode 阶段必须维护一段长度 $R$ 的高精度流式残差缓冲区（residual buffer），等攒满整组 $G$ 再冲刷；这让分页块内部出现“高精度尾区 + 低比特旧区”的混合布局，也使跨请求的块级前缀共享变复杂。
   - FP8 静态 per-tensor／per-head 缩放（以及动态 per-token-head 缩放）在**新 token 到达的当步**即可原地量化写入物理页槽位，零残差缓冲区，完全复用标准 PagedAttention 块表与 FlashAttention 算子！

**但 FP8 也有两个绝不能忽视的雷区**（下文实验会精确复现）：
- **雷区 A（未校准 `scale = 1.0` 导致饱和截断）**：`float8_e4m3fn` 上限仅为 `448.0`（AMD ROCm `float8_e4m3fnuz` 更低，仅 `240.0`）。只要层内 Key 离群通道或 Value 尖峰超过 `448.0`，未校准的 `scale = 1.0` 就会将其直接削平到 `±448.0`！
- **雷区 B（跨头量级悬殊导致 per-tensor 下溢）**：如果 Head 0 的 absmax 高达 `865`（逼迫 per-tensor `k_scale ≈ 1.93`），而 Head 1 整体幅值只有 `~0.01`，除以 `1.93` 后 Head 1 会掉进 E4M3 次正规数（`< 0.015625`）甚至归零；此时改用 **per-head 静态缩放**（每个 KV head 独立一个 scale）即可救回低幅值头。

---

## 3. 用具体例子与图解走一遍端到端数据流

### 3.1 写入、块表复用与读取反量化全链路

下面的流程图展示了 KV Cache 量化与分页块表、Prefix Caching 和 Attention 算子的完整配合（对应独立图源 [figures/kv-cache-quant-flow.mmd](figures/kv-cache-quant-flow.mmd)）：

```mermaid
flowchart TD
    IN["Prefill / Decode 新 token：Q、K、V（BF16 / FP16）"] --> WR["写入算子：reshape_and_cache（按 slot_mapping 寻址物理页）"]
    SC["缩放参数：静态 k_scale / v_scale 或动态 per-(token, head) absmax"] --> WR
    WR -- "q = clamp(x / scale) 转 FP8 / INT4；跳过 slot=-1 padding" --> POOL["分页物理 KV 块池（Block 0..N-1，定长 block_size；含可选 scale 侧表）"]

    REQ["请求 Token 序列 + 多租户 cache_salt"] --> HASH["Prefix Cache 链式哈希：SHA-256(parent_hash, tokens, dtype, scale_policy, version, salt)"]
    HASH -- "格式与校准版本完全一致才命中复用" --> BT["逻辑块表 block_table（logical_block -> physical_block_id）"]
    POOL -. "物理页槽位映射" .-> BT

    BT --> ATTN["Attention 读取：FlashAttention / PagedAttention"]
    POOL -- "按块表聚集读取低比特 KV（Decode HBM 读取量减半）" --> ATTN
    SC -- "k_descale / v_descale 寄存器内反量化 x_hat = q * scale" --> ATTN
    IN -- "当前步 Query" --> ATTN
    ATTN --> OUT["Attention 输出（BF16 / FP16）送入 O_proj 与后续层"]
```

### 3.2 亲手算一遍单个 token 的分页写入与读取反量化

设分页大小 `block_size = 16`，某请求当前生成到逻辑位置 `pos = 21`，逻辑块 `21 // 16 = 1` 映射到物理块 `block_id = 5`，页内偏移 `21 % 16 = 5`，于是调度器给出：
$$\text{slot\_mapping}[t] = 5 \times 16 + 5 = 85$$
若该 batch 为凑齐 CUDA Graph 捕获尺寸在末尾补了 2 个 dummy token，它们的 `slot_mapping` 会被标成 **`-1`**，写入算子看到 `< 0` 必须立刻跳过，绝不能污染物理页。

现在假设有效 token `t` 的某个 Key 分量原始值为 $k = 620.0$（BF16）：
1. **错误做法（未校准，默认 `k_scale = 1.0`）**：
   - 写入：`620.0 / 1.0 = 620.0` → 超过 `float8_e4m3fn` 上限 `448.0` → 饱和截断为 `448.0` 存入 `key_cache[5, 5, ...]`。
   - 读取反量化：`448.0 × 1.0 = 448.0` → **凭空丢掉 `172.0`（相对误差 `27.7%`）**！
2. **正确做法（校准后静态缩放 `k_scale = 865.47 / 448.0 ≈ 1.9318`）**：
   - 写入：`620.0 / 1.9318 ≈ 320.94` → 落入 `E4M3` 正常区间，舍入到最近的 FP8 格点 **`320.0`**（仅 `1 byte`）存入 `key_cache[5, 5, ...]`。
   - 读取反量化：Attention 算子按 `block_table` 读出 `320.0`，乘以 `k_descale = 1.9318` 得到 `618.18`（相对误差仅 **`0.29%`**）！
   - 更妙的是，对于标量静态 `k_scale`／`v_scale`，在缩放点积注意力里还有代数等价性：
     $$\frac{Q \cdot (\hat{K} \cdot s_k)^{\top}}{\sqrt{d}} = \frac{s_k}{\sqrt{d}}\,(Q \cdot \hat{K}^{\top}), \qquad P \cdot (\hat{V} \cdot s_v) = s_v\,(P \cdot \hat{V})$$
     所以支持 FP8 输入的 FlashAttention 后端可以直接在低精度张量核心里做 $Q\hat{K}^{\top}$ 与 $P\hat{V}$，只在 softmax 缩放或输出累加阶段乘以标量 `k_descale`／`v_descale`，无需把整块 KV 在 HBM 中额外反量化一遍！

---

## 4. 从原理走到当前代码：vLLM 源码逐路径拆解

本节全部源码核验均基于本地只读检出的官方 vLLM 仓库（`https://github.com/vllm-project/vllm.git`，分支 `origin/main`，固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，提交时间 `2026-12-02 14:22:14 +0800`，检索时间 `2026-12-02T15:23:12+08:00`）。需要特别说明：**这是核验当日 `main` 主分支实现，不等于历史上所有旧稳定发行版的默认行为**。原始片段与 Apache-2.0 许可证均归档于 [evidence/upstream/vllm/](evidence/upstream/vllm/SOURCE_METADATA.json)。

### 4.1 问题一：引擎加载权重后，怎样决定 `k_scale`／`v_scale` 用校准值、动态值还是回落到 `1.0`？

先看 [`vllm/model_executor/layers/quantization/kv_cache.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/kv_cache.py#L20-L201)（本地归档 [kv_cache.py-L20-L201.txt](evidence/upstream/vllm/kv_cache.py-L20-L201.txt)）。

1. **哨兵初始化（L20–L72）**：`KVCacheScaleParameter` 把每层 Attention 的 `q_scale`、`k_scale`、`v_scale`、`prob_scale` 统一初始化为无效哨兵 **`-1.0`**；如果 checkpoint 中带有离线校准好的 KV 缩放因子，加载权重时会覆写该参数。
2. **后处理分流（`BaseKVCacheMethod.process_weights_after_loading`，L97–L162）**：
   - **分支 1（动态 per-token-head 模式，L99–L104）**：当 `kv_cache_uses_per_token_head_scales(layer.kv_cache_dtype)` 为真（对应 `int8_per_token_head`、`fp8_per_token_head`、`int4_per_token_head`，定义见 [`kv_cache_interface.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/kv_cache_interface.py#L41-L150)），缩放因子会在写入核函数内按 `(token, head)` 实时计算，因此这里只把标量占位符设为 `1.0` 并直接返回。
   - **分支 2（静态 FP8 校准值，L110–L134）**：若 `k_scale > 0` 且 `v_scale > 0`，分别载入（若运行在 AMD `fp8_fnuz` 硬件上还会乘以 `2`，以补偿 `240` 与 `448` 的量程差）；若 checkpoint 里只有单个合并 `kv_scale`，则复制到两侧。
   - **分支 3（静默回落 `1.0` 并打印警告，L118–L122 & L157–L162）**：若 checkpoint 根本没有提供校准 scale（两者仍 `< 0.0`），vLLM 会把 `k_scale`、`v_scale` 设为 **`1.0`**，并仅对非 `e5m2` 类型发出一次性日志告警：

```python
# vllm/model_executor/layers/quantization/kv_cache.py (commit 16463f0f..., L157-L162)
if k_scale == 1.0 and v_scale == 1.0 and "e5m2" not in layer.kv_cache_dtype:
    logger.warning_once(
        "Using KV cache scaling factor 1.0 for fp8_e4m3. "
        "If this is unintended, verify that k/v_scale "
        "scaling factors are properly set in the checkpoint."
    )
```

很多线上故障就源自这里：运维直接加上 `--kv-cache-dtype fp8` 启动，日志里那条 `warning_once` 被启动日志刷过，模型在短 prompt 上看似正常，结果一遇到超 `448` 离群通道的长上下文请求就开始胡言乱语！

### 4.2 问题二：写入分页块时，量化算子到底执行了哪条数学公式，又怎样支持 per-tensor 与 per-head？

追踪到 CUDA 写入内核 [`csrc/cache_kernels.cu`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cache_kernels.cu#L251-L422)（本地归档 [cache_kernels.cu-reshape-and-cache.txt](evidence/upstream/vllm/cache_kernels.cu-reshape-and-cache.txt)）与 FP8 转换工具 [`csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L43-L65)（本地归档 [quant_utils.cuh-scaled-convert.txt](evidence/upstream/vllm/quant_utils.cuh-scaled-convert.txt)）：

1. **缩放方向约定（`quant_utils.cuh` L43–L47 & L231–L243）**：
   - 写入量化：`__nv_cvt_float_to_fp8(__bfloat162float(a) / scale, __NV_SATFINITE, fp8_type)`，即 **除以 `scale` 后饱和截断（`__NV_SATFINITE`）**，超界值不会变成 NaN，而是夹紧在 `±448.0`（E4M3）或 `±57344.0`（E5M2）。
   - 读取反量化：`half_to_float(tmp) * scale`（L63、L122、L178），即 **乘以 `scale`**。
2. **分页寻址与 per-tensor／per-head 统一分发（`cache_kernels.cu` L335–L421 & L984–L989）**：
   - 主机侧 `reshape_and_cache_flash` 检查 `k_scale.numel() == 1 || k_scale.numel() == num_heads`，据此设置 `kv_scale_stride = (k_scale.numel() > 1) ? 1 : 0`。
   - 内核 `reshape_and_cache_flash_kernel` 每个 CUDA block 处理一个 token：读取 `slot_idx = slot_mapping[token_idx]`，若 `< 0` 立即 `return`；否则计算 `block_idx = slot_idx / block_size` 与 `block_offset = slot_idx % block_size`。
   - 当 NHD 布局且 `kv_scale_stride == 0`（per-tensor）时，走最宽向量化拷贝路径；当采用 HND 布局或 `kv_scale_stride == 1`（per-head）时，每个 warp 按 `k_scale[head * kv_scale_stride]` 取出对应 head 的缩放因子完成向量化转换。
3. **动态 per-token-head 的额外元数据侧表（[`triton_reshape_and_cache_flash.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L157-L240)）**：
   - `_reshape_cache_per_token_head` 不依赖离线校准，在写入时对单个 `(token, head)` 向量实时求 `k_scale = max(max(|k_h|) / QUANT_MAX, 1e-6)`，并把 `float32` 缩放因子同步写进配套的 `k_scale_cache`／`v_scale_cache`（形状 `[num_blocks, block_size, num_kv_heads]`）。这彻底省去了离线校准与 `scale = 1.0` 截断风险，代价是每 `(token, kv_head)` 多占 `4 B`（K）+ `4 B`（V）= `8 B` 显存元数据（对 `D = 128` 的 FP8 仅增加 `3.125%` 体积，有效位宽 `8.25 bit`）。

### 4.3 问题三：Attention 读取阶段怎样消费 `k_scale`／`v_scale`，分页显存池容量怎样核算？

1. **FlashAttention 读路径（[`vllm/v1/attention/backends/flash_attn.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/attention/backends/flash_attn.py#L1265-L1283)）**：
   - 写入阶段（L1549–L1558）直接调用 `reshape_and_cache_flash(..., self.kv_cache_dtype, layer._k_scale, layer._v_scale)`。
   - 读取阶段（L1390–L1398）通过 `_descale()` 将 `layer._k_scale`／`layer._v_scale` 扩展（zero-copy `.expand()`）为 `(num_sequences, num_kv_heads)` 的 `k_descale`／`v_descale` 传给 FlashAttention 内核（在 FA4 中若标量 scale 为 `1.0` 甚至直接传 `None` 省去拷贝）。
2. **分页大小与跳层豁免（[`kv_cache_interface.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/kv_cache_interface.py#L456-L523) & [`cache.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/config/cache.py#L296-L307)）**：
   - `AttentionSpec.state_content_size_bytes` 对稠密缓存返回 `(head_size + head_size_v) * get_dtype_size(dtype)`，乘以 `num_heads * num_states` 即单层物理页大小 `page_size_bytes`（若指定对齐或打包格式如 INT4／NVFP4，则通过 `state_content_bytes` 与 `page_size_padded` 计入元数据与填充字节）。
   - vLLM 还提供 `--kv-cache-dtype-skip-layers`（`cache.py` L296），允许将少数对量化高度敏感的层（如首层／末层或局部窗口层）保留为 BF16，其余层用 FP8，从而在损失极少容量的前提下兜底模型精度。

### 4.4 问题四（关键隐患！）：KV Cache 量化与 Prefix Caching 结合时，为什么容易出现“静默别名污染”？

查看 vLLM Prefix Caching 哈希核心 [`vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/kv_cache_utils.py#L88-L110) 与 [`L677-L778`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/kv_cache_utils.py#L677-L778)（本地归档 [kv_cache_utils.py-prefix-hash.txt](evidence/upstream/vllm/kv_cache_utils.py-prefix-hash.txt)），会发现一个极具工程价值的事实：

- 为了支持跨进程／跨节点的 KV 前缀复用（例如 PD 分离、外部 KV 卸载存储），vLLM 在使用密码学哈希 `sha256` 时故意把根种子 `NONE_HASH` 固定为确定性字符串 **`"vllm-none-hash"`**（L90–L105），随后由 `hash_block_tokens` 对 `(parent_block_hash, curr_block_token_ids_tuple, extra_keys)` 做链式哈希；而 `generate_block_hash_extra_keys`（L677–L715）当前只纳入 `lora`、`mm`、`cache_salt`（块 0）与 `prompt_embeds`。
- **单引擎进程内**这没有问题，因为同一进程内所有请求的 `kv_cache_dtype` 和静态 `k_scale`/`v_scale` 完全相同，且不同 KV cache group 通过 `make_block_hash_with_group_id` 附加了 4 字节 `group_id`。
- **但一旦进入跨实例共享 KV 池、灰度升级校准文件或 PD 异构部署**，危险立刻浮现：如果节点 A 用 `fp8_e4m3 + calib-v1` 写入了前缀块，而节点 B 用 `fp8_e4m3 + calib-v2`（或 `fp8_e5m2`！两者同为 1 字节／元素，连字节长度都完全一样！）去查同一个外部前缀缓存，**仅靠 token 链式哈希会 `100%` 误命中**！节点 B 会把 `calib-v1` 的 FP8 字节直接乘上 `calib-v2` 的 `descale`——系统不报错、不崩溃，只静默吐出严重错乱的注意力结果！
- **修复原则**：跨进程／外置 Prefix Cache 必须把规范化的 **KV 格式指纹** `(kv_cache_dtype, scale_policy, scale_version_digest, block_size, layout)`（连同多租户 `cache_salt`）注入块 0 的 `extra_keys` 或外层存储命名空间。由于链式哈希的性质，只要块 0 的哈希变化，整条前缀树上所有后续块都会自动隔离，实现 **零静默别名**，同时同格式同版本请求仍保持 `100%` 复用。

> **教学简化说明**：本节代码练习在 CPU 上用纯 PyTorch 模拟了 `reshape_and_cache_fp8`、分页聚集读取反量化以及链式 SHA-256 块哈希，未包含 GPU 侧 Tensor Core Warp 级内存合并、异步 TMA 预取与 CUDA Graph 调度细节；同时 KIVI／KVQuant 的 INT4 对比采用“量化-反量化”数值仿真以隔离精度影响，不宣称 CPU 仿真耗时代表 GPU 算子吞吐。

---

## 5. 工程上怎样选择与验收？

### 5.1 方案选型对照（理论字节账本 vs 适用边界）

基于练习二中可精确复算的 70B GQA（`L=80, H_kv=8, D=128, TP=8`，单卡 KV 池 `60 GiB`，`block_size=16`，`seq_len=32,768`，`batch_size=64`，W4A16 单卡权重 `4.5635 GiB`）账本（全部为**理论存储与带宽账本**，非 GPU 实测延迟）：

| KV 存储方案 | 有效位宽（量化层／全层） | 单卡字节／token | 单卡 `60 GiB` 可装物理块 | `32K` 最大并发请求数 | `B=64` 单步 KV 读取量（单卡） | KV／权重读量比 | 工程取舍与适用场景 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16（基线） | `16.0 / 16.0 bit` | `40,960 B` | `98,304` | **`48`** | `80.00 GiB` | `17.53×` | 零量化误差；长上下文高并发下最先撞显存与带宽墙 |
| FP8 E4M3 静态（per-tensor／per-head） | `8.0 / 8.0 bit` | `20,480 B` | `196,608` | **`96`**（`2.00×`） | `40.00 GiB` | `8.77×` | **生产首选默认档**；需离线校准 `k/v_scale`，切忌默认 `1.0` |
| FP8 E4M3 静态 + `4` 层 Skip（BF16） | `8.0 / 8.4 bit` | `21,504 B` | `187,245` | **`91`**（`1.90×`） | `42.00 GiB` | `9.20×` | 少量层精度异常时的低代价兜底（仅多耗 `5%` 显存） |
| FP8 per-token-head 动态（`fp32` scale） | `8.25 / 8.25 bit` | `21,120 B` | `190,650` | **`93`**（`1.94×`） | `41.25 GiB` | `9.04×` | 免校准、免疫离群截断与跨头下溢；写入多一次 head 归约与 `+3.125%` 侧表 |
| INT4 非对称 group-64（`fp16 scale + zp`） | `4.5 / 4.5 bit` | `11,520 B` | `349,525` | **`170`**（`3.54×`） | `22.50 GiB` | `4.93×` | 容量与读取量再压近半，但需处理 K／V 不对称、RoPE 与定制解包内核 |
| INT4 非对称 group-32（`fp16 scale + zp`） | `5.0 / 5.0 bit` | `12,800 B` | `314,572` | **`153`**（`3.19×`） | `25.00 GiB` | `5.48×` | 更小分组精度更稳，但元数据占 `1.0 bit/elem`（非名义 `4×` 压缩） |

**什么时候 KV 量化收益会消失，甚至适得其反？**
1. **短上下文 + 小并发（如 `T = 512, B = 4`）**：此时 Decode 读取量仍由模型权重主导，KV 读取占比很小；开启 KV 量化反而引入写入量化与读取反量化指令开销，ITL 可能零收益甚至略增。
2. **Prefill 算力受限请求（超长 prompt + 极短生成）**：Prefill 主要是 GEMM 与 FlashAttention 计算受限；若缺乏原生 FP8 FlashAttention 硬件路径（如 Ampere SM80 无原生 FP8 Tensor Core），写前量化与读时软件反量化会轻微拖慢 TTFT。
3. **块大小与尾块内部碎片**：并发上限取决于 `floor(total_blocks / ceil(seq_len / block_size))`。当大量短请求长度略超块边界（如 `17` token 占 `2` 个 `16`-token 块）时，内部碎片会吃掉一部分理论压缩比。

### 5.2 上线前四层精度与吞吐验收门禁

把 KV Cache 量化推上生产集群前，必须把 **精度门禁** 与 **性能／隔离门禁** 拆开量化验证，严禁用短文本 PPL 或单一全局 L2 误差一票放行：

1. **门禁一：配置与缩放健康度检查（上线前静态门禁）**
   - 核查启动日志中不得出现 `Using KV cache scaling factor 1.0 for fp8_e4m3`（除非明确验证该模型全层 K／V 绝对值远小于 `448` 且无小幅值下溢）。
   - 对校准集（必须覆盖真实业务的长文本、代码、多轮对话与系统提示分布，而非只用随机 token）统计逐层、逐 head 的截断率（目标 `0%` 或 `< 1e-4`）与次正规数占比；若个别层异常，优先启用的排查顺序为：**校准 per-head scale → 换动态 `fp8_per_token_head` → 用 `--kv-cache-dtype-skip-layers` 跳过敏感层**。
2. **门禁二：长上下文与敏感能力回归（绝不只看 WikiText-2 PPL！）**
   - **为什么短文本 PPL 经常漏报**：短序列中注意力集中于近邻 token，微小 Key 点积扰动对下一 token 交叉熵影响甚微；但在 32K–128K 上下文中，长距离检索需要在数万个竞争 key 里精准拉出唯一 needle，且开头 Attention Sink 的轻微漂移会被长链路累积放大。
   - **必测回归集**：
     - **长上下文大海捞针（NIAH / RULER）**：按上下文长度（8K／32K／64K／128K）与深度分位绘制热力图，检查召回率跌幅（通常要求绝对下降 `< 1%`）。
     - **结构化输出与严谨推理**：代码补全（Pass@1）、数学多步推理（GSM8K／MATH）、JSON Schema／工具调用合规率（对极少数 token 的 logit 翻转极其敏感）。
     - **KL 散度／Top-1 一致率**：固定 prompt 集合下对比 BF16 基线与量化 KV 的逐位置 logits KL 散度与贪婪解码首分歧位置。
3. **门禁三：Prefix Caching 隔离与故障演练**
   - 校验单机与外置／PD 分离共享缓存的块键是否包含 `kv_cache_dtype`、`scale_policy`、`scale_version`（校准文件哈希）与 `cache_salt`；模拟灰度切换校准版本或 `e4m3 ↔ e5m2` 回滚，验证 **静默别名数严格为 `0`** 且同版本前缀命中率无退化。
4. **门禁四：拆解式性能与 SLO 验收（区分四类指标，绝不混用）**
   - 在目标 GPU 硬件（注明卡型、驱动／CUDA／vLLM 版本、TP／PP、输入输出长度分布与并发阶梯）上分开验收：
     - **显存容量增益**：实测可用 `num_gpu_blocks` 与抢占率（preemption count）下降幅度；
     - **Attention 读取加速**：固定相同 batch 与上下文长度下对比 Decode 阶段 **ITL P50／P95／P99**（验证带宽减半带来的单步延迟下降）；
     - **Prefill 副作用**：检查 **TTFT P95／P99** 是否因写入量化而越过 SLO 红线；
     - **Goodput（达标吞吐）**：在同时满足 TTFT 与 ITL SLO 的最大 QPS／output tokens/s 拐点上对比 BF16 与 FP8 KV，而不是只看无约束离线最大吞吐。

---

## 6. 代码练习

两道练习均可在普通 CPU PyTorch 环境中直接运行验证；题目契约见 [code/exercises.py](code/exercises.py) 与 [code/README.md](code/README.md)，完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

### 练习一：分页 FP8 KV 读写与非对称 K／V 量化数值对比

**题目要求**：在 [code/exercises.py](code/exercises.py) 中实现以下三个核心函数（输入均为 CPU Tensor，无需 GPU）：
1. `reshape_and_cache_fp8(key, value, key_cache, value_cache, slot_mapping, k_scale, v_scale, *, fp8_dtype=torch.float8_e4m3fn)`：
   - `key`／`value` 形状 `[num_tokens, num_kv_heads, head_dim]`，`key_cache`／`value_cache` 为 NHD 分页缓存 `[num_blocks, block_size, num_kv_heads, head_dim]`（`torch.float8_e4m3fn`）。
   - 严格校验 `k_scale`／`v_scale` 为有限正数且形状为 `()`、`[1]` 或 `[num_kv_heads]`；忽略 `slot_mapping < 0` 的 padding 槽位；拒绝越界槽位。
   - 按 `clamp(x / scale, -fp8_max, fp8_max)` 转换写入 `(slot // block_size, slot % block_size)`，返回有效写入元素的 `(k_clip_ratio, v_clip_ratio)`。
2. `paged_attention_fp8_decode(query, key_cache, value_cache, block_tables, seq_lens, k_scale, v_scale)`：
   - 支持 GQA（`num_q_heads % num_kv_heads == 0`），按 `block_tables` 从非连续物理页收集每条序列的 FP8 K／V，乘以 `k_scale`／`v_scale` 反量化后计算缩放点积注意力，返回 `(output, attn_weights)`。
3. `asymmetric_int4_quant_dequant(tensor, *, axis, group_size, residual_len=0, sink_tokens=0)`：
   - 在 `[seq_len, num_kv_heads, head_dim]` 上实现 4-bit 非对称 min-max 量化反量化：保留开头 `sink_tokens` 与尾部 `residual_len` 为高精度；`axis="per_channel"` 沿 token 轴仅冲刷完整的 `group_size` 分组（余数留在流式残差区）；`axis="per_token"` 沿通道轴分组。

**验收条件**：在含 Key 持久通道离群（`> 448`）、Head 1 低量级、Value token 尖峰（`> 448`）和首 token Attention Sink 的合成 GQA 负载（`seed=42, seq_len=96, block_size=16`）上，通过 `test_answers.py` 中 `Exercise1PagedFP8AndINT4Tests` 的全部 9 项测试（覆盖 `float8_e4m3fn`／`float8_e5m2`、全负 `slot_mapping`、动态 `phys_order` 扩展与精确反量化参考对齐）。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，单测见 [code/test_answers.py](code/test_answers.py)。核心设计要点：
- **写入路径严格对齐 vLLM `cache_kernels.cu`**：先用 `valid_mask = slots >= 0` 过滤 CUDA Graph padding 槽位，再以 `valid_slots // block_size` 与 `valid_slots % block_size` 定位页与偏移；缩放前先校验正性与有限性，截断前统计超限比例，使未校准 `scale = 1.0` 的截断故障可量化观测。
- **流式残差冲刷边界**：对于 `axis="per_channel"`，设 `quant_end = max(sink_tokens, seq_len - residual_len)`，可用长度 `available = quant_end - sink_tokens`，只对 `num_groups = available // group_size` 个完整分组执行沿 token 轴量化；剩余 `available % group_size` 个 token 与尾部 `residual_len` 个 token 一同保持高精度，忠实反映 KIVI Algorithm 1 的冲刷机制。

运行命令：
```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/08-quantization/06-kv-cache-quantization-and-serving/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/08-quantization/06-kv-cache-quantization-and-serving/code/run_answers.py \
  --output-dir /tmp/kv-quant-demo
```

**CPU 实际运行结果（合成负载，非 GPU 大模型基准，原始记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：

| 量化模式 | `k_clip` / `v_clip` | `k_rel_l2` | `k_head_rel_l2`（Head 0 / Head 1） | `v_rel_l2` | `output_rel_l2` | `output_cos_sim` | `sink_weight_err` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fp8_e4m3_uncalibrated_scale_1` | `1.51%` / `0.33%` | `0.318395` | `0.318398` / `0.038406` | `0.296843` | **`2.390449`** | `0.614482` | `0.007562` |
| `fp8_e4m3_calibrated_per_tensor` | `0%` / `0%` | `0.023501` | `0.023502` / **`0.064644`** | `0.027639` | `0.244186` | `0.980674` | `0.002926` |
| `fp8_e4m3_calibrated_per_head` | `0%` / `0%` | `0.023501` | `0.023502` / **`0.026052`** | `0.027638` | `0.244173` | `0.980874` | `0.003331` |
| `int4_naive_per_token_k_per_token_v` | `0%` / `0%` | `0.056610` | `0.056610` / `0.066334` | `0.051808` | **`0.939049`** | `0.343962` | **`0.250028`** |
| `int4_kivi_post_rope_per_channel_k_per_token_v` | `0%` / `0%` | `0.043184` | `0.043185` / `0.051348` | `0.051808` | `0.094858` | `0.996369` | `0.000249` |
| `int4_kvquant_pre_rope_per_channel_k_with_sink` | `0%` / `0%` | **`0.001447`** | `0.001447` / `0.037307` | `0.051780` | **`0.034667`** | `0.999467` | **`0.000125`** |

结果清晰印证了前文的四条核心规律：
1. **未校准 `scale = 1.0` 是灾难**：哪怕只有 `1.51%` 的 Key 元素和 `0.33%` 的 Value 元素超 `448.0` 被截断，Attention 输出相对 L2 误差仍飙升到 `239%`（余弦相似度跌至 `0.614`）；校准后误差骤降近 `10×`。
2. **Per-head FP8 专门拯救低幅值头**：per-tensor 校准下 Head 0 的 `k_scale = 1.9318` 把低幅值 Head 1（`absmax = 0.1029`）压入次正规数区，导致 Head 1 误差 `0.0646`；切换 per-head（Head 1 独立 `k_scale = 0.00023`）后 Head 1 误差直降 **`2.48×`** 至 `0.0261`。
3. **INT4 必须区分 K／V 轴与 RoPE 位置**：朴素 per-token Key 使输出崩溃（`cos_sim = 0.344`，sink 权重漂移 `0.250`）；切换 per-channel Key 后 `cos_sim` 立刻恢复到 `0.996`；进一步在 Pre-RoPE 量化 Key 并保护首 token Sink 后，Key 误差再降 **`29.8×`**（`0.0432 → 0.00145`），输出误差压到 `3.47%`。
4. **Value 不对称性验证**：同一份 Value 张量上，per-token 逐 token 平均相对 L2 误差为 `0.0538`，而 per-channel 恶化到 **`0.3184`**（近 `6×` 恶化）。

**常见错误**：把写入写成 `x * scale` 而读取写成 `q / scale`（与 vLLM 约定相反，极易在接第三方 checkpoint 时出错）；忘记跳过 `slot_mapping == -1` 导致覆写物理页最后一个槽位（Python 负索引静默写到 `key_cache[-1]`！）。

</details>

### 练习二：KV 量化服务容量账本与 Prefix Cache 格式隔离校验器

**题目要求**：在 [code/exercises.py](code/exercises.py) 中实现以下能力：
1. `compute_kv_capacity_ledger(model, spec, *, block_size, kv_pool_bytes_per_gpu, seq_len, batch_size, weight_bytes_per_gpu=0)`：
   - 精确计算单卡 `local_kv_heads = num_kv_heads // tp_size`，区分量化层与 `skip_layers` 未量化层，把分组 scale／zero-point 元数据与页对齐字节计入每块占用。
   - 计算 `total_physical_blocks = kv_pool_bytes_per_gpu // block_bytes_all_layers`、`blocks_per_request = ceil(seq_len / block_size)`、`max_concurrent_requests` 以及单步 Decode 的单卡 KV 读取量与权重量比值。
2. `compute_prefix_block_hashes(token_ids, block_size, *, kv_fingerprint=None, cache_salt="")` 与 `QuantizedPrefixCachePool`：
   - 仅对完整的 `block_size` 块做链式 SHA-256 哈希（忽略未满尾块）；对比 `include_format_in_key=False`（朴素仅哈希 token）与 `include_format_in_key=True`（在块 0 绑定 `KVFormatFingerprint` + `cache_salt`）在跨 `scale_version`、跨 `fp8_e4m3 / fp8_e5m2 / bfloat16` 与跨租户场景下的静默别名次数与同格式命中率。

**验收条件**：通过 `test_answers.py` 中 `Exercise2CapacityAndPrefixIsolationTests` 的全部 6 项测试，验证 70B GQA 账本数字、尾块碎片与 `0` 静默别名隔离。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py) 下半部分。关键细节：
- **为什么有效位宽不等于标称位宽**：INT4 group-64 每个分组包含 64 个元素（`32 B` 载荷）+ FP16 `scale`（`2 B`）+ FP16 `zero_point`（`2 B`）= `36 B`，折合 `4.5 bit/elem`；当 `group_size` 缩到 `32` 时，元数据占比翻倍到 `5.0 bit/elem`，并发容量比名义 `4×` 少了约 `20%`。同样，vLLM 的 `fp8_per_token_head` 为每个 `(token, head)` 附带 `4 B` float32 scale，对 `D = 128` 折合 `8.25 bit/elem`。
- **Prefix Cache 隔离实测结果（原始记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：
  - `prompt_a` 含 53 个 token（3 个完整 `16`-token 块 + 5 个不缓存尾 token），先以 `fp8_e4m3 + calib-v1 + tenant-A` 写入 3 块：
    - **朴素仅哈希 token（`include_format_in_key=False`）**：换用 `calib-v2`、`fp8_e5m2` 或 `bfloat16` 查询时，全部出现 **`3 / 3` 静默格式别名（`silent_format_aliases = 3`）**！
    - **格式指纹绑定块 0（`include_format_in_key=True`）**：同格式同校准版本的 2 块共享前缀请求命中 **`2 / 2`**（`silent_format_aliases = 0`）；跨校准版本 `calib-v2`、跨 `fp8_e5m2`、跨 `bfloat16` 与跨租户 `tenant-B` 的命中与别名均为 **`0`**，且缓存池安全隔离存储了 `16` 个独立物理块。
- **需要额外 GPU 验证的边界**：本练习精确核算了显存字节、物理块并发上限与哈希隔离逻辑，但无法在 CPU 上直接给出真实 H100／B200 集群的 ITL 延迟降幅、FlashAttention 算子利用率或长上下文大模型下游任务准确率，这些必须在目标 GPU 上按第 5.2 节门禁实测。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 权重已经量化到 W4A16 了，为什么长上下文高并发时还要量化 KV Cache？Key 和 Value 在低比特量化时有什么本质差异？ | 权重跨请求共享，KV Cache 随 `B × T` 线性膨胀；70B GQA `TP=8` 在 `32K, B=64` 下 BF16 KV 单步读取 `80 GiB/GPU`，是 W4A16 权重读量的 `17.5×`，同时锁死并发容量。Key 存在持久固定通道离群（且被 RoPE 按位置混合），低比特更适合 per-channel（最好 Pre-RoPE）；Value 主要是 token 级尖峰，更适合 per-token，否则一个尖峰 token 会压扁同组所有正常 token。 |
| **实现分析** | vLLM 中 `reshape_and_cache` 与 FlashAttention 是怎样配合 FP8 KV Cache 的？如果 checkpoint 里没提供 `k_scale`/`v_scale` 会发生什么？ | `BaseKVCacheMethod` 将 `k_scale`/`v_scale` 初始化为哨兵 `-1.0`；加载后若缺失校准值，静态 FP8 路径会静默回落到 `1.0` 并打印一次 `warning_once`。写入时 `reshape_and_cache_flash_kernel` 通过 `slot_mapping` 跳过 `-1` padding，按 `clamp(x / scale)` 饱和转 FP8（支持 per-tensor `[1]` 与 per-head `[num_kv_heads]`）；读取时 `FlashAttentionImpl` 将其扩成 `k_descale`/`v_descale` 传给内核做 `q * scale`。若使用 `scale = 1.0` 且存在超 `448.0` 的离群值，会直接饱和截断导致输出失真。 |
| **方案选择** | 线上要在 `fp8_e4m3` 静态、`fp8_per_token_head` 动态与 KIVI／INT4 之间选型，怎么权衡？为什么 vLLM 生产默认首选 FP8？ | 静态 FP8 零每 token 元数据、直接对接 FlashAttention FP8 路径，容量／带宽立享 `2×`，但依赖覆盖业务分布的校准集；若业务分布漂移剧烈或跨头量级悬殊，`fp8_per_token_head` 仅多 `3.125%` 显存（`8.25 bit`）即可彻底免校准；INT4 能把容量再翻近倍（有效 `4.5 ~ 5.0 bit`），但 per-channel Key 需要流式残差区或 RHT 预旋转及定制读取内核，破坏通用 FlashAttention 与分页简洁性，只应在显存成为绝对硬瓶颈且通过长上下文回归门禁后才启用。 |
| **排障验证** | 上线 FP8 KV Cache 后，短文本测试与 WikiText-2 PPL 几乎没变，但线上长文档摘要和跨节点 Prefix Cache 偶发胡言乱语，怎么定位？ | 拆两条线排查：（1）**数值精度线**：先查日志是否回落到 `k/v_scale = 1.0` 发生超 `448` 截断，或 per-tensor 压垮了低幅值 head；再跑 32K–128K NIAH／RULER 与 Attention Sink 敏感度诊断，必要时切 per-head／动态 `fp8_per_token_head` 或用 `--kv-cache-dtype-skip-layers` 豁免敏感层。（2）**前缀缓存隔离线**：检查跨进程／外部 KV 存储（如 LMCache、PD 分离）的块哈希是否只含 token 而未绑定 `kv_cache_dtype` 与校准版本哈希——若不同缩放版本或 `e4m3`/`e5m2` 复用同一物理块字节，会引发无报错的静默数值错乱。 |

---

## 8. 适用范围与延伸

### 简化假设与证据边界
1. **估算与实测严格分离**：第 1 节与第 5.1 节的 70B GQA 容量与读取量表格属于精确字节账本（理论估算）；练习一的精度与误差数字来自本地 macOS arm64 CPU 上 PyTorch `2.15.0` 的 `float8_e4m3fn` 与 INT4 合成负载实测，不直接等同于特定大模型在真实 GPU 集群上的端到端准确率或吞吐增益。
2. **版本边界**：源码追踪固定于 vLLM `origin/main` commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（`2026-12-02`）；其中 `fp8_per_token_head`、`int4_per_token_head`（带随机 Hadamard 变换 RHT）与 `nvfp4` 等均为近期主干能力，旧版本稳定发行版可能仅支持静态 `fp8`／`fp8_e5m2`。
3. **未覆盖范围**：本节以标准 GQA／MHA 分页 KV Cache 为主，未展开 DeepSeek MLA（潜向量压缩缓存 `fp8_ds_mla`／`nvfp4_ds_mla`）及混合 Mamba 状态缓存的量化细节；亦未实测 Hopper／Blackwell GPU 上的原生 FP8 FlashAttention3／4 微基准。

### 常见误区速查
- 误区 1：“加个 `--kv-cache-dtype fp8` 不校准也能无损上线。”→ 默认 `scale = 1.0` 会在 `|x| > 448` 时直接截断（ROCm `fnuz` 在 `240` 即截断）。
- 误区 2：“INT4 KV Cache 一定省 `4×` 显存。”→ 计入 group scale／zero-point（`4.5 ~ 5.0 bit`）、残差缓冲区 $R$ 与 skip layers 后，实际通常在 `3.0× ~ 3.5×`。
- 误区 3：“Prefix Cache 只按 token 序列哈希就足够安全。”→ 跨实例共享或灰度更新校准参数时，缺少 KV 格式与校准版本绑定会导致静默反量化错乱。
- 误区 4：“WikiText-2 PPL 只涨了 0.05，说明 KV 量化没问题。”→ 必须补做长上下文 NIAH／RULER、代码／工具调用回归与分阶段 TTFT／ITL／Goodput 验收。

### 延伸方向
至此，第 8 章（`08.01 → 08.06`）已走完从量化数学基础、离群值缓解、权重量化、FP8 缩放、融合量化 GEMM 到 KV Cache 量化与服务落地的全链路。进一步深入时，可结合 **MLA 潜空间压缩与 FP8／FP4 KV 联合存储**、**PD 分离场景下的低比特 KV 跨机传输压缩**，以及 **Blackwell NVFP4 硬件块缩放 Attention 算子** 继续演进。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
