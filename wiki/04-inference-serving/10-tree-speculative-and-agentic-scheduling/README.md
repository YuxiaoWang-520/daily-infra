---
title: "多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？"
date: "2026-12-17"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "10"
article_id: "04.10"
topics: [tree-speculative-decoding, medusa, eagle-2, eagle-3, tree-attention, async-scheduling, agentic-serving, kv-offload-on-preemption]
prerequisites: ["04.04", "04.06", "04.09", "13.01"]
source_checked_at: "2026-12-17T11:07:24+08:00"
---

# 多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.10` ｜ 发布日期：`2026-12-17`
> 上一节：[投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？](../09-speculative-decoding-verification/README.md) ｜ 下一节：[面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享](../11-agent-sandbox-tool-use-kv-isolation/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：单链投机解码在多分支语义（如工具名选择、JSON 字段分叉）处一旦猜错第 1 步，后续整条草稿链都会作废。**多分支树状投机解码**把“单链校验”扩成“Tree Attention 拓扑隔离下的整棵候选树并行校验”：通过 EAGLE-2 的路径概率乘积 $V_i=\prod c_j$ 动态剪枝保证连通子集、EAGLE-3 的多层特征融合与 Training-Time Test（TTT）解除特征拟合瓶颈、以及校验后的**非连续 KV 槽位压缩（Slot Compaction）**，在不破坏目标分布无损性的前提下显著拉长单步净产出；但树节点数 $N_{\text{tree}}$ 会成倍放大校验 token 数 $B\cdot N_{\text{tree}}$，使系统在极低并发（例如 48 节点树在合成 14B BF16 模型上 $B=17$）即跌破 $1.0\times$ 加速拐点。进入多轮 Agentic 工具调用场景后，必须进一步把**异步调度占位符、受限语法 `deferred_step` 回退、会话停顿 `safe_frontier` 边界与 `on_preemption` 的 `committed_cap` 截断**串联起来，才能既防止未确认投机槽位污染 KV 卸载池，又在长工具等待期以几十毫秒重载代替秒级全量 Prefill 重算。

---

## 1. 从一个真实场景开始

在 [04.09 投机解码与单链校验](../09-speculative-decoding-verification/README.md) 中，我们已经看到：当单卡并发只有 $B = 1 \sim 8$ 时，用小草稿模型先猜 $\gamma = 4$ 个 token 再让目标模型一次并行校验，可以把受 HBM 带宽卡死的 Decode 加速到 $2.5\times$ 左右。

现在把这套架构搬到一个**多轮 Agentic 编程与检索助手**集群（每轮上下文约 `16K–32K` tokens，开启结构化工具调用 JSON 输出与异步调度），运维监控很快暴露出三个单链模型解释不了的新瓶颈：

1. **高熵分支处单链频繁“一错断全链”**：当模型刚吐出 `{"tool": "` 准备选工具时，候选 `read_file` 与 `grep_search` 概率分别只有 `0.45` 和 `0.35`。单链草稿第 1 位哪怕猜中了概率最高的 `read_file`，也有超过一半的概率被拒绝，后面 3 步草稿全部报废。
2. **异步调度遇上受限语法（Structured Output）反而起气泡**：为了掩盖 CPU 调度开销，引擎开启异步调度（`AsyncScheduler`）提前把下一轮塞进执行队列；可只要请求开启了工具 JSON Schema 语法掩码，下一轮在计算 bitmask 时就会因为上一轮的投机采样结果还没落地而被迫挂起（`deferred_step`）。
3. **工具执行等待期（`1–15 s`）把 HBM 挤爆**：一次会话调用外部代码沙箱或检索 API 要等 `10 s`，这段时间该请求 `32K` 上下文（约 `4 GiB` KV Cache）到底该留在 GPU HBM 里“占着坑位等”，还是直接踢掉重算？如果触发抢占并异步卸载到 Host DRAM，正在异步在途（in-flight）的投机草稿槽位万一被当成已确认前缀写进共享缓存，下一轮回来就会直接算错！

这就引出了本节唯一的主问题：

> **多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样靠 Tree Attention、动态草稿树剪枝与非连续 KV 压缩突破单链接受率天花板，它的 Roofline 计算拐点为何来得比单链更早？当它与异步调度和 Agentic 长上下文工具等待协同时，如何避免语法卡顿与未确认 KV 污染卸载池？**

---

## 2. 先补齐必要基础

要同时打通“树状校验”和“异步 Agentic 调度”，我们不需要凭空记忆系统名词，只需从三个可以亲手数清楚的小问题一步步推演。

### 2.1 为什么“单链押注”不如“多分支树”，而又不能无限制加分支？

先看一个最小概率账本。假设当前上下文刚生成根 token `0`，目标模型对下一个 token 的真实概率分布为 $p = [0.10,\; 0.45,\; 0.35,\; 0.10]$（对应 token `0, 1, 2, 3`）：

- **单链草稿（`topk=1`）**：在深度 `1` 只能放 `1` 个候选（例如 token `1`）。在严格无损采样下，第 `1` 步最多以 $p(1) = 0.45$ 的概率被接受；若后续第 `2` 步条件命中率为 $0.50$，整条链期望接受草稿数为 $0.45 + 0.45 \times 0.50 = 0.675$（加上奖励 token 共 $1.675$ 个）。
- **两分支草稿树（`topk=2`）**：如果在深度 `1` 同时挂上 token `1`（$0.45$）和 token `2`（$0.35$），只要目标分布落入 `{1, 2}` 集合，第 `1` 步就都能命中，第 `1` 步总命中概率立刻从 $0.45$ 跃升至 $0.45 + 0.35 = \mathbf{0.80}$！若 `1` 和 `2` 各自再向下扩展高概率子节点，单次前向校验即可把期望输出推进到 **`2.352`** 个 token（见第 3 节实测）。

自然疑问来了：**既然多挂分支能提高命中率，为什么不把所有分支全挂上去？**

因为目标模型一次并行前向不仅要把这棵树上的所有 $N_{\text{tree}}$ 个节点做线性层 GEMM（总校验 token 数为 $B \cdot N_{\text{tree}}$），还必须维护每个节点的历史上下文隔离与最终的 KV Cache 落盘。一旦并发批量 $B$ 稍微升高，$B \cdot N_{\text{tree}}$ 就会把硬件直接打穿到计算受限区。

### 2.2 静态笛卡尔树（Medusa）vs 动态连通树（EAGLE-2）vs 多层特征融合（EAGLE-3）

业界针对“怎么用最少的树节点 $N_{\text{tree}}$ 换取最高命中率”，经历了三代清晰演进：

1. **Medusa（静态树 + 多解码头，`arXiv:2401.10774v3`）**：
   - 在冻结或联合微调的主干最后一层隐状态上挂 $K$ 个并行 MLP 解码头，第 $k$ 个头预测第 $t+k$ 个 token，各头取 Top-$s_k$ 候选做笛卡尔积组成固定静态树（例如 $s_1=2, s_2=3 \implies 2\times 3 = 6$ 条分支）。
   - **贡献**：首次将图结构注意力掩码引入投机校验（**Tree Attention**），用一次目标前向并行校验整棵候选树。
   - **局限**：① 多个解码头相互独立，忽略了第 $t+2$ 步对第 $t+1$ 步真实采样的强依赖；② 静态树的分支形状写死，在简单确定性语境（如 `return None`）浪费算力，在高不确定语境又覆盖不足；③ 论文 §3.3.1 提出的 **Typical Acceptance**（典型接受）按
     $$p_{\text{original}}(x_{n+k}\mid x_{1:n+k-1}) > \min\Big(\epsilon,\, \delta \exp\big(-H(p_{\text{original}}(\cdot \mid x_{1:n+k-1}))\big)\Big)$$
     截断，在 `temperature > 0` 时是**有损启发式**，不再保证输出严格服从原模型分布。
2. **EAGLE-2（上下文动态草稿树，`arXiv:2406.16858v2`）**：
   - **核心发现（§3）**：草稿自回归头不仅能复用目标模型特征以捕捉条件依赖，其输出置信度 $c_j$ 与真实接受率还具备良好的校准性（well-calibrated）。由于拒绝某个父节点会自动作废整棵子树，一个深层节点 $t_i$ 最终被接受的全局概率近似等于根到该节点路径上所有置信度的乘积（节点价值 $V_i$）：
     $$V_i = \prod_{t_j \in \text{Path}(\text{root}, t_i)} p_j \approx \prod_{t_j \in \text{Path}(\text{root}, t_i)} c_j$$
   - **两阶段动态构树（§4.1–4.2）**：
     - **Expansion（扩展阶段）**：每一步只挑选当前层 $V_i$ 最高的 Top-$k$ 节点，凭借草稿侧的 Tree Attention 在一次草稿前向中同时展开下一层；
     - **Reranking（重排剪枝阶段）**：把所有深度产生的候选节点统一按 $V_i$ 降序排列，截取全局 Top-$m$ 个节点（同分时优先取更浅层节点）组成最终校验树。因为 $c_j \in [0, 1]$ 恒有 $V_i \le V_{\text{parent}(i)}$，**全局 Top-$m$（浅层破平局）天然保证任何选中节点的父节点也一定被选中**，永远构成一棵合法的连通根树！
3. **EAGLE-3（直接预测 Token + 多层融合 + Training-Time Test，`arXiv:2503.01840v3`）**：
   - **痛点**：EAGLE-1/2 强制草稿模型回归目标模型顶层隐状态（feature prediction），既产生多步特征漂移误差，又导致加大训练数据时加速比提早饱和。
   - **改进（§3.1–3.2）**：① 移除特征预测损失，让草稿层直接预测 token 分布；② 从目标模型低、中、高三层抽取特征 $l, m, h \in \mathbb{R}^k$，拼接为 $3k$ 维后经 FC 层融合为 $g \in \mathbb{R}^k$；③ **Training-Time Test（TTT）**：训练阶段模拟多步推理过程，把草稿自身前一步输出特征 $a_{t+j}$ 重新喂回草稿层，并用对角／树状训练掩码消除训练与推理分布偏移。

### 2.3 多分支树校验怎样做到既无损又不需要存整个草稿词表分布？

初学者常误以为“多分支并行校验时，只要分别对每个孩子掷硬币 $u_j < p(d_j)$ 就行了”。我们先用数学证明为什么那样会严重有偏，再看生产引擎（如 SGLang 的 `tree_speculative_sampling_target_only`）如何用 **区间切分 + 拒绝兄弟置零** 做到严格无损。

设当前已确认父节点处目标分布为 $p(x)$，它有 $k$ 个**互异**确定性候选子节点 $D = \{d_1, d_2, \dots, d_k\}$（来自草稿树 Top-$k$ 选择）：

- **常见错误写法（独立掷硬币 + 原分布回退）**：对每个 $j=1\dots k$ 独立检查 $u_j < p(d_j)$，全部不中则直接从 $p(x)$ 采样。此时 $d_1$ 被选中的概率变成了 $p(d_1) + \prod_{j=1}^k (1 - p(d_j)) \cdot p(d_1) > p(d_1)$，所有候选分支被**系统性过采样**！
- **Target-Only 无损树校验（区间顺序扫描）**：
  1. 只掷**一个**随机数 $u \sim \text{Uniform}(0, 1)$，维护累计概率 $S_m = \sum_{j=1}^m p(d_j)$（令 $S_0 = 0$）；
  2. 顺次检查兄弟 $d_1, d_2, \dots, d_k$：只要在某步满足 $u < S_m$（即 $S_{m-1} \le u < S_m$，且 $p(d_m) > 0$），就立刻接受 $d_m$ 并终止本层兄弟扫描，继续下探 $d_m$ 的子树；
  3. 如果所有 $k$ 个兄弟都被拒绝（等价于事件 $u \ge S_k = \sum_{j=1}^k p(d_j)$，发生概率为 $1 - S_k$），就把所有被拒兄弟在残差分布中的权重清零，构造归一化残差分布：
     $$p_{\text{res}}(x) = \begin{cases} 0, & x \in D \\ \dfrac{p(x)}{1 - \sum_{d \in D} p(d)}, & x \notin D \end{cases}$$
     并从 $p_{\text{res}}$ 采样出修正（bonus）token 结束本轮校验。

验证其严格无损性只需两行代数：
- 若 $x = d_m \in D$：$P_{\text{out}}(d_m) = P(S_{m-1} \le u < S_m) + 0 = S_m - S_{m-1} = p(d_m)$；
- 若 $x \notin D$：$P_{\text{out}}(x) = P(u \ge S_k)\cdot p_{\text{res}}(x) = (1 - S_k)\cdot \dfrac{p(x)}{1 - S_k} = p(x)$！

这就解释了一个反直觉的工程事实：**只要兄弟候选互异（如 Top-$k$ 无放回选取）且接受阈值 `threshold_single=1.0, threshold_acc=1.0`，Target-Only 树校验不需要传输或保存 $[B, N_{\text{tree}}, V]$ 的草稿概率分布，就能在数学上严格零偏差还原目标模型！**（一旦开启 `threshold_single < 1.0` 或 `threshold_acc < 1.0`，或同父节点出现重复 token，则无损性立即失效。）

> **边界提示**：若树是由随机采样（**有放回**，可能包含重复或带草稿概率 $q$ 的随机树）生成，如 SpecInfer 等方案，则需每试一个兄弟后把目标分布按残差 $\operatorname{norm}(\max(0, p - q))$ 递推更新。

### 2.4 异步调度与工具等待期 KV 卸载的两个关键术语

- **异步调度占位符（Output Placeholders）**：在异步执行模式（`AsyncScheduler`）下，CPU 准备第 $t+1$ 步批次时，第 $t$ 步的 GPU 采样和投机拒收还没算完。CPU 只好预先把可能产出的 $1 + K$ 个位置先写上占位符 `[-1] * K` 并提前把 `num_computed_tokens` 加上去；等 GPU 第 $t$ 步结果回来后，再把 `num_rejected` 扣回去。
- **抢占时卸载安全边界（`committed_cap` 与 `safe_frontier`）**：在 Agentic 多轮工具调用中，一个请求生成完工具调用 JSON 后并不会结束，而是暂停并保留状态等待下一段输入（`WAITING_FOR_STREAMING_REQ`）。如果此时触发显存抢占并把 KV 溢出到 Host DRAM（`store_trigger="on_preemption"`），系统**只能持久化已经被目标模型确认的 token 范围**（`committed_cap = max(prompt_tokens, num_tokens - 1)`），绝不能把尚未验证的投机草稿槽位或异步占位符写进外部 KV 缓存池！

---

## 3. 用具体例子走一遍

现在我们用一个**手动可复算的 6 节点小例子**（对应 [练习一](code/exercises.py) 和 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 实测），把动态树构造、Tree Attention 掩码、无损校验与非连续 KV 压缩完整走一遍。

### 3.1 动态草稿树与 Tree Attention 拓扑掩码

假设当前已有前缀长度 `prefix_len = 7`（位置 `0..6`），第 7 个已确认根 token 为 `0`（作为树根节点 `idx=0`，深度 `0`，`path_value = 1.0`）。设 `topk = 2, num_steps = 2, max_verify_nodes = 6`。

1. **Expansion（扩展两步）**：
   - 深度 `1`：根 `0` 提出 Top-2 候选：`tok=1`（置信度 `0.45`，`V=0.45`）和 `tok=2`（置信度 `0.35`，`V=0.35`）。
   - 深度 `2`：取当前层 Top-2 节点扩展——节点 `1` 扩出 `(tok=0, c=0.50 -> V=0.225)` 与 `(tok=2, c=0.30 -> V=0.135)`；节点 `2` 扩出 `(tok=1, c=0.60 -> V=0.210)` 与 `(tok=0, c=0.25 -> V=0.0875)`。
2. **Reranking（全局 Top-5 草稿 + 1 根 = 6 节点）**：
   - 全部 6 个候选草稿节点按 `V` 排序：`0.45, 0.35, 0.225, 0.210, 0.135, 0.0875`。截断保留前 5 个草稿节点，丢弃 `V=0.0875`，再按拓扑创建顺序排列得到 `nodes[0..5]`：

| 节点 `idx` | 父节点 `parent_idx` | 深度 `depth` | 分配位置 `position` | `token_id` | 路径价值 `V` | 树内可见集合（`QLEN_ONLY` 行） |
| --- | --- | --- | --- | --- | --- | --- |
| `0`（Root） | `-1` | `0` | `7` | `0` | `1.000` | `{0}` |
| `1` | `0` | `1` | `8` | `1` | `0.450` | `{0, 1}` |
| `2` | `0` | `1` | `8` | `2` | `0.350` | `{0, 2}` |
| `3` | `1` | `2` | `9` | `0` | `0.225` | `{0, 1, 3}` |
| `4` | `1` | `2` | `9` | `2` | `0.135` | `{0, 1, 4}` |
| `5` | `2` | `2` | `9` | `1` | `0.210` | `{0, 2, 5}` |

请特别注意表中两个细节：
- **兄弟共享相同 RoPE 位置**：节点 `1` 与 `2` 的位置都是 `8`，节点 `3, 4, 5` 的位置都是 `9`，从而保证最终无论哪条分支被接受，它的相对位置编码都和普通自回归完全一致。
- **Tree Attention 掩码隔离与压缩**：
  - `FULL_MASK`（$6 \times (7 + 6)$ 布尔矩阵）共占 **`78` 字节**；
  - `QLEN_ONLY` 只存树内 $6 \times 6$ 隔离矩阵（共享前缀默认全可见），占 **`36` 字节**；
  - `QLEN_ONLY_BITPACKING` 把每行 `6` 个布尔位压进 1 个 `uint8`，整批每请求仅占 **`6` 字节**（长上下文大树下可省去数百 MB 掩码填充与显存读写）。

### 3.2 树状无损校验与非连续 KV 槽位压缩

下图串起了这棵 6 节点树从掩码隔离、校验命中 `[0 -> 2 -> 5]` 到非连续 KV 槽位搬移的完整过程（教学逻辑示意图，图源见 [tree-attention-and-kv-compact.mmd](figures/tree-attention-and-kv-compact.mmd)）：

```mermaid
flowchart TB
  subgraph Tree["1. 动态草稿树（Rerank 后 6 节点，prefix_len=7）"]
    N0["idx=0 Root(tok=0)<br/>pos=7 | V=1.000"] --> N1["idx=1 tok=1<br/>pos=8 | V=0.450"]
    N0 --> N2["idx=2 tok=2<br/>pos=8 | V=0.350"]
    N1 --> N3["idx=3 tok=0<br/>pos=9 | V=0.225"]
    N1 --> N4["idx=4 tok=2<br/>pos=9 | V=0.135"]
    N2 --> N5["idx=5 tok=1<br/>pos=9 | V=0.210"]
  end

  subgraph Verify["2. Tree Attention 拓扑隔离与并行校验"]
    M["扁平序列 [0, 1, 2, 3, 4, 5]<br/>QLEN_ONLY 掩码：idx=5 仅看 {0, 2, 5}<br/>兄弟 {1, 2} 互不可见"]
    V["Target-Only 树校验<br/>命中路径 [0 -> 2 -> 5] + bonus"]
    M --> V
  end

  subgraph Compact["3. 非连续 KV 槽位压缩（_finalize_accept_tree_path）"]
    B["校验缓冲区槽位<br/>100:root | 101:b1 | 102:b2 | 103:b1_0 | 104:b1_2 | 105:b2_1"]
    A["压缩至连续前缀<br/>100:root | 101<-102(b2) | 102<-105(b2_1)<br/>释放 103, 104, 105（move_count=2）"]
    B --> A
  end

  Tree --> Verify --> Compact
```

设树校验窗口的 6 个物理 KV 槽位为 `[100, 101, 102, 103, 104, 105]`。当校验路径走通 `idx = [0, 2, 5]`（对应 tokens `[0, 2, 1]`）时：
- 在 [04.09](../09-speculative-decoding-verification/README.md) 的单链校验里，接受的索引必然是连续的 `[0, 1, 2]`，回滚只需把序列长度减掉被拒数即可；
- 但在多分支树里，被接受的槽位 `[100, 102, 105]` 中间夹着被拒绝兄弟的脏槽位 `101, 103, 104`！因此引擎必须先做**非连续槽位压缩**：把 `102`（`kv_b2`）搬到 `101`，把 `105`（`kv_b2_1`）搬到 `102`（`move_count = 2`），然后把尾部 `[103, 104, 105]` 归还物理块池。

我们在同一 6 节点树和合成目标分布 $p_0 = [0.10, 0.45, 0.35, 0.10]$ 上运行 **120,000 次 Monte-Carlo** 验证（见 [results.json](evidence/runs/cpu/results.json)）：

| 校验方式 | Step-1 经验分布 | 相对目标分布 $p_0$ 的 TV 距离 | 平均每轮推进 token 数 | 结论 |
| --- | --- | --- | --- | --- |
| `target_only_lossless`（$T_s=1.0, T_a=1.0$） | `[0.1002, 0.4492, 0.3511, 0.0995]` | **`0.001275`** | **`2.3521`** | 统计精密无损，且比单链单层 `0.45` 命中率显著提升 |
| `relaxed_lossy_threshold`（$T_s=0.30, T_a=0.80$） | `[0.0000, 1.0000, 0.0000, 0.0000]` | **`0.550000`**（严重有偏） | `3.0000` | 放宽阈值后虽然推进拉满，但完全坍缩到高概率草稿分支 |
| `buggy_independent`（独立掷硬币+原 $p$ 回退） | `[0.0361, 0.6100, 0.3176, 0.0364]` | **`0.159950`**（严重有偏） | `2.0385` | 未清零已拒兄弟导致 `{1, 2}` 被过采样到 `0.9275` |

### 3.3 异步 Agentic 调度与工具等待期 KV 卸载协同流

现在把视角切到调度器与显存管理，下图展示了从 `AsyncScheduler` 写入占位符、受限语法 `deferred_step` 阻塞，到工具停顿回退 `safe_frontier` 以及抢占触发 `OnPreemptionStoreHandler` 截断的全流程（教学逻辑示意图，图源见 [agentic-async-spec-preemption-offload.mmd](figures/agentic-async-spec-preemption-offload.mmd)）：

```mermaid
flowchart LR
  S["AsyncScheduler<br/>写入 spec_token_placeholders=[-1]*K<br/>推进 num_computed_tokens"] --> G{"开启 Grammar<br/>受限输出？"}
  G -- "是：pending_structured_output_tokens" --> D["EngineCore.deferred_step<br/>暂缓 sample_tokens 等上一步 token"]
  G -- "否：直接采样" --> E["Worker GPU 并行校验<br/>回传 num_accepted / num_rejected"]
  D --> E
  E --> T{"遇到工具调用停顿<br/>(resumable)？"}
  T -- "是：_handle_stopped_request" --> F["safe_frontier 回退<br/>num_computed_tokens - num_output_placeholders<br/>切入 WAITING_FOR_STREAMING_REQ"]
  T -- "否：继续下一轮 Decode" --> S
  F --> P{"工具等待期遇到<br/>HBM 显存压力？"}
  P -- "未超容（Pin HBM）" --> W["保留 HBM KV 块与槽位<br/>工具返回即直接续算"]
  P -- "触发 _preempt_request" --> O["OnPreemptionStoreHandler<br/>以 committed_cap=max(prompt, num_tokens-1) 截断<br/>异步写入 Host DRAM"]
  O --> R["工具结果返回 StreamingUpdate<br/>async_kv_waiting 异步加载恢复"]
```

---

## 4. 从原理走到当前代码

本节所有源码证据均于 **`2026-12-17`** 实际拉取自官方仓库并固定完整 commit，明确区分 **SGLang（树状校验完整实现）** 与 **vLLM（EAGLE-3 链式实现 + 异步 Agentic 抢占与 KV 卸载主调度）** 的真实代码路径差异，绝不混淆默认分支边界。

### 4.1 SGLang（`a4e165d2`）：动态树重排、Tree Attention 掩码与非连续 KV 压缩

- 固定版本：`sgl-project/sglang` `main` @ [`a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2`](https://github.com/sgl-project/sglang/tree/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2)（本地归档于 [evidence/upstream/sglang/](evidence/upstream/sglang/)）。

#### 问题 1：EAGLE-2 的动态重排在 GPU 上怎么零分配选出连通树并构建 `tree_mask`？

阅读 [`eagle_utils.py#L258-L393`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_utils.py#L258-L393)（本地摘录：[eagle_utils.py-tree-build-and-verify.txt](evidence/upstream/sglang/eagle_utils.py-tree-build-and-verify.txt)）与 [`spec_tree.py#L46-L180`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/kernels/ops/speculative/spec_tree.py#L46-L180)：

1. `organize_draft_results` 把各步扩展出的路径累计得分拼成 `(bs, n * topk)`，调用 `torch.topk(score_list, num_draft_token - 1, dim=-1)` 做全局重排；紧接着调用 **`torch.sort(top_scores_index)`** 把选中的节点恢复到创建先序（确保父节点总在子节点前面）。
2. `build_tree_kernel_efficient` 根据后端支持的 `TreeMaskMode` 选择 `FULL_MASK`（0）、`QLEN_ONLY`（1）或 `QLEN_ONLY_BITPACKING`（2，按节点数自动选 `uint8`/`uint16`/`uint32`），并在 `sgl_build_tree_kernel_efficient_triton` 中为每个 batch 元素反向扫描 `selected_index` 填好：
   - `positions`：`seq_len + depth`；
   - `retrieve_index`：物理校验行到逻辑树节点的映射；
   - `retrieve_next_token` / `retrieve_next_sibling`：用“左孩子-右兄弟”静态数组把树结构编码给后续验证核。
   - **细节优化**：当复用预分配的 `tree_mask_buf` 且采用 `FULL_MASK` 时，若注意力后端不读取未用列（`fill_prefix_mask=False`），代码会跳过可能高达上百 MB 的全张量 `fill_(True)`（L325–L329）。

#### 问题 2：Target-Only 树校验核如何实现无损区间扫描与残差置零？

在 [`eagle_utils.py#L1075-L1150`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_utils.py#L1075-L1150) 中，SGLang 严格区分两条非贪心路径：当 `use_rejection_sampling=True`（需要草稿词表概率分布）时，调用链式的 `chain_speculative_sampling_triton`；当构建树校验且使用 Target-Only 时，调用 [`target_only_sampling.py#L24-L181`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/kernels/ops/speculative/target_only_sampling.py#L24-L181)（本地摘录：[target_only_sampling.py-triton.txt](evidence/upstream/sglang/target_only_sampling.py-triton.txt)）：

- 外层沿命中节点向下推进 `step`，内层沿 `RetriveNextToken` 与 `RetriveNextSibling` 扫描当前节点的所有兄弟：
  - `prob_acc += target_prob`；
  - 若 `coin < prob_acc / threshold_acc` 或 `target_prob >= threshold_single`，接受该兄弟，更新 `cur_row = cur_index` 并记录 `AcceptIndex`；
  - 若被拒，把 `DraftProbs + row_off + draft_token` 写入 `target_prob`（并在 `_target_only_residual` 中对 `first_rejected` 链表上的兄弟显式将残差置 `0.0`，避免跨线程读回脏写！），之后沿 `RetriveNextSibling` 试下一个兄弟。
- 若所有兄弟均被拒，`_target_only_residual` 对 `tl.maximum(q - p, 0.0)` 扫两遍词表（第一遍求归一化分母 `norm`，第二遍按 CDF 反演采样修正 token）。

#### 问题 3：树路径命中后，非连续 KV 槽位怎么收口回主链布局？

在 [`eagle_worker_common.py#L550-L580`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/eagle_worker_common.py#L550-L580)（`_finalize_accept_tree_path`）与 [`spec_utils.py#L850-L902`](https://github.com/sgl-project/sglang/blob/a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2/python/sglang/srt/speculative/spec_utils.py#L850-L902)（`move_accept_tokens_to_target_kvcache`）中：
- `fill_front_out_cache_loc_func` 取每条请求校验窗口最前面的 `num_correct_drafts + 1` 个目标槽位；
- `fill_accept_out_cache_loc_func` 从非连续的 `accept_index` 收集真实命中的物理 KV 槽位；
- `move_kv_cache(tgt_cache_loc, accept_out_cache_loc)` 把分散在树分支上的 KV 页面原地前移到连续前缀，同时 `_compact_accept_to_front` 同步压缩 `predict` 与 `logits_output.hidden_states`，使下游草稿扩展（draft-extend）和 Prefix Cache 提交无需感知树拓扑！

### 4.2 vLLM（`69e14ee4`）：EAGLE-3 链式边界、异步调度占位符与抢占期 KV 卸载

- 固定版本：`vllm-project/vllm` `main` @ [`69e14ee402c54f3d26c2be665f873d40aedbc462`](https://github.com/vllm-project/vllm/tree/69e14ee402c54f3d26c2be665f873d40aedbc462)（本地归档于 [evidence/upstream/vllm/](evidence/upstream/vllm/)）。

#### 问题 4：vLLM 主干实现了 EAGLE-3 吗？它为什么不走多分支 Tree Attention？

核验 [`eagle3_utils.py#L18-L86`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py#L18-L86) 与 [`target_dependent_ar/speculator.py#L142-L175`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L142-L175)：
- vLLM 已完整支持 EAGLE-3 的多层辅助隐状态提取与融合（`set_eagle3_aux_hidden_state_layers` 配置低中高层 ID，`TargetDependentARSpeculator.propose` 执行 `self.model.combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))` 降维），甚至支持跨 PP 流水线把 aux hidden states 传到末级 stage 执行草稿前向。
- **关键架构取舍**：截至 `69e14ee4`（`2026-12-17`），[`vllm/config/speculative.py#L549`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/config/speculative.py#L549) 明确标明当前主干为 **`non-tree speculation`**（非树投机）。vLLM 通过 `CUDA Graph FULL` 模式、动态批量表 `num_speculative_tokens_per_batch_size` 以及并行掩码草稿 `DFlash`／自适应预算 `DSpark` 来换取高并发下的吞吐稳定性，避免在常规在线服务中引入动态 `tree_mask` 构建与非连续 KV 搬移复杂度。

#### 问题 5：异步调度时，投机占位符与工具调用的受限语法怎样交互？

阅读 [`async_scheduler.py#L18-L62`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/async_scheduler.py#L18-L62) 与 [`core.py#L809-L896`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/engine/core.py#L809-L896)：
1. `AsyncScheduler._update_after_schedule` 在主调度后把 `request.spec_token_ids` 设为占位符 `[-1] * num_spec_tokens_to_schedule`，同时把 `request.num_output_placeholders` 加上 `num_sampled_tokens_per_step + cur_num_spec_tokens`（此时尚未拿到 GPU 真算出的 token）。
2. 当请求同时开启 `use_structured_output`（如工具调用 JSON Schema 约束）时，如果存在 `request.num_output_placeholders > 0`，`scheduler_output.pending_structured_output_tokens` 会置为 `True`。
3. 在 `EngineCore.step_with_batch_queue`（L809–L828 与 L874–L895）中，引擎发现 `pending_structured_output_tokens=True` 后**不能**直接调用 `get_grammar_bitmask` + `sample_tokens`（因为状态机还不知道上一步真正接受了哪个 token！），必须把该批次挂入 `self.deferred_step`，直到 `batch_queue` 中共享同一请求的前序步返回、完成语法状态机推进与 `take_draft_token_ids()` 更新，才能补算 bitmask 并提交采样！

#### 问题 6：工具调用等待期如果发生显存抢占并卸载 KV，怎样防止未确认草稿污染外部缓存？

核验 [`scheduler.py#L2066-L2113`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/scheduler.py#L2066-L2113)、[`scheduler.py#L3280-L3306`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/v1/core/sched/scheduler.py#L3280-L3306) 与 [`on_preemption.py#L83-L130`](https://github.com/vllm-project/vllm/blob/69e14ee402c54f3d26c2be665f873d40aedbc462/vllm/distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_preemption.py#L83-L130)（本地摘录：[on_preemption.py.txt](evidence/upstream/vllm/on_preemption.py.txt)）：

1. **工具调用停顿的安全前沿回退（`WAITING_FOR_STREAMING_REQ`）**：当可恢复流式会话在单轮吐出停止符（如工具调用结束）进入 `_handle_stopped_request` 时，先计算
   ```python
   safe_frontier = request.num_computed_tokens - request.num_output_placeholders
   ```
   把尚未确认的异步与投机占位符全部退回，标记 `drop_stale_output = True`，若 `streaming_queue` 暂无新输入则切入 `RequestStatus.WAITING_FOR_STREAMING_REQ`。此时会话仍挂在等待侧并**保留其已分配的 HBM KV 块**（`_holds_kv_blocks` 与 `num_waiting_for_streaming_input` 占住模型槽位）。
2. **显存不足触发抢占与 `on_preemption` 懒溢出**：当新并发进入、HBM 吃紧或主动启用按需溢出策略（`store_trigger="on_preemption"`）调用 `_preempt_request` 时，HBM 块被释放，`num_computed_tokens` 清零并记录 `num_stale_output_tokens`。与此同时，`OnPreemptionStoreHandler.build_store_jobs` 在卸载前执行关键截断（`on_preemption.py#L112-L113`）：
   ```python
   committed_cap = max(req.num_prompt_tokens, req.num_tokens - 1)
   committed_tokens = min(computed_tokens, committed_cap)
   ```
   为什么是 `num_tokens - 1`？因为最近刚采样追加到 `req.num_tokens` 的最后一个 token 的 KV 还没有在下一轮前向中写进 KV Block！加上 `committed_cap` 硬上限后，无论是异步提前推进的 `num_computed_tokens` 还是未确认／被拒绝的投机草稿槽位，都**绝不会被溢出写入 Host DRAM 缓存池**。

---

## 5. 工程上怎样选择与验证

### 5.1 树状投机的 Roofline 算力拐点：为何树越肥大，高并发死得越快？

在 [04.09](../09-speculative-decoding-verification/README.md) 中，合成 14B BF16 模型（有效算力 `512 TFLOP/s`、有效 HBM 带宽 `2560 GB/s`，硬件算术强度拐点 $M^* = 200$ tokens，单遍读权重耗时 $T_{\text{mem}} = 10.9375\text{ ms}$）下，$\gamma=4$ 单链直到 $B = 40$ 才跨过 $M^*$，到 **$B = 115$** 才跌破 $1.0\times$。

换成**多分支树校验**后，每条请求每次校验都要送入 $N_{\text{tree}}$ 个节点，总校验 token 数变为 $M_{\text{tree}} = B \cdot N_{\text{tree}}$。下表摘自练习二 CPU 理论 Roofline 扫描（[results.json](evidence/runs/cpu/results.json)，$N_{\text{tree}} = 48$、5 步 `topk=4`、`draft_param_ratio=0.05`、假设期望产出 `4.2` tokens/步，**属于理论 Roofline 解析估算，非真实 GPU 实测**）：

| 并发批量 $B$ | 总校验 token 数 $48B$ | 校验耗时 / 瓶颈状态 | 5 步草稿耗时 | 有效加速比 | 基线吞吐 (tok/s) | 树校验吞吐 (tok/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | `48` | `10.94 ms` / 访存受限 | `2.73 ms` | **`3.360×`** | `91.4` | `307.2` |
| `4` | `192` | `10.94 ms` / 访存受限 | `2.73 ms` | **`3.360×`** | `365.7` | `1,228.8` |
| `8` | `384` | `21.00 ms` / **计算受限** | `2.73 ms` | **`1.935×`** | `731.4` | `1,415.7` |
| `16` | `768` | `42.00 ms` / 计算受限 | `2.73 ms` | **`1.027×`** | `1,462.9` | `1,502.2` |
| `17`（拐点） | `816` | `44.63 ms` / 计算受限 | `2.73 ms` | **`0.970×`（减速）** | `1,554.3` | `1,507.6` |
| `32` | `1,536` | `84.00 ms` / 计算受限 | `2.73 ms` | **`0.530×`（减速）** | `2,925.7` | `1,549.6` |
| `64` | `3,072` | `168.00 ms` / 计算受限 | `3.35 ms` | **`0.268×`（减速）** | `5,851.4` | `1,568.7` |

对比一目了然：
- `48` 节点大树虽然在 $B \le 4$ 时能跑出 **`3.36×`** 的惊艳低延迟加速，但仅到 $B = 5$（$5 \times 48 = 240 > 200$）就撞上算力墙，到 **$B = 17$** 吞吐便已经反超为负收益；
- 若将树压缩为 `16` 节点（4 步 `topk=2`，假设期望产出 `3.4`），反转点后移到 **$B = 41$**；再进一步退化到 `topk=1` 单链（5 节点）才延后到百级并发。
- **工程铁律**：如果引擎同时启用动态草稿树与高并发连续批处理，**绝不能只调深度 $d$**，必须按当前并发 $B$ 联合收缩 `(draft_steps, topk, max_verify_nodes)`，在中高并发区退化为浅链甚至 `K=0`！

### 5.2 工具调用等待期：Pin 在 HBM vs 抢占重算 vs 抢占按需卸载（`on_preemption`）

在长上下文 Agent 服务中，把请求在工具等待期直接放进 `WAITING_FOR_STREAMING_REQ` 死占 HBM 并非总是正解。借用 [13.01 分级 KV 卸载](../../13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md) 的带宽模型与 Little 定律，给出三个定量判据：

1. **HBM 钉住并发上限（Pin Capacity）**：设单卡可用 KV HBM 为 $C_{\text{hbm}}$，单请求长上下文 KV 体积为 $S_{\text{kv}}(L)$，工具平均等待耗时 $T_{\text{tool}}$、系统会话到达率 $\lambda$：
   $$N_{\text{slots}} = \left\lfloor \frac{C_{\text{hbm}}}{S_{\text{kv}}(L)} \right\rfloor, \qquad T_{\text{tool}}^{\max} \approx \frac{N_{\text{slots}}}{\lambda}$$
   代入 `32K` 上下文（`Llama-3.1-8B` 单请求 `4 GiB`，`60 GB` 可用 HBM $\implies 15$ 槽位），若 $\lambda = 2\text{ req/s}$，当工具等待 $T_{\text{tool}} > 7.5\text{ s}$ 时，在途等待会话就会占满全部 HBM 引发连锁抢占！
2. **加载 vs 重算拐点**：假设 Pinned Host DRAM 有效 PCIe Gen5 带宽 `50 GB/s`，`4 GiB` 加载耗时 **`85.95 ms`**，而 H100 上以 `22,000 tok/s` 重算 `32K` Prefill 耗时 **`1,489.45 ms`**（慢 **`17.3×`**）。只有当远端链路跌到 `2 GB/s`（`2,097 ms > 1,489 ms`）以下时，重算才反超卸载。
3. **五种调度与卸载组合的 CPU 仿真对比**（两波 4 请求、`2048` prompt + `15` 步工具等待、`kv_budget_blocks=320` 紧凑 HBM 场景，见 [results.json](evidence/runs/cpu/results.json)）：

| 仿真配置 | 抢占次数 | 泄露未确认草稿 token | 卸载块数 | 恢复时重算 token | 平均恢复 TTFT | 语法 `deferred_step` 卡顿 |
| --- | --- | --- | --- | --- | --- | --- |
| `pin_ample_hbm`（540 块充裕 HBM） | `0` | `0` | `0` | `0` | `0.50 ms` | `0` |
| `pin_tight_hbm`（紧凑 HBM 无卸载） | `23` | `0` | `0` | `47,464` | **`194.94 ms`** | `0` |
| `offload_guarded`（`on_preemption` + `committed_cap`） | **`4`** | **`0`** | `520` | **`4`**（每请求仅 1 个未落盘尾 token） | **`8.63 ms`** | `0` |
| `offload_unguarded`（关闭 `committed_cap`，260 块压测） | `22` | **`112`（缓存污染！）** | `2,878` | `45,836` | **`259.75 ms`** | `0` |
| `grammar_constrained_async`（开启 JSON 约束） | `4` | `0` | `520` | `4` | `8.63 ms` | **`60` 次**（总步长由 `410 ms` 增至 `455 ms`） |

### 5.3 线上常见排障清单

1. **开了 EAGLE-3 / 树投机，高并发 P99 ITL 反而翻倍**：优先核查线上当前平均并发 $B$ 是否越过 $B \cdot N_{\text{tree}} > M^*$，以及是否正确配置了动态缩容表（vLLM 的 `num_speculative_tokens_per_batch_size` 或 SGLang 收缩 `--speculative-eagle-topk` / `--speculative-num-draft-tokens`）。
2. **异步调度 + 工具调用 JSON 约束，GPU 利用率周期性锯齿**：检查 `EngineCore` 日志或统计中 `pending_structured_output_tokens` 是否频繁触发 `deferred_step`；如果工具参数非常短且固定，可以考虑在工具 JSON 键名阶段保留投机、或在强制长语法段关闭投机以免打断异步流水线。
3. **开启 `OffloadingConnector` 后，多轮工具恢复出现输出乱码或缓存校验失败**：重点核查是否误改了 `store_trigger` 截断上限（`committed_cap`）或未对流式会话执行 `safe_frontier` 回退，以及检查模型是否包含混合 Mamba/线性注意力层（vLLM 当前明确禁止 Mamba 前缀缓存层启用 `store_trigger="on_preemption"`）。

---

## 6. 代码练习

所有代码仅使用 Python 3.12 标准库，在普通 CPU 环境即可完成全量验证；接口定义在 [code/exercises.py](code/exercises.py)，参考实现在 [code/answers.py](code/answers.py)，单元测试在 [code/test_answers.py](code/test_answers.py)。

### 练习一：实现动态草稿树、Tree Attention 掩码、无损树校验与 KV 槽位压缩

**目标**：从零实现 EAGLE-2 两阶段动态树构造、三种 Tree Attention 掩码编码、Target-Only 无损树校验（及错误独立校验对照）以及非连续 KV 物理槽位压缩。

**输入、输出与契约**（接口见 [code/exercises.py](code/exercises.py)）：
1. `build_dynamic_draft_tree(root_token, proposer, topk, num_steps, max_verify_nodes) -> DynamicDraftTree`：每步扩展当前前沿 `V_i` 最高的 Top-`topk` 节点，再在所有草稿节点中按 `(-path_value, depth, creation_order)` 全局重排保留 `max_verify_nodes - 1` 个节点，按先序编号构建父子邻接关系。
2. `build_tree_attention_mask(nodes, prefix_len) -> TreeAttentionLayout`：输出 `positions`（`prefix_len + depth`）、`qlen_mask`（$N\times N$ 祖先隔离矩阵）、`full_mask`（$N\times(\text{prefix\_len}+N)$）、`bitpacked_mask` 与三者的字节体积统计。
3. `verify_tree_lossless(tree, target_probs_per_node, rng, *, mode="target_only_tree", threshold_single=1.0, threshold_acc=1.0) -> TreeVerifyStepResult`：实现严格区间切分 + 零化被拒兄弟残差的 `target_only_tree`，以及错误独立采样的 `buggy_naive_independent_tree`。
4. `compact_accepted_kv_slots(verify_slot_ids, accepted_indices, kv_store) -> KVCompactionResult`：先暂存再搬移，把非连续命中索引 `accepted_indices` 对应的 KV 载荷压缩到 `verify_slot_ids` 最前端并释放尾部空闲槽位，返回 `move_count`。

**验收条件**：
- 重排后的动态树必须满足连通性（对所有 $i \ge 1$ 有 $0 \le \text{parent\_idx} < i$ 且 $V_i \le V_{\text{parent}}$）；兄弟节点在 `qlen_mask` 中必须互不可见。
- 在 6 节点小树上跑 8 万—12 万次 Monte-Carlo，`target_only_lossless`（`1.0/1.0`）相对目标分布 $p_0$ 的 TV 距离须 $< 0.008$，而 `buggy_independent` 与放宽阈值 `0.30/0.80` 的 TV 距离须 $> 0.05$。
- 对 `accepted_indices = [0, 2, 5]` 压缩后，`compacted_slots = (100, 101, 102)`、`freed_slots = (103, 104, 105)` 且 `move_count == 2`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)（[`build_dynamic_draft_tree`](code/answers.py#L190-L236)、[`build_tree_attention_mask`](code/answers.py#L259-L314)、[`verify_tree_lossless`](code/answers.py#L398-L478)、[`compact_accepted_kv_slots`](code/answers.py#L481-L534)），可运行单元测试见 [code/test_answers.py](code/test_answers.py)。

**运行命令**：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```

**实测 CPU 结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)，Python 3.12.16，macOS arm64）**：
- 6 节点树位置：`[7, 8, 8, 9, 9, 9]`；掩码字节数：`FULL_MASK = 78 B`、`QLEN_ONLY = 36 B`、`QLEN_ONLY_BITPACKING = 6 B`；
- 12 万次 Monte-Carlo：`target_only_lossless` 经验分布 `[0.100208, 0.4492, 0.351067, 0.099525]`（`TV = 0.001275`，平均产出 `2.3521`）；`relaxed_lossy_threshold`（`0.30/0.80`）`TV = 0.55`；`buggy_independent` `TV = 0.15995`；
- KV 压缩：`[100, 102, 105] -> [100, 101, 102]`，`move_count = 2`，释放 `[103, 104, 105]`。

**边界条件与常见错误**：
1. **重排破坏树拓扑**：若只取 `topk` 而不保留原创建先序（SGLang 用 `torch.sort`），子节点的索引可能排在父节点之前，导致 `build_tree_attention_mask` 掩码扫描出错；同分时必须以浅层优先破平局。
2. **非连续 KV 压缩覆盖顺序错乱**：例如直接边遍历边覆盖 `kv_store[dst] = kv_store[src]`，若某个 `src` 恰好也是后面某步的 `dst` 会发生数据覆盖丢失，因此必须先暂存源载荷（或按拓扑顺序搬移）。
3. **兄弟同 token 重复计入 `prob_acc`**：若同父节点下出现重复候选 token，`prob_acc` 会把同一概率加两遍破坏无损性，必须在入树前去重并校验。

</details>

---

### 练习二：实现树校验 Roofline 拐点求解与异步 Agentic 工具等待期 KV 卸载仿真

**目标**：定量对比树节点规模对 Roofline 反转批量 $B^*$ 的压缩效应，并模拟在异步调度、受限语法卡顿以及工具等待期显存压力下，`committed_cap` 截断与 `on_preemption` 卸载对吞吐、安全性和恢复延迟的影响。

**输入、输出与契约**（接口见 [code/exercises.py](code/exercises.py)）：
1. `evaluate_tree_verify_roofline(...) -> TreeRooflinePoint` & `find_tree_crossover_batch_size(...) -> int | None`：计算基线单步、树并行校验（$M=B\cdot N_{\text{tree}}$）与 `draft_steps` 步草稿（首步宽度 `1`、后续宽度 `draft_topk`）的耗时与吞吐，定位加速比首次跌破 `1.0` 的临界批量。
2. `simulate_async_agentic_schedule(workloads, config) -> AgenticSimResult`：模拟多波 Agentic 两轮对话 + 工具等待期；当 `grammar_constrained=True` 且启用 `async_scheduling` 时触发 `deferred_step` 卡顿；当触发抢占且 `store_trigger="on_preemption"` 时，校验开启与关闭 `guard_committed_cap` 的泄露与重算后果。
3. `evaluate_tool_wait_breakeven(...) -> ToolWaitPolicyDecision`：联立重载耗时、重算耗时与 Little 定律 Pin 并发窗口 $T_{\text{tool}}^{\max} = \lfloor C_{\text{hbm}} / S_{\text{kv}} \rfloor / \lambda$，给出 `pin_hbm` / `offload_on_preemption` / `recompute_on_preempt` 决策。

**验收条件**：
- 在 14B BF16 合成规格下，`48` 节点树（预期产出 `4.2`）须在 `B = 5` 跨入 `compute_bound` 且在 **`B = 17`** 首次跌破 `1.0×`；`16` 节点树（产出 `3.4`）反转批量须严格大于 `48` 节点树（`B = 41`）。
- 紧凑 HBM（320 块）两波 Agentic 仿真中，`offload_guarded` 须零泄露（`leaked_draft_tokens == 0`）、`recomputed_tokens < 10` 且恢复 TTFT 显著低于 `pin_tight_hbm`；关闭 `guard_committed_cap` 须触发 `leaked_draft_tokens > 0` 并因缓存校验失败退化为全量重算；开启受限语法须观察到 `grammar_deferred_stalls > 0`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)（[`evaluate_tree_verify_roofline`](code/answers.py#L570-L617)、[`find_tree_crossover_batch_size`](code/answers.py#L620-L636)、[`simulate_async_agentic_schedule`](code/answers.py#L894-L947)、[`evaluate_tool_wait_breakeven`](code/answers.py#L950-L992)），单元测试见 [code/test_answers.py](code/test_answers.py)。

**实测 CPU 结果（摘自 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）**：
- Roofline 理论估算：`48` 节点树在 `B=1..4` 保持 `3.360×`，`B=8` 降为 `1.935×`，`B=17` 跌破至 `< 1.0×`；`16` 节点树于 `B=41` 跌破 `1.0×`；
- Agentic 仿真：`pin_tight_hbm` 产生 `23` 次抢占、重算 `47,464` tokens（恢复 TTFT `194.94 ms`）；`offload_guarded` 仅 `4` 次主动抢占卸载 `520` 块、泄露 `0` 个草稿 token、重算仅 `4` 个未落盘尾 token、恢复 TTFT 降至 **`8.63 ms`**；`offload_unguarded` 泄露 `112` 个草稿 token 迫使回退重算 `45,836` tokens；`grammar_constrained_async` 触发 `60` 次 `deferred_step` 卡顿使总耗时由 `410.0 ms` 升至 `455.0 ms`；
- `32K` 工具等待决策：`reload_ms = 85.95 ms` vs `recompute_ms = 1489.45 ms`，`15` 槽位在 `2.0 rps` 下的安全 Pin 上限为 `7.5 s`，因此 `10.0 s` 工具等待给出 `offload_on_preemption`。

**需要额外硬件验证的结论**：本仿真对草稿扩展每步耗时未计入真实 CUDA Graph 捕获切换开销、PCIe 双向并发争用以及 `move_kv_cache` 内核自身延迟；生产环境的树规模预算表与 `kv_offloading_size` 阈值仍需在目标卡型和实际 Agent 流量分布下实测标定。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么 EAGLE-2 在重排（Reranking）时直接取全局路径价值 $V_i$ 最高的 Top-$m$ 个节点，就一定能保证构成一棵连通树，不会出现“子在父不在”的悬空节点？ | 因为每个节点的局部置信度 $c_j \in [0, 1]$，路径乘积 $V_i = V_{\text{parent}(i)} \cdot c_i \le V_{\text{parent}(i)}$。只要在 $c_i = 1.0$ 发生并列时优先选择深度更浅的节点（`(-V_i, depth, creation_order)`），任意被选节点的父节点必然排名更靠前，从而天然保证连通性。 |
| **基础解释** | Target-Only 树校验连草稿概率 $q$ 都不用读，为什么还能保持和原目标模型分布一模一样？什么前提下它会失效？ | 当同父节点下的候选子 token 互异（如 Top-$k$ 无放回选取）且阈值 `threshold_single=1.0, threshold_acc=1.0` 时，顺序扫描 $u < \sum_{j=1}^m p(d_j)$ 把 $[0,1)$ 无重叠地切出了长度为 $p(d_1),\dots,p(d_k)$ 的区间，剩余长度 $1-\sum p(d_j)$ 再从清零了被拒兄弟的残差中采样，精确还原 $p(x)$。一旦开启宽松阈值（`< 1.0`）或同父下有重复 token，无损性即失效。 |
| **实现分析** | SGLang 的 Tree Attention 里 `FULL_MASK`、`QLEN_ONLY` 与 `QLEN_ONLY_BITPACKING` 区别在哪？为什么树校验之后还要调用 `move_accept_tokens_to_target_kvcache`？ | `FULL_MASK` 显式物化了 $Q\times(L+Q)$ 的整段前缀+树掩码，长上下文时每步分配/清零开销大；`QLEN_ONLY` 和 `BITPACKING` 仅编码树内 $Q\times Q$ 隔离关系，并把掩码压到整型位掩码中。因为树校验命中的路径索引（如 `[0, 2, 5]`）在扁平校验窗里不连续，中间夹着被拒兄弟的脏槽位，必须用 `move_kv_cache` 将命中槽位前移压缩并同步紧缩 `hidden_states`，否则后续草稿扩展和 Prefix Cache 无法按连续序列推进。 |
| **实现分析** | vLLM 主干实现了 EAGLE-3 却为什么没有内置多分支树校验？它在工具调用和异步调度场景下遇到了什么新矛盾？ | 截至 `vllm@69e14ee4`，vLLM 主干走的是 `non-tree speculation` 链式路线，用 CUDA Graph FULL、动态 $K$ 查表和并行草稿换取高并发可控性。一旦开启 `AsyncScheduler`，CPU 会提前填 `[-1]*K` 占位符；但工具调用若开了 Structured Output 语法约束，因为算下一个 bitmask 必须依赖上一步真实落地 token，就会触发 `EngineCore.deferred_step` 暂停采样等待前序步完成，削弱异步重叠收益。 |
| **方案选择** | 一个 32K 上下文 Agent 正在等外部工具执行 `10 s`，该用“保留 HBM（`WAITING_FOR_STREAMING_REQ`）”、“直接释放重算”还是“`on_preemption` 卸载到 Host DRAM”？ | 先用 Little 定律算 HBM 可 Pin 窗口 $T_{\text{tool}}^{\max} = \lfloor C_{\text{hbm}} / S_{\text{kv}} \rfloor / \lambda$：未爆容且工具秒级返回时，Pin 在 HBM 恢复零开销；一旦并发与等待时间跨过 $T_{\text{tool}}^{\max}$ 引发频繁抢占，就应采用 `store_trigger="on_preemption"` 仅在被抢占时才把已确认 KV 异步写入 Host DRAM（对比 `32K` 加载 `~86 ms` vs 重算 `~1.5 s`）；只有当外部存储链路带宽过低、加载慢于重算时才放弃卸载直接重算。 |
| **排障验证** | 线上同时开了投机解码、异步调度和 `OffloadingConnector`，如何排查“开启后恢复对话乱码／缓存校验失败”和“中高并发反降速”两个故障？ | ① 乱码／校验失败：检查 `OnPreemptionStoreHandler` 是否按 `committed_cap = max(prompt_tokens, num_tokens - 1)` 截断以及会话暂停时是否做了 `safe_frontier` 回退，同时确认模型是否含 Mamba 混合层（与 `on_preemption` 不兼容）；② 中高并发降速：监控平均批量 $B$、树节点数 $N_{\text{tree}}$ 与 `mean_acceptance_length`，用 $B \cdot N_{\text{tree}} > M^*$ 核对是否过早跨入计算受限区，及时缩小 `topk`／`max_verify_nodes` 或配置动态降 $K$ 曲线。 |

---

## 8. 适用范围与延伸

### 简化假设与未验证边界

- **教学模型简化**：练习二 Roofline 模型沿用 [04.09](../09-speculative-decoding-verification/README.md) 的稠密模型权重主导假设，忽略了 Tree Attention 自身随前缀长度 $L$ 增长的二次访存项、非连续 KV 槽位搬移内核耗时以及 MoE 模型多节点同时激活更多专家权重的额外流量；Agentic 仿真采用离散步长与固定 PCIe 有效带宽，未模拟 Host 内存池碎片与多租户争抢。
- **未执行的实测项**：本机无 NVIDIA GPU，未在真实 GPU 上实测 SGLang `sgl_build_tree_kernel_efficient_triton` / `tree_speculative_sampling_target_only_kernel` 与 vLLM `OffloadingConnector` 的端到端 TTFT／ITL 与显存峰值。
- **引擎演进边界**：SGLang（`a4e165d2`）与 vLLM（`69e14ee4`）均取自 `2026-12-17` 官方 `main` 分支，部分实验性参数（如 `AsyncScheduler`、`store_trigger="on_preemption"`、`max_load_tokens`）仍随主干快速演进。

### 常见误区速览

1. **误区一：“树越高越宽，投机加速就越大”**——`48` 节点树在 $B=17$ 即跌破 $1.0\times$，远早于单链 $K=4$ 的 $B=115$；高并发下盲目挂大树只会把算力烧在被拒分支上。
2. **误区二：“树验证后直接改 `seq_len` 就能回滚 KV”**——树中命中的分支节点索引非连续，必须调用 `move_kv_cache` 将接受槽位前移压缩并同步紧缩隐状态。
3. **误区三：“异步调度加 KV 卸载可以无脑把所有已算块存盘”**——在异步和投机解码下，`num_computed_tokens` 领先于已确认前缀；必须经 `safe_frontier` 与 `committed_cap = max(prompt_tokens, num_tokens - 1)` 截断后才能卸载。

### 前置回顾与延伸阅读

- **前置小节**：[04.04 Continuous Batching 与调度](../04-continuous-batching-scheduling/README.md) · [04.06 Prefix Caching 安全复用](../06-prefix-cache-safe-reuse/README.md) · [04.09 投机解码与单链无损校验](../09-speculative-decoding-verification/README.md) · [13.01 分级 KV Cache 卸载](../../13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md)
- **延伸方向**：进一步结合多机 KV 事件感知路由与弹性扩缩容，可阅读 [12.04 推理集群 KV 路由、扩缩容与成本建模](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) 与 [13.02 分布式 KV Cache 池（Mooncake／LMCache P2P）](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
