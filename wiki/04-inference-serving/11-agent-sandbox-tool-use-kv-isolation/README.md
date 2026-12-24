---
title: "面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享：如何同时解决跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用？"
date: "2026-12-21"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "11"
article_id: "04.11"
topics: [agent-sandbox, tool-use, prefix-cache-isolation, cache-salt, promptpeek, continuum-ttl, cacheblend, intentkv]
prerequisites: ["04.06", "04.10", "12.04", "13.02"]
source_checked_at: "2026-12-21T11:04:28+08:00"
---

# 面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享：如何同时解决跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.11` ｜ 发布日期：`2026-12-21`
> 上一节：[多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？](../10-tree-speculative-and-agentic-scheduling/README.md) ｜ 下一节：[推理 Engine 量化与投机采样协同调度](../12-quantized-kv-and-speculative-coscheduling/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在多租户、多分支的 Agent 沙箱与 Tool-Use 场景下，经典静态 Prefix Caching 会同时在**隔离性、生命周期与局部修改**三处失守。工程上需要三层协同：① **用 `cache_salt` 划清信任域边界**——vLLM 只在第 `0` 块注入盐值并靠链式 SHA-256 传染整条前缀，SGLang 用 `RadixKey((extra_key, cache_salt), plain)` 分区并允许同盐沙箱零拷贝分支复用，从而阻断 NDSS 2025 *PROMPTPEEK* 的服务序与 TTFT 侧信道，同时必须堵住 **Suffix Decoding 共享语料库**与 **`KVEvents` 未隔离广播**两条旁路；② **用效用最优 TTL 管理工具暂停期**——按 Continuum 效用公式 $\tau^* = \arg\max_\tau \mathcal{P}(\tau, f)(\mathcal{T}\cdot\eta + \mathsf{Prefill\text{-}Reload}) - \tau$ 决定是否在 HBM 中短期 Pin 住 KV，并以“最晚到达时间降序抢占”避免全内存被 Pin 死锁；③ **按上下文变更类型选择三条局部失效复用路径**——对前文顺序不敏感的片段用 LMCache `reorder.plan` 凑回前缀、对夹杂变化后的共享块用 CacheBlend 滚动哈希 + Re-RoPE + 约 `15%` HKVD 选择性重算、对必须保留 Radix 前缀树的会话内剪枝则用 IntentKV 的**哨兵死槽 $s^\dagger$（$\mathbf{K}=-10^4\mathbf{1}_D,\;\mathbf{V}=\mathbf{0}_D$）**替代物理前移紧缩。

---

## 1. 从一个真实场景开始

在 [04.06 前缀缓存安全复用](../06-prefix-cache-safe-reuse/README.md) 中，我们建立了单一信任域、只追加（append-only）前缀下的块哈希复用模型；在 [04.10 树状投机解码与异步 Agentic 调度](../10-tree-speculative-and-agentic-scheduling/README.md) 中，我们解决了投机解码未确认槽位在 `on_preemption` 卸载时的安全截断问题。

现在，把这套推理底座部署到一个**企业级多租户 Coding Agent 沙箱平台**（例如同时承载成百上千个隔离容器沙箱：每个用户在沙箱内执行 `bash`／`pytest`／代码编辑，还会把一个复杂任务分叉成 4 个子 Agent 沙箱并行试错）：

1. **沙箱代码执行隔离了，推理 KV 却成了跨租户偷窥窗口**：容器与文件系统彼此隔离，但所有请求共用同一套 vLLM／SGLang 推理集群并开启了 Automatic Prefix Caching（APC）。如果租户 B 能猜出租户 A 正在调用的私有 API Key 或提示词模板前缀，哪怕模型输出本身完全正常，只要测量 TTFT 延迟或利用 Longest-Prefix-Match（LPM）排队顺序反转（NDSS 2025 *PROMPTPEEK*），就能逐 token 反推出租户 A 的输入。反过来，如果粗暴地完全关闭 APC，同一个用户分叉出来的 4 个子沙箱又得把 `32K` 仓库背景重复 Prefill 四遍！
2. **工具调用等待期一到，`ref_cnt` 归零就立刻被逐出**：一个 Agent 请求生成 `run_pytest` 工具调用后离开推理引擎去沙箱跑 `0.5 s` 测试。传统调度器一看该请求不在运行队列、引用计数归零，就将其 KV 放进空闲驱逐队列；`0.5 s` 后测试输出一回来，前缀早已在排队压力下被踢掉，只能全量重算；可如果无脑永久 Pin 住正在等工具的请求，只要高并发沙箱同时占满 HBM 并等待分配“工具返回块”，整个引擎就会陷入**死锁**。
3. **多轮工具返回一改一删，整条前缀链雪崩失效**：第 2 轮工具返回了 `6K` 冗长编译日志，如果第 3 轮为了省上下文把这段日志摘要、删剪或移到后面；或者不同子沙箱在 `[共享代码库 8K]` 前面拼接了各自不同的 `[报错摘要 512 tokens]`——由于因果自注意力与链式哈希依赖前文，哪怕只改了中间 `1` 个 token，经典 Prefix Caching 在该位置之后的所有块哈希全部失效，命中率瞬间归零。

这就引出了本节唯一的主问题：

> **面向 Agent 沙箱与 Tool-Use 的多轮推理，怎样在用 `cache_salt` 隔离跨租户侧信道并保留同沙箱分支复用的同时，通过带死锁保护的 TTL 策略度过工具执行暂停期，并在上下文发生剪枝、乱序或局部变更时用非前缀融合与保位置剪枝挽回 KV Cache 复用？**

---

## 2. 先补齐必要基础

在进入具体引擎源码与算法公式之前，我们先把三个容易混淆的核心概念与“从零可数”的直觉建立起来。

### 2.1 沙箱隔离的两个层面：执行面隔离 vs. 推理状态隔离

- **代码执行沙箱（Code Execution Sandbox）**：指容器、微虚拟机（如 Firecracker／gVisor）或独立工作树对文件系统、进程与网络权限的隔离，决定工具执行会不会越权读到别家代码。
- **推理 KV 状态域（Inference KV Trust Domain）**：指推理引擎在 HBM、Host DRAM（L1）与分布式缓存池（如 [13.02 分布式 KV 池](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md)）中以何种键索引缓存块。

**初学者常有的误区**：以为“KV Cache 只是只读隐藏张量，模型也不会直接把别人的文本吐给我，所以跨租户共享同一个 System Prompt 或文档块没有安全风险”。

NDSS 2025 论文 *PROMPTPEEK* 证明这是错的：攻击者根本不需要读取你的张量数值，**“是否命中缓存”这一 1 bit 状态本身就是信号**。只要共享同一个索引空间且存在可观测延迟或调度顺序差异，攻击者就能用“发一条极不可能命中的前置哑请求（Pre-Dummy）、中间夹一组候选词请求、再发一条后置哑请求（Post-Dummy）”的三明治结构，利用 LPM（最长前缀匹配优先）调度器或 TTFT 差值，把猜中下一 token 的候选请求“插队”挤到前后哑请求之间返回。论文在 Llama2-13B 上实测，无先验知识场景平均逆向成功率达 `95%`，已知模板反推敏感用户输入（Input Extraction）平均达 `99%`（每 token 平均需 `50–132` 次候选请求，如仅用 `60` 次请求即可还原性别、年龄、体重、身高占位符），已知输入反推模板（Template Extraction）每 token 只需 `18–59` 次候选请求。

因此，**隔离与共享必须按“信任域（`cache_salt`）”切分**：
- **跨信任域（不同租户／彼此不互信的沙箱）**：必须使用不可预测且互相独立的 `cache_salt`，确保命中率严格为 `0`；
- **同信任域（同一工作流分叉出的多个子 Agent 沙箱）**：共享同一个 `cache_salt`，通过页表引用计数（`ref_cnt`）或 Radix 树分裂节点零拷贝复用公共仓库与工具定义前缀。

### 2.2 为什么经典 Prefix Cache 在“工具等待”与“局部修改”时必然失守？

把一次两轮 Tool-Use 对话摊开成 token 块序列，就能一眼看出两个物理原因：

1. **生命周期断点（Temporal Gap）**：第 1 轮生成出工具调用 JSON 后，请求从 Running 队列退出。此时如果引擎没有“外部程序很快还会回来”的生命周期语义，就把引用计数降为 `0`——下一次调度循环只要有新请求缺块，就会把刚算好的 KV 踢掉。
2. **因果链式依赖断点（Causal Chain Break）**：无论 vLLM 的链式块哈希 $H_i = \operatorname{Hash}(H_{i-1},\, \text{tokens}_i,\, \text{extra}_i)$ 还是 SGLang 的前缀树 `RadixCache`，其数学前提都是第 $i$ 块的 $K,V$ 严格取决于 `[0, i]` 全部前文与绝对位置编号（RoPE 相位）。一旦中间某段工具输出被删剪（前移紧缩），或者在共享文档块前面插入了不同长度的报错前缀，后续所有 token 的前文上下文和位置编码 $\text{RoPE}(p)$ 全都变了——经典前缀索引只能彻底放弃复用。

### 2.3 三个核心设计目标的直观权衡

```mermaid
flowchart TB
  subgraph Untrusted["不互信租户 / 独立沙箱域（不同 cache_salt）"]
    T1["沙箱 A (salt=sbx_A)<br/>[Sys][Repo][ToolOut_A]"]
    T2["攻击者 / 沙箱 B (salt=sbx_B)<br/>[Sys][Repo][Probe...]"]
  end

  subgraph SharedEngine["共享推理引擎：Prefix Cache + 调度器"]
    Hash["Block 0 注入 extra_keys=(salt)<br/>链式传染所有后续 BlockHash / RadixKey"]
    LPM["LPM 调度队列与 KV Cache Pool<br/>相同 token 在不同 salt 下键空间完全正交"]
    Suffix["高危旁路：Suffix Decoding 全局语料库 / 未隔离 KVEvents<br/>需关闭 corpus 或按 salt 隔离"]
  end

  subgraph Trusted["同沙箱多分支探索（相同 salt=sbx_A）"]
    B1["分支 1：patch_A 测试<br/>共享 [Sys][Repo]，分支独占 tail"]
    B2["分支 2：patch_B 测试<br/>引用计数 ref_cnt +1，零拷贝分叉"]
    TTL["工具执行暂停期（Continuum TTL）<br/>Pin 保护直到 τ* 到期或满载按最晚到达驱逐"]
  end

  T1 --> Hash
  T2 --> Hash
  Hash --> LPM
  LPM -. "跨 salt 零命中<br/>阻断 PROMPTPEEK 序/时延侧信道" .- T2
  T1 --> Trusted
  B1 --> LPM
  B2 --> LPM
  Trusted --> TTL
  LPM -. "注意旁路检查" .- Suffix
```

图 1 概括了隔离与共享的两面性（图源：[figures/agent-sandbox-kv-isolation-and-reuse.mmd](figures/agent-sandbox-kv-isolation-and-reuse.mmd)）：对不同 `cache_salt` 绝对隔离并封堵旁路，对同 `cache_salt` 的分叉沙箱零拷贝共享前缀并用 TTL 保护工具等待期。

---

## 3. 用具体例子走一遍

下面我们用一组**可手工复算的小尺寸数字**（全部结果均由 [code/answers.py](code/answers.py) 在 CPU 实测并归档于 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）走一遍四种核心机制。

### 3.1 例子一：为什么只在第 0 块加 `cache_salt`，就能隔断整条链？又如何防住 PROMPTPEEK？

设物理块大小 `block_size = 4`。沙箱 A 已有 10 个 token 的请求 `sbxA_0`：

```text
Block 0: [10, 11, 12, 13]   （start_token_idx = 0，注入 salt = "sbx_A"）
Block 1: [14, 15, 16, 17]   （start_token_idx = 4，extra_keys 无 salt，但 parent_hash = H0(sbx_A)）
Tail   : [20, 21]           （不足一块，不入前缀缓存）
```

1. **同沙箱分叉（`sbxA_1` 使用相同 `salt = "sbx_A"`）**：输入 `[10..17, 30, 31]`。计算 `Block 0` 与 `Block 1` 哈希时，父哈希与盐值完全匹配，直接命中 `8` 个 token（前两个物理块），`Block 0` 引用计数 `ref_cnt` 从 `1` 变为 `2`。哪怕随后释放 `sbxA_1`，`ref_cnt` 降为 `1`，物理块依然安全留存给 `sbxA_0`。
2. **跨沙箱探测（`sbxB_0` 使用 `salt = "sbx_B"`）**：哪怕提交完全一模一样的 `[10..17, 20, 21]`，由于 `Block 0` 写入了 `"sbx_B"`，算出的 $H_0(\text{sbx\_B}) \ne H_0(\text{sbx\_A})$；接着算 `Block 1` 时即使不再带盐，因为输入包含 `parent_hash = H0(sbx_B)`，算出的 $H_1(\text{sbx\_B})$ 照样彻底不同！命中数严格为 **`0`**。
3. **PROMPTPEEK 队列反转对照（设 `block_size = 1` 模拟 SGLang token 级前缀树）**：
   - 假设受害者缓存了 `[1, 2, 3, 4]`（`an` 为第 4 个秘密 token），攻击者发送三明治批次：`pre_dummy_{0,1}`（`[1,2,3,99]`）、候选 `{cand_a:[1,2,3,9], cand_an:[1,2,3,4], cand_the:[1,2,3,8]}`、`post_dummy_{0,1}`（`[1,2,3,99]`）。
   - **未加盐（`salt = None`）**：由于 `dummy` 与 `cand_an` 都匹配了 `4` 个 token（`dummy` 自命中自己前序请求），而 `cand_a`／`cand_the` 只匹配 `3` 个 token，LPM 调度器输出顺序变为：`[pre_dummy_0, pre_dummy_1, cand_an, post_dummy_0, post_dummy_1, cand_a, cand_the]`——`cand_an` 被夹在前后 dummy 中间，**第 4 位秘密 token `4` 暴露**！
   - **各自加盐（`victim_salt="sbx_A"`, `attacker_salt="sbx_B"`）**：`cand_an` 在攻击者的盐值空间内命中长度为 `0`，排在全部 dummy 之后返回：`[pre_dummy_0, pre_dummy_1, post_dummy_0, post_dummy_1, cand_a, cand_an, cand_the]`，**侧信道完全消失**。

### 3.2 例子二：工具等待期到底该 Pin 多久？——手工算一遍 Continuum 最优 TTL

假设某 Agent 任务调用快速工具 `bash_test`，历史延迟样本为 $S[\text{bash\_test}] = [0.2, 0.4, 0.4, 0.5, 0.6, 2.5]\text{ s}$（一共 `6` 条样本，其中 `5` 条在 `0.6 s` 内返回，偶发长尾 `2.5 s`）。当前环境参数为：重算／重载成本 $\mathsf{Prefill\text{-}Reload} = 0.8\text{ s}$，被逐出后的平均排队延迟 $\mathcal{T} = 0.6\text{ s}$，工作负载记忆性因子 $\eta = 0.9$。

代入 Continuum 论文 §4.2 Eq. (2) 的净收益公式：

$$J(\tau) = \mathcal{P}(\tau, f) \cdot \big(\mathcal{T}\cdot\eta + \mathsf{Prefill\text{-}Reload}\big) - \tau = \mathcal{P}(\tau, f) \cdot (0.6 \times 0.9 + 0.8) - \tau = 1.34 \cdot \mathcal{P}(\tau, f) - \tau$$

把候选 $\tau \in \{0.0, 0.2, 0.4, 0.5, 0.6, 2.5\}$ 逐一代入：
- $\tau = 0.0\text{ s}$（不 Pin）：$J(0.0) = 0 - 0 = 0.0000$
- $\tau = 0.4\text{ s}$：$\mathcal{P} = 3/6 = 0.500$，$J(0.4) = 1.34 \times 0.500 - 0.4 = 0.2700$
- $\tau = 0.5\text{ s}$：$\mathcal{P} = 4/6 \approx 0.667$，$J(0.5) = 1.34 \times 0.667 - 0.5 = 0.3933$
- $\tau = 0.6\text{ s}$：$\mathcal{P} = 5/6 \approx 0.833$，$J(0.6) = 1.34 \times 0.833 - 0.6 = \mathbf{0.5167}$（**最优**）
- $\tau = 2.5\text{ s}$（强行等那一条长尾）：$J(2.5) = 1.34 \times 1.0 - 2.5 = -1.1600 < 0$（**血亏**，占坑太久拖累别人）

再把同一套公式用到一个**工具慢且无记忆性**的场景（$S = [1.5, 2.0, 3.0]\text{ s}$，$\mathsf{Prefill\text{-}Reload} = 0.3\text{ s}$，$\eta = 0.0$）：在任意 $\tau \ge 1.5$ 上，$0.3 \times \mathcal{P} - \tau < 0$，于是公式自动退回 $\tau^* = \mathbf{0.0\text{ s}}$（立刻释放）。

在 [code/answers.py](code/answers.py) 的 4 并发程序有界显存池仿真（总容量 `8` 块、每程序 Turn-1 占 `4` 块、Turn-2 工具返回需额外 `+2` 块）中：
- `eager_evict` 虽无死锁，但 4 个程序全部丢缓存重算（`recomputed_blocks = 16`，平均完成时间 `avg_jct = 1.500 s`）；
- `infinite_pin` 把前 2 个程序共 `8` 块死死 Pin 住，等 Turn-2 返回需要 `+2` 新块时剩余 `0` 块，发生 **hold-and-wait 死锁**（完成数 `0/4`）；
- `continuum_ttl` 在缺块时按**最晚到达程序优先解钉**，成功解除 `3` 次阻塞并全部完成 `4/4` 程序，把平均 JCT 压到 **`1.4125 s`**、重算块降至 `12`。

### 3.3 例子三：工具输出被剪枝或偏移后，三种复用路径分别发生了什么？

设第 1 轮已缓存 `12` 个 token：`cached = [10, 11, 12, 13 | 50, 51, 52, 53 | 60, 61, 62, 63]`（例如前 4 个是沙箱前缀，中间 8 个是某个共用头文件）。现在第 2 轮在前面加了 `5` 个新报错 token，变成 `14` 个 token：`query = [90, 91, 92, 93, 94 | 50, 51, 52, 53 | 60, 61, 62, 63 | 99]`。

- **经典前缀缓存**：第 `0` 块 `[90,91,92,93]` 就和 `[10,11,12,13]` 对不上，直接 `0` 命中。
- **LMCache CacheBlend 滚动哈希探针（`chunk_size=4`, 同 `cache_salt="sbx_A"`）**：按步长 `1` 滑动 `4-token` 滚动多项式窗口并做精确比对，直接在 `cur_start=5` 命中了原 `old_start=4` 的 `[50,51,52,53]`，在 `cur_start=9` 命中原 `old_start=8` 的 `[60,61,62,63]`，记录 RoPE 位移量 $\Delta p = +1$；若换成不同盐 `sbx_B`，命中数为 `0`。
- **IntentKV 哨兵死槽剪枝（同会话不重算前文）**：假设 `slot_map = [100, 101, 102, 103, 104, 105]`，其中位置 `[0..3]` 受 Radix 前缀保护，物理槽 `104` 还被另一个兄弟分支引用，现在剪枝位置 `[2, 4, 5]`（比如第 1 轮某段废话）。
  - 逻辑 token 流和长度 `6` 完全不压缩！只是把 `slot_map` 改写成 `[100, 101, 999, 103, 999, 999]`（`999` 是全局哨兵槽 $s^\dagger$，存放 $\mathbf{K}[s^\dagger] = -10^4\mathbf{1}_D,\;\mathbf{V}[s^\dagger] = \mathbf{0}_D$）。
  - 我们用 4 维向量实测（[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)），重定向到哨兵槽后的 Attention 输出 `[1.25773, 0.549271]` 与把剪枝位置彻底掩码剔除后的精确结果相比，**最大绝对误差 `max_abs_err = 0.0`**！
  - 而物理回收时，位置 `2`（物理槽 `102`）在 Radix 保护前缀 `[0..3]` 内不能释放，位置 `4`（物理槽 `104`）被兄弟分支别名占用不能释放，**只有位置 `5`（物理槽 `105`）被安全释放回空闲池**。

---

## 4. 从原理走到当前代码

现在我们按“隔离与旁路 → 工具暂停 TTL → 局部失效三条路径”逐一核对截至 `2026-12-21` 的真实引擎源码与原始论文推导。

```mermaid
flowchart LR
  Input["多轮工具上下文发生局部变化<br/>[Sys][Tool1_Long(被删/改)][Tool2_Shared][User_Q]"] --> Case{"变化类型与模型约束"}

  Case -->|"可重排文档/工具块<br/>（对前文序不敏感）"| P1["路径 A：Reorder-to-Prefix<br/>LMCache reorder.plan (LMIN=16, GLUE=3)<br/>把可匹配缓存片段提到头部凑成前缀命中"]
  Case -->|"共享代码块/工具输出<br/>落在新前缀或噪声之后"| P2["路径 B：非前缀复用 + Re-RoPE + HKVD<br/>CacheBlend / LMCache BlendModule<br/>滚动哈希探针 + 位移重旋转 + 重算 15% 高偏差 token"]
  Case -->|"需要单会话内剪枝冗长历史<br/>但下轮仍走 Radix 前缀树"| P3["路径 C：保位置哨兵死槽剪枝<br/>IntentKV Slot-Map Eviction<br/>保留物理位置与逻辑长度，被剪槽指向 s† (K=-1e4, V=0)"]

  P1 --> Outcome["避免前缀哈希链雪崩全失效"]
  P2 --> Outcome
  P3 --> Outcome
```

图 2 展示了多轮工具上下文局部变化时三条工程路径的分流边界（图源：[figures/partial-invalidation-three-paths.mmd](figures/partial-invalidation-three-paths.mmd)）。

### 4.1 跨沙箱与多租户隔离：vLLM、SGLang 与 LMCache 的真实防线与旁路陷阱

#### （1）vLLM V1：Block 0 单点加盐与 `NONE_HASH` 密码学边界

这一段源码回答：**如果只在第 0 块加盐，后续块哈希里明明没有 `cache_salt`，为什么还能隔离整条前缀？**

在 `vllm@36a0cca3` 的 [`generate_block_hash_extra_keys`](https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/kv_cache_utils.py#L676-L715) 中（[本地证据](evidence/upstream/vllm/kv_cache_utils.py-salt-and-hash.txt)），`cache_salt` 的注入条件写得极其克制：

```python
cache_salt_keys: list[tuple[str, str]] = (
    [("cache_salt", request.cache_salt)]
    if (start_token_idx == 0 and request.cache_salt)
    else []
)
```

随后 `hash_block_tokens` 把 `(parent_block_hash, curr_block_token_ids_tuple, extra_keys)` 一起送入哈希函数，第 0 块的 `parent_block_hash` 取 `NONE_HASH`。只要第 0 块混入了 `cache_salt`，它的输出摘要就进入第 1 块的 `parent_block_hash`，并沿整条链递归传染下去；同时避免了把 `cache_salt` 重复塞进后续每个块的元数据，保持局部元数据紧凑。

这里还隐藏着一个与安全性直接相关的实现细节（[`resolve_none_hash_seed`](https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/kv_cache_utils.py#L87-L140)，[本地证据](evidence/upstream/vllm/kv_cache_utils.py-none-hash-seed.txt)）：
- 当使用密码学安全的 `sha256` / `sha256_cbor`（v0.11 起默认）时，`DEFAULT_NONE_HASH_SEED = "vllm-none-hash"` 是固定常数，使跨节点部署的多进程可以算出相同的 `BlockHash` 并共享分布式 KV 缓存；
- 当显式切到非密码学哈希 `xxhash` / `xxhash_cbor` 时，引擎强制以 `os.urandom(32).hex()` 为每个进程生成随机种子，防止攻击者离线预计算 `xxhash` 碰撞块来绕过隔离。

同时，核验 `vllm@36a0cca3` 主干代码发现了**三条极易被忽视的隔离旁路**：
1. **Suffix Decoding 共享语料库跨 `cache_salt` 泄漏**：[`docs/features/speculative_decoding/suffix.md#L42-L43`](https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/docs/features/speculative_decoding/suffix.md#L42-L43)（[本地证据](evidence/upstream/vllm/docs-suffix-corpus-leak.txt)）明确警告：Suffix 投机解码的 GPU 语料库默认缓存 `1M` 个历史响应 token，且**对所有请求共享，无视 `cache_salt` 或 LoRA 适配器**！虽然它不改变输出分布，但草稿接受率会直接反映在 Decode 速度上（形成解码侧信道）。强隔离场景必须配置 `suffix_decoding_corpus_tokens: 0`。
2. **`KVEvents` 暴露未打标 `extra_keys`**：[`BlockStored`](https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/distributed/kv_events.py#L59-L102)（[本地证据](evidence/upstream/vllm/kv_events.py-block-stored.txt)）向外发布的 `extra_keys` 由 `to_event_extra_keys` 剥掉了 `"cache_salt"` 类型标签，直接带出了原始 salt 字符串；在结合 [12.04 KV 感知路由](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) 做多机调度时，路由控制面必须避免把盐值原文或命中统计暴露给无权限租户。
3. **PrefixLM 与权重热更新**：`cache_salt` 不覆盖模型权重哈希，RL 权重更新（见 `sleep_mode.md`）或带有前缀双向注意力的 PrefixLM（[`PrefixLMScheduler`](https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/sched/prefix_lm_scheduler.py#L46-L105)）必须额外拼入版本或 `prefix-lm:<sha256>:<cache_salt>`。

#### （2）SGLang：`RadixKey` 命名空间与节点分裂共享

这一段源码回答：**不靠哈希链的 Radix 树怎样同时支持“跨沙箱隔离”和“同沙箱多分支分叉”？**

在 `sglang@2795198f` 的 [`RadixKey.child_key_at`](https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L298-L327)（[本地证据](evidence/upstream/sglang/radix_cache.py-child-key-at.txt)）中：

```python
if self.cache_salt is not None:
    return ((self.extra_key, self.cache_salt), plain)
return plain if self.extra_key is None else (self.extra_key, plain)
```

每个树边键都显式绑定 `(extra_key, cache_salt)`；同时 [`RadixKey.__init__`](https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L83-L105)（[本地证据](evidence/upstream/sglang/radix_cache.py-radix-key.txt)）把“用于内部树匹配与存储的 `cache_salt`”和“仅作外部事件元数据的 `request_cache_salt`”拆成两个槽位。而在同一 `cache_salt` 下多分支 Agent 并行探索时，[`RadixCache._match_prefix_helper`](https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L754-L804)（[本地证据](evidence/upstream/sglang/radix_cache.py-match-split-insert.txt)）通过 `_split_node` 在分叉点原位裂开父节点并继承 `lock_ref` 与优先权，使多个分支直接共用公共前缀物理页，只为各自差异后缀分配新叶节点。

#### （3）LMCache 分布式协调器：`BlendNamespace` 守住非前缀检索边界

当缓存离开单卡 HBM 进入跨节点分布式池（[13.02 分布式 KV 池](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md)）且开启非前缀内容指纹检索时，隔离绝对不能丢。在 `LMCache@c44fcd0e` 的 [`BlendNamespace`](https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/mp_coordinator/api.py#L56-L114)（[本地证据](evidence/upstream/lmcache/api.py-blend-namespace.txt)）与 [`BlendIndex.match`](https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/mp_coordinator/blend_index.py#L263-L313)（[本地证据](evidence/upstream/lmcache/blend_index.py-matcher.txt)）中：
- `BlendIndex` 虽然用同一个全局内容指纹表加速探测，但每个内容条目下的 `_Occupant` 维护了 `namespaces: set[BlendNamespace]`，其中 `BlendNamespace` 包含 `(model_name, cache_salt, world_size, tags)`；
- `match(tokens, namespace)` 在**执行耗时的精确 token 比对之前**，就先检查 `namespace not in occupant.namespaces` 并直接跳过（注释原文：`Verifying only here spares foreign content the comparison`），防止恶意租户借非前缀匹配探知其他租户存入缓存池的文档片段。

---

### 4.2 工具调用暂停期（Tool-Pause）KV 保留：Continuum 效用模型与死锁打破

解决完“谁能共享”，接下来看“单轮结束后 KV 留多久”。在 **Continuum（`arXiv:2511.02230v7`）** §4.1–§4.3 中，客户端为同一多轮 Agent 会话携带 `program_id`，引擎内置一个解耦的 `Tool-Call Handler`，把工具耗时视作从“响应生成完毕包含 tool-call”到“同一 `program_id` 带着工具结果重新入队”之间的服务端观测间隔。

1. **为什么不能只看重算／重载代价？**
   早期方案（如 InferCept）只比较“留存显存占坑成本”与“重新 Prefill／从 CPU 重载时间”。Continuum 指出被逐出的任务还要**重新在等待队列尾部排队**。如果一个 10 步任务已经做完了 8 步，将其踢出导致重新排长队，会推迟整个程序完成，破坏接近最短剩余作业优先（SJF）的效用。
2. **记忆性因子（Memoryfulness）$\eta$**：
   设某类 Agent 程序总步数为 $N$、已完成步数为 $k$，定义：
   $$\eta = -\operatorname{Corr}(k,\, N - k)$$
   - 若所有程序步数接近定长（确定性工作流），已做越多剩余越少，$\eta \to 1$，应当尽量保护即将收尾的程序避免排队；
   - 若步数服从无记忆几何分布（每次工具调用后剩余步数期望不变），$\eta = 0$，排队节省收益归零。
3. **最优 TTL 推导（Eq. 1–2）**：
   设请求 $r$ 占用显存 $\mathsf{MemUsage}(r)$、活跃请求平均占存 $\mathcal{M}$、被逐出历史平均排队延迟 $\mathcal{T}$、KV 重构时间为 $\mathsf{Prefill\text{-}Reload}(r)$。把“每单位时间阻挡约 $\frac{\mathsf{MemUsage}(r)}{\mathcal{M}}$ 个普通请求”计作成本，可消去公因子 $\frac{\mathsf{MemUsage}(r)}{\mathcal{M}}$，得到极轻量的在线决策式：
   $$\tau^* = \arg\max_{\tau \in \{0\} \cup S[f]} \mathcal{P}(\tau, f) \cdot \big(\mathcal{T}\cdot\eta + \mathsf{Prefill\text{-}Reload}(r)\big) - \tau$$
   其中 $\mathcal{P}(\tau, f) = \frac{1}{|S[f]|}\sum_{t \in S[f]} \mathbb{I}[t \le \tau]$ 直接由工具 $f$ 的历史耗时经验 CDF 枚举唯一候选值求解（冷启动样本不足时回退至全局工具记录或指数分布闭式阈值 $T_{\text{default}}$）。
4. **防死锁机制（§5.2）**：
   当所有正在等待工具返回的请求把全部 GPU 显存 Pin 满，而新请求或返回 Turn-2 的请求又需要分配新块来容纳工具输出时，引擎发生分配失败。Continuum 在调度器失败路径上检查 `pinned_requests`，**按 `program_id` 最晚到达时间从后往前迭代解钉（unpin）并释放其 KV**，直到队列首请求能够分配到足够物理块为止（这正是练习二仿真验证过的机制）。

> **实现边界提示**：截至 `2026-12-21` 核验的 `vllm@36a0cca3` 主线，开源仓库**尚未合入** Continuum 的自动 `TTL` 调度器；当前生产化方案主要结合 [04.10](../10-tree-speculative-and-agentic-scheduling/README.md) 中的 `WAITING_FOR_STREAMING_REQ` 状态保留与 `store_trigger="on_preemption"` 卸载至 Host DRAM。

---

### 4.3 上下文局部失效后的三条 KV 复用路径

当多轮工具上下文中间发生删改、插入或重新拼装时，依据是否允许重排以及是否在单会话内剪枝，业界形成了三条互补路线：

#### 路径 A：前文序不敏感片段的重排前缀化（`LMCache` `reorder.plan`）

这一段源码回答：**不改模型推理代码、不引入任何近似，能不能把“乱序拼装的共享文档／工具块”变回前缀命中？**

在 `LMCache@c44fcd0e` 的 [`reorder.py`](https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/reorder.py#L23-L220)（[本地证据](evidence/upstream/lmcache/reorder.py-plan.txt)）中，协调器侧的 `PromptStore` 记录各命名空间内历史缓存过的提示词 $H$。当新请求 $P$ 进来时，`_Copier` 以最短片段阈值 `LMIN = 16`、短分隔胶水阈值 `GLUE = 3` 把 $P$ 中与某候选 $H$ 重合的文本块按 $H$ 的原始顺序拼到请求最前面（**但强制锁定 $P$ 末尾至少 `LMIN` 个 token 不参与重排，保证最终用户问题或 Assistant Header 仍留在最末尾**），从而把原本位于中间的共有片段变成**严格零误差的普通前缀命中**！代价是改变了一部分上下文块之间的因果出现顺序，只适合彼此独立的知识片段／文档块，绝不可用于有强时间顺序依赖的代码调试栈或对话轮次。

#### 路径 B：非前缀块匹配 + Re-RoPE + HKVD 选择性重算（`CacheBlend` & `LMCache` `BlendModule`）

如果一段工具输出或代码文件必须留在新前文（如动态工具参数或不同报错头）**之后**，就不能用重排改变语义顺序，必须走 **CacheBlend（`arXiv:2405.16444v2`）**：

1. **为什么只修正 RoPE（Re-RoPE）还不够？**
   假设块 $C_2$ 原来在位置 $p_{\text{old}}$ 生成，现在被摆到 $p_{\text{cur}}$。对其 Key 向量做一次旋转差 $\Delta p = p_{\text{cur}} - p_{\text{old}}$ 的正交旋转即可修正位置编码；但因为 $C_2$ 之前的新前缀变了，若完全不重算（即 PromptCache 式的 Full KV Reuse），$C_2$ 丢失了与新前文之间的 Cross-Attention，论文 §7.2 显示这会导致问答 F1 出现 `0.1–0.2` 的显著暴跌。
2. **为什么只重算 `10%–20%`（默认 `15%`）token 就能恢复精度？**
   CacheBlend（§4.3）利用两大经验规律：① **Attention 稀疏性**：大多数 token 对前序非本块的跨块注意力极低，真正因前文变化导致 KV 严重偏离全量 Prefill（$\Delta_{\text{kv}} = |KV^{\text{pre}} - KV^{\text{full}}|$ 巨大）的 **HKVD（High-KV-Deviation）** token 只占少数；② **跨层偏差相关性（Insight 2）**：相邻层的 HKVD token 高度重叠。因此引擎只需在第 1 层试算并筛选偏离最大的约 `15%`（渐进逐层收窄）HKVD token，在后续各层仅对这 `15%` token 重新投影 $Q,K,V$ 并与其余 `85%` 复用 KV 拼接运行注意力。
3. **怎样隐藏 `15%` 重算开销？（Loading Controller 流水线公式）**
   论文 §5.1 用双延迟估计器在**重算时间 $T_{\text{recompute}}(r\%, L)$ 与分层 KV 加载时间 $T_{\text{load}}(L, \text{tier})$** 之间做算传并行流水线：计算第 $i$ 层局部更新的同时异步读取第 $i+1$ 层的预计算 KV，只要选择满足 $T_{\text{recompute}} \ge T_{\text{load}}$ 的最便宜存储层，重算延迟就被 I/O 完全藏住（或者在确定存储层后把重算比例拉高到刚好打平加载时间以白嫖更高精度）。
4. **LMCache 生产工程细节（`LMCache@c44fcd0e`）**：
   - **非重叠稀疏区间选择**：[`LookupMixin._non_overlapping_after_prefix`](https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/lookup.py#L137-L160)（[本地证据](evidence/upstream/lmcache/lookup.py-non-overlapping.txt)）先过滤掉已经被 Prefix Leg 覆盖的区间，再对剩余命中按 `cur_st` 升序去重叠——作者特别注释：**必须先去前缀再解重叠**，否则落在前缀边界上的匹配项可能击败可用的后半段匹配，然后自身又被前缀过滤丢弃，导致两头落空。
   - **异构架构 Re-RoPE 保护**：[`_CBRopeState.rot_for_group`](https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/rope.py#L72-L123)（[本地证据](evidence/upstream/lmcache/rope.py-re-rope.txt)）明确指出，对 MLA（Multi-Head Latent Attention）模型或 FP8／量化页池，绝不能盲目对整个 `head_size` 旋转，必须按 `group_rot` 窗口只旋转带有 RoPE 的浮点子段，跳过 `latent` 内容维度与不可旋转的量化组。

#### 路径 C：保位置“哨兵死槽”跨轮剪枝（`IntentKV`，`arXiv:2606.09916v1`）

当长链路 Agent 连续执行 15–30 轮工具调用、单条轨迹 KV 涨爆预算必须做**会话内历史剪枝**时，为什么把 H2O、SnapKV、StreamingLLM 直接放进 SGLang 反而会把服务拖垮？

IntentKV §4.3 测出了原因：**所有需要把保留 KV 物理搬移前移、紧缩连续数组并重算 RoPE 的剪枝器，都会修改历史 token 的位置编号，令 SGLang 的 Radix 前缀命中率从 `20.7%–26.0%` 暴跌至 `0%–3%`！** 每一轮剪枝完，下一轮进引擎都只能全量重算。

IntentKV（§3.2–§3.4）用两个设计同时保住精度与 Radix 复用：
1. **跨轮查询记忆（QueryMemory，Eq. 2–3）**：维护会话级归一化记忆状态 $\mathbf{M}_t = e^{-\lambda}\mathbf{M}_{t-1} + \mathrm{Enc}(\mathbf{q}_t)$（并投影为单位向量防止随轮数膨胀导致 softmax 坍缩），加上一个仅 `214,274` 参数（$D=128$）的零初始化残差交叉注意力头评估历史 token 对未来工具参数的价值，保证不因多轮意图漂移而误删早期的关键文件路径或约束。
2. **Slot-Map 哨兵重定向（Eq. 7）与三重别名安全释放**：
   - **不动任何保留 token 的逻辑编号、物理槽位与 `fill_ids`**；
   - 仅把请求级页表／槽映射 $\mathbf{S}_r[j]$ 中被剪掉的历史位置 $j$ 改指向全局唯一只读**哨兵槽位 $s^\dagger$**（所有层写入 $\mathbf{K}[s^\dagger] = -10^4\mathbf{1}_D,\;\mathbf{V}[s^\dagger] = \mathbf{0}_D$）。这使得预 softmax 对数几率落到 $-10^4\sqrt{D}$、softmax 权重 $\exp(-10^4\sqrt{D})\to 0$ 且值贡献为 `0`，**无需修改 FlashInfer 或 FlashAttention-3 Kernel** 即等价于硬可见性掩码；
   - **Alias-aware 物理释放**：被替代出来的原物理槽位 $u = \mathbf{S}_r[j]$ 只有在同时满足 **(a) 位于 Radix 保护前缀之外、(b) $u \ne s^\dagger$、(c) 不在当前请求保留槽或同枝兄弟请求共享槽中** 时才能真正归还分配器，否则会导致共用该物理页的沙箱兄弟读到脏数据或空页。

---

## 5. 工程上怎样选择与验证

面对真实的 Agent 沙箱平台，切忌把所有机制一锅炖全开。下面是工程选型矩阵与核心边界：

| 机制／策略 | 解决的核心痛点 | 适用条件 | 关键代价与失效边界 | 验证口径 |
| --- | --- | --- | --- | --- |
| **`cache_salt` + 封堵旁路** | 跨租户／跨沙箱 PROMPTPEEK 序／时延侧信道 | 多租户共用同一组推理实例，或需隔离互不信任任务 | 丧失跨盐命中率；**默认 Suffix Decoding 语料库与未打标 `KVEvents` 会绕过 `cache_salt`**；权重热更新须更换盐值 | 跨盐探测匹配率必须恒为 `0`；高安全租户关闭 Suffix 共享语料库 |
| **同盐 `RadixCache` 分叉** | 同一用户多分支探索／代码沙箱试错重复 Prefill | 共享同一 `cache_salt` 的并行子轨迹 | 高并发分支过深时保护页（`lock_ref > 0`）挤占可驱逐空间 | 分叉请求首轮匹配率与父分支一致，`lock_ref` 释放后可回收 |
| **Continuum TTL Pinning** | 频繁短工具暂停（`0.2–2 s`）反复逐出导致全量重算与重新排队 | 工具耗时较短且有集中分布、工作流步数有记忆性（$\eta > 0$） | 长尾耗时下占坑阻塞新请求；须配“最晚到达降序 unpin”防死锁；**vLLM 主线未内置** | 平均 JCT 与重算块数下降，且压满显存时不出现调度器饿死／死锁 |
| **LMCache `reorder.plan`** | 上下文各段顺序可变时挽回前缀缓存命中 | 彼此独立的 RAG 文档或无先后因果依赖的工具说明块 | 会改变块间出现顺序，**不适用于**强因果多轮代码调试对话 | 仅在开启前缀重排验证模型质量无回退后启用 |
| **CacheBlend + Re-RoPE** | 共享代码块落在随机噪声或新前缀之后 | 允许约 `15%` 选择性重算；I/O 较慢时能用算传流水掩盖 | 需跳过 MLA latent 与量化组 Re-RoPE；大批量或极高速率下重算开销可能超过益处 | 对比 Full-Prefill 质量误差（F1／Rouge-L）与分段 TTFT 收益 |
| **IntentKV 哨兵槽位剪枝** | 长轨迹会话内需剪枝历史 KV，但下轮还想命中 Radix | SGLang／Paged 页表架构，多轮历史远超显存预算 | **逻辑位置长度 $N$ 不变**，若底层仍受模型最大 `max_model_len` 硬截断则无法突破上下文窗上限，且页表仍占槽位映射开销 | Radix 前缀命中率不坍缩；Alias 检查保证兄弟分支无越界释放 |

**性能与实验口径说明**：
- 论文报告参考区间（非本机 GPU 实测）：PROMPTPEEK 报告在 A100 80GB / Llama2-13B 上逆向成功率 `95%–99%`；CacheBlend 报告在 2×A40 / NVMe SSD（`4.8 GB/s`）上相比全重算降低 TTFT `2.2–3.3×`；Continuum 报告在 SWE-Bench / OpenHands / BFCL 上平均 JCT 最高降低超过 `8×`；IntentKV 报告在单 A100 80GB / SGLang 上保持 `20.7%–26.0%` Radix 命中率。
- 本节本地可复现结果（见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）全部为纯 Python CPU 算法仿真与小尺寸数值等价验证，未在真实 GPU 集群上运行端到端模型推理基准。

---

## 6. 代码练习

完整代码与测试目录见 [code/README.md](code/README.md)，起始脚手架见 [code/exercises.py](code/exercises.py)。

### 练习一：建立沙箱隔离前缀缓存与局部失效校验器

**目标与输入输出**：
1. 在 `SandboxedPrefixCache`（`block_size=4`）中实现基于 SHA-256 的链式块哈希（严格参照 vLLM 仅在第 0 块注入 `cache_salt` 的规则），完成 `compute_block_hashes`、`insert_and_match` 与 `release`。
2. 在 `sentinel_attention_output(query, keys, values, kept_indices)` 中实现 IntentKV 的哨兵槽重定向（被剪位置重定向到 $\mathbf{K}=-10^4\mathbf{1}_D,\;\mathbf{V}=\mathbf{0}_D$），并与物理剔除后的精确 Softmax 注意力对比最大绝对误差。

**验收条件**：
- 相同 token 序列在不同 `cache_salt` 下不但第 0 块不同，第 1 块及后续块哈希也完全不同，跨沙箱命中 token 数为 `0`；同盐分支命中共享前缀并正确维护 `ref_cnt`。
- 哨兵重定向与掩码精确注意力的输出最大绝对误差 `< 1e-12`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)（含 PROMPTPEEK 三明治 LPM 探针 `simulate_promptpeek_lpm_probe`、三重条件 `alias_aware_deallocatable_slots` 与滚动哈希非前缀匹配 `rolling_chunk_match`）。

- **关键思路**：
  1. `SandboxedPrefixCache.compute_block_hashes` 在 `start == 0` 时把 `cache_salt` 写入负载字符串；后续块即使 `salt_part == ""`，由于输入拼接了 `parent_hash`，哈希雪崩效应会自动把整条前缀链钉死在各自的盐值命名空间中。
  2. 注意实现 `release` 时只有 `ref_cnt` 降到 `0` 的块才进入可释放列表；若在未降到 `0` 时提前回收，会破坏同沙箱分叉出来的兄弟轨迹。
  3. 哨兵槽的数值稳定性要点是：**必须使用标准安全 Softmax（减去 `max_logit`）后再求指数**，否则在极小或极大数值下容易上溢或出现除零风险；同时要注意按字面 $\mathbf{K}[s^\dagger] = -10^4\mathbf{1}_D$ 时隐含要求 $\sum_d q_d > 0$（对任意符号查询须对齐符号或直接掩码为 $-\infty$）。
- **常见错误**：仅在第 0 块加盐但忘记把父哈希传入下一块（导致第 1 块跨租户碰撞）；或物理释放时忘记检查 `pos < radix_protected_len` 与兄弟别名集合。
- **运行命令与验证记录**：
  ```bash
  python3 -m unittest discover -s wiki/04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/code -p "test_*.py" -v
  ```
  完整测试与数值记录归档在 [evidence/runs/unittest.txt](evidence/runs/unittest.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)（实测 `max_abs_err = 0.0`）。

</details>

### 练习二：实现 Continuum 工具暂停期 TTL 优化器与 CacheBlend 算传隐藏控制器

**目标与输入输出**：
1. 实现 `compute_optimal_ttl(tool_samples_sec, reconstruct_sec, avg_queue_sec, memoryfulness_eta)`，在候选集合 $\{0.0\} \cup S[f]$ 上枚举求解 Continuum Eq. (2) 的最优保留时长 $\tau^*$ 与期望净收益 $J(\tau^*)$。
2. 实现 `cacheblend_pipeline_decision(...)`，在给定上下文长度 $L$、每 token 每层 KV 字节数、每层全量 Prefill 时长与存储层级（`DRAM` vs `NVMe_SSD`）带宽及单价时，选择满足“计算能够隐藏加载（$T_{\text{recompute}} \ge T_{\text{load}}$）”的最经济层级；若全都不满足，返回最快层级并计算所需最小拉高比例 $r_{\text{hide}}$。

**验收条件**：
- 对 `fast_samples = [0.2, 0.4, 0.4, 0.5, 0.6, 2.5]`、`reconstruct=0.8`、`avg_queue=0.6`、`eta=0.9`，输出 $\tau^* = 0.6\text{ s}$（主动放弃 `2.5 s` 长尾）；在低收益无记忆任务下自动退回 $\tau^* = 0.0\text{ s}$。
- 在 4K 上下文仿真下，能清晰区分高 KV/token 密度的 7B 模型（在多级存储中避开慢速 NVMe 选 `DRAM`，或单级 NVMe 下受限于 I/O）与 GQA 小 KV/token 70B 模型（在 `NVMe_SSD` 上也能藏住加载延迟）。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py) 中的 `compute_optimal_ttl`、`simulate_tool_pause_pool` 与 `cacheblend_pipeline_decision`。

- **核心推导**：
  1. 在 Continuum Eq. (2) 中，由于经验 CDF $\mathcal{P}(\tau, f)$ 是右连续阶梯函数，而减项 $-\tau$ 随 $\tau$ 严格单调递减，**目标函数的最大值必然取在跳跃点 $\{0.0\} \cup S[f]$ 之一**，绝不会落在两个样本点之间的开区间内。因此离散枚举所有唯一样本耗时点就是全局精确最优解，不需要任何数值优化器。
  2. 在有界池离散事件仿真 `simulate_tool_pause_pool` 中，关键边界在于 Turn-2 回到引擎时还要额外申请 `tool_output_blocks`：这导致 `infinite_pin` 陷入典型的“占着已分配资源等新资源（Hold-and-Wait）”死锁，而 `continuum_ttl` 按**最晚到达 `program_id`** 顺序解钉牺牲者即可安全打破死锁。
  3. 本实验在 CPU 离散仿真上验证了数学最优化与死锁打破逻辑；真实 GPU 环境下还需结合具体模型层间异步 CUDA Stream 与 PCIe/NVMe 实际队列深度校验 `T_load` 与 `T_recompute` 曲线。
- **运行命令与验证记录**：
  ```bash
  python3 wiki/04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/code/run_answers.py
  ```
  `11` 项单元测试（含 `-O` 模式）全部通过，完整输出见 [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | **为什么仅靠“不返回他人缓存数据”不够，还需要 `cache_salt`？如果把 `cache_salt` 只加在 Block 0，第 3 块会泄露吗？** | 命中缓存本身会缩短 TTFT 并改变 LPM 调度排队顺序（NDSS'25 *PROMPTPEEK* 利用三明治 dummy 请求检测队列序反转，以 `95%–99%` 成功率还原提示）。把 `cache_salt` 加在 Block 0 即可，因为后续块的哈希把父块 SHA-256 摘要作为前缀输入（`parent_block_hash`），第 0 块分叉会沿整条链雪崩传递；前提是使用 SHA-256 等抗碰撞算法且不沿用跨租户共享的全局弱种子。 |
| 实现分析 | **vLLM 已经传了 `cache_salt`，生产上线还会从哪些隐藏旁路泄密？** | 至少查三条：① **Suffix Decoding 共享语料库**：`vllm` 默认跨 `cache_salt` 共有 `1M` token 响应语料库，会通过草稿接受率形成解码速度侧信道，强隔离须设 `suffix_decoding_corpus_tokens: 0`；② **`KVEvents` 控制面事件**：`BlockStored` 上报 `extra_keys` 会剥离标签直接传出盐值，多机 KV 路由器须按租户鉴权过滤；③ **权重版本变更**：`BlockHash` 不含权重校验，RL 权重切换或 PrefixLM 双向注意力区必须拼接权重版本／`prefix-lm` 前缀摘要。 |
| 方案选择 | **多轮 Agent 中间一段工具输出被裁剪或改写，什么时候用重排（Reorder）、什么时候用 CacheBlend、什么时候用 IntentKV？** | ① 若被复用的片段是彼此顺序无关的知识文档且可容忍微调出现序，优先用 **LMCache `reorder.plan`** 把缓存片段挪到头部凑零误差前缀命中；② 若片段在上下文中的相对位置不可颠倒（如先系统报错再看某文件），用 **CacheBlend** 做非前缀滚动匹配 + Re-RoPE + `~15%` HKVD 重算，注意跳过 MLA latent 与量化组旋转；③ 若是单条长轨迹必须在会话内修剪历史 KV 且还要保住下一轮 SGLang Radix 前缀命中，则选 **IntentKV 哨兵死槽** 避免紧缩重排位置号，代价是逻辑序列长度不缩减。 |
| 排障验证 | **开启工具调用等待期 KV Pinning（TTL）后，怎么防止“慢工具把显存占死导致吞吐归零”？一旦发生怎么排查？** | 设计上不能只用固定超时：① 用 Continuum 效用公式 $\mathcal{P}(\tau,f)(\mathcal{T}\eta + \mathsf{Prefill\text{-}Reload}) - \tau$ 对长尾工具自动收缩甚至退回 $\tau^*=0$（不 Pin）；② 当分配新块或工具返回块失败时，按最晚 `program_id` 到达时间降序强行 unpin 打破 Hold-and-Wait 死锁。排障时分别监控 `pinned_blocks / total_blocks`、`ttl_expired_count`、`deadlock_unpin_count` 与无记忆工作流 $\eta$ 估计值：若大量请求在等待队列滞留且 `free_blocks` 长期逼近 `0` 而 `unpin` 未触发，说明防死锁路径未覆盖“返回轮新增输出块”的分配失败分支。 |

---

## 8. 适用范围与延伸

- **本文简化与未验证边界**：
  1. 练习与数字仿真采用 CPU 离散事件与 4 维向量数值核验，未在多卡 GPU 集群上实测不同量化精度（FP8／INT4 KV）下 CacheBlend HKVD 阈值与 IntentKV 哨兵槽在 FlashInfer 融合算子中的长序列误差；
  2. Continuum（`arXiv:2511.02230v7`）与 IntentKV（`arXiv:2606.09916v1`）均来自论文公开原型及与引擎的对照分析，截至 `2026-12-21` 尚未合入 `vllm@36a0cca3` 或 `sglang@2795198f` 默认主线；
  3. 仅当上下文块互不依赖时才可应用 `reorder.plan`，任何强因果对话或带位置敏感引用编号的轨迹均不应重排。
- **前置与延伸阅读**：
  - 前置基础：[04.06 多个请求什么时候能安全复用同一段前缀？](../06-prefix-cache-safe-reuse/README.md) · [04.10 多分支树状投机解码与异步 Agentic 调度](../10-tree-speculative-and-agentic-scheduling/README.md)
  - 集群与存储延伸：[12.04 多机推理集群 KV 感知路由与扩缩容](../../12-cluster-reliability-and-scheduling/04-inference-autoscaling-routing-and-cost-modeling/README.md) · [13.02 分布式 KV Cache 池（Mooncake Store／LMCache P2P）](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md)

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
