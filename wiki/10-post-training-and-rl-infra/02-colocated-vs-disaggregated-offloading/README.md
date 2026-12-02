---
title: "RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "10-post-training-and-rl-infra"
section: "02"
article_id: "10.02"
topics: [rlhf, grpo, colocate, disaggregation, offload, sleep-mode, kv-cache, verl]
prerequisites: ["03.03", "04.03", "06.01", "10.01"]
source_checked_at: "2026-12-02T15:27:22+08:00"
---

# RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？

<!-- textbook-nav -->
> 所属章节：[第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）](../README.md) ｜ 本节编号：`10.02` ｜ 发布日期：`2026-12-02`
> 上一节：[SFT／DPO 到在线 RL（PPO／GRPO）多角色架构](../01-sft-dpo-ppo-grpo-system-architecture/README.md) ｜ 下一节：[训练到 Rollout 权重同步与重分片](../03-weight-sync-resharding-training-to-rollout/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在线 RLHF／GRPO 里，Rollout 推理引擎与训练引擎的部署选择本质上是**共置时分复用的切换开销（PCIe 卸载／唤醒 + 显存峰值控制）**与**分离专属池的跨池配比失衡气泡（回复长度漂移导致的算力空转）**之间的权衡。共置模式必须同时配合训练侧 FSDP 参数／优化器卸载与推理侧 `CuMemAllocator` 的 `sleep(level=2)` 虚拟地址保活及两阶段唤醒，才能在不触发 HBM OOM 与单机 Host DRAM OOM 的前提下让全集群 100% GPU 轮流服务所有阶段；纯同步分离几乎永远不如共置，分离只有在**异步流水重叠（1-step off-policy）**且消除长尾等待时才占优，但一旦训练中回复长度大幅增长，静态 $(N_R, N_T)$ 切分会迅速反输给共置，必须依赖像 `verl` `separate_async` 那样的动态借卡（Hybrid Lending）或弹性重配比。读完本节后，你能从零算清任意模型与集群上的单卡 HBM、单机 Host DRAM、双路 PCIe 切换耗时以及共置与分离的吞吐拐点。

---

## 1. 从一个真实场景开始

在上一节 [10.01 SFT／DPO 到在线 RL（PPO／GRPO）多角色架构](../01-sft-dpo-ppo-grpo-system-architecture/README.md) 中，我们拆解了在线强化学习单步迭代的数据流：即使采用去掉 Critic 模型的 GRPO，每一步依然至少要先后跑完 **Rollout 批量自回归生成**（由 vLLM 等推理引擎执行）、**`old_log_prob`／`ref_log_prob` 前向打分**以及 **Actor 反向传播与优化器更新**（由 FSDP／Megatron 等训练引擎执行）。

现在把这套流程落到真实机房：假设你要对一个 **70B Dense GQA 模型**（$P = 70 \times 10^9$，$80$ 层，$8$ 个 KV 头，$d_h = 128$，BF16 精度）运行在线 GRPO 训练，手头是标准的 **8×80 GiB HBM 节点**（每机双路 CPU、8 张 GPU、每机 Host DRAM 512 GiB 或 1 TiB）。架构评审会上立刻出现两派争论：

- **共置派（Colocate）**：把 vLLM Rollout 引擎和 FSDP 训练引擎部署在同一组 GPU 上，Rollout 时全集群一起采样，训练时全集群一起做反向，绝不让任何一张卡干等。但一上线就撞上第一个现实——**两套引擎各自都要几十 GiB 显存，同时塞进 80 GiB HBM 直接 OOM**；如果通过卸载到 CPU 内存腾空间，每步来回拷贝几十上百 GiB，PCIe 会不会拖垮吞吐，甚至把主机内存（Host DRAM）撑爆？
- **分离派（Disaggregate）**：干脆把集群一刀切开，$N_R$ 张卡专门跑常驻 vLLM，$N_T$ 张卡专门跑常驻 FSDP，零卸载、零休眠、还能异步流水并行。但跑了一周后发现：数学推理 RL 刚开始平均回复只有 256 token，按 `32R : 32T` 配比刚好跑满；训练到中后期模型学会长思维链（CoT），回复长度飙到 4096 token，结果 **32 张训练卡近七成时间都在干等 Rollout**，整机步吞吐反而掉得比共置还慢。

由此引出本节唯一的主问题：

> **在线 RL 训练中，Rollout 推理引擎与训练引擎究竟应该共置时分复用还是分离部署？共置时的单卡 HBM 峰值、单机 Host DRAM 上限与 PCIe 卸载／休眠切换成本应该如何精确计算，分离部署又在什么条件下反超或失效？**

---

## 2. 先补齐必要基础

在直接进入 `verl` 与 `vLLM` 源码之前，我们先用最朴素的字节加法和不等式，把决定这一架构选型的**四本硬账**和**三个最容易踩坑的直觉误区**数清楚。后文全部容量计算统一使用二进制 **GiB**（$1\text{ GiB} = 2^{30}\text{ B} = 1{,}073{,}741{,}824\text{ B}$），与 `nvidia-smi`／CUDA 驱动口径严格一致。

### 2.1 先做一道最小算术题：为什么 70B 全参 RL 在单机 8×80 GiB 上连训练本身都放不下？

复习 [06.01 训练显存账本：参数、梯度、状态与激活](../../06-training-memory-and-reliability/01-training-memory-accounting/README.md) 中的标准混合精度 AdamW 显存分解（BF16 参数 $2\text{ B/param}$、BF16 梯度 $2\text{ B/param}$、FP32 主权重 $4\text{ B}$ + AdamW 一二阶矩 $m, v$ 各 $4\text{ B}$，合计优化器状态 $12\text{ B/param}$，总计 $16\text{ B/param}$）。在 **FSDP ZeRO-3**（分片度 $F$）下，每张卡分摊到的静态训练状态为：

$$
M_{\text{param}} = \frac{2P}{F},\qquad M_{\text{grad}} = \frac{2P}{F},\qquad M_{\text{optim}} = \frac{12P}{F}
$$

把 $P = 70 \times 10^9$ 代入 **单机 8×80 GiB（$F = 8$）**：

- 参数分片：$2 \times 70\times 10^9 / 8 / 2^{30} = 16.30\text{ GiB/卡}$
- 梯度分片：$2 \times 70\times 10^9 / 8 / 2^{30} = 16.30\text{ GiB/卡}$
- **优化器状态分片**：$12 \times 70\times 10^9 / 8 / 2^{30} = \mathbf{97.79\text{ GiB/卡}}$！

**还没算激活值和 vLLM 推理引擎，单是 70B 的优化器状态分片就已经超出 80 GiB HBM（单卡训练总峰值高达 $155.64\text{ GiB}$）！** 这立刻给初学者澄清了一个极其常见的工程事实：

- 要在 80 GiB 卡上跑 **70B 全参数在线 RL**，要么把训练侧 FSDP 扩展到至少 **4 机 32×80 GiB（$F = 32$）**（把每卡优化器分片压到 $24.45\text{ GiB}$），要么在单机 8 卡上改用 CPU 侧执行优化器步进（ZeRO-Offload）或 LoRA，或者将单机 8 卡用于 7B—32B 模型。
- 因此，后文我们同时以 **4 机 32×80 GiB 跑 70B（$F = 32$，vLLM $TP = 4$ 共 8 副本）** 作为标准共置基准，并辅以 **单机 8×80 GiB 跑 32B（$F = 8, TP = 4$）** 演示高显存利用率下的唤醒 OOM 陷阱。

### 2.2 为什么共置时会发生显存硬碰撞？

在推理侧，vLLM 需要为每张卡常驻三块主要显存（参见 [04.03 分页 KV Cache 与块表地址映射](../../04-inference-serving/03-paged-kv-block-table/README.md)）：

1. **推理权重分片** $M_{\text{vllm,w}} = \frac{2P}{TP_{\text{rollout}}}$：注意它按 Rollout 张量并行度 $TP_{\text{rollout}}$ 切分，通常远小于训练侧的 FSDP 分片度 $F$！例如 70B 在 $F=32$ 下每卡训练参数只有 $4.07\text{ GiB}$，但在 $TP=4$ 下每卡 vLLM 权重高达 **$32.60\text{ GiB}$**（整整大 $8\times$）。
2. **Paged KV Cache 池** $M_{\text{kv}}$：vLLM 按 `gpu_memory_utilization`（如 $0.85$ 即 $68.0\text{ GiB}$）把扣除基底、权重和运行时缓存后的全部剩余预算预分配成 KV Block 池，以支撑大批量并发 Rollout。
3. **运行时与 CUDA Graph 池** $M_{\text{rt+cg}}$：用于存储预捕获的 Decode CUDA Graph 工作区与模型运行器常驻状态（典型约 $2.5\text{ GiB}$）。

此外，同一进程／同卡还固定消耗一份 **CUDA 上下文、NCCL 通信缓冲区与分配器余量** $M_{\text{base}}$（典型约 $6.0\text{ GiB}$，参见 [03.03 CUDA caching allocator 复用、碎片与 OOM](../../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md)）。如果不做任何卸载与休眠，训练阶段的 FSDP 状态与激活必须与常驻的 vLLM 权重和 KV Cache **同时留在同一块 80 GiB HBM 中**，瞬间突破上限。

### 2.3 隐藏的第二道天花板：单机 Host DRAM 与双路 PCIe 竞争

把张量挪到 CPU 内存（Offload）并不是“免费无限容量”：

1. **Host DRAM 乘法放大**：一台标准训练节点插了 $N_{\text{host}} = 8$ 张 GPU，共享同一块主板上的 CPU 内存！只要每张卡在 Host DRAM 里留下 $M_{\text{host/gpu}}$ GiB 的卸载备份，整机 Host 内存占用立刻乘以 $8$：
   $$
   M_{\text{host,node}} = M_{\text{os+ray}} + M_{\text{extra}} + N_{\text{host}} \cdot M_{\text{host/gpu}}
   $$
   若单机只配了 512 GiB 内存，只要单卡备份超过 $56\text{ GiB}$，整机就会被 Linux OOM Killer 直接以 `SIGKILL (exit 137)` 杀掉进程——而且报错日志里完全看不到 `CUDA out of memory`。
2. **双路 Socket PCIe／内存总线竞争**：在典型双路 8 卡服务器上（参见 [09.01 机内互连 PCIe／NVLink／NVSwitch](../../09-networking-and-rdma/01-intranode-pcie-nvlink-nvswitch/README.md)），每路 CPU Socket 挂接 $4$ 张 GPU。单卡跑基准测试时，PCIe Gen4 x16 Pinned DMA 可达约 $24\text{ GiB/s}$；但在共置 RL 的阶段切换点，**同机 8 张卡是锁步齐射（`ONE_TO_ALL` 同时 D2H 或 H2D）**，每路 Socket 下的 4 张卡会共同争抢该 Socket 的 Root Complex 上行链路与 DDR 内存控制器带宽上限 $B_{\text{socket}}$（例如 $64\text{ GiB/s}$）。由此得到单卡有效切换带宽公式：
   $$
   B_{\text{pcie,eff}} = \eta_{\text{pin}} \cdot \min\!\left(B_{\text{link}},\; \frac{B_{\text{socket}}}{N_{\text{host}} / N_{\text{socket}}}\right)
   $$
   其中使用锁页内存（Pinned Memory）时 $\eta_{\text{pin}} = 1.0$，而退化为可分页内存（Pageable Memory，CUDA 必须先在 CPU 侧额外拷一次临时锁页中转缓冲再启动 DMA）时 $\eta_{\text{pin}} \approx 0.5$。在 $B_{\text{link}} = 24\text{ GiB/s}$、$B_{\text{socket}} = 64\text{ GiB/s}$、$8$ 卡双路（每路 $4$ 卡）下，锁页时每卡有效带宽已被压低到 $64 / 4 = \mathbf{16\text{ GiB/s}}$，退化为可分页时更是跌至 **$\mathbf{8\text{ GiB/s}}$**！

### 2.4 澄清初学者最容易混淆的三个误区

在进入具体算例前，先用三条直接结论排掉面试与排障中最常见的坑：

1. **误区一：“Rollout 阶段只把 FSDP 优化器卸到 CPU 就够了，vLLM 不用休眠。”**
   错。把优化器卸走只能让 **Rollout 阶段**勉强塞进 80 GiB；一旦切回 **训练阶段**，优化器必须全量搬回 GPU 参与 `optimizer.step()`。如果 vLLM 的权重和 KV Cache 此时没释放物理显存，训练阶段照样瞬间 OOM（下一节我们会看到，70B 下只卸优化器而不睡 vLLM，训练峰值依然高达 `119.86 GiB`）。
2. **误区二：“把集群拆成 $N_R$ 卡 Rollout + $N_T$ 卡训练，省掉卸载时间，就算同步执行也比共置快。”**
   **数学上几乎不可能。** 设单步 Rollout 总算力需求为 $W_R$（单位 $\text{GPU}\cdot\text{s}$），训练总算力需求为 $W_T$。
   - 共置同步（全集群 $N$ 卡先后跑完两阶段）的纯计算时间是 $\frac{W_R + W_T}{N}$。
   - **分离同步**（$N_R$ 卡跑 Rollout 时 $N_T$ 卡干等，随后 $N_T$ 卡跑训练时 $N_R$ 卡干等，且 $N_R + N_T = N$）的纯计算时间是 $\frac{W_R}{N_R} + \frac{W_T}{N_T}$。
   - 由 **Cauchy-Schwarz 不等式**：
     $$
     (N_R + N_T)\!\left(\frac{W_R}{N_R} + \frac{W_T}{N_T}\right) \ge \left(\sqrt{W_R} + \sqrt{W_T}\right)^2
     \implies
     \frac{W_R}{N_R} + \frac{W_T}{N_T} \ge \frac{W_R + W_T + 2\sqrt{W_R W_T}}{N}
     $$
     注意分子多出了一个巨大的交叉项 **$2\sqrt{W_R W_T}$**！当 $W_R = W_T$ 时，即便取到理论最优切分 $N_R = N_T = N/2$，分离同步的纯计算耗时也是共置的 **整整 $2\times$**！**这严格证明了：分离式 RL 必须配合异步流水重叠（让 Rollout 和训练并行跑），否则白白浪费近一半集群算力。**
3. **误区三：“`verl` 源码里的 `DisaggregationConfig` 就是用来做训练和 Rollout 分离的。”**
   错。核验 `verl`（`60340a1`）源码可以看到，[`verl/workers/config/disaggregation.py#L25-L40`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/disaggregation.py#L25-L40) 中的 `DisaggregationConfig` 配置的是 `prefill_replicas`、`decode_replicas` 和 `transfer_backend`（`nixl`/`mooncake` 等），即 **Rollout 引擎内部的 Prefill-Decode 分离**（对应 [04.08 Prefill 与 Decode 分离部署](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)）；而真正负责**训练引擎与 Rollout 引擎分离**的是 [`verl/trainer/ppo/v1/trainer_separate_async.py`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_separate_async.py) 中的 `PPOTrainerSeparateAsync`！

---

## 3. 用具体例子走一遍

现在我们把 **70B Dense GQA 模型**放进 **4 机 32×80 GiB 集群**（每机 8 卡、512 GiB Host DRAM、双路 PCIe 竞争后锁页有效带宽 $16.0\text{ GiB/s/卡}$；训练侧 `FSDP=32`，推理侧 vLLM `TP=4`、`gpu_memory_utilization=0.85`），逐项复算五种共置策略的**每阶段 HBM 峰值、单机 Host DRAM 峰值与单步 PCIe 切换耗时**。以下所有数值均与本节练习一的实测输出 [results.json](evidence/runs/cpu/results.json) 完全一致。

### 3.1 单卡基础显存块拆分（70B，`FSDP=32`，`TP=4`，80 GiB HBM）

- **FSDP 参数分片（BF16）**：$2 \times 70\times 10^9 / 32 / 2^{30} = 4.0745\text{ GiB}$
- **FSDP 梯度分片（BF16）**：$2 \times 70\times 10^9 / 32 / 2^{30} = 4.0745\text{ GiB}$
- **FSDP 优化器分片（FP32 master + $m$ + $v$）**：$12 \times 70\times 10^9 / 32 / 2^{30} = 24.4472\text{ GiB}$
- **FSDP All-Gather 临时层缓冲（2 层预取）**：$2 \times (70\times 10^9 / 80) \times 2 / 2^{30} = 3.2596\text{ GiB}$
- **vLLM 权重分片（BF16，`TP=4`）**：$2 \times 70\times 10^9 / 4 / 2^{30} = 32.5963\text{ GiB}$
- **vLLM 运行时与 CUDA Graph 池**：$2.5000\text{ GiB}$；**CUDA／NCCL 基底**：$6.0000\text{ GiB}$
- **vLLM KV Cache 池**：$80 \times 0.85 - 6.0 - 32.5963 - 2.5 = 26.9037\text{ GiB/卡}$（单 `TP=4` 副本合计 $107.61\text{ GiB}$，按 70B GQA `320 KiB/token` 可容纳约 $35.26$ 万 token）
- **激活值**：训练阶段（开启 Activation Checkpointing）$16.0\text{ GiB}$；`old_log_prob` 评估前向 $4.0\text{ GiB}$；权重同步 IPC 桶缓冲 $0.5\text{ GiB}$。

### 3.2 五种共置策略的逐阶段显存、主机内存与切换耗时对照

下表展示这 5 种策略在单步内经过 **Rollout → `old_log_prob`（`eval_mode`）→ Actor 训练（`train_mode`）→ 权重同步 Stage A → 权重同步 Stage B** 时的精确数字（单机 OS／Ray 固定占用取 $64.0\text{ GiB}$，VMM／Barrier 固定开销取 $1.5\text{ s}$，机内 NVLink 权重广播取 $1.0\text{ s}$）：

| 共置策略 | Rollout HBM | Logprob HBM | Train HBM | Sync A HBM | 全程 HBM 峰值 | 单机 Host DRAM（8 卡） | 单卡 PCIe 总拷贝 | 切换总耗时 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1. 无卸载、无休眠（Naive） | `96.52 GiB` | `103.78 GiB` | `119.86 GiB` | `100.28 GiB` | **`119.86 GiB`** | `64.00 GiB` | `0.00 GiB` | `1.00 s` | **HBM OOM（+39.86 GiB）** |
| 2. 仅卸优化器、不睡 vLLM | `72.07 GiB` | `79.33 GiB` | `119.86 GiB` | `75.83 GiB` | **`119.86 GiB`** | `259.58 GiB` | `48.89 GiB` | `5.56 s` | **训练期 HBM OOM** |
| 3. 全卸载 + vLLM `sleep(level=1)` | `68.00 GiB` | `17.33 GiB` | `57.86 GiB` | `48.93 GiB` | `68.00 GiB` | **`572.94 GiB`** | `127.24 GiB` | `10.45 s` | **Host DRAM OOM（> 512 GiB）！** |
| 4. 全卸载 + vLLM `sleep(level=2)`（两阶段唤醒） | `68.00 GiB` | `17.33 GiB` | `57.86 GiB` | `48.93 GiB` | **`68.00 GiB`** | **`312.17 GiB`** | **`62.04 GiB`** | **`6.38 s`** | **HBM 与 Host 双安全，首选** |
| 5. 同策略 4，但改用单阶段唤醒（权重+KV 同时醒） | `68.00 GiB` | `17.33 GiB` | `57.86 GiB` | `75.83 GiB` | `75.83 GiB` | `312.17 GiB` | `62.04 GiB` | `6.38 s` | Sync A 激增 `+26.90 GiB`（在 32B `util=0.90` 单机 8 卡下飙到 **`81.81 GiB` OOM**） |

请重点观察表中最震撼的两组对比：

1. **`sleep(level=1)` 对比 `sleep(level=2)` 的“双重暴击”**：
   - 在 `level=1` 下，vLLM 休眠时把每卡 $32.60\text{ GiB}$ 推理权重拷贝并常驻备份在主机内存中。对单机 8 张卡而言，仅这一项就凭空多占 **$8 \times 32.5963 = 260.77\text{ GiB}$ Host DRAM**，把单机内存直接顶到 `572.94 GiB`，瞬间击穿 512 GiB 宿主机上限！
   - 更糟的是，训练更新完成后 Actor 权重已经变了，`level=1` 唤醒时还要先把那 $32.60\text{ GiB}$ **过时权重**从 CPU 拷回 GPU，紧接着就被 `update_weights` 全量覆盖——每步白白多跑了 **$2 \times 32.60 = 65.20\text{ GiB/卡}$** 的无效 PCIe 搬运，切换耗时从 `6.38 s` 膨胀到 `10.45 s`（多浪费 `4.07 s/步`）。
   - 而 **`sleep(level=2)` 直接丢弃推理权重与 KV Cache 的物理显存（零 CPU 备份、零 D2H／H2D 拷贝）**，只把 $2.50\text{ GiB}$ 的 `runtime` 与 `cudagraph` 池备份到 CPU，同步唤醒后直接由 FSDP 把新权重写入原虚拟地址，一步到位砍掉 **51.2% 的单卡 Host 备份**和 **51.2% 的 PCIe 流量**！
2. **为什么必须用“两阶段唤醒”而非一次唤醒全部内存池？**
   - 看策略 4 与策略 5 的 `Sync A HBM`：如果训练完后先一股脑调用 `wake_up(tags=["weights", "kv_cache"])`，此时 FSDP 参数分片（$4.07\text{ GiB}$）与 All-Gather 缓冲（$3.26\text{ GiB}$）还在 GPU 上等待向 vLLM 同步权重，同时 vLLM 的权重和整块 KV Cache（$26.90\text{ GiB}$）也全部占坑，Sync A 峰值立刻从 `48.93 GiB` 飙到 `75.83 GiB`。
   - 换到 **单机 8×80 GiB 跑 32B（`FSDP=8`, `TP=4`, vLLM 默认 `gpu_memory_utilization=0.90`）** 时（见 [results.json](evidence/runs/cpu/results.json) `single_node_32b_two_stage_vs_single_stage`）：两阶段唤醒的 Sync A 仅 **`33.21 GiB`**（全程峰值 `77.47 GiB` 安全过关），而单阶段唤醒的 Sync A 会冲到 **`81.81 GiB`** 直接 OOM！
3. **退化为 Pageable 内存的隐形代价**：
   - 在策略 4 中，若主机内存未能成功锁页（`cudaHostRegister` 失败或 PyTorch 卸载目标为普通可分页 Tensor），有效 PCIe 带宽从 `16.0 GiB/s` 砍半至 `8.0 GiB/s`，纯拷贝时间翻倍为 `7.76 s`，单步切换总耗时跳涨至 **`10.26 s`**。

### 3.3 完整生命周期对比图：共置时分复用 vs 分离异步与动态借卡

下面这幅流程图把路径 A（共置时分复用各阶段显存与卸载动作）和路径 B（分离异步流水及动态借卡门禁）完整并列呈现（本地可重建图源见 [colocate-vs-disagg-lifecycle.mmd](figures/colocate-vs-disagg-lifecycle.mmd)）：

```mermaid
flowchart TB
    subgraph COLOC["路径 A：共置时分复用 Colocated Sync（全集群 N 卡轮流切换，verl PPOTrainerSync + vLLM CuMemAllocator）"]
        direction TB
        C1["1. Rollout 阶段（HBM 峰值 68.0 GiB/卡）\nvLLM 权重 32.6 + KV Cache 26.9 + 运行时 2.5 + 基底 6.0\nFSDP 参数 4.1 与优化器 24.4 静置在 Host DRAM"]
        C2["2. on_sample_end() -> vLLM sleep(level=2)\nCuMemAllocator 仅 cuMemUnmap + cuMemRelease 物理页\n保留虚拟地址 VA 供 CUDA Graph 复用；丢弃权重与 KV 零 D2H 备份"]
        C3["3. eval_mode -> old_log_prob（HBM 峰值 17.3 GiB/卡）\nBaseEngineCtx 仅 H2D 加载 FSDP 参数 4.1 GiB；优化器留在 Host DRAM"]
        C4["4. train_mode -> Actor 更新（HBM 峰值 57.9 GiB/卡）\nH2D 加载优化器 24.4 GiB + 梯度 4.1 + All-Gather 3.3 + 激活 16.0\n退出时 zero_grad() 并 D2H 卸载优化器 24.4 GiB 至 Host DRAM"]
        C5["5. 两阶段权重同步 Stage A（HBM 峰值 48.9 GiB/卡）\n关闭 expandable_segments -> resume(tags=['weights'])\nFSDP 参数 4.1 与 vLLM 权重 32.6 短暂共存并完成 IPC 写入"]
        C6["6. 两阶段权重同步 Stage B（防止 Peer OOM）\nFSDP 参数 4.1 D2H 卸载 + empty_cache() + 全局 barrier()\n再调用 resume(tags=['kv_cache']) 映射 26.9 GiB KV 物理页"]

        C1 -->|"采样完成"| C2
        C2 -->|"释放 62.0 GiB 物理 HBM"| C3
        C3 -->|"进入反向与步进"| C4
        C4 -->|"on_step_end()"| C5
        C5 -->|"先卸参数再全局栅栏"| C6
        C6 -->|"恢复 Rollout"| C1
    end

    subgraph DISAGG["路径 B：分离异步流水 Disaggregated Async + 动态借卡（verl PPOTrainerSeparateAsync）"]
        direction TB
        D1["Rollout 专属池（N_R 卡，Standalone 模式）\n永不 sleep/offload，无 Host PCIe 切换\n持续流式生成并写入 Replay Buffer"]
        D2["Trainer 专属池（N_T 卡，DetachActorWorker）\nFSDP 参数与优化器常驻 HBM\n消费 Buffer 批次完成梯度更新"]
        D3{"训练池是否饥饿且借卡划算？\nbenefit = remaining * t_sample * (1 - N_R/N_GPU)\n> effective_switch_cost"}
        D4["跨池权重同步（NCCL / NIXL / Mooncake）\n直接覆盖 Rollout 池权重，短暂同步停顿"]
        D5["动态借卡 switch_to_rollout()\n临时唤醒训练卡上的 Hybrid 副本加入负载均衡\n攒够阈值后 abort + sleep -> switch_to_trainer()"]

        D1 -->|"流式写入轨迹（1-step off-policy）"| D2
        D2 -->|"on_step_end() 决策门禁"| D3
        D3 -->|"否：配比均衡或收益不足"| D4
        D3 -->|"是：长回复漂移导致 Rollout 成为瓶颈"| D5
        D5 -->|"同步新权重后恢复双池"| D4
        D4 -->|"新策略权重生效"| D1
    end
```

---

## 4. 从原理走到当前代码

看懂了上面的显存账本和阶段转换，我们现在带着三个具体问题去读 **`vLLM`**（`origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，检索时间 `2026-12-02T15:23:12+08:00`）与 **`verl`**（`origin/main` 固定 commit `60340a1e25d2069f6ab47cbc46ea1bce79cbee66`，检索时间 `2026-12-02T15:27:22+08:00`）的一手实现（注意：两者均核验于默认开发主干分支，非特定稳定发行 tag）：

1. vLLM 休眠时怎么把几十 GiB HBM 物理页还给训练引擎，同时**不让预捕获的 CUDA Graph 里的指针失效**？
2. `verl` 共置同步是如何串联 FSDP 卸载、vLLM `sleep(level=2)` 与两阶段唤醒的？
3. `verl` 分离异步模式是如何避免长回复漂移导致训练卡干等的？

### 4.1 回答问题一：vLLM `CuMemAllocator` 如何实现“释放物理 HBM、保留虚拟地址 VA”

如果用普通 `del tensor` + `torch.cuda.empty_cache()` 释放推理显存，再次分配时模型权重和 KV Cache 会拿到全新的 GPU 指针，所有捕获好的 CUDA Graph 必须全部重录（耗时数秒到数十秒）。vLLM 的解法是借助 **CUDA Driver 虚拟内存管理（VMM）API**，通过 PyTorch 的 `CUDAPluggableAllocator` 把虚拟地址空间与物理显存页彻底解耦。

直接看 C++ 核心实现 [`csrc/cumem_allocator.cpp#L137-L295`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cumem_allocator.cpp#L137-L295) 与 [`L354-L604`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cumem_allocator.cpp#L354-L604)（本地归档 [cumem_allocator.cpp-vmm-core.txt](evidence/upstream/vllm/cumem_allocator.cpp-vmm-core.txt)）：

```cpp
// csrc/cumem_allocator.cpp (vLLM 16463f0, 精简核心 VMM 路径)
// 1. 首次分配 my_malloc (L379, L462): 对齐粒度后保留固定虚拟地址 d_mem，再映射物理页
CUDA_CHECK(cuMemAddressReserve(&d_mem, alignedSize, 0, 0, 0));
create_and_map(device, alignedSize, d_mem, p_memHandle);
  // 内部依次执行 (L172, L187, L242):
  //   cuMemCreate(p_memHandle, size, &prop, 0)   -> 向驱动申请物理 HBM 句柄
  //   cuMemMap(d_mem, size, 0, *p_memHandle, 0)  -> 把物理页绑定到固定 VA d_mem
  //   cuMemSetAccess(d_mem, size, accessDesc, 1) -> 开启设备读写权限

// 2. 休眠 unmap_and_release (L263-L267): 只解绑并归还物理页，故意不调 cuMemAddressFree！
CUDA_CHECK(cuMemUnmap(d_mem, size));
CUDA_CHECK(cuMemRelease(*p_memHandle));

// 3. 真正销毁张量 my_free (L588-L593): 直到此时才释放虚拟地址段
unmap_and_release(device, size, d_mem, p_memHandle);
CUDA_CHECK(cuMemAddressFree(d_mem, size));
```

看清这一步的精妙之处：

- **休眠时**：`unmap_and_release` 只调用 `cuMemUnmap` + `cuMemRelease`，物理 HBM 立刻归还给 CUDA 驱动（训练引擎的 PyTorch 分配器可以马上用这批物理显存），但**虚拟地址 `d_mem` 纹丝不动**。
- **唤醒时**：`CuMemAllocator.wake_up()`（[`vllm/device_allocator/cumem.py#L369-L396`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/cumem.py#L369-L396)）调用 `create_and_map(handle)`，重新向驱动申请物理页并映射回**完全相同的虚拟地址 `d_mem`**——因此所有 Python `torch.Tensor` 对象指针和 CUDA Graph 节点地址全部天然保持有效！

再看 vLLM 如何按标签（`tag`）实现 **`sleep(level=1)` vs `sleep(level=2)`** 和 **选择性唤醒**：

1. **五类内存池标签**：在 [`vllm/v1/worker/gpu_worker.py#L628-L665`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu_worker.py#L628-L665) 与 [`L979-L1012`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu_worker.py#L979-L1012) 中，vLLM 通过 `_maybe_get_memory_pool_context(tag=...)` 将分配分别路由进 `"workspace"`（临时草稿区）、`"runtime"`（runner 状态）、`"weights"`（模型权重）、`"kv_cache"`（分页 KV 块池），并通过 [`vllm/compilation/cudagraph_pool.py#L38-L42`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/compilation/cudagraph_pool.py#L38-L42) 将 CUDA Graph 内存路由进 `"cudagraph"`。
2. **`level=1` 与 `level=2` 的精确分叉**：在 [`vllm/v1/worker/gpu_worker.py#L342-L386`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu_worker.py#L342-L386) 与 [`vllm/device_allocator/sleep_mode_backend.py#L96-L100`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/sleep_mode_backend.py#L96-L100) 中：
   - `CuMemBackend.suspend(discardable)` 固定将 `offload_tags = ("weights", "runtime", "cudagraph")` 传给 `CuMemAllocator.sleep()`；未被列入 `offload_tags` 的 `"kv_cache"` 与 `"workspace"` **在两个级别下都会直接丢弃**。
   - **`level=1`**：`discardable = set()`。于是 `"weights"`、`"runtime"`、`"cudagraph"` 全部通过 `_create_cpu_backup`（`mmap.mmap` + `cudaHostRegister` 锁页注册，[`cumem.py#L139-L152`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/cumem.py#L139-L152)）经 `cudaMemcpy` 拷到 CPU 备份，再解绑物理 HBM。
   - **`level=2`**：`_discardable_parameters()` 收集所有非保留参数（扣除 `sleep_preserve_parameter_names`）的 storage 指针集合传给 `discardable_allocations()`（[`vllm/device_allocator/__init__.py#L29-L44`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/__init__.py#L29-L44)），在 `cumem.py#L297` 将整块权重池的 `offload` 置为 `False`，从而**跳过 CPU 备份与 D2H／H2D 拷贝，直接丢弃旧权重**！
3. **选择性唤醒与 `expandable_segments` 坑点**：
   - [`vllm/device_allocator/__init__.py#L18`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/__init__.py#L18) 定义 `DEFERRABLE_TAGS = ("weights", "kv_cache")`，使调用方可以先 `wake_up(tags=["weights"])` 同步权重，再 `wake_up(tags=["kv_cache"])` 映射 KV Cache。
   - 注意 [`cumem.py#L414-L426`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/cumem.py#L414-L426) 里的关键防雷逻辑：PyTorch 的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与基于 `CUDAPluggableAllocator` 的 sleep 内存池不兼容（上游 issue `pytorch/pytorch#147851`），因此 vLLM 进入 `use_memory_pool` 时必须临时关闭 `expandable_segments` 并在退出时完整恢复原始配置字符串。

### 4.2 回答问题二：`verl` 共置同步是如何编排卸载、休眠与两阶段唤醒的？

沿着 `verl` v1 训练主循环（[`verl/trainer/ppo/v1/trainer_base.py#L506-L529,L630-L680`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L506-L545)）跟踪 [`PPOTrainerSync`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L24-L44)：

1. **采样结束立刻休眠 Rollout**：`on_sample_end()` 调用 `checkpoint_manager.sleep_replicas()` → `vLLMAsyncServer._sleep_hybrid()`（[`vllm_async_server.py#L1650-L1713`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1650-L1713)）。
   - 注意 `_resolve_sleep_level()` 的真实默认策略：**`RolloutMode.HYBRID` 默认返回 `level=2`**；仅在 MTP drafter 推理、`sparse_nccl` 稀疏更新、LoRA 仅更新 adapter（未开 `resync_base`）或 `RolloutMode.COLOCATED`（如不经 Actor 覆盖权重的 Reward／Teacher 推理服务，见 `L1063-L1065`）时自动降级到 `level=1`。
   - 另一个极隐蔽的实战细节（见 `_sleep_hybrid` 注释 `L1705-L1709`）：当 Rollout 开启 `DP > 1` 时，必须调用 `engine.sleep()` 经由 DP Coordinator 广播给所有 DP 分片，而不能只调 `collective_rpc("sleep")`（后者只触达单个 DP 分片内的 TP Worker，会导致其余分片权重未释放并在 FSDP 反向时 OOM）。
2. **训练上下文自动加载／卸载 FSDP**：进入 `old_log_prob`（`eval_mode`）和 `update_actor`（`train_mode`）时，[`BaseEngineCtx._context_switch`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/base.py#L315-L353) 自动按需驱动 [`FSDPEngine.to`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/fsdp/transformer_impl.py#L800-L830)：
   - `eval_mode` 只把参数拉上 GPU（`optimizer=False, grad=False`），把 `24.45 GiB` 优化器留在 Host DRAM。
   - `train_mode` 拉上参数与优化器；退出 `EngineTrainModeCtx.__exit__`（`transformer_impl.py#L1101-L1106`）时**先执行 `optimizer_zero_grad()` 清空梯度**，再把状态卸载回 CPU，避免梯度额外占用 Host DRAM 和 PCIe 带宽。
   - 底层函数位于 [`verl/utils/fsdp_utils.py#L168-L253`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/fsdp_utils.py#L168-L253)：FSDP1 走 `handle.flat_param_to(torch.device("cpu"), non_blocking=True)` + `empty_cache()`；**FSDP2 刻意使用 `model.to("cpu", non_blocking=False)`（`L196-L202`）**，注释明确指出 `FSDPModule._apply` 会在 `model.to()` 内部读取 CPU 数据做不均匀分片填充或锁页，若异步拷贝未完成将读到脏数据；优化器卸载 `offload_fsdp_optimizer` 则遍历 `optimizer.state[param]` 的每个 Tensor 调用 `.to("cpu", non_blocking=True)`。
3. **两阶段唤醒与跨卡全局栅栏（`engine_workers.py#L871-L931`）**：每步训练结束，`on_step_end()` 触发 `update_weights(mode="naive")`，严格按下面 5 步执行（本地归档 [engine_workers.py-colocate-update-weights.txt](evidence/upstream/verl/engine_workers.py-colocate-update-weights.txt)）：

```python
# verl/workers/engine_workers.py#L871-L930 (verl 60340a1, 精简核心两阶段序列)
set_expandable_segments(False)
get_torch_device().empty_cache()

# 阶段 A: 仅唤醒 vLLM weights 池（KV Cache 保持休眠），流式写入新权重
await self.rollout.resume(tags=["weights"])
per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(...)
await self.rollout.update_weights(per_tensor_param, ..., global_steps=global_steps)

# 阶段 B: 先卸载 FSDP 参数并清空分配器缓存，再全局 barrier 等待所有 rank 清场
if self.actor.engine.is_param_offload_enabled:
    self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
get_torch_device().synchronize()
get_torch_device().empty_cache()
await asyncio.to_thread(torch.distributed.barrier)

# 确认全员释放 HBM 后，再映射几十 GiB 的 KV Cache 物理页
await self.rollout.resume(tags=["kv_cache"])
set_expandable_segments(True)
```

看那一行 `await asyncio.to_thread(torch.distributed.barrier)`（`L925`）：为什么本地 `synchronize()` + `empty_cache()` 还不够？因为一个 vLLM Rollout 副本横跨多张 TP 卡（例如 `TP=4`），`resume(tags=["kv_cache"])` 由 leader rank 发起并同时在 4 张卡上映射 KV 物理页；如果 rank 0 已经卸载完 FSDP 参数并通知 vLLM 唤醒 KV，但同副本的 rank 3 还没跑完 `empty_cache()`，rank 3 就会瞬间 OOM！这一行全局栅栏正是多卡共置工程稳定性的关键护栏。

### 4.3 回答问题三：`verl` 的三种执行模式与 `separate_async` 动态借卡机制

在 `verl/trainer/ppo/v1/` 中，除了共置同步（`trainer_sync.py`），还有两种针对长尾与分离场景的演进模式：

1. **共置部分异步（`PPOTrainerColocateAsync`）**（[`trainer_colocate_async.py#L20-L50`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_colocate_async.py#L20-L50)）：
   - 依然共置全集群 GPU，但 `on_sample_end()` 在 `sleep_replicas()` 之前先调用 **`abort_replicas()`**，主动打断仍在拖尾的长序列并保留已生成前缀，攒够一批立刻切入训练；`on_step_end()` 同步完权重后调用 `resume_generation_replicas()` 续跑。它用少量有界陈旧度（Partial Rollout）消除了共置模式最痛的同步长尾气泡，且仍享受 100% 集群无跨池配比失衡的优势！
2. **分离异步 + 动态借卡（`PPOTrainerSeparateAsync`）**（[`trainer_separate_async.py#L46-L230,L341-L445`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_separate_async.py#L46-L230)）：
   - Rollout 池运行在 `RolloutMode.STANDALONE`（`vllm_async_server.py#L1051-L1067` 直接跳过 `sleep`/`wake_up`，并可独立配置更高的 `standalone_gpu_memory_utilization`，见 `L165-L167`）；强制使用 `nccl`/`nixl`/`mooncake` 等跨池权重传输引擎（禁止 `naive`/`vllm_ipc`，`L69-L72`）。
   - **面对长回复漂移导致训练池饥饿时的绝招——`HybridRolloutSwitchConfig`**（[`config.py#L72-L88`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/config/config.py#L72-L88)）：当 `enable_switch=True` 时，每步结束 `on_step_end()`（`L357-L380`）都会用实测滑动窗口统计**往返切换耗时** `effective_switch_cost` 与**历史每样本等待耗时** `per_sample_time`，计算把训练卡临时借给 Rollout（理论加速倍率 $S = \frac{N_{\text{trainer}} + N_{\text{rollout}}}{N_{\text{rollout}}} = \frac{N_{\text{GPU}}}{N_R}$）能否赚回切换成本：
     $$
     \text{benefit} = \text{remaining} \cdot t_{\text{sample}} \cdot \left(1 - \frac{1}{S}\right) > \text{effective\_switch\_cost}
     $$
     只有严格满足该不等式时，才调用 `switch_to_rollout()` 唤醒训练卡上的 Hybrid 副本并挂进全局负载均衡器；一旦回放池可采样数达到自适应阈值 `_switch_threshold()`，立刻 `remove_replicas_from_balancer()` → `abort_replicas(reject_request=True)` → `sleep_replicas()` 切回训练（`switch_to_trainer()`，`L435-L442`）。

### 4.4 与三篇原始论文的对应与演进差异

- **HybridFlow / `verl`（Sheng et al., EuroSys 2025, `arXiv:2409.19256`, Section 4–6）**：论文提出灵活的多角色设备映射（PPO 四模型 $B_4 = 15$ 种放置组合）与 3D-HybridEngine 零冗余重分片和 CPU 卸载；当前 `verl` `60340a1` 在此基础上进一步接入了 vLLM V1 `CuMemAllocator` `sleep(level=2)` 两阶段唤醒，并扩展出 `colocate_async` 与 `separate_async + HybridRolloutSwitchConfig`，将静态离线 Auto-Mapping 升级为在线动态借卡。
- **AReaL（Fu et al., NeurIPS 2025, `arXiv:2505.24298`, Section 3–4）**：论文系统剖析了长思维链推理 RL 下同步共置的长尾空转问题，提出完全分离的异步 Rollout／Training 池、权重更新时的在途打断机制与陈旧度感知 Decoupled PPO，并在其推理基准上报告最高 $2.77\times$ 端到端加速（该数字受制于特定长尾负载，不可直接外推至短回复或强同策略任务）。`verl` 的 `separate_async` + `DetachActorWorker`（通过 `save_model_to_cpu`/`restore_model_from_cpu` 维持稳定 $\pi_{\text{old}}$，`L202-L229`）正是同源思想的工程落地。
- **OpenRLHF（Hu et al., `arXiv:2405.11143`）**：早期主打基于 Ray 的全分离多池架构以绕开 70B 显存瓶颈，随后同样在中小集群场景补齐了共置 Hybrid Engine 与 `--vllm.enable_sleep`／`--ds.enable_sleep`，印证了“小／稳用共置 + 休眠，大／长尾用分离异步 + 弹性调节”的架构收敛。

更详尽的论文章节对照见 [evidence/paper-notes.md](evidence/paper-notes.md)。

---

## 5. 工程上怎样选择与验证

有了共置切换成本 $T_{\text{switch,coloc}}$ 的精确账本，现在我们把视角拉升到整套 **64 卡 70B GRPO 集群**（$B_{\text{prompt}} = 64$、$G = 8 \Rightarrow 512$ 条轨迹／步、$L_{\text{in}} = 1024$、$E_{\text{ppo}} = 1$），定量比较共置与分离在回复长度 $L_{\text{out}} \in [256, 8192]$ 漂移过程中的真实表现。

### 5.1 集群步耗时闭式解析模型（理论推导与假设边界）

> **口径声明**：以下模型参数为基于 70B BF16 H100 量级推导的**解析教学估算参数**（Prefill $1800\text{ tok/(s}\cdot\text{GPU)}$、Decode $140\text{ tok/(s}\cdot\text{GPU)}$、GRPO 训练包含 `old_log_prob` + `ref_log_prob` + 带重计算反向共 $12P = 840\text{ GFLOPs/tok}$，按 45% MFU 折算约 $530\text{ tok/(s}\cdot\text{GPU)}$；共置切换耗时直接承接第 3 节 `sleep(level=2)` 结果 $6.3777\text{ s}$，分离跨池同步停顿取 $1.50\text{ s}$），并在纯 CPU 仿真脚本 [answers.py](code/answers.py) 中复算；它揭示的是精确的量纲关系与拐点结构，**不可替代具体机型上的 GPU 端到端实测**。

令单步 Rollout 与训练总工作量（单位 $\text{GPU}\cdot\text{s}$）分别为：

$$
W_R(\alpha_{\text{tail}}) = B_{\text{seq}}\!\left(\frac{L_{\text{in}}}{r_{\text{prefill}}} + \alpha_{\text{tail}}\cdot\frac{L_{\text{out}}}{r_{\text{decode}}}\right),
\qquad
W_T = \frac{B_{\text{seq}}(L_{\text{in}} + L_{\text{out}}) E_{\text{ppo}}}{r_{\text{train}}}
$$

其中 $\alpha_{\text{tail}}$ 为长尾等待膨胀系数（同步整批等待取 $\alpha_{\text{sync}} = 1.40$，异步流式取 $\alpha_{\text{async}} = 1.05$）。五种架构的单步耗时为：

1. **共置同步（Colocated Sync）**：$T_{\text{coloc}} = \frac{W_R(\alpha_{\text{sync}}) + W_T}{N_{\text{GPU}}} + T_{\text{switch,coloc}}$
2. **分离同步（Disaggregated Sync）**：$T_{\text{disagg-sync}} = \frac{W_R(\alpha_{\text{sync}})}{N_R} + \frac{W_T}{N_T} + T_{\text{sync,rdma}}$
3. **分离异步静态切分（Disaggregated Async Static）**：$T_{\text{disagg-async}} = \max\!\left(\frac{W_R(\alpha_{\text{async}})}{N_R},\;\frac{W_T}{N_T}\right) + T_{\text{sync,rdma}}$
4. **分离异步理想切分（Oracle Split，按 $TP=4$ 对齐）**：在所有合法 $N_R \in \{4, 8, \dots, 60\}$ 中取 $\min T_{\text{disagg-async}}$
5. **分离异步 + `verl` 动态借卡（Hybrid Lending）**：当 Rollout 成为瓶颈且 $\text{benefit} = (T_R - T_T)(1 - N_R / N_{\text{GPU}}) > T_{\text{switch,lend}}$ 时：
   $$
   T_{\text{hybrid-lend}} = T_T + T_{\text{switch,lend}} + \frac{T_R - T_T}{N_{\text{GPU}} / N_R} + T_{\text{sync,rdma}}
   $$

### 5.2 回复长度漂移全景对照表（64 卡，初始按短回复调优为 `32R : 32T`）

以下数据全部来自本节练习二实测导出 [results.json](evidence/runs/cpu/results.json)（`sweep_static_32R_32T`）：

| 平均回复 $L_{\text{out}}$ | 最优切分 $(N_R^*:N_T^*)$ | 共置同步 | 分离同步（`32:32`） | 分离异步静态（`32:32`） | 静态池集群空转率 | 分离异步 + 动态借卡 | 理想动态切分（Oracle） |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `32 : 32` | `50.73 s` | `90.20 s` | **`41.32 s`** | `1.48%` | `41.32 s`（未触发） | `41.32 s` |
| `512` | `40 : 24` | `75.07 s` | `138.89 s` | `72.04 s` | `17.13%` | `66.33 s`（触发） | **`63.33 s`** |
| `1024` | `44 : 20` | `123.76 s` | `236.27 s` | **`133.48 s`**（反输共置！） | `26.58%` | `104.78 s`（触发） | **`100.42 s`** |
| `2048` | `44 : 20` | `221.14 s` | `431.02 s` | **`256.36 s`**（反输 15.9%） | `31.81%` | **`181.68 s`**（反超 Oracle！） | `186.85 s` |
| `4096` | `48 : 16` | `415.89 s` | `820.53 s` | **`502.12 s`**（反输 20.7%） | `34.56%` | `335.47 s`（触发） | **`335.25 s`** |
| `8192` | `48 : 16` | `805.40 s` | `1599.54 s` | **`993.64 s`**（反输 23.4%） | `35.98%` | **`643.06 s`**（反超 Oracle！） | `662.93 s` |

请细品这张表暴露出的**四个反直觉但极为关键的工程真相**：

1. **分离同步全线溃败**：在所有回复长度下，`分离同步` 都比 `共置同步` 慢 **$1.78\times$—$1.99\times$**，直观印证了第 2.4 节的 Cauchy-Schwarz 定理。
2. **静态分离异步存在精确的“漂移翻转拐点”**：
   - 在 $L_{\text{out}} = 256$ 时，`32R : 32T` 切分恰好匹配（空转率仅 `1.48%`），分离异步以 `41.32 s` 领先共置同步 `50.73 s` 达 **18.5%**。
   - 然而随着回复长度增长，Decode 占比持续攀升，最优配比从 `32:32` 一路飘移到 `48:16`。精确搜索表明，一旦 $L_{\text{out}} \ge \mathbf{634\text{ tokens}}$，静态 `32R : 32T` 就会**正式反输给共置同步**！到了 $L_{\text{out}} = 4096$，整机有 `34.56%` 的 GPU 时间彻底空转（意味着 32 张训练卡自身闲置率接近 `69.1%`！），步耗时飙到 `502.12 s`，反比共置同步（`415.89 s`）慢 **20.7%**！
   - 反向亦然：如果一开始为了长回复按 `48R : 16T` 切分，训练初期 $L_{\text{out}} = 256$ 时 48 张 Rollout 卡会大规模干等训练池，集群空转率高达 **`49.24%`**，单步 `78.78 s` 惨败给共置的 `50.73 s`（见 [results.json](evidence/runs/cpu/results.json) `sweep_static_48R_16T`）。
3. **动态借卡居然能反超按 $TP=4$ 对齐的静态 Oracle！**
   - 看 $L_{\text{out}} = 2048$（`181.68 s` vs `186.85 s`）和 $L_{\text{out}} = 8192$（`643.06 s` vs `662.93 s`）：静态池必须按 `TP=4` 的整数倍跳变，在 `8192` 下连续最优值是约 `50.1R : 13.9T`，量化到 `48R : 16T` 后依然残余约 `26.25 s` 量化气泡；而 **Hybrid Lending 在时间维度借用训练池**，相当于实现了**连续的小数卡数配比**，仅花 `6.38 s` 切换成本就吃掉了 `26.25 s` 气泡！
4. **如果共置本身通过部分中断（`colocate_async`）把长尾压到 $\alpha_{\text{sync}} = 1.05$ 会怎样？**
   - 看 [results.json](evidence/runs/cpu/results.json) 中的 `low_tail_sweep_32R_32T`：当共置与分离的尾部系数齐平为 `1.05` 时，静态 `32R : 32T` 早在 **$L_{\text{out}} \ge 352\text{ tokens}$** 就输给共置；而且在 $L_{\text{out}} \ge 2048$ 的长回复区间，共置模式（`180.18 s` / `333.97 s` / `641.56 s`）**反过来全面领先所有分离模式**——因为 `6.38 s` 的切换开销在 `300—600 s` 的长步中被摊薄到不足 `2%`，而共置拥有天然零量化气泡的 100% 全卡利用率！

### 5.3 工程决策矩阵与线上排障清单

| 场景特征 | 推荐架构 | 核心配置要点与防雷项 |
| --- | --- | --- |
| 中小集群（8—64 卡）、严格 On-Policy、回复长度中等或剧烈漂移 | **共置同步 (`PPOTrainerSync`)** | 开启 `param_offload=True` + `optimizer_offload=True` + vLLM `sleep(level=2)` + 两阶段唤醒；检查 `ulimit -l` 锁页配额与单机 Host DRAM 余量 |
| 中等集群（16—128 卡）、长 CoT 重尾严重、希望免去跨池配比运维 | **共置部分异步 (`PPOTrainerColocateAsync`)** | 开启 `abort_replicas` 打断长尾，享受全卡零配比失衡的同时把 $\alpha_{\text{tail}}$ 压低至接近 $1.05$ |
| 超大集群（128+ 卡）、短至中长回复（切换开销占比高）、或需异构机型（如推理卡与训练卡分离） | **分离异步 (`PPOTrainerSeparateAsync`) + 动态借卡 (`enable_switch=True`)** | 用 `nccl`/`nixl`/`mooncake` 同步权重；监控 `separate_async/switch/idle` 与 `decision/remaining` 防止静态配比漂移；注意 `enable_switch=True` 不可与 Rollout 内部 PD 分离同时开启 |

**线上排障三板斧**：

1. **进程无 CUDA 报错却被 `exit 137` 秒杀**：立刻检查 `dmesg -T | grep -i oom` 与 `/proc/meminfo` 的 `MemAvailable`／`Unevictable`；确认 `vLLM` 是否因 LoRA／MTP／稀疏更新降级到了 `sleep(level=1)` 导致单机 8 卡 Host DRAM 翻倍。
2. **`update_weights` 或 `wake_up` 偶发单个 rank OOM**：确认没有在 vLLM 唤醒路径保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；确认已走两阶段唤醒且在 `resume(tags=["kv_cache"])` 前存在跨 rank `torch.distributed.barrier()`；确认 DP > 1 时通过 `engine.sleep()` 而非 `collective_rpc("sleep")` 休眠全部分片。
3. **切换耗时是理论估算的 2 倍以上**：在 Profiler 时间线上核查 `cudaMemcpy` 是否命中 Pinned Memory（观察是否出现 pageable staging 拷贝或 `cudaHostRegister failed` 警告），以及双路 NUMA 绑核是否造成跨 Socket QPI／UPI 流量。

---

## 6. 代码练习

本节两道练习均使用纯 Python 3.12 标准库，无需 GPU 即可在普通 CPU 环境下完整运行和验证。起始代码框架在 [code/exercises.py](code/exercises.py)，完整参考答案在 [code/answers.py](code/answers.py)，单元测试在 [code/test_answers.py](code/test_answers.py)。

### 练习一：构建共置 RL 的 HBM + Host DRAM + PCIe 切换仿真器

**目标**：实现 `effective_pcie_bw_per_gpu(spec, pcie)` 与 `simulate_colocated_step(spec, pcie, policy)`，给定模型规模、节点硬件规格、PCIe 双路竞争参数与卸载／休眠策略，精确计算单步内 5 个阶段（Rollout、`old_log_prob`、Train、Weight Sync Stage A、Weight Sync Stage B）的每卡 HBM 峰值、单机 Host DRAM 峰值、每卡 PCIe 搬运量与总切换耗时。

**输入与输出**：
- 输入：`ModelClusterSpec`、`PCIeLinkSpec`、`OffloadPolicy`（均已定义在 [code/exercises.py](code/exercises.py) 中，含严格参数校验）。
- 输出：`ColocatedMemoryReport`（含 `hbm_oom`、`host_dram_oom`、各阶段 GiB 明细、`effective_pcie_gib_s_per_gpu`、`pcie_transfer_gib_per_gpu` 与 `total_switch_seconds`）。

**约束与验收条件**：
1. 全部容量以二进制 GiB（$1024^3\text{ B}$）计算，保留 4 位小数。
2. 正确建模双路 Socket 带宽上限竞争（`min(per_gpu_pinned_gib_s, socket_dram_bw_cap_gib_s / gpus_per_socket)`）及可分页内存折损。
3. 在 70B 4 机 32×80 GiB（512 GiB Host DRAM）配置下：验证 `no_offload` 与 `optimizer_only` 触发 HBM OOM；`sleep(level=1)` 触发 Host DRAM OOM；`sleep(level=2)` 双安全且相比 `level=1` 精确省下 $8 \times M_{\text{vllm,w}}$ 单机 Host DRAM 和 $2 \times M_{\text{vllm,w}}$ 单卡 PCIe 拷贝。
4. 在 32B 单机 8×80 GiB（`rollout_gpu_mem_util=0.90`）配置下：验证两阶段唤醒安全而单阶段唤醒在 Sync Stage A 触发 HBM OOM。

<details>
<summary>详解与参考答案</summary>

#### 核心推导思路

1. **带宽竞争公式**：每路 Socket 挂接 $g_s = N_{\text{host}} / N_{\text{socket}}$ 张 GPU，锁页模式下单卡有效带宽受限于单卡链路与 Socket 均分带宽的较小值；非锁页时再乘以 `pageable_efficiency`。
2. **分阶段 HBM 叠加逻辑**：
   - **Rollout**：CUDA/NCCL 基底 + vLLM 全量常驻（权重 + 运行时/CUDA Graph + KV Cache）+ 未被卸载的 FSDP 状态。
   - **Logprob（`eval_mode`）**：若 `vllm_sleep_level == 0` 则叠加上 vLLM 全量，否则 vLLM 物理页归零；仅加载 FSDP 参数、All-Gather 预取层与评估激活（优化器仅在未卸载时常驻）。
   - **Train（`train_mode`）**：FSDP 参数 + 梯度 + 优化器 + All-Gather + 训练激活全量在卡（若未睡 vLLM 再叠加 vLLM 全量）。
   - **Sync Stage A**：FSDP 参数 + All-Gather + IPC 同步桶 + vLLM 权重与运行时；**若 `two_stage_wake_up=False`（或 `level=0`），KV Cache 也会叠加在这一阶段**，造成峰值跳涨。
   - **Sync Stage B**：FSDP 参数已卸载并过全局 `barrier`，等效于 Rollout 稳态显存。
3. **Host DRAM 与 PCIe 账本**：
   - `sleep(level=1)` 备份 `vllm_weight + runtime_cudagraph`（每步 D2H + H2D 共 $2\times$）；`sleep(level=2)` 仅备份 `runtime_cudagraph`（权重直接丢弃，零 Host 备份、零 PCIe 拷贝）。
   - 若关闭 `keep_params_between_eval_and_train`，`eval_mode` 退出与 `train_mode` 进入之间会多出一次 $2 \times M_{\text{param}}$ 的无效来回拷贝；若关闭 `zero_grad_before_offload`，梯度也会占一份 Host DRAM 与 $2 \times M_{\text{grad}}$ PCIe 流量。

#### 完整代码与复现命令

完整参考实现见 [code/answers.py](code/answers.py)（`effective_pcie_bw_per_gpu` 与 `simulate_colocated_step`），单元测试见 [code/test_answers.py](code/test_answers.py)（`TestExercise1ColocatedMemoryAndSwitch`）。

```bash
cd wiki/10-post-training-and-rl-infra/02-colocated-vs-disaggregated-offloading
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir /tmp/sec-10-02-run
```

#### 预期关键结果（实测归档见 [results.json](evidence/runs/cpu/results.json)）

- 70B 单机 8×80 GiB（`FSDP=8`）：优化器分片 `97.7889 GiB`，训练峰值 `155.6448 GiB`（`hbm_oom=True`）。
- 70B 4 机 32×80 GiB（`FSDP=32, TP=4`，锁页 `16.0 GiB/s`）：
  - `no_offload_no_sleep`：峰值 `119.8559 GiB`（`hbm_oom=True`）。
  - `optimizer_offload_only_no_sleep`：Rollout `72.0745 GiB`，训练 `119.8559 GiB`（`hbm_oom=True`）。
  - `full_offload_sleep_level1`：HBM `68.0 GiB` 安全，但单机 Host DRAM `572.9444 GiB > 512 GiB`（`host_dram_oom=True`），单卡 PCIe `127.2361 GiB`，切换 `10.4523 s`。
  - `full_offload_sleep_level2`：HBM `68.0 GiB` 与 Host DRAM `312.174 GiB` 双安全，单卡 PCIe `62.0435 GiB`，切换 `6.3777 s`（退化为 Pageable 时切换增至 `10.2554 s`）。
- 32B 单机 8×80 GiB（`util=0.90`）：两阶段唤醒 Sync Stage A 为 `33.2144 GiB`（全程峰值 `77.4673 GiB`，安全），单阶段唤醒 Sync Stage A 飙升至 `81.8132 GiB`（`hbm_oom=True`）。

#### 常见错误与边界条件

- **混淆 GB ($10^9$) 与 GiB ($2^{30}$)**：70B BF16 是 $140\text{ GB} \approx 130.39\text{ GiB}$，差值达 7.4%，足以误判临界 OOM。
- **漏算单机 8 卡 Host 放大倍数**：单卡 Host 备份 `63.62 GiB` 看起来不多，乘以 8 卡再加 OS／Ray 基底就会击穿 512 GiB 宿主机。
- **忘记 `CuMemAllocator` 的 CPU 备份默认常驻**：备份缓冲区在首次 `sleep` 时通过 `mmap` 创建并复用到后续步，计算峰值 Host DRAM 时必须把 FSDP 备份和 vLLM 备份同时计入。

</details>

### 练习二：构建共置 vs 分离集群步吞吐与回复长度漂移对比器

**目标**：实现 `workload_gpu_seconds`、`evaluate_strategies`、`sweep_response_lengths` 与 `find_drift_crossover_length`，在固定规模集群（$N_{\text{GPU}} = 64$、$TP$ 分配粒度为 $4$）上量化对比共置同步、分离同步、静态分离异步、动态借卡（精确复现 `verl` `PPOTrainerSeparateAsync` 门禁）与理想动态切分（Oracle）在 $L_{\text{out}} \in [256, 8192]$ 上的步耗时与空转率。

**输入与输出**：
- 输入：`ClusterWorkloadSpec`、`response_len`（或长度序列）与静态切分的 `static_rollout_gpus`（要求为 `tp_granularity` 的正倍数且严格小于 `total_gpus`）。
- 输出：`StrategyComparison`（含 5 种策略步耗时、静态池瓶颈方与集群空转率、Oracle 最优 $(N_R^*, N_T^*)$、动态借卡是否触发及收益秒数），以及精确的 Rollout 漂移翻转回复长度 `find_drift_crossover_length`。

**约束与验收条件**：
1. 零切换开销下验证 Cauchy-Schwarz 下界：`disagg_sync_static_s >= disagg_sync_optimal_s > coloc_sync_s`。
2. 在标准 64 卡 70B 参数与静态 `32R : 32T` 切分下：验证 $L_{\text{out}} = 256$ 时分离异步胜出，而到达精确漂移拐点后静态分离异步反输共置同步，且 Oracle 的最优 $N_R^*$ 随 $L_{\text{out}}$ 单调非减。
3. 验证 `verl` 动态借卡门禁：训练池为瓶颈时绝不触发；收益不大于切换开销时绝不触发；Rollout 严重瓶颈时触发且保证步耗时严格优于静态分离异步。

<details>
<summary>详解与参考答案</summary>

#### 核心推导思路

1. **分离同步的 Cauchy-Schwarz 解析下界**：在给定 $W_R, W_T$ 与 $N_R + N_T = N$ 时，令 $\frac{\partial}{\partial N_R}\left(\frac{W_R}{N_R} + \frac{W_T}{N - N_R}\right) = 0$ 得最优连续切分 $N_R^{\text{cs}} = N\frac{\sqrt{W_R}}{\sqrt{W_R}+\sqrt{W_T}}$，对应最小同步耗时为 $\frac{(\sqrt{W_R}+\sqrt{W_T})^2}{N} + T_{\text{sync,rdma}}$。
2. **静态分离异步的双端失衡窗口**：
   - 当 $L_{\text{out}}$ 极短时（如 `64` token），Prompt Prefill + 全序列训练导致 $T_T > T_R$，Rollout 池空转；
   - 当 $L_{\text{out}}$ 适中时，两池均衡，分离异步凭借省掉卸载切换并削弱同步长尾而胜出；
   - 当 $L_{\text{out}}$ 继续漂移拉长时，$T_R > T_T$ 且差距随 $L_{\text{out}}$ 线性放大，训练池大规模空转，跨过精确拐点 $L_{\text{out}}^*$ 后被共置同步反超。因此 `find_drift_crossover_length` 必须限定 `bottleneck == "rollout"`，避免把极短序列时的“训练侧瓶颈失衡”误判为长回复漂移拐点！
3. **`verl` 动态借卡门禁**：仅当 $T_R > T_T$ 时计算剩余等待 $\Delta T = T_R - T_T$、借卡加速倍率 $S = N_{\text{GPU}} / N_R$ 与节省收益 $\text{benefit} = \Delta T \cdot (1 - 1/S)$；当且仅当 $\text{benefit} > T_{\text{switch,lend}}$ 才触发借卡，借卡后剩余工作量被全集群 $N_{\text{GPU}}$ 共同消化，耗时变为 $T_T + T_{\text{switch,lend}} + \Delta T / S + T_{\text{sync,rdma}}$，数学上保证只要成本估计准确就绝不劣化。

#### 完整代码与预期实测结果

完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)（`TestExercise2ColocatedVsDisaggregated`），完整 JSON 导出见 [results.json](evidence/runs/cpu/results.json)：

- **标准长尾（$\alpha_{\text{sync}} = 1.40, \alpha_{\text{async}} = 1.05$，`32R : 32T`）**：
  - Rollout 漂移翻转拐点：`L_out = 634 tokens`（`633` 时静态分离仍占优，`634` 起正式反输共置同步）。
  - $L_{\text{out}} = 256$：静态分离异步 `41.3222 s` 领先共置 `50.7296 s`（领先 18.5%）。
  - $L_{\text{out}} = 4096$：静态分离异步跌至 `502.1222 s`（反输共置 `415.8918 s`），开启 `verl` 动态借卡后立刻拉回至 `335.4718 s`，几乎追平理想切分 `335.2481 s`。
  - $L_{\text{out}} = 8192$：动态借卡 `643.0582 s` 甚至反超受 $TP=4$ 离散约束的 Oracle `662.9281 s`。
- **低长尾对照（$\alpha_{\text{sync}} = \alpha_{\text{async}} = 1.05$，模拟 `colocate_async`）**：
  - 静态 `32R : 32T` 的翻转拐点提前至 `L_out = 352 tokens`；且在 $L_{\text{out}} \ge 2048$ 时共置模式全面夺回第一名。

#### 需要额外硬件验证的边界

本模型将 Decode 与训练吞吐率视为常数，忽略了超长上下文（$L > 8\text{K}$）下二次方 Attention 计算、KV Cache 逼近上限引发的并发度回落以及真实多机 RDMA 拥塞抖动；线上落地前必须结合目标模型的真实 Profiling 数据校准 $r_{\text{prefill}}, r_{\text{decode}}, r_{\text{train}}$ 与 $T_{\text{switch}}$。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 既然 FSDP 已经把 70B 参数分片到 32 张卡上，每卡训练参数才 4 GiB，为什么共置 vLLM 还会显存爆炸？ | 两个原因叠加：① 训练期每卡还有 `24.45 GiB` FP32 优化器、`4.07 GiB` 梯度和 `16 GiB` 激活，本身就要近 `58 GiB`；② 推理侧 vLLM 的权重按 `TP`（如 `TP=4` 每卡 `32.60 GiB`）而非 `FSDP=32` 切分，加上 `26.90 GiB` 预分配 KV Cache 池又要占 `62 GiB`。两者不时分复用，总需求近 `120 GiB` 直接击穿 `80 GiB` HBM。 |
| **实现分析** | vLLM 的 `sleep(level=1)` 和 `sleep(level=2)` 底层到底差在哪里？为什么休眠释放了几十 GiB 显存后 CUDA Graph 竟然不用重录？ | 底层靠 `csrc/cumem_allocator.cpp` 调用 CUDA VMM API：首次 `my_malloc` 用 `cuMemAddressReserve` 锁定虚拟地址 `d_mem`；休眠时 `unmap_and_release` 只调 `cuMemUnmap` + `cuMemRelease` 释放物理 HBM，**故意不调 `cuMemAddressFree`**，因此 CUDA Graph 里的虚拟指针全部保持有效，唤醒时 `cuMemCreate` + `cuMemMap` 重新把物理页挂回同一 VA。`level=1` 会把 `weights` 经 `cudaMemcpy` 备份到主机锁页内存，适合权重不会被覆盖的场景（如 Reward/Teacher 或仅同步 LoRA adapter）；`level=2` 把权重标记为 `discardable` 直接丢弃、零 CPU 备份零 PCIe 搬运，因为随后 `update_weights` 会写入新权重。 |
| **方案选择** | 我们团队准备做 64 卡数学长 CoT 推理 GRPO，应该选共置同步、共置异步、纯分离异步还是分离异步加动态借卡？ | 绝不选“分离同步”（Cauchy-Schwarz 证明无重叠必亏近半算力）。若要求严格 On-Policy 且长尾不极端，选共置同步 + `sleep(level=2)`；若允许少量部分打断陈旧度又想免去运维配比，`PPOTrainerColocateAsync` 既消长尾又保持 100% 零配比失衡；若进入百卡以上大规模且希望持续流式生成，应选分离异步 **并打开动态借卡（`HybridRolloutSwitchConfig`）或弹性重配比**，防止训练中回复长度从几百 token 涨到数千 token 时静态 $(N_R, N_T)$ 切分把训练池饿死。 |
| **排障验证** | 线上共置 RL 跑起来后出现两个怪象：① 没有任何 CUDA OOM 日志但 Worker 突然 `exit 137`；② `wake_up` 偶发单个 rank CUDA OOM。怎么定位与修复？ | ① `exit 137` 是 Linux Host OOM Killer：查 `dmesg` 和 `/proc/meminfo`，核对单机 8 卡 Host 卸载总量是否撑爆宿主机内存，重点排查 vLLM 是否因 LoRA／MTP／稀疏同步配置退回了 `sleep(level=1)`（仅此一项 70B 8 卡就多吃 `260.8 GiB` Host RAM）。② 单个 rank 唤醒 OOM 重点查三条：是否开启了与 `CuMemAllocator` 冲突的 `expandable_segments:True`；是否在 `resume(tags=["weights"])` 与 `resume(tags=["kv_cache"])` 之间先卸载 FSDP 参数并执行了全 rank `torch.distributed.barrier()`；DP > 1 时是否误用 `collective_rpc("sleep")` 漏睡了其他 DP 分片。 |

---

## 8. 适用范围与延伸

- **本节的简化与未验证边界**：
  1. 显存与吞吐模型针对 Dense Transformer（70B／32B GQA）构建，未显式展开 MoE 专家并行（EP）激活显存波动与全连接 All-to-All 通信；
  2. 练习二假设每卡 Prefill／Decode／Train 吞吐率在扫频区间内恒定，未计入 $L > 8\text{K}$ 时的二次方 Attention 算力增长、KV Cache 满载导致的有效 Batch 收缩以及异步 Off-Policy 陈旧度对最终 Reward 收敛质量的算法影响；
  3. 全部数值实验均在 CPU 环境下通过解析模型与状态机完成（见 [review.md](review.md) 运行记录），未在真实多机 H100／NVLink／InfiniBand 集群上采集实测硬件 Trace。
- **前后衔接与下一步问题**：
  - 本节解决了**“训练与推理放在哪里、怎么腾显存、切换代价怎么算”**；但无论是共置两阶段唤醒中的 `update_weights`，还是分离异步里的跨池广播，都绕不开下一节的核心难题——当训练侧用 FSDP／Megatron 3D 并行切分权重、而 Rollout 侧用 vLLM 不同的 TP／EP 布局持有权重时，**上百 GB 权重怎样在不 OOM 的前提下亚秒级重分片并同步到所有推理副本？** 请继续阅读下一节 [10.03 训练到 Rollout 权重同步与重分片](../03-weight-sync-resharding-training-to-rollout/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
