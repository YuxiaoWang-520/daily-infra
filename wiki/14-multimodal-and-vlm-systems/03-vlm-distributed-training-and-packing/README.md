---
title: "多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？"
date: "2026-12-15"
timezone: "Asia/Shanghai"
status: published
chapter: "14-multimodal-and-vlm-systems"
section: "03"
article_id: "14.03"
topics: [VLM Distributed Training, Heterogeneous Parallelism, Frozen-Aware Pipeline, DP Load Balancing, Dual Packing cu_seqlens, Gradient Sync]
prerequisites: ["05.05", "07.03", "14.01"]
source_checked_at: "2026-12-15T11:02:00+08:00，固定 Megatron-LM main (9c48e978，最新核心标签 core_v0.20.1) 与 arXiv:2408.04275v4 / 2503.11367v4 / 2502.13923v1"
---

# 多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？

<!-- textbook-nav -->
> 所属章节：[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) ｜ 本节编号：`14.03` ｜ 发布日期：`2026-12-15`
> 上一节：[14.02 长视频与高帧率流式 VLM](../02-long-video-and-streaming-vlm/README.md) ｜ 下一节：[14.04 多模态服务化媒体 I/O 排障与 OOM 防护](../04-vlm-serving-media-io-and-oom/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：把多模态视觉语言模型（VLM）放进纯文本 LLM 的同构 4D 并行训练框架里，会在模型、数据、序列打包和梯度同步四处同时失灵——轻量视觉塔（ViT）被强行套进大 `TP`/`PP` 产生通信与气泡双重浪费，冻结模块把原本均衡的阶段耗时彻底打歪，纯文本与高分辨率图文／视频混训拖垮数据并行（DP）和流水线并行（PP）的木桶上限，而纯文本微批跳过视觉层更会直接触发 DDP／FSDP 集体通信死锁或梯度缩水。现代生产与研究系统（如 `Megatron-LM` 多模态／实验性 `MimoModel`、`DistTrain`、`Cornstarch` 与 `Qwen2.5-VL`）通过四层协同解决这一矛盾：**① 解耦并按冻结感知代价切分异构网格**（视觉塔用小 `TP`/高 `DP` 或独立网格，按 $T_l = F_l + B_{wl}[\neg f] + B_{dl}p$ 均衡 1F1B 阶段）；**② 批内 LPT 与批间 1F1B 尾部置小重排**消除跨 rank 与跨微批长尾；**③ 视觉双向与语言因果双空间 `THD` Packing**，在占位符展开与截断后同步夹紧去重 `cu_seqlens`；**④ 零损失锚点与全局 per-token 归一化／部分参与补偿**保证混合模态梯度严格等价。

前置阅读：[05.05 Pipeline Parallel 调度](../../05-distributed-parallelism/05-pipeline-parallel-schedules/README.md)、[07.03 长度分桶与 Sequence Packing](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md)、[14.01 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设你正在把一个 **`72B` 语言塔 + `6B` 视觉塔（如 `InternViT-6B` 或 `Qwen2.5-VL` 视觉塔）** 的 VLM 放上 `1,024` 张 GPU 做混合预训练或监督微调（SFT），训练数据混杂着四类样本：纯文本网页／代码（`0` 张图）、单图 OCR（`1` 张 `448×448` 图）、多图交错文档（`10` 张 `1024×1024` 图）以及分钟级视频抽帧（`64` 帧）。如果你直接复用纯文本训练的 `Megatron` 经验配置，上线第一天就会连撞四堵墙：

1. **阶段切分与并行度全错位**：`72B` LLM 需要 `TP=8, PP=8` 才放得下权重与激活；但 `6B` ViT 只有约三十多层窄网络，强行套用 `TP=8` 导致每层 AllReduce 通信占比飙升，放到独立 `Stage 0` 后，对齐阶段一旦冻结 ViT（`freeze_ViT=True`），`Stage 0` 反向几乎零计算，而冻结的 LLM 在训练中间 Projector 时却仍须反向传播激活梯度，导致某些阶段空转、某些阶段堵死。
2. **DP 慢卡与 1F1B 巨型气泡**：同一步全局批里，Rank 0 分到 `2` 条 `64` 帧视频样本，Rank 7 分到 `2` 条短纯文本样本。所有 DP rank 必须等到 Rank 0 跑完才能做梯度 AllReduce；而在 PP 内部，如果最慢的微批恰巧排在 1F1B 结尾排空区（cooldown），整条 `8` 阶段流水线都要为它白白停等。
3. **双空间序列打包相互打架**：`ViT` 是每张图各自独立的**双向自注意力**，`LLM` 则是整条样本内的**因果自注意力**；并且进 LLM 前要把 `1` 个 `<image>` 占位符展开成数百个视觉 patch token。如果用朴素二维 `[B, S]` 填充浪费 `60%` 以上算力，若只打包文本端而忘了对展开截断后的 `cu_seqlens` 做边界修正，FlashAttention 或 Mamba kernel 就会直接越界崩溃。
4. **纯文本微批引发 DDP Hang 或学习率隐形减半**：某一轮微批里 Rank 0 恰好全抽中纯文本（`0` 张图），而 `vision_projection`（或解冻的 `ViT`）开启了 `requires_grad=True`。Rank 0 跳过视觉前向后没有梯度落入通信桶，其余 rank 卡在 AllReduce 上无限超时；即便靠“假图前向”避开死锁，如果只有 `k` 个 DP rank 有图而 DDP 仍然除以总 rank 数 $D_{\text{vis}}$，视觉塔的等效学习率就会随纯文本比例波动缩水。

这四类事故共同指向本节唯一的核心问题：

> **多模态 VLM 分布式训练怎样协同解决“视觉塔与语言塔结构及冻结状态异构”、“样本模态与分辨率不均引起的 DP／PP 负载失衡”以及“双空间变长 Sequence Packing 与稀疏视觉梯度同步”问题？**

---

## 2. 先补齐必要基础：为什么 VLM 训练不能套用纯文本 4D 并行？

在看公式和框架前，先把四个高频基础概念就地定义清楚，并用一个能口算的小账本建立直觉。

### 2.1 四组核心概念的物理含义

- **模型异构（Model Heterogeneity）**：VLM 通常由“窄而批大、双向（或窗口）注意力的模态编码器（ViT）+ 轻量投影层（Projector）+ 宽而层深、因果注意力的语言塔（LLM）”串联而成。它们对张量并行（TP）、流水线并行（PP）和上下文并行（CP）的最优切分点完全不同。
- **数据梯度与权重梯度的分离（$B_{dl}$ vs. $B_{wl}$）**：反向传播经过任意层 $L_l$ 时要做两件事——对本层参数求导（耗时 $B_{wl}$，用于更新权重）和对输入激活求导（耗时 $B_{dl}$，用于把误差传回前一层）。**冻结（`requires_grad=False`）只能省掉 $B_{wl}$，只要前面还有可训练模块，$B_{dl}$ 依然必须执行**。
- **双空间 `THD` 打包（Dual-Space `THD` Packing）**：承接 [07.03](../../07-training-data-and-optimization/03-length-bucketing-sequence-packing/README.md)，`THD` 把 `[batch, seq_len, heads, dim]` 压平为 `[total_tokens, heads, dim]`，并用累积长度数组 `cu_seqlens = [0, l_1, l_1+l_2, ...]` 隔离边界。VLM 需要**两套独立的 `cu_seqlens`**：视觉侧按“每张图／每帧”隔开（双向注意力），语言侧按“每条拼接展开后的图文样本”隔开（因果注意力）。
- **部分参与梯度同步（Partial Participation Grad Sync）**：当一个全局步内并非每个视觉 DP rank 都分到图像时，纯文本 rank 必须参与通信拓扑（防死锁）且不能稀释有效梯度尺度。

```mermaid
flowchart TB
  subgraph D["① 数据层：异构模态负载均衡与双空间打包"]
    RAW["混合样本流<br/>纯文本 / 多图 / 长视频"] --> COST["估算样本双塔代价<br/>(视觉 patch 数 + LLM 序列长)"]
    COST --> REORDER["DP 组内 LPT 重排 (4/3 近似)<br/>+ 1F1B 微批排序 (小微批置尾)"]
    REORDER --> PACK["双空间 THD Packing<br/>ViT: vision_packed_seq_params (双向)<br/>LLM: packed_seq_params (因果 + 截断夹紧)"]
  end

  subgraph M["② 模型并行层：异构网格与冻结感知切分"]
    direction LR
    VIS["Vision Encoder 单元<br/>独立 (DP_vis, TP_vis, PP_vis)<br/>可设 freeze_ViT + 虚拟 CP 负载均衡"]
    PROJ["Projector 投影层<br/>无图微批触发 zero_projection_anchor"]
    BRIDGE["跨网格 Bridge<br/>ColocatedBridge (FAN_IN/OUT)<br/>或非共置 BridgeCommunicator"]
    LLM["LLM Backbone 单元<br/>(DP_lm, TP_lm, PP_lm, CP_lm)<br/>冻结时仍需 B_dl 反传给 Projector"]
    VIS --> PROJ --> BRIDGE --> LLM
  end

  subgraph G["③ 反向与梯度同步层：部分参与修正与统一归一化"]
    BWD["反向传播<br/>T_l = F_l + B_wl*(not frozen) + B_dl*has_trainable_before"]
    GSYNC["双域梯度归约<br/>LLM 按全局有效 token 数 N_global 平均<br/>Encoder 乘以 D_vis / k 修正部分有图 rank 偏差"]
    BWD --> GSYNC
  end

  PACK --> VIS
  PACK --> LLM
  LLM --> BWD
```

### 2.2 一个小账本：为什么“只看前向时间切分 PP”在对齐阶段会崩？

在传统纯文本 LLM 里，有一条几乎被当成公理的经验法则：$B_l \approx 2 F_l$（反向大约是前向的 `2` 倍）。于是切分 PP 阶段时，只要各阶段层数或前向耗时相等，1F1B 流水线就基本均衡。

但在 VLM **第一阶段模态对齐（Alignment）** 里，最常见的配置是**冻结 ViT 与冻结 LLM，只训练中间 2 层 MLP Projector**（`freeze_ViT=True, freeze_proj=False, freeze_LM=True`）。用 `Cornstarch`（`arXiv:2503.11367v4` §2.2 Fig. 1(b)）在 `SigLIP + Llama-3.2-1B`（开启激活重算）上的实测对比来看：

- 当三者全可训练时：Encoder 前向 `44.43 ms`、反向 `120.57 ms`（`B/F ≈ 2.71`）；LLM 前向 `140.39 ms`、反向 `375.93 ms`（`B/F ≈ 2.68`）。
- 当仅训练 Projector 时：Encoder 前向仍为 `44.26 ms`，反向骤降至 **`0.50 ms`**（省掉全部 $B_{wl}$ 与 $B_{dl}$）；而同样处于冻结状态的 LLM 前向 `138.33 ms`，反向却依然高达 **`284.50 ms`**（`B/F ≈ 2.06`）！

> **初学者最容易踩的直觉误区**：以为“`freeze_LM=True` 的语言塔不需要更新权重，所以它和冻结的 `ViT` 一样没有反向开销”。事实恰恰相反——因为可训练的 `Projector` 位于 `ViT` 之后、`LLM` 之前，损失函数（Loss）在 `LLM` 顶部计算，梯度必须一路穿过整座冻结的 `LLM`（消耗全部激活导数 $B_{dl}$）才能抵达 `Projector`；穿过 `Projector` 后，链式法则到此为止，前方的 `ViT` 才真正零反向。忽略这一点按“前向等分”或“冻结即零反向”来切 PP，会把 `LLM` 所在 stage 变成 `5` 倍慢卡。

---

## 3. 用具体例子走一遍：四步数字推演贯通全链路

下面用一组在普通 CPU 上就能手算复现的极简输入，完整走一遍本节的四个核心环节。所有数字均与 [cli.txt](evidence/runs/cli.txt) 和 [results.json](evidence/runs/cpu/results.json) 中的实测输出一一对应。

### 3.1 第一关：冻结感知 PP 阶段切分（`6` 层模型分 `3` 个 Stage）

假设一个迷你 VLM 由 `2` 层冻结 ViT（`vit_0`, `vit_1`）、`1` 层可训练 Projector（`proj`）和 `3` 层冻结 LLM（`llm_0`, `llm_1`, `llm_2`）构成，各层实测时间（单位 `ms`）为：
- `vit_0`, `vit_1`（`frozen=True`）：`F = 22.0`, `B_w = 40.0`, `B_d = 20.0`
- `proj`（`frozen=False`）：`F = 2.0`, `B_w = 2.0`, `B_d = 2.0`
- `llm_0`, `llm_1`, `llm_2`（`frozen=True`）：`F = 46.0`, `B_w = 65.0`, `B_d = 60.0`

按 `Cornstarch` §3.1 公式逐层追踪“前方是否有可训练层”标志 $p(L_l)$：
1. `vit_0`：`frozen=True` 且前方无层 $\Rightarrow p= \text{False} \Rightarrow B = 0 + 0 = 0.0\text{ ms}$，`1F+1B = 22.0 ms`。
2. `vit_1`：仍未遇到可训练层 $\Rightarrow p = \text{False} \Rightarrow B = 0.0\text{ ms}$，`1F+1B = 22.0 ms`。
3. `proj`：`frozen=False` $\Rightarrow p$ **翻转为 `True`** $\Rightarrow B = B_w + B_d = 2.0 + 2.0 = 4.0\text{ ms}$，`1F+1B = 6.0 ms`。
4. `llm_0..2`：虽然 `frozen=True`（$B_w = 0$），但 $p = \text{True}$ 向下游传播 $\Rightarrow B = 0 + 60.0 = 60.0\text{ ms}$，每层 `1F+1B = 106.0 ms`。

对比两种 `PP=3` 切分结果（`results.json` `frozen_pp`）：
- **朴素按前向均衡切分**：Stage 0 放 `[vit_0, vit_1]`（前向 `44 ms`），Stage 1 放 `[proj, llm_0]`（前向 `48 ms`），Stage 2 放 `[llm_1, llm_2]`（前向 `92 ms`）。实际跑起来 Stage 0 `1F+1B` 只有 **`44.0 ms`**，而 Stage 2 高达 **`212.0 ms`**（4.8 倍失衡）。
- **冻结感知动态规划切分**：把 `vit_0, vit_1, proj, llm_0` 合并进 Stage 0（`22+22+6+106 = 156.0 ms`），`llm_1` 独享 Stage 1（`106.0 ms`），`llm_2` 独享 Stage 2（`106.0 ms`）。瓶颈 Stage 从 `212.0 ms` 直接压低到 **`156.0 ms`**（下降 `26.4%`）。

### 3.2 第二关：DP 模态负载均衡与 1F1B 微批重排

1. **DP 批内重排（Intra-microbatch LPT）**：假设一个全局批包含 `4` 条样本，单样本端到端代价（视觉 + 语言）分别为 `[10.0, 8.0, 3.0, 2.0]`，分给 `DP=2` 个副本：
   - 不重排按顺序切片：Rank 0 拿 `[10.0, 8.0] = 18.0`，Rank 1 拿 `[3.0, 2.0] = 5.0`，慢卡比快卡慢 `3.6×`。
   - 降序 LPT 贪心分配到当前负载最小组：先派 `10.0` 到 Rank 0，派 `8.0` 到 Rank 1，接着 `3.0` 进较轻的 Rank 1（`11.0`），`2.0` 进 Rank 0（`12.0`）。负载变为 **`[12.0, 11.0]`**，最大负载从 `18.0` 降到 `12.0`（`-33.3%`）。由于梯度累加是加法交换律，等价梯度完全不变。
2. **1F1B 微批重排（Inter-microbatch）**：假设一条 `PP=4` 流水线有 `6` 个微批，Stage 0（ViT）各微批前向耗时分别为 `[12.0, 3.0, 2.0, 2.0, 8.0, 10.0]`，LLM 阶段每微批均匀耗时 `4.0`（反向 `2×4.0 = 8.0`）。
   - 若直接按 `[12.0, 3.0, 2.0, 2.0, 8.0, 10.0]` 发送：第 `0` 个微批 `12.0` 让下游 `3` 个 LLM Stage 启动就慢半拍，末尾 `10.0` 又拉长整个排空期，1F1B 总完工时间（makespan）为 **`156.0`**。
   - 按 `DistTrain` Algorithm 2：先挑最小微批 `2.0`（索引 `2`）打头阵迅速点亮所有 Stage，再保留次小的 `p-1=3` 个微批（即索引 `3(2.0)`、`1(3.0)`、`4(8.0)`）放到尾部缩小排空体积，把重微批 `12.0`、`10.0` 塞进中间填补 Stage 0 等待反向返回的空闲窗口（最终顺序索引 `[2, 0, 5, 3, 1, 4]`），1F1B makespan 降至 **`134.0`**（缩短 `14.1%`）。

### 3.3 第三关：双空间 `THD` Packing 与截断夹紧

现有 `2` 条样本准备拼进同一个 `THD` Pack（视觉占位符 `IMAGE_TOKEN = -200`）：
- **样本 0**：`text_tokens = [101, -200, 102, 103]`，`loss_mask = [1, 0, 1, 1]`，`1` 张图拆成 `6` 个 patch。
- **样本 1**：纯文本 `text_tokens = [201, 202, 203, 204, 205]`，`loss_mask = [1, 1, 1, 1, 1]`，`0` 张图。

双空间展开结果如下（`results.json` `dual_packing`）：
1. **视觉空间（双向注意力）**：只有 `1` 张图、共 `6` 个 patch $\Rightarrow$ `vision_cu_seqlens = [0, 6]`（若再多一张 `4` patch 的图则为 `[0, 6, 10]`），绝不与纯文本混算。
2. **语言空间（因果注意力）**：`-200` 展开为 `6` 个视觉槽位，样本 0 长度从 `4` 变成 `9`；样本 1 长度为 `5`，拼接总长 `14` $\Rightarrow$ `llm_cu_seqlens = [0, 9, 14]`。同时，**样本 0 中紧挨在图像前面的文本 token `101`（下标 `0`）以及 `6` 个视觉 token（下标 `1..6`）的 `loss_mask` 全部置 `0`**（防止强迫文本预测视觉特征），因此样本 0 只有最后 `2` 个文本 token 参与 Loss，全 Pack `expanded_loss_mask = [0,0,0,0,0,0,0, 1,1, 1,1,1,1,1]`（有效 token 数 `7`）。
3. **截断后边界修正**：如果模型上限 `max_llm_seq_len = 12`，序列在展开后被截成 `12` 个 token，但 DataLoader 预先算好的 `cu_seqlens` 还是 `[0, 9, 14]`！此时必须先 `clamp(max=12)` 再去重，得到 **`[0, 9, 12]`**；若上限收紧到 `7`（切在样本 0 内部），`[0, 9, 14]` 先夹紧成 `[0, 7, 7]`，再去掉连续重复的 `7`，最终合法边界为 **`[0, 7]`**。

### 3.4 第四关：稀疏视觉梯度与部分参与补偿

设视觉塔有 $D_{\text{vis}} = 4$ 个 DP rank：Rank 0 有 `2` 张图（`30` 个文本 token），Rank 1 纯文本（`0` 张图，`20` token），Rank 2 有 `1` 张图（`35` token），Rank 3 纯文本（`0` 张图，`15` token），全局有效 token 数 $N_{\text{global}} = 100$。在 [answers.py](code/answers.py) 里用真实的 `nn.Linear` Encoder + Projector + LM Head 在 CPU 上跑完前向反向对比：

1. **没有零贡献锚点时**：Rank 1 和 Rank 3 跳过视觉分支，参数 `.grad` 为 `None`（`missing_grad_without_anchor = True`），真机 NCCL AllReduce 会直接挂死或触发错误桶计数。
2. **注入零锚点后若走标准 DDP `AVG`（未补偿）**：Rank 1／3 贡献零梯度，AllReduce `AVG` 除以总 rank 数 $D_{\text{vis}} = 4$ 而非实际有图 rank 数 $k = 2$，视觉层梯度被硬生生打了对折，相对有图参考均值的最大绝对误差高达 **`0.1281`**。
3. **两种正确归一化模式**：
   - **Mode A（DDP `AVG` + 部分参与缩放补偿）**：将平均结果乘以 $D_{\text{vis}} / k = 4 / 2 = 2$，最大误差降为 **`0.0`**；
   - **Mode B（`Megatron` `calculate_per_token_loss=True` 路径）**：DDP 全程做纯 `SUM`（不除以 $D_{\text{vis}}$），最后由训练循环统一乘以共享标量 $1 / N_{\text{global}} = 1 / 100$，与单卡全批参考梯度最大绝对误差仅 **`4.66e-10`**（float32 舍入级）。

---

## 4. 从原理走到当前代码

本节所有源码路径均核验于 `NVIDIA/Megatron-LM` 官方仓库 `main` 分支 commit `9c48e9786aed7a7bfe1e716d8af14d9507b379d2`（检索时间 `2026-12-15T11:02:00+08:00`；最新 `core_v*` 发布标签为 `core_v0.20.1`），并明确区分已集成的 `LLaVAModel`／`knapsacks.py` 路径与标注为 `EXPERIMENTAL` 的 `MimoModel` 异构网格路径；论文公式核对自 `DistTrain`（`arXiv:2408.04275v4`）、`Cornstarch`（`arXiv:2503.11367v4`）与 `Qwen2.5-VL`（`arXiv:2502.13923v1`）。

### 4.1 异构并行网格与跨模块通信桥：`DistTrain` 公式与 `Megatron MIMO`

为什么不能把视觉塔和语言塔硬塞进同一个 `(TP, PP, DP)` 网格？`DistTrain`（§4.1–4.2）给出了最直观的解析平衡条件。设全局批大小为 $BS$、LLM 微批大小为 $M$、LLM 并行配置占用 GPU 数 $y = TP_{lm} \cdot DP_{lm} \cdot PP_{lm}$，单样本 LLM 全模型前向耗时为 $C_{lm}(TP_{lm})$，则 LLM 单 PP 阶段前向时间为：

$$T_{lm} = \frac{C_{lm}(TP_{lm}) \cdot M}{PP_{lm}}$$

若视觉编码器（Modality Encoder）独占另一组互不重叠的 $x = TP_{me} \cdot DP_{me} \cdot PP_{me}$ 张 GPU，它每个同步周期必须喂饱 LLM 全部 $DP_{lm}$ 条数据通道，因此视觉侧单微批样本数为 $\frac{DP_{lm} \cdot M}{DP_{me}}$（要求整除）。于是视觉侧单 PP 阶段耗时为：

$$T_{me} = \frac{DP_{lm} \cdot M}{DP_{me}} \cdot \frac{C_{me}(TP_{me})}{PP_{me}} = \frac{DP_{lm} \cdot TP_{me} \cdot M}{x} \cdot C_{me}(TP_{me})$$

`DistTrain` §4.3 枚举候选 $(TP, DP)$ 离散因子（如节点内 $TP \in \{1, 2, 4, 8\}$）后，把迭代时间最小化问题转化为关于 $(x, y, z)$ 的凸优化问题。其系统效果在 §7.1（最高 `1,296` GPUs）得到验证：`MLLM-72B` 在 `1,176` 张卡上达到 **`54.7%` MFU**，整体相比同构 `Megatron-LM` 提升至多 **`2.2×` 吞吐**。

在 `Megatron-LM` (`9c48e978`) 主干代码中，实验性多模态统一底座 `MimoModel` 已在 [`examples/mimo/training/topology.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/mimo/training/topology.py#L25-L115)（本地摘录 [mimo_topology_and_comm-excerpt.txt](evidence/upstream/Megatron-LM/mimo_topology_and_comm-excerpt.txt)）通过 `ModuleGridSpec` 与 `HyperCommGrid` 为每个模块建立独立的 `(tp, cp, pp, ep, dp)` 网格，并在 [`examples/mimo/training/args.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/mimo/training/args.py#L153-L162) 显式校验 `(micro_batch_size * llm_data_parallel_size) % mimo_encoder_dp == 0` 整除约束。模块间衔接分为两种布局：

- **非共置（Non-Colocated）跨网格桥接**：由 `BridgeCommunicator`（`megatron/core/pipeline_parallel/bridge_communicator.py`）在源／目标网格各 DP 副本的 Leader rank 之间建立 P2P 通道并向同组非 Leader rank 广播。
- **共置（Colocated）网格桥接**：由 [`ColocatedBridgeCommunicator`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/mimo/comm/colocated_communicator.py#L22-L105)（本地摘录 [mimo_colocated_bridge-excerpt.txt](evidence/upstream/Megatron-LM/mimo_colocated_bridge-excerpt.txt)）按源／目标 DP 度比值自动判定方向：`FAN_IN`（`src_dp > dest_dp`）前向沿 batch 维 `AllGather`、反向只切回各自 slot 梯度；`FAN_OUT`（`dest_dp > src_dp`）前向切分 `narrow`、反向则**必须 `AllGather` 汇聚不同消费子切片的梯度**（注释特别警告其伴随算子不是 zero-pad-scatter）。该实现要求输入在源 TP 组内已复制（TP-replicated），否则会静默算出错误张量。

### 4.2 冻结感知流水线与负载均衡 Context Parallelism：`Cornstarch` 与 `LLaVAModel`

`Cornstarch`（`arXiv:2503.11367v4` §3.1 Eqs. (1)–(3)）给出了精确到层级的反向代价传播式：

$$B_l = \bigl(B_{wl} \text{ if } \neg f(L_l) \text{ else } 0\bigr) + \bigl(B_{dl} \text{ if } p(L_l) \text{ else } 0\bigr)$$

$$p(L_0) = \neg f(L_0), \qquad p(L_l) = p(L_{l-1}) \lor \neg f(L_l)$$

在 `Megatron-LM` 中，[`LLaVAModel.freeze`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/llava_model.py#L625-L662)（本地摘录 [llava_model_freeze_and_packing-excerpt.txt](evidence/upstream/Megatron-LM/llava_model_freeze_and_packing-excerpt.txt)）支持细粒度组合冻结（`freeze_language_model`、`freeze_vision_model`、`freeze_vision_projection` 及 `unfreeze_router`），但传统静态 PP 切分并未内置基于 $F_l + B_l$ 的自动重平衡，工程上往往需要配合独立编码器 PP 配置或 `Cornstarch` 式动态规划阶段划分（`Cornstarch` §5.2–5.3 报告相比不感知冻结状态的静态基线 `Megatron*` 端到端平均提速 `1.62×`）。

此外，当输入包含长视频或多张超高分辨率图像时，视觉端也要做 **Context Parallelism（CP）**。普通因果序列可以靠 Zig-Zag 对半折纸均衡负载（见 [05.06](../../05-distributed-parallelism/06-context-parallel-attention/README.md)），但多模态自注意力同时存在双向图像块与因果文本块，或者不同图像分辨率差异悬殊：
- **论文侧（`Cornstarch` §3.2 Eq. (4) & Algorithm 1）**：把序列按块大小 $N_B$（如 `128`）分块，按注意力掩码统计每块非零计算行数 $W_b$，再用最小堆 LPT 跨 GPU 分派（Inter-GPU），并在单卡内拆分注意力子块并行喂给 CU 消除尾刺（Intra-GPU）；在 64K 混合掩码上最高提速 `1.18×`。
- **生产代码侧（`Megatron-LM` [`context_parallel.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/context_parallel.py#L342-L443)）**：为了保持视频 `temporal_patch_size`（tubelet）时间块完整不撕裂，`split_to_context_parallel_ranks_dynamic_res` 在开启 `balance_by_tokens=True` 时走 `_compute_token_balanced_split_points`——先按 tubelet 边界构造不可分割单元，再用二分查找 `_partition_contiguous_weights` 求出最大分区 token 负载最小化的**连续切分点**（并在缺失帧时补齐 dummy 图像防止出现空 rank）。

### 4.3 模态负载均衡与双空间 Packing 代码追踪

在数据进入计算图前，现代 VLM 训练通过两道管线把变长样本驯服成规律载荷：

1. **序列装箱与批重排**：
   - `DistTrain` §5.2–5.3 将批内重排（LPT，`< 4/3` 近似）与批间重排（Algorithm 2，最小微批置首、次小 $p-1$ 置尾、中间按 Stage 0 `GETINTERVAL` 填充气泡）解耦放在独立 CPU 预处理节点执行，避免图像解码与 GPU 训练争抢宿主 CPU。
   - `Qwen2.5-VL`（`arXiv:2502.13923v1` §2.1.1、§3.2）则从架构上先用局部窗口注意力把 ViT 变为线性复杂度，再让数据管线专门按 **LLM 输入总长度** 动态打包至统一的 `8,192`（第一、二阶段）和 `32,768`（第三阶段）。
   - `Megatron-LM` [`examples/multimodal/data_loading/knapsacks.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/multimodal/data_loading/knapsacks.py#L16-L120)（本地摘录 [knapsacks_packing-excerpt.txt](evidence/upstream/Megatron-LM/knapsacks_packing-excerpt.txt)）同时提供 `greedy_knapsack`（二分紧匹配，装箱率最高但各包长度仍不均匀）和 `balanced_greedy_knapsack`（预设余量桶 `delta` 并将大样本依次放入当前最短桶，牺牲少量填充空间换取各 DP／微批负载高度一致）。
2. **双空间 `THD` 构建与截断夹紧**：
   - 视觉侧在 [`llava_model.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/llava_model.py#L1309-L1333) 当启用 `dynamic_resolution` 且未由数据加载器预建 `vision_packed_seq_params` 时，根据 `imgs_sizes // patch_dim` 直接构造 `PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu_seqlens, ...)` 送入 ViT。
   - 经 `_preprocess_data`（L707–1035）把占位符 `-200` 替换成视觉 embedding 并按 `_language_max_sequence_length` 截断后，[`llava_model.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/llava_model.py#L1793-L1818) 必须对原 `packed_seq_params.cu_seqlens_q` 做一次关键自救：**`cu.clamp(max=actual_seq_len)` → 布尔掩码去重连续相等下标 → 若尾端不等于 `actual_seq_len` 则补齐**，最后用单次 `.max().item()` 更新 `max_seqlen_q/kv`。注意代码注释特别指出：以前因算两遍 `max().item()` 导致每步触发两次关键路径 D2H 同步，现已合并为单次。同时若开启 FP8，[`context_parallel.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/context_parallel.py#L67-L72) 强制按 `16`（或 `mxfp8` 下的 `32`）做尾端对齐填充，避免 GEMM 形状不合法。

### 4.4 冻结／解冻梯度同步与稀疏有图补偿

面对混合模态批里“部分 rank 无图”这一高频隐患，`Megatron-LM` 展示了两套互补防护（本地摘录 [llava_model_freeze_and_packing-excerpt.txt](evidence/upstream/Megatron-LM/llava_model_freeze_and_packing-excerpt.txt) 与 [mimo_grad_sync-excerpt.txt](evidence/upstream/Megatron-LM/mimo_grad_sync-excerpt.txt)）：

1. **共置同构 DDP／FSDP 死锁防护（`_build_zero_projection_anchor`）**：在 `llava_model.py` L672–685 与 L1301–1305，只要 `not has_images` 但 `vision_projection` 中仍有 `param.requires_grad=True`，就构造 `[1, 1, input_size]` 全零张量跑一次 `vision_projection`，并把 `0 * image_embeddings[:1, :1, :1]` 加回 `final_embedding`。这样即使不打开成本高昂的 `find_unused_parameters=True`，所有可训练参数也一定能收到 `0.0` 梯度并如期触发 DDP 通信桶。
2. **异构分离网格跨组统一归一化（`MIMO` `configure_grad_sync`）**：在 [`examples/mimo/training/grad_sync.py`](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/mimo/training/grad_sync.py#L148-L198)，LLM 与 Encoder 各自在自己的进程组上完成 `finalize_model_grads(..., num_tokens=None)`，然后由单一 LLM 末端坐标把全球总有效 token 数 `n_global` 广播给全集群（包括根本不在 LLM 组内的 Encoder rank），双方同乘 `1 / n_global` 确保梯度尺度严格对齐。若上层使用平均模式且开启 `correct_encoder_grad_for_partial_participation`，代码通过 `_vision_participation_count` 统计实际有图 rank 数 $k$，再把梯度乘以 $D_{\text{vis}} / k$ 消除稀疏图像批造成的梯度稀释。

---

## 5. 工程上怎样选择与验证

### 5.1 关键架构取舍对照

| 决策点 | 常见选项 | 适用条件与收益 | 代价与失效边界 |
| --- | --- | --- | --- |
| **多模态并行拓扑** | 同构单一网格（`LLaVAModel`） vs. 异构解耦网格（`MimoModel` / `DistTrain`） | LLM 与 ViT 规模接近、微调全解冻时单一网格实现简单；当 ViT 远小于 LLM 或处于多编码器／生成混训时，解耦网格消除 TP 浪费与气泡 | 非共置解耦引入跨节点 P2P Bridge 延迟；共置异构（`ColocatedBridge`）需要额外维护多套进程组并受 TP 复制前置条件约束 |
| **PP 切分与冻结感知** | 前向层数均分 vs. $F_l + B_{wl}[\neg f] + B_{dl}p$ 动态切分 | 仅在全参训练且各层计算相同时前向均分成立；对齐／LoRA／冻结微调阶段必须按 $1F+1B$ 真实反传代价切分 | 修改冻结策略（如 Stage 2 $\to$ Stage 3 解冻 ViT）后，静态 PP 切分方案会立刻重新失衡，需要重排 stage 边界 |
| **Sequence Packing 策略** | `greedy_knapsack` vs. `balanced_greedy_knapsack` + 1F1B 尾部重排 | 吞吐敏感且长短混杂选 `balanced_greedy_knapsack` + LPT；纯离线 SFT 且每样本超长选紧 Packing | LPT 批内重排要求损失无跨样本依赖（若使用 BatchNorm 或跨样本对比损失如全局 InfoNCE 须先汇总特征后再重排） |
| **无图微批梯度同步** | `find_unused_parameters=True` vs. `zero_anchor` + `SUM / N_global` | `zero_anchor` + 统一 `per-token mean` 零图遍历开销且兼容静态计算图与重叠通信 | 开启 `--mimo-encoder-ddp-overlap` 时仍要求所有编码器 DP rank 每微批都运行反向（`args.py` L80–82）；不可在纯 `SUM / N_global` 之上叠加 $D_{\text{vis}}/k$ 双重放大 |

### 5.2 生产排障检查清单

1. **训练突然在某一步卡死（NCCL Watchdog 超时），但只有部分 rank 报错**：优先检查该 step 各 DP rank 的图像计数 `media_counts`。若存在纯文本 rank 且模型仅部分冻结（例如 `ViT` 冻结但 `vision_projection` 可训练），确认是否遗漏了类似 `_build_zero_projection_anchor` 的空图兜底分支，或有条件分支漏建梯度图。
2. **开启序列 Packing + 截断后偶发 `CUDA error: illegal memory access` 或 FlashAttention `cu_seqlens` 断言失败**：检查是否把“图像占位符展开前”或“截断前”的 `cu_seqlens` 直接喂给了底层算子。确认展开后长度不超过 `max_seq_len`，且 `cu_seqlens[-1] == actual_seq_len`、数组严格单调不减并满足 FP8 `16/32` 整除对齐。
3. **混合语料训练时，图文任务收敛明显变慢或 Loss 曲线震荡**：核对两条口径——① 不同长度 Pack 之间是否开启了按全局有效 token 数 $N_{\text{global}}$ 归一化（而非按本地微批均值再平均）；② 检查视觉塔梯度是否误把空图 rank 分母算进了 `AVG` 却没开部分参与补偿，或反之在纯 `SUM` 上重复乘了 $D_{\text{vis}}/k$。

---

## 6. 代码练习

本节两道练习均可在普通 CPU 环境下直接用 Python 3.12 + PyTorch 2.x 完成。起始骨架见 [exercises.py](code/exercises.py)，完整实现见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)。

### 练习一：建立 VLM 冻结感知 PP、DP/1F1B 负载均衡与双空间 Packing 模型

在 [exercises.py](code/exercises.py) 中实现以下四个函数，并通过 [test_answers.py](code/test_answers.py) 的基础功能测试：

1. `compute_frozen_aware_stage_costs(layers, num_stages) -> FrozenPPPlan`：
   - **输入**：层剖面序列 `LayerProfile(name, fwd_ms, bwd_w_ms, bwd_d_ms, frozen)` 与目标阶段数 `num_stages`。
   - **约束**：按 `Cornstarch` Eqs. (1)–(3) 前向传播标志 `p(L_l)` 计算每层真实反向耗时，再用动态规划将连续层切分为 `num_stages` 个非空阶段，使最大阶段总耗时 `1F+1B` 最小。
2. `lpt_balance_dp_samples(sample_costs, dp_size) -> tuple[list[list[int]], list[float]]`：
   - **输入**：非负样本代价序列 `sample_costs` 与 `dp_size`。
   - **约束**：使用降序 LPT + 最小堆将样本下标分配到 `dp_size` 组并输出每组总负载。
3. `order_1f1b_microbatches(encoder_costs, pp_size, llm_stage_cost=4.0) -> tuple[list[int], float, float]`：
   - **输入**：`Stage 0` 各微批前向耗时 `encoder_costs`、`pp_size` 与下游均匀 `llm_stage_cost`。
   - **验收**：实现 `DistTrain` Algorithm 2（最小微批置首、次小 `p-1` 个微批置尾、中间匹配空闲区间），返回重排后下标序列、原始 1F1B makespan 与重排后 makespan，满足对不均输入重排后 makespan 严格下降。
4. `build_dual_packed_cu_seqlens(samples, max_llm_seq_len) -> DualPackedResult`：
   - **输入**：`PackedSampleSpec` 列表与 `max_llm_seq_len`。
   - **验收**：校验 `<image>` 占位符数量与 `image_patch_counts` 严格匹配；输出视觉侧 `vision_cu_seqlens`，展开占位符并把图像及其前置 token 的 `loss_mask` 置 `0`，截断至 `max_llm_seq_len` 后按 `llava_model.py` L1800–1818 执行 `clamp + 去重` 生成合法的 `llm_cu_seqlens` 与 `llm_max_seqlen`。

<details>
<summary>详解与参考答案（点击展开）</summary>

1. **核心思路与推导**：
   - **冻结传播**：只需单遍扫描维护布尔变量 `has_trainable_before |= (not layer.frozen)`，即可在 $O(L)$ 内算出每层真实 `bwd_total`，再通过 $O(K \cdot L^2)$ 区间 DP 求最优连续切分（见 [answers.py](code/answers.py) L182–L246）。常见错误是直接对 `frozen=True` 的层同时清零 `bwd_w` 和 `bwd_d`，导致可训练 Projector 后方的冻结 LLM 阶段耗时严重低估。
   - **1F1B 气泡与排空**：许多初学者直觉以为“把最大微批放第一位”最快，但实测在 `pp_size=4` 时若把最大微批放在第 0 位，下游所有阶段起步就卡住 `12 ms`，反而不如先把最小微批放首位（`0` 号微批快速穿透全链激活所有 Stage），再把 `p-1` 个最小微批留在最后缩小排空尾巴。见 [answers.py](code/answers.py) L275–L420。
   - **双空间截断去重**：若 `max_llm_seq_len` 刚好把最后一条短样本完全切掉，`clamp(max=actual_len)` 会在 `cu_seqlens` 末尾留下两个相同的 `actual_len`；如果直接喂给 FlashAttention 会产生 `seqlen == 0` 的空片段。`_clamp_and_dedup_cu_seqlens` 剔除相邻重复边界，同时 `_surviving_vision_lengths` 确保视觉侧 `vision_cu_seqlens` 与截断后留存的视觉 token 数严格一致，见 [answers.py](code/answers.py) L423–L527。
2. **运行命令与实测结果（CPU, Python 3.12.16, PyTorch 2.15.0）**：
   - `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v`（`-O` 模式同过，`Ran 6 tests`，退出码 `0`，日志见 [unittest.txt](evidence/runs/unittest.txt) / [unittest-optimized.txt](evidence/runs/unittest-optimized.txt)）。
   - `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu`：冻结感知 PP 将瓶颈阶段从 `212.0 ms` 压至 `156.0 ms`；DP LPT 将负载压至 `[12.0, 11.0]`；1F1B makespan 从 `156.0` 降至 `134.0`；截断到 `12` 时 `llm_cu_seqlens = [0, 9, 12]`。完整 JSON 见 [results.json](evidence/runs/cpu/results.json)。

</details>

### 练习二：求解异构 GPU 编排并验证部分参与梯度同步

在实际集群上，你需要在 `total_gpus` 张 GPU 预算下为异构 VLM 选型并验证稀疏图像批的数值等价性。在 [exercises.py](code/exercises.py) 中实现：

1. `solve_disaggregated_vlm_allocation(spec: HeteroClusterSpec) -> AllocationPlan`：
   - **输入**：`total_gpus`、`global_batch_size`、`microbatch_size` 以及视觉／语言塔随 `TP` 变化的单微批前向耗时曲线 `encoder_fwd_by_tp`、`llm_fwd_by_tp`。
   - **约束**：满足 `x_enc_gpus + y_llm_gpus <= total_gpus`、`global_batch_size % (dp_lm * microbatch_size) == 0` 以及跨网格流控约束 `(dp_lm * microbatch_size) % dp_enc == 0`；最小化阶段瓶颈迭代耗时代理 `(num_microbatches + pp_lm - 1) * max(t_enc_stage_ms, t_llm_stage_ms)`。
2. `simulate_partial_participation_grad_sync(rank_image_batches, rank_text_tokens) -> GradSyncReport`：
   - **输入**：长度等于视觉 DP 副本数 $D_{\text{vis}}$ 的图像张量列表（纯文本 rank 为 `None`）及各 rank 的文本 token 数列表。
   - **验收**：用真实 PyTorch `nn.Linear` 构造固定种子的小型 Encoder + Projector + LM Head，分别与“全局 token 归一化单批参考梯度”和“有图 rank 真均值参考梯度”比对，验证：① 无锚点时存在缺失梯度风险；② 朴素 DDP `AVG` 存在明显尺度偏差；③ 乘以 $D_{\text{vis}}/k$ 或采用全局 `SUM / N_global` 后误差降至浮点舍入水平（`< 1e-6`）。

<details>
<summary>详解与参考答案（点击展开）</summary>

1. **核心思路与边界**：
   - **异构配比求解（[answers.py](code/answers.py) L530–L604）**：在 `total_gpus=36, global_batch_size=128, microbatch_size=2`、LLM 受显存限制至少需要 `TP >= 4`（`llm_fwd_by_tp={4: 64.0, 8: 36.0}`）时，最优方案给 ViT 分配 **`2` 张卡**（`TP=2, DP=1, PP=1`，`t_enc = 120.0 ms`）、给 LLM 分配 **`32` 张卡**（`TP=4, DP=8, PP=1`，`t_llm = 128.0 ms`），总计 `34` 张卡且双塔阶段耗时仅差 `8.0 ms`。若强行采用同构 `TP=8, PP=1`，要么浪费大量卡在 ViT 上，要么减少 LLM 的 `DP` 导致微批数翻倍。
   - **梯度同步双路径（[answers.py](code/answers.py) L607–L726）**：实测 `D_vis=4, k=2, N_global=100` 时，未补偿 DDP `AVG` 最大误差达 **`0.128088`**；经 `D_vis / k = 2.0` 补偿后最大误差 **`0.0`**；而按 `Megatron MIMO` 的纯 `SUM / N_global` 路径（不加 `D_vis/k`）最大误差为 **`4.66e-10`**。务必注意：**上述仿真验证了 PyTorch CPU 自动微分梯度的数学等价性，真实的跨节点 NCCL 集合通信重叠与多机带宽开销仍需在 GPU 集群上实机剖析。**
2. **代码规范与静态检查**：
   - `ruff check` 与 `ruff format --check` 退出码 `0`（[ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt)）。
   - `mypy --strict` 严格类型检查退出码 `0`（[mypy.txt](evidence/runs/mypy.txt)）。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | **VLM 第一阶段对齐训练时已经 `freeze_LM=True` 了，为什么语言塔所在 PP Stage 还是最慢，不能直接把它的反向耗时算成 `0`？** | 因为可训练的 Projector（或 ViT）位于 LLM **之前**，交叉熵损失在 LLM 顶部产生，梯度必须反向穿过冻结 LLM 的每一层把激活梯度 $B_{dl}$ 传回 Projector；冻结只省掉了参数梯度 $B_{wl}$，而前方的冻结 ViT 因为前面再无需要更新的参数，才真正既省 $B_{wl}$ 又省 $B_{dl}$。 |
| 实现分析 | **开启变长 `THD` 序列 Packing 后，VLM 的视觉塔和语言塔各自的 `cu_seqlens` 有什么本质区别？截断输入为什么会直接引发越界崩掉？** | 视觉侧 `vision_packed_seq_params` 按单图／单帧块数切分且内部走**双向**注意力；语言侧 `packed_seq_params` 必须在 `<image>` 占位符展开为多个视觉 embedding 之后按样本切分并走**因果**注意力，同时要把图像及其前一个文本 token 的 `loss_mask` 置 `0`。若在进 LLM 前按 `max_seq_len` 截断了拼接序列却沿用展开／截断前的 `cu_seqlens`，最后一个偏移会超过实际序列长度，必须按 `llava_model.py` 做 `clamp + 去重` 并重置 `max_seqlen`。 |
| 方案选择 | **面对 `72B LLM + 6B ViT` 在千卡规模训混合多模态语料，你会选共置同构网格还是解耦异构网格（`DistTrain`/`MIMO`）？什么时候解耦不划算？** | 当 ViT 远小于 LLM、需要极小 `TP_vis=1` 以避免通信浪费，或样本里图像／视频算力占比经常剧烈波动时，应选异构解耦并按 $T_{me} \approx T_{lm}$ 求解 GPU 配比。但如果模型本身很小、图像极轻，或高频微批切分下跨网格 Bridge P2P 序列化与拓扑维护开销超过单卡计算收益，共置简单网格反而更快更稳。 |
| 排障验证 | **线上 VLM 训练突然偶发 NCCL Hang，或者混合纯文本微批越多视觉收敛越慢，如何一步步定位并验证修好？** | 先打印出卡死步各 DP rank 的 `media_counts` 与参数 `requires_grad` 状态：若有 rank 图像数为 `0` 且 Projector／ViT 未冻结，立刻检查是否走了 `zero_projection_anchor` 兜底而非直接跳过前向；若收敛速度随纯文本比例下跌，检查 `finalize_model_grads` 口径——若用 DDP `AVG` 需开启 `D_vis / k` 部分参与补偿，若已用全局 `SUM / N_global` 则只需确认所有 rank 广播了同一个 `N_global` 且未重复叠加 `D_vis / k`。 |

---

## 8. 适用范围与延伸

- **简化与未验证边界**：本节全部代码实验在 macOS CPU 上以单进程模拟多 rank 自动微分梯度与 1F1B 状态机完成，未在多机 NVIDIA GPU 集群上实测 NCCL P2P Bridge 延迟、Transformer Engine FP8 `THD` 变长 FlashAttention 核吞吐以及 `MimoModel`（在 `Megatron-LM` `9c48e978` 中仍标注为 `EXPERIMENTAL`）的分布式优化器显存碎片。引用论文中的 `54.7%` MFU 与 `2.26×`／`2.2×` 加速比均来自对应原文的固定集群口径，不能直接等比换算到任意硬件与数据集比例。
- **下一步延伸**：在解决了“离线／同步训练循环里的双塔并行、负载均衡与打包”之后，VLM 服务与训练上线前还有一类最隐蔽的端到端杀手——**在线与流式场景下的媒体解码 CPU 瓶颈、`mm_processor_cache` P0/P1 漂移以及突发高分辨率编码 OOM**，这将在下一节 `14.04` 中系统展开。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
