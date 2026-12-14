---
title: "多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？"
date: "2026-12-11"
timezone: "Asia/Shanghai"
status: published
chapter: "14-multimodal-and-vlm-systems"
section: "01"
article_id: "14.01"
topics: [VLM Serving, Vision Encoder, Dynamic Resolution, PatchMerger, EncoderCacheManager, Multimodal Prefix Cache, EPD Disaggregation, ECConnector]
prerequisites: ["01.01", "02.07", "04.03", "04.05", "04.06", "04.08"]
source_checked_at: "2026-12-11T11:02:02+08:00，固定 vLLM main (479741e5，最新标签 v0.35.0) 与 arXiv:2409.12191v1 / arXiv:2501.05460v1"
---

# 多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？

<!-- textbook-nav -->
> 所属章节：[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) ｜ 本节编号：`14.01` ｜ 发布日期：`2026-12-11`
> 上一节：无（本章首节） ｜ 下一节：[14.02 长视频与高帧率流式 VLM](../02-long-video-and-streaming-vlm/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：把多模态视觉语言模型（VLM／LMM）推向高并发在线服务时，纯文本推理的优化假设会同时在三个位置失效：**① 异构算力与显存耦合**——ViT 视觉编码器是无 KV Cache 的高算术强度双向注意力脉冲，和带宽受限的 LLM Decode 以及长序列 Prefill 绑在同一张卡上，既挤占 KV 显存，又会在混合批次里拖垮正在解码请求的 ITL（Inter-Token Latency）；**② 动态分辨率打包与 Chunked Prefill 切分对齐**——以 `Qwen2-VL` 为代表的 Naive Dynamic Resolution 允许任意长宽比图像输入，必须把空间相邻 `2×2` patch 在内存中预先聚拢（使 `PatchMerger` 的 `view` 合法）、用 `cu_seqlens` 打包变长视觉序列，并在跨图像切块的 Chunked Prefill 与 Prefix Cache 中引入 `is_embed` 掩码及 `("mm", mm_hash, rel_offset)` 盐值键，防止相同占位符 token ID 引发缓存误命中；**③ 编码缓存与 EPD 三阶段解耦**——vLLM V1 在单机内通过 `MultiModalBudget`、`EncoderCacheManager` 引用计数缓存和块边界回退护住调度稳定性，而在高分辨率多图负载下，进一步借助 `ECConnector`（如 `ECMooncakeConnector`）把推理拆成 **Encoder → Prefill → Decode（EPD）** 独立池配合请求内并行（IRP），才能同时释放 KV 容量、消除跨阶段长尾干扰并压低 TTFT。

前置阅读：[01.01 张量布局与连续性](../../01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md)、[02.07 Attention 在线归一化与分块](../../02-gpu-and-kernels/07-attention-online-softmax/README.md)、[04.03 分页 KV 与块表](../../04-inference-serving/03-paged-kv-block-table/README.md)、[04.05 Chunked Prefill 干扰抑制](../../04-inference-serving/05-chunked-prefill-interference/README.md)、[04.06 前缀缓存安全复用](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md)、[04.08 PD 分离与 KV 传输](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设你在维护一套 `8×A100 82GB` 的多模态文档理解与智能体（Visual Agent）推理集群，线上同时混合着三类请求：

1. **纯文本对话请求**（占 QPS 的 `50%`）：`128–512` tokens 输入，希望稳定在极低 TTFT 与 `< 30 ms` 的 Decode ITL；
2. **多轮产品截图／文档追问**：用户把一张 `1008×672` 或更高清的合同页上传后，连续追问 `5` 轮，或者多名客服同时查询同一份系统公告图；
3. **高分辨率多图突发请求**：一次传入 `8` 张 `4032×3024`（`4K`）或高清网页截图（在 EPD 论文 `arXiv:2501.05460v1` §5.3 的测算场景中，单请求多达 `10` 张 `4K` 图在 `InternVL2-26B` 上会把单卡可用 KV Cache 占比从 `80%` 直接压到仅剩 **`36%`**，再多就 OOM）。

在直接把开源 VLM 塞进单体推理服务上线后，监控面板很快会暴露出四类典型症状：

- **症状 A（Decode 尾延迟突发抖动）**：原本平稳跑在 `25 ms/token` 的纯文本 Decode 请求，每当一个带着 `8` 张图的请求进入批次做 ViT 编码，正在 Decode 的请求就要同步等待上百毫秒的视觉计算脉冲，**最大 ITL 瞬间飙升数倍**；
- **症状 B（KV 显存被视觉塔与激活双杀）**：明明只有 `20B/26B` 参数的语言模型，为了容纳视觉编码器权重（如 `InternViT-6B`）和高清图像的激活峰值，Prefill／Decode 节点不得不缩减 KV 池比例；
- **症状 C（多轮图文重复算 ViT 且前缀缓存失效）**：不同请求传入完全相同的系统指引图片，但因为提示词里图像位置对应一串一模一样的 `<|image_pad|>` 占位符 token ID，普通文本前缀缓存要么完全不敢命中图片部分，要么一旦把占位符误当文本就串图出错；
- **症状 D（动态分辨率图一多，打包与 Chunked Prefill 对不齐）**：如果按最大分辨率统一 Pad 再喂进 ViT，大量零填充浪费算力；如果把所有图拼在一起又被 Chunked Prefill 从图像正中间一刀切开，到底哪一半视觉特征对应哪几个 `<|image_pad|>`？

这串生产症状收束成今天唯一的主问题：

> **在多模态 VLM 推理中，视觉 Encoder、动态分辨率变长 Token 打包、LLM Prefill／Decode 调度以及 Encoder-Prefill-Decode（EPD）分离应当怎样协同，才能既保证占位符与前缀缓存的语义正确，又把视觉脉冲带来的显存挤压和尾延迟干扰降到最低？**

---

## 2. 先补齐必要基础：VLM 的三阶段异构本质与动态分辨率数学

### 2.1 一张图走完 VLM 要经过哪三个截然不同的计算阶段？

先把纯文本 LLM 的“两阶段”（[04.01](../../04-inference-serving/01-prefill-decode-kv-cache/README.md)）和 VLM 的“三阶段”摆在同一张账本上，看清它们为什么天生八字不合：

| 阶段 | 计算模式与注意力掩码 | 瓶颈与算术强度特征 | 显存驻留大户 | 理想并行与扩缩方式 |
| --- | --- | --- | --- | --- |
| **E：视觉编码（Encode）** | ViT 双向 Self-Attention + MLP；**无自回归 KV Cache** | 高度**算力受限（Compute-bound）**；单张高分辨率图即可独立跑满张量核 | MME 权重 + 图像 patch 激活（高分辨率突发） | 无跨图通信开销的 **DP / 请求内并行 IRP** |
| **P：语言预填充（Prefill）** | 因果注意力（Causal），把视觉嵌入与文本嵌入拼合一次过一遍 | **算力受限**，随视觉 token 膨胀呈 $O(N^2)$ 注意力与 $O(N)$ 线性计算 | LLM 权重 + 写入期 **KV Cache** + 瞬时 MM 接收缓冲 | TP + Chunked Prefill 控预算 |
| **D：语言解码（Decode）** | 因果注意力，每步仅新生成 `1` 个 token | 极度**访存带宽受限（Memory-bound）**，对计算脉冲极其敏感 | LLM 权重 + 历史 **KV Cache** 主体 | 大 Batch 连续批处理，避免任何脉冲插入 |

这里还有一个容易被忽略的架构比例事实（见 `Qwen2-VL` 论文 `arXiv:2409.12191v1` §2 Table 1）：**视觉编码器与语言模型的参数规模并不等比缩放**。例如 `Qwen2-VL-2B`（`1.5B` LLM）、`7B`（`7.6B` LLM）和 `72B` 三个尺寸，**全部共用约 `675M` 参数的 ViT**；而在 `InternVL2-26B` 中，MME 反过来是 `6B` 参数的 `InternViT-6B`。这意味着：
- 在小语言模型（`2B–8B`）或多图高分场景下，**编码阶段耗时往往能反超甚至主导 TTFT**；
- 在大语言模型（`26B–72B`）或单图千级视觉 token 场景下，如果把 MME 和 LLM 硬塞在同一张卡上，MME 占掉的权重与激活显存会直接砍掉本可以多接几倍并发的 KV Cache 槽位。

### 2.2 Naive Dynamic Resolution：一张任意尺寸的图怎么变成固定数目的 LLM Token？

先用一个能口算的小数字例子理清“像素 → Patch → `2×2` 合并 Token”的精确账本。以 `Qwen2-VL` / `Qwen2.5-VL` 默认配置为例（`patch_size = 14`，`spatial_merge_size = 2`，每块合并面积系数 `factor = 14 × 2 = 28`）：

1. **取整与面积约束**：把原始高宽 $(H, W)$ 四舍五入到 `factor = 28` 的整数倍 $(\bar{H}, \bar{W})$。如果像素总数 $\bar{H}\cdot\bar{W}$ 超过阈值 `max_pixels`（例如 `14×14×4×1280 = 1,003,520`），按比例因子 $\beta = \sqrt{(H\cdot W)/\text{max\_pixels}}$ 等比下采样并向下取整到 `28` 的倍数；若低于 `min_pixels`（例如 `56×56 = 3,136`）则向上取整放大。
2. **Patch 网格尺寸**：ViT 把图像切成不重叠的 `14×14` 像素块（视频时配合时间步长 `temporal_patch_size = 2` 的 3D 卷积，单张图像等价复制为 `t = 2` 帧进 `Conv3d`，时间网格 $T_{\text{grid}} = 1$）：
   $$g_h = \frac{\bar{H}}{14}, \qquad g_w = \frac{\bar{W}}{14}, \qquad N_{\text{patch}} = T_{\text{grid}} \cdot g_h \cdot g_w$$
3. **`2×2` PatchMerger 压缩**：直接把 $g_h \times g_w$ 个 patch 送进 LLM，序列实在太长。于是 ViT 末端通过一个轻量的 `PatchMerger` MLP，把空间相邻的 **`2×2` 个 patch（即 `4` 个隐藏向量）拼接降维成 `1` 个视觉 token**：
   $$N_{\text{merged}} = \frac{N_{\text{patch}}}{2^2} = \left(\frac{g_h}{2}\right) \times \left(\frac{g_w}{2}\right)$$
   并在输入 LLM 时前后各加 `1` 个特殊分隔 token（`<|vision_start|>` 与 `<|vision_end|>`）。

代入三个具体分辨率立即就能算出（与本节练习一 CLI 实测完全一致）：
- **`224×224` 图像**：$\bar{H}=\bar{W}=224$，$g_h=g_w=16$，ViT 内部跑 **`256`** 个 patch；经过 `2×2` 合并变成 **`64`** 个视觉 token，加上起止特殊 token 共 **`66`** 个 LLM 输入 token（`arXiv:2409.12191v1` §2.1 原文数值示例）；
- **`448×448` 图像**：$g_h=g_w=32$，ViT 内部 **`1,024`** 个 patch，合并后变成 **`256`** 个视觉 token；
- **`1008×672` 宽屏截图**：$g_h=72, g_w=48$，ViT 内部 **`3,456`** 个 patch，合并后给 LLM **`864`** 个视觉 token。

在这里先定义后文要用到的四个基础术语：

- **视觉占位符（Multimodal Placeholder）与 `is_embed` 掩码**：Tokenizer 在送入模型前把 prompt 里的单张图展开成对应数量的 `<|image_pad|>`（若包含起止标签则共 `N + 2` 个位置）。vLLM 用 `PlaceholderRange(offset, length, is_embed)` 记录它在完整 `input_ids` 里的起止下标，其中布尔张量 `is_embed` 标明哪些位置要被视觉嵌入替换（`True`），哪些位置（如 `<|vision_start|>`／`<|vision_end|>`）保留文本词嵌入（`False`）。
- **变长打包与 `cu_seqlens`（Cumulative Sequence Lengths）**：为了同时计算多张不同分辨率的图片而不做零填充（Zero-Padding），ViT 把同一批中多张图的 patch 首尾拼接成一个总长度为 $\sum_k L_k$ 的一维序列，再用前缀和数组 $\text{cu\_seqlens} = [0, L_0, L_0+L_1, \dots]$ 告诉 FlashAttention / Triton 变长注意力核每张图的边界在哪里，禁止跨图注意。
- **内容哈希（`mm_hash`）与两级缓存**：由于不同图像在文本里对应相同的 `<|image_pad|>` token ID，缓存键值不能依赖 token ID，必须对原始媒体字节／像素连同预处理参数计算加密哈希（vLLM 默认 `blake3`），分别索引 CPU 预处理缓存（`mm_processor_cache`）与 GPU 编码输出缓存（`EncoderCacheManager`）。
- **EPD 分离（Encode-Prefill-Decode Disaggregation）**：在 PD 分离（[04.08](../../04-inference-serving/08-prefill-decode-disaggregation/README.md)）的基础上，再把视觉编码器 E 从 Prefill 节点拆出来部署到独立节点池，并通过异步 `ECConnector` 把编码后的视觉嵌入 $v_t^e$ 迁移到 Prefill 节点，做到 E、P、D 三池各自独立扩缩容与并行策略。

---

## 3. 用具体例子走一遍：变长打包、跨图像 Chunk 切分与两道隐蔽陷阱

### 3.1 为什么 `2×2` PatchMerger 必须在进 ViT 之前重排空间顺序？（对接 `01.01` 内存布局）

初学者最容易踩的第一个坑，发生在把二维图片展平（Flatten）送进 ViT 的瞬间。

假设一张小图像经过切块后是 $4\times 4$ 的 patch 网格，我们用像素坐标 `10 * y + x` 给每个 patch 编号，标准行主序（Row-major）布局如下：

```text
第 0 行: [ 0,  1,  2,  3]
第 1 行: [10, 11, 12, 13]
第 2 行: [20, 21, 22, 23]
第 3 行: [30, 31, 32, 33]
```

为了合并左上角那个 `2×2` 空间邻域，我们希望拿到的第一组 4 个向量是 **`[0, 1, 10, 11]`**。但如果你直接按普通行主序 `flatten()` 展平，再像 `PatchMerger` 那样用一条零拷贝的 `x.view(-1, 4 * D)`（回忆 [01.01](../../01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md) 的 `view` 连续性规则）把每 4 个相邻元素拼成一组，你实际上拼出来的第一组是 **`[0, 1, 2, 3]`**——也就是把第 0 行的 4 个横排 patch 强行拧在了一起，完全破坏了二维局部性！

正确的做法是在预处理与 2D-RoPE 构造时，先把 `(grid_h, grid_w)` 重塑为 `(grid_h // 2, 2, grid_w // 2, 2)`，然后执行 `.permute(0, 2, 1, 3)` 把两个宏块维换到最前面、把内部 `2×2` 维换到最后，再展平。在我们的练习一实测中，把这张 `4×4` 图和另一张 `2×4` 图（编号 `100..103, 110..113`）一起打包后：
- 序列总长为 $16 + 8 = 24$，变长注意力边界 **`cu_seqlens = [0, 16, 24]`**；
- 打包后直接执行 `packed.view(-1, 4)[0]`，得到的正是精确的左上角 `2×2` 邻域 **`[0.0, 1.0, 10.0, 11.0]`**；第 `1` 组是右上角 `[2.0, 3.0, 12.0, 13.0]`；第 `4` 组切入第二张图 `[100.0, 101.0, 110.0, 111.0]`。

下面这幅流程图把从动态像素取整、宏块重排打包到 Chunked Prefill 切片与 Prefix Cache 盐值保护的整条数据链路串起来（图源见 [dynamic-res-packing-and-chunked-prefill.mmd](figures/dynamic-res-packing-and-chunked-prefill.mmd)）：

```mermaid
flowchart LR
  Img["原始图像 H×W<br/>例：448×448 与 224×224"] --> Grid["动态分辨率对齐<br/>factor = 14×2 = 28<br/>网格：32×32 与 16×16"]
  Grid --> Reorder["2×2 宏块重排<br/>(h/2, 2, w/2, 2).permute(0,2,1,3)<br/>确保空间 2×2 邻域在内存连续"]
  Reorder --> Pack["变长序列打包 + cu_seqlens<br/>[0, 1024, 1280] + 2D-RoPE<br/>无 Padding 跑 Varlen Attention"]
  Pack --> Merger["PatchMerger (2×2 -> 1)<br/>1024 -> 256 tokens<br/>256 -> 64 tokens"]
  Merger --> ECache["EncoderCache[mm_hash]<br/>内容哈希（Blake3/SHA256）<br/>独立于文本 token ID"]
  ECache --> Splice["Chunked Prefill 切片融合<br/>PlaceholderRange(offset, length, is_embed)<br/>按 [chunk_start, chunk_end) 精准替换"]
  Splice --> KVHash["KV Prefix Cache 盐值保护<br/>extra_keys = ('mm', mm_hash, rel_offset)<br/>防止相同占位符 token ID 误命中"]
```

### 3.2 第二个隐蔽陷阱：Chunked Prefill 切进图像内部，以及相同 `<|image_pad|>` 引发的前缀撞车

再看一个短序列的精确例子，弄懂“Chunk 切分对齐”和“Prefix Hash 碰撞”为什么一不小心就会出错。

设想一条长度为 `7` 的 Prompt（`token_id = 99` 代表图像区占位符，`10, 11` 是普通文本）：
- 完整 `prompt_ids = [10, 99, 99, 99, 99, 99, 11]`；
- 下标 `[1, 6)`（`offset = 1, length = 5`）是视觉区，但首尾两个位置分别是 `<|vision_start|>` 和 `<|vision_end|>`，因此 `is_embed = [False, True, True, True, False]`，真正需要从 ViT 输出取的嵌入只有 **`3`** 行（`emb[0], emb[1], emb[2]`）。

现在 Chunked Prefill 按最大批 token 预算 `4` 把它切成了两步：
1. **Chunk 1 `[0, 4)`**：只覆盖 Prompt 下标 `0, 1, 2, 3`，落入占位符区间的相对下标是 `start_idx = 0, end_idx = 3`。通过 `is_embed` 前缀和索引 `get_embeds_indices_in_range(0, 3)` 计算出只需取 **`emb[0:2]`**（第 `0, 1` 行嵌入），最终当前步 `is_mm_embed = [False, False, True, True]`——位置 `1` 的 `<|vision_start|>` 稳稳保留了文本词嵌入！
2. **Chunk 2 `[4, 7)`**：相对下标 `start_idx = 3, end_idx = 5`，索引出 **`emb[2:3]`**，只把位置 `4` 替换成最后一行图像特征，`is_mm_embed = [True, False, False]`。

**关键反转来了**：如果第 2 步计算完成后，这段前缀 `[10, 99, 99, 99]`（`block_size = 4`）被写入 KV Prefix Cache。紧接着下一位用户发来另一张完全不同的图 `img_b`，它的 Tokenizer 展开结果一模一样——前 4 个 token 依然是 `[10, 99, 99, 99]`！如果块哈希只算 `token_ids`（即 [04.06](../../04-inference-serving/06-prefix-cache-safe-reuse/README.md) 的纯文本规则），`img_b` 就会**直接命中并复用 `img_a` 的 KV Cache**，输出张冠李戴的胡话！而且即使同一张图 `img_a` 出现在块内不同相对位置（比如 `offset=1` vs `offset=2`），因为占位符全是 `99`，块内 `token_ids` 仍然可能全等。因此 Prefix Cache 块哈希**必须把 `("mm", mm_hash, offset - blk_start)` 作为额外键混入哈希输入**。

---

## 4. 从原理走到当前代码

本节所有源码路径与符号核验自 **`vLLM` `main` 分支固定 commit `479741e5b4066245cba005ed9ce7a9f23c7396fc`**（检索时间 `2026-12-11T11:02:02+08:00`；`origin` 最新稳定发布 tag 为 `v0.35.0`，而 EPD 论文 `arXiv:2501.05460v1` 历史基线对比的是 `vLLM 0.6.1.post1`）。

### 4.1 源码路径一：动态分辨率 ViT 打包与 `2×2` 宏块索引对齐

**它回答前文的什么问题？** 在真实引擎里，不同分辨率图像怎样以零填充打包进 ViT，并让 `PatchMerger` 的 `view` 与 2D-RoPE、窗口注意力完全对齐？

在 [`vllm/model_executor/models/qwen2_vl.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/model_executor/models/qwen2_vl.py)（L473–520、L609–647）中：
1. `Qwen2VisionPatchMerger.forward` 仅用 `x = x.view(-1, self.hidden_size)`（其中 `self.hidden_size = context_dim * spatial_merge_size**2`）便把连续 4 个 token 合并过两层 MLP；
2. 为了让 `view` 刚好落进 `2×2` 空间邻域，`Qwen2VisionTransformer.rot_pos_emb` 对每个 `(t, h, w)` 图像／视频网格执行 `.reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()`，使 2D-RoPE 坐标与输入 patch 块的宏块内存序逐一对应；
3. 到了 [`vllm/model_executor/models/qwen2_5_vl.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/model_executor/models/qwen2_5_vl.py)（L691–771、L880–930、L1031–1093），为了压制超高分辨率图全层 $O(N^2)$ ViT 注意力开销，又引入了 `get_window_index_thw` 与 `prepare_encoder_metadata`：把所有图的 patch 先按窗口维重排（`hidden_states[window_index, :, :]`）并分别构造全图 `cu_seqlens` 与局部 `cu_window_seqlens`，非全注意力层只跑窗口内的 `cu_window_seqlens`，仅 `fullatt_block_indexes` 层跑 `cu_seqlens`，并在 `self.merger(hidden_states)` 之后通过 `hidden_states[reverse_indices, :]` 把空间顺序还原回 Prompt 占位符期望的顺序。

### 4.2 源码路径二：内容哈希与 KV Prefix Cache 盐值注入

**它回答前文的什么问题？** 怎么为任意图像／视频计算唯一指纹 `mm_hash`，以及怎么防止相同占位符 token ID 在 Prefix Cache 中串图？

1. **带长度前缀帧的 `MultiModalHasher`**（[`vllm/multimodal/hasher.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/hasher.py) L26–165、L229–242）：默认使用 `blake3`（支持 FIPS 切换到 `sha256`/`sha512`），每个张量／字节片前都写入 8 字节小端长度与容器类型标记（`_TAG_SEQUENCE`/`_TAG_MAPPING`/`_TAG_LEAF`），避免不同形状的嵌套结构拼接出相同字节流导致哈希碰撞；对 `MediaWithBytes` 若存在原编码字节则直接对压缩字节（及 `io_config`）算哈希，省去全像素拷贝；
2. **KV 块哈希混入相对偏移**（[`vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/kv_cache_utils.py) L562–628）：`_gen_mm_extra_hash_keys` 遍历落入 `[start_token_idx, end_token_idx)` 的每个特征，生成三元组 `("mm", mm_feature.identifier, offset - start_token_idx)`，随 `parent_block_hash` 与当前块 token tuple 一起送入 `hash_block_tokens`——既区分不同图片，也区分同一张图在相同占位符块内的起始偏移。

### 4.3 源码路径三：编码预算、`EncoderCacheManager` 与调度器跨块回退

**它回答前文的什么问题？** 一张超大图或一批多图请求进来时，调度器怎样防止单步 ViT 计算爆炸、怎样安全释放缓存，又怎样把特征精确贴进 Chunked Prefill？

1. **两道硬预算**（[`vllm/multimodal/encoder_budget.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/encoder_budget.py) L44–194 与 [`vllm/v1/core/encoder_cache_manager.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/encoder_cache_manager.py) L485–542）：`compute_mm_encoder_budget` 在启动时根据模型单物品最大视觉 token 数 `max_tokens_per_mm_item` 兜底抬高 `encoder_compute_budget` 与 `encoder_cache_size`，保证至少能装下一件单模态大输入；同时在 `profile_encoder_cache` 阶段用 `reserve_encoder_cache_residency` 从 KV 可用显存中预扣出编码缓存槽位；
2. **引用计数与 `freeable` FIFO 驱逐**（[`vllm/v1/core/encoder_cache_manager.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/encoder_cache_manager.py) L94–113、L204–456）：
   - `EncoderCacheManager` 以**嵌入数量（而非含占位文本的 token 总长）**为槽位单位；
   - 通过 `cached: dict[str, set[str]]` 记录正在引用某 `mm_hash` 的请求集合，并用 `request_hash_refs[req_id][mm_hash]` 统计同一请求（例如多轮对话携带重复历史图片）出现的次数——只有当最后一个引用也调用 `free_encoder_input` 释放且再无其他请求持有该 `mm_hash` 时，条目才会移入 `freeable`（`OrderedDict`），等待后续 `can_allocate` 空间不足时按 FIFO 真正淘汰并把 `mm_hash` 放入 `freed` 通知 Worker 释放 GPU 显存；
3. **调度器窗口扫描与回退**（[`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/core/sched/scheduler.py) L2243–2530）：
   - `_try_schedule_encoder_inputs` 扫描落在当前步 `[num_computed_tokens, encoder_window_end)` 的多模态项；
   - 若 `disable_chunked_mm_input=True` 且当前 Prefill chunk 只覆盖图像一部分，**或者**剩余 `encoder_compute_budget`／`EncoderCacheManager` 空间不够容纳整张图，调度器立即把 `num_new_tokens` 截断回退到 `start_pos - num_computed_tokens`（只算图像之前的纯文本；若已在图像内部则回退为 `0`），绝不强行拆开双向注意力图像；
   - 注意一个关键细节（L2263–2264 & L2407–2422）：同一个请求里重复出现的相同 `mm_hash` 会进入 `duplicate_encoder_inputs`，仍需对它调用 `check_and_update_cache` 增加 `request_hash_refs` 计数，确保首处位置结束后不提前解锁缓存；
4. **Worker 侧批量打包与切片注入**（[`vllm/v1/worker/gpu/mm/encoder_runner.py`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/worker/gpu/mm/encoder_runner.py) L185–210、L242–349）：`execute_mm_encoder` 把多请求的多模态项按模态分组打包调用 `model.embed_multimodal`，存入 `encoder_cache.encoder_outputs[mm_hash]`；随后的 `gather_mm_embeddings` 根据 `PlaceholderRange.get_embeds_indices_in_range(start_idx, end_idx)` 与 `is_embed` 掩码，把嵌入精准贴入 `inputs_embeds` 预分配缓冲。

### 4.4 源码路径四与论文对照：EPD 三阶段解耦与 `ECConnector`

**它回答前文的什么问题？** 单卡内部预算管理仍无法把 ViT 权重从 Prefill／Decode 节点请出去，也挡不住超大 ViT 脉冲干扰正在运行的 Decode，生产系统怎样实现物理三阶段分离？

在 EPD 论文（`arXiv:2501.05460v1` §3.2–§3.3）中，作者用一组简洁的算子与迁移方程形式化了三阶段流水线（Eqs. 1–5）：
- **E 节点**：$v_t^e = E(i_m)$，仅驻留 MME 权重与 `MMBlockManager` 管理的输出缓存；对于多图或高分辨率切块请求，**Intra-Request Parallel（IRP）** 把彼此独立的图像 patch 拆发给多个无通信开销的数据并行编码 Worker 并发计算，谁先算完谁立刻启动 $\psi_{EP}$ 异步传输；
- **EP 迁移**：$v_t^p = \psi_{EP}(v_t^e)$，经 NVLink / InfiniBand / RoCE 异步把视觉嵌入从 E 的 MM Cache 送入 P 的 MM 接收区；
- **P 节点**：$kv_1^p, o_1^p = P(v_t^p, i_p)$，节点不加载 MME，释放出的 HBM 全数让给更大 Batch 或更长 KV Cache；随后经 $\psi_{PD}$ 把首轮 KV 与首 token 移交给纯自回归 **D 节点**。

下幅架构图对比了“共置（Colocated）”与“EPD 解耦”在显存驻留与执行时间轴上的本质区别（图源见 [vlm-heterogeneous-stages-and-epd.mmd](figures/vlm-heterogeneous-stages-and-epd.mmd)）：

```mermaid
flowchart TB
  subgraph Mono["模式 A：共置推理（Colocated E+PD，单引擎共享 GPU）"]
    direction TB
    M_In["多模态请求<br/>文本 + 高分辨率多图"] --> M_ViT["1. ViT 视觉编码突发<br/>占用显存：MME 权重 + ViT 激活<br/>阻塞同步其他请求的 Decode"]
    M_ViT --> M_EC["GPU EncoderCache<br/>(mm_hash -> embedding)"]
    M_EC --> M_Pre["2. LLM Prefill<br/>与 MME 竞争 HBM，挤压 KV 容量"]
    M_Pre --> M_Dec["3. LLM Decode<br/>被后续新请求的 ViT 脉冲打断<br/>ITL 出现长尾尖峰"]
  end

  subgraph EPD["模式 B：EPD 三阶段解耦（vLLM ECConnector / EPD 论文架构）"]
    direction LR
    E_Pool["Encoder 实例池 (--mm-encoder-only)<br/>只加载 MME 权重，无 KV Cache<br/>支持高 Batch / IRP 多卡并行编码"]
    EC_Tx["ECConnector 异步迁移<br/>ECMooncakeConnector (RDMA/TCP)<br/>或 ECExampleConnector / ECCPUConnector<br/>按 mm_hash 缓存与事件路由"]
    P_Pool["Prefill 实例池 (--enable-mm-embeds)<br/>只加载 LLM + MM 接收区 + KV Cache<br/>注入外部嵌入，跳过 ViT 计算"]
    KV_Tx["KVConnector<br/>(NIXL / Mooncake)<br/>传输首 Token 后 KV"]
    D_Pool["Decode 实例池<br/>纯自回归带宽优化<br/>不受 ViT 与 Prefill 脉冲干扰"]

    E_Pool --> EC_Tx --> P_Pool --> KV_Tx --> D_Pool
  end
```

对照当前 vLLM `main`（`479741e5`），这套思想已经落地为标准化接口（`docs/features/disagg_encoder.md`、`docs/features/mooncake_ec_connector_usage.md`）：
- **Encoder-only 运行器**：[`MMEncoderModelRunner`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/v1/worker/mm_encoder_model_runner.py)（通过 `--mm-encoder-only` 启动）完全跳过 LLM 权重加载、KV Cache 分配与解码采样器，专注于跑完 ViT 后通过 `ECConnectorBase.save_caches` 发布嵌入；
- **EC 传输连接器**：[`ECConnectorBase`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/distributed/ec_transfer/ec_connector/base.py) 在 Scheduler 侧提供 `has_cache_item` / `update_state_after_alloc` / `request_finished`，在 Worker 侧提供 `start_load_caches` / `save_caches`。调度器（`scheduler.py` L2477–2513）只要发现 `ec_connector.has_cache_item(mm_hash)` 为真，**只需扣减 `EncoderCacheManager` 空间槽位而不消耗 `encoder_compute_budget`**（因为 `num_encoder_embeds` 走外部拉取/推送注入，不消耗本地 ViT 算力！）；
- **生产级实现与当前边界**：[`ECExampleConnector`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/distributed/ec_transfer/ec_connector/example_connector.py) 用本地/共享存储的 `safetensors` 文件演示协议，而 [`ECMooncakeConnector`](https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/distributed/ec_transfer/ec_connector/mooncake_ec_connector.py) 则通过 ZMQ 控制面预留消费端提前注册的接收 Arena（`ec_buffer_size` 默认 `1 GB`）并用 Mooncake TransferEngine 走 RDMA 或 TCP 推送。**与论文 Ray 原型相比的重要工程限制**：目前 vLLM `ECMooncakeConnector` 要求 Producer 实例保持 `TP=1, PP=1, DP=1`（多编码卡的 IRP 横向并发由上游 Proxy 分发给多个单卡 Producer 实例实现，而非单实例内部切 TP），且需配对消费端的 `--enable-mm-embeds` 与 `--ec-events-config` ZMQ 事件流实现缓存感知路由。

---

## 5. 工程上怎样选择与验证

### 5.1 从论文实测与仿真对比看：什么时候应该拆 EPD，什么时候留在单卡？

把论文 `arXiv:2501.05460v1` §5 在 `8×A100/A800 82GB`（FP16、FlashAttention-2、对比 `vLLM 0.6.1.post1` 与扩展至 LMM 的 `DistServe`）上的实测规律，与本节练习二在 CPU 仿真下的定量拆解对照如下（**注意：论文硬件实测与本节 CPU 解析仿真处于不同软硬件环境，不可混为实机跑分**）：

| 对比维度 | 共置单实例 / 仅 PD 分离 | EPD 分离（E → P → D） | 证据来源与生效前提 |
| --- | --- | --- | --- |
| **编码节点显存占用** | 必须同驻 MME + LLM + KV | 仅驻留 MME；E 侧显存下降 **`78.3%–96.2%`**（无 KV 达 `15×`） | `arXiv:2501.05460v1` §5.3（MiniCPM-V 2.6 / InternVL2-8B/26B） |
| **Prefill 可用 KV Cache** | 被 MME 与 ViT 激活挤压（如 `InternVL2-26B` 10 张 4K 图仅剩 `36%`） | 释放 MME 后提升至 **`80%`**（`2.2×`），练习二 `80 GiB` 模型从 `49.0 GiB` 升至 **`64.0 GiB`** | 论文 Table 4；CPU 仿真 `results.json`（假设 `3 GiB` MME + `12 GiB` 激活） |
| **Decode ITL 稳定性** | 混合负载下新请求的 ViT 脉冲拖慢同步步长（仿真峰值 **`185.0 ms`**） | Decode 与编码完全物理隔离，ITL 稳在基准 **`25.0 ms`** | CPU 仿真 `results.json`（假设同步单卡阻塞模型） |
| **TTFT 降幅来源** | 单卡串行编码多张图 | 仅拆 E 与 P 只降 **`1.0%–9.8%`**；**开启多 E Worker IRP 后降 `32.8%–71.9%`**（仿真 `1w: 137.47 ms` -> `4w: 59.97 ms`） | 论文 §5.2 Fig. 5；CPU 仿真 `results.json` |
| **不适用／收益消失边界** | 纯文本或极轻量图（如 `InternVL2-8B` 300M ViT） | 轻量图下 `ECConnector` 序列化／ZMQ 握手与传输延迟可能抵消隔离收益；若瓶颈在 **LLM 最大上下文长度（OOCL）**（如论文 Table 2 `InternVL2-8B` 限死 `19` 张图），EPD 无法扩容 | 论文 §5.3 Table 2 & Table 4；第 13.02 节带宽门槛 |

### 5.2 选型与上线验收清单

1. **先做单机 `EncoderCache` + 预算限流，再决定是否上 EPD**：如果业务主要是单图低并发或多轮重复同一套底图，先启用 `EncoderCacheManager` + 内容哈希前缀缓存并调好 `max_num_encoder_input_tokens`；只有当线上出现**高分辨率多图导致 Decode ITL 抖动、KV 频频抢占、或 ViT 与 LLM 规模极度不对称需要独立扩缩容**时，再引入 EPD。
2. **EPD 必须搭配多实例 IRP 与 `mm_hash` 路由**：论文 §5.2 明确证明“只拆阶段、不开多编码 Worker 并发（EPD without IRP）”对 TTFT 改善有限（`< 10%`）；上生产时要么在 Proxy 层把多图请求的各图像分发给多个 `ECMooncakeConnector` Producer 实例，要么开启 `--ec-events-config` 让路由层优先把同一批共享图片粘到已缓存的节点。
3. **带宽门槛估算（EP 传输 vs 本地重算）**：设一张 `1008×672` 图像经 `PatchMerger` 后生成 `864` 个视觉 token、嵌入维 `d = 3584`、`BF16`（`2 B`），其单图嵌入体积为 $864 \times 3584 \times 2 = 6{,}193{,}152\text{ B}$（约 `5.91 MiB` / `6.19 MB`）。在 `200 Gbps`（`25 GB/s`）RDMA 链路上仅需 `~0.25 ms`，远低于重算一次 ViT 的十几毫秒；但若退化成 `1 Gbps` 千兆以太网或高频写盘再读，传输就可能抹平并发收益。
4. **上线前四项必查核验**：
   - `MME` 输出维度校验（注意 Qwen3-VL / DeepStack 等多特征拼接模型中 `encoder_output_width` 可能大于 LM `hidden_size`，参见 vLLM `encoder_output_width.py`）；
   - `disable_chunked_mm_input` 与 `enable_chunked_prefill` 组合下，超长视频／超大图请求是否触发 `encoder_compute_budget` 死等饿死（参考 `compute_mm_encoder_budget` 的自动抬高逻辑）；
   - 开启 Prefix Caching 时核验不同图片 + 相同 Prompt 模板绝不出现跨图缓存误命中；
   - 使用 `ECMooncakeConnector` 时核对 `ec_buffer_size`、`WITH_NVIDIA_PEERMEM` 与 `MC_FORCE_TCP`（参见 `mooncake_ec_connector_usage.md`）。

---

## 6. 代码练习

本节提供两道可在普通 CPU 环境（`PyTorch CPU` + Python 标准库）独立运行的工程练习，起始骨架见 [exercises.py](code/exercises.py)，完整答案见 [answers.py](code/answers.py)，单元测试见 [test_answers.py](code/test_answers.py)。

### 练习一：动态分辨率 `2×2` 宏块打包、Chunked Prefill 切片与前缀防碰撞哈希

**目标**：在 [exercises.py](code/exercises.py) 中实现以下四个接口，把从图像尺寸对齐到 LLM 嵌入融合与 KV 哈希保护的语义全部跑通：

1. `compute_dynamic_grid_and_tokens(height, width, *, patch_size=14, spatial_merge_size=2, min_pixels=..., max_pixels=...) -> tuple[int, int, int]`：实现基于 `factor = patch_size * spatial_merge_size` 的取整与 `[min_pixels, max_pixels]` 面积等比缩放，返回 `(grid_h, grid_w, merged_tokens)`。
2. `pack_patches_and_build_cu_seqlens(patch_features_by_image, *, spatial_merge_size=2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`：把多张不同分辨率的 `(grid_h, grid_w, dim)` patch 网格重排为 `2×2` 空间邻域在序列维连续的打包张量 `packed`、对应二维坐标 `pos_ids` 以及 `int32` 边界前缀和 `cu_seqlens`。
3. `PlaceholderSpec` 与 `gather_chunked_mm_embeddings(...)`：支持跨图像切块的 Chunked Prefill 切片 `[chunk_start, chunk_end)`，结合 `is_embed` 布尔掩码保留 `<|vision_start|>`/`<|vision_end|>` 的文本词嵌入并精确拼入视觉特征切片。
4. `compute_mm_prefix_block_hashes(token_ids, placeholders, block_size)`：复现 `kv_cache_utils._gen_mm_extra_hash_keys` 机制，在每块完整块哈希中混入 `("mm", mm_hash, ph.offset - blk_start)`。

**输入约束与验收条件**：
- `compute_dynamic_grid_and_tokens(224, 224)` 必须返回 `(16, 16, 64)`；`(448, 448)` 返回 `(32, 32, 256)`；`(2000, 2000)` 受 `max_pixels` 限制且网格均为 `2` 的倍数；
- 对 `4×4` 网格按 `10*y + x` 编号并打包后，`packed.view(-1, 4)[0]` 必须等于 `[0.0, 1.0, 10.0, 11.0]`；
- 同样的占位符 token ID `[10, 99, 99, 99]`，替换 `mm_hash` 或把 `offset` 从 `1` 移至 `2` 后，第 `0` 块前缀哈希必须不同。

<details>
<summary>详解与参考答案（含行号锚点与实测输出）</summary>

- **完整实现**：见 [answers.py](code/answers.py) 第 `16–55` 行（`PlaceholderSpec`）、第 `193–457` 行（`compute_dynamic_grid_and_tokens`、`pack_patches_and_build_cu_seqlens`、`gather_chunked_mm_embeddings`、`compute_mm_prefix_block_hashes`）。
- **核心思路**：
  1. `pack_patches_and_build_cu_seqlens` 通过 `.reshape(merge_h, m, merge_w, m, dim).permute(0, 2, 1, 3, 4).reshape(grid_h * grid_w, dim)` 把每个 `2×2` 块拉成连续 4 行，与 `Qwen2VisionTransformer.rot_pos_emb` 完全一致；若误用直接 `reshape(grid_h * grid_w, dim)` 会把同一行 4 个 patch 错当成 `2×2` 块；
  2. `gather_chunked_mm_embeddings` 先把文本 `text_embed_weight[chunk_tokens]` 铺底，再对重叠 `[chunk_start, chunk_end)` 的占位符用 `is_embed.int().cumsum(dim=0)` 把提示词相对切片 `[start_rel, end_rel)` 映射成视觉嵌入切片 `[emb_start, emb_end)`，然后按 `torch.nonzero(mask_slice)` 局部偏移写回，避开整段覆写误伤 `<|vision_start|>`/`<|vision_end|>` 的常见错误；
  3. 常见错误：忘记在 `compute_mm_prefix_block_hashes` 中记录**相对块起点的偏移 `ph.offset - blk_start`**，导致同一图像出现在纯 `<|image_pad|>` 块内不同位置时仍撞出相同哈希。
- **运行命令与 CPU 实测输出**（日志见 [unittest.txt](evidence/runs/unittest.txt) 与 [results.json](evidence/runs/cpu/results.json)）：
  - 命令：`PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir evidence/runs/cpu`（退出码 `0`）；
  - 实测关键输出：`224x224 -> [16, 16, 64]`、`1008x672 -> [72, 48, 864]`、`cu_seqlens = [0, 16, 24]`、`first_merged_2x2_group = [0.0, 1.0, 4.0, 5.0]`（`run_answers.py` 用 `arange(16)` 行步长 `4` 构造；`test_answers.py` 用 `10*y + x` 构造并验证首组为 `[0.0, 1.0, 10.0, 11.0]`）、Chunk 1/2 掩码分别为 `[false, false, true, true]` 与 `[true, false, false]`、两张图同占位符第 `0` 块哈希分别为 `"1f58bd26fbfa4e1e"` 与 `"e554abd8cce9d203"`。

</details>

### 练习二：`EncoderCacheManager` 调度回退与共置 vs EPD 分离建模

**目标**：在 [exercises.py](code/exercises.py) 中实现以下两类组件：

1. `EncoderCacheSimulator` 与 `schedule_step_with_encoder_budget`：复现 vLLM V1 `EncoderCacheManager` 的引用计数、重复引用去重（`request_hash_refs`）、`freeable` FIFO 淘汰，以及调度器在 `disable_chunked_mm_input=True` 且剩余 `encoder_compute_budget` 或缓存槽位不足时将 `scheduled_new_tokens` 回退至图像起点之前；
2. `simulate_colocated_vs_epd(node_cfg, workload, *, num_encoder_workers=1)`：对比共置（E+PD）与 EPD 分离（1 个编码 Worker 与 4-Worker IRP）在 Prefill 可用 KV 容量、Decode ITL 尖峰与 TTFT 上的变化。

**输入约束与验收条件**：
- 同一请求内重复引用同一 `mm_hash` 两次时只扣减一次 `num_free_slots`，且仅释放第 `0` 次引用时条目不得进入 `freeable`（`num_freeable_slots` 不变），必须等两次全释放后才允许被新请求 FIFO 驱逐；
- `schedule_step_with_encoder_budget` 在遇到因预算不足而无法整张调度的新图像时，必须在循环外对 `scheduled_ids` 调用 `allocate`，并按 `duplicate_ids` 补充 `check_and_update_cache`，避免提前漏计数或错删引用；
- 在 `80 GiB` HBM（`MME = 3 GiB`、`LLM = 16 GiB`、`ViT 激活峰值 = 12 GiB`、`25 ms` Decode 基准步长、`200 Gbps` EC 传输）混合 4 请求负载下，EPD 必须体现更高 KV 容量、零 Decode ITL 尖峰，且 4-Worker IRP 的平均与 P99 TTFT 均明显优于单 Worker EPD 与共置基线。

<details>
<summary>详解与参考答案（含模型边界与实测对比）</summary>

- **完整实现**：见 [answers.py](code/answers.py) 第 `460–799` 行（`EncoderCacheSimulator`、`schedule_step_with_encoder_budget`、`simulate_colocated_vs_epd`）。
- **核心思路与排查点**：
  1. 初版编写 `schedule_step_with_encoder_budget` 时最容易犯的 bug 是把“本步同请求内重复出现”的判断写进 `if ph.mm_hash in seen_hashes or cache_mgr.check_and_update_cache(...)` 的短路条件里——一旦 `seen_hashes` 命中导致 `check_and_update_cache` 被跳过，第 2 次出现的 `input_id` 就不会记入 `request_hash_refs`，释放第 1 次引用时缓存就被提前解锁！对照 vLLM `scheduler.py` L2263–2264，必须把重复项记入 `duplicate_ids`，在 `allocate()` 之后补调 `check_and_update_cache`（本节单元测试 `test_encoder_cache_pinning_and_fifo_eviction` 专测此分支）；
  2. `simulate_colocated_vs_epd` 用离散事件堆模型分别刻画 `colocated_epd`（MME 权重 + 激活挤占 `15 GiB`，且 ViT+Prefill 同步脉冲卡住 Decode 步长）与 `disaggregated_epd`（Prefill 池释放出 `64.0 GiB` KV 空间，Decode 独立保底 `25.0 ms` ITL，E 侧用最小堆模拟多 Worker IRP 并行编码 + `ec_transfer_gbps` 异步传输耗时）。
- **运行结果与硬件边界**：
  - 全套 `7` 项单元测试在普通与 `-O` 模式下均通过（`0.017s` / `0.001s`），`ruff` 与 `mypy --strict` 零错误，结果已保存于 [results.json](evidence/runs/cpu/results.json)；
  - CLI 仿真对比数值（属于解析排队仿真，非 GPU 实机压测）：
    - `colocated`：Prefill 可用 KV **`49.0 GiB`**（`401,408` tokens），`mean_ttft = 159.5 ms`，`p99_ttft = 235.0 ms`，`max_decode_itl = 185.0 ms`，总完工 `250.0 ms`；
    - `epd_1_worker`：Prefill 可用 KV **`64.0 GiB`**（`524,288` tokens，+`30.6%`），`mean_ttft = 137.47 ms`，`p99_ttft = 192.294 ms`，`max_decode_itl = 25.0 ms`，总完工 `207.294 ms`；
    - `epd_4_workers_irp`：Prefill 可用 KV **`64.0 GiB`**，`mean_ttft = 59.97 ms`（较共置下降 `62.4%`），`p99_ttft = 82.294 ms`，`max_decode_itl = 25.0 ms`，总完工 `97.294 ms`。
  - **边界说明**：本机为 macOS CPU 环境，未实机启动 NVIDIA GPU 多节点 `ECMooncakeConnector` RDMA 链路；仿真假设无网络排队丢包且多图可完全由 IRP 并发拆解，实际生产中单图超大分辨率还受单张图自身 ViT 切块或序列并行限制。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么同样把图传给大模型，VLM 推理不能直接沿用纯文本 LLM 的“P+D 两阶段”调度和文本 Prefix Cache？ | 第一，多模态增加了高算术强度、无 KV Cache、双向注意力的视觉编码阶段（E），它对批大小和并行的诉求（无通信 DP/IRP）与带宽受限的 Decode 截然不同；第二，不同图像经过 Tokenizer 后在文本序列里对应的 `<\|image_pad\|>` token ID 完全相同，直接复用纯文本块哈希会把完全不同的图像前缀错误命中，必须在块哈希里混入图像内容哈希 `mm_hash` 与相对偏移 `offset - start_token_idx`。 |
| 实现分析 | 在 `Qwen2-VL`／`Qwen2.5-VL` 里，为什么预处理和 2D-RoPE 要把网格 reshape 成 `(h//2, 2, w//2, 2)` 再 `permute(0, 2, 1, 3)`？如果开启 Chunked Prefill，调度器怎么避免把一张图切成两半送进 ViT？ | `PatchMerger` 在 ViT 末端直接执行 `x.view(-1, context_dim * 4)` 合并相邻 4 个 token；提前做 `permute(0, 2, 1, 3)` 才能让空间 `2×2` 邻域在内存里连续（否则会误把同一横排的 4 个 patch 合并），同时 2D-RoPE 必须同步按该顺序排布。对于 Chunked Prefill，vLLM `_try_schedule_encoder_inputs` 在 `disable_chunked_mm_input=True` 且预算只够盖住部分图像时，把 `num_new_tokens` 回退至 `start_pos - num_computed_tokens`，只先算图前文本，直到下一轮预算够整张图编码后再一起计算并由 `gather_mm_embeddings` 分段融合进 Prefill。 |
| 方案选择 | 什么情况下只做单机 `EncoderCache` + 编码预算就行，什么情况下必须拆 EPD（甚至开 IRP）？EPD 有哪些做不到的事？ | 若并发不大、单图尺寸适中且系统公告图等重复率高，单机 `EncoderCacheManager` + 内容前缀缓存即可省掉大部分重复 ViT 计算；但当高分多图频发导致 **Decode ITL 抖动**、**MME 权重与激活挤压 KV Cache**（如 `InternVL2-26B` 多图场景）或**编码与 LLM 规模极度不对称需要独立扩缩容**时，应上 EPD，并且必须配合多实例 IRP 才能大幅压低多图请求 TTFT（否则论文测得仅降 `1%–9.8%`）。但 EPD **不能突破 LLM 最大上下文长度限制（OOCL）**，也不适用于图极小、网传与控制面开销反超 ViT 计算的轻量负载。 |
| 排障验证 | 线上部署了多模态服务或 `ECMooncakeConnector` 后，遇到“多轮对话图特征提前丢失”“不同图输出串图”或“EPD 消费端一直超时等待”分别怎么查？ | ① 多轮同一张图偶发 `Encoder cache miss`：排查调度器对 `duplicate_encoder_inputs` 是否正确累加了 `request_hash_refs` 引用计数，以及是否有未配对 `free_encoder_input`；② 不同图输出张冠李戴：核验 Prefix Cache 块哈希是否启用了 `("mm", mm_hash, rel_offset)` 额外键，以及上游 `MultiModalHasher` 是否对自定义图像对象退化成了不稳定的 pickle；③ `ECMooncakeConnector` 消费端等待超时（`push_wait_timeout_s`）：核对 Producer 是否误开了 `TP/PP/DP > 1`（目前要求保持 `1`）、Proxy `--ec-consumer-zmq-addrs` 是否与消费端 `ec_ip:ec_port` 一致、生产/消费端 `mooncake_protocol`（`rdma` vs `tcp` 与 `MC_FORCE_TCP=1`）及 `WITH_NVIDIA_PEERMEM` 是否匹配。 |

---

## 8. 适用范围与延伸

- **教学简化与证据边界**：本文所有 Python 代码运行验证均在 **macOS CPU（PyTorch 2.15.0, Python 3.12.16）** 完成；练习二中 EPD 与共置的延迟／显存数据是**基于解析队列模型的仿真结果**，论文中的硬件实测数字（如 `8×A100/A800 82GB` 上 E 侧显存降 `78.3%–96.2%`、TTFT 降 `32.8%–71.9%`）明确来自 `arXiv:2501.05460v1`（基线为 `vLLM 0.6.1.post1`）。本地未启动多节点 GPU 或 RDMA HCA 实测 `ECMooncakeConnector`。
- **常见误区**：① 误以为“把 E 从 P 拆出去就一定能大幅降 TTFT”——如果不加多图并行（IRP）或缓存命中，单串行链路还要多付一跳传输与序列化开销；② 误以为所有模型的视觉嵌入维度一定等于 LM `hidden_size`——部分多特征融合模型（如 DeepStack）输出更宽张量，需在启动时通过 `measure_encoder_output_widths` 实测后再分配 `ECConnector` 缓冲。
- **延伸阅读**：
  - 下一节规划（`14.02`）：长视频与高帧率流式 VLM 的时间采样、M-RoPE 三维位置编码、视觉 Token 剪枝（EVS）与长视频 KV 淘汰；
  - 横向关联：[13.02 分布式 KV Cache 池（Mooncake Store / LMCache P2P）](../../13-storage-and-kv-offload/02-distributed-kv-cache-pool/README.md) 深入对比 Mooncake TransferEngine 控制／数据面与 RDMA 内存注册机制。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
