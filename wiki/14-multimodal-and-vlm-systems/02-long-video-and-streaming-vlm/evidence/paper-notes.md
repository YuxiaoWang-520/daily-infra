# 论文阅读笔记与实现核对（`14.02`）

检索与核对时间：`2026-12-14T11:02:00+08:00`（原始 HTML 与提取文本均缓存于 `.cache/upstream/papers/`；因 arXiv 论文受版权／再分发条款约束，本目录仅保存个人阅读笔记、公式推导与表格对照，不直接搬运论文全文）。

---

## 1. Qwen2.5-VL Technical Report（`arXiv:2502.13923v1`）

- **题名**：*Qwen2.5-VL Technical Report*
- **作者**：Shuai Bai, Keqin Chen, Xuejing Liu 等（Qwen Team）
- **发布时间**：`2025-02-19`
- **链接**：<https://arxiv.org/abs/2502.13923>（本次核对版本 `v1`）
- **重点核对章节与表格**：§2.1 Table 1、§2.1.1（Fast and Efficient Vision Encoder）、§2.1.2（Native Dynamic Resolution and Frame Rate）、§2.1.3（Multimodal Rotary Position Embedding Aligned to Absolute Time）。

### 核心公式与参数事实

1. **Table 1 架构参数（`3B`／`7B`／`72B`）**：
   - ViT 统一为 `32` 层、`16` 头、`hidden_size = 1280`、`intermediate_size = 3456`、`patch_size = 14`、`window_size = 112`（即 `8×8` patches），仅 `fullatt_block_indexes = {7, 15, 23, 31}` 这 `4` 层做全注意力，其余 `28` 层做窗口注意力使计算与分辨率呈线性关系。
   - LLM 侧以 `7B` 为例：`28` 层、`4` KV heads、`head_dim = 128`、`hidden_size = 3584`、`vocab_size = 151646`。
2. **3D Patch Partitioning（§2.1.1）**：
   - 保持 `14×14` 空间 patch 单元，对视频将连续 `temporal_patch_size = 2` 帧打包成 1 个 3D 卷积管（tube），直接将 ViT 与 LLM 侧时间步 token 数减半。
3. **对齐绝对时间的 M-RoPE（§2.1.2–§2.1.3）**：
   - Qwen2-VL 的时间位置 ID 仅按帧序号递增，不区分采样率（`fps`）。
   - Qwen2.5-VL 将 M-RoPE 的时间维 `t` 与真实物理秒数对齐，使模型通过时间 ID 间隔感知事件节奏与精确时间定位，且不增加额外计算头。

### 论文与 vLLM 实现对照

- 在 `vllm` (`42dfe1d2`) `vllm/model_executor/models/qwen2_5_vl.py` 中：
  - `Qwen2_5_VisionPatchEmbed`（L502–529）使用 `Conv3dLayer(..., kernel_size=(temporal_patch_size, patch_size, patch_size), stride=kernel_size, bias=False)`。
  - `iter_mm_grid_thw` 与 `get_mrope_input_positions`（L1277–1358）用 `t_factor = second_per_grid_ts * tokens_per_second` 计算 `grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)`。
  - **实现细节差异提示**：在开启 EVS 剪枝的路径 `_postprocess_video_embeds_evs`（L1571）中，代码写了 `second_per_grid_ts = second_per_grid_ts.long()` 并调用 `compute_mrope_for_media`（`evs.py` L95–151），而常规未剪枝路径 `iter_mm_grid_thw`（L1308）直接取浮点 `seconds.data.item()`；对于 `second_per_grid_ts < 1.0`（如高采样率 `fps = 4`、每 2 帧 `0.5 s`）的输入，`.long()` 截断会把 `0.5` 变成 `0`，这是源码阅读必须注意的已知实现差异。
  - 同时，Qwen3-VL（`qwen3_vl.py` L1746–1808、`mrope.py` L235–246）进一步演进为在视频帧间显式插入文本时间戳 `<{timestamp:.1f} seconds>` 并采用交错频率排列 `apply_interleaved_rope`（`[THWTHW...TT]`）。

---

## 2. Efficient Video Sampling（EVS，`arXiv:2510.14624v1`）

- **题名**：*Efficient Video Sampling: Pruning Temporally Redundant Tokens for Faster VLM Inference*
- **作者**：Natan Bagrov, Eugene Khvedchenia, Borys Tymchenko 等（NVIDIA Corporation）
- **发布时间**：`2025-10-16`
- **链接**：<https://arxiv.org/abs/2510.14624>（本次核对版本 `v1`）
- **重点核对章节与图表**：§3.1–3.5（RGB vs Embedding 空间剪枝、Position-Preserving vs Sequential、Stochastic Uptraining、TTFT 与 KV 公式）、§4.1–4.3 Tables 1–4、Appendix A.1 Table 5 & A.2 Table 6 & A.3 Eq. (1)。

### 核心公式与实验数据

1. **Embedding 空间余弦相异度剪枝（§3.2）**：
   - 对 ViT 输出 $\mathbf{E}\in\mathbb{R}^{C\times T\times H'\times W'}$，沿通道维计算相邻帧同位置 patch 的余弦相异度 $D_{p,t} = 1 - \cos(\mathbf{E}_{:,t,p}, \mathbf{E}_{:,t-1,p})$。
   - **第一帧锚点无条件保留**：$\mathbf{M}_0 = \mathbf{1}^{H'\times W'}$；其余帧按序列级分位数阈值 $d$（保留变化最大的 $1-q$ 比例 patch）生成二值掩码 $\mathbf{M}$。
   - 表 1 对比（`q=0.75`，Plug-in，保持位置 ID）：VideoMME `8` 帧下 Embedding 空间为 `56.00` vs RGB 空间 `54.30`；`128` 帧下为 `64.20` vs `63.80`。
2. **Position-Preserving vs Sequential 位置重排（§3.3 & §4.2 Table 2）**：
   - Position-Preserving：$\mathbf{E}' = \mathrm{gather}(\mathbf{E}, \mathbf{M})$，$\mathbf{P}' = \mathrm{gather}(\text{position\_ids}, \mathbf{M})$。
   - 表 2 关键结论（`q=0.75`）：**Plug-in（未再训练）**时两种位置编码非常接近甚至 Sequential 略占优（例如 VideoMME 32 帧 `61.40` vs `61.30`，128 帧 `65.30` vs `64.20`）；而经过 **Uptraining**（随机采样 $q \sim \text{Beta}(\alpha,\beta)$）后，Position-Preserving 在 8 组对比中胜出 7 组（例如 TempCompass 32 帧 `70.63` vs `69.68`，VideoMME 128 帧 `68.10` vs `68.00` 且超越无剪枝基线 `67.30`）。
3. **TTFT 加速与 KV 显存（§3.5、Appendix A.2 Table 6）**：
   - 环境：`H100 80GB`、`TRT-LLM v0.20.0rc2`、`BS=1`、`32` 帧 `512×512`、`Qwen2.5-7B / 14B + CRADIO-H`、`100` prompt + `128` output tokens。
   - LLM TTFT（仅语言主干）：`14B` 模型从 `0.37860 s`（无剪枝）降至 `0.18854 s`（`q=0.50`，约 `2.0×`）、`0.09358 s`（`q=0.75`，约 `4.0×`）、`0.04421 s`（`q=0.90`，约 `8.6×`）、`0.02648 s`（`q=0.95`，约 `14.3×`）；`7B` 模型从 `0.1892 s` 降至 `0.0950 s`（`q=0.50`）、`0.0482 s`（`q=0.75`）、`0.0228 s`（`q=0.90`）、`0.0141 s`（`q=0.95`，约 `13.4×`）。
   - 全流程 `TTFT_vlm`（含 ViT）受限于编码阶段不可削减部分：`7B` 从 `0.3138 s` 降至 `0.1495 s`（`q=0.90`），`14B` 从 `0.50528 s` 降至 `0.17178 s`（`q=0.90`）。LLM KV Cache 容量随 $(1-q)$ 线性下降（A.3 Eq. (1)）。

### 论文与 vLLM 实现对照

- `vllm/multimodal/video_prune/evs.py`（L16–93）实现了 Embedding 空间余弦相异度剪枝：用 `255 * torch.ones_like(...)` 保证首帧排在最前，用 `argsort(..., descending=True, stable=True)` 取前 `max(tokens_per_frame, int(total_tokens * (1 - q)))` 个 token，保证与 `PromptReplacement` 预分配的占位符总数精确一致。
- `MultiModalPruner`（`mm_pruning.py` L18–151）与 `recompute_mrope_positions`（`evs.py` L154–355）实现了论文的 Position-Preserving 策略，并在 Chunked Prefill 切分同一媒体时正确推进与平移后续文本位置和 `mrope_positions_delta`。
- `vllm` 的额外系统约束：开启 `--video-pruning-rate` 时强制关闭 Encoder CUDA Graph（`qwen2_5_vl.py` L1728），因为输出 token 数与具体视频内容和调度块相关。

---

## 3. VidCom2（`arXiv:2505.14454v2`）

- **题名**：*Video Compression Commander: Plug-and-Play Inference Acceleration for Video Large Language Models*
- **作者**：Xuyang Liu, Yiyu Wang, Junpeng Ma, Linfeng Zhang（EMNLP 2025）
- **发布时间**：`2025-05-20`（v2 修订 `2025-11-18`）
- **链接**：<https://arxiv.org/abs/2505.14454>
- **与 vLLM 的对照**：`vllm/multimodal/video_prune/vidcom2.py`（L13–123）仅在 Qwen3-VL 上开放（`supported_video_pruning_methods = ("evs", "vidcom2")`）。相比 EVS 仅看相邻帧局部差分、可能把整个静止镜头后面的帧剪到 `0` token，VidCom2 选择方差最小的 `50%` 通道计算多尺度高斯核（$\alpha \in \{2^{-3},\dots,2^1\}$）与视频均值/帧均值中心的相似度，按各帧独特性 softmax 分配动态配额，保底每帧至少 `1` 个 token，并通过精确增删把总 token 数调齐至 `max(num_frames, int(total * (1 - q)))`。

---

## 4. StreamingVLM（`arXiv:2510.09608v2`）

- **题名**：*StreamingVLM: Real-Time Understanding for Infinite Video Streams*
- **作者**：Ruyi Xu, Guangxuan Xiao, Yukang Chen, Liuning He, Yao Lu, Song Han（MIT HAN Lab）
- **发布时间**：`2025-10-10`（v2 修订 `2026-05-31`）
- **链接**：<https://arxiv.org/abs/2510.09608>
- **重点核对章节**：§2.1（Inference Scheme & Contiguous RoPE）、§2.2（Overlapped-Chunk SFT）、§3.3（Efficiency Tests）、§3.4.1 Table 4 & §3.4.2 Table 5。

### 核心机制与实验边界

1. **非对称紧凑流式 KV Cache（§2.1）**：
   - 保留三段状态：**Attention Sink 文本 token**（默认 $T_{\text{sink}} = 512$）、**近期文本长窗口**（$T_{\text{window}} = 512$）和**近期视觉短窗口**（$V_{\text{window}} = 16\text{ s}$）。
   - **先淘汰旧视觉 token，后淘汰早期文本**：利用文本历史摘要保留长期记忆，用紧凑视觉窗口感知当前动作，将 KV 显存与单步注意力计算封死在常量上限。
2. **Contiguous 3D RoPE（§2.1 & §3.4.1 Table 4）**：
   - 如果淘汰旧 KV 后继续用不断递增的原生 RoPE 索引，很快会超出模型训练上下文长度并产生分布漂移；因此 StreamingVLM 将保留下来的 KV 与新进入 token 的 3D RoPE 索引向左平移保持连续，使最大位置编码落入训练范围内。
   - Table 4 消融（Inf-Streams-Eval 对 GPT-4o† 胜率）：Native 无限流降到 `25.09%`，加 Contiguous RoPE 恢复到 `66.18%`；对 Livecc∞ 从 `60.32%` 升至 `99.12%`。
3. **训练-推理对齐（§2.2）与实测限制（§3.3）**：
   - 直接零样本套用上述滑动淘汰往往损坏交叉注意力；论文用重叠窗口（$W = 24\text{ s}, O = 12\text{ s}$）切分 1 秒交错 V/T 块做 SFT 教会模型该分布。在单张 NVIDIA H100 上支持 `8 FPS` 实时流式解说（per-token 延迟稳态低于 `0.1 s/token`）。

---

## 5. ReKV（`arXiv:2503.00540v1`）

- **题名**：*Streaming Video Question-Answering with In-context Video KV-Cache Retrieval*
- **作者**：Shangzhe Di, Zhelun Yu, Guanghao Zhang 等（ICLR 2025）
- **发布时间**：`2025-03-01`
- **链接**：<https://arxiv.org/abs/2503.00540>
- **重点核对章节**：§3（Method Eqs. (1)–(3) & Positional Encoding）、§4.5 Table 5。

### 核心机制与适用边界

1. **滑动窗口增量编码 + 全量分级卸载（§3 Eq. (1)）**：
   - 对无法提前知道将来会问什么问题的 **StreamingVQA** 场景，直接永久丢弃旧视觉 KV 会失去细节。ReKV 利用因果掩码的独立性把视频编码与问答解耦：视频流按块以滑动窗口长度 $l_L$ 编码（`Eq. (1)`），出窗的旧视频 KV Cache 卸载到 Host RAM 或磁盘。
2. **层内键向量均值检索（§3 Eqs. (2)–(3)）**：
   - 为每帧／每个时间块缓存平均 Key 向量 $\mathbf{v} = \frac{1}{N_f}\sum_{j=1}^{N_f} \mathbf{k}_j$；当问题 $q$ 到达时，在每层内部独立计算问题平均 Query 向量 $\mathbf{q} = \frac{1}{N_q}\sum_{k=1}^{N_q} \mathbf{q}_k$ 与各块的余弦相似度，把 Top-$r$ 历史 KV 块重新加载到 GPU 参与自回归生成，并将选中序列按连续位置编码排列（避免稀疏跨度分布外问题）。
3. **Table 5 实测指标（1 小时 1080P RVS-Ego，0.5 FPS = 1,800 帧）**：
   - `LLaVA-OV-7B` + Internal Retrieval：RVS-Ego 准确率 `63.7`（均匀采样 `56.2`），编码速度 `11 FPS`，问答端到端延迟 `3.3 s`（External CLIP 检索因需额外模型占 `55 GB` 显存且耗时 `5.8 s`，Internal 为 `38 GB`），每小时卸载 KV Cache 体积 **`18.8 GB/h`**（`0.5B` 模型为 `4.0 GB/h`）。
