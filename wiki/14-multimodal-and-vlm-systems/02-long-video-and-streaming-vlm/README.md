---
title: "长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？"
date: "2026-12-14"
timezone: "Asia/Shanghai"
status: published
chapter: "14-multimodal-and-vlm-systems"
section: "02"
article_id: "14.02"
topics: [Long Video VLM, Dynamic FPS, Conv3d Tube, M-RoPE, EVS, VidCom2, MultiModalPruner, StreamingVLM, ReKV]
prerequisites: ["14.01", "13.01"]
source_checked_at: "2026-12-14T11:02:00+08:00，固定 vLLM main (42dfe1d2，最新标签 v0.35.0) 与 arXiv:2502.13923v1 / 2510.14624v1 / 2505.14454v2 / 2510.09608v2 / 2503.00540v1"
---

# 长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？

<!-- textbook-nav -->
> 所属章节：[第 14 章：多模态与长视频 VLM 推理与训练系统](../README.md) ｜ 本节编号：`14.02` ｜ 发布日期：`2026-12-14`
> 上一节：[14.01 多模态 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md) ｜ 下一节：[14.03 多模态 VLM 分布式训练与 Packing](../03-vlm-distributed-training-and-packing/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：把多模态 VLM 从几张静态图片推进到分钟级长视频和小时级高帧率视频流时，系统会同时撞上**三重墙**——**序列长度墙**（`1` 小时 `1 FPS` 视频即可膨胀出数十万视觉 token，远超模型 `32K` 上下文与单卡 KV 容量）、**时序错位墙**（固定帧号编码分不清慢放与快进，直接裁剪 token 又会打乱 M-RoPE 三维坐标并让后续文本偏移出错）以及**流式分布外墙**（单纯截断历史 KV 后若不重锚定 3D 位置索引，RoPE 超出训练跨度导致生成崩坏）。生产与前沿系统通过四级协同防线逐层化解：**① 输入侧时间采样与 3D 卷积管（`Conv3d` Tube）**在进 ViT 前把连续帧两两压半并配合局部窗口注意力控制前端算力；**② 绝对时间／交错 M-RoPE**让位置旋转角编码真实物理秒数并均衡频段分配；**③ 训练无关 Token 剪枝（EVS／VidCom2）与 `MultiModalPruner` 位置重算**在 ViT 后按时间冗余裁剪 KV 占位符并精确散回原 `(t, h, w)` 坐标；**④ 无限流式 KV 管理**则按业务分化为两条架构路线——实时连续解说采用“Attention Sink + 紧凑窗口 + Contiguous 3D RoPE”把显存压成常量（StreamingVLM），随机历史回溯问答采用“滑窗增量编码 + 分级卸载 + 层内均值 Key-Query 检索回载”（ReKV）。

前置阅读：[14.01 多模态 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md)、[13.01 分级 KV Cache 卸载](../../13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [14.01](../01-vlm-inference-pipeline-and-epd/README.md) 中，我们解决了几张高清图片进入 VLM 时的动态分辨率打包、`EncoderCacheManager` 复用以及 EPD 池化部署。但一旦业务从“多图文档”切到**长视频分析与实时视频流**，你会立刻遇到三类更棘手的线上故障：

1. **安防／体育长视频问答（`1` 小时、`1080p`、按 `1 FPS` 采样）**：原始 `3,600` 帧若缩放至 `392×672`（每帧合并后 `14×24 = 336` token），即便经过连续 `2` 帧合并成 `1,800` 个时间管（tube），依然会产生 **`604,800` 个视觉 token**。以 `Qwen2.5-VL-7B`（`28` 层、`4` 个 KV 头、`head_dim=128`、BF16，单 token KV 占 `57,344 B`）计算，仅 KV Cache 就要吃掉 **`32.30 GiB`** 显存，再加上文本与 QA 开销总计 `32.69 GiB`——在单张 `80 GB` H100 上扣除权重与激活几乎没有并发空间，且直接撞穿 `32,768` 的原生上下文上限。
2. **智能体／直播流式解说（`8 FPS` 持续输入、每 `2 s` 交错吐出解说文本）**：如果保留完整上下文，KV 显存与单步注意力的计算成本线性膨胀，在 `2–5` 分钟内就会突破延迟 SLA（例如 `< 0.1 s/token`）或 OOM；如果简单把视频切成互不重叠的 `100 s` 切片，模型在每个切片开头会丢失长期上下文并在切片末尾出现延迟尖峰。
3. **跨采样率与剪枝后时空定位错乱**：同一段 `10` 秒跑车漂移视频，用户有时按 `1 FPS` 抽帧提问“几秒开始刹车”，有时按 `4 FPS` 精细抽帧；或者线上为了省显存开启了 `75%` 视觉 token 剪枝，结果 LLM 输出的时间戳与空间定位全部漂移。

这三类故障共同引出本节唯一的核心问题：

> **长视频与高帧率流式 VLM 怎样通过动态时间采样与 3D 卷积管、绝对时间／交错 M-RoPE、训练无关 Token 剪枝（EVS／VidCom2）以及流式多模态 KV Cache 管理协同，在不丢失时空定位的前提下突破显存墙与延迟上限？**

---

## 2. 先补齐必要基础：为什么长视频需要“前端减帧 + 三维坐标 + 后端剪枝／淘汰”？

先从一个能口算的小数字账本看清长视频在计算流各阶段的“膨胀系数”。假设视频原始帧率为 `24 FPS`、时长 `60 s`（共 `1,440` 帧），目标单帧分辨率 `392×672`，模型配置遵循 `Qwen2.5-VL-7B` 默认几何（`patch_size = 14`、`spatial_merge_size = 2`、`temporal_patch_size = 2`、`num_layers = 28`、`num_kv_heads = 4`、`head_dim = 128`、BF16 `2 B`）：

1. **如果不做时间采样**：`1,440` 帧分成 `720` 个时间管，每管 `(392/28)×(672/28) = 14×24 = 336` 个合并后视觉 token，总计 `241,920` 个 token，仅 `1` 分钟视频就需要 **`12.92 GiB`** KV Cache。
2. **动态 FPS 采样 + 3D Conv Tube**：若按 `target_fps = 2.0` 采样，`1,440` 帧降为 `120` 帧；再经过步长为 `2` 的 3D 卷积管叠合并，时间网格只剩 `grid_t = 60`，最终进入 LLM 的视觉 token 降至 **`20,160`** 个，KV Cache 压缩至 **`1,102.5 MiB`**（约 `1.08 GiB`）。
3. **但硬降帧会漏掉瞬时动作，且固定上下文仍装不下小时级流**：如果把 `1` 小时视频强制压缩到 `768` 帧上限（平均每 `4.7` 秒才看 `1` 帧），快动作与小文字瞬间消失；反之，如果想以较高帧率保留细节，就不能在进入 ViT 时把所有静止背景也无差别送进 LLM。

在这里就地定义本节四个核心机制术语：

- **3D 卷积管（3D Conv Tube）**：ViT 输入层把空间块大小 `(patch_size, patch_size)` 扩展到时间维 `(temporal_patch_size, patch_size, patch_size)`（如 `(2, 14, 14)`），一次把连续 `temporal_patch_size` 帧的像素块投射成单个视觉特征，直接将 ViT 与 LLM 的时间序列长度减半。
- **多模态旋转位置编码（M-RoPE，Multimodal RoPE）**：把注意力头内 `head_dim // 2` 个旋转频率通道拆成时间 `T`、高度 `H`、宽度 `W` 三段（`mrope_section`），分别乘上三维坐标 `(t, h, w)`；对于纯文本 token 令 `t = h = w`，使 M-RoPE 数学上严格退化为传统 1D-RoPE。
- **高效视频采样剪枝（EVS，Efficient Video Sampling）**：在 ViT 编码后计算相邻时间片同空间位置 embedding 的余弦相异度 $1 - \cos(\mathbf{E}_{t,p}, \mathbf{E}_{t-1,p})$，无条件保底第 `0` 帧作为时间锚点，丢弃其余帧中变化最小的 `q` 比例静态块，并由调度与执行引擎把保留 token 的原始 `(t, h, w)` 位置散回 LLM 输入。
- **流式 KV 淘汰与回载（Streaming Eviction vs. KV Retrieval）**：当视频流长度超过上下文上限时，前者仅在 GPU 保留“注意力汇聚锚点（Sink）+ 近期文本窗口 + 短近期视觉窗口”并左移 3D RoPE 索引保持有界（StreamingVLM）；后者把历史视频 KV 分块卸载到 CPU RAM／磁盘，问答到达时按层内 Key-Query 均值相似度按需加载回 GPU（ReKV）。

```mermaid
flowchart LR
  V["原始视频流<br/>24-60 FPS, 变长分辨率"] --> S["① 动态 FPS 采样<br/>Qwen2VL/Qwen3VL Backend<br/>clamp 到 [min, max_frames]"]
  S --> T["② 3D Conv Tube + ViT<br/>kernel=(2,14,14) 压半<br/>28/32 层 112×112 窗口注意力"]
  T --> P{"③ 是否启用 Token 剪枝?<br/>--video-pruning-rate q"}
  P -- "关闭 (常规离线)" --> M1["M-RoPE 物理时间坐标<br/>t = idx × second_per_grid × tps"]
  P -- "开启 (EVS / VidCom2)" --> PR["保底第 0 帧 / 帧均配额<br/>尾部附加 4/5 维位置通道"]
  PR --> MP["MultiModalPruner<br/>recompute_mrope_positions<br/>散回原 (t,h,w) + 平移后缀文本"]
  M1 --> L{"④ 上下文是否超限<br/>(小时级 / 无限流)?"}
  MP --> L
  L -- "有界长视频 (vLLM V1 主干)" --> KV1["Paged KV + Prefix Cache<br/>(见 04.03 / 14.01)"]
  L -- "实时连续解说 (StreamingVLM)" --> KV2["T_sink + T_window + V_window<br/>Contiguous 3D RoPE 左移封顶"]
  L -- "随机历史问答 (ReKV)" --> KV3["滑窗编码 + RAM/Disk 卸载<br/>层内 Key-Query 检索回载 Top-r"]
```

---

## 3. 用具体例子走一遍：从 `16` 帧图像到剪枝后的精确三维坐标

在钻进复杂的调度代码前，先用手工算得清的小数字，完整走一遍“采样 → 3D 管合并 → EVS 剪枝 → Position-Preserving 位置重算”。本节配套的 [CLI 验证脚本](code/run_answers.py) 精确复现了这一组输入（实测输出保存在 [results.json](evidence/runs/cpu/results.json)）。

### 3.1 采样与 3D Tube 几何

假设输入视频共 `16` 帧、采样率 `2 FPS`（总时长 `8 s`），每帧缩放至 `56×56` 像素，前缀提示文本占 `prefix_len = 5` 个位置（`[0, 1, 2, 3, 4]`，包含 `<|vision_start|>`），视频之后还有 `suffix_len = 3` 个问题 token：

1. **3D Conv Tube 与 Spatial Merger**：
   - `patch_size = 14`，`spatial_merge_size = 2`，`temporal_patch_size = 2`。
   - 经 `Conv3d` 叠并后，时间网格数 `grid_t = 16 / 2 = 8`，空间网格 `(grid_h, grid_w) = (4, 4)`；经 `2×2` Merger 后每时间管只剩 `tokens_per_frame = (4/2)×(4/2) = 4` 个视觉 token。
   - 全视频未剪枝共有 `8 × 4 = 32` 个视觉 token（在内存里按 `(t, h, w)` 展平为索引 `0..31`）。
2. **对齐绝对时间的原始 3D 坐标**：
   - 按 `Qwen2.5-VL` 配置，`second_per_grid_ts = temporal_patch_size / sample_fps = 2 / 2.0 = 1.0` s/tube，`tokens_per_second = 2.0`，因此时间缩放因子 `t_factor = 1.0 × 2.0 = 2.0`。
   - 视觉区块起点从 `prefix_len = 5` 开始，所以第 `t ∈ {0..7}` 个时间管、空间行 `h ∈ {0, 1}`、列 `w ∈ {0, 1}` 的原始坐标为：
     $$(\text{pos}_t, \text{pos}_h, \text{pos}_w) = (5 + 2t,\; 5 + h,\; 5 + w)$$
   - 注意最后一管（`t = 7`）的时间坐标已经到达 `5 + 2 × 7 = 19`！因此未剪枝时，整段视觉区块占据的最大位置编号为 `19`，紧接其后的 `3` 个文本后缀 token 必须从 `20` 开始取 `[20, 21, 22]`。

### 3.2 开启 EVS（`q = 0.50`）后的稀疏挑选与位置重算

现在我们向其中第 `2`、`4`、`6` 号时间管的个别格子注入剧烈动作变化，其余大部分背景保持近似静止，并设置剪枝率 `q = 0.5`（保留 `32 × (1 - 0.5) = 16` 个视觉 token）：

1. **保留谁**：第 `0` 帧时间管（索引 `0..3`）被赋予哨兵相异度 `255.0`，全部无条件保留；余下 `12` 个名额按 `1 - cosine_similarity` 从高到低选出运动变化最大的 `12` 个空间格子（例如来自 `t = 2, 3, 4, 5, 6, 7` 中的局部区域，`results.json` 中真实选出的 16 个 token 坐标为 `t = [5,5,5,5, 9,9, 11,11, 13,13,13, 15, 17,17, 19,19]`）。
2. **坐标不能按 `5..20` 顺序重编号**：在 Prompt 预处理阶段，engine 只知道最终会保留 `16` 个视觉槽位，于是预留了 `16` 个 `<|video_pad|>` 占位符。如果直接按文本顺序给它们编号 `5..20`，第 `6` 管（`12 s` 处）的动作会被误当成第 `3` 管，空间行/列也会全部错位。
3. **Position-Preserving 重算**：
   - 保留的 `16` 个视觉 token 依然携带各自的原始 `(pos_t, pos_h, pos_w)`（例如 `(9, 5, 6)`、`(13, 6, 5)`、`(19, 6, 6)`）；
   - 后缀 `3` 个文本 token 仍保持在 **`[20, 21, 22]`**（紧接原始视觉最大坐标 `19 + 1 = 20` 之后，保证视觉与问题之间的相对时间距离不被压缩扭曲）；
   - 此时全序列物理长度为 `5 + 16 + 3 = 24`，最大位置 ID 为 `22`，于是 Decode 阶段用于推进后续生成 token 的偏移量 **`mrope_position_delta = 22 + 1 - 24 = -1`**。第 1 个新生成 token 的下标是 `24`，它在 `RopeState` 里加上 `delta = -1` 刚好得到 `23`，与 `[20, 21, 22]` 严丝合缝衔接！

> **初学者最容易踩的算术误区**：很多人以为剪掉了 `16` 个 token，`mrope_position_delta` 就一定等于 `0` 或某个正整数，其实恰恰相反——当时间跨度小于被剪掉的 token 数、或空间维度在序列里“多占槽位但少增坐标”时（例如一帧 `4` 个 token 只让 `h, w` 各自前进 `1`，最大坐标增加少于 `4`），`max_pos + 1` 完全可能**小于**序列长度 `N`，得出负的 `mrope_position_delta`（本例为 `-1`）。只要记住通用公式 `delta = max_pos + 1 - total_seq_len`，Decode 步永远不会算错。

---

## 4. 从原理走到当前代码

本节所有 vLLM 代码路径均固定核验于官方仓库 `main` 分支 commit `42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a`（检索时间 `2026-12-14T11:02:00+08:00`，最新稳定 tag 为 `v0.35.0`）。

### 4.1 动态时间采样与 3D Conv Tube：`Qwen2VLVideoBackend` 与 `Qwen3VLVideoBackend`

在长视频进入 ViT 前，vLLM 通过 [vllm/multimodal/video.py](https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/multimodal/video.py)（本地摘录 [video_sampling-excerpt.txt](evidence/upstream/vllm/video_sampling-excerpt.txt)）按模型家族注册不同采样器，而不是让所有视频以原始 `30/60 FPS` 裸跑：

- **通用均匀采样（`VideoBackend`，L209–247）**：取 `min(num_frames, total_frames, floor(duration * fps))` 后等距抽帧。
- **Qwen2-VL / Qwen2.5-VL 动态 FPS 采样（`Qwen2VLVideoBackend`，L616–674）**：强制设置硬上限 `_MAX_FRAMES = 768`、`_MAX_FPS = 30`、默认 `min_frames = 4`：
  1. 先把 `max_frames` 向下对齐到 `temporal_patch_size`（默认 `2`）的整数倍；
  2. 计算目标帧数 `n = total_frames_num / original_fps * min(target.fps, 30)`，夹紧到 `[min_frames, max_frames, total_frames_num]` 后再向下取整为 `temporal_patch_size` 的倍数；
  3. 故意使用与 HuggingFace `Qwen2VLVideoProcessor` 一致的 `torch.arange(0, total_frames_num, total_frames_num / n).int()`（float32 步长）并做 `clamp(max=total_frames_num - 1)`，避免 float64 `np.linspace` 在边界处差出一帧。若容器元数据缺失帧率（`original_fps <= 0`），则直接抛出异常而非静默除零（提示：在少数非整除帧数如 `367` 帧时，float32 `torch.arange` 步长向下舍入可能多吐出一帧；本节练习实现改用 `float64` 乘法索引 `(torch.arange(aligned_n) * step).int()` 保住偶数对齐与 `max_frames` 上限）。
- **Qwen3-VL 采样（`Qwen3VLVideoBackend`，L370–412）**：若来源帧率未知则回退默认 `24.0 FPS`，改用 `np.linspace(0, max_frame_idx, num_frames).round().astype(int)` 采样（仍限制 `_MAX_FRAMES = 768`），不再要求采样帧数为偶数（单帧或奇数帧在后续按 `temporal_patch_size` 末尾复制补齐）。

采样帧随后在 [qwen2_5_vl.py](https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/model_executor/models/qwen2_5_vl.py) L502–529（本地摘录 [qwen_vl_video_and_mrope-excerpt.txt](evidence/upstream/vllm/qwen_vl_video_and_mrope-excerpt.txt)）通过 `Conv3dLayer(in_channels, hidden_size, kernel_size=(temporal_patch_size, patch_size, patch_size), stride=kernel_size, bias=False)` 把连续 `2` 帧的 `(14, 14)` 像素块折叠成 `1` 个特征向量；并在 `Qwen2.5-VL` ViT 的 `32` 层中仅让 `fullatt_block_indexes = {7, 15, 23, 31}` 这 `4` 层执行全图自注意力，其余 `28` 层用 `112×112`（即 `8×8` patch）窗口注意力把 ViT 复杂度从 $O(N^2)$ 降到线性 $O(N)$（`arXiv:2502.13923v1` §2.1.1）。

### 4.2 3D M-RoPE 的数学构造：从通道分段到绝对时间与交错布局

标准 1D-RoPE 将每对相邻／前后半区特征 $(x_j, x_{j+d/2})$ 旋转角度 $m \cdot \theta_j$，其中 $\theta_j = \text{base}^{-2j/d}$。M-RoPE 把总共 `half_dim = rotary_dim // 2` 个频率通道按配置 `mrope_section = [s_t, s_h, s_w]`（满足 $s_t + s_h + s_w = d_{\text{rot}}/2$）分配给三维坐标 $(p_t, p_h, p_w)$。在 [vllm/model_executor/layers/rotary_embedding/mrope.py](https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/model_executor/layers/rotary_embedding/mrope.py) L64–90、L235–246、L375–437 中，存在两种截然不同的通道组织方式：

1. **Chunked M-RoPE（Qwen2-VL／Qwen2.5-VL 默认，`mrope_interleaved=False`）**：
   前 `s_t` 对（低索引高频段）全部用 `t` 坐标旋转，中间 `s_h` 对用 `h` 坐标，最后 `s_w` 对（低频长波长段）用 `w` 坐标。
   - **缺点**：频率从高到低单调衰减，chunked 切法导致 `t` 独占最高频而 `w` 独占最低频，长视频时间外推时高频相位容易迅速混叠。
2. **Interleaved M-RoPE（Qwen3-VL 采用，`mrope_interleaved=True`）**：
   `apply_interleaved_rope`（L235–246）及 `_triton_mrope_forward`（L66–73）按通道下标模 `3` 轮流交错分配 `[T, H, W, T, H, W, ...]`（超出 `3 * s_h` 与 `3 * s_w` 的尾段全部归入 `T`），让 `T / H / W` 三个模态轴均匀覆盖高、中、低频段。

更关键的是**时间轴坐标怎么定**（`arXiv:2502.13923v1` §2.1.2–2.1.3 与 `qwen2_5_vl.py` L1277–1358）：
- 在 Qwen2-VL 中，时间坐标 `t` 只是管索引 `0, 1, 2, ...`，`0.5 FPS` 和 `4 FPS` 在位置编码上完全无法区分快慢；
- **Qwen2.5-VL 对齐绝对物理时间**：由 `second_per_grid_ts = temporal_patch_size / sample_fps` 算出每个时间管对应的物理秒数，再乘模型常量 `tokens_per_second`（`Qwen2.5-VL` 中为 `2.0`），即：
  $$t_{\text{coord}}(k) = \left\lfloor k \cdot \text{second\_per\_grid\_ts} \cdot \text{tokens\_per\_second} \right\rfloor$$
  当视频以 `1 FPS` 采样时 `second_per_grid_ts = 2.0`，相邻管时间 ID 步长为 `4`；当以 `2 FPS` 采样时步长为 `2`。模型从而天然感知物理时间间隔。
- **Qwen3-VL 的演进（`qwen3_vl.py` L1746–1808）**：取消了乘以浮点 `second_per_grid_ts` 的隐式缩放，改为直接在每帧视频 token 前插入文本格式的时间戳标记 `<{timestamp:.1f} seconds>`，同时将多维 RoPE 改为 Interleaved 布局。

而在推理引擎 Decode 阶段（[vllm/v1/worker/gpu/mm/rope.py](https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/v1/worker/gpu/mm/rope.py) L14–213），`RopeState` 仅在 Prefill 阶段查表 `prefill_positions[req_idx, :3, orig_pos]`；一旦进入 Decode，`_prepare_rope_positions_kernel`（L208）直接执行一维加和 `pos = orig_pos + delta`，无需保存或更新三维张量（其中 `positions` 多预留 1 位 dummy stride 也是为了兼容 `torch.compile`）。此外，`MRotaryEmbedding.__init__`（`mrope.py` L350）专门用 `positions_factor=4` 把 `cos_sin_cache` 放大到 `4 × max_position_embeddings`，防止长视频物理时间戳把位置索引撑出预计算缓存。

### 4.3 EVS 与 VidCom2 视觉剪枝 + `MultiModalPruner` 位置修复

直接把 `Conv3d` 后的长视频序列送进 LLM Prefill，自注意力依然要承受 $O(N^2)$ 算力与线性增长的 KV Cache。vLLM 已原生合入两种训练无关（training-free）的后编码视觉剪枝算法：

| 维度 | EVS（`vllm/multimodal/video_prune/evs.py` L16–93） | VidCom2（`vllm/multimodal/video_prune/vidcom2.py` L19–123） |
| --- | --- | --- |
| **原始论文** | NVIDIA `arXiv:2510.14624v1`（2025-10） | `arXiv:2505.14454v2`（EMNLP 2025） |
| **冗余度量** | 相邻时间管同位置特征余弦相异度 $D_{p,t} = 1 - \cos(\mathbf{E}_{t,p}, \mathbf{E}_{t-1,p})$ | 取方差最小的 `50%` 通道，用多尺度高斯核（$\alpha \in \{2^{-3},\dots,2^1\}$）衡量到视频中心与帧中心的综合相似度 |
| **帧级保底机制** | 注入哨兵值 `255.0` **无条件全保留第 `0` 帧**；其余帧按全局 `argsort` 截断，极端静态帧可能被剪到 `0` token | 用帧独特性 `softmax(T=0.01)` 动态分配每帧配额，**强制每帧至少留 `1` token**，再通过增删 TopK 误差调齐全局总预算 |
| **输出保留数** | $\max(\text{tokens\_per\_frame}, \lfloor N_{\text{total}}(1-q) \rfloor)$ | $\max(T, \min(\lfloor N_{\text{total}}(1-q) \rfloor, N_{\text{total}}))$ |
| **vLLM 当前支持范围** | 所有实现 `SupportsMultiModalPruning` 的模型（如 `Qwen2.5-VL`、`Qwen3-VL`） | 仅 `Qwen3-VL`（`qwen3_vl.py` L1962） |

**剪枝最关键的系统级耦合在于“调度占位符与 3D 位置如何对齐”**。追踪 vLLM 的完整执行路径（[mm_pruning.py](https://github.com/vllm-project/vllm/blob/42dfe1d2f5c77d81d1d85f36690f6712cb4bc22a/vllm/v1/worker/gpu/model_states/mm_pruning.py) L18–151 与 `evs.py` L154–355）：

1. **Prompt 处理阶段提前对齐占位符总数**：在 `Qwen2_5_VLMultiModalProcessor._get_prompt_updates`（`qwen2_5_vl.py` L1209–1225）中，一旦检测到 `video_pruning_rate > 0`，处理器就调用 `compute_retained_tokens_count` 只插入剪枝后的占位符数量（例如 `16` 个而非 `32` 个）。`Qwen3-VL` 更进一步（`qwen3_vl.py` L1707）：由于剪枝前还不知道每帧实际留多少 token，先把全额 `num_tokens` 占位符暂挂在第 0 帧位置、其余帧放 `0` 个（保留每帧的 `<|vision_start|>` / 时间戳文本），等运行后再重排。
2. **Encoder 输出携带“偷渡的位置通道”**：在 `Qwen2_5_VLForConditionalGeneration._postprocess_video_embeds_evs`（L1540–1599）里，ViT 计算完毕后立即算出 `retention_mask`，同时用 `compute_mrope_for_media` 构造出被选中 token 的原始 `(t, h, w, max_width)` `4` 通道（`Qwen3-VL` 则为 `[t, h, w, is_vision_start, is_video]` `5` 通道），**直接拼接在 `video_embeds` 最后 `4`（或 `5`）列**存入 `EncoderCache`！
3. **Target Forward 前由 `MultiModalPruner.recompute` 剥离并修正 `RopeState`**：在 `mm_pruning.py` L54–98 中，目标模型前向执行前，先按 `embeds[:, :inputs_embeds_size]` 剥离位置通道还原标准 hidden 维度，再调用 `recompute_mrope_positions` 把每个视频块在当前 Chunked Prefill 窗口里的真实 `(t, h, w)` 覆写回 `RopeState.prefill_positions`，并将后续文本全部平移、`update_prefill_positions` 刷新 `delta`；若开启投机解码草稿模型（`strip`，L41–52），草稿模型直接剥离通道并复用目标模型已算好的 `RopeState`。

> **源码核验发现的两个重要工程边界**：
> 1. **Encoder CUDA Graph 自动失效**：`qwen2_5_vl.py` L1728 明确规定当 `is_multimodal_pruning_enabled` 为真时返回空模态列表 `modalities = []`，强制禁用 Encoder CUDA Graph，因为剪枝输出形状与附加通道路径依赖真实像素内容并会触发 host-device 同步（`with gpu_sync_allowed()`）；
> 2. **Qwen2.5-VL EVS 路径下的浮点截断细节**：在 `qwen2_5_vl.py` L1571 的 `_postprocess_video_embeds_evs` 中，代码执行了 `second_per_grid_ts = second_per_grid_ts.long()`（对照未剪枝路径 `iter_mm_grid_thw` L1308 保留了浮点 `seconds.data.item()`）。对于高采样率视频（如 `4 FPS`、每 2 帧管仅 `0.5 s`），`.long()` 会把 `0.5` 截断成 `0`，使时间坐标坍缩为 `0`；高帧率场景下启用 `Qwen2.5-VL` EVS 时必须留意此实现细节（而在 `Qwen3-VL` 中已改用文本时间戳 + 原始坐标 gather，不受此影响）。

### 4.4 无限／小时级视频流的多模态 KV Cache：StreamingVLM vs. ReKV

注意一个明确的软件版本边界：**截至 `vllm` `42dfe1d2`，主干引擎仍面向单请求有界长视频（`_MAX_FRAMES = 768`）**；如果面对长达 `1–10` 小时或永不结束的流式摄像头／直播输入，即便开启 `q = 0.75` 的 EVS，总 token 与 M-RoPE 坐标仍然随时间 $O(T)$ 线性暴涨。此时必须从 Attention 与 KV Cache 层打破线性增长，目前业界和论文主要有两条正交架构路径：

1. **StreamingVLM（`arXiv:2510.09608v2`）—— 紧凑非对称窗口 + Contiguous 3D RoPE（面向“连续实时解说”）**：
   - **KV 分区策略（§2.1）**：把有限显存切为三块固定槽位——① 长度 $T_{\text{sink}}$（默认 `512`）的**初始系统与锚点文本**；② 长度 $T_{\text{window}}$（默认 `512`）的**近期历史文本窗口**；③ 仅覆盖最近 $V_{\text{window}}$（实验最优 `16 s`）的**紧凑视觉窗口**。当新视频帧涌入时，**优先淘汰早期视觉 KV，最后才挤出早期文本**（用紧凑文本历史维系长期语义记忆）。
   - **Contiguous 3D RoPE（§2.1 & §3.4.1 Table 4）**：如果把早期视觉 KV 淘汰后仍让新帧沿用全局递增的物理时间 RoPE 位置，很快会突破模型的训练长度限制，导致注意力分布崩坏（`Inf-Streams-Eval` 对 GPT-4o† 胜率从 `63.23%` 暴跌至 `25.09%`）。StreamingVLM 在每次淘汰后将保留下来的 KV 与新进入 token 的 3D RoPE 索引**向左平移保持连续**，把最大位置 ID 永久锁在训练上下文窗口之内（胜率反弹至 `66.18%`），配合重叠块 SFT（$W=24\text{ s}, O=12\text{ s}$）可在单张 H100 上以 `8 FPS` 稳态低于 `0.1 s/token` 无限运行。
2. **ReKV（`arXiv:2503.00540v1`）—— 滑窗增量编码 + 分级卸载 + 层内 KV 检索（面向“任意历史回溯问答”）**：
   - **编码与问答解耦（§3 Eq. (1)）**：连续解说允许忘掉 10 分钟前的背景画面，但监控回溯或长片 QA 可能在第 59 分钟突然追问第 3 分钟的细节。ReKV 利用因果掩码下“历史视频 KV 不依赖未来问题”的特性，用滑动窗口 $l_L$ 逐块增量编码视频流，并将出窗的旧视频 KV 全部异步卸载至 Host DRAM 或 NVMe（对应 [13.01](../../13-storage-and-kv-offload/01-tiered-kv-cache-offloading/README.md) 的分级卸载总线；`LLaVA-OV-7B` 在 `0.5 FPS` 下约 **`18.8 GB/h`**，`0.5B` 为 `4.0 GB/h`）。
   - **无额外模型参数的层内检索（§3 Eqs. (2)–(3)）**：为每个视频帧／块在每一层缓存均值键向量 $\mathbf{v} = \frac{1}{N_f}\sum \mathbf{k}_j$；当问题 $q$ 到来时，计算问题均值 Query $\mathbf{q} = \frac{1}{N_q}\sum \mathbf{q}_k$ 与各块的余弦相似度，各层独立挑出 Top-$r$ 历史块经 PCIe／RDMA 重新加载回 GPU 并按连续位置重编码作答（在 `1` 小时 RVS-Ego 上达到 `63.7%` 准确率、单次 QA 延迟 `3.3 s`、峰值显存 `38 GB`，显著优于外部 CLIP 检索的 `55 GB` 与 `5.8 s`）。

---

## 5. 工程上怎样选择与验证

### 5.1 四大策略对照与失效边界

| 策略／机制 | 解决的瓶颈 | 典型收益（来源与口径） | 代价与失效条件 |
| --- | --- | --- | --- |
| **动态 FPS + `Conv3d` + ViT 窗口** | 前端高帧率像素冗余与 ViT $O(N^2)$ 墙 | `Conv3d` 直接将时空 token 减半；28/32 层窗口注意力呈线性扩展（`arXiv:2502.13923v1` §2.1.1） | 上限 `_MAX_FRAMES=768` 硬截断长视频；极快瞬时动作在低 FPS 下漏采 |
| **EVS / VidCom2 后编码剪枝** | LLM Prefill $O(N^2)$ TTFT 与 KV 容量 | `H100 + TRT-LLM` 32 帧 `512×512` 下，`q=0.75` 使 `14B` `TTFT_llm` 降约 `4.0×`（`0.3786 s → 0.0936 s`），KV 线性缩减 `q`（`arXiv:2510.14624v1` Table 6） | **不加速 ViT 自身**（小 LLM 如 `7B` 总 `TTFT_vlm` 仅提速约 `1.78×`）；Plug-in 未 Uptrain 时 `q>=0.75` VideoMME 掉点可达 `-6.85%`；禁用 Encoder CUDA Graph 且**不限制无限流的 RoPE 增长** |
| **StreamingVLM（Sink + 窗口 + 连续 RoPE）** | 无限视频流显存 OOM 与 RoPE 越界 | 单 H100 跑 `8 FPS` 无限流且 KV 显存恒定（本节仿真 `1h` 仅 `0.208 GiB`，最大 RoPE `3,903`） | 永久淘汰旧视觉 KV，无法回答数十分钟前的细粒度视觉回忆；需重叠块 SFT 对齐训练分布 |
| **ReKV（滑窗编码 + Offload + 层内检索）** | 长视频随机历史提问的完整保留需求 | `1h` 1080p `0.5 FPS` RVS-Ego 准确率 `63.7%`，显著超越均匀采样 `56.2%`（`arXiv:2503.00540v1` Table 5） | 产生约 `4–19 GB/h` Host／NVMe 卸载开销；每次 QA 需 PCIe 回载延迟（本节模型约 `9.6 ms` 传输，含检索与调度约秒级） |

### 5.2 实测 vs. 仿真边界说明与排障清单

- **硬件实测 vs. CPU 仿真区分**：上表中 TRT-LLM H100 加速比与 Inf-Streams-Eval／RVS-Ego 精度全部来自对应原论文固定实验环境；本节 `code/` 中的数字为普通 CPU 上可精确复算的数学建模与队列／字节仿真（使用 `Qwen2.5-VL-7B` 单 token `57,344 B` KV 几何），不能直接替代多卡 GPU 端到端压测。
- **线上常见排障信号**：
  1. 开启 `--video-pruning-rate` 后发现 Encoder 阶段变慢：检查日志是否触发了预期内的 Encoder CUDA Graph 回退（`qwen2_5_vl.py` L1728）以及过多的 GPU-CPU 同步点；
  2. 长视频推理中途输出乱码或完全忽视前文：核对 M-RoPE `max_position_embeddings` 与 `positions_factor` 是否被 `second_per_grid_ts` 物理时间戳撑爆；
  3. 视频时空定位明显偏移（“把第 10 秒看成第 2 秒”）：排查是否错误采用了 Sequential 位置重编号而模型并未做对应微调，或者触发了 `Qwen2.5-VL` EVS 路径下 `second_per_grid_ts < 1.0` 的 `.long()` 截断。

---

## 6. 代码练习

所有练习代码位于 [code/exercises.py](code/exercises.py)，完整参考答案位于 [code/answers.py](code/answers.py)，单元测试位于 [code/test_answers.py](code/test_answers.py)。在普通 CPU + PyTorch 环境即可全部运行验证。

### 练习一：建立基础模型 —— 动态采样、3D 卷积管、M-RoPE 与 EVS 位置重算

在 [code/exercises.py](code/exercises.py) 中补全以下四个函数（辅助配置类 `VideoModelSpec`、`VideoSamplingConfig`、`MRoPESpec`、`EVSPruneSpec` 已在骨架中给出），使它们通过 [code/test_answers.py](code/test_answers.py) 中的前四项单元验收：

1. `sample_qwen2vl_frame_indices(total_frames_num, original_fps, target_fps, config=None) -> list[int]`：
   - **输入**：`total_frames_num`、`original_fps`、`target_fps` 及 `VideoSamplingConfig`（默认 `temporal_patch_size=2`、`min_frames=4`、`max_frames=768`、`max_fps=30.0`）。
   - **要求**：复现 `Qwen2VLVideoBackend` 的帧数对齐与无步长漂移索引采样；对非法输入（如 `total_frames_num < temporal_patch_size` 或 `original_fps <= 0`）抛出 `ValueError`。
2. `compute_video_grid_and_kv_bytes(num_sampled_frames, height, width, spec)`：
   - **输入**：采样帧数、分辨率与 `VideoModelSpec`。
   - **要求**：计算经 `temporal_patch_size` 末尾补齐后的 `(grid_t, grid_h, grid_w)`、经 `2×2` Merger 后的视觉 token 总数以及全层 BF16 KV Cache 字节数。
3. `apply_mrope_rotary(q, k, positions, spec)`：
   - **要求**：根据 `MRoPESpec`（`mrope_section`、`base`、`interleaved`）同时支持 1D `positions` 与 `(3, N)` 3D `positions` 的 NeoX split-half 旋转，覆盖 Chunked 与 `interleaved=True`（模 3 交错 `[THW...]`）两种布局，并校验 `sum(mrope_section) == head_dim // 2`、非负有限位置以及交错步长边界。
4. `evs_prune_and_recompute_mrope(video_embeds, video_grid_thw, spec)`：
   - **要求**：按 EVS 计算相邻时间管余弦相异度并强制全保留第 `0` 帧（哨兵值 `255.0`），结合 `EVSPruneSpec` 中的 `prefix_len` 与 `suffix_len` 输出 `retention_mask`、剪枝后嵌入、Position-Preserving 重算的 `(3, total_len)` 坐标及 `mrope_position_delta`。

**验收条件**：`PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` 中相关测试全过，且验证文本场景下 3D M-RoPE（无论 Chunked 或 Interleaved）与 1D RoPE 最大误差为 `0.0`，`16` 帧 `56×56` 示例在 `q=0.5`、`prefix_len=5`、`suffix_len=3` 下返回 `16` 个保留 token、后缀坐标 `[20, 21, 22]` 与 `mrope_position_delta = -1`。

<details>
<summary>详解与参考答案</summary>

- **实现思路**：
  1. **动态采样**：先把 `max_frames` 对齐到 `temporal_patch_size` 的整数倍，再把 `total_frames_num / original_fps * min(target_fps, max_fps)` 夹紧后同样向下对齐，确保任何采样视频都能被 `Conv3d` 整除消费；使用 `float64` 乘法索引 `(torch.arange(aligned_n, dtype=torch.float64) * step).int()` 并做 `clamp(max=total_frames_num - 1)`，避免 `float32` `torch.arange(0, total, total / n)` 在诸如 `367` 帧等非整除输入下多吐出一帧破坏偶数对齐。
  2. **M-RoPE 旋转与交错掩码**：先统一用 `float32` 算全矩阵 `cos, sin` 避免半精度溢出，再按 `interleaved` 分支决定直接切片拼接 `(s_t, s_h, s_w)` 还是按 `(channels % 3 == 1/2)` 做 `torch.where` 交错替换。当输入 `t == h == w` 时，无论怎样切分/交错取出来的频率角完全相同，因此与 1D-RoPE 结果在数值上严格重合（实测差 `0.0`）。
  3. **EVS 与 Position-Preserving**：先生成未剪枝的完整 `(3, T*H'*W')` 物理时间网格坐标（`t` 乘以 `tokens_per_second * second_per_grid_t`），再按 `retention_mask` 切片；后缀偏移固定锚定在未剪枝视频最大坐标之后（`max_video_pos + 1`），即使 `suffix_len=0` 且尾部帧全被剪空时，`mrope_position_delta` 也按 `max(max_video_pos, recomputed.max()) + 1 - total_len` 对齐，保证后续解码位置不倒退。
- **完整代码与运行验证**：见 [answers.py](code/answers.py)（L228–586）、[run_answers.py](code/run_answers.py) 与实测输出 [results.json](evidence/runs/cpu/results.json)；运行记录见 [unittest.txt](evidence/runs/unittest.txt)（退出码 `0`、`Ran 6 tests in 0.003s OK`）与 [cli.txt](evidence/runs/cli.txt)。
- **常见错误**：① 忘记 `argsort(..., descending=True, stable=True)` 导致同相异度像素打平顺序不确定；② 直接用 `int(total * (1.0 - 0.8))` 因 IEEE-754 浮点误差算出 `19` 而非 `20`；③ 忘记先按未剪枝坐标求 `max_video_pos` 而在尾部帧被删时把后续文本紧贴在前一帧上。

</details>

### 练习二：解决一个工程情境 —— 1 小时流式 VLM 四大 KV 策略定量权衡仿真

在 [code/exercises.py](code/exercises.py) 中实现 `simulate_long_video_strategies(spec, workload, policy) -> dict[str, StrategyResult]`：

- **业务情境**：向线上 `Qwen2.5-VL-7B` 单卡（预留 **`8.0 GiB`** KV 预算、`max_model_len = 32768`、PCIe Gen4 x16 有效带宽 `32.0 GB/s`）持续推入 **`1` 小时（`3,600 s`）、`1 FPS`、`392×672` 分辨率、每秒伴随 `2` 个解说文本 token** 的实时视频流，并在末尾附加 `64` token 提问与 `128` token 回答。
- **要求**：同时返回 `"dense_full"`、`"evs_pruned"`（`q=0.75`）、`"streaming_vlm"`（`T_sink=512, T_window=512, V_window=16 s`）与 `"rekv_retrieval"`（`rekv_window_tokens=4096, rekv_retrieve_frames=32`）四条路线的 `retained_gpu_tokens`、`peak_gpu_kv_gib`、`offloaded_host_gib`、`max_rope_pos_id`、`exceeds_kv_budget`、`exceeds_context_len`、`qa_reload_ms` 与 `supports_arbitrary_past_qa`。

**验收条件**：`test_streaming_1h_simulation_tradeoffs` 与边界输入异常测试全部通过；同时通过 `ruff check`、`ruff format --check` 与 `mypy --strict` 零报错检查。

<details>
<summary>详解与参考答案</summary>

- **计算推导与实测结果（源自 [results.json](evidence/runs/cpu/results.json)）**：
  1. **`dense_full`**：`1,800` 管 × `336` + `7,200` 文本 + `192` QA = **`612,192`** tokens，占用 **`32.695 GiB`** GPU KV，交错流下 `max_rope_pos_id = 50,591`，同时爆掉 `8 GiB` 显存预算和 `32K` 上下文限制。
  2. **`evs_pruned`（`q=0.75`）**：视觉 token 砍掉 `75%` 至 `151,200`（总 `158,592` tokens），峰值显存降到 **`8.470 GiB`**，但**仍超出 `8 GiB` 预算，且 Position-Preserving `max_rope_pos_id` 依然高达 `50,591`**——说明 EVS 只能按比例缩容，无法把无限流变成长久恒定显存。
  3. **`streaming_vlm`**：只保 `512 + 512` 文本 + `16 s` 视觉（`8` 管 × `336 = 2,688`）+ `192` QA = **`3,904`** tokens，峰值显存仅 **`0.208 GiB`**、`0` 卸载、`max_rope_pos_id = 3,903` 稳锁在 `32K` 内，代价值为 `supports_arbitrary_past_qa = False`。
  4. **`rekv_retrieval`**：活跃窗口 + 召回 `32` 帧（`16` 管 × `336 = 5,376` tokens + `192` QA = **`5,568`** tokens）仅占 **`0.297 GiB`** GPU KV，将全量 `32.300 GiB` 视频 KV 卸载至 Host RAM，每次提问仅需约 **`9.634 ms`** PCIe 传输即可回载所需历史画面，同时保住 `supports_arbitrary_past_qa = True`。
- **完整实现与硬件边界说明**：完整模拟代码见 [answers.py](code/answers.py)（L589–745）；本仿真精确核算了传输字节耗时，实际生产延迟还需加上层内 Key-Query 均值相似度检索计算以及 Host/GPU 分页调度开销（ReKV 论文在 `LLaVA-OV-7B` 1080p `0.5 FPS` 实测端到端 QA 延迟为 `3.3 s`）。
- **静态检查验证**：见 [ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt) 与 [mypy.txt](evidence/runs/mypy.txt)（均退出码 `0`）。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 为什么 `Qwen2.5-VL` 要用 `second_per_grid_ts` 去缩放 M-RoPE 的 `t` 坐标，而不是像 `Qwen2-VL` 那样按帧序号 `0, 1, 2...` 递增？ | 同一事件按 `1 FPS` 与 `4 FPS` 抽帧时，按帧序号编码会让模型误以为后者持续时间是前者的 4 倍；乘以 `second_per_grid_ts * tokens_per_second` 后，`t` 增量对应真实物理秒数，模型就能在变帧率输入下做跨采样率统一的事件速度理解与绝对时间戳定位。 |
| 实现分析 | 在 vLLM 里开启 `--video-pruning-rate`（EVS）后，占位符数量变少了，为什么不直接重新按顺序编排 M-RoPE，而是要在 `Encoder` 后面拼接 `4` 或 `5` 列位置通道再交给 `MultiModalPruner`？ | ① `PromptReplacement` 在预处理阶段就固定了占位符数目，`get_mrope_input_positions` 算出来的原本是连续错位坐标；② 只有等 `ViT` 跑完才知道哪几个空间格子被保留；③ 通过尾部附带原始 `(t, h, w)` 并在目标模型前向剥离重算（`recompute_mrope_positions`），既能把保留 token 放回真实三维坐标，还能把 Chunked Prefill 跨切块与后缀文本位移同步对齐，同时让投机草稿模型（`strip`）直接复用目标位置。 |
| 方案选择 | 给你一个 `80 GB` 单卡节点，分别面对“车载／体育赛事 `8 FPS` 连续流式解说”和“1 小时安防监控录像事后随机提问”两个需求，在 EVS、StreamingVLM 和 ReKV 之间怎么选？ | 连续解说选 **StreamingVLM**（关注最近几秒动作与文本历史摘要，用 `Sink + 窗口 + Contiguous 3D RoPE` 把显存与单步延迟封死在常量）；事后随机提问选 **ReKV**（不能丢掉过去任何一分钟的视觉细节，靠滑窗编码 + Host/磁盘分级卸载 + 层内均值 Key-Query 检索按需回载）；而 **EVS** 适合原本就在 `32K` 有界上下文内的离线中长视频剪枝加速，可与前两者正交叠加，但无法独自解决无限流 OOM 与 RoPE 越界。 |
| 排障验证 | 线上开启视频 Token 剪枝后发现两个异常：① `Qwen2.5-VL` 高帧率视频时间理解反常，甚至把所有帧的时间感揉在一起；② Encoder 阶段延迟比预期高了一截。怎么排查？ | ① 检查 `Qwen2.5-VL` 剪枝路径 `_postprocess_video_embeds_evs`（`qwen2_5_vl.py` L1571）是否把小于 `1.0` 的 `second_per_grid_ts` 截断成 `.long()` 的 `0`，导致高采样率视频所有时间坐标坍缩；② 检查是否因为开启剪枝导致 `get_encoder_cudagraph_config` 返回空模态而禁用了 Encoder CUDA Graph，并排查 `with gpu_sync_allowed()` 触发的 host-device 同步开销。 |

---

## 8. 适用范围与延伸

- **本文简化与未验证范围**：本机为 macOS CPU 环境，未实机拉起 vLLM GPU 推理进程与 `Triton` `_triton_mrope_forward` 核压测；文中 TRT-LLM H100 加速数据与 Inf-Streams-Eval／RVS-Ego 精度均引用原论文固定实验口径；StreamingVLM 与 ReKV 属于论文及专用流式架构，当前尚未内置于 `vllm` `42dfe1d2` 主干默认调度器中。
- **常见误区**：① 误以为开启 EVS 就能“处理任意长度的无限视频流”——实际上 EVS 只提供线性缩容，M-RoPE 跨度与剩余 KV 仍随视频时长线性增长；② 误以为所有视频模型在 vLLM 上都支持 `vidcom2`——当前主干仅 `Qwen3-VL` 注册了 `vidcom2`，其余支持剪枝的模型默认走 `evs`。
- **前序与后续问题**：前置参见 [14.01 多模态 VLM 推理异构流水与编码缓存](../01-vlm-inference-pipeline-and-epd/README.md)；下一节（`14.03`）将继续深入**多模态 VLM 分布式训练**：当视觉塔（ViT）与语言塔（LLM）并存且同一批内混合文本、多图与长视频时，如何解决 DP 负载失衡、异构 PP/TP 切分与多模态变长 Packing 的梯度同步问题。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
