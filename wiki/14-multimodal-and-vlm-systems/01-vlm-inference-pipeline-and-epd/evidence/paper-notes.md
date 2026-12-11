# 论文阅读与代码核对笔记

检索与整理时间：`2026-12-11T11:02:02+08:00`

---

## 论文一：Qwen2-VL（动态分辨率 ViT、Patch Merger 与 M-RoPE）

- **题名**：*Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*
- **作者**：Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai 等（Qwen Team, Alibaba Group）
- **版本与发布日期**：`arXiv:2409.12191v1 [cs.CV]`，提交于 `2024-09-18`
- **官方链接**：<https://arxiv.org/abs/2409.12191>
- **本地缓存说明**：HTML 全文与摘要页面、PDF 原文已缓存于 `.cache/upstream/papers/2409.12191.*`（依 arXiv 非独占分发协议，完整原文不直接镜像入 Git 仓库，本笔记保留核心公式、架构数值与源码核对结果）。

### 核心章节与关键事实

1. **视觉塔与语言塔体量不对称（§2 Table 1）**：
   - Qwen2-VL-2B / 7B / 72B 分别搭配 `1.5B` / `7.6B` / `72B` LLM，但三档模型**统一采用约 `675M` 参数的 ViT**，视觉计算量不随 LLM 规模线性放大（在 `2B` 中 ViT 占比高，在 `72B` 中 LLM 占主导）。
2. **Naive Dynamic Resolution 与 `2×2` Patch Merger（§2.1）**：
   - 去掉 ViT 绝对位置编码，改用 **2D-RoPE** 捕捉高度和宽度二维空间相对位置；
   - 推理阶段把不同分辨率图像的 patch 序列**打包（packed）**成单条变长序列，以控制 GPU 显存峰值；
   - ViT 输出端通过一个轻量 MLP（`PatchMerger`）把空间相邻的 **`2×2` 个 token 压缩为 `1` 个视觉 token**，两端再包裹 `<|vision_start|>` 与 `<|vision_end|>`；
   - 论文 §2.1 数值示例：一张 `224×224` 图像按 `patch_size = 14` 切分为 `16×16 = 256` 个 patch，经 `2×2` 合并后变成 `64` 个视觉 token，加上起止两个特殊 token 共 **`66` 个 token** 送入 LLM。
3. **M-RoPE（§2.1 Figure 3）**：
   - 将 RoPE 拆分为时间（$T$）、高度（$H$）、宽度（$W$）三个分量：文本三分量取相同 ID（退化为 1D-RoPE），图像 $T$ 恒定而 $(H, W)$ 随 patch 坐标递增，视频 $T$ 随帧递增；混合模态衔接时下一模态起始位置 ID 为上一模态最大位置 ID 加 `1`。

### 论文与 vLLM 实现对照

- vLLM (`479741e5`) `vllm/model_executor/models/qwen2_vl.py` 与 `qwen2_5_vl.py` 核对结果：
  - `Qwen2VisionPatchMerger` / `Qwen2_5_VisionPatchMerger` 直接对隐状态执行 `x.view(-1, context_dim * spatial_merge_size**2)`，为保证 `view` 直接合并的是**空间相邻 `2×2` 块**而非按行跨列拼接，vLLM 在 `rot_pos_emb` / `rotary_pos_emb_thw` 中显式把坐标重排为 `(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()`，预处理输出的 `pixel_values` 也按相同 `2×2` 宏块顺序排列；
  - `Qwen2_5_VisionTransformer` 在论文基础之上进一步引入窗口注意力（`cu_window_seqlens` + `window_index` 重排并在 `PatchMerger` 后通过 `reverse_indices` 恢复空间顺序），仅在 `fullatt_block_indexes` 层使用全图 `cu_seqlens`，避免高分辨率图像在 ViT 内部全层 $O(N^2)$ 爆炸。

---

## 论文二：EPD Disaggregation（Encoder-Prefill-Decode 三阶段分离）

- **题名**：*Efficiently Serving Large Multimodal Models Using EPD Disaggregation*
- **作者**：Gursimran Singh, Xinglu Wang, Ivan Hu, Timothy Yu, Linzi Xing, Wei Jiang, Zhefeng Wang, Xiaolong Bai, Yi Li, Ying Xiong, Yong Zhang, Zhenan Fan（Huawei Technologies Canada / Simon Fraser University / Huawei Cloud）
- **版本与发布日期**：`arXiv:2501.05460v1 [cs.DC]`，提交于 `2024-12-25`（发表于 ICML 2025 会议文集）
- **官方链接**：<https://arxiv.org/abs/2501.05460>
- **本地缓存说明**：HTML 全文与摘要页面已缓存于 `.cache/upstream/papers/2501.05460.*`（完整原文不直接镜像入 Git 仓库）。

### 核心公式与机制（§3.2–§3.3）

1. **三阶段解耦管线与两次迁移（§3.2 Eqs. 1–5）**：
   - Encoding：$v_t^e = E(i_m)$，仅加载 MME 权重与 MM Cache；
   - EP-migration：$v_t^p = \psi_{EP}(v_t^e)$，经高带宽链路（NVLink / IB / NVSwitch）异步推送或拉取嵌入到 Prefill 节点 MM Cache；
   - Prefill：$kv_1^p, o_1^p = P(v_t^p, i_p)$，节点只加载 LLM + MM Cache + KV Cache，不加载 MME；
   - PD-migration：$kv_1^d, o_1^d = \psi_{PD}(kv_1^p, o_1^p)$；
   - Decode：$kv_{t+1}^d, o_{t+1}^d = D(kv_t^d, o_t^d)$，节点只加载 LLM + KV Cache。
2. **异步传输与 Intra-Request Parallel（IRP，§3.3.1–§3.3.2）**：
   - 单次高分辨率多图请求的图像 patch 彼此独立，可拆给多个无通信开销的 DP 编码 Worker 并行处理（IRP 优于在 ViT 上做有通信开销的 TP），先算完的 patch 嵌入先异步迁移至 Prefill；
   - 论文 §3.3.3 Eq. (6) 将配比与批大小选择表述为 $\max_{(\mathbf{p},\mathbf{b},\mathbf{s})\in\mathcal{X}} f(\mathbf{p},\mathbf{b},\mathbf{s}) - \beta \cdot \text{cost}(\mathbf{p})$。
3. **实验环境与关键边界（§5 Tables 1–4、Figs. 4–6）**：
   - 硬件与软件基线：8× NVIDIA A100 82GB / A800 82GB、CUDA 12.2、FP16、FlashAttention-2、对比 `vLLM 0.6.1.post1`（eager 模式，`block_size=16`，`gpu_memory_utilization=0.5`）与扩展至 LMM 的 `DistServe`；
   - 测试模型：MiniCPM-V 2.6 (`400M` SigLIP + `7.6B` Qwen2)、InternVL2-8B (`300M` ViT + `7.7B` LLM)、InternVL2-26B (`6B` ViT + `20B` LLM)；
   - 典型实测趋势（§5.1–§5.4）：
     - E 阶段显存降低 `78.3%–96.2%`（配合不建 KV Cache 整体可达 `15×` 显存差），允许每请求最多图像数提高至 `4×–10×`（例如 InternVL2-26B `4032×3024` 从 `1` 张提升到 `10` 张，Table 2），最大编码 batch 提升至 `22×`（InternVL2-26B `787×444` 从 `1` 增至 `22`，Table 3），Prefill 可用 KV Cache 占比提升至 `2.2×`（InternVL2-26B `10` 张 4K 图从 `36%` 提至 `80%`，Table 4）；
     - 启用 IRP 后 TTFT 最高降低 `71.9%`（MiniCPM-V 2.6）、`32.8%`（InternVL2-8B）、`44.9%`（InternVL2-26B）；而仅做 EPD 不开 IRP 时 TTFT 仅降低 `1.0%–9.8%`，说明多图并发编码与阶段隔离同等重要；
     - 限制与边界：对 `InternVL2-8B` 这类“小 ViT + 较少上下文窗口”模型，单请求最多 `19` 张图的上限受限于 **LLM 最大上下文长度（OOCL）**而非显存，EPD 不能突破 context length 上限（Table 2 & Table 4）。

### 论文与 vLLM V1 上游实现差异

- 论文原型基于 `vLLM 0.6.1.post1`（v0）与 Ray actor；
- 当前 vLLM `main` (`479741e5`) 在 v1 架构中已经把核心原语产品化为：
  1. **`MultiModalBudget` + `EncoderCacheManager`**：在单实例内部先通过 `encoder_compute_budget` 与 `encoder_cache_size` 把编码突发与 Chunked Prefill 隔离，避免一张大图阻塞整步调度；
  2. **`ECConnectorBase` + `MMEncoderModelRunner`**：通过 `--mm-encoder-only`、`--ec-transfer-config`（`ECExampleConnector` / `ECMooncakeConnector` / `ECCPUConnector`）与 `--ec-events-config` 实现 E→P/PD 解耦，支持 ZMQ + Mooncake TransferEngine（RDMA/TCP）推送；
  3. **当前工程限制**：vLLM `ECMooncakeConnector` 文档明确要求 Producer 保持 `TP=1, PP=1, DP=1`（多 E 实例由 Proxy 路由分担，而非单个 Producer 内部再切 TP），且需显式关闭 Producer 前缀缓存与开启 `--enforce-eager`（部分模型支持 encoder CUDA graph 但需独立捕获）。
