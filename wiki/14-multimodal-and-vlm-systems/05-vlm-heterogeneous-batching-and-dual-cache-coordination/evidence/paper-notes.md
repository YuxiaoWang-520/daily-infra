# 论文阅读笔记（`14.05`）

检索与核对时间：`2026-12-29T11:01:00+08:00`

## 1. HydraInfer: Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving

- **arXiv ID**：`arXiv:2505.12658v1 [cs.DC]`（2025-05-19）
- **作者**：Xianzhe Dong 等（USTC / Beihang / JD.com）
- **链接**：<https://arxiv.org/abs/2505.12658>
- **本地缓存**：`.cache/upstream/papers/2505.12658.html`、`.cache/upstream/papers/2505.12658.txt`（License: CC BY-NC-ND 4.0，仅保留阅读笔记，不直接再分发原文）
- **核对章节与核心论断**：
  - **§3.1 Table 2 & Fig. 5**：将每阶段算子抽象为 $T = \max(T_{\text{comp}}, T_{\text{mem}})$，给出 Encode（$T$ 为视觉 token 数）、Prefill（$S$ 为总上下文长度）、Decode（每步 `1` token 读 $S$ 长度 KV）的 FLOPs 与访存表达式。Decode 几乎恒受内存带宽约束；Encode 在中小 batch 下介于访存受限与算力受限之间，适合独立流并行或小批合并。
  - **§3.2 Fig. 6（单卡 H800 + LLaVA-1.5-7B，336×336 图=576 tokens，prompt=1024）**：Encode 吞吐约在 **batch = 6** 时饱和；Prefill 在 **batch = 1** 即饱和；Decode 随 batch 近似线性增长直到 **batch ≈ 512** 才饱和。直接证明三阶段不能共用同一批大小上限。
  - **§3.2 Fig. 7 & §4.2 Algorithm 1（Stage-Level Batching）**：纯文本 Sarathi-Serve 依赖 token 数估计步长，在图文请求触发整图 ViT 编码脉冲时仍造成 **Generation Stall**，拉高正在 Decode 请求的 TPOT。Algorithm 1 先由 `TPOT_max` 离线二分搜索标定两项上限 $\tau_t$（token 预算）与 $\tau_e$（图像编码预算）；每步依次装入：① 所有 running Decode；② running Chunked Prefill 及 waiting 文本 Prefill 直到 $\tau_t$；③ **仅当本步 `has_prefill == False` 时**才按 $\tau_e$ 调度 Encode，优先清完在途 Prefill 压低 TTFT，同时把每步时延锁死在 `TPOT_max` 以下。
  - **§3.3 & §4.3–4.4（Hybrid EPD & Paged Image Cache）**：统一抽象 `E+P+D`、`EP+D`、`ED+P` 三种拆分形态；采用 Pull-based Migrate Scheduler（防接收端 KV/Image Cache 溢出）与页式单层 Image Token Cache（`CUDA IPC` 同机 / `NCCL` 跨机）；在 8×H800 上满足 P90 SLO 时相较基线 vLLM 实现最高 `1.5×–4×` 吞吐提升（MME / POPE / TextCaps / TextVQA / VizWiz）。
- **与生产工程实现的差异**：HydraInfer 采用论文原型中的单层页式 `Image Cache` + `Migrate Scheduler`；而当前生产 `vLLM`（`435d0b6e`）将其拆分为调度器 `EncoderCacheManager`（按 `mm_hash` 与嵌入行数记账）+ `ECConnectorBase`（如 `ECCPUConnector` 的 NIXL/MoRI-IO 拉取或 `ECMooncakeConnector` 的 RDMA 推送）+ `ECTieringManager` 二级存储，未采用全量页式单层统一管理。

## 2. ElasticMM: Efficient Multimodal LLMs Serving with Elastic Multimodal Parallelism

- **arXiv ID**：`arXiv:2507.10069v1 [cs.DC]`（2025-07-14）
- **作者**：Zedong Liu、Shenggan Cheng、Guangming Tan、Yang You、Dingwen Tao 等（UESTC / NUS / ICT-CAS）
- **链接**：<https://arxiv.org/abs/2507.10069>
- **本地缓存**：`.cache/upstream/papers/2507.10069.html`、`.cache/upstream/papers/2507.10069.txt`（arXiv perpetual non-exclusive license，保留阅读笔记）
- **核对章节与核心论断**：
  - **§2.3 Fig. 2**：生产 Trace 显示纯文本流量相对平稳，而多模态图片请求具有显著突发脉冲（bursty spikes），静态固定切分要么在日常闲置、要么在脉冲期 TTFT 暴涨。
  - **§3.1 Eq. (1)（Modality-Aware Load Balancing）**：定义模态组 $i$ 的突发容忍度 $bt(i) = N_i^{\text{peak}} / N_i^{\text{avg}}$，主动分配采用贪心策略持续把空闲弹性实例分配给当前 $bt(i)$ 最小的模态组，最大化跨组最小突发容忍度。
  - **§3.2 Eqs. (2)–(3)（Gain-Cost Elastic Preemption）**：以 DP 为主导扩缩单位（避免 TP 重配权重开销），按每请求输入/输出长度归一化收益 $\text{Gain}$ 与 KV 迁移加权代价 $\text{Cost} = \sum [M(e_{\max}) + w \cdot L(\cdot)]$ 决定何时从 Decode 抢占空闲槽位最大的实例 $e_{\max}$ 补给 Prefill，或在 Decode 受 FFN 瓶颈挤压时反向抢占 Prefill 实例。
  - **§3.3（Unified Multimodal Prefix Cache & Non-blocking Encoding）**：拆成两级 LRU 缓存池（Pool 1 存媒体内容哈希对应的视觉嵌入，Pool 2 用 Prefix Tree 存图文混合序列的 KV 前缀），与非阻塞异步编码协同；在 8×A800 80GB NVLink（400 GB/s）上对比 `vLLM v0.6.6` 与静态分离基线 `vLLM-Decouple`，在 ShareGPT-4o 与 VisualWebInstruct 上实现最高 `4.2×` TTFT 下降与 `3.2×–4.5×` SLO 有效吞吐提升（单机 8 卡，作者显式注明多机跨节点留作未来工作）。

## 3. EPDServe: Efficiently Serving Large Multimodal Models Using EPD Disaggregation

- **arXiv ID**：`arXiv:2501.05460v1 [cs.DC]`（2024-12-25，ICML 2025）
- **作者**：Gursimran Singh 等（Huawei / SFU）
- **本地缓存**：`.cache/upstream/papers/2501.05460.txt`（已在 [14.01 笔记](../../01-vlm-inference-pipeline-and-epd/evidence/paper-notes.md) 详尽核对）
- **本节复用要点**：§3.2 Eqs. (1)–(5) 定义 `E`、$\psi_{EP}$、`P`、$\psi_{PD}$、`D` 五步状态流；§3.3.2 定义无通信 Intra-Request Parallelism（IRP）；§3.3.3 Eq. (6) 以 $\max_{(\mathbf{p},\mathbf{b},\mathbf{s})} f(\mathbf{p},\mathbf{b},\mathbf{s}) - \beta\,\text{cost}(\mathbf{p})$ 做黑盒 Goodput（90% SLO 达成率）寻优；§5.3 Table 4 给出 `InternVL2-26B` 10 张 4K 图下 EPD 将 Prefill 可用 KV 容量占比从 `36%` 提升至 `80%`（`2.2×`）。
