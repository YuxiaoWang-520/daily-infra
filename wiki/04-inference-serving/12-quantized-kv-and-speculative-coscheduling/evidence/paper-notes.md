# 论文阅读笔记（04.12）

检索时间：`2026-12-24T11:03:00+08:00`。原始 HTML 与文本缓存保存在工作区 `.cache/upstream/papers/`（由于原始 HTML 体积超过 1.1 MB 且遵循本地精简归档原则，正文仅归档逐篇精读笔记与精确章节／公式／实验数据定位）。

---

## 1. *MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding*

- **arXiv**：[`arXiv:2408.11049v1`](https://arxiv.org/abs/2408.11049)（2024-08-20）
- **作者**：Jian Chen, Vashisth Tiwari, Ranajoy Sadhukhan, Zhuoming Chen, Jinyuan Shi, Ian En-Hsu Yen, Beidi Chen
- **阅读章节**：§3.1–§3.3（理论加速公式与拐点 $S_{\text{inflection}}$）、§4（StreamingLLM 稀疏草稿 KV 设计）、§5.1–§5.3（`8×A100` 实验结果）
- **核心公式与符号**：
  - Eq. (1)：期望生成长度 $\Omega(\gamma, \alpha) = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$。
  - Eq. (2)–(3)：平均每 token 延迟比 $\frac{T_{\text{Avg}}^{\text{SD}}}{T_T} = \frac{1}{\Omega(\gamma, \alpha)}\left(\frac{\gamma \cdot T_D}{T_T} + \frac{T_V(\gamma)}{T_T}\right)$。
- **关键工程洞察**：
  1. 传统认知（仅考虑权重主导的短序列）认为大 batch 下 $T_V(\gamma)/T_T \gg 1$ 会杀死投机解码；但当序列长度 $S \ge S_{\text{inflection}}$ 时，Target Decode 耗时由 $O(B\cdot S)$ 的 **KV Cache 读取量**主导，使系统在 $B=32\sim 256$ 时仍保持 memory-bound，$T_V(\gamma)/T_T$ 逼近 $1$。
  2. 独立草稿模型（如 `LLaMA-3.1-8B` 配 70B 目标，或 2B 配 70B）若保留完整 KV，其 KV 体积可达目标模型的 **38%-140%**（§3.2 Fig. 3），反而放大 $T_D$；引入固定预算 256 / 512 的 **StreamingLLM 稀疏草稿 KV** 后，$T_D/T_T \to 0$，在 `LLaMA-2-7B-32K`（TinyLLaMA-1.1B 草稿）与 `LLaMA-3.1-8B` 上实现至高 **2×** 与 **1.84×** 端到端加速（$B=32\text{–}256$）。
  3. GQA 模型（`LLaMA-3.1-8B`）因为 KV 头更少，其 $S_{\text{inflection}}$ 高于 MHA 模型（`LLaMA-2-7B`）；同理，对目标模型开启 FP8／FP4 KV 量化也会降低每 token KV 字节，从而把 $S_{\text{inflection}}$ 推向更长上下文。
- **与生产引擎的差异**：论文使用静态均匀批量与 StreamingLLM 固定窗口草稿，未涵盖多分支 Tree Attention 与在线 Continuous Batching 下的混合序列异构请求；生产引擎（vLLM/SGLang）则需在单步中同时面对长短请求混批，故依赖 `num_speculative_tokens_per_batch_size` 或 `AdaptiveVerificationManager` 动态建模 `dense_ms + kv_ms * num_kv_tokens`。

---

## 2. *QSpec: Speculative Decoding with Complementary Quantization Schemes*

- **arXiv**：[`arXiv:2410.11305v2`](https://arxiv.org/abs/2410.11305)（v2: 2025-02-01）
- **作者**：Juntao Zhao, Wenhao Lu, Sheng Wang, Lingpeng Kong, Chuan Wu
- **阅读章节**：§2.1–§2.2（多步推理退化与 top-1 预测高相似性）、§3.1–§3.2（互补量化草稿/校验与 KV 覆写）、§4.1–§4.3（4×L20 精度与吞吐实测）
- **核心发现与机制**：
  1. **短基准掩盖激活量化退化（§2.1 Table 1）**：在 `Llama-3-8B-Instruct` 上，Atom W4A4 相比 W16A16 在 WikiText-2 PPL 仅 +0.85%、PIQA 仅 -3.81%，但在多步推理 GSM8K 暴跌 **-31.39%**、MBPP 暴跌 **-27.38%**（Table 3 QuaRot W4A4 在 MATH 相比 W4A16 更是跌 **-51.11%**）。
  2. **互补投机与零额外权重/KV 内存（§3.1 Fig. 1）**：W4A4 与 W4A16 共享同一份 4-bit 权重，用高速但低精度的 **W4A4** 执行路径草稿 $\gamma$ 个 token，再用高精度 **W4A16** 并行校验并**用高精度 KV 覆写（KV Cache Overwriting）**被接受位置。相比 W4A16 基线无需额外草稿权重与独立草稿 KV，在 4×L20 上维持 W4A16 等价精度并获得至高 **1.64×** 加速（相比独立草稿 SD 获至高 **1.55×** 批处理加速）。
  3. **树状成本分析 Eq. (2)–(3)**：$v \sim C(k)/H(k)$，在大批量下利用 W4A4 低比特算力斜率更缓的优势降低 $\Delta C(k)$。
- **与生产引擎的差异**：QSpec 要求底层算子支持同一份 W4 权重在 A4 与 A16 内核间低代价切换及 KV 覆写；当前 vLLM/SGLang 主干未实现全模型层内 W4A4/W4A16 动态切换，而是采用更轻量的**局部精度解耦**——例如 `draft_lm_head_quantization="fp8"|"nvfp4"`（仅对词汇表大线性头做低比特量化，目标侧保持高精度头无损校验）与 `SpeculativeConfig.kv_cache_dtype` 独立配置。

---

## 3. *Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design*

- **arXiv**：[`arXiv:2505.22179v1`](https://arxiv.org/abs/2505.22179)（2025-05-28）
- **作者**：Yudi Zhang, Weilin Zhao, Xu Han, Tiejun Zhao, Wang Xu, Hailong Cao, Conghui Zhu
- **阅读章节**：§2.1–§2.2（公式 (1) 与量化基准）、§3.1–§3.3（EAGLE-2 与 W4A16/W4A8 兼容冲突实验）、§4.1–§4.4（HierSpec 分层框架与 EAGLE-3 整合）
- **核心发现与机制**：
  1. **核心冲突现象（§3.2–§3.3）**：在 `Llama-3-8B` / `70B` 上把 EAGLE-2（$d=6, n=60/48$）直接叠到 W4A16（Marlin）或 W4A8 上，额外加速比大幅缩水（RTX 3090 上 W4A16 8B 甚至出现冲突；A100 8B $n=60$ 时 $T_V(n)/T_T$ 从 FP16/W8A8 的 `< 1.2` 飙升到 W4A16 的 **1.8**）。
  2. **双因拆解**：① 量化几乎不伤平均接受长度 $\tau$（Fig. 2a/3a）；② 4-bit 权重量化缩短了单 token 基准耗时 $T_T$，同时把 $T_D/T_T$ 抬高，且把树状校验的额外计算暴露为 $T_V(n)/T_T$ 飙升（反直觉：在 W4A16 上把树砍半、步数从 6 减到 3 反而**提升**加速比，Fig. 4）！
  3. **HierSpec 分层解耦（§4.1 & §4.3 Table 2）**：在 EAGLE-2 草稿头与 W4A16 70B 目标模型之间加入一个**小尺寸中间模型**（W4A16 8B），由中间模型承担计算密集的树校验并把树转为**顺序链草稿**，再交由 70B W4A16 目标模型做访存友好型顺序校验。在 A100 SpecBench 上把 70B W4A16 从 AR 的 35.28 tok/s 提到 **98.19 tok/s（2.78×）**，超越直接 EAGLE-2（74.93 tok/s，2.12×）达 **1.31×**。
- **与生产引擎的差异**：HierSpec 专为低并发（B = 1）下的 W4A16 大模型树校验设计，且需多维护一个中间模型的权重与 prefill 开销（Table 3 指出 70B 场景 draft prefill 达 76.4 ms 需长解码摊销）；而在线大 batch 服务更倾向直接随并发 $B$ 收缩树宽（甚至降到 `topk=1` 或 $K=0$）来消除 $T_V(n)/T_T$ 膨胀。
