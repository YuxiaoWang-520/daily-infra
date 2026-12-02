# 论文阅读笔记（04.08 Prefill 与 Decode 分离部署）

检索与核验时间：`2026-12-02T15:57:43+08:00`（`Asia/Shanghai`）。

本文件归档支撑本节核心论断的三篇代表性一手论文阅读笔记。受版权与再分发限制，本目录不保存论文原始 PDF 全文，仅保存基于原始论文摘要、章节定位与公式／机制核对整理的笔记及可定位公开链接。

---

## 1. DistServe（OSDI 2024）

- **题名**：*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*
- **作者**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang（北京大学、UC San Diego、StepFun）
- **发表会议与日期**：18th USENIX Symposium on Operating Systems Design and Implementation（OSDI ’24），2024 年 7 月 10—12 日，pp. 193–210
- **标识符与官方链接**：
  - arXiv：`https://arxiv.org/abs/2401.09670`（初版提交 2024 年 1 月）
  - USENIX 官方页面：`https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin`
- **核对章节与核心论断**：
  1. **核心指标 Goodput 定义（Section 1–2）**：将线上服务能力定义为在同时满足 **TTFT（首字延迟）** 与 **TPOT（平均逐字生成延迟）** 双 SLO 达标率（例如 > 90% 请求达标）的前提下，单位 GPU 可承载的最大请求速率（req/s/GPU）。纯吞吐或单指标达标会掩盖长尾抖动。
  2. **混布的两大根本矛盾（Section 2–3）**：
     - **阶段干扰（Prefill-Decoding Interference）**：算力受限的 Prefill 与显存带宽受限的 Decode 共享同一 GPU 批次时，大计算量 Prefill 会拉高同批 Decode 的 TPOT；即便引入 Chunked Prefill，也只能在 TTFT 延迟增长与 TPOT 抖动之间折中，无法彻底解耦。
     - **并行与资源耦合（Resource & Parallelism Coupling）**：Prefill 与 Decode 在同机混布下被迫共享同一套张量并行（TP）／流水线并行（PP）配置与批大小策略；而 Prefill 在单请求已占满算力时增加 TP 会引入额外 AllReduce 通信，Decode 则更需要更大总 HBM 带宽与更大有效批次。
  3. **独立并行建模与放置算法（Section 4–5）**：
     - Section 4 分别分析 intra-op（TP）与 inter-op（PP）对 Prefill 队列（如 $M/D/1$ 近似）与 Decode 批处理延迟的影响，为 P 实例与 D 实例独立选择并行度（允许 $TP_P \ne TP_D$ 或 $PP_P \ne PP_D$）。
     - Section 5 区分**高节点亲和／高跨机带宽集群**（如 InfiniBand，允许 P／D 跨机灵活放置）与**低跨机带宽集群**（将 P／D 紧耦合放置在同一节点内以走 NVLink，例如 A100 节点内 NVLink 带宽使 KV 传输开销远低于低速跨机网卡）。
  4. **论文报告收益边界**：在其评测的模型与负载下，相对当时混布系统实现了 **4.4×—7.4×** 更高的 Goodput 或 **10×—12.6×** 更紧的 SLO 约束（90% 达标率）。
- **与当前 vLLM V1 NIXL 实现的对应与差异**：
  - 对应：vLLM V1 通过 `KVConnectorBase_V1` 与 `NixlConnector` 支持独立的 P／D 实例部署，并在 `nixl/tp_mapping.py` 中显式支持异构 $TP_P \ne TP_D$ 的 KV 头切片映射。
  - 差异：DistServe 论文内置自动并行与放置搜索器；而 vLLM 引擎本身只负责数据面传输与租约管理，集群级 P:D 配比、动态扩缩容与请求路由由外部代理／路由层承担。

---

## 2. Splitwise（ISCA 2024）

- **题名**：*Splitwise: Efficient Generative LLM Inference Using Phase Splitting*
- **作者**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini（University of Washington、Microsoft）
- **发表会议与日期**：51st Annual International Symposium on Computer Architecture（ISCA 2024），2024 年 6 月
- **标识符与官方链接**：
  - arXiv：`https://arxiv.org/abs/2311.18677`（初版提交 2023 年 11 月）
  - IEEE DOI：`10.1109/ISCA59077.2024.00019`
- **核对章节与核心论断**：
  1. **异构硬件匹配（Section 2–4）**：Prefill 受限于矩阵算力（Tensor Core FLOPS），适合高算力 GPU（如 H100）；Decode 受限于 HBM 带宽与显存容量，在成本／功耗约束下可以搭配更注重每美元显存带宽与容量的机器池（如 A100 或不同规格实例），按相（Prompt 池、Token 池、Mixed 缓冲池）动态调配。
  2. **逐层流水 KV 传输与零拷贝单边 RDMA（Section 4–5）**：
     - 不等待整条 Prompt 的全部 Transformer 层算完再发 KV，而是每完成一层注意力计算后，立即通过 **MSCCL++** 的零拷贝单边 RDMA `put` 将该层 KV 异步推送至目标 Token 机，并通过信号量（semaphore）通知完成，使网络传输与后续层的 Prefill 计算重叠。
     - **小 Prompt 退化策略**：对于很短的 Prompt（论文在 H100 配置下给出约 512 tokens 以下阈值），逐层细粒度同步与启动开销会超过重叠带来的收益，因此回退到整请求串行传输（serialized transfer）；对于较长 Prompt 启用逐层流水后，在 400 Gbps InfiniBand H100 集群上暴露的 KV 交接延迟可压低至毫秒级（论文报道约 5 ms、占端到端延迟约 0.8%）。
  3. **论文报告收益边界**：在论文的云端集群成本与功耗模型下，Splitwise 集群相对传统混布方案实现了 **1.4× 吞吐且成本低 20%**，或在同成本同功耗预算下达到最高 **2.35× 吞吐**。
- **与当前 vLLM V1 实现的对应与差异**：
  - 对应：vLLM V1 的 `KVConnectorBase_V1` 在接口层明确预留了逐层钩子 `wait_for_layer_load()` 与 `save_kv_layer()`（由 `kv_transfer_utils.py` 中 `@maybe_transfer_kv_layer` 装饰器在每层 Attention 前后调用），同时提示 `requires_piecewise_for_cudagraph()`（因为逐层 Python 回调不能直接捕获进整图 CUDA Graph）。
  - 差异：在 vLLM 核验 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b` 中，主流 P2P RDMA 连接器 `NixlPullConnector` 与 `NixlPushConnector` 将 `save_kv_layer()` 和 `wait_for_layer_load()` 实现为空操作（`pass`），采用整请求异步 RDMA 读／写；逐层流水接口主要由 `LMCacheConnectorV1` 等分层缓存／卸载连接器实际调用。

---

## 3. Mooncake（USENIX FAST 2025）

- **题名**：
  - FAST 2025 正式版：*Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot*
  - arXiv 预印本初版：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- **作者**：Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu（月之暗面 Moonshot AI、清华大学）
- **发表会议与日期**：23rd USENIX Conference on File and Storage Technologies（FAST ’25），2025 年 2 月 25—27 日，获 **Erik Riedel Best Paper Award**
- **标识符与官方链接**：
  - arXiv：`https://arxiv.org/abs/2407.00079`（初版提交 2024 年 6 月／7 月）
  - USENIX 官方页面：`https://www.usenix.org/conference/fast25/presentation/qin`
- **核对章节与核心论断**：
  1. **以 KVCache 为中心的解耦架构（Section 2–3）**：面对长上下文对话（Kimi 生产负载），不仅分离 Prefill 与 Decode 集群，还将跨节点的 CPU DRAM、SSD 与 GPU HBM 统一组织为分布式 KVCache 池，用全局调度器 **Conductor** 同时权衡“前缀缓存命中收益”与“目标节点实时负载”，避免盲目为了前缀命中把请求压垮到单台热点机器。
  2. **Transfer Engine 与 Chunked Pipeline Parallelism（CPP）（Section 3）**：
     - **Transfer Engine（TE）** 抽象异构存储介质与 RDMA／GPUDirect 零拷贝传输路径，负责跨 P／D 集群与外置 KVCache 池的高吞吐数据搬运。
     - **Chunked Pipeline Parallelism（CPP）** 针对超长上下文 Prefill，将单条长 Prompt 切分并跨多节点流水执行，同时流水化重叠 KVCache 传输以压低长 Prompt 的 TTFT。
  3. **反相振荡与基于预测的提前拒绝（Prediction-based Early Rejection，Section 3–4）**：
     - 生产中 P 集群与 D 集群会出现**反相负载振荡**：大批重型 Prefill 几乎同时完成后瞬间涌入 D 集群，导致 D 排队雪崩与 TBT／ITL 违约。
     - 仅靠当前瞬时队列长度做准入控制会滞后一个 Prefill 周期；Mooncake 的 Conductor 基于在途 Prefill 完成轨迹预测即将到来的 D 负载峰值，对注定违约的请求执行**提前拒绝（Early Rejection）**，避免白白消耗宝贵的 Prefill 算力后再在 D 侧超时丢弃。
  4. **论文报告收益边界**：在论文的长上下文仿真场景下实现最高 **525%** 的有效吞吐提升；在 Kimi 真实线上负载下多承载 **75%** 的请求量。
- **与当前 vLLM V1 实现的对应与差异**：
  - 对应：vLLM V1 已原生集成 `MooncakeConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`）与 `MooncakeStoreConnector`（`mooncake_store/`），复用 Transfer Engine 与选租（`selective_lease.py`）机制实现 P→D 推送与分布式 KV 缓存共享。
  - 差异：与 NIXL 的默认 D-pull（RDMA READ）不同，vLLM 中的 `MooncakeConnector` 采用 P-push（`batch_transfer_sync_write`），且全局过载预测与提前拒绝位于集群调度器（Conductor／Router）而非单个 vLLM Worker 内部。
