# 论文与一手技术资料阅读笔记

检索与整理时间：`2026-12-02T16:53:00+08:00`。本笔记记录第 `10.03` 节（训练到 Rollout 的分片权重同步与重分片）核验的一手论文、官方文档及与当前 `verl` 源码（`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`）的对应差异。

---

## 1. HybridFlow（veRL）：3D-HybridEngine 与零冗余重分片

- **题名**：*HybridFlow: A Flexible and Efficient RLHF Framework*
- **作者**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu
- **发表**：EuroSys 2025（Proceedings of the Twentieth European Conference on Computer Systems）；预印本 `arXiv:2409.19256`（2024-09）
- **标识**：ACM DOI `10.1145/3689031.3696075`；arXiv DOI `10.48550/ARXIV.2409.19256`；URL `https://arxiv.org/abs/2409.19256`
- **访问日期**：`2026-12-02`
- **核验范围**：Section 5（3D-HybridEngine）与 Figure 8（Actor 训练与生成阶段的模型权重重分片）。因 ACM 版权条款限制，本目录不重新分发论文 PDF 原文，仅归档阅读笔记与公开标识。

### 核心机制与符号

1. **并行度失配的根源**：
   - Actor 训练阶段通常需要较大的模型并行与参数分片（例如 3D 并行 $(TP_{\text{train}}, PP_{\text{train}}, DP_{\text{train}})$，或 FSDP 参数分片），以容纳 FP32 主权重、梯度、优化器状态和反向激活值。
   - Actor 生成（Rollout）阶段只需前向推理且对批量吞吐与 Decode 延迟敏感，通常倾向更小的 $TP_{\text{rollout}}$（且 $PP_{\text{rollout}} = 1$）与更多的独立数据并行副本 $DP_{\text{rollout}}$（记为 $R$）。
2. **微数据并行组（micro-DP group）与局部 AllGather**：
   - 在共置（Colocated）部署下，3D-HybridEngine 保持训练并行拓扑与生成并行拓扑之间的层级对齐：当训练阶段为 $(TP_{\text{train}}, PP_{\text{train}}, DP_{\text{train}})$ 而生成阶段采用 $(TP_{\text{rollout}}, PP_{\text{rollout}} = 1)$ 时，生成阶段将原先用于训练的一组 GPU 划分为若干独立的生成副本，每个生成副本在本地的 **micro-DP 通信组** 内执行 AllGather 汇聚所需层与张量分片，而非跨全集群做全局参数聚合或经由主机内存／磁盘落盘。
   - 论文强调的 **zero memory redundancy（零内存冗余）** 指：在训练与生成切换期间，不额外保存两份完整模型权重副本，而是原地重分片并立即释放临时汇聚缓冲，从而在同等 GPU 上腾出尽可能多的 HBM 给 KV Cache。

### 论文设计与当前 `verl`（`0.10.0.dev`, SHA `60340a1e`）源码的演进差异

- **论文时期（EuroSys 2025）**：核心围绕共置（Colocated）模式下的 3D-HybridEngine 展开，重点解决训练与推理在同一批 GPU 上切换时的显存复用与 micro-DP 局部 AllGather。
- **当前 `verl` 默认分支（`60340a1e`）**：为同时支撑共置同步（On-policy）与分离异步（Disaggregated / Off-policy / Elastic Rollout），`verl` 将权重同步抽象为统一的 `CheckpointEngine` 层（`verl/checkpoint_engine/base.py`），并衍生出多条路径：
  1. `naive`（`ColocatedCheckpointEngine`）+ `BucketedWeightSender`／`BucketedWeightReceiver`（`verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py`）：同机通过 CUDA IPC（或 NPU 共享内存）分桶流式写入 vLLM 进程，避免全量参数同时驻留双份显存。
  2. `nccl`（`NCCLCheckpointEngine`）：面向分离集群，用双缓冲（`send_buf` + `recv_buf`，占 `2 × bucket_size` HBM）和 ZeroMQ PUB／SUB 元数据通道，将训练侧流式汇聚的权重桶通过 NCCL Broadcast 广播给所有 Rollout 节点；并支持 `multi_sender=True` 让 Actor Rank 0 同节点 NVLink 邻居作为中继（Relay），以扩大跨节点 NIC 扇出带宽。
  3. `sharded_nixl`（`ShardedNixlCheckpointEngine` + `sharded_nixl_layout.py` + `rank_local_bake.py`）：进一步消除训练侧全量 AllGather——每个训练 Rank 直接导出本地 FSDP／Megatron 分片，通过 NIXL RDMA WRITE 写入 Rollout 预先注册的接收桶，并结合 `rank_local_bake` 干跑发现每个 vLLM TP Rank 真正保留的切片盒（box），只发送该 Rank 需要的 TP 切片。

---

## 2. PyTorch FSDP2 `DTensor.full_tensor()` 与流式反分片

- **官方来源**：PyTorch Documentation — `torch.distributed.tensor.DTensor.full_tensor`（`https://pytorch.org/docs/stable/distributed.tensor.html`）与 PyTorch FSDP2 Tutorial（`https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html`）
- **访问日期**：`2026-12-02`
- **关键机制**：
  - FSDP2（`fully_shard`）将每个参数表示为 `DeviceMesh` 上的 `DTensor`（常见为 `Shard(0)`）。调用 `model.state_dict()` 仅收集轻量级 `DTensor` 引用，不触发通信。
  - 对单个参数调用 `param.full_tensor()` 时，PyTorch 仅对该参数在其 `DeviceMesh` 对应维度上执行一次 AllGather，返回完整的非分片 `torch.Tensor`。
  - 在 `verl/workers/engine/fsdp/transformer_impl.py:1010-1017` 中，`_get_per_tensor_param` 使用 Python 生成器逐个张量执行 `param.to(device, non_blocking=True).full_tensor()`，使瞬时反分片显存被限制在**单张量／单桶**而非整个 70B 模型。
  - 若走 `sharded_nixl` 路径，则调用 `get_per_tensor_param_shard()`（`transformer_impl.py:874-906`），直接使用 `p.to_local()` 导出本地分片与 `ShardSpec`，彻底跳过训练侧 AllGather。

---

## 3. Megatron-Core `linear_qkv` 交错布局与 vLLM `packed_modules_mapping`

- **官方来源**：
  - NVIDIA Megatron-Core（GQA `linear_qkv` 权重布局文档与实现，`num_query_groups` 交错排布）
  - vLLM Model Executor（`vllm/model_executor/models/llama.py` 中 `packed_modules_mapping` 与 `load_weights`）
  - `verl/workers/rollout/vllm_rollout/utils.py`、`weight_update_utils.py` 与 `rank_local_bake.py`（commit `60340a1e`）
- **访问日期**：`2026-12-02`
- **关键机制**：
  1. **三套命名与融合差异**：
     - **Hugging Face 标准格式**：注意力层拆分为独立的 `q_proj.weight`（形状 $[N_q d_h, H]$）、`k_proj.weight`（$[N_{kv} d_h, H]$）、`v_proj.weight`（$[N_{kv} d_h, H]$）；MLP 拆分为 `gate_proj.weight` 与 `up_proj.weight`。
     - **Megatron-Core 训练格式**：为了单次 GEMM 并在 GQA 下方便沿 `num_query_groups` 做 TP 切分，将 QKV 融合为单个 `linear_qkv.weight`，且行维度按 KV 组**交错排布**：每个组内部依次存放 $g = N_q / N_{kv}$ 个 Q 头、1 个 K 头、1 个 V 头，即逻辑视图为 $[N_{kv}, (g + 2), d_h, H]$。若直接把 Megatron 扁平行切片喂给 vLLM，会出现静默的数学错位！必须先重塑、反交错拆回 HF 语义（或在对应映射器中重排），再交给推理引擎。
     - **vLLM 推理格式**：将独立 HF 张量重新打包为连续分块（non-interleaved）的融合模块 `qkv_proj`（在每个 TP Rank 内按 `[local_Q | local_K | local_V]` 顺序拼接）和 `gate_up_proj`（`[local_gate | local_up]`），由 `packed_modules_mapping` 声明映射关系，并在 `model.load_weights` 中调用对应层的 `weight_loader` 原地切片拷贝到已分配好的参数显存地址（从而兼容 CUDA Graph 捕获的固定指针）。
  2. **在线重载（Direct Reload）边界细节（`verl` 实证）**：
     - 跨多桶调用 `model.load_weights` 时，需用 vLLM 的 `start_reload(model)` 与 `finish_reload(model)` 包裹，确保非幂等的量化／排布后处理 `process_weights_after_loading` 仅在最后一个桶到达后执行一次（`vllm_rollout/utils.py:372-375, 468-472`）。
     - 共享词表权重（Tied Embedding，如 `lm_head.weight` 与 `model.embed_tokens.weight` 共享底层存储）在分桶发送时可能拆散在不同桶中，必须用 `drop_tied_alias_updates` 剔除别名，否则 vLLM 会因当桶缺少主名而报错（`weight_update_utils.py:148-177`）。

---

## 4. NVIDIA NCCL `ncclBroadcast` 算法复杂度与协议特征

- **官方来源**：NVIDIA NCCL Documentation（Collective Operations — `ncclBroadcast`，Double Binary Trees & Ring Algorithms，Simple / LL / LL128 Protocols，`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html`）
- **访问日期**：`2026-12-02`
- **关键机制**：
  - 对于总字节数为 $M$、参与 Rank 数为 $P$（例如 1 个源 Rank + $R$ 个 Rollout 接收 Rank，共 $P = R + 1$）的 `ncclBroadcast`：
    - **Ring 算法**：大消息下带宽最优，渐近时间趋近 $M / B$，但流水线启动与尾延迟随 Rank 数线性增长 $O(P) \cdot \alpha$。
    - **Tree／Double Binary Tree 算法**：将广播路径深度压缩到 $O(\log_2 P)$ 跳，在大规模接收端（大量 Rollout 副本）或中等分桶尺寸下大幅降低延迟项，同时双二叉树互补地利用了非叶节点的收发带宽。
  - **分桶尺寸的经典权衡**：若 `bucket_size` 过小（例如 16–64 MiB），总桶数 $N_b = \lceil M / S_{\text{bucket}} \rceil$ 暴增，每次广播的 ZeroMQ 元数据同步、CUDA Stream 同步与 NCCL 启动／树跳固定开销累积为显著瓶颈；若 `bucket_size` 过大（例如全模型 140 GiB），则双缓冲瞬时显存 $2 \cdot S_{\text{bucket}}$ 直接触发 OOM，且流水线填充（pipeline fill）气泡拉长。工程上通常在 512 MiB–2 GiB 区间取得带宽饱和与显存占用的最佳折中（`verl` `CheckpointEngineConfig` 默认 `2048 MB`，独立 `BucketedWeightSender` 默认 `512 MB`）。
