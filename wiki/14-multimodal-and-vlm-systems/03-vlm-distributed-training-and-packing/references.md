# 参考资料与证据

主题：多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？

检索时间：`2026-12-15T11:02:00+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 单一全局 4D 并行网格下，视觉 Encoder 与 LLM 因结构、激活长度与冻结状态差异产生两类流水线气泡；解耦编排为各子模块分配独立 `(DP, TP, PP)` 并按 $T_{me}=\frac{DP_{lm}\cdot TP_{me}\cdot M}{x}C_{me}(TP_{me})$ 与 $T_{lm}$ 均衡配比，在 1,176 GPUs 训练 MLLM-72B 达 `54.7%` MFU | `arXiv:2408.04275v4`（DistTrain, SIGCOMM '25）§2.2、§4.1–4.3、§7.1；对比 `Megatron-LM` (`9c48e978`) `examples/mimo/training/topology.py` L25–115、`megatron/core/models/mimo/comm/colocated_communicator.py` L22–105 | [paper-notes.md](evidence/paper-notes.md)；[mimo_topology_and_comm-excerpt.txt](evidence/upstream/Megatron-LM/mimo_topology_and_comm-excerpt.txt)；[mimo_colocated_bridge-excerpt.txt](evidence/upstream/Megatron-LM/mimo_colocated_bridge-excerpt.txt) | `MimoModel` 在 `Megatron-LM` `main` 上仍标注为 `EXPERIMENTAL`；DistTrain 72B 实验包含生成器单元，纯理解 VLM 可视为其子集 |
| S2 | 冻结模块并非零反向成本：每层反向耗时 $B_l = B_{wl}\cdot[\neg f(L_l)] + B_{dl}\cdot p(L_l)$，即使 LLM 被冻结但前方存在可训练 Projector／ViT，LLM 仍须承担 $B_{dl}$；按 $T_l = F_l + B_l$ 切分流水线阶段并在非因果多模态掩码下做块级负载均衡 CP，平均吞吐提升 `2.26×`（vs Megatron* `1.62×`） | `arXiv:2503.11367v4`（Cornstarch, ICML '26）§2.2 Fig.1、§3.1 Eqs.(1)–(3)、§3.2 Algorithm 1、§5.2–5.4 Tables 2–3；对比 `Megatron-LM` (`9c48e978`) `megatron/core/models/multimodal/llava_model.py` L625–662 与 `context_parallel.py` L342–443 | [paper-notes.md](evidence/paper-notes.md)；[llava_model_freeze_and_packing-excerpt.txt](evidence/upstream/Megatron-LM/llava_model_freeze_and_packing-excerpt.txt)；[multimodal_cp_balance-excerpt.txt](evidence/upstream/Megatron-LM/multimodal_cp_balance-excerpt.txt) | `Megatron-LM` 视觉 CP 采用连续二分权重切分以保留 tubelet 边界，而 Cornstarch 采用离散 LPT 块分配；后者跨 GPU 需额外聚合通信 |
| S3 | 样本模态与分辨率差异引起 DP 组内木桶效应和 1F1B 尾部排空膨胀；DistTrain 通过批内 LPT 重排（`< 4/3` 近似）与批间将最小 `p-1` 个微批置尾隐藏气泡；Megatron-LM 提供 `greedy_knapsack`／`balanced_greedy_knapsack`，Qwen2.5-VL 将样本动态打包到 `8,192`/`32,768` 统一 LLM 长度 | `arXiv:2408.04275v4` §5.2–5.3 Algorithm 2；`arXiv:2502.13923v1`（Qwen2.5-VL）§2.1.1、§3.2；`Megatron-LM` (`9c48e978`) `examples/multimodal/data_loading/knapsacks.py` L16–120 | [paper-notes.md](evidence/paper-notes.md)；[knapsacks_packing-excerpt.txt](evidence/upstream/Megatron-LM/knapsacks_packing-excerpt.txt) | LPT 批内重排要求梯度累加可交换（Sum）；开启 BatchNorm 等跨样本依赖层时不成立 |
| S4 | 视觉塔与语言塔必须分别构造 `THD` 打包边界：`vision_packed_seq_params` 按每张图／帧 patch 数生成双向自注意力 `cu_seqlens`，而 LLM 在将 `<image>` 占位符展开为多视觉 embedding 并截断到 `max_seq_len` 后，必须对因果 `packed_seq_params.cu_seqlens_q` 做 `clamp + 去重` 并置零图像及前置占位位置的 `loss_mask` | `Megatron-LM` (`9c48e978`) `megatron/core/packed_seq_params.py` L13–88、`llava_model.py` L939–1035、L1309–1333、L1787–1818、`context_parallel.py` L22–110 | [packed_seq_params-excerpt.txt](evidence/upstream/Megatron-LM/packed_seq_params-excerpt.txt)；[llava_model_freeze_and_packing-excerpt.txt](evidence/upstream/Megatron-LM/llava_model_freeze_and_packing-excerpt.txt)；[multimodal_cp_balance-excerpt.txt](evidence/upstream/Megatron-LM/multimodal_cp_balance-excerpt.txt) | `llava_model.py` L1793–1818 的重算单次 D2H 同步在关键路径上执行；FP8 启用时视觉和 LLM 序列尾端需按 `16`/`32` 对齐填充 |
| S5 | 纯文本微批若跳过可训练视觉／投影层前向会导致 DDP/FSDP 集合通信死锁，需注入 `0 * vision_projection(zeros)` 锚点；当视觉网格与 LLM 网格分离且仅 $k < D_{\text{vis}}$ 个视觉 DP rank 收到图片时，MIMO 通过 `N_global` 统一按 token 平均并对有图 rank 乘以 $D_{\text{vis}}/k$ 修正梯度缩放 | `Megatron-LM` (`9c48e978`) `llava_model.py` L672–685、L940–949、L1301–1305；`examples/mimo/training/grad_sync.py` L17–62、L126–213 | [llava_model_freeze_and_packing-excerpt.txt](evidence/upstream/Megatron-LM/llava_model_freeze_and_packing-excerpt.txt)；[mimo_grad_sync-excerpt.txt](evidence/upstream/Megatron-LM/mimo_grad_sync-excerpt.txt) | 若直接使用 `find_unused_parameters=True` 或未做部分参与补偿，会导致额外图遍历开销或有效学习率随图片比例抖动 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/NVIDIA/Megatron-LM.git`
- **获取时间及 UTC offset**：`2026-12-15T11:02:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/Megatron-LM fetch --filter=blob:none origin main`（退出码 `0`，在原有 `--no-checkout` 过滤缓存上只读 fetch，未执行 `checkout`／`reset`）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`9c48e9786aed7a7bfe1e716d8af14d9507b379d2`
- **稳定版本／tag 与默认分支的关系**：`origin` 核验到最新 `core_v*` 发布标签为 `core_v0.20.1`（`f7aa73b2d9cdda75421be7067d221a5cb90e0f43`）；本节源码定位基于当日 `main` 分支 `9c48e978`，并明确区分已集成的 `LLaVAModel`／`knapsacks.py` 路径与明确标注为 `EXPERIMENTAL` 的 `MimoModel` 异构网格路径。
- **相关文件、函数、配置与实际执行路径**：
  - `megatron/core/models/multimodal/llava_model.py`：`LLaVAModel.freeze`、`_build_zero_projection_anchor`、`_preprocess_data`、`forward`（`vision_packed_seq_params` 构建与 `packed_seq_params` 截断重算）
  - `megatron/core/models/multimodal/context_parallel.py`：`get_padding`、`_partition_contiguous_weights`、`_compute_token_balanced_split_points`、`split_to_context_parallel_ranks_dynamic_res`
  - `megatron/core/packed_seq_params.py`：`PackedSeqParams`、`__post_init__`
  - `examples/multimodal/data_loading/knapsacks.py`：`greedy_knapsack`、`balanced_greedy_knapsack`
  - `examples/mimo/training/topology.py`：`ModuleGridSpec`、`HeteroTopology`、`create_topology`
  - `megatron/core/models/mimo/comm/colocated_communicator.py`：`BridgeDirection`、`ColocatedBridgeCommunicator`
  - `examples/mimo/training/grad_sync.py`：`mark_modality_participation`、`_vision_participation_count`、`configure_grad_sync`
- **固定 commit 的源码永久链接**：
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/llava_model.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/multimodal/context_parallel.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/packed_seq_params.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/multimodal/data_loading/knapsacks.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/mimo/training/topology.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/models/mimo/comm/colocated_communicator.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/examples/mimo/training/grad_sync.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/Megatron-LM/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/Megatron-LM/LICENSE)。

## 论文记录与阅读笔记

1. **DistTrain 论文**：*DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models*（Zili Zhang 等，ACM SIGCOMM '25，`arXiv:2408.04275v4 [cs.DC]`，<https://arxiv.org/abs/2408.04275>）。
2. **Cornstarch 论文**：*Efficient Distributed MLLM Training with Cornstarch*（Insu Jang 等，ICML '26，`arXiv:2503.11367v4 [cs.DC]`，<https://arxiv.org/abs/2503.11367>）。
3. **Qwen2.5-VL 技术报告**：*Qwen2.5-VL Technical Report*（Shuai Bai 等，2025-02-19，`arXiv:2502.13923v1 [cs.CV]`，<https://arxiv.org/abs/2502.13923>）。
- 详细阅读笔记、公式推导与实现差异对照见 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
