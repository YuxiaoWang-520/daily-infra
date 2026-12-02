# 论文与系统设计阅读笔记

本文件归档第 `10.02` 节引用的核心论文与系统架构研究笔记，覆盖在线 RLHF／GRPO 系统中**共置时分复用（Colocated Time-Sharing）**、**分离式异构池（Disaggregated Pools）**与**异步解耦（Asynchronous Decoupling）**三类核心路线。因版权与再分发限制，本目录仅保存结构化阅读笔记与精确引用定位，不存档论文原文 PDF。

检索与核验日期：`2026-12-02`（`Asia/Shanghai`）。

---

## 1. HybridFlow（verl）：灵活多角色放置与 3D-HybridEngine

- **题名**：*HybridFlow: A Flexible and Efficient RLHF Framework*
- **作者**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu
- **发表信息**：ACM EuroSys 2025（2025 年 3 月 30 日—4 月 3 日，荷兰鹿特丹）；arXiv 预印本 `arXiv:2409.19256`（首版发布于 2024 年 9 月 27 日）
- **官方链接**：`https://arxiv.org/abs/2409.19256`；开源实现 `https://github.com/volcengine/verl`
- **核验章节**：Section 4（Hybrid Programming Model）、Section 5（3D-HybridEngine）、Section 6（Auto Device Mapping）

### 核心问题与系统模型

1. **多角色放置空间（Section 4 & 6）**：
   - 经典 PPO 包含 Actor、Critic、Reference 与 Reward 四个模型；即便去掉 Critic 的 GRPO 仍包含 Rollout 推理与 Actor／Reference 训练前反向。
   - 论文将模型到 GPU 集群的映射分为两极：
     - **独立放置（Standalone / Disaggregated）**：不同角色独占不同物理 GPU 集合，无数据依赖时可并行执行，但跨阶段存在资源配比失衡气泡。
     - **共置放置（Colocated）**：多个模型共享同一组物理 GPU，按数据流依赖**串行时分复用（Sequential Time-Sharing）**，避免大模型同时常驻导致 OOM。
   - 对 PPO 四个模型，所有合法的共置／独立划分组合对应贝尔数 $B_4 = 15$ 种放置拓扑；Section 6 给出 CPU 侧自动设备映射算法，综合模型规模、各阶段耗时与显存上限求解吞吐最优放置。
2. **3D-HybridEngine 与零冗余重分片（Section 5）**：
   - Actor 在训练阶段需要高 3D 并行（如较大 PP／FSDP）容纳优化器状态和激活，而在 Rollout 阶段偏好较小 TP／更大 DP 以提高自回归吞吐。
   - 传统方案在训练与推理引擎间各自保有一份独立权重副本并经由额外缓冲区重分片，造成显著显存冗余。3D-HybridEngine 通过微数据并行分组（micro-DP）让生成阶段直接复用或原地重组训练权重，并对不活跃阶段的生成权重与 KV Cache 执行 CPU 卸载（Offloading），把阶段切换的显存峰值压到单阶段并行分片上限。

### 论文设计与当前 `verl`（`60340a1`）实现的演进差异

- **推理显存释放机制演进**：论文发布于 2024 年 9 月，主要围绕自研 3D-HybridEngine 权重与 KV 卸载展开；至 `2026-12-02` 核验的 `verl` `origin/main`（`60340a1`）中，Rollout 侧已深度对接 vLLM V1 的 `CuMemAllocator`（`vllm` `16463f0`）`sleep(level=1/2)` 与两阶段选择性唤醒 `wake_up(tags=["weights"])` → `wake_up(tags=["kv_cache"])`（见 `verl/workers/engine_workers.py#L875-L927` 与 `verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1650-L1713`），既保留了 CUDA Graph 虚拟地址映射，又在 `level=2` 下彻底省去了过时推理权重的 CPU 备份拷贝。
- **异步与动态借卡演进**：除共置同步模式 `PPOTrainerSync` 外，当前 `verl` v1 已新增共置部分中断异步模式 `PPOTrainerColocateAsync` 以及分离异步加动态借卡模式 `PPOTrainerSeparateAsync`（`HybridRolloutSwitchConfig`，按实时收益与切换开销不等式动态把空闲训练卡借给 Rollout），把“纯共置 vs 纯分离”的二元选择扩展为可在线自适应调节的混合架构。

---

## 2. AReaL：大规模异步分离式 RL 推理训练系统

- **题名**：*AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*
- **作者**：Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu
- **发表信息**：NeurIPS 2025；arXiv 预印本 `arXiv:2505.24298`（首版发布于 2025 年 5 月 30 日，v5 修订于 2026 年 3 月 2 日）
- **官方链接**：`https://arxiv.org/abs/2505.24298`
- **核验章节**：Section 3（同步 RL 长尾气泡分析与异步解耦架构）、Section 4（数据陈旧度控制与 Decoupled／Staleness-Enhanced PPO）

### 核心问题与系统机制

1. **长思维链（CoT）下的同步共置长尾陷阱（Section 3）**：
   - 在数学与代码推理 RL（如 GRPO／RLVR）中，同批次不同样本的生成长度呈强烈重尾分布（数百 token 到数万 token 并存）。
   - 同步“先全部生成、再全部训练”的共置系统必须等待批次中最慢的那个长尾样本（Straggler）解码结束才能启动 `sleep` 与训练更新，期间绝大多数 GPU 在等待尾部序列时处于低批量空转状态。
2. **完全分离的异步 Rollout／Training 池与在途打断（Section 3 & 4）**：
   - AReaL 将集群划分为独立的 **Rollout Worker 池**（$N_R$ 卡）与 **Training Worker 池**（$N_T$ 卡）。Rollout 池持续流式生成轨迹，无需因单批尾部长序列阻塞训练；Training 池攒够目标样本量后立刻反向更新并广播新权重。
   - 当新权重到达时，Rollout Worker 支持**在途打断（Interrupt）**：丢弃旧权重对应的 KV Cache、加载新权重、并用新策略接续生成，从而将 Rollout 与训练彻底并行重叠。
3. **陈旧度（Staleness）与配比权衡（Section 4）**：
   - 异步分离使训练批次包含由较旧策略版本采样的轨迹（数据陈旧度 $\eta$）。AReaL 通过工作负载平衡控制最大陈旧度上界，并采用陈旧度感知／解耦 PPO（Decoupled PPO）目标函数稳定收敛；论文在其评测基准上报告相对同步系统最高约 $2.77\times$ 的端到端加速（该倍率依赖具体长尾推理工作负载与集群配置，不能直接外推至短回复或严格同策略任务）。

### 与 `verl` `separate_async` 的对照

- `verl/trainer/ppo/v1/trainer_separate_async.py` 采用了与 AReaL 同源的思路：通过独立 Rollout 池 + `FullyAsyncLLMServerClient` + 部分 Rollout 打断（`abort_replicas`）+ `parameter_sync_step` 解耦 PPO（`DetachActorWorker` 借助 CPU 快照稳定 $\pi_{\text{old}}$，`L202-L229`）实现异步分离。
- 与纯静态 $N_R:N_T$ 划分不同，`verl` 进一步意识到**推理 RL 训练过程中平均回复长度会持续增长**，静态配比不可避免地出现阶段漂移，因此在 `separate_async` 中额外引入了基于实测切换代价的动态借卡机制（`HybridRolloutSwitchConfig`）。

---

## 3. OpenRLHF：基于 Ray 的早期分离架构与后续 Hybrid Engine 演进

- **题名**：*OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework*
- **作者**：Jian Hu, Xibin Wu, Wei Shen, Jason Klein Liu, Zilin Zhu, Weixun Wang, Songlin Jiang, Haoran Wang, Hao Chen, Bin Chen, Weikai Fang, Xianyu, Yu Cao, Haotian Xu, Yiming Liu（初版 v1 为 Jian Hu, Xibin Wu, Weixun Wang, Xianyu, Dehao Zhang, Yu Cao）
- **发表信息**：arXiv 预印本 `arXiv:2405.11143`（首版发布于 2024 年 5 月 20 日，后续迭代至 v6）
- **官方链接**：`https://arxiv.org/abs/2405.11143`

### 核心贡献与架构演进脉络

1. **早期分离式设计初衷**：针对 70B 以上模型在单组 GPU 上同时加载 Actor、Critic、Reward、Reference 四个模型直接 OOM 的痛点，OpenRLHF 借助 Ray 将四大角色调度到彼此独立的 GPU 集合，由 vLLM 承担推理、DeepSpeed ZeRO-3 承担训练，并通过 NCCL 广播同步权重。
2. **向共置 Hybrid Engine 与 Sleep Mode 收敛**：纯分离模式在中小规模集群上存在明显的跨池空转（Rollout 时训练卡空闲、训练时 Rollout 卡空闲，或在同步 PPO 下无法重叠）；因此 OpenRLHF 后续同样引入了共置 Hybrid Engine（`--colocate_all_models`、`--vllm.enable_sleep`、`--ds.enable_sleep`），形成与 `verl` 高度一致的“中小集群／严格同策略优先共置 + Sleep／Offload，大集群／长尾推理优先异步分离 + 弹性调度”行业共识。

---

## 4. 关键符号统一对照表（正文与练习）

| 符号 | 含义 | 单位 |
| --- | --- | --- |
| $P$ | 模型参数量（示例基准 $70 \times 10^9$） | 参数个数 |
| $N_{\text{GPU}}, N_{\text{host}}$ | 集群总 GPU 数与单机 GPU 数（单机典型 $8$ 卡） | 卡 |
| $N_R, N_T$ | 分离模式下 Rollout 池与 Training 池 GPU 数（$N_R + N_T = N_{\text{GPU}}$） | 卡 |
| $M_{\text{HBM}}, M_{\text{DRAM}}$ | 单卡 HBM 容量（典型 $80\text{ GiB}$）与单机 Host DRAM 上限 | GiB |
| $B_{\text{pcie,eff}}$ | 考虑同节点多卡竞争与 Pinned／Pageable 后的单卡有效 PCIe 带宽 | GiB/s |
| $L_{\text{in}}, L_{\text{out}}$ | Prompt 长度与单条样本平均生成回复长度 | tokens |
| $\alpha_{\text{tail}}$ | 同步批量生成等待最慢长尾样本引入的时间膨胀系数（$\ge 1.0$） | 无量纲 |
| $T_{\text{switch,coloc}}$ | 共置模式每步显存休眠、卸载、权重同步与唤醒的总切换耗时 | s |
| $S = N_{\text{GPU}} / N_R$ | `verl` 动态借卡将训练卡临时并入 Rollout 池后的理论推理加速倍率 | 无量纲 |
