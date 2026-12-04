# 论文阅读笔记：DeepSeek-V3 Technical Report（arXiv:2412.19437v2）

- **题名**：DeepSeek-V3 Technical Report
- **作者**：DeepSeek-AI
- **arXiv ID 与版本**：`arXiv:2412.19437v2 [cs.CL]`（2025-02-18）
- **官方链接**：<https://arxiv.org/abs/2412.19437> / <https://arxiv.org/html/2412.19437v2>
- **本地缓存位置**：`.cache/upstream/papers/deepseek-v3/2412.19437v2.html` 与 `.cache/upstream/papers/deepseek-v3/2412.19437.pdf`（遵循 arXiv 非独占分发许可，不在仓库内重复提交整篇 PDF 原文，仅归档阅读笔记）
- **检索日期**：`2026-12-04T11:02:18+08:00`

---

## 重点阅读章节与核心论断

### 1. Section 3.2.1：DualPipe and Computation-Communication Overlap（Figure 4、Figure 5、Table 2）

- **背景痛点**：DeepSeek-V3 在训练阶段采用跨节点专家并行（EP），通信算比接近 **1:1**；若串行等待 All-to-All，大量 GPU 周期将被通信阻塞。
- **核心思路（Figure 4）**：把一对独立的 Forward chunk 与 Backward chunk 切分重组并相互重叠：
  - 每个计算 chunk 拆为四个基本组件：`Attention`、`All-to-All Dispatch`、`MLP`（MoE）、`All-to-All Combine`。
  - 借鉴 ZeroBubble（Qi et al., 2023b），将 Backward 进一步拆为对输入激活求导 `B_input`（即图中的绿色 backward for input）与对权重求导 `W`（蓝色 backward for weights）。
  - 调整分配给通信与计算的 GPU SM 比例后，All-to-All（Dispatch/Combine）与 PP P2P 通信均可被计算阶段掩盖。
- **双向流水调度（Figure 5 与 Table 2）**：
  - 同时从流水线两端（Rank `0` 与 Rank `PP - 1`）喂入正反两个方向的微批。
  - 要求 `PP` 与微批总数 `num_chunks` 均为偶数（且代码中要求 `num_chunks >= 2 * PP`），但不需要像 Chimera 那样要求微批数整除流水线级数。
  - 气泡公式对比（Table 2）：
    - **1F1B**：$(PP - 1)(F + B)$，参数 `1×`，激活 `PP`；
    - **ZB1P**：$(PP - 1)(F + B - 2W)$，参数 `1×`，激活 `PP`；
    - **DualPipe**：$(\frac{PP}{2} - 1)(F\&B + B - 3W)$，参数 **`2×`**，激活 **`PP + 1`**。
  - **论文与当前实现对照**：`deepseek-ai/DualPipe`（commit `030ce432`）的 `DualPipe.step()` 用 8 个阶段完整实现了 Figure 5，并附带后续与 Sea AI Lab 合作的 `DualPipeV`（`dualpipe/dualpipev.py`），通过 V 形折半将设备数减半至 `PP/2`（单卡仍保存 `2×` 参数与 `PP + 1` 激活）。

### 2. Section 3.2.2：Efficient Implementation of Cross-Node All-to-All Communication

- **拓扑与带宽假设**：论文集群（H800）单机内 NVLink 带宽约 **`160 GB/s`**，跨机 IB 带宽约 **`50 GB/s`**，NVLink／IB 带宽比约为 **`3.2:1`**。
- **路由协同设计**：限制每个 token 最多路由至 **`4` 个节点**，以压缩 IB 流量。
- **两跳分层转发路径**：
  - **Dispatch**：token 先通过 IB 发往目标节点上具有**相同机内下标（same in-node index）**的代理 GPU；到达目标节点后立刻经 NVLink 转发给真正托管目标专家的 GPU，不被后续到达的 token 阻塞。由于 NVLink 带宽是 IB 的 `3.2×`，即使平均每个节点命中最多 `3.2` 个专家（4 节点即最多 ~13 个专家），NVLink 转发也不会超过 IB 瓶颈。
  - **Combine**：对称反转，先在机内经 NVLink 发往同轨代理并做局部累加（forwarding & accumulation），再通过 IB 返回源节点并累加。
- **Warp Specialization 与低资源干扰**：
  - 论文中仅使用 **`20` 个 SM**（分为 `10` 个通信通道），在同一个通信内核内对 warp 分工（IB send、IB→NVLink forward、NVLink recv / Combine 反向三类 warp），并动态调整各角色 warp 数量。
  - 使用定制 PTX 指令与自调优通信分块大小，减少对 L2 Cache 的污染和对并行计算 SM 的干扰。
- **论文与当前 `DeepEP` V2.6 实现差异**：
  - 论文（2024-12／2025-02）与早期 DeepEP V1 基于 **NVSHMEM（含 IBGDA）**，固定 20 SMs / 10 channels，并将高吞吐模式与低延迟模式拆成独立内核。
  - `deepseek-ai/DeepEP` `main` 分支（V2.6，commit `091d5083`）已彻底移除 NVSHMEM，切换为 **NCCL Gin (`ncclDevComm_t` + `ncclGin`)** 设备端 RDMA 接口；将训练／Prefill 与 Decode 统一到单一 `EPBuffer`（靠 `do_cpu_sync=True/False` 与 `defer_epilogue=True` 区分），并用 `EPBuffer.get_theoretical_num_sms` 与 `get_theoretical_num_qps` 解析计算通信 SM 与 QP 数目。

### 3. Section 3.4.1–3.4.2：推理侧 Prefilling 与 Decoding 的重叠与路由

- **Prefilling（§3.4.1）**：最小部署单元 `4` 节点 `32` 卡（Attention 用 `TP4 + SP + DP8`，MoE 用 `EP32`），复用“先 IB 后 NVLink”分层 All-to-All；用**双微批（two micro-batches）并行**，把一个微批的 Attention／MoE 计算与另一个微批的 Dispatch／Combine 重叠。同时周期性（如每 10 分钟）部署 `32` 个高负载冗余专家（每卡 8 原专家 + 1 冗余专家）。
- **Decoding（§3.4.2）**：把共享专家视作必选专家（共选 9 个专家），最小部署单元 `40` 节点 `320` 卡（Attention `TP4+SP+DP80`，MoE `EP320` 每卡 1 专家 + 64 卡冗余/共享专家）。因 Decode 对单步延迟极度敏感，**不用两跳转发而采用直接 IB 点对点传输＋IBGDA**，并用双微批把一个微批的 **Attention** 与另一个微批的 **Dispatch + MoE + Combine** 重叠（仅给后者分配少量 SM）。
