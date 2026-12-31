# 论文阅读笔记（Section 12.06）

检索时间：`2026-12-31T11:03:00+08:00`（`Asia/Shanghai`）。本地缓存原文目录：`.cache/upstream/papers/`。

## 1. Llumnix: Dynamic Scheduling for Large Language Model Serving

- **来源**：Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang et al.（Alibaba Group）, USENIX OSDI 2024（`arXiv:2406.03243`，2024-06-05）。本地缓存：`.cache/upstream/papers/2406.03243.txt`。
- **阅读章节**：§3（Motivation: Unpredictable memory demands, interference, fragmentation, priorities）、§4.2（Live Migration）、§4.3（Global Scheduler + `llumlet`）、§4.4（Virtual Usage & Algorithm 1）。
- **核心机制与符号**：
  - 将操作系统的进程上下文切换与跨核迁移引入 LLM 推理集群：利用 KV cache 的 append-only 性质做多阶段流水线热迁移（§4.2 Figure 6–7），在源实例继续 decode 的同时异步拷贝已生成 KV blocks，最后仅停顿 1 步完成切换，停顿时间与总序列长度解耦；迁移前后通过预分配握手避免 OOM 或提前结束导致的状态悬挂。
  - 双层解耦架构（§4.3）：全局调度器只读取实例级负载指标，不追踪集群中全部单条请求；各实例局部调度器 `llumlet` 上报汇总的**虚拟用量（Virtual Usage）**并执行局部迁移选择。
  - **Virtual Usage（§4.4 Algorithm 1 `CalcVirtualUsage`）**：把“负载均衡、消除碎片、高优执行隔离、节点排空”统一成同一套虚拟负载分数：
    - 正常请求：`virtualUsage = physicalUsage`；
    - 队头排队请求：`demand`（为等待分配触发其他请求迁出，等价于去碎片）；
    - 高优先级运行请求：`physicalUsage + headroomForPriority[p] / instance.numRequests[p]`（§4.4.2：通过虚拟膨胀把低优先级请求挤迁到其他实例，保护高优 decode 速度与无干扰余量）；
    - 缩容排空实例：注入 `∞` 虚拟请求触发全量迁出。
- **与本篇对照**：Llumnix 解决了“多实例池动态再平衡与缩容排空”，但其论文评估侧重请求级优先级与迁移，未单独引入基于上下文二次延迟回归的离线 token 填充预算或租户级硬地板 KV 配额。

## 2. MuxServe: Flexible Spatial-Temporal Multiplexing for Multiple LLM Serving

- **来源**：Jiangfei Duan, Runyu Lu, Haojie Duanmu, Xiuhong Li, Xingcheng Zhang et al., ICML 2024（`arXiv:2404.02015`，2024-04-02）。本地缓存：`.cache/upstream/papers/2404.02015.txt`。
- **阅读章节**：§2.3–2.4（Workload popularity skew & multiplexing opportunity）、§3.1–3.3（Problem formulation Eq. (2), Placement Algorithm 1, Prefill/Decode colocation）。
- **核心机制与符号**：
  - 静态空间划分（不同模型／负载独占固定 GPU 子集）在请求热度昼夜波动与幂律偏斜下必然产生严重 GPU 空转；传统时间分片又不适应 LLM 的高显存占用与 Prefill/Decode 异构算存特征。
  - Eq. (2) 将同一资源单元 $b$ 上的吞吐最大化公式化为 $\texttt{F}(b, W_b) = \max_S \sum_{m \in b_{llm}} \texttt{tpt}_S(m, b, W_b)$，受限于归一化资源公平性 $|\texttt{R}(m_i, W_{m_i}) - \texttt{R}(m_j, W_{m_j})| \le \epsilon$。
  - 论文报告相比静态切分或基础时分复用，在保持 `99%` SLO 达成率下吞吐最高提升 `1.8×` 或多承载 `2.9×` 请求。
- **与本篇对照**：MuxServe 为多模型／多负载弹性池提供放置与时空复用理论框架，本节在其弹性共享思路基础上聚焦单模型多租户（Online / Deadline / Offline）混部的精细化 SLO 令牌预算、KV 配额与 Goodput 出价。

## 3. ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving

- **来源**：Yifan Qiao, Shu Anzai, Shan Yu, Haoran Ma, Shuo Yang et al., `arXiv:2410.01228`（2024-10-02）。本地缓存：`.cache/upstream/papers/2410.01228.txt`。
- **阅读章节**：§3.1–3.2（Load burstiness & 3 root causes of naive preemptive co-serving failure）、§4.1–4.4（Context-aware performance model, layer-wise safepoint preemption, incremental token-level KV checkpointing）。
- **核心机制与实测数据**：
  - §3.2 实测在 Llama-3.1 8B + 1×H100（4096 输入 / 256 输出）上，基于 chunked-prefill 朴素抢占离线任务会使在线 P99 TTFT 恶化 `3.59×`、TBT 恶化 `3.01×`，同时离线吞吐暴跌 `4.27×`。原因有三：静态 chunk 忽略历史上下文冲突、迭代级抢占造成百毫秒级队头阻塞、请求级全丢弃／同步 swap 造成高达 `69%` GPU 时间浪费在重算或阻塞搬运。
  - §4.2 上下文感知延迟多项式：
    $$\text{Latency}(P, C) = k_1 P + k_2 P(P+C) + k_3 P + k_4(P+C) + k_5$$
    实测（Llama-3.1 8B / H100）同样 `P = 2048` 令牌 chunk，在 `C = 0` 时仅 `51 ms`，而在 `C = 40K` 时飙升到 `124 ms`（若 TBT SLO 为 `100 ms`，静态 chunk 直接违约）。
  - §4.3 层间安全点抢占（Safepoint）：单次 pinned host 标志读取 `7 μs` + NVLink 跨卡同步 `13 μs`（合计约 `21 μs`），可在数毫秒内中止离线请求并释放当前迭代剩余层计算。
  - §4.4 增量令牌级 KV 检查点：利用 KV append-only 特性在后台独立 CUDA stream 异步拷贝新生成页至 Host DRAM（`64 GB/s` PCIe 下 Qwen-2.5 14B 每 token 192 KB 可达 `349K tok/s`），把抢占恢复代价从请求长度解耦。
- **与本篇对照**：本节练习与仿真直接采用 ConServe §4.2 的五项二次延迟模型形式，并通过闭式求根导出 `solve_slo_token_budget`。

## 4. HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location

- **来源**：Ting Sun, Penghan Wang, Fan Lai, `arXiv:2501.14808`（2025-01-15）。本地缓存：`.cache/upstream/papers/2501.14808.txt`。
- **阅读章节**：§4.1（Algorithm 1 两阶段 SLO-aware 调度）、§4.2（Eq. (1) 批延迟线性回归与二分 SLO 预算）、§4.3（Prefix Sharing Maximization）。
- **核心机制与符号**：
  - 将迭代耗时建模为 $T_{\text{batch}} = f(S_p, S_d, S_p^2, S_d^2, N_p, N_d)$（分离 prefill 与 decode 的线性项、二次项和请求数），离线拟合后用二分搜索标定不同在线负载下的最大安全延迟预算 $t$；调度时先扣减全部在线 decode 与运行中 prefill 的预测耗时，再用剩余预算填装离线请求并优先选择高前缀共享收益的离线批。
- **与本篇对照**：HyGen 验证了“预测在线占用 + 剩余预算填充离线 + 保护前缀共享”的可行性；本节将其与多租户 KV 硬地板配额及 Deadline Goodput 出价统一起来。

## 5. JITServe: SLO-aware LLM Serving with Imprecise Request Information

- **来源**：Wei Zhang, Zhiyu Wu, Yi Mu, Rui Ning, Banruo Liu et al., `arXiv:2504.20068`（2025-04-24）。本地缓存：`.cache/upstream/papers/2504.20068.txt`。
- **阅读章节**：§2.1–2.2（Latency-sensitive / Deadline-sensitive / Compound 三类工作负载与 Service Goodput）、§4.2（GMAX 算法、最小服务带宽 $bw_\Delta(r)$ 与边际 Goodput 排序）。
- **核心机制与公式**：
  - 区分延迟敏感（TTFT/TBT）、截止期敏感（Deadline）与复合型（Agent 多步）请求。
  - 给出框架级带宽需求与摊销 Goodput：
    $$bw(r) = \frac{t_{\text{gen}}(r)}{t_{\text{rem}}(r)}, \qquad goodput_\Delta(r) = \frac{goodput(r)}{t_{\text{rem}}(r)} \cdot \Delta$$
  - **GMAX 优先级**：按单位服务带宽的边际 Goodput 收益排序（$\text{Priority}(r) = \frac{goodput_\Delta(r)}{bw_\Delta(r)} = \frac{goodput(r)}{t_{\text{gen}}(r)}$），并结合 `cutoff` 过滤与按输入长度滑动窗口成组提升批效率。
- **与本篇对照**：本节在 JITServe 边际 Goodput 密度基础上叠加多租户 KV 影子价格惩罚 $1 + w_{\text{kv}} \cdot \text{pressure} \cdot b_{\text{kv}}$ 与截止期松弛度紧迫因子，用于混部队列出价与死线淘汰剪枝（放弃已不可能赶上 deadline 的请求，避免无效占用计算与 KV）。
