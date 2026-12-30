# 论文与一手资料阅读笔记（第 12.05 节）

检索与核验时间：`2026-12-30T11:02:00+08:00`（`Asia/Shanghai`）。
说明：本笔记整理支撑第 12.05 节（训练动态容错与自适应 Checkpoint 节拍协同）的核心原始论文与系统报告。所有条目均保留可精确定位的 DOI、arXiv ID、USENIX 会议论文链接或官方仓库提交 SHA，本地缓存论文位于 `.cache/upstream/papers/`。

---

## 1. Mohan et al. (USENIX FAST '21) — CheckFreq 细粒度自适应 Checkpoint

- **题名**：*CheckFreq: Frequent, Fine-Grained DNN Checkpointing*
- **作者**：Jayashree Mohan, Amar Phanishayee, Vijay Chidambaram
- **发表信息**：*19th USENIX Conference on File and Storage Technologies (FAST '21)*, pp. 203–216, February 23–25, 2021
- **官方链接**：`https://www.usenix.org/conference/fast21/presentation/mohan`（PDF：`https://www.usenix.org/system/files/fast21-mohan.pdf`）
- **访问日期**：`2026-12-30`；本地缓存：`.cache/upstream/papers/fast21-mohan.pdf`
- **关键章节、算法与实测对照**：
  - **两阶段流水线（§4.3.1, Fig. 4）**：将每次 checkpoint 拆分为 `snapshot()`（GPU→CPU 或显存内拷贝，必须在下一迭代权重更新前完成同步）与 `persist()`（后台异步写入并 `fsync()`）。通过严格限制**最多一个在途 checkpoint**（若下一次触发时前一次 `persist()` 未完，计算必须等待），保证崩溃时最多回滚一个 checkpoint（§4.2, Fig. 2）。
  - **系统化在线剖析（§4.3.2, Algorithm 1）**：在线测量单步耗时 $T_i$、权重更新 $T_w$、内存快照开销 $T_c/T_g$、存储写盘耗时 $T_s$，计算暴露在关键路径的阻塞 $T_o$，并给出保证运行期开销不超过阈值 $p$ 的最小步数下界：
    $$k_{\min} = \left\lceil \frac{T_o}{p \cdot T_i} \right\rceil$$
  - **存储干扰下的自适应速率调节（§4.3.2 & §5.4, Table 5）**：在单卡 VGG16 实验中，单独运行时 `k = 14`、开销为 `5%`；100 步后引入并发 Job-B 争抢存储带宽，**静态固定 `k = 14` 的运行开销暴涨至 `35%`**，而 CheckFreq 的自适应速率调节动态放宽周期到 **`k = 19`**，将运行开销重新压回 **`5%`**。
- **与大规模分布式训练的差异**：
  - CheckFreq 面向单机／DDP 场景，只控制**写盘开销上限 $p$** 而未对集群级**时变故障率 $\lambda(t)$** 建模（其策略倾向于在开销界内尽可能高频保存）；而在万卡级分布式集群中，一方面要应对 $\lambda(t)$ 漂移带来的回滚风险，另一方面全局 `dcp.async_save` 必须由协调者统一决策步号，不能让各 rank 各自按本地 I/O 波动私自改频。

---

## 2. Bougeret et al. (SC '11) — 非指数（Weibull）故障分布下的 Checkpoint 策略

- **题名**：*Checkpointing strategies for parallel jobs*
- **作者**：Marin Bougeret, Henri Casanova, Mikaël Rabie, Yves Robert, Frédéric Vivien
- **发表信息**：*Proceedings of the 2011 International Conference for High Performance Computing, Networking, Storage and Analysis (SC '11)*, Article No. 33, November 2011
- **DOI**：`10.1145/2063384.2063428`（`https://doi.org/10.1145/2063384.2063428`）
- **访问日期**：`2026-12-30`
- **核心理论结论与本节对应**：
  - 严格证明：仅当故障间隔服从无记忆的**指数分布（恒定失效率 $\lambda$）**时，等周期（periodic）checkpoint 才是最优策略。
  - 当真实集群故障呈现 Weibull 分布时（瞬时风险率 $h(t) = \frac{\beta}{\alpha}(t/\alpha)^{\beta - 1}$）：
    - $\beta < 1$（早期高发／磨合期失效率递减）：重启或上线初期风险更高，后续逐步企稳；
    - $\beta > 1$（老化／热累积／HBM 退化导致失效率递增）：连续运行时间越长，下一小时崩溃概率越高，等周期策略在尾部区间会暴露过高的回滚期望，需要随风险上升缩短检查点间隔（动态规划 *DPNextFailure* 或在线风险率驱动策略）。

---

## 3. Wan et al. (ByteCheckpoint, 2024/2025) — 大规模统一 Checkpoint 监控与 ETTR 建模

- **题名**：*ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development*
- **作者**：Borui Wan, Mingji Han, Yiyao Sheng, Yanghua Peng, Haibin Lin, Mofan Zhang, Zhichao Lai, Menghan Yu, Junda Zhang, Zuquan Song, Xin Liu, Chuan Wu
- **发布信息**：`arXiv:2407.20143v4`（`2025-04-02`），URL：`https://arxiv.org/abs/2407.20143`
- **访问日期**：`2026-12-30`；本地缓存：`.cache/upstream/papers/2407.20143.txt`
- **关键章节与事实**：
  - **§4.2 全异步引擎流水线**：解耦规划、设备到主机快照与后台持久化；减少高达 `54.20×` 运行期 stall。
  - **§5.2 大规模控制面瓶颈（8,960 GPUs）**：在 8,960 卡规模下，继续用 NCCL 做规划阶段的 gather/scatter 会触发通道懒初始化卡死与 GPU OOM，因此改用 **gRPC 树形分层通信**替代 NCCL 协调，消除规划阶段 GPU 显存占用。
  - **§5.3 实时监控与瓶颈分析**：通过装饰器与上下文管理器采集每步每 rank 的持续时间与 I/O 吞吐并异步入库，用于在线识别慢盘、Straggler 与上传重试——这正是本节自适应控制器所需的 `persist_sec` 在线观测面。
  - **Appendix C**：给出工程期平均 ETTR 计算口径（按周期内均匀故障模型计算 `T_wasted = T_save + T_load + N * T_iter / 2`）。

---

## 4. 前置衔接：Young (1974)、Daly (2006)、Llama 3 (`arXiv:2407.21783`) 与 TorchFT

- Young (1974) / Daly (2006) 精确泊松更新模型与 Llama 3 `16,384` H100 `54` 天 `419` 次非计划中断基准已在第 `12.03` 节 [`evidence/paper-notes.md`](../../03-elastic-training-fault-recovery-goodput/evidence/paper-notes.md) 详细归档。
- 本节在此基础上把“稳态常数 $(\lambda, W_{\text{persist}}, S)$”推进到**非平稳时变系统 $(\hat{\lambda}(t), \hat{W}_{\text{persist}}(t), S^*(t))$**，并核验 `torchtitan`（`ef71112a`）、`pytorch`（`6a177fbd`）与 `torchft`（`85fbd2f1`）在动态节拍控制、Quorum 步提交与步数／学习率时钟保护上的真实代码约束。
