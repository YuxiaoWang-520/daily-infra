# 选题路线与连载规划

本仓库采用**“先立章纲、按章连载、总分收束”**的教科书推进方式，避免每天跨领域零散选题：

1. **开启新专题章前**，先在 `wiki/<CC>-<chapter-slug>/README.md` 建立章总览，规划 4—8 节循序渐进的目录树与前置依赖。
2. **工作日日更优先连续推进当前活跃章**，每天攻克一节并同步更新章总览、上下节导航、`wiki/index.md` 和 `wiki/changelog.md`。
3. **一章闭环后**，补齐章总览里的横向对比总结，再切换至下一活跃章或补齐已有章节的扩展小节。

---

## 当前活跃推进方向

### 新开第 10 章：后训练与强化学习系统（`10-post-training-and-rl-infra`，4 节审查与修复中）

| 顺序 | 节号 | 拟定主问题 | 绑定的工程场景 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | `10.01` | 从 SFT、DPO 到在线 RL（PPO／GRPO），为什么系统会从“纯训练”变成“采样 + 推理 + 训练”多角色编排？ | Actor／Rollout／Critic／Ref／RM、GAE／GRPO 与 `k3` KL 角色账本 | **审查中** |
| 2 | `10.02` | Rollout 引擎与训练引擎是共置（Colocated）还是分离（Disaggregated），显存卸载与切换开销如何权衡？ | `sleep(level=1/2)`、CUDA VMM 虚拟地址保留、两阶段 `wake_up` 与动态借卡 | **审查中** |
| 3 | `10.03` | RL 训练步之间，几十 GB 模型权重如何跨引擎（FSDP／Megatron → vLLM／SGLang）做重分片与高速广播？ | 3D 并行切分映射、GQA QKV 布局转换与分桶流水线同步 | **审查中** |
| 4 | `10.04` | 长尾轨迹生成（Long-Tail Rollout）为什么拖垮 RL 吞吐，Partial Rollout 与异步流水线怎样权衡吞吐与策略陈旧度？ | 同步栅栏长尾空等、Partial Rollout、有界陈旧度与 TIS／IcePop 纠偏 | **审查中** |

---

## 已成形的基础与核心章节（第 1—9 章，共 51 篇）

| 章节 | 章总览入口 | 已发布／规划 | 核心覆盖主线 |
| --- | --- | --- | --- |
| 第 1 章 | [张量布局与数值表示](wiki/01-tensor-and-numerics/README.md) | 3／3 | `shape`／`stride`／连续性 → 广播零 stride 与物化 → FP32／BF16／FP16 范围与误差 |
| 第 2 章 | [GPU 执行模型与核心算子](wiki/02-gpu-and-kernels/README.md) | 7／7 | Roofline → SIMT 映射 → 异步计时 → GEMM 分块 → Tensor Core → 算子融合 → FlashAttention |
| 第 3 章 | [编译、运行时与显存管理](wiki/03-compiler-runtime-and-memory/README.md) | 3／3 | CUDA Graph → `torch.compile` guards → CUDA caching allocator（衔接[训练代码到芯片全景](knowledge/2026/11/2026-11-16-training-code-to-silicon/README.md)） |
| 第 4 章 | [大模型推理引擎与服务调度](wiki/04-inference-serving/README.md) | 9／9 | Prefill／Decode → KV 容量与 GQA → Paged KV → Continuous Batching → Chunked Prefill → Prefix Caching → 在线压测 Goodput → PD 分离 → 投机解码 |
| 第 5 章 | [分布式并行与集合通信](wiki/05-distributed-parallelism/README.md) | 7／7 | DDP → AllReduce 环／树与拓扑 → FSDP／ZeRO → TP → PP → CP → MoE／EP AllToAll |
| 第 6 章 | [训练显存、容错恢复与性能观测](wiki/06-training-memory-and-reliability/README.md) | 5／5 | 训练显存账本 → 激活重算 → Checkpoint 恢复 → 异步 Checkpoint → Profiler 时间轴 |
| 第 7 章 | [训练数据流、混合精度与优化动力学](wiki/07-training-data-and-optimization/README.md) | 7／7 | DataLoader → 分片 Shuffle → Sequence Packing → AMP 跳步 → AdamW → 全局梯度裁剪 → LR 时钟 |
| 第 8 章 | [模型量化原理、算法与工程落地](wiki/08-quantization/README.md) | 6／6 | 量化基础与粒度 → 离群值与 SmoothQuant／旋转 → W4A16（GPTQ／AWQ）→ FP8 与缩放 → 量化 GEMM 布局 → KV Cache 量化 |
| 第 9 章 | [集群互联、RDMA 网络与集合通信调优](wiki/09-networking-and-rdma/README.md) | 4／4 | 机内 PCIe／NVLink／NVSwitch → RDMA Verbs 与 GPUDirect → RoCEv2 无损拥塞控制 → NCCL 算法选型与掉速排障 |

---

## 后续专题章计划（第 10—12 章）

| 方向 | 规划章目录 | 核心问题链（每章 4 节） | 所需基础 |
| --- | --- | --- | --- |
| 后训练与强化学习系统（RLHF／GRPO Infra） | `10-post-training-and-rl-infra` | SFT／DPO 到在线 RL（PPO／GRPO）系统架构 → Rollout 与训练共置／分离与显存卸载 → 跨引擎参数高效同步 → 长尾轨迹生成与异步流水线 | 第 4、5、6、7、9 章 |
| 自定义 Kernel、Triton 与底层性能调优 | `11-kernel-engineering-and-triton` | Triton block 级编程模型与内存指针 → RMSNorm／RoPE／融合 CrossEntropy 手写优化 → 软件流水线、双缓冲与 warp 分工 → Nsight Compute 指标拆解与数值验收 | 第 1、2、3 章 |
| 大规模集群调度、故障自愈与可靠性 | `12-cluster-reliability-and-scheduling` | 节点筛选与静默计算错误（SDC）→ 慢卡检测与 NCCL hang（Flight Recorder）→ 弹性容错与低开销重启 → 推理路由、自动扩缩容与算力成本建模 | 第 4、5、6、9 章 |

---

## 持续扩展的选题原则

1. **体系优先，不凑孤立小点**：任何新题必须先明确它属于哪一章、承接哪一节、指向哪一节；新领域先建章总览再开写第一节。
2. **前置充分，逐层推进**：不在前置基础缺失时跳跃讲前沿变体；若新题依赖某基础，优先补齐对应章节。
3. **工程价值导向**：每个问题必须直接影响容量、吞吐、延迟、数值正确性、成本或可靠性中的至少一项。
4. **勘误与版本演进**：已发布小节发现错误时直接补充勘误并同步更新 `review.md`；上游实现演进时标清版本差异，必要时在同章内新增进阶小节。
