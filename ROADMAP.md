# 选题路线与连载规划

本仓库采用**“先立章纲、按章连载、总分收束”**的教科书推进方式，避免每天跨领域零散选题：

1. **开启新专题章前**，先在 `wiki/<CC>-<chapter-slug>/README.md` 建立章总览，规划 4—8 节循序渐进的目录树与前置依赖。
2. **工作日日更优先连续推进当前活跃章**，每天攻克一节并同步更新章总览、上下节导航、`wiki/index.md` 和 `wiki/changelog.md`。
3. **一章闭环后**，补齐章总览里的横向对比总结，再切换至下一活跃章或补齐已有章节的扩展小节。

---

## 当前活跃连载章

### [第 8 章：模型量化原理、算法与工程落地](wiki/08-quantization/README.md)（`0 / 6` 节已发布）

> 目标：沿着“数值网格 → 离群值与校准算法 → W4A16／FP8 硬件路径 → 量化 GEMM 算子 → KV Cache 与推理落地”完整打通量化体系。

| 顺序 | 节号 | 拟定主问题 | 绑定的工程场景 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | `08.01` | 量化怎样把连续浮点数映射到低比特网格，量化粒度与截断范围如何影响误差？ | 仿射／对称量化、`scale`／`zero_point`、per-tensor／channel／group 与舍入误差 | **下一篇候选** |
| 2 | `08.02` | 为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？ | 离群通道、SmoothQuant 与旋转变换（QuaRot／SpinQuant） | 规划中 |
| 3 | `08.03` | W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？ | Decode 带宽瓶颈、二阶误差补偿（GPTQ）与激活感知缩放（AWQ） | 规划中 |
| 4 | `08.04` | FP8（E4M3／E5M2）与 INT8 有何区别，延迟缩放、动态缩放与块级缩放怎样影响硬件执行？ | FP8 浮点网格、缩放粒度、Tensor Core 路径与推理／训练差异 | 规划中 |
| 5 | `08.05` | 为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？ | W4A16 在线反量化融合、Marlin／CUTLASS 权重重排与算术强度拐点 | 规划中 |
| 6 | `08.06` | KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？ | FP8／INT8 KV 量化、PagedAttention 集成与端到端质量／SLO 验收 | 规划中 |

---

## 已成形的基础与核心章节（第 1—7 章，共 38 篇）

| 章节 | 章总览入口 | 已发布／规划 | 核心覆盖主线 |
| --- | --- | --- | --- |
| 第 1 章 | [张量布局与数值表示](wiki/01-tensor-and-numerics/README.md) | 3／3 | `shape`／`stride`／连续性 → 广播零 stride 与物化 → FP32／BF16／FP16 范围与误差 |
| 第 2 章 | [GPU 执行模型与核心算子](wiki/02-gpu-and-kernels/README.md) | 7／7 | Roofline → SIMT 映射 → 异步计时 → GEMM 分块 → Tensor Core → 算子融合 → FlashAttention |
| 第 3 章 | [编译、运行时与显存管理](wiki/03-compiler-runtime-and-memory/README.md) | 3／3 | CUDA Graph → `torch.compile` guards → CUDA caching allocator（衔接[训练代码到芯片全景](knowledge/2026/11/2026-11-16-training-code-to-silicon/README.md)） |
| 第 4 章 | [大模型推理引擎与服务调度](wiki/04-inference-serving/README.md) | 6／9 | Prefill／Decode → KV 容量与 GQA → Paged KV → Continuous Batching → Chunked Prefill → Prefix Caching（待续：压测、PD 分离、投机解码） |
| 第 5 章 | [分布式并行与集合通信](wiki/05-distributed-parallelism/README.md) | 7／7 | DDP → AllReduce 环／树与拓扑 → FSDP／ZeRO → TP → PP → CP → MoE／EP AllToAll |
| 第 6 章 | [训练显存、容错恢复与性能观测](wiki/06-training-memory-and-reliability/README.md) | 5／5 | 训练显存账本 → 激活重算 → Checkpoint 恢复 → 异步 Checkpoint → Profiler 时间轴 |
| 第 7 章 | [训练数据流、混合精度与优化动力学](wiki/07-training-data-and-optimization/README.md) | 7／7 | DataLoader → 分片 Shuffle → Sequence Packing → AMP 跳步 → AdamW → 全局梯度裁剪 → LR 时钟 |

---

## 后续专题章与已有章扩展储备

第 8 章闭环后，可按工程优先级依次开启以下扩展或新章：

| 方向 | 归属位置 | 核心问题链 | 所需基础 |
| --- | --- | --- | --- |
| 推理服务进阶（压测、PD 分离、投机解码） | 续写 [第 4 章](wiki/04-inference-serving/README.md)（`04.07`—`04.09`） | 开环 vs 闭环压测与 SLO 容量规划 → Prefill／Decode 分离与 KV 传输 → 投机解码无损校验 | 第 2、4、5 章 |
| 集群网络与 RDMA 通信 | 新开第 9 章 `09-networking-and-rdma` | PCIe／NVLink／RoCE／IB 拓扑 → RDMA 零拷贝与 QP 队列 → 拥塞控制（PFC／ECN）与 NCCL 调优 | 第 5、6 章 |
| 后训练与强化学习系统（RLHF／GRPO Infra） | 新开第 10 章 `10-post-training-and-rl-infra` | Rollout 推理与训练引擎协同 → 权重同步与显存卸载 → 异步轨迹采样与长尾生成调度 | 第 4、5、6、7 章 |
| 集群调度、故障自愈与算力成本 | 新开第 11 章 `11-cluster-scheduling-and-reliability` | 节点筛选与静默计算错误（SDC）→ 慢卡检测与弹性容错训练 → 推理自动扩缩容与成本建模 | 第 4、5、6 章 |

---

## 持续扩展的选题原则

1. **体系优先，不凑孤立小点**：任何新题必须先明确它属于哪一章、承接哪一节、指向哪一节；新领域先建章总览再开写第一节。
2. **前置充分，逐层推进**：不在前置基础缺失时跳跃讲前沿变体；若新题依赖某基础，优先补齐对应章节。
3. **工程价值导向**：每个问题必须直接影响容量、吞吐、延迟、数值正确性、成本或可靠性中的至少一项。
4. **勘误与版本演进**：已发布小节发现错误时直接补充勘误并同步更新 `review.md`；上游实现演进时标清版本差异，必要时在同章内新增进阶小节。
