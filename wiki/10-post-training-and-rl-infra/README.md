---
chapter: "10-post-training-and-rl-infra"
title: "第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）"
status: active
published_sections: 4
planned_sections: 0
---

# 第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）

> 上一章：[第 9 章：集群互联、RDMA 网络与集合通信调优](../09-networking-and-rdma/README.md) ｜ [返回全书总目录](../index.md) ｜ 下一章：[第 11 章：自定义 Kernel、Triton 与底层性能调优](../11-kernel-engineering-and-triton/README.md)

## 本章核心问题

在 [第 5 章](../05-distributed-parallelism/README.md) 至 [第 7 章](../07-training-data-and-optimization/README.md) 的预训练与 SFT 范式里，整个集群只需要运行同一个训练引擎，数据流是静态且单向的（读样本 → 前向 → 反向 → 更新）。一旦进入 **RLHF／PPO／GRPO** 等在线强化学习后训练阶段，训练数据本身要由当前策略实时自回归采样（Rollout）生成，再用奖励模型或规则验证器打分、计算参考策略 KL 与优势函数，最后才进入策略更新。同一套集群被迫同时运行高并发低延迟推理引擎（vLLM／SGLang）与高吞吐分布式训练引擎（FSDP／Megatron），由此引爆四个独有的系统工程矛盾：

1. **多角色状态爆炸**：从 SFT、DPO 到 PPO 与 GRPO，Actor、Rollout、Critic、Reference、Reward Model 各占多少静态显存与步内算力？为什么 GRPO 去掉 Critic 却反而把 Rollout 长尾和 KV Cache 压力推到极限？
2. **资源拓扑与显存切换**：Rollout 与训练引擎应该**共置（Colocated）**在同一批 GPU 上靠卸载切换复用硬件，还是**分离（Disaggregated）**到两个子集群？CUDA VMM `sleep(level=1/2)`、两阶段 `wake_up` 与动态借卡如何决定拐点？
3. **跨引擎异构权重同步**：每次策略更新后，训练引擎按 `TP × PP × FSDP` 分片并交错存储的几十 GB 权重，怎样重排为推理引擎的 `TP_rollout` 融合张量布局并通过分桶流水线高速广播？
4. **长尾 Rollout 与异步陈旧度**：少数几条超长思维链（Long-CoT）就能让整个同步 RL 步空等 50% 以上时间；Partial Rollout 与有界陈旧度异步流水线怎样挽回吞吐，同时用 TIS／IcePop 等离策略纠偏守住收敛稳定性？

## 知识地图与学习顺序

```mermaid
flowchart LR
  S1["10.01 后训练范式演进：SFT / DPO 到 PPO / GRPO 多角色系统架构"] --> S2["10.02 资源编排与显存卸载：Colocated vs Disaggregated 与 VMM 切换"]
  S2 --> S3["10.03 跨引擎权重同步：3D 重分片、QKV 布局转换与分桶流水线"]
  S1 --> S4["10.04 长尾轨迹与异步 RL：Partial Rollout、有界陈旧度与 TIS / IcePop"]
  S2 --> S4
  S3 --> S4
```

## 本章小节

| 节号 | 状态 | 核心问题与正文 | 关键主题 | 前置要求 |
| --- | --- | --- | --- | --- |
| `10.01` | 已发布 | [从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？](01-sft-dpo-ppo-grpo-system-architecture/README.md) | SFT／DPO／PPO／GRPO 角色账本、`16P`/`2P` 显存建模、GAE／GRPO／Dual-Clip、`k3` KL 与长尾步内瓶颈 | `04.01`、`05.03`、`06.01`、`07.03` |
| `10.02` | 已发布 | [RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？](02-colocated-vs-disaggregated-offloading/README.md) | Colocated vs Disaggregated、`sleep(level=1/2)` 与 CUDA VMM、两阶段 `wake_up`、Cauchy-Schwarz 配比与动态借卡 | `03.03`、`04.03`、`06.01`、`10.01` |
| `10.03` | 已发布 | [每次参数更新后，训练引擎分片权重怎样高效同步给不同并行度的 Rollout 推理引擎？](03-weight-sync-resharding-training-to-rollout/README.md) | `TP × PP × FSDP → TP_rollout` 2D 映射、Megatron GQA QKV 布局重排、FP32→BF16 分桶双缓冲流水线与子组通信 | `05.03`—`05.05`、`10.02` |
| `10.04` | 已发布 | [为什么在线 RL 经常大部分时间卡在少数长尾样本生成，异步流水线与 off-policy 策略陈旧度如何权衡？](04-long-tail-rollout-async-rl-pipeline/README.md) | 同步栅栏长尾空等、Partial Rollout 断点续采、有界陈旧度（`wait`/`drop`）与解耦 PPO／TIS／IcePop 纠偏 | `04.04`、`10.01`—`10.03` |

## 本章后训练系统核心选型对照总表

| 系统决策维度 | 代表方案 | 核心收益 | 代价与失效边界 | 对应小节 |
| --- | --- | --- | --- | --- |
| 算法范式与角色精简 | PPO（4 模型）→ 规则验证 GRPO（去掉 Critic 与神经网络 RM） | 静态训练状态显存从 `36P` 降至 `18P`（单卡压力减半），无需训 Critic | 每条 Prompt 采样 $G$ 条轨迹，放大 Rollout KV Cache 压力与长尾步时占比 | `10.01` |
| 引擎部署与显存切换 | Colocated（`sleep(level=2)` + 两阶段 `wake_up`）vs Disaggregated + 动态借卡 | Colocated 集群利用率高、天然抗响应长度漂移；Disaggregated 消除切换开销并允许全异步流水 | `sleep(level=1)` 易撑爆宿主机内存；静态分离配比在训练中后期响应变长时会严重失衡，需动态借卡或弹性重配 | `10.02` |
| 跨引擎权重同步 | 离线磁盘落盘 → 全量 AllGather → 分桶流水线直传（子组聚合 + BF16 广播） | 同步延迟从分钟级压至秒级，峰值额外显存被控制在 `2 × bucket_size` | 必须严格对齐 Megatron／HF／vLLM 的 QKV 与 Gate-Up 切片布局，否则推理输出静默错乱 | `10.03` |
| 长尾缓解与异步程度 | 同步栅栏 → 过采样截断 → Partial Rollout → 有界陈旧度异步（`max_staleness`） | 消除 40%—65% 长尾空等气泡，显著抬高有效生成与训练吞吐 | 引入策略陈旧度与混合策略轨迹，需用解耦 PPO + TIS／IcePop 控制重要性采样方差，且严禁无界陈旧度导致策略崩溃 | `10.04` |

## 跨章衔接

- **上承**：整合了 [第 4 章：推理引擎与服务调度](../04-inference-serving/README.md) 的 KV Cache 与连续批处理、[第 5 章](../05-distributed-parallelism/README.md) 的 3D 并行切分、[第 6 章](../06-training-memory-and-reliability/README.md) 的训练显存账本，以及 [第 9 章](../09-networking-and-rdma/README.md) 的 NVLink／RDMA 权重同步物理带宽边界。
- **下启**：后训练中 Fused Linear CrossEntropy、RMSNorm／RoPE 等算子级优化衔接 [第 11 章：自定义 Kernel、Triton 与底层性能调优](../11-kernel-engineering-and-triton/README.md)（重点 `11.02`）；万卡级 RL 与训练作业的慢卡／Hang 诊断及容错调度衔接 [第 12 章：大规模集群调度、故障自愈与可靠性](../12-cluster-reliability-and-scheduling/README.md)。
