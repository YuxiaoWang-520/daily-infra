# 参考资料与证据

主题：Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？检索时间：`2026-12-02T15:57:43+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 混布架构存在阶段干扰与并行策略耦合，PD 分离通过独立优化 `(TP, PP)` 与拓扑感知放置提升双 SLO 下的 Goodput | Zhong et al., *DistServe*（OSDI 2024, pp. 193–210, `arXiv:2401.09670`, Section 2–5） | [paper-notes.md](evidence/paper-notes.md) | 论文报告 4.4×—7.4× Goodput 提升基于论文评测模型与集群配置，非普适常数 |
| S2 | Prefill 与 Decode 适合异构硬件池；逐层零拷贝单边 RDMA 推送可隐藏长 Prompt 传输，但极短 Prompt 应回退串行传输 | Patel et al., *Splitwise*（ISCA 2024, DOI `10.1109/ISCA59077.2024.00019`, `arXiv:2311.18677`, Section 4–5） | [paper-notes.md](evidence/paper-notes.md) | 论文 ~5 ms H100 交接延迟依赖 400 Gbps IB + MSCCL++；本节 CPU 模型独立复现了短 Prompt 同步开销反超现象 |
| S3 | 长上下文生产服务会出现 P→D 反相负载振荡，需全局调度（Conductor）、Transfer Engine 与基于预测的提前拒绝 | Qin et al., *Mooncake*（USENIX FAST 2025 Best Paper, `arXiv:2407.00079`, Section 2–4） | [paper-notes.md](evidence/paper-notes.md) | 论文 525% 仿真吞吐与 75% 线上增量对应 Kimi 长上下文负载，不能外推至短对话 |
| S4 | vLLM V1 `KVConnectorBase_V1` 分离 Scheduler 侧与 Worker 侧钩子，并提供逐层钩子 `wait_for_layer_load`／`save_kv_layer` 及 CUDA Graph `PIECEWISE` 约束 | vLLM `16463f0`：`vllm/distributed/kv_transfer/kv_connector/v1/base.py#L182-L815`、`vllm/v1/core/sched/scheduler.py#L1185-L3726`、`vllm/model_executor/layers/attention/kv_transfer_utils.py#L15-L61`、`vllm/v1/worker/gpu/kv_connector.py#L153-L260` | [base.py-kv-connector-v1.txt](evidence/upstream/vllm/base.py-kv-connector-v1.txt)、[kv_transfer_utils.py-L1-L61.txt](evidence/upstream/vllm/kv_transfer_utils.py-L1-L61.txt)、[gpu-kv_connector.py-L153-L260.txt](evidence/upstream/vllm/gpu-kv_connector.py-L153-L260.txt)、[scheduler.py-kv-connector-hooks.txt](evidence/upstream/vllm/scheduler.py-kv-connector-hooks.txt) | 反映 `origin/main` 核验 commit 行为；`KVConnectorBase_V1.__init__` 仍标注为实验性 API |
| S5 | vLLM 的 `NixlPullConnector`／`NixlPushConnector` 将 `wait_for_layer_load` 与 `save_kv_layer` 实现为 `pass`（整请求异步传输），而 `LMCacheConnectorV1` 实现了逐层钩子 | vLLM `16463f0`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L332-L344`、`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py#L169-L212` | [nixl-connector.py-facades.txt](evidence/upstream/vllm/nixl-connector.py-facades.txt)、[lmcache_connector.py-layerwise.txt](evidence/upstream/vllm/lmcache_connector.py-layerwise.txt) | 核验于指定 commit；未来 NIXL 若引入逐层模式将改变该实现 |
| S6 | 异构 $TP_P \ne TP_D$ 下，NIXL 通过 `compute_tp_mapping` 与 `compute_head_offset` 计算源 rank、头偏移、GQA 副本去重与 `local_consumers` 释放计数 | vLLM `16463f0`：`vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py#L1-L175` | [nixl-tp_mapping.py-L1-L175.txt](evidence/upstream/vllm/nixl-tp_mapping.py-L1-L175.txt) | 适用于标准 Attention／MLA／SSM 混合组；不含自定义非均匀 head 切分 |
| S7 | NIXL 用默认 30 s 初始租约、5 s 心跳周期、20 s 续期增量（`on_new_request` 入队即启动）及 D 侧 5 s 裕度过期读门禁解决死块泄漏与脏读 | vLLM `16463f0`：`docs/design/nixl_kv_cache_lease.md#L1-L219`、`nixl/base_scheduler.py#L83-L89,L207-L265`、`nixl/utils.py#L76-L78`、`nixl/pull_scheduler.py#L253-L300`、`nixl/base_worker.py#L3687-L3742`、`nixl/pull_worker.py#L131-L206` | [nixl_kv_cache_lease.md-L1-L219.txt](evidence/upstream/vllm/nixl_kv_cache_lease.md-L1-L219.txt)、[nixl-base_scheduler.py-heartbeat.txt](evidence/upstream/vllm/nixl-base_scheduler.py-heartbeat.txt)、[nixl-utils.py-lease-ext.txt](evidence/upstream/vllm/nixl-utils.py-lease-ext.txt)、[nixl-pull_scheduler.py-L26-L300.txt](evidence/upstream/vllm/nixl-pull_scheduler.py-L26-L300.txt)、[nixl-base_worker.py-lease-heartbeat.txt](evidence/upstream/vllm/nixl-base_worker.py-lease-heartbeat.txt)、[nixl-pull_worker.py-stale-read.txt](evidence/upstream/vllm/nixl-pull_worker.py-stale-read.txt) | 假设双机单调时钟受 NTP／chrony 校频；不包含 P 重启复用同 engine_id 的场景 |
| S8 | NIXL Push 模式引入每 rank 后台线程 `nixl-push-writer`、D 侧 `PUSH_REG:<msgpack>` 注册与软看门狗，当前不支持双向回传或 `DCP > 1` | vLLM `16463f0`：`docs/design/nixl_kv_push_connector.md#L1-L100,L299-L385`、`nixl/push_scheduler.py#L54-L96,L271-L356`、`nixl/connector.py#L434-L437` | [nixl_kv_push_connector.md-design.txt](evidence/upstream/vllm/nixl_kv_push_connector.md-design.txt)、[nixl-push_scheduler.py-push-hooks.txt](evidence/upstream/vllm/nixl-push_scheduler.py-push-hooks.txt) | 核验于指定 commit；`transfer_mode` 默认仍为 `"pull"` |
| S9 | 70B GQA BF16 KV 精确为 `320 KiB/token`（4K = `1.25 GiB`，32K = `10.0 GiB`），两阶段流水闭式解、临界有效带宽 $B^*$、小 Prompt 反超、P:D 配比漂移与四阶租约对照可复算 | 本节纯标准库解析模型与离散事件仿真 + 16 项单元测试（普通与 `-O` 双模式）+ `mypy --strict` | [answers.py](code/answers.py)、[test_answers.py](code/test_answers.py)、[results.json](evidence/runs/cpu/results.json) | 属第一性原理解析计算与 CPU 状态机仿真，不能替代多机 GPU／RDMA 线上实测 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）
- **本次检查方式与只读原则**：父流程已预先拉取至 `.cache/upstream/vllm`；本节仅通过 `git -C .cache/upstream/vllm show <SHA>:<path>` 与 `git ls-tree`／`git grep` 只读检阅，未修改 `.cache/upstream/*`。
- **核验的默认分支**：`origin/main`（开发主干分支，非特定稳定发行 tag；正文已明确区分）
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`，提交标题 `[XPU][CI] Add authorized Intel CI commands for pull requests (#70991)`）
- **关键文件与固定 commit 源码永久链接**：
  - `KVConnectorBase_V1` 接口：[`vllm/distributed/kv_transfer/kv_connector/v1/base.py#L182-L815`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L182-L815)
  - 逐层 Attention 钩子装饰器：[`vllm/model_executor/layers/attention/kv_transfer_utils.py#L1-L61`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/attention/kv_transfer_utils.py#L1-L61)
  - GPU Worker 驱动逻辑：[`vllm/v1/worker/gpu/kv_connector.py#L153-L260`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/kv_connector.py#L153-L260)
  - 调度器调用点：[`vllm/v1/core/sched/scheduler.py#L1185-L1206`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/sched/scheduler.py#L1185-L1206)（及 `L1555-L1575`、`L1864-L1868`、`L3670-L3726`）
  - NIXL 门面与 Pull／Push 选择：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L1-L100`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L1-L100)（及 `L282-L356`、`L383-L473`）
  - NIXL 异构 TP 映射：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py#L1-L175`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py#L1-L175)
  - NIXL Pull 调度器与租约签发：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L26-L300`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L26-L300)
  - NIXL Push 调度器与看门狗：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py#L54-L96`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py#L54-L96)（及 `L271-L356`）
  - NIXL 基础调度器心跳入队与时长配置：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L53-L95`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L53-L95)（及 `L207-L265`）
  - NIXL 租约续期公式：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/utils.py#L70-L83`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/utils.py#L70-L83)
  - NIXL Worker 过期回收与心跳处理：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3680-L3743`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3680-L3743)
  - NIXL Pull Worker 过期读防护：[`vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L49-L206`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L49-L206)
  - NIXL 租约与 Push 官方设计文档：[`docs/design/nixl_kv_cache_lease.md`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/docs/design/nixl_kv_cache_lease.md)、[`docs/design/nixl_kv_push_connector.md`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/docs/design/nixl_kv_push_connector.md)
  - 对照逐层钩子实现（LMCache）：[`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py#L165-L213`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py#L165-L213)
- **本地归档与许可证**：全部 15 份原样代码／设计文档片段、SHA-256 元数据 [SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json) 及原版 Apache-2.0 许可证 [LICENSE](evidence/upstream/vllm/LICENSE) 均归档于 `evidence/upstream/vllm/`。

## 论文记录与阅读笔记

1. **DistServe**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang，*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*，USENIX OSDI ’24（2024 年 7 月 10—12 日，pp. 193–210），`arXiv:2401.09670`，访问日期 `2026-12-02`。
2. **Splitwise**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini，*Splitwise: Efficient Generative LLM Inference Using Phase Splitting*，ISCA 2024（2024 年 6 月），DOI `10.1109/ISCA59077.2024.00019`，`arXiv:2311.18677`，访问日期 `2026-12-02`。
3. **Mooncake**：Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu，*Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot*（arXiv 预印本初版题名 *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*），USENIX FAST ’25（2025 年 2 月 25—27 日，Erik Riedel Best Paper Award），`arXiv:2407.00079`，访问日期 `2026-12-02`。

完整章节定位、符号对照及论文与 vLLM 工程实现差异见 [evidence/paper-notes.md](evidence/paper-notes.md)。因版权与再分发约束，本地仅归档结构化阅读笔记，不存储论文原文 PDF。

## 可复现证据

- **图源**：[figures/pd-disaggregation-timeline.mmd](figures/pd-disaggregation-timeline.mmd)（与正文 Mermaid 时序图逐字一致）。
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)。
- **运行记录与输出**：
  - Ruff 与严格类型检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - 双模式单测：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - CPU 仿真导出：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- **文件完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)。
