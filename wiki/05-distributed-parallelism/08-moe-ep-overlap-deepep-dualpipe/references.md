# 参考资料与证据

主题：MoE 大规模 EP 的通信计算重叠：DeepEP 分层转发与 DualPipe 双向流水怎样隐藏跨机 AllToAll？

检索时间：`2026-12-04T11:02:18+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 跨机 EP 通信算比约 `1:1`，DualPipe 将 `F` 与 `B` 拆分并在正向／反向双端流水重叠 All-to-All 与 PP P2P，气泡公式为 `(PP/2 - 1)(F&B + B - 3W)`，参数 `2×`、激活 `PP + 1` | `arXiv:2412.19437v2` §3.2.1（Fig. 4, Fig. 5, Table 2）；`DualPipe` (`030ce432`) `README.md` L24–36、`dualpipe/dualpipe.py` L330–427 | [paper-notes.md](evidence/paper-notes.md)；[README.md-excerpt.txt](evidence/upstream/DualPipe/README.md-excerpt.txt)；[dualpipe.py-excerpt.txt](evidence/upstream/DualPipe/dualpipe.py-excerpt.txt) | 要求偶数 `PP`、偶数 `num_chunks >= 2*PP`；气泡公式在 `F = W = B - W` 且未计额外 SM 竞争时精确成立 |
| S2 | DualPipe 通过 `WeightGradStore` 将权重梯度 `W` 延迟入队／出队实现 ZeroBubble，并靠 `overlapped_forward_backward` 回调执行成对 `F&B` 重叠 | `DualPipe` (`030ce432`) `dualpipe/dualpipe.py` L121–184、L216–223；`dualpipe/utils.py` L8–35 | [dualpipe.py-excerpt.txt](evidence/upstream/DualPipe/dualpipe.py-excerpt.txt)；[utils.py-excerpt.txt](evidence/upstream/DualPipe/utils.py-excerpt.txt) | `DualPipe` 仓库仅提供调度骨架，真实模块需自行实现 `overlapped_forward_backward` |
| S3 | DeepSeek-V3 H800 集群 NVLink（~160 GB/s）约为 IB（~50 GB/s）的 `3.2×`；跨机 All-to-All 先经 IB 发到目标节点同轨卡，再经 NVLink 转发，仅用 20 SMs / 10 channels 并控制 L2 缓存干扰 | `arXiv:2412.19437v2` §3.2.2 | [paper-notes.md](evidence/paper-notes.md) | 实测带宽与 20 SMs 结论针对 DeepSeek-V3 H800 IB/NVLink 集群与论文期 NVSHMEM 实现 |
| S4 | `DeepEP` `main`（V2.6，`091d5083`）已移除 NVSHMEM，改用 NCCL Gin 设备端 RDMA 并统一至 `EPBuffer`；通过节点级与卡级 `ptx::deduplicate`、TMA+NVLink 转发、`channel_linked_list` 对称回放及 `warpgroup_reg_realloc`（40 vs 216 寄存器）实现分层 Dispatch/Combine | `DeepEP` (`091d5083`) `README.md` L7–48；`hybrid_dispatch.cuh` L106–250、L330–635；`hybrid_combine.cuh` L100–120、L230–395 | [hybrid_dispatch.cuh-excerpt.txt](evidence/upstream/DeepEP/hybrid_dispatch.cuh-excerpt.txt)；[hybrid_combine.cuh-excerpt.txt](evidence/upstream/DeepEP/hybrid_combine.cuh-excerpt.txt) | V2.6 明确需要 GPU SM 参与通信（不支持 zero-SM RDMA EP），`main` 演化状态不同于 V1 论文快照 |
| S5 | `EPBuffer` 通过 `get_theoretical_num_sms` 与 `get_theoretical_num_qps` 解析预算通信 SM 与 QP 数，并利用 `compute_stream`/`comm_stream`、`EventHandle` 与 `defer_epilogue` 隐藏 CPU 同步与拷贝 | `DeepEP` (`091d5083`) `deep_ep/buffers/ep.py` L27–63、L462–593；`csrc/buffers/ep.hpp` L147–200 | [ep.py-excerpt.txt](evidence/upstream/DeepEP/ep.py-excerpt.txt)；[ep.hpp-excerpt.txt](evidence/upstream/DeepEP/ep.hpp-excerpt.txt) | `get_theoretical_num_sms` 基于均衡路由期望推算，当前断言 `num_scaleout_topk == 0` |
| S6 | 推理侧 Prefill（EP32）使用两微批重叠 Attention/MoE 与分层 Dispatch/Combine；Decode（EP320）改用直接 IB 点对点 + IBGDA 并将 Attention 与 Dispatch+MoE+Combine 重叠 | `arXiv:2412.19437v2` §§3.4.1–3.4.2；`DeepEP` `figures/low-latency.png` | [paper-notes.md](evidence/paper-notes.md) | 推理端 IBGDA 低延迟后台模式对应 DeepSeek-V3 论文与 DeepEP V1；V2.6 统一接口下对应 `do_cpu_sync=False` 与直接模式 |

## 源码记录

### 1. deepseek-ai/DeepEP
- **官方仓库与远端 URL**：`https://github.com/deepseek-ai/DeepEP.git`
- **获取时间及 UTC offset**：`2026-12-04T11:02:18+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/deepseek-ai/DeepEP.git .cache/upstream/DeepEP`（成功）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`091d508330867de3e77c00c2c1afda14bb6e1219`
- **稳定版本／tag 与默认分支的关系**：浅克隆 `main` 分支（仓库 README 标注 V2.6 演进特性）；与 DeepSeek-V3 论文发布时期（V1 NVSHMEM）相比，当前 `main` 已重构成基于 NCCL Gin 的 V2.6 `EPBuffer` 体系
- **相关文件、函数、配置与实际执行路径**：
  - `deep_ep/buffers/ep.py`：`EPHandle`、`EPBuffer.get_theoretical_num_sms`、`EPBuffer.get_theoretical_num_qps`、`EPBuffer.dispatch`、`EPBuffer.combine`
  - `csrc/buffers/ep.hpp`：`EPBuffer::stream_control_prologue`、`EPBuffer::stream_control_epilogue`
  - `deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh`：`hybrid_dispatch_impl`（Notify / Scaleout / Forward warp 分工）
  - `deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh`：`hybrid_combine_impl`（`warpgroup_reg_realloc`、Scaleup 本地归约、Forward IB 回传）
- **固定 commit 的源码永久链接**：
  - <https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/buffers/ep.py>
  - <https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp>
  - <https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh>
  - <https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh>
- **本地归档片段、来源标注与许可证**：见 [evidence/upstream/DeepEP/](evidence/upstream/DeepEP/SOURCE_METADATA.json)，许可证为 [MIT License](evidence/upstream/DeepEP/LICENSE)。

### 2. deepseek-ai/DualPipe
- **官方仓库与远端 URL**：`https://github.com/deepseek-ai/DualPipe.git`
- **获取时间及 UTC offset**：`2026-12-04T11:02:18+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/deepseek-ai/DualPipe.git .cache/upstream/DualPipe`（成功）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`030ce4325f4ebeb437da4ebc6d00a70469dd58ae`
- **稳定版本／tag 与默认分支的关系**：`main` 默认分支（无额外 release tag），同时包含 `DualPipe` 与后续优化 `DualPipeV`
- **相关文件、函数、配置与实际执行路径**：
  - `dualpipe/dualpipe.py`：`DualPipe.step()`、`_forward_backward_compute_chunk`、`overlapped_forward_backward`
  - `dualpipe/utils.py`：`WeightGradStore`（`enabled`、`put`、`flush`、`pop`）
  - `dualpipe/dualpipev.py`：`DualPipeV`（V 形折半调度）
- **固定 commit 的源码永久链接**：
  - <https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipe.py>
  - <https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py>
  - <https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py>
- **本地归档片段、来源标注与许可证**：见 [evidence/upstream/DualPipe/](evidence/upstream/DualPipe/SOURCE_METADATA.json)，许可证为 [MIT License](evidence/upstream/DualPipe/LICENSE)。

## 论文记录与阅读笔记

- **题名、作者与原始发布日期**：*DeepSeek-V3 Technical Report*，DeepSeek-AI，v1 发布于 2024-12-27，v2 更新于 2025-02-18
- **版本与 DOI／arXiv ID／官方链接**：`arXiv:2412.19437v2`，<https://arxiv.org/abs/2412.19437>
- **访问日期**：`2026-12-04T11:02:18+08:00`
- **实际阅读的章节、公式、图或算法编号**：§3.2.1（Fig. 4、Fig. 5、Table 2）、§3.2.2、§3.4.1、§3.4.2
- **核心假设与符号解释**：`PP` 为偶数级数；`F`、`B`、`W`、`F&B` 分别为前向、完整反向、权重梯度反向及重叠前反向耗时；`B = B_input + W`；集群 NVLink/IB 带宽比为 `160 / 50 = 3.2`。
- **与代码的对应关系及差异**：论文 Table 2 气泡公式与 `DualPipe.step()` 8 阶段完全一致（在 `F = W = B - W` 平衡前提下精确相等）；论文 §3.2.2 的 20 SMs / NVSHMEM 设计在当前 `DeepEP` `main`（V2.6）中已重构为 NCCL Gin + `EPBuffer` 解析 SM 预算。
- **本地论文笔记与原文位置**：[paper-notes.md](evidence/paper-notes.md)（全文缓存位于 `.cache/upstream/papers/deepseek-v3/`）。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查原始日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
