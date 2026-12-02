# 参考资料与证据

主题：NCCL 怎样探测拓扑并选择 Ring／Tree／NVLS 与 LL／Simple 协议，跨机带宽掉速时怎么定位调优？
检索时间：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | `nccl-tests` 中 `algbw = S/t`，`busbw` 系数为 AllReduce $\frac{2(n-1)}{n}$、AllGather／ReduceScatter／AllToAll $\frac{n-1}{n}$、Broadcast／Reduce $1$ | NVIDIA `nccl-tests` [`doc/PERFORMANCE.md`](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 基准口径规范；跨机异构拓扑下 `AllReduce` 对齐整机聚合 NIC、`AllToAll` 对齐单卡 NIC |
| S2 | 双二叉树通过互补角色（树 1 内部节点在树 2 为叶子）同时获得 $O(\log N)$ 跳数延迟与满全双工带宽 | Sanders, Speck & Träff (2009), *Parallel Computing* 35(12): 581–594, DOI [`10.1016/j.parco.2009.09.001`](https://doi.org/10.1016/j.parco.2009.09.001) | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 论文假设扁平同构全双工网络；NCCL 在机内改用 NVLink 链、机间建双树 |
| S3 | NCCL 通过偶数镜像 `nranks - 1 - rank` 与奇数右移 1 位实现双二叉树 `ncclGetDtree` | `NVIDIA/nccl` `v2.32.7-1` (`351f33fd`), [`src/graph/trees.cc#L32-L112`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc#L32-L112) | [`evidence/upstream/nccl/trees.cc-L1-L112.txt`](evidence/upstream/nccl/trees.cc-L1-L112.txt) | 核验于 `v2.32.7-1` |
| S4 | NCCL 初始化按拓扑 XML 探测、路径分级（`LOC..SYS..DIS`）、GDR 距离判定（默认 `PATH_PXB`/`PATH_P2C`）与通道图搜索顺序执行 | `NVIDIA/nccl` `v2.32.7-1`, [`src/init.cc#L1443-L1528`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L1443-L1528), [`src/include/graph.h#L119-L173`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L119-L173), [`src/graph/paths.cc#L487-L579`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L487-L579), [`src/graph/search.cc#L1245-L1527`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L1245-L1527) | [`init.cc-L1443-L1528.txt`](evidence/upstream/nccl/init.cc-L1443-L1528.txt), [`graph.h-L119-L222.txt`](evidence/upstream/nccl/graph.h-L119-L222.txt), [`paths.cc-L487-L579.txt`](evidence/upstream/nccl/paths.cc-L487-L579.txt), [`search.cc-L1245-L1527.txt`](evidence/upstream/nccl/search.cc-L1245-L1527.txt) | 核验于 `v2.32.7-1` |
| S5 | NCCL `v2.32.7-1` 将历史 `src/graph/tuning.cc` 重构为 `src/tuning/`；协议载荷效率为 `LL=0.5`、`LL128=120/128`、`Simple=1.0`，预测耗时 $T = \text{lat} + \text{nBytes}/(1000\cdot\text{bw})$ 并于 launch 期择优 | `NVIDIA/nccl` `v2.32.7-1`, [`src/tuning/model.h#L30-L42`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/model.h#L30-L42), [`src/tuning/cost_model.cc#L123-L275`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/cost_model.cc#L123-L275), [`src/tuning/ring.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc#L21-L142), [`src/tuning/tree.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tree.cc#L11-L84), [`src/tuning/nvls.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/nvls.cc#L12-L168), [`src/tuning/tuning_general.cc#L18-L73`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning_general.cc#L18-L73), [`src/tuning/tuning.cc#L42-L241`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning.cc#L42-L241), [`src/enqueue/task_prep/task_pretuning.cc#L24-L87`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/task_prep/task_pretuning.cc#L24-L87), [`src/enqueue/enqueue.cc#L2260-L2295`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L2260-L2295) | [`model.h-L30-L42.txt`](evidence/upstream/nccl/model.h-L30-L42.txt), [`cost_model.cc-L123-L275.txt`](evidence/upstream/nccl/cost_model.cc-L123-L275.txt), [`ring.cc-L21-L142.txt`](evidence/upstream/nccl/ring.cc-L21-L142.txt), [`tree.cc-L11-L84.txt`](evidence/upstream/nccl/tree.cc-L11-L84.txt), [`nvls.cc-L12-L168.txt`](evidence/upstream/nccl/nvls.cc-L12-L168.txt), [`tuning_general.cc-L18-L73.txt`](evidence/upstream/nccl/tuning_general.cc-L18-L73.txt), [`tuning.cc-L42-L241.txt`](evidence/upstream/nccl/tuning.cc-L42-L241.txt), [`task_pretuning.cc-L24-L87.txt`](evidence/upstream/nccl/task_pretuning.cc-L24-L87.txt), [`enqueue.cc-L2260-L2295.txt`](evidence/upstream/nccl/enqueue.cc-L2260-L2295.txt) | 核验于 `v2.32.7-1`；练习一代价模型省略了 `treeCorrectionFactor` 与对称内核 `sym_model` |
| S6 | `LL` 以 16B `ncclLLFifoLine`（4B data + 4B flag）免独立 fence；`LL128` 以 128B 行（120B data + 8B flag）依赖 `intraType <= PATH_NVB`；`Simple` 显式调用 `fence_acq_rel_sys()` 后推进 `connStepPtr` | `NVIDIA/nccl` `v2.32.7-1`, [`ll__types.h`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/impl/ll__types.h), [`ll128__types.h`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/impl/ll128__types.h), [`prims_ll.h#L102-L153`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h#L102-L153), [`prims_simple.h#L167-L176`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L167-L176) | [`evidence/upstream/nccl/protocols-ll-ll128-simple.txt`](evidence/upstream/nccl/protocols-ll-ll128-simple.txt) | 核验于 `v2.32.7-1` |
| S7 | `NCCL_DEBUG=INFO` 网络通道日志打印 `Using network <IB/Socket>` 与 `Channel ... via NET/<name>/<dev>[/GDRDMA]`，单条通道缺 GDR 即置 `comm->useGdr = 0` | `NVIDIA/nccl` `v2.32.7-1`, [`src/transport/net.cc#L322-L400`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L322-L400), [`src/init.cc#L559`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L559) | [`evidence/upstream/nccl/net.cc-L322-L400.txt`](evidence/upstream/nccl/net.cc-L322-L400.txt) | 核验于 `v2.32.7-1` |
| S8 | `NCCL_ALGO`、`NCCL_PROTO`、`NCCL_MIN_NCHANNELS`/`MAX_NCHANNELS`、`NCCL_DEBUG`/`SUBSYS`、`NCCL_TOPO_DUMP_FILE` 与 `NCCL_NET_GDR_LEVEL` 语义及强开 `LL128` 的数据损坏警告 | NVIDIA NCCL User Guide — [Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 查阅日期 `2026-12-02` |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/NVIDIA/nccl.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（由宿主上游缓存 `.cache/upstream/nccl` 预拉取，本节仅执行只读 `git show` 提取）
- **核验的默认分支**：`origin/master`
- **完整 commit SHA**：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（提交日期 `2026-11-23 16:38:49 -0800`，提交标题：`Merge v2.32.7-1 release into master`）
- **稳定版本／tag 与默认分支的关系**：该 commit 直接指向正式发布 tag **`v2.32.7-1`**，即默认分支与当日最新稳定发布版一致。
- **相关文件、函数与实际执行路径**：
  - 拓扑与通道图：`src/init.cc` (`ncclTopoGetSystem` → `ncclTopoComputePaths` → `ncclTopoCompute`), `src/graph/paths.cc` (`ncclTopoCheckGdr`), `src/graph/search.cc` (`ncclTopoCompute`, `ncclTopoPrintGraph`), `src/graph/trees.cc` (`ncclGetBtree`, `ncclGetDtree`), `src/graph/connect.cc` (`ncclMinNchannels`, `ncclMaxNchannels`)
  - 代价模型与 Launch 选型：`src/tuning/tuning.cc` (`ncclTuningInit`, `ncclTuningCompute`, `ncclTuningSelectBestTuning`), `src/tuning/cost_model.cc` (`isLL128Enabled`, `ncclTunerConstantsDefaults`, `parseList`), `src/tuning/model.h` (`nvlsEfficiency`, `ncclTuningProtoBWFactor`), `src/tuning/ring.cc`, `src/tuning/tree.cc`, `src/tuning/nvls.cc`, `src/tuning/tuning_general.cc` (`ncclTuningGetNsteps`, `ncclTuningGetTime`), `src/enqueue/task_prep/task_pretuning.cc` (`fillCollTuningInput`), `src/enqueue/enqueue.cc`
  - 协议设备原语与网络日志：`src/include/nccl_device/impl/ll__types.h`, `src/include/nccl_device/impl/ll128__types.h`, `src/device/prims_ll.h`, `src/device/prims_simple.h`, `src/transport/net.cc`
- **固定 commit 源码永久链接**：见上表 S3–S7 及 [`evidence/upstream/nccl/SOURCE_METADATA.json`](evidence/upstream/nccl/SOURCE_METADATA.json)。
- **本地归档片段与许可证**：16 份带行号的原文摘录、元数据清单 [`SOURCE_METADATA.json`](evidence/upstream/nccl/SOURCE_METADATA.json) 与上游完整许可证 [`LICENSE.txt`](evidence/upstream/nccl/LICENSE.txt)（Apache-2.0，含部分 BSD-3-Clause 声明）。

## 论文记录与阅读笔记

- **题名、作者与原始发布日期**：*Two-tree algorithms for full bandwidth broadcast, reduction and scan* — Peter Sanders, Jochen Speck, Jesper Larsson Träff，发表于 *Parallel Computing* Vol. 35, Issue 12，2009 年 12 月，pp. 581–594。
- **DOI／官方链接**：`https://doi.org/10.1016/j.parco.2009.09.001`
- **访问日期**：`2026-12-02`
- **核心假设、实现对应与差异**：详见 [`evidence/paper-notes.md`](evidence/paper-notes.md)。因 Elsevier 期刊版权限制未直接归档 PDF 原文，归档了结构化阅读笔记及与 NCCL `src/graph/trees.cc` 的逐项对照。

## 官方文档与其他资料

1. **NVIDIA `nccl-tests` — `doc/PERFORMANCE.md`**：`https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md`（访问日期 `2026-12-02`），支撑 `algbw`/`busbw` 精确折算系数；阅读笔记见 [`evidence/paper-notes.md`](evidence/paper-notes.md)。
2. **NVIDIA NCCL User Guide — Environment Variables**：`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html`（访问日期 `2026-12-02`），支撑环境变量语义、NVLS 控制项与强开 `LL128` 风险警告。
3. **NVIDIA Technical Blog — *Massively Scale Your Deep Learning Training with NCCL 2.4***：`https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/`（访问日期 `2026-12-02`），辅助说明 NCCL 2.4 引入双二叉树的背景动机。

## 可复现证据

- **代码与测试**：[`code/exercises.py`](code/exercises.py)、[`code/answers.py`](code/answers.py)、[`code/test_answers.py`](code/test_answers.py)、[`code/run_answers.py`](code/run_answers.py)（纯 Python 3.12 标准库，无第三方依赖）。
- **静态检查与 CPU 运行原始记录**：
  - [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt) · [`evidence/runs/ruff-format.txt`](evidence/runs/ruff-format.txt) · [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)
  - [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) · [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)
  - [`evidence/runs/cli.txt`](evidence/runs/cli.txt) · [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)
- **完整性校验清单**：[`evidence/SHA256SUMS`](evidence/SHA256SUMS)。
