# 参考资料与证据

主题：训练长上下文通信、显存碎片与异步 Checkpoint 联合调优（Ulysses／Ring CP 与 `expandable_segments`、异步落盘内存峰值协同优化）。
检索时间：`2026-12-28T11:05:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Ulysses CP 通过 `AllToAll` 将序列分片转为头分片（每链路前向+反向通信量 `4Nh/P`），但在 GQA 下若 `n_kv_heads < TP * CP`，`UlyssesInnerAttention` 必须先 `repeat_interleave` 复制 KV 头且要求 `context_parallel_load_balancer=None` | `arXiv:2309.14509v2` `§3.1–§3.2`；`pytorch/torchtitan` `main@e57a7673` `cp_attention.py:474-543`、`validation.py:352-426` | [paper-notes.md](evidence/paper-notes.md)、[cp_attention.lines.txt](evidence/upstream/torchtitan/cp_attention.lines.txt)、[validation.lines.txt](evidence/upstream/torchtitan/validation.lines.txt) | 要求 `n_heads % (TP*CP) == 0` 且不兼容因果动态重排；NCCL `< 2.32.3` 需设 `NCCL_GRAPH_REGISTER=0`（`distributed/utils.py:458-484`） |
| S2 | USP 2D 混合网格（$P_{\text{CP}} = P_u \times P_r$）先做组内 `AllToAll` 再做环向 `Ring` 通信，并用 `2P_r` 头尾对称重排消除因果注意力的三角计算偏斜 | `arXiv:2405.07719v5` `§3` Algorithm 1–2 & Table 2；`pytorch/torchtitan` `main@e57a7673` `context_parallel.py:83-119`、`cp_attention.py:87-233` | [paper-notes.md](evidence/paper-notes.md)、[cp_attention.lines.txt](evidence/upstream/torchtitan/cp_attention.lines.txt) | TorchTitan 当前主干将 `AllGatherKV`（含 `HeadTail`/`PTRR`）与 `Ulysses` 作为独立可切换后端，尚未提供单一融合算子 |
| S3 | `expandable_segments:True` 用 `cuMemAddressReserve` 按每 stream 约 `9/8 × totalGlobalMem` 预留虚拟地址，并按 `2 MiB`（small）／`20 MiB`（large）`CUmemGenericAllocationHandle` 物理粒度按需 `cuMemMap`／`cuMemUnmap` | `pytorch/pytorch` `main@89bd66b2` `CUDACachingAllocator.cpp:378-493, 526-710, 3976-4100, 4998-5100` | [CUDACachingAllocator_expandable.lines.txt](evidence/upstream/pytorch/CUDACachingAllocator_expandable.lines.txt) | 单物理句柄不可拆分，20 MiB 页内只要有 1 B 活跃或延迟释放块就整页无法 `unmap`；单次分配不可跨 segment；多 stream 会线性放大 VSZ 预留 |
| S4 | TorchTitan 训练默认启用 `PYTORCH_ALLOC_CONF=expandable_segments:True`，并通过 `GarbageCollector`（默认 `gc_freq=50`）清理 Python 引用循环释放滞留 CUDA 张量 | `pytorch/torchtitan` `main@e57a7673` `run_train.sh:46-55`、`garbage_collector.py:21-84`、`dcp.py:446-485` | [run_train_alloc_conf.lines.txt](evidence/upstream/torchtitan/run_train_alloc_conf.lines.txt)、[garbage_collector.lines.txt](evidence/upstream/torchtitan/garbage_collector.lines.txt)、[dcp_async.lines.txt](evidence/upstream/torchtitan/dcp_async.lines.txt) | 禁用自动 GC 后，长上下文循环引用释放延迟至下一轮 `gc_freq` 或检查点保存前显式 `collect()` |
| S5 | PyTorch DCP `async_save` 配合 `DefaultStager(pin_memory=True, share_memory=True)` 将状态复制到 CPU Pinned Shared Memory（`/dev/shm`），并用 `WeakIdKeyDictionary` 缓存复用；`staging_stream` 必须显式 `wait_stream(current_stream())` | `pytorch/pytorch` `main@89bd66b2` `_state_dict_stager.py:14-184, 193-278`、`staging.py:127-250`、`state_dict_saver.py:220-396`；`pytorch/torchtitan` `dcp.py:446-567` | [StateDictStager.lines.txt](evidence/upstream/pytorch/StateDictStager.lines.txt)、[staging.lines.txt](evidence/upstream/pytorch/staging.lines.txt)、[state_dict_saver.lines.txt](evidence/upstream/pytorch/state_dict_saver.lines.txt)、[dcp_async.lines.txt](evidence/upstream/torchtitan/dcp_async.lines.txt) | 若无 CUDA 设备，`StateDictStager` 会忽略 `pin_memory`；进程隔离由 `AsyncCheckpointerType.PROCESS` 通过共享内存 IPC 实现 |
| S6 | PyTorch Host Pinned Allocator 默认将分配向上舍入至 2 的幂次，会令大张量主机内存翻倍；配置 `pinned_max_round_threshold_mb:1` 后超过 1 MB 的 pinned 分配按精确大小分配 | `pytorch/torchtitan` `main@e57a7673` `CPU_OFFLOADED_MOMENTS.md:16-48`；`arXiv:2407.20143` `§4.2–§4.4`（Pinned Pool + `/dev/shm` 与 NCCL 规划防 OOM） | [pinned_round_threshold.lines.txt](evidence/upstream/torchtitan/pinned_round_threshold.lines.txt)、[paper-notes.md](evidence/paper-notes.md) | 该阈值依赖 PyTorch HostCachingAllocator 配置，未设时仍按 2 的幂次对齐；异步保存若产生背压需叠加并发槽位评估 |

## 源码记录

### 1. PyTorch (`pytorch/pytorch`)

- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **获取时间及 UTC offset**：`2026-12-28T11:02:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/pytorch fetch --depth 1 origin main` 后 `checkout --detach origin/main` 并扩展 sparse-checkout 路径（`c10/cuda/CUDACachingAllocator.cpp`、`torch/distributed/checkpoint`、`torch/distributed/tensor/experimental`），更新至 `89bd66b2421a0b09c2278b281da9b8e84cfa9aa0`。
- **核验的默认分支**：`main`
- **完整 commit SHA**：`89bd66b2421a0b09c2278b281da9b8e84cfa9aa0`
- **稳定版本／tag 与默认分支的关系**：远端最新非 RC 稳定 tag 为 `v2.16.0`（`27e20e8715c941909a0fabc8d9efb408936a04b`），本机 `ai-infra` 环境实测安装版本为 `PyTorch 2.15.0` CPU；源码分析固定于 `main@89bd66b2`，其中 `StateDictStager`、`_templated_ring_attention` 等逻辑已在 `2.15.0` 本机探针与 `main` 逐行核对。
- **固定 commit 源码永久链接**：
  - [CUDACachingAllocator.cpp @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/c10/cuda/CUDACachingAllocator.cpp)
  - [_state_dict_stager.py @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/checkpoint/_state_dict_stager.py)
  - [staging.py @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/checkpoint/staging.py)
  - [state_dict_saver.py @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/checkpoint/state_dict_saver.py)
  - [_context_parallel/_attention.py @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/tensor/experimental/_context_parallel/_attention.py)
- **许可证**：BSD-style License，见 [LICENSE](evidence/upstream/pytorch/LICENSE) 与 [SOURCE_METADATA.json](evidence/upstream/pytorch/SOURCE_METADATA.json)。

### 2. TorchTitan (`pytorch/torchtitan`)

- **官方仓库与远端 URL**：`https://github.com/pytorch/torchtitan.git`
- **获取时间及 UTC offset**：`2026-12-28T11:02:56+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/pytorch/torchtitan.git .cache/upstream/torchtitan`
- **核验的默认分支**：`main`
- **完整 commit SHA**：`e57a7673ce03815fcf08097672f6d70590c522dc`
- **稳定版本／tag 与默认分支的关系**：最新 release tag 为 `v0.5.0`（`cfd0d6e12a137fd36175b5fa3a69d240705894da`）；本篇引用配置、Ulysses/AllGatherKV 校验与 `CheckpointManager` 逻辑均取自已固定 commit 的 `main@e57a7673`。
- **固定 commit 源码永久链接**：
  - [cp_attention.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py)
  - [context_parallel.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py)
  - [validation.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py)
  - [dcp.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/components/checkpointer/dcp.py)
  - [garbage_collector.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/tools/garbage_collector.py)
  - [CPU_OFFLOADED_MOMENTS.md @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/components/optim/CPU_OFFLOADED_MOMENTS.md)
  - [distributed/utils.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/utils.py)
  - [run_train.sh @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/run_train.sh)
- **许可证**：BSD-3-Clause License，见 [LICENSE](evidence/upstream/torchtitan/LICENSE) 与 [SOURCE_METADATA.json](evidence/upstream/torchtitan/SOURCE_METADATA.json)。

## 论文记录与阅读笔记

- **DeepSpeed-Ulysses**：*DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*，Sam Ade Jacobs 等，2023-10-04（`v2`），[arXiv:2309.14509](https://arxiv.org/abs/2309.14509)，访问日期 `2026-12-28`。
- **USP**：*USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*，Jiarui Fang, Shangchun Zhao，2024-07-02（`v5`），[arXiv:2405.07719](https://arxiv.org/abs/2405.07719)，访问日期 `2026-12-28`。
- **Ring Attention**：*Ring Attention with Blockwise Transformers for Near-Infinite Context*，Hao Liu 等，2023-10，[arXiv:2310.01889](https://arxiv.org/abs/2310.01889)，访问日期 `2026-12-28`。
- **ByteCheckpoint**：*ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development*，Borui Wan 等，2024-07，[arXiv:2407.20143](https://arxiv.org/abs/2407.20143)，访问日期 `2026-12-28`。
- 逐节阅读笔记、公式对照与实现差异分析归档于 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- 本地数值与 PyTorch CPU 探针输出：[cli.txt](evidence/runs/cli.txt) 与 [results.json](evidence/runs/cpu/results.json)。
- 单元测试（`Python 3.12.16 + PyTorch 2.15.0 CPU`、`-O` 优化模式及系统 `/usr/bin/python3` 3.9.6）：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[unittest-syspython.txt](evidence/runs/unittest-syspython.txt)。
- 静态与严格类型检查：[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)。
- 完整性校验清单：[SHA256SUMS](evidence/SHA256SUMS)。
