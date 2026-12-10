# 参考资料与证据

主题：大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？

检索时间：`2026-12-10T11:03:00+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | PyTorch DCP 在 `dedup_save_plans` 中对多 Rank 重复张量提供“最小 Rank 优先（`save_to_lowest_rank=True`）”与“最小累计字节贪心均衡”两种策略；`_FileSystemWriter` 在 `single_file_per_rank=True` 时通过 `_split_by_size_and_type` 按 LPT 贪心分桶到 `thread_count` 个 `.distcp` 文件，写完调用 `flush()` + `os.fsync()`，最后在 `finish()` 中将 `.metadata.tmp` 经 `os.fsync()` + `rename()` 原子替换提交；`DefaultStager` 支持 Pinned Memory 与异步线程 Staging | `pytorch/pytorch` (`4892050d`) `torch/distributed/checkpoint/_dedup_save_plans.py` L13–64；`filesystem.py` L296–317、L474–483、L690–803；`staging.py` L105–180 | [_dedup_save_plans.py](evidence/upstream/pytorch/_dedup_save_plans.py)；[filesystem.py-excerpt.txt](evidence/upstream/pytorch/filesystem.py-excerpt.txt)；[staging.py-excerpt.txt](evidence/upstream/pytorch/staging.py-excerpt.txt) | `main` 主干分支实现；`_OverlappingCpuLoader` 仅在 `thread_count == 1` 时启用，多线程写回退为 `_SerialCpuLoader`（源码注释明确提到多线程 CUDA stream sync 退化问题） |
| S2 | ByteCheckpoint 在 `prepare_model_optim_state` 中通过 `tensor.nbytes != tensor.untyped_storage().nbytes()` 检查并 `clone()` 切片张量以消除底层整块 Storage 写放大，使用 Pinned CPU 内存池完成 D2H，并通过 `custom_dedup_tensors`（Worst-Fit 均衡）与 `PlanLRUCache` 将 8960 卡 `62 s` 首次规划开销摊销为 `0.00 s`；针对 HDFS 追加写限制采用固定大小子文件并发上传 + 元数据拼接（单文件写至 `3 GB/s`），万卡规模用 gRPC 树形通信取代 NCCL/分布式 barrier（避免 `~20 s` stall 与 OOM） | `ByteDance-Seed/ByteCheckpoint` (`6f00167c`) `bytecheckpoint/engine/store_engine.py` L154–180、L239–278、L343–392、L449–486；`bytecheckpoint/planner/common.py` L71–145；Wan et al., *ByteCheckpoint* (`arXiv:2407.20143`, NSDI '25) §4.1–§4.3、§5.1–§5.3、Table 4/8/9、Appendix B/C/D | [store_engine.py-excerpt.txt](evidence/upstream/bytecheckpoint/store_engine.py-excerpt.txt)；[common.py-excerpt.txt](evidence/upstream/bytecheckpoint/common.py-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md)（原文 `.cache/upstream/papers/2407.20143.pdf`） | 论文实验与基准基于字节生产 InfiniBand 集群（A100/H800）+ C++ 重写 HDFS + NNProxy 环境，不同并行文件系统绝对吞吐不可直接外推 |
| S3 | Megatron-LM `FullyParallelSaveStrategyWrapper` 通过 `distribute_shards_to_ranks` 按“低覆盖度优先、大张量优先”把复制分片均匀指派给唯一主保存 Rank，并支持 `pg_dist` 本地缓存跳过后续 `all_gather_object` 规划通信 | `NVIDIA/Megatron-LM` (`1a82f514`) `megatron/core/dist_checkpointing/strategies/fully_parallel.py` L48–145；`exchange_utils.py` L117–174 | [fully_parallel.py-excerpt.txt](evidence/upstream/megatron-lm/fully_parallel.py-excerpt.txt)；[exchange_utils.py-excerpt.txt](evidence/upstream/megatron-lm/exchange_utils.py-excerpt.txt) | `pg_dist` 缓存读模式假定重启前后并行配置与 world size 一致 |
| S4 | DeepSeek 3FS 将文件切分为 2 的幂等大小 Chunk（最大 `64 MiB`），通过 `ChainAllocator` 选取连续 `stripeSize` 条链并用 `MT19937` 洗牌打散（生产 `stripe_size = 200`，小文件 `dynStripe` 从 `16` 起步翻倍以避免 `close/fsync` 查询全链延迟）；采用 CRAQ 写全链强一致 + RTS 防 Incast；为绕开 Linux 5.x FUSE 自旋锁与同文件不可并发写限制，提供零拷贝共享内存环 USRBIO（`hf3fs_iov` + `hf3fs_ior` + `PioV::chunkIo` + `StorageClientImpl::batchWrite`），180 节点集群实测读 `8 TB/s`（开源压测 `6.6 TiB/s`），Checkpoint Manager 单节点写入 `> 10 GiB/s` | `deepseek-ai/3FS` (`e23f2af4`) `docs/design_notes.md`；`src/fbs/meta/Schema.cc` L62–157；`src/meta/components/ChainAllocator.h` L49–127；`src/fuse/PioV.cc` L14–183；`src/lib/api/hf3fs_usrbio.h` L15–173；`src/client/storage/StorageClientImpl.cc` L1799–1870；DeepSeek, *Fire-Flyer AI-HPC* (`arXiv:2408.14158`) §VI-B、§VII-A | [Schema.cc-excerpt.txt](evidence/upstream/3fs/Schema.cc-excerpt.txt)；[ChainAllocator.h-excerpt.txt](evidence/upstream/3fs/ChainAllocator.h-excerpt.txt)；[PioV.cc-excerpt.txt](evidence/upstream/3fs/PioV.cc-excerpt.txt)；[hf3fs_usrbio.h-excerpt.txt](evidence/upstream/3fs/hf3fs_usrbio.h-excerpt.txt)；[StorageClientImpl.cc-excerpt.txt](evidence/upstream/3fs/StorageClientImpl.cc-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md)（原文 `.cache/upstream/papers/2408.14158.pdf`） | 高吞吐实测依赖全双工 RDMA Fat-Tree 网络、专用集群与禁用 DCQCN 调优，不代表通用以太网或 FUSE 默认挂载表现 |
| S5 | Lustre 文件布局由 `stripe_size`（默认常为 `1 MB` 或 `4 MB`）与 `stripe_count` 控制；每个 OST 独立维护 LDLM 字节范围锁（extent lock），多客户端未按 `stripe_size` 对齐并发写同一共享文件会引发跨界与范围锁乒乓；file-per-process 模式建议设 `stripe_count = 1`，共享大文件需对齐 `stripe_size` 倍数并控制在 `1–4 MB` 区间 | Lustre Operations Manual (`doc.lustre.org/lustre_manual.xhtml`, Ch. 19 *Managing File Striping and Free Space* & *Lustre Locking* / LDLM)，2026-12-10 HTTP 200 检索 | [paper-notes.md](evidence/paper-notes.md) §3 | 默认 `stripe_size` 因站点管理员配置与 Lustre 版本而异（常见 `1 MiB` 或 `4 MiB`）；CPFS 等商用并行文件系统同源遵循客户端条带与锁域逻辑但具体调优参数以厂商手册为准 |
| S6 | 对象存储（以 AWS S3 为代表）Multipart Upload 硬约束为：单 part `5 MiB`–`5 GiB`（仅最后一片可小于 `5 MiB`）、单对象最多 `10,000` parts、最大对象 `48.8 TiB`；单已分区前缀基线速率为至少 `3,500 PUT/COPY/POST/DELETE/s`（`11,000 GET/HEAD/s`），未对前缀做哈希打散时突发并发会触发 `503 Slow Down` | AWS S3 Docs: `qfacts.html` & `optimizing-performance.html`（2026-12-10 HTTP 200 实测抓取核心段落） | [paper-notes.md](evidence/paper-notes.md) §3 | 具体云厂商对象存储（如阿里云 OSS、TOS、Ceph RGW）的 QPS 阈值与分片上限略有差异，须按各自配额文档调整阈值参数 |

## 源码记录

### 1. pytorch/pytorch
- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **获取时间及 UTC offset**：`2026-12-10T11:03:00+08:00`
- **本次检查命令与结果记录**：使用本地缓存 `.cache/upstream/pytorch` 通过 `git show HEAD:<path>` 核验最新主干代码（未修改他人缓存）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`4892050dadb28d1ca1065268e35084747967e34e`
- **稳定版本／tag 与默认分支的关系**：`main`（tag `trunk/4892050dadb28d1ca1065268e35084747967e34e`）为最新开发主干，包含 `staging.py`（`DefaultStager`、`StagingOptions`）与 `filesystem.py`（`os.fsync`、`SerializationFormat.SAFETENSORS`）等最新演进；正文中明确标注此提交 SHA。
- **固定 commit 的源码永久链接**：
  - <https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/_dedup_save_plans.py>
  - <https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/filesystem.py>
  - <https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/staging.py>
- **本地归档与许可证**：[evidence/upstream/pytorch/](evidence/upstream/pytorch/)，许可证为 [BSD-3-Clause](evidence/upstream/pytorch/LICENSE)。

### 2. ByteDance-Seed/ByteCheckpoint
- **官方仓库与远端 URL**：`https://github.com/ByteDance-Seed/ByteCheckpoint.git`
- **获取时间及 UTC offset**：`2026-12-10T11:02:10+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/ByteDance-Seed/ByteCheckpoint.git .cache/upstream/ByteCheckpoint`
- **核验的默认分支**：`main`
- **完整 commit SHA**：`6f00167c153f3e65a67240aaa5ef4850a1c740fd`
- **固定 commit 的源码永久链接**：
  - <https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py>
  - <https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/planner/common.py>
- **本地归档与许可证**：[evidence/upstream/bytecheckpoint/](evidence/upstream/bytecheckpoint/)，许可证为 [Apache-2.0](evidence/upstream/bytecheckpoint/LICENSE)。

### 3. NVIDIA/Megatron-LM
- **官方仓库与远端 URL**：`https://github.com/NVIDIA/Megatron-LM.git`
- **获取时间及 UTC offset**：`2026-12-10T11:03:00+08:00`
- **核验的默认分支**：`main`
- **完整 commit SHA**：`1a82f514b87d6bd4cc81d1a175a6c4ce6e54faec`
- **固定 commit 的源码永久链接**：
  - <https://github.com/NVIDIA/Megatron-LM/blob/1a82f514b87d6bd4cc81d1a175a6c4ce6e54faec/megatron/core/dist_checkpointing/strategies/fully_parallel.py>
  - <https://github.com/NVIDIA/Megatron-LM/blob/1a82f514b87d6bd4cc81d1a175a6c4ce6e54faec/megatron/core/dist_checkpointing/exchange_utils.py>
- **本地归档与许可证**：[evidence/upstream/megatron-lm/](evidence/upstream/megatron-lm/)，许可证为 [NVIDIA Megatron-LM License](evidence/upstream/megatron-lm/LICENSE)。

### 4. deepseek-ai/3FS
- **官方仓库与远端 URL**：`https://github.com/deepseek-ai/3FS.git`
- **获取时间及 UTC offset**：`2026-12-10T11:02:59+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/deepseek-ai/3FS.git .cache/upstream/3FS`
- **核验的默认分支**：`main`
- **完整 commit SHA**：`e23f2af4a0c39a4270888737a35a7327a5e59a5d`
- **固定 commit 的源码永久链接**：
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md>
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/fbs/meta/Schema.cc>
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/meta/components/ChainAllocator.h>
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/fuse/PioV.cc>
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/hf3fs_usrbio.h>
  - <https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/client/storage/StorageClientImpl.cc>
- **本地归档与许可证**：[evidence/upstream/3fs/](evidence/upstream/3fs/)，许可证为 [MIT](evidence/upstream/3fs/LICENSE)。

## 可复现证据

- 本篇图源：[parallel-fs-striping-and-lock-alignment.mmd](figures/parallel-fs-striping-and-lock-alignment.mmd)、[async-checkpoint-pipeline-and-tail-latency.mmd](figures/async-checkpoint-pipeline-and-tail-latency.mmd)
- 代码与单测：[exercises.py](code/exercises.py)、[answers.py](code/answers.py)、[test_answers.py](code/test_answers.py)、[run_answers.py](code/run_answers.py)
- 实测日志与结构化输出：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
