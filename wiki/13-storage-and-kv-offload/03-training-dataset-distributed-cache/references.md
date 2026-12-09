# 参考资料与证据

主题：大规模训练数据集分布式缓存：千万级小文件元数据、本地 NVMe 缓存与多机共享读怎样消除 I/O 抖动？

检索时间：`2026-12-09T11:04:00+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | `MDSWriter` 默认按 `size_limit = 64 MiB`（`1 << 26`）打包变长样本并写入 `[num_samples (u32) | offsets[N+1] (u32) | config | data]` 二进制头；`MDSReader.get_sample_data` 通过两次 `seek` 与 8 字节偏移读取实现分片内 $O(1)$ 随机访问；`Spanner` 按 `span_size = 1024` 把全局样本号 $O(1)$ 映射到 `(shard_id, rel_idx)` | `mosaicml/streaming` (`1381ca12`) `streaming/base/format/mds/writer.py` L53–144；`mds/reader.py` L103–149；`streaming/base/spanner.py` L10–59 | [mds_writer.py-excerpt.txt](evidence/upstream/mosaicml-streaming/mds_writer.py-excerpt.txt)；[mds_reader.py-excerpt.txt](evidence/upstream/mosaicml-streaming/mds_reader.py-excerpt.txt)；[spanner.py-excerpt.txt](evidence/upstream/mosaicml-streaming/spanner.py-excerpt.txt) | 默认使用小端 `uint32` 偏移，单分片上限受 `4 GiB`（实际默认 `64 MiB`）约束 |
| S2 | `StreamingDataset` 用 `SharedArray`（`_shard_states` / `_shard_access_times`）与 `_cache_filelock` 在节点内多进程间协调唯一下载与 `cache_limit` LRU 淘汰，强制 `cache_limit >= 4 * max_shard_size_across_all_streams`，由 `_prepare_thread` 按 `predownload` 窗口异步预取；`py1s` 算法跨整个训练运行固定分片到 `num_canonical_nodes` 的映射以消除跨轮缓存颠簸，并支持 `relaxed` 弹性重分片 | `mosaicml/streaming` (`1381ca12`) `streaming/base/dataset.py` L502–605、L1068–1293、L1313–1430；`streaming/base/shuffle/py1s.py` L17–131；`streaming/base/partition/relaxed.py` L17–93 | [dataset.py-excerpt.txt](evidence/upstream/mosaicml-streaming/dataset.py-excerpt.txt)；[py1s.py-excerpt.txt](evidence/upstream/mosaicml-streaming/py1s.py-excerpt.txt)；[relaxed.py-excerpt.txt](evidence/upstream/mosaicml-streaming/relaxed.py-excerpt.txt) | `py1s` 文档注释明确指出在规范节点边界切分分片时会引入轻微跨边界偏置；弹性扩缩容需保证全局 batch 可被当前总卡数整除 |
| S3 | JuiceFS 客户端通过 `attr-cache`（`1s`）、`entry-cache`、`dir-entry-cache`（`1s`）与 `open-cache`（默认 `0s`，`openfiles.OpenCheck` 直接跳过远程 `GetAttr`）减少小文件元数据 RPC；开启 Redis 后端客户端缓存（`redis_csc.go`）时利用 RESP3 `CLIENT TRACKING ON BCAST` 接收 `__redis__:invalidate` 推送失效 `inodeCache` 与 `entryTerms` | `juicedata/juicefs` (`463683a3`) `cmd/flags.go` L381–417；`pkg/meta/openfile.go` L119–160；`pkg/meta/base.go` L2135–2190；`pkg/meta/redis_csc.go` L45–110、L164–218、L325–338 | [flags.go-excerpt.txt](evidence/upstream/juicefs/flags.go-excerpt.txt)；[openfile.go-excerpt.txt](evidence/upstream/juicefs/openfile.go-excerpt.txt)；[meta_base.go-excerpt.txt](evidence/upstream/juicefs/meta_base.go-excerpt.txt)；[redis_csc.go-excerpt.txt](evidence/upstream/juicefs/redis_csc.go-excerpt.txt) | 纯 TTL 缓存无法感知远端修改；`BCAST` 主动失效仅适用于 Redis 元数据引擎且假设订阅推送链路存活 |
| S4 | JuiceFS 数据缓存默认按 `4 MiB` Block 与 `64 MiB` Chunk 管理本地 NVMe 盘（多 `--cache-dir` 用 `consistenthash` + `murmur3` 分散）；`cached_store.go` 在命中后调用 `dropOSCache`（`!OSCache`）避免与 OS Page Cache 双重占用；`singleflight.Controller.Execute` 合并同节点并发 miss 回源；淘汰支持 `2-random`（默认）、`lru` 与 `none`，`juicefs warmup` 预填充块并在 `OpenCache > 0` 时预打开文件 | `juicedata/juicefs` (`463683a3`) `cmd/format.go` L147–159；`cmd/flags.go` L206–283；`pkg/chunk/cached_store.go` L66–168；`pkg/chunk/singleflight.go` L21–65；`pkg/chunk/cache_manager.go` L106–150；`pkg/chunk/cache_eviction.go` L26–71、L154–183；`pkg/vfs/fill.go` L106–160 | [format.go-excerpt.txt](evidence/upstream/juicefs/format.go-excerpt.txt)；[cached_store.go-excerpt.txt](evidence/upstream/juicefs/cached_store.go-excerpt.txt)；[singleflight.go-excerpt.txt](evidence/upstream/juicefs/singleflight.go-excerpt.txt)；[cache_manager.go-excerpt.txt](evidence/upstream/juicefs/cache_manager.go-excerpt.txt)；[cache_eviction.go-excerpt.txt](evidence/upstream/juicefs/cache_eviction.go-excerpt.txt)；[fill.go-excerpt.txt](evidence/upstream/juicefs/fill.go-excerpt.txt) | 开源社区版 JuiceFS 的磁盘缓存与 `singleflight` 作用在单客户端节点内，跨主机对等共享缓存池属于企业版或 Quiver/CoorDL 类方案范畴 |
| S5 | CoorDL 区分 Fetch Stall 与 Prep Stall；发现 OS Page Cache LRU 在缓存小于数据集时因跨 epoch 颠簸比不替换策略 `MinIO` 多出接近 `20%` 缓存未命中（OpenImages 65% 缓存实测 `35%` vs `DALI-shuffle 53%` / `DALI-seq 66%`）；`DS-Analyzer` 给出有效供给速率 $F = \left(\frac{x}{C} + \frac{1-x}{S}\right)^{-1}$；`Partitioned MinIO Caching` 将不交叠分片固定分布于多台机器聚合缓存并通过网络互相拉取，使 16 卡 ResNet50 训练至 75.9% 加速 `4×` | Mohan et al., *Analyzing and Mitigating Data Stalls in DNN Training*, PVLDB 14(5), `arXiv:2007.06775v3` §5.1–§5.2（Eq. 3–4）、§6.1–§6.2（Figure 12）、§7.1–§7.4 | [paper-notes.md](evidence/paper-notes.md)（原文 `.cache/upstream/papers/2007.06775.pdf`） | `MinIO` 假设数据集在单次训练内只读不变且需要充足网络带宽（论文实验为 `10–40 Gbps` 对比 `530 MBps` SATA SSD） |
| S6 | Quiver 提出内容寻址能力凭证 `<content_hash: file_location>` 支持跨用户安全共享同一热门数据集缓存；通过一致性哈希切分集群 SSD 缓存，以 `10×` 候选预查实现可替代命中（Substitutable Hits）配合双缓冲条带分块与协同填缓存消除小容量缓存（如 `20%`）颠簸，并用收益 $g_i = b_i \cdot n_i$ 优先保障受 I/O 拖累更重的作业 | Kumar & Sivathanu, *Quiver: An Informed Storage Cache for Deep Learning*, USENIX FAST '20 §4.3–§4.9、§5.1–§5.3（Algorithm 1）、§7.5–§7.6（Figure 6–7） | [paper-notes.md](evidence/paper-notes.md)（原文 `.cache/upstream/papers/fast20-kumar.pdf`） | 可替代命中会改变单 epoch 内样本消费的确定性次序，不直接适用于要求严格按全局顺序断点续训的作业 |

## 源码记录

### 1. mosaicml/streaming
- **官方仓库与远端 URL**：`https://github.com/mosaicml/streaming.git`
- **获取时间及 UTC offset**：`2026-12-09T11:01:24+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/mosaicml/streaming.git .cache/upstream/mosaicml-streaming`（成功克隆浅仓库）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`1381ca1213fc95b6573efb44e5ec9f85c765ce1c`
- **稳定版本／tag 与默认分支的关系**：`main` 为当前默认主干分支（最新提交 `Bump Brotli to >=1.2.1 (#992)`），浅克隆不含历史 tag，正文中固定引用该 commit 的 `MDSWriter`/`MDSReader`/`Spanner`/`StreamingDataset`/`py1s`/`relaxed` 实现。
- **相关文件、函数、配置与实际执行路径**：
  - `streaming/base/format/mds/writer.py`：`MDSWriter.__init__`（`size_limit = 1 << 26`）、`encode_joint_shard`
  - `streaming/base/format/mds/reader.py`：`MDSReader.get_sample_data`、`decode_sample`
  - `streaming/base/spanner.py`：`Spanner.__init__`、`Spanner.__getitem__`
  - `streaming/base/dataset.py`：`StreamingDataset.__init__`（`cache_limit`、`predownload`、`SharedArray`）、`_evict_coldest_shard`、`prepare_shard`、`get_item`、`_prepare_thread`、`_ready_thread`
  - `streaming/base/shuffle/py1s.py`：`divide_spans`、`get_shuffle_py1s`
  - `streaming/base/partition/relaxed.py`：`get_partitions_relaxed`
- **固定 commit 的源码永久链接**：
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/format/mds/writer.py>
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/format/mds/reader.py>
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/spanner.py>
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py>
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1s.py>
  - <https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/partition/relaxed.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/mosaicml-streaming/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/mosaicml-streaming/LICENSE-APACHE)。

### 2. juicedata/juicefs
- **官方仓库与远端 URL**：`https://github.com/juicedata/juicefs.git`
- **获取时间及 UTC offset**：`2026-12-09T11:03:38+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/juicedata/juicefs.git .cache/upstream/juicefs`（成功克隆浅仓库）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`463683a39cf43e0d31419e8e497946d212de2d30`
- **稳定版本／tag 与默认分支的关系**：`main` 为当前默认开发分支（最新提交 `sdk/java: manage metrics pushers per filesystem (#7975)`），代表开源社区版 JuiceFS 当前元数据与本地块缓存代码路径（区别于含分布式缓存组的商业企业版）。
- **相关文件、函数、配置与实际执行路径**：
  - `cmd/flags.go`：`dataCacheFlags`、`metaCacheFlags`（`attr-cache`、`entry-cache`、`dir-entry-cache`、`open-cache`、`cache-eviction`、`free-space-ratio`、`prefetch`）
  - `cmd/format.go`：`formatFlags`（`block-size` 默认 `4M`）
  - `pkg/meta/openfile.go`：`openfiles.OpenCheck`、`Open`、`Close`
  - `pkg/meta/base.go`：`baseMeta.Open`
  - `pkg/meta/redis_csc.go`：`redisCache.HandlePushNotification`、`beforeProcess`、`onInvalidateConnect`
  - `pkg/chunk/cached_store.go`：`rSlice.ReadAt`（`dropOSCache`、`singleflight` 回源）
  - `pkg/chunk/singleflight.go`：`Controller.Execute`
  - `pkg/chunk/cache_manager.go`：`newCacheManager`（`consistenthash.New(100, murmur3.Sum32)`）
  - `pkg/chunk/cache_eviction.go`：`NewKeyIndex`、`randomEviction.evictionIter`（`2-random`）
  - `pkg/vfs/fill.go`：`CacheFiller.cacheFile`（`juicefs warmup` 并发预热与 `OpenCache` 预打开）
- **固定 commit 的源码永久链接**：
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/cmd/flags.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/meta/openfile.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/meta/base.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/meta/redis_csc.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/chunk/cached_store.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/chunk/singleflight.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/chunk/cache_manager.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/chunk/cache_eviction.go>
  - <https://github.com/juicedata/juicefs/blob/463683a39cf43e0d31419e8e497946d212de2d30/pkg/vfs/fill.go>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/juicefs/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/juicefs/LICENSE-APACHE)。

## 可复现证据

- 本篇图源：[shard-packing-and-local-nvme-cache.mmd](figures/shard-packing-and-local-nvme-cache.mmd)、[distributed-cache-consistency-and-thrashing.mmd](figures/distributed-cache-consistency-and-thrashing.mmd)
- 代码与单测：[exercises.py](code/exercises.py)、[answers.py](code/answers.py)、[test_answers.py](code/test_answers.py)、[run_answers.py](code/run_answers.py)
- 实测日志与结构化输出：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
