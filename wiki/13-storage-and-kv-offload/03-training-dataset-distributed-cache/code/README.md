# 第 13.03 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需对象存储或分布式文件系统集群即可在本地 Python 环境中复现 MDS 样本分片打包、$O(1)$ 随机索引、本地 NVMe 分片缓存防颠簸、CoorDL／Quiver 跨节点共享读协同以及客户端元数据 `TTL` vs `BCAST` 失效一致性。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始配置／结果数据类与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证 MDS 打包、本地分片洗牌亲和、分布式共享池与元数据一致性 |
| [run_answers.py](run_answers.py) | CLI 演示脚本，导出 JSON 结果至 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 检查与排序规则 |

## 练习一：MDS 样本打包与单机分片缓存防颠簸

### 目标
1. 实现 `pack_mds_shards`、`resolve_spanner` 与 `read_mds_sample`：将变长小样本按 `size_limit_bytes` 打包成带 `[num_samples | offsets[N+1] | data]` 头的二进制 MDS 分片，构造 `SpannerIndex` 实现 $O(1)$ 跨分片定位与字节偏移随机读取。
2. 实现 `simulate_local_shard_cache(config: LocalShardCacheConfig, shuffle_mode, eviction_policy)`：模拟多节点、多 epoch 训练中本地分片缓存（支持 `lru`、`two_random` 与 `minio_no_evict`），对比 `global_randperm` 与 `canonical_py1s`（固定分片归属规范节点并在内部洗牌）在受限容量下的稳态命中率与回源下载次数。

### 验收条件
- 全部打包样本通过 `resolve_spanner` + `read_mds_sample` 原样无损读回，越界索引抛出 `IndexError`。
- 在 `16` 分片、`4` 节点、每节点缓存上限 `6` 分片的配置下，`global_randperm + lru/two_random` 出现明显驱逐与跨轮重复下载，而 `canonical_py1s` 实现 Epoch 1 后 `0` 驱逐与 `100%` 稳态命中。

## 练习二：分布式多机共享缓存与元数据一致性协同

### 目标
1. 实现 `simulate_distributed_dataset_cache(config: DistributedCacheConfig, policy)`：按 `DS-Analyzer` 调和平均有效供给公式 $F = \left(\frac{p_{\text{loc}}}{C_{\text{loc}}} + \frac{p_{\text{peer}}}{C_{\text{peer}}} + \frac{p_{\text{rem}}}{S_{\text{rem}}}\right)^{-1}$，对比 `isolated_lru`、`isolated_minio`、`coordl_partitioned` 与 `quiver_substitutable`。
2. 实现 `simulate_metadata_cache_consistency(config: MetaConsistencyConfig, mode)`：在 `t = 5.0 s` 发生远端目录/属性变更时，对比 `no_cache`、`ttl_only` 与 `bcast_invalidation`（JuiceFS Redis RESP3 推送失效）的服务器 RPC 次数与陈旧读取（`stale_reads`）数量。

### 验收条件
- 在 `4` 节点、单节点容量 `30%`（聚合 `120%`）场景中，`coordl_partitioned` 在 Epoch 1 后远端冷存储未命中归零且消除 Fetch Stall（$F \ge \min(P, G)$）。
- 在 `4` 节点、聚合仅 `20%` 容量且双作业并发场景中，`quiver_substitutable` 相比 `isolated_lru` 削减 `> 50%` 远端回源次数。
- `bcast_invalidation` 同时达成 `> 80%` RPC 削减与 `stale_reads == 0`。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache \
  wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check \
  wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports \
  wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/code/run_answers.py \
  --output-dir wiki/13-storage-and-kv-offload/03-training-dataset-distributed-cache/evidence/runs/cpu
```
