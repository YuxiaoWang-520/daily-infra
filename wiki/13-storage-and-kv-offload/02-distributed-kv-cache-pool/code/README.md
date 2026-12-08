# 第 13.02 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需多机 RDMA 集群即可在本地 Python 环境中复现分布式 KV 池的多源不重复查锁规划、单调最大租约防驱逐、超时隔离（Quarantine）、P2P 阈值溢出、热点动态复制（`DynamicReplicationController`）与 `Algorithm 1` 前缀均衡路由。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证多源去重、租约与隔离、P2P 溢出、热点复制与集群路由 |
| [run_answers.py](run_answers.py) | CLI 演示脚本，导出 JSON 结果至 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 检查与排序规则 |

## 练习一：分布式查锁规划、单调读租约隔离与 P2P 溢出

### 目标
1. 实现 `plan_distributed_prefetch`：按 LMCache `DefaultPrefetchPolicy` 语义优先使用本地 L1、再按优先级顺序从远端 Peer 补齐缺失块，保证同一 Chunk 至多由一个源拉取，并支持 `"prefix"` 连续前缀截断与 `"full"` 稀疏拉取。
2. 实现 `LeaseProtectedPeerPool`：模拟 `Mooncake` 单调最大读租约延长（`GrantReadLease`）与 `LMCache` 客户端余量安全窗口；验证在租约期内驱逐被阻塞，以及当 RDMA 返回超时／未排干 DMA 时把本地目标缓冲置入永久 `quarantined` 隔离态以防复用踩踏。
3. 实现 `simulate_p2p_spillover`：复现 `P2PStorePolicy` 在本地 DRAM 使用率达到 `write_l1_usage_threshold` 后将新块轮询写入远端 Peer 并释放本地副本。

### 验收条件
- `"prefix"` 策略遇到空洞即截断，不触发跨洞拉取；同一 Chunk 不会出现在两个 Peer 的拉取任务中。
- 短 TTL 续租不会缩短已存在的长 TTL 截止时间；未排干 DMA 隔离的缓冲区不可被驱逐且会计入不可回收占用。
- 本地达到 `70%` 阈值后，新写入按轮询溢出至有空余容量的 Peer。

## 练习二：热点动态复制、HCA 亲和选源与前缀均衡路由协同仿真

### 目标
1. 实现 `HotspotReplicationTracker` 与 `fnv1a_stable_score`：模拟 Mooncake `DynamicReplicationController` 的时间窗热点准入（`AdmissionMinHits = ceil(admission_qps_threshold * heat_window_seconds)`）、冷却时间、跨 `host_id` 优先与水位线限制。
2. 实现 `select_best_replica`：复现 `SelectBestReplica` 与 `PickBestRemoteMemory` 的本地优先、HCA 亲和层级、RDMA vs TCP 协议打分与低扇出优先选择。
3. 实现 `simulate_cluster_hotspot_routing`：对比 `round_robin`、`strict_prefix` 与 `mooncake_hybrid`（热点动态复制 + `Algorithm 1` 均衡阈值）在并发系统提示词热点下的平均／P99 TTFT、有效命中率与源端 NIC 最大并发扇出。

### 验收条件
- `HotspotReplicationTracker` 在达到窗口命中阈值前不触发复制；满足条件时优先选择不同 `host_id` 且未触发高水位线的节点。
- 在 8 节点、24 路并发热点突发场景中，`mooncake_hybrid` 相比 `strict_prefix` 显著降低 P99 TTFT 并保持 `> 90%` 的有效前缀命中率。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports \
  wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/code/run_answers.py \
  --output-dir wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/evidence/runs/cpu
```
