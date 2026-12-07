# 第 13.01 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需 GPU 集群或 NVMe GDS 硬件即可在 PyTorch CPU 环境中复现分页 KV 到 `2LTD` 连续块的聚散重排、滚动前缀哈希与滑动窗口失效、前缀保序多级 LRU 驱逐、卸载与重算拐点模型以及基于驱逐窗口的懒卸载仿真。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证位级重排、前缀链、带宽拐点与懒卸载流量 |
| [run_answers.py](run_answers.py) | CLI 演示脚本，导出 JSON 结果至 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 检查与排序规则 |

## 练习一：分页 KV 到 `2LTD` 聚散、滚动前缀哈希与前缀保序分级缓存

### 目标
1. 实现 `pack_paged_kv_to_2ltd_chunk` 与 `unpack_2ltd_chunk_to_paged_kv`：把物理地址离散的引擎分页 `[NB, 2, NL, BS, NH_kv, HS]` 重排为连续 `2LTD` 缓冲 `[2, NL, chunk_size, NH_kv * HS]` 并位级无损还原。
2. 实现 `compute_rolling_chunk_hashes`：按 LMCache `TokenHasher` 语义对完整 `chunk_size` 对齐分块计算前缀链哈希，舍弃尾块碎片，并验证左端滑动窗口截断会导致全部后续块失配。
3. 实现 `PrefixPreservingTieredCache`：支持 L1（DRAM）／L2（NVMe）分级、逆序入队前缀保序 LRU 驱逐、L2→L1 提升及并发读取 Pin 锁保护。

### 验收条件
- 离散块打包与解包回环 `torch.equal` 为 `True`，未涉及块保持全零不被污染。
- 插入 4 个前缀块到容量为 3 的 L1 时，最先淘汰到 L2 的是尾部第 4 块而非首块；有读锁 Pin 保护的 L1 块不会被驱逐。

## 练习二：卸载 vs 重算拐点模型、层间流水重叠与懒卸载流量仿真

### 目标
1. 实现 `analyze_offload_vs_recompute` 与 `find_crossover_seq_len`：结合 $O(N)$ 线性投影／MLP 与 $O(N^2)$ 因果注意力 FLOPs 估算 Prefill 耗时，以及基于每次 I/O 启动开销 $\alpha_{\text{io}}$ 的有效带宽模型对比 `64 KiB` 逐页传输与 `32 MiB` Chunk 传输、串行加载与层间流水重叠，并求解不同链路带宽下的加载胜过重算临界序列长度 $N^*$。
2. 实现 `simulate_lazy_offload_vs_eager`：复现 LMCache `EvictionAwarePolicy` 的 EMA 消耗深度、危险窗口 `danger_depth = horizon_steps * ema` 与按需 drain 逻辑，对比急切卸载（Eager）与懒卸载（Lazy）的 PCIe D2H 字节流量与漏卸丢弃率。

### 验收条件
- `64 KiB` 逐页传输在 `50 GB/s` 链路、`5 us` 启动延迟下有效带宽塌陷至理论值 `25%` 以下；`32 MiB` Chunk 传输可达 `98%+`。
- 在低带宽（`32 Gbps`）下短 Prompt 重算更快，超过临界序列长度 $N^*$ 后加载反超。
- 热点复用场景下，`EvictionAwarePolicy` 可在零丢块（`lazy_dropped_evicted == 0`）前提下降低 `50%` 以上 D2H 写流量。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports \
  wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/code/run_answers.py \
  --output-dir wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/evidence/runs/cpu
```
