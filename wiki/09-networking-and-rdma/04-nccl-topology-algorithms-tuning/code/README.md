# 第 09.04 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道纯 Python 标准库（零第三方依赖）CPU 可运行代码练习，复现 `nccl-tests` `algbw`／`busbw` 换算、NCCL `v2.32.7-1` 代价模型 `(Algorithm, Protocol)` 选择与精确拐点推导，以及基于 `NCCL_DEBUG=INFO` 日志的跨机掉速自动分诊器。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现函数接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现，包含练习一与练习二的端到端对照实验 |
| [test_answers.py](test_answers.py) | 18 项单元测试套件，覆盖 5 类集合通信折算、协议与拓扑合法性守卫、精确拐点与近等斜率支配校验、`parseList` 协议覆盖、8 类日志分诊与 CLI 安全写入 |
| [run_answers.py](run_answers.py) | CLI 导出脚本，先在内存完成计算与 JSON 序列化，再以 `O_DIRECTORY \| O_NOFOLLOW` 与 `O_CREAT \| O_EXCL \| O_NOFOLLOW` 原子写出 `results.json`（拒绝 `..`、符号链接与覆盖） |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 静态检查与导入排序规则 |

## 练习一：`nccl-tests` 带宽换算与 NCCL `(Algorithm, Protocol)` 代价模型选择器

### 目标
1. 实现 `busbw_correction_factor` 与 `compute_nccl_bandwidth_metrics`：按 NVIDIA `nccl-tests` `doc/PERFORMANCE.md` 精确计算 `AllReduce`（$\frac{2(n-1)}{n}$）、`AllGather`／`ReduceScatter`／`AllToAll`（$\frac{n-1}{n}$）与 `Broadcast`（$1$）的十进制 `algbw` 与 `busbw`（GB/s）。
2. 实现 `estimate_candidate_cost`、`select_best_algo_proto` 与 `find_allreduce_crossovers`：结合 NCCL `v2.32.7-1` 协议载荷效率（`LL = 50%`、`LL128 = 93.75%`、`Simple = 100%`）、Ring $O(N)$ 与 Tree／NVLS-Tree $O(\log N)$ 跳数延迟以及合法性守卫（Tree 仅支持 AllReduce，NVLS-Tree 仅支持多机 AllReduce + Simple），用下包络求交点求出 $N \in \{8, 64, 512\}$ GPUs 的精确消息尺寸切换拐点。

### 验收条件
- 相同 `512 MiB`、耗时 `2900 us`、64 GPUs 下，`AllReduce` 的 `busbw` 精确等于 `AllGather`／`ReduceScatter`／`AllToAll` 的 `2x`，而 `Broadcast` 满足 `busbw == algbw`。
- `N` 从 `64` 扩至 `512`（8 卡／机）时，`Ring/LL` 延迟增长超过 `7x`，而 `Tree/LL` 延迟增长不足 `2x`；未启用 NVLS 时 `Tree/Simple -> Ring/Simple` 拐点大幅右移，启用 NVLS 时 `NVLS_Tree/Simple` 在大消息区间占优。
- 每个拐点区间中点的逐点最优解必须与 `find_allreduce_crossovers` 返回的 `(algorithm, protocol)` 严格一致。

## 练习二：确定性 `NCCL_DEBUG=INFO` 日志分诊与跨机掉速分类器

### 目标
1. 实现 `parse_nccl_debug_log`：解析 NCCL `v2.32.7-1` 真实日志格式（含空格插件名如 `Using network AWS Libfabric`、`Channel ... via NET/.../GDRDMA`、多行 `Pattern ... nChannels ...` 跳过 0 通道并合并最差路径、`NCCL_* set by environment to ...` 剥离句末 `.` 以及 `Best tuning, algorithm, ..., protocol, ...`）。
2. 实现 `classify_nccl_bottleneck`：根据单机／跨机与集合操作类型自动选择正确物理带宽天花板（单机对照 NVLink `450 GB/s`，跨机 `AllReduce` 等对照整机聚合 NIC `400 GB/s`，跨机 `AllToAll` 对照单卡 NIC `50 GB/s`），按 NCCL `parseList` 语义校验 `NCCL_PROTO` 覆盖，并按优先级确定性归因 8 类状态（`SOCKET_FALLBACK`、`PXB_SYS_MISMATCH`、`GDR_DISABLED`、`PROTO_OVERRIDE_MISMATCH`、`UNDER_CHANNELLED`、`INTRA_NODE_NVLINK_DEGRADATION`、`EXTERNAL_FABRIC_CONGESTION`、`HEALTHY_NEAR_LINE_RATE`），记录次级并发问题并输出排序后的排障命令。

### 验收条件
- 单机（`n_nodes = 1`）对比 NVLink 天花板，跨机 `AllReduce` 对比整机聚合 NIC 天花板（`400 GB/s`），跨机 `AllToAll` 对比单卡 NIC 天花板（`50 GB/s`），同一集群上 `AllToAll 44.5 GB/s` 判定为健康（`89.0%`）而不误报掉速；单机日志中 `Using network Socket` 不得误判为 `SOCKET_FALLBACK`，单机无日志异常但带宽掉速须归类为 `INTRA_NODE_NVLINK_DEGRADATION`。
- 即使只有部分通道丢失 `/GDRDMA`（非全量丢失），也能捕获 `GDR_DISABLED`；跨 NUMA 退化为 `SYS` 导致 GDR 关闭时，主因为 `PXB_SYS_MISMATCH` 且次级发现包含 `GDR_DISABLED`；`NCCL_PROTO=LL,Simple` 不得误报，而 `^LL128,Simple`、`LL128,LL`、`AllReduce:LL` 须捕获 `PROTO_OVERRIDE_MISMATCH`；小消息（如 `8 KiB`）选中 `LL` 不得误报。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict \
  wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/09-networking-and-rdma/04-nccl-topology-algorithms-tuning/code/run_answers.py \
  --output-dir /tmp/nccl-09-04-check
```
