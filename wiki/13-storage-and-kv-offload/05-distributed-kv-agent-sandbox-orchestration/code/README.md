# 第 13.05 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道纯 CPU 标准库可运行代码练习，无需 RDMA 集群、S3 或外部控制面即可复现跨机多租户盐值命名空间隔离、Hamilton 最大余数法按容缩放、四模式噪声邻居隔离对比、L1 回源水位门控与 `HIGH/NORMAL` 优先级隔离，以及 Mooncake 三道晋升门控状态机。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类、配置与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现与 CLI 仿真导出入口（支持 `--output-json`） |
| [test_answers.py](test_answers.py) | `unittest` 单元测试套件（11 项测试），验证盐值隔离、Hamilton 缩放、四模式隔离、回源门控与异常边界 |

## 练习一：多租户盐值命名空间、Hamilton 按容缩放与隔离淘汰仿真

### 目标
1. 实现 `validate_tenant_id` 与 `make_scoped_key`：禁止空串、`'_'` 开头及非打印 ASCII，并用 `'\x00'` 隔离租户与键体。
2. 实现 `compute_salted_prefix_hashes`：分别还原 `vllm_v1`（仅在 block 0 注入盐值并跳过尾部非整块）与 `sglang`（以盐值种子初始化链根并包含尾块）的前缀哈希链。
3. 实现 `allocate_effective_quotas`：在总配额超卖时按比例下取整 + Hamilton 最大余数法（同余数按 `tenant_id` 字典序优先）重算有效配额，并与多租户噪声邻居池模型联动验证。

### 验收条件
- `vllm_v1` 与 `sglang` 模式下不同 `cache_salt` 在同一 Token 序列下的跨租户共享块均为 `0`。
- `100 MiB` 缩容分配给 `70 / 40 / 30 MiB` 时得到 `52,428,800` / `29,959,314` / `22,469,486 B`，精确加和等于 `104,857,600 B`。
- `128 MiB` 池下全局 LRU 使 `tenant_agent` 跌至 `4` 块（`33.3%`），而 LMCache 武装模式与 Mooncake 配额模式均保住全部 `12` 块且清退／拒绝未授权 `tenant_unknown`。

## 练习二：长上下文 L2→L1 回源水位门控、优先级插队与 Mooncake 晋升门控仿真

### 目标
1. 实现 `can_admit_prefetch(state: PrefetchAdmissionState, request_bytes: int)`：依次校验物理剩余容量 `cap - used - lookup >= request`、空载防饿死旁路（`idle and prefetch_locked_bytes == 0`）以及 `inflight_watermark * l1_capacity_bytes` 在途字节预算。
2. 结合 `simulate_l1_backfill_isolation` 对比 `unbounded_fifo` 与 `lmcache_gated`（`HIGH/NORMAL` 双队列 + `skip_l1`）对热 L1 留存、在线写拒绝与高优延迟的影响。
3. 结合 `evaluate_mooncake_promotion_gates` 验证 Count-Min Sketch 频次门控（默认 `2`）、DRAM 高水位门控（`0.85`）、队列上限与每次心跳 `1` 任务的节流语义。

### 验收条件
- `unbounded_fifo` 产生 `167,772,160 B`（`160 MiB`）热 L1 驱逐、`6` 次在线写拒绝与 `7` ticks 高优最大延迟；
- `lmcache_gated` 实现 `0` 字节热 L1 驱逐、`0` 次写拒绝，且高优最大延迟压降至 `1` tick；
- `dram_used_ratio = 0.72` 时拦截一次扫盘冷块 `cold_scan_0` 并按 `1`/心跳下发 `hot_sys_0`、`hot_sys_1`，`dram_used_ratio = 0.90` 时于水位门控拦截全部晋升。

## 本地运行与验收命令

在仓库根目录执行（归档发布路径下；仅依赖 Python `>=3.9` 标准库，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code \
  -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover \
  -s wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code \
  -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 python3 \
  wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code/answers.py \
  --output-json wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/evidence/runs/cpu/results.json
```
