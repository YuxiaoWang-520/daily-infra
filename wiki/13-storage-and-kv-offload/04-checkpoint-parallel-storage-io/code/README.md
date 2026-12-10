# 第 13.04 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需 Lustre／3FS 集群或对象存储账号即可在 PyTorch CPU 环境中复现条带对齐与 LDLM 锁冲突分析、张量切片写放大验证、S3 Multipart 参数与前缀打散校验、DP 冗余去重负载均衡、重尾保存耗时与异步背压 ETTR 仿真，以及真实的本地 `fsync + os.replace` 原子元数据提交。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证条带锁冲突、切片克隆、S3 约束、均衡、尾延迟与原子提交 |
| [run_answers.py](run_answers.py) | CLI 演示脚本，导出 JSON 结果至 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 检查与排序规则 |

## 练习一：Lustre 条带对齐、Tensor 切片写放大与 S3 Multipart 规划

### 目标
1. 实现 `analyze_lustre_striping`：计算 `shared_file` 与 `file_per_rank` 两种模式下的 OST 字节分布、跨条带拆分数以及多 Rank 落入同一条带引起的 LDLM 范围锁冲突对数。
2. 实现 `measure_tensor_slice_write_amplification`：对真实 PyTorch CPU Tensor 切片验证 `raw_storage_bytes` 写放大，并通过克隆隔离（`clone()`）消除放大且保证原张量后续原地修改不会污染快照。
3. 实现 `plan_s3_multipart_upload`：校验 `5 MiB`—`5 GiB` 分片范围与 `10,000` parts 上限，并计算基于确定性 SHA-256 哈希分区的对象键前缀。

### 验收条件
- 4 Rank 各写 `3 MiB` 到 `4 MiB` 共享条带时，`shared_file` 产生 `3` 次跨界与 `3` 对 LDLM 冲突；改用 `4 MiB` 对齐或 `file_per_rank` 后跨界与冲突均归 `0`。
- `(1024, 1024)` float32 张量的 `[:64, :128]` 切片原始 storage 写放大为 `128.0×`，克隆后降为 `1.0×` 且与原张量后续原地写入隔离。
- `64 GiB` 对象选择 `5 MiB` part 会因超过 `10,000` parts 抛出 `ValueError`。

## 练习二：DP 负载均衡、集群尾延迟与原子落盘仿真

### 目标
1. 实现 `balance_dp_save_workload`：对比 `lowest_rank` 与 `worst_fit` 在 DP 冗余参数 + 私有优化器分片下的最大单卡写入量与倾斜度。
2. 实现 `simulate_tail_latency_and_ettr`：通过蒙特卡洛采样量化节点数从 `8` 扩到 `1024` 时的 `P50/P95/P99` 全局最慢 Rank 耗时、超过保存周期引发的异步背压率与集群 ETTR 变化。
3. 实现 `verify_atomic_checkpoint_dir`：在本地临时目录按 LPT 贪心分桶写 `.distcp` 数据文件并执行 `flush() + os.fsync() + os.replace(.metadata.tmp, .metadata)` 原子提交。

### 验收条件
- `4` 个 DP Rank 场景下 `worst_fit` 将单 Rank 最大写入量从 `20 GiB`（倾斜度 `2.5×`）压平到 `8 GiB`（倾斜度 `1.0×`）。
- 从 `8` Rank 扩到 `1024` Rank 后，即使单 Rank 均值相同，全局 `P50`/`P99` 保存耗时仍显著上升并可能触发异步背压；叠加上倾斜与锁冲突后 ETTR 进一步下滑。
- 原子提交完成后 `.metadata` 存在且无残留 `.tmp` 文件。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache \
  drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check \
  drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports \
  drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/code/run_answers.py \
  --output-dir drafts/13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/evidence/runs/cpu
```
