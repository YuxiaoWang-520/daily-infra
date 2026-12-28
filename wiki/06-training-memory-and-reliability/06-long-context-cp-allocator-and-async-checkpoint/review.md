# 审查记录

主题：训练长上下文通信、显存碎片与异步 Checkpoint 联合调优（Ulysses／Ring CP 与 `expandable_segments`、异步落盘内存峰值协同优化）

文章状态：published（正文、两道 CPU 代码练习、独立 `python-reviewer` 两轮代码审查与修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-28T11:06:00+08:00` 至 `2026-12-28T11:15:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文技术事实、PyTorch `main@89bd66b2` 与 TorchTitan `main@e57a7673` 源码定位、Ulysses／USP／Ring／ByteCheckpoint 论文核对及本机 CPU 探针由主代理自审（非独立第三方审查）；`code/` 目录全部 5 份文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`、`.ruff.toml`）另由独立只读 `python-reviewer` 子代理完成两轮复核并最终给出 **`PASS — APPROVE`**。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应生产环境下 32K—256K+ 长上下文训练中 Ulysses／Ring CP、`expandable_segments` 与异步 Checkpoint 在设备物理页、CUDA Stream VA 预留与主机 Pinned／`/dev/shm` 上互相耦合导致 OOM 的真实问题。
- [x] 已实际更新 `pytorch/pytorch` `main` 至 `89bd66b2421a0b09c2278b281da9b8e84cfa9aa0`（核对最新稳定 tag `v2.16.0`），并浅克隆 `pytorch/torchtitan` `main` 至 `e57a7673ce03815fcf08097672f6d70590c522dc`（最新 tag `v0.5.0`），归档 `11` 份源码摘录、`LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 源码入口（`UlyssesInnerAttention.forward`、`validation.py`、`configure_nccl_for_ulysses`、`ExpandableSegment`、`unmap_block`、`DefaultStager`、`StateDictStager`、`CheckpointManager._save`、`GarbageCollector`）均逐行核对并附固定 commit 永久链接。
- [x] 已核对 `DeepSpeed-Ulysses`（`arXiv:2309.14509v2`）、`USP`（`arXiv:2405.07719v5`）、`Ring Attention`（`arXiv:2310.01889`）与 `ByteCheckpoint`（`arXiv:2407.20143`），在正文与 `paper-notes.md` 标明论文与 TorchTitan/PyTorch 实现差异。
- [x] 128K GQA 模型下 Ring／Ulysses KV 复制／U4×R2 USP 流量与缓冲表、`20 MiB` 物理页被 `1 MiB` 钉死（`19 MiB` 浪费）、Host Pinned 幂次舍入（`4.25 GiB → 8.25 GiB`，双并发 `/dev/shm 16.50 GiB`／Host `20.50 GiB`）及 40 步联合调度（`95.0 s → 87.5 s`，`81.88 GiB → 78.95 GiB`，`12.25 GiB → 8.25 GiB`）全部复算并与 `results.json` 一致。
- [x] 两道代码练习均含起始模板、参考实现、单元测试与 CLI 导出脚本，`ai-infra`（Python 3.12.16 + PyTorch 2.15.0 CPU）下 `unittest`、`-O`、`ruff`、`mypy --strict` 及系统 `/usr/bin/python3`（Python 3.9.6）下 `unittest` 全部退出 `0`。
- [x] 理论解析／仿真模型、本机 `PyTorch 2.15.0 CPU` 实测（Ulysses KV 复制因果 Attention、HeadTail Online Softmax 与 `StateDictStager` 共享存储隔离）及未执行的真实 GPU VMM／多机 RDMA 测量已明确区分标注。
- [x] 参考资料、源码摘录、论文笔记、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 两轮审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`answers.py` `plan_usp_parallelism` 将单层通信字段 `*_per_layer_fwd` 乘以了 `num_layers`，导致 `num_layers=32` 时语义与字段名冲突 | 保持 `ulysses_alltoall_bytes_per_layer_fwd` 与 `ring_p2p_bytes_per_layer_fwd` 为严格单层口径，新增 `*_total_fwd` 字段并在 `test_answers.py` 增加 `num_layers=32` 断言 | 二轮复审确认解决，`test_usp_parallelism_and_kv_replication` 通过 |
| MEDIUM | 独立 `python-reviewer` #2：`simulate_expandable_pool` 在检查 `size_bytes > stream_reserve_bytes` 前就新建了 segment，且首次分配触发 `physical_hbm_oom` 后保留了 0 映射空段 | 将 `size_bytes > stream_reserve_bytes` 校验移至新建 segment 之前，并在新建段首次分配触发 `physical_hbm_oom` 时清理空段 | 二轮复审确认解决，`test_expandable_pool_sliver_pinning_and_va_limits` 通过 |
| MEDIUM | 独立 `python-reviewer` #3：`analyze_host_pinned_memory` 在 `pin_memory_min_bytes=0` 时把 `0 B` 分片向上舍入为 `1 B` | 将 `_next_power_of_two(0)` 设为 `0` 并在循环中跳过 `sz == 0` | 二轮复审确认解决，`test_host_pinned_rounding_and_joint_schedule` 通过 |
| LOW | 独立 `python-reviewer` #4 & #5：`run_answers.py` 中 `clean_pool` 对比不够清晰、`sched_bad` 误用了 `2`-inflight 主机峰值、`_atomic_write_json` 清理逻辑与 `.ruff.toml` `known-first-party` 不完整 | 改为对比“1 MiB 钉死 vs GC 释放归零”，为同步 `sched_bad` 传 `1`-inflight 主机峰值，补齐 `created_tmp`／`allow_nan=False`／单测与 `.ruff.toml` | 二轮复审全部通过并获 **`PASS — APPROVE`** |

## 第二轮：教学逻辑与表达

- [x] 上承 `03.03`（CUDA caching allocator）、`05.06`（Context Parallel）与 `06.04`（异步 Checkpoint 暂存与落盘边界），把三条原本割裂的机制串成同一套资源耦合与联合调优闭环。
- [x] 从 128K GQA 真实开局故障出发，先补齐 Ulysses/Ring/USP、20 MiB VMM 页与 Host Pinned 幂次舍入基础，再通过精确数字账本、两幅原创 Mermaid 图和源码追踪逐层深入。
- [x] 含两幅原创 Mermaid 图解（[cp-allocator-async-ckpt-coupling.mmd](figures/cp-allocator-async-ckpt-coupling.mmd) 与 [expandable-unmap-and-staging-timeline.mmd](figures/expandable-unmap-and-staging-timeline.mmd)），标记与正文完全一致。
- [x] 明确标注 `main` vs 稳定 tag 差异、确定性模型与真卡实测边界。
- [x] 两道代码练习均自包含、不剧透答案，折叠详解提供命令、输出与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证 4 个层次。
- [x] 全文链接与占位符检查无误。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 自审发现正文 `§3.2`／`§3.3`／`§5.1` 原数字与修订后 `results.json` 的单层/32层拆分及同步模式 `12.25 GiB` 主机峰值口径需对齐 | 同步更新表 1 为“单层／32 层”双口径，更新 `§3.3` 与 `§5.1` 精确对照 `12.25 GiB → 8.25 GiB`（同时保留 2 并发槽位 `20.50 GiB`／`/dev/shm 16.50 GiB` 算例） | 与 `results.json` 逐字节核对一致 |
| LOW | 自审发现正文 `§3.2`／`§3.3` 表格与散文内有较多纯数字尺寸被反引号包裹 | 清理纯数值与倍数的不必要反引号，仅对代码标识符、配置键值与张量形状保留反引号 | 已核验格式符合仓库排版约定 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 5 tests OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 5 tests OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 纯标准库兼容测试 | macOS arm64, `/usr/bin/python3`（3.9.6，无 `torch`） | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 5 tests OK` | [evidence/runs/unittest-syspython.txt](evidence/runs/unittest-syspython.txt) |
| CLI 导出与 PyTorch CPU 探针 | Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，`ulysses_max_diff=0.000e+00`，`ring_headtail_max_diff=4.768e-07`，`stager_isolated=True` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache --config code/.ruff.toml code` & `ruff format --no-cache --config code/.ruff.toml --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 文件完整性与全库结构核验 | macOS `shasum -a 256` + `verify_wiki.py` | `shasum -a 256 ... > evidence/SHA256SUMS` & `python3 scripts/verify_wiki.py --run-tests` | 归档后全库核验通过 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 二轮复审给出 **`PASS — APPROVE`**，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：本机无 NVIDIA Hopper/Blackwell GPU 与 RDMA 集群，未在真卡上实测 `cuMemMap`/`cuMemUnmap` 毫秒开销、`NCCL_GRAPH_REGISTER=0` 吞吐影响、多 CUDA Stream 跨流 `recordStream` 延迟释放与 `pin_memory=True` DMA 带宽竞争；40 步联合调度与 20 MiB VMM 碎片模型为确定性解析仿真。
- **是否达到发布标准及依据**：达到发布标准——具备 `PyTorch@89bd66b2` 与 `TorchTitan@e57a7673` 固定版本源码摘录、4 篇原始论文阅读笔记、两幅原创 Mermaid 图源、真实 `PyTorch 2.15.0 CPU` 探针验证（Ulysses KV 复制、HeadTail Online Softmax 与 `StateDictStager`）、5 组全覆盖单元测试（含 `-O` 与 Python 3.9.6 无 `torch` 环境）、零 Ruff／Mypy 告警及完整实验输出记录。
- **正文、资料、练习、答案与索引是否一致**：一致（已归档至 `wiki/06-training-memory-and-reliability/06-long-context-cp-allocator-and-async-checkpoint/` 并同步更新第 6 章总览、`06.05` 导航与 `SHA256SUMS`、全书总目录、`changelog.md`、`ROADMAP.md` 与本节 `SHA256SUMS`）。

## 勘误与更新

暂无。
