# 审查记录

主题：分级 KV Cache 卸载：GPU HBM 装不下长上下文时，怎样跨 Host DRAM、NVMe 与 GDS 分层存储，带宽拐点和重算边界在哪里？

文章状态：published。审查时间：`2026-12-07T11:21:00+08:00`

技术审查执行者与方式：主代理自审（对照 `LMCache` `dev` `092ab75b`、`Mooncake` `main` `2e4f2c8f` 与 `arXiv:2510.09665v2` / `arXiv:2407.00079v5` 原文及 CPU 仿真）；Python 练习代码由独立子代理 `python-reviewer` 审查与复验。

教学审查执行者与方式：主代理自审。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文与实现，标明简化和差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（Python 独立审查） | `PrefixPreservingTieredCache._insert_l1` 在重新 `admit` 已降级至 L2 的键时未移除 `_l2` 旧副本，导致同一键同时驻留 L1 与 L2 | 在 `_insert_l1` 刷新与新插入路径统一执行 `self._l2.pop(key, None)` 并补充单元测试 `test_readmit_from_l2_and_promote_false_recency` | `python-reviewer` 复审 `APPROVED`，8 项测试通过 |
| HIGH（Python 独立审查） | `simulate_lazy_offload_vs_eager` 中 `free_queue.remove(bid)` 为 $O(N)$ 线性扫描，且 `1 << 60` 魔数偏移用于排序 | 改用 `OrderedDict[int, None]` 实现 $O(1)$ 驱逐与移尾，拆分 `_drain_lazy_candidates` 并用显式元组 `(0, rank, bid)`／`(1, admitted_step, bid)` 排序；同时清理循环内可复用物理块 ID 的 `lazy_resident` 状态 | `ruff check`/`mypy --strict` 零错误，8 项测试通过 |
| HIGH（Python 独立审查） | `analyze_offload_vs_recompute` 与 `run_demo` 超出 50 行函数上限 | 拆出 `_compute_transfer_timing`、`_demo_exercise_1`、`_demo_exercise_2`，仅保留单一职责函数 | `python-reviewer` 复审 `APPROVED` |
| MEDIUM（Python 独立审查） | 浮点校验未拦截 `NaN`/`Inf`；`effective_compute_bps` 单位后缀误导；`unpack_2ltd_chunk_to_paged_kv` 缺 `device` 一致性检查；`promote_l2=True` 受 Pin 阻塞时未更新 L2 LRU 序 | 全部浮点字段补充 `math.isfinite`；重命名为 `effective_compute_flops`；补充 `chunk_2ltd.device != dst_paged_kv.device` 校验；补充失败提升的 `self._l2.move_to_end(key)` 与 5 类单测分支 | 8 项 `unittest` 与 `unittest -O` 均通过 |
| MEDIUM（技术自审） | 初版 `lookup_prefix` 在同时命中 L1 与 L2 并触发 L2→L1 提升时，逆序循环可能把刚命中的 L1 键反手挤出 L1 | 改为先对全部 L1 命中键加保护与读 Pin，再按前缀正序提升 L2 命中键，最后统一逆序重排 MRU 尾部 | 在 `l1_capacity=3` 跨层命中测试与 `run_answers.py` 4-chunk 场景复验通过 |
| LOW（技术自审） | 重构后 `answers.py`／`test_answers.py`／`run_answers.py` 行号与测试总数（`4 → 8`）变更 | 同步刷新正文第 6 节行号锚点与 `8` 项单元测试描述，同时细化 `TokenHasher` 跳过不满块的行为表述 | 行号与测试数目与当前文件完全一致 |

## 第二轮：教学逻辑与表达

- [x] 从基础术语与直觉开始，前置知识完整或有有效链接。
- [x] 小例子、图解、公式和源码服务于同一个核心问题。
- [x] 图解至少一幅，标记、箭头与正文一致，保留必要图源。
- [x] 优化解释包含适用条件、收益来源、代价与失效条件。
- [x] 练习不依赖提前阅读答案，详解包含推导与常见错误。
- [x] 面试追问覆盖基础、实现、选择和排障，并有回答要点。
- [x] 本篇链接和归档路径可用，正文不存在占位符。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（教学自审） | 第 3.2 节初稿将 `c2 (d36db516)` 描述为“在近端”，未直接列出 L1 中留存的完整 4 块顺序，读者对照 `results.json` 时不易一眼对齐 | 明确写出逐出 `c3 (51ef9644)` 后 L1 中由老到新保留 `[c2 (d36db516), c1 (57f286b7), c0 (a41df36b), hot (686f742d)]` | 与 `results.json` 数组逐项吻合 |
| LOW（教学自审） | `Llama-3.1-8B-Instruct` 16-token 单层页精确值为 `65,536 B = 64 KiB`（十进制 `65.5 KB`），而 LMCache 论文正文曾简写为 `62.5 KB` | 正文统一按精确几何算式 `65,536 B = 64 KiB` 推导并复算有效带宽，并在 `references.md` 注明与论文正文的进制口径说明 | 表格与公式全部可按 `65,536 B` 口算复现 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 8 tests in 0.011s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 8 tests in 0.002s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 复审 `APPROVED`，两轮自审无遗留阻断项）。
- 仍存在的限制与未执行验证：本机无 NVIDIA GPU、PCIe 5.0 锁页主机池及 `cuFile`／NVMe GDS 硬件，未编译运行 `mp_mem_kernels.cu` 与 `cufile.py` 实机压测；硬件实测数字（如 `400 Gbps` vs `88 Gbps`、`32 Gbps` 下 `> 256K` 拐点、滑动窗口命中率由 `~85%` 降至 `~45%`）均明确标明来自 `arXiv:2510.09665v2` 与 `arXiv:2407.00079v5`。
- 是否达到发布标准及依据：已达到发布标准（固定版本 `LMCache` 与 `Mooncake` 源码及两篇原始论文证据已完整归档，8 项 CPU 单元测试与静态检查全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/13-storage-and-kv-offload/01-tiered-kv-cache-offloading/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
