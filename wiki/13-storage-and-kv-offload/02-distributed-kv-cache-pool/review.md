# 审查记录

主题：分布式 KV Cache 池（Mooncake Store／LMCache P2P）：跨节点 RDMA 拉取、热点复制与前缀路由怎样协同？

文章状态：published。审查时间：`2026-12-08T11:17:00+08:00`

技术审查执行者与方式：主代理自审（对照 `Mooncake` `main` `a2d8a51e`、`LMCache` `dev` `7e3161c9` 与 `arXiv:2407.00079v5` / `arXiv:2510.09665v2` 原文及 CPU 仿真）；Python 练习代码由独立子代理 `python-reviewer` 审查并复审通过（`APPROVED`）。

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
| HIGH（Python 独立审查） | `LeaseProtectedPeerPool.put_local` 在命中同尺寸键时未先校验 `existing.quarantined`，可能允许覆盖已进入 DMA 隔离区的缓冲区 | 在 `answers.py` 第 147–148 行补充 `if existing.quarantined: return False`，并在 `test_answers.py` 增加隔离键禁止再入校验 | `python-reviewer` 复审 `APPROVED`，6 项测试通过 |
| HIGH（Python 独立审查） | `lookup_and_lock` 未拦截 `entry.quarantined`，且在检查 `safe_deadline <= now_s` 前就修改了 `lease_expires_at` 与 LRU 顺序 | 先计算并校验 `safe_deadline > now_s` 再遍历去重键并跳过 `entry is None or entry.quarantined`；`complete_rdma_read` 补充显式 `entry_missing` 分支 | `test_lease_protection_eviction_and_quarantine` 全路径通过 |
| HIGH（Python 独立审查） | `_step_mooncake_hybrid` 候选打分用 `t_queue + t_transfer + t_prefill` 串行相加，而执行路径采用 `max(req.arrival_ms + t_transfer, queue_free_ms)` 重叠计算；同时 `select_best_replica` 在 `remote_scoring=False` 且传入 `preferred_hcas` 时意外开启了流数比较，且缺少 `ClusterRoutingConfig`/节点/请求非法值校验 | 统一 `_evaluate_hybrid_candidate` 打分为 `max(t_queue, t_transfer) + t_prefill`；过滤自拉取与低前缀源节点；修正 `select_best_replica` 对 `remote_scoring=False` 的对称行为；新增 `_validate_routing_inputs` 与 `ValueError` 测试，补充 `max_source_fanout` 降幅断言 | 6 项 `unittest` / `-O` 全过，`results.json` 与正文数值同步更新（`avg_ttft_ms`: `59.772 -> 51.170`，`total_rdma_bytes`: `8.00 -> 5.50 GiB`） |
| MEDIUM（Python 独立审查） | 存在超过 50 行的函数、重复的传输与算力时长算式、非测试代码中残留 `assert`、`contains` 冗余方法及部分缺失 docstring | 引入 `ClusterRoutingConfig`、拆出 `_rdma_transfer_ms`／`_visible_prefix_tokens`／`_prefill_ms`／`_try_spill_to_peer` 等小函数，以 `RuntimeError` 替代 `assert`，严格整数校验并补全 docstring | `ruff check`、`ruff format --check`、`mypy --strict` 全零错误，`python-reviewer` 复审 `APPROVED` |
| MEDIUM（技术自审） | 初版 `hotspot-replication-and-prefix-routing.mmd` 与正文第 3.3 节图中将 `512 MiB / 50 GB/s` 写成 `10.2 ms` 与 `~164 ms`（混用二进制 `50 GiB/s`），与第 2.2 节及仿真代码中 `50 GB/s (400 Gbps)` 算得的 `~11.0 ms`／`~172 ms` 口径不一致 | 统一全篇与图源为十进制 `400 Gbps = 50 GB/s` 物理链路带宽口径（`~11.0 ms` 含 `0.3 ms` 控制开销，`k=16` 为 `~172 ms`） | 图源、公式与仿真参数口径完全一致 |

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
| MEDIUM（教学自审） | 第 4.2 节首次提及 `version_epoch` 时仅写了“防 ABA 竞态”，未点明其具体语义；第 6 节练习一详解尚未拆解 `results.json` 中 `p2p_spillover` 的具体数字推导 | 在 `version_epoch` 首次出现处加注“对象版本纪元，防止对象被删并重建后旧副本任务错写”，并在练习一详解补齐 `1000 B` 容量、`70%` 阈值（`768 B` 留本地 + `512 B` 均分给双 Peer）的逐笔账本 | 读者无需翻源码即可核对全部演示数字 |
| LOW（教学自审） | 第 2.3 节需明确区分 Mooncake 仓库里的 `mooncake-store` 与 `mooncake-p2p-store`（Checkpoint 分发），防止初学者把两者混同 | 在第 2.3 节架构对比表中单列说明两者定位、元数据后端（Master vs etcd）与生命周期差异 | 概念边界清晰，对应 `docs/source/design/p2p-store.md` 证据 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`) | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.001s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.001s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 复审 `APPROVED`，保留 2 条非阻断 LOW 备注：独立调用 `HotspotReplicationTracker` 时未显式拦截负数 `used_bytes`，以及个别协调函数略超 50 行）。
- 仍存在的限制与未执行验证：本机无多机 InfiniBand/RoCEv2 网卡与 `ibv_reg_mr` 驱动，未实机压测 `Mooncake TransferEngine` 与 `LMCache P2PL2Adapter` 跨节点吞吐；硬件网络粒度数据与 trace 统计均标明引自 `arXiv:2510.09665v2` 与 `arXiv:2407.00079v5`，CPU 仿真基于可控队列与带宽平分模型验证核心控制闭环。
- 是否达到发布标准及依据：已达到发布标准（固定版本 `Mooncake` 与 `LMCache` 源码及两篇论文证据归档完整，6 项 CPU 单元测试与静态检查全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/13-storage-and-kv-offload/02-distributed-kv-cache-pool/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
