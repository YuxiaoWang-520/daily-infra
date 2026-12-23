# 审查记录

主题：分布式 KV 池与 Agentic 沙箱全局编排：跨机 RDMA 缓存池如何实现多租户盐值命名空间隔离、热点配额防挤占与长上下文回源干扰隔离？

文章状态：`published`（正文、两道纯 CPU 标准库代码练习、独立 `python-reviewer` 两轮代码审查修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-23T11:10:00+08:00` 至 `2026-12-23T11:24:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文技术事实、Mooncake／LMCache 上游源码定位与论文对照由主代理自审（非独立第三方审查）；`code/` 目录全部 3 份 Python 文件（`exercises.py`、`answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成两轮审查并最终给出 **`APPROVE`**。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应跨节点分布式 KV 池（Mooncake Store／Conductor 与 LMCache Coordinator／P2P）在多租户场景下的三类真实故障：全局索引／共享池盐值旁路、噪声邻居跨机挤占以及长上下文回源拖垮在线请求。
- [x] 已实际更新并固定 `kvcache-ai/Mooncake` `main` @ `801c6971faaa0cdb98be73011d5d08ea97d07d97` 与 `LMCache/LMCache` `dev` @ `ef784ecd9898b6a894d1a6b3b53c8c35143532dd`，归档 `24` 份上游源码／设计摘录、双方 `LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 论文核对：已对照 `Mooncake`（`arXiv:2407.00079v5`）、`LMCache`（`arXiv:2510.09665v2`）、`PROMPTPEEK`（NDSS 2025）与 `Continuum`（`arXiv:2511.02230v7`），并在 [evidence/paper-notes.md](evidence/paper-notes.md) 中明确记录论文原型与最新上游多租户控制面的演进差异。
- [x] 源码入口、函数签名、配置默认值与公式推演全部对照固定 commit 逐行核对。
- [x] Hamilton 最大余数法按容缩放（`52,428,800 + 29,959,314 + 22,469,486 = 104,857,600 B`）、四模式噪声邻居隔离对比与 L1 回源水位／优先级门控仿真均通过纯 CPU 实测复现。
- [x] 两道代码练习均含起始模板、参考实现、11 项单元测试与 CLI JSON 导出，Python `3.9.6` 下 `unittest` 与 `unittest -O` 均全部退出 `0`。
- [x] CPU 离散仿真与生产多机 RDMA／GPU／NVMe 拓扑未测边界已明确标注。
- [x] 参考资料、源码摘录、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 两轮审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`simulate_lmcache_isolated_pool` 若存在空桶（配额 `0`）或单步超容量写入，可能选出空桶提前终止淘汰或触发 `max()` 空序列异常导致容量超分 | 抽提 `_apply_lmcache_step`，前置跳过超池大对象，并将淘汰候选严格限定在非空桶 `[s for s, b in per_salt_lru.items() if b]` | `test_pool_edge_cases_get_dup_oversized_and_account_guards` 通过 |
| HIGH | 独立 `python-reviewer` #2：`can_admit_prefetch` 在检查物理空闲空间前先命中 `idle_bypass`，且 `simulate_l1_backfill_isolation` 在准入前提前扣减了冷 L1 缓存 | 重构 `can_admit_prefetch`（接收 `PrefetchAdmissionState`）先校验物理空闲 `cap - used - lookup >= request`，并延后至 `admitted=True` 后再实扣冷 L1 驱逐 | `test_can_admit_prefetch_physical_and_idle_bypass` 与 `watermark_and_admitted` 通过 |
| HIGH | 独立 `python-reviewer` #3：6 个公开函数使用 `Dict[str, Any]` 作为返回类型标注 | 替换为显式 `TypedDict` 定义（`PoolIsolationResult`、`MooncakePoolResult`、`BackfillSimResult`、`PromotionGateResult` 等） | 全部 3 份 Python 文件零 `Any` 返回注解 |
| HIGH | 独立 `python-reviewer` #4：`answers.py` 有 5 个函数超过 50 行、`can_admit_prefetch` 等 4 个函数超过 5 参数，部分嵌套达 5 层 | 分组配置与状态数据类（`PrefetchAdmissionState`、`BackfillSimConfig`、`LmcacheEvictionConfig`、`PromotionGateConfig` 等）并拆分私有辅助函数 | AST 核查：3 文件所有函数均 `<= 50` 行、`<= 5` 参数、行长 `<= 100` |
| MEDIUM | 独立 `python-reviewer` #5—#10：`global_lru` 使用冒号分隔键、`size_bytes < 0`/带宽为 `0`/比例越界未校验、`exercises.py` 与 `answers.py` 命名微偏、未使用导入 `field`/`Set` 与死字段 `writes_in_flight`、边界测试覆盖不足 | 改用 `(tenant_id, key)` 元组键、补全全部输入边界 `ValueError` 校验、`queue.popleft()`、`exercises.py`/`answers.py` 签名完全对齐，单测扩至 11 项 | `unittest` 与 `unittest -O` 均 `11/11 OK` |
| LOW | 独立 `python-reviewer` #11：`cache_salt=""` 在 `vllm_v1` 与 `sglang` 之间对空串处理不一致 | 统一将 `""` 归一化为 `None`（无盐）并在 docstring 与单测中显式验证 | `test_cross_engine_salt_orthogonality_and_boundaries` 通过，二轮获 **`APPROVE`** |
| MEDIUM | 技术自审：正文 `§4.3` 引用 `master_config.h#L215-L222` 实际为 `offload_on_evict` 段，`promotion_*` 字段位于 `#L229-L237` | 核对上游 `.cache/upstream/Mooncake` 原文并更正为 `master_config.h#L229-L237` | 与上游固定 commit `801c6971` 完全一致 |
| MEDIUM | 技术自审：重构后 `can_admit_prefetch` 改用 `PrefetchAdmissionState` 且先检验物理剩余容量，需同步正文 `§6` 描述 | 更新正文 `§6` 练习二约束描述与接口顺序 | 正文与 `exercises.py`/`answers.py` 完全一致 |

## 第二轮：教学逻辑与表达

- [x] 上承 `04.11`（单机 `cache_salt`）、`12.04`（多机 KV 路由）与 `13.02`（分布式 KV 缓存池），把隔离、配额与回源编排串联为第 13 章完整收官闭环。
- [x] 第 2 节先以手算小例子建立三笔底账（`'\0'` 隔离键、`128 MiB` 池 `33.3% -> 100%` 留存对比、`512 MiB` L1 水位门控账本），并重点澄清“节点本地 `/quota` 与 Coordinator `/quota` 混用清零事故”。
- [x] 含两幅原创 Mermaid 教学逻辑图（[multi-tenant-kv-pool-isolation.mmd](figures/multi-tenant-kv-pool-isolation.mmd) 与 [backfill-and-promotion-isolation.mmd](figures/backfill-and-promotion-isolation.mmd)），标记与正文完全一致。
- [x] 明确标注 CPU 确定性仿真与未执行的跨机 RDMA／GPU／NVMe 实机压测边界。
- [x] 两道代码练习均自包含，折叠详解提供运行命令、实测 JSON 结果对照与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证 4 个层次。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 正文 `§6` 练习一命令行含重复目录段 `05-distributed-kv-offload/`、冗余备注句，且测试条目随审查扩展由 `9` 变为 `11` | 修复完整运行路径、删去冗余括号并同步为 `Ran 11 tests` | 命令行可直接复制执行 |
| MEDIUM | `code/README.md` 尚未创建，正文顶部、第 6 节及 `references.md` 均存在对该入口的链接 | 补全 [code/README.md](code/README.md)，梳理文件列表、验收指标与 `wiki/` 运行命令 | `verify_wiki.py` 全链接核验通过 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.9.6（纯标准库） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code -p "test_*.py" -v` | 退出码 `0`，`Ran 11 tests in 0.001s OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code -p "test_*.py" -v` | 退出码 `0`，`Ran 11 tests in 0.001s OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值仿真导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/code/answers.py --output-json wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/evidence/runs/cpu/results.json` | 退出码 `0`，完整输出与正文、练习一致 | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 文件完整性与全库结构核验 | macOS `shasum -a 256` + `verify_wiki.py` | `shasum -a 256 ... > evidence/SHA256SUMS` & `PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_wiki.py --run-tests` | 归档后全库核验通过 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 二轮复审给出 **`APPROVE`**，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：本机无多机 RDMA NIC（`TransferEngine`）、S3／共享 NVMe 后端及 GPU 推理集群，未实机编译运行 Mooncake C++ Master 二进制或测试端到端多机 P99 TTFT；正文实验数据为 Python 3.9.6 确定性离散仿真输出，生产硬件表现以各线上部署拓扑实测为准。
- **是否达到发布标准及依据**：达到发布标准——具备 `Mooncake@801c6971` 与 `LMCache@ef784ecd` 固定 commit 源码摘录、4 篇核心论文阅读对照笔记、2 幅原创 Mermaid 图源、通过独立代码审查（`APPROVE`）的 11 项 CPU 单元测试与完整实验输出、以及全库结构校验与 SHA-256 清单。
- **正文、资料、练习、答案与索引是否一致**：一致（已归档至 `wiki/13-storage-and-kv-offload/05-distributed-kv-agent-sandbox-orchestration/`，并同步更新第 13 章总览、`13.04` 导航与校验和、全书总目录、`changelog.md` 与 `ROADMAP.md`）。

## 勘误与更新

暂无。
