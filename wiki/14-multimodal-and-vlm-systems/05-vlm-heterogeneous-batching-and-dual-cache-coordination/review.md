# 审查记录

主题：多模态推理服务异构批处理与 KV/Encoder 双级弹性缓存协同：EPD 分离下混合请求队列、双级缓存一致性与 SLO 保障怎样设计？

文章状态：published。审查时间：`2026-12-29T11:20:00+08:00`

技术审查执行者与方式：主执行者与独立技术/教学审查 subagent（`reviewer`，会话 `449c35fc` 首轮审查 + `4338ff3f` 复验），代码另由独立 Python 审查 subagent（`python-reviewer`，会话 `0f25884e` 首轮审查 + `f93672f4` 复验）完成两轮核验（`mypy` 未安装，主执行者另行执行完整 `unittest` / `-O` / `ruff` / CLI 复验）。

教学审查执行者与方式：独立技术/教学审查 subagent（`reviewer`，会话 `449c35fc` 首轮审查 + `4338ff3f` 复验）配合主执行者终审。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间（`vllm` `435d0b6e032d4b4f36589b93774c0b8d806c1bef` 与 `sglang` `2c38b13c80931804c166c8008908f257ed25950a`）。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文（`arXiv:2505.12658v1` HydraInfer、`arXiv:2507.10069v1` ElasticMM、`arXiv:2501.05460v1` EPDServe）与实现，标明简化和差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正（技术证据与独立 Python 代码审查）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **CRITICAL** | 独立 Python 审查（`0f25884e`）发现 `ECCPUAdmissionPool._reclaim_waiting_admissions` 未把 `req_id` 自身与活跃 `running` 请求排除出 `victims`，且会自回收并遗留 `reserved_by_key` 永久泄漏 | 新增 `_running_owners` 集合追踪活跃 running 所有者，`_reclaimable_victims` 严格排除 `req_id` 与 `_running_owners`，`claims` 就地更新前不再错误释放自身 | `f93672f4` 复验通过，并补充 `test_ec_cpu_running_protection_reclaim_atomicity_and_heap` 回归通过 |
| **HIGH** | 独立技术审查（`449c35fc`）发现 `README.md` 将 vLLM `skip_request()` 描述为“移至队尾”，而 `scheduler.py` L1197–1209、L1870–1871 实际将其暂存 `step_skipped_waiting` 并在步末 `prepend_requests` 放回 `waiting` **队首** | 修正 `README.md`、图 2 与 `references.md` 为“暂存跳过本步并在步末放回 `waiting` 队首”，并补充归档 `scheduler.py` L1197–1209 与 L1868–1892 | `4338ff3f` 复验通过 |
| **HIGH** | 独立技术审查（`449c35fc`）发现 `sglang-mm-opaque-suffix-v1` 与 `unsafe < len(ids)` 位于 `mm_prefix_key.py` L19–91 而非 `prefix_identity.py`，且未归档至本地 excerpt | 增补归档 `mm_prefix_key.py` L19–91 与 `mm_cache_proof.py` L1–98，明确拆分非因果整请求隔离（`prefix_identity.py`）与异常 Span 透明尾部隔离（`mm_prefix_key.py`） | `4338ff3f` 复验通过 |
| **HIGH** | 独立 Python 审查（`0f25884e` + `f93672f4`）发现 `_reclaim_waiting_admissions` 在回收失败时仍逐个驱逐受害者，且初版可行性预检扫描 `self.reserved_by_key` 重复计算了 `req_id` 自身放弃的独占键 | 改为仅扫描 `victims` 实际持有的 `self.claims[v]` 计算 `max_reclaimable`，预检不满足则直接返回 `False` 且不驱逐任何受害者 | 主执行者复测 `test_ec_cpu_running_protection_reclaim_atomicity_and_heap`（含 `pool2` 回归）通过 |
| **HIGH** | 独立 Python 审查（`0f25884e`）发现 `DualCacheCoordinatedScheduler` 在 EC 命中后遭遇 KV OOM 回滚会破坏原 `ec_freeable` FIFO 序，且未校验重复 `req_id`；`simulate_heterogeneous_batching` 未校验重复 `req_id`；`route_multimodal_epd_request` 未对同一请求内重复 `mm_hash` 去重 | 在 `schedule_step` 入口校验 `req_id` 唯一性及未入驻 KV，回滚通过 `_rollback_step_attempt` 按原 `saved_freeable_order` 恢复 FIFO；仿真器增加 `req_id` 去重校验；路由器增加 `seen_hashes` 去重 | `f93672f4` 复验与最终 `10/10` 单元测试通过 |
| **MEDIUM** | 独立审查汇总了若干签名／行号／归档细节：`README.md` `_restore_evicted_entry(..., last=False)` 传参误写、图 2 签名简写、`mm_schedule.py` 与 `mm_cache_proof.py` 行范围偏窄、`disagg_encoder.md` L713–715 上下文标明不足、部分指标与配置文件未归档；代码侧包含 `reserve_admission` 块数不匹配检查、`pinned_ranks` `bool` 校验、`joint_kv_first` 最小序对齐、辅助函数拆分及测试覆盖扩展 | 已全部补齐 `cpu/metrics.py`、`mooncake/{config,metrics}.py`、`tiering/config.py` 归档片段，修正正文签名／行号／上下文说明，重构代码辅助函数并把 `test_answers.py` 从 8 项扩充至 10 项全边界覆盖 | `4338ff3f` 与 `f93672f4` 复验通过，最终全套测试与 `ruff` 零警告通过 |

## 第二轮：教学逻辑与表达

- [x] 从基础术语与直觉开始，前置知识完整或有有效链接。
- [x] 小例子、图解、公式和源码服务于同一个核心问题。
- [x] 图解至少一幅，标记、箭头与正文一致，保留必要图源（两幅 Mermaid 图均有本地 `.mmd` 图源）。
- [x] 优化解释包含适用条件、收益来源、代价与失效条件。
- [x] 练习不依赖提前阅读答案，详解包含推导与常见错误。
- [x] 面试追问覆盖基础、实现、选择和排障，并有回答要点。
- [x] 本篇链接和归档路径可用，正文不存在占位符。

### 实际发现与修正（教学逻辑）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| **LOW** | 独立审查（`449c35fc`）指出图 1 与图 2 标题使用了半角括号 `*(...)*`，图 1 中的 `max_num_encoder_input_tokens` 未在正文说明，混合负载编号 `第 3、7、11、14 号` 未标注 `0-indexed`，以及 Prometheus `_total` 后缀与注册基名差异 | 改用全角中文括号 `（...）`，在 §4.1 说明 `max_num_encoder_input_tokens` 与 `encoder_compute_budget` 对应关系，标注 `0-indexed` 编号与 `dp_shards=2`，在 §5.3 注明计数基名与 `_total` 后缀关系 | `4338ff3f` 复验通过 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（标准） | macOS, Python 3.9.6 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`（10/10 OK） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | macOS, Python 3.9.6 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`（10/10 OK） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示 | macOS, Python 3.9.6 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，生成验证 JSON | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| Ruff 静态与格式检查 | macOS, ruff 0.17.8 | `ruff check --no-cache code && ruff format --no-cache --check code` | 退出码 `0`（`All checks passed!`，`5 files already formatted`） | [ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | 未执行 | — | 环境未安装 `mypy`，已记录未执行 | — |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：无（0 项）。
- 仍存在的限制与未执行验证：本机无 `mypy` 未执行严格静态类型检查；本机无 NVIDIA GPU 与 RDMA NIC，练习均在 CPU 通过状态机与离散事件仿真验证，真机 HBM 显存占用、NIXL/MoRI-IO RDMA 延迟与 `EMABackpressureDetector` 磁盘水线需在对应硬件环境实测。
- 是否达到发布标准及依据：达到发布标准。独立双维度审查与两轮独立 Python 代码审查的 CRITICAL/HIGH/MEDIUM 问题均已修复并复验通过，全部 10 项单元测试（含 `-O`）、CLI 实算与 `ruff` 检查均在最终修改后通过。
- 正文、资料、练习、答案与索引是否一致：一致，且与 `evidence/runs/cpu/results.json` 数值一一对应。

## 勘误与更新

暂无。
