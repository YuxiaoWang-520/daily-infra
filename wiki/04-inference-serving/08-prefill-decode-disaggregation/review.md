# 审查记录

主题：Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？

文章状态：`published`。审查时间：`2026-12-02T16:32:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文与证据为本节撰写代理自审；`code/` 目录 Python 实现与测试额外经过独立 `python-reviewer` 子代理专项审查（核验全部公式并提出 0 CRITICAL、5 HIGH、4 MEDIUM、2 LOW，已全部修复并复验）。

教学审查执行者与方式：本节撰写代理（自审，非独立审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应严格双 SLO 下混布推理集群的真实瓶颈，核心结论均有固定源码、三篇一手论文与 CPU 可复算模型支撑。
- [x] 实际只读检阅本地已拉取的 vLLM `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（获取时间 `2026-12-02T15:23:12+08:00`），未修改 `.cache/upstream/*`。
- [x] 核对 `base.py`、`kv_transfer_utils.py`、`gpu/kv_connector.py`、`scheduler.py`、`nixl/connector.py`、`nixl/tp_mapping.py`、`nixl/base_scheduler.py`、`nixl/pull_scheduler.py`、`nixl/push_scheduler.py`、`nixl/base_worker.py`、`nixl/pull_worker.py`、`nixl/utils.py`、`lmcache_connector.py` 及两篇 NIXL 设计文档的精确行号与固定 commit 永久链接。
- [x] 核对 DistServe（OSDI 2024）、Splitwise（ISCA 2024）与 Mooncake（FAST 2025）三篇论文元数据与核心机制，并明确标注与当前 vLLM V1 落地的差异（特别是 NIXL 未启用逐层推送这一事实）。
- [x] 70B GQA／MHA／FP8 字节账本、二进制 `GiB` vs SI `GB/s` 换算、两阶段流水闭式解与临界有效带宽 $B^*$、64 卡 P:D 配比规划及 8 请求租约仿真数据全部可复算，与 [results.json](evidence/runs/cpu/results.json) 一致。
- [x] 两道代码练习具备完整契约、参考实现、参数边界校验、独立 `python-reviewer` 审查闭环与 16 项单元测试；`ruff`、`mypy --strict` 与普通／`-O` 双模式单测均全部通过，CLI 实际产出 JSON。
- [x] 理论解析账本、CPU 离散仿真与真实多机 GPU／RDMA 压测边界严格区分，未捏造 GPU 延迟或线上吞吐数字。
- [x] 15 份原样上游片段、Apache-2.0 `LICENSE`、论文笔记、图源、实测日志与 `evidence/SHA256SUMS` 均归档于本节目录。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（独立 `python-reviewer`，已修复） | `simulate_kv_leases` 的心跳循环按 P 侧 `expiry` 门控且直接推进到 `t_read_end`，导致在 `enable_stale_read_guard=True` 下可能越过 D 侧 `modelled_expiry` 发送僵尸心跳，并在读前门禁（`pre_expired`）拒读时仍错误记录 `read_end_s = t_read_end` | 拆分为阶段 1（`[t_enter_d, min(t_read_start, crash_time))`）与阶段 2（仅当 RDMA READ 真正启动后推进至 `min(t_read_end, crash_time)`），心跳改按 D 侧可观测截止时间门控，读前拒读立即停止心跳并记录 `read_end_s=None` | 新增 `test_pre_read_decline_stops_zombie_heartbeats_and_clears_read_end` 与 `test_post_read_expired_guard_records_read_end`，复跑 `results.json` 中 `req_5_router_stall` 的 `read_end_s` 已为 `null` |
| HIGH（独立 `python-reviewer`，已修复） | `analyze_kv_transfer_overlap` 在 `num_layers == 1` 且 `request_overhead_ms == 0` 时，两分支相等导致 `is_transfer_exposed` 被误判为 `False`（实际 100% 传输暴露） | 将判定改为 `(crossover_bw_gb_s is None) or (network_bound_branch_ms > compute_paced_branch_ms + _FLOAT_EPS)` | 新增 `test_single_layer_always_exposed` 通过 |
| HIGH（独立 `python-reviewer`，已修复） | `_validate_lease_request` 未校验 `d_crash_after_enter_s` 的有限性（`NaN`／`inf` 可绕过 `< 0` 检查）；`evaluate_fixed_pd_split` 对自动缩放后的 `coloc_kv_cap` 做 `int(round(...))` 在极小槽位（`< 0.5`）时归零触发 `ZeroDivisionError` | 对 `d_crash_after_enter_s` 补充 `not math.isfinite(...)` 校验；`_kv_limited_decode_qps` 改为接受 `float` 且移除冗余 `int(round(...))` | 新增 `NaN`/`inf` 异常单测与 `test_small_auto_scaled_coloc_kv_cap_no_zero_division` 全部通过 |
| HIGH（独立 `python-reviewer`，已修复） | `simulate_kv_leases` 长达 172 行且包含嵌套 `else: if:`，圈复杂度偏高 | 提取 `_advance_heartbeats` 与 `_simulate_single_request_lease` 辅助函数并拍平 `elif` 分支，使主函数缩至约 45 行且接受 `Sequence[LeaseRequest]` | `ruff`、`mypy --strict` 与 16 项双模式单测全部通过 |
| HIGH（自审，已修复） | 初版 `evaluate_fixed_pd_split` 在计算异构 TP（`gpus_per_p=2, gpus_per_d=8, gpus_per_coloc=8`）混布基线时误用 2 卡 P 速率，导致异构 RAG 倍率虚高至 `4.73×` | 为 `ClusterNodeBudget` 新增 `coloc_prefill_tok_per_s`／`coloc_decode_tok_per_s`，缺省时按 GPU 比例归一化，并在异构套件中设定合理 TP8 混布速率（`30,000`／`5,600`） | 异构 RAG／Chat／CoT 倍率回落至 `1.50×`、`1.58×`、`1.38×`，单测全部通过 |
| MEDIUM（独立 `python-reviewer`，已修复） | 未运行时校验非法 `config.policy` 与非 `heartbeat_lease` 下的负心跳参数；`plan_pd_pool` 在 4 位小数取整后排序并含不可达分支；`run_answers.py` 先开文件再计算序列化且未拒绝对符号链接目录写入；`test_answers.py` 存在裸 `assert` 在 `-O` 下会被剥离 | 补全策略白名单与全字段有限非负校验；新增 `_evaluate_fixed_pd_split_raw` 按未取整浮点排序并用 `max(...)` 消除死分支；`run_answers.py` 改为先校验路径与符号链接、内存完成 `json.dumps` 后再以 `"x"` 模式写入并补充 `main` docstring；测试替换 `assert` 为 `self.fail(...)` 并补齐多轨并行、`balanced` 与 CLI 碰撞回归测试 | `mypy --strict` 零错误，普通与 `-O` 模式 16 项单测全绿 |
| LOW（独立 `python-reviewer` & 自审，已修复） | 修正 3 处过时注释（`answers.py` 400 Gbps 暴露描述、32 vs 64 GPU、t=52..56s）、提取 `_FLOAT_EPS`／`_RATIO_EPS` 常量、心跳时间改用 `t_enter_d + k * interval` 消除浮点累加漂移；核实 `base.py` 真实行号避免头部元信息偏移 | 全部修正并由脚本重抓 15 份带精确行号的上游源码片段 | `ruff check`、`ruff format --check`、`mypy --strict` 均退出 `0` |

## 第二轮：教学逻辑与表达

- [x] 从 70B 在线服务开启 Chunked Prefill 仍陷入 TTFT／ITL 与 TP 调参死循环的真实场景切入，主问题贯穿全文。
- [x] 先建立计算受限 vs 显存带宽受限直觉、Goodput 定义与 `GiB` vs `GB/s` 单位辨析，再用 70B 字节账本与 4 层手推例子引出闭式公式与源码，逐步深入。
- [x] 时序图源 [figures/pd-disaggregation-timeline.mmd](figures/pd-disaggregation-timeline.mmd) 与正文 Mermaid 图逐字一致，无 HTML 标签，符号与正文及源码方法名严格一致。
- [x] 工程选择部分不仅给出正收益场景，还用实算数字揭示了“长 Prompt 下 D 池 KV 容量收缩（BF16 RAG 仅 `1.09×` → FP8 KV 升至 `1.29×`）”与“静态配比遇 CoT 漂移跌至 `0.45×`”两大反例，并列出 4 类不适用条件与 4 步实测门禁。
- [x] 两道练习题干独立于答案，详解使用 `<details>` 折叠并列出常见错误与硬件验证边界。
- [x] 面试追问覆盖基础解释、实现分析（2 题）、方案选择与排障验证四个层次。
- [x] 正文无占位符，中文全角标点与 CJK／Latin 空格规范统一；前置链接与本节内部归档链接均核对准确。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 初版测试预设同构 TP=4 的 BF16 RAG 场景 Goodput 倍率 `> 1.2`，实测仅 `1.0923×`，追查发现这是真实物理效应：PD 拆分缩小了存 Decode KV 的机器数，长 8K Prompt 撞上 D 侧 Little's Law KV 槽位天花板 | 将这一真实发现转化为正文第 5.1 节的核心教学洞见，并在练习二套件中新增“D 侧启用 FP8 KV（槽位翻倍）”对照，把 RAG 收益提升至 `1.29×` 并衔接跨章 `08.06` | `results.json` 与正文表格、单测断言三处完全一致 |
| LOW（已核验） | 检查全篇是否误把 `NixlConnector` 写成逐层推送，或混淆 Mooncake arXiv 初版与 FAST 2025 正式版题名 | 正文第 4.3 节专段展示 `nixl/connector.py#L332-L344` 空实现并对比 `LMCacheConnectorV1`；`paper-notes.md` 与 `references.md` 同时标明 Mooncake 两个版本题名 | 与一手代码和论文检索记录完全一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache wiki/04-inference-serving/08-prefill-decode-disaggregation/code` | 退出 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check wiki/04-inference-serving/08-prefill-decode-disaggregation/code` | 退出 `0`（全部已格式化） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy `2.4.1`，Python `3.12.16` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null wiki/04-inference-serving/08-prefill-decode-disaggregation/code` | 退出 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通） | macOS arm64 CPU，Python `3.12.16` | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/04-inference-serving/08-prefill-decode-disaggregation/code -p "test_*.py" -v` | 退出 `0`（`Ran 16 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s wiki/04-inference-serving/08-prefill-decode-disaggregation/code -p "test_*.py" -v` | 退出 `0`（`Ran 16 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验数据导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/04-inference-serving/08-prefill-decode-disaggregation/code/run_answers.py --output-dir wiki/04-inference-serving/08-prefill-decode-disaggregation/evidence/runs/cpu` | 退出 `0`（导出 `results.json`） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | 本节全部归档文件 | 生成并逐条校验 `evidence/SHA256SUMS` | 退出 `0`（全部条目哈希一致，零缓存残留） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`
- **仍存在的限制与未执行验证**：本节仅在 CPU 环境下执行了第一性原理 KV 传输解析模型、P:D 容量规划器与租约状态机离散仿真（16 项双模式单测与 `mypy --strict` 全部通过），未在真实多机 GPU／IB／RoCE 集群上运行 NIXL GPUDirect RDMA 带宽基准或 70B 端到端 Goodput 压测；代码部分经过独立 `python-reviewer` 审查并闭合全部问题，正文与教学两轮仍为撰写代理自审。
- **是否达到发布标准及依据**：达到本仓库完整 Wiki 小节的发布标准——固定 commit 的 vLLM 一手源码与设计文档、三篇代表论文阅读笔记、可复算数值账本与 Mermaid 图源、两道 CPU 可执行代码练习与 16 项双模式单测、`ruff` + `mypy --strict` 检查以及完整证据与校验和清单均已闭合。
- **正文、资料、练习、答案与索引是否一致**：本节目录内所有文件与交叉链接均已逐项核对一致；全库索引与章总览更新（`wiki/04-inference-serving/README.md`、`wiki/index.md`、`wiki/changelog.md`、`ROADMAP.md`）按职责边界交由父流程统一完成并运行全局 `verify_wiki.py`。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer` 审查修复 `code/` 中 5 项 HIGH、4 项 MEDIUM 与 2 项 LOW 问题（心跳门控与读前拒读 `read_end_s=None`、`L=1` 暴露判定、崩溃时间有限性校验、极小 KV 槽位归一化、函数拆分、未取整排序、CLI 原子序列化与防符号链接、16 项双模式回归单测及 `mypy --strict`），重跑全部验证并更新 `evidence/runs/` 与 `evidence/SHA256SUMS`。
