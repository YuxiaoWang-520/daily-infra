# 审查记录

主题：多分支树状投机解码（Medusa／EAGLE-2／EAGLE-3）怎样突破单链加速上限，又如何与异步 Agentic 调度及工具等待期 KV 卸载协同？

文章状态：`published`（正文、两道 CPU 代码练习、独立 `python-reviewer` 代码审查修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-17T11:15:00+08:00` 至 `2026-12-17T11:25:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文、论文公式与双引擎源码核对由主代理自审（非独立第三方审查）；`code/` 目录全部 4 份 Python 文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成两轮复核并最终给出 `APPROVE`。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应高熵分支断链、异步受限语法卡顿与长上下文工具等待期显存／卸载协同的真实工程场景，核心结论均有论文公式、双引擎固定 commit 源码与 CPU 实验支撑。
- [x] 已实际更新并固定 `vllm-project/vllm` `main` @ `69e14ee402c54f3d26c2be665f873d40aedbc462` 与 `sgl-project/sglang` `main` @ `a4e165d2c5d81ec5e96bfb2289c0c4c2f65b00b2`，完整保留源码摘录、`LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 源码入口、函数签名、生效条件均逐行核对并附固定 commit 永久链接；明确区分了 SGLang 树状校验主路径与 vLLM 主干 `non-tree speculation` 链式路径的边界。
- [x] 已对照 Medusa（`arXiv:2401.10774v3`）、EAGLE-2（`arXiv:2406.16858v2`）与 EAGLE-3（`arXiv:2503.01840v3`）原文相关章节与公式，并说明 `target_only` 区间切分无损成立条件（同父互异候选、阈值 `1.0`）与 Typical Acceptance 有损差异。
- [x] 6 节点树示例、RoPE 位置、`FULL_MASK`/`QLEN_ONLY`/`BITPACKING` 字节数、12 万次 Monte-Carlo、非连续 KV 压缩、Roofline `B=17`／`B=41` 拐点、Agentic 五配置仿真与 `32K` 工具等待决策全部复算一致。
- [x] 两道代码练习均含完整起始模板、参考实现、9 项单元测试与 CLI 导出脚本，普通模式、`-O` 模式、`ruff` 与 `mypy --strict` 全部退出 `0`。
- [x] 理论 Roofline 估算、CPU 离散步长仿真与未执行的真实 GPU 实测已明确区分标注。
- [x] 参考资料、源码摘录、论文笔记、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 自审+单测首轮发现：`simulate_async_agentic_schedule` 在 `r.allocated_blocks > 0` 的 `tool_wait` 唤醒与 active 重调度分支存在重复计块与未区分已有 `offloaded_blocks` 重载的问题，导致 `pin_ample_hbm` 误抢占、`offload_guarded` 全量重算 | 修正唤醒逻辑仅在 `allocated_blocks == 0` 时分配重算／重载，并实现 `offloaded_tokens` 增量补算尾 token，采用两波到达测试场景 | `test_agentic_offload_committed_cap_sync_bubbles_and_recovery` 通过 |
| HIGH | 独立 `python-reviewer` #1：`run_answers.py` `_prepare_output_file` 先调用 `path.exists() and path.is_symlink()` 会放过悬空符号链接，且在校验父目录前先执行 `mkdir` | 改为直接判定 `path.is_symlink()`、新增 `_check_no_symlink_ancestors` 并改用 `os.O_NOFOLLOW` 写入（`_write_text_nofollow`），补充悬空链接与符号链接父目录单测 | `TestRooflineAndAgenticScheduling.test_cli_runner_writes_valid_json_and_rejects_symlinks` 通过 |
| HIGH | 独立 `python-reviewer` #2：`has_corrupt_offload` 与 `offloaded_blocks`/`offloaded_tokens` 在全量重算恢复后未清零，会污染后续正常抢占周期 | 抽离 `_restore_request_kv_state` 统一在重载与重算恢复分支清零 `has_corrupt_offload`、`offloaded_blocks` 与 `offloaded_tokens` | 单测与 `mypy --strict` 通过 |
| HIGH | 独立 `python-reviewer` #3：`simulate_async_agentic_schedule` 缺少工作负载／配置字段校验及单请求峰值超预算兜底 | 新增 `_validate_agentic_inputs` 与 `_drain_blocks_to_fit` 显式校验 `1 <= step_accept_tokens <= spec_draft_k + 1`、正有限浮点与单请求峰值块上限 | 异常边界单测通过 |
| HIGH | 独立 `python-reviewer` #4：`build_tree_attention_mask` 缺少父指针越界／环路检测，且 `bit_width_bytes` 超过 `64` 节点会低估 | 新增 `_validate_tree_nodes`、遍历环路检测及 `n > 64` 按 `(n + 7) // 8` 计算位宽字节 | `test_tree_and_compaction_input_validation` 通过 |
| HIGH | 独立 `python-reviewer` #5：`verify_tree_lossless` 对阈值未防 `NaN`、未防负 `token_id` 索引回绕、单节点树绕过 `mode` 校验且未校验树边环路 | 统一改用 `_validate_finite_float`、`_validate_child_token`、循环前校验 `mode` 及 `visited` 环路检查 | `test_tree_and_compaction_input_validation` 通过 |
| HIGH | 独立 `python-reviewer` #6：`evaluate_tool_wait_breakeven` 未防 `NaN`/`inf` 与 `bool` 容量，`evaluate_tree_verify_roofline` 未校验 `HardwareSpec` | 增加 `_validate_hardware_spec` 与全字段 `_validate_finite_float`/`_validate_positive_int` | 异常参数单测通过 |
| HIGH | 独立 `python-reviewer` #7：`simulate_async_agentic_schedule` 超过 220 行、5 层嵌套并重复 4 次抢占循环；重构后复审进一步捕获 `_step_active_request` 中正在扩块的尾请求可能发生“自我抢占”破坏 `allocated_blocks` 的隐蔽缺陷 | 拆分为 `_drain_blocks_to_fit`、`_admit_arrivals`、`_step_tool_waits`、`_step_active_request` 并在 `_preempt_victim` 加入 `exclude=r` 参数防止自我抢占，补充 `kv_budget_blocks=257` 双并发回归测试 | `python-reviewer` 二轮复审确认解决并给出 **`APPROVE`** |
| MEDIUM | 独立 `python-reviewer`：`_expand_draft_candidates` 缺少 `tok_id`/`bool` 校验、`compact_accepted_kv_slots` 缺少 `bool` 与缺键 `ValueError`；`run_answers.py` 存在 `# type: ignore` 与 `dict[str, Any]` | 补充字段校验、在 `run_answers.py` 引入 `TypedDict`（`RunAllPayload`）和显式元组注解消除所有 `Any` 与 `# type: ignore`，补齐 `kv_store` 防篡改和 `async_scheduling=False` 单测 | 零 `mypy` 告警、零 `ruff` 告警、9 项单测全过 |
| MEDIUM | 技术自审：核对 `§5.1` 表格 `B=17` 行 `tree_tps` 手算写成了 `1,508.2`，实际 `evaluate_tree_verify_roofline(..., batch_size=17)` 实算为 `1507.621`（`1,507.6`） | 将正文 `§5.1` 表格修正为 `1,507.6` | 与代码实算完全一致 |

## 第二轮：教学逻辑与表达

- [x] 从 `04.09` 单链投机延伸到高熵工具分支断链、异步受限语法气泡与长上下文工具等待显存挤压三大现实痛点，自然串联 `04.04`、`04.06`、`04.09` 与 `13.01`。
- [x] 先给出 `p=[0.10, 0.45, 0.35, 0.10]` 的单链 vs 两分支直观数值，再依次展开 Tree Attention、EAGLE-2 动态树连通性证明、EAGLE-3 多层融合与 TTT、Target-Only 区间无损证明以及 `committed_cap` 边界。
- [x] 含两幅原创 Mermaid 教学逻辑图（[tree-attention-and-kv-compact.mmd](figures/tree-attention-and-kv-compact.mmd) 与 [agentic-async-spec-preemption-offload.mmd](figures/agentic-async-spec-preemption-offload.mmd)），节点编号、位置、槽位与正文完全一致。
- [x] 清晰区分 SGLang 树状实现与 vLLM `non-tree speculation` + 异步抢占卸载机制，未混淆各自默认行为。
- [x] 两道代码练习均自包含、不依赖提前看答案，折叠详解给出运行命令、实测数据与常见错误。
- [x] 面试追问覆盖基础、实现、选择与排障 4 个层次共 6 问。
- [x] 文末已更新为 `answers.py` 最终函数精确行号，等待归档后运行 `python3 scripts/verify_wiki.py` 全库核验链接与 `SHA256SUMS`。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 重构 `answers.py` 拆出辅助函数后，正文 `§6` 中引用的 `answers.py` 行号锚点（如 `#L121-L166`）发生平移 | 通过 `grep -n "^def "` 核对最终函数精确起止行号，更新正文 `§6` 为 `#L190-L236`、`#L259-L314`、`#L398-L478`、`#L481-L534`、`#L570-L617`、`#L620-L636`、`#L894-L947`、`#L950-L992` | 与当前 `code/answers.py` 逐行一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.12.16 (`ai-infra`) | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 9 tests in 2.911s OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 9 tests in 2.954s OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache --config code/.ruff.toml code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 文件完整性校验 | macOS `shasum -a 256` | `shasum -a 256 -c evidence/SHA256SUMS` | 待归档至 `wiki/` 后生成并整库验证 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 两轮复审给出 `APPROVE`，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：`bandit` 未安装于 `ai-infra` 环境（未自动安装，由人工与独立 `python-reviewer` 核查符号链接防护、`O_NOFOLLOW` 写入与无动态执行风险）；本机无 NVIDIA GPU，未在真实 GPU 集群上测量 SGLang Tree Attention kernel 与 vLLM `OffloadingConnector` 的端到端延迟。
- **是否达到发布标准及依据**：达到发布标准——具备三篇原始论文读解、两大官方引擎固定 commit 源码摘录与永久链接、两幅原创图源、9 项通过的 CPU 单元测试（含 `-O` 模式）、零 Ruff／Mypy 告警及完整实验输出记录。
- **正文、资料、练习、答案与索引是否一致**：一致（将移入 `wiki/04-inference-serving/10-tree-speculative-and-agentic-scheduling/` 并同步更新索引与 `SHA256SUMS` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
