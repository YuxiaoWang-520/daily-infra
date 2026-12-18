# 审查记录

主题：`torch.compile`（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？

文章状态：`published`（正文、两道 CPU 代码练习、独立 `python-reviewer` 两轮代码审查修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-18T11:10:00+08:00` 至 `2026-12-18T11:15:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文技术事实、PyTorch 上游源码定位与实机探针数据由主代理自审（非独立第三方审查）；`code/` 目录全部 4 份 Python 文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成两轮复核并最终给出 `APPROVE`。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应生产环境下 `dynamic=True` 的 `0/1` 重编译、`.nonzero()` 触发 `GuardOnDataDependentSymNode`、Inductor `ExternKernel` 融合屏障与 `CUDAGraphTrees` 动态形状显存／退化边界，核心结论均有官方源码与实机 CPU 实验支撑。
- [x] 已实际更新并固定 `pytorch/pytorch` `main` @ `afffe6ec18d6da5b23a0b90e208c0f4977b3acd7`（最新稳定 tag 为 `v2.16.0` `27e20e8715c941909a0fabc8d9efb408936a04b1`，本机实测为 `PyTorch 2.15.0 CPU`），保存 `14` 份源码摘录、`LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 源码入口、函数签名、生效条件逐行核对并附固定 commit 永久链接。
- [x] 本篇属 PyTorch 编译器工程语义与机制主题，以官方仓库固定 commit 源码和官方 `torch_compiler` 文档作一手依据（另注 ASPLOS '24 PyTorch 2 论文背景）。
- [x] `batch=2 -> 4 -> 1 -> 5` 的 `0/1` 特化与 `mark_unbacked` 对照、Inductor 四节点 `10,880 B -> 10,368 B`（省 `512 B`）流量账本、`ModularIndexing(xindex=19)` 在 `(128, 16, 1)` 得 `19` 与转置 `(128, 1, 8)` 得 `25`、`CUDAGraphTrees` `5` 节点／`1` 次池 Checkpoint／`2,621,440 B` 元数据及 `rerecord_limit=2` 全部复算一致。
- [x] 两道代码练习均含起始模板、参考实现、9 项单元测试与 CLI 导出脚本，普通模式、`-O` 模式、`ruff` 与 `mypy --strict` 全部退出 `0`。
- [x] 实测（PyTorch 2.15.0 CPU 探针与融合日志）、CPU 教学模拟器与未执行的真实 NVIDIA GPU 实测已明确区分标注。
- [x] 参考资料、源码摘录、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`answers.py` `_mint_guard_entry` 在 `mode="dynamic"` 且 `specialize_zero_one=False` 时误挂 `"unbacked"` 类型，导致 `_matches_guard_entry` 拒绝 `"dynamic"` 模式输入而每步重编译 | 引入独立 `"backed_ge0"` 守卫类型并允许非 unbacked 模式匹配 `spec.value >= 0`，补充 `0, 1, 2, 5` 单测 | `test_zero_one_specialization_vs_disable_and_unbacked` 通过 |
| HIGH | 独立 `python-reviewer` #2：`simulate_cudagraph_trees` 在新 root 调用时会无条件把 `current_pool_live_bytes` 清零，导致 `keep_previous_output_alive=True` 时峰值仍只计 `1` 份缓冲 | 改为按 `shape_key` 追踪 `live_bytes_by_shape`，仅在 `not keep_previous_output_alive` 时回收并断言 `pool_peak_bytes == 2 * 4_194_304` | `test_cudagraph_trees_branching_liveness_and_limits` 通过 |
| HIGH | 独立 `python-reviewer` #3：单测首版缺少 `specialize_zero_one=False`、池存活峰值、`skip_dynamic_graphs=True`、`has_cpu_op`、`has_unbacked_free_symbol`、`rerecord_limit=0` 与符号链接文件／祖先目录覆盖 | 扩充 `test_answers.py` 至 9 项单测覆盖全部上述分支与负向路径 | `unittest` 与 `-O` 全部 9 项通过 |
| MEDIUM | 独立 `python-reviewer` #4：`reduction + reduction` 融合在 `_can_fuse_pair` 早返回，绕过了 `MemoryDep` `read_indices` 校验 | 移除早返回，使归约对同样经过 `MemoryDep` 索引一致性检查，并补 `r0 -> r1` 索引不匹配单测 | `test_inductor_rejects_mismatched_deps_and_self_cycle` 通过 |
| MEDIUM | 独立 `python-reviewer` #5—#8：`"template"` 缺少仅允许后继 pointwise epilogue 约束、单节点自环写读漏检、`_matches_guard_entry` 未拦截 `"unbacked"`、`_write_text_nofollow` 存在 `fd` 泄漏与 TOCTOU 窗口 | 收紧 `"template"` 融合规则与自环检查；`run_answers.py` 改用临时文件 `O_CREAT \| O_EXCL \| O_NOFOLLOW` + `os.replace` 原子写入并在写入前复核祖先目录 | 独立 `python-reviewer` 二轮复审给出 **`APPROVE`** |
| LOW | 独立 `python-reviewer` #9—#10：部分函数超过 50 行、重复读同一缓冲计费口径不对称及三维元组未显式判长 | 拆出 `_compute_saved_hbm_bytes`、`_group_scheduler_nodes`、`_step_cudagraph_event` 等辅助函数并显式校验三维长度 | `ruff` 零告警、`mypy --strict` 零错误 |

## 第二轮：教学逻辑与表达

- [x] 上承 `03.01` CUDA Graph、`03.02` Dynamo／guards 与 `03.03` Caching Allocator，下启第 11 章 Triton 内核工程，用三道编译器边界贯穿全篇。
- [x] 从 `B = 2 -> 4 -> 1 -> 5` 的直觉反差切入，再依次讲清 backed／unbacked `SymInt`、`ValueRanges`、`Scheduler` 融合门与 `ModularIndexing`、以及 `CUDAGraphTrees` 私有池生命周期。
- [x] 含两幅原创 Mermaid 教学逻辑图（[symbolic-shapes-and-inductor-pipeline.mmd](figures/symbolic-shapes-and-inductor-pipeline.mmd) 与 [cudagraph-trees-lifecycle.mmd](figures/cudagraph-trees-lifecycle.mmd)），标记与正文和代码完全一致。
- [x] 明确标注 `main@afffe6ec`、`v2.16.0` 与本机 `PyTorch 2.15.0 CPU` 版本差异及无 GPU 实测边界。
- [x] 两道代码练习均自包含、不提前剧透答案，折叠详解提供运行命令、实测输出与常见误区。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证 4 个层次。
- [x] 已将正文 `§6` 行号链接与重构后 `code/answers.py` 对齐，归档后经 `scripts/verify_wiki.py` 全库核验链接与 `SHA256SUMS`。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 自审发现正文 `§3.2` 未融合基线估算中出现带有内部演算疑问口吻的“？注意...”草稿语句 | 改写为严谨清晰的教学模型口径说明（统一按读写端口元素估算 `op0_mm` 并说明不影响中间缓冲节省量） | 表述清晰、口径一致 |
| MEDIUM | 依 `python-reviewer` 建议拆分 `answers.py` 辅助函数后，正文 `§6` 引用的函数行号锚点发生偏移 | 通过 `grep -n "^def "` 核对最终函数精确起止行号，更新正文 `§6` 锚点 | 与当前 `code/answers.py` 逐行一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 9 tests in 1.962s OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 9 tests OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值与实机探针导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 真实 Inductor 融合日志 | 同上 | `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS="fusion" python3 -c ...` | 退出码 `0`，捕获 `ExternKernel` 与 2 轮融合日志 | [evidence/runs/inductor_fusion_log.txt](evidence/runs/inductor_fusion_log.txt) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache --config code/.ruff.toml code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 文件完整性校验 | macOS `shasum -a 256` + `verify_wiki.py` | `shasum -a 256 ... > evidence/SHA256SUMS` & `python3 scripts/verify_wiki.py` | 归档后全库核验通过 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 两轮复审给出 `APPROVE`，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：`bandit` 未安装于 `ai-infra` 环境（未自动安装，由人工与独立 `python-reviewer` 核查符号链接防护、原子 temp 文件 + `os.replace` + `O_NOFOLLOW` 写入与无动态执行风险）；本机无 NVIDIA GPU，未实测 Hopper TMA `block_ptr` 与 CUDA Graph 元数据显存实际占用及端到端时延。
- **是否达到发布标准及依据**：达到发布标准——具备 `pytorch@afffe6ec` 固定 commit 的 `14` 份源码摘录与官方 `torch_compiler` 文档依据、两幅原创图源、真实 `PyTorch 2.15.0 CPU` `torch.compile`/`inductor` 探针日志、9 项通过的 CPU 单元测试（含 `-O` 模式）、零 Ruff／Mypy 告警及完整实验输出记录。
- **正文、资料、练习、答案与索引是否一致**：一致（已归档至 `wiki/03-compiler-runtime-and-memory/04-inductor-symbolic-shapes-and-cudagraph-trees/` 并同步更新章节总览、`03.03` 导航、总目录、`changelog.md`、`ROADMAP.md` 与 `SHA256SUMS`）。

## 勘误与更新

暂无。
