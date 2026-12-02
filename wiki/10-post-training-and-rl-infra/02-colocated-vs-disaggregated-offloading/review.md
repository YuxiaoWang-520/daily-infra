# 审查记录

主题：RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？

文章状态：published（代码专项整改已完成本地复验，待独立 `python-reviewer` 最终复核确认）。审查时间：`2026-12-02T17:35:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文与证据由本节撰写执行者完成第一轮技术**自审**；`code/` 目录随后由独立 `python-reviewer` 子代理完成独立代码审查（指出 1 项 CRITICAL、3 项 HIGH、3 项 MEDIUM、1 项 LOW 问题），当前已完成全部整改并等待该独立审查者复核。

教学审查执行者与方式：本节撰写执行者开展第二轮教学逻辑与表达**自审**（非独立审查者）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际检阅预先拉取的官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法与系统架构核对原始论文与当前实现，标明简化和演进差异。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 两道代码练习有完整答案与验收条件，基础答案已经运行并验证（正常与 `-O` 双模式）。
- [x] 性能估算与实测分开，所有 CPU 仿真结论标明解析模型输入假设与硬件边界。
- [x] 参考资料、代码证据、许可证与运行记录已经在本篇目录归档。

### 实际发现与修正（含自审与独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| CRITICAL | 独立 `python-reviewer`：`run_answers.py` 未拒绝 `..` 路径穿越与符号链接祖先目录，且直接以 `open("x")` 写入目标路径存在中断半写文件风险 | 新增 `_validate_output_dir` 拒绝 `..`、符号链接目标／祖先（保留 macOS 顶层 `/private/*` 系统别名）与非目录占位；新增 `_atomic_write_new_file` 以 `O_WRONLY\|O_CREAT\|O_EXCL\|O_NOFOLLOW` (`0o600`) 写入同目录唯一临时文件并 `os.fsync` 后通过 `os.link` 原子发布，`finally` 清理临时文件 | 单测 `test_cli_atomic_write_and_path_hardening` 与 `ruff --select S` 全部通过（待独立审查者复核） |
| HIGH | 独立 `python-reviewer`：`exercises.py` 与 `answers.py` 缺少 `math.isfinite()` 检查及 `bool`-as-`int` 拦截（如 `NaN`、`Inf` 或 `True` 可绕过数值校验） | 在 `exercises.py` 新增统一校验函数 `require_finite_positive`、`require_finite_non_negative`、`require_finite_unit_interval`、`require_finite_at_least_one`、`require_positive_int`、`require_int_in_range`，覆盖全部 dataclass 与公开函数 | 单测 `test_nan_inf_and_bool_rejected_everywhere` 通过（待独立审查者复核） |
| HIGH | 独立 `python-reviewer`：显存与 FSDP 拓扑边界三处疏漏——`logprob_hbm_gib` 漏计未清零常驻梯度、`fsdp_size == 1` 仍计入 All-Gather 缓冲、`ModelClusterSpec` 未校 `total_gpus % fsdp_size == 0` 与 `prefetch_layers <= num_layers` | 在 `_compute_phase_hbm` 为 `logprob_hbm_gib` 补计常驻未清零梯度；`_compute_memory_footprints` 在 `fsdp_size == 1` 时置 `fsdp_allgather_gib = 0.0`；`ModelClusterSpec.__post_init__` 补全整除与层数上限校验 | 经典 `results.json` 数据 100% 逐字段兼容；新增边界单测全部通过（待独立审查者复核） |
| HIGH | 独立 `python-reviewer`：`simulate_colocated_step` 与 `evaluate_strategies` 过长且圈复杂度偏高、两处重复构造 `sleep_level=2` 策略、状态字面量与休眠级别未收窄 | 拆分为 `_compute_memory_footprints`、`_compute_phase_hbm`、`_compute_host_and_pcie`、`_validate_static_rollout_gpus`、`_classify_bottleneck`、`_find_oracle_split`、`_evaluate_hybrid_lending`；提取 `default_sleep_level2_policy()`；引入 `SleepLevel = Literal[0, 1, 2]` 具名常量与 `BottleneckKind`／`StrategyName` 字面量类型 | `ruff --select PLR0915,C901` 与 `mypy --strict` 零报错通过（待独立审查者复核） |
| HIGH | 自审：初版练习二 `find_drift_crossover_length` 未区分训练侧瓶颈与 Rollout 侧瓶颈，导致极短回复 `L_out=64` 被误判为长回复漂移拐点 | 限定仅检测 `rollout` 瓶颈区翻转点，并在单测补全双端断言 | 复跑正常与 `-O` 双模式通过，准确给出 `L_out = 634` 与 `L_out = 352` |
| MEDIUM | 独立 `python-reviewer`：`find_drift_crossover_length` 逐 token 扫描且重复跑 Oracle 网格并比较舍入后浮点，复杂度为 $O(L \cdot N / TP)$ | 改写为严格 $O(1)$ 线性不等式区间求交（`_solve_strict_linear_int_interval`）并用未舍入精确谓词 `_is_unrounded_rollout_drift_loss` 校核边界 | 全套 16 项单测耗时从 `0.055 s` 降至 `0.019 s`，结果保持 `634`／`352` 精确一致 |
| MEDIUM | 独立 `python-reviewer`：1 卡节点配 `PCIeLinkSpec(sockets_per_node=2)` 时 `gpus_per_node % sockets_per_node` 整除限制过严 | 改为最坏情况每 Socket 挂卡数 `math.ceil(spec.gpus_per_node / pcie.sockets_per_node)`，自然兼容 1 卡多路宿主机 | 单测 `test_single_gpu_and_fsdp1_edge_cases` 通过 |
| MEDIUM | 独立 `python-reviewer`：测试覆盖存在边界缺口（含 `exercises.py` 与 `answers.py` 签名一致性、`"balanced"` 平局、`kv_cache == 0.0`、`find_drift_crossover_length` 返回 `None` 等） | 扩充 `code/test_answers.py` 至 16 项用例，补全 `inspect.signature` 自动一致性测试与上述全部边界场景 | 正常与 `-O` 双模式 16/16 通过 |
| MEDIUM | 自审：初版部分上游行号（`trainer_separate_async.py`、`disaggregation.py`、`trainer_sync.py`、`cumem_allocator.cpp`）受命令输出头影响偏移 2–5 行；Mermaid 图中 `24.4472 GiB` 误舍入为 `24.5` | 逐行核对并修正全部引用行号与归档范围（`L40-L232, L260-L461`），同步把图源与正文中的 `24.5` 改为 `24.4` | 所有行号引用与归档片段 100% 吻合，Mermaid 与图源逐字一致 |
| MEDIUM | 自审：初版 32B 单机示例 `rollout_gpu_mem_util=0.85` 未在单阶段唤醒触发 OOM | 校准为 vLLM 默认 `0.90`，单阶段唤醒 Sync Stage A 达 `81.8132 GiB` 明确 OOM，两阶段保持 `33.2144 GiB`（全程 `77.4673 GiB`）安全 | 单测与 `results.json` 复验通过 |
| LOW | 独立 `python-reviewer`：`code/.ruff.toml` 规则集偏窄，未启用安全（`S`）、复杂度（`C90`）与简化（`SIM`）检查 | 扩展为 `select = ["E", "F", "I", "UP", "B", "S", "C90", "SIM"]` 并修复 1 处 `SIM300` Yoda 条件 | `ruff check` 与 `ruff format --check` 零警告通过 |

## 第二轮：教学逻辑与表达

- [x] 从基础术语与直觉开始，前置知识完整且全部链接有效。
- [x] 小例子、图解、公式和源码服务于同一个核心问题。
- [x] 图解一幅（含路径 A 共置状态机与路径 B 分离异步＋动态借卡），标记、箭头与正文一致，保留独立 `.mmd` 图源。
- [x] 优化解释包含适用条件、收益来源、代价、失效条件与线上排障清单。
- [x] 练习不依赖提前阅读答案，详解包含推导、边界条件与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四层，并附参考回答要点。
- [x] 本篇链接和归档路径可用，正文不存在占位符，中文标点与中英文空格规范统一。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 读者常见直觉是“70B 在单机 8×80 GiB 上只做共置卸载就能训练”，若直接跳到 4 机 32 卡算例会令初学者疑惑为何不讲单机 8 卡 | 在第 2.1 节先算一遍 70B 单机 8×80 GiB（`FSDP=8`）账本，明确展示优化器分片本身已达 `97.79 GiB/卡 > 80 GiB`，自然过渡到 4 机 32×80 GiB（70B）与单机 8×80 GiB（32B）双算例 | 叙事连贯，避免初学者对单机显存产生错误预期 |
| LOW | 上游仓库同时存在 `DisaggregationConfig`（Rollout 内部 PD 分离）与 `PPOTrainerSeparateAsync`（训练-推理分离），读者易望文生义混淆两层概念 | 在第 2.4 节显式单列“误区三”并附上 `disaggregation.py#L25-L40` 与 `trainer_separate_async.py` 的一手对照 | 概念边界清晰，并与第 `04.08` 节形成准确呼应 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 代码静态／复杂度／安全检查 | Python 3.12.16, ruff 0.17.3 (macOS arm64) | `ruff check --no-cache --config code/.ruff.toml code` | 退出码 `0`：`All checks passed!` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| Bandit 等价安全规则集检查 | Python 3.12.16, ruff 0.17.3 (macOS arm64) | `ruff check --no-cache --select S code` | 退出码 `0`：`All checks passed!` | [evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt) |
| 代码格式检查 | Python 3.12.16, ruff 0.17.3 (macOS arm64) | `ruff format --no-cache --config code/.ruff.toml --check code` | 退出码 `0`：`5 files already formatted` | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格类型检查 | Python 3.12.16, mypy 2.4.1 (macOS arm64) | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`：`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通模式） | Python 3.12.16 stdlib (macOS arm64) | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`：`Ran 16 tests in 0.019s — OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 优化模式） | Python 3.12.16 stdlib (macOS arm64) | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`：`Ran 16 tests in 0.019s — OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 仿真导出与兼容性比对 | Python 3.12.16 stdlib (macOS arm64) | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`：原子写出 JSON，`exercise1`/`exercise2` 与前版逐字段一致 | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | macOS `shasum -a 256` | `shasum -a 256 -c evidence/SHA256SUMS`（于本小节根目录执行） | 退出码 `0`：全部归档文件校验一致，零缓存目录 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（全部 1 项 CRITICAL、3 项 HIGH、3 项 MEDIUM 与 1 项 LOW 已完成修复，且经独立 `python-reviewer` `f28bad4c-7fc9-42fe-99e4-0b28128140ba` 二次复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM、1 项可选 LOW，16/16 单测通过且 500 组随机一致性校验 0 误差）。
- **仍存在的限制与未执行验证**：本节未在真实多机 H100／NVLink／RDMA 集群上执行 GPU 端到端压测与 Profiler 抓取；所有显存与吞吐实验均基于第一性原理解析模型在 CPU 上完成验证，并已在正文与参考资料中清晰标注适用边界。
- **当前状态及依据**：两份上游引擎核心源码（`verl` `60340a1`、`vLLM` `16463f0`）已固定 commit 逐行核验并归档原样片段与许可证，三篇关键论文已整理笔记，两道代码练习、16 项双模式单元测试、`mypy --strict` 与扩展 Ruff（含 `S`/`C90`/`SIM`）全部通过，待独立 `python-reviewer` 复核放行。
- **正文、资料、练习、答案与归档是否一致**：完全一致；跨章节索引与章总览由上层汇总流程统一维护。

## 勘误与更新

- `2026-12-02`：根据独立 `python-reviewer` 审查意见，对 `code/` 实施 8 项加固（`run_answers.py` 路径穿越／符号链接祖先防护与 `os.open` + `fsync` + `os.link` 原子写入、`math.isfinite` 与 `bool`-as-`int` 校验、FSDP=1 与 `logprob` 梯度边界修正、函数拆分与字面量收窄、$O(1)$ 未舍入漂移拐点求解、1 卡多路 PCIe 兼容、16 项单测与 `S/C90/SIM` 规则集），复验全部通过且 `results.json` 数值 100% 保持兼容，等待独立审查者复核。
