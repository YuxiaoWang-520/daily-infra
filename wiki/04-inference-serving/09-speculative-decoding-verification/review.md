# 审查记录

主题：投机解码（Speculative Decoding）怎样用草稿模型加速 Decode，且保持分布无损？

文章状态：`published`（正文、两道 CPU 代码练习、独立 Python 代码审查修复、一手源码与论文证据均已核验通过；跨文件全书索引／章总览／changelog 由主协调器统一更新）。审查时间：`2026-12-02T16:12:00+08:00` 至 `2026-12-02T16:30:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文与证据由本小节编写子代理自审（非独立第三方审查）；`code/` 目录全部 4 份 Python 文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`）另由独立只读 `python-reviewer` 子代理完成专项代码审查，发现问题全部修复后复验通过。

教学审查执行者与方式：本小节编写子代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应低并发 Decode 访存受限的真实服务场景，核心结论均有论文公式、vLLM 固定版本源码与 CPU 数值验证支撑。
- [x] 核验上游官方 vLLM `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（`2026-12-02T15:23:12+08:00` 获取），保存 13 份原始摘录、`LICENSE` 与 `SOURCE_METADATA.json`。
- [x] 逐段核对 `model_runner.py`、`rejection_sampler.py`、`rejection_sampler_utils.py`、`input_batch.py`、`scheduler.py`、`kv_cache_manager.py`、`dynamic/utils.py`、`metrics.py`、`speculative.py` 及 4 类 speculator 入口与生效条件，全部附固定 commit 永久链接。
- [x] 核对 Leviathan et al. (2023)、Chen et al. (2023)、Li et al. (2024 EAGLE) 与 DeepSeek-V3 (2024 MTP) 原始论文的章节、算法与公式，并明确标出论文假设与 vLLM 默认 `greedy` one-hot 草稿、动态批量 $K$ 查表及 `block`／`fly` 扩展模式的差异。
- [x] 3-token 例子、错误重采样偏差公式、one-hot 无损性、$\mathbb{E}[\#\text{tokens}]$、Theorem 3.8 加速比与批量 Roofline 拐点（$M^* = 200$、$B = 115$）全部解析复算并与 CPU 输出一致。
- [x] 两道代码练习均提供独立起始模板、完整参考答案、17 项单元测试与可复现 CPU 实验脚本，在普通模式、`-O` 模式、Ruff 与 `mypy --strict` 下全部通过。
- [x] 严格区分理论 Roofline 估算、CPU 合成实验、论文原始 GPU 报告与未执行项（无本地 GPU 引擎压测）。
- [x] 参考资料、源码摘录、论文笔记、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本小节目录内。

### 实际发现与修正（含独立 `python-reviewer` 审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`test_answers.py` 中对 `cross_no_kv`／`cross_mod_kv` 仅调用 `assertIsNotNone` 后直接传给 `assertGreater`，在 `mypy --strict` 下无法收窄 `int \| None`。 | 改为显式 `if cross_no_kv is None or cross_mod_kv is None: self.fail(...)` 守卫，既满足 `mypy --strict` 类型收窄，又在 `python3 -O` 下保持生效。 | `mypy --strict` 与普通／`-O` 测试全部通过。 |
| HIGH | 独立 `python-reviewer` #2：`BatchSpeedupPoint` 的瓶颈字段未导出 `Literal` 别名，`_roofline_forward_ms` 返回 `str` 导致 `answers.py` 存在 4 处 `# type: ignore[arg-type]`。 | 在 `exercises.py` 导出 `RooflineRegime = Literal["memory_bound", "compute_bound"]`，用于 `BatchSpeedupPoint` 与 `_roofline_forward_ms` 返回签名，删除全部 `# type: ignore`。 | `mypy --strict` 零错误、代码零 `type: ignore`。 |
| HIGH | 独立 `python-reviewer` #3：`simulate_markov_sequence_verification` 未校验转移矩阵非空、方阵、合法 `start_token`、合法 `resample_mode` 及 `target_new_tokens >= 2`（计算 step-2 边际所需）。 | 新增 `_validate_markov_transitions` 与前置边界检查，非法参数显式抛出 `ValueError`，并补充单元测试。 | 17 项单测全部覆盖并通过。 |
| HIGH | 独立 `python-reviewer` #4：`optimal_gamma_ideal(max_gamma=0)`、`build_dynamic_sd_schedule`、`find_crossover_batch_size` 未在进入循环前统一校验 `alpha`／`cost_ratio`／`spec`／`max_batch_size`。 | 三个入口均在循环前显式校验所有参数（如 `optimal_gamma_ideal` 以 `ideal_speedup(alpha, 0, cost_ratio)` 初始化），并新增回归测试。 | 边界参数错误用例全部通过。 |
| HIGH | 独立 `python-reviewer` #5：`simulate_single_position_mc`、`simulate_markov_sequence_verification`、`run_exercise1_suite`、`run_exercise2_suite` 返回非类型化 `dict[str, Any]`，且部分函数过长或参数偏多。 | 引入 5 个冻结 `@dataclass(frozen=True)` 返回类型（在 `run_answers.py` 统一 `asdict` 序列化）；拆出 `_validate_step_inputs`、`_sample_correction_token`、`_validate_markov_transitions`、`_run_markov_episode`，`_roofline_forward_ms` 改为直接接收 `spec`（4 参数），所有内部函数简洁清晰。 | `mypy --strict`、`ruff` 与全部单测通过，导出 JSON 结构与正文数值一致。 |
| MEDIUM | 独立 `python-reviewer`：`_sample_categorical` 初值 `0` 可能掩盖全零分布；`simulate_single_position_mc` 缺少零残差兜底；`run_answers.py` 需防符号链接写入、先内存序列化 JSON、补 `ZoneInfoNotFoundError` 回退及 `main()` docstring。 | `_sample_categorical` 改初值 `-1` 并在无正质量时抛 `ValueError`；MC 路径在残差和为 0 时回退 `target_p`；`run_answers.py` 增加 `_prepare_output_file` 符号链接拒绝、内存 `json.dumps`、UTC+8 回退与 `main()` 文档字符串，并补临时目录 CLI 与符号链接测试。 | `TestCLIRunner` 与 `mypy --strict` 全部通过。 |
| MEDIUM | 自审发现：初版正文 4.3 节引用了 `KVCacheManager.allocate_slots` 行为，但未归档该源码摘录与固定 commit 永久链接。 | 提取 `vllm/v1/core/kv_cache_manager.py:L428-L525` 至 `evidence/upstream/vllm/kv_cache_manager.py-lookahead-slots.txt`，更新 `SOURCE_METADATA.json`、`README.md` 与 `references.md`（共 13 份摘录）。 | 摘录、链接与 `SHA256SUMS` 校验通过。 |
| MEDIUM | 自审核验：错误重采样基线（拒绝后直接从 $p$ 重采样）的精确代数偏差 $P_{\text{bug}}(x) - p(x) = \min(p(x), q(x)) - \beta p(x)$ 表明被过采样的是草稿高估 token（$q > p$），而非 $p > q$。 | 正文第 3.2 节、练习一答案、面试题与单测均严格按精确代数证明和 3-token 数值（`[0.48, 0.38, 0.14]` vs `[0.4, 0.4, 0.2]`）表述。 | 解析与 20 万次 Monte-Carlo 均验证一致。 |
| LOW | 独立 `python-reviewer`：`test_answers.py` 可用 `itertools.pairwise`；`acceptance_probability` 应明示 `q(x) == 0 -> 0.0` 约定；`expected_tokens_per_step` 在 $\alpha \to 1$ 时避免 $0/0$ 相消；补全位置 0 拒绝、`naive_target` 步骤测试、全部 8 个起始桩测试。 | 全部按建议补齐：`1.0 - alpha < 1e-8` 改用 `math.fsum(alpha**k ...)`，单测由 16 项扩充至 17 项（覆盖位置 0 拒绝、`naive_target` 行为对照、全部 8 个桩与 CLI 冒烟测试）。 | 17 项单测、Ruff、`mypy --strict` 均退出 0。 |
| LOW | 自审发现：练习二测试原以 `kv_bytes_per_req = 256e6` 测有限反转点，揭示此时基线永远卡在 KV 带宽而无有限反转点。 | 保留 `256e6` 验证超长上下文 KV 摊薄正向效应，新增 `64e6` 验证有限反转批量严格后移（$> 115$），正文第 5.1 节同步阐明。 | 17 项单测在普通与 `-O` 模式全部通过。 |

## 第二轮：教学逻辑与表达

- [x] 从低并发 14B 模型 HBM 带宽打满、Tensor Core 利用率 $< 1\%$ 的具体痛点切入，自然衔接前置小节 `02.01`、`04.01`、`04.04`。
- [x] 术语（自回归、前瞻步数 $\gamma$、算术强度拐点 $M^*$、修正拒绝采样、残差分布、奖励 token、KV 回滚）首次出现即结合数字解释，未用术语表跳步。
- [x] 3-token 手算例子、错误重采样反例、one-hot 贪心草稿澄清、多步 KV 回滚流程与 Mermaid 图完全服务于同一主问题。
- [x] 原创 Mermaid 图（`figures/speculative-verify-loop.mmd`）节点标注、箭头与正文严格一致，并明确标注为教学逻辑示意图而非真实 trace。
- [x] 工程选择节给出清晰开启／关闭／动态缩减 $K$ 的判定条件、四类草稿源选型优先级与线上排障清单。
- [x] 两道练习题目均自包含，不依赖先读答案；折叠详解包含推导、运行命令、实测 CPU 表格、边界条件与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择、排障验证四个层次（共 6 问）。
- [x] 本小节内部链接与前置小节链接均已核验可用，无占位符或未解释符号。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| LOW | 正文 4.3 节引用 `scheduler.py` 回滚片段时，若从 L2522 起摘录，缺少 L2521 `num_sampled = self.num_sampled_tokens_per_step`，容易让读者把该变量与 `input_batch.py` 中表示总输出数的同名变量 `num_sampled` 混淆。 | 扩展片段至 L2521-L2533，并在前一句显式说明两个同名变量各自语义。 | 重读上下文，变量语义清晰无歧义。 |
| LOW | 练习二批量扫表里 `B=200` 与 `B=256` 两行吞吐完全相等（`18,285.7` vs `10,728.0 tok/s`），初学者可能疑惑为何增加批量后吞吐不再变化。 | 在表下增加一句话解释双计算受限区的吞吐平顶效应与理论加速比天花板 $\mathbb{E}[\#\text{tokens}]/(\gamma + 1) = 0.610\times$。 | 表格、推导与 Roofline 直觉完全闭环。 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 代码静态检查 | Ruff 0.17.3（macOS arm64） | `ruff check --no-cache --config code/.ruff.toml code` | 退出码 `0`（`All checks passed!`） | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| 代码格式检查 | Ruff 0.17.3（macOS arm64） | `ruff format --no-cache --check code` | 退出码 `0`（`5 files already formatted`） | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| 严格静态类型检查 | Mypy 2.4.1（macOS arm64） | `mypy --strict --cache-dir=/dev/null code` | 退出码 `0`（`Success: no issues found in 4 source files`） | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通模式） | Python 3.12.16（标准库，CPU） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 17 tests in 1.253s — OK`） | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 模式） | Python 3.12.16（标准库，CPU） | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出码 `0`（`Ran 17 tests in 1.265s — OK`） | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验结果导出 | Python 3.12.16（标准库，CPU） | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`（导出两题解析／Monte-Carlo／批量拐点数据） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 文件完整性校验 | macOS `shasum -a 256` | `shasum -a 256 -c evidence/SHA256SUMS` | 退出码 `0`（33 项归档文件全部校验通过） | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`；独立 `python-reviewer` 报告的 5 项 HIGH、3 项 MEDIUM、3 项 LOW 以及自审发现均已全部修复并复验通过。
- **仍存在的限制与未执行验证**：未在真实 GPU 集群启动 vLLM 服务进程，未对真实大模型权重运行端到端延迟／吞吐压测；MoE 专家路由扩张与树状验证（Tree Attention）留作延伸边界说明。
- **是否达到发布标准及依据**：达到本小节内容发布标准——具备一手论文推导、当日固定 commit 的 13 份 vLLM 源码摘录、原创图源、17 项通过的 CPU 单元测试（含 `-O` 模式）、零 Ruff 告警、零 `mypy --strict` 错误与完整 `SHA256SUMS`。
- **正文、资料、练习、答案与索引是否一致**：本小节内部正文、参考资料、审查记录、代码与实验数据完全一致；跨仓库索引（`wiki/index.md`、`wiki/changelog.md`、`wiki/04-inference-serving/README.md`、`ROADMAP.md`）按职责边界交由主协调器在合入阶段统一更新与整库校验。

## 勘误与更新

暂无。
