# 审查记录

主题：多模态 VLM 分布式训练怎样解决视觉塔与语言塔异构、样本模态不均与变长序列 Packing 问题？

文章状态：published。审查时间：`2026-12-15T11:20:00+08:00`

技术审查执行者与方式：主代理自审（对照 `NVIDIA/Megatron-LM` `main` `9c48e978` 源码及 `DistTrain` `arXiv:2408.04275v4`、`Cornstarch` `arXiv:2503.11367v4`、`Qwen2.5-VL` `arXiv:2502.13923v1` 原文）；Python 练习代码由独立子代理 `python-reviewer` 审查两轮并复审通过（`APPROVE`）。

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
| HIGH（技术自审 + TDD） | 初版 `order_1f1b_microbatches` 按“最大放首、次小放尾”排布，在均质阶段测试中未严格遵循 `DistTrain` Algorithm 2（先选最小微批点亮全链、再保留次小 `p-1` 个置尾、中间按 Stage 0 空闲窗口匹配），导致 `opt_ms=186.0 > orig_ms=180.0` | 对照 `arXiv:2408.04275v4` §5.3 Algorithm 2 重写 `simulate_1f1b_makespan`（Stage 0 异构、LLM Stage `1..p-1` 均匀）与 `order_1f1b_microbatches` | `unittest` 验证 `156.0 -> 134.0` 严格下降 |
| HIGH（Python 独立审查） | `LayerProfile` 与 `HeteroClusterSpec` 缺少 `math.isfinite` 校验导致 `NaN`/`inf` 产生负数 DP 切分范围；`exercises.py` 与 `answers.py` 数据类校验不一致；`simulate_1f1b_makespan` 与 `order_1f1b_microbatches` 缺少负数／非有限校验 | 在两侧全部数据类与 `1F1B` 入口补齐 `math.isfinite`、`strip()`、`bool` 与 `{0, 1}` 域校验，并在 `_partition_layers_min_bottleneck` 增加 `start < 0` 防护 | 新增 `test_invalid_inputs_and_dataclass_parity` 全过 |
| HIGH（Python 独立审查） | `build_dual_packed_cu_seqlens` 在 `max_llm_seq_len` 截断图像或后续样本后，`vision_cu_seqlens` 未同步裁剪，且存在不可达死分支与 `_stage0_bubble_interval` 冗余变量 `t` | 新增 `_surviving_vision_lengths` 保持 `vision_cu_seqlens[-1]` 与留存 `-200` token 数一致；移除死分支并精简气泡区间计算；同步拆分过长函数并通过 `_1F1BSchedule` 把全部函数控制在 `<= 50` 行、`<= 5` 参数、`<= 4` 嵌套 | `python-reviewer` 复审确认 `APPROVE` |
| MEDIUM（Python 独立审查） | `simulate_partial_participation_grad_sync` 缺少张量浮点／有限值检查且 `torch.manual_seed(42)` 会污染全局 RNG 状态 | 新增 `is_floating_point()` 与 `torch.isfinite()` 校验，并使用 `torch.random.fork_rng()` 隔离初始化 RNG，同时匹配设备与 dtype | 6 项 `unittest` 与 `-O` 模式全过，`mypy --strict` 通过 |
| MEDIUM（技术自审） | 初版正文 `§4.2` 将 `Cornstarch` 相对于 `Megatron*` 的 `1.62×` 提速泛称为“不感知冻结的基线”，且 `§4.3` 漏写 `vision_packed_seq_params` 仅在 `dynamic_resolution=True` 时自动构建的条件 | 精确标注为 `Cornstarch` 相对于同构静态基线 `Megatron*` 的平均端到端提速，并在 `§4.3` 补充 `dynamic_resolution` 前置条件 | 与 `llava_model.py` L1312 及 `arXiv:2503.11367v4` §5.2 对齐 |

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
| MEDIUM（教学自审） | `answers.py` 经 `_1F1BSchedule` 与辅助函数重构后，正文 `§6` 练习详解中的行号锚点发生偏移；且 `§3.2` 对次小 `p-1` 微批的括号补充略显啰嗦 | 将 `§6` 行号锚点精确更新为 `L182–L246`、`L275–L420`、`L423–L527`、`L530–L604`、`L607–L726`，并精简 `§3.2` 表述 | 正文、`answers.py` 与 `results.json` 完全一致 |
| LOW（教学自审） | 复算 `§3.1` `22+22+6+106 = 156.0 ms`、`§3.2` `156.0 -> 134.0`（`-14.1%`）、`§3.4` `0.128088` 与 `4.66e-10` 数值 | 与 `evidence/runs/cpu/results.json` 逐项核对无误 | 数值复算一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.032s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.013s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 复审 `APPROVE`，两轮自审无遗留阻断项）。
- 仍存在的限制与未执行验证：`bandit` 未安装于当前 `ai-infra` 环境（未自动安装，由人工审查替代确认无动态执行／注入／硬编码密钥风险）；本机无 NVIDIA GPU，未在多机集群上实机运行 NCCL Bridge 延迟、Transformer Engine FP8 `THD` FlashAttention 或 `MimoModel`（`EXPERIMENTAL`）分布式训练，相关数字均来源于本地 CPU 仿真或明确标注的论文／源码固定口径。
- 是否达到发布标准及依据：已达到发布标准（固定版本 `Megatron-LM` `9c48e978` 源码摘录与 3 篇核心论文笔记已完整归档，6 项 CPU 单元测试、`-O` 测试、CLI 演示与 `ruff`／`mypy --strict` 全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/14-multimodal-and-vlm-systems/03-vlm-distributed-training-and-packing/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
