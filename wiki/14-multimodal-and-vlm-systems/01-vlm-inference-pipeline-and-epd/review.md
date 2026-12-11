# 审查记录

主题：多模态 VLM 推理异构流水与编码缓存：视觉 Encoder、动态分辨率 Token 打包与 Encoder-Prefill-Decode（EPD）分离怎样协调？

文章状态：published。审查时间：`2026-12-11T11:12:00+08:00`

技术审查执行者与方式：主代理自审（对照 `vLLM` `main` `479741e5` 源码及 `arXiv:2409.12191v1` / `arXiv:2501.05460v1` 论文原文）；Python 练习代码由独立子代理 `python-reviewer` 审查并复审通过（`APPROVED`）。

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
| HIGH（Python 独立审查） | `exercises.py` 缺失 `EncoderCacheSimulator.free_encoder_input` 存根，导致仅按骨架实现无法通过 `test_answers.py` | 在 `exercises.py` 补全 `free_encoder_input` 接口签名与文档字符串 | `python-reviewer` 复审确认与 `answers.py`／`test_answers.py` 一致 |
| HIGH（Python 独立审查） | `schedule_step_with_encoder_budget` 未校验 `num_computed_tokens <= num_tokens`、排序／非重叠占位符、负预算，且 `num_new_tokens == 0` 时未提前返回；初版短路 `seen_hashes` 还会漏记 `duplicate_ids` 的 `request_hash_refs` | 在 `ScheduledRequestInput.__post_init__` 增加 `_validate_sorted_placeholders` 与边界校验，拆出 `_plan_single_placeholder` 并在 `allocate()` 后单独补调 `check_and_update_cache`，增加 `num_new_tokens <= 0` 早退 | 新增 `test_encoder_cache_pinning_repin_free_and_fifo_eviction` 与 `test_scheduler_rollback_and_chunked_mm_enabled` 全过 |
| HIGH（Python 独立审查） | `EncoderCacheSimulator` 缺少越界 `input_id` 校验、`allocate` 未拦截已缓存键重复扣槽，且配置／张量（`ServingNodeConfig`、`MixedRequestSpec`、`gather_chunked_mm_embeddings`、`_reorder_single_grid`）对负数、维度错配、非有限浮点缺少防御 | 增加 `_validate_input_id`、`allocate` 重入保护、`check_and_update_cache` 行数校验、`_validate_chunk_inputs` 与全字段非负／有限校验，并补充 `assertRaises` 单元测试 | `7` 项 `unittest` 与 `unittest -O` 均通过 |
| HIGH（Python 独立审查） | `gather_chunked_mm_embeddings` 参数达 `6` 个且超过 `50` 行，`schedule_step_with_encoder_budget` 超过 `50` 行 | 将 `chunk_start, chunk_end` 合并为 `chunk_range: tuple[int, int]`，拆出 `_clamp_down_to_max_pixels`、`_validate_chunk_inputs`、`_splice_single_placeholder`、`_plan_single_placeholder` | `python-reviewer` 复审 `APPROVED` |
| MEDIUM（Python 独立审查） | 极端长宽比 `(40000, 10)` 在 `compute_dynamic_grid_and_tokens` 中因短边对齐 `factor` 导致按原像素算出的 `beta < 1` 反向超限；另存在隐式 CPU 张量创建、`_percentile(q=0.0)` 索引 `-1` 及 `vit_tflops`/`prefill_tflops` 未使用字段 | 新增 `_clamp_down_to_max_pixels` 保底压入 `max_pixels`，显式继承 `grid.device`/`inputs_embeds.device`，修复 `_percentile` 下界裁剪，并在仿真中分离使用 `vit_tflops` 与 `prefill_tflops`（移除冗余 `effective_tflops`） | 极端纵横比测试 `(40000, 10)` 与 `min_pixels` 放大测试均通过 |
| MEDIUM（技术自审） | 初版 `references.md` 中 `encoder_budget.py` 永久链接误拼为 `vlm` 而非 `vllm` | 修正为 `https://github.com/vllm-project/vllm/blob/479741e5b4066245cba005ed9ce7a9f23c7396fc/vllm/multimodal/encoder_budget.py` | 本地与 URL 核对无误 |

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
| MEDIUM（教学自审） | 初稿练习一详解直接引用 `results.json` 的 `[0.0, 1.0, 4.0, 5.0]`，而练习题验收条件用 `10*y + x` 编码写为 `[0.0, 1.0, 10.0, 11.0]`，读者对照两份代码可能产生困惑 | 在详解中明确注明 `run_answers.py` 用 `arange(16)` 行步长 `4` 构造而 `test_answers.py` 用 `10*y + x` 构造，二者均验证首个 `2×2` 邻域 | 与 `run_answers.py` 和 `test_answers.py` 完全对齐 |
| LOW（教学自审） | 第 14 章总览导语出现错别字“系统瓶”；第 5.2 节单图传输字节数仅写约数 `6.19 MB`；练习一／二在代码重构后 `answers.py` 行号与测试数变更 | 补全“系统瓶颈”，改写为精确算式 `864 × 3584 × 2 = 6,193,152 B`（约 `5.91 MiB` / `6.19 MB`），同步刷新正文行号锚点（`16–55`、`193–457`、`460–799`）与 `7` 项单元测试数 | 行号、算式与 `results.json` 全一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 7 tests in 0.017s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 7 tests in 0.001s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 复审 `APPROVED`，两轮自审无遗留阻断项；`python-reviewer` 保留的两条非阻断 `LOW` 建议已记录于审查过程）。
- 仍存在的限制与未执行验证：本机无 NVIDIA GPU 与多机 RDMA 设备，未实机启动 `ECMooncakeConnector` 与 `MMEncoderModelRunner` 压测；练习二的 TTFT／ITL／KV 容量对比为 CPU 解析排队仿真结果，硬件实测数据均明确标明来自 `arXiv:2501.05460v1`（基于 `8×A100/A800 82GB` 与 `vLLM 0.6.1.post1` 基线）。
- 是否达到发布标准及依据：已达到发布标准（固定版本 `vLLM` `479741e5` 源码片段与两篇原始论文笔记已完整归档，7 项 CPU 单元测试与静态检查全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
