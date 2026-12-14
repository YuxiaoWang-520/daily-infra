# 审查记录

主题：长视频与高帧率流式 VLM 怎样通过时间采样、M-RoPE、Token 剪枝与多模态 KV Cache 突破显存墙？

文章状态：published。审查时间：`2026-12-14T11:15:00+08:00`

技术审查执行者与方式：主代理自审（对照 `vLLM` `main` `42dfe1d2` 源码及 `arXiv:2502.13923v1` / `2510.14624v1` / `2505.14454v2` / `2510.09608v2` / `2503.00540v1` 论文原文）；Python 练习代码由独立子代理 `python-reviewer` 审查并复审通过（`APPROVE`）。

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
| HIGH（Python 独立审查） | `sample_qwen2vl_frame_indices` 初版直接复刻 `float32` `torch.arange(0, total, total/n)` 时，在 `367` 帧等非整除输入下因步长向下舍入多返回 1 帧（`31` 帧），破坏 `temporal_patch_size=2` 对齐与 `max_frames=30` 上限 | 改用 `(torch.arange(aligned_n, dtype=torch.float64) * step).int().clamp(max=total - 1)` 保证精确返回 `aligned_n` 帧，并在正文 §4.1 显式说明与上游 `vllm/multimodal/video.py` L672 的差异 | 新增 `367` 与 `1431` 帧回归测试，全部通过 |
| HIGH（Python 独立审查） | 初版 `answers.py` 中 `sample_qwen2vl_frame_indices`、`apply_mrope_rotary`、`evs_prune_and_recompute_mrope`、`simulate_long_video_strategies` 与 `run_answers.py` `main` 超过 50 行且部分函数参数超过 5 个 | 抽出 `VideoSamplingConfig`、`MRoPESpec`、`EVSPruneSpec` 配置类使全部公开函数参数 `<= 4`，并拆分 `_validate_mrope_inputs`、`_build_full_video_positions`、`_simulate_dense_and_evs`、`_simulate_streaming_and_rekv` 等内聚辅助函数；同时将 `F` 别名替换为 `func_nn` 通过 `ruff --select N` | `python-reviewer` 复审确认 `APPROVE` |
| MEDIUM（Python 独立审查） | `evs_prune_and_recompute_mrope` 在 `suffix_len == 0` 且尾帧全被剪空时，`mrope_delta` 未锚定未剪枝 `max_video_pos`；且 `int(100 * (1.0 - 0.8))` 因 IEEE-754 精度得 `19` 而非 `20` | 改用 `max_pos = max(max_video_pos, int(recomputed.max().item()))` 计算 `delta`，并抽出 `_retained_token_count` 对 `(1.0 - q) * total` 保留 9 位小数舍入后再取整 | 新增 `suffix_len=0` 与 `100 * 0.2 == 20` 回归测试通过 |
| MEDIUM（Python 独立审查） | `apply_mrope_rotary` 缺少 `positions` 有限值与 `q.device == k.device` 检查，`interleaved=True` 未校验 `mrope_section[1/2] * 3 <= half_dim`；`evs_prune_and_recompute_mrope` 未拦截整型张量；`rekv_retrieve_frames == 0` 仍强制召回 1 管；`exercises.py` 缺少 `__post_init__` 校验导致无法直接通过校验单测 | 补全全部边界异常 `ValueError` 防护与 `rekv_retrieve_frames == 0` 分支，并将 `exercises.py` 的 7 个 dataclass 校验逻辑与 `answers.py` 完全对齐 | `test_invalid_inputs_raise_value_error` 全过，`python-reviewer` 复审 `APPROVE` |
| MEDIUM（技术自审） | 初版仿真 `dense_max_pos` 未体现“图文每秒交错流”每次经过视频管时 `st_idx` 会按 `max(t_step, merged_h, merged_w)` 推进，导致与 `StreamingVLM` 论文“数分钟即超原生上下文跨度”的结论不对齐 | 抽出 `_interleaved_rope_max_pos` 按交错流实际跨度建模，`1h` 场景得出 `max_rope_pos_id = 50,591`（突破 `32,768`），`exceeds_context_len` 同步校验 `max(tokens, max_pos + 1)` | 仿真结果 `results.json` 与理论推导完全吻合 |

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
| MEDIUM（教学自审） | 重构练习 API 引入 `VideoSamplingConfig`、`MRoPESpec`、`EVSPruneSpec` 后，正文 §6 练习一的函数签名与 `answers.py` 行号锚点仍停留在初版签名 | 同步更新练习一函数签名、参数说明以及 `[answers.py](code/answers.py)（L228–586）`、`（L589–745）` 行号锚点 | 正文、`exercises.py`、`answers.py` 与 `results.json` 全部对齐 |
| LOW（教学自审） | 复算 `arXiv:2510.14624v1` Table 6 `7B` 模型在 `q=0.75` 下的加速比与 §2 `12.92 GiB`、`1,102.5 MiB`、`32.30 GiB`、`32.69 GiB` 字节换算 | 确认 `0.3138 / 0.1767 = 1.7759 ≈ 1.78×`、`0.37860 / 0.09358 = 4.0457 ≈ 4.0×` 与各 GiB/MiB 数字均精确一致 | 数值复算无误 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.003s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.003s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 复审 `APPROVE`，两轮自审无遗留阻断项；`python-reviewer` 保留的 1 条包装行长非阻断 `LOW` 提示已记录）。
- 仍存在的限制与未执行验证：本机无 NVIDIA GPU，未实机运行 vLLM `Triton` `_triton_mrope_forward` 核或拉起多卡流式服务压测；论文引用加速与精度数据均明确标注来源于对应 arXiv 原论文固定实验口径，本地 `code/` 验证为 CPU 解析与数值仿真结果。
- 是否达到发布标准及依据：已达到发布标准（固定版本 `vLLM` `42dfe1d2` 源码摘录与 5 篇论文笔记已完整归档，6 项 CPU 单元测试、`-O` 测试、CLI 演示与 `ruff`／`mypy --strict` 全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/14-multimodal-and-vlm-systems/02-long-video-and-streaming-vlm/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
