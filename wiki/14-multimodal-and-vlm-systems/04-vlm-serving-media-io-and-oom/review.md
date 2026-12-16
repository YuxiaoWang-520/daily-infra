# 审查记录

主题：多模态推理服务上线时，怎样定位和消除图像／视频解码 CPU 瓶颈、P0/P1 缓存漂移与突发编码 OOM？

文章状态：published。审查时间：`2026-12-16T11:12:00+08:00`

技术审查执行者与方式：主代理自审（拉取并核对 `vllm-project/vllm` `main` `56fd4fe2` 源码及设计文档）；Python 练习代码由独立子代理 `python-reviewer` 审查并给出 `APPROVE`，随后按其 MEDIUM/LOW 建议重构并全量复验通过。

教学审查执行者与方式：主代理自审。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际更新官方源码，记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本。
- [x] 算法主题核对原始论文与实现，标明简化和差异（本节属系统工程排障主题，已说明无需强行引用不相关算法论文，EPD 论文已在 `14.01` 归档）。
- [x] 公式、单位、示例与图中数据能够复算，互相一致。
- [x] 至少两道代码练习有完整答案与验收条件，基础答案已经运行并验证。
- [x] 性能估算与实测分开，所有实测结论有匹配的环境、输入与测量口径。
- [x] 参考资料、代码证据和运行记录已经在本篇目录归档。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（技术自审 + 测试驱动） | 初版测试设想 `32` 帧 `1080p` 会撑爆 `1.0 GiB` NVDEC 信号量池，实算 `3×199,065,600 = 597,196,800 B`（`569.53 MiB <= 1,024 MiB`），反而是 **`64` 帧 `1080p`**（`379.69 MiB` 通过 `682.67 MiB` CPU 解码门控，但 `3× = 1,194,393,600 B > 1.0 GiB`）或 `2` 个 API Server 均分 `1.0 GiB`（每进程 `512 MiB`）才会击穿 | 在正文 `§3.2`、`§6` 与 `run_answers.py`／`test_answers.py` 中补充 `32` 帧与 `64` 帧及 `api_server_count=2` 边界对比，精确对应 `results.json` | 单元测试 `test_nvdec_vram_reservation_and_3x_lease_boundary` 通过 |
| HIGH（技术自审 + 仿真验证） | 在模拟 `BaseMultiModalReceiverCache.get_and_update_features` 把 `data=None` 排在载荷项前的逻辑时，发现若关闭批量汇总（`collect_all_misses=False`）并在首次缺失中断，多缺失项 `imgA`/`imgC` 之间会陷入无限乒乓活锁而非仅多 `k` 次重试；同时 `send_request` 初版未模拟“P0 按模态分组、P1 按 prompt 位置重排”引发的同请求重复键 `local_dedup_recovered_hashes` | 按 `vllm/multimodal/cache/base.py` L474–515 精确实现 `p1_order` 重排与局部去重恢复，并在正文 `§3.3` 与 `RecoverySimulationResult` 中如实写明乒乓活锁与单轮自愈机制 | `test_p0_p1_cache_drift_single_retry_and_local_dedup` 通过 |
| MEDIUM（技术自审） | 初版对 `OutputProcessor.process_outputs` 中 `RequestError(code="multimodal_cache_miss", retryable=True)` 适用范围需精确核对 | 核验 `output_processor.py` L842–852，确认 `RequestError` 构造分支带有 `req_state.detokenizer is None` 条件（pooling 路径），生成路径通过 `FinishReason.ERROR` + `mm_cache_miss_hashes` 由 `AsyncLLM.output_handler` 触发失效，已在 `§4.3` 与 `references.md` 精确标注 | 与 `output_processor.py` L841–853 一致 |
| MEDIUM（Python 独立审查） | `python-reviewer` 指出 `evaluate_media_budget` 与 `send_request` 超过 50 行，且存在未使用的 `_check_finite_positive`、`p1_order` 未拦截 `bool`、`try_allocate` 命中缓存未校验 `num_embeds` 一致性等细节 | 拆分 `_compute_host_cache_bytes`、`_step_p0`、`_reorder_p1`；移除 `_check_finite_positive`；补齐 `p1_order` 布尔校验、`release_occurrence` 字符串校验及 `num_embeds` 命中一致性校验并新增边界单测 | `unittest`（正常与 `-O`）、`ruff`、`mypy --strict` 全过 |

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
| HIGH（教学与链接自审） | 正文 `§1` 出现 `[架构总览](../../wiki/index.md)` 相对路径误指向 `wiki/wiki/index.md`，且重排 `answers.py` 后 `§6` 行号锚点发生平移 | 将 `§1` 链接改为 `[全书总目录](../../index.md)`，并将 `§6` 锚点精确更新为 `L220-L324`、`L367-L533`、`L536-L662`、`L665-L720` | 将随归档后 `scripts/verify_wiki.py` 全库核验 |
| LOW（教学自审） | 复算 `§3.1`、`§3.2` 所有字节与 GiB 口径：`32×1080×1920×3 = 199,065,600 B`（`189.84 MiB`）、`bf16 TP=4` 搬运 `1,592,524,800 B`（`8×`）、NVDEC `1.0 GiB` 池预留 `3,274,912,563 B`（`3.05 GiB`，剩 `36.95 GiB`）、`4` 进程回退 `17,179,869,184 B`（`16 GiB`） | 与 `evidence/runs/cpu/results.json` 逐项核对无误 | 数值复算一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS CPU, Python 3.12.16 (`ai-infra`) | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.000s OK` | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests in 0.000s OK` | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CLI 数值演示导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，输出 `results.json` | [cli.txt](evidence/runs/cli.txt) / [results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [ruff.txt](evidence/runs/ruff.txt) / [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [mypy.txt](evidence/runs/mypy.txt) |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：`0`（`python-reviewer` 审查 `APPROVE`，后置重构已通过全量测试与静态检查，两轮自审无遗留阻断项）。
- 仍存在的限制与未执行验证：`bandit` 未安装于当前 `ai-infra` 环境（未自动安装，由人工与独立审查确认无动态执行／命令注入／硬编码凭据）；本机无 NVIDIA GPU，未实机压测 `PyNvVideoCodec` 解码吞吐、`FusedMMInputNorm` Triton 核与 `ShmTensorArena` `cudaHostRegister` 耗时，相关实测边界已在正文 `§8` 如实标明。
- 是否达到发布标准及依据：已达到发布标准（固定 `vllm` `56fd4fe2` 4 份源码摘录与元数据完整归档，6 项 CPU 单元测试、`-O` 测试、CLI 演示与 `ruff`／`mypy --strict` 全过，两轮审查与独立 Python 审查均通过）。
- 正文、资料、练习、答案与索引是否一致：一致（归档至 `wiki/14-multimodal-and-vlm-systems/04-vlm-serving-media-io-and-oom/` 后由 `scripts/verify_wiki.py` 全库核验）。

## 勘误与更新

暂无。
