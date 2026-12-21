# 审查记录

主题：面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享（跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用策略）。

文章状态：published。审查时间：`2026-12-21T11:20:00+08:00`。

技术审查执行者与方式：主执行者技术事实自审 + 独立子代理 `python-reviewer` 对 `code/` 四份 Python 文件执行两轮独立代码审查（初审指出 6 项 HIGH、4 项 MEDIUM、4 项 LOW，修复后复审全部通过：0 CRITICAL / 0 HIGH / 0 MEDIUM）。

教学审查执行者与方式：主执行者对照 `docs/EDITORIAL.md` 与 `templates/article.md` 执行教学表达自审。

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
| HIGH | 初稿 `README.md` 中 SGLang 永久链接误写为 `github.com/sglang/sglang`，与仓库真实远端 `github.com/sgl-project/sglang` 不符 | 修正为固定 commit 的 `sgl-project/sglang` 永久链接 | 已复核全部 3 个仓库远端 URL 与 SHA 一致 |
| HIGH | 核对 NDSS 2025 *PROMPTPEEK* 表 II 时发现“已知模板反推输入（`50–132` req/tok）”与“已知输入反推模板（`18–59` req/tok）”两组区间在初稿中被混写 | 对照表 II 原始列头拆清三类场景的成功率与请求数区间，并同步更新 `paper-notes.md` | 已核对原文摘要及表 II 数值无误 |
| HIGH | 独立 `python-reviewer` 指出 6 项 HIGH 问题：Python 3.9 `typing.get_type_hints()` 不兼容 `str \| None`；`sentinel_attention_output` 在 `sum(query) <= 0` 下失效；`alias_aware_deallocatable_slots` 未防同槽双释放；`simulate_tool_pause_pool` 占用时段建模及复杂度问题；`PipelineDecision` 字段自洽性；`simulate_promptpeek_lpm_probe` 冗余哈希 | 在 `exercises.py`/`answers.py` 改用 `Optional[str]`，补齐边界校验与 `seen_freed` 去重，引入 `PauseSimConfig` + `heapq` 事件循环，修正 `recompute_ms_per_layer` 与 `match_prefix_len` 直接复用 | `python-reviewer` 复审确认 0 CRITICAL / 0 HIGH / 0 MEDIUM，11 项单元测试（含 `-O`）全部通过 |
| MEDIUM | 独立 `python-reviewer` 指出 `run_answers.py` 序列化 `Infinity` 非严格 RFC 8259 JSON、PEP 8 导入顺序与超长行、以及 `test_answers.py` 异常路径覆盖不足 | 改用 `None` 表达无界死锁 JCT 并强制 `allow_nan=False`，规范行宽与导入顺序，补充 3 个错误路径与类型提示测试，并将 `avg_jct_sec` 空值断言改为 `self.assertIsNotNone` | `python3 -m unittest` 与 `python3 -O -m unittest` 均 `Ran 11 tests in 0.001s, OK` |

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
| MEDIUM | 离散事件仿真引入 `tool_output_blocks` 占用时段后，`eager_evict` 与 `continuum_ttl` 的数值变化为 `1.500 s` vs `1.4125 s`（原草稿写 `1.100 s` vs `1.0125 s`） | 同步更新第 3.2 节正文与 `evidence/runs/cpu/results.json`、并补充 `sum(query) > 0` 哨兵边界说明 | 已逐项核对 `README.md` 与 `results.json` 完全一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| `code/test_answers.py`（常规） | macOS / Python 3.9.6（仅标准库） | `python3 -m unittest discover -s .../code -p "test_*.py" -v` | exit `0`，`Ran 11 tests in 0.001s, OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| `code/test_answers.py`（`-O`） | macOS / Python 3.9.6 | `python3 -O -m unittest discover -s .../code -p "test_*.py" -v` | exit `0`，`Ran 11 tests in 0.001s, OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| `code/run_answers.py` | macOS / Python 3.9.6 | `python3 .../code/run_answers.py --json-out .../cpu/results.json` | exit `0`，严格 JSON 输出（`allow_nan=False`） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| 全库交付脚本 | macOS / Python 3.9.6 | `python3 scripts/verify_wiki.py --run-tests` | 归档后运行核验 | 归档后见终端输出 |

## 发布结论

- 未解决的 CRITICAL／HIGH 问题：无（0 CRITICAL、0 HIGH）。
- 仍存在的限制与未执行验证：本地环境无 GPU 与 `numpy`／`ruff`／`mypy`，所有实验均为纯标准库 CPU 离散事件与小尺寸数值验证；GPU 吞吐与 FlashInfer 长序列量化误差引自一手论文口径并已明确边界。
- 是否达到发布标准及依据：是。已固定并归档 `vllm@36a0cca3`、`sglang@2795198f`、`LMCache@c44fcd0e` 与 4 篇一手论文依据，独立 `python-reviewer` 审查通过，11 项单元测试在常规与 `-O` 模式均通过。
- 正文、资料、练习、答案与索引是否一致：一致。

## 勘误与更新

暂无。
