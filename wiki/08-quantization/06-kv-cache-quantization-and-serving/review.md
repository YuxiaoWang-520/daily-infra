# 审查记录

主题：KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？

文章状态：`published`。审查时间：`2026-12-02T16:10:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节撰写代理（自审，非独立审查）。

教学审查执行者与方式：本节撰写代理（自审，非独立审查）。

Python 代码审查执行者与方式：独立 `python-reviewer` 子代理对 `code/` 全部 Python 文件与 Ruff 配置执行代码审查（范围局限于本节代码，不替代正文与证据审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应长上下文／高并发推理真实瓶颈，核心结论均有固定源码、原始论文与 CPU 实测支撑。
- [x] 实际只读检阅本地已拉取的 vLLM `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（获取时间 `2026-12-02T15:23:12+08:00`），未修改 `.cache/upstream/*`。
- [x] 逐一核对 `kv_cache.py`、`cache_kernels.cu`、`quant_utils.cuh`、`triton_reshape_and_cache_flash.py`、`flash_attn.py`、`kv_cache_interface.py`、`kv_cache_utils.py` 与 `cache.py` 入口、分支条件与永久链接。
- [x] 核对 KIVI（`arXiv:2402.02750`）与 KVQuant（`arXiv:2401.18079`）的核心机制，明确标出论文路线与 vLLM 主流 FP8 落地的差异。
- [x] 70B GQA 字节账本、FP8 量程（`448.0` vs `240.0` vs `57344.0`）、RoPE 旋转示例及所有对比表格数字均可复算并与 `evidence/runs/cpu/results.json` 一致。
- [x] 两道代码练习具备完整契约、参考实现、边界条件与 15 项单测；普通模式与 `-O` 模式均全部通过，`mypy --strict`、`ruff check`、`ruff format --check` 与 CLI 导出均退出 `0`。
- [x] 理论容量／读量账本、CPU 合成数值验证与 GPU 线上实测边界严格区分，未捏造 GPU 吞吐或大模型准确率数字。
- [x] 8 份 verbatim 源码片段、LICENSE、论文笔记、图源、实测日志与 `evidence/SHA256SUMS` 均完整归档于本节目录。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | 在线检索摘要误将 FP8 E4M3 动态范围泛化为 `±240.0`（实际是 AMD `float8_e4m3fnuz` 上限，NVIDIA OCP `float8_e4m3fn` 上限为 `448.0`） | 用本机 PyTorch `torch.finfo` 与 vLLM `kv_cache.py` L115 `is_fp8_fnuz()` 双重核验，正文与参考资料明确区分 `448.0` 与 `240.0` | `torch.finfo` 输出 `e4m3fn: 448.0`、`e4m3fnuz: 240.0`、`e5m2: 57344.0`，与 `results.json` 一致 |
| MEDIUM（已修复） | 初版练习一中，Head 1 处于 FP8 正常范围且 `v[29]` 仅在 4 个通道放尖峰，导致无法体现 per-head FP8 救回低幅值头次正规数下溢，且 Value 全局 L2 掩盖了 per-channel 摧毁相邻正常 token 的问题 | 修正合成负载使 Head 1 处于低量级（`absmax ≈ 0.103`）、`v[29]` 为全通道 token 级尖峰，并新增逐头 `k_head_rel_l2` 与逐 token 平均相对误差 `mean_tok_rel_l2` | 复跑单测与 CLI：Head 1 误差从 `0.0646` 降至 `0.0261`（`2.48×` 改善）；Value `mean_tok_rel_l2` 下 per-token `0.0538` 远优于 per-channel `0.3184`（`5.9×`），正文专门剖析了全局 L2 评估陷阱 |
| LOW（已修复） | 初次截取 `kv_cache.py` 截止到 L196，截断了 L195–L201 对未校准 `q_scale`/`prob_scale` 的警告日志 | 补全 `kv_cache.py-L20-L201.txt` 并更新元数据哈希 | 永久链接与本地片段完整覆盖 L20–L201 |

## 第二轮：教学逻辑与表达

- [x] 从 70B GQA 权重已 W4A16 却仍撞上 KV 容量与带宽墙的真实数字出发，自然引出唯一主问题。
- [x] 先用 4×4 可口算的 Key／Value 矩阵与 RoPE 二维旋转数字讲清直觉，再进入公式、vLLM 源码与工程门禁。
- [x] Mermaid 流程图与独立图源 [figures/kv-cache-quant-flow.mmd](figures/kv-cache-quant-flow.mmd) 一致，无 HTML 标签，节点与正文符号严格对应。
- [x] 方案选择明确给出收益来源、元数据开销、收益消失条件（短上下文／小并发／Prefill 算力受限／尾块碎片）及四层上线门禁。
- [x] 两道练习题干独立于答案；详解使用 `<details>` 折叠，给出运行命令、真实数值、常见错误与 GPU 验证边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四层，并给出对应要点。
- [x] 正文无占位符，中文全角标点与中英文空格规范一致，本节内部与跨章前置链接均按约定格式核对。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 初版 Mermaid 图节点中使用了 `<br/>` 换行标签，部分 Markdown 渲染器不推荐在 Mermaid 标签内使用 HTML | 改为纯文本中文分号断句的单行节点标签，确保跨渲染器兼容且与正文完全一致 | 核对 `figures/kv-cache-quant-flow.mmd` 与正文嵌入块逐字一致 |
| LOW（核验确认） | 检查 Prefix Cache 隔离表述，避免误导读者以为 vLLM 单进程内就会发生 dtype 混用 | 明确区分“单进程引擎内所有请求共享同一种 `kv_cache_dtype`”与“跨实例共享／PD 分离／外置 KV 存储因固定 `NONE_HASH` 导致跨格式静默别名”的真实边界 | 与 `kv_cache_utils.py` L88–L106、L677–L778 完全一致 |

## 独立 Python 代码审查（`python-reviewer`）

独立 `python-reviewer` 审查了本节 `code/` 下全部 5 个文件，确认核心量化、GQA、容量账本与 Prefix Cache 链式哈希数学正确，给出 **0 CRITICAL、2 HIGH、7 MEDIUM、4 LOW** 发现；全部发现均已修复并复验：

| 严重程度 | 独立审查发现 | 实际修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH #1（已修复） | `evaluate_kv_quant_modes` 中 `phys_order` 写死 6 个块，当 `seq_len=128, block_size=16`（8 块）会触发 `IndexError`；`build_synthetic_kv_workload` 缺少对 `seq_len`、`num_kv_heads`、`head_dim`、`num_q_heads` 的显式边界校验 | `_build_paged_layout` 校验 `block_size > 0`，对 6 块保留原确定性排列、对任意 `num_logical_blocks != 6` 从 `num_logical_blocks + 2` 块池生成确定性排列；`build_synthetic_kv_workload` 显式校验 `seq_len >= 78`、`num_kv_heads == 2`、`head_dim >= 32` 且为偶数、`num_q_heads >= 2` 且整除 `num_kv_heads` | 新增 `test_dynamic_phys_order_scales_beyond_6_blocks_and_validates_workload`（含 `seq_len=128, block_size=16` 与 5 组非法参数），全部通过 |
| HIGH #2（已修复） | `run_answers.py` 先创建目录、打开 `results.json` 后再执行实验与序列化，若中途失败会留下空文件，且未拦截 symlink 或非目录路径、缺少 `main()` 文档字符串 | 新增 `_validate_output_target` 在执行计算前拦截 symlink、非目录路径与已存在的 `results.json`；在内存中完成 `json.dumps(..., allow_nan=False)` 后再以 `"x"` 写入并捕获 `FileExistsError`；补充 `main()` 文档字符串 | 新增 `test_cli_runner_exports_valid_json_and_refuses_unsafe_targets` 验证覆盖拦截与非目录拒绝，退出码非 0 且错误消息清晰 |
| MEDIUM（7 项，已修复） | 若干边界校验缺失或位于早退之后（`unquantized_bytes_per_element`、`weight_bytes_per_gpu`、`asymmetric_int4_quant_dequant` 整除校验、`calibrate_static_kv_scales` 非空／有限性、索引张量整数 dtype、`reference_gqa_attention` GQA 整除）；`QuantizedPrefixCachePool.access()` 在 `include_format_in_key=False` 时跳过 `block_size` 检查且未暴露 `include_salt_in_key` 测试路径；缺少 `TypedDict`、`Literal`、`Sequence[int]` 与不可变 `tuple[float, ...]`；`evaluate_kv_quant_modes` 与 `_compute_metrics` 偏长且 INT4 代码重复 | 全部前置校验补齐；提取 `_quant_dequant_int4_grouped`、`_build_paged_layout`、`_run_paged_fp8_mode`、`_evaluate_int4_modes` 与 `_ReferenceAttention`/`_CandidateAttention`；引入 `KVCapacityLedger(TypedDict)`、`INT4Axis = Literal[...]`、`Sequence[int]` 与 `k_head_rel_l2: tuple[float, ...]`；`QuantizedPrefixCachePool.access()` 无条件校验 `block_size` 并新增 `include_salt_in_key`；在 `AttentionErrorMetrics` 中显式记录 `k_quantized_tokens`／`v_quantized_tokens`；在 `compute_prefix_block_hashes` 中改用 `asdict(kv_fingerprint)` | `mypy --strict` 零错误通过；补齐 `page_alignment_bytes > 1`、`float8_e5m2`、全负 `slot_mapping`、`attn_weights` 精确对齐与零填充、`tenant_leaks` 计数测试；既有 `results.json` 核心发布数值保持一致 |
| LOW（4 项，已修复） | `test_answers.py` 存在 `SIM117` 嵌套 `with`；仅测了 2 个 `exercises.py` stub；缺少 `SIM` 规则检查 | `.ruff.toml` 加入 `SIM` 规则并合并嵌套 `with`；扩展 `test_all_five_starter_stubs_raise_not_implemented` 覆盖全部 5 个 stub | `ruff check`、`ruff format --check`、`mypy --strict` 与 15 项双模式单测全部退出 `0` |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态检查（含 `SIM`） | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache wiki/08-quantization/06-kv-cache-quantization-and-serving/code` | 退出 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check --no-cache wiki/08-quantization/06-kv-cache-quantization-and-serving/code` | 退出 `0`（`5 files already formatted`） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy `2.4.1` | `MYPYPATH=wiki/08-quantization/06-kv-cache-quantization-and-serving/code /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir /dev/null wiki/08-quantization/06-kv-cache-quantization-and-serving/code` | 退出 `0`（`Success: no issues found in 4 source files`） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通） | macOS arm64 CPU，Python `3.12.16`，PyTorch `2.15.0` | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s wiki/08-quantization/06-kv-cache-quantization-and-serving/code -p "test_*.py" -v` | 退出 `0`（`Ran 15 tests ... OK`） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s wiki/08-quantization/06-kv-cache-quantization-and-serving/code -p "test_*.py" -v` | 退出 `0`（`Ran 15 tests ... OK`） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验数据导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 wiki/08-quantization/06-kv-cache-quantization-and-serving/code/run_answers.py --output-dir wiki/08-quantization/06-kv-cache-quantization-and-serving/evidence/runs/cpu` | 退出 `0`（导出 `results.json`） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 校验和清单 | 本节全部归档文件 | 生成并逐条校验 `evidence/SHA256SUMS` | 退出 `0`（全部条目哈希一致） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（含独立 `python-reviewer` 报告的 2 项 HIGH、7 项 MEDIUM、4 项 LOW，均已修复并复验）。
- **仍存在的限制与未执行验证**：本节仅在 CPU 环境下运行了 PyTorch `float8_e4m3fn`／`float8_e5m2` 与 INT4 数值仿真及容量／前缀隔离单测，未在 Hopper／Blackwell GPU 上执行真实 70B 模型的 FlashAttention FP8 延迟微基准、端到端 TTFT／ITL／Goodput 压测或长上下文 NIAH／RULER 大模型评测；正文技术证据与教学两轮审查为自审，独立审查仅覆盖 `code/` Python 代码。
- **是否达到发布标准及依据**：达到本仓库完整 Wiki 小节的发布标准——一手源码（固定 commit）、原始论文核对、可复算理论账本、两道 CPU 可执行代码练习、15 项双模式单测、`mypy --strict` 与 Ruff 检查、独立 Python 代码审查闭环以及完整证据与校验和均已通过。
- **正文、资料、练习、答案与索引是否一致**：本节目录内正文、参考资料、审查记录、代码与证据已全部核对一致；全库索引文件（`wiki/08-quantization/README.md`、`wiki/index.md`、`wiki/changelog.md`、`ROADMAP.md`）按职责边界交由父流程统一更新并执行全局 `verify_wiki.py`。

## 勘误与更新

- `2026-12-02`：根据独立 `python-reviewer` 审查意见修复 `code/` 中的 2 项 HIGH、7 项 MEDIUM、4 项 LOW 问题（动态 `phys_order`、输入校验、fail-fast 原子输出、严格类型注解与扩展单测至 15 项），并补跑 `ruff`、`mypy --strict`、双模式 `unittest`、CLI 导出与 `SHA256SUMS` 全量复验。
