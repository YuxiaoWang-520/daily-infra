# 审查记录

主题：W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？

文章状态：`published`。审查时间：`2026-12-02T16:10:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：本节编写 subagent（正文与证据自审，未伪称独立审查）。

教学审查执行者与方式：本节编写 subagent（正文与表达自审，未伪称独立审查）。

Python 代码审查执行者与方式：由主协调 Agent 调度的独立 `python-reviewer` 专用角色，审查范围限于 `wiki/08-quantization/03-weight-only-quantization-gptq-awq/code/` 下的全部 Python 文件；检出问题由本节编写 subagent 逐项修复并经 `ruff`、`mypy --strict`、普通／`-O` 模式 `unittest` 与 `run_answers.py` 全量复验。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据（Roofline、GPTQ 与 AWQ 原始论文及固定 commit vLLM 源码）。
- [x] 实际读取本地只读缓存的 vLLM `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`（获取时间 `2026-12-02T15:23:12+08:00`），保存 6 份原文节选、完整 Apache-2.0 `LICENSE` 与 `source-manifest.json`。
- [x] 核对 `AutoGPTQConfig`、`AutoGPTQLinearMethod`、`normalize_and_validate_gptq_desc_act`、`get_checkpoint_weight_mapper`、`AutoAWQConfig`、`AutoAWQMarlinLinearMethod`、`AutoAWQLinearMethod` 与 `MarlinLinearKernel` 的条件分支和永久链接。
- [x] 核对 GPTQ（`arXiv:2210.17323v2`）与 AWQ（`arXiv:2306.00978v6`）相关章节与公式，明确标注了论文与 vLLM 当前实现的差异（如 vLLM 拒绝动态 `desc_act=True`、`AutoGPTQConfig` 仅对称 INT4/INT8，以及本节 AWQ 代码不含第二阶段权重截断）。
- [x] 正文所有公式、单位、4×4 与 32×128 算例数据及 Roofline 表格均经 Python 复算并与 `evidence/runs/cpu/results.json` 逐项核对一致。
- [x] 两道代码练习具备独立起始框架、完整参考答案与 21 项边界单测；普通模式与 `-O` 模式均 100% 通过，`ruff check`、`ruff format --check` 与 `mypy --strict` 均退出 0。
- [x] 理论估算（Roofline）、CPU 合成验证（4×4 与 32×128 假量化）与未执行的 GPU 实测严格分开标注，无越界外推。
- [x] 参考资料、源码片段、论文笔记、图源、运行日志与 `SHA256SUMS` 均完整归档于本节目录内。

### 实际发现与修正（正文与开发自审）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH（已修复） | 正文第 2.2 节临界 token 数 $M^*$ 公式与练习二常见错误提示中，分母误将 $1 - R(1/K + 1/N)$ 写成 $1 - 2R(1/K + 1/N)$ | 修正 `README.md` 两处公式为 $M^* = \frac{R \cdot b_W}{2[1 - R(1/K + 1/N)]}$ | $R=150, b_W=2.0, K=N=4096 \Rightarrow 161.8546$，与 `results.json` 一致 |
| MEDIUM（已修复） | `gptq_quantize_layer` 初版在 `block_size=3, group_size=4`（动态分组跨延迟块右边界 `i2`）时未将块内待冲刷更新计入组拟合视图，被 Schur 补单测捕获 | 保存失败日志至 [gptq-block-boundary-before-fix.txt](evidence/runs/gptq-block-boundary-before-fix.txt)，提取 `_fit_dynamic_group_view` 补齐待冲刷更新 | 对称／非对称及 `block_size ∈ {1, 3, 4, 12}` 均与显式 Schur 补误差 `< 1e-10` |
| MEDIUM（已修复） | `awq_search_scales` 初版直接用几何均值归一化后的绝对步长比值作为 `salient_group_delta_ratio`，单独看时可能小于 1 | 改为相对组中位数缩放系数的步长膨胀比 $\tilde{\Delta}'/\Delta$ 与相对放大倍数 $\tilde{s}_{\text{salient}}$ | 4×4 输出 `salient_channel_scale = 2.3140`、`delta_ratio = 1.0124`、`error_factor = 0.4375` |

## 独立 Python 代码审查（`python-reviewer`）

独立 `python-reviewer` 对 `code/` 审查共检出 **0 CRITICAL、3 HIGH、6 MEDIUM、2 LOW**，现已全部修复并复验：

| 严重程度 | 审查发现 | 修复措施 | 复验结果 |
| --- | --- | --- | --- |
| HIGH #1（已修复） | `fit_group_quant_params` 非对称分支未将 `[w_min, w_max]` 扩展至包含 `0.0`，当整组权重同号（如 `[1, 2, 3, 4]`）且零点截断在 `[0, q_max]` 时发生严重截断误差，且逐行 Python 循环 | 改为向量化计算 `w_min = np.minimum(min, 0.0)`、`w_max = np.maximum(max, 0.0)`，保证 `qzeros ∈ [0, q_max]` 下任意同号组均满足 `max_err <= 0.5 * scale` | 新增 `test_same_sign_asymmetric_groups_have_half_step_error_bound`（2/4/8-bit 全通过）；复跑 `results.json` 确认正文 4×4 与 32×128 数值完全不变 |
| HIGH #2（已修复） | `exercises.py` 存在 `-> Any` 返回类型且公开函数参数超过 5 个 | 引入不可变 `GPTQConfig`／`AWQConfig` dataclass，所有公开函数参数均 `<= 5`，`exercises.py` 返回精确类型 `GPTQResult`／`AWQResult`／`RooflineReport` 并同步 `README.md` 与 `code/README.md` | `mypy --strict --cache-dir=/dev/null code` 退出 0（4 文件 0 错误） |
| HIGH #3（已修复） | `gptq_quantize_layer`、`awq_search_scales`、`analyze_w4a16_roofline` 篇幅偏长／嵌套过深且量化逻辑在两处重复 | 抽出共享 `_quantize_dequantize_array` 及 `_prepare_damped_hessian`、`_GPTQState`／`_select_column_quant_params`／`_run_gptq_blocks`、`_grid_search_awq_alpha`、`_evaluate_roofline_point` 等小函数 | AST 复查确认 `answers.py` 与 `exercises.py` 所有函数 `<= 49` 行、嵌套 `<= 3`、公开参数 `<= 5` |
| MEDIUM（已修复，6 项） | (1) `crossover_tokens` 未校验 `b_w_w4 < 2.0`；(2) 死通道置 `1.0` 后干扰 `actorder` 排序及阻尼均值；(3) `quantize_column_with_params`／`layer_output_mse`／`analyze_w4a16_roofline(layout)` 缺输入校验；(4) `run_answers.py` 先 `open("x")` 再序列化且未拒绝符号链接目录；(5) `mypy --strict` 4 处类型／无用 `type: ignore` 告警；(6) 缺少同号非对称、`actorder+static_groups` Schur 等价、2/8-bit、全零 `X` 及非压缩布局测试 | 逐项修复：`crossover_tokens` 要求 `deq_oh > 0 and b_w_w4 < 2.0`；保留原始 `orig_diag` 排序（死通道排最后）与活跃通道均值算阻尼（全死通道退化为 `1.0`）；补全三处边界校验；`run_answers.py` 内存中完成 `json.dumps` 再写入并拒绝符号链接；移除无用 ignore 与未使用变量；扩充单测至 21 项 | `ruff`、`mypy --strict`、普通与 `-O` 模式 21 项单测全部退出 0 |
| LOW（已修复，2 项） | AWQ 几何均值 `sqrt(max * min)` 存在大数相乘溢出风险；`test_answers.py` 存在未使用的 `d_row` 变量 | 改为 `math.sqrt(max) * math.sqrt(min)`；未使用变量改为 `_` | 静态检查与全套单测退出 0 |

## 第二轮：教学逻辑与表达

- [x] 从 70B 线上 Decode 延迟与大 batch 反转的真实场景切入，先用具体字节账本澄清“W4A16 不提算力只省带宽”，再过渡到 4×4 算例、原理推导与 vLLM 源码。
- [x] 4×4 算例把显著通道特意放在最后一列（第 3 列），用同一组数据直观演示 RTN 崩塌、GPTQ `desc_act=False` 失效、`desc_act=True` 第 2 列两处 `-1` 格补偿、AWQ 步长仅涨 `1.24%` 却降 MSE `93.6%`，以及 OOD 相关性翻转反例。
- [x] Mermaid 总览图 [figures/gptq-vs-awq.mmd](figures/gptq-vs-awq.mmd) 无 HTML 标签、符号与正文一致，正文内嵌并附源码链接。
- [x] 每段 vLLM 源码前先点明它回答前文的哪一个工程问题（打包与对称性、`desc_act` 拒绝原因、大 batch `>= 256` 启发式切换）。
- [x] 两道练习题目不依赖先看答案；`<details>` 详解给出推导、真实踩坑记录、常见错误与完整复现命令；面试追问覆盖基础、推导、实现、选型与排障。
- [x] 中文正文使用全角标点并在中英文与数字间保留半角空格；规划中后续小节（`08.05`、`08.06`）仅作文字提及，无死链、无占位符。

### 实际发现与修正（教学表达自审）

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 第 3.4 节对比表中，`GPTQ (actorder + static_groups)` 一行在 4×4 校准列最初只写了 `g=2` 的 `0.025353` 而其余行是 `g=4` | 明确标注为 `0.017349`（`g=4`；`g=2` 为 `0.025353`）并补齐 `g=4` OOD 列数值 `0.063042` | 同列口径完全对齐 |
| LOW（已修复） | Mermaid 初稿使用了 `<br/>` 标签 | 改用全角分隔符 `｜` 与 `；` 重写 [figures/gptq-vs-awq.mmd](figures/gptq-vs-awq.mmd) 并同步更新正文内嵌块 | 正文内嵌图与 `.mmd` 逐字一致，无 HTML 标签 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 分块边界修复前回归 | Python `3.12.16`、NumPy `2.5.4`、macOS arm64 CPU | `PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest test_answers.GPTQTests.test_cholesky_lazy_block_matches_explicit_schur_oracle -v` | 退出 `1`（预期失败：复现 `block_size=3` 偏差） | [gptq-block-boundary-before-fix.txt](evidence/runs/gptq-block-boundary-before-fix.txt) |
| Ruff 静态检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache code` | 退出 `0`（`All checks passed!`） | [ruff.txt](evidence/runs/ruff.txt) |
| Ruff 格式检查 | Ruff `0.17.3` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check code` | 退出 `0`（全部文件已格式化） | [ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy `2.4.1` | `/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null code` | 退出 `0`（4 个源文件 0 错误） | [mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（普通模式） | Python `3.12.16`、NumPy `2.5.4`、CPU | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s code -p 'test_*.py' -v` | 退出 `0`（21 项全通过） | [unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 模式） | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s code -p 'test_*.py' -v` | 退出 `0`（21 项全通过） | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| CPU 实验报告导出 | 同上 | `PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出 `0`（生成完整 JSON 报告） | [cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| SHA-256 完整性校验 | macOS `shasum -a 256 -c` | `shasum -a 256 -c evidence/SHA256SUMS`（在本节目录下） | 退出 `0`（全部 27 项归档文件校验一致） | [SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（正文公式 HIGH 与独立 `python-reviewer` 检出的 3 项 HIGH、6 项 MEDIUM、2 项 LOW 均已全部修复并复验）。
- **仍存在的限制与未执行验证**：本机无 CUDA GPU，未执行 Marlin／AWQ CUDA kernel 实测、未编译运行 vLLM，亦未在真实 7B／70B 权重上评测端到端 WikiText-2／MMLU 质量或 TTFT／ITL。
- **是否达到发布标准及依据**：本节目录内的正文、参考资料、源码固定快照、论文笔记、两道可执行练习、21 项单测、`mypy --strict` 报告以及 `SHA256SUMS` 均已就绪并通过复验；全库索引一致性由主协调 Agent 汇总验证。
- **正文、资料、练习、答案与本节归档是否一致**：一致。

## 勘误与更新

暂无。
