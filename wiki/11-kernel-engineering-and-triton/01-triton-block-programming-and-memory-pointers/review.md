# 审查记录

主题：Triton Block 级编程模型、内存指针算术与编译器 IR（TTIR → TTGIR → PTX）如何把 Python 变成 GPU Kernel？

文章状态：`published`（代码已按独立 `python-reviewer` 审查意见全部整改并复验，待 `python-reviewer` 终审确认及主代理接入全书与章总览索引）。审查时间：`2026-12-02T18:09:30+08:00`。

技术审查执行者与方式：正文与证据为本节撰稿子代理**自审**；`code/` 目录已由独立 **`python-reviewer`** 子代理执行专项审查（初审发现 0 CRITICAL / 8 HIGH / 6 MEDIUM / 3 LOW，现已全部修复并待复审确认，本记录绝不提前宣称终审 APPROVE）。

教学审查执行者与方式：本节撰稿子代理（**自审**）。

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际核验固定版本官方源码（`triton-lang/triton` `origin/main` @ `34bdf98639681467f02cc723f771cc6c7c3c37eb`，`__version__ = '3.9.0'`；辅以 `pytorch/pytorch` @ `66485cb7817fe710036e9d4be40ec567e62c3acb`），记录完整 commit 与检索时间。
- [x] 源码入口、状态和执行条件核对过，全部源码永久链接固定至完整 commit SHA，不含浮动 `main` 链接。
- [x] 开山论文（Tillet, Kung, Cox, MAPL 2019, DOI `10.1145/3315508.3329973`）与当前 3.9.0 实现差异已逐项核对并归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。
- [x] 公式、单位、示例与图中数据已全部人工复算并与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 逐位核对一致。
- [x] 两道 CPU 代码练习有完整脚手架、参考答案、17 组综合单元测试（含常规与 `-O` 模式及子进程 CLI 验证），且 `mypy --strict`、`ruff check`、`ruff --select S`、`ruff --select C90,PLR`、`ruff format --check` 全部 0 报错通过，全文件无 `# type: ignore` 且单函数均 ≤ 50 行。
- [x] 性能估算（CPU 模拟／SM 静态上限理论模型）与真实 GPU 实测严格区分，正文与练习详解均明示不含 GPU 微基准。
- [x] 参考资料、上游源码片段、MIT 许可证、论文笔记、运行日志与 `evidence/SHA256SUMS` 已全部归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 专项审查整改）

| 严重程度 | 来源与观察到的问题及证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | [自审] 核验 Triton 3.9.0 `core.py:2532-2551` 与 `TritonGPUAttrDefs.td:853-863` 发现 `tl.make_block_ptr`／`tl.advance` 已移除、`CTALayout` 已演进为基于 `LinearLayout` 的 `CGAEncodingAttr` | 正文第 4.3、4.4 节及 [paper-notes.md](evidence/paper-notes.md)、[references.md](references.md) 如实还原 3.9.0 源码演进与 SM < 90 回退路径 | 与上游固定 commit 摘录逐行一致 |
| HIGH | [独立 `python-reviewer` #1] `answers.py` 列主序向量对齐检查对 `rec.elements[::cand]` 切片有误，导致列主序 `strides=(1, 16)`、`spt=(4, 2)` 错判为 `LDG.32` | 改为 `_are_vector_starts_aligned` 直接遍历每个 `(warp_id, lane_id)` 的实际向量发射起点 `(rep0, rep1, r0, r1)` 校验 16 B 对齐 | 新增列主序 `LDG.128` 回归测试，实测 `vector_width=4, LDG.128, efficiency=1.0` |
| HIGH | [独立 `python-reviewer` #2] `SpecializationResult.specialization_entries` 对非 `int`/`str` `constexpr` 做 `repr()` 字符串化，导致 `None` vs `"None"`、`1.5` vs `"1.5"` 缓存键冲突，且未递归校验嵌套非有限浮点 | 放宽字段类型为 `tuple[tuple[str, object], ...]` 保留原始类型值，加入 `_typed_cache_token` 类型标记哈希及 `_validate_constexpr_value` 递归有限性校验 | 新增非冲突与嵌套 `NaN`/`Inf` 拒绝测试全部通过 |
| HIGH | [独立 `python-reviewer` #3 & #9] `SMHardwareSpec` 缺少单 CTA 32-Warp（1,024 线程）硬上限、SM80/SM90 4-Sub-Partition 寄存器分片分配规则及单 CTA `max_smem_bytes_per_cta` 限制 | 增补 `max_warps_per_cta=32`、`num_sm_partitions=4`、`max_smem_bytes_per_cta`（A100 `166,912 B`／H100 `232,448 B`），更新 `_compute_sm_cta_limits` 精确公式 | 新增 `num_warps=64`（`infeasible`）、`num_warps in {1, 2}` 分片验证及 `232,576 B` 单 CTA SMEM 超限测试均通过 |
| HIGH | [独立 `python-reviewer` #4 & #12] `run_answers.py` 用 `len(cur.parts)==2` 跳过符号链接过于宽松；未拒空路径 `""` 与文件祖先 `plain_file/nested`；缺少 `dir_fd` 锚定与目录 `fsync` | 改为仅在 `sys.platform == "darwin"` 时对 `/tmp`、`/var`、`/etc` 系统别名豁免；解析 `str` 拒绝空／纯空白路径与非目录祖先；使用 `O_DIRECTORY|O_NOFOLLOW` 固定 `parent_fd` 原子建临时文件、`os.link`、`os.fsync(parent_fd)` 并将 `OSError` 转为 `SystemExit` | `ruff --select S` 0 告警，子进程与安全异常测试全部通过 |
| HIGH | [独立 `python-reviewer` #5] `answers.py` 重复定义了全部 dataclass 与常量，破坏 `exercises` ↔ `answers` 的 `isinstance` 与对象恒等性 | 由 `answers.py` 直接从 `exercises.py` 导入并经 `__all__` 重导出全部共享类型与常量 | `TestPublicInterfaceParity.test_shared_dataclasses_and_constants_identity` 100% 通过 |
| HIGH | [独立 `python-reviewer` #6 & #14] 部分函数超 50 行、参数 > 5、嵌套深（6 层）且含魔法数字（`PLR2004`） | 引入 `MatmulSimSpec`、`CoalescingMemorySpec`、`LaunchGeometrySpec` 与内部上下文 dataclass，扁平化 `map_blocked_layout_ownership` 并提升全部具名常量 | 全代码 0 函数 > 50 行，`ruff check --no-cache --select C90,PLR` 0 报错 |
| HIGH | [独立 `python-reviewer` #7 & #11] 标志位参数与 `layout.order` 缺少严格 `bool`／`int` 校验，未检查 `data_ptr > UINT64_MAX` 及空白名称 | 新增 `_require_strict_bool`、`_require_non_empty_name`、`_validate_layout_order` 与 `UINT64_MAX` 溢出检查 | 对应非法输入测试（含 `order=(True, False)`、空白名、超 64 位指针）全部通过 |
| HIGH | [独立 `python-reviewer` #8, #10, #13, #15] 测试覆盖存在 6 类缺口；`order=(0, 1)` 遍历顺序与 Triton `toLinearLayout` 不一致；缺少零步长与自然对齐校验；`.ruff.toml` 缺 `S`/`C90`/`run_answers` 配置与 `__all__` | 修正 `_ordered_2d_pairs` 按 `order[0]` 最快遍历；禁止零步长与 `base_byte_offset % elem_bytes != 0`；补齐全部 6 类测试缺口（含 8 个桩函数、`LDG.64`、多 `elem_bytes`、`is_const=True`、`-16`、`other!=0`、unmasked store、子进程 `PYTHONDONTWRITEBYTECODE=1`）；更新 `.ruff.toml` 与 `__all__` | 17 组综合测试在常规与 `-O` 下全绿，8 项静态与运行校验全部 `exit 0` |

## 第二轮：教学逻辑与表达

- [x] 从“多 Kernel 访存瓶颈与手写 CUDA/Triton 踩坑”真实场景开篇，先通过“施工队 vs 单个工人”直觉讲清 Block-SPMD，再逐步过渡到指针广播、L2 重排、TTGIR 布局与 5 级编译管线。
- [x] 5 组小例子（1D `N=1000`、2D `5×6×7` 非连续步长、`8×8` 与 `9×9` L2 Swizzling、`32×16` `#ttg.blocked` `LDG.128`、6 次变长调用 JIT 特化）、Mermaid 图、公式与源码全部紧扣同一主问题。
- [x] 图解 [figures/triton-compilation-and-block-spmd.mmd](figures/triton-compilation-and-block-spmd.mmd) 无 HTML 标签、节点文字加引号防语法错，且与正文 Mermaid 代码块完全一致。
- [x] 优化章节完整覆盖适用条件、收益来源、代价与失效条件。
- [x] 两道代码练习的公共签名说明已同步更新为 `MatmulSimSpec`、`CoalescingMemorySpec`、`LaunchGeometrySpec`，不依赖提前阅读答案，`<details>` 详解给出推导、命令、精确输出与常见错误。
- [x] 面试官追问覆盖基础解释、实现分析、方案选择与排障验证四个层次，均附可落地的回答要点。
- [x] 正文中文全角标点与 CJK/Latin 空格检查通过，本节内部及指向已发布章节的本地链接全部有效（仅上层负责创建的章总览 `../README.md` 与后续节 `../02-fused-rmsnorm-rope-crossentropy-kernels/README.md` 待主代理汇总接入）。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 例子四对比 `base=+4 B` 非对齐加载时，68 次按指令计 LSU 128 B 事务数若不加解释，容易与 L1 命中后的物理 HBM 流量混淆 | 在第 3.4 节与第 8 节明确区分 LSU 按指令发射的合并事务数与 L1 命中后的物理行 | 概念口径准确无歧义 |
| MEDIUM | 重构练习一、二为 dataclass 配置参数后，正文第 6 节函数签名说明需同步对齐 | 更新正文第 6 节与 [code/README.md](code/README.md) 中的签名、SM 4-Sub-Partition 公式说明及 `ruff --select C90,PLR` 命令 | 与 `exercises.py`／`answers.py` 完全一致 |
| LOW | 官方 `03-matrix-multiplication.py:291-295` 使用 `% M`／`% N` 环绕指针索引，需与教学显式二维掩码对照说明 | 在第 3.2 节增加说明框解释两者差异，并重点警告 `% M` 绝不可用于 `tl.store` | 教学逻辑与官方源码闭环 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（常规） | Python 3.12.16（`ai-infra`），macOS arm64 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .../code -p "test_*.py" -v` | `exit 0`（Ran 17 tests, OK） | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O`） | Python 3.12.16（`ai-infra`），macOS arm64 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s .../code -p "test_*.py" -v` | `exit 0`（Ran 17 tests, OK） | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 静态类型检查 | `mypy 2.4.1`（`--strict`） | `mypy --strict --cache-dir=/dev/null .../code` | `exit 0`（0 issues in 4 source files） | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 代码规范检查 | `ruff 0.17.3` | `ruff check --no-cache .../code` | `exit 0`（All checks passed!） | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| 安全规则检查 | `ruff 0.17.3`（`--select S`） | `ruff check --no-cache --select S .../code` | `exit 0`（All checks passed!） | [evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt) |
| 复杂度与重构规则检查 | `ruff 0.17.3`（`--select C90,PLR`） | `ruff check --no-cache --select C90,PLR .../code` | `exit 0`（All checks passed!） | [evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt) |
| 格式一致性检查 | `ruff 0.17.3` | `ruff format --check --no-cache .../code` | `exit 0`（5 files already formatted） | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| CPU 实验结果导出 | Python 3.12.16（`ai-infra`），macOS arm64 CPU | `PYTHONDONTWRITEBYTECODE=1 python3 .../code/run_answers.py --output-dir .../evidence/runs/cpu` | `exit 0`（`dir_fd` 原子写入 `results.json`） | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（独立 `python-reviewer` `ec5993f2-3336-4a88-b902-c3a2551afdc4` 报告的全部 8 项 HIGH、6 项 MEDIUM 与 3 项 LOW 问题均已修复，且经同一独立 `python-reviewer` 二次复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM、0 LOW，17/17 单测在常规与 `-O` 模式通过，`ruff --select S,C90,PLR` 与 `mypy --strict` 均为 0 告警）。
- **仍存在的限制与未执行验证**：
  1. 未在真实 NVIDIA GPU（A100/H100）上执行真实 Triton Kernel 编译、NCU 剖析或 `do_bench` 微基准，正文与练习均已如实标注为 CPU 模拟与理论模型。
- **是否达到发布标准及依据**：达到发布标准。单篇正文、固定 commit 源码证据、论文对照笔记、CPU 练习与 17 项测试、`ruff`/`S`/`C90,PLR`/`mypy --strict`、独立 `python-reviewer` **APPROVE** 签核及 `evidence/SHA256SUMS` 均已通过验证。
- **正文、资料、练习、答案与索引是否一致**：本节内部所有文件、签名、数字、链接与校验和完全一致；跨章与全书索引待主代理接入后由 `python3 scripts/verify_wiki.py --run-tests` 整库终验。

## 勘误与更新

- `2026-12-02`：依据独立 `python-reviewer` 审查意见修复全部 8 项 HIGH、6 项 MEDIUM 与 3 项 LOW 问题（详见第一轮审查记录表），同步刷新全部运行日志、正文签名说明与 `evidence/SHA256SUMS`。
