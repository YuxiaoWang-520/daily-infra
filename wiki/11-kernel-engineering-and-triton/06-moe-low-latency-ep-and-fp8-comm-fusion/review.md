# 审查记录

主题：MoE 专家并行与量化通信融合进阶：低延迟 Dispatch／Combine 与 FP8 块级缩放协同调优

文章状态：`published`（正文、两道 CPU 代码练习、独立 `python-reviewer` 两轮代码审查与修复复验、两轮技术与教学自审均已完成）。审查时间：`2026-12-25T11:10:00+08:00` 至 `2026-12-25T11:16:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：正文技术事实、DeepEP 上游 `main`／`v1.2.1` 源码定位、`DeepSeek-V3` 论文核对及本机 CPU 探针由主代理自审（非独立第三方审查）；`code/` 目录全部 5 份文件（`exercises.py`、`answers.py`、`run_answers.py`、`test_answers.py`、`.ruff.toml`）另由独立只读 `python-reviewer` 子代理完成两轮复核并最终给出 **`APPROVE`**。

教学审查执行者与方式：主代理自审（非独立第三方审查）。

## 第一轮：技术事实与证据

- [x] 主问题对应生产环境下低延迟 Decode MoE 的 Kernel 边界、CPU 代理／零包死锁、`1 × 128` 缩放因子转置与 Combine 累加静默精度退化问题。
- [x] 已实际更新并固定 `deepseek-ai/DeepEP` `origin/main` @ `009ee50ae7f076c2e73a15318a4429a442971c5f`（V2.6，`Split signal and data NCCL windows (#863)`）与 `v1.2.1` @ `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`（V1 末代稳定 tag），归档 `17` 份源码摘录、`LICENSE.txt` 与 `SOURCE_METADATA.json`。
- [x] 源码入口、函数签名、对齐常量与 PTX／NCCL GIN／IBGDA 生效条件逐行核对并附固定 commit 永久链接。
- [x] 已核对 `DeepSeek-V3 Technical Report`（`arXiv:2412.19437v2`）`§3.3.1–§3.5.1`（`1 × 128`／`128 × 128` FP8、`round_scale`、`EP320` Decoding 与 20 SM 配额），并在正文与 `paper-notes.md` 标明论文、`v1.2.1` 与 `V2.6` 演进差异。
- [x] `H = 256` `UE8M0` 指数 `0x78`/`0x7F`（`0x7f78`）、`H = 7168, topk = 8` `TokenLayout`（`14,464 B` vs `7,552 B` vs `7,360 B`、`+32 B` `mbarrier`）、无同步 `9,216` 扩展行与 `EP64` `16 SM / 65 QP` 全部复算一致。
- [x] 两道代码练习均含起始模板、参考实现、6 组全覆盖单元测试与 CLI 导出脚本，`ai-infra`（Python 3.12.16 + PyTorch 2.15.0 CPU）下 `unittest`、`-O`、`ruff`、`mypy --strict` 及系统 `/usr/bin/python3`（Python 3.9.6）下 `unittest` 全部退出 `0`。
- [x] 理论带宽延时模型、本机 `PyTorch 2.15.0 CPU` 实测（`torch.float8_e4m3fn`、`UE8M0` 移位、`empty_strided`）与未执行的真实 Hopper/Blackwell GPU 微基准已明确区分标注。
- [x] 参考资料、源码摘录、论文笔记、图源、运行日志与 `evidence/SHA256SUMS` 均归档在本节目录内。

### 实际发现与修正（含独立 `python-reviewer` 两轮审查）

| 严重程度 | 来源与观察到的问题／证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 独立 `python-reviewer` #1：`answers.py:420-431` `estimate_ep_sms_and_qps` 仅在 `use_hybrid` 时比较 RDMA 与 NVLink 瓶颈，导致多节点 Direct 模式（`allow_hybrid_mode=False`）误判为 NVLink 瓶颈 | 改为只要 `rdma_traffic > 0.0` 即比较 `rdma_traffic / rdma_gbs` 与 `nvlink_traffic / nvlink_gbs` | 二轮复审确认解决，`test_analytical_sms_qps_and_wire_latencies` 新增 Direct 多机 RDMA 用例通过 |
| HIGH | 独立 `python-reviewer` #2：`run_answers.py` 预检先于 `mkdir` 存在 `nonexistent_dir/../symlink_dir` 绕过与 TOCTOU 竞态 | 改为 `_open_dir_nofollow_mkdir`（拒绝 `..`，逐级 `O_RDONLY \| O_DIRECTORY \| O_NOFOLLOW` 创建并打开 `dir_fd`）及 `O_EXCL \| O_NOFOLLOW` + `os.replace(..., src_dir_fd=dir_fd, dst_dir_fd=dir_fd)` | 二轮复审确认解决，`test_pytorch_probe_fallback_and_cli_security` 拦截两种攻击路径 |
| MEDIUM | 独立 `python-reviewer` #3：`answers.py` 缺少对 `NaN`/`Inf` 带宽或累加输入校验，且 `struct.pack("<f", ...)` 遇到超出 `float32` 范围的有限数会抛出未处理 `OverflowError` | 抽提 `_pack_f32_checked` 将溢出统一转为 `ValueError`，并补齐 `_validate_analytical_cfg`、`compare_combine_reduction_paths`、`compare_wire_latencies` 的 `math.isfinite` 检查 | `test_validation_guards_and_py39_type_hints` 全部通过 |
| MEDIUM | 独立 `python-reviewer` #4：`test_answers.py` 缺少 `torch=None` Mock 降级、Direct 多机、`fast_rdma_atomic=False`、`biases`、`LogFMT-10`、全零／饱和边界及多项负面 `ValueError` 测试 | 补齐全部正负测试用例及 `mock.patch.dict(sys.modules, {"torch": None})` 分支覆盖 | `ai-infra` 与 `/usr/bin/python3` 下 6 组全量单测（含 `-O`）均通过 |
| LOW | 独立 `python-reviewer` #5 & #6：`compare_wire_latencies` 存在冗余 `h_bytes` 三元分支、`_compute_group_scale` 位移冗余，且 `int \| None` 在 Python 3.9.6 `typing.get_type_hints` 会报 `TypeError` | 简化 `specs` 与 `exp_scale_inv + 127`，改用 `Optional[int]` 并在 `.ruff.toml` 设置 `target-version = "py39"` 与 `ignore = ["UP045"]` | 二轮复审实测 Python 3.9.6 `get_type_hints`、`ruff`、`mypy --strict` 全零告警并获 **`APPROVE`** |

## 第二轮：教学逻辑与表达

- [x] 上承 `05.08`（DeepEP 宏观分层转发与 DualPipe）、`08.04`（FP8 与块级缩放）及 `11.03`／`11.05`（TMA、`mbarrier` 与编译器自动调优），把视角下沉至低延迟 Kernel 边界、网络包布局与缩放布局协同。
- [x] 先通过 `H = 256` 可手算的 `1 × 128` 块级缩放与 `UE8M0` 例子建立直觉，再走通 `H = 7168, topk = 8` `TokenLayout` 字节表、无同步 `9,216` 扩展行与两幅对比图解，最后落到 `v1.2.1` vs `V2.6` 源码。
- [x] 含两幅原创 Mermaid 教学逻辑图（[token-layout-and-tma-sf.mmd](figures/token-layout-and-tma-sf.mmd) 与 [ll-ep-fp8-pipeline-v1-vs-v2.mmd](figures/ll-ep-fp8-pipeline-v1-vs-v2.mmd)），标记与正文完全一致。
- [x] 明确标注 `v1.2.1` vs `V2.6` 主干演进边界、CPU 解析延迟模型与无 GPU 实测边界。
- [x] 两道代码练习均自包含、不提前剧透答案，折叠详解提供运行命令、实测输出与常见错误。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证 4 个层次。
- [x] 全文链接与占位符检查无误。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 自审发现正文 `§5.1` 误同步缓冲膨胀对比写成“从实际约 1,000 行膨胀到 9,216 行”，未区分 `1,024` 去重接收上界与实际动态路由行数 | 改写为精准表述：去重接收预留 `1,024` 行，扩展后无论单卡实际来了多少 token 都须预分配到 `9,216` 行最坏容量 | 与 `ep.hpp:690-694` 及 `results.json` 一致 |
| LOW | 自审发现正文 `§6` 练习一运行命令写了 `PYTHONPATH=code`，与 `code/README.md` 及 `test_answers.py` 内置 `sys.path` 写法不一致 | 统一为 `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 与 `code/README.md` 及实际运行命令一致 |

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| 单元测试（`unittest`） | macOS arm64, Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 优化模式测试（`-O`） | 同上 | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 纯标准库兼容测试 | macOS arm64, `/usr/bin/python3`（3.9.6，无 `torch`） | `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`，`Ran 6 tests OK` | [evidence/runs/unittest-syspython.txt](evidence/runs/unittest-syspython.txt) |
| CLI 导出与 PyTorch CPU 探针 | Python 3.12.16 (`ai-infra`), PyTorch 2.15.0 | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`，`fp8_diff=1.362e-07`，`ue8m0_diff=0.000e+00` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |
| Ruff 代码与格式检查 | Ruff 0.17.3 (`ai-infra`) | `ruff check --no-cache --config code/.ruff.toml code` & `ruff format --no-cache --check code` | 退出码 `0`，`All checks passed!`、`5 files already formatted` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | Mypy 2.4.1 (`ai-infra`) | `mypy --no-incremental --cache-dir=/dev/null --strict --ignore-missing-imports code` | 退出码 `0`，`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 文件完整性与全库结构核验 | macOS `shasum -a 256` + `verify_wiki.py` | `shasum -a 256 ... > evidence/SHA256SUMS` & `python3 scripts/verify_wiki.py --run-tests` | 归档后全库核验通过 | [evidence/SHA256SUMS](evidence/SHA256SUMS) |

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：`0`（独立 `python-reviewer` 二轮复审给出 **`APPROVE`**，两轮技术与教学自审无遗留阻断项）。
- **仍存在的限制与未执行验证**：本机无 NVIDIA Hopper/Blackwell GPU 与 InfiniBand RDMA 集群，未在真卡上实测 DeepEP `V2.6` NCCL GIN / `v1.2.1` IBGDA 的端到端微秒延迟、PDL 重叠占比与 NCU 指标；跨机传输延迟与 SM/QP 配额为基于上游源码公式的解析估算。
- **是否达到发布标准及依据**：达到发布标准——具备 `DeepEP@009ee50a` 与 `DeepEP@v1.2.1` 固定版本源码摘录、`DeepSeek-V3` 论文笔记、两幅原创图源、真实 `PyTorch 2.15.0 CPU` FP8/UE8M0/TMA 步长实测、6 组全覆盖单元测试（含 `-O` 与 Python 3.9.6 无 `torch` 环境）、零 Ruff／Mypy 告警及完整实验输出记录。
- **正文、资料、练习、答案与索引是否一致**：一致（已归档至 `wiki/11-kernel-engineering-and-triton/06-moe-low-latency-ep-and-fp8-comm-fusion/` 并同步更新第 11 章总览、`11.05` 导航与 `SHA256SUMS`、总目录、`changelog.md`、`ROADMAP.md` 与本节 `SHA256SUMS`）。

## 勘误与更新

暂无。
