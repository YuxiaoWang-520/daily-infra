# 参考资料与证据

主题：自定义 Kernel 数值等价验收、Autotune 调参与 Nsight Compute（Roofline／SOL／Warp Stall）瓶颈定位（第 `11.04` 节）。检索与核验时间：`2026-12-02T17:23:52+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 经典 Roofline 模型以算术强度 $I = \text{FLOPs}/\text{Bytes}$、峰值算力与内存带宽界定可达上界；在 NCU 实测中需结合分层屋顶线与 Stall 指标识别低 SOL 延迟／结构冲突区 | Williams, Waterman & Patterson (2009), *Roofline*, CACM 52(4):65–76, DOI `10.1145/1498765.1498785` | [evidence/paper-notes.md](evidence/paper-notes.md) | 原始论文聚焦多核 CPU 屋顶线与优化 ceilings；GPU 场景的 Warp Stall 与波量化扩展需结合 NCU 官方指南 |
| S2 | 长度为 $K$ 的内积浮点误差界满足 $\|\hat{s} - x^\top y\| \le \gamma_K \|x\|^\top \|y\|$（$\gamma_K = \frac{Ku}{1-Ku}$）；BF16（$u=2^{-8}$）在 $K \ge 256$ 时 $Ku \ge 1$ 发散，工程上必须采用 FP32 累加器并按 $K$ 与输入幅值评估误差 | Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), §3.1 Lemma 3.1 / Theorem 3.1；补充概率界 Higham & Mary (2019), DOI `10.1137/18M1226312` | [evidence/paper-notes.md](evidence/paper-notes.md)、[code/answers.py](code/answers.py) | 确定性 $\gamma_K$ 为最坏情况上界；独立零均值随机输入典型误差按 $\sqrt{K}u$ 增长，但全正归约或离群值场景存在系统偏置 |
| S3 | PyTorch `assert_close` 采用不对称公式 $\|a-b\| \le \text{atol} + \text{rtol}\cdot\|b\|$，默认 `(rtol, atol)` 为 FP64 `(1e-7, 1e-7)`、FP32 `(1.3e-6, 1e-5)`、FP16 `(1e-3, 1e-5)`、BF16 `(1.6e-2, 1e-5)`；单传 `rtol` 或 `atol` 抛 `ValueError`；1 字节 FP8 强制 `(0.0, 0.0)` 比特级比对，非零容差直接报错；默认 `equal_nan=False` | `pytorch/pytorch` commit `66485cb7817fe710036e9d4be40ec567e62c3acb`：`torch/testing/_comparison.py#L93-L173,L301-L381,L901-L950,L1115-L1145,L1415-L1545` | `evidence/upstream/pytorch/_comparison.py-*.txt` | 核验自 `origin/main`（`2.17.0a0`）开发快照；历史旧版 PyTorch 对 FP8 的具体报错文案可能略有差异 |
| S4 | Triton `assert_close` 默认 `atol=1e-2, rtol=0.0`，且 `size > 1` 时传 `equal_nan=True` 给 `np.testing.assert_allclose`，容易在未设防时静默放过共同 `NaN` | `triton-lang/triton` commit `34bdf98639681467f02cc723f771cc6c7c3c37eb`：`python/triton/testing.py#L438-L487` | [evidence/upstream/triton/testing.py-assert-close.txt](evidence/upstream/triton/testing.py-assert-close.txt) | 仅描述 Triton `3.9.0` 开发主干中 `triton.testing.assert_close` 的默认行为 |
| S5 | Triton `Autotuner` 校验 `key`/`reset_to_zero`/`restore_value` 必为合法参数名，通过默认 `_pre_hook`/`_post_hook` 保护原子加与原地张量，支持 `early_config_prune` + `perf_model` `top_k`（保底 $\ge 1$），以 `quantiles=(0.5, 0.2, 0.8)` 选优并支持 `cache_results` 写盘 `.autotune.json` | `triton-lang/triton` commit `34bdf98639681467f02cc723f771cc6c7c3c37eb`：`python/triton/runtime/autotuner.py#L19-L106,L142-L340,L343-L422` | `evidence/upstream/triton/autotuner.py-*.txt` | 含 `config.pre_hook` 的配置因不可序列化会跳过磁盘缓存；`warmup`/`rep`/`use_cuda_graph` 旧参数已弃用 |
| S6 | Triton `do_bench`（默认 `warmup=25, rep=100`）每次计时前通过 NVIDIA 后端 `get_empty_cache_for_benchmark()` 分配的 `256 MB` 缓冲执行 `cache.zero_()` 冲刷 L2；`do_bench_cudagraph` 明确跳过 L2 冲刷；`do_bench_cudagraph_proton` 在 CUDA Graph 内冲刷 L2 并用 Proton Scope 剔除冲刷时间 | `triton-lang/triton` commit `34bdf98639681467f02cc723f771cc6c7c3c37eb`：`python/triton/testing.py#L160-L208,L210-L285,L288-L359`、`third_party/nvidia/backend/driver.py#L424-L439` | [evidence/upstream/triton/testing.py-do-bench.txt](evidence/upstream/triton/testing.py-do-bench.txt)、[evidence/upstream/triton/testing.py-do-bench-cudagraph.txt](evidence/upstream/triton/testing.py-do-bench-cudagraph.txt)、[evidence/upstream/triton/driver.py-l2-cache-flush.txt](evidence/upstream/triton/driver.py-l2-cache-flush.txt) | `256 MB` 为 NVIDIA 后端固定设置；`do_bench_cudagraph_proton` 仅支持 NVIDIA GPU |
| S7 | TorchInductor `CachingAutotuner` 支持编译期缓存短路、对生成核按寄存器溢出阈值（CUDA `16` / HIP `32`）剪枝（对自定义核放行）、即时卸载落后静态启动器、Fast Path 跳过前导开销（`~2 us`），以及确定性模式下禁用 Reduction 坐标下降调优 | `pytorch/pytorch` commit `66485cb7817fe710036e9d4be40ec567e62c3acb`：`torch/_inductor/runtime/triton_heuristics.py#L485-L545,L1709-L1820,L2055-L2199,L2597-L2703,L2762-L2800,L4202-L4225,L5288-L5325` | `evidence/upstream/pytorch/triton_heuristics.py-*.txt` | 核验自 `origin/main`（`2.17.0a0`）；寄存器溢出阈值可通过 `inductor_meta["spill_threshold"]` 覆盖 |
| S8 | Nsight Compute 的 SOL（`sm__throughput`、`gpu__compute_memory_throughput`、`gpu__dram_throughput`）、Occupancy（`sm__warps_active`）、Warp Stall（`long_scoreboard`/`short_scoreboard`/`math_pipe_throttle`/`mio_throttle`/`barrier`/`wait`/`not_selected`）及 L1TEX 合并（`sectors/request`）与 SMEM Bank Conflict 指标定义与判据 | NVIDIA Nsight Compute Official *Kernel Profiling Guide* & *Nsight Compute CLI*（`2026-12-02` 访问核验） | [evidence/paper-notes.md](evidence/paper-notes.md) | 指标名称对应现代 NVIDIA GPU 架构（Volta/Ampere/Hopper 及以上 PerfWorks 命名体系） |
| S9 | 黄金三元组在 5 类对抗用例上 100% 放行正确 Split-K 核并 100% 拦截 4 类典型 Bug（缺尾掩码、错 stride、BF16 累加吞噬、吞 `NaN`），同时解决 BF16 中点 `1 ULP` 假失败 | 本节 CPU 数值验收实验 `code/answers.py::run_exercise1_suite` | [code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) | 纯 Python 标准库 CPU 复现实验，用于验证数学机制与验收门禁，非 GPU 端到端编译执行 |
| S10 | NCU 六大瓶颈决策树准确区分健康带宽受限与非合并访存（`12.5%` 合并效率）；Autotune 早剪枝将 `10` 候选压至 `3` 候选（减 `70%`）；H100 `40 MB` 张量省略 L2 冲刷导致 `2.34×` 表观带宽虚高 | 本节 CPU 诊断与建模实验 `code/answers.py::run_exercise2_suite` | [code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) | 理论估算与 CPU 解析建模，真实 GPU 延迟与带宽须以 `ncu` / `do_bench` 现场实测为准 |

---

## 源码记录

### 1. Triton（`triton-lang/triton`）

- **官方仓库与远端 URL**：`https://github.com/triton-lang/triton.git`
- **核验时间及 UTC offset**：`2026-12-02T17:23:52+08:00`
- **本次只读核验命令与结果记录**：
  - `git -C .cache/upstream/triton log -1 --format=fuller 34bdf98639681467f02cc723f771cc6c7c3c37eb`（确认 `origin/main`，CommitDate `2026-12-01 21:56:09 -0500`）
  - `git -C .cache/upstream/triton show 34bdf98639681467f02cc723f771cc6c7c3c37eb:python/triton/__init__.py` → `__version__ = '3.9.0'`
  - 使用 `git -C .cache/upstream/triton show 34bdf98639681467f02cc723f771cc6c7c3c37eb:<path>` 只读摘录核心文件，未改动上游缓存
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`34bdf98639681467f02cc723f771cc6c7c3c37eb`
- **稳定版本／tag 与默认分支的关系**：缓存为 shallow blobless clone，主干版本标为 `3.9.0`；正文已标注为 `origin/main` 开发快照，区别于历史稳定发行版
- **相关文件、函数与实际执行路径**：
  - `python/triton/runtime/autotuner.py`：`Autotuner.__init__` / `_bench` / `check_disk_cache` / `run` / `prune_configs` / `Config`
  - `python/triton/testing.py`：`do_bench` / `do_bench_cudagraph` / `do_bench_cudagraph_proton` / `assert_close`
  - `third_party/nvidia/backend/driver.py`：`CudaDriver.get_benchmarker` / `get_empty_cache_for_benchmark` / `clear_cache`
- **固定 commit 的源码永久链接**：
  - [autotuner.py](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/runtime/autotuner.py)
  - [testing.py](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/testing.py)
  - [driver.py](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/driver.py)
- **本地归档片段、来源标注与许可证**：
  - 元数据：[evidence/upstream/triton/SOURCE_METADATA.json](evidence/upstream/triton/SOURCE_METADATA.json)
  - 许可证（MIT）：[evidence/upstream/triton/LICENSE.txt](evidence/upstream/triton/LICENSE.txt)
  - 8 份带永久链接与行号头部的摘录保存在 `evidence/upstream/triton/*.txt`。

### 2. PyTorch（`pytorch/pytorch`）

- **官方仓库与远端 URL**：`https://github.com/pytorch/pytorch.git`
- **核验时间及 UTC offset**：`2026-12-02T17:23:52+08:00`
- **本次只读核验命令与结果记录**：
  - `git -C .cache/upstream/pytorch log -1 --format=fuller 66485cb7817fe710036e9d4be40ec567e62c3acb`（确认 `origin/main`，CommitDate `2026-12-02 07:14:56 +0000`）
  - `git -C .cache/upstream/pytorch show 66485cb7817fe710036e9d4be40ec567e62c3acb:version.txt` → `2.17.0a0`
  - 使用 `git -C .cache/upstream/pytorch show 66485cb7817fe710036e9d4be40ec567e62c3acb:<path>` 只读摘录核心文件，未改动上游缓存
- **核验的默认分支**：`origin/main`
- **完整 commit SHA**：`66485cb7817fe710036e9d4be40ec567e62c3acb`
- **稳定版本／tag 与默认分支的关系**：缓存为 shallow blobless clone，开发版本号 `2.17.0a0`（tag `trunk/66485cb7817fe710036e9d4be40ec567e62c3acb`）；正文已明确标明来自主干快照
- **相关文件、函数与实际执行路径**：
  - `torch/testing/_comparison.py`：`_DTYPE_PRECISIONS` / `default_tolerances` / `get_tolerances` / `make_tensor_mismatch_msg` / `TensorLikePair._compare_values` / `_compare_regular_values_close` / `assert_close`
  - `torch/_inductor/runtime/triton_heuristics.py`：`check_autotune_cache` / `CachingAutotuner.bench` / `benchmark_all_configs` / `autotune_to_one_config` / `_should_coordesc_tune` / `coordinate_descent_tuning` / `unique_configs` / `_config_helper`
- **固定 commit 的源码永久链接**：
  - [_comparison.py](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/testing/_comparison.py)
  - [triton_heuristics.py](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/_inductor/runtime/triton_heuristics.py)
- **本地归档片段、来源标注与许可证**：
  - 元数据：[evidence/upstream/pytorch/SOURCE_METADATA.json](evidence/upstream/pytorch/SOURCE_METADATA.json)
  - 许可证（BSD-3-Clause）：[evidence/upstream/pytorch/LICENSE.txt](evidence/upstream/pytorch/LICENSE.txt)
  - 10 份带永久链接与行号头部的摘录保存在 `evidence/upstream/pytorch/*.txt`。

---

## 论文记录与阅读笔记

详细符号定义、推导、数值表与工程差异归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。因版权与仓库体积约束不保存原始 PDF／电子书，均保留可定位 DOI 与官方链接。

1. **Roofline: An Insightful Visual Performance Model for Multicore Architectures**
   - 作者与发布日期：Samuel Williams, Andrew Waterman, David Patterson（2009 年 4 月，*Communications of the ACM* 52(4):65–76）
   - 标识与链接：DOI `10.1145/1498765.1498785` · `https://doi.org/10.1145/1498765.1498785`
   - 访问日期：`2026-12-02`
   - 核对内容：算术强度、带宽斜坡、峰值算力屋顶与优化阶梯 ceilings
2. **Accuracy and Stability of Numerical Algorithms（Second Edition）**
   - 作者与发布日期：Nicholas J. Higham（2002 年，SIAM，ISBN `978-0-89871-521-7`）
   - 标识与链接：DOI `10.1137/1.9780898718027` · `https://epubs.siam.org/doi/book/10.1137/1.9780898718027`
   - 访问日期：`2026-12-02`
   - 核对章节：Chapter 3, Section 3.1（Inner Products, Lemma 3.1 与 Theorem 3.1：$\gamma_K = \frac{Ku}{1-Ku}$）
   - 补充概率界参考：Nicholas J. Higham & Theo Mary (2019), *A New Approach to Probabilistic Rounding Error Analysis*, SIAM J. Sci. Comput. 41(5):A2815–A2835, DOI `10.1137/18M1226312`

## 官方文档与其他资料

- **NVIDIA Nsight Compute Documentation — Kernel Profiling Guide & CLI**（URL：`https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html`、`https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html`，访问日期：`2026-12-02`）：核对 SOL、Occupancy、Warp State Statistics（`stall_long_scoreboard` / `stall_short_scoreboard` / `stall_math_pipe_throttle` / `stall_mio_throttle` / `stall_barrier` / `stall_wait` / `stall_not_selected`）、Memory Workload Analysis（`sectors/request` 与 SMEM Bank Conflict）以及 `--cache-control all` 缓存重放语义；阅读笔记归档在 [evidence/paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- **图源**：[figures/kernel-verify-autotune-ncu-loop.mmd](figures/kernel-verify-autotune-ncu-loop.mmd)
- **练习与参考代码**：[code/README.md](code/README.md)、[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/run_answers.py](code/run_answers.py)、[code/test_answers.py](code/test_answers.py)、[code/.ruff.toml](code/.ruff.toml)
- **CPU 实测与工具验证原始记录**：
  - 实验输出 JSON：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - CLI 运行记录：[evidence/runs/cli.txt](evidence/runs/cli.txt)
  - 单元测试（常规与 `-O` 优化模式）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 代码规范、安全规则、复杂度与严格类型检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)、[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)（覆盖本节全部归档文件，不含任何缓存目录）
