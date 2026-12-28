# 06.06 代码练习：长上下文 CP、expandable_segments 与异步 Checkpoint 联合调优

本目录包含 `06.06` 两道代码练习的起始模板、完整参考答案、PyTorch CPU 实测探针与单元测试，均已在纯标准库（Python 3.9+）与 `PyTorch 2.15.0 CPU` 环境下验证。

## 文件清单

- `exercises.py`：两道练习的不可变数据类、输入契约与待实现函数骨架。
- `answers.py`：两道练习的完整参考实现（纯 Python 标准库，无第三方强制依赖）。
- `run_answers.py`：生成练习数字算例并运行 `PyTorch` CPU 实测探针（Ulysses KV 复制等价性、HeadTail 负载折叠与 `StateDictStager` 隔离/去重验证），安全导出 JSON 报告。
- `test_answers.py`：覆盖正反用例、边界校验、模拟无 `torch` 降级与 CLI 安全防护的完整单元测试。
- `.ruff.toml`：兼容 Python 3.9 的静态检查配置。

## 运行命令

在**本小节根目录**（即 `code/` 的上一级目录）下执行：

```bash
# 1. 运行全部单元测试（推荐 ai-infra Python 3.12 环境）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v

# 2. 在优化模式（-O）下复验所有校验逻辑
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v

# 3. 在无 PyTorch 的纯系统 Python 环境下复验纯模型与降级路径
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v

# 4. 运行数值验证与 PyTorch CPU 探针并导出结果
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```

## 验收条件

1. 练习一 `plan_usp_parallelism` 须正确拦截 Ulysses 头数不可整除与非合法 GQA KV 复制场景，准确给出单层 AllToAll / Ring K/V 双缓冲通信字节与 HeadTail 因果配对不均衡比。
2. 练习一 `ExpandableSegmentPool` 须严格按物理页边界（`20 MiB`）实现 `cuMemMap` / `cuMemUnmap` 与低地址优先回填，能定量算出被 1 MiB 跨页残留钉死的物理字节、多 stream VA 预留总额与单分配跨段 OOM 边界。
3. 练习二 `analyze_host_pinned_memory` 与 `simulate_joint_cp_ckpt_schedule` 须准确刻画 Pinned 内存幂次舍入 vs `pinned_max_round_threshold_mb` 的字节差异、`/dev/shm` 与 Host RAM 限额、以及 `gc_freq` / `maybe_wait_for_staging` / `maybe_wait_for_saving` 对端到端耗时、背压和设备/主机双峰的影响。
