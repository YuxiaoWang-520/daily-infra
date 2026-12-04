# 第 05.08 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需多机 IB/NVLink 集群或 GPU 即可在 PyTorch CPU 环境中复现 DeepEP 分层转发去重、前缀和对齐布局、双向流水线 DualPipe 8 阶段状态机以及算通重叠收益拐点。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现函数接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现，包含练习一与练习二的仿真与数值对照 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证去重流量、前缀和对齐、梯度等价、DualPipe 气泡与峰值激活界 |
| [run_answers.py](run_answers.py) | CLI 导出脚本，输出完整数值摘要并可写入 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 静态检查与导入排序规则 |

## 练习一：DeepEP 分层转发路由去重、对齐布局与对称 Dispatch/Combine

### 目标
1. 实现 `plan_hybrid_dispatch`：对比朴素按专家发送、Direct 卡级去重与 DeepEP Hybrid 节点级去重＋同轨 NVLink 转发的跨机 IB 与机内 NVLink token／字节流量（含 BF16 与 FP8 缩放因子）。
2. 实现 `compute_aligned_expert_layout`：计算对齐后每卡专家起始槽位与 `EPHandle.psum_num_recv_tokens_per_expert` 前缀和不变量。
3. 实现 `simulate_hybrid_dispatch_and_combine` 与 `estimate_deep_ep_comm_sms`：完成含零填充对齐的 Dispatch → 专家 MLP → 对称 Combine 前反向计算并与独立无分片参考对比，同时复现 `EPBuffer.get_theoretical_num_sms` 的解析 SM 预算。

### 验收条件
- 2 节点 × 2 卡手算例中，命中 Node 1 四个专家的 token 在朴素发送下耗 `4` 份 IB 流量、Direct 下耗 `2` 份，而 Hybrid 仅耗 `1` 份 IB ＋ `1` 份 NVLink 转发。
- `psum_per_expert` 满足 `psum[i] - align(psum[i - 1], expert_alignment) == unaligned[i]`。
- 两跳混合 Dispatch／Combine 的输出与输入／门控权重梯度与独立 dense 参考误差在 `1e-12` 以内（`float64`）。

## 练习二：DualPipe 双向流水线调度与算通重叠拐点模型

### 目标
1. 实现 `build_dualpipe_schedule` 与 `simulate_dualpipe_timeline`：按 `dualpipe/dualpipe.py` 复现 8 阶段双向调度与 `WeightGradStore` FIFO 延迟权重梯度，做跨 rank 依赖与死锁校验，核对激活峰值与理论气泡公式。
2. 实现 `model_ep_overlap_step`：给定计算／通信时长与通信 SM 配比、竞争系数 `contention_alpha`，对比串行、2-microbatch 乒乓与 DualPipe `F&B` 重叠的加速比及拐点。

### 验收条件
- 当 `F = 1, B = 2, W = 1, F&B = 3` 时，`PP = 4/8`、不同 `num_chunks` 下实测 `rank 0` 气泡精确等于 $(\frac{PP}{2}-1)(F\&B + B - 3W)$，且每卡峰值激活槽位严格不超过 $PP + 1$。
- 当通信占比较低且过量抽走计算 SM（如 `comm_sms=64`、`contention_alpha=0.25`）时，算通重叠因计算降速出现负收益（`speedup < 1.0`）。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports \
  wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/code/run_answers.py \
  --output-dir wiki/05-distributed-parallelism/08-moe-ep-overlap-deepep-dualpipe/evidence/runs/cpu
```
