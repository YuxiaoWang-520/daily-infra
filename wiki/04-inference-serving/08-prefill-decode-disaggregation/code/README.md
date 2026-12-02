# 第 04.08 节代码练习说明

本目录包含 `04.08`（Prefill 与 Decode 分离部署与 KV 传输瓶颈）的两道 CPU 可执行代码练习、参考实现、单元测试与结果导出脚本，仅依赖 Python 标准库（`math`、`dataclasses`、`json`、`unittest`），无需 GPU 或第三方依赖。

## 文件清单

- [exercises.py](exercises.py)：练习数据结构定义与待实现函数骨架。
- [answers.py](answers.py)：两道练习的完整参考实现与标准化实验套件。
- [test_answers.py](test_answers.py)：16 项单元测试，覆盖公式复算、多轨并行带宽、临界带宽、`L=1` 暴露边界、小 Prompt 退化、异构与静态配比失配、极小 KV 槽位归一化、KV 租约续期、死块泄漏、僵尸心跳拦截、读中过期与 CLI 防覆盖保护。
- [run_answers.py](run_answers.py)：命令行脚本，向指定目录输出 `results.json`（使用 `x` 模式防覆盖）。
- [.ruff.toml](.ruff.toml)：本节 Python 代码静态检查与 import 排序规则。

## 练习概览

1. **练习一（KV 传输与逐层流水重叠模型）**：在 `exercises.py` 中实现 `kv_bytes_per_token` 与 `analyze_kv_transfer_overlap`，精确计算不同模型（MHA／GQA、BF16／FP8）、Prompt 长度与链路带宽下的整请求串行传输与逐层流水传输 TTFT，并给出精确临界有效带宽 $B^*$ 及小 Prompt 下逐层同步开销反超的判定。
2. **练习二（P:D 集群配比规划与 KV Block 租约状态机仿真）**：在 `exercises.py` 中实现 `plan_pd_pool`（在总 GPU 预算下枚举合法整数 `(N_P, N_D)`，结合 ITL 带宽上限与 Little's Law KV 容量上限，对比混布基线 Goodput）与 `simulate_kv_leases`（模拟 P 侧固定长／短超时与 D 侧心跳续期租约、Router 滞留、D 节点宕机死块积压以及过期读防护）。

## 运行命令

在仓库根目录执行（使用仓库既有 Python 环境）：

```bash
# 1. 运行单元测试（普通模式与 -O 断言关闭模式）
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/04-inference-serving/08-prefill-decode-disaggregation/code \
  -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O \
  -m unittest discover -s wiki/04-inference-serving/08-prefill-decode-disaggregation/code \
  -p "test_*.py" -v

# 2. 静态、格式与严格类型检查
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache \
  wiki/04-inference-serving/08-prefill-decode-disaggregation/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check \
  wiki/04-inference-serving/08-prefill-decode-disaggregation/code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null \
  wiki/04-inference-serving/08-prefill-decode-disaggregation/code

# 3. 导出全新 CPU 仿真结果到新目录
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/04-inference-serving/08-prefill-decode-disaggregation/code/run_answers.py \
  --output-dir /tmp/pd-disagg-run
```

## 验证边界

本目录结果属于**第一性原理解析模型与离散事件仿真**，用于在 CPU 上定量复现 KV 传输临界带宽、P:D 配比漂移与租约失效机制；不能直接替代真实 RDMA NIC（IB／RoCE）、GPUDirect RDMA、多机多卡 NIXL／Mooncake 线上压测的端到端延迟与 Goodput 数据。
