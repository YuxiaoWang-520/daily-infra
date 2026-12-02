# 10.01 代码练习与运行说明

本目录包含第 10 章第 1 节《从 SFT／DPO 到在线 RL（PPO／GRPO），为什么系统架构会从单一训练循环变成多角色协同引擎？》的两道 CPU 可运行练习、参考答案、自动化单元测试与结果导出脚本。

## 文件清单

- [exercises.py](exercises.py)：起始模板与完整数据结构定义（`ModelSpec`、`ClusterSpec`、`WorkloadSpec`、`MemoryLedger`、`StepTimeBreakdown` 及 6 个待实现函数签名）。
- [answers.py](answers.py)：完整参考实现与两套验证套件（强类型 `TypedDict` 报告、完整有限值与二进制掩码校验、`torch.where` NaN 安全掩码、向量化 GRPO 分组归一化及 GQA KV 复制分片建模）：
  - **练习一**：纯 PyTorch CPU 实现 PPO 掩码 GAE 递推、PPO 裁剪代理损失（含非对称裁剪与可选 Dual-Clip）、GRPO 组内相对优势（支持整型奖励提升、总体标准差、`verl` 样本标准差及 Dr.GRPO 开关）、Schulman $k_1/k_2/k_3/k_3^+$ KL 估计量以及 DPO 离线成对损失，并用 `torch.autograd.grad` 验证裁剪区外梯度归零与 DPO 梯度符号。
  - **练习二**：面向 7B（8× H100 80 GiB）与 70B（64× / 32× H100 80 GiB）集群的第一性原理静态模型状态账本、$G$ 路 Rollout KV Cache 预算与 Roofline 单步时延分解分析器，对比 SFT、DPO、4 模型 PPO 与规则验证 GRPO（$G \in \{4, 8, 16\}$），以及 `old_log_prob` 重算 vs `bypass_mode` 消融。
- [test_answers.py](test_answers.py)：14 项单元测试，覆盖 `exercises.py` 与 `answers.py` 的 `inspect.signature` 签名一致性锁、整型 GRPO 奖励、Dr.GRPO、全常数组零标准差防崩溃、裁剪区外梯度严格归零、非对称裁剪与掩码 PAD `NaN` 隔离、$k_2/k_3/k_3^+$ 与非法估计量、GAE $\gamma<1$ 与中间位掩码、DPO 多样本准确率、70B 显存比例、GQA `tp > num_kv_heads` 复制、Rollout 占比主导性，以及 CLI `..` 路径穿越／祖先软链接／悬空软链接／覆盖防护校验。
- [run_answers.py](run_answers.py)：运行两套实验并在内存中完成 JSON 序列化后，通过同目录临时文件 `O_CREAT | O_EXCL | O_NOFOLLOW` + `os.fsync` + `os.link` 崩溃原子且无覆盖地写出 `results.json`，同时拒绝 `..` 穿越与用户可控祖先软链接。
- [.ruff.toml](.ruff.toml)：本节本地 Ruff 规则配置（包含 `S` 安全规则集）。

## 运行与验收命令

在仓库根目录执行（使用具备 PyTorch 的环境，例如 `ai-infra`）：

```bash
PY=/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3
SEC=wiki/10-post-training-and-rl-infra/01-sft-dpo-ppo-grpo-system-architecture

# 1. 代码检查、安全规则检查与格式检查（禁用缓存目录污染）
ruff check --no-cache "$SEC/code"
ruff check --no-cache --select S "$SEC/code"
ruff format --check --no-cache "$SEC/code"

# 2. 严格类型检查
mypy --strict --cache-dir=/dev/null "$SEC/code"

# 3. 单元测试（普通模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest discover -s "$SEC/code" -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 "$PY" -O -m unittest discover -s "$SEC/code" -p "test_*.py" -v

# 4. 导出新运行目录的 JSON 实测结果（拒绝覆盖与软链接穿越）
PYTHONDONTWRITEBYTECODE=1 "$PY" "$SEC/code/run_answers.py" --output-dir /tmp/sec10_01_run
```

> **口径提示**：练习一为 PyTorch CPU 精确数值与自动求导验证；练习二为第一性原理显存账本与 Roofline 分析模型，用于揭示角色数量、$G$ 路并发与自回归访存瓶颈的结构性规律，不等同于特定集群的硬件实测 trace。
