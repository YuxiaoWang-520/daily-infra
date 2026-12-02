# 代码练习说明（Section 04.09：投机解码与无损校验）

本目录提供可在普通 CPU 环境下仅依赖 Python 标准库运行的练习起始模板、完整参考实现、单元测试与结果导出脚本。

## 文件结构

- [exercises.py](exercises.py)：两道练习的数据结构定义与待实现函数接口。
- [answers.py](answers.py)：完整参考实现，包含解析验证、Monte-Carlo 模拟、多步 KV 回滚验证、Theorem 3.8 最优 $\gamma^*$ 求解以及 Roofline 批量拐点与动态调度表生成器。
- [test_answers.py](test_answers.py)：覆盖分布无损性、错误重采样反例、one-hot 贪心草稿无损性、奖励 token 与 KV 槽位回滚不变量、Theorem 3.8 边界与 Roofline 拐点的 `unittest` 套件。
- [run_answers.py](run_answers.py)：导出两道练习的全部实验数据到 JSON（默认无 GPU 依赖，确定性随机种子）。
- [.ruff.toml](.ruff.toml)：静态检查与导入排序规则。

## 运行与验收命令

在当前小节目录（`wiki/04-inference-serving/09-speculative-decoding-verification`）执行：

```bash
# 1. 运行单元测试（普通模式与 -O 剥离 assert 模式）
python3 -m unittest discover -s code -p 'test_*.py' -v
python3 -O -m unittest discover -s code -p 'test_*.py' -v

# 2. 导出 CPU 实验结果
python3 code/run_answers.py --output-dir evidence/runs/cpu

# 3. 静态、格式与严格类型检查
ruff check --no-cache --config code/.ruff.toml code
ruff format --no-cache --check code
mypy --strict --cache-dir=/dev/null code
```

## 关键验收指标

1. **练习一（修正拒绝采样与 KV 回滚）**：
   - 3-token 例子 $q = [0.6, 0.3, 0.1]$、$p = [0.4, 0.4, 0.2]$ 下，修正残差重采样解析边际误差 `max_abs_error < 1e-12`；直接从 $p$ 重采样的错误基线必然输出 `[0.48, 0.38, 0.14]`（`max_abs_error = 0.08`）。
   - one-hot 贪心草稿（对应 vLLM 默认 `draft_sample_method="greedy"`）在温度 $T > 0$ 下同样保持解析无损（`max_abs_error < 1e-12`）。
   - 多步校验每次严格满足 `rolled_back_kv_slots == num_rejected_drafts` 与 `kv_len_after == prefix_kv_len + 1 + num_accepted_drafts`。
2. **练习二（加速比与批量 Roofline 拐点）**：
   - 在参考合成规格（14B BF16，有效算力 512 TFLOP/s，有效带宽 2560 GB/s，权重算术强度拐点 $M^* = 200$ tokens）下，$\alpha = 0.75, \gamma = 4, c = 0.05$ 在 $B \le 40$ 达到理想加速比 $2.542\times$，在 $B = 115$ 首次跌破 $1.0\times$（反转减速），大批量计算受限区永远受限于 $E[\text{tokens}] / (\gamma + 1) \approx 0.610\times < 1$。
   - 动态调度生成器输出兼容 vLLM `num_speculative_tokens_per_batch_size` 格式的连续非重叠区间，且 $K$ 随批量增大单调降至 0。
