# `04.12` 代码练习说明

本目录提供纯 Python 标准库可运行的 CPU 教学仿真与验收测试（Python `>= 3.9` 即可执行，无需 GPU 或第三方包）：

- `exercises.py`：练习一与练习二的起始脚手架（数据结构与待实现函数接口）。
- `answers.py`：完整参考实现，包含：
  - 练习一：`compute_kv_bytes_per_token`（精确对齐 `bf16` / `fp8` / `fp8_per_token_head` / `nvfp4` 物理页字节账本）、`evaluate_dual_boundary_step` & `find_optimal_spec_config`（权重与 KV 双项 Roofline 建模，复现短上下文 W4A16 + 胖树退化与长上下文 MagicDec 稀疏草稿 KV 收益）、`simulate_adaptive_ema_controller`（复现 SGLang `AdaptiveStepSlot` EMA 滞回与零步探测）。
  - 练习二：`quantize_nvfp4_block16`（复现 SGLang `draft_lm_head_nvfp4` block=16 FP8 E4M3 缩放与半字节打包压缩）、`optimize_vllm_adaptive_draft_budget`（复现 vLLM `AdaptiveVerificationManager` `dense_ms + kv_ms * num_kv_tokens` 成本模型与存活概率预算分配）、`simulate_quantized_draft_acceptance`（验证草稿量化保无损 vs 目标 `lm_head` 量化有偏的分布差异）。
- `run_answers.py`：运行端到端 CPU 实验并导出 `results.json`。
- `test_answers.py`：`unittest` 自动化测试套件。

## 运行命令

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/code/run_answers.py --output-dir wiki/04-inference-serving/12-quantized-kv-and-speculative-coscheduling/evidence/runs/cpu
```
