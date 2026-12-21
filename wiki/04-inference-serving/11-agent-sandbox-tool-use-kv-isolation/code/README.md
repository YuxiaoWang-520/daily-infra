# `04.11` 代码练习说明

本目录提供纯 Python 标准库可运行的 CPU 教学仿真与验收测试（无需额外第三方包，Python `>= 3.9` 即可执行）：

- `exercises.py`：练习一与练习二的起始脚手架（定义数据结构、待实现接口与注释）。
- `answers.py`：完整参考实现，包含：
  - 练习一：`SandboxedPrefixCache`（基于 `cache_salt` 的链式块哈希隔离、同沙箱分支 `ref_cnt` 共享、PROMPTPEEK LPM 侧信道演示）、`simulate_compaction_vs_sentinel`（对比紧缩剪枝、IntentKV 保位置哨兵槽位 $s^\dagger$ 与精确注意力数值等价性）、`rolling_chunk_match`（滚动多项式哈希非前缀块探测 + Re-RoPE 位移量计算）。
  - 练习二：`compute_optimal_ttl` 与 `simulate_tool_pause_pool`（复现 Continuum Eq. 2 效用最优 TTL 求解与防死锁最晚到达 unpin 策略）、`cacheblend_pipeline_decision`（CacheBlend 算传隐藏拐点与最经济存储层选择）。
- `run_answers.py`：运行端到端数值验证脚本并导出 JSON 结果。
- `test_answers.py`：`unittest` 自动化测试套件，覆盖隔离边界、LPM 侧信道消融、哨兵掩码数值精度、Alias-aware 释放保护、TTL 死锁恢复及 CacheBlend 拐点。

## 运行命令

```bash
python3 -m unittest discover -s wiki/04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/code -p "test_*.py" -v
python3 wiki/04-inference-serving/11-agent-sandbox-tool-use-kv-isolation/code/run_answers.py
```
