# 第 08.06 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需 GPU 即可在 PyTorch CPU 环境中复现分页 FP8 KV Cache 读写、缩放校准与非对称 INT4 行为，以及 KV 容量账本与 Prefix Cache 格式隔离校验。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现函数接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现，包含练习一与练习二的端到端对照实验 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证边界条件、数值排序、容量公式与 Prefix Cache 零别名隔离 |
| [run_answers.py](run_answers.py) | CLI 导出脚本，将完整 CPU 实测数值写入 `--output-dir` 下的 `results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 静态检查与导入排序规则 |

## 练习一：分页 FP8 KV Cache 读写与非对称 K/V 量化对比

### 目标
1. 实现 `reshape_and_cache_fp8`：按照 `slot_mapping`（跳过 `< 0` 的 padding 槽位，拒绝越界槽位与非正／非有限 `scale`）把高精度的 `key`、`value` 以 `clamp(x / scale, -448, 448)` 饱和转换并写入分页物理块 `[num_blocks, block_size, num_kv_heads, head_dim]`（`torch.float8_e4m3fn`），支持标量 `[1]` 与逐头 `[num_kv_heads]` 缩放因子，并返回截断比例。
2. 实现 `paged_attention_fp8_decode`：根据 `block_tables` 与 `seq_lens` 从非连续物理块中聚集读取 FP8 KV，乘以 `k_scale`／`v_scale` 反量化后完成 GQA 缩放点积注意力。
3. 实现 `asymmetric_int4_quant_dequant`：支持 `axis="per_channel"`（沿 token 轴按完整 `group_size` 冲刷，保留尾部未满组与 `residual_len` 为高精度）与 `axis="per_token"`（沿通道轴分组），并支持保护前 `sink_tokens` 个 Attention Sink token。

### 验收条件
- `slot_mapping` 中 `-1` 槽位不得覆盖物理块；非正、NaN、Inf 缩放因子及越界槽位必须抛出 `ValueError`。
- 在含 Key 持久离群通道（`> 448.0`）、跨头量级差异（Head 1 低幅值）、Value token 级尖峰（`> 448.0`）和首 token Attention Sink 的合成负载上：
  - 未校准 `scale = 1.0` 必然出现正的 Key／Value 截断率与大幅输出失真；校准后静态 per-tensor／per-head 截断率归零，Key／Value／输出相对 L2 误差大幅下降；逐头静态 FP8（per-head）可显著降低低幅值 Head 1 的 subnormal 下溢误差。
  - INT4 下 per-channel Key 误差显著低于 per-token Key，per-token Value 的逐 token 平均相对误差（`mean_tok_rel_l2`）远低于 per-channel Value；Pre-RoPE per-channel Key + Sink 保护误差显著低于 Post-RoPE per-channel Key。

## 练习二：KV 量化服务容量账本与 Prefix Cache 格式隔离校验

### 目标
1. 实现 `compute_kv_capacity_ledger`：给定模型几何（`L, H_kv, D, TP`）、存储格式（位宽、group scale 元数据字节、`skip_layers` 未量化层数、页对齐字节）、`block_size` 与每卡 KV 显存池，精确计算单 token 有效比特数、跨层物理页字节数、可分配物理块总数、考虑尾块内部碎片（`ceil(seq_len / block_size)`）后的最大并发请求数，以及单步 Decode KV 读取量与权重量比值。
2. 实现 `compute_prefix_block_hashes` 与 `QuantizedPrefixCachePool`：用链式 SHA-256 哈希仅索引完整前缀块，对比“仅哈希 token（跨格式／跨校准版本静默别名）”与“在 block 0 绑定 `KVFormatFingerprint` + `cache_salt`（零静默别名且保持同格式 100% 复用）”。

### 验收条件
- 70B GQA（`L=80, H_kv=8, D=128, TP=8`）在 `60 GiB` 单卡 KV 池、`32768` 上下文下：BF16 每 token `40960 B`、最多并发 `48` 请求；静态 FP8 翻倍至 `96` 请求；动态 `fp8_per_token_head`（`fp32` scale）每元素有效位宽 `8.25 bit`；INT4 `G=64`（`fp16 scale + zp`）有效位宽 `4.5 bit`。
- 朴素 token-only 前缀哈希在跨 `scale_version`、跨 `fp8_e4m3 / fp8_e5m2 / bfloat16` 时复现 `3/3` 静默格式别名；绑定格式指纹后静默别名为 `0`、跨租户泄漏为 `0`，同格式同租户 2 块前缀命中率为 `2/2`。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/08-quantization/06-kv-cache-quantization-and-serving/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/08-quantization/06-kv-cache-quantization-and-serving/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/08-quantization/06-kv-cache-quantization-and-serving/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/08-quantization/06-kv-cache-quantization-and-serving/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/08-quantization/06-kv-cache-quantization-and-serving/code/run_answers.py \
  --output-dir /tmp/kv-quant-check
```
