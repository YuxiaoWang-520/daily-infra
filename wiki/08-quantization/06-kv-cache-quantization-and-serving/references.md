# 参考资料与证据

主题：KV Cache 量化怎样与分页块表和 Attention 结合，上线前应如何设计精度与吞吐验收？检索与核验日期：`2026-12-02`（`Asia/Shanghai`）；上游源码获取时间：`2026-12-02T15:23:12+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | Key 呈现持久通道级离群（适合 per-channel），Value 呈现 token 级动态波动（适合 per-token）；流式解码需维护残差区 $R$ 凑满分组 $G$ 再冲刷 | Liu 等，*KIVI*，`arXiv:2402.02750`（ICML 2024），Abstract、§3、§3.3 / Algorithm 1 | [论文笔记](evidence/paper-notes.md)、[CPU 对照](evidence/runs/cpu/results.json) | 论文聚焦 2-bit 非对称；本节 CPU 练习以 4-bit 合成负载验证分布机制，未在 GPU 上复现原论文 2-bit 内核吞吐 |
| S2 | RoPE 混合相邻通道对破坏 Post-RoPE per-channel Key 一致性；开头 Attention Sink 极易因粗糙量化扭曲全局 softmax | Hooper 等，*KVQuant*，`arXiv:2401.18079`（NeurIPS 2024），§3.1–§3.5 | [论文笔记](evidence/paper-notes.md)、[CPU 对照](evidence/runs/cpu/results.json) | 合成负载定量验证 Pre-RoPE vs Post-RoPE 与 Sink 保护；未在本地实现非均匀 `nuqX` 与稀疏-稠密混合 CUDA 内核 |
| S3 | vLLM `BaseKVCacheMethod` 用 `-1.0` 初始化 `q/k/v/prob_scale`；缺失校准值时静态 FP8 回落到 `1.0` 并仅对非 `e5m2` 输出 `warning_once`；动态 per-token-head 模式跳过静态缩放加载 | vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[`vllm/model_executor/layers/quantization/kv_cache.py#L20-L201`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/kv_cache.py#L20-L201) | [kv_cache.py 片段](evidence/upstream/vllm/kv_cache.py-L20-L201.txt) | 核验 `origin/main` 行为；AMD `fp8_fnuz` 额外乘 `2`（量程 `240` vs `448`） |
| S4 | 写入算子 `reshape_and_cache_flash_kernel` 按 `slot_mapping` 定位物理页（跳过 `< 0` padding），统一支持 per-tensor `[1]` 与 per-head `[num_heads]`；FP8 约定为写入 `clamp(x / scale)` 饱和截断（`__NV_SATFINITE`），读取 `q * scale` | vLLM `16463f0f...`，[`csrc/cache_kernels.cu#L251-L422`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cache_kernels.cu#L251-L422)、[`L924-L1016`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cache_kernels.cu#L924-L1016)、[`quant_utils.cuh#L43-L65`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L43-L65) & [`L220-L297`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L220-L297) | [cache_kernels.cu 片段](evidence/upstream/vllm/cache_kernels.cu-reshape-and-cache.txt)、[quant_utils.cuh 片段](evidence/upstream/vllm/quant_utils.cuh-scaled-convert.txt) | NVIDIA CUDA FP8 路径；ROCm 位于 `amd/quant_utils.cuh` |
| S5 | 动态 per-token-head 路径按 `(token, head)` 计算 `absmax / QUANT_MAX` 并写入 `float32` 侧表；FlashAttention 读取路径扩展 `k_descale`／`v_descale`；分页规格与跳层豁免由 `AttentionSpec` 和 `kv_cache_dtype_skip_layers` 控制 | vLLM `16463f0f...`，[`triton_reshape_and_cache_flash.py#L120-L240`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L120-L240)、[`flash_attn.py#L1265-L1283`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/attention/backends/flash_attn.py#L1265-L1283)、[`kv_cache_interface.py#L456-L523`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/kv_cache_interface.py#L456-L523)、[`cache.py#L249-L307`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/config/cache.py#L249-L307) | [triton 片段](evidence/upstream/vllm/triton_reshape_and_cache_flash.py-L120-L240.txt)、[flash_attn 片段](evidence/upstream/vllm/flash_attn.py-descale-and-cache.txt)、[kv_cache_interface 片段](evidence/upstream/vllm/kv_cache_interface.py-quant-spec.txt)、[cache.py 片段](evidence/upstream/vllm/cache.py-dtype-config.txt) | `main` 主干支持多种前沿量化模式；具体硬件后端支持依 SM 架构而异 |
| S6 | vLLM 密码学前缀哈希使用固定根种子 `"vllm-none-hash"` 便于跨进程共享，`generate_block_hash_extra_keys` 默认仅含 `lora`/`mm`/`cache_salt`/`prompt_embeds`，不含 `kv_cache_dtype` 与校准版本，跨实例共享或切换校准参数时须显式隔离命名空间 | vLLM `16463f0f...`，[`vllm/v1/core/kv_cache_utils.py#L42-L110`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/kv_cache_utils.py#L42-L110) & [`L677-L778`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/kv_cache_utils.py#L677-L778) | [kv_cache_utils 片段](evidence/upstream/vllm/kv_cache_utils.py-prefix-hash.txt)、[练习二验证](evidence/runs/cpu/results.json) | 单进程内所有请求共享同一种引擎级 `kv_cache_dtype` 不会自冲突；风险出现在跨实例共享缓存、PD 分离与校准版本灰度场景 |
| S7 | PyTorch `float8_e4m3fn` 上限 `448.0`（`tiny = 0.015625`）、`float8_e4m3fnuz` 上限 `240.0`、`float8_e5m2` 上限 `57344.0` | 本机 PyTorch `2.15.0` `torch.finfo` 实测 | [CPU 实测 JSON](evidence/runs/cpu/results.json) | CPU 原生支持 FP8 转换与饱和测试，不代表 GPU Tensor Core 吞吐 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **核验分支与完整 commit SHA**：`origin/main`，`16463f0f386fe6260fb6c0c037f28f687c8a122b`（commit 时间 `2026-12-02 14:22:14 +0800`，提交标题 `[XPU][CI] Add authorized Intel CI commands for pull requests (#70991)`）
- **本地缓存获取时间**：`2026-12-02T15:23:12+08:00`（本次仅通过 `git -C .cache/upstream/vllm show` 与 `ls-tree` 只读读取，未改动缓存工作树）
- **主分支与稳定版关系**：本节核验的是 `origin/main` 主干代码，其 `KVQuantMode` 已包含 `FP8_PER_TENSOR`、`FP8_PER_TOKEN_HEAD`、`INT8_PER_TOKEN_HEAD`、`INT4_PER_TOKEN_HEAD`、`NVFP4` 等模式；较旧的稳定发行版可能仅覆盖静态 `fp8`／`fp8_e4m3`／`fp8_e5m2`，正文已显式区分。
- **许可证与元数据归档**：完整 Apache-2.0 许可证保存于 [evidence/upstream/vllm/LICENSE](evidence/upstream/vllm/LICENSE)，8 份 verbatim 源码片段的行范围、全文件 SHA-256、片段 SHA-256 与固定永久链接全部登记于 [evidence/upstream/vllm/SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json)。

## 论文记录与阅读笔记

1. **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**
   - 作者：Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu
   - 发布日期与版本：arXiv v1 提交于 `2024-02-05`，发表于 ICML 2024；`arXiv:2402.02750`（`https://arxiv.org/abs/2402.02750`）
   - 访问日期：`2026-12-02`
   - 核对范围：Abstract、§3（K／V 分布不对称性）、§3.3 / Algorithm 1（非对称 min-max、group size $G$ 与 streaming residual length $R$）
2. **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization**
   - 作者：Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami
   - 发布日期与版本：arXiv v1 提交于 `2024-01-31`，发表于 NeurIPS 2024；`arXiv:2401.18079`（`https://arxiv.org/abs/2401.18079`）
   - 访问日期：`2026-12-02`
   - 核对范围：Abstract、§3.1（Per-Channel Key）、§3.2（Pre-RoPE Key）、§3.3（`nuqX` 非均匀量化）、§3.4（Per-Vector Dense-and-Sparse）、§3.5（Attention Sink-Aware Quantization）

两篇论文的符号说明、核心推导及与 vLLM 主流 FP8 实现的差异笔记保存在 [evidence/paper-notes.md](evidence/paper-notes.md)（未复制论文 PDF 原文入库，保留官方 arXiv 持久链接）。

## 官方文档与其他资料

- vLLM 官方量化 KV Cache 文档（`https://docs.vllm.ai/`，`kv_cache_dtype` 与 `kv_cache_scales` 概念说明，访问日期 `2026-12-02`）：仅用于交叉核对配置入口与 `llm-compressor` 校准工作流，所有数学符号、缩放方向与分支行为均以本地固定的 vLLM `16463f0f...` 源码和 PyTorch `torch.finfo` 实测为准（特别纠正了在线摘要中将 AMD `e4m3fnuz` 上限 `240.0` 泛化为所有 FP8 E4M3 的偏差）。

## 可复现证据

- **图源**：[figures/kv-cache-quant-flow.mmd](figures/kv-cache-quant-flow.mmd)
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/run_answers.py](code/run_answers.py)、[code/test_answers.py](code/test_answers.py)、[code/.ruff.toml](code/.ruff.toml)
- **执行环境**：macOS arm64 CPU、Python `3.12.16`、PyTorch `2.15.0`（`cuda_available=false`）、Ruff `0.17.3`、Mypy `2.4.1`
- **实测日志与数据**：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **文件完整性校验和**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
