# 参考资料与证据

主题：推理 Engine 量化与投机采样协同调度（FP8／FP4 量化 KV 与树状投机解码在大 batch 下的内存与计算双边界协同调优）。检索时间：`2026-12-24T11:02:30+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 4-bit 权重量化会降低单步基准耗时 $T_T$，使胖草稿树（如 $n=60$）的 $T_V(n)/T_T$ 从 `< 1.2` 飙升至 1.8，减半树宽与步数反而提速；HierSpec 通过中间小模型将树校验转为链式校验实现 W4A16 70B 2.78× | `arXiv:2505.22179v1` §3.2-§3.3 (Fig. 2-4), §4.1-§4.3 (Table 2, Fig. 5) | [paper-notes.md](evidence/paper-notes.md) | 论文实验在单卡 A100 / RTX 3090 B = 1 下完成，不含连续批处理高并发 |
| S2 | 当上下文长度 $S \ge S_{\text{inflection}}$ 时，Target Decode 在 B = 32-256 下仍受 KV 读取带宽限制，$T_V(\gamma)/T_T \approx 1$；此时草稿 KV 可占目标 KV 38%-140%，需用稀疏草稿 KV（如 StreamingLLM 256/512）消除 $T_D$ 膨胀 | `arXiv:2408.11049v1` §3.1-§3.3 (Eq. 1-3, Fig. 2-4), §4, §5.3 | [paper-notes.md](evidence/paper-notes.md) | 论文采用固定均匀 batch 与 StreamingLLM 窗口，未覆盖多分支树校验 |
| S3 | W4A4 等激活联合量化在 WikiText-2 / PIQA 上失真小，但在 GSM8K/MATH/HumanEval 多步推理暴跌 25%-51%；QSpec 通过 W4A4 草稿 + W4A16 校验并覆写 KV 实现至高 1.64× 无损加速 | `arXiv:2410.11305v2` §2.1 (Table 1), §3.1 (Fig. 1), §4.2 (Table 3) | [paper-notes.md](evidence/paper-notes.md) | 论文基于 4×L20 trace 回放仿真且使用贪心接受；需内核支持低代价精度切换 |
| S4 | vLLM 通过 `num_speculative_tokens_per_batch_size` 构建 `dense_schedule[B]` 查找表，并在开启动态调度时关闭固定 padding 与按需捕获 `(desc, K)` CUDA Graph | `vllm-project/vllm@ff04f44c` `vllm/config/speculative.py#L2259-L2395`、`scheduler.py#L374-L413,#L1519,#L1980-L1986`、`cudagraph_utils.py#L37-L87` | [speculative.py-L2256-L2395.txt](evidence/upstream/vllm/speculative.py-L2256-L2395.txt)、[scheduler.py-L1980-L2016.txt](evidence/upstream/vllm/scheduler.py-L1980-L2016.txt) | 核验自 2026-12-24 `main` 分支；`draft_early_exit` 明确禁止与 `num_speculative_tokens_per_batch_size` 混用 |
| S5 | vLLM `AdaptiveVerificationManager` 显式拟合双项成本模型 `forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens`，结合生存概率 $\prod c_j$ 用 Triton 二分搜索分配全局 `draft_budget` 并联动 `DraftEarlyExit` WHILE 节点 | `vllm-project/vllm@ff04f44c` `adaptive_verification.py#L169-L253,#L586-L684`、`draft_early_exit.py#L257-L326` | [adaptive_verification.py-L169-L255.txt](evidence/upstream/vllm/adaptive_verification.py-L169-L255.txt)、[adaptive_verification.py-L586-L685.txt](evidence/upstream/vllm/adaptive_verification.py-L586-L685.txt)、[draft_early_exit.py-L257-L326.txt](evidence/upstream/vllm/draft_early_exit.py-L257-L326.txt) | 当前 `enable_adaptive_verification` 仅支持 `method="dspark"` 且要求支持变长 query CUDA Graph 的注意力后端 |
| S6 | SGLang `AdaptiveController` + `AdaptiveStepSlot` 按 CUDA-Graph BS 桶路由并用 EMA 滞回切换 `SpecRuntimeState`，当前明确拒绝 `topk != 1` | `sgl-project/sglang@0c28cf69` `adaptive_spec_params.py#L25-L94,#L145-L265`、`adaptive_runtime_state.py#L69-L155` | [adaptive_spec_params.py-L25-L94.txt](evidence/upstream/sglang/adaptive_spec_params.py-L25-L94.txt)、[adaptive_spec_params.py-L145-L265.txt](evidence/upstream/sglang/adaptive_spec_params.py-L145-L265.txt)、[adaptive_runtime_state.py-L69-L155.txt](evidence/upstream/sglang/adaptive_runtime_state.py-L69-L155.txt) | 核验自 2026-12-24 `main` 分支；尚不支持多分支树自适应步数切换 |
| S7 | 双引擎均支持草稿侧局部精度解耦：`draft_lm_head_quantization="fp8"\|"nvfp4"`（vLLM）与 `draft_lm_head_nvfp4`（SGLang SM120 Marlin，含原地刷新保图指针）以及独立 `kv_cache_dtype` 覆盖 | `vllm@ff04f44c` `speculative.py#L440-L563`、`eagle/utils.py#L47-L84`、`dspark/config.py#L133-L140`；`sglang@0c28cf69` `draft_lm_head_nvfp4.py#L57-L185` | [speculative.py-L440-L565.txt](evidence/upstream/vllm/speculative.py-L440-L565.txt)、[draft_lm_head_nvfp4.py-L57-L185.txt](evidence/upstream/sglang/draft_lm_head_nvfp4.py-L57-L185.txt) | 仅量化草稿 `lm_head` 不改变目标校验分布；SGLang `draft_lm_head_nvfp4` 限定 SM 12.0 Qwen 草稿 |
| S8 | NVFP4 KV Cache 在 vLLM `NVFP4AttentionSpec` 与 SGLang `MiniMaxM3Nvfp4MainKVPool` 中均按 `head_dim//2`（FP4 packed）+ `head_dim//16`（FP8 E4M3 block scale）分页存储，单 head 每 token 占 `9/8 * head_dim` 字节（`4.5 bit/elem`）；vLLM 非 SM100 设备回退 FA2 软反量化 | `vllm@ff04f44c` `flashinfer.py#L165-L221,#L1161-L1185`、`kv_cache_interface.py#L38-L145`；`sglang@0c28cf69` `minimax_m3_nvfp4_pool.py#L352-L426` | [flashinfer.py-L177-L221.txt](evidence/upstream/vllm/flashinfer.py-L177-L221.txt)、[minimax_m3_nvfp4_pool.py-L352-L426.txt](evidence/upstream/sglang/minimax_m3_nvfp4_pool.py-L352-L426.txt) | SM80/90/120 上 FA2 路径引入反量化计算开销，SM100 可走 `trtllm-gen`（`v_sf_swizzled=True`） |

## 源码记录

- **vLLM 官方仓库**：`https://github.com/vllm-project/vllm.git`（Apache-2.0，本地许可证副本见 [LICENSE](evidence/upstream/vllm/LICENSE)）
  - 获取时间：`2026-12-24T11:01:56+08:00`
  - 核验默认分支：`main`
  - 完整 commit SHA：`ff04f44c17e4ed075e3f199ff3e4a56d57076d5b`（提交时间 `2026-12-24 02:30:39 +0000`）
  - 永久链接：
    - [`vllm/config/speculative.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/config/speculative.py)
    - [`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py)
    - [`vllm/v1/worker/gpu/spec_decode/draft_early_exit.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/draft_early_exit.py)
    - [`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/core/sched/scheduler.py)
    - [`vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py)
    - [`vllm/v1/attention/backends/flashinfer.py`](https://github.com/vllm-project/vllm/blob/ff04f44c17e4ed075e3f199ff3e4a56d57076d5b/vllm/v1/attention/backends/flashinfer.py)
- **SGLang 官方仓库**：`https://github.com/sgl-project/sglang.git`（Apache-2.0，本地许可证副本见 [LICENSE](evidence/upstream/sglang/LICENSE)）
  - 获取时间：`2026-12-24T11:02:30+08:00`
  - 核验默认分支：`main`
  - 完整 commit SHA：`0c28cf699375a2fad2714b986c0e1fb9b3fa435b`（提交时间 `2026-12-24 10:45:56 +0800`）
  - 永久链接：
    - [`python/sglang/srt/speculative/adaptive_spec_params.py`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/adaptive_spec_params.py)
    - [`python/sglang/srt/speculative/adaptive_runtime_state.py`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/adaptive_runtime_state.py)
    - [`python/sglang/srt/speculative/draft_lm_head_nvfp4.py`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/speculative/draft_lm_head_nvfp4.py)
    - [`python/sglang/srt/mem_cache/minimax_m3_nvfp4_pool.py`](https://github.com/sgl-project/sglang/blob/0c28cf699375a2fad2714b986c0e1fb9b3fa435b/python/sglang/srt/mem_cache/minimax_m3_nvfp4_pool.py)

## 论文记录

- *MagicDec*: [`arXiv:2408.11049v1`](https://arxiv.org/abs/2408.11049)，2024-08-20，访问日期 `2026-12-24`，详见 [paper-notes.md](evidence/paper-notes.md)。
- *QSpec*: [`arXiv:2410.11305v2`](https://arxiv.org/abs/2410.11305)，2025-02-01，访问日期 `2026-12-24`，详见 [paper-notes.md](evidence/paper-notes.md)。
- *Speculative Decoding Meets Quantization*: [`arXiv:2505.22179v1`](https://arxiv.org/abs/2505.22179)，2025-05-28，访问日期 `2026-12-24`，详见 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- 元数据清单：[SOURCE_METADATA.json](evidence/upstream/SOURCE_METADATA.json)
- 单元测试（常规与 `-O` 优化模式）：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
- CPU 实验输出数据：[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
