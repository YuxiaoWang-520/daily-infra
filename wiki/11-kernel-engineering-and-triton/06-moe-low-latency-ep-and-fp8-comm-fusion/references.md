# 参考资料与证据

主题：MoE 专家并行与量化通信融合进阶（DeepEP／IBGDA／NCCL GIN 低延迟 Dispatch/Combine 与 FP8 块级缩放协同调优）。
检索时间：`2026-12-25T11:05:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | DeepEP V2.5/V2.6 已移除 NVSHMEM 与 V1 独立接口，统一通过 `EPBuffer` 与 NCCL GIN（`ncclGin`）实现低延迟与高吞吐通信 | `deepseek-ai/DeepEP` `main@009ee50a` `README.md:17-39`、`csrc/buffers/ep.hpp:310-335` | [ep_buffer_dispatch_check.hpp](evidence/upstream/DeepEP/v2_main/ep_buffer_dispatch_check.hpp) | 适用于 `main`（V2.6）；V1 `low_latency_*` 见稳定版 `v1.2.1` |
| S2 | V1.2.1 `internode_ll.cu` 在 Dispatch 核内融合 `1×128` BF16→FP8 量化、`round_scale`/`UE8M0` 提取与 NVSHMEM IBGDA `put_nbi_warp` | `deepseek-ai/DeepEP` `v1.2.1@9af0e0d0` `csrc/kernels/internode_ll.cu:118-174`、`utils.cuh:450-485`、`ibgda_device.cuh:147-169,339-390` | [internode_ll_dispatch.cu](evidence/upstream/DeepEP/v1_2_1/internode_ll_dispatch.cu)、[utils_fp8_ue8m0.cuh](evidence/upstream/DeepEP/v1_2_1/utils_fp8_ue8m0.cuh)、[ibgda_put_nbi_warp.cuh](evidence/upstream/DeepEP/v1_2_1/ibgda_put_nbi_warp.cuh) | 依赖 NVSHMEM IBGDA 与 `num_scales <= 64` |
| S3 | V1.2.1 IBGDA 完成计数采用 `-num_tokens_sent - 1` 编码写入零初始化接收槽，区分“未到达（`0`）”与“收到 `0` 个 token（`-1`）” | `deepseek-ai/DeepEP` `v1.2.1@9af0e0d0` `csrc/kernels/internode_ll.cu:229-231,277-279` | [internode_ll_dispatch.cu](evidence/upstream/DeepEP/v1_2_1/internode_ll_dispatch.cu) | 要求接收槽在轮询消费前清零 |
| S4 | V1.2.1 Combine 支持每 128 通道动态 `LogFMT-10` 压缩（10-bit 对数编码打包，每 256 bit 压至 160 bit） | `deepseek-ai/DeepEP` `v1.2.1@9af0e0d0` `csrc/kernels/internode_ll.cu:393-475` | [internode_ll_logfmt_encode.cu](evidence/upstream/DeepEP/v1_2_1/internode_ll_logfmt_encode.cu) | 仅当 `log_amax < 0` 且 `log_amin < log_amax` 时启用 |
| S5 | V2.6 `TokenLayout` 按 `32 B` TMA 对齐分段（`hidden`、`sf_pack_t`、`metadata`），整包向上对齐 `64 B` RDMA 边界，SMEM 缓冲另加 `32 B` 对齐 `mbarrier` | `deepseek-ai/DeepEP` `main@009ee50a` `compiled.cuh:59-71`、`token.cuh:10-41,79-81` | [compiled_sf_align.cuh](evidence/upstream/DeepEP/v2_main/compiled_sf_align.cuh)、[token_layout.cuh](evidence/upstream/DeepEP/v2_main/token_layout.cuh) | `num_hidden_bytes` 须为 32 的倍数；`kNumTopk <= 32` |
| S6 | V2.6 `dispatch_impl` 对齐数据与异步加载使用 `tma_load_1d` 配合 `mbarrier_arrive_and_set_tx`，对非连续 `sf` 使用 `cp_async_ca` 配合 `cp_async_mbarrier_arrive`，并用 Hopper PDL 衔接 `dispatch_copy_epilogue_impl` | `deepseek-ai/DeepEP` `main@009ee50a` `dispatch.cuh:286-356,399`、`dispatch_copy_epilogue.cuh:61-65` | [dispatch_warp_loop.cuh](evidence/upstream/DeepEP/v2_main/dispatch_warp_loop.cuh)、[dispatch_copy_epilogue_sf.cuh](evidence/upstream/DeepEP/v2_main/dispatch_copy_epilogue_sf.cuh) | `cp_async_mbarrier_arrive` 必须先于 `mbarrier_arrive_and_set_tx` |
| S7 | V2.6 `do_cpu_sync=False` 按最坏容量分配接收张量，`use_tma_aligned_col_major_sf=True` 将 `recv_sf` 设为 `stride=(1, align(num_allocated_tokens, 4))` | `deepseek-ai/DeepEP` `main@009ee50a` `csrc/buffers/ep.hpp:688-724` | [ep_buffer_no_sync_sf_stride.hpp](evidence/upstream/DeepEP/v2_main/ep_buffer_no_sync_sf_stride.hpp) | `kNumAlignedSFPacks = 4`（16 B 对齐）；不返回精确 CPU 计数值 |
| S8 | V2.6 `combine_utils.cuh` 仅在非 FP32 输出、无 bias 且单次归约槽位 `<= 2` 时走 `nv_bfloat162` 硬件累加旁路，否则提升到 FP32 累加；`workspace.cuh` 将 `scaleout_channel_signaled_tail` 按运行期 rank 数致密打包避免 NIC 原子吞吐退化 | `deepseek-ai/DeepEP` `main@009ee50a` `combine_utils.cuh:62-175`、`workspace.cuh:101-106` | [combine_utils_hadd.cuh](evidence/upstream/DeepEP/v2_main/combine_utils_hadd.cuh)、[workspace_layout.cuh](evidence/upstream/DeepEP/v2_main/workspace_layout.cuh) | 当输入存在正负大数抵消且操作数 `> 2` 时 BF16 串行累加会吞掉小数 |
| S9 | V2.6 `get_theoretical_num_sms` 与 `get_theoretical_num_qps` 用均衡路由期望命中与链路带宽比例计算 SM/QP 数；DeepSeek-V3 Decoding（`EP320`）用 20 个 SM 跑 `dispatch+MoE+combine` 与另一微批 Attention 重叠 | `deepseek-ai/DeepEP` `main@009ee50a` `ep.py:463-593`；`arXiv:2412.19437v2` `§3.3–§3.5.1` | [ep_theoretical_sms_qps.py](evidence/upstream/DeepEP/v2_main/ep_theoretical_sms_qps.py)、[paper-notes.md](evidence/paper-notes.md) | 解析公式假定均衡门控，group-limited 路由需显式调参 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/deepseek-ai/DeepEP.git`
- **获取时间及 UTC offset**：`2026-12-25T11:05:00+08:00`
- **本次更新命令与结果记录**：`git -C .cache/upstream/DeepEP fetch origin --tags` 后 `git -C .cache/upstream/DeepEP merge --ff-only origin/main`，由 `091d508` 快进更新至 `009ee50ae7f076c2e73a15318a4429a442971c5f`。
- **核验的默认分支**：`main`
- **完整 commit SHA**：
  - `main`（V2.6 演进）：`009ee50ae7f076c2e73a15318a4429a442971c5f`（2026 近期主干提交 `Split signal and data NCCL windows (#863)`）
  - `v1.2.1`（V1 末代稳定版 tag）：`9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`
- **稳定版本／tag 与默认分支的关系**：`v1.2.1` 是保留 NVSHMEM IBGDA 独立 `low_latency_dispatch/combine` 接口与核内 BF16→FP8 量化的最后一个 V1 稳定 tag；`main` 自 V2.5 起彻底移除了 NVSHMEM 与 V1 接口，将低延迟（`do_cpu_sync=False`、`defer_epilogue=True`、`cached_mode`）与高吞吐模式统一至 `EPBuffer`（NCCL GIN）。
- **固定 commit 源码永久链接**：
  - [token.cuh @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh)
  - [dispatch.cuh @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh)
  - [dispatch_copy_epilogue.cuh @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh)
  - [combine_utils.cuh @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine_utils.cuh)
  - [ep.hpp @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp)
  - [ep.py @ 009ee50a](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py)
  - [internode_ll.cu @ v1.2.1](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu)
  - [ibgda_device.cuh @ v1.2.1](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/ibgda_device.cuh)
  - [utils.cuh @ v1.2.1](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/utils.cuh)
- **许可证**：MIT License，见 [LICENSE.txt](evidence/upstream/DeepEP/LICENSE.txt) 与 [SOURCE_METADATA.json](evidence/upstream/DeepEP/SOURCE_METADATA.json)。

## 论文记录与阅读笔记

- **题名、作者与原始发布日期**：DeepSeek-V3 Technical Report，DeepSeek-AI，2024-12-27（v2 修订于 2025-02）。
- **arXiv ID**：[arXiv:2412.19437v2](https://arxiv.org/abs/2412.19437)（本地缓存 `.cache/upstream/papers/deepseek-v3/2412.19437v2.html`，阅读笔记见 [paper-notes.md](evidence/paper-notes.md)）。
- **访问日期**：`2026-12-25`（基于仓库内缓存复核）。
- **阅读章节**：`§3.3.1–§3.3.3`（`1×128`／`128×128` FP8 量化与 `round_scale`）、`§3.4.2`（`EP320` Decoding 与 IBGDA 双微批重叠）、`§3.5.1`（20 SM 通信配额与硬件反思）。

## 可复现证据

- 本地验证导出：`python3 code/run_answers.py --output-dir evidence/runs/cpu`（见 [cli.txt](evidence/runs/cli.txt) 与 [results.json](evidence/runs/cpu/results.json)）。
- 单元测试（Python 3.12.16 + PyTorch 2.15.0 CPU、`-O` 优化模式及系统 `/usr/bin/python3` 3.9.6）：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[unittest-syspython.txt](evidence/runs/unittest-syspython.txt)。
- 静态与类型检查：[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)。
- 完整性校验清单：[SHA256SUMS](evidence/SHA256SUMS)。
