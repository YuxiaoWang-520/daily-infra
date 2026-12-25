# 论文与技术报告阅读笔记

检索与核对时间：`2026-12-25T11:05:00+08:00`

## DeepSeek-V3 Technical Report

- **题名**：DeepSeek-V3 Technical Report
- **作者**：DeepSeek-AI
- **原始发布与版本**：2024-12-27（v2 修订于 2025-02），arXiv:[2412.19437v2](https://arxiv.org/abs/2412.19437)
- **本地缓存来源**：`.cache/upstream/papers/deepseek-v3/2412.19437v2.html`（未在单节目录重复拷贝整篇 PDF/HTML，保留精确定位与摘录）

### 实际阅读章节与关键论断对应

1. **§3.3.1–3.3.3 FP8 Mixed Precision Framework & Low-Precision Communication**（`2412.19437v2.html` `#S3.SS3`）
   - 激活采用 `1 × 128`（per-token per-128-channel）tile-wise 分组量化，权重采用 `128 × 128` block-wise 分组量化；反量化缩放在 Hopper Tensor Core 累加后提升到 CUDA Core FP32 寄存器完成（`§3.3.1`, `Figure 7`）。
   - `§3.3.3`（Low-Precision Storage and Communication）：为压低 MoE 训练与推理的显存与通信量，激活以 FP8 分发（dispatch），并在部分敏感算子中将缩放因子取整为 **2 的整数次幂（round scale，即 `2^k`）**，以消除重复量化缩放误差并适配 `UE8M0` 指数表示。

2. **§3.4.2 Decoding 部署与 IBGDA / 双微批重叠**（`2412.19437v2.html` `#S3.SS4.SSS2`）
   - Decoding 阶段将共享专家视为路由专家之一，每个 token 共选择 9 个专家；最小部署单元为 40 节点 320 张 GPU（Attention 侧 `TP4 + SP + DP80`，MoE 侧 `EP320`，含 64 张卡承载冗余与共享专家）。
   - `dispatch` 与 `combine` 通过 InfiniBand 点对点直传，并采用 **NVIDIA IBGDA（InfiniBand GPUDirect Async）** 直接在 GPU Kernel 内发包以压低软件栈延迟。
   - Decoding 时单专家 batch 通常在 256 tokens 以内、呈访存受限，因此为 `dispatch + MoE + combine` 分配少量 SM（在 `§3.5.1` 中示例为 H800 共 132 个 SM 中分出 20 个 SM 给通信）并与另一微批的 Attention 计算重叠。

3. **§3.5.1 Communication Hardware**（`2412.19437v2.html` `#S3.SS5.SSS1`）
   - 指出现有基于 SM 的通信核消耗昂贵的 SM 资源且 Tensor Core 完全闲置，由此引出 DeepEP 在工程上“用尽量少的 SM + Warp Specialization 吃满链路”的设计目标（V2.6 进一步用 `get_theoretical_num_sms` 做解析估算）。

### 论文与上游源码实现差异对照

- **通信后端演进**：论文 `§3.4.2`（2024-12）与 DeepEP `v1.2.1`（`9af0e0d0`，tag `v1.2.1`）使用 NVSHMEM IBGDA 驱动低延迟 `internode_ll.cu`，且支持直接在 Dispatch 核内完成 BF16→FP8 量化与 Combine 的 10-bit `LogFMT` 压缩；而 DeepEP `V2.5/V2.6`（`main@009ee50a`）已移除 NVSHMEM 依赖并下线 V1 独立接口，改为在统一 `EPBuffer` 上通过 **NCCL GIN（`ncclGin` device API）+ DeepJIT** 发起设备侧通信，将量化（`per_token_cast_to_fp8`）保留在 Dispatch 调用前、在核内通过 `TokenLayout`（`sf_pack_t`）与 `use_tma_aligned_col_major_sf` 对接下游 DeepGEMM，并用 `do_cpu_sync=False` + `cached_mode` + `defer_epilogue=True`（PDL）服务低延迟 Decode 场景。
- **Combine 精度路径**：V1 `internode_ll.cu` 支持 `LogFMT-10` 压缩；V2.6 `combine_utils.cuh` 新增 `enable_hadd_bypass`（当非 FP32 输出、无 bias 且单组归约数 $\le 2$ 时走 `nv_bfloat162` 硬件加法快路径），否则走 FP32 累加，并支持 `use_fp32_output=True`。
