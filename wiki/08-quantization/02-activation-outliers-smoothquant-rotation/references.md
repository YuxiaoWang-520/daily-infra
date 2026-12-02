# 参考资料与证据

主题：为什么大模型激活里少数离群值会破坏 W8A8 量化，平滑缩放与旋转变换各自改变了什么？
检索与源码核验时间：`2026-12-02T15:23:12+08:00`（Asia/Shanghai）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 超过约 6.7B 参数后，大模型激活中涌现固定通道、幅值 $\ge 6.0$ 的系统性离群值（约占 0.1% 元素），`LLM.int8()` 需拆分 FP16 路径才能保持精度 | Dettmers 等（NeurIPS 2022），`arXiv:2208.07339v2`，混合精度分解与涌现离群特征分析 | [paper-notes.md](evidence/paper-notes.md) | 论文实验对象为 OPT／BLOOM 等 Decoder-only 模型；不引用其 GPU 吞吐数字作为本机实测 |
| S2 | SmoothQuant 通过 $Y=(X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$ 与 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ 迁移量化难度，可离线吸收进前置 Norm 与权重，并划分 O1／O2／O3 档位 | Xiao 等（ICML 2023），`arXiv:2211.10438v7`，Section 3、Equation 4、Table 2 | [paper-notes.md](evidence/paper-notes.md)、[answers.py](code/answers.py)、[results.json](evidence/runs/cpu/results.json) | CPU 合成实验仅验证数学等价与 MSE 趋势，不代表真实 LLM 的 WikiText-2 PPL 或 GPU 加速比 |
| S3 | QuaRot 利用正交旋转与计算不变性（先吸收 RMSNorm $\gamma$ 后 $\operatorname{RMSNorm}_0(xQ)=\operatorname{RMSNorm}_0(x)Q$）离线旋转残差流，并在 `down_proj` 及 RoPE 后插入在线 Hadamard 变换 | Ashkboos 等（NeurIPS 2024），`arXiv:2404.00456v2`，Stage 1a–1d 与随机化 Hadamard 变换 | [paper-notes.md](evidence/paper-notes.md)、[answers.py](code/answers.py)、[results.json](evidence/runs/cpu/results.json) | CPU 实验验证交换律与波峰因子压降；端到端 4-bit PPL 结论仅归属原论文 |
| S4 | SpinQuant 指出随机旋转存在显著方差，使用 Cayley SGD 在正交流形上学习离线 $R_1, R_2$，同时保持在线位点 $R_3, R_4$ 为快速 Hadamard 以控制额外延迟 | Liu 等（ICLR 2025），`arXiv:2405.16406v4`，旋转位点 $R_1\text{–}R_4$ 与 Cayley SGD | [paper-notes.md](evidence/paper-notes.md) | 本节未复现 Cayley SGD 反向传播优化，仅对照结构位点与离线／在线边界 |
| S5 | vLLM 的 W8A8 INT8 线性层无在线 SmoothQuant 算子，仅支持权重 per-channel／per-tensor 与激活 per-token 动态或 per-tensor 静态缩放，通过 `cutlass_scaled_mm` 在 epilogue 缩放 | vLLM `16463f0f`，`compressed_tensors_w8a8_int8.py#L29-L137` 与 `kernels/linear/scaled_mm/cutlass.py#L35-L152` | [compressed_tensors_w8a8_int8.py.txt](evidence/upstream/vllm/compressed_tensors_w8a8_int8.py.txt)、[scaled_mm_cutlass_int8.py.txt](evidence/upstream/vllm/scaled_mm_cutlass_int8.py.txt) | 对应默认分支固定 commit；未在本机执行 CUDA `cutlass_scaled_mm` 实测 |
| S6 | vLLM 仅对 `args.is_online()` 注册在线旋转包装器，设置 `layer.requires_unquantized_input=True`，按 `scheme.type == "hadamard"` 选择 `ops.hadacore_transform` 或稠密 GEMM 回退，并明确限制 `TP > 1` 暂不支持 | vLLM `16463f0f`，`compressed_tensors.py#L303-L323`、`transform/linear.py#L30-L226`、`transform/module.py#L25-L125` | [compressed_tensors_quant_method_hook.py.txt](evidence/upstream/vllm/compressed_tensors_quant_method_hook.py.txt)、[compressed_tensors_transform_linear.py.txt](evidence/upstream/vllm/compressed_tensors_transform_linear.py.txt)、[compressed_tensors_transform_module.py.txt](evidence/upstream/vllm/compressed_tensors_transform_module.py.txt) | 行为绑定该 `main` 提交；后续版本可能扩展 TP 或融合内核支持 |
| S7 | vLLM `hadacore_transform` CUDA 算子使用 `mma.sync.aligned.m16n8k16` 在 Tensor Core 执行 FP16／BF16 FWHT，要求维度为 $\le 2^{15}$ 的 2 的幂，并将 $1/\sqrt{2^k}$ 归一化常量直接编入 MMA 操作数比特 | vLLM `16463f0f`，`csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu#L66-L94`、`#L164-L178`、`#L783-L828` | [hadamard_transform_cuda_entry.cu.txt](evidence/upstream/vllm/hadamard_transform_cuda_entry.cu.txt)、[hadamard_transform_cuda_constants_and_entry.cu.txt](evidence/upstream/vllm/hadamard_transform_cuda_constants_and_entry.cu.txt)、[hadamard_transform_cuda_dispatch.cu.txt](evidence/upstream/vllm/hadamard_transform_cuda_dispatch.cu.txt) | 通过源码读取与 Python 浮点比特解码核验，未在本机编译运行 CUDA 核 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（由本仓库上游只读缓存 `.cache/upstream/vllm` 固定检出，未修改缓存工作树）
- **核验分支与完整 commit SHA**：默认分支 `origin/main`，完整 SHA `16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`）
- **默认分支与稳定版本关系**：本节核验的是 `main` 分支当日最新快照，而非某一固定发布 tag；涉及 `HadamardTransform` 暂不支持 `TP > 1` 等限制均以该提交为准，不外推为所有历史或未来稳定版的永久行为。
- **固定 commit 的源码永久链接**：
  - [`compressed_tensors_w8a8_int8.py#L29-L137`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py#L29-L137)
  - [`kernels/linear/scaled_mm/cutlass.py#L35-L152`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py#L35-L152)
  - [`compressed_tensors.py#L300-L326`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py#L300-L326)
  - [`transform/linear.py#L1-L264`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/transform/linear.py#L1-L264)
  - [`transform/module.py#L1-L164`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/compressed_tensors/transform/module.py#L1-L164)
  - [`hadamard_transform_cuda.cu#L731-L828`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu#L731-L828)
- **本地归档与许可证**：上述 8 个源码片段与上游 [LICENSE](evidence/upstream/vllm/LICENSE)（Apache-2.0；其中 `hadamard_transform_cuda.cu` 文件头保留 Meta 2024 BSD-3-Clause 版权声明）完整归档于 `evidence/upstream/vllm/`。

## 论文记录与阅读笔记

1. **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** — Tim Dettmers、Mike Lewis、Younes Belkada、Luke Zettlemoyer；NeurIPS 2022，`arXiv:2208.07339`（v1 `2022-08-15`，v2 `2022-11-10`），访问日期 `2026-12-02`：[https://arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)。
2. **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models** — Guangxuan Xiao、Ji Lin、Mickael Seznec、Hao Wu、Julien Demouth、Song Han；ICML 2023，`arXiv:2211.10438`（v1 `2022-11-18`，v7 `2024-03-29`），访问日期 `2026-12-02`：[https://arxiv.org/abs/2211.10438](https://arxiv.org/abs/2211.10438)。
3. **QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs** — Saleh Ashkboos、Amirkeivan Mohtashami、Maximilian L. Croci、Bo Li、Pashmina Cameron、Martin Jaggi、Dan Alistarh、Torsten Hoefler、James Hensman；NeurIPS 2024，`arXiv:2404.00456`（v1 `2024-03-30`，v2 `2024-10-29`），访问日期 `2026-12-02`：[https://arxiv.org/abs/2404.00456](https://arxiv.org/abs/2404.00456)。
4. **SpinQuant: LLM Quantization with Learned Rotations** — Zechun Liu、Changsheng Zhao、Igor Fedorov、Bilge Soran、Dhruv Choudhary、Raghuraman Krishnamoorthi、Vikas Chandra、Yuandong Tian、Tijmen Blankevoort；ICLR 2025，`arXiv:2405.16406`（v1 `2024-05-26`，v4 `2025-02-20`），访问日期 `2026-12-02`：[https://arxiv.org/abs/2405.16406](https://arxiv.org/abs/2405.16406)。

四篇论文的章节／公式对照、前提假设与 vLLM 差异详见本地阅读笔记 [evidence/paper-notes.md](evidence/paper-notes.md)。未在仓库内复制原始论文 PDF。

## 可复现证据

- **图源**：[figures/outlier-mitigation.mmd](figures/outlier-mitigation.mmd)
- **练习、参考答案与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/README.md](code/README.md)
- **执行输出与静态检查日志**：
  - 单元测试普通模式（`-W error`）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)（15 项通过）
  - 单元测试 `-O` 优化模式（`-W error`）：[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)（15 项通过）
  - Ruff lint、格式检查与 `mypy --strict`：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - CPU 合成实验 CLI 日志与完整 JSON：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- **文件完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
