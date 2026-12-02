# 参考资料与证据

主题：W4A16 仅权重量化何时能提速，GPTQ 与 AWQ 在降低量化误差上有什么本质区别？
检索与核验时间：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 算术强度与 Roofline 带宽／算力两段上限及拐点 $P/B$ 定义 | Samuel Williams 等，*Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*，`UCB/EECS-2008-134`（2008），§3、Figure 1；及前置 [02.01](../../02-gpu-and-kernels/01-roofline-basics/README.md) | [paper-notes.md](evidence/paper-notes.md)；[answers.py](code/answers.py) | 理想单次访存解析估算，不包含真实缓存命中、启动开销与 GPU 实测 |
| S2 | GPTQ 逐层二次重构目标 $\|WX - \hat{W}X\|_2^2$、Hessian $H = 2 X X^\top$、1% 对角阻尼、OBQ 补偿 $\delta_F$ 与 Cholesky 延迟分块 Algorithm 1 | Elias Frantar 等，*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*，ICLR 2023，`arXiv:2210.17323v2`（2023-03-22），§3.1—3.4、Eq. 1—3、Algorithm 1 | [paper-notes.md](evidence/paper-notes.md)；[answers.py](code/answers.py) | 算法推导与小规模 CPU 合成验证，未复现 OPT-175B／BLOOM 全模型 GPU PPL |
| S3 | AWQ 约 0.1%—1% 显著通道由激活幅值而非权重幅值决定、等价缩放误差比 $\frac{\Delta'}{\Delta \cdot s}$ 及 $s = s_X^\alpha$（`grid_size = 20`）一维网格搜索 | Ji Lin 等，*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*，MLSys 2024 Best Paper，`arXiv:2306.00978v6`（2026-04-25），§3.1—3.2、Eq. 1—5、§4 | [paper-notes.md](evidence/paper-notes.md)；[answers.py](code/answers.py) | 聚焦一维缩放主干，未实现原论文第二阶段的组级权重截断搜索与整网算子吸收 |
| S4 | vLLM `AutoGPTQConfig` 仅支持对称量化（`uint4b8`／`uint8b128`）、沿输入维 `packed_dim=0` 打包且对 Marlin 传 `zero_points=False` | vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[auto_gptq.py#L104-L167](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_gptq.py#L104-L167)、[L362-L468](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_gptq.py#L362-L468) | [auto_gptq_snippets.py](evidence/upstream/vllm/auto_gptq_snippets.py)；[source-manifest.json](evidence/source-manifest.json) | 严格对应固定 `origin/main` 快照，不外推至已移除或更早的稳定发行版 |
| S5 | vLLM 当前 `main` 显式拒绝 `desc_act=True`（`group_size != -1`）并丢弃 `.g_idx`，要求使用静态激活排序或 `desc_act=False` | vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[gptq_utils.py#L23-L50](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/gptq_utils.py#L23-L50)、[base_config.py#L266-L271](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/base_config.py#L266-L271) | [gptq_utils_snippets.py](evidence/upstream/vllm/gptq_utils_snippets.py)；[base_config_g_idx_snippet.py](evidence/upstream/vllm/base_config_g_idx_snippet.py) | 适用于该固定提交；历史旧版 vLLM 曾包含 `g_idx` 支持路径 |
| S6 | vLLM AWQ 沿输出维 `packed_dim=1` 交错打包（`_REVERSE_AWQ_PACK_ORDER = [0,4,1,5,2,6,3,7]`），Marlin 路径加载后重排为标准布局；非 Marlin 路径在 `num_tokens >= 256` 退回先反量化再 `torch.matmul` | vLLM `16463f0f386fe6260fb6c0c037f28f687c8a122b`，[auto_awq.py#L74-L174](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L74-L174)、[L442-L535](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L442-L535)、[L880-L912](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/auto_awq.py#L880-L912)、[marlin.py#L29-L141](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L29-L141)、[marlin_utils.py#L32](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L32) | [auto_awq_snippets.py](evidence/upstream/vllm/auto_awq_snippets.py)；[marlin_snippets.py](evidence/upstream/vllm/marlin_snippets.py)；[marlin_utils_snippet.py](evidence/upstream/vllm/marlin_utils_snippet.py) | 源码静态核验，未在本机 CPU 环境编译或执行 CUDA／Triton kernel |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（本地 `.cache/upstream/vllm` 浅克隆只读读取，未改动缓存状态）
- **核验分支与完整 commit SHA**：`origin/main`，`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02T14:22:14+08:00`）
- **稳定版本／tag 关系**：该浅克隆未携带 tag 指向此 commit，正文全部源码描述均明确标注为 `origin/main` 快照行为，未将其冒充为历史稳定发行版默认行为
- **核验文件与关键符号**：
  - `vllm/model_executor/layers/quantization/auto_gptq.py`：`AutoGPTQConfig`、`AutoGPTQLinearMethod.create_weights`、`process_weights_after_loading`、`apply`
  - `vllm/model_executor/layers/quantization/auto_awq.py`：`_REVERSE_AWQ_PACK_ORDER`、`_convert_awq_to_standard_format`、`AutoAWQConfig`、`AutoAWQMarlinLinearMethod`、`AutoAWQLinearMethod.apply`
  - `vllm/model_executor/layers/quantization/utils/gptq_utils.py`：`normalize_and_validate_gptq_desc_act`
  - `vllm/model_executor/layers/quantization/base_config.py`：`QuantizationConfig.get_checkpoint_weight_mapper`
  - `vllm/model_executor/kernels/linear/mixed_precision/marlin.py`：`MarlinLinearKernel.can_implement`、`process_weights_after_loading`
  - `vllm/model_executor/layers/quantization/utils/marlin_utils.py`：`MARLIN_SUPPORTED_GROUP_SIZES`
- **本地归档与许可证**：6 份原文节选与完整 Apache-2.0 [LICENSE](evidence/upstream/vllm/LICENSE) 均保存在 `evidence/upstream/vllm/`，逐文件原始 SHA-256 与永久链接清单见 [source-manifest.json](evidence/source-manifest.json)。

## 论文记录与阅读笔记

1. **GPTQ**：Elias Frantar、Saleh Ashkboos、Torsten Hoefler、Dan Alistarh，*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*，ICLR 2023。首次提交 `2022-10-31`（v1），ICLR 修订版 v2（`2023-03-22`），`arXiv:2210.17323`（<https://arxiv.org/abs/2210.17323>）。访问日期：`2026-12-02`。核对范围：§3.1—3.4、Eq. 1—3、Algorithm 1 与 §4 阻尼／校准设置。
2. **AWQ**：Ji Lin、Jiaming Tang、Haotian Tang、Shang Yang、Xingyu Dang、Song Han，*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*，MLSys 2024 Best Paper Award。首次提交 `2023-06-01`（v1），最新修订 v6（`2026-04-25`），`arXiv:2306.00978`（<https://arxiv.org/abs/2306.00978>）。访问日期：`2026-12-02`。核对范围：§3.1—3.2、Eq. 1—5 与 §4 `grid_size = 20` 设定。
3. **Roofline 参考框架**：Samuel Williams、Andrew Waterman、David Patterson，*Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*，`UCB/EECS-2008-134`（2008），§3、Figure 1（<https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf>）。

完整符号解释、推导步骤与论文—实现差异记录于自写笔记 [evidence/paper-notes.md](evidence/paper-notes.md)；因版权与仓库精简原则未整篇复制论文 PDF。

## 可复现证据

- **运行环境**：Python `3.12.16`（`/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3`）、NumPy `2.5.4`、Ruff `0.17.3`、Mypy `2.4.1`、`macOS-27.0-arm64-arm-64bit`（纯 CPU）。
- **验证与回归证据**：
  - 修复前分块边界回归日志：[gptq-block-boundary-before-fix.txt](evidence/runs/gptq-block-boundary-before-fix.txt)
  - 静态检查、格式与严格类型核验：[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)
  - 单元测试（普通模式与 `-O` 模式，21 项全通过）：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 确定性 CPU 数值报告与 CLI 输出：[results.json](evidence/runs/cpu/results.json)、[cli.txt](evidence/runs/cli.txt)
- **文件完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)。
