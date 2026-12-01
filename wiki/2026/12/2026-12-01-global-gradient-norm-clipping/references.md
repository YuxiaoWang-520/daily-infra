# 参考资料与证据

主题：一次逻辑更新的全局梯度范数、累积窗口与分片裁剪。检索日期：2026-12-01，Asia/Shanghai；机器生成的精确观察时间见 [源码更新记录](evidence/source-update.json) 与 [运行清单](evidence/runs/manifest.json)。

## 关键论断与来源

| 编号 | 论断 | 一手来源与定位 | 本地归档 | 范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 统一按范数缩放梯度 | Pascanu 等，ICML 2013，§3.2、Algorithm 1，PDF 第 6 页 | [论文笔记](evidence/paper-notes.md)、[PDF 元数据与哈希](evidence/paper-pdf-metadata.json) | 采用算法机制；不迁移 RNN 经验结果或阈值 |
| S2 | 返回裁前 norm、原地修改梯度、跳过 `None` | `clip_grad.py::clip_grad_norm_`，main L229—243 | [源码笔记](evidence/source-notes.md)、[片段清单](evidence/source-manifest.json) | 普通本地 Tensor 不自动获得其他进程的梯度 |
| S3 | 系数含 `1e-6`、非有限检查在缩放前 | `_get_total_norm` L120—127、`_clip_grads_with_norm_` L165—191 | 同上；[真实 CPU 报告](evidence/runs/cpu/results.json) | 理想公式与原生浮点行为分开 |
| S4 | 分片归约、未分片坐标只计一次 | FSDP1 `clip_grad_norm_` L1176—1214；helper L2121—2151 | 同上 | 专用方法、根实例、参与 rank、process group 等前提不可省略 |
| S5 | FSDP2 可以通过 DTensor 使用普通裁剪入口 | 官方 FSDP2 教程 Gradient Clipping；DTensor `_NormPartial` 与 norm 策略 | [官方资料笔记](evidence/official-notes.md)、[源码笔记](evidence/source-notes.md) | 本机只实际运行单维 CPU DTensor，没有完整 FSDP 训练 |
| S6 | 累积窗口结束后 unscale 一次再裁剪 | PyTorch 2.15 AMP 示例，Working with Unscaled Gradients、Gradient accumulation | [官方资料笔记](evidence/official-notes.md)、[实际 CPU GradScaler](code/runtime_demo.py) | CPU API 实验不证明 CUDA FP16 性能或多优化器所有路径 |
| S7 | 梯度界不直接限制 AdamW 更新量 | 第 36 篇归档的 Adam／AdamW 原论文与实现；本篇从第一次更新公式推导 | [CPU 实验](code/runtime_demo.py)、[结果](evidence/runs/cpu/results.json) | 无衰减、初始状态全零的明确反例；不是训练效果比较 |
| S8 | 错误计数、错误顺序会改变结果 | 本篇小向量推导与实际本地 Gloo、DTensor、autograd 实验 | [完整答案](code/answers.py)、[分布式答案](code/distributed_demo.py)、[运行输出](evidence/runs/cli.txt) | 不宣称验证复杂混合拓扑或 GPU 性能 |

## 源码记录

- 官方远端：`https://github.com/pytorch/pytorch.git`；实际执行 `git -C .cache/upstream/pytorch fetch --no-tags --depth=1 origin main`。
- 默认分支：通过官方仓库 API 核对为 `main`；本次读取固定在 `c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7`，使用 `git show <commit>:<path>`，未切换或污染缓存工作树。
- 最新稳定发行：GitHub `releases/latest` 返回 `v2.15.0`、`2026-10-28T17:09:49Z`；`commits/v2.15.0` 返回 `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。
- 本机运行构建：PyTorch `2.15.0`，`torch.version.git_version=d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。没有把版本号相同写成提交相同。
- 相关文件：`torch/nn/utils/clip_grad.py`、`torch/distributed/fsdp/fully_sharded_data_parallel.py`、`torch/distributed/tensor/_ops/_math_ops.py`。归档 12 个必要片段，包含两个稳定版对照片段，每项都有全文件和片段 SHA256、起止行、固定 commit 永久链接。
- [主分支与稳定版比较](evidence/source-update.json)：三个文件的全文都不同；AST 比较表明普通 `clip_grad_norm_`、`_clip_grads_with_norm_` 在两版相同，`_get_total_norm` 和 `_NormPartial` 不同。这里只对具体符号作窄范围说明，不由此声称完整训练等价。
- 代码片段保留上游 [LICENSE](evidence/upstream/pytorch/LICENSE)，不是重新授予本仓库对外部论文的版权。

完整固定链接、行号、哈希和本地位置见 [source-manifest.json](evidence/source-manifest.json)。

## 原始论文

Pascanu, R., Mikolov, T., Bengio, Y. **On the difficulty of training recurrent neural networks**，ICML 2013，PMLR 28（3）：1310—1318。[官方论文入口](https://proceedings.mlr.press/v28/pascanu13.html)、[会议版 PDF](https://proceedings.mlr.press/v28/pascanu13.pdf)。

实际阅读 §3.2、Algorithm 1 及相邻讨论，并在本机渲染 PDF 第 6 页核对算法分支与比例。此次使用明确的会议版本，不把检索服务估计的 PDF 发布日期当作论文版本号，也没有声称读完全部实验或附录。PDF 保存在忽略的上游缓存 `.cache/upstream/papers/pascanu13-icml.pdf`，不把整篇受版权保护的论文重复发布进 Git；提交自己的阅读笔记、来源、章节、PDF 哈希和与当前实现的差异，足以核查本篇实际使用的机制。

AdamW 的前置推导、两篇原论文和当前实现已在 [第 36 篇资料](../../11/2026-11-30-adamw-state-weight-decay-precision/references.md) 归档，本篇以明确的单步实际实验复核更新量反例，没有新增关于 AdamW 收敛或性能的外部结论。

## 官方文档

- [PyTorch 2.15 AMP 示例](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)：unscale、累积窗口、裁剪顺序。
- [PyTorch 2.15 FSDP1](https://docs.pytorch.org/docs/2.15/fsdp.html)：专用裁剪接口、`NO_SHARD`、全 rank 参与约束。
- [官方 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)：DTensor 参数与裁剪分派，页面为持续更新教程，不冒充稳定 tag 文档。

本次通过 Parallel 搜索一手来源并定向读取；服务返回的网页缓存获取日期可能早于本次访问，分别保留在 [检索记录](evidence/web-research.json)。实现相关事实以本次 Git fetch 后读取的固定源码为准；自写归纳见 [official-notes.md](evidence/official-notes.md)，不整页复制外部文档。

## 可复现证据

测试先以两项 `NotImplementedError` 形成 [真实失败记录](evidence/runs/red-tests.txt)，再补全代码与有意义的边界测试。最终普通模式和 `-O` 均通过 28 项；Ruff、格式检查与实际 CLI 均退出 0。完整 [命令、代码哈希和输出位置](evidence/runs/manifest.json) 与 [严格 JSON 数值报告](evidence/runs/cpu/results.json) 一并归档。

技术与教学自审、独立 Python 代码审查的真实范围见 [review.md](review.md)。源码字节核验见 [technical-audit.json](evidence/technical-audit.json)，交付检查见 [delivery-check.json](evidence/delivery-check.json)，负载文件哈希见 [SHA256SUMS](evidence/SHA256SUMS)。这些报告不替代缺失的 GPU 或完整 FSDP 实验。
