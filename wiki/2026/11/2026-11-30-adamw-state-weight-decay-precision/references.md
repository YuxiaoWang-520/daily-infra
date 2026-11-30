# 参考资料与证据

主题：AdamW 的更新状态、解耦衰减与存储精度。源码获取时间：2026-11-30T11:03:29+08:00，网页访问和原始论文阅读于同日进行。

## 关键论断与来源

| 编号 | 论断 | 一手定位 | 本地归档 | 范围 |
| --- | --- | --- | --- | --- |
| S1 | 一阶／二阶原始矩、偏差修正、epsilon 位置 | [Adam v9 PDF，第 2 页 Algorithm 1、§2、§3](https://arxiv.org/pdf/1412.6980v9) | [论文笔记](evidence/paper-notes.md)、[PDF 摘要与视觉核对](evidence/adam-pdf-metadata.json) | 原算法机制；没有复现论文训练结果 |
| S2 | L2 与解耦衰减区别、lambda 参数化 | [AdamW v3 §2、Algorithm 2、Proposition 1／2](https://arxiv.org/html/1711.05101v3#S2) | [论文笔记](evidence/paper-notes.md) | 明确论文 eta*lambda 与库 lr*lambda 的对应 |
| S3 | AdamW 类的解耦标记 | 固定 main adamw.py L20—56 | [构造器片段](evidence/upstream/pytorch/main-adamw.py-L20-L56.txt) | 普通类，无 custom／fused 实验 |
| S4 | 缺失梯度过滤、延迟状态及 dtype | 固定 main adam.py L140—191、216—273 | [初始化片段](evidence/upstream/pytorch/main-adam.py-L140-L191.txt)、[step](evidence/upstream/pytorch/main-adam.py-L216-L273.txt) | 逐参数参与计数，不是 batch 总数 |
| S5 | 衰减、m／v、偏差修正与更新 | 固定 main adam.py L393—430、453—478、530—547 | [清单和导读](evidence/source-manifest.json)、[源码笔记](evidence/source-notes.md) | 普通单 Tensor、实数、非可微路径 |
| S6 | None 与清零差别 | [zero_grad 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)、optimizer.py L1109—1156 | [官方笔记](evidence/official-notes.md)、[真实输出](evidence/runs/cpu/results.json) | 普通 AdamW CPU 对照 |
| S7 | foreach 中间结果与专用低精度状态路径 | [AdamW 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)、[functional 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.optim.adamw.adamw_function.html) | [官方笔记](evidence/official-notes.md)、固定片段 | 只核对支持条件，没有 CUDA／性能验收 |
| S8 | 小更新丢失、完整状态与权重恢复不同 | 本篇合成算法模型及实际 CPU optimizer | [完整实现](code/runtime_demo.py)、[真实结果](evidence/runs/cpu/results.json)、[测试](code/test_answers.py) | 无模型前向／反向、收敛或磁盘崩溃结论 |

## 当前实现与实际获取

官方仓库 [pytorch/pytorch](https://github.com/pytorch/pytorch)，默认分支 main，实际 fetch 后固定 `b092b64cfdac8860cb1979526c38b3e61e0cc797`。当日最新稳定 release 为 `v2.15.0`（2026-10-28T17:09:49Z），tag commit 为 `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。

[获取记录](evidence/source-update.json) 保存命令、结果和缓存 checkout 的保留情况；[源码清单](evidence/source-manifest.json) 保存原路径、行号、全文件与片段摘要、固定 permalink。10 个相关片段附 [完整官方 LICENSE](evidence/upstream/pytorch/LICENSE)。adamw.py／adam.py 在 main 和稳定 tag 全文件一致，optimizer.py 全文件不同。

本机运行包为 PyTorch 2.15.0，build `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`，不是重新构建上述源码。所有实际测试显式使用 CPU 和普通 optimizer，flags 在输出中记录。

## 论文与网页归档

Adam 为 Kingma、Ba 的原始论文，首次 2014-12-22，本次固定 v9（2017-01-30）。实际读取 Algorithm 1、§2、§3；算法所在第 2 页用现有工具渲染并视觉核对，原 PDF 留在忽略的上游缓存。发布目录保留 SHA256、读取范围和自己的笔记，未再分发整篇 PDF 或页面图像。

AdamW 为 Loshchilov、Hutter 的原始论文，首次 2017-11-14，本次固定 v3（2019-01-04）。实际阅读 §2 的定义、两项命题、Algorithm 2 及解释，未复现经验收益。论文基础算法与当前实现参数化的差异已明确记录。

[官方阅读笔记](evidence/official-notes.md) 和 [检索元数据](evidence/web-research.json) 保存来源、日期和实际检索渠道。Parallel 免费额度 429 后使用现有网页工具继续，一手资料读取成功，不把初始检索失败说成证据缺失。网页没有全文镜像，搜索仅用于定位论文和官方接口。

## 实验、图源与交付

[代码说明](code/README.md) 给出两题、完整答案和运行方式。实际命令、环境、退出码及代码摘要在 [运行清单](evidence/runs/manifest.json)，原始 [stdout](evidence/runs/cli.txt) 与 [严格 JSON](evidence/runs/cpu/results.json) 交叉核对。代码与两轮审查在 [review.md](review.md)。

[图源](figures/adamw-update.mmd) 是自制 Mermaid，表示更新依赖，不是 GPU trace。所有数值是合成输入或明确标注的算术模型，没有内部数据和私有实现。最终交付核验与文件摘要见 [delivery-check.json](evidence/delivery-check.json)、[SHA256SUMS](evidence/SHA256SUMS)。
