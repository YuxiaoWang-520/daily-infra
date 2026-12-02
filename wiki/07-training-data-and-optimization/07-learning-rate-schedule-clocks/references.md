# 参考资料与证据

主题：学习率曲线的进度单位、warmup、AMP 跳步和状态恢复。访问日期：2026-12-02，Asia/Shanghai；实际时间、版本和命令见 [源码更新](evidence/source-update.json) 与 [运行清单](evidence/runs/manifest.json)。

## 关键论断与来源

| 编号 | 论断 | 一手来源与定位 | 本地归档 | 证据边界 |
| --- | --- | --- | --- | --- |
| S1 | 大 batch SGD 线性缩放的近似条件，初期逐渐升温 | Goyal 等，arXiv `1706.02677v2`，§2.1—2.2 | [论文笔记](evidence/paper-notes.md) | 不自动推广成 AdamW 的缩放规则，不引用其吞吐作为本篇实测 |
| S2 | Transformer 的线性 warmup＋逆平方根曲线及峰值 | Vaswani 等，`1706.03762v7`，§5.3、公式（3） | 同上；[解析答案](code/answers.py) | 正的 1 起始索引；与本文独立峰值余弦方案分开 |
| S3 | 余弦段的端点与重启语义 | Loshchilov、Hutter，SGDR `1608.03983v5`，§3、公式（5） | 同上 | 本篇只采用单段余弦，不实现 SGDR 重启 |
| S4 | 调度器初始化已经设置初始 lr，更新后调用准备下一档 | PyTorch `lr_scheduler.py`，`LRScheduler.__init__`、`_initial_step`、`_update_lr`、`LambdaLR.get_lr` | [源码笔记](evidence/source-notes.md)、[片段清单](evidence/source-manifest.json) | 默认初始化、普通 LambdaLR；调用频率由调用方决定 |
| S5 | 普通 AMP 的跳步与返回值，公开 step hook 的观测范围 | `grad_scaler.py::_maybe_opt_step`；`optimizer.py::profile_hook_step` | 同上；[CPU 对照](evidence/runs/cpu/results.json) | 一个普通非 fused SGD；不推广到内部自行跳步的 fused／自定义优化器 |
| S6 | 函数式 LambdaLR 不能只靠 scheduler state 恢复；先初始化 scheduler 再加载 optimizer | `LambdaLR.state_dict/load_state_dict`；官方 optimizer 加载警告 | [官方笔记](evidence/official-notes.md)、[可信序列化实验](code/runtime_demo.py) | 不声称完整训练的数据、RNG、AMP 或分布式状态都已恢复 |
| S7 | 三种进度、损失位置与并行副本不能重复统计 | 本篇显式的计数政策、前置第 34、35、37 篇的归档机制 | [Counters 完整答案](code/answers.py)、[合成计数结果](evidence/runs/cpu/results.json) | 未运行分布式 token 归约；不宣称存在适合所有拓扑的 world-size 公式 |

## 源码版本与获取

- 官方远端：`https://github.com/pytorch/pytorch.git`，默认分支通过 GitHub API 核验为 `main`。
- 实际执行：`git -C .cache/upstream/pytorch fetch --no-tags --depth=1 origin main`；本次固定 `8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe`，官方 `commits/main` API 返回同一 SHA。
- 缓存采用浅历史；本次 fetch 对忽略缓存的远端跟踪引用显示 forced update。读取固定 SHA 即可核验内容，保留原缓存 checkout 和干净工作树，没有 reset、清理或 force push。该事件不是目标 Wiki 仓库的历史改写。
- 最新稳定发行 API 返回 `v2.15.0`，发布于 `2026-10-28T17:09:49Z`；`commits/v2.15.0` 对应 `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。
- 实际安装构建：PyTorch `2.15.0`，`d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`；Python `3.12.16`，macOS arm64 CPU。没有编译运行源码 checkout。
- 三个相关文件：`torch/optim/lr_scheduler.py`、`torch/optim/optimizer.py`、`torch/amp/grad_scaler.py`。main 与稳定 tag 的全文件哈希均不同；选取的六个 scheduler 方法 AST 相同。比较范围及哈希记录在 [source-update.json](evidence/source-update.json)，不据局部相同推断所有后端等价。
- 归档 13 个必要源码片段和上游 [LICENSE](evidence/upstream/pytorch/LICENSE)。每段保留来源、完整 SHA、原始行范围、全文件／片段 SHA256 和固定永久链接，详见 [source-manifest.json](evidence/source-manifest.json)。

## 原始论文与实际阅读范围

1. **Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour**，Priya Goyal 等。首次提交 `2017-06-08`，此次阅读 v2（`2018-04-30` 修订），`arXiv:1706.02677`。实际阅读 §2.1 的线性缩放解释与 §2.2 的 constant／gradual warmup；[原始论文 HTML](https://arxiv.org/html/1706.02677v2)、[版本页](https://arxiv.org/abs/1706.02677)。
2. **Attention Is All You Need**，Ashish Vaswani 等。首次提交 `2017-06-12`，此次阅读 v7（`2023-08-02` 修订），`arXiv:1706.03762`。实际阅读 §5.3、公式（3）及周边优化器配置；[原始论文 HTML](https://arxiv.org/html/1706.03762v7)、[版本页](https://arxiv.org/abs/1706.03762)。未把 2023 修订日期写成该工作的首次发表时间。
3. **SGDR: Stochastic Gradient Descent with Warm Restarts**，Ilya Loshchilov、Frank Hutter。首次提交 `2016-08-13`，此次阅读 v5（`2017-05-03` 修订），ICLR 2017。实际阅读 §3、公式（5）的余弦段和 restart 说明；[原始论文 HTML](https://arxiv.org/html/1608.03983v5)、[版本页](https://arxiv.org/abs/1608.03983)。没有把 warm restart 当成 warmup。

此次使用可直接定位版本的原始论文 HTML，保存自己的符号解释、推导与实现对照 [paper-notes.md](evidence/paper-notes.md)，没有把整篇论文重新复制到 Git，也没有声称读完或复现全部实验。源码、笔记、练习和真实结果共同构成证据，不只留外部链接。

## 官方文档

- [PyTorch 2.15 torch.optim：How to adjust learning rate](https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate)：更新后调度、不同调用频率和旧顺序会跳过第一档。
- [PyTorch 2.15 Optimizer.load_state_dict](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html)：先初始化 scheduler，再加载 optimizer 状态及官方示例。
- [PyTorch main LRScheduler](https://docs.pytorch.org/docs/main/generated/torch.optim.lr_scheduler.LRScheduler.html)：状态和接口说明，属于主分支文档，不冒充稳定版。

Parallel 的检索／提取 ID、网页缓存取得日期、URL 和服务结果见 [web-research.json](evidence/web-research.json)。缓存日期可能早于访问日期；实现事实以今天真实 fetch 的固定源码和本机实际执行为准。自写归纳见 [official-notes.md](evidence/official-notes.md)。二手检索结果仅用于发现来源，未用于支持技术结论。

## 可复现记录

两项起始测试在 stub 上真实失败；之后又通过专门测试复现了四种不可能恢复计数被接受的缺口，并修复校验。[初始失败](evidence/runs/red-tests.txt)、[计数回归的失败证据](evidence/runs/counter-validation-before-fix.txt)。

最终普通／`-O` 均通过 28 项测试，Ruff、格式检查、实际 CPU CLI 均退出 0。[运行清单与代码 SHA256](evidence/runs/manifest.json)、[真实数值报告](evidence/runs/cpu/results.json)。代码审查与两轮内容自审见 [review.md](review.md)；固定源码和数值一致性见 [technical-audit.json](evidence/technical-audit.json)，归档交付见 [delivery-check.json](evidence/delivery-check.json)，文件哈希见 [SHA256SUMS](evidence/SHA256SUMS)。
