# 原始论文阅读笔记

访问日期：2026-12-01，Asia/Shanghai。来源是 PMLR 发布的 ICML 2013 会议版，不混用 arXiv 修订号。

## 实际读取范围

[官方入口](https://proceedings.mlr.press/v28/pascanu13.html) 确认作者 Pascanu、Mikolov、Bengio 与会议页码；Parallel 定向提取 [原始 PDF](https://proceedings.mlr.press/v28/pascanu13.pdf) 的 §3.2、Algorithm 1 和相邻解释。随后下载 PDF，使用现有 `pdftoppm` 渲染第 6 页并视觉核对：左栏确有 §3.2 与 Algorithm 1，分支是梯度范数达到阈值后，将整份梯度乘以“阈值／范数”。右栏另有梯度消失的正则化讨论；本篇没有把它并入裁剪算法。

## 推导到本文的连接

1. 算法先计算目标函数对整组参数的梯度，再比较其范数与阈值。阈值作用于同一份向量，不是各分片各自的标量上限。
2. 超过阈值时用共同正比例缩放，保留下降方向；这与逐坐标截断或各层独立裁剪不同。
3. 本篇把向量元素拆为参数张量、分片和副本。唯一坐标的平方和是存储布局不改变逻辑 L2 范数的数学推导，不是声称原论文研究了现代 FSDP。
4. 算法引入阈值这一超参数；论文讨论以历史梯度规模作参考，但本文不照搬其 RNN 实验范围作为大模型推荐值。

## 与 PyTorch 的差异和边界

论文算法是理想实数表达；本次 PyTorch 使用 `C/(G+1e-6)` 并 clamp 到最大 `1`，还包含多张量调度、非有限检查和分布式布局处理。浮点舍入、dtype、epsilon、归约顺序都是实现层的额外条件。正文区分理想手算与本机真实结果。

论文的动机和实验围绕 RNN 中梯度爆炸与消失；本篇不从那些结果推导 Transformer 训练质量、不声称裁剪解决梯度消失、不声称通用收敛保证。AdamW 的更新量反例来自前置文章公式与本篇实际 CPU 对照，而非此文的 RNN 实验。

## 原始文件与归档

原始 PDF 缓存：`.cache/upstream/papers/pascanu13-icml.pdf`；字节数 `642584`；SHA256 `d786c18c0e1ed58aee30ce78b5163a9f771978c3146b68737528e1cda6ac1e74`。视觉检查命令采用 `pdftoppm -f 6 -singlefile -scale-to 1600 -png`，生成的 PNG 在忽略缓存中。本篇没有保存整篇 PDF 到 Git；保留自写笔记和 [元数据](paper-pdf-metadata.json)。仅 Algorithm 1 及相关段落被用于本篇，不宣称完成了整篇复现实验。
