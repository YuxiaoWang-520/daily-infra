# 原始论文阅读笔记

本次于 2026-11-30 读取两个算法的原始论文，区分论文参数化、当前框架实现与作者自行推导。未复现论文中的网络、数据集、实验性能或泛化收益。

## Adam：A Method for Stochastic Optimization

作者：Diederik P. Kingma、Jimmy Ba。初始提交 2014-12-22，本次固定 arXiv:1412.6980v9（2017-01-30）。[固定 PDF](https://arxiv.org/pdf/1412.6980v9)

HTML v9 页面只提供嵌入 PDF，无法从正文 HTML 读到算法。因此实际读取了原 PDF 第 2 页的 Algorithm 1 和 §2，并用现有 pdftoppm 渲染该页，视觉核对了初始零状态、m／v 递推、两个偏差修正分母以及 epsilon 在平方根外。§3 的初始化偏差解释通过原 PDF 文本继续核对。

自行归纳：m 是梯度移动平均，v 是梯度平方移动平均；它不是减去均值平方后的中心方差。零初始化会压低早期估计，常数梯度下可用等比数列自行推出 m_t=(1-beta1^t)g、v_t=(1-beta2^t)g²。正文的数值例子、显式 None 跳过与有限输入校验是教学构造，不是原论文实验。

原 PDF 放在忽略的上游缓存，文件摘要、渲染命令和视觉检查范围记录于 [adam-pdf-metadata.json](adam-pdf-metadata.json)。发布目录只保留自己的笔记与 provenance，不复制整篇 PDF、页面图像或大段原文。

## AdamW：Decoupled Weight Decay Regularization

作者：Ilya Loshchilov、Frank Hutter。初始提交 2017-11-14，本次固定 arXiv:1711.05101v3（2019-01-04）。[固定 HTML](https://arxiv.org/html/1711.05101v3)

实际阅读：§2、Equation 1、Proposition 1／2、Algorithm 2，以及紧接算法之后对自适应梯度与惩罚项的解释。没有把附录中的 normalized decay 或 warm restart 配方纳入本篇。

自行归纳：耦合 L2 将 lambda*w 加入梯度，随后一起经过 m／v 与归一化；AdamW 把衰减移出这些统计量。适当换算系数后，普通无动量 SGD 的两种写法可以等价；不能把这推广到 Adam。本文没有复述原论文数据集收益作为普遍训练保证。

### 参数化必须与实现对应

Algorithm 2 的自适应更新步长写为 eta_t*alpha，单独的衰减写为 eta_t*lambda_paper。PyTorch 普通 AdamW 采用 lr_t*weight_decay。因此在 lr_t=eta_t*alpha 的对应关系下，要匹配同一个单步收缩，需要 lambda_paper=alpha*lambda_PyTorch。解耦指离开梯度统计，不保证每个库都采用同一个超参数数值或同样的调度方式。

开头的 w=1、g=0、lr=.1、lambda=.1 对照是本文数值例子；学习率列表 [.1,.05,0] 的乘积由固定实现验证。它们不是论文原图、原始数据或收敛实验。

## 当前代码对应与范围

| 论文对象 | 本次固定实现 | 对应或边界 |
| --- | --- | --- |
| Adam 的 m、v 与 bias correction | adam.py 单 Tensor 更新 | 普通实数、非 AMSGrad、不可微、非 capturable 路径 |
| AdamW 的解耦衰减 | AdamW 构造标记；param.mul_(1-lr*weight_decay) | 参数化按上文换算，g 是已计算的目标梯度 |
| 算法中的 t | 该参数状态里的 step | PyTorch 缺失梯度过滤会使不同参数有不同参与次数 |
| 高精度数学更新 | float64 CPU 对照与 BF16 合成写回实验 | 没有 GPU、论文训练结果或收敛复现 |

与上述论文核对的是可信官方 PyTorch 实现，不是声称运行了作者原始图像分类脚本。原文的数学机制、当前实现和本篇简化分别列明。
