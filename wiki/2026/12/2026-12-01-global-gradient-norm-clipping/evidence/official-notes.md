# 官方资料阅读笔记

访问日期：2026-12-01，Asia/Shanghai。下面是自己的归纳；具体搜索与提取 ID、URL、服务缓存获取日见 [web-research.json](web-research.json)。未将网页发布日期估计值当作本次代码版本。

## AMP：裁剪必须看恢复后的梯度

资料：[PyTorch 2.15 AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)，Working with Unscaled Gradients、Gradient clipping、Gradient accumulation。

`scale(loss).backward()` 产生缩放过的梯度，检查或修改 `.grad` 前要恢复其原始尺度。`unscale_(optimizer)` 只处理该优化器持有的参数；每个优化器一次 step 前只调用一次，而且等其累积窗口完成后再做。累积中的 scale 保持一致，更新 scale／溢出跳步以有效批次为粒度。正确顺序不能由裁剪函数代为猜测。

官方示例的 CUDA 训练接入不是本篇已经运行的训练；本文改用真实 CPU GradScaler 的固定数值例子验证顺序差别。非有限策略也分开：`error_if_nonfinite=True` 会抛异常，不能同时声称该控制流继续执行默认跳步。

## FSDP1：不是普通 Tensor 局部裁剪

资料：[PyTorch 2.15 FSDP](https://docs.pytorch.org/docs/2.15/fsdp.html)，`FullyShardedDataParallel.clip_grad_norm_`。

分片策略至少存在一处时，应使用对应方法，以处理梯度跨 rank 分布。所有实例都是 `NO_SHARD` 时，允许普通 `torch.nn.utils` 路径。文档要求所有相关 rank 参与，因为方法有 collective；返回 dtype 由参与梯度类型提升规则影响。源码进一步显示局部求 norm 的 helper 使用 FP32，本文没有把返回 dtype 和累计 dtype 混为一谈。

## FSDP2：布局改变普通入口的执行

资料：[官方 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)，Model Initialization、Gradient Clipping and Optimizer with DTensor。

`fully_shard` 以 DTensor 表示分片参数，优化器应在分片后构建；教程使用普通裁剪函数，让 DTensor 的算子分派依据布局处理通信、保持逻辑张量语义。该教程持续更新，本文以当日固定源码核对机制，不把它标成与稳定 tag 完全一致。

本篇真实两进程 DTensor 小实验支持单维、float64 CPU、`Shard(0)` 的具体行为。它没有覆盖完整 FSDP2 包装模型、混合 dtype、自定义 mesh、所有 foreach 路径、CUDA／NCCL 或多机系统。不能把对照中为验收而调用的 `full_tensor()` 说成训练必需的数据搬运。
