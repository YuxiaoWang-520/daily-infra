# 官方文档阅读笔记

访问日期：2026-12-02，Asia/Shanghai。下面是自己的归纳，不整页复制外部文档。网页缓存日期与访问日期分开记录在 [web-research.json](web-research.json)。

## 更新后调度，单位由调用方定义

[PyTorch 2.15 torch.optim：How to adjust learning rate](https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate) 的示例先更新 optimizer，再调用 scheduler；文档说明反过来可能跳过第一档。示例有按 epoch 调用的组织方式，但调度器不会自动读取 epoch 的数据长度。

本文选择按实际普通 optimizer 调用前进的 LambdaLR，并用显式计数解释其他政策。调用方若按 token 预算调度，需要正确的全局计数与明确实现；不是所有 `scheduler.step()` 都接受“累计 token”这个含义。`ReduceLROnPlateau` 等指标接口也不直接属于本篇简单计数模型。

## 先初始化 scheduler，再加载 optimizer

[PyTorch 2.15 Optimizer.load_state_dict](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html) 明确提醒加载顺序，示例先创建调度器、恢复其状态，再加载 optimizer 状态。本文用固定小模型的下一次更新检验原因，没有只凭日志中的 last_epoch 判断恢复成功。

本篇的 `LambdaLR` 还需要重建函数与配置。调度器 state 和 optimizer state 不是同一个对象，lambda 的普通函数实现也不会自动变成可恢复的业务配置。实际实验保存了这些不同部分，在可信内存中完成往返。

## 验证边界

[PyTorch main LRScheduler 文档](https://docs.pytorch.org/docs/main/generated/torch.optim.lr_scheduler.LRScheduler.html) 用于辅助定位初始化、状态和接口；具体实现则引用今天固定 commit。没有把持续更新 main 文档作为稳定 tag 的版本证明。

本篇真正运行的是单参数组、普通非 fused CPU SGD／LambdaLR 和 CPU GradScaler，没有运行 CUDA FP16、多优化器、分布式 token 汇总或完整训练恢复。公开 post-hook 的本例观测范围与通用后端事件需求分开。性能与训练质量均未测量。
