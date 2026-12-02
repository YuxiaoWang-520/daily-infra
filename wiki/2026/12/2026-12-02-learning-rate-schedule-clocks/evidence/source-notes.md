# 固定源码阅读笔记

main：`8f68c97f6b51b018dd437e0be5ec0cbf67f37bfe`；稳定 tag `v2.15.0`：`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。每段原始字节、起止行、全文件与片段哈希、永久链接见 [source-manifest.json](source-manifest.json)；保留 [LICENSE](upstream/pytorch/LICENSE)。

## 初始化与第一档学习率

`torch/optim/lr_scheduler.py`：

- L119—135：绑定 optimizer，默认 `last_epoch=-1` 时记录 `initial_lr`。
- L145—180：保存 `base_lrs`、`last_epoch`；为普通 optimizer 调用顺序提供跟踪包装，最后执行 `_initial_step`，再调用一次 `step`。
- L279—301：普通无显式 epoch 参数的路径将 `last_epoch` 加一，调用 `get_lr`，把值写入 optimizer 各参数组，并更新最近计算值。
- L378—395、L461—466：`LambdaLR` 接收函数或函数列表，最终以 `base_lr * lambda(last_epoch)` 计算值。代码没有读取用户数据循环、有效 token 或 GradScaler 的跳步事件。

在本文默认初始化中，构造完索引为 0，第一次使用该索引的学习率。`last_epoch` 的名字不能代替调用方定义进度单位。CPU 小例子使用单个参数组，不能把本例一个 lr 当作多个参数组始终同值。

## 保存配置与加载顺序

- `LRScheduler.state_dict/load_state_dict` L182—199：调度器状态不含 optimizer；加载调度器自身状态不等于恢复 optimizer 参数组的实际 lr。
- `LambdaLR.state_dict/load_state_dict` L397—438：普通 lambda／函数的代码不保存在 state 中，callable 对象另有其状态处理。因此本文单独保存曲线配置并重建同一函数，再加载各状态。
- `torch/optim/optimizer.py` L942—945：官方警告，先构造 scheduler，再加载 optimizer 状态，否则会覆盖已加载的 lr。

CPU 恢复对照保留同一 schedule 配置、参数与 SGD momentum，并真的序列化成可信内存字节，再以 `weights_only=True` 加载；没有读取未知外部文件。错误顺序后，scheduler 报告 `0.2` 而 optimizer 参数组中是 `0.05`；该差异由真实下一次更新确认。

## 普通 AMP 跳步事件的范围

- `torch/amp/grad_scaler.py` L368—378：普通 `_maybe_opt_step` 按 found_inf 决定是否调用 optimizer；返回其返回值或 `None`。不将 `None` 作为通用跳步标识。
- `torch/optim/optimizer.py` L568—578：被包装的 optimizer step 执行后调用注册的 post-hooks，再返回原结果；L631—649 为公开注册接口。

本文非 fused SGD 的 hook 因而能观测本例是否真的进入普通 optimizer step。fused／自定义优化器如果在自身内部判定跳步，该观测不足以代表实际应用了更新；多优化器和分布式一致性仍需对应训练栈事件。本篇没有用 scheduler 的内部 `_opt_called` 作为逐次更新判据。

## 版本对照

三个相关文件全文哈希不同；六个方法 `LRScheduler._initial_step/step/_update_lr` 与 `LambdaLR.state_dict/load_state_dict/get_lr` 在 main 和稳定 tag 的 AST 相同。另归档稳定版 `_initial_step` 和 `LambdaLR.get_lr` 供定位。此比较不涵盖所有依赖或运行后端，不能把本机安装构建当成源码 main 或稳定 tag 的完全相同二进制。

缓存 checkout 始终保持原 SHA，实际通过 `git show <full SHA>:<path>` 读取内容；源更新记录保留浅 fetch 的 forced-update 提示和官方 API 核验结果，未将其隐藏或误写成目标 Wiki 仓库的 force push。
