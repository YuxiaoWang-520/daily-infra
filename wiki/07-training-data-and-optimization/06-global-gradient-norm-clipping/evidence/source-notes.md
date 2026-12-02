# 固定源码阅读笔记

主分支 commit：`c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7`；稳定 tag `v2.15.0`：`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`。全部精确路径、起止行、永久链接、片段和全文件 SHA256 见 [source-manifest.json](source-manifest.json)；保留 [上游许可证](upstream/pytorch/LICENSE)。

## 1. 普通梯度如何求 norm 和缩放

`torch/nn/utils/clip_grad.py`：

- L229—243：参数 iterable 转成 list，收集非 `None` 梯度；先求 norm，再缩放，最后返回先前求得的 norm。调用者传入重复参数会造成重复计数，入口没有替调用者确定逻辑坐标身份。
- L84—127：按 device／dtype 分组，使用 foreach 或 `linalg.vector_norm` 求每个梯度张量范数，再 stack 求 norm-of-norms；`error_if_nonfinite=True` 在此检查并抛异常，发生在梯度缩放之前。
- L165—191：读取各 `.grad`，系数 `max_norm/(total_norm+1e-6)`，只 clamp 最大值至 `1`，批量或逐张量原地乘。本文的教学接口主动拒绝负阈值、布尔、非有限输入，不把这份更窄的输入契约冒充原生 API 的非法输入政策。
- L49—55：main helper 有可选 `dtype`；稳定版 L49—57 的签名没有。公开 `clip_grad_norm_` 在本次两版 AST 相同，调用 helper 时未传 `dtype`。不能据 main helper 的能力给本机公开入口编造新参数。

本机 float64 CPU slow／foreach 两条小张量路径实测一致；不声称所有 device／dtype／形状的所有路径逐位等价。

## 2. FSDP1 为什么不重复统计未分片参数

`torch/distributed/fsdp/fully_sharded_data_parallel.py`：

- L1083—1117：方法签名、norm 定义及全 rank 参与约束。
- L1126—1166：所有 handle 都不分片时使用普通路径；否则区分 sharded、nonsharded 参数，并用集合避免重复加入。
- L1176—1214：计算两种局部范数。有限 p-norm 的 sharded norm 先取 p 次方并在 `self.process_group` 中求和，然后只加一次 nonsharded 的 p 次方，取根后计算共同裁剪系数；无穷范数是另一个 MAX 分支，不套 L2 的 SUM 公式。
- L2121—2151：过滤 `None` 梯度，局部 norm 使用 FP32。本文没有运行这个 FSDP1 方法，只通过当前固定源码与官方 2.15 文档核对其规则。

本篇的混合布局 `[3]`、`[4]` 加复制 `[12]` 是该计数原则的简单推导与 Gloo 对照，不声称模拟完整 FSDP 训练调度。

## 3. DTensor 为什么可以用相同入口

`torch/distributed/tensor/_ops/_math_ops.py`：

- L978—1021：`linalg_vector_norm` 与 `_foreach_norm` 的 DTensor 策略注册。归约的维度和布局决定是否形成 norm 的部分结果，不能把所有张量都视为本地普通 Tensor。
- L63—118：`_NormPartial` 记录 p-norm 部分结果；重新分发成完整结果时，先取 p 次方、归约，再取 p 次根。今天 main 对低精度变换还描述 FP32 中间处理；这不意味着所有 dtype 的本地 norm 都自动提升，也不证明稳定 tag 中该类与 main 一样。

本机实验构造 `DTensor.from_local`，显式声明全局 shape、stride 和 `Shard(0)`，通过普通 `clip_grad_norm_` 求得全局 norm，并让两个 rank 检查完整结果。本机构建不是今天 main，运行证据与源码观察各自标记。

## 4. 版本比较的实际结论

三个完整文件的哈希均不同。另以 AST 比较具体符号：普通 `clip_grad_norm_`、`_clip_grads_with_norm_` 相同，`_get_total_norm`、`_NormPartial` 不同。AST 相同只说明该符号在两份源码里的语法结构相同，不证明其依赖、后端或整体行为完全相同。未比较所有 FSDP 分支，也未编译运行任一源码 checkout。
