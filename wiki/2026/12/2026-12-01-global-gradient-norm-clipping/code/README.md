# 代码练习：全局范数与裁剪

本目录提供理想有限实数模型、原生 CPU 对照，以及两个本地 Gloo rank 的实际 DTensor 验证。既有环境需包含 PyTorch；不自动安装或升级依赖。

## 文件与使用

- [exercises.py](exercises.py)：两道题的起始函数，故意保留 `NotImplementedError`，不作为已经实现的答案。
- [answers.py](answers.py)：完整有限实数参考实现。
- [runtime_demo.py](runtime_demo.py)：float64 CPU 的真实裁剪、累积、CPU GradScaler、SGD／AdamW 与非有限值实验。
- [distributed_demo.py](distributed_demo.py)：两个 Gloo 进程，实际运行 scalar AllReduce 与 DTensor 裁剪，验证具体数值。
- [test_answers.py](test_answers.py)：28 项测试，包括极端数值、API 行为与错误顺序反例。
- [run_answers.py](run_answers.py)：导出严格 JSON 报告，已有 `results.json` 时拒绝覆盖。

在本篇目录运行：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p test_answers.py -v
PYTHONDONTWRITEBYTECODE=1 <python> -O -m unittest discover -s code -p test_answers.py -v
<ruff> check code
<ruff> format --check code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/my-gradient-norm-run
```

`<python>` 与 `<ruff>` 使用现有环境的可执行文件。选择不会覆盖已有报告的输出目录。父进程对实验设置 45 秒截止时间，collective 设置 20 秒超时，退出时回收自己创建的子进程；只使用自己的临时 rendezvous 目录。无 Gloo 时标记 `not_run`，真实执行异常会传播，不把失败伪装成跳过。

## 练习一的输入输出契约

`exercise_one(vectors, max_norm)` 返回 `(pre_norm, coefficient, clipped_vectors)`。输入是有限实数坐标的二维 iterable；可以是 generator，每份只可消费一次。阈值有限且非负。参考答案的同义接口是 `clip_l2`，返回不可变 `ClipResult`。

期望用例：

| 输入 | 输出要点 |
| --- | --- |
| `[[3,4]],1` | norm `5`，系数 `0.2`，约 `[0.6,0.8]` |
| `[[3],[4]],1` | 同一 norm、同一系数，保留两片形状 |
| `[[0,0]],0` | norm `0`，系数 `1`，仍为零 |
| `[],1` | norm `0`，空结果 |
| `[[3,4]],0` | 系数 `0`，零梯度 |
| 小于阈值 | 不放大梯度、不修改输入 |

拒绝布尔、NaN、Inf、负阈值，以及不能转换为有限 float 的大整数。内部范数使用 `math.hypot`；例如 `[1e308,1e308]` 可以得到有限范数，而最终范数本身超过 float 范围时抛 `ValueError`。这份有限实数模型不声称所有实数都可无误差表示，也不复刻原生接口对所有非法输入的行为。

原生 PyTorch 的分母有 `1e-6`，所以比较真实梯度与理想值时需使用容差。`native_clip` 返回的 `returned_pre_norm` 是裁剪前的值，`post_norm` 是重新计算的裁后值。

## 练习二的输入输出契约

`exercise_two(microgradients, weights, shards, replicated)` 返回 `(accumulated_gradient, logical_norm)`。这两个返回值对应两个独立的子问题，不要求两组输入属于同一次训练。

`accumulate` 需要至少一行等宽 microgradient，且一行对应一个有限非负权重。允许零宽行、零权重；权重和不要求为 `1`。权重来自用户明确的目标损失，函数不猜测分母。结果或加权计算溢出则抛 `ValueError`。`math.fsum` 降低累加误差，但不承诺支持所有发生中间溢出的抵消情形。

`ownership_norm(shards, replicated)` 的 shard 坐标必须不重叠，replicated 只传一份且与 shard 不重叠；函数不会自动验证不同 rank 的坐标身份。输出是这些唯一坐标的 L2 norm。`[[3],[4]]` 加 `[12]` 得到 `13`；把两个完整 `[3,4]` 当两个 shard 会错误得到 `sqrt(50)`。

## 验证结果与边界

原始 [测试输出](../evidence/runs/unittest.txt)、[优化模式测试](../evidence/runs/unittest-optimized.txt)、[命令与代码哈希](../evidence/runs/manifest.json)、[真实数值报告](../evidence/runs/cpu/results.json) 随文归档。测试模式和 CLI 分开：单元测试不启动两个分布式子进程；CLI 实际启动并对每个 rank 的数值做验收。

CPU GradScaler 对照确实调用了 `torch.amp.GradScaler("cpu")`，不代表运行了 CUDA FP16 前向。Gloo 实验在本机环回地址上成功；运行时出现 hostname 无法解析而退回 loopback 的警告，原文保留在 [CLI 记录](../evidence/runs/cli.txt)，没有修改网卡、认证或应用配置。DTensor 使用单维两进程 CPU mesh，并没有运行 FSDP 包装模型、NCCL 或多机通信。

非有限实验有意产生 Inf／NaN，导出时转为字符串 `"inf"`／`"nan"`，并使用 `allow_nan=False`，避免生成非标准 JSON。若实验中途失败，可能留下本次新建的不完整报告，程序会报错；不完整文件不能作为成功证据，需另选输出目录重跑。
