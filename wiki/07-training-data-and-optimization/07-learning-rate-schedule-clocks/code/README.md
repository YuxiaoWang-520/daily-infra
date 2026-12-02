# 代码练习：学习率曲线与进度单位

本目录提供不依赖 PyTorch 的曲线／计数参考答案，以及真实 PyTorch CPU 的顺序、AMP 跳步与恢复对照。使用既有环境，不安装或升级依赖。

## 文件与运行

- [exercises.py](exercises.py)：两道起始题，`NotImplementedError` 是留给读者的 stub。
- [answers.py](answers.py)：不可变 `Schedule`、`Counters` 和原始 Transformer 公式。
- [runtime_demo.py](runtime_demo.py)：真实 CPU `LambdaLR`、普通非 fused SGD、CPU GradScaler、可信内存 checkpoint 对照。
- [test_answers.py](test_answers.py)：28 项测试，包含索引边界、计数一致性与真实 API 反例。
- [run_answers.py](run_answers.py)：严格 JSON 报告导出，拒绝覆盖已有 `results.json`。

在本篇目录运行：

```bash
PYTHONDONTWRITEBYTECODE=1 <python> -m unittest discover -s code -p test_answers.py -v
PYTHONDONTWRITEBYTECODE=1 <python> -O -m unittest discover -s code -p test_answers.py -v
<ruff> check code
<ruff> format --check code
PYTHONDONTWRITEBYTECODE=1 <python> code/run_answers.py --output-dir /tmp/my-lr-clock-run
```

`<python>`、`<ruff>` 使用现有环境的可执行文件；无需创建环境或修改配置。报告若中途失败，可能留下本次新建的不完整文件，不能用它宣称通过；另选输出目录重新执行。程序不会覆盖已有报告。

## 练习一契约

`exercise_one(completed,warmup,total,peak_lr,start_factor,min_lr)` 返回更新前该进度可用的学习率。`completed`、`warmup`、`total` 必须为非负整数且不是布尔，要求 `total>warmup`。峰值有限且为正，起始比例在 `[0,1]`，衰减终值在 `[0,peak_lr]`。终值只约束衰减段，不要求整个曲线都不低于它。

`Schedule.lr_at` 实现同一契约，初始点 `c=0` 在第一次更新前使用，更新后才增加进度。默认 `peak=0.2,W=2,T=6,start=0.25,min=0` 的序列为：

`0.05,0.125,0.2,0.17071067811865476,0.1,0.029289321881345254,0,0,...`

`W=0` 直接从峰值开始衰减；预算以后保持终值。计数保留 Python 整数，超过预算先 clamp，因此极大正整数进度不会先被转换成 float。有限数值配置中的超大整数转换失败会归一化为 `ValueError`。这是课程选择的曲线，不是所有内置调度器的端点规则。

`noam_rate` 单独实现 Transformer 原论文公式（3），输入为正整数 `step`、`model_dim`、`warmup`；禁止零索引。它不使用本题的余弦或独立峰值。原始公式输出是解析计算，没有训练模型。

## 练习二契约

`exercise_two(windows,clock)` 接受若干 `(micro_tokens,optimizer_ran)`。每个 micro token 数是已经汇总正确的全局有效目标位置数，为非负整数且不是布尔；每个窗口至少有一个位置，允许个别 microbatch 的计数为零。`optimizer_ran` 必须为显式布尔。

完整答案 `Counters.after_window` 返回新状态，不修改旧状态。无论是否更新，都增加 microbatch、window、seen tokens；只有实际事件发生，才增加 updates 和 updated tokens。`position` 仅接受 `updates`、`seen_tokens`、`updated_tokens`，避免把 microbatch 当作更新次数。

窗口依次为 `([2,2],True)`、`([4,4],False)`、`([1,3],True)`、`([2,6],True)`，最终状态为：

```json
{"microbatches":8,"windows":4,"updates":3,"seen_tokens":24,"updated_tokens":16}
```

状态支持保存为普通字典并按相同类型恢复。构造时拒绝不可能的计数，例如更新数超过窗口数、没有历史却有 token、没有更新却有 updated tokens、所有窗口均更新但 token 不相等、跳步窗口缺少对应 seen tokens。真实恢复测试先复现校验缺口，再补充检查，失败日志没有被覆盖。

函数不负责从 TP／PP／CP 等拓扑推断全局计数，不按样本 ID 永久去重，也不推测目标损失分母；这些信息必须由训练调用方提供。

## 原生实验范围

`order_demo` 观察真正的初始化值与错误顺序警告；`native_curve` 用 `LambdaLR` 执行本题自定义曲线。`amp_demo` 只对一个普通、非 fused SGD 使用公开 post-hook 观察真实调用，不能推广成所有 fused／自定义 AMP 优化器的检测器；四次 scaler 返回均为 `None`，其中一次被跳过。

CPU loss 使用固定小标量梯度，token 数是用于解释计数的合成标签，不代表已经运行真实变长语料。该实验确实使用 CPU GradScaler，没有执行 CUDA FP16 前向、分布式同步或训练效果测量。

`resume_demo` 在可信内存中使用 `torch.save`／`torch.load(weights_only=True)` 往返一个小型合成 checkpoint，保存参数、SGD momentum、调度器、曲线配置与计数。连续运行和正确恢复的三次后续更新逐项相同；错误加载顺序让 optimizer lr 与 scheduler 报告出现分歧。没有读取外部不可信 pickle，也没有验证真实数据管道、RNG 或 AMP 状态的完整恢复。

实际 [结果](../evidence/runs/cpu/results.json)、[普通测试](../evidence/runs/unittest.txt)、[优化模式](../evidence/runs/unittest-optimized.txt)、[命令与代码哈希](../evidence/runs/manifest.json) 归档齐全。测试断言不依赖 Python `assert` 语句，因此 `-O` 下仍执行。
