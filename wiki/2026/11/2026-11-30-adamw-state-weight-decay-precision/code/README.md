# AdamW CPU 练习与答案

本目录用有限标量和真实 CPU 优化器解释状态、权重衰减、恢复与更新舍入。使用现有 ai-infra 环境，不安装依赖。环境为 Python 3.12.16、PyTorch 2.15.0、Darwin arm64，CUDA 不可用。

| 文件 | 内容 |
| --- | --- |
| [exercises.py](exercises.py) | 两题起始合同，刻意保留 NotImplementedError |
| [answers.py](answers.py) | 不可变标量状态、完整 Adam／AdamW 答案、逻辑字节算账 |
| [runtime_demo.py](runtime_demo.py) | 真实优化器、None／零、state_dict 恢复、状态清单与 BF16 舍入 |
| [test_answers.py](test_answers.py) | 29 项验收测试 |
| [run_answers.py](run_answers.py) | 完整例子与严格 JSON 导出 |

## 运行

从本篇目录执行，python 指向现有环境：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s code -p test_answers.py -v
PYTHONDONTWRITEBYTECODE=1 python -O -m unittest discover -s code -p test_answers.py -v
ruff check code
ruff format --check code
PYTHONDONTWRITEBYTECODE=1 python code/run_answers.py --output-dir /tmp/adamw-wiki-nov30-example
```

输出目录需没有 results.json。脚本排他创建文件，重复路径会报错以保护已有记录。归档命令 cwd 为 code，采用等价相对路径；日志和清单省去个人绝对路径。

## 标量合同

`AdamState(step,m,v)` 不可变；step 非负整数，m 有限，v 有限且非负。`Update` 字段为 parameter、state、applied、gradient_used、m_hat、v_hat、decay_delta、adaptive_delta。

None 表示缺失梯度，返回原参数及原状态，applied=False，修正统计量为 None，两个更新量为零。零梯度则执行正常递推。参考函数拒绝 bool 冒充数值及非有限中间结果。`eps>0` 是本篇教学合同，范围窄于实际库；betas 位于 `[0,1)`，lr 和 weight_decay 非负。没有 AMSGrad、maximize、complex 或稀疏算法实现。

Python 浮点参考与真实 float64 CPU 的参数／m／v 按 12 位小数检验所选案例；不要求不同实现逐位相同。

## 真实轨迹与恢复合同

`torch_trace` 固定 CPU float64 参数 `[1]`、lr=.1、betas=(.9,.999)、eps=1e-8、weight_decay=.1，foreach=False、fused=False。optimizer_kind 为 adamw 或 adam。

输出 `records` 每行包含 gradient、parameter、step、m、v、state_tensors；未创建状态时 step 为零，m／v 为 None。顶层包含 device、parameter_dtype、optimizer、foreach、fused。输入梯度必须为有限实数或 None，拒绝 bool；这不是任意巨大梯度下的数值稳定保证。

restore_after 是 `0..len(gradients)` 中的整数，不能为 bool。完整恢复使用匹配的参数组和公共 state_dict；restore_optimizer=False 故意丢弃状态，作为错误对照。固定输入不消耗 RNG，未做磁盘、随机数据或分布式恢复。

## 状态与精度实验的边界

state_inventory 统计 8 元素参数的实际 Tensor 逻辑载荷：FP32 为 132 字节，BF16 为 68 字节，FP32 AMSGrad 为 164 字节，含普通路径的 4 字节 step。未统计 allocator、对象开销和峰值。

precision_probe 使用常数单位梯度、betas=(0,0)、lr=1e-4、weight_decay=0，隔离参数写回舍入。它显式创建 BF16 计算副本、FP32 主参数和 FP32 主梯度；没有前向／反向模型，不是推荐训练配方，也不声称 AdamW 自动创建主权重。

对应主参数的算术模型按 BF16 副本 2 字节、FP32 主梯度 4 字节、FP32 m／v 各 4 字节、FP32 主参数 4 字节计为 18 字节／元素，另外的临时转换与 step 排除。全部 BF16 的 8 字节模型只用于对照存储账目，不是数值质量保证。

实际证据：[结果](../evidence/runs/cpu/results.json)、[测试](../evidence/runs/unittest.txt)、[运行清单](../evidence/runs/manifest.json)、[审查](../review.md)。
