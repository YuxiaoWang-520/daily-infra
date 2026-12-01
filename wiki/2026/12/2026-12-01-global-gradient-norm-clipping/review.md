# 审查记录

主题：训练中的全局梯度范数与裁剪，在梯度累积和参数分片后应该怎样计算？

文章状态：published。审查日期：2026-12-01，Asia/Shanghai；各项机器记录包含精确时间和 UTC offset。

技术审查执行者：MAIN，技术证据自审。教学审查执行者：MAIN，教学表达自审。两轮没有冒充独立内容审查。另有一次真实的独立通用 Python 代码审查，范围仅限本篇代码。

## 第一轮：技术事实与证据

- [x] 主问题贯穿梯度累积、缩放和参数布局，连接训练异常、并行规模变化与裁剪成本。
- [x] 实际 fetch PyTorch 官方默认分支，固定完整 commit，未切换上游缓存工作树。
- [x] 核对普通 Tensor、FSDP1 专用方法、DTensor norm 策略，区分各自参数范围、精度和通信约束。
- [x] 读取原始会议论文 §3.2、Algorithm 1，并渲染 PDF 第 6 页核对比例公式，区分 RNN 证据与现代分片实现。
- [x] 数字例子、公式、图与真实结果一致；理想值与原生 `1e-6` 分母分开。
- [x] 两道题的完整答案、边界、运行方式与 28 项测试齐全；两进程 Gloo／DTensor CLI 实际通过。
- [x] 性能成本只做机制分析，没有把 CPU 正确性对照写成 GPU 性能结果。
- [x] 一手资料的自己的笔记、12 个源码片段、许可证、图源和实际运行记录归档完整。

### 实际观察与处理

| 严重程度 | 实际观察 | 处理 | 复核 |
| --- | --- | --- | --- |
| MEDIUM（已处理） | main 的 `_get_total_norm` 已有 `dtype`，稳定 tag 的 helper 没有；普通公开裁剪入口却仍未暴露该参数 | 在正文和源码笔记按具体符号区分三份版本，不给本机入口编造参数，不声称所有 norm 自动 FP32 | 全文件哈希和 AST 对照归档；没有修改或安装 PyTorch |
| MEDIUM（已处理） | 有限输入仍可能产生非有限中间范数，仅用小数例子不足以展示这个边界 | MAIN 额外用现有 CPU 执行 float32 `[1e20,1e20]`，归档 norm 为 `inf`、抛异常前梯度未改的真实结果 | [有限输入边界探针](evidence/runs/finite-overflow-probe.json) 的字段全部通过检查 |
| LOW（已处理） | 初次 Ruff 检查修正导入顺序后，仍发现 3 处长行；格式检查尚未执行 | 格式化本篇代码，未改全局规则；之后执行完整必要检查 | [Ruff](evidence/runs/ruff.txt)、[格式](evidence/runs/ruff-format.txt) 均退出 0；代码哈希与测试、独立审查一致 |
| LOW（观察边界） | Gloo 解析主机名失败后自动回退环回地址，CLI 仍实际运行并完成数值验收 | 保留原始警告，说明只有本机两进程；不修改网络配置 | [CLI 输出](evidence/runs/cli.txt)，两个 rank 的全部数值检查通过 |

上表的前两项是核验时明确发现并补足的证据／表述边界，不表示存在未修复的运行缺陷。没有发现尚未解决的 CRITICAL／HIGH 问题。

## 第二轮：教学逻辑与表达

- [x] 从 `[3,4]` 开始，先解释平方和开方，再定义全局向量和共同系数。
- [x] 用分片 `[3]`／`[4]`、重复 `[3,4]`、混合 `[12]` 逐层增加条件，未在开篇堆叠通信术语。
- [x] 图同时比较分片与完整副本，采用理想公式，正文与可编辑 `.mmd` 一致。
- [x] 分开“各 microgradient 独立裁剪后相加”和“反复裁剪同一个累计 `.grad`”，给出不同的数字结果。
- [x] 先推导目标损失权重，再解释 AMP 顺序；没有无条件建议除以累积次数。
- [x] 解释何时可归约平方和、何时副本不能再求和，以及通信、遍历、调度的代价。
- [x] 练习题目独立可读，完整答案包含推导、契约、常见错误和真实验收；起始 stub 明确标为待实现。
- [x] 面试追问覆盖基础、实现、方案和排障，并连接 AdamW 的实际更新量反例。
- [x] 检查文章及索引相对链接、月份跨目录、资料与报告入口；最终检查结果保存在交付报告。

本轮没有发现需改变核心推导的问题。重点确认了两个常见混淆：返回的是裁前 norm；梯度范数界不是 AdamW 参数更新界。正文用真实数值说明它们，未只留结论口号。

## Python 代码审查

按要求尝试 `python-reviewer` 专用角色，但该角色的 `gpt-5.4` 在此账户不受支持，**没有执行审查**。随后使用独立通用审查者 `dec01_python_fallback`（`gpt-5.6-terra`，`max`，不继承整个会话）完成实际只读代码审查，没有声称这是专用角色的审查。

范围：六个 `.py` 文件和本篇 `.ruff.toml`。审查者补做 11 条 analytic／runtime 检查，实际运行一次两进程 CLI，严格解析 JSON 并执行 20 条分布式语义检查，再验证同目录重跑会在创建 worker 前因 `FileExistsError` 拒绝覆盖，检查没有观察到残留 spawn worker。没有重复整套单元测试和 Ruff。发现数：CRITICAL／HIGH／MEDIUM／LOW 均为 0。

角色失败原文、实际审查范围、逐项证据摘要和六个文件哈希见 [python-review.json](evidence/python-review.json)。超时／rank 故障注入、无 Gloo、磁盘失败及 GPU／NCCL／完整 FSDP 仍未验证，未因静态读到清理逻辑就宣称异常路径已运行。

## 运行与验证记录

| 对象 | 实际环境与命令 | 结果 | 记录 |
| --- | --- | --- | --- |
| 测试先行 | 现有 Python，两个初始接口为 stub | 预期退出 1，两处 `NotImplementedError` | [red-tests.txt](evidence/runs/red-tests.txt)、[red-manifest.json](evidence/runs/red-manifest.json) |
| 最终答案 | Python 3.12.16，PyTorch 2.15.0，CPU；`<python> -m unittest discover -s code -p test_answers.py -v` | 退出 0，28 项通过 | [unittest.txt](evidence/runs/unittest.txt) |
| 优化模式 | 同一环境，`<python> -O -m unittest discover -s code -p test_answers.py -v` | 退出 0，28 项通过 | [unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 静态检查 | 现有 `<ruff> check code`、`<ruff> format --check code` | 均退出 0，6 个 Python 文件格式通过 | [Ruff](evidence/runs/ruff.txt)、[格式](evidence/runs/ruff-format.txt) |
| 实际报告导出 | `<python> code/run_answers.py --output-dir evidence/runs/cpu` | 退出 0；本机 Gloo／DTensor 状态 `passed`，两 rank 的具体数值经程序验收 | [CLI](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json) |
| 有限数溢出边界 | float32 CPU `[1e20,1e20]` | 输入有限，norm 为 `inf`，抛异常且原梯度保留 | [probe](evidence/runs/finite-overflow-probe.json) |
| 源码与交付 | 固定 commit 片段、许可证、图、代码哈希、JSON、Markdown 链接、日期唯一性与发布白名单 | 具体检查和计数见机器报告 | [技术核验](evidence/technical-audit.json)、[交付核验](evidence/delivery-check.json) |

实际命令、时间、退出码和代码 SHA256 统一见 [运行清单](evidence/runs/manifest.json)。真实 CPU 结果不与主分支源码运行混淆；没有运行 CUDA 或 NCCL。

## 发布结论

技术证据与教学自审通过，独立通用 Python 代码审查无阻断发现；最终归档、索引和 Git 同步仍以实际交付检查与远端确认结果为准。未解决 CRITICAL／HIGH：0。

限制：只验证有限实数教学答案、固定 float64／float32 CPU 情形、单维两进程 Gloo／DTensor。完整 FSDP 模型、多维／多机网格、混合并行、特殊 dtype、GPU 性能和通信故障恢复需要对应环境单独验证。

## 勘误与更新

暂无。
