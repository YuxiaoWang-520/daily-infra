# 审查记录

主题：学习率调度应跟随 microbatch、optimizer step 还是有效 token，warmup 怎样影响训练？

文章状态：published。审查日期：2026-12-02，Asia/Shanghai；机器证据记录精确时间和 UTC offset。

第一轮技术证据审查：MAIN 自审。第二轮教学表达审查：MAIN 自审。没有把两轮内容自审称为独立审查。另有实际执行的独立通用 Python 代码审查，范围局限于本篇五个 Python 文件和 Ruff 配置。

## 第一轮：技术事实与证据

- [x] 一个核心问题贯穿曲线、单位、取样时点、累积、跳步和恢复，不把政策选择说成唯一行业标准。
- [x] 实际 fetch PyTorch 官方 main，固定完整 SHA，并通过官方 API 核对；保留原缓存 checkout 和干净工作树。
- [x] 读取初始化、LambdaLR 计算与状态、普通 AMP 条件调用、公开 hook 和恢复警告，核对具体执行条件。
- [x] 阅读三篇原始论文的相关章节／公式，标清实际修订版本、首次时间、曲线差异与实验范围。
- [x] 初始档、warmup 边界、余弦端点、Transformer 峰值和四窗口计数可复算，并与真实 CPU JSON 对照。
- [x] 两道练习有完整契约、答案和边界测试；普通与 `-O` 均通过 28 项，CLI 实际执行。
- [x] 单普通非 fused SGD 的 hook 观测未推广成所有 AMP 优化器的更新检测器；合成 token 标签未冒充真实语料／分布式计数。
- [x] 原始资料自己的笔记、13 个源码片段、LICENSE、图源、命令和真实输出完整归档，未声称 GPU 性能或训练质量收益。

### 实际发现与修正

| 严重程度 | 实际问题／观察 | 处理 | 复验 |
| --- | --- | --- | --- |
| MEDIUM（已修复） | 计数对象起初只验证大小关系，仍接受“零窗口有 token”“零更新有 updated tokens”“全部窗口更新却 token 不等”“跳步窗口缺少 seen tokens”四种不可能恢复状态 | 先写定向回归并保存四个失败，再补充空历史、零／全更新和跳步窗口的 token 一致性检查 | [失败原文](evidence/runs/counter-validation-before-fix.txt)；最终两模式测试均通过；独立审查额外验证 1,069 个有界状态 |
| MEDIUM（核验后明确） | `get_last_lr` 与 optimizer 实际 lr 可以因错误恢复顺序分歧；只检查调度器日志会漏掉错误 | 实际可信内存序列化，对正确／错误顺序均检查下一次更新，正文同时列两种值 | 错误顺序为 `0.2` 对 `0.05`；正确恢复后续 lr、参数、momentum 与连续运行逐项相同 |
| LOW（已处理） | 初次 Ruff 检查发现 9 处长行 | 仅格式化本篇代码，未改全局规则 | 最终 Ruff 与格式检查退出 0，5 个文件；测试和独立审查哈希一致 |

中间的恢复顺序是专门保留的错误对照，不是未修复的参考答案。起始 stub 的预期失败同样如实保存，没有被当成最终通过。

## 第二轮：教学逻辑与表达

- [x] 从 `4` 个 microbatch 才更新一次和具体学习率序列开始，再引入时钟、符号与 API。
- [x] “实际更新”在本例定义为普通 optimizer step 调用事件，明确零 lr 也可能发生事件，没有通过参数数值变化猜测。
- [x] seen tokens 与 updated tokens 是显式政策，不混为统一行业语义；有效 token 的数据暴露与并行副本重复计数有小例子。
- [x] 明确 `c=0` 的离散采样约定：完成两次更新后达到峰值，第三次才使用峰值；不把不同训练栈的同名 warmup 数字当成同序列。
- [x] 区分独立峰值余弦、Transformer 逆平方根公式、SGDR 重启，保留精确版本和公式编号。
- [x] 图只描述计数／控制流，保留 Mermaid 图源，不把它称为 GPU trace。
- [x] 方案选择包含有效预算、跳步、变长 batch、全局计数和恢复的代价与边界，不提供未经测量的吞吐或质量数字。
- [x] 题目无需先读答案；完整代码说明输入、输出、失败条件和真实执行范围；面试问答覆盖四个层次。
- [x] 文章、资料、报告、索引与跨月份前置链接完成核对，最终结果见交付报告。

本轮重点检查了两个容易让初学者误读的地方：调度器更新后设置的是下一次使用的值；在本篇更新时钟政策下跳步保持当前档，而 seen-token 政策可以选择继续前进。正文没有把对照中另一种政策一概判为 API 错误。未发现需要改变核心推导的未解决问题。

## Python 代码审查

按要求尝试 `python-reviewer` 专用角色；其固定 `gpt-5.4` 在此账户不受支持，未执行。随后 `dec02_python_fallback`（`gpt-5.6-terra`，`max`，不继承整个会话）完成独立通用代码审查，不冒充专用角色。

实际补充：8 个 Decimal warmup oracle 点、1,069 个有界计数状态／校验一致性检查、16 条 AMP／调度器／恢复语义断言；实际执行 CLI 并解析 JSON，再验证同输出目录被 `FileExistsError` 拒绝、原报告未覆盖；Ruff 和格式检查通过。没有重复完整 normal／`-O` 测试。CRITICAL／HIGH／MEDIUM／LOW 发现均为 0。

源码未被审查者改动，五个文件 SHA256 与本地一致。确切角色失败原文、检查范围、实际结果与未验证部分见 [python-review.json](evidence/python-review.json)。独立代码审查不替代 MAIN 对正文、资料与发布范围的验收。

## 运行与验证

| 对象 | 实际命令／环境 | 退出码与结果 | 原始记录 |
| --- | --- | --- | --- |
| 初始 stub | 现有 Python；两项 unittest | 预期退出 1，5 个边界 subtest 加 1 个计数调用触发 `NotImplementedError` | [red-tests](evidence/runs/red-tests.txt)、[red-manifest](evidence/runs/red-manifest.json) |
| 计数恢复回归 | `<python> -m unittest test_answers.ContractTests.test_reject_impossible_restored_counters -v`，在 code 目录 | 修复前退出 1，四个不可能状态失败；修复后纳入最终套件通过 | [before-fix](evidence/runs/counter-validation-before-fix.txt) |
| 最终完整答案 | Python 3.12.16，PyTorch 2.15.0 CPU；`<python> -m unittest discover -s code -p test_answers.py -v` | 退出 0，28 项通过 | [unittest](evidence/runs/unittest.txt) |
| 优化模式 | 同一环境，`<python> -O -m unittest discover -s code -p test_answers.py -v` | 退出 0，28 项通过 | [optimized](evidence/runs/unittest-optimized.txt) |
| 静态检查 | `<ruff> check code`；`<ruff> format --check code` | 均退出 0，5 个文件格式通过 | [Ruff](evidence/runs/ruff.txt)、[format](evidence/runs/ruff-format.txt) |
| 实际 CPU 报告 | `<python> code/run_answers.py --output-dir evidence/runs/cpu` | 退出 0；真实顺序、跳步、零 lr 与可信恢复结果 | [CLI](evidence/runs/cli.txt)、[JSON](evidence/runs/cpu/results.json) |
| 固定证据与交付 | 源码原始字节、许可证、数值、图源、代码哈希、链接、日期与范围 | 机器核验报告保留具体计数 | [技术核验](evidence/technical-audit.json)、[交付核验](evidence/delivery-check.json) |

答案与测试命令使用 `PYTHONDONTWRITEBYTECODE=1`，未自动安装或升级依赖。完整命令、时间、退出码、原始日志和测试代码哈希见 [manifest.json](evidence/runs/manifest.json)。

## 发布结论

技术证据与教学表达自审通过，独立通用 Python 代码审查无阻断发现；未解决 CRITICAL／HIGH 为 0。归档、索引和 Git 同步以实际交付检查与远端确认结果为准。

未覆盖：CUDA FP16、fused／自定义 AMP、多优化器事件协调、多机 token 归约、真实语料和完整训练恢复、训练质量与性能。此处通过仅指文中明确的 CPU 与解析范围。

## 勘误与更新

暂无。
