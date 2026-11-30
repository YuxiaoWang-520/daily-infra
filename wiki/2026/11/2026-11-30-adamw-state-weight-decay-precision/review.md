# 审查记录

主题：AdamW 的统计状态、解耦衰减、更新精度与逻辑字节数。

文章状态：published。技术证据与教学表达两轮由主执行者自审，Python 代码另有独立通用审查；没有把自审称为独立审查。[self-review.json](evidence/self-review.json) 记录方式、时间与门槛。

## 第一轮：技术事实与证据

- [x] 主问题连接参数更新、状态显存与恢复场景，有原始论文、当前官方实现和合成对照。
- [x] 当天实际 fetch 官方默认分支，完整 SHA、稳定 tag、安装包 build 分别保存。
- [x] 追踪解耦标记、缺失梯度过滤、延迟状态、dtype、普通更新与路径分派。
- [x] 读取 Adam Algorithm 1、§2、§3，以及 AdamW §2、Algorithm 2、Proposition 1／2，核对参数化差异。
- [x] 首次更新、零梯度对照、偏差修正、衰减乘积、状态字节与精度表可复算。
- [x] 两题完整答案已运行，29 项普通／优化模式测试通过；None／零、恢复与低精度错误对照明确。
- [x] 逻辑载荷、CPU 数值功能和未测 GPU 性能分开，没有训练收敛主张。
- [x] 原始源码片段与许可、论文／官方阅读笔记、图源、真实输出和代码审查均归档。

### 实际发现与修正

| 严重程度 | 观察 | 修改 | 复验 |
| --- | --- | --- | --- |
| MEDIUM（info，已修正） | 主执行者核对初版算账夹具时发现，显式 master 实验实际持有 FP32 master.grad，却在该配方的内存模型中按 BF16 梯度计数 | 将主梯度从 2 改为 4 字节；配置名称明确为 BF16 副本＋FP32 主参数／主梯度／moments，合计 18 字节／元素 | 独立复核确认 18,000,000,000 字节；修正后重新导出最终 CLI 及校验清单，与正文一致 |
| LOW（note） | 第一次 Ruff 检查发现练习起始文件 docstring 为 90 列 | 仅缩短该文档字符串 | [初次检查](evidence/runs/initial-ruff.txt)、[最终检查](evidence/runs/ruff.txt) |

首轮全部测试已通过；因内存模型夹具修正，最终验证又以同一份审查后的源码运行。旧输出以 first-pass 前缀保留，尤其其中 16 字节的 master 配方模型已被最终 18 字节模型替代，不能当作本篇当前结果。[首轮清单](evidence/runs/first-pass-manifest.json)、[最终清单](evidence/runs/manifest.json)

其余技术重点：v 是二阶原始矩，不是中心方差；论文 eta*lambda 与库 lr*weight_decay 的参数化不能直接混用；None 过滤在衰减与状态更新之前；零梯度仍可受动量与衰减影响；类默认 zeros_like 与特定 CUDA functional BF16 状态能力分开；主参数是显式实验配方；只恢复权重与完整优化器状态的后续梯度一致，差异不靠随机输入制造。

机械核验确认 10 个片段共 335 行及 LICENSE 与固定 Git 对象原字节一致。adamw.py／adam.py 在 main 与稳定 tag 全文件一致，optimizer.py 全文件不同；缓存 checkout 保持干净且未切换。最终 5 个 Python 摘要同时匹配执行清单和独立审查。[technical-audit.json](evidence/technical-audit.json)

开篇首次零梯度的两个普通优化器另做真实 CPU float64 对照，结果见 [zero-first-step-probe.json](evidence/runs/zero-first-step-probe.json)。PDF Algorithm 1 所在第 2 页实际渲染和视觉检查，§3 偏差修正通过原 PDF 文本读取，没有把只含嵌入链接的 HTML 当成论文全文。

## 第二轮：教学逻辑与表达

- [x] 从 w=1 的零梯度对照开始，再解释历史统计、偏差修正、衰减与具体公式。
- [x] 初次出现的关键术语就地解释，前置链接覆盖数值、训练状态、恢复和 scaling。
- [x] 数字表、推导、图与实际代码围绕一次参数更新展开，没有独立拼贴性能话题。
- [x] 图解释依赖关系与 None 分支，不当作 GPU 时间轴；图源与正文相同。
- [x] 两题有输入、输出、约束、验收、完整答案与逐步解释，起始代码保留清楚合同。
- [x] 取舍覆盖内存、更新精度、状态恢复、后端条件和必要的硬件验收口径。
- [x] 面试追问覆盖基础、实现、方案选择、数值和排障。
- [x] 预归档本地链接与无占位符检查通过；归档与索引一致性由最终 delivery-check.json 核验。

### 实际澄清

教学自审补充了 dtype 与 L2 的首次定义，并将统计缓冲区、计算副本、主参数、主梯度分别说明。内存模型采用真实 FP32 主梯度后，正文强调“18 字节”只覆盖列明载荷，不等于 GPU 峰值；8 字节全部 BF16 模型不被包装成训练推荐。暂无其他需要修正的教学问题。

具体检查还包括：BF16 在 1 下方的相邻间隔与上方不同，正文给出正确的较小相邻值；单位梯度及 betas=(0,0) 用于隔离写回舍入，没有称为真实模型训练；epsilon 参考合同窄于库；参数组配置、随机状态与磁盘持久性没有被一个内存 state_dict 例子替代。

## 独立 Python 代码审查

专项代理 `/root/nov30_python_review` 在执行前因账户不支持 `gpt-5.4` 模型而失败。随后 `/root/nov30_python_fallback` 以独立通用 Python／正确性／安全审查角色只读复核 5 个 Python 文件和 .ruff.toml，未编辑文件、安装依赖或操作 Git，没有冒称专项身份。[代理实际报告摘要](evidence/python-review.json)

实际通过 71 项独立检查，包括 3 组不同 beta／decay 的 Decimal oracle、24 个标量字段比较，真实 Adam／AdamW 轨迹、None／零、边界与状态恢复、BF16／FP32 master 对照，以及 CLI 严格 JSON、排他创建和已有文件保护。修正后的 master 模型被验证为 18,000,000,000 字节。没有 CRITICAL／HIGH／MEDIUM／LOW findings。

审查没有重复全套 29 项单测或 Ruff；其临时 CLI 输出自动清理。该报告归档为代理实际陈述的摘要，不伪造为命令 stdout，也不把代码审查扩称为正文或上游的独立审查。未验证 hostile multi-user 文件系统、GPU、性能、收敛、多进程或 allocator 峰值。

## 实际运行

环境：Python 3.12.16、PyTorch 2.15.0（build `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`）、Darwin arm64、Ruff 0.17.3；CUDA 不可用。使用已有环境，没有安装或升级依赖。

| 验证对象 | 命令（cwd 为 code） | 结果 | 原始记录 |
| --- | --- | --- | --- |
| 基础答案 | `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s . -p test_answers.py -v` | 退出 0，29 项通过 | [普通模式](evidence/runs/unittest.txt) |
| 优化模式 | `PYTHONDONTWRITEBYTECODE=1 python -O -m unittest discover -s . -p test_answers.py -v` | 退出 0，29 项通过 | [优化模式](evidence/runs/unittest-optimized.txt) |
| 代码检查 | `ruff check .`；`ruff format --check .` | 均退出 0 | [Ruff](evidence/runs/ruff.txt)、[格式](evidence/runs/ruff-format.txt) |
| 全部例子 | `PYTHONDONTWRITEBYTECODE=1 python run_answers.py --output-dir ../evidence/runs/cpu` | 退出 0，严格 JSON 与 stdout 一致 | [输出](evidence/runs/cli.txt)、[结果](evidence/runs/cpu/results.json) |

[运行清单](evidence/runs/manifest.json) 保存实际时间、环境、退出码与最终源码 SHA256；可执行文件用 basename／占位符表示，日志已去掉个人绝对路径。两项初始 stub 真实失败保留于 [red-tests.txt](evidence/runs/red-tests.txt)，不混同最终通过结果。

## 发布结论

两轮自审、独立代码审查和必要验证通过，无未解决 CRITICAL／HIGH 或影响核心理解的 MEDIUM。归档、链接和索引达到门槛后才提交推送，最终结果见 [delivery-check.json](evidence/delivery-check.json)。

未执行 GPU、fused／foreach 性能、完整模型收敛、分布式或磁盘崩溃恢复验证。图仅核对文本与语义，没有渲染。Git 身份、远端与基线见 [git-preflight.json](evidence/git-preflight.json)，GitHub 同步成功以实际推送后的查询为准，不提前写未来提交 SHA。

## 勘误与更新

暂无。
