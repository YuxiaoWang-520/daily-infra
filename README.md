# Daily AI Infra

以教科书式**“全书总览 → 专题章总览 → 有序小节”**的总分结构，结合真实工程问题和面试追问，系统建立 AI 训练与推理的全栈知识体系。每节聚焦一个核心问题，从直觉、必要基础和手算示例出发，连接图解、固定版本源码、原始论文、可运行实验与工程取舍。

这里的目标是让读者能够建立完整体系、解释底层原理、读懂引擎源码、完成代码练习，并在真实场景中判断优化是否适用。

从 [全书总目录（Wiki 索引）](wiki/index.md) 鸟瞰全栈知识地图，或直接从 [第 1 章第 1 节：Tensor 的 shape、stride 与连续性](wiki/01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md) 开始循序渐进阅读。

## 阅读入口

- [全书总目录（Wiki 索引）](wiki/index.md)：按章节组织的全栈知识地图、学习路线与全部已发布小节。
- [日更发布日志（Changelog）](wiki/changelog.md)：按发布日期倒序记录的每日产出与历史序号对照。
- [选题路线与连载规划](ROADMAP.md)：全书 12 章核心主干（63 篇）完成总览与后续前沿深化方向。
- [按需技术知识](knowledge/index.md)：从工作问题中脱敏提炼的通用实战文档，与主线章节交叉引用。
- [技术知识沉淀技能](skills/infra-knowledge-capture/SKILL.md)：跨项目提炼、脱敏、核验和推送文档的流程。
- [前 10 篇验收记录](docs/BOOTSTRAP10-VERIFICATION.md)：运行方式、131 项 CPU 测试与归档核验结果。
- [写作与审查规范](docs/EDITORIAL.md)：内容、证据、实验、总分结构和发布要求。
- [每日任务说明](docs/AUTOMATION.md)：运行时间、按章连载规则与自动同步条件。

## 教科书式内容组织

```text
wiki/
  index.md                          # 全书总目录：全景图、学习路线与章节总览
  changelog.md                      # 日更发布日志：按发布日期记录与每日去重依据
  01-tensor-and-numerics/           # 第 1 章：张量布局与数值表示
    README.md                       #   【章总览】核心矛盾、知识地图、概念对照与小节导航
    01-tensor-shape-stride-contiguity/
      README.md                     #     正文、导航栏、问题链、图解与面试追问
      references.md                 #     来源版本、阅读笔记、论断与证据对应关系
      review.md                     #     两轮审查、代码审查、验证结果与限制
      code/                         #     练习、参考答案、测试与运行说明
      figures/ 或 assets/           #     可重建图源与导出的图像
      evidence/                     #     固定版本源码片段、论文笔记与真实实验输出
    02-broadcasting-cost/
    03-floating-point-formats/
  02-gpu-and-kernels/               # 第 2 章：GPU 执行模型与核心算子
  03-compiler-runtime-and-memory/   # 第 3 章：编译、运行时与显存管理
  04-inference-serving/             # 第 4 章：大模型推理引擎与服务调度
  05-distributed-parallelism/       # 第 5 章：分布式并行与集合通信
  06-training-memory-and-reliability/ # 第 6 章：训练显存、容错恢复与性能观测
  07-training-data-and-optimization/  # 第 7 章：训练数据流、混合精度与优化动力学
  08-quantization/                  # 第 8 章：模型量化原理、算法与工程落地
  09-networking-and-rdma/           # 第 9 章：集群互联、RDMA 网络与集合通信调优
  10-post-training-and-rl-infra/    # 第 10 章：后训练与强化学习系统（RLHF／GRPO Infra）
  11-kernel-engineering-and-triton/ # 第 11 章：自定义 Kernel、Triton 与底层性能调优
  12-cluster-reliability-and-scheduling/ # 第 12 章：大规模集群调度、故障自愈与可靠性
knowledge/
  index.md                          # 按需技术知识索引，与主线章节交叉衔接
  YYYY/MM/YYYY-MM-DD-topic/
scripts/
  verify_wiki.py                    # 全库结构、链接、索引、SHA256 与代码测试一键核验脚本
skills/infra-knowledge-capture/     # 可复用的知识沉淀技能
drafts/                             # 尚未通过审查的草稿，不进发布索引
templates/                          # 章总览、小节正文、按需知识、资料和审查记录模板
.cache/upstream/                    # 本地上游源码缓存，不作为发布归档
```

## 每节 Wiki 会提供什么

1. 清晰的章节归属、前置依赖与上下节导航。
2. 一个真实工作中会遇到的主问题，以及由浅入深的面试追问。
3. 从零开始的解释、必要公式和带具体数字的小例子。
4. 能说明数据流、执行过程或内存布局的图解。
5. 固定 commit 的源码路径、关键函数及论文或官方文档证据。
6. 至少两道代码练习、完整答案、运行方法与真实运行验证记录。
7. 优化适用条件、代价、常见误区以及技术与教学两轮审查记录。

## 本地核验

检查全库章节结构、索引一致性、跨文件相对链接与全部 `SHA256SUMS`：

```bash
python3 scripts/verify_wiki.py
```

如需同时运行全库所有已发布小节的 CPU 单元测试（每篇在独立进程中执行）：

```bash
python3 scripts/verify_wiki.py --run-tests
```

## 日更与按需沉淀

- **工作日日更**：周一至周五 11:00（北京时间）启动，按 [选题路线](ROADMAP.md) 的当前活跃章依次连载推进一节；两轮审查与 `scripts/verify_wiki.py` 核验通过后，自动提交并推送至本公开仓库的 `main` 分支。
- **按需沉淀**：在其他项目中可调用 `$infra-knowledge-capture`，将工作中的通用技术问题脱敏重建并核验后归档到 `knowledge/`，同时在对应专题章的 `README.md` 建立交叉链接。
