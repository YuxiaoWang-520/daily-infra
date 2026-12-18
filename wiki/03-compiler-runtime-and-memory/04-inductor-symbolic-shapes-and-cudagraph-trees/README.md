---
title: "torch.compile（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？"
date: "2026-12-18"
timezone: "Asia/Shanghai"
status: published
chapter: "03-compiler-runtime-and-memory"
section: "04"
article_id: "03.04"
topics: [torch.compile, symbolic-shapes, inductor, scheduler-fusion, modular-indexing, cudagraph-trees]
prerequisites: ["03.01", "03.02", "03.03", "11.01"]
source_checked_at: "2026-12-18T11:05:00+08:00"
---

# torch.compile（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合与 Triton 索引下降处理动态形状，又如何用 CUDAGraphTrees 划出捕获与显存边界？

<!-- textbook-nav -->
> 所属章节：[第 3 章：编译、运行时与显存管理](../README.md) ｜ 本节编号：`03.04` ｜ 发布日期：`2026-12-18`
> 上一节：[CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](../03-cuda-caching-allocator/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：在 [03.02](../02-torch-compile-guards/README.md) 看到“打开 `dynamic=True` 仍会重编译、遇到 `.nonzero()` 直接报错、开启 `mode="reduce-overhead"` 时动态输入既不崩溃却又可能显存暴涨或退回 Eager”，根因都落在编译中后端的**三道契约边界**。第一道在前端符号推理层 `ShapeEnv`：带提示值的 backed `SymInt`（`s0`）默认执行 `0/1` 特化（`s0 >= 2`），导致 `batch=1` 仍触发重编译，而无提示值的 unbacked `SymInt`（`u0`）必须靠 `torch._check` 收缩 `ValueRanges` 或用 `torch.where` 消除控制流分叉，否则直接抛出 `GuardOnDataDependentSymNode`；第二道在 TorchInductor 调度与代码生成层：`Scheduler` 按 stream／mempool 一致性、`ExternKernel`（如 `torch.mm`）屏障与 `MemoryDep` 索引匹配将同构算子融合为寄存器驻留内核，再把多维步长张量下降为 `FloorDiv` 与 `ModularIndexing` 符号访存表达式；第三道在运行时 `CUDAGraphTrees`：`cudagraphify_impl` 按动态整数维度（`fn_cache[int_key]`）分别建树并受 `cudagraph_dynamic_shape_rerecord_limit` 约束，树内靠共享私有池、分叉时池状态 checkpoint 与 `check_invariants` 存活检查省去重复显存开销，却对 CPU 算子、自由 unbacked 符号与修改 eager 输入直接跳过捕获。

---

## 1. 从一个真实场景开始

在 [03.01 CUDA Graph](../01-cuda-graph-replay/README.md)、[03.02 `torch.compile`](../02-torch-compile-guards/README.md) 与 [03.03 CUDA Caching Allocator](../03-cuda-caching-allocator/README.md) 中，我们已经各自打通了固定地址图重放、Dynamo 图捕获与显存池复用。但把真实的大模型推理或变长训练脚本放进 `torch.compile(model, mode="reduce-overhead", dynamic=True)` 时，工程团队常连续撞上三个看似矛盾的现象：

1. **开了 `dynamic=True`，为什么 `batch=1` 还是重编译？** 线上请求以 `batch=2, 4, 8` 跑得好好的，突然来了一个单条请求 `batch=1`，监控立刻弹出一次几十毫秒的编译尖刺；而如果在特征过滤里写了一行 `idx = x.nonzero()` 再判断 `if idx.shape[0] > 0`，编译期干脆直接崩溃报错 `GuardOnDataDependentSymNode`。
2. **进了 Inductor 后端，为什么有的算子能融合，有的却死活拆成好几个 Kernel？** 一段 `torch.mm(x, w)` 后接 `+ 1.0`、`.relu()`、再同时算 `.sum(dim=-1)` 与 `.max(dim=-1)`，Profiler 里往往看到 `mm` 单独占一个外部调用，而后面的双归约与逐元素加法却合进了一个融合内核；更神奇的是，同一份带符号维度 `s0` 的融合代码，遇到 `transpose` 后的非连续布局竟能不用重新写循环就完成合并访存。
3. **CUDA Graph 明明要求固定地址和固定形状，为什么 `mode="reduce-overhead"` 碰到 `batch=2, 4, 8` 还能正常跑，但尺寸一多显存就悄悄涨上去，或者某段子图突然打印 `skipping cudagraphs` 退回 Eager？**

把这三个现象拆透，正是打通 PyTorch 2 编译器中后端的关键。本节围绕唯一主问题展开：

> **`torch.compile`（Inductor 后端）怎样通过 Symbolic Shapes 符号推导、Scheduler 融合调度与 Triton 符号索引下降处理动态形状，又如何用 CUDAGraphTrees 在动态尺寸、分支图路径与私有显存池之间划出编译与捕获边界？**

---

## 2. 先补齐必要基础

为了不让编译器术语把问题讲玄，我们先从四个可以亲手数清楚的小问题出发，把每个机制的最小例子推演一遍。

### 2.1 Backed vs Unbacked `SymInt`：为什么 `dynamic=True` 还会对 `0` 和 `1` 重编译？

先看一个只有 1 行计算的测试：输入张量 `x` 形状为 `(B, 4)`，依次喂入 `B = 2, 4, 1, 5`。在 `03.02` 我们看到，若开 `dynamic=True`，人们直觉上会以为“整条序列只需要编译 1 次”。然而在 `PyTorch 2.15.0` 上实测（见第 3 节），累计编译次数却是 **`1 -> 1 -> 2 -> 2`**（在 `B = 1` 时发生了第 2 次编译！）。

为什么会这样？关键在于 `ShapeEnv` 创建符号时的两类完全不同的整数对象（参见官方源码 `symbolic_shapes.py#L5978-L6039`）：

1. **Backed `SymInt`（带提示值的可守卫符号，记为 `s0`, `s1`, ...）**：
   - 当输入张量 `x` 以具体大小 `B = 2` 进入编译时，`ShapeEnv` 把真实运行值 `2` 存进 `backed_var_to_val` 作为**提示值（`hint`）**，以便编译过程中遇到 `if`、广播或连续性检查时能借 `hint` 判断走哪条路径，并在编译产物外侧挂接对应的运行期 **guard**。
   - 但框架在创建正整数符号时默认开启 `specialize_zero_one=True`：
     - 如果首次见到的维度值恰好是 `0` 或 `1`，`ShapeEnv` 直接返回静态常量 `sympy.S.Zero` 或 `sympy.S.One`（立刻特化，不分配符号）；
     - 如果首次见到的维度值 `>= 2`（本例 `B = 2`），它虽然分配了符号 `s0`，却会顺手加一条隐式断言 **`s0 > 1`**（即值域 `ValueRanges[2, inf)`），因为 `0`（空张量）和 `1`（广播退化、stride 消除）会彻底改变后续算子的连续性与广播分支！
   - 于是当第 3 次传入 `B = 1` 时，它违背了 `s0 >= 2` 的默认隐式 guard，被迫重编译并生成一份维度 `0` 静态特化为 `1` 的新图。

2. **Unbacked `SymInt`（无提示值的盲符号，记为 `u0`, `u1`, ...）**：
   - 有两类来源会生成 unbacked `SymInt`：一是 `.nonzero()`、`.item()` 等**数据相关算子**（编译期只追踪占位形状，根本不知道张量里有多少个非零元素，因此 `hint=None`）；二是用户显式调用 `torch._dynamo.decorators.mark_unbacked(t, dim)`。
   - Unbacked 符号采用**尺寸无感知推理（oblivious-size reasoning）**：默认不做 `0/1` 特化，符号值域为 `[0, inf)`（对于 size-like 符号）或 `[-inf, inf)`（一般标量）。因此上面同一组 `B = 2, 4, 1, 5` 若用 `mark_unbacked` 标记第 0 维，从头到尾只编译 **1 次**！

### 2.2 为什么 unbacked `SymInt` 遇上 `if` 就报错，`torch._check` 与 `torch.where` 怎样救场？

天下没有免费的午餐。既然 `u0` 没有 `hint`，也没有运行期 guard（它发生在图内部，无法在图入口前提前校验），编译器遇到分支 `if u0 > 0:` 时，就必须回答：“**在未知运行数值的前提下，`u0 > 0` 到底永远为真、永远为假，还是都有可能？**”

`ShapeEnv.evaluate_expr` 沿着符号的 `ValueRanges` 区间做静态判定：
- **情况 A（区间单调一致）**：如果代码写的是 `if u0 >= 0:`，由于 size-like 符号默认值域 `[0, inf)` 上每个整数都满足 `>= 0`，`evaluate_expr` 无需读取 `hint` 就能静态判定为 `True`，顺利通过。
- **情况 B（区间跨过分界点）**：如果代码写的是 `if u0 > 0:`，区间 `[0, inf)` 里既包含 `0`（使条件为 `False`），也包含 `1, 2, ...`（使条件为 `True`）。此时没有 `hint` 也不能建 guard，`evaluate_expr` 直接抛出 **`GuardOnDataDependentSymNode`**（在 `torch.compile` 中包装为 `UserError`）。

工程上有两种截然不同的解法：
1. **用 `torch._check(u0 >= 1)` 收窄值域**：`torch._check` 会把一条**延迟运行期断言（deferred runtime assert）**写进图里，同时在编译期把 `u0` 的 `ValueRanges` 从 `[0, inf)` 收窄到 `[1, inf)`。此后 `evaluate_expr` 再碰到 `u0 > 0` 就能静态证明恒为 `True`，零重编译通过（代价是若运行期真的出现 `u0 == 0`，该断言会报错退出）。
2. **用 `torch.where(cond, a, b)` 把控制流降为数据流**：在两条分支形状合法、无副作用的前提下，用掩码张量替代 Python `if`，让编译器根本不必在 trace 期求值 `evaluate_expr`（代价是运行期会同时计算两路表达式或增加一次选择掩码）。

### 2.3 Inductor `Scheduler` 的融合边界与 `ModularIndexing` 符号索引

穿过前端 Dynamo 与 AOTAutograd，符号维度（`s0`, `u0`）连同计算图一起交给了 **TorchInductor**。在 Inductor 里，一个算子被降为循环级 IR（Loop-level IR）：
- **逐元素循环（`Pointwise`）** 与 **归约循环（`Reduction`）** 分别记录各自的迭代域 `iter_ranges`、归约域 `reduce_ranges` 以及精确的读写内存依赖 `MemoryDep(buffer, index)`。
- **外部内核（`ExternKernel`，如 cuBLAS `torch.mm`／`addmm`）** 是黑盒库函数调用。

当 `Scheduler` 遍历节点尝试融合（合并进同一个生成的 Triton／C++ 内核）时，必须同时跨过四道门（`scheduler.py#L11631-L12270`、`simd.py#L3251-L3405`）：
1. **放置一致性**：两个节点必须位于相同的 `stream` 与 `mempool`（`_fusion_blocked_by_placement`）。
2. **外部内核屏障**：普通 `ExternKernelSchedulerNode` 无法与前驱或后继循环融合（除非开启 `max_autotune` 等选项走专门的 Template Prologue／Epilogue 模板融合）。
3. **迭代与归约域匹配**：两个归约节点（例如同输入上的 `max` 与 `sum`）要融合，必须拥有一致的 `(iter_numel, reduce_numel)`（或满足特定 Mix-Order / Nested Reduction 契约）；归约与后继逐元素节点融合时，后继 `Pointwise` 的迭代域必须匹配前驱归约输出的元素数。
4. **`MemoryDep` 索引对齐与无环门限**：在 `can_fuse_vertical` 中，生产者写入的 `MemoryDep("buf0", x0)` 必须和消费者读取的 `MemoryDep("buf0", ...)` 索引表达式严格对齐（例如写入 `x0` 而读取 `x0 + 1` 的移位读取会被拒绝），且合并后不能在调度图中引入环路或冲破峰值显存保护门限。

一旦融合完成，怎么把符号形状的多维张量访问生成一段通用于任意 `s0` 的 Triton 索引代码？Inductor 在 `TritonKernel.indexing()` 中把多维坐标展开与平铺一维索引 `xindex` 之间用两个基本符号算子连接起来：
- **整除（`FloorDiv`）**：`xindex // D`，剥离低维，取出高位坐标；
- **模索引（`ModularIndexing(xindex, base, modulo)`）**：定义为 `(xindex // base) % modulo`，取出中间或最内层维度坐标。

再乘上各维的真实 `stride` 求和，哪怕原张量做过 `transpose` 变成非连续布局（回顾 [01.01 Tensor 的 shape 与 stride](../../01-tensor-and-numerics/01-tensor-shape-stride-contiguity/README.md) 与 [11.01 Triton 指针算术](../../11-kernel-engineering-and-triton/01-triton-block-programming-and-memory-pointers/README.md)），生成的 Kernel 依然只是把 `xindex = xoffset + tl.arange(0, XBLOCK)` 代入这条符号步长表达式并配上 `xmask = xindex < xnumel`，无需物化中间 `contiguous()` 拷贝！

### 2.4 CUDAGraphTrees：动态形状与多分支图下的捕获与显存边界

最后一道边界发生在 `mode="reduce-overhead"`（即默认开启 `CUDAGraphTrees`）。在 [03.01](../01-cuda-graph-replay/README.md) 我们知道单个 CUDA Graph 死卡两条铁律：**地址必须固定、控制流不能分叉**。如果模型存在 graph break（如 `Graph 1 -> if cond -> Graph 2 / Graph 3 -> Graph 4`）或者存在动态输入形状，`CUDAGraphTrees` 用两级结构化缓存破解困局，但同时立下五条明确边界（`cudagraph_trees.py#L430-L524`、`#L2112-L2862`）：

1. **外层按动态整型键分桶（`cudagraphify_impl` 的 `fn_cache[int_key]`）**：每个不同的动态维度组合（如 `(2, 8)` 与 `(4, 8)`）会各自录制独立的 CUDAGraph 树。为了防止无限种输入尺寸把显存吃光（在 CUDA 12.4 + 驱动 550 之前，每个录制进图的 kernel 还要额外消耗约 **`64 KiB`** 设备元数据显存），引擎提供 `cudagraph_dynamic_shape_rerecord_limit`（超限后新尺寸回退 Eager，已录制尺寸继续 Replay）以及 `cudagraph_skip_dynamic_graphs`（遇到符号形状直接跳过整图捕获）。
2. **树内共享单一私有显存池 + 分叉点 Checkpoint**：同一棵树上的所有节点共享一个分配器私有池（Private Pool）。正常沿着 `G1 -> G2 -> G4` 跑完一轮后，下一轮从 `G1` 分叉进入未录制过的 `G3` 时，管理器的私有池里并没有记录上次 `Replay` 期间的块释放动作；因此 `CUDAGraphTreeManager` 会先把私有池回滚检查点（Checkpoint）到 `G1` 刚结束时的状态——**保住 `G1` 仍存活的输出地址不被踩坏，同时把已死亡的 `G2/G4` 缓冲空间让给 `G3` 复用**。
3. **跨图存活契约检查（`check_invariants`）**：如果用户代码保留了上一轮树节点的某个输出引用（破坏了录制时记录的 `expected_dead_indices_before_graph`），重放会覆盖该存活张量，因此检查失败并触发在树上分叉重录（或启用用户可见输出克隆）。
4. **三类输入的原地修改（Input Mutation）区分**：
   - **参数／Buffer 与先前的 CUDAGraphTrees 输出**：地址本就固定（或由管理树控制），允许就地修改（`cudagraph_support_input_mutation=True`）；
   - **来自 Eager 外部的输入张量**：地址每步都变，运行前必须先 `copy_` 到静态输入缓冲区；如果图内原地修改它，外面的 Eager 张量根本收不到更新，因此直接跳过 CUDAGraph（日志 `skipping cudagraphs due to mutated inputs`）。
5. **硬性不可捕获算子与边界**：含 CPU 算子、跨多设备算子（NCCL 单卡内聚合除外）、自由 unbacked 符号输出或 `aten._local_scalar_dense`（`.item()`）／`run_with_rng_state` 等不兼容算子时，子图退回普通 Inductor 执行。

---

## 3. 用具体例子走一遍

下面用三组可逐行手算、且已在本机 `PyTorch 2.15.0 CPU` 与模拟器（[code/answers.py](code/answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）上全量复算一致的具体数字例子，把上面三条链路串联成完整的图景。

```mermaid
flowchart TB
  IN["输入张量形状或数据操作<br/>batch=2 / batch=1 / x.nonzero()"] --> POL{"ShapeEnv 符号策略<br/>symbolic_shapes.py"}
  POL -->|"dynamic=True 且 val >= 2<br/>specialize_zero_one=True"| BK["Backed SymInt s0<br/>提示 hint=2，默认范围 [2, inf)"]
  POL -->|"val in {0, 1} 且未关闭 0/1 特化"| Z1["立即静态特化为 0 或 1<br/>触发重编译"]
  POL -->|"mark_unbacked / nonzero()"| UB["Unbacked SymInt u0<br/>hint=None，范围 [0, inf)"]
  UB -->|"if u0 > 0 无约束"| DDE["GuardOnDataDependentSymNode<br/>编译中止或 graph break"]
  UB -->|"torch._check(u0 >= 1) 或 torch.where"| FX
  BK -->|"s0 >= 2 等 guards 挂接编译产物"| FX["FX Graph + AOTAutograd<br/>符号维度传递"]
  Z1 --> FX
  FX --> SCH{"Inductor Scheduler 融合门<br/>scheduler.py / simd.py"}
  SCH -->|"ExternKernel (如 torch.mm)<br/>或 MemoryDep / stream 不匹配"| SEP["拆分为独立 Kernel<br/>中间缓冲落回 HBM"]
  SCH -->|"Reduction + Pointwise / 同组 Reduction<br/>MemoryDep 一致"| FUS["FusedSchedulerNode<br/>寄存器／SRAM 驻留，省去 HBM 读写"]
  FUS --> TRI["Triton / SIMD 代码生成<br/>triton.py indexing()"]
  TRI --> MOD["符号索引下降<br/>s * (xindex // (D1*D2)) + ModularIndexing + XBLOCK 掩码"]
```

（可重建图源：[figures/symbolic-shapes-and-inductor-pipeline.mmd](figures/symbolic-shapes-and-inductor-pipeline.mmd)）

### 3.1 例子一：`batch = 2 -> 4 -> 1 -> 5` 的 `0/1` 特化与 `mark_unbacked` 对照

对函数 `fn(x) = (x * 2.0 + 1.0).sum(dim=-1)` 依次喂入形状 `(2, 4)`、`(4, 4)`、`(1, 4)`、`(5, 4)`：

| 步骤 | 输入形状 | `dynamic=True`（实机 + 模型） | `mark_unbacked(t, 0)`（实机 + 模型） |
| --- | --- | --- | --- |
| 第 1 次 | `(2, 4)` | 编译第 `1` 份图，符号化为 `(s77, s27)`（模型记 `s0 >= 2`） | 编译第 `1` 份图，符号化为 `(u0, 4)`（范围 `[0, inf)`） |
| 第 2 次 | `(4, 4)` | `4 >= 2`，命中第 `1` 份图（累计 `1`） | 命中第 `1` 份图（累计 `1`） |
| 第 3 次 | `(1, 4)` | **重编译**第 `2` 份图：`1` 违背 `s0 > 1`，第 0 维静态特化为 `1`（累计 `2`） | 无需特化，直接命中第 `1` 份图（累计 **`1`**） |
| 第 4 次 | `(5, 4)` | `5 >= 2`，命中第 `1` 份图（累计 `2`） | 命中第 `1` 份图（累计 **`1`**） |

实机 `PyTorch 2.15.0` 计数后端捕获到的真实调用记录为：`dynamic_true_calls = [(1, ['s77', 's27', "('2', '4')"]), (2, ['s27', "('1', '4')"])]`，而 `mark_unbacked_calls = [(1, ['u0', "('2', '4')"])]`；同时，在 `idx = x.nonzero()` 后直接判断 `if idx.shape[0] > 0:` 时，实机稳定抛出 `UserError: ... Could not guard on data-dependent expression u0 > 0`，加入 `torch._check(idx.shape[0] > 0)` 后即可在 `fullgraph=True` 下正确返回 `2.0`（完整记录见 [results.json](evidence/runs/cpu/results.json#L187-L220)）。

### 3.2 例子二：Inductor 融合账本与 `ModularIndexing` 步长偏移手算

考虑本机 `TORCH_LOGS="fusion"` 实测捕获的四节点计算链（`s0 = 64`，FP16／BF16 每元素 `2 B`，`K = 16`）：
- `op0_mm`（`ExternKernel`）：读 `x (64×16)` 与 `w (16×16)`，写 `buf0 (64×16)`；
- `op1_max`（`Reduction`，`iter=(64,), reduce=(16,)`）：读 `buf0 (1024)`，写 `buf1 (64)`；
- `op2_sum`（`Reduction`，`iter=(64,), reduce=(16,)`）：读 `buf0 (1024)`，写 `buf2 (64)`；
- `op3_epilogue`（`Pointwise`，`iter=(64,)`）：读 `buf1 (64)` 与 `buf2 (64)`，写 `out (64)`。

按四步手算融合结果与 HBM 流量：
1. **未融合基线**：为简化符号字节账本，教学模型统一按每个读／写端口计 `iter_numel × reduce_numel`（即 `op0_mm` 的两个输入按 `64×16 = 1024` 元素统一估算，不单独扣减权重矩阵 `w` 的 `16×16` 尺寸差异；该口径不影响后段融合对中间张量 `buf1`／`buf2` 的字节节省量）：`op0_mm` 为 `(2×1024 + 1024)×2 = 6,144 B`、`op1_max` 为 `(1024 + 64)×2 = 2,176 B`、`op2_sum` 为 `(1024 + 64)×2 = 2,176 B`、`op3_epilogue` 为 `(2×64 + 64)×2 = 384 B`，合计 **`10,880 B`**。
2. **融合调度（对照实机 [inductor_fusion_log.txt](evidence/runs/inductor_fusion_log.txt)）**：
   - `op0_mm` 因 `op_kind == "extern"` 在常规调度门被拦下，独立成组 `("op0_mm",)`；
   - Round 1 将同迭代域、同归约域且共享读 `buf0` 的 `op1_max` 与 `op2_sum` 合并为 `FusedSchedulerNode`；
   - Round 2 将与归约输出 `iter=(64,)` 匹配的后继 `op3_epilogue` 垂直融合为 `("op1_max", "op2_sum", "op3_epilogue")`。
3. **节省流量**：中间张量 `buf1`（`64 × 2 = 128 B`）与 `buf2`（`64 × 2 = 128 B`）全部留在寄存器里直接喂给 `op3_epilogue`，省去“写回 HBM + 再读出”各一次，净省 **`(128 + 128) × 2 = 512 B`**（融合后 `10,368 B`）。
4. **Triton 符号索引下降**：设输出三维张量逻辑形状为 `(4, 8, 16)`，若它发生过转置（后两维交换），物理步长为 `(128, 1, 8)` 而非连续 `(128, 16, 1)`。Inductor 对一维线程全局索引 `xindex = 19` 生成如下地址公式：
   $$\text{offset}(x) = s_0 \cdot \lfloor x / (D_1 D_2) \rfloor + s_1 \cdot \text{ModularIndexing}(x, D_2, D_1) + s_2 \cdot \text{ModularIndexing}(x, 1, D_2)$$
   代入 $D_1 = 8, D_2 = 16, x = 19$：
   - 第 0 维坐标 $i_0 = 19 // 128 = 0$；
   - 第 1 维坐标 $i_1 = (19 // 16) \bmod 8 = 1$；
   - 第 2 维坐标 $i_2 = 19 \bmod 16 = 3$。
   连续布局下偏移为 $0\times 128 + 1\times 16 + 3\times 1 = \mathbf{19}$；转置布局 `(128, 1, 8)` 下偏移自动变为 $0\times 128 + 1\times 1 + 3\times 8 = \mathbf{25}$。

### 3.3 例子三：CUDAGraphTrees 的分叉树、Pool Checkpoint 与元数据代价

下面看一个含 graph break 的两分支函数 `G1 -> (G2 或 G3) -> G4`，以及动态形状超限场景（对应 [results.json](evidence/runs/cpu/results.json#L131-L185)）：

```mermaid
flowchart TB
  CALL["调用编译后图<br/>(function_id, shape_key, inputs)"] --> GATE{"静态／运行时准入检查<br/>compile_fx.py / cudagraph_trees.py"}
  GATE -->|"CPU op / 自由 unbacked / 修改 eager 输入 /<br/>cudagraph_skip_dynamic_graphs=True"| EAGER["跳过 CUDAGraph<br/>回退普通 Inductor 执行"]
  GATE -->|"通过准入"| KEY{"查找 fn_cache[shape_key]"}
  KEY -->|"新 shape 且达到<br/>cudagraph_dynamic_shape_rerecord_limit"| EAGER2["新 shape 退回 Eager<br/>已录制的 shape 仍可 Replay"]
  KEY -->|"未超出限制"| WARM{"是否已完成 Warmup?"}
  WARM -->|"否"| RUNW["Run Warmup (Eager)<br/>初始化 cuBLAS/Triton 缓存"]
  WARM -->|"是"| MATCH{"检查当前树节点子节点<br/>check_invariants()"}
  MATCH -->|"shape 与存活状态<br/>expected_dead_indices 一致"| REPLAY["CUDAGraph.replay()<br/>单次提交，复用私有显存池"]
  MATCH -->|"分叉到新路径 G3 或<br/>keep_previous_output_alive 冲突"| CKPT["Checkpoint 私有池状态<br/>保护存活输出，回收死节点缓冲"]
  CKPT --> REC["录制新树节点 (+64 KiB/kernel 元数据)<br/>挂载到当前父节点下"]
```

（可重建图源：[figures/cudagraph-trees-lifecycle.mmd](figures/cudagraph-trees-lifecycle.mmd)）

手算路径演变与显存账本（每节点工作缓冲 `4 MiB`，每节点 `8` 个 kernel，旧驱动按 `64 KiB/kernel` 计图元数据）：
1. **首轮 `G1 -> G2 -> G4`**：各子图先经历 `warmup:G1 -> warmup:G2 -> warmup:G4`；
2. **次轮 `G1 -> G2 -> G4`**：沿树干依次录制 `record:G1#n1 -> record:G2#n2 -> record:G4#n3`；
3. **第三轮分叉到 `G3`**：先命中 `replay:G1#n1`，遇到未预热的 `G3` 先运行 `warmup:G3`；第四轮重入时先 `replay:G1#n1`，发现要从已有子节点 `G2#n2` 的父节点 `G1#n1` 分叉出 `G3#n4`，触发 **`1` 次私有池 Checkpoint**，随后录制 `G3#n4 -> G4#n5`（注意 `G4` 因来自 `G3` 的新输入地址不同，必须在 `G3#n4` 下重新录制一份 `G4#n5`）。最终全树共录制 **`5`** 个节点，总图元数据为 $5 \times 8 \times 64\text{ KiB} = \mathbf{2,621,440\text{ B}}$（约 `2.5 MiB`），而因共享池并回收死节点，峰值缓冲占用维持在 **`4,194,304 B`（`4 MiB`）**。
4. **动态尺寸超限示例**：设 `rerecord_limit = 2`，先后以 `(2, 8)`（预热 + 录制 `F#n1`）、`(4, 8)`（录制 `F#n2`）、`(8, 8)`、`(2, 8)` 调用：第 3 个新形状 `(8, 8)` 因已录满 `2` 个尺寸而触发 `eager_limit:F`，而第 4 次回到 `(2, 8)` 依然可以命中 `replay:F#n1`！

---

## 4. 从原理走到当前代码

以下源码定位均核验于官方 PyTorch 仓库默认分支 `main` 的固定 commit `afffe6ec18d6da5b23a0b90e208c0f4977b3acd7`（检索时间 `2026-12-18T11:02:10+08:00`；远端最新稳定发布 tag 为 `v2.16.0` `27e20e8715c941909a0fabc8d9efb408936a04b1`，本机实测为 `PyTorch 2.15.0 CPU`）。完整归档与永久链接见 [references.md](references.md)。

### 4.1 `ShapeEnv` 的符号分配、`0/1` 特化与 `evaluate_expr`

读这段代码前要回答的核心问题是：**`0/1` 特化、unbacked 符号和 `torch._check` 在源码里究竟落在哪几个函数里？**

1. **符号铸造与 `0/1` 特化**：在 [`symbolic_shapes.py#L5978-L6039`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L5978-L6039) 中，当 `val in (0, 1) and specialize_zero_one` 为真时直接返回 `sympy.S.Zero` / `sympy.S.One`；而对 `val >= 2` 的正整数，代码执行 `self._add_assertion(sympy_expr > 1)` 并把值域设为 `[2, inf)`，源码注释也直接提示“要避开 framework 触发的 0/1 特化，可尝试 `mark_unbacked`”。
2. **Unbacked 符号与控制流异常**：[`create_unbacked_symint`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L5689-L5715) 创建 `SymT.UNBACKED_INT` 符号并传 `hint=None` 进 `SymNode`。随后每当 Python 或 C++ 触发条件判断，都会走入 [`ShapeEnv.evaluate_expr`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L8743-L8776)：如果表达含 unbacked 符号、`fallback_value is None` 且 `_maybe_evaluate_static` 无法靠已有约束化简出常量布尔值，就直接抛出 [`GuardOnDataDependentSymNode`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L195-L215)。
3. **约束注入**：`torch._check` 最终调用 [`constrain_symbol_range`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/fx/experimental/symbolic_shapes.py#L9381-L9394) 与 `_add_assertion` 更新 `var_to_range`，从而让后续静态判定成功。

### 4.2 Inductor `Scheduler` 融合打分与 `TritonKernel.indexing`

读这段代码前要回答的核心问题是：**调度器怎样同时保证融合既合法又划算，且生成的代码怎样适配动态符号形状？**

1. **四重融合门控**：[`Scheduler.can_fuse`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L11631-L11785) 先检查跨 stream／mempool 拦截（`_fusion_blocked_by_placement`）、`ExternKernelSchedulerNode` 拦截（仅支持 `can_fuse_epilogue()` 的 `UserDefinedTritonKernel` 例外）、再交由后端 [`SIMDScheduling.can_fuse`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/codegen/simd.py#L3251-L3405) 核验归约/逐元素迭代空间与循环序；垂直依赖的精确索引校验则由 [`can_fuse_vertical`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L12186-L12270) 遍历 `MemoryDep` 完成，最后才做环路检测与峰值显存预算门检。
2. **收益优先级**：[`score_fusion_memory`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/scheduler.py#L12618-L12720) 累加两个节点共享的 `MemoryDep` 字节估计值（`dep_size_hint`），若无直接生产者-消费者依赖但读同一批输入缓冲（水平融合），再按缓冲重叠比例给予局部性加分。
3. **符号索引与块指针准入**：[`TritonKernel.indexing`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/codegen/triton.py#L4554-L4688) 从 `index.free_symbols` 中收集 `range_tree` 掩码变量（`xmask`／`rmask`），同时排除 `SymT.SIZE`／`SymT.UNBACKED_INT` 等形状符号本身（它们不生成循环越界掩码，只作为维度上界和步长系数）；若索引能匹配 `FloorDiv` 与 `ModularIndexing` 组成的仿射块模式且满足 32 位索引与非间接访存条件，才会进一步触发 `block_ptr` 或 Hopper TMA 块加载。

### 4.3 `CUDAGraphTrees` 外层键控与树内生命周期管理

读这段代码前要回答的核心问题是：**动态尺寸和分支图分别由谁管，什么时候会跳过 CUDAGraph？**

1. **图编译前准入拦截**：在 [`compile_fx.py#L2060-L2135`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/compile_fx.py#L2060-L2135) 中，若配置了 `cudagraph_skip_dynamic_graphs=True` 且存在符号输入（未开启按分区拆图时），或 `get_first_incompatible_cudagraph_node` 检出不兼容算子（如 `aten._local_scalar_dense`、`run_with_rng_state`），就会写上 `disable_cudagraphs_reason` 直接放弃包装。
2. **动态形状外层分桶**：[`cudagraphify_impl`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L430-L524) 在 `deferred_cudagraphify` 阶段抽取实参中的整数值拼成 `int_key`，查 `fn_cache[int_key]`：超出 `cudagraph_dynamic_shape_rerecord_limit` 后新形状走 `run_eager`，旧形状继续走各自录好的图树。
3. **树内路径与私有池切换**：[`CUDAGraphTreeManager._run`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L2717-L2862) 先排查 `_update_non_cudagraph_managed_mutation`（若修改了非受管的 eager 输入则置位 `skip_cudagraph`），未预热时在 `ExecutionState.EXECUTION` 下调用 `apply_checkpoint_execution_state_in_allocator()` 保护私有池后运行 Eager 预热；匹配子节点时调用 [`check_invariants`](https://github.com/pytorch/pytorch/blob/afffe6ec18d6da5b23a0b90e208c0f4977b3acd7/torch/_inductor/cudagraph_trees.py#L2112-L2184)，连续校验受管输入指针（C++ 快速路径 `_tensors_data_ptrs_at_indices_equal`）、`expected_dead_indices_before_graph` 存活契约及静态参数地址，任一不符即记录原因并分叉重录。

---

## 5. 工程上怎样选择与验证

下表对比生产环境中动态形状与 `CUDAGraphTrees` 常见决策的收益与反噬边界：

| 工程选择 | 主要收益 | 适用前提 | 典型代价／反噬场景 | 排障／观测抓手 |
| --- | --- | --- | --- | --- |
| `dynamic=True`（默认 `0/1` 特化） | 少写标注，常见 `>= 2` 批量变化只编一次 | 线上请求维度稳定 `>= 2` 且分支不随尺寸翻盘 | 遇到 `batch=0` 或 `1` 立即重编译；大规模模型可能触发大量符号约束与保守融合退化 | `TORCH_LOGS="dynamic,guards,recompiles"` |
| `mark_unbacked` + `torch._check` | 彻底消除 `0/1` 特化重编译；支撑 `.nonzero()` 等数据相关尺寸 | 可明确说出合法区间下界（如 `>= 1`），无隐藏语义特化依赖 | 忘记补 `torch._check` 或改写为 `torch.where` 时编译期抛 `GuardOnDataDependentSymNode` | `TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="u0"` |
| Inductor 默认融合 vs `max_autotune` | 消除中间激活 HBM 往返读写，提升访存密集段带宽利用率 | 共享同 stream／mempool 与一致 `MemoryDep` | `ExternKernel`（cuBLAS）阻断默认融合；开启 `max_autotune` 模板融合会显著拉长首次编译时间与搜索开销 | `TORCH_LOGS="fusion,output_code"` |
| `mode="reduce-overhead"`（CUDAGraphTrees） | 大幅削减高频小 kernel CPU launch 延迟，且跨分支共享私有池显存 | 候选离散尺寸有限（如桶化 `bs in {1,2,4,8,16}`）、无 CPU／eager 原地写 | **连续变长序列**每换一个长度录一棵树：触发旧驱动 `64 KiB/kernel` 元数据爆显存或频繁重录负优化 | `cudagraph_dynamic_shape_rerecord_limit`、`cudagraph_skip_dynamic_graphs=True`、桶化 Padding |

> **实测与估算边界提示**：本节中的 `dynamic=True` 两次编译、`mark_unbacked` 单次编译、`GuardOnDataDependentSymNode` 报错、`torch._check` 通过以及 Inductor 四节点 `ExternKernel` + 融合日志均在 **macOS arm64 / Python 3.12.16 / PyTorch 2.15.0 CPU** 上实际运行测得；而 `CUDAGraphTrees` 多分支状态切换、私有池 Checkpoint 与 `ModularIndexing` 非连续步长计算通过可验证 CPU 模型对照源码运行校验；真实 NVIDIA GPU 上的 Triton PTX／SASS 生成质量、CUDA Graph 元数据显存占用及端到端时延加速比需要具体 CUDA 卡与驱动实测确认。

---

## 6. 代码练习

本节两道练习均可在普通 CPU 环境完整运行并自动验证。起始模板见 [code/exercises.py](code/exercises.py)，完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

### 练习一：建立 Symbolic Shapes 守卫与 Unbacked 分支判定模型

**目标**：理解为什么 `dynamic=True` 遇到 `batch=1` 仍会触发重编译，以及 `mark_unbacked`、`torch._check` 和 `torch.where` 如何改变编译行为。

**任务**：在 [code/exercises.py](code/exercises.py) 中实现以下两个函数：
1. `simulate_symbolic_shape_sequence(steps, *, specialize_zero_one=True)`：
   - 输入：多轮张量维度元组 `steps`（每个维度由 `DimensionSpec(value, mode, name)` 描述，`mode` 为 `"static" | "dynamic" | "unbacked"`）与开关 `specialize_zero_one`。
   - 要求：
     - 对 `"static"` 维度记录精确相等 guard；
     - 对 `"dynamic"` 维度，当 `specialize_zero_one=True` 且 `value in (0, 1)` 时立即特化为静态常量，否则铸造 `s_k` 并附带 `s_k >= 2` 隐式约束；
     - 对 `"unbacked"` 维度铸造 `u_k`（值域 `[0, inf)`，不做 `0/1` 特化）；
     - 若输入维度满足已有缓存条目的所有 guard 则复用（`recompiled=False`），否则新增条目（`recompiled=True`）并返回每一步的累计编译次数与 guard 摘要。
2. `evaluate_unbacked_branch(predicate_op, rhs, *, check_lower_bound=None, check_upper_bound=None, use_torch_where=False)`：
   - 输入：对默认 `[0, inf)` 的 unbacked 符号 `u0` 执行比较 `u0 <predicate_op> rhs`，可选 `torch._check` 上下界或 `use_torch_where` 改写。
   - 要求：若 `use_torch_where=True` 则直接成功降级为数据流；若区间在 `[lo, hi]` 上全为真或全为假，返回静态判定结果；若区间跨过阈值（如默认 `[0, inf)` 上判断 `u0 > 0`），返回失败且 `error_type="GuardOnDataDependentSymNode"`；对矛盾上下界（`up < lo`）及非法 `bool`／负整数抛出 `ValueError`。

**验收条件**：传入 `(2, 4) -> (4, 4) -> (1, 4) -> (5, 4)` 时，`dynamic` 模式累计编译次数序列为 `[1, 1, 2, 2]`，`unbacked` 模式为 `[1, 1, 1, 1]`；`u0 > 0` 默认失败而 `check_lower_bound=1` 静态判定为 `True`；结果需与真实 PyTorch `torch.compile` 探针行为一致。

<details>
<summary>详解与参考答案</summary>

- **解题思路**：
  1. `ShapeEnv` 之所以在 `dynamic=True` 下对 `batch=1` 重编译，本质上是 `specialize_zero_one=True` 把第一轮 `val=2` 绑定进了 `s0 > 1` 区间（只允许 `>= 2`），第 3 轮 `val=1` 落出该区间，触发新增静态条目 `d0 == 1`。
  2. unbacked 符号 `u0` 的默认区间是 `[0, inf)`：判定 `u0 >= 0` 对所有非负整数恒真，所以能静默通过；而 `u0 > 0` 在 `0` 为假、在 `>= 1` 为真，因此不加 `torch._check(u0 >= 1)` 收缩下界就无法静态决断。
- **参考实现**：
  - `simulate_symbolic_shape_sequence`：[code/answers.py#L163-L209](code/answers.py#L163-L209)（匹配与铸造辅助函数见 `#L86-L160`）
  - `evaluate_unbacked_branch`：[code/answers.py#L212-L257](code/answers.py#L212-L257)（区间求解见 `#L260-L314`）
  - 真实 PyTorch 2.15.0 对照探针：`run_pytorch_symbolic_probe`（[code/answers.py#L854-L865](code/answers.py#L854-L865)）
- **运行命令与实测结果**：
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
  PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
  ```
  实测 `dynamic_01_trap` 编译次数为 `[1, 1, 2, 2]`，`mark_unbacked_sequence` 为 `[1, 1, 1, 1]`，实机 `PyTorch 2.15.0` `dynamic_true_calls` 同样触发 `2` 次后端调用而 `mark_unbacked_calls` 仅 `1` 次（输出见 [evidence/runs/cli.txt](evidence/runs/cli.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）。
- **常见错误与边界**：
  - 误把 Python `bool` 当作 `int` 传给维度值或阈值（`isinstance(True, int)` 在 Python 为 `True`），需显式拦截 `bool`；
  - `torch._check` 给出矛盾边界（如 `lo=5, hi=2`）时应立即报错，避免后续空区间给出错误真值。

</details>

### 练习二：实现 Inductor 融合账本、`ModularIndexing` 步长下降与 `CUDAGraphTrees` 状态机

**目标**：模拟编译后端的两条核心边界——为什么有的算子组能融合减访存而有的不行，以及 `CUDAGraphTrees` 在分支重录、私有池回收和超限回退时的精确行为。

**任务**：在 [code/exercises.py](code/exercises.py) 中实现以下两个函数：
1. `plan_inductor_fusion_and_indexing(nodes, *, sym_bindings, tensor_shape=(4, 8, 16), tensor_strides=(128, 16, 1), sample_xindex=19)`：
   - 对输入的 `SchedulerNodeSpec` DAG（含 `op_kind`、`iter_ranges`、`reduce_ranges`、`reads`/`writes`、`stream_id`/`mempool_id` 与索引表达式），按 stream／mempool 一致性、`extern` 屏障、归约／逐元素迭代域匹配与 `MemoryDep` 索引匹配执行贪心拓扑融合，记录拒绝原因与融合前后 HBM 读写总字节（假设组内独占消费的中间缓冲留在寄存器／SRAM 中，节省写回与读出各一次）；
   - 同时为三维张量计算 `FloorDiv` + `ModularIndexing` 线性索引表达式并求值 `sample_xindex` 的物理偏移。
2. `simulate_cudagraph_trees(events, *, rerecord_limit=None, skip_dynamic_graphs=False, per_kernel_metadata_bytes=65536, kernels_per_graph=8, buffer_bytes_per_node=4_194_304)`：
   - 按 `shape_key` 分桶维护图树与预热记录；
   - 对含 CPU 算子、自由 unbacked 符号、修改 eager 输入或触发 `skip_dynamic_graphs` 的调用执行跳过；
   - 超出 `rerecord_limit` 后新形状返回 `"eager_limit:<fn>"`，已录制形状继续 `"replay:<node>"`；
   - 树上同父节点分叉时增加 `pool_checkpoints` 计数，遇到 `keep_previous_output_alive=True` 破坏存活契约时拒绝复用旧节点并强制重录，统计最终录制节点数、树边、峰值池字节与元数据显存字节。

**验收条件**：
- 对 `[op0_mm(extern), op1_max(reduction), op2_sum(reduction), op3_epilogue(pointwise)]`（`s0=64`, `K=16`, `2 B`）返回 `("op0_mm",)` 与 `("op1_max", "op2_sum", "op3_epilogue")` 两组，净节省 HBM `512 B`；
- 对转置步长 `(128, 1, 8)` 下 `sample_xindex=19` 计算出偏移 `25`；
- 对 `G1 -> G2 -> G4` 后分叉 `G1 -> G3 -> G4` 序列，最终录制 `5` 个节点、`1` 次池 Checkpoint、元数据 `2,621,440 B`。

<details>
<summary>详解与参考答案</summary>

- **解题思路**：
  1. `op0_mm` 是 `ExternKernel`，不能与后续归约直接融合；`op1_max` 与 `op2_sum` 共享 `(iter=64, reduce=16)` 和输入 `buf0` 先合并，随后 `op3_epilogue`（`iter=64`）以垂直融合消费 `buf1` 与 `buf2`，消除这两个 `64×2 B = 128 B` 中间缓冲的写和读（`2 × 256 = 512 B`）。
  2. `ModularIndexing(xindex, base, modulo) = (xindex // base) % modulo` 把一维线程号精确拆回 `(i0, i1, i2)` 再乘任意非连续步长，是 Inductor 不用复制就能融合 `transpose`/`permute` 后继算子的关键。
  3. `CUDAGraphTrees` 的树节点是 `(parent_node_id, function_id)` 路径依赖的：从 `G1#n1` 分叉到 `G3#n4` 后，即使 `G4` 函数 ID 相同，由于其输入地址已由 `G3#n4` 产生而非 `G2#n2`，必须录制新节点 `G4#n5`；只有从已知父节点匹配且无存活冲突时才能 `replay`。
- **参考实现**：
  - `plan_inductor_fusion_and_indexing`：[code/answers.py#L529-L573](code/answers.py#L529-L573)（融合门控与索引计算见 `#L374-L449`）
  - `simulate_cudagraph_trees`：[code/answers.py#L576-L631](code/answers.py#L576-L631)（状态步进、准入与存活检查见 `#L634-L757`）
- **运行命令与实测结果**：
  `unittest` 全部 9 项测试（含 `-O` 模式）、`ruff`、`mypy --strict` 均退出 `0`（详见 [evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)）。注意该模型用于验证调度与生命周期不变量，真实 GPU 端到端时延与内核指令发射需在 NVIDIA GPU 实机测量。
- **常见错误与边界**：
  - 误把仅共享读缓存但 `MemoryDep` 写读偏移不一致（如 `x0` vs `x0 + 1`）的相邻节点强行融合，会导致读写越界或结果错乱；
  - 忘记在 `rerecord_limit` 命中后继续允许**已录制形状**走 `replay`，会把原本能享受 CUDA Graph 加速的高频桶化形状一起降级回 Eager。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | `torch.compile(dynamic=True)` 已经开启了动态形状，为什么线上还会出现重编译或崩溃？ | 两个常见原因：一是 `ShapeEnv` 默认 `specialize_zero_one=True`，首次输入 `>= 2` 会绑定 `s0 > 1`，后续出现 `batch=0/1` 必然重编译；二是 `.nonzero()` 等数据相关算子产生无 hint 的 unbacked `SymInt`（`u0`），若直接用于 `if` 控制流会触发 `GuardOnDataDependentSymNode` 编译失败。 |
| 实现分析 | Inductor 如何决定把哪些算子融进同一个 Triton Kernel，遇到 `transpose` 这种非连续张量又怎么办？ | `Scheduler.can_fuse` 依次校验 stream/mempool 一致性、`ExternKernel`（如 `mm`）屏障、`iter/reduce_numel` 匹配及 `can_fuse_vertical` 的 `MemoryDep` 索引一致，并用 `score_fusion_memory` 优先合并省最多读写字节的节点。对于 `transpose` 等视图，Inductor 不做显式 `contiguous()` 拷贝，而是在 `TritonKernel.indexing()` 中用 `FloorDiv` 与 `ModularIndexing(xindex, base, modulo)` 把一维线程偏移拆回多维坐标再乘真实步长。 |
| 方案选择 | 变长序列推理或训练场景下，什么时候用 `CUDAGraphTrees`（`reduce-overhead`），什么时候该关掉或改用桶化？ | 当小 kernel 多、CPU launch 是瓶颈且形状可收敛到少数离散值（如推理 batch／seq 桶化）时，`CUDAGraphTrees` 靠共享私有池和分叉 Checkpoint 收益明显。若输入长度每步连续变化，每个新 `shape_key` 都要录制新树，既受重录开销拖累，还会因图元数据（CUDA 12.4/驱动 550 前约 `64 KiB/kernel`）撑爆显存，此时应做 Padding 桶化，或配置 `cudagraph_dynamic_shape_rerecord_limit`／`cudagraph_skip_dynamic_graphs=True`。 |
| 排障验证 | 线上遇到 `GuardOnDataDependentSymNode` 或日志报 `skipping cudagraphs due to mutated inputs`，如何一步步定位并修复？ | 1）开 `TORCH_LOGS="dynamic,recompiles"` 与 `TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="u0"` 定位哪个算子铸造了 `u0`、哪行 Python/C++ 在 `evaluate_expr` 求值；若确知区间下界（如 `>= 1`），用 `torch._check` 收窄 `ValueRanges`，否则用 `torch.where` 消除控制流。2）若 `CUDAGraphTrees` 跳过捕获，检查日志是否属于原地修改了外部 Eager 输入（应改为返回新张量或使用受管缓冲区／模型参数），或含 `.item()`／CPU op 需拆出图外。 |

---

## 8. 适用范围与延伸

- **教学简化与未验证部分**：本节 CPU 练习把 `Scheduler` 的融合评分与图重写简化为拓扑贪心合并模型，未展开多目标硬件 Template（如 GEMM Epilogue 模板、Mix-Order Reduction 与 Combo Kernel）的自动调优代码生成细节；本机无 NVIDIA GPU，未实测 Hopper TMA `block_ptr` 门槛与 CUDA 12.4 之后新驱动的图元数据显存消减幅度。
- **常见误区**：
  1. 误以为 `dynamic=True` 能一劳永逸处理 `batch=1`（忽略了 `0/1` 特化）；
  2. 误以为开了 `reduce-overhead` 后只要模型不报错就一定走了 CUDA Graph（其实遇到 CPU 算子、eager 输入原地写或超出 `rerecord_limit` 时会自动静默退回普通执行）；
  3. 误以为 `CUDAGraphTrees` 对所有动态形状共用同一份图（实际上外层 `fn_cache[int_key]` 会按不同整型维度分别建树）。
- **延伸阅读**：
  - 回顾图捕获前端与编译缓存：[03.02 torch.compile 怎样捕获计算，graph break 与重新编译各会增加什么开销？](../02-torch-compile-guards/README.md)
  - 回顾显存池与碎片治理：[03.03 CUDA caching allocator 怎样复用显存，为什么会出现碎片与 OOM？](../03-cuda-caching-allocator/README.md)
  - 深入 Triton 底层编码与流水线优化：[第 11 章：自定义 Kernel、Triton 与底层性能调优](../../11-kernel-engineering-and-triton/README.md)

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
