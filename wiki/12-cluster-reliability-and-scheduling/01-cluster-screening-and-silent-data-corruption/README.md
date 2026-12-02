---
title: "万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "12-cluster-reliability-and-scheduling"
section: "01"
article_id: "12.01"
topics:
  - cluster-screening
  - silent-data-corruption
  - abft
  - ecc-secded
  - xid-errors
  - dcgm-diagnostics
  - nccl-ras
  - lemon-node
prerequisites:
  - 05-distributed-parallelism
  - 06-training-memory-and-reliability
  - 09-networking-and-rdma
source_checked_at: "2026-12-02T17:40:00+08:00"
---

# 万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 12 章：大规模集群调度、故障自愈与可靠性](../README.md) / 第 12.01 节
> 上一节：本章起点（前置建议：[第 5 章：分布式并行与集合通信](../../05-distributed-parallelism/README.md) · [第 6 章：训练显存、容错恢复与性能观测](../../06-training-memory-and-reliability/README.md) · [第 9 章：集群互联、RDMA 网络与集合通信调优](../../09-networking-and-rdma/README.md)）
> 下一节：[12.02 慢卡检测与 NCCL Hang：Watchdog、Flight Recorder 与时间轴定位](../02-straggler-detection-nccl-hang-flight-recorder/README.md)

> **核心结论**：在万卡级同步分布式训练中，单卡看似微不足道的硬件缺陷率会被节点规模指数级放大——当单卡静默计算错误（Silent Data Corruption，SDC）缺陷率为 $p = 10^{-3}$（千分之一）时，未经筛选的 `16,384` 卡作业命中至少一张坏卡的概率高达 **`99.999992%`**（期望 `16.384` 张坏卡）。更致命的是，硬件宕机属于“故障停机（Fail-Stop）”，可被驱动 XID 或集合通信 Watchdog 在数秒至数分钟内拦截，损失仅限于回退最近一个 Checkpoint（通常 15—30 分钟）；而发生在 Tensor Core 算术数据通路上的 SDC **不受显存 ECC 保护**，且大量指数位翻转会产生**完全合法的有限值（例如 BF16 中 `0.25` 翻转第 14 位变成 `8.51e37`）**，直接穿透 `NaN`/`Inf` 守卫，借由 `AllReduce` 在一个步长内污染全部万张卡的梯度与权重，数小时乃至数天后才暴露为 Loss 尖峰或模型能力退化。因此，万卡集群投产前必须建立“静态清点 → 单机热烤机与跨卡确定性多数表决 → 机内 NVLink → 跨机全分母 Fabric 压测 → 线上 ABFT 与金丝雀”的五层防御漏斗，并严格以实测节点与实测卡为分母做准入验收。

---

## 1. 从一个真实场景开始

假设你刚接收一批新交付的 `2,048` 台 8 卡 GPU 服务器（总计 `16,384` 张 GPU），准备启动为期 30 天（`720` 小时）的大语言模型同步预训练任务。在团队内部的上线评审会上，有人提出一个看似合情合理的建议：

> “芯片厂商出厂前都做过测试，机器上架也能正常 `nvidia-smi` 看到 8 张卡，而且数据中心 GPU 的 HBM 显存和片上 SRAM 都开启了 ECC 纠错。为了抢进度，我们抽测一个机柜跑通 `nccl-tests` 就直接全集群开训，万一哪台机器真坏了，训练框架有 Checkpoint 自动重拉，顶多浪费半小时。”

这个想法在 8 卡单机甚至 64 卡小集群里往往“看起来能跑通”，但放到万卡集群里几乎必然演变成灾难。Meta 在 *The Llama 3 Herd of Models*（Dubey / Grattafiori et al., 2024，`arXiv:2407.21783`，Section 3.3.4 与 Table 5）中披露了一组极具代表性的公开实测数据：在 `16,384` 张 H100 80GB GPU 的 `54` 天预训练窗口内，集群共发生 `466` 次作业中断，扣除 `47` 次计划维护后，**非预期中断高达 `419` 次——平均每 `3.09` 小时就会发生一次非预期故障**；其中约 `78%` 归因于已确认或疑似硬件问题（包括 `148` 次 GPU 故障、`72` 次 HBM3 显存故障、`19` 次 GPU SRAM 故障、`17` 次 GPU 系统处理器故障、`35` 次网络交换机／线缆故障等），并且**显式记录了 `6` 次静默数据损坏（SDC，占 `1.4%`）**（注：论文 Table 5 对 `148` 次 Faulty GPU 印刷百分比为 `30.1%`，按总非预期中断 `419` 直接复算为 `35.3%`，详见证据笔记 [evidence/paper-notes.md](evidence/paper-notes.md)）。

尽管非预期中断如此频繁，Meta 仍在该 54 天窗口内维持了超过 `90%` 的有效训练时间，且仅有 `3` 次故障需要显著人工介入——其核心护城河之一，正是**投产前与启动前的分层健康筛查（Startup Health Checks）、坏节点自动驱逐，以及针对静默错误的专门排查机制**。

这就引出了本节唯一的主问题：

> **为什么在万卡集群上，静默计算错误（SDC）比直接硬件宕机更危险？在集群投产前与训练期间，我们应当怎样设计分层的节点筛选漏斗与检测算法，把残余坏卡风险与误杀成本同时压到工程可控区间？**

---

## 2. 先补齐必要基础

为了不让后面的工程方案变成名词堆砌，我们先从最基础的四个问题出发，每遇到一个术语就地讲透。

### 2.1 Fail-Stop 与 SDC（静默数据损坏）的本质区别

分布式系统教材里的绝大多数容错协议（包括第 6 章的分布式 Checkpoint 恢复与第 12.02 节的 NCCL Watchdog）都默认硬件服从 **Fail-Stop（故障停机）** 假设：

- **Fail-Stop 故障**：硬件坏了就立刻“举手投降”——要么 PCIe 掉卡、驱动在内核日志打印致命 XID 错误（例如 GPU 失联），要么进程直接崩溃、网卡链路 Down。虽然它会导致万卡同步训练中断，但因为**暴露极快（秒级到分钟级）**，自动化调度器只需剔除坏节点，从最近一个健康 Checkpoint（例如每 15—30 分钟落盘一次）重拉作业即可，单次损失上限非常明确。
- **静默数据损坏（Silent Data Corruption，SDC）**：Google 在 HotOS '21 经典论文 *Cores that don't count*（Hochschild et al., 2021，DOI `10.1145/3458336.3465297`）中把这类反复无常的缺陷处理器核心称为 **Mercurial Cores**（慢性执行错误，Chronic Execution Errors，CEEs）。它们通过了芯片出厂测试，运行在标称电压与温度范围内，**既不崩溃也不报错**，却在特定指令组合、数据模式或瞬时电压降（voltage droop）下悄悄算出错误结果。

在同步数据并行（DP／FSDP）或张量并行（TP）训练中，哪怕只有 `16,384` 张卡中的**某 1 张卡**在反向传播的某一次 GEMM 中算错了一个数，随后的 `AllReduce` 就会把这张卡的错误梯度平均分发给全局其他 `16,383` 张卡。如果这个错误没有触发 `NaN` 或崩溃，优化器（如 AdamW）就会把有毒梯度写入全部节点的模型权重与一二阶动量状态（`m`, `v`），并在下一次保存 Checkpoint 时把**已经中毒的权重持久化到存储系统**。等到数小时甚至一两天后训练 Loss 曲线出现难以解释的尖峰或验证集困惑度崩塌时，排障团队不仅要回退数十小时的万卡算力，还必须从 `2,048` 台机器中大海捞针找出那张“看起来一切正常”的隐形坏卡（Lemon Node，柠檬节点）。

### 2.2 初学者常见误区一：“GPU 显存开了 ECC，怎么还会算错？”

这是面试中最容易被追问、也最常被误解的底层机理。要回答它，必须先区分**存储单元保护**与**算术执行通路**。

现代数据中心 GPU（如 A100／H100 等）在 HBM 显存与片上 SRAM（L2 Cache、寄存器文件等主要存储体）上部署了 **SECDED ECC**（Single Error Correction, Double Error Detection，单错纠正、双错检测）：

- **单比特错误（Single-Bit Error，SBE）**：存储单元里的某 1 个比特因宇宙射线软错误或存储单元老化发生翻转时，ECC 校验码能实时自动纠正，硬件继续正常运行，只增加“可纠正错误计数（Corrected ECC）”。
- **双比特错误（Double-Bit Error，DBE）**：同一 ECC 码字内同时翻转 2 个比特时，SECDED 无法纠正但能确定检测到，立即触发硬件报错（如 NVIDIA `XID 48`，或在支持错误隔离的架构上触发 `XID 94` Contained ECC / `XID 95` Uncontained ECC）。
- **动态行重映射（Dynamic Row Remapping）**：当 HBM 某物理显存行频繁累积 SBE 或发生 DBE 时，GPU 会将该物理行重映射到芯片预留的备用行（记录 `XID 63`，需重启／重置生效）；若备用行耗尽或 InfoROM 写入失败，则触发 `XID 64`，代表硬件已达寿命终点，必须送修（RMA）。

**那为什么 ECC 拦不住 SDC？** Meta 在 *Silent Data Corruptions at Scale*（Dixit et al., 2021，`arXiv:2102.11245`）中点破了根本原因：

1. **算术逻辑单元（ALU／FMA／Tensor Core 矩阵乘加阵列）本身没有端到端 ECC**。在芯片面积、功耗与时钟周期预算约束下，对成千上万个并行的低精度乘加器逐条做冗余校验代价过高。
2. **时序违例与电源噪声发生在“计算过程中”**。当万卡集群步调一致地从通信切换回密集 GEMM 时，单卡功耗在微秒级骤升（Llama 3 论文甚至观察到集群级数十兆瓦的瞬时功率阶跃），局部供电网络的电压降（$L \frac{di}{dt}$ droop）会压缩组合逻辑的建立时间裕量（timing margin），导致浮点指数加法器或累加器在锁存结果的那一拍发生比特翻转。
3. **ECC 会忠实地保护“算错后的结果”**。一旦 Tensor Core 把算错的浮点数送入写回流水线，ECC 编码器会为这个**已经错误但语法合法的比特串**生成一份完全正确的校验码写入 SRAM／HBM。此后无论多少次读取、经由 NVLink 还是 RDMA 传输，所有链路 CRC 和显存 ECC 检查都会愉快地显示 `0 errors`。

### 2.3 初学者常见误区二：“单卡缺陷率只有千分之一，直接开训概率应该不大吧？”

我们来做一个小学级别但极其震撼的概率推演。假设每张卡相互独立，存在隐性 SDC 缺陷的概率为 $p$。那么一张卡健康的概率是 $1 - p$，$N$ 张卡**全部健康**的概率是 $(1 - p)^N$，因此**至少包含一张坏卡（作业被污染）**的概率为：

$$P_{\text{contaminated}}(N, p) = 1 - (1 - p)^N = 1 - \exp\!\left(N \ln(1 - p)\right)$$

当 $p \ll 1$ 时，$\ln(1 - p) \approx -p$，于是 $P_{\text{contaminated}} \approx 1 - e^{-Np}$，其中期望坏卡数 $\mathbb{E}[\text{bad}] = Np$。请看 $p = 10^{-3}$（千分之一）和 $p = 10^{-4}$（万分之一）在不同集群规模下的真实表现（与本节 CPU 脚本 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) 精确一致）：

| 集群规模 $N$（GPU 卡数） | 期望 SDC 卡数（$p = 10^{-3}$） | 作业命中 $\ge 1$ 张 SDC 卡概率（$p = 10^{-3}$） | 作业命中 $\ge 1$ 张 SDC 卡概率（$p = 10^{-4}$） | 工程直觉 |
| ---: | ---: | ---: | ---: | --- |
| `8` 卡（单机） | `0.008` | `0.797%` | `0.080%` | 几乎碰不到，容易产生“硬件绝对可靠”的错觉 |
| `64` 卡（8 机） | `0.064` | `6.203%` | `0.638%` | 偶发异常，常被误判为随机种子或数据噪声 |
| `512` 卡（64 机） | `0.512` | `40.086%` | `4.991%` | 接近抛硬币，开始反复出现莫名 Loss 尖峰 |
| `1,024` 卡（128 机） | `1.024` | `64.103%` | `9.734%` | 过半作业注定带病运行 |
| `4,096` 卡（512 机） | `4.096` | `98.339%` | `33.610%` | 不做筛选几乎必然中招 |
| **`16,384` 卡（2,048 机）** | **`16.384`** | **`99.999992%`** | **`80.573%`** | **哪怕单卡缺陷率低至万分之一，不筛选仍有 > 80% 概率中毒** |

这就是超大规模 AI Infra 的第一条铁律：**单机视角的“小概率事件”，在万卡同步作业下就是“确定性事件”**。在代码实现中，当 $p$ 极小时（例如 $10^{-12}$），直接算 `1.0 - (1.0 - p) ** N` 会因双精度浮点有效位吸收而严重丢精度，因此工程实现应采用 `-math.expm1(N * math.log1p(-p))`。

### 2.4 初学者常见误区三：“训练框架有 `GradScaler` 和 `NaN` 检测，翻一个比特难道不会立刻报错吗？”

让我们直接掀开 **BF16（Brain Floating Point 16-bit）** 的二进制比特布局，亲手算一遍单比特翻转的爆炸半径！

BF16 共 16 比特，从高位到低位排布为：
- **Bit 15**（1 位）：符号位 $s$；
- **Bit 14 … Bit 7**（8 位）：偏置为 `127` 的指数位 $e$（与 FP32 指数位完全相同，`e = 0` 为零／非规格化数，`e = 255` 为 `Inf`/`NaN`）；
- **Bit 6 … Bit 0**（7 位）：尾数位 $m$（单位舍入误差 $u_{\text{bf16}} = 2^{-8} = 0.00390625$，机器精度 $\epsilon_{\text{mach}} = 2^{-7} = 0.0078125$）。

对于规格化数，其数值为 $(-1)^s \times (1 + m \cdot 2^{-7}) \times 2^{e - 127}$。当第 $b \in [7, 14]$ 个指数比特从 `0` 翻成 `1` 时，指数会骤增 $2^{b - 7}$，数值被乘以 $2^{2^{b - 7}}$！来看看以下 5 个亲手可算、且经本节 PyTorch CPU 比特级实测验证的例子（见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) `exercise1.bf16_bit_flip_blast_radius`）：

| 原数值（BF16） | 原指数 $e$（二进制） | 翻转比特位 | 翻转后数值 | 绝对误差 $|\Delta|$ | 是否为有限数？ | 能否穿透 `NaN`/`Inf` 守卫？ |
| ---: | --- | :---: | ---: | ---: | :---: | :---: |
| `0.25`（$2^{-2}$） | `125` = `0111_1101` | **Bit 14**（指数最高位） | **`8.507059e+37`**（$2^{126}$） | `8.507e+37` | **是（有限！）** | **直接穿透！** |
| `2.0`（$2^{1}$） | `128` = `1000_0000` | **Bit 13**（指数次高位） | **`3.689349e+19`**（$2^{65}$） | `3.689e+19` | **是（有限！）** | **直接穿透！** |
| `2.0`（$2^{1}$） | `128` = `1000_0000` | **Bit 10**（指数中位） | **`512.0`**（$2^{9}$，放大 `256×`） | `510.0` | **是（有限！）** | **直接穿透！** |
| `1.5`（$1.5 \times 2^{0}$） | `127` = `0111_1111` | **Bit 14**（$e \to 255, m \neq 0$） | **`NaN`** | `NaN` | 否 | 被 `GradScaler` / `error_if_nonfinite` 拦住 |
| `2.0`（$2^{1}$） | `128` = `1000_0000` | **Bit 0**（尾数最低位） | **`2.015625`**（$+1\text{ ULP}$） | `0.015625` | **是（有限！）** | **直接穿透！** |

> **关键洞察**：很多初学者以为指数最高位翻转一定会变成 `Inf` 或 `NaN`。但请看第一行：因为训练激活值与梯度大多落在 $(-1, 1)$ 区间内，它们的指数 $e < 127$（最高位 Bit 14 恰好是 `0`！），一旦 Bit 14 翻转，`e` 变成 `125 + 128 = 253 < 255`，结果 **`8.507e37` 是完全合法的 BF16／FP32 有限值**！它既不会触发 `NaN` 检查，在 BF16 训练通常关闭 `GradScaler` 时也不会跳过步长，甚至在开了梯度裁剪时也会把整个梯度向量压成纯噪声方向（把正常梯度缩放到近似 `0`）。而第五行的 Bit 0 尾数翻转更是温和到连梯度范数都不会抖动，却会缓慢腐蚀收敛质量。

---

## 3. 用具体例子走一遍

既然 ECC 和 `NaN` 守卫都有盲区，那我们怎样以极低开销在计算层捕获静默错误？又怎样把整套防线组织成投产前的集群筛选漏斗？我们先走一遍 **ABFT（Algorithm-Based Fault Tolerance，基于算法的容错）** 的 `4×4` 手算小例子，再用架构图串起完整的五阶段防御漏斗。

### 3.1 手算 `4×4` BF16 矩阵乘 ABFT 校验与单点定位

1984 年 Huang 与 Abraham 在 *IEEE Transactions on Computers*（Vol. C-33, No. 6, pp. 518–528, DOI `10.1109/TC.1984.1676475`）中提出了一个极其优雅的线性代数不变式：对于任意矩阵乘法 $C = A B$（其中 $A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$），令全 `1` 向量 $e_M \in \mathbb{R}^M$、$e_N \in \mathbb{R}^N$，则矩阵结合律保证了两个校验和恒等式：

$$\underbrace{C e_N}_{\text{观测行和（长 } M\text{）}} = A (B e_N), \qquad \underbrace{e_M^\top C}_{\text{观测列和（长 } N\text{）}} = (e_M^\top A) B$$

为什么这能省算力？主 GEMM 需要 $2MNK$ FLOPs（$O(MNK)$），而计算 $b_{\text{row}} = B e_N$ 与 $A b_{\text{row}}$、$a_{\text{col}}^\top = e_M^\top A$ 与 $a_{\text{col}}^\top B$ 只需要做**矩阵乘向量（GEMV）**，总附加计算量仅为 $O(MN + MK + KN)$。对于 $4096 \times 4096$ 的方阵 GEMM，理论附加 FLOPs 占比仅为 $\frac{3}{4096} \approx 0.073\%$（即使计入内存带宽与内核启动开销，工程实测通常也在 $\sim 1\%$ 量级）。

现在用具体的 `4×4` 矩阵（全部元素在 BF16 中精确可表示）走一遍完整计算：

$$A = \begin{bmatrix} 1 & 2 & 1 & 0 \\ 2 & 1 & 0 & 1 \\ 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 2 \end{bmatrix}, \qquad B = \begin{bmatrix} 2 & 1 & 0 & 1 \\ 1 & 2 & 1 & 0 \\ 0 & 1 & 2 & 1 \\ 1 & 0 & 1 & 2 \end{bmatrix}$$

1. **计算正确参考结果与校验向量**：
   - 先算 $B e_4 = [4, 4, 4, 4]^\top$，乘以 $A$ 得到参考行和 $r_{\text{ref}} = A(B e_4) = [16, 16, 16, 16]^\top$。
   - 再算 $e_4^\top A = [4, 4, 4, 4]$，乘以 $B$ 得到参考列和 $c_{\text{ref}}^\top = (e_4^\top A) B = [16, 16, 16, 16]$。
   - 正常矩阵乘 $C = A B$ 中，第 `1` 行第 `2` 列（0-based 坐标 `(1, 2)`）的元素为：
     $$C_{1,2} = 2 \times 0 + 1 \times 1 + 0 \times 2 + 1 \times 1 = 2.0$$
2. **注入一次静默指数位翻转**：
   - `2.0` 的 BF16 指数为 `128`（`1000_0000`），其中 **Bit 8 为 `0`**。假设 Tensor Core 在写回 `C[1, 2]` 时发生瞬时电压降，把 Bit 8 翻成 `1`，指数从 `128` 跳到 `130`，数值变成 $2.0 \times 2^2 = 8.0$（误差 $\Delta = +6.0$）。
   - 注意：`8.0` 是一个无比正常的有限浮点数，任何 `NaN`/`Inf` 检查、显存 ECC 都完全不会报警！
3. **ABFT 捕获与交叉定位**：
   - 汇总被污染矩阵 $\tilde{C}$ 的行和与列和：
     - 观测行和 $\tilde{C} e_4 = [16, \mathbf{22}, 16, 16]^\top \implies$ 行残差 $r_{\text{res}} = [0, \mathbf{+6.0}, 0, 0]^\top$；
     - 观测列和 $e_4^\top \tilde{C} = [16, 16, \mathbf{22}, 16] \implies$ 列残差 $c_{\text{res}} = [0, 0, \mathbf{+6.0}, 0]$。
   - 与容差阈值对比（本节公式算出该 `4×4` BF16 矩阵的最大行／列容差仅为 `0.093757`），`6.0 >> 0.093757` 立刻触发告警！
   - 唯一越界行是 `row = 1`，唯一越界列是 `col = 2`，行列残差吻合（均等于 `+6.0`），于是精确锁定故障坐标 **`(1, 2)`**，估计偏差 $\hat{\Delta} = \frac{1}{2}(6.0 + 6.0) = +6.0$，在线减去 $\hat{\Delta}$ 后修复误差 **`corrected_max_error = 0.0`**（与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) `exercise1.hand_worked_4x4_abft` 完全吻合）。

### 3.2 低精度下 ABFT 的边界：为什么还需要多卡确定性多数表决？

读者可能会立刻追问一个极好的问题：**“如果 BF16 算完一个 `64×64` 或 `4096×4096` 矩阵，本身就有正常的低精度舍入误差，ABFT 会不会误报？如果把容差调大避免误报，又会漏掉什么？”**

这正是本节练习一要亲手验证的核心权衡！为了保证对任何合法输入矩阵（包括所有元素同号、舍入误差最坏情况下同向叠加的对抗矩阵）都**零误报**，且防止被污染的 $\tilde{C}$ 反过来撑大自己的阈值，我们只能用**输入矩阵幅值** $|A|, |B|$ 来标定逐行／逐列容差（基于 Higham 浮点误差界与 Tensor Core 的 FP32 累加 + BF16 写回模型）：

$$\tau_{\text{row}}[i] = \alpha \cdot \left(u_{\text{work}} + K \cdot u_{\text{fp32}} + (M + N) \cdot u_{\text{fp64}}\right) \cdot \left(|A| (|B| e_N)\right)_i + 10^{-6}$$

其中 $u_{\text{bf16}} = 2^{-8}$，$u_{\text{fp32}} = 2^{-24}$，$u_{\text{fp64}} = 2^{-53}$，安全系数 $\alpha = 1.5$。主 GEMM 仍在原生 `bfloat16`/`float32` 中执行，而校验和归约与参考向量在 **FP64** 中累加，从而避免宽矩形矩阵（例如 `(4, 2) @ (2, 16384)` 正负大数相消）因校验和自身累加舍入而误报。在练习一的 `64×64` BF16 随机矩阵实验（见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）中，我们得到了极具启发性的边界对照：

- **健康 BF16 GEMM**：最大行残差仅 `0.0685`，远低于容差 `4.4805`（安全裕量 `65×`，零误报）；
- **有限值指数 Bit 10 翻转**（`C[0,0]` 从 `3.46875` 跳到 `888.0`，完全有限、绕过 `NaN` 守卫）：行／列残差飙至 `884.52`／`884.57 >> 4.48`，被 ABFT 秒抓并精确定位回 `(0, 0)`，在线修复后最大误差从 `884.53` 降回 `0.0216`；
- **8 元素 Lane 卡死归零**（模拟单个 Tensor Core 执行通道静默输出全 `0`）：行残差达 `19.81 >> 4.48`，且多列超限，被准确识别为 `multi_element_or_lane_fault`；
- **尾数 Bit 0 翻转（+1 ULP 微小漂移）**：绝对误差仅 `0.03125`，行残差保持在 `0.0685 < 4.4805`——**完全淹没在 BF16 规约舍入噪声底之下，ABFT 无法检出！**

**这就是投产前 Stage 1 必须采用“同输入多卡确定性比特级多数表决（Cross-GPU Deterministic Majority Voting）”的根本原因**：在投产筛选阶段，我们可以固定随机种子与确定性算法（`CUBLAS_WORKSPACE_CONFIG` + 固定形状／布局），让同一机内 `8` 张同型号 GPU（甚至跨节点多卡）并行计算**完全相同的 GEMM 输入**，并对原始字节做 SHA-256 哈希比对。只要芯片健康，8 张卡输出的二进制比特必须**逐位完全一致**；哪怕某张卡只翻了最低 1 个尾数比特（1 ULP），或仅每 7 轮才偶发一次间歇性错误（Mercurial Core），其 SHA-256 指纹都会立刻与多数派共识分歧，被精准钉死！

### 3.3 万卡集群五阶段筛选与在线防御漏斗

把上述单点机制放回万卡集群投产全生命周期，就形成了如下五层纵深漏斗（图源：[figures/cluster-screening-and-sdc-funnel.mmd](figures/cluster-screening-and-sdc-funnel.mmd)）：

```mermaid
flowchart TD
    IN["新交付或返修 GPU 节点池（例：2,048 节点 / 16,384 卡）"] --> S0

    subgraph S0["Stage 0：静态清点与基线准入（秒级，100% 节点覆盖）"]
        S0A["PCIe 速率与位宽核验（Gen5 x16 vs 降速 x8）、BIOS / ACS / IOMMU"]
        S0B["驱动 / CUDA / 固件版本一致性 + NVML ECC / Row Remap / 历史 XID 审计"]
    end

    S0 -->|"缺卡 / XID 48·64·79·95 / Row Remap 失败"| Q_HARD["硬故障隔离池（Drain / 复位 / RMA）"]
    S0 -->|"PCIe 降宽 / Row Remap Pending / SBE 飙升"| Q_DEG["降级观察池（排期复位或复核，不入万卡主作业）"]
    S0 -->|"通过（记录实测分母：节点数 / 卡数）"| S1

    subgraph S1["Stage 1：单机算力热烤机与确定性 SDC 筛查（15–60 分钟）"]
        S1A["满载 BF16 / FP16 / FP8 GEMM 烤机 + 功耗阶跃与降频（Clock Droop）监测"]
        S1B["同输入多卡 SHA-256 比特级多数表决 + 多轮重复执行捕获 1-in-N 间歇性 SDC"]
    end

    S1 -->|"出现比特指纹分歧或校验违例"| Q_SDC["SDC 嫌疑隔离池（定向烤机复现 / 换卡 RMA）"]
    S1 -->|"持续降频或散热异常"| Q_DEG
    S1 -->|"通过"| S2

    subgraph S2["Stage 2：机内 NVLink / NVSwitch 全互联筛查（5–10 分钟）"]
        S2A["全链路 Active 与速率一致性（参考 NCCL RAS NVLink 检查）"]
        S2B["机内 P2P / AllReduce 带宽基准 + NVLink 错误计数器增量清零验收"]
    end

    S2 -->|"链路失活 / XID 74 / 错误计数增长"| Q_HARD
    S2 -->|"单链路降速或带宽低于基线 90%"| Q_DEG
    S2 -->|"通过"| S3

    subgraph S3["Stage 3：跨机 Rail / Supernode 集合通信压测（10–30 分钟）"]
        S3A["按 Rail / 机柜 / Supernode 分层跑 nccl-tests（全分母覆盖，禁止局部抽样外推整柜）"]
        S3B["校验 RDMA 端口 Active / 速率一致与跨机 AllReduce 尾部带宽"]
    end

    S3 -->|"链路断连 / Watchdog 挂起"| Q_HARD
    S3 -->|"机间带宽拖尾或端口降速"| Q_DEG
    S3 -->|"准入放行：进入万卡生产训练"| S4

    subgraph S4["Stage 4：线上训练期 SDC 纵深防线（持续运行）"]
        S4A["抽样 ABFT 矩阵校验和（e^T C vs (e^T A)B，捕获有限值指数翻转与 Lane 卡死）"]
        S4B["梯度范数 / Loss 尖峰异常定位 + 确定性重放金丝雀（Canary）二分排障"]
    end

    S4 -->|"ABFT 违例或金丝雀比特分歧"| Q_SDC
    S4 -->|"运行期硬故障 XID / ECC"| Q_HARD
```

---

## 4. 从原理走到当前代码

理解了物理原理与筛选漏斗之后，我们直接核验两个真实生产级上游仓库的固定版本源码，看工业界基础设施到底在代码里检查了什么、又**没能**检查什么：

1. **`NVIDIA/nccl`**（`origin/master`，发布 tag `v2.32.7-1`，固定 SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`，Apache-2.0，检索时间 `2026-12-02T17:40:00+08:00`）：NCCL 内置的 **RAS（Reliability, Availability, Serviceability）诊断子系统**如何在集群多 rank 间自动搜集并横向比对硬件健康基线。
2. **`pytorch/pytorch`**（`origin/main` 开发快照 `2.17.0a0`，固定 SHA `66485cb7817fe710036e9d4be40ec567e62c3acb`，BSD-3-Clause，检索时间 `2026-12-02T17:40:00+08:00`）：PyTorch 训练框架的 `GradScaler` 与 `clip_grad_norm_` 如何执行非有限值守卫，从而印证为何仅靠框架层无法拦截有限值 SDC。

### 4.1 NCCL RAS 诊断调度表：把 Stage 0 与 Stage 2 做到通信器内自动化

在读第一段代码前，先明确它回答什么问题：**当作业拉起成百上千个 rank 时，怎样自动发现“某几台节点驱动版本不一致、某张卡 ECC 报错、某条 NVLink 失活或降速、或者某台宿主机开启了拖慢 GPU Direct RDMA 的 IOMMU／ATS”？**

在 `NVIDIA/nccl` [`src/ras/diagnostics.cc` L62-L79](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics.cc#L62-L79)（本地节选 [diagnostics.cc-dispatch-table.txt](evidence/upstream/nccl/diagnostics.cc-dispatch-table.txt)）中，NCCL RAS 将 12 项跨 rank 集群一致性检查统一注册在一张分发表里，每项都配对“各 rank 本地采集（`collectLocal`）”与“全通信器聚合比对（`summarize`）”两个回调：

```cpp
// NVIDIA/nccl @ 351f33fd087e0c4d0cfb99f1c61dc13da7996c28, src/ras/diagnostics.cc L62-L79
static const struct rasDiagnosticsCheck rasDiagnosticsChecks[RAS_DIAG_CHECK_COUNT] = {
  {RAS_DIAG_CHECK_GPU_MODEL, rasDiagnosticsGpuModelCollectLocal, rasDiagnosticsGpuModelSummarize},
  {RAS_DIAG_CHECK_CUDA_DRIVER_VERSION, rasDiagnosticsCudaDriverVersionCollectLocal,
   rasDiagnosticsCudaDriverVersionSummarize},
  {RAS_DIAG_CHECK_ECC, rasDiagnosticsEccCollectLocal, rasDiagnosticsEccSummarize},
  {RAS_DIAG_CHECK_NVLINK, rasDiagnosticsNvLinkCollectLocal, rasDiagnosticsNvLinkSummarize},
  {RAS_DIAG_CHECK_NCCL_ENV, rasDiagnosticsNcclEnvCollectLocal, rasDiagnosticsNcclEnvSummarize},
  {RAS_DIAG_CHECK_RDMA_TOPO, rasDiagnosticsRdmaTopoCollectLocal, rasDiagnosticsRdmaTopoSummarize},
  {RAS_DIAG_CHECK_IOMMU_MODE, rasDiagnosticsIommuCollectLocal, rasDiagnosticsIommuSummarize},
  {RAS_DIAG_CHECK_ATS, rasDiagnosticsAtsCollectLocal, rasDiagnosticsAtsSummarize},
  {RAS_DIAG_CHECK_XID_SXID, rasDiagnosticsXidCollectLocal, rasDiagnosticsXidSummarize},
  {RAS_DIAG_CHECK_NVIDIA_DRIVER_VERSION, rasDiagnosticsNvidiaDriverVersionCollectLocal,
   rasDiagnosticsNvidiaDriverVersionSummarize},
  {RAS_DIAG_CHECK_PATHS, rasDiagnosticsPathsCollectLocal, rasDiagnosticsPathsSummarize},
  {RAS_DIAG_CHECK_NET_DEVICE, rasDiagnosticsNetDeviceCollectLocal, rasDiagnosticsNetDeviceSummarize},
};
```

这张表几乎就是 Stage 0（GPU 型号／数量、CUDA 与 NVIDIA 驱动版本、环境变量、IOMMU／ATS／RDMA 拓扑、ECC、XID/SXID）与 Stage 2/3（NVLink 状态／速率、网卡状态与路径）的标准清单！继续深入看其中最关键的三项实现：

#### （1）NVML 易失性 ECC 计数检查：`diagnostics_gpu.cc`

它回答前文的问题：**如何区分不可纠正错误（零容忍）与可纠正错误（阈值预警），以及当 NVML 读不到计数器时如何避免把“未知”当成“健康”？**

在 [`src/ras/diagnostics_gpu.cc` L363-L543](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_gpu.cc#L363-L543)（本地节选 [diagnostics_gpu.cc-ecc-check.txt](evidence/upstream/nccl/diagnostics_gpu.cc-ecc-check.txt)）中：
- `rasDiagnosticsEccFillLocalData`（L387-L413）通过 NVML 读取 `NVML_VOLATILE_ECC` 下的四项计数器：SRAM 可纠正／不可纠正与 DRAM（HBM）可纠正／不可纠正，且仅当四项全部成功返回时才置 `eccData->available = 1`。
- `rasDiagnosticsEccSummarize`（L426-L542）在聚合时做了两个极为严谨的工程设计：
  1. **硬门禁与阈值分离**：只要任意 rank 的 `uncorrectedSram + uncorrectedDram > 0` 即无条件上报；而可纠正错误默认由环境变量 `NCCL_DIAGNOSTICS_ECC_THRESHOLD`（默认 `0` 关闭，L367）控制，达到阈值才报警，避免单次软错误触发过度驱逐。
  2. **拒绝静默掩盖缺失分母**：如果只有 `nAvailable < commNRanks` 个 rank 可读到 ECC，报告会明确打印 `across %d of %d ranks (ECC counters unavailable via NVML on %d ranks)`，绝不把读不到数据的节点算作“全集群健康”！

#### （2）NVLink 链路数量、激活态与速率一致性检查：`diagnostics_gpu.cc`

它回答前文的问题：**为什么仅看“NVLink 存在”不够，还必须比对所有 rank 的最小／最大速率与失活链路数？**

在 [`src/ras/diagnostics_gpu.cc` L544-L720](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_gpu.cc#L544-L720)（本地节选 [diagnostics_gpu.cc-nvlink-check.txt](evidence/upstream/nccl/diagnostics_gpu.cc-nvlink-check.txt)）中，`rasDiagnosticsNvLinkFillLocalData` 遍历每张卡的 `NVML_FI_DEV_NVLINK_LINK_COUNT` 条链路，同时查询 `NVML_FI_DEV_NVLINK_GET_STATE` 与 `NVML_FI_DEV_NVLINK_GET_SPEED`；凡是状态未启用或速率为 `0` 的都计入 `nInactive`，并记录单卡内 `minSpeedMBps` 与 `maxSpeedMBps`。汇总时以通信器内最低 rank 为参照，同时检查三类异常：**链路总数不一致**（`nCountMismatch`）、**存在失活链路**（`nInactive`）与**卡内或跨卡链路速率不一致**（`minSpeedMBps != maxSpeedMBps` 或与参照 rank 速率不符）——这直接拦住了“8 卡都能跑、但其中 1 条 NVLink 降速把整机拖成慢节点”的隐蔽故障。

#### （3）XID／SXID 硬件错误分级处置：`diagnostics_xid.cc`

它回答前文的问题：**日志里出现各种 XID 码时，哪些无需干预、哪些重启进程即可、哪些必须硬复位 GPU 甚至送修？**

在 [`src/ras/diagnostics_xid.cc` L628-L640](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_xid.cc#L628-L640)（本地节选 [diagnostics_xid.cc-classify-and-scan.txt](evidence/upstream/nccl/diagnostics_xid.cc-classify-and-scan.txt)）中，NCCL 直接内嵌了基于 NVIDIA 官方 XID 目录的动作分类函数（并在 L677 检查 `comm->compCap < 80` 以区分 Ampere 前后的错误隔离语义）：

```cpp
// NVIDIA/nccl @ 351f33fd087e0c4d0cfb99f1c61dc13da7996c28, src/ras/diagnostics_xid.cc L628-L640
static rasDiagnosticsXidGuidance rasDiagnosticsXidClassify(uint32_t code) {
  static const uint16_t noUserAction[] = {63, 106, 107};
  static const uint16_t restartApplication[] = {8, 11, 13, ..., 94, ..., 139};
  static const uint16_t resetGpu[] = {46, 62, 64, 95, 109, 110, 119, 120, 136, 140, 143, 155, 156, 158};

  if (rasDiagnosticsXidCodeInSet(code, noUserAction)) return RAS_DIAG_XID_GUIDANCE_NO_USER_ACTION;
  if (rasDiagnosticsXidCodeInSet(code, restartApplication)) return RAS_DIAG_XID_GUIDANCE_RESTART_APPLICATION;
  if (rasDiagnosticsXidCodeInSet(code, resetGpu)) return RAS_DIAG_XID_GUIDANCE_RESET_GPU;
  return RAS_DIAG_XID_GUIDANCE_CHECK_DOCUMENTATION;
}
```

请对照看这份一线工程分级的精妙之处：
- **`XID 63`（Row Remapping 成功记录）** 在运行期属于 `NO_USER_ACTION`（不必立刻杀掉正在跑的万卡作业，只需标记节点为 `Row Remapping Pending`，等计划窗口重启激活备用行）；
- **`XID 94`（Contained ECC Error）** 归入 `RESTART_APPLICATION`（硬件隔离了错误，重启受影响应用即可）；
- **`XID 64`（Row Remapping 失败）与 `XID 95`（Uncontained ECC Error）** 则归入最高级别的 `RESET_GPU`（存在扩散风险或备用行枯竭，必须立即排空、复位 GPU 乃至下线送修）；
- 而未列入这三组的严重错误（例如 `XID 48` DBE、`XID 74` NVLink Error、`XID 79` GPU Fallen Off the Bus）则走 `CHECK_DOCUMENTATION` 通道并要求按 NVIDIA XID 手册执行节点隔离与物理排查。此外，`diagnostics_pci.cc`（本地节选 [diagnostics_pci.cc-iommu-ats-rdma.txt](evidence/upstream/nccl/diagnostics_pci.cc-iommu-ats-rdma.txt)）还同步扫描 PCIe／IOMMU 模式（`OFF`／`PASSTHROUGH`／`ON`）与 ATS 状态，防止单机 BIOS 漏配拖垮全集群 GPUDirect RDMA 性能。

### 4.2 PyTorch 训练框架的非有限值守卫：为何它拦不住有限值 SDC？

接下来我们核验 `pytorch/pytorch` 源码，回答前文问题：**为什么把 `GradScaler` 或 `clip_grad_norm_(..., error_if_nonfinite=True)` 打开，仍然挡不住第 2.4 节中的静默计算错误？**

1. **AMP `GradScaler`**（[`torch/amp/grad_scaler.py` L299-L305, L368-L378](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/amp/grad_scaler.py#L299-L305)，本地节选 [grad_scaler.py-nonfinite-unscale-step.txt](evidence/upstream/pytorch/grad_scaler.py-nonfinite-unscale-step.txt)）：
   - 在 `_unscale_grads_` 中调用 `torch._amp_foreach_non_finite_check_and_unscale_(grads, found_inf, inv_scale)`；
   - 在 `_maybe_opt_step` 中仅当 `sum(v.item() for v in optimizer_state["found_inf_per_device"].values())` 为 `0` 时才执行 `optimizer.step()`，否则跳过更新并衰减 scale。
   - **盲区**：（a）现代 LLM 预训练普遍使用 **BF16**，动态范围与 FP32 相同，通常**不启用 `GradScaler`**；（b）即便启用，它也**只检测 `Inf` 与 `NaN`**！对于 `0.25 -> 8.51e37` 或 `2.0 -> 3.69e19` 这类有限值指数翻转，`found_inf` 依然严格为 `0.0`，有毒梯度会被照单全收写入权重。
2. **梯度范数裁剪 `_get_total_norm`**（[`torch/nn/utils/clip_grad.py` L49-L127](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/nn/utils/clip_grad.py#L49-L127)，本地节选 [clip_grad.py-total-norm-nonfinite.txt](evidence/upstream/pytorch/clip_grad.py-total-norm-nonfinite.txt)）：
   - 在 L120-L126 仅判断 `if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()): raise RuntimeError(...)`；而且 `error_if_nonfinite` 的默认值甚至是 `False`！
   - 更微妙的是：即便某个梯度元素因 SDC 从 `2.0` 暴涨到 `512.0`（有限值），`total_norm` 虽会变大但仍是有限数；如果 `clip_grad_norm_` 照常把梯度裁到 `max_norm = 1.0`，反而会**掩盖掉原本还能被梯度范数监控看到的尖峰**，把整步梯度变成错误的噪声方向静默吃进参数里！

这就从源码层面闭合了完整证据链：**NCCL RAS 负责硬硬件基线与通信／ECC／XID 异常，PyTorch 守卫负责 `NaN`/`Inf` 数值溢出，但两者中间存在一块明确的真空地带——“无硬件报错、无 ECC 告警、结果仍为有限值”的算术通路 SDC**。填补这块真空，必须靠投产前确定性多数表决烤机 + 线上 ABFT／确定性金丝雀。

---

## 5. 工程上怎样选择与验证

理解了机理与源码之后，在真实万卡集群落地筛选体系时，工程师必须直面四个现实取舍：工具层级怎么选、筛选投入的 ROI 划不划算、局部抽检为什么会骗人、以及线上检测到异常后怎么二分定位坏卡。

### 5.1 NVIDIA DCGM Diagnostics（Level 1—4）与五阶段筛选的对应关系

根据 NVIDIA 官方 DCGM 文档（见 [evidence/paper-notes.md](evidence/paper-notes.md)），`dcgmi diag -r <level>` 提供四个由浅入深的诊断级别，可直接映射到我们的筛选漏斗：

| 诊断级别 / 阶段 | 典型耗时 | 核心检查内容 | 适用场景 | 局限与盲区 |
| --- | --- | --- | --- | --- |
| **DCGM Level 1（Quick）** / Stage 0 | 数秒 | 软件栈、NVML/CUDA、权限、PCIe 寄存器、当前 ECC/XID 与基础热功耗门限 | 调度器作业启动前（Prolog）秒级准入门禁 | 不施加满载热／电压冲击，几乎检不出计算通路 SDC |
| **DCGM Level 2（Medium）** | ~2 分钟 | 增加 PCIe 带宽、基础显存读写与基础 NVLink 检查 | 作业异常退出后的 Epilog 自动快筛 | 烤机时长仍偏短，难以逼出间歇性热边缘缺陷 |
| **DCGM Level 3（Long）** / Stage 1 | ~15 分钟 | 满载多精度 GEMM 烤机、功耗／散热压测、持续 PCIe／NVLink 吞吐与 EUD（End User Diagnostics）计算引擎校验 | 新机投产验收、坏卡返修后回归准入 | 单卡 EUD 覆盖核心算术逻辑，但针对特定框架 BF16/FP8 Tensor Core 指令序列仍需叠加确定性多卡 SHA-256 比对 |
| **DCGM Level 4（Extended）** / 深度烤机 | 20 分钟—1.5+ 小时 | 全显存地址空间深度模式测试、扩展 EUD 与 **Pulse Test（功率剧烈阶跃冲击）** | 隔离池深度复现 SDC 嫌疑卡、验证供电瞬态电压降裕量 | 耗时较长，不适合每次训练重拉前全量执行，适合交付期与隔离复检 |
| **Stage 2 / Stage 3 互联压测** | 15—40 分钟 | 机内 NVLink P2P + 跨机按 Rail／机柜／Supernode 全分母 `nccl-tests`（`all_reduce_perf` / `alltoall_perf`） | 投产前全集群互联与尾部带宽验收 | 严禁“局部子集通过即外推整机柜／全集群” |

### 5.2 投产筛选的经济学账本：花 1 小时烤机值不值？（理论估算模型）

很多人担心：“给 `16,384` 张卡跑 1 小时投产筛选要消耗 `16,384` GPU-hours，会不会太贵、而且误杀好卡怎么办？”我们用本节练习二的**第一性原理漏斗分析模型**（明确标注为理论估算，非特定集群实测账单；参数见 [code/answers.py](code/answers.py) 与输出 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）来定量算账：

假设一个 `30` 天（`720` 小时）的同步训练任务，基线单卡硬故障率 `0.5%`、单卡 SDC 缺陷率 `0.1%`；硬故障平均回退损失 `0.5` 小时（全集群同步回退），而一条 SDC 平均潜伏 `8` 小时才被发现并额外回退 `6` 小时（合计 `14` 小时全集群算力蒸发）。对比四种配置：

| 场景（模型估算） | 实测分母（Stage 3） | 漏网预期硬坏卡 / SDC 卡 | 筛后作业命中 SDC 概率 | 筛选投入（GPU-hours） | 预期训练浪费（无筛 → 有筛，GPU-hours） | 净节省（GPU-hours） | 投入产出比（ROI） | 误杀隔离健康卡数（总隔离率） |
| --- | --- | :---: | ---: | ---: | --- | ---: | ---: | --- |
| `1,024` 卡标准 4 阶段（Stage 1 SDC 召回 `95%`） | `128/128` 节点（`1,024/1,024` 卡） | `0.077` / `0.033` | `64.10%` → **`3.25%`** | `1,024` | `17,302` → `513` | `15,764` | **`16.4×`** | `3.05` 张（`0.89%`） |
| `16,384` 卡标准 4 阶段（Stage 1 SDC 召回 `95%`） | `2,048/2,048` 节点（`16,384/16,384` 卡） | `1.229` / `0.529` | `99.999992%` → **`41.09%`** | `16,384` | `4,429,185` → `131,453` | `4,281,348` | **`262.3×`** | `48.81` 张（`0.89%`） |
| **`16,384` 卡强化筛查（Stage 1 SDC 召回 `99.5%`）** | `2,048/2,048` 节点（`16,384/16,384` 卡） | `1.229` / **`0.053`** | `99.999992%` → **`5.15%`** | `16,384` | `4,429,185` → **`22,205`** | **`4,390,596`** | **`269.0×`** | `48.81` 张（`0.89%`） |
| `16,384` 卡局部抽测陷阱（Stage 3 仅测 `50%`） | **`1,024/2,048` 节点（`8,192/16,384` 卡）** | `1.843` / `0.576` | `99.999992%` → **`43.78%`** | `13,926` | `4,429,185` → `147,197` | `4,268,062` | `307.5×`（虚高！） | 漏放 `0.61` 硬坏卡 + `0.05` SDC 卡，净多亏 `13,286` GPU-hours |

这张表揭示了三条极具价值的工程规律：

1. **ROI 随集群规模超线性暴涨**：同步作业中，只要有一张卡出故障，**整个集群的 $N$ 张卡同时陪跑回退**，故障浪费与 $N^2$ 成正比（坏卡数 $\propto N$，单次浪费 $\propto N$），而单机烤机筛选成本仅与 $N$ 成线性正比！因此 `1,024` 卡上筛选 ROI 是 `16.4×`，到了 `16,384` 卡上飙升到 **`262×`—`269×`**——花 1 小时烤机省下超过 `430 万` GPU-hours！
2. **万卡规模下，“95% 召回率”远远不够**：看第二行与第三行的巨大反差——Stage 1 对 SDC 的召回率只是从 `95%` 提高到 `99.5%`，在 `16,384` 卡上作业遭遇 SDC 的概率就从 `41.09%` 骤降到 **`5.15%`**！这正是因为 16 张坏卡漏掉 5% 仍有近 1 张潜伏在集群里，必须通过多轮重复烤机（抓 1-in-N 间歇故障）与覆盖多种矩阵形状／数据分布把 Stage 1 召回率推向 `99%+`。
3. **警惕局部抽测的“分母陷阱”**：看第四行——Stage 3 只测一半节点时，表面 ROI 反而因少花 `2,458` GPU-hours 而显得更高（`307.5×`），但未测的 `1,024` 个节点原封不动把坏卡带入生产，导致总训练浪费反而增加 `15,744` GPU-hours、净收益缩水 `13,286` GPU-hours！**工程铁律：任何筛选报告必须显式写明 `tested_nodes / total_nodes` 与 `tested_cards / total_cards` 两个分母，严禁把局部 Supernode／半柜测试通过率外推为全集群健康率**。
4. **误杀成本的控制**：四阶段累计健康卡误杀约 `48.8` 张（总隔离率 `< 0.9%`）。工程上绝不能“一次偶发异常就直接报废整卡”，而应引入**二次复核池（Quarantine & Retest）**：隔离后单跑一轮确定性烤机或 DCGM Level 3/4，误报健康卡可快速放回热备池，真坏卡则留存完整日志发起 RMA。

### 5.3 线上训练期的三板斧：防线不能只停在投产前

芯片会老化，热界面材料会劣化，投产前健康的节点跑满 3 周后也可能演化成新的 Mercurial Core。因此 Stage 4（训练期）必须配合三类轻量在线防线：

1. **抽样 ABFT 校验**：无需对每一步的每一层 GEMM 都开 ABFT（以免增加小矩阵 kernel 启动开销），而是对大尺寸前向／反向投影层（如 $M, N, K \ge 4096$ 的 MLP／QKV 矩阵乘）按固定步数间隔（例如每 100 步）或在检测到梯度范数异常突增时动态开启 ABFT，把算术通路开销压到 `< 0.1%`，一旦出现有限值大振幅翻转立刻抓现行。
2. **异步确定性金丝雀（Canary）与节点二分定位**：在训练步间空闲期（或发现 Loss 尖峰后），调度全集群各卡运行同一组极短（秒级）的确定性 BF16/FP8 GEMM 基准并上报 SHA-256 指纹；若某组出现分歧或间歇性异常无法单次复现，则把训练节点一分为二在隔离副本上重放触发尖峰的数据分片，通过 $O(\log_2 N)$ 次二分定位在 `2,048` 台机器中用 $\le 11$ 步锁定隐形坏节点。
3. **节点遥测自动分级分诊**：实时聚合 NVML ECC、内核 XID、NVLink 活跃链路／带宽、PCIe 位宽与稳态频率，按“硬故障隔离 (`QUARANTINE_HARD_FAIL`) > SDC 嫌疑隔离 (`QUARANTINE_SDC_SUSPECT`) > 降级观察 (`DEGRADED_LINK_OR_CLOCK`) > 健康 (`HEALTHY`)”四级严格优先级自动打标，防止低优先级的“PCIe 降宽告警”掩盖高优先级的 `XID 95` 或 SDC 违例。

---

## 6. 代码练习

本节两道练习均只需 **PyTorch CPU + Python 标准库** 即可在本机完整运行与验证（不需要 GPU）。起始脚手架位于 [code/exercises.py](code/exercises.py)，完整参考答案位于 [code/answers.py](code/answers.py)，单元测试位于 [code/test_answers.py](code/test_answers.py)，原子化结果导出脚本位于 [code/run_answers.py](code/run_answers.py)。

### 练习一：实现 BF16/FP32 GEMM 静默故障注入器、Higham 标定 ABFT 校验定位器与跨卡多数表决筛查器

**目标**：亲手构建面向算术通路 SDC 的两道核心检测防线，并通过对比实验厘清“ABFT 校验和”与“确定性多卡比特多数表决”的精确能力边界。

**要求实现的函数**（完整签名与数据类见 [code/exercises.py](code/exercises.py)）：
1. `inject_gemm_sdc_fault(tensor, fault, step_index=0) -> torch.Tensor`：
   - 支持 2D `bfloat16` 与 `float32` 张量；严格校验 `fault_kind` 合法性、坐标越界、IEEE-754／BF16 指数／尾数位域边界（BF16 指数 `[7, 14]`、尾数 `[0, 6]`；FP32 指数 `[23, 30]`、尾数 `[0, 22]`）、`trigger_period >= 1`、`lane_width` 不越界以及 `step_index` 非负整数（拒绝 `bool`）。
   - 使用原始比特异或（`view(torch.uint16)` / `view(torch.int32)`）实现真实单比特翻转；对 `intermittent_exponent_flip` 仅在 `(step_index + 1) % trigger_period == 0` 时触发；对 `stuck_at_zero_lane` 将连续 `lane_width` 列清零。
2. `run_gemm_abft_check(a, b, *, fault=None, step_index=0, safety_factor=1.5) -> ABFTCheckResult`：
   - 在 `torch.no_grad()` 下计算原生精度观测输出 `C_obs = inject(A @ B)`，并在 **FP64** 中计算行和残差 `C_obs e_N - A(B e_N)` 与列和残差 `e_M^T C_obs - (e_M^T A)B`（消除长维度校验和累加舍入误报与 FP32 校验和溢出），同时在结果中保存逐索引 `suspected_row_tolerances` / `suspected_col_tolerances`。
   - **关键约束**：逐行／逐列容差**只能依赖 $|A|$ 与 $|B|$**（公式见第 3.2 节），禁止使用 `C_obs` 计算阈值；必须保证健康 BF16 随机矩阵、全正元素对抗矩阵以及高相消宽矩形 FP32 矩阵（如 `(4, 2) @ (2, 16384)`）均零误报。
3. `locate_single_sdc_fault(a, b, observed_c, check) -> LocalizedFaultResult`：
   - 严格校验 `observed_c.dtype == a.dtype`、`check` 容差非负有限与疑似坐标未越界；区分四类状态：`clean`、`nonfinite_overflow`（包括 `observed_c` 含非有限值或残差／修复误差溢出）、`single_element_localized`（唯一越界行列且行列残差在逐索引容差之和 `row_tol[r] + col_tol[c]` 内一致，输出 `(row, col)`、均值估计 $\hat{\Delta}$ 与在线减除修复后的 `corrected_max_error`）和 `multi_element_or_lane_fault`。
4. `run_cross_gpu_majority_screen(a, b, gpu_faults, *, repeats=8) -> MajorityScreenResult`：
   - 要求至少 `3` 张模拟 GPU；对每轮每张卡的输出提取小端序原始比特字节（BF16 走 `uint16`、FP32 走 `int32` 保留符号零与 NaN 载荷差异）计算 SHA-256 哈希，取严格多数派作为共识指纹，校验**跨轮次共识指纹不变性**（防相关间歇多卡故障翻转基线），标记所有偏离卡及失配轮次并识别间歇故障。

**验收条件**：通过 [code/test_answers.py](code/test_answers.py) 中 `TestExercise1SdcAndAbft` 全部 7 项测试（含 `saved_tensors_hooks` 零保存张量验证），以及输入边界测试。

<details>
<summary>详解与参考答案</summary>

**解题思路与关键设计点**：
1. **为何不能用 `C_obs` 算容差**：若用 `u * |C_obs|` 算容差，当某元素因指数位翻转放大 `256×` 时，容差也会同步膨胀，导致极端情况下漏报或定位失真。用输入幅值 $|A|(|B|e_N)$ 计算 `row_scale` 既独立于受损输出，又严格满足单次舍入上界 $|C_{ij}| \le (|A||B|)_{ij}$，因此即便遇到全正对抗矩阵也不会误报。
2. **为何 `locate_single_sdc_fault` 要用逐索引容差校验行列残差一致性**：当一条 8 元素 Lane 归零时，有时某一行总和误差很大但恰好只有 1 列超出列容差，若仅凭 `len(suspected_rows) == len(suspected_cols) == 1` 就判定为单点错误，会产生错误定位；同时面对行／列幅值异构矩阵时，必须使用该具体位置的 `row_tol[r] + col_tol[c]`（而非全局最大容差）作为守卫，才能可靠识别同行多元素故障。
3. **小端序原始比特哈希与 `no_grad()` 卫生**：BF16 通过 `.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()`、FP32 通过 `.view(torch.int32).numpy().astype("<i4", copy=False).tobytes()` 提取原始比特，保留 `-0.0`/`+0.0` 与不同 `NaN` 载荷差异；全部张量校验与检测路径包裹在 `torch.no_grad()` 下（包括 `torch.isfinite` 检查），确保传入 `requires_grad=True` 参数时不会往计算图保存任何张量。

**完整实现**：见 [code/answers.py](code/answers.py)（`inject_gemm_sdc_fault`、`run_gemm_abft_check`、`locate_single_sdc_fault`、`run_cross_gpu_majority_screen`、`run_exercise1_suite`）。

**运行命令与实测结果**（本机 Python `3.12.16` + PyTorch `2.15.0` CPU，日志归档于 [evidence/runs/unittest.txt](evidence/runs/unittest.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu-check
```

关键实测输出摘要：
- **手算 `4×4` BF16 例子**：`C[1,2] = 2.0 -> 8.0`，行／列残差均为 `6.0`（容差 `0.0938`），精确定位 `[1, 2]`，`estimated_delta = 6.0`，`corrected_max_error = 0.0`。
- **`64×64` BF16 对比实验**：
  - 健康矩阵：行残差 `0.0685 < 4.4805`，零误报；
  - 有限指数 Bit 10 翻转（`C[0,0]`）：`has_nonfinite = false`，行残差 `884.52`，ABFT 精确定位 `[0, 0]`，修复后误差由 `884.53` 降至 `0.0216`；
  - Bit 14 溢出（`C[0,2]`）：`has_nonfinite = true`，残差与参考误差如实序列化为 `"NaN"`，判为 `nonfinite_overflow`；
  - 8 元素 Lane 卡死归零（第 `23` 行 `[40:48]`）：行残差 `19.81 >> 4.48`，判为 `multi_element_or_lane_fault`；
  - 1-ULP Bit 0 尾数翻转：行残差 `0.0685 < 4.4805`，**被 ABFT 漏过**；
- **`64×64` FP32 对比实验**：因 FP32 容差缩小近 `1000×`（`0.00444`）且校验和采用 FP64 累加，尾数 Bit 22 翻转（偏差 `-1.0`）被 ABFT 捕获并精确定位 `[0, 0]`，修复后最大误差仅 `1.82e-6`。
- **8 卡 × 16 轮跨卡多数表决**：健康共识指纹前缀 `af66acc2fa3ca029`，精准标出 `flagged_gpu_ids = [2, 5]`——其中 GPU 2（永久 1-ULP 尾数翻转，ABFT 漏过）在全部 `16` 轮（`0..15`）均被检出，GPU 5（1-in-7 间歇指数翻转）在第 `6` 与 `13` 轮被检出（`detected_intermittent = true`）。

**常见错误与边界**：
- 在测试断言里写 `float(val or 1.0)` 会把精确等于 `0.0` 的 `corrected_max_error` 误判成 falsy；应先显式判断 `is not None`。
- `bool` 是 Python `int` 的子类，若未拦截 `isinstance(x, bool)`，`step_index=True` 或 `num_gpus=True` 会绕过类型检查。

</details>

### 练习二：构建四阶段集群筛选漏斗、GPU-hour 经济学模型与节点遥测分诊引擎

**目标**：用可复算的数值模型量化万卡集群投产前筛选的风险压缩、误杀代价、局部抽检陷阱与经济回报，并实现生产可用的四级节点健康分诊逻辑。

**要求实现的函数**（完整签名与数据类见 [code/exercises.py](code/exercises.py)）：
1. `compute_fleet_contamination_probability(num_gpus, defect_rate) -> float`：
   - 使用 `-math.expm1(num_gpus * math.log1p(-defect_rate))` 避免小概率下的浮点精度坍塌；严格校验 `num_gpus >= 0`（拒绝 `bool`）与 `defect_rate` 有限且在 `[0, 1]`。
2. `evaluate_screening_funnel(config: FleetScreeningConfig) -> FleetFunnelReport`：
   - 按阶段顺序递推残余硬坏卡数、残余 SDC 卡数、误杀健康卡数与阶段筛选投入（GPU-hours）；
   - 每个阶段按 `node_fraction_tested` 计算 `tested_nodes`、`tested_cards`、`untested_nodes`、`untested_cards`（严格守恒 `tested + untested == total`），未测节点不享受该阶段召回率，并在任意阶段存在未测节点时生成非空 `coverage_warning`；
   - 计算筛选前后的作业污染概率、预期训练浪费 GPU-hours（上限截断于 `training_duration_hours * total_cards`）、净节省 GPU-hours 与 `roi_ratio`。
3. `triage_node_health_report(snapshot: NodeTelemetrySnapshot) -> NodeTriageDecision`：
   - 严格校验全部遥测字段有限且类型合法（含 `bool` 与非空 `str` 校验），并与 `NVIDIA/nccl` `v2.32.7-1` `diagnostics_xid.cc` 的 XID 分类对齐，按以下优先级返回决策并汇总全部触发原因：
     1. `QUARANTINE_HARD_FAIL`：可见 GPU 数不等于期望值、存在未纠正 ECC、Row Remapping 失败、包含 NCCL `resetGpu` 码（`{46, 62, 64, 95, 109, 110, 119, 120, 136, 140, 143, 155, 156, 158}`）或硬故障 XID（`{48, 74, 79}`）、`XID 94`（运行期为 `RESTART_APPLICATION`，投产前准入从严升级为隔离）或存在失活 NVLink；
     2. `QUARANTINE_SDC_SUSPECT`：确定性 GEMM 指纹失配次数 `> 0` 或 ABFT 违例次数 `> 0`；
     3. `DEGRADED_LINK_OR_CLOCK`：PCIe 位宽低于期望、Row Remapping Pending 或日志含历史 `XID 63`（分别给出准确原因）、可纠正 SBE 速率 `>= 100/hr`、NVLink 带宽低于期望 `90%` 或稳态频率比低于 `0.90`；
     4. `HEALTHY`：全部健康。

**验收条件**：通过 [code/test_answers.py](code/test_answers.py) 中 `TestExercise2ScreeningFunnelAndTriage` 与 `TestInputValidationAndCliSecurity` 全部断言（含 `-O` 模式与 CLI 原子写入安全边界测试）。

<details>
<summary>详解与参考答案</summary>

**推导与关键边界**：
1. **多阶段独立筛查的残余递推**：设第 $s$ 阶段实际测试卡覆盖率为 $c_s = \frac{\text{tested\_cards}_s}{\text{total\_cards}}$，对硬故障／SDC 的固有召回率为 $r_{h,s}, r_{\text{sdc},s}$，则该阶段有效召回率为 $c_s r_{h,s}$ 与 $c_s r_{\text{sdc},s}$。残余缺陷卡数按 $R_{s} = R_{s-1}(1 - c_s r_s)$ 衰减，同时健康卡按误报率 $\text{FPR}_s$ 被隔离 $H_{s-1} \cdot c_s \cdot \text{FPR}_s$ 张。
2. **经济性指标区分毛 ROI 与净节省**：`roi_ratio = (wasted_unscreened - wasted_screened) / screening_gpu_hours`，而 `net_saved_gpu_hours = wasted_unscreened - wasted_screened - screening_gpu_hours`。如第 5.2 节表格所示，局部抽测（Stage 3 仅测 50%）会让 `roi_ratio` 看似从 `262.3×` 升至 `307.5×`，却使 `net_saved_gpu_hours` 减少 `13,286` GPU-hours——因此做工程决策必须看净节省与残余风险，绝不能只盯局部 ROI。
3. **分诊优先级与全因保留**：当一台节点同时触发 `XID 95`、未纠正 ECC 与 `XID 63`（如 `node-0042-xid95-uncontained`）时，判决必须升级为最高级别的 `QUARANTINE_HARD_FAIL`，同时在 `reasons` 中完整保留次级告警便于运维排查。

**完整实现**：见 [code/answers.py](code/answers.py)（`compute_fleet_contamination_probability`、`evaluate_screening_funnel`、`triage_node_health_report`、`run_exercise2_suite`）。

**实测结果与硬件边界**：
- 全套 `15` 项单元测试在标准模式（`5.502s`）与 `-O` 优化模式（`5.461s`）下全部通过（[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)）；Ruff 静态检查、Ruff `S` 安全检查、Ruff `C90,PLR` 复杂度与重构检查、Ruff 格式检查与 `mypy --strict`（零 `# type: ignore`）全部零问题通过（[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)）。
- **验证边界**：练习二为第一性原理概率与经济学分析模型及结构化遥测分诊规则；实际集群中单卡缺陷率、各阶段真实召回率与误报率随芯片制程批次、机房散热与烤机向量组合而变化，需以真实交付批次的统计历史校准，不可把模型参数直接当作某特定机房的实测数字。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 数据中心 GPU 的 HBM 和 SRAM 都有 SECDED ECC，为什么还会出现静默计算错误（SDC）？为什么它比 GPU 掉卡（XID 79）更危险？ | SECDED ECC 保护的是存储体（HBM／SRAM）里的比特翻转，不覆盖 Tensor Core 乘加阵列、移位器、浮点指数规约逻辑等算术组合通路。瞬时电压降或硅片边缘缺陷导致算术单元算错后，错误结果在写入受 ECC 保护的内存时会被忠实赋予合法校验码，全程零硬件告警。更危险的是：BF16 指数高位翻转常产生合法的巨大有限值（如 `0.25 -> 8.51e37`），直接穿透 `NaN`/`Inf` 检查，经 `AllReduce` 在一步内污染万卡梯度并写入 Checkpoint；而 `XID 79` 属于 Fail-Stop，秒级拦截，最多回退 15—30 分钟。 |
| **实现分析** | 既然 ABFT 校验和的理论开销对 `4096×4096` GEMM 不到 0.1%，为什么不能直接用 ABFT 替代投产前的多卡比特多数表决？两者在代码和数值上分别有什么边界？ | ABFT 依赖线性校验和 $e^\top C = (e^\top A) B$，在 BF16／FP16／FP8 低精度下必须按 Higham 误差界设置容差（仅依赖 $|A|, |B|$，防受损输出撑大阈值）来避免正常舍入误报。因此 ABFT 擅长以极低开销在线拦截**大振幅有限值指数翻转与 Lane 卡死归零**，但对 **1-ULP 最低位尾数翻转**会因落入舍入噪声底而漏报。多卡确定性多数表决在投产筛选期固定输入与确定性内核，用原始字节 SHA-256 逐比特比对，可 100% 捕获 1-ULP 漂移，配合多轮重复（`repeats`）还能抓出 1-in-N 间歇性 Mercurial Core，但其 $N\times$ 算力成本只适合筛选期与秒级金丝雀，不适合在线每步全量运行。 |
| **方案选择** | 万卡集群交付时间很紧，产品经理希望 Stage 3 跨机 `nccl-tests` 只抽测 20% 节点以节省半天工期，你会怎么用数据反驳或折中？ | 首先用概率公式和分母账本说明：同步训练是木桶效应，未测的 80% 节点不会神奇继承已测节点的健康率（严禁局部外推全集群）；`16,384` 卡同步训练每漏 1 张 SDC 卡，潜伏加回退损失就高达数十万 GPU-hours，而全量 1 小时筛选仅花费 `16,384` GPU-hours，ROI 超百倍。如果工期确实紧张，正确折中不是“跳过 80% 节点的覆盖”，而是**压缩单轮耗时但坚持 100% 节点覆盖**：按机柜／Rail 分组并行跑短时全覆盖筛选（所有节点分母必须达到 `100%`），把耗时最长的 DCGM Level 4 留给初筛异常或返修隔离池节点。 |
| **排障验证** | 线上万卡训练跑了 18 小时突然出现不可解释的 Loss 尖峰，全部节点无 XID、无未纠正 ECC、梯度里也没有 `NaN`，怀疑是某张卡发生间歇性 SDC，你如何一步步把坏卡揪出来？ | 第一步先保现场与防扩散：记录尖峰前后的 Checkpoint、数据分片编号、梯度范数与各 rank 遥测（含可纠正 SBE 速率、降频比、NVLink 错误计数、温度异常），切勿盲目覆盖最近健康 Checkpoint。第二步跑快速全集群确定性金丝雀（同输入 BF16/FP8 GEMM 多轮重复 + SHA-256 多数表决，重点覆盖高功耗满载与功率阶跃），看能否直接抓出离群卡。第三步若静态金丝雀未复现（强输入或热条件依赖），对健康 Checkpoint + 触发尖峰前的数据分片做确定性重放（Deterministic Replay），按作业节点集合做**二分排查**（$2,048$ 节点最多 11 轮，或按 DP 副本分组对比同数据副本的梯度哈希），定位到具体节点后再做单机隔离、DCGM Level 3/4 与 Pulse Test 复现并送修 RMA。 |

---

## 8. 适用范围与延伸

### 8.1 教学简化、证据边界与常见误区

- **CPU 数值实验 vs 真实 GPU 硬件**：练习一已在本地 PyTorch CPU 上通过真实 BF16／FP32 比特异或精确验证了指数／尾数翻转爆炸半径、ABFT 容差标定、单点定位修复与跨卡多数表决机制；但真实的硅片电压降、Tensor Core 硬件微架构流水线故障与 NVSwitch／InfiniBand 物理层误码未在本机复现。
- **分析模型 vs 生产账单**：练习二的四阶段筛选漏斗与 ROI 数据属于可复算的第一性原理期望模型，其参数（如 `0.1%` SDC 率、`14` 小时 SDC 损失）用于揭示规模放大规律与分母陷阱，不能等同于任何特定云厂商或集群的实测失效率。
- **经典论文的外推边界**：Hochschild et al. (2021) 与 Dixit et al. (2021) 的实测主体为大规模 CPU 机群；Llama 3 (2024) 提供了 `16,384` 张 H100 GPU 集群的一手中断与 SDC 统计，但各代 GPU 架构（Hopper／Blackwell 等）与不同封装／液冷设计下的具体失效率分布会持续演化。
- **核心误区再提醒**：（1）不要把“NVML 读不到 ECC”当成“0 错误”（参考 NCCL RAS `diagnostics_gpu.cc` 对 `nAvailable < commNRanks` 的显式告警）；（2）不要把“单卡 `0.1%` 失效率”直接理解成“万卡作业 `0.1%` 失效率”；（3）不要把“抽测部分 Supernode 通过”直接外推为“整集群通过”。

### 8.2 下一步问题

投产筛选把绝大部分“带病上岗”的坏卡挡在了门外，但万卡集群在连续运行数周的过程中，仍不可避免会出现**运行时慢卡（Straggler）与集体通信卡死（NCCL Hang）**——某张卡既没掉线也没算错，只是因为一条 NVLink 退化、一次偶发丢包或内核抖动拖慢了整个同步步长，甚至让 `16,384` 张卡集体卡在同一个 `AllReduce` 里。下一节 [12.02 慢卡检测与 NCCL Hang：Watchdog、Flight Recorder 与时间轴定位](../02-straggler-detection-nccl-hang-flight-recorder/README.md) 将沿着本节的 NCCL RAS 基础设施继续深入，拆解训练运行时的超时监控与通信黑匣子取证。

---

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。配套代码：[code/README.md](code/README.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
