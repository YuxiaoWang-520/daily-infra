---
title: "自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "11-kernel-engineering-and-triton"
section: "04"
article_id: "11.04"
topics: [kernel-verification, numerical-accuracy, higham-error-bound, autotune, triton, l2-cache-flush, nsight-compute, roofline, warp-stall, pytorch-inductor]
prerequisites: ["01.03", "02.01", "02.02", "02.03", "03.01", "11.03"]
source_checked_at: "2026-12-02T17:23:52+08:00"
---

# 自定义 Kernel 怎样做数值等价验收、Autotune 调参，以及看懂 Nsight Compute（Roofline／SOL／Warp Stall）精准定位瓶颈？

<!-- textbook-nav -->
> 章节位置：[全书目录](../../index.md) / [第 11 章：自定义 Kernel、Triton 与底层性能调优](../README.md) / 第 11.04 节
> 上一节：[11.03 软件流水线、多级双缓冲、TMA 与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md)
> 下一节：[11.05 Triton / CUTLASS Kernel 模板与自动调优深化](../05-inductor-templates-mix-order-and-autotuning/README.md)

> 写出能跑通的自定义 Triton／CUDA Kernel 只是前半程，真正决定它能否安全上线且跑近硬件极限的，是一条严密的**“数值等价门禁 → 防污染与冷 L2 基准 Autotune → Nsight Compute（NCU）指标决策树”**闭环。数值验收不能靠“把 BF16 输出与 PyTorch 基线跑一次拍脑袋的 `allclose(1e-2)`”，而必须依据 Higham 归约误差界 $\gamma_K = \frac{Ku}{1-Ku}$ 建立**黄金三元组（FP64 参考 + PyTorch 基线 + 自定义 Kernel）**并叠加非 2 的幂尾部、非连续转置、动态范围离群值与 `NaN`/`Inf` 对抗用例；性能调参必须配合 `reset_to_zero`/`restore_value`、早剪枝与冷 L2 冲刷（如 Triton 的 `256 MB` `clear_cache`），避免把驻留 L2 的 `2×–4×` 虚高带宽误判为真实 HBM 吞吐；最后再通过 NCU 的 **SOL（Compute／DRAM %）→ Occupancy → Warp Stall 分布 → 合并访存（`sectors/request`）与 SMEM Bank Conflict** 逐层下钻，把“盲改参数”变成可验证的外科手术。读完本节后，你能从零搭建生产级自定义算子验收与调优闭环，读懂 `triton` 与 `PyTorch` 底层校验／自动调参源码，并看懂 NCU 报告精准定位六大常见 GPU 瓶颈。

---

## 1. 从一个真实场景开始

在前面三节中，我们已经掌握了 Triton 块级编程模型、内存合并与片上分块，以及 [11.03 软件流水线、多级双缓冲、TMA 与 Warp 分工](../03-software-pipelining-tma-warp-specialization/README.md)。现在你为大模型推理／训练写了一个融合的 BF16 Triton Kernel（例如带残差加法的 RMSNorm 或 Split-K GEMM），准备替换原版 PyTorch 算子。结果一进联调就连续踩中三个典型工程雷区：

1. **正确性雷区（假通过与假失败并发）**：在 `1024 × 1024` 的标准正态分布随机张量上，你用 `triton.testing.assert_close(out, ref_bf16)`（默认 `atol=1e-2, rtol=0, equal_nan=True`）顺利绿灯；可一接到线上实际词表／长上下文维度 `M = 137, N = 4099, K = 513` 或转置视图输入，训练 Loss 突然发散，甚至悄悄吞掉了梯度里的 `NaN`。反过来，当你把容差拧紧到 `atol=1e-5, rtol=1e-3` 直接比对两个完全正确的 BF16 实现（普通归约 vs Split-K 归约）时，单测又频繁报 `1 ULP` 假失败。
2. **计时与 Autotune 雷区（虚高带宽与脏数据）**：你用简易 `torch.cuda.Event` 循环测一个 `40 MB` 输入张量的带宽，在 H100 SXM（HBM3 物理峰值 `3,350 GB/s`）上竟然测出 `6,771 GB/s` 的“超光速带宽”；把 Split-K 原子累加 Kernel 塞进 `@triton.autotune` 后忘记写 `reset_to_zero`，结果调参阶段把输出张量累加了上百遍，调完直接产出错误结果。
3. **排障盲区（看不懂为什么慢）**：你在 Nsight Compute 里看到某个 Kernel 的 `Compute (SM) = 32%`、`DRAM = 28%`，既不是算力满载也不是带宽满载；或者另一个转置 Kernel 的 `DRAM = 80%` 看似吃满带宽，端到端吞吐却只有预期的 `1/8`。盲目调大 `BLOCK_M`、`num_warps` 和 `num_stages` 反而越调越慢。

我们要同时守住三条工程红线：**零静默数值缺陷**、**真实可复现的调优加速**、**基于硬件计数器的确定性瓶颈定位**。由此引出本节唯一的主问题：

> **自定义 Kernel 怎样建立科学且抗误报的数值等价验收体系、避开 Autotune 与微基准计时陷阱，并读懂 Nsight Compute（Roofline／SOL／Warp Stall／Memory Workload）将性能瓶颈精准定位到代码行？**

---

## 2. 先补齐必要基础

在进入完整公式和源码之前，先用三个**几步就能算清的极小例子**建立直觉，并当场拆穿初学者最容易掉进去的三个误区。前置数值格式基础可回看 [01.03 同一个计算，为什么 FP32、BF16、FP16 的结果不同？](../../01-tensor-and-numerics/03-floating-point-formats/README.md)，Roofline 与异步计时前置见 [02.01 一个算子究竟受算力还是内存带宽限制？](../../02-gpu-and-kernels/01-roofline-basics/README.md) 和 [02.03 GPU 计时为什么需要理解异步执行和同步？](../../02-gpu-and-kernels/03-gpu-asynchronous-timing/README.md)。

### 2.1 数值验收直觉：为什么直接比对两个 BF16 输出会误导你？

先只看**一个数**。在 BF16 中（1 位符号、8 位指数、7 位显式尾数，加上隐含前导 `1` 共 $p = 8$ 位有效精度），数值 `1.0` 对应的相邻可表示间距（**ULP，Unit in the Last Place**）是 $2^{-7} = 0.0078125$。也就是说，`1.0` 的下一个 BF16 值是 `1.0078125`，正中间的**半格中点**是：

$$
x_{\text{ref}} = 1.0 + 2^{-8} = 1.00390625
$$

假设某个内积在 FP64 精确计算下的真值恰好落在 `1.00390625` 附近（例如真值就是 `1.00390625`）：

- **PyTorch BF16 基线**按从左到右的顺序在 FP32 中累加，结果是 `1.00390624`，落回 BF16 时向下舍入为 **`1.0`**，相对 FP64 真值的误差是 `0.00390625`（恰好 `0.5 ULP`）；
- **你的自定义 Split-K BF16 Kernel** 把 $K$ 维拆成两半并行累加再合并，因为浮点加法不满足结合律 $(a+b)+c \neq a+(b+c)$，FP32 中间结果是 `1.00390626`，落回 BF16 时向上舍入为 **`1.0078125`**，相对 FP64 真值的误差同样是 `0.00390625`（同样只有 `0.5 ULP`！）。

现在看看**误区一：直接把自定义 BF16 输出和 PyTorch BF16 基线跑紧容差 `assert_close(cand, base, rtol=1e-3, atol=1e-5)`**：

- 两者之差 $|1.0078125 - 1.0| = 0.0078125$，而允许阈值只有 $10^{-5} + 10^{-3} \times 1.0 = 0.00101$，误差超限 **`7.7×`**，测试直接红灯！
- 然而，你的自定义 Kernel 精度与 PyTorch 基线**完全一样好**（距离 FP64 真值都只有 `0.00390625`）！

反过来，如果某个算子存在真实缺陷（比如 PyTorch 基线和自定义 Kernel 都错误地用 BF16 直接累加，或者你把容差放宽到拍脑袋的 `atol=0.1`），“两两互比”或“拍脑袋放宽容差”又会把真正致命的错误放进生产。

**正确做法：黄金三元组（Gold-Standard Triplet）+ 理论误差界**。把**送入低精度 Kernel 的同一份低精度输入张量**升维到 FP64（例如 `A_bf16.to(fp64) @ B_bf16.to(fp64)`）算出精确真值 $y_{\text{ref}}$（注意：必须对量化后的输入升维，否则会把“输入本身精度损失”和“Kernel 计算缺陷”混为一谈！），然后同时度量：

1. 候选 Kernel 对 FP64 参考的误差：$e_{\text{cand}} = \|y_{\text{cand}} - y_{\text{ref}}\|$；
2. 可信基线（如 PyTorch Eager）对 FP64 参考的误差：$e_{\text{base}} = \|y_{\text{base}} - y_{\text{ref}}\|$；
3. 门禁判据：在确保 `NaN`/`Inf` 零失配与高余弦相似度（如 $\ge 0.999$）的前提下，要求 $e_{\text{cand}}$ 不超过基线误差的安全倍数（如 $e_{\text{cand}} \le \alpha \cdot e_{\text{base}} + \text{tol}$，$\alpha = 2.0$）。

在上面的中点例子里，$e_{\text{cand}} = e_{\text{base}} = 0.00390625$，三元组门禁以 `1.0×` 基线误差稳稳放行；而一旦真的漏写尾部掩码或用 BF16 累加，$e_{\text{cand}}$ 会瞬间飙到 $e_{\text{base}}$ 的几十甚至上千倍，立刻被拦死。

**Higham (2002) 归约误差界——为什么容差不能脱离归约长度 $K$ 与输入幅值**：对长度为 $K$ 的内积 $s = \sum_{k=1}^K x_k y_k$，在单位舍入误差 $u = 2^{-p}$（最近偶数舍入，$p$ 为含隐含位的有效尾数位数）下，Higham (2002) 定理 3.1 证明当 $K u < 1$ 时，最坏情况绝对误差满足：

$$
|\hat{s} - x^\top y| \le \gamma_K \cdot |x|^\top |y|, \qquad \gamma_K = \frac{K u}{1 - K u}
$$

而在独立零均值随机舍入误差假设下，Higham & Mary (2019) 证明典型误差按概率界 $\tilde{\gamma}_K \propto \sqrt{K} u$ 增长。注意这个公式里藏着两个关键结论：

1. 误差上界正比于**归约长度 $K$** 和**绝对值内积 $|x|^\top |y|$**（而不是结果大小 $|x^\top y|$）。当正负大数剧烈相消（$|x|^\top |y| \gg |x^\top y|$）时，固定 `rtol * |expected|` 会彻底失效；
2. 对 BF16，$u = 2^{-8} = 1/256$。只要归约长度 $K \ge 256$，就有 $K u \ge 1$，确定性界 $\gamma_K$ **直接发散**！一旦累加和涨到 `1024`，BF16 的 ULP 是 `8.0`，后续几百个 `~0.14` 的小乘积会被全部吞噬成 `0`（称为 **swamping**）。这从数学上钉死了为什么现代低精度 GEMM／Softmax／RMSNorm **必须用 FP32 累加器**（$u = 2^{-24}$，即使 $K = 4096$ 时 $\gamma_{4096} \approx 2.442 \times 10^{-4}$）。

### 2.2 计时与 Autotune 直觉：为什么不冲刷 L2 会测出“超光速带宽”？

再看一个只有两步乘除的小例子。H100 SXM 的片外 HBM3 理论带宽峰值是 `3,350 GB/s`，但片上 L2 Cache 容量高达 **`50 MB`**，有效带宽可达 `~10,000 GB/s` 量级（约 HBM3 的 `3×`）。

假设你在测一个逐元素（elementwise）Kernel，读写总工作集是 **`40 MB`**（例如读 `20 MB`、写 `20 MB`），固定 Kernel 启动与排空开销为 `2.0 us`：

- **真实冷 L2（每次测量前清空 L2）**：`40 MB`（`41,943,040 B`）必须经由 HBM3 搬运，传输耗时 $41{,}943{,}040 / (3{,}350 \times 10^3) = 12.520\text{ us}$，加上 `2.0 us` 固定开销共 **`14.520 us`**，实测有效带宽 **`2,888.58 GB/s`**（HBM3 峰值的 `86.2%`）；
- **误区二：不冲刷 L2 直接循环测 100 次**：第 1 次热身就把 `40 MB` 全部装进了 `50 MB` L2 Cache，接下来 100 次迭代全部命中 L2，传输耗时缩水到 $41{,}943{,}040 / (10{,}000 \times 10^3) = 4.194\text{ us}$，总耗时 **`6.194 us`**，换算出来的“表观带宽”高达 **`6,771.23 GB/s`**——虚高 **`2.34×`**，比 H100 HBM3 物理上限还高出一倍多！

除了 L2 缓存污染，自动调参（Autotune）还有第二个隐蔽坑：**原地修改（in-place）与原子累加（`tl.atomic_add`）污染**。当 `@triton.autotune` 为 20 组 `triton.Config` 各跑几十次基准时，如果输出缓冲区是 `atomic_add` 累加的（典型如 Split-K GEMM 或反向梯度归约），又不传 `reset_to_zero=['c_ptr']`，那么第 20 组配置测完后缓冲区里攒的是前面所有配置的累加和，最终选出最优配置再跑一次时，结果直接错掉！同理，对原地改写输入张量的算子，必须传 `restore_value=['x_ptr']`，否则调参后原输入已经被改得面目全非。

### 2.3 Nsight Compute（NCU）直觉：看懂 SOL、Occupancy 与 Warp Stall

最后澄清**误区三：把 `DRAM Throughput = 80%` 当成“已经跑满硬件”**。

回忆 [02.02 thread、warp、block 映射与合并访存](../../02-gpu-and-kernels/02-gpu-parallel-mapping/README.md)：NVIDIA GPU 经由 L1/TEX 发起全局内存请求时，硬件搬运的最小事务粒度是 **`32 B` Sector**（一条 `128 B` 缓存行包含 `4` 个 Sector）。

- 当一个 Warp 的 `32` 条线程连续读取 `32` 个 FP32（共 `128 B`）时，只需要 **`4 sectors / request`**，载荷利用率 `100%`；
- 当一个朴素矩阵转置按列跨步读取（相邻线程跨度 32 个 FP32 = `128 B`）时，32 条线程各命中一个不同的 32 B Sector，单次请求被迫拉取 **`32 sectors / request`**！此时硬件被迫多搬 **`8×`** 字节——其中 `87.5%` 都是读进来直接丢弃的废数据！
- 结果在 NCU 里你看到 `gpu__dram_throughput = 80%`（HBM 确实忙得冒烟），可按算法真正需要读写的有效字节数一除，**有效算法带宽只有峰值的 `10.27%`（`344 GB/s`）**！

因此，看懂 NCU 必须掌握四组核心硬件概念：

1. **Speed of Light（SOL，光速百分比）**：衡量算子相对硬件持续峰值的利用率，核心看 `Compute (SM) [%]`（`sm__throughput.avg.pct_of_peak_sustained_elapsed`）与 `DRAM [%]`（`gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`；以及涵盖 L1/L2/DRAM 的综合 `Memory [%]` 即 `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`）。两者都 `< 60%` 时，说明既没打满算力也没打满带宽，掉进了**延迟／占用率／结构冲突区**。
2. **Occupancy（占用率）与波量化（Wave Quantization）**：实测活跃 Warp 占比 `sm__warps_active.avg.pct_of_peak_sustained_active`。每块 SM 的寄存器文件（如 H100 为 `65,536` 个 32-bit 寄存器）与 Shared Memory（H100 单 SM 总计 `228 KB`，单 CTA opt-in 动态上限 `227 KB` = `232,448 B`）决定了单 SM 最多常驻几个 CTA（`active_blocks_per_sm`）。此外，如果整个 Grid 发射了 `150` 个 CTA，而 `132` 块 SM 每波最多并发 `132` 个 CTA（`waves = 150 / 132 = 1.136`），那么第 1 波满载跑完后，第 2 波只有 `18` 块 SM 在干活、其余 `114` 块 SM 全在空等，**波量化尾部效率**跌到 $150 / (2 \times 132) = 56.82\%$！
3. **Warp Stall（Warp 停顿原因分布）**：每个周期 Warp 调度器无法发射指令时，NCU 记录停顿原因（`smsp__warp_issue_stalled_*_per_warp_active`）：
   - `stall_long_scoreboard`：等高延迟访存（全局内存 `LDG`／本地内存溢出／L2 与 HBM 返回）；
   - `stall_short_scoreboard`：等短延迟变长依赖（共享内存 `LDS`、特殊寄存器 `S2R`）；
   - `stall_math_pipe_throttle`：算术或 Tensor Core 流水线排满——在计算受限 Kernel 里通常是**良性信号**（前提不是被低吞吐 FP64／SFU 拖满）；
   - `stall_mio_throttle`：MIO（Memory I/O）指令队列满——高发于 **Shared Memory Bank Conflict**、连续密集 `LDS`/`STS` 或高频超越函数 `MUFU`；
   - `stall_barrier`：卡在 `__syncthreads()` / `bar.sync` 等待同 Block 内较慢的 Warp（负载不均或分支发散）；
   - `stall_wait`：固定延迟指令依赖（单线程 ILP 不足）；
   - `stall_not_selected`：Warp 已经**完全就绪（eligible）**，只是调度器本周期挑了另一个就绪 Warp——这是**健康良性指标**，千万别把它当瓶颈去优化！
4. **Memory Workload Analysis**：用 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests` 核查合并访存，用 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 与实际／理想 SMEM wavefront 之比核查 Bank Conflict。

---

## 3. 用具体例子走一遍

下面把整套“数值验收 → 基准与 Autotune → NCU 外科手术定位”闭环画成完整决策图（图源见 [figures/kernel-verify-autotune-ncu-loop.mmd](figures/kernel-verify-autotune-ncu-loop.mmd)），再用三组带具体数字的算例逐一走通。

```mermaid
flowchart TD
    Start["新写或修改自定义 Kernel"] --> NumGate["阶段一：数值等价验收（黄金三元组 + 对抗用例）"]

    subgraph Verify["数值验收门禁（先正确，再调优）"]
        NumGate --> Triplet["FP64 参考 vs PyTorch 基线 vs 自定义 Kernel"]
        Triplet --> Higham["按 Higham 误差界与 dtype 设定容差（rtol / atol / CosSim / ULP）"]
        Higham --> Adv["对抗向量：非 2 的幂尾部、非连续转置、离群值、次正规与 NaN/Inf"]
        Adv --> NumOK{"全部用例通过？"}
    end

    NumOK -- "否：定位掩码、步长、累加精度或 NaN 传播缺陷" --> FixBug["修复正确性缺陷"]
    FixBug --> NumGate

    NumOK -- "是" --> BenchTune["阶段二：可信计时与 Autotune 调参"]

    subgraph Tune["基准测量与配置搜索"]
        BenchTune --> Guard["防污染保护：reset_to_zero / restore_value + key 维度校验"]
        Guard --> Prune["早剪枝：SMEM 上限、寄存器溢出、尾部浪费去重 + perf_model top_k"]
        Prune --> Flush["冷 L2 基准（256 MB clear_cache）或 Proton CUDA Graph 测量"]
        Flush --> BestCfg["锁定最优配置并落盘缓存"]
    end

    BestCfg --> NCU["阶段三：Nsight Compute（NCU）瓶颈定位"]

    subgraph Profile["NCU 外科手术决策树"]
        NCU --> LaunchCheck{"Host Launch >= Kernel 耗时且时长 < 20 us？"}
        LaunchCheck -- "是" --> RLaunch["Launch 开销受限：CUDA Graph 或算子融合"]
        LaunchCheck -- "否" --> SOLCheck{"查看 SOL：Compute % 与 DRAM %"}

        SOLCheck -- "Compute >= 65% 且 math_pipe_throttle 主导" --> RComp["Compute SOL 受限：切换 Tensor Core / FP8 或降 FLOPs"]
        SOLCheck -- "DRAM >= 60% 或 Memory 高" --> CoalCheck{"检查 sectors/request 合并效率"}
        CoalCheck -- "合并效率 < 50%（如 32/4）" --> RUncoal["非合并访存：调整布局、向量化 LDG.128 或 SMEM 转置"]
        CoalCheck -- "合并效率正常（接近 4/4）" --> RMem["HBM 带宽受限：算子融合降读写遍数或提高片上复用"]

        SOLCheck -- "Compute 与 DRAM 均 < 60%" --> StallCheck{"检查 Occupancy 与主导 Warp Stall"}
        StallCheck -- "mio_throttle 高且 SMEM wavefront 比 >= 2" --> RBank["SMEM Bank Conflict：加 Padding 或 Swizzle 布局"]
        StallCheck -- "低 Occupancy、高寄存器、波量化或 stall_barrier 高" --> RLat["延迟／占用率受限：控 maxnreg、缩 Tile、Split-K 或均衡 Warp"]
    end

    RLaunch --> Iter["定向改写 Kernel"]
    RComp --> Iter
    RUncoal --> Iter
    RMem --> Iter
    RBank --> Iter
    RLat --> Iter
    Iter --> NumGate
```

### 3.1 Part A 算例：Higham 误差界、离群值吞噬与对抗测试矩阵

先用 `code/answers.py` 复算不同累加精度与归约长度 $K$（设 $|x|^\top |y| = K$）下的 Higham (2002) 确定性界 $\gamma_K = \frac{Ku}{1-Ku}$ 与随机 RMS 标度 $\sqrt{K} u$（完整输出见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 累加精度 | 单位舍入 $u$ | 归约长度 $K$ | $K \cdot u$ | 确定性 $\gamma_K$ | 是否发散（$Ku \ge 1$） | 概率标度 $\sqrt{K}u$ |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| `FP32` | `5.96e-8` | `128` | `7.63e-6` | `7.63e-6` | 否 | `6.74e-7` |
| `FP32` | `5.96e-8` | `512` | `3.05e-5` | `3.05e-5` | 否 | `1.35e-6` |
| `FP32` | `5.96e-8` | `4,096` | `2.44e-4` | `2.442e-4` | 否 | `3.81e-6` |
| `FP16` | `4.88e-4` | `512` | `0.25` | `0.3333` | 否 | `1.10e-2` |
| `FP16` | `4.88e-4` | `4,096` | `2.00` | **发散** | **是** | `3.13e-2` |
| `BF16` | `3.91e-3` | `128` | `0.50` | `1.0000` | 否 | `4.42e-2` |
| `BF16` | `3.91e-3` | `256` | `1.00` | **发散** | **是** | `6.25e-2` |
| `BF16` | `3.91e-3` | `4,096` | `16.00` | **发散** | **是** | `0.2500` |

看一个肉眼震撼的具体例子（`dynamic_range_outliers_k512`）：构造长度为 $K = 512$ 的内积，首项为 `+1024.0 × 1.0`，中间 `510` 项是小正乘积（每项约 `0.14`，总和约 `71.415`），末项为 `-1024.0 × 1.0` 将首项抵消：

- **FP64 精确参考**：`+1024.0 + 71.41525... - 1024.0 = 71.41525...`；
- **FP32 累加器（PyTorch 基线与正确 Split-K Kernel）**：在 `1024` 处 FP32 的 ULP 是 $2^{-13} \approx 1.22 \times 10^{-4}$，510 个 `~0.14` 的小项毫发无损地累进，最终输出 BF16 `71.5`，相对 FP64 参考误差仅 **`0.0847`**（`rel_l2 = 0.00119`、`cos_sim = 1.0000`、`0 ULP`）；
- **错误使用 BF16 累加（`buggy_bf16_accum`）**：第 0 步后累加和来到 `1024.0`，BF16 在 `[1024, 2048)` 区间的步长是 **`8.0`**！此后连续 510 次加上 `~0.14`（远小于半个步长 `4.0`），每一次都在舍入后纹丝不动地留在 `1024.0`，最后一步减去 `1024.0`，整个输出直接变成 **`0.0`**——相对误差 `100%`（`max_abs = 71.415`、`cos_sim = 0.0`）！

因此，任何准备上线的自定义 Kernel 都必须通过一份**六类对抗测试向量清单**（而非只测规整的 `1024 × 1024` 正态随机数）：

1. **非 2 的幂与质数尾部形状**（如线上 `M=137, N=4099, K=513`，本节 CPU 练习用 `13×37 @ 37×19` 复现）：专抓漏写 `tl.load(..., mask=..., other=0.0)` 或 `tl.store(..., mask=...)` 造成的越界读写与尾部脏零；
2. **非连续与转置视图**（如 `A.transpose(0, 1)`、`strides=(1, M)`）：专抓硬编码 `i * K + k` 忽略 `stride_am`/`stride_ak` 的索引 Bug；
3. **跨量级离群值与正负相消**（`1e3` 混杂 `1e-3`、长 $K$ 归约）：专抓低精度累加器吞噬（swamping）与溢出；
4. **次正规数（subnormal）与有符号零（`±0.0`）**：专抓不恰当的 FTZ（flush-to-zero）或符号位丢失（例如 `1 / (-0.0) = -inf`）；
5. **`NaN` 与 `±Inf` 传播**：专抓误用某些忽略 `NaN` 的最大值指令（例如把 `NaN` 静默替换成 `0.0` 或有限值，掩盖训练梯度爆炸）；
6. **原地别名（in-place aliasing）与多次复跑确定性**：检查输出与输入共享底层内存时是否发生写后读踩踏，以及连续运行多次是否比特一致（非确定性原子加需显式标注；本节前 5 类已构建为 `build_adversarial_test_suite()` 矩阵用例，确定性复跑由 `test_answers.py` 专项断言）。

### 3.2 Part B 算例：冷 L2 vs 热 L2 带宽虚高与 10 配置 Autotune 剪枝

以 NVIDIA H100 SXM（`132` 个 SM、单 CTA 最大 opt-in SMEM `227 KB` = `232,448 B`［单 SM 共享内存总量 `228 KB` 中保留 `1 KB`］、单 SM 寄存器上限 `65,536`、单线程寄存器上限 `255`、L2 `50 MB`、HBM3 `3,350 GB/s`、模型化有效 L2 带宽 `10,000 GB/s`、固定开销 `2.0 us`）为例，先看工作集从 `4 MB` 扫到 `256 MB` 时，省略 L2 冲刷带来的带宽虚高（理论模型数值，来自 `code/answers.py::model_l2_flush_timing_inflation`）：

| 工作集大小 | 热 L2 命中率 | 冷 L2 耗时（`us`） | 热 L2 耗时（`us`） | 冷 L2 有效带宽（`GB/s`） | 热 L2 表观带宽（`GB/s`） | 虚高倍数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4 MB` | `100%` | `3.252` | `2.419` | `1,289.75` | `1,733.59` | `1.34×` |
| `16 MB` | `100%` | `7.008` | `3.678` | `2,393.97` | `4,561.85` | **`1.91×`** |
| `40 MB` | `100%` | `14.520` | `6.194` | `2,888.58` | `6,771.23` | **`2.34×`** |
| `56 MB` | `52%` | `19.528` | `13.467` | `3,006.91` | `4,360.27` | `1.45×` |
| `128 MB` | `0%` | `42.065` | `42.065` | `3,190.72` | `3,190.72` | `1.00×` |
| `256 MB` | `0%` | `82.130` | `82.130` | `3,268.42` | `3,268.42` | `1.00×` |

注意两个关键规律：在 `40 MB`（略低于 `50 MB` L2 容量且固定 `2 us` 开销占比已很小）处，热 L2 表观带宽虚高达到 **`2.34×`**（`6.77 TB/s`）；而一旦工作集跨过 `1.25 × L2`（`62.5 MB`）进入流式冲刷区，冷热两条曲线才重新重合。这就是为什么 Triton 的 `do_bench` 宁可多花额外时间，也要在每次计时前分配 **`256 MB`** 缓冲区执行 `cache.zero_()`（远大于当前主流 GPU 的 L2 容量）。

再看一个 `M = 128, N = 8192, K = 4096`（BF16）的 GEMM 在 H100 上对 `10` 个候选配置做 Triton 风格 `prune_configs_by`（早剪枝 + 统一波量化与实测占用率模型 `top_k = 3`）的过程（详细结果见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：

| 候选配置 | Tile (`BM×BN×BK`, `w`, `s`) | SMEM（`B`） | 实测占用率／波效率 | 预测耗时（`us`） | 剪枝裁决 |
| --- | --- | ---: | ---: | ---: | --- |
| `cfg_balanced_64x128` | `64×128×64`, `w=4, s=4` | `98,304` | `6.06%` / `48.48%`（`128` CTA） | **`64.621`** | **保留（Top 1）** |
| `cfg_low_stage_64x128` | `64×128×32`, `w=4, s=2` | `24,576` | `6.06%` / `13.85%`（`128` CTA） | **`74.815`** | **保留（Top 2）** |
| `cfg_balanced_64x64` | `64×64×64`, `w=4, s=4` | `65,536` | `12.12%` / `64.65%`（`256` CTA） | **`82.756`** | **保留（Top 3）** |
| `cfg_wide_64x256` | `64×256×64`, `w=8, s=3` | `122,880` | `6.06%` / `48.48%`（仅 `64` CTA） | `114.456` | `perf_model top_k=3` 剪除 |
| `cfg_small_32x64` | `32×64×64`, `w=4, s=3` | `36,864` | `24.24%` / `64.65%`（`512` CTA） | `131.915` | `perf_model top_k=3` 剪除 |
| `cfg_balanced_64x128_dup` | `64×128×64`, `w=4, s=4` | `98,304` | — | — | 早剪枝：`duplicate_config` |
| `cfg_oversized_m` | `256×128×64`, `w=8, s=3` | `147,456` | — | — | 早剪枝：`padding_waste=50%` |
| `cfg_reg_spill` | `128×128×64`, `regs=280` | `98,304` | — | — | 早剪枝：`register_spill_risk` |
| `cfg_sm_reg_limit` | `128×128×64`, `w=16, regs=160` | `65,536` | — | — | 早剪枝：`81,920 > 65,536` |
| `cfg_smem_overflow` | `128×256×64`, `w=8, s=6` | `294,912` | — | — | 早剪枝：`288 KB > 227 KB` |

原本要编译并实测 `10` 个配置，经过早剪枝直接干掉 `5` 个必败／重复配置，再用轻量性能模型选出 `top_k = 3` 交给 GPU 实测，把调参时间直接压低 **`70%`**，同时彻底避免了 `OutOfResources` 与寄存器溢出带来的编译耗时浪费。

### 3.3 Part C 算例：六份典型 Nsight Compute 体检报告的逐层解剖

把 NCU 面板当成“核磁共振片”，下面是真实工程中最常遇到的 **5+1 种典型画像**（数据为 H100 SXM 尺度教学算例，均可在 `code/answers.py::build_canonical_ncu_cases` 复现）：

| 案例 | SOL（`Compute / DRAM`） | Occupancy & 资源 | 主导 Warp Stall | 访存／发射特征 | 准确诊断 | 第一优先优化动作 |
| --- | --- | --- | --- | --- | --- | --- |
| **Case 1a**（健康 RMSNorm） | `18% / 84%` | `Occ 78%`, `40 regs` | `long_scoreboard 58%` | `4.0 sectors/req`（`100%` 合并），有效带宽 `2,810 GB/s`（`83.9%`） | **HBM 带宽受限**（`MEMORY_BANDWIDTH_BOUND`） | 已经逼近 HBM 极限！别再微调单算子，改做**算子融合**（如融合前驱残差加或后继量化）减 HBM 遍数 |
| **Case 1b**（跨步转置） | `14% / 80%` | `Occ 72%`, `36 regs` | `long_scoreboard 64%` | **`32.0 sectors/req`**（合并效率仅 `12.5%`！），有效带宽 **`344 GB/s`**（`10.3%`） | **非合并访存**（`UNCOALESCED_MEMORY_ACCESS`） | 重排线程映射使相邻 Lane 连续读 `128 B` 缓存行，或经 Shared Memory 分块转置后再合并写回 |
| **Case 2**（大 Tile 归约） | `32% / 28%` | **`Occ 25%`**, `128 regs`, `150` CTAs / `132` SMs（`wave_eff 56.8%`） | **`stall_barrier 42%`** | 合并 `100%`，但两波尾部浪费 `43%` SM | **延迟／占用率受限**（`LATENCY_OCCUPANCY_BOUND`） | 缩小 Tile 或用 `maxnreg` 降寄存器提 Occupancy；均衡各 Warp 工作量减 `__syncthreads()`；启用 Split-K 消除波量化尾 |
| **Case 3**（无 Swizzle 转置） | `26% / 22%` | `Occ 62.5%`, `48 regs` | **`stall_mio_throttle 45%`** | **SMEM wavefront 比 `4.0×`**，每请求 `3.0` 次 Bank Conflict | **SMEM Bank Conflict**（`SMEM_BANK_CONFLICT_BOUND`） | 加 `+1`/`+8` Padding 或 XOR Swizzle 布局消除 32-Bank 冲突；改用 `LDS.128`/`ldmatrix` 减 MIO 压力 |
| **Case 4**（Tensor Core GEMM） | **`81% / 35%`** | `Occ 50%`, `96 regs`, `wave_eff 100%` | **`math_pipe_throttle 55%`** | 合并 `100%`，有效带宽 `1,159 GB/s` | **Compute SOL 受限**（`COMPUTE_SOL_BOUND`） | 已接近 BF16 Tensor Core 顶棚！除非升级低精度指令（FP8 WGMMA）、剪枝／降算法 FLOPs，否则微调访存收益极小 |
| **Case 5**（极小 BiasAdd） | `12% / 15%` | `Occ 18%`, `16` CTAs | `long_scoreboard 35%` | **Kernel 耗时 `3.5 us` vs Host Launch `6.0 us`**（开销占 `63.2%`！） | **Host Launch 受限**（`LAUNCH_OVERHEAD_BOUND`） | 进 [CUDA Graph](../../03-compiler-runtime-and-memory/01-cuda-graph-replay/README.md) 消除逐次 CPU 提交，或把连续小算子融合进单个 Kernel |

---

## 4. 从原理走到当前代码

本节所有源码结论均在 `2026-12-02T17:23:52+08:00` 只读核验自官方仓库固定 commit（开发主干 `origin/main` 快照，非历史稳定 release 默认承诺）：

- **`pytorch/pytorch`** `origin/main`（`version.txt = 2.17.0a0`），完整 commit SHA：`66485cb7817fe710036e9d4be40ec567e62c3acb`；
- **`triton-lang/triton`** `origin/main`（`__version__ = '3.9.0'`），完整 commit SHA：`34bdf98639681467f02cc723f771cc6c7c3c37eb`。

每份逐行代码摘录、许可证与元数据均已归档至 `evidence/upstream/pytorch/` 与 `evidence/upstream/triton/`。

### 4.1 PyTorch `assert_close` 与 Triton `assert_close`：数值验收源码藏着哪些细节？

**这段源码要回答的问题**：PyTorch 官方究竟怎样定义 `assert_close`、各 dtype 的默认 `(rtol, atol)` 是多少、FP8 为什么不能直接设容差，以及为什么直接用 `triton.testing.assert_close` 容易悄悄放过 `NaN`？

先看 PyTorch [`torch/testing/_comparison.py`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/testing/_comparison.py#L93-L173)（本地归档 [evidence/upstream/pytorch/_comparison.py-dtype-tolerances.txt](evidence/upstream/pytorch/_comparison.py-dtype-tolerances.txt)）：

```python
# pytorch/pytorch @ 66485cb7817fe710036e9d4be40ec567e62c3acb
# torch/testing/_comparison.py:96-104, 160-172
_DTYPE_PRECISIONS = {
    torch.float16: (0.001, 1e-5),
    torch.bfloat16: (0.016, 1e-5),
    torch.float32: (1.3e-6, 1e-5),
    torch.float64: (1e-7, 1e-7),
    torch.complex32: (0.001, 1e-5),
    torch.complex64: (1.3e-6, 1e-5),
    torch.complex128: (1e-7, 1e-7),
}

def get_tolerances(*inputs, rtol, atol, id=()):
    if (rtol is None) ^ (atol is None):
        raise ErrorMeta(ValueError, "Both 'rtol' and 'atol' must be either specified or omitted, ...")
    elif rtol is not None and atol is not None:
        return rtol, atol
    else:
        return default_tolerances(*inputs)
```

这里有四个极其关键的工程设计：

1. **精确比较不等式**（[`_comparison.py#L1431-L1438`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/testing/_comparison.py#L1431-L1438)，归档 [evidence/upstream/pytorch/_comparison.py-assert-close-spec.txt](evidence/upstream/pytorch/_comparison.py-assert-close-spec.txt)）：
   $$
   |\text{actual} - \text{expected}| \le \texttt{atol} + \texttt{rtol} \cdot |\text{expected}|
   $$
   注意不对称性：右端乘的是 **`|expected|`**（参考值），不是 `|actual|`！因此调用顺序永远应该是 `assert_close(candidate, reference)`，不要写反。
2. **禁止只改一个容差**：`(rtol is None) ^ (atol is None)` 直接抛 `ValueError`，防止工程师写了 `atol=0.0` 以为自己在做精确相等，结果悄悄沿用了 `bf16` 默认的 `rtol=0.016`！
3. **1 字节浮点（FP8）的强制比特级守卫**（[`_comparison.py#L916-L944`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/testing/_comparison.py#L916-L944)，归档 [evidence/upstream/pytorch/_comparison.py-compare-values-and-fp8.txt](evidence/upstream/pytorch/_comparison.py-compare-values-and-fp8.txt)）：`float8_e4m3fn`/`float8_e5m2` 不在 `_DTYPE_PRECISIONS` 表中，因此 `default_tolerances` 返回 `(0.0, 0.0)`；并且 `_compare_values` 对 `actual.dtype.is_floating_point and actual.dtype.itemsize == 1` 强制走 `bitwise_comp`，**传入任何非零 `rtol`/`atol` 都会直接抛 `AssertionError`**！所以测试 FP8 Kernel 的容差验收时，必须先将两边 `.to(torch.float32)` 或 `.to(torch.float64)` 再比较。
4. **错配统计口径**（[`_comparison.py#L336-L371`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/testing/_comparison.py#L336-L371)，归档 [evidence/upstream/pytorch/_comparison.py-mismatch-msg.txt](evidence/upstream/pytorch/_comparison.py-mismatch-msg.txt)）：`make_tensor_mismatch_msg` 先报告 `Mismatched elements: X / N (p%)`，并将已匹配位置清零（`abs_diff[matches_flat] = 0`）再取最大绝对／相对误差与多维索引，直接把你带到最坏的那个越界元素坐标。

**对比警示——`triton.testing.assert_close` 的默认陷阱**：查看 Triton [`python/triton/testing.py#L438-L487`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/testing.py#L438-L487)（归档 [evidence/upstream/triton/testing.py-assert-close.txt](evidence/upstream/triton/testing.py-assert-close.txt)）：它的默认容差是硬编码的 `atol = 1e-2, rtol = 0.0`（不管输入是 FP64 还是 BF16！），而且当 `x.size > 1` 时直接调用 `np.testing.assert_allclose(..., equal_nan=True)`！如果上游错误同时污染了两条分支生成相同的 `NaN`，`triton.testing.assert_close` 会**静默通过**，而 `torch.testing.assert_close` 默认 `equal_nan=False` 会当场报警。因此在生产验收脚本中，应以 `torch.testing.assert_close` 与黄金三元组为准，仅在专门测试 `NaN` 传播用例时显式开启 `equal_nan=True`。

### 4.2 Triton `Autotuner` 与 `do_bench`：如何防污染、做剪枝并冲刷 L2？

**这段源码要回答的问题**：`@triton.autotune` 在后台究竟怎样执行防污染钩子、配置剪枝、多配置计时、缓存落盘与 L2 冲刷？为什么 `do_bench_cudagraph` 反而不冲刷 L2？

先追踪 [`python/triton/runtime/autotuner.py`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/runtime/autotuner.py#L49-L106)（本地归档 [autotuner.py-init-hooks.txt](evidence/upstream/triton/autotuner.py-init-hooks.txt)、[autotuner.py-bench-and-cache.txt](evidence/upstream/triton/autotuner.py-bench-and-cache.txt)、[autotuner.py-run-and-prune.txt](evidence/upstream/triton/autotuner.py-run-and-prune.txt)）：

1. **参数名拼写强校验（L49-L57）**：`__init__` 会逐个核对 `key`、`reset_to_zero`、`restore_value` 中的名字是否都在 `self.arg_names` 内，拼错直接抛 `ValueError`——防止因为 `key=['m']` 错写成 `key=['M']` 导致内核只调参一次、后续所有形状都复用错误配置。
2. **自动防污染 `pre_hook`／`post_hook`（L72-L97, L165-L181, L259-L260）**：
   - 每次基准迭代调用 `kernel_call()` 前，`_pre_hook` 对 `reset_to_zero` 列表执行 `kwargs[name].zero_()`，并对 `restore_value` 列表执行 `.clone()` 保存快照；
   - 每次调用结束后（即使内核抛异常），`_post_hook` 立即将 `restore_copies` 拷回原张量；
   - 整轮 `benchmark()` 结束、正式用最优配置执行前（L259-L260），还会再调一次 `self.pre_hook(full_nargs, reset_only=True)` 把累加缓冲区彻底清零！
3. **三段式配置剪枝与异常兜底（L183-L188, L299-L328）**：
   - `prune_configs()` 先跑用户自定义的 `early_config_prune(configs, self.nargs, **kwargs)`（若剪空直接抛 `AutotunerError`）；
   - 再用 `perf_model` 对剩余配置打分，按 `top_k`（支持整数或 `(0, 1]` 比例，且用 `max(1, int(len * top_k))` 保底至少留 1 个）截取最优子集；
   - `_bench()` 调用 `self.do_bench(kernel_call, quantiles=(0.5, 0.2, 0.8))`，遇到 `OutOfResources`、`CompileTimeAssertionFailure` 或 `PTXASError` 时不崩进程，而是返回 `[inf, inf, inf]` 自动淘汰；最终 `builtins.min(timings, key=timings.get)` 优先按中位数 `p50` 选冠军（平手再看 `p20`、`p80`）。
4. **`key` 自动拼入张量 `dtype` 与磁盘缓存（L190-L230, L238-L242）**：`run()` 会自动把所有具 `.dtype` 属性的入参类型字符串拼到 `key` 末尾，因此无需手动把 dtype 写进 `key`。开启 `cache_results=True`（或环境变量对应的 `knobs.autotuning.cache`）时，`check_disk_cache()` 会以 `triton_key + backend_hash + fn.cache_key + env_vars + tuning_key + configs` 的 SHA-256 为键将结果写入 `<fn>.autotune.json`（注意：含 `config.pre_hook` 的配置因无法序列化会跳过磁盘缓存）。

再看 L2 冲刷在 [`python/triton/testing.py#L288-L359`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/python/triton/testing.py#L288-L359) 与 [`third_party/nvidia/backend/driver.py#L424-L439`](https://github.com/triton-lang/triton/blob/34bdf98639681467f02cc723f771cc6c7c3c37eb/third_party/nvidia/backend/driver.py#L424-L439) 中的真实实现（本地归档 [testing.py-do-bench.txt](evidence/upstream/triton/testing.py-do-bench.txt)、[testing.py-do-bench-cudagraph.txt](evidence/upstream/triton/testing.py-do-bench-cudagraph.txt)、[driver.py-l2-cache-flush.txt](evidence/upstream/triton/driver.py-l2-cache-flush.txt)）：

```python
# triton-lang/triton @ 34bdf98639681467f02cc723f771cc6c7c3c37eb
# third_party/nvidia/backend/driver.py:428-438
def get_empty_cache_for_benchmark(self):
    import torch
    # We maintain a buffer of 256 MB that we clear
    # before each kernel call to make sure that the L2 cache
    # doesn't contain any input data before the run
    cache_size = 256 * 1024 * 1024
    return torch.empty(int(cache_size // 4), dtype=torch.int, device='cuda')

def clear_cache(self, cache):
    cache.zero_()
```

而在 `do_bench(fn, warmup=25, rep=100, ..., return_mode="mean")`（L334-L358）中：先测 5 轮估算单次耗时 `estimate_ms`，按 `warmup`（默认 `25 ms`）和 `rep`（默认 `100 ms`）反推迭代次数 `n_warmup` / `n_repeat`；计时循环里每次都在 `start_event[i].record()` **之前**调用 `runtime.driver.active.clear_cache(cache)`，把 256 MB 零填充排除在事件计时窗口之外，从而精确测出**冷 L2 设备时间**。

还要特别注意源码揭示的一个高阶区别：
- **`do_bench_cudagraph`（L171-L207）**：把 `n_repeat` 次 `fn()` 录进一张 CUDA Graph 反复 `g.replay()` 以剔除 CPU 启动开销，但它**没有做 L2 冲刷**（源码注释明确写着 `minus the L2 cache flush`），因此只适合测极短 Launch-bound 算子或本就常驻 L2 的小张量；
- **`do_bench_cudagraph_proton`（L210-L285）**：借助 Triton Proton 性能剖析器，在 CUDA Graph 内部把 `clear_cache(cache)` 放在 `with proton.scope(...): fn()` 之外，从而**同时实现零 CPU Launch 开销 + 冷 L2 精准计时**！

### 4.3 TorchInductor `CachingAutotuner`：大规模编译系统怎样进一步压缩调参成本？

**这段源码要回答的问题**：手写 `@triton.autotune` 适合单个自定义算子，那 `torch.compile` 面对一整张含几百个融合 Kernel 的计算图，如何在编译缓存、寄存器溢出剪枝与坐标下降之间做权衡？

追踪 PyTorch [`torch/_inductor/runtime/triton_heuristics.py`](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/_inductor/runtime/triton_heuristics.py#L485-L545)（本地归档 [triton_heuristics.py-cache-check.txt](evidence/upstream/pytorch/triton_heuristics.py-cache-check.txt)、[triton_heuristics.py-bench-and-spill.txt](evidence/upstream/pytorch/triton_heuristics.py-bench-and-spill.txt)、[triton_heuristics.py-autotune-to-one.txt](evidence/upstream/pytorch/triton_heuristics.py-autotune-to-one.txt)、[triton_heuristics.py-coordesc.txt](evidence/upstream/pytorch/triton_heuristics.py-coordesc.txt)、[triton_heuristics.py-fast-path.txt](evidence/upstream/pytorch/triton_heuristics.py-fast-path.txt)）：

1. **编译期磁盘缓存短路（`check_autotune_cache`, L485-L545）**：在真正运行前先按 `filename + inductor_meta + hash_configs(configs)` 查本地／远端 `AutotuneCache`，命中直接把候选列表折叠为 `[best_config]`，跳过全部冗余编译与 GPU 计时；
2. **基于 PTX 编译产物的寄存器溢出早剪枝（`CachingAutotuner.bench`, L1719-L1733）**：对于 Inductor 生成的内核（`not self.custom_kernel`），若编译期报告的寄存器溢出数 `launcher.n_spills > 16`（CUDA 默认阈值；HIP 为 `32`），直接标记 `BenchmarkFailureReason.REGISTER_SPILLING` 并返回 `inf`，根本不花 GPU 时间去跑；但对**用户自定义 Triton Kernel（`self.custom_kernel=True`）**刻意保留溢出配置参与实测，因为源码注释指出某些复杂手写 Kernel 即使少量 spill 也可能综合延迟最优；
3. **显存友好的胜者保留与快速启动路径（L2079-L2088, L2770-L2795）**：`benchmark_all_configs` 每测完一个落后配置就立刻 `_close_static_launcher` 卸载其 CUDA 模块；稳态首次启动后把唯一胜者缓存为 `self._cached_launcher`，后续调用走 Fast Path 跳过所有 Python 前导逻辑（注释标明可省约 `~2 us`）；
4. **启发式起点 + 坐标下降微调与确定性护栏（`coordinate_descent_tuning`, L2597-L2703）**：先用手工设计的启发式网格（如 `_config_helper` 里的 19 个精选 GEMM 配置，L5303-L5323）快速锁定一个强基线，开启 `coordinate_descent_tuning` 后再沿各维度（`XBLOCK`/`RBLOCK`/`num_warps` 等）做局部坐标下降搜索；同时源码在 `_should_coordesc_tune`（L2605-L2614）明确写着：**在 `deterministic_mode` 或 `strict_reduction_rblock` 下禁止对 Reduction Kernel 调优 `RBLOCK` / `num_warps`**——因为改变归约分块会改变浮点求和树顺序，进而改变数值结果！这与我们第 2.1 节的 Higham 数值分析遥相呼应。

---

## 5. 工程上怎样选择与验证

### 5.1 数值验收策略选型表

| 算子／数据类型 | 推荐参考基线 | 核心门禁指标与建议起点 | 必测对抗用例 | 常见失误 |
| --- | --- | --- | --- | --- |
| **FP32 逐元素／归约** | FP64 精确计算（输入升 FP64） | `rtol=1.3e-6, atol=1e-5`（归约按 $\gamma_K |x|^\top|y|$ 放宽），`cos_sim >= 0.999999` | 非 2 的幂尾部、非连续转置、`±0.0`、`NaN`/`Inf` | 用 `triton.testing.assert_close` 默认 `atol=1e-2` 掩盖精度退化 |
| **BF16／FP16 GEMM 与 Attention** | **黄金三元组**：`inp.to(fp64)` 真值 + PyTorch Eager 基线 | 相对基线误差预算 $\le 2\times$、`cos_sim >= 0.999`、零 `NaN`/`Inf` 失配 | `M=137, N=4099, K=513` 尾部、`K >= 512` 离群值（验证 FP32 累加） | 两份 BF16 直接跑紧容差导致 `1 ULP` 假失败；或误用 BF16 累加 |
| **FP8（E4M3／E5M2）算子** | 先 `.to(fp32)`／`.to(fp64)` 再走黄金三元组 | 显式传入上转型后容差（如 `rel_l2`、`SQNR`、`cos_sim`），禁用原生 FP8 非零容差 | 饱和边界（E4M3 `448.0` vs E5M2 `Inf`）、尺度因子 `scale` 极值 | 直接对 FP8 Tensor 调 `torch.testing.assert_close(..., rtol=1e-2)` 触发 PyTorch `AssertionError` |
| **含 `atomic_add` 的 Split-K／反向核** | 黄金三元组 + 多次复跑方差统计 | 三元组门禁 + 单独记录复跑最大抖动（非确定性波动范围） | 并发热点写冲突 + `@triton.autotune(reset_to_zero=...)` | 忘设 `reset_to_zero` 导致调参期累加污染 |

### 5.2 微基准计时与 Autotune 方案选型表

| 工具／模式 | L2 缓存状态 | 是否剔除 CPU Launch | 适用场景 | 失效条件／注意事项 |
| --- | --- | :---: | --- | --- |
| `triton.testing.do_bench` | **冷 L2**（每次 `256 MB` 清零） | 否（CUDA Event 记设备段，但极短核仍受提交队列间隙影响） | 绝大多数 HBM-bound 与通用单算子带宽／延迟验收 | 极短 `< 5 us` 算子易受流间气泡干扰；须配 `reset_to_zero` 护原子写 |
| `triton.testing.do_bench_cudagraph` | **热 L2**（无冲刷！） | **是**（整批入图复放） | 评估 CUDA Graph 内极短算子或生产确会命中 L2 的局部算子 | **严禁用它测 `< 50 MB` 张量的“HBM 带宽”**（易虚高 `2×–4×`） |
| `triton.testing.do_bench_cudagraph_proton` | **冷 L2**（Proton Scope 剔除冲刷） | **是** | 黄金精度单核微基准（兼顾冷 L2 与零 Launch 干扰） | 仅支持 NVIDIA（源码显式拒绝对 HIP 使用）；需安装 Proton |
| `@triton.autotune` + `prune_configs_by` | 取决于 `do_bench` | 可选 | 自定义 Triton Kernel 跨形状生产部署 | 必检 `key` 拼写与维度完备性；开启 `cache_results=True` 免重启重调 |
| TorchInductor `CachingAutotuner` | 平台基准器可控 | 支持 Fast Path（省 `~2 us`） | `torch.compile` 整图自动生成与大批量融合 Kernel | `deterministic_mode` 会禁用归约坐标下降 |

### 5.3 Nsight Compute 生产排障标准命令与验证口径边界

在配备 NVIDIA GPU 的机器上采集可复现的 NCU 报告时，推荐使用以下最小精准命令（避免全进程采集几千次调用拖死 profiling）：

```bash
# 只采集指定核函数、跳过热身前 5 次调用、采 1 次全量指标，并显式确保冷缓存重放
ncu --set full \
    --cache-control all \
    --kernel-name regex:"my_custom_kernel" \
    --launch-skip 5 --launch-count 1 \
    -o my_kernel_report \
    python3 bench_my_kernel.py

# 快速导出关键 SOL / Occupancy / Warp Stall / Memory 指标表到终端
ncu --import my_kernel_report.ncu-rep \
    --metrics \
    sm__throughput.avg.pct_of_peak_sustained_elapsed,\
    gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
    gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
    sm__warps_active.avg.pct_of_peak_sustained_active,\
    smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
    smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,\
    smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,\
    smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
```

**证据口径边界声明**：本节中所有 NCU 案例参数（Case 1a–Case 5）、H100 Autotune 延迟预测和 L2 冲刷虚高表均为**解析／教学模型及纯 Python CPU 可复现实验**（完整数据见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)），用于建立决策树与数量级直觉；在真实 GPU 上线前，必须使用上述 `ncu` 命令在目标卡型、真实 shape、冷 L2 与锁定频率下完成实测核验。

---

## 6. 代码练习

本节提供两道纯 Python 标准库即可在普通 CPU 上运行的工程练习，无需 GPU 即可掌握核心数值分析、Autotune 剪枝与 NCU 诊断逻辑。起始脚手架位于 [code/exercises.py](code/exercises.py)（与参考实现 [code/answers.py](code/answers.py) 保持 100% 数据类与签名一致），单元测试位于 [code/test_answers.py](code/test_answers.py)。

### 练习一：搭建数值等价验收引擎与缺陷核检测套件

**目标**：实现自定义 Kernel 上线前的数值等价验收核心模块，用数学界与黄金三元组替代“拍脑袋 `allclose`”。

**待实现函数（见 [code/exercises.py](code/exercises.py)）**：
1. `quantize_to_dtype(value, dtype)`：按最近偶数舍入（RNE）实现 `FP64`、`FP32`、`FP16`、`BF16`（FP32 阶段舍入，与 PyTorch `c10::BFloat16` 一致）、`FP8_E4M3`（`448.0` 饱和）、`FP8_E5M2`（`57344.0` 上溢为 `±Inf`）量化，保留 `-0.0` 与 `NaN`。
2. `compute_reduction_error_bound(dtype, reduction_len, abs_inner_product)`：实现 Higham (2002) $\gamma_K = \frac{Ku}{1-Ku}$ 与随机 RMS 标度 $\sqrt{K}u$；当 $Ku \ge 1$ 时标记 `bound_diverged=True` 且 `gamma_k=None`。
3. `verify_kernel_numerics(candidate, reference_fp64, baseline, dtype, options=None)`：接收配置数据类 `VerificationOptions`，严格复刻 PyTorch `|a - b| <= atol + rtol * |b|`、`_DTYPE_PRECISIONS` 默认表、只传单个 `rtol`/`atol` 抛 `ValueError` 的护栏、`equal_nan` 与 `check_signed_zero`，使用防上溢／下溢缩放范数计算 `rel_l2_error` 与 `cosine_similarity`，并输出 `max_abs_error`、`max_rel_error`、`max_ulp_distance` 与黄金三元组门禁结论。
4. `build_adversarial_test_suite(seed=42)`：构造确定性的 5 类对抗矩阵乘用例（非 2 的幂尾部、非连续转置、$K=512$ 跨量级离群值、次正规数与有符号零、`NaN`/`Inf` 传播）。

**验收条件**：
- 正确实现的 2-way Split-K（FP32 累加）Kernel 必须通过全部 5 类对抗用例；
- 4 个刻意植入经典 Bug 的核函数（缺失尾部掩码、忽略转置 stride、BF16 累加吞噬、吞掉 `NaN`）必须分别被对应对抗用例精准拦截；
- 在 BF16 中点 `1.00390625` 示例上，复现“朴素紧容差互比假失败、黄金三元组稳健放行”；
- 对非法输入（空序列、长度不等、`bool` 充当 `int`、`NaN` 参数等）在 `python3 -O` 下仍抛明确异常。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

**关键解题推导**：
1. **FP64 黄金参考的正确构造**：在 `_matmul_cpu_impl(..., "reference_fp64")` 中，必须先将输入矩阵按目标 `dtype` 量化再在 FP64 中做乘加（等价于 `A_bf16.to(torch.float64) @ B_bf16.to(torch.float64)`）。如果直接拿未量化的 FP64 原矩阵做参考，会把输入量化误差混入 Kernel 误差，甚至使接近 `0` 的内积跨零变号、产生数万 ULP 的假噪声。
2. **BF16 硬件级 RNE 量化**：先把浮点数按 IEEE-754 单精度打包为 32 位无符号整数 `bits`，取第 16 位作偶舍入判定 `lsb = (bits >> 16) & 1`，加上偏置 `0x7FFF + lsb` 后清低 16 位 `& 0xFFFF0000` 再解包，与硬件 BF16 舍入完全一致。
3. **三元组门禁如何同时防漏报与防误报**：同时检查 `nan_mismatch_count == 0`、`inf_mismatch_count == 0`、绝对与相对 L2 误差不超过基线误差的 `margin_factor` 倍加容差底噪，以及 `cosine_similarity >= 0.999`。

**运行命令**（在本节目录执行）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu-check
```

**CPU 实测核心结果**（原始记录见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt)）：

| 测试用例 | 核函数 | 三元组门禁 | 相对 FP64 `max_abs` | `rel_l2` | `cos_sim` | `NaN` 失配 | 拦截原因摘要 |
| --- | --- | :---: | ---: | ---: | ---: | ---: | --- |
| 全部 5 类对抗用例 | `clean_splitk_fp32_acc` | **PASS**（5/5） | `0.0`–`0.0847` | `<= 0.0018` | `>= 0.999998` | `0` | 全部在 BF16 `0 ULP` 舍入地板内 |
| `non_power_of_2_tail` | `buggy_missing_tail_mask` | **FAIL** | `11.5614` | `0.6980` | `0.7161` | `0` | 尾部行／列未写回全为 `0`，远超预算 `0.0615` |
| `transposed_non_contiguous` | `buggy_ignore_stride` | **FAIL** | `21.8646` | `1.3585` | `0.0762` | `0` | 忽略转置 stride `(1, 8)` 读错元素 |
| `dynamic_range_outliers_k512` | `buggy_bf16_accum` | **FAIL** | `71.4153` | `1.0000` | `0.0000` | `0` | `+1024` 处 BF16 步长 `8.0` 吞噬 510 项小乘积 |
| `nan_inf_propagation` | `buggy_nan_swallowing` | **FAIL** | `0.0` | `0.0` | `1.0000` | **`4`** | 有限项全对，但吞掉了 4 个 `NaN` |
| `naive_tight_tol_false_fail_demo` | `clean_splitk_midpoint_round_up` | **PASS**（朴素互比 **FAIL**） | `0.003906` | `0.000424` | `1.0000` | `0` | 朴素互比见 `1 ULP` 假失败；三元组验证与基线误差同为 `0.5 ULP` |
| `signed_zero_sign_loss_demo` | `buggy_neg_zero_flushed_to_pos_zero` | **FAIL**（`check_signed_zero=True`） | `0.0` | `0.0` | `1.0000` | `0` | `+0.0` vs `-0.0` 触发 `signed_zero_mismatch_count=1` |

**边界条件与常见错误**：
- 若仅检查 `max_abs_error` 与 `cos_sim` 而不单独统计 `nan_mismatch_count`，`buggy_nan_swallowing` 在有限元素上得分为 `max_abs = 0.0, cos_sim = 1.0`，会逃过检查！
- 对 `FP8_E4M3`／`FP8_E5M2` 默认 `(rtol, atol) = (0.0, 0.0)`，与 PyTorch `_comparison.py` 比特级比较一致；若需容差比较必须显式传入 `rtol` 和 `atol`（或先升维）。

</details>

### 练习二：实现 Nsight Compute 瓶颈诊断引擎、Autotune 早剪枝与 L2 冲刷模型

**目标**：把第 3 节的 NCU 外科手术决策树、Triton／Inductor 风格配置剪枝器与冷热 L2 带宽模型实现为可自动化执行的诊断工具。

**待实现函数（见 [code/exercises.py](code/exercises.py)）**：
1. `diagnose_ncu_profile(profile)`：校验全部 NCU 指标范围（耗时 `> 0`、百分比 `[0, 100]`、各 Stall 之和 `<= 100.5%` 等），计算 `effective_algo_bw_gbps`、`coalescing_efficiency`、`waves_per_sm`、`wave_quantization_efficiency`、`launch_overhead_fraction` 与 `dominant_stall`，按决策树归类到 6 个 `BottleneckRegime` 枚举之一，并输出量化证据链与按优先级排序的优化动作。
2. `prune_and_rank_autotune_configs(configs, shape, hw, top_k=4)`：接收 `GemmShape(m, n, k)` 与 `HardwareSpec`，强制检查 CUDA 单 CTA 上限 `MAX_WARPS_PER_BLOCK = 32`，计算多级流水 SMEM 占用、理论与实测 Occupancy（`achieved_blocks = min(active_blocks, grid_blocks / num_sms)`）及与 NCU 统一的 `wave_efficiency`，早剪枝去重（`duplicate_config`）、超 SMEM 上限、超单线程寄存器溢出、超单 SM 寄存器上限以及小形状超大 Tile 尾部浪费（且绝不剪掉唯一可行配置），最后按索引截取 `top_k` 个配置。
3. `model_l2_flush_timing_inflation(working_set_bytes, hw, kernel_fixed_overhead_us=2.0)`：对比冷 L2 与热 L2 的延迟、有效／表观带宽及虚高倍数。

**验收条件**：
- 准确分类 `build_canonical_ncu_cases()` 中的全部 6 个典型画像（`Case 1a`、`Case 1b`、`Case 2`、`Case 3`、`Case 4`、`Case 5`），其中 `Case 1b` 的 `coalescing_efficiency == 0.125`、`Case 2` 的 `wave_quantization_efficiency == 150 / 264`；
- 在 H100 SXM、`M=128, N=8192, K=4096`、`top_k=3` 下，10 个候选中精准淘汰 5 个非法／重复配置，且胜出 3 个配置按预测耗时严格升序排列；
- 在 H100 `50 MB` L2 下，`16 MB` 与 `40 MB` 张量表现出显著带宽虚高（`> 1.8×`），而 `128 MB` 张量回归 `1.00×`。

<details>
<summary>详解与参考答案</summary>

完整参考实现见 [code/answers.py](code/answers.py)，测试验证见 [code/test_answers.py](code/test_answers.py)，完整 JSON 导出见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)。

**关键推导与常见坑**：
1. **决策树顺序为什么不能乱**：必须把 **Launch 开销检查**放在最前（极小 Kernel 的 `duration = 3.5 us`，SM 计数器采样噪点极大，看 SOL 没有意义）；在看 DRAM SOL 前先拦截 **Uncoalesced Memory Access**（`coalescing_efficiency < 0.50`），否则 `Case 1b` 的 `DRAM = 80%` 会被误判为健康的 `MEMORY_BANDWIDTH_BOUND`！
2. **统一波量化与实测占用率模型（避免跨 `num_sms` 边界阶跃与双计占用率）**：在 `diagnose_ncu_profile` 与 `prune_and_rank_autotune_configs` 中统一使用 `wave_eff = G / (ceil(G / (S * A)) * S * A)`；同时将实测占用率封顶在 `achieved_blocks = min(A, G / S)`，这样 `128` 个 CTA 跑在 `132` 块 SM 上时不会给轻量配置凭空发放 `7` Block 占用率，且 `G = 132 -> 133` 平滑过渡无非物理断崖，同时在 `G > S * A` 时准确刻画第二波量化损失。
3. **冷热 L2 模型在极小工作集（`4 MB`）下虚高反而变小的原因**：`4 MB` 下固定开销 `2.0 us` 在总时长里占比高（冷 `3.252 us` vs 热 `2.419 us`），稀释了带宽差异（`1.34×`）；到 `40 MB` 时数据传输主导耗时，虚高倍数扩大至 **`2.34×`**；超过 `1.25 × L2` 后流式访问把缓存完全挤出，回到 `1.00×`。

**验证结果与硬件边界**：本机 `Python 3.12.16`（macOS arm64）纯标准库运行 `15` 项单元测试（常规与 `-O` 优化模式）全部通过，`ruff check`、`ruff check --select S`、`ruff check --select C90,PLR`、`ruff format --check` 与 `mypy --strict` 均零警告零错误（原始日志见 [evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)）。上述延迟与带宽模型属于解析估算，真实 GPU 上的实际延迟受指令调度、L2 组相联冲突及 Tensor Core 频率波动影响，最终选型仍须在目标 GPU 上用 `do_bench` / `ncu` 实测确认。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 为什么自定义 BF16 GEMM 算子不能直接拿 `allclose(atol=1e-5)` 验收，而要看 Higham 误差界与黄金三元组？ | 浮点舍入上界由 Higham 公式 $|\hat{s}-x^\top y| \le \gamma_K |x|^\top|y|$（$\gamma_K = \frac{Ku}{1-Ku}$）决定，与归约长度 $K$、累加精度 $u$ 和输入幅值相关。BF16 累加在 $K \ge 256$ 时 $Ku \ge 1$ 直接发散（swamping）；而不同归约树（如 Split-K）在半格中点可使两个正确 BF16 实现差 1 ULP 触发假失败。黄金三元组把同份低精度输入升维 FP64 求真值，将候选误差与 PyTorch 基线误差对照，同时防误报与漏报。 |
| **实现分析** | Triton 的 `do_bench` 和 `do_bench_cudagraph` 底层计时有何差异？`@triton.autotune` 里忘写 `reset_to_zero` 会发生什么？ | 核验 Triton `34bdf98`：`do_bench` 每次计时前通过 NVIDIA 驱动分配的 `256 MB` 缓冲执行 `cache.zero_()` 冲刷 L2，测得冷 L2 延迟；`do_bench_cudagraph` 把多次调用录进 CUDA Graph 剔除 CPU 启动开销，但**不冲刷 L2**（若需两者兼得须用 `do_bench_cudagraph_proton`）。`Autotuner._bench` 反复跑多组配置，`reset_to_zero` 在每次调用前及选完冠军正式运行前清零缓冲；若原子加内核漏设该参数，多轮调参的累加残留会直接污染最终输出。 |
| **方案选择** | 手写 Triton Kernel 调参空间很大（几十上百组配置），线上服务冷启动不能等几分钟调参，工程上怎么处理？ | 四层组合拳：（1）用 `prune_configs_by`（`early_config_prune` 淘汰超 SMEM／寄存器／大 Padding 浪费配置 + `perf_model` 截 `top_k`）把搜索空间压低 `70%+`；（2）收敛 `key`（如按桶化后的 `M_bucket` 而非精确每步 `M` 触发调参）；（3）开启 `cache_results=True` 并在 CI／预热阶段离线生成并分发 `.autotune.json` 缓存；（4）静态图场景结合 TorchInductor `CachingAutotuner` 的持久化缓存与启发式默认配置兜底。 |
| **排障验证** | Nsight Compute 看到一个自定义 Kernel `DRAM Throughput = 82%`、`stall_long_scoreboard = 62%`，但端到端吞吐只有理想值的 `1/7`，你按什么顺序查？ | 先算**有效算法带宽**（算法最小读写字节 ÷ 耗时），发现与 `82%` DRAM SOL 严重背离后，直奔 Memory Workload 查 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests`：若接近 `32 sectors/req`（理想 `4`），说明发生了非合并跨步访存，硬件搬了 `8×` 废数据；再核查是否漏做了寄存器溢出（Local Memory 读写同样走 L1/L2/DRAM 并触发 `long_scoreboard`）或多次不必要的 HBM 中间落盘。定位到 SASS 源码行后，用连续向量化读或 SMEM 中转修复并重新用冷 L2 `do_bench` 与 `ncu` 复验。 |

---

## 8. 适用范围与延伸

- **教学简化与未验证边界**：本节 CPU 练习用确定性纯 Python 标准库模型验证了 Higham 误差界、黄金三元组、NCU 六类瓶颈决策树、Autotune 剪枝与冷热 L2 放大效应；未在物理 NVIDIA H100/A100 GPU 上运行端到端 `ncu` 采集或真实 `triton.autotune` CUDA 编译，正文已将源码核验、理论推导、CPU 实验与真实 GPU 采集命令明确区分。
- **常见延伸误区**：
  1. 误把 `stall_not_selected` 当作严重性能瓶颈（它实际表示 SM 上有多个就绪 Warp 可供切换，通常是高隐藏延迟的健康表现）；
  2. 误以为 `torch.testing.assert_close` 能直接对 FP8 Tensor 传入 `rtol=1e-2`（PyTorch 对 1 字节浮点强制走 `(0.0, 0.0)` 比特比对，必须先升维）；
  3. 忽略 `deterministic_mode` 下改变归约分块对训练可复现性的影响（TorchInductor 已显式在确定性模式下禁用 Reduction 坐标下降）。
- **本章收官与跨章衔接**：至此，第 11 章《自定义 Kernel、Triton 与底层性能调优》已完成从编程模型（11.01）、访存分块（11.02）、软件流水线与 TMA／Warp 分工（11.03）到数值验收、Autotune 与 NCU 外科手术排障（11.04）的完整闭环。向上可衔接 [第 3 章：编译、运行时与显存管理](../../03-compiler-runtime-and-memory/README.md)（CUDA Graph 与 `torch.compile`）和 [第 2 章：GPU 执行模型与核心算子](../../02-gpu-and-kernels/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
