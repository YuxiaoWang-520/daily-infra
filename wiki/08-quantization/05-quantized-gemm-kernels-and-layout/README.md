---
title: "为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "08-quantization"
section: "05"
article_id: "08.05"
topics: [quantization, gemm, marlin, cutlass, machete, dequantization, bit-packing, layout]
prerequisites: ["02.04", "02.05", "02.06", "08.03", "08.04"]
source_checked_at: "2026-12-02T15:23:12+08:00，固定 vLLM main (16463f0f386fe6260fb6c0c037f28f687c8a122b) 与 MARLIN/Kim/AWQ 原论文"
---

# 为什么朴素的“先反量化再矩阵乘”反而更慢，量化 GEMM 的打包布局与融合算子如何设计？

<!-- textbook-nav -->
> 所属章节：[第 8 章：模型量化原理、算法与工程落地](../README.md) ｜ 本节编号：`08.05` ｜ 发布日期：`2026-12-02`
> 上一节：[FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md) ｜ 下一节：[KV Cache 量化与推理落地](../06-kv-cache-quantization-and-serving/README.md) ｜ [全书总目录](../../index.md)

> 在小 batch Decode 场景下，W4A16 量化的加速来源是**减少 HBM 权重搬运量**；如果拆成“先反量化写出 FP16 权重、再调 cuBLAS GEMM”，会把 HBM 总流量从 `32.02 MiB` 推高到 `72.27 MiB`（比 FP16 基线慢 `2.26×`）。真正的提速依赖**算子融合把反量化留在寄存器内**，并靠**离线权重重排（对齐 Tensor Core MMA 片段）**与**位级 IEEE-754 尾数注入（`lop3` + `0x6400`）**压低解包指令开销；但当 batch size $M$ 增大进入算力受限区后，W4A16 仍会被 FP8 W8A8 乃至原生 FP16 反超。读完本节后，你能逐 bit 复现 Marlin／AWQ 的快速反量化，并定量判定线上线性层的最优精度拐点 $M^*$。

## 1. 从一个真实场景开始

假设你在部署一个 7B–70B 级大模型的单请求 Decode 服务，正在压测其中一层典型的线性投影 $Y = X W$：输入激活 $X$ 形状为 `[M, K] = [1, 4096]`（FP16），权重 $W$ 形状为 `[K, N] = [4096, 4096]`。按照 [08.03 W4A16 仅权重量化：GPTQ 与 AWQ](../03-weight-only-quantization-gptq-awq/README.md) 的思路，你已经把权重压缩成 INT4（每 `group_size = 128` 共享一个 FP16 `scale`），权重显存占用从 `32.00 MiB` 降到了 `8.25 MiB`，几乎压缩了 4 倍。

为了快速上线，你写出最直观的两行代码：

```python
w_fp16 = dequantize_int4_to_fp16(w_int4, scales)  # Kernel 1：解包并反量化
y = torch.matmul(x_fp16, w_fp16)                  # Kernel 2：调用 cuBLAS FP16 GEMM
```

一测端到端延迟，结果却令人意外：**这套 INT4 实现不但没有提速，反而比未量化的原版 FP16 矩阵乘慢了一倍以上！**

这就引出了本节唯一的主问题：**为什么朴素的“先反量化再矩阵乘”会比原生 FP16 更慢？现代量化 GEMM（如 AWQ、Marlin、Machete）怎样通过内存布局重排、位级反量化和片上流水线融合把理论带宽收益真正兑现，又会在多大的 batch 下失去优势？**

## 2. 先补齐必要基础：建一笔 HBM 字节账本

本节直接承接前置小节 [02.04 GEMM 分块与片上数据复用](../../02-gpu-and-kernels/04-gemm-tiling/README.md)、[02.05 Tensor Core 的适用条件与指令路径](../../02-gpu-and-kernels/05-tensor-core-conditions/README.md)、[02.06 算子融合的收益与资源压力边界](../../02-gpu-and-kernels/06-kernel-fusion/README.md)、[08.03 W4A16 仅权重量化](../03-weight-only-quantization-gptq-awq/README.md) 与 [08.04 FP8 量化与缩放策略](../04-fp8-quantization-and-scaling/README.md)。先别急着看 CUDA 源码，我们用小学生都能验算的字节账本，先把 `M = 1, K = 4096, N = 4096` 这一层在 HBM（GPU 全局高带宽显存）上搬运的数据量算清楚。

### 2.1 三条路径的精确 HBM 字节账本

矩阵 $W \in \mathbb{R}^{4096 \times 4096}$ 共有 $4096 \times 4096 = 16{,}777{,}216$ 个元素。以二进制单位 `1 MiB = 1,048,576 B`、`1 KiB = 1,024 B` 计账：

- **输入激活 $X$（`[1, 4096]`，FP16）**：$4096 \times 2\text{ B} = 8{,}192\text{ B} = 8\text{ KiB} \approx 0.0078\text{ MiB}$。
- **输出激活 $Y$（`[1, 4096]`，FP16）**：同样为 $8\text{ KiB} \approx 0.0078\text{ MiB}$。
- **FP16 权重 $W_{\text{fp16}}$**：$16{,}777{,}216 \times 2\text{ B} = 33{,}554{,}432\text{ B} = 32.00\text{ MiB}$。
- **INT4 打包权重 $W_{\text{int4}}$**：每元素 4 bit（`0.5 B`），共 $8{,}388{,}608\text{ B} = 8.00\text{ MiB}$。
- **分组缩放因子 `scales`（对称量化 `group_size = 128`，FP16）**：沿 $K$ 维共有 $4096 / 128 = 32$ 组，每组 $4096$ 列各 1 个 FP16，共 $32 \times 4096 \times 2\text{ B} = 262{,}144\text{ B} = 0.25\text{ MiB}$（摊到每个权重上恰好是 $16 / 128 = 0.125\text{ bit}$）。若改用更细的 `group_size = 32`（或 `group_size = 64` 且带 FP16 零点），元数据升至 `1.00 MiB`，量化权重与元数据合计 `9.00 MiB`。

现在对比三条执行路径在 `M = 1` 时的 HBM 总读写字节数（同时列出 `G = 128` 对称与 `G = 32` 两种粒度）：

| 执行路径 | HBM 读取内容 | HBM 写入内容 | 总 HBM 流量（`G = 128` 对称） | 总 HBM 流量（`G = 32` 对称） | 相对 FP16 基线的流量倍数（`G = 128`） |
| --- | --- | --- | --- | --- | --- |
| **FP16 基线 GEMM** | $W_{\text{fp16}}$（`32.00 MiB`）+ $X$（`8 KiB`） | $Y$（`8 KiB`） | **`32.02 MiB`**（`33,570,816 B`） | `32.02 MiB` | `1.00×` |
| **朴素两步“先反量化再 GEMM”** | Kernel 1 读 $W_{\text{int4}}$ + `scales`（`8.25 MiB`）；Kernel 2 **重读 $W_{\text{deq}}$（`32.00 MiB`）** + $X$（`8 KiB`） | Kernel 1 **写出完整 $W_{\text{deq}}$（`32.00 MiB`）**；Kernel 2 写 $Y$（`8 KiB`） | **`72.27 MiB`**（`75,776,000 B`） | **`73.02 MiB`** | **`2.26×`（多搬两倍多！）** |
| **融合寄存器反量化 W4A16** | $W_{\text{int4}}$ + `scales`（`8.25 MiB`）+ $X$（`8 KiB`） | 仅写 $Y$（`8 KiB`），中间 FP16 权重只活在片上寄存器 | **`8.27 MiB`**（`8,667,136 B`） | **`9.02 MiB`** | **`0.258×`（理论压缩 `3.87×`）** |

这就是第一层答案，也是最致命的陷阱：**在 `M = 1` 的内存受限区，GPU 几乎所有时间都花在等 HBM 搬数据上。** 朴素两步路径为了把反量化后的 $W_{\text{deq}}$ 交给第二个独立 kernel（cuBLAS），必须先把 `32.00 MiB` 的 FP16 中间矩阵写回 HBM，再由 GEMM kernel 从 HBM 完整读回来——凭空多出了 `64.00 MiB` 的 HBM 往返流量，总流量达到 `72.27 MiB`（`G = 32` 时达 `73.02 MiB`），还不算额外的 kernel 启动开销与显存峰值膨胀！

> **常见误解澄清 1：Python 写成一行 `torch.matmul(x, dequant(w, s))` 就等于融合了吗？**
> 回顾 [02.06 算子融合的收益与资源压力边界](../../02-gpu-and-kernels/06-kernel-fusion/README.md)：Python 表达式是否写在一行，**不决定 GPU 上启动几个 kernel**。在 Eager 模式下，`dequant(w, s)` 仍会分配临时显存并写出完整 `32.00 MiB` 张量到 HBM；只有当单个融合 GEMM kernel 把 `W_int4` 读进片上共享内存（SMEM）与寄存器，在喂给 Tensor Core `mma` 指令的前一刻完成反量化且永不落回 HBM 时，那 `64.00 MiB` 才能真正消失。

同时请注意 `G = 128` 融合路径的流量比：$32.015625 / 8.265625 \approx 3.873\times$（仅看权重与元数据则是 $16\text{ bit} / 4.125\text{ bit} \approx 3.879\times$）。这正是 MARLIN 论文（`arXiv:2408.11743`）所称 **接近理论最优的 `~3.87×` 加速上限** 的精确数字来源。

### 2.2 为什么单靠融合还不够：顺序位打包的两重灾难

既然把反量化塞进 GEMM kernel 就能把 HBM 搬运压到 `8.27 MiB`，是不是把每 8 个相邻 INT4 权重按顺序塞进一个 32-bit 整型 `uint32`（低 4 位放 `w0`，次低 4 位放 `w1`，……，高 4 位放 `w7`），再在 kernel 里逐个右移、掩码、强转成 FP16 就完事了？

并不是。顺序打包在 GPU Tensor Core 上会撞上两堵墙：

1. **解包指令墙（ALU / `cvt` 吞吐瓶颈）**：Tensor Core 没有“FP16 激活 × INT4 权重”的原生混合精度指令（详见 [02.05 Tensor Core 的适用条件与指令路径](../../02-gpu-and-kernels/05-tensor-core-conditions/README.md)），权重必须先转成 FP16／BF16 放进寄存器片段再执行 `mma`。如果对 1 个 `uint32` 里的 8 个 4-bit 权重逐个做“右移 → 与 `0xF` 按位与 → 整型转浮点 `cvt.rn.f16.u32` → 打包成 `half2`”，每个权重需要 3–4 条标量 ALU 与类型转换指令；一旦 batch 稍微增大，解包指令发射速度就会拖慢 Tensor Core，让融合算子早早变成“反量化受限”。
2. **线程-片段所有权错位（MMA Fragment Mismatch）**：在 NVIDIA Ampere 及之后架构的 warp 级矩阵指令 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 中（见 PTX ISA 规范与 [02.05](../../02-gpu-and-kernels/05-tensor-core-conditions/README.md)），32 个线程（lane `0..31`）并不按行连续切分 B 矩阵（`16 × 8`），而是按固定交错规则瓜分：
   - 定义组号 $\text{groupID} = \lfloor \text{lane} / 4 \rfloor \in \{0,\dots,7\}$，组内编号 $\text{tid} = \text{lane} \bmod 4 \in \{0,1,2,3\}$。
   - 该线程负责 Matrix B 的第 $\text{col} = \text{groupID}$ 列，且只持有 2 个 32-bit 寄存器（4 个 FP16），对应 $K$ 维的 4 个非连续行号：
     $$\text{row} \in \{2\cdot\text{tid},\; 2\cdot\text{tid}+1,\; 2\cdot\text{tid}+8,\; 2\cdot\text{tid}+9\}$$
   - 例如 `lane 0`（`groupID = 0, tid = 0`）需要的 4 个 B 权重是第 `0` 列的第 `0, 1, 8, 9` 行，而不是第 `0` 行的第 `0..7` 列！如果权重按普通行主序顺序打包，线程要么做大量零散的 32-bit 非合并加载、要么在共享内存里撞 bank 冲突并用大量 warp shuffle 重新拼装片段，白白浪费宝贵的加载带宽与片上周期。

为了同时跨过这两堵墙，现代 W4A16 融合算子引入了两项核心工程设计：**离线权重重排与交织打包**，以及 **IEEE-754 位级快速反量化**。

## 3. 用具体例子与图解走一遍

先看全局数据流对比图，确认每一笔数据在 HBM、共享内存（SMEM）、寄存器和 Tensor Core 之间的去向（图源见 [figures/fused-dequant-gemm.mmd](figures/fused-dequant-gemm.mmd)）：

```mermaid
flowchart TD
    subgraph S1["路径 A：朴素先反量化再 GEMM（4096×4096，M=1，G=128 对称；总 HBM 72.27 MiB）"]
        A1["HBM：读 INT4 权重 8.00 MiB 与 FP16 scale 0.25 MiB"] --> A2["Kernel 1：逐元素解包与缩放"]
        A2 --> A3["HBM：写回完整 FP16 中间权重 32.00 MiB"]
        A3 --> A4["HBM：重读 FP16 权重 32.00 MiB 与输入 X 8 KiB"]
        A4 --> A5["Kernel 2：cuBLAS FP16 GEMM 并写回输出 Y 8 KiB"]
    end

    subgraph S2["路径 B：离线重排 + 融合寄存器反量化 GEMM（如 Marlin；总 HBM 8.27 MiB）"]
        B0["离线加载期一次性重排：16×64 瓦片 + 交织序 0,2,4,6,1,3,5,7"] --> B1["HBM：cp.async 128-bit 异步读 8.25 MiB 与输入 X 8 KiB"]
        B1 --> B2["SMEM：4 级软件流水线双缓冲（权重仍为 4-bit 压缩态）"]
        B2 --> B3["寄存器：1 次右移 + lop3 注入 0x6400 + sub/fma 转 FP16 half2"]
        B3 --> B4["Tensor Core：mma.sync.aligned.m16n8k16 内层沿 M 复用权重"]
        B4 --> B5["FP32 累加器归约并写回输出 Y 8 KiB（无中间 FP16 权重落盘）"]
    end
```

下面用两个可以手工逐 bit 验算的小例子，彻底拆开路径 B 的关键黑盒 `B0`（交织打包）与 `B3`（位级反量化）。

### 3.1 具体例子 1：为什么交织序 `[0, 2, 4, 6, 1, 3, 5, 7]` 只需 1 次右移？

假设某线程需要把 8 个逻辑 4-bit 无符号权重 $w = [0, 1, 2, 3, 4, 5, 6, 7]$ 打包进 1 个 `uint32`，并在运行期解成 4 对相邻的 `half2` 向量寄存器：$(w_0, w_1)$、$(w_2, w_3)$、$(w_4, w_5)$、$(w_6, w_7)$（其中每对 `half2` 占 32 bit：低 16 bit 存偶数号元素，高 16 bit 存奇数号元素）。

- **顺序打包（`[0, 1, 2, 3, 4, 5, 6, 7]`）**：结果是 `0x76543210`。此时 `w0` 在 bit `3:0`，`w1` 在 bit `7:4`——两者只隔了 4 bit，根本无法直接落进 `half2` 的低 16 位与高 16 位（相距 16 bit），每次拼装 `half2` 都得分别移位再拼接。
- **交织打包（`[0, 2, 4, 6, 1, 3, 5, 7]`）**：把偶数下标放到低 16 位、奇数下标放到高 16 位，结果是 `0x75316420`：

```text
位区间（bit） : 31:28 | 27:24 | 23:20 | 19:16 || 15:12 | 11:8  |  7:4  |  3:0
交织序对应权重 :  w7   |  w5   |  w3   |  w1   ||  w6   |  w4   |  w2   |  w0
示例具体数值   :   7   |   5   |   3   |   1   ||   6   |   4   |   2   |   0
十六进制字     :  0x7     0x5     0x3     0x1  ||  0x6     0x4     0x2     0x0   => 0x75316420
```

看这个排布带来的奇迹：
- `w0`（bit `3:0`）与 `w1`（bit `19:16`）**天然相距 16 bit**！只需一次按位与 `0x000F000F`，低 16 位就是 `w0`，高 16 位就是 `w1`！
- `w2`（bit `7:4`）与 `w3`（bit `23:20`）**也天然相距 16 bit**！用掩码 `0x00F000F0` 一捞就是 `w2 << 4` 与 `w3 << 4`！
- 对整个 32-bit 字**只做 1 次右移 8 位**（`top = i4s >> 8 = 0x00753164`），剩下的 `w4, w5` 就立刻落到了 bit `3:0` 与 `19:16`，`w6, w7` 立刻落到了 bit `7:4` 与 `23:20`！

### 3.2 具体例子 2：零 `cvt` 指令的 IEEE-754 FP16 尾数注入技巧

把 `w0, w1` 抠到低／高 16 位之后，它们还是整型 bit，怎么不用昂贵的整型转浮点指令（`cvt`），直接变成合法的 IEEE-754 FP16？核心在于一个十六进制魔数：**`0x6400`**（源自 Kim et al., 2022 `arXiv:2211.10017` 与 NVIDIA FasterTransformer）。

回顾 IEEE-754 binary16（FP16）的 16 位结构（见 [01.03 浮点格式](../../01-tensor-and-numerics/03-floating-point-formats/README.md)）：`1 位符号 S + 5 位指数 E（偏置 15）+ 10 位尾数 M`。把 `0x6400` 展开为二进制：

```text
0x6400 = 0  | 11001 | 0000000000
         S=0  E=25    M=0
数值   = (+1) × 2^(25 - 15) × (1 + 0 / 1024) = 2^10 = 1024.0
```

在指数为 $2^{10}$ 的这一档浮点区间 `[1024, 2048)` 内，10 位尾数最低位（bit `0`）对应的步长（1 ULP）恰好等于：
$$2^{10} \times 2^{-10} = 1.0$$

这意味着：**只要把任意无符号整数 $q \in \{0, 1, \dots, 15\}$ 直接按位或（OR）进 `0x6400` 的低 4 位，得到的 16 位比特串就是精确无舍入的 FP16 浮点数 $1024.0 + q$！** 拿 `q = 5`（二进制 `0101`）亲手走一遍：

1. **注入尾数**：`0x6400 | 0x0005 = 0x6405` → 二进制 `0 | 11001 | 0000000101` → FP16 数值 $= 2^{10} \times (1 + 5 / 1024) = 1024.0 + 5.0 = 1029.0$。
2. **FP16 减法还原**：
   - 无符号量化（`0..15`）：减去 `1024.0`（`0x6400`）→ $1029.0 - 1024.0 = 5.0$。
   - 对称有符号量化 `kU4B8`（映射到 `-8..+7`，需减零点 `8`）：**把减 8 直接并进魔数**，减去 `1032.0`（`0x6408`）→ $1029.0 - 1032.0 = -3.0$，零额外指令！

更妙的是高位 nibble `w2`（位于 bit `7:4`，比如 `w2 = 2`，掩码后是 `0x0020`）：
- **根本不需要先右移 4 位！** 直接注入 `0x6400` 得 `0x6420`，它在 10 位尾数里位于 bit `7:4`，权重是 $2^4 = 16$，所以 `0x6420` 精确等于：
  $$1024.0 + 16 \times w_2 = 1024.0 + 32.0 = 1056.0$$
- 在 GPU 上，`fma.rn.f16x2`（双路 FP16 融合乘加）与 `sub.f16x2` 拥有完全相同的单周期吞吐。直接乘以 $1/16$（`0x2C00`）再加上 $-64.0$（`0xD400`）：
  $$\left(1024.0 + 16 w_2\right) \times \frac{1}{16} + (-64.0) = 64.0 + w_2 - 64.0 = w_2 = 2.0$$
- 若需要对称 `kU4B8`（减 8），只需把加数从 `-64.0`（`0xD400`）换成 `-72.0`（`0xD480`）：$64.0 + w_2 - 72.0 = w_2 - 8 = -6.0$！

最后，NVIDIA PTX 提供了三输入逻辑查找表指令 **`lop3.b32`**，可以在 **1 条指令** 里同时完成 `(i4s & MASK) | 0x64006400`（真值表常量 `immLut = (0xF0 & 0xCC) | 0xAA = 0xEA`）。于是把 `0x75316420` 解成 8 个 FP16 的完整账单只有 **9 条指令**（平均每权重 `1.125` 条指令，零 `cvt`）：

| 步骤 | 指令动作（作用于 32-bit 寄存器） | `0x75316420` 对应的十六进制中间值 | 还原出的 `half2` 数值（无符号 / `kU4B8`） |
| --- | --- | --- | --- |
| 1 | `top_i4s = i4s >> 8` | `0x00753164` | （为高 4 权重准备，全过程唯一移位） |
| 2 | `h[0] = lop3(i4s, 0x000F000F, 0x64006400, 0xEA)` | `0x64016400` | `half2(1024.0, 1025.0)` |
| 3 | `h[1] = lop3(i4s, 0x00F000F0, 0x64006400, 0xEA)` | `0x64306420` | `half2(1056.0, 1072.0)` |
| 4 | `h[2] = lop3(top_i4s, 0x000F000F, 0x64006400, 0xEA)` | `0x64056404` | `half2(1028.0, 1029.0)` |
| 5 | `h[3] = lop3(top_i4s, 0x00F000F0, 0x64006400, 0xEA)` | `0x64706460` | `half2(1120.0, 1136.0)` |
| 6–7 | `sub.f16x2` 减 `0x64006400`（或 `0x64086408`）作用于 `h[0], h[2]` | `(0.0, 1.0)`、`(4.0, 5.0)` | `w0,w1 = (0, 1) / (-8, -7)`；`w4,w5 = (4, 5) / (-4, -3)` |
| 8–9 | `fma.rn.f16x2` 乘 `1/16` 加 `-64.0`（或 `-72.0`）作用于 `h[1], h[3]` | `(2.0, 3.0)`、`(6.0, 7.0)` | `w2,w3 = (2, 3) / (-6, -5)`；`w6,w7 = (6, 7) / (-2, -1)` |

> **常见误解澄清 2：BF16 目标类型也能用 `fma(1/16, -64)` 省掉内层右移吗？**
> **不能！** BF16 只有 **7 位尾数**（1 符号 + 8 指数 + 7 尾数，偏置 127），ULP $= 1.0$ 对应的基准数是 $2^7 = 128.0$（十六进制 `0x4300`，指数 $E = 134$）。如果把 4-bit 整数留在 bit `7:4`（即 $16 q$，最高占到 bit `7`），会直接**越界污染 BF16 的指数最低位（bit `7`）**！因此 BF16 必须先把高位右移 4 位（`q >>= 4`），再与 `0x000F000F`、`0x43004300` 做 `lop3`，最后减去 `128.0`（`0x4300`）或 `136.0`（`0x4308`）。下面我们会在 vLLM 真实源码里亲眼看到这一区别。

## 4. 从原理走到当前代码

本节全部源码核验自官方仓库 `https://github.com/vllm-project/vllm.git` 的默认分支 `origin/main`，固定完整 commit SHA 为 `16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交日期 `2026-12-02T14:22:14+08:00`，检索时间 `2026-12-02T15:23:12+08:00`）。请注意此处展示的是该固定 commit 下的 `main` 分支实现，不等同于任意历史稳定发行版。所有逐字截取的源码片段与 Apache-2.0 许可证均归档于 [evidence/upstream/vllm/](evidence/source-manifest.json)。

### 4.1 源码片段 1：AWQ 与 Marlin 的寄存器级 `lop3` 反量化

**要回答的问题**：前面手工推导的 9 指令序列和 BF16 尾数限制，在真实 CUDA kernel 中是如何通过内联 PTX 落地、并保证编译器不退化成低效指令的？

先看 AWQ 算子的 [`csrc/quantization/awq/dequantize.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/awq/dequantize.cuh#L17-L95)（本地归档：[main-awq-dequantize.cuh-L1-L102.txt](evidence/upstream/vllm/main-awq-dequantize.cuh-L1-L102.txt)），关键主干几乎与 §3.2 的表格逐行重合：

```cpp
// vllm @ 16463f0f: csrc/quantization/awq/dequantize.cuh (L25-L92 节选)
static constexpr uint32_t immLut = (0xf0 & 0xcc) | 0xaa;
static constexpr uint32_t BOTTOM_MASK = 0x000f000f;
static constexpr uint32_t TOP_MASK = 0x00f000f0;
static constexpr uint32_t I4s_TO_F16s_MAGIC_NUM = 0x64006400;

const uint32_t top_i4s = i4s >> 8;
asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[0]) : "r"(i4s),     "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[1]) : "r"(i4s),     "n"(TOP_MASK),    "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[2]) : "r"(top_i4s), "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[3]) : "r"(top_i4s), "n"(TOP_MASK),    "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));

static constexpr uint32_t FP16_TOP_MAGIC_NUM = 0x64006400; // {1024, 1024}
static constexpr uint32_t ONE_SIXTEENTH = 0x2c002c00;      // {1/16, 1/16}
static constexpr uint32_t NEG_64 = 0xd400d400;             // {-64, -64}
// 随后两条 sub.f16x2 作用于 h[0], h[2]，两条 fma.rn.f16x2 作用于 h[1], h[3]
```

再看 Marlin 的通用反量化头 [`csrc/quantization/marlin/dequant.h`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/dequant.h#L116-L208)（本地归档：[main-marlin-dequant.h-L1-L226.txt](evidence/upstream/vllm/main-marlin-dequant.h-L1-L226.txt)），这里体现了三处精妙的工程泛化（均需 `__CUDA_ARCH__ >= 750`）：

1. **对称量化融合 `-8`（`kU4B8`, `skip_flop = false`，L131–L151）**：`SUB = 0x64086408`（`1032.0`）、`ADD = 0xd480d480`（`-72.0`），一步产出 `[-8, +7]` 的 `half2 frag_b[2]`，恰好填满一条 `m16n8k16` MMA 的 B 片段。
2. **有运行时零点时跳过减法（`skip_flop = true`，L31–L37 与 L117–L128）**：若权重与零点都带有 `1024.0` 偏置，则 $(1024 + q) - (1024 + zp) = q - zp$，偏置在减零点时自动抵消，连 `sub.f16x2` 都可以省掉！
3. **BF16 路径显式右移 4 位（L183–L208）**：使用 `EX = 0x43004300`（`128.0`）与 `SUB = 0x43084308`（`136.0`），并在第二次 `lop3` 前显式执行 `q >>= 4`，印证了 §3.2 的 7-bit 尾数边界分析。

### 4.2 源码片段 2：Marlin 如何离线重排 `16 × 64` 瓦片以对齐 MMA 与 128-bit 加载

**要回答的问题**：既然每个线程的 `mma.sync.aligned.m16n8k16` 只认离散的 4 行权重，Marlin 怎样把加载期的一次性离线重排与运行期的连续 128-bit 向量加载严格拼合？

查看 [`csrc/quantization/marlin/awq_marlin_repack.cu`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/awq_marlin_repack.cu#L77-L158)（本地归档：[main-marlin-awq_marlin_repack.cu-L77-L160.txt](evidence/upstream/vllm/main-marlin-awq_marlin_repack.cu-L77-L160.txt)；GPTQ 对应文件见 [main-marlin-gptq_marlin_repack.cu-L79-L157.txt](evidence/upstream/vllm/main-marlin-gptq_marlin_repack.cu-L79-L157.txt)）：

```cpp
// vllm @ 16463f0f: csrc/quantization/marlin/awq_marlin_repack.cu (L89-L143 核心片段)
int tc_col = th_id / 4;                  // MMA m16n8k16 B 片段列号 0..7
int tc_row = (th_id % 4) * 2;            // MMA m16n8k16 B 片段基准行 0,2,4,6
constexpr int tc_offsets[4] = {0, 1, 8, 9}; // 每线程负责的 4 个 K 行偏移

int cur_n = warp_id * 16 + tc_col;       // 4 个 warp 覆盖 64 列（每 warp 管 2 组 8 列）
// ...先用 undo_pack = {0,4,1,5,2,6,3,7} 解开 AWQ 原有列交织，收集 cur_n 与 cur_n+8 的 8 个权重 vals[0..7]
int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};
uint32_t res = 0;
for (int i = 0; i < 8; i++) {
  res |= vals[pack_idx[i]] << (i * 4);
}
out_ptr[out_offset + th_id * 4 + warp_id] = res;
```

请重点看最后一行索引 **`th_id * 4 + warp_id`**！
- 基本重排瓦片固定为 `tile_k_size = 16`、`tile_n_size = 64`（见 [`marlin.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin.cuh#L30-L39)），每块正好包含 $16 \times 64 / 8 = 128$ 个 `uint32_t`（`512 B`）。
- 4 个 warp 的同一号线程（相同的 `th_id`）把各自的 `uint32_t` 紧挨着写进 `th_id * 4 + {0, 1, 2, 3}`——**4 个连续的 `uint32_t` 正好凑成一个 128-bit `int4` 向量（16 字节）！**
- 这样在运行期 GEMM 中，任意一条线程只要发 **1 条 128-bit 异步加载指令**，取回的 `int4` 里的 4 个 `uint32_t`（`j = 0..3`），**原封不动就是它自己接下来要做 8 次 `m16n8k16` MMA（覆盖 64 列）所需的全部 32 个权重**，零 bank 冲突、零跨线程 shuffle！
- 对应地，group scales 与 zero-points 也会在模型加载期由 [`vllm/model_executor/layers/quantization/utils/marlin_utils.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L509-L601) 的 `marlin_permute_scales` 与 `marlin_zero_points` 同步重排。同时 `marlin_utils.py`（L21–L102、L221–L253）也暴露了布局对齐的代价：Marlin 仅支持 `group_size ∈ {-1, 32, 64, 128}`，且要求权重维度满足 `(N % 64 == 0, K % 128 == 0)` 或 `(N % 128 == 0, K % 64 == 0)`；若模型层形状不满足，vLLM 必须通过 `marlin_padded_nk` 离线零填充权重，并在每次 forward 对激活做 pad、对输出做 slice。

### 4.3 源码片段 3：Marlin 的 4 级异步流水与“M 维内层循环”交织

**要回答的问题**：即使单次反量化只要 9 条指令，如何避免反量化与 HBM 读数阻塞 Tensor Core？

追踪 [`csrc/quantization/marlin/marlin_template.h`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_template.h#L700-L791)（L700–L791、L911–L1025、L1374–L1404）以及 [`marlin.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin.cuh#L116-L148)、[`marlin_mma.h`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/marlin/marlin_mma.h#L1-L76)：

1. **HBM → SMEM 4 级异步流水（`pipe_stages = 4`，`sm_80+`）**：`fetch_to_shared` 调用 `cp_async4`（发射 PTX `cp.async.cg.shared.global`，直接 16 字节旁路 L1 写入共享内存），配合 `cp_async_fence()` 与 `cp_async_wait<stages - 2>()` 在 4 个共享内存缓冲槽之间滚动预取。注意在共享内存里，权重**依然保持 4-bit 压缩态**，大幅节省 SMEM 容量以容纳 4 级流水。
2. **SMEM → 寄存器双缓冲**：`fetch_to_registers` 使用 `ldsm`（`ldmatrix`）装载 FP16 激活片段 `frag_a[k % 2]`，同时用 128-bit 读入压缩权重 `frag_b_quant[k % 2]`。
3. **反量化与 MMA 的内层 M 维复用（`marlin_template.h` L963–L1024）**：

```cpp
// vllm @ 16463f0f: csrc/quantization/marlin/marlin_template.h (L963-L1024 精简)
// "We have the m dimension as the inner loop in order to encourage overlapping
//  dequantization and matmul operations."
for (int j = 0; j < 4; j++) {
  b_quant_0 = frag_b_quant[k2][0][j];
  b_quant_1 = b_quant_0 >> 8;
  dequant_data(b_quant_0, reinterpret_cast<scalar_32bit_t*>(&frag_b0));
  dequant_data(b_quant_1, reinterpret_cast<scalar_32bit_t*>(&frag_b1));
  // ...按需执行 sub_zp / scale / scale_and_sub
  for (int i = 0; i < thread_m_blocks; i++) {
    mma<a_type_id, use_fp16_accum>(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
    mma<a_type_id, use_fp16_accum>(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
  }
}
```

这段两层循环的顺序非常关键：**外层遍历权重列块 `j = 0..3`，每反量化出一对 `frag_b0/frag_b1`，内层就立即遍历 `thread_m_blocks`（最多 4 块、对应 `tile_m = 64` 行激活）重复做 `mma.sync.aligned.m16n8k16`！** 这带来两个直接收益：(a) 同一份反量化权重在寄存器里被复用多达 64 行激活，把每权重反量化开销沿 $M$ 维摊薄；(b) ALU 反量化指令与 Tensor Core MMA 指令交替发射，在硬件双发射／多 warp 调度下彼此掩盖延迟。

### 4.4 从 Ampere Marlin 到 Hopper Machete（CUTLASS 3.x / WGMMA）

Marlin 面向 Ampere（`sm_80`）的 warp 级 `mma.sync` 指令设计；到了 NVIDIA Hopper（`sm_90`），硬件引入了 **TMA（Tensor Memory Accelerator）** 与面向 128 线程 Warpgroup 的异步 **`wgmma.mma_async`**。vLLM 中对应的新一代内核是 **Machete**（[`csrc/quantization/machete/Readme.md`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/Readme.md#L1-L45)、[`machete_interleaving_utils.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/machete_interleaving_utils.cuh#L1-L35)、[`machete_prepacked_layout.cuh`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/quantization/machete/machete_prepacked_layout.cuh#L25-L105)）：

- **必须走 LHS 寄存器转置**：Hopper 的 RS（Register-Shared）形态 `wgmma` 要求**左操作数（LHS）在寄存器、右操作数（RHS）可直接从 SMEM 喂入**。因为 INT4 权重必须在寄存器里做在线升维反量化，Machete 刻意把矩阵乘转置成 $C^T = B^T \cdot A^T$，让量化权重成为 `wgmma` 的 LHS 寄存器操作数，而 FP16 激活直接走 TMA → SMEM 喂入 RHS（见 `machete_prepacked_layout.cuh` L79–L82）。
- **CuTe 自动化布局描述与按需交织**：Machete 用 `PPBlockShape_NK = Shape<_128, _64>` 保证 256 线程（Cooperative schedule）每线程以 128-bit 宽度从 SMEM 装载预打包权重；并通过 `should_interleave` 静态判定——当 4-bit 权重升维至 16-bit（FP16／BF16）时，采用 CuTe 交织布局 `(2, 4):(4, 1)`（`get_interleaved_blk_layout`）；而当升维至 FP8／INT8（8-bit）时，改用 `prmt` 查表指令反而无需交织（L46–L64）。

### 4.5 原始论文与 vLLM `main` 实现对照

| 一手论文 / 规范 | 核心贡献与定位 | 与 vLLM `main`（`16463f0f`）的对应与演进差异 |
| --- | --- | --- |
| Frantar et al. (2024/2025) *MARLIN*，`arXiv:2408.11743`（PPoPP 2025），§3.1–3.4 | 离线 `16 × 64` 重排、4 级 `cp.async` 流水、反量化与 MMA 交织、A10/A100 上 batch 16–32 逼近 `3.87×` | 保留核心 4 级流水与 `16 × 64` 瓦片；vLLM 扩展了 AWQ 运行时零点（`kU4` + `skip_flop`）、BF16、FP8/FP4 权重、Turing `sm_75` 回退（两条 `m16n8k8`）、MoE 与 `marlin_padded_nk` |
| Kim et al. (2022) `arXiv:2211.10017` & FasterTransformer | `lop3.b32` + `0x6400` IEEE-754 尾数注入快速 INT4/INT8 → FP16 反量化 | 直接复用于 `awq/dequantize.cuh` 与 `marlin/dequant.h`（源码头显式致谢 FasterTransformer）；Marlin 进一步把对称 `-8` 融合进 `0x6408` / `-72.0` |
| Lin et al. (2023/2024) *AWQ / TinyChat*，`arXiv:2306.00978`（MLSys 2024），§4.2 | GPU 4-bit 交织打包序 `[0, 2, 4, 6, 1, 3, 5, 7]` 与融合反量化 GEMM | `awq/dequantize.cuh` 直接采用该交织序；当 AWQ 权重交给 Marlin 运行时，`awq_marlin_repack.cu` 先用 `undo_pack = {0,4,1,5,2,6,3,7}` 解交织再按 MMA 片段重新交织 |

## 5. 工程上怎样选择与验证：Batch 拐点 $M^*$ 与退化分析

W4A16 融合算子在 `M = 1` 时能拿到接近 `3.87×` 的理论带宽压缩，但线上推理不仅有单请求 Decode，还有高并发 batched Decode（$M = 32\text{–}256$）和长上下文 Prefill（$M \ge 512$）。**batch 增大后，W4A16 为什么会一步步丢掉优势，甚至反过来输给 FP8 W8A8 和原生 FP16？**

### 5.1 解析 Roofline + 反量化开销模型（估算，非 GPU 实测）

> **口径声明**：以下延迟、加速比与拐点 $M^*$ 全部基于公开 NVIDIA 官方规格书的**解析 Roofline + 指令开销模型**在本地 CPU 上复算得出（原始 JSON 见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)），属于理论估算而非真实 A100／H100 GPU 基准测量。

对 $Y[M, N] = X[M, K] \cdot W[K, N]$（总计算量 $\text{FLOPs} = 2 M N K$），记硬件峰值 HBM 带宽为 $B_{\text{HBM}}$、FP16 稠密 Tensor Core 峰值为 $P_{\text{FP16}}$、FP8 稠密峰值为 $P_{\text{FP8}}$：

- **FP16 基线**：HBM 流量 $D_{\text{FP16}} = 2(MK + KN + MN)$，时间 $T_{\text{FP16}} = \max\!\bigl(D_{\text{FP16}} / B_{\text{HBM}},\; 2MNK / P_{\text{FP16}}\bigr)$。
- **朴素两步 W4A16**：Kernel 1 读量化权重 + 写完整 FP16 权重，Kernel 2 读 X + 重读完整 FP16 权重 + 写 Y，两步串行相加。
- **融合 W4A16（含反量化开销模型）**：HBM 流量 $D_{\text{fused}} = 2(MK + MN) + D_{W,\text{q}}$；沿 $M$ 维以 `tile_m = 64` 分块，每个 M-tile 需把整份权重反量化一次，总反量化工作量 $T_{\text{deq}}(M) = \lceil M / \text{tile\_m} \rceil \cdot KN / R_{\text{deq}}$。考虑融合后更高的寄存器压力与指令穿插开销，记有效 Tensor Core 利用率系数为 $\eta_{\text{TC}}$（如 `0.90`），并将 $T_{\text{deq}}(M)$ 拆分为可与 MMA 重叠的 $(1 - \beta_{\text{sync}}) T_{\text{deq}}(M)$ 与不可掩盖的串行尾开销 $\beta_{\text{sync}} T_{\text{deq}}(M)$（$\beta_{\text{sync}} \in [0, 1]$，默认 `0.25`，保证总计算时间永不超过串行上界 $T_{\text{mma,eff}} + T_{\text{deq}}$）：
  $$T_{\text{comp,fused}}(M) = \max\!\left(\frac{2MNK}{\eta_{\text{TC}} P_{\text{FP16}}},\; (1 - \beta_{\text{sync}}) T_{\text{deq}}(M)\right) + \beta_{\text{sync}} T_{\text{deq}}(M)$$
  （设 $\eta_{\text{TC}} = 1.0, \beta_{\text{sync}} = 0, R_{\text{deq}} \to \infty$ 即退化为理想零开销 Roofline 上界。）
- **FP8 W8A8（Hopper H100）**：权重与激活各占 `1 B/elem`，加块级 FP32 scales 与 FP16 输出，但计算走 **2 倍峰值算力** 的 FP8 Tensor Core（$P_{\text{FP8}} \approx 2 P_{\text{FP16}}$）。

### 5.2 H100 SXM5（`4096 × 4096, G = 128` 对称）全区间对比

采用公开规格 **H100 SXM5 80GB**（$B_{\text{HBM}} = 3350\text{ GB/s}$、$P_{\text{FP16}} = 989\text{ TFLOPS}$、$P_{\text{FP8}} = 1979\text{ TFLOPS}$），取 `tile_m = 64`、可持续反量化吞吐 $R_{\text{deq}} = 12{,}000\text{ G-weights/s}$（约为 H100 INT32 管线峰值 `~24.7 T-weights/s` 的 49%）、$\beta_{\text{sync}} = 0.25$、$\eta_{\text{TC}} = 0.90$，得到如下模型演进表：

| Batch $M$ | FP16 基线（`us`） | 朴素两步 W4A16（`us`） | 融合 W4A16（`us` / 瓶颈） | FP8 W8A8（`us` / 瓶颈） | 融合 W4A16 相对 FP16 | FP8 相对融合 W4A16 |
| ---: | ---: | ---: | --- | --- | ---: | ---: |
| `1` | `10.02` | `22.62` | `2.59`（内存受限） | `5.01`（内存受限） | **`3.87×`** | `0.52×`（W4 胜） |
| `16` | `10.09` | `22.69` | `2.66`（内存受限） | `5.07`（内存受限） | **`3.79×`** | `0.52×`（W4 胜） |
| `32` | `10.17` | `22.77` | `2.74`（内存受限） | `5.13`（内存受限） | **`3.71×`** | `0.53×`（W4 胜） |
| `64` | `10.33` | `22.93` | `2.90`（内存受限） | `5.25`（内存受限） | **`3.57×`** | `0.55×`（W4 胜） |
| `128` | `10.64` | `23.24` | `5.52`（**算力受限**） | `5.48`（内存受限） | `1.93×` | **`1.01×`（FP8 反超！）** |
| `192` | `10.96` | `23.55` | `8.29`（算力受限） | `5.72`（内存受限） | `1.32×` | **`1.45×`（FP8 显著领先）** |
| `256` | `11.27` | `23.87` | `11.05`（算力受限） | `5.96`（内存受限） | `1.02×`（几近持平） | **`1.85×`** |
| `384` | `13.03` | `25.63` | `16.57`（算力受限） | `6.51`（算力受限） | **`0.79×`（反输 FP16！）** | **`2.55×`** |
| `512` | `17.37` | `29.97` | `22.10`（算力受限） | `8.68`（算力受限） | **`0.79×`（慢 27%！）** | **`2.55×`** |

### 5.3 三个关键拐点（含 A100 与理想零开销对照）

把 H100 SXM5 与 A100 SXM4 80GB（$B_{\text{HBM}} = 2039\text{ GB/s}$、$P_{\text{FP16}} = 312\text{ TFLOPS}$，无原生 FP8；取 $R_{\text{deq}} = 8{,}000\text{ G-weights/s}$，约 51% INT32 效率）一并扫描 `M ∈ [1, 512]`，精确拐点汇总如下：

| 模型场景（`4096 × 4096, G = 128`） | 融合 W4A16 进入算力受限 $M_{\text{ridge}}$ | FP8 W8A8 反超融合 W4A16 $M^*_{\text{FP8}}$ | 原生 FP16 反超融合 W4A16 $M^*_{\text{FP16}}$ |
| --- | ---: | ---: | ---: |
| **H100 SXM5（含反量化开销模型）** | `M = 65`（跨 `tile_m=64` 台阶） | **`M = 127`** | **`M = 257`** |
| **H100 SXM5（理想零反量化开销上界）** | `M = 89` | **`M = 166`** | 无（渐近收敛至 `1.00×`） |
| **A100 SXM4（含反量化开销模型）** | `M = 34` | 不适用（无原生 FP8） | **`M = 134`** |
| **A100 SXM4（理想零反量化开销上界）** | `M = 43` | 不适用 | 无（渐近收敛至 `1.00×`） |

这张表揭示了三条必须牢记的工程规律：

1. **为什么 W4A16 的加速天花板比原生 FP16 早来近 4 倍？** 因为 W4A16 把权重流量砍了 `~3.87×`，却**仍然使用相同的 FP16 Tensor Core 算力天花板**。于是它的算术强度爬升速度快了 `~3.87×`，在 A100 上 `M ≈ 34–43`、在 H100 上 `M ≈ 65–89` 就早早撞上 FP16 算力墙；此后加速比一路衰减。同时每当 $M$ 跨过 `tile_m` 倍数（如 `64 → 65`），多出的一排 CTA 会触发新一轮整矩阵反量化，带来可见的台阶跳变。
2. **为什么即使反量化“零开销”，H100 大 batch 下 W4A16 也必输 FP8 W8A8？** 在理想零开销上界里，FP8 仍在 **`M = 166`** 反超 W4A16（含开销时提前到 **`M = 127`**）。原因无他：W4A16 只加速了**搬运**，没有加速**计算**；而 FP8 W8A8 把 Hopper Tensor Core 峰值直接翻倍，在算力受限区形成 2 倍以上的代际碾压。
3. **工程选型与排障要点**：
   - **低并发 Decode / 显存容量受限（中小 batch，如 $M \le 32$ 在 Ampere、$M \le 64\text{–}100$ 在 Hopper）**：优先选 **W4A16 融合算子**（Ampere 选 Marlin，Hopper 选 Machete）。
   - **高并发长 Prefill / 大 batch 混合吞吐（Hopper / Ada / Blackwell）**：若精度验收允许，优先选 **FP8 W8A8**（兼顾显存减半与算力翻倍），或采用 PD 分离架构让 Prefill 与 Decode 各取所需。
   - **线上常见慢路径排障**：如果上线 W4A16 后实测远低于预期，按顺序检查四件事：(a) 是否真命中了 Marlin／Machete，还是因为 `group_size` 不在 `{-1, 32, 64, 128}` 或权重形状不整除被回退到了慢速实现；(b) 是否触发了 `marlin_padded_nk` 的每次 forward 激活 pad／输出 slice（见 `marlin_utils.py:L238-L242` 的 warning）；(c) batch 统计（特别是 Prefill chunk size）是否已经落在 $M > M^*$ 的退化区间；(d) 用 Nsight Compute 查看 `dram__bytes` 是否出现 `~72 MiB` 级别的异常写回（暴露了未融合的反量化中间张量）。

## 6. 代码练习

本节练习均可在普通 CPU 环境运行，起始契约见 [code/exercises.py](code/exercises.py)，完整参考实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)，运行说明见 [code/README.md](code/README.md)。请先基于 `exercises.py` 独立实现，再展开核对参考答案。

### 练习一：`uint32` 交织打包与 IEEE-754 FP16 尾数注入反量化

**目标**：从零实现 8×INT4 的顺序打包与 AWQ／Marlin 交织序打包，并用纯位操作复现 `(0x6400 | q) - 1024.0` 与 9 指令 `lop3 + sub/fma` 快速反量化，再扩展到 `16 × 64` Marlin 瓦片重排与融合矩阵乘验证。

**输入、输出与约束**（接口定义见 [code/exercises.py](code/exercises.py)）：
1. `pack_int4_uint32(values, *, interleaved=False) -> int` 与 `unpack_int4_uint32(word, *, interleaved=False) -> tuple[int, ...]`：
   - 输入 8 个范围在 `[0, 15]` 的整型（拒绝 `bool`、越界或长度不为 8）；
   - `interleaved=False` 按 `[0, 1, 2, 3, 4, 5, 6, 7]` 放入 nibble `0..7`；`interleaved=True` 按 `[0, 2, 4, 6, 1, 3, 5, 7]` 放入 nibble `0..7`。
2. `decode_ieee754_fp16_bits(bits) -> float`：不借助 PyTorch，按 IEEE-754 binary16 位域（1 符号 + 5 指数 + 10 尾数）手动解码任意 16-bit 无符号整数（含规格化数、次规格化数、`±0`、`±inf`、`NaN`）。
3. `dequant_nibble_fp16_trick(q, *, signed_k_u4b8=False) -> tuple[int, float]`：对 `q ∈ [0, 15]` 返回 `(0x6400 | q, dequant_val)`，其中无符号减 `1024.0`，`signed_k_u4b8=True` 减 `1032.0`。
4. `dequant_interleaved_uint32_fp16(word, *, signed_k_u4b8=False) -> tuple[float, ...]`：完整模拟 `awq/dequantize.cuh` 与 `marlin/dequant.h` 的 1 次右移 + 4 次 `lop3`（`immLut = 0xEA`）+ 2 次 `sub.f16x2` + 2 次 `fma.rn.f16x2`，返回 8 个还原后的 FP16 浮点值。

**验收条件**：
- 对 `[0, 1, 2, 3, 4, 5, 6, 7]`，顺序打包返回 `0x76543210`，交织打包返回 `0x75316420`；
- 对全部 16 个值 `q ∈ 0..15`（无符号与 `kU4B8`），纯位解包与 `torch.tensor(..., dtype=torch.float16)` 逐 bit 精确一致；
- 16×64 瓦片经 Marlin 重排与寄存器解包后的模拟矩阵乘与 `torch.matmul(A_fp16, W_deq_fp16)` 最大绝对误差 `< 1e-5`。

<details>
<summary>详解与参考答案</summary>

**思路与推导**：
1. 交织打包的核心是把低 16 位留给偶数下标 `(0, 2, 4, 6)`、高 16 位留给奇数下标 `(1, 3, 5, 7)`，使每对相邻逻辑权重 `(w_{2k}, w_{2k+1})` 在 32-bit 字里恰好间隔 16 bit；其逆置换 `undo_pack = (0, 4, 1, 5, 2, 6, 3, 7)` 可与 `awq_marlin_repack.cu:L107` 逐项验证。
2. `lop3_b32(a, b, c, 0xEA)` 对每一位取 3-bit 索引 `(a_i << 2) | (b_i << 1) | c_i` 查表 `0xEA = 0b11101010`，代数上等价于 `(a & b) | c`。配合 `BOTTOM_MASK = 0x000F000F` 与 `TOP_MASK = 0x00F000F0`，只需把 `word` 右移 8 位一次就能拆出 4 个 `half2`。
3. 对低位 nibble 使用 `sub.f16x2(..., 0x6400 / 0x6408)`；对留在 bit `7:4` 的高位 nibble（此时数值为 `1024 + 16*q`），使用 `fma.rn.f16x2(..., 1/16, -64.0 / -72.0)`，乘以 `1/16 = 2^-4` 仅递减指数，对 `[0, 15]` 全部整数零舍入误差。

完整代码见 [code/answers.py](code/answers.py) 中的 `pack_int4_uint32`、`unpack_int4_uint32`、`decode_ieee754_fp16_bits`、`lop3_b32`、`dequant_nibble_fp16_trick`、`dequant_interleaved_uint32_fp16`、`repack_marlin_tile_16x64` 与 `simulate_marlin_tile_matmul_16x64`。

**运行命令**（在本节目录内执行）：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu
```

**实测结果**（详见 [evidence/runs/unittest.txt](evidence/runs/unittest.txt) 与 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
- 顺序打包 `0x76543210`，交织打包 `0x75316420`；
- 全部 16 个 `q ∈ 0..15`（`0x6400..0x640F`）在无符号与 `kU4B8` 下 `all_16_exact_match = true`；
- `16 × 64` 瓦片重排产出 `128` 个 `uint32`，与 `torch.matmul`（FP32 累加）对照 `max_abs_err = 4.77e-07`（仅来自 FP32 累加顺序浮点舍入）。

**边界条件与常见错误**：
- 忘记把 Python `bool` 与 `int` 区分开（`isinstance(True, int)` 为 `True`），导致非法布尔值混入位打包；
- 把交织打包方向写反（把 `PACK_ORDER` 与 `UNDO_ORDER` 互换），会导致 `w1, w2` 错位；
- 误把 `0x6400` 用于 BF16（BF16 尾数仅 7 bit，必须改用 `0x4300` 且显式右移 4 位）。

</details>

### 练习二：HBM 字节账本与 Batch 拐点 $M^*$ 解析对比器

**目标**：对 `Y[M, N] = X[M, K] @ W[K, N]`（默认 `N = K = 4096`），实现四种方案（FP16 基线、朴素两步 W4A16、融合寄存器 W4A16、FP8 W8A8）的精确 HBM 字节账本与解析 Roofline + 反量化开销对比器，并在 `M ∈ [1, 512]` 上精确求解三个关键拐点。

**输入、输出与约束**（接口定义见 [code/exercises.py](code/exercises.py)）：
1. `evaluate_gemm_schemes(workload, hw, dequant=None) -> dict[str, SchemeMetrics]`：
   - 精确计算每种方案的 `flops`、`hbm_bytes`、`hbm_mib`、`arithmetic_intensity`、`mem_time_us`、`compute_time_us`、`dequant_extra_us`、`total_time_us` 与 `bottleneck`；
   - 朴素两步 W4A16 必须计入 Kernel 1 写回 FP16 权重与 Kernel 2 重读 FP16 权重的完整串行时间；
   - 当 `hw.fp8_peak_tflops is None`（如 A100）时结果不包含 `fp8_w8a8` 键；
   - 校验所有维度、分组整除性、`zp_bits ∈ {4, 16}` 及硬件参数合法性。
2. `find_crossover_batch_sizes(n, k, hw, dequant=None, *, group_size=128, has_zero_point=False, max_m=512)`：
   - 扫描 `M ∈ [1, max_m]`，返回字典包含 `fused_compute_bound_from_m`、`fp16_overtakes_fused_w4a16_at_m`、`fp8_overtakes_fused_w4a16_at_m`（未发生时返回 `None`）。

**验收条件**：
- `4096 × 4096, M = 1, G = 128` 对称：`fp16_baseline = 32.015625 MiB`、`fused_w4a16 = 8.265625 MiB`、`naive_two_kernel_w4a16 = 72.265625 MiB`（`G = 32` 时分别为 `9.015625 MiB` 与 `73.015625 MiB`）；
- H100 SXM5 默认开销模型下满足 `fused_compute_bound_from_m < fp8_overtakes_fused_w4a16_at_m < fp16_overtakes_fused_w4a16_at_m`；
- 理想零开销模型下，`fp16_overtakes_fused_w4a16_at_m is None`，但 H100 上 `fp8_overtakes_fused_w4a16_at_m` 仍存在有限正整数解。

<details>
<summary>详解与参考答案</summary>

**推导与关键细节**：
1. 注意二进制单位（`MiB = 1024^2 B`）与硬件带宽十进制单位（`GB/s = 10^9 B/s`，NVIDIA 规格书口径）不要混用：时间必须用精确 `hbm_bytes / (hbm_bandwidth_gb_s * 1e9)` 计算，不可把 `MiB` 直接除以 `GB/s`。
2. 朴素两步路径不能把两阶段合并成一个 `max(total_mem, total_comp)`——因为 Kernel 1 与 Kernel 2 存在 HBM 数据依赖，总耗时是 $T_{K1} + T_{K2} = \max(T_{K1,\text{mem}}, T_{K1,\text{deq}}) + \max(T_{K2,\text{mem}}, T_{K2,\text{mma}})$。
3. 融合 W4A16 随 $M$ 增长的 M-tile 阶梯：当 $M$ 从 `64` 增至 `65` 时，`ceil(M / tile_m)` 从 `1` 跳到 `2`，整份权重被多反量化一遍，导致 `dequant_extra_us` 与 `deq_work_us` 翻倍——这解释了为什么实际 W4A16 基准曲线常在 `tile_m` 倍数处出现锯齿。

完整代码见 [code/answers.py](code/answers.py) 中的 `evaluate_gemm_schemes` 与 `find_crossover_batch_sizes`。

**实测结果**（基于 CPU 解析复算，见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)）：
- H100 SXM5 含反量化开销：`fused_compute_bound_from_m = 65`、`fp8_overtakes_fused_w4a16_at_m = 127`、`fp16_overtakes_fused_w4a16_at_m = 257`；
- H100 SXM5 理想零开销：`fused_compute_bound_from_m = 89`、`fp8_overtakes_fused_w4a16_at_m = 166`、`fp16_overtakes_fused_w4a16_at_m = None`；
- A100 SXM4 含反量化开销：`fused_compute_bound_from_m = 34`、`fp16_overtakes_fused_w4a16_at_m = 134`、`fp8_overtakes_fused_w4a16_at_m = None`（`M = 16` 时仍处于 `memory_bound`，加速比 `3.79×`）。

**需额外硬件验证的部分**：真实 GPU 上还存在 L2 缓存命中率、Split-K 跨 block 归约锁竞争、动态频率降频（boost clock 波动）、实际共享内存 bank 冲突以及 Machete／Marlin 的启发式 schedule 选择，最终上线拐点须在目标 GPU 上用实际模型 shape（如 QKV、Gate/Up、Down 投影）做 CUDA Event 微基准标定。

</details>

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 既然 INT4 只占 4 bit，为什么朴素“先反量化再 GEMM”会比原生 FP16 慢 2 倍多，而不是只是慢一点点？ | 小 batch Decode 的瓶颈是 HBM 搬运量而非算力。朴素两步路径在 `4096×4096` 上除了读 `8.25 MiB` 量化权重，还多出了**写回 `32 MiB` FP16 权重 + 重读 `32 MiB` FP16 权重**的 `64 MiB` HBM 往返，总流量 `72.27 MiB` 是 FP16 基线 `32.02 MiB` 的 `2.26×`，必然慢两倍多。 |
| **实现分析** | Marlin 和 AWQ 为什么都要把 8 个 INT4 按 `[0, 2, 4, 6, 1, 3, 5, 7]` 交织打包，再配 `lop3` 和 `0x6400`？换成 BF16 有什么变化？ | 交织序把偶数位放低 16 位、奇数位放高 16 位，让相邻逻辑权重相距 16 bit 直接对齐 `half2`，8 权重解包仅需 1 次右移 `>> 8`；`0x6400`（FP16 `1024.0`）的 ULP 恰为 `1.0`，`lop3` 单指令完成掩码与注入后，低位用 `sub.f16x2`、高位用 `fma.rn.f16x2(1/16, -64)` 零 `cvt` 还原，共 9 指令解 8 权重。BF16 仅 7 位尾数（基准 `0x4300 = 128.0`），高位留在 bit `7:4` 会溢出进指数位，故必须显式多一次 `q >>= 4`（见 `marlin/dequant.h:L183-L208`）。 |
| **方案选择** | 在 H100 上部署在线推理服务，什么时候该选 Machete／Marlin W4A16，什么时候该切 FP8 W8A8？ | 看有效 batch $M$ 与显存容量：小 batch Decode（如 $M \le 64$）或显存装不下 FP8 权重时，W4A16 靠近 2× 更小的权重读取胜出；一旦并发上升或进入 Prefill（解析模型中 H100 约 $M \ge 127\text{–}166$），W4A16 受限于 FP16 Tensor Core 算力墙与反量化开销，FP8 W8A8 凭 2× Tensor Core 峰值算力反超 1.5×–2.5×。因此高吞吐场景可优先 FP8，或用 PD 分离分别选型。 |
| **排障验证** | 线上开启 AWQ/GPTQ Marlin 后，某模型某几层的延迟比预期慢 30%，也没有明显提速，你会怎么定位？ | 先查调度日志与形状约束：确认是否命中 `marlin_gemm`（检查 `group_size ∈ {-1,32,64,128}` 与 `sm >= 75`），是否触发 `marlin_padded_nk` 的运行期激活 pad／输出 slice 告警；再用 Nsight Compute 核对 `dram__bytes`（排除未融合反量化写回 HBM）和 SM warp stall 原因（区分 memory throttle 与 ALU/register 压力），并检查实际在线 token batch $M$ 是否已跨过该层的算力拐点 $M^*$。 |

## 8. 适用范围与延伸

- **本节的简化假设与未验证边界**：
  1. 本机验证环境为 Apple Silicon macOS CPU（Python `3.12.16`、PyTorch `2.15.0` CPU），**未在真实 NVIDIA GPU 上编译运行 CUDA kernel 或采集 Nsight Compute trace**；所有延迟、加速比与拐点 $M^*$ 均来自公开硬件规格书的解析 Roofline + 反量化开销模型，不可直接等同于特定型号 GPU 的实测值。
  2. 解析模型忽略了 kernel launch 延迟、Split-K 跨 CTA 归约与 workspace 同步锁开销（`marlin_utils.py::get_marlin_workspace`）、L2 Cache 局部复用、以及非对称零点与激活在线量化（FP8 动态缩放）的额外开销。
  3. 源码固定在 vLLM `origin/main` commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`；关于 `wgmma` 的完整 CUTLASS 3.x collective mainloop 细节（Machete）与 2:4 结构化稀疏（Sparse-MARLIN）仅介绍了核心布局与转置动机，未逐行展开。
- **延伸与下一节**：解决完线性层权重搬运与计算算子后，长上下文与高并发场景下显存带宽与容量的另一大主角就是 KV Cache。下一节 [08.06 KV Cache 量化与推理落地](../06-kv-cache-quantization-and-serving/README.md) 将沿着本章脉络，剖析 FP8／INT8 KV Cache 如何与分页块表（PagedAttention）及线上精度／SLO 验收闭环结合。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
