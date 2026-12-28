---
title: "训练长上下文通信、显存碎片与异步 Checkpoint 联合调优：Ulysses／Ring CP 与 expandable_segments、异步落盘内存峰值协同优化"
date: "2026-12-28"
timezone: "Asia/Shanghai"
status: published
chapter: "06-training-memory-and-reliability"
section: "06"
article_id: "06.06"
topics: [context-parallel, ulysses, ring-attention, usp, expandable-segments, async-checkpoint, pinned-memory, garbage-collection]
prerequisites: ["03.03", "05.06", "06.04"]
source_checked_at: "2026-12-28T11:05:00+08:00"
---

# 训练长上下文通信、显存碎片与异步 Checkpoint 联合调优：Ulysses／Ring CP 与 expandable_segments、异步落盘内存峰值协同优化

<!-- textbook-nav -->
> 所属章节：[第 6 章：训练显存、容错恢复与性能观测](../README.md) ｜ 本节编号：`06.06` ｜ 发布日期：`2026-12-28`
> 上一节：[训练 profiler 的时间轴怎样区分 CPU 提交、GPU 执行与通信等待？](../05-training-profiler-timeline/README.md) ｜ 下一节：无（本章当前末节） ｜ [全书总目录](../../index.md)

> **核心结论**：在 32K—256K+ 长上下文训练中，Context Parallel（CP）、CUDA `expandable_segments` 与异步 Checkpoint 并不是相互独立的三个开关，而是共享**同一套设备物理页、CUDA Stream 虚拟地址池与主机 Pinned／`/dev/shm` 内存池**的耦合系统。单独启用 Ulysses CP 可能在 GQA 下因 KV 头复制而倍增瞬态缓冲；单独打开 `expandable_segments:True` 会按多 Stream 乘数预留虚拟地址（VSZ），且只要一个未及时被 Python GC 回收的小张量或延迟释放块跨在 20 MiB 物理句柄内，整页就无法 `cuMemUnmap`；而单独开启 `async_with_pinned_mem` 异步 Checkpoint 又会因 PyTorch Host Pinned Allocator 默认的 2 的幂次向上舍入把主机内存峰值直接拉翻，甚至挤爆 `/dev/shm`。只有把 **USP 2D 混合切分（Ulysses × Ring）**、**`expandable_segments:True,pinned_max_round_threshold_mb:1`**、**`gc_freq` 周期回收与保存前显式 `GarbageCollector.collect()`**，以及**异步暂存背压流控**联合设计，才能同时把设备端物理峰值、虚拟地址预留、主机 Pinned／共享内存与保存停顿压进预算之内。

前置知识：[03.03 CUDA caching allocator](../../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md)、[05.06 Context Parallel 原理与 Ring Attention](../../05-distributed-parallelism/06-context-parallel-attention/README.md)、[06.04 异步 checkpoint 暂存与落盘边界](../04-async-checkpoint-staging/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

假设你在 80 GiB HBM、20 GiB Host Pinned 预算／16 GiB `/dev/shm` 限额的节点上，把 Llama3-8B 级 GQA 模型（32 个 Q 头、8 个 KV 头、`hidden_dim = 4096`、`TP = 2, CP = 8`）的训练上下文拉到 128K（`131,072` tokens）。

你按教科书各自单独做好了三项“局部最优”：
1. 为了减少跨机 P2P 次数，你把 CP 全部设成 **Ulysses `CP = 8`**，把单卡局部序列降到 16K；
2. 为了防止长上下文变长缓冲碎片，你按启动脚本默认开了 **`expandable_segments:True`**；
3. 为了掩盖每 20 步一次的 4.25 GiB 分片 Checkpoint 写盘停顿，你开了 **`async_with_pinned_mem`**，并把 `gc_freq` 设为比较“省 CPU”的 50。

结果任务一跑起来，反而先后撞上三类看似矛盾的故障：
- **第 17 步突然 CUDA OOM**：明明每步只多了一点点循环引用（比如 300 MiB/step），可 `expandable_segments` 却报设备物理页逼近 80 GiB；或者在多条通信／暂存 CUDA Stream 并发下，日志直接抛出 `[ExpandableSegmentVA]` 虚拟地址空间耗尽；
- **Ulysses Attention 显存与流量翻倍**：8 个 KV 头在 `TP = 2` 时每卡只剩 4 个 KV 头，为了满足 `CP = 8` 的 `AllToAll` 分头要求，框架在核前悄悄把 KV 复制了 2 倍；
- **第 20 步触发保存时进程被 Linux OOM-Killer 杀掉**：4.25 GiB 逻辑分片经 Host Pinned Allocator 默认的 2 的幂次舍入后膨胀到 **8.25 GiB**，叠加上一轮未落盘完的并发槽位或 `/dev/shm` 共享内存与 CPU-Offloaded 优化器状态，主机 RAM 瞬间冲破 20 GiB。

由此引出本篇唯一的主问题：

> **长上下文训练中，Ulysses／Ring Context Parallel、CUDA `expandable_segments` 与异步 Checkpoint 是如何在设备物理页、CUDA Stream 虚拟地址和主机 Pinned／共享内存上互相耦合的？怎样建立可复算的联合账本与调优闭环，同时守住设备 HBM、VA、Host RAM 与端到端 Goodput？**

---

## 2. 先补齐必要基础：三条链路怎样共享同一份资源？

### 2.1 Ulysses CP、Ring CP 与 2D USP：瞬态缓冲长在什么形状上？

在 [05.06](../../05-distributed-parallelism/06-context-parallel-attention/README.md) 中我们已经推导了 Ring Attention 通过块间传递 K/V 和 Online Softmax 实现精确注意力。放到整个长序列训练系统里，业界常见的三种 CP 切分对**通信量**与**瞬态显存缓冲**的形状截然不同：

1. **Ulysses CP（序列换头）**：输入序列按 $P_u$ 卡切为 $S/P_u$。进入 Attention 前，对 Q、K、V 执行 `AllToAll`，把张量从 `(T/P_u, H, D)` 换成 `(T, H/P_u, D)`；算完局部 FlashAttention 后，再用一次 `AllToAll` 把输出换回 `(T/P_u, H, D)`（[DeepSpeed-Ulysses §3.1–§3.2](https://arxiv.org/abs/2309.14509)）。
   - **通信公式**：如果总隐藏维为 $h$，在全互联拓扑上一次 `AllToAll` 每条链路仅传输 $M/P_u$，单层前向 4 次 `AllToAll`（Q、K、V、O）合计每链路通信量为 $4Nh/P_u$。
   - **GQA 硬约束与复制惩罚**：Ulysses 要求每张卡至少分到 1 个头，因此 $H_q$ 必须被 $\text{TP} \times P_u$ 整除；而当 KV 头数 $H_{kv} < \text{TP} \times P_u$ 时，必须先按 `kv_repeat_factor = (TP * P_u) // H_kv` 复制 KV 头再做 `AllToAll`，导致 K/V 的 `AllToAll` 通信与瞬态工作缓冲直接倍增。
2. **Ring / AllGather-KV CP（保留序列分片）**：不要求拆分头数，不受 $H_{kv}$ 限制。
   - **Ring Attention**：每卡维护两个 K/V 通信槽位（`curr_buffer` 与 `next_buffer`），缓冲显存是常数级的 $4 \times \text{local\_kv\_bytes}$，通信量随 $P_r - 1$ 步 P2P 线性增长。
   - **AllGather-KV（如 TorchTitan `AllGatherKVFlexInnerAttention`）**：把 K/V 直接聚合到全长 $S$，通信结构简单但需在每卡物化 $2 P_r \times \text{local\_kv\_bytes}$ 的完整 K/V。
   - **因果负载不均与 HeadTail 重排**：纯连续切分下，只计算下三角的因果 Attention 会让最后一张卡的计算量远大于第一张卡。把序列切成 $2P_r$ 块后，令第 $r$ 卡持有第 $r$ 块与第 $2P_r - 1 - r$ 块（HeadTail 对称折叠），所有卡的因果配对数精确相等（不均衡比从约 $2P_r - 1$ 降至 `1.0`）。
3. **USP 2D 混合网格（$P_{\text{CP}} = P_u \times P_r$）**：把高带宽机内 NVLink 划给 Ulysses（$P_u$ 受 $H_{kv}$ 约束，例如 $P_u = 4$），把跨机 RDMA 划给 Ring（$P_r = 2$），既绕开 KV 头数上限和复制膨胀，又把跨机 P2P 轮转次数压到最小（[USP §3 Algorithm 1–2](https://arxiv.org/abs/2405.07719)）。

**自然疑问来了**：既然 CP 已经把每卡激活降到了 $1/P_{\text{CP}}$，为什么换上长序列后还是容易在半路 OOM？

### 2.2 `expandable_segments`：20 MiB 物理页句柄与低地址回填

在 [03.03](../../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md) 中，普通 `cudaMalloc` 分配出的 segment 一旦有任何一小块仍在使用，整段就无法 `cudaFree` 归还驱动。而在 Ulysses `AllToAll`、Ring 双缓冲与变长 Packing 下，**几十到数百 MiB 的大块瞬态缓冲**频繁与**长寿命状态或循环引用小张量**交错。

开启 `PYTORCH_ALLOC_CONF=expandable_segments:True` 后，PyTorch 改为使用 CUDA 低层虚拟内存管理（VMM）API（[CUDACachingAllocator.cpp:378-433](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/c10/cuda/CUDACachingAllocator.cpp#L378-L433)）：
1. **虚拟地址（VA）与物理内存分离**：新建 segment 时先用 `cuMemAddressReserve` 按每条 CUDA Stream 预留约 $1.125 \times \text{totalGlobalMem}$（即 `9/8` 倍设备总显存）的连续虚拟地址段，此时不占物理 HBM；
2. **按页粒按需映射**：Large Pool 以 **`20 MiB`**（Small Pool 为 `2 MiB`）为物理页粒度调用 `cuMemCreate` + `cuMemMap`；
3. **局部整页解绑（`cuMemUnmap`）**：即使 segment 内还有其他活跃块，只要某个 `20 MiB` 物理页对齐区间 `[begin, end)` 完全空闲，就能调用 `unmap_block` 把物理页还给驱动；下次再分配时优先从**最低可用虚拟地址**映射回填，促使空洞重新合并。

**两个初学者极易踩中的硬陷阱**：
- **陷阱一：1 MiB 小碎片或延迟释放块钉死 20 MiB 物理句柄**。CUDA 驱动的 `CUmemGenericAllocationHandle` 不可拆分，`unmap` 边界严格按页向内取整（`segmentRight` 与 `segmentLeft`）。如果一个 `38 MiB` 的 Ulysses 缓冲占用了第 0、1 两页（`[0, 40 MiB)`），紧接着一个寿命更长的 `1 MiB` 张量落在 `[38, 39 MiB)`，那么释放 `38 MiB` 后，只有第 0 页（`20 MiB`）能被 `unmap`，第 1 页里多达 **`19 MiB` 的空闲空间被那 1 MiB 钉死**，无法归还物理 HBM！在关闭自动 Python GC（如 TorchTitan 默认 `gc.disable()`）的情况下，带有引用循环的激活张量会一直拖到下一个 `gc_freq` 才释放，持续钉死物理页。
- **陷阱二：多 CUDA Stream 线性放大 VA 预留（VSZ）**。每新出现一个做分配的 CUDA Stream（Compute Stream、CP 通信 Stream、FSDP Stream、乃至异步 Checkpoint 的 `staging_stream`），都会单独开出一个预留 $1.125 \times$ 显存的 VA 段。如果集群容器对进程虚拟地址空间（`RLIMIT_AS`／VSZ）有限制，会直接触发 `[ExpandableSegmentVA]` 失败；而且单次请求大小不能跨越不同的 `ExpandableSegment`。

### 2.3 异步 Checkpoint：`DefaultStager`、`/dev/shm` 与 Host 幂次舍入

在 [06.04](../04-async-checkpoint-staging/README.md) 中，我们区分了异步 Checkpoint 的**暂存（staging）**与**持久化（persist）**两条完成边界。在长上下文训练（如 TorchTitan `async_with_pinned_mem` + `AsyncCheckpointerType.PROCESS`）里，它还会反过来冲击设备与主机双端内存：
- **Device 端**：在调用 `dcp.async_save` 前必须同步等待当前计算流（`staging_stream.wait_stream(current_stream())`），同时显式调用 `GarbageCollector.collect()` 清理滞留循环引用，否则 D2H 拷贝会和迟迟不释放的 CP 临时块抢占物理显存；
- **Host 端**：`DefaultStager`（[staging.py](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/checkpoint/staging.py#L133-L250)）同时开启 `pin_memory=True` 与 `share_memory=True`，把大于 `pin_memory_min_bytes`（默认 `5 B`）的张量复制到锁页共享内存（`/dev/shm`）供后台子进程序列化写盘。
- **隐藏的 2 倍放大器**：PyTorch Host Pinned Allocator 默认把每个 pinned 分配**向上舍入到 2 的整数次幂**！一个 `260 MiB` 的分片会被向上舍入到 `512 MiB`，白白浪费 `252 MiB` 锁页物理内存与 `/dev/shm` 配额；如果再叠加 `CPU-Offloaded Adam Moments` 或存储变慢引起的并发背压，主机内存立刻失控。

---

## 3. 用具体例子走一遍：算清设备、虚拟地址与主机三本账

下面的数字全部由本节配套验证脚本 [run_answers.py](code/run_answers.py) 计算并核对（原始导出见 [results.json](evidence/runs/cpu/results.json)）。

### 3.1 图解三层耦合机制

```mermaid
flowchart TB
  subgraph CP["1. 长上下文 CP（Ulysses x Ring / USP）"]
    direction TB
    U["Ulysses 组（机内高带宽）<br/>AllToAll 换头/序列<br/>GQA 时复制 KV 头（kv_repeat_factor）"]
    R["Ring / AllGather-KV 组（跨机）<br/>HeadTail 对称重排均衡因果负载<br/>双缓冲 K/V 或全长 K/V 缓冲"]
    U --> TBUF["每层瞬态大块分配/释放<br/>（数十至数百 MiB，与长寿命参数交错）"]
    R --> TBUF
  end

  subgraph VMM["2. CUDA expandable_segments（20 MiB VMM 页）"]
    direction TB
    VA["每 Stream 独立 VA 预留<br/>约 1.125 × totalGlobalMem<br/>多 Stream 乘数放大 VSZ"]
    PG["物理映射按 20 MiB 句柄粒<br/>小碎片或延迟释放块跨页钉死<br/>整页不可 cuMemUnmap"]
    GC["GarbageCollector.collect()<br/>打破引用循环，释放滞留块"]
    TBUF --> PG
    GC --> PG
  end

  subgraph CKPT["3. 异步 Checkpoint（DefaultStager + DCP）"]
    direction TB
    ST["staging_stream 等待训练流<br/>D2H 拷贝至 Pinned /dev/shm 缓冲<br/>StateDictStager 弱引用复用"]
    RND["Host Pinned 默认 2 的幂次舍入<br/>无 threshold 时 260 MiB → 512 MiB<br/>pinned_max_round_threshold_mb=1 消除浪费"]
    BP["maybe_wait_for_saving()<br/>持久化慢于保存间隔时产生背压<br/>阻塞下一次保存与 GC 节奏"]
    ST --> RND --> BP
  end

  VA -. "多一个 staging_stream 增加 VA 预留" .-> ST
  PG -. "显存高压或 GC 不及时阻塞 staging / OOM" .-> ST
  BP -. "Host RAM / /dev/shm 挤爆触发 Host OOM" .-> RND
```

图 1：长上下文 CP、`expandable_segments` 与异步 Checkpoint 在物理页、VA 预留与主机 Pinned 内存上的耦合路径（图源：[cp-allocator-async-ckpt-coupling.mmd](figures/cp-allocator-async-ckpt-coupling.mmd)）。

### 3.2 数字账本一：128K GQA 模型下 Ring vs Ulysses vs 2D USP

考虑 Llama3-8B 级参数：`seq_len = 131,072`、`batch_size = 1`、`hidden_dim = 4,096`、`num_q_heads = 32`、`num_kv_heads = 8`、`head_dim = 128`、`BF16 (2 B)`、`32` 层、`TP = 2`、`CP = 8`（每卡局部序列 `16,384` tokens）。对比三种 CP 切分方案的**单卡单步前向指标**：

| 切分方案 | KV 复制倍数 | 前向 Ulysses AllToAll 流量（单层／32 层） | 前向 Ring P2P 流量（单层／32 层） | Ulysses 瞬态缓冲 | Ring 双缓冲／AllGather-KV 缓冲 | 因果配对不均衡比（连续 → HeadTail） |
| --- | --- | --- | --- | --- | --- | --- |
| 纯 Ring（1 × 8） | 1× | 0 B | 224 MiB ／ 7.00 GiB | 0 B | 64 MiB ／ 256 MiB | 15.00× → **1.00×** |
| 纯 Ulysses（8 × 1） | **2×**（16 > 8） | 168 MiB ／ 5.25 GiB | 0 B | 192 MiB | 0 B | 1.00× → 1.00× |
| **USP 混合（4 × 2）** | **1×**（8 = 8） | 120 MiB ／ 3.75 GiB（走机内 NVLink） | 32 MiB ／ 1.00 GiB（仅 1 跳跨机 P2P） | 160 MiB | 64 MiB ／ 64 MiB | 3.00× → **1.00×** |

这里可以直接看出三个关键数字规律：
1. 纯 Ulysses（`8 × 1`）虽然消灭了 Ring P2P，但因为 `TP × CP_u = 16 > num_kv_heads = 8`，触发 `2×` KV 头复制，不仅把前向 AllToAll 流量从 `3.75 GiB` 抬高到 `5.25 GiB`，还把 Ulysses 瞬态工作缓冲抬到 `192 MiB`；
2. 改成 **`4 × 2` USP** 后，`TP × CP_u = 8 == num_kv_heads`，`kv_repeat_factor` 回到 `1×`，且最重的 `3.75 GiB` AllToAll 留在机内，跨机 Ring 只需做 `1` 次 P2P 交换（`1.00 GiB`）并用 HeadTail 把 `3.00×` 偏斜降到精确 `1.00×`；
3. 如果底层选 `AllGather-KV` 而不是分段 `Ring`，纯 `8` 卡下的 K/V 物化缓冲需要 `256 MiB`，而 `4 × 2` 混合仅需 `64 MiB`（与 `Ring` 双缓冲持平）。

### 3.3 数字账本二：20 MiB 物理页钉死与 `pinned_max_round_threshold_mb`

1. **VMM 物理页钉死算例**：假设某 Stream 预留 80 MiB VA（4 个 20 MiB 物理页）。先申请一个 38 MiB 的 CP `AllToAll` 瞬态缓冲 `cp_a2a_tmp`（映射到页 0、页 1，即 `[0, 40 MiB)`），紧接着申请一个 1 MiB 长寿命或延迟释放块 `sliver_keep`（落在页 1 内的 `[38, 39 MiB)`）。随后释放 `cp_a2a_tmp` 并执行 `unmap`：
   - 逻辑空闲总字节：`free_bytes = 39 MiB`（页 0 的 20 MiB 已被 `cuMemUnmap` 归还）；
   - 归还后实际占用：页 0 归还了 20 MiB，但页 1（20 MiB）因为包含 `sliver_keep` 的 `[38, 39 MiB)`，所以 `unmappable_bytes = 0`，有 **19 MiB（19,922,944 B）物理显存被 1 MiB 钉死（`pinned_by_sliver_bytes`）**；待 GC 触发释放 `sliver_keep` 并再次 `unmap` 后，`mapped_bytes` 与 `pinned_by_sliver_bytes` 才会双双归零；
   - 若系统同时有 3 个 CUDA Stream（Compute、CP Comm、Checkpoint `staging_stream`）各自按 80 MiB 预留 VA，当进程 VA 上限为 180 MiB 时，第 3 个 Stream 直接触发 `va_exhausted`（总预留 160 MiB 时就已撞顶）。
2. **Host Pinned 幂次舍入算例**：假设每卡保存的 `state_dict` 包含 16 个 260 MiB 张量、16 个 12 MiB 张量和 1 个 4 B 标量，总逻辑大小为 4,563,402,756 B（约 4.25 GiB），同时宿主机开启了 4 GiB 的 CPU-Offloaded 优化器状态，预算为 20 GiB Host RAM（或在更紧凑的 12 GiB 节点上）与 16 GiB `/dev/shm`：
   - **默认无阈值（1 个并发槽位 vs 背压 2 并发槽位）**：260 MiB 向上舍入到 512 MiB，12 MiB 向上舍入到 16 MiB，单份保存 Pinned 占 8,858,370,048 B（8.25 GiB），**舍入白白浪费 4.00 GiB（4,294,967,296 B）**，单槽位总主机峰值已达 **12.25 GiB**（13,153,337,348 B）；若上一轮保存尚未结束就并发占用 2 个槽位，`/dev/shm` 冲到 **16.50 GiB**（超出 16 GiB 限额），总 Host 占用冲到 **20.50 GiB**（超出 20 GiB 预算，触发 Host OOM）！
   - **开启 `pinned_max_round_threshold_mb:1` + 单槽位流控**：大于 1 MiB 的分片按精确字节分配，**舍入浪费降为 0 B**，单份 Pinned 与 `/dev/shm` 仅 **4.25 GiB**，加上 4 GiB 卸载状态总主机峰值仅 **8.25 GiB**，安全落回双项预算之内。

### 3.4 联合调度时序图

```mermaid
sequenceDiagram
  participant T as 训练主线程与 Compute Stream
  participant GC as GarbageCollector & VMM 池
  participant S as DefaultStager (staging_stream)
  participant W as 后台持久化进程 (DCP Process)

  Note over T,GC: 步骤 1..k：长上下文 CP 循环执行
  T->>GC: 申请 Ulysses AllToAll / Ring K/V 大缓冲
  Note over GC: 20 MiB 物理页按需 cuMemMap<br/>未回收循环引用将钉死整页 20 MiB
  T->>GC: step % gc_freq == 0 触发 GC
  GC-->>GC: 释放循环引用并允许 cuMemUnmap

  Note over T,W: 保存触发步（如 step 20）
  T->>W: maybe_wait_for_saving() 检查上轮是否落盘
  W-->>T: 若未完成则产生背压等待
  T->>GC: GarbageCollector.collect() 清理滞留块
  T->>S: staging_stream.wait_stream(compute_stream)
  S->>S: D2H 复制至 Pinned /dev/shm<br/>（受 pinned_max_round_threshold_mb=1 约束）
  par 计算与后台保存重叠
    T->>T: 继续第 21 步前向（不改写被 staging 的权重）
    Note over T,S: 若 staging 未完即需改写或下轮保存，<br/>maybe_wait_for_staging() 强制等待
  and
    S-->>W: staging_completion 完成，转交共享存储
    W->>W: 后台写盘并提交 .metadata
  end
```

图 2：周期 GC、`GarbageCollector.collect()`、`staging_stream` 同步等待与后台持久化重叠时序（图源：[expandable-unmap-and-staging-timeline.mmd](figures/expandable-unmap-and-staging-timeline.mmd)）。

---

## 4. 从原理走到当前代码

本节所有源码证据均基于本地实际拉取并固定 commit 的官方主干（对照最新稳定版说明见 [references.md](references.md)）：
- **`pytorch/pytorch` `main` @ `89bd66b2421a0b09c2278b281da9b8e84cfa9aa0`**（远端最新稳定 tag 为 `v2.16.0`；本机 `ai-infra` CPU 环境实测版本为 `PyTorch 2.15.0`）；
- **`pytorch/torchtitan` `main` @ `e57a7673ce03815fcf08097672f6d70590c522dc`**（最新 release tag 为 `v0.5.0`）。

### 4.1 长上下文 CP 的校验与 GQA KV 复制路径（回答第 2.1 节问题）

先看 TorchTitan 怎样阻止错误的 Ulysses 配置上线，又在什么条件下偷偷复制 KV 头：

1. **配置合法性校验**（[validation.py:352-379 @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L352-L379)）：当后端继承自 `Ulysses` 时，校验函数计算 `head_shard_degree = tp * cp`，强制要求 `n_heads % head_shard_degree == 0`；而对 `n_kv_heads`，除了整除路径外，专门为 `UlyssesInnerAttention` 开了一扇“允许被整除且能被 `tp` 整除”的后门（`head_shard_degree % n_kv_heads == 0 and n_kv_heads % tp == 0`）。并且明确禁止给 Ulysses 挂载因果负载均衡器（`context_parallel_load_balancer` 必须为 `None`，[validation.py:422-426](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L422-L426)）。
2. **前向复制与两次 AllToAll**（[cp_attention.py:506-543 @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L506-L543)）：在 `UlyssesInnerAttention.forward` 中，一旦 `num_kv_heads < cp_group.size()`，代码执行：
   ```python
   num_copies = cp_group.size() // num_kv_heads
   k_THK = k_THK.repeat_interleave(num_copies, dim=_HEAD_DIM)
   v_THV = v_THV.repeat_interleave(num_copies, dim=_HEAD_DIM)
   ```
   然后通过 `spmd.redistribute(..., src=spmd.S(_TOKEN_DIM), dst=spmd.S(_HEAD_DIM))` 将 Q、K、V 换为全序列、分头布局，调用局部 Attention 后再 `redistribute` 换回。
3. **与 NCCL 图注册的隐性冲突**（[distributed/utils.py:458-483 @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/utils.py#L458-L483)）：当检测模型中存在 `Ulysses.Config` 且 NCCL 版本低于 `2.32.3` 时，TorchTitan 会强制写入 `NCCL_GRAPH_REGISTER=0`，防止 NCCL 复用 Ulysses Graph 缓冲区的部分 IPC 导入句柄出错。
4. **Ring／HeadTail 对应关系**：PyTorch 原生 `_templated_ring_attention`（[_context_parallel/_attention.py @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L317-L490)）通过轮转器交换当前与下一块 K/V；TorchTitan 的 `HeadTailCPLoadBalancer`（[context_parallel.py:83-119 @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L83-L119)）则要求 `seq_len % (2 * cp_size) == 0`，使每个 rank 对称拿到首尾两段。**论文与实现差异**：USP 论文给出了单一融合的 `USP-Attn` 算法（Algorithm 1–2），而 TorchTitan 主干当前把 `Ulysses` 与 `AllGatherKV`（含 `HeadTail`/`PTRR`）作为独立后端配置。

### 4.2 `expandable_segments` 怎样预留 VA、填充空洞与解绑物理页（回答第 2.2 节问题）

沿 [CUDACachingAllocator.cpp @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/c10/cuda/CUDACachingAllocator.cpp) 追踪四个关键动作：

1. **Stream 级 VA 预留**：`growableReserveBytes`（`L437-476`）默认计算 `prop.totalGlobalMem + prop.totalGlobalMem / 8`（即 `1.125×` 单卡物理显存），再由 `ExpandableSegment` 构造函数（`L495-589`）调用 `cuMemAddressReserve` 预留虚拟地址。若进程 VA 耗尽，源码 `L534-547` 会直接打出 `[ExpandableSegmentVA]` 诊断日志，提示通过 `expandable_segments_reserve` 或减少 CUDA Stream 数来降低 VSZ 占用。
2. **低地址优先寻找空洞并按页映射**：`find_expandable_block`（`L3981-4039`）按地址有序遍历 `pool->unmapped`，如果某块的前驱 `c->prev` 也是可分配空闲块则从前驱开始合并查找，保证**先填补低地址被 unmap 的空洞**。注意 `L4027-4031` 的硬约束：如果单次请求的 `size` 超过了单段预留 `es->size()`，直接返回 `nullptr` 报 OOM（单个分配不能跨越两个 `ExpandableSegment`）。找到目标后，`map_block`（`L4041-4100`）调用 `ExpandableSegment::map`（`L599-690`）按 `2 MiB`（`kSmallBuffer`）或 `20 MiB`（`large_segment_size`）循环执行 `cuMemCreate` 与 `mapAndSetAccess`，并立即 `try_merge_blocks` 合并左右邻接空闲块。
3. **跨整页解绑与切片归还**：当释放块或遇到 OOM 重试路径（`L2045-2066` 调用 `release_available_cached_blocks` / `release_cached_blocks`）时，`release_blocks`（`L5076-5100`）收集 `expandable_segment_` 块交给 `unmap_block`（`L4998-5075`）。`ExpandableSegment::unmap`（`L695-704`）用 `segmentRight(range.ptr)` 和 `segmentLeft(range.ptr + range.size)` 向内收缩到完整物理页边界，再把前后未满一整页的残余拆成 `before_free` 与 `after_free` 留在 `pool->blocks`，只对中间完整空闲页执行 `cuMemUnmap` 并把未映射段放回 `pool->unmapped`。
4. **已知限制**：IPC 跨进程共享（如多进程 DataLoader 或某些旧版 KV-Connector）受限（`CUDACachingAllocator.cpp:426-432, 717-848`，TorchTitan 在 RL/XPU 路径中明确会设 `expandable_segments:False`）。

### 4.3 异步 Checkpoint 的流同步、GC 配合与 Pinned 舍入（回答第 2.3 节问题）

沿 [TorchTitan dcp.py @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/components/checkpointer/dcp.py) 与 [PyTorch DCP @ 89bd66b2](https://github.com/pytorch/pytorch/blob/89bd66b2421a0b09c2278b281da9b8e84cfa9aa0/torch/distributed/checkpoint/_state_dict_stager.py) 追踪完整保存边界：

1. **三段耦合控制流**（`dcp.py:426-488`）：
   - 先调用 `self.maybe_wait_for_saving()` 等待上一轮异步保存完成，防止并发积压挤爆主机内存与磁盘；
   - 在 `ASYNC_WITH_PINNED_MEM` 与 `ASYNC` 模式下，提交保存前都会**显式调用 `GarbageCollector.collect()`**（`dcp.py:447, 477`），原因正是 TorchTitan 默认通过 `gc.disable()`（`garbage_collector.py:46`）关闭了 Python 自动循环引用垃圾回收，如果不趁此时清理滞留张量，长上下文产生的 Python 循环引用会钉住设备 `20 MiB` 物理页与 Host 缓存；
   - 接着在 `ASYNC_WITH_PINNED_MEM` 中调用 `staging_stream.wait_stream(torch.accelerator.current_stream())`（`dcp.py:460-462`），确保计算流上的优化器更新彻底落定后再开始异步 D2H 拷贝，返回 `AsyncSaveResponse(staging_completion, upload_completion)`（`state_dict_saver.py:384-386`）。
2. **`StateDictStager` 的存储去重与缓存复用**（`_state_dict_stager.py:128-238`）：`StateDictStager` 使用 `WeakIdKeyDictionary` 将源 GPU `UntypedStorage` 映射到可复用的 CPU Pinned Shared Storage（`type(storage)._new_shared(..., device="cpu")` + `pin_memory_utils.pin_memory`），既避免 FSDP/别名张量重复拷贝，又在下一次保存时原地 `cached_storage.copy_(storage, non_blocking=True)` 复用主机缓冲区。
3. **Host Pinned 幂次舍入控制**（[CPU_OFFLOADED_MOMENTS.md:16-24 @ e57a7673](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/components/optim/CPU_OFFLOADED_MOMENTS.md#L16-L24)）：默认情况下 Host Pinned Allocator 会把分配大小向上取整到 2 的幂次；在 `PYTORCH_ALLOC_CONF` 中追加 **`pinned_max_round_threshold_mb:1`** 后，超过 `1 MB` 的 Pinned 分配按精确大小申请，从而消除大张量分片高达近 `2×` 的 Host 内存虚高。

---

## 5. 工程上怎样选择与验证？

### 5.1 联合调优决策矩阵与四道约束方程

一次长上下文训练配置必须同时满足下面四条不等式（模型均以每卡口径核算，未计算驱动与 NCCL 内部私有缓冲区，真卡部署需保留余量）：

1. **Device 物理显存边界**：
   $$\text{ceil}_{20\text{ MiB}}\Big(M_{\text{base}} + M_{\text{CP\_peak}} + M_{\text{leaked\_before\_gc}}\Big) \le M_{\text{HBM\_budget}}$$
2. **Device 虚拟地址（VA）边界**：
   $$N_{\text{active\_streams}} \times R_{\text{stream\_reserve}} \le \text{VSZ}_{\text{budget}}$$
3. **Host Pinned 与 `/dev/shm` 边界**：
   $$M_{\text{offloaded\_moments}} + k_{\text{inflight}} \times \sum_{i} \text{round\_host}(s_i) \le M_{\text{host\_budget}},\qquad k_{\text{inflight}} \times M_{\text{shm\_per\_save}} \le M_{\text{shm\_budget}}$$
4. **端到端时间与背压边界**：当保存周期内的计算时间 $A = k_{\text{interval}} \cdot t_{\text{step}}$ 小于后台持久化时间 $t_{\text{persist}}$ 时，即便开了异步保存，下一次触发仍会在 `maybe_wait_for_saving()` 产生 $t_{\text{persist}} - A$ 的背压停顿。

工程落地建议组合：

| 问题现象 | 首选联合调优动作 | 收益来源 | 适用条件与代价 |
| --- | --- | --- | --- |
| GQA 模型开纯 Ulysses 后流量与瞬态缓冲翻倍 | 切为 **USP 2D 混合**（`P_u` 不超过机内卡数与 `n_kv_heads`，余下交给 `P_r` + `HeadTail`） | 消除 `kv_repeat_factor` 放大，把 `AllToAll` 锁在机内 NVLink | 需满足 `seq_len % (2 * P_r * P_u) == 0`；增加少量跨机 P2P 步数 |
| 开启 `expandable_segments` 仍周期性逼近 HBM 上限 | 调小 **`gc_freq`**（如从 50 降至 5—10），且确保保存前触发 `GarbageCollector.collect()` | 打破引用循环，释放跨 20 MiB 句柄的残余小块，使整页可 `cuMemUnmap` | 每次全量 `gc.collect` 带来数十至数百毫秒 CPU 停顿，不宜每步强跑（除非 debug 模式） |
| 报 `[ExpandableSegmentVA]` 或跨进程 IPC 报错 | 限制并发 CUDA Stream 数／调低 `expandable_segments_reserve`；需 IPC 共享处切回 `False` | 按比例缩减多 Stream VA 乘数；避免 `cuMemMap` 与旧 IPC 句柄冲突 | 过低的单段 `reserve` 会使超出该大小的超大张量无法分配 |
| 异步 Checkpoint 触发 Host OOM 或 `/dev/shm` 爆满 | 配置 **`pinned_max_round_threshold_mb:1`**，控制 `concurrent_inflight_saves=1` 与 `DefaultStager` 缓存复用 | 消除 2 的幂次舍入（可砍半大张量 Pinned 占用），把共享内存封顶在 `1×` | `> 1 MB` 非幂次精确分配在频繁变尺寸释放下可能略降 Host 缓存复用率 |
| 40 步联合调度仿真对照（[results.json](evidence/runs/cpu/results.json)，`80 GiB` HBM／`12 GiB` Host 预算） | 从 `sync + gc_freq=50 + 默认幂次舍入` 调优为 `async_with_pinned_mem + gc_freq=10 + threshold=1` | 端到端耗时 `95.0 s → 87.5 s`（保存重叠率 `50%`），Device 峰值 `81.88 GiB → 78.95 GiB`（过 80 GiB 线），Host 峰值 `12.25 GiB → 8.25 GiB`（过 12 GiB 线） | 耗时与设备/主机峰值为本节解析调度模型结果，真卡仍需按 §5.2 验收 |

### 5.2 本机已执行的 PyTorch CPU 验证与真卡实测边界

1. **本机 CPU 实测（`PyTorch 2.15.0 CPU`）**：[run_answers.py](code/run_answers.py) 在真实 PyTorch 张量上验证了三项核心行为（[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)）：
   - `CP = 4, H_kv = 2` 时按 TorchTitan `repeat_interleave(2)` 规则执行 Ulysses `AllToAll` 与单机因果 Attention 最大绝对误差为 **`0.000e+00`**；
   - `CP = 4` 下按 `HeadTail` 折叠重排执行分段 Online Softmax 合并，与单机参考输出最大绝对误差为 **`4.768e-07`**；
   - 调用真实 `torch.distributed.checkpoint._state_dict_stager.StateDictStager` 对含共享 `UntypedStorage` 别名的字典暂存后，执行 `base_weight.add_(100.0)` 原地修改，实测验证 `stager_shared_storage_preserved = True` 且 `stager_isolated_from_mutation = True`。
2. **未在真卡实测的边界**：本机无 NVIDIA Hopper/Blackwell GPU、CUDA Driver VMM 与多机 RDMA 集群，因此 `cuMemMap`/`cuMemUnmap` 毫秒级内核耗时、`NCCL_GRAPH_REGISTER=0` 对吞吐的影响、CUDA Stream 真实跨流 `recordStream` 延迟释放、以及 `pin_memory=True` DMA 带宽竞争**均未在真卡上实测**。上表中的 `95.0 s → 87.5 s` 与 `81.88 GiB → 78.95 GiB` 属于**基于源码契约的确定性理论／仿真核算**，上集群后须采集 `torch.cuda.memory_snapshot()`、`torch.cuda.host_memory_stats()`、`df -h /dev/shm` 与多 rank Profiler 时间轴（参考 [06.05](../05-training-profiler-timeline/README.md)）复核。

---

## 6. 代码练习

本节练习的起始模板、完整实现、单元测试与说明文档均保存在 [code/](code/README.md)。核心算法全部使用 Python 标准库编写，无需 GPU 即可在 Python 3.9+ 下运行并通过单元测试。

### 练习一：建立 USP 切分与 `expandable_segments` 物理页对齐碎片模型

1. **目标**：实现 [exercises.py](code/exercises.py) 中的 `plan_usp_parallelism` 与 `simulate_expandable_pool`。
2. **输入与输出**：
   - `plan_usp_parallelism(cfg: UspModelConfig) -> UspAnalysisResult`：校验 `seq_len`、`num_q_heads`、`num_kv_heads` 与 `tp_degree * cp_ulysses` 的整除与复制规则；计算 `kv_repeat_factor`、Ulysses 前向 `AllToAll` 流量与瞬态缓冲、Ring 前向 P2P 流量与双缓冲/`AllGatherKV` 缓冲、以及连续切分 vs `HeadTail` 重排的因果负载不均衡比。
   - `simulate_expandable_pool(events, page_size_bytes, stream_reserve_bytes, total_va_budget_bytes, physical_hbm_budget_bytes) -> PoolSnapshot`：按每个 `stream_id` 独立预留 `stream_reserve_bytes` 的虚拟地址，使用低地址优先匹配与 `page_size_bytes`（默认 `20 MiB`）粒度映射物理页；支持 `deferred=True` 延迟释放钉住物理页、`unmap` 仅解绑完全空闲物理页并报告 `pinned_by_sliver_bytes`、`va_reserved_bytes` 与 `oom_reason`（`"va_exhausted"`、`"exceeds_stream_reserve"`、`"physical_hbm_oom"` 等）。
3. **验收条件**：在 `code/` 的上一级目录运行 `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v`，通过 `test_usp_parallelism_and_kv_replication` 与 `test_expandable_pool_sliver_pinning_and_va_limits`。

<details>
<summary>详解与参考答案</summary>

- **解题思路**：
  1. **USP 约束与通信推导**：先按 TorchTitan `validation.py:352-379` 判定 `kv_repeat_factor`（整除时为 `1`，若 `num_kv_heads < tp * cp_ulysses` 且满足 `num_kv_heads % tp == 0` 及 `(tp * cp_ulysses) % num_kv_heads == 0` 时等于 `(tp * cp_ulysses) // num_kv_heads`）。Ulysses 组内 `AllToAll` 对 `Q, K_rep, V_rep, O` 四张量各传 `(P_u - 1) / P_u` 的字节；Ring 组内传 `P_r - 1` 次 `(K, V)` 块，`HeadTail` 折叠重排把第 `r` 块与第 `2P_r - 1 - r` 块配对，使各 rank 有效因果配对总和完全相等（不均衡比 `1.0`）。
  2. **VMM 页级映射与钉死**：为每个首次出现的 `stream_id` 分配一个 `_StreamExpandableSegment`，分配时优先找最低地址空闲区间并向上标记所需物理页；遇到物理预算不足时主动对所有 segment 调用 `unmap_free_pages()` 重试。`unmappable_pages()` 只返回与所有 `allocated` 和 `deferred` 块**零重叠**的已映射页，从而精确算出 `pinned_by_sliver_bytes = mapped_bytes - active_bytes - unmappable_bytes`。
- **完整代码**：[answers.py](code/answers.py)
- **运行命令与实测结果**：
  - `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v`（Python 3.12.16，退出码 `0`，`Ran 5 tests OK`，日志见 [unittest.txt](evidence/runs/unittest.txt)）。
  - `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s code -p "test_*.py" -v`（Python 3.9.6 无 PyTorch，退出码 `0`，`Ran 5 tests OK`，日志见 [unittest-syspython.txt](evidence/runs/unittest-syspython.txt)）。
- **常见错误**：（1）忘记 `deferred=True` 块虽然不计入 `allocated_bytes`，但仍计入 `active_bytes` 并阻止所属 20 MiB 页被 `unmap`；（2）只按 `page_size` 向上取整总大小，却没有模拟“高地址 1 MiB 残余钉住第 1 页导致低地址释放后该页仍不可回收”的跨页几何关系。

</details>

### 练习二：主机 Pinned 幂次舍入审计与多步联合峰值调度

1. **目标**：实现 [exercises.py](code/exercises.py) 中的 `analyze_host_pinned_memory` 与 `simulate_joint_cp_ckpt_schedule`。
2. **输入与输出**：
   - `analyze_host_pinned_memory(cfg: HostPinnedConfig) -> HostMemoryAudit`：对每个分片，若大小 `< pin_memory_min_bytes`（默认 `5 B`）则跳过 pinning；否则在未设置 `pinned_max_round_threshold_mb` 或大小不超过阈值时向上舍入至 2 的幂次，超过阈值则按精确大小计入；结合 `share_memory`、`concurrent_inflight_saves` 与 `cpu_offloaded_moments_bytes` 判断 `exceeds_host_ram` 与 `exceeds_shm`。
   - `simulate_joint_cp_ckpt_schedule(cfg: JointScheduleConfig) -> JointScheduleReport`：模拟 `total_steps` 训练步与 `save_interval` 周期保存（含最后一步同步落盘）。统计未到 `gc_freq` 前每步累加的 `leaked_cycle_bytes_per_step` 按 `20 MiB` 页向上取整后的设备物理峰值 `peak_device_mapped_bytes`、三种 `async_mode` 下的 `maybe_wait_for_saving`／`staging` 背压停顿、退出前 `drain_s` 与 `overlap_ratio`。
3. **验收条件**：运行上述 `unittest` 全部通过 `test_host_pinned_rounding_and_joint_schedule` 与 `test_validation_guards_and_py39_type_hints`，并用 `python3 code/run_answers.py --output-dir evidence/runs/cpu` 核对 `results.json`。

<details>
<summary>详解与参考答案</summary>

- **解题思路**：
  1. **Pinned 幂次舍入审计**：严格区分小于 `pin_memory_min_bytes` 的可分页小标量与进入 Host Pinned Pool 的大分片。设定 `pinned_max_round_threshold_mb=1` 后，所有 `> 1 MiB` 分片（如 `260 MiB`、`12 MiB`）不再向上舍入到 `512 MiB` 和 `16 MiB`，将本例舍入浪费从 `4.00 GiB` 直接归零。
  2. **联合时间线与 GC 协同**：在 `async_with_pinned_mem` 下，后台 `staging` 可与下一训练步的前向／反向计算重叠，但必须在修改权重或下一轮保存前满足同步边界；而周期 `gc_freq` 与保存前 `GarbageCollector.collect()` 共同决定每步滞留循环引用最多跨过多少个 `20 MiB` 物理页，从而把原本在第 19 步就会突破 80 GiB 的 `81.88 GiB` 物理映射峰值拉回 `78.95 GiB`。
- **完整代码**：[answers.py](code/answers.py) 与 [run_answers.py](code/run_answers.py)
- **实测输出**：`results.json` 中 `untuned_sync_gc50`（`device_oom=True, host_oom=True, total_wall_s=95.0`）与 `tuned_async_pinned_gc10`（`device_oom=False, host_oom=False, total_wall_s=87.5, overlap_ratio=0.5`）对比完整可复现（见 [cli.txt](evidence/runs/cli.txt) 与 [results.json](evidence/runs/cpu/results.json)）。
- **常见错误**：（1）在 `HostMemoryAudit` 中把 `/dev/shm` 独立于 Host RAM 计算，忽略 Linux tmpfs 共享内存同时占用物理内存；（2）忘记异步模式下最后一步通常同步落盘（如 TorchTitan `_save_last_step`），或把计算与持久化阶段未等待的 `drain_s` 漏算进端到端 `total_wall_s`。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 开了 `expandable_segments:True` 后，为什么 `free` 还有好几个 GiB 依然可能 OOM 或物理页降不下去？ | 首先 `CUmemGenericAllocationHandle` 以 20 MiB（large pool）为单位映射且不可拆分，只要页内哪怕有 1 MiB 活跃块或跨 stream `deferred_free` 块，整页 20 MiB 就无法 `cuMemUnmap`；其次关闭自动 GC 后循环引用张量会滞留到 `gc_freq`，持续钉死物理页；此外单个分配请求也不能跨 segment 预留上限。 |
| 实现分析 | 在 GQA 模型（比如 8 个 KV 头）上，为什么把纯 Ulysses `CP = 8` 与 `TP = 2` 混用会悄悄吃掉更多显存和带宽？怎么用源码验证？ | 当 `TP × CP_u = 16 > n_kv_heads = 8` 时，TorchTitan `UlyssesInnerAttention.forward`（`cp_attention.py:518-524`）会在 `AllToAll` 前对 K、V 调用 `repeat_interleave(2, dim=1)` 复制 KV 头，把 K/V 通信量和瞬态工作缓冲同时放大 2 倍；同时 `validation.py:422-426` 禁止给 Ulysses 挂因果负载均衡器。 |
| 方案选择 | 256K 上下文、多机 NVLink+RoCE 集群，同时要开 `async_with_pinned_mem` 保存 100B 模型分片，CP 和内存参数该怎么组合？ | 采用 2D USP：把 `P_u` 限制在机内且使 `TP × P_u <= n_kv_heads`（零 KV 复制），跨机用 `P_r` 配合 `HeadTail`（序列须被 `2 * P_r * P_u` 整除）；设 `PYTORCH_ALLOC_CONF="expandable_segments:True,pinned_max_round_threshold_mb:1"` 消除主机 2 的幂次膨胀；适度缩短 `gc_freq` 并保持保存周期大于持久化时间以防背压堆叠 `/dev/shm`。 |
| 排障验证 | 线上报 `[ExpandableSegmentVA]` 错误或保存步进程突然被 Linux OOM-Killer 杀掉，怎么一步步定位？ | 前者先查日志里的 `live expandable segment(s)` 数量与活跃 CUDA Stream 数（含 `staging_stream`、通信流），核查容器 `RLIMIT_AS` 并按需收紧 `expandable_segments_reserve`；后者立刻比对 `torch.cuda.host_memory_stats()` 中 `allocated` 与 `reserved` 差值及 `df -h /dev/shm`，确认是否未设 `pinned_max_round_threshold_mb:1` 导致 2 的幂次翻倍，或因 `maybe_wait_for_saving`／残留共享句柄撑爆 tmpfs。 |

---

## 8. 适用范围与延伸

- **教学简化与边界**：
  - 本节练习的 `ExpandableSegmentPool` 与联合调度器使用确定性 CPU 模型，假设每个 Stream 对应单个 VA 段、CP 瞬态峰值在单步内发生，未模拟多卡真实 RDMA 拥塞、CUDA Kernel 启动抖动与 `recordStream` 异步事件真实耗时；
  - 真实 GPU 性能与内存收益须在目标加速卡与集群上通过 `torch.cuda.memory_snapshot()`、`torch.cuda.host_memory_stats()` 及多 rank Profiler trace 实测验收。
- **常见误区**：
  - 误区一：认为 `expandable_segments:True` 可以彻底消灭一切碎片（忽略 20 MiB 句柄不可拆分与多 Stream VSZ 乘法）；
  - 误区二：认为异步 Checkpoint 只增加磁盘 I/O（忽略 `DefaultStager` 的 `/dev/shm`、Pinned 2 的幂次舍入翻倍，以及额外 `staging_stream` 对设备 VA 预留的占用）。
- **前置与延伸阅读**：前置可复读 [03.03 CUDA caching allocator](../../03-compiler-runtime-and-memory/03-cuda-caching-allocator/README.md)、[05.06 Context Parallel](../../05-distributed-parallelism/06-context-parallel-attention/README.md) 与 [06.04 异步 checkpoint](../04-async-checkpoint-staging/README.md)；若需将此联合调优方法推广到集群节点级慢卡排查与存储条带对齐，可延伸阅读 [12.02 慢卡与 NCCL Hang](../../12-cluster-reliability-and-scheduling/02-straggler-detection-nccl-hang-flight-recorder/README.md) 与 [13.04 并行存储 Checkpoint I/O](../../13-storage-and-kv-offload/04-checkpoint-parallel-storage-io/README.md)。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
