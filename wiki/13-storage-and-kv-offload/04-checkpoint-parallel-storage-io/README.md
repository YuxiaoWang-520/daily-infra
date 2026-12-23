---
title: "大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？"
date: "2026-12-10"
timezone: "Asia/Shanghai"
status: published
chapter: "13-storage-and-kv-offload"
section: "04"
article_id: "13.04"
topics: [Checkpoint I/O, Lustre, CPFS, DeepSeek 3FS, USRBIO, Object Storage, Multipart Upload, Tail Latency, PyTorch DCP, ByteCheckpoint]
prerequisites: ["06.03", "06.04", "12.03", "13.01"]
source_checked_at: "2026-12-10T11:03:00+08:00，固定 pytorch/pytorch (4892050d)、ByteDance-Seed/ByteCheckpoint (6f00167c)、NVIDIA/Megatron-LM (1a82f514)、deepseek-ai/3FS (e23f2af4) 与 ByteCheckpoint (arXiv:2407.20143) / Fire-Flyer AI-HPC (arXiv:2408.14158)"
---

# 大规模 Checkpoint 与并行文件系统（Lustre／CPFS／3FS／对象存储）：条带对齐、异步刷盘与尾延迟怎样建模？

<!-- textbook-nav -->
> 所属章节：[第 13 章：AI 存储系统与分级 KV Offload](../README.md) ｜ 本节编号：`13.04` ｜ 发布日期：`2026-12-10`
> 上一节：[13.03 训练数据集分布式缓存](../03-training-dataset-distributed-cache/README.md) ｜ 下一节：[13.05 分布式 KV 池与 Agentic 沙箱全局编排](../05-distributed-kv-agent-sandbox-orchestration/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：在千卡至万卡同步训练中，单次保存数十 TiB Checkpoint 的成败取决于存储底层与并行布局的四个协同点：**① 消解元数据风暴与未对齐锁冲突**——PyTorch DCP／ByteCheckpoint 通过 `single_file_per_rank=True` 按 LPT 贪心分桶把每个 Rank 的零散张量聚合成少数顺序大文件，并在 Lustre／CPFS 下对单进程私有文件采用 `stripe_count=1`（或在共享大文件下严格对齐 `stripe_size` 倍数）消除 **LDLM 范围锁乒乓**；**② 消除张量视图写放大与 DP 写入倾斜**——复制子切片前必须校验 `tensor.nbytes != tensor.untyped_storage().nbytes()` 并克隆，否则视图会把整块底层 Storage 写入磁盘；跨数据并行副本需采用 **Worst-Fit 贪心去重**而非全丢给 Rank 0；**③ 针对存储后端匹配异步协议栈**——对象存储（S3／OSS）必须满足单 Part `5 MiB`—`5 GiB`、总计 $\le 10{,}000$ 片的硬上限并靠哈希前缀打散避开单分区 `3,500 PUT/s` 限流；DeepSeek 3FS 则通过共享内存环 **USRBIO** 绕开内核 FUSE 自旋锁与同文件并发写限制，以 `PioV::chunkIo` + CRAQ 链式并发达到单节点 `> 10 GiB/s`；**④ 用极值统计约束异步背压与 ETTR**——因为全局提交点（`.metadata.tmp` 经 `os.fsync()` + `rename()` 原子生效）必须等待最慢 Rank（$T_{\text{save}} = \max_{r} T_r$），集群规模一放大，哪怕 `1%` 的慢盘／拥塞抖动也会把中位保存时间拉到单 Rank 长尾区，一旦超过保存周期就会引发异步背压阻塞并直接压垮集群有效训练时间（ETTR）。

前置阅读：[06.03 训练 Checkpoint 一致性恢复](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md)、[06.04 异步 Checkpoint 暂存与重叠](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md)、[12.03 弹性容错与 ETTR／Goodput](../../12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md)、[13.01 分级 KV Cache 卸载](../01-tiered-kv-cache-offloading/README.md)。练习入口：[code/README.md](code/README.md)。

---

## 1. 从一个真实场景开始

在 [06.03](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md) 中我们弄清了恢复一致性必须包含模型、优化器、RNG 与数据游标，在 [06.04](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 中我们算过异步暂存如何把 GPU 阻塞窗口压缩到亚秒级，在 [12.03](../../12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md) 中我们推导出万卡集群的 ETTR 高度依赖单次保存与加载耗时。

现在你把一个 **`1,024` 卡（`128` 台 8 卡节点）大模型预训练作业**接上生产存储：去重后每张卡需要保存 **`8 GiB`** 状态（总 Checkpoint 约 **`8 TiB`**），计划每 **`5` 分钟（`300 s`）** 存一次盘，存储集群聚合写入上限是 **`200 GB/s`**。按最直觉的算术，“`8 TiB / 200 GB/s ≈ 44 s` 就能存完”，可真跑起来却连续撞上三件反直觉的事：

- **现象 A（拆小文件并发反而暴跌）**：为了让所有存储节点一起写，团队把 `single_file_per_rank` 设为 `False`（每个参数张量写一个独立文件），或者把一个共享 Checkpoint 文件在 Lustre 上设了大条带并让所有 Rank 同时追加写。结果 MDS（元数据服务器）被数十万次 `open/close` 打满，或者多个 Rank 撞在同一 OST（Object Storage Target）的锁范围里互相抢锁，总吞吐直接掉到理论值的零头。
- **现象 B（异步存盘越存越慢，最后还是卡住 GPU）**：明明开了 `async_save` 把 GPU 状态拷进了 Host DRAM，可监控显示每次保存的中位时间居然飙到 `175–353 s`，而且 Rank 0 经常比其他卡晚收尾好几分钟。一旦 `T_save` 超过 `300 s` 周期，下一次保存为了保护暂存缓冲不得不挂起主训练循环，异步退化成同步阻塞！
- **现象 C（换到 3FS 或对象存储又踩新坑）**：同一套代码切到 3FS 普通 FUSE 挂载，发现单文件写死活跑不满 RDMA 带宽；切到 S3／OSS 对象存储，上百 GB 大文件按 `4 MiB` 切分立刻报错，把所有 Rank 往 `ckpt/step_1000/` 单前缀猛灌又连续触发 `503 Slow Down` 重试。

这些工程困局汇聚成第 13 章收官节唯一的主问题：**在 Lustre／CPFS、DeepSeek 3FS 与对象存储上持久化 TB 级 Checkpoint 时，文件布局与条带对齐、张量切片写放大、DP 负载去重均衡与集群尾延迟分别如何影响总保存时间与 ETTR，工程上应当怎样建模和选型？**

---

## 2. 先补齐必要基础

### 2.1 从最小数字开始：为什么“大家都写同一个文件”会抢锁？

先定义几个最基础的存储术语（假设读者此前只用过本地单盘文件系统）：

- **并行文件系统（Parallel File System，如 Lustre／阿里云 CPFS）** 把“找文件在哪”和“读写数据字节”拆成两类服务：**MDS（Metadata Server，元数据服务器）** 负责目录树、权限、文件大小与布局位置；**OSS（Object Storage Server，对象存储服务器）** 挂载真正存数据的物理盘，每块物理逻辑卷叫一个 **OST（Object Storage Target）**。
- **条带化（Striping）** 把一个逻辑大文件按固定步长 **`stripe_size`**（单位字节，Lustre 手册常见默认 `1 MiB` 或 `4 MiB`）轮流切块放到 **`stripe_count`** 个不同的 OST 上。这样单个大文件才能吃满多块盘的总带宽。
- **LDLM 范围锁（Lustre Distributed Lock Manager Extent Lock）**：为了保证多台机器并发读写同一个文件时不产生脏数据，Lustre 每个 OST 会为自己保管的字节范围维护分布式范围锁。如果两台机器写同一段字节（或落进同一个锁覆盖范围），后到的机器必须等前一台撤销并交还锁——这种来回抢锁称为**锁乒乓（Lock Ping-Pong / False Sharing）**。

现在用一个能数清楚的小例子走一遍。假设一个 Lustre 目录配有 `stripe_size = 4 MiB`、`stripe_count = 4`（数据依次轮转落到 `OST0`、`OST1`、`OST2`、`OST3`）：

- Stripe 0（`0 – 4 MiB`）在 `OST0`
- Stripe 1（`4 – 8 MiB`）在 `OST1`
- Stripe 2（`8 – 12 MiB`）在 `OST2`
- Stripe 3（`12 – 16 MiB`）在 `OST3`

如果 `4` 个训练 Rank（Rank 0–3）合写**同一个共享文件**，每个 Rank 写 **`3 MiB`**，起始偏移依次为 `0`、`3`、`6`、`9 MiB`：

- Rank 0 写 `[0, 3 MiB)`：全部落在 Stripe 0（`OST0`）。
- Rank 1 写 `[3, 6 MiB)`：前 `1 MiB` 落在 **Stripe 0（`OST0`）**，后 `2 MiB` 跨界落到 **Stripe 1（`OST1`）**！
- Rank 2 写 `[6, 9 MiB)`：前 `2 MiB` 落在 **Stripe 1（`OST1`）**，后 `1 MiB` 跨界落到 **Stripe 2（`OST2`）**！
- Rank 3 写 `[9, 12 MiB)`：全部落在 **Stripe 2（`OST2`）**，而 `OST3` 居然写入 `0` 字节！

数一数后果：明明 4 个 Rank 写的字节区间互不重叠，却产生了 **`2` 次跨条带边界拆分**，并且让 `(Rank 0, Rank 1)` 在 Stripe 0、`(Rank 1, Rank 2)` 在 Stripe 1、`(Rank 2, Rank 3)` 在 Stripe 2 上各自撞在同一个 OST 锁域里，触发 **`3` 对 LDLM 范围锁冲突**！

> **初学者最容易误解的具体问题（一）：既然共享文件会抢锁，那把 `single_file_per_rank` 设为 `False`（每张张量写一个独立文件），再把目录的 `stripe_count` 设成 `-1`（全集群所有 OST 打散），是不是既不抢锁又能把全集群磁盘吃满？**
>
> **恰恰相反，这会同时踩爆两个坑！**
> 1. **小文件元数据风暴**：一个 70B 大模型每张卡有数百到上千个 `WriteItem`（参数、一阶矩、二阶矩、缩放因子）。`4,096` 张卡如果每张张量建一个文件，单次保存就要在 MDS 上执行数百万次 `create + open + write + fsync + close` RPC，远超单 MDS 处理能力。PyTorch DCP 默认 `single_file_per_rank=True`，就是把一个 Rank 的数百张张量按大小分桶合并进极少数 `.distcp` 文件中。
> 2. **私有文件过度条带化的跨节点代价**：Lustre 官方手册明确建议 **file-per-process（一进程一文件）模式应设 `stripe_count = 1`**。因为只要集群有上千个 Rank 同时各自写自己的文件，文件之间本来就已经靠不同 Rank 分布到不同 OST 上实现并行了；强行把每个 `100 MiB` 私有文件再切碎到 200 个 OST 上，只会把单次 `open` 和 `close` 的 RPC 数量、连接数与锁状态平白放大上百倍！这一点在 DeepSeek 3FS 源码中也得到了印证：虽然 3FS 生产环境全盘条带 `stripe_size = 200`，但为避免小文件在 `close/fsync` 时向全部 `200` 条链查末尾长度，3FS 专门为小文件引入了从 `16` 起步逐倍扩张的动态条带提示 `dynStripe`（见第 4.4 节）。

### 2.2 另外三种现代存储底座与核心概念

除了传统 Lustre／CPFS 并行文件系统，当前大模型训练主力还广泛使用两类存储：

1. **全闪存 RDMA 分布式文件系统（以 DeepSeek 3FS 为代表）**：
   - 把元数据和文件块彻底拆开：无状态元数据服务把 Inode（`INOD`）和目录项（`DENT`）存进支持分布式事务的 **FoundationDB**；数据面把文件切分为等大 **Chunk**（2 的幂，最大 **`64 MiB`**），按 **CRAQ（Chain Replication with Apportioned Queries，写全链、读任意节点）** 写入多块 NVMe SSD 组成的复制链。
   - 为什么普通 POSIX FUSE 挂载跑不满 3FS？因为 Linux 5.x 内核 FUSE 存在内核/用户态内存拷贝、共享请求队列自旋锁争用，并且**内核 FUSE 实现禁止多个线程并发写入同一个文件**。3FS 为此在 FUSE 守护进程内嵌了类 `io_uring` 的零拷贝用户态接口 **USRBIO**：用户进程申请注册好 IB Memory Region 的共享内存 **`hf3fs_iov`** 和环形队列 **`hf3fs_ior`**，把大块读写按 `chunkSize` 拆散后通过 RDMA 批量直发存储节点。
2. **云原生对象存储（AWS S3／阿里云 OSS／TOS）**：
   - 没有传统目录树和字节偏移覆盖写（`pwrite`）语义，文件一旦上传不可局部修改。写大 Checkpoint 必须走 **Multipart Upload（分片上传）**：先初始化 `UploadId`，并发上传编号 `1..K` 的 Part，最后调 `CompleteMultipartUpload` 把所有 Part 原子拼成一个可见对象。
   - 受协议硬约束：AWS S3 规定单对象最多 **`10,000` 个 Part**，每片大小在 **`5 MiB` 至 `5 GiB`** 之间（仅最后一片允许小于 `5 MiB`），单对象最大 **`48.8 TiB`**；同时单个已分区前缀的基线写速率为 **`3,500 PUT/COPY/POST/DELETE/s`**，上千个 Rank 往同一个前缀猛打请求在后台完成自动扩分区前会返回 **`503 Slow Down`**。
3. **写放大（Write Amplification）与极值尾延迟（Tail Latency）**：
   - **切片写放大**：如果训练代码保存的是某个大张量的视图（例如 `w[:64, :128]`，或者模型切片视图），直接把底层的 `untyped_storage()` 写出去，会把整个父张量的字节全部写入磁盘！
   - **全局同步栅栏下的尾延迟**：分布式 Checkpoint 只有在所有 $R$ 个 Rank 都完成数据落盘后，Rank 0（协调者）才能把全局 `.metadata` 文件原子替换到位。哪怕每个 Rank 平均只需 `40 s`，只要有 1 个 Rank 撞上慢盘、网络拥塞、Lustre 锁竞争或 DP 写入倾斜拖到 `350 s`，整套保存就得等 `350 s`。

---

## 3. 用具体例子走一遍

为了把抽象规则变成可手算的直观画面，我们跟踪同一个小规模设定在三种存储与布局下的数据流。

### 图解 1：并行存储条带对齐与三大后端写入路径（图源：[parallel-fs-striping-and-lock-alignment.mmd](figures/parallel-fs-striping-and-lock-alignment.mmd)）

```mermaid
flowchart TB
  subgraph Bad["反模式：共享文件未对齐或单张量碎文件"]
    direction LR
    R0["Rank 0 写 0–3 MiB"] --> S0["Stripe 0 OST0: 0–4 MiB"]
    R1["Rank 1 写 3–6 MiB"] --> S0
    R1 --> S1["Stripe 1 OST1: 4–8 MiB"]
    R2["Rank 2 写 6–9 MiB"] --> S1
    R2 --> S2["Stripe 2 OST2: 8–12 MiB"]
    S0 -. "LDLM 范围锁撤销与重授乒乓" .-> S1
  end

  subgraph GoodLustre["模式 A：Lustre/CPFS Rank 独立文件 + 合并分桶"]
    direction LR
    LR0["Rank 0 合并 1 个大文件<br/>stripe_count=1"] --> OST0["OST0 独占锁域<br/>0 次 LDLM 冲突"]
    LR1["Rank 1 合并 1 个大文件<br/>stripe_count=1"] --> OST1["OST1 独占锁域<br/>0 次 LDLM 冲突"]
  end

  subgraph Good3FS["模式 B：DeepSeek 3FS USRBIO + CRAQ"]
    direction LR
    U["hf3fs_iov + hf3fs_ior 批提交<br/>PioV::chunkIo 按 2^k chunkSize 切分"] --> CH["ChainRange + MT19937 打散<br/>dynStripe 16→200"]
    CH --> CRAQ["CRAQ 链式复制<br/>写全链强一致 + RTS 防 Incast"]
  end

  subgraph GoodObj["模式 C：S3/OSS Multipart + 哈希前缀"]
    direction LR
    P["对象切分 64 MiB Part<br/>5 MiB ≤ part ≤ 5 GiB, ≤10,000"] --> PRE["哈希前缀打散<br/>ckpt/step/{hh}/rank_r"]
    PRE --> CMP["CompleteMultipartUpload<br/>原子提交 .metadata"]
  end
```

### 3.1 例子 A：Lustre 条带对齐对比（对应练习一）

延续 2.1 节的 `4` 个 OST（`stripe_size = 4 MiB`、`stripe_count = 4`）：
- **错配共享写**：`4` 个 Rank 向共享文件各写 `3 MiB`（`[0,3)`, `[3,6)`, `[6,9)`, `[9,12)` MiB），发生 **`2` 次跨条带拆分**、**`3` 对 LDLM 范围锁冲突**，且 `OST0..OST2` 各写 `4 MiB`、`OST3` 写 `0` 字节（负载不均）。
- **对齐共享写**：改为各写 `4 MiB` 对齐区间（`[0,4)`, `[4,8)`, `[8,12)`, `[12,16)` MiB），`4` 个 Rank 恰好一对一独占 `OST0..OST3`，跨界拆分 **`0`**、锁冲突 **`0`**。
- **私有单条带文件（`file_per_rank` + `stripe_count = 1`）**：每个 Rank 独立建文件从 `offset=0` 写入 `3 MiB`，跨界拆分 **`0`**、锁冲突 **`0`**；在真正的多节点训练中，不同 Rank 创建的文件由 MDS 轮询分配到不同 OST，用文件数自然换取 OST 并发，无需单个文件再条带化。

### 3.2 例子 B：张量切片写放大与 S3 分片约束计算

1. **张量切片写放大**：假设在内存里有一个 `(1024, 1024)` 的 `float32` 基础张量（占用 **`4 MiB = 4,194,304 B`** 底层 `untyped_storage`），我们只保存它的左上角切片 `base[:64, :128]`（逻辑大小只有 `64 × 128 × 4 = 32 KiB = 32,768 B`）。如果不先检查 `tensor.nbytes != tensor.untyped_storage().nbytes()` 并执行 `.clone()` 裁剪，按原始 storage 写出就会带来 **`4,194,304 / 32,768 = 128×` 的写放大**！
2. **S3 Multipart 硬边界与前缀哈希**：假设某个 Rank 合并出 **`128 GiB`** 的大文件要传到 S3，如果随手配一个 `5 MiB` 的最小 Part 大小，需要 $\lceil 128 \times 1024 / 5 \rceil = 26{,}215$ 个 Part——**直接超过 `10,000` 个 Part 上限报错失败**！最小合规 Part 必须满足 $\max(5\text{ MiB},\ \lceil 128\text{ GiB} / 10{,}000 \rceil) = \mathbf{13.11\text{ MiB}}$；工程上常取 `64 MiB`（共 `2,048` 片）。同时对文件名 `rank_0007.distcp` 做 SHA-256 取前两位十六进制 `d7` 插入对象路径 `ckpt/step_1000/d7/rank_0007.distcp`，把 1,024 个 Rank 的上传扇出到最多 `256` 个前缀分区，避免触发 `3,500 PUT/s` 单前缀限流。

### 3.3 例子 C：DP 副本去重倾斜 + 异步流水线背压

假设一个 `4` 卡数据并行（DP）训练组里，每张卡各自持有 **`4 GiB`** 独占的优化器分片（`opt_0..opt_3`），同时 `4` 张卡都复制了完全相同的 `4` 个模型权重张量 `w0..w3`（每个 **`4 GiB`**，总共有 `16 GiB` 重复模型状态 + `16 GiB` 私有优化器状态 = `32 GiB`）：

- **朴素策略（全给最低 Rank 0）**：Rank 0 写完自己的 `4 GiB` 还要包揽全部 `16 GiB` 复制权重，总计写入 **`20 GiB`**，其余 3 卡各写 `4 GiB`，不均衡比达到 **`20 / 8 = 2.5×`**，整组保存时间被 Rank 0 拖慢 `2.5×`！
- **Worst-Fit 均衡去重**：按张量从大到小依次指派给当前累计字节最少的 Rank——`w0` 给 Rank 0（`4+4=8 GiB`）、`w1` 给 Rank 1（`8 GiB`）、`w2` 给 Rank 2（`8 GiB`）、`w3` 给 Rank 3（`8 GiB`），最终四卡精确平摊到 **`8 GiB`**（均衡比 **`1.0×`**）。

把上述数据流与异步刷盘时间轴串起来，就是下面完整的端到端提交生命周期：

### 图解 2：异步 Checkpoint 刷盘流水线与尾延迟栅栏（图源：[async-checkpoint-pipeline-and-tail-latency.mmd](figures/async-checkpoint-pipeline-and-tail-latency.mmd)）

```mermaid
sequenceDiagram
  autonumber
  participant GPU as 训练 GPU Rank r
  participant CPU as Pinned Host RAM
  participant IO as 后台 I/O 线程
  participant ST as 并行存储目标
  participant META as 全局元数据提交

  Note over GPU,CPU: 阶段 1：阻塞快照窗口 T_block（须先消除 Slice 写放大与 D2H 同步）
  GPU->>CPU: D2H 复制 / DefaultStager 隔离快照
  Note over GPU: GPU 恢复训练下一步；若上次尚未落盘则触发背压阻塞
  par 阶段 2：后台分桶异步刷盘（Worst-Fit 均衡 DP 副本）
    CPU->>IO: _split_by_size_and_type 按 LPT 分桶
    IO->>ST: 顺序大块写入（Lustre 单条带 / 3FS batchWrite / S3 Multipart）
    IO->>ST: flush() + os.fsync() 落盘持久化
  end
  Note over ST,META: 阶段 3：全局长尾栅栏 T_save = max_r T_r
  ST-->>META: 所有 R 个 Rank 完成数据写入，Rank 0 写 .metadata.tmp + fsync
  META->>META: os.replace(.metadata.tmp, .metadata) 原子生效
```

---

## 4. 从原理走到当前代码

### 4.1 数学建模：条带代价、S3 可行域、极值尾延迟与异步背压

#### 1. 条带写入与分段成本模型

设某次写入总字节数为 $S$，底层条带／块大小（Lustre `stripe_size` 或 3FS `chunkSize`）为 $B_s$，条带数为 $C$。对于单个起始偏移为 $o$、长度为 $L$ 的连续写请求，它跨越的条带段数为：

$$K(o, L, B_s) = \left\lfloor \frac{o + L - 1}{B_s} \right\rfloor - \left\lfloor \frac{o}{B_s} \right\rfloor + 1$$

当写入严格按 $B_s$ 对齐且 $L \le B_s$ 时，$K = 1$（零跨界拆分）。拿第 2.1 节的例子代入验证：Rank 1 写入 $o = 3\text{ MiB}, L = 3\text{ MiB}, B_s = 4\text{ MiB}$ 时，$K = \lfloor 5 / 4 \rfloor - \lfloor 3 / 4 \rfloor + 1 = 2$ 段（产生 `1` 次跨界拆分）；对齐后的 $o = 4\text{ MiB}, L = 4\text{ MiB}$ 则为 $\lfloor 7 / 4 \rfloor - \lfloor 4 / 4 \rfloor + 1 = 1$ 段（零拆分）。若每次向存储目标发起 I/O 存在固定启动与元数据通信延迟 $\alpha_{\text{io}}$、单目标吞吐为 $B_{\text{ost}}$、多客户端落入同一锁域引发的串行锁撤销与重授惩罚因子为 $\gamma_{\text{lock}} \ge 1$，则该写请求的有效传输耗时为：

$$T_{\text{write}}(L) = \gamma_{\text{lock}} \cdot \left( K \cdot \alpha_{\text{io}} + \frac{L}{\min(K, C) \cdot B_{\text{ost}}} \right)$$

这也是小文件拆太碎会崩溃的根本原因：把 `8 GiB` 拆成 `8,000` 个 `1 MiB` 文件时，$K \cdot \alpha_{\text{io}}$ 与元数据 `create/fsync` 延迟被放大几千倍，有效带宽迅速坍塌。

#### 2. 对象存储 Multipart Upload 可行域

对大小为 $S_{\text{obj}}$（$S_{\text{obj}} \le 48.8\text{ TiB}$）的对象，其分片大小 $S_{\text{part}}$ 必须同时满足单片下限、单片上限与总片数上限：

$$\max\left(5\text{ MiB},\ \left\lceil\frac{S_{\text{obj}}}{10{,}000}\right\rceil\right) \le S_{\text{part}} \le 5\text{ GiB}$$

若用 $P_{\text{prefix}}$ 个哈希前缀分散 $R$ 个并行 Rank，则单个前缀承受的并发 PUT 速率为 $\lambda_{\text{prefix}} = \frac{R \cdot \lambda_{\text{rank}}}{P_{\text{prefix}}}$，工程上应保证稳态峰值低于未扩容基线阈值（如 AWS S3 `3,500 PUT/s`）或提前做前缀预热。

#### 3. 集群极值尾延迟、异步背压与 ETTR 模型

当 $R$ 个训练 Rank 同时独立落盘并等待全局提交点时，即使各 Rank 耗时 $T_1, \dots, T_R$ 相互独立同分布（累积分布函数为 $F(t)$）且共享聚合存储上限 $C_{\text{agg}}$，全局保存时间仍满足最大值顺序统计量与聚合带宽下界：

$$T_{\text{save}} = \max\left(\max_{r=1,\dots,R} T_r,\ \frac{\sum_{r=1}^R S_r}{C_{\text{agg}}}\right), \qquad \mathbb{P}\left(\max_{r=1,\dots,R} T_r \le t\right) = \big(F(t)\big)^R$$

看看这个 $R$ 次幂有多致命：哪怕单 Rank 的 P99 只是中位数的 `2.5×`、集群只有 `1%` 概率出现慢盘（$p_{\text{straggler}} = 0.01$），在 $R = 8$ 张卡时完全不撞慢卡的概率还有 $0.99^8 = 92.3\%$；但放大到 $R = 1{,}024$ 张卡时，至少撞上 1 张慢卡的概率高达 $1 - 0.99^{1024} = \mathbf{99.9966\%}$（期望每次保存同时出现 **`10.24` 个长尾 Rank**！），中位全局耗时对应的单 Rank 分位点跃升至 $0.5^{1/1024} = \mathbf{P99.932}$！

将此尾延迟接入异步 Checkpoint 周期 $I_{\text{ckpt}}$（见 [06.04](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md)）：设纯快照暂存阻塞为 $T_{\text{sync\_block}}$，如果后台落盘时间 $T_{\text{save}} > I_{\text{ckpt}}$，下一次保存必须阻塞等待上一轮刷盘释放 CPU 暂存池，因此**单次保存的有效训练阻塞时间（背压）**为：

$$T_{\text{block,eff}} = T_{\text{sync\_block}} + \max(0,\ T_{\text{save}} - I_{\text{ckpt}})$$

结合 ByteCheckpoint 论文 Appendix C（Eq. 1–2）的集群有效训练时间比（ETTR）公式（设重加载时间为 $T_{\text{load}}$，这里将有效异步阻塞时间 $T_{\text{block,eff}}$ 一并计入浪费项与周期分母以惩罚背压停顿，且假定异步后台未提交完成的保存与周期内平均半数进度在崩溃时共同计入损失）：

$$T_{\text{wasted}} = T_{\text{block,eff}} + T_{\text{save}} + T_{\text{load}} + \frac{I_{\text{ckpt}}}{2}, \qquad \text{ETTR} = 1 - \frac{T_{\text{wasted}}}{T_{\text{block,eff}} + T_{\text{save}} + T_{\text{load}} + I_{\text{ckpt}}}$$

> **与 [12.03](../../12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md) ETTR 公式的边界差异**：`12.03` 采用泊松故障间隔 $M$ 下的精确连续时间更新过程模型，把“平时每轮一定会发生的阻塞 $C_{\text{block}}$”与“仅当故障真正发生时才出现的回滚＋加载损失”分开统计；而 ByteCheckpoint Eq. (1)–(2) 是以单次崩溃必落入某一保存周期的简化平均口径（不显式引入 $M$），用来直观对比不同存盘速度下的相对收益，两者不可直接把绝对百分比跨公式混比。

---

### 4.2 PyTorch DCP 源码路径：去重、分桶与原子提交

先看 **“多个 DP 副本都有同一份权重，DCP 怎么决定谁来写？”**。在固定 commit [`4892050d`](https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/_dedup_save_plans.py) 的 `dedup_save_plans`（`_dedup_save_plans.py` L13–64）中，协调者汇集所有 Rank 的 `SavePlan` 后逐个检查重复 `MetadataIndex`：

- 若 `save_to_lowest_rank=True`，直接 `min(plan_indices)`，把副本全塞给最小 Rank（正是导致 Rank 0 倾斜的根因）；
- 默认 `save_to_lowest_rank=False` 时，则用 `min(plan_indices, key=lambda idx: plan_to_size[idx])` 选当前累计字节最小的 Rank，并在 `plan_to_size[select_plan_idx]` 中累加 `write_item.tensor_storage_size() or 1`。

接着看 **“单 Rank 内部有上千个张量，怎么变成少量大文件并安全落盘？”**。在 [`filesystem.py`](https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/filesystem.py) 中：

1. **分桶聚合（L688–715 & L296–317）**：当 `single_file_per_rank=True`（默认值）时，`write_data` 调用 `_split_by_size_and_type(self.thread_count, plan.items)`，把非张量小对象轮转分桶，再把张量按 `_item_size` **降序排列并用 LPT 贪心算法（Longest Processing Time）分配给累计最小的桶**，最终每个 Rank 只创建 `thread_count` 个 `.distcp` 顺序大文件；若设为 `False`，则每个 `WriteItem` 建一个文件（小文件元数据灾难）。
2. **后台多线程 vs 异步 D2H 细节陷阱（L394–413）**：源码注释特意指出，当前 `_OverlappingCpuLoader`（默认 `per_thread_copy_ahead = 10_000_000` 字节）仅在 `thread_count == 1` 时启用，一旦把 `thread_count` 调大到 `> 1` 并发写多文件，加载器会回退到 `_SerialCpuLoader`（因为多线程 CUDA stream 同步会造成显著退化）。这也是工业界把异步 D2H 抽离到独立 [`staging.py`](https://github.com/pytorch/pytorch/blob/4892050dadb28d1ca1065268e35084747967e34e/torch/distributed/checkpoint/staging.py)（`DefaultStager` + `StagingOptions(use_pinned_memory=True, use_shared_memory=True, use_async_staging=True)`）的根本动因。
3. **刷盘与原子提交（L474–483 & L766–803）**：每个工作线程写完数据文件后，若 `sync_files=True`，先执行 `stream.flush()` 再调用 `os.fsync(stream.fileno())`；全部 Rank 完成后，协调者先将全局索引序列化到临时文件 `.metadata.tmp` 并再次 `flush() + os.fsync()`，最后通过 `self.fs.rename(tmp_path, metadata_path)`（底层 POSIX 原子替换）宣布 Checkpoint 生效。

---

### 4.3 ByteCheckpoint 与 Megatron-LM：切片去写放大、计划缓存与大规模优化

在 [`ByteCheckpoint`](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)（固定 commit `6f00167c`，NSDI '25 论文 `arXiv:2407.20143`）与 [`Megatron-LM`](https://github.com/NVIDIA/Megatron-LM/blob/1a82f514b87d6bd4cc81d1a175a6c4ce6e54faec/megatron/core/dist_checkpointing/strategies/fully_parallel.py)（固定 commit `1a82f514`）中，针对万卡规模补齐了 DCP 原始路径的四个短板：

1. **切片写放大防护（`store_engine.py` L155–160）**：
   ```python
   tensor = planner.resolve_data(item).detach()
   if tensor.nbytes != tensor.untyped_storage().nbytes():
       tensor = tensor.clone()
   assert tensor.untyped_storage().nbytes() == tensor.nbytes
   ```
   仅当张量底层 Storage 与逻辑字节数一致后，才送入 Pinned CPU Memory Pool，从根源消灭切片或视图引起的数倍写放大。
2. **Sort-Descending Worst-Fit 与计划缓存（`common.py` L71–144 & Megatron `exchange_utils.py` L117–174）**：ByteCheckpoint `custom_dedup_tensors` 对张量降序排序再做 Worst-Fit 均衡（论文 §4.1 指出在 4800 GPUs 下比不均衡路径加速显著，且 Megatron-LM `distribute_shards_to_ranks` 进一步优先处理低副本覆盖度张量再降序均衡）；同时由于单次 8960 卡 405B 的全局 `SavePlan` 收集耗时高达 **`62 s`**，两者均引入计划缓存（`PlanLRUCache` 与 `pg_dist` 缓存）把规划降为单次启动成本（后续 `0.00 s`）。
3. **存储适配与树形屏障（论文 §4.3 & §5.1–§5.2）**：面对只支持 append-only 的 HDFS，ByteCheckpoint 把单文件拆成固定大小子文件并发上传再做元数据拼接（单文件写吞吐从 `< 100 MB/s` 提升至 `3 GB/s`），并用无状态 **NNProxy** 扛住 `100,000` 元数据 QPS；针对万卡下 `torch.distributed.barrier` 耗时长达 `20 s` 且 NCCL 规划容易 CUDA OOM 的问题，改用 **gRPC 树形通信**异步确认全局完整性。实测（Table 4 & Table 8，ByteDance A100/H800 InfiniBand + C++ HDFS 集群）：`8960` 卡 405B 模型达到 $T_{\text{Block}} = 0.59\text{ s}$、$T_{\text{Save}} = 51.06\text{ s}$、$T_{\text{Load}} = 129.49\text{ s}$；`128` 卡 FSDP 下相比基线 DCP 将阻塞耗时从 `61.37 s` 压到 `0.38 s`（`161.5×`），总保存耗时从 `236.34 s` 压到 `23.74 s`（`9.96×`）。

---

### 4.4 DeepSeek 3FS：Chunk 条带打散与 USRBIO 零拷贝批量写入

如果底层存储不是传统 Lustre／HDFS，而是全闪存 RDMA 分布式文件系统 [deepseek-ai/3FS](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)（固定 commit `e23f2af4`，*Fire-Flyer AI-HPC* `arXiv:2408.14158` §VI-B & §VII-A），它会从文件系统层直接改写 Checkpoint 的切分与提交路径：

1. **Chunk 切分与随机打散条带（`Schema.cc` L62–127 & `ChainAllocator.h` L49–127）**：每个文件拥有 2 的幂等大小 `chunkSize`（最高 **`64 MiB`**）与条带链数 `stripeSize`（生产配置默认 **`200`**）。`ChainAllocator::allocateChainsForLayout` 轮询选出连续 `stripeSize` 条 CRAQ 复制链并附带 `STD_SHUFFLE_MT19937` 洗牌种子，客户端打开文件获取一次布局后即可本地计算任意偏移对应的 `(ChainId, ChunkId)`，无需反复打扰元数据服务；对于小文件，`BatchOperation.cc` 用 `dynStripe` 从 **`16`** 起步逐倍扩张，避免 `close/fsync` 查询全 `200` 条链末尾长度。
2. **为什么 Checkpoint Manager 绕开 FUSE 走 USRBIO（`PioV.cc` L98–183 & `StorageClientImpl.cc` L1799–1870）**：普通 FUSE 在 Linux 5.x 下有内核拷贝、共享自旋锁上限（4 KiB 读仅约 `400K IOPS`）且**禁止同文件并发写**。应用通过 [`hf3fs_usrbio.h`](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/hf3fs_usrbio.h) 创建共享内存环（`hf3fs_iov` + `hf3fs_ior`）并注册 fd 后，底层 `PioV::chunkIo` 自动把大内存缓冲按 `chunkSize` 切分成齐整的 `WriteIO`，交由 `StorageClientImpl::batchWriteWithoutRetry` 按存储节点分组并受流控信号量保护并发下发 CRAQ 头节点写入。依托这套 batch write API 与异步 D2H 暂存，Fire-Flyer 集群 Checkpoint Manager 单计算节点写入速度超过 **`10 GiB/s`**，每 `5` 分钟一次的异步存盘可在数秒内完成。

---

## 5. 工程上怎样选择与验证

### 5.1 存储后端与写入参数选型矩阵

| 存储后端 | 推荐文件粒度 | 条带／分片设置 | 元数据与一致性语义 | 适用场景与典型失效边界 |
| --- | --- | --- | --- | --- |
| **Lustre / CPFS** | `single_file_per_rank=True`，每 Rank `1–4` 个 `.distcp`（按 I/O 线程数分桶） | 私有文件 **`stripe_count=1`**，`stripe_size=1–4 MiB`；若必须写单一共享文件，按 `stripe_size` 严格对齐偏移 | `flush()` + `os.fsync()` 落盘后由协调者 `rename(.metadata.tmp, .metadata)` | 千卡以下高性价比选择；**失效点**：`single_file_per_rank=False` 引爆 MDS，或共享文件未对齐引发 LDLM 范围锁乒乓 |
| **DeepSeek 3FS** | 大文件按 Rank 聚合，优先通过 **USRBIO** 批量接口写而非裸 FUSE | `chunkSize` 设为大块（如 `16–64 MiB`），`stripeSize` 分布至大量 CRAQ 链（小文件由 `dynStripe=16` 保护） | FoundationDB SSI 事务元数据 + CRAQ 写全链强一致；关闭前由客户端上报/核对末尾块长 | 全 NVMe + 全双工 RDMA Fat-Tree 集群（单节点 `>10 GiB/s`）；**失效点**：未配 RTS/限流导致客户端 Incast 或误走普通小块 FUSE 路径 |
| **对象存储（S3／OSS）** | 每 Rank 合并为少数大对象，走 **Multipart Upload** 并发上传 | `5 MiB ≤ part ≤ 5 GiB`（常用 `64–256 MiB`），确保总数 $\le 10{,}000$；路径加入**哈希前缀** | 先上传全部分片并校验 ETag，协调者最后提交 `.metadata`（或最后触发 `CompleteMultipartUpload`） | 跨可用区持久化、冷热归档与低成本大容量保存；**失效点**：单前缀未打散触发 `503 Slow Down`，或 `part` 过小突破万片上限 |

### 5.2 常见误区、代价权衡与排障清单

1. **盲目关闭 `sync_files=False` 换取虚假吞吐**：关闭 `os.fsync()` 后写入立刻返回，表面看存盘只要 2 秒，实则脏页全滞留在宿主机 OS Page Cache；一旦随后节点掉电或 Lustre 客户端异常退出，`.metadata` 虽然已经指向这批文件，实际数据块却蒸发损坏，导致训练只能手工退回更早一个检查点。正确做法是保留 `sync_files=True` 并用异步后台线程掩盖 `fsync` 延迟。
2. **调大 `thread_count` 却没开独立 `DefaultStager`**：正如 PyTorch `filesystem.py` L394–408 所示，`thread_count > 1` 会禁用 `_OverlappingCpuLoader` 并退化为串行 D2H，导致异步前段的 GPU 阻塞时间不降反升；应当把 GPU→Pinned RAM 暂存阶段交由 `DefaultStager`（或 ByteCheckpoint Pinned Pool）独立流水，I/O 线程池专注刷盘。
3. **生产排障四步法**：
   - **看热图抓 Rank 倾斜**：先按 Rank 画出 `T_plan`、`T_D2H`、`T_write`、`T_fsync` 四段耗时热图（参考 ByteCheckpoint Fig. 11），区分是只有特定 Rank（如装了 Dataloader 20 GB token buffer 的 Rank 0）慢，还是某个子网/机架整体慢。
   - **查布局对齐与 OST 偏斜**：在 Lustre 上运行 `lfs getstripe <ckpt_dir>` 核对是否误设了过高 `stripe_count`，结合 OSS 监控查看是否出现个别 OST 队列打满（慢盘 Straggler）或 LDLM 锁撤销计数暴涨。
   - **查 3FS 队列与网络拥塞**：检查 3FS `usrbio.piov.*` 指标（`io_size`、`io_depth`、`overall` vs `submit` 延迟）与 CRAQ/RTS 排队状态，确认是否仍在走慢速内核 FUSE 路径。
   - **查对象存储 503 与分片数**：统计 `503 Slow Down` 重试率与单对象 Part 数（接近 `10,000` 须调大 `part_size`），必要时增加对象键前缀哈希位数。

---

## 6. 代码练习

本节两道练习全部可在普通 CPU 环境（`PyTorch CPU` + Python 标准库）直接运行，完整源码与单测见 [code/README.md](code/README.md)。

### 练习一：Lustre 条带对齐、Tensor 切片写放大与 S3 Multipart 规划

**目标**：在 [exercises.py](code/exercises.py) 中实现以下三个独立组件，量化存储布局与协议约束：
1. `analyze_lustre_striping(writes, stripe_size, stripe_count, mode)`：接收一组 `WriteOp(rank, offset, size_bytes)`，支持 `"shared_file"` 与 `"file_per_rank"` 两种模式，计算每块 OST 承担字节数、总分段数、跨条带边界拆分数，以及 `"shared_file"` 模式下因多个 Rank 落入同一条带索引而引发的 **LDLM 范围锁冲突对数**。
2. `measure_tensor_slice_write_amplification(tensor)`：接收一个 CPU `torch.Tensor`（如大张量切片视图），测量 `logical_bytes`、`raw_storage_bytes`、`raw_amplification_ratio`，执行最小化 `.clone()` 后核对 `cloned_storage_bytes == logical_bytes`、`torch.equal` 与原张量后续原地修改隔离性。
3. `plan_s3_multipart_upload(object_size_bytes, target_part_size_bytes, base_prefix, object_name, prefix_hex_chars=2)`：严格校验 S3 Multipart 限制（单对象 $\le 48.8\text{ TiB}$、多片对象单片 `5 MiB`—`5 GiB`、总片数 $\le 10{,}000$，不满足时抛出 `ValueError` 并提示最小合规片大小），并生成带 SHA-256 哈希分区的对象路径。

**验收条件**：
- `4` 个 Rank 各写 `3 MiB` 到 `stripe_size=4 MiB, stripe_count=4` 时，`"shared_file"` 产生 `2` 次跨界拆分与 `3` 对锁冲突；对齐到 `4 MiB` 或改为 `"file_per_rank"`（`stripe_count=1`）后跨界与冲突均归 `0`。
- `(1024, 1024)` float32 张量的 `[:64, :128]` 切片原始写放大为 `128.0×`，克隆后降为 `1.0×` 且与后续原地修改完全隔离。
- `64 GiB` 对象按 `5 MiB` 切分触发超 `10,000` 片报错；按 `64 MiB` 切分生成 `2,048` 片与确定性前缀 `d7`（`128 GiB` 示例）。

<details>
<summary>详解与参考答案</summary>

1. **思路拆解**：
   - **条带分段映射**：见 [`answers.py`](code/answers.py#L75-L144) 的 `_map_write_to_stripes` 与 `analyze_lustre_striping`。对每个写区间 `[offset, offset + size)` 逐段推进到下一个 `(s_idx + 1) * stripe_size` 边界；`"shared_file"` 模式下用 `stripe_writers[s_idx]` 集合统计接触同一条带的不同 Rank 数量 $n$，产生 $\binom{n}{2}$ 对潜在锁冲突；`"file_per_rank"` 模式下各 Rank 写各自文件，跨 Rank 锁冲突恒为 `0`。
   - **切片写放大隔离**：见 [`answers.py`](code/answers.py#L147-L194) 的 `measure_tensor_slice_write_amplification`。通过 `detached.untyped_storage().nbytes()` 读取真实底层存储字节，调用 `detached.clone()` 收缩到最小紧凑表示，再校验 `minimal` 与 `detached` 底层存储指针独立性并在本地克隆副本 `minimal[(0,) * ndim]` 上做类型安全的探针改写（避免污染调用方输入张量且兼容 `int8`/`bool`/`inference_mode` 边界场景）。
   - **S3 边界与前缀哈希**：见 [`answers.py`](code/answers.py#L197-L270) 的 `_validate_s3_inputs` 与 `plan_s3_multipart_upload`。用整除上取整 `_ceil_div` 严格校验多片上传下 `num_parts <= 10_000` 及 `5 MiB`—`5 GiB` 边界，去除前导 `/` 后由 `hashlib.sha256(clean_obj)` 截取前 `prefix_hex_chars` 位十六进制作为均衡前缀桶。

2. **实测运行与关键输出**（详见 [cli.txt](evidence/runs/cli.txt) 与 [results.json](evidence/runs/cpu/results.json#L2-L62)）：
   - `lustre_shared_bad`：`cross_boundary_splits = 2`，`ldlm_conflict_pairs = 3`，`ost_bytes = [4 MiB, 4 MiB, 4 MiB, 0]`；
   - `lustre_shared_good` & `lustre_private`：两者 `cross_boundary_splits = 0`，`ldlm_conflict_pairs = 0`；
   - `slice_write_amplification`：`logical_bytes = 32768`，`raw_storage_bytes = 4194304`，`raw_amplification_ratio = 128.0`，`cloned_storage_bytes = 32768`，`isolated_from_mutation = true`；
   - `s3_multipart_plan`：`128 GiB` / `64 MiB` → `num_parts = 2048`，`min_compliant_part_bytes = 13743896`（约 `13.11 MiB`），`object_key = "ckpt/step_1000/d7/rank_0007.distcp"`。

</details>

### 练习二：DP 负载均衡、集群尾延迟与原子落盘仿真

**目标**：在 [exercises.py](code/exercises.py) 中实现以下三个核心工程函数，完成从负载规划到端到端 ETTR 评估与真实文件落盘的闭环：
1. `balance_dp_save_workload(items, num_ranks, mode)`：接收一组 `SaveItemSpec(item_id, size_bytes, candidate_ranks)`（同时含各 Rank 私有分片和跨 DP 副本张量），分别实现 `"lowest_rank"`（全交给最小可用 Rank）与 `"worst_fit"`（大张量优先分配给当前累计最小 Rank），输出每个 Rank 写入字节与不均衡度 `max / mean`。
2. `simulate_tail_latency_and_ettr(cfg)`：使用给定随机种子做蒙特卡洛仿真（对每个 Rank 采样 `lognormal` 抖动与概率 `straggler_prob` 的慢盘放大 `straggler_slowdown`，叠加 `lock_penalty_factor` 与集群总带宽下限 `agg_floor_s`），输出全局 `P50/P95/P99` 保存耗时、超过 `ckpt_interval_s` 引起的背压命中率 `backpressure_rate`、有效阻塞时间与按 ByteCheckpoint Eq. (1)–(2) 计算的 `ettr_bytecheckpoint`。
3. `verify_atomic_checkpoint_dir(target_dir, item_payloads, thread_count, single_file_per_rank)`：在本地临时目录按 LPT 贪心分桶写入 `.distcp` 文件（对每个数据文件及 `.metadata.tmp` 真实调用 `flush() + os.fsync()`），最后通过 `os.replace()` 原子提交 `.metadata`。

**验收条件**：
- `4` 个 DP Rank 含 `4×4 GiB` 复制参数 + 各 `4 GiB` 私有优化器状态时，`"lowest_rank"` 最大写入 `20 GiB`（`imbalance_ratio = 2.5`），`"worst_fit"` 均摊至每卡 `8 GiB`（`imbalance_ratio = 1.0`）。
- 相同单卡载荷（`8 GiB`、`0.25 GB/s`、周期 `300 s`）下，规模从 `8` Rank 扩至 `1,024` Rank 时全局 `P50/P99` 显著抬升；若再叠加倾斜与 `2×` 锁冲突，背压率突破 `80%` 且 `ETTR` 大幅滑落。
- 原子提交目录中 `.metadata` 存在且无残留 `.tmp` 文件，总字节数与原始载荷完全一致。

<details>
<summary>详解与参考答案</summary>

1. **思路拆解**：
   - **DP 去重均衡**：见 [`answers.py`](code/answers.py#L273-L330) 的 `_partition_dp_items` 与 `balance_dp_save_workload`。先将单候选 Rank 的私有状态计入各 Rank 基线负载，再对多副本候选项目按 `(-size_bytes, item_id)` 降序排序，依次分配给 `min(candidate_ranks, key=lambda r: (rank_loads[r], r))`。
   - **极值尾延迟与 ETTR**：见 [`answers.py`](code/answers.py#L356-L419) 的 `_sample_rank_save_time` 与 `simulate_tail_latency_and_ettr`。每轮采样所有 Rank 写入耗时取最大值并与集群聚合容量下限取 `max`，超出 `ckpt_interval_s` 的部分累加进有效阻塞时间 `mean_effective_block_s`。
   - **本地文件分桶与原子落盘**：见 [`answers.py`](code/answers.py#L422-L515) 的 `_lpt_bucket_payloads`、`_fsync_write_bytes`、`_fsync_dir` 与 `verify_atomic_checkpoint_dir`。复现 PyTorch DCP `_split_by_size_and_type` 与 `finish()` 的 `fsync + os.replace + 目录 fsync` 两阶段原子提交协议，并拒绝空键名或重复键名。

2. **实测运行与结果解释**（详见 [run_answers.py](code/run_answers.py#L59-L135) 与 [results.json](evidence/runs/cpu/results.json#L63-L143)）：
   - `dp_lowest_rank` vs `dp_worst_fit`：最大写入从 `21,474,836,480 B`（`20 GiB`，`2.5×`）降到 `8,589,934,592 B`（`8 GiB`，`1.0×`）。
   - **尾延迟规模放大与背压实测（`300` 次蒙特卡洛，`ckpt_interval=300 s`，`load=20 s`）**：
     - `8` Rank 均衡无锁冲突：`P50 = 49.26 s`，`P99 = 166.17 s`，`backpressure_rate = 0.0%`，`mean_effective_block = 0.50 s`，`ETTR = 0.3982`；
     - `1,024` Rank 均衡无锁冲突：`P50 = 175.32 s`（仅靠规模极值就暴涨 `3.56×`！），`P99 = 290.76 s`，`backpressure_rate = 1.0%`，`ETTR = 0.2999`；
     - `1,024` Rank 若再叠加 Rank 0 倾斜（`20 GiB`）+ 未对齐 `2×` 锁惩罚：`P50 = 353.34 s`，`P99 = 607.66 s`，**`backpressure_rate = 85.7%`**，有效阻塞飙到 **`66.38 s`**，`ETTR` 跌至 **`0.2002`**！
   - **边界说明**：本地运行于 macOS CPU + 本地文件系统，未直接挂载真机 Lustre 集群、3FS RDMA 集群或真实 S3 桶；真实网络重试、元数据缓存预热和 OS 脏页刷盘比例需在目标集群上实机校准。

</details>

**本地全部验证命令与实测结果**（Python 3.12.16 `ai-infra` CPU 环境）：
- 单元测试（常规与 `-O` 优化模式）：`8 tests` 全部通过（退出码 `0`，耗时 `0.087s`），记录见 [unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)；
- 静态风格与严格类型检查：`ruff check`、`ruff format --check` 与 `mypy --strict` 全部零错误通过，记录见 [ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)。

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| 基础解释 | 既然集群有上百个存储盘（OST），为什么保存 Checkpoint 时不要让每个 Rank 为每张张量单独建一个文件并全部条带化？ | 小文件拆碎会同时引爆元数据 RPC（`create/open/fsync/close`）和跨盘寻址开销；而一进程一文件（`file_per_rank`）在千卡规模下已经靠大量并发 Rank 铺满不同 OST，按 Lustre 手册将私有文件设为 `stripe_count=1`（只落单 OST）可彻底避免单文件跨多目标的额外锁与 `close` 协调成本。 |
| 实现分析 | PyTorch DCP 在 `single_file_per_rank=True` 时，到底怎么合并张量，又为什么多线程写会悄悄影响 D2H 异步？ | `_FileSystemWriter.write_data` 调用 `_split_by_size_and_type` 按字节降序 LPT 贪心装入 `thread_count` 个桶（`.distcp` 文件）；但 `filesystem.py` 中的 `_OverlappingCpuLoader` 在 `thread_count > 1` 时因多线程 CUDA stream sync 退化问题会回退成 `_SerialCpuLoader`，因此需要配合 `DefaultStager`（或 ByteCheckpoint 的 Pinned Memory Pool）先完成异步 D2H 暂存隔离。 |
| 方案选择 | 团队同时有 Lustre/CPFS、3FS 和 S3 对象存储可用，千卡训练应该怎么选型与协同？ | 高频中间态 Checkpoint（每 5–15 分钟）放全闪存并行文件系统（3FS 走 USRBIO batch write 可达 `>10 GiB/s`/节点，或调好条带对齐与每 Rank 聚合的 Lustre/CPFS）压低 $T_{\text{save}}$ 与异步背压；长期归档、评测与跨区容灾则异步冷迁或直接分片上传至 S3/OSS（按 `64–256 MiB` 分片 + 哈希前缀避开 `10,000` 片上限与 `3,500 PUT/s` 限流）。 |
| 排障验证 | 监控里发现异步保存几乎每次到最后 10% 就卡住好几分钟，怎么判断是 DP 倾斜、LDLM 锁冲突还是慢盘 Straggler？ | 先按 Rank 拆阶段打点热图：若固定只有 Rank 0 或少数 Rank 写入字节数显著偏大，查 DP 去重是否退化成 `lowest_rank` 或装了过大 Dataloader 状态；若所有 Rank 写入量相等但同步延迟暴涨，用 `lfs getstripe` 排查是否误用未对齐共享文件引发 LDLM 锁乒乓；若每次随机换不同节点慢且只卡在单块盘所在 OSS，用节点/OST 维度聚合延迟定位硬件慢盘并摘除或降权。 |

---

## 8. 适用范围与延伸

- **教学简化与验证边界**：本节练习一与练习二的条带锁冲突统计、S3 边界规划与万卡尾延迟仿真均在本地 macOS CPU 环境下以确定性模型与本地临时目录真实 `fsync + os.replace` 验证；文中所引用的 `405B / 8960 GPUs` 保存耗时（ByteCheckpoint）及 `>10 GiB/s` 单节点写吞吐（3FS）分别来自各自原始论文在生产 InfiniBand 集群的实测，不同硬件拓扑、文件系统版本与后台混跑流量下不可直接套用绝对数值。
- **常见误区复盘**：① 忽略视图/切片的底层 `untyped_storage().nbytes()` 引发数十倍写放大；② 把 `.metadata` 直接原地覆盖写而不经过 `.tmp` + `fsync` + `rename` 原子切换，导致崩溃后元数据指向残缺文件；③ 仅按平均带宽估算 $T_{\text{save}}$，忽视千卡规模下 $F(t)^R$ 极值放大效应。
- **全章收束与后续延伸**：至此第 13 章（单机分级 KV Offload → 分布式 KV Cache 池 → 训练数据集分布式缓存 → Checkpoint 并行存储 I/O）已全部完结。建议结合 [06.03 一致性恢复](../../06-training-memory-and-reliability/03-training-checkpoint-recovery/README.md)、[06.04 异步暂存](../../06-training-memory-and-reliability/04-async-checkpoint-staging/README.md) 与 [12.03 ETTR／Goodput](../../12-cluster-reliability-and-scheduling/03-elastic-training-fault-recovery-goodput/README.md) 串联成完整的“显存账本 → 并行存储 → 集群容错”工程视图。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
