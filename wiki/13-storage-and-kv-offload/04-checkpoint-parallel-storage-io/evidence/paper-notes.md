# 论文与官方文档阅读笔记

本文件归档 `13.04` 所引用原始论文与官方存储规范的阅读定位、符号核对及与工程实现的对应关系（检索时间：`2026-12-10T11:03:00+08:00`）。

---

## 1. ByteCheckpoint（NSDI '25 / arXiv:2407.20143）

- **题名与作者**：*ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development*（Borui Wan, Mingji Han, Yiyao Sheng, Yanghua Peng 等，ByteDance & HKU）
- **发布与定位**：`2024-07-29`（arXiv 预印本，accepted to USENIX NSDI '25）；官方链接 <https://arxiv.org/abs/2407.20143>；开源仓库 `ByteDance-Seed/ByteCheckpoint`（固定 commit `6f00167c153f3e65a67240aaa5ef4850a1c740fd`）
- **本地缓存**：`.cache/upstream/papers/2407.20143.pdf`（及提取文本 `.cache/upstream/papers/2407.20143.txt`）

### 重点核对章节与实测数据

1. **§4.1 Optimized Plan Generation（Worst-Fit 负载均衡与计划缓存）**：
   - DP 组内参数复制若只由首组（如 Rank 0 所在组）写盘，会造成严重跨节点负载倾斜并拖慢整体保存栅栏。ByteCheckpoint 采用 **Worst-Fit** 贪心算法，按张量分片大小依次分配给当前累计字节最小的 Rank（对应源码 `bytecheckpoint/planner/common.py` `custom_dedup_tensors` 与 PyTorch DCP `_dedup_save_plans.py` `dedup_save_plans`）。
   - 大规模下每次保存都做全局规划开销巨大：文中实测 **405B 模型在 8960 GPUs 上首次生成 SavePlan 耗时 `62 s`**（Appendix D Table 9 细拆 4800 GPUs 70B 首次规划 `T_Plan^First = 17.09 s (Model) + 6.46 s (Optimizer)`）。通过 `PlanLRUCache` 缓存静态并行拓扑下的计划，后续步骤规划开销降为 `0.00 s`（一次摊销）。
2. **§4.2–§4.3 异步流水线与存储后端定制（HDFS 子文件并发写 + 拼接）**：
   - 写路径采用 `Pinned CPU Memory Pool + Ping-Pong Buffering` 把 D2H 拷贝与序列化、`/dev/shm` 转储、后台上传异步重叠。
   - 针对 HDFS 追加写（append-only）限制不支持同文件多线程随机偏移写，ByteCheckpoint 把单文件拆成固定大小子文件多线程并发上传，结束后做**元数据级拼接（metadata concatenation）**，把单文件上传速率从普通客户端 `< 100 MB/s` 提升至 `3 GB/s`（读取通过多线程随机偏移从 `400 MB/s` 提至 `2–3 GB/s`，测试平台为 200Gbps 网卡 H800 服务器）。
3. **§5.1–§5.3 百万级规模稳定性、树形收集与监控**：
   - 8960 GPUs 上若用 NCCL 做规划通信会触发延迟建链与 CUDA OOM；改为 **gRPC 树形分层通信**消除 GPU 内存占用与协调单点瓶颈（原生 `torch.distributed.barrier` 在万卡规模下仅完整性确认就会引入约 `20 s` 停顿，见 Appendix B）。
   - 存储侧引入无状态 **NNProxy** 缓解 NameNode 元数据 QPS 瓶颈（实现百 PB 容量、`10 TB/s` 吞吐、`~100,000` 元数据 QPS）；热（SSD）冷（HDD）分层通过修改元数据映射保持路径不变。
4. **§6 Evaluation & Appendix C（Table 4、Table 8、Eq. 1–2）**：
   - 128 卡 FSDP 下：`DCP` 平均 `T_Block = 61.37 s`、`T_Save = 236.34 s`、`ETTR = 41.62%`；`ByteCheckpoint` 降至 `T_Block = 0.38 s`、`T_Save = 23.74 s`、`ETTR = 48.92%`。
   - 4800 卡 Megatron-LM 70B 下：`MCP` `T_Block = 4.70 s`、`T_Save = 76.21 s`；`ByteCheckpoint (GPU states)` 降至 `T_Block = 0.36 s`、`T_Save = 8.59 s`（包含 CPU Dataloader 状态时 `T_Save = 25.04 s`）。
   - 8960 卡 405B 实测：`T_Block = 0.59 s`、`T_Save = 51.06 s`、`T_Load = 129.49 s`。
   - ETTR 方程（Appendix C Eq. 1–2）：设故障均匀落入长度 $N \cdot T_{\text{iter}}$ 的保存周期内，平均浪费时间 $T_{\text{wasted}} = T_{\text{save}} + T_{\text{load}} + \frac{N \cdot T_{\text{iter}}}{2}$，有效训练时间比 $\text{ETTR} = 1 - \frac{T_{\text{wasted}}}{T_{\text{save}} + T_{\text{load}} + N \cdot T_{\text{iter}}}$。**与 `12.03` 连续更新过程公式的边界说明**：该式假设异步后台保存期间若未完成即发生崩溃需连同 $T_{\text{save}}$ 一并算作故障回滚/重做代价（且假定故障周期内单调线性分布）；而 `12.03` 的精确模型进一步拆分 $T_{\text{ckpt\_block}}$（未崩溃但必须阻塞的时间）与 $T_{\text{rollback}}$，两者适用口径不同，正文中会显式区分。

---

## 2. Fire-Flyer AI-HPC 与 3FS（arXiv:2408.14158 & deepseek-ai/3FS）

- **题名与作者**：*Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning*（DeepSeek / High-Flyer 团队，`arXiv:2408.14158`，`2024-08-26`）
- **官方链接**：<https://arxiv.org/abs/2408.14158>；开源实现 `deepseek-ai/3FS`（固定 commit `e23f2af4a0c39a4270888737a35a7327a5e59a5d`）
- **本地缓存**：`.cache/upstream/papers/2408.14158.pdf`（及 `.cache/upstream/papers/2408.14158.txt`）

### 重点核对章节与设计要点

1. **§VI-B 3FS 架构与条带布局**：
   - 180 台存储节点（每台 1×64 核 EPYC 7742、512 GB DDR4、2×Mellanox CX6 200Gbps IB HCA、16×15.36 TB PCIe 4.0 NVMe SSD），总计 2,880 块 NVMe SSD（> 20 PiB），实测集群读带宽达 `8 TB/s`（开源 `README.md` 压测含背景训练流量达 `6.6 TiB/s`）。
   - 无状态 Meta 服务把 `INOD`（含 `chunkSize`、`stripeSize`、链起点与随机种子）和 `DENT` 存入支持可串行化快照隔离（SSI）的 FoundationDB；数据面按 **CRAQ（Chain Replication with Apportioned Queries）** 写全链、读任意副本。
   - **生产条带参数（`docs/design_notes.md` L97 & `src/meta/store/ops/BatchOperation.cc` L495）**：生产环境默认 `stripe_size = 200` 条链，但对小文件如果一上来在 `close/fsync` 查询全 200 条链末 chunk 会带来巨大 RPC 开销，因此 inode 上维护动态条带提示 `dynStripe`（初始 `16` 起步，随文件变大翻倍，直至达到 `layout.stripeSize`）。
   - **块分配器对齐（`docs/design_notes.md` L286）**：本地盘块引擎将物理块按 2 的幂划分为 `64 KiB` 到 `64 MiB` 共 11 个尺寸池（每池 256 个物理文件），先以 `fallocate()` 预分配连续空间再用内存位图管理，减少 NVMe 碎片与写放大。
2. **§VI-B 3 & §VII-A Checkpoint Manager + USRBIO**：
   - **为什么不用普通 Linux FUSE 写 Checkpoint**：`docs/design_notes.md` §Limitations of FUSE 指出 Linux 5.x 内核 FUSE 存在共享队列自旋锁争用（4 KiB 读约 400K IOPS 上限）、内核态/用户态内存拷贝以及**不支持同一文件并发写**（引用 Linux 5.4.284 `fs/fuse/file.c#L1573`）。
   - **USRBIO（User Space Ring Based IO）**：通过共享内存 `hf3fs_iov`（FUSE 守护进程代管 IB Memory Region 注册）和提交/完成环 `hf3fs_ior`（类 `io_uring`）绕过内核数据拷贝；`PioV::chunkIo` 自动按 `chunkSize` 切分大块请求后调用 `StorageClientImpl::batchWrite` 通过 RDMA 并发发往 CRAQ 头节点。
   - **RTS（Request-to-Send）防 Incast**：读高并发时存储端先从 SSD 读出数据，向客户端请求发送许可，客户端限制并发发送者数量后再执行 `RDMA WRITE + RDMA SEND`，牺牲少量微秒级端到端延迟换取多节点下的稳定高吞吐。
   - **Checkpoint Manager（§VII-A）**：GPU→CPU 异步拷贝（默认每 5 分钟保存一次），通过 3FS batch write API 分块并发写盘，**单计算节点写入速度超过 `10 GiB/s`**，数秒内完成并记录每个张量的索引与文件偏移供 batch read 快速恢复。

---

## 3. Lustre 官方手册与 AWS S3 官方文档规范

1. **Lustre Operations Manual（`doc.lustre.org/lustre_manual.xhtml`）**：
   - *Managing File Striping and Free Space*（Chapter 19）：文件布局由 `stripe_size`（`-S`，默认 `1 MB = 1,048,576 B`，部分新集群设为 `4 MB`）和 `stripe_count`（`-c`，`1` 表示单 OST 不条带，`-1` 表示打散到全部可用 OST）控制。
   - **LDLM 范围锁（Extent Lock）冲突规律**：每个 OST 独立管理落在本目标上的字节范围锁。多个客户端并发写同一共享文件时，若写入区间未按 `stripe_size` 对齐或落入同一 OST 的同一锁范围，会触发 LDLM 锁撤销/重授乒乓（False Sharing）。因此官方手册建议：**一进程一文件（file-per-process）模式应设 `stripe_count = 1`**，共享大文件模式则需让单次应用写大小对齐 `stripe_size` 倍数，并将 `stripe_size` 控制在 `1–4 MB` 区间内平衡并发与锁粒度。
2. **Amazon S3 官方文档（`qfacts.html` 与 `optimizing-performance.html`，2026-12-10 核验 HTTP 200）**：
   - **Multipart Upload 硬约束（`qfacts.html`）**：单对象最大 `48.8 TiB`（`5 TiB` 为旧上限或单 PUT 上限；原文 `Maximum object size 48.8 TiB`，`Maximum number of parts per upload 10,000`，`Part size 5 MiB to 5 GiB`，最后一块无 `5 MiB` 下限要求）。
   - **分区前缀性能基线（`optimizing-performance.html`）**：单个已分区前缀至少支撑 **`3,500` PUT/COPY/POST/DELETE/s** 或 **`11,000` GET/HEAD/s** 并随流量自动扩分区；若把数千并发 Rank 的所有写请求塞到单一未预热前缀，扩容完成前会触发 **`503 Slow Down`** 限流抖动，必须把 key 空间按前缀哈希（如十六进制前两位）分散到多个前缀。
