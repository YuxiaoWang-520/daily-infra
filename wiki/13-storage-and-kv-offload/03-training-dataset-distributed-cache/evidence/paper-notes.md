# 论文阅读笔记（13.03）

检索与整理时间：`2026-12-09T11:04:00+08:00`

---

## 1. CoorDL（VLDB 2021 / `arXiv:2007.06775v3`）

- **题名**：*Analyzing and Mitigating Data Stalls in DNN Training*
- **作者**：Jayashree Mohan, Amar Phanishayee, Ashish Raniwala, Vijay Chidambaram
- **发表信息**：PVLDB, 14(5): 771–784, 2021；DOI `10.14778/3446095.3446100`；arXiv [`2007.06775v3`](https://arxiv.org/abs/2007.06775)（2021-01-19）
- **本地 PDF 与提取文本**：`.cache/upstream/papers/2007.06775.pdf` / `.cache/upstream/papers/2007.06775.txt`（22 页）
- **重点核对章节**：§4 数据停顿剖析、§5 `DS-Analyzer`（Eq. 1–4、§5.1–§5.2）、§6 `CoorDL` 设计（§6.1 `MinIO`、§6.2 `Partitioned MinIO Caching`、§6.3 `Coordinated Prep`）、§7 评测（§7.1–§7.5）

### 核心机制与数据摘录

1. **两类数据停顿（Data Stalls）**：
   - **Fetch Stall（取数停顿）**：当训练数据集无法完全装入节点内存／本地缓存时，存储带宽成为瓶颈，GPU 等待从远端或磁盘取回样本。
   - **Prep Stall（预处理停顿）**：CPU 解码、裁剪与增强速度 $P$ 低于 GPU 消费速度 $G$ 造成的等待。
2. **Linux OS Page Cache 颠簸（§6.1, Figure 12）**：
   - DNN 训练具有“跨 epoch 重复全集遍历、epoch 内均匀随机访问”的特征。Linux Page Cache 采用近似 LRU 策略；当缓存容量 $x < 100\%$（例如只能缓存数据集的 $50\%$–$65\%$）时，LRU 会在 epoch 中途踢出尚未在本轮使用或下一轮即将命中的冷块，造成显著缓存颠簸（thrashing）。
   - Paper §6.1 报告：对比 `MinIO`（一旦填满缓存即**不再替换**，未命中直接走存储旁路），OS Page Cache 因颠簸产生**接近 `20%` 的额外缓存未命中**；在 OpenImages 65% 内存缓存条件下（§7.1），`MinIO` 将未命中压至理论下界 `35%`（`225 GB` I/O），而 `DALI-shuffle` 为 `53%`（`340 GB`）、`DALI-seq` 高达 `66%`（`422 GB`，增加 `87%` I/O）。
3. **DS-Analyzer 有效读取速率推导（§5.2, Eq. 3–4）**：
   - 设数据集含 $D$ 个样本，有效缓存命中比例为 $x \in [0, 1]$，缓存读取速率为 $C$，后端存储随机读取速率为 $S$，则单 epoch 读取总时间为：
     $$T_f = \frac{D \cdot x}{C} + \frac{D \cdot (1 - x)}{S}$$
   - 有效供给速率（Fetch Rate）为缓存与后端存储速率的加权调和平均：
     $$F = \frac{D}{T_f} = \frac{1}{\frac{x}{C} + \frac{1 - x}{S}}$$
   - 当 $F > \min(P, G)$ 时，Fetch Stall 消失，训练转为 CPU Prep 受限或 GPU 算力受限。
4. **Partitioned MinIO Caching（§6.2）**：
   - 观测到云集群节点间网络（`10–40 Gbps`）显著高于本地 SATA SSD 随机读（`530 MBps`）或远端对象存储。
   - 在多机分布式训练中，首轮将数据集分片缓存在各节点本地 `MinIO` 中（假设单机可装 $50\%$，两机聚合即达 $100\%$），维护各节点缓存元数据映射；后续 epoch 本地 miss 时优先从持有该样本的 Peer 节点跨机拉取，实现“整个训练过程仅读一次远端冷盘”。
   - §7.2 / §7.4 实测：在 2 台 `Config-HDD-1080Ti` 服务器（16 GPUs）上训练 ResNet50 至 `75.9%` ImageNet-1K 精度，时间从 `2 天` 缩短至 `12 小时`（**`4×` 加速**）。
5. **与工程实现（MosaicML Streaming / JuiceFS）的差异**：
   - CoorDL 针对随机单文件访问（ImageNet/OpenImages 图像文件）设计，依赖样本级缓存和跨节点索引表；`mosaicml/streaming` 则在入库前先将小样本打包成 `64 MiB` `.mds` 大分片，并通过 `py1s` 规范节点分片固定映射保证局部性，避免跨机频繁拉取。
   - JuiceFS OSS 提供 `--cache-eviction=none` 近似复现单机“填满后不再驱逐”语义（配合 `Singleflight` 与 `--prefetch`），但 OSS 版不包含跨节点对等缓存池。

---

## 2. Quiver（USENIX FAST 2020）

- **题名**：*Quiver: An Informed Storage Cache for Deep Learning*
- **作者**：Abhishek Vijaya Kumar, Muthian Sivathanu（Microsoft Research India）
- **发表信息**：18th USENIX Conference on File and Storage Technologies (FAST '20), Feb 25–27, 2020, pp. 283–296, ISBN `978-1-939133-12-0`
- **官方链接**：<https://www.usenix.org/conference/fast20/presentation/kumar>（PDF: <https://www.usenix.org/system/files/fast20-kumar.pdf>）
- **本地 PDF 与提取文本**：`.cache/upstream/papers/fast20-kumar.pdf` / `.cache/upstream/papers/fast20-kumar.txt`（15 页）
- **重点核对章节**：§4 系统设计（§4.3 Content-addressed Cache、§4.4–§4.6 架构、§4.7 Substitutable hits）、§5 缓存管理（§5.1 Co-ordinated eviction、Algorithm 1、§5.2 Co-operative miss handling、§5.3 Benefit-aware placement）、§7 评测（§7.4–§7.6）

### 核心机制与数据摘录

1. **内容寻址能力与跨用户安全复用（§4.3）**：
   - 缓存服务器不以“路径 + 偏移”作为主键，而是以样本内容的加密哈希（如 `SHA1`）作为唯一索引键。
   - 每个用户在本地容器保存轻量级 `digest` 清单 `<content_hash: file_location>`；因为碰撞抗性确保只有原本拥有该文件访问权的用户才能算出正确 `content_hash`，哈希值本身即构成访问凭证（Capability），在不泄露跨租户私有数据的前提下安全共享热门公共数据集（如不同存储账号下的同一份 ImageNet）的集群缓存。
2. **一致性哈希分布式缓存池（§4.4, §4.9）**：
   - 每台 GPU VM 上运行独立权限容器的 Quiver 缓存服务端（管理本地 SSD KV 缓存），整个键空间通过**一致性哈希（Consistent Hashing）**切分到集群（或同机架 Top-of-Rack 交换机下）的多台缓存节点，消除单机容量上限并抑制跨机架拥塞。
3. **可替代命中（Substitutable Hits）与双缓冲协同驱逐（§4.7, §5.1, Algorithm 1）**：
   - 传统数据加载器每步按死板排列索取固定 `k`（如 `512`）个索引，若缓存仅容纳数据集的 `10%` 或 `20%`，每批仅有 `10%–20%` 命中，剩下 `80%–90%` 触发远程回源且引起 LRU 颠簸。
   - Quiver 利用 SGD 小批量随机采样的可交换性：每次从待访问随机排列中向缓存客户端预查 **`10×` 批量（`10 * size`）** 候选索引，优先用已命中的 `size` 个样本直接填满当前 mini-batch 并标记为已消费，未命中的索引记入 `pending` 队列等待后续遍历补齐。
   - 配合**条带化分块（Striped Partitioning）与两块双缓冲（Double-Buffering）**：在多作业并发读同一份仅能缓存 `20%` 的数据集时，全集群同一时刻仅驻留 `2` 个活跃 Chunk（前一块供落后作业扫尾、后一块供已进入下一遍的作业与新接入作业预加载），并在所有活跃作业消费完旧块（或触发超阈值强制淘汰）后才切入下一块，配合随机化回源顺序实现多作业协同填缓存（Co-operative miss handling，同一冷样本在全集群多作业间只从远端对象存储读取一次）。
4. **收益感知缓存配额分配（§5.3, §7.6）**：
   - 通过周期性关闭缓存探测（`probing` 100 个 mini-batch），测量命中耗时 $t_h^i$ 与未命中耗时 $t_m^i$，定义加速比 $b_i = t_m^i / t_h^i$ 与 GPU 节省收益 $g_i = b_i \cdot n_i$（$n_i$ 为作业 GPU 数）。当总缓存受限（如 48 GPU 集群上 `780 GB` 总数据集仅配 `100 GB` / `200 GB` / `700 GB` 缓存）时，优先把受 I/O 拖累最重的作业数据集完整留驻缓存，而非按 LRU 平均稀释。
5. **与工程实现的边界对比**：
   - Quiver 的“可替代命中”会改变同一 epoch 内样本被喂入模型的动态次序（且多作业步调差异过大时需强制驱逐超时保护）；在需要**严格按固定全局排列恢复训练进度**的 LLM 预训练（如 `mosaicml/streaming` `state_dict` 精确断点续训）中不能随意重排样本顺序，工程上通常改用 `py1s`/`py1br` 规范节点局部亲和洗牌或按确定性分片边界划分缓存。
