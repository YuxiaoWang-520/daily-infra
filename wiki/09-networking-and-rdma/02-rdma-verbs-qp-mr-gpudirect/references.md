# 参考资料与证据

主题：跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？（第 `09.02` 节）。
检索时间：`2026-12-02T16:28:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | RoCEv2 将 IB 传输层报文封装在 Ethernet + IP + UDP（目的端口 4791）内并附加端到端 4 B ICRC；`RDMA WRITE WITH IMMEDIATE` 跨包切分时仅首包带 RETH（16 B）、末包带 ImmDt（4 B）、中间包仅带 BTH（12 B）；原生 IB 同子网每包开销为 26 B | InfiniBand Architecture Specification Vol. 1 Ch. 9 & Annex A17（RoCEv2） | [evidence/paper-notes.md](evidence/paper-notes.md) | 协议规范级精确字节结构；实际线速仍受交换机 PHY 编码与流控暂停影响 |
| S2 | `ibv_reg_dmabuf_mr` 接收 `pd/offset/length/iova/fd/access` 注册 `dma-buf` 内存区；`IBV_WR_RDMA_WRITE_WITH_IMM` 既按远端 VA/`rkey` 直写内存，又必须消耗对端 RQ 一条 Recv WR（允许 0 字节 SGE）并向对端 CQ 递送 32 位 `imm_data` | Linux `rdma-core` 官方手册 `libibverbs/man/ibv_reg_mr.3`、`ibv_post_send.3`、`ibv_modify_qp.3`（`https://github.com/linux-rdma/rdma-core`） | [evidence/paper-notes.md](evidence/paper-notes.md) | 适用于标准 `libibverbs` RC QP 语义 |
| S3 | GPUDirect RDMA 通过 PCIe BAR1 暴露 GPU 显存供同级 PCIe Switch 下 RNIC 直接 P2P DMA；现代路径通过 `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)` 导出 `dma-buf`，替代专有内核模块 `nvidia-peermem.ko`；需关闭 PCIe ACS 并建议 `iommu=pt` | NVIDIA GPUDirect RDMA 官方文档（`https://docs.nvidia.com/cuda/gpudirect-rdma/index.html`） | [evidence/paper-notes.md](evidence/paper-notes.md) | 具体性能受主板 PCIe Switch 拓扑与 BIOS BAR1 大小约束 |
| S4 | NCCL 在每物理设备维护页对齐、引用计数的有序 `mrCache` 复用 MR，支持 `wrap_ibv_reg_dmabuf_mr`（含 mlx5 DataDirect）与 `wrap_ibv_reg_mr_iova2`／`wrap_ibv_reg_mr`，通过 `gdr.cc` 探测 `nvidia_peermem` 与 `dma-buf` | NVIDIA NCCL `v2.32.7-1`（SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）：`src/transport/net_ib/reg.cc:10-135`、`gdr.cc:14-83`、`init.cc:704-732`、`src/transport/net.cc:1008-1029`、`src/init.cc:471` | [reg.cc](evidence/upstream/nccl/master-src-transport-net_ib-reg.cc-L1-L135.txt)、[gdr.cc](evidence/upstream/nccl/master-src-transport-net_ib-gdr.cc-L1-L83.txt)、[init.cc](evidence/upstream/nccl/master-src-transport-net_ib-init.cc-L704-L732.txt)、[net.cc](evidence/upstream/nccl/master-src-transport-net.cc-L934-L1035.txt) | 核验自固定提交 `351f33fd`；`NCCL_DMABUF_ENABLE` 在该版本默认 `1` |
| S5 | NCCL 使用 `IBV_QPT_RC` 并严格按 `RESET → INIT → RTR → RTS` 迁移（RoCEv2 强制 `is_global = 1` + `dgid`/`traffic_class`，原生 IB 同子网用 `dlid`，`rnr_retry = 7`）；接收端预投递零字节 `ibRecvWorkRequest` 并用单边 inline `IBV_WR_RDMA_WRITE` 写对端 CTS FIFO（定期 `IBV_SEND_SIGNALED` 排空 SQ）；发送端用户态轮询 CTS 后发 `IBV_WR_RDMA_WRITE_WITH_IMM`，Ampere 及更早架构需 `ncclIbIflush`（`IBV_WR_RDMA_READ`）冲刷 PCIe 写 | NVIDIA NCCL `v2.32.7-1`（SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）：`connect.cc:113-131, 416-552, 725-785`、`common.cc:88`、`p2p.cc:83-273, 275-391, 393-615, 852-1003`、`paths.cc:585-610`、`ibvcore.h:365-411, 538-725` | [connect.cc](evidence/upstream/nccl/master-src-transport-net_ib-connect.cc-L416-L560.txt)、[p2p.cc MultiSend](evidence/upstream/nccl/master-src-transport-net_ib-p2p.cc-L80-L273.txt)、[p2p.cc Irecv/Iflush](evidence/upstream/nccl/master-src-transport-net_ib-p2p.cc-L393-L615.txt)、[p2p.cc Test](evidence/upstream/nccl/master-src-transport-net_ib-p2p.cc-L852-L1003.txt)、[ibvcore.h](evidence/upstream/nccl/master-src-include-ibvcore.h-L538-L725.txt) | 核验自固定提交 `351f33fd`；Hopper（`cudaCompCap >= 90`）标准 PCIe 路径默认关闭 flush |
| S6 | NCCL `NCCL_IB_QPS_PER_CONNECTION` 默认 `1`（范围 `[1, 128]`），`NCCL_IB_SPLIT_DATA_ON_QPS` 在 `v2.32.7-1` 中默认 `0`（整条请求按 `(id * nQps + qpIndex) % nqps` 在 QP 间轮转；置 `1` 时按 128 B 对齐切块）；`NCCL_NET_GDR_LEVEL` 默认 `PATH_PXB`（C2C 可到 `PATH_P2C`），超限时退回 `NCCL_NET_MAP_HOSTMEM` | NVIDIA NCCL `v2.32.7-1`（SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）：`connect.cc:106-109`、`common.cc:23`、`common.h:447-487`、`paths.cc:487-579`、`graph.h:120-158`、`net.cc:934-978` | [connect.cc QPS](evidence/upstream/nccl/master-src-transport-net_ib-connect.cc-L106-L141.txt)、[common.cc](evidence/upstream/nccl/master-src-transport-net_ib-common.cc-L1-L105.txt)、[common.h](evidence/upstream/nccl/master-src-transport-net_ib-common.h-L447-L487.txt)、[paths.cc](evidence/upstream/nccl/master-src-graph-paths.cc-L487-L610.txt)、[graph.h](evidence/upstream/nccl/master-src-include-graph.h-L120-L158.txt) | 注意 `NCCL_IB_SPLIT_DATA_ON_QPS` 默认值在 `v2.32.7-1` 为 `0`，与早期 NCCL 2.18 文档默认 `1` 不同 |
| S7 | RNIC 片上 QPC／MTT SRAM 缓存容量有限，活跃 QP 数超出片上缓存后触发 PCIe ICM 上下文换页抖动，推高延迟并压垮吞吐 | Anuj Kalia, Michael Kaminsky, David G. Andersen, *Design Guidelines for High Performance RDMA Systems*, USENIX ATC 2016 | [evidence/paper-notes.md](evidence/paper-notes.md) | 硬件架构级普适机理；不同代际 ConnectX 片上缓存具体条目数需在目标卡实测 |

## 源码记录

- 官方仓库与远端 URL：`https://github.com/NVIDIA/nccl.git`
- 获取时间及 UTC offset：`2026-12-02T15:23:12+08:00`（只读复用已抓取的本地 `.cache/upstream/nccl`）
- 本次核验命令与结果记录：
  - `git -C .cache/upstream/nccl log -1 --format="%H %ci %s" 351f33fd087e0c4d0cfb99f1c61dc13da7996c28` → `351f33fd087e0c4d0cfb99f1c61dc13da7996c28 2026-11-23 16:38:49 -0800 Merge v2.32.7-1 release into master`
  - `git -C .cache/upstream/nccl describe --tags --abbrev=12 351f33fd087e0c4d0cfb99f1c61dc13da7996c28` → `v2.32.7-1`
- 核验的默认分支：`origin/master`
- 完整 commit SHA：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
- 稳定版本／tag 与默认分支的关系：该提交即为官方稳定发布标签 `v2.32.7-1` 合并入 `master` 的精确提交。
- 相关文件、函数、配置与实际执行路径：
  - `src/transport/net_ib/reg.cc`：`ncclIbRegMrDmaBufInternal2`、`ncclIbRegMrDmaBuf`、`ncclIbRegMr`、`ncclIbDeregMrInternal`
  - `src/transport/net_ib/gdr.cc`：`ncclIbGdrSupport`、`ncclIbPeerMemSupport`、`ncclIbDmaBufSupport`
  - `src/transport/net_ib/init.cc`：`ncclIbGetPhysProperties`、`NCCL_IB_PCI_RELAXED_ORDERING`
  - `src/transport/net_ib/connect.cc`：`NCCL_IB_QPS_PER_CONNECTION`、`ncclIbInitCommDevBase`、`ncclIbQpCreate`、`ncclIbQpInit`、`ncclIbQpRtr`、`ncclIbQpRts`、`ncclIbSenderQpsCreate`
  - `src/transport/net_ib/common.h` & `common.cc`：`struct ncclIbMrCache`、`struct ncclIbSendFifo`、`NCCL_IB_SPLIT_DATA_ON_QPS`、`ncclIbCommBaseGetNqpsPerRequest`、`ncclIbCommBaseGetQpForRequest`、`ncclIbRecvCommInit`
  - `src/transport/net_ib/p2p.cc`：`ncclIbMultiSend`、`ncclIbIsend`、`ncclIbPostFifo`、`ncclIbIrecv`、`ncclIbIflush`、`ncclIbCompletionEventProcess`、`ncclIbTest`
  - `src/transport/net.cc`：GDR vs Host Bounce 缓冲区分配、`cuMemGetHandleForAddressRange` 与 `regMrDmaBuf`／`regMr`
  - `src/graph/paths.cc` & `src/include/graph.h`：`ncclTopoCheckGdr`（`NCCL_NET_GDR_LEVEL`、`PATH_LOC..PATH_DIS`）、`ncclTopoNeedFlush`
  - `src/include/ibvcore.h`：`ibv_access_flags`、`struct ibv_mr`、`ibv_qp_type`、`ibv_qp_state`、`ibv_wr_opcode`、`ibv_send_flags`
- 固定 commit 的源码永久链接：
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/reg.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/gdr.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/init.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h`
  - `https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/ibvcore.h`
- 本地归档片段、来源标注与许可证：全部节选保存在 `evidence/upstream/nccl/`（共 19 个带来源头与行号的 `.txt` 片段文件及完整 [LICENSE.txt](evidence/upstream/nccl/LICENSE.txt)，Apache-2.0 许可）。

## 论文记录与阅读笔记

本节核心属于网络协议规范与 RDMA 系统实现主题，不对应单一算法论文；在 RNIC 片上上下文缓存与多 QP 可扩展性瓶颈部分，对照了经典系统微架构论文：

- 题名、作者与原始发布日期：*Design Guidelines for High Performance RDMA Systems*；Anuj Kalia, Michael Kaminsky, David G. Andersen；2016 年 6 月（USENIX ATC 2016）
- 官方链接：`https://www.usenix.org/conference/atc16/technical-sessions/presentation/kalia`
- 访问日期：`2026-12-02`
- 核心假设与对应关系：论证 RNIC 片上 SRAM 缓存（QPC／MTT／MPT）容量受限，跨过多活跃 QP 轮询将触发 PCIe ICM 拉取并导致吞吐悬崖；对应本节 §5.2 与练习二 `analyze_multi_qp_tradeoff` 的 QPC 缺失率与 PCIe 抖动模型。
- 本地笔记与原文说明：笔记归档于 [evidence/paper-notes.md](evidence/paper-notes.md)；因 USENIX 版权条款未直接镜像 PDF 原文。

## 官方文档与其他资料

1. **InfiniBand Architecture Specification Vol. 1 & Annex A17（RoCEv2）**，IBTA，访问日期 `2026-12-02`：支撑 RoCEv2 UDP/4791 封装、BTH/RETH/ImmDt/ICRC 字节数与多包切分规则，笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
2. **Linux `rdma-core` / `libibverbs` 手册页**（`https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/man/ibv_reg_mr.3`、`ibv_post_send.3`），访问日期 `2026-12-02`：支撑 `ibv_reg_dmabuf_mr` 签名、`IBV_WR_RDMA_WRITE_WITH_IMM` 与 QP 状态语义，笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
3. **NVIDIA GPUDirect RDMA 文档**（`https://docs.nvidia.com/cuda/gpudirect-rdma/index.html`），访问日期 `2026-12-02`：支撑 PCIe BAR1、`nvidia-peermem` vs `dma-buf`、`cuMemGetHandleForAddressRange` 以及 ACS／IOMMU／Root Complex 要求，笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
4. **NVIDIA NCCL User Guide — Environment Variables**（`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html`），访问日期 `2026-12-02`：对照核验 `NCCL_IB_QPS_PER_CONNECTION`、`NCCL_IB_SPLIT_DATA_ON_QPS`、`NCCL_NET_GDR_LEVEL`、`NCCL_DMABUF_ENABLE`、`NCCL_IB_PCI_RELAXED_ORDERING` 等参数定义与演进差异，笔记见 [evidence/paper-notes.md](evidence/paper-notes.md) 与 [evidence/source-notes.md](evidence/source-notes.md)。

## 可复现证据

- 图解源码：[figures/rdma-gpudirect-datapath.mmd](figures/rdma-gpudirect-datapath.mmd)
- 代码练习与参考实现：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)
- 运行与静态检查记录：
  - [evidence/runs/ruff.txt](evidence/runs/ruff.txt)（`ruff format --check` 与 `ruff check`，退出码 0）
  - [evidence/runs/mypy.txt](evidence/runs/mypy.txt)（`mypy --strict code`，退出码 0）
  - [evidence/runs/unittest.txt](evidence/runs/unittest.txt)（13 项单元测试，退出码 0）
  - [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)（`-O` 优化模式 13 项单元测试，退出码 0）
  - [evidence/runs/cli.txt](evidence/runs/cli.txt) 与结构化输出 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 完整性校验清单：[evidence/SHA256SUMS](evidence/SHA256SUMS)
