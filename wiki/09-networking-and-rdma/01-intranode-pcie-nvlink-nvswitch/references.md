# 参考资料与证据

主题：机内互联拓扑（PCIe、NVLink、NVSwitch、GPUDirect P2P／RDMA 与同机亲和放置）。检索时间：`2026-12-02T16:25:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | PCIe Gen3／Gen4／Gen5 x16 采用 `128b/130b` 线路编码，单向原始载荷为 `15.754`/`31.508`/`63.015 GB/s`（双向 `2×`）；NCCL 建模有效单向带宽为 `bw = width * speed / 80.0`（`12.0`/`24.0`/`48.0 GB/s`，Gen6 为 `96.0 GB/s`） | PCI-SIG PCIe Base Specification；NCCL `351f33fd` [`src/graph/topo.cc#L637-L649`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L637-L649)、[`#L729-L795`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L729-L795) | [paper-notes.md](evidence/paper-notes.md)、[master-src-graph-topo.cc-L637-L649.txt](evidence/upstream/nccl/master-src-graph-topo.cc-L637-L649.txt)、[master-src-graph-topo.cc-L729-L795.txt](evidence/upstream/nccl/master-src-graph-topo.cc-L729-L795.txt) | 理论物理载荷与 NCCL 内部静态模型值，非特定主板的实机测量值 |
| S2 | A100 SXM4（12×NVLink3，600 GB/s 双向）、H100 SXM5（18×NVLink4，900 GB/s 双向，4×4th-Gen NVSwitch 全二分）、B200（18×NVLink5，1.8 TB/s 双向）；NCCL 单条有效单向分别为 `20.0`/`20.6`/`40.1 GB/s` | NVIDIA DGX H100 User Guide & NVLink 架构文档；NCCL `351f33fd` [`src/graph/topo.h#L19-L92`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.h#L19-L92)、[`#L314-L325`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.h#L314-L325)、[`src/graph/topo.cc#L925-L985`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L925-L985) | [paper-notes.md](evidence/paper-notes.md)、[master-src-graph-topo.h-L19-L92.txt](evidence/upstream/nccl/master-src-graph-topo.h-L19-L92.txt)、[master-src-graph-topo.h-L314-L325.txt](evidence/upstream/nccl/master-src-graph-topo.h-L314-L325.txt)、[master-src-graph-topo.cc-L925-L985.txt](evidence/upstream/nccl/master-src-graph-topo.cc-L925-L985.txt) | 针对 SXM 形态与板载 NVSwitch；PCIe 形态 GPU 无全二分 NVSwitch |
| S3 | `nvidia-smi topo -m` 链路标签（`X`/`NV#`/`PIX`/`PXB`/`PHB`/`NODE`/`SYS`）与 NCCL 有序枚举 `PATH_LOC(0)..PATH_DIS(11)` 的精确对应及 `NODE→PHB` 归并 | NVIDIA `nvidia-smi` 官方文档；NCCL `351f33fd` [`src/include/graph.h#L119-L160`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/graph.h#L119-L160)、[`src/graph/topo.cc#L34-L37`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc#L34-L37) | [master-src-include-graph.h-L119-L160.txt](evidence/upstream/nccl/master-src-include-graph.h-L119-L160.txt)、[master-src-graph-topo.cc-L34-L37.txt](evidence/upstream/nccl/master-src-graph-topo.cc-L34-L37.txt) | NCCL 另含 `NVB`/`C2C`/`P2C`/`PXN` 扩展枚举 |
| S4 | NCCL `ncclTopoSetPaths` 将 `PCI↔PCI` 升为 `PATH_PXB`、`PCI↔CPU` 升为 `PATH_PHB`、`LINK_SYS` 升为 `PATH_SYS`，并按 `(type ASC, bw DESC, hops ASC)` 松弛 | NCCL `351f33fd` [`src/graph/paths.cc#L52-L148`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L52-L148) | [master-src-graph-paths.cc-L52-L148.txt](evidence/upstream/nccl/master-src-graph-paths.cc-L52-L148.txt)、[source-notes.md](evidence/source-notes.md) | 对应 `v2.32.7-1` 默认分支实现 |
| S5 | NCCL `ncclTopoCheckP2p` 默认 `p2pLevel = PATH_PXB`（拒绝跨 `PHB`/`SYS` 做 P2P），受 `NCCL_P2P_DISABLE`/`NCCL_P2P_LEVEL` 与 NVML `p2pStatusRead/Write` 约束；`p2pRead` 默认仅在 Ampere `sm_80` + `PATH_NVL` 开启 | NCCL `351f33fd` [`src/graph/paths.cc#L264-L462`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L264-L462)、[`src/transport/p2p.cc#L340-L357`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L340-L357)、[`#L403-L455`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L403-L455) | [master-src-graph-paths.cc-L264-L462.txt](evidence/upstream/nccl/master-src-graph-paths.cc-L264-L462.txt)、[master-src-transport-p2p.cc-L340-L357.txt](evidence/upstream/nccl/master-src-transport-p2p.cc-L340-L357.txt)、[master-src-transport-p2p.cc-L403-L455.txt](evidence/upstream/nccl/master-src-transport-p2p.cc-L403-L455.txt) | 仅在 AMD x86 且 `DEV.count <= 2` 时默认放宽为 `PATH_SYS` |
| S6 | P2P 不可用时，NCCL `selectTransport` 按 `p2p → shm → net` 顺序回退到 `shmTransport`（宿主机 `/dev/shm` 两跳），`ncclTopoComputePaths` 调用 `addInterStep(CPU)` 改道绕行本地 CPU | NCCL `351f33fd` [`src/transport.cc#L15-L45`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport.cc#L15-L45)、[`src/transport/p2p.cc#L129-L215`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L129-L215)、[`src/transport/shm.cc#L53-L84`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/shm.cc#L53-L84)、[`src/graph/paths.cc#L734-L878`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L734-L878) | [master-src-transport.cc-L15-L45.txt](evidence/upstream/nccl/master-src-transport.cc-L15-L45.txt)、[master-src-transport-p2p.cc-L129-L215.txt](evidence/upstream/nccl/master-src-transport-p2p.cc-L129-L215.txt)、[master-src-transport-shm.cc-L53-L84.txt](evidence/upstream/nccl/master-src-transport-shm.cc-L53-L84.txt)、[master-src-graph-paths.cc-L734-L878.txt](evidence/upstream/nccl/master-src-graph-paths.cc-L734-L878.txt) | 依赖容器共享同一 `hostHash` 与 `shmDev` 且 `NCCL_SHM_DISABLE != 1` |
| S7 | Intel CPU Root Complex 将 GPU P2P 拆分为 64 B TLP，NCCL 在 `PATH_PHB` 上按 `INTEL_P2P_OVERHEAD(bw) = bw * 6 / 5` 计账 | NCCL `351f33fd` [`src/graph/topo.h#L42-L44`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.h#L42-L44)、[`src/graph/search.cc#L81-L120`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc#L81-L120) | [master-src-graph-topo.h-L19-L92.txt](evidence/upstream/nccl/master-src-graph-topo.h-L19-L92.txt)、[master-src-graph-search.cc-L81-L120.txt](evidence/upstream/nccl/master-src-graph-search.cc-L81-L120.txt) | 仅触发于 `PATH_PHB` + Intel x86 CPU + GPU 起点 |
| S8 | PCIe ACS 与非透传 IOMMU 会将本地 PCIe P2P／GDR 流量重定向至 Root Complex 导致带宽暴跌或挂死；`nvidia-smi topo -p2p p` 为 `OK` 并不保证免受 ACS／层级门限影响 | NVIDIA NCCL User Guide — *Troubleshooting (PCI ACS / IOMMU)*；NVIDIA GPUDirect RDMA Docs | [paper-notes.md](evidence/paper-notes.md) | 取决于具体主板 BIOS、PCIe Switch 固件与内核 `iommu=pt` 设置 |
| S9 | 轨道对齐（Rail-Aligned）将 GPU 与本地 NIC 置于同 PCIe 交换机（`PIX`）；NCCL `ncclTopoCheckGdr` 默认 `netGdrLevel = PATH_PXB`，跨路错配时纯 PCIe 机关闭 GDR，NVSwitch 机则可通过 PXN（`PATH_PXN`）经 NVLink 邻居 GPU 中继 | NVIDIA DGX H100 User Guide / GPUDirect RDMA Docs；NCCL `351f33fd` [`src/graph/paths.cc#L494-L580`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L494-L580)、[`#L825-L870`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/paths.cc#L825-L870) | [master-src-graph-paths.cc-L494-L580.txt](evidence/upstream/nccl/master-src-graph-paths.cc-L494-L580.txt)、[master-src-graph-paths.cc-L734-L878.txt](evidence/upstream/nccl/master-src-graph-paths.cc-L734-L878.txt) | PXN 仅在同机存在与该 NIC 距离 `<= PXB` 且直连 NVLink 的邻居 GPU 时生效 |

## 源码记录

- **官方仓库与远端 URL**：`https://github.com/NVIDIA/nccl.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（本地读取校验时间 `2026-12-02T16:24:03+08:00`）
- **本次只读校验命令与结果**：
  - `git -C .cache/upstream/nccl show -s --format='%H %ci %s' 351f33fd087e0c4d0cfb99f1c61dc13da7996c28` → `351f33fd087e0c4d0cfb99f1c61dc13da7996c28 2026-11-23 16:38:49 -0800 Merge v2.32.7-1 release into master`
  - `git -C .cache/upstream/nccl tag --points-at 351f33fd087e0c4d0cfb99f1c61dc13da7996c28` → `v2.32.7-1`
- **核验的默认分支**：`origin/master`
- **完整 commit SHA**：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
- **稳定版本／tag 与默认分支的关系**：该 `master` 顶点本身即为最新正式发布 tag `v2.32.7-1` 的合并提交，二者代码完全一致。
- **相关文件、函数、配置与实际执行路径**：
  - `src/include/graph.h`：`PATH_LOC`..`PATH_DIS` 路径等级常量
  - `src/graph/topo.h`：链路有效带宽常量、`INTEL_P2P_OVERHEAD`、`ncclTopoNVLinkBw`
  - `src/graph/topo.cc`：`topoPathTypeStr`、`kvDictPciGen`、`ncclTopoAddPci`、`ncclTopoAddNvLinks`、`ncclTopoGetLocalGpu`
  - `src/graph/paths.cc`：`ncclTopoSetPaths`、`ncclGetLevel`、`ncclGetUserP2pLevel`、`ncclTopoCheckP2p`、`ncclTopoCheckGdr`、`ncclTopoComputePaths`（SHM 绕行 CPU 与 PXN 中继）
  - `src/transport/p2p.cc`：`p2pCanConnect`、`p2pGetInfo`、`p2pSendSetup`（`NCCL_P2P_READ` vs `NCCL_P2P_WRITE`）
  - `src/transport/shm.cc`：`shmCanConnect`、`NCCL_SHM_DISABLE`、`NCCL_SHM_LOCALITY`
  - `src/transport.cc`：`ncclTransports[]` 优先级与 `selectTransport` 回退循环
  - `src/graph/search.cc`：`followPath` 中 `INTEL_P2P_OVERHEAD` 计账逻辑
- **固定 commit 的源码永久链接**：全部 17 处固定 commit 永久链接与文件级／片段级 SHA-256 完整记录于 [evidence/source-manifest.json](evidence/source-manifest.json)。
- **本地归档片段、来源标注与许可证**：17 份逐行无改动摘录与上游许可证 [LICENSE.txt](evidence/upstream/nccl/LICENSE.txt)（`Apache-2.0`，部分历史代码保留 `BSD-3-Clause`）归档在 [evidence/upstream/nccl/](evidence/upstream/nccl/)；源码逐函数阅读笔记见 [evidence/source-notes.md](evidence/source-notes.md)。

## 论文记录与阅读笔记

本节主题为机内物理互联拓扑架构与集合通信传输路径选择，不涉及单一特定算法论文，而是以 PCI-SIG 总线规范、NVIDIA 硬件与系统官方文档以及固定 commit 的 NCCL 官方实现作为一手语义依据（符合 `docs/EDITORIAL.md` 论文与算法核验条款）。系统硬件规格、带宽换算、ACS／IOMMU 机理与轨道对齐设计整理于 [evidence/paper-notes.md](evidence/paper-notes.md)。

## 官方文档与其他资料

1. **NVIDIA NCCL User Guide — Environment Variables（`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_NET_GDR_LEVEL`）**
   - URL：`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html`
   - 访问日期：`2026-12-02`
   - 支撑论断：S5、S9；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
2. **NVIDIA NCCL User Guide — Troubleshooting（PCI Access Control Services / IOMMU / `nvidia-smi topo -p2p p`）**
   - URL：`https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html`
   - 访问日期：`2026-12-02`
   - 支撑论断：S8；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
3. **NVIDIA GPUDirect RDMA Documentation（PCIe Switch vs Root Complex vs Cross-Socket Topology）**
   - URL：`https://docs.nvidia.com/cuda/gpudirect-rdma/index.html`
   - 访问日期：`2026-12-02`
   - 支撑论断：S8、S9；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
4. **NVIDIA DGX H100 User Guide（4×4th-Gen NVSwitch、18×NVLink 900 GB/s、8×ConnectX-7 Rail-Optimized Topology）**
   - URL：`https://docs.nvidia.com/dgx/dgxh100-user-guide/`
   - 访问日期：`2026-12-02`
   - 支撑论断：S2、S9；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
5. **NVIDIA System Management Interface (`nvidia-smi topo -m`) Documentation**
   - URL：`https://docs.nvidia.com/deploy/nvidia-smi/index.html`
   - 访问日期：`2026-12-02`
   - 支撑论断：S3；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
6. **PCI-SIG PCIe Base Specification（Gen3／Gen4／Gen5 8/16/32 GT/s & 128b/130b Encoding）**
   - URL：`https://pcisig.com/specifications`
   - 访问日期：`2026-12-02`
   - 支撑论断：S1；笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- 上游源码清单与 SHA-256：[evidence/source-manifest.json](evidence/source-manifest.json)
- 静态检查与单测原始日志：[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[cli.txt](evidence/runs/cli.txt)
- CPU 解析模型完整 JSON 原始输出：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 全节文件完整性校验和清单：[evidence/SHA256SUMS](evidence/SHA256SUMS)
- 可重建 Mermaid 图源：[figures/intranode-topology.mmd](figures/intranode-topology.mmd)
