# NCCL 源码核验笔记（`09.01`）

- 官方仓库：`https://github.com/NVIDIA/nccl.git`
- 核验分支：`origin/master`
- 固定 commit：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（合并发布 tag `v2.32.7-1`，提交时间 `2026-11-23T16:38:49-08:00`）
- 本地拉取时间：`2026-12-02T15:23:12+08:00`
- 许可证：`Apache-2.0`（部分历史文件保留 BSD-3-Clause，详见 [LICENSE.txt](upstream/nccl/LICENSE.txt)）

---

## 1. 拓扑节点、链路与路径枚举（`graph.h`、`topo.h`、`topo.cc`）

1. **路径等级有序编号**（[master-src-include-graph.h-L119-L160.txt](upstream/nccl/master-src-include-graph.h-L119-L160.txt)）：
   - `PATH_LOC = 0`（本卡）
   - `PATH_NVL = 1`（直连 NVLink 或经 NVSwitch）
   - `PATH_NVB = 2`（经 1 跳中间 GPU 的 NVLink 中转）
   - `PATH_C2C = 3`（Grace NVLink-C2C）
   - `PATH_PIX = 4`（最多经过单个 PCIe 交换机）
   - `PATH_PXB = 5`（经过多个 PCIe 交换机，未经过 Host Bridge）
   - `PATH_P2C = 6`（GPU–NIC 经 C2C 到 CPU 再经 PCIe 到 NIC）
   - `PATH_PXN = 7`（GPU–NIC 经同机 NVLink 邻居 GPU 中转）
   - `PATH_PHB = 8`（经过 PCIe Host Bridge／CPU）
   - `PATH_SYS = 9`（经过跨 NUMA 的 SMP 互联，如 QPI／UPI）
   - `PATH_NET = 10`（跨机网络）
   - `PATH_DIS = 11`（不可达）
   - 字符串映射见 `topoPathTypeStr[]`（[master-src-graph-topo.cc-L34-L37.txt](upstream/nccl/master-src-graph-topo.cc-L34-L37.txt)）。

2. **关键带宽模型常数**（[master-src-graph-topo.h-L19-L92.txt](upstream/nccl/master-src-graph-topo.h-L19-L92.txt)、[master-src-graph-topo.h-L314-L325.txt](upstream/nccl/master-src-graph-topo.h-L314-L325.txt)）：
   - `LOC_BW = 5000.0`（GB/s，本地哨兵上限）
   - NVLink 单条有效单向带宽：`SM80_NVLINK_BW = 20.0`、`SM90_NVLINK_BW = 20.6`、`SM100_NVLINK_BW = 40.1`（GB/s）。
   - CPU 间互联单向有效带宽：`BDW_QPI_BW = 6.0`、`SKL_QPI_BW = 10.0`、`SRP_QPI_BW = 22.0`、`ERP_QPI_BW = 40.0`、`AMD_ZEN12_BW = 16.0`、`AMD_ZEN34_BW = 24.0`、`AMD_ZEN5_BW = 32.0`（GB/s）。
   - `INTEL_P2P_OVERHEAD(bw) = (bw * 6 / 5)`：在 `src/graph/search.cc:88-91`（[master-src-graph-search.cc-L81-L120.txt](upstream/nccl/master-src-graph-search.cc-L81-L120.txt)）中，只要 GPU 发起的 `PATH_PHB` 路径经过 Intel x86 CPU，PCIe 链路消耗按 `6/5` 计账，反映 Intel RC 将 GPU P2P 拆成 64 B TLP 带来的额外开销。

3. **PCIe 与 NVLink 边权构造**（[master-src-graph-topo.cc-L637-L649.txt](upstream/nccl/master-src-graph-topo.cc-L637-L649.txt)、[master-src-graph-topo.cc-L729-L795.txt](upstream/nccl/master-src-graph-topo.cc-L729-L795.txt)、[master-src-graph-topo.cc-L925-L985.txt](upstream/nccl/master-src-graph-topo.cc-L925-L985.txt)）：
   - `ncclTopoAddPci` 读取 sysfs 的 `link_width` 和 `link_speed`，查 `kvDictPciGen`（单位 `100 Mbps/lane`：Gen3=60、Gen4=120、Gen5=240、Gen6=480），按 `bw = width * speed / 80.0` 得到有效单向 GB/s（Gen3/4/5/6 x16 分别为 `12.0`／`24.0`／`48.0`／`96.0 GB/s`）。
   - `ncclTopoAddNvLinks` 若对端为 GPU，直接按 `count * nvlBw` 添加 `LINK_NVL`；若对端为 NVSwitch，则创建／复用逻辑 `NVS` 节点，并将 GPU 对应 `DEV` 节点与 `NVS` 以 `count * nvlBw` 双向相连。

---

## 2. 最优路径搜索与类型升级规则（`paths.cc:52-148`）

见 [master-src-graph-paths.cc-L52-L148.txt](upstream/nccl/master-src-graph-paths.cc-L52-L148.txt)：`ncclTopoSetPaths(baseNode, system)` 以每个关键节点（CPU、DEV、GPU、NET、NVS 等）为源做广度松弛：

1. 初始化：`basePath->type = PATH_LOC`、`basePath->bw = LOC_BW`、`basePath->count = 0`。
2. 沿出边 `link` 到 `remNode` 时计算候选路径指标：
   - 瓶颈带宽：`bw = std::min(path->bw, link->bw)`。
   - 候选路径类型升级规则（行 100–108）：
     - 起点：`newType = (link->type == LINK_NET) ? LINK_LOC : link->type`。
     - 若 `node->type == PCI && remNode->type == PCI`：`newType = PATH_PXB`（跨越多个 PCIe 交换机）。
     - 若 `link->type == LINK_PCI && (node->type == CPU || remNode->type == CPU)`：`newType = PATH_PHB`（跨越 CPU Host Bridge）。
     - 若 `node->type == DEV && path->type == PATH_NVL && newType == PATH_NVL && path->count == pathMaxLength`：`newType = PATH_NVB`（经 1 跳中间 GPU 的 NVLink 中转）。
     - 沿路径取最差等级：`newType = std::max(path->type, newType)`。
3. 字典序松弛条件（行 112–113）：
   - `(newType < remPath->type)` **或** `(newType == remPath->type && bw > remPath->bw)` **或** `(newType == remPath->type && bw == remPath->bw && path->count + 1 < remPath->count)`。
   - 换言之：**路径等级越小越优先 → 同等级下瓶颈带宽越大越优先 → 同带宽下跳数越少越优先**。

---

## 3. P2P 准入判定、环境变量与 SHM 回退链（`paths.cc`、`p2p.cc`、`shm.cc`、`transport.cc`）

1. **环境变量解析**（`ncclGetLevel` 与 `ncclGetUserP2pLevel`，[master-src-graph-paths.cc-L264-L462.txt](upstream/nccl/master-src-graph-paths.cc-L264-L462.txt)）：
   - `NCCL_P2P_DISABLE=1` 等价于把上限压到 `PATH_LOC`（完全禁止跨卡 P2P）。
   - `NCCL_P2P_LEVEL` 支持字符串 `LOC`..`SYS`（推荐）以及旧式数字 `0..5`（经 `levelsOldToNew[]` 映射）。
2. **`ncclTopoCheckP2p` 默认阈值与 NVML 复核**（`paths.cc:382-446`）：
   - **默认 `p2pLevel = PATH_PXB`**（不跨 CPU Host Bridge 做 P2P）。仅在 AMD x86 且设备数 `<= 2` 时放宽为 `PATH_SYS`。
   - 若用户设置 `NCCL_P2P_LEVEL`／`NCCL_P2P_DISABLE`，覆写 `p2pLevel`。
   - 判定：`if (path->type <= p2pLevel) *p2p = 1;`。
   - 若 `*p2p == 1`，进一步校验 `ncclNvmlDevicePairs[d1][d2].p2pStatusRead == NVML_P2P_STATUS_OK && p2pStatusWrite == NVML_P2P_STATUS_OK`；任一不通过则回落 `*p2p = 0`（对 NVLink 连接会报错提醒检查硬件或设置 `NCCL_IGNORE_DISABLED_P2P=1`）。
   - **`p2pRead` vs `p2pWrite`**（`paths.cc:441-445` & `p2p.cc:340-356, 411-447`）：默认仅在 Ampere (`sm_80`) 且 `PATH_NVL` 上开启 P2P Read（`NCCL_P2P_READ`），其余（含 PCIe 与 Hopper/Blackwell 默认）使用 P2P Write（`NCCL_P2P_WRITE`，可由 `NCCL_P2P_READ_ENABLE` 覆盖）。这是因为 PCIe 上发起 Posted Write 比 Non-Posted Read（需要等 Completion 包往返）延迟更低、带宽利用率更高。
3. **传输层回退顺序**（`src/transport.cc:15-44`、`src/transport/p2p.cc:129-214`、`src/transport/shm.cc:53-83`）：
   - `ncclTransports[] = { &p2pTransport, &shmTransport, &netTransport, &collNetTransport }`。
   - `selectTransport` 按序调用 `canConnect`：
     - 先查 `p2pCanConnect`（调用 `ncclTopoCheckP2p`、`ncclTopoCheckNet`、`cudaDeviceCanAccessPeer`）。
     - 若返回 `*ret == 0`，自动回落到 `shmCanConnect`（检查 `NCCL_SHM_DISABLE != 1`、同主机 `hostHash`、共享 `/dev/shm` 的 `shmDev`）。
     - 在 `ncclTopoComputePaths`（`paths.cc:776-787`）中，凡是 `p2p == 0` 的同机 GPU 对，其拓扑路径都会被 `addInterStep(system, CPU, cpu, GPU, p, GPU, g)` 改写为**强制绕行接收端本地 CPU**，真实反映 SHM 经宿主机内存两跳的物理流向。

---

## 4. GPUDirect RDMA 距离门限与 PXN 中继（`paths.cc:494-580, 825-870`）

- `ncclTopoCheckGdr`（[master-src-graph-paths.cc-L494-L580.txt](upstream/nccl/master-src-graph-paths.cc-L494-L580.txt)）：
  - 默认 `netGdrLevel = PATH_PXB`（在 C2C 平台且 `NCCL_NET_GDR_C2C=1` 时为 `PATH_P2C`），可被 `NCCL_NET_GDR_LEVEL` 覆盖。
  - 若 GPU 到 NIC 的距离 `distance > netGdrLevel`（例如 `PHB` 或 `SYS`），直接返回 `ncclTopoGdrModeDisable`；在 `ncclTopoComputePaths`（行 857–868）中，GDR 被禁用的 GPU–NIC 路径同样被 `addInterStep` 改道经过本地 CPU。
- **PXN（`PATH_PXN`）优化**（[master-src-graph-paths.cc-L734-L878.txt](upstream/nccl/master-src-graph-paths.cc-L734-L878.txt) 行 829–856）：
  - 当某张 GPU 想访问的 NIC 位于另一张同机 NVLink 邻居 GPU 的本地 PCIe 交换机下（`<= PATH_PXB` 且 GDR 启用），且该邻居 GPU 访问该 NIC 带宽更高或能避免穿越 CPU（`gpu->paths[NET][n].type > PATH_PXN`）时，NCCL 在 `GPU -> NIC` 方向插入该邻居 GPU 作为中转，生成 `PATH_PXN` 路径（`GPU_src --NVLink--> GPU_local --PIX GDR--> NIC`），彻底绕开慢速 CPU／UPI。
