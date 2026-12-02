# 硬件规格与官方架构资料笔记（`09.01`）

检索时间：`2026-12-02T16:25:00+08:00`（`Asia/Shanghai`）。

> **为什么本节不以单一算法论文为主来源？**
> 本节主题是“机内互联物理拓扑（PCIe、NVLink、NVSwitch、GPUDirect P2P／RDMA 亲和性）与集合通信传输路径选择”。它由硬件总线规范（PCI-SIG PCIe Base Specification）、系统与驱动工具规格（NVIDIA `nvidia-smi`、CUDA GPUDirect RDMA、DGX／HGX H100 系统架构）以及集合通信库实现（NCCL `src/graph/` 与 `src/transport/`）共同决定，而非某一篇单一的学术算法论文。按 `docs/EDITORIAL.md` 规定，本笔记以 PCI-SIG 规范、NVIDIA 官方架构与用户文档以及固定 commit 的 NCCL 源码为一手依据。

---

## 1. PCIe 总线速率、编码开销与单向／双向带宽口径

来源：PCI-SIG PCIe Base Specification（Gen3／Gen4／Gen5／Gen6 公开速率参数）与 NCCL `src/graph/topo.cc:637-649, 741-750`（commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）。

1. **物理层符号速率与线路编码**：
   - PCIe 是全双工（full-duplex）串行差分点对点链路，每条 lane 有独立的一对发送（TX）和一对接收（RX）差分线。
   - **重要口径区分**：
     - **单向（Unidirectional）带宽**：仅沿 TX 或 RX 一个方向传输时的速率。
     - **双向（Bidirectional）带宽**：TX 与 RX 同时满载之和，等于单向带宽的 `2×`。工程宣传材料常直接标“PCIe Gen5 x16 = 128 GB/s”，这其实是忽略编码开销后的**双向理论值**；单向 `cudaMemcpy` 或单向环发送绝对不可能超过单向理论上限。
   - Gen3／Gen4／Gen5 使用 **128b/130b** 线路编码（每传输 130 bit 物理符号承载 128 bit 有效数据，物理层编码开销 `2/130 ≈ 1.54%`）。
   - 单向物理层有效载荷速率计算公式（十进制 `GB/s = 10^9 B/s`）：
     $$\mathrm{BW}_{\text{raw, uni}}(\text{GB/s}) = \frac{W \times R_{\text{GT/s}} \times (128 / 130)}{8}$$
     其中 $W$ 为 lane 数（常见 GPU／高端网卡为 `x16`），$R_{\text{GT/s}}$ 为每 lane 符号速率。

2. **各代 PCIe x16 理论值与 NCCL 内部有效值对照**：

| PCIe 代际 | 每 lane 速率 | 线路编码 | x16 单向物理有效载荷 | x16 双向物理有效载荷 | NCCL `kvDictPciGen` (`×100 Mbps/lane`) | NCCL 建模单向有效带宽 (`width * speed / 80.0`) | NCCL 有效率（相对物理有效载荷） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gen3 x16 | `8.0 GT/s` | 128b/130b | `15.754 GB/s`（常称 `~16`） | `31.508 GB/s`（常称 `~32`） | `60` | `12.0 GB/s` | `76.2%` |
| Gen4 x16 | `16.0 GT/s` | 128b/130b | `31.508 GB/s`（常称 `~32`） | `63.015 GB/s`（常称 `~64`） | `120` | `24.0 GB/s` | `76.2%` |
| Gen5 x16 | `32.0 GT/s` | 128b/130b | `63.015 GB/s`（常称 `~64`） | `126.031 GB/s`（常称 `~128`） | `240` | `48.0 GB/s` | `76.2%` |
| Gen6 x16 | `64.0 GT/s` | PAM4／FLIT（242B/256B 等） | `~121 GB/s`（常称 `~128`） | `~242 GB/s`（常称 `~256`） | `480` | `96.0 GB/s` | `~79%` |

3. **为什么实际有效吞吐明显低于物理层理论值？**
   - 事务层包（TLP，Transaction Layer Packet）包头（12–16 B，对 128 B／256 B Max Payload Size 带来约 5%–12% 开销）、数据链路层包（DLLP）流控与 ACK、LCRC 校验及 DMA 引擎调度开销。
   - **Intel CPU Root Complex P2P 额外惩罚**：NCCL `src/graph/topo.h:42-44` 与 `src/graph/search.cc:88-91` 明确注释：`Intel CPU convert GPU P2P traffic into 64B PCI TLPs, so GPU to GPU traffic consumes more PCI bandwidth`，并按 `INTEL_P2P_OVERHEAD(bw) = bw * 6 / 5` 对跨 Intel CPU Root Complex（`PATH_PHB`）的 GPU P2P 扣减额外 20% 链路预算（等效可用带宽降为 `5/6 ≈ 83.3%`）。

---

## 2. NVLink 代际演进与 NVSwitch 全二分互联

来源：NVIDIA 官方产品架构文档（A100／DGX H100／B200 规格，检索日 `2026-12-02`）与 NCCL `src/graph/topo.h:21-27, 314-324`（`ncclTopoNVLinkBw`）。

| GPU 平台（SXM 形态） | NVLink 代际 | 单卡 NVLink 条数 | 官方单卡单向原始带宽 | 官方单卡双向原始带宽 | NCCL 单条有效单向带宽 | NCCL 单卡总有效单向带宽 | 8 卡机内交换矩阵 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A100 SXM4 (`sm_80`) | Gen3 | `12` | `300 GB/s` | `600 GB/s` | `20.0 GB/s` (`SM80_NVLINK_BW`) | `240.0 GB/s` | 6 × 2nd-Gen NVSwitch（DGX A100） |
| H100 SXM5 (`sm_90`) | Gen4 | `18` | `450 GB/s` | `900 GB/s` | `20.6 GB/s` (`SM90_NVLINK_BW`) | `370.8 GB/s` | 4 × 4th-Gen NVSwitch（DGX／HGX H100） |
| B200 SXM (`sm_100`) | Gen5 | `18` | `900 GB/s` | `1800 GB/s`（`1.8 TB/s`） | `40.1 GB/s` (`SM100_NVLINK_BW`) | `721.8 GB/s` | 5th-Gen NVSwitch（HGX B200／NVL72） |

- **NVSwitch 的核心意义（全二分、无阻塞）**：
  - 在 8 卡 DGX／HGX H100 上，每张 H100 SXM5 的 18 条 NVLink 均匀连接到板载的 4 颗 4th-Gen NVSwitch 芯片（交叉矩阵）。
  - 任意两张 GPU 之间都等价于直连高速交换域，形成**全二分无阻塞（non-blocking full-bisection）**互联：8 张 GPU 可以同时以各自满额 `450 GB/s` 单向（`900 GB/s` 双向）速率向任意配对目标通信，不会像 PCIe 树那样出现跨 CPU Host Bridge 或跨 NUMA UPI 瓶颈。
  - 在 `nvidia-smi topo -m` 中，这 8 张卡两两之间全部显示为 `NV18`；在 NCCL 拓扑图中（`src/graph/topo.cc:963-972`），它们汇聚到逻辑节点 `NVS`，彼此路径类型统一为 `PATH_NVL`（`1`）。

---

## 3. `nvidia-smi topo -m` 拓扑标签与 NCCL `PATH_*` 的对应与差异

来源：NVIDIA System Management Interface（`nvidia-smi`）官方文档与 NCCL `src/include/graph.h:119-158`、`src/graph/topo.cc:36`。

| `nvidia-smi topo -m` 标签 | 官方含义（距离由近到远） | 对应 NCCL `PATH_*` 枚举与数值 | 关键差异与注意点 |
| --- | --- | --- | --- |
| `X` | 设备自身（Self） | `PATH_LOC = 0` | 同一设备 |
| `NV#`（如 `NV12`、`NV18`） | 经 `#` 条绑定 NVLink 互联（直连或经 NVSwitch） | `PATH_NVL = 1`（直连／NVSwitch）；`PATH_NVB = 2`（经 1 跳中间 GPU 中转 NVLink） | `nvidia-smi` 显示链路条数；NCCL 另区分 `NVB`（1 跳中转）与 `C2C`（`PATH_C2C = 3`，Grace CPU–GPU 互联） |
| `PIX` | 最多经过**单个 PCIe 交换机（bridge／switch）** | `PATH_PIX = 4` | 同交换机直通，PCIe 下最优 P2P 与 GDR 路径 |
| `PXB` | 经过**多个 PCIe 交换机**，但**不经过 PCIe Host Bridge** | `PATH_PXB = 5` | 多跳 PCIe 交换机级联，仍在同一 Root Port 下 |
| `PHB` | 经过 **PCIe Host Bridge**（通常指 CPU 内部 Root Complex） | `PATH_PHB = 8` | 必须穿过 CPU 根复合体 |
| `NODE` | 同一 NUMA 节点内，跨越不同 PCIe Host Bridge 之间的互联 | 归入 `PATH_PHB = 8`（同 CPU NUMA 节点） | `nvidia-smi` 细分了同 NUMA 跨 Host Bridge（`NODE`）；NCCL 将同一 NUMA 节点内的 `CPU` 建模为单节点，故统一判为 `PATH_PHB` |
| `SYS` | 跨越不同 NUMA 节点之间的 SMP 互联（Intel QPI／UPI、AMD xGMI／Infinity Fabric） | `PATH_SYS = 9` | 机内最慢且最易发生多流争用的路径 |
| （无直接对应） | — | `PATH_P2C = 6`、`PATH_PXN = 7` | NCCL 专有扩展：`P2C` 为 C2C+PCIe 路径；`PXN` 为通过同机 NVLink 邻居 GPU 代理访问远端 NIC 的路径 |

---

## 4. PCIe ACS、IOMMU 与 P2P 回退到 SHM（宿主机内存两跳）的机理

来源：NVIDIA NCCL User Guide — *Troubleshooting*（*PCI Access Control Services (ACS)* & *IOMMU*）与 *Environment Variables*（`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`），及 NCCL `src/graph/paths.cc:382-439, 775-805`、`src/transport/p2p.cc:130-214`、`src/transport/shm.cc:53-83`。

1. **PCIe ACS（Access Control Services）**：
   - ACS 是 PCIe 规范中的安全隔离机制，旨在防止虚拟机直通设备绕过 IOMMU 直接互相读写内存。
   - 当 PCIe 交换机端口开启 ACS（尤其是 Upstream Forwarding／Redirect）时，原本应该在 `SW0` 内部直接转发的 `GPU0 -> GPU1`（`PIX`）P2P TLP 数据包，会被强制上送至 CPU Root Complex 进行地址检查再折返。
   - 后果：直接摧毁 PCIe 交换机本地转发优势，带宽暴跌、延迟飙升，在部分主板／BIOS／IOMMU 组合下甚至直接导致 P2P 挂死（hang）或被 NVML／CUDA 判定 P2P 不可用。
2. **IOMMU（Intel VT-d／AMD-Vi）**：
   - 非透传模式（未配置 `iommu=pt`）会拦截设备 DMA 进行页表翻译，阻碍或显著拖慢 GPU BAR1 空间的 P2P 映射。裸金属 AI 训练节点官方建议在 BIOS 关闭 VT-d／AMD-Vi 或在内核启动参数设置 `intel_iommu=on iommu=pt`（AMD 为 `amd_iommu=on iommu=pt`）并关闭 PCIe ACS。
3. **为什么 `nvidia-smi topo -p2p p` 显示 `OK` 仍可能回退或异常？**
   - `nvidia-smi topo -p2p p` 仅报告驱动层能力判断；即使返回 `OK`，若满足以下任一条件，NCCL 仍会跳过 P2P 并回退到 `SHM`：
     - 拓扑距离超过 `NCCL_P2P_LEVEL`（默认 `PATH_PXB`，因此同机 `PHB` 与 `SYS` 路径默认禁用 P2P！）；
     - 环境变量设置了 `NCCL_P2P_DISABLE=1`；
     - 物理 PCIe ACS／IOMMU 造成硬件级路由受阻，触发超时或运行期卡死。
4. **回退到 `SHM`（Shared Memory）的真实代价**：
   - 正常 GPUDirect P2P：`GPU_src HBM --(单跳 PCIe/NVLink)--> GPU_dst HBM`。
   - 回退 `SHM`：`GPU_src HBM --(DMA 写, 经 PCIe/UPI)--> 宿主机锁定内存 `/dev/shm`（默认分配在接收端 NUMA，见 `shm.cc:56` `SHM_LOCALITY=SHM_RECV_SIDE`）--(DMA 读, 经 PCIe)--> GPU_dst HBM`。
   - 代价包括：双倍 PCIe 穿越、占用宿主机 DRAM 读写带宽（放大内存通道压力）、额外的 CPU 代理／同步延迟；当跨 NUMA（`SYS`）时，每字节还必须穿过有限带宽的 UPI／Infinity Fabric 链路。

---

## 5. Rail-Aligned（轨道对齐）的 GPU–NIC PCIe 交换机亲和性

来源：NVIDIA *GPUDirect RDMA Documentation*（*Supported Systems / Design Considerations*）、NVIDIA *DGX H100 User Guide* 与 *DGX SuperPOD Reference Architecture*，以及 NCCL `src/graph/paths.cc:494-579, 825-870`。

1. **GPUDirect RDMA 的拓扑分级**：
   - **最优（同 PCIe 交换机 `PIX` 或多级交换机 `PXB`）**：NIC 直接通过 PCIe 交换机读写同交换机下 GPU 的 BAR1／HBM 显存，数据**完全不经过 CPU Root Complex 与跨 Socket UPI**。
   - **次优（跨 CPU Host Bridge `PHB`）**：数据必须进出 CPU 根复合体，P2P 读性能在多代 CPU 上存在明显退化。NCCL 默认 `netGdrLevel = PATH_PXB`（`paths.cc:536`），因此默认对 `PHB` 与 `SYS` 禁用直接 GDR！
   - **最差（跨 Socket `SYS`）**：跨越 UPI／QPI 互联，吞吐受限且易触发严重争用或硬件不支持。
2. **DGX／HGX H100 的 Rail-Aligned 物理设计**：
   - 8 张 H100 GPU 搭配 8 个 400 Gb/s ConnectX-7 端口（对应集群中的 Rail 0 至 Rail 7）。
   - 硬件上将每张 GPU 与其对应的本地 ConnectX-7 网卡放置在**同一个 PCIe Gen5 交换机下**（`GPU i <-> NIC i` 为 `PIX`）。
   - 跨机集合通信（如 DP AllReduce、PP 点对点、EP All-to-All）时，节点 A 的 `GPU i` 走 `NIC i` 经 Rail `i` 交换机直达节点 B 的 `NIC i -> GPU i`，做到机内 **0 CPU Host Bridge 穿越、0 UPI 穿越**。
   - 若容器调度或 `NCCL_IB_HCA` 配置错误导致 `GPU 0` 绑定了 `CPU1` 下的 `NIC 4`（`SYS`）：
     - 在纯 PCIe 机器上，直接触发 `distance (PATH_SYS) > netGdrLevel (PATH_PXB)`，GDR 被禁用，数据退化为 `GPU0 -> CPU0 内存 -> UPI -> CPU1 -> NIC4`；即便强行放开 `NCCL_NET_GDR_LEVEL=SYS`，8 路 400 Gb/s（单路约 48 GB/s 有效）流量争抢 `22–40 GB/s` 的 UPI 链路也会立刻把跨机带宽打穿。
     - 在 NVSwitch 机器上，NCCL 会启用 **PXN（`PATH_PXN`，`paths.cc:829-856`）**：由 `GPU 0` 先经高速 NVLink 把数据发给与 `NIC 4` 同交换机的本地 `GPU 4`，再由 `GPU 4` 通过 `PIX` GDR 发给 `NIC 4`，从而避开慢速 CPU／UPI！
