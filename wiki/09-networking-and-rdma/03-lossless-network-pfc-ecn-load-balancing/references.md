# 参考资料与证据

主题：RoCEv2 无损网络里 PFC、ECN／DCQCN 与多路径负载均衡怎样避免丢包、拥塞与死锁？检索时间：`2026-12-02T16:30:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 经典 RoCEv2 RC QP 采用顺序接收与 Go-Back-N 重传，且 DCQCN 交换机分段线性 ECN 标记为 $p(q)=0\,(q\le K_{\min})$、$P_{\max}(q-K_{\min})/(K_{\max}-K_{\min})\,(K_{\min}<q\le K_{\max})$、$1\,(q>K_{\max})$，接收端每 $50\,\mu\text{s}$ 至多回发 1 个 CNP（BTH Opcode `0x81`），发送端以 $\alpha_{\text{init}}=1, g=1/256$ 执行 $R_T\leftarrow R_C, R_C\leftarrow R_C(1-\alpha/2)$ 及三阶段恢复 | Zhu et al., *Congestion Control for Large-Scale RDMA Deployments (DCQCN)*, ACM SIGCOMM 2015, DOI `10.1145/2785956.2787484`, Section 3 | [evidence/paper-notes.md](evidence/paper-notes.md) | 原始论文实验基于 40GbE 设定 $R_{AI}/R_{HAI}/B$，100G／400G 现代集群需按线速缩放参数；正文仿真已标清教学简化 |
| S2 | 生产级 RoCEv2 使用 DSCP-based PFC 跨越 L3 Clos 路由域；单靠 PFC 会引发受害者流队头阻塞、NIC 暂停帧风暴与循环缓冲死锁（"Yes, it happened!"），必须隔离广播／组播流并部署 PFC Watchdog | Guo et al., *RDMA over Commodity Ethernet at Scale*, ACM SIGCOMM 2016, DOI `10.1145/2934872.2934908`, Sections 3 & 4 | [evidence/paper-notes.md](evidence/paper-notes.md) | 来自微软生产数据中心 RoCEv2 实测经验；具体 Watchdog 超时阈值因交换机 ASIC 与业务 SLA 而异 |
| S3 | IEEE 802.1Qbb PFC 暂停时长单位 `1 quantum = 512 bit times`（100G 为 5.12 ns，400G 为 1.28 ns，`0` 为 `XON`，`1..65535` 为 `XOFF`），无损 Headroom 必须吸收往返传播、PFC 串行化、收发硬件反应及 1 帧 MTU 字节 | IEEE 802.1Qbb / IEEE 802.1Q Clause 36；本节复算脚本 | [evidence/paper-notes.md](evidence/paper-notes.md)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) | 硬件内部管线时延（`rx_proc_ns`／`tx_react_ns`）随具体交换机 ASIC 与光模块 FEC 模式变化，生产需对照厂商手册留足安全系数 |
| S4 | 大规模 AI 训练的低熵大象流在标准 5-Tuple ECMP 下发生严重哈希碰撞并困死 35%—50% 聚合带宽；Rail-Optimized Clos 消除同轨 Spine 流量，QP Scaling + E-ECMP（将目的 QP 纳入哈希）在大型 AllReduce 上最高带来约 40% 提升，逐包喷洒可消除碰撞但引入乱序挑战 | Gangidi et al., *RDMA over Ethernet for Distributed Training at Meta Scale*, ACM SIGCOMM 2024, DOI `10.1145/3651890.3672233` | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文数据来自 Meta 16K／24K GPU 400G RoCEv2 集群；本节练习二用独立同分布 CPU 仿真独立复现趋势，已与生产实测分开标注 |
| S5 | NCCL `v2.32.7-1` 在 RoCE/Ethernet 下将 `NCCL_IB_TC` 写入 `qpAttr.ah_attr.grh.traffic_class`（完整 8-bit ToS／TC，DSCP 26 + `ECT(0)` 对应 `106`），支持 `NCCL_IB_FIFO_TC` 独立配置控制流，并按 `NCCL_IB_ROCE_VERSION_NUM=2` 自动扫描非链路本地 GID | NVIDIA NCCL [`src/transport/net_ib/connect.cc` L13-L68, L276-L387, L493-L534, L1335-L1337](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L493-L534) | [connect.cc-params-and-gid.txt](evidence/upstream/nccl/connect.cc-params-and-gid.txt)、[connect.cc-qp-rtr-rts-tc-sl.txt](evidence/upstream/nccl/connect.cc-qp-rtr-rts-tc-sl.txt) | 对应 `origin/master`（tag `v2.32.7-1`，SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`） |
| S6 | NCCL `v2.32.7-1` 默认 `NCCL_IB_TIMEOUT=20`（$4.096\,\mu\text{s}\times 2^{20}\approx 4.295\,\text{s}$）与 `NCCL_IB_RETRY_CNT=7`（约 30 s 后报 `IBV_WC_RETRY_EXC_ERR`），并置 `rnr_retry=7`（无限次 RNR 重试） | NVIDIA NCCL [`src/transport/net_ib/connect.cc` L26-L34, L542-L552](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L542-L552)、[`common.h` L771-L776](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L771-L776) | [connect.cc-qp-rtr-rts-tc-sl.txt](evidence/upstream/nccl/connect.cc-qp-rtr-rts-tc-sl.txt)、[common.h-qp-selection-and-hints.txt](evidence/upstream/nccl/common.h-qp-selection-and-hints.txt) | 适用于 RC QP（`qp_type != IBV_QPT_UC`） |
| S7 | NCCL `v2.32.7-1` 中 `NCCL_IB_QPS_PER_CONNECTION` 默认 `1`（范围 `1..128`），而 `NCCL_IB_SPLIT_DATA_ON_QPS` 默认为 `0`（逐请求按 `id` 轮询选 QP）；仅置 `1` 时在 `ncclIbMultiSend` 按 128 B 对齐切分单条消息至全部 QP | NVIDIA NCCL [`src/transport/net_ib/common.cc` L23](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L23)、[`common.h` L450-L486](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L450-L486)、[`p2p.cc` L186-L198](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L186-L198) | [common.cc-split-qps-init.txt](evidence/upstream/nccl/common.cc-split-qps-init.txt)、[common.h-qp-selection-and-hints.txt](evidence/upstream/nccl/common.h-qp-selection-and-hints.txt)、[p2p.cc-multisend-ar-and-qp-split.txt](evidence/upstream/nccl/p2p.cc-multisend-ar-and-qp-split.txt) | 早期 NCCL 版本默认 `NCCL_IB_SPLIT_DATA_ON_QPS=1`，与当前 `v2.32.7-1` 默认 `0` 存在版本差异，正文已明确标注 |
| S8 | NCCL `v2.32.7-1` 在 InfiniBand 默认开启自适应路由（`ar=1`）、在 RoCE/Ethernet 默认关闭（`ar=0`）；开启 `AR` 且未启用端到端 `NCCL_IB_OOO_RQ=1` 时，对超过 `ncclIbArThreshold=8192 B` 的发送追加独立尾部 `IBV_WR_RDMA_WRITE_WITH_IMM` 完成栅栏 | NVIDIA NCCL [`src/transport/net_ib/init.cc` L12-L16, L594-L637](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/init.cc#L594-L637)、[`p2p.cc` L14, L142-L159](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L142-L159) | [init.cc-adaptive-routing-and-ooo.txt](evidence/upstream/nccl/init.cc-adaptive-routing-and-ooo.txt)、[p2p.cc-multisend-ar-and-qp-split.txt](evidence/upstream/nccl/p2p.cc-multisend-ar-and-qp-split.txt) | `NCCL_IB_OOO_RQ=1` 依赖 `IB_PROVIDER_MLX5` 与双端硬件支持 |
| S9 | 练习一 4 种阈值／净空仿真与练习二 9 组 Clos 负载均衡对比的所有数值与断言均在本地标准库 Python CPU 环境下实测复现 | 本地参考实现与测试套件 | [code/answers.py](code/answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt) | CPU 离散仿真与解析计算，不直接等同于特定交换机／网卡硬件实测延迟 |

## 源码记录

- **官方仓库与远端 URL**：NVIDIA NCCL（`https://github.com/NVIDIA/nccl.git`）
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`，位于只读缓存 `.cache/upstream/nccl`）
- **本次检查命令与结果记录**：`git -C .cache/upstream/nccl show -s --format="%H%n%ci%n%s%n%D" 351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（返回 `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`，`2026-11-23 16:38:49 -0800`，`Merge v2.32.7-1 release into master`）
- **核验的默认分支**：`origin/master`
- **完整 commit SHA**：`351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
- **稳定版本／tag 与默认分支的关系**：该 commit 同时指向正式发布 tag **`v2.32.7-1`**，默认分支与最新稳定发布标签一致。
- **相关文件、函数、配置与实际执行路径**：
  - `src/transport/net_ib/connect.cc`：`NCCL_IB_GID_INDEX`、`NCCL_IB_ROCE_VERSION_NUM`、`NCCL_IB_TIMEOUT`、`NCCL_IB_RETRY_CNT`、`NCCL_IB_SL`、`NCCL_IB_TC`、`NCCL_IB_FIFO_TC`、`NCCL_IB_ECE_ENABLE`、`NCCL_IB_QPS_PER_CONNECTION`、`ncclIbRoceGetVersionNum`、`ncclIbGetGidIndex`、`ncclIbQpRtr`、`ncclIbQpRts`、`ncclIbConnectImpl`、`ncclIbAcceptImpl`
  - `src/transport/net_ib/common.cc` 与 `src/transport/net_ib/common.h`：`NCCL_IB_SPLIT_DATA_ON_QPS`、`ncclIbBaseCommInit`、`ncclIbCommBaseGetNqpsPerRequest`、`ncclIbCommBaseGetQpForRequest`、`printIbWcStatusHint`
  - `src/transport/net_ib/init.cc`：`NCCL_IB_ADAPTIVE_ROUTING`、`NCCL_IB_OOO_RQ`、`ncclIbInitDevices`
  - `src/transport/net_ib/p2p.cc`：`NCCL_IB_AR_THRESHOLD`、`ncclIbArThreshold`、`ncclIbMultiSend`
- **固定 commit 的源码永久链接**：
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L13-L112>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L480-L560>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.cc#L21-L115>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/common.h#L447-L505>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/init.cc#L584-L639>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L80-L273>
- **本地归档片段、来源标注与许可证**：
  - 元数据索引：[evidence/upstream/nccl/SOURCE_METADATA.json](evidence/upstream/nccl/SOURCE_METADATA.json)
  - 许可证原文：[evidence/upstream/nccl/LICENSE.txt](evidence/upstream/nccl/LICENSE.txt)（Apache-2.0 为主，部分组件为 BSD-3-Clause）
  - 源码节选：[connect.cc-params-and-gid.txt](evidence/upstream/nccl/connect.cc-params-and-gid.txt)、[connect.cc-qp-rtr-rts-tc-sl.txt](evidence/upstream/nccl/connect.cc-qp-rtr-rts-tc-sl.txt)、[common.cc-split-qps-init.txt](evidence/upstream/nccl/common.cc-split-qps-init.txt)、[common.h-qp-selection-and-hints.txt](evidence/upstream/nccl/common.h-qp-selection-and-hints.txt)、[init.cc-adaptive-routing-and-ooo.txt](evidence/upstream/nccl/init.cc-adaptive-routing-and-ooo.txt)、[p2p.cc-multisend-ar-and-qp-split.txt](evidence/upstream/nccl/p2p.cc-multisend-ar-and-qp-split.txt)

## 论文记录与阅读笔记

1. **Zhu et al. (2015)** — *Congestion Control for Large-Scale RDMA Deployments*
   - 作者与发布日期：Yibo Zhu, Haggai Eran, Daniel Firestone, Chuanxiong Guo, Marina Lipshteyn, Yehonatan Liron, Jitendra Padhye, Shachar Raindel, Mohamad Haj Yahia, Ming Zhang（ACM SIGCOMM 2015，2015 年 8 月）
   - DOI 与链接：`10.1145/2785956.2787484`（<https://doi.org/10.1145/2785956.2787484>）
   - 访问日期：`2026-12-02`
   - 核验范围：Section 3（CP 概率标记公式、NP 50 $\mu\text{s}$ CNP 限频与 Opcode `0x81`、RP $\alpha_{\text{init}}=1, g=1/256$、Fast Recovery / Active Increase / Hyper Increase 状态机与参数表）
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)（受 ACM 版权限制未直接镜像原文 PDF）

2. **Guo et al. (2016)** — *RDMA over Commodity Ethernet at Scale*
   - 作者与发布日期：Chuanxiong Guo, Haitao Wu, Zhong Deng, Gaurav Soni, Jianxi Ye, Jitu Padhye, Marina Lipshteyn（ACM SIGCOMM 2016，2016 年 8 月）
   - DOI 与链接：`10.1145/2934872.2934908`（<https://doi.org/10.1145/2934872.2934908>）
   - 访问日期：`2026-12-02`
   - 核验范围：Section 3（DSCP-based PFC 跨 L3 扩展）、Section 4.2（PFC 死锁与广播／组播隔离红线）、Section 4.3（NIC PFC 暂停帧风暴、受害者流与 PFC Watchdog）
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)（受 ACM 版权限制未直接镜像原文 PDF）

3. **Gangidi et al. (2024)** — *RDMA over Ethernet for Distributed Training at Meta Scale*
   - 作者与发布日期：Adithya Gangidi, Rui Miao, Shengbao Zheng, Sai Jayesh Bondu, Guilherme Goes, Hany Morsy, Rohit Puri, et al.（ACM SIGCOMM 2024，2024 年 8 月）
   - DOI 与链接：`10.1145/3651890.3672233`（<https://doi.org/10.1145/3651890.3672233>）
   - 访问日期：`2026-12-02`
   - 核验范围：16K／24K GPU 400G RoCEv2 后端架构、5-Tuple ECMP 碰撞导致的 35%—50% 带宽浪费、Rail-Optimized 拓扑、QP Scaling + E-ECMP（最高约 40% AllReduce 加速）、逐包喷洒乱序挑战与 VOQ／集合通信协同
   - 本地阅读笔记：[evidence/paper-notes.md](evidence/paper-notes.md)（受 ACM 版权限制未直接镜像原文 PDF）

## 官方文档与其他资料

- **IEEE 802.1Qbb（Priority-based Flow Control，已并入 IEEE 802.1Q Clause 36）**：定义 64 字节 PFC MAC 控制帧、8 优先级暂停向量与 `1 quantum = 512 bit times` 暂停计时语义；访问日期 `2026-12-02`，要点归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。
- **IBTA RoCEv2 Annex A17**：定义 RoCEv2 UDP/IP 封装及 CNP 报文格式（BTH Opcode `0x81`）；访问日期 `2026-12-02`，要点归档于 [evidence/paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- **图表源码**：[figures/roce-pfc-ecn-loop.mmd](figures/roce-pfc-ecn-loop.mmd)
- **练习与测试代码**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)、[code/README.md](code/README.md)
- **运行输出与检查日志**：
  - 仿真原始数据：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - 单元测试日志：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 静态检查与类型检查日志：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
