# 第 09.03 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道零第三方依赖（仅 Python 标准库）CPU 可运行代码练习，用于复现 RoCEv2 无损网络的 PFC 净空字节计算、ECN／DCQCN 与 PFC 阈值博弈，以及 Clos 架构下 5-Tuple ECMP、Multi-QP、Rail-Optimized 与逐包喷洒（Packet Spraying）的集合通信吞吐与乱序代价。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现函数接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现，包含练习一与练习二的端到端对照套件 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证净空公式、ECN 概率曲线、4 种拥塞场景分离、碰撞概率、多路径单调性与 CLI 防覆盖保护 |
| [run_answers.py](run_answers.py) | CLI 导出脚本，将完整 CPU 仿真结果原子写入 `--output-dir` 下的 `results.json`（拒绝软链接与覆盖） |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 静态检查与导入排序规则 |

## 练习一：PFC 无损净空计算器与交换机队列 ECN／DCQCN／PFC 仿真器

### 目标
1. 实现 `compute_pfc_headroom`：依据 IEEE 802.1Qbb 规格计算每纳秒线速字节数、往返光缆传播时延、64 字节 PFC 帧串行化时间、在途字节数、最小无损净空（含 1 个最大传输帧 `mtu_bytes` 与可选 `safety_factor`），以及单个 Pause Quantum（512 bit times）纳秒数与最大单帧暂停时长。
2. 实现 `ecn_marking_probability`：实现 Zhu et al. (SIGCOMM 2015) DCQCN 交换机分段线性 ECN 标记概率函数（$q \le K_{\min} \Rightarrow 0$；$K_{\min} < q \le K_{\max} \Rightarrow P_{\max}(q-K_{\min})/(K_{\max}-K_{\min})$；$q > K_{\max} \Rightarrow 1$）。
3. 实现 `simulate_dcqcn_pfc`：在共享同一无损优先级队列的瓶颈端口上，同时模拟 4 条 100 Gbps Incast 拥塞流与 1 条目的端口完全空闲的 50 Gbps 受害者流（Victim Flow），对比 4 种参数工况：
   - `well_tuned_ecn_below_xoff`（$K_{\min} < K_{\max} < \text{XOFF}$）
   - `misconfigured_ecn_above_xoff`（$K_{\min} > \text{XOFF}$，ECN 失效退化为纯 PFC 风暴）
   - `undersized_headroom_overflow`（净空小于在途反应字节，触发静默溢流丢包）
   - `over_aggressive_ecn_low_util`（ECN 阈值过低且 CNP 冷却过短，无 PFC 暂停但链路利用率骤降）

### 验收条件
- `100 Gbps / 50 m 光纤 / 4200 B MTU` 精确输出 `inflight_bytes = 11314`、`min_headroom_bytes = 15514`、`pause_quantum_ns = 5.12`；`400 Gbps / 100 m / 4200 B` 输出 `inflight_bytes = 70064`、`min_headroom_bytes = 74264`、`pause_quantum_ns = 1.28`。
- `well_tuned_ecn_below_xoff` 达成 `pfc_pause_events == 0`、`dropped_bytes == 0`、`victim_throughput_ratio == 1.0` 且 `steady_state_utilization > 0.90`。
- `misconfigured_ecn_above_xoff` 复现 `cnp_delivered_count == 0`、`pfc_pause_events > 50`、`victim_throughput_ratio < 0.50` 且平均队列深度超过调优工况的 10 倍；`undersized_headroom_overflow` 出现正的 `dropped_bytes`；`over_aggressive_ecn_low_util` 的稳态利用率显著低于调优工况。

## 练习二：ECMP 哈希碰撞 vs Multi-QP／Rail-Optimized／逐包喷洒集合通信吞吐分析器

### 目标
1. 实现 `ecmp_collision_probability`：精确计算 $F$ 条大象流均匀随机哈希到 $K$ 条 Spine 上行链路时至少发生一次碰撞的生日悖论解析概率。
2. 实现 `analyze_collective_load_balancing`：对 8-Spine × 400 Gbps Clos 架构下的同步集合通信（由最慢／负载最重 Spine 链路决定完成时间，有效利用率 $U_{\text{eff}} = \bar{m} / \max_s m_s$）定量评估：
   - 非轨道对齐 AllReduce（8 条跨 Spine 大象流）在 `Q = 1, 2, 4, 8, 16` 条 QP 下的平均利用率、P10 利用率、最大／均值倾斜比与空转链路比例；
   - 轨道优化 Clos（Rail-Optimized）下同轨道 AllReduce（0 条跨 Spine 流）与跨轨道 AllToAll（7/8 流量跨 Spine）的鲜明反差；
   - 逐包喷洒（Packet Spraying）在恢复近 100% 链路利用率的同时，在 Spine 排队抖动下引发的乱序包比例（OOO Ratio）。

### 验收条件
- `ecmp_collision_probability(8, 8) == 1 - 8! / 8^8 ≈ 0.997597`。
- 非轨道对齐 AllReduce 下 1-QP ECMP 平均有效利用率低于 50% 且超过 25% 的 Spine 链路完全空转；随 `qps_per_flow` 由 1 增至 16，平均有效利用率严格单调递增，同时每流 OOO 比例恒为 0。
- `allreduce_rail_aligned` 零跨 Spine 流量且利用率 100%；`alltoall_cross_rail` 在 1-QP 下跌回低于 50%，而在 `packet_spraying` 下利用率达 100% 但 800 ns 抖动下乱序包比例超过 20%（0 ns 抖动时归零）。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict \
  wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/09-networking-and-rdma/03-lossless-network-pfc-ecn-load-balancing/code/run_answers.py \
  --output-dir /tmp/roce-0903-check
```
