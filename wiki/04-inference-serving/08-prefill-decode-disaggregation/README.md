---
title: "Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "08"
article_id: "04.08"
topics: [pd-disaggregation, prefill, decode, kv-transfer, rdma, nixl, goodput, vllm]
prerequisites: ["04.01", "04.02", "04.05", "05.02"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# Prefill 与 Decode 为什么要分离部署（PD Disaggregation），KV 传输瓶颈在哪里？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.08` ｜ 发布日期：`2026-12-02`
> 上一节：[在线推理压测开环 vs 闭环与容量规划](../07-serving-benchmark-open-vs-closed-loop/README.md) ｜ 下一节：[投机解码无损校验与接受率模型](../09-speculative-decoding-verification/README.md) ｜ [全书总目录](../../index.md)

> **核心结论**：即使开启了 Chunked Prefill，只要 Prefill（算力受限）与 Decode（显存带宽与容量受限）仍混布在同一组 GPU 上，就无法同时解开**阶段干扰**与**并行度／硬件规格耦合**两道死结，导致在严格 TTFT 与 ITL 双 SLO 下的有效达标吞吐（Goodput）受限。PD 分离把两阶段拆到独立实例池，但也引入了三条新瓶颈——**跨机 KV 传输带宽与逐层重叠边界**、**随输入／输出比剧烈漂移的 P:D 配比与异构 TP 映射**，以及 **P 侧 KV Block 的租约续期与过期读安全**。读完本节后，你能从零算清任意模型的 KV 传输账本和临界带宽 $B^*$，追踪 vLLM V1 `KVConnectorBase_V1` 与 NIXL 租约／推送的真实代码路径，并用量化模型完成 P:D 集群容量规划与排障。

---

## 1. 从一个真实场景开始

假设你负责维护一套 70B GQA 模型的在线问答与长文档分析集群（64 张 GPU，按 TP=4 拆成 16 个推理实例），业务方同时给出了两条硬性 SLO：

- **首字延迟（TTFT，Time-to-First-Token）** P99 $< 500\text{ ms}$；
- **逐字生成间隔（ITL，Inter-Token Latency）** P99 $< 35\text{ ms}$（约每秒 28+ tokens 的流畅流式输出）。

在前几节里，你已经把单机引擎该开的优化全开了：分页块表（PagedAttention）、连续批处理（Continuous Batching）、[04.05 长 Prompt 干扰与 Chunked Prefill](../05-chunked-prefill-interference/README.md) 和 Prefix Caching。但上线一压测，你依然卡在了一个进退两难的调参死循环里：

1. **把单步 token 预算（`max_num_batched_tokens`）调小到 512**：Decode 的 ITL 确实稳在了 30 ms 以内，可一旦进来几条 8K—32K tokens 的 RAG 长文档请求，Prefill 被切成了几十步排队，TTFT 直接飙到数秒；
2. **把单步 token 预算调大到 4096**：长 Prompt 的 TTFT 达标了，但同批里正在吐字的几十个 Decode 请求每逢大 Prefill chunk 就要被“卡顿”上百毫秒，ITL P99 立刻违约；
3. **干脆把 TP 从 4 扩到 8**：单条 Decode 的 HBM 带宽和 KV 容量翻倍了，可 Prefill 每层都要做两次 8 卡 AllReduce（见 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)），通信同步开销上升，算力利用率反而下降。

这就引出了本节唯一的主问题：**既然 Chunked Prefill 已经能把长 Prompt 切碎调度，为什么现代大规模推理系统还要把 Prefill 和 Decode 物理拆成两个独立集群（PD Disaggregation），拆分之后真正的 KV 传输与内存瓶颈究竟在哪里？**

---

## 2. 先补齐必要基础

为了不让后面的公式与源码显得突兀，先用一组可口算的小例子把四个核心前提讲透。涉及的前置知识分别见 [04.01 Prefill／Decode 与 KV Cache 复用](../01-prefill-decode-kv-cache/README.md)、[04.02 KV Cache 容量估算与 MHA／GQA／MQA](../02-kv-cache-capacity-gqa/README.md)、[04.05 长 Prompt 干扰与 Chunked Prefill](../05-chunked-prefill-interference/README.md) 与 [05.02 AllReduce 环／树链路流量与网络拓扑](../../05-distributed-parallelism/02-allreduce-links-topology/README.md)。

### 2.1 为什么 Chunked Prefill 依然有根本天花板？

先看一个直觉对比。把一次 70B 模型的单步前向想象成一家同时接“宴席备菜”和“单点炒菜”的厨房：

- **Prefill 是算力受限（Compute-bound）**：一条 4096 tokens 的 Prompt 一次性送进矩阵乘，权重从显存读一次就能复用 4096 次，算术强度高达数千 FLOPs/Byte，**哪怕 batch size = 1，GPU 的 Tensor Core 也已经吃满**。此时继续增大 batch 或盲目增大 TP，不仅几乎不降单请求计算效率，还会引入额外的 AllReduce 通信开销。
- **Decode 是显存带宽与容量受限（Memory-bandwidth & Capacity-bound）**：每条请求每步只算 1 个新 token，必须把整个 70B 权重（BF16 约 140 GB）和所有并发请求的历史 KV Cache 完整从 HBM 搬进片上 SRAM 一次。只有把并发 batch 做大、或者把总 HBM 带宽和容量做大（更高 TP、更多 HBM 或更低比特权重／KV），才能压低每 token 成本。

**DistServe（OSDI 2024）** 系统性地指出了混布架构（Colocation）无法绕过的两重耦合：

1. **阶段干扰与 SLO 耦合**：即便使用 Chunked Prefill 把长 Prompt 拆成小块与 Decode 混跑，本质上仍是在同一块 GPU 上用同一把“单步耗时预算尺子”切分时间——缩短 Prefill chunk 会拉长 TTFT，放宽 chunk 会推高同批 Decode 的 ITL／TPOT，二者形成刚性跷跷板；
2. **并行策略与硬件规格耦合**：混布强迫 Prefill 与 Decode 共用同一套张量并行（TP）／流水线并行（PP）配置、批大小策略与 GPU 机型。但正如 **Splitwise（ISCA 2024）** 强调的，Prefill 渴望极致矩阵算力（如 H100）和较小 TP，Decode 渴望高每美元显存带宽与大容量显存池（如高 TP 或成本更优的带宽型硬件）。

### 2.2 衡量 PD 分离的唯一准绳：Goodput

在评估 PD 分离时，**绝对不能只看原始吞吐（total tokens/s）**。只要放任队列堆积到十几秒，混布机器总能把 GPU 利用率跑满，但线上用户早已超时离场。

DistServe 明确以 **Goodput（有效达标吞吐）** 作为核心指标：在**同时满足 TTFT 与 ITL（或 TPOT）双 SLO 达标率**（例如 $\ge 90\%$ 或 P99 达标）的前提下，集群单位 GPU 所能承载的最大请求到达速率（req/s/GPU）。PD 分离的真正目的，是**在相同 GPU 数量与严格双 SLO 约束下，通过消除相互干扰与解耦并行配置，显著拉高 Goodput**。

### 2.3 先对齐一个初学者极易算错的单位细节

一旦把 Prefill 和 Decode 拆到不同节点，P 算出来的整份 KV Cache 必须跨链路搬给 D。算传输耗时时，有两套单位**绝不能混用**：

- **显存与 KV 大小用二进制单位（IEC）**：$1\text{ KiB} = 2^{10} = 1{,}024\text{ B}$，$1\text{ GiB} = 2^{30} = 1{,}073{,}741{,}824\text{ B}$；
- **网络与互联带宽用十进制单位（SI）**：$1\text{ Gbps} = 10^9\text{ bit/s}$，$1\text{ GB/s} = 10^9\text{ B/s}$。因此一张 **400 Gbps InfiniBand／RoCE 网卡**的理论单向线速是 $400 / 8 = 50\text{ GB/s} = 50 \times 10^9\text{ B/s}$；一张 **100 Gbps 以太网卡**的理论单向线速是 $12.5\text{ GB/s}$。

由于 $1\text{ GiB} = 1.07374\text{ GB}$，若直接把 `1.25 GiB` 除以 `50 GB/s` 算成 `25.0 ms`，会低估 **7.37%**——真实线速传输耗时是 $1{,}342{,}177{,}280 / (50 \times 10^9) = \mathbf{26.84\text{ ms}}$。下文正文与代码全部严格以**精确字节数**为桥梁做换算。

---

## 3. 用具体例子走一遍

### 3.1 70B GQA 模型的 KV 传输字节账本

根据 [04.02 KV Cache 容量估算与 MHA／GQA／MQA](../02-kv-cache-capacity-gqa/README.md)，单请求每新增 1 个 token 在全部 $L$ 层产生的 KV 总字节数（TP 切分前）为：

$$\text{bytes\_per\_token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{elem}}$$

其中系数 $2$ 表示 Key 和 Value 两份张量，$L$ 是 Transformer 层数，$n_{\text{kv}}$ 是 KV 注意力头总数，$d_{\text{head}}$ 是单头维度，$b_{\text{elem}}$ 是单元素字节数（BF16／FP16 为 $2$，FP8 为 $1$）。

代入典型 **Llama-3-70B 规格 GQA 模型**（$L = 80,\; n_{\text{kv}} = 8,\; d_{\text{head}} = 128,\; \text{BF16 } b_{\text{elem}} = 2$）：

- **单层单 token**：$2 \times 8 \times 128 \times 2 = 4{,}096\text{ B} = 4\text{ KiB}$；
- **全部 80 层单 token**：$80 \times 4{,}096 = 327{,}680\text{ B} = \mathbf{320\text{ KiB/token}}$；
- **4K Prompt（4,096 tokens）**：$4{,}096 \times 327{,}680 = 1{,}342{,}177{,}280\text{ B} = \mathbf{1.25\text{ GiB}}$（十进制 `1.3422 GB`）；
- **32K Prompt（32,768 tokens）**：$32{,}768 \times 327{,}680 = 10{,}737{,}418{,}240\text{ B} = \mathbf{10.0\text{ GiB}}$（十进制 `10.7374 GB`）。

把这份 KV 数据搬过三种典型互联链路需要多久？下表来自本节练习一解析模型实算（归档于 [results.json](evidence/runs/cpu/results.json)，按理论解析口径；其中 4K Prompt 假设 P 侧计算耗时 $T_{\text{prefill}} = 200\text{ ms}$，32K Prompt 假设 $T_{\text{prefill}} = 2{,}000\text{ ms}$，单次请求握手与控制开销 $\tau_{\text{req}} \in [0.2, 0.8]\text{ ms}$，逐层同步开销 $\tau_{\text{layer}} \in [0.02, 0.05]\text{ ms}$）：

| Prompt 长度（KV 体积） | 互联链路（有效聚合带宽） | 纯传输耗时 $T_{\text{tx,data}}$ | 整请求串行总 TTFT（暴露增量） | 逐层流水总 TTFT（暴露增量） | 临界带宽 $B^*$ |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K（`1.25 GiB`） | 节点内 NVLink（`300 GB/s` 有效） | `4.47 ms` | `204.67 ms`（`+4.67 ms`） | `200.08 ms`（`+0.08 ms`） | `6.77 GB/s` |
| 4K（`1.25 GiB`） | 单口 400 Gbps IB／RoCE 线速（`50 GB/s`） | `26.84 ms` | `227.34 ms`（`+27.34 ms`） | `200.39 ms`（`+0.39 ms`） | `6.87 GB/s` |
| 4K（`1.25 GiB`） | 单口 400 Gbps IB／RoCE 80% 有效（`40 GB/s`） | `33.55 ms` | `234.05 ms`（`+34.05 ms`） | `200.47 ms`（`+0.47 ms`） | `6.87 GB/s` |
| 4K（`1.25 GiB`） | 单口 100 Gbps 以太网线速（`12.5 GB/s`） | `107.37 ms` | `308.17 ms`（`+108.17 ms`） | `201.39 ms`（`+1.39 ms`） | `6.88 GB/s` |
| 4K（`1.25 GiB`） | 单口 100 Gbps 以太网 80% 有效（`10.0 GB/s`） | `134.22 ms` | `335.02 ms`（`+135.02 ms`） | `201.73 ms`（`+1.73 ms`） | `6.88 GB/s` |
| 32K（`10.0 GiB`） | 节点内 NVLink（`300 GB/s` 有效） | `35.79 ms` | `2035.99 ms`（`+35.99 ms`） | `2000.47 ms`（`+0.47 ms`） | `5.37 GB/s` |
| 32K（`10.0 GiB`） | 单口 400 Gbps IB／RoCE 80% 有效（`40 GB/s`） | `268.44 ms` | `2268.94 ms`（`+268.94 ms`） | `2003.41 ms`（`+3.41 ms`） | `5.38 GB/s` |
| 32K（`10.0 GiB`） | 单口 100 Gbps 以太网 80% 有效（`10.0 GB/s`） | `1073.74 ms` | `3074.54 ms`（`+1074.54 ms`） | `2013.47 ms`（`+13.47 ms`） | `5.38 GB/s` |

> **关键辨析：单口网卡 vs 每卡独立 Rail-Optimized NIC**。如果一台 8 卡 H100 节点按 `TP=8` 部署且**每张 GPU 配一张独立 400 Gbps IB 网卡**，每张卡只需存并传输 $n_{\text{kv}} / 8 = 1$ 个 KV 头（总字节的 $1/8$），8 条轨道并行聚合线速高达 `400 GB/s`（`320 GB/s` 有效），32K Prompt 整请求串行也仅需 `33.55 ms`；但如果是多卡共享单张 100 Gbps 网卡或跨交换机拥塞，32K Prompt 串行传输就会直接吃掉超过 **1 秒** 的额外 TTFT！

### 3.2 4 层迷你例子：手推“整请求串行”与“逐层流水重叠”

读完上表你一定会问一个自然问题：**为什么同样是 100 Gbps 有效 `10 GB/s`、32K Prompt，整请求串行要额外暴露 `+1074.54 ms`，而逐层流水只暴露 `+13.47 ms`？那逐层流水是不是永远能把网络隐藏掉？**

先用只有 **$L = 4$ 层**、不计额外同步开销的小例子手算一遍：

- **情况 A（计算慢于传输：$t_c = 10\text{ ms} > t_x = 4\text{ ms}$）**
  - **整请求串行**：4 层全算完是 `40 ms`，然后一口气传 4 层花 `16 ms`，总耗时 `56 ms`（暴露 `16 ms`）。
  - **逐层流水**：
    - `t = 10 ms`：第 0 层算完，立刻把第 0 层 KV 交给 RDMA 网卡；第 0 层在 `14 ms` 传完；
    - `t = 20 ms`：第 1 层算完，此时网卡早已空闲，立刻发第 1 层，`24 ms` 传完；
    - `t = 30 ms`：第 2 层算完，`34 ms` 传完；
    - `t = 40 ms`：第 3 层算完，`44 ms` 传完。
    - 总耗时 **`44 ms`**——前 3 层的传输完全藏在计算后面，**只暴露最后 1 层的 `4 ms`**！
- **情况 B（传输慢于计算：$t_c = 10\text{ ms} < t_x = 15\text{ ms}$）**
  - **整请求串行**：4 层全算完 `40 ms`，传 4 层 `60 ms`，总耗时 `100 ms`。
  - **逐层流水**：
    - `t = 10 ms`：第 0 层算完并开传，`25 ms` 才传完；
    - `t = 20 ms`：第 1 层算完了，但网卡还在传第 0 层，必须等到 `25 ms` 才能发，`40 ms` 传完；
    - `t = 40 ms` 发第 2 层，`55 ms` 传完；`55 ms` 发第 3 层，**`70 ms`** 传完！
    - 此时只藏掉了第 0 层的 `10 ms` 计算，其余 `30 ms` 传输时间**硬生生暴露在 TTFT 上**！

### 3.3 端到端数据流与控制面时序

把上述数据面传输与 P 侧显存租约管理合在一起，就得到 PD 分离的完整时序图（独立图源见 [figures/pd-disaggregation-timeline.mmd](figures/pd-disaggregation-timeline.mmd)）：

```mermaid
sequenceDiagram
    autonumber
    participant Client as 客户端
    participant Router as 路由代理 (Router / Proxy)
    participant PNode as Prefill 节点 (P, 算力型)
    participant Fabric as RDMA / NVLink 网络
    participant DNode as Decode 节点 (D, 带宽与容量型)

    Client->>Router: 提交请求 (Prompt L_in tokens)

    rect rgb(235, 245, 255)
        Note over PNode,DNode: 路径 A：整请求异步拉取 + 租约心跳 (vLLM NixlPullConnector 默认路线)
        Router->>PNode: 下发 Prefill 腿 (do_remote_decode=True, max_tokens=1)
        PNode->>PNode: 逐层计算 0..L-1 并写入分页 KV Block
        PNode->>PNode: request_finished() 锁定物理块, 授予初始租约 30s
        PNode-->>Router: 返回首字 + kv_transfer_params (block_ids, expiry_time)
        Router->>DNode: 下发 Decode 腿 (do_remote_prefill=True)
        DNode->>DNode: on_new_request() 入队即开始追踪心跳 (即便仍在排队)
        loop 每 5s 批量发送 HB 通知 (直到完成或中止)
            DNode->>PNode: NIXL send_notif("HB:req_ids")
            PNode->>PNode: _handle_heartbeat() 续期 max(old, now + 20s)
        end
        DNode->>DNode: 分配目标块并执行 _is_remote_read_expired() 过期读门禁
        DNode->>Fabric: start_load_kv() 发起异步 NIXL RDMA READ
        Fabric->>PNode: 直接读取 P 侧 GPU 物理块 (支持 TP_P != TP_D 头切片映射)
        PNode-->>DNode: RDMA 写入 D 侧显存并回送读完成通知
        PNode->>PNode: 收到全部消费者通知后立即释放 KV Block
        DNode-->>Client: 流式自回归 Decode 输出后续 tokens (零 Prefill 干扰)
    end

    rect rgb(238, 250, 240)
        Note over PNode,DNode: 路径 B：逐层流水推送 (Splitwise / KVConnectorBase_V1 save_kv_layer 路线)
        Router->>PNode: 启动 Prefill 计算
        Router->>DNode: 预先分配目标 KV Block
        loop Layer i = 0 .. L-1 流水重叠
            PNode->>PNode: 计算第 i 层 Attention 与 KV (耗时 t_c = T_prefill / L)
            PNode->>Fabric: save_kv_layer(i) 异步推送第 i 层 KV (耗时 t_x)
            Fabric->>DNode: 与 P 侧第 i+1 层计算并行传输到 D 显存
        end
        Note over PNode,DNode: 当有效带宽 >= 临界带宽 B* 时, 仅暴露最后 1 层传输而非整请求 T_tx
    end
```

---

## 4. 从原理走到当前代码

### 4.1 逐层流水重叠的精确公式、临界带宽 $B^*$ 与三类真实暴露场景

把第 3.2 节的 4 层例子推广到一般 $L$ 层两阶段流水车间（Compute → 单通道 FIFO RDMA Send）：

- 单层计算时间 $t_c = T_{\text{prefill}} / L$；
- 单层传输时间 $t_x = T_{\text{tx,data}} / L + \tau_{\text{layer}}$，其中 $T_{\text{tx,data}} = \text{Total KV Bytes} / B_{\text{eff}}$，$\tau_{\text{layer}}$ 为每层启动与信号量同步开销；
- $\tau_{\text{req}}$ 为每请求一次性的控制／握手开销。

递推关系为第 0 层传输结束于 $F_0 = t_c + \tau_{\text{req}} + t_x$，第 $i \ge 1$ 层结束于 $F_i = \max((i+1)t_c,\; F_{i-1}) + t_x$。用数学归纳法可得对任意 $L \ge 1$ 严格成立的闭式解（完整验证见 [test_answers.py](code/test_answers.py)）：

$$T_{\text{seq}} = T_{\text{prefill}} + \tau_{\text{req}} + T_{\text{tx,data}}$$

$$T_{\text{pipe}} = \max\!\left(\underbrace{T_{\text{prefill}} + \frac{T_{\text{tx,data}}}{L} + \tau_{\text{layer}}}_{\text{计算节拍主导：仅暴露最后 1 层}},\;\; \underbrace{\frac{T_{\text{prefill}}}{L} + \tau_{\text{req}} + T_{\text{tx,data}} + L \tau_{\text{layer}}}_{\text{网络节拍主导：仅隐藏第 1 层计算}}\right)$$

忽略微小控制开销且 $L \gg 1$ 时，$T_{\text{pipe}} \approx \max(T_{\text{prefill}}, T_{\text{tx,data}})$。令两个分支相等，即可解出**传输开始暴露到 TTFT 的精确临界有效带宽 $B^*$**（当 $L > 1$ 且分母为正时）：

$$T_{\text{tx,data}}^* = T_{\text{prefill}} - \frac{L}{L - 1}\tau_{\text{req}} - L \tau_{\text{layer}}, \qquad B^* = \frac{\text{Total KV Bytes}}{T_{\text{tx,data}}^*}$$

当 $\tau_{\text{req}} = \tau_{\text{layer}} = 0$ 时，$B^* = \text{Total KV Bytes} / T_{\text{prefill}}$，物理含义极其直观：**Prefill 阶段每秒生成多少 GB 的 KV Cache，网络就至少需要多少 GB/s 的有效带宽才能把它藏在计算后面！**

这就解释了**哪三类真实生产场景下，KV 传输一定会成为卡脖子瓶颈**（以下全部数据均由 [run_answers.py](code/run_answers.py) 复算归档于 [results.json](evidence/runs/cpu/results.json)）：

| 暴露场景 | 模型与输入设定 | 链路有效带宽 | 临界带宽 $B^*$ | 整请求串行 TTFT | 逐层流水 TTFT（暴露增量） | 关键结论 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **场景 1：高算力／稀疏 MoE 快 Prefill** | 70B-GQA8-BF16，4K，`T_p=40 ms` | 100 Gbps 有效 `10 GB/s` | **`38.14 GB/s`** | `175.02 ms` | `139.52 ms`（**`+99.52 ms`**） | 算力越快（FP8 GEMM／MoE 低激活参数），KV 生成速率越高，100 Gbps 彻底拉爆 TTFT |
| **场景 1 缓解：启用 FP8 KV** | 70B-GQA8-**FP8**，4K，`T_p=40 ms` | 100 Gbps 有效 `10 GB/s` | **`19.07 GB/s`** | `107.91 ms` | `72.41 ms`（`+32.41 ms`） | FP8 KV 将体积与 $B^*$ 同步减半（`19.07` vs `38.14 GB/s`）；配 400 Gbps 有效 `40 GB/s` 则完全隐藏（`+0.26 ms`） |
| **场景 2：旧架构 MHA 大 KV** | 70B-**MHA64**-BF16，4K，`T_p=200 ms` | 400 Gbps 有效 `40 GB/s` | **`54.92 GB/s`** | `468.94 ms` | `275.44 ms`（**`+75.44 ms`**） | MHA 的 4K KV 高达 `10 GiB`，连单口 400 Gbps 有效 `40 GB/s` 都被打穿 |
| **场景 3：极短 Prompt 逐层反超** | 70B-GQA8-BF16，**128 tok**，`T_p=3 ms` | 400 Gbps 有效 `40 GB/s` | `None`（不可隐藏） | **`4.55 ms`** | `5.59 ms`（**更慢 `+1.04 ms`**） | 80 层 × `0.05 ms = 4.0 ms` 逐层同步开销超过全部 3 ms Prefill，对应 Splitwise 短 Prompt 回退串行策略 |

### 4.2 三篇奠基论文如何分工推进 PD 分离？

在实际读源码前，先对齐三篇一手论文各自解决的维度（详细阅读笔记与发表元数据见 [paper-notes.md](evidence/paper-notes.md)）：

| 论文与发表会议 | 核心发力点 | 关键机制 | 与当前 vLLM V1 落地的关系 |
| --- | --- | --- | --- |
| **DistServe**（OSDI 2024，`arXiv:2401.09670`） | 消除干扰 + 独立并行度 + 拓扑感知放置 | 定义双 SLO **Goodput**；P／D 各自搜索最优 `(TP, PP)`；低跨机带宽集群走机内 NVLink 紧耦合放置 | vLLM 通过独立 P／D 实例与 `nixl/tp_mapping.py` 实现异构 TP，但集群级放置与路由交给外部控制面 |
| **Splitwise**（ISCA 2024，`arXiv:2311.18677`） | 异构硬件池 + 逐层零拷贝 RDMA 推送 | H100（Prompt 池）配 A100（Token 池）；MSCCL++ 单边 `put` + 信号量逐层流水；短 Prompt 回退整请求传输 | vLLM `KVConnectorBase_V1` 预留逐层钩子 `save_kv_layer`／`wait_for_layer_load`，但默认 NIXL 走整请求异步 RDMA |
| **Mooncake**（USENIX FAST 2025 Best Paper，`arXiv:2407.00079`） | 以 KVCache 为中心的全局调度 + 过载提前拒绝 | **Conductor** 权衡前缀命中与负载；**Transfer Engine** 统一多级 KV 存储与 RDMA；针对 P／D **反相振荡**做**预测式提前拒绝** | vLLM 已内置 `MooncakeConnector` 与 `MooncakeStoreConnector`，但全局预测拒流仍位于集群调度层 |

### 4.3 追踪 vLLM V1 真实源码（固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`）

以下源码分析全部基于本地只读核验的 `vllm-project/vllm` 默认分支 `origin/main` 固定 commit [`16463f0f386fe6260fb6c0c037f28f687c8a122b`](https://github.com/vllm-project/vllm/commit/16463f0f386fe6260fb6c0c037f28f687c8a122b)（获取时间 `2026-12-02T15:23:12+08:00`；注：该 commit 反映默认开发分支而非特定稳定发行 tag），全部原样截取片段与 Apache-2.0 许可证均归档于 [evidence/upstream/vllm/](evidence/upstream/vllm/SOURCE_METADATA.json)。

#### 问题一：调度器与 Worker 怎样配合完成异步 KV 交接？为何 NIXL 不做逐层推送？

在 vLLM V1 中，所有 PD 分离与外置 KV 后端都实现统一基类 **`KVConnectorBase_V1`**（[`base.py#L182-L767`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L182-L767)，本地存档 [base.py-kv-connector-v1.txt](evidence/upstream/vllm/base.py-kv-connector-v1.txt)），且严格拆成 **Scheduler 侧（`KVConnectorRole.SCHEDULER`）** 与 **Worker 侧（`KVConnectorRole.WORKER`）** 两套生命周期钩子：

1. **Scheduler 侧四步曲**（调用入口位于 [`scheduler.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/core/sched/scheduler.py#L1185-L1206)，本地存档 [scheduler.py-kv-connector-hooks.txt](evidence/upstream/vllm/scheduler.py-kv-connector-hooks.txt)）：
   - `on_new_request(request)`（`base.py#L679`）：请求刚进入 D 的等待队列时立刻触发（不需等到被调度上卡！）；
   - `get_num_new_matched_tokens(request, num_computed_tokens)`（`base.py#L580`，调用点 `scheduler.py#L1193`）：返回 `(可从远端加载的 token 数, 是否异步加载 load_kv_async)`；D 侧 NIXL 返回 `(remote_tokens - local_hits, True)`；
   - `update_state_after_alloc(request, blocks, num_external_tokens)`（`base.py#L633`，调用点 `scheduler.py#L1568`）：在 `KVCacheManager` 为 D 分配好空白目标物理块后，记录 `local_block_ids` 与 `remote_block_ids` 的对应关系；
   - `build_connector_meta(scheduler_output)`（`base.py#L659`，调用点 `scheduler.py#L1867`）：打包本步元数据 `NixlConnectorMetadata` 发给各 TP Worker；
   - `request_finished()` / `SupportsHMA.request_finished_all_groups()`（`base.py#L109, L709`，调用点 `scheduler.py#L3713-L3718`）：当 P 算完 Prefill 时返回 **`(delay_free_blocks=True, kv_transfer_params)`**——核心就在这个 `True`：它告诉 `KVCacheManager` **暂不回收这些物理块**，交由连接器异步释放！
2. **Worker 侧五步曲**（驱动入口在 [`gpu/kv_connector.py#L153-L260`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu/kv_connector.py#L153-L260) 与 Attention 装饰器 [`kv_transfer_utils.py#L15-L61`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/attention/kv_transfer_utils.py#L15-L61)）：
   - `pre_forward()` 绑定本步元数据；若为同步加载则在 Forward 前调 `start_load_kv()`，若是异步加载（如 NIXL）则推迟到 `post_forward()` 再调用 `start_load_kv()`，避免把控制面提交卡在当前步 GPU 关键路径上（`gpu/kv_connector.py#L174-L180, L226-L227`）；
   - Attention 每层前后通过 `@maybe_transfer_kv_layer` 依次调用 `wait_for_layer_load(layer_name)` 与 `save_kv_layer(layer_name, kv_cache, attn_metadata)`（`kv_transfer_utils.py#L51, L57`）；
   - `post_forward()` 调用 `wait_for_save()` 与 `get_transfer_results()`，把本步已完成的 `finished_sending`、`finished_recving`、`failed_recving` 汇总回传给 Scheduler，驱动 `update_connector_output()` 解除阻塞或释放 P 侧块。

**一个极其重要的工程现实**：很多二手博客会想当然地认为 vLLM 的 NIXL 连接器已经在做逐层流水。直接核对源码 [`nixl/connector.py#L332-L344`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L332-L344)（本地存档 [nixl-connector.py-facades.txt](evidence/upstream/vllm/nixl-connector.py-facades.txt)）会发现：

```python
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py (L332-L344)
def wait_for_layer_load(self, layer_name: str) -> None:
    """NixlConnector does not do layerwise saving."""
    pass

def save_kv_layer(
    self,
    layer_name: str,
    kv_layer: torch.Tensor,
    attn_metadata: AttentionMetadata,
    **kwargs,
) -> None:
    """NixlConnector does not save explicitly."""
    pass
```

原因在 [`base.py#L788-L808`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L788-L808) 的 `requires_piecewise_for_cudagraph()` 文档注释里写得一清二楚：逐层 Python 钩子无法被捕获进整图 CUDA Graph（否则重放时会跳过同步引发数据竞争），必须强制退回分段图（`PIECEWISE`）；同时 P 节点在 Prefill 开始前往往还不知道路由层会把请求分给哪台 D。因此 vLLM 的 `NixlPullConnector`／`NixlPushConnector` 选择了**整请求异步 RDMA 搬运**（把并发多请求的传输与计算重叠，而不是单请求逐层重叠），而 `LMCacheConnectorV1`（[`lmcache_connector.py#L169-L212`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py#L169-L212)，本地存档 [lmcache_connector.py-layerwise.txt](evidence/upstream/vllm/lmcache_connector.py-layerwise.txt)）这类面向共享缓存层的连接器才真正实现了 `wait_for_layer_load` 与 `save_kv_layer`。

#### 问题二：当 $TP_P \ne TP_D$ 时，KV 头切片怎样跨节点对齐？

PD 分离的一大红利是让 P 和 D 采用不同并行度——例如 P 用 $TP_P = 2$（减少 Prefill AllReduce），D 用 $TP_D = 8$（获得 4 倍聚合 HBM 带宽与 KV 容量）。但这样一来，P 的每张卡和 D 的每张卡持有的 KV 头子集不再一一对应！

核对 [`nixl/tp_mapping.py#L70-L175`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py#L70-L175)（本地存档 [nixl-tp_mapping.py-L1-L175.txt](evidence/upstream/vllm/nixl-tp_mapping.py-L1-L175.txt)），`compute_tp_mapping()` 在握手阶段一次性算出每个 D rank 的源 rank 集合与头切片偏移（`rank_offset_factor`）：

- **情形 1：$TP_D > TP_P$（例如 $n_{\text{kv}}=8,\; TP_P=2,\; TP_D=8$）**：
  - `attn_ranks = [tp_rank * remote_tp_size // tp_size]`（L117）：D 的 rank 0..3 都向 P 的 rank 0 拉取，但通过 `compute_head_offset()`（L70–L81）拿到各自的切片偏移 `0, 1, 2, 3`，只读属于自己那 1 个 KV 头的内存切片，而不是把 4 个头全拷过来再丢弃；
  - 更关键的是 `local_consumers`（L62, L165）：**P 的 rank 0 必须收齐全部 4 个 D rank 的读完成通知后，才能释放这块 KV Block**——少等一个都会导致另一张 D 卡读到被覆盖的脏数据！
- **情形 2：$TP_P > TP_D$（例如 $n_{\text{kv}}=8,\; TP_P=4,\; TP_D=2$）**：
  - D 的每个 rank 需要从多个 P rank 聚合（gather）KV 头片段；当 $TP_P > n_{\text{kv}}$（GQA 头在多个 P rank 上有副本）时，`tp_mapping.py#L126-L128` 专门用 `np.unique(heads, return_index=True)` 去重，只从每个唯一 KV 头的第一个 P rank 读取，避免重复占用 RDMA 带宽！

#### 问题三：为什么 P 侧必须做“租约心跳 + 过期读门禁”？

这是 PD 分离线上最隐蔽、最致命的工程陷阱。来看 vLLM 设计文档 [`docs/design/nixl_kv_cache_lease.md`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/docs/design/nixl_kv_cache_lease.md)（本地存档 [nixl_kv_cache_lease.md-L1-L219.txt](evidence/upstream/vllm/nixl_kv_cache_lease.md-L1-L219.txt)）揭示的真实演进：

1. **固定长超时的陷阱**：最初 NIXL 只用一个固定大超时 `VLLM_NIXL_ABORT_REQUEST_TIMEOUT`（默认 `480 s`）。只要某台 D 节点宕机或断连，P 节点就会白白钉死数 GB 的“死块”长达 8 分钟，很快把 P 节点显存池撑爆；
2. **固定短超时的陷阱**：如果简单把超时砍短到 15 s，一旦业务突发流量导致请求在 D 节点等待队列里排了 30 s，P 就会在 D 还没发起 RDMA READ 前提前回收并复写这些物理块——**RDMA 硬件只认物理显存地址，不会报任何错，D 会静默读进其他请求的 KV Cache，最终吐出乱码甚至 NaN logits！**
3. **vLLM 的解耦解法——短初始租约 + D 侧入队即心跳续期**：
   - P 侧在 `NixlPullConnectorScheduler.request_finished()`（[`nixl/pull_scheduler.py#L256-L300`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L256-L300)）只授予较短初始租约 `kv_lease_duration = 30 s`（定义于 [`nixl/base_scheduler.py#L83-L89`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L83-L89)），并在 `kv_transfer_params` 中导出 `remote_blocks_expiry_time` 与单次续期步长 `remote_lease_extension = duration * 2 // 3 = 20 s`（[`nixl/utils.py#L76-L78`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/utils.py#L76-L78)）；
   - 请求一进入 D 的等待队列（**不必等到被调度执行**），`on_new_request()`（`nixl/base_scheduler.py#L207-L252`）立刻登记追踪，每 `interval = duration // 6 = 5 s` 按 `remote_engine_id` 打包一条批量 NIXL 通知 `"HB:req1,req2,..."`；
   - P 侧 Worker 在 `_handle_heartbeat()`（[`nixl/base_worker.py#L3722-L3742`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3722-L3742)）用 `max(old, now + lease_extension)` 续期，保证租约永不被缩短；若 D 宕机断联，约 20 s 后 `_reap_expired_send_leases()`（`nixl/base_worker.py#L3687-L3716`）自动回收，不再死等 480 s！
4. **最后一道盲区——Router 滞留与 D 侧过期读门禁（Stale Read Protection）**：
   - 心跳只有在请求进入 D 之后才会启动。如果外部路由代理（Router）在 P 算完后把请求扣留在外部队列超过 30 s 才转给 D，P 的块早已过期复写！
   - 为堵住这个缺口，D 侧 `NixlPullConnectorWorker._is_remote_read_expired()`（[`nixl/pull_worker.py#L131-L170, L190-L205`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L131-L170)）利用握手阶段测出的跨机时钟偏移 `clock_offset` 折算 P 的过期时间，在**发起 RDMA READ 前**与**观察到读完成后**各检查一次 `perf_counter() + safety_margin >= deadline`（默认安全裕度 `min(5s, lease_duration / 6)`）。一旦命中边界，D 直接拒绝或丢弃该次读取（记录指标 `vllm:nixl_num_declined_expired_reads`），按 `kv_load_failure_policy` 返回错误（`fail`）或本地重算 Prefill（`recompute`），**把“静默数据损坏”降级为可控的重算或显式失败**。

#### 问题四：Pull（D 拉取）与 Push（P 推送）怎样抉择？

除了默认的 `NixlPullConnector`（D 发起 `NIXL READ`），vLLM 在 [`docs/design/nixl_kv_push_connector.md`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/docs/design/nixl_kv_push_connector.md) 与 [`nixl/push_scheduler.py`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_scheduler.py#L54-L96) 中还提供了 **`NixlPushConnector`**（`"transfer_mode": "push"`）：

- **Pull 模式**：P 算完即返回，完全不需要知道哪台 D 会接手，与路由器彻底解耦；由 D 决定何时分配显存并拉取，支持双向多轮 KV 回传（`bidirectional_kv_xfer`）；
- **Push 模式**：D 在 `update_state_after_alloc()` 后通过 NIXL 发送 `PUSH_REG:<msgpack>` 把目标显存块注册给 P，P 的独立后台线程 `nixl-push-writer` 匹配就绪块后主动执行 `NIXL WRITE` 写入 D 显存（且 D 侧配有 `_push_registration_deadlines` 软看门狗防 P 失联）。适合网络策略或硬件更偏好单边 RDMA WRITE、且希望释放引擎主线程轮询开销的场景，但当前 commit 下不支持双向传输与 `decode_context_parallel_size > 1`（`nixl/connector.py#L434`、`push_scheduler.py#L72`）。

---

## 5. 工程上怎样选择与验证

### 5.1 P:D 配比随负载结构剧烈漂移与“D 池 KV 容量收缩”陷阱

拆成 P 池和 D 池后，最核心的容量规划问题是：**总 GPU 数固定（例如 64 卡），到底分多少卡给 P、多少卡给 D？**

用本节练习二解析规划器在 64 卡集群上做一组系统对照（参数与计算细节见 [answers.py](code/answers.py) 与 [results.json](evidence/runs/cpu/results.json)；属于解析模型估算，非实机压测）：假设同构 TP=4 场景下每台 P 节点在 TTFT SLO 下可处理 `16,000 prompt tok/s`，每台 D 节点在 `35 ms` ITL SLO 下可处理 `2,400 decode tok/s` 且拥有 `196,608` 个 KV token 槽位，混布节点因阶段干扰保留 `70%` Prefill 效率与 `65%` Decode 效率：

| 负载类型（`L_in / L_out`） | 集群配置方案 | 最优整数拆分（GPU 分布） | PD Goodput（QPS） | 混布基线 Goodput | 相对混布倍率 | 关键洞察 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| RAG 长文档（`8192 / 128`） | 同构 TP=4（BF16 KV） | **`11P : 5D`**（44 : 20 卡） | `21.48` | `19.67` | **`1.09×`** | D 受 Little's Law KV 槽位上限所困（被迫留 5 台 D），拉低 P 占比！ |
| RAG 长文档（`8192 / 128`） | 同构 TP=4 + **D 启 FP8 KV** | **`13P : 3D`**（52 : 12 卡） | `25.39` | `19.67` | **`1.29×`** | D 侧 KV 槽位翻倍（见 [08.06](../../08-quantization/06-kv-cache-quantization-and-serving/README.md)），释放 2 台给 P，收益暴涨 |
| 通用对话（`1024 / 512`） | 同构 TP=4（BF16 KV） | **`4P : 12D`**（16 : 48 卡） | `56.25` | `38.13` | **`1.48×`** | P／D 双侧接近满载，消除混布干扰红利最充分 |
| CoT 长推理（`512 / 4096`） | 同构 TP=4（BF16 KV） | **`1P : 15D`**（4 : 60 卡） | `8.04` | `5.99` | **`1.34×`** | 绝大多数算力归 Decode，仅 1 台 P 即可喂饱 15 台 D |
| **反例：CoT 流量打在静态 RAG 配比上** | 错配同构 `11P : 5D` | `11P : 5D`（固定不调） | **`2.68`** | `5.99` | **`0.45×`** | 11 台 P 闲置 `99%`（`343.75 QPS` 冗余），Goodput **跌到混布一半以下**！ |
| 通用对话（`1024 / 512`） | **异构 `P=TP2, D=TP8`** | **`8P(TP2) : 6D(TP8)`**（16 : 48 卡） | `65.63` | `41.41`（TP8 混布） | **`1.58×`** | P 避开 TP=8 AllReduce 折损，D 独享 8 卡 HBM 带宽与大容量 KV |

请特别注意上表暴露出的**两个生产级陷阱**：

1. **静态配比在流量漂移时会反噬**：白天偏向 RAG 检索（`11P:5D`），夜间变成 CoT 推理（需要 `1P:15D`），若没有弹性角色切换或独立扩缩容，静态 PD 分离的 Goodput（`2.68 QPS`）反而远不如老老实实混布（`5.99 QPS`）！这也是 Mooncake 提出反相振荡预警、Splitwise 保留弹性 Mixed 缓冲池的原因；
2. **长 Prompt 下 D 池的总 KV 显存会收缩**：混布时全部 16 台机器的 HBM 都在存活跃 Decode KV；拆成 `11P:5D` 后，只有 5 台 D 机器存 Decode KV，P 节点的显存几乎只作瞬态中转。因此长上下文 PD 分离几乎总是与 **KV Cache 量化（FP8 KV）** 或 **大 TP／大显存 D 节点** 组合上线。

### 5.2 什么时候**不应该**上 PD 分离？

| 不适用场景 | 为什么收益会消失甚至倒退 | 建议替代方案 |
| --- | --- | --- |
| **跨机无 RDMA（仅 25／100 Gbps TCP）且无法同机 NVLink 部署** | 4K—32K KV 整请求传输暴露数百毫秒至秒级，直接吞噬甚至超过分离省下的 TTFT／ITL | 保持单机混布 + Chunked Prefill，或先升级 RoCE／IB 网卡 |
| **小规模集群（例如总共仅 1—2 个推理实例）** | 整数切分 `1P:1D` 导致非瓶颈侧常年闲置 50% 以上 GPU（且无容灾冗余） | 混布 + Chunked Prefill + Prefix Caching |
| **超高 Prefix Cache 命中率（> 85% 共享系统提示词）** | 大部分 Prompt 无需计算，拆到远端 P 再把整份 KV 经网络搬回 D 反而徒增控制面与带宽开销（vLLM 默认 `kv_recompute_threshold=64` 即用于回避微小搬运） | 结合本地 Prefix Cache 亲和路由，或采用 Mooncake 类统一 KVCache 存储池 |
| **输入／输出长度剧烈波动且无弹性调配控制面** | 静态 P:D 比例在两头来回撞墙（见上表 `0.45×` 案例） | 优先引入动态 P/D 扩缩容或保留混布缓冲池，再启用全分离 |

### 5.3 上线验证与排障观测清单

> **证据边界声明**：本节正文中的 KV 字节账本与临界带宽属于第一性原理精确计算，P:D 配比与租约状态机属于 CPU 离散仿真（结果见 [results.json](evidence/runs/cpu/results.json)），**不能直接等价于特定 GPU／RDMA 集群的实测 P99 延迟**。真实集群上线必须执行以下四步实测验证：

1. **底层 RDMA 实测基准**：先用 `ib_write_bw`／`ib_read_bw`（带 GPUDirect RDMA `--use_cuda`）或 NIXL 微基准核实 P→D 真实有效带宽，对照 $B^*$ 确认网卡是否存在 PCIe 拓扑跨 NUMA／Root Complex 降速或 RoCE PFC／ECN 拥塞；
2. **闭环与开环压测对比**（衔接上一节 `04.07`）：在相同 64 卡总预算与相同 TTFT／ITL 双 SLO 门限下，按真实 `L_in / L_out` 分布对比混布 Chunked Prefill 基线与 PD 分离的 **Goodput**，并注入突发流量测试 P→D 反相拥塞；
3. **异构 TP 数值一致性回归**：当 $TP_P \ne TP_D$ 时，强制用贪心采样（`temperature=0`）对比同机本地 Prefill+Decode 与跨机 PD 分离的输出 token logprobs，防止头切片偏移或 `local_consumers` 计数错误；
4. **租约与过期读监控告警**：线上必须持续观测 vLLM 暴露的 `vllm:nixl_num_kv_expired_reqs`（P 侧租约超时数，持续上涨通常意味着 D 宕机、网络断连或心跳被长 Forward 阻塞）与 `vllm:nixl_num_declined_expired_reads`（D 侧拦截的过期读次数，非零通常指向 Router 滞留时间超过了 `kv_lease_duration`）。

---

## 6. 代码练习

本节两道练习均可在普通 CPU 环境下仅用 Python 标准库完成。起始骨架在 [code/exercises.py](code/exercises.py)，说明与命令见 [code/README.md](code/README.md)。

### 练习一：KV 传输账本与逐层流水重叠模型

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `kv_bytes_per_token(model)` 与 `analyze_kv_transfer_overlap(model, link, prompt_tokens, prefill_compute_ms)`。
- **输入与约束**：
  - `ModelKVSpec`（层数、KV 头数、头维度、元素字节数）与 `LinkTransferSpec`（单条链路有效 SI Gbps 速率、并行链路数、`request_overhead_ms`、`layer_overhead_ms`）；
  - 严格区分二进制 `GiB`（`2**30`）与十进制 SI `GB/s`（`10**9`）；所有非正或非有限参数（除允许为 0 的 overhead）必须显式抛出 `ValueError`（不可依赖 `assert`，需在 `python -O` 下同样有效）。
- **要求输出（`TransferOverlapReport`）**：
  - 精确每 token 字节数、总 KV 字节数与 `GiB`；
  - 整请求串行总 TTFT 与暴露增量；
  - 逐层流水总 TTFT 与暴露增量（用精确离散递推实现，并与闭式公式交叉核对）；
  - 精确临界有效带宽 `crossover_bw_gb_s`（不可隐藏或 $L=1$ 时返回 `None`）、`is_transfer_exposed` 与 `layerwise_is_faster`。
- **验收条件**：运行 `unittest` 覆盖 70B GQA／MHA／FP8 账本、上下穿过 $B^*$ 的临界点切换以及 128-token 小 Prompt 逐层反超场景。

<details>
<summary>详解与参考答案</summary>

1. **核心推导**：
   - 每 token KV 字节数为 $2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b_{\text{elem}}$；聚合有效带宽（`B/s`）为 `(effective_bw_gbps_si / 8.0) * num_parallel_links * 10**9`。
   - 逐层流水通过循环 `tx_finish = max((i + 1) * t_c, tx_finish) + t_x` 模拟单 FIFO 传输队列，并与闭式两分支 $\max(T_p + T_{\text{tx}}/L + \tau_l,\; T_p/L + \tau_r + T_{\text{tx}} + L\tau_l)$ 严格等价。
   - 临界有效带宽对应两分支交点 $T_{\text{tx}}^* = T_p - \frac{L}{L-1}\tau_r - L\tau_l$；若 $L=1$ 或 $T_{\text{tx}}^* \le 0$，说明即便无限带宽也无法通过逐层重叠藏掉固定开销，返回 `None`。
2. **完整参考实现**：见 [code/answers.py](code/answers.py)（`kv_bytes_per_token`、`analyze_kv_transfer_overlap`）。
3. **运行与实测结果**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
     -m unittest discover -s wiki/04-inference-serving/08-prefill-decode-disaggregation/code \
     -p "test_*.py" -v
   ```
   - 70B GQA BF16 `4K` Prompt = `1.25 GiB`，`32K` = `10.0 GiB`；在 `T_p = 40 ms` 快 Prefill 场景下，$B^* = 38.14\text{ GB/s}$（BF16）与 `19.07 GB/s`（FP8），精确减半；
   - `128` tokens、`3.0 ms` Prefill 时，逐层流水耗时 `5.5861 ms` 反而慢于整请求串行 `4.5486 ms`（`layerwise_is_faster = False`）。完整原始 JSON 见 [evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)。
4. **常见错误**：
   - 把 `1 GiB` 当作 `10^9 B` 导致传输时间整体少算 `7.37%`；
   - 忘记把 `L * layer_overhead_ms` 计入网络主导分支，误判短 Prompt 时逐层永远更快；
   - 在 `L = 1` 时直接除以 `L - 1` 触发 `ZeroDivisionError`。

</details>

### 练习二：P:D 配比规划器与 KV Block 租约生命周期仿真器

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `plan_pd_pool(workload, budget)` 与 `simulate_kv_leases(requests, config)`。
- **子任务 2A（`plan_pd_pool`）**：
  - 给定集群总 GPU 数、P／D／混布单实例 GPU 数（支持异构 `gpus_per_p != gpus_per_d`）、P 与 D 的 SLO 速率、D 的 KV token 总槽位与 ITL SLO；
  - 用 Little's Law 计算 D 侧受 KV 容量限制的 QPS 上限 $\mu_{D,\text{kv}} = \frac{C_{\text{kv}} / (L_{\text{in}} + L_{\text{out}}/2)}{L_{\text{out}} \cdot \text{ITL}_{\text{SLO}}}$，取 $\mu_D = \min(\mu_{D,\text{bw}}, \mu_{D,\text{kv}})$；
  - 枚举全部合法整数 `(N_P, N_D)`（满足 $N_P \ge 1,\; N_D \ge 1,\; N_P g_P + N_D g_D \le G_{\text{total}}$），最大化 $\min(N_P \mu_P, N_D \mu_D)$，并在相同 Goodput 时优先更小 P／D 失衡与更少闲置 GPU；与同 GPU 预算的混布基线做公平对比（注意异构时混布速率按 `gpus_per_coloc` 归一化）。
- **子任务 2B（`simulate_kv_leases`）**：
  - 模拟有限 P 池（`p_pool_blocks`）下三种租约策略：`fixed_long`、`fixed_short`、`heartbeat_lease`，以及开关 `enable_stale_read_guard`；
  - 准确区分 Router 外部滞留期（**无心跳**）、D 排队期（入队即发心跳，按 `heartbeat_interval_s` 周期把 P 租约推迟至 `max(expiry, t_hb + lease_extension_s)`）与 D 宕机场景；
  - 统计完成数、静默过期脏读数（`corrupted_stale_reads`）、门禁拦截数（`declined_expired_reads`）、宕机回收数、池耗尽拒流数（`pool_exhausted`）及死块滞留总时长（`total_dead_block_seconds`）。
- **验收条件**：复现“长超时死块撑爆 P 池 → 短超时排队脏读 → 仅心跳仍漏掉 Router 滞留脏读 → 心跳 + 过期读门禁实现零损坏且零耗尽”的完整四阶演化。

<details>
<summary>详解与参考答案</summary>

1. **核心推导与设计要点**：
   - **异构基线对齐**：在计算混布基线时，若未显式给出 `coloc_prefill_tok_per_s`／`coloc_decode_tok_per_s`，必须按 `gpus_per_coloc / gpus_per_p` 与 `gpus_per_coloc / gpus_per_d` 换算到相同单实例 GPU 数后再乘以干扰折扣，避免拿 2 卡 P 速率直接算 8 卡混布造成虚假的超高倍率。
   - **双视角租约模型**：镜像 vLLM `nixl_kv_cache_lease.md`，同时维护 P 侧真实 `expiry` 与 D 侧保守模型 `modelled_expiry`（心跳循环受 D 侧可观测截止时间门控，且仅当 `t_hb + safety_margin_s < modelled_expiry` 时才认可该次续期），并在 `t_read_start` 与 `t_read_end` 两次检查安全裕度 `min(5.0, initial_lease_s / 6.0)`——读前门禁命中时立即停止心跳、不发起 RDMA READ 并记录 `read_end_s=None`。
2. **完整参考实现**：见 [code/answers.py](code/answers.py)（`evaluate_fixed_pd_split`、`plan_pd_pool`、`simulate_kv_leases`）。
3. **8 请求压力轨迹实测对照**（P 池容量 60 blocks，含 2 个宕机、2 个 D 排队 45 s、1 个 Router 滞留 35 s、3 个后续健康请求，完整数据见 [results.json](evidence/runs/cpu/results.json)）：

| 租约策略与门禁开关 | 成功完成 | 静默脏读（损坏） | 门禁拦截（安全重算／报错） | 池耗尽拒流 | 死块滞留总量（`block·s`） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fixed_long`（`480 s`，无门禁） | `3` | `0` | `0` | **`3`** | **`19,152.0`** |
| `fixed_short`（`15 s`，无门禁） | `3` | **`3`** | `0` | `0` | `552.0` |
| `heartbeat_lease`（`30/5/20 s`，无门禁） | `5` | **`1`**（Router 滞留漏网） | `0` | `0` | `1,152.0` |
| `heartbeat_lease`（`30/5/20 s`，**开过期读门禁**） | **`5`** | **`0`** | `1` | **`0`** | `1,152.0` |

4. **边界条件与验证说明**：本仿真在 CPU 上以确定性离散事件验证控制面状态机与容量数学关系；真实多机场景还需补充验证 NTP／chrony 时钟漂移、NIXL 通知通道回退 TCP 延迟以及真实 RDMA 在途 DMA 排空（drain）时序。

</details>

---

## 7. 面试官继续追问

| 层次 | 面试官追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 已经上了 Chunked Prefill，为什么还要花这么大代价拆成 PD 分离？ | Chunked Prefill 只把单次长 Prefill 阻塞摊薄成多次小扰动，并没有消除两重根本耦合：（1）TTFT 与 ITL 仍共用单卡单步预算，高负载下呈刚性跷跷板；（2）P 与 D 被迫共用同一套 TP／PP 与 GPU 机型。PD 分离把算力型与带宽／容量型解耦，专门拉高严格双 SLO 下的 Goodput。 |
| **实现分析** | vLLM V1 的 `KVConnectorBase_V1` 定义了 `save_kv_layer` 和 `wait_for_layer_load`，那 `NixlConnector` 是逐层流水传 KV 的吗？为什么？ | 不是。在核验的 vLLM V1 主干代码中，`NixlBaseConnector` 将这两个方法实现为 `pass`，采用整请求异步 RDMA READ（默认 Pull）或后台线程 `NIXL WRITE`（Push）。原因有二：一是逐层 Python 钩子不能进整图 CUDA Graph（必须强制 `PIECEWISE` 模式）；二是 P 在 Prefill 开始前通常尚未绑定目标 D，整请求异步传输可以与路由器完全解耦并通过多请求并发掩盖延迟。 |
| **实现分析** | 如果 $TP_P = 2$、$TP_D = 8$，P 节点上的 KV Block 怎么传给 D？什么时候才能安全释放？ | D 侧握手阶段通过 `compute_tp_mapping()` 算出每个 D rank 对应的单一源 P rank 与头切片偏移 `rank_offset_factor`（如 D0..D3 分别读 P0 的不同 KV 头切片）。同时记录 `local_consumers = 4`——P0 必须收齐全部 4 个 D rank 的读完成通知后才允许释放该物理块，否则会破坏仍在读取的同伴 rank。 |
| **方案选择** | 我们要给 64 卡 70B 集群上 PD 分离，发现白天是 RAG（8K 入／128 出）、晚上是 CoT（512 入／4K 出），还有 100 Gbps 以太网，你会怎么决策？ | 先算两笔账：（1）带宽账——100 Gbps 有效约 `10 GB/s`，8K BF16 KV 达 `2.5 GiB`（串行暴露 `~268 ms`），若不能换 RDMA／走同机 NVLink 或叠加 FP8 KV 减半体积，TTFT 可能倒退；（2）配比账——RAG 需重 P（`11P:5D`—`13P:3D`）、CoT 需重 D（`1P:15D`），静态拆分会在夜间崩到混布一半以下。要么引入可动态切换角色的弹性池 + FP8 KV + 400G RDMA，否则留在混布 Chunked Prefill 更稳。 |
| **排障验证** | 线上开启 NIXL PD 分离后，发现偶发输出乱码或 `vllm:nixl_num_declined_expired_reads` 飙升，怎么排查？ | 优先排查 P 侧租约是否提前过期：（1）看 `vllm:nixl_num_kv_expired_reqs` 与 `declined_expired_reads` 是否同步上升；（2）检查 Router／Proxy 是否在 P 返回 `kv_transfer_params` 后排队滞留超过了 `kv_lease_duration`（默认 30 s），因为请求进 D 前不会发心跳；（3）检查 D 节点单步 Forward 是否卡死导致 5 s 心跳中断，或双机单调时钟漂移是否异常；（4）应急时可适当调大 `kv_lease_duration` 并将 `kv_load_failure_policy` 设为 `recompute` 兜底，但根治必须修 Router 排队与准入反压。 |

---

## 8. 适用范围与延伸

- **本节的简化假设与未验证边界**：
  - 逐层流水模型假设各层计算与传输耗时均匀，且忽略交换机多流拥塞与 RoCE 尾延迟抖动；
  - P:D 容量规划器采用稳态均值速率与 Little's Law 近似，未建模多租户到达突发性（burstiness）引起的瞬时队列放大（可结合上一节开环压测与排队论进一步细化）；
  - 本节所有实验在 CPU 环境下完成解析复算与离散事件仿真，未在真实多机 H100／IB 集群上采集端到端 GPU 压测数据；vLLM 源码分析锚定 `origin/main` 固定 commit `16463f0f386fe6260fb6c0c037f28f687c8a122b`，后续版本接口与默认参数可能演进。
- **常见误区速查**：
  - ❌ “上了 PD 分离，TTFT 一定更低” → 错！跨机 KV 传输引入新延迟，低带宽或短 Prompt 无干扰场景下 TTFT 反而可能变差，PD 分离的核心收益是高并发严格双 SLO 下的 **Goodput**；
  - ❌ “KV 传输慢就一定得上逐层流水” → 错！短 Prompt 下逐层同步开销会反超整请求串行；且在生产引擎里还要权衡 CUDA Graph 捕获约束与路由器解耦成本；
  - ❌ “把 P 侧超时调大就万事大吉” → 错！固定大超时会在 D 节点宕机时把 P 侧显存迅速钉死，必须使用短初始租约 + 入队即心跳 + 过期读门禁的组合。
- **后续延伸阅读**：
  - 下一节 [04.09 投机解码无损校验与接受率模型](../09-speculative-decoding-verification/README.md)：在 PD 分离把 Decode 独立出来之后，如何进一步打破单请求自回归的显存带宽瓶颈；
  - 跨章联动 [08.06 KV Cache 量化与推理服务落地](../../08-quantization/06-kv-cache-quantization-and-serving/README.md)：把 KV 压缩到 FP8 后，如何同时减半跨机 RDMA 临界带宽 $B^*$ 并翻倍 D 节点并发槽位。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
