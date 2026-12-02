# 论文与排队论基础阅读笔记

访问与核验日期：`2026-12-02`（`Asia/Shanghai`）。本文档归档本节涉及的一手论文、演讲文献及经典排队论公式的核验笔记；不另行再分发受版权保护的全文 PDF，仅保留核心定义、符号对照、假设条件及与 vLLM 当前实现（`16463f0f386fe6260fb6c0c037f28f687c8a122b`）的对应与差异。

---

## 1. Schroeder, Wierman & Harchol-Balter (2006) — *Open Versus Closed: A Cautionary Tale*

- **题名**：Open Versus Closed: A Cautionary Tale
- **作者**：Bianca Schroeder、Adam Wierman、Mor Harchol-Balter（Carnegie Mellon University）
- **发表会议与页码**：*3rd USENIX Symposium on Networked Systems Design and Implementation (NSDI '06)*，pp. 239–252，2006 年 5 月
- **官方链接**：
  - 会议页面：<https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale>
  - 官方 PDF：<https://www.usenix.org/events/nsdi06/tech/full_papers/schroeder/schroeder.pdf>
- **核验范围**：Section 1（Introduction，含 Figure 1(a)/(b)）、Section 2–3（开环与闭环模型差异与系统行为对比）、Section 4（真实工作负载与基准套件）、Section 5–6（Partly-Open 模型与八条工程原则）
- **核心定义与机制**：
  - **闭环系统（Closed System，Figure 1(a)）**：系统中存在固定数量 $N$（多道程序并发度 MPL，Multiprogramming Level）的客户端。只有在前一个请求**完成**并经过一段思考时间（think time，$Z \ge 0$）之后，客户端才发送下一个请求。因此，一旦服务端变慢，新请求进入速率会**被动下降**，系统在途请求数永远被封顶在 $N$ 以内。
  - **开环系统（Open System，Figure 1(b)）**：外部到达流以独立速率 $\lambda$（例如泊松过程）持续到达，**与服务端是否完成旧请求无关**。只要到达率 $\lambda$ 接近或超过服务能力 $\mu$，队列长度与响应时间会非线性激增甚至发散。
  - **半开环系统（Partly-Open System，Section 5–6）**：用户会话（session）按开环到达，但在单个会话内部，用户串行发起多轮请求（类似多轮对话 Agent 或带思考时间的交互式聊天），每轮完成后以概率 $p$ 继续下一轮。会话很短或并发不受限时表现接近开环；会话极长或客户端并发被强行封顶时趋近闭环。
- **核心发现与对推理压测的启示**：
  1. 在相同平均负载（utilization $\rho$）下，闭环压测由于并发数封顶、响应变慢时自动降速，会**系统性低估**队列堆积与尾延迟（数量级偏差）。
  2. 调度策略（例如不同队列调度或抢占策略）在开环与闭环模型下可能呈现截然不同甚至反转的收益幅度——在闭环下不显著的排队优化，在开环高负载下可能大幅压低尾延迟。
- **与 vLLM 实现的对应与差异**：
  - `vllm/benchmarks/serve.py` 中默认 `--request-rate inf`（L1823），若再叠加 `--max-concurrency C`（L1063–1079），本质上是 $Z = 0$ 的**纯闭环**并发压测。
  - 当 `--request-rate` 设为有限值且不设 `--max-concurrency` 时，通过 `get_request`（L455–570）按预定时间表异步 `asyncio.create_task` 发出请求，属于**开环**压测；但若同时设置有限 `--request-rate` 与较小的 `--max-concurrency`，客户端信号量会把积压截留在压测机侧（`client_queue_time`），令 `ttft`／`e2el` 仅反映发包后耗时，必须显式加上 `e2el_including_client_queue`（L1428–1435）才能看到端到端等待。

---

## 2. Zhong et al. (2024) — *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*

- **题名**：DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving
- **作者**：Yinmin Zhong、Shengyu Liu、Junda Chen、Jianbo Hu、Yibo Zhu、Xuanzhe Liu、Xin Jin、Hao Zhang（北京大学、UC San Diego、StepFun）
- **发表会议与预印本**：*18th USENIX Symposium on Operating Systems Design and Implementation (OSDI '24)*，2024 年 7 月；arXiv:2401.09670
- **官方链接**：
  - USENIX 页面：<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>
  - arXiv 页面：<https://arxiv.org/abs/2401.09670>
- **核验范围**：Section 1–2（LLM 推理两阶段特征与共置干扰）、Section 2.1–2.2（TTFT／TPOT 与现有指标局限）、Section 3（Goodput 定义与优化目标）
- **核心定义与符号**：
  - **TTFT（Time to First Token）**：从请求到达至返回首个输出 token 的时间，决定用户感知的响应起步速度，由排队时间 + Prefill 计算主导。
  - **TPOT（Time per Output Token）**：请求生成阶段每个后续输出 token 的平均耗时，由 Decode 访存带宽及同批干扰主导。
  - **Goodput（有效吞吐）**：DistServe 指出传统原始吞吐（raw throughput，例如总 `tok/s` 或不计延迟的 `req/s`）忽视了在线交互体验。论文将 **Goodput** 定义为：**在保证至少 $90\%$（或指定 SLO attainment 比例）的请求同时满足 TTFT 与 TPOT 两项 SLO 约束的前提下，单 GPU（或系统）能够承载的最大请求速率（requests/s per GPU）**。
- **与 vLLM 实现的对应与差异（关键核验点）**：
  - `vllm/benchmarks/serve.py` 的 `--goodput` 参数帮助文本直接引用了 DistServe（L1946–1955）。
  - **实现差异 1（口径不同）**：DistServe 的论文口径是“在满足整体 SLO 达标率（如 $\ge 90\%$）条件下的最大可持续到达率 $\lambda_{\max}$”；而 vLLM 的 `calculate_metrics`（L693–717、L803）计算的是单次压测中**同时满足所配逐请求阈值（`ttft`、`tpot`、`e2el`）的完成请求数除以总时长**，即 `request_goodput = good_completed / dur_s`。这意味着在 vLLM 中，即使某次过载压测只有 $40\%$ 请求达标，`request_goodput` 仍会输出一个非零速率，容量规划时必须同时检查达标率（`good_completed / completed`）及 P95／P99 尾延迟！
  - **实现差异 2（缺少 ITL 门禁）**：vLLM 的 `check_goodput_args`（L1592）仅允许 `VALID_NAMES = ["ttft", "tpot", "e2el"]`，**不支持逐 token 的 `itl` 门禁**；因此长响应中间的短暂卡顿可能被 `tpot` 平均值掩盖而误计为“达标请求”。

---

## 3. Gil Tene — *How NOT to Measure Latency* 与协调遗漏（Coordinated Omission）

- **来源**：Gil Tene（Azul Systems CTO），*How NOT to Measure Latency*（QCon 系列演讲与 HdrHistogram 项目文档，2013–2015 年起广泛流传）
- **参考入口**：
  - HdrHistogram 官方项目说明与协调遗漏校正原理：<https://hdrhistogram.org/> / QCon 演讲资料（检索见 `references.md`）
- **核心概念**：
  - **协调遗漏（Coordinated Omission）**：当压测工具或测量端把“下一次发包时刻”与“被测系统的响应完成时刻”耦合在一起时，被测系统一旦发生卡顿（如 GC 停顿、锁竞争、LLM 场景下的长 Prefill 抢占或 KV Swap 阻塞），压测客户端会**同步慢下来甚至暂停发包**。结果，在系统表现最差的那段时间窗口里，本应到达的大量请求被遗漏或顺延，测量端只记录了正在进行的少数几个请求经历了高延迟，从而严重粉饰了 P99／P99.9 尾延迟。
  - **校正思路**：
    1. 从源头采用真正的**开环定时发包**（每个请求的逻辑到达时刻 `scheduled_arrival_time` 独立于服务端完成时刻，延迟始终按 `finish_time - scheduled_arrival_time` 计算）。
    2. 在无法解除闭环约束时，用期望发包间隔对停顿期间被遗漏的样本进行补偿（如 HdrHistogram 的 `recordValueWithExpectedInterval`），或像 vLLM 新增的 `client_queue_time`（L1078）那样显式把客户端排队等待加回端到端延迟。

---

## 4. 经典排队论支撑：Little's Law、Pollaczek–Khinchine 与 Kingman 近似

### 4.1 Little's Law（1961）

- **原始论文**：John D. C. Little, *"A Proof for the Queuing Formula: $L = \lambda W$"*, *Operations Research*, Vol. 9, No. 3, pp. 383–387, May–June 1961. DOI: `10.1287/opre.9.3.383`.
- **核心公式**：在平稳、稳定系统（到达率等于离开率且均值有限）下，无论到达分布、服务时间分布或排队规则如何，恒有：
  $$L = \lambda W$$
  - $L$：系统内平均在途请求数（排队中 + 正在服务中，单位：req）。
  - $\lambda$：长期有效到达率（吞吐率，单位：req/s）。
  - $W$：单条请求在系统中的平均总停留时间（等待 + 服务，单位：s）。
- **有限时间窗的精确恒等式（教学验证关键）**：若在有限时间区间 $[0, T]$ 内系统起始为空且结束时清空（全部 $K$ 条请求均在 $[0, T]$ 内到达并离开），则按面积积分有精确恒等式 $\int_0^T N(t)\,dt = \sum_{i=1}^K W_i$，从而：
  $$\bar{L}_{[0,T]} = \frac{1}{T}\int_0^T N(t)\,dt = \frac{K}{T} \cdot \frac{1}{K}\sum_{i=1}^K W_i = \bar{\lambda}_{[0,T]} \cdot \bar{W}_{[0,T]}$$
  本节练习一的单元测试即直接利用该精确恒等式检验离散事件仿真器的时间轴记账正确性。

### 4.2 排队非线性膨胀：M/M/1、Pollaczek–Khinchine（M/G/1）与 Kingman 近似（G/G/1）

- 设单服务台平均服务时间为 $\mathbb{E}[S] = 1 / \mu$，到达率为 $\lambda$，利用率 $\rho = \lambda / \mu = \lambda \mathbb{E}[S] < 1$。
- **M/M/1（泊松到达、指数服务）**：平均排队等待时间
  $$\mathbb{E}[W_q] = \frac{\rho}{1 - \rho} \mathbb{E}[S]$$
  当 $\rho$ 从 $0.5$ 升至 $0.9$ 再升至 $0.95$，系数 $\frac{\rho}{1-\rho}$ 从 $1$ 暴涨到 $9$ 再到 $19$——利用率只多榨出最后 $10\%$ 吞吐，排队等待却放大一个数量级。
- **Pollaczek–Khinchine 公式（M/G/1 精确解）**：记服务时间平方变异系数 $C_s^2 = \mathrm{Var}(S) / (\mathbb{E}[S])^2$，则
  $$\mathbb{E}[W_q] = \left(\frac{1 + C_s^2}{2}\right) \left(\frac{\rho}{1 - \rho}\right) \mathbb{E}[S]$$
  这直接解释了为何**固定长度合成数据集**（`RandomDataset` 默认 `range_ratio = 0.0` 使 $C_s^2 \approx 0$）测出的排队延迟会系统性低于真实变长对话分布（$C_s^2 \ge 1$，重尾长上下文甚至 $C_s^2 \gg 1$）！
- **Kingman 近似（G/G/1 重负载近似）**：记到达间隔平方变异系数 $C_a^2 = \mathrm{Var}(A) / (\mathbb{E}[A])^2$，则
  $$\mathbb{E}[W_q] \approx \left(\frac{C_a^2 + C_s^2}{2}\right) \left(\frac{\rho}{1 - \rho}\right) \mathbb{E}[S]$$
- **与 vLLM `burstiness` 参数的精确数学对应**：
  在 `vllm/benchmarks/serve.py`（L528–532）中，到达间隔 $A \sim \mathrm{Gamma}(k, \theta)$，其中形状参数 $k = \text{burstiness}$，尺度参数 $\theta = \frac{1}{\lambda k}$。由 Gamma 分布性质：
  $$\mathbb{E}[A] = k\theta = \frac{1}{\lambda}, \qquad \mathrm{Var}(A) = k\theta^2 = \frac{1}{k\lambda^2} \implies C_a^2 = \frac{\mathrm{Var}(A)}{(\mathbb{E}[A])^2} = \frac{1}{k} = \frac{1}{\text{burstiness}}$$
  因此：
  - `burstiness = 1.0`（泊松到达）：$C_a^2 = 1$；
  - `burstiness = 0.25`（突发流量）：均值 $\lambda$ 不变，但 $C_a^2 = 4$，到达波动项放大 $4$ 倍，显著抬高队列与尾延迟；
  - `burstiness = inf`（等间隔到达）：$C_a^2 = 0$，最理想、最平滑但也最容易低估真实线上突发的尾延迟。
- **模型局限声明**：单服务台 G/G/1 模型不能直接给出 Continuous Batching（服务速率随批大小动态变化、Prefill／Decode 共置干扰）下的精确延迟数值，但“利用率逼近饱和的 $\frac{\rho}{1-\rho}$ 拐点”以及“到达突发性 $C_a^2$ 与长度方差 $C_s^2$ 放大尾延迟”的定性规律在推理服务中同样成立，实际容量拐点仍须通过开环压测实测标定。
