---
title: "在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？"
date: "2026-12-02"
timezone: "Asia/Shanghai"
status: published
chapter: "04-inference-serving"
section: "07"
article_id: "04.07"
topics: [serving-benchmark, open-loop, closed-loop, coordinated-omission, goodput, slo, ttft, itl]
prerequisites: ["02.03", "04.04", "04.05", "06.05"]
source_checked_at: "2026-12-02T15:23:12+08:00"
---

# 在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？

<!-- textbook-nav -->
> 所属章节：[第 4 章：大模型推理引擎与服务调度](../README.md) ｜ 本节编号：`04.07` ｜ 发布日期：`2026-12-02`
> 上一节：[Prefix Caching 命中条件与安全隔离](../06-prefix-cache-safe-reuse/README.md) ｜ 下一节：[Prefill／Decode 分离部署与 KV 传输](../08-prefill-decode-disaggregation/README.md) ｜ [全书总目录](../../index.md)

> 在线推理压测必须区分**闭环（Closed-Loop，固定并发度发包）**与**开环（Open-Loop，按独立到达率发包）**：闭环会在服务卡顿时被动降速，产生**协调遗漏（Coordinated Omission）**，把秒级排队尾延迟粉饰成几百毫秒；而原始饱和吞吐、逐请求平均 TPOT 与固定前缀合成数据会进一步高估单副本容量。
>
> 读完本节，你应能用排队论与小规模手算讲清开环／闭环的本质差异，识别 vLLM 压测脚本中的并发闸门、Goodput 与前缀缓存陷阱，并基于开环 SLO Goodput 给出有安全余量的副本容量规划。

建议先读 [02.03 GPU 异步执行、stream 与事件计时](../../02-gpu-and-kernels/03-gpu-asynchronous-timing/README.md)、[04.04 Continuous Batching 与请求调度](../04-continuous-batching-scheduling/README.md)、[04.05 长 Prompt 干扰与 Chunked Prefill](../05-chunked-prefill-interference/README.md) 与 [06.05 训练 Profiler 时间轴与瓶颈归因](../../06-training-memory-and-reliability/05-training-profiler-timeline/README.md)；涉及前缀缓存命中失真时也可对照 [04.06 Prefix Caching 命中条件与安全隔离](../06-prefix-cache-safe-reuse/README.md)。本节会在首次出现每个排队与压测术语时就地给出定义和单位。

---

## 1. 从一个真实场景开始

假设你负责为一个在线对话与代码助手集群做上线前容量规划：业务峰值预计为 `40 req/s`（每秒到达 40 条用户请求），产品给出的体验底线（**SLO，Service Level Objective，服务等级目标**）是：

- **首字延迟 TTFT（Time to First Token）** 不超过 `600 ms`（用户发完消息后 0.6 秒内看到第一个字）；
- **单步生成间隔 ITL（Inter-Token Latency）** 不超过 `120 ms`（生成过程中不能出现明显的“卡住不动”）；
- **平均单字耗时 TPOT（Time per Output Token）** 不超过 `50 ms`（整体流式吐字速率至少 `20 tok/s`）。

一位工程师在单副本上跑了两次看似标准的压测：

1. 用 `vllm bench serve --request-rate inf --max-concurrency 32` 固定 32 并发压测，看到单副本输出吞吐高达 `560+ tok/s`、请求吞吐超过 `5.2 req/s`；
2. 顺手又用小并发扫了一眼延迟，看到哪怕偶发一次 `200 ms` 的长 Prompt 抢占或 GC 卡顿，报告里的 P99 也只比基线多出 `200 ms`，觉得“留 20% 余量，按 `5.25 req/s` 算只要 10 个副本就够了”。

然而真正上线到晚高峰，请求流量并不是由 32 个礼貌的压测协程控制——数以万计的外部用户不会因为你的 GPU 慢了就暂停点击发送。一次短促的流量突发叠加几条 4K 长上下文请求，队列瞬间积压，线上 P99 TTFT 从不到 `0.6 s` 飙升到数秒甚至十几秒，服务大量超时重试，最终触发雪崩。

这就引出了本节唯一的主问题：**在线推理压测怎样区分开环与闭环，吞吐和尾延迟为何可能误导容量规划？**

---

## 2. 先补齐必要基础

### 2.1 先看清一个最简单的生活类比

想象一家咖啡店，有 4 名咖啡师同时工作，每人做好一杯咖啡需要 `400 ms`（为了方便和后面的数字对齐，这里把分钟换成毫秒）。因此这家店的**最大服务能力（service capacity）**是：

$$
\mu = \frac{4\text{ 杯}}{0.4\text{ s}} = 10\text{ req/s}
$$

现在有两种完全不同的“客流模式”来测这家店在“突然停电 200 ms”时的表现：

- **闭环模式（Closed-Loop）**：店里只有 4 位固定熟客。每人拿到一杯咖啡后立刻再点下一杯（思考时间为 `0`）。如果咖啡机突然停电 `200 ms`，这 4 位熟客就多等 `200 ms` 拿到手里这杯——但因为**没人拿到咖啡之前不会下新单**，门口永远不会排起长队！停电一结束，下一轮 4 杯又恢复 `400 ms`。
- **开环模式（Open-Loop）**：店门对着地铁口，不管店里是不是停电了，每秒依然有平均 $\lambda = 9\text{ req/s}$ 的新乘客源源不断推门进来点单。一旦停电 `200 ms`，4 位咖啡师停摆的同时，新订单继续涌入；停电结束后，店里虽然能以 `10 req/s` 赶工，但净消化速度只有 $\mu - \lambda = 10 - 9 = 1\text{ req/s}$，前面欠下的积压要花好几秒才能排空。

Bianca Schroeder、Adam Wierman 与 Mor Harchol-Balter 在 NSDI '06 的经典论文 *Open Versus Closed: A Cautionary Tale*（§1 Figure 1(a)/(b) 与 §2–3）中正式区分了这两类系统模型，并指出**半开环（Partly-Open，§5–6）**中间形态——例如多轮对话或 Agent 会话：新会话按外部速率开环到达，而单会话内部多轮请求带有用户阅读思考时间（think time $Z$）串行推进。论文警告：用闭环压测去评估真实开环服务，在相同平均利用率下会以**数量级**低估排队尾延迟，甚至颠倒调度策略的优劣排序。[Schroeder et al., NSDI '06](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale)

### 2.2 协调遗漏（Coordinated Omission）为什么会让压测“撒谎”？

在上面的咖啡店例子里，闭环压测之所以看起来风平浪静，是因为**压测客户端与被测服务端形成了隐式协同**：服务端一慢，客户端就同步放慢发包节奏；在服务端表现最差的 `200 ms` 里，客户端实际上“遗漏”了本该按外部到达率发出的请求。

Azul Systems CTO Gil Tene 在 *How NOT to Measure Latency* 演讲中把这种系统性测量偏差命名为**协调遗漏（Coordinated Omission）**。本质上讲：

> 如果你的压测工具在服务端变慢时自动少发请求，你就在系统最脆弱的时刻主动跳过了采样；最终报告的 P99 延迟看起来很漂亮，实际却只反映了“没被挡在门外的少数幸运请求”。

在线大模型推理中，最常见的协调遗漏来自两个地方：

1. 直接用固定并发度压测（如 `concurrency = 32`、无独立到达时间表），每条协程 `await` 上一条返回后才发下一条；
2. 虽然配置了开环到达率 $\lambda$，却同时套了一层较小的客户端并发信号量（如 `--max-concurrency`），并且**只从实际发包时刻 `start_time` 开始计时**，把请求在客户端信号量外等待的 `client_queue_time` 悄悄丢掉了。第 4 节我们会在 vLLM 当前源码里直接看到这两行代码。

### 2.3 四个核心延迟指标与口径差异

在进入推导之前，先把在线流式推理（streaming）的四个延迟指标及单位彻底对齐（均以毫秒 `ms` 为常见报告单位）：

- **TTFT（Time to First Token，首字延迟）**：从用户（或开环计划时刻）发出请求到收到第 1 个输出 token 的时间，等于「客户端／服务端排队等待 + Prefill 计算 + 首次网络与调度开销」。
- **ITL（Inter-Token Latency，逐 token 生成间隔）**：同一请求连续两个输出 token 到达的时间差。若一条请求共输出 $M$ 个 token（$M \ge 2$），它产生 $M - 1$ 个 ITL 样本；第 $k$ 个间隔为 $t_{k+1} - t_k$。它反映**每一步**是否发生卡顿。
- **TPOT（Time per Output Token，平均单字生成耗时）**：排除首字后，剩余 $M - 1$ 个输出 token 的**逐请求算术平均**耗时：
  $$
  \mathrm{TPOT} = \frac{\mathrm{E2EL} - \mathrm{TTFT}}{M - 1} = \frac{1}{M - 1} \sum_{k=1}^{M-1} \mathrm{ITL}_k \qquad (M > 1)
  $$
  当 $M = 1$ 时不存在后续 token 间隔（vLLM 在计算 Goodput 时将其视为 `0.0`，见第 4 节源码）。
- **E2EL（End-to-End Latency，端到端总延迟）**：从请求逻辑到达时刻到收到最后一个输出 token 的总时间，满足 $\mathrm{E2EL} = \mathrm{TTFT} + \sum_{k=1}^{M-1} \mathrm{ITL}_k$。

### 2.4 排队论直觉：Little's Law、利用率拐点与突发性方差

为什么利用率只从 $50\%$ 提到 $90\%$，尾延迟就会突然“起飞”？只需记住三条经典排队论工具（先看单服务台理想模型建立直觉，再说明它对连续批处理的适用边界）：

1. **Little's Law（利特尔法则）**（John D. C. Little, 1961, *Operations Research* 9(3):383–387）：在平稳稳定系统中，系统平均在途请求数 $L$（单位：req）、有效到达率／吞吐率 $\lambda$（单位：req/s）与平均系统停留时间 $W$（单位：s）满足普遍恒等式：
   $$
   L = \lambda W
   $$
   它在任何到达分布、服务时间分布与排队策略下都成立。更妙的是，对于**起止均为空系统**的有限观测窗口 $[0, T]$（共完成 $K$ 条请求），由时间轴面积相等 $\int_0^T N(t)\,dt = \sum_{i=1}^K W_i$ 可直接得到精确恒等式：
   $$
   \bar{L}_{[0,T]} = \frac{1}{T}\int_0^T N(t)\,dt = \frac{K}{T} \cdot \frac{1}{K}\sum_{i=1}^K W_i = \bar{\lambda}_{[0,T]} \bar{W}_{[0,T]}
   $$
   这条式子立刻揭示了**闭环压测的天花板**：若闭环并发度固定为 $C$ 且思考时间为 $0$，则系统内请求数被锁死为 $L \equiv C$。一旦服务卡顿令平均延迟 $W$ 翻倍，吞吐率 $\lambda = C / W$ 就必然减半——**闭环系统不可能产生超过 $C$ 的队列积压**。

2. **利用率 $\rho$ 的非线性拐点（M/M/1 与 Pollaczek–Khinchine 公式）**：记平均服务时间 $\mathbb{E}[S] = 1/\mu$，系统利用率 $\rho = \lambda / \mu < 1$。在泊松到达、一般服务时间分布（M/G/1，服务时间平方变异系数 $C_s^2 = \mathrm{Var}(S) / (\mathbb{E}[S])^2$）下，平均排队等待时间有精确解（Pollaczek–Khinchine 公式）：
   $$
   \mathbb{E}[W_q] = \left(\frac{1 + C_s^2}{2}\right)\left(\frac{\rho}{1 - \rho}\right)\mathbb{E}[S]
   $$
   看系数 $\frac{\rho}{1 - \rho}$：
   - $\rho = 0.50 \implies \frac{\rho}{1-\rho} = 1$；
   - $\rho = 0.80 \implies \frac{\rho}{1-\rho} = 4$；
   - $\rho = 0.90 \implies \frac{\rho}{1-\rho} = 9$；
   - $\rho = 0.95 \implies \frac{\rho}{1-\rho} = 19$。

   最后 $10\%$ 的利用率增益，换来的是排队等待的**数量级暴涨**。同时注意分子上的 $C_s^2$：如果压测只用固定输入／输出长度（$C_s^2 \approx 0$），平均排队等待直接比指数分布（$C_s^2 = 1$）砍掉一半，更远低于真实长短混杂的重尾分布（$C_s^2 > 1$）。

3. **到达突发性与 Kingman 近似（G/G/1）**：当到达间隔也不再是泊松分布，而是具有平方变异系数 $C_a^2 = \mathrm{Var}(A) / (\mathbb{E}[A])^2$ 的一般过程时，Kingman 重负载近似给出：
   $$
   \mathbb{E}[W_q] \approx \left(\frac{C_a^2 + C_s^2}{2}\right)\left(\frac{\rho}{1 - \rho}\right)\mathbb{E}[S]
   $$
   在 `vllm/benchmarks/serve.py` 中，到达间隔采用形状参数 $k = \text{burstiness}$、尺度参数 $\theta = \frac{1}{\lambda k}$ 的 Gamma 分布 $A \sim \mathrm{Gamma}(k, \theta)$。代入 Gamma 分布均值与方差公式：
   $$
   \mathbb{E}[A] = k\theta = \frac{1}{\lambda}, \qquad \mathrm{Var}(A) = k\theta^2 = \frac{1}{k\lambda^2} \implies C_a^2 = \frac{\mathrm{Var}(A)}{(\mathbb{E}[A])^2} = \frac{1}{k} = \frac{1}{\text{burstiness}}
   $$
   请记住这个非常反直觉的参数方向（初学者极易搞反）：在 vLLM 中，**`burstiness` 越小，流量越突发**！
   - `burstiness = 1.0`：泊松到达，$C_a^2 = 1$；
   - `burstiness = 0.25`：强烈突发，均值 $\lambda$ 不变，但 $C_a^2 = 4$，到达波动项放大 4 倍；
   - `burstiness = inf`：绝对等间隔到达，$C_a^2 = 0$，最理想却最脱离线上真实流量。

> **适用边界提醒**：真实 LLM 推理采用 Continuous Batching（`04.04`）与 Chunked Prefill（`04.05`），服务速率会随 batch 大小动态变化，且 Prefill 与 Decode 共置时会彼此抢占，因此 G/G/1 公式**不能**直接当成 GPU 绝对延迟的精确预测器；但它准确刻画了“$\rho \to 1$ 拐点暴涨”与“$C_a^2$、$C_s^2$ 放大尾延迟”的本质机制。

---

## 3. 用具体例子走一遍

### 3.1 手算最小例子：`10 req/s` 服务遇到一次 `200 ms` 卡顿

为了用纸笔完整复算，设定一个与前文咖啡店完全同构的教学仿真模型（与 `code/answers.py` 及 `evidence/runs/cpu/results.json` 数值逐位一致）：

- 服务副本有 `4` 个并行服务槽位（`num_slots = 4`），每条请求在槽位上耗时固定为 `400 ms`：Prefill `80 ms` 吐出第 1 个 token，随后 `8` 步 Decode 每步 `40 ms`（共输出 `9` 个 token，基线 `TTFT = 80 ms`、`ITL = 40 ms`、`E2EL = 400 ms`）。
- 标称稳态容量：$\mu = 4 / 0.4\text{ s} = 10\text{ req/s}$。
- 卡顿事件：在 `[500 ms, 700 ms)` 发生一次持续 `200 ms` 的全局停顿（模拟无分块的长 Prompt 阻塞、KV Swap 或 GC Pause），所有槽位暂停推进 `200 ms`。

先看 **闭环（`concurrency = 4`，无思考时间）** 发出前 12 条请求的时间线：

| 请求波次 | 请求编号 | 到达时刻 | 完成时刻 | TTFT | 最大 ITL | E2EL | 发生了什么 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 第 1 波 | `closed-0000`–`0003` | `0.0 ms` | `400.0 ms` | `80.0 ms` | `40.0 ms` | `400.0 ms` | 正常运行，未遇停顿 |
| 第 2 波 | `closed-0004`–`0007` | `400.0 ms` | `1000.0 ms` | `80.0 ms` | `240.0 ms` | `600.0 ms` | `480 ms` 吐首字，第 1 步 Decode 撞上 `[500, 700)` 停顿，仅多耗时 `200 ms` |
| 第 3 波 | `closed-0008`–`0011` | `1000.0 ms` | `1400.0 ms` | `80.0 ms` | `40.0 ms` | `400.0 ms` | 客户端等第 2 波全部完成才发包，**排队瞬间归零** |

只看闭环报告，这次 `200 ms` 卡顿仅影响了 **4 条请求**，后续请求零排队！

现在换到 **开环（$\lambda = 9\text{ req/s}$，即 $\rho = 0.90$）**——先看最温和、毫无随机波动的**等间隔到达**（每 `111.11 ms` 到达 1 条，`burstiness = inf`）：

| 请求区间 | 到达时刻 | 开始服务时刻 | 完成时刻 | TTFT | E2EL | 积压状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `open-0000` | `0.00 ms` | `0.00 ms` | `400.00 ms` | `80.00 ms` | `400.00 ms` | 停顿前已完成 |
| `open-0001`–`0003` | `111.11`–`333.33 ms` | 即刻开始 | `711.11`–`933.33 ms` | `80.00 ms` | `600.00 ms` | Decode 中途撞上 `200 ms` 停顿（最大 ITL `240 ms`） |
| `open-0004` | `444.44 ms` | `444.44 ms` | `1044.44 ms` | `280.00 ms` | `600.00 ms` | Prefill 撞上停顿，TTFT 增加 `200 ms` |
| `open-0005`–`0008` | `555.56`–`888.89 ms` | `711.11`–`1044.44 ms` | `1111.11`–`1444.44 ms` | `235.56 ms` | `555.56 ms` | 槽位全满，被迫排队 `155.56 ms` |
| `open-0009`–`0012` | `1000.00`–`1333.33 ms` | `1111.11`–`1444.44 ms` | `1511.11`–`1844.44 ms` | `191.11 ms` | `511.11 ms` | 仍排队 `111.11 ms`（每 4 条仅追回 `44.44 ms`） |
| `open-0013`–`0016` | `1444.44`–`1777.78 ms` | `1511.11`–`1844.44 ms` | `1911.11`–`2244.44 ms` | `146.67 ms` | `466.67 ms` | 仍排队 `66.67 ms` |
| `open-0017`–`0020` | `1888.89`–`2222.22 ms` | `1911.11`–`2244.44 ms` | `2311.11`–`2644.44 ms` | `102.22 ms` | `422.22 ms` | 仍排队 `22.22 ms` |
| `open-0021` | `2333.33 ms` | `2333.33 ms` | `2733.33 ms` | `80.00 ms` | `400.00 ms` | 直到停顿开始后约 `1.83 s` 才排空队列！ |

算一笔简单的账就明白为什么每波 4 条只能追回 `44.44 ms`：4 条开环请求的到达跨度是 $4 / 9\text{ s} = 444.44\text{ ms}$，而 4 个槽位处理一轮需要 `400.00 ms`，净余量仅 $44.44\text{ ms}$。从全局恢复速率看，排空一次 `200 ms` 卡顿所需时间约为：

$$
T_{\text{recover}} \approx \frac{\text{stall}}{1 - \rho} = \frac{200\text{ ms}}{1 - 0.90} = 2000\text{ ms}
$$

哪怕在**毫无随机波动**的等间隔开环流量下，单次 `200 ms` 卡顿也波及了连续 **20 条请求**（`open-0001` 至 `open-0020`），是闭环的 5 倍。

### 3.2 加入泊松／突发流量与周期性卡顿：2000 条请求对照

如果每隔 `2.5 s` 发生一次 `200 ms` 卡顿（仅占 $8\%$ 时间，实际有效容量从 `10.0 req/s` 降至 `9.2 req/s`，在 $\lambda = 9\text{ req/s}$ 下有效利用率 $\rho_{\text{eff}} = 9 / 9.2 \approx 97.8\%$），再加上真实的泊松到达（`burstiness = 1.0`）或突发到达（`burstiness = 0.25`），前一次卡顿的积压还没排空，下一次随机簇拥或停顿就叠加上来。

下表来自本节练习一的真实 CPU 离散事件仿真结果（详见 [运行摘要](evidence/runs/cpu/summary.txt) 与 [JSON 数据](evidence/runs/cpu/results.json)；属于合成教学仿真，非真实 GPU 实测）：

| 实验配置（`10 req/s` 服务，2000 条请求） | 吞吐 (`req/s`) | 真实 E2EL P50 | 真实 E2EL P99 | 客户端发包后 P99 | 真实 TTFT P99 | 平均在途 $L$ | Little's Law 相对误差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 闭环 `C=4`，无停顿 | `10.00` | `400.0 ms` | `400.0 ms` | `400.0 ms` | `80.0 ms` | `4.000` | `1.11e-16` |
| 闭环 `C=4`，每 `2.5 s` 停 `200 ms` | `9.21` | `400.0 ms` | **`600.0 ms`** | `600.0 ms` | `280.0 ms` | `4.000` | `1.11e-16` |
| 开环 $\lambda=9$，`burstiness=inf`，周期停顿 | `8.98` | `511.1 ms` | `600.0 ms` | `600.0 ms` | `280.0 ms` | `4.471` | `3.77e-15` |
| 开环 $\lambda=9$，泊松 `b=1.0`，无停顿 | `8.96` | `664.0 ms` | **`2449.2 ms`** | `2449.2 ms` | `2129.2 ms` | `7.654` | `2.79e-15` |
| 开环 $\lambda=9$，泊松 `b=1.0`，周期停顿 | `8.91` | `1928.1 ms` | **`5207.5 ms`** | `5207.5 ms` | `4795.4 ms` | `19.203` | `3.70e-16` |
| 开环 $\lambda=9$，泊松 `b=1.0` + 信号量 `max_concurrency=4` | `8.91` | `1928.1 ms` | **`5207.5 ms`** | **`600.0 ms`**（隐藏 `4715.4 ms` 客户端排队！） | `4795.4 ms`（发包后仅 `280.0 ms`） | `19.203` | `3.70e-16` |
| 开环 $\lambda=9$，突发 `b=0.25`，无停顿 | `8.79` | `1295.0 ms` | **`5185.1 ms`** | `5185.1 ms` | `4865.1 ms` | `13.652` | `2.73e-15` |
| 开环 $\lambda=9$，突发 `b=0.25`，周期停顿 | `8.64` | `1954.7 ms` | **`9173.9 ms`** | `9173.9 ms` | `8808.7 ms` | `20.820` | `6.83e-16` |

盯着表格里最刺眼的三组数字：

1. **闭环 vs 开环泊松（同样周期停顿）**：闭环 `C=4` 报告的 P99 是 **`600.0 ms`**，而开环泊松 $\lambda = 9$ 的真实 P99 是 **`5207.5 ms`**（**放大 8.7 倍**），因为闭环把在途请求数死锁在 $L = 4.000$，而开环平均在途堆积到了 $L = 19.203$！
2. **同样 $\lambda = 9$，只把 `burstiness` 从 `1.0` 调到 `0.25`**（对应 $C_a^2$ 从 `1` 增至 `4`）：即使完全没有停顿，P99 就从 `2449.2 ms` 翻倍到 `5185.1 ms`；叠加周期停顿后更飙升到 **`9173.9 ms`**（闭环的 **15.3 倍**）。
3. **半遮掩的并发信号量陷阱（第 6 行）**：当开环到达流叠加上 `max_concurrency = 4` 的客户端信号量时，用户真实经历的 P99 依然是 `5207.5 ms`，但如果压测脚本只统计发出 HTTP 请求之后的延迟（`in-flight P99`），报告出来的数字立刻掉回虚假的 **`600.0 ms`**（`TTFT` 掉回 `280.0 ms`）——足足 `4715.4 ms` 的 P99 等待被藏在了客户端信号量队列里！

下图总结了闭环与开环在面对同一服务停顿时的反馈机制分叉（独立图源见 [open-vs-closed-loop.mmd](figures/open-vs-closed-loop.mmd)，本图为机制教学示意图，非真实 trace）：

```mermaid
flowchart TD
    subgraph CL["闭环压测（Closed-Loop：固定并发度 C）"]
        C1["C 个压测协程发送初始请求"] --> C2["服务出现 200 ms 卡顿（长 Prefill 或 GC）"]
        C2 --> C3["在途 C 条请求完成变慢（仅多等 200 ms）"]
        C3 --> C4["客户端等旧请求返回后才发新请求（被动降速）"]
        C4 --> C5["结果：协调遗漏掩盖排队，P99 虚低（如 600 ms），仅吞吐小幅下滑"]
        C4 -. "完成反馈驱动下一次发包" .-> C1
    end

    subgraph OL["开环压测（Open-Loop：独立到达率 λ 与突发性 burstiness）"]
        O1["外部泊松／Gamma 到达流按既定时间表持续到达"] --> O2["服务出现同样的 200 ms 卡顿"]
        O2 --> O3["到达流不降速，等待队列迅速堆积"]
        O3 --> O4["高利用率下排空缓慢（恢复时间约 stall / (1 - ρ)）"]
        O4 --> O5["结果：真实暴露秒级 TTFT／E2E 尾延迟，准确标定 SLO Goodput 拐点"]
    end

    C5 --> D["容量规划对比：原始饱和吞吐与闭环延迟会低估所需副本数"]
    O5 --> D
```

### 3.3 拆解三个最常误导容量规划的压测指标

除了混淆开环与闭环，工程团队在看压测报表时还经常踩进另外三个定量陷阱。我们逐一用精确算术拆穿它们：

#### 陷阱一：拿“饱和原始吞吐”冒充“SLO 有效吞吐（Goodput）”

在离线推理或高并发闭环下，把 batch 塞满可以榨出极高的原始输出吞吐（`tok/s`）与请求吞吐（`req/s`），但此时首字排队和每步耗时早已突破在线 SLO。Zhong 等人在 DistServe（OSDI '24，§2–3）中强调，在线服务容量规划必须看 **Goodput（有效吞吐）**——即**在满足指定比例（如 $\ge 90\%$）请求同时达标 TTFT 与 TPOT SLO 的前提下，单副本可持续承载的最大请求速率**。[DistServe, OSDI '24](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

看本节练习二的连续批处理单副本仿真数据（`max_batch_requests = 32`、`max_tokens_per_step = 1280`，长短混合 Prompt `512`–`4096`，SLO：`TTFT <= 600 ms`、`TPOT <= 50 ms`、`ITL <= 120 ms`、达标率 $\ge 90\%$，目标峰值 `40 QPS`，预留 `20%` 安全余量；数据见 [summary.txt](evidence/runs/cpu/summary.txt)）：

| 到达率 $\lambda$ | 原始吞吐 (`req/s` / `tok/s`) | P99 TTFT | P99 TPOT | 最大 ITL | 请求级达标率（TTFT+TPOT） | 严格 ITL 达标率（+max ITL） |
| --- | --- | --- | --- | --- | --- | --- |
| `1.0 req/s` | `1.02` / `109.2` | `445.4 ms` | `22.1 ms` | `117.0 ms` | `100.0%` | `100.0%` |
| `2.0 req/s` | `2.05` / `220.2` | `482.3 ms` | `29.2 ms` | `119.1 ms` | `100.0%` | `100.0%`（严格 ITL 上限） |
| `3.0 req/s` | `3.17` / `339.7` | `517.7 ms` | `36.9 ms` | `122.2 ms` | `100.0%` | `70.6%`（超 120 ms！） |
| `4.0 req/s` | `4.41` / `476.8` | `573.1 ms` | `49.4 ms` | `126.9 ms` | `98.8%`（请求级 Goodput `4.35 req/s`） | `6.2%` |
| `5.0 req/s` | **`5.25`** / **`567.4`** | `1692.0 ms` | `60.8 ms` | `130.5 ms` | `5.6%`（已雪崩） | `0.0%` |
| `6.0 req/s` | `5.10` / `547.4` | `7052.8 ms` | `61.6 ms` | `130.5 ms` | `0.0%` | `0.0%` |

注：稳态窗口仅截取 `160` 条请求，泊松到达在有限样本窗内存在正常随机起伏，因此未过载点（如 `4.0 req/s`）的局部实测吞吐略高于名义配置速率（`4.41 req/s`），而进入过载区（`6.0`–`8.0 req/s`）后稳定收敛在约 `5.02`–`5.10 req/s` 的饱和平台。

按副本规划公式 $R = \lceil \lambda_{\text{peak}} / (\lambda_{\text{cap}} \cdot (1 - h)) \rceil$（$\lambda_{\text{peak}} = 40$，$h = 0.20$）：

- **按原始饱和吞吐（`5.25 req/s`）拍脑袋估算**：$\lceil 40 / (5.25 \times 0.8) \rceil = \mathbf{10}$ 个副本——晚高峰一到，单副本实承 `4.0+` 到 `5.0 req/s`，P99 TTFT 立刻冲向 `1.7 s` 以上；
- **按请求级 Goodput（`4.35 req/s`）规划**：$\lceil 40 / (4.35 \times 0.8) \rceil = \mathbf{12}$ 个副本；
- **若产品同时强制单步 `ITL <= 120 ms`（在 `max_tokens_per_step = 1280` 粗分块下）**：严格 ITL Goodput 只有 `2.05 req/s`，需要 $\lceil 40 / (2.05 \times 0.8) \rceil = \mathbf{25}$ 个副本！这反过来暴露了一个关键工程杠杆：不要盲目按 `25` 副本直接买卡，可以先收紧 Chunked Prefill 预算（见 `04.05`）压低单步 ITL 尖峰——同时权衡分块过细会拉长长 Prompt 自身的 TTFT，因此必须在修改分块预算后重新跑开环扫描标定新的 Goodput 拐点。

#### 陷阱二：用逐请求平均 TPOT 代替逐 token 的 ITL 分布

假设一条流式回答共生成 `500` 个 token（因此有 `499` 个 token 间隔）。其中 `498` 步非常流畅，每步 `20 ms`，但中途因为一次大 Prompt 抢占或 KV Swap 卡住了整整 `2000 ms`（2 秒钟界面一动不动！）。我们来算它的 TPOT：

$$
\mathrm{TPOT} = \frac{498 \times 20\text{ ms} + 2000\text{ ms}}{499} = \frac{11960\text{ ms}}{499} \approx \mathbf{23.97\text{ ms}}
$$

这正是初学者最容易踩的坑：**`23.97 ms` 远低于 `50 ms` 的 TPOT SLO，整条请求被请求级指标判为“优秀”！** 只要输出足够长，单次 2 秒级的严重卡顿就会被几百个正常步长摊薄到几乎不可见。在练习二场景 2A 中，10 条请求里有 2 条遭遇这种 `2000 ms` 卡顿：请求级达标率显示 **`100.0%`**（`Goodput = 1.00 req/s`），而加入 `max ITL <= 200 ms` 的严格门禁后，达标率跌至 **`80.0%`**（不满足 90% 门禁），2 条被 TPOT 掩盖的卡顿请求立刻现形。

#### 陷阱三：合成数据固定长度、意外命中 Prefix Cache 与缺少 Warmup／Cooldown

压测结果还可以被“过于干净的数据集和计时窗口”彻底扭曲：

1. **固定长度掩盖方差**：如果所有样本都是完全相同的 `1024` 输入 + `128` 输出，服务时间变异系数 $C_s^2 \approx 0$，并且不会出现偶发 4K／8K 长 Prompt 把整轮 step 拉长，从而严重低估真实线上的 TTFT／ITL 尾延迟。
2. **意外命中 Prefix Caching（`04.06`）**：若服务端默认开启自动前缀缓存（APC），而压测脚本反复发送同一段固定提示词或共享过长的合成前缀，几乎全部请求都会跳过大段 Prefill。练习二场景 2C 在过载的 `5.0 req/s` 上对照了 `0%` 真实命中与 `90%` 意外命中：真实 P99 TTFT 为 **`1692.0 ms`**（达标率仅 `5.6%`），意外命中 90% 前缀后 P99 TTFT 骤降至 **`68.3 ms`**（达标率飙至 `100.0%`），把一台已经严重过载的机器伪装成了轻松达标！
3. **缺少 Warmup 与 Cooldown 裁剪**：没有预热会把首次 CUDA Graph 捕获、JIT 编译或内存池扩容算进前几条请求的延迟；而把收尾排空阶段（不再有新请求进入、并发逐渐降到 1 的尾巴）混进吞吐分母，又会拉低稳态吞吐并稀释高并发延迟分布。

---

## 4. 从原理走到当前代码

下面我们直接追踪 vLLM 官方仓库 `origin/main` 固定 commit [`16463f0f386fe6260fb6c0c037f28f687c8a122b`](https://github.com/vllm-project/vllm/commit/16463f0f386fe6260fb6c0c037f28f687c8a122b)（获取时间 `2026-12-02T15:23:12+08:00`，Apache-2.0；注意这是当日 `main` 分支，而非某一历史稳定发行版默认行为）的压测实现。每段代码都对应前面提出的一个具体问题，原文片段已归档于 `evidence/upstream/vllm/`。

### 4.1 到达流是如何生成的？为什么不传 `--request-rate` 就会全量瞬发？

**对应问题**：开环压测如何控制 $\lambda$ 和 `burstiness`，为什么会有“默认瞬发”与“缩放总时长”这两个细节？

查看 [`vllm/benchmarks/serve.py#L455-L570`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L455-L570)（归档见 [serve_arrival_and_metrics.py.txt](evidence/upstream/vllm/serve_arrival_and_metrics.py.txt)）与 CLI 默认值 [`#L1820-L1840`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1820-L1840)：

```python
# vllm/benchmarks/serve.py (commit 16463f0f386f..., L521-L550 节选)
if current_request_rate == float("inf"):
    delay_ts.append(0)
elif burstiness == float("inf"):
    delay_ts.append(1.0 / current_request_rate)
else:
    theta = 1.0 / (current_request_rate * burstiness)
    delay_ts.append(np.random.gamma(shape=burstiness, scale=theta))
...
for i in range(1, len(delay_ts)):
    delay_ts[i] += delay_ts[i - 1]
if ramp_up_strategy is None and delay_ts[-1] != 0:
    target_total_delay_s = total_requests / request_rate
    normalize_factor = target_total_delay_s / delay_ts[-1]
    delay_ts = [delay * normalize_factor for delay in delay_ts]
```

这里藏着三个必须知道的工程细节：

1. **`--request-rate` 默认值是 `float("inf")`（L1823）**：如果你忘了传 `--request-rate`，全部 `delay_ts` 都是 `0`，压测脚本会在 $t = 0$ 一瞬间把所有请求（默认 1000 条）全部塞进事件循环。
2. **Gamma 参数化验证**：`theta = 1.0 / (current_request_rate * burstiness)` 严格对应第 2.4 节推导的 $C_a^2 = 1 / \text{burstiness}$；只有 `burstiness == 1.0` 才是泊松过程，小于 `1` 更突发，等于 `inf` 才是等间隔。
3. **总时长归一化（L537–550）**：高突发（如 `burstiness = 0.25`）在小样本数下极易因为随机种子波动导致实际发送跨度偏离 `total_requests / request_rate`，从而让实际 $\rho$ 偏移。vLLM 预先生成全部间隔并乘以 `normalize_factor` 把总跨度对齐到目标时长，再在 L562–569 按 `start_ts + delay_ts[i] - time.time()` 绝对时刻唤醒（避免累积 sleep 漂移），并支持 `--self-timed` 直接回放真实 trace 时间戳（L551–560、L1916–1924）。

### 4.2 `--max-concurrency` 怎样把开环变成闭环，又把排队藏在哪儿？

**对应问题**：同时设置 `--request-rate` 和 `--max-concurrency` 时，vLLM 到底统计了哪段延迟？

查看 [`vllm/benchmarks/serve.py#L1063-L1079`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1063-L1079)、[`#L1172-L1180`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1172-L1180) 与 [`#L1426-L1436`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1426-L1436)（归档见 [serve_concurrency_and_warmup.py.txt](evidence/upstream/vllm/serve_concurrency_and_warmup.py.txt)）：

```python
# vllm/benchmarks/serve.py (commit 16463f0f386f..., L1063-L1079)
semaphore = (
    asyncio.Semaphore(max_concurrency)
    if max_concurrency
    else contextlib.nullcontext()
)

async def limited_request_func(
    request_func_input, session, pbar, request_arrival_time
):
    async with semaphore:
        output = await request_func(
            request_func_input=request_func_input, session=session, pbar=pbar
        )
    output.client_queue_time = output.start_time - request_arrival_time
    return output
```

逐行拆解这里的微妙之处：

- `request_arrival_time = time.perf_counter()` 记录在 `asyncio.create_task` 创建任务之前（L1172），也就是**逻辑到达时刻**；
- `output.start_time = time.perf_counter()` 则记录在 `async_request_openai_completions` 内部（[`endpoint_request_func.py#L253-L254`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/lib/endpoint_request_func.py#L253-L254)），位于 `async with semaphore:` **之内**——也就是**拿到信号量真正发包的时刻**；
- 因此 `output.ttft` 与 `output.latency`（E2EL）**都不包含** `output.client_queue_time`！
- 当你用默认 `--request-rate inf --max-concurrency 32` 时，由于 `math.isinf(request_rate)` 为真，连 `e2els_including_queue`（L1430）都不会计算，整个压测退化为 $Z = 0$ 的**纯闭环**并发模型。
- 即使你设置了有限 `--request-rate` 且叠加了 `--max-concurrency`，L1933–1934 中 `--percentile-metrics` 的默认值仅是 `"ttft,tpot,itl"`——**默认不会打印 `client_queue_time` 与 `e2el_including_client_queue`**，必须手动在 `--percentile-metrics` 中把它们加上，否则就会重演第 3.2 节表里“把 `5207.5 ms` 看成 `600.0 ms`”的乌龙！
- 此外，最新 `main` 分支还提供了 `--probe-request-rate`（L1084–1109、L1842–1849）：使用独立连接池发送单 token 探针请求、**绕过主负载的 `--max-concurrency` 信号量**，专门用于探测主压测是否已经把服务端拖入卡顿。

### 4.3 TTFT、TPOT、ITL 与 Goodput 的精确计算口径（论文 vs 源码差异）

**对应问题**：客户端怎样计时首字和每步间隔？vLLM 的 `--goodput` 和 DistServe 论文定义完全一致吗？

先看客户端流式接收计时 [`vllm/benchmarks/lib/endpoint_request_func.py#L253-L318`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/lib/endpoint_request_func.py#L253-L318)（归档见 [endpoint_request_func_ttft_itl.py.txt](evidence/upstream/vllm/endpoint_request_func_ttft_itl.py.txt)）：

```python
# endpoint_request_func.py (commit 16463f0f386f..., L290-L301, L318 节选)
timestamp = time.perf_counter()
if not first_chunk_received:
    first_chunk_received = True
    output.ttft = timestamp - st
else:
    output.itl.append(timestamp - most_recent_timestamp)
most_recent_timestamp = timestamp
...
output.latency = most_recent_timestamp - st
```

再看汇总与 Goodput 计算 [`vllm/benchmarks/serve.py#L678-L717`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L678-L717) 与 [`#L1589-L1608`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1589-L1608)：

```python
# serve.py (commit 16463f0f386f..., L678-L717 节选)
tpot = 0.0
if output_len > 1:
    latency_minus_ttft = outputs[i].latency - outputs[i].ttft
    tpot = latency_minus_ttft / (output_len - 1)
    tpots.append(tpot)
all_tpots.append(tpot)
itls += outputs[i].itl
...
if goodput_config_dict:
    ... # 仅支持 "ttft", "tpot", "e2el" (check_goodput_args L1592)
    for req_metric in zip(*valid_metrics):
        is_good_req = all([s >= r for s, r in zip(slo_values, req_metric)])
        if is_good_req:
            good_completed += 1
# L803: request_goodput = good_completed / dur_s
```

对照 DistServe 论文（OSDI '24，§2–3），这里有**四处关键源码实现事实与差异**：

1. **Goodput 定义差异**：DistServe 论文把 Goodput 定义为“满足整体 SLO 达标率（如 $\ge 90\%$）条件下的最大可持续到达率 $\lambda_{\max}$”；而 vLLM 的 `request_goodput = good_completed / dur_s` 是单次运行里“达标请求数除以总耗时”。在严重过载点上，即使 `60%` 请求超时，只要剩余 `40%` 短请求碰巧达标，vLLM 仍会打印一个非零 `Request goodput`！容量规划时**必须额外检查达标率 `good_completed / completed` 是否达到 SLO 门禁**（如 $\ge 90\%$ 或 $\ge 99\%$）。
2. **`--goodput` 不支持 `itl`**：`VALID_NAMES = ["ttft", "tpot", "e2el"]`（L1592）没有逐 token 的 `itl` 门禁，而且也不包含 `client_queue_time`。想抓第 3.3 节那种“TPOT 正常、单步卡顿 2 秒”的请求，必须打开 `--save-detailed` 离线检查每条请求的 `max(itl)` 或 P99 ITL。
3. **全局 `itls` 展平加权偏差**：L685 用 `itls += outputs[i].itl` 把所有请求的 chunk 间隔展平进同一个列表求分位数，长输出请求在全局 ITL 统计中天然占有更高权重；此外 `itl` 记录的是客户端收到的 **SSE chunk 间隔**，若服务端或代理把多个 token 打包进同一 chunk，chunk 间隔不等于单 token 步长。
4. **单 token 边界**：当 `output_len <= 1` 时，`tpot` 记为 `0.0` 并加入 `all_tpots` 参与 Goodput 判定，但不加入 `tpots` 统计列表（避免把大量 0 拉低平均 TPOT）。

### 4.4 预热防污染、合成数据集默认值与离线吞吐脚本的区别

**对应问题**：vLLM 如何避免预热请求污染 Prefix Cache？为什么不能拿 `throughput.py` 做在线容量规划？

- **预热默认关闭与 `cache_salt` 防污染**：`--num-warmups` 默认为 `0`（[`serve.py#L1856-L1863`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L1856-L1863)）。当开启 `--num-warmups > 0` 或 `--ready-check-timeout-sec > 0` 时，vLLM 专门写了 `_with_unique_cache_salt`（[`#L76-L85`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L76-L85)、[`#L934-L1011`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/serve.py#L934-L1011)），给每条预热请求塞入随机 `"cache_salt": f"warmup-{uuid.uuid4().hex}"`，防止拿 `input_requests[0]` 预热时顺手把第一条正式请求的前缀塞进了 Prefix Cache！（若服务端拒绝 `cache_salt` 返回 HTTP 400/422，才会回退并打印警告。）
- **合成数据集默认零方差**：查看 [`vllm/benchmarks/datasets/datasets.py#L555-L645`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/datasets/datasets.py#L555-L645)（归档见 [datasets_random_prefix.py.txt](evidence/upstream/vllm/datasets_random_prefix.py.txt)），`RandomDataset` 默认 `DEFAULT_PREFIX_LEN = 0`、`DEFAULT_RANGE_RATIO = 0.0`、`DEFAULT_INPUT_LEN = 1024`、`DEFAULT_OUTPUT_LEN = 128`——若不显式设置 `--random-range-ratio`（或换用真实长尾分布 / ShareGPT / 业务脱敏 trace），测出的是 $C_s^2 \approx 0$ 的理想化等长场景。
- **离线脚本 `throughput.py` 的定位**：[`vllm/benchmarks/throughput.py#L39-L190`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/benchmarks/throughput.py#L39-L190)（归档见 [throughput_offline_entry.py.txt](evidence/upstream/vllm/throughput_offline_entry.py.txt)）直接调用离线批处理接口 `llm.generate(prompts, sampling_params)`，甚至允许 `prequeue_requests=True` 在调度器启动前一次性灌满队列；它既没有到达时间表，也没有流式 TTFT／ITL，只适合**离线批量推理（如批量打标、数据合成）**吞吐验收，绝不能用于在线服务容量规划。

---

## 5. 工程上怎样选择与验证

### 5.1 四种压测模式怎么选？

| 压测模式 | 典型配置 | 适合回答的问题 | 绝不能用来做什么 |
| --- | --- | --- | --- |
| **离线批处理压测** | `vllm bench throughput` | 离线批量生成最大 `tok/s`、硬件算力／显存带宽上限 | 估算在线对话 QPS 或 TTFT／ITL 尾延迟 |
| **纯闭环固定并发** | `--request-rate inf --max-concurrency C` | 压测显存水位（KV Cache 上限）、寻找吞吐饱和平台、定位单机稳定性／OOM | 验收在线 P99 延迟或直接换算集群副本数 |
| **开环到达率扫描** | 有限 `--request-rate λ` + `--burstiness`（不设 `--max-concurrency` 或显式看含排队端到端延迟） | 标定单副本 **SLO Goodput 拐点**、评估突发抗压能力、验证 Chunked Prefill 收益 | 在未做预热、未裁收尾、固定等长或意外 100% 命中 Prefix Cache 下直接外推 |
| **真实 Trace 时间戳回放** | `--dataset-name timed_trace --self-timed` | 复现线上真实的昼夜波峰、多轮会话间隔与长短 Prompt 相关突发 | 缺乏真实前缀分布或忽视多租户隔离域时直接外推 APC 命中率 |

### 5.2 在线容量规划的标准六步闭环

把一次靠谱的在线服务压测落成可执行检查清单：

1. **对齐负载分布**：从线上日志抽样真实 Prompt／Output 长度分布（尤其是 P95／P99 长 Prompt 比例）和真实前缀共享率；合成压测务必开启长度变化并核对服务端 Prefix Cache 命中率指标（Prometheus `prefix_cache_hits`），严防“假 100% 命中”。
2. **显式预热与稳态窗口**：开启 `--num-warmups`（并留意是否支持 `cache_salt`），正式统计时裁掉冷启动和最后排空（cooldown）尾部，保证计时口径干净（GPU 端内部剖析同步注意 `02.03` 的异步计时与 `06.05` 的 Profiler 窗口对齐）。
3. **开环扫描找 Goodput 拐点**：在不加小并发封顶的前提下，按泊松（`burstiness = 1.0`）和业务实测突发度（如 `burstiness = 0.5` 或 `0.25`）从低到高扫描 $\lambda$，记录每个速率下的 `P95/P99 TTFT`、`P95/P99 TPOT`、`P99/max ITL` 及**双门禁达标率**。
4. **联合门禁而非单一均值**：同时校验请求级达标率（如 $\ge 90\%$ 或 $\ge 99\%$）与逐 token ITL 尖峰；若发现“TPOT 达标但 max ITL 爆表”，先调小 Chunked Prefill 预算（`04.05`）或评估 PD 分离（`04.08`），再重新标定 Goodput。
5. **留出可控余量计算副本数**：设单副本在目标突发度下通过全部 SLO 门禁的最大速率为 $\lambda_{\text{goodput}}$，峰值流量为 $\lambda_{\text{peak}}$，安全余量系数为 $h$（如 `0.20`–`0.30`，覆盖流量预测误差、节点抖动与滚动发布），再叠加上游容灾冗余（如 $N + 1$ 或多可用区冗余）：
   $$
   R_{\text{safe}} = \left\lceil \frac{\lambda_{\text{peak}}}{\lambda_{\text{goodput}} \cdot (1 - h)} \right\rceil + R_{\text{redundancy}}
   $$
6. **区分证据层级**：明确把「排队论理论估算」「本节 CPU 离散事件仿真」「单机 GPU 微基准」与「生产灰度真实流量」分层标注，绝不拿离线或仿真倍率直接签发线上扩容单。

---

## 6. 代码练习

两道练习均只需 Python 3.12 标准库，在普通 CPU 上不到 1 秒即可跑完。起始骨架位于 [code/exercises.py](code/exercises.py)，详细契约见 [code/README.md](code/README.md)。请先独立完成，再展开参考答案对照。

### 练习一：建立开环与闭环离散事件仿真器（复现协调遗漏与验证 Little's Law）

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `advance_with_stalls`、`simulate_open_loop`、`simulate_closed_loop` 和 `summarize_simulation`。
- **输入与约束**：
  - 给定 `ServerSpec(num_slots, prefill_ms, decode_step_ms, output_tokens)` 及一组有序、互不重叠的全局停顿窗口 `stalls`；
  - `simulate_open_loop` 接收 `OpenLoopWorkload`，按 `request_rate_rps` 与 `burstiness`（Gamma 分布，支持 `inf` 等间隔与可选总时长归一化 `normalize_duration`）生成独立到达时刻；若设置了 `max_concurrency`，模拟客户端信号量并同时保留真实端到端延迟与发包后延迟（`in_flight_*`）；
  - `simulate_closed_loop` 维护 `concurrency` 个闭环协程，等待上条请求完成并经过 `think_time_s` 后再发下条；
  - `summarize_simulation` 计算吞吐率、P50／P95／P99／max 延迟，并直接对时间轴积分计算时间平均在途数 $L_{\text{time-avg}}$，核验 Little's Law 相对误差；
  - 所有非法输入必须显式抛出 `ValueError`（不得仅靠 `assert`，需在 `python -O` 下同样生效）。
- **验收条件**：
  1. 在 4 槽位、`400 ms` 单请求服务遇每 `2.5 s` 一次 `200 ms` 停顿时，闭环 `C = 4` 的 P99 恰好为 `600 ms`，而开环泊松 $\lambda = 9\text{ req/s}$ 的 P99 超过 `2000 ms`；
  2. 全清空窗口下 Little's Law 相对误差 $< 10^{-11}$；
  3. 相同平均速率下，`burstiness = 0.25` 的 P99 显著大于 `burstiness = 1.0`，且大于 `burstiness = inf`。

<details>
<summary>详解与参考答案</summary>

完整实现见 [code/answers.py](code/answers.py)，单元测试见 [code/test_answers.py](code/test_answers.py)。

**核心思路**：
1. **带停顿推进（`advance_with_stalls`）**：遍历有序停顿窗口 `(stall_start, stall_end)`，若当前时刻 `t < stall_start` 且剩余有效工作量 `remaining <= stall_start - t` 则直接完成；否则扣减停顿前完成的工作量并把时钟跳至 `stall_end` 继续执行。逐 token 推进 Prefill 和每个 Decode 步时复用该函数，就能精确捕捉停顿发生在 Prefill（抬高 TTFT）还是 Decode（拉长单步 ITL）。
2. **闭环 vs 开环事件堆**：两者共享服务器槽位空闲时间最小堆 `slot_free`。闭环额外维护 `worker_ready` 最小堆，每次完成一条请求后才把 `(finish_s + think_time_s, worker_id)` 推回堆中；开环则先独立生成全部 `scheduled_arrival_s`，若有 `max_concurrency` 再用 `sem_free` 最小堆算出 `sent_s = max(scheduled_arrival_s, permit_ready_s)`，清晰剥离 `client_queue_ms = (sent_s - scheduled_arrival_s) * 1000`。
3. **Little's Law 精确扫描线积分**：对每条请求的在途区间 `[scheduled_arrival_s, finish_s]` 裁剪到窗口 `[w_start, w_end]`，生成 `(+1, -1)` 事件排序扫描累积面积 $\int N(t)\,dt$；在起止均为空系统的全窗口上，与 $\lambda \bar{W}$ 恒等到浮点机器精度（实测误差 `1.11e-16` 至 `3.77e-15`）。

**运行命令与实测结果**（Python 3.12.16，macOS arm64，日志归档见 [unittest.txt](evidence/runs/cpu/unittest.txt)、[unittest-O.txt](evidence/runs/cpu/unittest-O.txt) 与 [summary.txt](evidence/runs/cpu/summary.txt)）：

```bash
python3 -m unittest discover -s code -p "test_*.py" -v
python3 -O -m unittest discover -s code -p "test_*.py" -v
python3 code/run_answers.py --output-dir evidence/runs/cpu
```

**常见错误与边界**：
- 把 Gamma 分布的 `shape` 和 `scale` 写反，导致均值不再等于 $1/\lambda$ 或 `burstiness` 越大越突发；
- 对只生成 `1` 个 token（`output_tokens == 1`）的请求除以 `output_tokens - 1` 触发除零错误（正确做法：`itl_ms = ()`、`tpot_ms = 0.0`）；
- 用 `sent_s` 而不是 `scheduled_arrival_s` 统计开环排队区间，导致在开启 `max_concurrency` 时漏掉客户端排队并破坏端到端 Little's Law。

</details>

### 练习二：SLO Goodput 评估、隐藏 ITL 卡顿检测与最小副本数规划

- **目标**：在 [code/exercises.py](code/exercises.py) 中实现 `evaluate_goodput`、`simulate_continuous_batching_replica` 与 `plan_replica_capacity`。
- **输入与约束**：
  - `evaluate_goodput(records, slo, duration_s=None)`：输入请求 trace 列表与 `SLOConfig(max_ttft_ms, max_tpot_ms, max_itl_ms, max_e2el_ms, min_attainment_ratio)`，输出原始吞吐（`req/s` 与 `tok/s`）、请求级达标率与 Goodput、叠加 `max(itl_ms) <= max_itl_ms` 的严格 token 级达标率与 Goodput，并列出所有通过请求级 TPOT 门禁却违反 ITL 门禁的 `masked_by_tpot_request_ids`；
  - `simulate_continuous_batching_replica`：实现单副本逐轮连续批处理与 Chunked Prefill 调度（每轮优先服务运行中 Decode，剩余 `max_tokens_per_step` 预算分块推进 Prefill，支持 `prefix_cache_hit_ratio` 且命中 100% 时仍保留至少 1 个尾 token 计算），按完成顺序裁去 `warmup_requests` 与 `cooldown_requests` 后返回稳态 trace 与窗口时长；
  - `plan_replica_capacity`：扫描 `candidate_rates_rps`，对比原始最大吞吐与两套 SLO Goodput 算出的最小副本数 $R = \lceil \lambda_{\text{peak}} / (\lambda_{\text{cap}} \cdot (1 - h)) \rceil$；若所有速率均不满足 SLO，返回 `None` 而不是静默除零。
- **验收条件**：
  1. 对生成 `500` 个 token、常规 `20 ms` 步长但中途有一次 `2000 ms` 卡顿的请求，正确算得 `TPOT ≈ 23.97 ms` 并将其列入 `masked_by_tpot_request_ids`；
  2. 在连续批处理副本扫描中（峰值 `40 QPS`、余量 `20%`），原始饱和吞吐给出的副本数（`10`）严格小于请求级 Goodput（`12`）与粗分块严格 ITL Goodput（`25`）；
  3. 意外 `90%` Prefix Cache 命中在同一过载到达率下显著拉低 P99 TTFT 并虚高 SLO 达标率。

<details>
<summary>详解与参考答案</summary>

完整实现见 [code/answers.py](code/answers.py)，测试与实验输出见 [code/test_answers.py](code/test_answers.py)、[summary.txt](evidence/runs/cpu/summary.txt) 与 [results.json](evidence/runs/cpu/results.json)。

**核心思路**：
1. **双层 Goodput 门禁**：逐请求检查 `ttft_ms <= max_ttft_ms`、`tpot_ms <= max_tpot_ms`（`output_tokens == 1` 时 `tpot_ms = 0.0`，对齐 `vllm/benchmarks/serve.py#L678-L684`）以及可选 `e2el_ms <= max_e2el_ms` 得到请求级达标集合；再叠加 `rec.max_itl_ms <= slo.max_itl_ms` 得到严格 token 级达标集合，两者的差集即为被 TPOT 均值掩盖的卡顿请求。
2. **稳态窗口无偏计时**：在过载点（如 $\lambda = 6$–$8\text{ req/s}$）上，若仍按 `steady[0].arrival_s` 到 `max(finish_s)` 计分母，会把仍在消耗 GPU 的 warmup 排空时间误计入 steady 窗口，导致过载吞吐人为下滑。参考实现按完成顺序切片 `ordered_by_finish[warmup : N - cooldown]`，并以 `finish(ordered_by_finish[warmup - 1])` 作为稳态窗口起点，既保证低负载下等于真实到达率，也保证过载点稳定收敛到真实饱和吞吐平台（约 `5.02`–`5.25 req/s`）。
3. **硬件边界声明**：练习二使用确定性步长线性模型（`base_step_ms + per_decode_token_ms * d + per_prefill_token_ms * p`）进行 CPU 教学验证，不含真实 GPU kernel 启动抖动、KV Cache 显存耗尽抢占（preemption／recompute）与网络排队；实际生产集群的 $\lambda_{\text{goodput}}$ 必须在目标 GPU 与模型权重上运行开环压测实测获得。

</details>

---

## 7. 面试官继续追问

| 层次 | 追问 | 参考回答要点 |
| --- | --- | --- |
| **基础解释** | 同样把服务器打到 90% 利用率，为什么闭环固定并发测出的 P99 会比开环泊松到达低一个数量级？ | 闭环中请求数被并发度 $C$ 封顶（由 Little's Law $L \le C$），服务一旦出现短暂停顿，客户端等旧请求返回后才发新请求（被动降速），引发协调遗漏，积压无法跨周期叠加；而开环到达率 $\lambda$ 独立于服务状态，停顿期间队列持续累积，恢复耗时约 $\text{stall}/(1-\rho)$，叠加上泊松／突发簇拥后尾延迟呈非线性爆炸。 |
| **实现分析** | 我在 `vllm bench serve` 里已经传了 `--request-rate 8`，同时为了防止压测机端口耗尽加了 `--max-concurrency 16`，报告里的 P99 TTFT 和 Goodput 还准确吗？ | 一旦出现队列积压超过 16，多余请求会阻塞在客户端 `asyncio.Semaphore(16)` 外；而 vLLM 的 `output.start_time` 记在拿到信号量之后，所以默认打印的 `ttft`、`e2el` 与 `--goodput` **均不包含** `client_queue_time`。必须调大或移除 `--max-concurrency`，或显式在 `--percentile-metrics` 中开启 `client_queue_time,e2el_including_client_queue` 核查客户端是否已发生排队。 |
| **实现分析** | vLLM 报告的 `Request goodput (req/s)` 和 DistServe 论文里的 Goodput 有什么区别？为什么只看 `--goodput ttft:500 tpot:50` 还是可能漏掉线上卡顿？ | 第一，DistServe 定义的是“达标率 $\ge 90\%$ 时的最大可持续速率”，而 vLLM 算的是单次运行中 `good_completed / dur_s`，过载时即使大量请求超时仍会输出非零值，必须同时校验达标率；第二，vLLM 的 `--goodput` 仅支持 `ttft`/`tpot`/`e2el`，不支持 `itl`，长回答里单次 2 秒卡顿会被几百个正常 token 的 TPOT 均值稀释掉。 |
| **方案选择** | 真实线上对话是多轮的，既不是纯开环也不是纯闭环，压测时应该怎么建模？ | 多轮交互属于 Schroeder et al.（NSDI '06）定义的**半开环（Partly-Open）**负载：新会话按开环速率独立到达，单会话内部每轮带思考时间串行推进。工程上既可以用 `--self-timed` 回放脱敏的真实会话时间戳，也可以先用偏保守的开环 Gamma 流（按业务峰值波峰设置 `burstiness < 1`）标定单副本安全拐点，再用多轮回放核验真实 Prefix Cache 命中率与 KV 显存水位。 |
| **排障验证** | 上线后发现单副本压测时能扛 `5 req/s`，线上到了 `3.5 req/s` P99 TTFT 就开始暴涨，你会按什么顺序排查压测失真？ | 按四步核查：（1）对比线上与压测的 **Prompt／Output 长度分布**及长尾比例（排查固定长度 $C_s^2 = 0$ 失真）；（2）核对服务端 **Prefix Cache 命中率**（排查压测重复前缀或未加 `cache_salt` 预热污染）；（3）检查压测是否用了默认 `--request-rate inf` 或过小的 `--max-concurrency` 隐藏了排队；（4）比对线上真实**到达突发性**（秒级 QPS 方差）及服务端是否触发了 KV Cache 满载抢占／重算。 |

---

## 8. 适用范围与延伸

- **本节的简化与未验证边界**：
  - 练习一与练习二均为 **CPU 上的确定性离散事件仿真**，用于验证开环／闭环机理、Little's Law 恒等式、TPOT 与 ITL 差异及副本规划方法论，**不包含**真实 GPU 推理服务实测、CUDA Graph 抖动、显存耗尽触发的 KV Swap／Recompute 抢占、网络丢包或客户端重试风暴（retry storm）。
  - 真实线上服务往往存在客户端超时重试：一旦尾延迟突破超时阈值，重试流量会让开环到达率进一步自我放大（$\lambda_{\text{eff}} > \lambda$），引发比恒定 $\lambda$ 更剧烈的雪崩，容量规划中需配合网关限流（load shedding）与熔断机制共同防线。
- **常见误区速览**：
  - 把 vLLM 的 `burstiness = 0.25` 误解为“更平滑”（实际 $C_a^2 = 1 / \text{burstiness} = 4$，更突发）；
  - 用 `vllm bench throughput` 的离线高吞吐直接除单请求 token 数当在线 QPS 容量；
  - 只汇报均值或 P50、不汇报 P99 TTFT 与 P99／max ITL，或不记录压测前缀命中率与长度分布。
- **下一节延伸**：在本节练习二中，你已经看到哪怕把副本数从 `12` 翻倍到 `25`，只要 Prefill 与 Decode 仍共置在同一张 GPU 上，长 Prompt 就依然会干扰同批 Decode 的单步 ITL 尾延迟。能不能把计算密集的 Prefill 和访存受限的 Decode 彻底拆到不同 GPU 池上，各自优化 TTFT 与 ITL Goodput？这正是下一节 [04.08 Prefill／Decode 分离部署与 KV 传输](../08-prefill-decode-disaggregation/README.md) 要拆解的问题。

资料归档：[参考资料与证据](references.md)。审查与实验：[审查记录](review.md)。返回 [本章总览](../README.md) · [全书总目录](../../index.md)。
