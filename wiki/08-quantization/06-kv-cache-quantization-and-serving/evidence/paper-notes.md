# 论文阅读笔记（08.06 KV Cache 量化）

访问与整理日期：`2026-12-02`（`Asia/Shanghai`）。以下笔记仅记录本节实际核对的论文核心观察、公式、结构差异及与 vLLM 实现的对应关系，不复制论文全文，也不宣称在本地 CPU 环境中复现原论文的大模型 GPU 实验结果。

---

## 1. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache

- **作者**：Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu
- **发表与版本**：ICML 2024；arXiv 首次提交 `2024-02-05`（`arXiv:2402.02750`），访问入口 `https://arxiv.org/abs/2402.02750`
- **本节核对范围**：Abstract、Section 3（KV Cache 元素分布与非对称量化策略）、Section 3.3 / Algorithm 1（group size $G$ 与 residual length $R$）、Section 4（硬件友好实现与实验口径边界）

### 核心机制与公式

1. **Key 与 Value 分布不对称（Section 3）**
   - **Key Cache（通道级异常值）**：不同 token 在少数固定 hidden/channel 维度上持续出现大幅值离群值（persistent channel-wise outliers）。若沿 token 维度（即对单个 token 的整条向量）共享一个量化范围，这几个极大通道会把其余正常通道全部压缩到极少格点，导致显著点积失真；因此 Key 更适合 **per-channel** 量化（沿 token 轴对同一通道的多个元素分组共享量化参数）。
   - **Value Cache（token 级动态范围）**：Value 没有明显的固定离群通道，幅值波动更多体现在不同 token 之间；因此 Value 适合 **per-token** 量化（沿通道轴对单个 token 内的元素分组量化）。

2. **非对称 min-max 量化公式（Section 3.3）**
   对某一组元素 $X$（位宽 $b$，例如 $b=2$ 或教学对照中的 $b=4$），定义零点基准 $z_X = \min(X)$ 与步长：
   $$\Delta_X = \frac{\max(X) - \min(X)}{2^b - 1}$$
   量化与反量化分别为：
   $$Q(x) = \mathrm{clip}\!\left(\left\lfloor \frac{x - z_X}{\Delta_X} \right\rceil,\; 0,\; 2^b - 1\right), \qquad \hat{x} = Q(x)\cdot \Delta_X + z_X$$

3. **Group Size $G$ 与 Streaming Residual Length $R$（Section 3.3 / Algorithm 1）**
   - Decode 阶段每步只新生成一个 token。对 **per-channel** 量化的 Key 而言，单个新 token 在每个通道上只有 1 个标量，无法独立形成沿 token 轴分组（每组 $G$ 个 token）的统计量；如果每来一个 token 就重算整条序列的通道 min/max 并重打包历史块，会引入巨大重写开销并破坏只追加（append-only）分页块假设。
   - KIVI 因此在尾部维护一段高精度（FP16/BF16）流式残差缓冲区（residual buffer），容量为 $R$ 个最近 token（$R$ 通常取 $G$ 的整数倍）。每当残差区攒满 $R$（或达到可冲刷的完整 $G$-token 组）时，才批量把较旧的完整组按 per-channel 量化冲刷进低比特区，保留最新部分为高精度；Value 同样可保留尾部残差窗口以保护近邻注意力精度。

### 与 vLLM 主流生产实现的差异

| 维度 | KIVI（论文 2-bit 路线） | vLLM 当前主流 FP8 路线（`16463f0f...`） |
| --- | --- | --- |
| 目标位宽 | 极低位宽（2-bit / 4-bit 整型非对称） | 8-bit 浮点（`fp8_e4m3` / `fp8_e5m2`），及可选 `int8_per_token_head` / `int4_per_token_head` / `nvfp4` |
| Key 量化轴 | per-channel（沿 token 轴分组 $G$，跨 token 共享通道参数） | 静态 per-tensor / per-head（`kv_cache.py` + `cache_kernels.cu`），或动态 per-(token, head)（`triton_reshape_and_cache_flash.py`） |
| 流式写入方式 | 需要 FP16 残差区 $R$ 攒满整组再冲刷 | 逐 token 写入分页块（`slot_mapping`），天然 append-only，不改变分页块表结构 |
| Prefix Caching 兼容性 | 跨 token 的通道统计量会耦合相邻 token 块，增加跨请求前缀复用复杂度 | 静态 scale 下各分页块完全独立；动态 per-token-head scale 随 token 存入块内对应位置，同样保持块独立性 |

---

## 2. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization

- **作者**：Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami（UC Berkeley / ICSI / LBNL）
- **发表与版本**：NeurIPS 2024；arXiv 首次提交 `2024-01-31`（`arXiv:2401.18079`），访问入口 `https://arxiv.org/abs/2401.18079`
- **本节核对范围**：Abstract、Section 3.1（Per-Channel Key Quantization）、Section 3.2（Pre-RoPE Key Quantization）、Section 3.3（Non-Uniform `nuqX`）、Section 3.4（Per-Vector Dense-and-Sparse）、Section 3.5（Attention Sink-Aware Quantization）

### 核心机制与直觉

1. **为什么 Pre-RoPE Key 量化比 Post-RoPE 更容易（Section 3.1 & 3.2）**
   - 在旋转位置编码（RoPE）中，位置 $m$ 的 Key 向量对相邻二维通道对 $(k_{2i}, k_{2i+1})$ 施加旋转：
     $$\begin{bmatrix} k'_{2i}(m) \\ k'_{2i+1}(m) \end{bmatrix} = \begin{bmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{bmatrix} \begin{bmatrix} k_{2i} \\ k_{2i+1} \end{bmatrix}$$
   - 若 Pre-RoPE 阶段离群能量集中在通道 $2i$（例如 $|k_{2i}| \gg |k_{2i+1}|$），施加 RoPE 后，不同位置 $m$ 会以 $\cos(m\theta_i)$、$\sin(m\theta_i)$ 将大幅值通道与小幅值通道来回混合，导致 **Post-RoPE 的单个通道在不同位置之间幅值剧烈振荡**，并把离群值污染扩散到配对通道，削弱 per-channel 量化的分布一致性。
   - KVQuant 提出在 **RoPE 之前** 量化并缓存 Key，从而保持通道分布高度稳定；但代价是 Attention 读取 Key 时必须 **在线（on-the-fly）补做 RoPE 旋转**，需要专门融合算子。

2. **非均匀量化与逐向量稠密-稀疏分离（Section 3.3 & 3.4）**
   - **nuqX**：利用校准集的 Fisher／灵敏度加权，为每层离线构造贴合激活分布的非均匀查表码本（如 3-bit / 4-bit）。
   - **Dense-and-Sparse**：即使在 per-channel Key 或 per-token Value 之后，仍存在少量跨位置／跨维度的极端尖刺；将其单独剥离为稀疏格式保存，可大幅收窄主体稠密张量的量化范围。

3. **Attention Sink 敏感性（Section 3.5）**
   - 自回归大模型常把极高的 softmax 注意力权重持续分配给序列开头的极少数 token（即 Attention Sink 现象）。
   - 因为 softmax 具有全局归一化分母 $\sum_j \exp(q\cdot k_j / \sqrt{d})$，一旦开头 sink token 的 Key 或 Value 因量化产生较大偏移，不仅影响该位置本身，还会系统性扭曲后续所有 token 的注意力分布与输出加权和。
   - KVQuant 通过保留极少数开头 sink token（如首 token）的高精度表示，以极小显存代价显著稳定长上下文精度。

### 对工程上线与验收的启示

1. **为什么常规短文本 Perplexity（PPL）会漏检 KV 量化退化**：短序列下位置旋转跨度小、注意力权重集中于近邻 token，即使 `k_scale = 1.0` 截断或 sink 轻度漂移，WikiText-2 PPL 也可能只上升 `0.05 ~ 0.1`；但进入 32K–128K 长上下文 Needle-in-a-Haystack（NIAH）检索、多跳推理或代码长依赖任务时，微小 Key 点积误差会被长序列 softmax 竞争放大，导致精确召回率骤降。
2. **主流生产引擎的工程取舍**：由于 Pre-RoPE 缓存与 Dense-and-Sparse 存储都会打破标准 FlashAttention / PagedAttention 的致密分页块布局，生产服务（如 vLLM）首选 **FP8 E4M3 + 校准静态 scale（或 per-token-head 动态 scale）** 作为“精度几乎无损、块表零改动、2× 显存与带宽收益”的默认甜点；仅当显存成为绝对硬瓶颈且具备专门算子与长上下文回归门禁时，才引入 4-bit 甚至更低位宽 KV 量化。
