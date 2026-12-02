# 审查记录

主题：机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？

文章状态：`published`。审查时间：`2026-12-02T17:12:00+08:00`（`Asia/Shanghai`）。

技术审查执行者与方式：
- 正文与源码证据：本节撰稿执行者自审（对照固定 commit NCCL 源码与官方硬件规格逐项复核，非独立第三人审查）。
- `code/` 目录 Python 工程与建模逻辑：独立 `python-reviewer` 审查代理审查（发现 0 CRITICAL、5 HIGH、5 MEDIUM、3 LOW），随后由撰稿执行者全部修复并完成全量复验。

教学审查执行者与方式：本节撰稿执行者自审（逐段核对问题链衔接、初学者误区澄清、图与表数值一致性及习题独立性，非独立第三人审查）。

---

## 第一轮：技术事实与证据

- [x] 主问题对应常见工程场景，核心结论有直接的一手证据。
- [x] 涉及引擎时已经实际核验官方源码（NCCL `origin/master` / tag `v2.32.7-1`），记录完整 commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28` 与检索时间。
- [x] 源码入口、状态和执行条件核对过，链接固定版本，17 份逐行摘录与 `LICENSE.txt` 归档于 `evidence/upstream/nccl/`。
- [x] 本主题属硬件架构规范与集合通信库实现，已按规范说明不以单一学术算法论文为主来源，并以官方硬件规格与 NCCL 源码相互核对。
- [x] 公式、单位、示例与图中数据能够复算，互相一致（十进制 `GB/s` 与二进制 `MiB` 显式区分）。
- [x] 两道代码练习有完整答案、对齐的起始模板与验收测试，并在正常与 `-O` 模式下全部运行通过。
- [x] 性能估算（硬件理论值、NCCL 链路常数、CPU 解析争用模型）与实机 GPU 基准严格分离，未虚构 GPU 实测值。
- [x] 参考资料、代码证据、图源和运行记录已经全部在本篇目录归档。

### 实际发现与修正

#### A. 初稿自审发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | 初版练习二双向 2-Ring 测试中，曾误以为双向 2-Ring 在全双工 PCIe 上能把 `TP=4` 有效 `busbw` 翻倍到 `2×48.0 = 96.0 GB/s`；核对物理链路流向后发现单向环已同时 100% 占满每卡 TX 与 RX，双向 2-Ring 的两股半量出向流仍汇合在同一张卡的唯一 `GPU→SW` TX 链路上（$V_{\text{hop}}/2 + V_{\text{hop}}/2 = V_{\text{hop}}$），有效 `busbw` 上限仍为 `48.0 GB/s`。 | 修正 `code/test_answers.py` 断言验证 `bi.effective_busbw_gbps == uni.effective_busbw_gbps` 且 `bottleneck_flows == 2`，并在正文第 2.1 节将其写成显式“常见误区澄清”。 | `unittest`（常规与 `-O` 模式）通过；正文推导与代码完全一致。 |
| HIGH | 初版 `evaluate_gdr_decision` 在同 PCIe 交换机存在两张等价 `PIX` 邻居 GPU（如 `SW2` 下的 `GPU4`、`GPU5`）时按字典序总是选第一张卡做 PXN 代理，导致 `GPU0→NIC4` 与 `GPU1→NIC5` 在 PXN 模式下争用同一条 `GPU4→SW2` 链路，与 NCCL `ncclTopoGetLocalGpu` 按轨道分散本地代理 GPU 的真实机制不符。 | 在 `code/answers.py` 的 PXN 代理平局裁决中加入 `peer_node.device_index == nic.device_index` 轨道亲和优先条件，使 `NIC4` 优先由 `GPU4`、`NIC5` 优先由 `GPU5` 代理。 | `test_rail_aligned_vs_misaligned_gpu_nic_affinity` 与 `results.json` 证实 HGX H100 错配开 PXN 时恢复满额 `384.0 GB/s` 且 0 UPI 流量。 |
| MEDIUM | 初版 `code/run_answers.py` 检查所有父目录是否为 symlink 时，在 macOS 上因系统路径 `/var -> /private/var` 误拒 `tempfile.TemporaryDirectory()` 合法输出目录；同时复用了 `dec`/`rep` 变量名触发 `mypy --strict` 报错，且有 24 行超过 88 字符。 | 改为拒绝 `--output-dir` 自身及目标 `results.json` 为符号链接，改用独立类型变量 `gdr_dec`/`nic_rep`，并统一折行与 `ruff format`。 | `ruff`、`mypy --strict` 与单元测试全部退出码 `0`。 |
| LOW | 正文第 4.2 节摘录 `src/graph/paths.cc:110` 注释时将上游原文拼写 `strickly` 自动改写成了 `strictly`，与归档逐字摘录不一致。 | 恢复逐字原文 `strickly`，保证正文摘录与固定 commit 原文件一字不差。 | 核对 `evidence/upstream/nccl/master-src-graph-paths.cc-L52-L148.txt` 完全一致。 |

#### B. 独立 `python-reviewer` 代码审查发现与修正（范围：`code/`）

| 严重程度 | 独立审查发现的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| HIGH | **NCCL PXN 优先级与 `pxnType` 上限缺陷**：`evaluate_gdr_decision` 先判直连 `direct <= gdr_level` 再查 PXN，导致 HGX H100 在 `gdr_level=PHB` 且 `pxn_enabled=True` 时对 `GPU0→NIC2` 错选直连 `PHB (8)` 而未选更优的 `PXN (7)`；且未按 NCCL `paths.cc:841-843` 将中继对端限制在 `<= min(gdr_level, PATH_PXB)`，存在将仅 `PHB` 可达 NIC 误标为 `PXN` 的风险。 | 提取 `_find_best_pxn_relay`，先于直连 `> PATH_PXN` 路径检查 PXN，并严格限制中继对端满足 `int(peer_to_nic.path_type) <= min(int(gdr_level), int(PathType.PXB))`。 | 新增 `test_gdr_pxn_priority_cap_and_matrix_render` 验证 HGX `gdr_level=PHB` 选 `PXN` via `GPU2`，纯 CPU 直连 `PHB` NIC 走直连 `PHB` 不误标 `PXN`。 |
| HIGH | **NVLink 回退 `SHM` 物理带宽错误**：`evaluate_p2p_decision` 在 `PATH_NVL`/`PATH_NVB` 触发 `SHM` 回退且未提供 `cpu_host_bridge_bw_gbps` 时，直接把 NVLink `370.8 GB/s` 乘以 `0.75`，违背 `SHM` 走 PCIe／Host Bridge 而非 NVLink 的物理事实。 | 提取 `_compute_shm_fallback_bw`：对 `NVL`/`NVB` 回退 `SHM` 时若 `cpu_host_bridge_bw_gbps is None` 显式抛出 `ValueError`，提供时仅按 `cpu_host_bridge_bw_gbps * shm_efficiency` 计算。 | 新增 `test_p2p_level_disable_acs_nvl_shm_and_fallback` 验证缺参抛 `ValueError`、传入 `48.0` 得 `36.0 GB/s`。 |
| HIGH | **`analyze_ring_allreduce_placement` 无条件查询本地 CPU**：对纯 P2P（无 CPU 节点）拓扑调用会无端报错，且在无 CPU 拓扑中会掩盖断连 GPU 对本应触发的 `NET` 不可达错误。 | 仅在 `acs_redirect` 或 `eff_type > effective_level` 需要 CPU 路径时按需查询并缓存 `_find_local_cpu(dst)`。 | 新增 `test_p2p_only_no_cpu_and_parallel_nvl_pci_shm` 验证无 CPU 的纯 NVLink 3 卡环正常计算、断连卡精准报 `has no P2P or SHM path`。 |
| HIGH | **`_best_link_between` 未在非 NVL 路径上排除平行 NVLink 边**：当节点间同时存在 `NVL` 与 `PCI` 边时，`SHM`/CPU 暂存流量可能错误计账到高速 `NVL` 边。 | 将参数改为 `allow_nvl: bool`，当 `allow_nvl=False` 时显式过滤 `lnk.link_type != LinkType.NVL`。 | 在 `test_p2p_only_no_cpu_and_parallel_nvl_pci_shm` 中构造平行 `NVL(300)+PCI(48)` 拓扑并禁 P2P，验证 `SHM` 仅计账 `PCI` 边且 `busbw = 36.0 GB/s`。 |
| HIGH | **函数过长与边流量计账重复**：`analyze_ring_allreduce_placement` 与 `analyze_gpu_nic_affinity` 重复实现物理边流数／有效字节／排空时间计账；`compute_best_paths`、`evaluate_p2p_decision`、`evaluate_gdr_decision` 与 `run_answers.py` 报告构造偏长。 | 抽出共享 `_EdgeTrafficAccumulator`、`_can_transit_node`、`_resolve_p2p_block_reason`、`_compute_shm_fallback_bw`、`_find_best_pxn_relay`、`_validate_tp_groups` 及 `run_answers.py` 四组采集 helper。 | 全部公共接口与 `exercises.py`/`code/README.md` 保持一致，`ruff`、`mypy --strict` 与 15 项测试全绿。 |
| MEDIUM | 起始模板 `exercises.py` 缺少 `EdgeTrafficStat`、`evaluate_gdr_decision`、`exclude_link_types` 与 dataclass `__post_init__` 校验；非 GDR GPU–NIC 暂存未按 `paths.cc:861-867` 显式经源 GPU 本地 CPU（`via_src_cpu=True`）且未在暂存前拦截 `PathType.DIS`；`P2PDecision.transport` 为裸 `str`；`zip(..., strict=False)` 改为对称切片；`run_answers.py` 可升级为崩溃原子独占写入。 | 完整对齐 `exercises.py`；为 `_route_via_cpu` 增加 `via_src_cpu` 并在 GPU–NIC 暂存前显式拒绝 `PathType.DIS`；引入 `TransportType(StrEnum)`；使用 `zip(node_seq[:-1], node_seq[1:], strict=True)`；`run_answers.py` 改用同目录临时文件 `fsync` + `os.link` + `finally unlink`。 | 15 项单元测试覆盖 `exercises.py` 存根、断连 NIC、不可变视图、崩溃原子写入与常规文件拒绝，全部通过。 |
| LOW | 非 NVL 边未拒绝 `nvlink_count > 0`；`render_nvidia_smi_topo_matrix` 未校验 `dst in paths_by_src[src]` 及单元格标签宽度；`TopologyGraph.nodes`/`adjacency` 返回可变内部引用；缺少等带宽跳数平局、NIC 禁中转、`acs_enabled + p2p_level=PHB` 与 CLI 常规文件拒绝测试。 | 补齐 `TopoLink.__post_init__` 校验、矩阵单元格校验与宽列适配、`MappingProxyType` 只读视图，并扩充 `test_answers.py` 至 15 组高覆盖测试。 | `ruff`、`mypy --strict`、`unittest`（常规与 `-O`）与新鲜 `results.json` 导出全部通过且核心数值与正文零漂移。 |

---

## 第二轮：教学逻辑与表达

- [x] 从基础术语与直觉开始，前置知识（`02.01`、`05.02`、`05.04`）均已发布且链接有效。
- [x] 小例子（`128 MiB` `TP=4` 连续 vs 交错、开 ACS、错配 NIC）、Mermaid 图解、带宽公式与 NCCL 源码始终服务于“机内物理层级与 P2P／RDMA 规则如何决定带宽与亲和放置”这一主问题。
- [x] 包含 1 幅完整双平面 Mermaid 拓扑图，与 `figures/intranode-topology.mmd` 一致，节点标签均加引号防语法错误，单位（`GB/s`、`MiB`）与正文完全统一。
- [x] 工程选择表格覆盖纯 PCIe 机、NVSwitch 机、PCIe ACS／IOMMU、`NCCL_P2P_LEVEL` 与 CPU NUMA 绑核的收益来源、代价与失效条件。
- [x] 两道练习均提供与参考答案严格对齐的独立起始模板 `code/exercises.py`，答案使用 `<details>` 折叠，含推导、常见错误、运行命令与硬件实测边界。
- [x] 面试追问覆盖基础解释、实现分析、方案选择与排障验证四个层次，要点紧扣源码与排障闭环。
- [x] 中文全角标点与中英文／数字空格规范检查无明显遗漏，正文无模板占位符。

### 实际发现与修正

| 严重程度 | 观察到的问题与证据 | 修改 | 复验结果 |
| --- | --- | --- | --- |
| MEDIUM | 初稿规划仅用单组 `TP=4` 对比连续与交错放置，单组跨路 UPI 仅 2 路并发（`48 vs 8.25 GB/s`，`5.82×`），尚未充分展示 8 卡生产节点跑满 `DP=2 × TP=4` 时 4 路并发打穿 UPI 导致的 `>10×` 级联塌方。 | 在正文第 1、3.3 节与练习二中同时呈现单组与生产常态的双并发 `TP=4` 对比（`48.0 vs 4.125 GB/s`，`11.64×`；对照 HGX H100 `370.8 GB/s` 达 `89.9×`），并在 `results.json` 同步归档。 | 数值与正文开篇场景、手算推导及练习二表格完全闭环。 |
| LOW | 检查全节所有内部链接，确认仅依赖本节与已发布前置节（`02.01`、`05.02`、`05.04`）及第 9 章导航约定的章总览／下一节路径，无多余死链。 | 保持与本节任务约定一致的顶部导航栏与底部链接。 | 全部本节内部文件、前置节与下一节路径核验存在。 |

---

## 运行与验证记录

| 验证对象 | 实际环境 | 实际命令 | 退出码与结果 | 原始记录位置 |
| --- | --- | --- | --- | --- |
| Ruff 静态规则检查 | `ruff 0.17.3`（macOS arm64） | `ruff check --no-cache code` | 退出码 `0`：`All checks passed!` | [evidence/runs/ruff.txt](evidence/runs/ruff.txt) |
| Ruff 代码格式检查 | `ruff 0.17.3` | `ruff format --no-cache --check code` | 退出码 `0`：`5 files already formatted` | [evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt) |
| Mypy 严格类型检查 | `mypy 2.4.1`（Python 3.12.16） | `mypy --cache-dir=/dev/null --strict code` | 退出码 `0`：`Success: no issues found in 4 source files` | [evidence/runs/mypy.txt](evidence/runs/mypy.txt) |
| 单元测试（常规模式） | Python `3.12.16`（stdlib only） | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`：`Ran 15 tests in 0.073s — OK` | [evidence/runs/unittest.txt](evidence/runs/unittest.txt) |
| 单元测试（`-O` 禁用 assert） | Python `3.12.16` | `PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s code -p "test_*.py" -v` | 退出码 `0`：`Ran 15 tests in 0.047s — OK` | [evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt) |
| 验证数据导出 CLI | Python `3.12.16` | `PYTHONDONTWRITEBYTECODE=1 python3 code/run_answers.py --output-dir evidence/runs/cpu` | 退出码 `0`：经同目录临时文件 `fsync` + `os.link` 崩溃原子写入 `results.json` | [evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json) |

---

## 发布结论

- **未解决的 CRITICAL／HIGH 问题**：0 项（初稿自审 2 项 HIGH 与独立 `python-reviewer` 5 项 HIGH、5 项 MEDIUM、3 项 LOW 均已修复，且经独立 `python-reviewer` `a050978d-d803-4e61-918c-6400c7aa9c3d` 二次复审正式 **APPROVE**：0 CRITICAL、0 HIGH、0 MEDIUM、2 项非阻塞 LOW）。
- **仍存在的限制与未执行验证**：本环境无多卡 NVIDIA GPU 与 InfiniBand／RoCE 物理硬件，因此未实机执行 `nvidia-smi topo -m`、`p2pBandwidthLatencyTest` 与 `nccl-tests`；正文与代码注释均明确区分“硬件标称理论值”“NCCL 内部有效带宽常数”与“CPU 解析争用模型估算”。
- **是否达到发布标准及依据**：达到发布标准。上游 NCCL 源码已固定 commit 并逐字归档、核心技术论断均有直接一手来源、两道练习经独立 `python-reviewer` 审查并全部修复，严格通过 `ruff`/`mypy --strict`/`unittest`（常规与 `-O` 共 15 项）并生成完整可复现 JSON 证据。
- **正文、资料、练习、答案与索引是否一致**：本节内部 `README.md`、`references.md`、`review.md`、`figures/`、`code/` 与 `evidence/` 全部一致并通过 `SHA256SUMS` 校验（仓库级章总览与总目录索引更新由主流程统一完成）。

## 勘误与更新

- `2026-12-02`：根据独立 `python-reviewer` 审查意见，修复 `evaluate_gdr_decision` 的 PXN 优先级与 `PATH_PXB` 上限、修复 `evaluate_p2p_decision` 的 NVL→SHM 带宽校验、按需缓存 `_find_local_cpu`、排除非 NVL 路径的平行 NVLink 边、抽离 `_EdgeTrafficAccumulator` 与只读视图、升级 `run_answers.py` 为崩溃原子写入、对齐 `exercises.py`，并将单元测试扩充至 15 项全部复验通过。
