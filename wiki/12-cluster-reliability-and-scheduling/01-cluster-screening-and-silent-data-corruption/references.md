# 参考资料与证据

主题：万卡集群投产前如何做节点筛选，静默计算错误（SDC）为何比硬件宕机更危险？检索与核验时间：本地上游源码缓存核验于 `2026-12-02T17:40:00+08:00`，论文、官方文档与 CPU 实验验证完成于 `2026-12-02T17:58:30+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 超大规模机群存在突破 Fail-Stop 假设的 Mercurial Cores（CEEs），通过出厂测试且运行于标称范围内，却在生产中静默返回错误计算结果（SDC） | Hochschild et al. (2021, Google) *Cores that don't count*, HotOS '21, DOI `10.1145/3458336.3465297` | [evidence/paper-notes.md](evidence/paper-notes.md) | 实证主体为大规模数据中心 CPU 机群；迁移至 GPU 集群时正文已明确标注共性与差异 |
| S2 | SDC 属于跨芯片代际的系统性现象；由于算术逻辑数据通路不受存储体 SECDED ECC 保护，错误在写入受 ECC 保护的内存前即已产生，随后会被赋予合法校验码静默传播 | Dixit et al. (2021, Meta) *Silent Data Corruptions at Scale*, `arXiv:2102.11245` | [evidence/paper-notes.md](evidence/paper-notes.md) | 同上，原始 18 个月机群扫描面向 CPU 机群，机理适用于非 ECC 保护的 GPU Tensor Core／FMA 通路 |
| S3 | Llama 3 405B 在 `16,384` 张 H100 80GB GPU 上 `54` 天预训练窗口内共发生 `466` 次中断，其中 `419` 次为非预期中断（约每 `3.09` 小时 1 次），约 `78%` 归因于硬件问题（含 `148` 次 Faulty GPU、`72` 次 HBM3、`19` 次 SRAM、`17` 次系统处理器及 `6` 次显式 SDC），借由健康检查与自动化运维维持 `> 90%` 有效训练时间 | Dubey / Grattafiori et al. (2024, Meta) *The Llama 3 Herd of Models*, `arXiv:2407.21783`, Section 3.3.4 & Table 5 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文 Table 5 对 `148` 次 Faulty GPU 印刷占比为 `30.1%`，按 `419` 复算为 `35.3%`；正文与笔记已如实注明该原始印刷差异 |
| S4 | ABFT 线性校验和不变式 $C e_N = A(B e_N)$、$e_M^\top C = (e_M^\top A) B$ 可将 GEMM 错误检测开销由 $O(MNK)$ 降至 $O(MN + MK + KN)$ 并支持单点行列交叉定位 | Huang & Abraham (1984) *Algorithm-Based Fault Tolerance for Matrix Operations*, *IEEE Trans. Computers*, C-33(6):518–528, DOI `10.1109/TC.1984.1676475` | [evidence/paper-notes.md](evidence/paper-notes.md) | 原论文面向精确／固定算术，低精度 BF16 须结合 Higham 误差界标定容差，且 1-ULP 尾数翻转落入舍入噪声底，已在练习一实证 |
| S5 | NVIDIA SECDED ECC、Dynamic Row Remapping、XID 错误码（`48`/`63`/`64`/`74`/`79`/`94`/`95`）与 DCGM Diagnostics Level 1—4（含 EUD 与 Level 4 Pulse Test）的分层诊断语义 | NVIDIA Official Docs: XID Errors Catalog (`docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html`), DCGM Diagnostics (`docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html`), Memory Error Management (`docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/index.html`) | [evidence/paper-notes.md](evidence/paper-notes.md) | 错误隔离（XID 94/95）与 Dynamic Row Remapping 适用于 Ampere（A100）及更新架构 |
| S6 | `NVIDIA/nccl` `v2.32.7-1` 内置 RAS 诊断模块通过 12 项分发表聚合多 rank 的 NVML 易失性 ECC、NVLink 激活态与速率一致性、PCIe/IOMMU/ATS 拓扑，以及基于 `rasDiagnosticsXidClassify` 的 XID 分级恢复指引（`63` 无需立即干预、`94` 重启应用、`64`/`95` 复位 GPU） | `NVIDIA/nccl` [`src/ras/diagnostics.cc` L62-L79](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics.cc#L62-L79)；[`src/ras/diagnostics_gpu.cc` L363-L720](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_gpu.cc#L363-L720)；[`src/ras/diagnostics_xid.cc` L628-L720](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_xid.cc#L628-L720)；[`src/ras/diagnostics_pci.cc` L43-L120](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_pci.cc#L43-L120) | [diagnostics.cc-dispatch-table.txt](evidence/upstream/nccl/diagnostics.cc-dispatch-table.txt)、[diagnostics_gpu.cc-ecc-check.txt](evidence/upstream/nccl/diagnostics_gpu.cc-ecc-check.txt)、[diagnostics_gpu.cc-nvlink-check.txt](evidence/upstream/nccl/diagnostics_gpu.cc-nvlink-check.txt)、[diagnostics_xid.cc-classify-and-scan.txt](evidence/upstream/nccl/diagnostics_xid.cc-classify-and-scan.txt)、[diagnostics_pci.cc-iommu-ats-rdma.txt](evidence/upstream/nccl/diagnostics_pci.cc-iommu-ats-rdma.txt) | 固定验证于发布版 `v2.32.7-1`（SHA `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`） |
| S7 | PyTorch `GradScaler` 与 `clip_grad_norm_` 仅拦截 `NaN`／`Inf` 非有限值（且 `clip_grad_norm_` 默认 `error_if_nonfinite=False`），无法捕获有限值指数翻转或微小尾数漂移引发的 SDC | `pytorch/pytorch` [`torch/amp/grad_scaler.py` L251-L390](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/amp/grad_scaler.py#L251-L390)；[`torch/nn/utils/clip_grad.py` L49-L128](https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/nn/utils/clip_grad.py#L49-L128) | [grad_scaler.py-nonfinite-unscale-step.txt](evidence/upstream/pytorch/grad_scaler.py-nonfinite-unscale-step.txt)、[clip_grad.py-total-norm-nonfinite.txt](evidence/upstream/pytorch/clip_grad.py-total-norm-nonfinite.txt) | 核验固定 commit `66485cb7817fe710036e9d4be40ec567e62c3acb`（`origin/main` `2.17.0a0`） |
| S8 | BF16 单比特翻转爆炸半径、4×4 与 64×64 FP64 校验和 ABFT／定位与 1-ULP 噪声底边界、宽矩形高相消 FP32 零误报、8 卡 × 16 轮确定性多数表决捕获 1-ULP 与 1-in-7 间歇故障，以及万卡污染概率／四阶段漏斗 ROI／六例节点分诊，均已在本机 CPU 复现验证 | 本节参考实现、15 项单元测试与 CPU 运行输出 | [code/answers.py](code/answers.py)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)、[evidence/runs/unittest.txt](evidence/runs/unittest.txt) | 练习一为 PyTorch CPU 比特级实测；练习二为第一性原理概率与经济学模型，非生产机房实测账单 |

## 源码记录

### 1. `NVIDIA/nccl`

- **官方仓库与远端 URL**：`NVIDIA/nccl`（`https://github.com/NVIDIA/nccl.git`）
- **核验时间及 UTC offset**：`2026-12-02T17:40:00+08:00`（`Asia/Shanghai`，本地只读缓存 `.cache/upstream/nccl`）
- **核验命令与结果记录**：`git -C .cache/upstream/nccl log -1 --format="%H %cI %s" 351f33fd087e0c4d0cfb99f1c61dc13da7996c28` 返回 `351f33fd087e0c4d0cfb99f1c61dc13da7996c28 2026-11-23T16:38:49-08:00 Merge v2.32.7-1 release into master`，`git describe --tags --always` 为 `v2.32.7-1`。
- **核验分支与完整 commit SHA**：`origin/master` / `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
- **稳定版本／tag 关系**：该 commit 即官方发布 tag `v2.32.7-1` 合并至 `master` 的发布快照。
- **固定 commit 源码永久链接**：
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics.cc#L60-L145>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_gpu.cc#L363-L720>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_xid.cc#L628-L720>
  - <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_pci.cc#L43-L120>
- **本地归档与许可证**：[SOURCE_METADATA.json](evidence/upstream/nccl/SOURCE_METADATA.json)、[LICENSE.txt](evidence/upstream/nccl/LICENSE.txt)（Apache-2.0，部分文件保留原 BSD 许可）及 5 份源码节选。

### 2. `pytorch/pytorch`

- **官方仓库与远端 URL**：`pytorch/pytorch`（`https://github.com/pytorch/pytorch.git`）
- **核验时间及 UTC offset**：`2026-12-02T17:40:00+08:00`（`Asia/Shanghai`，本地只读缓存 `.cache/upstream/pytorch`）
- **核验命令与结果记录**：`git -C .cache/upstream/pytorch log -1 --format="%H %cI %s" 66485cb7817fe710036e9d4be40ec567e62c3acb` 返回 `66485cb7817fe710036e9d4be40ec567e62c3acb 2026-12-02T07:14:56Z [cmake] Compile the NCCL EP sub-build through the compiler launcher (#207248)`，`version.txt` 为 `2.17.0a0`。
- **核验分支与完整 commit SHA**：`origin/main` / `66485cb7817fe710036e9d4be40ec567e62c3acb`
- **稳定版本／tag 关系**：开发主干快照（`2.17.0a0`）；所引用的 `GradScaler` 非有限检查与 `clip_grad_norm_` `error_if_nonfinite` 逻辑为长期稳定接口，与本地运行环境 PyTorch `2.15.0` 行为一致。
- **固定 commit 源码永久链接**：
  - <https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/amp/grad_scaler.py#L250-L395>
  - <https://github.com/pytorch/pytorch/blob/66485cb7817fe710036e9d4be40ec567e62c3acb/torch/nn/utils/clip_grad.py#L44-L132>
- **本地归档与许可证**：[SOURCE_METADATA.json](evidence/upstream/pytorch/SOURCE_METADATA.json)、[LICENSE.txt](evidence/upstream/pytorch/LICENSE.txt)（BSD-3-Clause）及 2 份源码节选。

## 论文记录与阅读笔记

1. **Hochschild et al. (2021)** — *Cores that don't count*，HotOS '21，DOI `10.1145/3458336.3465297`（访问日期 `2026-12-02`）；本地笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
2. **Dixit et al. (2021)** — *Silent Data Corruptions at Scale*，`arXiv:2102.11245`（2021 年 2 月 22 日，访问日期 `2026-12-02`）；本地笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
3. **Dubey / Grattafiori et al. (2024)** — *The Llama 3 Herd of Models*，`arXiv:2407.21783`（Section 3.3.4 & Table 5，访问日期 `2026-12-02`）；本地笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。
4. **Huang & Abraham (1984)** — *Algorithm-Based Fault Tolerance for Matrix Operations*，*IEEE Trans. Computers* C-33(6):518–528，DOI `10.1109/TC.1984.1676475`（访问日期 `2026-12-02`）；本地笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)。

## 官方文档与其他资料

- **NVIDIA XID Errors Catalog**：<https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html>（访问日期 `2026-12-02`，支撑 XID `48`/`63`/`64`/`74`/`79`/`94`/`95` 语义与处置动作）。
- **NVIDIA DCGM User Guide — Diagnostics**：<https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html>（访问日期 `2026-12-02`，支撑 `dcgmi diag -r <1|2|3|4>`、EUD 与 Level 4 Pulse Test 说明）。
- **NVIDIA GPU Memory Error Management**：<https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/index.html>（访问日期 `2026-12-02`，支撑 SECDED、Error Containment 与 Dynamic Row Remapping 机制）。

## 可复现证据

- **图表源码**：[figures/cluster-screening-and-sdc-funnel.mmd](figures/cluster-screening-and-sdc-funnel.mmd)
- **练习、答案、测试与导出脚本**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)、[code/README.md](code/README.md)
- **运行输出与检查日志**：
  - CPU 实验结构化输出：[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
  - 单元测试日志（标准与 `-O` 模式）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - 静态检查、安全规则、复杂度与重构检查、格式检查、严格类型检查与 CLI 日志：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)、[evidence/runs/ruff-complexity.txt](evidence/runs/ruff-complexity.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)、[evidence/runs/cli.txt](evidence/runs/cli.txt)
- **完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)
