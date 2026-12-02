# `09.01` 代码练习与验证说明

本目录包含第 `09.01` 节《机内互联拓扑：PCIe、NVLink、NVSwitch 与 GPUDirect P2P 如何决定同机带宽与亲和放置？》的两道纯 Python 标准库代码练习、完整参考实现、单元测试与可复现数据导出脚本。

## 文件清单

- [exercises.py](exercises.py)：两道练习的起始接口与类型定义，供读者在不看答案的情况下自行实现。
- [answers.py](answers.py)：两道练习的完整严格类型实现：
  - 练习一：机内拓扑路径搜索与 NCCL 路径等级分类器（`LOC`/`NVL`/`NVB`/`PIX`/`PXB`/`PHB`/`SYS`/`DIS`）、`NCCL_P2P_LEVEL`/`NCCL_P2P_DISABLE`/PCIe ACS/SHM 回退判定、`NCCL_NET_GDR_LEVEL`/PXN 判定以及 `nvidia-smi topo -m` 矩阵渲染。
  - 练习二：拓扑感知的 `TP=4` Ring AllReduce 物理链路争用与跨 UPI 带宽瓶颈分析器，以及 8 卡同机 GPU–NIC 轨道对齐（rail-aligned）vs 跨 Socket 错配的并发出向带宽分析器。
- [test_answers.py](test_answers.py)：覆盖路径等级、平局规则、ACS／IOMMU／SHM 回退、GDR／PXN、双路 PCIe vs HGX H100 NVSwitch 争用建模及 CLI 原子写入安全检查的单元测试。
- [run_answers.py](run_answers.py)：在内存中完成计算与 JSON 序列化后，通过同目录临时文件 `fsync` + `os.link` 硬链接（并清理临时文件）以崩溃原子且独占的方式写入 `results.json`（拒绝符号链接、常规文件与覆盖既有输出）。
- [.ruff.toml](.ruff.toml)：本目录代码风格与静态检查配置。

## 本地运行与验收命令

在仓库根目录或本目录的 Python 3.12+ 环境下（无需第三方包）：

```bash
# 1. 代码风格与格式检查
ruff check code
ruff format --check code

# 2. 严格静态类型检查
mypy --strict code

# 3. 常规模式与 -O（禁用 assert）模式单元测试
python3 -m unittest discover -s code -p "test_*.py" -v
python3 -O -m unittest discover -s code -p "test_*.py" -v

# 4. 导出新鲜验证结果到全新目录
python3 code/run_answers.py --output-dir /tmp/sec0901-verify
```

## 证据口径说明

- 链路单向有效带宽常数直接对照 NCCL `v2.32.7-1`（commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）`src/graph/topo.h` 与 `src/graph/topo.cc`（PCIe Gen5 x16 = `48.0 GB/s`，Intel SRP UPI = `22.0 GB/s`，H100 SXM5 18×NVLink = `370.8 GB/s`）。
- SHM／宿主机内存二次拷贝效率系数（默认 `0.75`）为显式教学建模参数，非特定机型实测值；GPU 硬件实测需在真实多卡节点使用 `p2pBandwidthLatencyTest` 与 `nccl-tests` 验证。
