# 09.02 节代码练习说明

本目录包含第 `09.02` 节《跨机通信为什么需要 RDMA（RoCE／IB），QP、MR 与 GPUDirect RDMA 怎样省去内核和 CPU 拷贝？》的两道 CPU 可运行代码练习与完整参考实现，仅依赖 Python 标准库。

## 文件清单

- [exercises.py](exercises.py)：练习一起始骨架（`VerbsFabricSimulator` 全部公开方法签名、`MemoryRegionHandle`、`VerbsError`）与练习二起始骨架（`HardwareProfile`、`compute_wire_framing`、`evaluate_data_path`、`analyze_multi_qp_tradeoff`），不含参考答案。
- [answers.py](answers.py)：两道练习的完整严格类型参考实现。
- [test_answers.py](test_answers.py)：覆盖状态机、24 位 PSN 与对端对称性、PD／MR 隔离与标志约束、缓存命中与引用计数、单双边语义、错误态、RoCEv2／IB 精确帧开销、三路径账本、非整除多 QP 切片权衡、有限数值校验以及原子输出安全性的 13 项单元测试。
- [run_answers.py](run_answers.py)：运行全套确定性仿真与解析扫描，先在内存中完成 JSON 序列化，再经同目录临时文件＋`os.link` 原子发布至指定目录的 `results.json`（拒绝 `..` 路径穿越、覆盖已有文件与符号链接目标）。
- [.ruff.toml](.ruff.toml)：本节代码使用的 Ruff 静态检查规则。

## 单位命名约定（防 8 倍位／字节混淆）

- `HardwareProfile` 中凡带 `_gbps` 后缀的字段（如 `link_gbps`、`tcp_stack_gbps_per_core`）严格表示十进制 **Gb/s（Gigabits/s）**；
- 凡带 `_gbytes_per_s` 后缀的字段（如 `pcie_effective_gbytes_per_s`、`host_dram_copy_gbytes_per_s_per_core`）严格表示十进制 **GB/s（Gigabytes/s）**；
- 凡带 `_us` 后缀的字段严格表示 **微秒（us）**。

## 运行与验收命令

在当前小节目录（`wiki/09-networking-and-rdma/02-rdma-verbs-qp-mr-gpudirect/`）下执行：

```bash
# 1. 运行单元测试（普通模式与 -O 优化模式）
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover -s code -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -O -m unittest discover -s code -p "test_*.py" -v

# 2. 静态检查与严格类型检查（不留缓存目录）
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --no-cache --check code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check --no-cache code
/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --cache-dir=/dev/null code

# 3. 复现全套数值结果（输出到新建目录，不覆盖已有结果）
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 code/run_answers.py --output-dir /tmp/sec0902-run
```

> 说明：练习一在 CPU 上忠实验证 RDMA Verbs 状态机、键权限与内存字节语义；练习二输出的是参数透明的解析模型估算，不等价于真实 RNIC／GPU 集群实测吞吐。
