# 第 11.03 节代码练习与参考答案

本目录包含第 11.03 节《软件流水线、多级双缓冲（`num_stages`）、TMA 异步拷贝与 Warp 分工（Warp Specialization）怎样隐藏访存延迟？》的两道纯 CPU（仅依赖 Python 标准库）练习及完整参考实现：

- [exercises.py](exercises.py)：起始代码骨架与共享数据模型（`PipelineConfig`、`GpuArchitectureSpec`、`WarpSpecResourceConfig`、`PipelineWorkloadSpec`、`PipelineSearchSpace` 及强类型 `TypedDict` 报告结构），由 `answers.py` 直接导入并重导出，确保 100% 类型与签名一致。
- [answers.py](answers.py)：完整参考答案。
  - **练习一**：`simulate_software_pipeline`、`compare_pipeline_strategies` —— 周期级多级软件流水线与 `mbarrier` 环形缓冲（奇偶相位翻转、prologue／steady／epilogue、Persistent Kernel 跨 tile 重叠）模拟器。
  - **练习二**：`check_warp_spec_resources`、`recommend_pipeline_config(workload, arch, search_space)` —— 共享内存容量（含每 CTA `1 KB` CUDA 系统保留）、单 CTA `32` warp 上限、Hopper `setmaxnreg` 寄存器重分配（8 寄存器对齐、单线程 255 上限、warpgroup 4-warp 对齐）、多 CTA 占用率检查与 Hopper H100 vs Ampere A100 Pareto 最优配置求解器。
- [run_answers.py](run_answers.py)：基于 `dir_fd` + `O_NOFOLLOW` + 兄弟临时文件 `os.link`/`os.unlink` + `os.fsync(dir_fd)` 无覆盖原子导出 CPU 实验结果 JSON 的命令行入口。
- [test_answers.py](test_answers.py)：包含 22 项用例的 `unittest` 测试套件，覆盖数值边界、奇偶相位、共享内存墙、每 CTA 1 KB 保留、单 CTA 32 warp 上限、寄存器重分配、Pareto 非支配与完备性不变量、异常输入及 `dir_fd` 符号链接／遍历防护。

## 运行命令

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 -m unittest discover \
  -s wiki/11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/code \
  -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/11-kernel-engineering-and-triton/03-software-pipelining-tma-warp-specialization/code/run_answers.py \
  --output-dir /tmp/sec11_03_cpu_demo
```
