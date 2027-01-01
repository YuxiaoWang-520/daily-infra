# 参考资料与证据

主题：训练-推理统一可观测平台与全链路 SLO 归因。检索时间：`2027-01-01T11:02:00+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | NCCL Inspector 支持按 communicator/GPU 聚合导出 Prometheus 与 OTLP HTTP/JSON 指标，其已完成集合通信环形缓冲默认容量 `1024`，定时 dump 线程默认 `-1`（仅析构时转储），Prometheus 模式强制最小 `30 s` 间隔，溢出覆盖时通过 `nccl_collectives_dropped_total` 暴露丢弃计数 | NVIDIA NCCL `v2.32.7-1` (`351f33fd`) `plugins/profiler/inspector/inspector.cc` L43–L74、`inspector_otel.cc` L361–L404 & L546–L586、`README.md` | [`evidence/upstream/nccl/`](evidence/upstream/nccl/SOURCE_METADATA.json) | 适用 NCCL profiler v7 插件接口；OTLP 仅支持 `http://` |
| S2 | NCCL Inspector 存在三级计时来源优先级（`kernel_gpu` > `kernel_cpu` > `collective_cpu`），默认 `NCCL_INSPECTOR_REQUIRE_KERNEL_TIMING=1` 丢弃无 GPU 核计时的事件 | NCCL `351f33fd` `plugins/profiler/inspector/inspector.h` L105–L109、`inspector.cc` L1709–L1755 | [`inspector.cc-L1709-L1755.txt`](evidence/upstream/nccl/inspector.cc-L1709-L1755.txt) | CPU 回退计时受主机调度抖动影响，不可与 GPU 核时混比 |
| S3 | NCCL RAS 通过 `CLOCK_MONOTONIC` / `CLOCK_REALTIME` 半开区间 `[start, end)` 增量扫描 XID/SXid 避免跨窗重复上报，并用独立 `sideStream` 周期性拷出设备端进度计数（默认 `1000 ms` 轮询、`5000 ms` 陈旧告警） | NCCL `351f33fd` `src/ras/diagnostics_xid.cc` L131–L160、`src/ras/progress_monitor.cc` L25–L30 | [`diagnostics_xid.cc-L131-L160.txt`](evidence/upstream/nccl/diagnostics_xid.cc-L131-L160.txt) | 进度计数器镜像异常反映宿主/设备停滞，本身不区分计算或网络原因 |
| S4 | PyTorch Flight Recorder (`version_val = "2.10"`) 以环形缓冲（默认 `TORCH_FR_BUFFER_SIZE=2000`）保存每个通信操作的 `(pg_id, collective_seq_id, p2p_seq_id)` 与 `scheduled`/`started`/`completed` 三态 | PyTorch `main` (`fd5a8b5c`) `torch/csrc/distributed/c10d/FlightRecorder.hpp` L16–L150 | [`FlightRecorder.hpp-L16-L150.txt`](evidence/upstream/pytorch/FlightRecorder.hpp-L16-L150.txt) | 覆盖 PyTorch c10d 视角入队与事件完成状态，不含 NCCL 内部 QP/Channel 进度 |
| S5 | TorchFT 通过 `TORCHFT_USE_OTEL` 与 `TORCHFT_OTEL_RESOURCE_ATTRIBUTES_JSON` 把 Quorum/Checkpoint 故障日志经 `TeeLogExporter` + `BatchLogRecordProcessor` 接入 OTLP | TorchFT `main` (`85fbd2f1`) `torchft/otel.py` L75–L150 | [`otel.py-L75-L150.txt`](evidence/upstream/torchft/otel.py-L75-L150.txt) | 需安装兼容 `opentelemetry-sdk` 与 `LoggingHandler` |
| S6 | vLLM 借助 `TRACE_HEADERS` (`traceparent`, `tracestate`) 透传分布式链路上下文，`SpanAttributes` 拆解队列/调度/Prefill/Decode 分段耗时，并通过 `PrometheusStatLogger` 与 `KVEvents` (`BlockStored`/`BlockRemoved`) 暴露调度与缓存状态 | vLLM `main` (`3a5cc38a`) `vllm/tracing/utils.py` L16–L60、`vllm/v1/metrics/loggers.py` L1180–L1285、`vllm/distributed/kv_events.py` L37–L148 | [`evidence/upstream/vllm/`](evidence/upstream/vllm/SOURCE_METADATA.json) | 详细 Span 采集（`collect_detailed_traces`）存在热路径性能代价，需按需开启 |
| S7 | SGLang 在 `SGLANG_TRACE_ASYNC=1` 下把 OTel Span 构建通过 ZMQ PUSH/PULL 卸载到独立进程（预生成 64-bit Span ID 并跨进程传递 `last_span_context`）；`SchedulerStageMetricsRecorder` 按端点采样标注 `full/partial/none`，明确提示其不度量精确重叠秒数 | SGLang `main` (`357bac8c`) `python/sglang/srt/observability/trace_async.py` L16–L56、`scheduler_stage_metrics.py` L63–L103 | [`evidence/upstream/sglang/`](evidence/upstream/sglang/SOURCE_METADATA.json) | 端点采样标签不能等价于 GPU 重叠时间占比 |
| S8 | 隐性性能波动在 8,192 卡训练的浪费时间（月 `32.38 h`）可超过硬宕机；Holmes 通过 COG 分组压缩（`6.71e10` 边稀疏化）、CC-BFS/P2P-DFS 按需拉取（流量降 `96.6%`）与跨迭代 MAP 实现 8,192 卡 `30.3 s` 定位与 `97.21%` 总体仿真精度 | *Holmes* (NSDI '25), §3.1, §4.2–§4.4, §5.1–§5.2 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 论文测试集基于 H800 + Megatron/DeepSpeed 训练簇，不含推理工作负载 |
| S9 | Mycroft 以 Flow+Chunk 级轻量追踪（`46.8–186 KB/iter/machine`、`<1%` 开销）和 `(GPU_ready, RDMA_transmitted, RDMA_done)` 三指针不变量（Table 4）定位机内 PCIe/RNIC、网络丢包与 GPU SM 慢化，并联动 `py-spy` 与 `Flight Recorder` | *Mycroft* (SOSP '25, `arXiv:2509.03018`), §3.2, §5.2–§5.3, §6.2, §7.3–§7.4 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 通信层不可单独分辨有意 overlap 与异常降速，需与框架执行语义协同 |
| S10 | 硬件故障与指标呈多对多 OR 映射（ECC 多见于 CPU/GPU，PCIe 降级 100% 反映在 PFC 而 CPU/GPU 几乎无感）；利用同构对称性与 4 分钟连续性门控，Minder 在 `3.6 s` 内以 `0.904` 精度与 `0.893` F1 检出故障机 | *Minder* (NSDI '25, `arXiv:2411.01791`), §2.3 Table 2, §3.1–§3.4, §4.4 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 同构对称假设在非均匀/异步负载或推理混部时需按角色分组修正 |

## 源码记录

- **NVIDIA NCCL (`v2.32.7-1`)**
  - 官方仓库：`https://github.com/NVIDIA/nccl`（默认分支 `master`，完整 commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`，检索时间 `2027-01-01T11:01:00+08:00`）。
  - 永久链接：[inspector.cc](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/plugins/profiler/inspector/inspector.cc)、[inspector_otel.cc](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/plugins/profiler/inspector/inspector_otel.cc)、[diagnostics_xid.cc](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/diagnostics_xid.cc)、[progress_monitor.cc](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/ras/progress_monitor.cc)。
- **PyTorch**
  - 官方仓库：`https://github.com/pytorch/pytorch`（`main` commit `fd5a8b5c9829f84e460b7f5f6568b4ff761d82e7`，检索时间 `2027-01-01T11:01:00+08:00`）。
  - 永久链接：[FlightRecorder.hpp](https://github.com/pytorch/pytorch/blob/fd5a8b5c9829f84e460b7f5f6568b4ff761d82e7/torch/csrc/distributed/c10d/FlightRecorder.hpp)。
- **TorchFT**
  - 官方仓库：`https://github.com/meta-pytorch/torchft`（`main` commit `85fbd2f17be44c399127139b369a726af5347f70`，检索时间 `2027-01-01T11:01:00+08:00`）。
  - 永久链接：[otel.py](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/torchft/otel.py)。
- **vLLM**
  - 官方仓库：`https://github.com/vllm-project/vllm`（`main` commit `3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`，检索时间 `2027-01-01T11:01:00+08:00`）。
  - 永久链接：[tracing/utils.py](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/tracing/utils.py)、[v1/metrics/loggers.py](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1/metrics/loggers.py)、[kv_events.py](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/distributed/kv_events.py)。
- **SGLang**
  - 官方仓库：`https://github.com/sgl-project/sglang`（`main` commit `357bac8c2649502134d6b2bc5dff2667aba37464`，检索时间 `2027-01-01T11:01:00+08:00`）。
  - 永久链接：[trace_async.py](https://github.com/sgl-project/sglang/blob/357bac8c2649502134d6b2bc5dff2667aba37464/python/sglang/srt/observability/trace_async.py)、[scheduler_stage_metrics.py](https://github.com/sgl-project/sglang/blob/357bac8c2649502134d6b2bc5dff2667aba37464/python/sglang/srt/observability/scheduler_stage_metrics.py)。

## 论文记录

1. *MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs*，Ziheng Jiang 等，2024-02-23，[arXiv:2402.15627](https://arxiv.org/abs/2402.15627)，访问日期 `2027-01-01`。阅读笔记见 [`evidence/paper-notes.md`](evidence/paper-notes.md) §1。
2. *Minder: Faulty Machine Detection for Large-scale Distributed Model Training*，Yangtao Deng 等，NSDI '25（2024-11-04 arXiv），[arXiv:2411.01791](https://arxiv.org/abs/2411.01791)，访问日期 `2027-01-01`。阅读笔记见 [`evidence/paper-notes.md`](evidence/paper-notes.md) §2。
3. *Holmes: Localizing Irregularities in LLM Training with Mega-scale GPU Clusters*，Zhiyi Yao 等，USENIX NSDI '25（2025-04-28），[USENIX NSDI '25 Presentation](https://www.usenix.org/conference/nsdi25/presentation/yao)，访问日期 `2027-01-01`。阅读笔记见 [`evidence/paper-notes.md`](evidence/paper-notes.md) §3。
4. *Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training*，Yangtao Deng 等，SOSP '25（2025-09-03 arXiv），[arXiv:2509.03018](https://arxiv.org/abs/2509.03018)，访问日期 `2027-01-01`。阅读笔记见 [`evidence/paper-notes.md`](evidence/paper-notes.md) §4。
   *(注：原文 PDF/HTML 缓存于 `.cache/upstream/papers/` 本地缓存中，因版权与仓库体积控制未随正文全文入库，仅在本目录归档结构化阅读笔记与精确引用定位。)*

## 可复现证据

- **本地实验代码与导出**：[`code/exercises.py`](code/exercises.py)、[`code/answers.py`](code/answers.py)、[`code/test_answers.py`](code/test_answers.py)、[`code/run_answers.py`](code/run_answers.py)。
- **真实验证日志与结果**：
  - 单元测试（Python 3.12 标准模式 / `-O` 模式 / Python 3.9）：[`unittest.txt`](evidence/runs/unittest.txt)、[`unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)、[`unittest-py39.txt`](evidence/runs/unittest-py39.txt)
  - 多随机种子 CPU 仿真导出：[`cli.txt`](evidence/runs/cli.txt)、[`results.json`](evidence/runs/cpu/results.json)
  - 静态类型与 Ruff 质量检查：[`mypy.txt`](evidence/runs/mypy.txt)、[`ruff.txt`](evidence/runs/ruff.txt)、[`ruff-security.txt`](evidence/runs/ruff-security.txt)、[`ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)、[`ruff-format.txt`](evidence/runs/ruff-format.txt)
