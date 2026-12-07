# 参考资料与证据

主题：分级 KV Cache 卸载：GPU HBM 装不下长上下文时，怎样跨 Host DRAM、NVMe 与 GDS 分层存储，带宽拐点和重算边界在哪里？

检索时间：`2026-12-07T11:02:14+08:00`

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 生产长上下文 KV 工作集持续超出 GPU 显存，且超过 `19%` 用户对非 GPU 缓存 token 复用超过 `1.5×` | `arXiv:2510.09665v2` §2.2（Figure 3–4） | [paper-notes.md](evidence/paper-notes.md) | 来自开启自愿遥测的 LMCache 生产统计样本 |
| S2 | 引擎原生 16-token 单层分页（如 Llama-3.1-8B-Instruct 每页 `65,536 B = 64 KiB`，十进制约 `62.5–65.5 KB`）导致小 I/O 带宽塌陷：`64 KB` 仅 `4 GBps` vs `16 MB` 达 `49 GBps`；LMCache 按默认 `256` tokens 跨层聚合成连续 `2LTD` Chunk，实测 CPU 加载达 `400 Gbps`（vLLM 原生 CPU offloading 仅 `88 Gbps`） | `arXiv:2510.09665v2` §3.1.1、§5.1（Table 1、Table 5）；`LMCache` (`092ab75b`) `lmcache/v1/multiprocess/config.py` L52、`csrc/cuda/mp_mem_kernels_detail.cuh` L30–150 | [paper-notes.md](evidence/paper-notes.md)；[mp_mem_kernels_detail.cuh-excerpt.txt](evidence/upstream/LMCache/mp_mem_kernels_detail.cuh-excerpt.txt) | Table 1 基于 8×400Gbps NIC RCCL 测试，Table 5 基于 8×H100 CPU offload 对比测试 |
| S3 | LMCache 在 GPU 与下层存储间通过 `TokenHasher`（默认 `chunk_size=256`, `blake3`）做完整块滚动前缀哈希；未满整块的尾 token 不生成独立 chunk key，滑动窗口左端截断会使前缀链失配并把企业 trace 命中率从约 `85%` 降至 `45%` | `LMCache` (`092ab75b`) `lmcache/v1/common/token_hasher.py` L89–105、L267–355；`arXiv:2510.09665v2` §9 | [token_hasher.py-excerpt.txt](evidence/upstream/LMCache/token_hasher.py-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | 滚动前缀链仅在保留开头前缀时可复用；任意前缀字节改动均失效 |
| S4 | LMCache 分布式存储管理器区分 L1（Pinned Host DRAM `DramL1Manager`、CXL DevDAX `DevDaxL1Manager`、GPUDirect Storage NVMe Slab `GdsL1Manager`）与 L2（本地文件系统 `fs_l2_adapter.py` 支持 `O_DIRECT` 块对齐校验并在 `EINVAL`/`EOPNOTSUPP` 回退缓冲 I/O，以及远端 KV 池），并通过 `LRUEvictionPolicy` 逆序入队（`for key in reversed(keys)`）保序前缀驱逐 | `LMCache` (`092ab75b`) `lmcache/v1/distributed/l1_manager/{dram,gds,devdax}.py`、`lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py` L60–106、`lmcache/v1/distributed/eviction_policy/lru.py` L72–111、`lmcache/v1/gpu_connector/gds_backends/cufile.py` L22–152 | [l1_dram_gds_devdax-excerpt.txt](evidence/upstream/LMCache/l1_dram_gds_devdax-excerpt.txt)；[fs_l2_adapter.py-excerpt.txt](evidence/upstream/LMCache/fs_l2_adapter.py-excerpt.txt)；[lru.py-excerpt.txt](evidence/upstream/LMCache/lru.py-excerpt.txt) | `O_DIRECT` 与 `cuFile` 依赖底层块设备／文件系统对齐与内核驱动支持 |
| S5 | 懒卸载与加载重算决策：vLLM 连接器侧 `EvictionAwarePolicy` 用 `danger_depth = horizon_steps * ema_consumption` 仅在块接近空闲队列驱逐头时 Pin 并下发 D2H 卸载；服务端 `KVLoadPolicy` 允许按长度与带宽在“加载 KV”与“引擎重算 Prefill”间切换；低带宽（`32 Gbps`）下 B200 仅在 `> 256K` tokens 时加载胜过重算 | `LMCache` (`092ab75b`) `lmcache/integration/vllm/lazy_offload_policy/eviction_aware.py` L39–160、`lmcache/v1/multiprocess/kv_load_policy.py` L31–145；`arXiv:2510.09665v2` §5.3 Figure 7、§8.7 Figure 15 | [eviction_aware.py-excerpt.txt](evidence/upstream/LMCache/eviction_aware.py-excerpt.txt)；[kv_load_policy.py-excerpt.txt](evidence/upstream/LMCache/kv_load_policy.py-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | 拐点随模型计算速度、链路带宽与 MFU 变化，需结合自身硬件测算 |
| S6 | Mooncake 存储后端将小 KV 对象打包进 NVMe Bucket（`BucketStorageBackend`），用 `BucketReadGuard`（`inflight_reads_`、`scan_pins_`）防止在途读或未注册完成被驱逐，并通过 `SsdPrefetcher`（固定 4 线程与节流去重）把 SSD 块异步提升到 DRAM；层间流水线重叠（Figure 7）几乎完全隐藏写回延迟，23,608-trace 显示超过 50% 块只读一次而少数热点需防拥塞 | `Mooncake` (`2e4f2c8f`) `mooncake-store/include/storage_backend.h` L31–160、`mooncake-store/include/ssd_prefetcher.h` L34–113；`arXiv:2407.00079v5` §4.2 Table 1 & Figure 6、§5.2 Figure 7 | [storage_backend.h-excerpt.txt](evidence/upstream/Mooncake/storage_backend.h-excerpt.txt)；[ssd_prefetcher.h-excerpt.txt](evidence/upstream/Mooncake/ssd_prefetcher.h-excerpt.txt)；[paper-notes.md](evidence/paper-notes.md) | `SsdPrefetcher` 为 best-effort 预取，受 `PrefetchThrottle` 与工作池限流约束 |

## 源码记录

### 1. LMCache/LMCache
- **官方仓库与远端 URL**：`https://github.com/LMCache/LMCache.git`
- **获取时间及 UTC offset**：`2026-12-07T11:02:14+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/LMCache/LMCache.git .cache/upstream/LMCache`（成功）
- **核验的默认分支**：`dev`
- **完整 commit SHA**：`092ab75b1375563df425c02ca46b4531eb2b0d69`
- **稳定版本／tag 与默认分支的关系**：`dev` 为上游默认开发分支（2026-12-07 最新提交 `[XPU] Enable XPU LMCache Driven Mode (#5749)`），已演进至 `v1/distributed`（L1 DRAM/DevDAX/GDS 与 L2 适配器）及 `multiprocess` 架构；`arXiv:2510.09665v2` 实验对比基线使用当时稳定版 `v0.3.6`，对应早期三指针动态卸载设计在当前 `dev` 上已演化为 `EvictionAwarePolicy`。
- **相关文件、函数、配置与实际执行路径**：
  - `lmcache/v1/multiprocess/config.py`：`chunk_size = 256`、`hash_algorithm = "blake3"`
  - `lmcache/v1/common/token_hasher.py`：`TokenHasher.compute_chunk_hashes`
  - `csrc/cuda/mp_mem_kernels_detail.cuh`：`launch_multi_layer_block_transfer`、`MemoryObj4`、`2LTD` 布局 `[2, L, 256, NH*HS]`
  - `lmcache/v1/memory_allocators/mixed_memory_allocator.py`：`MixedMemoryAllocator`
  - `lmcache/v1/distributed/storage_manager.py`、`l1_manager/{dram,devdax,gds}.py`、`l2_adapters/fs_l2_adapter.py`
  - `lmcache/v1/distributed/eviction_policy/lru.py`：`LRUEvictionPolicy.on_keys_created`／`on_keys_touched`
  - `lmcache/integration/vllm/lazy_offload_policy/eviction_aware.py`：`EvictionAwarePolicyConfig`
  - `lmcache/v1/multiprocess/kv_load_policy.py`：`KVLoadPolicy.should_load`
  - `lmcache/v1/gpu_connector/gds_backends/cufile.py`：`Backend`（`cuFileReadAsync`／`cuFileWriteAsync`／`cuFileBufRegister`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/v1/common/token_hasher.py>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/csrc/cuda/mp_mem_kernels_detail.cuh>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/v1/distributed/storage_manager.py>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/v1/distributed/eviction_policy/lru.py>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/integration/vllm/lazy_offload_policy/eviction_aware.py>
  - <https://github.com/LMCache/LMCache/blob/092ab75b1375563df425c02ca46b4531eb2b0d69/lmcache/v1/multiprocess/kv_load_policy.py>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/LMCache/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/LMCache/LICENSE)。

### 2. kvcache-ai/Mooncake
- **官方仓库与远端 URL**：`https://github.com/kvcache-ai/Mooncake.git`
- **获取时间及 UTC offset**：`2026-12-07T11:03:47+08:00`
- **本次更新命令与结果记录**：`git clone --depth 1 https://github.com/kvcache-ai/Mooncake.git .cache/upstream/Mooncake`（成功）
- **核验的默认分支**：`main`
- **完整 commit SHA**：`2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af`
- **稳定版本／tag 与默认分支的关系**：`main` 分支（包含 `FAST25-release` 参考目录与当前生产演进组件 `mooncake-store`／`mooncake-transfer-engine`／`mooncake-conductor`）。
- **相关文件、函数、配置与实际执行路径**：
  - `mooncake-store/include/storage_backend.h`：`BucketMetadata`、`BucketReadGuard`
  - `mooncake-store/include/ssd_prefetcher.h`：`SsdPrefetcher`（`TriggerPrefetch`、`RunLocalPrefetch`、`kPrefetchThreadPoolSize = 4`）
- **固定 commit 的源码永久链接**：
  - <https://github.com/kvcache-ai/Mooncake/blob/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/mooncake-store/include/storage_backend.h>
  - <https://github.com/kvcache-ai/Mooncake/blob/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/mooncake-store/include/ssd_prefetcher.h>
- **本地归档片段、来源标注与许可证**：见 [SOURCE_METADATA.json](evidence/upstream/Mooncake/SOURCE_METADATA.json)，许可证为 [Apache-2.0](evidence/upstream/Mooncake/LICENSE-APACHE)。

## 论文记录与阅读笔记

1. **LMCache 技术报告**
   - 题名：*LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*（Yuhan Liu 等，v2 发布于 `2025-12-05`）
   - arXiv ID：`arXiv:2510.09665v2 [cs.LG]`，<https://arxiv.org/abs/2510.09665>
   - 重点章节：§§2.1–2.3、§§3.1–3.2、§§5.1–5.3、§§6–7、§§8.1–8.8、§9
2. **Mooncake 论文**
   - 题名：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*（Ruoyu Qin 等，v5 更新于 `2026-10-08`，会议版发表于 USENIX FAST '25）
   - arXiv ID：`arXiv:2407.00079v5 [cs.DC]`，<https://arxiv.org/abs/2407.00079>
   - 重点章节：§§1–6、§8
- 详细对照笔记见 [paper-notes.md](evidence/paper-notes.md)。

## 可复现证据

- CPU 练习代码与单元测试：[code/README.md](code/README.md)
- 运行记录与静态检查日志：[unittest.txt](evidence/runs/unittest.txt)、[unittest-optimized.txt](evidence/runs/unittest-optimized.txt)、[ruff.txt](evidence/runs/ruff.txt)、[ruff-format.txt](evidence/runs/ruff-format.txt)、[mypy.txt](evidence/runs/mypy.txt)、[cli.txt](evidence/runs/cli.txt)、[results.json](evidence/runs/cpu/results.json)
