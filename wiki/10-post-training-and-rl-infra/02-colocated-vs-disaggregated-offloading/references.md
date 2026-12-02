# 参考资料与证据

主题：RL 训练里 Rollout 推理引擎与训练引擎该共置（Colocate）还是分离，显存卸载与切换成本怎么算？检索时间：`2026-12-02T15:27:22+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | RLHF 多角色存在独立与共置放置空间（PPO 四模型对应贝尔数 $B_4 = 15$），共置依赖时分复用与 3D-HybridEngine 权重／KV 卸载减少显存冗余 | Sheng et al., *HybridFlow*（EuroSys 2025, `arXiv:2409.19256`, Section 4–6） | [paper-notes.md](evidence/paper-notes.md) | 2024 年论文聚焦 3D-HybridEngine；当前 `verl` v1 已进一步演进至 vLLM `CuMemAllocator` 与动态借卡 |
| S2 | 长思维链推理 RL 在同步共置下受重尾 Straggler 拖累；完全分离的异步 Rollout／Training 池配合在途打断与陈旧度感知 PPO 可消除长尾空转 | Fu et al., *AReaL*（NeurIPS 2025, `arXiv:2505.24298`, Section 3–4） | [paper-notes.md](evidence/paper-notes.md) | 论文最高 $2.77\times$ 加速对应其特定推理长尾基准与集群规模，不可直接外推至短回复或强同策略任务 |
| S3 | OpenRLHF 早期借助 Ray 隔离多模型以绕开 70B 显存碰撞，后续同样演进出共置 Hybrid Engine 与睡眠模式以降低中小集群空转 | Hu et al., *OpenRLHF*（`arXiv:2405.11143`, v1–v6） | [paper-notes.md](evidence/paper-notes.md) | 工程演进参照；本节具体源码剖析以固定 commit 的 `verl` 与 `vLLM` 为主 |
| S4 | vLLM `CuMemAllocator` 通过 CUDA Driver VMM API 在 `my_malloc` 时以 `cuMemAddressReserve` 锁定虚拟地址，在 `sleep` 时仅执行 `cuMemUnmap` + `cuMemRelease` 归还物理 HBM 而不释放虚拟地址，从而在 `wake_up` 时保持 CUDA Graph 指针有效 | vLLM `16463f0`：`csrc/cumem_allocator.cpp#L137-L295,L354-L484,L580-L604`、`vllm/device_allocator/cumem.py#L62-L170,L266-L490`、`vllm/compilation/cudagraph_pool.py#L1-L45` | [cumem_allocator.cpp-vmm-core.txt](evidence/upstream/vllm/cumem_allocator.cpp-vmm-core.txt)、[cumem.py-sleep-wake-pool.txt](evidence/upstream/vllm/cumem.py-sleep-wake-pool.txt)、[cudagraph_pool.py-L1-L45.txt](evidence/upstream/vllm/cudagraph_pool.py-L1-L45.txt) | 核验于 `origin/main` 指定 commit；ROCm 路径采用分块 chunk 与占位符地址重保留逻辑，与 CUDA 路径略有差异 |
| S5 | vLLM `sleep(level=1)` 将 `weights`/`runtime`/`cudagraph` 通过 `mmap` + `cudaHostRegister` 备份至 Host DRAM 并丢弃 `kv_cache`/`workspace`；`sleep(level=2)` 额外将非保留模型参数标记为 `discardable` 直接丢弃、零 CPU 备份；仅 `DEFERRABLE_TAGS = ("weights", "kv_cache")` 支持选择性延迟唤醒；`expandable_segments` 与该内存池不兼容需临时关闭 | vLLM `16463f0`：`vllm/v1/worker/gpu_worker.py#L342-L431,L454-L471,L628-L665,L979-L1012`、`vllm/device_allocator/sleep_mode_backend.py#L36-L105`、`vllm/device_allocator/__init__.py#L1-L78`、`vllm/device_allocator/cumem.py#L139-L152,L266-L337,L414-L426` | [gpu_worker.py-sleep-wake-pools.txt](evidence/upstream/vllm/gpu_worker.py-sleep-wake-pools.txt)、[sleep_mode_backend.py-L36-L105.txt](evidence/upstream/vllm/sleep_mode_backend.py-L36-L105.txt)、[device_allocator-init.py-L1-L78.txt](evidence/upstream/vllm/device_allocator-init.py-L1-L78.txt)、[cumem.py-sleep-wake-pool.txt](evidence/upstream/vllm/cumem.py-sleep-wake-pool.txt) | 若 `cudaHostRegister` 失败（如 `ulimit -l` 受限），CPU 备份会自动降级为可分页内存 |
| S6 | `verl` 共置同步（`PPOTrainerSync`）在 `on_sample_end` 休眠 Rollout（`RolloutMode.HYBRID` 默认 `level=2`，LoRA adapter／MTP／稀疏同步降级为 `level=1`，DP > 1 必须经 `engine.sleep()` 广播），并在 `on_step_end` 采用两阶段唤醒 `resume(tags=["weights"])` → `update_weights` → FSDP 参数卸载 + `empty_cache()` + 全局 `torch.distributed.barrier()` → `resume(tags=["kv_cache"])` 防止跨 rank OOM | verl `60340a1`：`verl/trainer/ppo/v1/trainer_sync.py#L24-L44`、`verl/trainer/ppo/v1/trainer_base.py#L505-L545,L630-L681`、`verl/workers/engine_workers.py#L804-L931`、`verl/workers/rollout/vllm_rollout/vllm_rollout.py#L191-L204`、`verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1034-L1126,L1646-L1713` | [trainer_sync.py-L1-L44.txt](evidence/upstream/verl/trainer_sync.py-L1-L44.txt)、[trainer_base.py-step-loop.txt](evidence/upstream/verl/trainer_base.py-step-loop.txt)、[engine_workers.py-colocate-update-weights.txt](evidence/upstream/verl/engine_workers.py-colocate-update-weights.txt)、[vllm_rollout.py-resume-release.txt](evidence/upstream/verl/vllm_rollout.py-resume-release.txt)、[vllm_async_server.py-sleep-wake.txt](evidence/upstream/verl/vllm_async_server.py-sleep-wake.txt) | 核验于 `origin/main` 指定 commit；SGLang 路径在 `sleep_level=1` 下有不同分支判断 |
| S7 | `verl` 训练侧通过 `BaseEngineCtx` 在 `eval_mode` 仅加载参数、在 `train_mode` 加载参数与优化器并在退出时先 `optimizer_zero_grad()` 再卸载回 CPU；FSDP1 走 `flat_param_to("cpu", non_blocking=True)`，FSDP2 刻意使用 `model.to("cpu", non_blocking=False)` 防异步脏读 | verl `60340a1`：`verl/workers/engine/base.py#L248-L260,L315-L353`、`verl/workers/engine/fsdp/transformer_impl.py#L590-L605,L800-L830,L1064-L1107`、`verl/utils/fsdp_utils.py#L168-L253`、`verl/workers/config/engine.py#L76-L100` | [engine-base.py-BaseEngineCtx.txt](evidence/upstream/verl/engine-base.py-BaseEngineCtx.txt)、[fsdp-transformer_impl.py-modes.txt](evidence/upstream/verl/fsdp-transformer_impl.py-modes.txt)、[fsdp_utils.py-offload-load.txt](evidence/upstream/verl/fsdp_utils.py-offload-load.txt)、[engine.py-offload-config.txt](evidence/upstream/verl/engine.py-offload-config.txt) | 适用于 FSDP1／FSDP2 后端；Megatron 后端另有对应卸载钩子 |
| S8 | `verl` 的 `DisaggregationConfig` 控制的是 Rollout 内部 PD 分离，而非训练-推理分离；训练-推理分离由 `PPOTrainerSeparateAsync` 实现，配合 `PPOTrainerColocateAsync`（共置部分中断）和 `HybridRolloutSwitchConfig`（当 `benefit > effective_switch_cost` 时动态把空闲训练卡借给 Rollout）构成完整频谱 | verl `60340a1`：`verl/workers/config/disaggregation.py#L1-L85`、`verl/trainer/ppo/v1/trainer_colocate_async.py#L1-L50`、`verl/trainer/ppo/v1/trainer_separate_async.py#L40-L232,L260-L461`、`verl/trainer/config/config.py#L71-L88`、`verl/workers/config/rollout.py#L250-L268` | [disaggregation.py-L1-L85.txt](evidence/upstream/verl/disaggregation.py-L1-L85.txt)、[trainer_colocate_async.py-L1-L50.txt](evidence/upstream/verl/trainer_colocate_async.py-L1-L50.txt)、[trainer_separate_async.py-hybrid-switch.txt](evidence/upstream/verl/trainer_separate_async.py-hybrid-switch.txt)、[config.py-HybridRolloutSwitchConfig.txt](evidence/upstream/verl/config.py-HybridRolloutSwitchConfig.txt)、[rollout.py-memory-config.txt](evidence/upstream/verl/rollout.py-memory-config.txt) | `enable_switch=True` 明确禁止与 Rollout 内部 PD 分离同时开启（`trainer_separate_async.py#L106-L110`） |
| S9 | 70B 4 机 32×80 GiB（`FSDP=32, TP=4`）显存与 Host DRAM 账本、`sleep(level=1)` 触发 512 GiB Host OOM 而 `level=2` 省下 `260.77 GiB/机` 与 `65.19 GiB/卡` PCIe 流量、32B 单阶段唤醒 OOM，以及 64 卡集群 Cauchy-Schwarz 下界与 `L_out=634`/`352` 漂移拐点均可复算 | 本节纯标准库解析模型与状态仿真 + 16 项单元测试（普通与 `-O` 双模式）+ `mypy --strict` + `ruff --select S` | [answers.py](code/answers.py)、[test_answers.py](code/test_answers.py)、[results.json](evidence/runs/cpu/results.json) | 属第一性原理解析计算与 CPU 状态仿真，未包含真实 GPU／NVLink／RDMA 线上实测 |

## 源码记录

### 1. verl（Volcano Engine Reinforcement Learning for LLMs）

- **官方仓库与远端 URL**：`https://github.com/volcengine/verl.git`
- **获取时间及 UTC offset**：`2026-12-02T15:27:22+08:00`（`Asia/Shanghai`）
- **本次更新命令与结果记录**：父流程已预先拉取至 `.cache/upstream/verl`；本节仅通过 `git -C .cache/upstream/verl show <SHA>:<path>`、`git ls-tree` 与 `git grep` 只读检阅，未修改 `.cache/upstream/*`。
- **核验的默认分支**：`origin/main`（开发主干分支，非特定稳定发行 tag）
- **完整 commit SHA**：`60340a1e25d2069f6ab47cbc46ea1bce79cbee66`（提交时间 `2026-12-02 13:18:39 +0800`，提交标题 `[doc, hardware, perf] chore: add AMD ROCm (MI355X) linear_cross_entropy kernel benchmark (#8958)`）
- **固定 commit 源码永久链接**：
  - Rollout 内部 PD 分离配置：[`verl/workers/config/disaggregation.py#L1-L85`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/disaggregation.py#L1-L85)
  - 共置同步 Trainer：[`verl/trainer/ppo/v1/trainer_sync.py#L1-L44`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_sync.py#L1-L44)
  - 共置部分异步 Trainer：[`verl/trainer/ppo/v1/trainer_colocate_async.py#L1-L50`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_colocate_async.py#L1-L50)
  - 分离异步 + 动态借卡 Trainer：[`verl/trainer/ppo/v1/trainer_separate_async.py#L40-L232`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_separate_async.py#L40-L232)（及 `L260-L461`）
  - 主循环与单步钩子：[`verl/trainer/ppo/v1/trainer_base.py#L505-L545`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/ppo/v1/trainer_base.py#L505-L545)（及 `L630-L681`）
  - 共置两阶段唤醒与权重同步：[`verl/workers/engine_workers.py#L804-L931`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine_workers.py#L804-L931)
  - FSDP 参数与优化器卸载工具：[`verl/utils/fsdp_utils.py#L168-L253`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/utils/fsdp_utils.py#L168-L253)
  - 训练上下文自动卸载：[`verl/workers/engine/base.py#L315-L353`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/base.py#L315-L353) 与 [`verl/workers/engine/fsdp/transformer_impl.py#L800-L830`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/engine/fsdp/transformer_impl.py#L800-L830)（及 `L1064-L1107`）
  - vLLM Rollout `resume`／`release`／`_resolve_sleep_level`／`_sleep_hybrid`：[`verl/workers/rollout/vllm_rollout/vllm_rollout.py#L191-L204`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/vllm_rollout.py#L191-L204)、[`verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1034-L1126`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1034-L1126)（及 `L1646-L1713`）
  - 动态借卡与引擎／Rollout 内存配置：[`verl/trainer/config/config.py#L71-L88`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/trainer/config/config.py#L71-L88)、[`verl/workers/config/engine.py#L76-L100`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/engine.py#L76-L100)、[`verl/workers/config/rollout.py#L250-L268`](https://github.com/volcengine/verl/blob/60340a1e25d2069f6ab47cbc46ea1bce79cbee66/verl/workers/config/rollout.py#L250-L268)
- **本地归档与许可证**：14 份原样代码片段、元数据 [SOURCE_METADATA.json](evidence/upstream/verl/SOURCE_METADATA.json) 及原版 Apache-2.0 许可证 [LICENSE](evidence/upstream/verl/LICENSE) 归档于 `evidence/upstream/verl/`。

### 2. vLLM

- **官方仓库与远端 URL**：`https://github.com/vllm-project/vllm.git`
- **获取时间及 UTC offset**：`2026-12-02T15:23:12+08:00`（`Asia/Shanghai`）
- **本次更新命令与结果记录**：父流程已预先拉取至 `.cache/upstream/vllm`；本节仅通过只读 `git show`／`git grep` 检阅，未修改 `.cache/upstream/*`。
- **核验的默认分支**：`origin/main`（开发主干分支，非特定稳定发行 tag）
- **完整 commit SHA**：`16463f0f386fe6260fb6c0c037f28f687c8a122b`（提交时间 `2026-12-02 14:22:14 +0800`，提交标题 `[XPU][CI] Add authorized Intel CI commands for pull requests (#70991)`）
- **固定 commit 源码永久链接**：
  - 内存池协议与 `DEFERRABLE_TAGS`：[`vllm/device_allocator/__init__.py#L1-L78`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/__init__.py#L1-L78)
  - Sleep 后端抽象 `CuMemBackend`：[`vllm/device_allocator/sleep_mode_backend.py#L36-L105`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/sleep_mode_backend.py#L36-L105)
  - `CuMemAllocator` Python 调度与 CPU 备份：[`vllm/device_allocator/cumem.py#L62-L170`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/device_allocator/cumem.py#L62-L170)（及 `L266-L490`）
  - V1 GPU Worker `sleep`/`wake_up` 与内存池路由：[`vllm/v1/worker/gpu_worker.py#L342-L431`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/v1/worker/gpu_worker.py#L342-L431)（及 `L454-L471`、`L628-L665`、`L979-L1012`）
  - CUDA Driver VMM C++ 扩展：[`csrc/cumem_allocator.cpp#L137-L295`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/csrc/cumem_allocator.cpp#L137-L295)（及 `L354-L484`、`L580-L604`、`L670-L820`）
  - CUDA Graph 内存池绑定：[`vllm/compilation/cudagraph_pool.py#L1-L45`](https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/compilation/cudagraph_pool.py#L1-L45)
- **本地归档与许可证**：6 份原样代码片段、元数据 [SOURCE_METADATA.json](evidence/upstream/vllm/SOURCE_METADATA.json) 及原版 Apache-2.0 许可证 [LICENSE](evidence/upstream/vllm/LICENSE) 归档于 `evidence/upstream/vllm/`。

## 论文记录与阅读笔记

1. **HybridFlow（verl）**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu，*HybridFlow: A Flexible and Efficient RLHF Framework*，ACM EuroSys 2025（2025 年 3 月 30 日—4 月 3 日），`arXiv:2409.19256`（首版 2024 年 9 月 27 日），访问日期 `2026-12-02`。
2. **AReaL**：Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu，*AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*，NeurIPS 2025，`arXiv:2505.24298`（首版 2025 年 5 月 30 日，v5 2026 年 3 月 2 日），访问日期 `2026-12-02`。
3. **OpenRLHF**：Jian Hu, Xibin Wu, Wei Shen, Jason Klein Liu, Zilin Zhu, Weixun Wang, Songlin Jiang, Haoran Wang, Hao Chen, Bin Chen, Weikai Fang, Xianyu, Yu Cao, Haotian Xu, Yiming Liu，*OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework*，`arXiv:2405.11143`（首版 2024 年 5 月 20 日），访问日期 `2026-12-02`。

完整章节定位、符号对照及论文与源码演进差异见 [evidence/paper-notes.md](evidence/paper-notes.md)。因版权与再分发约束，本地仅归档结构化阅读笔记，不存储论文原文 PDF。

## 可复现证据

- **图源**：[figures/colocate-vs-disagg-lifecycle.mmd](figures/colocate-vs-disagg-lifecycle.mmd)（与正文 Mermaid 流程图逐字一致）。
- **代码与测试**：[code/exercises.py](code/exercises.py)、[code/answers.py](code/answers.py)、[code/test_answers.py](code/test_answers.py)、[code/run_answers.py](code/run_answers.py)、[code/.ruff.toml](code/.ruff.toml)、[code/README.md](code/README.md)。
- **运行记录与输出**：
  - Ruff 与严格类型／安全检查：[evidence/runs/ruff.txt](evidence/runs/ruff.txt)、[evidence/runs/ruff-security.txt](evidence/runs/ruff-security.txt)、[evidence/runs/ruff-format.txt](evidence/runs/ruff-format.txt)、[evidence/runs/mypy.txt](evidence/runs/mypy.txt)
  - 双模式单测：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
  - CPU 仿真导出：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- **文件完整性校验清单**：[evidence/SHA256SUMS](evidence/SHA256SUMS)。
