# 参考资料与证据

主题：训练动态容错与自适应 Checkpoint 节拍协同：集群故障率漂移、存储背压波动与弹性降容下如何动态联动 Young-Daly 周期、热备池与异步落盘？
检索时间：`2026-12-30T11:02:00+08:00`（`Asia/Shanghai`）。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 仅指数故障分布下等周期最优；Weibull 风险率 $h(t)=(\beta/\alpha)(t/\alpha)^{\beta-1}$ 在 $\beta<1$（磨合期递减）与 $\beta>1$（老化期递增）时需随年龄／风险动态调频 | Bougeret et al. (SC '11), *Checkpointing strategies for parallel jobs*（DOI `10.1145/2063384.2063428`） | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 理论假设独立或固定形态 Weibull 分布，实际万卡集群常叠加分段突发故障风暴 |
| S2 | CheckFreq 通过两阶段 `snapshot()`/`persist()` 流水线与在线速率调优（Algorithm 1）在并发 I/O 干扰下将运行开销从静态 `35%` 稳回 `5%`，并限制最多一个在途 checkpoint 保证最多回滚一个周期 | Mohan et al. (USENIX FAST '21), *CheckFreq: Frequent, Fine-Grained DNN Checkpointing*, §4.2–4.3、§5.4 Table 5 | [`evidence/paper-notes.md`](evidence/paper-notes.md) | CheckFreq 原论文面向单机／DDP 开销上界，未联合建模集群级 $\lambda(t)$ 漂移与跨卡步号共识 |
| S3 | ByteCheckpoint 在 8,960 卡下用树形 gRPC 替代 NCCL 规划协调以消除 OOM，并通过装饰器监控各阶段耗时与 I/O 吞吐支撑瓶颈定位 | Wan et al. (2025), *ByteCheckpoint*（`arXiv:2407.20143v4`）, §4.2、§5.2–5.3、Appendix C | [`evidence/paper-notes.md`](evidence/paper-notes.md) | 监控链路面向 ByteDance 生产环境与 HDFS/C++ NNProxy；文中仅引用其方法论与监控架构 |
| S4 | PyTorch DCP `async_save` 在启用异步 `DefaultStager` 时返回 `AsyncSaveResponse(staging_completion, upload_completion)` 分离暂存与落盘边界；`DefaultStager` 创建独立 `_staging_stream` 并由 `StateDictStager` 拷贝隔离 | `pytorch/pytorch` 提交 `6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea`：`state_dict_saver.py#L298-L396`、`staging.py#L133-L271` | [`evidence/upstream/pytorch/state_dict_saver.py-L298-L396.txt`](evidence/upstream/pytorch/state_dict_saver.py-L298-L396.txt)、[`staging.py-L133-L271.txt`](evidence/upstream/pytorch/staging.py-L133-L271.txt) | `origin/main` 固定提交快照；CPU 探针已用 `PyTorch 2.15.0` 实测验证 `AsyncSaveResponse` 张量修改隔离性 |
| S5 | TorchTitan `BaseCheckpointManager._should_save` 采用 `curr_step % self.interval == 0`；`CheckpointManager._save` 在发起新保存前调用 `maybe_wait_for_saving()` 等待上一轮 `save_future`，`ASYNC_WITH_PINNED_MEM` 前后调用 `GarbageCollector.collect()` 与 `staging_stream.wait_stream` | `pytorch/torchtitan` 提交 `ef71112a64745758bc585616a732aa930cfa26a1`：`base.py#L593-L600`、`dcp.py#L402-L567` | [`evidence/upstream/torchtitan/base.py-L555-L645.txt`](evidence/upstream/torchtitan/base.py-L555-L645.txt)、[`dcp.py-L402-L567.txt`](evidence/upstream/torchtitan/dcp.py-L402-L567.txt) | `origin/main` 主干实现；静态取模若直接线上热改 `interval` 会产生相位跳变，须改用协调者广播单调 `next_ckpt_step` |
| S6 | TorchTitan + TorchFT 协同中，`TorchFTCheckpointManager._save` 仅让 `participating_rank() == 0` 写全量 Checkpoint 且每步异步保存每副本 dataloader；`TorchFTOptim.step` 与 `FaultTolerantTrainingEngine.optim_step` 仅在 `step_committed` 为真时推进 `num_completed_steps` 与 `lr_schedulers.step()` | `pytorch/torchtitan` 提交 `ef71112a64745758bc585616a732aa930cfa26a1`：`experiments/torchft/checkpoint.py#L188-L271`、`optimizer.py#L121-L242`、`trainer.py#L146-L181` | [`evidence/upstream/torchtitan/torchft_checkpoint.py-L188-L271.txt`](evidence/upstream/torchtitan/torchft_checkpoint.py-L188-L271.txt)、[`torchft_optimizer.py-L121-L242.txt`](evidence/upstream/torchtitan/torchft_optimizer.py-L121-L242.txt)、[`torchft_trainer.py-L146-L181.txt`](evidence/upstream/torchtitan/torchft_trainer.py-L146-L181.txt) | 属于 `torchtitan/experiments/torchft` 实验目录，需配合 `torchft` 运行期校验 |
| S7 | TorchFT Rust Lighthouse 通过 `heartbeat_timeout_ms`、`min_replicas`、防脑裂 `healthy_participants > healthy_replicas / 2` 与 `join_timeout_ms` 计算动态 Quorum；Python `Manager.should_commit` 仅在仲裁提交时递增 `_step` 与 `_batches_committed` | `meta-pytorch/torchft` 提交 `85fbd2f17be44c399127139b369a726af5347f70`：`src/lighthouse.rs#L140-L269`、`torchft/manager.py#L587-L665`、`#L964-L1065` | [`evidence/upstream/torchft/lighthouse.rs-L140-L269.txt`](evidence/upstream/torchft/lighthouse.rs-L140-L269.txt)、[`manager.py-L587-L1065.txt`](evidence/upstream/torchft/manager.py-L587-L1065.txt) | `main` 固定提交快照；局部 Quorum 假设训练框架支持多副本组与在线 Peer 状态传输 |
| S8 | 16 组 30 天（`720 h`）非平稳脉冲 Trace（正常 `3.0 h`/`45 s` → 故障风暴与 I/O 拥塞 `0.85 h`/`900 s` → 净盘风暴 `0.85 h`/`45 s` → 恢复 `3.2 h`/`45 s`）CPU 仿真显示：非对称安全旁路将平均背压停顿从 `2.1964 h` 压至 `0.0080 h`（`275×`）；仅改节拍受制于热备耗尽（`97.62` 次）仅微增至 `82.08%` ETTR，联动动态热备池将耗尽压至 `15.88` 次、净效率升至 `84.47%`，TorchFT 局部 Quorum + 自适应节拍达 `96.34%` ETTR／`95.02%` 净效率 | 本节纯标准库 CPU 仿真与 `PyTorch 2.15.0` CPU 探针 | [`code/answers.py`](code/answers.py)、[`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)、[`evidence/runs/unittest.txt`](evidence/runs/unittest.txt) | 分段泊松与独立指数维修离散事件 CPU 模型，未在真实万卡 GPU 集群注入物理故障实测 |

## 源码记录

1. **PyTorch (`pytorch/pytorch`)**
   - 官方远端：`https://github.com/pytorch/pytorch.git`
   - 检索时间：`2026-12-30T11:02:00+08:00`
   - 核验分支与完整 commit：`origin/main` @ `6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea`（`2026-12-29T20:20:23+00:00`）
   - 固定永久链接：
     - [`torch/distributed/checkpoint/state_dict_saver.py#L298-L396`](https://github.com/pytorch/pytorch/blob/6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea/torch/distributed/checkpoint/state_dict_saver.py#L298-L396)
     - [`torch/distributed/checkpoint/staging.py#L133-L271`](https://github.com/pytorch/pytorch/blob/6a177fbd8995f9fe88ed2eafefd56fd8e444e8ea/torch/distributed/checkpoint/staging.py#L133-L271)
   - 本地归档与许可证：[`evidence/upstream/pytorch/SOURCE_METADATA.json`](evidence/upstream/pytorch/SOURCE_METADATA.json)、[`LICENSE.txt`](evidence/upstream/pytorch/LICENSE.txt)

2. **TorchTitan (`pytorch/torchtitan`)**
   - 官方远端：`https://github.com/pytorch/torchtitan.git`
   - 检索时间：`2026-12-30T11:02:00+08:00`
   - 核验分支与完整 commit：`origin/main` @ `ef71112a64745758bc585616a732aa930cfa26a1`（`2026-12-29T18:45:14-08:00`）
   - 固定永久链接：
     - [`torchtitan/components/checkpointer/base.py#L593-L600`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/components/checkpointer/base.py#L593-L600)
     - [`torchtitan/components/checkpointer/dcp.py#L402-L567`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/components/checkpointer/dcp.py#L402-L567)
     - [`torchtitan/experiments/torchft/checkpoint.py#L188-L271`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/checkpoint.py#L188-L271)
     - [`torchtitan/experiments/torchft/optimizer.py#L121-L242`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/optimizer.py#L121-L242)
     - [`torchtitan/experiments/torchft/trainer.py#L146-L181`](https://github.com/pytorch/torchtitan/blob/ef71112a64745758bc585616a732aa930cfa26a1/torchtitan/experiments/torchft/trainer.py#L146-L181)
   - 本地归档与许可证：[`evidence/upstream/torchtitan/SOURCE_METADATA.json`](evidence/upstream/torchtitan/SOURCE_METADATA.json)、[`LICENSE.txt`](evidence/upstream/torchtitan/LICENSE.txt)

3. **TorchFT (`meta-pytorch/torchft`)**
   - 官方远端：`https://github.com/meta-pytorch/torchft.git`
   - 检索时间：`2026-12-30T11:02:00+08:00`
   - 核验分支与完整 commit：`main` @ `85fbd2f17be44c399127139b369a726af5347f70`（`2026-12-22T12:17:23-08:00`）
   - 固定永久链接：
     - [`torchft/manager.py#L587-L665`](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/torchft/manager.py#L587-L665)、[`torchft/manager.py#L964-L1065`](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/torchft/manager.py#L964-L1065)
     - [`src/lighthouse.rs#L140-L269`](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/src/lighthouse.rs#L140-L269)
   - 本地归档与许可证：[`evidence/upstream/torchft/SOURCE_METADATA.json`](evidence/upstream/torchft/SOURCE_METADATA.json)、[`LICENSE.txt`](evidence/upstream/torchft/LICENSE.txt)

## 可复现证据

- 图源：[`figures/adaptive-fault-tolerance-cadence-loop.mmd`](figures/adaptive-fault-tolerance-cadence-loop.mmd)
- 练习、答案与单元测试：[`code/exercises.py`](code/exercises.py)、[`code/answers.py`](code/answers.py)、[`code/test_answers.py`](code/test_answers.py)、[`code/run_answers.py`](code/run_answers.py)
- 执行与静态检查原始输出：
  - [`evidence/runs/cli.txt`](evidence/runs/cli.txt)
  - [`evidence/runs/cpu/results.json`](evidence/runs/cpu/results.json)
  - [`evidence/runs/unittest.txt`](evidence/runs/unittest.txt)
  - [`evidence/runs/unittest-optimized.txt`](evidence/runs/unittest-optimized.txt)
  - [`evidence/runs/unittest-py39.txt`](evidence/runs/unittest-py39.txt)
  - [`evidence/runs/mypy.txt`](evidence/runs/mypy.txt)
  - [`evidence/runs/ruff.txt`](evidence/runs/ruff.txt)
  - [`evidence/runs/ruff-security.txt`](evidence/runs/ruff-security.txt)
  - [`evidence/runs/ruff-complexity.txt`](evidence/runs/ruff-complexity.txt)
  - [`evidence/runs/ruff-format.txt`](evidence/runs/ruff-format.txt)
- 完整性校验清单：[`evidence/SHA256SUMS`](evidence/SHA256SUMS)
