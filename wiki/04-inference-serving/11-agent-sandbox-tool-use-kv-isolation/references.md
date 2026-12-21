# 参考资料与证据

主题：面向 Agent 沙箱与 Tool-Use 的推理隔离与前缀共享（跨沙箱侧信道隔离、工具等待期 TTL 保留与上下文局部失效后的 KV 复用策略）。检索时间：`2026-12-21T11:04:28+08:00`。

## 关键论断与来源

| 编号 | 需要证实的论断 | 一手来源与精确定位 | 本地归档 | 证据范围与限制 |
| --- | --- | --- | --- | --- |
| S1 | 共享前缀缓存且按 LPM 调度时，攻击者可通过 `[Pre-Dummy \| Candidates \| Post-Dummy]` 探测返回序反转，以 `95%–99%` 平均成功率逐 token 还原他人提示 | NDSS 2025 *PROMPTPEEK* §III-A、§IV-A、表 II | [evidence/paper-notes.md](evidence/paper-notes.md) | 原文评估基于 Llama2-13B + 连续批处理 + LPM |
| S2 | vLLM V1 仅在第 0 块（`start_token_idx == 0`）将 `cache_salt` 注入 `extra_keys` 传染整条 SHA-256 链；`sha256` 下 `NONE_HASH` 跨进程固定，`xxhash` 下随机生成防预计算 | `vllm@36a0cca3`：`kv_cache_utils.py#L85-L145`、`#L676-L777`、`docs/design/prefix_caching.md#L1-L105` | [evidence/upstream/vllm/kv_cache_utils.py-salt-and-hash.txt](evidence/upstream/vllm/kv_cache_utils.py-salt-and-hash.txt)、[kv_cache_utils.py-none-hash-seed.txt](evidence/upstream/vllm/kv_cache_utils.py-none-hash-seed.txt) | 核验于 `main` 提交 `36a0cca3`；`cache_salt` 不覆盖模型权重版本 |
| S3 | vLLM Suffix Decoding 语料库默认（`1M` tokens）跨 `cache_salt` 共享；PrefixLM 通过 `prefix-lm:<sha256>:<cache_salt>` 隔离非因果前缀 | `vllm@36a0cca3`：`docs/features/speculative_decoding/suffix.md#L31-L45`、`prefix_lm_scheduler.py#L46-L126`、`kv_events.py#L59-L102` | [evidence/upstream/vllm/docs-suffix-corpus-leak.txt](evidence/upstream/vllm/docs-suffix-corpus-leak.txt)、[prefix_lm_scheduler.py-salt.txt](evidence/upstream/vllm/prefix_lm_scheduler.py-salt.txt)、[kv_events.py-block-stored.txt](evidence/upstream/vllm/kv_events.py-block-stored.txt) | `BlockStored` 事件以 `extra_keys` 暴露未打标 salt，路由器须自行隔离 |
| S4 | SGLang `RadixKey` 在 `child_key_at` 构造 `((extra_key, cache_salt), plain)` 实现前缀树分叉隔离，并将内部匹配 `cache_salt` 与事件 `request_cache_salt` 分离；同域支持节点分裂与引用计数共享 | `sglang@2795198f`：`radix_cache.py#L70-L146`、`#L294-L341`、`#L754-L864`、`common.py#L148-L255` | [evidence/upstream/sglang/radix_cache.py-radix-key.txt](evidence/upstream/sglang/radix_cache.py-radix-key.txt)、[radix_cache.py-child-key-at.txt](evidence/upstream/sglang/radix_cache.py-child-key-at.txt)、[radix_cache.py-match-split-insert.txt](evidence/upstream/sglang/radix_cache.py-match-split-insert.txt) | 核验于 `main` 提交 `2795198f` |
| S5 | Continuum 通过 $\tau^* = \arg\max_\tau \mathcal{P}(\tau,f)(\mathcal{T}\cdot\eta+\mathsf{Prefill\text{-}Reload}(r))-\tau$ 为工具暂停期计算 TTL，并在显存满载时按最晚 `program_id` 到达时间 unpin 打破死锁 | `arXiv:2511.02230v7` §4.1–§4.3、Eq. (1)–(2)、§5.2 | [evidence/paper-notes.md](evidence/paper-notes.md) | 论文原型基于 vLLM 修改；截至 `vllm@36a0cca3` 主线未内置该 TTL 调度器 |
| S6 | CacheBlend 通过滚动多项式哈希非前缀匹配、Re-RoPE 修正及约 `15%` HKVD 选择性重算与层间加载流水线克服局部失效；LMCache 以 `BlendNamespace` 隔离盐值并跳过 MLA／量化组旋转 | `arXiv:2405.16444v2` §4.2–§4.3、§5.1；`LMCache@c44fcd0e`：`api.py#L56-L120`、`blend_index.py#L97-L314`、`reorder.py#L23-L220`、`rope.py#L34-L156` | [evidence/upstream/lmcache/api.py-blend-namespace.txt](evidence/upstream/lmcache/api.py-blend-namespace.txt)、[blend_index.py-matcher.txt](evidence/upstream/lmcache/blend_index.py-matcher.txt)、[reorder.py-plan.txt](evidence/upstream/lmcache/reorder.py-plan.txt)、[rope.py-re-rope.txt](evidence/upstream/lmcache/rope.py-re-rope.txt) | `reorder.plan` 仅适用于对前文顺序不敏感的片段 |
| S7 | IntentKV 以跨轮 `QueryMemory` 评分并通过 Slot-Map 把被剪历史重定向至哨兵死槽 $s^\dagger$（$\mathbf{K}=-10^4\mathbf{1}_D, \mathbf{V}=\mathbf{0}_D$），使 Radix 命中率保持 `20.7%–26.0%`（紧缩基线跌至 `0%–3%`） | `arXiv:2606.09916v1` §3.2–§3.4、Eq. (2)–(7)、§4.2–§4.3 | [evidence/paper-notes.md](evidence/paper-notes.md) | 物理回收须满足三重 Alias-aware 检查，且逻辑长度仍计入序列上限 |

## 源码记录

1. **vLLM（`cache_salt` 块哈希注入、`NONE_HASH` 种子与 Suffix／PrefixLM 边界）**
   - 官方仓库与远端 URL：<https://github.com/vllm-project/vllm.git>
   - 获取时间及 UTC offset：`2026-12-21T11:04:28+08:00`
   - 核验分支与完整 commit SHA：`main` @ `36a0cca3139b5ab33bef39d98b18383c33d7a58c`
   - 固定 commit 永久链接：
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/kv_cache_utils.py#L85-L145>
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/kv_cache_utils.py#L676-L777>
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/v1/core/sched/prefix_lm_scheduler.py#L46-L126>
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/vllm/distributed/kv_events.py#L59-L102>
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/docs/design/prefix_caching.md#L1-L105>
     - <https://github.com/vllm-project/vllm/blob/36a0cca3139b5ab33bef39d98b18383c33d7a58c/docs/features/speculative_decoding/suffix.md#L31-L45>
   - 许可证：Apache-2.0（本地副本：[evidence/upstream/vllm/LICENSE](evidence/upstream/vllm/LICENSE)）。

2. **SGLang（`RadixKey` 盐值命名空间、树节点分裂与引用保护）**
   - 官方仓库与远端 URL：<https://github.com/sgl-project/sglang.git>
   - 获取时间及 UTC offset：`2026-12-21T11:04:28+08:00`
   - 核验分支与完整 commit SHA：`main` @ `2795198f9af80e111a0ad5a24430cda129677272`
   - 固定 commit 永久链接：
     - <https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L70-L146>
     - <https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L294-L341>
     - <https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/radix_cache.py#L754-L864>
     - <https://github.com/sgl-project/sglang/blob/2795198f9af80e111a0ad5a24430cda129677272/python/sglang/srt/mem_cache/common.py#L148-L255>
   - 许可证：Apache-2.0（本地副本：[evidence/upstream/sglang/LICENSE](evidence/upstream/sglang/LICENSE)）。

3. **LMCache（`BlendNamespace`、`BlendIndex` 滚动哈希、`reorder` 与 Re-RoPE 工程实现）**
   - 官方仓库与远端 URL：<https://github.com/LMCache/LMCache.git>
   - 获取时间及 UTC offset：`2026-12-21T11:04:28+08:00`
   - 核验分支与完整 commit SHA：`dev` @ `c44fcd0e04b6fe2448999f4af99262473198df55`
   - 固定 commit 永久链接：
     - <https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/mp_coordinator/api.py#L56-L120>
     - <https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/mp_coordinator/blend_index.py#L97-L314>
     - <https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/reorder.py#L23-L220>
     - <https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/rope.py#L34-L156>
     - <https://github.com/LMCache/LMCache/blob/c44fcd0e04b6fe2448999f4af99262473198df55/lmcache/v1/multiprocess/modules/blend/lookup.py#L128-L162>
   - 许可证：Apache-2.0（本地副本：[evidence/upstream/lmcache/LICENSE](evidence/upstream/lmcache/LICENSE)）。

## 论文记录与阅读笔记

详尽笔记见 [evidence/paper-notes.md](evidence/paper-notes.md)，覆盖 4 篇一手论文：
- NDSS 2025 *PROMPTPEEK*（`10.14722/ndss.2025.241772`）
- CacheBlend（`arXiv:2405.16444v2`）
- Continuum（`arXiv:2511.02230v7`）
- IntentKV（`arXiv:2606.09916v1`）

## 可复现证据

- 元数据：[evidence/upstream/SOURCE_METADATA.json](evidence/upstream/SOURCE_METADATA.json)
- 单元测试（常规与 `-O`）：[evidence/runs/unittest.txt](evidence/runs/unittest.txt)、[evidence/runs/unittest-optimized.txt](evidence/runs/unittest-optimized.txt)
- CPU 实验输出：[evidence/runs/cli.txt](evidence/runs/cli.txt)、[evidence/runs/cpu/results.json](evidence/runs/cpu/results.json)
- 文件校验清单：[evidence/SHA256SUMS](evidence/SHA256SUMS)
