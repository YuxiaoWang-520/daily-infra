# 第 14.01 节代码练习入口

本目录提供与 [正文](../README.md) 配套的两道 CPU 可运行代码练习，无需 GPU 集群或 RDMA 硬件即可在 PyTorch CPU 环境中复现动态分辨率网格对齐、`2×2` 宏块重排与 `cu_seqlens` 打包、Chunked Prefill 占位符切片与前缀哈希防碰撞保护，以及 `EncoderCacheManager` 引用计数调度与 EPD 三阶段解耦仿真。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [exercises.py](exercises.py) | 起始数据类与待实现接口（含 `NotImplementedError` 占位） |
| [answers.py](answers.py) | 完整参考实现 |
| [test_answers.py](test_answers.py) | 单元测试套件，验证分辨率取整、宏块重排、切片融合、前缀哈希与 EPD 建模 |
| [run_answers.py](run_answers.py) | CLI 演示脚本，导出 JSON 结果至 `--output-dir/results.json` |
| [.ruff.toml](.ruff.toml) | 本节局部 Ruff 检查与排序规则 |

## 练习一：动态分辨率 `2×2` 宏块打包、Chunked Prefill 切片与前缀防碰撞哈希

### 目标
1. 实现 `compute_dynamic_grid_and_tokens`：复现 Qwen2-VL 的 `factor = patch_size * spatial_merge_size` 对齐与 `[min_pixels, max_pixels]` 面积裁剪，返回 `(grid_h, grid_w, merged_tokens)`。
2. 实现 `pack_patches_and_build_cu_seqlens`：把变长二维 patch 网格重排为空间 `2×2` 邻域连续的序列并生成变长注意力边界 `cu_seqlens`。
3. 实现 `gather_chunked_mm_embeddings` 与 `compute_mm_prefix_block_hashes`：在跨图像切块的 Chunked Prefill 边界下按 `is_embed` 掩码精准替换嵌入，并在 Prefix Cache 块哈希中混入 `("mm", mm_hash, rel_offset)`。

### 验收条件
- `224×224` 映射为 `(16, 16, 64)`；`4×4` 网格打包后 `.view(-1, 4)[0]` 为 `[0, 1, 10, 11]` 而非行主序 `[0, 1, 2, 3]`。
- 跨占位符切分的两个 Prefill chunk 能准确保留首尾特殊 token 的文本嵌入并拼合中间视觉嵌入；相同 `<|image_pad|>` token ID 但不同 `mm_hash` 或偏移的块产生不同前缀哈希。

## 练习二：`EncoderCacheManager` 调度回退与共置 vs EPD 分离建模

### 目标
1. 实现 `EncoderCacheSimulator` 与 `schedule_step_with_encoder_budget`：复现多引用去重 Pin 锁、FIFO 驱逐与 `disable_chunked_mm_input=True` 时的 `num_new_tokens` 边界回退。
2. 实现 `simulate_colocated_vs_epd`：对比共置（E+PD）与 EPD 分离（单编码 Worker 与 4-Worker IRP）在 Prefill 可用 KV 容量、Decode ITL 尖峰与 TTFT 上的差异。

### 验收条件
- 同一请求内重复出现的图像只占用一份缓存槽位，且必须等全部引用释放后才进入 `freeable`。
- 剩余 `encoder_compute_budget` 不足整张图像时，调度器回退到图像起点之前；EPD 分离提升 Prefill 可用 KV 容量并消除 Decode ITL 尖峰，多 Worker IRP 进一步压低多图请求 TTFT。

## 本地运行与验收命令

在仓库根目录执行（使用已有 `ai-infra` Python 环境，不写字节码）：

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -m unittest discover -s wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code -p "test_*.py" -v

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  -O -m unittest discover -s wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code -p "test_*.py" -v

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff check \
  wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/ruff format --check \
  wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code

/Users/wangyuxiao/miniforge3/envs/ai-infra/bin/mypy --strict --ignore-missing-imports \
  wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code

PYTHONDONTWRITEBYTECODE=1 /Users/wangyuxiao/miniforge3/envs/ai-infra/bin/python3 \
  wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/code/run_answers.py \
  --output-dir wiki/14-multimodal-and-vlm-systems/01-vlm-inference-pipeline-and-epd/evidence/runs/cpu
```
