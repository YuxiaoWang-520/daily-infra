# 从一次更新到实际状态的源码路线

官方仓库 pytorch/pytorch，固定 main b092b64cfdac8860cb1979526c38b3e61e0cc797。片段位置、原文件与片段 SHA256、完整 permalink 见 [source-manifest.json](source-manifest.json)。

1. torch/optim/adamw.py L20—56：AdamW 继承 Adam，构造时固定 decoupled_weight_decay=True；载入状态时保留其语义。
2. torch/optim/adam.py L140—191：_init_group 过滤 grad=None，延迟创建 step、exp_avg、exp_avg_sq，AMSGrad 另存 max_exp_avg_sq。两个基本 moments 使用 zeros_like(p)，普通 capturable／fused 关闭时 step 放 CPU。
3. L216—273：step 按参数组收集实际有梯度的参数和状态，调用 functional adam。当前梯度值为零不影响该参数被选入。
4. L930—966：根据 foreach、fused、支持条件选择单 Tensor／多 Tensor／融合路径。本篇真实实验显式 False／False，使用单 Tensor。
5. L393—430：每个参与参数推进 step；解耦分支直接乘参数衰减因子，否则先向梯度加参数惩罚项。g 已是上游反向得到的梯度，不在衰减后重算。
6. L453—478：lerp_ 对应 m 的加权平均；mul_ 加 addcmul_ 对应 v 的平方统计。v 不是 m 的平方。
7. L530—547：普通路径取出 step 数值，算两项偏差修正，sqrt 后加 eps，再 addcdiv_ 更新。源代码运算次序与纯 Python 公式可能有舍入差异，本文以容差对照。
8. torch/optim/optimizer.py L1109—1156：zero_grad 只处理已有 grad；set_to_none True 直接设 None，False 对已有 Tensor 清零。
9. optimizer.py L272—282：foreach 的中间 Tensor list 峰值内存说明；没有 GPU 测量，不外推精确开销。
10. adamw.py 末尾的 functional docstring：特定 CUDA fused 路径可支持 FP32 参数／梯度与 BF16 moments。实际末尾行号由归档清单给出，不与普通类初始化混同。

本次实际 fetch，使用 git show 读取固定对象，没有切换或重置缓存 checkout。adamw.py 和 adam.py 在稳定 tag 与 main 全文件字节一致，optimizer.py 不同；不将整个 PyTorch 版本混为同一构建。

## 许可与自己的证据

10 个必要片段保留原始字节，附完整官方 LICENSE。没有发布整个源码仓库、缓存、内部代码或生产数据。图为自行编写的 Mermaid，输入为固定合成标量。纸面内存是明确 dtype 假设的逻辑载荷，真实 CPU Tensor 清单单独记录。
