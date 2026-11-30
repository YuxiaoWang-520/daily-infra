# 官方文档阅读笔记

检索与访问日期：2026-11-30，Asia/Shanghai。Parallel 连接返回免费额度 429，随后使用现有网页工具检索并读取下列官方页面；没有更改认证或应用配置。[检索元数据](web-research.json)

## AdamW（PyTorch 2.15）

[固定版本 API](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)

实际读取算法公式、参数说明、foreach／fused 选项及 state_dict 相关说明。核心机制由 Git 固定源码和本地实验交叉支持，不只靠网页摘要。

- 官方公式的衰减为 lr*weight_decay；自适应部分的 epsilon 位于修正后二阶矩平方根之外。
- 普通类的状态初始化由源码决定，不能从 autocast 或模型前向 dtype 猜测；本次实际观察 CPU FP32／BF16 参数对应的 moments。
- foreach 的 Tensor list 中间结果可能额外占约参数载荷量级的峰值内存；本篇只引用机制，没有运行后端性能比较，也没有把它当所有配置的精确峰值。
- foreach／fused 的默认选路依赖实现和设备；本次显式关闭二者。

## zero_grad（PyTorch 2.15）

[固定版本 API](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)

实际读取 set_to_none 的三条行为差异。None 与零梯度会让优化器有不同更新语义；清零已有梯度并不为缺失梯度创建 Tensor。直接源码和 zero_grad_probe 使这一结论在本文普通 AdamW 范围内可验证。

## functional AdamW（PyTorch 2.15）

[固定版本接口](https://docs.pytorch.org/docs/2.15/generated/torch.optim.adamw.adamw_function.html)

页面说明显式 fused=True 的 CUDA 路径可支持 FP32 参数／梯度和 BF16 moments。本文仅记录存在该特定能力，不运行 CUDA，也不将它等同于普通类 zeros_like 的默认初始化。相同说明在本次 adamw.py 的末尾 docstring 中有固定源码证据。

## 版本边界

main b092b64cfdac8860cb1979526c38b3e61e0cc797 与稳定 v2.15.0 tag31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457 的 adamw.py／adam.py 全文件相同；optimizer.py 全文件不同。安装包 build d0f2af8b66b20da4baa50644c0cd3f887a2eae2e 单独记录，没有把其 CPU 测试称为主分支重编译验收。

只归档本人的阅读归纳和定位，不镜像整页文档。
