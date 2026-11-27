# 厂商后端对比：为什么要不要 patch Paddle

调研了以下后端，关键结论：**是否 patch Paddle 取决于设备类型，而不是 Paddle 的硬性要求。**

| 后端 | 改 Paddle 源码 | 做法 | 动机 |
| --- | --- | --- | --- |
| Paddle-MUSA | 是 | WITH_MUSA=ON + .hackdiff 文本替换（PADDLE_WITH_CUDA→PADDLE_WITH_MUSA、cublas→mublas） | 复用 Paddle 的 CUDA/GPU 内核生态 |
| Paddle-iluvatar | 是 | WITH_COREX=ON + paddle-corex.patch（约 47 文件，集中在 phi/backends/gpu、phi/kernels/gpu、eigen） | 走 CUDA-like GPU 路径 |
| Paddle-Metax | 是 | paddle.patch（约 23 个 GPU kernel 文件） | 同上 |
| Paddle-GCU | 否（图引擎在插件内） | 插件内 custom_engine + passes | 走硬件图引擎接入 |
| Paddle-sdaa（用户实现） | 否 | 纯 custom-device 插件 + 包内 Python patch | 上游零侵入 |

## 结论

- GPU 系厂商 patch Paddle，是为了把自家加速卡伪装成 GPU、蹭现成的 cudnn/cublas/phi gpu 内核。
- TPU 没有 CUDA 内核可蹭；XLA/TPU 是编译型设备，走官方 custom device / custom engine 插件即可。
- 因此 Paddle-XLA 第一阶段坚持**上游零侵入**；只有当某个能力无法通过插件钩子表达时，才引入最小、可复现的 patch（参考 Paddle-sdaa 的 patch 策略）。
