# 参考仓库（fixed commits）

以下 commit 为本仓库调研时的版本，用于复现。运行 scripts/reproduce.sh 可自动拉取。

| 仓库 | 用途 | Commit |
| --- | --- | --- |
| https://github.com/PaddlePaddle/PaddleCustomDevice | 官方 custom device 插件框架；custom_cpu 最小参考；Guides/pir_plugin_subgraph.md | d0e25eef753eadf23a2ab4a5d90de4fcca123c74 |
| https://github.com/pytorch/xla | torch-xla，PJRT 使用与分段编译参考 | 1e110020e22b2c342a083c64fbc376f333fd1fbf |
| https://github.com/MooreThreads/paddle_musa | MUSA 后端；.hackdiff 文本替换思路 | 607ef3c045a88d0cda868771c91e862c052be0da |
| https://github.com/PaddlePaddle/Paddle-iluvatar | Iluvatar/COREX 后端；paddle-corex.patch | 1700c26618e08a0e5f3f0c0225607e4a2dde0dcb |
| https://github.com/PlumBlossomMaid/Paddle-sdaa | 纯 custom-device 插件范例（无源码 patch） | f5ac9de13a054cdcc72edc8c2cc3b382c5d7a968 |

## 环境版本（调研时）

- TPU: v5e-1（单芯片）
- libtpu: 0.0.50（PJRT API 0.116）
- jax / jaxlib: 0.11.2
- torch: 2.14.1+cpu；torch_tpu: 0.2.0（PyTorch 原生 TPU 后端，可作为参考）
- paddlepaddle wheel: 3.3.1 (cp313)
- Python: 3.13；gcc 13.3；cmake 3.28
