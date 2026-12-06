# Paddle-XLA

**让 [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) 通过 XLA 编译跑在 TPU 上——一个由 XLA/PJRT 驱动的设备后端，目标对标 [torch-xla](https://github.com/pytorch/xla)。**

> 状态：🚧 **规划阶段（Planning）**
>
> 当前仓库用于沉淀可行性调研、架构设计与最小验证代码，尚未形成可用的完整后端。
> 由于 TPU 计算资源稀缺，本项目在短期内的开发进度可能较慢，欢迎关注、讨论与共建。

> **当前支持范围**：仅 Google TPU（经 libtpu / PJRT，本仓库在 TPU v5e-1 上验证）。
> 名字里的 XLA 指技术路线（由编译器驱动），不代表已经支持 GPU / CPU。

## 这是什么

Paddle-XLA 旨在让飞桨（PaddlePaddle）程序可以运行在 Google TPU 上。它参考 torch-xla 的定位：
不是重新实现一个框架，而是为现有框架补上一个由 XLA 编译驱动的设备后端。

"XLA" 和 "TPU" 是层次关系而不是并列选项：**XLA 是编译器（怎么算），TPU 是硬件（在哪算）**。
TPU 的原生编程模型就是 XLA，没有 CUDA 那种可直接复用的手写 kernel 生态，所以"给 TPU 做后端"
在实现上必然等于"接一个 XLA/PJRT 后端"。仓库名指技术路线，设备名（`tpu`）指硬件。

## 技术路线

~~~text
Paddle 程序 (eager / PIR 静态图)
        │
        ▼
PaddleCustomDevice 插件  (device_type = "tpu")
        ├── 设备运行时：内存分配 / H2D-D2H 拷贝 / stream / event / profiler
        └── 算子层：  Paddle OP  ──►  StableHLO / HLO  ──►  PJRT 编译  ──►  TPU 执行
                                                        │
                                                        ▼
                                              libtpu.so (PJRT C API, platform=tpu)
~~~

两条可选的接入路线：

| 路线 | 机制 | 适用 | 特点 |
| --- | --- | --- | --- |
| A. Custom Device（逐算子） | 实现 C ABI 设备接口 + 注册 kernel | eager 与静态图 | 简单、可快速跑通；逐算子编译，性能一般 |
| B. Custom Engine（子图） | PIR 子图交给 XLA 整图编译 | 静态图 / 推理 | 性能正确模型；实现复杂 |

建议先走 A 做 PoC，再逐步过渡到 B。

## 已完成的关键验证（2026-11-27）

- ✅ 原生 C++ 通过 **OpenXLA PJRT C API** 直接驱动 libtpu，在 TPU 上编译并执行 StableHLO，`add` 结果正确。
- ✅ 官方 **paddlepaddle 3.3.1 (cp313)** wheel 自带 custom device 支持，可直接加载自编插件，`get_all_custom_device_type()` 返回 `['tpu']`。
- ✅ 确认 **第一阶段无需修改 Paddle 源码**（详见 references/vendor-analysis.md）。
- ✅ **add / matmul 已在 `paddle.set_device("tpu")` 下端到端跑通**（`poc/xla-plugin/`），结果与 numpy 一致。
- ✅ **算子覆盖**：`add` / `subtract` / `multiply` / `divide`（含 NumPy 广播）/ `relu` / `scale` / `transpose` / `conv1d` / `conv2d`（含 stride/padding/dilation/groups）/ `softmax` / `gelu` / `layer_norm` / `matmul`（含转置、批量维与精度档位）/ `contiguous`。
- ✅ **Custom Engine 子图融合**：子图整块翻译成一张 StableHLO、一次 PJRT Execute；matmul（含批量）、gelu、softmax、layer_norm、pad、concat、slice、split、mean、reshape/squeeze/unsqueeze、cast、conv1d/conv2d 与 max/avg pool（含 bias/relu 的 CNN 块）、sum、scale/floor、greater_than/less_than/equal + where、expand（广播）、exp/abs/sqrt/rsqrt/tanh/neg/log、sigmoid、maximum/minimum/power、两层 MLP（6 算子/1 region）与双输出 region 均与逐算子/numpy 一致，稳态 1.2–2.4x（`tests/test_engine.py`，pytest，2026-12-06）。建组前先试翻译，翻译不出来的子图保持逐算子（不会把 `builtin.group` 留到 `pd_op_to_kernel_pass`）；加宽 cast 走逐算子 kernel。
- ✅ **设备内存常驻**：kernel 之间直接传递 PJRT_Buffer，`add` 端到端 9 → 157 GB/s，2048³ matmul 2.9 → 20.4 TFLOPS。
- ✅ **matmul 精度档位运行时可切换**（`PXLA_MATMUL_PRECISION` / `paddle_xla.set_matmul_precision`）。
- ✅ **MNIST MLP 端到端对齐**：CPU 训练、TPU 推理，准确率均为 0.9448、预测 100% 一致、最大 logit 差 7.6e-06（热态 20 ms / 10000 张）。
- ✅ 裸设备算力已实测：**bf16 139 TFLOPS、int8 349 TOPS、f32(HIGHEST) 28.7 TFLOPS**（详见 benchmarks/）。

原始探针代码见 **poc/pjrt-native/**，最小可加载插件见 **poc/mini-plugin/**，
可用插件见 **poc/xla-plugin/**。

## 用法

设备名是 `tpu`，与 Paddle 其他加速卡后端（`sdaa` / `npu` / `mlu` / `musa` / `intel_gpu`）的命名方式一致。
从 torch-xla 过来的话，`paddle_xla.set_device("xla")` 是 `tpu` 的别名。
后端库默认是 `libtpu.so`，运行时可设 `PXLA_PJRT_LIB=/path/to/libpjrt_xxx.so` 指向其他 PJRT 插件。

~~~python
import paddle
paddle.set_device("tpu")

x = paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]])
y = paddle.matmul(x, x)
print(y.numpy())
~~~

f32 matmul 的精度档位（TPU 矩阵单元原生是 bf16，f32 由多趟模拟）：

~~~python
import paddle_xla                      # poc/xla-plugin/python/paddle_xla.py

paddle_xla.set_matmul_precision("high")   # DEFAULT / HIGH / HIGHEST
with paddle_xla.matmul_precision("default"):
    fast = paddle.matmul(x, y)             # 更快，误差约 1e-3
~~~


## 性能基准

`benchmarks/` 提供与框架无关的 TPU 微基准（直连 PJRT）和 Paddle 端到端基准，
用于算力记录与不同硬件的性价比对比：

~~~bash
bash benchmarks/run_all.sh    # 结果写入 benchmarks/results/<UTC 时间戳>/
~~~

本次（Colab TPU v5e-1）的完整报告见
`benchmarks/results/20261127T1750/report.md`，方法学与比较公式见 `benchmarks/README.md`。

## 仓库结构

~~~text
Paddle-XLA/
├── README.md
├── ROADMAP.md                  # 分阶段计划
├── LICENSE                     # Apache-2.0
├── docs/
│   ├── feasibility-report.md   # 可行性调研报告
│   ├── architecture.md         # 架构设计与组件
│   ├── tpu-programming-model.md# 写给 CUDA 工程师的 TPU/XLA 计算模型
│   ├── case-study-audio-svc.md # 音频项目（SVC/SVS）在 TPU 上的负载调研
│   └── devlog.md               # 逐会话的开发记录（环境/踩坑/决策）
├── poc/
│   ├── pjrt-native/            # 原生 C++ PJRT -> TPU 最小示例
│   ├── mini-plugin/            # 最小可加载 custom device 插件
│   └── xla-plugin/             # tpu 插件
│       ├── pjrt_runtime.*      # PJRT 客户端 / executable 缓存 / 执行
│       ├── device_buffer.*     # 设备内存侧表（PJRT buffer 常驻）
│       ├── hlo.h               # StableHLO 生成
│       ├── precision.*         # matmul 精度档位
│       ├── kernels/            # add / matmul / memcpy
│       ├── python/paddle_xla.py# 精度的 Python 接口（ctypes）
│       └── tests/              # pytest suites (test_ops / test_engine / test_mlp)
├── benchmarks/                 # 算力/带宽/编译开销基准与结果
├── references/
│   ├── upstream.md             # 参考仓库 + 固定 commit
│   └── vendor-analysis.md      # MUSA / Iluvatar / Metax / GCU / SDAA 对比
└── scripts/
    ├── reproduce.sh            # 一键克隆参考仓库（固定 commit）
    └── setup_colab.sh          # 重建 Colab 开发环境（装 paddle + 编译 + 跑 PoC）
~~~

## 快速验证（需要一台 TPU 机器）

原生 PJRT 示例：

~~~bash
cd poc/pjrt-native
bash build.sh          # 自动定位 libtpu 并编译
./probe                # 期望输出 RESULT add: [11.0, 22.0, 33.0, 44.0]
./meminfo              # 打印设备显存上限与占用（TPU HBM）
~~~

最小插件加载验证：

~~~bash
cd poc/mini-plugin
PADDLE_INC=/path/to/site-packages/paddle/include bash build.sh
CUSTOM_DEVICE_ROOT=$(pwd) python load_check.py
# 期望输出 custom device types: ['tpu']
~~~

插件端到端验证：

~~~bash
bash poc/xla-plugin/build.sh
# 本地 CI：flake8 + HLO 单测 + 编译插件 + pytest（需要 TPU）
bash scripts/ci.sh

# 只跑测试（插件已编译好时）
cd poc/xla-plugin && CUSTOM_DEVICE_ROOT=$(pwd) python3 -m pytest tests -q
# 期望输出 RESULT: PASS
~~~

## Hello world：MNIST，nn.Layer + to_static，逐算子 vs 全图融合

一个脚本走完整条现代路线：`nn.Layer` 组网 → `paddle.jit.to_static(full_graph=True)`
得到静态图（CPU 上用同一张图训练）→ 把权重搬到 TPU，同一张图再跑两遍：六个逐算子
kernel，或整图一张 StableHLO。没有 `paddle.static.Executor`，也没有手搓静态 Program。

~~~bash
cd poc/xla-plugin
CUSTOM_DEVICE_ROOT=$(pwd) python3 examples/mnist_end_to_end.py
~~~

本容器实测（v5e-1 单芯片，20000 张训练 / 10000 张测试，784-128-10 MLP + softmax，
batch 1000，f32 对 f32；CPU 为 Colab 的 24 核 vCPU）：

| 路径 | 准确率 | ms/1000 张 | 相对 CPU |
| --- | --- | --- | --- |
| CPU dygraph | 0.9448 | 7.86 | 1.00x |
| CPU to_static | 0.9448 | 7.95 | ~1.0x |
| TPU 逐算子（6 个 kernel） | 0.9448 | 1.69 | **4.6x** |
| TPU 全图融合（1 个 region） | 0.9448 | 0.52 | **15x** |

`python3 examples/bench_paths.py` 复现这张表（纯前向；TPU 结果留在设备上，`numpy()`
回拷约 +0.2 ms，计入回拷后分别是 4.2x / 10.4x）。融合本身比逐算子再快约 3x。

融合是把 `matmul → add → relu → matmul → add → softmax` 整块翻成一张 2048 字节的
StableHLO、一次 PJRT Execute；两条 TPU 路径的概率逐元素完全相同（max diff 0），
预测一致率 1.000000。脚本最后会用 ASCII 画出三张测试图与预测结果。

两个和写法相关的点：`to_static` 必须 `full_graph=True`，否则它保留 dygraph 回退路径、
引擎 pass 根本不会跑；`forward` 返回 logits（`CrossEntropyLoss` 要 logits），推理时再套
一层 softmax，那一层同样会进融合区。

## 为什么不像 GPU 厂商那样 fork Paddle？

MUSA / Iluvatar / Metax 等 GPU 后端会 patch Paddle 源码，因为它们的目的是复用 Paddle 现成的 CUDA/GPU 内核生态（cudnn、cublas、phi/kernels/gpu 等）。

TPU 不是 GPU，不存在可复用的 CUDA 内核；XLA/TPU 是编译型设备，天然适合通过官方 custom device / custom engine 插件机制接入。因此本项目优先保持**上游零侵入**，只有在确有需要时才引入最小 patch。详见 references/vendor-analysis.md。

## 参考

- torch-xla: https://github.com/pytorch/xla
- PaddleCustomDevice: https://github.com/PaddlePaddle/PaddleCustomDevice
- OpenXLA / PJRT C API: https://github.com/openxla/xla/tree/main/xla/pjrt/c
- 参考后端与固定 commit 见 references/upstream.md

## License

Apache License 2.0，详见 LICENSE。
