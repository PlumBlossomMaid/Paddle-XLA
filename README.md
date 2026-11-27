# Paddle-XLA

**为 [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) 提供 XLA / TPU 后端。目标对标 [torch-xla](https://github.com/pytorch/xla)。**

> 状态：🚧 **规划阶段（Planning）**
>
> 当前仓库用于沉淀可行性调研、架构设计与最小验证代码，尚未形成可用的完整后端。
> 由于 TPU 计算资源稀缺，本项目在短期内的开发进度可能较慢，欢迎关注、讨论与共建。

## 这是什么

Paddle-XLA 旨在让飞桨（PaddlePaddle）程序可以运行在 Google TPU 等 XLA 设备上。它参考 torch-xla 的定位：不是重新实现一个框架，而是为现有框架补上一个由 XLA 编译驱动的设备后端。

## 技术路线

~~~text
Paddle 程序 (eager / PIR 静态图)
        │
        ▼
PaddleCustomDevice 插件  (device_type = "custom_tpu")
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
- ✅ 官方 **paddlepaddle 3.3.1 (cp313)** wheel 自带 custom device 支持，可直接加载自编插件，`get_all_custom_device_type()` 返回 `['custom_tpu']`。
- ✅ 确认 **第一阶段无需修改 Paddle 源码**（详见 references/vendor-analysis.md）。
- ✅ **add / matmul 已在 `paddle.set_device("custom_tpu")` 下端到端跑通**（`poc/xla-plugin/`），结果与 numpy 一致。
- ✅ 裸设备算力已实测：**bf16 139 TFLOPS、int8 349 TOPS、f32(HIGHEST) 28.7 TFLOPS**（详见 benchmarks/）。

原始探针代码见 **poc/pjrt-native/**，最小可加载插件见 **poc/mini-plugin/**，
可用插件见 **poc/xla-plugin/**。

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
│   └── devlog.md               # 逐会话的开发记录（环境/踩坑/决策）
├── poc/
│   ├── pjrt-native/            # 原生 C++ PJRT -> TPU 最小示例
│   ├── mini-plugin/            # 最小可加载 custom device 插件
│   └── xla-plugin/             # custom_tpu 插件：runtime + add/matmul kernel + 测试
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
~~~

最小插件加载验证：

~~~bash
cd poc/mini-plugin
PADDLE_INC=/path/to/site-packages/paddle/include bash build.sh
CUSTOM_DEVICE_ROOT=$(pwd) python load_check.py
# 期望输出 custom device types: ['custom_tpu']
~~~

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
