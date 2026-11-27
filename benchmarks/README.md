# 性能基准（Benchmarks）

本目录用于回答两个问题：

1. 这台 TPU（或其他设备）在这个环境里**实际**能跑多少算力、多少带宽；
2. 不同硬件的**性价比**如何比较（同样的指标、同样的口径）。

设计原则：**测的是设备，不是框架**。`pjrt_bench` 直接走 PJRT C API，
不经过 Paddle/JAX，因此换到别的设备只需换后端库；`paddle_e2e.py` 再单独
量出"Paddle 插件路径"相对裸设备的额外开销。

## 目录

~~~text
benchmarks/
├── pjrt_bench.cc      # 直连 PJRT 的微基准：matmul / elementwise / 拷贝 / 编译 / 调度
├── paddle_e2e.py      # 经 Paddle eager + tpu 插件的端到端基准
├── collect_env.py     # 环境快照（CPU/RAM/OS/libtpu/版本/TPU 环境变量）
├── run_all.sh         # 一键跑全套，结果写入 results/<UTC 时间戳>/
├── build.sh           # 编译 pjrt_bench
└── results/
    └── <tag>/         # env.json + pjrt_bench.json + pjrt_bench.log + paddle_e2e.json + report.md
~~~

## 运行

~~~bash
# 全套（约 3~5 分钟，含 XLA 编译）
bash benchmarks/run_all.sh

# 只跑裸设备基准
bash benchmarks/build.sh && ./benchmarks/build/pjrt_bench --json /tmp/out.json

# 只跑 Paddle 端到端（需先编译插件）
bash poc/xla-plugin/build.sh
CUSTOM_DEVICE_ROOT=$PWD/poc/xla-plugin python3 benchmarks/paddle_e2e.py
~~~

## 指标定义

| 指标 | 定义 | 说明 |
| --- | --- | --- |
| `matmul_*` TFLOPS | `2*M*N*K / 单次执行时间` | 输入/输出常驻设备，只计执行，不含上传下载；best-of-3 |
| `*_precision` | StableHLO `dot_general` 的 `precision` 属性 | `DEFAULT`/`HIGH`/`HIGHEST` 直接影响精度与速度 |
| `*_relerr` | 与 float64 参考值的相对误差（取 `[0][0]` 单元） | 用来量化"降精度换速度"的代价 |
| `*_compile` | 首次 `PJRT_Client_Compile` 的耗时 | XLA 后端必须关注的成本；缓存后为 0 |
| `elementwise_add_bw` | `3 * 张量字节 / 时间`（读 2 写 1） | 代表 HBM 有效带宽 |
| `copy_h2d` / `copy_d2h` | `BufferFromHostBuffer` / `ToHostBuffer` 吞吐 | 代表主机↔设备通路 |
| `op_roundtrip_overhead` | 小算子 `上传+执行+下载` 的单次耗时 | eager 逐算子后端的固定开销 |
| `paddle_*` | 与上面对应，但经过 Paddle eager + 插件 | 与裸设备对比可得到框架/插件开销 |

## 口径与已知偏差

- **单芯片**：本环境是 TPU v5e-1（1 chip），没有测多芯片 / 集合通信 / 网络。
- **取最优值**：每项 warm-up 后取 N 次中的最好成绩，反映"设备上限"而非长期均值；
  跨次运行有 ~5% 波动（见同目录多次结果）。
- **不含编译**：`matmul_*` 的 TFLOPS 不含首次编译；`*_compile` 单独记录。
- **主机是虚拟化的**：H2D/D2H 受 Colab 主机 PCIe/虚拟化影响，不代表 TPU 机器满配表现。
- **未做功耗/降频观测**：长时间稳定性、热降频需要更长压测。
- **精度**：`relerr` 只取一个元素，量级判断够用，不是全张量误差分布。

## 性价比比较怎么做

同一张表里放"实测值"和"价格"，不要用厂商峰值直接除价格。建议：

1. 每台机器跑同一套 `pjrt_bench`（GPU 机器用对应后端/CUDA 版基准），得到
   `bf16 TFLOPS`、`int8 TOPS`、`HBM GB/s`、`H2D/D2H GB/s`、`compile ms`；
2. 记录计费口径（按小时 / 按秒 / 包月 / 免费额度），换算成 **$/小时**；
3. 用下面两个公式算单位成本，再按你的负载权重加权。

~~~text
单位算力成本      = 价格($/小时) / (实测 TFLOPS × 3600)      # $/TFLOP
单位带宽成本      = 价格($/小时) / (实测 GB/s  × 3600)      # $/GB
每美元每小时算力  = 实测 TFLOPS × 3600 / 价格($/小时)        # TFLOP/$
~~~

表格模板：

| 硬件 | 计费 $/h | bf16 TFLOPS | int8 TOPS | HBM GB/s | H2D GB/s | 编译(4096³) ms | $/TFLOP | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TPU v5e-1（本次） | 待填 | 139.2 | 348.6(8192³) | 543 | 21.0 | 802 | 待填 | 单芯片 |
| （其他设备） | | | | | | | | |

注意：

- **峰值 ≠ 可用**：真实负载还受编译开销、逐算子调度、内存容量、通信限制影响。
  端到端请用 `paddle_e2e.py` 或你们自己的模型跑。
- **计费口径差异大**：Colab 免费额度、spot 实例、包年包月、按秒计费的"名义价格"
  不可直接比，建议统一折算到 $/小时并注明是否可抢占。
- **精度选择会改变结论**：f32 `HIGHEST` 只有 `DEFAULT` 的约 1/5 吞吐，
  比较时务必写明用的是哪档精度。

## 加一个新设备

`pjrt_bench.cc` 只依赖 `pjrt_c_api.h` 与后端的 `GetPjrtApi()`：

- TPU：`-l:libtpu.so`（本目录 `build.sh` 的做法）；
- 其他 PJRT 后端：把 `build.sh` 里的 `-L/-l` 换成对应插件库即可。

编译选项 `kCompileOptions` 是手写的 `CompileOptionsProto` 字节
（`num_replicas=1, num_partitions=1`），换设备后如报错，用
`protoc --encode` 重新生成更稳妥。

## 验收标准（跨框架）

`cross_framework.py` 用同一份 MNIST 数据、同一组权重（torch CPU 训练）、同一循环结构，
分别在 torch-cpu、torch-tpu（PyTorch 原生 TPU 后端）、paddle-tpu（本插件）上跑，
输出精度与 warm 延迟。每个后端各起一个进程（两个 PJRT 客户端不能共存）。

~~~bash
python3 benchmarks/cross_framework.py --gate --json benchmarks/results/cross_framework.json
~~~

**精度门（硬性）**：

- `|acc - acc_torch_cpu| < 1e-3`
- 预测一致率 `> 99.9%`
- `max |logit - logit_torch_cpu| < 1e-2`

**性能门（分阶段）**：

- Phase 1（逐算子后端）：warm 不慢于 torch-tpu，且相对上次基线不回退；
- Phase 3（Custom Engine 之后）：warm ≤ torch-tpu 的 1.1 倍，作为硬门槛。

**必须注明精度档位**：本插件默认 `HIGHEST`（f32 等价）；torch-tpu 的 f32 matmul 默认是
bf16（实测与 CPU 最大差 2.7e-02）。不对齐档位谈性能没有意义——bf16 和 bf16x3 的成本差 4.8 倍。

2026-11-27 实测（10000 张测试图）：

| backend | acc | max\|Δlogit\| vs cpu | 预测一致 | cold ms | warm ms |
| --- | --- | --- | --- | --- | --- |
| torch-cpu | 0.9305 | 0 | 1.0000 | 8.1 | 8.1 |
| torch-tpu | 0.9303 | 2.7e-02 | 0.9997 | 750.8 | 129.5 |
| paddle-tpu | 0.9305 | 3.8e-06 | 1.0000 | 869.1 | 28.9 |

注意：单算子微基准里我们比 torch-tpu 慢（0.29 ms vs 0.12 ms，`matmul 1000x784x128`），
但在带 H2D/D2H 的真实循环里反而快 4.5 倍——torch-tpu 的 lazy 图在每批 `to(device)`/`cpu()`
时开销更大。**结论要基于完整循环，而不是单算子。**
