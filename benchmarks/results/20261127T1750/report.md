# TPU v5e-1 算力与环境实测报告

采集时间：2026-11-27T17:40Z　运行环境：Google Colab TPU 运行时（预付费/免费额度，非按小时计费）
原始数据：同目录 `env.json`、`pjrt_bench.json`、`paddle_e2e.json`

## 0. 结论摘要

| 项目 | 实测 | 说明 |
| --- | --- | --- |
| bf16 矩阵乘（4096³） | **139.2 TFLOPS** | 与 fp16（138.1）基本一致 |
| int8 矩阵乘（8192³） | **348.6 TOPS** | 输出 i32 |
| f32 矩阵乘（4096³, `precision=HIGHEST`） | **28.7 TFLOPS** | 相对误差 8.9e-8，基本等于 f32 |
| f32 矩阵乘（`DEFAULT`） | **137.7 TFLOPS** | 相对误差 5.9e-5（TPU 默认降 bf16） |
| HBM 有效带宽（add，256 MB/张量） | **543 GB/s** | 3 条流（读 2 写 1） |
| 主机→设备（H2D） | **21.0 GB/s** | 256 MiB |
| 设备→主机（D2H） | **7.7 GB/s** | 256 MiB，明显慢于 H2D |
| 首个算子编译 | **193 ms**（add，1024 元素） | 4096³ matmul 需 0.6~6.1 s |
| 小算子单次往返 | **0.33~0.41 ms** | 上传+执行+下载，逐算子后端的固定成本 |

三个对项目有直接影响的发现：

1. **精度档位是数量级差异**：`DEFAULT`(137.7) → `HIGH`(55.6) → `HIGHEST`(28.7)，
   吞吐差 4.8 倍，编译时间差 10 倍。TPU 默认把 f32 点积降成 bf16，所以
   "Paddle 用户要的 f32"在 TPU 上必须显式付代价。
2. **D2H 带宽只有 H2D 的 1/2.7**（7.7 vs 21.0 GB/s）。Phase 1 的"主机暂存 +
   每算子往返"模型因此被下行拷贝卡住，端到端只有裸设备算力的 ~10%。
3. **逐算子调度成本 ~0.4 ms/op**，与算子大小无关。小算子密集的模型在
   Route A（逐算子 Custom Device）上不可能跑快，必须尽早转 Route B。

## 1. 环境明细

### 1.1 硬件

| 项目 | 值 |
| --- | --- |
| TPU | `TPU_ACCELERATOR_TYPE=v5e-1`，PJRT `platform=tpu`，`num_devices=1`（单芯片） |
| TPU 拓扑环境变量 | `TPU_HOST_BOUNDS=1,1,1`，`TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`，`TPU_WORKER_ID=0` |
| 主机 CPU | AMD EPYC 7B13，24 逻辑核 |
| 主机内存 | 48,178 MiB（采集时可用 44,621 MiB） |
| 磁盘 | 223.6 GB 可用（overlay） |
| GPU | 无（`COLAB_GPU` 为空，无 `nvidia-smi`） |

### 1.2 软件

| 项目 | 值 |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS，kernel 6.6.159+，glibc 2.39 |
| Python | 3.13.18 |
| 编译器 | gcc/g++ 13.3.0，cmake 3.28.3 |
| libtpu | 0.0.50（`libtpu.so` 602 MiB） |
| PJRT API | 0.116（`struct_size=1144`） |
| Paddle | 3.3.1（cp313 wheel，`PADDLE_WITH_CUSTOM_DEVICE=ON`） |
| numpy | 2.4.6 |
| jax / jaxlib | 0.11.2 / 0.11.2（未参与本次基准） |
| torch | 2.14.1+cpu（未参与本次基准） |
| Colab 镜像 | `release-colab-external-images_20261118-060058_RC00` |

## 2. 裸设备算力（直连 PJRT，不经过 Paddle）

矩阵乘 4096×4096×4096（8192³ for int8），warm-up 后 3 次取最优，不含编译：

| 用例 | 吞吐 | 单次耗时 | 首次编译 | 相对误差（vs f64） |
| --- | --- | --- | --- | --- |
| f32 `precision=DEFAULT` | 137.7 TFLOPS | 1.00 ms | 581 ms | 5.9e-5 |
| f32 `precision=HIGH` | 55.6 TFLOPS | 2.47 ms | 2.34 s | 9.3e-6 |
| f32 `precision=HIGHEST` | 28.7 TFLOPS | 4.78 ms | 6.10 s | 8.9e-8 |
| bf16 | 139.2 TFLOPS | 0.99 ms | 802 ms | — |
| f16 | 138.1 TFLOPS | 1.00 ms | 667 ms | — |
| int8 → i32（8192³） | 348.6 TOPS | 3.15 ms | 863 ms | 精确（整型） |

与常被引用的 v5e 规格对照（**厂商口径，本环境未验证**：bf16 197 TFLOPS、
int8 394 TOPS、HBM 819 GB/s）：

| 指标 | 实测 | 厂商口径 | 达到比例 |
| --- | --- | --- | --- |
| bf16 | 139.2 TFLOPS | 197 TFLOPS | ~71% |
| int8 | 348.6 TOPS | 394 TOPS | ~88% |
| HBM | 543 GB/s | 819 GB/s | ~66% |

> 71% 的 bf16 达成率是 4096³ 单算子 + best-of-3 的正常水平；更大的矩阵、更长的
> 连续执行会略高。int8 更接近峰值，说明矩阵单元本身没被喂不饱，瓶颈在调度/数据搬运。

## 3. 内存与拷贝带宽

| 用例 | 带宽 | 耗时 |
| --- | --- | --- |
| f32 add，16 MB/张量（48 MB 流量） | 168.7 GB/s | 0.30 ms |
| f32 add，64 MB/张量（192 MB 流量） | 362.3 GB/s | 0.56 ms |
| f32 add，256 MB/张量（768 MB 流量） | 543.0 GB/s | 1.48 ms |
| H2D，256 MiB | 21.0 GB/s | 12.8 ms |
| D2H，256 MiB | 7.7 GB/s | 34.8 ms |

带宽随张量变大而上升 → 小算子被启动开销支配；512 MB 流量时才接近 HBM 上限的 2/3。
H2D/D2H 是主机通路（Colab 虚拟化主机），与 TPU 的 HBM 带宽不是一个量级。

## 4. 编译与调度开销

| 项目 | 耗时 |
| --- | --- |
| 首次编译 add[1024] f32 | 193 ms |
| 首次编译 matmul 4096³ f32 `DEFAULT` | 581 ms |
| 首次编译 matmul 4096³ f32 `HIGH` | 2.34 s |
| 首次编译 matmul 4096³ f32 `HIGHEST` | 6.10 s |
| 首次编译 matmul 8192³ int8 | 863 ms |
| 小算子完整往返（add[1024]，h2d+exec+d2h） | 334~409 µs/op |

`HIGHEST` 的 6 秒编译不是笔误：3 倍精度的 f32 模拟要展开成多趟 bf16 计算，
编译期优化也跟着变重。对"每次形状变化都重编译"的 eager 后端，这是致命成本；
本项目的 executable 缓存（按 HLO 文本）是必需的，不是优化。

## 5. Paddle 插件端到端（custom_tpu）

同一台机器，经 `paddle.set_device("custom_tpu")` + Phase 1 插件：

| 用例 | 吞吐 | 单次耗时 | 首次调用（含编译） |
| --- | --- | --- | --- |
| add f32，1024 元素 | — | 420 µs/op | 193 ms |
| add f32，4 MB/张量 | 7.6 GB/s | 1.65 ms | — |
| add f32，16 MB/张量 | 9.1 GB/s | 5.56 ms | — |
| matmul f32 512³ | 0.36 TFLOPS | 0.76 ms | 421 ms |
| matmul f32 1024³ | 1.17 TFLOPS | 1.83 ms | 1.07 s |
| matmul f32 2048³ | 2.86 TFLOPS | 6.01 ms | 3.55 s |
| H2D，16 MiB | 21.9 GB/s | — | — |

**为什么端到端只有裸设备的 ~10%**（以 2048³ 为例）：

| 组成 | 估算 |
| --- | --- |
| TPU 计算（28.7 TFLOPS） | 0.60 ms |
| 上传 2 个 16.8 MB 输入 @21 GB/s | 1.60 ms |
| 下载 16.8 MB 输出 @7.7 GB/s | 2.18 ms |
| Paddle 调度 + 插件开销 | ~1.6 ms |
| 合计（实测 6.01 ms） | 6.0 ms |

结论：Phase 1 的"主机暂存 + 每算子往返"是当前性能天花板，**不是 TPU 的问题**。
要拿到 20+ TFLOPS，必须让数据留在设备上（Phase 1 step 2 的 PJRT buffer 分配器），
要消除逐算子开销，必须走 Custom Engine 子图编译（Phase 3）。

## 6. 性价比比较（模板 + 算法）

先明确口径，再填价格。下面用"假设 1.00 $/小时"演示算法，**该价格是示例，不是实际报价**。

~~~text
单位算力成本     = 价格($/h) / (TFLOPS × 3600)        # $/TFLOP
单位带宽成本     = 价格($/h) / (GB/s  × 3600)         # $/GB
每小时每美元算力 = TFLOPS × 3600 / 价格($/h)          # TFLOP/$
~~~

| 硬件 | 计费 $/h | bf16 TFLOPS | int8 TOPS | HBM GB/s | H2D GB/s | 编译 4096³ ms | $/TFLOP | $/GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TPU v5e-1（本次实测） | 待填 | 139.2 | 348.6 | 543.0 | 21.0 | 802 | 待填 | 待填 |
| （对比设备 A） | | | | | | | | |
| （对比设备 B） | | | | | | | | |

示例（假设 1.00 $/h）：`$/TFLOP = 1 / (139.2 × 3600) ≈ 2.0e-6`，
即每美元每小时约 501 TFLOP 的 bf16 峰值算力。

比较时请务必注明：

- **计费口径**：Colab 免费额度 / 订阅 / spot / 包月差异巨大，必须折算到 $/小时；
- **精度档位**：f32 `HIGHEST` 只有 28.7 TFLOPS，按 `DEFAULT` 算会高估 4.8 倍；
- **是否含编译**：短任务里 0.2~6 s 的编译开销可能比计算本身还大；
- **端到端 vs 峰值**：本项目 Phase 1 的端到端只有峰值的 ~10%，
  拿峰值做性价比会严重高估可用算力。真实结论应当用目标模型实测。

## 7. 局限

- 单芯片 v5e-1，**未测**多芯片、集合通信、片间互联、网络；
- 每项 best-of-3（端到端 best-of-5），跨次运行有 ~5% 波动；
  同日用 `run_all.sh` 复跑一次，bf16 137.1 TFLOPS、int8 348.0 TOPS、HBM 546 GB/s、
  2048³ 端到端 2.94 TFLOPS，与本文差异 <3%；
- 主机是虚拟化环境，H2D/D2H 不代表 TPU 主机满配；
- 未做长时间压测，未观测热降频/功耗；
- 误差只取单元素，用于判断量级，不是全张量误差统计。

## 8. 复现

~~~bash
bash scripts/setup_colab.sh          # 装 paddle + 编译插件 + 跑 PoC
bash benchmarks/run_all.sh           # 全套基准 -> benchmarks/results/<UTC 时间戳>/
~~~

## 9. Phase 1 step 2 之后复测（同日，设备内存常驻）

原始数据：`benchmarks/results/20261127T1825/`（`pjrt_bench.json` + `paddle_e2e.json`）。

改动：内核之间不再经主机中转，PJRT buffer 按张量指针常驻；`Execute` 后显式等待完成事件。
裸设备数字与第 2 节一致（bf16 137~139 TFLOPS、int8 348 TOPS、HBM 516~546 GB/s），变化的是插件路径：

| 用例 | 第 5 节（主机暂存） | step 2 后 | 裸设备 |
| --- | --- | --- | --- |
| add 4 MB/张量 | 7.6 GB/s | 47~54 GB/s | — |
| add 16 MB/张量 | 9.1 GB/s | 142~157 GB/s | 169 GB/s |
| add 1K 元素热路径 | 420 µs/op | 150~256 µs/op | 171 µs/op（纯 Execute） |
| matmul 512³ | 0.36 TFLOPS | 0.96~1.04 TFLOPS | — |
| matmul 1024³ | 1.17 TFLOPS | 6.9~7.0 TFLOPS | — |
| matmul 2048³ | 2.86 TFLOPS | 19.9~20.4 TFLOPS | ~28.7 TFLOPS |
| H2D 16 MiB | 21.9 GB/s | 20.9~22.1 GB/s | 21.0 GB/s |

新增归因指标：**纯 Execute 调度 171 µs/op**（`exec_dispatch`，不含任何搬运）。
把它从端到端时间里扣掉就能对上：

- 2048³：计算 ~0.60 ms + 调度 0.17 ms + 分配/侧表 ~0.07 ms ≈ 0.84 ms（实测 0.84~0.86 ms）；
- 1024³：计算 ~0.075 ms + 调度 0.17 ms + 其余 ≈ 0.31 ms（实测 0.31 ms）。

结论：step 2 把"搬运瓶颈"消掉了，剩下的地板是逐算子 `Execute` 的 171 µs。
2048³ 已达到裸设备算力的 ~70%，1024³ 只有 ~25%，小算子基本全是调度开销。
这决定了下一步优先级：**Custom Engine（子图合并成一次 Execute）比继续补算子更能提升端到端性能**。
