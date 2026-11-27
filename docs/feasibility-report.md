# Paddle 新增 TPU 后端 — 可行性调研报告

日期：2026-11-27　环境：Google Colab TPU 运行时（TPU v5e-1，单芯片）

## 0. 结论（TL;DR）

**可行，建议做。** 采用 **PaddleCustomDevice 插件 + OpenXLA PJRT C API + libtpu** 的路线，
**第一阶段不需要修改 Paddle 源码**（官方 pip wheel 已支持 custom device，已实测加载成功）。

- 已实证：不依赖 JAX/torch，纯 C++ 通过 PJRT C API 在 TPU 上编译并执行了 StableHLO 的 `add`，结果正确。
- 已实证：官方 `paddlepaddle==3.3.1` (cp313) wheel 直接加载了自编的 `custom_tpu` 插件。
- MUSA / Iluvatar / Metax 之所以 patch Paddle，是因为它们要把 **CUDA/GPU 内核生态**伪装成自家加速卡；TPU 不是 GPU，**不需要走那条路**。
- 你自己的 Paddle-sdaa 就是"纯插件、不改上游"的最佳先例。

## 1. 环境盘点

| 项目 | 结果 |
|---|---|
| TPU | v5e-1，单芯片（1 core），`jax.devices() -> TpuDevice` 实测可算 |
| 运行时 | `libtpu 0.0.50`，`libtpu.so`(601MB) 位于 dist-packages |
| PJRT | `GetPjrtApi()` 可加载，API 版本 **0.116**，`PJRT_Api.struct_size=1144` |
| 框架 | JAX 0.11.2 可用；`torch_tpu 0.2.0`（PyTorch PrivateUse1 原生 TPU 后端）；无 torch_xla / TensorFlow |
| Paddle | 未预装；PyPI 有 `paddlepaddle 3.3.1` **cp313** wheel（194MB），已装到隔离目录 |
| 工具链 | gcc 13.3, cmake 3.28, git, 磁盘 225G 可用 |

## 2. 关键实证

### 2.1 原生 C++ 打通 PJRT → TPU（不经过 Python）

程序 `/content/research/pjrt/probe.cc`，编译命令：

```bash
g++ -std=c++17 -O2 probe.cc -I. \
    -L/usr/local/lib/python3.13/dist-packages/libtpu -l:libtpu.so \
    -Wl,-rpath,/usr/local/lib/python3.13/dist-packages/libtpu -o probe
```

运行输出：

```
PJRT API version = 0.116 (struct_size=1144)
client created: 0x...
num_devices = 1
compiled executable: 0x...
platform = tpu
num_outputs=1 num_partitions=1 num_replicas=1
RESULT add: [11.0, 22.0, 33.0, 44.0]  (expected 11 22 33 44)
```

链路：`GetPjrtApi → PJRT_Plugin_Initialize → PJRT_Client_Create → PJRT_Client_Compile(StableHLO)
→ PJRT_Client_BufferFromHostBuffer → PJRT_LoadedExecutable_Execute → PJRT_Buffer_ToHostBuffer`。

**踩坑记录（对实现很重要）**：
1. 编译必须给 `CompileOptionsProto`（`executable_build_options.num_replicas=1, num_partitions=1`），否则报 "Not enough cores ... replica_count=0"。
2. `PJRT_LoadedExecutable_Execute` 的 `options` **不能传 nullptr**，否则 libtpu 段错误；传一个零初始化的 `PJRT_ExecuteOptions` 即可。
3. 头文件版本（main=0.119）比 libtpu(0.116) 新，但 `PJRT_Api` 尺寸一致(1144)可用；**实施时应把 pjrt_c_api.h 固定到与 libtpu 匹配的版本**。

### 2.2 官方 Paddle wheel 可加载 custom device 插件（无需 patch）

用官方 wheel，把只含 `InitPlugin` 的最小 `.so` 放进插件目录：

```bash
CUSTOM_DEVICE_ROOT=/path/to/paddle_custom_device PYTHONPATH=/path/to/paddle_site python -c \
  "import paddle; from paddle.base import core; print(core.get_all_custom_device_type())"
# -> ['custom_tpu']
```

日志确认：`Succeed in loading custom runtime in lib: libpaddle-custom-tpu.so`、
`CustomDevice: custom_tpu, visible devices count: 2`。
（该 .so 仅实现设备 runtime，没有 kernel、没有 custom engine，所以日志提示 "No custom kernel / no custom engine symbol"。）

结论：**加载机制 = 把插件 .so 放到 `CUSTOM_DEVICE_ROOT` 目录；官方 wheel 的 `PADDLE_WITH_CUSTOM_DEVICE=ON` 即可。不 fork、不 patch。**

## 3. Paddle 的两种插件接入方式 vs TPU 的编译模型

Paddle 支持三类硬件接入：
1. 定义 kernel，由 Paddle 执行器逐 op 调度；
2. 接入编译器（编译器生成 kernel 交给执行器）；
3. 硬件图引擎负责子图构造/编译/执行。

对应到 TPU 有两条路线：

### 路线 A：Custom Device（逐算子，eager）
- 实现 C ABI `C_DeviceInterface`：device/stream/event、mem alloc/copy、XCCL、profiler。
- 用 `PD_REGISTER_KERNEL` 注册算子 kernel，kernel 内通过 PJRT 编译/执行**单算子 HLO**。
- 优点：动态图/静态图都能跑，改造成本低，适合 PoC。
- 缺点：**逐算子编译**（靠 shape/dtype 缓存缓解），性能一般，本质是 "eager XLA"。

### 路线 B：Custom Engine（PIR 子图，编译）
- 实现 `InitPluginCustomEngine`：`register_custom_engine_op`、`custom_engine_op_lower`、
  `graph_engine_build`、`graph_engine_execute`；再写 translate pass 圈子图。
- 用 `FLAGS_enable_custom_engine="pass1,pass2"` 开启。
- 优点：整图 → HLO → PJRT 编译，才是 TPU 该有的性能模型。
- 缺点：**只覆盖静态图（动转静/推理）**；实现复杂（pass + IR 翻译 + 图执行）。

### 核心矛盾（报告要回答的关键问题）
Paddle 的自定义设备假设"设备内存可由 host 指针直接读写"（kernel 里 `dev_ctx.template Alloc<T>(out)` 返回 `void*` 然后写数据）。
而 PJRT 的 buffer 是**不透明设备句柄**，TPU 内存不可 host 直接访问。
因此必须：把自定义 allocator 返回的 `void*` 设计成 **PJRT_Buffer 包装**，kernel 里通过 PJRT 上传/下发；
或者干脆走路线 B 让子图整体在 XLA 内完成，避免逐 op 的 host/device 往返。

## 4. 厂商为什么要 patch Paddle？（对比分析）

| 后端 | 是否改 Paddle 源码 | 方式 | 原因 |
|---|---|---|---|
| **你的 Paddle-sdaa** | **否** | 纯 custom-device 插件 + 包内 Python patch | 只在包内做 Python API 兼容；"No source-tree patch required" |
| Paddle-MUSA | 是 | `WITH_MUSA=ON` + `.hackdiff` 文本替换（CUDA→MUSA、cublas→mublas…） | 复用 Paddle 的 **GPU/CUDA 内核生态**，把 MUSA 伪装成 GPU |
| Paddle-iluvatar (COREX) | 是 | `WITH_COREX=ON` + `paddle-corex.patch`（47 个文件，集中在 phi/backends/gpu、phi/kernels/gpu、eigen） | 同上，走 CUDA-like GPU 路径 |
| Paddle-Metax | 是 | `paddle.patch`（~23 个 GPU kernel 文件） | 同上 |
| Paddle-GCU | 否（图引擎在插件内） | 插件内 `custom_engine` + `passes` | 走"硬件图引擎"接入，证明该路线可纯插件完成 |
| **Paddle-TPU（本项目）** | **否（第一阶段）** | Custom Device；后续可选 Custom Engine | TPU 不是 GPU，无需复用 CUDA 内核，天然走编译型路线 |

**结论：GPU 厂商 patch 是为了"蹭" Paddle 的 CUDA 内核；TPU 没有这个诉求。你的 SDAA 插件已经证明：功能等价的后端可以完全不改上游。**

## 5. 风险与缓解

| 风险 | 说明 | 缓解 |
|---|---|---|
| 算子覆盖 | 需要为每个 op 生成 HLO | 先覆盖 20~30 个核心 op；其余用 CPU fallback（参考你的 fallbacks.md） |
| 逐算子编译开销 | Route A 每 op 编译很慢 | 按 (op, shape, dtype) 缓存 executable；长期转 Route B |
| 内存模型 | PJRT buffer 非 host 指针 | allocator 包装 PJRT_Buffer；统一走 upload/download |
| 动态 shape | 形状变化触发重编译 | 形状特化 + 缓存 + padding |
| 同步/流 | PJRT event vs Paddle stream | 用 PJRT_Event 映射 stream/event 接口 |
| ABI 版本 | 0.116 vs 0.119 | 固定 pjrt_c_api.h 到 libtpu 对应版本；Execute 的 options 必须非空 |
| 多卡/通信 | 本机仅 1 chip | XCCL 先用 single-device；多卡用 PJRT collectives/SPMD |
| 训练 | autograd/optimizer/AMP | 早期只做推理 + 简单训练，逐步补齐 |

## 6. 推荐实施路线

- **Phase 0（已完成）**：环境盘点 + 原生 PJRT→TPU add 实证 + wheel 插件加载实证。
- **Phase 1（PoC，数天~1 周）**：`custom_tpu` 插件；PJRT allocator/copy；`add`/`matmul` 两个 kernel 走 HLO 编译；
  `paddle.set_device('custom_tpu')` + tensor roundtrip。
- **Phase 2（1~2 月）**：核心 20~30 op + CPU fallback 框架；跑通 MLP/MNIST 推理与简单训练。
- **Phase 3（数周~数月）**：Custom Engine（PIR 子图 → HLO），提升性能，覆盖静态图模型。
- **Phase 4**：分布式/集合通信、AMP、更多模型与性能调优。

**工作量粗估**：PoC 天级；可用小模型周~月级；生产级大模型训练为团队/季度级。

## 7. 本地材料索引

- `/content/research/pjrt/probe.cc`：原生 PJRT C API → TPU 的可运行示例（add）。
- `/content/research/pjrt/pjrt_c_api.h`、`compile_options.proto`：PJRT 接口与编译选项。
- `/content/research/PaddleCustomDevice`：官方插件框架；`backends/custom_cpu` 为最小参考；`Guides/pir_plugin_subgraph.md` 为子图引擎文档。
- `/content/research/torch_xla`：PJRT 使用参考。
- `/content/research/paddle_musa`、`Paddle-iluvatar`：GPU 系 patch 方式参考。
- `/content/research/Paddle-sdaa`：你的纯插件后端，最佳工程先例。
- `/content/research/mini_plugin`：最小可加载插件（验证 wheel 加载）。
