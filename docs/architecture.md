# 架构设计（草案）

## 目标

为 Paddle 提供一个由 XLA 编译驱动的 TPU 后端，接口与使用体验尽量对齐 torch-xla。

## 总体分层

~~~text
┌──────────────────────────────────────────────┐
│ Paddle Python / PIR 执行器                     │
├──────────────────────────────────────────────┤
│ Paddle custom device 插件 (tpu)         │
│   ├── runtime: 设备/流/事件/内存/集合通信        │
│   ├── kernel 层: OP -> HLO -> PJRT             │
│   └── (可选) custom engine: 子图 -> HLO         │
├──────────────────────────────────────────────┤
│ PJRT C API  (pjrt_c_api.h)                     │
├──────────────────────────────────────────────┤
│ libtpu.so  (platform = tpu)                    │
└──────────────────────────────────────────────┘
~~~

## 两种接入路线

### A. Custom Device（逐算子）

实现 Paddle 的 C ABI 设备接口（C_DeviceInterface）：

- initialize / finalize / init_device / set_device / get_device
- device_memory_allocate / deallocate / memory_copy_h2d / d2h / d2d
- create_stream / destroy_stream / create_event / record_event / synchronize_*
- xccl_* （集合通信，多芯片时）
- profiler_*

算子通过 PD_REGISTER_KERNEL 注册。每个 kernel 内部：

1. 把输入 Paddle Tensor 映射为 PJRT_Buffer 句柄；
2. 为该算子生成 StableHLO；
3. 通过 PJRT 编译（带缓存）并执行；
4. 把输出 PJRT_Buffer 包装回 Paddle Tensor 的 allocation。

优点：eager / 静态图都能用；实现门槛低。
缺点：逐算子编译开销大，本质是 eager XLA。

### B. Custom Engine（子图）

实现 InitPluginCustomEngine：

- register_custom_engine_op
- custom_engine_op_lower
- graph_engine_build
- graph_engine_execute

再配合 translate pass（op marker pass + subgraph extract pass），把 PIR 静态图里的子图整体交给 XLA 编译执行，通过 FLAGS_enable_custom_engine 开启。

优点：整图编译，性能模型正确。
缺点：只覆盖静态图；pass 与 IR 翻译工作量大。

当前状态（2026-12-03）：链路已打通。子图在 `tpu_replace_with_engine_op_pass`
里就被翻译成一张 StableHLO 文本（`engine/hlo_from_pir.h`，此时 shape 与属性仍是静态的），
挂在 engine op 的 `tpu_hlo` 属性上；`graph_engine_build` 只做取文本与建对象，
`graph_engine_execute` 负责申请输出、上传输入、一次 Execute、把结果挂回 device buffer。
翻译不出来的子图直接不融合，退回逐算子 kernel——这正是 L2 的兜底语义。

## 关键设计问题

### 内存模型

Paddle custom device 假设 kernel 可以直接读写设备内存；而 PJRT_Buffer 是**不透明设备句柄**，TPU 内存不能被 host 直接访问。

一个容易踩的细节：Paddle 的 `BestFitAllocator` 会先向插件申请一个 chunk，再从**尾部**切出子块，
所以 kernel 拿到的常常是 chunk 内部的偏移指针，而且 Paddle 的缓存分配器会把已释放的指针
直接复用、不再回调 `allocate`。设备指针因此必须是**普通可寻址内存**，不能是结构体地址。

现行方案（`poc/xla-plugin/device_buffer.*`）：

- `device_memory_allocate` 返回普通 host chunk（malloc），并登记 chunk 范围；
- 以**张量指针为 key** 维护侧表，记录该张量当前的 PJRT_Buffer、shape/dtype、host 是否有效；
- kernel 输入用 `ToDevice()`（命中缓存则零拷贝，否则上传），输出用 `SetDevice()` 直接接管
  执行结果，数据留在设备上；
- 只有 Paddle 显式要求 D2H、或 shape/dtype 重解释时才发生搬运；
- stream 尚未实现，`Execute` 后同步等待完成事件，保证 eager 语义与计时诚实。

代价：尚未实现真正的异步流水，且 d2d 拷贝仍走 host 中转（需要一次 identity HLO 才能原生做）。

### executable 缓存

按 HLO 文本（等价于 op + shape + dtype + 精度档）缓存编译结果，否则逐 op 重编译不可用。
实测 4096³ matmul 首次编译 0.6~6.1 s，因此缓存是必需品而不是优化。动态 shape 会触发重编译，
需要形状特化或 padding 策略。

### 精度策略

TPU 的矩阵单元原生是 bf16，f32 点积由多趟 bf16 拆分模拟，XLA 暴露为
`DEFAULT` / `HIGH` / `HIGHEST` 三档。默认 `HIGHEST` 与 Paddle 的 f32 语义对齐；
可通过 `PXLA_MATMUL_PRECISION` 或 `paddle_xla.set_matmul_precision()` 运行时切换，
三档的实测吞吐与误差见 devlog 与 benchmarks 报告。

### fallback

第一阶段不追求全算子覆盖。未实现的算子回退到 CPU（参考 Paddle-sdaa 的 fallbacks 文档），并记录覆盖清单。

### ABI 版本

pjrt_c_api.h 必须与 libtpu 的 PJRT API 版本匹配（本次环境为 0.116）。主分支头文件可能更新，需固定版本。

## 提议的目录（实现阶段）

~~~text
paddle_xla/
├── csrc/            # C++ 插件：runtime / kernels / pjrt glue / engine
├── python/          # Python 包：设备注册、兼容层
├── tests/           # 单元测试与端到端测试
├── docs/
└── CMakeLists.txt
~~~

## 未决问题

- eager 逐算子模式的性能上限是否可接受？是否必须尽早做 Custom Engine？
- Tensor 生命周期与 PJRT_Buffer 引用计数的边界（异步执行 + donation）。
- 多芯片/集合通信如何映射到 Paddle 的 XCCL 接口。
- 训练路径（autograd / optimizer / AMP）的算子覆盖优先级。
