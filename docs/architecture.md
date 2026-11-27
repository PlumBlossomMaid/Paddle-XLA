# 架构设计（草案）

## 目标

为 Paddle 提供一个由 XLA 编译驱动的 TPU 后端，接口与使用体验尽量对齐 torch-xla。

## 总体分层

~~~text
┌──────────────────────────────────────────────┐
│ Paddle Python / PIR 执行器                     │
├──────────────────────────────────────────────┤
│ Paddle custom device 插件 (custom_tpu)         │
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

## 关键设计问题

### 内存模型

Paddle custom device 假设 kernel 可以通过 host 指针直接读写设备内存；而 PJRT_Buffer 是**不透明设备句柄**，TPU 内存不能被 host 直接访问。

方案：自定义 allocator 返回一个包装对象（内含 PJRT_Buffer 或延迟分配状态）；kernel 通过 PJRT 的 BufferFromHostBuffer / ToHostBuffer 完成数据搬运，避免“假装是 host 指针”的误用。

### executable 缓存

按 (op 类型, 输入 shape, dtype, 属性) 作为 key 缓存编译结果，否则逐 op 重编译不可用。动态 shape 会触发重编译，需要形状特化或 padding 策略。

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
