# 开发记录（Devlog）

本项目按会话追加记录。Colab 运行时会在会话结束后回收（/content 不保留），
因此环境状态、验证结果与决策都写在这里，新会话先读本文件再动手。

重建环境：`bash scripts/setup_colab.sh`

---

## 2026-11-27　新会话：环境复核（Phase 0 复现）

在全新 Colab TPU 运行时上复核仓库现有结论，两项 PoC 均通过。

### 环境快照

| 项目 | 值 |
| --- | --- |
| 运行时 | Colab TPU，`TPU_ACCELERATOR_TYPE=v5e-1`，`PJRT_DEVICE=TPU`，单芯片 |
| libtpu | `0.0.50`，`/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so` |
| PJRT API | 0.116（`struct_size=1144`），与仓库内 0.119 头文件兼容 |
| Python | 3.13.18（与 `paddlepaddle 3.3.1` 的 cp313 wheel 对齐） |
| Paddle | 本次 `pip install paddlepaddle==3.3.1`，`custom devices []`（未加载插件时） |
| 机器 | 24 vCPU / 47 GB RAM / 225 GB 可用磁盘 |
| gcc | 13.3 |

### 验证结果

1. `poc/pjrt-native/probe` 编译并运行通过：
   `PJRT API version = 0.116`、`num_devices = 1`、`platform = tpu`、
   `RESULT add: [11.0, 22.0, 33.0, 44.0]`（期望值一致）。
   即：C++ 直连 PJRT → libtpu → TPU 的链路在本会话依然有效。
2. `poc/mini-plugin` 编译并加载通过：
   `CustomDevice: custom_tpu, visible devices count: 2`、
   `get_all_custom_device_type() -> ['custom_tpu']`。
   日志同时提示 `no custom engine symbol` / `No custom kernel info`，符合预期（该插件只实现 runtime）。

### 备注

- `poc/mini-plugin/runtime_tpu.cc` 里 `GetDevicesCount` 硬编码返回 2，是从 `custom_cpu` 示例沿用下来的；
  真实实现应返回 PJRT `num_devices`（本机为 1）。
- `runtime_tpu.cc` 中 `CreateStream` 写的是 `stream = nullptr;`（给形参赋值，未写回 `*stream`），
  属示例遗留 bug，做 Phase 1 时一并改掉。
- 编译期告警：`params->sub_device_type = "v0.1"` 触发 `-Wwrite-strings`，可用 `const_cast` 或字符数组消除。

### 下一步（已定：先 1 后 2 再 3）

Phase 1 的起点按顺序推进：① 先做算子端到端（已完成）→ ② 再做 allocator/PJRT buffer
包装 → ③ 最后回头收拾 runtime 缺陷。理由：先用最小闭环证明链路通，再有依据地改内存模型。

---

## 2026-11-27　Phase 1 第一步完成：add / matmul 走通 TPU

`poc/xla-plugin/` 是真正的 custom_tpu 插件（`poc/mini-plugin/` 保留为最小加载验证）。

### 结构

~~~text
poc/xla-plugin/
├── pjrt_runtime.{h,cc}   # PJRT 客户端单例：上传/下载、按 HLO 文本缓存 executable、执行
├── hlo.h                 # StableHLO 生成：elementwise binary、2-D dot_general（含 transpose）
├── runtime_tpu.cc        # C_DeviceInterface：device/stream/event/alloc/copy/xccl/profiler
├── kernels/
│   ├── op_common.h       # 类型映射、shape 提取、PJRT_Buffer RAII、Paddle 异常
│   ├── add_kernel.cc     # add（f32/f64/i32/i64）
│   ├── matmul_kernel.cc  # matmul（f32/f64，2-D，支持 trans_x/trans_y）
│   └── memcpy_kernel.cc  # memcpy_h2d / memcpy_d2h / memcpy
└── tests/test_ops.py     # 端到端：tensor 往返 + add + matmul，与 numpy 比对
~~~

### 验证结果（`CUSTOM_DEVICE_ROOT=poc/xla-plugin python3 poc/xla-plugin/tests/test_ops.py`）

~~~text
device : custom_tpu:0
OK   to_tensor/numpy round trip
OK   add f32 / add f32 (cache hit) / add f32 2-D / add i32
OK   matmul 2x3@3x2 / matmul 4x3@5x3 (transpose_y) / matmul 3x4@3x5 (transpose_x)
RESULT: PASS
~~~

### 踩到的坑（都已修）

1. **StableHLO 整型类型是 `i32`/`i64`，不是 `s32`/`s64`**。
   写成 `s32` 时解析器报 `expected non-function type`——错误信息完全没提整型，
   容易误判成函数签名问题。
2. **`stablehlo.dot_general` 的精度属性名是 `precision`，值是 `DEFAULT/HIGH/HIGHEST`**，
   `precision_config` / `#stablehlo<precision ...>` 都会解析失败。
3. **TPU 默认把 f32 点积降成 bf16**：不加 `precision = [HIGHEST, HIGHEST]` 时，
   matmul 相对误差 ~1e-3（K 小时），与 numpy 比对会失败。
4. **kernel 里 `throw std::runtime_error` 会导致解释器 abort**（`terminate called`），
   必须抛 Paddle 的 `EnforceNotMet`（`PADDLE_THROW(phi::errors::...)`）才能变成 Python 异常。
5. 插件需要链接 wheel 自带的 `libpaddle.so`（SONAME 匹配，不会重复加载），
   rpath 要同时包含 `paddle/base`（libpaddle）与 `paddle/libs`（libphi/libphi_core）。
6. `InitPlugin` 时 `params->sub_device_type = "v0.1"` 触发 `-Wwrite-strings`，需 `const_cast`。

### 性能实测（详见 benchmarks/README.md 与 results/20261127T1750/report.md）

裸设备（直连 PJRT，4096³，不含编译）：

| 档位 | 吞吐 | 首次编译 | 相对误差 |
| --- | --- | --- | --- |
| f32 `DEFAULT` | 137.7 TFLOPS | 581 ms | 5.9e-5 |
| f32 `HIGH` | 55.6 TFLOPS | 2.34 s | 9.3e-6 |
| f32 `HIGHEST` | 28.7 TFLOPS | 6.10 s | 8.9e-8 |
| bf16 | 139.2 TFLOPS | 802 ms | — |
| int8（8192³） | 348.6 TOPS | 863 ms | 精确 |

其他：HBM 有效带宽 543 GB/s（256 MB 张量）、H2D 21.0 GB/s、D2H 7.7 GB/s、
小算子往返 0.33~0.41 ms/op。经 Paddle 插件端到端：2048³ matmul 只有 2.86 TFLOPS。

**结论：Phase 1 的"主机暂存 + 每算子往返"是性能天花板。** D2H 带宽（7.7 GB/s）
和 ~0.4 ms/op 的调度成本决定了端到端只有裸设备的 ~10%，与 TPU 本身无关。
这直接决定后续优先级：step 2（PJRT buffer 分配器，数据留设备上）比补更多算子更值钱。

### 当前精度策略

`matmul` kernel 默认 `precision = [HIGHEST, HIGHEST]`，优先保证与 Paddle CPU/GPU
语义一致（f32 精确）。代价是 28.7 vs 137.7 TFLOPS。下一步应做成可配置
（环境变量或 op attribute），并把每档的实测误差写进文档，让用户自己选。

### 下一步

1. **step 2**：allocator 返回 PJRT_Buffer 包装，`memory_copy_*` 改走 `BufferFromHostBuffer`/`ToHostBuffer`，
   kernel 不再每算子上下传；先让 matmul/add 在设备上直连。
2. **step 3**：`GetDevicesCount` 已改为读 PJRT（本机 1），`CreateStream` 已修 `*stream`；
   剩余：`DeviceMemStats` 目前报告主机暂存预算（8 GiB），step 2 后要改成 TPU HBM。
3. 补 `multiply`/`softmax`/`reshape` 等，之后跑 MLP。

### 备注

- `libtpu` 的 `PJRT_Error_Message` 返回 `void`（0.116 头文件），不能当 `PJRT_Error*` 判断。
- 每次新建会话都要重装 paddlepaddle（`scripts/setup_colab.sh` 已覆盖）。
- benchmark 里 `precision=HIGH` 的编译 2.3 s、`HIGHEST` 6.1 s，说明"每形状重编译"不可接受，
  executable 缓存按 HLO 文本做 key 是必需的。


---

## 2026-11-27　Phase 1 收尾：设备名、精度档位、设备常驻（step 2 / 3）

### 设备名

`device_type = "tpu"`，用户写 `paddle.set_device("tpu")`。kernel 注册的 backend 名同步改为 `tpu`，
`poc/mini-plugin`、测试与文档一并更新。日志前缀统一为 `[tpu]`。

### 精度档位（可运行时切换）

- 默认 `HIGHEST`（与 Paddle 的 f32 语义对齐）；
- 环境变量 `PXLA_MATMUL_PRECISION=default|high|highest`，首次使用时读取并打印实际生效值；
- C 符号 `pxla_set_matmul_precision(const char*)` / `pxla_get_matmul_precision()`；
- Python 侧 `poc/xla-plugin/python/paddle_xla.py`：`set_matmul_precision` / `get_matmul_precision` /
  `matmul_precision` 上下文管理器（ctypes 调用已加载的 .so，无需重启）；
- HLO 的缓存 key 是文本，包含 `precision`，切换后自动命中或新建对应 executable。

实测（同一进程内切换，512³，输入取自 [0,1) 均匀分布）：

| 档位 | 最大绝对误差 | 4096³ 裸设备吞吐 | 1024³ 端到端吞吐 |
| --- | --- | --- | --- |
| highest | 3.0e-5 | 28.7 TFLOPS | 6.9 TFLOPS |
| high | 1.2e-3 | 55.6 TFLOPS | 7.5 TFLOPS |
| default | 7.3e-2 | 137.7 TFLOPS | 8.6 TFLOPS |

1024³ 端到端三档差别不大，因为被 ~171 µs/op 的 Execute 调度开销压住了；算力差异要到
2048³ 以上才显现。

三档的来历：TPU 矩阵单元原生是 bf16（8 位尾数），没有 f32 乘法器；f32 点积要把每个数拆成
若干 bf16 分量做多趟乘加，保留几项修正就是几档精度。`DEFAULT` 相当于单趟 bf16 输入 + f32 累加，
`HIGHEST` 是 bf16x3，误差回到 f32 量级但算力降到 1/4.8、编译时间涨到 10 倍。

### step 2：设备内存常驻

设计（`device_buffer.{h,cc}`）：设备指针仍是**普通可寻址内存**，另用侧表按张量指针记录
PJRT_Buffer / shape / dtype / host 是否有效。kernel 输入 `ToDevice()`、输出 `SetDevice()`，
不命中才搬数据；D2H 或 shape/dtype 重解释时才下载。

踩到两个坑，都是"以为 Paddle 只按我们给的地址用内存"导致的：

1. **BestFitAllocator 会切块**：它申请一个 chunk，再从尾部切出子块，kernel 拿到的是
   `chunk + offset`（实测一个 4 MiB chunk 里出现过 +3 MiB 的指针）。原先返回结构体地址的方案
   在这种内部指针上直接崩。
2. **缓存分配器复用已释放指针**：`device_memory_deallocate` 之后 Paddle 可能保留该指针并在下一次
   请求时直接复用，不再回调 `allocate`——所以包装对象不能 `delete`。现在的实现是释放内容、
   保留对象、池化复用（后来改成侧表方案后这个问题自然消失）。

另外 `Execute` 是异步的，之前靠 D2H 顺带同步；现在 kernel 不再下载，必须显式 await
`device_complete_events`，否则测到的是入队时间（曾出现 2048³ 只要 0.14 ms 的假数据）。

### 数据对比（同一台 v5e-1，同日）

| 用例 | step 1（主机暂存） | step 2（设备常驻） | 裸设备 |
| --- | --- | --- | --- |
| add 16 MB/张量 | 9.1 GB/s | 142~157 GB/s | 169 GB/s |
| add 1K 元素热路径 | 420 µs/op | 150~256 µs/op | 171 µs/op（纯 Execute） |
| matmul 2048³ | 2.86 TFLOPS | 19.9~20.4 TFLOPS | ~28.7 TFLOPS |

剩余差距主要是 **Execute 调度 171 µs/op** 和输出分配/侧表开销；2048³ 已到裸设备的 ~70%，
1024³ 只有 25%（计算 75 µs，调度 171 µs）。这个地板是 Route A 的固有成本，只能靠
Custom Engine 把多个算子合成一次 Execute 来消除。

### step 3：runtime 收尾

- `GetDevicesCount` / `GetDevicesList` 读 PJRT 实际设备数（本机 1）；
- `CreateStream` 修正为 `*stream = nullptr`；
- `DeviceMemStats` 改为报告 TPU HBM：查询 `PJRT_Device_MemoryStats` 的 `bytes_limit` /
  `bytes_in_use`，查不到时退回 `PXLA_HBM_BYTES`（默认 16 GiB）。本机实测
  **15.75 GiB（16,909,336,064 B）**，`in_use` 基线 26 KB；
- 新增 `poc/pjrt-native/meminfo`：单独打印 `bytes_limit` / `bytes_in_use` / `pool_bytes` 等，
  便于判断显存上限与占用；
- Python 侧 `paddle_xla.memory_stats()` 返回同一组数字；
- `memcpy_d2d` 仍走 host 中转。PJRT C API 没有 buffer 间拷贝接口（只有 Host↔Buffer），
  设备内拷贝要发一次 identity HLO（例如 `add x, 0`）才能拿到新的 device buffer；
  这是单卡内操作，与多卡无关——多卡才涉及 p2p / XCCL；
- stream / event 接口仍是空实现（同步语义），多流与异步流水留到 Custom Engine 阶段。

### 下一步

1. 补算子覆盖（`multiply` / `softmax` / `reshape` / `cast` / `concat` ...），先跑通 MLP 推理；
2. Custom Engine：PIR 子图 → HLO 整图编译，消掉 per-op 的 171 µs；
3. 训练路径（反向 + optimizer）与多芯片集合通信。

### 设备内拷贝（d2d）

实现：`memcpy` kernel 和 `C_DeviceInterface.memory_copy_d2d` 都改为在设备上执行
`add x, zeros`——zeros 作为**运行时输入**（按 shape/dtype 缓存在 `ZeroBuffer()`），
编译器不能把它折叠成 alias，因此一定产出新的 PJRT buffer；比原来 host 往返少两趟搬运。

实测发现：Paddle eager 的 `paddle.assign(x, y)` / `x.clone()` **不走** d2d 分支，而是
`memory_copy_d2h` + `memory_copy_h2d`（`PXLA_DEBUG_COPY=1` 可见 d2h/h2d 各一次，d2d 从未触发）。
也就是说这条 host 中转是 Paddle 自己的选择，不是插件实现问题。要彻底去掉，需要把相邻的
d2h/h2d 配对（记住最后一次下载的源指针 + 暂存指针，命中时改成设备内拷贝），属于后续优化。

单卡即可完成设备内拷贝，不需要多卡；多卡才涉及 p2p / XCCL。

### 新增算子与 MLP 验收（受阻于一个布局 bug）

已加：`multiply`（含广播）、`relu`（`maximum(x, 0)`）、`add` 支持 NumPy 式广播
（`stablehlo.broadcast_in_dim`）。用 8×16→32→4 的 MLP 前向做验收时，前两步
（matmul + 广播 add + relu）都对，第二步 matmul 结果错。

**根因是设备内存布局，不是算子**：

- `PJRT_Buffer_ToHostBuffer` 在 `host_layout == nullptr` 时按**设备布局**原样拷回；
- TPU 对部分 matmul 输出选择**转置/tiled 布局**（`PJRT_Buffer_GetMemoryLayout` 返回
  `type = 0` 即 Tiled，本机实测）；
- libtpu 明确拒绝带 strides 的 host_layout（`does not support host_layout with strides
  for platform tpu`），所以无法在下载时直接要求行主序。

表现：`[8,32] @ [32,4]` 返回 `[8,4]`，读出来是列主序——行和变成了行首；
而方形/大尺寸（4096³）以及 elementwise 输出恰好是行主序，所以之前的测试全绿掩盖了它。

修复方向（按优先级）：

1. 在 `CompileOptionsProto.executable_build_options.result_layout` 里显式指定行主序
   ShapeProto（minor_to_major = [rank-1, ..., 0]）；需要手写 protobuf 编码；
2. 或者按 `GetMemoryLayout` 的 `tiled` 字段实现 tiled→row-major 的重排；
3. 或者让 kernel 输出后再发一次 transpose（治标，且要知道编译器选了哪种布局）。

当前代码保留原样下载并在 `pjrt_runtime.cc` 留了 TODO；`tests/test_ops.py` 仍全绿，
MLP 验收脚本暂时不提交，等布局修好后再加回来。

#### 布局问题：已尝试的方案（都未成功，别再重复）

1. **`CompileOptionsProto.executable_build_options.result_layout`**：手写 protobuf
   （`ShapeProto{element_type=2, dimensions=3, layout=4{minor_to_major}}`）编译通过，
   但把 `minor_to_major` 在 `[1,0]` 与 `[0,1]` 之间切换，输出完全一致 → libtpu 忽略该字段。
2. **`host_layout` 带 strides**：libtpu 直接报
   `does not support host_layout with strides for platform tpu`。
3. **按 `PJRT_Buffer_GetMemoryLayout` 重排**：返回 `type=Tiled`、`minor_to_major=[0,1]`、
   `tile_dims=[4,128]`（对 `[8,4]` 而言 tile 比 shape 还大）。按 m2m 纯置换、以及
   按 tile 网格 + 元素内置换两种实现都读出 `1e34`/NaN 级的越界数据，说明这份 tile 元数据
   不能直接当作物理布局描述使用。

下一步建议（按可行性排序）：

- 在 HLO 末尾显式 `stablehlo.transpose` 到目标顺序，让编译器把结果布局钉死在该顺序；
  需要先确认 XLA 是否会被后续 pass 再改；
- 用已知矩阵 dump raw bytes（`PXLA_DUMP_LAYOUT` 已能打 layout），按值反推真实映射，
  再实现反平铺（对照 `tile_dims` 校准）；
- 或暂时只在 D2H 时对 2-D 结果做一次转置（治标，且对方形/大尺寸会误伤）。

当前代码是 raw copy + TODO；`tests/test_ops.py` 全绿，MLP 仍不能跑。

### 设备命名：为什么是 tpu 而不是 xla

查了 Paddle 生态里各家的 `device_type`（PaddleCustomDevice/backends）：

| 后端 | device_type |
| --- | --- |
| sdaa（本项目参考） | `sdaa` |
| 华为昇腾 | `npu` |
| 寒武纪 | `mlu` |
| MooreThreads | `musa` |
| Intel GPU / HPU | `intel_gpu` / `intel_hpu` |
| 官方示例 | `custom_cpu` |

全部是**硬件/加速卡名**，且不带前缀。torch-xla 用 `xla` 是因为它一个 PrivateUse1 后端要同时覆盖
TPU/GPU/CPU（靠 `PJRT_DEVICE` 选底层），而 PyTorch 自己的设备名仍然是 `cuda` / `mps` / `xpu` / `hpu`。
Paddle 的 `Place` 是硬件位置语义，`tpu:0` 在日志、报错、kernel 派发里更自解释；"XLA" 这层信息
已经在项目名（Paddle-XLA）和插件二进制里了。

类比：`set_device("gpu")` 背后是 CUDA，但 Paddle 从不要求用户写 `cuda`；同理我们背后是 XLA，
用户只写 `tpu`。Paddle 有两条接入路径——内置/fork（CUDA、MUSA、iluvatar、Metax 都表现为 `gpu`）
和 custom device 插件（`sdaa` / `npu` / `mlu` / `musa` / `intel_gpu`，按硬件或厂商命名），
本项目属于后者，`tpu` 与 `npu` / `mlu` 同类。

边界：CUDA 是 NVIDIA 专属，XLA 不是（也能驱动 CPU/GPU），所以"XLA→TPU"只在当前范围成立；
将来若用 XLA 驱动别的设备，设备名必须变，那时 `xla` + `PJRT_DEVICE` 才成立。

兼容做法：`paddle_xla.set_device("xla")` 映射到 `tpu`，迁过来的用户不用改习惯。
如果将来真的用一个插件驱动多种 PJRT 设备，再考虑改成 `xla` + `PJRT_DEVICE`，那时属于破坏性变更，
需要提前规划。

### 关于 GPU / CPU 后端（XLA 不止 TPU）

XLA/PJRT 确实不止 TPU：TPU、CPU、GPU（CUDA/ROCm）、AWS Neuron 等都有 PJRT 插件。
torch_xla 的 README 明确列的是 TPU（主目标）和 CPU 插件；GPU 走 PJRT CUDA，属于生态里另一套
插件，不是它主推的路径。

但这个环境里能用的只有 `libtpu.so`：`find` 没有 `libpjrt_cpu.so` / `libpjrt_cuda.so`，
jaxlib 的 XLA 是编进 `_jax.so` 的，不导出 `GetPjrtApi()`。所以"顺手做 CPU/GPU"并不顺手——
粘合层是现成的，缺的是每个后端的插件库（要自己构建 OpenXLA，小时级 + 对应工具链）。

为此把粘合层和后端解耦了：`pjrt_runtime.cc` 改为 `dlopen(GetPjrtApi())`，默认路径在编译期
写入（指向 libtpu），运行时可用 `PXLA_PJRT_LIB=/path/to/libpjrt_xxx.so` 覆盖。这样换后端不用重编译，
但还需要处理该后端的布局差异（我们踩的 tiled layout 问题在 GPU 上同样存在）和设备命名。

产品判断：**不建议现在做 GPU/CPU**。

- Paddle 自己的 GPU（cuDNN/cuBLAS）和 CPU（oneDNN/MKL）后端已经很成熟；XLA-on-GPU 的优势主要在
  fusion 和图级优化，常规 conv/gemm 打不过 cuDNN/cuBLAS，用户第一印象会是"比原生的慢"。
- TPU 才是 Paddle 的空白地带，价值唯一。
- 命名和范围是耦合的：只做 TPU → `tpu` 合适；如果真做一个插件驱动多种 PJRT 设备，`xla` +
  `PJRT_DEVICE` 才是 torch_xla 那套模型，那时应该整体改名，属于需要提前规划的破坏性变更。

当前优先级不变：先修布局（阻塞所有模型验收），再做 Custom Engine。

#### 布局问题：已解决（同日）

**方法**：不再猜，做地面真值。`poc/pjrt-native/layout_probe` 跑一个 `out[i][j] = i*1000 + j`
的 matmul，把 raw bytes 全部打出来反解物理位置。结果很干净：

```
raw[i + j*8] = M[i][j]        # 即列主序
GetMemoryLayout: type=Tiled, minor_to_major=[0,1], tile=[4,128]
```

也就是说 `minor_to_major` 本身是对的（`[0,1]` → `strides[0]=1, strides[1]=8`），之前失败是
实现 bug：把 `tile_dims` 也卷进了换算，而它在这台机器上并不是可直接使用的物理描述（tile 比 shape 还大）。

**实现**：`Download` 里按 `minor_to_major` 算 strides，先判断是否已是行主序（是则直接 memcpy），
否则用 odometer 逐元素 gather。布局缺失或 rank=0 时退回原样拷贝。

**验证**：

- `8x4`、`4x5`、`16x256` 三种非方形 matmul 误差均为 0；
- MLP（8×16→32→4）max abs err **2.75e-06**，5 个算子 1.29 ms/iter；
- `tests/test_ops.py`、`tests/test_mlp.py` 全绿。

**代价**：重排是 host 上的逐元素 gather，4096² 的 `.numpy()` 约 69 ms（其中纯下载 ~20 ms）。
后续可做分块转置（blocked transpose）优化；它只影响下载，不影响设备内计算。

顺带清理：`result_layout` 那套手写 protobuf 已撤掉（libtpu 忽略的字段不值得留着占空间）。

---

## 2026-11-27　真实模型验收：MNIST MLP（CPU 训练 → TPU 推理）

布局修好后第一次跑真实模型。数据用仓库自带的 `sample_data/mnist_*.csv`
（20000 训练 / 10000 测试，784→128→10），权重在 CPU 上训 3 个 epoch（Adam），
再把同一份权重搬到 TPU 做推理，与 CPU 逐元素比对。

| 指标 | 结果 |
| --- | --- |
| CPU 准确率 | 0.9448 |
| TPU 准确率 | 0.9448（完全相同） |
| 预测一致率 | 100%（冷、热两次与 CPU 都一致） |
| 最大 logit 差 | 7.6e-06 |
| 耗时（10000 张） | CPU 95 ms；TPU 冷启动 861 ms / 热态 **20 ms** |

热态 TPU 约为 CPU 的 4.75 倍；冷启动几乎全是首次编译（4 个 kernel），这是编译型后端的正常形状。

分项（1000 张/批，热态）：

| 算子 | 耗时 |
| --- | --- |
| matmul 1000×784×128 | 0.32 ms（0.63 TFLOPS） |
| 广播 add | ~0.29 ms |
| relu | ~0.25 ms |
| to_tensor（3 MB H2D） | ~1–2 ms |

matmul 只有 0.63 TFLOPS，远低于 4096³ 的 28.7：形状瘦长（N=128）+ HIGHEST 三趟模拟，
MXU 吃不满；而 add/relu 基本就是 171 µs 的调度地板。这两点再次说明
**小算子的端到端瓶颈是 dispatch，不是算力**，Custom Engine 仍是下一个杠杆。

新增 `tests/test_mnist.py`（已在 `setup_colab.sh` 里串上）。

### 跨框架验收（新增 benchmarks/cross_framework.py）

用户要求"每个环节用同等的 torch 代码对比精度，性能接近持平才算可提交"。落地成一个脚本：
同一份 MNIST、同一组权重（torch-cpu 训练）、同一循环，跑 torch-cpu / torch-tpu / paddle-tpu，
每个后端独立进程（两个 PJRT 客户端不能共存，父进程只做 npz 比对）。

实测（10000 张）：

| backend | acc | max|Δlogit| vs cpu | 预测一致 | cold | warm |
| --- | --- | --- | --- | --- | --- | --- |
| torch-cpu | 0.9305 | 0 | 1.0000 | 8.1 ms | 8.1 ms |
| torch-tpu | 0.9303 | 2.7e-02 | 0.9997 | 750.8 ms | 129.5 ms |
| paddle-tpu | 0.9305 | 3.8e-06 | 1.0000 | 869.1 ms | 28.9 ms |

两个反直觉的点：

1. **torch-tpu 的 f32 matmul 默认是 bf16**（与 CPU 最大差 2.7e-02），我们默认 HIGHEST
   （3.8e-06）。不对齐档位谈性能没有意义。
2. **单算子我们慢、整循环我们快**：`matmul 1000x784x128` 单算子 0.29 ms vs torch 0.12 ms；
   但带 H2D/D2H 的 10 批循环，我们 28.9 ms vs torch 129.5 ms。原因是 torch-tpu 的 lazy 图
   在每批 `to(device)`/`cpu()` 处开销更大。**所以性能结论必须基于完整循环。**

验收门槛（已写进 benchmarks/README）：

- 精度（硬）：|Δacc| < 1e-3、预测一致 > 99.9%、max|Δlogit| < 1e-2；
- 性能（分阶段）：Phase 1 要求 warm 不慢于 torch-tpu 且不回退；Phase 3（Custom Engine 后）
  要求 ≤ torch-tpu 的 1.1 倍。当前 Phase 1 已满足（0.22x）。

---

## 2026-11-27　Custom Engine 起步

### 1. 先量化收益（benchmarks/pjrt_bench 新增 chain_*）

把 MNIST MLP 的 5 个算子（matmul → 广播 add → relu → matmul → 广播 add）分别用
"5 个 executable 逐算子执行"和"1 个融合 HLO 一次执行"跑：

| 指标 | 值 |
| --- | --- |
| 逐算子（5 次 Execute） | 1.024 ms |
| 融合（1 次 Execute） | **0.212 ms** |
| 加速 | **4.83x** |
| 输出差异 | 0（完全一致） |
| 首次编译 | 666 ms（5 个）vs 1218 ms（1 个） |

这印证了 171 µs/op 的调度地板：融合的收益就是把 5 次 dispatch 压成 1 次。

### 2. 打通"插件注册 PIR pass"这一关

- wheel 里有完整 PIR 头（`paddle/pir/include/**`、`paddle/fluid/pir/**`），但没有 glog 头，
  而 `pir/include/dialect/shape/utils/dim_expr.h` 只是 `#include "glog/logging.h"`、并未使用。
  加一个空的 `poc/xla-plugin/third_party/glog/logging.h` 即可编译。
- `REGISTER_IR_PASS(...)` 从插件 .so 注册进 libpaddle 的全局 pass registry；
  `FLAGS_enable_custom_engine="tpu_op_marker_pass"` 能真正触发（`engine/tpu_passes.cc`），
  日志显示模块 region 有 4 个 op，静态图结果正确。

也就是说，**不需要 fork Paddle 也能挂 translate pass**，Custom Engine 的接入路径成立。

### 3. 剩余实现清单

1. marker pass：给可支持的 op 打标记（add/multiply/relu/matmul，静态 shape）；
2. extract pass：把连续的标记 op 收进 `tpu_engine_op`（带 region，参考 GCU `custom_engine_op.cc`）；
3. `custom_engine_op_lower`：把 op 的类型改写成 `AllocatedDenseTensorType`、设置 kernel key；
4. `graph_engine_build`：遍历 region 里的 PIR op → 生成 StableHLO（复用 `hlo.h` 的 emitter）；
5. `graph_engine_execute`：指令的输入/输出 tensor ↔ PJRT buffer，一次 Execute。

### 4. marker + extract 两个 pass 已打通（同日）

`engine/tpu_passes.cc` 现在注册两个 pass：

- `tpu_op_marker_pass`：给 `pd_op.add/multiply/subtract/relu/matmul` 打 `__l_tpu__`；
- `tpu_sub_graph_extract_pass`：用 Paddle 自带的 `pir::DetectSubGraphs` + `pir::ReplaceWithGroupOp`
  把连续标记的 op 收成一个 `builtin.group`（不用自己写圈图算法）。

验证（`FLAGS_enable_custom_engine="tpu_op_marker_pass,tpu_sub_graph_extract_pass"`，
`TPU_ENGINE_DEBUG=1`）：

```
[tpu-engine] marked 3 op(s)
[tpu-engine] detected 1 group(s)
[tpu-engine] grouping 3 ops: pd_op.matmul pd_op.add pd_op.relu
(%3) = "builtin.group" [id:21] () {} : () -> tensor<4x8xf32>
```

执行到 `pd_op_to_kernel_pass` 报 `op [builtin.group] kernel output args (0) defs should
equal op outputs (1)`——这是**预期**的：`builtin.group` 需要我们的 `custom_engine_op_lower`
改写成本设备的 engine op。下一个断点非常明确。

### 5. 下一步（lower / build / execute）

1. `custom_engine_op_lower`：拿到 `C_CustomEngineLowerParams`（operation 即 `builtin.group`），
   用 `map_op_pair` / `map_value_pair` 记录内部 op 与 value 的映射，重建一个带
   `AllocatedDenseTensorType` 输出、带 `input_names`/`output_names` 属性的 engine op；
2. `graph_engine_build`：从 instruction 的 `Operation()` 遍历 region，按 `hlo.h` 的 emitter
   生成一个 StableHLO module 并 `PjrtRuntime::Compile`；
3. `graph_engine_execute`：把 `GetEngineValueToTensors()` 里的 `phi::DenseTensor*` 与
   PJRT buffer 对接（复用 `device_buffer.h` 的 `ToDevice`/`SetDevice`），一次 Execute。

### 6. `custom_engine_op_lower` 已跑通（同日）

补齐了第三段：`engine/engine_op.cc` 定义 `custom_engine.tpu_engine` op（注册进 Paddle 自带的
`CustomEngineDialect`），并实现了 `tpu_replace_with_engine_op_pass`
（`CombineOp → engine_op → SplitOp`，把 group 的 region 搬进 engine op）。

关键坑：

1. **op 名必须以 `custom_engine.` 开头**。Paddle 靠这个前缀识别"这是子图引擎 op、该走
   `custom_engine_op_lower` 而不是找 kernel"。一开始叫 `tpu_engine.tpu_engine_op`，lower 根本不会被调用；
2. `builtin.group` 的 result 是普通 `DenseTensorType`（不是 VectorType），replace pass 要分别处理；
3. `OpInfoTuple` 在**全局命名空间**（`op_yaml_info.h` 里在 `namespace paddle` 之前声明），不是 `paddle::dialect::`。

现在的链路（`FLAGS_enable_custom_engine` 三个 pass 全开）：

```
[tpu-engine] registered custom_engine.tpu_engine
[tpu-engine] grouping 3 ops: pd_op.matmul pd_op.add pd_op.relu
[tpu-engine] replaced group with custom_engine.tpu_engine (3 inputs, 1 outputs)
[tpu-engine] lowered -> custom_engine.tpu_engine (1 inputs, 1 outputs)
[tpu-engine] graph_engine_build not implemented yet (op custom_engine.tpu_engine)
```

lower 里 `ProcessBlock` 把内部 op 全部改写成了带 `AllocatedDenseTensorType` 的形态
（输入变成 1 个 vector 输入，输出 1 个 vector 输出）——这正是 build 阶段要遍历的 region。

**当前输出不可信**（build/execute 还是 stub，返回 C_FAILED），下一步就是这两个函数。

### 7. build / execute 尝试：卡在 vector 结果与指令输入映射（代码已回退）

这一轮把 `graph_engine_build` / `graph_engine_execute` 写出来试了一遍，**未跑通，代码已回退到
`custom_engine_op_lower` 可用、build/execute 仍是 stub 的状态**。已确认的事实：

1. **lower 之后 region 里的 op 不是 `pd_op.*`**，而是 `pd_kernel.phi_kernel`，原始算子名在
   `op_name` 属性里，且带尾下划线（`pd_op.add_`、`pd_op.relu_`）。build 里要
   `op.attribute<pir::StrAttribute>("op_name").AsString()` 再去掉尾部 `_`。
2. `AllocatedDenseTensorType` **没有** `dense_tensor_type()`；直接读 `.dims()` / `.dtype()`。
3. 执行阶段报 `The op result index [0] must less than results size[0]`，
   指令名是 `custom_engine.group_op`——说明 **engine op 的 vector 结果与
   `CustomEngineInstruction` 的输入/输出映射对不上**。GCU 靠 `KernelContext`（CombineOp 的
   vector 输入 + SplitOp 的输出）来对齐，我的实现是从 `GetEngineValueToTensors()` 拍平取的，
   顺序/层级不对。

下一步建议：照 GCU 的 `gcu_engine_compiler.cc`（538 行）里对 `kernel_ctx` 的处理方式重写
execute 的输入输出映射，而不是自己猜 vector/标量层级。

### 8. 收尾核对（2026-11-27 19:2x UTC）

- `third_party/` 在 `.gitignore` 里（给 scripts/reproduce.sh 的参考仓库用），导致 glog 的空 stub
  之前**没被提交**。已移到 `poc/xla-plugin/compat/glog/logging.h`，干净克隆可正常构建。
- 干净克隆验证：`git clone` → `poc/xla-plugin/build.sh` → `paddle.add` 结果 `[4. 6.]` ✅。
- 已知小问题：进程退出时偶发 core dump（PJRT 析构阶段），不影响计算结果，暂不处理。

## 2026-11-30　算子扩充：subtract / divide / scale

新容器重建环境（pip paddle 3.3.1 → `build.sh` → `test_ops` / `test_mlp`）耗时约 3 分钟，
说明 `setup_colab.sh` 的路径是可靠的；基线全 PASS。

本轮新增 3 个 kernel，均为逐算子路线（Route A）的直接复制，验证"加一个算子"的成本边界：

- `subtract`：f32/f64/i32/i64，复用 `BuildBinary` / `BuildBroadcastBinary`（广播走 `broadcast_in_dim`）；
- `divide`：f32/f64，同上（StableHLO `divide` 对整型是截断语义，暂只开放浮点）；
- `scale`：f32/f64，支持 `bias_after_scale` 两种语义，新增 `hlo.h::BuildAffine`，
  常量用 splat 形式（`dense<literal> : tensor<...>`），不需要额外 broadcast。

两个值得记的结论：

1. **带属性的 phi kernel 能走同一套注册宏**。`scale` 的参数是 `phi::Scalar` / `bool`，
   CAPI 层有 `PD_Attr<phi::capi::Scalar>` 特化，编译与派发都正常。
2. **`transpose` 的属性类型本来就能过**：最初以为 CAPI 只特化了 `std::vector<int64_t>`，
   实际上 `int` 就是 `int32_t`，`PD_Attr<std::vector<int32_t>>` 已经存在，直接注册即可。
   `transpose` 随后作为第 4 个新算子加入（见下）。

测试：`test_ops.py` 增加 7 条断言（广播、i32、跨算子链、scale 两种 bias 顺序），全 PASS；
`test_mlp.py` 回归 PASS（max abs err 2.75e-06，5 op 1.74 ms/iter）。

### transpose（同日）

`kernels/transpose_kernel.cc` + `hlo.h::BuildTranspose`：支持任意维度置换（f32/f64/i32/i64），
校验 perm 是合法排列。这样 attention 里常见的 `[B, H, T, D] <-> [B, T, H, D]` 就能走了。
测试：3-D `[2,0,1]` 与 i32 2-D 各一条，全 PASS。

当前算子清单（Route A）：`add` `subtract` `multiply` `divide` `scale` `relu` `transpose` `matmul`。

## 2026-11-30　案例调研：音频 SVC/SVS 负载在 TPU 上的可行性

新增 `docs/case-study-audio-svc.md`，以 Paddle 的零样本流式变声项目（Conan）为样本，
做负载画像而不是改那个仓库。核心结论：

1. **FFT 不再是阻塞项**。实测 JAX/libtpu：`jnp.fft.rfft` 在 TpuDevice 上编译执行成功，
   64×1024 仅 0.054 ms、8×16384 仅 0.076 ms。所以 `paddle.signal.stft` 有实现路径
   （framing + `stablehlo.fft` RFFT，`complex64` ↔ `PJRT_Buffer_Type_C64`）。
2. 三段式里 **内容提取器蒸馏最适合先上 TPU**（算子面最小、chunk 静态、模型小），
   声码器次之（conv2d + GAN 判别器 + STFT），主模型最后（CVQ 的 topk/gather、cumsum）。
3. **实时流式推理不应放 TPU**：逐算子 dispatch 171 µs/op × 每 chunk 数百算子，
   与 A100 上 37 ms 端到端的目标不在一个量级。
4. 缺口约 15 个 P0/P1 算子（conv1d/conv2d 占一半工作量），其余都是 reduce / 元数据 / elementwise。

这条调研也给 Route A 的定位补了一句实话：**先覆盖算子，再谈性能；验收靠 CPU/TPU 逐层对齐。**

## 2026-11-30　conv1d / conv2d 与 CI

### 1. 卷积：一个 kernel 覆盖 1-D 和 2-D

Paddle 3.x 把 conv 合并成统一 kernel（`strings libpaddle.so | grep '^conv$'`，只有 `conv`），
签名带 `padding_algorithm`。`kernels/conv_kernel.cc` 直接生成 `stablehlo.convolution`：

- `dim_numbers = [b, f, 0(, 1)]x[o, i, 0(, 1)]->[b, f, 0(, 1)]`
  （Paddle filter 是 `(O, C/g, K...)`，StableHLO 要 `(spatial..., i, o)`）；
- `feature_group_count = groups`，因此 HuBERT 的 depthwise conv（`groups=16`）直接可用；
- `padding_algorithm` 支持 `EXPLICIT`（1 个/2 个值两种写法）、`SAME`、`VALID`。

验证：1-D 四种配置（baseline / stride2+pad1 / dilation2+pad2 / groups=3）与 2-D 两种
（1×1 通道混合、stride2+groups2）全部与 numpy 参考一致，误差 ≤ 1.2e-7。

### 2. CI：不依赖 TPU 的三层检查

参考 PaddleCustomDevice 各后端（GCU/MLU/IXUCA/SDAA）的做法——它们把 Python 用例和
风格检查放进 CI，硬件跑在自建 runner 上。我们没有 TPU runner，所以 CI 只覆盖"不需要设备"的部分：

| job | 内容 | 能抓到什么 |
| --- | --- | --- |
| `style` | flake8（`.flake8`，忽略 E501） | 语法/未用变量/导入 |
| `hlo-unit` | 编译并运行 `tests/test_hlo.cc` | HLO emitter 的回归（op 名、维度、类型、perm、conv 参数） |
| `build-plugin` | `pip install paddlepaddle==3.3.1` + 编译 probe 与插件 | 头文件/ABI 变更导致的编译失败 |

`hlo-unit` 是这次特意加的：它把"生成 MLIR 文本"这件事变成可断言的纯函数测试，
不需要 TPU、不需要 paddle，几秒钟跑完。TPU 上的真实用例仍由 `tests/test_ops.py` 负责。

## 2026-11-30　softmax / gelu 与三个 StableHLO 坑

`softmax`（任意 axis）、`gelu`（erf 精确版 + tanh 近似版）已加入，测试全 PASS。
踩到的三个坑都值得记：

1. **没有 `stablehlo.exp`，只有 `stablehlo.exponential`**。写完先报 `custom op 'stablehlo.exp' is unknown`。
2. **没有 `stablehlo.erf`，但 `chlo.erf` 可用**——前提是**必须写结果类型**：
   `chlo.erf %x : tensor<2x3xf32> -> tensor<2x3xf32>`。漏掉 `-> ...` 会被当成未知 custom op。
   这个写法是直接看 JAX 的输出得到的：`jit(erf).lower(x).compiler_ir(dialect='stablehlo')`
   里就是 `chlo.erf`，说明 XLA 的编译管线本身就做 CHLO 合法化。**以后拿不准的 op，先问 JAX 的 IR。**
3. **`dense<...>` 不认带符号的十六进制浮点**（`-0x1.fffffep+127` 解析失败），负无穷初始化改用
   `-3.402823466e+38`。

另外两个实现细节：

- `stablehlo.reduce` 用 generic form 最稳（pretty form 的 `applies` 语法版本差异大）；
- `broadcast_in_dim` 可以直接吃 rank-(n-1) 的 reduce 结果，**不需要先 reshape**，
  只要 `dims` 列出保留下来的轴即可。

顺带验证了 reduce 的初始化常量必须用标量张量（`tensor<f32>`，不是 `f32`）。

## 2026-11-30　layer_norm / 批量 matmul / 视图 materialize

这一轮把"Transformer block 需要的东西"补齐了，`test_ops.py` 新增一条
`conv1d -> layer_norm -> gelu -> matmul -> softmax` 的端到端链，全 PASS。

### 1. layer_norm

`reshape(M, N)` 后 reduce 求均值/方差，`rsqrt(var + eps)`，再乘 scale 加 bias，
最后 reshape 回去。新增 `hlo.h::BuildLayerNorm`。

**注意**：Paddle 的 kernel 签名要求同时产出 `mean` / `variance` 两个张量。
当前实现只 `Alloc` 不填值——前向不会读它们，但**反向会**。这是"前向可用、反向未实现"
的明确边界，不是隐藏 bug。

### 2. matmul 支持批量维

- `y` 是 2-D：把 `x` 的 leading dims 摊平成 `(B*M, K)`，一次二维 dot，再 reshape 回去；
- `x` / `y` 前导维相同：`dot_general` 带 `batching_dims = [0] x [0]`。

覆盖了 attention 的 `(B,H,T,D) @ (B,H,D,E)` 和 `(B,T,D) @ (D,E)` 两种最常见形态。

### 3. 最大的坑：Paddle 的 transpose 是**视图**

`t.transpose([0,2,1])` 不改数据指针，只改 strides（实测 `data_ptr` 相同、strides 变了）。
于是下游 kernel 拿到的是"非连续张量"——我们按紧凑布局读就会读到原始顺序，结果全错。

修法：`DeviceOf()` 先判连续，不连续时用 `stablehlo.gather` 按 strides 重新索引。
索引张量用 `iota` 生成（`iota(d) * stride_d` 求和），不依赖 host 常量，任意 rank 通用。
配套在 `device_buffer` 加了 `DeviceShape(ptr, &dims)`，用来拿到基础 buffer 的真实形状
（因为视图和基础张量共用同一个指针，缓存里存的是基础形状）。

### 4. 其它两个 API 细节

- `paddle::optional<DenseTensor>` 没有 `has_value()`，用 `get_ptr() != nullptr`；
- 浮点 `dense<>` 里的整数要写成 `4.0`，写 `4` 会报 "add a trailing dot"。

### 5. 新增 contiguous kernel

`matmul` 之类要求紧凑输入的算子会触发 `contiguous`。实现是 `input + 0`
（零作为运行期输入，编译器无法折叠成别名），避免两个张量共享同一个 PJRT buffer。

## 2026-11-30　可移植性：为 Kaggle / 非 Colab 环境做准备

三处环境假设被去掉，目的是让同一份代码在 Colab（1 chip）、Kaggle（v3-8）、GCP 上都能用：

1. **`build.sh` 探测 PJRT 库**：`PXLA_PJRT_LIB` > `LIBTPU_DIR`（旧参数，兼容 CI）>
   `python -c "import libtpu"` > glob `/usr/local/lib/python3*/dist-packages/libtpu/libtpu.so`。
   全失败时仍能编译，只把默认路径写成占位符并提示运行时设置 `PXLA_PJRT_LIB`——
   这样"没装 libtpu 的机器"也能验证编译正确性。
2. **设备数守卫**：插件导出 `extern "C" int pxla_tpu_device_count()`，
   `tests/device_utils.py` 用 ctypes 调它；`tests/test_devices.py` 在单卡时打印
   `SKIP multi-device collectives` 并返回 PASS。多卡用例以后接进来就不会在单卡环境变红。
3. **`setup_colab.sh` 参数化**：`PADDLE_VER` / `PYTHON` / `PIP_FLAGS`（Kaggle 无 root 用 `--user`）；
   无 TPU 时跳过 probe 与设备测试，只做 CPU 可做的检查。

验证：在本容器（v5e-1）整套跑通——probe `[11,22,33,44]`、`test_devices` PASS(skip)、
`test_ops` PASS、`test_mlp` PASS。

另外记一条 Kaggle 特有的坑：Kaggle 的 TPU 环境默认给 TF/JAX，**同一个进程里 import
jax/tensorflow 会和我们的 custom device 抢 PJRT client**，测试脚本必须避免，必要时拆子进程。

## 2026-12-03　Custom Engine 打通：子图 → 一张 StableHLO → 一次 Execute

路线 B 的 `graph_engine_build` / `graph_engine_execute` 不再是 stub。现在开三个 pass：

    FLAGS_enable_custom_engine="tpu_op_marker_pass,tpu_sub_graph_extract_pass,tpu_replace_with_engine_op_pass"

`matmul + add + relu` 会被收成一个 `custom_engine.tpu_engine` op，整块翻译成一张
StableHLO，PJRT 编译一次、执行一次。`tests/test_engine.py` 同时跑逐算子与融合两条路径，
覆盖十种形态：2-D matmul、批量×批量、批量×2-D、两层 MLP（六算子一个 region、五个
输入）、gelu、softmax、layer_norm（三输出）、双输出 region、pad、concat。结果全部与逐算子一致（≤3.8e-06），
稳态 1.33–1.57 ms → 0.81–1.03 ms，1.2–2.44x——算子越碎、断点越多，融合收益越大
（MLP 2.44x、gelu 1.84x）。

### 分层：翻译放在 translate 时，运行期只搬 buffer

关键决定是**把 IR 翻译提前到 `tpu_replace_with_engine_op_pass`**，而不是在
`graph_engine_build` 里遍历 kernel 方言的 region：

- 翻译需要 shape 与属性，`pd_op.*` 阶段两者都是静态的；到了 kernel 方言还要反查 op 信息。
- 翻译失败时还没动过 IR，直接 `return false` 不融合即可，天然实现"翻译不出来就逐算子兜底"。
- 文本挂在 engine op 的 `tpu_hlo` 属性上，跟着 lower 的 attribute 复制走；build 只 `new` 一个
  `{mlir, output_dims}`，execute 只做 alloc / upload / Execute / adopt。

`engine/hlo_from_pir.h` 是纯 header 的发射器，支持 add/subtract/multiply/divide（NumPy 广播）、
relu、gelu（erf/tanh 两版）、softmax（任意 axis）、layer_norm（同时产出 out/mean/variance）、
pad、concat、matmul（任意 rank≥2：同 rank 走 batching_dims，x 带 batch 而 y 为 2-D 时摊平 batch 维；
含 transpose_x/y 与精度档位）。新增算子只要在这里加一个分支。

### 踩到的五个坑

1. **`op->results()` 不是子图内部的值**。GroupOp 有自己的 result，内部值通过 `cf.yield`
   返回；把 group result 当 SSA 名去查一定查不到。正确做法是从终结子的 operands 取，
   单个 `pir::CombineOp` 操作数还要再摊开成元素。
2. **翻译失败时不能在 `rewriter.Build` 之后返回 false**。先建了 `CombineOp` 再放弃，
   会留下一个悬空 op，后面报 `kernel output args (0) defs should equal op outputs (1)`。
   顺序必须是"先翻译、后改 IR"。
3. **`DenseTensor::data<T>()` 会校验 dtype**。拿 `data<uint8_t>()` 去取 f32 张量会抛
   `The type of data we are trying to retrieve (uint8) does not match (float32)`；
   引擎侧要用无类型的 `data()` 再 `const_cast`。
4. **`dot_general` 的 batching_dims 必须写在 contracting_dims 之前**。顺序写反会报
   `custom op 'stablehlo.dot_general' expected 'precision'`（pretty form 的属性顺序是固定的）。
5. **engine output 在 execute 时还是没有 shape 的**。instruction 不跑 infermeta，
   `tensor->dims()` 为空、`data()` 为 0，直接 Alloc + SetDevice 会得到空张量。
   在 build 时从 `AllocatedDenseTensorType` 记下静态 shape，execute 里先 `Resize` 再 `Alloc`。

### concat：把 AxisTensor 常量折叠掉

`pd_op.concat` 的轴在这版 Paddle 里不是属性，而是 `pd_op.full` 产出的 `tensor<1xi32>`
输入；`pd_op.full` 的 `value` 又是 **DoubleAttribute**（不是 Int32/Float）。做法：

1. 抽取输入时把 `pd_op.full` 产生的 int 标量当编译期常量跳过（发射器自己读出来）；
2. concat 发射器从操作数 1 的 producer 读 axis；
3. 内层 `builtin.combine`（concat 的输入列表）要在抽取时摊平——engine op 的输入只能是
   扁平的 `Vector<DenseTensor>`，嵌套 vector 会被 Paddle 直接拒绝
   （`Only support Vector<DenseTensor> now, not support vector<...>`）。

concat+relu 与 numpy 完全一致（0 error），融合 0.89 ms。

### pad：没有逐算子 kernel 的算子也能靠融合跑

`pd_op.pad` 进了发射器（`stablehlo.pad`，low/high/interior 由 `paddings` 属性展开）。
两处版本差异：填充值在本版 Paddle 里是**第二个输入张量**（`tensor<1xf32>`）而不是
`pad_value` 属性，需要 reshape 成标量再用；`paddings` 仍是属性，按 (before, after) 逐维
排列。插件本身没有 pad kernel，所以这是一个**只走融合**的用例：`tests/test_engine.py` 里
标记 `fused_only`，只与 numpy 比对，pad+relu 融合后 1.72x。

### 多输出 region：return 的类型列表不带括号

一个 region 同时产出 `relu(z)` 与 `gelu(z)` 时，engine op 有两个输出，`RunMulti` 一次拿回
两个 buffer。实测与逐算子一致（3.3e-07），1.74x。踩到一个语法坑：`func.func` 的返回类型
写成 `-> (T, T)`，但 `return` 后面的类型列表**不能**带括号（`return %a, %b : T, T`）。

### layer_norm：三输出也要全部命名

`layer_norm` 有三个 result，融合时不能只翻译 `out`——region 的 `cf.yield` 会把三个值都
交出来。做法是：reshape 到 `(rows, cols)` 后求 mean/variance，`rstd` 与 scale/bias 都在
扁平域里算完，再把 mean/variance reshape 回各自的静态 result shape（Paddle 可能给
`[2,4,1]` 这种带 1 的形状，按元素数校验）。scale/bias 支持标量、`[cols]`、以及元素数为
`cols` 的多维张量。实测 3.6e-07 对齐，融合 1.44x。

### softmax / gelu 也进了发射器

`softmax` 用 reduce(max) → broadcast → subtract → exponential → reduce(add) → divide，
axis 支持任意维（reduced 维度用显式轴列表广播，不能依赖右对齐）；`gelu` 同时支持
`chlo.erf` 精确版与 tanh 近似版。两者与逐算子结果一致（2.1e-07 / 1.4e-06），
融合后 1.62x / 1.84x。

### 顺带补的运行时能力

- `PjrtRuntime::RunMulti()`：多输出程序（func 返回 tuple）一次拿回所有 buffer，
  单输出 `Run()` 改成它的特例。
- 非连续输入（transpose 视图）复用逐算子那套 `stablehlo.gather` materialize。

### 现状与下一步

- 融合白名单 = 发射器支持集：add/subtract/multiply/divide/relu/gelu/softmax/layer_norm/
  pad/concat/matmul（含批量与摊平）；int 标量常量（如 concat 的 axis）在抽取阶段折叠。
  未支持算子会让整个 group 放弃融合，不会产生错误结果。
- 下一步优先补 concat/pad/cast/slice 这类能减少断图的算子，再拿真实模型量
  "每个模型断几次图"。layer_norm 的 mean/variance 现在已按静态 shape 产出（前向可用）。目前 `test_engine.py` 的 MLP 用例已经是 6 算子/1 region，
  且只用了 5 个图输入——可当作后续断图统计的基线。

## 2026-12-05　slice 与 reshape 家族：把常量边界从 program args 里摘出来

补齐了发射器的 `slice` / `reshape` / `squeeze` / `unsqueeze`，pass 白名单同步。

**slice 的坑在操作数形态**：`starts` / `ends` 不是属性、也不是标量，而是
`pd_op.full_int_array` 产出的 int64 张量，值挂在 `value` 的 `ArrayAttribute` 上。
之前只折叠"1 元素 int 常量"（concat 的轴），于是一维切片能进融合、多轴切片的
`[N]` 常量会变成 engine 的 i64 program arg，而 `BuildHloForGroup` 要求所有输入与
输出同 elem，结果整段放弃融合——现象是"看起来支持 slice，实际多轴就不融合"。

现在 `ConstantIntVector` 统一读 `full_int_array` 与 `full` 标量，`IsIntConstantTensor`
把任意 int32/int64 常量张量都视为编译期元数据，不再进 program args。切片的
Python 语义（负数下标、越界钳制）在发射器里显式归一化，再去生成 `stablehlo.slice`。

`reshape` / `squeeze` / `unsqueeze` 共用一条分支：infermeta 已经把静态 `out_dims`
算好，只要元素数不变就发一条 `stablehlo.reshape`——`reshape` 的 shape 输入是常量
还是动态张量都不影响，因为它们本来就不参与计算。

另外记一条 API 事实：`paddle.slice` 的 Python 形参里**没有** `decrease_axis`（那是
op 属性），模型里的"降维切片"表现为 `slice` + `squeeze` 两个 op；发射器仍保留
`decrease_axis` 分支，直接构造的 op 也能翻。

验证：`tests/test_engine.py` 增至 12 例，新增 `slice`（两轴）与 `slice_squeeze`
（slice + squeeze），与 numpy 误差 0；`test_ops` / `test_mlp` PASS，flake8 干净。

## 2026-12-05　cast：混合 elem 的输入，与一个未解释的 fetch 尺寸错配

`pd_op.cast` 用 `stablehlo.convert` 桥接。为了让 `int64 索引/权重 -> f32` 这类
"进图就转"的形态能融合，改了两处假设：

1. **子图输入不再要求和输出同 elem**。签名按值自己的类型写，`Emitter` 多一张
   `elems` 侧表（缺省是整块的 elem），cast 例外地先于"输出 elem 必须等于工作 elem"
   的检查。
2. **工作 elem 取输入里出现次数最多的浮点类型**，而不是输出类型。否则
   `f32 计算 -> cast f64 输出` 会让所有算术算子都撞上"mixed element types"。

`cast_in`（int64 `[2,6]` -> cast f32 -> relu）误差 0，稳过。

**未解释的问题**：`matmul + add -> cast f64` 能融合、HLO 也正确
（`func.func @main(...) -> tensor<4x8xf64>`，最后一条 `stablehlo.convert`），
但取回结果时宿主侧只给了 128 字节（f32 `[4,8]`）去接 256 字节的 f64 buffer，
`PJRT_Buffer_ToHostBuffer` 报 `dst_size must be >= 256, got 128`。也就是说
engine 输出 var 的 dtype 仍按工作 elem（f32）分配，没跟着 group result（f64）走。
下一步应查 `custom_engine_instruction` 里输出 var 的注册路径（GetEngineOutputs
对 region 内 value 的映射），而不是发射器。该用例暂时留在测试套件外。

### 后续：给"宽窄不一致"加一道显式守卫

实测把 `f32 区域 -> f64 输出` 的 var 打出来：`graph_engine_build` 之后，
engine 输出 value 的类型是 f64，但 `execute` 拿到的 DenseTensor 还是 **f32**
（`phi_dtype` 与 HLO 的 f64 不一致）。于是 256 字节的 f64 结果被写进 128 字节的
f32 var——**静默堆越界**，直到 fetch 才以 `dst_size must be >= 256` 暴露。

反过来 `f32 区域 -> f16 输出` 是"var 偏大"：HLO 只写前一半字节，结果仍然正确。
所以判据不是"类型相等"，而是"发射的元素宽度不能超过 var 的元素宽度"：

- 发射时把每个输出的 dtype 记到 engine op 的 `tpu_hlo_out_dtypes` 属性上；
- `graph_engine_build` 转存进 program；
- `graph_engine_execute` 在 Adopt 之前比较 `ElemBytes(emitted) > ElemBytes(var)`
  就抛错，错误信息直接说明"加宽输出类型的 cast 暂不能融合，把它留在组外"。

这样 f64 那条从"堆越界 + `dst_size` 报错"变成一句可读的 `PreconditionNotMet`；
13 个用例与 `test_ops`/`test_mlp` 仍全绿（说明 f32 路径没有误伤）。

仍未解决的是根因：`ProcessBlock` 把 region 里 `cast` 的输出类型按输入类型重算了，
`GetEngineOutputs()` 拿到的 var 因此是工作 elem 而不是 cast 的目标 elem。下一步
该看 `pd_op_to_kernel_pass` 对 custom engine region 内 value 的类型分配（而不是
`custom_engine_instruction`），并考虑在 lower 之后按 group result 的类型**回写**
engine 输出 value 的类型。

### 试着让"翻译失败"真的退回逐算子（未成功，已回滚）

先说结论：`BuildHloForGroup` 失败时 `return false` 并不能优雅兜底——group 会留在程序里，
下游 `pd_op_to_kernel_pass` 直接崩在
`builtin.group kernel output args (0) defs should equal op outputs (1)`。
复现：`concat` 的 axis 传一个 `pd_op.data`（运行期张量），发射器报
`group output is not a static dense tensor`，然后程序建不起来。

尝试在 pattern 里**反解 group**（模仿 `ReplaceWithGroupOp` 的逆操作：把 body 的 op
搬回 group 前面、用 `cf.yield` 的 operands 替换 group 的 results、再 `EraseOp`）。
两个坑，都没跨过去：

1. `terminator->operands_source()` 返回的是**按值返回的 range**，
   `std::vector<T>(r.begin(), r.end())` 里两个迭代器来自不同临时对象 → UB，
   打印出来的 yields 数量是 1121583 这种垃圾值。必须先 `auto r = ...` 绑定。
2. 绑定后不再出垃圾值，但 `MoveTo` 搬完再 `ReplaceOp`/`EraseOp` 会 **SIGSEGV**；
   改成"先收集 inner ops 到 vector 再搬"（避免边遍历边改 block）仍然留下 group，
   说明替换没有生效。怀疑与 group 的 result 是 `pir::VectorType`（对应
   `pir::CombineOp` 打包的 yield）有关，`ReplaceOp` 需要同时处理 vector 的拆包。

回滚了这部分，`return false` 保持原样。下次换思路：与其"事后反解"，不如
**事后不建**——在 extract pass 之前先做一次可翻译性预检（或让 marker 只标记
发射器确实支持、且 shape/属性/操作数形态都满足的 op）。另一个可选方向是
`pir::GroupOp` 是否自带 inline/ungroup 工具（`sub_graph_detector.h` 里只有
`ReplaceWithGroupOp`/`MoveUpstreamOpBeforeGroup`，没有逆操作）。

## 2026-12-05　断图实测（手工，一个 Transformer 层）

按"先量再补"的顺序，用一个 10 算子的 Transformer 层做了手工测量
（`TPU_ENGINE_DEBUG=1` 看 pass 日志，模型在临时脚本里搭，就没进仓库）：

    输入 [2,8,16] -> matmul(wqkv) -> split -> matmul(q,k^T) -> mul(0.25)
      -> softmax -> matmul -> matmul(wo) -> add(x) -> layer_norm -> gelu

结果：`marked 8 op(s)`、`detected 3 group(s)`、最大一个 region 收了 6 个算子
（`softmax matmul matmul add layer_norm gelu`），整条链只断 2 次左右——
`split` 与 `mul` 一类"有 kernel 但不在发射器白名单"的算子会把链路切断。

同时确认了一个更要紧的事实：CNN 风格的块（conv2d -> relu -> conv2d -> transpose
-> mean -> softmax）跑不起来，卡在 `mean`（reduce）——**逐算子侧没有对应 kernel**，
而它也不在发射器白名单里。也就是说"断图"的真正代价不是 dispatch，而是
"断在哪就要求那里必须有逐算子 kernel"，否则整图建不起来。

下次优先级据此调整：先补发射器的 reduce/mean 与 split（两者都在常见算子里，
且发射器里都已经有 `EmitReduceAxis` 的现成实现），再考虑逐算子 kernel。

另：试写了一个自动统计断图的脚本（子进程 + 解析 `TPU_ENGINE_DEBUG`），
发现 Paddle 的 C++ 侧日志在 `subprocess` 管道里会丢（能抓到部分 `marked`，
抓不到 `grouping`），结果就是"0 个区域"的假数据，已删除，避免误导。
要做成工具的话得让插件把 pass 统计写到文件或通过 ctypes 读回来。

## 2026-12-05　发射器补 split 与 mean（断图的两处主要来源）

按断图实测的结论，两个最常切断链路的算子进了发射器：

- **`pd_op.split`**：一个 op 多个 result，按轴切片即可。输出形状自己就给出了每段的
  长度，累加得到 offset，最后校验总和等于输入该轴的长度。这个算子必须走
  `num_results > 1` 的特例分支，跟 layer_norm 一样在通用检查之前处理。
- **`pd_op.mean`**：轴**不是属性**，而是第二个操作数（`full_int_array` 产的
  `tensor<1xi64>`，`keepdim` 才是属性）。先沿各轴依次 reduce sum（降序，避免轴号
  位移），再除以元素个数；`keepdim=true` 时用 reshape 把被 reduce 掉的轴补回 1。

验证：`tests/test_engine.py` 增至 16 例，新增 `split`（三段切分后相加）、`mean`
（最后一轴）、`mean_keepdim`（axis=[1] + keepdim，走 reshape 分支），误差 1.5e-08 /
3.0e-08 / 0，其余用例不变，全套 PASS。

### 测试统一改用 pytest

`tests/test_engine.py` 改写成标准 pytest：用例表变成
`@pytest.mark.parametrize("case", ...)`，两条断言各成一个测试
（`test_fused_matches_numpy`、`test_fused_matches_per_op`），设备不可用时由
module 级 fixture `pytest.skip`。`CUSTOM_DEVICE_ROOT=... python -m pytest tests -q`
在本容器是 `24 passed`（16 个用例 + 8 个带逐算子对照的），耗时约 4 秒。

CI 的 `build-plugin` 作业多了一步 `pytest tests -q`：没有 TPU 时 `num_devices()`
返回 0（`device_utils` 里把 `CDLL` 的 `OSError` 也当成 0，避免"插件没编出来"
被误报成失败），测试自己跳过——但导入、flag 名、helper 签名这些错还是能在 CI 抓到。

`test_ops.py` / `test_mlp.py` / `test_devices.py` 仍是 `main()` 脚本（都带
`if __name__ == "__main__"` 守卫，pytest 收集时只 import 不执行），后续按同一风格
迁移。

全部测试套件改完：`test_ops.py` / `test_mlp.py` / `test_devices.py` 也从 `main()` 脚本
迁到 pytest（用例级 `assert`、`parametrize` 化的 conv1d / softmax 轴 / layer_norm 轴）。
本容器 `python -m pytest tests -q` 是 `46 passed, 1 skipped`（跳过的是多设备集合通信），
约 6 秒。

踩到一个只有"套件一起跑"才暴露的坑：`test_engine.py` 需要 `paddle.enable_static()`，
而静态模式是**全局**的，module fixture 结束后不关掉，后面 dygraph 的 `test_ops`
就会报 `'numpy' only can be called in dygraph mode`。修法：engine 的 fixture 用
`yield` + 收尾 `paddle.disable_static()`，dygraph 套件的 fixture 里也先
`paddle.disable_static()` 兜底。

`scripts/setup_colab.sh`、`build.sh` 的提示、README 的运行方式都改成 `pytest tests -q`。

## 2026-12-05　CI 分工：远端只做免 TPU 检查，TPU 检查本地跑

GitHub runner 没有 TPU，之前加的 `pytest` 步骤只会得到 `46 skipped`——看起来在测，
其实什么都没测。按"没有 TPU 就别假装有"的原则改成两段：

- **远端**（`.github/workflows/ci.yml`）：flake8、StableHLO emitter 单测、用 CPU
  paddle 头文件编译插件。全部不需要设备，跑一次约 80 秒。
- **本地**（`scripts/ci.sh`，新增）：flake8 → HLO 单测 → 编译插件 → `pytest tests -q`，
  一条命令跑完；`--no-build` 复用已有 `.so`。所有需要设备的断言都在这里。

实测：`bash scripts/ci.sh --no-build` 在本容器 `46 passed, 1 skipped`，约 10 秒
（含 flake8 与 g++ 单测）；远端三个作业全绿。

## 2026-12-05　翻译失败不再留下无法降级的 group

之前 `tpu_replace_with_engine_op_pass` 里翻译失败就 `return false`，把 `builtin.group`
留在程序里；`pd_op_to_kernel_pass` 随后报
`builtin.group kernel output args (0) defs should equal op outputs (1)` 直接崩。
换句话说"翻译失败退回逐算子"这个 L2 语义并不成立。试过事后反解 group（两次都
SIGSEGV），改成事前预检：

- `hlo_from_pir.h`：`BuildHloForGroup(block, ...)` 拆成
  `BuildHloForOps(ops, block, ...)`，`block` 传 `nullptr` 时不需要 `cf.yield`，
  输出直接按 op 自己的值查名字；输入收集抽成 `CollectGroupInputs()`，
  预检和替换 pass 共用，保证两边看到同一份参数表。
- `tpu_passes.cc`：`tpu_sub_graph_extract_pass` 用 `pir::AnalysisOutputs(group_ops)`
  拿到 group 边界，先跑一遍发射器，失败就不建 group。

回归用例 `concat_dynamic_axis`：axis 是运行期 `pd_op.data`，concat 输出形状动态，
预检报 `group output is not a static dense tensor`，两个算子保持逐算子并正确执行
（`48 passed`）。

## 2026-12-05　加宽 cast 不进融合区 + 逐算子 cast 内核

`matmul+add → cast(f64)` 的 HLO 一直是对的（`return tensor<16x8xf64>`），但
`graph_engine_execute` 拿到的 var 是 f32，`PJRT_Buffer_ToHostBuffer` 报
`dst_size must be >= 256, got 128`。查证过程：

- 在 lower 里 `ProcessBlock` 之后把 region 末尾 yield 的值 `set_type` 成引擎输出类型，
  execute 时该 value 确实报 phi_dtype=f64，但 `phi::DenseTensor` 仍是 f32。
- `phi::DenseTensor` 没有 `set_type`（只有 selected_rows/sparse/tensor_array 有），
  说明 var 是在 `ProcessBlock` 内部（`AddPlaceToValue`）按输入类型建的，
  lower 之后再改 value 已经晚了。

改法不跟 `pd_op_to_kernel_pass` 抢类型，而是把这条路径拆开：

- `kernels/cast_kernel.cc`：真正的逐算子 cast，`stablehlo.convert`，目标 elem 取
  `out->dtype()`；`build.sh` 注册。
- marker 新增 `IsWideningCast`：元素宽度变大的 cast 不标记（`ElemWidth` 比较静态类型），
  于是 `matmul+add` 照常融合、cast 单独跑。execute 的宽度守卫保留作兜底。

`cast_out` 用例重新启用并通过（numpy 与逐算子双比对），本容器 `50 passed, 1 skipped`。

坑：`stablehlo.convert %x : tensor<..> -> tensor<..>` 这种"裸"写法在这里解析失败
（`expected operation name in quotes`），必须写成 `: (tensor<..>) -> tensor<..>`，
和 region 内发射器保持一致。

## 2026-12-05　elementwise 发射器补齐

`pd_op.exp/abs/sqrt/rsqrt/tanh/neg/log` 走同一张"改名表"（`stablehlo.exponential`
是唯一的例外拼写），`pd_op.maximum/minimum/power` 并入二元分支（支持原有广播）。
marker 白名单同步。新增 `elementwise` 用例：`maximum(exp(x)+sqrt(abs(y)),
minimum(x,y))`，6 个算子、2 个输入、1 个 region，与 numpy / 逐算子一致。
本容器 `52 passed, 1 skipped`。

## 2026-12-05　expand（广播）发射器

`pd_op.expand` 的目标形状是 int 常量操作数，infermeta 已算进 out_dims，所以只需校验
"新形状是输入的右对齐广播"（秩不能变大、每个非 1 维必须相等），然后复用 `BroadcastTo`
（它会左侧补 1）。用例 `expand`：`[1,6] -> [4,6]` 再 relu，融合区 2 算子；expand 没有
逐算子 kernel，因此只与 numpy 比对。本容器 `53 passed, 1 skipped`。

## 2026-12-05　sigmoid 发射器

StableHLO 没有 sigmoid，按 `1 / (1 + exp(-x))` 用 negate/exponential/add/divide 拼；
不能复用 `EmitUnary` 的常量路径（那里没有标量常量），直接写 `stablehlo.constant dense<1.0>`。
用例 `sigmoid`：sigmoid + relu 两个算子一个 region。本容器 `55 passed, 1 skipped`。

## 2026-12-05　Hello world：MNIST 端到端，逐算子 vs 全图融合

`poc/xla-plugin/examples/mnist_end_to_end.py`：CPU 训练 784-128-10 MLP（Adam，3 epoch，
20000 张），同一张静态图跑两遍——passes 关（6 个逐算子 kernel）与 passes 开（整图一个
region）。权重作为 feed 传入，两条路径的上传成本一致。

本容器实测（v5e-1）：准确率都是 0.9448，概率逐元素完全相同（max diff 0）、预测一致率
1.000000；1000 张耗时 3.227 ms → 1.566 ms，**2.06x**。融合区是 6 个算子 / 5 个输入 /
2048 字节 HLO。

一个坑：训练走 dygraph，之后建静态图前必须 `paddle.enable_static()`，否则
`paddle.static.data` 直接报"In PaddlePaddle 2.x, we turn on dynamic graph mode by default"。

## 2026-12-05　Hello world 改成 nn.Layer + to_static

显式 `paddle.static.Executor` + 手搓 Program 的写法太老，示例改成：`nn.Layer` 组网 →
`paddle.jit.to_static(..., full_graph=True)`（SOT 出 PIR 程序）→ CPU 上用同一张图训练
（Adam/backward 直接作用于 to_static 返回的层）→ 权重搬到 TPU，再 to_static 一次做推理。

三个实测事实：

- **`full_graph=True` 是必需的**。默认 `full_graph=False` 时 to_static 保留 dygraph 回退，
  `tpu_op_marker_pass` 一个算子都标不到（`marked 0 op(s)`），融合不会发生。
- **`forward` 返回 logits**。第一版把 softmax 放进 forward，又拿概率喂
  `CrossEntropyLoss`，3 个 epoch 只降到 loss 1.54 / acc 0.9302；改成 logits + 推理侧
  套 `WithSoftmax` 后回到 loss 0.1998 / acc 0.9448。
- **to_static 训练与 dygraph 训练逐位一致**：小网络上 20 步的 loss 轨迹与权重最大变化
  完全相同（0.17481085658073425）。

融合仍然是 6 算子一个 region（matmul/add/relu/matmul/add/softmax，5 输入）。
参数作为 persistable 常驻设备后不再每次上传，1000 张从 3.227 ms 降到 1.535 ms（逐算子）
/ 0.553 ms（融合），**2.77x**；两条路径概率完全相同、预测一致率 1.000000。

## 2026-12-05　CPU / TPU 逐算子 / TPU 融合四路对照

`examples/bench_paths.py` 用同一份权重、同一 batch（1000 张）、f32 对 f32 测四条路径：

| 路径 | acc | 纯前向 ms | 相对 CPU | 含回拷 ms | 相对 CPU |
| --- | --- | --- | --- | --- | --- |
| cpu-dygraph | 0.9448 | 7.86 | 1.00x | 7.63 | 1.00x |
| cpu-static | 0.9448 | 7.95 | ~1.0x | 7.94 | ~1.0x |
| tpu-per-op | 0.9448 | 1.69 | 4.6x | 1.82 | 4.2x |
| tpu-fused | 0.9448 | 0.52 | 15x | 0.74 | 10x |

两次复跑波动 ~10%。结论：这个 MLP 只有 0.2 GFLOP/1000 张，CPU 的 7.8 ms 里大部分是
框架开销，TPU 赢在"6 次 dispatch → 1 次 Execute"；融合相对逐算子本身约 3x。

坑（浪费了半小时）：`set_state_dict` 对不上的 key 只 warning 不报错。给
`MnistMLP` 套一层 `WithSoftmax` 之后参数名变成 `model.fc1.weight`，直接喂
`{'fc1.weight': ...}` 会被静默跳过，准确率从 0.9448 掉到 0.10 却"跑得很正常"。
正确顺序是先 `MnistMLP().set_state_dict(state)` 再包 wrapper。

## 2026-12-06　conv 进融合区 + divide 白名单修复

两件事：

- **`pd_op.divide` 之前根本不会融合**。发射器早就支持它，但 `IsSupportedName()` 里漏了这个名字，
  marker 永远标不到。补上后 `divide` 用例（`relu(x / (|y|+0.5))`，3 算子）与逐算子一致。
- **conv 进 Custom Engine**。PIR 里 1-D/2-D 卷积都是 `pd_op.conv2d`：Conv1D 会自己补一个尾维
  （`[N,C,L] -> [N,C,L,1]`），所以发射器只认一个名字即可。发射器做的映射与逐算子
  `kernels/conv_kernel.cc` 完全一样：Paddle 的 `(O, C/groups, K...)` 过滤器布局要写成
  `dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]`，`paddings` 支持 per-dim / before-after
  两种写法，`SAME` 用 `(out-1)*stride + effective - in` 反推，并且用 infermeta 的输出尺寸做交叉校验，
  对不上就放弃融合。

**坑（花了约二十分钟）：`stablehlo.convolution` 的 `precision_config` 必须每个操作数写一项。**
只写一项（`[#stablehlo<precision HIGHEST>]`）能让 HLO 解析通过，但第二个操作数（权重）仍按默认精度，
TPU 就把 f32 卷积降到 bf16：`conv+bias+relu` 相对 f32 numpy 最大误差 **3.7e-2**（约 1%），
而单独的 conv 是 5.7e-6。写成两项
`precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]` 后立刻回到 1.9e-6。
排查顺序值得记：先确认 conv 单独融合是准的，再把 bias 作为常量输入排除「引擎传参」嫌疑，
最后才怀疑精度——而且 `precision` 这个旧拼写（matmul 用的那个）在 conv 上会解析失败
（`expected attribute value`），卷积要用 `precision_config = [#stablehlo<precision ...>]`。

用例：`conv2d`（conv+bias+relu，3 输入）、`conv1d`（`[N,C,L,1]` + stride 2 + pad 1）。
`tests/test_engine.py` 39 passed；本地 `scripts/ci.sh --no-build` 全量 **61 passed, 1 skipped**，
flake8 干净。conv1d 用例故意不用 `paddle.nn.functional.conv1d`：它内部会对权重插一个 `assign`，
TPU 没有这个 kernel，测试里直接按 PIR 的形态调 `conv2d` + `unsqueeze/squeeze`。

## 2026-12-06（二）sum 与 pool2d 发射器

- **`pd_op.sum`**：与 mean 共用一套 reduce（`EmitMean` 改名 `EmitReduce(e, op, error, average)`），
  差别只是最后除不除元素数。轴同样是第二个操作数（`full_int_array` 常量），`keepdim` 走 reshape。
  用例 `sum`（axis=1 + keepdim + relu）。
- **`pd_op.pool2d`**：1-D（rank 3）/2-D（rank 4）channel-first，用 `stablehlo.reduce_window`：
  - 窗口/步长只作用在空间两维，`base_dilations`/`window_dilations` 全 1；
  - max 用 `maximum` + 初值 `-3.4028235e+38`（-FLT_MAX，避开 inf 语义）；avg 用 `add` + 初值 0；
  - avg 的分母两种：`exclusive=False` 除 kernel 元素数（splat 常量）；
    `exclusive=True`（Paddle 默认）再跑一次 `reduce_window(add)` 作用在常量 1 张量上，
    得到"窗口内有效元素个数"再相除——这样带 padding 的边缘窗口自动正确；
  - `adaptive`/`ceil_mode` 明确拒绝（返回 false → 整段退回逐算子），`global_pooling` 直接把
    ksize 取成输入空间尺寸。
  - 与 conv 一样用 infermeta 的输出尺寸交叉校验，算不出来就不融合。

用例：`max_pool`（conv → maxpool 2x2/2，一个 region）、`avg_pool`（exclusive=False，pad 1）、
`avg_pool_exclusive`（默认 exclusive=True，边缘窗口按有效元素数平均）。三者都没有逐算子 pool
kernel，所以是 fusion-only、只与 numpy 比对。`tests/test_engine.py` 43 passed，
本地 CI 全量 **65 passed, 1 skipped**。

小坑：`EmitPool` 里的 `AttrString`/`NameOf` 定义在 conv 发射器旁边（文件后半段），
pool 放在前面就得先写前向声明，否则编译期 `not declared in this scope`；
`AttrString` 的返回值用了 `(void)` 消掉 `-Wunused-result`。

## 2026-12-06（三）CNN 块实测：4 kernel → 1 Execute

`examples/bench_cnn_block.py`：`conv2d(16→32, 3x3, pad 1) + reshape(bias) + add + relu`，
batch 4×16×16、f32，同一份权重跑两条路径（稳态 20 次迭代）：

| 路径 | 稳态 | 相对 |
| --- | --- | --- |
| 逐算子 4 个 kernel | 2.464 ms | 1.00x |
| 融合 1 个 region | 1.132 ms | **2.18x** |

两条路径最大绝对差 1.9e-05：conv 在 XLA 里换了算法（累加顺序不同），不是 bug；relu 边界会把
这点差异放大到逐元素上，所以 CNN 用例的容差比 matmul 类（1e-6）宽。这个块现在也能继续往左右
吃算子：左边接 max/avg pool、右边接 relu/gelu 都在同一个 region 里。

## 2026-12-06（四）scale / floor 发射器

- `pd_op.floor` 只是改名表里加一条（`stablehlo.floor`）。
- `pd_op.scale` 的参数分布和直觉不同：**系数是第二个操作数**（一个 `pd_op.full` 产出的 1 元素张量，
  可在翻译期折叠成常量），只有 `bias` 和 `bias_after_scale` 是属性。第一版按属性读 `scale`，
  默认值 1.0 静默生效，结果只在"floor(x) 非零"的位置差一个倍数——批次里第 0 行恰好都是
  `floor=0`，所以前 6 个值看起来完全正确。教训：和 `pad` 的 fill value、`concat` 的 axis 一样，
  Paddle 3.x 喜欢把标量参数放在操作数里，写发射器前先打印 `op.attrs()` 与 `op.operands_source()`。
- `bias_after_scale=False`（先加后乘）直接拒绝融合，避免写错语义。
- 用例 `scale_floor`：`relu(floor(x) * 2 + 0.5)`，`tests/test_engine.py` **45 passed**。

## 2026-12-06（五）compare / where 进融合区

`pd_op.greater_than` / `less_than` / `equal` 与 `pd_op.where` 现在都在发射器里：

- compare 的结果是 **i1 张量**，只被 `where` 消费、从不出现在 region 边界上。正因如此
  `ValueInfo()`（要求元素类型在 ElemOf 表里）不能用来取它的形状，这里改成
  `result(0).type().dyn_cast<pir::DenseTensorType>()` + `DimsOf()`，并把 `e->elems[value]` 记成 `i1`。
- 两个可以在文件内验证的拼写：
  ```text
  %0 = "stablehlo.compare"(%a, %b) {comparison_direction = #stablehlo<comparison_direction GT>,
                                   compare_type = #stablehlo<comparison_type FLOAT>}
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xi1>
  %1 = stablehlo.select %0, %a, %b : (tensor<4x6xi1>, tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
  ```
  compare 用**通用引号形式**（带 `#stablehlo<comparison_direction ...>`）；但 select 必须用
  自定义汇编形式并且操作数类型要加括号 `: (cond, x, y) -> T`——写成
  `: tensor<..xi1>, tensor<..>, tensor<..>` 会报 `expected functional type or list of two types`。
- `where` 的三路操作数各自广播到结果形状（cond 用 i1 广播、值用 region 的元素类型广播）。

用例 `where`：`relu(where(x > y, x, y * 0.5))`，compare + scale + where + relu 一个 region。
`tests/test_engine.py` **46 passed**，本地 CI **68 passed, 1 skipped**。

## 2026-12-06（六）reduce max / min

`EmitReduce` 增加了 `reduce_op` / `init_literal` 两个参数，`pd_op.max` / `pd_op.min` 复用同一条
逐轴 reduce 路径（`maximum` 配 `-3.4028235e+38`、`minimum` 配 `+3.4028235e+38`，同样避开 inf）。
用例 `reduce_max`（axis=-1 + relu）。`tests/test_engine.py` **47 passed**，本地 CI **69 passed, 1 skipped**。

## 2026-12-06（七）erf / sin / cos

`pd_op.sin` / `pd_op.cos` 是改名表（`stablehlo.sine` / `cosine`）；`pd_op.erf` 只有 chlo 方言，
且必须写完整的 `: T -> T`（只写 `: T` 报 `expected '->'`，和 gelu 里那条同一个坑）。
用例 `erf_trig`：`erf(sin(x) + cos(x))`。`tests/test_engine.py` **49 passed**，本地 CI **71 passed, 1 skipped**。

## 2026-12-06（八）argmax 尝试未成，按计划回滚

目标是 `pd_op.argmax` = iota + 双结果 reduce（携带 (value, index)，相等时取小 index）。
发射器写完、编译通过，但 PJRT 解析失败：

```
-:34:16: error: expected non-function type
```

即这个 StableHLO v1.21 构建不接受 `%r:2 = "stablehlo.reduce"(%x, %idx, %init_v, %init_i) ... -> (T, TI)`
这种**变参 reduce** 的写法。用 `%r#1` 取第二个结果的路径已经写进发射器，但既然解析不过就整体回滚
（`git checkout` 三个文件，主分支保持 49 passed）。

下次可以试的两条路：① 把 reduce 的返回值改成 tuple（`"stablehlo.return"` 交一个 tuple，
外面用 `stablehlo.get_tuple_element`）；② 直接用 `chlo.top_k` 拿 top-1 index，再 reshape。

## 2026-12-06（九）square

StableHLO 没有 square，发射器展开成 `x * x`（复用二元 multiply）。用例 `square`：
`relu(x*x + |x|)`。`tests/test_engine.py` **50 passed**，本地 CI **72 passed, 1 skipped**。
