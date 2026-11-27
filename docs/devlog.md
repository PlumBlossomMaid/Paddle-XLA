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

