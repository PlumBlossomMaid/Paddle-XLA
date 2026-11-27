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

### 下一步（待定，见下）

Phase 1 的起点有两种切入方式，尚未决定：

- **A1 先做 runtime + allocator 包装**：让 `custom_tpu` 的 `device_memory_allocate` 返回 PJRT_Buffer 包装，
  打通 tensor 创建 / H2D / D2H 往返，再挂第一个算子。
- **A2 先做单算子 kernel**：直接用 `PD_REGISTER_KERNEL` 实现 `add` / `matmul`，
  内部走"上传 → 编译缓存 → 执行 → 下载"，先把端到端跑通，再回头收拾 allocator/stream 语义。
