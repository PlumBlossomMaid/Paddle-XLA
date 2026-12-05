# Roadmap

> 项目处于规划阶段。TPU 资源有限，以下时间仅为粗略估计，实际进度可能较慢。

## Phase 0 — 可行性验证（已完成）

- [x] 盘点 Colab TPU 环境（TPU v5e-1 / libtpu 0.0.50 / PJRT 0.116）
- [x] 原生 C++ 通过 PJRT C API 在 TPU 上执行 StableHLO add
- [x] 验证官方 Paddle wheel 可加载自编 custom device 插件
- [x] 调研 PaddleCustomDevice / Custom Engine / torch-xla / 厂商后端

产出：docs/feasibility-report.md、poc/pjrt-native、poc/mini-plugin

## Phase 1 — 最小 PoC（已完成）

- [x] `tpu` 插件：设备 runtime（alloc / copy / stream / event）
- [x] PJRT allocator：设备内存常驻，按指针缓存 PJRT_Buffer（侧表）
- [x] `add`、`matmul` 两个算子走 HLO 编译与执行
- [x] `paddle.set_device("tpu")` 下完成 tensor 往返
- [x] executable 按 HLO 文本缓存（含 dtype / shape / precision）
- [x] matmul 精度档位运行时可切换（env + ctypes）

验收：Paddle 中创建 tpu tensor，做一次 add/matmul，结果与 CPU 一致。已完成，
端到端数据见 `benchmarks/results/`。

## Phase 2 — 核心算子覆盖

- [ ] 20~30 个核心算子（elementwise / reduce / reshape / softmax / cast / concat / slice ...）
- [ ] CPU fallback 框架（参考 Paddle-sdaa 的 fallbacks 策略）
- [ ] 跑通 MLP / MNIST 推理与简单训练

## Phase 3 — 图级编译（Custom Engine）

- [x] 实现 InitPluginCustomEngine 四个接口
- [x] PIR 子图标记与抽取 pass
- [x] 子图 -> HLO -> PJRT 整图编译执行（首批：add/subtract/multiply/divide/relu/gelu/softmax/layer_norm/pad/concat/slice/reshape/squeeze/matmul，含批量维）
- [x] 性能对比与回归（`tests/test_engine.py`）

## Phase 4 — 训练与分布式

- [ ] 反向与优化器算子
- [ ] 多芯片 / 集合通信（PJRT collectives）
- [ ] AMP / 分布式并行
- [ ] 更多模型与性能调优

## 长期

- 对齐 torch-xla 的能力面：eager 支持、动态 shape、profiling、tracing/export 等。
