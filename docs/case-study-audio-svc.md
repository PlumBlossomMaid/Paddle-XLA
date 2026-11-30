# 案例调研：把 Paddle 音频项目（SVC/SVS 类）搬到 TPU 上

> 本文不针对任何单个仓库做改造，而是拿一个真实的上层应用做"负载画像"，
> 回答一个通用问题：**Paddle 写的音频生成/转换模型，在 TPU 后端上训练和推理的可行性边界在哪里。**
>
> 案例选取：[Conan](https://github.com/PlumBlossomMaid/Conan)（Paddle 实现的零样本流式变声，SVC）。
> 它是 Paddle 生态里少见的"纯 Paddle、带流式约束、含 GAN 与 FFT"的音频项目，
> 比 MNIST MLP 更能暴露后端缺口。文中只引用它的公开代码结构，不修改该仓库。

## 1. 负载画像

Conan 是三段式流水线，三段可以独立训练：

| 阶段 | 结构 | 典型算子 | 形状特征 |
| --- | --- | --- | --- |
| ① 内容提取器（SCE） | Emformer + Conv1D 下采样 | conv1d(groups)、layer_norm、linear、gelu、softmax、mask | 固定 chunk（4 帧 ≈ 80 ms），静态 |
| ② 声码器（CSV） | 因果 HiFiGAN，pixel shuffle 上采样 | conv1d(dilated)、conv2d、group_norm、leaky_relu、avg_pool、STFT、L1 | mel 帧数 = 固定秒数 × 帧率，静态 |
| ③ 主模型 | 音色编码 + CVQ + 对齐注意力 + 解码 | conv1d、matmul、topk/argmin、gather、cumsum、one_hot | chunk 固定，静态 |

三条对 TPU 有利的事实：

1. **形状是静态的**。流式系统必须按固定 chunk 处理，这恰好是 XLA 最舒服的输入；
   训练时按秒数分桶（0.5 s / 1 s / 2 s）即可，不需要动态 shape。
2. **卷积是主力**，不是 attention-only。TPU 的 MXU 对 implicit-GEMM 卷积很友好，
   而 ConvTranspose 已经被 pixel shuffle（reshape + transpose + reshape）替代——
   这类"纯数据搬运"在 XLA 里会被融合掉，几乎零成本。
3. **HuBERT 只用于离线蒸馏**。教师模型只在预处理阶段跑，不进入训练图，
   所以 HuBERT 里那些奇怪的卷积/归一化不需要后端支持。

## 2. FFT：曾经的硬阻塞，现在不是了

声码器训练里有 mel 重建损失，会对生成波形做 STFT。历史上"TPU 不支持 FFT"是音频模型上 TPU 的主要劝退点，
本仓库 2026-11-30 在 Colab v5e-1 上做了实测（JAX 走同一条 PJRT/libtpu）：

```python
import jax, jax.numpy as jnp
f = jax.jit(lambda t: jnp.fft.rfft(t))
f(jnp.ones((64, 1024), jnp.float32)).block_until_ready()
```

结果：`devices: [TpuDevice(id=0, ...)]`，`rfft` 编译并执行成功，输出 `(4, 513) complex64`。
实测耗时（batch 64）：

| 输入 | rfft 耗时 |
| --- | --- |
| 64 × 1024 | 0.054 ms |
| 64 × 4096 | 0.060 ms |
| 8 × 16384 | 0.076 ms |

结论：**FFT 在 2026 年的 XLA:TPU 上可用，开销可以忽略。**
所以 `paddle.signal.stft` 的实现路径是通的——把 window + frame + `stablehlo.fft`（RFFT）拼出来即可，
`complex64` 对应 `PJRT_Buffer_Type_C64`。

## 3. 算子缺口（相对本仓库当前 Route A 覆盖）

当前 `poc/xla-plugin` 已支持：`add` `subtract` `multiply` `divide` `scale` `relu` `transpose` `matmul`。

按阶段列出缺口，越靠前越值得先做：

| 优先级 | 算子 | 服务阶段 | 难度 | 说明 |
| --- | --- | --- | --- | --- |
| P0 | `conv2d` / `conv1d` | ①②③ | 中 | `stablehlo.convolution` + dimension_numbers；需支持 stride / padding / dilation / groups |
| P0 | `layer_norm` | ①③ | 低 | 可由 reduce + 广播组合，但单独实现更快 |
| P0 | `softmax` | ①③ | 低 | max → exp → sum → div，注意 axis |
| P0 | `gelu` / `silu` / `leaky_relu` / `tanh` | ①②③ | 低 | 都是 elementwise |
| P1 | `mean` / `sum`（指定 axis） | ①②③ | 低 | `stablehlo.reduce` |
| P1 | `reshape` / `flatten` / `unsqueeze` | 全部 | 低 | 纯元数据，可零拷贝 |
| P1 | `concat` / `split` / `slice` | ①②③ | 低 | `stablehlo.concatenate` / `slice` |
| P1 | `pad` | ①②③ | 低 | `stablehlo.pad`，注意 causal padding |
| P1 | `cast` | 全部 | 低 | 混合精度必需 |
| P2 | `stft` / `istft` | ② | 中 | `stablehlo.fft` + framing；见第 2 节 |
| P2 | `cumsum` | ③ | 低 | `stablehlo` 无原生前缀和，需用 associative_scan 展开或 matmul 三角阵 |
| P2 | `topk` / `argmin` / `gather` | ③ | 中 | CVQ 码本查表；gather 用 `stablehlo.gather` |
| P2 | `group_norm` | ② | 低 | reshape + layer_norm 组合 |

粗略判断：**P0+P1 大约 15 个算子，按现有 kernel 模板（每个 30–80 行）是 2–4 个工作日**，
其中 `conv1d/conv2d` 占一半工作量；P2 再 2 天左右。

## 4. 三段的可行性排序

| 阶段 | 可行性 | 理由 |
| --- | --- | --- |
| ① 内容提取器蒸馏 | **高** | 算子面最小（conv1d + attention 基础件），模型小，chunk 静态，16 GB HBM 足够 |
| ② 声码器 | **中** | 需要 conv2d + 判别器（GAN），且依赖 STFT；FFT 已验证可用，但算子面最宽 |
| ③ 主模型 | **中** | conv1d + CVQ（topk/gather）+ 对齐注意力（cumsum），逻辑分支多，调试成本高 |

建议顺序：**① → ② → ③**，每段都以"能在 TPU 上跑完一个 step 且 loss 与 CPU 对齐"为验收。

## 5. 明确不推荐的场景

**流式实时推理不要放 TPU。** 原因不是算子，是代价结构：

- Conan 在 A100 上端到端 37 ms 延迟，靠的是 GPU 的异步 launch（~5 µs/op）；
- TPU 逐算子 dispatch 地板是 **171 µs/op**（本仓库实测），一个 chunk 几百个算子，
  光调度就几十毫秒起步，且 PJRT 执行是同步的，没有流水线可藏；
- TPU 也没有"小 batch、低延迟"的优化动机——它是吞吐设备。

**结论：训练（离线、大 batch）放 TPU 合理；实时推理留在 GPU/CPU。**

## 6. 与训练相关的两个 TPU 特性

1. **f32 matmul 的精度档位**。TPU 矩阵单元原生 bf16，f32 是多趟模拟。
   本仓库提供 `PXLA_MATMUL_PRECISION` / `paddle_xla.set_matmul_precision()`，
   音频模型对数值误差敏感（尤其声码器），建议训练用 `high`，验收用 `highest` 对齐 CPU。
2. **编译期成本**。按秒数分桶会让每种桶各编译一次（冷编译 ~0.6 s/图，见 benchmarks）。
   训练分桶数控制在 3–4 档，避免编译抖动盖过训练收益。

## 7. 如果要把这条路线走完，缺的不是算子而是"验收方法"

音频项目最容易失败的环节不是"算子没实现"，而是"实现了但数值不对"。
建议沿用本仓库 `tests/test_mlp.py` 的做法：**CPU 训练权重 → TPU 推理 → 逐层对比**，
把每一段的误差预算写死（例如声码器 max abs err < 1e-4），再谈性能。
