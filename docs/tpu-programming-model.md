# 写给 CUDA 工程师：TPU / XLA 计算模型

很多人第一次接触 TPU 会觉得“抽象、不亲民”，因为它和 CUDA 的编程范式几乎相反。这份文档用 CUDA 作对照，帮你建立直觉。

## 一句话对照

- **CUDA**：你写“怎么算”——线程、block、shared memory、同步，都是你手写的。
- **XLA/TPU**：你只写“算什么”——一张数据流图；编译器决定“怎么算”（融合、切分、调度到矩阵单元）。

## 对照表

| 维度 | CUDA | XLA / TPU |
| --- | --- | --- |
| 编程单元 | kernel 函数 + 线程/block/grid | 一个计算图（HLO / StableHLO） |
| 并行调度 | 程序员显式安排 | 编译器自动调度 |
| 内存 | 显式 cudaMalloc / memcpy | PJRT buffer；host 不可直接访问 |
| 同步 | stream / event / __syncthreads | 编译期确定；运行时用 PJRT event |
| 形状 | 运行期可变 | 通常是编译期常量（变了要重编译） |
| 性能来源 | 手写优化（tiling、向量化） | 编译器优化（fusion、layout、tiling） |
| 调试 | 断点、Nsight、printf | HLO dump、profiling、重编译观察 |

## 计算是怎么被执行的

~~~text
StableHLO (MLIR 文本)
      │  用 PJRT_Client_Compile 编译
      ▼
TPU executable
      │  PJRT_LoadedExecutable_Execute
      ▼
结果 buffer ──(PJRT_Buffer_ToHostBuffer)──► host 内存
~~~

你写的不是 kernel，而是一个“函数式”的图：

~~~mlir
module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    return %c : tensor<4xf32>
  }
}
~~~

编译器拿到这张图后，会自己决定如何映射到 TPU 的向量/矩阵单元，并做算子融合。

## 最小可运行示例

见 poc/pjrt-native/probe.cc。它不依赖 JAX / PyTorch / TensorFlow，只用 C++ 和 libtpu，流程是：

1. GetPjrtApi() 取得 PJRT 函数表；
2. PJRT_Client_Create 连接 TPU；
3. PJRT_Client_Compile 编译上面的 StableHLO；
4. PJRT_Client_BufferFromHostBuffer 上传输入；
5. PJRT_LoadedExecutable_Execute 执行；
6. PJRT_Buffer_ToHostBuffer 下载结果。

### 两个容易踩的坑

1. 编译必须显式给 CompileOptionsProto：num_replicas = 1，num_partitions = 1；否则会报 “Not enough cores available for device assignment”。
2. PJRT_LoadedExecutable_Execute 的 options 不能传 nullptr，否则 libtpu 段错误；传一个零初始化的 PJRT_ExecuteOptions 即可。

## 为什么说它“抽象”

因为 CUDA 让你掌控执行细节，而 XLA 把这些细节交给编译器。好处是跨硬件、易优化、图级 fusion；代价是你不能再“手工微操”每条指令。理解这一点后，TPU 编程其实更接近“写 SQL / 计算图”，而不是“写汇编”。
