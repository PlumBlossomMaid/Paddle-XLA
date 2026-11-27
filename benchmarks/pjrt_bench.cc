// Copyright (c) 2026 Paddle-XLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Direct PJRT -> libtpu microbenchmarks: matmul throughput (f32 with
// DEFAULT/HIGHEST precision, bf16, f16, int8), elementwise add bandwidth,
// host<->device copy bandwidth, compile latency, per-op dispatch cost.
//
// Build: bash benchmarks/build.sh
// Run:   ./benchmarks/build/pjrt_bench [--json results/pjrt_bench.json]
//
// Deliberately bypasses Paddle: this measures the TPU itself, so the numbers
// stay comparable across frameworks and can feed price/perf tables.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "hlo.h"
#include "pjrt_c_api.h"

extern "C" const PJRT_Api* GetPjrtApi();

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// CompileOptionsProto { executable_build_options(3) { num_replicas(4)=1,
// num_partitions(5)=1 } }. libtpu refuses to compile without both counts.
constexpr char kCompileOptions[] = {0x1A, 0x04, 0x20, 0x01, 0x28, 0x01};

class Runtime {
 public:
  Runtime() {
    api_ = GetPjrtApi();
    if (api_ == nullptr) {
      throw std::runtime_error("GetPjrtApi() returned null");
    }
    PJRT_Plugin_Initialize_Args init{};
    init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    Check(api_->PJRT_Plugin_Initialize(&init), "Plugin_Initialize");

    PJRT_Client_Create_Args create{};
    create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    Check(api_->PJRT_Client_Create(&create), "Client_Create");
    client_ = create.client;

    PJRT_Client_Devices_Args devices{};
    devices.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
    devices.client = client_;
    Check(api_->PJRT_Client_Devices(&devices), "Client_Devices");
    if (devices.num_devices == 0) {
      throw std::runtime_error("no PJRT devices");
    }
    device_ = const_cast<PJRT_Device*>(devices.devices[0]);
    num_devices_ = devices.num_devices;

    PJRT_Client_PlatformName_Args name{};
    name.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
    name.client = client_;
    Check(api_->PJRT_Client_PlatformName(&name), "Client_PlatformName");
    platform_.assign(name.platform_name, name.platform_name_size);
  }

  int api_major() const { return api_->pjrt_api_version.major_version; }
  int api_minor() const { return api_->pjrt_api_version.minor_version; }
  size_t api_struct_size() const { return api_->struct_size; }
  const std::string& platform() const { return platform_; }
  size_t num_devices() const { return num_devices_; }

  PJRT_Buffer* Upload(const void* data,
                      const std::vector<int64_t>& dims,
                      PJRT_Buffer_Type type) {
    PJRT_Client_BufferFromHostBuffer_Args args{};
    args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    args.client = client_;
    args.data = data;
    args.type = type;
    args.dims = dims.data();
    args.num_dims = dims.size();
    args.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    args.device = device_;
    Check(api_->PJRT_Client_BufferFromHostBuffer(&args), "BufferFromHostBuffer");
    Await(args.done_with_host_buffer);
    return args.buffer;
  }

  void Download(PJRT_Buffer* src, void* dst, size_t bytes) {
    PJRT_Buffer_ToHostBuffer_Args args{};
    args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    args.src = src;
    args.dst = dst;
    args.dst_size = bytes;
    Check(api_->PJRT_Buffer_ToHostBuffer(&args), "Buffer_ToHostBuffer");
    Await(args.event);
  }

  PJRT_LoadedExecutable* Compile(const std::string& mlir) {
    PJRT_Program program{};
    program.struct_size = PJRT_Program_STRUCT_SIZE;
    program.code = const_cast<char*>(mlir.data());
    program.code_size = mlir.size();
    program.format = const_cast<char*>("mlir");
    program.format_size = 4;

    PJRT_Client_Compile_Args args{};
    args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    args.client = client_;
    args.program = &program;
    args.compile_options = kCompileOptions;
    args.compile_options_size = sizeof(kCompileOptions);
    Check(api_->PJRT_Client_Compile(&args), "Client_Compile");
    return args.executable;
  }

  // Runs and blocks until the device reports completion.
  PJRT_Buffer* Exec(PJRT_LoadedExecutable* executable,
                    const std::vector<PJRT_Buffer*>& inputs) {
    PJRT_Buffer* output = nullptr;
    PJRT_Buffer* const* argument_lists[1] = {inputs.data()};
    PJRT_Buffer** output_lists[1] = {&output};
    PJRT_Event* complete[1] = {nullptr};

    PJRT_LoadedExecutable_Execute_Args args{};
    args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    args.executable = executable;
    PJRT_ExecuteOptions options{};
    options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    args.options = &options;  // must not be null: libtpu segfaults otherwise
    args.argument_lists = argument_lists;
    args.num_devices = 1;
    args.num_args = inputs.size();
    args.output_lists = output_lists;
    args.device_complete_events = complete;
    args.execute_device = device_;
    Check(api_->PJRT_LoadedExecutable_Execute(&args), "Execute");
    Await(complete[0]);
    return output;
  }

  void Free(PJRT_Buffer* buffer) {
    if (buffer == nullptr) {
      return;
    }
    PJRT_Buffer_Destroy_Args args{};
    args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
    args.buffer = buffer;
    api_->PJRT_Buffer_Destroy(&args);
  }

  static size_t TypeSize(PJRT_Buffer_Type type) {
    switch (type) {
      case PJRT_Buffer_Type_F64:
      case PJRT_Buffer_Type_S64:
        return 8;
      case PJRT_Buffer_Type_F32:
      case PJRT_Buffer_Type_S32:
        return 4;
      case PJRT_Buffer_Type_F16:
      case PJRT_Buffer_Type_BF16:
        return 2;
      case PJRT_Buffer_Type_S8:
      case PJRT_Buffer_Type_PRED:
        return 1;
      default:
        return 4;
    }
  }

 private:
  void Await(PJRT_Event* event) {
    if (event == nullptr) {
      return;
    }
    PJRT_Event_Await_Args args{};
    args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    args.event = event;
    Check(api_->PJRT_Event_Await(&args), "Event_Await");
  }

  void Check(PJRT_Error* error, const char* what) {
    if (error == nullptr) {
      return;
    }
    std::string message = "<no message>";
    PJRT_Error_Message_Args msg{};
    msg.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    msg.error = error;
    api_->PJRT_Error_Message(&msg);
    if (msg.message != nullptr) {
      message.assign(msg.message, msg.message_size);
    }
    PJRT_Error_Destroy_Args destroy{};
    destroy.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy.error = error;
    api_->PJRT_Error_Destroy(&destroy);
    throw std::runtime_error(std::string(what) + " failed: " + message);
  }

  const PJRT_Api* api_ = nullptr;
  PJRT_Client* client_ = nullptr;
  PJRT_Device* device_ = nullptr;
  size_t num_devices_ = 0;
  std::string platform_;
};

std::string MatmulI8(int64_t m, int64_t k, int64_t n) {
  const std::string lhs = pxla::TensorType({m, k}, "i8");
  const std::string rhs = pxla::TensorType({k, n}, "i8");
  const std::string out = pxla::TensorType({m, n}, "i32");
  return "module {\n  func.func @main(%arg0: " + lhs + ", %arg1: " + rhs +
         ") -> " + out +
         " {\n    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims "
         "= [1] x [0] : (" +
         lhs + ", " + rhs + ") -> " + out + "\n    return %0 : " + out +
         "\n  }\n}\n";
}

// ---------------------------------------------------------------------------
// result collection
// ---------------------------------------------------------------------------

struct Result {
  std::string name;
  std::string details;
  double value = 0.0;
  std::string unit;
};

std::string JsonEscape(const std::string& text) {
  std::string out;
  for (char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
    }
    out += c;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    }
  }

  std::vector<Result> results;
  auto add_result = [&results](const std::string& name,
                               const std::string& details,
                               double value,
                               const std::string& unit) {
    results.push_back({name, details, value, unit});
    if (std::fabs(value) < 0.01 || std::fabs(value) >= 1e6) {
      printf("%-26s %-28s %10.4g %s\n", name.c_str(), details.c_str(), value,
             unit.c_str());
    } else {
      printf("%-26s %-28s %10.3f %s\n", name.c_str(), details.c_str(), value,
             unit.c_str());
    }
    fflush(stdout);
  };

  try {
    Runtime runtime;
    printf("PJRT API %d.%d (struct_size=%zu), platform=%s, devices=%zu\n",
           runtime.api_major(), runtime.api_minor(), runtime.api_struct_size(),
           runtime.platform().c_str(), runtime.num_devices());
    fflush(stdout);

    // --- compile latency ---------------------------------------------------
    {
      const std::string hlo =
          pxla::BuildBinary("add", {1024}, pxla::ElemName(PJRT_Buffer_Type_F32));
      auto start = Clock::now();
      runtime.Compile(hlo);
      add_result("compile_latency", "add f32 [1024]", MsSince(start), "ms");
    }

    // --- matmul throughput -------------------------------------------------
    struct MatmulCase {
      const char* name;
      PJRT_Buffer_Type type;
      int64_t size;
      const char* precision;
      bool check_accuracy;
    };
    const MatmulCase cases[] = {
        {"matmul_f32_default", PJRT_Buffer_Type_F32, 4096, "DEFAULT", true},
        {"matmul_f32_high", PJRT_Buffer_Type_F32, 4096, "HIGH", true},
        {"matmul_f32_highest", PJRT_Buffer_Type_F32, 4096, "HIGHEST", true},
        {"matmul_bf16", PJRT_Buffer_Type_BF16, 4096, "DEFAULT", false},
        {"matmul_f16", PJRT_Buffer_Type_F16, 4096, "DEFAULT", false},
    };

    for (const auto& test : cases) {
      const int64_t dim = test.size;
      const size_t elem = Runtime::TypeSize(test.type);
      const size_t lhs_bytes = static_cast<size_t>(dim) * dim * elem;
      const size_t out_bytes = static_cast<size_t>(dim) * dim * elem;

      std::vector<uint8_t> lhs(lhs_bytes, 0), rhs(lhs_bytes, 0),
          out(out_bytes, 0);
      // Full-mantissa values in [0.5, 1.5) so bf16 rounding is visible in the
      // accuracy check (round numbers would come out exact).
      uint32_t state = 12345u;
      auto next_float = [&state]() {
        state = state * 1664525u + 1013904223u;
        return 0.5f + static_cast<float>(state >> 8) / 16777216.0f;
      };
      if (test.type == PJRT_Buffer_Type_BF16) {
        uint16_t* lhs16 = reinterpret_cast<uint16_t*>(lhs.data());
        uint16_t* rhs16 = reinterpret_cast<uint16_t*>(rhs.data());
        for (size_t i = 0; i < lhs_bytes / 2; ++i) {
          uint32_t b1, b2;
          const float v1 = next_float();
          const float v2 = next_float();
          memcpy(&b1, &v1, 4);
          memcpy(&b2, &v2, 4);
          lhs16[i] =
              static_cast<uint16_t>((b1 + 0x7fffu + ((b1 >> 16) & 1u)) >> 16);
          rhs16[i] =
              static_cast<uint16_t>((b2 + 0x7fffu + ((b2 >> 16) & 1u)) >> 16);
        }
      } else if (test.type == PJRT_Buffer_Type_F16) {
        auto to_half = [](float value) {
          uint32_t bits;
          memcpy(&bits, &value, 4);
          const uint32_t sign = (bits >> 16) & 0x8000u;
          const int32_t exponent =
              static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
          const uint32_t mantissa = bits & 0x7fffffu;
          if (exponent <= 0) return static_cast<uint16_t>(sign);
          if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
          return static_cast<uint16_t>(sign |
                                       (static_cast<uint32_t>(exponent) << 10) |
                                       (mantissa >> 13));
        };
        uint16_t* lhs16 = reinterpret_cast<uint16_t*>(lhs.data());
        uint16_t* rhs16 = reinterpret_cast<uint16_t*>(rhs.data());
        for (size_t i = 0; i < lhs_bytes / 2; ++i) {
          lhs16[i] = to_half(next_float());
          rhs16[i] = to_half(next_float());
        }
      } else {
        float* lhs32 = reinterpret_cast<float*>(lhs.data());
        float* rhs32 = reinterpret_cast<float*>(rhs.data());
        for (size_t i = 0; i < lhs_bytes / 4; ++i) {
          lhs32[i] = next_float();
          rhs32[i] = next_float();
        }
      }

      const std::string hlo = pxla::BuildMatmul2D(
          dim, dim, dim, false, false, pxla::ElemName(test.type),
          test.precision);
      auto compile_start = Clock::now();
      PJRT_LoadedExecutable* executable = runtime.Compile(hlo);
      const double compile_ms = MsSince(compile_start);

      PJRT_Buffer* lhs_buffer = runtime.Upload(lhs.data(), {dim, dim}, test.type);
      PJRT_Buffer* rhs_buffer = runtime.Upload(rhs.data(), {dim, dim}, test.type);

      runtime.Exec(executable, {lhs_buffer, rhs_buffer});  // warm-up

      constexpr int kIters = 3;
      double best_ms = 1e30;
      PJRT_Buffer* output = nullptr;
      for (int i = 0; i < kIters; ++i) {
        auto start = Clock::now();
        output = runtime.Exec(executable, {lhs_buffer, rhs_buffer});
        const double elapsed = MsSince(start);
        best_ms = std::min(best_ms, elapsed);
        if (i + 1 < kIters) {
          runtime.Free(output);
          output = nullptr;
        }
      }

      const double flops = 2.0 * static_cast<double>(dim) * dim * dim;
      const double tflops = flops / (best_ms / 1000.0) / 1e12;

      char details[128];
      snprintf(details, sizeof(details), "%lld^3 %s precision=%s", (long long)dim,
               pxla::ElemName(test.type), test.precision);
      add_result(test.name, details, tflops, "TFLOPS");
      add_result(std::string(test.name) + "_ms", details, best_ms, "ms");
      add_result(std::string(test.name) + "_compile", details, compile_ms, "ms");

      // Accuracy matters as much as speed here. Reference is the exact f32 dot
      // product, so a TPU lowering to bf16 math shows its real error.
      if (test.check_accuracy) {
        runtime.Download(output, out.data(), out_bytes);
        const float* lhs32 = reinterpret_cast<const float*>(lhs.data());
        const float* rhs32 = reinterpret_cast<const float*>(rhs.data());
        double expected = 0.0;
        for (int64_t kk = 0; kk < dim; ++kk) {
          expected += static_cast<double>(lhs32[kk]) *
                      static_cast<double>(rhs32[static_cast<size_t>(kk) * dim]);
        }
        const double got = reinterpret_cast<float*>(out.data())[0];
        const double abs_err = std::fabs(got - expected);
        add_result(std::string(test.name) + "_maxerr", details, abs_err, "abs");
        add_result(std::string(test.name) + "_relerr", details,
                   abs_err / std::fabs(expected), "rel");
      }

      runtime.Free(output);
      runtime.Free(lhs_buffer);
      runtime.Free(rhs_buffer);
    }

    // --- int8 matmul (output is i32) ---------------------------------------
    {
      const int64_t dim = 8192;
      std::vector<int8_t> lhs(static_cast<size_t>(dim) * dim, 2);
      std::vector<int8_t> rhs(static_cast<size_t>(dim) * dim, 3);
      std::vector<int32_t> out(static_cast<size_t>(dim) * dim, 0);

      const std::string hlo = MatmulI8(dim, dim, dim);
      auto compile_start = Clock::now();
      PJRT_LoadedExecutable* executable = runtime.Compile(hlo);
      const double compile_ms = MsSince(compile_start);

      PJRT_Buffer* lhs_buffer =
          runtime.Upload(lhs.data(), {dim, dim}, PJRT_Buffer_Type_S8);
      PJRT_Buffer* rhs_buffer =
          runtime.Upload(rhs.data(), {dim, dim}, PJRT_Buffer_Type_S8);
      runtime.Exec(executable, {lhs_buffer, rhs_buffer});

      constexpr int kIters = 3;
      double best_ms = 1e30;
      PJRT_Buffer* output = nullptr;
      for (int i = 0; i < kIters; ++i) {
        auto start = Clock::now();
        output = runtime.Exec(executable, {lhs_buffer, rhs_buffer});
        best_ms = std::min(best_ms, MsSince(start));
        if (i + 1 < kIters) {
          runtime.Free(output);
          output = nullptr;
        }
      }

      const double ops = 2.0 * static_cast<double>(dim) * dim * dim;
      const double tops = ops / (best_ms / 1000.0) / 1e12;
      add_result("matmul_int8", "8192^3 i8->i32", tops, "TOPS");
      add_result("matmul_int8_ms", "8192^3 i8->i32", best_ms, "ms");
      add_result("matmul_int8_compile", "8192^3 i8->i32", compile_ms, "ms");

      runtime.Download(output, out.data(), out.size() * sizeof(int32_t));
      const double expected = 2.0 * 3.0 * static_cast<double>(dim);
      if (std::fabs(out[0] - expected) > 1e-6) {
        printf("WARN int8 sanity check: got %d expected %.0f\n", out[0], expected);
      }
      runtime.Free(output);
      runtime.Free(lhs_buffer);
      runtime.Free(rhs_buffer);
    }

    // --- elementwise bandwidth --------------------------------------------
    for (int64_t numel : {int64_t{1} << 22, int64_t{1} << 24, int64_t{1} << 26}) {  // 16M, 64M, 256M
      const size_t bytes = static_cast<size_t>(numel) * 4;
      std::vector<float> lhs(numel, 1.0f), rhs(numel, 2.0f), out(numel, 0.0f);
      const std::string hlo = pxla::BuildBinary(
          "add", {numel}, pxla::ElemName(PJRT_Buffer_Type_F32));
      PJRT_LoadedExecutable* executable = runtime.Compile(hlo);
      PJRT_Buffer* lhs_buffer = runtime.Upload(lhs.data(), {numel}, PJRT_Buffer_Type_F32);
      PJRT_Buffer* rhs_buffer = runtime.Upload(rhs.data(), {numel}, PJRT_Buffer_Type_F32);
      runtime.Exec(executable, {lhs_buffer, rhs_buffer});

      constexpr int kIters = 20;
      auto start = Clock::now();
      PJRT_Buffer* output = nullptr;
      for (int i = 0; i < kIters; ++i) {
        output = runtime.Exec(executable, {lhs_buffer, rhs_buffer});
        if (i + 1 < kIters) {
          runtime.Free(output);
        }
      }
      const double ms = MsSince(start) / kIters;
      runtime.Download(output, out.data(), bytes);
      const double gbps = 3.0 * static_cast<double>(bytes) / (ms / 1000.0) / 1e9;

      char details[64];
      snprintf(details, sizeof(details), "f32 add %lld MB/op(3 streams)",
               (long long)(bytes >> 20));
      add_result("elementwise_add_bw", details, gbps, "GB/s");
      add_result("elementwise_add_ms", details, ms, "ms");

      if (std::fabs(out[0] - 3.0f) > 1e-6) {
        printf("WARN add sanity check: got %f\n", out[0]);
      }
      runtime.Free(output);
      runtime.Free(lhs_buffer);
      runtime.Free(rhs_buffer);
    }

    // --- host <-> device copy bandwidth ------------------------------------
    {
      const size_t bytes = size_t(256) << 20;  // 256 MiB
      std::vector<uint8_t> host(bytes, 1);
      const int64_t numel = static_cast<int64_t>(bytes / 4);
      std::vector<float> host_f(numel, 1.0f);

      constexpr int kIters = 5;
      auto start = Clock::now();
      PJRT_Buffer* buffer = nullptr;
      for (int i = 0; i < kIters; ++i) {
        if (buffer != nullptr) {
          runtime.Free(buffer);
        }
        buffer = runtime.Upload(host_f.data(), {numel}, PJRT_Buffer_Type_F32);
      }
      const double upload_ms = MsSince(start) / kIters;
      add_result("copy_h2d", "f32 256 MiB", bytes / (upload_ms / 1000.0) / 1e9,
                 "GB/s");
      add_result("copy_h2d_ms", "f32 256 MiB", upload_ms, "ms");

      start = Clock::now();
      for (int i = 0; i < kIters; ++i) {
        runtime.Download(buffer, host_f.data(), bytes);
      }
      const double download_ms = MsSince(start) / kIters;
      add_result("copy_d2h", "f32 256 MiB", bytes / (download_ms / 1000.0) / 1e9,
                 "GB/s");
      add_result("copy_d2h_ms", "f32 256 MiB", download_ms, "ms");
      runtime.Free(buffer);
    }

    // --- fused graph vs per-op execution ----------------------------------
    // The core value of a Custom Engine: five ops in one Execute instead of
    // five. Shapes follow the MNIST MLP (1000 x 784 -> 128 -> 10).
    {
      const int64_t rows = 1000, k1 = 784, hidden = 128, out_dim = 10;

      std::vector<float> x(rows * k1), w1(k1 * hidden), b1(hidden),
          w2(hidden * out_dim), b2(out_dim);
      for (size_t i = 0; i < x.size(); ++i) x[i] = 0.5f + (i % 7) * 0.125f;
      for (size_t i = 0; i < w1.size(); ++i) w1[i] = 0.5f + (i % 5) * 0.125f;
      for (size_t i = 0; i < b1.size(); ++i) b1[i] = 0.125f * (i % 3);
      for (size_t i = 0; i < w2.size(); ++i) w2[i] = 0.5f + (i % 3) * 0.125f;
      for (size_t i = 0; i < b2.size(); ++i) b2[i] = 0.25f * (i % 2);

      const auto dims_x = std::vector<int64_t>{rows, k1};
      const auto dims_w1 = std::vector<int64_t>{k1, hidden};
      const auto dims_b1 = std::vector<int64_t>{hidden};
      const auto dims_w2 = std::vector<int64_t>{hidden, out_dim};
      const auto dims_b2 = std::vector<int64_t>{out_dim};
      const auto dims_h = std::vector<int64_t>{rows, hidden};
      const auto dims_o = std::vector<int64_t>{rows, out_dim};
      const char* f32 = pxla::ElemName(PJRT_Buffer_Type_F32);

      // Fused: one module, one executable.
      std::string fused = "module {\n  func.func @main(";
      fused += "%x: " + pxla::TensorType(dims_x, f32) + ", %w1: " +
               pxla::TensorType(dims_w1, f32) + ", %b1: " +
               pxla::TensorType(dims_b1, f32) + ", %w2: " +
               pxla::TensorType(dims_w2, f32) + ", %b2: " +
               pxla::TensorType(dims_b2, f32) + ") -> " +
               pxla::TensorType(dims_o, f32) + " {\n";
      fused += "    %0 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (" +
               pxla::TensorType(dims_x, f32) + ", " + pxla::TensorType(dims_w1, f32) +
               ") -> " + pxla::TensorType(dims_h, f32) + "\n";
      fused += "    %1 = stablehlo.broadcast_in_dim %b1, dims = [1] : (" +
               pxla::TensorType(dims_b1, f32) + ") -> " + pxla::TensorType(dims_h, f32) + "\n";
      fused += "    %2 = stablehlo.add %0, %1 : " + pxla::TensorType(dims_h, f32) + "\n";
      fused += "    %3 = stablehlo.constant dense<0.0> : " + pxla::TensorType(dims_h, f32) + "\n";
      fused += "    %4 = stablehlo.maximum %2, %3 : " + pxla::TensorType(dims_h, f32) + "\n";
      fused += "    %5 = stablehlo.dot_general %4, %w2, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (" +
               pxla::TensorType(dims_h, f32) + ", " + pxla::TensorType(dims_w2, f32) +
               ") -> " + pxla::TensorType(dims_o, f32) + "\n";
      fused += "    %6 = stablehlo.broadcast_in_dim %b2, dims = [1] : (" +
               pxla::TensorType(dims_b2, f32) + ") -> " + pxla::TensorType(dims_o, f32) + "\n";
      fused += "    %7 = stablehlo.add %5, %6 : " + pxla::TensorType(dims_o, f32) + "\n";
      fused += "    return %7 : " + pxla::TensorType(dims_o, f32) + "\n  }\n}\n";

      auto compile_start = Clock::now();
      PJRT_LoadedExecutable* fused_exec = runtime.Compile(fused);
      const double fused_compile_ms = MsSince(compile_start);

      // Per-op: the same five ops as five separate executables.
      const std::string mm1 = pxla::BuildMatmul2D(rows, k1, hidden, false, false, f32);
      const std::string add1 = pxla::BuildBroadcastBinary(
          "add", dims_h, dims_h, dims_b1, f32);
      const std::string relu = pxla::BuildRelu(dims_h, f32);
      const std::string mm2 = pxla::BuildMatmul2D(rows, hidden, out_dim, false, false, f32);
      const std::string add2 = pxla::BuildBroadcastBinary(
          "add", dims_o, dims_o, dims_b2, f32);
      compile_start = Clock::now();
      PJRT_LoadedExecutable* e_mm1 = runtime.Compile(mm1);
      PJRT_LoadedExecutable* e_add1 = runtime.Compile(add1);
      PJRT_LoadedExecutable* e_relu = runtime.Compile(relu);
      PJRT_LoadedExecutable* e_mm2 = runtime.Compile(mm2);
      PJRT_LoadedExecutable* e_add2 = runtime.Compile(add2);
      const double perop_compile_ms = MsSince(compile_start);

      PJRT_Buffer* bx = runtime.Upload(x.data(), dims_x, PJRT_Buffer_Type_F32);
      PJRT_Buffer* bw1 = runtime.Upload(w1.data(), dims_w1, PJRT_Buffer_Type_F32);
      PJRT_Buffer* bb1 = runtime.Upload(b1.data(), dims_b1, PJRT_Buffer_Type_F32);
      PJRT_Buffer* bw2 = runtime.Upload(w2.data(), dims_w2, PJRT_Buffer_Type_F32);
      PJRT_Buffer* bb2 = runtime.Upload(b2.data(), dims_b2, PJRT_Buffer_Type_F32);

      auto run_fused = [&]() {
        return runtime.Exec(fused_exec, {bx, bw1, bb1, bw2, bb2});
      };
      auto run_per_op = [&]() {
        PJRT_Buffer* h0 = runtime.Exec(e_mm1, {bx, bw1});
        PJRT_Buffer* h1 = runtime.Exec(e_add1, {h0, bb1});
        PJRT_Buffer* h2 = runtime.Exec(e_relu, {h1});
        PJRT_Buffer* h3 = runtime.Exec(e_mm2, {h2, bw2});
        PJRT_Buffer* h4 = runtime.Exec(e_add2, {h3, bb2});
        runtime.Free(h0);
        runtime.Free(h1);
        runtime.Free(h2);
        runtime.Free(h3);
        return h4;
      };

      PJRT_Buffer* warm = run_fused();
      runtime.Free(warm);
      warm = run_per_op();
      runtime.Free(warm);

      constexpr int kIters = 20;
      auto start = Clock::now();
      PJRT_Buffer* out = nullptr;
      for (int i = 0; i < kIters; ++i) {
        out = run_fused();
        if (i + 1 < kIters) runtime.Free(out);
      }
      const double fused_ms = MsSince(start) / kIters;

      start = Clock::now();
      PJRT_Buffer* out2 = nullptr;
      for (int i = 0; i < kIters; ++i) {
        out2 = run_per_op();
        if (i + 1 < kIters) runtime.Free(out2);
      }
      const double per_op_ms = MsSince(start) / kIters;

      std::vector<float> a(rows * out_dim), b(rows * out_dim);
      runtime.Download(out, a.data(), a.size() * 4);
      runtime.Download(out2, b.data(), b.size() * 4);
      float max_diff = 0.0f;
      for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
      }

      add_result("chain_per_op", "5 ops x 5 executes", per_op_ms, "ms");
      add_result("chain_fused", "5 ops x 1 execute", fused_ms, "ms");
      add_result("chain_speedup", "fused vs per-op", per_op_ms / fused_ms, "x");
      add_result("chain_compile_per_op", "5 executables", perop_compile_ms, "ms");
      add_result("chain_compile_fused", "1 executable", fused_compile_ms, "ms");
      add_result("chain_max_diff", "fused vs per-op output", max_diff, "abs");

      runtime.Free(out);
      runtime.Free(out2);
      runtime.Free(bx);
      runtime.Free(bw1);
      runtime.Free(bb1);
      runtime.Free(bw2);
      runtime.Free(bb2);
    }

    // --- pure execute dispatch latency (no upload/download) ----------------
    {
      const int64_t numel = 1024;
      std::vector<float> lhs(numel, 1.0f), rhs(numel, 2.0f);
      const std::string hlo = pxla::BuildBinary(
          "add", {numel}, pxla::ElemName(PJRT_Buffer_Type_F32));
      PJRT_LoadedExecutable* executable = runtime.Compile(hlo);
      PJRT_Buffer* lhs_buffer =
          runtime.Upload(lhs.data(), {numel}, PJRT_Buffer_Type_F32);
      PJRT_Buffer* rhs_buffer =
          runtime.Upload(rhs.data(), {numel}, PJRT_Buffer_Type_F32);
      runtime.Exec(executable, {lhs_buffer, rhs_buffer});

      constexpr int kIters = 200;
      auto start = Clock::now();
      PJRT_Buffer* output = nullptr;
      for (int i = 0; i < kIters; ++i) {
        output = runtime.Exec(executable, {lhs_buffer, rhs_buffer});
        if (i + 1 < kIters) {
          runtime.Free(output);
        }
      }
      add_result("exec_dispatch", "add f32 [1024] execute only",
                 MsSince(start) * 1000.0 / kIters, "us/op");
      runtime.Free(output);
      runtime.Free(lhs_buffer);
      runtime.Free(rhs_buffer);
    }

    // --- per-op dispatch cost (tiny add, full upload+compile-cache+execute) -
    {
      const int64_t numel = 1024;
      const size_t bytes = static_cast<size_t>(numel) * 4;
      std::vector<float> lhs(numel, 1.0f), rhs(numel, 2.0f), out(numel, 0.0f);
      const std::string hlo = pxla::BuildBinary(
          "add", {numel}, pxla::ElemName(PJRT_Buffer_Type_F32));
      PJRT_LoadedExecutable* executable = runtime.Compile(hlo);

      constexpr int kIters = 200;
      auto start = Clock::now();
      for (int i = 0; i < kIters; ++i) {
        PJRT_Buffer* lhs_buffer =
            runtime.Upload(lhs.data(), {numel}, PJRT_Buffer_Type_F32);
        PJRT_Buffer* rhs_buffer =
            runtime.Upload(rhs.data(), {numel}, PJRT_Buffer_Type_F32);
        PJRT_Buffer* output = runtime.Exec(executable, {lhs_buffer, rhs_buffer});
        runtime.Download(output, out.data(), bytes);
        runtime.Free(output);
        runtime.Free(lhs_buffer);
        runtime.Free(rhs_buffer);
      }
      const double us = MsSince(start) * 1000.0 / kIters;
      add_result("op_roundtrip_overhead", "add f32 [1024] h2d+exec+d2h", us, "us/op");
    }

    // --- JSON output -------------------------------------------------------
    if (!json_path.empty()) {
      FILE* fp = fopen(json_path.c_str(), "w");
      if (fp == nullptr) {
        fprintf(stderr, "cannot open %s\n", json_path.c_str());
        return 1;
      }
      fprintf(fp, "{\n  \"pjrt_api\": \"%d.%d\",\n  \"struct_size\": %zu,\n",
              runtime.api_major(), runtime.api_minor(), runtime.api_struct_size());
      fprintf(fp, "  \"platform\": \"%s\",\n  \"num_devices\": %zu,\n",
              runtime.platform().c_str(), runtime.num_devices());
      fprintf(fp, "  \"results\": [\n");
      for (size_t i = 0; i < results.size(); ++i) {
        fprintf(fp,
                "    {\"name\": \"%s\", \"details\": \"%s\", \"value\": %.6f, "
                "\"unit\": \"%s\"}%s\n",
                JsonEscape(results[i].name).c_str(),
                JsonEscape(results[i].details).c_str(), results[i].value,
                JsonEscape(results[i].unit).c_str(),
                i + 1 == results.size() ? "" : ",");
      }
      fprintf(fp, "  ]\n}\n");
      fclose(fp);
      printf("\njson written to %s\n", json_path.c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "benchmark failed: %s\n", e.what());
    return 1;
  }
}
