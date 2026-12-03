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

#include "pjrt_runtime.h"

#include "device_buffer.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <cstdint>
#include <string>
#include <vector>

#include "paddle/phi/core/enforce.h"

namespace {

// Loads any PJRT plugin exposing GetPjrtApi(), so the glue is not tied to
// libtpu at link time. PXLA_PJRT_LIB overrides the build-time default.
#ifndef PXLA_DEFAULT_PJRT_LIB
#define PXLA_DEFAULT_PJRT_LIB "libtpu.so"
#endif

const PJRT_Api* LoadPjrtApi() {
  const char* from_env = std::getenv("PXLA_PJRT_LIB");
  const char* path =
      (from_env != nullptr && from_env[0] != '\0') ? from_env : PXLA_DEFAULT_PJRT_LIB;
  void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    fprintf(stderr, "[tpu] dlopen(%s) failed: %s\n", path, dlerror());
    return nullptr;
  }
  auto entry = reinterpret_cast<const PJRT_Api* (*)()>(dlsym(handle, "GetPjrtApi"));
  if (entry == nullptr) {
    fprintf(stderr, "[tpu] %s does not export GetPjrtApi\n", path);
    return nullptr;
  }
  return entry();
}

}  // namespace

namespace pxla {
namespace {

// CompileOptionsProto {
//   executable_build_options(3) { num_replicas(4) = 1, num_partitions(5) = 1 }
// }
// libtpu rejects compilation with "Not enough cores available for device
// assignment" unless both counts are set explicitly.
constexpr char kCompileOptions[] = {0x1A, 0x04, 0x20, 0x01, 0x28, 0x01};

}  // namespace

PjrtRuntime& PjrtRuntime::Get() {
  static PjrtRuntime runtime;
  return runtime;
}

PjrtRuntime::PjrtRuntime() { Init(); }

void PjrtRuntime::Init() {
  try {
    api_ = LoadPjrtApi();
    if (api_ == nullptr) {
      status_ = "GetPjrtApi() returned null (libtpu not linked?)";
      return;
    }

    PJRT_Plugin_Initialize_Args init{};
    init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    Check(api_->PJRT_Plugin_Initialize(&init), "PJRT_Plugin_Initialize");

    PJRT_Client_Create_Args create{};
    create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    create.create_options = nullptr;
    create.num_options = 0;
    Check(api_->PJRT_Client_Create(&create), "PJRT_Client_Create");
    client_ = create.client;

    PJRT_Client_Devices_Args devices{};
    devices.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
    devices.client = client_;
    Check(api_->PJRT_Client_Devices(&devices), "PJRT_Client_Devices");
    for (size_t i = 0; i < devices.num_devices; ++i) {
      devices_.push_back(const_cast<PJRT_Device*>(devices.devices[i]));
    }
    num_devices_ = static_cast<int>(devices_.size());

    std::string platform = "unknown";
    if (api_->PJRT_Client_PlatformName != nullptr) {
      PJRT_Client_PlatformName_Args name{};
      name.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
      name.client = client_;
      if (api_->PJRT_Client_PlatformName(&name) == nullptr) {
        platform.assign(name.platform_name, name.platform_name_size);
      }
    }

    char buffer[128];
    snprintf(buffer,
             sizeof(buffer),
             "initialized (platform=%s, devices=%d)",
             platform.c_str(),
             num_devices_);
    status_ = buffer;
  } catch (const std::exception& e) {
    client_ = nullptr;
    devices_.clear();
    num_devices_ = 0;
    status_ = e.what();
  }
}

void PjrtRuntime::Check(PJRT_Error* error, const char* what) const {
  if (error == nullptr) {
    return;
  }

  std::string message = "<no message>";
  if (api_ != nullptr && api_->PJRT_Error_Message != nullptr) {
    PJRT_Error_Message_Args args{};
    args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    args.error = error;
    api_->PJRT_Error_Message(&args);
    if (args.message != nullptr) {
      message.assign(args.message, args.message_size);
    }
  }
  if (api_ != nullptr && api_->PJRT_Error_Destroy != nullptr) {
    PJRT_Error_Destroy_Args destroy{};
    destroy.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy.error = error;
    api_->PJRT_Error_Destroy(&destroy);
  }
  PADDLE_THROW(phi::errors::External("tpu: " + std::string(what) +
                                     " failed: " + message));
}

PJRT_Buffer* PjrtRuntime::Upload(const void* data,
                                 const std::vector<int64_t>& dims,
                                 PJRT_Buffer_Type type) {
  if (!ok()) {
    PADDLE_THROW(phi::errors::External("tpu: PJRT runtime unavailable: " +
                                       status_));
  }

  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = client_;
  args.data = data;
  args.type = type;
  args.dims = dims.data();
  args.num_dims = dims.size();
  args.byte_strides = nullptr;
  args.num_byte_strides = 0;
  args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = device();
  args.memory = nullptr;
  args.device_layout = nullptr;
  Check(api_->PJRT_Client_BufferFromHostBuffer(&args),
        "PJRT_Client_BufferFromHostBuffer");

  if (args.done_with_host_buffer != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = args.done_with_host_buffer;
    Check(api_->PJRT_Event_Await(&await), "PJRT_Event_Await(upload)");
  }
  return args.buffer;
}

void PjrtRuntime::Download(PJRT_Buffer* src,
                           void* dst,
                           size_t bytes,
                           const std::vector<int64_t>& dims,
                           PJRT_Buffer_Type type) {
  // libtpu rejects a strided host_layout and ignores result_layout, so fetch
  // the raw device bytes and permute here when the device layout is not
  // row-major. Ground truth (poc/pjrt-native/layout_probe): a [8,32]x[32,4]
  // matmul comes back column-major with minor_to_major=[0,1].
  std::vector<uint8_t> raw(bytes);

  PJRT_Buffer_ToHostBuffer_Args args{};
  args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  args.src = src;
  args.host_layout = nullptr;
  args.dst = raw.data();
  args.dst_size = bytes;
  Check(api_->PJRT_Buffer_ToHostBuffer(&args), "PJRT_Buffer_ToHostBuffer");
  if (args.event != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = args.event;
    Check(api_->PJRT_Event_Await(&await), "PJRT_Event_Await(download)");
  }

  const size_t rank = dims.size();
  PJRT_Buffer_GetMemoryLayout_Args la{};
  la.struct_size = PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE;
  la.buffer = src;
  const bool have_layout =
      api_->PJRT_Buffer_GetMemoryLayout != nullptr &&
      api_->PJRT_Buffer_GetMemoryLayout(&la) == nullptr &&
      la.layout.type == PJRT_Buffer_MemoryLayout_Type_Tiled &&
      la.layout.tiled.minor_to_major_size == rank;
  if (!have_layout || rank == 0) {
    memcpy(dst, raw.data(), bytes);
    return;
  }

  // Byte strides implied by the device's minor-to-major order.
  std::vector<int64_t> strides(rank, 0);
  int64_t accumulated = PjrtTypeSize(type);
  bool row_major = true;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t dim = la.layout.tiled.minor_to_major[i];
    if (dim < 0 || static_cast<size_t>(dim) >= rank) {
      memcpy(dst, raw.data(), bytes);
      return;
    }
    strides[dim] = accumulated;
    accumulated *= dims[dim];
  }
  for (size_t d = 0; d < rank; ++d) {
    int64_t expected = 1;
    for (size_t e = d + 1; e < rank; ++e) {
      expected *= dims[e];
    }
    expected *= static_cast<int64_t>(PjrtTypeSize(type));
    if (strides[d] != expected) {
      row_major = false;
    }
  }
  if (row_major) {
    memcpy(dst, raw.data(), bytes);
    return;
  }

  const size_t elem = PjrtTypeSize(type);
  size_t total = 1;
  for (int64_t dim : dims) {
    total *= static_cast<size_t>(dim);
  }
  std::vector<int64_t> index(rank, 0);
  for (size_t linear = 0; linear < total; ++linear) {
    int64_t offset = 0;
    for (size_t d = 0; d < rank; ++d) {
      offset += index[d] * strides[d];
    }
    memcpy(static_cast<uint8_t*>(dst) + linear * elem, raw.data() + offset,
           elem);
    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
      if (++index[d] < dims[d]) {
        break;
      }
      index[d] = 0;
    }
  }
}

PJRT_Buffer* PjrtRuntime::Run(const std::string& mlir,
                              const std::vector<PJRT_Buffer*>& inputs,
                              const std::vector<int64_t>& out_dims,
                              PJRT_Buffer_Type out_type) {
  (void)out_dims;
  (void)out_type;
  return RunMulti(mlir, inputs, 1)[0];
}

std::vector<PJRT_Buffer*> PjrtRuntime::RunMulti(
    const std::string& mlir,
    const std::vector<PJRT_Buffer*>& inputs,
    size_t num_outputs) {
  PJRT_LoadedExecutable* executable = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    executable = CompileLocked(mlir);
  }

  std::vector<PJRT_Buffer*> outputs(num_outputs, nullptr);
  PJRT_Buffer* const* argument_lists[1] = {inputs.data()};
  PJRT_Buffer** output_lists[1] = {outputs.data()};
  PJRT_Event* complete_events[1] = {nullptr};

  PJRT_LoadedExecutable_Execute_Args args{};
  args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  args.executable = executable;
  // libtpu segfaults on a null options pointer even though the fields are
  // unused; always pass a zero-initialized struct.
  PJRT_ExecuteOptions options{};
  options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  args.options = &options;
  args.argument_lists = argument_lists;
  args.num_devices = 1;
  args.num_args = inputs.size();
  args.output_lists = output_lists;
  args.device_complete_events = complete_events;
  args.execute_device = device();
  Check(api_->PJRT_LoadedExecutable_Execute(&args),
        "PJRT_LoadedExecutable_Execute");
  // Streams are not implemented yet, so kernels are synchronous: wait here
  // rather than letting results queue up invisibly.
  if (complete_events[0] != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = complete_events[0];
    Check(api_->PJRT_Event_Await(&await), "PJRT_Event_Await(execute)");
  }
  return outputs;
}

PJRT_LoadedExecutable* PjrtRuntime::CompileLocked(const std::string& mlir) {
  auto it = cache_.find(mlir);
  if (it != cache_.end()) {
    return it->second;
  }

  if (getenv("PXLA_DUMP_HLO") != nullptr) {
    fprintf(stderr, "=== tpu HLO ===\n%s=== end ===\n", mlir.c_str());
  }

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
  Check(api_->PJRT_Client_Compile(&args), "PJRT_Client_Compile");

  cache_[mlir] = args.executable;
  return args.executable;
}

PJRT_Buffer* PjrtRuntime::ZeroBuffer(const std::vector<int64_t>& dims,
                                     PJRT_Buffer_Type type) {
  std::string key = std::to_string(static_cast<int>(type));
  size_t numel = 1;
  for (int64_t dim : dims) {
    key += "x" + std::to_string(dim);
    numel *= static_cast<size_t>(dim);
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = zeros_.find(key);
    if (it != zeros_.end()) {
      return it->second;
    }
  }
  std::vector<uint8_t> zeros(numel * PjrtTypeSize(type), 0);
  PJRT_Buffer* buffer = Upload(zeros.data(), dims, type);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    zeros_[key] = buffer;
  }
  return buffer;
}

bool PjrtRuntime::MemoryStats(int64_t* bytes_limit,
                              int64_t* bytes_in_use) const {
  if (api_ == nullptr || device() == nullptr ||
      api_->PJRT_Device_MemoryStats == nullptr) {
    return false;
  }
  PJRT_Device_MemoryStats_Args args{};
  args.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE;
  args.device = device();
  if (api_->PJRT_Device_MemoryStats(&args) != nullptr) {
    return false;
  }
  if (args.bytes_limit_is_set) {
    *bytes_limit = args.bytes_limit;
  }
  *bytes_in_use = args.bytes_in_use;
  return args.bytes_limit_is_set;
}

void PjrtRuntime::Destroy(PJRT_Buffer* buffer) {
  if (buffer == nullptr || api_ == nullptr ||
      api_->PJRT_Buffer_Destroy == nullptr) {
    return;
  }
  PJRT_Buffer_Destroy_Args args{};
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = buffer;
  api_->PJRT_Buffer_Destroy(&args);
}

}  // namespace pxla
