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

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <vector>

#include "device_buffer.h"
#include "hlo.h"
#include "paddle/phi/backends/device_ext.h"
#include "pjrt_runtime.h"

namespace {

int g_current_device = 0;
constexpr size_t kDefaultHbmBytes = size_t(16) << 30;  // TPU v5e-1 HBM

int DeviceCount() {
  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  if (!runtime.ok()) {
    std::cerr << "[tpu] PJRT unavailable: " << runtime.status() << std::endl;
    return 0;
  }
  return runtime.num_devices();
}

// Keeps C ABI entry points from leaking C++ exceptions across the boundary.
template <typename Fn>
C_Status Guard(Fn&& fn) {
  try {
    fn();
    return C_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << "[tpu] " << e.what() << std::endl;
    return C_FAILED;
  }
}

size_t HbmBytes() {
  const char* raw = std::getenv("PXLA_HBM_BYTES");
  if (raw != nullptr && raw[0] != '\0') {
    return static_cast<size_t>(strtoull(raw, nullptr, 10));
  }
  return kDefaultHbmBytes;
}

}  // namespace

extern "C" {

C_Status Init() {
  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  std::cout << "[tpu] " << runtime.status() << std::endl;
  int64_t limit = 0;
  int64_t in_use = 0;
  if (runtime.MemoryStats(&limit, &in_use)) {
    std::cout << "[tpu] HBM " << (limit >> 20) << " MiB (in use "
              << (in_use >> 20) << " MiB)" << std::endl;
  }
  return C_SUCCESS;
}

C_Status Finalize() { return C_SUCCESS; }

C_Status InitDevice(const C_Device device) {
  g_current_device = device->id;
  return C_SUCCESS;
}

C_Status SetDevice(const C_Device device) {
  g_current_device = device->id;
  return C_SUCCESS;
}

C_Status GetDevice(const C_Device device) {
  device->id = g_current_device;
  return C_SUCCESS;
}

C_Status DestroyDevice(const C_Device device) { return C_SUCCESS; }

C_Status GetDevicesCount(size_t* count) {
  *count = static_cast<size_t>(DeviceCount());
  return C_SUCCESS;
}

C_Status GetDevicesList(size_t* devices) {
  const int count = DeviceCount();
  for (int i = 0; i < count; ++i) {
    devices[i] = static_cast<size_t>(i);
  }
  return C_SUCCESS;
}

C_Status VisibleDevices(size_t* devices) {
  const int count = DeviceCount();
  for (int i = 0; i < count; ++i) {
    devices[i] = static_cast<size_t>(i);
  }
  return C_SUCCESS;
}

// The pointer handed to Paddle is a DeviceBuffer wrapper: PJRT buffers are
// opaque handles, and data stays on the TPU between kernels.
bool DebugAlloc() {
  static const bool enabled = std::getenv("PXLA_DEBUG_ALLOC") != nullptr;
  return enabled;
}

C_Status Allocate(const C_Device device, void** ptr, size_t size) {
  return Guard([&]() {
    void* data = malloc(size == 0 ? 1 : size);
    if (data == nullptr) {
      throw std::bad_alloc();
    }
    pxla::RegisterChunk(data, size);
    *ptr = data;
    if (DebugAlloc()) {
      std::cerr << "[tpu] alloc " << data << " size " << size << std::endl;
    }
  });
}

// Host allocations (D2H targets, HostAlloc) are real host memory.
C_Status AllocateHost(const C_Device device, void** ptr, size_t size) {
  void* data = malloc(size == 0 ? 1 : size);
  *ptr = data;
  if (DebugAlloc()) {
    std::cerr << "[tpu] alloc_host " << data << " size " << size << std::endl;
  }
  return data == nullptr ? C_FAILED : C_SUCCESS;
}

C_Status Deallocate(const C_Device device, void* ptr, size_t size) {
  if (DebugAlloc()) {
    std::cerr << "[tpu] free " << ptr << " size " << size << std::endl;
  }
  return Guard([&]() {
    pxla::UnregisterChunk(ptr, size);
    free(ptr);
  });
}

C_Status DeallocateHost(const C_Device device, void* ptr, size_t size) {
  free(ptr);
  return C_SUCCESS;
}

C_Status MemCpyH2D(const C_Device device,
                   void* dst,
                   const void* src,
                   size_t size) {
  if (std::getenv("PXLA_DEBUG_COPY") != nullptr) {
    std::cerr << "[tpu] interface memcpy_h2d " << size << std::endl;
  }
  return Guard([&]() { pxla::WriteHost(dst, src, size); });
}

C_Status MemCpyD2H(const C_Device device,
                   void* dst,
                   const void* src,
                   size_t size) {
  if (std::getenv("PXLA_DEBUG_COPY") != nullptr) {
    std::cerr << "[tpu] interface memcpy_d2h " << size << std::endl;
  }
  return Guard([&]() { pxla::ReadHost(src, dst, size); });
}

C_Status MemCpyD2D(const C_Device device,
                   void* dst,
                   const void* src,
                   size_t size) {
  if (std::getenv("PXLA_DEBUG_COPY") != nullptr) {
    std::cerr << "[tpu] interface memcpy_d2d " << size << std::endl;
  }
  return Guard([&]() {
    // If the source is already on the device we know its shape, so the copy can
    // run as `add x, 0` on the TPU instead of round-tripping through the host.
    std::vector<int64_t> dims;
    PJRT_Buffer_Type type = PJRT_Buffer_Type_F32;
    if (pxla::DeviceShape(src, &dims, &type)) {
      const char* elem = pxla::ElemName(type);
      if (elem != nullptr) {
        pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
        const std::string mlir = pxla::BuildBinary("add", dims, elem);
        PJRT_Buffer* result = runtime.Run(
            mlir, {pxla::ToDevice(const_cast<void*>(src), dims, type),
                   runtime.ZeroBuffer(dims, type)},
            dims, type);
        pxla::SetDevice(dst, result, dims, type);
        return;
      }
    }
    std::vector<uint8_t> staging(size);
    pxla::ReadHost(src, staging.data(), size);
    pxla::WriteHost(dst, staging.data(), size);
  });
}

C_Status MemCpyP2P(const C_Device dst_device,
                   const C_Device src_device,
                   void* dst,
                   const void* src,
                   size_t size) {
  return MemCpyD2D(dst_device, dst, src, size);
}

C_Status AsyncMemCpyH2D(const C_Device device,
                        C_Stream stream,
                        void* dst,
                        const void* src,
                        size_t size) {
  return MemCpyH2D(device, dst, src, size);
}

C_Status AsyncMemCpyD2H(const C_Device device,
                        C_Stream stream,
                        void* dst,
                        const void* src,
                        size_t size) {
  return MemCpyD2H(device, dst, src, size);
}

C_Status AsyncMemCpyD2D(const C_Device device,
                        C_Stream stream,
                        void* dst,
                        const void* src,
                        size_t size) {
  return MemCpyD2D(device, dst, src, size);
}

C_Status AsyncMemCpyP2P(const C_Device dst_device,
                        const C_Device src_device,
                        C_Stream stream,
                        void* dst,
                        const void* src,
                        size_t size) {
  return MemCpyP2P(dst_device, src_device, dst, src, size);
}

C_Status CreateStream(const C_Device device, C_Stream* stream) {
  *stream = nullptr;
  return C_SUCCESS;
}

C_Status DestroyStream(const C_Device device, C_Stream stream) {
  return C_SUCCESS;
}

C_Status CreateEvent(const C_Device device, C_Event* event) {
  *event = nullptr;
  return C_SUCCESS;
}

C_Status DestroyEvent(const C_Device device, C_Event event) {
  return C_SUCCESS;
}

C_Status RecordEvent(const C_Device device, C_Stream stream, C_Event event) {
  return C_SUCCESS;
}

C_Status SyncDevice(const C_Device device) { return C_SUCCESS; }

C_Status SyncStream(const C_Device device, C_Stream stream) {
  return C_SUCCESS;
}

C_Status SyncEvent(const C_Device device, C_Event event) { return C_SUCCESS; }

C_Status StreamWaitEvent(const C_Device device,
                         C_Stream stream,
                         C_Event event) {
  return C_SUCCESS;
}

// With data resident in PJRT buffers, this is TPU HBM rather than host RAM.
C_Status DeviceMemStats(const C_Device device,
                        size_t* total_memory,
                        size_t* free_memory) {
  const size_t total = HbmBytes();
  const size_t used = pxla::DeviceBytesInUse();
  *total_memory = total;
  *free_memory = used < total ? total - used : 0;
  (void)device;
  return C_SUCCESS;
}

C_Status DeviceMinChunkSize(const C_Device device, size_t* size) {
  *size = 512;
  return C_SUCCESS;
}

// Single-device for now: collective support lands with Phase 4.
C_Status XcclGetUniqueIdSize(size_t* sz) {
  *sz = sizeof(size_t);
  return C_SUCCESS;
}

C_Status XcclGetUniqueId(C_CCLRootId* unique_id) {
  memset(unique_id->data, 0, unique_id->sz);
  return C_SUCCESS;
}

C_Status XcclCommInitRank(size_t ranks,
                          C_CCLRootId* unique_id,
                          size_t rank,
                          C_CCLComm* comm) {
  return C_FAILED;
}

C_Status XcclDestroyComm(C_CCLComm comm) { return C_SUCCESS; }

C_Status XcclAllReduce(void* send_buf,
                       void* recv_buf,
                       size_t count,
                       C_DataType data_type,
                       C_CCLReduceOp op,
                       C_CCLComm comm,
                       C_Stream stream) {
  return C_FAILED;
}

C_Status XcclBroadcast(void* buf,
                       size_t count,
                       C_DataType data_type,
                       size_t root,
                       C_CCLComm comm,
                       C_Stream stream) {
  return C_FAILED;
}

C_Status ProfilerInitialize(C_Profiler prof, void** user_data) {
  return C_SUCCESS;
}

C_Status ProfilerFinalize(C_Profiler prof, void* user_data) {
  return C_SUCCESS;
}

C_Status ProfilerPrepare(C_Profiler prof, void* user_data) { return C_SUCCESS; }

C_Status ProfilerStart(C_Profiler prof, void* user_data) { return C_SUCCESS; }

C_Status ProfilerStop(C_Profiler prof, void* user_data) { return C_SUCCESS; }

C_Status ProfilerCollectData(C_Profiler prof,
                             uint64_t start_ns,
                             void* user_data) {
  return C_SUCCESS;
}

void InitPlugin(CustomRuntimeParams* params) {
  PADDLE_CUSTOM_RUNTIME_CHECK_VERSION(params);
  params->device_type = const_cast<char*>("tpu");
  params->sub_device_type = const_cast<char*>("v0.3");

  memset(reinterpret_cast<void*>(params->interface), 0,
         sizeof(C_DeviceInterface));

  params->interface->initialize = Init;
  params->interface->finalize = Finalize;

  params->interface->init_device = InitDevice;
  params->interface->set_device = SetDevice;
  params->interface->get_device = GetDevice;
  params->interface->deinit_device = DestroyDevice;

  params->interface->create_stream = CreateStream;
  params->interface->destroy_stream = DestroyStream;

  params->interface->create_event = CreateEvent;
  params->interface->destroy_event = DestroyEvent;
  params->interface->record_event = RecordEvent;

  params->interface->synchronize_device = SyncDevice;
  params->interface->synchronize_stream = SyncStream;
  params->interface->synchronize_event = SyncEvent;
  params->interface->stream_wait_event = StreamWaitEvent;

  params->interface->memory_copy_h2d = MemCpyH2D;
  params->interface->memory_copy_d2d = MemCpyD2D;
  params->interface->memory_copy_d2h = MemCpyD2H;
  params->interface->memory_copy_p2p = MemCpyP2P;
  params->interface->async_memory_copy_h2d = AsyncMemCpyH2D;
  params->interface->async_memory_copy_d2d = AsyncMemCpyD2D;
  params->interface->async_memory_copy_d2h = AsyncMemCpyD2H;
  params->interface->async_memory_copy_p2p = AsyncMemCpyP2P;
  params->interface->device_memory_allocate = Allocate;
  params->interface->host_memory_allocate = AllocateHost;
  params->interface->unified_memory_allocate = Allocate;
  params->interface->device_memory_deallocate = Deallocate;
  params->interface->host_memory_deallocate = DeallocateHost;
  params->interface->unified_memory_deallocate = Deallocate;

  params->interface->get_device_count = GetDevicesCount;
  params->interface->get_device_list = GetDevicesList;
  params->interface->device_memory_stats = DeviceMemStats;
  params->interface->device_min_chunk_size = DeviceMinChunkSize;

  params->interface->xccl_get_unique_id_size = XcclGetUniqueIdSize;
  params->interface->xccl_get_unique_id = XcclGetUniqueId;
  params->interface->xccl_comm_init_rank = XcclCommInitRank;
  params->interface->xccl_destroy_comm = XcclDestroyComm;
  params->interface->xccl_all_reduce = XcclAllReduce;
  params->interface->xccl_broadcast = XcclBroadcast;

  params->interface->profiler_collect_trace_data = ProfilerCollectData;
  params->interface->profiler_initialize = ProfilerInitialize;
  params->interface->profiler_finalize = ProfilerFinalize;
  params->interface->profiler_start_tracing = ProfilerStart;
  params->interface->profiler_stop_tracing = ProfilerStop;
  params->interface->profiler_prepare_tracing = ProfilerPrepare;
}

int pxla_device_memory_stats(long long* bytes_limit, long long* bytes_in_use) {
  int64_t limit = 0;
  int64_t in_use = 0;
  if (!pxla::PjrtRuntime::Get().MemoryStats(&limit, &in_use)) {
    return 0;
  }
  *bytes_limit = limit;
  *bytes_in_use = in_use;
  return 1;
}

}  // extern "C"

// Exported for Python-side guards: how many devices the PJRT client sees.
// A single-chip VM returns 1, so multi-device checks can skip instead of fail.
extern "C" int pxla_tpu_device_count() {
  return pxla::PjrtRuntime::Get().num_devices();
}
