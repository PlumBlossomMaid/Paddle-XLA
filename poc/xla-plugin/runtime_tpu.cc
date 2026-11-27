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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "paddle/phi/backends/device_ext.h"
#include "pjrt_runtime.h"

namespace {

int g_current_device = 0;
constexpr size_t kStagingBudgetBytes = size_t(8) << 30;

size_t ReadMeminfoKb(const char* key) {
  FILE* fp = fopen("/proc/meminfo", "r");
  if (fp == nullptr) {
    return 0;
  }
  char line[256];
  size_t value = 0;
  const size_t key_len = strlen(key);
  while (fgets(line, sizeof(line), fp) != nullptr) {
    if (strncmp(line, key, key_len) == 0) {
      sscanf(line + key_len, "%zu", &value);
      break;
    }
  }
  fclose(fp);
  return value;
}

int DeviceCount() {
  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  if (!runtime.ok()) {
    std::cerr << "[custom_tpu] PJRT unavailable: " << runtime.status()
              << std::endl;
    return 0;
  }
  return runtime.num_devices();
}

}  // namespace

extern "C" {

C_Status Init() {
  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  std::cout << "[custom_tpu] " << runtime.status() << std::endl;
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

// Phase 1: device memory is host staging memory. Real PJRT buffer handles come
// with the allocator rework (Phase 1 step 2).
C_Status Allocate(const C_Device device, void** ptr, size_t size) {
  void* data = malloc(size);
  if (data == nullptr) {
    *ptr = nullptr;
    return C_FAILED;
  }
  *ptr = data;
  return C_SUCCESS;
}

C_Status Deallocate(const C_Device device, void* ptr, size_t size) {
  free(ptr);
  return C_SUCCESS;
}

C_Status MemCpy(const C_Device device,
                void* dst,
                const void* src,
                size_t size) {
  memcpy(dst, src, size);
  return C_SUCCESS;
}

C_Status AsyncMemCpy(const C_Device device,
                     C_Stream stream,
                     void* dst,
                     const void* src,
                     size_t size) {
  memcpy(dst, src, size);
  return C_SUCCESS;
}

C_Status MemCpyP2P(const C_Device dst_device,
                   const C_Device src_device,
                   void* dst,
                   const void* src,
                   size_t size) {
  memcpy(dst, src, size);
  return C_SUCCESS;
}

C_Status AsyncMemCpyP2P(const C_Device dst_device,
                        const C_Device src_device,
                        C_Stream stream,
                        void* dst,
                        const void* src,
                        size_t size) {
  memcpy(dst, src, size);
  return C_SUCCESS;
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

// Reports the host staging budget rather than TPU HBM: Paddle allocates from
// this pool with device_memory_allocate, which currently returns host memory.
C_Status DeviceMemStats(const C_Device device,
                        size_t* total_memory,
                        size_t* free_memory) {
  const size_t host_total = ReadMeminfoKb("MemTotal:") * 1024;
  const size_t host_free = ReadMeminfoKb("MemAvailable:") * 1024;
  *total_memory = kStagingBudgetBytes;
  *free_memory = host_total == 0 ? kStagingBudgetBytes / 2
                                 : (host_free < kStagingBudgetBytes
                                        ? host_free
                                        : kStagingBudgetBytes);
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
  params->device_type = const_cast<char*>("custom_tpu");
  params->sub_device_type = const_cast<char*>("v0.2");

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

  params->interface->memory_copy_h2d = MemCpy;
  params->interface->memory_copy_d2d = MemCpy;
  params->interface->memory_copy_d2h = MemCpy;
  params->interface->memory_copy_p2p = MemCpyP2P;
  params->interface->async_memory_copy_h2d = AsyncMemCpy;
  params->interface->async_memory_copy_d2d = AsyncMemCpy;
  params->interface->async_memory_copy_d2h = AsyncMemCpy;
  params->interface->async_memory_copy_p2p = AsyncMemCpyP2P;
  params->interface->device_memory_allocate = Allocate;
  params->interface->host_memory_allocate = Allocate;
  params->interface->unified_memory_allocate = Allocate;
  params->interface->device_memory_deallocate = Deallocate;
  params->interface->host_memory_deallocate = Deallocate;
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

}  // extern "C"
