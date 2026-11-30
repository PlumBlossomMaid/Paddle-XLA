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

#include "device_buffer.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

#include "paddle/phi/core/enforce.h"
#include "pjrt_runtime.h"

namespace pxla {
namespace {

struct State {
  PJRT_Buffer* device = nullptr;
  bool device_valid = false;
  bool host_valid = true;  // host bytes at the key address are current
  size_t device_bytes = 0;
  std::vector<int64_t> dims;
  PJRT_Buffer_Type type = PJRT_Buffer_Type_F32;
};

std::mutex g_mutex;
std::atomic<size_t> g_device_bytes{0};
std::unordered_map<const void*, State> g_states;
std::map<uintptr_t, size_t> g_chunks;  // base -> size

size_t Product(const std::vector<int64_t>& dims) {
  size_t total = 1;
  for (int64_t dim : dims) {
    total *= static_cast<size_t>(dim);
  }
  return total;
}

void DropDevice(State* state) {
  if (state->device != nullptr) {
    PjrtRuntime::Get().Destroy(state->device);
    state->device = nullptr;
  }
  if (state->device_bytes != 0) {
    g_device_bytes.fetch_sub(state->device_bytes, std::memory_order_relaxed);
    state->device_bytes = 0;
  }
  state->device_valid = false;
  state->dims.clear();
}

// Makes the host bytes for `ptr` current, downloading if a kernel wrote a newer
// device copy. Caller holds g_mutex.
void EnsureHostLocked(const void* ptr, State* state) {
  if (state->host_valid) {
    return;
  }
  PADDLE_ENFORCE_EQ(state->device_valid, true,
                    phi::errors::PreconditionNotMet(
                        "tpu: tensor has neither host nor device data"));
  PjrtRuntime::Get().Download(state->device, const_cast<void*>(ptr),
                              state->device_bytes, state->dims, state->type);
  state->host_valid = true;
}

}  // namespace

size_t PjrtTypeSize(PJRT_Buffer_Type type) {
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

void RegisterChunk(void* base, size_t size) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_chunks[reinterpret_cast<uintptr_t>(base)] = size;
}

void UnregisterChunk(void* base, size_t size) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
  const uintptr_t end = begin + size;
  std::lock_guard<std::mutex> lock(g_mutex);
  g_chunks.erase(begin);
  for (auto it = g_states.begin(); it != g_states.end();) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(it->first);
    if (address >= begin && address < end) {
      DropDevice(&it->second);
      it = g_states.erase(it);
    } else {
      ++it;
    }
  }
}

void WriteHost(void* ptr, const void* src, size_t size) {
  std::lock_guard<std::mutex> lock(g_mutex);
  memcpy(ptr, src, size);
  auto it = g_states.find(ptr);
  if (it != g_states.end()) {
    // The cached device copy is stale now.
    DropDevice(&it->second);
    it->second.host_valid = true;
  }
}

void ReadHost(const void* ptr, void* dst, size_t size) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_states.find(ptr);
  if (it != g_states.end() && it->second.device_valid) {
    EnsureHostLocked(ptr, &it->second);
  }
  memcpy(dst, ptr, size);
}

bool DeviceShape(void* ptr, std::vector<int64_t>* dims) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_states.find(ptr);
  if (it == g_states.end() || !it->second.device_valid) {
    return false;
  }
  *dims = it->second.dims;
  return true;
}

PJRT_Buffer* ToDevice(void* ptr,
                      const std::vector<int64_t>& dims,
                      PJRT_Buffer_Type type) {
  std::lock_guard<std::mutex> lock(g_mutex);
  State& state = g_states[ptr];
  if (state.device_valid && state.dims == dims && state.type == type) {
    return state.device;
  }
  if (state.device_valid) {
    // Shape or dtype reinterpretation (reshape, view): the cached buffer cannot
    // be reused, so materialize the bytes and upload under the new contract.
    EnsureHostLocked(ptr, &state);
    DropDevice(&state);
  }
  PADDLE_ENFORCE_EQ(state.host_valid, true,
                    phi::errors::PreconditionNotMet(
                        "tpu: input tensor has no initialized data"));

  state.type = type;
  state.dims = dims;
  state.device = PjrtRuntime::Get().Upload(ptr, dims, type);
  state.device_valid = true;
  state.device_bytes = Product(dims) * PjrtTypeSize(type);
  g_device_bytes.fetch_add(state.device_bytes, std::memory_order_relaxed);
  return state.device;
}

void SetDevice(void* ptr,
               PJRT_Buffer* device,
               const std::vector<int64_t>& dims,
               PJRT_Buffer_Type type) {
  std::lock_guard<std::mutex> lock(g_mutex);
  State& state = g_states[ptr];
  DropDevice(&state);
  state.device = device;
  state.device_valid = true;
  state.host_valid = false;  // the kernel result only exists on the device
  state.dims = dims;
  state.type = type;
  state.device_bytes = Product(dims) * PjrtTypeSize(type);
  g_device_bytes.fetch_add(state.device_bytes, std::memory_order_relaxed);
}

bool DeviceShape(const void* ptr,
                 std::vector<int64_t>* dims,
                 PJRT_Buffer_Type* type) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_states.find(ptr);
  if (it == g_states.end() || !it->second.device_valid) {
    return false;
  }
  *dims = it->second.dims;
  *type = it->second.type;
  return true;
}

size_t DeviceBytesInUse() {
  return g_device_bytes.load(std::memory_order_relaxed);
}

}  // namespace pxla
