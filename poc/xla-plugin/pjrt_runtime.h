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

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "pjrt_c_api.h"

namespace pxla {

// One PJRT client on one TPU device.
//
// Phase 1 keeps the "device memory" model simple: allocations handed to Paddle
// are host staging buffers, and every kernel uploads -> compiles -> runs ->
// downloads. That is slow but it lets Paddle's eager executor drive TPU work
// before the allocator/PJRT_Buffer ownership question is solved (Phase 1 step 2).
class PjrtRuntime {
 public:
  static PjrtRuntime& Get();

  bool ok() const { return client_ != nullptr; }
  int num_devices() const { return num_devices_; }
  const std::string& status() const { return status_; }
  PJRT_Client* client() const { return client_; }
  PJRT_Device* device() const {
    return devices_.empty() ? nullptr : devices_[0];
  }

  // Uploads a host buffer. Blocks until libtpu is done with `data`.
  PJRT_Buffer* Upload(const void* data,
                      const std::vector<int64_t>& dims,
                      PJRT_Buffer_Type type);

  // Downloads into `dst` in row-major order, blocking until the copy
  // completes. The device layout is not necessarily row-major (TPU matmul
  // outputs are often transposed), so the host layout must be explicit.
  void Download(PJRT_Buffer* src,
                void* dst,
                size_t bytes,
                const std::vector<int64_t>& dims,
                PJRT_Buffer_Type type);

  // Compiles `mlir` (cached by its text) and runs it with `inputs`,
  // returning the single output buffer. `out_dims`/`out_type` are used to
  // request a row-major result layout, so downloads can be read directly.
  PJRT_Buffer* Run(const std::string& mlir,
                   const std::vector<PJRT_Buffer*>& inputs,
                   const std::vector<int64_t>& out_dims,
                   PJRT_Buffer_Type out_type);

  // Same as Run() but returns every result of a multi-output program (a
  // StableHLO function returning a tuple), in order.
  std::vector<PJRT_Buffer*> RunMulti(const std::string& mlir,
                                     const std::vector<PJRT_Buffer*>& inputs,
                                     size_t num_outputs);

  void Destroy(PJRT_Buffer* buffer);

  // Device memory limits reported by the backend (TPU HBM). Returns false if
  // the platform does not implement PJRT_Device_MemoryStats.
  bool MemoryStats(int64_t* bytes_limit, int64_t* bytes_in_use) const;

  // A cached all-zero device buffer for (dims, type). Used as the second
  // operand of `add` to force a real device-side copy instead of an alias.
  PJRT_Buffer* ZeroBuffer(const std::vector<int64_t>& dims,
                          PJRT_Buffer_Type type);

 private:
  PjrtRuntime();
  void Init();
  PJRT_LoadedExecutable* CompileLocked(const std::string& mlir);
  void Check(PJRT_Error* error, const char* what) const;

  const PJRT_Api* api_ = nullptr;
  PJRT_Client* client_ = nullptr;
  std::vector<PJRT_Device*> devices_;
  int num_devices_ = 0;
  std::string status_ = "not initialized";

  std::mutex mutex_;
  std::unordered_map<std::string, PJRT_LoadedExecutable*> cache_;
  std::unordered_map<std::string, PJRT_Buffer*> zeros_;
};

}  // namespace pxla
