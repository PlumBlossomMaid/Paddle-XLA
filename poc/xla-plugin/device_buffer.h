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
#include <vector>

#include "pjrt_c_api.h"

namespace pxla {

// Device memory as Paddle sees it is ordinary addressable memory: its
// BestFitAllocator allocates a chunk and carves tensors out of the tail, so
// kernels receive interior pointers and may touch the bytes directly.
//
// We therefore keep a side table keyed by the exact tensor pointer. A tensor's
// data lives in one of three places:
//
//   host only    -> bytes at `ptr`, no cached device buffer
//   both         -> host bytes plus a PJRT buffer with matching shape/dtype
//   device bias  -> a PJRT buffer, host bytes stale (written by a kernel)
//
// Kernels call ToDevice()/SetDevice() and never copy unless a shape or dtype
// change forces it; Paddle's own H2D/D2H copies touch host bytes.

// Registers a chunk of device memory handed out to Paddle.
void RegisterChunk(void* base, size_t size);

// Drops cached buffers that live inside the chunk. Does not free the chunk.
void UnregisterChunk(void* base, size_t size);

// Copies host bytes in, invalidating any cached device buffer at `ptr`.
void WriteHost(void* ptr, const void* src, size_t size);

// Copies host bytes out, downloading first if the device copy is authoritative.
void ReadHost(const void* ptr, void* dst, size_t size);

// Returns a device buffer matching dims/type, uploading from host if needed.
// Cached shape of a device buffer, for reinterpreting views.
bool DeviceShape(void* ptr, std::vector<int64_t>* dims);

PJRT_Buffer* ToDevice(void* ptr,
                      const std::vector<int64_t>& dims,
                      PJRT_Buffer_Type type);

// Adopts a kernel result; the caller must not destroy `device` afterwards.
void SetDevice(void* ptr,
               PJRT_Buffer* device,
               const std::vector<int64_t>& dims,
               PJRT_Buffer_Type type);

// Shape/dtype of the cached device copy at `ptr`, if there is one.
bool DeviceShape(const void* ptr,
                 std::vector<int64_t>* dims,
                 PJRT_Buffer_Type* type);

// Bytes currently held in PJRT buffers, for device_memory_stats.
size_t DeviceBytesInUse();

// Size in bytes of one element of `type`.
size_t PjrtTypeSize(PJRT_Buffer_Type type);

}  // namespace pxla
