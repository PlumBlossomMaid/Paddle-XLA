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

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hlo.h"
#include "paddle/phi/capi/all.h"
#include "paddle/phi/core/enforce.h"
#include "pjrt_runtime.h"

namespace custom_kernel {

template <typename T>
struct PjrtType;

template <>
struct PjrtType<float> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_F32;
};
template <>
struct PjrtType<double> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_F64;
};
template <>
struct PjrtType<int32_t> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_S32;
};
template <>
struct PjrtType<int64_t> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_S64;
};

inline std::vector<int64_t> ShapeOf(const phi::DenseTensor& tensor) {
  std::vector<int64_t> dims(tensor.dims().size());
  for (int i = 0; i < tensor.dims().size(); ++i) {
    dims[i] = tensor.dims()[i];
  }
  return dims;
}

// Throws Paddle's EnforceNotMet so the failure surfaces as a Python exception
// instead of aborting the interpreter.
inline void Require(bool condition, const std::string& message) {
  if (!condition) {
    PADDLE_THROW(phi::errors::InvalidArgument("custom_tpu: " + message));
  }
}

// Destroys the PJRT buffer on scope exit so that exceptions do not leak it.
class BufferGuard {
 public:
  explicit BufferGuard(PJRT_Buffer* buffer) : buffer_(buffer) {}
  ~BufferGuard() { pxla::PjrtRuntime::Get().Destroy(buffer_); }
  BufferGuard(const BufferGuard&) = delete;
  BufferGuard& operator=(const BufferGuard&) = delete;

  PJRT_Buffer* get() const { return buffer_; }

 private:
  PJRT_Buffer* buffer_;
};

}  // namespace custom_kernel
