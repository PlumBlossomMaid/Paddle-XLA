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
#include <string>
#include <vector>

#include "device_buffer.h"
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
template <>
struct PjrtType<phi::dtype::float16> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_F16;
};
template <>
struct PjrtType<phi::dtype::bfloat16> {
  static constexpr PJRT_Buffer_Type kType = PJRT_Buffer_Type_BF16;
};

inline std::vector<int64_t> ShapeOf(const phi::DenseTensor& tensor) {
  std::vector<int64_t> dims(tensor.dims().size());
  for (int i = 0; i < tensor.dims().size(); ++i) {
    dims[i] = tensor.dims()[i];
  }
  return dims;
}

inline void* DataOf(const phi::DenseTensor& tensor) {
  return tensor.data<uint8_t>();
}

// Throws Paddle's EnforceNotMet so the failure surfaces as a Python exception
// instead of aborting the interpreter.
inline void Require(bool condition, const std::string& message) {
  if (!condition) {
    PADDLE_THROW(phi::errors::InvalidArgument("tpu: " + message));
  }
}

// Paddle hands back views (transpose shares the base buffer and only changes
// strides), so compact data has to be materialised before use.
inline bool IsCompact(const phi::DenseTensor& tensor) {
  const std::vector<int64_t> dims = ShapeOf(tensor);
  const auto& strides = tensor.strides();
  int64_t expected = 1;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    if (strides[i] != expected) {
      return false;
    }
    expected *= dims[i];
  }
  return true;
}

// Device handle for an input tensor; uploads only if the data is host-resident.
template <typename T>
PJRT_Buffer* DeviceOf(const phi::DenseTensor& tensor) {
  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::vector<int64_t> dims = ShapeOf(tensor);
  if (IsCompact(tensor)) {
    return pxla::ToDevice(DataOf(tensor), dims, kType);
  }

  std::vector<int64_t> base_dims;
  Require(pxla::DeviceShape(DataOf(tensor), &base_dims),
          "non-contiguous view has no device buffer");
  const auto& strides = tensor.strides();
  std::vector<int64_t> stride_values(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    stride_values[i] = strides[i];
  }
  const std::string mlir = pxla::BuildStridedGather(
      base_dims, dims, stride_values, pxla::ElemName(kType));
  return pxla::PjrtRuntime::Get().Run(
      mlir, {pxla::ToDevice(DataOf(tensor), base_dims, kType)}, dims, kType);
}

// Hands a kernel result to the allocation Paddle owns: the data stays in a
// PJRT buffer, and no download happens here.
template <typename T>
void AdoptOutput(void* allocation, PJRT_Buffer* result,
                 const phi::DenseTensor& out) {
  pxla::SetDevice(allocation, result, ShapeOf(out), PjrtType<T>::kType);
}

}  // namespace custom_kernel
