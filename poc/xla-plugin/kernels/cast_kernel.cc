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

#include "op_common.h"

namespace custom_kernel {
namespace {

// The kernel is instantiated on the *source* type (Paddle keys `cast` by the
// input dtype); the destination comes from the output tensor.
PJRT_Buffer_Type DestinationType(phi::DataType dtype) {
  switch (dtype) {
    case phi::DataType::FLOAT32:
      return PJRT_Buffer_Type_F32;
    case phi::DataType::FLOAT64:
      return PJRT_Buffer_Type_F64;
    case phi::DataType::FLOAT16:
      return PJRT_Buffer_Type_F16;
    case phi::DataType::BFLOAT16:
      return PJRT_Buffer_Type_BF16;
    case phi::DataType::INT32:
      return PJRT_Buffer_Type_S32;
    case phi::DataType::INT64:
      return PJRT_Buffer_Type_S64;
    default:
      Require(false, "cast: unsupported output dtype");
      return PJRT_Buffer_Type_F32;  // unreachable
  }
}

}  // namespace

template <typename T>
void CastKernel(const phi::Context& dev_ctx,
                const phi::DenseTensor& x,
                phi::DenseTensor* out) {
  const std::vector<int64_t> dims = ShapeOf(x);
  constexpr PJRT_Buffer_Type kSrc = PjrtType<T>::kType;
  const PJRT_Buffer_Type dst = DestinationType(out->dtype());

  void* allocation = dev_ctx.Alloc(out, out->dtype());
  if (out->numel() == 0) {
    return;
  }

  const std::string mlir = pxla::BuildConvert(
      dims, pxla::ElemName(kSrc), pxla::ElemName(dst));
  PJRT_Buffer* result =
      pxla::PjrtRuntime::Get().Run(mlir, {DeviceOf<T>(x)}, dims, dst);
  pxla::SetDevice(allocation, result, dims, dst);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(cast,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::CastKernel,
                    float,
                    double,
                    int32_t,
                    int64_t,
                    phi::dtype::float16,
                    phi::dtype::bfloat16) {}
