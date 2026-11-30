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

template <typename T>
void SubtractKernel(const phi::Context& dev_ctx,
                    const phi::DenseTensor& x,
                    const phi::DenseTensor& y,
                    phi::DenseTensor* out) {
  const std::vector<int64_t> x_dims = ShapeOf(x);
  const std::vector<int64_t> y_dims = ShapeOf(y);
  std::vector<int64_t> out_dims;
  Require(pxla::BroadcastShape(x_dims, y_dims, &out_dims),
          "subtract: incompatible shapes");

  void* allocation = dev_ctx.template Alloc<T>(out);
  if (out->numel() == 0) {
    return;
  }

  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const char* elem = pxla::ElemName(kType);
  const std::string mlir =
      (x_dims == out_dims && y_dims == out_dims)
          ? pxla::BuildBinary("subtract", out_dims, elem)
          : pxla::BuildBroadcastBinary("subtract", out_dims, x_dims, y_dims,
                                       elem);

  PJRT_Buffer* result = pxla::PjrtRuntime::Get().Run(
      mlir, {DeviceOf<T>(x), DeviceOf<T>(y)}, out_dims, kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(subtract,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::SubtractKernel,
                    float,
                    double,
                    int32_t,
                    int64_t) {}
