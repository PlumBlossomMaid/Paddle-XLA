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
void TransposeKernel(const phi::Context& dev_ctx,
                     const phi::DenseTensor& x,
                     const std::vector<int>& axis,
                     phi::DenseTensor* out) {
  const std::vector<int64_t> in_dims = ShapeOf(x);
  Require(axis.size() == in_dims.size(), "transpose: perm rank mismatch");

  std::vector<bool> seen(axis.size(), false);
  for (int p : axis) {
    Require(p >= 0 && static_cast<size_t>(p) < axis.size(),
            "transpose: perm out of range");
    Require(!seen[p], "transpose: duplicate axis in perm");
    seen[p] = true;
  }

  void* allocation = dev_ctx.template Alloc<T>(out);
  if (out->numel() == 0) {
    return;
  }

  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::string mlir =
      pxla::BuildTranspose(in_dims, axis, pxla::ElemName(kType));

  PJRT_Buffer* result = pxla::PjrtRuntime::Get().Run(
      mlir, {DeviceOf<T>(x)}, ShapeOf(*out), kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(transpose,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::TransposeKernel,
                    float,
                    double,
                    int32_t,
                    int64_t) {}
