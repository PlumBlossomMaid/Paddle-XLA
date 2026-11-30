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

// Paddle inserts `contiguous` whenever a kernel demands a compact layout
// (matmul after transpose is the common case). Our buffers are always compact,
// so this is a straight copy: `input + 0`, with zero passed as a runtime input
// so the compiler cannot fold it into an alias.

namespace custom_kernel {

template <typename T>
void ContiguousKernel(const phi::Context& dev_ctx,
                      const phi::DenseTensor& input,
                      phi::DenseTensor* out) {
  void* allocation = dev_ctx.template Alloc<T>(out);
  if (out->numel() == 0) {
    return;
  }

  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::vector<int64_t> dims = ShapeOf(*out);
  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  const std::string mlir =
      pxla::BuildBinary("add", dims, pxla::ElemName(kType));
  PJRT_Buffer* result =
      runtime.Run(mlir, {DeviceOf<T>(input), runtime.ZeroBuffer(dims, kType)},
                  dims, kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(contiguous,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::ContiguousKernel,
                    phi::dtype::float16,
                    float,
                    double,
                    int32_t,
                    int64_t) {}
