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
void AddKernel(const phi::Context& dev_ctx,
               const phi::DenseTensor& x,
               const phi::DenseTensor& y,
               phi::DenseTensor* out) {
  const std::vector<int64_t> dims = ShapeOf(x);
  Require(ShapeOf(y) == dims,
          "add: only equal shapes are supported, broadcasting is not "
          "implemented yet");

  T* out_data = dev_ctx.template Alloc<T>(out);
  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::string mlir = pxla::BuildBinary("add", dims, pxla::ElemName(kType));

  pxla::PjrtRuntime& runtime = pxla::PjrtRuntime::Get();
  BufferGuard lhs(runtime.Upload(x.data<T>(), dims, kType));
  BufferGuard rhs(runtime.Upload(y.data<T>(), dims, kType));
  BufferGuard result(runtime.Run(mlir, {lhs.get(), rhs.get()}));

  runtime.Download(result.get(), out_data, out->numel() * sizeof(T));
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(add,
                    custom_tpu,
                    ALL_LAYOUT,
                    custom_kernel::AddKernel,
                    float,
                    double,
                    int32_t,
                    int64_t) {}
