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
#include "precision.h"

namespace custom_kernel {

template <typename T>
void MatmulKernel(const phi::Context& dev_ctx,
                  const phi::DenseTensor& x,
                  const phi::DenseTensor& y,
                  bool transpose_x,
                  bool transpose_y,
                  phi::DenseTensor* out) {
  const std::vector<int64_t> x_dims = ShapeOf(x);
  const std::vector<int64_t> y_dims = ShapeOf(y);
  Require(x_dims.size() >= 2 && y_dims.size() >= 2,
          "matmul: operands must be at least 2-D");

  const int64_t m = transpose_x ? x_dims[x_dims.size() - 1] : x_dims[x_dims.size() - 2];
  const int64_t k = transpose_x ? x_dims[x_dims.size() - 2] : x_dims[x_dims.size() - 1];
  const int64_t y_k = transpose_y ? y_dims[y_dims.size() - 1] : y_dims[y_dims.size() - 2];
  const int64_t n = transpose_y ? y_dims[y_dims.size() - 2] : y_dims[y_dims.size() - 1];
  Require(k == y_k, "matmul: contracting dimensions do not match");

  const bool y_batched = y_dims.size() > 2;
  int64_t batch = 1;
  for (size_t i = 0; i + 2 < x_dims.size(); ++i) {
    batch *= x_dims[i];
  }
  if (y_batched) {
    Require(y_dims.size() == x_dims.size(),
            "matmul: batched operands must have the same rank");
    for (size_t i = 0; i + 2 < y_dims.size(); ++i) {
      Require(y_dims[i] == x_dims[i],
              "matmul: batch dimensions must match");
    }
  }

  void* allocation = dev_ctx.template Alloc<T>(out);
  if (out->numel() == 0) {
    return;
  }

  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  // TPU has no native f32 matmul: DEFAULT/HIGH/HIGHEST select how many bf16
  // correction passes XLA keeps. Configurable at runtime.
  const char* precision =
      pxla::MatmulPrecisionName(pxla::GetMatmulPrecision());
  const std::vector<int64_t> out_dims = ShapeOf(*out);
  const std::string mlir = pxla::BuildMatmulBatched(
      batch, m, k, n, x_dims, y_dims, transpose_x, transpose_y, y_batched,
      out_dims, pxla::ElemName(kType), precision);

  PJRT_Buffer* result = pxla::PjrtRuntime::Get().Run(
      mlir, {DeviceOf<T>(x), DeviceOf<T>(y)}, out_dims, kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(matmul,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::MatmulKernel,
                    float,
                    double) {}
