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
void LayerNormKernel(const phi::Context& dev_ctx,
                     const phi::DenseTensor& x,
                     const paddle::optional<phi::DenseTensor>& scale,
                     const paddle::optional<phi::DenseTensor>& bias,
                     float epsilon,
                     int begin_norm_axis,
                     phi::DenseTensor* out,
                     phi::DenseTensor* mean,
                     phi::DenseTensor* variance) {
  const std::vector<int64_t> dims = ShapeOf(x);
  int axis = begin_norm_axis < 0
                 ? begin_norm_axis + static_cast<int>(dims.size())
                 : begin_norm_axis;
  Require(axis >= 0 && axis < static_cast<int>(dims.size()),
          "layer_norm: begin_norm_axis out of range");

  void* allocation = dev_ctx.template Alloc<T>(out);
  // Forward never reads these, but Paddle expects them allocated.
  if (mean != nullptr) {
    dev_ctx.template Alloc<T>(mean);
  }
  if (variance != nullptr) {
    dev_ctx.template Alloc<T>(variance);
  }
  if (out->numel() == 0) {
    return;
  }

  const bool has_scale = scale.get_ptr() != nullptr;
  const bool has_bias = bias.get_ptr() != nullptr;
  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::string mlir = pxla::BuildLayerNorm(
      dims, axis, static_cast<double>(epsilon), has_scale, has_bias,
      pxla::ElemName(kType));

  std::vector<PJRT_Buffer*> inputs = {DeviceOf<T>(x)};
  if (has_scale) {
    inputs.push_back(DeviceOf<T>(scale.get()));
  }
  if (has_bias) {
    inputs.push_back(DeviceOf<T>(bias.get()));
  }

  PJRT_Buffer* result = pxla::PjrtRuntime::Get().Run(mlir, inputs, dims, kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(layer_norm,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::LayerNormKernel,
                    float,
                    double) {}
