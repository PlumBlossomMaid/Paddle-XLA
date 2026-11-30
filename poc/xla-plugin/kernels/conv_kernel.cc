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

// Paddle accepts paddings either as one value per spatial dim (symmetric) or as
// before/after pairs. Normalise to per-dim (before, after).
std::vector<std::pair<int, int>> NormalisePaddings(
    const std::vector<int>& paddings, size_t rank) {
  std::vector<std::pair<int, int>> pads(rank, {0, 0});
  if (paddings.size() == rank) {
    for (size_t i = 0; i < rank; ++i) {
      pads[i] = {paddings[i], paddings[i]};
    }
  } else if (paddings.size() == 2 * rank) {
    for (size_t i = 0; i < rank; ++i) {
      pads[i] = {paddings[2 * i], paddings[2 * i + 1]};
    }
  } else {
    Require(false, "conv: unsupported paddings size");
  }
  return pads;
}

// SAME spreads the total padding, with the extra row going after the input,
// matching Paddle / TensorFlow.
void ApplySamePadding(const std::vector<int64_t>& in_dims,
                      const std::vector<int64_t>& filter_dims,
                      const std::vector<int>& strides,
                      const std::vector<int>& dilations,
                      std::vector<std::pair<int, int>>* pads) {
  for (size_t i = 0; i < strides.size(); ++i) {
    const int64_t in = in_dims[i + 2];
    const int64_t kernel = filter_dims[i + 2];
    const int64_t effective = dilations[i] * (kernel - 1) + 1;
    const int64_t out = (in + strides[i] - 1) / strides[i];
    const int64_t total = (out - 1) * strides[i] + effective - in;
    const int64_t before = total > 0 ? total / 2 : 0;
    const int64_t after = total > 0 ? total - before : 0;
    (*pads)[i] = {static_cast<int>(before), static_cast<int>(after)};
  }
}

}  // namespace

template <typename T>
void ConvKernel(const phi::Context& dev_ctx,
                const phi::DenseTensor& input,
                const phi::DenseTensor& filter,
                const std::vector<int>& strides,
                const std::vector<int>& paddings,
                const std::string& padding_algorithm,
                const std::vector<int>& dilations,
                int groups,
                const std::string& data_format,
                phi::DenseTensor* out) {
  const std::vector<int64_t> in_dims = ShapeOf(input);
  const std::vector<int64_t> filter_dims = ShapeOf(filter);
  Require(in_dims.size() == 3 || in_dims.size() == 4,
          "conv: only 1-D and 2-D are supported");
  Require(in_dims.size() == filter_dims.size(), "conv: rank mismatch");
  Require(data_format == "NCL" || data_format == "NCHW",
          "conv: only channel-first layouts are supported");

  const size_t rank = in_dims.size() - 2;
  Require(strides.size() == rank && dilations.size() == rank,
          "conv: strides/dilations rank mismatch");
  Require(groups >= 1, "conv: groups must be positive");
  Require(in_dims[1] % groups == 0 && filter_dims[1] * groups == in_dims[1],
          "conv: channel count does not match groups");

  std::vector<std::pair<int, int>> pads;
  if (padding_algorithm == "SAME") {
    pads.assign(rank, {0, 0});
    ApplySamePadding(in_dims, filter_dims, strides, dilations, &pads);
  } else if (padding_algorithm == "VALID") {
    pads.assign(rank, {0, 0});
  } else {
    pads = NormalisePaddings(paddings, rank);
  }

  void* allocation = dev_ctx.template Alloc<T>(out);
  if (out->numel() == 0) {
    return;
  }

  constexpr PJRT_Buffer_Type kType = PjrtType<T>::kType;
  const std::string mlir =
      pxla::BuildConv(in_dims, filter_dims, ShapeOf(*out), strides, pads,
                      dilations, groups, pxla::ElemName(kType));

  PJRT_Buffer* result = pxla::PjrtRuntime::Get().Run(
      mlir, {DeviceOf<T>(input), DeviceOf<T>(filter)}, ShapeOf(*out), kType);
  AdoptOutput<T>(allocation, result, *out);
}

}  // namespace custom_kernel

PD_BUILD_PHI_KERNEL(conv,
                    tpu,
                    ALL_LAYOUT,
                    custom_kernel::ConvKernel,
                    float,
                    double) {}
