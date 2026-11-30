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
//
// TPU-free checks for the StableHLO emitters. These run in CI; the TPU path
// itself is covered by tests/test_ops.py on a real device.

#include <cstdio>
#include <string>
#include <vector>

#include "hlo.h"

namespace {

int g_failures = 0;

void ExpectContains(const std::string& text,
                    const std::string& needle,
                    const char* what) {
  if (text.find(needle) == std::string::npos) {
    std::printf("FAIL %s: missing <%s>\n", what, needle.c_str());
    ++g_failures;
    return;
  }
  std::printf("OK   %s\n", what);
}

void ExpectNotContains(const std::string& text,
                       const std::string& needle,
                       const char* what) {
  if (text.find(needle) != std::string::npos) {
    std::printf("FAIL %s: unexpected <%s>\n", what, needle.c_str());
    ++g_failures;
    return;
  }
  std::printf("OK   %s\n", what);
}

}  // namespace

int main() {
  {
    const std::string mlir = pxla::BuildBinary("add", {2, 3}, "f32");
    ExpectContains(mlir, "stablehlo.add", "binary: op");
    ExpectContains(mlir, "tensor<2x3xf32>", "binary: type");
  }
  {
    const std::string mlir =
        pxla::BuildBroadcastBinary("multiply", {2, 3}, {2, 3}, {3}, "f32");
    ExpectContains(mlir, "stablehlo.broadcast_in_dim", "broadcast: op");
    ExpectContains(mlir, "dims = [1]", "broadcast: axes");
    ExpectNotContains(mlir, "dims = [0, 1]", "broadcast: rhs not re-broadcast");
  }
  {
    const std::string mlir = pxla::BuildAffine({4}, "f32", 2.0, 1.0, true);
    ExpectContains(mlir, "stablehlo.multiply", "affine: scale");
    ExpectContains(mlir, "stablehlo.add", "affine: bias");
    ExpectContains(mlir, "dense<2.0>", "affine: literal keeps decimal point");
  }
  {
    const std::string mlir = pxla::BuildTranspose({2, 3, 4}, {2, 0, 1}, "f32");
    ExpectContains(mlir, "dims = [2, 0, 1]", "transpose: perm");
    ExpectContains(mlir, "tensor<4x2x3xf32>", "transpose: output type");
  }
  {
    const std::string mlir =
        pxla::BuildConv({2, 3, 9}, {6, 1, 3}, {2, 6, 9}, {1}, {{1, 1}}, {1}, 3,
                        "f32");
    ExpectContains(mlir, "dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0]",
                   "conv1d: dim_numbers");
    ExpectContains(mlir, "feature_group_count = 3", "conv1d: groups");
    ExpectContains(mlir, "pad = [[1, 1]]", "conv1d: padding");
  }
  {
    const std::string mlir = pxla::BuildConv({1, 2, 7, 6}, {2, 2, 3, 3},
                                             {1, 2, 7, 6}, {1, 2}, {{1, 1}, {0, 0}},
                                             {1, 2}, 1, "f32");
    ExpectContains(mlir, "dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]",
                   "conv2d: dim_numbers");
    ExpectContains(mlir, "stride = [1, 2]", "conv2d: stride");
    ExpectContains(mlir, "rhs_dilate = [1, 2]", "conv2d: dilation");
  }

  {
    const std::string mlir = pxla::BuildSoftmax({2, 4}, 1, "f32");
    ExpectContains(mlir, "stablehlo.reduce", "softmax: reduce");
    ExpectContains(mlir, "stablehlo.exponential", "softmax: exp");
    ExpectContains(mlir, "stablehlo.divide", "softmax: divide");
    ExpectContains(mlir, "dimensions = array<i64: 1>", "softmax: axis");
  }
  {
    const std::string mlir = pxla::BuildGelu({4}, "f32", false);
    ExpectContains(mlir, "chlo.erf", "gelu: erf");
    const std::string approx = pxla::BuildGelu({4}, "f32", true);
    ExpectContains(approx, "stablehlo.tanh", "gelu: tanh approximation");
    ExpectNotContains(approx, "chlo.erf", "gelu: approximation skips erf");
  }

  {
    const std::string mlir = pxla::BuildLayerNorm({2, 3, 4}, 1, 1e-5, true, true, "f32");
    ExpectContains(mlir, "tensor<2x12xf32>", "layer_norm: flattened");
    ExpectContains(mlir, "rsqrt", "layer_norm: rstd");
    ExpectContains(mlir, "dims = [1]", "layer_norm: affine broadcast");
  }
  {
    const std::string mlir = pxla::BuildMatmulBatched(
        1, 14, 16, 16, {1, 14, 16}, {16, 16}, false, false, false, {1, 14, 16},
        "f32", "HIGHEST");
    ExpectContains(mlir, "contracting_dims = [2] x [0]", "matmul: 3D x 2D");
    const std::string batched = pxla::BuildMatmulBatched(
        6, 4, 8, 4, {2, 3, 4, 8}, {2, 3, 8, 4}, false, false, true, {2, 3, 4, 4},
        "f32", "HIGHEST");
    ExpectContains(batched, "batching_dims = [0] x [0]", "matmul: batched");
  }
  {
    const std::string mlir = pxla::BuildStridedGather({2, 3, 4}, {2, 4, 3}, {12, 1, 4}, "f32");
    ExpectContains(mlir, "stablehlo.gather", "view: gather");
    ExpectContains(mlir, "stablehlo.iota", "view: iota indices");
    ExpectContains(mlir, "index_vector_dim = 3", "view: index vector");
  }

  if (g_failures != 0) {
    std::printf("RESULT: FAIL (%d)\n", g_failures);
    return 1;
  }
  std::printf("RESULT: PASS\n");
  return 0;
}
