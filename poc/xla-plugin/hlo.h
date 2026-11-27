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

#include "pjrt_c_api.h"

namespace pxla {

// Element type name used in StableHLO, e.g. "f32".
inline const char* ElemName(PJRT_Buffer_Type type) {
  switch (type) {
    case PJRT_Buffer_Type_F32:
      return "f32";
    case PJRT_Buffer_Type_F64:
      return "f64";
    case PJRT_Buffer_Type_F16:
      return "f16";
    case PJRT_Buffer_Type_BF16:
      return "bf16";
    case PJRT_Buffer_Type_S32:
      return "i32";
    case PJRT_Buffer_Type_S64:
      return "i64";
    case PJRT_Buffer_Type_PRED:
      return "i1";
    default:
      return nullptr;
  }
}

inline std::string TensorType(const std::vector<int64_t>& dims,
                              const char* elem) {
  std::string text = "tensor<";
  for (int64_t dim : dims) {
    text += std::to_string(dim);
    text += "x";
  }
  text += elem;
  text += ">";
  return text;
}

// Elementwise binary op, both operands and the result sharing one shape.
inline std::string BuildBinary(const char* op,
                               const std::vector<int64_t>& dims,
                               const char* elem) {
  const std::string type = TensorType(dims, elem);
  std::string mlir = "module {\n  func.func @main(%arg0: " + type +
                     ", %arg1: " + type + ") -> " + type + " {\n";
  mlir += "    %0 = stablehlo.";
  mlir += op;
  mlir += " %arg0, %arg1 : ";
  mlir += type;
  mlir += "\n    return %0 : ";
  mlir += type;
  mlir += "\n  }\n}\n";
  return mlir;
}

// 2-D matmul with optional transpose flags, lowered to stablehlo.dot_general.
//
// `precision` is passed straight into the StableHLO attribute. TPU lowers f32
// dot products to bf16 by default, which costs ~3 decimal digits; HIGHEST
// keeps f32-level accuracy at a throughput cost. Measure both.
inline std::string BuildMatmul2D(int64_t m,
                                 int64_t k,
                                 int64_t n,
                                 bool transpose_x,
                                 bool transpose_y,
                                 const char* elem,
                                 const char* precision = "HIGHEST") {
  const std::vector<int64_t> x_dims =
      transpose_x ? std::vector<int64_t>{k, m} : std::vector<int64_t>{m, k};
  const std::vector<int64_t> y_dims =
      transpose_y ? std::vector<int64_t>{n, k} : std::vector<int64_t>{k, n};
  const std::vector<int64_t> lhs_dims = {m, k};
  const std::vector<int64_t> rhs_dims = {k, n};
  const std::vector<int64_t> out_dims = {m, n};

  const std::string x_type = TensorType(x_dims, elem);
  const std::string y_type = TensorType(y_dims, elem);
  const std::string lhs_type = TensorType(lhs_dims, elem);
  const std::string rhs_type = TensorType(rhs_dims, elem);
  const std::string out_type = TensorType(out_dims, elem);

  std::string mlir = "module {\n  func.func @main(%arg0: " + x_type +
                     ", %arg1: " + y_type + ") -> " + out_type + " {\n";
  std::string lhs = "%arg0";
  std::string rhs = "%arg1";
  int value_id = 0;

  if (transpose_x) {
    mlir += "    %" + std::to_string(value_id) +
            " = stablehlo.transpose %arg0, dims = [1, 0] : (" + x_type +
            ") -> " + lhs_type + "\n";
    lhs = "%" + std::to_string(value_id);
    ++value_id;
  }
  if (transpose_y) {
    mlir += "    %" + std::to_string(value_id) +
            " = stablehlo.transpose %arg1, dims = [1, 0] : (" + y_type +
            ") -> " + rhs_type + "\n";
    rhs = "%" + std::to_string(value_id);
    ++value_id;
  }

  mlir += "    %" + std::to_string(value_id) +
          " = stablehlo.dot_general " + lhs + ", " + rhs +
          ", contracting_dims = [1] x [0], precision = [" + precision + ", " +
          precision + "] : (" + lhs_type + ", " + rhs_type + ") -> " +
          out_type + "\n";
  mlir += "    return %" + std::to_string(value_id) + " : " + out_type +
          "\n  }\n}\n";
  return mlir;
}

inline std::vector<int64_t> DimsOf(const std::vector<int64_t>& dims) {
  return dims;
}

}  // namespace pxla
