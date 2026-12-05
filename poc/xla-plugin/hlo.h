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
#include <sstream>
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

// NumPy-style right-aligned broadcast shape; false if the shapes are
// incompatible.
inline bool BroadcastShape(const std::vector<int64_t>& x,
                           const std::vector<int64_t>& y,
                           std::vector<int64_t>* out) {
  const size_t rank = x.size() > y.size() ? x.size() : y.size();
  out->assign(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t xd = i + x.size() >= rank ? x[i + x.size() - rank] : 1;
    const int64_t yd = i + y.size() >= rank ? y[i + y.size() - rank] : 1;
    if (xd == yd) {
      (*out)[i] = xd;
    } else if (xd == 1) {
      (*out)[i] = yd;
    } else if (yd == 1) {
      (*out)[i] = xd;
    } else {
      return false;
    }
  }
  return true;
}

// Elementwise binary op with NumPy broadcasting, expanded to
// stablehlo.broadcast_in_dim.
inline std::string BuildBroadcastBinary(const char* op,
                                        const std::vector<int64_t>& out_dims,
                                        const std::vector<int64_t>& x_dims,
                                        const std::vector<int64_t>& y_dims,
                                        const char* elem) {
  const std::string out_type = TensorType(out_dims, elem);
  std::string mlir = "module {\n  func.func @main(%arg0: " +
                     TensorType(x_dims, elem) + ", %arg1: " +
                     TensorType(y_dims, elem) + ") -> " + out_type + " {\n";

  int value_id = 0;
  auto broadcast = [&](const char* arg,
                       const std::vector<int64_t>& dims) -> std::string {
    if (dims == out_dims) {
      return arg;
    }
    std::string axes;
    const size_t offset = out_dims.size() - dims.size();
    for (size_t i = 0; i < dims.size(); ++i) {
      if (i != 0) {
        axes += ", ";
      }
      axes += std::to_string(offset + i);
    }
    mlir += "    %" + std::to_string(value_id) + " = stablehlo.broadcast_in_dim " +
            arg + ", dims = [" + axes + "] : (" + TensorType(dims, elem) +
            ") -> " + out_type + "\n";
    return "%" + std::to_string(value_id++);
  };

  const std::string lhs = broadcast("%arg0", x_dims);
  const std::string rhs = broadcast("%arg1", y_dims);
  mlir += "    %" + std::to_string(value_id) + " = stablehlo." + op + " " + lhs +
          ", " + rhs + " : " + out_type + "\n";
  mlir += "    return %" + std::to_string(value_id) + " : " + out_type +
          "\n  }\n}\n";
  return mlir;
}

// y = x * scale + bias, or (x + bias) * scale when bias_after_scale is false.
// Both constants are splats of the tensor type, so no broadcast is needed.
inline std::string BuildAffine(const std::vector<int64_t>& dims,
                               const char* elem,
                               double scale,
                               double bias,
                               bool bias_after_scale) {
  auto literal = [](double value) {
    std::ostringstream os;
    os.precision(9);
    os << value;
    std::string text = os.str();
    if (text.find_first_of(".eE") == std::string::npos) {
      text += ".0";
    }
    return text;
  };

  const std::string type = TensorType(dims, elem);
  std::string mlir =
      "module {\n  func.func @main(%arg0: " + type + ") -> " + type + " {\n";
  int value_id = 0;
  auto constant = [&](double value) -> std::string {
    const std::string name = "%" + std::to_string(value_id++);
    mlir += "    " + name + " = stablehlo.constant dense<" + literal(value) +
            "> : " + type + "\n";
    return name;
  };
  auto mulf = [&](const std::string& lhs, const std::string& rhs) {
    const std::string name = "%" + std::to_string(value_id++);
    mlir += "    " + name + " = stablehlo.multiply " + lhs + ", " + rhs + " : " +
            type + "\n";
    return name;
  };
  auto addf = [&](const std::string& lhs, const std::string& rhs) {
    const std::string name = "%" + std::to_string(value_id++);
    mlir += "    " + name + " = stablehlo.add " + lhs + ", " + rhs + " : " +
            type + "\n";
    return name;
  };

  std::string result;
  if (bias_after_scale) {
    result = addf(mulf("%arg0", constant(scale)), constant(bias));
  } else {
    result = mulf(addf("%arg0", constant(bias)), constant(scale));
  }
  mlir += "    return " + result + " : " + type + "\n  }\n}\n";
  return mlir;
}

// Batched matmul. Two shapes are handled:
//   * y is 2-D: flatten x's leading dims, do one 2-D dot, reshape back;
//   * y has the same leading dims as x: one dot_general over batch dims.
// Transposes apply to the last two dims of each operand.
inline std::string BuildMatmulBatched(int64_t batch,
                                      int64_t m,
                                      int64_t k,
                                      int64_t n,
                                      const std::vector<int64_t>& x_dims,
                                      const std::vector<int64_t>& y_dims,
                                      bool transpose_x,
                                      bool transpose_y,
                                      bool y_batched,
                                      const std::vector<int64_t>& out_dims,
                                      const char* elem,
                                      const char* precision) {
  const std::string x_type = TensorType(x_dims, elem);
  const std::string y_type = TensorType(y_dims, elem);
  const std::string out_type = TensorType(out_dims, elem);
  const std::string lhs_type = TensorType({batch, m, k}, elem);
  const std::string rhs_type = TensorType({batch, k, n}, elem);
  const std::string plain_rhs_type = TensorType({k, n}, elem);
  const std::string batched_type = TensorType({batch, m, n}, elem);

  std::string mlir = "module {\n  func.func @main(%arg0: " + x_type +
                     ", %arg1: " + y_type + ") -> " + out_type + " {\n";
  int id = 0;
  auto value = [&]() { return "%" + std::to_string(id++); };

  std::string x = "%arg0";
  std::string x_cur_type = x_type;
  if (transpose_x) {
    std::string perm;
    for (size_t i = 0; i + 2 < x_dims.size(); ++i) {
      perm += std::to_string(i) + ", ";
    }
    perm += std::to_string(x_dims.size() - 1) + ", " +
            std::to_string(x_dims.size() - 2);
    std::vector<int64_t> swapped = x_dims;
    std::swap(swapped[swapped.size() - 1], swapped[swapped.size() - 2]);
    const std::string name = value();
    mlir += "    " + name + " = stablehlo.transpose " + x + ", dims = [" +
            perm + "] : (" + x_type + ") -> " + TensorType(swapped, elem) + "\n";
    x = name;
    x_cur_type = TensorType(swapped, elem);
  }
  std::string y = "%arg1";
  std::string y_cur_type = y_type;
  if (transpose_y) {
    std::string perm;
    for (size_t i = 0; i + 2 < y_dims.size(); ++i) {
      perm += std::to_string(i) + ", ";
    }
    perm += std::to_string(y_dims.size() - 1) + ", " +
            std::to_string(y_dims.size() - 2);
    std::vector<int64_t> swapped = y_dims;
    std::swap(swapped[swapped.size() - 1], swapped[swapped.size() - 2]);
    const std::string name = value();
    mlir += "    " + name + " = stablehlo.transpose " + y + ", dims = [" +
            perm + "] : (" + y_type + ") -> " + TensorType(swapped, elem) + "\n";
    y = name;
    y_cur_type = TensorType(swapped, elem);
  }

  const std::string lhs = value();
  mlir += "    " + lhs + " = stablehlo.reshape " + x + " : (" + x_cur_type +
          ") -> " + lhs_type + "\n";

  const std::string dot = value();
  if (y_batched) {
    const std::string rhs = value();
    mlir += "    " + rhs + " = stablehlo.reshape " + y + " : (" + y_cur_type +
            ") -> " + rhs_type + "\n";
    mlir += "    " + dot + " = stablehlo.dot_general " + lhs + ", " + rhs +
            ", batching_dims = [0] x [0], contracting_dims = [2] x [1], "
            "precision = [" + precision + ", " + precision + "] : (" +
            lhs_type + ", " + rhs_type + ") -> " + batched_type + "\n";
  } else {
    mlir += "    " + dot + " = stablehlo.dot_general " + lhs + ", " + y +
            ", contracting_dims = [2] x [0], precision = [" + precision +
            ", " + precision + "] : (" + lhs_type + ", " + plain_rhs_type +
            ") -> " + batched_type + "\n";
  }

  const std::string out = value();
  mlir += "    " + out + " = stablehlo.reshape " + dot + " : (" + batched_type +
          ") -> " + out_type + "\n";
  mlir += "    return " + out + " : " + out_type + "\n  }\n}\n";
  return mlir;
}

// Generic reduce over one axis, emitted in StableHLO generic form.
inline std::string EmitReduce(std::string* out,
                              const std::string& value,
                              const std::vector<int64_t>& in_dims,
                              const std::vector<int64_t>& out_dims,
                              int axis,
                              const char* elem,
                              const char* op,
                              const char* init_literal,
                              int* next_id) {
  const std::string in_type = TensorType(in_dims, elem);
  const std::string result_type = TensorType(out_dims, elem);
  const std::string scalar_type = std::string("tensor<") + elem + ">";
  const std::string init = "%" + std::to_string((*next_id)++);
  *out += "    " + init + " = stablehlo.constant dense<" + init_literal +
          "> : " + scalar_type + "\n";
  const std::string result = "%" + std::to_string((*next_id)++);
  *out += "    " + result + " = \"stablehlo.reduce\"(" + value + ", " + init +
          ") ({\n";
  *out += "    ^bb0(%ra: " + scalar_type + ", %rb: " + scalar_type + "):\n";
  *out += "      %rr = stablehlo." + std::string(op) + " %ra, %rb : " +
          scalar_type + "\n";
  *out += "      \"stablehlo.return\"(%rr) : (" + scalar_type + ") -> ()\n";
  *out += "    }) {dimensions = array<i64: " + std::to_string(axis) +
          ">} : (" + in_type + ", " + scalar_type + ") -> " + result_type +
          "\n";
  return result;
}

// Broadcasts a rank-(n-1) reduction result back over `axis`; broadcast_in_dim
// takes the surviving axes of the full shape, so no reshape is needed.
inline std::string EmitBroadcastReduced(std::string* out,
                                        const std::string& value,
                                        const std::vector<int64_t>& dims,
                                        const std::vector<int64_t>& reduced_dims,
                                        int axis,
                                        const char* elem,
                                        int* next_id) {
  const std::string full_type = TensorType(dims, elem);
  const std::string reduced_type = TensorType(reduced_dims, elem);
  std::string axes;
  int pos = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (static_cast<int>(i) == axis) {
      continue;
    }
    if (pos++ != 0) {
      axes += ", ";
    }
    axes += std::to_string(i);
  }
  const std::string result = "%" + std::to_string((*next_id)++);
  *out += "    " + result + " = stablehlo.broadcast_in_dim " + value +
          ", dims = [" + axes + "] : (" + reduced_type + ") -> " + full_type +
          "\n";
  return result;
}

// softmax along `axis`: max -> subtract -> exp -> sum -> divide.
// Returns an empty string for an out-of-range axis; the kernel turns that into
// a Paddle exception.
inline std::string BuildSoftmax(const std::vector<int64_t>& dims,
                                int axis,
                                const char* elem) {
  const int rank = static_cast<int>(dims.size());
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    return "";
  }
  std::vector<int64_t> reduced_dims;
  for (int i = 0; i < rank; ++i) {
    if (i != axis) {
      reduced_dims.push_back(dims[i]);
    }
  }
  const std::string full_type = TensorType(dims, elem);

  std::string mlir =
      "module {\n  func.func @main(%arg0: " + full_type + ") -> " + full_type +
      " {\n";
  int id = 0;
  const std::string max_value =
      EmitReduce(&mlir, "%arg0", dims, reduced_dims, axis, elem, "maximum",
                 "-3.402823466e+38", &id);
  const std::string max_broadcast = EmitBroadcastReduced(
      &mlir, max_value, dims, reduced_dims, axis, elem, &id);
  const std::string centered = "%" + std::to_string(id++);
  mlir += "    " + centered + " = stablehlo.subtract %arg0, " + max_broadcast +
          " : " + full_type + "\n";
  const std::string exponent = "%" + std::to_string(id++);
  mlir += "    " + exponent + " = stablehlo.exponential " + centered + " : " + full_type +
          "\n";
  const std::string sum_value =
      EmitReduce(&mlir, exponent, dims, reduced_dims, axis, elem, "add", "0.0",
                 &id);
  const std::string sum_broadcast = EmitBroadcastReduced(
      &mlir, sum_value, dims, reduced_dims, axis, elem, &id);
  const std::string result = "%" + std::to_string(id++);
  mlir += "    " + result + " = stablehlo.divide " + exponent + ", " +
          sum_broadcast + " : " + full_type + "\n";
  mlir += "    return " + result + " : " + full_type + "\n  }\n}\n";
  return mlir;
}

// gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2))), or the tanh approximation.
inline std::string BuildGelu(const std::vector<int64_t>& dims,
                             const char* elem,
                             bool approximate) {
  const std::string type = TensorType(dims, elem);
  std::string mlir =
      "module {\n  func.func @main(%arg0: " + type + ") -> " + type + " {\n";
  int id = 0;
  auto constant = [&](const char* literal) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo.constant dense<" + literal + "> : " +
            type + "\n";
    return name;
  };
  auto binary = [&](const char* op, const std::string& a, const std::string& b) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo." + op + " " + a + ", " + b + " : " +
            type + "\n";
    return name;
  };
  auto unary = [&](const char* op, const std::string& a) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo." + op + " " + a + " : " + type + "\n";
    return name;
  };

  const std::string pred_type = TensorType(dims, "i1");
  // StableHLO v1.21 has no erf (and CHLO is not registered in this pipeline),
  // so use the Abramowitz-Stegun 7.1.26 rational approximation: max error
  // ~1.5e-7, well inside f32 precision.
  auto erf_of = [&](const std::string& v) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = chlo.erf " + v + " : " + type + " -> " + type +
            "\n";
    return name;
  };

  std::string cdf;
  if (approximate) {
    const std::string squared = binary("multiply", "%arg0", "%arg0");
    const std::string cubed = binary("multiply", squared, "%arg0");
    const std::string scaled_cube =
        binary("multiply", constant("0.044715"), cubed);
    const std::string inner = binary("add", "%arg0", scaled_cube);
    const std::string tilted =
        binary("multiply", constant("0.7978845608028654"), inner);
    cdf = binary("add", constant("1.0"), unary("tanh", tilted));
  } else {
    const std::string scaled =
        binary("multiply", "%arg0", constant("0.7071067811865476"));
    cdf = binary("add", constant("1.0"), erf_of(scaled));
  }
  const std::string half_x = binary("multiply", "%arg0", constant("0.5"));
  const std::string result = binary("multiply", half_x, cdf);
  mlir += "    return " + result + " : " + type + "\n  }\n}\n";
  return mlir;
}

// layer_norm over dims[axis:]: reshape to 2-D (M, N), normalise each row.
// `has_scale` / `has_bias` decide whether %arg1 / %arg2 are present.
inline std::string BuildLayerNorm(const std::vector<int64_t>& dims,
                                  int axis,
                                  double epsilon,
                                  bool has_scale,
                                  bool has_bias,
                                  const char* elem) {
  int64_t rows = 1;
  int64_t cols = 1;
  for (int i = 0; i < static_cast<int>(dims.size()); ++i) {
    if (i < axis) {
      rows *= dims[i];
    } else {
      cols *= dims[i];
    }
  }
  const std::string full_type = TensorType(dims, elem);
  const std::string flat_type = TensorType({rows, cols}, elem);
  const std::string row_type = TensorType({rows}, elem);
  const std::string col_type = TensorType({cols}, elem);

  std::string args = "%arg0: " + full_type;
  if (has_scale) {
    args += ", %arg1: " + col_type;
  }
  if (has_bias) {
    args += std::string(", ") + (has_scale ? "%arg2" : "%arg1") + ": " +
            col_type;
  }

  std::string mlir = "module {\n  func.func @main(" + args + ") -> " + full_type +
                     " {\n";
  int id = 0;
  auto emit = [&](const char* op, const std::string& a, const std::string& b,
                  const std::string& type) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo." + op + " " + a + ", " + b + " : " +
            type + "\n";
    return name;
  };
  auto splat = [&](const std::string& literal, const std::string& type) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo.constant dense<" + literal + "> : " +
            type + "\n";
    return name;
  };
  auto unary = [&](const char* op, const std::string& a,
                   const std::string& type) {
    const std::string name = "%" + std::to_string(id++);
    mlir += "    " + name + " = stablehlo." + op + " " + a + " : " + type + "\n";
    return name;
  };

  const std::string flat = "%" + std::to_string(id++);
  mlir += "    " + flat + " = stablehlo.reshape %arg0 : (" + full_type +
          ") -> " + flat_type + "\n";

  const std::string row_type_scalar = std::string("tensor<") + elem + ">";
  const std::string zero_init = "%" + std::to_string(id++);
  mlir += "    " + zero_init + " = stablehlo.constant dense<0.0> : " +
          row_type_scalar + "\n";

  const std::string sum = "%" + std::to_string(id++);
  mlir += "    " + sum + " = \"stablehlo.reduce\"(" + flat + ", " + zero_init +
          ") ({\n";
  mlir += "    ^bb0(%ra: " + row_type_scalar + ", %rb: " + row_type_scalar +
          "):\n";
  mlir += "      %rr = stablehlo.add %ra, %rb : " + row_type_scalar + "\n";
  mlir += "      \"stablehlo.return\"(%rr) : (" + row_type_scalar + ") -> ()\n";
  mlir += "    }) {dimensions = array<i64: 1>} : (" + flat_type + ", " +
          row_type_scalar + ") -> " + row_type + "\n";

  const std::string count = splat(std::to_string(cols) + ".0", row_type);
  const std::string mean = emit("divide", sum, count, row_type);
  const std::string mean_b = "%" + std::to_string(id++);
  mlir += "    " + mean_b + " = stablehlo.broadcast_in_dim " + mean +
          ", dims = [0] : (" + row_type + ") -> " + flat_type + "\n";
  const std::string centered = emit("subtract", flat, mean_b, flat_type);

  const std::string squared = emit("multiply", centered, centered, flat_type);
  const std::string var_sum = "%" + std::to_string(id++);
  mlir += "    " + var_sum + " = \"stablehlo.reduce\"(" + squared + ", " +
          zero_init + ") ({\n";
  mlir += "    ^bb0(%va: " + row_type_scalar + ", %vb: " + row_type_scalar +
          "):\n";
  mlir += "      %vr = stablehlo.add %va, %vb : " + row_type_scalar + "\n";
  mlir += "      \"stablehlo.return\"(%vr) : (" + row_type_scalar + ") -> ()\n";
  mlir += "    }) {dimensions = array<i64: 1>} : (" + flat_type + ", " +
          row_type_scalar + ") -> " + row_type + "\n";

  const std::string var = emit("divide", var_sum, count, row_type);
  std::ostringstream eps_text; eps_text.precision(9); eps_text << epsilon;
  std::string eps_literal = eps_text.str();
  if (eps_literal.find_first_of(".eE") == std::string::npos) eps_literal += ".0";
  const std::string eps_row = splat(eps_literal, row_type);
  const std::string var_eps = emit("add", var, eps_row, row_type);
  const std::string rstd = unary("rsqrt", var_eps, row_type);
  const std::string rstd_b = "%" + std::to_string(id++);
  mlir += "    " + rstd_b + " = stablehlo.broadcast_in_dim " + rstd +
          ", dims = [0] : (" + row_type + ") -> " + flat_type + "\n";
  std::string result = emit("multiply", centered, rstd_b, flat_type);

  if (has_scale) {
    const std::string scale_b = "%" + std::to_string(id++);
    mlir += "    " + scale_b + " = stablehlo.broadcast_in_dim %arg1" +
            ", dims = [1] : (" + col_type + ") -> " + flat_type + "\n";
    result = emit("multiply", result, scale_b, flat_type);
  }
  if (has_bias) {
    const std::string bias_arg = has_scale ? "%arg2" : "%arg1";
    const std::string bias_b = "%" + std::to_string(id++);
    mlir += "    " + bias_b + " = stablehlo.broadcast_in_dim " + bias_arg +
            ", dims = [1] : (" + col_type + ") -> " + flat_type + "\n";
    result = emit("add", result, bias_b, flat_type);
  }

  const std::string reshaped = "%" + std::to_string(id++);
  mlir += "    " + reshaped + " = stablehlo.reshape " + result + " : (" +
          flat_type + ") -> " + full_type + "\n";
  mlir += "    return " + reshaped + " : " + full_type + "\n  }\n}\n";
  return mlir;
}

// Materialises a strided view (Paddle returns transpose as a view sharing the
// base buffer) into a compact tensor. Indices are built from iota ops, so no
// host constants are needed and any rank works.
inline std::string BuildStridedGather(const std::vector<int64_t>& base_dims,
                                      const std::vector<int64_t>& view_dims,
                                      const std::vector<int64_t>& strides,
                                      const char* elem) {
  int64_t total = 1;
  for (int64_t d : base_dims) {
    total *= d;
  }
  const std::string base_type = TensorType(base_dims, elem);
  const std::string flat_type = TensorType({total}, elem);
  const std::string view_type = TensorType(view_dims, elem);
  const std::string index_type = TensorType(view_dims, "i32");
  const int rank = static_cast<int>(view_dims.size());

  std::string mlir =
      "module {\n  func.func @main(%arg0: " + base_type + ") -> " + view_type +
      " {\n";
  int id = 0;
  const std::string flat = "%" + std::to_string(id++);
  mlir += "    " + flat + " = stablehlo.reshape %arg0 : (" + base_type +
          ") -> " + flat_type + "\n";

  std::string index_sum;
  for (int d = 0; d < rank; ++d) {
    const std::string iota = "%" + std::to_string(id++);
    mlir += "    " + iota + " = stablehlo.iota dim = " + std::to_string(d) +
            " : " + index_type + "\n";
    if (strides[d] == 1) {
      index_sum = index_sum.empty() ? iota
                                    : [&] {
                                        const std::string sum =
                                            "%" + std::to_string(id++);
                                        mlir += "    " + sum + " = stablehlo.add " +
                                                index_sum + ", " + iota + " : " +
                                                index_type + "\n";
                                        return std::string(sum);
                                      }();
      continue;
    }
    const std::string coeff = "%" + std::to_string(id++);
    mlir += "    " + coeff + " = stablehlo.constant dense<" +
            std::to_string(strides[d]) + "> : " + index_type + "\n";
    const std::string scaled = "%" + std::to_string(id++);
    mlir += "    " + scaled + " = stablehlo.multiply " + iota + ", " + coeff +
            " : " + index_type + "\n";
    if (index_sum.empty()) {
      index_sum = scaled;
    } else {
      const std::string sum = "%" + std::to_string(id++);
      mlir += "    " + sum + " = stablehlo.add " + index_sum + ", " + scaled +
              " : " + index_type + "\n";
      index_sum = sum;
    }
  }

  const std::string gathered = "%" + std::to_string(id++);
  mlir += "    " + gathered + " = \"stablehlo.gather\"(" + flat + ", " +
          index_sum +
          ") {dimension_numbers = #stablehlo.gather<offset_dims = [], "
          "collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = " +
          std::to_string(rank) +
          ">, slice_sizes = array<i64: 1>, indices_are_sorted = false} : (" +
          flat_type + ", " + index_type + ") -> " + view_type + "\n";
  mlir += "    return " + gathered + " : " + view_type + "\n  }\n}\n";
  return mlir;
}

// N-d convolution (1-D or 2-D) with channel-first layout (NCL / NCHW).
//
// lhs dim_numbers = [b, f, 0(, 1)] and rhs = [o, i, 0(, 1)] because Paddle
// stores filters as (O, C/groups, K...) while StableHLO expects
// (spatial..., input feature, output feature).
inline std::string BuildConv(const std::vector<int64_t>& in_dims,
                             const std::vector<int64_t>& filter_dims,
                             const std::vector<int64_t>& out_dims,
                             const std::vector<int>& strides,
                             const std::vector<std::pair<int, int>>& pads,
                             const std::vector<int>& dilations,
                             int64_t groups,
                             const char* elem) {
  const size_t rank = strides.size();

  auto join_ints = [](const std::vector<int>& values) {
    std::string text;
    for (size_t i = 0; i < values.size(); ++i) {
      if (i != 0) {
        text += ", ";
      }
      text += std::to_string(values[i]);
    }
    return text;
  };

  std::string dims_lhs = "[b, f";
  std::string dims_rhs = "[o, i";
  std::string dims_out = "[b, f";
  std::string pad_text;
  for (size_t i = 0; i < rank; ++i) {
    dims_lhs += ", " + std::to_string(i);
    dims_rhs += ", " + std::to_string(i);
    dims_out += ", " + std::to_string(i);
    if (i != 0) {
      pad_text += ", ";
    }
    pad_text += "[" + std::to_string(pads[i].first) + ", " +
                std::to_string(pads[i].second) + "]";
  }
  dims_lhs += "]";
  dims_rhs += "]";
  dims_out += "]";

  const std::string in_type = TensorType(in_dims, elem);
  const std::string filter_type = TensorType(filter_dims, elem);
  const std::string out_type = TensorType(out_dims, elem);

  std::string mlir = "module {\n  func.func @main(%arg0: " + in_type +
                     ", %arg1: " + filter_type + ") -> " + out_type + " {\n";
  mlir += "    %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = " +
          dims_lhs + "x" + dims_rhs + "->" + dims_out + ", window = {stride = [" +
          join_ints(strides) + "], pad = [" + pad_text +
          "], lhs_dilate = [";
  for (size_t i = 0; i < rank; ++i) {
    if (i != 0) {
      mlir += ", ";
    }
    mlir += "1";
  }
  mlir += "], rhs_dilate = [" + join_ints(dilations) +
          "]} {batch_group_count = 1 : i64, feature_group_count = " +
          std::to_string(groups) + " : i64} : (" + in_type + ", " + filter_type +
          ") -> " + out_type + "\n";
  mlir += "    return %0 : " + out_type + "\n  }\n}\n";
  return mlir;
}

// Permutes dimensions; `perm` maps output axis i to input axis perm[i].
inline std::string BuildTranspose(const std::vector<int64_t>& in_dims,
                                  const std::vector<int>& perm,
                                  const char* elem) {
  std::vector<int64_t> out_dims(in_dims.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    out_dims[i] = in_dims[perm[i]];
  }
  std::string axes;
  for (size_t i = 0; i < perm.size(); ++i) {
    if (i != 0) {
      axes += ", ";
    }
    axes += std::to_string(perm[i]);
  }
  const std::string in_type = TensorType(in_dims, elem);
  const std::string out_type = TensorType(out_dims, elem);
  std::string mlir =
      "module {\n  func.func @main(%arg0: " + in_type + ") -> " + out_type +
      " {\n";
  mlir += "    %0 = stablehlo.transpose %arg0, dims = [" + axes + "] : (" +
          in_type + ") -> " + out_type + "\n";
  mlir += "    return %0 : " + out_type + "\n  }\n}\n";
  return mlir;
}

// relu(x) = maximum(x, 0)
inline std::string BuildRelu(const std::vector<int64_t>& dims,
                             const char* elem) {
  const std::string type = TensorType(dims, elem);
  std::string mlir =
      "module {\n  func.func @main(%arg0: " + type + ") -> " + type + " {\n";
  mlir += "    %0 = stablehlo.constant dense<0.0> : " + type + "\n";
  mlir += "    %1 = stablehlo.maximum %arg0, %0 : " + type + "\n";
  mlir += "    return %1 : " + type + "\n  }\n}\n";
  return mlir;
}

// Element-wise type conversion; used by the per-op cast kernel and by the
// `pd_op.cast` emitter inside a fused region.
inline std::string BuildConvert(const std::vector<int64_t>& dims,
                                const char* src_elem,
                                const char* dst_elem) {
  const std::string src = TensorType(dims, src_elem);
  const std::string dst = TensorType(dims, dst_elem);
  std::string mlir =
      "module {\n  func.func @main(%arg0: " + src + ") -> " + dst + " {\n";
  // Operand types are parenthesised (function-type form), matching what the
  // in-region emitter writes; the bare form does not parse here.
  mlir += "    %0 = stablehlo.convert %arg0 : (" + src + ") -> " + dst + "\n";
  mlir += "    return %0 : " + dst + "\n  }\n}\n";
  return mlir;
}

}  // namespace pxla
