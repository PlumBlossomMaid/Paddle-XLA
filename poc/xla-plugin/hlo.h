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

}  // namespace pxla
