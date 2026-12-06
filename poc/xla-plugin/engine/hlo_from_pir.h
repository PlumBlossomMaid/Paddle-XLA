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
// Translates a fused PIR block (the body of a builtin.group) into one
// StableHLO module. Emission happens at translate time, where shapes and
// attributes are already static, so graph_engine_build only has to compile the
// text and graph_engine_execute only has to move buffers.
//
// Emission is all-or-nothing: an unsupported op makes the caller keep the
// ops unfused (per-op kernels still handle them). That is the L2 fallback,
// and it is why the extract pass runs this translation as a dry check before
// a builtin.group is created at all.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hlo.h"
#include "paddle/fluid/pir/dialect/operator/utils/utils.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"
#include "precision.h"

namespace tpu_engine {

inline const char* ElemOf(phi::DataType dtype) {
  switch (dtype) {
    case phi::DataType::FLOAT32:
      return "f32";
    case phi::DataType::FLOAT64:
      return "f64";
    case phi::DataType::FLOAT16:
      return "f16";
    case phi::DataType::BFLOAT16:
      return "bf16";
    case phi::DataType::INT32:
      return "i32";
    case phi::DataType::INT64:
      return "i64";
    default:
      return nullptr;
  }
}

inline std::vector<int64_t> DimsOf(const pir::DenseTensorType& type) {
  std::vector<int64_t> dims;
  dims.reserve(type.dims().size());
  for (int i = 0; i < type.dims().size(); ++i) {
    dims.push_back(type.dims()[i]);
  }
  return dims;
}

inline bool ValueInfo(pir::Value value,
                      std::vector<int64_t>* dims,
                      std::string* elem) {
  if (!value || !value.type()) {
    return false;
  }
  auto dense = value.type().dyn_cast<pir::DenseTensorType>();
  if (!dense) {
    return false;
  }
  *dims = DimsOf(dense);
  const char* name = ElemOf(paddle::dialect::TransToPhiDataType(dense.dtype()));
  if (name == nullptr) {
    return false;
  }
  *elem = name;
  // Dynamic shapes cannot be compiled once; leave them to per-op kernels.
  for (int64_t dim : *dims) {
    if (dim < 0) {
      return false;
    }
  }
  return true;
}

class Emitter {
 public:
  explicit Emitter(std::string elem) : elem_(std::move(elem)) {}

  std::string New() { return "%" + std::to_string(next_++); }

  const std::string& elem() const { return elem_; }

  // Most values are in the group's element type; a cast may introduce a value
  // in another type, which only another cast can consume.
  std::string ElemAt(pir::Value value) const {
    auto it = elems.find(value);
    return it == elems.end() ? elem_ : it->second;
  }

  std::string body;
  std::unordered_map<pir::Value, std::string> names;
  std::unordered_map<pir::Value, std::string> elems;

 private:
  std::string elem_;
  int next_ = 0;
};

inline std::string BroadcastTo(Emitter* e,
                               const std::string& name,
                               const std::vector<int64_t>& in_dims,
                               const std::vector<int64_t>& out_dims) {
  if (in_dims == out_dims) {
    return name;
  }
  std::string axes;
  const size_t offset = out_dims.size() - in_dims.size();
  for (size_t i = 0; i < in_dims.size(); ++i) {
    if (i != 0) {
      axes += ", ";
    }
    axes += std::to_string(offset + i);
  }
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.broadcast_in_dim " + name +
             ", dims = [" + axes + "] : (" +
             pxla::TensorType(in_dims, e->elem().c_str()) + ") -> " +
             pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  return out;
}

inline std::string EmitBinary(Emitter* e,
                              const char* op,
                              const std::string& lhs,
                              const std::vector<int64_t>& lhs_dims,
                              const std::string& rhs,
                              const std::vector<int64_t>& rhs_dims,
                              const std::vector<int64_t>& out_dims) {
  const std::string a = BroadcastTo(e, lhs, lhs_dims, out_dims);
  const std::string b = BroadcastTo(e, rhs, rhs_dims, out_dims);
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo." + op + " " + a + ", " + b + " : " +
             pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  return out;
}

inline bool AttrBool(pir::Operation* op, const char* name, bool* out) {
  if (!op->HasAttribute(name)) {
    *out = false;
    return true;
  }
  auto attr = op->attribute(name);
  if (auto boolean = attr.dyn_cast<pir::BoolAttribute>()) {
    *out = boolean.data();
    return true;
  }
  return false;
}

inline bool AttrInt(pir::Operation* op, const char* name, int64_t def,
                    int64_t* out) {
  if (!op->HasAttribute(name)) {
    *out = def;
    return true;
  }
  auto attr = op->attribute(name);
  if (auto value = attr.dyn_cast<pir::Int32Attribute>()) {
    *out = value.data();
    return true;
  }
  if (auto value = attr.dyn_cast<pir::Int64Attribute>()) {
    *out = value.data();
    return true;
  }
  return false;
}

// Broadcasts a value whose dims are the trailing dims of `out_dims`.
inline std::string BroadcastSubset(Emitter* e,
                                   const std::string& name,
                                   const std::vector<int64_t>& in_dims,
                                   const std::vector<int64_t>& out_dims) {
  if (in_dims == out_dims) {
    return name;
  }
  const size_t offset = out_dims.size() - in_dims.size();
  std::string axes;
  for (size_t i = 0; i < in_dims.size(); ++i) {
    if (i != 0) {
      axes += ", ";
    }
    axes += std::to_string(offset + i);
  }
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.broadcast_in_dim " + name +
             ", dims = [" + axes + "] : (" +
             pxla::TensorType(in_dims, e->elem().c_str()) + ") -> " +
             pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  return out;
}

// Broadcasts a reduction result back over `axis` (the dropped dimension).
inline std::string BroadcastReduced(Emitter* e,
                                    const std::string& name,
                                    const std::vector<int64_t>& in_dims,
                                    const std::vector<int64_t>& out_dims,
                                    int axis) {
  std::string axes;
  int pos = 0;
  for (int i = 0; i < static_cast<int>(out_dims.size()); ++i) {
    if (i == axis) {
      continue;
    }
    if (pos++ != 0) {
      axes += ", ";
    }
    axes += std::to_string(i);
  }
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.broadcast_in_dim " + name +
             ", dims = [" + axes + "] : (" +
             pxla::TensorType(in_dims, e->elem().c_str()) + ") -> " +
             pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  return out;
}

inline std::string EmitUnary(Emitter* e,
                             const char* op,
                             const std::string& value,
                             const std::vector<int64_t>& dims) {
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo." + op + " " + value + " : " +
             pxla::TensorType(dims, e->elem().c_str()) + "\n";
  return out;
}

// Generic reduce over one axis; `init` is the identity literal for `op`.
inline std::string EmitReduceAxis(Emitter* e,
                                  const char* op,
                                  const char* init_literal,
                                  const std::string& value,
                                  const std::vector<int64_t>& dims,
                                  int axis,
                                  std::vector<int64_t>* reduced_dims) {
  reduced_dims->clear();
  for (int i = 0; i < static_cast<int>(dims.size()); ++i) {
    if (i != axis) {
      reduced_dims->push_back(dims[i]);
    }
  }
  const std::string in_type =
      pxla::TensorType(dims, e->elem().c_str());
  const std::string out_type =
      pxla::TensorType(*reduced_dims, e->elem().c_str());
  const std::string scalar = "tensor<" + e->elem() + ">";
  const std::string init = e->New();
  e->body += "    " + init + " = stablehlo.constant dense<" + init_literal +
             "> : " + scalar + "\n";
  const std::string out = e->New();
  e->body += "    " + out + " = \"stablehlo.reduce\"(" + value + ", " + init +
             ") ({\n";
  e->body += "    ^bb0(%ra: " + scalar + ", %rb: " + scalar + "):\n";
  e->body += "      %rr = stablehlo." + std::string(op) + " %ra, %rb : " +
             scalar + "\n";
  e->body += "      \"stablehlo.return\"(%rr) : (" + scalar + ") -> ()\n";
  e->body += "    }) {dimensions = array<i64: " + std::to_string(axis) +
             ">} : (" + in_type + ", " + scalar + ") -> " + out_type + "\n";
  return out;
}


inline bool AttrFloat(pir::Operation* op, const char* name, double def,
                      double* out) {
  if (!op->HasAttribute(name)) {
    *out = def;
    return true;
  }
  auto attr = op->attribute(name);
  if (auto value = attr.dyn_cast<pir::FloatAttribute>()) {
    *out = value.data();
    return true;
  }
  if (auto value = attr.dyn_cast<pir::DoubleAttribute>()) {
    *out = value.data();
    return true;
  }
  return false;
}

inline bool AttrIntArray(pir::Operation* op, const char* name,
                         std::vector<int64_t>* out) {
  if (!op->HasAttribute(name)) {
    return false;
  }
  auto array = op->attribute(name).dyn_cast<pir::ArrayAttribute>();
  if (!array) {
    return false;
  }
  out->clear();
  for (pir::Attribute item : array.AsVector()) {
    if (auto i32 = item.dyn_cast<pir::Int32Attribute>()) {
      out->push_back(i32.data());
    } else if (auto i64 = item.dyn_cast<pir::Int64Attribute>()) {
      out->push_back(i64.data());
    } else {
      return false;
    }
  }
  return true;
}

inline int64_t Product(const std::vector<int64_t>& dims);

// Reads a compile-time scalar from a `pd_op.full` producer.
inline bool ConstantScalarValue(pir::Value value, double* out) {
  if (!value || !value.defining_op()) {
    return false;
  }
  pir::Operation* producer = value.defining_op();
  if (producer->name() != "pd_op.full" || !producer->HasAttribute("value")) {
    return false;
  }
  auto attr = producer->attribute("value");
  if (auto f = attr.dyn_cast<pir::FloatAttribute>()) {
    *out = f.data();
    return true;
  }
  if (auto d = attr.dyn_cast<pir::DoubleAttribute>()) {
    *out = d.data();
    return true;
  }
  if (auto i = attr.dyn_cast<pir::Int32Attribute>()) {
    *out = static_cast<double>(i.data());
    return true;
  }
  if (auto i = attr.dyn_cast<pir::Int64Attribute>()) {
    *out = static_cast<double>(i.data());
    return true;
  }
  return false;
}

// Reads a compile-time integer vector. Whether the producer is
// `pd_op.full_int_array` (slice's starts/ends, reshape's shape) or a
// `pd_op.full` scalar, the value is known at translate time.
inline bool ConstantIntVector(pir::Value value, std::vector<int64_t>* out) {
  if (!value || !value.defining_op()) {
    return false;
  }
  pir::Operation* producer = value.defining_op();
  if (producer->name() == "pd_op.full_int_array" &&
      producer->HasAttribute("value")) {
    auto array = producer->attribute("value").dyn_cast<pir::ArrayAttribute>();
    if (!array) {
      return false;
    }
    out->clear();
    for (pir::Attribute item : array.AsVector()) {
      if (auto i32 = item.dyn_cast<pir::Int32Attribute>()) {
        out->push_back(i32.data());
      } else if (auto i64 = item.dyn_cast<pir::Int64Attribute>()) {
        out->push_back(i64.data());
      } else {
        return false;
      }
    }
    return true;
  }
  double scalar = 0.0;
  if (!ConstantScalarValue(value, &scalar)) {
    return false;
  }
  out->assign(1, static_cast<int64_t>(scalar));
  return true;
}

// Integer tensors produced by pd_op.full / pd_op.full_int_array are
// compile-time metadata (concat's axis, slice's starts/ends): folding them
// keeps them out of the program args, which are data buffers.
inline bool IsIntConstantTensor(pir::Value value) {
  if (!value || !value.type()) {
    return false;
  }
  std::vector<int64_t> dims;
  std::string elem;
  if (!ValueInfo(value, &dims, &elem)) {
    return false;
  }
  if (elem != "i32" && elem != "i64") {
    return false;
  }
  std::vector<int64_t> ignored;
  return ConstantIntVector(value, &ignored);
}

// Inputs of a fused region: values defined outside the grouped ops, in the
// order the body first uses them. Compile-time integer constants stay out of
// the program args, and a packed operand list (concat's inputs) is unpacked,
// because builtin.group only accepts a flat vector of dense tensors.
//
// Shared by the pre-grouping check and the replacement pass, so the dry run
// sees exactly the argument list the real emission will see.
inline void CollectGroupInputs(const std::vector<pir::Operation*>& ops,
                               std::vector<pir::Value>* inputs) {
  const std::unordered_set<pir::Operation*> op_set(ops.begin(), ops.end());
  std::unordered_set<pir::Value> visited;
  inputs->clear();
  for (pir::Operation* inner : ops) {
    for (auto& value : inner->operands_source()) {
      if (!value || !value.type()) continue;
      if (op_set.count(value.defining_op())) continue;
      if (visited.count(value)) continue;
      // Compile-time integer tensors (concat axis, slice starts/ends) stay
      // out of the program args; the emitter reads them from the producer.
      if (IsIntConstantTensor(value)) continue;
      visited.insert(value);
      if (value.type().isa<pir::VectorType>()) {
        pir::Operation* pack = value.defining_op();
        if (pack != nullptr) {
          for (pir::Value element : pack->operands_source()) {
            if (!element || visited.count(element)) continue;
            visited.insert(element);
            inputs->push_back(element);
          }
          continue;
        }
      }
      inputs->push_back(value);
    }
  }
}

inline int64_t Product(const std::vector<int64_t>& dims) {
  int64_t total = 1;
  for (int64_t dim : dims) {
    total *= dim;
  }
  return total;
}

// layer_norm returns three tensors (out, mean, variance). The per-op kernel
// only fills `out`, but a fused region must name every yielded value, so the
// reductions are emitted and the mean/variance results are shaped explicitly.
inline bool EmitLayerNorm(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  std::vector<int64_t> out_dims;
  std::string out_elem;
  if (!ValueInfo(op->result(0), &out_dims, &out_elem) || out_elem != e->elem()) {
    *error = name + ": unsupported result type";
    return false;
  }
  int64_t axis = 1;
  if (!AttrInt(op, "begin_norm_axis", 1, &axis)) {
    *error = name + ": begin_norm_axis is not an integer";
    return false;
  }
  double epsilon = 1e-5;
  if (!AttrFloat(op, "epsilon", 1e-5, &epsilon)) {
    *error = name + ": epsilon is not a float";
    return false;
  }

  auto lookup = [&](size_t index, std::string* ssa,
                    std::vector<int64_t>* dims) -> bool {
    if (op->num_operands() <= index) {
      return false;
    }
    pir::Value value = op->operand_source(index);
    auto it = e->names.find(value);
    if (it == e->names.end()) {
      return false;
    }
    std::string elem;
    if (!ValueInfo(value, dims, &elem) || elem != e->elem()) {
      return false;
    }
    *ssa = it->second;
    return true;
  };

  std::string x;
  std::vector<int64_t> dims;
  if (!lookup(0, &x, &dims)) {
    *error = name + ": operand is not an emitted value";
    return false;
  }
  const int rank = static_cast<int>(dims.size());
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank || rank == 0) {
    *error = name + ": invalid begin_norm_axis";
    return false;
  }
  int64_t rows = 1;
  int64_t cols = 1;
  for (int i = 0; i < rank; ++i) {
    if (i < axis) {
      rows *= dims[i];
    } else {
      cols *= dims[i];
    }
  }

  const std::vector<int64_t> flat_dims = {rows, cols};
  const std::vector<int64_t> row_dims = {rows};
  const std::string flat_type =
      pxla::TensorType(flat_dims, e->elem().c_str());
  const std::string row_type = pxla::TensorType(row_dims, e->elem().c_str());
  const std::string scalar_type = "tensor<" + e->elem() + ">";

  auto reshape = [&](const std::string& value,
                     const std::vector<int64_t>& from,
                     const std::vector<int64_t>& to) {
    if (from == to) {
      return value;
    }
    const std::string out = e->New();
    e->body += "    " + out + " = stablehlo.reshape " + value + " : (" +
               pxla::TensorType(from, e->elem().c_str()) + ") -> " +
               pxla::TensorType(to, e->elem().c_str()) + "\n";
    return out;
  };
  auto constant = [&](const std::string& literal, const std::string& type) {
    const std::string out = e->New();
    e->body += "    " + out + " = stablehlo.constant dense<" + literal +
               "> : " + type + "\n";
    return out;
  };
  auto broadcast_row = [&](const std::string& value) {
    const std::string out = e->New();
    e->body += "    " + out + " = stablehlo.broadcast_in_dim " + value +
               ", dims = [0] : (" + row_type + ") -> " + flat_type + "\n";
    return out;
  };

  const std::string flat = reshape(x, dims, flat_dims);

  std::ostringstream cols_text;
  cols_text.precision(9);
  cols_text << static_cast<double>(cols) << ".0";
  std::vector<int64_t> reduced;
  const std::string sum = EmitReduceAxis(
      e, "add", "0.0", flat, flat_dims, 1, &reduced);
  const std::string count = constant(cols_text.str(), row_type);
  const std::string mean = EmitBinary(
      e, "divide", sum, row_dims, count, row_dims, row_dims);
  const std::string mean_broadcast = broadcast_row(mean);
  const std::string centered =
      EmitBinary(e, "subtract", flat, flat_dims, mean_broadcast, flat_dims,
                 flat_dims);
  const std::string squared =
      EmitBinary(e, "multiply", centered, flat_dims, centered, flat_dims,
                 flat_dims);
  const std::string var_sum =
      EmitReduceAxis(e, "add", "0.0", squared, flat_dims, 1, &reduced);
  const std::string variance = EmitBinary(
      e, "divide", var_sum, row_dims, count, row_dims, row_dims);

  std::ostringstream eps_text;
  eps_text.precision(9);
  eps_text << epsilon;
  std::string eps_literal = eps_text.str();
  if (eps_literal.find_first_of(".eE") == std::string::npos) {
    eps_literal += ".0";
  }
  const std::string eps_row = constant(eps_literal, row_type);
  const std::string var_eps = EmitBinary(
      e, "add", variance, row_dims, eps_row, row_dims, row_dims);
  const std::string rstd = EmitUnary(e, "rsqrt", var_eps, row_dims);
  const std::string rstd_broadcast = broadcast_row(rstd);
  std::string norm = EmitBinary(e, "multiply", centered, flat_dims,
                                rstd_broadcast, flat_dims, flat_dims);

  // Optional scale / bias: 1-D over the normalised dims, sometimes written as
  // a multi-dim tensor with the same element count.
  for (size_t index = 1; index <= 2; ++index) {
    if (op->num_operands() <= index) {
      break;
    }
    pir::Value value = op->operand_source(index);
    if (!value || !value.type() || value.type().isa<pir::UndefinedType>()) {
      continue;
    }
    std::string ssa;
    std::vector<int64_t> arg_dims;
    if (!lookup(index, &ssa, &arg_dims)) {
      *error = name + ": scale/bias is not an emitted value";
      return false;
    }
    const int64_t elements = Product(arg_dims);
    if (elements != cols && elements != 1) {
      *error = name + ": scale/bias size does not match the normalised dims";
      return false;
    }
    std::string aligned = ssa;
    std::vector<int64_t> aligned_dims = arg_dims;
    if (elements == cols && arg_dims != std::vector<int64_t>{cols}) {
      aligned = reshape(ssa, arg_dims, {cols});
      aligned_dims = {cols};
    }
    std::string broadcast;
    if (elements == 1) {
      broadcast = e->New();
      e->body += "    " + broadcast + " = stablehlo.broadcast_in_dim " +
                 aligned + ", dims = [] : (" +
                 pxla::TensorType(aligned_dims, e->elem().c_str()) + ") -> " +
                 flat_type + "\n";
    } else {
      broadcast = e->New();
      e->body += "    " + broadcast + " = stablehlo.broadcast_in_dim " +
                 aligned + ", dims = [1] : (" +
                 pxla::TensorType(aligned_dims, e->elem().c_str()) + ") -> " +
                 flat_type + "\n";
    }
    norm = EmitBinary(e, index == 1 ? "multiply" : "add", norm, flat_dims,
                      broadcast, flat_dims, flat_dims);
  }

  e->names[op->result(0)] = reshape(norm, flat_dims, out_dims);
  if (op->num_results() > 1) {
    std::vector<int64_t> mean_dims;
    std::string elem;
    if (!ValueInfo(op->result(1), &mean_dims, &elem) ||
        Product(mean_dims) != rows) {
      *error = name + ": cannot shape the mean result";
      return false;
    }
    e->names[op->result(1)] = reshape(mean, row_dims, mean_dims);
  }
  if (op->num_results() > 2) {
    std::vector<int64_t> variance_dims;
    std::string elem;
    if (!ValueInfo(op->result(2), &variance_dims, &elem) ||
        Product(variance_dims) != rows) {
      *error = name + ": cannot shape the variance result";
      return false;
    }
    e->names[op->result(2)] = reshape(variance, row_dims, variance_dims);
  }
  return true;
}


// pd_op.split is one op with N results: each result is a slice of the input
// along `axis`, so the offsets come from the result shapes themselves.
inline bool EmitSplit(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  std::string x;
  std::vector<int64_t> dims;
  std::string elem;
  pir::Value input = op->operand_source(0);
  auto it = e->names.find(input);
  if (it == e->names.end() || !ValueInfo(input, &dims, &elem) ||
      elem != e->elem()) {
    *error = name + ": operand is not an emitted value";
    return false;
  }
  x = it->second;
  int64_t axis = 0;
  if (!AttrInt(op, "axis", 0, &axis)) {
    *error = name + ": axis is not an integer";
    return false;
  }
  const int rank = static_cast<int>(dims.size());
  if (axis < 0) {
    axis += rank;
  }
  if (rank == 0 || axis < 0 || axis >= rank) {
    *error = name + ": invalid axis";
    return false;
  }
  int64_t offset = 0;
  for (size_t i = 0; i < op->num_results(); ++i) {
    std::vector<int64_t> out_dims;
    std::string out_elem;
    if (!ValueInfo(op->result(i), &out_dims, &out_elem) ||
        out_elem != e->elem() || out_dims.size() != dims.size()) {
      *error = name + ": unsupported result type";
      return false;
    }
    for (int d = 0; d < rank; ++d) {
      if (d != axis && out_dims[d] != dims[d]) {
        *error = name + ": result shape mismatch on a kept axis";
        return false;
      }
    }
    std::string ranges;
    for (int d = 0; d < rank; ++d) {
      if (d != 0) {
        ranges += ", ";
      }
      const int64_t begin = d == axis ? offset : 0;
      const int64_t end = d == axis ? offset + out_dims[d] : dims[d];
      ranges += std::to_string(begin) + ":" + std::to_string(end) + ":1";
    }
    const std::string out = e->New();
    e->body += "    " + out + " = stablehlo.slice " + x + " [" + ranges +
               "] : (" + pxla::TensorType(dims, e->elem().c_str()) +
               ") -> " + pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    e->names[op->result(i)] = out;
    offset += out_dims[axis];
  }
  if (offset != dims[axis]) {
    *error = name + ": results do not add up to the input extent";
    return false;
  }
  return true;
}

// Defined with the conv emitter below; pooling needs them earlier.
inline bool AttrString(pir::Operation* op, const char* name, std::string* out);
inline const std::string& NameOf(Emitter* e, pir::Value value);

// Broadcasts a value to `out_dims` keeping its own element type; needed
// because compare produces i1 while the region works in its float type.
inline std::string BroadcastTyped(Emitter* e,
                                  const std::string& name,
                                  const std::vector<int64_t>& in_dims,
                                  const std::vector<int64_t>& out_dims,
                                  const char* elem) {
  if (in_dims == out_dims) {
    return name;
  }
  std::string axes;
  const size_t offset = out_dims.size() - in_dims.size();
  for (size_t i = 0; i < in_dims.size(); ++i) {
    if (i != 0) {
      axes += ", ";
    }
    axes += std::to_string(offset + i);
  }
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.broadcast_in_dim " + name +
             ", dims = [" + axes + "] : (" + pxla::TensorType(in_dims, elem) +
             ") -> " + pxla::TensorType(out_dims, elem) + "\n";
  return out;
}

// pd_op.greater_than / less_than / equal produce an i1 tensor that only
// pd_op.where consumes, so the value lives in the region without ever being a
// boundary tensor (ValueInfo would reject i1 as an element type).
inline bool EmitCompare(Emitter* e,
                        pir::Operation* op,
                        std::string* error,
                        const char* direction) {
  const std::string name = op->name();
  auto dense = op->result(0).type().dyn_cast<pir::DenseTensorType>();
  if (!dense || op->num_operands() < 2) {
    *error = name + ": unsupported result type";
    return false;
  }
  const std::vector<int64_t> out_dims = DimsOf(dense);
  std::string lhs;
  std::string rhs;
  std::vector<int64_t> lhs_dims;
  std::vector<int64_t> rhs_dims;
  std::string lhs_elem;
  std::string rhs_elem;
  if (NameOf(e, op->operand_source(0)).empty() ||
      NameOf(e, op->operand_source(1)).empty() ||
      !ValueInfo(op->operand_source(0), &lhs_dims, &lhs_elem) ||
      !ValueInfo(op->operand_source(1), &rhs_dims, &rhs_elem) ||
      lhs_elem != e->elem() || rhs_elem != e->elem()) {
    *error = name + ": operands are not emitted values of the region type";
    return false;
  }
  lhs = NameOf(e, op->operand_source(0));
  rhs = NameOf(e, op->operand_source(1));
  const std::string a =
      BroadcastTyped(e, lhs, lhs_dims, out_dims, e->elem().c_str());
  const std::string b =
      BroadcastTyped(e, rhs, rhs_dims, out_dims, e->elem().c_str());
  const std::string out = e->New();
  e->body += "    " + out + " = \"stablehlo.compare\"(" + a + ", " + b +
             ") {comparison_direction = #stablehlo<comparison_direction " +
             direction + ">, compare_type = #stablehlo<comparison_type FLOAT>} "
             ": (" + pxla::TensorType(out_dims, e->elem().c_str()) + ", " +
             pxla::TensorType(out_dims, e->elem().c_str()) + ") -> " +
             pxla::TensorType(out_dims, "i1") + "\n";
  e->names[op->result(0)] = out;
  e->elems[op->result(0)] = "i1";
  return true;
}

// pd_op.where(cond, x, y) selects x where cond is true. All three are
// broadcast to the result shape.
inline bool EmitWhere(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  if (op->num_operands() < 3 || op->num_results() < 1) {
    *error = name + ": unexpected operand count";
    return false;
  }
  std::vector<int64_t> out_dims;
  std::string elem;
  if (!ValueInfo(op->result(0), &out_dims, &elem) || elem != e->elem()) {
    *error = name + ": unsupported result type";
    return false;
  }
  const std::string& cond = NameOf(e, op->operand_source(0));
  const std::string& x = NameOf(e, op->operand_source(1));
  const std::string& y = NameOf(e, op->operand_source(2));
  if (cond.empty() || x.empty() || y.empty()) {
    *error = name + ": operand is not an emitted value";
    return false;
  }
  auto dims_of = [&](pir::Value value) {
    auto dense = value.type().dyn_cast<pir::DenseTensorType>();
    return dense ? DimsOf(dense) : std::vector<int64_t>{};
  };
  const std::string c =
      BroadcastTyped(e, cond, dims_of(op->operand_source(0)), out_dims, "i1");
  const std::string a =
      BroadcastTyped(e, x, dims_of(op->operand_source(1)), out_dims,
                     e->elem().c_str());
  const std::string b =
      BroadcastTyped(e, y, dims_of(op->operand_source(2)), out_dims,
                     e->elem().c_str());
  const std::string out = e->New();
  const std::string type = pxla::TensorType(out_dims, e->elem().c_str());
  e->body += "    " + out + " = stablehlo.select " + c + ", " + a + ", " + b +
             " : (" + pxla::TensorType(out_dims, "i1") + ", " + type + ", " +
             type + ") -> " + type + "\n";
  e->names[op->result(0)] = out;
  return true;
}

// One reduce_window over the spatial axes; used by max/avg pooling.
inline std::string EmitReduceWindow(Emitter* e,
                                    const std::string& value,
                                    const std::vector<int64_t>& dims,
                                    const std::vector<int64_t>& window,
                                    const std::vector<int64_t>& strides,
                                    const std::vector<std::pair<int64_t, int64_t>>& pads,
                                    const char* op,
                                    const char* init_literal) {
  const int rank = static_cast<int>(dims.size());
  std::string wd;
  std::string ws;
  std::string pad_rows;
  for (int i = 0; i < rank; ++i) {
    if (i != 0) {
      wd += ", ";
      ws += ", ";
    }
    if (i < 2) {
      wd += "1";
      ws += "1";
    } else {
      wd += std::to_string(window[i - 2]);
      ws += std::to_string(strides[i - 2]);
    }
    if (i != 0) {
      pad_rows += ", ";
    }
    if (i < 2) {
      pad_rows += "[0, 0]";
    } else {
      pad_rows += "[" + std::to_string(pads[i - 2].first) + ", " +
                  std::to_string(pads[i - 2].second) + "]";
    }
  }
  const std::string type = pxla::TensorType(dims, e->elem().c_str());
  const std::string scalar = "tensor<" + e->elem() + ">";
  const std::string init = e->New();
  e->body += "    " + init + " = stablehlo.constant dense<" + init_literal +
             "> : " + scalar + "\n";
  const std::string out = e->New();
  e->body += "    " + out + " = \"stablehlo.reduce_window\"(" + value + ", " +
             init + ") ({\n";
  e->body += "    ^bb0(%ra: " + scalar + ", %rb: " + scalar + "):\n";
  e->body += "      %rr = stablehlo." + std::string(op) + " %ra, %rb : " +
             scalar + "\n";
  e->body += "      \"stablehlo.return\"(%rr) : (" + scalar + ") -> ()\n";
  e->body += "    }) {window_dimensions = array<i64: " + wd +
             ">, window_strides = array<i64: " + ws +
             ">, base_dilations = array<i64: ";
  for (int i = 0; i < rank; ++i) {
    e->body += i == 0 ? "1" : ", 1";
  }
  e->body += ">, window_dilations = array<i64: ";
  for (int i = 0; i < rank; ++i) {
    e->body += i == 0 ? "1" : ", 1";
  }
  e->body += ">, padding = dense<[" + pad_rows + "]> : tensor<" +
             std::to_string(rank) + "x2xi64>} : (" + type + ", " + scalar +
             ") -> " + type + "\n";
  return out;
}

// pd_op.pool2d covers 1-D (rank 3) and 2-D (rank 4) channel-first pooling.
// Averaging uses reduce_window(add) plus a divisor: the kernel size when
// `exclusive` is false, the number of in-bounds elements otherwise.
inline bool EmitPool(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  std::vector<int64_t> out_dims;
  std::string elem;
  if (op->num_results() != 1 || op->num_operands() < 1 ||
      !ValueInfo(op->result(0), &out_dims, &elem) || elem != e->elem()) {
    *error = name + ": unsupported result type";
    return false;
  }
  pir::Value input = op->operand_source(0);
  const std::string& x = NameOf(e, input);
  std::vector<int64_t> in_dims;
  std::string in_elem;
  if (x.empty() || !ValueInfo(input, &in_dims, &in_elem) ||
      in_elem != e->elem()) {
    *error = name + ": input is not an emitted value";
    return false;
  }
  const size_t rank = in_dims.size() - 2;
  if ((rank != 1 && rank != 2) || out_dims.size() != in_dims.size()) {
    *error = name + ": only 1-D and 2-D pooling is supported";
    return false;
  }
  std::string pooling_type;
  std::string data_format;
  std::vector<int64_t> ksize;
  std::vector<int64_t> strides;
  std::vector<int64_t> paddings;
  bool global_pooling = false;
  bool ceil_mode = false;
  bool adaptive = false;
  bool exclusive = true;
  if (!AttrString(op, "pooling_type", &pooling_type) ||
      !AttrString(op, "data_format", &data_format) ||
      !AttrIntArray(op, "ksize", &ksize) ||
      !AttrIntArray(op, "strides", &strides) ||
      !AttrBool(op, "global_pooling", &global_pooling) ||
      !AttrBool(op, "ceil_mode", &ceil_mode) ||
      !AttrBool(op, "adaptive", &adaptive) ||
      !AttrBool(op, "exclusive", &exclusive)) {
    *error = name + ": missing pooling attributes";
    return false;
  }
  if (data_format != "NCHW" && data_format != "NCL") {
    *error = name + ": only channel-first layouts are supported";
    return false;
  }
  if (adaptive) {
    *error = name + ": adaptive pooling is not supported";
    return false;
  }
  if (ceil_mode) {
    *error = name + ": ceil_mode is not supported";
    return false;
  }
  if (ksize.size() != rank || strides.size() != rank) {
    *error = name + ": ksize/strides rank mismatch";
    return false;
  }
  if (global_pooling) {
    for (size_t i = 0; i < rank; ++i) {
      ksize[i] = in_dims[i + 2];
      strides[i] = 1;
    }
  }
  std::string algorithm = "EXPLICIT";
  (void)AttrString(op, "padding_algorithm", &algorithm);
  if (!AttrIntArray(op, "paddings", &paddings)) {
    paddings.clear();
  }
  std::vector<std::pair<int64_t, int64_t>> pads(rank, {0, 0});
  if (algorithm == "SAME") {
    for (size_t i = 0; i < rank; ++i) {
      const int64_t total =
          (in_dims[i + 2] + strides[i] - 1) / strides[i] * strides[i] +
          ksize[i] - in_dims[i + 2];
      const int64_t before = total > 0 ? total / 2 : 0;
      pads[i] = {before, total > 0 ? total - before : 0};
    }
  } else if (algorithm == "EXPLICIT") {
    if (paddings.size() == rank) {
      for (size_t i = 0; i < rank; ++i) {
        pads[i] = {paddings[i], paddings[i]};
      }
    } else if (paddings.size() == 2 * rank) {
      for (size_t i = 0; i < rank; ++i) {
        pads[i] = {paddings[2 * i], paddings[2 * i + 1]};
      }
    } else if (!paddings.empty()) {
      *error = name + ": unsupported paddings size";
      return false;
    }
  }
  for (size_t i = 0; i < rank; ++i) {
    const int64_t covered = in_dims[i + 2] + pads[i].first + pads[i].second -
                            ksize[i];
    const int64_t expected = covered < 0 ? 0 : covered / strides[i] + 1;
    if (expected != out_dims[i + 2]) {
      *error = name + ": computed output size does not match infermeta";
      return false;
    }
  }

  const bool is_max = pooling_type == "max";
  if (!is_max && pooling_type != "avg") {
    *error = name + ": unsupported pooling_type " + pooling_type;
    return false;
  }
  // -3.4028235e+38 is -FLT_MAX: a real value, so no inf semantics are needed.
  const std::string window = EmitReduceWindow(
      e, x, in_dims, ksize, strides, pads, is_max ? "maximum" : "add",
      is_max ? "-3.4028235e+38" : "0.0");
  if (is_max) {
    e->names[op->result(0)] = window;
    return true;
  }
  const std::string type = pxla::TensorType(out_dims, e->elem().c_str());
  std::string divisor;
  if (exclusive) {
    // Count the in-bounds elements per window: the same reduce_window over a
    // constant 1 tensor, then divide by that count (already out_dims-shaped).
    const std::string ones = e->New();
    e->body += "    " + ones + " = stablehlo.constant dense<1.0> : " +
               pxla::TensorType(in_dims, e->elem().c_str()) + "\n";
    divisor = EmitReduceWindow(e, ones, in_dims, ksize, strides, pads, "add",
                               "0.0");
  } else {
    std::ostringstream kernel_text;
    kernel_text.precision(9);
    kernel_text << static_cast<double>(ksize[0] * (rank == 2 ? ksize[1] : 1))
                << ".0";
    divisor = e->New();
    e->body += "    " + divisor + " = stablehlo.constant dense<" +
               kernel_text.str() + "> : " + type + "\n";
  }
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.divide " + window + ", " + divisor +
             " : " + type + "\n";
  e->names[op->result(0)] = out;
  return true;
}

// pd_op.mean / pd_op.sum reduce over `axis` (all axes when the attribute is
// empty) and optionally keep the reduced dimensions. `average` divides the
// total by the element count, which is the only difference between the two.
inline bool EmitReduce(Emitter* e,
                       pir::Operation* op,
                       std::string* error,
                       bool average,
                       const char* reduce_op = "add",
                       const char* init_literal = "0.0") {
  const std::string name = op->name();
  std::string x;
  std::vector<int64_t> dims;
  std::string elem;
  pir::Value input = op->operand_source(0);
  std::vector<int64_t> out_dims;
  if (op->num_results() != 1 || !ValueInfo(op->result(0), &out_dims, &elem) ||
      elem != e->elem()) {
    *error = name + ": unsupported result type";
    return false;
  }
  auto it = e->names.find(input);
  if (it == e->names.end() || !ValueInfo(input, &dims, &elem) ||
      elem != e->elem()) {
    *error = name + ": operand is not an emitted value";
    return false;
  }
  // The axes arrive as a tensor operand (full_int_array), not an attribute;
  // older versions also carry an `axis` attribute, so accept both.
  std::vector<int64_t> axes;
  if (op->num_operands() > 1) {
    if (!ConstantIntVector(op->operand_source(1), &axes)) {
      *error = name + ": axis tensor is not a compile-time constant";
      return false;
    }
  } else if (op->HasAttribute("axis") && !AttrIntArray(op, "axis", &axes)) {
    *error = name + ": axis is not an integer array attribute";
    return false;
  }
  const int rank = static_cast<int>(dims.size());
  if (axes.empty()) {
    for (int i = 0; i < rank; ++i) {
      axes.push_back(i);
    }
  }
  for (int64_t& axis : axes) {
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || axis >= rank) {
      *error = name + ": invalid axis";
      return false;
    }
  }
  std::sort(axes.begin(), axes.end());
  axes.erase(std::unique(axes.begin(), axes.end()), axes.end());

  int64_t count = 1;
  for (int64_t axis : axes) {
    count *= dims[axis];
  }
  if (count <= 0) {
    *error = name + ": empty reduction";
    return false;
  }
  std::string value = it->second;
  std::vector<int64_t> current = dims;
  for (size_t i = axes.size(); i > 0; --i) {
    const int axis = static_cast<int>(axes[i - 1]);
    std::vector<int64_t> reduced;
    value =
        EmitReduceAxis(e, reduce_op, init_literal, value, current, axis,
                       &reduced);
    current = reduced;
  }
  if (current.size() > out_dims.size() || current != out_dims) {
    if (Product(current) != Product(out_dims)) {
      *error = name + ": result shape does not match the reduction";
      return false;
    }
    const std::string reshaped = e->New();
    e->body += "    " + reshaped + " = stablehlo.reshape " + value + " : (" +
               pxla::TensorType(current, e->elem().c_str()) + ") -> " +
               pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    value = reshaped;
  }
  if (!average) {
    e->names[op->result(0)] = value;
    return true;
  }
  std::ostringstream count_text;
  count_text.precision(9);
  count_text << static_cast<double>(count) << ".0";
  const std::string divisor = e->New();
  e->body += "    " + divisor + " = stablehlo.constant dense<" +
             count_text.str() + "> : tensor<" + e->elem() + ">\n";
  const std::string scale = e->New();
  e->body += "    " + scale + " = stablehlo.broadcast_in_dim " + divisor +
             ", dims = [] : (tensor<" + e->elem() + ">) -> " +
             pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.divide " + value + ", " + scale +
             " : " + pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
  e->names[op->result(0)] = out;
  return true;
}

inline bool AttrString(pir::Operation* op, const char* name, std::string* out) {
  if (!op->HasAttribute(name)) {
    return false;
  }
  auto attr = op->attribute(name);
  if (auto str = attr.dyn_cast<pir::StrAttribute>()) {
    *out = str.AsString();
    return true;
  }
  return false;
}

inline const std::string& NameOf(Emitter* e, pir::Value value) {
  static const std::string kEmpty;
  auto it = e->names.find(value);
  return it == e->names.end() ? kEmpty : it->second;
}

// Paddle stores paddings either one value per spatial dim (symmetric) or as
// before/after pairs; the per-op kernel normalises them the same way.
inline bool ConvPads(pir::Operation* op,
                     const std::vector<int64_t>& in_dims,
                     const std::vector<int64_t>& filter_dims,
                     const std::vector<int64_t>& strides,
                     const std::vector<int64_t>& dilations,
                     std::vector<std::pair<int64_t, int64_t>>* pads,
                     std::string* error) {
  const size_t rank = strides.size();
  std::string algorithm = "EXPLICIT";
  AttrString(op, "padding_algorithm", &algorithm);
  std::vector<int64_t> paddings;
  if (!AttrIntArray(op, "paddings", &paddings)) {
    paddings.clear();
  }
  pads->assign(rank, {0, 0});
  if (algorithm == "VALID") {
    return true;
  }
  if (algorithm == "SAME") {
    for (size_t i = 0; i < rank; ++i) {
      const int64_t in = in_dims[i + 2];
      const int64_t kernel = filter_dims[i + 2];
      const int64_t effective = dilations[i] * (kernel - 1) + 1;
      const int64_t out = (in + strides[i] - 1) / strides[i];
      const int64_t total = (out - 1) * strides[i] + effective - in;
      const int64_t before = total > 0 ? total / 2 : 0;
      (*pads)[i] = {before, total > 0 ? total - before : 0};
    }
    return true;
  }
  if (algorithm != "EXPLICIT") {
    *error = "pd_op.conv2d: unknown padding_algorithm " + algorithm;
    return false;
  }
  if (paddings.size() == rank) {
    for (size_t i = 0; i < rank; ++i) {
      (*pads)[i] = {paddings[i], paddings[i]};
    }
    return true;
  }
  if (paddings.size() == 2 * rank) {
    for (size_t i = 0; i < rank; ++i) {
      (*pads)[i] = {paddings[2 * i], paddings[2 * i + 1]};
    }
    return true;
  }
  *error = "pd_op.conv2d: unsupported paddings size";
  return false;
}

// pd_op.conv2d covers 1-D (NCL, i.e. NCHW with a trailing 1) and 2-D (NCHW)
// channel-first convolution; the per-op kernel lowers both the same way.
inline bool EmitConv(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  std::vector<int64_t> out_dims;
  std::string elem;
  if (op->num_results() != 1 || op->num_operands() < 2 ||
      !ValueInfo(op->result(0), &out_dims, &elem) || elem != e->elem()) {
    *error = name + ": unsupported result type";
    return false;
  }
  pir::Value input = op->operand_source(0);
  pir::Value filter = op->operand_source(1);
  const std::string& x = NameOf(e, input);
  const std::string& w = NameOf(e, filter);
  std::vector<int64_t> in_dims;
  std::vector<int64_t> filter_dims;
  std::string in_elem;
  std::string filter_elem;
  if (x.empty() || !ValueInfo(input, &in_dims, &in_elem) ||
      in_elem != e->elem()) {
    *error = name + ": input is not an emitted value";
    return false;
  }
  if (w.empty() || !ValueInfo(filter, &filter_dims, &filter_elem) ||
      filter_elem != e->elem()) {
    *error = name + ": filter is not an emitted value";
    return false;
  }
  const size_t rank = in_dims.size() - 2;
  if ((rank != 1 && rank != 2) || out_dims.size() != in_dims.size() ||
      filter_dims.size() != in_dims.size()) {
    *error = name + ": only 1-D and 2-D convolutions are supported";
    return false;
  }
  std::vector<int64_t> strides;
  std::vector<int64_t> dilations;
  int64_t groups = 1;
  std::string data_format;
  if (!AttrIntArray(op, "strides", &strides) ||
      !AttrIntArray(op, "dilations", &dilations) ||
      !AttrInt(op, "groups", 1, &groups) ||
      !AttrString(op, "data_format", &data_format)) {
    *error = name + ": missing convolution attributes";
    return false;
  }
  if (data_format != "NCHW" && data_format != "NCL") {
    *error = name + ": only channel-first layouts are supported";
    return false;
  }
  if (strides.size() != rank || dilations.size() != rank || groups < 1 ||
      in_dims[1] != filter_dims[1] * groups || out_dims[1] != filter_dims[0]) {
    *error = name + ": channel/group/stride mismatch";
    return false;
  }
  std::vector<std::pair<int64_t, int64_t>> pads;
  if (!ConvPads(op, in_dims, filter_dims, strides, dilations, &pads, error)) {
    return false;
  }
  for (size_t i = 0; i < rank; ++i) {
    const int64_t effective = dilations[i] * (filter_dims[i + 2] - 1) + 1;
    const int64_t covered = in_dims[i + 2] + pads[i].first + pads[i].second -
                            effective;
    const int64_t expected = covered < 0 ? 0 : covered / strides[i] + 1;
    if (expected != out_dims[i + 2]) {
      *error = name + ": computed output size does not match infermeta";
      return false;
    }
  }

  auto join = [](const std::vector<int64_t>& values) {
    std::string text;
    for (size_t i = 0; i < values.size(); ++i) {
      if (i != 0) {
        text += ", ";
      }
      text += std::to_string(values[i]);
    }
    return text;
  };

  // Paddle's filter layout is (O, C/groups, K...) while StableHLO expects
  // (spatial..., input feature, output feature) — the same mapping the per-op
  // conv kernel uses.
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
  const std::string in_type = pxla::TensorType(in_dims, e->elem().c_str());
  const std::string filter_type =
      pxla::TensorType(filter_dims, e->elem().c_str());
  const std::string out_type = pxla::TensorType(out_dims, e->elem().c_str());
  std::vector<int64_t> ones(rank, 1);
  const std::string out = e->New();
  e->body += "    " + out + " = stablehlo.convolution(" + x + ", " + w +
             ") dim_numbers = " + dims_lhs + "x" + dims_rhs + "->" + dims_out +
             ", window = {stride = [" + join(strides) + "], pad = [" +
             pad_text + "], lhs_dilate = [" + join(ones) + "], rhs_dilate = [" +
             join(dilations) + "]} {batch_group_count = 1 : i64, "
             "feature_group_count = " +
             std::to_string(groups) + " : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (" + in_type + ", " +
             filter_type + ") -> " + out_type + "\n";
  e->names[op->result(0)] = out;
  return true;
}

// Emits one op; returns false with a message the caller can log before it
// falls back to per-op kernels.
inline bool EmitOp(Emitter* e, pir::Operation* op, std::string* error) {
  const std::string name = op->name();
  if (name == "pd_op.layer_norm") {
    return EmitLayerNorm(e, op, error);
  }
  if (name == "pd_op.split") {
    return EmitSplit(e, op, error);
  }
  if (name == "pd_op.conv2d") {
    return EmitConv(e, op, error);
  }
  if (name == "pd_op.pool2d") {
    return EmitPool(e, op, error);
  }
  if (name == "pd_op.greater_than") {
    return EmitCompare(e, op, error, "GT");
  }
  if (name == "pd_op.less_than") {
    return EmitCompare(e, op, error, "LT");
  }
  if (name == "pd_op.equal") {
    return EmitCompare(e, op, error, "EQ");
  }
  if (name == "pd_op.where") {
    return EmitWhere(e, op, error);
  }
  if (name == "pd_op.mean") {
    return EmitReduce(e, op, error, /*average=*/true);
  }
  if (name == "pd_op.sum") {
    return EmitReduce(e, op, error, /*average=*/false);
  }
  if (name == "pd_op.max" || name == "pd_op.min") {
    const bool is_max = name == "pd_op.max";
    return EmitReduce(e, op, error, /*average=*/false,
                      is_max ? "maximum" : "minimum",
                      is_max ? "-3.4028235e+38" : "3.4028235e+38");
  }
  const size_t num_results = op->num_results();
  if (num_results != 1) {
    *error = name + ": expected 1 result, got " + std::to_string(num_results);
    return false;
  }
  std::vector<int64_t> out_dims;
  std::string out_elem;
  if (!ValueInfo(op->result(0), &out_dims, &out_elem)) {
    *error = name + ": unsupported or dynamic result type";
    return false;
  }
  if (name == "pd_op.cast") {
    // Casts bridge element types: the source keeps its own type, everything
    // else in the region works in the group's type. A value in a foreign type
    // can therefore only be consumed by another cast.
    if (op->num_operands() < 1) {
      *error = name + ": missing operand";
      return false;
    }
    pir::Value source = op->operand_source(0);
    auto it = e->names.find(source);
    if (it == e->names.end()) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    std::vector<int64_t> source_dims;
    std::string source_elem;
    if (!ValueInfo(source, &source_dims, &source_elem)) {
      *error = name + ": unsupported source type";
      return false;
    }
    if (source_dims != out_dims) {
      *error = name + ": cast changes the shape";
      return false;
    }
    if (source_elem == out_elem) {
      e->names[op->result(0)] = it->second;
      e->elems[op->result(0)] = out_elem;
      return true;
    }
    const std::string converted = e->New();
    e->body += "    " + converted + " = stablehlo.convert " + it->second +
               " : (" + pxla::TensorType(source_dims, source_elem.c_str()) +
               ") -> " + pxla::TensorType(out_dims, out_elem.c_str()) + "\n";
    e->names[op->result(0)] = converted;
    e->elems[op->result(0)] = out_elem;
    return true;
  }

  if (out_elem != e->elem()) {
    *error = name + ": mixed element types are not supported";
    return false;
  }
  const std::string out_name = e->New();

  auto operand = [&](size_t index, std::string* ssa,
                     std::vector<int64_t>* dims) -> bool {
    pir::Value value = op->operand_source(index);
    auto it = e->names.find(value);
    if (it == e->names.end()) {
      return false;
    }
    std::string elem;
    if (!ValueInfo(value, dims, &elem) || elem != e->elem()) {
      return false;
    }
    *ssa = it->second;
    return true;
  };

  auto finish = [&](const std::string& value) {
    e->names[op->result(0)] = value;
  };

  if (name == "pd_op.add" || name == "pd_op.subtract" ||
      name == "pd_op.multiply" || name == "pd_op.divide" ||
      name == "pd_op.maximum" || name == "pd_op.minimum" ||
      name == "pd_op.power") {
    std::string lhs;
    std::string rhs;
    std::vector<int64_t> lhs_dims;
    std::vector<int64_t> rhs_dims;
    if (!operand(0, &lhs, &lhs_dims) || !operand(1, &rhs, &rhs_dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const char* hlo_op = name == "pd_op.add"          ? "add"
                         : name == "pd_op.subtract"   ? "subtract"
                         : name == "pd_op.multiply"   ? "multiply"
                         : name == "pd_op.maximum"    ? "maximum"
                         : name == "pd_op.minimum"    ? "minimum"
                         : name == "pd_op.power"      ? "power"
                                                      : "divide";
    finish(EmitBinary(e, hlo_op, lhs, lhs_dims, rhs, rhs_dims, out_dims));
    return true;
  }

  // Unary elementwise ops whose StableHLO spelling is a direct rename.
  {
    static const std::unordered_map<std::string, const char*> kUnary = {
        {"pd_op.exp", "exponential"}, {"pd_op.sqrt", "sqrt"},
        {"pd_op.rsqrt", "rsqrt"},     {"pd_op.tanh", "tanh"},
        {"pd_op.abs", "abs"},         {"pd_op.neg", "negate"},
        {"pd_op.log", "log"},        {"pd_op.floor", "floor"},
        {"pd_op.sin", "sine"},       {"pd_op.cos", "cosine"}};
    auto unary = kUnary.find(name);
    if (unary != kUnary.end()) {
      std::string x;
      std::vector<int64_t> dims;
      if (!operand(0, &x, &dims)) {
        *error = name + ": operand is not an emitted value";
        return false;
      }
      if (dims != out_dims) {
        *error = name + ": changes the shape";
        return false;
      }
      finish(EmitUnary(e, unary->second, x, dims));
      return true;
    }
  }

  // expand only adds broadcast dims (new leading axes and/or 1 -> N); the
  // target shape is an int constant operand, already reflected in out_dims.
  if (name == "pd_op.expand") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (dims.size() > out_dims.size()) {
      *error = name + ": rank grows";
      return false;
    }
    const size_t offset = out_dims.size() - dims.size();
    for (size_t i = 0; i < dims.size(); ++i) {
      if (dims[i] != 1 && dims[i] != out_dims[offset + i]) {
        *error = name + ": target shape is not a broadcast of the input";
        return false;
      }
    }
    finish(BroadcastTo(e, x, dims, out_dims));
    return true;
  }

  // sigmoid(x) = 1 / (1 + exp(-x)); StableHLO has no sigmoid op.
  if (name == "pd_op.sigmoid") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const std::string type = pxla::TensorType(dims, e->elem().c_str());
    const std::string one = e->New();
    e->body += "    " + one + " = stablehlo.constant dense<1.0> : " + type +
               "\n";
    const std::string negated = EmitUnary(e, "negate", x, dims);
    const std::string exponent = EmitUnary(e, "exponential", negated, dims);
    const std::string denominator =
        EmitBinary(e, "add", one, dims, exponent, dims, dims);
    finish(EmitBinary(e, "divide", one, dims, denominator, dims, dims));
    return true;
  }

  // square(x) = x * x; StableHLO has no square op.
  if (name == "pd_op.square") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (dims != out_dims) {
      *error = name + ": changes the shape";
      return false;
    }
    finish(EmitBinary(e, "multiply", x, dims, x, dims, out_dims));
    return true;
  }

  // erf lives only in the chlo dialect, and its syntax requires the result
  // type (the same reason the gelu emitter writes it out).
  if (name == "pd_op.erf") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (dims != out_dims) {
      *error = name + ": changes the shape";
      return false;
    }
    e->body += "    " + out_name + " = chlo.erf " + x + " : " +
               pxla::TensorType(out_dims, e->elem().c_str()) + " -> " +
               pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    finish(out_name);
    return true;
  }

  // scale(x) = x * scale + bias, with the bias either before or after the
  // multiply (bias_after_scale attribute). The per-op kernel does the same.
  if (name == "pd_op.scale") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (dims != out_dims) {
      *error = name + ": changes the shape";
      return false;
    }
    // Paddle 3.x carries the factor as a one-element tensor operand (a
    // pd_op.full constant) and the bias as an attribute.
    double factor = 1.0;
    if (op->num_operands() > 1) {
      if (!ConstantScalarValue(op->operand_source(1), &factor)) {
        *error = name + ": scale factor is not a compile-time constant";
        return false;
      }
    } else if (!AttrFloat(op, "scale", 1.0, &factor)) {
      *error = name + ": scale factor is neither an operand nor an attribute";
      return false;
    }
    double bias = 0.0;
    bool bias_after_scale = false;
    if (!AttrFloat(op, "bias", 0.0, &bias) ||
        !AttrBool(op, "bias_after_scale", &bias_after_scale)) {
      *error = name + ": unsupported scale attributes";
      return false;
    }
    const std::string type = pxla::TensorType(out_dims, e->elem().c_str());
    auto splat = [&](double value) {
      std::ostringstream text;
      text.precision(9);
      text << value;
      if (text.str().find_first_of(".eE") == std::string::npos) {
        text << ".0";
      }
      const std::string name_out = e->New();
      e->body += "    " + name_out + " = stablehlo.constant dense<" +
                 text.str() + "> : " + type + "\n";
      return name_out;
    };
    std::string value = x;
    if (factor != 1.0) {
      value = EmitBinary(e, "multiply", value, dims, splat(factor), out_dims,
                         out_dims);
    }
    if (bias != 0.0) {
      value = EmitBinary(e, "add", value, dims, splat(bias), out_dims,
                         out_dims);
    }
    if (!bias_after_scale) {
      // x * (scale + bias) is not the same as (x * scale) + bias; Paddle's
      // pre-multiply bias means x * scale + bias * scale.
      *error = name + ": bias before scale is not supported";
      return false;
    }
    finish(value);
    return true;
  }

  if (name == "pd_op.relu") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const std::string type = pxla::TensorType(out_dims, e->elem().c_str());
    const std::string zero = e->New();
    e->body += "    " + zero + " = stablehlo.constant dense<0.0> : " + type +
               "\n";
    e->body += "    " + out_name + " = stablehlo.maximum " +
               BroadcastTo(e, x, dims, out_dims) + ", " + zero + " : " + type +
               "\n";
    finish(out_name);
    return true;
  }

  // reshape / squeeze / unsqueeze only move elements around: infermeta has
  // already resolved the target shape, so one reshape is enough.
  if (name == "pd_op.reshape" || name == "pd_op.squeeze" ||
      name == "pd_op.unsqueeze") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (Product(dims) != Product(out_dims)) {
      *error = name + ": element count changes, not a pure reshape";
      return false;
    }
    if (dims == out_dims) {
      finish(x);
      return true;
    }
    e->body += "    " + out_name + " = stablehlo.reshape " + x + " : (" +
               pxla::TensorType(dims, e->elem().c_str()) + ") -> " +
               pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    finish(out_name);
    return true;
  }

  if (name == "pd_op.slice") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const size_t rank = dims.size();
    std::vector<int64_t> starts;
    std::vector<int64_t> ends;
    if (!ConstantIntVector(op->operand_source(1), &starts) ||
        !ConstantIntVector(op->operand_source(2), &ends)) {
      *error = name + ": starts/ends are not compile-time constants";
      return false;
    }
    std::vector<int64_t> axes;
    if (!AttrIntArray(op, "axes", &axes)) {
      *error = name + ": axes is not an integer array attribute";
      return false;
    }
    if (axes.empty()) {
      for (size_t i = 0; i < rank; ++i) {
        axes.push_back(static_cast<int64_t>(i));
      }
    }
    if (starts.size() != axes.size() || ends.size() != axes.size()) {
      *error = name + ": starts/ends/axes disagree in length";
      return false;
    }
    std::vector<int64_t> start(rank, 0);
    std::vector<int64_t> limit = dims;
    std::vector<int64_t> stride(rank, 1);
    for (size_t i = 0; i < axes.size(); ++i) {
      int64_t axis = axes[i];
      if (axis < 0) {
        axis += static_cast<int64_t>(rank);
      }
      if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        *error = name + ": invalid axis";
        return false;
      }
      const int64_t size = dims[axis];
      // Paddle uses Python slice semantics: negative bounds count from the
      // end, and every bound is clamped into [0, size].
      int64_t begin = starts[i] < 0 ? starts[i] + size : starts[i];
      int64_t end = ends[i] < 0 ? ends[i] + size : ends[i];
      begin = std::max<int64_t>(0, std::min(begin, size));
      end = std::max(begin, std::min(end, size));
      start[axis] = begin;
      limit[axis] = end;
    }
    std::string ranges;
    std::vector<int64_t> sliced_dims;
    for (size_t i = 0; i < rank; ++i) {
      if (i != 0) {
        ranges += ", ";
      }
      ranges += std::to_string(start[i]) + ":" + std::to_string(limit[i]) +
                ":" + std::to_string(stride[i]);
      sliced_dims.push_back(limit[i] - start[i]);
    }
    // decrease_axis drops the sliced dimension entirely (Paddle squeezes it),
    // so the HLO slice keeps it and the reshape below removes it.
    std::vector<int64_t> decrease;
    if (op->HasAttribute("decrease_axis") &&
        !AttrIntArray(op, "decrease_axis", &decrease)) {
      *error = name + ": decrease_axis is not an integer array attribute";
      return false;
    }
    std::string sliced = e->New();
    e->body += "    " + sliced + " = stablehlo.slice " + x + " [" + ranges +
               "] : (" + pxla::TensorType(dims, e->elem().c_str()) +
               ") -> " + pxla::TensorType(sliced_dims, e->elem().c_str()) +
               "\n";
    if (decrease.empty() && sliced_dims == out_dims) {
      finish(sliced);
      return true;
    }
    std::vector<int64_t> kept;
    for (size_t i = 0; i < sliced_dims.size(); ++i) {
      bool drop = false;
      for (int64_t axis : decrease) {
        if (axis < 0) {
          axis += static_cast<int64_t>(sliced_dims.size());
        }
        if (axis == static_cast<int64_t>(i)) {
          drop = true;
        }
      }
      if (!drop) {
        kept.push_back(sliced_dims[i]);
      }
    }
    if (kept != out_dims) {
      *error = name + ": result shape does not match the slice";
      return false;
    }
    e->body += "    " + out_name + " = stablehlo.reshape " + sliced + " : (" +
               pxla::TensorType(sliced_dims, e->elem().c_str()) + ") -> " +
               pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    finish(out_name);
    return true;
  }

  if (name == "pd_op.concat") {
    int64_t axis = 0;
    if (op->HasAttribute("axis")) {
      if (!AttrInt(op, "axis", 0, &axis)) {
        *error = name + ": axis is not an integer attribute";
        return false;
      }
    } else {
      double constant = 0.0;
      if (op->num_operands() > 1 &&
          ConstantScalarValue(op->operand_source(1), &constant)) {
        axis = static_cast<int64_t>(constant);
      } else {
        *error = name + ": axis is a runtime tensor, not a constant";
        return false;
      }
    }
    const int rank = static_cast<int>(out_dims.size());
    if (axis < 0) {
      axis += rank;
    }
    if (rank == 0 || axis < 0 || axis >= rank) {
      *error = name + ": invalid axis";
      return false;
    }
    pir::Value packed = op->operand_source(0);
    pir::Operation *pack = packed.defining_op();
    if (pack == nullptr) {
      *error = name + ": concat input list has no producer";
      return false;
    }
    std::vector<pir::Value> elements = pack->operands_source();
    std::vector<std::string> parts;
    std::string operand_types;
    int64_t axis_total = 0;
    for (pir::Value element : elements) {
      auto it = e->names.find(element);
      std::vector<int64_t> dims;
      std::string elem;
      if (it == e->names.end() || !ValueInfo(element, &dims, &elem) ||
          elem != e->elem() || dims.size() != out_dims.size()) {
        *error = name + ": unsupported concat operand";
        return false;
      }
      for (int i = 0; i < rank; ++i) {
        if (i != axis && dims[i] != out_dims[i]) {
          *error = name + ": operand shape mismatch on a non-concat axis";
          return false;
        }
      }
      if (!parts.empty()) {
        operand_types += ", ";
      }
      parts.push_back(it->second);
      operand_types += pxla::TensorType(dims, e->elem().c_str());
      axis_total += dims[axis];
    }
    if (parts.empty() || axis_total != out_dims[axis]) {
      *error = name + ": operand sizes do not add up on the concat axis";
      return false;
    }
    std::string operands;
    for (size_t i = 0; i < parts.size(); ++i) {
      operands += (i == 0 ? "" : ", ") + parts[i];
    }
    e->body += "    " + out_name + " = stablehlo.concatenate " + operands +
               ", dim = " + std::to_string(axis) + " : (" + operand_types +
               ") -> " + pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    finish(out_name);
    return true;
  }

  if (name == "pd_op.pad") {
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    std::vector<int64_t> paddings;
    if (!AttrIntArray(op, "paddings", &paddings)) {
      *error = name + ": paddings is not an integer array attribute";
      return false;
    }
    double pad_value = 0.0;
    if (!AttrFloat(op, "pad_value", 0.0, &pad_value)) {
      *error = name + ": pad_value is not a float";
      return false;
    }
    const size_t rank = dims.size();
    if (paddings.size() != 2 * rank) {
      *error = name + ": paddings length does not match rank";
      return false;
    }
    std::string low;
    std::string high;
    std::string interior;
    for (size_t i = 0; i < rank; ++i) {
      if (i != 0) {
        low += ", ";
        high += ", ";
        interior += ", ";
      }
      low += std::to_string(paddings[2 * i]);
      high += std::to_string(paddings[2 * i + 1]);
      interior += "0";
    }
    const std::string scalar_type = "tensor<" + e->elem() + ">";
    std::string value;
    // Some Paddle versions pass the fill value as a 1-element tensor input
    // instead of the pad_value attribute.
    if (op->num_operands() > 1) {
      pir::Value fill = op->operand_source(1);
      auto it = e->names.find(fill);
      std::vector<int64_t> fill_dims;
      std::string fill_elem;
      if (it != e->names.end() && ValueInfo(fill, &fill_dims, &fill_elem) &&
          fill_elem == e->elem() && Product(fill_dims) == 1) {
        value = e->New();
        e->body += "    " + value + " = stablehlo.reshape " + it->second +
                   " : (" +
                   pxla::TensorType(fill_dims, e->elem().c_str()) + ") -> " +
                   scalar_type + "\n";
      }
    }
    if (value.empty()) {
      std::ostringstream value_text;
      value_text.precision(9);
      value_text << pad_value;
      std::string literal = value_text.str();
      if (literal.find_first_of(".eE") == std::string::npos) {
        literal += ".0";
      }
      value = e->New();
      e->body += "    " + value + " = stablehlo.constant dense<" + literal +
                 "> : " + scalar_type + "\n";
    }
    e->body += "    " + out_name + " = stablehlo.pad " + x + ", " + value +
               ", low = [" + low + "], high = [" + high +
               "], interior = [" + interior + "] : (" +
               pxla::TensorType(dims, e->elem().c_str()) + ", " +
               scalar_type + ") -> " +
               pxla::TensorType(out_dims, e->elem().c_str()) + "\n";
    finish(out_name);
    return true;
  }

  if (name == "pd_op.matmul") {
    bool transpose_x = false;
    bool transpose_y = false;
    if (!AttrBool(op, "transpose_x", &transpose_x) ||
        !AttrBool(op, "transpose_y", &transpose_y)) {
      *error = name + ": transpose attributes are not booleans";
      return false;
    }
    std::string x;
    std::string y;
    std::vector<int64_t> x_dims;
    std::vector<int64_t> y_dims;
    if (!operand(0, &x, &x_dims) || !operand(1, &y, &y_dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    if (x_dims.size() < 2 || y_dims.size() < 2) {
      *error = name + ": operands must have rank >= 2";
      return false;
    }
    auto transpose_last2 = [&](const std::string& value,
                               const std::vector<int64_t>& dims,
                               std::string* out,
                               std::vector<int64_t>* out_shape) {
      std::vector<int64_t> perm(dims.size());
      for (size_t i = 0; i < dims.size(); ++i) {
        perm[i] = static_cast<int64_t>(i);
      }
      std::swap(perm[perm.size() - 1], perm[perm.size() - 2]);
      std::vector<int64_t> swapped = dims;
      std::swap(swapped[swapped.size() - 1], swapped[swapped.size() - 2]);
      std::string perm_text;
      for (size_t i = 0; i < perm.size(); ++i) {
        perm_text += (i == 0 ? "" : ", ") + std::to_string(perm[i]);
      }
      const std::string t = e->New();
      e->body += "    " + t + " = stablehlo.transpose " + value + ", dims = [" +
                 perm_text + "] : (" +
                 pxla::TensorType(dims, e->elem().c_str()) + ") -> " +
                 pxla::TensorType(swapped, e->elem().c_str()) + "\n";
      *out = t;
      *out_shape = swapped;
    };
    if (transpose_x) {
      transpose_last2(x, x_dims, &x, &x_dims);
    }
    if (transpose_y) {
      transpose_last2(y, y_dims, &y, &y_dims);
    }
    const char* precision =
        pxla::MatmulPrecisionName(pxla::GetMatmulPrecision());
    const std::string x_type = pxla::TensorType(x_dims, e->elem().c_str());
    const std::string y_type = pxla::TensorType(y_dims, e->elem().c_str());
    const std::string out_type =
        pxla::TensorType(out_dims, e->elem().c_str());
    const std::string precision_attr =
        std::string(", precision = [") + precision + ", " + precision + "]";

    if (x_dims.size() == y_dims.size()) {
      const size_t rank = x_dims.size();
      std::string batch_attr;
      if (rank > 2) {
        std::string lhs_batch;
        std::string rhs_batch;
        for (size_t i = 0; i + 2 < rank; ++i) {
          if (i != 0) {
            lhs_batch += ", ";
            rhs_batch += ", ";
          }
          lhs_batch += std::to_string(i);
          rhs_batch += std::to_string(i);
        }
        batch_attr = ", batching_dims = [" + lhs_batch + "] x [" + rhs_batch +
                     "]";
      }
      e->body += "    " + out_name + " = stablehlo.dot_general " + x + ", " +
                 y + batch_attr + ", contracting_dims = [" +
                 std::to_string(rank - 1) + "] x [" + std::to_string(rank - 2) +
                 "]" + precision_attr + " : (" + x_type + ", " + y_type +
                 ") -> " + out_type + "\n";
      finish(out_name);
      return true;
    }

    if (y_dims.size() == 2) {
      // x has batches: flatten them into one leading dimension, do a 2-D dot,
      // then restore the output shape. Matches the per-op kernel's strategy.
      int64_t flat = 1;
      for (size_t i = 0; i + 2 < x_dims.size(); ++i) {
        flat *= x_dims[i];
      }
      const std::vector<int64_t> lhs_dims = {flat, x_dims[x_dims.size() - 2],
                                             x_dims[x_dims.size() - 1]};
      const std::string lhs_type =
          pxla::TensorType(lhs_dims, e->elem().c_str());
      std::string lhs = x;
      if (x_dims.size() != 2) {
        lhs = e->New();
        e->body += "    " + lhs + " = stablehlo.reshape " + x + " : (" +
                   x_type + ") -> " + lhs_type + "\n";
      }
      const std::vector<int64_t> dot_dims = {flat, lhs_dims[1], y_dims[1]};
      const std::string dot_type =
          pxla::TensorType(dot_dims, e->elem().c_str());
      const std::string dot = e->New();
      e->body += "    " + dot + " = stablehlo.dot_general " + lhs + ", " + y +
                 ", contracting_dims = [2] x [0]" + precision_attr + " : (" +
                 lhs_type + ", " + y_type + ") -> " + dot_type + "\n";
      e->body += "    " + out_name + " = stablehlo.reshape " + dot + " : (" +
                 dot_type + ") -> " + out_type + "\n";
      finish(out_name);
      return true;
    }

    *error = name + ": unsupported operand ranks " +
             std::to_string(x_dims.size()) + " x " +
             std::to_string(y_dims.size());
    return false;
  }

  if (name == "pd_op.softmax") {
    int64_t axis = -1;
    if (!AttrInt(op, "axis", -1, &axis)) {
      *error = name + ": axis is not an integer attribute";
      return false;
    }
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const int rank = static_cast<int>(dims.size());
    if (axis < 0) {
      axis += rank;
    }
    if (rank == 0 || axis < 0 || axis >= rank) {
      *error = name + ": invalid axis " + std::to_string(axis);
      return false;
    }
    std::vector<int64_t> reduced;
    const std::string max_value = EmitReduceAxis(
        e, "maximum", "-3.402823466e+38", x, dims, static_cast<int>(axis),
        &reduced);
    const std::string max_broadcast =
        BroadcastReduced(e, max_value, reduced, dims, static_cast<int>(axis));
    const std::string centered =
        EmitBinary(e, "subtract", x, dims, max_broadcast, dims, dims);
    const std::string exponent = EmitUnary(e, "exponential", centered, dims);
    const std::string sum = EmitReduceAxis(
        e, "add", "0.0", exponent, dims, static_cast<int>(axis), &reduced);
    const std::string sum_broadcast =
        BroadcastReduced(e, sum, reduced, dims, static_cast<int>(axis));
    const std::string result =
        EmitBinary(e, "divide", exponent, dims, sum_broadcast, dims, dims);
    e->names[op->result(0)] = result;
    return true;
  }

  if (name == "pd_op.gelu") {
    bool approximate = false;
    if (!AttrBool(op, "approximate", &approximate)) {
      *error = name + ": approximate is not a boolean attribute";
      return false;
    }
    std::string x;
    std::vector<int64_t> dims;
    if (!operand(0, &x, &dims)) {
      *error = name + ": operand is not an emitted value";
      return false;
    }
    const std::string type = pxla::TensorType(dims, e->elem().c_str());
    auto constant = [&](const char* literal) {
      const std::string value = e->New();
      e->body += "    " + value + " = stablehlo.constant dense<" + literal +
                 "> : " + type + "\n";
      return value;
    };
    std::string cdf;
    if (approximate) {
      const std::string squared = EmitBinary(e, "multiply", x, dims, x, dims, dims);
      const std::string cubed =
          EmitBinary(e, "multiply", squared, dims, x, dims, dims);
      const std::string scaled =
          EmitBinary(e, "multiply", cubed, dims, constant("0.044715"), dims, dims);
      const std::string inner =
          EmitBinary(e, "add", x, dims, scaled, dims, dims);
      const std::string tilted = EmitBinary(
          e, "multiply", inner, dims, constant("0.7978845608028654"), dims, dims);
      const std::string tanh = EmitUnary(e, "tanh", tilted, dims);
      cdf = EmitBinary(e, "add", constant("1.0"), dims, tanh, dims, dims);
    } else {
      const std::string scaled = EmitBinary(
          e, "multiply", x, dims, constant("0.7071067811865476"), dims, dims);
      const std::string erf = e->New();
      // CHLO is not registered in this pipeline's target, but the XLA
      // compiler legalises it; the result type is mandatory in this syntax.
      e->body += "    " + erf + " = chlo.erf " + scaled + " : " + type + " -> " +
                 type + "\n";
      cdf = EmitBinary(e, "add", constant("1.0"), dims, erf, dims, dims);
    }
    const std::string half =
        EmitBinary(e, "multiply", x, dims, constant("0.5"), dims, dims);
    e->names[op->result(0)] =
        EmitBinary(e, "multiply", half, dims, cdf, dims, dims);
    return true;
  }

  *error = name + ": no StableHLO emitter";
  return false;
}

// `inputs` are the values entering the group (they become %arg0..N in order),
// `outputs` the values the group yields. Returns the MLIR text or false when
// any part of the block cannot be emitted. Emission only reads the IR, so the
// same routine runs as a dry check before a group is created.
//
// `block` is the group body (ending with cf.yield) when the ops are already
// grouped; a dry run passes nullptr and the outputs are values the ops
// themselves produce.
inline bool BuildHloForOps(const std::vector<pir::Operation*>& ops,
                           pir::Block* block,
                           const std::vector<pir::Value>& inputs,
                           const std::vector<pir::Value>& outputs,
                           std::string* mlir,
                           std::string* error) {
  if (inputs.empty() || outputs.empty()) {
    *error = "group has no inputs or no outputs";
    return false;
  }
  std::vector<std::vector<int64_t>> out_dims(outputs.size());
  std::vector<std::string> out_elems(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!ValueInfo(outputs[i], &out_dims[i], &out_elems[i])) {
      *error = "group output is not a static dense tensor";
      return false;
    }
  }
  for (const std::string& elem : out_elems) {
    if (elem != out_elems[0]) {
      *error = "group outputs have mixed element types";
      return false;
    }
  }

  // The region computes in one element type. It is the most common floating
  // type among the inputs rather than the output type, so a cast to a wider
  // output type (f32 arithmetic -> f64 result) stays expressible; a cast
  // inside the region bridges the odd one out.
  std::string work_elem;
  {
    std::vector<std::string> floats;
    for (pir::Value input : inputs) {
      std::vector<int64_t> dims;
      std::string elem;
      if (!ValueInfo(input, &dims, &elem)) {
        *error = "group input is not a static dense tensor";
        return false;
      }
      if (!elem.empty() && elem[0] == 'f') {
        floats.push_back(elem);
      }
    }
    if (floats.empty()) {
      work_elem = out_elems[0];
    } else {
      size_t best = 0;
      for (const std::string& candidate : floats) {
        const size_t count =
            static_cast<size_t>(std::count(floats.begin(), floats.end(),
                                           candidate));
        if (count > best) {
          best = count;
          work_elem = candidate;
        }
      }
    }
  }

  Emitter e(work_elem);
  std::string args;
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::vector<int64_t> dims;
    std::string elem;
    if (!ValueInfo(inputs[i], &dims, &elem)) {
      *error = "group input is not a static dense tensor";
      return false;
    }
    const std::string arg = "%arg" + std::to_string(i);
    e.names[inputs[i]] = arg;
    // Inputs keep their own element type (a cast inside the region bridges
    // it), so the signature is built from the value, not from the group type.
    e.elems[inputs[i]] = elem;
    if (i != 0) {
      args += ", ";
    }
    args += arg + ": " + pxla::TensorType(dims, elem.c_str());
  }

  for (pir::Operation* op : ops) {
    if (op->name() == "cf.yield") {
      continue;  // terminator: outputs come from the group's results
    }
    if (!EmitOp(&e, op, error)) {
      return false;
    }
  }

  // Group results are the group op's own values; the mapping to emitted SSA
  // names goes through the terminator's operands (a single vector operand is
  // the pir::CombineOp that packs several inner values). Before grouping there
  // is no terminator yet and the outputs are the ops' own values.
  pir::Operation* terminator = nullptr;
  if (block != nullptr && !block->ops().empty()) {
    terminator = block->ops().back();
  }
  std::vector<std::string> yielded_ssa;
  if (terminator != nullptr && terminator->name() == "cf.yield") {
    for (pir::Value yielded : terminator->operands_source()) {
      auto it = e.names.find(yielded);
      if (it != e.names.end()) {
        yielded_ssa.push_back(it->second);
        continue;
      }
      if (yielded.type().isa<pir::VectorType>()) {
        pir::Operation* pack = yielded.defining_op();
        if (pack == nullptr) {
          *error = "group yields a vector that is not produced by an op";
          return false;
        }
        for (pir::Value element : pack->operands_source()) {
          auto inner = e.names.find(element);
          if (inner == e.names.end()) {
            *error = "group yields a vector element without a name";
            return false;
          }
          yielded_ssa.push_back(inner->second);
        }
        continue;
      }
      *error = "group yield operand is not an emitted value";
      return false;
    }
  } else {
    for (const pir::Value& output : outputs) {
      auto it = e.names.find(output);
      if (it == e.names.end()) {
        *error = "group output is not an emitted value";
        return false;
      }
      yielded_ssa.push_back(it->second);
    }
  }
  if (yielded_ssa.size() != outputs.size()) {
    *error = "group yields " + std::to_string(yielded_ssa.size()) +
             " values but declares " + std::to_string(outputs.size());
    return false;
  }

  std::string out_types;
  std::string out_names;
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (i != 0) {
      out_types += ", ";
      out_names += ", ";
    }
    out_types += pxla::TensorType(out_dims[i], out_elems[i].c_str());
    out_names += yielded_ssa[i];
  }
  // A tuple result type is parenthesised in the signature, but `return` lists
  // the types without parentheses.
  const std::string return_types = out_types;
  if (outputs.size() > 1) {
    out_types = "(" + out_types + ")";
  }

  *mlir = "module {\n  func.func @main(" + args + ") -> " + out_types +
          " {\n" + e.body + "    return " + out_names + " : " + return_types +
          "\n  }\n}\n";
  return true;
}

}  // namespace tpu_engine
