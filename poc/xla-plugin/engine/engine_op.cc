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
// TPU custom engine: op definition, registration and the lower step.
//
// Paddle hands us a `builtin.group` (see tpu_passes.cc). `custom_engine_op_lower`
// rebuilds it as `tpu_engine.tpu_engine_op` with allocated output types and the
// inner block lowered by paddle::dialect::ProcessBlock. The group body is
// translated to StableHLO while it is still `pd_op.*` (shapes and attributes
// static) and carried on the op as the `tpu_hlo` attribute, so build/execute
// only deal with compilation and buffers.

#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "device_buffer.h"
#include "engine/hlo_from_pir.h"
#include "paddle/fluid/custom_engine/custom_engine_ext.h"
#include "paddle/fluid/framework/new_executor/instruction/custom_engine_instruction.h"
#include "paddle/fluid/pir/dialect/kernel/ir/kernel_type.h"
#include "paddle/fluid/pir/dialect/operator/interface/op_yaml_info.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/utils/utils.h"
#include "paddle/fluid/pir/transforms/pd_op_to_kernel_pass.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_dialect.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"
#include "pjrt_runtime.h"

#if defined(_WIN32)
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API
#endif

#define IR_DECLARE_EXPLICIT_PLUGIN_TYPE_ID(TYPE_CLASS) \
  namespace pir {                                      \
  namespace detail {                                   \
  template <>                                          \
  class EXPORT_API TypeIdResolver<TYPE_CLASS> {        \
   public:                                             \
    static TypeId Resolve() { return id_; }            \
    static UniqueingId id_;                            \
  };                                                   \
  }                                                    \
  }  // namespace pir

namespace tpu_engine {

using OpInfoTuple = ::OpInfoTuple;
using AllocatedDenseTensorType = paddle::dialect::AllocatedDenseTensorType;
using DenseTensorType = pir::DenseTensorType;

class TpuEngineOp
    : public pir::Op<TpuEngineOp, paddle::dialect::OpYamlInfoInterface> {
 public:
  using Op::Op;
  static const char *name() { return "custom_engine.tpu_engine"; }
  static const char *attributes_name[2];
  static constexpr uint32_t attributes_num = 2;
  static OpInfoTuple GetOpInfo();

  static void Build(pir::Builder &builder,             // NOLINT
                    pir::OperationArgument &argument,  // NOLINT
                    pir::Value x,
                    const std::vector<std::string> &input_names,
                    const std::vector<std::string> &output_names,
                    const std::vector<pir::Type> &outputs_type);

  pir::Value x() { return operand_source(0); }
  pir::Value out() { return result(0); }

  pir::Block *block() {
    pir::Region &region = (*this)->region(0);
    if (region.empty()) region.emplace_back();
    return &region.front();
  }
};

const char *TpuEngineOp::attributes_name[2] = {"input_names", "output_names"};

OpInfoTuple TpuEngineOp::GetOpInfo() {
  std::vector<paddle::dialect::OpInputInfo> inputs = {
      paddle::dialect::OpInputInfo(
          "x",
          "pir::VectorType<paddle::dialect::DenseTensorType>",
          false,
          false,
          false,
          false)};

  std::vector<paddle::dialect::OpAttributeInfo> attributes = {
      paddle::dialect::OpAttributeInfo(
          "input_names", "pir::ArrayAttribute", ""),
      paddle::dialect::OpAttributeInfo(
          "output_names", "pir::ArrayAttribute", "")};

  std::vector<paddle::dialect::OpOutputInfo> outputs = {
      paddle::dialect::OpOutputInfo(
          "out",
          "pir::VectorType<paddle::dialect::DenseTensorType>",
          false,
          false)};

  paddle::dialect::OpRunTimeInfo run_time_info =
      paddle::dialect::OpRunTimeInfo("", {}, "", {}, {}, {}, {}, {});

  return std::make_tuple(
      inputs, attributes, outputs, run_time_info, "tpu_engine_op");
}

void TpuEngineOp::Build(pir::Builder &builder,             // NOLINT
                        pir::OperationArgument &argument,  // NOLINT
                        pir::Value x,
                        const std::vector<std::string> &input_names,
                        const std::vector<std::string> &output_names,
                        const std::vector<pir::Type> &outputs_type) {
  argument.AddInput(x);

  auto to_array = [](const std::vector<std::string> &names) {
    std::vector<pir::Attribute> values;
    values.reserve(names.size());
    for (const auto &name : names) {
      values.emplace_back(
          pir::StrAttribute::get(pir::IrContext::Instance(), name));
    }
    return pir::ArrayAttribute::get(pir::IrContext::Instance(), values);
  };
  argument.AddAttribute("input_names", to_array(input_names));
  argument.AddAttribute("output_names", to_array(output_names));

  pir::Type out_vector_type =
      pir::VectorType::get(pir::IrContext::Instance(), outputs_type);
  argument.AddOutput(out_vector_type);
  argument.AddRegion(nullptr);
  pir::PassStopGradientsDefaultly(argument);
}

}  // namespace tpu_engine

IR_DECLARE_EXPLICIT_PLUGIN_TYPE_ID(tpu_engine::TpuEngineOp)
IR_DEFINE_EXPLICIT_TYPE_ID(tpu_engine::TpuEngineOp)

namespace {

C_Status RegisterTpuEngineOp() {
  pir::IrContext *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<pir::BuiltinDialect>();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Dialect *dialect =
      ctx->GetOrRegisterDialect<paddle::dialect::CustomEngineDialect>();
  if (dialect == nullptr) {
    std::cerr << "[tpu-engine] failed to register CustomEngineDialect"
              << std::endl;
    return C_FAILED;
  }
  ctx->RegisterOpInfo(dialect,
                      pir::TypeId::get<tpu_engine::TpuEngineOp>(),
                      tpu_engine::TpuEngineOp::name(),
                      tpu_engine::TpuEngineOp::interface_set(),
                      tpu_engine::TpuEngineOp::GetTraitSet(),
                      tpu_engine::TpuEngineOp::attributes_num,
                      tpu_engine::TpuEngineOp::attributes_name,
                      tpu_engine::TpuEngineOp::VerifySigInvariants,
                      tpu_engine::TpuEngineOp::VerifyRegionInvariants);
  std::cout << "[tpu-engine] registered " << tpu_engine::TpuEngineOp::name()
            << std::endl;
  return C_SUCCESS;
}

namespace {

// TPU_ENGINE_DEBUG helper: element type of a value, as a phi enum integer.
void DebugType(const char *what, pir::Type type) {
  if (std::getenv("TPU_ENGINE_DEBUG") == nullptr) {
    return;
  }
  std::string text = "?";
  if (auto dense = type.dyn_cast<pir::DenseTensorType>()) {
    text = std::to_string(static_cast<int>(
        paddle::dialect::TransToPhiDataType(dense.dtype())));
  } else if (auto alloc =
                 type.dyn_cast<tpu_engine::AllocatedDenseTensorType>()) {
    text = std::to_string(static_cast<int>(
        paddle::dialect::TransToPhiDataType(alloc.dtype())));
  } else if (type.isa<pir::VectorType>()) {
    text = "vector";
  }
  std::cerr << "[tpu-engine] " << what << " phi_dtype=" << text << std::endl;
}

}  // namespace

C_Status TpuEngineLower(C_CustomEngineLowerParams *lower_param) {
  pir::IrContext *ctx = reinterpret_cast<pir::IrContext *>(lower_param->ir_context);
  pir::Operation *engine_op_in =
      reinterpret_cast<pir::Operation *>(lower_param->operation);
  phi::KernelKey *kernel_key =
      reinterpret_cast<phi::KernelKey *>(lower_param->kernel_key);
  phi::Place *place = reinterpret_cast<phi::Place *>(lower_param->place);
  auto *map_op_pair =
      reinterpret_cast<std::unordered_map<pir::Operation *, pir::Operation *> *>(
          lower_param->map_op_pair);
  auto *map_value_pair =
      reinterpret_cast<std::unordered_map<pir::Value, pir::Value> *>(
          lower_param->map_value_pair);
  pir::Block *block = reinterpret_cast<pir::Block *>(lower_param->block);
  (void)kernel_key;
  for (size_t i = 0; i < engine_op_in->num_results(); ++i) {
    DebugType(("lower: group result " + std::to_string(i)).c_str(),
              engine_op_in->result(i).type());
  }

  // Outputs become allocated types on the TPU place.
  std::vector<pir::Type> output_types;
  for (size_t i = 0; i < engine_op_in->num_results(); ++i) {
    pir::Type type = engine_op_in->result(i).type();
    if (auto dense = type.dyn_cast<pir::DenseTensorType>()) {
      output_types.push_back(
          tpu_engine::AllocatedDenseTensorType::get(ctx, *place, dense));
    } else if (auto vector = type.dyn_cast<pir::VectorType>()) {
      std::vector<pir::Type> inner;
      for (auto element : vector.data()) {
        if (auto dense = element.dyn_cast<pir::DenseTensorType>()) {
          inner.push_back(
              tpu_engine::AllocatedDenseTensorType::get(ctx, *place, dense));
        } else {
          std::cerr << "[tpu-engine] unsupported element in vector result"
                    << std::endl;
          return C_FAILED;
        }
      }
      output_types.push_back(pir::VectorType::get(ctx, inner));
    } else {
      std::cerr << "[tpu-engine] unsupported result type" << std::endl;
      return C_FAILED;
    }
  }

  std::vector<pir::Value> inputs;
  for (size_t i = 0; i < engine_op_in->num_operands(); ++i) {
    auto source = engine_op_in->operand_source(i);
    auto it = map_value_pair->find(source);
    if (it == map_value_pair->end()) {
      std::cerr << "[tpu-engine] group input not found in value map"
                << std::endl;
      return C_FAILED;
    }
    inputs.push_back(it->second);
  }

  std::unordered_map<std::string, pir::Attribute> attributes;
  for (auto &item : engine_op_in->attributes()) {
    attributes.emplace(item.first, item.second);
  }
  attributes["op_name"] = pir::StrAttribute::get(ctx, engine_op_in->name());

  pir::OpInfo op_info =
      ctx->GetRegisteredOpInfo(tpu_engine::TpuEngineOp::name());
  pir::Operation *engine_op = pir::Operation::Create(
      inputs, attributes, output_types, op_info, /*num_regions=*/1);

  // Rebuild the inner block with kernel/allocation types.
  pir::Region &input_region = engine_op_in->region(0);
  if (input_region.empty()) {
    std::cerr << "[tpu-engine] engine op has empty region" << std::endl;
    return C_FAILED;
  }
  pir::Region &region = engine_op->region(0);
  if (region.empty()) {
    region.emplace_back();
  }
  paddle::dialect::ProcessBlock(
      *place, &input_region.front(), &region.front(), ctx, map_op_pair,
      map_value_pair);

  (*map_op_pair)[engine_op_in] = engine_op;
  for (size_t i = 0; i < engine_op_in->num_results(); ++i) {
    (*map_value_pair)[engine_op_in->result(i)] = engine_op->result(i);
  }
  block->push_back(engine_op);
  std::cout << "[tpu-engine] lowered -> " << engine_op->name()
            << " (" << inputs.size() << " inputs, " << output_types.size()
            << " outputs)" << std::endl;
  return C_SUCCESS;
}

struct TpuEngineProgram {
  std::string mlir;
  std::vector<std::vector<int64_t>> output_dims;
  std::vector<int> output_dtypes;
};

bool PjrtTypeOf(phi::DataType dtype, PJRT_Buffer_Type *type) {
  switch (dtype) {
    case phi::DataType::FLOAT32:
      *type = PJRT_Buffer_Type_F32;
      return true;
    case phi::DataType::FLOAT64:
      *type = PJRT_Buffer_Type_F64;
      return true;
    case phi::DataType::FLOAT16:
      *type = PJRT_Buffer_Type_F16;
      return true;
    case phi::DataType::BFLOAT16:
      *type = PJRT_Buffer_Type_BF16;
      return true;
    case phi::DataType::INT32:
      *type = PJRT_Buffer_Type_S32;
      return true;
    case phi::DataType::INT64:
      *type = PJRT_Buffer_Type_S64;
      return true;
    default:
      return false;
  }
}

std::vector<int64_t> ShapeOf(const phi::DenseTensor &tensor) {
  std::vector<int64_t> dims(tensor.dims().size());
  for (int i = 0; i < tensor.dims().size(); ++i) {
    dims[i] = tensor.dims()[i];
  }
  return dims;
}

// The typed accessor validates the element type, which is wrong here: the
// side table is keyed by the raw address Paddle handed to the kernel.
uint8_t *DataOf(const phi::DenseTensor &tensor) {
  return static_cast<uint8_t *>(const_cast<void *>(tensor.data()));
}

bool IsCompactTensor(const phi::DenseTensor &tensor) {
  const auto dims = ShapeOf(tensor);
  const auto &strides = tensor.strides();
  int64_t expected = 1;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    if (strides[i] != expected) {
      return false;
    }
    expected *= dims[i];
  }
  return true;
}

// Engine inputs may be views (transpose only changes strides), so materialise
// them the same way the per-op kernels do.
PJRT_Buffer *BufferOf(const phi::DenseTensor &tensor, const char *what) {
  PJRT_Buffer_Type type;
  PADDLE_ENFORCE(PjrtTypeOf(tensor.dtype(), &type),
                 phi::errors::InvalidArgument(
                     "tpu-engine: unsupported %s dtype %s",
                     what,
                     tensor.dtype()));
  const auto dims = ShapeOf(tensor);
  if (IsCompactTensor(tensor)) {
    return pxla::ToDevice(DataOf(tensor), dims, type);
  }
  std::vector<int64_t> base_dims;
  PADDLE_ENFORCE(pxla::DeviceShape(DataOf(tensor), &base_dims),
                 phi::errors::PreconditionNotMet(
                     "tpu-engine: non-contiguous %s has no device buffer",
                     what));
  const auto &strides = tensor.strides();
  std::vector<int64_t> stride_values(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    stride_values[i] = strides[i];
  }
  const char *elem = pxla::ElemName(type);
  const std::string mlir = pxla::BuildStridedGather(
      base_dims, dims, stride_values, elem);
  return pxla::PjrtRuntime::Get().Run(
      mlir, {pxla::ToDevice(DataOf(tensor), base_dims, type)}, dims,
      type);
}

void AdoptOutput(const phi::DenseTensor &tensor, PJRT_Buffer *buffer) {
  PJRT_Buffer_Type type;
  PADDLE_ENFORCE(PjrtTypeOf(tensor.dtype(), &type),
                 phi::errors::InvalidArgument(
                     "tpu-engine: unsupported output dtype %s",
                     tensor.dtype()));
  pxla::SetDevice(DataOf(tensor), buffer, ShapeOf(tensor), type);
}

// Engine outputs are allocated types by now (kernel dialect), while the
// emission step still sees plain DenseTensorType.
bool OutputDims(pir::Type type, std::vector<int64_t> *dims) {
  if (auto dense = type.dyn_cast<pir::DenseTensorType>()) {
    *dims = tpu_engine::DimsOf(dense);
    return true;
  }
  if (auto alloc =
          type.dyn_cast<paddle::dialect::AllocatedDenseTensorType>()) {
    dims->clear();
    for (int i = 0; i < alloc.dims().size(); ++i) {
      dims->push_back(alloc.dims()[i]);
    }
    return true;
  }
  return false;
}

int ElemBytes(phi::DataType dtype) {
  switch (dtype) {
    case phi::DataType::FLOAT64:
    case phi::DataType::INT64:
      return 8;
    case phi::DataType::FLOAT32:
    case phi::DataType::INT32:
      return 4;
    case phi::DataType::FLOAT16:
    case phi::DataType::BFLOAT16:
      return 2;
    default:
      return 0;
  }
}

bool OutputDtype(pir::Type type, phi::DataType *dtype) {
  if (auto dense = type.dyn_cast<pir::DenseTensorType>()) {
    *dtype = paddle::dialect::TransToPhiDataType(dense.dtype());
    return true;
  }
  if (auto alloc =
          type.dyn_cast<paddle::dialect::AllocatedDenseTensorType>()) {
    *dtype = paddle::dialect::TransToPhiDataType(alloc.dtype());
    return true;
  }
  return false;
}

C_Status TpuEngineBuild(C_CustomEngineInstruction instruction) {
  auto *inst = reinterpret_cast<paddle::framework::CustomEngineInstruction *>(
      instruction);
  pir::Operation *op = inst->Operation();
  if (op == nullptr) {
    std::cerr << "[tpu-engine] graph_engine_build: null operation"
              << std::endl;
    return C_FAILED;
  }
  if (!op->HasAttribute("tpu_hlo")) {
    std::cerr << "[tpu-engine] graph_engine_build: " << op->name()
              << " has no tpu_hlo attribute" << std::endl;
    return C_FAILED;
  }
  const std::string mlir =
      op->attribute<pir::StrAttribute>("tpu_hlo").AsString();
  auto *program = new TpuEngineProgram{mlir};
  // Engine outputs reach execute unshaped: the instruction does not run
  // infermeta, so record the static shapes now and resize before allocating.
  for (const pir::Value &value : inst->GetEngineOutputs()) {
    std::vector<int64_t> dims;
    PADDLE_ENFORCE(OutputDims(value.type(), &dims),
                   phi::errors::PreconditionNotMet(
                       "tpu-engine: output is not a dense tensor"));
    program->output_dims.push_back(std::move(dims));
  }
  // Emitted element types are recorded here and checked against the actual
  // tensors in execute, where the vars exist.
  if (op->HasAttribute("tpu_hlo_out_dtypes")) {
    for (pir::Attribute item : op->attribute("tpu_hlo_out_dtypes")
                                   .dyn_cast<pir::ArrayAttribute>()
                                   .AsVector()) {
      program->output_dtypes.push_back(
          item.dyn_cast<pir::Int32Attribute>().data());
    }
  }
  inst->SetCustomEngine(program);
  inst->SetCustomEngineDeleter(
      [](void *ptr) { delete static_cast<TpuEngineProgram *>(ptr); });
  std::cout << "[tpu-engine] built program (" << inst->GetEngineInputs().size()
            << " inputs, " << inst->GetEngineOutputs().size() << " outputs, "
            << mlir.size() << " bytes of HLO)" << std::endl;
  return C_SUCCESS;
}

C_Status TpuEngineExecute(C_CustomEngineInstruction instruction) {
  auto *inst = reinterpret_cast<paddle::framework::CustomEngineInstruction *>(
      instruction);
  auto *program = static_cast<TpuEngineProgram *>(inst->CustomEngine());
  PADDLE_ENFORCE_NOT_NULL(
      program,
      phi::errors::PreconditionNotMet("tpu-engine: build was not called"));

  auto *dev_ctx = phi::DeviceContextPool::Instance().Get(
      inst->DeviceContext().GetPlace());
  const auto &input_values = inst->GetEngineInputs();
  const auto &output_values = inst->GetEngineOutputs();
  for (size_t i = 0; i < output_values.size(); ++i) {
    DebugType(("execute: engine output value " + std::to_string(i)).c_str(),
              output_values[i].type());
  }
  const auto &value_to_tensors = inst->GetEngineValueToTensors();

  std::vector<PJRT_Buffer *> args;
  args.reserve(input_values.size());
  for (const pir::Value &value : input_values) {
    auto it = value_to_tensors.find(value);
    PADDLE_ENFORCE_NE(
        it, value_to_tensors.end(),
        phi::errors::PreconditionNotMet("tpu-engine: input has no tensor"));
    // A vector input reaches the kernel context as one tensor per element.
    for (const phi::DenseTensor *tensor : it->second) {
      PADDLE_ENFORCE_NOT_NULL(
          tensor, phi::errors::PreconditionNotMet(
                      "tpu-engine: input tensor is null"));
      if (std::getenv("TPU_ENGINE_DEBUG") != nullptr) {
        std::cerr << "[tpu-engine] execute: input " << args.size()
                  << " dims=" << tensor->dims()
                  << " dtype=" << tensor->dtype() << std::endl;
      }
      args.push_back(BufferOf(*tensor, "input"));
    }
  }

  std::vector<phi::DenseTensor *> out_tensors;
  out_tensors.reserve(output_values.size());
  for (size_t i = 0; i < output_values.size(); ++i) {
    auto it = value_to_tensors.find(output_values[i]);
    PADDLE_ENFORCE_NE(
        it, value_to_tensors.end(),
        phi::errors::PreconditionNotMet("tpu-engine: output has no tensor"));
    phi::DenseTensor *tensor = it->second.front();
    // The instruction does not run infermeta, so shape the output from the
    // static type recorded at build time, then allocate like a kernel would.
    const std::vector<int64_t> &dims = program->output_dims[i];
    tensor->Resize(phi::DDim(dims.data(), static_cast<int>(dims.size())));
    dev_ctx->Alloc(tensor, tensor->dtype());
    if (std::getenv("TPU_ENGINE_DEBUG") != nullptr) {
      std::cerr << "[tpu-engine] execute: output " << out_tensors.size()
                << " dims=" << tensor->dims()
                << " dtype=" << tensor->dtype() << " data=" << tensor->data()
                << std::endl;
    }
    out_tensors.push_back(tensor);
  }

  std::vector<PJRT_Buffer *> results =
      pxla::PjrtRuntime::Get().RunMulti(
          program->mlir, args, out_tensors.size());
  PADDLE_ENFORCE_EQ(results.size(), out_tensors.size(),
                    phi::errors::PreconditionNotMet(
                        "tpu-engine: expected %zu results, got %zu",
                        out_tensors.size(), results.size()));
  for (size_t i = 0; i < results.size(); ++i) {
    // Refuse to write a wider element type into the var the region was
    // lowered to; that would overrun the allocation instead of failing.
    if (i < program->output_dtypes.size()) {
      const int emitted_bytes = ElemBytes(
          static_cast<phi::DataType>(program->output_dtypes[i]));
      const int lowered_bytes = ElemBytes(out_tensors[i]->dtype());
      PADDLE_ENFORCE(
          emitted_bytes == 0 || lowered_bytes == 0 ||
              emitted_bytes <= lowered_bytes,
          phi::errors::PreconditionNotMet(
              "tpu-engine: fused output %d was emitted as %d bytes/elem but "
              "runs into a %d bytes/elem var; a cast that widens the region "
              "output type cannot be fused yet, keep it outside the group",
              static_cast<int>(i),
              emitted_bytes,
              lowered_bytes));
    }
    AdoptOutput(*out_tensors[i], results[i]);
  }
  return C_SUCCESS;
}

}  // namespace

extern "C" {

void InitPluginCustomEngine(CustomEngineParams *params) {
  memset(reinterpret_cast<void *>(params->interface),
         0,
         sizeof(C_CustomEngineInterface));
  params->interface->register_custom_engine_op = RegisterTpuEngineOp;
  params->interface->custom_engine_op_lower = TpuEngineLower;
  params->interface->graph_engine_build = TpuEngineBuild;
  params->interface->graph_engine_execute = TpuEngineExecute;
}

}  // extern "C"


namespace {

// Replaces a `builtin.group` with our engine op: inputs go in as a vector
// (pir::CombineOp), outputs come out through pir::SplitOp, and the grouped ops
// are moved into the engine op's region.
class TpuReplaceWithEngineOpPattern
    : public pir::OpRewritePattern<pir::GroupOp> {
 public:
  using pir::OpRewritePattern<pir::GroupOp>::OpRewritePattern;

  bool MatchAndRewrite(
      pir::GroupOp op,
      pir::PatternRewriter &rewriter) const override {  // NOLINT
    pir::Block *block = op.block();
    std::list<pir::Operation *> group_ops = block->ops();
    if (group_ops.empty()) {
      return false;
    }

    std::unordered_set<pir::Operation *> op_set(group_ops.begin(),
                                               group_ops.end());
    std::vector<pir::Value> inputs;
    std::unordered_set<pir::Value> visited;
    for (auto *inner : group_ops) {
      for (auto &value : inner->operands_source()) {
        if (!value || !value.type()) continue;
        if (op_set.count(value.defining_op())) continue;
        if (visited.count(value)) continue;
        // Compile-time integer tensors (concat axis, slice starts/ends) stay
        // out of the program args; the emitter reads them from the producer.
        if (tpu_engine::IsIntConstantTensor(value)) continue;
        visited.insert(value);
        // builtin.group only accepts a flat vector of dense tensors, so a
        // packed operand list (concat's inputs) is unpacked here.
        if (value.type() && value.type().isa<pir::VectorType>()) {
          pir::Operation *pack = value.defining_op();
          if (pack != nullptr) {
            for (pir::Value element : pack->operands_source()) {
              if (!element || visited.count(element)) continue;
              visited.insert(element);
              inputs.push_back(element);
            }
            continue;
          }
        }
        inputs.push_back(value);
      }
    }

    const std::vector<pir::Value> outputs = op->results();
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<pir::Type> output_types;
    for (size_t i = 0; i < inputs.size(); ++i) {
      input_names.push_back("graph_input_" + std::to_string(i));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      output_names.push_back("graph_output_" + std::to_string(i));
    }
    for (auto &value : outputs) {
      if (auto vector = value.type().dyn_cast<pir::VectorType>()) {
        for (auto element : vector.data()) {
          output_types.push_back(element);
        }
      } else {
        output_types.push_back(value.type());
      }
    }

    // Emit the whole region as one StableHLO module while shapes and
    // attributes are still static. If any op has no emitter, leave the group
    // alone and let the per-op kernels run it (L2 fallback). Emission must
    // happen before any rewrite, otherwise a false return leaves a dangling op.
    std::string mlir;
    std::string why;
    if (!tpu_engine::BuildHloForGroup(block, inputs, outputs, &mlir, &why)) {
      if (std::getenv("TPU_ENGINE_DEBUG") != nullptr) {
        std::cout << "[tpu-engine] skip fusion: " << why << std::endl;
      }
      return false;
    }

    auto combine_op = rewriter.Build<pir::CombineOp>(inputs);
    auto engine_op = rewriter.Build<tpu_engine::TpuEngineOp>(
        combine_op.out(), input_names, output_names, output_types);
    engine_op->set_attribute(
        "tpu_hlo",
        pir::StrAttribute::get(pir::IrContext::Instance(), mlir));
    // The lowered region can disagree with the emitted text on element type
    // (a cast at the region boundary does that today); the dtypes recorded
    // here let build refuse the program instead of overrunning the var.
    std::vector<pir::Attribute> hlo_dtypes;
    for (const pir::Value &value : outputs) {
      auto dense = value.type().dyn_cast<pir::DenseTensorType>();
      hlo_dtypes.push_back(pir::Int32Attribute::get(
          pir::IrContext::Instance(),
          static_cast<int>(paddle::dialect::TransToPhiDataType(dense.dtype()))));
    }
    engine_op->set_attribute(
        "tpu_hlo_out_dtypes",
        pir::ArrayAttribute::get(pir::IrContext::Instance(), hlo_dtypes));
    if (std::getenv("TPU_ENGINE_DEBUG") != nullptr) {
      std::cout << "[tpu-engine] emitted HLO:\n" << mlir << std::endl;
    }
    auto split_op = rewriter.Build<pir::SplitOp>(engine_op.out());

    for (auto *inner : group_ops) {
      inner->MoveTo(engine_op.block(), engine_op.block()->end());
    }
    rewriter.ReplaceOp(op, split_op.outputs());
    std::cout << "[tpu-engine] replaced group with " << engine_op.name()
              << " (" << inputs.size() << " inputs, " << output_types.size()
              << " outputs)" << std::endl;
    return true;
  }
};

class TpuReplaceWithEngineOpPass : public pir::PatternRewritePass {
 public:
  TpuReplaceWithEngineOpPass()
      : pir::PatternRewritePass("tpu_replace_with_engine_op_pass", 2) {}

  pir::RewritePatternSet InitializePatterns(pir::IrContext *context) override {
    pir::RewritePatternSet patterns(context);
    patterns.Add(std::make_unique<TpuReplaceWithEngineOpPattern>(context));
    return patterns;
  }
};

}  // namespace

REGISTER_IR_PASS(tpu_replace_with_engine_op_pass, TpuReplaceWithEngineOpPass);
