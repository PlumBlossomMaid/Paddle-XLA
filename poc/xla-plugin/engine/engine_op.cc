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
// inner block lowered by paddle::dialect::ProcessBlock. Building and executing
// the group comes next (graph_engine_build / graph_engine_execute).

#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/fluid/custom_engine/custom_engine_ext.h"
#include "paddle/fluid/framework/new_executor/instruction/custom_engine_instruction.h"
#include "paddle/fluid/pir/dialect/kernel/ir/kernel_type.h"
#include "paddle/fluid/pir/dialect/operator/interface/op_yaml_info.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/utils/utils.h"
#include "paddle/fluid/pir/transforms/pd_op_to_kernel_pass.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_dialect.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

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

C_Status TpuEngineBuild(C_CustomEngineInstruction instruction) {
  auto *inst = reinterpret_cast<paddle::framework::CustomEngineInstruction *>(
      instruction);
  std::cerr << "[tpu-engine] graph_engine_build not implemented yet (op "
            << (inst->Operation() ? inst->Operation()->name() : "?") << ")"
            << std::endl;
  return C_FAILED;
}

C_Status TpuEngineExecute(C_CustomEngineInstruction instruction) {
  (void)instruction;
  std::cerr << "[tpu-engine] graph_engine_execute not implemented yet"
            << std::endl;
  return C_FAILED;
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
        visited.insert(value);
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

    auto combine_op = rewriter.Build<pir::CombineOp>(inputs);
    auto engine_op = rewriter.Build<tpu_engine::TpuEngineOp>(
        combine_op.out(), input_names, output_names, output_types);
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
