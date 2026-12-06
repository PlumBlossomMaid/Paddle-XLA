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
// Translate passes for the TPU custom engine.
//
//   tpu_op_marker_pass        mark ops the engine can lower (static shape)
//   tpu_sub_graph_extract_pass  group marked ops into pir::GroupOp, but only
//                               those the emitter can translate (dry run)
//   tpu_replace_with_engine_op_pass  group -> tpu_engine_op (region kept)
//
// Enabled with:
//   FLAGS_enable_custom_engine="tpu_op_marker_pass,tpu_sub_graph_extract_pass,tpu_replace_with_engine_op_pass"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "engine/hlo_from_pir.h"
#include "paddle/fluid/pir/dialect/operator/utils/utils.h"
#include "paddle/fluid/pir/transforms/sub_graph_detector.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace {

constexpr char kCanRunTpuAttr[] = "__l_tpu__";

bool DebugEnabled() {
  static const bool enabled = std::getenv("TPU_ENGINE_DEBUG") != nullptr;
  return enabled;
}

bool IsSupportedByTpu(const pir::Operation &op) {
  if (op.HasAttribute(kCanRunTpuAttr) &&
      op.attribute<pir::BoolAttribute>(kCanRunTpuAttr).data()) {
    return true;
  }
  return false;
}

bool IsSupportedName(const std::string &name) {
  return name == "pd_op.add" || name == "pd_op.multiply" ||
         name == "pd_op.subtract" || name == "pd_op.relu" ||
         name == "pd_op.matmul" || name == "pd_op.softmax" ||
         name == "pd_op.gelu" || name == "pd_op.layer_norm" ||
         name == "pd_op.pad" || name == "pd_op.concat" ||
         name == "pd_op.slice" || name == "pd_op.reshape" ||
         name == "pd_op.squeeze" || name == "pd_op.unsqueeze" ||
         name == "pd_op.cast" || name == "pd_op.split" ||
         name == "pd_op.mean" || name == "pd_op.maximum" ||
         name == "pd_op.minimum" || name == "pd_op.power" ||
         name == "pd_op.exp" || name == "pd_op.sqrt" ||
         name == "pd_op.rsqrt" || name == "pd_op.tanh" ||
         name == "pd_op.abs" || name == "pd_op.neg" || name == "pd_op.log" ||
         name == "pd_op.expand" || name == "pd_op.sigmoid" ||
         name == "pd_op.divide" || name == "pd_op.conv2d" ||
         name == "pd_op.sum" || name == "pd_op.pool2d" ||
         name == "pd_op.scale" || name == "pd_op.floor" ||
         name == "pd_op.greater_than" || name == "pd_op.less_than" ||
         name == "pd_op.equal" || name == "pd_op.where" ||
         name == "pd_op.max" || name == "pd_op.min" ||
         name == "pd_op.erf" || name == "pd_op.sin" ||
         name == "pd_op.cos" || name == "pd_op.square";
}

int ElemWidth(const pir::Type &type) {
  auto dense = type.dyn_cast<pir::DenseTensorType>();
  if (!dense) {
    return 0;
  }
  switch (paddle::dialect::TransToPhiDataType(dense.dtype())) {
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

// A cast that widens the element type stays out of fused regions.
// pd_op_to_kernel_pass retypes a region-final cast from its input, so the var
// execute would adopt into is narrower than the buffer the emitted HLO
// returns. The per-op cast kernel handles these instead.
bool IsWideningCast(const pir::Operation &op) {
  if (op.name() != "pd_op.cast" || op.num_operands() < 1 ||
      op.num_results() < 1) {
    return false;
  }
  return ElemWidth(op.result(0).type()) >
         ElemWidth(op.operand_source(0).type());
}

class TpuOpMarkerPass : public pir::Pass {
 public:
  TpuOpMarkerPass() : pir::Pass("tpu_op_marker_pass", /*opt_level=*/1) {}

  void Run(pir::Operation *op) override {
    auto module_op = op->dyn_cast<pir::ModuleOp>();
    size_t marked = 0;
    for (auto &inner : module_op.block()) {
      if (IsSupportedName(inner.name()) && !IsWideningCast(inner)) {
        inner.set_attribute(
            kCanRunTpuAttr,
            pir::BoolAttribute::get(pir::IrContext::Instance(), true));
        ++marked;
      }
    }
    if (DebugEnabled()) {
      std::cout << "[tpu-engine] marked " << marked << " op(s)" << std::endl;
    }
  }

  bool CanApplyOn(pir::Operation *op) const override {
    return op->isa<pir::ModuleOp>() && op->num_regions() > 0;
  }
};

class TpuSubGraphExtractPass : public pir::Pass {
 public:
  TpuSubGraphExtractPass()
      : pir::Pass("tpu_sub_graph_extract_pass", /*opt_level=*/2) {}

  void Run(pir::Operation *op) override {
    auto module_op = op->dyn_cast<pir::ModuleOp>();
    auto &block = module_op.block();
    std::vector<pir::GroupOpsVec> groups =
        pir::DetectSubGraphs(&block, IsSupportedByTpu);
    if (DebugEnabled()) {
      std::cout << "[tpu-engine] detected " << groups.size() << " group(s)"
                << std::endl;
    }
    for (auto &group_ops : groups) {
      if (group_ops.size() < 2) {
        continue;  // one-op "groups" are not worth a custom engine call
      }
      if (DebugEnabled()) {
        std::cout << "[tpu-engine] grouping " << group_ops.size() << " ops:";
        for (auto *grouped : group_ops) {
          std::cout << " " << grouped->name();
        }
        std::cout << std::endl;
      }
      // Translate before grouping. A group that cannot be emitted would stay
      // in the program and then fail in pd_op_to_kernel_pass ("builtin.group
      // kernel output args ... defs should equal op outputs"), because there
      // is no way to ungroup it safely. Checking the same op list the
      // replacement pass will see keeps the unsupported ops on their per-op
      // kernels, which is the L2 fallback this design promises.
      std::vector<pir::Value> inputs;
      tpu_engine::CollectGroupInputs(group_ops, &inputs);
      std::vector<pir::Value> outputs = pir::AnalysisOutputs(group_ops);
      std::string mlir;
      std::string why;
      if (!tpu_engine::BuildHloForOps(
              group_ops, nullptr, inputs, outputs, &mlir, &why)) {
        if (DebugEnabled()) {
          std::cout << "[tpu-engine] not fusing: " << why << std::endl;
        }
        continue;
      }
      pir::ReplaceWithGroupOp(&block, group_ops);
    }
  }

  bool CanApplyOn(pir::Operation *op) const override {
    return op->isa<pir::ModuleOp>() && op->num_regions() > 0;
  }
};

}  // namespace

REGISTER_IR_PASS(tpu_op_marker_pass, TpuOpMarkerPass);
REGISTER_IR_PASS(tpu_sub_graph_extract_pass, TpuSubGraphExtractPass);
