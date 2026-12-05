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
//   tpu_sub_graph_extract_pass  group marked ops into pir::GroupOp
//   tpu_replace_with_engine_op_pass  group -> tpu_engine_op (region kept)
//
// Enabled with:
//   FLAGS_enable_custom_engine="tpu_op_marker_pass,tpu_sub_graph_extract_pass,tpu_replace_with_engine_op_pass"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "paddle/fluid/pir/transforms/sub_graph_detector.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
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
         name == "pd_op.mean";
}

class TpuOpMarkerPass : public pir::Pass {
 public:
  TpuOpMarkerPass() : pir::Pass("tpu_op_marker_pass", /*opt_level=*/1) {}

  void Run(pir::Operation *op) override {
    auto module_op = op->dyn_cast<pir::ModuleOp>();
    size_t marked = 0;
    for (auto &inner : module_op.block()) {
      if (IsSupportedName(inner.name())) {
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
