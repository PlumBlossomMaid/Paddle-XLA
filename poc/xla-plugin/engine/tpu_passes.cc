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
// Custom Engine scaffolding: a translate pass registered from the plugin .so.
//
// Paddle picks this up via FLAGS_enable_custom_engine="tpu_op_marker_pass"
// before running a static program. Landing this proves that passes registered
// inside a custom-device plugin reach Paddle's global pass registry, which is
// the prerequisite for the real marker/extract/lower pipeline.

#include <iostream>

#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace {

class TpuOpMarkerPass : public pir::Pass {
 public:
  TpuOpMarkerPass() : pir::Pass("tpu_op_marker_pass", /*opt_level=*/1) {}

  bool CanApplyOn(pir::Operation *op) const override {
    return op->isa<pir::ModuleOp>() && op->num_regions() > 0;
  }

  void Run(pir::Operation *op) override {
    std::cout << "[tpu-engine] tpu_op_marker_pass ran, ops in module region: "
              << op->region(0).front().size() << std::endl;
  }
};

}  // namespace

REGISTER_IR_PASS(tpu_op_marker_pass, TpuOpMarkerPass);
