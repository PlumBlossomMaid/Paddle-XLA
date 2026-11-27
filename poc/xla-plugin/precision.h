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

namespace pxla {

// f32 matmul has no native datapath on TPU's bf16 matrix units: XLA emulates it
// with several bf16 passes. The tier selects how many correction passes are
// kept, trading accuracy for throughput (~4.8x between DEFAULT and HIGHEST).
enum class MatmulPrecision {
  kDefault,  // 1 pass, ~1e-3..1e-5 relative error (bf16 inputs)
  kHigh,     // 2 passes, ~1e-5
  kHighest,  // 3 passes (bf16x3), ~1e-7, effectively f32
};

// Reads PXLA_MATMUL_PRECISION on first use (default: highest) and logs the
// effective value once.
MatmulPrecision GetMatmulPrecision();

// Runtime switch; the HLO cache keys on the precision string, so switching
// creates/reuses a matching executable without a restart.
void SetMatmulPrecision(MatmulPrecision precision);

const char* MatmulPrecisionName(MatmulPrecision precision);

// Accepts "default" / "high" / "highest" (case-insensitive). Returns false for
// unknown names.
bool ParseMatmulPrecision(const char* name, MatmulPrecision* out);

}  // namespace pxla

// C entry points exposed to Python (see python/paddle_xla.py).
extern "C" int pxla_set_matmul_precision(const char* name);
extern "C" const char* pxla_get_matmul_precision();
