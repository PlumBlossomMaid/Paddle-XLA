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

#include "precision.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <strings.h>
#include <mutex>

namespace pxla {
namespace {

std::atomic<int> g_precision{-1};  // -1 = not resolved yet
std::once_flag g_init_once;

MatmulPrecision FromEnv() {
  const char* raw = std::getenv("PXLA_MATMUL_PRECISION");
  MatmulPrecision parsed = MatmulPrecision::kHighest;
  if (raw != nullptr && raw[0] != '\0') {
    if (!ParseMatmulPrecision(raw, &parsed)) {
      std::cerr << "[tpu] unknown PXLA_MATMUL_PRECISION=\"" << raw
                << "\", falling back to highest" << std::endl;
      parsed = MatmulPrecision::kHighest;
    }
    std::cout << "[tpu] matmul precision = " << MatmulPrecisionName(parsed)
              << " (from PXLA_MATMUL_PRECISION)" << std::endl;
  } else {
    std::cout << "[tpu] matmul precision = " << MatmulPrecisionName(parsed)
              << " (default)" << std::endl;
  }
  return parsed;
}

}  // namespace

const char* MatmulPrecisionName(MatmulPrecision precision) {
  switch (precision) {
    case MatmulPrecision::kDefault:
      return "DEFAULT";
    case MatmulPrecision::kHigh:
      return "HIGH";
    case MatmulPrecision::kHighest:
    default:
      return "HIGHEST";
  }
}

bool ParseMatmulPrecision(const char* name, MatmulPrecision* out) {
  if (name == nullptr) {
    return false;
  }
  if (strcasecmp(name, "default") == 0) {
    *out = MatmulPrecision::kDefault;
  } else if (strcasecmp(name, "high") == 0) {
    *out = MatmulPrecision::kHigh;
  } else if (strcasecmp(name, "highest") == 0) {
    *out = MatmulPrecision::kHighest;
  } else {
    return false;
  }
  return true;
}

MatmulPrecision GetMatmulPrecision() {
  const int current = g_precision.load(std::memory_order_acquire);
  if (current >= 0) {
    return static_cast<MatmulPrecision>(current);
  }
  std::call_once(g_init_once, []() {
    g_precision.store(static_cast<int>(FromEnv()), std::memory_order_release);
  });
  return static_cast<MatmulPrecision>(g_precision.load(std::memory_order_acquire));
}

void SetMatmulPrecision(MatmulPrecision precision) {
  g_precision.store(static_cast<int>(precision), std::memory_order_release);
  std::cout << "[tpu] matmul precision -> " << MatmulPrecisionName(precision)
            << std::endl;
}

}  // namespace pxla

extern "C" int pxla_set_matmul_precision(const char* name) {
  pxla::MatmulPrecision parsed;
  if (!pxla::ParseMatmulPrecision(name, &parsed)) {
    return 0;
  }
  pxla::SetMatmulPrecision(parsed);
  return 1;
}

extern "C" const char* pxla_get_matmul_precision() {
  return pxla::MatmulPrecisionName(pxla::GetMatmulPrecision());
}
