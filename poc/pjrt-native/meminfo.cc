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
// Prints the device memory limits reported by PJRT (TPU HBM), which is what
// device_memory_stats should be based on.

#include <cstdio>
#include <cstdlib>

#include "pjrt_c_api.h"

extern "C" const PJRT_Api* GetPjrtApi();

namespace {

void Die(PJRT_Error* error, const char* what) {
  if (error == nullptr) {
    return;
  }
  PJRT_Error_Message_Args msg{};
  msg.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  msg.error = error;
  const PJRT_Api* api = GetPjrtApi();
  if (api != nullptr && api->PJRT_Error_Message != nullptr) {
    api->PJRT_Error_Message(&msg);
  }
  fprintf(stderr, "%s failed: %.*s\n", what, (int)msg.message_size,
          msg.message != nullptr ? msg.message : "?");
  exit(1);
}

double GiB(int64_t bytes) { return static_cast<double>(bytes) / (1 << 30); }

}  // namespace

int main() {
  const PJRT_Api* api = GetPjrtApi();
  if (api == nullptr) {
    fprintf(stderr, "GetPjrtApi() returned null\n");
    return 1;
  }

  PJRT_Plugin_Initialize_Args init{};
  init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
  Die(api->PJRT_Plugin_Initialize(&init), "PJRT_Plugin_Initialize");

  PJRT_Client_Create_Args create{};
  create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  Die(api->PJRT_Client_Create(&create), "PJRT_Client_Create");

  PJRT_Client_Devices_Args devices{};
  devices.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
  devices.client = create.client;
  Die(api->PJRT_Client_Devices(&devices), "PJRT_Client_Devices");

  printf("devices: %zu\n", devices.num_devices);
  for (size_t i = 0; i < devices.num_devices; ++i) {
    PJRT_Device_MemoryStats_Args stats{};
    stats.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE;
    stats.device = const_cast<PJRT_Device*>(devices.devices[i]);
    PJRT_Error* error = api->PJRT_Device_MemoryStats(&stats);
    if (error != nullptr) {
      PJRT_Error_Message_Args msg{};
      msg.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
      msg.error = error;
      api->PJRT_Error_Message(&msg);
      printf("device %zu: memory stats unavailable: %.*s\n", i,
             (int)msg.message_size, msg.message != nullptr ? msg.message : "?");
      continue;
    }
    printf("device %zu\n", i);
    if (stats.bytes_limit_is_set) {
      printf("  bytes_limit           %lld (%.2f GiB)\n",
             (long long)stats.bytes_limit, GiB(stats.bytes_limit));
    }
    printf("  bytes_in_use          %lld (%.3f GiB)\n",
           (long long)stats.bytes_in_use, GiB(stats.bytes_in_use));
    if (stats.peak_bytes_in_use_is_set) {
      printf("  peak_bytes_in_use     %lld (%.3f GiB)\n",
             (long long)stats.peak_bytes_in_use,
             GiB(stats.peak_bytes_in_use));
    }
    if (stats.num_allocs_is_set) {
      printf("  num_allocs            %lld\n", (long long)stats.num_allocs);
    }
    if (stats.largest_alloc_size_is_set) {
      printf("  largest_alloc_size    %lld (%.3f GiB)\n",
             (long long)stats.largest_alloc_size,
             GiB(stats.largest_alloc_size));
    }
    if (stats.pool_bytes_is_set) {
      printf("  pool_bytes            %lld (%.3f GiB)\n",
             (long long)stats.pool_bytes, GiB(stats.pool_bytes));
    }
    if (stats.bytes_reservable_limit_is_set) {
      printf("  bytes_reservable_limit%lld (%.3f GiB)\n",
             (long long)stats.bytes_reservable_limit,
             GiB(stats.bytes_reservable_limit));
    }
    if (stats.largest_free_block_bytes_is_set) {
      printf("  largest_free_block    %lld (%.3f GiB)\n",
             (long long)stats.largest_free_block_bytes,
             GiB(stats.largest_free_block_bytes));
    }
  }
  return 0;
}
