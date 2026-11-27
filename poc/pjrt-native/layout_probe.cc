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
// Ground-truth probe for TPU buffer layouts: runs a matmul whose result encodes
// its own logical indices (out[i][j] = i*1000 + j), downloads the raw bytes and
// prints which logical element sits at each physical offset.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pjrt_c_api.h"

extern "C" const PJRT_Api* GetPjrtApi();

namespace {

const PJRT_Api* g_api = nullptr;

void Die(PJRT_Error* error, const char* what) {
  if (error == nullptr) {
    return;
  }
  PJRT_Error_Message_Args msg{};
  msg.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  msg.error = error;
  g_api->PJRT_Error_Message(&msg);
  fprintf(stderr, "[probe] %s failed: %.*s\n", what, (int)msg.message_size,
          msg.message != nullptr ? msg.message : "?");
  exit(1);
}

PJRT_Client* g_client = nullptr;
PJRT_Device* g_device = nullptr;

PJRT_Buffer* Upload(const void* data, const std::vector<int64_t>& dims,
                    PJRT_Buffer_Type type) {
  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = g_client;
  args.data = data;
  args.type = type;
  args.dims = dims.data();
  args.num_dims = dims.size();
  args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = g_device;
  Die(g_api->PJRT_Client_BufferFromHostBuffer(&args), "BufferFromHostBuffer");
  if (args.done_with_host_buffer != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = args.done_with_host_buffer;
    Die(g_api->PJRT_Event_Await(&await), "Await(upload)");
  }
  return args.buffer;
}

PJRT_LoadedExecutable* Compile(const std::string& mlir,
                               std::vector<int64_t> out_dims) {
  PJRT_Program program{};
  program.struct_size = PJRT_Program_STRUCT_SIZE;
  program.code = const_cast<char*>(mlir.data());
  program.code_size = mlir.size();
  program.format = const_cast<char*>("mlir");
  program.format_size = 4;

  PJRT_Client_Compile_Args args{};
  args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  args.client = g_client;
  args.program = &program;
  static const char kOptions[] = {0x1A, 0x04, 0x20, 0x01, 0x28, 0x01};
  args.compile_options = kOptions;
  args.compile_options_size = sizeof(kOptions);
  Die(g_api->PJRT_Client_Compile(&args), "Client_Compile");
  (void)out_dims;
  return args.executable;
}

}  // namespace

int main(int argc, char** argv) {
  int64_t m = argc > 1 ? atoll(argv[1]) : 8;
  int64_t k = argc > 2 ? atoll(argv[2]) : 32;
  int64_t n = argc > 3 ? atoll(argv[3]) : 4;

  g_api = GetPjrtApi();
  PJRT_Plugin_Initialize_Args init{};
  init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
  Die(g_api->PJRT_Plugin_Initialize(&init), "Plugin_Initialize");

  PJRT_Client_Create_Args create{};
  create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  Die(g_api->PJRT_Client_Create(&create), "Client_Create");
  g_client = create.client;

  PJRT_Client_Devices_Args devices{};
  devices.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
  devices.client = g_client;
  Die(g_api->PJRT_Client_Devices(&devices), "Client_Devices");
  g_device = const_cast<PJRT_Device*>(devices.devices[0]);

  // out[i][j] = param_i[i] * 1 + 1 * j = i*1000 + j
  std::vector<float> lhs(m * k, 0.0f), rhs(k * n, 0.0f);
  for (int64_t i = 0; i < m; ++i) {
    lhs[i * k + 0] = static_cast<float>(i * 1000);
    if (k > 1) {
      lhs[i * k + 1] = 1.0f;
    }
  }
  for (int64_t j = 0; j < n; ++j) {
    rhs[0 * n + j] = 1.0f;
    if (k > 1) {
      rhs[1 * n + j] = static_cast<float>(j);
    }
  }

  char mlir[512];
  snprintf(mlir, sizeof(mlir),
           "module {\n"
           "  func.func @main(%%arg0: tensor<%lldx%lldxf32>, %%arg1: "
           "tensor<%lldx%lldxf32>) -> tensor<%lldx%lldxf32> {\n"
           "    %%0 = stablehlo.dot_general %%arg0, %%arg1, contracting_dims "
           "= [1] x [0], precision = [HIGHEST, HIGHEST] : "
           "(tensor<%lldx%lldxf32>, tensor<%lldx%lldxf32>) -> "
           "tensor<%lldx%lldxf32>\n"
           "    return %%0 : tensor<%lldx%lldxf32>\n"
           "  }\n"
           "}\n",
           (long long)m, (long long)k, (long long)k, (long long)n,
           (long long)m, (long long)n, (long long)m, (long long)k,
           (long long)k, (long long)n, (long long)m, (long long)n,
           (long long)m, (long long)n);

  PJRT_LoadedExecutable* executable = Compile(mlir, {m, n});
  PJRT_Buffer* lhs_buffer = Upload(lhs.data(), {m, k}, PJRT_Buffer_Type_F32);
  PJRT_Buffer* rhs_buffer = Upload(rhs.data(), {k, n}, PJRT_Buffer_Type_F32);

  PJRT_Buffer* output = nullptr;
  PJRT_Buffer* const* argument_lists[1] = {nullptr};
  PJRT_Buffer* arguments[2] = {lhs_buffer, rhs_buffer};
  argument_lists[0] = arguments;
  PJRT_Buffer** output_lists[1] = {&output};
  PJRT_Event* complete[1] = {nullptr};
  PJRT_LoadedExecutable_Execute_Args exec{};
  exec.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  exec.executable = executable;
  PJRT_ExecuteOptions options{};
  options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  exec.options = &options;
  exec.argument_lists = argument_lists;
  exec.num_devices = 1;
  exec.num_args = 2;
  exec.output_lists = output_lists;
  exec.device_complete_events = complete;
  exec.execute_device = g_device;
  Die(g_api->PJRT_LoadedExecutable_Execute(&exec), "Execute");
  if (complete[0] != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = complete[0];
    Die(g_api->PJRT_Event_Await(&await), "Await(execute)");
  }

  std::vector<float> raw(m * n, 0.0f);
  PJRT_Buffer_ToHostBuffer_Args to_host{};
  to_host.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  to_host.src = output;
  to_host.dst = raw.data();
  to_host.dst_size = raw.size() * sizeof(float);
  Die(g_api->PJRT_Buffer_ToHostBuffer(&to_host), "ToHostBuffer");
  if (to_host.event != nullptr) {
    PJRT_Event_Await_Args await{};
    await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await.event = to_host.event;
    Die(g_api->PJRT_Event_Await(&await), "Await(download)");
  }

  PJRT_Buffer_GetMemoryLayout_Args layout{};
  layout.struct_size = PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE;
  layout.buffer = output;
  if (g_api->PJRT_Buffer_GetMemoryLayout(&layout) == nullptr) {
    printf("layout type=%d", (int)layout.layout.type);
    if (layout.layout.type == PJRT_Buffer_MemoryLayout_Type_Tiled) {
      printf(" minor_to_major=[");
      for (size_t i = 0; i < layout.layout.tiled.minor_to_major_size; ++i) {
        printf("%lld%s", (long long)layout.layout.tiled.minor_to_major[i],
               i + 1 == layout.layout.tiled.minor_to_major_size ? "" : ",");
      }
      printf("] num_tiles=%zu", layout.layout.tiled.num_tiles);
      size_t offset = 0;
      for (size_t t = 0; t < layout.layout.tiled.num_tiles; ++t) {
        printf(" tile%zu=[", t);
        for (size_t d = 0; d < layout.layout.tiled.tile_dim_sizes[t]; ++d) {
          printf("%lld%s", (long long)layout.layout.tiled.tile_dims[offset++],
                 d + 1 == layout.layout.tiled.tile_dim_sizes[t] ? "" : ",");
        }
        printf("]");
      }
    }
    printf("\n");
  } else {
    printf("layout unavailable\n");
  }

  printf("shape=[%lld,%lld] raw physical -> logical (i,j):\n", (long long)m,
         (long long)n);
  for (int64_t p = 0; p < m * n; ++p) {
    const float value = raw[p];
    const int i = (int)(value / 1000.0f);
    const int j = (int)(value - i * 1000.0f + 0.5f);
    printf("  raw[%2lld] = %8.1f -> (%d,%d)%s", (long long)p, value, i, j,
           (p + 1) % 4 == 0 ? "\n" : "  ");
  }
  printf("\n");
  return 0;
}
