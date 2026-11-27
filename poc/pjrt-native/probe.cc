#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include "pjrt_c_api.h"

extern "C" const PJRT_Api* GetPjrtApi();

static const PJRT_Api* g_api = nullptr;

static void die(PJRT_Error* err, const char* what) {
  if (!err) return;
  PJRT_Error_Message_Args m{};
  m.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  m.extension_start = nullptr;
  m.error = err;
  if (g_api && g_api->PJRT_Error_Message) g_api->PJRT_Error_Message(&m);
  fprintf(stderr, "[PJRT ERROR] %s: %.*s\n", what, (int)m.message_size, m.message ? m.message : "?");
  exit(1);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  g_api = GetPjrtApi();
  if (!g_api) { fprintf(stderr, "GetPjrtApi returned null\n"); return 1; }
  printf("PJRT API version = %d.%d (struct_size=%zu)\n",
         g_api->pjrt_api_version.major_version,
         g_api->pjrt_api_version.minor_version, g_api->struct_size);

  PJRT_Plugin_Initialize_Args init{};
  init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
  die(g_api->PJRT_Plugin_Initialize(&init), "Plugin_Initialize");

  PJRT_Client_Create_Args cc{};
  cc.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  cc.create_options = nullptr; cc.num_options = 0;
  die(g_api->PJRT_Client_Create(&cc), "Client_Create");
  PJRT_Client* client = cc.client;
  printf("client created: %p\n", (void*)client);

  PJRT_Client_Devices_Args da{};
  da.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
  da.client = client;
  die(g_api->PJRT_Client_Devices(&da), "Client_Devices");
  printf("num_devices = %zu\n", da.num_devices);
  if (da.num_devices == 0) { fprintf(stderr, "no devices\n"); return 1; }
  PJRT_Device* dev = const_cast<PJRT_Device*>(da.devices[0]);

  std::string mlir =
      "module {\n"
      "  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {\n"
      "    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>\n"
      "    return %0 : tensor<4xf32>\n"
      "  }\n"
      "}\n";
  PJRT_Program prog{};
  prog.struct_size = PJRT_Program_STRUCT_SIZE;
  prog.code = const_cast<char*>(mlir.data());
  prog.code_size = mlir.size();
  prog.format = "mlir";
  prog.format_size = 4;

  PJRT_Client_Compile_Args ca{};
  ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  ca.client = client;
  ca.program = &prog;
  // CompileOptionsProto { executable_build_options(3) { num_replicas(4)=1, num_partitions(5)=1 } }
  static const unsigned char kOpts[] = {0x1A, 0x04, 0x20, 0x01, 0x28, 0x01};
  ca.compile_options = reinterpret_cast<const char*>(kOpts);
  ca.compile_options_size = sizeof(kOpts);
  die(g_api->PJRT_Client_Compile(&ca), "Client_Compile");
  PJRT_LoadedExecutable* exec = ca.executable;
  printf("compiled executable: %p\n", (void*)exec);

  PJRT_Client_PlatformName_Args pn{};
  pn.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
  pn.client = client;
  die(g_api->PJRT_Client_PlatformName(&pn), "PlatformName");
  printf("platform = %.*s\n", (int)pn.platform_name_size, pn.platform_name);

  PJRT_LoadedExecutable_GetExecutable_Args ge{};
  ge.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
  ge.loaded_executable = exec;
  die(g_api->PJRT_LoadedExecutable_GetExecutable(&ge), "GetExecutable");
  PJRT_Executable* ex = ge.executable;

  PJRT_Executable_NumOutputs_Args no{};
  no.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE; no.executable = ex;
  die(g_api->PJRT_Executable_NumOutputs(&no), "NumOutputs");
  PJRT_Executable_NumPartitions_Args np{};
  np.struct_size = PJRT_Executable_NumPartitions_Args_STRUCT_SIZE; np.executable = ex;
  die(g_api->PJRT_Executable_NumPartitions(&np), "NumPartitions");
  PJRT_Executable_NumReplicas_Args nr{};
  nr.struct_size = PJRT_Executable_NumReplicas_Args_STRUCT_SIZE; nr.executable = ex;
  die(g_api->PJRT_Executable_NumReplicas(&nr), "NumReplicas");
  printf("num_outputs=%zu num_partitions=%zu num_replicas=%zu\n",
         no.num_outputs, np.num_partitions, nr.num_replicas);

  int64_t dims[1] = {4};
  auto mkbuf = [&](float* data) -> PJRT_Buffer* {
    PJRT_Client_BufferFromHostBuffer_Args ba{};
    ba.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    ba.client = client;
    ba.data = data;
    ba.type = PJRT_Buffer_Type_F32;
    ba.dims = dims; ba.num_dims = 1;
    ba.byte_strides = nullptr; ba.num_byte_strides = 0;
    ba.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    ba.device = dev; ba.memory = nullptr; ba.device_layout = nullptr;
    die(g_api->PJRT_Client_BufferFromHostBuffer(&ba), "BufferFromHostBuffer");
    if (ba.done_with_host_buffer) {
      PJRT_Event_Await_Args ea{}; ea.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
      ea.event = ba.done_with_host_buffer;
      die(g_api->PJRT_Event_Await(&ea), "Event_Await(host)");
    }
    return ba.buffer;
  };

  float a[4] = {1, 2, 3, 4};
  float b[4] = {10, 20, 30, 40};
  PJRT_Buffer* in0 = mkbuf(a);
  PJRT_Buffer* in1 = mkbuf(b);

  std::vector<PJRT_Buffer*> args = {in0, in1};
  PJRT_Buffer* const* arg_lists[1] = {args.data()};
  std::vector<PJRT_Buffer*> out_args(no.num_outputs, nullptr);
  PJRT_Buffer** out_lists[1] = {out_args.data()};

  PJRT_LoadedExecutable_Execute_Args ea{};
  ea.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  ea.executable = exec;
  PJRT_ExecuteOptions eopts{};
  eopts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  ea.options = &eopts;
  ea.argument_lists = arg_lists;
  ea.num_devices = 1;
  ea.num_args = 2;
  ea.output_lists = out_lists;
  PJRT_Event* complete[1] = {nullptr};
  ea.device_complete_events = complete;
  ea.execute_device = dev;
  die(g_api->PJRT_LoadedExecutable_Execute(&ea), "Execute");
  PJRT_Buffer* outbuf = out_args[0];

  float result[4] = {0, 0, 0, 0};
  PJRT_Buffer_ToHostBuffer_Args th{};
  th.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  th.src = outbuf;
  th.host_layout = nullptr;
  th.dst = result;
  th.dst_size = sizeof(result);
  die(g_api->PJRT_Buffer_ToHostBuffer(&th), "ToHostBuffer");
  if (th.event) {
    PJRT_Event_Await_Args e2{}; e2.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    e2.event = th.event;
    die(g_api->PJRT_Event_Await(&e2), "Event_Await(tohost)");
  }

  printf("RESULT add: [%.1f, %.1f, %.1f, %.1f]  (expected 11 22 33 44)\n",
         result[0], result[1], result[2], result[3]);
  return 0;
}
