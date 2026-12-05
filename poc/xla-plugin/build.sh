#!/usr/bin/env bash
# Builds the TPU plugin (runtime + PJRT glue + kernels).
#
# Usage: bash build.sh
# Env:   PADDLE_INC / PADDLE_LIB_DIR / PADDLE_LIBS_DIR override auto-detection.
#        PXLA_PJRT_LIB  full path to a PJRT plugin (default: libtpu.so)
#        LIBTPU_DIR     legacy knob, interpreted as <dir>/libtpu.so
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
PADDLE_ROOT=$(python3 -c 'import os, paddle; print(os.path.dirname(paddle.__file__))')
PADDLE_INC=${PADDLE_INC:-$PADDLE_ROOT/include}
PADDLE_LIB_DIR=${PADDLE_LIB_DIR:-$PADDLE_ROOT/base}
PADDLE_LIBS_DIR=${PADDLE_LIBS_DIR:-$PADDLE_ROOT/libs}

# Resolve the PJRT plugin path without assuming a specific Python version or
# site-packages layout: explicit env > importable package > glob > placeholder.
PJRT_LIB=${PXLA_PJRT_LIB:-}
if [ -z "$PJRT_LIB" ] && [ -n "${LIBTPU_DIR:-}" ]; then
  PJRT_LIB="$LIBTPU_DIR/libtpu.so"
fi
if [ -z "$PJRT_LIB" ]; then
  PJRT_LIB=$(python3 -c 'import os, libtpu; print(os.path.join(os.path.dirname(libtpu.__file__), "libtpu.so"))' 2>/dev/null || true)
fi
if [ -z "$PJRT_LIB" ]; then
  PJRT_LIB=$(ls /usr/local/lib/python3*/dist-packages/libtpu/libtpu.so 2>/dev/null | head -1 || true)
fi
if [ -z "$PJRT_LIB" ]; then
  PJRT_LIB=/nonexistent/libtpu.so
  echo "!! libtpu.so not found. The plugin will still build, but at runtime you must"
  echo "   set PXLA_PJRT_LIB=/path/to/libtpu.so (or another PJRT plugin)." >&2
fi
echo "== PJRT plugin default: $PJRT_LIB"

g++ -std=c++17 -O2 -shared -fPIC \
  -I"$PADDLE_INC" -I"$HERE" -I"$HERE/../pjrt-native" -I"$HERE/compat" \
  "$HERE/pjrt_runtime.cc" \
  "$HERE/precision.cc" \
  "$HERE/device_buffer.cc" \
  "$HERE/runtime_tpu.cc" \
  "$HERE/kernels/add_kernel.cc" \
  "$HERE/kernels/subtract_kernel.cc" \
  "$HERE/kernels/multiply_kernel.cc" \
  "$HERE/kernels/divide_kernel.cc" \
  "$HERE/kernels/matmul_kernel.cc" \
  "$HERE/kernels/relu_kernel.cc" \
  "$HERE/kernels/scale_kernel.cc" \
  "$HERE/kernels/transpose_kernel.cc" \
  "$HERE/kernels/conv_kernel.cc" \
  "$HERE/kernels/softmax_kernel.cc" \
  "$HERE/kernels/gelu_kernel.cc" \
  "$HERE/kernels/layer_norm_kernel.cc" \
  "$HERE/kernels/contiguous_kernel.cc" \
  "$HERE/kernels/cast_kernel.cc" \
  "$HERE/kernels/memcpy_kernel.cc" \
  "$HERE/engine/tpu_passes.cc" \
  "$HERE/engine/engine_op.cc" \
  -o "$HERE/libpaddle-custom-tpu.so" \
  -DPXLA_DEFAULT_PJRT_LIB="\"$PJRT_LIB\"" \
  -L"$PADDLE_LIB_DIR" -l:libpaddle.so \
  -Wl,-rpath,"$PADDLE_LIB_DIR" -Wl,-rpath,"$PADDLE_LIBS_DIR" \
  -ldl

echo "built: $HERE/libpaddle-custom-tpu.so"
echo "next:  CUSTOM_DEVICE_ROOT=$HERE python3 -m pytest $HERE/tests -q"
