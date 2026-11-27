#!/usr/bin/env bash
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PADDLE_INC="$PADDLE_INC"
if [ -z "$PADDLE_INC" ]; then
  echo "usage: PADDLE_INC=/path/to/site-packages/paddle/include bash build.sh"
  exit 1
fi
g++ -std=c++17 -shared -fPIC -O2 -I"$PADDLE_INC" \
  "$HERE/runtime_tpu.cc" -o "$HERE/libpaddle-custom-tpu.so"
echo "built: $HERE/libpaddle-custom-tpu.so"
echo "next:  CUSTOM_DEVICE_ROOT=$HERE python load_check.py"
