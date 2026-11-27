#!/usr/bin/env bash
# Builds the direct PJRT microbenchmark.
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
LIBTPU_DIR=${LIBTPU_DIR:-$(python3 -c 'import os, libtpu; print(os.path.dirname(libtpu.__file__))')}

mkdir -p "$HERE/build"
g++ -std=c++17 -O2 "$HERE/pjrt_bench.cc" \
  -I"$ROOT/poc/pjrt-native" -I"$ROOT/poc/xla-plugin" \
  -L"$LIBTPU_DIR" -l:libtpu.so -Wl,-rpath,"$LIBTPU_DIR" \
  -o "$HERE/build/pjrt_bench"

echo "built: $HERE/build/pjrt_bench"
