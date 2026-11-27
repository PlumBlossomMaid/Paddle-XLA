#!/usr/bin/env bash
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LIBTPU_DIR="$LIBTPU_DIR"
if [ -z "$LIBTPU_DIR" ]; then
  LIBTPU_DIR=$(python3 -c 'import libtpu,os;print(os.path.dirname(libtpu.__file__))')
fi
g++ -std=c++17 -O2 "$HERE/probe.cc" -I"$HERE" \
  -L"$LIBTPU_DIR" -l:libtpu.so -Wl,-rpath,"$LIBTPU_DIR" \
  -o "$HERE/probe"
g++ -std=c++17 -O2 "$HERE/meminfo.cc" -I"$HERE" \
  -L"$LIBTPU_DIR" -l:libtpu.so -Wl,-rpath,"$LIBTPU_DIR" \
  -o "$HERE/meminfo"

g++ -std=c++17 -O2 "$HERE/layout_probe.cc" -I"$HERE" \
  -L"$LIBTPU_DIR" -l:libtpu.so -Wl,-rpath,"$LIBTPU_DIR" \
  -o "$HERE/layout_probe"

echo "built: $HERE/probe  $HERE/meminfo  $HERE/layout_probe"
echo "run:   $HERE/probe    # PJRT -> TPU add"
echo "       $HERE/meminfo  # device memory limits (HBM)"
