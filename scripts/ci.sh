#!/usr/bin/env bash
# Local CI: everything the GitHub runner cannot do, and the cheap checks too.
#
# The GitHub workflow only compiles and runs TPU-free checks (flake8, the
# StableHLO emitter unit test, the plugin build). It has no TPU, so the pytest
# suites would all skip there; they run here instead, on a real device.
#
# Usage:  bash scripts/ci.sh [--no-build]
#   --no-build   reuse poc/xla-plugin/libpaddle-custom-tpu.so (skip compile)
#
# Env:    PYTHON (default python3), PXLA_PJRT_LIB passed through to build.sh.
set -eo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN="$ROOT/poc/xla-plugin"
PYTHON=${PYTHON:-python3}
BUILD=1
for arg in "$@"; do
  case "$arg" in
    --no-build) BUILD=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n== %s\n' "$*"; }

step "flake8"
if ! "$PYTHON" -m flake8 --version >/dev/null 2>&1; then
  "$PYTHON" -m pip install -q flake8
fi
(cd "$ROOT" && "$PYTHON" -m flake8 --config .flake8 .)

step "HLO emitter unit test (no TPU)"
g++ -std=c++17 -O1 -Wall \
  -I "$PLUGIN" -I "$PLUGIN/../pjrt-native" \
  "$PLUGIN/tests/test_hlo.cc" -o /tmp/test_hlo
/tmp/test_hlo

if [ "$BUILD" = 1 ]; then
  step "build plugin"
  bash "$PLUGIN/build.sh"
fi

step "pytest (needs a TPU; suites skip themselves without one)"
if ! "$PYTHON" -m pytest --version >/dev/null 2>&1; then
  "$PYTHON" -m pip install -q pytest
fi
(cd "$PLUGIN" && CUSTOM_DEVICE_ROOT="$PWD" "$PYTHON" -m pytest tests -q)

step "done"
