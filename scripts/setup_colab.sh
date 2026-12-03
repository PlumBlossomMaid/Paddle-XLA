#!/usr/bin/env bash
# Rebuild the Paddle-XLA dev environment on a fresh TPU VM.
#
# Works on Colab, Kaggle and plain GCP TPU VMs. Everything that needs a real
# device is skipped (not failed) when no TPU is present, so the same script can
# validate a CPU-only machine.
#
# Usage: bash scripts/setup_colab.sh [--skip-paddle]
# Env:
#   PADDLE_VER=3.3.1     paddle wheel version
#   PYTHON=python3       interpreter to use
#   PIP_FLAGS=--user     extra pip flags (Kaggle has no root)
#   PXLA_PJRT_LIB=...    explicit PJRT plugin path (default: libtpu.so)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
PADDLE_VER=${PADDLE_VER:-3.3.1}
PIP_FLAGS=${PIP_FLAGS:-}

echo "== python: $($PYTHON -V)"
echo "== TPU:    ${TPU_ACCELERATOR_TYPE:-${TPU_NAME:-<not a TPU runtime>}}"

HAVE_TPU=0
if [ "${PJRT_DEVICE:-}" = "TPU" ] || [ -n "${TPU_ACCELERATOR_TYPE:-}" ]; then
  HAVE_TPU=1
elif $PYTHON -c 'import libtpu' 2>/dev/null; then
  HAVE_TPU=1
fi
echo "== device: $([ "$HAVE_TPU" = 1 ] && echo TPU || echo none)"

if [ "${1:-}" != "--skip-paddle" ]; then
  if $PYTHON -c "import paddle" 2>/dev/null; then
    echo "== paddle already installed: $($PYTHON -c 'import paddle;print(paddle.__version__)')"
  else
    echo "== installing paddlepaddle==${PADDLE_VER}"
    # shellcheck disable=SC2086
    $PYTHON -m pip install -q $PIP_FLAGS "paddlepaddle==${PADDLE_VER}"
  fi
fi

if [ "$HAVE_TPU" = 0 ]; then
  echo "== no TPU: skipping probe run and device tests"
  echo "== environment ready (CPU-only checks passed)"
  exit 0
fi

echo "== build + run native PJRT probe (expects RESULT add: [11.0, 22.0, 33.0, 44.0])"
bash "$ROOT/poc/pjrt-native/build.sh"
"$ROOT/poc/pjrt-native/probe" | tail -1

echo "== build + load minimal custom device plugin (expects tpu in the list)"
PADDLE_INC=$($PYTHON -c 'import os, paddle; print(os.path.join(os.path.dirname(paddle.__file__), "include"))')
PADDLE_INC="$PADDLE_INC" bash "$ROOT/poc/mini-plugin/build.sh"
(cd "$ROOT/poc/mini-plugin" && CUSTOM_DEVICE_ROOT="$PWD" $PYTHON load_check.py)

echo "== build + test custom_tpu plugin (expects RESULT: PASS)"
bash "$ROOT/poc/xla-plugin/build.sh"
(cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" $PYTHON tests/test_devices.py)
(cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" $PYTHON tests/test_ops.py | tail -3)
(cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" $PYTHON tests/test_engine.py | tail -3)
(cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" $PYTHON tests/test_mlp.py | tail -2)

echo "== environment ready"
