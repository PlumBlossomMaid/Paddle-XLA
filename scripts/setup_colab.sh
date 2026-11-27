#!/usr/bin/env bash
# Rebuild the Paddle-XLA dev environment on a fresh Colab TPU VM.
#
# Usage: bash scripts/setup_colab.sh [--skip-paddle]
#
# Colab VMs are recycled (and /content is lost) after the session ends, so this
# script is the single entry point for restoring a working tree:
#   git clone https://github.com/PlumBlossomMaid/Paddle-XLA.git
#   cd Paddle-XLA && bash scripts/setup_colab.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PADDLE_VER=${PADDLE_VER:-3.3.1}

echo "== python: $(python3 -V)"
echo "== TPU:    ${TPU_ACCELERATOR_TYPE:-<not a TPU runtime>}"

if [ "${1:-}" != "--skip-paddle" ]; then
  if python3 -c "import paddle" 2>/dev/null; then
    echo "== paddle already installed: $(python3 -c 'import paddle;print(paddle.__version__)')"
  else
    echo "== installing paddlepaddle==${PADDLE_VER}"
    pip install -q "paddlepaddle==${PADDLE_VER}"
  fi
  PADDLE_INC=$(python3 -c 'import os, paddle; print(os.path.join(os.path.dirname(paddle.__file__), "include"))')
else
  PADDLE_INC=""
fi

echo "== build + run native PJRT probe (expects RESULT add: [11.0, 22.0, 33.0, 44.0])"
bash "$ROOT/poc/pjrt-native/build.sh"
"$ROOT/poc/pjrt-native/probe"

if [ -n "$PADDLE_INC" ]; then
  echo "== build + load minimal custom device plugin (expects custom_tpu in the list)"
  PADDLE_INC="$PADDLE_INC" bash "$ROOT/poc/mini-plugin/build.sh"
  (cd "$ROOT/poc/mini-plugin" && CUSTOM_DEVICE_ROOT="$PWD" python3 load_check.py)

  echo "== build + test custom_tpu plugin (expects RESULT: PASS)"
  bash "$ROOT/poc/xla-plugin/build.sh"
  (cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" python3 tests/test_ops.py)
  (cd "$ROOT/poc/xla-plugin" && CUSTOM_DEVICE_ROOT="$PWD" python3 tests/test_mlp.py)
fi

echo "== environment ready"
